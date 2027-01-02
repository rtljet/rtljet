"""32-way Bit-Sliced + lop3.b32 VerificationIR adapter.

Supports native 32-way bit-plane PRNG and 1-bit assertions/coverpoints.
Scalar RefModels are rejected at compile time (mode='auto' routes them to 'word').
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from rtljet.compiler.prng import bs_input_triple
from rtljet.frontend.netlist import Netlist, parse_param_int
from rtljet.verify.expr import BinaryOp, Expr, IntLit, PortRef, UnaryOp, collect_ports
from rtljet.verify.ir import VerificationIR

FAIL_HEADER_U32 = 8


@dataclass
class _BsCheckerMeta:
    checker_id: int
    kind: str
    name: str
    detail: str
    width: int


class BitslicedVerifyAdapter:
    """Lowers bit-sliced-compatible VerificationIR into 32-way bit-plane LLVM IR hooks."""

    def __init__(self, vir: VerificationIR) -> None:
        self.vir = vir
        self._netlist: Netlist | None = None
        self._asrt_eff_next: list[str] = []
        self._rtl_asrt_eff_next: list[str] = []
        self._cov_next: list[str] = []
        self._cov_wcyc_next: list[str] = []
        self._cov_wlane_next: list[str] = []
        self._fail_next: dict[str, str] = {}
        self._rtl_asserts: list[tuple[str, object]] = []
        self._rtl_assumes: list[tuple[str, object]] = []
        self._rtl_covers: list[tuple[str, object]] = []
        self._rtl_prints: list[tuple[str, object]] = []
        self._rtl_assume_ok_next: str | None = None
        self.checkers: list[_BsCheckerMeta] = []
        self.total_cov_bins: int = vir.total_cov_bins()
        self.max_fail_limbs: int = 1
        self.tape_schema: list[dict[str, int | str]] = []
        self.tape_words_per_cycle: int = 0

    @property
    def fail_buf_u32_count(self) -> int:
        return FAIL_HEADER_U32 + 2 * self.max_fail_limbs

    @property
    def total_metric_slots(self) -> int:
        return self.vir.total_metric_u32() + len(self._rtl_asserts)

    @property
    def witness_u32_offset(self) -> int:
        return (self.total_cov_bins + 1) & ~1 if self.total_cov_bins > 0 else 0

    @property
    def cov_u32_count(self) -> int:
        if self.total_cov_bins <= 0:
            return 0
        return self.witness_u32_offset + 2 * self.total_cov_bins

    def validate(self, netlist: Netlist, clk_name: str | None, rst_name: str | None) -> None:
        self._netlist = netlist
        if not self.vir.is_bitsliced_compatible():
            raise ValueError(
                "VerificationIR contains features not supported by 'bitsliced' backend "
                "(RefModel, StreamDriver, Cross, or multi-bin Coverpoint); use mode='word' or mode='auto'."
            )
        in_names = {p.name for p in netlist.input_ports}
        all_names = set(netlist.ports.keys())
        port_widths = {p.name: p.width for p in netlist.ports.values()}
        clk_ports = netlist.all_clock_port_names(clk_name)
        rst_ports = netlist.all_reset_port_names(rst_name)
        driven: set[str] = set()

        def _claim(pname: str, owner: str) -> None:
            if pname not in in_names:
                raise ValueError(f"{owner} references unknown input port '{pname}'")
            if pname in clk_ports or pname in rst_ports:
                raise ValueError(f"{owner} cannot drive clock/reset port '{pname}'")
            if pname in driven:
                raise ValueError(f"Input port '{pname}' driven by multiple drivers ({owner})")
            driven.add(pname)


        for cdrv in self.vir.const_drivers:
            _claim(cdrv.port, f"ConstDriver '{cdrv.port}'")

        for asrt in self.vir.assertions:
            cur_p, prv_p = collect_ports(asrt.expr)
            if prv_p:
                raise ValueError(f"Assertion '{asrt.name}' uses prev(), which requires mode='word'")
            for p in cur_p:
                if p not in all_names or port_widths[p] != 1:
                    raise ValueError(f"Bitsliced assertion '{asrt.name}' requires 1-bit ports, got '{p}'")
            if asrt.when is not None:
                wc, wp = collect_ports(asrt.when)
                if wp or any(p not in all_names or port_widths[p] != 1 for p in wc):
                    raise ValueError(f"Bitsliced assertion '{asrt.name}'.when requires 1-bit ports")

        for cov in self.vir.coverpoints:
            cur_p, prv_p = collect_ports(cov.expr)
            if prv_p or any(p not in all_names or port_widths[p] != 1 for p in cur_p):
                raise ValueError(f"Bitsliced coverpoint '{cov.name}' requires 1-bit ports without prev()")

        # Register RTL native $assert / $assume / $cover / $print cells
        self.checkers.clear()
        cid = 1
        for asrt in self.vir.assertions:
            self.checkers.append(_BsCheckerMeta(cid, "assertion", asrt.name, f"assertion '{asrt.name}' failed", 1))
            cid += 1
        r_asserts, r_assumes, r_covers, r_prints, _ = netlist.classified_formal_cells()
        self._rtl_asserts = list(r_asserts)
        self._rtl_assumes = list(r_assumes)
        self._rtl_covers = list(r_covers)
        self._rtl_prints = list(r_prints)
        for aname, _ in self._rtl_asserts:
            self.checkers.append(_BsCheckerMeta(cid, "rtl_assert", aname, f"RTL assert '{aname}' failed", 1))
            cid += 1
        self.total_cov_bins = self.vir.total_cov_bins() + len(self._rtl_covers) + len(self._rtl_prints)
        excluded_tape_ports = clk_ports | set(netlist.reset_aliases.keys())
        self.tape_schema = [
            {"name": p.name, "width": p.width, "limbs": (p.width + 31) // 32}
            for p in sorted(netlist.input_ports, key=lambda x: x.name)
            if p.name not in excluded_tape_ports
        ]
        self.tape_words_per_cycle = sum(int(e["limbs"]) for e in self.tape_schema)

    def _emit_bs_xorshift_step(
        self,
        planes: list[str],
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> list[str]:
        """Step a 32-way bit-sliced xorshift32 state by 1 cycle."""
        xs1: list[str] = []
        for b in range(32):
            if b >= 13:
                v = next_ssa("bxs")
                lines.append(f"  {v} = xor i32 {planes[b]}, {planes[b - 13]}")
                xs1.append(v)
            else:
                xs1.append(planes[b])
        xs2: list[str] = []
        for b in range(32):
            if b + 17 < 32:
                v = next_ssa("bxs")
                lines.append(f"  {v} = xor i32 {xs1[b]}, {xs1[b + 17]}")
                xs2.append(v)
            else:
                xs2.append(xs1[b])
        xs3: list[str] = []
        for b in range(32):
            if b >= 5:
                v = next_ssa("bxs")
                lines.append(f"  {v} = xor i32 {xs2[b]}, {xs2[b - 5]}")
                xs3.append(v)
            else:
                xs3.append(xs2[b])
        return xs3

    def _emit_bs_ult32(
        self,
        r_planes: list[str],
        thresh_u32: str,
        lines: list[str],
        next_ssa: Callable[[str], str],
        emit_lop3: Callable[[str, str, str, int], str],
    ) -> str:
        """32-way bit-sliced full 32-bit unsigned compare: R[0..31] < thresh_u32 via 32 lop3.b32 ops."""
        lt = "0"
        for b in range(32):
            sh = next_ssa("bts")
            bit = next_ssa("btb")
            mask = next_ssa("btm")
            lines.append(f"  {sh} = lshr i32 {thresh_u32}, {b}")
            lines.append(f"  {bit} = and i32 {sh}, 1")
            lines.append(f"  {mask} = sub i32 0, {bit}")
            lt = emit_lop3(r_planes[b], mask, lt, 0x8E)
        return lt

    def _emit_bs_expr1(
        self,
        expr: Expr,
        get_bit: Callable[[int | str], str],
        netlist: Netlist,
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> str:
        """Evaluate a 1-bit boolean Expr across 32 bit-sliced lanes -> i32 mask."""
        if isinstance(expr, PortRef):
            return get_bit(netlist.ports[expr.name].bits[0])
        if isinstance(expr, IntLit):
            if expr.value not in (0, 1):
                raise ValueError(
                    f"Bitsliced 1-bit expression only supports boolean literals 0 or 1, got {expr.value}; "
                    "use mode='word' for multi-bit integer comparisons"
                )
            return "-1" if expr.value == 1 else "0"
        if isinstance(expr, UnaryOp):
            v = self._emit_bs_expr1(expr.operand, get_bit, netlist, lines, next_ssa)
            r = next_ssa("benot")
            lines.append(f"  {r} = xor i32 {v}, -1")
            return r
        if isinstance(expr, BinaryOp):
            lv = self._emit_bs_expr1(expr.left, get_bit, netlist, lines, next_ssa)
            rv = self._emit_bs_expr1(expr.right, get_bit, netlist, lines, next_ssa)
            r = next_ssa("bebop")
            if expr.op in ("&&", "&"):
                lines.append(f"  {r} = and i32 {lv}, {rv}")
                return r
            if expr.op in ("||", "|"):
                lines.append(f"  {r} = or i32 {lv}, {rv}")
                return r
            if expr.op == "->":
                nl = next_ssa("benl")
                lines.append(f"  {nl} = xor i32 {lv}, -1")
                lines.append(f"  {r} = or i32 {nl}, {rv}")
                return r
            if expr.op in ("^", "!="):
                lines.append(f"  {r} = xor i32 {lv}, {rv}")
                return r
            if expr.op == "==":
                x = next_ssa("bex")
                lines.append(f"  {x} = xor i32 {lv}, {rv}")
                lines.append(f"  {r} = xor i32 {x}, -1")
                return r
        raise ValueError(f"Unsupported bitsliced 1-bit expression: {expr!r}")

    def required_init_banks(self) -> list[tuple[str, int]]:
        """Return any extra keyed PRNG banks needed by this adapter."""
        return []

    def emit_inputs(
        self,
        netlist: Netlist,
        clk_name: str | None,
        rst_name: str | None,
        bit_var: dict[int, str],
        lines: list[str],
        next_ssa: Callable[[str], str],
        emit_lop3: Callable[[str, str, str, int], str],
        *,
        num_in_banks: int = 1,
    ) -> None:
        """Bind all input port bit planes for 32 instances in parallel."""
        driven_planes: dict[str, list[str]] = {}

        # 2. Const drivers
        for cdrv in self.vir.const_drivers:
            pw = netlist.ports[cdrv.port].width
            driven_planes[cdrv.port] = ["-1" if ((cdrv.value >> b) & 1) else "0" for b in range(pw)]

        # 3. Bind all input ports
        clk_ports = netlist.all_clock_port_names(clk_name)
        rst_ports = netlist.all_reset_port_names(rst_name)
        in_cursor = 0
        for port in sorted(netlist.input_ports, key=lambda p: p.name):
            if port.name in clk_ports:
                continue
            if port.name in rst_ports:
                for b in port.bits:
                    if isinstance(b, int):
                        bit_var[b] = "%in_reset_vec"
                continue
            if port.name in driven_planes:
                planes = driven_planes[port.name]
                for i, b in enumerate(port.bits):
                    if isinstance(b, int):
                        bit_var[b] = planes[i]
                continue
            if self.vir.default_undriven == "zero":
                for b in port.bits:
                    if isinstance(b, int):
                        bit_var[b] = "0"
                continue
            for b in port.bits:
                if isinstance(b, int):
                    bank_idx = in_cursor // 32
                    if bank_idx < num_in_banks:
                        bit_var[b] = f"%lfsr_cur_{in_cursor & 31}" if bank_idx == 0 else f"%lfsr_b{bank_idx}_cur_{in_cursor & 31}"
                    else:
                        i0, i1, i2 = bs_input_triple(in_cursor)
                        bit_var[b] = emit_lop3(f"%lfsr_cur_{i0}", f"%lfsr_cur_{i1}", f"%lfsr_cur_{i2}", 0x96)
                in_cursor += 1

    def emit_post_comb(
        self,
        netlist: Netlist,
        get_bit: Callable[[int | str], str],
        lines: list[str],
        next_ssa: Callable[[str], str],
        emit_lop3: Callable[[str, str, str, int], str],
    ) -> None:
        """Update 1-bit assertions, RTL formal checks, and coverpoints."""

        # 0. 32-lane sticky assume-valid mask FIRST (so measures, assertions & coverpoints all respect it!)
        act_m2 = next_ssa("baam")
        active_cyc = next_ssa("bacyc")
        lines.append(f"  {act_m2} = sext i1 %is_active to i32")
        lines.append(f"  {active_cyc} = sub i32 %cyc, {self.vir.reset_cycles}")

        self._rtl_assume_ok_next = None
        eff_lane_mask = "%lane_mask"
        if self._rtl_assumes:
            bad_m = "0"
            for _, acell in self._rtl_assumes:
                av = get_bit(acell.connections.get("A", ["1"])[0])
                ev = get_bit(acell.connections.get("EN", ["1"])[0])
                na = next_ssa("bsana")
                g1 = next_ssa("bsag1")
                vm = next_ssa("bsavm")
                lines.append(f"  {na} = xor i32 {av}, -1")
                lines.append(f"  {g1} = and i32 {ev}, {act_m2}")
                lines.append(f"  {vm} = and i32 {g1}, {na}")
                if bad_m == "0":
                    bad_m = vm
                else:
                    bo = next_ssa("bsabo")
                    lines.append(f"  {bo} = or i32 {bad_m}, {vm}")
                    bad_m = bo
            nb = next_ssa("bsanb")
            ok_nxt = next_ssa("bsaok")
            el = next_ssa("bsael")
            lines.append(f"  {nb} = xor i32 {bad_m}, -1")
            lines.append(f"  {ok_nxt} = and i32 %bv_assume_ok, {nb}")
            lines.append(f"  {el} = and i32 %lane_mask, {ok_nxt}")
            self._rtl_assume_ok_next = ok_nxt
            eff_lane_mask = el


        # 3. 32-way 1-bit Assertions & RTL $assert (with exact per-lane failed_mask for ctpop)
        # During single-target tape capture (%tape_out != null), restrict assertion failure recording
        # to the exact requested lane (%tape_inst_id - %base_inst) so earlier failing lanes in the
        # same 32-lane group cannot shadow the target witness during self-check.
        asrt_lane_mask = eff_lane_mask
        if self.vir.assertions or self._rtl_asserts or self.total_cov_bins > 0:
            is_tape_mode = next_ssa("batm")
            t_loff = next_ssa("batlo")
            t_in = next_ssa("batin")
            t_cl = next_ssa("batcl")
            t_bit = next_ssa("batbt")
            t_msk = next_ssa("batmk")
            t_eff = next_ssa("batef")
            asrt_lane_mask = next_ssa("baalm")
            lines.append(f"  {is_tape_mode} = icmp ne ptr addrspace(1) %tape_out, null")
            lines.append(f"  {t_loff} = sub i32 %tape_inst_id, %base_inst")
            lines.append(f"  {t_in} = icmp ult i32 {t_loff}, 32")
            lines.append(f"  {t_cl} = and i32 {t_loff}, 31")
            lines.append(f"  {t_bit} = shl i32 1, {t_cl}")
            lines.append(f"  {t_msk} = select i1 {t_in}, i32 {t_bit}, i32 0")
            lines.append(f"  {t_eff} = and i32 {eff_lane_mask}, {t_msk}")
            lines.append(f"  {asrt_lane_mask} = select i1 {is_tape_mode}, i32 {t_eff}, i32 {eff_lane_mask}")

        fail_now = "false"
        fail_lane = "0"
        fail_cid = "0"
        cyc_fail_mask = "0"
        self._asrt_eff_next.clear()
        for ai, asrt in enumerate(self.vir.assertions):
            ok_v = self._emit_bs_expr1(asrt.expr, get_bit, netlist, lines, next_ssa)
            gate_v = (
                self._emit_bs_expr1(asrt.when, get_bit, netlist, lines, next_ssa)
                if asrt.when is not None
                else "-1"
            )
            bad_v = next_ssa("babad")
            g1 = next_ssa("baga")
            g2 = next_ssa("bagb")
            en_pop = next_ssa("baep")
            en_nxt = next_ssa("baen")
            trig_v = next_ssa("batv")
            any_b = next_ssa("baab")
            lane = next_ssa("baln")
            lines.append(f"  {bad_v} = xor i32 {ok_v}, -1")
            lines.append(f"  {g1} = and i32 {gate_v}, {act_m2}")
            lines.append(f"  {g2} = and i32 {g1}, {asrt_lane_mask}")
            lines.append(f"  {en_pop} = call i32 @llvm.ctpop.i32(i32 {g2})")
            lines.append(f"  {en_nxt} = add i32 %bv_aen_{ai}, {en_pop}")
            self._asrt_eff_next.append(en_nxt)
            lines.append(f"  {trig_v} = and i32 {g2}, {bad_v}")
            lines.append(f"  {any_b} = icmp ne i32 {trig_v}, 0")
            lines.append(f"  {lane} = call i32 @llvm.cttz.i32(i32 {trig_v}, i1 false)")
            if cyc_fail_mask == "0":
                cyc_fail_mask = trig_v
            else:
                cfm = next_ssa("bacfm")
                lines.append(f"  {cfm} = or i32 {cyc_fail_mask}, {trig_v}")
                cyc_fail_mask = cfm
            if fail_now == "false":
                fail_now = any_b
                fail_lane = lane
                fail_cid = str(ai + 1)
            else:
                np = next_ssa("banp")
                tk = next_ssa("batk")
                nf = next_ssa("banf")
                nl = next_ssa("banl")
                nc = next_ssa("banc")
                lines.append(f"  {np} = xor i1 {fail_now}, 1")
                lines.append(f"  {tk} = and i1 {np}, {any_b}")
                lines.append(f"  {nf} = or i1 {fail_now}, {any_b}")
                lines.append(f"  {nl} = select i1 {tk}, i32 {lane}, i32 {fail_lane}")
                lines.append(f"  {nc} = select i1 {tk}, i32 {ai + 1}, i32 {fail_cid}")
                fail_now, fail_lane, fail_cid = nf, nl, nc

        # 3b. 32-way RTL native $assert / $check(assert) cells (with vacuity EN counter)
        self._rtl_asrt_eff_next.clear()
        for ri, (_, rcell) in enumerate(self._rtl_asserts):
            rcid = len(self.vir.assertions) + ri + 1
            av = get_bit(rcell.connections.get("A", ["1"])[0])
            ev = get_bit(rcell.connections.get("EN", ["1"])[0])
            bad_v = next_ssa("brbad")
            g1 = next_ssa("brga")
            g2 = next_ssa("brgb")
            en_pop = next_ssa("brep")
            en_nxt = next_ssa("bren")
            trig_v = next_ssa("brtv")
            any_b = next_ssa("brab")
            lane = next_ssa("brln")
            lines.append(f"  {bad_v} = xor i32 {av}, -1")
            lines.append(f"  {g1} = and i32 {ev}, {act_m2}")
            lines.append(f"  {g2} = and i32 {g1}, {asrt_lane_mask}")
            lines.append(f"  {en_pop} = call i32 @llvm.ctpop.i32(i32 {g2})")
            lines.append(f"  {en_nxt} = add i32 %bv_raen_{ri}, {en_pop}")
            self._rtl_asrt_eff_next.append(en_nxt)
            lines.append(f"  {trig_v} = and i32 {g2}, {bad_v}")
            lines.append(f"  {any_b} = icmp ne i32 {trig_v}, 0")
            lines.append(f"  {lane} = call i32 @llvm.cttz.i32(i32 {trig_v}, i1 false)")
            if cyc_fail_mask == "0":
                cyc_fail_mask = trig_v
            else:
                cfm = next_ssa("brcfm")
                lines.append(f"  {cfm} = or i32 {cyc_fail_mask}, {trig_v}")
                cyc_fail_mask = cfm
            if fail_now == "false":
                fail_now = any_b
                fail_lane = lane
                fail_cid = str(rcid)
            else:
                np = next_ssa("brnp")
                tk = next_ssa("brtk")
                nf = next_ssa("brnf")
                nl = next_ssa("brnl")
                nc = next_ssa("brnc")
                lines.append(f"  {np} = xor i1 {fail_now}, 1")
                lines.append(f"  {tk} = and i1 {np}, {any_b}")
                lines.append(f"  {nf} = or i1 {fail_now}, {any_b}")
                lines.append(f"  {nl} = select i1 {tk}, i32 {lane}, i32 {fail_lane}")
                lines.append(f"  {nc} = select i1 {tk}, i32 {rcid}, i32 {fail_cid}")
                fail_now, fail_lane, fail_cid = nf, nl, nc


        fna = next_ssa("bfna")
        fcap = next_ssa("bfcap")
        fnxt = next_ssa("bfnxt")
        fcyc = next_ssa("bfcyc")
        fln = next_ssa("bfln")
        fcid = next_ssa("bfcid")
        fmask_n = next_ssa("bfmsk")
        lines.append(f"  {fna} = xor i1 %bv_failed, 1")
        lines.append(f"  {fcap} = and i1 {fna}, {fail_now}")
        lines.append(f"  {fnxt} = or i1 %bv_failed, {fail_now}")
        lines.append(f"  {fcyc} = select i1 {fcap}, i32 {active_cyc}, i32 %bv_fcyc")
        lines.append(f"  {fln} = select i1 {fcap}, i32 {fail_lane}, i32 %bv_flane")
        lines.append(f"  {fcid} = select i1 {fcap}, i32 {fail_cid}, i32 %bv_fcid")
        lines.append(f"  {fmask_n} = or i32 %bv_fmask, {cyc_fail_mask}")
        self._fail_next = {"failed": fnxt, "fcyc": fcyc, "flane": fln, "fcid": fcid, "fmask": fmask_n}

        # 4. 32-way 1-bit Coverpoints via popcnt (+ first-hit (cycle, lane) witness)
        self._cov_next.clear()
        self._cov_wcyc_next.clear()
        self._cov_wlane_next.clear()
        flat_idx = 0

        def _record_bs_cov_witness(hit_mask: str, bidx: int) -> None:
            wu = next_ssa("bcwu")
            wa = next_ssa("bcwa")
            wa2 = next_ssa("bcwa2")
            wc = next_ssa("bcwc")
            wl = next_ssa("bcwl")
            wcn = next_ssa("bcwcn")
            wln = next_ssa("bcwln")
            lines.append(f"  {wu} = icmp eq i32 %bv_wcyc_{bidx}, -1")
            lines.append(f"  {wa} = icmp ne i32 {hit_mask}, 0")
            lines.append(f"  {wa2} = and i1 {wa}, %is_active")
            lines.append(f"  {wc} = and i1 {wu}, {wa2}")
            lines.append(f"  {wl} = call i32 @llvm.cttz.i32(i32 {hit_mask}, i1 false)")
            lines.append(f"  {wcn} = select i1 {wc}, i32 {active_cyc}, i32 %bv_wcyc_{bidx}")
            lines.append(f"  {wln} = select i1 {wc}, i32 {wl}, i32 %bv_wlane_{bidx}")
            self._cov_wcyc_next.append(wcn)
            self._cov_wlane_next.append(wln)

        for cov in self.vir.coverpoints:
            cv = self._emit_bs_expr1(cov.expr, get_bit, netlist, lines, next_ssa)
            gv = (
                self._emit_bs_expr1(cov.when, get_bit, netlist, lines, next_ssa)
                if cov.when is not None
                else "-1"
            )
            g1 = next_ssa("bcga")
            g2 = next_ssa("bcgb")
            lines.append(f"  {g1} = and i32 {gv}, {act_m2}")
            lines.append(f"  {g2} = and i32 {g1}, {asrt_lane_mask}")
            for b in cov.bins:
                if b.hi < 0 or b.lo > 1:
                    hm = "0"
                elif b.lo <= 0 and b.hi >= 1:
                    hm = g2
                elif b.lo == 1 and b.hi == 1:
                    hm = next_ssa("bchm")
                    lines.append(f"  {hm} = and i32 {g2}, {cv}")
                else:
                    ncv = next_ssa("bcnc")
                    hm = next_ssa("bchm")
                    lines.append(f"  {ncv} = xor i32 {cv}, -1")
                    lines.append(f"  {hm} = and i32 {g2}, {ncv}")
                pop = next_ssa("bcpop")
                nxt = next_ssa("bcnxt")
                lines.append(f"  {pop} = call i32 @llvm.ctpop.i32(i32 {hm})")
                lines.append(f"  {nxt} = add i32 %bv_cov_{flat_idx}, {pop}")
                self._cov_next.append(nxt)
                _record_bs_cov_witness(hm, flat_idx)
                flat_idx += 1

        # 4b. 32-way RTL native $cover & $print counters via popcnt
        for _, ccell in self._rtl_covers:
            av = get_bit(ccell.connections.get("A", ["1"])[0])
            ev = get_bit(ccell.connections.get("EN", ["1"])[0])
            g1 = next_ssa("brcg1")
            g2 = next_ssa("brcg2")
            hm = next_ssa("brchm")
            pop = next_ssa("brcpop")
            nxt = next_ssa("brcnxt")
            lines.append(f"  {g1} = and i32 {ev}, {act_m2}")
            lines.append(f"  {g2} = and i32 {g1}, {asrt_lane_mask}")
            lines.append(f"  {hm} = and i32 {g2}, {av}")
            lines.append(f"  {pop} = call i32 @llvm.ctpop.i32(i32 {hm})")
            lines.append(f"  {nxt} = add i32 %bv_cov_{flat_idx}, {pop}")
            self._cov_next.append(nxt)
            _record_bs_cov_witness(hm, flat_idx)
            flat_idx += 1

        for _, pcell in self._rtl_prints:
            ev = get_bit(pcell.connections.get("EN", ["1"])[0])
            trg_en = parse_param_int(pcell.parameters.get("TRG_ENABLE", 0))
            is_init_only_print = bool(trg_en and len(pcell.connections.get("TRG", [])) == 0)
            g1 = next_ssa("brpg1")
            hm = next_ssa("brphm")
            pop = next_ssa("brppop")
            nxt = next_ssa("brpnxt")
            if is_init_only_print:
                is_c0 = next_ssa("brpc0")
                c0_m = next_ssa("brpc0m")
                lines.append(f"  {is_c0} = icmp eq i32 %cyc, 0")
                lines.append(f"  {c0_m} = sext i1 {is_c0} to i32")
                lines.append(f"  {g1} = and i32 {ev}, {c0_m}")
            else:
                lines.append(f"  {g1} = and i32 {ev}, {act_m2}")
            lines.append(f"  {hm} = and i32 {g1}, {asrt_lane_mask}")
            lines.append(f"  {pop} = call i32 @llvm.ctpop.i32(i32 {hm})")
            lines.append(f"  {nxt} = add i32 %bv_cov_{flat_idx}, {pop}")
            self._cov_next.append(nxt)
            _record_bs_cov_witness(hm, flat_idx)
            flat_idx += 1

    def emit_tape_record(
        self,
        netlist: Netlist,
        get_bit: Callable[[int | str], str],
        lines: list[str],
        next_ssa: Callable[[str], str],
        start_label: str = "loop",
    ) -> tuple[list[str], str]:
        """Emit per-cycle target-lane pin capture into %tape_out when owned by this 32-lane thread."""
        if self.tape_words_per_cycle == 0:
            return [], start_label
        tape_lines: list[str] = []
        ptr_ok = next_ssa("btptr")
        lane_off = next_ssa("btloff")
        in_lane = next_ssa("btinl")
        do_wr = next_ssa("btdo")
        wr_lbl = "bt_wr"
        done_lbl = "bt_done"
        tape_lines.append(f"  {ptr_ok} = icmp ne ptr addrspace(1) %tape_out, null")
        tape_lines.append(f"  {lane_off} = sub i32 %tape_inst_id, %base_inst")
        tape_lines.append(f"  {in_lane} = icmp ult i32 {lane_off}, 32")
        tape_lines.append(f"  {do_wr} = and i1 {ptr_ok}, {in_lane}")
        tape_lines.append(f"  br i1 {do_wr}, label %{wr_lbl}, label %{done_lbl}")
        tape_lines.append(f"{wr_lbl}:")
        lane_clamped = next_ssa("btlc")
        cyc64 = next_ssa("btcyc")
        base64 = next_ssa("btbase")
        tape_lines.append(f"  {lane_clamped} = and i32 {lane_off}, 31")
        tape_lines.append(f"  {cyc64} = zext i32 %cyc to i64")
        tape_lines.append(f"  {base64} = mul i64 {cyc64}, {self.tape_words_per_cycle}")
        word_off = 0
        for entry in self.tape_schema:
            pname = str(entry["name"])
            p_bits = netlist.ports[pname].bits
            for start in range(0, len(p_bits), 32):
                chunk_bits = p_bits[start : start + 32]
                acc = "0"
                const_acc = 0
                for bi, b in enumerate(chunk_bits):
                    bv = get_bit(b)
                    if bv == "0":
                        continue
                    if bv == "-1":
                        const_acc |= 1 << bi
                        continue
                    sh = next_ssa("btsh")
                    bt = next_ssa("btbt")
                    tape_lines.append(f"  {sh} = lshr i32 {bv}, {lane_clamped}")
                    tape_lines.append(f"  {bt} = and i32 {sh}, 1")
                    term = bt
                    if bi > 0:
                        sl = next_ssa("btsl")
                        tape_lines.append(f"  {sl} = shl i32 {bt}, {bi}")
                        term = sl
                    if acc == "0":
                        acc = term
                    else:
                        orv = next_ssa("btor")
                        tape_lines.append(f"  {orv} = or i32 {acc}, {term}")
                        acc = orv
                if const_acc:
                    if acc == "0":
                        acc = str(const_acc)
                    else:
                        orv = next_ssa("btor")
                        tape_lines.append(f"  {orv} = or i32 {acc}, {const_acc}")
                        acc = orv
                idx64 = next_ssa("btidx")
                gp = next_ssa("btgp")
                tape_lines.append(f"  {idx64} = add i64 {base64}, {word_off}")
                tape_lines.append(f"  {gp} = getelementptr inbounds i32, ptr addrspace(1) %tape_out, i64 {idx64}")
                tape_lines.append(f"  store i32 {acc}, ptr addrspace(1) {gp}, align 4")
                word_off += 1
        tape_lines.append(f"  br label %{done_lbl}")
        tape_lines.append(f"{done_lbl}:")
        lines.extend(tape_lines)
        return tape_lines, done_lbl

    def emit_loop_phis(self, loop_back_label: str = "loop") -> list[str]:
        phis: list[str] = []

        phis.append(f"  %bv_failed = phi i1 [ false, %init_load_lfsr ], [ {self._fail_next['failed']}, %{loop_back_label} ]")
        phis.append(f"  %bv_fcyc = phi i32 [ 0, %init_load_lfsr ], [ {self._fail_next['fcyc']}, %{loop_back_label} ]")
        phis.append(f"  %bv_flane = phi i32 [ 0, %init_load_lfsr ], [ {self._fail_next['flane']}, %{loop_back_label} ]")
        phis.append(f"  %bv_fcid = phi i32 [ 0, %init_load_lfsr ], [ {self._fail_next['fcid']}, %{loop_back_label} ]")
        phis.append(f"  %bv_fmask = phi i32 [ 0, %init_load_lfsr ], [ {self._fail_next['fmask']}, %{loop_back_label} ]")
        for bi, bn in enumerate(self._cov_next):
            phis.append(f"  %bv_cov_{bi} = phi i32 [ 0, %init_load_lfsr ], [ {bn}, %{loop_back_label} ]")
        for bi, (wcn, wln) in enumerate(zip(self._cov_wcyc_next, self._cov_wlane_next)):
            phis.append(f"  %bv_wcyc_{bi} = phi i32 [ -1, %init_load_lfsr ], [ {wcn}, %{loop_back_label} ]")
            phis.append(f"  %bv_wlane_{bi} = phi i32 [ 0, %init_load_lfsr ], [ {wln}, %{loop_back_label} ]")
        for ai, aen in enumerate(self._asrt_eff_next):
            phis.append(f"  %bv_aen_{ai} = phi i32 [ 0, %init_load_lfsr ], [ {aen}, %{loop_back_label} ]")
        for ri, raen in enumerate(self._rtl_asrt_eff_next):
            phis.append(f"  %bv_raen_{ri} = phi i32 [ 0, %init_load_lfsr ], [ {raen}, %{loop_back_label} ]")
        if self._rtl_assume_ok_next is not None:
            phis.append(f"  %bv_assume_ok = phi i32 [ -1, %init_load_lfsr ], [ {self._rtl_assume_ok_next}, %{loop_back_label} ]")
        return phis

    def emit_done_flush(self) -> list[str]:
        """Flush first-fail, effectiveness metrics, and 1-bit coverpoints before exit."""
        lines: list[str] = []
        fn = self._fail_next
        lines.append(f"  br i1 {fn['failed']}, label %bv_rep_fail, label %bv_flush_metrics")
        lines.append("bv_rep_fail:")
        lines.append(f"  %bfr_nfail = call i32 @llvm.ctpop.i32(i32 {fn['fmask']})")
        lines.append("  %bfr_cp = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 0")
        lines.append("  %bfr_co = atomicrmw add ptr addrspace(1) %bfr_cp, i32 %bfr_nfail monotonic")
        lines.append("  %bfr_lp = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 1")
        lines.append("  %bfr_cas = cmpxchg ptr addrspace(1) %bfr_lp, i32 0, i32 1 acq_rel monotonic")
        lines.append("  %bfr_won = extractvalue { i32, i1 } %bfr_cas, 1")
        lines.append("  br i1 %bfr_won, label %bv_wr_fail, label %bv_flush_metrics")
        lines.append("bv_wr_fail:")
        lines.append(f"  %bfr_inst = add i32 %base_inst, {fn['flane']}")
        for slot_i, val in ((2, "%bfr_inst"), (3, fn["fcyc"]), (4, fn["fcid"]), (5, "0"), (6, "1"), (7, "0"), (8, "0"), (9, "1")):
            lines.append(f"  %bfr_p{slot_i} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 {slot_i}")
            lines.append(f"  store i32 {val}, ptr addrspace(1) %bfr_p{slot_i}, align 4")
        lines.append("  br label %bv_flush_metrics")

        lines.append("bv_flush_metrics:")
        a_base = 0
        for ai, aen in enumerate(self._asrt_eff_next):
            slot = a_base + ai
            lines.append(f"  %bmaf_nz_{ai} = icmp ne i32 {aen}, 0")
            lines.append(f"  br i1 %bmaf_nz_{ai}, label %bmaf_add_{ai}, label %bmaf_nxt_{ai}")
            lines.append(f"bmaf_add_{ai}:")
            lines.append(f"  %bmaf_v64_{ai} = zext i32 {aen} to i64")
            lines.append(f"  %bmaf_p_{ai} = getelementptr inbounds i64, ptr addrspace(1) %metric_counts, i64 {slot}")
            lines.append(
                f"  %bmaf_o_{ai} = atomicrmw add ptr addrspace(1) %bmaf_p_{ai}, i64 %bmaf_v64_{ai} monotonic"
            )
            lines.append(f"  br label %bmaf_nxt_{ai}")
            lines.append(f"bmaf_nxt_{ai}:")
        ra_base = self.vir.total_metric_u32()
        for ri, raen in enumerate(self._rtl_asrt_eff_next):
            slot = ra_base + ri
            lines.append(f"  %bmraf_nz_{ri} = icmp ne i32 {raen}, 0")
            lines.append(f"  br i1 %bmraf_nz_{ri}, label %bmraf_add_{ri}, label %bmraf_nxt_{ri}")
            lines.append(f"bmraf_add_{ri}:")
            lines.append(f"  %bmraf_v64_{ri} = zext i32 {raen} to i64")
            lines.append(f"  %bmraf_p_{ri} = getelementptr inbounds i64, ptr addrspace(1) %metric_counts, i64 {slot}")
            lines.append(
                f"  %bmraf_o_{ri} = atomicrmw add ptr addrspace(1) %bmraf_p_{ri}, i64 %bmraf_v64_{ri} monotonic"
            )
            lines.append(f"  br label %bmraf_nxt_{ri}")
            lines.append(f"bmraf_nxt_{ri}:")

        wit_base = self.witness_u32_offset
        for bi, bn in enumerate(self._cov_next):
            lines.append(f"  %bvc_nz_{bi} = icmp ne i32 {bn}, 0")
            lines.append(f"  br i1 %bvc_nz_{bi}, label %bvc_add_{bi}, label %bvc_nxt_{bi}")
            lines.append(f"bvc_add_{bi}:")
            lines.append(f"  %bvc_p_{bi} = getelementptr inbounds i32, ptr addrspace(1) %cov_counts, i64 {bi}")
            lines.append(f"  %bvc_o_{bi} = atomicrmw add ptr addrspace(1) %bvc_p_{bi}, i32 {bn} monotonic")
            lines.append(f"  br label %bvc_nxt_{bi}")
            lines.append(f"bvc_nxt_{bi}:")
        wit_base_i64 = wit_base // 2
        for bi, (wcn, wln) in enumerate(zip(self._cov_wcyc_next, self._cov_wlane_next)):
            w_off_i64 = wit_base_i64 + bi
            lines.append(f"  %bvw_hit0_{bi} = icmp ne i32 {wcn}, -1")
            if self._rtl_assumes:
                lines.append(f"  %bvw_shl_{bi} = lshr i32 {self._rtl_assume_ok_next}, {wln}")
                lines.append(f"  %bvw_aok_{bi} = and i32 %bvw_shl_{bi}, 1")
                lines.append(f"  %bvw_vld_{bi} = icmp ne i32 %bvw_aok_{bi}, 0")
                lines.append(f"  %bvw_hit_{bi} = and i1 %bvw_hit0_{bi}, %bvw_vld_{bi}")
            else:
                lines.append(f"  %bvw_hit_{bi} = or i1 %bvw_hit0_{bi}, false")
            lines.append(f"  br i1 %bvw_hit_{bi}, label %bvw_min_{bi}, label %bvw_nxt_{bi}")
            lines.append(f"bvw_min_{bi}:")
            lines.append(f"  %bvw_inst_{bi} = add i32 %base_inst, {wln}")
            lines.append(f"  %bvw_c64_{bi} = zext i32 {wcn} to i64")
            lines.append(f"  %bvw_sh_{bi} = shl i64 %bvw_c64_{bi}, 32")
            lines.append(f"  %bvw_i64_{bi} = zext i32 %bvw_inst_{bi} to i64")
            lines.append(f"  %bvw_pk_{bi} = or i64 %bvw_sh_{bi}, %bvw_i64_{bi}")
            lines.append(
                f"  %bvw_wp_{bi} = getelementptr inbounds i64, ptr addrspace(1) %cov_counts, i64 {w_off_i64}"
            )
            lines.append(
                f"  %bvw_wo_{bi} = atomicrmw umin ptr addrspace(1) %bvw_wp_{bi}, i64 %bvw_pk_{bi} monotonic, align 8"
            )
            lines.append(f"  br label %bvw_nxt_{bi}")
            lines.append(f"bvw_nxt_{bi}:")
        lines.append("  br label %exit")
        return lines
