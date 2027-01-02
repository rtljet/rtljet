"""Word-level NVPTX64 adapter for VerificationIR."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from rtljet.compiler.stimulus import InputConstraint, emit_constrained_word_llvm
from rtljet.frontend.netlist import Netlist, parse_param_int
from rtljet.verify.actor import (
    ACTOR_RESET_EPOCH_MIX,
    DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
    DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES,
    ActorMeta,
    ActorModel,
    namespace_llvm_module,
)
from rtljet.verify.expr import collect_ports, emit_cond_i1, emit_expr_ir, expr_width
from rtljet.verify.ir import (
    CompareIR,
    FullRandom,
    Mask,
    MetricLayout,
    Range,
    Sampler,
    StreamDriverIR,
    VerificationIR,
    Weighted,
)

FAIL_HEADER_U32 = 8


@dataclass(frozen=True)
class StimulusPortEntry:
    """Single non-clock, non-reset DUT input port stimulus assignment."""

    port_name: str
    width: int
    kind: str  # "actor" | "stream" | "coded" | "const" | "ready" | "constraint" | "undriven" | "undriven_zero"
    actor_idx: int = -1
    const_val: int = 0
    ready_prob: float = 1.0
    ready_stream_id: int = 0
    constraint_idx: int = -1
    constraint: InputConstraint | None = None
    undriven_chunk_idx: int = -1


@dataclass(frozen=True)
class StimulusPlan:
    """Immutable, backend-independent input port stimulus plan shared by GPU and CPU."""

    entries: tuple[StimulusPortEntry, ...]
    clock_port: str | None
    reset_port: str | None
    reset_active_low: bool
    clock_aliases: tuple[tuple[str, str], ...] = ()
    reset_aliases: tuple[tuple[str, str], ...] = ()
    clocks: tuple[tuple[str, int, int], ...] = ()
    default_undriven: str = "random"


def build_stimulus_plan(
    vir: VerificationIR,
    netlist: Netlist,
    clk_name: str | None,
    rst_name: str | None,
    rst_low: bool = False,
) -> StimulusPlan:
    """Compile the single-source-of-truth StimulusPlan consumed by both GPU WordVerifyAdapter and CPU runner."""
    actor_driven: dict[str, int] = {}
    for ai, att in enumerate(vir.actors):
        am: ActorModel = att.model  # type: ignore[assignment]
        pmap = dict(att.port_map)
        for pf in am.meta.drive_fields:
            actor_driven[pmap[pf.name]] = ai

    stream_ports: set[str] = set()
    for drv in vir.stream_drivers:
        stream_ports.add(drv.port)
        if drv.valid_port is not None:
            stream_ports.add(drv.valid_port)
        for sb_port, _ in drv.sideband:
            stream_ports.add(sb_port)


    const_map = {cd.port: cd.value for cd in vir.const_drivers}
    ready_map = {rd.port: rd for rd in vir.ready_drivers}
    # Preserve exact declaration order index `ci_idx` (NOT alphabetical port index!)
    constr_map: dict[str, tuple[int, InputConstraint]] = {
        pname: (ci_idx, c) for ci_idx, (pname, c) in enumerate(vir.input_constraints)
    }

    entries: list[StimulusPortEntry] = []
    clk_ports = netlist.all_clock_port_names(clk_name)
    rst_ports = netlist.all_reset_port_names(rst_name)
    in_chunk_idx = 0
    for port in sorted(netlist.input_ports, key=lambda p: p.name):
        if port.name in clk_ports or port.name in rst_ports:
            continue
        pname = port.name
        w = port.width
        if pname in actor_driven:
            entries.append(StimulusPortEntry(pname, w, "actor", actor_idx=actor_driven[pname]))
        elif pname in stream_ports:
            entries.append(StimulusPortEntry(pname, w, "stream"))
        elif pname in ready_map:
            rd = ready_map[pname]
            entries.append(
                StimulusPortEntry(pname, w, "ready", ready_prob=rd.prob, ready_stream_id=rd.stream_id)
            )
        elif pname in const_map:
            entries.append(StimulusPortEntry(pname, w, "const", const_val=const_map[pname] & ((1 << w) - 1)))
        elif pname in constr_map:
            ci_idx, c = constr_map[pname]
            entries.append(
                StimulusPortEntry(pname, w, "constraint", constraint_idx=ci_idx, constraint=c)
            )
        else:
            if vir.default_undriven == "zero":
                entries.append(StimulusPortEntry(pname, w, "undriven_zero", const_val=0))
            else:
                entries.append(StimulusPortEntry(pname, w, "undriven", undriven_chunk_idx=in_chunk_idx))
                in_chunk_idx += 1

    return StimulusPlan(
        entries=tuple(entries),
        clock_port=clk_name,
        reset_port=rst_name,
        reset_active_low=rst_low,
        clock_aliases=tuple(sorted(netlist.clock_aliases.items())),
        reset_aliases=tuple(sorted(netlist.reset_aliases.items())),
        clocks=tuple((k, d, ph) for k, (d, ph) in sorted(netlist.clocks.items())),
        default_undriven=vir.default_undriven,
    )


@dataclass
class _CheckerMeta:
    checker_id: int
    kind: str  # "compare" | "assertion" | "rtl_assert" | "actor_fault" | "actor_check"
    name: str
    detail: str
    width: int
    actual_signed: bool = False
    expected_signed: bool = False
    payload_width: int = 64


@dataclass
class _DriverRuntime:
    idx: int
    ir: StreamDriverIR
    cur_valid: str
    cur_data: str
    cur_last: str
    cur_first: str
    cur_idx: str


class WordVerifyAdapter:
    """Lowers VerificationIR into clean LLVM IR hooks for the word-level backend."""

    def __init__(
        self,
        vir: VerificationIR,
        *,
        block_size: int,
        use_block_fail_reduce: bool = False,
        max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
        max_total_actor_bytes: int = DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES,
        line_probes: Sequence[Any] = (),
    ) -> None:
        self.vir = vir
        self.block_size = block_size
        self.use_block_fail_reduce = use_block_fail_reduce
        self.max_actor_state_bytes = max_actor_state_bytes
        self.max_total_actor_bytes = max_total_actor_bytes
        self.line_probes: tuple[Any, ...] = tuple(line_probes)
        self.checkers: list[_CheckerMeta] = []
        self.max_fail_limbs: int = 1
        self.total_cov_bins: int = vir.total_cov_bins()
        self.prev_ports: list[str] = []
        self.prev_port_widths: dict[str, int] = {}
        self.tape_schema: list[dict[str, int | str]] = []
        self.tape_words_per_cycle: int = 0
        self.runtime_param_layout: list[dict[str, int | str]] = []
        self.total_runtime_params_u32: int = 0
        self.metric_layout: MetricLayout = MetricLayout.from_vir(vir, num_rtl_asserts=0)

        # Internal state populated during emission
        self._netlist: Netlist | None = None
        self._bound_input_vals: dict[str, tuple[str, int]] = {}
        self._drv_rt: list[_DriverRuntime] = []
        self._drv_next: list[dict[str, str]] = []
        self._prev_next: dict[str, str] = {}
        self._cmp_phis: list[str] = []
        self._cmp_init: list[str] = []
        self._asrt_eff_next: list[str] = []
        self._rtl_asrt_eff_next: list[str] = []
        self._cmp_eff_next: list[dict[str, str]] = []
        self._drv_eff_next: list[dict[str, str]] = []
        self._cov_next: list[str] = []
        self._cov_wcyc_next: list[str] = []
        self._lcov_next: list[str] = []
        self._rtl_asserts: list[tuple[str, object]] = []
        self._rtl_assumes: list[tuple[str, object]] = []
        self._rtl_covers: list[tuple[str, object]] = []
        self._rtl_prints: list[tuple[str, object]] = []
        self._rtl_assume_bad_next: str | None = None
        self._fail_next: dict[str, str] = {}
        self._fail_limb_next: tuple[list[str], list[str]] = ([], [])
        self._cur_label: str = "loop"
        self._blk_idx: int = 0

        # Actor & llvm-link module state
        self._actor_rt: list[dict[str, Any]] = []
        self._actor_done_next: list[str] = []
        self._actor_epoch_next: list[str] = []
        self._actor_chk_hits_next: list[list[str]] = []
        self._actor_metric_next: list[list[str]] = []
        self._lane_frozen_next: str = "false"
        self._act_cnt_next: str = "0"
        self._ref_sym_map: dict[int, tuple[str, str | None]] = {}
        self._external_decls: list[str] = []
        self._linked_extra_modules: list[str] = []
        self._use_llvm_link: bool = False

    @property
    def fail_buf_u32_count(self) -> int:
        return FAIL_HEADER_U32 + 2 * self.max_fail_limbs

    @property
    def total_metric_slots(self) -> int:
        return self.metric_layout.total_metric_slots

    @property
    def witness_u32_offset(self) -> int:
        return (self.total_cov_bins + 1) & ~1 if self.total_cov_bins > 0 else 0

    @property
    def line_cov_u32_offset(self) -> int:
        return self.witness_u32_offset + 2 * self.total_cov_bins

    @property
    def line_cov_u32_count(self) -> int:
        return (len(self.line_probes) + 31) // 32

    @property
    def cov_u32_count(self) -> int:
        if self.total_cov_bins <= 0 and self.line_cov_u32_count <= 0:
            return 0
        return self.line_cov_u32_offset + self.line_cov_u32_count

    @property
    def shmem_bytes(self) -> int:
        fail_sh = 16 if self.use_block_fail_reduce else 0
        return self.total_cov_bins * 4 + fail_sh

    @property
    def needs_block_barrier(self) -> bool:
        return self.total_cov_bins > 0 or self.use_block_fail_reduce

    @property
    def needs_memset_decl(self) -> bool:
        return bool(self.vir.actors) or any(c.model.state_bytes > 0 for c in self.vir.compares)

    def _new_label(self, prefix: str) -> str:
        lbl = f"{prefix}_{self._blk_idx}"
        self._blk_idx += 1
        return lbl

    def validate(self, netlist: Netlist, clk_name: str | None, rst_name: str | None) -> None:
        self._netlist = netlist
        in_names = {p.name for p in netlist.input_ports}
        all_names = set(netlist.ports.keys())
        port_widths = {p.name: p.width for p in netlist.ports.values()}
        clk_ports = netlist.all_clock_port_names(clk_name)
        rst_ports = netlist.all_reset_port_names(rst_name)
        driven_inputs: set[str] = set()

        def _claim_input(pname: str, owner: str) -> None:
            if pname not in in_names:
                raise ValueError(f"RTLJ_PORT_INVALID: {owner} references unknown input port '{pname}'")
            if pname in clk_ports or pname in rst_ports:
                raise ValueError(f"RTLJ_PORT_INVALID: {owner} cannot drive clock/reset port '{pname}'")
            if pname in driven_inputs:
                raise ValueError(f"RTLJ_PORT_MULTI_DRIVER: Input port '{pname}' is driven by multiple drivers ({owner})")
            driven_inputs.add(pname)

        # D1: Reject mid_reset_prob > 0 when DUT has no reset pin
        if rst_name is None and self.vir.mid_reset_prob > 0.0:
            raise ValueError(
                f"RTLJ_RESET_PIN_REQUIRED: mid_reset_prob={self.vir.mid_reset_prob} requires a DUT reset pin, "
                "but no reset port was detected or bound."
            )

        # D3: Reject stop_on_all_done=True when zero @sequencer actors are attached
        if self.vir.stop_on_all_done:
            has_seq = any(bool(getattr(att.model, "meta", None) and att.model.meta.is_sequencer) for att in self.vir.actors)
            if not has_seq:
                raise ValueError(
                    "RTLJ_SEQ_NONE_FOR_STOP_ON_DONE: stop_on_all_done=True requires at least one attached @sequencer"
                )

        # Per-actor and total thread state budget across all Actors + RefModels
        total_state_bytes = sum(c.model.state_bytes for c in self.vir.compares)
        for att in self.vir.actors:
            am: ActorModel = att.model  # type: ignore[assignment]
            am.meta.validate()
            if am.meta.state_bytes > self.max_actor_state_bytes:
                raise ValueError(
                    f"RTLJ_MEM_ACTOR_BUDGET: Actor '{att.name}' state_bytes={am.meta.state_bytes} B exceeds "
                    f"max_actor_state_bytes={self.max_actor_state_bytes} B"
                )
            total_state_bytes += am.meta.state_bytes
        if total_state_bytes > self.max_total_actor_bytes:
            raise ValueError(
                f"RTLJ_MEM_TOTAL_BUDGET: Total Actor + RefModel state ({total_state_bytes} B) exceeds "
                f"max_total_actor_bytes={self.max_total_actor_bytes} B"
            )

        # Validate attached Actors & claim their driven DUT input ports
        self._actor_rt.clear()
        self.runtime_param_layout.clear()
        rt_param_cursor = 0
        for ai, att in enumerate(self.vir.actors):
            am = att.model  # type: ignore[assignment]
            meta: ActorMeta = am.meta
            pmap = dict(att.port_map)
            declared_port_names = {pf.name for pf in meta.ports}
            extra_keys = set(pmap.keys()) - declared_port_names
            if extra_keys:
                raise ValueError(
                    f"RTLJ_PORT_INVALID: actor '{att.name}' ports mapping contains unknown actor ports: {sorted(extra_keys)}"
                )
            missing_keys = declared_port_names - set(pmap.keys())
            if missing_keys:
                raise ValueError(
                    f"RTLJ_PORT_INVALID: actor '{att.name}' ports mapping missing required actor ports: {sorted(missing_keys)}"
                )
            for pf in meta.ports:
                dut_p = pmap[pf.name]
                if pf.direction == "drive":
                    _claim_input(dut_p, f"actor '{att.name}'")
                else:
                    if dut_p not in all_names:
                        raise ValueError(
                            f"RTLJ_PORT_INVALID: actor '{att.name}' observe port '{pf.name}' -> unknown DUT port '{dut_p}'"
                        )
                w_dut = port_widths[dut_p]
                if pf.width < w_dut:
                    raise ValueError(
                        f"RTLJ_PORT_WIDTH_MISMATCH: actor '{att.name}' port '{pf.name}' width={pf.width} < "
                        f"DUT port '{dut_p}' width={w_dut}"
                    )
            rt_cnt = int(getattr(meta, "runtime_param_count", 0))
            rt_off = rt_param_cursor
            if rt_cnt > 0:
                self.runtime_param_layout.append({
                    "actor": att.name,
                    "offset": rt_off,
                    "count": rt_cnt,
                })
                rt_param_cursor += rt_cnt
            self._actor_rt.append({
                "idx": ai,
                "att": att,
                "model": am,
                "meta": meta,
                "port_map": pmap,
                "rt_cid": 0,
                "check_base_cid": 0,
                "init_sym": meta.init_symbol,
                "drive_sym": meta.drive_symbol,
                "step_sym": meta.step_symbol,
                "rt_param_offset": rt_off,
                "rt_param_count": rt_cnt,
            })
        self.total_runtime_params_u32 = rt_param_cursor

        for drv in self.vir.stream_drivers:
            _claim_input(drv.port, f"StreamDriver '{drv.name}'")
            if port_widths[drv.port] != drv.width:
                raise ValueError(
                    f"StreamDriver '{drv.name}' width={drv.width} does not match port '{drv.port}' "
                    f"width={port_widths[drv.port]}"
                )
            if drv.valid_port is not None:
                _claim_input(drv.valid_port, f"StreamDriver '{drv.name}'.valid")
                if port_widths[drv.valid_port] != 1:
                    raise ValueError(f"StreamDriver '{drv.name}' valid port '{drv.valid_port}' must be 1-bit")
            if drv.ready_port is not None:
                if drv.ready_port not in all_names:
                    raise ValueError(f"StreamDriver '{drv.name}' ready port '{drv.ready_port}' not found")
                if drv.ready_port in clk_ports or drv.ready_port in rst_ports:
                    raise ValueError(f"StreamDriver '{drv.name}' ready port cannot be clock/reset '{drv.ready_port}'")
                if port_widths[drv.ready_port] != 1:
                    raise ValueError(f"StreamDriver '{drv.name}' ready port '{drv.ready_port}' must be 1-bit")
            # Validate static sampler bounds against driver width
            max_val = (1 << drv.width) - 1
            if isinstance(drv.sampler, Range):
                if drv.sampler.hi > max_val:
                    raise ValueError(
                        f"StreamDriver '{drv.name}' Range({drv.sampler.lo}, {drv.sampler.hi}) "
                        f"exceeds port width {drv.width} (max {max_val})"
                    )
            elif isinstance(drv.sampler, Weighted):
                total_wt = 0
                for val, wt in drv.sampler.entries:
                    if val > max_val:
                        raise ValueError(
                            f"StreamDriver '{drv.name}' Weighted value {val} exceeds port width {drv.width}"
                        )
                    total_wt += wt
                if total_wt > 0xFFFFFFFF:
                    raise ValueError(f"StreamDriver '{drv.name}' Weighted total weight {total_wt} exceeds u32")
            for sb_port, sb_kind in drv.sideband:
                _claim_input(sb_port, f"StreamDriver '{drv.name}'.sideband[{sb_port}]")
                if sb_kind in ("last", "first") and port_widths[sb_port] != 1:
                    raise ValueError(f"Sideband '{sb_kind}' port '{sb_port}' must be 1-bit")

        for rdrv in self.vir.ready_drivers:
            _claim_input(rdrv.port, f"ReadyDriver '{rdrv.port}'")
            if port_widths[rdrv.port] != 1:
                raise ValueError(f"ReadyDriver port '{rdrv.port}' must be 1-bit")


        for cdrv in self.vir.const_drivers:
            _claim_input(cdrv.port, f"ConstDriver '{cdrv.port}'")

        for pname, _ in self.vir.input_constraints:
            _claim_input(pname, f"InputConstraint '{pname}'")


        prev_set: set[str] = set()

        def _check_expr(e, owner: str) -> None:
            if e is None:
                return
            cur_p, prv_p = collect_ports(e)
            for p in cur_p | prv_p:
                if p not in all_names:
                    raise ValueError(f"{owner} references unknown port '{p}'")
            prev_set.update(prv_p)

        self.checkers.clear()
        max_limbs = 1
        cid = 1
        for cmp_ir in self.vir.compares:
            rm = cmp_ir.model
            for ip in rm.input_ports:
                if ip not in all_names:
                    raise ValueError(f"Compare '{cmp_ir.name}' model input '{ip}' not found in DUT ports")
            cmp_limbs = 0
            for op in rm.output_ports:
                if op not in all_names:
                    raise ValueError(f"Compare '{cmp_ir.name}' model output '{op}' not found in DUT ports")
                cmp_limbs += (port_widths[op] + 31) // 32
            max_limbs = max(max_limbs, cmp_limbs)
            _check_expr(rm.step_on, f"RefModel '{rm.entry}'.step_on")
            _check_expr(cmp_ir.emit_on, f"Compare '{cmp_ir.name}'.emit_on")
            _check_expr(cmp_ir.when, f"Compare '{cmp_ir.name}'.when")
            out_desc = ", ".join(rm.output_ports)
            w_cmp = sum(port_widths[op] for op in rm.output_ports)
            self.checkers.append(
                _CheckerMeta(cid, "compare", cmp_ir.name, f"model '{rm.entry}' vs ({out_desc})", w_cmp)
            )
            cid += 1

        for asrt in self.vir.assertions:
            _check_expr(asrt.expr, f"Assertion '{asrt.name}'")
            _check_expr(asrt.when, f"Assertion '{asrt.name}'.when")
            self.checkers.append(_CheckerMeta(cid, "assertion", asrt.name, f"assertion '{asrt.name}' failed", 32))
            cid += 1

        # Register RTL native $assert / $assume / $cover / $print cells
        r_asserts, r_assumes, r_covers, r_prints, _ = netlist.classified_formal_cells()
        self._rtl_asserts = list(r_asserts)
        self._rtl_assumes = list(r_assumes)
        self._rtl_covers = list(r_covers)
        self._rtl_prints = list(r_prints)
        for aname, _ in self._rtl_asserts:
            self.checkers.append(_CheckerMeta(cid, "rtl_assert", aname, f"RTL assert '{aname}' failed", 1))
            cid += 1

        # Register Actor runtime fault & static check() site checkers
        for art in self._actor_rt:
            att = art["att"]
            meta: ActorMeta = art["meta"]
            art["rt_cid"] = cid
            self.checkers.append(
                _CheckerMeta(
                    cid,
                    "actor_fault",
                    f"{att.name}.__runtime__",
                    f"actor '{att.name}' runtime fault",
                    64,
                    actual_signed=False,
                    expected_signed=False,
                    payload_width=64,
                )
            )
            cid += 1
            art["check_base_cid"] = cid
            if meta.has_std_header:
                fault_by_code = {fd.code: fd for fd in meta.fault_table}
                for site_idx, site_name in enumerate(meta.check_sites):
                    fd = fault_by_code.get(-16 - site_idx)
                    self.checkers.append(
                        _CheckerMeta(
                            cid,
                            "actor_check",
                            f"{att.name}.{site_name}",
                            fd.detail if fd is not None else f"actor '{att.name}' check '{site_name}' failed",
                            fd.payload_width if fd is not None else 64,
                            actual_signed=fd.actual_signed if fd is not None else False,
                            expected_signed=fd.expected_signed if fd is not None else False,
                            payload_width=fd.payload_width if fd is not None else 64,
                        )
                    )
                    cid += 1

        if self._actor_rt:
            max_limbs = max(max_limbs, 2)

        self.metric_layout = MetricLayout.from_vir(self.vir, num_rtl_asserts=len(self._rtl_asserts))
        self.total_cov_bins = self.vir.total_cov_bins() + len(self._rtl_covers) + len(self._rtl_prints)

        for cov in self.vir.coverpoints:
            _check_expr(cov.expr, f"Coverpoint '{cov.name}'")
            _check_expr(cov.when, f"Coverpoint '{cov.name}'.when")
            ew = expr_width(cov.expr, port_widths)
            if ew > 64:
                raise ValueError(f"Coverpoint '{cov.name}' expression width={ew} > 64 is not supported")
            if not cov.explicit_bins and ew > 1:
                raise ValueError(
                    f"Coverpoint '{cov.name}' has expression width={ew} > 1; explicit bins are required"
                )

        self.prev_ports = sorted(prev_set)
        self.prev_port_widths = {p: port_widths[p] for p in self.prev_ports}
        self.max_fail_limbs = max_limbs
        excluded_tape_ports = clk_ports | set(netlist.reset_aliases.keys())
        self.tape_schema = [
            {"name": p.name, "width": p.width, "limbs": (p.width + 31) // 32}
            for p in sorted(netlist.input_ports, key=lambda x: x.name)
            if p.name not in excluded_tape_ports
        ]
        self.tape_words_per_cycle = sum(int(e["limbs"]) for e in self.tape_schema)

    # === Keyed PRNG & Static Sampler Helpers ===

    def _emit_keyed_u32(
        self,
        k1: str,
        k2: str,
        stream_id: int,
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> str:
        """Stateless counter-based Philox4x32-10 PRNG mixing (%base_seed, %gid, k1, k2, stream_id) -> i32."""
        s_const = ((stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF
        c1 = next_ssa("krc")
        out = next_ssa("kro")
        lines.append(f"  {c1} = xor i32 {k2}, {s_const}")
        lines.append(f"  {out} = call fastcc i32 @rtljet_philox4x32_10(i32 {k1}, i32 {c1}, i32 %base_seed, i32 %gid)")
        return out

    def _emit_keyed_bits(
        self,
        width: int,
        k1: str,
        k2: str,
        stream_id: int,
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> str:
        """Generate an arbitrary-width i<width> random word from keyed PRNG."""
        n_limbs = (width + 31) // 32
        if n_limbs == 1:
            r32 = self._emit_keyed_u32(k1, k2, stream_id, lines, next_ssa)
            if width == 32:
                return r32
            tr = next_ssa("kbtr")
            lines.append(f"  {tr} = trunc i32 {r32} to i{width}")
            return tr
        acc = "0"
        for li in range(n_limbs):
            r32 = self._emit_keyed_u32(k1, k2, stream_id + li * 1009, lines, next_ssa)
            rem = min(32, width - li * 32)
            part = r32
            if rem < 32:
                m = (1 << rem) - 1
                pm = next_ssa("kbm")
                lines.append(f"  {pm} = and i32 {r32}, {m}")
                part = pm
            ext = next_ssa("kbz")
            lines.append(f"  {ext} = zext i32 {part} to i{width}")
            if li > 0:
                sh = next_ssa("kbs")
                lines.append(f"  {sh} = shl i{width} {ext}, {li * 32}")
                ext = sh
            if acc == "0":
                acc = ext
            else:
                nxt = next_ssa("kbo")
                lines.append(f"  {nxt} = or i{width} {acc}, {ext}")
                acc = nxt
        return acc

    def _apply_sampler(
        self,
        sampler: Sampler,
        raw: str,
        width: int,
        lines: list[str],
        next_ssa: Callable[[str], str],
        raw_width: int | None = None,
    ) -> str:
        rw = width if raw_width is None else raw_width
        mask_w = (1 << width) - 1
        if isinstance(sampler, FullRandom):
            if rw == width:
                return raw
            tr = next_ssa("sf_tr")
            lines.append(f"  {tr} = trunc i{rw} {raw} to i{width}")
            return tr
        if isinstance(sampler, Mask):
            base = raw
            if rw != width:
                tr = next_ssa("sm_tr")
                lines.append(f"  {tr} = trunc i{rw} {raw} to i{width}")
                base = tr
            m = sampler.mask & mask_w
            f = sampler.fixed_ones & mask_w
            a = next_ssa("sm_a")
            o = next_ssa("sm_o")
            lines.append(f"  {a} = and i{width} {base}, {m}")
            lines.append(f"  {o} = or i{width} {a}, {f}")
            return o
        if isinstance(sampler, Range):
            lo = sampler.lo & mask_w
            hi = sampler.hi & mask_w
            if lo == hi:
                c = next_ssa("sr_c")
                lines.append(f"  {c} = or i{width} {lo}, 0")
                return c
            span = hi - lo + 1
            if span == (1 << width):
                if rw == width:
                    return raw
                tr = next_ssa("sr_tr")
                lines.append(f"  {tr} = trunc i{rw} {raw} to i{width}")
                return tr
            rem = next_ssa("sr_r")
            res = next_ssa("sr_a")
            lines.append(f"  {rem} = urem i{rw} {raw}, {span}")
            lines.append(f"  {res} = add i{rw} {rem}, {lo}")
            if rw == width:
                return res
            tr = next_ssa("sr_o")
            lines.append(f"  {tr} = trunc i{rw} {res} to i{width}")
            return tr
        if isinstance(sampler, Weighted):
            total_w = sum(w for _, w in sampler.entries)
            # Always use full 32-bit random entropy for weight bucket selection (P0-8)
            if rw > 32:
                r32 = next_ssa("sw_tr")
                lines.append(f"  {r32} = trunc i{rw} {raw} to i32")
            elif rw < 32:
                r32 = next_ssa("sw_z")
                lines.append(f"  {r32} = zext i{rw} {raw} to i32")
            else:
                r32 = raw
            pick = next_ssa("sw_p")
            lines.append(f"  {pick} = urem i32 {r32}, {total_w}")
            cur = str(sampler.entries[-1][0] & mask_w)
            cum = 0
            # Build reverse select chain so first matching cumulative bucket wins
            thresholds: list[tuple[int, int]] = []
            for val, wt in sampler.entries[:-1]:
                cum += wt
                thresholds.append((cum, val & mask_w))
            for thresh, val in reversed(thresholds):
                c = next_ssa("sw_c")
                s = next_ssa("sw_s")
                lines.append(f"  {c} = icmp ult i32 {pick}, {thresh}")
                lines.append(f"  {s} = select i1 {c}, i{width} {val}, i{width} {cur}")
                cur = s
            return cur
        raise TypeError(f"Unsupported sampler: {sampler!r}")

    # === Codegen Hook Points for word.py ===

    def prepare_external_modules(self, *, use_llvm_link: bool = True) -> tuple[list[str], list[str]]:
        """Prepare pre-link namespaced RefModel & Actor modules and main-module `declare` lines.

        Exported entry symbols keep external linkage pre-link so `llvm-link` resolves them cleanly;
        internal helpers/globals/named structs are prefixed by content-hash `mod_id` and deduplicated.
        """
        self._use_llvm_link = use_llvm_link
        self._ref_sym_map.clear()
        self._external_decls.clear()
        self._linked_extra_modules.clear()

        if not use_llvm_link:
            for ci, cmp_ir in enumerate(self.vir.compares):
                self._ref_sym_map[ci] = (cmp_ir.model.entry, cmp_ir.model.reset_entry)
            return [], []

        # Pass 1: collect all requested exports per unique module hash (supports multiple entries from one module)
        mod_ir_by_hash: dict[str, str] = {}
        mod_exports: dict[str, dict[str, str]] = {}
        mod_decls: dict[str, dict[str, str]] = {}  # mhash -> {new_sym: declare_line}

        for ci, cmp_ir in enumerate(self.vir.compares):
            rm = cmp_ir.model
            ir_txt = rm.llvm_ir
            mhash = hashlib.sha256(ir_txt.encode("utf-8")).hexdigest()[:10]
            mod_ir_by_hash.setdefault(mhash, ir_txt)
            exp = mod_exports.setdefault(mhash, {})
            dmap = mod_decls.setdefault(mhash, {})
            new_entry = exp.setdefault(rm.entry, f"__rtljet_m{mhash}_{rm.entry}")
            param_sig = ", ".join(rm.entry_sig.param_types)
            dmap.setdefault(new_entry, f"declare {rm.entry_sig.ret_type} @{new_entry}({param_sig})")
            new_reset: str | None = None
            if rm.reset_entry is not None:
                new_reset = exp.setdefault(rm.reset_entry, f"__rtljet_m{mhash}_{rm.reset_entry}")
                dmap.setdefault(new_reset, f"declare void @{new_reset}(ptr)")
            self._ref_sym_map[ci] = (new_entry, new_reset)

        for art in self._actor_rt:
            am: ActorModel = art["model"]
            meta: ActorMeta = art["meta"]
            split_ir = am.resolve_gpu_split_ir()
            if split_ir is not None:
                ir_txt = split_ir
                arr_bytes = am.gpu_array_bytes
                ctx_bytes = am.gpu_scalar_state_bytes if am.gpu_scalar_state_bytes > 0 else meta.state_bytes
                chk_off = (
                    am.gpu_scalar_check_hits_offset
                    if am.gpu_scalar_state_bytes > 0
                    else meta.check_hits_offset
                )
                met_off = (
                    am.gpu_scalar_metric_deltas_offset
                    if am.gpu_scalar_state_bytes > 0
                    else meta.metric_deltas_offset
                )
            else:
                ir_txt = am.resolve_ir("gpu")
                arr_bytes = 0
                ctx_bytes = meta.state_bytes
                chk_off = meta.check_hits_offset
                met_off = meta.metric_deltas_offset
            has_rt = int(art.get("rt_param_count", 0)) > 0
            mhash = hashlib.sha256(ir_txt.encode("utf-8")).hexdigest()[:10]
            mod_ir_by_hash.setdefault(mhash, ir_txt)
            exp = mod_exports.setdefault(mhash, {})
            dmap = mod_decls.setdefault(mhash, {})
            new_init = exp.setdefault(meta.init_symbol, f"__rtljet_m{mhash}_{meta.init_symbol}")
            new_drive = exp.setdefault(meta.drive_symbol, f"__rtljet_m{mhash}_{meta.drive_symbol}")
            new_step = exp.setdefault(meta.step_symbol, f"__rtljet_m{mhash}_{meta.step_symbol}")
            init_sig = "(ptr, i64, ptr)" if arr_bytes > 0 else "(ptr, i64)"
            step_sig_parts = ["ptr", "ptr", "ptr"]
            if arr_bytes > 0:
                step_sig_parts.append("ptr")
            if has_rt:
                step_sig_parts.append("ptr")
            dmap.setdefault(new_init, f"declare void @{new_init}{init_sig}")
            dmap.setdefault(new_drive, f"declare void @{new_drive}(ptr, ptr)")
            dmap.setdefault(new_step, f"declare i32 @{new_step}({', '.join(step_sig_parts)})")
            art["init_sym"] = new_init
            art["drive_sym"] = new_drive
            art["step_sym"] = new_step
            art["ctx_bytes"] = ctx_bytes
            art["arr_bytes"] = arr_bytes
            art["check_hits_offset"] = chk_off
            art["metric_deltas_offset"] = met_off

        # Pass 2: namespace each unique module once with its complete export map
        decls: list[str] = []
        linked_irs: list[str] = []
        for mhash, ir_txt in mod_ir_by_hash.items():
            linked_irs.append(namespace_llvm_module(ir_txt, mhash, mod_exports[mhash]))
            decls.extend(mod_decls[mhash].values())

        self._external_decls = decls
        self._linked_extra_modules = linked_irs
        return decls, linked_irs

    def emit_globals(self) -> tuple[list[str], str]:
        """Return (extra_shmem_globals, external_ir_or_decls_block)."""
        smem: list[str] = []
        if self.use_block_fail_reduce:
            smem.append("@sh_fail_key = internal addrspace(3) global i64 undef, align 8")
            smem.append("@sh_fail_cnt = internal addrspace(3) global i32 undef, align 4")
        if self.total_cov_bins > 0:
            smem.append(
                f"@sh_cov = internal addrspace(3) global [{self.total_cov_bins} x i32] undef, align 4"
            )

        if self._use_llvm_link:
            decl_lines = list(self._external_decls)
            if self.needs_memset_decl:
                decl_lines.append("declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1 immarg)")
            return smem, "\n".join(decl_lines)

        # Legacy inline text concatenation path (e.g. warp-kway): deduplicate intrinsic declarations
        seen_ir: set[str] = set()
        seen_entries: dict[str, str] = {}
        ir_blocks: list[str] = []
        seen_intrinsic_decls: set[str] = set()
        intrinsic_decl_lines: list[str] = []
        if self.needs_memset_decl:
            seen_intrinsic_decls.add("@llvm.memset.p0.i32")
            intrinsic_decl_lines.append(
                "declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1 immarg)"
            )
        for cmp_ir in self.vir.compares:
            ir_txt = cmp_ir.model.llvm_ir
            entry_name = cmp_ir.model.entry
            if entry_name in seen_entries and seen_entries[entry_name] != ir_txt:
                raise ValueError(
                    f"Duplicate RefModel function '@{entry_name}' across distinct LLVM IR modules"
                )
            seen_entries[entry_name] = ir_txt
            if ir_txt not in seen_ir:
                seen_ir.add(ir_txt)
                filtered_lines: list[str] = []
                for ln in ir_txt.splitlines():
                    s = ln.strip()
                    if s.startswith("declare ") and ("@llvm.memset." in s or "@llvm.memcpy." in s):
                        key = "@llvm.memset.p0.i32" if "@llvm.memset.p0.i32" in s else (
                            "@llvm.memcpy.p0.p0.i32" if "@llvm.memcpy.p0.p0.i32" in s else s
                        )
                        if key not in seen_intrinsic_decls:
                            seen_intrinsic_decls.add(key)
                            intrinsic_decl_lines.append(ln)
                        continue
                    filtered_lines.append(ln)
                ir_blocks.append("\n".join(filtered_lines))
        all_blocks = (["\n".join(intrinsic_decl_lines)] if intrinsic_decl_lines else []) + ir_blocks
        return smem, "\n\n".join(all_blocks)

    def emit_entry_pre_bounds(self) -> list[str]:
        """Initialize block-level SharedMem (@sh_fail_key/@sh_fail_cnt and @sh_cov) BEFORE in_bounds."""
        if not self.needs_block_barrier:
            return []
        lines: list[str] = []
        if self.use_block_fail_reduce:
            lines.extend([
                "  %sf_is0 = icmp eq i32 %tid, 0",
                "  br i1 %sf_is0, label %shfail_init, label %shfail_init_done",
                "shfail_init:",
                "  store i64 -1, ptr addrspace(3) @sh_fail_key, align 8",
                "  store i32 0, ptr addrspace(3) @sh_fail_cnt, align 4",
                "  br label %shfail_init_done",
                "shfail_init_done:",
            ])
        if self.total_cov_bins > 0:
            n = self.total_cov_bins
            pred_lbl = "shfail_init_done" if self.use_block_fail_reduce else "entry"
            lines.extend([
                "  br label %shcov_zero_hdr",
                "shcov_zero_hdr:",
                f"  %scz_i = phi i32 [ %tid, %{pred_lbl} ], [ %scz_next, %shcov_zero_body ]",
                f"  %scz_ok = icmp ult i32 %scz_i, {n}",
                "  br i1 %scz_ok, label %shcov_zero_body, label %shcov_zero_done",
                "shcov_zero_body:",
                f"  %scz_p = getelementptr inbounds [{n} x i32], ptr addrspace(3) @sh_cov, i32 0, i32 %scz_i",
                "  store i32 0, ptr addrspace(3) %scz_p, align 4",
                "  %scz_next = add i32 %scz_i, %bdim",
                "  br label %shcov_zero_hdr",
                "shcov_zero_done:",
            ])
        lines.append("  call void @llvm.nvvm.barrier0()")
        return lines

    def emit_entry_allocas(self) -> list[str]:
        """Emit static allocas in %entry so LLVM SROA promotes all state/output slots to registers."""
        assert self._netlist is not None
        lines: list[str] = []
        for ci, cmp_ir in enumerate(self.vir.compares):
            rm = cmp_ir.model
            if rm.state_bytes > 0:
                lines.append(f"  %rm_state_{ci} = alloca [{rm.state_bytes} x i8], align 8")
            if rm.out_mode == "out_ptrs":
                for oi, op in enumerate(rm.output_ports):
                    ow = max(64, self._netlist.ports[op].width)
                    lines.append(f"  %rm_out_{ci}_{oi} = alloca i{ow}, align 8")
        for art in self._actor_rt:
            ai = art["idx"]
            meta: ActorMeta = art["meta"]
            ctx_bytes = int(art.get("ctx_bytes", meta.state_bytes))
            lines.append(f"  %act_ctx_{ai} = alloca [{ctx_bytes} x i8], align 16")
            arr_bytes = int(art.get("arr_bytes", 0))
            if arr_bytes > 0:
                lines.append(f"  %act_arr_{ai} = alloca [{arr_bytes} x i8], align 16")
            in_sz = max(8, meta.in_struct_bytes)
            out_sz = max(8, meta.out_struct_bytes)
            lines.append(f"  %act_in_{ai} = alloca [{in_sz} x i8], align 8")
            lines.append(f"  %act_out_{ai} = alloca [{out_sz} x i8], align 8")
        return lines

    def emit_init(self) -> list[str]:
        """Emit exact-aligned llvm.memset zero-initialization and initial reset/init calls in %init."""
        assert self._netlist is not None
        lines: list[str] = []
        for ci, cmp_ir in enumerate(self.vir.compares):
            rm = cmp_ir.model
            _, reset_sym = self._ref_sym_map.get(ci, (rm.entry, rm.reset_entry))
            if rm.state_bytes > 0:
                lines.append(
                    f"  call void @llvm.memset.p0.i32(ptr align 8 %rm_state_{ci}, i8 0, i32 {rm.state_bytes}, i1 false)"
                )
                if reset_sym is not None:
                    lines.append(f"  call void @{reset_sym}(ptr %rm_state_{ci})")
            if rm.out_mode == "out_ptrs":
                for oi, op in enumerate(rm.output_ports):
                    ow = max(64, self._netlist.ports[op].width)
                    lines.append(f"  store i{ow} 0, ptr %rm_out_{ci}_{oi}, align 8")

        for art in self._actor_rt:
            ai = art["idx"]
            att = art["att"]
            meta: ActorMeta = art["meta"]
            s_mix = ((att.stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF
            ctx_bytes = int(art.get("ctx_bytes", meta.state_bytes))
            in_sz = max(8, meta.in_struct_bytes)
            out_sz = max(8, meta.out_struct_bytes)
            lines.append(f"  call void @llvm.memset.p0.i32(ptr align 16 %act_ctx_{ai}, i8 0, i32 {ctx_bytes}, i1 false)")
            lines.append(f"  call void @llvm.memset.p0.i32(ptr align 8 %act_in_{ai}, i8 0, i32 {in_sz}, i1 false)")
            lines.append(f"  call void @llvm.memset.p0.i32(ptr align 8 %act_out_{ai}, i8 0, i32 {out_sz}, i1 false)")
            lines.append(f"  %act_k0_{ai} = xor i32 %base_seed, {s_mix}")
            lines.append(f"  %act_k0_64_{ai} = zext i32 %act_k0_{ai} to i64")
            lines.append(f"  %act_gid64_{ai} = zext i32 %gid to i64")
            lines.append(f"  %act_gidsh_{ai} = shl i64 %act_gid64_{ai}, 32")
            lines.append(f"  %act_seed_{ai} = or i64 %act_k0_64_{ai}, %act_gidsh_{ai}")
            if int(art.get("arr_bytes", 0)) > 0:
                lines.append(f"  call void @{art['init_sym']}(ptr %act_ctx_{ai}, i64 %act_seed_{ai}, ptr %act_arr_{ai})")
            else:
                lines.append(f"  call void @{art['init_sym']}(ptr %act_ctx_{ai}, i64 %act_seed_{ai})")
        return lines

    def _emit_unpack_port_from_struct(
        self,
        struct_ptr: str,
        pf: Any,
        dut_width: int,
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> str:
        """Load an ActorPortField from %act_in_{ai} and mask/truncate to i<dut_width>."""
        if dut_width > 64:
            limbs = (dut_width + 31) // 32
            acc = "0"
            for li in range(limbs):
                gp = next_ssa("auig")
                lv = next_ssa("auil")
                lines.append(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {pf.offset + li * 4}")
                lines.append(f"  {lv} = load i32, ptr {gp}, align 4")
                rem = min(32, dut_width - li * 32)
                cur = lv
                if rem < 32:
                    m = (1 << rem) - 1
                    mv = next_ssa("auim")
                    lines.append(f"  {mv} = and i32 {lv}, {m}")
                    cur = mv
                ze = next_ssa("auiz")
                lines.append(f"  {ze} = zext i32 {cur} to i{dut_width}")
                if li > 0:
                    sh = next_ssa("auis")
                    lines.append(f"  {sh} = shl i{dut_width} {ze}, {li * 32}")
                    ze = sh
                if acc == "0":
                    acc = ze
                else:
                    nx = next_ssa("auio")
                    lines.append(f"  {nx} = or i{dut_width} {acc}, {ze}")
                    acc = nx
            return acc
        sb = pf.storage_bytes
        sb_bits = sb * 8
        gp = next_ssa("auig")
        lv = next_ssa("auil")
        lines.append(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {pf.offset}")
        lines.append(f"  {lv} = load i{sb_bits}, ptr {gp}, align {pf.align}")
        if sb_bits == dut_width:
            return lv
        if sb_bits > dut_width:
            tr = next_ssa("auit")
            lines.append(f"  {tr} = trunc i{sb_bits} {lv} to i{dut_width}")
            return tr
        ze = next_ssa("auiz")
        lines.append(f"  {ze} = zext i{sb_bits} {lv} to i{dut_width}")
        return ze

    def _emit_pack_port_to_struct(
        self,
        struct_ptr: str,
        pf: Any,
        val_ssa: str,
        dut_width: int,
        dut_signed: bool,
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> None:
        """Pack an i<dut_width> DUT port value into %act_in_{ai} or %act_out_{ai} (with top-limb mask)."""
        if dut_width > 64:
            limbs = self._split_to_limbs(val_ssa, dut_width, lines, next_ssa)
            # _split_to_limbs already masks top limb to (1 << rem) - 1 via trunc/zext
            for li, lval in enumerate(limbs):
                gp = next_ssa("apog")
                lines.append(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {pf.offset + li * 4}")
                lines.append(f"  store i32 {lval}, ptr {gp}, align 4")
            return
        sb = pf.storage_bytes
        sb_bits = sb * 8
        gp = next_ssa("apog")
        lines.append(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {pf.offset}")
        if dut_width == sb_bits:
            sv = val_ssa
        elif dut_width > sb_bits:
            sv = next_ssa("apot")
            lines.append(f"  {sv} = trunc i{dut_width} {val_ssa} to i{sb_bits}")
        else:
            op = "sext" if (pf.signed and dut_signed) else "zext"
            sv = next_ssa("apoe")
            lines.append(f"  {sv} = {op} i{dut_width} {val_ssa} to i{sb_bits}")
        lines.append(f"  store i{sb_bits} {sv}, ptr {gp}, align {pf.align}")

    def emit_inputs(
        self,
        netlist: Netlist,
        clk_name: str | None,
        rst_name: str | None,
        bind_bits: Callable[[list[int | str], str, int], None],
        next_ssa: Callable[[str], str],
        eff_reset_val: str | None = None,
    ) -> list[str]:
        """Emit input port stimulus generation for all DUT input ports (strictly single basic block)."""
        lines: list[str] = []
        port_vals: dict[str, tuple[str, int]] = {}

        # 0. Attached Actors Phase A: strictly Moore, non-failable void actor_drive(ctx, act_in) + branchless reset override
        if self._actor_rt:
            not_act_rst = next_ssa("anact")
            lines.append(f"  {not_act_rst} = xor i1 %is_active, 1")
            for art in self._actor_rt:
                ai = art["idx"]
                att = art["att"]
                meta: ActorMeta = art["meta"]
                pmap: dict[str, str] = art["port_map"]
                lines.append(f"  call void @{art['drive_sym']}(ptr %act_ctx_{ai}, ptr %act_in_{ai})")
                drv_rst = (
                    eff_reset_val
                    if (att.reset_policy == "effective" and eff_reset_val is not None)
                    else not_act_rst
                )
                for pf in meta.drive_fields:
                    dut_p = pmap[pf.name]
                    w_dut = netlist.ports[dut_p].width
                    raw_v = self._emit_unpack_port_from_struct(f"%act_in_{ai}", pf, w_dut, lines, next_ssa)
                    rval = pf.reset_val & ((1 << w_dut) - 1)
                    sel_v = next_ssa("adrv")
                    lines.append(f"  {sel_v} = select i1 {drv_rst}, i{w_dut} {rval}, i{w_dut} {raw_v}")
                    port_vals[dut_p] = (sel_v, w_dut)

        # 1. Stream drivers (valid/ready handshake)
        self._drv_rt.clear()
        for di, drv in enumerate(self.vir.stream_drivers):
            w = drv.width
            raw_w = max(w, 32) if isinstance(drv.sampler, (Weighted, Range)) else w
            raw = self._emit_keyed_bits(raw_w, f"%drv_{di}_fidx", f"%drv_{di}_widx", drv.stream_id, lines, next_ssa)
            new_data = self._apply_sampler(drv.sampler, raw, w, lines, next_ssa, raw_width=raw_w)
            new_last = next_ssa("dnl")
            new_first = next_ssa("dnf")
            lines.append(f"  {new_last} = icmp eq i32 %drv_{di}_widx, {drv.last_index}")
            lines.append(f"  {new_first} = icmp eq i32 %drv_{di}_widx, 0")

            if drv.bubble_prob > 0.0:
                thresh = min(0xFFFFFFFF, max(1, int(round(drv.bubble_prob * 4294967296.0))))
                b_rng = self._emit_keyed_u32("%cyc", "305419896", drv.stream_id + 7919, lines, next_ssa)
                is_bub = next_ssa("dbub")
                fresh_v = next_ssa("dfv")
                lines.append(f"  {is_bub} = icmp ult i32 {b_rng}, {thresh}")
                lines.append(f"  {fresh_v} = xor i1 {is_bub}, 1")
            else:
                fresh_v = "true"

            act_v = next_ssa("dav")
            cur_v = next_ssa("dcv")
            cur_da = next_ssa("dcda")
            cur_d = next_ssa("dcd")
            cur_la = next_ssa("dcla")
            cur_l = next_ssa("dcl")
            cur_fa = next_ssa("dcfa")
            cur_f = next_ssa("dcf")
            cur_ia = next_ssa("dcia")
            cur_i = next_ssa("dci")
            lines.append(f"  {act_v} = select i1 %drv_{di}_hold, i1 true, i1 {fresh_v}")
            lines.append(f"  {cur_v} = and i1 %is_active, {act_v}")
            lines.append(f"  {cur_da} = select i1 %drv_{di}_hold, i{w} %drv_{di}_hdata, i{w} {new_data}")
            lines.append(f"  {cur_d} = select i1 {cur_v}, i{w} {cur_da}, i{w} 0")
            lines.append(f"  {cur_la} = select i1 %drv_{di}_hold, i1 %drv_{di}_hlast, i1 {new_last}")
            lines.append(f"  {cur_l} = and i1 {cur_v}, {cur_la}")
            lines.append(f"  {cur_fa} = select i1 %drv_{di}_hold, i1 %drv_{di}_hfirst, i1 {new_first}")
            lines.append(f"  {cur_f} = and i1 {cur_v}, {cur_fa}")
            lines.append(f"  {cur_ia} = select i1 %drv_{di}_hold, i32 %drv_{di}_hidx, i32 %drv_{di}_widx")
            lines.append(f"  {cur_i} = select i1 {cur_v}, i32 {cur_ia}, i32 0")

            port_vals[drv.port] = (cur_d, w)
            if drv.valid_port is not None:
                port_vals[drv.valid_port] = (cur_v, 1)
            for sb_port, sb_kind in drv.sideband:
                sb_w = netlist.ports[sb_port].width
                if sb_kind == "last":
                    port_vals[sb_port] = (cur_l, 1)
                elif sb_kind == "first":
                    port_vals[sb_port] = (cur_f, 1)
                else:
                    if sb_w == 32:
                        port_vals[sb_port] = (cur_i, 32)
                    elif sb_w < 32:
                        tr = next_ssa("dsbi")
                        lines.append(f"  {tr} = trunc i32 {cur_i} to i{sb_w}")
                        port_vals[sb_port] = (tr, sb_w)
                    else:
                        ze = next_ssa("dsbi")
                        lines.append(f"  {ze} = zext i32 {cur_i} to i{sb_w}")
                        port_vals[sb_port] = (ze, sb_w)

            self._drv_rt.append(_DriverRuntime(di, drv, cur_v, cur_d, cur_l, cur_f, cur_i))


        # 3. Shared StimulusPlan drives ready / const / input_constraints / undriven deterministically
        stim_plan = build_stimulus_plan(self.vir, netlist, clk_name, rst_name)
        for entry in stim_plan.entries:
            pname = entry.port_name
            w = entry.width
            if entry.kind == "ready":
                if entry.ready_prob <= 0.0:
                    rv = "false"
                elif entry.ready_prob >= 1.0:
                    rv = "%is_active"
                else:
                    thresh = min(0xFFFFFFFF, max(1, int(round(entry.ready_prob * 4294967296.0))))
                    rr = self._emit_keyed_u32("%cyc", "19088743", entry.ready_stream_id, lines, next_ssa)
                    rc = next_ssa("rdyc")
                    rv = next_ssa("rdyv")
                    lines.append(f"  {rc} = icmp ult i32 {rr}, {thresh}")
                    lines.append(f"  {rv} = and i1 %is_active, {rc}")
                port_vals[pname] = (rv, 1)
            elif entry.kind == "const":
                cv = next_ssa("inc")
                lines.append(f"  {cv} = or i{w} {entry.const_val}, 0")
                port_vals[pname] = (cv, w)
            elif entry.kind == "undriven_zero":
                cv = next_ssa("inz")
                lines.append(f"  {cv} = or i{w} 0, 0")
                port_vals[pname] = (cv, w)
            elif entry.kind == "constraint":
                assert entry.constraint is not None
                skey = (0xC0570000 + entry.constraint_idx * 31337) & 0xFFFFFFFF
                cv = emit_constrained_word_llvm(entry.constraint, w, skey, lines, next_ssa)
                port_vals[pname] = (cv, w)
            elif entry.kind == "undriven":
                cidx = entry.undriven_chunk_idx
                uv = self._emit_keyed_bits(w, "%cyc", str(cidx + 1), 0x5A5A + cidx, lines, next_ssa)
                port_vals[pname] = (uv, w)


        # 5. Bind all input ports
        clk_ports = netlist.all_clock_port_names(clk_name)
        rst_ports = netlist.all_reset_port_names(rst_name)
        self._bound_input_vals.clear()
        for port in sorted(netlist.input_ports, key=lambda p: p.name):
            if port.name in clk_ports:
                continue
            if port.name in rst_ports:
                bind_bits(port.bits, "%in_reset_bit", 1)
                self._bound_input_vals[port.name] = ("%in_reset_bit", 1)
                continue
            w = port.width
            val_ssa, _ = port_vals[port.name]


            bind_bits(port.bits, val_ssa, w)
            self._bound_input_vals[port.name] = (val_ssa, w)

        return lines

    def emit_tape_record(
        self,
        next_ssa: Callable[[str], str],
        start_label: str,
    ) -> tuple[list[str], str]:
        """Emit optional per-cycle pin tape recording when %gid == %tape_inst_id and %tape_out != null."""
        if self.tape_words_per_cycle == 0:
            return [], start_label
        lines: list[str] = []
        wr_lbl = self._new_label("tape_wr")
        done_lbl = self._new_label("tape_done")
        eq_id = next_ssa("tidm")
        ptr_ok = next_ssa("tptr")
        do_wr = next_ssa("tdow")
        lines.append(f"  {eq_id} = icmp eq i32 %gid, %tape_inst_id")
        lines.append(f"  {ptr_ok} = icmp ne ptr addrspace(1) %tape_out, null")
        lines.append(f"  {do_wr} = and i1 {eq_id}, {ptr_ok}")
        lines.append(f"  br i1 {do_wr}, label %{wr_lbl}, label %{done_lbl}")
        lines.append(f"{wr_lbl}:")
        cyc64 = next_ssa("tcyc")
        base64 = next_ssa("tbase")
        lines.append(f"  {cyc64} = zext i32 %cyc to i64")
        lines.append(f"  {base64} = mul i64 {cyc64}, {self.tape_words_per_cycle}")
        off = 0
        for entry in self.tape_schema:
            pname = str(entry["name"])
            val_ssa, w = self._bound_input_vals[pname]
            limbs = self._split_to_limbs(val_ssa, w, lines, next_ssa)
            for lval in limbs:
                idx64 = next_ssa("tidx")
                gp = next_ssa("tgp")
                lines.append(f"  {idx64} = add i64 {base64}, {off}")
                lines.append(f"  {gp} = getelementptr inbounds i32, ptr addrspace(1) %tape_out, i64 {idx64}")
                lines.append(f"  store i32 {lval}, ptr addrspace(1) {gp}, align 4")
                off += 1
        lines.append(f"  br label %{done_lbl}")
        lines.append(f"{done_lbl}:")
        return lines, done_lbl

    def _split_to_limbs(
        self,
        val: str,
        width: int,
        lines: list[str],
        next_ssa: Callable[[str], str],
    ) -> list[str]:
        """Split an arbitrary-width i<width> SSA value into ceil(width/32) little-endian i32 limbs."""
        n_limbs = (width + 31) // 32
        limbs: list[str] = []
        for li in range(n_limbs):
            shift = li * 32
            rem = min(32, width - shift)
            cur = val
            if shift > 0:
                sh = next_ssa("lsh")
                lines.append(f"  {sh} = lshr i{width} {cur}, {shift}")
                cur = sh
            if width > rem:
                tr = next_ssa("ltr")
                lines.append(f"  {tr} = trunc i{width} {cur} to i{rem}")
                cur = tr
            if rem < 32:
                ze = next_ssa("lze")
                lines.append(f"  {ze} = zext i{rem} {cur} to i32")
                cur = ze
            limbs.append(cur)
        return limbs

    def emit_post_comb(
        self,
        netlist: Netlist,
        assemble_bits: Callable[[list[int | str]], tuple[str, int]],
        resize_val: Callable[[tuple[str, int], int, bool], str],
        next_ssa: Callable[[str], str],
        start_label: str = "loop",
        eff_reset_val: str | None = None,
        active_unfrozen_val: str = "%is_active",
        clk_bit_to_en: dict[int, str | None] | None = None,
    ) -> tuple[list[str], str]:
        """Emit post-combinational driver updates, RefModel steps, compares, assertions, coverage."""
        lines: list[str] = []
        self._cur_label = start_label
        port_cache: dict[str, tuple[str, int]] = {}

        def get_port(pname: str) -> tuple[str, int]:
            if pname not in port_cache:
                pinfo = netlist.ports[pname]
                port_cache[pname] = assemble_bits(pinfo.bits)
            return port_cache[pname]

        def get_prev(pname: str) -> tuple[str, int]:
            return (f"%prev_{pname}", self.prev_port_widths[pname])

        def _formal_clk_en(fcell: Any) -> str | None:
            if not clk_bit_to_en:
                return None
            if fcell.cell_type in ("$check", "$print") and parse_param_int(fcell.parameters.get("TRG_ENABLE", 0)):
                trg_bits = fcell.connections.get("TRG", [])
                if len(trg_bits) == 1 and isinstance(trg_bits[0], int):
                    return clk_bit_to_en.get(trg_bits[0])
            return None

        # 0. Evaluate RTL $assume cells FIRST — violating an assume marks this instance invalid
        #    and stops all subsequent failure, measure, compare, driver-eff, and coverage counting!
        self._rtl_assume_bad_next = None
        inst_valid = "true"
        if self._rtl_assumes:
            bad_now = "false"
            for _, acell in self._rtl_assumes:
                a_v = assemble_bits(acell.connections.get("A", ["1"]))[0]
                en_v = assemble_bits(acell.connections.get("EN", ["1"]))[0]
                f_ck = _formal_clk_en(acell)
                if f_ck is not None:
                    en_ck = next_ssa("rasck")
                    lines.append(f"  {en_ck} = and i1 {en_v}, {f_ck}")
                    en_v = en_ck
                na = next_ssa("rasna")
                g1 = next_ssa("rasg1")
                v1 = next_ssa("rasv")
                lines.append(f"  {na} = xor i1 {a_v}, 1")
                lines.append(f"  {g1} = and i1 {active_unfrozen_val}, {en_v}")
                lines.append(f"  {v1} = and i1 {g1}, {na}")
                if bad_now == "false":
                    bad_now = v1
                else:
                    bo = next_ssa("rasbo")
                    lines.append(f"  {bo} = or i1 {bad_now}, {v1}")
                    bad_now = bo
            bad_nxt = next_ssa("rasbn")
            iv_v = next_ssa("rasiv")
            lines.append(f"  {bad_nxt} = or i1 %rtl_assumed_bad, {bad_now}")
            lines.append(f"  {iv_v} = xor i1 {bad_nxt}, 1")
            self._rtl_assume_bad_next = bad_nxt
            inst_valid = iv_v

        # 1. Stream driver handshake next-states (ready is now known from DUT comb eval!)
        self._drv_next.clear()
        self._drv_eff_next.clear()
        for rt in self._drv_rt:
            di = rt.idx
            drv = rt.ir
            w = drv.width
            if drv.ready_port is not None:
                rdy_v, _ = get_port(drv.ready_port)
            else:
                rdy_v = "true"
            fire = next_ssa("dfire")
            nrdy = next_ssa("dnrdy")
            stall = next_ssa("dstall")
            nhold = next_ssa("dnhold")
            nhdata = next_ssa("dnhd")
            nhlast = next_ssa("dnhl")
            nhfirst = next_ssa("dnhf")
            nhidx = next_ssa("dnhi")
            winc = next_ssa("dwinc")
            wrap = next_ssa("dwrap")
            wfire = next_ssa("dwf")
            nw_act = next_ssa("dnwa")
            nwidx = next_ssa("dnw")
            finc = next_ssa("dfinc")
            ffire = next_ssa("dff")
            nf_act = next_ssa("dnfa")
            nfidx = next_ssa("dnf")

            lines.append(f"  {fire} = and i1 {rt.cur_valid}, {rdy_v}")
            lines.append(f"  {nrdy} = xor i1 {rdy_v}, 1")
            lines.append(f"  {stall} = and i1 {rt.cur_valid}, {nrdy}")
            lines.append(f"  {nhold} = and i1 %is_active, {stall}")
            lines.append(f"  {nhdata} = select i1 {stall}, i{w} {rt.cur_data}, i{w} %drv_{di}_hdata")
            lines.append(f"  {nhlast} = select i1 {stall}, i1 {rt.cur_last}, i1 %drv_{di}_hlast")
            lines.append(f"  {nhfirst} = select i1 {stall}, i1 {rt.cur_first}, i1 %drv_{di}_hfirst")
            lines.append(f"  {nhidx} = select i1 {stall}, i32 {rt.cur_idx}, i32 %drv_{di}_hidx")
            lines.append(f"  {winc} = add i32 %drv_{di}_widx, 1")
            lines.append(f"  {wrap} = icmp eq i32 {winc}, {drv.count}")
            lines.append(f"  {wfire} = select i1 {wrap}, i32 0, i32 {winc}")
            lines.append(f"  {nw_act} = select i1 {fire}, i32 {wfire}, i32 %drv_{di}_widx")
            lines.append(f"  {nwidx} = select i1 %is_active, i32 {nw_act}, i32 0")
            lines.append(f"  {finc} = add i32 %drv_{di}_fidx, 1")
            lines.append(f"  {ffire} = select i1 {wrap}, i32 {finc}, i32 %drv_{di}_fidx")
            lines.append(f"  {nf_act} = select i1 {fire}, i32 {ffire}, i32 %drv_{di}_fidx")
            lines.append(f"  {nfidx} = select i1 %is_active, i32 {nf_act}, i32 0")

            d_gv = rt.cur_valid
            d_av = fire
            if active_unfrozen_val != "%is_active":
                d_gv0 = next_ssa("dguf")
                d_av0 = next_ssa("dauf")
                lines.append(f"  {d_gv0} = and i1 {d_gv}, {active_unfrozen_val}")
                lines.append(f"  {d_av0} = and i1 {d_av}, {active_unfrozen_val}")
                d_gv, d_av = d_gv0, d_av0
            if inst_valid != "true":
                d_gv = next_ssa("dgiv")
                d_av = next_ssa("daiv")
                lines.append(f"  {d_gv} = and i1 {d_gv}, {inst_valid}")
                lines.append(f"  {d_av} = and i1 {d_av}, {inst_valid}")
            d_g32 = next_ssa("dg32")
            d_a32 = next_ssa("da32")
            d_gn = next_ssa("dgn")
            d_an = next_ssa("dan")
            lines.append(f"  {d_g32} = zext i1 {d_gv} to i32")
            lines.append(f"  {d_a32} = zext i1 {d_av} to i32")
            lines.append(f"  {d_gn} = add i32 %drv_{di}_eff_gen, {d_g32}")
            lines.append(f"  {d_an} = add i32 %drv_{di}_eff_acc, {d_a32}")
            self._drv_eff_next.append({"gen": d_gn, "acc": d_an})

            self._drv_next.append({
                "hold": nhold,
                "hdata": nhdata,
                "hlast": nhlast,
                "hfirst": nhfirst,
                "hidx": nhidx,
                "widx": nwidx,
                "fidx": nfidx,
            })


        # Track failure signals across compares & assertions
        active_cyc = next_ssa("acyc")
        lines.append(f"  {active_cyc} = sub i32 %cyc, {self.vir.reset_cycles}")

        fail_now = "false"
        fail_cid = "0"
        fail_sub = "0"
        fail_act_limbs = ["0"] * self.max_fail_limbs
        fail_exp_limbs = ["0"] * self.max_fail_limbs

        def _merge_fail(
            trig: str,
            cid_val: int | str,
            sub_val: str,
            act_l: list[str],
            exp_l: list[str],
        ) -> None:
            nonlocal fail_now, fail_cid, fail_sub, fail_act_limbs, fail_exp_limbs
            if inst_valid != "true":
                gt = next_ssa("fgt")
                lines.append(f"  {gt} = and i1 {trig}, {inst_valid}")
                trig = gt
            padded_act = (act_l + ["0"] * self.max_fail_limbs)[: self.max_fail_limbs]
            padded_exp = (exp_l + ["0"] * self.max_fail_limbs)[: self.max_fail_limbs]
            if fail_now == "false":
                fail_now = trig
                fail_cid = str(cid_val)
                fail_sub = sub_val
                fail_act_limbs = padded_act
                fail_exp_limbs = padded_exp
                return
            not_p = next_ssa("fnp")
            take = next_ssa("ftk")
            new_fn = next_ssa("ffn")
            new_cid = next_ssa("fcid")
            new_sub = next_ssa("fsub")
            lines.append(f"  {not_p} = xor i1 {fail_now}, 1")
            lines.append(f"  {take} = and i1 {not_p}, {trig}")
            lines.append(f"  {new_fn} = or i1 {fail_now}, {trig}")
            lines.append(f"  {new_cid} = select i1 {take}, i32 {cid_val}, i32 {fail_cid}")
            lines.append(f"  {new_sub} = select i1 {take}, i32 {sub_val}, i32 {fail_sub}")
            new_al: list[str] = []
            new_el: list[str] = []
            for li in range(self.max_fail_limbs):
                al = next_ssa("fal")
                el = next_ssa("fel")
                lines.append(f"  {al} = select i1 {take}, i32 {padded_act[li]}, i32 {fail_act_limbs[li]}")
                lines.append(f"  {el} = select i1 {take}, i32 {padded_exp[li]}, i32 {fail_exp_limbs[li]}")
                new_al.append(al)
                new_el.append(el)
            fail_now, fail_cid, fail_sub = new_fn, new_cid, new_sub
            fail_act_limbs, fail_exp_limbs = new_al, new_el

        # 1d. Priority 1: Attached Actors Phase B (repack final %dut_in, pack %dut_out, reset/step, hits, faults)
        self._actor_done_next.clear()
        self._actor_epoch_next.clear()
        self._actor_chk_hits_next.clear()
        self._actor_metric_next.clear()
        port_signed = {p.name: p.signed for p in netlist.ports.values()}
        if self._actor_rt:
            not_act_p = next_ssa("apnact")
            lines.append(f"  {not_act_p} = xor i1 %is_active, 1")
            for art in self._actor_rt:
                ai = art["idx"]
                att = art["att"]
                meta: ActorMeta = art["meta"]
                pmap: dict[str, str] = art["port_map"]

                # Repack final effective driven inputs (after masking/reset override/fault hooks) into %act_in_{ai}
                for pf in meta.drive_fields:
                    dut_p = pmap[pf.name]
                    val_ssa, w_dut = self._bound_input_vals[dut_p]
                    self._emit_pack_port_to_struct(
                        f"%act_in_{ai}", pf, val_ssa, w_dut, port_signed.get(dut_p, False), lines, next_ssa
                    )
                # Pack post-comb observe ports into %act_out_{ai}
                for pf in meta.observe_fields:
                    dut_p = pmap[pf.name]
                    val_ssa, w_dut = get_port(dut_p)
                    self._emit_pack_port_to_struct(
                        f"%act_out_{ai}", pf, val_ssa, w_dut, port_signed.get(dut_p, False), lines, next_ssa
                    )

                raw_step_rst = (
                    eff_reset_val
                    if (att.reset_policy == "effective" and eff_reset_val is not None)
                    else not_act_p
                )
                # P0-A: Standard-header actors are already cleanly initialized in %init and have
                # strictly read-only Moore drive(). Unless mid-simulation reset is enabled for this
                # actor, re-running memset+init inside %loop during initial reset cycles is redundant
                # and injects large memset/memcpy blocks into the hot loop.
                needs_inloop_rst = (
                    (self.vir.mid_reset_prob > 0.0 and att.reset_policy == "effective")
                    or (not meta.has_std_header)
                )
                pre_lbl = self._cur_label
                rst_lbl = self._new_label(f"act_rst_{ai}")
                chk_done_lbl = self._new_label(f"act_chkd_{ai}")
                step_lbl = self._new_label(f"act_step_{ai}")
                cont_lbl = self._new_label(f"act_cont_{ai}")

                if needs_inloop_rst:
                    if self.vir.stop_on_all_done:
                        not_frz_r = next_ssa("anfrz")
                        step_rst = next_ssa("asrst")
                        lines.append(f"  {not_frz_r} = xor i1 %v_lane_frozen, 1")
                        lines.append(f"  {step_rst} = and i1 {raw_step_rst}, {not_frz_r}")
                    else:
                        step_rst = raw_step_rst

                    lines.append(f"  br i1 {step_rst}, label %{rst_lbl}, label %{chk_done_lbl}")

                    # --- Reset branch ---
                    ctx_bytes = int(art.get("ctx_bytes", meta.state_bytes))
                    arr_arg = f", ptr %act_arr_{ai}" if int(art.get("arr_bytes", 0)) > 0 else ""
                    lines.append(f"{rst_lbl}:")
                    if meta.has_std_header:
                        if self.vir.mid_reset_prob > 0.0 and att.reset_policy == "effective":
                            # Mid-reset preserves rng_ctr (offset 8); initial reset zeroes it
                            p_ctr = next_ssa("arctr")
                            old_ctr = next_ssa("aoctr")
                            lines.append(f"  {p_ctr} = getelementptr inbounds i8, ptr %act_ctx_{ai}, i64 8")
                            lines.append(f"  {old_ctr} = load i32, ptr {p_ctr}, align 4")
                            lines.append(
                                f"  call void @llvm.memset.p0.i32(ptr align 16 %act_ctx_{ai}, i8 0, i32 {ctx_bytes}, i1 false)"
                            )
                            lines.append(f"  call void @{art['init_sym']}(ptr %act_ctx_{ai}, i64 %act_seed_{ai}{arr_arg})")
                            new_ctr = next_ssa("anctr")
                            lines.append(f"  {new_ctr} = select i1 %is_active, i32 {old_ctr}, i32 0")
                            lines.append(f"  store i32 {new_ctr}, ptr {p_ctr}, align 4")
                        else:
                            lines.append(
                                f"  call void @llvm.memset.p0.i32(ptr align 16 %act_ctx_{ai}, i8 0, i32 {ctx_bytes}, i1 false)"
                            )
                            lines.append(f"  call void @{art['init_sym']}(ptr %act_ctx_{ai}, i64 %act_seed_{ai}{arr_arg})")
                        ep_rst_val = f"%act_epoch_{ai}"
                    else:
                        # Custom %ctx (has_std_header=False): NEVER touch %ctx header offsets; mix reset_epoch into seed
                        ep_inc = next_ssa("aepi")
                        ep_rst_val = next_ssa("aepr")
                        ep_mul = next_ssa("aepm")
                        ep_k0 = next_ssa("aepk")
                        ep_k64 = next_ssa("aepk64")
                        ep_seed = next_ssa("aeps")
                        lines.append(f"  {ep_inc} = zext i1 %is_active to i32")
                        lines.append(f"  {ep_rst_val} = add i32 %act_epoch_{ai}, {ep_inc}")
                        lines.append(f"  {ep_mul} = mul i32 {ep_rst_val}, {ACTOR_RESET_EPOCH_MIX}")
                        lines.append(f"  {ep_k0} = xor i32 %act_k0_{ai}, {ep_mul}")
                        lines.append(f"  {ep_k64} = zext i32 {ep_k0} to i64")
                        lines.append(f"  {ep_seed} = or i64 {ep_k64}, %act_gidsh_{ai}")
                        lines.append(
                            f"  call void @llvm.memset.p0.i32(ptr align 16 %act_ctx_{ai}, i8 0, i32 {meta.state_bytes}, i1 false)"
                        )
                        lines.append(f"  call void @{art['init_sym']}(ptr %act_ctx_{ai}, i64 {ep_seed})")
                    lines.append(f"  br label %{cont_lbl}")

                    # --- Check actor_done (or lane_frozen) branch ---
                    lines.append(f"{chk_done_lbl}:")
                    if self.vir.stop_on_all_done:
                        skip_step_c = next_ssa("askip")
                        lines.append(f"  {skip_step_c} = or i1 %act_done_{ai}, %v_lane_frozen")
                        lines.append(f"  br i1 {skip_step_c}, label %{cont_lbl}, label %{step_lbl}")
                    else:
                        lines.append(f"  br i1 %act_done_{ai}, label %{cont_lbl}, label %{step_lbl}")
                else:
                    skip_step_0 = next_ssa("askip0")
                    lines.append(f"  {skip_step_0} = or i1 {raw_step_rst}, %act_done_{ai}")
                    if self.vir.stop_on_all_done:
                        skip_step_c = next_ssa("askip")
                        lines.append(f"  {skip_step_c} = or i1 {skip_step_0}, %v_lane_frozen")
                    else:
                        skip_step_c = skip_step_0
                    lines.append(f"  br i1 {skip_step_c}, label %{cont_lbl}, label %{step_lbl}")

                # --- Step branch ---
                lines.append(f"{step_lbl}:")
                rc = next_ssa("arc")
                step_arr_arg = f", ptr %act_arr_{ai}" if int(art.get("arr_bytes", 0)) > 0 else ""
                step_rt_arg = ""
                if int(art.get("rt_param_count", 0)) > 0:
                    rt_off = int(art["rt_param_offset"])
                    rtp_g = next_ssa("artpg")
                    rtp_gen = next_ssa("artp")
                    lines.append(
                        f"  {rtp_g} = getelementptr inbounds i32, ptr addrspace(1) %chan_thresh, i64 {rt_off}"
                    )
                    lines.append(f"  {rtp_gen} = addrspacecast ptr addrspace(1) {rtp_g} to ptr")
                    step_rt_arg = f", ptr {rtp_gen}"
                lines.append(
                    f"  {rc} = call i32 @{art['step_sym']}(ptr %act_ctx_{ai}, ptr %act_in_{ai}, ptr %act_out_{ai}{step_arr_arg}{step_rt_arg})"
                )
                is_done_s = next_ssa("adn")
                is_flt_s = next_ssa("aflt")
                lines.append(f"  {is_done_s} = icmp eq i32 {rc}, 1")
                lines.append(f"  {is_flt_s} = icmp slt i32 {rc}, 0")

                # Harvest per-step check hits & custom actor metrics into i64 counters (gated by active_unfrozen && inst_valid)
                step_hit_vals: list[str] = []
                step_met_vals: list[str] = []
                has_chk = bool(meta.has_std_header and meta.check_sites)
                has_met = bool(meta.has_std_header and getattr(meta, "metric_names", ()))
                if has_chk or has_met:
                    hit_gate = active_unfrozen_val
                    if inst_valid != "true":
                        hit_gate = next_ssa("ahg")
                        lines.append(f"  {hit_gate} = and i1 {active_unfrozen_val}, {inst_valid}")
                if has_chk:
                    chk_hits_off = art.get("check_hits_offset", meta.check_hits_offset)
                    assert chk_hits_off is not None
                    for k in range(len(meta.check_sites)):
                        hp = next_ssa("ahp")
                        hv32 = next_ssa("ahv")
                        hv64 = next_ssa("ah64")
                        hvg = next_ssa("ahvg")
                        hnext = next_ssa("ahn")
                        lines.append(
                            f"  {hp} = getelementptr inbounds i8, ptr %act_ctx_{ai}, i64 {chk_hits_off + 4 * k}"
                        )
                        lines.append(f"  {hv32} = load i32, ptr {hp}, align 4")
                        lines.append(f"  {hv64} = zext i32 {hv32} to i64")
                        lines.append(f"  {hvg} = select i1 {hit_gate}, i64 {hv64}, i64 0")
                        lines.append(f"  {hnext} = add i64 %act_chk_{ai}_{k}, {hvg}")
                        step_hit_vals.append(hnext)
                if has_met:
                    met_off = art.get("metric_deltas_offset", meta.metric_deltas_offset)
                    assert met_off is not None
                    for m in range(len(meta.metric_names)):
                        mp = next_ssa("amp")
                        mv64 = next_ssa("amv")
                        mvg = next_ssa("amvg")
                        mnext = next_ssa("amn")
                        lines.append(
                            f"  {mp} = getelementptr inbounds i8, ptr %act_ctx_{ai}, i64 {met_off + 8 * m}"
                        )
                        lines.append(f"  {mv64} = load i64, ptr {mp}, align 8")
                        lines.append(f"  {mvg} = select i1 {hit_gate}, i64 {mv64}, i64 0")
                        lines.append(f"  {mnext} = add i64 %act_met_{ai}_{m}, {mvg}")
                        step_met_vals.append(mnext)

                # Decode fault code, checker_id, subcode, actual[0..1], expected[0..1]
                rt_cid = art["rt_cid"]
                chk_base_cid = art["check_base_cid"]
                if meta.has_std_header:
                    p_fa = next_ssa("afa")
                    p_fe = next_ssa("afe")
                    fa64 = next_ssa("afa64")
                    fe64 = next_ssa("afe64")
                    fa_lo = next_ssa("afalo")
                    fa_hs = next_ssa("afahs")
                    fa_hi = next_ssa("afahi")
                    fe_lo = next_ssa("afelo")
                    fe_hs = next_ssa("afehs")
                    fe_hi = next_ssa("afehi")
                    lines.append(f"  {p_fa} = getelementptr inbounds i8, ptr %act_ctx_{ai}, i64 32")
                    lines.append(f"  {p_fe} = getelementptr inbounds i8, ptr %act_ctx_{ai}, i64 40")
                    lines.append(f"  {fa64} = load i64, ptr {p_fa}, align 8")
                    lines.append(f"  {fe64} = load i64, ptr {p_fe}, align 8")
                    lines.append(f"  {fa_lo} = trunc i64 {fa64} to i32")
                    lines.append(f"  {fa_hs} = lshr i64 {fa64}, 32")
                    lines.append(f"  {fa_hi} = trunc i64 {fa_hs} to i32")
                    lines.append(f"  {fe_lo} = trunc i64 {fe64} to i32")
                    lines.append(f"  {fe_hs} = lshr i64 {fe64}, 32")
                    lines.append(f"  {fe_hi} = trunc i64 {fe_hs} to i32")

                    is_oob = next_ssa("aoob")
                    is_to = next_ssa("ato")
                    is_chk = next_ssa("achk")
                    site_i = next_ssa("asite")
                    chk_cid = next_ssa("accid")
                    f_cid_s = next_ssa("afcid")
                    sub_1 = next_ssa("asub1")
                    sub_2 = next_ssa("asub2")
                    f_sub_s = next_ssa("afsub")
                    lines.append(f"  {is_oob} = icmp eq i32 {rc}, -1")
                    lines.append(f"  {is_to} = icmp eq i32 {rc}, -2")
                    lines.append(f"  {is_chk} = icmp sle i32 {rc}, -16")
                    lines.append(f"  {site_i} = sub i32 -16, {rc}")
                    lines.append(f"  {chk_cid} = add i32 {chk_base_cid}, {site_i}")
                    lines.append(f"  {f_cid_s} = select i1 {is_chk}, i32 {chk_cid}, i32 {rt_cid}")
                    lines.append(f"  {sub_1} = select i1 {is_chk}, i32 8, i32 9")
                    lines.append(f"  {sub_2} = select i1 {is_to}, i32 7, i32 {sub_1}")
                    lines.append(f"  {f_sub_s} = select i1 {is_oob}, i32 6, i32 {sub_2}")
                else:
                    # External custom %ctx: never read ctx offsets 32/40; actual = (-rc) & 0xFFFFFFFF, expected = 0
                    fa_lo = next_ssa("aneg")
                    lines.append(f"  {fa_lo} = sub i32 0, {rc}")
                    fa_hi = "0"
                    fe_lo = "0"
                    fe_hi = "0"
                    f_cid_s = str(rt_cid)
                    f_sub_s = "9"
                lines.append(f"  br label %{cont_lbl}")

                # --- Merge branch ---
                lines.append(f"{cont_lbl}:")
                self._cur_label = cont_lbl
                done_n = next_ssa("adnn")
                flt_n = next_ssa("afltn")
                fcid_n = next_ssa("afcidn")
                fsub_n = next_ssa("afsubn")
                falo_n = next_ssa("afalon")
                fahi_n = next_ssa("afahin")
                felo_n = next_ssa("afelon")
                fehi_n = next_ssa("afehin")
                if needs_inloop_rst:
                    ep_n = next_ssa("aepn")
                    lines.append(
                        f"  {done_n} = phi i1 [ false, %{rst_lbl} ], [ true, %{chk_done_lbl} ], [ {is_done_s}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {ep_n} = phi i32 [ {ep_rst_val}, %{rst_lbl} ], [ %act_epoch_{ai}, %{chk_done_lbl} ], [ %act_epoch_{ai}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {flt_n} = phi i1 [ false, %{rst_lbl} ], [ false, %{chk_done_lbl} ], [ {is_flt_s}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {fcid_n} = phi i32 [ 0, %{rst_lbl} ], [ 0, %{chk_done_lbl} ], [ {f_cid_s}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {fsub_n} = phi i32 [ 0, %{rst_lbl} ], [ 0, %{chk_done_lbl} ], [ {f_sub_s}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {falo_n} = phi i32 [ 0, %{rst_lbl} ], [ 0, %{chk_done_lbl} ], [ {fa_lo}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {fahi_n} = phi i32 [ 0, %{rst_lbl} ], [ 0, %{chk_done_lbl} ], [ {fa_hi}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {felo_n} = phi i32 [ 0, %{rst_lbl} ], [ 0, %{chk_done_lbl} ], [ {fe_lo}, %{step_lbl} ]"
                    )
                    lines.append(
                        f"  {fehi_n} = phi i32 [ 0, %{rst_lbl} ], [ 0, %{chk_done_lbl} ], [ {fe_hi}, %{step_lbl} ]"
                    )
                else:
                    ep_n = f"%act_epoch_{ai}"
                    lines.append(f"  {done_n} = phi i1 [ %act_done_{ai}, %{pre_lbl} ], [ {is_done_s}, %{step_lbl} ]")
                    lines.append(f"  {flt_n} = phi i1 [ false, %{pre_lbl} ], [ {is_flt_s}, %{step_lbl} ]")
                    lines.append(f"  {fcid_n} = phi i32 [ 0, %{pre_lbl} ], [ {f_cid_s}, %{step_lbl} ]")
                    lines.append(f"  {fsub_n} = phi i32 [ 0, %{pre_lbl} ], [ {f_sub_s}, %{step_lbl} ]")
                    lines.append(f"  {falo_n} = phi i32 [ 0, %{pre_lbl} ], [ {fa_lo}, %{step_lbl} ]")
                    lines.append(f"  {fahi_n} = phi i32 [ 0, %{pre_lbl} ], [ {fa_hi}, %{step_lbl} ]")
                    lines.append(f"  {felo_n} = phi i32 [ 0, %{pre_lbl} ], [ {fe_lo}, %{step_lbl} ]")
                    lines.append(f"  {fehi_n} = phi i32 [ 0, %{pre_lbl} ], [ {fe_hi}, %{step_lbl} ]")
                self._actor_done_next.append(done_n)
                self._actor_epoch_next.append(ep_n)

                chk_merged: list[str] = []
                for k, hv_s in enumerate(step_hit_vals):
                    cm = next_ssa("achm")
                    if needs_inloop_rst:
                        lines.append(
                            f"  {cm} = phi i64 [ %act_chk_{ai}_{k}, %{rst_lbl} ], "
                            f"[ %act_chk_{ai}_{k}, %{chk_done_lbl} ], [ {hv_s}, %{step_lbl} ]"
                        )
                    else:
                        lines.append(
                            f"  {cm} = phi i64 [ %act_chk_{ai}_{k}, %{pre_lbl} ], [ {hv_s}, %{step_lbl} ]"
                        )
                    chk_merged.append(cm)
                self._actor_chk_hits_next.append(chk_merged)

                met_merged: list[str] = []
                for m, mv_s in enumerate(step_met_vals):
                    mm = next_ssa("amtm")
                    if needs_inloop_rst:
                        lines.append(
                            f"  {mm} = phi i64 [ %act_met_{ai}_{m}, %{rst_lbl} ], "
                            f"[ %act_met_{ai}_{m}, %{chk_done_lbl} ], [ {mv_s}, %{step_lbl} ]"
                        )
                    else:
                        lines.append(
                            f"  {mm} = phi i64 [ %act_met_{ai}_{m}, %{pre_lbl} ], [ {mv_s}, %{step_lbl} ]"
                        )
                    met_merged.append(mm)
                self._actor_metric_next.append(met_merged)

                act_flt_gated = next_ssa("aflg")
                lines.append(f"  {act_flt_gated} = and i1 {active_unfrozen_val}, {flt_n}")
                _merge_fail(act_flt_gated, fcid_n, fsub_n, [falo_n, fahi_n], [felo_n, fehi_n])

        # D3: Latch lane_frozen_next at end of terminal cycle `t` when all @sequencer actors are DONE
        if self.vir.stop_on_all_done:
            all_seq_done: str | None = None
            for art in self._actor_rt:
                if art["meta"].is_sequencer:
                    dn = self._actor_done_next[art["idx"]]
                    if all_seq_done is None:
                        all_seq_done = dn
                    else:
                        comb = next_ssa("asqdn")
                        lines.append(f"  {comb} = and i1 {all_seq_done}, {dn}")
                        all_seq_done = comb
            assert all_seq_done is not None
            frz_now = next_ssa("frznw")
            frz_nxt = next_ssa("frznx")
            lines.append(f"  {frz_now} = and i1 %is_active, {all_seq_done}")
            lines.append(f"  {frz_nxt} = or i1 %v_lane_frozen, {frz_now}")
            self._lane_frozen_next = frz_nxt
        else:
            self._lane_frozen_next = "false"

        # 2. Compares (Stateful RefModel + alignment + full-width limb comparison)
        self._cmp_phis.clear()
        self._cmp_seen_next: list[tuple[int, str]] = []
        self._cmp_eff_next.clear()
        for ci, cmp_ir in enumerate(self.vir.compares):
            checker_id = ci + 1
            rm = cmp_ir.model
            step_cond = (
                emit_cond_i1(rm.step_on, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
                if rm.step_on is not None
                else "true"
            )
            emit_cond = (
                emit_cond_i1(cmp_ir.emit_on, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
                if cmp_ir.emit_on is not None
                else step_cond
            )
            when_cond = (
                emit_cond_i1(cmp_ir.when, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
                if cmp_ir.when is not None
                else "true"
            )

            # Prepare model input args BEFORE branching so SSA values dominate all branches
            call_args: list[str] = []
            if rm.state_bytes > 0:
                call_args.append(f"ptr %rm_state_{ci}")
            for i_idx, (ip, itype) in enumerate(zip(rm.input_ports, rm.input_types)):
                iv = get_port(ip)
                target_w = int(itype[1:])
                ov_s = rm.input_signed[i_idx] if i_idx < len(rm.input_signed) else None
                is_s = bool(ov_s) if ov_s is not None else port_signed.get(ip, False)
                iv_r = resize_val(iv, target_w, is_s)
                call_args.append(f"i{target_w} {iv_r}")
            if rm.out_mode == "out_ptrs":
                for oi in range(len(rm.output_ports)):
                    call_args.append(f"ptr %rm_out_{ci}_{oi}")

            eff_rst_cmp = eff_reset_val if eff_reset_val is not None else "%eff_reset"
            if self.vir.mid_reset_prob > 0.0:
                not_eff_rst = next_ssa("cmprstn")
                cmp_active_val = next_ssa("cmpact")
                lines.append(f"  {not_eff_rst} = xor i1 {eff_rst_cmp}, 1")
                lines.append(f"  {cmp_active_val} = and i1 {active_unfrozen_val}, {not_eff_rst}")
                cmp_keep_val = not_eff_rst
            else:
                cmp_active_val = active_unfrozen_val
                cmp_keep_val = "%is_active"

            entry_sym, reset_sym = self._ref_sym_map.get(ci, (rm.entry, rm.reset_entry))
            if rm.state_bytes > 0 and self.vir.mid_reset_prob > 0.0:
                if active_unfrozen_val != "%is_active":
                    rm_nf = next_ssa("rmnf")
                    do_rm_rst = next_ssa("rmdrst")
                    lines.append(f"  {rm_nf} = xor i1 %v_lane_frozen, 1")
                    lines.append(f"  {do_rm_rst} = and i1 {eff_rst_cmp}, {rm_nf}")
                else:
                    do_rm_rst = eff_rst_cmp
                rst_lbl = self._new_label(f"rm_rst_{ci}")
                after_rst_lbl = self._new_label(f"rm_arst_{ci}")
                lines.append(f"  br i1 {do_rm_rst}, label %{rst_lbl}, label %{after_rst_lbl}")
                lines.append(f"{rst_lbl}:")
                lines.append(
                    f"  call void @llvm.memset.p0.i32(ptr align 8 %rm_state_{ci}, i8 0, i32 {rm.state_bytes}, i1 false)"
                )
                if reset_sym is not None:
                    lines.append(f"  call void @{reset_sym}(ptr %rm_state_{ci})")
                lines.append(f"  br label %{after_rst_lbl}")
                lines.append(f"{after_rst_lbl}:")
                self._cur_label = after_rst_lbl

            do_step = next_ssa("rmds")
            lines.append(f"  {do_step} = and i1 {cmp_active_val}, {step_cond}")

            pre_lbl = self._cur_label
            step_lbl = self._new_label(f"rm_step_{ci}")
            cont_lbl = self._new_label(f"rm_cont_{ci}")

            lines.append(f"  br i1 {do_step}, label %{step_lbl}, label %{cont_lbl}")
            skip_preds = [pre_lbl]

            lines.append(f"{step_lbl}:")
            step_outs: list[tuple[str, int]] = []
            if rm.out_mode == "return_val":
                ret_w = int(rm.entry_sig.ret_type[1:])
                rv = next_ssa("rmret")
                lines.append(f"  {rv} = call i{ret_w} @{entry_sym}({', '.join(call_args)})")
                ow = netlist.ports[rm.output_ports[0]].width
                if ret_w != ow:
                    rv2 = next_ssa("rmrr")
                    ov_os = rm.output_signed[0] if rm.output_signed else None
                    out_s = bool(ov_os) if ov_os is not None else port_signed.get(rm.output_ports[0], False)
                    op = ("sext" if out_s else "zext") if ret_w < ow else "trunc"
                    lines.append(f"  {rv2} = {op} i{ret_w} {rv} to i{ow}")
                    rv = rv2
                step_outs.append((rv, ow))
            else:
                for oi, op_name in enumerate(rm.output_ports):
                    slot_w = max(64, netlist.ports[op_name].width)
                    lines.append(f"  store i{slot_w} 0, ptr %rm_out_{ci}_{oi}, align 8")
                lines.append(f"  call void @{entry_sym}({', '.join(call_args)})")
                for oi, op_name in enumerate(rm.output_ports):
                    ow = netlist.ports[op_name].width
                    lv = next_ssa("rmlo")
                    lines.append(f"  {lv} = load i{ow}, ptr %rm_out_{ci}_{oi}, align 8")
                    step_outs.append((lv, ow))
            lines.append(f"  br label %{cont_lbl}")

            lines.append(f"{cont_lbl}:")
            self._cur_label = cont_lbl
            model_outs: list[tuple[str, int]] = []
            for oi, (sv, ow) in enumerate(step_outs):
                mv = next_ssa("rmo")
                inc = [f"[ {sv}, %{step_lbl} ]"] + [f"[ 0, %{p} ]" for p in skip_preds]
                lines.append(f"  {mv} = phi i{ow} {', '.join(inc)}")
                model_outs.append((mv, ow))

            # Build full-width limbs for all outputs of this compare
            # (For multi-output models, check each output and merge failures)
            out_exp_limbs: list[list[str]] = []
            out_dut_limbs: list[list[str]] = []
            for oi, op_name in enumerate(rm.output_ports):
                mv, ow = model_outs[oi]
                dv, _ = get_port(op_name)
                out_exp_limbs.append(self._split_to_limbs(mv, ow, lines, next_ssa))
                out_dut_limbs.append(self._split_to_limbs(dv, ow, lines, next_ssa))

            cmp_eff = self._emit_compare_align(
                ci,
                checker_id,
                cmp_ir,
                emit_cond,
                when_cond,
                active_cyc,
                out_exp_limbs,
                out_dut_limbs,
                lines,
                next_ssa,
                _merge_fail,
                active_unfrozen_val=cmp_active_val,
                keep_state_val=cmp_keep_val,
            )
            # Accumulate compare generated/accepted/compared/pending counters (gated by inst_valid & unfrozen)
            c_em0 = next_ssa("ceem")
            lines.append(f"  {c_em0} = and i1 {cmp_active_val}, {emit_cond}")
            c_em = c_em0
            c_acc_i1 = do_step
            c_cmp_i1 = cmp_eff["cmp_i1"]
            if inst_valid != "true":
                c_em = next_ssa("ceemv")
                c_acc_i1 = next_ssa("ceacv")
                c_cmp_i1 = next_ssa("cecmv")
                lines.append(f"  {c_em} = and i1 {c_em0}, {inst_valid}")
                lines.append(f"  {c_acc_i1} = and i1 {do_step}, {inst_valid}")
                lines.append(f"  {c_cmp_i1} = and i1 {cmp_eff['cmp_i1']}, {inst_valid}")
            c_g32 = next_ssa("ceg32")
            c_a32 = next_ssa("cea32")
            c_c32 = next_ssa("cec32")
            c_gn = next_ssa("cegn")
            c_an = next_ssa("cean")
            c_cn = next_ssa("cecn")
            lines.append(f"  {c_g32} = zext i1 {c_em} to i32")
            lines.append(f"  {c_a32} = zext i1 {c_acc_i1} to i32")
            lines.append(f"  {c_c32} = zext i1 {c_cmp_i1} to i32")
            lines.append(f"  {c_gn} = add i32 %cmp_{ci}_eff_gen, {c_g32}")
            lines.append(f"  {c_an} = add i32 %cmp_{ci}_eff_acc, {c_a32}")
            lines.append(f"  {c_cn} = add i32 %cmp_{ci}_eff_cmp, {c_c32}")
            c_pend_v = cmp_eff["pend_i32"]
            if inst_valid != "true" and c_pend_v != "0":
                c_pend_g = next_ssa("cepg")
                lines.append(f"  {c_pend_g} = select i1 {inst_valid}, i32 {c_pend_v}, i32 0")
                c_pend_v = c_pend_g
            self._cmp_eff_next.append({
                "gen": c_gn,
                "acc": c_an,
                "cmp": c_cn,
                "pend": c_pend_v,
            })

        # 3. Assertions (with optional `when` and `prev(port)`)
        self._asrt_eff_next.clear()
        for ai, asrt in enumerate(self.vir.assertions):
            checker_id = len(self.vir.compares) + ai + 1
            cond_ok = emit_cond_i1(asrt.expr, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
            gate = (
                emit_cond_i1(asrt.when, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
                if asrt.when is not None
                else "true"
            )
            bad = next_ssa("abad")
            g_act0 = next_ssa("aga")
            trig = next_ssa("atrig")
            a_e32 = next_ssa("ae32")
            a_en = next_ssa("aen")
            lines.append(f"  {bad} = xor i1 {cond_ok}, 1")
            lines.append(f"  {g_act0} = and i1 {active_unfrozen_val}, {gate}")
            if inst_valid != "true":
                g_act = next_ssa("agav")
                lines.append(f"  {g_act} = and i1 {g_act0}, {inst_valid}")
            else:
                g_act = g_act0
            lines.append(f"  {trig} = and i1 {g_act}, {bad}")
            lines.append(f"  {a_e32} = zext i1 {g_act} to i32")
            lines.append(f"  {a_en} = add i32 %asrt_{ai}_eff_en, {a_e32}")
            self._asrt_eff_next.append(a_en)
            _merge_fail(trig, checker_id, "0", ["0"], ["1"])

        # 3b. RTL native $assert / $check(assert) cells (with vacuity EN counter)
        self._rtl_asrt_eff_next.clear()
        for ri, (_, rcell) in enumerate(self._rtl_asserts):
            checker_id = len(self.vir.compares) + len(self.vir.assertions) + ri + 1
            a_v = assemble_bits(rcell.connections.get("A", ["1"]))[0]
            en_v = assemble_bits(rcell.connections.get("EN", ["1"]))[0]
            f_ck = _formal_clk_en(rcell)
            if f_ck is not None:
                en_ck = next_ssa("rack")
                lines.append(f"  {en_ck} = and i1 {en_v}, {f_ck}")
                en_v = en_ck
            rbad = next_ssa("rabad")
            rg1 = next_ssa("raga")
            rg_act = next_ssa("ragb")
            rtrig = next_ssa("ratrig")
            ra_e32 = next_ssa("rae32")
            ra_en = next_ssa("raen")
            lines.append(f"  {rbad} = xor i1 {a_v}, 1")
            lines.append(f"  {rg1} = and i1 {active_unfrozen_val}, {en_v}")
            if inst_valid != "true":
                lines.append(f"  {rg_act} = and i1 {rg1}, {inst_valid}")
            else:
                rg_act = rg1
            lines.append(f"  {rtrig} = and i1 {rg_act}, {rbad}")
            lines.append(f"  {ra_e32} = zext i1 {rg_act} to i32")
            lines.append(f"  {ra_en} = add i32 %rtl_asrt_{ri}_eff_en, {ra_e32}")
            self._rtl_asrt_eff_next.append(ra_en)
            _merge_fail(rtrig, checker_id, "0", ["0"], ["1"])

        # 4. Latch first failure across cycles (preserving all limbs!)
        not_already = next_ssa("fna")
        capture = next_ssa("fcap")
        failed_next = next_ssa("fnext")
        f_cyc_next = next_ssa("fcycn")
        f_cid_next = next_ssa("fcidn")
        f_sub_next = next_ssa("fsubn")
        lines.append(f"  {not_already} = xor i1 %v_failed, 1")
        lines.append(f"  {capture} = and i1 {not_already}, {fail_now}")
        lines.append(f"  {failed_next} = or i1 %v_failed, {fail_now}")
        lines.append(f"  {f_cyc_next} = select i1 {capture}, i32 {active_cyc}, i32 %v_fcyc")
        lines.append(f"  {f_cid_next} = select i1 {capture}, i32 {fail_cid}, i32 %v_fcid")
        lines.append(f"  {f_sub_next} = select i1 {capture}, i32 {fail_sub}, i32 %v_fsub")
        fa_nexts: list[str] = []
        fe_nexts: list[str] = []
        for li in range(self.max_fail_limbs):
            fan = next_ssa("fan")
            fen = next_ssa("fen")
            lines.append(f"  {fan} = select i1 {capture}, i32 {fail_act_limbs[li]}, i32 %v_fact_{li}")
            lines.append(f"  {fen} = select i1 {capture}, i32 {fail_exp_limbs[li]}, i32 %v_fexp_{li}")
            fa_nexts.append(fan)
            fe_nexts.append(fen)
        self._fail_next = {
            "failed": failed_next,
            "fcyc": f_cyc_next,
            "fcid": f_cid_next,
            "fsub": f_sub_next,
        }
        self._fail_limb_next = (fa_nexts, fe_nexts)

        # 5. Coverpoints & Pairwise Crosses (thread-local register counters + first-hit cycle)
        self._cov_next.clear()
        self._cov_wcyc_next.clear()
        cov_bin_hits: dict[str, list[str]] = {}
        flat_idx = 0

        def _record_cov_witness(hit_i1: str, bidx: int) -> None:
            wu = next_ssa("cwu")
            wa = next_ssa("cwa")
            wc = next_ssa("cwc")
            wn = next_ssa("cwn")
            lines.append(f"  {wu} = icmp eq i32 %v_cov_w_{bidx}, -1")
            lines.append(f"  {wa} = and i1 {hit_i1}, %is_active")
            lines.append(f"  {wc} = and i1 {wu}, {wa}")
            lines.append(f"  {wn} = select i1 {wc}, i32 {active_cyc}, i32 %v_cov_w_{bidx}")
            self._cov_wcyc_next.append(wn)

        for cov in self.vir.coverpoints:
            cval, cw = emit_expr_ir(cov.expr, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
            gate = (
                emit_cond_i1(cov.when, get_port=get_port, get_prev=get_prev, next_ssa=next_ssa, lines=lines, port_signed=port_signed)
                if cov.when is not None
                else "true"
            )
            act_gate = next_ssa("cg")
            if inst_valid != "true":
                cg0 = next_ssa("cg0")
                lines.append(f"  {cg0} = and i1 {active_unfrozen_val}, {gate}")
                lines.append(f"  {act_gate} = and i1 {cg0}, {inst_valid}")
            else:
                lines.append(f"  {act_gate} = and i1 {active_unfrozen_val}, {gate}")
            val64 = cval if cw == 64 else next_ssa("cv64")
            if cw < 64:
                lines.append(f"  {val64} = zext i{cw} {cval} to i64")
            elif cw > 64:
                lines.append(f"  {val64} = trunc i{cw} {cval} to i64")

            hits: list[str] = []
            for b in cov.bins:
                if b.lo == b.hi:
                    m = next_ssa("cbm")
                    lines.append(f"  {m} = icmp eq i64 {val64}, {b.lo}")
                else:
                    ge = next_ssa("cbge")
                    le = next_ssa("cble")
                    m = next_ssa("cbm")
                    lines.append(f"  {ge} = icmp uge i64 {val64}, {b.lo}")
                    lines.append(f"  {le} = icmp ule i64 {val64}, {b.hi}")
                    lines.append(f"  {m} = and i1 {ge}, {le}")
                hit = next_ssa("cbh")
                inc = next_ssa("cbi")
                nxt = next_ssa("cbn")
                lines.append(f"  {hit} = and i1 {act_gate}, {m}")
                lines.append(f"  {inc} = zext i1 {hit} to i32")
                lines.append(f"  {nxt} = add i32 %v_cov_{flat_idx}, {inc}")
                hits.append(hit)
                self._cov_next.append(nxt)
                _record_cov_witness(hit, flat_idx)
                flat_idx += 1
            cov_bin_hits[cov.name] = hits

        for cr in self.vir.crosses:
            hits_a = cov_bin_hits[cr.cov_a]
            hits_b = cov_bin_hits[cr.cov_b]
            for ha in hits_a:
                for hb in hits_b:
                    ch = next_ssa("crh")
                    inc = next_ssa("cri")
                    nxt = next_ssa("crn")
                    lines.append(f"  {ch} = and i1 {ha}, {hb}")
                    lines.append(f"  {inc} = zext i1 {ch} to i32")
                    lines.append(f"  {nxt} = add i32 %v_cov_{flat_idx}, {inc}")
                    self._cov_next.append(nxt)
                    _record_cov_witness(ch, flat_idx)
                    flat_idx += 1

        # 5b. RTL native $cover & $print counters (packed into @sh_cov / %cov_counts)
        for _, ccell in self._rtl_covers:
            a_v = assemble_bits(ccell.connections.get("A", ["1"]))[0]
            en_v = assemble_bits(ccell.connections.get("EN", ["1"]))[0]
            f_ck = _formal_clk_en(ccell)
            if f_ck is not None:
                en_ck = next_ssa("rcvck")
                lines.append(f"  {en_ck} = and i1 {en_v}, {f_ck}")
                en_v = en_ck
            g1 = next_ssa("rcvg1")
            g2 = next_ssa("rcvg2")
            hit = next_ssa("rcvh")
            inc = next_ssa("rcvi")
            nxt = next_ssa("rcvn")
            lines.append(f"  {g1} = and i1 {active_unfrozen_val}, {en_v}")
            if inst_valid != "true":
                lines.append(f"  {g2} = and i1 {g1}, {inst_valid}")
            else:
                g2 = g1
            lines.append(f"  {hit} = and i1 {g2}, {a_v}")
            lines.append(f"  {inc} = zext i1 {hit} to i32")
            lines.append(f"  {nxt} = add i32 %v_cov_{flat_idx}, {inc}")
            self._cov_next.append(nxt)
            _record_cov_witness(hit, flat_idx)
            flat_idx += 1

        for _, pcell in self._rtl_prints:
            en_v = assemble_bits(pcell.connections.get("EN", ["1"]))[0]
            f_ck = _formal_clk_en(pcell)
            if f_ck is not None:
                en_ck = next_ssa("rprck")
                lines.append(f"  {en_ck} = and i1 {en_v}, {f_ck}")
                en_v = en_ck
            trg_en = parse_param_int(pcell.parameters.get("TRG_ENABLE", 0))
            is_init_only_print = bool(trg_en and len(pcell.connections.get("TRG", [])) == 0)
            g1 = next_ssa("rprg1")
            hit = next_ssa("rprh")
            inc = next_ssa("rpri")
            nxt = next_ssa("rprn")
            if is_init_only_print:
                is_c0 = next_ssa("rprc0")
                lines.append(f"  {is_c0} = icmp eq i32 %cyc, 0")
                lines.append(f"  {g1} = and i1 {is_c0}, {en_v}")
            else:
                lines.append(f"  {g1} = and i1 {active_unfrozen_val}, {en_v}")
            if inst_valid != "true":
                lines.append(f"  {hit} = and i1 {g1}, {inst_valid}")
            else:
                hit = g1
            lines.append(f"  {inc} = zext i1 {hit} to i32")
            lines.append(f"  {nxt} = add i32 %v_cov_{flat_idx}, {inc}")
            self._cov_next.append(nxt)
            _record_cov_witness(hit, flat_idx)
            flat_idx += 1

        # 5c. R24 v1 lowered-cell outcome line-coverage bitmap (bounded <= 32 u32 SSA words)
        self._lcov_next.clear()
        if self.line_probes:
            assert self._netlist is not None
            comb_by_name = {c.name: c for c in self._netlist.comb_cells}
            dff_by_name = {d.name: d for d in self._netlist.dff_cells}
            word_acc = [f"%v_lcov_{wi}" for wi in range(self.line_cov_u32_count)]
            if inst_valid != "true":
                lcov_gate = next_ssa("lcg")
                lines.append(f"  {lcov_gate} = and i1 {active_unfrozen_val}, {inst_valid}")
            else:
                lcov_gate = active_unfrozen_val

            def _pin_active_i1(cell_obj: Any, pin: str, pol_param: str) -> str:
                raw_v = assemble_bits(cell_obj.connections.get(pin, ["0"]))[0]
                if parse_param_int(cell_obj.parameters.get(pol_param, 1)) == 0:
                    inv_v = next_ssa("lcpn")
                    lines.append(f"  {inv_v} = xor i1 {raw_v}, true")
                    return inv_v
                return raw_v

            for pr in self.line_probes:
                pkind = pr.kind
                cond_v: str
                if pkind in ("mux_true", "mux_false"):
                    c_obj = comb_by_name[pr.cell_name]
                    s_v = assemble_bits(c_obj.connections["S"])[0]
                    if pkind == "mux_true":
                        cond_v = s_v
                    else:
                        cond_v = next_ssa("lcmf")
                        lines.append(f"  {cond_v} = xor i1 {s_v}, true")
                elif pkind in ("pmux_arm", "pmux_default"):
                    c_obj = comb_by_name[pr.cell_name]
                    s_bits = c_obj.connections["S"]
                    s_width = parse_param_int(c_obj.parameters.get("S_WIDTH", len(s_bits)))
                    if pkind == "pmux_default":
                        all_s, all_w = assemble_bits(s_bits[:s_width])
                        cond_v = next_ssa("lcpd")
                        lines.append(f"  {cond_v} = icmp eq i{all_w} {all_s}, 0")
                    else:
                        arm_i = int(pr.arm_index)
                        arm_s = assemble_bits([s_bits[arm_i]])[0]
                        if arm_i < s_width - 1:
                            hi_s, hi_w = assemble_bits(s_bits[arm_i + 1 : s_width])
                            hi_z = next_ssa("lcphz")
                            cond_v = next_ssa("lcpa")
                            lines.append(f"  {hi_z} = icmp eq i{hi_w} {hi_s}, 0")
                            lines.append(f"  {cond_v} = and i1 {arm_s}, {hi_z}")
                        else:
                            cond_v = arm_s
                else:
                    d_obj = dff_by_name[pr.cell_name]
                    dt = d_obj.cell_type
                    if dt == "$dffe":
                        cond_v = _pin_active_i1(d_obj, "EN", "EN_POLARITY")
                    elif dt == "$sdff":
                        cond_v = _pin_active_i1(d_obj, "SRST", "SRST_POLARITY")
                    elif dt == "$adff":
                        cond_v = _pin_active_i1(d_obj, "ARST", "ARST_POLARITY")
                    elif dt == "$sdffe":
                        srst_a = _pin_active_i1(d_obj, "SRST", "SRST_POLARITY")
                        if pkind == "dff_rst":
                            cond_v = srst_a
                        else:
                            en_a = _pin_active_i1(d_obj, "EN", "EN_POLARITY")
                            ns = next_ssa("lcns")
                            cond_v = next_ssa("lcde")
                            lines.append(f"  {ns} = xor i1 {srst_a}, true")
                            lines.append(f"  {cond_v} = and i1 {en_a}, {ns}")
                    elif dt == "$sdffce":
                        en_a = _pin_active_i1(d_obj, "EN", "EN_POLARITY")
                        srst_a = _pin_active_i1(d_obj, "SRST", "SRST_POLARITY")
                        if pkind == "dff_rst":
                            cond_v = next_ssa("lcdr")
                            lines.append(f"  {cond_v} = and i1 {en_a}, {srst_a}")
                        else:
                            ns = next_ssa("lcns")
                            cond_v = next_ssa("lcde")
                            lines.append(f"  {ns} = xor i1 {srst_a}, true")
                            lines.append(f"  {cond_v} = and i1 {en_a}, {ns}")
                    elif dt == "$adffe":
                        arst_a = _pin_active_i1(d_obj, "ARST", "ARST_POLARITY")
                        if pkind == "dff_rst":
                            cond_v = arst_a
                        else:
                            en_a = _pin_active_i1(d_obj, "EN", "EN_POLARITY")
                            na = next_ssa("lcna")
                            cond_v = next_ssa("lcde")
                            lines.append(f"  {na} = xor i1 {arst_a}, true")
                            lines.append(f"  {cond_v} = and i1 {en_a}, {na}")
                    else:
                        cond_v = "false"

                hit_v = next_ssa("lch")
                msk_v = next_ssa("lcm")
                nxt_w = next_ssa("lcw")
                widx = pr.probe_id >> 5
                bidx = pr.probe_id & 31
                bit_mask = 1 << bidx
                lines.append(f"  {hit_v} = and i1 {lcov_gate}, {cond_v}")
                lines.append(f"  {msk_v} = select i1 {hit_v}, i32 {bit_mask}, i32 0")
                lines.append(f"  {nxt_w} = or i32 {word_acc[widx]}, {msk_v}")
                word_acc[widx] = nxt_w
            self._lcov_next = word_acc

        # 6. Capture 1-cycle prev(port) next values
        self._prev_next.clear()
        for pname in self.prev_ports:
            pv, _ = get_port(pname)
            self._prev_next[pname] = pv

        return lines, self._cur_label

    def _emit_compare_align(
        self,
        ci: int,
        checker_id: int,
        cmp_ir: CompareIR,
        emit_cond: str,
        when_cond: str,
        active_cyc: str,
        out_exp_limbs: list[list[str]],
        out_dut_limbs: list[list[str]],
        lines: list[str],
        next_ssa: Callable[[str], str],
        merge_fail: Callable[[str, int | str, str, list[str], list[str]], None],
        active_unfrozen_val: str = "%is_active",
        keep_state_val: str = "%is_active",
    ) -> dict[str, str]:
        flat_exp = [limb for limbs in out_exp_limbs for limb in limbs]
        flat_dut = [limb for limbs in out_dut_limbs for limb in limbs]
        n_limbs = len(flat_exp)

        def _compare_limbs(gate: str, exp_l: list[str], dut_l: list[str]) -> str:
            any_ne = "false"
            for li in range(len(exp_l)):
                ne = next_ssa("lne")
                lines.append(f"  {ne} = icmp ne i32 {dut_l[li]}, {exp_l[li]}")
                if any_ne == "false":
                    any_ne = ne
                else:
                    o = next_ssa("lor")
                    lines.append(f"  {o} = or i1 {any_ne}, {ne}")
                    any_ne = o
            trig = next_ssa("ctrig")
            lines.append(f"  {trig} = and i1 {gate}, {any_ne}")
            return trig

        if cmp_ir.align == "same_cycle" or (cmp_ir.align == "fixed" and cmp_ir.latency == 0):
            gate_e = next_ssa("cge")
            gate = next_ssa("cg0")
            lines.append(f"  {gate_e} = and i1 {active_unfrozen_val}, {emit_cond}")
            lines.append(f"  {gate} = and i1 {gate_e}, {when_cond}")
            seen_n = next_ssa("cseen")
            lines.append(f"  {seen_n} = or i1 %cmp_{ci}_seen, {gate}")
            self._cmp_phis.append((f"%cmp_{ci}_seen", "i1", "false", seen_n))
            self._cmp_seen_next.append((checker_id, seen_n))
            trig = _compare_limbs(gate, flat_exp, flat_dut)
            merge_fail(trig, checker_id, "0", flat_dut, flat_exp)
            return {"cmp_i1": gate, "pend_i32": "0"}

        if cmp_ir.align == "fixed":
            lat = cmp_ir.latency
            for s in range(lat):
                src_v = f"%cmp_{ci}_sr_v_{s - 1}" if s > 0 else emit_cond
                nv0 = next_ssa("srv0")
                nv = next_ssa("srv")
                lines.append(f"  {nv0} = and i1 {keep_state_val}, {src_v}")
                if active_unfrozen_val != keep_state_val and self.vir.stop_on_all_done:
                    lines.append(f"  {nv} = select i1 %v_lane_frozen, i1 %cmp_{ci}_sr_v_{s}, i1 {nv0}")
                else:
                    nv = nv0
                self._cmp_phis.append((f"%cmp_{ci}_sr_v_{s}", "i1", "false", nv))
                for li in range(n_limbs):
                    src_l = f"%cmp_{ci}_sr_l_{s - 1}_{li}" if s > 0 else flat_exp[li]
                    nl0 = next_ssa("srl0")
                    nl = next_ssa("srl")
                    lines.append(f"  {nl0} = select i1 {keep_state_val}, i32 {src_l}, i32 0")
                    if active_unfrozen_val != keep_state_val and self.vir.stop_on_all_done:
                        lines.append(f"  {nl} = select i1 %v_lane_frozen, i32 %cmp_{ci}_sr_l_{s}_{li}, i32 {nl0}")
                    else:
                        nl = nl0
                    self._cmp_phis.append((f"%cmp_{ci}_sr_l_{s}_{li}", "i32", "0", nl))
            gate1 = next_ssa("cgf1")
            gate2 = next_ssa("cgf2")
            lines.append(f"  {gate1} = and i1 {active_unfrozen_val}, {when_cond}")
            lines.append(f"  {gate2} = and i1 {gate1}, %cmp_{ci}_sr_v_{lat - 1}")
            seen_n = next_ssa("cseen")
            lines.append(f"  {seen_n} = or i1 %cmp_{ci}_seen, {gate2}")
            self._cmp_phis.append((f"%cmp_{ci}_seen", "i1", "false", seen_n))
            self._cmp_seen_next.append((checker_id, seen_n))
            exp_stage = [f"%cmp_{ci}_sr_l_{lat - 1}_{li}" for li in range(n_limbs)]
            trig = _compare_limbs(gate2, exp_stage, flat_dut)
            merge_fail(trig, checker_id, "0", flat_dut, exp_stage)
            return {"cmp_i1": gate2, "pend_i32": "0"}

        # Ordered bounded ring buffer (depth <= 16, 100% SSA registers!)
        depth = cmp_ir.depth
        head = f"%q_{ci}_head"
        tail = f"%q_{ci}_tail"
        cnt = f"%q_{ci}_cnt"

        do_push = next_ssa("qpush")
        do_pop = next_ssa("qpop")
        cnt_eq0 = next_ssa("qeq0")
        cnt_eqd = next_ssa("qeqd")
        not_push = next_ssa("qnp")
        not_pop = next_ssa("qnpo")
        bypass = next_ssa("qbyp")
        underflow = next_ssa("qudf")
        overflow = next_ssa("qovf")

        lines.append(f"  {do_push} = and i1 {active_unfrozen_val}, {emit_cond}")
        lines.append(f"  {do_pop} = and i1 {active_unfrozen_val}, {when_cond}")
        lines.append(f"  {cnt_eq0} = icmp eq i32 {cnt}, 0")
        lines.append(f"  {cnt_eqd} = icmp eq i32 {cnt}, {depth}")
        lines.append(f"  {not_push} = xor i1 {do_push}, 1")
        lines.append(f"  {not_pop} = xor i1 {do_pop}, 1")
        byp1 = next_ssa("qbyp1")
        lines.append(f"  {byp1} = and i1 {do_push}, {do_pop}")
        lines.append(f"  {bypass} = and i1 {byp1}, {cnt_eq0}")
        udf1 = next_ssa("qudf1")
        lines.append(f"  {udf1} = and i1 {do_pop}, {cnt_eq0}")
        lines.append(f"  {underflow} = and i1 {udf1}, {not_push}")
        ovf1 = next_ssa("qovf1")
        lines.append(f"  {ovf1} = and i1 {do_push}, {not_pop}")
        lines.append(f"  {overflow} = and i1 {ovf1}, {cnt_eqd}")

        # Mux head slot from SSA registers
        head_cyc = f"%q_{ci}_cyc_0"
        head_limbs = [f"%q_{ci}_l_0_{li}" for li in range(n_limbs)]
        for s in range(1, depth):
            is_s = next_ssa("qhs")
            lines.append(f"  {is_s} = icmp eq i32 {head}, {s}")
            nc = next_ssa("qhc")
            lines.append(f"  {nc} = select i1 {is_s}, i32 %q_{ci}_cyc_{s}, i32 {head_cyc}")
            head_cyc = nc
            new_hl: list[str] = []
            for li in range(n_limbs):
                nl = next_ssa("qhl")
                lines.append(f"  {nl} = select i1 {is_s}, i32 %q_{ci}_l_{s}_{li}, i32 {head_limbs[li]}")
                new_hl.append(nl)
            head_limbs = new_hl

        pop_cyc = next_ssa("qpc")
        lines.append(f"  {pop_cyc} = select i1 {bypass}, i32 {active_cyc}, i32 {head_cyc}")
        pop_limbs: list[str] = []
        for li in range(n_limbs):
            pl = next_ssa("qpl")
            lines.append(f"  {pl} = select i1 {bypass}, i32 {flat_exp[li]}, i32 {head_limbs[li]}")
            pop_limbs.append(pl)

        # Report underflow (subcode = 2)
        merge_fail(underflow, checker_id, "2", flat_dut, ["0"])

        # Check latency & value mismatch on valid pop
        not_udf = next_ssa("qnudf")
        valid_pop = next_ssa("qvpop")
        lines.append(f"  {not_udf} = xor i1 {underflow}, 1")
        lines.append(f"  {valid_pop} = and i1 {do_pop}, {not_udf}")

        lat = next_ssa("qlat")
        lines.append(f"  {lat} = sub i32 {active_cyc}, {pop_cyc}")
        if cmp_ir.min_latency is not None:
            lt_min = next_ssa("qlmin")
            trig_min = next_ssa("qminf")
            lines.append(f"  {lt_min} = icmp ult i32 {lat}, {cmp_ir.min_latency}")
            lines.append(f"  {trig_min} = and i1 {valid_pop}, {lt_min}")
            merge_fail(trig_min, checker_id, "3", [lat], [str(cmp_ir.min_latency)])
        if cmp_ir.max_latency is not None:
            gt_max = next_ssa("qlmax")
            trig_max = next_ssa("qmaxf")
            lines.append(f"  {gt_max} = icmp ugt i32 {lat}, {cmp_ir.max_latency}")
            lines.append(f"  {trig_max} = and i1 {valid_pop}, {gt_max}")
            merge_fail(trig_max, checker_id, "4", [lat], [str(cmp_ir.max_latency)])

        # Full-width exact limb comparison
        seen_n = next_ssa("cseen")
        lines.append(f"  {seen_n} = or i1 %cmp_{ci}_seen, {valid_pop}")
        self._cmp_phis.append((f"%cmp_{ci}_seen", "i1", "false", seen_n))
        self._cmp_seen_next.append((checker_id, seen_n))
        trig_mm = _compare_limbs(valid_pop, pop_limbs, flat_dut)
        merge_fail(trig_mm, checker_id, "0", flat_dut, pop_limbs)

        # Report overflow (subcode = 1)
        merge_fail(overflow, checker_id, "1", [cnt], [str(depth)])

        # Timeout check on non-popping cycles (prevents silent DUT false-pass!)
        if cmp_ir.max_latency is not None:
            has_items = next_ssa("qhi")
            age = next_ssa("qage")
            too_old = next_ssa("qold")
            t1 = next_ssa("qto1")
            t2 = next_ssa("qto2")
            trig_to = next_ssa("qtof")
            lines.append(f"  {has_items} = icmp ne i32 {cnt}, 0")
            lines.append(f"  {age} = sub i32 {active_cyc}, {head_cyc}")
            lines.append(f"  {too_old} = icmp ugt i32 {age}, {cmp_ir.max_latency}")
            lines.append(f"  {t1} = and i1 {active_unfrozen_val}, {not_pop}")
            lines.append(f"  {t2} = and i1 {t1}, {has_items}")
            lines.append(f"  {trig_to} = and i1 {t2}, {too_old}")
            merge_fail(trig_to, checker_id, "4", [age], [str(cmp_ir.max_latency)])

        # Update ring buffer state
        not_byp = next_ssa("qnbyp")
        not_ovf = next_ssa("qnovf")
        rp1 = next_ssa("qrp1")
        real_push = next_ssa("qrpush")
        real_pop = next_ssa("qrpop")
        lines.append(f"  {not_byp} = xor i1 {bypass}, 1")
        lines.append(f"  {not_ovf} = xor i1 {overflow}, 1")
        lines.append(f"  {rp1} = and i1 {do_push}, {not_ovf}")
        lines.append(f"  {real_push} = and i1 {rp1}, {not_byp}")
        lines.append(f"  {real_pop} = and i1 {valid_pop}, {not_byp}")

        # Preserve frozen lane's pending queue when stop_on_all_done=True and another lane hits mid-reset
        if self.vir.stop_on_all_done:
            ord_keep_val = next_ssa("qkeep")
            lines.append(f"  {ord_keep_val} = or i1 {keep_state_val}, %v_lane_frozen")
        else:
            ord_keep_val = keep_state_val

        for s in range(depth):
            eq_t = next_ssa("qet")
            wr_s = next_ssa("qws")
            lines.append(f"  {eq_t} = icmp eq i32 {tail}, {s}")
            lines.append(f"  {wr_s} = and i1 {real_push}, {eq_t}")
            nc = next_ssa("qsc")
            nc_r = next_ssa("qscr")
            lines.append(f"  {nc} = select i1 {wr_s}, i32 {active_cyc}, i32 %q_{ci}_cyc_{s}")
            lines.append(f"  {nc_r} = select i1 {ord_keep_val}, i32 {nc}, i32 0")
            self._cmp_phis.append((f"%q_{ci}_cyc_{s}", "i32", "0", nc_r))
            for li in range(n_limbs):
                nl = next_ssa("qsl")
                nl_r = next_ssa("qslr")
                lines.append(f"  {nl} = select i1 {wr_s}, i32 {flat_exp[li]}, i32 %q_{ci}_l_{s}_{li}")
                lines.append(f"  {nl_r} = select i1 {ord_keep_val}, i32 {nl}, i32 0")
                self._cmp_phis.append((f"%q_{ci}_l_{s}_{li}", "i32", "0", nl_r))

        tinc = next_ssa("qtinc")
        twrap = next_ssa("qtwr")
        tadv = next_ssa("qtadv")
        tn1 = next_ssa("qtn1")
        tnext = next_ssa("qtn")
        lines.append(f"  {tinc} = add i32 {tail}, 1")
        lines.append(f"  {twrap} = icmp eq i32 {tinc}, {depth}")
        lines.append(f"  {tadv} = select i1 {twrap}, i32 0, i32 {tinc}")
        lines.append(f"  {tn1} = select i1 {real_push}, i32 {tadv}, i32 {tail}")
        lines.append(f"  {tnext} = select i1 {ord_keep_val}, i32 {tn1}, i32 0")

        hinc = next_ssa("qhinc")
        hwrap = next_ssa("qhwr")
        hadv = next_ssa("qhadv")
        hn1 = next_ssa("qhn1")
        hnext = next_ssa("qhn")
        lines.append(f"  {hinc} = add i32 {head}, 1")
        lines.append(f"  {hwrap} = icmp eq i32 {hinc}, {depth}")
        lines.append(f"  {hadv} = select i1 {hwrap}, i32 0, i32 {hinc}")
        lines.append(f"  {hn1} = select i1 {real_pop}, i32 {hadv}, i32 {head}")
        lines.append(f"  {hnext} = select i1 {ord_keep_val}, i32 {hn1}, i32 0")

        push32 = next_ssa("qp32")
        pop32 = next_ssa("qpo32")
        cadd = next_ssa("qca")
        csub = next_ssa("qcs")
        cnext = next_ssa("qcn")
        lines.append(f"  {push32} = zext i1 {real_push} to i32")
        lines.append(f"  {pop32} = zext i1 {real_pop} to i32")
        lines.append(f"  {cadd} = add i32 {cnt}, {push32}")
        lines.append(f"  {csub} = sub i32 {cadd}, {pop32}")
        lines.append(f"  {cnext} = select i1 {ord_keep_val}, i32 {csub}, i32 0")

        self._cmp_phis.append((head, "i32", "0", hnext))
        self._cmp_phis.append((tail, "i32", "0", tnext))
        self._cmp_phis.append((cnt, "i32", "0", cnext))
        return {"cmp_i1": valid_pop, "pend_i32": cnext}

    def emit_loop_phis(self, loop_back_label: str) -> list[str]:
        """Emit all VerificationIR loop PHIs using the resolved loop_back_label."""
        phis: list[str] = []
        # Stream driver state PHIs
        for di, drv in enumerate(self.vir.stream_drivers):
            dn = self._drv_next[di]
            w = drv.width
            phis.append(f"  %drv_{di}_hold = phi i1 [ false, %init ], [ {dn['hold']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_hdata = phi i{w} [ 0, %init ], [ {dn['hdata']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_hlast = phi i1 [ false, %init ], [ {dn['hlast']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_hfirst = phi i1 [ false, %init ], [ {dn['hfirst']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_hidx = phi i32 [ 0, %init ], [ {dn['hidx']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_widx = phi i32 [ 0, %init ], [ {dn['widx']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_fidx = phi i32 [ 0, %init ], [ {dn['fidx']}, %{loop_back_label} ]")


        # prev(port) PHIs
        for pname in self.prev_ports:
            pw = self.prev_port_widths[pname]
            phis.append(f"  %prev_{pname} = phi i{pw} [ 0, %init ], [ {self._prev_next[pname]}, %{loop_back_label} ]")

        # Compare alignment PHIs (shift register / ring buffer)
        for name, ty, init_v, nxt_v in self._cmp_phis:
            phis.append(f"  {name} = phi {ty} [ {init_v}, %init ], [ {nxt_v}, %{loop_back_label} ]")

        # Failure latch PHIs
        phis.append(f"  %v_failed = phi i1 [ false, %init ], [ {self._fail_next['failed']}, %{loop_back_label} ]")
        phis.append(f"  %v_fcyc = phi i32 [ 0, %init ], [ {self._fail_next['fcyc']}, %{loop_back_label} ]")
        phis.append(f"  %v_fcid = phi i32 [ 0, %init ], [ {self._fail_next['fcid']}, %{loop_back_label} ]")
        phis.append(f"  %v_fsub = phi i32 [ 0, %init ], [ {self._fail_next['fsub']}, %{loop_back_label} ]")
        fa_n, fe_n = self._fail_limb_next
        for li in range(self.max_fail_limbs):
            phis.append(f"  %v_fact_{li} = phi i32 [ 0, %init ], [ {fa_n[li]}, %{loop_back_label} ]")
            phis.append(f"  %v_fexp_{li} = phi i32 [ 0, %init ], [ {fe_n[li]}, %{loop_back_label} ]")

        # Coverage counter PHIs
        for bi, bn in enumerate(self._cov_next):
            phis.append(f"  %v_cov_{bi} = phi i32 [ 0, %init ], [ {bn}, %{loop_back_label} ]")
        # Coverage witness first-hit active cycle PHIs (0xFFFFFFFF sentinel = not hit)
        for bi, wn in enumerate(self._cov_wcyc_next):
            phis.append(f"  %v_cov_w_{bi} = phi i32 [ -1, %init ], [ {wn}, %{loop_back_label} ]")
        # R24 line-coverage bitmap PHIs
        for wi, lnxt in enumerate(self._lcov_next):
            phis.append(f"  %v_lcov_{wi} = phi i32 [ 0, %init ], [ {lnxt}, %{loop_back_label} ]")

        # RTL $assume invalidation sticky PHI
        if self._rtl_assume_bad_next is not None:
            phis.append(f"  %rtl_assumed_bad = phi i1 [ false, %init ], [ {self._rtl_assume_bad_next}, %{loop_back_label} ]")

        # Effectiveness counter PHIs
        for ai, aen in enumerate(self._asrt_eff_next):
            phis.append(f"  %asrt_{ai}_eff_en = phi i32 [ 0, %init ], [ {aen}, %{loop_back_label} ]")
        for ci, ce in enumerate(self._cmp_eff_next):
            phis.append(f"  %cmp_{ci}_eff_gen = phi i32 [ 0, %init ], [ {ce['gen']}, %{loop_back_label} ]")
            phis.append(f"  %cmp_{ci}_eff_acc = phi i32 [ 0, %init ], [ {ce['acc']}, %{loop_back_label} ]")
            phis.append(f"  %cmp_{ci}_eff_cmp = phi i32 [ 0, %init ], [ {ce['cmp']}, %{loop_back_label} ]")
        for di, de in enumerate(self._drv_eff_next):
            phis.append(f"  %drv_{di}_eff_gen = phi i32 [ 0, %init ], [ {de['gen']}, %{loop_back_label} ]")
            phis.append(f"  %drv_{di}_eff_acc = phi i32 [ 0, %init ], [ {de['acc']}, %{loop_back_label} ]")
        for ri, raen in enumerate(self._rtl_asrt_eff_next):
            phis.append(f"  %rtl_asrt_{ri}_eff_en = phi i32 [ 0, %init ], [ {raen}, %{loop_back_label} ]")

        # Actor state & i64 check-hit PHIs
        for ai, dn in enumerate(self._actor_done_next):
            phis.append(f"  %act_done_{ai} = phi i1 [ false, %init ], [ {dn}, %{loop_back_label} ]")
            phis.append(
                f"  %act_epoch_{ai} = phi i32 [ 0, %init ], [ {self._actor_epoch_next[ai]}, %{loop_back_label} ]"
            )
        for ai, hits_list in enumerate(self._actor_chk_hits_next):
            for k, hn in enumerate(hits_list):
                phis.append(f"  %act_chk_{ai}_{k} = phi i64 [ 0, %init ], [ {hn}, %{loop_back_label} ]")
        for ai, met_list in enumerate(self._actor_metric_next):
            for m, mn in enumerate(met_list):
                phis.append(f"  %act_met_{ai}_{m} = phi i64 [ 0, %init ], [ {mn}, %{loop_back_label} ]")
        if self.vir.stop_on_all_done:
            phis.append(f"  %v_lane_frozen = phi i1 [ false, %init ], [ {self._lane_frozen_next}, %{loop_back_label} ]")

        return phis

    def emit_done(self) -> list[str]:
        """Emit first-fail capture (lock-free block SharedMem reduction for word, or legacy single-slot)
        + metrics flush (with i64 Actor counters) + block-level SharedMem coverage reduction.
        """
        lines: list[str] = []
        fn = self._fail_next
        fa_n, fe_n = self._fail_limb_next
        has_actor_metrics = any(bool(h) for h in self._actor_chk_hits_next) or any(
            bool(m) for m in self._actor_metric_next
        )
        has_metrics = bool(
            self._asrt_eff_next
            or self._cmp_eff_next
            or self._drv_eff_next
            or self._rtl_asrt_eff_next
            or has_actor_metrics
        )

        final_failed = fn["failed"]
        final_fcyc = fn["fcyc"]
        final_cid = fn["fcid"]
        final_sub = fn["fsub"]
        cmp_seen_list = getattr(self, "_cmp_seen_next", [])
        if cmp_seen_list:
            vac_any = "false"
            vac_cid = "0"
            for vi, (cid_v, seen_var) in enumerate(cmp_seen_list):
                is_vac = f"%v_vac_{vi}"
                lines.append(f"  {is_vac} = xor i1 {seen_var}, 1")
                if vac_any == "false":
                    vac_any = is_vac
                    vac_cid = str(cid_v)
                else:
                    nv_np = f"%v_vacnp_{vi}"
                    nv_tk = f"%v_vactk_{vi}"
                    nv_any = f"%v_vacany_{vi}"
                    nv_cid = f"%v_vaccid_{vi}"
                    lines.append(f"  {nv_np} = xor i1 {vac_any}, 1")
                    lines.append(f"  {nv_tk} = and i1 {nv_np}, {is_vac}")
                    lines.append(f"  {nv_any} = or i1 {vac_any}, {is_vac}")
                    lines.append(f"  {nv_cid} = select i1 {nv_tk}, i32 {cid_v}, i32 {vac_cid}")
                    vac_any, vac_cid = nv_any, nv_cid
            if self._rtl_assume_bad_next is not None:
                lines.append(f"  %v_assume_ok_done = xor i1 {self._rtl_assume_bad_next}, 1")
                lines.append(f"  %v_vac_gated = and i1 {vac_any}, %v_assume_ok_done")
                vac_any = "%v_vac_gated"
            lines.append(f"  %v_nofail_yet = xor i1 {fn['failed']}, 1")
            lines.append(f"  %v_vac_only = and i1 %v_nofail_yet, {vac_any}")
            lines.append(f"  %v_final_failed = or i1 {fn['failed']}, {vac_any}")
            act_cnt_src = "%v_act_cnt_next" if self.use_block_fail_reduce else "%num_cycles"
            lines.append(f"  %v_vac_cyc0 = sub i32 {act_cnt_src}, 1")
            lines.append(f"  %v_vac_cyc1 = icmp ugt i32 {act_cnt_src}, 0")
            lines.append("  %v_vac_cyc = select i1 %v_vac_cyc1, i32 %v_vac_cyc0, i32 0")
            lines.append(f"  %v_final_fcyc = select i1 %v_vac_only, i32 %v_vac_cyc, i32 {fn['fcyc']}")
            lines.append(f"  %v_final_cid = select i1 %v_vac_only, i32 {vac_cid}, i32 {fn['fcid']}")
            lines.append(f"  %v_final_sub = select i1 %v_vac_only, i32 5, i32 {fn['fsub']}")
            final_failed = "%v_final_failed"
            final_fcyc = "%v_final_fcyc"
            final_cid = "%v_final_cid"
            final_sub = "%v_final_sub"

        def _emit_metrics_flush_block(next_lbl: str) -> None:
            lines.append("v_meas_flush:")
            slot_entries_i32: list[tuple[int, str, str]] = []
            ml = self.metric_layout
            for ai, aen in enumerate(self._asrt_eff_next):
                slot_entries_i32.append((ml.assertions_offset + ai, f"a_{ai}", aen))
            for ci, ce in enumerate(self._cmp_eff_next):
                for sub_i, key in enumerate(("gen", "acc", "cmp", "pend")):
                    slot_entries_i32.append((ml.compares_offset + ci * 4 + sub_i, f"c_{ci}_{sub_i}", ce[key]))
            for di, de in enumerate(self._drv_eff_next):
                for sub_i, key in enumerate(("gen", "acc")):
                    slot_entries_i32.append((ml.stream_drivers_offset + di * 2 + sub_i, f"d_{di}_{sub_i}", de[key]))
            for ri, raen in enumerate(self._rtl_asrt_eff_next):
                slot_entries_i32.append((ml.rtl_asserts_offset + ri, f"ra_{ri}", raen))

            for slot, tag, val in slot_entries_i32:
                lines.append(f"  %mf_nz_{tag} = icmp ne i32 {val}, 0")
                lines.append(f"  br i1 %mf_nz_{tag}, label %mf_add_{tag}, label %mf_nxt_{tag}")
                lines.append(f"mf_add_{tag}:")
                lines.append(f"  %mf_v64_{tag} = zext i32 {val} to i64")
                lines.append(f"  %mf_p_{tag} = getelementptr inbounds i64, ptr addrspace(1) %metric_counts, i64 {slot}")
                lines.append(
                    f"  %mf_o_{tag} = atomicrmw add ptr addrspace(1) %mf_p_{tag}, i64 %mf_v64_{tag} monotonic"
                )
                lines.append(f"  br label %mf_nxt_{tag}")
                lines.append(f"mf_nxt_{tag}:")

            # Actor check-hit counters (i64 native, overflow-proof)
            ac_slot = ml.actor_check_base_offset
            for ai, hits_list in enumerate(self._actor_chk_hits_next):
                for k, hval64 in enumerate(hits_list):
                    tag = f"ac_{ai}_{k}"
                    lines.append(f"  %mf_nz_{tag} = icmp ne i64 {hval64}, 0")
                    lines.append(f"  br i1 %mf_nz_{tag}, label %mf_add_{tag}, label %mf_nxt_{tag}")
                    lines.append(f"mf_add_{tag}:")
                    lines.append(
                        f"  %mf_p_{tag} = getelementptr inbounds i64, ptr addrspace(1) %metric_counts, i64 {ac_slot}"
                    )
                    lines.append(
                        f"  %mf_o_{tag} = atomicrmw add ptr addrspace(1) %mf_p_{tag}, i64 {hval64} monotonic"
                    )
                    lines.append(f"  br label %mf_nxt_{tag}")
                    lines.append(f"mf_nxt_{tag}:")
                    ac_slot += 1

            # Actor custom non-failing u64 metric accumulators
            am_slot = ml.actor_metric_base_offset
            for ai, met_list in enumerate(self._actor_metric_next):
                for m, mval64 in enumerate(met_list):
                    tag = f"am_{ai}_{m}"
                    lines.append(f"  %mf_nz_{tag} = icmp ne i64 {mval64}, 0")
                    lines.append(f"  br i1 %mf_nz_{tag}, label %mf_add_{tag}, label %mf_nxt_{tag}")
                    lines.append(f"mf_add_{tag}:")
                    lines.append(
                        f"  %mf_p_{tag} = getelementptr inbounds i64, ptr addrspace(1) %metric_counts, i64 {am_slot}"
                    )
                    lines.append(
                        f"  %mf_o_{tag} = atomicrmw add ptr addrspace(1) %mf_p_{tag}, i64 {mval64} monotonic"
                    )
                    lines.append(f"  br label %mf_nxt_{tag}")
                    lines.append(f"mf_nxt_{tag}:")
                    am_slot += 1

            lines.append(f"  br label %{next_lbl}")

        def _emit_cov_local_block(next_lbl: str) -> None:
            n = self.total_cov_bins
            wit_base = self.witness_u32_offset
            lines.append("v_cov_local:")
            for bi, bn in enumerate(self._cov_next):
                lines.append(f"  %vc_nz_{bi} = icmp ne i32 {bn}, 0")
                lines.append(f"  br i1 %vc_nz_{bi}, label %vc_sh_{bi}, label %vc_nxt_{bi}")
                lines.append(f"vc_sh_{bi}:")
                lines.append(
                    f"  %vc_sp_{bi} = getelementptr inbounds [{n} x i32], ptr addrspace(3) @sh_cov, i32 0, i32 {bi}"
                )
                lines.append(f"  %vc_so_{bi} = atomicrmw add ptr addrspace(3) %vc_sp_{bi}, i32 {bn} monotonic")
                lines.append(f"  br label %vc_nxt_{bi}")
                lines.append(f"vc_nxt_{bi}:")
            wit_base_i64 = wit_base // 2
            if self._rtl_assume_bad_next is not None:
                lines.append(f"  %vw_inst_ok = xor i1 {self._rtl_assume_bad_next}, 1")
            for bi, wn in enumerate(self._cov_wcyc_next):
                w_off_i64 = wit_base_i64 + bi
                lines.append(f"  %vw_hit0_{bi} = icmp ne i32 {wn}, -1")
                if self._rtl_assume_bad_next is not None:
                    lines.append(f"  %vw_hit_{bi} = and i1 %vw_hit0_{bi}, %vw_inst_ok")
                else:
                    lines.append(f"  %vw_hit_{bi} = or i1 %vw_hit0_{bi}, false")
                lines.append(f"  br i1 %vw_hit_{bi}, label %vw_min_{bi}, label %vw_nxt_{bi}")
                lines.append(f"vw_min_{bi}:")
                lines.append(f"  %vw_c64_{bi} = zext i32 {wn} to i64")
                lines.append(f"  %vw_sh_{bi} = shl i64 %vw_c64_{bi}, 32")
                lines.append(f"  %vw_g64_{bi} = zext i32 %gid to i64")
                lines.append(f"  %vw_pk_{bi} = or i64 %vw_sh_{bi}, %vw_g64_{bi}")
                lines.append(
                    f"  %vw_wp_{bi} = getelementptr inbounds i64, ptr addrspace(1) %cov_counts, i64 {w_off_i64}"
                )
                lines.append(
                    f"  %vw_wo_{bi} = atomicrmw umin ptr addrspace(1) %vw_wp_{bi}, i64 %vw_pk_{bi} monotonic, align 8"
                )
                lines.append(f"  br label %vw_nxt_{bi}")
                lines.append(f"vw_nxt_{bi}:")
            lines.append(f"  br label %{next_lbl}")

        def _emit_lcov_flush_block(next_label: str) -> None:
            lbase = self.line_cov_u32_offset
            lines.append("v_lcov_flush:")
            if self._rtl_assume_bad_next is not None:
                lines.append(
                    f"  br i1 {self._rtl_assume_bad_next}, label %{next_label}, label %v_lcov_do"
                )
                lines.append("v_lcov_do:")
            for wi, lval in enumerate(self._lcov_next):
                lines.append(f"  %lc_nz_{wi} = icmp ne i32 {lval}, 0")
                lines.append(f"  br i1 %lc_nz_{wi}, label %v_lcov_wr_{wi}, label %v_lcov_nxt_{wi}")
                lines.append(f"v_lcov_wr_{wi}:")
                lines.append(
                    f"  %lc_p_{wi} = getelementptr inbounds i32, ptr addrspace(1) %cov_counts, i64 {lbase + wi}"
                )
                lines.append(
                    f"  %lc_old_{wi} = atomicrmw or ptr addrspace(1) %lc_p_{wi}, i32 {lval} monotonic, align 4"
                )
                lines.append(f"  br label %v_lcov_nxt_{wi}")
                lines.append(f"v_lcov_nxt_{wi}:")
            lines.append(f"  br label %{next_label}")

        has_lcov = self.line_cov_u32_count > 0

        if self.use_block_fail_reduce:
            # D3: Capability-gated .tape tail slot export: write updated %v_act_cnt_next to tape_out[total_cyc * wpc]
            lines.extend([
                "  %tt_eq = icmp eq i32 %gid, %tape_inst_id",
                "  %tt_ok = icmp ne ptr addrspace(1) %tape_out, null",
                "  %tt_do = and i1 %tt_eq, %tt_ok",
                "  br i1 %tt_do, label %v_tape_tail_wr, label %v_tape_tail_done",
                "v_tape_tail_wr:",
                "  %tt_tot64 = zext i32 %total_cyc to i64",
                f"  %tt_off = mul i64 %tt_tot64, {self.tape_words_per_cycle}",
                "  %tt_gp = getelementptr inbounds i32, ptr addrspace(1) %tape_out, i64 %tt_off",
                "  store i32 %v_act_cnt_next, ptr addrspace(1) %tt_gp, align 4",
                "  br label %v_tape_tail_done",
                "v_tape_tail_done:",
            ])
            # 100% Lock-Free Block-Level SharedMem first_fail reduction (zero spinlocks, zero SIMT deadlock)
            lines.append(f"  %fk_c64 = zext i32 {final_fcyc} to i64")
            lines.append("  %fk_sh = shl i64 %fk_c64, 32")
            lines.append("  %fk_g64 = zext i32 %gid to i64")
            lines.append("  %fk_raw = or i64 %fk_sh, %fk_g64")
            lines.append(f"  %my_fail_key = select i1 {final_failed}, i64 %fk_raw, i64 -1")
            after_cov_local = "v_lcov_flush" if has_lcov else "v_inb_to_bar"
            after_metrics = "v_cov_local" if self.total_cov_bins > 0 else after_cov_local
            after_fail_sh = "v_meas_flush" if has_metrics else after_metrics
            lines.append(f"  br i1 {final_failed}, label %v_sh_fail_add, label %{after_fail_sh}")
            lines.append("v_sh_fail_add:")
            lines.append("  %sf_oc = atomicrmw add ptr addrspace(3) @sh_fail_cnt, i32 1 monotonic")
            lines.append("  %sf_ok = atomicrmw umin ptr addrspace(3) @sh_fail_key, i64 %my_fail_key monotonic, align 8")
            lines.append(f"  br label %{after_fail_sh}")

            if has_metrics:
                _emit_metrics_flush_block(after_metrics)
            if self.total_cov_bins > 0:
                _emit_cov_local_block(after_cov_local)
            if has_lcov:
                _emit_lcov_flush_block("v_inb_to_bar")

            lines.append("v_inb_to_bar:")
            lines.append("  br label %v_blk_barrier")
            lines.append("oob_done:")
            lines.append("  br label %v_blk_barrier")
            lines.append("v_blk_barrier:")
            lines.append(f"  %fb_failed = phi i1 [ {final_failed}, %v_inb_to_bar ], [ false, %oob_done ]")
            lines.append("  %fb_key = phi i64 [ %my_fail_key, %v_inb_to_bar ], [ -1, %oob_done ]")
            lines.append(f"  %fb_fcyc = phi i32 [ {final_fcyc}, %v_inb_to_bar ], [ 0, %oob_done ]")
            lines.append(f"  %fb_fcid = phi i32 [ {final_cid}, %v_inb_to_bar ], [ 0, %oob_done ]")
            lines.append(f"  %fb_fsub = phi i32 [ {final_sub}, %v_inb_to_bar ], [ 0, %oob_done ]")
            for li in range(self.max_fail_limbs):
                lines.append(f"  %fb_fa_{li} = phi i32 [ {fa_n[li]}, %v_inb_to_bar ], [ 0, %oob_done ]")
                lines.append(f"  %fb_fe_{li} = phi i32 [ {fe_n[li]}, %v_inb_to_bar ], [ 0, %oob_done ]")

            lines.append("  call void @llvm.nvvm.barrier0()")
            stride = self.fail_buf_u32_count
            lines.append("  %fb_bid64 = zext i32 %bid to i64")
            lines.append(f"  %fb_base = mul i64 %fb_bid64, {stride}")
            lines.append("  %fb_is_t0 = icmp eq i32 %tid, 0")
            lines.append("  br i1 %fb_is_t0, label %v_blk_wr_cnt, label %v_blk_chk_win")
            lines.append("v_blk_wr_cnt:")
            lines.append("  %fb_cnt = load i32, ptr addrspace(3) @sh_fail_cnt, align 4")
            lines.append("  %fb_cnt_p = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 %fb_base")
            lines.append("  store i32 %fb_cnt, ptr addrspace(1) %fb_cnt_p, align 4")
            lines.append("  br label %v_blk_chk_win")
            lines.append("v_blk_chk_win:")
            lines.append("  %fb_best = load i64, ptr addrspace(3) @sh_fail_key, align 8")
            lines.append("  %fb_eq = icmp eq i64 %fb_key, %fb_best")
            lines.append("  %fb_win = and i1 %fb_failed, %fb_eq")
            after_win = "v_cov_flush_hdr" if self.total_cov_bins > 0 else "exit"
            lines.append(f"  br i1 %fb_win, label %v_blk_wr_win, label %{after_win}")
            lines.append("v_blk_wr_win:")
            header_vals = (
                (1, "1"),
                (2, "%gid"),
                (3, "%fb_fcyc"),
                (4, "%fb_fcid"),
                (5, "%fb_fsub"),
                (6, str(self.max_fail_limbs)),
                (7, "0"),
            )
            for slot_i, val_expr in header_vals:
                lines.append(f"  %fb_off_{slot_i} = add i64 %fb_base, {slot_i}")
                lines.append(
                    f"  %fb_p_{slot_i} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 %fb_off_{slot_i}"
                )
                lines.append(f"  store i32 {val_expr}, ptr addrspace(1) %fb_p_{slot_i}, align 4")
            for li in range(self.max_fail_limbs):
                act_slot = FAIL_HEADER_U32 + li
                exp_slot = FAIL_HEADER_U32 + self.max_fail_limbs + li
                lines.append(f"  %fb_oa_{li} = add i64 %fb_base, {act_slot}")
                lines.append(
                    f"  %fb_pa_{li} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 %fb_oa_{li}"
                )
                lines.append(f"  store i32 %fb_fa_{li}, ptr addrspace(1) %fb_pa_{li}, align 4")
                lines.append(f"  %fb_oe_{li} = add i64 %fb_base, {exp_slot}")
                lines.append(
                    f"  %fb_pe_{li} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 %fb_oe_{li}"
                )
                lines.append(f"  store i32 %fb_fe_{li}, ptr addrspace(1) %fb_pe_{li}, align 4")
            lines.append(f"  br label %{after_win}")

            if self.total_cov_bins > 0:
                n = self.total_cov_bins
                lines.extend([
                    "v_cov_flush_hdr:",
                    "  %vcf_i = phi i32 [ %tid, %v_blk_chk_win ], [ %tid, %v_blk_wr_win ], [ %vcf_next, %v_cov_flush_step ]",
                    f"  %vcf_ok = icmp ult i32 %vcf_i, {n}",
                    "  br i1 %vcf_ok, label %v_cov_flush_body, label %exit",
                    "v_cov_flush_body:",
                    f"  %vcf_sp = getelementptr inbounds [{n} x i32], ptr addrspace(3) @sh_cov, i32 0, i32 %vcf_i",
                    "  %vcf_val = load i32, ptr addrspace(3) %vcf_sp, align 4",
                    "  %vcf_nz = icmp ne i32 %vcf_val, 0",
                    "  br i1 %vcf_nz, label %v_cov_flush_add, label %v_cov_flush_step",
                    "v_cov_flush_add:",
                    "  %vcf_i64 = zext i32 %vcf_i to i64",
                    "  %vcf_gp = getelementptr inbounds i32, ptr addrspace(1) %cov_counts, i64 %vcf_i64",
                    "  %vcf_old = atomicrmw add ptr addrspace(1) %vcf_gp, i32 %vcf_val monotonic",
                    "  br label %v_cov_flush_step",
                    "v_cov_flush_step:",
                    "  %vcf_next = add i32 %vcf_i, %bdim",
                    "  br label %v_cov_flush_hdr",
                ])
            return lines

        # Legacy single-slot path (used only by warp-kway)
        after_fail = "v_meas_flush" if has_metrics else ("v_cov_local" if self.total_cov_bins > 0 else "exit")
        lines.append(f"  br i1 {final_failed}, label %v_report_fail, label %{after_fail}")
        lines.append("v_report_fail:")
        lines.append("  %fr_cnt_p = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 0")
        lines.append("  %fr_cnt_old = atomicrmw add ptr addrspace(1) %fr_cnt_p, i32 1 monotonic")
        lines.append("  %fr_lock_p = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 1")
        lines.append("  %fr_cas = cmpxchg ptr addrspace(1) %fr_lock_p, i32 0, i32 1 acq_rel monotonic")
        lines.append("  %fr_won = extractvalue { i32, i1 } %fr_cas, 1")
        lines.append(f"  br i1 %fr_won, label %v_write_first_fail, label %{after_fail}")
        lines.append("v_write_first_fail:")
        header_vals = (
            (2, "%gid"),
            (3, final_fcyc),
            (4, final_cid),
            (5, final_sub),
            (6, str(self.max_fail_limbs)),
            (7, "0"),
        )
        for slot_i, val_expr in header_vals:
            lines.append(f"  %fr_p_{slot_i} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 {slot_i}")
            lines.append(f"  store i32 {val_expr}, ptr addrspace(1) %fr_p_{slot_i}, align 4")
        for li in range(self.max_fail_limbs):
            act_slot = FAIL_HEADER_U32 + li
            exp_slot = FAIL_HEADER_U32 + self.max_fail_limbs + li
            lines.append(f"  %fr_pa_{li} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 {act_slot}")
            lines.append(f"  store i32 {fa_n[li]}, ptr addrspace(1) %fr_pa_{li}, align 4")
            lines.append(f"  %fr_pe_{li} = getelementptr inbounds i32, ptr addrspace(1) %fail_rec, i64 {exp_slot}")
            lines.append(f"  store i32 {fe_n[li]}, ptr addrspace(1) %fr_pe_{li}, align 4")
        lines.append(f"  br label %{after_fail}")

        if has_metrics:
            _emit_metrics_flush_block("v_cov_local" if self.total_cov_bins > 0 else "exit")

        if self.total_cov_bins > 0:
            n = self.total_cov_bins
            _emit_cov_local_block("v_cov_barrier")
            lines.extend([
                "oob_done:",
                "  br label %v_cov_barrier",
                "v_cov_barrier:",
                "  call void @llvm.nvvm.barrier0()",
                "  br label %v_cov_flush_hdr",
                "v_cov_flush_hdr:",
                "  %vcf_i = phi i32 [ %tid, %v_cov_barrier ], [ %vcf_next, %v_cov_flush_step ]",
                f"  %vcf_ok = icmp ult i32 %vcf_i, {n}",
                "  br i1 %vcf_ok, label %v_cov_flush_body, label %exit",
                "v_cov_flush_body:",
                f"  %vcf_sp = getelementptr inbounds [{n} x i32], ptr addrspace(3) @sh_cov, i32 0, i32 %vcf_i",
                "  %vcf_val = load i32, ptr addrspace(3) %vcf_sp, align 4",
                "  %vcf_nz = icmp ne i32 %vcf_val, 0",
                "  br i1 %vcf_nz, label %v_cov_flush_add, label %v_cov_flush_step",
                "v_cov_flush_add:",
                "  %vcf_i64 = zext i32 %vcf_i to i64",
                "  %vcf_gp = getelementptr inbounds i32, ptr addrspace(1) %cov_counts, i64 %vcf_i64",
                "  %vcf_old = atomicrmw add ptr addrspace(1) %vcf_gp, i32 %vcf_val monotonic",
                "  br label %v_cov_flush_step",
                "v_cov_flush_step:",
                "  %vcf_next = add i32 %vcf_i, %bdim",
                "  br label %v_cov_flush_hdr",
            ])

        return lines
