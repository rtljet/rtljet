"""W5-06: 4-Path Random Synchronous Netlist Differential Fuzzer.

Generates deterministic, seed-reproducible random synchronous Verilog designs
exercising:
  1. Mixed-width arithmetic, bitwise, reduction, slice/concat, mux, and signed/unsigned
     shift & comparison operations (widths 1..40 bits).
  2. DFF packing (narrow uniform/mixed-control + wide unpacked), sync/async reset
     (active-high and active-low), clock enables, and explicit initial values.
  3. `$mem_v2` arrays (read-first & write-first/transparent, narrow i8/i16 & wide i32,
     SMEM-resident & GMEM-spilled, `RD_EN`, `RD_SRST`, non-zero `OFFSET`, non-pow2 OOB,
     and partial byte/bit write enables).

Cross-checks up to 4 independent execution paths against Verilator:
  - `bitsliced` GPU vs Verilator (memory-free designs)
  - `word` GPU vs Verilator (all designs)
  - `warp-kway` GPU vs Verilator (memory-free designs)
  - `Bench(backend="cpu")` vs `Bench(backend="gpu")` (output signatures 0-Diff)
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pytest

from rtljet.compiler.nvptx import compile_design
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.verilator import verify_parity
from rtljet.runtime.cuda import detect_gpu
from rtljet.verify import Bench

HAS_GPU_VERILATOR_STACK = bool(
    find_yosys()
    and shutil.which("verilator")
    and shutil.which("opt")
    and shutil.which("llc")
    and detect_gpu()
)


@dataclass(frozen=True)
class FuzzCase:
    seed: int
    profile: str
    top: str
    sv_source: str
    has_mem: bool
    reset_active_low: bool
    reset_port: str


def generate_random_synchronous_rtl(
    seed: int,
    *,
    profile: str = "comb_dff",
) -> FuzzCase:
    """Deterministically generate a random synchronous SystemVerilog module.

    Supported profiles:
      - ``comb_dff``: mixed-width arithmetic/shifts/signedness + DFF packing/reset/init.
      - ``mem_sync``: synchronous-read ``$mem_v2`` (read-first/write-first, SMEM/GMEM,
        narrow/wide, RD_EN/RD_SRST/OFFSET/OOB, byte-enables) + comb/DFF logic.
      - ``mem_async``: asynchronous-read ``$mem_v2`` (SMEM/GMEM, narrow/wide, OFFSET/OOB,
        chained comb logic after async read) + comb/DFF logic.
      - ``mem_init``: writable ``$mem_v2`` with non-zero ``initial`` contents (SMEM/GMEM,
        sync or async read) + comb/DFF logic.
    """
    if profile not in ("comb_dff", "mem_sync", "mem_async", "mem_init"):
        raise ValueError(f"Unknown fuzzer profile: {profile!r}")

    rng = random.Random(seed)
    top = f"fuzz_{profile}_{seed}"
    rst_low = bool(rng.randint(0, 1))
    rst_port = "rst_n" if rst_low else "rst"
    rst_cond = f"!{rst_port}" if rst_low else rst_port

    lines: list[str] = []
    ports: list[str] = ["  input  logic clk", f"  input  logic {rst_port}"]

    # Data inputs with mixed widths (including 1-bit, narrow, 32-bit, and >32-bit)
    in_widths = [rng.choice([1, 3, 5, 7, 8, 11, 16, 23, 32, 37]) for _ in range(rng.randint(4, 6))]
    in_signed = [bool(rng.randint(0, 1)) if w >= 3 else False for w in in_widths]
    in_names: list[tuple[str, int, bool]] = []
    for idx, (w, sg) in enumerate(zip(in_widths, in_signed)):
        nm = f"in_{idx}"
        in_names.append((nm, w, sg))
        s_kw = "signed " if sg else ""
        if w == 1:
            ports.append(f"  input  logic {nm}")
        else:
            ports.append(f"  input  logic {s_kw}[{w - 1}:0] {nm}")

    # Dedicated control inputs for enables/memories
    ports.append("  input  logic en_a")
    ports.append("  input  logic en_b")
    in_names.append(("en_a", 1, False))
    in_names.append(("en_b", 1, False))

    has_mem = profile in ("mem_sync", "mem_async", "mem_init")
    if has_mem:
        ports.append("  input  logic [9:0] m_waddr")
        ports.append("  input  logic [9:0] m_raddr")
        ports.append("  input  logic [31:0] m_wdata")
        ports.append("  input  logic [3:0] m_we")
        ports.append("  input  logic m_re")

    # Outputs (2..4 outputs of mixed widths, including >32-bit)
    out_widths = [rng.choice([8, 12, 16, 24, 32, 40]) for _ in range(rng.randint(2, 4))]
    for idx, w in enumerate(out_widths):
        ports.append(f"  output logic [{w - 1}:0] out_{idx}")

    lines.append(f"module {top} (")
    lines.append(",\n".join(ports))
    lines.append(");")

    # State DFFs: mix of narrow (packed) and wide (unpacked), sync/async/unreset+init, en/no-en
    n_dffs = rng.randint(6, 11)
    dff_specs: list[tuple[str, int, str, bool, int]] = []
    # (name, width, rst_kind, has_en, rst_val)
    # Note: keep single reset polarity per net; mix sync reset, async reset, and no-reset+init.
    # Avoid mixing async and sync reset on the same reset port only if needed—actually Yosys/RTLJet
    # supports both $adff and $sdff on the same reset net as long as polarity matches!
    for i in range(n_dffs):
        w = rng.choice([1, 2, 4, 7, 8, 11, 16, 21, 32, 36])
        rst_kind = rng.choice(["sync", "sync", "async", "init_only"])
        has_en = bool(rng.randint(0, 1))
        mask = (1 << w) - 1
        rst_val = rng.randint(0, mask)
        nm = f"r_{i}"
        dff_specs.append((nm, w, rst_kind, has_en, rst_val))
        if w == 1:
            init_s = f" = 1'b{rst_val & 1}" if rst_kind == "init_only" else ""
            lines.append(f"  logic {nm}{init_s};")
        else:
            init_s = f" = {w}'h{rst_val:x}" if rst_kind == "init_only" else ""
            lines.append(f"  logic [{w - 1}:0] {nm}{init_s};")

    # Available signals pool: (expr_name, width)
    pool: list[tuple[str, int]] = [(nm, w) for nm, w, _ in in_names]
    pool.extend((nm, w) for nm, w, _, _, _ in dff_specs)

    def _fit_expr(expr: str, src_w: int, dst_w: int) -> str:
        if src_w == dst_w:
            return expr
        if src_w > dst_w:
            if dst_w == 1:
                return f"{expr}[0]"
            return f"{expr}[{dst_w - 1}:0]"
        pad = dst_w - src_w
        return f"{{{pad}'d0, {expr}}}"

    # Optional $mem_v2 blocks
    mem_rd_signals: list[tuple[str, int]] = []
    if has_mem:
        n_mems = rng.randint(1, 2)
        for mi in range(n_mems):
            mw = rng.choice([2, 5, 8, 12, 16, 24, 32])
            # Mix SMEM-resident and GMEM-spilled (and non-pow2 sizes for OOB!)
            if mi == 0 and rng.randint(0, 1) == 1:
                msize = rng.choice([300, 512])  # spills to GMEM when mw>=9 or msize>=400
                moff = 0 if msize == 512 else rng.choice([0, 4])
            else:
                msize = rng.choice([16, 24, 32, 48])
                moff = rng.choice([0, 0, 3])
            abits = max(4, (msize + moff - 1).bit_length())
            if rng.randint(0, 1) == 1 and abits < 10:
                # Deliberately use 1 extra address bit to trigger OOB accesses!
                abits += 1
            hi_idx = moff + msize - 1
            mem_name = f"mem_{mi}"
            lines.append(f"  logic [{mw - 1}:0] {mem_name} [{moff}:{hi_idx}];")

            # Optional non-zero initial block for mem_init profile
            if profile == "mem_init":
                lines.append("  initial begin")
                mask_m = (1 << mw) - 1
                for idx_e in range(moff, hi_idx + 1):
                    val_e = ((seed * 131 + mi * 17 + idx_e * 37 + 0x5A) ^ (idx_e << 3)) & mask_m
                    if val_e == 0 and idx_e == moff:
                        val_e = 1
                    lines.append(f"    {mem_name}[{idx_e}] = {mw}'h{val_e:x};")
                lines.append("  end")

            waddr_expr = f"m_waddr[{abits - 1}:0]"
            raddr_expr = f"m_raddr[{abits - 1}:0]"
            wdata_expr = f"m_wdata[{mw - 1}:0]" if mw > 1 else "m_wdata[0]"
            we_bit = f"m_we[{mi % 4}]"

            # Byte/partial write enable when width >= 16 and randomly chosen
            use_partial_we = mw >= 16 and rng.randint(0, 1) == 1
            is_async_rd = profile == "mem_async" or (profile == "mem_init" and rng.randint(0, 1) == 1)

            if is_async_rd:
                # Synchronous write + asynchronous combinational read
                lines.append("  always_ff @(posedge clk) begin")
                if use_partial_we:
                    lines.append(f"    if ({we_bit}) {mem_name}[{waddr_expr}][7:0] <= m_wdata[7:0];")
                    lines.append(
                        f"    if (m_we[{(mi + 1) % 4}]) {mem_name}[{waddr_expr}][15:8] <= m_wdata[15:8];"
                    )
                    if mw > 16:
                        lines.append(
                            f"    if ({we_bit}) {mem_name}[{waddr_expr}][{mw - 1}:16] <= m_wdata[{mw - 1}:16];"
                        )
                else:
                    lines.append(f"    if ({we_bit}) {mem_name}[{waddr_expr}] <= {wdata_expr};")
                lines.append("  end")
                rd_sig = f"mem_rd_{mi}"
                lines.append(f"  logic [{mw - 1}:0] {rd_sig};")
                # Guard OOB consistently with 0 so Verilator and RTLJet agree identically on OOB
                if moff == 0 and msize == (1 << abits):
                    lines.append(f"  assign {rd_sig} = {mem_name}[{raddr_expr}];")
                elif moff == 0:
                    oob_guard = f"({raddr_expr} < {abits}'d{msize})"
                    lines.append(f"  assign {rd_sig} = {oob_guard} ? {mem_name}[{raddr_expr}] : {mw}'d0;")
                else:
                    oob_guard = f"(({raddr_expr} >= {abits}'d{moff}) && ({raddr_expr} <= {abits}'d{hi_idx}))"
                    lines.append(f"  assign {rd_sig} = {oob_guard} ? {mem_name}[{raddr_expr}] : {mw}'d0;")
                mem_rd_signals.append((rd_sig, mw))
                pool.append((rd_sig, mw))
            else:
                # Synchronous read (read-first or write-first, with optional RD_EN and RD_SRST)
                rd_sig = f"mem_rd_{mi}"
                use_rd_en = bool(rng.randint(0, 1))
                use_rd_srst = bool(rng.randint(0, 1))
                use_write_first = (not use_partial_we) and bool(rng.randint(0, 1))
                srst_val = rng.randint(0, (1 << mw) - 1)
                lines.append(f"  logic [{mw - 1}:0] {rd_sig};")
                lines.append("  always_ff @(posedge clk) begin")
                if use_partial_we:
                    lines.append(f"    if ({we_bit}) {mem_name}[{waddr_expr}][7:0] <= m_wdata[7:0];")
                    lines.append(
                        f"    if (m_we[{(mi + 1) % 4}]) {mem_name}[{waddr_expr}][15:8] <= m_wdata[15:8];"
                    )
                    if mw > 16:
                        lines.append(
                            f"    if ({we_bit}) {mem_name}[{waddr_expr}][{mw - 1}:16] <= m_wdata[{mw - 1}:16];"
                        )
                else:
                    lines.append(f"    if ({we_bit}) {mem_name}[{waddr_expr}] <= {wdata_expr};")

                raw_rd = f"{mem_name}[{raddr_expr}]"
                if use_write_first:
                    if moff == 0 and msize == (1 << abits):
                        rd_expr = f"(({we_bit} && ({waddr_expr} == {raddr_expr})) ? {wdata_expr} : {raw_rd})"
                    else:
                        if moff == 0:
                            oob_guard = f"({raddr_expr} < {abits}'d{msize})"
                        else:
                            oob_guard = f"(({raddr_expr} >= {abits}'d{moff}) && ({raddr_expr} <= {abits}'d{hi_idx}))"
                        rd_expr = f"(({we_bit} && ({waddr_expr} == {raddr_expr}) && {oob_guard}) ? {wdata_expr} : {raw_rd})"
                else:
                    rd_expr = raw_rd

                if use_rd_srst and use_rd_en:
                    if rng.randint(0, 1) == 0:
                        lines.append(f"    if ({rst_cond}) {rd_sig} <= {mw}'h{srst_val:x};")
                        lines.append(f"    else if (m_re) {rd_sig} <= {rd_expr};")
                    else:
                        lines.append("    if (m_re) begin")
                        lines.append(f"      if ({rst_cond}) {rd_sig} <= {mw}'h{srst_val:x};")
                        lines.append(f"      else {rd_sig} <= {rd_expr};")
                        lines.append("    end")
                elif use_rd_srst:
                    lines.append(f"    if ({rst_cond}) {rd_sig} <= {mw}'h{srst_val:x};")
                    lines.append(f"    else {rd_sig} <= {rd_expr};")
                elif use_rd_en:
                    lines.append(f"    if (m_re) {rd_sig} <= {rd_expr};")
                else:
                    lines.append(f"    {rd_sig} <= {rd_expr};")
                lines.append("  end")
                mem_rd_signals.append((rd_sig, mw))
                pool.append((rd_sig, mw))

    # Layered combinational DAG (14..22 nodes, strictly acyclic)
    n_comb = rng.randint(14, 22)
    ops = [
        "add", "sub", "mul", "and", "or", "xor", "not",
        "shl", "shr", "sshr", "cmp_u", "cmp_s", "eq",
        "mux", "reduce", "concat_slice",
    ]
    for ci in range(n_comb):
        op = rng.choice(ops)
        cw = rng.choice([1, 4, 8, 12, 16, 24, 32, 36])
        if op in ("cmp_u", "cmp_s", "eq", "reduce"):
            cw = 1
        elif op == "mul":
            cw = rng.choice([8, 12, 16])
        nm = f"c_{ci}"
        a_nm, a_w = rng.choice(pool)
        b_nm, b_w = rng.choice(pool)
        c_nm, c_w = rng.choice(pool)

        if op == "add":
            expr = f"({_fit_expr(a_nm, a_w, cw)} + {_fit_expr(b_nm, b_w, cw)})"
        elif op == "sub":
            expr = f"({_fit_expr(a_nm, a_w, cw)} - {_fit_expr(b_nm, b_w, cw)})"
        elif op == "mul":
            mw_op = min(cw, 8)
            expr = f"({_fit_expr(a_nm, a_w, mw_op)} * {_fit_expr(b_nm, b_w, mw_op)})"
            cw = mw_op * 2
        elif op == "and":
            expr = f"({_fit_expr(a_nm, a_w, cw)} & {_fit_expr(b_nm, b_w, cw)})"
        elif op == "or":
            expr = f"({_fit_expr(a_nm, a_w, cw)} | {_fit_expr(b_nm, b_w, cw)})"
        elif op == "xor":
            expr = f"({_fit_expr(a_nm, a_w, cw)} ^ {_fit_expr(b_nm, b_w, cw)})"
        elif op == "not":
            expr = f"(~{_fit_expr(a_nm, a_w, cw)})"
        elif op == "shl":
            sh_w = min(5, max(1, (cw - 1).bit_length()))
            expr = f"({_fit_expr(a_nm, a_w, cw)} << {_fit_expr(b_nm, b_w, sh_w)})"
        elif op == "shr":
            sh_w = min(5, max(1, (cw - 1).bit_length()))
            expr = f"({_fit_expr(a_nm, a_w, cw)} >> {_fit_expr(b_nm, b_w, sh_w)})"
        elif op == "sshr":
            sh_w = min(5, max(1, (cw - 1).bit_length()))
            expr = f"($signed({_fit_expr(a_nm, a_w, cw)}) >>> {_fit_expr(b_nm, b_w, sh_w)})"
        elif op == "cmp_u":
            cmp_w = rng.choice([5, 8, 16, 32])
            cmp_op = rng.choice(["<", "<=", ">", ">="])
            expr = f"({_fit_expr(a_nm, a_w, cmp_w)} {cmp_op} {_fit_expr(b_nm, b_w, cmp_w)})"
        elif op == "cmp_s":
            cmp_w = rng.choice([5, 8, 16, 32])
            cmp_op = rng.choice(["<", "<=", ">", ">="])
            expr = f"($signed({_fit_expr(a_nm, a_w, cmp_w)}) {cmp_op} $signed({_fit_expr(b_nm, b_w, cmp_w)}))"
        elif op == "eq":
            cmp_w = rng.choice([4, 8, 16])
            eq_op = rng.choice(["==", "!="])
            expr = f"({_fit_expr(a_nm, a_w, cmp_w)} {eq_op} {_fit_expr(b_nm, b_w, cmp_w)})"
        elif op == "mux":
            sel = _fit_expr(c_nm, c_w, 1)
            expr = f"({sel} ? {_fit_expr(a_nm, a_w, cw)} : {_fit_expr(b_nm, b_w, cw)})"
        elif op == "reduce":
            rop = rng.choice(["&", "|", "^"])
            expr = f"({rop}{a_nm})"
        else:  # concat_slice
            lo_w = max(1, cw // 2)
            hi_w = cw - lo_w
            if hi_w == 0:
                expr = _fit_expr(a_nm, a_w, cw)
            else:
                expr = f"{{{_fit_expr(a_nm, a_w, hi_w)}, {_fit_expr(b_nm, b_w, lo_w)}}}"

        if cw == 1:
            lines.append(f"  logic {nm};")
        else:
            lines.append(f"  logic [{cw - 1}:0] {nm};")
        lines.append(f"  assign {nm} = {expr};")
        pool.append((nm, cw))

    # Emit DFF next-state blocks
    for idx, (nm, w, rst_kind, has_en, rst_val) in enumerate(dff_specs):
        # Mix from recent combinational nodes + inputs so state evolves nontrivially
        src_nm, src_w = rng.choice(pool[-min(len(pool), 12) :])
        next_expr = _fit_expr(src_nm, src_w, w)
        en_sig = "en_a" if (idx % 2 == 0) else "en_b"
        rst_lit = f"1'b{rst_val & 1}" if w == 1 else f"{w}'h{rst_val:x}"
        if rst_kind == "async":
            edge = f"negedge {rst_port}" if rst_low else f"posedge {rst_port}"
            lines.append(f"  always_ff @(posedge clk or {edge}) begin")
            lines.append(f"    if ({rst_cond}) {nm} <= {rst_lit};")
            if has_en:
                lines.append(f"    else if ({en_sig}) {nm} <= {next_expr};")
            else:
                lines.append(f"    else {nm} <= {next_expr};")
            lines.append("  end")
        elif rst_kind == "sync":
            lines.append("  always_ff @(posedge clk) begin")
            lines.append(f"    if ({rst_cond}) {nm} <= {rst_lit};")
            if has_en:
                lines.append(f"    else if ({en_sig}) {nm} <= {next_expr};")
            else:
                lines.append(f"    else {nm} <= {next_expr};")
            lines.append("  end")
        else:  # init_only
            lines.append("  always_ff @(posedge clk) begin")
            if has_en:
                lines.append(f"    if ({en_sig}) {nm} <= {next_expr};")
            else:
                lines.append(f"    {nm} <= {next_expr};")
            lines.append("  end")

    # Emit output assignments mixing DFFs, comb nodes, and memory reads
    for oi, ow in enumerate(out_widths):
        terms: list[str] = []
        # Always fold at least one DFF and one comb node (and mem read if present)
        d_nm, d_w, _, _, _ = dff_specs[oi % len(dff_specs)]
        terms.append(_fit_expr(d_nm, d_w, ow))
        c_nm, c_w = pool[-(1 + (oi % min(len(pool), 8)))]
        terms.append(_fit_expr(c_nm, c_w, ow))
        if mem_rd_signals:
            m_nm, m_w = mem_rd_signals[oi % len(mem_rd_signals)]
            terms.append(_fit_expr(m_nm, m_w, ow))
        lines.append(f"  assign out_{oi} = {' ^ '.join(terms)};")

    lines.append("endmodule")
    return FuzzCase(
        seed=seed,
        profile=profile,
        top=top,
        sv_source="\n".join(lines) + "\n",
        has_mem=has_mem,
        reset_active_low=rst_low,
        reset_port=rst_port,
    )


VALID_FUZZ_PATHS = frozenset({"bitsliced", "word", "warp-kway", "cpu"})


def run_4path_differential_check(
    case: FuzzCase,
    work_dir: Path,
    *,
    instances: int = 8,
    cycles: int = 64,
    sim_seed: int = 12345,
    paths: Sequence[str] = ("bitsliced", "word", "warp-kway", "cpu"),
) -> dict[str, str]:
    """Run up to 4 differential paths on ``case`` and assert 0-Diff against Verilator.

    Returns a dict mapping each executed path to ``"PASS"`` (or raises AssertionError/ValueError).
    """
    unknown_paths = sorted(set(paths) - VALID_FUZZ_PATHS)
    if unknown_paths:
        raise ValueError(
            f"Unknown differential fuzzer path(s): {unknown_paths!r} (valid: {sorted(VALID_FUZZ_PATHS)})"
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    sv_path = work_dir / f"{case.top}.sv"
    sv_path.write_text(case.sv_source, encoding="utf-8")

    results: dict[str, str] = {}

    # 1. bitsliced GPU vs Verilator (memory-free designs only)
    if "bitsliced" in paths and not case.has_mem:
        cres = compile_design(
            [sv_path],
            top=case.top,
            out_dir=work_dir / "bs",
            mode="bitsliced",
            reset_port=case.reset_port,
            reset_active_low=case.reset_active_low,
        )
        rep = verify_parity(
            cres.manifest,
            instances=instances,
            cycles=cycles,
            seed=sim_seed,
        )
        assert rep.passed, (
            f"[W5-06 bitsliced mismatch] seed={case.seed} profile={case.profile}: "
            f"mismatches={rep.mismatches[:4]}"
        )
        results["bitsliced"] = "PASS"

    # 2. word GPU vs Verilator (all designs)
    if "word" in paths:
        cres = compile_design(
            [sv_path],
            top=case.top,
            out_dir=work_dir / "word",
            mode="word",
            reset_port=case.reset_port,
            reset_active_low=case.reset_active_low,
        )
        rep = verify_parity(
            cres.manifest,
            instances=instances,
            cycles=cycles,
            seed=sim_seed,
        )
        assert rep.passed, (
            f"[W5-06 word mismatch] seed={case.seed} profile={case.profile}: "
            f"mismatches={rep.mismatches[:4]}"
        )
        results["word"] = "PASS"

    # 3. warp-kway GPU vs Verilator (memory-free designs only)
    if "warp-kway" in paths and not case.has_mem:
        cres = compile_design(
            [sv_path],
            top=case.top,
            out_dir=work_dir / "kway",
            mode="warp-kway",
            kway=2,
            block_size=64,
            reset_port=case.reset_port,
            reset_active_low=case.reset_active_low,
        )
        rep = verify_parity(
            cres.manifest,
            instances=instances,
            cycles=cycles,
            seed=sim_seed,
        )
        assert rep.passed, (
            f"[W5-06 warp-kway mismatch] seed={case.seed} profile={case.profile}: "
            f"mismatches={rep.mismatches[:4]}"
        )
        results["warp-kway"] = "PASS"

    # 4. Bench CPU vs GPU 0-Diff parity (word/auto mode)
    if "cpu" in paths:
        tb_gpu = Bench(
            sources=[sv_path],
            top=case.top,
            reset_port=case.reset_port,
            reset_active_low=case.reset_active_low,
            reset_cycles=2,
            mode="word",
        )
        tb_cpu = Bench(
            sources=[sv_path],
            top=case.top,
            reset_port=case.reset_port,
            reset_active_low=case.reset_active_low,
            reset_cycles=2,
            mode="word",
        )
        res_gpu = tb_gpu.run(
            instances=instances,
            cycles=cycles,
            seed=sim_seed,
            out_dir=work_dir / "bench_gpu",
            return_sigs=True,
            backend="gpu",
        )
        res_cpu = tb_cpu.run(
            instances=instances,
            cycles=cycles,
            seed=sim_seed,
            out_dir=work_dir / "bench_cpu",
            return_sigs=True,
            backend="cpu",
        )
        assert res_gpu.output_sigs == res_cpu.output_sigs, (
            f"[W5-06 cpu vs gpu mismatch] seed={case.seed} profile={case.profile}: "
            f"gpu={res_gpu.output_sigs[:4]} cpu={res_cpu.output_sigs[:4]}"
        )
        results["cpu"] = "PASS"

    if not results:
        raise ValueError(
            f"No eligible differential fuzzer backends executed for profile={case.profile!r} "
            f"(has_mem={case.has_mem}) with requested paths={list(paths)!r}"
        )
    return results


def test_fuzzer_generator_determinism() -> None:
    c1 = generate_random_synchronous_rtl(101, profile="comb_dff")
    c2 = generate_random_synchronous_rtl(101, profile="comb_dff")
    assert c1 == c2
    m1 = generate_random_synchronous_rtl(202, profile="mem_sync")
    m2 = generate_random_synchronous_rtl(202, profile="mem_sync")
    assert m1 == m2
    assert "logic [" in m1.sv_source
    assert m1.has_mem is True


@pytest.mark.skipif(not HAS_GPU_VERILATOR_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
@pytest.mark.parametrize("seed", [1001, 1002, 1003])
def test_w5_06_4path_comb_dff_differential(tmp_path: Path, seed: int) -> None:
    case = generate_random_synchronous_rtl(seed, profile="comb_dff")
    res = run_4path_differential_check(
        case,
        tmp_path / f"s{seed}",
        instances=8,
        cycles=64,
        sim_seed=seed * 7 + 1,
        paths=("bitsliced", "word", "warp-kway", "cpu"),
    )
    assert res == {"bitsliced": "PASS", "word": "PASS", "warp-kway": "PASS", "cpu": "PASS"}


@pytest.mark.skipif(not HAS_GPU_VERILATOR_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
@pytest.mark.parametrize("seed", [2001, 2002, 2003])
def test_w5_06_mem_sync_differential(tmp_path: Path, seed: int) -> None:
    case = generate_random_synchronous_rtl(seed, profile="mem_sync")
    res = run_4path_differential_check(
        case,
        tmp_path / f"m{seed}",
        instances=8,
        cycles=64,
        sim_seed=seed * 11 + 3,
        paths=("word", "cpu"),
    )
    assert res == {"word": "PASS", "cpu": "PASS"}


@pytest.mark.skipif(not HAS_GPU_VERILATOR_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
@pytest.mark.parametrize("seed", [3001, 3002, 3003])
def test_w5_06_mem_async_differential(tmp_path: Path, seed: int) -> None:
    case = generate_random_synchronous_rtl(seed, profile="mem_async")
    res = run_4path_differential_check(
        case,
        tmp_path / f"a{seed}",
        instances=8,
        cycles=64,
        sim_seed=seed * 17 + 5,
        paths=("word", "cpu"),
    )
    assert res == {"word": "PASS", "cpu": "PASS"}


@pytest.mark.skipif(not HAS_GPU_VERILATOR_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
@pytest.mark.parametrize("seed", [4001, 4002])
def test_w5_06_mem_init_differential(tmp_path: Path, seed: int) -> None:
    case = generate_random_synchronous_rtl(seed, profile="mem_init")
    res = run_4path_differential_check(
        case,
        tmp_path / f"i{seed}",
        instances=8,
        cycles=64,
        sim_seed=seed * 19 + 11,
        paths=("word", "cpu"),
    )
    assert res == {"word": "PASS", "cpu": "PASS"}
