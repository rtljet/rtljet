"""Pure-Host pre-compilation simulatability & resource inspector (`rtljet inspect`)."""

from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from rtljet.compiler.capabilities import (
    CUDA_STATIC_SMEM_LIMIT_BYTES,
    SUPPORTED_WORD_COMB_TYPES,
    capability_matrix_dict,
    plan_mem_v2_storage,
)
from rtljet.frontend.filelist import resolve_design_inputs, validate_top_identifier
from rtljet.frontend.netlist import (
    LATCH_TYPES,
    WORD_DFF_TYPES,
    Netlist,
    apply_clock_aliases,
    apply_clocks,
    apply_reset_aliases,
    load_yosys_json,
    parse_param_int,
)
from rtljet.frontend.yosys import synthesize_design, validate_frontend_name

_SUPPORTED_WORD_COMB = SUPPORTED_WORD_COMB_TYPES

_SUPPORTED_BS_COMB = frozenset({
    "$lut", "$mux", "$_MUX_", "$_NOT_", "$_AND_", "$_OR_", "$_XOR_",
    "$_NAND_", "$_NOR_", "$_XNOR_", "$_ANDNOT_", "$_ORNOT_",
})


@dataclass(frozen=True)
class InspectReport:
    """Pre-compilation RTL simulatability, topology, and GPU resource estimate."""

    module: str
    simulatable: bool
    issues: tuple[str, ...]
    warnings: tuple[str, ...]
    clock_port: str | None
    reset_port: str | None
    reset_active_low: bool
    input_ports: int
    input_bits: int
    output_ports: int
    output_bits: int
    signed_ports: tuple[str, ...]
    comb_cells: int
    dff_cells: int
    ff_bits: int
    mem_cells: int
    unreset_dff_cells: int
    unreset_dff_bits: int
    formal_cells: dict[str, int]
    unsupported_cells: tuple[str, ...]
    estimated_pack_words: int
    estimated_shmem_bytes: int
    estimated_regs_per_thread: int
    recommended_mode: str
    estimated_gmem_mem_bytes_per_inst: int = 0
    kway_prediction: dict[str, int] = field(default_factory=dict)
    capabilities: dict[str, dict[str, bool]] = field(default_factory=dict)
    clock_aliases: dict[str, str] = field(default_factory=dict)
    reset_aliases: dict[str, str] = field(default_factory=dict)
    clocks: dict[str, list[int]] = field(default_factory=dict)
    frontend_used: str = "yosys"
    slang_version: str | None = None
    filelists: tuple[str, ...] = ()
    hints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "simulatable": self.simulatable,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "hints": list(self.hints),
            "frontend_used": self.frontend_used,
            "slang_version": self.slang_version,
            "filelists": list(self.filelists),
            "clock_port": self.clock_port,
            "clocks": {k: list(v) for k, v in self.clocks.items()},
            "clock_aliases": dict(self.clock_aliases),
            "reset_port": self.reset_port,
            "reset_aliases": dict(self.reset_aliases),
            "reset_active_low": self.reset_active_low,
            "input_ports": self.input_ports,
            "input_bits": self.input_bits,
            "output_ports": self.output_ports,
            "output_bits": self.output_bits,
            "signed_ports": list(self.signed_ports),
            "comb_cells": self.comb_cells,
            "dff_cells": self.dff_cells,
            "ff_bits": self.ff_bits,
            "mem_cells": self.mem_cells,
            "unreset_dff_cells": self.unreset_dff_cells,
            "unreset_dff_bits": self.unreset_dff_bits,
            "formal_cells": dict(self.formal_cells),
            "unsupported_cells": list(self.unsupported_cells),
            "estimated_pack_words": self.estimated_pack_words,
            "estimated_shmem_bytes": self.estimated_shmem_bytes,
            "estimated_gmem_mem_bytes_per_inst": self.estimated_gmem_mem_bytes_per_inst,
            "estimated_regs_per_thread": self.estimated_regs_per_thread,
            "recommended_mode": self.recommended_mode,
            "kway_prediction": dict(self.kway_prediction),
            "capabilities": {mode: dict(feats) for mode, feats in self.capabilities.items()},
        }

    def format_text(self) -> str:
        rst_pol = "active-low" if self.reset_active_low else "active-high"
        status = "SIMULATABLE" if self.simulatable else "BLOCKED"
        fe_desc = self.frontend_used
        if self.slang_version:
            fe_desc += f" ({self.slang_version})"
        lines = [
            f"[rtljet inspect] module='{self.module}' status={status} recommended_mode={self.recommended_mode}",
            f"  frontend:   {fe_desc}"
            + (f" filelists={len(self.filelists)}" if self.filelists else ""),
            f"  topology:   clock={self.clock_port} reset={self.reset_port} ({rst_pol})"
            + (f" clocks={self.clocks}" if self.clocks else "")
            + (f" clock_aliases={self.clock_aliases}" if self.clock_aliases else "")
            + (f" reset_aliases={self.reset_aliases}" if self.reset_aliases else ""),
            f"  ports:      in={self.input_ports} ({self.input_bits}b) out={self.output_ports} ({self.output_bits}b)"
            + (f" signed={list(self.signed_ports)}" if self.signed_ports else ""),
            f"  cells:      comb={self.comb_cells} dffs={self.dff_cells} (ff_bits={self.ff_bits}) mems={self.mem_cells}",
            f"  unreset_ff: {self.unreset_dff_cells} cells ({self.unreset_dff_bits} bits)",
            f"  resources:  pack_words~={self.estimated_pack_words} shmem~={self.estimated_shmem_bytes} B "
            + (
                f"gmem/inst~={self.estimated_gmem_mem_bytes_per_inst} B "
                if self.estimated_gmem_mem_bytes_per_inst > 0
                else ""
            )
            + f"regs/thread~={self.estimated_regs_per_thread}",
        ]
        if self.kway_prediction:
            kp = self.kway_prediction
            lines.append(
                f"  warp_kway:  K={kp['k']} cut_words={kp['cut_words']} "
                f"max_priv_words={kp['max_priv_words']} shmem={kp['shmem_bytes']} B"
            )
        if self.capabilities:
            rec_caps = self.capabilities.get(self.recommended_mode, {})
            if rec_caps:
                cap_str = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in rec_caps.items())
                lines.append(f"  caps({self.recommended_mode}): {cap_str}")
        if self.formal_cells:
            fc_str = ", ".join(f"{k}={v}" for k, v in sorted(self.formal_cells.items()))
            lines.append(f"  formal:     {fc_str}")
        if self.unsupported_cells:
            lines.append(f"  unsupported:{' '}{', '.join(self.unsupported_cells)}")
        for w in self.warnings:
            lines.append(f"  [WARN] {w}")
        for err in self.issues:
            lines.append(f"  [ISSUE] {err}")
        for h in self.hints:
            lines.append(f"  [HINT] {h}")
        return "\n".join(lines)


def _describe_net_bit(netlist: Netlist, bit: int | str) -> str:
    if not isinstance(bit, int):
        return f"const({bit})"
    info = netlist.net_names.get(bit)
    if info is not None:
        sname, bpos, sw = info
        return f"{sname}[{bpos}]" if sw > 1 else sname
    return f"net#{bit}"


def _collect_inspect_hints(
    netlist: Netlist,
    *,
    clk_name: str | None,
    rst_name: str | None,
    unsupported: set[str],
) -> tuple[str, ...]:
    """Generate strict, actionable diagnostic hints without misleading alias suggestions."""
    hints: list[str] = []

    scalar_in_bit_to_port: dict[int, str] = {}
    for p in netlist.input_ports:
        if p.width == 1 and p.bits and isinstance(p.bits[0], int):
            scalar_in_bit_to_port[p.bits[0]] = p.name

    # 1. Clock topology hints: strictly distinguish scalar primary-input posedge clocks vs
    #    internal/gated/non-scalar clocks and negedge clocks (including unsupported DFF variants in comb_cells)
    clk_bits: set[int | str] = set()
    has_negedge_clk = False
    _ff_like_cells = [
        *netlist.dff_cells,
        *(
            c
            for c in netlist.comb_cells
            if c.cell_type.startswith(("$_DFF", "$_DFFE", "$_SDFF", "$_SDFFE", "$_ALDFF", "$_ALDFFE"))
            or c.cell_type in ("$dff", "$dffe", "$sdff", "$sdffe", "$adff", "$adffe", "$aldff", "$aldffe", "$dffsr", "$dffsre")
        ),
    ]
    for d in _ff_like_cells:
        t = d.cell_type
        bits = d.connections.get("CLK") or d.connections.get("C") or []
        if bits:
            clk_bits.add(bits[0])
        if t.startswith("$_"):
            parts = t.split("_")
            if len(parts) >= 3 and parts[2].startswith("N"):
                has_negedge_clk = True
        elif t in WORD_DFF_TYPES or t in ("$aldff", "$aldffe", "$dffsr", "$dffsre"):
            if parse_param_int(d.parameters.get("CLK_POLARITY", 1)) == 0:
                has_negedge_clk = True

    def _port_bit_is_one(param_val: Any, port_idx: int, num_ports: int) -> bool:
        if isinstance(param_val, int):
            return bool((param_val >> port_idx) & 1)
        s = str(param_val).strip()
        if not s:
            return True
        if len(s) == 1:
            return s == "1"
        # Yosys bit-string parameters are MSB-first (port 0 is rightmost char)
        if port_idx < len(s):
            return s[len(s) - 1 - port_idx] == "1"
        return True

    for m in netlist.mem_cells:
        wr_ports = parse_param_int(m.parameters.get("WR_PORTS", 0))
        if wr_ports > 0:
            wr_en_p = m.parameters.get("WR_CLK_ENABLE", "1")
            wr_pol_p = m.parameters.get("WR_CLK_POLARITY", "1")
            for idx, b in enumerate(m.connections.get("WR_CLK", [])[:wr_ports]):
                if _port_bit_is_one(wr_en_p, idx, wr_ports):
                    clk_bits.add(b)
                    if not _port_bit_is_one(wr_pol_p, idx, wr_ports):
                        has_negedge_clk = True
        rd_ports = parse_param_int(m.parameters.get("RD_PORTS", 0))
        if rd_ports > 0:
            rd_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
            rd_pol_p = m.parameters.get("RD_CLK_POLARITY", "1")
            for idx, b in enumerate(m.connections.get("RD_CLK", [])[:rd_ports]):
                if _port_bit_is_one(rd_en_p, idx, rd_ports):
                    clk_bits.add(b)
                    if not _port_bit_is_one(rd_pol_p, idx, rd_ports):
                        has_negedge_clk = True

    primary_clk_ports = sorted({scalar_in_bit_to_port[b] for b in clk_bits if isinstance(b, int) and b in scalar_in_bit_to_port})
    non_primary_clk_bits = [b for b in clk_bits if not (isinstance(b, int) and b in scalar_in_bit_to_port)]

    if non_primary_clk_bits:
        # Independent internal/generated/gated clock diagnostic — NEVER suggest --clock-alias!
        descs = sorted({_describe_net_bit(netlist, b) for b in non_primary_clk_bits})
        hints.append(
            f"Internal/generated or non-scalar clock net(s) detected ({', '.join(descs[:5])}): "
            "clock gating, divided clocks, or non-primary-input clock drivers cannot use --clock-alias; "
            "bypass/convert internal clock gating to a synchronous clock-enable or isolate a single-clock "
            "submodule with --top <submodule>."
        )
    if has_negedge_clk:
        hints.append(
            "Negative-edge clocked logic detected: RTLJet requires single posedge-clocked synchronous RTL "
            "(--clock-alias cannot resolve falling-edge clocks); convert negedge flops/memories to posedge "
            "or isolate a posedge-only submodule with --top <submodule>."
        )
    elif not non_primary_clk_bits and len(primary_clk_ports) > 1 and not netlist.clocks:
        primary = clk_name if clk_name in primary_clk_ports else primary_clk_ports[0]
        aliases_cli = " ".join(f"--clock-alias {p}={primary}" for p in primary_clk_ports if p != primary)
        div_cli = " ".join(f"--clock-div {p}={i + 1}" for i, p in enumerate(primary_clk_ports))
        hints.append(
            f"Multiple scalar primary-input clocks detected ({', '.join(primary_clk_ports)}): "
            f"if they share the same synchronous root clock, pass '--clock {primary} {aliases_cli}'; "
            f"if they are distinct clock domains (divided clocks or async FIFOs), pass '{div_cli}' "
            "(or clocks={...} in Python), or isolate a single-clock submodule with --top <submodule>."
        )

    # 2. Reset topology hints: strictly require scalar primary inputs with known matching polarity before suggesting --reset-alias.
    #    Only internally-driven ASYNCHRONOUS resets (ARST / async R / $mem_v2 RD_ARST) are illegal in RTLJet;
    #    internally-driven synchronous resets (SRST / $_SDFF* R / RD_SRST) are legal synchronous logic (e.g. `if (flush) q <= 0;`).
    primary_rst_pols: dict[str, set[bool]] = {}
    non_primary_rst_bits: list[int | str] = []

    def _record_reset_bit(bit: int | str, is_low: bool | None, *, is_async: bool) -> None:
        if isinstance(bit, int) and bit in scalar_in_bit_to_port:
            pname = scalar_in_bit_to_port[bit]
            s = primary_rst_pols.setdefault(pname, set())
            if is_low is not None:
                s.add(is_low)
        elif is_async:
            non_primary_rst_bits.append(bit)

    for d in netlist.dff_cells:
        t = d.cell_type
        for r_port, pol_key in (("SRST", "SRST_POLARITY"), ("ARST", "ARST_POLARITY"), ("R", None)):
            rbits = d.connections.get(r_port, [])
            if not rbits:
                continue
            rbit = rbits[0]
            pol_low: bool | None = None
            if pol_key is not None and pol_key in d.parameters:
                pol_low = parse_param_int(d.parameters[pol_key]) == 0
            elif t.startswith("$_") and ("_PN" in t or "_NN" in t):
                pol_low = True
            elif t.startswith("$_") and ("_PP" in t or "_NP" in t):
                pol_low = False
            is_async_pin = (r_port == "ARST") or (
                r_port == "R" and t.startswith("$_DFF") and not t.startswith("$_SDFF")
            )
            _record_reset_bit(rbit, pol_low, is_async=is_async_pin)

    # Unwrap Yosys memory_dff's single-stage inverter ($logic_not/$not/$_NOT_) inserted when an
    # active-low scalar primary-input reset drives $mem_v2's fixed active-high RD_SRST pin.
    inv_primary_bit: dict[int, int] = {}
    for c in netlist.comb_cells:
        if c.cell_type in ("$not", "$logic_not", "$_NOT_"):
            a_bits = c.connections.get("A", [])
            y_bits = c.connections.get("Y", [])
            if (
                len(a_bits) == 1
                and len(y_bits) == 1
                and isinstance(a_bits[0], int)
                and isinstance(y_bits[0], int)
                and a_bits[0] in scalar_in_bit_to_port
            ):
                inv_primary_bit[y_bits[0]] = a_bits[0]

    for m in netlist.mem_cells:
        if parse_param_int(m.parameters.get("RD_PORTS", 0)) > 0:
            for b in m.connections.get("RD_ARST", []):
                if isinstance(b, int) or b == "1":
                    _record_reset_bit(b, False, is_async=True)
            for b in m.connections.get("RD_SRST", []):
                if isinstance(b, int):
                    if b not in scalar_in_bit_to_port and b in inv_primary_bit:
                        _record_reset_bit(inv_primary_bit[b], True, is_async=False)
                    else:
                        _record_reset_bit(b, False, is_async=False)

    conflicting_single_rst = sorted(p for p, pset in primary_rst_pols.items() if len(pset) > 1)
    if non_primary_rst_bits:
        descs = sorted({_describe_net_bit(netlist, b) for b in non_primary_rst_bits})
        hints.append(
            f"Internal/generated or non-scalar reset net(s) detected ({', '.join(descs[:5])}): "
            "internally driven resets cannot be merged via --reset-alias; "
            "expose a top-level primary-input reset, convert async resets to synchronous, or target a submodule with --top <submodule>."
        )
    if conflicting_single_rst:
        hints.append(
            f"Primary-input reset(s) with conflicting polarities on the same net ({', '.join(conflicting_single_rst)}): "
            "ensure all flip-flops driven by each reset port use a consistent active-high or active-low polarity."
        )
    elif not non_primary_rst_bits and len(primary_rst_pols) > 1:
        rst_ports = sorted(primary_rst_pols.keys())
        all_known = all(len(pset) == 1 for pset in primary_rst_pols.values())
        all_pols: set[bool] = set()
        for pset in primary_rst_pols.values():
            all_pols.update(pset)
        if all_known and len(all_pols) == 1:
            primary = rst_name if rst_name in primary_rst_pols else rst_ports[0]
            aliases_cli = " ".join(f"--reset-alias {p}={primary}" for p in rst_ports if p != primary)
            pol_label = "active-low" if next(iter(all_pols)) else "active-high"
            hints.append(
                f"Multiple {pol_label} scalar primary-input resets detected ({', '.join(rst_ports)}): "
                f"if they should assert together, pass '--reset {primary} {aliases_cli}'."
            )
        elif len(all_pols) > 1:
            hints.append(
                f"Multiple primary-input resets with mixed/conflicting polarities detected ({', '.join(rst_ports)}): "
                "--reset-alias requires matching reset polarity; add a thin polarity-normalizing wrapper or isolate a submodule with --top <submodule>."
            )
        else:
            hints.append(
                f"Multiple primary-input resets detected ({', '.join(rst_ports)}) with undetermined polarity: "
                "specify explicit reset polarity or isolate a single-reset submodule with --top <submodule>."
            )

    # 3. Blackbox / undefined submodule cells (non-$-prefixed Yosys cell types)
    blackboxes = sorted({c.cell_type for c in netlist.comb_cells if not c.cell_type.startswith("$")})
    if blackboxes:
        hints.append(
            f"Blackbox/undefined submodule cell(s) detected ({', '.join(blackboxes[:6])}): "
            "verify that all RTL implementation files are listed in your -f/-F filelist, "
            "replace vendor macros with synthesizable behavioral models, or target a self-contained submodule via --top <submodule>."
        )

    # 4. Out-of-scope construct remediation hints
    has_latch = any(
        t in LATCH_TYPES or t.startswith(("$_DLATCH_", "$_SR_"))
        for t in unsupported
    )
    if has_latch:
        hints.append(
            "Inferred latch(es) detected: assign explicit default values in all combinational if/case branches "
            "(or replace with clocked always_ff registers) because RTLJet supports latch-free synchronous RTL only."
        )

    inout_ports = sorted(p.name for p in netlist.ports.values() if p.direction == "inout")
    if inout_ports:
        hints.append(
            f"Bidirectional inout port(s) detected ({', '.join(inout_ports[:5])}): "
            "RTLJet is 2-state (0/1) only; split tri-state pads into separate in/out/oe ports or inspect the inner core via --top <core>."
        )

    any_cells = sorted({
        c.cell_type
        for c in (*netlist.comb_cells, *netlist.formal_cells, *netlist.ignored_formal_cells)
        if c.cell_type in ("$anyconst", "$anyseq")
    })
    if any_cells:
        hints.append(
            f"Formal nondeterministic cell(s) detected ({', '.join(any_cells)}): "
            "replace $anyconst/$anyseq with explicit primary input ports driven by Bench stimulus or input constraints."
        )

    mem_issues: list[str] = []
    for m in netlist.mem_cells:
        if parse_param_int(m.parameters.get("WIDTH", 0)) > 32:
            mem_issues.append(f"{m.name}:WIDTH={parse_param_int(m.parameters.get('WIDTH', 0))}>32")
        wr_ports = parse_param_int(m.parameters.get("WR_PORTS", 0))
        rd_ports = parse_param_int(m.parameters.get("RD_PORTS", 0))
        if wr_ports > 1:
            mem_issues.append(f"{m.name}:WR_PORTS={wr_ports}>1")
        if parse_param_int(m.parameters.get("ABITS", 0)) > 32:
            mem_issues.append(f"{m.name}:ABITS={parse_param_int(m.parameters.get('ABITS', 0))}>32")
        if wr_ports > 0:
            wr_en_p = m.parameters.get("WR_CLK_ENABLE", "1")
            wr_pol_p = m.parameters.get("WR_CLK_POLARITY", "1")
            if any(not _port_bit_is_one(wr_en_p, idx, wr_ports) for idx in range(wr_ports)):
                mem_issues.append(f"{m.name}:async-write")
            if any(
                _port_bit_is_one(wr_en_p, idx, wr_ports) and not _port_bit_is_one(wr_pol_p, idx, wr_ports)
                for idx in range(wr_ports)
            ):
                mem_issues.append(f"{m.name}:negedge-write-clock")
        if rd_ports > 0:
            rd_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
            rd_pol_p = m.parameters.get("RD_CLK_POLARITY", "1")
            if any(
                _port_bit_is_one(rd_en_p, idx, rd_ports) and not _port_bit_is_one(rd_pol_p, idx, rd_ports)
                for idx in range(rd_ports)
            ):
                mem_issues.append(f"{m.name}:negedge-read-clock")
            if any(isinstance(b, int) or b == "1" for b in m.connections.get("RD_ARST", [])):
                mem_issues.append(f"{m.name}:async-read-reset")
    if mem_issues:
        hints.append(
            f"$mem_v2 boundary exceeded ({', '.join(mem_issues[:4])}): "
            "writable $mem_v2 currently requires word mode, WIDTH<=32, WR_PORTS<=1, ABITS<=32, "
            "posedge synchronous writes (sync or async reads), and no async read-port reset (RD_ARST); "
            "split wide/multi-port RAMs into 32-bit single-write posedge banks or isolate datapath submodules with --top <submodule>."
        )

    return tuple(hints)


def inspect_netlist(
    netlist: Netlist,
    *,
    clock_port: str | None = None,
    clocks: Mapping[str, int | tuple[int, int]] | None = None,
    reset_port: str | None = None,
    reset_active_low: bool | None = None,
    clock_aliases: Mapping[str, str] | None = None,
    reset_aliases: Mapping[str, str] | None = None,
    block_size: int = 128,
    frontend_used: str = "yosys",
    slang_version: str | None = None,
    filelists: Sequence[str | Path] = (),
) -> InspectReport:
    """Analyze a loaded Netlist purely on Host without compiling PTX or requiring a GPU."""
    if clocks and not netlist.clocks:
        apply_clocks(netlist, clocks, clock_port=clock_port)
    if clock_aliases and not netlist.clock_aliases:
        apply_clock_aliases(netlist, clock_aliases, clock_port=clock_port)
    if reset_aliases and not netlist.reset_aliases:
        apply_reset_aliases(netlist, reset_aliases, reset_port=reset_port)
    stats = netlist.stats()
    effective_recommended_mode = "word" if netlist.clocks else stats.recommended_mode
    issues: list[str] = []
    warnings: list[str] = []

    try:
        clk_name, rst_name, rst_low = netlist.detect_clock_and_reset(
            clock_override=clock_port,
            reset_override=reset_port,
            reset_active_low_override=reset_active_low,
        )
    except ValueError as exc:
        issues.append(str(exc))
        clk_name, rst_name, rst_low = clock_port, reset_port, bool(reset_active_low)

    # Check combinational loop & synchronous semantics
    try:
        netlist.topo_sort_comb()
    except ValueError as exc:
        issues.append(str(exc))

    try:
        netlist.validate_synchronous_semantics(
            clock_override=clock_port,
            reset_override=reset_port,
            allow_rtl_formal=True,
        )
    except ValueError as exc:
        issues.append(str(exc))

    # Unsupported cells scan
    allowed_comb = _SUPPORTED_BS_COMB if stats.is_bitsliced_netlist else _SUPPORTED_WORD_COMB
    max_lut_w = 3 if stats.is_bitsliced_netlist else 5
    unsupported: set[str] = set()
    oversized_luts: list[str] = []
    for c in netlist.comb_cells:
        if c.cell_type in LATCH_TYPES or c.cell_type.startswith(("$_DLATCH_", "$_SR_")):
            unsupported.add(c.cell_type)
        elif c.cell_type not in allowed_comb:
            unsupported.add(c.cell_type)
        elif c.cell_type == "$lut":
            lut_w = len(c.connections.get("A", []))
            if lut_w > max_lut_w:
                oversized_luts.append(f"{c.name}(w={lut_w})")
    if unsupported:
        issues.append(f"Unsupported combinational/latch cell types: {', '.join(sorted(unsupported))}")
    if oversized_luts:
        issues.append(
            f"Unsupported $lut input width > {max_lut_w} for "
            f"{'bitsliced' if stats.is_bitsliced_netlist else 'word'} backend: {', '.join(oversized_luts[:5])}"
        )

    formal_counts = dict(
        sorted(Counter(c.cell_type for c in (*netlist.formal_cells, *netlist.ignored_formal_cells)).items())
    )
    if netlist.formal_cells:
        warnings.append(
            f"RTL formal/check cells detected ({', '.join(f'{k}:{v}' for k, v in formal_counts.items())}): "
            "run via rtljet.Bench to evaluate $assert/$assume/$cover/$print/$initstate on GPU"
        )

    # Warn on vacuous 0-cell netlists (e.g. default parameters elaborating to an empty shell)
    if stats.comb_cells == 0 and stats.dff_cells == 0 and stats.mem_cells == 0:
        warnings.append(
            f"Vacuous netlist: module '{netlist.module_name}' elaborated to 0 cells "
            "(0 comb, 0 DFF, 0 mem); check top-level parameters or unused/unconnected outputs"
        )

    # Unreset DFF accounting
    unreset_cells = 0
    unreset_bits = 0
    for d in netlist.dff_cells:
        if netlist.is_unreset_dff(d):
            unreset_cells += 1
            unreset_bits += len(d.connections.get("Q", []))
    if unreset_cells > 0:
        warnings.append(
            f"{unreset_cells} DFF cell(s) ({unreset_bits} bits) have neither reset nor explicit init "
            "(consider random_init=True to expose reset bugs)"
        )

    # Estimate packed words, SMEM, and register budget
    narrow_bits = sum(len(d.connections.get("Q", [])) for d in netlist.dff_cells if len(d.connections.get("Q", [])) < 32)
    wide_words = sum((len(d.connections.get("Q", [])) + 31) // 32 for d in netlist.dff_cells if len(d.connections.get("Q", [])) >= 32)
    est_pack_words = (narrow_bits + 31) // 32 if narrow_bits > 0 else 0
    total_state_words = est_pack_words + wide_words

    raw_mem_specs = [
        (parse_param_int(m.parameters.get("SIZE", 0)), parse_param_int(m.parameters.get("WIDTH", 32)))
        for m in netlist.mem_cells
    ]
    mem_plans, mem_shmem, est_gmem_per_inst = plan_mem_v2_storage(
        raw_mem_specs,
        block_size=block_size,
        base_shmem_bytes=0,
        smem_budget_bytes=CUDA_STATIC_SMEM_LIMIT_BYTES,
    )
    offload_slots = max(0, total_state_words - 40) if total_state_words > 48 else 0
    max_offload_bytes = max(0, 32768 - mem_shmem)
    slot_bytes = block_size * 4
    max_offload_slots = max_offload_bytes // slot_bytes if slot_bytes > 0 else 0
    actual_offload_slots = min(offload_slots, est_pack_words, max_offload_slots)
    est_shmem = mem_shmem + actual_offload_slots * slot_bytes
    if est_gmem_per_inst > 0:
        n_gmem = sum(1 for p in mem_plans if p.storage == "gmem")
        vram_64k_mib = (est_gmem_per_inst * 65536) / (1024 * 1024)
        warnings.append(
            f"Global memory spill active: {n_gmem} $mem_v2 cell(s) exceed 48 KiB SMEM at block_size={block_size} "
            f"and will use coalesced global memory ({est_gmem_per_inst} B/inst; ~{vram_64k_mib:.1f} MiB VRAM at 65536 instances)"
        )
    if est_shmem > CUDA_STATIC_SMEM_LIMIT_BYTES:
        warnings.append(f"Estimated shared memory ({est_shmem} B) exceeds 48 KB CUDA limit at block_size={block_size}")

    if stats.recommended_mode == "bitsliced":
        est_regs = min(255, 48 + stats.ff_bits + min(8, max(1, (stats.input_bits + 31) // 32)) * 32)
    else:
        est_regs = min(255, 24 + (total_state_words - actual_offload_slots) + min(64, stats.comb_cells // 8))

    # Optional K-way cut prediction when recommended_mode == "warp-kway" or ff_bits > 600
    kway_pred: dict[str, int] = {}
    if not stats.is_bitsliced_netlist and stats.mem_cells == 0 and stats.ff_bits > 600 and len(netlist.dff_cells) >= 2:
        k_est = 2 if stats.ff_bits <= 5000 else 4
        est_cut_words = max(1, total_state_words // (k_est * 4))
        est_priv_words = max(1, (total_state_words + k_est - 1) // k_est)
        inst_per_blk = max(32, block_size // k_est)
        k_shmem = (2 * k_est + 2 * est_cut_words) * inst_per_blk * 4
        kway_pred = {
            "k": k_est,
            "cut_words": est_cut_words,
            "max_priv_words": est_priv_words,
            "shmem_bytes": k_shmem,
        }

    signed_ports = tuple(sorted(p.name for p in netlist.ports.values() if p.signed))
    hints = _collect_inspect_hints(
        netlist, clk_name=clk_name, rst_name=rst_name, unsupported=unsupported
    )
    return InspectReport(
        module=netlist.module_name,
        simulatable=(len(issues) == 0),
        issues=tuple(issues),
        warnings=tuple(warnings),
        clock_port=clk_name,
        reset_port=rst_name,
        reset_active_low=rst_low,
        input_ports=stats.input_ports,
        input_bits=stats.input_bits,
        output_ports=stats.output_ports,
        output_bits=stats.output_bits,
        signed_ports=signed_ports,
        comb_cells=stats.comb_cells,
        dff_cells=stats.dff_cells,
        ff_bits=stats.ff_bits,
        mem_cells=stats.mem_cells,
        unreset_dff_cells=unreset_cells,
        unreset_dff_bits=unreset_bits,
        formal_cells=formal_counts,
        unsupported_cells=tuple(sorted(unsupported)),
        estimated_pack_words=est_pack_words,
        estimated_shmem_bytes=est_shmem,
        estimated_gmem_mem_bytes_per_inst=est_gmem_per_inst,
        estimated_regs_per_thread=est_regs,
        recommended_mode=effective_recommended_mode,
        kway_prediction=kway_pred,
        capabilities=capability_matrix_dict(),
        clock_aliases=dict(netlist.clock_aliases),
        reset_aliases=dict(netlist.reset_aliases),
        clocks={k: [d, ph] for k, (d, ph) in sorted(netlist.clocks.items())},
        frontend_used=frontend_used,
        slang_version=slang_version,
        filelists=tuple(str(f) for f in filelists),
        hints=hints,
    )


def inspect_design(
    sources: str | Path | Sequence[str | Path] = (),
    *,
    top: str | None = None,
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    params: Mapping[str, int | str] | None = None,
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    frontend: str = "auto",
    synthesis_define: bool = True,
    ignore_assertions: bool = False,
    clock_port: str | None = None,
    clocks: Mapping[str, int | tuple[int, int]] | None = None,
    reset_port: str | None = None,
    reset_active_low: bool | None = None,
    clock_aliases: Mapping[str, str] | None = None,
    reset_aliases: Mapping[str, str] | None = None,
    block_size: int = 128,
) -> InspectReport:
    """Pure-Host pre-compilation inspection for Verilog/SV sources, filelists, or a Yosys JSON netlist."""
    validate_frontend_name(frontend)
    fl_spec = resolve_design_inputs(
        sources,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        include_dirs=include_dirs,
        defines=defines,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        allow_empty=False,
    )
    src_paths = list(fl_spec.sources)

    fe_used = "prebuilt_json"
    slang_ver: str | None = None
    if len(src_paths) == 1 and src_paths[0].suffix.lower() == ".json":
        nl = load_yosys_json(
            src_paths[0], top=top, clocks=clocks, clock_aliases=clock_aliases, reset_aliases=reset_aliases
        )
    else:
        if not top:
            raise ValueError("--top <module> is required when inspecting Verilog/SystemVerilog sources")
        validate_top_identifier(top)
        with tempfile.TemporaryDirectory(prefix="rtljet_inspect_") as td:
            res = synthesize_design(
                src_paths,
                top,
                Path(td),
                mode="word",
                include_dirs=fl_spec.include_dirs,
                defines=fl_spec.defines,
                lib_dirs=fl_spec.lib_dirs,
                lib_exts=fl_spec.lib_exts,
                params=params,
                frontend=frontend,
                synthesis_define=synthesis_define,
                ignore_assertions=ignore_assertions,
                delete_print=False,
            )
            fe_used = res.recipe.frontend_used
            slang_ver = res.recipe.slang_version
            nl = load_yosys_json(
                res.netlist_path, top=top, clocks=clocks, clock_aliases=clock_aliases, reset_aliases=reset_aliases
            )

    return inspect_netlist(
        nl,
        clock_port=clock_port,
        clocks=clocks,
        reset_port=reset_port,
        reset_active_low=reset_active_low,
        block_size=block_size,
        frontend_used=fe_used,
        slang_version=slang_ver,
        filelists=fl_spec.filelist_paths,
    )
