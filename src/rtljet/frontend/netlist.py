"""Canonical Yosys JSON netlist representation and analyzer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

WORD_DFF_TYPES = frozenset({
    "$dff",
    "$dffe",
    "$sdff",
    "$sdffe",
    "$sdffce",
    "$adff",
    "$adffe",
})

BITSLICED_DFF_TYPES = frozenset({
    "$_DFF_P_",
    "$_DFF_N_",
    "$_DFFE_PP_",
    "$_DFFE_PN_",
    "$_DFFE_NP_",
    "$_DFFE_NN_",
    "$_DFF_PN0_",
    "$_DFF_PN1_",
    "$_DFF_PP0_",
    "$_DFF_PP1_",
    "$_DFFE_PN0P_",
    "$_DFFE_PN1P_",
    "$_DFFE_PP0P_",
    "$_DFFE_PP1P_",
    "$_DFFE_PN0N_",
    "$_DFFE_PN1N_",
    "$_DFFE_PP0N_",
    "$_DFFE_PP1N_",
    "$_SDFF_PN0_",
    "$_SDFF_PN1_",
    "$_SDFF_PP0_",
    "$_SDFF_PP1_",
    "$_SDFFE_PN0P_",
    "$_SDFFE_PN1P_",
    "$_SDFFE_PP0P_",
    "$_SDFFE_PP1P_",
    "$_SDFFE_PN0N_",
    "$_SDFFE_PN1N_",
    "$_SDFFE_PP0N_",
    "$_SDFFE_PP1N_",
})

ALL_DFF_TYPES = WORD_DFF_TYPES | BITSLICED_DFF_TYPES
MEM_TYPES = frozenset({"$mem_v2", "$mem"})
LATCH_TYPES = frozenset({"$dlatch", "$adlatch", "$dlatchsr", "$sr"})
IGNORED_CELL_TYPES = frozenset({
    "$scopeinfo",
})
RTL_FORMAL_CELL_TYPES = frozenset({
    "$assert",
    "$assume",
    "$cover",
    "$print",
    "$check",
    "$initstate",
})
UNSUPPORTED_FORMAL_CELL_TYPES = frozenset({
    "$live",
    "$fair",
})

# 3-Tier auto-routing thresholds (validated across 500 to 101,471 lines):
#   FF <= 600 & no mem       -> bitsliced (32-way + lop3.b32)
#   600 < FF <= 2000         -> word (packed DFF + shared-memory offload)
#   FF > 2000 & no mem       -> warp-kway (inter-warp K-way min-cut partition)
BITSLICED_FF_THRESHOLD = 600
WARP_KWAY_FF_THRESHOLD = 2000


def parse_param_int(val: Any) -> int:
    """Parse a Yosys JSON parameter (int or binary string like '00101') to Python int."""
    if isinstance(val, int):
        return val
    if not isinstance(val, str) or not val:
        return 0
    clean = "".join(ch if ch in "01" else "0" for ch in val)
    return int(clean, 2) if clean else 0


def mem_port_bit(param_val: Any, port_idx: int, default: int = 1) -> int:
    """Return the 0/1 bit for port ``port_idx`` (LSB = port 0) of a Yosys $mem_v2 bit-vector parameter."""
    if param_val is None:
        return default
    if isinstance(param_val, int):
        return (param_val >> port_idx) & 1
    s = str(param_val).strip()
    if not s:
        return default
    if len(s) == 1:
        return 1 if s == "1" else 0
    # Yosys bit-string parameters are MSB-first (port 0 is rightmost char)
    if port_idx < len(s):
        return 1 if s[len(s) - 1 - port_idx] == "1" else 0
    return default


def parse_mem_init_bytes(init_param: Any, size: int, width: int, elem_bytes: int) -> bytes | None:
    """Parse a Yosys ``$mem_v2`` ``INIT`` parameter into compact little-endian element bytes.

    Returns ``None`` if the memory is all-zero (or x/z only); otherwise returns ``bytes``
    of length ``size * elem_bytes`` where element ``i`` holds word ``i`` masked to ``width`` bits.
    """
    if size <= 0 or width <= 0 or elem_bytes not in (1, 2, 4):
        return None
    if isinstance(init_param, int):
        if init_param == 0:
            return None
        mask = (1 << width) - 1
        out = bytearray(size * elem_bytes)
        for i in range(size):
            wval = (init_param >> (i * width)) & mask
            if wval:
                out[i * elem_bytes : (i + 1) * elem_bytes] = wval.to_bytes(elem_bytes, "little")
        return bytes(out)
    s = str(init_param or "").strip()
    if "1" not in s:
        return None
    n = len(s)
    out = bytearray(size * elem_bytes)
    trans = str.maketrans({"x": "0", "X": "0", "z": "0", "Z": "0", "?": "0"})
    for i in range(size):
        hi = n - i * width
        if hi <= 0:
            break
        lo = max(0, hi - width)
        chunk = s[lo:hi]
        if "1" in chunk:
            wval = int(chunk.translate(trans), 2)
            out[i * elem_bytes : (i + 1) * elem_bytes] = wval.to_bytes(elem_bytes, "little")
    return bytes(out)


@dataclass(frozen=True)
class AsyncMemReadNode:
    """Virtual combinational node representing an asynchronous $mem_v2 read port (RD_CLK_ENABLE[p] == 0)."""

    mem_idx: int
    port_idx: int
    cell: CellInfo

    @property
    def name(self) -> str:
        return f"__async_mem_rd_{self.mem_idx}_{self.port_idx}"


@dataclass(frozen=True)
class PortInfo:
    name: str
    direction: str  # "input" | "output" | "inout"
    bits: list[int | str]
    signed: bool = False

    @property
    def width(self) -> int:
        return len(self.bits)


@dataclass(frozen=True)
class CellInfo:
    name: str
    cell_type: str
    parameters: dict[str, Any]
    connections: dict[str, list[int | str]]
    src: str = ""


@dataclass(frozen=True)
class NetlistStats:
    module_name: str
    input_ports: int
    input_bits: int
    output_ports: int
    output_bits: int
    comb_cells: int
    dff_cells: int
    ff_bits: int
    mem_cells: int
    lut_cells: int
    is_bitsliced_netlist: bool
    recommended_mode: str  # "bitsliced" | "word"


@dataclass
class Netlist:
    module_name: str
    ports: dict[str, PortInfo]
    comb_cells: list[CellInfo]
    dff_cells: list[CellInfo]
    mem_cells: list[CellInfo]
    net_init: dict[int, int] = None  # type: ignore[assignment]
    ignored_formal_cells: tuple[CellInfo, ...] = ()
    formal_cells: tuple[CellInfo, ...] = ()
    net_names: dict[int, tuple[str, int, int]] = None  # net_bit -> (rtl_sig_name, bit_pos, sig_width)
    clock_aliases: dict[str, str] = field(default_factory=dict)
    reset_aliases: dict[str, str] = field(default_factory=dict)
    clocks: dict[str, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.net_init is None:
            self.net_init = {}
        if self.net_names is None:
            self.net_names = {}
        if self.clock_aliases is None:
            self.clock_aliases = {}
        if self.reset_aliases is None:
            self.reset_aliases = {}
        if self.clocks is None:
            self.clocks = {}

    def all_clock_port_names(self, clk_name: str | None) -> frozenset[str]:
        """Return the set of primary clock port (if any), declared multi-clock ports, and aliased clock input ports."""
        names = set(self.clock_aliases.keys()) | set(self.clocks.keys())
        if clk_name is not None:
            names.add(clk_name)
        return frozenset(names)

    def all_reset_port_names(self, rst_name: str | None = None) -> frozenset[str]:
        """Return the set of primary reset port (if any) plus all aliased reset input port names."""
        names = set(self.reset_aliases.keys())
        if rst_name is not None:
            names.add(rst_name)
        elif self.reset_aliases:
            names.update(self.reset_aliases.values())
        return frozenset(names)

    def is_unreset_dff(self, dff: CellInfo) -> bool:
        """Return True if DFF has no reset pin and at least one Q bit without an explicit init attribute."""
        if "SRST" in dff.connections or "ARST" in dff.connections or "R" in dff.connections:
            return False
        if dff.cell_type not in ALL_DFF_TYPES:
            return False
        q_bits = dff.connections.get("Q", [])
        return any(isinstance(b, int) and b not in self.net_init for b in q_bits)

    def unreset_dff_plan(self) -> tuple[list[dict[str, Any]], dict[int, tuple[int, int]]]:
        """Return canonical (unreset_signals_manifest, {net_bit: (u_sig_idx, bit_pos)}) for random initialization."""
        sig_groups: dict[str, dict[str, Any]] = {}
        for d_idx, dff in enumerate(self.dff_cells):
            if not self.is_unreset_dff(dff):
                continue
            q_bits = dff.connections.get("Q", [])
            for qi, qb in enumerate(q_bits):
                if not isinstance(qb, int) or qb in self.net_init:
                    continue
                info = self.net_names.get(qb)
                if info is not None:
                    sname, bpos, sw = info
                else:
                    sname, bpos, sw = (f"__dff_{d_idx}", qi, len(q_bits))
                grp = sig_groups.setdefault(sname, {"name": sname, "width": sw, "bits": {}})
                grp["width"] = max(grp["width"], bpos + 1)
                grp["bits"][bpos] = qb

        manifest_list: list[dict[str, Any]] = []
        bit_map: dict[int, tuple[int, int]] = {}
        for u_idx, sname in enumerate(sorted(sig_groups.keys())):
            grp = sig_groups[sname]
            bit_mask = 0
            for bpos in grp["bits"].keys():
                bit_mask |= 1 << bpos
            manifest_list.append({
                "name": sname,
                "width": int(grp["width"]),
                "u_sig_idx": u_idx,
                "public": not sname.startswith("__dff_"),
                "bit_mask": bit_mask,
            })
            for bpos, qb in grp["bits"].items():
                bit_map[qb] = (u_idx, bpos)
        return manifest_list, bit_map

    def dff_init_value(self, dff: CellInfo) -> int:
        """Return the explicit initial integer value of a DFF's Q bits (0 if unspecified)."""
        val = 0
        for i, b in enumerate(dff.connections.get("Q", [])):
            if isinstance(b, int) and self.net_init.get(b, 0):
                val |= 1 << i
        return val

    @property
    def input_ports(self) -> list[PortInfo]:
        return [p for p in self.ports.values() if p.direction == "input"]

    @property
    def output_ports(self) -> list[PortInfo]:
        return [p for p in self.ports.values() if p.direction == "output"]

    def stats(self) -> NetlistStats:
        in_ports = self.input_ports
        out_ports = self.output_ports
        ff_bits = sum(len(c.connections.get("Q", [])) for c in self.dff_cells)
        lut_cells = sum(1 for c in self.comb_cells if c.cell_type == "$lut")
        has_bs_dffs = any(c.cell_type in BITSLICED_DFF_TYPES for c in self.dff_cells)
        has_word_dffs = any(c.cell_type in WORD_DFF_TYPES for c in self.dff_cells)
        is_bs = (has_bs_dffs or lut_cells > 0) and not has_word_dffs and len(self.mem_cells) == 0
        if ff_bits <= BITSLICED_FF_THRESHOLD and len(self.mem_cells) == 0:
            rec = "bitsliced"
        elif ff_bits > WARP_KWAY_FF_THRESHOLD and len(self.mem_cells) == 0 and not is_bs:
            rec = "warp-kway"
        else:
            rec = "word"
        return NetlistStats(
            module_name=self.module_name,
            input_ports=len(in_ports),
            input_bits=sum(p.width for p in in_ports),
            output_ports=len(out_ports),
            output_bits=sum(p.width for p in out_ports),
            comb_cells=len(self.comb_cells),
            dff_cells=len(self.dff_cells),
            ff_bits=ff_bits,
            mem_cells=len(self.mem_cells),
            lut_cells=lut_cells,
            is_bitsliced_netlist=is_bs,
            recommended_mode=rec,
        )

    def topo_sort_comb_with_async_mem(self) -> list[CellInfo | AsyncMemReadNode]:
        """Return combinational cells and virtual async-read $mem_v2 nodes in topological order.

        Asynchronous $mem_v2 read ports (``RD_CLK_ENABLE[p] == 0``) are modeled as pure
        combinational nodes with inputs ``RD_ADDR[p]`` and outputs ``RD_DATA[p]`` reading
        the pre-posedge memory state. This eliminates false cell-level cycles through
        ``RD_DATA -> comb -> WR_DATA/WR_ADDR/WR_EN`` while still rejecting genuine
        combinational cycles such as ``RD_DATA -> comb -> RD_ADDR``.
        """
        bit_to_node: dict[int, str] = {}
        node_by_name: dict[str, CellInfo | AsyncMemReadNode] = {}
        node_in_bits: dict[str, list[int | str]] = {}
        ordered_roots: list[str] = []

        for c in self.comb_cells:
            node_by_name[c.name] = c
            ordered_roots.append(c.name)
            in_b: list[int | str] = []
            for pname, bits in c.connections.items():
                if pname == "Y":
                    for b in bits:
                        if isinstance(b, int):
                            bit_to_node[b] = c.name
                else:
                    in_b.extend(bits)
            node_in_bits[c.name] = in_b

        for m_idx, m in enumerate(self.mem_cells):
            rd_ports = parse_param_int(m.parameters.get("RD_PORTS", 0))
            if rd_ports <= 0:
                continue
            width = parse_param_int(m.parameters.get("WIDTH", 0))
            abits = parse_param_int(m.parameters.get("ABITS", 0))
            rd_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
            rd_data_all = m.connections.get("RD_DATA", [])
            rd_addr_all = m.connections.get("RD_ADDR", [])
            for p in range(rd_ports):
                if mem_port_bit(rd_en_p, p, 1) == 0:
                    anode = AsyncMemReadNode(mem_idx=m_idx, port_idx=p, cell=m)
                    node_by_name[anode.name] = anode
                    ordered_roots.append(anode.name)
                    out_bits = rd_data_all[p * width : (p + 1) * width]
                    for b in out_bits:
                        if isinstance(b, int):
                            bit_to_node[b] = anode.name
                    node_in_bits[anode.name] = list(rd_addr_all[p * abits : (p + 1) * abits])

        visited: set[str] = set()
        visiting: set[str] = set()
        order: list[CellInfo | AsyncMemReadNode] = []

        # Iterative DFS to avoid Python recursion limits on deep combinational chains.
        for root_name in ordered_roots:
            if root_name in visited:
                continue
            stack: list[tuple[str, bool]] = [(root_name, False)]
            while stack:
                cname, expanded = stack.pop()
                if expanded:
                    if cname not in visited:
                        visited.add(cname)
                        visiting.discard(cname)
                        order.append(node_by_name[cname])
                    continue
                if cname in visited:
                    continue
                if cname in visiting:
                    node_obj = node_by_name[cname]
                    desc = (
                        f"async memory read '{node_obj.cell.name}' port {node_obj.port_idx}"
                        if isinstance(node_obj, AsyncMemReadNode)
                        else f"cell '{cname}'"
                    )
                    raise ValueError(
                        f"Combinational loop detected involving {desc} in '{self.module_name}'"
                    )
                visiting.add(cname)
                stack.append((cname, True))
                for b in node_in_bits[cname]:
                    if isinstance(b, int):
                        prod = bit_to_node.get(b)
                        if prod == cname:
                            node_obj = node_by_name[cname]
                            if isinstance(node_obj, AsyncMemReadNode):
                                raise ValueError(
                                    f"Combinational self-loop detected on async memory read "
                                    f"'{node_obj.cell.name}' port {node_obj.port_idx} in '{self.module_name}'"
                                )
                            raise ValueError(
                                f"Combinational self-loop detected on cell '{cname}' in '{self.module_name}' "
                                "(if this is a bit-level carry chain inside a word cell, run Yosys 'splitcells'/'splitnets')"
                            )
                        if prod and prod not in visited:
                            stack.append((prod, False))
        return order

    def topo_sort_comb(self) -> list[CellInfo]:
        """Return combinational cells in topological dependency order."""
        return [n for n in self.topo_sort_comb_with_async_mem() if isinstance(n, CellInfo)]

    def detect_clock_and_reset(
        self,
        clock_override: str | None = None,
        reset_override: str | None = None,
        reset_active_low_override: bool | None = None,
    ) -> tuple[str | None, str | None, bool]:
        """Detect primary clock port, reset port, and whether reset is active-low."""
        in_by_name = {p.name: p for p in self.input_ports}
        in_bit_to_port: dict[int, str] = {}
        for p in self.input_ports:
            if p.width == 1 and isinstance(p.bits[0], int):
                in_bit_to_port[p.bits[0]] = p.name

        # Clock detection: override -> declared multi-clocks (deterministic sorted first) -> DFF C/CLK or memory WR_CLK/RD_CLK -> common names
        clk_name = clock_override
        if clk_name is None and self.clocks:
            clk_name = next(iter(sorted(self.clocks.keys())))
        if clk_name is None:
            for c in self.dff_cells:
                for ck_port in ("CLK", "C"):
                    bits = c.connections.get(ck_port, [])
                    if bits and isinstance(bits[0], int) and bits[0] in in_bit_to_port:
                        clk_name = in_bit_to_port[bits[0]]
                        break
                if clk_name:
                    break
        if clk_name is None:
            for m in self.mem_cells:
                wr_ports = parse_param_int(m.parameters.get("WR_PORTS", 0))
                wr_en_p = m.parameters.get("WR_CLK_ENABLE", "1")
                for idx, b in enumerate(m.connections.get("WR_CLK", [])[:wr_ports]):
                    if mem_port_bit(wr_en_p, idx, 1) and isinstance(b, int) and b in in_bit_to_port:
                        clk_name = in_bit_to_port[b]
                        break
                if clk_name:
                    break
                rd_ports = parse_param_int(m.parameters.get("RD_PORTS", 0))
                rd_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
                for idx, b in enumerate(m.connections.get("RD_CLK", [])[:rd_ports]):
                    if mem_port_bit(rd_en_p, idx, 1) and isinstance(b, int) and b in in_bit_to_port:
                        clk_name = in_bit_to_port[b]
                        break
                if clk_name:
                    break
        if clk_name is None and self.clocks:
            clk_name = next(iter(self.clocks.keys()))
        if clk_name is None and self.clock_aliases:
            clk_name = next(iter(self.clock_aliases.values()))
        if clk_name is None:
            for cand in ("clk", "clock", "i_clk", "aclk"):
                if cand in in_by_name and cand not in self.reset_aliases:
                    clk_name = cand
                    break

        # Reset detection: override -> DFF R/SRST/ARST connection -> common names
        rst_name = reset_override
        rst_active_low = reset_active_low_override
        if rst_name is None:
            for c in self.dff_cells:
                for r_port, pol_key in (("SRST", "SRST_POLARITY"), ("ARST", "ARST_POLARITY"), ("R", None)):
                    bits = c.connections.get(r_port, [])
                    if bits and isinstance(bits[0], int) and bits[0] in in_bit_to_port:
                        rst_name = in_bit_to_port[bits[0]]
                        if rst_active_low is None:
                            if pol_key is not None and pol_key in c.parameters:
                                rst_active_low = parse_param_int(c.parameters[pol_key]) == 0
                            elif c.cell_type.startswith("$_") and ("_PN" in c.cell_type or "_NN" in c.cell_type):
                                rst_active_low = True
                            elif c.cell_type.startswith("$_") and ("_PP" in c.cell_type or "_NP" in c.cell_type):
                                rst_active_low = False
                        break
                if rst_name:
                    break
        elif rst_name in in_by_name and in_by_name[rst_name].width == 1:
            # Infer or validate reset polarity against connected DFFs before name heuristic
            rst_bit = in_by_name[rst_name].bits[0]
            if isinstance(rst_bit, int):
                inferred_pol: bool | None = None
                for c in self.dff_cells:
                    for r_port, pol_key in (("SRST", "SRST_POLARITY"), ("ARST", "ARST_POLARITY"), ("R", None)):
                        bits = c.connections.get(r_port, [])
                        if bits and bits[0] == rst_bit:
                            if pol_key is not None and pol_key in c.parameters:
                                inferred_pol = parse_param_int(c.parameters[pol_key]) == 0
                            elif c.cell_type.startswith("$_") and ("_PN" in c.cell_type or "_NN" in c.cell_type):
                                inferred_pol = True
                            elif c.cell_type.startswith("$_") and ("_PP" in c.cell_type or "_NP" in c.cell_type):
                                inferred_pol = False
                            break
                    if inferred_pol is not None:
                        break
                if inferred_pol is not None:
                    if rst_active_low is None:
                        rst_active_low = inferred_pol
                    elif rst_active_low != inferred_pol:
                        raise ValueError(
                            f"Explicit reset_active_low={rst_active_low} for '{rst_name}' conflicts with "
                            f"actual DFF reset polarity (active_low={inferred_pol}) in '{self.module_name}'"
                        )
        if rst_name is None and self.reset_aliases:
            rst_name = next(iter(self.reset_aliases.values()))
        if rst_name is None:
            for cand in ("reset_n", "resetn", "rst_n", "rstn", "rst", "reset", "aresetn"):
                if (
                    cand in in_by_name
                    and cand not in self.clocks
                    and cand not in self.clock_aliases
                    and cand not in self.reset_aliases
                ):
                    rst_name = cand
                    break

        if rst_active_low is None:
            if rst_name and (
                rst_name.endswith(("_n", "_ni"))
                or rst_name.lower() in ("rstn", "resetn", "aresetn", "srstn", "nrst", "nreset")
            ):
                rst_active_low = True
            else:
                rst_active_low = False

        return clk_name, rst_name, rst_active_low

    def classified_formal_cells(
        self,
    ) -> tuple[
        list[tuple[str, CellInfo]],
        list[tuple[str, CellInfo]],
        list[tuple[str, CellInfo]],
        list[tuple[str, CellInfo]],
        list[CellInfo],
    ]:
        """Classify RTL formal cells into (asserts, assumes, covers, prints, initstates)."""
        asserts: list[tuple[str, CellInfo]] = []
        assumes: list[tuple[str, CellInfo]] = []
        covers: list[tuple[str, CellInfo]] = []
        prints: list[tuple[str, CellInfo]] = []
        initstates: list[CellInfo] = []

        def _clean_name(prefix: str, idx: int, raw: str) -> str:
            base = raw.rsplit("/", 1)[-1].lstrip("$")
            return base if base else f"{prefix}_{idx}"

        for c in sorted(self.formal_cells, key=lambda x: x.name):
            t = c.cell_type
            if t == "$initstate":
                initstates.append(c)
            elif t == "$assert":
                asserts.append((_clean_name("rtl_assert", len(asserts), c.name), c))
            elif t == "$assume":
                assumes.append((_clean_name("rtl_assume", len(assumes), c.name), c))
            elif t == "$cover":
                covers.append((_clean_name("rtl_cover", len(covers), c.name), c))
            elif t == "$print":
                prints.append((_clean_name("rtl_print", len(prints), c.name), c))
            elif t == "$check":
                flav = str(c.parameters.get("FLAVOR", "assert")).strip().lower()
                if flav == "assert":
                    asserts.append((_clean_name("rtl_assert", len(asserts), c.name), c))
                elif flav == "assume":
                    assumes.append((_clean_name("rtl_assume", len(assumes), c.name), c))
                elif flav == "cover":
                    covers.append((_clean_name("rtl_cover", len(covers), c.name), c))
                elif flav == "print":
                    prints.append((_clean_name("rtl_print", len(prints), c.name), c))
        return asserts, assumes, covers, prints, initstates

    def validate_synchronous_semantics(
        self,
        *,
        clock_override: str | None = None,
        reset_override: str | None = None,
        allow_rtl_formal: bool = False,
    ) -> None:
        """Enforce single-posedge-clock, latch-free, zero-init synchronous semantics (P0-1)."""
        # 0. Validate clocks, clock_aliases and reset_aliases consistency with explicit overrides
        declared_clocks = dict(self.clocks)
        declared_clock_bits: dict[int, str] = {}
        if declared_clocks:
            for cname, (cdiv, cphase) in sorted(declared_clocks.items()):
                if isinstance(cdiv, bool) or not isinstance(cdiv, int) or not (1 <= cdiv <= 0xFFFFFFFF):
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: clock '{cname}' in '{self.module_name}' has invalid divider {cdiv!r} (expected 1 <= div <= 4294967295)"
                    )
                if isinstance(cphase, bool) or not isinstance(cphase, int) or not (0 <= cphase < cdiv):
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: clock '{cname}' in '{self.module_name}' has invalid phase {cphase!r} for divider {cdiv} (expected 0 <= phase < div)"
                    )
                if cname not in self.ports:
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: declared clock port '{cname}' not found in '{self.module_name}'"
                    )
                cp = self.ports[cname]
                if cp.direction != "input" or cp.width != 1 or not isinstance(cp.bits[0], int):
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: declared clock port '{cname}' in '{self.module_name}' must be a 1-bit scalar primary input"
                    )
                declared_clock_bits[cp.bits[0]] = cname
            if clock_override is not None and clock_override not in declared_clocks:
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: explicit clock_port '{clock_override}' must be one of declared clocks {sorted(declared_clocks)} in '{self.module_name}'"
                )
            if reset_override is not None and reset_override in declared_clocks:
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: explicit reset_port '{reset_override}' cannot overlap with declared clocks in '{self.module_name}'"
                )

        alias_primary_root: str | None = None
        if self.clock_aliases:
            alias_targets = set(self.clock_aliases.values())
            if declared_clocks:
                bad_targets = sorted(alias_targets - set(declared_clocks.keys()))
                if bad_targets:
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: clock_aliases target(s) {bad_targets} are not in declared clocks {sorted(declared_clocks)} in '{self.module_name}'"
                    )
                overlap_keys = sorted(set(self.clock_aliases.keys()) & set(declared_clocks.keys()))
                if overlap_keys:
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: clock_aliases port(s) {overlap_keys} cannot also be declared in clocks in '{self.module_name}'"
                    )
            else:
                if len(alias_targets) != 1:
                    raise ValueError(
                        f"clock_aliases in '{self.module_name}' must map to a single primary root clock, "
                        f"got {sorted(alias_targets)}"
                    )
                alias_primary_root = next(iter(alias_targets))
                if clock_override is not None and clock_override != alias_primary_root:
                    raise ValueError(
                        f"Explicit clock_port '{clock_override}' does not match clock_aliases primary target "
                        f"'{alias_primary_root}' in '{self.module_name}'"
                    )
            if reset_override is not None and reset_override in self.clock_aliases:
                raise ValueError(
                    f"Explicit reset_port '{reset_override}' cannot be an aliased clock port in '{self.module_name}'"
                )

        rst_alias_primary_root: str | None = None
        if self.reset_aliases:
            rst_alias_targets = set(self.reset_aliases.values())
            if len(rst_alias_targets) != 1:
                raise ValueError(
                    f"reset_aliases in '{self.module_name}' must map to a single primary root reset, "
                    f"got {sorted(rst_alias_targets)}"
                )
            rst_alias_primary_root = next(iter(rst_alias_targets))
            if reset_override is not None and reset_override != rst_alias_primary_root:
                raise ValueError(
                    f"Explicit reset_port '{reset_override}' does not match reset_aliases primary target "
                    f"'{rst_alias_primary_root}' in '{self.module_name}'"
                )
            all_rst_alias_ports = set(self.reset_aliases.keys()) | {rst_alias_primary_root}
            if clock_override is not None and clock_override in all_rst_alias_ports:
                raise ValueError(
                    f"Explicit clock_port '{clock_override}' cannot overlap with reset_aliases in '{self.module_name}'"
                )
            if declared_clocks:
                overlap_mc = sorted(set(declared_clocks.keys()) & all_rst_alias_ports)
                if overlap_mc:
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: reset_aliases port(s) {overlap_mc} overlap with declared clocks in '{self.module_name}'"
                    )
            if self.clock_aliases:
                all_clk_alias_ports = set(self.clock_aliases.keys()) | set(self.clock_aliases.values())
                overlap = sorted(all_clk_alias_ports & all_rst_alias_ports)
                if overlap:
                    raise ValueError(
                        f"reset_aliases port(s) {overlap} overlap with clock_aliases in '{self.module_name}'"
                    )

        # 1. Reject inout ports and latches explicitly
        for p in self.ports.values():
            if p.direction == "inout":
                raise ValueError(
                    f"Unsupported inout/tri-state port '{p.name}' in '{self.module_name}': "
                    "RTLJet supports 2-state input/output ports only"
                )
        for c in self.comb_cells:
            if (
                c.cell_type in LATCH_TYPES
                or c.cell_type.startswith("$_DLATCH_")
                or c.cell_type.startswith("$_SR_")
            ):
                raise ValueError(
                    f"Unsupported latch cell '{c.cell_type}' ({c.name}): "
                    "RTLJet supports latch-free synchronous RTL only"
                )

        # 1b. Check single-driver ownership across all primary inputs, comb Y, DFF Q, and mem RD_DATA
        net_driver: dict[int, str] = {}

        def _claim_driver(bits: list[int | str], owner: str) -> None:
            for b in bits:
                if isinstance(b, int):
                    prev = net_driver.get(b)
                    if prev is not None and prev != owner:
                        raise ValueError(
                            f"Multi-driver net bit {b} in '{self.module_name}': "
                            f"driven by both '{prev}' and '{owner}'"
                        )
                    net_driver[b] = owner

        for p in self.input_ports:
            _claim_driver(p.bits, f"input:{p.name}")
        for c in self.comb_cells:
            _claim_driver(c.connections.get("Y", []), f"comb:{c.name}")
        for d in self.dff_cells:
            _claim_driver(d.connections.get("Q", []), f"dff:{d.name}")
        for m in self.mem_cells:
            _claim_driver(m.connections.get("RD_DATA", []), f"mem:{m.name}")
        for fc in self.formal_cells:
            if fc.cell_type == "$initstate":
                _claim_driver(fc.connections.get("Y", []), f"initstate:{fc.name}")

        # 2. Check single posedge clock across all DFFs and synchronous memories
        clock_nets: set[int | str] = set()
        reset_pols_by_net: dict[int, set[bool]] = {}
        primary_input_bits: set[int] = {
            b for p in self.input_ports for b in p.bits if isinstance(b, int)
        }

        for d in self.dff_cells:
            t = d.cell_type
            ck_bits = d.connections.get("CLK") or d.connections.get("C") or []
            if ck_bits:
                clock_nets.add(ck_bits[0])
            # Check clock edge polarity
            if t in WORD_DFF_TYPES:
                if parse_param_int(d.parameters.get("CLK_POLARITY", 1)) == 0:
                    raise ValueError(
                        f"Negative-edge clocked DFF '{t}' ({d.name}): "
                        "RTLJet requires a single posedge clock"
                    )
            elif t.startswith("$_"):
                # $_DFF_N_, $_DFFE_NP_, $_DFFE_NN_, $_DFF_NN0_, $_SDFF_NN0_, etc.
                # split("_") -> ['$', 'DFF', 'N', ''] so parts[2] starts with 'P' (posedge) or 'N' (negedge)
                parts = t.split("_")
                if len(parts) >= 3 and parts[2].startswith("N"):
                    raise ValueError(
                        f"Negative-edge clocked DFF '{t}' ({d.name}): "
                        "RTLJet requires a single posedge clock"
                    )

            # Enforce primary-input-only asynchronous reset (internal ARST cannot be evaluated pre-comb)
            is_async_rst = t in ("$adff", "$adffe") or (
                t.startswith("$_DFF") and not t.startswith("$_SDFF") and "R" in d.connections
            )
            if is_async_rst:
                ar_bits = d.connections.get("ARST") or d.connections.get("R") or []
                for rb in ar_bits:
                    if isinstance(rb, int) and rb not in primary_input_bits:
                        raise ValueError(
                            f"Internally-driven asynchronous reset on '{t}' ({d.name}): "
                            "RTLJet only supports primary-input-driven asynchronous resets"
                        )

            # Track reset polarity per reset net to catch conflicting polarities on same net
            for r_port, pol_key in (("SRST", "SRST_POLARITY"), ("ARST", "ARST_POLARITY"), ("R", None)):
                rbits = d.connections.get(r_port, [])
                if rbits and isinstance(rbits[0], int):
                    rnet = rbits[0]
                    if pol_key is not None and pol_key in d.parameters:
                        is_low = parse_param_int(d.parameters[pol_key]) == 0
                        reset_pols_by_net.setdefault(rnet, set()).add(is_low)
                    elif t.startswith("$_") and ("_PN" in t or "_NN" in t):
                        reset_pols_by_net.setdefault(rnet, set()).add(True)
                    elif t.startswith("$_") and ("_PP" in t or "_NP" in t):
                        reset_pols_by_net.setdefault(rnet, set()).add(False)

        # 3. Validate $mem_v2 constraints (single posedge sync write, sync or async read, zero or non-zero INIT)
        for m in self.mem_cells:
            abits = parse_param_int(m.parameters.get("ABITS", 0))
            if abits > 32:
                raise ValueError(
                    f"Memory '{m.name}' has ABITS={abits} > 32: "
                    "RTLJet supports up to 32-bit memory addresses"
                )
            width = parse_param_int(m.parameters.get("WIDTH", 0))
            if width > 32:
                raise ValueError(
                    f"Memory '{m.name}' has WIDTH={width} > 32: "
                    "RTLJet currently supports up to 32-bit wide memories"
                )
            wr_ports = parse_param_int(m.parameters.get("WR_PORTS", 0))
            if wr_ports > 1:
                raise ValueError(
                    f"Memory '{m.name}' has WR_PORTS={wr_ports} > 1: "
                    "RTLJet currently supports at most 1 write port per memory"
                )
            size = parse_param_int(m.parameters.get("SIZE", 0))
            if size <= 0:
                raise ValueError(f"Memory '{m.name}' has invalid SIZE={size} <= 0")
            rd_ports = parse_param_int(m.parameters.get("RD_PORTS", 0))
            if wr_ports > 0:
                wr_en_p = m.parameters.get("WR_CLK_ENABLE", "1")
                wr_pol_p = m.parameters.get("WR_CLK_POLARITY", "1")
                for wp in range(wr_ports):
                    if not mem_port_bit(wr_en_p, wp, 1):
                        raise ValueError(
                            f"Memory '{m.name}' has asynchronous write port {wp} (WR_CLK_ENABLE={wr_en_p})"
                        )
                    if not mem_port_bit(wr_pol_p, wp, 1):
                        raise ValueError(
                            f"Memory '{m.name}' has negedge write clock on port {wp} (WR_CLK_POLARITY={wr_pol_p})"
                        )
                for b in m.connections.get("WR_CLK", [])[:wr_ports]:
                    clock_nets.add(b)
            if rd_ports > 0:
                rd_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
                rd_pol_p = m.parameters.get("RD_CLK_POLARITY", "1")
                rd_clk_bits = m.connections.get("RD_CLK", [])
                rd_arst_bits = m.connections.get("RD_ARST", [])
                rd_srst_bits = m.connections.get("RD_SRST", [])
                for rp in range(rd_ports):
                    is_sync_rd = bool(mem_port_bit(rd_en_p, rp, 1))
                    if rp < len(rd_arst_bits) and (isinstance(rd_arst_bits[rp], int) or rd_arst_bits[rp] == "1"):
                        raise ValueError(
                            f"Memory '{m.name}' has asynchronous read-port reset (RD_ARST) on port {rp}: "
                            "only synchronous RD_SRST is supported on $mem_v2"
                        )
                    if is_sync_rd:
                        if not mem_port_bit(rd_pol_p, rp, 1):
                            raise ValueError(
                                f"Memory '{m.name}' has negedge read clock on port {rp} (RD_CLK_POLARITY={rd_pol_p})"
                            )
                        if rp < len(rd_clk_bits):
                            clock_nets.add(rd_clk_bits[rp])
                        if rp < len(rd_srst_bits) and isinstance(rd_srst_bits[rp], int):
                            # $mem_v2 RD_SRST is always active-high
                            reset_pols_by_net.setdefault(rd_srst_bits[rp], set()).add(False)
                    else:
                        if rp < len(rd_srst_bits) and (isinstance(rd_srst_bits[rp], int) or rd_srst_bits[rp] == "1"):
                            raise ValueError(
                                f"Memory '{m.name}' asynchronous read port {rp} has active RD_SRST, "
                                "which is unsupported on combinational read ports"
                            )

        scalar_input_bits: dict[int, str] = {
            p.bits[0]: p.name
            for p in self.input_ports
            if p.width == 1 and isinstance(p.bits[0], int)
        }
        if declared_clocks:
            for cnet in clock_nets:
                if not isinstance(cnet, int) or cnet not in declared_clock_bits:
                    cname_desc = scalar_input_bits.get(cnet, repr(cnet)) if isinstance(cnet, int) else repr(cnet)
                    raise ValueError(
                        f"RTLJ_CLOCK_UNDECLARED: sequential element in '{self.module_name}' is clocked by "
                        f"'{cname_desc}', which is not in declared clocks {sorted(declared_clocks)}"
                    )
            # Reject non-clock (combinational/data/output) consumption of declared multi-clock net bits
            for cell in self.comb_cells:
                for pin_name, bits in cell.connections.items():
                    for b in bits:
                        if isinstance(b, int) and b in declared_clock_bits:
                            raise ValueError(
                                f"RTLJ_CLOCK_INVALID: declared clock port '{declared_clock_bits[b]}' (net {b}) "
                                f"is consumed by combinational cell '{cell.name}' ({cell.cell_type}) pin '{pin_name}' "
                                f"in '{self.module_name}': multi-clock ports may only drive clock pins"
                            )
            for dff in self.dff_cells:
                for pin_name, bits in dff.connections.items():
                    if pin_name in ("CLK", "C"):
                        continue
                    for b in bits:
                        if isinstance(b, int) and b in declared_clock_bits:
                            raise ValueError(
                                f"RTLJ_CLOCK_INVALID: declared clock port '{declared_clock_bits[b]}' (net {b}) "
                                f"is consumed by non-clock pin '{pin_name}' on DFF '{dff.name}' ({dff.cell_type}) "
                                f"in '{self.module_name}'"
                            )
            for mem in self.mem_cells:
                for pin_name, bits in mem.connections.items():
                    if pin_name in ("WR_CLK", "RD_CLK"):
                        continue
                    for b in bits:
                        if isinstance(b, int) and b in declared_clock_bits:
                            raise ValueError(
                                f"RTLJ_CLOCK_INVALID: declared clock port '{declared_clock_bits[b]}' (net {b}) "
                                f"is consumed by non-clock pin '{pin_name}' on memory '{mem.name}' ({mem.cell_type}) "
                                f"in '{self.module_name}'"
                            )
            for oport in self.output_ports:
                for b in oport.bits:
                    if isinstance(b, int) and b in declared_clock_bits:
                        raise ValueError(
                            f"RTLJ_CLOCK_INVALID: declared clock port '{declared_clock_bits[b]}' (net {b}) "
                            f"directly drives output port '{oport.name}' in '{self.module_name}': "
                            "multi-clock ports may only drive clock pins"
                        )
        else:
            if len(clock_nets) > 1:
                raise ValueError(
                    f"Multi-clock design detected in '{self.module_name}' ({len(clock_nets)} distinct clock nets): "
                    "RTLJet supports single-clock synchronous RTL only (pass clocks={...} or --clock-div for multi-clock designs)"
                )

            if len(clock_nets) == 1:
                actual_clk_net = next(iter(clock_nets))
                if not isinstance(actual_clk_net, int) or actual_clk_net not in scalar_input_bits:
                    raise ValueError(
                        f"Internally-driven or non-scalar clock net {actual_clk_net!r} in '{self.module_name}': "
                        "RTLJet requires all sequential elements to be clocked by a single scalar primary input"
                    )
                if clock_override is not None:
                    if clock_override not in self.ports:
                        raise ValueError(f"Explicit clock_port '{clock_override}' not found in '{self.module_name}'")
                    ov_port = self.ports[clock_override]
                    if ov_port.direction != "input" or ov_port.width != 1 or ov_port.bits[0] != actual_clk_net:
                        raise ValueError(
                            f"Explicit clock_port '{clock_override}' does not match actual sequential clock "
                            f"'{scalar_input_bits[actual_clk_net]}' in '{self.module_name}'"
                        )
                if alias_primary_root is not None:
                    ap_port = self.ports.get(alias_primary_root)
                    if ap_port is None or ap_port.direction != "input" or ap_port.width != 1 or ap_port.bits[0] != actual_clk_net:
                        raise ValueError(
                            f"clock_aliases primary target '{alias_primary_root}' does not match actual sequential clock "
                            f"'{scalar_input_bits[actual_clk_net]}' in '{self.module_name}'"
                        )
                if rst_alias_primary_root is not None:
                    for rp_name in sorted(set(self.reset_aliases.keys()) | {rst_alias_primary_root}):
                        rp_port = self.ports.get(rp_name)
                        if rp_port is not None and rp_port.width == 1 and rp_port.bits[0] == actual_clk_net:
                            raise ValueError(
                                f"reset_aliases port '{rp_name}' overlaps with sequential clock "
                                f"'{scalar_input_bits[actual_clk_net]}' in '{self.module_name}'"
                            )
            elif clock_override is not None and clock_override not in self.ports:
                raise ValueError(f"Explicit clock_port '{clock_override}' not found in '{self.module_name}'")
        if reset_override is not None:
            if reset_override not in self.ports:
                raise ValueError(f"Explicit reset_port '{reset_override}' not found in '{self.module_name}'")
            rov = self.ports[reset_override]
            if rov.direction != "input" or rov.width != 1:
                raise ValueError(
                    f"Explicit reset_port '{reset_override}' in '{self.module_name}' must be a 1-bit input port"
                )

        if self.ignored_formal_cells:
            types = sorted({c.cell_type for c in self.ignored_formal_cells})
            raise ValueError(
                f"Unsupported RTL formal/check cells in '{self.module_name}': {', '.join(types)} "
                f"({len(self.ignored_formal_cells)} cell(s)). RTLJet refuses to silently drop RTL assertions/checks."
            )
        if not allow_rtl_formal and any(c.cell_type != "$initstate" for c in self.formal_cells):
            types = sorted({c.cell_type for c in self.formal_cells if c.cell_type != "$initstate"})
            raise ValueError(
                f"Unsupported RTL formal/check cells in raw simulation mode for '{self.module_name}': "
                f"{', '.join(types)}. Use rtljet.Bench (VerificationIR mode) to execute RTL assertions/assumes/covers on GPU."
            )
        if allow_rtl_formal:
            for fc in self.formal_cells:
                if fc.cell_type in ("$check", "$print"):
                    trg_en = parse_param_int(fc.parameters.get("TRG_ENABLE", 0))
                    if trg_en:
                        trg_bits = fc.connections.get("TRG", [])
                        if fc.cell_type == "$print" and len(trg_bits) == 0:
                            continue
                        if len(trg_bits) != 1:
                            raise ValueError(
                                f"Formal cell '{fc.name}' ({fc.cell_type}) has unsupported multi-bit TRG (width={len(trg_bits)})"
                            )
                        trg_pol = parse_param_int(fc.parameters.get("TRG_POLARITY", 1))
                        if trg_pol == 0:
                            raise ValueError(
                                f"Formal cell '{fc.name}' ({fc.cell_type}) has negative-edge TRG_POLARITY=0: "
                                "RTLJet supports posedge-clocked checks only"
                            )
                        tb = trg_bits[0]
                        if not isinstance(tb, int) or tb not in scalar_input_bits:
                            raise ValueError(
                                f"Formal cell '{fc.name}' ({fc.cell_type}) has non-primary-clock TRG net {tb!r}"
                            )
                        if declared_clocks:
                            if tb not in declared_clock_bits:
                                raise ValueError(
                                    f"RTLJ_CLOCK_UNDECLARED: formal cell '{fc.name}' ({fc.cell_type}) TRG net {tb!r} "
                                    f"is not in declared clocks {sorted(declared_clocks)}"
                                )
                        elif len(clock_nets) == 1 and tb not in clock_nets:
                            raise ValueError(
                                f"Formal cell '{fc.name}' ({fc.cell_type}) TRG net {tb!r} does not match primary clock"
                            )

        primary_reset_nets = [rn for rn in reset_pols_by_net if rn in scalar_input_bits]
        if declared_clock_bits:
            for rn in primary_reset_nets:
                if rn in declared_clock_bits:
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: declared clock port '{declared_clock_bits[rn]}' overlaps with "
                        f"sequential reset net in '{self.module_name}'"
                    )
        if len(primary_reset_nets) > 1:
            rnames = sorted(scalar_input_bits[rn] for rn in primary_reset_nets)
            raise ValueError(
                f"Multiple primary-input reset nets detected in '{self.module_name}': {', '.join(rnames)}. "
                "RTLJet supports a single primary-input reset domain only"
            )
        if len(primary_reset_nets) == 1 and rst_alias_primary_root is not None:
            actual_rst_net = primary_reset_nets[0]
            rp_port = self.ports.get(rst_alias_primary_root)
            if rp_port is None or rp_port.direction != "input" or rp_port.width != 1 or rp_port.bits[0] != actual_rst_net:
                raise ValueError(
                    f"reset_aliases primary target '{rst_alias_primary_root}' does not match actual sequential reset "
                    f"'{scalar_input_bits[actual_rst_net]}' in '{self.module_name}'"
                )

        for rnet in primary_reset_nets:
            if len(reset_pols_by_net[rnet]) > 1:
                raise ValueError(
                    f"Conflicting reset polarities on primary reset net '{scalar_input_bits[rnet]}' "
                    f"(net {rnet}) in '{self.module_name}': "
                    "some DFFs are active-high and others are active-low on the same reset net"
                )


def normalize_clocks(
    raw: Mapping[str, int | tuple[int, int] | list[int]] | Sequence[tuple[str, int, int]] | None,
) -> dict[str, tuple[int, int]]:
    """Normalize multi-clock divider/phase declarations into a sorted ``{port: (div, phase)}`` dict."""
    if not raw:
        return {}
    out: dict[str, tuple[int, int]] = {}
    if isinstance(raw, Mapping):
        for raw_port, spec in raw.items():
            if not isinstance(raw_port, str) or not raw_port or raw_port != raw_port.strip():
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: invalid clock port name {raw_port!r}; expected non-empty string"
                )
            if isinstance(spec, bool):
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: invalid clock spec {spec!r} for '{raw_port}'; expected int or (div, phase)"
                )
            if isinstance(spec, int):
                div, phase = spec, 0
            elif isinstance(spec, (tuple, list)) and len(spec) == 2:
                div, phase = spec[0], spec[1]
                if isinstance(div, bool) or isinstance(phase, bool) or not isinstance(div, int) or not isinstance(phase, int):
                    raise ValueError(
                        f"RTLJ_CLOCK_INVALID: clock spec {spec!r} for '{raw_port}' must contain integer (div, phase)"
                    )
            else:
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: invalid clock spec {spec!r} for '{raw_port}'; expected int or (div, phase)"
                )
            if not (1 <= div <= 0xFFFFFFFF):
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: clock '{raw_port}' divider must be in [1, 4294967295], got {div}"
                )
            if not (0 <= phase < div):
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: clock '{raw_port}' phase must satisfy 0 <= phase < div ({div}), got {phase}"
                )
            out[raw_port] = (div, phase)
        return dict(sorted(out.items()))
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                raise ValueError(f"RTLJ_CLOCK_INVALID: malformed clock entry {entry!r}")
            port, div, phase = entry
            if not isinstance(port, str) or not port or port != port.strip():
                raise ValueError(f"RTLJ_CLOCK_INVALID: invalid clock port name {port!r}")
            if isinstance(div, bool) or isinstance(phase, bool) or not isinstance(div, int) or not isinstance(phase, int):
                raise ValueError(f"RTLJ_CLOCK_INVALID: invalid clock (div, phase) for '{port}': ({div!r}, {phase!r})")
            if not (1 <= div <= 0xFFFFFFFF) or not (0 <= phase < div):
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: clock '{port}' requires 1 <= div <= 4294967295 and 0 <= phase < div, got ({div}, {phase})"
                )
            if port in out:
                raise ValueError(f"RTLJ_CLOCK_INVALID: duplicate clock port '{port}'")
            out[port] = (div, phase)
        return dict(sorted(out.items()))
    raise ValueError(
        f"RTLJ_CLOCK_INVALID: clocks must be a mapping of port -> div | (div, phase), got {type(raw).__name__}"
    )


def apply_clocks(
    netlist: Netlist,
    clocks: Mapping[str, int | tuple[int, int]] | None,
    *,
    clock_port: str | None = None,
) -> None:
    """Validate and attach normalized multi-clock divider/phase specs to a Netlist in place."""
    norm = normalize_clocks(clocks)
    if not norm:
        return
    if clock_port is not None and clock_port not in norm:
        raise ValueError(
            f"RTLJ_CLOCK_INVALID: explicit clock_port '{clock_port}' is not in declared clocks {sorted(norm)} "
            f"for '{netlist.module_name}'"
        )
    for cname in norm:
        if cname not in netlist.ports:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: declared clock port '{cname}' not found in '{netlist.module_name}'"
            )
        pinfo = netlist.ports[cname]
        if pinfo.direction != "input":
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: declared clock port '{cname}' in '{netlist.module_name}' must be an input port "
                f"(got direction={pinfo.direction!r})"
            )
        if pinfo.width != 1:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: declared clock port '{cname}' in '{netlist.module_name}' must be a 1-bit input port "
                f"(got width={pinfo.width})"
            )
        if not isinstance(pinfo.bits[0], int):
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: declared clock port '{cname}' in '{netlist.module_name}' has non-net bit {pinfo.bits[0]!r}"
            )
    if netlist.reset_aliases:
        all_rst_ports = set(netlist.reset_aliases.keys()) | set(netlist.reset_aliases.values())
        overlap = sorted(set(norm.keys()) & all_rst_ports)
        if overlap:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: declared clock port(s) {overlap} overlap with reset_aliases in '{netlist.module_name}'"
            )
    if netlist.clock_aliases:
        overlap = sorted(set(norm.keys()) & set(netlist.clock_aliases.keys()))
        if overlap:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: declared clock port(s) {overlap} overlap with clock_aliases keys in '{netlist.module_name}'"
            )
        bad_targets = sorted(set(netlist.clock_aliases.values()) - set(norm.keys()))
        if bad_targets:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: clock_aliases target(s) {bad_targets} are not in declared clocks {sorted(norm)} "
                f"for '{netlist.module_name}'"
            )
    netlist.clocks = norm


def apply_clock_aliases(
    netlist: Netlist,
    clock_aliases: Mapping[str, str] | None,
    *,
    clock_port: str | None = None,
) -> None:
    """Validate and apply explicit opt-in synchronous clock aliases to a Netlist in place.

    Each entry ``alias -> primary`` maps an aliased 1-bit clock input port to the single
    primary root 1-bit clock input port. Every DFF, ``$mem_v2``, and formal trigger clock
    pin connected to an aliased clock net bit is rewired to the primary clock's net bit.
    Any non-clock (combinational/data/output) consumption of an aliased clock net bit is
    rejected fail-fast.
    """
    if clock_aliases is None:
        return
    if not isinstance(clock_aliases, Mapping):
        raise ValueError(
            f"clock_aliases must be a mapping of alias -> primary clock port names, got {type(clock_aliases).__name__}"
        )
    if len(clock_aliases) == 0:
        return

    normalized: dict[str, str] = {}
    for raw_alias, raw_primary in clock_aliases.items():
        if not isinstance(raw_alias, str) or not raw_alias or raw_alias != raw_alias.strip():
            raise ValueError(f"Invalid clock_aliases key {raw_alias!r}: expected non-empty port name string")
        if not isinstance(raw_primary, str) or not raw_primary or raw_primary != raw_primary.strip():
            raise ValueError(
                f"Invalid clock_aliases target {raw_primary!r} for '{raw_alias}': expected non-empty port name string"
            )
        if raw_alias == raw_primary:
            raise ValueError(f"Self-aliasing clock port '{raw_alias}' is not allowed in clock_aliases")
        normalized[raw_alias] = raw_primary

    alias_names = set(normalized.keys())
    primary_names = set(normalized.values())
    chained = sorted(alias_names & primary_names)
    if chained:
        raise ValueError(
            f"Clock alias chain/cycle detected in '{netlist.module_name}': port(s) {chained} appear as both alias and primary target"
        )
    if netlist.clocks:
        overlap = sorted(alias_names & set(netlist.clocks.keys()))
        if overlap:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: clock_aliases port(s) {overlap} cannot also be declared in clocks "
                f"for '{netlist.module_name}'"
            )
        bad_targets = sorted(primary_names - set(netlist.clocks.keys()))
        if bad_targets:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: clock_aliases target(s) {bad_targets} must be in declared clocks "
                f"{sorted(netlist.clocks)} for '{netlist.module_name}'"
            )
    else:
        if len(primary_names) != 1:
            raise ValueError(
                f"All clock_aliases in '{netlist.module_name}' must map to a single primary root clock, "
                f"got multiple targets: {sorted(primary_names)}"
            )
        primary_root = next(iter(primary_names))
        if clock_port is not None and primary_root != clock_port:
            raise ValueError(
                f"clock_aliases primary target '{primary_root}' does not match explicit clock_port '{clock_port}' "
                f"in '{netlist.module_name}'"
            )

    def _check_scalar_clock_input(pname: str, role: str) -> int:
        if pname not in netlist.ports:
            raise ValueError(
                f"clock_aliases {role} port '{pname}' not found in '{netlist.module_name}'"
            )
        pinfo = netlist.ports[pname]
        if pinfo.direction != "input":
            raise ValueError(
                f"clock_aliases {role} port '{pname}' in '{netlist.module_name}' must be an input port "
                f"(got direction={pinfo.direction!r})"
            )
        if pinfo.width != 1:
            raise ValueError(
                f"clock_aliases {role} port '{pname}' in '{netlist.module_name}' must be a 1-bit input port "
                f"(got width={pinfo.width})"
            )
        bit0 = pinfo.bits[0]
        if not isinstance(bit0, int):
            raise ValueError(
                f"clock_aliases {role} port '{pname}' in '{netlist.module_name}' has non-net bit {bit0!r}"
            )
        return bit0

    primary_bit_by_name = {pname: _check_scalar_clock_input(pname, "primary") for pname in sorted(primary_names)}
    alias_bit_to_name: dict[int, str] = {}
    alias_bit_to_target_bit: dict[int, int] = {}
    for alias in sorted(alias_names):
        abit = _check_scalar_clock_input(alias, "alias")
        tbit = primary_bit_by_name[normalized[alias]]
        if abit != tbit:
            alias_bit_to_name[abit] = alias
            alias_bit_to_target_bit[abit] = tbit

    if alias_bit_to_name:
        # Reject any non-clock (combinational/data/reset/output) consumption of aliased clock net bits
        for cell in netlist.comb_cells:
            for pin_name, bits in cell.connections.items():
                for b in bits:
                    if isinstance(b, int) and b in alias_bit_to_name:
                        aname = alias_bit_to_name[b]
                        raise ValueError(
                            f"Aliased clock port '{aname}' (net {b}) is consumed by combinational cell "
                            f"'{cell.name}' ({cell.cell_type}) pin '{pin_name}' in '{netlist.module_name}': "
                            "clock_aliases may only alias clock pins, not data/combinational logic"
                        )
        for dff in netlist.dff_cells:
            for pin_name, bits in dff.connections.items():
                if pin_name in ("CLK", "C"):
                    continue
                for b in bits:
                    if isinstance(b, int) and b in alias_bit_to_name:
                        aname = alias_bit_to_name[b]
                        raise ValueError(
                            f"Aliased clock port '{aname}' (net {b}) is consumed by non-clock pin "
                            f"'{pin_name}' on DFF '{dff.name}' ({dff.cell_type}) in '{netlist.module_name}'"
                        )
        for mem in netlist.mem_cells:
            for pin_name, bits in mem.connections.items():
                if pin_name in ("WR_CLK", "RD_CLK"):
                    continue
                for b in bits:
                    if isinstance(b, int) and b in alias_bit_to_name:
                        aname = alias_bit_to_name[b]
                        raise ValueError(
                            f"Aliased clock port '{aname}' (net {b}) is consumed by non-clock pin "
                            f"'{pin_name}' on memory '{mem.name}' ({mem.cell_type}) in '{netlist.module_name}'"
                        )
        for fcell in (*netlist.formal_cells, *netlist.ignored_formal_cells):
            for pin_name, bits in fcell.connections.items():
                if pin_name == "TRG" and fcell.cell_type in ("$check", "$print") and parse_param_int(fcell.parameters.get("TRG_ENABLE", 0)):
                    continue
                for b in bits:
                    if isinstance(b, int) and b in alias_bit_to_name:
                        aname = alias_bit_to_name[b]
                        raise ValueError(
                            f"Aliased clock port '{aname}' (net {b}) is consumed by non-clock pin "
                            f"'{pin_name}' on formal cell '{fcell.name}' ({fcell.cell_type}) in '{netlist.module_name}'"
                        )
        for oport in netlist.output_ports:
            for b in oport.bits:
                if isinstance(b, int) and b in alias_bit_to_name:
                    aname = alias_bit_to_name[b]
                    raise ValueError(
                        f"Aliased clock port '{aname}' (net {b}) directly drives output port '{oport.name}' "
                        f"in '{netlist.module_name}': clock_aliases may only alias clock pins"
                    )

        # Rewire DFF, $mem_v2, and formal cell clock pins to their target clock's net bit
        def _rewire_cell(cell: CellInfo, ck_pins: tuple[str, ...]) -> CellInfo:
            changed = False
            new_conns: dict[str, list[int | str]] = {}
            for pin_name, bits in cell.connections.items():
                if pin_name in ck_pins:
                    nbits = [
                        alias_bit_to_target_bit[b] if (isinstance(b, int) and b in alias_bit_to_target_bit) else b
                        for b in bits
                    ]
                    if nbits != bits:
                        changed = True
                    new_conns[pin_name] = nbits
                else:
                    new_conns[pin_name] = bits
            if not changed:
                return cell
            return CellInfo(
                name=cell.name,
                cell_type=cell.cell_type,
                parameters=cell.parameters,
                connections=new_conns,
                src=cell.src,
            )

        netlist.dff_cells = [_rewire_cell(d, ("CLK", "C")) for d in netlist.dff_cells]
        netlist.mem_cells = [_rewire_cell(m, ("WR_CLK", "RD_CLK")) for m in netlist.mem_cells]
        netlist.formal_cells = tuple(
            _rewire_cell(fc, ("TRG",)) if fc.cell_type in ("$check", "$print") else fc
            for fc in netlist.formal_cells
        )

    netlist.clock_aliases = dict(sorted(normalized.items()))


def _collect_sequential_reset_polarities(netlist: Netlist) -> dict[int, set[bool]]:
    """Collect active-low boolean polarities keyed by reset net bit across all DFFs and $mem_v2 RD_SRST pins."""
    pols_by_net: dict[int, set[bool]] = {}
    for d in netlist.dff_cells:
        t = d.cell_type
        for r_port, pol_key in (("SRST", "SRST_POLARITY"), ("ARST", "ARST_POLARITY"), ("R", None)):
            rbits = d.connections.get(r_port, [])
            if rbits and isinstance(rbits[0], int):
                rnet = rbits[0]
                if pol_key is not None and pol_key in d.parameters:
                    pols_by_net.setdefault(rnet, set()).add(parse_param_int(d.parameters[pol_key]) == 0)
                elif t.startswith("$_") and ("_PN" in t or "_NN" in t):
                    pols_by_net.setdefault(rnet, set()).add(True)
                elif t.startswith("$_") and ("_PP" in t or "_NP" in t):
                    pols_by_net.setdefault(rnet, set()).add(False)
    for m in netlist.mem_cells:
        rd_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
        for rp, rb in enumerate(m.connections.get("RD_SRST", [])):
            if mem_port_bit(rd_en_p, rp, 1) and isinstance(rb, int):
                pols_by_net.setdefault(rb, set()).add(False)
    return pols_by_net


def apply_reset_aliases(
    netlist: Netlist,
    reset_aliases: Mapping[str, str] | None,
    *,
    reset_port: str | None = None,
) -> None:
    """Validate and apply explicit opt-in reset aliases to a Netlist in place.

    Each entry ``alias -> primary`` maps an aliased 1-bit reset input port to the single
    primary root 1-bit reset input port sharing the same active polarity. Every consumer
    reference to an aliased reset net bit across DFFs, ``$mem_v2``, formal cells,
    combinational cells, and output ports is rewired to the primary reset's net bit.
    """
    if reset_aliases is None:
        return
    if not isinstance(reset_aliases, Mapping):
        raise ValueError(
            f"reset_aliases must be a mapping of alias -> primary reset port names, got {type(reset_aliases).__name__}"
        )
    if len(reset_aliases) == 0:
        return

    normalized: dict[str, str] = {}
    for raw_alias, raw_primary in reset_aliases.items():
        if not isinstance(raw_alias, str) or not raw_alias or raw_alias != raw_alias.strip():
            raise ValueError(f"Invalid reset_aliases key {raw_alias!r}: expected non-empty port name string")
        if not isinstance(raw_primary, str) or not raw_primary or raw_primary != raw_primary.strip():
            raise ValueError(
                f"Invalid reset_aliases target {raw_primary!r} for '{raw_alias}': expected non-empty port name string"
            )
        if raw_alias == raw_primary:
            raise ValueError(f"Self-aliasing reset port '{raw_alias}' is not allowed in reset_aliases")
        normalized[raw_alias] = raw_primary

    alias_names = set(normalized.keys())
    primary_names = set(normalized.values())
    chained = sorted(alias_names & primary_names)
    if chained:
        raise ValueError(
            f"Reset alias chain/cycle detected in '{netlist.module_name}': port(s) {chained} appear as both alias and primary target"
        )
    if len(primary_names) != 1:
        raise ValueError(
            f"All reset_aliases in '{netlist.module_name}' must map to a single primary root reset, "
            f"got multiple targets: {sorted(primary_names)}"
        )
    primary_root = next(iter(primary_names))
    if reset_port is not None and primary_root != reset_port:
        raise ValueError(
            f"reset_aliases primary target '{primary_root}' does not match explicit reset_port '{reset_port}' "
            f"in '{netlist.module_name}'"
        )

    def _check_scalar_reset_input(pname: str, role: str) -> int:
        if pname not in netlist.ports:
            raise ValueError(
                f"reset_aliases {role} port '{pname}' not found in '{netlist.module_name}'"
            )
        pinfo = netlist.ports[pname]
        if pinfo.direction != "input":
            raise ValueError(
                f"reset_aliases {role} port '{pname}' in '{netlist.module_name}' must be an input port "
                f"(got direction={pinfo.direction!r})"
            )
        if pinfo.width != 1:
            raise ValueError(
                f"reset_aliases {role} port '{pname}' in '{netlist.module_name}' must be a 1-bit input port "
                f"(got width={pinfo.width})"
            )
        bit0 = pinfo.bits[0]
        if not isinstance(bit0, int):
            raise ValueError(
                f"reset_aliases {role} port '{pname}' in '{netlist.module_name}' has non-net bit {bit0!r}"
            )
        return bit0

    primary_bit = _check_scalar_reset_input(primary_root, "primary")
    alias_bit_to_name: dict[int, str] = {}
    all_rst_bits: dict[int, str] = {primary_bit: primary_root}
    for alias in sorted(alias_names):
        abit = _check_scalar_reset_input(alias, "alias")
        all_rst_bits.setdefault(abit, alias)
        if abit != primary_bit:
            alias_bit_to_name[abit] = alias

    # Reject any overlap with clocks, clock_aliases or sequential clock nets
    all_rst_names = alias_names | {primary_root}
    if netlist.clocks:
        overlap_mc = sorted(all_rst_names & set(netlist.clocks.keys()))
        if overlap_mc:
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: reset_aliases port(s) {overlap_mc} overlap with declared clocks in '{netlist.module_name}'"
            )
    if netlist.clock_aliases:
        clk_alias_ports = set(netlist.clock_aliases.keys()) | set(netlist.clock_aliases.values())
        overlap = sorted(all_rst_names & clk_alias_ports)
        if overlap:
            raise ValueError(
                f"reset_aliases port(s) {overlap} overlap with clock_aliases in '{netlist.module_name}'"
            )

    seq_clock_bits: set[int] = set()
    for d in netlist.dff_cells:
        for ck_pin in ("CLK", "C"):
            for b in d.connections.get(ck_pin, []):
                if isinstance(b, int):
                    seq_clock_bits.add(b)
    for m in netlist.mem_cells:
        for ck_pin in ("WR_CLK", "RD_CLK"):
            for b in m.connections.get(ck_pin, []):
                if isinstance(b, int):
                    seq_clock_bits.add(b)
    for fc in (*netlist.formal_cells, *netlist.ignored_formal_cells):
        if fc.cell_type in ("$check", "$print") and parse_param_int(fc.parameters.get("TRG_ENABLE", 0)):
            for b in fc.connections.get("TRG", []):
                if isinstance(b, int):
                    seq_clock_bits.add(b)
    for rbit, rname in sorted(all_rst_bits.items(), key=lambda kv: kv[1]):
        if rbit in seq_clock_bits:
            raise ValueError(
                f"reset_aliases port '{rname}' overlaps with sequential clock port in '{netlist.module_name}'"
            )

    # Polarity safety: reject conflicting active-high vs active-low polarities across primary and aliased resets
    pols_by_net = _collect_sequential_reset_polarities(netlist)
    combined_pols: set[bool] = set(pols_by_net.get(primary_bit, ()))
    for abit in alias_bit_to_name:
        combined_pols.update(pols_by_net.get(abit, ()))
    if len(combined_pols) > 1:
        raise ValueError(
            f"Conflicting reset polarities in reset_aliases for '{netlist.module_name}': "
            f"aliased reset port(s) {sorted(alias_names)} and primary '{primary_root}' "
            "mix active-high and active-low sequential resets"
        )

    if alias_bit_to_name:
        def _rewire_cell_inputs(cell: CellInfo, output_pins: tuple[str, ...]) -> CellInfo:
            changed = False
            new_conns: dict[str, list[int | str]] = {}
            for pin_name, bits in cell.connections.items():
                if pin_name in output_pins:
                    new_conns[pin_name] = bits
                else:
                    nbits = [
                        primary_bit if (isinstance(b, int) and b in alias_bit_to_name) else b
                        for b in bits
                    ]
                    if nbits != bits:
                        changed = True
                    new_conns[pin_name] = nbits
            if not changed:
                return cell
            return CellInfo(
                name=cell.name,
                cell_type=cell.cell_type,
                parameters=cell.parameters,
                connections=new_conns,
                src=cell.src,
            )

        netlist.comb_cells = [_rewire_cell_inputs(c, ("Y",)) for c in netlist.comb_cells]
        netlist.dff_cells = [_rewire_cell_inputs(d, ("Q",)) for d in netlist.dff_cells]
        netlist.mem_cells = [_rewire_cell_inputs(m, ("RD_DATA",)) for m in netlist.mem_cells]
        netlist.formal_cells = tuple(
            _rewire_cell_inputs(fc, ("Y",) if fc.cell_type == "$initstate" else ())
            for fc in netlist.formal_cells
        )
        netlist.ignored_formal_cells = tuple(
            _rewire_cell_inputs(fc, ())
            for fc in netlist.ignored_formal_cells
        )
        for pname, pinfo in list(netlist.ports.items()):
            if pinfo.direction == "output":
                nbits = [
                    primary_bit if (isinstance(b, int) and b in alias_bit_to_name) else b
                    for b in pinfo.bits
                ]
                if nbits != pinfo.bits:
                    netlist.ports[pname] = PortInfo(
                        name=pinfo.name,
                        direction=pinfo.direction,
                        bits=nbits,
                        signed=pinfo.signed,
                    )

    netlist.reset_aliases = dict(sorted(normalized.items()))


def load_yosys_json(
    json_path: str | Path,
    top: str | None = None,
    *,
    clocks: Mapping[str, int | tuple[int, int]] | None = None,
    clock_aliases: Mapping[str, str] | None = None,
    reset_aliases: Mapping[str, str] | None = None,
) -> Netlist:
    """Load a Yosys JSON file and extract the requested top module."""
    path = Path(json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    modules: dict[str, Any] = data.get("modules", {})
    if not modules:
        raise ValueError(f"No modules found in Yosys JSON: {path}")

    if top is None:
        if len(modules) == 1:
            top = next(iter(modules))
        else:
            # Prefer module marked with attributes.top == 1
            for mname, mdata in modules.items():
                attrs = mdata.get("attributes", {})
                if parse_param_int(attrs.get("top", 0)) == 1:
                    top = mname
                    break
            if top is None:
                raise ValueError(
                    f"Multiple modules in {path} ({', '.join(modules)}); specify --top"
                )
    if top not in modules:
        raise ValueError(f"Top module '{top}' not found in {path} (available: {', '.join(modules)})")

    mod = modules[top]
    netnames_map = mod.get("netnames", {})
    ports: dict[str, PortInfo] = {}
    for pname, pdata in mod.get("ports", {}).items():
        raw_signed = pdata.get("signed")
        if raw_signed is None and pname in netnames_map:
            raw_signed = netnames_map[pname].get("signed", 0)
        ports[pname] = PortInfo(
            name=pname,
            direction=pdata["direction"],
            bits=list(pdata.get("bits", [])),
            signed=bool(parse_param_int(raw_signed or 0)),
        )

    comb_cells: list[CellInfo] = []
    dff_cells: list[CellInfo] = []
    mem_cells: list[CellInfo] = []
    formal_cells: list[CellInfo] = []
    ignored_formal_cells: list[CellInfo] = []
    for cname, cdata in mod.get("cells", {}).items():
        info = CellInfo(
            name=cname,
            cell_type=cdata["type"],
            parameters=dict(cdata.get("parameters", {})),
            connections={k: list(v) for k, v in cdata.get("connections", {}).items()},
            src=str(cdata.get("attributes", {}).get("src", "") or ""),
        )
        if info.cell_type in IGNORED_CELL_TYPES:
            continue
        if info.cell_type in UNSUPPORTED_FORMAL_CELL_TYPES:
            ignored_formal_cells.append(info)
            continue
        if info.cell_type in RTL_FORMAL_CELL_TYPES:
            if info.cell_type == "$check" and str(info.parameters.get("FLAVOR", "")).strip().lower() in ("live", "fair"):
                ignored_formal_cells.append(info)
            else:
                formal_cells.append(info)
            continue
        if info.cell_type in ALL_DFF_TYPES:
            dff_cells.append(info)
        elif info.cell_type in MEM_TYPES:
            mem_cells.append(info)
        else:
            comb_cells.append(info)

    net_init: dict[int, int] = {}
    net_names: dict[int, tuple[str, int, int]] = {}
    for nname, ndata in mod.get("netnames", {}).items():
        nbits = ndata.get("bits", [])
        if not ndata.get("hide_name", 0) and not nname.startswith("$"):
            nw = len(nbits)
            is_port = nname in ports
            for bi, b in enumerate(nbits):
                if not isinstance(b, int):
                    continue
                # Prefer internal register netnames over aliased output port wire names (for Verilator state injection)
                if b not in net_names or (not is_port and net_names[b][0] in ports):
                    net_names[b] = (nname, bi, nw)
        attrs = ndata.get("attributes", {})
        if "init" not in attrs:
            continue
        raw_init = attrs["init"]
        if isinstance(raw_init, int):
            for i, b in enumerate(nbits):
                if isinstance(b, int):
                    net_init[b] = (raw_init >> i) & 1
        elif isinstance(raw_init, str):
            for b, ch in zip(nbits, reversed(raw_init)):
                if isinstance(b, int) and ch in ("0", "1"):
                    net_init[b] = 1 if ch == "1" else 0

    nl = Netlist(
        module_name=top,
        ports=ports,
        comb_cells=comb_cells,
        dff_cells=dff_cells,
        mem_cells=mem_cells,
        net_init=net_init,
        ignored_formal_cells=tuple(ignored_formal_cells),
        formal_cells=tuple(formal_cells),
        net_names=net_names,
    )
    if clocks:
        apply_clocks(nl, clocks)
    if clock_aliases:
        apply_clock_aliases(nl, clock_aliases)
    if reset_aliases:
        apply_reset_aliases(nl, reset_aliases)
    return nl
