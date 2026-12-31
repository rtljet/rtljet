"""Inter-Warp K-way DFF Boundary Partitioning (0% SIMT divergence + FM Min-Cut)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rtljet.compiler.bitsliced import EmitResult
from rtljet.compiler.lowering import WordIRBuilder
from rtljet.compiler.lowering import dff_ctrl_key as _dff_ctrl_key
from rtljet.compiler.prng import SIG_INIT, SIG_MULT, emit_philox_llvm_helper
from rtljet.frontend.netlist import WORD_DFF_TYPES, CellInfo, Netlist, parse_param_int

if TYPE_CHECKING:
    from rtljet.verify.ir import VerificationIR

MAX_STATIC_SMEM_BYTES = 48 * 1024
MAX_CUDA_BLOCK_SIZE = 1024


@dataclass
class _SliceItem:
    dff_idx: int
    bit_start: int
    width: int
    offset: int


@dataclass
class _PackedWord:
    used_bits: int
    ctrl_key: str
    uniform_ctrl: bool
    items: list[_SliceItem]


def _pack_dff_subset(dff_cells: list[CellInfo], dff_indices: list[int]) -> list[_PackedWord]:
    """Pack an arbitrary list of DFFs (splitting >32b DFFs into 32b chunks) into 32-bit words."""
    slices: list[tuple[int, int, int, str]] = []
    for di in dff_indices:
        c = dff_cells[di]
        w = len(c.connections["Q"])
        ck = _dff_ctrl_key(c)
        for start in range(0, w, 32):
            cw = min(32, w - start)
            slices.append((di, start, cw, ck))

    group_bits: dict[str, int] = {}
    for _, _, cw, ck in slices:
        group_bits[ck] = group_bits.get(ck, 0) + cw
    slices.sort(key=lambda x: (-group_bits[x[3]], x[3], -x[2], x[0], x[1]))

    words: list[_PackedWord] = []
    for di, start, cw, ck in slices:
        placed = False
        for pw in words:
            if pw.uniform_ctrl and pw.ctrl_key == ck and pw.used_bits + cw <= 32:
                off = pw.used_bits
                pw.used_bits += cw
                pw.items.append(_SliceItem(di, start, cw, off))
                placed = True
                break
        if not placed:
            for pw in words:
                if pw.used_bits + cw <= 32:
                    off = pw.used_bits
                    pw.used_bits += cw
                    if pw.ctrl_key != ck:
                        pw.uniform_ctrl = False
                    pw.items.append(_SliceItem(di, start, cw, off))
                    placed = True
                    break
        if not placed:
            words.append(_PackedWord(cw, ck, True, [_SliceItem(di, start, cw, 0)]))
    return words


def _partition_dffs_fm(
    dff_cells: list[CellInfo],
    comb_cells: list[CellInfo],
    dff_cones: list[list[int]],
    dff_dff_deps: list[list[int]],
    k: int,
) -> list[int]:
    """Balanced K-way DFF partitioning with FM min-cut refinement."""
    n_dff = len(dff_cells)
    n_comb = len(comb_cells)
    if n_dff == 0:
        return []

    dff_part = [0] * n_dff
    dff_w = [len(d.connections["Q"]) for d in dff_cells]
    p_comb_cnt = [[0] * n_comb for _ in range(k)]
    p_comb_sz = [0] * k
    p_bits = [0] * k

    def add_dff(di: int, p: int) -> None:
        dff_part[di] = p
        p_bits[p] += dff_w[di]
        cnt = p_comb_cnt[p]
        for ci in dff_cones[di]:
            if cnt[ci] == 0:
                p_comb_sz[p] += 1
            cnt[ci] += 1

    def rem_dff(di: int, p: int) -> None:
        p_bits[p] -= dff_w[di]
        cnt = p_comb_cnt[p]
        for ci in dff_cones[di]:
            cnt[ci] -= 1
            if cnt[ci] == 0:
                p_comb_sz[p] -= 1

    # Initial balanced greedy assignment (largest cone+bits first)
    order = sorted(range(n_dff), key=lambda i: -(len(dff_cones[i]) + dff_w[i]))
    for di in order:
        best_p = min(range(k), key=lambda p: p_comb_sz[p] + p_bits[p] * 1.5)
        add_dff(di, best_p)

    # Build reverse consumer list for exact hyperedge cut scoring
    consumers: list[list[int]] = [[] for _ in range(n_dff)]
    for dst, srcs in enumerate(dff_dff_deps):
        for src in srcs:
            if src != dst:
                consumers[src].append(dst)

    total_bits = sum(dff_w)
    max_bits = max(32, int((total_bits / k) * 1.25) + 32)
    max_comb = max(32, int((n_comb / k) * (1.35 if k == 2 else 1.55)) + 32)

    for _ in range(12):
        moved = 0
        for di in range(n_dff):
            cur_p = dff_part[di]
            if p_bits[cur_p] <= dff_w[di]:
                continue
            cur_unique = sum(1 for ci in dff_cones[di] if p_comb_cnt[cur_p][ci] == 1)

            # Count consumer partitions of di (hyperedge cut)
            cons_in_p = [0] * k
            for dst in consumers[di]:
                cons_in_p[dff_part[dst]] += 1
            cur_is_cut = any(cons_in_p[q] > 0 for q in range(k) if q != cur_p)

            best_p = cur_p
            best_gain = 0.0
            for q in range(k):
                if q == cur_p:
                    continue
                if p_bits[q] + dff_w[di] > max_bits:
                    continue
                add_comb = sum(1 for ci in dff_cones[di] if p_comb_cnt[q][ci] == 0)
                if p_comb_sz[q] + add_comb > max_comb:
                    continue
                q_is_cut = any(cons_in_p[r] > 0 for r in range(k) if r != q)
                cut_gain = (int(cur_is_cut) - int(q_is_cut)) * dff_w[di] * 4.0
                # Also reward placing di in same partition as its fan-in DFFs
                in_cur = sum(dff_w[s] for s in dff_dff_deps[di] if s != di and dff_part[s] == cur_p)
                in_q = sum(dff_w[s] for s in dff_dff_deps[di] if s != di and dff_part[s] == q)
                comb_gain = (cur_unique - add_comb) * 1.0
                gain = cut_gain + (in_q - in_cur) * 0.5 + comb_gain
                if gain > best_gain:
                    best_gain = gain
                    best_p = q

            if best_p != cur_p:
                rem_dff(di, cur_p)
                add_dff(di, best_p)
                moved += 1
        if moved == 0:
            break

    return dff_part


def emit_warp_kway_ir(
    netlist: Netlist,
    *,
    k: int = 2,
    block_size: int | None = None,
    clock_port: str | None = None,
    reset_port: str | None = None,
    reset_active_low: bool | None = None,
    reset_cycles: int = 2,
    kernel_name: str = "rtljet_sim_batch",
    verification_ir: VerificationIR | None = None,
) -> tuple[EmitResult, dict[str, int]]:
    """Emit an Inter-Warp K-way NVPTX64 LLVM IR kernel (0% SIMT divergence + SMEM cut exchange)."""
    if k not in (2, 4, 8):
        raise ValueError(f"warp-kway requires k in (2, 4, 8), got {k}")
    if netlist.mem_cells:
        raise ValueError(
            f"warp-kway backend does not yet support $mem_v2 cells ({len(netlist.mem_cells)} found); "
            "use mode='word' instead."
        )
    bad_dffs = [d.cell_type for d in netlist.dff_cells if d.cell_type not in WORD_DFF_TYPES]
    if bad_dffs:
        raise ValueError(
            f"warp-kway requires word-level DFFs ({sorted(WORD_DFF_TYPES)}), "
            f"got unsupported cell type(s): {sorted(set(bad_dffs))}"
        )
    netlist.validate_synchronous_semantics(
        clock_override=clock_port,
        reset_override=reset_port,
        allow_rtl_formal=(verification_ir is not None),
    )

    log2k = {2: 1, 4: 2, 8: 3}[k]
    min_bs = 32 * k
    resolved_bs = block_size if block_size is not None else max(128, min_bs)
    if resolved_bs < min_bs or resolved_bs > MAX_CUDA_BLOCK_SIZE or (resolved_bs % min_bs) != 0:
        raise ValueError(
            f"warp-kway with k={k} requires block_size in [{min_bs}, {MAX_CUDA_BLOCK_SIZE}] "
            f"and divisible by {min_bs}, got {resolved_bs}"
        )
    inst_per_blk = resolved_bs // k

    clk_name, rst_name, rst_low = netlist.detect_clock_and_reset(
        clock_override=clock_port,
        reset_override=reset_port,
        reset_active_low_override=reset_active_low,
    )
    vir_adapter = None
    if verification_ir is not None:
        from rtljet.verify.word_adapter import WordVerifyAdapter

        reset_cycles = verification_ir.reset_cycles
        vir_adapter = WordVerifyAdapter(verification_ir, block_size=resolved_bs)
        vir_adapter.validate(netlist, clk_name, rst_name)
    comb_cells = netlist.topo_sort_comb()
    dff_cells = netlist.dff_cells
    in_ports = sorted(netlist.input_ports, key=lambda p: p.name)
    out_ports = sorted(netlist.output_ports, key=lambda p: p.name)

    # Index combinational & DFF output bits
    bit_to_comb: dict[int, int] = {}
    for ci, c in enumerate(comb_cells):
        for b in c.connections.get("Y", []):
            if isinstance(b, int):
                bit_to_comb[b] = ci
    bit_to_dff: dict[int, int] = {}
    for di, d in enumerate(dff_cells):
        for b in d.connections.get("Q", []):
            if isinstance(b, int):
                bit_to_dff[b] = di

    comb_deps: list[list[int]] = []
    comb_dff_in: list[list[int]] = []
    for ci, c in enumerate(comb_cells):
        cd: set[int] = set()
        dd: set[int] = set()
        for pname, bits in c.connections.items():
            if pname == "Y":
                continue
            for b in bits:
                if isinstance(b, int):
                    if b in bit_to_comb and bit_to_comb[b] != ci:
                        cd.add(bit_to_comb[b])
                    if b in bit_to_dff:
                        dd.add(bit_to_dff[b])
        comb_deps.append(list(cd))
        comb_dff_in.append(list(dd))

    def collect_cone(seed_combs: list[int], seed_dffs: list[int]) -> tuple[list[int], list[int]]:
        seen: set[int] = set()
        stack = list(seed_combs)
        d_deps = set(seed_dffs)
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            for f in comb_dff_in[x]:
                d_deps.add(f)
            for dep in comb_deps[x]:
                if dep not in seen:
                    stack.append(dep)
        # Preserve topological order (comb_cells is already topologically sorted!)
        return sorted(seen), list(d_deps)

    dff_cones: list[list[int]] = []
    dff_dff_deps: list[list[int]] = []
    for d in dff_cells:
        sc: list[int] = []
        sd: list[int] = []
        for pname in ("D", "EN", "SRST", "ARST"):
            for b in d.connections.get(pname, []):
                if isinstance(b, int):
                    if b in bit_to_comb:
                        sc.append(bit_to_comb[b])
                    if b in bit_to_dff:
                        sd.append(bit_to_dff[b])
        cone, ddeps = collect_cone(sc, sd)
        dff_cones.append(cone)
        dff_dff_deps.append(ddeps)

    out_cones: list[list[int]] = []
    out_dff_deps: list[list[int]] = []
    for op in out_ports:
        sc = [bit_to_comb[b] for b in op.bits if isinstance(b, int) and b in bit_to_comb]
        sd = [bit_to_dff[b] for b in op.bits if isinstance(b, int) and b in bit_to_dff]
        cone, ddeps = collect_cone(sc, sd)
        out_cones.append(cone)
        out_dff_deps.append(ddeps)

    dff_part = _partition_dffs_fm(dff_cells, comb_cells, dff_cones, dff_dff_deps, k)

    # Assign each output port to the partition owning most of its fan-in DFFs
    out_part: list[int] = []
    for ddeps in out_dff_deps:
        if not ddeps:
            out_part.append(0)
        else:
            counts = [0] * k
            for f in ddeps:
                counts[dff_part[f]] += 1
            out_part.append(max(range(k), key=lambda p: counts[p]))

    # Collect formal cell probe bits (A/EN) for partition 0 + $initstate cells
    r_asserts, r_assumes, r_covers, r_prints, initstate_cells = netlist.classified_formal_cells()
    formal_probe_bits: list[int] = []
    if vir_adapter is not None:
        seen_pb: set[int] = set()
        for _, fcell in (*r_asserts, *r_assumes, *r_covers, *r_prints):
            for pname in ("A", "EN"):
                for b in fcell.connections.get(pname, []):
                    if isinstance(b, int) and b not in seen_pb:
                        seen_pb.add(b)
                        formal_probe_bits.append(b)
    formal_probe_cone: list[int] = []
    formal_probe_dff_deps: list[int] = []
    if formal_probe_bits:
        f_sc = [bit_to_comb[b] for b in formal_probe_bits if b in bit_to_comb]
        f_sd = [bit_to_dff[b] for b in formal_probe_bits if b in bit_to_dff]
        formal_probe_cone, formal_probe_dff_deps = collect_cone(f_sc, f_sd)

    # Determine which DFFs are cut (read by any DFF, output, or formal probe in another partition)
    is_cut_dff = [False] * len(dff_cells)
    for di, ddeps in enumerate(dff_dff_deps):
        dp = dff_part[di]
        for src in ddeps:
            if dff_part[src] != dp:
                is_cut_dff[src] = True
    for oi, ddeps in enumerate(out_dff_deps):
        op_p = out_part[oi]
        for src in ddeps:
            if dff_part[src] != op_p:
                is_cut_dff[src] = True
    for src in formal_probe_dff_deps:
        if dff_part[src] != 0:
            is_cut_dff[src] = True

    part_cut_words: list[list[_PackedWord]] = []
    part_priv_words: list[list[_PackedWord]] = []
    global_cut_slot: list[list[int]] = []
    next_cut_slot = 0
    for p in range(k):
        cut_dffs = [di for di in range(len(dff_cells)) if dff_part[di] == p and is_cut_dff[di]]
        priv_dffs = [di for di in range(len(dff_cells)) if dff_part[di] == p and not is_cut_dff[di]]
        cw = _pack_dff_subset(dff_cells, cut_dffs)
        pw = _pack_dff_subset(dff_cells, priv_dffs)
        part_cut_words.append(cw)
        part_priv_words.append(pw)
        slots = list(range(next_cut_slot, next_cut_slot + len(cw)))
        next_cut_slot += len(cw)
        global_cut_slot.append(slots)

    total_cut_words = next_cut_slot
    max_priv_words = max((len(pw) for pw in part_priv_words), default=0)

    # Map each cut DFF bit -> (global_cut_slot, bit_offset)
    cut_bit_loc: dict[int, tuple[int, int]] = {}
    for p in range(k):
        for local_wi, pw in enumerate(part_cut_words[p]):
            gslot = global_cut_slot[p][local_wi]
            for it in pw.items:
                q_bits = dff_cells[it.dff_idx].connections["Q"]
                for j in range(it.width):
                    b = q_bits[it.bit_start + j]
                    if isinstance(b, int):
                        cut_bit_loc[b] = (gslot, it.offset + j)

    # Emit shared input generation in %loop (identical counter-based Murmur3 PRNG to word.py & verilator.py)
    ssa_idx = 0

    def next_ssa(prefix: str = "v") -> str:
        nonlocal ssa_idx
        name = f"%{prefix}_{ssa_idx}"
        ssa_idx += 1
        return name

    shared_in_lines: list[str] = []
    shared_in_bit_source: dict[int, tuple[str, int, int]] = {}
    v_in_gen_lines: list[str] = []
    v_in_end_label = "v_in_gen"
    vin_port_offsets: dict[str, tuple[int, int]] = {}  # port_name -> (word_off, width)
    total_vin_words = 0

    clk_ports = netlist.all_clock_port_names(clk_name)
    rst_ports = netlist.all_reset_port_names(rst_name)
    if vir_adapter is not None:
        # Leader warp (part_0) generates all inputs, broadcasts via @sh_vin to all K warps
        tmp_in_vals: dict[str, tuple[str, int]] = {}

        def _capture_bind(bits: list[int | str], var_name: str, width: int) -> None:
            for port in in_ports:
                if port.bits == bits:
                    tmp_in_vals[port.name] = (var_name, width)
                    break

        v_in_gen_lines.extend(vir_adapter.emit_inputs(netlist, clk_name, rst_name, _capture_bind, next_ssa))
        for port in in_ports:
            if port.name in clk_ports:
                continue
            if port.name in rst_ports:
                for i, b in enumerate(port.bits):
                    if isinstance(b, int):
                        shared_in_bit_source[b] = ("%in_reset_bit", i, 1)
                continue
            val_ssa, w = vir_adapter._bound_input_vals[port.name]
            limbs = vir_adapter._split_to_limbs(val_ssa, w, v_in_gen_lines, next_ssa)
            vin_port_offsets[port.name] = (total_vin_words, w)
            for li, lval in enumerate(limbs):
                slot = total_vin_words + li
                stp = next_ssa("vinsp")
                v_in_gen_lines.append(
                    f"  {stp} = getelementptr inbounds [{{TOTAL_VIN}} x [{inst_per_blk} x i32]], "
                    f"ptr addrspace(3) @sh_vin, i32 0, i32 {slot}, i32 %inst_in_blk"
                )
                v_in_gen_lines.append(f"  store i32 {lval}, ptr addrspace(3) {stp}, align 4")
            total_vin_words += len(limbs)
        # Patch placeholder {TOTAL_VIN} now that total_vin_words is known
        v_in_gen_lines = [ln.replace("{TOTAL_VIN}", str(max(1, total_vin_words))) for ln in v_in_gen_lines]
        # Record per-cycle pin tape on leader warp while _bound_input_vals dominate SSA block
        tape_rec_lines, v_in_end_label = vir_adapter.emit_tape_record(next_ssa, start_label="v_in_gen")
        v_in_gen_lines.extend(tape_rec_lines)

        # All K warps load inputs from @sh_vin after bar.sync 0
        for port in in_ports:
            if port.name in clk_ports or port.name in rst_ports:
                continue
            off0, w = vin_port_offsets[port.name]
            n_limbs = (w + 31) // 32
            for li in range(n_limbs):
                cw = min(32, w - li * 32)
                lp = next_ssa("vinlp")
                lv = next_ssa("vinlv")
                shared_in_lines.append(
                    f"  {lp} = getelementptr inbounds [{max(1, total_vin_words)} x [{inst_per_blk} x i32]], "
                    f"ptr addrspace(3) @sh_vin, i32 0, i32 {off0 + li}, i32 %inst_in_blk"
                )
                shared_in_lines.append(f"  {lv} = load i32, ptr addrspace(3) {lp}, align 4")
                var_use = lv
                if cw < 32:
                    tr = next_ssa("vintr")
                    shared_in_lines.append(f"  {tr} = trunc i32 {lv} to i{cw}")
                    var_use = tr
                for bi in range(cw):
                    b = port.bits[li * 32 + bi]
                    if isinstance(b, int):
                        shared_in_bit_source[b] = (var_use, bi, cw)
    else:
        philox_blocks: dict[int, str] = {}
        in_chunk_idx = 0
        for port in in_ports:
            if port.name in clk_ports:
                continue
            if port.name in rst_ports:
                for i, b in enumerate(port.bits):
                    if isinstance(b, int):
                        shared_in_bit_source[b] = ("%in_reset_bit", i, 1)
                continue
            w = port.width
            if w <= 32:
                blk = in_chunk_idx >> 2
                lane = in_chunk_idx & 3
                if blk not in philox_blocks:
                    bv = next_ssa("phb")
                    shared_in_lines.append(
                        f"  {bv} = call fastcc {{ i32, i32, i32, i32 }} @rtljet_philox4x32_10x4(i32 %cyc, i32 {blk}, i32 %base_seed, i32 %inst_id)"
                    )
                    philox_blocks[blk] = bv
                mix = next_ssa("phw")
                shared_in_lines.append(
                    f"  {mix} = extractvalue {{ i32, i32, i32, i32 }} {philox_blocks[blk]}, {lane}"
                )
                in_chunk_idx += 1
                if w == 32:
                    for i, b in enumerate(port.bits):
                        if isinstance(b, int):
                            shared_in_bit_source[b] = (mix, i, 32)
                else:
                    tr = next_ssa("intr")
                    shared_in_lines.append(f"  {tr} = trunc i32 {mix} to i{w}")
                    for i, b in enumerate(port.bits):
                        if isinstance(b, int):
                            shared_in_bit_source[b] = (tr, i, w)
            else:
                for start in range(0, w, 32):
                    chunk_bits = port.bits[start : start + 32]
                    cw = len(chunk_bits)
                    blk = in_chunk_idx >> 2
                    lane = in_chunk_idx & 3
                    if blk not in philox_blocks:
                        bv = next_ssa("phb")
                        shared_in_lines.append(
                            f"  {bv} = call fastcc {{ i32, i32, i32, i32 }} @rtljet_philox4x32_10x4(i32 %cyc, i32 {blk}, i32 %base_seed, i32 %inst_id)"
                        )
                        philox_blocks[blk] = bv
                    mix = next_ssa("phw")
                    shared_in_lines.append(
                        f"  {mix} = extractvalue {{ i32, i32, i32, i32 }} {philox_blocks[blk]}, {lane}"
                    )
                    in_chunk_idx += 1
                    var_use = mix
                    if cw < 32:
                        tr = next_ssa("intr")
                        shared_in_lines.append(f"  {tr} = trunc i32 {mix} to i{cw}")
                        var_use = tr
                    for i, b in enumerate(chunk_bits):
                        if isinstance(b, int):
                            shared_in_bit_source[b] = (var_use, i, cw)

    # Bind $initstate outputs (cyc == 0) in shared_in_bit_source for all K warps
    if initstate_cells:
        init_st_v = next_ssa("initst")
        shared_in_lines.append(f"  {init_st_v} = icmp eq i32 %cyc, 0")
        for isc in initstate_cells:
            for b in isc.connections.get("Y", []):
                if isinstance(b, int):
                    shared_in_bit_source[b] = (init_st_v, 0, 1)

    # Precompute deterministic global output chunk index for non-cancellative weighted additive hash
    out_chunk_base: list[int] = []
    _oc = 0
    for op in out_ports:
        out_chunk_base.append(_oc)
        _oc += (op.width + 31) // 32
    formal_probe_slot: dict[int, int] = {}
    if vir_adapter is not None:
        for b in formal_probe_bits:
            formal_probe_slot[b] = _oc
            _oc += 1
    total_vout_words = _oc if vir_adapter is not None else 0

    # Emit each partition's basic block %part_p
    part_blocks: list[str] = []
    part_priv_next_vars: list[list[str]] = []
    total_replicated_combs = 0

    for p in range(k):
        lines: list[str] = [f"part_{p}:"]
        bit_source: dict[int, tuple[str, int, int]] = dict(shared_in_bit_source)

        # Collect local comb cone for partition p (union of its DFF cones + assigned output cones)
        local_comb_set: set[int] = set()
        needed_cut_slots: set[int] = set()
        for di in range(len(dff_cells)):
            if dff_part[di] == p:
                local_comb_set.update(dff_cones[di])
                for src in dff_dff_deps[di]:
                    if is_cut_dff[src]:
                        for b in dff_cells[src].connections["Q"]:
                            if isinstance(b, int) and b in cut_bit_loc:
                                needed_cut_slots.add(cut_bit_loc[b][0])
                if is_cut_dff[di]:
                    for b in dff_cells[di].connections["Q"]:
                        if isinstance(b, int) and b in cut_bit_loc:
                            needed_cut_slots.add(cut_bit_loc[b][0])
        for oi in range(len(out_ports)):
            if out_part[oi] == p:
                local_comb_set.update(out_cones[oi])
                for src in out_dff_deps[oi]:
                    if is_cut_dff[src]:
                        for b in dff_cells[src].connections["Q"]:
                            if isinstance(b, int) and b in cut_bit_loc:
                                needed_cut_slots.add(cut_bit_loc[b][0])

        if p == 0 and formal_probe_bits:
            local_comb_set.update(formal_probe_cone)
            for src in formal_probe_dff_deps:
                if is_cut_dff[src]:
                    for b in dff_cells[src].connections["Q"]:
                        if isinstance(b, int) and b in cut_bit_loc:
                            needed_cut_slots.add(cut_bit_loc[b][0])

        local_combs = sorted(local_comb_set)
        total_replicated_combs += len(local_combs)

        # Bind private DFF words to %priv_q_i PHIs
        for wi, pw in enumerate(part_priv_words[p]):
            for it in pw.items:
                q_bits = dff_cells[it.dff_idx].connections["Q"]
                for j in range(it.width):
                    b = q_bits[it.bit_start + j]
                    if isinstance(b, int):
                        bit_source[b] = (f"%priv_q_{wi}", it.offset + j, 32)

        # Load only needed cut words from @sh_cut[%cur_buf][gslot][%inst_in_blk]
        cut_slot_var: dict[int, str] = {}
        if total_cut_words > 0:
            for gslot in sorted(needed_cut_slots):
                ptr_v = next_ssa("cldp")
                val_v = next_ssa("cld")
                lines.append(
                    f"  {ptr_v} = getelementptr inbounds [2 x [{total_cut_words} x [{inst_per_blk} x i32]]], "
                    f"ptr addrspace(3) @sh_cut, i32 0, i32 %cur_buf, i32 {gslot}, i32 %inst_in_blk"
                )
                lines.append(f"  {val_v} = load i32, ptr addrspace(3) {ptr_v}, align 4")
                cut_slot_var[gslot] = val_v
            for b, (gslot, off) in cut_bit_loc.items():
                if gslot in cut_slot_var:
                    bit_source[b] = (cut_slot_var[gslot], off, 32)

        builder = WordIRBuilder(
            module_name=netlist.module_name,
            lines=lines,
            next_ssa=next_ssa,
            bit_source=bit_source,
        )
        bind_bits = builder.bind_bits
        assemble_bits = builder.assemble_bits
        resize_val = builder.resize_val
        mk_pol = builder.mk_pol

        # Pre-comb async-reset visibility for $adff/$adffe whose Q is referenced in this partition
        for di, dff in enumerate(dff_cells):
            if dff.cell_type not in ("$adff", "$adffe"):
                continue
            q_bits = dff.connections["Q"]
            if not any(isinstance(b, int) and b in bit_source for b in q_bits):
                continue
            w = len(q_bits)
            ar_c = mk_pol(
                assemble_bits(dff.connections["ARST"])[0],
                parse_param_int(dff.parameters.get("ARST_POLARITY", 1)),
            )
            ar_v = parse_param_int(dff.parameters.get("ARST_VALUE", 0)) & ((1 << w) - 1)
            q_raw = assemble_bits(q_bits)[0]
            qvis = next_ssa("aqvis")
            lines.append(f"  {qvis} = select i1 {ar_c}, i{w} {ar_v}, i{w} {q_raw}")
            bind_bits(q_bits, qvis, w)

        # Emit local combinational cells
        for ci in local_combs:
            builder.emit_comb_cell(comb_cells[ci], backend_label="warp-kway")

        def emit_word_update(word: _PackedWord, cur_word_var: str) -> str:
            if word.uniform_ctrl:
                d_word = "0"
                rst_word_val = 0
                for it in word.items:
                    c = dff_cells[it.dff_idx]
                    d_bits = c.connections["D"][it.bit_start : it.bit_start + it.width]
                    dv = resize_val(assemble_bits(d_bits), it.width, False)
                    ze = dv if it.width == 32 else next_ssa("pkze")
                    if it.width < 32:
                        lines.append(f"  {ze} = zext i{it.width} {dv} to i32")
                    shifted = ze
                    if it.offset > 0:
                        sh = next_ssa("pksh")
                        lines.append(f"  {sh} = shl i32 {ze}, {it.offset}")
                        shifted = sh
                    if d_word == "0":
                        d_word = shifted
                    else:
                        o = next_ssa("pkor")
                        lines.append(f"  {o} = or i32 {d_word}, {shifted}")
                        d_word = o
                    for rkey in ("SRST_VALUE", "ARST_VALUE"):
                        if rkey in c.parameters:
                            rfull = parse_param_int(c.parameters[rkey])
                            rslice = (rfull >> it.bit_start) & ((1 << it.width) - 1)
                            rst_word_val |= rslice << it.offset
                rep = dff_cells[word.items[0].dff_idx]
                nxt_w = d_word
                rt = rep.cell_type
                if rt in ("$dffe", "$sdffe", "$adffe"):
                    en_c = mk_pol(assemble_bits(rep.connections["EN"])[0], parse_param_int(rep.parameters.get("EN_POLARITY", 1)))
                    m = next_ssa("wen")
                    lines.append(f"  {m} = select i1 {en_c}, i32 {nxt_w}, i32 {cur_word_var}")
                    nxt_w = m
                if rt in ("$sdff", "$sdffe"):
                    sr_c = mk_pol(assemble_bits(rep.connections["SRST"])[0], parse_param_int(rep.parameters.get("SRST_POLARITY", 1)))
                    m = next_ssa("wsr")
                    lines.append(f"  {m} = select i1 {sr_c}, i32 {rst_word_val}, i32 {nxt_w}")
                    nxt_w = m
                elif rt in ("$adff", "$adffe"):
                    ar_c = mk_pol(assemble_bits(rep.connections["ARST"])[0], parse_param_int(rep.parameters.get("ARST_POLARITY", 1)))
                    m = next_ssa("war")
                    lines.append(f"  {m} = select i1 {ar_c}, i32 {rst_word_val}, i32 {nxt_w}")
                    nxt_w = m
                elif rt == "$sdffce":
                    sr_c = mk_pol(assemble_bits(rep.connections["SRST"])[0], parse_param_int(rep.parameters.get("SRST_POLARITY", 1)))
                    m1 = next_ssa("wsrce1")
                    lines.append(f"  {m1} = select i1 {sr_c}, i32 {rst_word_val}, i32 {nxt_w}")
                    en_c = mk_pol(assemble_bits(rep.connections["EN"])[0], parse_param_int(rep.parameters.get("EN_POLARITY", 1)))
                    m2 = next_ssa("wsrce2")
                    lines.append(f"  {m2} = select i1 {en_c}, i32 {m1}, i32 {cur_word_var}")
                    nxt_w = m2
                return nxt_w

            acc = "0"
            for it in word.items:
                c = dff_cells[it.dff_idx]
                w = it.width
                d_bits = c.connections["D"][it.bit_start : it.bit_start + w]
                nxt = resize_val(assemble_bits(d_bits), w, False)
                ct = c.cell_type

                def _cur_q() -> str:
                    cq = cur_word_var
                    if it.offset > 0:
                        sh = next_ssa("pqsh")
                        lines.append(f"  {sh} = lshr i32 {cq}, {it.offset}")
                        cq = sh
                    if w < 32:
                        tr = next_ssa("pqtr")
                        lines.append(f"  {tr} = trunc i32 {cq} to i{w}")
                        cq = tr
                    return cq

                if ct in ("$dffe", "$sdffe", "$adffe"):
                    en_c = mk_pol(assemble_bits(c.connections["EN"])[0], parse_param_int(c.parameters.get("EN_POLARITY", 1)))
                    m = next_ssa("enm")
                    lines.append(f"  {m} = select i1 {en_c}, i{w} {nxt}, i{w} {_cur_q()}")
                    nxt = m
                if ct in ("$sdff", "$sdffe"):
                    sr_c = mk_pol(assemble_bits(c.connections["SRST"])[0], parse_param_int(c.parameters.get("SRST_POLARITY", 1)))
                    sr_v = (parse_param_int(c.parameters.get("SRST_VALUE", 0)) >> it.bit_start) & ((1 << w) - 1)
                    m = next_ssa("srm")
                    lines.append(f"  {m} = select i1 {sr_c}, i{w} {sr_v}, i{w} {nxt}")
                    nxt = m
                elif ct in ("$adff", "$adffe"):
                    ar_c = mk_pol(assemble_bits(c.connections["ARST"])[0], parse_param_int(c.parameters.get("ARST_POLARITY", 1)))
                    ar_v = (parse_param_int(c.parameters.get("ARST_VALUE", 0)) >> it.bit_start) & ((1 << w) - 1)
                    m = next_ssa("arm")
                    lines.append(f"  {m} = select i1 {ar_c}, i{w} {ar_v}, i{w} {nxt}")
                    nxt = m
                elif ct == "$sdffce":
                    sr_c = mk_pol(assemble_bits(c.connections["SRST"])[0], parse_param_int(c.parameters.get("SRST_POLARITY", 1)))
                    sr_v = (parse_param_int(c.parameters.get("SRST_VALUE", 0)) >> it.bit_start) & ((1 << w) - 1)
                    m1 = next_ssa("srce1")
                    lines.append(f"  {m1} = select i1 {sr_c}, i{w} {sr_v}, i{w} {nxt}")
                    en_c = mk_pol(assemble_bits(c.connections["EN"])[0], parse_param_int(c.parameters.get("EN_POLARITY", 1)))
                    m2 = next_ssa("srce2")
                    lines.append(f"  {m2} = select i1 {en_c}, i{w} {m1}, i{w} {_cur_q()}")
                    nxt = m2

                ze = nxt if w == 32 else next_ssa("pkze")
                if w < 32:
                    lines.append(f"  {ze} = zext i{w} {nxt} to i32")
                shifted = ze
                if it.offset > 0:
                    sh = next_ssa("pksh")
                    lines.append(f"  {sh} = shl i32 {ze}, {it.offset}")
                    shifted = sh
                if acc == "0":
                    acc = shifted
                else:
                    o = next_ssa("pkor")
                    lines.append(f"  {o} = or i32 {acc}, {shifted}")
                    acc = o
            return acc

        # Fold assigned output ports via full-avalanche per-chunk hash before additive sum
        out_acc = "0"
        for oi, op in enumerate(out_ports):
            if out_part[oi] != p:
                continue
            base_ci = out_chunk_base[oi]
            for local_ci, start in enumerate(range(0, op.width, 32)):
                chunk = op.bits[start : start + 32]
                w32 = resize_val(assemble_bits(chunk), 32, False)
                g_ci = base_ci + local_ci
                weight = (((g_ci + 1) * 2654435761) | 1) & 0xFFFFFFFF
                wx = next_ssa("owx")
                wm1 = next_ssa("owm1")
                ws1 = next_ssa("ows1")
                wx1 = next_ssa("owx1")
                wm2 = next_ssa("owm2")
                ws2 = next_ssa("ows2")
                wm = next_ssa("owh")
                lines.append(f"  {wx} = xor i32 {w32}, {weight}")
                lines.append(f"  {wm1} = mul i32 {wx}, 2246822507")
                lines.append(f"  {ws1} = lshr i32 {wm1}, 13")
                lines.append(f"  {wx1} = xor i32 {wm1}, {ws1}")
                lines.append(f"  {wm2} = mul i32 {wx1}, 3266489909")
                lines.append(f"  {ws2} = lshr i32 {wm2}, 16")
                lines.append(f"  {wm} = xor i32 {wm2}, {ws2}")
                if vir_adapter is not None:
                    vop = next_ssa("vostp")
                    lines.append(
                        f"  {vop} = getelementptr inbounds [{max(1, total_vout_words)} x [{inst_per_blk} x i32]], "
                        f"ptr addrspace(3) @sh_vout, i32 0, i32 {g_ci}, i32 %inst_in_blk"
                    )
                    lines.append(f"  store i32 {w32}, ptr addrspace(3) {vop}, align 4")
                if out_acc == "0":
                    out_acc = wm
                else:
                    av = next_ssa("oa")
                    lines.append(f"  {av} = add i32 {out_acc}, {wm}")
                    out_acc = av

        if p == 0 and vir_adapter is not None and formal_probe_bits:
            for pb in formal_probe_bits:
                pslot = formal_probe_slot[pb]
                pv32 = resize_val(assemble_bits([pb]), 32, False)
                fop = next_ssa("fostp")
                lines.append(
                    f"  {fop} = getelementptr inbounds [{max(1, total_vout_words)} x [{inst_per_blk} x i32]], "
                    f"ptr addrspace(3) @sh_vout, i32 0, i32 {pslot}, i32 %inst_in_blk"
                )
                lines.append(f"  store i32 {pv32}, ptr addrspace(3) {fop}, align 4")

        sig_p = next_ssa("sigstp")
        lines.append(
            f"  {sig_p} = getelementptr inbounds [2 x [{k} x [{inst_per_blk} x i32]]], "
            f"ptr addrspace(3) @sh_sig, i32 0, i32 %cur_buf, i32 {p}, i32 %inst_in_blk"
        )
        lines.append(f"  store i32 {out_acc}, ptr addrspace(3) {sig_p}, align 4")

        # Update cut words and store directly to @sh_cut[%nxt_buf][gslot][%inst_in_blk]
        for local_wi, cw in enumerate(part_cut_words[p]):
            gslot = global_cut_slot[p][local_wi]
            cur_v = cut_slot_var.get(gslot, "0")
            nxt_v = emit_word_update(cw, cur_v)
            stp = next_ssa("cstp")
            lines.append(
                f"  {stp} = getelementptr inbounds [2 x [{total_cut_words} x [{inst_per_blk} x i32]]], "
                f"ptr addrspace(3) @sh_cut, i32 0, i32 %nxt_buf, i32 {gslot}, i32 %inst_in_blk"
            )
            lines.append(f"  store i32 {nxt_v}, ptr addrspace(3) {stp}, align 4")

        # Update private words
        priv_nexts: list[str] = []
        for wi, pw in enumerate(part_priv_words[p]):
            priv_nexts.append(emit_word_update(pw, f"%priv_q_{wi}"))
        while len(priv_nexts) < max_priv_words:
            priv_nexts.append("0")
        part_priv_next_vars.append(priv_nexts)

        lines.append("  br label %exchange")
        part_blocks.append("\n".join(lines))

    # Build Shared Memory globals + init + exchange (double-buffered @sh_sig & @sh_cut)
    smem_globals: list[str] = [
        f"@sh_sig = internal addrspace(3) global [2 x [{k} x [{inst_per_blk} x i32]]] undef, align 4"
    ]
    total_shmem_bytes = 2 * k * inst_per_blk * 4
    ext_ir_block = ""
    if vir_adapter is not None:
        smem_globals.append(
            f"@sh_vin = internal addrspace(3) global [{max(1, total_vin_words)} x [{inst_per_blk} x i32]] undef, align 4"
        )
        smem_globals.append(
            f"@sh_vout = internal addrspace(3) global [{max(1, total_vout_words)} x [{inst_per_blk} x i32]] undef, align 4"
        )
        total_shmem_bytes += (max(1, total_vin_words) + max(1, total_vout_words)) * inst_per_blk * 4
        extra_smem, ext_ir_block = vir_adapter.emit_globals()
        smem_globals.extend(extra_smem)
        total_shmem_bytes += vir_adapter.shmem_bytes
    init_lines: list[str] = []
    if total_cut_words > 0:
        smem_globals.append(
            f"@sh_cut = internal addrspace(3) global [2 x [{total_cut_words} x [{inst_per_blk} x i32]]] undef, align 4"
        )
        total_shmem_bytes += 2 * total_cut_words * inst_per_blk * 4
    if total_shmem_bytes > MAX_STATIC_SMEM_BYTES:
        raise ValueError(
            f"warp-kway K={k} static shared memory ({total_shmem_bytes} B for "
            f"cut_words={total_cut_words}, block_size={resolved_bs}) exceeds CUDA 48 KB limit "
            f"({MAX_STATIC_SMEM_BYTES} B); lower block_size or use mode='word'"
        )
    # Compute explicit initial values for cut words and private words
    def _word_init_val(word: _PackedWord) -> int:
        iv = 0
        for it in word.items:
            full_iv = netlist.dff_init_value(dff_cells[it.dff_idx])
            sl = (full_iv >> it.bit_start) & ((1 << it.width) - 1)
            iv |= sl << it.offset
        return iv & 0xFFFFFFFF

    cut_init_vals: list[int] = [0] * total_cut_words
    for p in range(k):
        for local_wi, cw in enumerate(part_cut_words[p]):
            cut_init_vals[global_cut_slot[p][local_wi]] = _word_init_val(cw)

    priv_init_exprs: list[str] = []
    for wi in range(max_priv_words):
        pvals = [
            _word_init_val(part_priv_words[p][wi]) if wi < len(part_priv_words[p]) else 0
            for p in range(k)
        ]
        if all(v == 0 for v in pvals):
            priv_init_exprs.append("0")
        else:
            cur = str(pvals[0])
            for p in range(1, k):
                if pvals[p] != pvals[0]:
                    cmp_p = f"%pinit_c_{wi}_{p}"
                    sel_p = f"%pinit_v_{wi}_{p}"
                    init_lines.append(f"  {cmp_p} = icmp eq i32 %part_id, {p}")
                    init_lines.append(f"  {sel_p} = select i1 {cmp_p}, i32 {pvals[p]}, i32 {cur}")
                    cur = sel_p
            priv_init_exprs.append(cur)

    if total_cut_words > 0:
        # Initialize buffer 0 across all cut slots with explicit DFF init values (0 if unspecified)
        init_lines.append("  %is_p0_init = icmp eq i32 %part_id, 0")
        init_lines.append("  br i1 %is_p0_init, label %init_zero_cut, label %init_sync")
        init_lines.append("init_zero_cut:")
        for gs in range(total_cut_words):
            init_lines.append(
                f"  %izp_{gs} = getelementptr inbounds [2 x [{total_cut_words} x [{inst_per_blk} x i32]]], "
                f"ptr addrspace(3) @sh_cut, i32 0, i32 0, i32 {gs}, i32 %inst_in_blk"
            )
            init_lines.append(f"  store i32 {cut_init_vals[gs]}, ptr addrspace(3) %izp_{gs}, align 4")
        init_lines.append("  br label %init_sync")
        init_lines.append("init_sync:")
        init_lines.append("  call void @llvm.nvvm.barrier0()")
        init_pred = "init_sync"
    else:
        init_pred = "init"

    loop_priv_phis = [
        f"  %priv_q_{wi} = phi i32 [ {priv_init_exprs[wi]}, %{init_pred} ], [ %priv_next_{wi}, %exchange ]"
        for wi in range(max_priv_words)
    ]
    exch_priv_phis = []
    for wi in range(max_priv_words):
        incoming = ", ".join(f"[ {part_priv_next_vars[p][wi]}, %part_{p} ]" for p in range(k))
        exch_priv_phis.append(f"  %priv_next_{wi} = phi i32 {incoming}")

    exch_sig_lines: list[str] = ["  call void @llvm.nvvm.barrier0()"]
    acc_sum = "0"
    for q in range(k):
        exch_sig_lines.append(
            f"  %srdp_{q} = getelementptr inbounds [2 x [{k} x [{inst_per_blk} x i32]]], "
            f"ptr addrspace(3) @sh_sig, i32 0, i32 %cur_buf, i32 {q}, i32 %inst_in_blk"
        )
        exch_sig_lines.append(f"  %srd_{q} = load i32, ptr addrspace(3) %srdp_{q}, align 4")
        if q == 0:
            acc_sum = f"%srd_{q}"
        else:
            exch_sig_lines.append(f"  %sa_{q} = add i32 {acc_sum}, %srd_{q}")
            acc_sum = f"%sa_{q}"
    exch_sig_lines.append("  %sig_sl = shl i32 %sig, 5")
    exch_sig_lines.append("  %sig_sr = lshr i32 %sig, 27")
    exch_sig_lines.append("  %sig_rot = or i32 %sig_sl, %sig_sr")
    exch_sig_lines.append(f"  %sig_x = xor i32 %sig_rot, {acc_sum}")
    exch_sig_lines.append(f"  %sig_m = mul i32 %sig_x, {SIG_MULT}")
    exch_sig_lines.append("  %sig_sh = lshr i32 %sig_m, 15")
    exch_sig_lines.append("  %sig_f = xor i32 %sig_m, %sig_sh")
    exch_sig_lines.append("  %sig_next = select i1 %is_active, i32 %sig_f, i32 %sig")

    # Leader warp (part_0) post-comb verification hooks (RefModel, Compare, Assertion, Coverage, Metrics, Tape)
    v_post_block = ""
    verify_loop_phis: list[str] = []
    verify_done_block = ""
    entry_allocas = ""
    entry_pre_bounds = ""
    v_init_lines: list[str] = []
    v_in_sync_phis: list[str] = []
    exch_end_label = "exchange"

    if vir_adapter is not None:
        # Promote driver runtime SSA values from %v_in_gen to %v_in_sync BEFORE emit_post_comb so they dominate %v_post
        for rt in vir_adapter._drv_rt:
            w = rt.ir.width
            for attr, ty, zval in (
                ("cur_valid", "i1", "false"),
                ("cur_data", f"i{w}", "0"),
                ("cur_last", "i1", "false"),
                ("cur_first", "i1", "false"),
                ("cur_idx", "i32", "0"),
            ):
                orig = getattr(rt, attr)
                merged = next_ssa("vinm")
                v_in_sync_phis.append(f"  {merged} = phi {ty} [ {orig}, %{v_in_end_label} ], [ {zval}, %loop ]")
                setattr(rt, attr, merged)
        entry_allocas = "\n".join(vir_adapter.emit_entry_allocas())
        entry_pre_bounds = "\n".join(vir_adapter.emit_entry_pre_bounds())
        v_init_lines = vir_adapter.emit_init()
        vpost_lines: list[str] = ["v_post:"]
        # Reconstruct any port (input from @sh_vin, output from @sh_vout) for part_0
        out_port_off = {op.name: (out_chunk_base[oi], op.width) for oi, op in enumerate(out_ports)}

        def _leader_assemble(bits: list[int | str]) -> tuple[str, int]:
            if len(bits) == 1 and not isinstance(bits[0], int):
                return ("1" if bits[0] == "1" else "0", 1)
            if len(bits) == 1 and isinstance(bits[0], int) and bits[0] in formal_probe_slot:
                pslot = formal_probe_slot[bits[0]]
                fp = next_ssa("vfpl")
                fv = next_ssa("vfpv")
                ftr = next_ssa("vfptr")
                vpost_lines.append(
                    f"  {fp} = getelementptr inbounds [{max(1, total_vout_words)} x [{inst_per_blk} x i32]], "
                    f"ptr addrspace(3) @sh_vout, i32 0, i32 {pslot}, i32 %inst_in_blk"
                )
                vpost_lines.append(f"  {fv} = load i32, ptr addrspace(3) {fp}, align 4")
                vpost_lines.append(f"  {ftr} = trunc i32 {fv} to i1")
                return (ftr, 1)
            for port in in_ports:
                if port.bits == bits:
                    if port.name in rst_ports:
                        return ("%in_reset_bit", 1)
                    off0, w = vin_port_offsets[port.name]
                    n_l = (w + 31) // 32
                    acc = "0"
                    for li in range(n_l):
                        cw = min(32, w - li * 32)
                        lp = next_ssa("vpil")
                        lv = next_ssa("vpiv")
                        vpost_lines.append(
                            f"  {lp} = getelementptr inbounds [{max(1, total_vin_words)} x [{inst_per_blk} x i32]], "
                            f"ptr addrspace(3) @sh_vin, i32 0, i32 {off0 + li}, i32 %inst_in_blk"
                        )
                        vpost_lines.append(f"  {lv} = load i32, ptr addrspace(3) {lp}, align 4")
                        cur = lv
                        if w < 32:
                            tr = next_ssa("vpitr")
                            vpost_lines.append(f"  {tr} = trunc i32 {lv} to i{w}")
                            return (tr, w)
                        if w == 32:
                            return (lv, 32)
                        if cw < 32:
                            m = (1 << cw) - 1
                            pm = next_ssa("vpim")
                            vpost_lines.append(f"  {pm} = and i32 {cur}, {m}")
                            cur = pm
                        ze = next_ssa("vpiz")
                        vpost_lines.append(f"  {ze} = zext i32 {cur} to i{w}")
                        if li > 0:
                            sh = next_ssa("vpis")
                            vpost_lines.append(f"  {sh} = shl i{w} {ze}, {li * 32}")
                            ze = sh
                        if acc == "0":
                            acc = ze
                        else:
                            oo = next_ssa("vpio")
                            vpost_lines.append(f"  {oo} = or i{w} {acc}, {ze}")
                            acc = oo
                    return (acc, w)
            for op in out_ports:
                if op.bits == bits:
                    off0, w = out_port_off[op.name]
                    n_l = (w + 31) // 32
                    acc = "0"
                    for li in range(n_l):
                        cw = min(32, w - li * 32)
                        lp = next_ssa("vpol")
                        lv = next_ssa("vpov")
                        vpost_lines.append(
                            f"  {lp} = getelementptr inbounds [{max(1, total_vout_words)} x [{inst_per_blk} x i32]], "
                            f"ptr addrspace(3) @sh_vout, i32 0, i32 {off0 + li}, i32 %inst_in_blk"
                        )
                        vpost_lines.append(f"  {lv} = load i32, ptr addrspace(3) {lp}, align 4")
                        cur = lv
                        if w < 32:
                            tr = next_ssa("vpotr")
                            vpost_lines.append(f"  {tr} = trunc i32 {lv} to i{w}")
                            return (tr, w)
                        if w == 32:
                            return (lv, 32)
                        if cw < 32:
                            m = (1 << cw) - 1
                            pm = next_ssa("vpom")
                            vpost_lines.append(f"  {pm} = and i32 {cur}, {m}")
                            cur = pm
                        ze = next_ssa("vpoz")
                        vpost_lines.append(f"  {ze} = zext i32 {cur} to i{w}")
                        if li > 0:
                            sh = next_ssa("vpos")
                            vpost_lines.append(f"  {sh} = shl i{w} {ze}, {li * 32}")
                            ze = sh
                        if acc == "0":
                            acc = ze
                        else:
                            oo = next_ssa("vpoo")
                            vpost_lines.append(f"  {oo} = or i{w} {acc}, {ze}")
                            acc = oo
                    return (acc, w)
            raise ValueError("Leader warp assemble_bits called on non-port bit list")

        def _leader_resize(val: tuple[str, int], target_w: int, signed: bool = False) -> str:
            var, w = val
            if w == target_w:
                return var
            r = next_ssa("vprs")
            op = ("sext" if signed else "zext") if w < target_w else "trunc"
            vpost_lines.append(f"  {r} = {op} i{w} {var} to i{target_w}")
            return r

        # Evaluate post-comb verification hooks on leader warp (input tape already recorded in v_in_gen)
        post_ir, post_end = vir_adapter.emit_post_comb(
            netlist, _leader_assemble, _leader_resize, next_ssa, start_label="v_post"
        )
        vpost_lines.extend(post_ir)
        # Tape recording already emitted in v_in_gen where _bound_input_vals dominate.
        vpost_lines.append("  br label %v_post_merge")
        vpost_lines.append("v_post_merge:")
        # Merge all verify state PHIs across [ %next, %post_end ] and [ 0, %exchange ]
        raw_phis = vir_adapter.emit_loop_phis("v_post_merge")
        merge_phis: list[str] = []
        fixed_loop_phis: list[str] = []
        for phi_ln in raw_phis:
            # Parse: "  %name = phi <ty> [ <init>, %init ], [ <nxt>, %v_post_merge ]"
            lhs, rhs = phi_ln.strip().split(" = phi ", 1)
            ty_and_rest = rhs.split(" [ ", 1)
            ty = ty_and_rest[0].strip()
            init_part, nxt_part = ty_and_rest[1].split(" ], [ ")
            init_v = init_part.split(",")[0].strip()
            nxt_v = nxt_part.split(",")[0].strip()
            mname = f"{lhs}_m"
            merge_phis.append(f"  {mname} = phi {ty} [ {nxt_v}, %{post_end} ], [ {init_v}, %exchange ]")
            fixed_loop_phis.append(f"  {lhs} = phi {ty} [ {init_v}, %{init_pred} ], [ {mname}, %v_post_merge ]")
        vpost_lines.extend(merge_phis)
        v_post_block = "\n".join(vpost_lines)
        verify_loop_phis = fixed_loop_phis
        exch_end_label = "v_post_merge"

        # Rewrite done_tail to read merged _m names from %v_post_merge!
        done_lines = vir_adapter.emit_done()
        # Map final next SSA names -> merged _m names (SSA tokens only, exact token-boundary regex)
        repl_map: dict[str, str] = {}
        for phi_ln in raw_phis:
            lhs, rhs = phi_ln.strip().split(" = phi ", 1)
            nxt_v = rhs.split(" ], [ ")[1].split(",")[0].strip()
            if nxt_v.startswith("%"):
                repl_map[nxt_v] = f"{lhs}_m"
        rewritten_done: list[str] = [
            re.sub(r"%[A-Za-z0-9_.$]+", lambda m: repl_map.get(m.group(0), m.group(0)), dl)
            for dl in done_lines
        ]
        verify_done_block = "\n".join(rewritten_done)

    switch_cases = "\n".join(f"    i32 {p}, label %part_{p}" for p in range(k))
    reset_bit_line = (
        "  %in_reset_bit = or i1 %is_active, 0"
        if rst_low
        else "  %in_reset_bit = xor i1 %is_active, 1"
    )

    extra_params = (
        ",\n    ptr addrspace(1) %fail_rec,\n    ptr addrspace(1) %cov_counts,"
        "\n    i32 %inst_offset,\n    i32 %tape_inst_id,\n    ptr addrspace(1) %tape_out,"
        "\n    ptr addrspace(1) %chan_thresh,\n    ptr addrspace(1) %metric_counts"
        if vir_adapter is not None
        else ""
    )
    if vir_adapter is not None:
        v_loop_in_block = (
            "  %is_p0_in = icmp eq i32 %part_id, 0\n"
            "  br i1 %is_p0_in, label %v_in_gen, label %v_in_sync\n"
            "v_in_gen:\n"
            + "\n".join(v_in_gen_lines)
            + "\n  br label %v_in_sync\n"
            "v_in_sync:\n"
            + ("\n".join(v_in_sync_phis) + "\n" if v_in_sync_phis else "")
            + "  call void @llvm.nvvm.barrier0()\n"
            + "\n".join(shared_in_lines)
        )
        exch_tail = (
            "  %is_p0_post = icmp eq i32 %part_id, 0\n"
            "  br i1 %is_p0_post, label %v_post, label %v_post_merge\n"
            + v_post_block
            + "\n  %cyc_next = add i32 %cyc, 1\n"
            "  %cont = icmp ult i32 %cyc_next, %total_cyc\n"
            "  br i1 %cont, label %loop, label %done"
        )
        # Update loop PHIs to reference %v_post_merge instead of %exchange
        loop_priv_phis = [ln.replace("%exchange", "%v_post_merge") for ln in loop_priv_phis]
        store_out_tail = verify_done_block
        oob_done_lbl = "oob_done" if vir_adapter.needs_block_barrier else "exit"
    else:
        v_loop_in_block = "\n".join(shared_in_lines)
        exch_tail = (
            "  %cyc_next = add i32 %cyc, 1\n"
            "  %cont = icmp ult i32 %cyc_next, %total_cyc\n"
            "  br i1 %cont, label %loop, label %done"
        )
        store_out_tail = "  br label %exit"
        oob_done_lbl = "exit"

    if vir_adapter is not None:
        gid_calc_lines = (
            f"  %blk_inst_off = mul i32 %bid, {inst_per_blk}\n"
            "  %local_inst_id = add i32 %blk_inst_off, %inst_in_blk\n"
            "  %inst_id = add i32 %local_inst_id, %inst_offset\n"
            "  %gid = or i32 %inst_id, 0"
        )
        out_sig_idx_var = "%local_inst_id"
    else:
        gid_calc_lines = (
            f"  %blk_inst_off = mul i32 %bid, {inst_per_blk}\n"
            "  %inst_id = add i32 %blk_inst_off, %inst_in_blk\n"
            "  %gid = or i32 %inst_id, 0"
        )
        out_sig_idx_var = "%inst_id"

    vir_tag = f" default_undriven={verification_ir.default_undriven}" if verification_ir is not None else ""
    ll = f"""; RTLJet Inter-Warp K={k}-Way NVPTX64 Kernel (0% SIMT divergence)
; Module: {netlist.module_name} | comb={len(comb_cells)} (repl={total_replicated_combs}) dffs={len(dff_cells)} cut_words={total_cut_words} max_priv={max_priv_words} shmem={total_shmem_bytes}B{vir_tag}
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

{chr(10).join(smem_globals)}

{ext_ir_block}

{emit_philox_llvm_helper()}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone
declare void @llvm.nvvm.barrier0() convergent nounwind
declare i32 @llvm.ctpop.i32(i32) nounwind readnone
declare i64 @llvm.ctpop.i64(i64) nounwind readnone

define ptx_kernel void @{kernel_name}(
    i32 %num_instances,
    i32 %num_cycles,
    i32 %base_seed,
    ptr addrspace(1) %out_sig{extra_params}
) nounwind {{
entry:
{entry_allocas}
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %warp_id = lshr i32 %tid, 5
  %lane_id = and i32 %tid, 31
  %grp_in_blk = lshr i32 %warp_id, {log2k}
  %part_id = and i32 %warp_id, {k - 1}
  %grp_sh = shl i32 %grp_in_blk, 5
  %inst_in_blk = or i32 %grp_sh, %lane_id
{gid_calc_lines}
{entry_pre_bounds}
  br label %init

init:
  %seed0 = xor i32 %inst_id, %base_seed
  %total_cyc = add i32 %num_cycles, {reset_cycles}
{chr(10).join(v_init_lines)}
{chr(10).join(init_lines)}
  br label %loop

loop:
  %cyc = phi i32 [ 0, %{init_pred} ], [ %cyc_next, %{exch_end_label} ]
  %sig = phi i32 [ {SIG_INIT}, %{init_pred} ], [ %sig_next, %{exch_end_label} ]
{chr(10).join(loop_priv_phis)}
{chr(10).join(verify_loop_phis)}

  %is_active = icmp uge i32 %cyc, {reset_cycles}
{reset_bit_line}
  %cur_buf = and i32 %cyc, 1
  %nxt_buf = xor i32 %cur_buf, 1
{v_loop_in_block}

  switch i32 %part_id, label %part_0 [
{switch_cases}
  ]

{chr(10).join(part_blocks)}

exchange:
{chr(10).join(exch_priv_phis)}
{chr(10).join(exch_sig_lines)}
{exch_tail}

done:
  %is_p0 = icmp eq i32 %part_id, 0
  %in_bounds = icmp ult i32 %inst_id, %num_instances
  %do_store = and i1 %is_p0, %in_bounds
  br i1 %do_store, label %store_out, label %{oob_done_lbl}

store_out:
  %inst64 = zext i32 {out_sig_idx_var} to i64
  %p_sig = getelementptr inbounds i32, ptr addrspace(1) %out_sig, i64 %inst64
  store i32 %sig_next, ptr addrspace(1) %p_sig, align 4
{store_out_tail}

exit:
  ret void
}}
"""

    ff_bits = sum(len(d.connections["Q"]) for d in dff_cells)
    emit_res = EmitResult(
        llvm_ir=ll,
        mode="warp-kway",
        kernel_name=kernel_name,
        comb_cells=len(comb_cells),
        dff_cells=len(dff_cells),
        ff_bits=ff_bits,
        lop3_count=0,
        pack_words=max_priv_words,
        uniform_pack_words=total_cut_words,
        mem_cells=0,
        shmem_bytes=total_shmem_bytes,
        clock_port=clk_name,
        reset_port=rst_name,
        reset_active_low=rst_low,
        clock_aliases=dict(netlist.clock_aliases),
        reset_aliases=dict(netlist.reset_aliases),
    )
    meta = {
        "kway": k,
        "block_size": resolved_bs,
        "inst_per_blk": inst_per_blk,
        "cut_words": total_cut_words,
        "max_priv_words": max_priv_words,
    }
    return emit_res, meta
