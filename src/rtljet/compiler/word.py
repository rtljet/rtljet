"""Word-level LLVM NVPTX64 backend (packed DFFs, shared-memory RAM, and cold-state offload)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from rtljet.compiler.bitsliced import EmitResult
from rtljet.compiler.capabilities import (
    CUDA_STATIC_SMEM_LIMIT_BYTES,
    plan_mem_v2_storage,
)
from rtljet.compiler.lowering import WordIRBuilder
from rtljet.compiler.lowering import dff_ctrl_key as _dff_ctrl_key
from rtljet.compiler.prng import SIG_INIT, SIG_MULT, emit_philox_llvm_helper
from rtljet.compiler.stimulus import (
    MID_RESET_STREAM_KEY,
    RAND_INIT_C0,
    InputConstraint,
    emit_constrained_word_llvm,
)
from rtljet.frontend.netlist import (
    WORD_DFF_TYPES,
    AsyncMemReadNode,
    CellInfo,
    Netlist,
    mem_port_bit,
    parse_mem_init_bytes,
    parse_param_int,
)

if TYPE_CHECKING:
    from rtljet.verify.ir import VerificationIR



@dataclass
class _PackItem:
    dff_idx: int
    width: int
    offset: int


@dataclass
class _PackWord:
    used_bits: int
    ctrl_key: str
    uniform_ctrl: bool
    items: list[_PackItem]


@dataclass
class _DffPlacement:
    packed: bool
    width: int
    word_idx: int = -1
    offset: int = 0


def emit_word_ir(
    netlist: Netlist,
    *,
    enable_pack: bool = True,
    enable_shmem: bool = True,
    smem_dff_slots: int | None = None,
    opt5a: bool = True,
    block_size: int = 128,
    clock_port: str | None = None,
    reset_port: str | None = None,
    reset_active_low: bool | None = None,
    reset_cycles: int = 2,
    kernel_name: str = "rtljet_sim_batch",
    verification_ir: VerificationIR | None = None,
    input_constraints: Mapping[str, InputConstraint] | None = None,
    mid_reset_prob: float = 0.0,
    random_init: bool = False,
    line_probes: Sequence[Any] = (),
    deadline: float | None = None,
) -> EmitResult:
    """Emit a word-level NVPTX64 LLVM IR kernel."""
    if netlist.mem_cells and not enable_shmem:
        raise ValueError(
            f"Design has {len(netlist.mem_cells)} memory cell(s) ($mem_v2), which require enable_shmem=True"
        )
    netlist.validate_synchronous_semantics(
        clock_override=clock_port,
        reset_override=reset_port,
        allow_rtl_formal=(verification_ir is not None),
    )

    clk_name, rst_name, rst_low = netlist.detect_clock_and_reset(
        clock_override=clock_port,
        reset_override=reset_port,
        reset_active_low_override=reset_active_low,
    )
    if mid_reset_prob > 0.0 and rst_name is None:
        raise ValueError(
            f"RTLJ_RESET_PIN_REQUIRED: mid_reset_prob={mid_reset_prob} requires a DUT reset pin, "
            "but no reset port was detected on the design."
        )
    topo_nodes = netlist.topo_sort_comb_with_async_mem()
    topo_comb = [n for n in topo_nodes if isinstance(n, CellInfo)]
    dff_cells = netlist.dff_cells
    mem_cells = netlist.mem_cells

    # === Grouped Narrow DFF Bit-Packing ===
    pack_words: list[_PackWord] = []
    dff_placement: list[_DffPlacement] = [
        _DffPlacement(packed=False, width=len(d.connections["Q"])) for d in dff_cells
    ]
    if enable_pack:
        narrow: list[tuple[int, int, str]] = []
        for idx, d in enumerate(dff_cells):
            w = len(d.connections["Q"])
            if w < 32:
                narrow.append((idx, w, _dff_ctrl_key(d, include_clock=bool(netlist.clocks))))
        group_bits: dict[str, int] = {}
        for _, w, ck in narrow:
            group_bits[ck] = group_bits.get(ck, 0) + w
        narrow.sort(key=lambda x: (-group_bits[x[2]], x[2], -x[1]))

        merge_limit = 32 if opt5a else 16
        for idx, w, ck in narrow:
            placed = False
            for wi, pw in enumerate(pack_words):
                if pw.uniform_ctrl and pw.ctrl_key == ck and pw.used_bits + w <= 32:
                    off = pw.used_bits
                    pw.used_bits += w
                    pw.items.append(_PackItem(idx, w, off))
                    dff_placement[idx] = _DffPlacement(True, w, wi, off)
                    placed = True
                    break
            if not placed:
                for wi, pw in enumerate(pack_words):
                    if pw.used_bits + w <= 32 and pw.used_bits < merge_limit:
                        off = pw.used_bits
                        pw.used_bits += w
                        if pw.ctrl_key != ck:
                            pw.uniform_ctrl = False
                        pw.items.append(_PackItem(idx, w, off))
                        dff_placement[idx] = _DffPlacement(True, w, wi, off)
                        placed = True
                        break
            if not placed:
                wi = len(pack_words)
                pack_words.append(_PackWord(w, ck, True, [_PackItem(idx, w, 0)]))
                dff_placement[idx] = _DffPlacement(True, w, wi, 0)

    ssa_idx = 0

    def next_ssa(prefix: str = "v") -> str:
        nonlocal ssa_idx
        name = f"%{prefix}_{ssa_idx}"
        ssa_idx += 1
        return name

    body_lines: list[str] = []
    bit_source: dict[int, tuple[str, int, int]] = {}  # net_id -> (var, bit_offset, var_width)
    builder = WordIRBuilder(
        module_name=netlist.module_name,
        lines=body_lines,
        next_ssa=next_ssa,
        bit_source=bit_source,
    )
    bind_bits = builder.bind_bits
    assemble_bits = builder.assemble_bits
    resize_val = builder.resize_val

    # Validate verification_ir up front
    clk_ports = netlist.all_clock_port_names(clk_name)
    rst_ports = netlist.all_reset_port_names(rst_name)

    # Multi-clock per-domain clock-enable predicates (%clk_en_{d} = (cyc % div) == phase; None when div == 1)
    clk_en_lines: list[str] = []
    clk_bit_to_en: dict[int, str | None] = {}
    if netlist.clocks:
        for d_idx, (cname, (cdiv, cphase)) in enumerate(sorted(netlist.clocks.items())):
            cbit = netlist.ports[cname].bits[0]
            assert isinstance(cbit, int)
            if cdiv == 1:
                clk_bit_to_en[cbit] = None
            else:
                clk_en_lines.append(f"  %clk_rem_{d_idx} = urem i32 %cyc, {cdiv}")
                clk_en_lines.append(f"  %clk_en_{d_idx} = icmp eq i32 %clk_rem_{d_idx}, {cphase}")
                clk_bit_to_en[cbit] = f"%clk_en_{d_idx}"

    def _dff_clk_en(dff: CellInfo) -> str | None:
        if not clk_bit_to_en:
            return None
        ck_bits = dff.connections.get("CLK") or dff.connections.get("C") or []
        if ck_bits and isinstance(ck_bits[0], int):
            return clk_bit_to_en.get(ck_bits[0])
        return None

    def _mem_clk_en(bit: int | str) -> str | None:
        if not clk_bit_to_en or not isinstance(bit, int):
            return None
        return clk_bit_to_en.get(bit)
    vir_adapter = None
    if verification_ir is not None:
        from rtljet.verify.word_adapter import WordVerifyAdapter

        reset_cycles = verification_ir.reset_cycles
        vir_adapter = WordVerifyAdapter(
            verification_ir,
            block_size=block_size,
            use_block_fail_reduce=True,
            line_probes=line_probes,
        )
        vir_adapter.validate(netlist, clk_name, rst_name)
        vir_adapter.prepare_external_modules(use_llvm_link=True)

    if not (0.0 <= mid_reset_prob < 1.0):
        raise ValueError(f"mid_reset_prob must be in [0.0, 1.0), got {mid_reset_prob!r}")
    constraints_map: dict[str, InputConstraint] = dict(input_constraints or {})
    if constraints_map:
        in_names_c = {p.name for p in netlist.input_ports}
        for pname in constraints_map:
            if pname not in in_names_c:
                raise ValueError(f"InputConstraint references unknown input port '{pname}'")
            if pname in clk_ports or pname in rst_ports:
                raise ValueError(f"InputConstraint cannot target clock/reset port '{pname}'")

    # 1. Bind input ports (consuming all 4 independent u32 outputs per Philox4x32-10 call)
    input_gen_lines: list[str] = []
    if vir_adapter is not None:
        input_gen_lines = vir_adapter.emit_inputs(
            netlist, clk_name, rst_name, bind_bits, next_ssa, eff_reset_val="%eff_reset"
        )
    else:
        philox_blocks: dict[int, str] = {}

        def _next_philox_u32(chunk_idx: int) -> str:
            blk = chunk_idx >> 2
            lane = chunk_idx & 3
            if blk not in philox_blocks:
                bv = next_ssa("phb")
                input_gen_lines.append(
                    f"  {bv} = call fastcc {{ i32, i32, i32, i32 }} @rtljet_philox4x32_10x4(i32 %cyc, i32 {blk}, i32 %base_seed, i32 %gid)"
                )
                philox_blocks[blk] = bv
            wv = next_ssa("phw")
            input_gen_lines.append(
                f"  {wv} = extractvalue {{ i32, i32, i32, i32 }} {philox_blocks[blk]}, {lane}"
            )
            return wv

        in_chunk_idx = 0
        for p_idx, port in enumerate(sorted(netlist.input_ports, key=lambda p: p.name)):
            if port.name in clk_ports:
                continue
            if port.name in rst_ports:
                bind_bits(port.bits, "%in_reset_bit", 1)
                continue
            if port.name in constraints_map:
                skey = (0xC0570000 + p_idx * 31337) & 0xFFFFFFFF
                c_ssa = emit_constrained_word_llvm(
                    constraints_map[port.name], port.width, skey, input_gen_lines, next_ssa
                )
                bind_bits(port.bits, c_ssa, port.width)
                continue
            w = port.width
            if w <= 32:
                word_v = _next_philox_u32(in_chunk_idx)
                in_chunk_idx += 1
                if w == 32:
                    bind_bits(port.bits, word_v, 32)
                else:
                    tr = next_ssa("intr")
                    input_gen_lines.append(f"  {tr} = trunc i32 {word_v} to i{w}")
                    bind_bits(port.bits, tr, w)
            else:
                for start in range(0, w, 32):
                    chunk_bits = port.bits[start : start + 32]
                    cw = len(chunk_bits)
                    word_v = _next_philox_u32(in_chunk_idx)
                    in_chunk_idx += 1
                    if cw == 32:
                        bind_bits(chunk_bits, word_v, 32)
                    else:
                        tr = next_ssa("intr")
                        input_gen_lines.append(f"  {tr} = trunc i32 {word_v} to i{cw}")
                        bind_bits(chunk_bits, tr, cw)

    # 2. Bind DFF Q outputs (with pre-comb async-reset visibility for $adff/$adffe)
    pack_init_vals: list[int] = [0] * len(pack_words)
    for wi, pw in enumerate(pack_words):
        iv = 0
        for item in pw.items:
            iv |= netlist.dff_init_value(dff_cells[item.dff_idx]) << item.offset
        pack_init_vals[wi] = iv & 0xFFFFFFFF

    for dff in dff_cells:
        if dff.cell_type not in WORD_DFF_TYPES:
            raise ValueError(
                f"Word backend expects word-level Yosys DFFs, got {dff.cell_type!r} ({dff.name}); "
                "synthesize with mode='word' instead of mode='bitsliced'"
            )

    for idx, dff in enumerate(dff_cells):
        pl = dff_placement[idx]
        q_bits = dff.connections["Q"]
        if pl.packed:
            for i, b in enumerate(q_bits):
                if isinstance(b, int):
                    bit_source[b] = (f"%pack_q_{pl.word_idx}", pl.offset + i, 32)
        else:
            bind_bits(q_bits, f"%dff_q_{idx}", pl.width)

    # Apply immediate async-reset visibility (Q_vis = arst ? ARST_VALUE : q_reg) before comb cells
    # (validate_synchronous_semantics guarantees ARST is driven by a primary input or constant)
    mk_pol = builder.mk_pol

    def get_dff_raw_q(idx: int) -> str:
        pl = dff_placement[idx]
        if not pl.packed:
            return f"%dff_q_{idx}"
        cur = f"%pack_q_{pl.word_idx}"
        if pl.offset > 0:
            sh = next_ssa("pqsh")
            body_lines.append(f"  {sh} = lshr i32 {cur}, {pl.offset}")
            cur = sh
        tr = next_ssa("pqtr")
        body_lines.append(f"  {tr} = trunc i32 {cur} to i{pl.width}")
        return tr

    for wi, pw in enumerate(pack_words):
        if pw.uniform_ctrl:
            rep = dff_cells[pw.items[0].dff_idx]
            if rep.cell_type in ("$adff", "$adffe"):
                ar_c = mk_pol(
                    assemble_bits(rep.connections["ARST"])[0],
                    parse_param_int(rep.parameters.get("ARST_POLARITY", 1)),
                )
                ar_word_val = 0
                for item in pw.items:
                    c = dff_cells[item.dff_idx]
                    ar_word_val |= (parse_param_int(c.parameters.get("ARST_VALUE", 0)) & ((1 << item.width) - 1)) << item.offset
                qvis = next_ssa("aqvis")
                body_lines.append(f"  {qvis} = select i1 {ar_c}, i32 {ar_word_val}, i32 %pack_q_{wi}")
                for item in pw.items:
                    for i, b in enumerate(dff_cells[item.dff_idx].connections["Q"]):
                        if isinstance(b, int):
                            bit_source[b] = (qvis, item.offset + i, 32)
    for idx, dff in enumerate(dff_cells):
        pl = dff_placement[idx]
        if pl.packed and pack_words[pl.word_idx].uniform_ctrl:
            continue
        if dff.cell_type in ("$adff", "$adffe"):
            w = len(dff.connections["Q"])
            ar_c = mk_pol(
                assemble_bits(dff.connections["ARST"])[0],
                parse_param_int(dff.parameters.get("ARST_POLARITY", 1)),
            )
            ar_v = parse_param_int(dff.parameters.get("ARST_VALUE", 0)) & ((1 << w) - 1)
            q_raw = get_dff_raw_q(idx)
            qvis = next_ssa("aqvis")
            body_lines.append(f"  {qvis} = select i1 {ar_c}, i{w} {ar_v}, i{w} {q_raw}")
            bind_bits(dff.connections["Q"], qvis, w)

    # 3. Bind $mem_v2 read outputs (SMEM-first compact i8/i16/i32 + coalesced GMEM spill)
    mem_meta = []
    base_shmem_bytes = vir_adapter.shmem_bytes if vir_adapter is not None else 0
    raw_mem_specs: list[tuple[int, int]] = []
    for m in mem_cells:
        raw_mem_specs.append((parse_param_int(m.parameters["SIZE"]), parse_param_int(m.parameters["WIDTH"])))
    mem_plans, total_mem_shmem, gmem_mem_bytes_per_inst = plan_mem_v2_storage(
        raw_mem_specs,
        block_size=block_size,
        base_shmem_bytes=base_shmem_bytes,
        smem_budget_bytes=CUDA_STATIC_SMEM_LIMIT_BYTES,
    )
    total_shmem_bytes = base_shmem_bytes + total_mem_shmem
    mem_placements_list: list[dict[str, Any]] = []
    mem_init_parts: list[bytes] = []
    mem_init_cursor = 0
    for m_idx, (m, plan) in enumerate(zip(mem_cells, mem_plans)):
        size = parse_param_int(m.parameters["SIZE"])
        offset = parse_param_int(m.parameters.get("OFFSET", 0))
        width = parse_param_int(m.parameters["WIDTH"])
        abits = parse_param_int(m.parameters["ABITS"])
        rd_ports = parse_param_int(m.parameters["RD_PORTS"])
        wr_ports = parse_param_int(m.parameters["WR_PORTS"])
        rd_trans_mask = parse_param_int(m.parameters.get("RD_TRANSPARENCY_MASK", 0))
        rd_init_all = parse_param_int(m.parameters.get("RD_INIT_VALUE", 0))
        rd_srst_all = parse_param_int(m.parameters.get("RD_SRST_VALUE", 0))
        rd_ce_over_srst = parse_param_int(m.parameters.get("RD_CE_OVER_SRST", 0))
        rd_clk_en_p = m.parameters.get("RD_CLK_ENABLE", "1")
        rd_sync_ports = [bool(mem_port_bit(rd_clk_en_p, p, 1)) for p in range(rd_ports)]
        elem_bits = plan.elem_bytes * 8
        init_bytes_m = parse_mem_init_bytes(m.parameters.get("INIT", ""), size, width, plan.elem_bytes)
        has_init = init_bytes_m is not None
        init_byte_offset = 0
        init_byte_len = 0
        if init_bytes_m is not None:
            pad = (-mem_init_cursor) & 3
            if pad:
                mem_init_parts.append(b"\x00" * pad)
                mem_init_cursor += pad
            init_byte_offset = mem_init_cursor
            init_byte_len = len(init_bytes_m)
            mem_init_parts.append(init_bytes_m)
            mem_init_cursor += init_byte_len
        for p in range(rd_ports):
            if rd_sync_ports[p]:
                rd_bits = m.connections["RD_DATA"][p * width : (p + 1) * width]
                bind_bits(rd_bits, f"%mem_rd_{m_idx}_{p}", width)
        mem_meta.append({
            "m_idx": m_idx,
            "cell": m,
            "size": size,
            "offset": offset,
            "width": width,
            "abits": abits,
            "rd_ports": rd_ports,
            "rd_sync_ports": rd_sync_ports,
            "wr_ports": wr_ports,
            "rd_trans_mask": rd_trans_mask,
            "rd_init_all": rd_init_all,
            "rd_srst_all": rd_srst_all,
            "rd_ce_over_srst": rd_ce_over_srst,
            "storage": plan.storage,
            "elem_bytes": plan.elem_bytes,
            "elem_bits": elem_bits,
            "elem_ty": f"i{elem_bits}",
            "elem_align": plan.elem_bytes,
            "smem_bytes": plan.smem_bytes,
            "gmem_byte_offset": plan.gmem_byte_offset,
            "gmem_bytes_per_inst": plan.gmem_bytes_per_inst,
            "has_init": has_init,
            "init_byte_offset": init_byte_offset,
            "init_bytes": init_byte_len,
        })
        mem_placements_list.append({
            "name": m.name,
            "size": size,
            "width": width,
            "elem_bytes": plan.elem_bytes,
            "storage": plan.storage,
            "smem_bytes": plan.smem_bytes,
            "gmem_bytes_per_inst": plan.gmem_bytes_per_inst,
            "gmem_byte_offset": plan.gmem_byte_offset,
            "has_init": has_init,
            "init_byte_offset": init_byte_offset,
            "init_bytes": init_byte_len,
        })
    mem_init_blob = b"".join(mem_init_parts)
    mem_init_bytes = len(mem_init_blob)

    # === Offload coldest packed DFF words to single-buffered SoA Shared Memory ===
    smem_pack_slot: dict[int, int] = {}
    if opt5a and enable_shmem and pack_words:
        unpacked_count = sum(1 for pl in dff_placement if not pl.packed)
        total_state_words = len(pack_words) + unpacked_count
        slot_bytes = block_size * 4  # single-buffered per-thread SoA slot (no cross-thread sharing)
        max_budget_bytes = max(0, 32768 - total_shmem_bytes)
        max_slots_by_budget = max_budget_bytes // slot_bytes if slot_bytes > 0 else 0

        if smem_dff_slots is not None:
            requested = max(0, smem_dff_slots)
            target_slots = min(requested, len(pack_words), max_slots_by_budget)
        elif total_state_words > 48:
            # Offload coldest packed words to keep live state comfortably below register pressure cliff
            target_slots = min(total_state_words - 40, len(pack_words), max_slots_by_budget)
        else:
            target_slots = 0

        if target_slots > 0:
            bit_to_pw: dict[int, int] = {}
            for idx, dff in enumerate(dff_cells):
                pl = dff_placement[idx]
                if pl.packed:
                    for b in dff.connections["Q"]:
                        if isinstance(b, int):
                            bit_to_pw[b] = pl.word_idx
            pw_fanout = [0] * len(pack_words)
            for c in topo_comb:
                seen: set[int] = set()
                for pname, bits in c.connections.items():
                    if pname == "Y":
                        continue
                    for b in bits:
                        if isinstance(b, int) and b in bit_to_pw:
                            seen.add(bit_to_pw[b])
                for wi in seen:
                    pw_fanout[wi] += 1
            for p in netlist.output_ports:
                seen = set()
                for b in p.bits:
                    if isinstance(b, int) and b in bit_to_pw:
                        seen.add(bit_to_pw[b])
                for wi in seen:
                    pw_fanout[wi] += 1
            coldest = sorted(range(len(pack_words)), key=lambda wi: (pw_fanout[wi], wi))
            for slot, wi in enumerate(coldest[:target_slots]):
                smem_pack_slot[wi] = slot
            total_shmem_bytes += len(smem_pack_slot) * slot_bytes

    if total_shmem_bytes > 49152:
        raise ValueError(
            f"Shared memory budget exceeded in word backend: {total_shmem_bytes} B > 49152 B (48 KiB)"
        )

    # 3b. Bind $initstate cells (cyc == 0) before combinational cells
    _, _, _, _, initstate_cells = netlist.classified_formal_cells()
    if initstate_cells:
        init_st_v = next_ssa("initst")
        body_lines.append(f"  {init_st_v} = icmp eq i32 %cyc, 0")
        for isc in initstate_cells:
            bind_bits(isc.connections.get("Y", []), init_st_v, 1)

    # 4. Emit combinational cells and virtual async-read $mem_v2 nodes in topological order
    def _emit_mem_elem_ptr_into(lines_out: list[str], m: dict, addr_i32: str, ptr_name: str) -> str:
        """Emit GEP for element `(addr_i32, %tid)` of memory `m`, returning its address space ('3' or '1')."""
        mi, sz, ety = m["m_idx"], m["size"], m["elem_ty"]
        if m["storage"] == "smem":
            lines_out.append(
                f"  {ptr_name} = getelementptr inbounds [{sz} x [{block_size} x {ety}]], "
                f"ptr addrspace(3) @sh_mem_{mi}, i32 0, i32 {addr_i32}, i32 %tid"
            )
            return "3"
        a64 = next_ssa("ga64")
        row = next_ssa("grow")
        eidx = next_ssa("gidx")
        lines_out.append(f"  {a64} = zext i32 {addr_i32} to i64")
        lines_out.append(f"  {row} = mul i64 {a64}, %gmem_bdim64")
        lines_out.append(f"  {eidx} = add i64 {row}, %gmem_tid64")
        lines_out.append(
            f"  {ptr_name} = getelementptr inbounds {ety}, ptr addrspace(1) %gmem_base_{mi}, i64 {eidx}"
        )
        return "1"

    cur_comb_label = "loop"
    for node in topo_nodes:
        if isinstance(node, AsyncMemReadNode):
            m = mem_meta[node.mem_idx]
            p = node.port_idx
            mi, sz, off, mw, abits = m["m_idx"], m["size"], m["offset"], m["width"], m["abits"]
            ety, ebits, eal = m["elem_ty"], m["elem_bits"], m["elem_align"]
            c = m["cell"]
            ab = c.connections["RD_ADDR"][p * abits : (p + 1) * abits]
            raddr = resize_val(assemble_bits(ab), 32, False)
            if off != 0:
                raddr_adj = next_ssa("maradj")
                body_lines.append(f"  {raddr_adj} = sub i32 {raddr}, {off}")
                raddr = raddr_adj
            r_in = next_ssa("marin")
            body_lines.append(f"  {r_in} = icmp ult i32 {raddr}, {sz}")
            ld_ok = next_ssa("marok")
            if m["storage"] == "gmem":
                ld_lbl = f"mem_ardld_{mi}_{p}"
                join_lbl = f"mem_ardjoin_{mi}_{p}"
                prev_blk = cur_comb_label
                body_lines.append(f"  br i1 {r_in}, label %{ld_lbl}, label %{join_lbl}")
                body_lines.append(f"{ld_lbl}:")
                as_num = _emit_mem_elem_ptr_into(body_lines, m, raddr, f"%mard_p_{mi}_{p}")
                ld_raw = next_ssa("marld")
                body_lines.append(
                    f"  {ld_raw} = load {ety}, ptr addrspace({as_num}) %mard_p_{mi}_{p}, align {eal}"
                )
                body_lines.append(f"  br label %{join_lbl}")
                body_lines.append(f"{join_lbl}:")
                body_lines.append(f"  {ld_ok} = phi {ety} [ 0, %{prev_blk} ], [ {ld_raw}, %{ld_lbl} ]")
                cur_comb_label = join_lbl
            else:
                r_safe = next_ssa("marsf")
                body_lines.append(f"  {r_safe} = select i1 {r_in}, i32 {raddr}, i32 0")
                as_num = _emit_mem_elem_ptr_into(body_lines, m, r_safe, f"%mard_p_{mi}_{p}")
                ld_raw = next_ssa("marld")
                body_lines.append(
                    f"  {ld_raw} = load {ety}, ptr addrspace({as_num}) %mard_p_{mi}_{p}, align {eal}"
                )
                body_lines.append(f"  {ld_ok} = select i1 {r_in}, {ety} {ld_raw}, {ety} 0")
            if mw < ebits:
                cur_val = next_ssa("martr")
                body_lines.append(f"  {cur_val} = trunc {ety} {ld_ok} to i{mw}")
            else:
                cur_val = ld_ok
            rd_bits = c.connections["RD_DATA"][p * mw : (p + 1) * mw]
            bind_bits(rd_bits, cur_val, mw)
        else:
            builder.emit_comb_cell(node, backend_label="word")

    def get_dff_cur_q(idx: int) -> str:
        return get_dff_raw_q(idx)

    # 5. Compute unpacked & mixed-pack DFF next states
    dff_next_vars: list[tuple[str, int] | None] = [None] * len(dff_cells)
    for idx, dff in enumerate(dff_cells):
        pl = dff_placement[idx]
        if pl.packed and pack_words[pl.word_idx].uniform_ctrl:
            continue
        w = len(dff.connections["Q"])
        nxt = resize_val(assemble_bits(dff.connections["D"]), w, False)
        t = dff.cell_type
        clk_en = _dff_clk_en(dff)
        if t in ("$dffe", "$sdffe", "$adffe"):
            cur_q = get_dff_cur_q(idx)
            en_c = mk_pol(assemble_bits(dff.connections["EN"])[0], parse_param_int(dff.parameters.get("EN_POLARITY", 1)))
            m = next_ssa("enm")
            body_lines.append(f"  {m} = select i1 {en_c}, i{w} {nxt}, i{w} {cur_q}")
            nxt = m
        if t in ("$sdff", "$sdffe"):
            sr_c = mk_pol(assemble_bits(dff.connections["SRST"])[0], parse_param_int(dff.parameters.get("SRST_POLARITY", 1)))
            sr_v = parse_param_int(dff.parameters.get("SRST_VALUE", 0))
            m = next_ssa("srm")
            body_lines.append(f"  {m} = select i1 {sr_c}, i{w} {sr_v}, i{w} {nxt}")
            nxt = m
        elif t in ("$adff", "$adffe"):
            if clk_en is not None:
                cur_q = get_dff_cur_q(idx)
                mc = next_ssa("clkm")
                body_lines.append(f"  {mc} = select i1 {clk_en}, i{w} {nxt}, i{w} {cur_q}")
                nxt = mc
            ar_c = mk_pol(assemble_bits(dff.connections["ARST"])[0], parse_param_int(dff.parameters.get("ARST_POLARITY", 1)))
            ar_v = parse_param_int(dff.parameters.get("ARST_VALUE", 0))
            m = next_ssa("arm")
            body_lines.append(f"  {m} = select i1 {ar_c}, i{w} {ar_v}, i{w} {nxt}")
            nxt = m
        elif t == "$sdffce":
            cur_q = get_dff_cur_q(idx)
            sr_c = mk_pol(assemble_bits(dff.connections["SRST"])[0], parse_param_int(dff.parameters.get("SRST_POLARITY", 1)))
            sr_v = parse_param_int(dff.parameters.get("SRST_VALUE", 0))
            m1 = next_ssa("srce1")
            body_lines.append(f"  {m1} = select i1 {sr_c}, i{w} {sr_v}, i{w} {nxt}")
            en_c = mk_pol(assemble_bits(dff.connections["EN"])[0], parse_param_int(dff.parameters.get("EN_POLARITY", 1)))
            m2 = next_ssa("srce2")
            body_lines.append(f"  {m2} = select i1 {en_c}, i{w} {m1}, i{w} {cur_q}")
            nxt = m2
        if clk_en is not None and t not in ("$adff", "$adffe"):
            cur_q = get_dff_cur_q(idx)
            mc = next_ssa("clkm")
            body_lines.append(f"  {mc} = select i1 {clk_en}, i{w} {nxt}, i{w} {cur_q}")
            nxt = mc
        dff_next_vars[idx] = (nxt, w)

    # 6. Compute packed 32-bit word next states
    uniform_pack_words = 0
    pack_next_vars: list[str] = []
    for wi, pw in enumerate(pack_words):
        if pw.uniform_ctrl:
            uniform_pack_words += 1
            d_word = "0"
            rst_word_val = 0
            for item in pw.items:
                c = dff_cells[item.dff_idx]
                dv = resize_val(assemble_bits(c.connections["D"]), item.width, False)
                ze = next_ssa("pkze")
                body_lines.append(f"  {ze} = zext i{item.width} {dv} to i32")
                shifted = ze
                if item.offset > 0:
                    sh = next_ssa("pksh")
                    body_lines.append(f"  {sh} = shl i32 {ze}, {item.offset}")
                    shifted = sh
                if d_word == "0":
                    d_word = shifted
                else:
                    o = next_ssa("pkor")
                    body_lines.append(f"  {o} = or i32 {d_word}, {shifted}")
                    d_word = o
                if "SRST_VALUE" in c.parameters:
                    rst_word_val |= parse_param_int(c.parameters["SRST_VALUE"]) << item.offset
                elif "ARST_VALUE" in c.parameters:
                    rst_word_val |= parse_param_int(c.parameters["ARST_VALUE"]) << item.offset
            rep = dff_cells[pw.items[0].dff_idx]
            nxt_w = d_word
            rt = rep.cell_type
            w_clk_en = _dff_clk_en(rep)
            if rt in ("$dffe", "$sdffe", "$adffe"):
                en_c = mk_pol(assemble_bits(rep.connections["EN"])[0], parse_param_int(rep.parameters.get("EN_POLARITY", 1)))
                m = next_ssa("wen")
                body_lines.append(f"  {m} = select i1 {en_c}, i32 {nxt_w}, i32 %pack_q_{wi}")
                nxt_w = m
            if rt in ("$sdff", "$sdffe"):
                sr_c = mk_pol(assemble_bits(rep.connections["SRST"])[0], parse_param_int(rep.parameters.get("SRST_POLARITY", 1)))
                m = next_ssa("wsr")
                body_lines.append(f"  {m} = select i1 {sr_c}, i32 {rst_word_val}, i32 {nxt_w}")
                nxt_w = m
            elif rt in ("$adff", "$adffe"):
                if w_clk_en is not None:
                    mc = next_ssa("wclk")
                    body_lines.append(f"  {mc} = select i1 {w_clk_en}, i32 {nxt_w}, i32 %pack_q_{wi}")
                    nxt_w = mc
                ar_c = mk_pol(assemble_bits(rep.connections["ARST"])[0], parse_param_int(rep.parameters.get("ARST_POLARITY", 1)))
                m = next_ssa("war")
                body_lines.append(f"  {m} = select i1 {ar_c}, i32 {rst_word_val}, i32 {nxt_w}")
                nxt_w = m
            elif rt == "$sdffce":
                sr_c = mk_pol(assemble_bits(rep.connections["SRST"])[0], parse_param_int(rep.parameters.get("SRST_POLARITY", 1)))
                m1 = next_ssa("wsrce1")
                body_lines.append(f"  {m1} = select i1 {sr_c}, i32 {rst_word_val}, i32 {nxt_w}")
                en_c = mk_pol(assemble_bits(rep.connections["EN"])[0], parse_param_int(rep.parameters.get("EN_POLARITY", 1)))
                m2 = next_ssa("wsrce2")
                body_lines.append(f"  {m2} = select i1 {en_c}, i32 {m1}, i32 %pack_q_{wi}")
                nxt_w = m2
            if w_clk_en is not None and rt not in ("$adff", "$adffe"):
                mc = next_ssa("wclk")
                body_lines.append(f"  {mc} = select i1 {w_clk_en}, i32 {nxt_w}, i32 %pack_q_{wi}")
                nxt_w = mc
            pack_next_vars.append(nxt_w)
        else:
            acc = "0"
            for item in pw.items:
                nv_pair = dff_next_vars[item.dff_idx]
                assert nv_pair is not None
                nv = nv_pair[0]
                ze = next_ssa("pkze")
                body_lines.append(f"  {ze} = zext i{item.width} {nv} to i32")
                shifted = ze
                if item.offset > 0:
                    sh = next_ssa("pksh")
                    body_lines.append(f"  {sh} = shl i32 {ze}, {item.offset}")
                    shifted = sh
                if acc == "0":
                    acc = shifted
                else:
                    o = next_ssa("pkor")
                    body_lines.append(f"  {o} = or i32 {acc}, {shifted}")
                    acc = o
            pack_next_vars.append(acc)

    # 7. Fold all output ports into a collision-resistant 32-bit running hash
    sig_cur = "%sig"
    for port in sorted(netlist.output_ports, key=lambda p: p.name):
        for start in range(0, port.width, 32):
            chunk = port.bits[start : start + 32]
            val = assemble_bits(chunk)
            w32 = resize_val(val, 32, False)
            sl = next_ssa("sl")
            sr = next_ssa("sr")
            srot = next_ssa("srot")
            sx = next_ssa("sx")
            sm = next_ssa("sm")
            ssh = next_ssa("ssh")
            sf = next_ssa("sf")
            body_lines.append(f"  {sl} = shl i32 {sig_cur}, 5")
            body_lines.append(f"  {sr} = lshr i32 {sig_cur}, 27")
            body_lines.append(f"  {srot} = or i32 {sl}, {sr}")
            body_lines.append(f"  {sx} = xor i32 {srot}, {w32}")
            body_lines.append(f"  {sm} = mul i32 {sx}, {SIG_MULT}")
            body_lines.append(f"  {ssh} = lshr i32 {sm}, 15")
            body_lines.append(f"  {sf} = xor i32 {sm}, {ssh}")
            sig_cur = sf
    if vir_adapter is not None:
        if vir_adapter.vir.stop_on_all_done:
            cyc_not_frz = next_ssa("cnfrz")
            cyc_active_var = "%cyc_active"
            body_lines.append(f"  {cyc_not_frz} = xor i1 %v_lane_frozen, 1")
            body_lines.append(f"  {cyc_active_var} = and i1 %is_active, {cyc_not_frz}")
        else:
            cyc_active_var = "%is_active"
        act_cnt_inc = next_ssa("acinc")
        body_lines.append(f"  {act_cnt_inc} = zext i1 {cyc_active_var} to i32")
        body_lines.append(f"  %v_act_cnt_next = add i32 %v_act_cnt, {act_cnt_inc}")
        sig_next = next_ssa("sign")
        body_lines.append(f"  {sig_next} = select i1 {cyc_active_var}, i32 {sig_cur}, i32 %sig")
    else:
        cyc_active_var = "%is_active"
        sig_next = next_ssa("sign")
        body_lines.append(f"  {sig_next} = select i1 %is_active, i32 {sig_cur}, i32 %sig")

    # 7b. Optional Verification Hooks
    verify_phi_lines: list[str] = []
    verify_done_lines: list[str] = []
    golden_ir_block = ""
    loop_back_label = cur_comb_label
    if vir_adapter is not None:
        post_lines, loop_back_label = vir_adapter.emit_post_comb(
            netlist,
            assemble_bits,
            resize_val,
            next_ssa,
            start_label=cur_comb_label,
            eff_reset_val="%eff_reset",
            active_unfrozen_val=cyc_active_var,
            clk_bit_to_en=clk_bit_to_en or None,
        )
        body_lines.extend(post_lines)
        tape_lines, loop_back_label = vir_adapter.emit_tape_record(next_ssa, start_label=loop_back_label)
        body_lines.extend(tape_lines)

    # 8. Shared Memory / Global Memory read/write tail for $mem_v2 + single-buffered SoA DFFs
    shmem_global_list = [
        f"@sh_mem_{m['m_idx']} = internal addrspace(3) global [{m['size']} x [{block_size} x {m['elem_ty']}]] undef, align {m['elem_align']}"
        for m in mem_meta
        if m["storage"] == "smem"
    ]
    n_dff_slots = len(smem_pack_slot)
    if n_dff_slots > 0:
        shmem_global_list.append(
            f"@sh_dff = internal addrspace(3) global [{n_dff_slots} x [{block_size} x i32]] undef, align 4"
        )
    if vir_adapter is not None:
        extra_smem, ext_ir = vir_adapter.emit_globals()
        shmem_global_list.extend(extra_smem)
        golden_ir_block = ext_ir
    shmem_globals = "\n".join(shmem_global_list)

    # 8b. Optional Philox random initial values for unreset DFFs
    rinit_lines: list[str] = []
    pack_init_exprs: list[str] = [str(v) for v in pack_init_vals]
    dff_init_exprs: dict[int, str] = {}
    if random_init:
        _, unreset_bit_map = netlist.unreset_dff_plan()
        rinit_word_cache: dict[tuple[int, int], str] = {}

        def _get_rinit_word(u_sig_idx: int, limb: int) -> str:
            key = (u_sig_idx, limb)
            if key not in rinit_word_cache:
                rv = next_ssa("riw")
                c1 = (u_sig_idx * 1009 + limb) & 0xFFFFFFFF
                rinit_lines.append(
                    f"  {rv} = call fastcc i32 @rtljet_philox4x32_10(i32 {RAND_INIT_C0}, i32 {c1}, i32 %base_seed, i32 %gid)"
                )
                rinit_word_cache[key] = rv
            return rinit_word_cache[key]

        def _emit_dff_rinit(dff_idx: int) -> str | None:
            q_bits = dff_cells[dff_idx].connections["Q"]
            if not any(isinstance(b, int) and b in unreset_bit_map for b in q_bits):
                return None
            w = len(q_bits)
            init_const = netlist.dff_init_value(dff_cells[dff_idx])
            acc = str(init_const)
            for qi, qb in enumerate(q_bits):
                if not isinstance(qb, int):
                    continue
                if qb in unreset_bit_map:
                    usig, bpos = unreset_bit_map[qb]
                    w32 = _get_rinit_word(usig, bpos // 32)
                    bit_off = bpos % 32
                    cur = w32
                    if bit_off > 0:
                        sh = next_ssa("rish")
                        rinit_lines.append(f"  {sh} = lshr i32 {cur}, {bit_off}")
                        cur = sh
                    b1 = next_ssa("rib")
                    rinit_lines.append(f"  {b1} = and i32 {cur}, 1")
                    bz = next_ssa("riz")
                    if w == 1:
                        rinit_lines.append(f"  {bz} = trunc i32 {b1} to i1")
                    elif w < 32:
                        rinit_lines.append(f"  {bz} = trunc i32 {b1} to i{w}")
                    elif w == 32:
                        bz = b1
                    else:
                        rinit_lines.append(f"  {bz} = zext i32 {b1} to i{w}")
                    term = bz
                    if qi > 0 and w > 1:
                        sl = next_ssa("risl")
                        rinit_lines.append(f"  {sl} = shl i{w} {bz}, {qi}")
                        term = sl
                    if acc == "0":
                        acc = term
                    else:
                        o = next_ssa("rior")
                        rinit_lines.append(f"  {o} = or i{w} {acc}, {term}")
                        acc = o
                elif netlist.net_init.get(qb, 0):
                    o = next_ssa("riic")
                    rinit_lines.append(f"  {o} = or i{w} {acc}, {1 << qi}")
                    acc = o
            return acc

        for wi, pw in enumerate(pack_words):
            acc = str(pack_init_vals[wi])
            changed = False
            for item in pw.items:
                ri = _emit_dff_rinit(item.dff_idx)
                if ri is None:
                    continue
                changed = True
                ze = ri if item.width == 32 else next_ssa("ripz")
                if item.width < 32:
                    rinit_lines.append(f"  {ze} = zext i{item.width} {ri} to i32")
                term = ze
                if item.offset > 0:
                    sh = next_ssa("rips")
                    rinit_lines.append(f"  {sh} = shl i32 {ze}, {item.offset}")
                    term = sh
                o = next_ssa("ripo")
                rinit_lines.append(f"  {o} = or i32 {acc}, {term}")
                acc = o
            if changed:
                pack_init_exprs[wi] = acc

        for idx, pl in enumerate(dff_placement):
            if not pl.packed:
                ri = _emit_dff_rinit(idx)
                if ri is not None:
                    dff_init_exprs[idx] = ri

    entry_pre_bounds_lines = vir_adapter.emit_entry_pre_bounds() if vir_adapter is not None else []
    entry_exit_label = "entry"
    for _ln in entry_pre_bounds_lines:
        _s = _ln.strip()
        if _s.endswith(":") and not _s.startswith(";"):
            entry_exit_label = _s[:-1]

    gmem_base_setup_lines: list[str] = []
    if gmem_mem_bytes_per_inst > 0:
        gmem_base_setup_lines.append("  %gmem_bid64 = zext i32 %bid to i64")
        gmem_base_setup_lines.append("  %gmem_bdim64 = zext i32 %bdim to i64")
        gmem_base_setup_lines.append("  %gmem_tid64 = zext i32 %tid to i64")
        gmem_base_setup_lines.append("  %gmem_blk_inst = mul i64 %gmem_bid64, %gmem_bdim64")
        gmem_base_setup_lines.append(f"  %gmem_blk_bytes = mul i64 %gmem_blk_inst, {gmem_mem_bytes_per_inst}")
        for m in mem_meta:
            if m["storage"] == "gmem":
                mi = m["m_idx"]
                moff = m["gmem_byte_offset"]
                gmem_base_setup_lines.append(f"  %gmem_moff_{mi} = mul i64 %gmem_bdim64, {moff}")
                gmem_base_setup_lines.append(f"  %gmem_mbase_off_{mi} = add i64 %gmem_blk_bytes, %gmem_moff_{mi}")
                gmem_base_setup_lines.append(
                    f"  %gmem_base_{mi} = getelementptr inbounds i8, ptr addrspace(1) %gmem_scratch, i64 %gmem_mbase_off_{mi}"
                )

    pre_init_blocks: list[str] = []
    entry_init_label = "init"
    loop_init_mems = [m for m in mem_meta if m["has_init"] or (m["storage"] == "smem" and m["size"] > 64)]
    gmem_setup_in_pre_init = bool(
        gmem_base_setup_lines and any(m["storage"] == "gmem" for m in loop_init_mems)
    )
    if loop_init_mems:
        prev_pred = entry_exit_label
        if gmem_setup_in_pre_init:
            entry_init_label = "gmem_init_setup"
            first_loop_lbl = f"smem_init_hdr_{loop_init_mems[0]['m_idx']}"
            pre_init_blocks.append(
                "gmem_init_setup:\n"
                + "\n".join(gmem_base_setup_lines)
                + f"\n  br label %{first_loop_lbl}\n"
            )
            prev_pred = "gmem_init_setup"
        else:
            entry_init_label = f"smem_init_hdr_{loop_init_mems[0]['m_idx']}"
        for idx_l, m in enumerate(loop_init_mems):
            mi, sz, ety, eal = m["m_idx"], m["size"], m["elem_ty"], m["elem_align"]
            next_lbl = (
                f"smem_init_hdr_{loop_init_mems[idx_l + 1]['m_idx']}"
                if idx_l + 1 < len(loop_init_mems)
                else "init"
            )
            blk_lines = [
                f"smem_init_hdr_{mi}:",
                f"  %sinit_i_{mi} = phi i32 [ 0, %{prev_pred} ], [ %sinit_n_{mi}, %smem_init_hdr_{mi} ]",
            ]
            if m["has_init"]:
                ioff = m["init_byte_offset"]
                blk_lines.append(
                    f"  %sinit_tbase_{mi} = getelementptr inbounds i8, ptr addrspace(1) %mem_init_buf, i64 {ioff}"
                )
                blk_lines.append(f"  %sinit_i64_{mi} = zext i32 %sinit_i_{mi} to i64")
                blk_lines.append(
                    f"  %sinit_tp_{mi} = getelementptr inbounds {ety}, ptr addrspace(1) %sinit_tbase_{mi}, i64 %sinit_i64_{mi}"
                )
                blk_lines.append(
                    f"  %sinit_val_{mi} = load {ety}, ptr addrspace(1) %sinit_tp_{mi}, align {eal}"
                )
                val_expr = f"%sinit_val_{mi}"
            else:
                val_expr = "0"
            if m["storage"] == "smem":
                blk_lines.append(
                    f"  %sinit_p_{mi} = getelementptr inbounds [{sz} x [{block_size} x {ety}]], "
                    f"ptr addrspace(3) @sh_mem_{mi}, i32 0, i32 %sinit_i_{mi}, i32 %tid"
                )
                blk_lines.append(f"  store {ety} {val_expr}, ptr addrspace(3) %sinit_p_{mi}, align {eal}")
            else:
                if not m["has_init"]:
                    blk_lines.append(f"  %sinit_i64_{mi} = zext i32 %sinit_i_{mi} to i64")
                blk_lines.append(f"  %sinit_grow_{mi} = mul i64 %sinit_i64_{mi}, %gmem_bdim64")
                blk_lines.append(f"  %sinit_gidx_{mi} = add i64 %sinit_grow_{mi}, %gmem_tid64")
                blk_lines.append(
                    f"  %sinit_gp_{mi} = getelementptr inbounds {ety}, ptr addrspace(1) %gmem_base_{mi}, i64 %sinit_gidx_{mi}"
                )
                blk_lines.append(f"  store {ety} {val_expr}, ptr addrspace(1) %sinit_gp_{mi}, align {eal}")
            blk_lines.append(f"  %sinit_n_{mi} = add i32 %sinit_i_{mi}, 1")
            blk_lines.append(f"  %sinit_c_{mi} = icmp ult i32 %sinit_n_{mi}, {sz}")
            blk_lines.append(f"  br i1 %sinit_c_{mi}, label %smem_init_hdr_{mi}, label %{next_lbl}\n")
            pre_init_blocks.append("\n".join(blk_lines))
            prev_pred = f"smem_init_hdr_{mi}"

    shmem_init_lines: list[str] = list(rinit_lines)
    if gmem_base_setup_lines and not gmem_setup_in_pre_init:
        shmem_init_lines.extend(gmem_base_setup_lines)
    for m in mem_meta:
        if m["storage"] != "smem" or m["size"] > 64 or m["has_init"]:
            continue
        mi, sz, ety, eal = m["m_idx"], m["size"], m["elem_ty"], m["elem_align"]
        for a in range(sz):
            shmem_init_lines.append(
                f"  %init_p_{mi}_{a} = getelementptr inbounds [{sz} x [{block_size} x {ety}]], "
                f"ptr addrspace(3) @sh_mem_{mi}, i32 0, i32 {a}, i32 %tid"
            )
            shmem_init_lines.append(f"  store {ety} 0, ptr addrspace(3) %init_p_{mi}_{a}, align {eal}")
    for wi, slot in sorted(smem_pack_slot.items()):
        shmem_init_lines.append(
            f"  %init_dff_p_{slot} = getelementptr inbounds [{n_dff_slots} x [{block_size} x i32]], "
            f"ptr addrspace(3) @sh_dff, i32 0, i32 {slot}, i32 %tid"
        )
        shmem_init_lines.append(f"  store i32 {pack_init_exprs[wi]}, ptr addrspace(3) %init_dff_p_{slot}, align 4")
    if vir_adapter is not None:
        shmem_init_lines.extend(vir_adapter.emit_init())

    dff_smem_load_lines: list[str] = []
    dff_smem_store_lines: list[str] = []
    if n_dff_slots > 0:
        for wi, slot in sorted(smem_pack_slot.items()):
            dff_smem_load_lines.append(
                f"  %dff_ld_p_{wi} = getelementptr inbounds [{n_dff_slots} x [{block_size} x i32]], "
                f"ptr addrspace(3) @sh_dff, i32 0, i32 {slot}, i32 %tid"
            )
            dff_smem_load_lines.append(
                f"  %pack_q_{wi} = load i32, ptr addrspace(3) %dff_ld_p_{wi}, align 4"
            )
            dff_smem_store_lines.append(
                f"  %dff_st_p_{wi} = getelementptr inbounds [{n_dff_slots} x [{block_size} x i32]], "
                f"ptr addrspace(3) @sh_dff, i32 0, i32 {slot}, i32 %tid"
            )
            dff_smem_store_lines.append(
                f"  store i32 {pack_next_vars[wi]}, ptr addrspace(3) %dff_st_p_{wi}, align 4"
            )

    mem_tail_lines: list[str] = []

    def _emit_mem_elem_ptr(m: dict, addr_i32: str, ptr_name: str) -> str:
        return _emit_mem_elem_ptr_into(mem_tail_lines, m, addr_i32, ptr_name)

    cur_blk_label = loop_back_label

    def _emit_mem_read_port(m: dict, p: int) -> None:
        nonlocal cur_blk_label
        mi, sz, off, mw, abits = m["m_idx"], m["size"], m["offset"], m["width"], m["abits"]
        ety, ebits, eal = m["elem_ty"], m["elem_bits"], m["elem_align"]
        c = m["cell"]
        ab = c.connections["RD_ADDR"][p * abits : (p + 1) * abits]
        raddr = resize_val(assemble_bits(ab), 32, False)
        if off != 0:
            raddr_adj = next_ssa("mradj")
            mem_tail_lines.append(f"  {raddr_adj} = sub i32 {raddr}, {off}")
            raddr = raddr_adj
        r_in = next_ssa("mrin")
        mem_tail_lines.append(f"  {r_in} = icmp ult i32 {raddr}, {sz}")

        # Decode RD_EN, RD_SRST, and per-domain RD_CLK enable upfront so GMEM reads can short-circuit dead loads
        rd_clk_bits = c.connections.get("RD_CLK", [])
        rd_clk_en = _mem_clk_en(rd_clk_bits[p]) if p < len(rd_clk_bits) else None
        rd_en_bits = c.connections.get("RD_EN", [])
        has_rd_en = p < len(rd_en_bits) and rd_en_bits[p] != "1"
        rd_srst_bits = c.connections.get("RD_SRST", [])
        has_rd_srst = p < len(rd_srst_bits) and rd_srst_bits[p] != "0"
        ce_over_srst = bool((m["rd_ce_over_srst"] >> p) & 1)
        srst_val = (m["rd_srst_all"] >> (p * mw)) & ((1 << mw) - 1)
        en_v = assemble_bits([rd_en_bits[p]])[0] if has_rd_en else None
        sr_v = assemble_bits([rd_srst_bits[p]])[0] if has_rd_srst else None

        ld_ok = next_ssa("mrok")
        if m["storage"] == "gmem":
            # Enable-gated GMEM read short-circuit: skip global load when RD_CLK_EN==0, RD_EN==0, RD_SRST==1, or OOB.
            # Note: under both CE_OVER_SRST=1 and CE_OVER_SRST=0, the memory word is only observable
            # when (RD_CLK_EN == 1) && (RD_EN == 1) && (RD_SRST == 0) && (raddr < size).
            rd_need = r_in
            if rd_clk_en is not None:
                t_ck = next_ssa("mrck_g")
                mem_tail_lines.append(f"  {t_ck} = and i1 {rd_need}, {rd_clk_en}")
                rd_need = t_ck
            if en_v is not None:
                t_en = next_ssa("mren_g")
                mem_tail_lines.append(f"  {t_en} = and i1 {rd_need}, {en_v}")
                rd_need = t_en
            if sr_v is not None:
                t_nsr = next_ssa("mrnsr_g")
                t_and = next_ssa("mrsr_g")
                mem_tail_lines.append(f"  {t_nsr} = xor i1 {sr_v}, 1")
                mem_tail_lines.append(f"  {t_and} = and i1 {rd_need}, {t_nsr}")
                rd_need = t_and
            ld_lbl = f"mem_rdld_{mi}_{p}"
            join_lbl = f"mem_rdjoin_{mi}_{p}"
            prev_blk = cur_blk_label
            mem_tail_lines.append(f"  br i1 {rd_need}, label %{ld_lbl}, label %{join_lbl}")
            mem_tail_lines.append(f"{ld_lbl}:")
            as_num = _emit_mem_elem_ptr(m, raddr, f"%mrd_p_{mi}_{p}")
            ld_raw = next_ssa("mrld")
            mem_tail_lines.append(f"  {ld_raw} = load {ety}, ptr addrspace({as_num}) %mrd_p_{mi}_{p}, align {eal}")
            mem_tail_lines.append(f"  br label %{join_lbl}")
            mem_tail_lines.append(f"{join_lbl}:")
            mem_tail_lines.append(f"  {ld_ok} = phi {ety} [ 0, %{prev_blk} ], [ {ld_raw}, %{ld_lbl} ]")
            cur_blk_label = join_lbl
        else:
            r_safe = next_ssa("mrsf")
            mem_tail_lines.append(f"  {r_safe} = select i1 {r_in}, i32 {raddr}, i32 0")
            as_num = _emit_mem_elem_ptr(m, r_safe, f"%mrd_p_{mi}_{p}")
            ld_raw = next_ssa("mrld")
            mem_tail_lines.append(f"  {ld_raw} = load {ety}, ptr addrspace({as_num}) %mrd_p_{mi}_{p}, align {eal}")
            mem_tail_lines.append(f"  {ld_ok} = select i1 {r_in}, {ety} {ld_raw}, {ety} 0")

        if mw < ebits:
            cur_val = next_ssa("mrtr")
            mem_tail_lines.append(f"  {cur_val} = trunc {ety} {ld_ok} to i{mw}")
        else:
            cur_val = ld_ok

        # Apply RD_EN and RD_SRST respecting RD_CE_OVER_SRST, then gate on per-domain RD_CLK enable
        rd_dst = next_ssa("mrcnd") if rd_clk_en is not None else f"%mem_rd_next_{mi}_{p}"
        if en_v is not None and sr_v is not None:
            if ce_over_srst:
                m1 = next_ssa("mrsr")
                mem_tail_lines.append(f"  {m1} = select i1 {sr_v}, i{mw} {srst_val}, i{mw} {cur_val}")
                mem_tail_lines.append(f"  {rd_dst} = select i1 {en_v}, i{mw} {m1}, i{mw} %mem_rd_{mi}_{p}")
            else:
                m1 = next_ssa("mren")
                mem_tail_lines.append(f"  {m1} = select i1 {en_v}, i{mw} {cur_val}, i{mw} %mem_rd_{mi}_{p}")
                mem_tail_lines.append(f"  {rd_dst} = select i1 {sr_v}, i{mw} {srst_val}, i{mw} {m1}")
        elif en_v is not None:
            mem_tail_lines.append(f"  {rd_dst} = select i1 {en_v}, i{mw} {cur_val}, i{mw} %mem_rd_{mi}_{p}")
        elif sr_v is not None:
            mem_tail_lines.append(f"  {rd_dst} = select i1 {sr_v}, i{mw} {srst_val}, i{mw} {cur_val}")
        else:
            mem_tail_lines.append(f"  {rd_dst} = or i{mw} {cur_val}, 0")
        if rd_clk_en is not None:
            mem_tail_lines.append(
                f"  %mem_rd_next_{mi}_{p} = select i1 {rd_clk_en}, i{mw} {rd_dst}, i{mw} %mem_rd_{mi}_{p}"
            )

    for m in mem_meta:
        mi, sz, off, mw, abits = m["m_idx"], m["size"], m["offset"], m["width"], m["abits"]
        c = m["cell"]
        wr_label = f"mem_wr_{mi}"
        rd_label = f"mem_rd_{mi}"
        trans_mask = m["rd_trans_mask"]
        sync_ports = [p for p in range(m["rd_ports"]) if m["rd_sync_ports"][p]]
        pre_wr_ports = [p for p in sync_ports if not ((trans_mask >> p) & 1)]
        post_wr_ports = [p for p in sync_ports if ((trans_mask >> p) & 1)]

        # 1) Non-transparent (read-first) read ports execute BEFORE the write
        for p in pre_wr_ports:
            _emit_mem_read_port(m, p)

        # 2) Write port with address bounds check (accounting for non-zero OFFSET) and per-domain WR_CLK enable
        if m["wr_ports"] == 1:
            ety, ebits, eal = m["elem_ty"], m["elem_bits"], m["elem_align"]
            wr_clk_bits = c.connections.get("WR_CLK", [])
            wr_clk_en = _mem_clk_en(wr_clk_bits[0]) if wr_clk_bits else None
            wr_en_bits = c.connections["WR_EN"]
            all_same = all(b == wr_en_bits[0] for b in wr_en_bits)
            wr_addr = resize_val(assemble_bits(c.connections["WR_ADDR"]), 32, False)
            if off != 0:
                wr_addr_adj = next_ssa("mwadj")
                mem_tail_lines.append(f"  {wr_addr_adj} = sub i32 {wr_addr}, {off}")
                wr_addr = wr_addr_adj
            wr_data = resize_val(assemble_bits(c.connections["WR_DATA"]), ebits, False)
            wr_in = next_ssa("mwin")
            mem_tail_lines.append(f"  {wr_in} = icmp ult i32 {wr_addr}, {sz}")
            if all_same:
                wr_en1 = assemble_bits([wr_en_bits[0]])[0]
                wr_do = next_ssa("mwdo")
                mem_tail_lines.append(f"  {wr_do} = and i1 {wr_en1}, {wr_in}")
                if wr_clk_en is not None:
                    wr_do_ck = next_ssa("mwck")
                    mem_tail_lines.append(f"  {wr_do_ck} = and i1 {wr_do}, {wr_clk_en}")
                    wr_do = wr_do_ck
                mem_tail_lines.append(f"  br i1 {wr_do}, label %{wr_label}, label %{rd_label}")
                mem_tail_lines.append(f"{wr_label}:")
                as_num = _emit_mem_elem_ptr(m, wr_addr, f"%mwr_p_{mi}")
                mem_tail_lines.append(f"  store {ety} {wr_data}, ptr addrspace({as_num}) %mwr_p_{mi}, align {eal}")
                mem_tail_lines.append(f"  br label %{rd_label}")
                mem_tail_lines.append(f"{rd_label}:")
            else:
                wr_en_full = resize_val(assemble_bits(wr_en_bits), ebits, False)
                wr_any = next_ssa("mwany")
                wr_do = next_ssa("mwdo")
                mem_tail_lines.append(f"  {wr_any} = icmp ne {ety} {wr_en_full}, 0")
                mem_tail_lines.append(f"  {wr_do} = and i1 {wr_any}, {wr_in}")
                if wr_clk_en is not None:
                    wr_do_ck = next_ssa("mwck")
                    mem_tail_lines.append(f"  {wr_do_ck} = and i1 {wr_do}, {wr_clk_en}")
                    wr_do = wr_do_ck
                mem_tail_lines.append(f"  br i1 {wr_do}, label %{wr_label}, label %{rd_label}")
                mem_tail_lines.append(f"{wr_label}:")
                as_num = _emit_mem_elem_ptr(m, wr_addr, f"%mwr_p_{mi}")
                mem_tail_lines.append(f"  %mold_{mi} = load {ety}, ptr addrspace({as_num}) %mwr_p_{mi}, align {eal}")
                mem_tail_lines.append(f"  %mnot_{mi} = xor {ety} {wr_en_full}, -1")
                mem_tail_lines.append(f"  %mk_{mi} = and {ety} %mold_{mi}, %mnot_{mi}")
                mem_tail_lines.append(f"  %mn_{mi} = and {ety} {wr_data}, {wr_en_full}")
                mem_tail_lines.append(f"  %mm_{mi} = or {ety} %mk_{mi}, %mn_{mi}")
                mem_tail_lines.append(f"  store {ety} %mm_{mi}, ptr addrspace({as_num}) %mwr_p_{mi}, align {eal}")
                mem_tail_lines.append(f"  br label %{rd_label}")
                mem_tail_lines.append(f"{rd_label}:")
        else:
            mem_tail_lines.append(f"  br label %{rd_label}")
            mem_tail_lines.append(f"{rd_label}:")
        cur_blk_label = rd_label

        # 3) Transparent (write-first) read ports execute AFTER the write
        for p in post_wr_ports:
            _emit_mem_read_port(m, p)
        loop_back_label = cur_blk_label

    # 9. Build loop PHIs (skipping packed words offloaded to single-buffered SoA SMEM)
    phi_lines: list[str] = []
    for wi in range(len(pack_words)):
        if wi in smem_pack_slot:
            continue
        phi_lines.append(
            f"  %pack_q_{wi} = phi i32 [ {pack_init_exprs[wi]}, %init ], [ {pack_next_vars[wi]}, %{loop_back_label} ]"
        )
    for idx, pl in enumerate(dff_placement):
        if not pl.packed:
            nv_pair = dff_next_vars[idx]
            assert nv_pair is not None
            iv_expr = dff_init_exprs.get(idx, str(netlist.dff_init_value(dff_cells[idx])))
            phi_lines.append(
                f"  %dff_q_{idx} = phi i{pl.width} [ {iv_expr}, %init ], [ {nv_pair[0]}, %{loop_back_label} ]"
            )
    for m in mem_meta:
        mi, mw = m["m_idx"], m["width"]
        for p in range(m["rd_ports"]):
            if not m["rd_sync_ports"][p]:
                continue
            rd_iv = (m["rd_init_all"] >> (p * mw)) & ((1 << mw) - 1)
            phi_lines.append(
                f"  %mem_rd_{mi}_{p} = phi i{mw} [ {rd_iv}, %init ], [ %mem_rd_next_{mi}_{p}, %{loop_back_label} ]"
            )

    if vir_adapter is not None:
        verify_phi_lines.append(f"  %v_act_cnt = phi i32 [ 0, %init ], [ %v_act_cnt_next, %{loop_back_label} ]")
        verify_phi_lines.extend(vir_adapter.emit_loop_phis(loop_back_label))
        verify_done_lines.extend(vir_adapter.emit_done())


    has_verify = vir_adapter is not None
    if vir_adapter is not None:
        extra_kernel_params = (
            ",\n    ptr addrspace(1) %fail_rec,\n    ptr addrspace(1) %cov_counts,"
            "\n    i32 %inst_offset,\n    i32 %tape_inst_id,\n    ptr addrspace(1) %tape_out,"
            "\n    ptr addrspace(1) %chan_thresh,\n    ptr addrspace(1) %metric_counts"
        )
        gid_calc_lines = "  %local_gid = add i32 %off, %tid\n  %gid = add i32 %local_gid, %inst_offset"
        out_sig_idx_var = "%local_gid"
        if gmem_mem_bytes_per_inst > 0:
            extra_kernel_params += ",\n    ptr addrspace(1) %gmem_scratch"
        if mem_init_bytes > 0:
            extra_kernel_params += ",\n    ptr addrspace(1) %mem_init_buf"
    elif gmem_mem_bytes_per_inst > 0:
        extra_kernel_params = ",\n    i32 %inst_offset,\n    ptr addrspace(1) %gmem_scratch"
        if mem_init_bytes > 0:
            extra_kernel_params += ",\n    ptr addrspace(1) %mem_init_buf"
        gid_calc_lines = "  %local_gid = add i32 %off, %tid\n  %gid = add i32 %local_gid, %inst_offset"
        out_sig_idx_var = "%local_gid"
    else:
        extra_kernel_params = ",\n    ptr addrspace(1) %mem_init_buf" if mem_init_bytes > 0 else ""
        gid_calc_lines = "  %gid = add i32 %off, %tid"
        out_sig_idx_var = "%gid"
    pre_init_ir = ("\n" + "\n".join(pre_init_blocks)) if pre_init_blocks else ""
    done_tail = "\n".join(verify_done_lines) if has_verify else "  br label %exit"
    entry_allocas = "\n".join(vir_adapter.emit_entry_allocas()) if vir_adapter is not None else ""
    entry_pre_bounds = "\n".join(entry_pre_bounds_lines)
    oob_label = "oob_done" if (vir_adapter is not None and vir_adapter.needs_block_barrier) else "exit"

    if mid_reset_prob > 0.0:
        mr_thresh = min(0xFFFFFFFF, max(1, int(round(mid_reset_prob * 4294967296.0))))
        reset_bit_line = (
            f"  %mr_rng = call fastcc i32 @rtljet_philox4x32_10(i32 %cyc, i32 {MID_RESET_STREAM_KEY}, i32 %base_seed, i32 %gid)\n"
            f"  %mr_hit = icmp ult i32 %mr_rng, {mr_thresh}\n"
            f"  %mr_not_act = xor i1 %is_active, 1\n"
            f"  %eff_reset = or i1 %mr_not_act, %mr_hit\n"
            + (
                "  %in_reset_bit = xor i1 %eff_reset, 1"
                if rst_low
                else "  %in_reset_bit = or i1 %eff_reset, 0"
            )
        )
    else:
        reset_bit_line = (
            "  %eff_reset = xor i1 %is_active, 1\n"
            + (
                "  %in_reset_bit = or i1 %is_active, 0"
                if rst_low
                else "  %in_reset_bit = or i1 %eff_reset, 0"
            )
        )

    use_warp_early_exit = bool(vir_adapter is not None and vir_adapter.vir.stop_on_all_done)
    if use_warp_early_exit:
        assert vir_adapter is not None
        warp_vote_decls = (
            "declare i32 @llvm.nvvm.vote.ballot.sync(i32, i1) convergent nounwind\n"
            "declare i1 @llvm.nvvm.vote.all.sync(i32, i1) convergent nounwind\n"
        )
        warp_mask_lines = (
            "  %w_base = and i32 %tid, -32\n"
            "  %w_rem = sub i32 %bdim, %w_base\n"
            "  %w_full = icmp uge i32 %w_rem, 32\n"
            "  %w_rem_safe = select i1 %w_full, i32 0, i32 %w_rem\n"
            "  %w_sh = shl i32 1, %w_rem_safe\n"
            "  %w_part = sub i32 %w_sh, 1\n"
            "  %w_entry_mask = select i1 %w_full, i32 -1, i32 %w_part\n"
            "  %w_loop_mask = call i32 @llvm.nvvm.vote.ballot.sync(i32 %w_entry_mask, i1 %in_bounds)\n"
        )
        warp_init_lines = "  %w_no_tape = icmp eq ptr addrspace(1) %tape_out, null\n"
        loop_branch_lines = (
            f"  %w_all_frz = call i1 @llvm.nvvm.vote.all.sync(i32 %w_loop_mask, i1 {vir_adapter._lane_frozen_next})\n"
            "  %w_early_stop = and i1 %w_no_tape, %w_all_frz\n"
            "  %w_not_stop = xor i1 %w_early_stop, 1\n"
            "  %keep_go = and i1 %cont, %w_not_stop\n"
            "  br i1 %keep_go, label %loop, label %done"
        )
    else:
        warp_vote_decls = ""
        warp_mask_lines = ""
        warp_init_lines = ""
        loop_branch_lines = "  br i1 %cont, label %loop, label %done"

    clk_en_block = ("\n".join(clk_en_lines) + "\n") if clk_en_lines else ""
    vir_tag = f" default_undriven={verification_ir.default_undriven}" if verification_ir is not None else ""
    ll = f"""; RTLJet Word-Level NVPTX64 Kernel (pack={enable_pack}, shmem={enable_shmem})
; Module: {netlist.module_name} | comb={len(topo_comb)} dffs={len(dff_cells)} pack_words={len(pack_words)} mems={len(mem_meta)}{vir_tag}
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

{shmem_globals}

{golden_ir_block}

{emit_philox_llvm_helper()}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone
declare void @llvm.nvvm.barrier0() convergent nounwind
{warp_vote_decls}declare i32 @llvm.ctpop.i32(i32) nounwind readnone
declare i64 @llvm.ctpop.i64(i64) nounwind readnone

define ptx_kernel void @{kernel_name}(
    i32 %num_instances,
    i32 %num_cycles,
    i32 %base_seed,
    ptr addrspace(1) %out_sig{extra_kernel_params}
) nounwind {{
entry:
{entry_allocas}
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %off = mul i32 %bid, %bdim
{gid_calc_lines}
  %in_bounds = icmp ult i32 %gid, %num_instances
{entry_pre_bounds}
{warp_mask_lines}  br i1 %in_bounds, label %{entry_init_label}, label %{oob_label}
{pre_init_ir}
init:
  %seed0 = xor i32 %gid, %base_seed
  %total_cyc = add i32 %num_cycles, {reset_cycles}
{warp_init_lines}{chr(10).join(shmem_init_lines)}
  br label %loop

loop:
  %cyc = phi i32 [ 0, %init ], [ %cyc_next, %{loop_back_label} ]
  %sig = phi i32 [ {SIG_INIT}, %init ], [ {sig_next}, %{loop_back_label} ]
{chr(10).join(phi_lines)}
{chr(10).join(verify_phi_lines)}

  %is_active = icmp uge i32 %cyc, {reset_cycles}
{reset_bit_line}
{clk_en_block}{chr(10).join(dff_smem_load_lines)}
{chr(10).join(input_gen_lines)}

{chr(10).join(body_lines)}

{chr(10).join(dff_smem_store_lines)}
{chr(10).join(mem_tail_lines)}

  %cyc_next = add i32 %cyc, 1
  %cont = icmp ult i32 %cyc_next, %total_cyc
{loop_branch_lines}

done:
  %gid64 = zext i32 {out_sig_idx_var} to i64
  %p_sig = getelementptr inbounds i32, ptr addrspace(1) %out_sig, i64 %gid64
  store i32 {sig_next}, ptr addrspace(1) %p_sig, align 4
{done_tail}

exit:
  ret void
}}
"""

    if vir_adapter is not None and vir_adapter._linked_extra_modules:
        from rtljet.compiler.nvptx import link_gpu_llvm_modules

        ll = link_gpu_llvm_modules(
            ll, vir_adapter._linked_extra_modules, kernel_name=kernel_name, deadline=deadline
        )

    ff_bits = sum(len(d.connections["Q"]) for d in dff_cells)
    return EmitResult(
        llvm_ir=ll,
        mode="word",
        kernel_name=kernel_name,
        comb_cells=len(topo_comb),
        dff_cells=len(dff_cells),
        ff_bits=ff_bits,
        lop3_count=0,
        pack_words=len(pack_words),
        uniform_pack_words=uniform_pack_words,
        mem_cells=len(mem_meta),
        shmem_bytes=total_shmem_bytes,
        clock_port=clk_name,
        reset_port=rst_name,
        reset_active_low=rst_low,
        clock_aliases=dict(netlist.clock_aliases),
        reset_aliases=dict(netlist.reset_aliases),
        clocks=dict(netlist.clocks),
        gmem_mem_bytes_per_inst=gmem_mem_bytes_per_inst,
        mem_placements=tuple(mem_placements_list),
        mem_init_blob=mem_init_blob,
        mem_init_bytes=mem_init_bytes,
    )
