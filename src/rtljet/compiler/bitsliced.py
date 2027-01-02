"""32-way Bit-Sliced + lop3.b32 LLVM NVPTX64 backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rtljet.compiler.prng import MAX_BS_IN_BANKS, bs_input_triple, emit_philox_llvm_helper
from rtljet.compiler.stimulus import RAND_INIT_C0
from rtljet.frontend.netlist import BITSLICED_DFF_TYPES, Netlist, parse_param_int

if TYPE_CHECKING:
    from rtljet.verify.ir import VerificationIR


@dataclass(frozen=True)
class EmitResult:
    llvm_ir: str
    mode: str
    kernel_name: str
    comb_cells: int
    dff_cells: int
    ff_bits: int
    lop3_count: int
    pack_words: int
    uniform_pack_words: int
    mem_cells: int
    shmem_bytes: int
    clock_port: str | None
    reset_port: str | None
    reset_active_low: bool
    clock_aliases: dict[str, str] = field(default_factory=dict)
    reset_aliases: dict[str, str] = field(default_factory=dict)
    clocks: dict[str, tuple[int, int]] = field(default_factory=dict)
    gmem_mem_bytes_per_inst: int = 0
    mem_placements: tuple[dict[str, Any], ...] = ()
    mem_init_blob: bytes = b""
    mem_init_bytes: int = 0


def _parse_bs_dff_kind(cell_type: str) -> tuple[bool, bool, bool, bool, int]:
    """Return (has_en, en_active_high, has_rst, rst_active_high, rst_val) for a $_*DFF* cell."""
    # Examples: $_DFF_P_, $_DFFE_PP_, $_DFF_PN0_, $_DFFE_PN0P_, $_SDFF_PP1_, $_SDFFE_PN1N_
    has_en = "DFFE" in cell_type
    en_high = True
    if has_en:
        # Last letter before trailing '_' indicates enable polarity ('P' or 'N')
        en_high = cell_type.endswith("P_")

    has_rst = False
    rst_high = True
    rst_val = 0
    # Reset-bearing cells contain a digit '0' or '1' (reset value) preceded by 'P' or 'N' (polarity)
    for idx, ch in enumerate(cell_type):
        if ch in ("0", "1") and idx > 0 and cell_type[idx - 1] in ("P", "N"):
            has_rst = True
            rst_high = cell_type[idx - 1] == "P"
            rst_val = int(ch)
            break

    return has_en, en_high, has_rst, rst_high, rst_val


def emit_bitsliced_ir(
    netlist: Netlist,
    *,
    clock_port: str | None = None,
    reset_port: str | None = None,
    reset_active_low: bool | None = None,
    reset_cycles: int = 2,
    kernel_name: str = "rtljet_sim_batch",
    verification_ir: VerificationIR | None = None,
    random_init: bool = False,
) -> EmitResult:
    """Emit a 32-way bit-sliced NVPTX64 LLVM IR kernel with lop3.b32 instructions."""
    if netlist.mem_cells:
        raise ValueError(
            f"Bit-sliced backend does not support $mem_v2 cells ({len(netlist.mem_cells)} found); "
            "use mode='word' instead."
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
    bs_adapter = None
    if verification_ir is not None:
        from rtljet.verify.bitsliced_adapter import BitslicedVerifyAdapter

        reset_cycles = verification_ir.reset_cycles
        bs_adapter = BitslicedVerifyAdapter(verification_ir)
        bs_adapter.validate(netlist, clk_name, rst_name)
    topo_comb = netlist.topo_sort_comb()

    ssa_idx = 0

    def next_ssa(prefix: str = "v") -> str:
        nonlocal ssa_idx
        name = f"%{prefix}_{ssa_idx}"
        ssa_idx += 1
        return name

    body_lines: list[str] = []
    bit_var: dict[int, str] = {}
    lop3_count = 0

    def get_bit(b: int | str) -> str:
        if not isinstance(b, int):
            return "-1" if b == "1" else "0"
        v = bit_var.get(b)
        if v is None:
            raise ValueError(f"Undriven net bit {b} in '{netlist.module_name}'")
        return v

    def emit_lop3(a: str, b: str, c: str, imm: int) -> str:
        nonlocal lop3_count
        r = next_ssa("l3")
        body_lines.append(
            f'  {r} = call i32 asm "lop3.b32 $0, $1, $2, $3, $4;", '
            f'"=r,r,r,r,n"(i32 {a}, i32 {b}, i32 {c}, i32 {imm & 0xFF}) nounwind readnone'
        )
        lop3_count += 1
        return r

    # 1. Bind input ports (independent keyed 32-bit bit-plane banks up to MAX_BS_IN_BANKS * 32 bits)
    clk_ports = netlist.all_clock_port_names(clk_name)
    rst_ports = netlist.all_reset_port_names(rst_name)
    if verification_ir is not None and verification_ir.default_undriven == "zero":
        num_in_banks = 0
    else:
        total_undriven_in_bits = 0
        for port in sorted(netlist.input_ports, key=lambda p: p.name):
            if port.name in clk_ports or port.name in rst_ports:
                continue
            total_undriven_in_bits += port.width
        num_in_banks = min(MAX_BS_IN_BANKS, max(1, (total_undriven_in_bits + 31) // 32))

    def _in_bank_plane(bank: int, bit: int) -> str:
        return f"%lfsr_cur_{bit}" if bank == 0 else f"%lfsr_b{bank}_cur_{bit}"

    if bs_adapter is not None:
        bs_adapter.emit_inputs(
            netlist, clk_name, rst_name, bit_var, body_lines, next_ssa, emit_lop3, num_in_banks=num_in_banks
        )
    else:
        in_bit_cursor = 0
        for port in sorted(netlist.input_ports, key=lambda p: p.name):
            if port.name in clk_ports:
                continue
            if port.name in rst_ports:
                for b in port.bits:
                    if isinstance(b, int):
                        bit_var[b] = "%in_reset_vec"
                continue
            for b in port.bits:
                if isinstance(b, int):
                    bank_idx = in_bit_cursor // 32
                    if bank_idx < num_in_banks:
                        bit_var[b] = _in_bank_plane(bank_idx, in_bit_cursor & 31)
                    else:
                        i0, i1, i2 = bs_input_triple(in_bit_cursor)
                        bit_var[b] = emit_lop3(f"%lfsr_cur_{i0}", f"%lfsr_cur_{i1}", f"%lfsr_cur_{i2}", 0x96)
                in_bit_cursor += 1

    # 2. Bind DFF Q outputs to loop PHIs (with pre-comb async-reset visibility)
    for idx, dff in enumerate(netlist.dff_cells):
        if dff.cell_type not in BITSLICED_DFF_TYPES:
            raise ValueError(
                f"Bit-sliced backend expects gate-level $_DFF_* cells, got {dff.cell_type!r} ({dff.name}); "
                "synthesize with mode='bitsliced' instead of mode='word'"
            )
        q_bits = dff.connections.get("Q", [])
        if len(q_bits) != 1:
            raise ValueError(
                f"Bit-sliced backend expects 1-bit DFFs, got {dff.cell_type} width={len(q_bits)} ({dff.name})"
            )
        if isinstance(q_bits[0], int):
            qv = f"%dff_q_{idx}"
            _, _, has_rst, rst_high, rst_val = _parse_bs_dff_kind(dff.cell_type)
            is_async_rst = has_rst and not dff.cell_type.startswith("$_SDFF")
            if is_async_rst:
                rv = get_bit(dff.connections["R"][0])
                if not rst_high and rst_val == 0:
                    qvis = next_ssa("arn0")
                    body_lines.append(f"  {qvis} = and i32 {qv}, {rv}")
                elif not rst_high and rst_val == 1:
                    qvis = emit_lop3(qv, rv, "0", 0xF3)
                elif rst_high and rst_val == 0:
                    qvis = emit_lop3(qv, rv, "0", 0x30)
                else:
                    qvis = next_ssa("arp1")
                    body_lines.append(f"  {qvis} = or i32 {qv}, {rv}")
                bit_var[q_bits[0]] = qvis
            else:
                bit_var[q_bits[0]] = qv

    # 2b. Bind $initstate cells (cyc == 0 -> all-1s 32-lane vector) before comb cells
    _, _, _, _, initstate_cells = netlist.classified_formal_cells()
    if initstate_cells:
        is_i1 = next_ssa("initst1")
        is_vec = next_ssa("initstv")
        body_lines.append(f"  {is_i1} = icmp eq i32 %cyc, 0")
        body_lines.append(f"  {is_vec} = sext i1 {is_i1} to i32")
        for isc in initstate_cells:
            for b in isc.connections.get("Y", []):
                if isinstance(b, int):
                    bit_var[b] = is_vec

    # 3. Emit combinational cells
    for cell in topo_comb:
        t = cell.cell_type
        y_bits = cell.connections.get("Y", [])
        if t == "$lut":
            a_bits = cell.connections["A"]
            w = len(a_bits)
            lut_val = parse_param_int(cell.parameters.get("LUT", 0))
            if w == 1:
                a0 = get_bit(a_bits[0])
                if lut_val == 0:
                    yv = "0"
                elif lut_val == 1:
                    yv = next_ssa("not")
                    body_lines.append(f"  {yv} = xor i32 {a0}, -1")
                elif lut_val == 2:
                    yv = a0
                else:
                    yv = "-1"
            elif w == 2:
                c0 = get_bit(a_bits[0])
                b0 = get_bit(a_bits[1])
                imm = (lut_val & 0xF) | ((lut_val & 0xF) << 4)
                yv = emit_lop3("0", b0, c0, imm)
            elif w == 3:
                c0 = get_bit(a_bits[0])
                b0 = get_bit(a_bits[1])
                a0 = get_bit(a_bits[2])
                yv = emit_lop3(a0, b0, c0, lut_val & 0xFF)
            else:
                raise ValueError(f"Unsupported $lut width {w} in cell {cell.name}; run 'abc -lut 3'")
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t in ("$mux", "$_MUX_"):
            s = get_bit(cell.connections["S"][0])
            a_bits = cell.connections["A"]
            b_bits = cell.connections["B"]
            for i, yb in enumerate(y_bits):
                yv = emit_lop3(s, get_bit(b_bits[i]), get_bit(a_bits[i]), 0xCA)
                if isinstance(yb, int):
                    bit_var[yb] = yv
        elif t == "$_NOT_":
            yv = next_ssa("not")
            body_lines.append(f"  {yv} = xor i32 {get_bit(cell.connections['A'][0])}, -1")
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_AND_":
            yv = next_ssa("and")
            body_lines.append(
                f"  {yv} = and i32 {get_bit(cell.connections['A'][0])}, {get_bit(cell.connections['B'][0])}"
            )
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_OR_":
            yv = next_ssa("or")
            body_lines.append(
                f"  {yv} = or i32 {get_bit(cell.connections['A'][0])}, {get_bit(cell.connections['B'][0])}"
            )
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_XOR_":
            yv = next_ssa("xor")
            body_lines.append(
                f"  {yv} = xor i32 {get_bit(cell.connections['A'][0])}, {get_bit(cell.connections['B'][0])}"
            )
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_NAND_":
            yv = emit_lop3(get_bit(cell.connections["A"][0]), get_bit(cell.connections["B"][0]), "0", 0x3F)
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_NOR_":
            yv = emit_lop3(get_bit(cell.connections["A"][0]), get_bit(cell.connections["B"][0]), "0", 0x03)
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_XNOR_":
            yv = emit_lop3(get_bit(cell.connections["A"][0]), get_bit(cell.connections["B"][0]), "0", 0xC3)
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_ANDNOT_":
            yv = emit_lop3(get_bit(cell.connections["A"][0]), get_bit(cell.connections["B"][0]), "0", 0x30)
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        elif t == "$_ORNOT_":
            yv = emit_lop3(get_bit(cell.connections["A"][0]), get_bit(cell.connections["B"][0]), "0", 0xF3)
            if isinstance(y_bits[0], int):
                bit_var[y_bits[0]] = yv
        else:
            raise ValueError(f"Unsupported combinational cell in bit-sliced mode: {t} ({cell.name})")

    # 4. Compute DFF next-states
    dff_next_vars: list[str] = []
    for idx, dff in enumerate(netlist.dff_cells):
        has_en, en_high, has_rst, rst_high, rst_val = _parse_bs_dff_kind(dff.cell_type)
        dv = get_bit(dff.connections["D"][0])
        qv = f"%dff_q_{idx}"
        cur = dv
        if has_en:
            ev = get_bit(dff.connections["E"][0])
            cur = emit_lop3(ev, dv, qv, 0xCA if en_high else 0xAC)
        if has_rst:
            rv = get_bit(dff.connections["R"][0])
            if not rst_high and rst_val == 0:
                nxt = next_ssa("rn0")
                body_lines.append(f"  {nxt} = and i32 {cur}, {rv}")
                cur = nxt
            elif not rst_high and rst_val == 1:
                cur = emit_lop3(cur, rv, "0", 0xF3)
            elif rst_high and rst_val == 0:
                cur = emit_lop3(cur, rv, "0", 0x30)
            else:
                nxt = next_ssa("rp1")
                body_lines.append(f"  {nxt} = or i32 {cur}, {rv}")
                cur = nxt
        dff_next_vars.append(cur)

    # 4b. Optional VerificationIR post-comb hooks (assertions, coverpoints, waveform tape)
    verify_phi_lines: list[str] = []
    verify_done_lines: list[str] = []
    tape_lines: list[str] = []
    loop_back_label = "loop"
    if bs_adapter is not None:
        bs_adapter.emit_post_comb(netlist, get_bit, body_lines, next_ssa, emit_lop3)
        _, loop_back_label = bs_adapter.emit_tape_record(netlist, get_bit, tape_lines, next_ssa, start_label="loop")
        verify_phi_lines = bs_adapter.emit_loop_phis(loop_back_label)
        verify_done_lines = bs_adapter.emit_done_flush()

    # 5. Fold all output port bits into a 32-bit bit-sliced MISR signature
    #    Use strided lane mapping (j + (j // 32) * 7) & 31 to avoid symmetric 32b-aligned XOR cancellation.
    all_out_bits: list[int | str] = []
    for port in sorted(netlist.output_ports, key=lambda p: p.name):
        all_out_bits.extend(port.bits)

    lane_out_terms: list[list[str]] = [[] for _ in range(32)]
    for j, ob in enumerate(all_out_bits):
        lane = (j + (j // 32) * 7) & 31
        lane_out_terms[lane].append(get_bit(ob))

    misr_lines: list[str] = []
    fb1 = next_ssa("mfb1")
    fb = next_ssa("mfb")
    misr_lines.append(
        f'  {fb1} = call i32 asm "lop3.b32 $0, $1, $2, $3, $4;", '
        '"=r,r,r,r,n"(i32 %sig_31, i32 %sig_21, i32 %sig_1, i32 150) nounwind readnone'
    )
    misr_lines.append(f"  {fb} = xor i32 {fb1}, %sig_0")
    lop3_count += 1

    sig_next_vars: list[str] = []
    for k in range(32):
        prev_sig = fb if k == 0 else f"%sig_{k - 1}"
        # XOR-reduce [prev_sig] + lane_out_terms[k] using 3-input lop3 (0x96 = 150)
        terms = [prev_sig, *lane_out_terms[k]]
        while len(terms) >= 3:
            a, b, c = terms[0], terms[1], terms[2]
            tvar = next_ssa("mx3")
            misr_lines.append(
                f'  {tvar} = call i32 asm "lop3.b32 $0, $1, $2, $3, $4;", '
                f'"=r,r,r,r,n"(i32 {a}, i32 {b}, i32 {c}, i32 150) nounwind readnone'
            )
            lop3_count += 1
            terms = [tvar, *terms[3:]]
        if len(terms) == 2:
            cand = next_ssa("mx2")
            misr_lines.append(f"  {cand} = xor i32 {terms[0]}, {terms[1]}")
        else:
            cand = terms[0]
        sn = next_ssa("sn")
        misr_lines.append(f"  {sn} = select i1 %is_active, i32 {cand}, i32 %sig_{k}")
        sig_next_vars.append(sn)

    # 6. Independent 32-bit xorshift32 steps for each input PRNG bank (eliminates >32b LFSR correlation)
    xorshift_lines: list[str] = []
    lfsr_phi_lines: list[str] = []
    for bank in range(num_in_banks):
        pfx = "" if bank == 0 else f"b{bank}_"
        cur_p = [f"%lfsr_{pfx}cur_{b}" for b in range(32)]
        init_p = [f"%lfsr_{pfx}init_{b}" for b in range(32)]
        xs1: list[str] = []
        for b in range(32):
            if b >= 13:
                v = f"%xs1_{pfx}{b}"
                xorshift_lines.append(f"  {v} = xor i32 {cur_p[b]}, {cur_p[b - 13]}")
                xs1.append(v)
            else:
                xs1.append(cur_p[b])
        xs2: list[str] = []
        for b in range(32):
            if b + 17 < 32:
                v = f"%xs2_{pfx}{b}"
                xorshift_lines.append(f"  {v} = xor i32 {xs1[b]}, {xs1[b + 17]}")
                xs2.append(v)
            else:
                xs2.append(xs1[b])
        xs3: list[str] = []
        for b in range(32):
            if b >= 5:
                v = f"%lfsr_{pfx}nxt_{b}"
                xorshift_lines.append(f"  {v} = xor i32 {xs2[b]}, {xs2[b - 5]}")
                xs3.append(v)
            else:
                xs3.append(xs2[b])
        for b in range(32):
            lfsr_phi_lines.append(
                f"  {cur_p[b]} = phi i32 [ {init_p[b]}, %init_load_lfsr ], [ {xs3[b]}, %{loop_back_label} ]"
            )
    sig_phi_lines = [
        f"  %sig_{b} = phi i32 [ 0, %init_load_lfsr ], [ {sig_next_vars[b]}, %{loop_back_label} ]"
        for b in range(32)
    ]
    # Optional Philox random initial values for unreset 1-bit DFFs (bit-exact with word & Verilator)
    rinit_dff_lines: list[str] = []
    dff_init_exprs: list[str] = []
    if random_init:
        _, unreset_bit_map = netlist.unreset_dff_plan()
        for idx, dff in enumerate(netlist.dff_cells):
            qb = dff.connections["Q"][0]
            if isinstance(qb, int) and qb in unreset_bit_map:
                usig, bpos = unreset_bit_map[qb]
                c1 = (usig * 1009 + (bpos // 32)) & 0xFFFFFFFF
                bit_off = bpos % 32
                rinit_dff_lines.append(
                    f"  %dff_rinit_{idx} = call fastcc i32 @rtljet_bs_init_bit(i32 %base_seed, i32 %base_inst, i32 {c1}, i32 {bit_off})"
                )
                dff_init_exprs.append(f"%dff_rinit_{idx}")
            else:
                dff_init_exprs.append("-1" if netlist.dff_init_value(dff) else "0")
    else:
        dff_init_exprs = ["-1" if netlist.dff_init_value(dff) else "0" for dff in netlist.dff_cells]

    dff_phi_lines = [
        f"  %dff_q_{idx} = phi i32 [ {dff_init_exprs[idx]}, %init_load_lfsr ], [ {nv}, %{loop_back_label} ]"
        for idx, nv in enumerate(dff_next_vars)
    ]

    # Collect all keyed PRNG banks to initialize via @rtljet_bs_init_bank
    init_load_lines: list[str] = list(rinit_dff_lines)
    init_banks: list[tuple[str, int]] = []
    for bank in range(num_in_banks):
        pfx = "lfsr_init" if bank == 0 else f"lfsr_b{bank}_init"
        init_banks.append((pfx, bank))
    if bs_adapter is not None:
        init_banks.extend(bs_adapter.required_init_banks())
    for b_idx, (bpfx, skey) in enumerate(init_banks):
        init_load_lines.append(
            f"  call fastcc void @rtljet_bs_init_bank(i32 %base_seed, i32 %base_inst, i32 {skey & 0xFFFFFFFF}, ptr %tmp_seeds, ptr %tmp_bits)"
        )
        for b in range(32):
            init_load_lines.append(
                f"  %ilp_{b_idx}_{b} = getelementptr inbounds [32 x i32], ptr %tmp_bits, i32 0, i32 {b}"
            )
            init_load_lines.append(f"  %{bpfx}_{b} = load i32, ptr %ilp_{b_idx}_{b}, align 4")

    done_store_lines = []
    for b in range(32):
        done_store_lines.append(f"  %dsp_{b} = getelementptr inbounds [32 x i32], ptr %tmp_bits, i32 0, i32 {b}")
        done_store_lines.append(f"  store i32 {sig_next_vars[b]}, ptr %dsp_{b}, align 4")

    reset_vec_expr = (
        "  %in_reset_vec = select i1 %is_active, i32 -1, i32 0"
        if rst_low
        else "  %in_reset_vec = select i1 %is_active, i32 0, i32 -1"
    )

    extra_decls = (
        "declare i32 @llvm.ctpop.i32(i32) nounwind readnone\n"
        "declare i32 @llvm.cttz.i32(i32, i1) nounwind readnone\n"
        if bs_adapter is not None
        else ""
    )
    extra_params = (
        ",\n    ptr addrspace(1) %fail_rec,\n    ptr addrspace(1) %cov_counts,"
        "\n    i32 %inst_offset,\n    i32 %tape_inst_id,\n    ptr addrspace(1) %tape_out,"
        "\n    ptr addrspace(1) %chan_thresh,\n    ptr addrspace(1) %metric_counts"
        if bs_adapter is not None
        else ""
    )
    lane_mask_lines = (
        "  %rem_inst = sub i32 %num_instances, %base_inst\n"
        "  %full_blk = icmp uge i32 %rem_inst, 32\n"
        "  %rem_clamped = and i32 %rem_inst, 31\n"
        "  %sh_m = shl i32 1, %rem_clamped\n"
        "  %part_m = sub i32 %sh_m, 1\n"
        "  %lane_mask = select i1 %full_blk, i32 -1, i32 %part_m"
        if bs_adapter is not None
        else ""
    )
    after_out_label = "bv_post_out" if bs_adapter is not None else "exit"
    if bs_adapter is not None:
        base_inst_lines = (
            "  %local_base_inst = shl i32 %gid, 5\n"
            "  %base_inst = add i32 %local_base_inst, %inst_offset"
        )
        out_sig_store_idx = "  %out_local_idx = add i32 %local_base_inst, %ol\n  %out_idx64 = zext i32 %out_local_idx to i64"
    else:
        base_inst_lines = "  %base_inst = shl i32 %gid, 5"
        out_sig_store_idx = "  %out_idx64 = zext i32 %out_idx to i64"
    post_out_block = (
        "bv_post_out:\n" + "\n".join(verify_done_lines)
        if bs_adapter is not None
        else ""
    )

    vir_tag = f" default_undriven={verification_ir.default_undriven}" if verification_ir is not None else ""
    ll = f"""; RTLJet 32-Way Bit-Sliced NVPTX64 Kernel
; Module: {netlist.module_name} | comb={len(topo_comb)} dffs={len(netlist.dff_cells)} lop3={lop3_count}{vir_tag}
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

{emit_philox_llvm_helper()}

define internal fastcc void @rtljet_bs_init_bank(i32 %base_seed, i32 %base_inst, i32 %stream_key, ptr %tmp_seeds, ptr %tmp_bits) nounwind {{
entry:
  br label %seed_loop
seed_loop:
  %il = phi i32 [ 0, %entry ], [ %il_next, %seed_loop ]
  %inst_id = add i32 %base_inst, %il
  %s0 = call fastcc i32 @rtljet_philox4x32_10(i32 0, i32 %stream_key, i32 %base_seed, i32 %inst_id)
  %s0_z = icmp eq i32 %s0, 0
  %s_final = select i1 %s0_z, i32 2463534242, i32 %s0
  %sp = getelementptr inbounds [32 x i32], ptr %tmp_seeds, i32 0, i32 %il
  store i32 %s_final, ptr %sp, align 4
  %il_next = add i32 %il, 1
  %il_cont = icmp ult i32 %il_next, 32
  br i1 %il_cont, label %seed_loop, label %xpose_b
xpose_b:
  %xb = phi i32 [ 0, %seed_loop ], [ %xb_next, %xpose_b_end ]
  br label %xpose_l
xpose_l:
  %xl = phi i32 [ 0, %xpose_b ], [ %xl_next, %xpose_l ]
  %xacc = phi i32 [ 0, %xpose_b ], [ %xacc_next, %xpose_l ]
  %xsp = getelementptr inbounds [32 x i32], ptr %tmp_seeds, i32 0, i32 %xl
  %xsv = load i32, ptr %xsp, align 4
  %xsr = lshr i32 %xsv, %xb
  %xbt = and i32 %xsr, 1
  %xsl = shl i32 %xbt, %xl
  %xacc_next = or i32 %xacc, %xsl
  %xl_next = add i32 %xl, 1
  %xl_cont = icmp ult i32 %xl_next, 32
  br i1 %xl_cont, label %xpose_l, label %xpose_b_end
xpose_b_end:
  %xbp = getelementptr inbounds [32 x i32], ptr %tmp_bits, i32 0, i32 %xb
  store i32 %xacc_next, ptr %xbp, align 4
  %xb_next = add i32 %xb, 1
  %xb_cont = icmp ult i32 %xb_next, 32
  br i1 %xb_cont, label %xpose_b, label %done
done:
  ret void
}}

define internal fastcc i32 @rtljet_bs_init_bit(i32 %base_seed, i32 %base_inst, i32 %c1, i32 %bit_pos) nounwind {{
entry:
  br label %bloop
bloop:
  %bl = phi i32 [ 0, %entry ], [ %bl_next, %bloop ]
  %bacc = phi i32 [ 0, %entry ], [ %bacc_next, %bloop ]
  %binst = add i32 %base_inst, %bl
  %bw = call fastcc i32 @rtljet_philox4x32_10(i32 {RAND_INIT_C0}, i32 %c1, i32 %base_seed, i32 %binst)
  %bsh = lshr i32 %bw, %bit_pos
  %bbit = and i32 %bsh, 1
  %bsl = shl i32 %bbit, %bl
  %bacc_next = or i32 %bacc, %bsl
  %bl_next = add i32 %bl, 1
  %bcont = icmp ult i32 %bl_next, 32
  br i1 %bcont, label %bloop, label %bdone
bdone:
  ret i32 %bacc_next
}}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() nounwind readnone
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x() nounwind readnone
{extra_decls}
define ptx_kernel void @{kernel_name}(
    i32 %num_instances,
    i32 %num_cycles,
    i32 %base_seed,
    ptr addrspace(1) %out_sig{extra_params}
) nounwind {{
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %off = mul i32 %bid, %bdim
  %gid = add i32 %off, %tid
{base_inst_lines}
  %in_bounds = icmp ult i32 %base_inst, %num_instances
  br i1 %in_bounds, label %init, label %exit

init:
  %total_cyc = add i32 %num_cycles, {reset_cycles}
{lane_mask_lines}
  %tmp_seeds = alloca [32 x i32], align 4
  %tmp_bits = alloca [32 x i32], align 4
  br label %init_load_lfsr

init_load_lfsr:
{chr(10).join(init_load_lines)}
  br label %loop

loop:
  %cyc = phi i32 [ 0, %init_load_lfsr ], [ %cyc_next, %{loop_back_label} ]
{chr(10).join(lfsr_phi_lines)}
{chr(10).join(sig_phi_lines)}
{chr(10).join(dff_phi_lines)}
{chr(10).join(verify_phi_lines)}

  %is_active = icmp uge i32 %cyc, {reset_cycles}
{reset_vec_expr}

{chr(10).join(xorshift_lines)}

{chr(10).join(body_lines)}

{chr(10).join(misr_lines)}

{chr(10).join(tape_lines)}

  %cyc_next = add i32 %cyc, 1
  %cont = icmp ult i32 %cyc_next, %total_cyc
  br i1 %cont, label %loop, label %done

done:
{chr(10).join(done_store_lines)}
  br label %out_l

out_l:
  %ol = phi i32 [ 0, %done ], [ %ol_next, %out_l_end ]
  br label %out_b

out_b:
  %ob = phi i32 [ 0, %out_l ], [ %ob_next, %out_b ]
  %oacc = phi i32 [ 0, %out_l ], [ %oacc_next, %out_b ]
  %obp = getelementptr inbounds [32 x i32], ptr %tmp_bits, i32 0, i32 %ob
  %obv = load i32, ptr %obp, align 4
  %osr = lshr i32 %obv, %ol
  %obt = and i32 %osr, 1
  %osl = shl i32 %obt, %ob
  %oacc_next = or i32 %oacc, %osl
  %ob_next = add i32 %ob, 1
  %ob_cont = icmp ult i32 %ob_next, 32
  br i1 %ob_cont, label %out_b, label %out_l_store

out_l_store:
  %out_idx = add i32 %base_inst, %ol
  %out_ok = icmp ult i32 %out_idx, %num_instances
  br i1 %out_ok, label %out_do_store, label %out_l_end

out_do_store:
{out_sig_store_idx}
  %p_sig = getelementptr inbounds i32, ptr addrspace(1) %out_sig, i64 %out_idx64
  store i32 %oacc_next, ptr addrspace(1) %p_sig, align 4
  br label %out_l_end

out_l_end:
  %ol_next = add i32 %ol, 1
  %ol_cont = icmp ult i32 %ol_next, 32
  br i1 %ol_cont, label %out_l, label %{after_out_label}

{post_out_block}

exit:
  ret void
}}
"""

    return EmitResult(
        llvm_ir=ll,
        mode="bitsliced",
        kernel_name=kernel_name,
        comb_cells=len(topo_comb),
        dff_cells=len(netlist.dff_cells),
        ff_bits=len(netlist.dff_cells),
        lop3_count=lop3_count + 1,
        pack_words=0,
        uniform_pack_words=0,
        mem_cells=0,
        shmem_bytes=0,
        clock_port=clk_name,
        reset_port=rst_name,
        reset_active_low=rst_low,
        clock_aliases=dict(netlist.clock_aliases),
        reset_aliases=dict(netlist.reset_aliases),
    )
