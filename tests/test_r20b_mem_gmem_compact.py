"""R20b-mem tests: Compact narrow-RAM ($mem_v2 i8/i16/i32) + SMEM-first / coalesced GMEM spill."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from rtljet.compiler.capabilities import (
    CUDA_STATIC_SMEM_LIMIT_BYTES,
    mem_elem_bytes,
    plan_mem_v2_storage,
)
from rtljet.compiler.nvptx import compile_design
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.inspect import inspect_netlist
from rtljet.frontend.netlist import CellInfo, Netlist, PortInfo, load_yosys_json
from rtljet.frontend.yosys import find_yosys, synthesize_design
from rtljet.repro.tape import export_gpu_tape, replay_tape_verilator
from rtljet.repro.verilator import verify_parity
from rtljet.runtime.cuda import CudaContext, check_vram_budget, detect_gpu
from rtljet.verify import Bench, CudaScratchPool

HAS_FULL_STACK = bool(
    find_yosys()
    and shutil.which("verilator")
    and shutil.which("opt")
    and shutil.which("llc")
    and detect_gpu()
)


def _synth_mem_netlist(tmp_path: Path, sv: str, top: str) -> Netlist:
    sv_path = tmp_path / f"{top}.sv"
    sv_path.write_text(sv, encoding="utf-8")
    res = synthesize_design([sv_path], top, tmp_path / "synth", mode="word")
    return load_yosys_json(res.netlist_path, top=top)


def test_mem_elem_bytes_and_planner() -> None:
    assert mem_elem_bytes(1) == 1
    assert mem_elem_bytes(2) == 1
    assert mem_elem_bytes(8) == 1
    assert mem_elem_bytes(9) == 2
    assert mem_elem_bytes(16) == 2
    assert mem_elem_bytes(17) == 4
    assert mem_elem_bytes(32) == 4

    # Mixed design: big RAM listed first, small narrow RAM listed second.
    # Smallest-first greedy packing must keep small RAM in SMEM and spill big RAM to GMEM.
    plans, smem_b, gmem_bpi = plan_mem_v2_storage(
        [(512, 16), (32, 8), (600, 2)],
        block_size=128,
        base_shmem_bytes=0,
    )
    assert len(plans) == 3
    assert plans[1].storage == "smem"
    assert plans[1].elem_bytes == 1
    assert plans[1].smem_bytes == 32 * 128 * 1
    assert plans[0].storage == "gmem"
    assert plans[0].elem_bytes == 2
    assert plans[0].gmem_byte_offset == 0
    assert plans[0].gmem_bytes_per_inst == 1024
    assert plans[2].storage == "gmem"
    assert plans[2].elem_bytes == 1
    assert plans[2].gmem_byte_offset == 1024
    assert plans[2].gmem_bytes_per_inst == 600
    assert smem_b == 32 * 128 * 1
    assert smem_b <= CUDA_STATIC_SMEM_LIMIT_BYTES
    assert gmem_bpi == 1624  # 1024 + 600 (already 4-byte aligned)

    # Verify 4-byte alignment padding between odd-sized spilled i8 memories
    plans2, _, gmem_bpi2 = plan_mem_v2_storage(
        [(501, 8), (503, 16)],
        block_size=128,
    )
    assert plans2[0].storage == "gmem" and plans2[0].gmem_byte_offset == 0
    assert plans2[1].storage == "gmem" and plans2[1].gmem_byte_offset == 504  # 501 rounded to 4B
    assert gmem_bpi2 == ((504 + 503 * 2) + 3) & ~3

    # Verify odd block_size SMEM alignment rounding (8-byte conservative padding)
    plans3, smem_b3, _ = plan_mem_v2_storage([(3, 8)], block_size=3)
    assert plans3[0].storage == "smem"
    assert smem_b3 == 16  # 3*3*1 = 9 rounded up to 16


def test_bare_ptx_with_gmem_scratch_rejected(tmp_path: Path) -> None:
    from rtljet.runtime.runner import _resolve_kernel_spec

    ptx = tmp_path / "spilled.word_sm_89.ptx"
    ptx.write_text(
        ".visible .entry rtljet_sim_batch(\n"
        "  .param .u32 p0,\n  .param .u32 p1,\n  .param .u32 p2,\n  .param .u64 p3,\n  .param .u64 p4\n"
        ") { ret; }\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="launch via its .manifest.json"):
        _resolve_kernel_spec(ptx)


def test_emit_word_ir_compact_smem_and_loop_init(tmp_path: Path) -> None:
    if not find_yosys():
        pytest.skip("yosys not available")
    sv = """
module compact_smem_mems (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic [7:0] waddr,
    input  logic [7:0] raddr,
    input  logic [1:0] wd2,
    input  logic [11:0] wd12,
    output logic [1:0] rd2,
    output logic [11:0] rd12
);
    logic [1:0]  m2  [0:199]; // 200 x i8 @ bs=128 = 25600 B (fits SMEM via compact i8 + loop init!)
    logic [11:0] m12 [0:63];  // 64 x i16 @ bs=128 = 16384 B (fits SMEM via compact i16)
    always_ff @(posedge clk) begin
        if (we) begin
            m2[waddr]        <= wd2;
            m12[waddr[5:0]]  <= wd12;
        end
        if (!rst_n) begin
            rd2  <= 2'd0;
            rd12 <= 12'd0;
        end else begin
            rd2  <= m2[raddr];
            rd12 <= m12[raddr[5:0]];
        end
    end
endmodule
"""
    nl = _synth_mem_netlist(tmp_path, sv, "compact_smem_mems")
    assert len(nl.mem_cells) == 2
    emit = emit_word_ir(nl, block_size=128)
    assert emit.gmem_mem_bytes_per_inst == 0
    assert emit.shmem_bytes == 200 * 128 * 1 + 64 * 128 * 2
    assert emit.shmem_bytes <= CUDA_STATIC_SMEM_LIMIT_BYTES
    assert "[200 x [128 x i8]] undef, align 1" in emit.llvm_ir
    assert "[64 x [128 x i16]] undef, align 2" in emit.llvm_ir
    assert "smem_init_hdr_" in emit.llvm_ir
    assert "%gmem_scratch" not in emit.llvm_ir


def test_emit_word_ir_mixed_smem_and_gmem_spill(tmp_path: Path) -> None:
    if not find_yosys():
        pytest.skip("yosys not available")
    sv = """
module mixed_smem_gmem (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic [8:0] waddr,
    input  logic [8:0] raddr,
    input  logic [7:0] wd_s,
    input  logic [15:0] wd_g,
    output logic [7:0] rd_s,
    output logic [15:0] rd_g
);
    logic [15:0] big_ram   [0:511]; // 512 x 2B x 128 = 131072 B -> GMEM (1024 B/inst)
    logic [7:0]  small_ram [0:31];  // 32  x 1B x 128 = 4096 B   -> SMEM
    always_ff @(posedge clk) begin
        if (we) begin
            big_ram[waddr]        <= wd_g;
            small_ram[waddr[4:0]] <= wd_s;
        end
        if (!rst_n) begin
            rd_s <= 8'd0;
            rd_g <= 16'd0;
        end else begin
            rd_s <= small_ram[raddr[4:0]];
            rd_g <= big_ram[raddr];
        end
    end
endmodule
"""
    nl = _synth_mem_netlist(tmp_path, sv, "mixed_smem_gmem")
    emit = emit_word_ir(nl, block_size=128)
    assert emit.shmem_bytes == 32 * 128 * 1
    assert emit.gmem_mem_bytes_per_inst == 512 * 2
    assert "ptr addrspace(1) %gmem_scratch" in emit.llvm_ir
    storages = {p["size"]: p["storage"] for p in emit.mem_placements}
    assert storages == {32: "smem", 512: "gmem"}

    rep = inspect_netlist(nl, block_size=128)
    assert rep.simulatable is True
    assert rep.estimated_shmem_bytes == 32 * 128 * 1
    assert rep.estimated_gmem_mem_bytes_per_inst == 512 * 2
    assert not any("exceeds 48 KB CUDA limit" in w for w in rep.warnings)
    assert any("Global memory spill active" in w for w in rep.warnings)
    txt = rep.format_text()
    assert "gmem/inst~=1024 B" in txt
    assert rep.to_dict()["estimated_gmem_mem_bytes_per_inst"] == 1024


def test_vram_budget_check_rejects_oversized_allocation() -> None:
    class _FakeCtx:
        def get_mem_info(self) -> tuple[int, int]:
            return (100 * 1024 * 1024, 1024 * 1024 * 1024)  # 100 MiB free

    # Within 90% of 100 MiB -> OK
    check_vram_budget(_FakeCtx(), 50 * 1024 * 1024, bytes_per_inst=1024, instances=51200, block_size=128)  # type: ignore[arg-type]

    # Exceeds 90% of 100 MiB -> raises RTLJ_MEM_VRAM_BUDGET
    with pytest.raises(RuntimeError, match="RTLJ_MEM_VRAM_BUDGET"):
        check_vram_budget(_FakeCtx(), 95 * 1024 * 1024, bytes_per_inst=2048, instances=48640, block_size=128)  # type: ignore[arg-type]

    # Existing buffer already covers required_bytes -> OK (0 additional bytes)
    check_vram_budget(
        _FakeCtx(),  # type: ignore[arg-type]
        95 * 1024 * 1024,
        bytes_per_inst=2048,
        instances=48640,
        block_size=128,
        existing_bytes=95 * 1024 * 1024,
    )


def test_inspect_synthetic_spilled_mem_no_48k_wall() -> None:
    nl = Netlist(
        module_name="big_mem_synth",
        ports={
            "clk": PortInfo("clk", "input", [2]),
            "rst_n": PortInfo("rst_n", "input", [3]),
            "dout": PortInfo("dout", "output", [4, 5, 6, 7, 8, 9, 10, 11]),
        },
        comb_cells=[],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "m0",
                "$mem_v2",
                {
                    "WR_PORTS": 1,
                    "RD_PORTS": 1,
                    "WIDTH": 8,
                    "SIZE": 1024,
                    "ABITS": 10,
                    "WR_CLK_ENABLE": "1",
                    "WR_CLK_POLARITY": "1",
                    "RD_CLK_ENABLE": "1",
                    "RD_CLK_POLARITY": "1",
                },
                {
                    "WR_CLK": [2],
                    "RD_CLK": [2],
                    "RD_DATA": [4, 5, 6, 7, 8, 9, 10, 11],
                },
            )
        ],
    )
    rep = inspect_netlist(nl, block_size=128)
    assert rep.simulatable is True
    assert rep.estimated_shmem_bytes == 0
    assert rep.estimated_gmem_mem_bytes_per_inst == 1024
    assert not any("exceeds 48 KB CUDA limit" in w for w in rep.warnings)


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
def test_gpu_verilator_0diff_narrow_smem_and_mixed_gmem(tmp_path: Path) -> None:
    sv = """
module mixed_narrow_smem_gmem (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        we0,
    input  logic        we1,
    input  logic        we2,
    input  logic [9:0]  waddr,
    input  logic [9:0]  raddr,
    input  logic [1:0]  wd2,
    input  logic [7:0]  wd8,
    input  logic [11:0] wd12,
    output logic [1:0]  rd2_smem,
    output logic [1:0]  rd2_gmem,
    output logic [7:0]  rd8_smem,
    output logic [11:0] rd12_gmem
);
    logic [1:0]  m2_smem   [0:31];   // SMEM i8 (32 * 1 * 128 = 4096 B)
    logic [7:0]  m8_smem   [0:63];   // SMEM i8 (64 * 1 * 128 = 8192 B)
    logic [1:0]  m2_gmem   [0:511];  // GMEM i8 (512 * 1 * 128 = 65536 B > 48 KiB)
    logic [11:0] m12_gmem  [0:299];  // GMEM i16 (300 * 2 * 128 = 76800 B > 48 KiB, non-pow2 OOB!)

    always_ff @(posedge clk) begin
        if (we0) m2_smem[waddr[4:0]]  <= wd2;
        if (we1) m8_smem[waddr[5:0]]  <= wd8;
        if (we2) m2_gmem[waddr[8:0]]  <= wd2;
        if (we0 ^ we1) m12_gmem[waddr[8:0]] <= wd12;

        if (!rst_n) begin
            rd2_smem  <= 2'd0;
            rd2_gmem  <= 2'd0;
            rd8_smem  <= 8'd0;
            rd12_gmem <= 12'd0;
        end else begin
            rd2_smem  <= m2_smem[raddr[4:0]];
            rd2_gmem  <= m2_gmem[raddr[8:0]];
            rd8_smem  <= m8_smem[raddr[5:0]];
            rd12_gmem <= m12_gmem[raddr[8:0]];
        end
    end
endmodule
"""
    sv_path = tmp_path / "mixed_narrow_smem_gmem.sv"
    sv_path.write_text(sv, encoding="utf-8")
    art = compile_design([sv_path], top="mixed_narrow_smem_gmem", out_dir=tmp_path / "build", mode="word")
    assert art.stats["shmem_bytes"] == (32 + 64) * 128
    assert art.stats["gmem_mem_bytes_per_inst"] == 512 + 300 * 2

    rep = verify_parity(art.manifest, instances=256, cycles=250, seed=42)
    assert rep.passed, f"GPU vs Verilator mismatch: {rep.mismatches[:5]}"


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
def test_gpu_verilator_0diff_gmem_semantics_all_features(tmp_path: Path) -> None:
    """Exercise read-first, write-first, partial WR_EN bit-mask, RD_EN, RD_SRST, OFFSET, and OOB on GMEM."""
    sv = """
module gmem_semantics_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        re,
    input  logic [1:0]  wstrb,
    input  logic        we_wf,
    input  logic [9:0]  waddr,
    input  logic [9:0]  raddr,
    input  logic [15:0] wdata,
    output logic [15:0] rdata_rf_be,
    output logic [7:0]  rdata_wf_off
);
    // 1) Spilled 16-bit RAM with byte-enable (partial WR_EN), read-first, RD_EN, RD_SRST, non-pow2 OOB
    logic [15:0] mem_be [0:399]; // 400 x i16 -> 102400 B at bs=128 -> GMEM
    always_ff @(posedge clk) begin
        if (wstrb[0]) mem_be[waddr[8:0]][7:0]  <= wdata[7:0];
        if (wstrb[1]) mem_be[waddr[8:0]][15:8] <= wdata[15:8];
        if (!rst_n)
            rdata_rf_be <= 16'h0000;
        else if (re)
            rdata_rf_be <= mem_be[raddr[8:0]];
    end

    // 2) Spilled 8-bit RAM with non-zero OFFSET=64, non-pow2 SIZE=400, write-first (transparent)
    logic [7:0] mem_off [64:463]; // 400 x i8 -> 51200 B at bs=128 -> GMEM
    logic [8:0] raddr_q;
    always_ff @(posedge clk) begin
        if (we_wf)
            mem_off[waddr[8:0]] <= wdata[7:0];
        if (!rst_n)
            raddr_q <= 9'd64;
        else if (re)
            raddr_q <= raddr[8:0];
    end
    assign rdata_wf_off = mem_off[raddr_q];
endmodule
"""
    sv_path = tmp_path / "gmem_semantics_dut.sv"
    sv_path.write_text(sv, encoding="utf-8")
    art = compile_design([sv_path], top="gmem_semantics_dut", out_dir=tmp_path / "build", mode="word")
    assert art.stats["shmem_bytes"] == 0
    assert art.stats["gmem_mem_bytes_per_inst"] == 400 * 2 + 400 * 1
    assert len(art.stats["mem_placements"]) == 2
    assert all(p["storage"] == "gmem" for p in art.stats["mem_placements"])

    rep = verify_parity(art.manifest, instances=256, cycles=300, seed=1337)
    assert rep.passed, f"GPU vs Verilator mismatch: {rep.mismatches[:5]}"


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
def test_compiled_bench_gmem_repeated_runs_and_tape_v2_repro(tmp_path: Path) -> None:
    """Verify zero stale GMEM state across CompiledBench re-runs (CudaScratchPool) and .tape v2 repro."""
    sv = """
module gmem_bench_bug (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic [8:0] waddr,
    input  logic [8:0] raddr,
    input  logic [15:0] wdata,
    output logic [15:0] rdata
);
    logic [15:0] ram [0:511]; // 512 x i16 -> GMEM (1024 B/inst)
    always_ff @(posedge clk) begin
        if (we)
            ram[waddr] <= wdata;
        if (!rst_n)
            rdata <= 16'h0000;
        else
            rdata <= ram[raddr];
    end

    always_ff @(posedge clk) begin
        if (rst_n) begin
            // Triggerable failure on spilled GMEM readback
            assert (rdata[7:0] != 8'hA5);
        end
    end
endmodule
"""
    sv_path = tmp_path / "gmem_bench_bug.sv"
    sv_path.write_text(sv, encoding="utf-8")

    bench = Bench(sources=[sv_path], top="gmem_bench_bug", mode="word", reset_cycles=2)
    cb = bench.compile(out_dir=tmp_path / "bench_build")
    assert cb.gmem_mem_bytes_per_inst == 512 * 2

    with CudaContext(0) as ctx:
        pool = CudaScratchPool(ctx)
        try:
            r1 = cb.run(instances=512, cycles=200, seed=7, return_sigs=True, cuda_ctx=ctx, scratch_pool=pool)
            r2 = cb.run(instances=512, cycles=200, seed=99, return_sigs=True, cuda_ctx=ctx, scratch_pool=pool)
            # Re-run with seed=7 on the SAME CudaScratchPool: must be 100% bit-exact (zero stale GMEM state!)
            r3 = cb.run(instances=512, cycles=200, seed=7, return_sigs=True, cuda_ctx=ctx, scratch_pool=pool)
        finally:
            pool.close()

    assert r1.output_sigs == r3.output_sigs
    assert r1.output_sigs != r2.output_sigs
    assert r1.first_fail is not None, "Expected RTL assert to fire on spilled GMEM readback"
    assert r3.first_fail is not None
    assert r1.first_fail.instance_id == r3.first_fail.instance_id
    assert r1.first_fail.fail_cycle == r3.first_fail.fail_cycle

    # Export .tape v2 for the failing instance and replay on Verilator for 0-Diff parity
    ff = r1.first_fail
    tape_path = tmp_path / "gmem_fail.tape"
    hdr = export_gpu_tape(
        cb.manifest_path,
        instance_id=ff.instance_id,
        seed=ff.seed,
        cycles=200,
        tape_out=tape_path,
        expected_fail={
            "artifact_hash": cb.artifact_hash,
            "instance_id": ff.instance_id,
            "fail_cycle": ff.fail_cycle,
            "checker_id": ff.checker_id,
            "actual": ff.actual,
            "expected": ff.expected,
        },
    )
    assert hdr.instance_id == ff.instance_id
    vcd_path = tmp_path / "gmem_fail.vcd"
    replay_tape_verilator(
        cb.manifest_path,
        tape_path,
        waveform_out=vcd_path,
    )
    assert vcd_path.is_file() and vcd_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 10. R20b-opt: L2-Aware Wave Chunking, GMEM Enable-Gated Short-Circuit,
#     and Verilator 5.x -Wno-USEBEFOREDECL
# ---------------------------------------------------------------------------


def test_compute_gmem_wave_instances_l2_balancing() -> None:
    from rtljet.runtime.cuda import compute_gmem_wave_instances

    l2_32mb = 32 * 1024 * 1024
    # Fits within 65% of 32 MiB L2 (2048 * 6776 B = 13.2 MiB <= 20.8 MiB) -> 1 wave (no chunking)
    assert compute_gmem_wave_instances(2048, 128, 6776, l2_32mb) == 2048
    # Exceeds 65% of 32 MiB L2 (4096 * 6776 B = 26.5 MiB > 20.8 MiB) -> 2 balanced waves of 2048
    assert compute_gmem_wave_instances(4096, 128, 6776, l2_32mb) == 2048
    # Oversized per-instance GMEM (> L2) -> clamps to at least 1 block (128)
    assert compute_gmem_wave_instances(300, 128, 40 * 1024 * 1024, l2_32mb) == 128
    # No GMEM spill -> unchanged
    assert compute_gmem_wave_instances(65536, 128, 0, l2_32mb) == 65536


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires GPU + Yosys + LLVM + Verilator")
def test_gmem_enable_gated_short_circuit_and_wave_chunking_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet
    import rtljet.runtime.runner as runner_mod
    import rtljet.verify.bench as bench_mod

    sv_path = tmp_path / "gmem_wave_dut.sv"
    sv_path.write_text(
        "module gmem_wave_dut(\n"
        "  input logic clk, input logic rst,\n"
        "  input logic we, input logic re,\n"
        "  input logic [8:0] wa, input logic [8:0] ra,\n"
        "  input logic [15:0] wd, output logic [15:0] q\n"
        ");\n"
        "  logic [15:0] mem [0:511];\n"
        "  always_ff @(posedge clk) begin\n"
        "    if (we) mem[wa] <= wd;\n"
        "    if (rst) q <= 16'h0;\n"
        "    else if (re) q <= mem[ra];\n"
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )

    # 1) Verify enable-gated GMEM read short-circuit IR is emitted (conditional diamond before addrspace(1) load)
    sim = rtljet.compile(sv_path, top="gmem_wave_dut", out_dir=tmp_path / "build", mode="word", block_size=128)
    ll_files = list((tmp_path / "build").glob("*.ll"))
    assert ll_files, "Expected emitted .ll file"
    ll_text = ll_files[0].read_text(encoding="utf-8")
    assert "mem_rdld_0_0:" in ll_text and "mem_rdjoin_0_0:" in ll_text

    # 2) run_batch: single-wave vs forced 3-wave (128/wave for 300 instances) must be 100% bit-identical
    r_single = sim.run(instances=300, cycles=80, seed=42)
    monkeypatch.setattr(runner_mod, "compute_gmem_wave_instances", lambda inst, bs, bpi, l2: min(inst, 128))
    r_chunked = sim.run(instances=300, cycles=80, seed=42)
    assert r_chunked.signatures == r_single.signatures
    assert r_chunked.xor_checksum == r_single.xor_checksum

    # 3) Bench.run: single-wave vs forced multi-wave must be 100% bit-identical (including first-fail & sigs)
    tb = Bench(sources=[sv_path], top="gmem_wave_dut", mode="word", reset_cycles=2)
    tb.cover("re_hi", "re == 1")
    tb.assert_always("no_deadbeef", "q != 0x0001")
    cb = tb.compile(out_dir=tmp_path / "bench_wave")
    b_single = cb.run(instances=300, cycles=80, seed=42, return_sigs=True)
    monkeypatch.setattr(bench_mod, "compute_gmem_wave_instances", lambda inst, bs, bpi, l2: min(inst, 128))
    b_chunked = cb.run(instances=300, cycles=80, seed=42, return_sigs=True)
    assert b_chunked.output_sigs == b_single.output_sigs
    assert b_chunked.failed_instances == b_single.failed_instances
    assert (b_chunked.first_fail.instance_id if b_chunked.first_fail else None) == (
        b_single.first_fail.instance_id if b_single.first_fail else None
    )
    assert (b_chunked.first_fail.fail_cycle if b_chunked.first_fail else None) == (
        b_single.first_fail.fail_cycle if b_single.first_fail else None
    )
    assert b_chunked.coverage == b_single.coverage


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires GPU + Yosys + LLVM + Verilator")
def test_verilator_usebeforedecl_parity(tmp_path: Path) -> None:
    import rtljet

    """Verilog-2001 signal used before wire declaration (Verilator 5.x USEBEFOREDECL) compiles & passes 0-Diff."""
    v_path = tmp_path / "usebeforedecl_dut.v"
    v_path.write_text(
        "module usebeforedecl_dut(\n"
        "  input clk, input rst, input [7:0] a, output reg [7:0] y\n"
        ");\n"
        "  always @(posedge clk) begin\n"
        "    if (rst) y <= 8'h0;\n"
        "    else y <= late_wire;\n"
        "  end\n"
        "  wire [7:0] late_wire = a ^ 8'hA5;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    sim = rtljet.compile(v_path, top="usebeforedecl_dut", out_dir=tmp_path / "ubd_build", mode="word")
    parity = verify_parity(sim.manifest_path, instances=64, cycles=50, seed=11)
    assert parity.passed, f"GPU vs Verilator mismatch: {parity.mismatches[:5]}"
