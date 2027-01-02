"""W5-01 tests: Asynchronous-read $mem_v2 (RD_CLK_ENABLE[p] == 0) on SMEM and GMEM."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rtljet.compiler.nvptx import compile_design
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.inspect import inspect_netlist
from rtljet.frontend.netlist import (
    AsyncMemReadNode,
    CellInfo,
    Netlist,
    PortInfo,
    load_yosys_json,
)
from rtljet.frontend.yosys import find_yosys, synthesize_design
from rtljet.repro.tape import export_gpu_tape, replay_tape_verilator
from rtljet.repro.verilator import verify_parity
from rtljet.runtime.cuda import detect_gpu
from rtljet.verify import Bench

HAS_FULL_STACK = bool(
    find_yosys()
    and shutil.which("verilator")
    and shutil.which("opt")
    and shutil.which("llc")
    and detect_gpu()
)


def test_async_read_genuine_comb_loop_rejected() -> None:
    """RD_DATA -> comb -> RD_ADDR must be rejected as a genuine combinational loop."""
    nl = Netlist(
        module_name="async_loop_bad",
        ports={
            "clk": PortInfo("clk", "input", [2]),
            "we": PortInfo("we", "input", [3]),
            "wdata": PortInfo("wdata", "input", [4, 5, 6, 7]),
            "dout": PortInfo("dout", "output", [8, 9, 10, 11]),
        },
        comb_cells=[
            CellInfo(
                "$inv_addr",
                "$not",
                {"A_SIGNED": 0, "A_WIDTH": 4, "Y_WIDTH": 4},
                {"A": [8, 9, 10, 11], "Y": [12, 13, 14, 15]},
            )
        ],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "mem0",
                "$mem_v2",
                {
                    "WR_PORTS": 1,
                    "RD_PORTS": 1,
                    "WIDTH": 4,
                    "SIZE": 16,
                    "ABITS": 4,
                    "WR_CLK_ENABLE": "1",
                    "WR_CLK_POLARITY": "1",
                    "RD_CLK_ENABLE": "0",
                    "RD_CLK_POLARITY": "0",
                },
                {
                    "WR_CLK": [2],
                    "WR_EN": [3, 3, 3, 3],
                    "WR_ADDR": [12, 13, 14, 15],
                    "WR_DATA": [4, 5, 6, 7],
                    "RD_CLK": ["x"],
                    "RD_ADDR": [12, 13, 14, 15],
                    "RD_DATA": [8, 9, 10, 11],
                },
            )
        ],
    )
    with pytest.raises(ValueError, match="Combinational loop detected"):
        nl.topo_sort_comb_with_async_mem()
    rep = inspect_netlist(nl)
    assert rep.simulatable is False
    assert any("Combinational loop" in iss for iss in rep.issues)


def test_async_read_self_loop_rejected() -> None:
    """Direct RD_DATA -> RD_ADDR self-loop on async read port must be rejected."""
    nl = Netlist(
        module_name="async_self_loop",
        ports={
            "clk": PortInfo("clk", "input", [2]),
            "dout": PortInfo("dout", "output", [8, 9, 10, 11]),
        },
        comb_cells=[],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "mem0",
                "$mem_v2",
                {
                    "WR_PORTS": 0,
                    "RD_PORTS": 1,
                    "WIDTH": 4,
                    "SIZE": 16,
                    "ABITS": 4,
                    "RD_CLK_ENABLE": "0",
                },
                {
                    "RD_CLK": ["x"],
                    "RD_ADDR": [8, 9, 10, 11],
                    "RD_DATA": [8, 9, 10, 11],
                },
            )
        ],
    )
    with pytest.raises(ValueError, match="Combinational self-loop"):
        nl.topo_sort_comb_with_async_mem()


def test_async_read_to_wr_data_not_false_loop() -> None:
    """RD_DATA -> comb -> WR_DATA is sequential (write happens at posedge), NOT a comb loop."""
    nl = Netlist(
        module_name="async_rd_to_wr_ok",
        ports={
            "clk": PortInfo("clk", "input", [2]),
            "we": PortInfo("we", "input", [3]),
            "addr": PortInfo("addr", "input", [4, 5, 6, 7]),
            "dout": PortInfo("dout", "output", [12, 13, 14, 15]),
        },
        comb_cells=[
            CellInfo(
                "$inc",
                "$not",
                {"A_SIGNED": 0, "A_WIDTH": 4, "Y_WIDTH": 4},
                {"A": [8, 9, 10, 11], "Y": [12, 13, 14, 15]},
            )
        ],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "mem0",
                "$mem_v2",
                {
                    "WR_PORTS": 1,
                    "RD_PORTS": 1,
                    "WIDTH": 4,
                    "SIZE": 16,
                    "ABITS": 4,
                    "WR_CLK_ENABLE": "1",
                    "WR_CLK_POLARITY": "1",
                    "RD_CLK_ENABLE": "0",
                    "RD_CLK_POLARITY": "0",
                },
                {
                    "WR_CLK": [2],
                    "WR_EN": [3, 3, 3, 3],
                    "WR_ADDR": [4, 5, 6, 7],
                    "WR_DATA": [12, 13, 14, 15],
                    "RD_CLK": ["x"],
                    "RD_ADDR": [4, 5, 6, 7],
                    "RD_DATA": [8, 9, 10, 11],
                },
            )
        ],
    )
    order = nl.topo_sort_comb_with_async_mem()
    assert len(order) == 2
    assert isinstance(order[0], AsyncMemReadNode)
    assert isinstance(order[1], CellInfo) and order[1].name == "$inc"
    rep = inspect_netlist(nl)
    assert rep.simulatable is True
    emit = emit_word_ir(nl)
    assert emit.mem_cells == 1
    assert "%mard_p_0_0" in emit.llvm_ir


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
def test_async_mem_smem_and_gmem_0diff_and_tape_repro(tmp_path: Path) -> None:
    """End-to-end 0-Diff GPU vs Verilator + CPU vs GPU + .tape v2 on SMEM & GMEM async-read $mem_v2."""
    sv = """
module async_mem_smem_gmem (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        we0,
    input  logic        we1,
    input  logic [8:0]  waddr,
    input  logic [8:0]  raddr0,
    input  logic [8:0]  raddr1,
    input  logic [15:0] wdata,
    output logic [15:0] dout_smem,
    output logic [15:0] dout_gmem,
    output logic [15:0] dout_chain
);
    // 1) SMEM async-read RAM: 64 x 16b = 1024b -> >1024b? Make 96 x 16b = 1536b (stays $mem_v2, fits SMEM: 96*2*128=24576 B)
    logic [15:0] ram_smem [0:95];
    // 2) GMEM async-read RAM: 300 x 16b = 4800b (spills to GMEM: 300*2*128=76800 B > 48 KiB, non-pow2 OOB!)
    logic [15:0] ram_gmem [0:299];

    logic [15:0] rd_s0, rd_s1, rd_g;
    assign rd_s0 = (raddr0[6:0] < 7'd96) ? ram_smem[raddr0[6:0]] : 16'd0;
    // Chained async read: raddr1 XORed with rd_s0[5:0] feeds second async read port!
    wire [6:0] chain_addr = raddr1[6:0] ^ {1'b0, rd_s0[5:0]};
    assign rd_s1 = (chain_addr < 7'd96) ? ram_smem[chain_addr] : 16'd0;
    assign rd_g  = (raddr1 < 9'd300) ? ram_gmem[raddr1] : 16'd0;

    // Feedback from async read -> comb -> write data (must NOT be flagged as comb loop)
    always_ff @(posedge clk) begin
        if (we0 && (waddr[6:0] < 7'd96))
            ram_smem[waddr[6:0]] <= wdata ^ rd_s0;
        if (we1 && (waddr < 9'd300))
            ram_gmem[waddr] <= wdata + rd_g;
    end

    logic [15:0] acc;
    always_ff @(posedge clk) begin
        if (!rst_n) acc <= 16'd0;
        else        acc <= acc ^ rd_s0 ^ rd_g;
    end

    assign dout_smem  = rd_s0 ^ acc;
    assign dout_gmem  = rd_g;
    assign dout_chain = rd_s1 + rd_g;
endmodule
"""
    sv_path = tmp_path / "async_mem_smem_gmem.sv"
    sv_path.write_text(sv, encoding="utf-8")

    # Verify synthesis keeps both as $mem_v2 with async read ports
    synth = synthesize_design([sv_path], "async_mem_smem_gmem", tmp_path / "synth", mode="word")
    nl = load_yosys_json(synth.netlist_path, top="async_mem_smem_gmem")
    assert len(nl.mem_cells) == 2

    # 1. Raw compile + GPU vs Verilator 0-Diff
    cres = compile_design([sv_path], top="async_mem_smem_gmem", out_dir=tmp_path / "comp", mode="word")
    man = json.loads(cres.manifest.read_text(encoding="utf-8"))
    assert man["gmem_mem_bytes_per_inst"] > 0
    assert man["shmem_bytes"] > 0
    rep = verify_parity(cres.manifest, instances=16, cycles=128, seed=77)
    assert rep.passed, f"GPU vs Verilator mismatch: {rep.mismatches[:4]}"

    # 2. Bench GPU vs CPU 0-Diff + .tape v2 export & Verilator replay
    def _mk_bench() -> Bench:
        tb = Bench(sources=[sv_path], top="async_mem_smem_gmem", reset_cycles=2, mode="word")
        tb.assert_always("no_deadbeef", "(dout_smem ^ dout_gmem) != 48879")
        return tb

    res_gpu = _mk_bench().run(instances=16, cycles=96, seed=99, out_dir=tmp_path / "bgpu", return_sigs=True, backend="gpu")
    res_cpu = _mk_bench().run(instances=16, cycles=96, seed=99, out_dir=tmp_path / "bcpu", return_sigs=True, backend="cpu")
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.failed_instances == res_cpu.failed_instances

    tape_path = tmp_path / "async_mem.tape"
    vcd_path = tmp_path / "async_mem.vcd"
    export_gpu_tape(
        res_gpu.manifest_path,
        instance_id=0,
        cycles=96,
        seed=99,
        tape_out=tape_path,
    )
    replay_tape_verilator(res_gpu.manifest_path, tape_path, waveform_out=vcd_path)
    assert vcd_path.is_file() and vcd_path.stat().st_size > 0
