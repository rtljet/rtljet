"""Tests for .tape differential replay (diff_tape_rtl), Delta Debugging minimization, and run/repro/diff/minimize CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rtljet
from rtljet.cli import main as cli_main
from rtljet.frontend.yosys import find_yosys
from rtljet.repro import (
    TapeHeader,
    TapePortSchema,
    diff_tape_rtl,
    make_diff_predicate,
    minimize_tape,
    write_tape,
)
from rtljet.toolchain import find_tool, find_verilator

GOLD_DUT_SV = """
module diff_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    input  logic [7:0] b,
    input  logic [7:0] unused_noise,
    output logic [7:0] y
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            y <= 8'h00;
        else
            y <= a + b;
    end
endmodule
"""

GATE_BUGGY_SV = """
module diff_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    input  logic [7:0] b,
    input  logic [7:0] unused_noise,
    output logic [7:0] y
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            y <= 8'h00;
        else if (a == 8'h42)
            y <= (a + b) ^ 8'h01;
        else
            y <= a + b;
    end
endmodule
"""

HAS_VERILATOR_YOSYS_LLVM = bool(
    find_yosys() and find_verilator() and find_tool("opt") and find_tool("llc")
)
HAS_GPU_STACK = bool(HAS_VERILATOR_YOSYS_LLVM and rtljet.detect_gpu())


@pytest.mark.skipif(not HAS_VERILATOR_YOSYS_LLVM, reason="Requires yosys + verilator + LLVM")
def test_diff_tape_rtl_and_minimize_tape_api_and_cli(tmp_path: Path) -> None:
    gold_sv = tmp_path / "gold_dut.sv"
    gate_sv = tmp_path / "gate_dut.sv"
    gold_sv.write_text(GOLD_DUT_SV, encoding="utf-8")
    gate_sv.write_text(GATE_BUGGY_SV, encoding="utf-8")

    gold_art = rtljet.compiler.compile_design([gold_sv], top="diff_dut", mode="word", arch="sm_89", out_dir=tmp_path / "gold")
    gate_art = rtljet.compiler.compile_design([gate_sv], top="diff_dut", mode="word", arch="sm_89", out_dir=tmp_path / "gate")

    # Build a synthetic .tape v2 where active cycle 5 triggers a == 0x42 and unused_noise is non-zero everywhere
    reset_cycles = 2
    active_cycles = 12
    total_cycles = reset_cycles + active_cycles
    schema = (
        TapePortSchema(name="a", width=8, limbs=1),
        TapePortSchema(name="b", width=8, limbs=1),
        TapePortSchema(name="rst_n", width=1, limbs=1),
        TapePortSchema(name="unused_noise", width=8, limbs=1),
    )
    words: list[int] = []
    for cyc in range(total_cycles):
        rst_n = 0 if cyc < reset_cycles else 1
        a_val = 0x42 if cyc == reset_cycles + 5 else (cyc + 1)
        b_val = 0x10 + cyc
        noise_val = 0xAA
        words.extend([a_val, b_val, rst_n, noise_val])

    tape_path = tmp_path / "fail.tape"
    hdr = TapeHeader(
        artifact_hash="0123456789abcdef",
        module="diff_dut",
        mode="word",
        seed=1,
        instance_id=0,
        cycles=active_cycles,
        reset_cycles=reset_cycles,
        total_cycles=total_cycles,
        clock_port="clk",
        words_per_cycle=4,
        port_schema=schema,
        gpu_sig=0,
        init_policy="zero",
    )
    write_tape(tape_path, hdr, words)

    # 1. Gold vs Gold -> equivalent
    res_eq = diff_tape_rtl(tape_path, gold_art.manifest, gold_art.manifest)
    assert res_eq.equivalent is True
    assert res_eq.first_mismatch_cycle is None

    # 2. Gold vs Buggy Gate -> mismatch at active cycle 6 (1 cycle after a == 0x42 at active cycle 5)
    res_neq = diff_tape_rtl(tape_path, gold_art.manifest, gate_art.manifest)
    assert res_neq.equivalent is False
    assert res_neq.first_mismatch_cycle == 6
    assert any(pm.name == "y" for pm in res_neq.mismatched_ports)

    # 3. Delta-debug minimize shrinks active cycles and zeros unused_noise & b
    min_tape = tmp_path / "min.tape"
    pred = make_diff_predicate(gold_art.manifest, gate_art.manifest)
    mres = minimize_tape(tape_path, pred, out_tape=min_tape, manifest_path=gold_art.manifest)
    assert mres.minimized_cycles < mres.original_cycles
    assert "unused_noise" in mres.zeroed_ports
    assert min_tape.is_file()
    assert diff_tape_rtl(min_tape, gold_art.manifest, gate_art.manifest).equivalent is False

    # 4. CLI diff & minimize smoke tests
    assert cli_main(["diff", str(tape_path), str(gold_art.manifest), str(gold_art.manifest), "--json"]) == 0
    assert cli_main(["diff", str(tape_path), str(gold_art.manifest), str(gate_art.manifest)]) == 1
    cli_min_tape = tmp_path / "cli_min.tape"
    rc_min = cli_main([
        "minimize",
        str(tape_path),
        "-o",
        str(cli_min_tape),
        "--gold",
        str(gold_art.manifest),
        "--gate",
        str(gate_art.manifest),
        "--json",
    ])
    assert rc_min == 0
    assert cli_min_tape.is_file()


@pytest.mark.skipif(not HAS_GPU_STACK, reason="Requires yosys + verilator + LLVM + NVIDIA GPU")
def test_cli_compile_run_and_repro_end_to_end(tmp_path: Path) -> None:
    sv = tmp_path / "diff_dut.sv"
    sv.write_text(GOLD_DUT_SV, encoding="utf-8")
    out_dir = tmp_path / "build"
    report_path = tmp_path / "run_report.json"
    vcd_path = tmp_path / "repro.vcd"

    assert cli_main(["compile", str(sv), "--top", "diff_dut", "--mode", "word", "--out", str(out_dir)]) == 0
    manifest = out_dir / "diff_dut.word.manifest.json"
    assert manifest.is_file()

    assert (
        cli_main([
            "run",
            str(manifest),
            "-n",
            "256",
            "-c",
            "64",
            "--seed",
            "7",
            "--json-out",
            str(report_path),
        ])
        == 0
    )
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["module"] == "diff_dut"
    assert rep["num_instances"] == 256
    assert rep["total_cycles"] == 256 * 64

    assert (
        cli_main([
            "repro",
            str(manifest),
            "--instance",
            "3",
            "--seed",
            "7",
            "-c",
            "32",
            "--wave",
            str(vcd_path),
        ])
        == 0
    )
    assert vcd_path.is_file() and vcd_path.stat().st_size > 0
