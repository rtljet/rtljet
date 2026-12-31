"""Core Bench, VerificationIR, expression, assertion, coverage witness, and effectiveness tests."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Bench,
    Mask,
    RandomWords,
    Range,
    Weighted,
)
from rtljet.verify.expr import parse_expr

ACC_SV = """
module acc_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] step,
    output logic [7:0] count,
    output logic       parity
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            count <= 8'h00;
        else if (en)
            count <= count + step;
    end
    assign parity = ^count;
endmodule
"""

HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())
HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))


def test_expr_parser_and_verification_ir_lowering(tmp_path: Path) -> None:
    expr = parse_expr("(en && (step < 16)) -> (count != prev(count))")
    assert expr is not None

    sv = tmp_path / "acc_dut.sv"
    sv.write_text(ACC_SV, encoding="utf-8")

    tb = Bench(sources=[sv], top="acc_dut", reset_cycles=2)
    s_step = tb.seq("steps", RandomWords(width=8, count=8, sampler=Range(1, 15)))
    tb.drive_stream(s_step, port="step", valid="en")
    tb.assert_always("nonzero_when_en", "en -> (step > 0)")
    c1 = tb.cover("step_hi", "step >= 8")
    c2 = tb.cover("parity_cov", "parity")
    tb.cross("step_x_parity", c1, c2)

    vir = tb.lower()
    assert len(vir.stream_drivers) == 1
    assert len(vir.assertions) == 1
    assert len(vir.coverpoints) == 2
    assert len(vir.crosses) == 1
    assert vir.is_bitsliced_compatible() is False

    # Sampler validation
    assert Mask(mask=0x0F, fixed_ones=0x01).mask == 0x0F
    assert Weighted(((1, 1), (2, 3))).entries == ((1, 1), (2, 3))


@pytest.mark.skipif(not HAS_GPU_STACK, reason="Requires yosys + LLVM + NVIDIA GPU")
def test_bench_gpu_assertions_coverage_witness_and_bitsliced(tmp_path: Path) -> None:
    sv = tmp_path / "acc_dut.sv"
    sv.write_text(ACC_SV, encoding="utf-8")

    # 1. Word mode with stream driver, assertion, coverage, cross, effectiveness, and witness
    tb = Bench(sources=[sv], top="acc_dut", mode="word", reset_cycles=2)
    s_step = tb.seq("steps", RandomWords(width=8, count=8, sampler=Range(1, 15)))
    tb.drive_stream(s_step, port="step", valid="en")
    tb.assert_always("step_positive", "en -> (step >= 1)")
    c_hi = tb.cover("step_hi", "step >= 8")
    c_par = tb.cover("parity_cov", "parity")
    tb.cross("hi_x_par", c_hi, c_par)

    res = tb.run(instances=64, cycles=64, seed=42, out_dir=tmp_path / "word_pass")
    assert res.passed is True, res.first_fail
    assert res.mode == "word"
    assert res.coverage["step_hi"]["1"] > 0
    assert res.coverage["parity_cov"]["1"] > 0
    assert res.effectiveness is not None
    assert res.effectiveness.assertions["step_positive"]["enabled"] > 0
    assert "step_hi" in res.witnesses and "1" in res.witnesses["step_hi"]

    # 2. Intentional assertion failure reports first_fail cleanly
    tb_fail = Bench(sources=[sv], top="acc_dut", mode="word", reset_cycles=2)
    tb_fail.drive_const("en", 1)
    tb_fail.drive_const("step", 5)
    tb_fail.assert_always("never_reach_10", "count != 10")
    res_fail = tb_fail.run(instances=16, cycles=16, seed=7, out_dir=tmp_path / "word_fail")
    assert res_fail.passed is False
    assert res_fail.first_fail is not None
    assert res_fail.first_fail.checker_name == "never_reach_10"
    assert res_fail.first_fail.fail_cycle == 2

    # 3. Bitsliced mode with 1-bit assertion & coverpoint
    tb_bs = Bench(sources=[sv], top="acc_dut", mode="bitsliced", reset_cycles=2)
    tb_bs.assert_always("tautology", "parity || !parity")
    tb_bs.cover("par_hit", "parity")
    res_bs = tb_bs.run(instances=64, cycles=64, seed=11, out_dir=tmp_path / "bs_pass")
    assert res_bs.passed is True
    assert res_bs.mode == "bitsliced"
    assert res_bs.coverage["par_hit"]["1"] > 0


@pytest.mark.skipif(not HAS_CPU_STACK, reason="Requires yosys + verilator + g++")
def test_bench_cpu_assertion_and_coverage_pass_and_fail(tmp_path: Path) -> None:
    sv = tmp_path / "acc_dut.sv"
    sv.write_text(ACC_SV, encoding="utf-8")

    tb = Bench(sources=[sv], top="acc_dut", reset_cycles=2)
    tb.drive_const("en", 1)
    tb.drive_const("step", 3)
    tb.assert_always("step_is_3", "step == 3")
    tb.cover("count_eq_9", "count == 9")

    res = tb.run(instances=4, cycles=16, seed=5, out_dir=tmp_path / "cpu_pass", backend="cpu")
    assert res.passed is True
    assert res.backend == "cpu"
    assert res.coverage["count_eq_9"]["1"] > 0
    assert "count_eq_9" in res.witnesses
