"""Tests for @ref_model DSL, State/Array compilation, and C99 RefModel fusion in Bench."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import Array, Bench, RefModel, State, ref_model, u8, u32

MAC_SV = """
module mac_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic [7:0]  a,
    input  logic [7:0]  b,
    output logic [15:0] acc
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            acc <= 16'h0000;
        else if (en)
            acc <= acc + (a * b);
    end
endmodule
"""

COMB_XOR_SV = """
module comb_xor_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    input  logic [7:0] b,
    output logic [7:0] y
);
    logic [7:0] r;
    always_ff @(posedge clk) begin
        if (!rst_n) r <= 8'h00;
        else r <= a ^ b;
    end
    assign y = a ^ b;
endmodule
"""

HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())
HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))
HAS_CLANG = bool(find_tool("clang"))


def test_kernel_dsl_state_and_array_ir_generation() -> None:
    class MacState(State):
        acc: u32 = 0
        hist: Array[u8, 4]

    @ref_model
    def mac_step(st: MacState, a: u8, b: u8) -> u32:
        st.hist[0] = a
        st.acc = (st.acc + u32(a) * u32(b)) & u32(0xFFFF)
        return st.acc

    ref = mac_step.to_ref_model(inputs={"a": "a", "b": "b"}, outputs={"out": "acc"})
    assert ref.state_bytes > 0
    assert "@mac_step" in ref.llvm_ir


@pytest.mark.skipif(not HAS_GPU_STACK, reason="Requires yosys + LLVM + NVIDIA GPU")
def test_stateful_kernel_refmodel_gpu_pass_and_bug_catch(tmp_path: Path) -> None:
    sv = tmp_path / "mac_dut.sv"
    sv.write_text(MAC_SV, encoding="utf-8")

    class MacState(State):
        acc: u32 = 0

    @ref_model
    def mac_ref(st: MacState, en: u8, a: u8, b: u8) -> u32:
        if en != u8(0):
            st.acc = (st.acc + u32(a) * u32(b)) & u32(0xFFFF)
        return st.acc

    tb = Bench(sources=[sv], top="mac_dut", mode="word", reset_cycles=2)
    tb.compare(
        mac_ref,
        name="mac_golden",
        inputs={"en": "en", "a": "a", "b": "b"},
        outputs="acc",
        align="fixed",
        latency=1,
    )
    res = tb.run(instances=64, cycles=64, seed=101, out_dir=tmp_path / "mac_pass")
    assert res.passed is True, res.first_fail

    # Intentional mismatch in ref model must be caught
    @ref_model
    def bad_mac_ref(st: MacState, en: u8, a: u8, b: u8) -> u32:
        if en != u8(0):
            st.acc = (st.acc + u32(a) * u32(b) + u32(1)) & u32(0xFFFF)
        return st.acc

    tb_bad = Bench(sources=[sv], top="mac_dut", mode="word", reset_cycles=2)
    tb_bad.drive_const("en", 1)
    tb_bad.compare(
        bad_mac_ref,
        name="bad_mac",
        inputs={"en": "en", "a": "a", "b": "b"},
        outputs="acc",
        align="fixed",
        latency=1,
    )
    res_bad = tb_bad.run(instances=16, cycles=16, seed=101, out_dir=tmp_path / "mac_fail")
    assert res_bad.passed is False
    assert res_bad.first_fail is not None
    assert res_bad.first_fail.checker_name == "bad_mac"


@pytest.mark.skipif(not (HAS_CPU_STACK and HAS_CLANG), reason="Requires yosys + verilator + clang + g++")
def test_c99_refmodel_on_cpu_backend(tmp_path: Path) -> None:
    sv = tmp_path / "comb_xor_dut.sv"
    sv.write_text(COMB_XOR_SV, encoding="utf-8")

    c_src = """
    #include <stdint.h>
    uint32_t xor_ref(uint32_t a, uint32_t b) { return (a ^ b) & 0xFFu; }
    """
    tb = Bench(sources=[sv], top="comb_xor_dut", mode="word", reset_cycles=2)
    tb.compare(
        RefModel.from_c(c_src, entry="xor_ref", inputs={"a": "a", "b": "b"}, outputs={"out": "y"}),
        name="c_xor",
        align="same_cycle",
    )
    res = tb.run(instances=8, cycles=32, seed=17, out_dir=tmp_path / "c_ref_cpu", backend="cpu")
    assert res.passed is True, res.first_fail
