"""Bit-exact GPU vs CPU Bench parity, default_undriven contract, and CPU support matrix tests."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import Bench, State, bfm, check_eq, ref_model, u1, u8

SIMPLE_REG_SV = """
module simple_reg (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] d,
    input  logic [7:0] bias,
    output logic [7:0] q
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            q <= 8'h00;
        else if (en)
            q <= d + bias;
    end
endmodule
"""

HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))
HAS_BOTH_BACKENDS = bool(HAS_CPU_STACK and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())


class _RegBfmState(State):
    en: u1 = 0
    d: u8 = 0
    prev_en: u1 = 0
    prev_exp: u8 = 0


@bfm
class RegBfm:
    state: _RegBfmState
    drive_ports = {"en": (u1, 0), "d": (u8, 0)}
    observe_ports = {"q": u8}

    def drive(self, st: _RegBfmState, out) -> None:
        out.en = st.en
        out.d = st.d

    def step(self, st: _RegBfmState, bus, rng) -> None:
        if st.prev_en:
            check_eq(bus.q, st.prev_exp, "q_matches")
        if st.en:
            st.prev_exp = st.d
        st.prev_en = st.en
        st.d = u8(rng.u32())
        st.en = u1(1)


@pytest.mark.skipif(not HAS_BOTH_BACKENDS, reason="Requires yosys + verilator + LLVM + g++ + NVIDIA GPU")
def test_gpu_vs_cpu_zero_diff_with_bfm_kernel_and_default_undriven_zero(tmp_path: Path) -> None:
    sv = tmp_path / "simple_reg.sv"
    sv.write_text(SIMPLE_REG_SV, encoding="utf-8")

    @ref_model
    def add_ref(d: u8, bias: u8) -> u8:
        return (d + bias) & u8(0xFF)

    def _build_bench() -> Bench:
        # Leave `bias` undriven with default_undriven="zero" so q == d on every cycle
        tb = Bench(sources=[sv], top="simple_reg", reset_cycles=2, default_undriven="zero")
        tb.attach(RegBfm, name="reg_bfm", ports={"en": "en", "d": "d", "q": "q"})
        tb.compare(add_ref, name="k_add", step_on="en", inputs={"d": "d", "bias": "bias"}, outputs="q", align="fixed", latency=1)
        tb.cover("q_high", "q >= 128")
        return tb

    res_gpu = _build_bench().run(
        instances=16, cycles=32, seed=2026, out_dir=tmp_path / "gpu", return_sigs=True, backend="gpu"
    )
    res_cpu = _build_bench().run(
        instances=16, cycles=32, seed=2026, out_dir=tmp_path / "cpu", return_sigs=True, backend="cpu"
    )

    assert res_gpu.passed is True, res_gpu.first_fail
    assert res_cpu.passed is True, res_cpu.first_fail
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.coverage == res_cpu.coverage


@pytest.mark.skipif(not HAS_CPU_STACK, reason="Requires yosys + verilator + g++")
def test_cpu_direct_vcd_capture_and_support_matrix_guardrails(tmp_path: Path) -> None:
    sv = tmp_path / "simple_reg.sv"
    sv.write_text(SIMPLE_REG_SV, encoding="utf-8")

    # 1. Direct VCD capture on CPU backend
    vcd = tmp_path / "cpu_trace.vcd"
    tb = Bench(sources=[sv], top="simple_reg", reset_cycles=2, default_undriven="zero")
    tb.attach(RegBfm, name="reg_bfm", ports={"en": "en", "d": "d", "q": "q"})
    res = tb.run(
        instances=2, cycles=16, seed=9, out_dir=tmp_path / "cpu_vcd", backend="cpu", waveform=vcd, waveform_instance=1
    )
    assert res.passed is True
    assert vcd.is_file() and vcd.stat().st_size > 0

    # 2. Honest CPU support matrix rejects unsupported mode='bitsliced' and JSON netlist
    tb_bs = Bench(sources=[sv], top="simple_reg", mode="bitsliced")
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        tb_bs.run(instances=2, cycles=8, out_dir=tmp_path / "cpu_bs", backend="cpu")

    dummy_json = tmp_path / "dummy.json"
    dummy_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        Bench(sources=[dummy_json], top="simple_reg").run(
            instances=2, cycles=8, out_dir=tmp_path / "cpu_json", backend="cpu"
        )
