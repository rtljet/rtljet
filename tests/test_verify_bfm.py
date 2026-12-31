"""Tests for @bfm actor compilation, check/check_eq assertions, and debug_log purity."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import Bench, State, bfm, check, check_eq, debug_log, u1, u8, u32

ECHO_PIPE_SV = """
module echo_pipe (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    input  logic [7:0] in_data,
    output logic       out_valid,
    output logic [7:0] out_data
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_data  <= 8'h00;
        end else begin
            out_valid <= in_valid;
            out_data  <= in_data ^ 8'h5A;
        end
    end
endmodule
"""

HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())
HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))


class _EchoState(State):
    in_valid: u1 = 0
    in_data: u8 = 0
    prev_valid: u1 = 0
    prev_exp: u8 = 0
    tx_cnt: u32 = 0


@bfm
class EchoGoodBfm:
    state: _EchoState
    drive_ports = {"in_valid": (u1, 0), "in_data": (u8, 0)}
    observe_ports = {"out_valid": u1, "out_data": u8}

    def drive(self, st: _EchoState, out) -> None:
        out.in_valid = st.in_valid
        out.in_data = st.in_data

    def step(self, st: _EchoState, bus, rng) -> None:
        if st.prev_valid:
            check(bus.out_valid == 1, "valid_expected")
            check_eq(bus.out_data, st.prev_exp, "data_match")
            debug_log("rx_ok", u32(bus.out_data), u32(st.prev_exp))
        if st.in_valid:
            st.prev_exp = st.in_data ^ u8(0x5A)
        st.prev_valid = st.in_valid
        st.in_valid = u1(1)
        st.in_data = u8(rng.u32())
        st.tx_cnt = st.tx_cnt + u32(1)


@bfm
class EchoBadBfm:
    state: _EchoState
    drive_ports = {"in_valid": (u1, 0), "in_data": (u8, 0)}
    observe_ports = {"out_valid": u1, "out_data": u8}

    def drive(self, st: _EchoState, out) -> None:
        out.in_valid = st.in_valid
        out.in_data = st.in_data

    def step(self, st: _EchoState, bus, rng) -> None:
        if st.prev_valid:
            check_eq(bus.out_data, st.prev_exp, "data_match")
        if st.in_valid:
            st.prev_exp = st.in_data ^ u8(0xA5)
        st.prev_valid = st.in_valid
        st.in_valid = u1(1)
        st.in_data = u8(rng.u32())


def test_bfm_metadata_and_duplicate_actor_rejection(tmp_path: Path) -> None:
    assert EchoGoodBfm.meta.name == "EchoGoodBfm"
    assert [f.name for f in EchoGoodBfm.meta.drive_fields] == ["in_valid", "in_data"]
    assert [f.name for f in EchoGoodBfm.meta.observe_fields] == ["out_valid", "out_data"]
    assert "data_match" in EchoGoodBfm.meta.check_sites

    sv = tmp_path / "echo_pipe.sv"
    sv.write_text(ECHO_PIPE_SV, encoding="utf-8")
    tb = Bench(sources=[sv], top="echo_pipe")
    ports = {"in_valid": "in_valid", "in_data": "in_data", "out_valid": "out_valid", "out_data": "out_data"}
    tb.attach(EchoGoodBfm, name="drv0", ports=ports)
    with pytest.raises(ValueError, match="Duplicate attached actor"):
        tb.attach(EchoGoodBfm, name="drv0", ports=ports)


@pytest.mark.skipif(not HAS_GPU_STACK, reason="Requires yosys + LLVM + NVIDIA GPU")
def test_bfm_gpu_pass_and_check_eq_failure(tmp_path: Path) -> None:
    sv = tmp_path / "echo_pipe.sv"
    sv.write_text(ECHO_PIPE_SV, encoding="utf-8")
    ports = {"in_valid": "in_valid", "in_data": "in_data", "out_valid": "out_valid", "out_data": "out_data"}

    tb_ok = Bench(sources=[sv], top="echo_pipe", reset_cycles=2)
    tb_ok.attach(EchoGoodBfm, name="echo_bfm", ports=ports)
    res_ok = tb_ok.run(instances=64, cycles=64, seed=19, out_dir=tmp_path / "gpu_ok")
    assert res_ok.passed is True, res_ok.first_fail
    assert res_ok.mode == "word"
    assert res_ok.effectiveness is not None
    assert res_ok.effectiveness.assertions["echo_bfm.data_match"]["enabled"] > 0

    tb_bad = Bench(sources=[sv], top="echo_pipe", reset_cycles=2)
    tb_bad.attach(EchoBadBfm, name="echo_bfm", ports=ports)
    res_bad = tb_bad.run(instances=16, cycles=16, seed=19, out_dir=tmp_path / "gpu_bad")
    assert res_bad.passed is False
    assert res_bad.first_fail is not None
    assert res_bad.first_fail.checker_name == "echo_bfm.data_match"


@pytest.mark.skipif(not HAS_CPU_STACK, reason="Requires yosys + verilator + g++")
def test_bfm_cpu_execution(tmp_path: Path) -> None:
    sv = tmp_path / "echo_pipe.sv"
    sv.write_text(ECHO_PIPE_SV, encoding="utf-8")
    ports = {"in_valid": "in_valid", "in_data": "in_data", "out_valid": "out_valid", "out_data": "out_data"}

    tb = Bench(sources=[sv], top="echo_pipe", reset_cycles=2)
    tb.attach(EchoGoodBfm, name="echo_bfm", ports=ports)
    res = tb.run(instances=4, cycles=32, seed=19, out_dir=tmp_path / "cpu_ok", backend="cpu")
    assert res.passed is True, res.first_fail
