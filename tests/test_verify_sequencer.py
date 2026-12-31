"""Tests for @sequencer, @seq_helper, tick(), await_until(), and stop_on_all_done."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import Bench, await_until, check_eq, seq_helper, sequencer, tick, u1, u8

HANDSHAKE_SV = """
module handshake_echo (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       req_valid,
    output logic       req_ready,
    input  logic [7:0] req_data,
    output logic       rsp_valid,
    output logic [7:0] rsp_data
);
    logic       busy;
    logic [7:0] hold;
    assign req_ready = !busy;
    assign rsp_valid = busy;
    assign rsp_data  = hold + 8'h01;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            hold <= 8'h00;
        end else if (busy) begin
            busy <= 1'b0;
        end else if (req_valid) begin
            busy <= 1'b1;
            hold <= req_data;
        end
    end
endmodule
"""

HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())
HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))


@seq_helper
async def _send_and_check(bus, payload: u8) -> None:
    bus.req_valid = u1(1)
    bus.req_data = payload
    await await_until(bus.req_ready == 1, timeout=8)
    bus.req_valid = u1(0)
    await await_until(bus.rsp_valid == 1, timeout=8)
    got: u8 = bus.rsp_data
    check_eq(got, (payload + u8(1)) & u8(0xFF), "echo_plus1")


@sequencer(
    drive_ports={"req_valid": (u1, 0), "req_data": (u8, 0)},
    observe_ports={"req_ready": u1, "rsp_valid": u1, "rsp_data": u8},
)
async def _handshake_seq(bus, rng) -> None:
    await tick(1)
    for _ in range(4):
        v: u8 = u8(rng.u32()) & u8(0x7F)
        await _send_and_check(bus, v)


@sequencer(
    drive_ports={"req_valid": (u1, 0), "req_data": (u8, 0)},
    observe_ports={"req_ready": u1, "rsp_valid": u1, "rsp_data": u8},
)
async def _timeout_seq(bus, rng) -> None:
    bus.req_valid = u1(0)
    await await_until((bus.rsp_valid == 1) and (bus.req_ready == 1), timeout=3)


@pytest.mark.skipif(not HAS_GPU_STACK, reason="Requires yosys + LLVM + NVIDIA GPU")
def test_sequencer_gpu_pass_and_timeout_fault(tmp_path: Path) -> None:
    sv = tmp_path / "handshake_echo.sv"
    sv.write_text(HANDSHAKE_SV, encoding="utf-8")
    ports = {
        "req_valid": "req_valid",
        "req_data": "req_data",
        "req_ready": "req_ready",
        "rsp_valid": "rsp_valid",
        "rsp_data": "rsp_data",
    }

    tb_ok = Bench(sources=[sv], top="handshake_echo", reset_cycles=2, stop_on_all_done=True)
    tb_ok.attach(_handshake_seq, name="seq0", ports=ports)
    res_ok = tb_ok.run(instances=64, cycles=64, seed=31, out_dir=tmp_path / "seq_gpu_ok")
    assert res_ok.passed is True, res_ok.first_fail

    tb_to = Bench(sources=[sv], top="handshake_echo", reset_cycles=2)
    tb_to.attach(_timeout_seq, name="seq_to", ports=ports)
    res_to = tb_to.run(instances=16, cycles=32, seed=31, out_dir=tmp_path / "seq_gpu_to")
    assert res_to.passed is False
    assert res_to.first_fail is not None
    assert res_to.first_fail.subcode == 7  # actor_timeout


@pytest.mark.skipif(not HAS_CPU_STACK, reason="Requires yosys + verilator + g++")
def test_sequencer_cpu_execution(tmp_path: Path) -> None:
    sv = tmp_path / "handshake_echo.sv"
    sv.write_text(HANDSHAKE_SV, encoding="utf-8")
    ports = {
        "req_valid": "req_valid",
        "req_data": "req_data",
        "req_ready": "req_ready",
        "rsp_valid": "rsp_valid",
        "rsp_data": "rsp_data",
    }

    tb = Bench(sources=[sv], top="handshake_echo", reset_cycles=2, stop_on_all_done=True)
    tb.attach(_handshake_seq, name="seq0", ports=ports)
    res = tb.run(instances=4, cycles=64, seed=31, out_dir=tmp_path / "seq_cpu_ok", backend="cpu")
    assert res.passed is True, res.first_fail
