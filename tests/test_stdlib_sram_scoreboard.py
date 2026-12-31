"""Tests for rtljet.stdlib.sram and rtljet.stdlib.scoreboard (GPU/CPU 0-Diff parity & protocol checks)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtljet import (
    Bench,
    await_until,
    check_eq,
    detect_gpu,
    sequencer,
    stdlib,
    tick,
    u1,
    u8,
    u32,
)
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator

SRAM_PASSTHRU_SV = """
module sram_passthru (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_req,
    input  logic        m_we,
    input  logic [31:0] m_addr,
    input  logic [31:0] m_wdata,
    input  logic [3:0]  m_wstrb,
    output logic        m_ready,
    output logic        m_rvalid,
    output logic [31:0] m_rdata,
    output logic        s_req,
    output logic        s_we,
    output logic [31:0] s_addr,
    output logic [31:0] s_wdata,
    output logic [3:0]  s_wstrb,
    input  logic        s_ready,
    input  logic        s_rvalid,
    input  logic [31:0] s_rdata
);
    assign s_req   = m_req;
    assign s_we    = m_we;
    assign s_addr  = m_addr;
    assign s_wdata = m_wdata;
    assign s_wstrb = m_wstrb;
    assign m_ready  = s_ready;
    assign m_rvalid = s_rvalid;
    assign m_rdata  = s_rdata;
endmodule
"""

FIFO_PIPE_SV = """
module fifo_xor_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic [31:0] in_data,
    output logic        out_valid,
    input  logic        out_ready,
    output logic [31:0] out_data
);
    logic        full;
    logic [31:0] buf_data;
    assign in_ready  = !full || out_ready;
    assign out_valid = full;
    assign out_data  = buf_data ^ 32'h0000_005A;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            full     <= 1'b0;
            buf_data <= 32'h0;
        end else begin
            if (in_valid && in_ready) begin
                full     <= 1'b1;
                buf_data <= in_data;
            end else if (out_valid && out_ready) begin
                full <= 1'b0;
            end
        end
    end
endmodule
"""

_HAS_BOTH = bool(
    find_yosys() and find_verilator() and find_tool("opt") and find_tool("llc") and find_tool("g++") and detect_gpu()
)


def test_stdlib_sram_and_scoreboard_port_builders() -> None:
    sp = stdlib.sram_ports("mem_", has_wstrb=True)
    assert sp["wstrb"] == "mem_wstrb"
    assert sp["req"] == "mem_req"

    sbp = stdlib.scoreboard_ports(in_prefix="in_", out_prefix="out_")
    assert sbp["in_valid"] == "in_valid"
    assert sbp["out_data"] == "out_data"


@pytest.mark.skipif(not _HAS_BOTH, reason="Requires yosys + verilator + LLVM + g++ + NVIDIA GPU")
def test_stdlib_sram_pipeline_and_wstrb_gpu_cpu_parity(tmp_path: Path) -> None:
    sv = tmp_path / "sram_passthru.sv"
    sv.write_text(SRAM_PASSTHRU_SV, encoding="utf-8")

    @sequencer(
        name="SramTestSeq",
        drive_ports={"req": (u1, 0), "we": (u1, 0), "addr": (u32, 0), "wdata": (u32, 0), "wstrb": (u8, 0xF)},
        observe_ports={"ready": u1, "rvalid": u1, "rdata": u32},
    )
    async def _sram_seq(bus) -> None:
        bus.req = u1(1)
        bus.we = u1(1)
        bus.addr = u32(3)
        bus.wdata = u32(0x1122_3344)
        bus.wstrb = u8(0xF)
        await await_until(bus.ready == 1, timeout=16)
        bus.addr = u32(3)
        bus.wdata = u32(0x00AA_00BB)
        bus.wstrb = u8(0x5)
        await await_until(bus.ready == 1, timeout=16)
        bus.we = u1(0)
        bus.addr = u32(3)
        await await_until(bus.ready == 1, timeout=16)
        bus.req = u1(0)
        await await_until(bus.rvalid == 1, timeout=16)
        check_eq(bus.rdata, u32(0x11AA_33BB), "sram_wstrb_readback")
        await tick(1)

    def _build() -> Bench:
        tb = Bench(sources=[sv], top="sram_passthru", reset_port="rst_n", reset_active_low=True, reset_cycles=2, stop_on_all_done=True)
        tb.attach(_sram_seq, name="m", ports=stdlib.sram_ports("m_", has_wstrb=True))
        tb.attach(
            stdlib.make_sync_sram_bfm(depth=16, rd_latency=2, stall_prob=0.25, has_wstrb=True),
            name="sram",
            ports=stdlib.sram_ports("s_", has_wstrb=True),
        )
        stdlib.attach_sram_protocol_checks(tb, prefix="s_", has_wstrb=True, name_prefix="sram_chk")
        return tb

    rg = _build().run(instances=8, cycles=48, seed=12, out_dir=tmp_path / "g", backend="gpu", return_sigs=True)
    rc = _build().run(instances=8, cycles=48, seed=12, out_dir=tmp_path / "c", backend="cpu", return_sigs=True)
    assert rg.passed and rc.passed, (rg.first_fail, rc.first_fail)
    assert rg.output_sigs == rc.output_sigs
    assert rg.coverage == rc.coverage


@pytest.mark.skipif(not _HAS_BOTH, reason="Requires yosys + verilator + LLVM + g++ + NVIDIA GPU")
def test_stdlib_fifo_scoreboard_and_valid_ready_checks_gpu_cpu_parity(tmp_path: Path) -> None:
    sv = tmp_path / "fifo_xor_pipe.sv"
    sv.write_text(FIFO_PIPE_SV, encoding="utf-8")

    def _build() -> Bench:
        tb = Bench(sources=[sv], top="fifo_xor_pipe", reset_port="rst_n", reset_active_low=True, reset_cycles=2)
        tb.attach(
            stdlib.make_axis_source_bfm(data_width=32, frame_len=4, bubble_prob=0.2, has_last=False),
            name="src",
            ports=stdlib.axis_ports("in_", has_last=False, overrides={"tvalid": "in_valid", "tready": "in_ready", "tdata": "in_data"}),
        )
        tb.attach(
            stdlib.make_axis_sink_bfm(data_width=32, ready_prob=0.7, has_last=False),
            name="snk",
            ports=stdlib.axis_ports("out_", has_last=False, overrides={"tvalid": "out_valid", "tready": "out_ready", "tdata": "out_data"}),
        )
        tb.attach(
            stdlib.make_fifo_scoreboard_bfm(data_width=32, depth=16, xor_const=0x5A),
            name="sb",
            ports=stdlib.scoreboard_ports(in_prefix="in_", out_prefix="out_"),
        )
        stdlib.attach_valid_ready_checks(tb, valid="out_valid", ready="out_ready", payload=("out_data",), name_prefix="out_vr")
        return tb

    rg = _build().run(instances=8, cycles=48, seed=27, out_dir=tmp_path / "sb_g", backend="gpu", return_sigs=True)
    rc = _build().run(instances=8, cycles=48, seed=27, out_dir=tmp_path / "sb_c", backend="cpu", return_sigs=True)
    assert rg.passed and rc.passed, (rg.first_fail, rc.first_fail)
    assert rg.output_sigs == rc.output_sigs
    assert rg.coverage == rc.coverage
