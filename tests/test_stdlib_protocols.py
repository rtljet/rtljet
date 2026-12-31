"""Tests for rtljet.stdlib protocol libraries: APB3/APB4, AXI4-Lite, and AXI4-Stream (GPU/CPU 0-Diff)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtljet import (
    Bench,
    check_eq,
    detect_gpu,
    sequencer,
    stdlib,
    u1,
    u8,
    u32,
)
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator

APB_PASSTHRU_SV = """
module apb_passthru (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_psel,
    input  logic        m_penable,
    input  logic        m_pwrite,
    input  logic [31:0] m_paddr,
    input  logic [31:0] m_pwdata,
    input  logic [3:0]  m_pstrb,
    output logic        m_pready,
    output logic [31:0] m_prdata,
    output logic        m_pslverr,
    output logic        s_psel,
    output logic        s_penable,
    output logic        s_pwrite,
    output logic [31:0] s_paddr,
    output logic [31:0] s_pwdata,
    output logic [3:0]  s_pstrb,
    input  logic        s_pready,
    input  logic [31:0] s_prdata,
    input  logic        s_pslverr
);
    assign s_psel    = m_psel;
    assign s_penable = m_penable;
    assign s_pwrite  = m_pwrite;
    assign s_paddr   = m_paddr;
    assign s_pwdata  = m_pwdata;
    assign s_pstrb   = m_pstrb;
    assign m_pready  = s_pready;
    assign m_prdata  = s_prdata;
    assign m_pslverr = s_pslverr;
endmodule
"""

AXIL_PASSTHRU_SV = """
module axil_passthru (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_awvalid, output logic        m_awready, input  logic [31:0] m_awaddr,
    input  logic        m_wvalid,  output logic        m_wready,  input  logic [31:0] m_wdata,  input logic [3:0] m_wstrb,
    output logic        m_bvalid,  input  logic        m_bready,  output logic [1:0]  m_bresp,
    input  logic        m_arvalid, output logic        m_arready, input  logic [31:0] m_araddr,
    output logic        m_rvalid,  input  logic        m_rready,  output logic [31:0] m_rdata,  output logic [1:0] m_rresp,
    output logic        s_awvalid, input  logic        s_awready, output logic [31:0] s_awaddr,
    output logic        s_wvalid,  input  logic        s_wready,  output logic [31:0] s_wdata,  output logic [3:0] s_wstrb,
    input  logic        s_bvalid,  output logic        s_bready,  input  logic [1:0]  s_bresp,
    output logic        s_arvalid, input  logic        s_arready, output logic [31:0] s_araddr,
    input  logic        s_rvalid,  output logic        s_rready,  input  logic [31:0] s_rdata,  input  logic [1:0] s_rresp
);
    assign s_awvalid = m_awvalid; assign m_awready = s_awready; assign s_awaddr = m_awaddr;
    assign s_wvalid  = m_wvalid;  assign m_wready  = s_wready;  assign s_wdata  = m_wdata;  assign s_wstrb = m_wstrb;
    assign m_bvalid  = s_bvalid;  assign s_bready  = m_bready;  assign m_bresp  = s_bresp;
    assign s_arvalid = m_arvalid; assign m_arready = s_arready; assign s_araddr = m_araddr;
    assign m_rvalid  = s_rvalid;  assign s_rready  = m_rready;  assign m_rdata  = s_rdata;  assign m_rresp = s_rresp;
endmodule
"""

AXIS_PASSTHRU_SV = """
module axis_passthru (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_tvalid,
    output logic        m_tready,
    input  logic [31:0] m_tdata,
    input  logic        m_tlast,
    output logic        s_tvalid,
    input  logic        s_tready,
    output logic [31:0] s_tdata,
    output logic        s_tlast
);
    assign s_tvalid = m_tvalid;
    assign m_tready = s_tready;
    assign s_tdata  = m_tdata;
    assign s_tlast  = m_tlast;
endmodule
"""

_HAS_BOTH = bool(
    find_yosys() and find_verilator() and find_tool("opt") and find_tool("llc") and find_tool("g++") and detect_gpu()
)


@pytest.mark.skipif(not _HAS_BOTH, reason="Requires yosys + verilator + LLVM + g++ + NVIDIA GPU")
def test_stdlib_apb3_gpu_cpu_parity(tmp_path: Path) -> None:
    sv = tmp_path / "apb_passthru.sv"
    sv.write_text(APB_PASSTHRU_SV, encoding="utf-8")
    drv, obs = stdlib.apb3_master_ports(addr_width=32, data_width=32, has_pstrb=True, has_pslverr=True)

    @sequencer(name="Apb4Seq", drive_ports=drv, observe_ports=obs)
    async def _apb_seq(bus) -> None:
        await stdlib.apb_write_strb(bus, u32(0x08), u32(0x1122_3344), u8(0xF))
        check_eq(bus.pslverr, u1(0), "apb_wr_ok")
        await stdlib.apb_write_strb(bus, u32(0x08), u32(0x00AA_00BB), u8(0x5))
        got: u32 = await stdlib.apb_read_strb(bus, u32(0x08))
        check_eq(got, u32(0x11AA_33BB), "apb_rd_match")

    def _build() -> Bench:
        tb = Bench(sources=[sv], top="apb_passthru", reset_port="rst_n", reset_active_low=True, reset_cycles=2, stop_on_all_done=True)
        tb.attach(_apb_seq, name="m", ports=stdlib.apb3_ports("m_", has_pstrb=True, has_pslverr=True))
        tb.attach(
            stdlib.make_apb3_slave_mem_bfm(depth=16, wait_cycles=1, has_pstrb=True, has_pslverr=True),
            name="s",
            ports=stdlib.apb3_ports("s_", has_pstrb=True, has_pslverr=True),
        )
        stdlib.attach_apb3_protocol_checks(tb, prefix="s_", has_pstrb=True, has_pslverr=True, name_prefix="apb4")
        return tb

    rg = _build().run(instances=8, cycles=48, seed=41, out_dir=tmp_path / "apb_g", backend="gpu", return_sigs=True)
    rc = _build().run(instances=8, cycles=48, seed=41, out_dir=tmp_path / "apb_c", backend="cpu", return_sigs=True)
    assert rg.passed and rc.passed, (rg.first_fail, rc.first_fail)
    assert rg.output_sigs == rc.output_sigs
    assert rg.coverage == rc.coverage


@pytest.mark.skipif(not _HAS_BOTH, reason="Requires yosys + verilator + LLVM + g++ + NVIDIA GPU")
def test_stdlib_axi4_lite_and_axi4_stream_gpu_cpu_parity(tmp_path: Path) -> None:
    sv_axil = tmp_path / "axil_passthru.sv"
    sv_axil.write_text(AXIL_PASSTHRU_SV, encoding="utf-8")
    drv, obs = stdlib.axi4_lite_master_ports(addr_width=32, data_width=32)

    @sequencer(name="AxilSeq", drive_ports=drv, observe_ports=obs)
    async def _axil_seq(bus) -> None:
        await stdlib.axil_write_skewed(bus, u32(0x10), u32(0xDEAD_BEEF), u8(0xF), u32(1))
        await stdlib.axil_write_skewed(bus, u32(0x10), u32(0x0000_CAFE), u8(0x3), u32(2))
        got: u32 = await stdlib.axil_read(bus, u32(0x10))
        check_eq(got, u32(0xDEAD_CAFE), "axil_rd_match")

    def _build_axil() -> Bench:
        tb = Bench(sources=[sv_axil], top="axil_passthru", reset_port="rst_n", reset_active_low=True, reset_cycles=2, stop_on_all_done=True)
        tb.attach(_axil_seq, name="m", ports=stdlib.axi4_lite_ports("m_"))
        tb.attach(
            stdlib.make_axi4_lite_slave_bfm(depth=16, aw_ready_prob=0.8, w_ready_prob=0.8, ar_ready_prob=0.8),
            name="s",
            ports=stdlib.axi4_lite_ports("s_"),
        )
        stdlib.attach_axi4_lite_protocol_checks(tb, prefix="s_", name_prefix="axil")
        return tb

    rg = _build_axil().run(instances=8, cycles=64, seed=61, out_dir=tmp_path / "axil_g", backend="gpu", return_sigs=True)
    rc = _build_axil().run(instances=8, cycles=64, seed=61, out_dir=tmp_path / "axil_c", backend="cpu", return_sigs=True)
    assert rg.passed and rc.passed, (rg.first_fail, rc.first_fail)
    assert rg.output_sigs == rc.output_sigs
    assert rg.coverage == rc.coverage

    sv_axis = tmp_path / "axis_passthru.sv"
    sv_axis.write_text(AXIS_PASSTHRU_SV, encoding="utf-8")

    def _build_axis() -> Bench:
        tb = Bench(sources=[sv_axis], top="axis_passthru", reset_port="rst_n", reset_active_low=True, reset_cycles=2)
        tb.attach(
            stdlib.make_axis_source_bfm(data_width=32, frame_len=4, total_frames=3, bubble_prob=0.2, has_last=True),
            name="src",
            ports=stdlib.axis_ports("m_", has_last=True),
        )
        tb.attach(
            stdlib.make_axis_sink_bfm(data_width=32, ready_prob=0.75, has_last=True, expected_frame_len=4),
            name="snk",
            ports=stdlib.axis_ports("s_", has_last=True),
        )
        stdlib.attach_axis_protocol_checks(tb, prefix="s_", has_last=True, name_prefix="axis")
        return tb

    sg = _build_axis().run(instances=8, cycles=64, seed=73, out_dir=tmp_path / "axis_g", backend="gpu", return_sigs=True)
    sc = _build_axis().run(instances=8, cycles=64, seed=73, out_dir=tmp_path / "axis_c", backend="cpu", return_sigs=True)
    assert sg.passed and sc.passed, (sg.first_fail, sc.first_fail)
    assert sg.output_sigs == sc.output_sigs
    assert sg.coverage == sc.coverage
