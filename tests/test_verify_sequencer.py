"""Tests for @sequencer, @seq_helper, tick(), await_until(), and stop_on_all_done."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import Array, Bench, State, await_until, check_eq, seq_helper, sequencer, tick, u1, u8, u32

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


class _ArraySeqState(State):
    buf: Array[u32, 16] = 0
    acc: u32 = 0


@sequencer(
    drive_ports={"req_valid": (u1, 0), "req_data": (u8, 0)},
    observe_ports={"req_ready": u1, "rsp_valid": u1, "rsp_data": u8},
    state=_ArraySeqState,
)
async def _array_handshake_seq(st, bus, rng) -> None:
    await tick(1)
    for i in range(4):
        v: u8 = u8(rng.u32()) & u8(0x7F)
        idx: u32 = (u32(i) + (rng.u32() & u32(3))) & u32(15)
        st.buf[idx] = u32(v)
        bus.req_valid = u1(1)
        bus.req_data = v
        await await_until(bus.req_ready == 1, timeout=8)
        bus.req_valid = u1(0)
        await await_until(bus.rsp_valid == 1, timeout=8)
        exp: u8 = u8((st.buf[idx] + u32(1)) & u32(0xFF))
        check_eq(bus.rsp_data, exp, "arr_echo_plus1")
        st.acc = st.acc + u32(bus.rsp_data)


def test_split_array_actor_ir_preserves_standard_abi() -> None:
    std_ir = _array_handshake_seq.resolve_ir("gpu")
    split_ir = _array_handshake_seq.resolve_gpu_split_ir()
    assert split_ir is not None
    assert _array_handshake_seq.gpu_array_bytes == 64
    # Standard ABI remains 3-arg for CPU / external compatibility
    assert "define i32 @_array_handshake_seq_step(ptr %ctx, ptr %dut_in, ptr %dut_out)" in std_ir
    # Split GPU IR passes %arr_ctx separately so %ctx scalars remain SROA-friendly
    assert "define i32 @_array_handshake_seq_step(ptr %ctx, ptr %dut_in, ptr %dut_out, ptr %arr_ctx)" in split_ir
    assert "define void @_array_handshake_seq_init(ptr %ctx, i64 %seed, ptr %arr_ctx)" in split_ir


@pytest.mark.skipif(not HAS_GPU_STACK, reason="Requires yosys + LLVM + NVIDIA GPU")
def test_p0_gpu_sroa_reset_hoist_and_warp_early_exit_parity(tmp_path: Path) -> None:
    sv = tmp_path / "handshake_echo.sv"
    sv.write_text(HANDSHAKE_SV, encoding="utf-8")
    ports = {
        "req_valid": "req_valid",
        "req_data": "req_data",
        "req_ready": "req_ready",
        "rsp_valid": "rsp_valid",
        "rsp_data": "rsp_data",
    }

    # 1. No mid-reset + stop_on_all_done + Array state:
    #    verifies P0-A (in-loop reset hoisted), P0-B (vote.sync early exit), P0-C (scalar ctx SROA'd)
    out_gpu = tmp_path / "p0_gpu"
    tb = Bench(sources=[sv], top="handshake_echo", reset_cycles=2, stop_on_all_done=True)
    tb.attach(_array_handshake_seq, name="aseq", ports=ports)
    res_gpu = tb.run(instances=64, cycles=96, seed=77, out_dir=out_gpu)
    assert res_gpu.passed is True, res_gpu.first_fail
    assert res_gpu.jit_spill_bytes <= 64

    opt_ll = next(out_gpu.rglob("*_O3.ll")).read_text(encoding="utf-8")
    ptx_txt = next(out_gpu.rglob("*.ptx")).read_text(encoding="utf-8")
    assert "%act_ctx_0 = alloca" not in opt_ll
    assert "%act_arr_0 = alloca [64 x i8]" in opt_ll
    assert "vote.sync.ballot.b32" in ptx_txt
    assert "vote.sync.all.pred" in ptx_txt

    # 2. Non-32-multiple instances & block_size parity (tail-warp ballot mask safety)
    if HAS_CPU_STACK:
        for bs, inst in ((16, 7), (48, 33)):
            tb_edge = Bench(sources=[sv], top="handshake_echo", reset_cycles=2, stop_on_all_done=True)
            tb_edge.block_size = bs
            tb_edge.attach(_array_handshake_seq, name="aseq", ports=ports)
            rg = tb_edge.run(instances=inst, cycles=96, seed=77, backend="gpu", out_dir=tmp_path / f"e_{bs}_{inst}_g")
            rc = tb_edge.run(instances=inst, cycles=96, seed=77, backend="cpu", out_dir=tmp_path / f"e_{bs}_{inst}_c")
            assert rg.passed and rc.passed
            assert rg.effectiveness is not None and rc.effectiveness is not None
            assert rg.effectiveness.assertions == rc.effectiveness.assertions

        # 3. Mid-simulation reset preserves in-loop actor reset and matches CPU 0-Diff
        tb_mr = Bench(sources=[sv], top="handshake_echo", reset_cycles=2, mid_reset_prob=0.05)
        tb_mr.attach(_array_handshake_seq, name="aseq", ports=ports, reset_policy="effective")
        rg_mr = tb_mr.run(instances=16, cycles=96, seed=99, backend="gpu", out_dir=tmp_path / "mr_g")
        rc_mr = tb_mr.run(instances=16, cycles=96, seed=99, backend="cpu", out_dir=tmp_path / "mr_c")
        assert rg_mr.passed and rc_mr.passed
        assert rg_mr.effectiveness is not None and rc_mr.effectiveness is not None
        assert rg_mr.effectiveness.assertions == rc_mr.effectiveness.assertions
