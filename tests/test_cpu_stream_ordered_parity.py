"""B2-lite tests: CPU Verilator support & GPU vs CPU 0-Diff parity for
StreamDriverIR (`tb.drive_stream`) and CompareIR(align="ordered"),
including `examples/02_crc64_stream`, all static samplers, wide ports,
FIFO overflow/underflow/latency/bypass/mismatch failures, CompiledBench
repeat runs, and CPU waveform repro."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtljet.frontend.yosys import find_yosys
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Bench,
    FullRandom,
    Mask,
    RandomWords,
    Range,
    RefModel,
    State,
    Weighted,
    ref_model,
    u1,
    u16,
    u64,
)

_HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++") and find_tool("clang"))
_HAS_GPU_STACK = bool(_HAS_CPU_STACK and find_tool("opt") and find_tool("llc") and detect_gpu())

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _assert_fail_tuple_eq(a, b) -> None:
    assert (a is None) == (b is None), f"first_fail presence mismatch: {a!r} vs {b!r}"
    if a is None:
        return
    assert (
        a.instance_id,
        a.fail_cycle,
        a.checker_id,
        a.subcode,
        a.actual,
        a.expected,
    ) == (
        b.instance_id,
        b.fail_cycle,
        b.checker_id,
        b.subcode,
        b.actual,
        b.expected,
    )


# =============================================================================
# 1. Example 02 (crc64_stream): Exact GPU vs CPU 0-Diff Parity & CompiledBench
# =============================================================================


class _CrcState(State):
    acc: u64 = 0


@ref_model
def _crc64_ref(st: _CrcState, data: u64, last: u1) -> u64:
    nxt = ((st.acc << 1) | (st.acc >> 63)) ^ data ^ 0x9E3779B97F4A7C15
    st.acc = u64(0) if last else nxt
    return nxt


def _build_crc64_bench() -> Bench:
    tb = Bench(
        filelists_rel=[EXAMPLES_DIR / "02_crc64_stream" / "rtl" / "crc64_ip.f"],
        top="crc64_stream",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        frontend="slang",
        random_init=True,
    )
    words = tb.seq("words", RandomWords(count=16, width=64, last_index=15))
    tb.drive_stream(
        words,
        port="in_data",
        valid="in_valid",
        ready="in_ready",
        sideband={"in_last": "last"},
        bubble_prob=0.2,
    )
    tb.drive_ready("out_ready", prob=0.7)
    tb.compare(
        _crc64_ref,
        step_on="in_valid && in_ready",
        inputs={"data": "in_data", "last": "in_last"},
        outputs="out_crc",
        emit_on="in_valid && in_ready && in_last",
        when="out_valid && out_ready",
        align="ordered",
        min_latency=1,
        max_latency=32,
        depth=4,
    )
    tb.assert_always(
        "stall_hold",
        "(prev(in_valid) && !prev(in_ready)) -> (in_valid && in_data == prev(in_data))",
    )
    return tb


@pytest.mark.skipif(not _HAS_CPU_STACK, reason="Requires yosys + verilator + clang + g++")
def test_crc64_stream_cpu_and_gpu_zero_diff(tmp_path: Path) -> None:
    tb_cpu = _build_crc64_bench()
    res_cpu = tb_cpu.run(
        backend="cpu",
        instances=16,
        frames=4,
        seed=2026,
        out_dir=tmp_path / "cpu",
        return_sigs=True,
    )
    assert res_cpu.passed is True, res_cpu.first_fail
    assert res_cpu.effectiveness is not None
    assert res_cpu.effectiveness.drivers["words"]["accepted"] > 0
    assert len(res_cpu.effectiveness.compares) == 1
    assert next(iter(res_cpu.effectiveness.compares.values()))["compared"] > 0
    assert res_cpu.effectiveness.assertions["stall_hold"]["enabled"] > 0

    # CompiledBench repeat runs with different seeds/frames (verifies clean FIFO & driver state reset)
    cb_cpu = _build_crc64_bench().compile(backend="cpu", out_dir=tmp_path / "cb_cpu")
    r_rep1 = cb_cpu.run(instances=8, frames=3, seed=101, return_sigs=True)
    r_rep2 = cb_cpu.run(instances=8, frames=3, seed=202, return_sigs=True)
    r_rep1_again = cb_cpu.run(instances=8, frames=3, seed=101, return_sigs=True)
    assert r_rep1.passed and r_rep2.passed and r_rep1_again.passed
    assert r_rep1.output_sigs == r_rep1_again.output_sigs
    assert r_rep1.output_sigs != r_rep2.output_sigs
    assert r_rep1.effectiveness == r_rep1_again.effectiveness

    if _HAS_GPU_STACK:
        res_gpu = _build_crc64_bench().run(
            backend="gpu",
            instances=16,
            frames=4,
            seed=2026,
            out_dir=tmp_path / "gpu",
            return_sigs=True,
        )
        assert res_gpu.passed is True, res_gpu.first_fail
        assert res_cpu.total_cycles == res_gpu.total_cycles
        assert res_cpu.output_sigs == res_gpu.output_sigs
        assert res_cpu.effectiveness == res_gpu.effectiveness

        cb_gpu = _build_crc64_bench().compile(backend="gpu", out_dir=tmp_path / "cb_gpu")
        g_rep2 = cb_gpu.run(instances=8, frames=3, seed=202, return_sigs=True)
        assert r_rep2.output_sigs == g_rep2.output_sigs
        assert r_rep2.effectiveness == g_rep2.effectiveness


# =============================================================================
# 2. StreamDriverIR: All Samplers (FullRandom, Range, Mask, Weighted),
#    Sidebands (last, first, index), Backpressure & Wide >64b Port Parity
# =============================================================================

_MULTI_STREAM_SV = """\
module multi_stream_dut (
  input  logic        clk,
  input  logic        rst,
  // Stream 0: 16-bit Range + sidebands (last, first, index) + backpressure
  input  logic        s0_valid,
  output logic        s0_ready,
  input  logic [15:0] s0_data,
  input  logic        s0_last,
  input  logic        s0_first,
  input  logic [7:0]  s0_idx,
  // Stream 1: 8-bit Mask
  input  logic        s1_valid,
  input  logic [7:0]  s1_data,
  // Stream 2: 32-bit Weighted
  input  logic        s2_valid,
  input  logic [31:0] s2_data,
  // Stream 3: 96-bit FullRandom (>64b wide port)
  input  logic        s3_valid,
  input  logic [95:0] s3_data,
  // Stream 4: 96-bit Mask (>64b wide port)
  input  logic        s4_valid,
  input  logic [95:0] s4_data,
  // Stream 5: 96-bit Weighted (>64b wide port)
  input  logic        s5_valid,
  input  logic [95:0] s5_data,
  // Stream 6: 96-bit Range (>64b wide port)
  input  logic        s6_valid,
  input  logic [95:0] s6_data,
  output logic [31:0] fold_out
);
  logic [1:0] rdy_cnt;
  // Deterministic combinational backpressure toggling s0_ready
  assign s0_ready = (rdy_cnt != 2'd3);

  always_ff @(posedge clk) begin
    if (rst) begin
      rdy_cnt  <= 2'd0;
      fold_out <= 32'd0;
    end else begin
      rdy_cnt <= rdy_cnt + 2'd1;
      fold_out <= {fold_out[30:0], fold_out[31]}
                ^ (s0_valid && s0_ready ? {s0_idx, 6'd0, s0_first, s0_last, s0_data} : 32'd0)
                ^ (s1_valid ? {24'd0, s1_data} : 32'd0)
                ^ (s2_valid ? s2_data : 32'd0)
                ^ (s3_valid ? (s3_data[31:0] ^ s3_data[63:32] ^ s3_data[95:64]) : 32'd0)
                ^ (s4_valid ? (s4_data[31:0] ^ s4_data[63:32] ^ s4_data[95:64]) : 32'd0)
                ^ (s5_valid ? (s5_data[31:0] ^ s5_data[63:32] ^ s5_data[95:64]) : 32'd0)
                ^ (s6_valid ? (s6_data[31:0] ^ s6_data[63:32] ^ s6_data[95:64]) : 32'd0);
    end
  end
endmodule
"""


@pytest.mark.skipif(not _HAS_CPU_STACK, reason="Requires yosys + verilator + clang + g++")
def test_stream_driver_samplers_sidebands_and_wide_zero_diff(tmp_path: Path) -> None:
    sv = tmp_path / "multi_stream_dut.sv"
    sv.write_text(_MULTI_STREAM_SV, encoding="utf-8")

    def _make_tb() -> Bench:
        tb = Bench(sources=[sv], top="multi_stream_dut", reset_cycles=2)
        s0 = tb.seq("s0", RandomWords(count=6, width=16, last_index=5, sampler=Range(100, 500)))
        s1 = tb.seq("s1", RandomWords(count=4, width=8, sampler=Mask(mask=0x3C, fixed_ones=0x81)))
        s2 = tb.seq(
            "s2",
            RandomWords(
                count=8,
                width=32,
                sampler=Weighted(((0x11111111, 1), (0x22222222, 3), (0x33333333, 6))),
            ),
        )
        s3 = tb.seq("s3", RandomWords(count=4, width=96, sampler=FullRandom()))
        s4 = tb.seq(
            "s4",
            RandomWords(
                count=4,
                width=96,
                sampler=Mask(mask=(0xFFFF << 64) | 0xFF, fixed_ones=(1 << 80) | 0xA00),
            ),
        )
        s5 = tb.seq(
            "s5",
            RandomWords(
                count=4,
                width=96,
                sampler=Weighted((((1 << 70) | 0x1234, 2), ((3 << 80) | 0x5678, 5))),
            ),
        )
        s6 = tb.seq(
            "s6",
            RandomWords(
                count=4,
                width=96,
                sampler=Range((1 << 72) + 10, (1 << 72) + 1000),
            ),
        )

        tb.drive_stream(
            s0,
            port="s0_data",
            valid="s0_valid",
            ready="s0_ready",
            sideband={"s0_last": "last", "s0_first": "first", "s0_idx": "index"},
            bubble_prob=0.25,
        )
        tb.drive_stream(s1, port="s1_data", valid="s1_valid", bubble_prob=0.1)
        tb.drive_stream(s2, port="s2_data", valid="s2_valid", bubble_prob=0.0)
        tb.drive_stream(s3, port="s3_data", valid="s3_valid", bubble_prob=0.3)
        tb.drive_stream(s4, port="s4_data", valid="s4_valid", bubble_prob=0.1)
        tb.drive_stream(s5, port="s5_data", valid="s5_valid", bubble_prob=0.1)
        tb.drive_stream(s6, port="s6_data", valid="s6_valid", bubble_prob=0.1)

        # Verify stall stability, Range bounds, Mask invariant, Weighted values, and sideband index
        tb.assert_always(
            "s0_stall_hold",
            "(prev(s0_valid) && !prev(s0_ready)) -> "
            "(s0_valid && s0_data == prev(s0_data) && s0_last == prev(s0_last) && "
            "s0_first == prev(s0_first) && s0_idx == prev(s0_idx))",
        )
        tb.assert_always("s0_range", "s0_data >= 100 && s0_data <= 500", when="s0_valid")
        tb.assert_always("s1_mask", "(s1_data & 195) == 129", when="s1_valid")
        tb.assert_always(
            "s2_weighted",
            "s2_data == 286331153 || s2_data == 572662306 || s2_data == 858993459",
            when="s2_valid",
        )
        tb.cover("s0_idx_cov", "s0_idx", when="s0_valid && s0_ready", bins={f"i{i}": i for i in range(6)})
        return tb

    res_cpu = _make_tb().run(
        backend="cpu", instances=16, cycles=80, seed=77, out_dir=tmp_path / "cpu", return_sigs=True
    )
    assert res_cpu.passed is True, res_cpu.first_fail
    assert res_cpu.effectiveness is not None
    assert res_cpu.effectiveness.drivers["s0"]["generated"] > res_cpu.effectiveness.drivers["s0"]["accepted"] > 0

    if _HAS_GPU_STACK:
        res_gpu = _make_tb().run(
            backend="gpu", instances=16, cycles=80, seed=77, out_dir=tmp_path / "gpu", return_sigs=True
        )
        assert res_gpu.passed is True, res_gpu.first_fail
        assert res_cpu.output_sigs == res_gpu.output_sigs
        assert res_cpu.coverage == res_gpu.coverage
        assert res_cpu.effectiveness == res_gpu.effectiveness


# =============================================================================
# 3. CompareIR(align="ordered"): Mismatch + Repro, Overflow, Underflow,
#    Min/Max Latency, Timeout, Bypass & Multi-Output GPU vs CPU 0-Diff
# =============================================================================

_PIPE_ORDER_SV = """\
module pipe_order_dut #(
  parameter int LAT = 2,
  parameter bit INJECT_BUG = 0,
  parameter bit SPURIOUS_OUT = 0,
  parameter bit DROP_OUT = 0
) (
  input  logic        clk,
  input  logic        rst,
  input  logic        in_valid,
  input  logic [15:0] in_data,
  output logic        out_valid,
  output logic [15:0] out_y0,
  output logic [7:0]  out_y1
);
  logic [15:0] d_pipe [0:3];
  logic        v_pipe [0:3];
  logic [7:0]  cyc_cnt;

  always_ff @(posedge clk) begin
    if (rst) begin
      cyc_cnt <= 8'd0;
      for (int i = 0; i < 4; i++) begin
        d_pipe[i] <= 16'd0;
        v_pipe[i] <= 1'b0;
      end
    end else begin
      cyc_cnt <= cyc_cnt + 8'd1;
      d_pipe[0] <= in_data;
      v_pipe[0] <= in_valid;
      for (int i = 1; i < 4; i++) begin
        d_pipe[i] <= d_pipe[i-1];
        v_pipe[i] <= v_pipe[i-1];
      end
    end
  end

  logic        raw_v;
  logic [15:0] raw_d;
  always_comb begin
    if (LAT == 0) begin
      raw_v = in_valid;
      raw_d = in_data;
    end else begin
      raw_v = v_pipe[LAT-1];
      raw_d = d_pipe[LAT-1];
    end
    out_valid = DROP_OUT ? 1'b0 : (SPURIOUS_OUT ? (raw_v || (cyc_cnt == 8'd2)) : raw_v);
    out_y0    = (INJECT_BUG && cyc_cnt == 8'd9) ? (raw_d ^ 16'h00FF) : (raw_d + 16'd3);
    out_y1    = raw_d[7:0] ^ 8'hA5;
  end
endmodule
"""


@ref_model
def _pipe_ref_y0(d: u16) -> u16:
    return u16(d + 3)


_MULTI_OUT_REF_C = """\
#include <stdint.h>
void pipe_multi_ref(uint16_t d, uint64_t *y0, uint64_t *y1) {
    *y0 = (uint64_t)((uint16_t)(d + 3u));
    *y1 = (uint64_t)((uint8_t)((d & 0xFFu) ^ 0xA5u));
}
"""


@pytest.mark.skipif(not _HAS_CPU_STACK, reason="Requires yosys + verilator + clang + g++")
def test_ordered_compare_failures_bypass_multi_out_and_repro(tmp_path: Path) -> None:
    sv = tmp_path / "pipe_order_dut.sv"
    sv.write_text(_PIPE_ORDER_SV, encoding="utf-8")

    # 3a. Multi-output ordered pass + same-cycle bypass (LAT=0)
    ref_multi = RefModel.from_c(
        _MULTI_OUT_REF_C,
        entry="pipe_multi_ref",
        step_on="in_valid",
        inputs={"d": "in_data"},
        outputs={"y0": "out_y0", "y1": "out_y1"},
    )

    def _write_variant(name: str, *, lat: int, inject_bug: int = 0, spurious: int = 0, drop: int = 0) -> Path:
        p = tmp_path / f"{name}.sv"
        src = (
            _PIPE_ORDER_SV
            .replace("parameter int LAT = 2,", f"parameter int LAT = {lat},")
            .replace("parameter bit INJECT_BUG = 0,", f"parameter bit INJECT_BUG = {inject_bug},")
            .replace("parameter bit SPURIOUS_OUT = 0,", f"parameter bit SPURIOUS_OUT = {spurious},")
            .replace("parameter bit DROP_OUT = 0", f"parameter bit DROP_OUT = {drop}")
        )
        p.write_text(src, encoding="utf-8")
        return p

    # (i) Bypass (LAT=0) + multi-output ordered compare
    sv_byp = _write_variant("pipe_byp", lat=0)
    def _mk_byp() -> Bench:
        tb = Bench(sources=[sv_byp], top="pipe_order_dut", reset_cycles=2)
        s = tb.seq("din", RandomWords(count=8, width=16))
        tb.drive_stream(s, port="in_data", valid="in_valid", bubble_prob=0.3)
        tb.compare(
            ref_multi,
            name="ord_byp",
            emit_on="in_valid",
            when="out_valid",
            align="ordered",
            min_latency=0,
            max_latency=0,
            depth=2,
        )
        return tb

    r_byp_cpu = _mk_byp().run(backend="cpu", instances=8, cycles=40, seed=11, out_dir=tmp_path / "byp_cpu", return_sigs=True)
    assert r_byp_cpu.passed is True, r_byp_cpu.first_fail
    if _HAS_GPU_STACK:
        r_byp_gpu = _mk_byp().run(backend="gpu", instances=8, cycles=40, seed=11, out_dir=tmp_path / "byp_gpu", return_sigs=True)
        assert r_byp_gpu.passed is True
        assert r_byp_cpu.output_sigs == r_byp_gpu.output_sigs
        assert r_byp_cpu.effectiveness == r_byp_gpu.effectiveness

    # (ii) Value mismatch (subcode=0) + CPU waveform repro
    sv_bug = _write_variant("pipe_bug", lat=2, inject_bug=1)
    def _mk_bug() -> Bench:
        tb = Bench(sources=[sv_bug], top="pipe_order_dut", reset_cycles=2)
        s = tb.seq("din", RandomWords(count=16, width=16))
        tb.drive_stream(s, port="in_data", valid="in_valid", bubble_prob=0.0)
        tb.compare(
            _pipe_ref_y0,
            name="ord_bug",
            step_on="in_valid",
            inputs={"d": "in_data"},
            outputs="out_y0",
            emit_on="in_valid",
            when="out_valid",
            align="ordered",
            min_latency=1,
            max_latency=4,
            depth=4,
        )
        return tb

    r_bug_cpu = _mk_bug().run(backend="cpu", instances=8, cycles=32, seed=42, out_dir=tmp_path / "bug_cpu", return_sigs=True)
    assert r_bug_cpu.passed is False
    assert r_bug_cpu.first_fail is not None
    assert r_bug_cpu.first_fail.subcode == 0
    vcd_path = tmp_path / "bug_repro.vcd"
    repro = r_bug_cpu.first_fail.repro(waveform_out=vcd_path)
    assert repro.parity_ok is True
    assert vcd_path.is_file() and vcd_path.with_suffix(".tape").is_file()
    if _HAS_GPU_STACK:
        r_bug_gpu = _mk_bug().run(backend="gpu", instances=8, cycles=32, seed=42, out_dir=tmp_path / "bug_gpu", return_sigs=True)
        assert r_bug_cpu.failed_instances == r_bug_gpu.failed_instances
        _assert_fail_tuple_eq(r_bug_cpu.first_fail, r_bug_gpu.first_fail)
        assert r_bug_cpu.output_sigs == r_bug_gpu.output_sigs
        assert r_bug_cpu.effectiveness == r_bug_gpu.effectiveness

    # (iii) FIFO overflow (subcode=1): LAT=3 with depth=2 and continuous valid input
    sv_ovf = _write_variant("pipe_ovf", lat=3)
    def _mk_ovf() -> Bench:
        tb = Bench(sources=[sv_ovf], top="pipe_order_dut", reset_cycles=2)
        s = tb.seq("din", RandomWords(count=16, width=16))
        tb.drive_stream(s, port="in_data", valid="in_valid", bubble_prob=0.0)
        tb.compare(
            _pipe_ref_y0,
            name="ord_ovf",
            step_on="in_valid",
            inputs={"d": "in_data"},
            outputs="out_y0",
            emit_on="in_valid",
            when="out_valid",
            align="ordered",
            depth=2,
        )
        return tb

    r_ovf_cpu = _mk_ovf().run(backend="cpu", instances=4, cycles=20, seed=5, out_dir=tmp_path / "ovf_cpu", return_sigs=True)
    assert r_ovf_cpu.passed is False
    assert r_ovf_cpu.first_fail is not None
    assert (r_ovf_cpu.first_fail.subcode, r_ovf_cpu.first_fail.actual, r_ovf_cpu.first_fail.expected) == (1, 2, 2)
    if _HAS_GPU_STACK:
        r_ovf_gpu = _mk_ovf().run(backend="gpu", instances=4, cycles=20, seed=5, out_dir=tmp_path / "ovf_gpu", return_sigs=True)
        _assert_fail_tuple_eq(r_ovf_cpu.first_fail, r_ovf_gpu.first_fail)
        assert r_ovf_cpu.effectiveness == r_ovf_gpu.effectiveness

    # (iv) FIFO underflow (subcode=2): spurious out_valid when queue is empty
    sv_udf = _write_variant("pipe_udf", lat=2, spurious=1)
    def _mk_udf() -> Bench:
        tb = Bench(sources=[sv_udf], top="pipe_order_dut", reset_cycles=2)
        tb.drive_const("in_valid", 0)
        tb.drive_const("in_data", 0)
        tb.compare(
            _pipe_ref_y0,
            name="ord_udf",
            step_on="in_valid",
            inputs={"d": "in_data"},
            outputs="out_y0",
            emit_on="in_valid",
            when="out_valid",
            align="ordered",
            depth=4,
        )
        return tb

    r_udf_cpu = _mk_udf().run(backend="cpu", instances=4, cycles=16, seed=5, out_dir=tmp_path / "udf_cpu", return_sigs=True)
    assert r_udf_cpu.passed is False
    assert r_udf_cpu.first_fail is not None
    assert (r_udf_cpu.first_fail.subcode, r_udf_cpu.first_fail.actual, r_udf_cpu.first_fail.expected) == (2, 3, 0)
    if _HAS_GPU_STACK:
        r_udf_gpu = _mk_udf().run(backend="gpu", instances=4, cycles=16, seed=5, out_dir=tmp_path / "udf_gpu", return_sigs=True)
        _assert_fail_tuple_eq(r_udf_cpu.first_fail, r_udf_gpu.first_fail)
        assert r_udf_cpu.effectiveness == r_udf_gpu.effectiveness

    # (v) min_latency violation (subcode=3): LAT=1 with min_latency=2
    sv_minl = _write_variant("pipe_minl", lat=1)
    def _mk_minl() -> Bench:
        tb = Bench(sources=[sv_minl], top="pipe_order_dut", reset_cycles=2)
        s = tb.seq("din", RandomWords(count=8, width=16))
        tb.drive_stream(s, port="in_data", valid="in_valid", bubble_prob=0.0)
        tb.compare(
            _pipe_ref_y0,
            name="ord_minl",
            step_on="in_valid",
            inputs={"d": "in_data"},
            outputs="out_y0",
            emit_on="in_valid",
            when="out_valid",
            align="ordered",
            min_latency=2,
            depth=4,
        )
        return tb

    r_minl_cpu = _mk_minl().run(backend="cpu", instances=4, cycles=16, seed=5, out_dir=tmp_path / "minl_cpu", return_sigs=True)
    assert r_minl_cpu.passed is False
    assert r_minl_cpu.first_fail is not None
    assert (r_minl_cpu.first_fail.subcode, r_minl_cpu.first_fail.actual, r_minl_cpu.first_fail.expected) == (3, 1, 2)
    if _HAS_GPU_STACK:
        r_minl_gpu = _mk_minl().run(backend="gpu", instances=4, cycles=16, seed=5, out_dir=tmp_path / "minl_gpu", return_sigs=True)
        _assert_fail_tuple_eq(r_minl_cpu.first_fail, r_minl_gpu.first_fail)

    # (vi) max_latency timeout on non-popping cycle (subcode=4) + pending_leak accounting
    sv_to = _write_variant("pipe_to", lat=2, drop=1)
    def _mk_to() -> Bench:
        tb = Bench(sources=[sv_to], top="pipe_order_dut", reset_cycles=2)
        s = tb.seq("din", RandomWords(count=8, width=16))
        tb.drive_stream(s, port="in_data", valid="in_valid", bubble_prob=0.5)
        tb.compare(
            _pipe_ref_y0,
            name="ord_to",
            step_on="in_valid",
            inputs={"d": "in_data"},
            outputs="out_y0",
            emit_on="in_valid",
            when="out_valid",
            align="ordered",
            max_latency=3,
            depth=8,
        )
        return tb

    r_to_cpu = _mk_to().run(backend="cpu", instances=4, cycles=20, seed=9, out_dir=tmp_path / "to_cpu", return_sigs=True)
    assert r_to_cpu.passed is False
    assert r_to_cpu.first_fail is not None
    assert (r_to_cpu.first_fail.subcode, r_to_cpu.first_fail.actual, r_to_cpu.first_fail.expected) == (4, 4, 3)
    assert r_to_cpu.effectiveness is not None
    assert r_to_cpu.effectiveness.compares["ord_to"]["pending"] > 0
    assert r_to_cpu.effectiveness.compares["ord_to"]["pending_leak"] is True
    if _HAS_GPU_STACK:
        r_to_gpu = _mk_to().run(backend="gpu", instances=4, cycles=20, seed=9, out_dir=tmp_path / "to_gpu", return_sigs=True)
        _assert_fail_tuple_eq(r_to_cpu.first_fail, r_to_gpu.first_fail)
        assert r_to_cpu.effectiveness == r_to_gpu.effectiveness
