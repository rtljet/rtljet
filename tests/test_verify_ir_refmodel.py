"""M6.1 tests: VerificationIR, Bench frontend, stateful valid/ready, >32b full-width, RefModel, prev(), Cross."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.verify import Bench, RandomWords, Range, RefModel, Weighted
from rtljet.verify.ir import CompareIR, audit_and_parse_ref_llvm

# 64-bit stateful streaming hash/CRC-like IP with valid/ready handshake on both input and output.
# Accumulates 64-bit words per frame: acc_next = ((acc << 1) | (acc >> 63)) ^ in_data ^ 64'h9e3779b97f4a7c15
# When in_last fires, commits acc_next to output holding register (backpressures in_ready when output full).
CRC64_STREAM_SV_TEMPLATE = """
module crc64_stream (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [63:0] in_data,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic        in_last,
    output logic [63:0] out_crc,
    output logic        out_valid,
    input  logic        out_ready
);
    logic [63:0] acc;
    logic [63:0] out_reg;
    logic        out_v;

    wire out_fire = out_v && out_ready;
    assign in_ready = !out_v || out_ready;

    wire [63:0] rot = {{acc[62:0], acc[63]}};
    wire [63:0] acc_next = rot ^ in_data ^ 64'h9e3779b97f4a7c15;
    wire in_fire = in_valid && in_ready;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc     <= 64'd0;
            out_reg <= 64'd0;
            out_v   <= 1'b0;
        end else begin
            if (in_fire) begin
                if (in_last) begin
                    acc     <= 64'd0;
                    out_reg <= {BUG_EXPR};
                    out_v   <= 1'b1;
                end else begin
                    acc <= acc_next;
                    if (out_fire) out_v <= 1'b0;
                end
            end else if (out_fire) begin
                out_v <= 1'b0;
            end
        end
    end

    assign out_crc   = out_reg;
    assign out_valid = {OUT_VALID_EXPR};
endmodule
"""

CLEAN_CRC64_SV = CRC64_STREAM_SV_TEMPLATE.format(BUG_EXPR="acc_next", OUT_VALID_EXPR="out_v")
# Inject a rare bug flipping bit 48 (in the UPPER 32-bit limb!) when in_data[7:0] == 8'hA5
BUGGY_CRC64_SV = CRC64_STREAM_SV_TEMPLATE.format(
    BUG_EXPR="(in_data[7:0] == 8'hA5) ? (acc_next ^ 64'h0001_0000_0000_0000) : acc_next",
    OUT_VALID_EXPR="out_v",
)
SILENT_CRC64_SV = CRC64_STREAM_SV_TEMPLATE.format(BUG_EXPR="acc_next", OUT_VALID_EXPR="1'b0")

# Stateful bare-metal LLVM IR reference model (reset(ptr %state) + step(ptr %state, i64 %data, i1 %last) -> i64)
STATEFUL_CRC64_LL = """
target datalayout = "e-m:e-p270:32:32-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define internal void @crc64_reset(ptr %state) nounwind {
entry:
  store i64 0, ptr %state, align 8
  ret void
}

define internal i64 @crc64_step(ptr %state, i64 %data, i1 %last) nounwind {
entry:
  %acc = load i64, ptr %state, align 8
  %shl = shl i64 %acc, 1
  %shr = lshr i64 %acc, 63
  %rot = or i64 %shl, %shr
  %x1 = xor i64 %rot, %data
  %nxt = xor i64 %x1, -7046029254386353131
  %store_v = select i1 %last, i64 0, i64 %nxt
  store i64 %store_v, ptr %state, align 8
  ret i64 %nxt
}
"""

# Void out-pointer style RefModel for fixed-latency 1-cycle registered adder
PIPE_ADD_SV = """
module pipe_add (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    input  logic [7:0] b,
    output logic [7:0] y
);
    always_ff @(posedge clk) begin
        if (!rst_n) y <= 8'd0;
        else        y <= a + b;
    end
endmodule
"""

PIPE_ADD_OUTPTR_LL = """
define internal void @add8_step(i8 %a, i8 %b, ptr %out_y) nounwind {
entry:
  %s = add i8 %a, %b
  store i8 %s, ptr %out_y, align 1
  ret void
}
"""

HAS_FULL_STACK = bool(
    find_yosys()
    and shutil.which("opt")
    and shutil.which("llc")
    and rtljet.detect_gpu()
)


class TestM61VerifyIR(unittest.TestCase):
    def test_ref_model_bare_metal_audit_rejects_forbidden_constructs(self) -> None:
        bad_heap = """
        declare ptr @malloc(i64)
        define internal i32 @f(i32 %x) { ret i32 %x }
        """
        with self.assertRaises(ValueError):
            audit_and_parse_ref_llvm(bad_heap, "f")

        bad_libm = """
        declare double @sin(double)
        define internal i32 @f(i32 %x) { ret i32 %x }
        """
        with self.assertRaises(ValueError):
            audit_and_parse_ref_llvm(bad_libm, "f")

        bad_global = """
        @g_state = internal global i32 0, align 4 ; constant comment bypass attempt
        define internal i32 @f(i32 %x) { ret i32 %x }
        """
        with self.assertRaises(ValueError):
            audit_and_parse_ref_llvm(bad_global, "f")

        bad_llvm_math = """
        declare double @llvm.sin.f64(double)
        define internal i32 @f(i32 %x) { ret i32 %x }
        """
        with self.assertRaises(ValueError):
            audit_and_parse_ref_llvm(bad_llvm_math, "f")

        # Named parameter reordering in RefModel.inputs
        rm_reordered = RefModel(
            llvm_ir=STATEFUL_CRC64_LL,
            entry="crc64_step",
            reset_entry="crc64_reset",
            state_bytes=8,
            inputs={"last": "in_last", "data": "in_data"},
            outputs={"crc": "out_crc"},
        ).resolve()
        self.assertEqual(rm_reordered.input_ports, ("in_data", "in_last"))

    def test_compare_bounds_and_explicit_bitsliced_rejection(self) -> None:
        rm = RefModel(
            llvm_ir=STATEFUL_CRC64_LL,
            entry="crc64_step",
            reset_entry="crc64_reset",
            state_bytes=8,
            inputs={"data": "in_data", "last": "in_last"},
            outputs={"crc": "out_crc"},
        ).resolve()

        with self.assertRaises(ValueError):
            CompareIR("bad_depth", rm, None, None, align="ordered", depth=17)
        with self.assertRaises(ValueError):
            CompareIR("bad_lat", rm, None, None, align="fixed", latency=17)
        with self.assertRaises(ValueError):
            CompareIR("bad_minmax", rm, None, None, align="ordered", min_latency=10, max_latency=5)

        tb = Bench(sources=["dummy.sv"], top="crc64_stream", mode="bitsliced")
        tb.compare(
            RefModel(
                llvm_ir=STATEFUL_CRC64_LL,
                entry="crc64_step",
                reset_entry="crc64_reset",
                state_bytes=8,
                inputs={"data": "in_data", "last": "in_last"},
                outputs={"crc": "out_crc"},
            )
        )
        with self.assertRaises(ValueError):
            tb._resolve_backend(tb.lower())

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + LLVM + NVIDIA GPU")
    def test_64bit_stateful_handshake_clean_pass_prev_and_cross_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "crc64_stream.sv"
            sv.write_text(CLEAN_CRC64_SV, encoding="utf-8")

            tb = Bench(sources=[sv], top="crc64_stream", block_size=128)
            words = tb.seq("words", RandomWords(count=8, width=64, last_index=7))
            tb.drive_stream(
                words,
                port="in_data",
                valid="in_valid",
                ready="in_ready",
                sideband={"in_last": "last"},
                bubble_prob=0.25,
            )
            tb.drive_ready("out_ready", prob=0.7)

            rm = RefModel(
                llvm_ir=STATEFUL_CRC64_LL,
                entry="crc64_step",
                reset_entry="crc64_reset",
                state_bytes=8,
                step_on="in_valid && in_ready",
                inputs={"data": "in_data", "last": "in_last"},
                outputs={"crc": "out_crc"},
            )
            tb.compare(
                rm,
                emit_on="in_valid && in_ready && in_last",
                when="out_valid && out_ready",
                align="ordered",
                min_latency=1,
                max_latency=32,
                depth=4,
            )

            # 1-cycle prev() assertion: AXI-stream data & last stability while stalled
            tb.assert_always(
                "handshake_stable_on_stall",
                "(prev(in_valid) && !prev(in_ready)) -> (in_valid && in_data == prev(in_data) && in_last == prev(in_last))",
            )

            stalled = tb.cover("in_stalled", "in_valid && !in_ready")
            last = tb.cover("in_last", "in_last", when="in_valid && in_ready")
            tb.cross("last_x_stall", last, stalled)

            # Non-multiple of block_size (200 vs 128) verifies deadlock-free SharedMem barrier with OOB threads
            res = tb.run(instances=200, frames=8, seed=2026, out_dir=Path(td) / "out")
            self.assertTrue(res.passed, f"Unexpected failure: {res.first_fail}")
            self.assertEqual(res.failed_instances, 0)
            self.assertIsNone(res.first_fail)
            self.assertGreater(res.coverage["in_stalled"]["1"], 0)
            self.assertGreater(res.coverage["in_last"]["1"], 0)
            self.assertGreater(res.coverage["last_x_stall"]["1x0"], 0)
            self.assertEqual(res.coverage["last_x_stall"]["1x1"], 0)

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + LLVM + NVIDIA GPU")
    def test_64bit_upper_limb_bug_exact_catch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "crc64_buggy.sv"
            sv.write_text(BUGGY_CRC64_SV, encoding="utf-8")

            tb = Bench(sources=[sv], top="crc64_stream")
            words = tb.seq("words", RandomWords(count=4, width=64, last_index=3))
            tb.drive_stream(
                words,
                port="in_data",
                valid="in_valid",
                ready="in_ready",
                sideband={"in_last": "last"},
                bubble_prob=0.1,
            )
            tb.drive_ready("out_ready", prob=0.8)
            tb.compare(
                RefModel(
                    llvm_ir=STATEFUL_CRC64_LL,
                    entry="crc64_step",
                    reset_entry="crc64_reset",
                    state_bytes=8,
                    step_on="in_valid && in_ready",
                    inputs={"data": "in_data", "last": "in_last"},
                    outputs={"crc": "out_crc"},
                ),
                emit_on="in_valid && in_ready && in_last",
                when="out_valid && out_ready",
                align="ordered",
                min_latency=1,
                max_latency=32,
                depth=4,
            )

            res = tb.run(instances=1024, frames=8, seed=77, out_dir=Path(td) / "out")
            self.assertFalse(res.passed)
            self.assertIsNotNone(res.first_fail)
            assert res.first_fail is not None
            self.assertEqual(res.first_fail.subcode, 0)
            # Exact bit 48 difference in the upper 32-bit limb proves zero silent truncation!
            self.assertEqual(res.first_fail.actual ^ res.first_fail.expected, 1 << 48)

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + LLVM + NVIDIA GPU")
    def test_ordered_max_latency_timeout_catches_silent_dut(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "crc64_silent.sv"
            sv.write_text(SILENT_CRC64_SV, encoding="utf-8")

            tb = Bench(sources=[sv], top="crc64_stream")
            words = tb.seq("words", RandomWords(count=4, width=64))
            tb.drive_stream(words, port="in_data", valid="in_valid", ready="in_ready", sideband={"in_last": "last"})
            tb.drive_ready("out_ready", prob=1.0)
            tb.compare(
                RefModel(
                    llvm_ir=STATEFUL_CRC64_LL,
                    entry="crc64_step",
                    reset_entry="crc64_reset",
                    state_bytes=8,
                    step_on="in_valid && in_ready",
                    inputs={"data": "in_data", "last": "in_last"},
                    outputs={"crc": "out_crc"},
                ),
                emit_on="in_valid && in_ready && in_last",
                when="out_valid && out_ready",
                align="ordered",
                min_latency=1,
                max_latency=12,
                depth=4,
            )

            res = tb.run(instances=64, cycles=60, seed=5, out_dir=Path(td) / "out")
            self.assertFalse(res.passed)
            assert res.first_fail is not None
            self.assertEqual(res.first_fail.subcode, 4)

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + LLVM + NVIDIA GPU")
    def test_samplers_fixed_latency_and_outptr_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "pipe_add.sv"
            sv.write_text(PIPE_ADD_SV, encoding="utf-8")

            tb = Bench(sources=[sv], top="pipe_add")
            sa = tb.seq("sa", RandomWords(count=16, width=8, sampler=Range(10, 20)))
            sb = tb.seq("sb", RandomWords(count=16, width=8, sampler=Weighted(((1, 3), (2, 1)))))
            tb.drive_stream(sa, port="a")
            tb.drive_stream(sb, port="b")
            tb.compare(
                RefModel(
                    llvm_ir=PIPE_ADD_OUTPTR_LL,
                    entry="add8_step",
                    inputs={"a": "a", "b": "b"},
                    outputs={"y": "y"},
                ),
                align="fixed",
                latency=1,
            )
            tb.assert_always("a_in_range", "a >= 10 && a <= 20")
            tb.assert_always("b_in_set", "b == 1 || b == 2")
            tb.cover("y_bins", "y", bins={"low": (11, 15), "high": (16, 22)})
            # Explicit bins=[0, 1] on >1-bit port must be accepted (F4 regression)
            tb.cover("y_explicit_01", "y", bins=[0, 1])

            res = tb.run(instances=256, cycles=80, seed=11, out_dir=Path(td) / "out")
            self.assertTrue(res.passed, f"Unexpected failure: {res.first_fail}")
            self.assertGreater(res.coverage["y_bins"]["low"], 0)
            self.assertGreater(res.coverage["y_bins"]["high"], 0)
            self.assertEqual(res.jit_spill_bytes, 0)

    @unittest.skipUnless(HAS_FULL_STACK and bool(shutil.which("clang")), "Requires GPU stack + clang")
    def test_ref_model_from_c_stateful_64bit_gpu_pass(self) -> None:
        self.assertIn("RefModel", rtljet.__all__)
        c_code = """
#include <stdint.h>
#include <stdbool.h>

void crc64_reset(uint64_t *state) {
    *state = 0ULL;
}

uint64_t crc64_step(uint64_t *state, uint64_t data, bool last) {
    uint64_t acc = *state;
    uint64_t rot = (acc << 1) | (acc >> 63);
    uint64_t nxt = rot ^ data ^ 0x9e3779b97f4a7c15ULL;
    *state = last ? 0ULL : nxt;
    return nxt;
}
"""
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "crc64_stream.sv"
            sv.write_text(CLEAN_CRC64_SV, encoding="utf-8")

            tb = Bench(sources=[sv], top="crc64_stream")
            words = tb.seq("words", RandomWords(count=4, width=64, last_index=3))
            tb.drive_stream(
                words,
                port="in_data",
                valid="in_valid",
                ready="in_ready",
                sideband={"in_last": "last"},
                bubble_prob=0.15,
            )
            tb.drive_ready("out_ready", prob=0.75)
            rm = RefModel.from_c(
                c_code,
                entry="crc64_step",
                reset_entry="crc64_reset",
                state_bytes=8,
                step_on="in_valid && in_ready",
                inputs={"data": "in_data", "last": "in_last"},
                outputs={"crc": "out_crc"},
            )
            tb.compare(
                rm,
                emit_on="in_valid && in_ready && in_last",
                when="out_valid && out_ready",
                align="ordered",
                min_latency=1,
                max_latency=32,
                depth=4,
            )
            res = tb.run(instances=256, frames=6, seed=123, out_dir=Path(td) / "out")
            self.assertTrue(res.passed, f"Unexpected failure with RefModel.from_c: {res.first_fail}")


if __name__ == "__main__":
    unittest.main()
