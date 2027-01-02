"""Tests for @ref_model Python AST-to-LLVM frontend and external .c RefModel.from_c()."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rtljet.frontend.yosys import find_yosys
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool
from rtljet.verify import (
    Bench,
    RandomWords,
    RefModel,
    State,
    i8,
    ref_model,
    u1,
    u8,
    u16,
    u32,
    u64,
)
from rtljet.verify.ir import audit_and_parse_ref_llvm

HAS_YOSYS = find_yosys() is not None
HAS_OPT = find_tool("opt") is not None and find_tool("llc") is not None
HAS_CLANG = find_tool("clang") is not None
try:
    HAS_GPU = detect_gpu() is not None
except Exception:
    HAS_GPU = False

HAS_FULL_STACK = HAS_YOSYS and HAS_OPT and HAS_GPU

CRC64_POLY = 0x9E3779B97F4A7C15

CLEAN_CRC64_SV = """\
module crc64_stream (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    output wire        in_ready,
    input  wire [63:0] in_data,
    input  wire        in_last,
    output reg         out_valid,
    input  wire        out_ready,
    output reg  [63:0] out_crc
);
    reg [63:0] acc;
    assign in_ready = !out_valid || out_ready;

    wire [63:0] rot = {acc[62:0], acc[63]};
    wire [63:0] nxt = rot ^ in_data ^ 64'h9e3779b97f4a7c15;

    always @(posedge clk) begin
        if (!rst_n) begin
            acc       <= 64'd0;
            out_valid <= 1'b0;
            out_crc   <= 64'd0;
        end else begin
            if (out_valid && out_ready)
                out_valid <= 1'b0;
            if (in_valid && in_ready) begin
                if (in_last) begin
                    out_valid <= 1'b1;
                    out_crc   <= nxt;
                    acc       <= 64'd0;
                end else begin
                    acc       <= nxt;
                end
            end
        end
    end
endmodule
"""

BUGGY_CRC64_SV = CLEAN_CRC64_SV.replace(
    "out_crc   <= nxt;",
    "out_crc   <= (in_data[5:0] == 6'h2a) ? (nxt ^ 64'h00000001_00000000) : nxt;",
)

MULTI_OUT_SV = """\
module multi_out_alu (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire [7:0]  op,
    output reg  [31:0] res_lo,
    output reg  [7:0]  res_tag
);
    always @(posedge clk) begin
        if (!rst_n) begin
            res_lo  <= 32'd0;
            res_tag <= 8'd0;
        end else begin
            if (op[1:0] == 2'd0)
                res_lo <= a + b;
            else if (op[1:0] == 2'd1)
                res_lo <= a ^ b;
            else
                res_lo <= a & b;
            res_tag <= (a[7:0] ^ b[7:0]) + op;
        end
    end
endmodule
"""

CRC8_BYTE_SV = """\
module crc8_byte (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] din,
    output reg  [7:0] dout
);
    integer k;
    reg [7:0] c;
    always @(*) begin
        c = dout;
        for (k = 7; k >= 0; k = k - 1) begin
            if (c[7] ^ din[k])
                c = {c[6:0], 1'b0} ^ 8'h07;
            else
                c = {c[6:0], 1'b0};
        end
    end
    always @(posedge clk) begin
        if (!rst_n)
            dout <= 8'hFF;
        else
            dout <= c;
    end
endmodule
"""

# Minimal K=4 convolutional encoder + 2-state metric accumulator DUT for freestanding C Viterbi-style struct test
VITERBI_METRIC_SV = """\
module viterbi_metric_unit (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       in_valid,
    input  wire [2:0] sym0,
    input  wire [2:0] sym1,
    output reg  [7:0] best_metric
);
    // Map 3-bit signed LLR (6->-2, 7->-1, 0->0, 1->+1, 2->+2, else +1) exactly like FEC_decoder.c
    function signed [3:0] map_llr(input [2:0] s);
        case (s)
            3'd6: map_llr = -4'sd2;
            3'd7: map_llr = -4'sd1;
            3'd0: map_llr = 4'sd0;
            3'd1: map_llr = 4'sd1;
            3'd2: map_llr = 4'sd2;
            default: map_llr = 4'sd1;
        endcase
    endfunction

    reg [7:0] m0, m1;
    wire signed [3:0] cw0 = map_llr(sym0);
    wire signed [3:0] cw1 = map_llr(sym1);
    wire signed [4:0] bm  = cw0 + cw1;
    wire [7:0] min_m = (m0 < m1) ? m0 : m1;
    wire [7:0] n0 = m0 - min_m;
    wire [7:0] n1 = m1 - min_m;
    wire signed [8:0] cand0 = $signed({1'b0, n0}) + bm;
    wire signed [8:0] cand1 = $signed({1'b0, n1}) - bm;
    wire [7:0] next_m0 = (cand0 < 0) ? 8'd0 : cand0[7:0];
    wire [7:0] next_m1 = (cand1 < 0) ? 8'd0 : cand1[7:0];

    always @(posedge clk) begin
        if (!rst_n) begin
            m0 <= 8'd0;
            m1 <= 8'd0;
            best_metric <= 8'd0;
        end else if (in_valid) begin
            m0 <= next_m0;
            m1 <= next_m1;
            best_metric <= (next_m0 >= next_m1) ? next_m0 : next_m1;
        end
    end
endmodule
"""


class KernelFrontendUnitTests(unittest.TestCase):
    def test_stateful_kernel_ir_and_audit(self) -> None:
        class MixState(State):
            flag: u1 = 1
            cnt: u8 = 5
            acc: u64 = 0x1234

        @ref_model
        def mix_step(st: MixState, data: u64, last: u1) -> u64:
            """Stateful step with outer constant and ternary."""
            rot = (st.acc << 1) | (st.acc >> 63)
            nxt = rot ^ data ^ CRC64_POLY
            st.acc = u64(0) if last else nxt
            st.cnt += u8(1)
            st.flag = u1(0) if st.flag else u1(1)
            return nxt

        self.assertEqual(mix_step.entry, "mix_step")
        self.assertEqual(mix_step.reset_entry, "mix_step_reset")
        self.assertEqual(mix_step.state_bytes, 16)
        self.assertEqual(mix_step.input_names, ("data", "last"))

        _, entry_sig, reset_sig = audit_and_parse_ref_llvm(
            mix_step.llvm_ir, mix_step.entry, mix_step.reset_entry
        )
        self.assertEqual(entry_sig.ret_type, "i64")
        self.assertEqual(entry_sig.param_types, ("ptr", "i64", "i1"))
        self.assertIsNotNone(reset_sig)
        assert reset_sig is not None
        self.assertEqual(reset_sig.param_types, ("ptr",))

    def test_multi_output_kernel_ir(self) -> None:
        @ref_model
        def split_word(x: u32) -> tuple[u16, u16]:
            lo = u16(x & 0xFFFF)
            hi = u16((x >> 16) & 0xFFFF)
            return (lo, hi)

        rm = split_word.to_ref_model(outputs={"out_0": "lo_p", "out_1": "hi_p"})
        resolved = rm.resolve()
        self.assertEqual(resolved.out_mode, "out_ptrs")
        self.assertEqual(resolved.output_ports, ("lo_p", "hi_p"))

    def test_for_loop_break_continue_ir(self) -> None:
        @ref_model
        def pop_prefix(x: u8) -> u8:
            cnt: u8 = 0
            for i in range(8):
                if ((x >> u8(i)) & 1) == 0:
                    break
                cnt += 1
            return cnt

        _, sig, _ = audit_and_parse_ref_llvm(pop_prefix.llvm_ir, "pop_prefix")
        self.assertEqual(sig.ret_type, "i8")
        self.assertEqual(sig.param_types, ("i8",))

    def test_negative_rejections(self) -> None:
        # 1. Float division rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_div(a: u32, b: u32) -> u32:
                return a / b

        # 2. While loop rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_while(a: u32) -> u32:
                while a > 0:
                    a -= 1
                return a

        # 3. Arbitrary call rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_call(a: u32) -> u32:
                return len(a)  # type: ignore[arg-type]

        # 4. Missing return path rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_path(a: u32) -> u32:
                if a > 0:
                    return a

        # 5. Out-of-range shift constant rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_shift(a: u8) -> u8:
                return a << 8

        # 6. Empty State rejected
        class EmptyState(State):
            pass

        with self.assertRaises(ValueError):

            @ref_model
            def bad_state(st: EmptyState, x: u8) -> u8:
                return x

        # 7. Mixed signed/unsigned rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_mix(a: u16, b: i8) -> u1:
                return a > b

        # 8. Uninitialized local across branch rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_uninit(c: u1) -> u32:
                if c:
                    x = u32(7)
                return x

        # 9. Cross-branch implicit narrowing rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_narrow(c: u1, a: u32, b: u64) -> u32:
                if c:
                    x = a
                else:
                    x = b
                return x

        # 10. for-loop target colliding with narrower u8 param rejected
        with self.assertRaises(ValueError):

            @ref_model
            def bad_for_target(i: u8) -> u8:
                for i in range(4):
                    pass
                return i

    def test_stage3_hardening_bool_collisions_inheritance_shortcircuit_and_keys(self) -> None:
        # 1. bool(2) -> 1 (truthiness, not LSB truncation)
        @ref_model
        def bool_check(x: u8) -> tuple[u1, u1]:
            return (bool(2), bool(x))

        self.assertIn("store i1 1, ptr %out_0", bool_check.llvm_ir)
        self.assertIn("icmp ne i8", bool_check.llvm_ir)

        # 2. Parameter names 'entry', 'ld0', 'loc_x' do not collide with generated IR labels/SSA
        @ref_model
        def tricky_names(entry: u32, ld0: u32, loc_x: u32) -> u32:
            x = entry + ld0 + loc_x
            return x

        _, sig, _ = audit_and_parse_ref_llvm(tricky_names.llvm_ir, "tricky_names")
        self.assertEqual(sig.param_names, ("entry", "ld0", "loc_x"))

        # 3. State inheritance preserves parent fields
        class BaseSt(State):
            a: u8 = 3

        class ChildSt(BaseSt):
            b: u32 = 7

        @ref_model
        def inherit_step(st: ChildSt, x: u32) -> u32:
            st.a += u8(1)
            st.b += x
            return st.b

        self.assertEqual(inherit_step.state_bytes, 8)
        self.assertIn("store i8 3", inherit_step.llvm_ir)
        self.assertIn("store i32 7", inherit_step.llvm_ir)

        # 4. Short-circuit BoolOp & IfExp + dynamic shift guard
        @ref_model
        def safe_ops(x: u32, sh: u8) -> u32:
            ok = (x != 0) and ((u32(10) // x) != 0)
            v = (u32(10) // x) if ok else u32(0)
            return v << sh

        self.assertIn("shrng", safe_ops.llvm_ir)
        self.assertIn("bool_rhs", safe_ops.llvm_ir)
        self.assertIn("tern_t", safe_ops.llvm_ir)

        # 5. KernelRef.to_ref_model validates input & multi-output keys
        with self.assertRaises(ValueError):
            tricky_names.to_ref_model(inputs={"wrong": "a"}, outputs="out")
        with self.assertRaises(ValueError):
            bool_check.to_ref_model(outputs={"hi": "p0", "lo": "p1"})

    @unittest.skipUnless(HAS_CLANG, "Requires clang")
    def test_cpu_only_ref_model_from_c_named_binding_and_path_errors(self) -> None:
        # Reversed dict order must bind by C parameter name (-fno-discard-value-names)
        c_src = "unsigned int sub_u32(unsigned int a, unsigned int b) { return a - b; }"
        rm = RefModel.from_c(
            c_src,
            entry="sub_u32",
            inputs={"b": "dut_b", "a": "dut_a"},
            outputs={"out": "dut_out"},
        )
        resolved = rm.resolve()
        self.assertEqual(resolved.entry_sig.param_names, ("a", "b"))
        self.assertEqual(resolved.input_ports, ("dut_a", "dut_b"))

        # Nonexistent .c path string raises FileNotFoundError instead of clang syntax error
        with self.assertRaises(FileNotFoundError):
            RefModel.from_c("nonexistent_ref_model_file.c", entry="step", outputs={"o": "o"})


@unittest.skipUnless(HAS_FULL_STACK, "Requires Yosys + LLVM + CUDA GPU")
class KernelAndExternalCGpuTests(unittest.TestCase):
    def test_kernel_stateful_64bit_crc_gpu_pass_and_catch_bug(self) -> None:
        class Crc64State(State):
            acc: u64 = 0

        @ref_model
        def crc64_step(st: Crc64State, data: u64, last: u1) -> u64:
            rot = (st.acc << 1) | (st.acc >> 63)
            nxt = rot ^ data ^ CRC64_POLY
            st.acc = u64(0) if last else nxt
            return nxt

        with tempfile.TemporaryDirectory() as td:
            # 1. Clean DUT passes
            sv_clean = Path(td) / "crc64_clean.sv"
            sv_clean.write_text(CLEAN_CRC64_SV, encoding="utf-8")
            tb = Bench(sources=[sv_clean], top="crc64_stream")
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
            tb.compare(
                crc64_step,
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
            res = tb.run(instances=256, frames=6, seed=77, out_dir=Path(td) / "out_clean")
            self.assertTrue(res.passed, f"Unexpected failure: {res.first_fail}")

            # 2. Buggy DUT is caught with exact upper-32-bit mismatch
            sv_bug = Path(td) / "crc64_buggy.sv"
            sv_bug.write_text(BUGGY_CRC64_SV, encoding="utf-8")
            tb_bug = Bench(sources=[sv_bug], top="crc64_stream")
            words_b = tb_bug.seq("words", RandomWords(count=4, width=64, last_index=3))
            tb_bug.drive_stream(
                words_b,
                port="in_data",
                valid="in_valid",
                ready="in_ready",
                sideband={"in_last": "last"},
                bubble_prob=0.15,
            )
            tb_bug.drive_ready("out_ready", prob=0.75)
            tb_bug.compare(
                crc64_step,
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
            res_bug = tb_bug.run(instances=512, frames=6, seed=77, out_dir=Path(td) / "out_bug")
            self.assertFalse(res_bug.passed)
            self.assertIsNotNone(res_bug.first_fail)
            assert res_bug.first_fail is not None
            self.assertEqual(res_bug.first_fail.actual ^ res_bug.first_fail.expected, 1 << 32)

    def test_kernel_multi_output_and_for_loop_gpu_pass(self) -> None:
        @ref_model
        def alu_ref(a: u32, b: u32, op: u8) -> tuple[u32, u8]:
            sel = op & u8(3)
            if sel == 0:
                lo = a + b
            elif sel == 1:
                lo = a ^ b
            else:
                lo = a & b
            tag = u8((a & 0xFF) ^ (b & 0xFF)) + op
            return (lo, tag)

        class Crc8State(State):
            reg: u8 = 0xFF

        @ref_model
        def crc8_byte_step(st: Crc8State, din: u8) -> u8:
            c = st.reg
            for k in range(7, -1, -1):
                bit = (din >> u8(k)) & u8(1)
                fb = ((c >> 7) ^ bit) & u8(1)
                nxt = (c << 1) & u8(0xFF)
                c = nxt ^ u8(0x07) if fb else nxt
            st.reg = c
            return c

        with tempfile.TemporaryDirectory() as td:
            sv1 = Path(td) / "multi_out_alu.sv"
            sv1.write_text(MULTI_OUT_SV, encoding="utf-8")
            tb1 = Bench(sources=[sv1], top="multi_out_alu")
            tb1.compare(
                alu_ref,
                outputs={"out_0": "res_lo", "out_1": "res_tag"},
                align="fixed",
                latency=1,
            )
            res1 = tb1.run(instances=256, cycles=64, seed=42, out_dir=Path(td) / "out1")
            self.assertTrue(res1.passed, f"Multi-output @ref_model mismatch: {res1.first_fail}")

            sv2 = Path(td) / "crc8_byte.sv"
            sv2.write_text(CRC8_BYTE_SV, encoding="utf-8")
            tb2 = Bench(sources=[sv2], top="crc8_byte")
            tb2.compare(
                crc8_byte_step,
                outputs="dout",
                align="fixed",
                latency=1,
            )
            res2 = tb2.run(instances=256, cycles=64, seed=99, out_dir=Path(td) / "out2")
            self.assertTrue(res2.passed, f"Loop @ref_model CRC8 mismatch: {res2.first_fail}")

    @unittest.skipUnless(HAS_CLANG, "Requires clang")
    def test_external_c_file_viterbi_metric_gpu_pass(self) -> None:
        """Compile an external freestanding .c file (modeled on FEC_decoder.c LLR/ACS) via RefModel.from_c(Path)."""
        c_file_content = """\
#include <stdint.h>

typedef struct {
    uint8_t m0;
    uint8_t m1;
} ViterbiMetricState;

static int map_llr(uint8_t s) {
    if (s == 6) return -2;
    if (s == 7) return -1;
    if (s == 0) return 0;
    if (s == 1) return 1;
    if (s == 2) return 2;
    return 1;
}

void viterbi_reset(ViterbiMetricState *st) {
    st->m0 = 0;
    st->m1 = 0;
}

uint8_t viterbi_step(ViterbiMetricState *st, uint8_t sym0, uint8_t sym1) {
    int cw0 = map_llr(sym0 & 7u);
    int cw1 = map_llr(sym1 & 7u);
    int bm  = cw0 + cw1;
    uint8_t min_m = (st->m0 < st->m1) ? st->m0 : st->m1;
    int n0 = (int)(st->m0 - min_m);
    int n1 = (int)(st->m1 - min_m);
    int c0 = n0 + bm;
    int c1 = n1 - bm;
    uint8_t next_m0 = (c0 < 0) ? 0u : (uint8_t)(c0 & 0xFF);
    uint8_t next_m1 = (c1 < 0) ? 0u : (uint8_t)(c1 & 0xFF);
    st->m0 = next_m0;
    st->m1 = next_m1;
    return (next_m0 >= next_m1) ? next_m0 : next_m1;
}
"""
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "fec_metric_ref.c"
            c_path.write_text(c_file_content, encoding="utf-8")
            sv_path = Path(td) / "viterbi_metric_unit.sv"
            sv_path.write_text(VITERBI_METRIC_SV, encoding="utf-8")

            rm = RefModel.from_c(
                c_path,  # Pass external .c file Path directly
                entry="viterbi_step",
                reset_entry="viterbi_reset",
                state_bytes=8,
                step_on="in_valid",
                inputs={"sym0": "sym0", "sym1": "sym1"},
                outputs={"best_metric": "best_metric"},
            )
            tb = Bench(sources=[sv_path], top="viterbi_metric_unit")
            tb.drive_const("in_valid", 1)
            tb.compare(rm, align="fixed", latency=1)
            res = tb.run(instances=256, cycles=64, seed=2026, out_dir=Path(td) / "out")
            self.assertTrue(res.passed, f"External .c file RefModel mismatch: {res.first_fail}")


if __name__ == "__main__":
    unittest.main()
