"""Tests for T1-B: R07 (biased/sticky/enum/mid-reset), R06 (unreset DFF random init + Verilator parity), R13 (effectiveness & vacuity)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rtljet import Bench, RefModel, detect_gpu
from rtljet.compiler import InputConstraint, compile_design
from rtljet.repro import verify_parity
from rtljet.verify import RandomWords


class TestT1BR07R06R13(unittest.TestCase):
    def test_r07_input_constraint_validation_and_roundtrip(self) -> None:
        c1 = InputConstraint.bias(0.125)
        c2 = InputConstraint.sticky(4)
        c3 = InputConstraint.enum([0x1, 0x3, 0x7])
        c4 = InputConstraint.const(0xA)
        for c in (c1, c2, c3, c4):
            self.assertEqual(InputConstraint.from_dict(c.to_dict()), c)

        with self.assertRaises(ValueError):
            InputConstraint.bias(1.5)
        with self.assertRaises(ValueError):
            InputConstraint.sticky(0)
        with self.assertRaises(ValueError):
            InputConstraint.enum([])
        with self.assertRaises(ValueError):
            InputConstraint(kind="sticky", hold_cycles=2.5)  # type: ignore[arg-type]

    def test_stage3_m1_m2_auto_route_and_warp_kway_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sv = td_p / "tiny.sv"
            sv.write_text(
                """module tiny(input logic clk, input logic rst_n, input logic [3:0] a, output logic [3:0] q);
  always_ff @(posedge clk) if (!rst_n) q <= 4'd0; else q <= a;
endmodule
""",
                encoding="utf-8",
            )
            # M2: mode="auto" on small design (would recommend bitsliced) with input_constraints MUST route cleanly to word
            art = compile_design(
                [sv],
                top="tiny",
                out_dir=td_p / "out_auto",
                mode="auto",
                input_constraints={"a": InputConstraint.enum([1, 2, 3])},
            )
            self.assertEqual(art.mode, "word")

            # M1: explicit warp-kway with random_init or input_constraints must raise ValueError (never silently diverge!)
            with self.assertRaisesRegex(ValueError, "warp-kway"):
                compile_design([sv], top="tiny", out_dir=td_p / "out_kw1", mode="warp-kway", random_init=True)
            with self.assertRaisesRegex(ValueError, "warp-kway"):
                compile_design(
                    [sv],
                    top="tiny",
                    out_dir=td_p / "out_kw2",
                    mode="warp-kway",
                    input_constraints={"a": InputConstraint.const(1)},
                )

    @unittest.skipIf(detect_gpu() is None, "No CUDA GPU detected")
    def test_r07_biased_sticky_enum_mid_reset_gpu_verilator_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sv = td_p / "ctrl_dut.sv"
            sv.write_text(
                """module ctrl_dut(
  input  logic clk,
  input  logic rst_n,
  input  logic vld,
  input  logic [3:0] op,
  input  logic [7:0] mode_cfg,
  output logic [15:0] acc
);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc <= 16'd0;
    end else if (vld) begin
      acc <= acc + {12'd0, op} + {8'd0, mode_cfg};
    end
  end
endmodule
""",
                encoding="utf-8",
            )
            constraints = {
                "vld": InputConstraint.bias(0.25),
                "op": InputConstraint.enum([1, 3, 5, 11]),
                "mode_cfg": InputConstraint.sticky(4),
            }
            art = compile_design(
                [sv],
                top="ctrl_dut",
                out_dir=td_p / "out_r07",
                mode="word",
                input_constraints=constraints,
                mid_reset_prob=0.05,
            )
            mf = json.loads(art.manifest.read_text(encoding="utf-8"))
            self.assertEqual(mf["mid_reset_prob"], 0.05)
            self.assertEqual(mf["input_constraints"]["op"]["values"], [1, 3, 5, 11])

            # 100% bit-exact GPU vs Verilator parity with bias + enum + sticky + mid-run reset!
            par = verify_parity(art.manifest, instances=32, cycles=100, seed=123)
            self.assertTrue(par.passed, f"R07 parity mismatch: {par.mismatches[:5]}")

            # Also verify in Bench that enum constraint only ever produces legal opcodes!
            tb = Bench(sources=[sv], top="ctrl_dut", mode="word", mid_reset_prob=0.02)
            tb.constrain_input("vld", InputConstraint.bias(0.125))
            tb.constrain_input("op", InputConstraint.enum([1, 3, 5]))
            tb.constrain_input("mode_cfg", InputConstraint.sticky(8))
            tb.assert_always("legal_op", "op == 1 || op == 3 || op == 5")
            res = tb.run(instances=64, cycles=60, seed=9, out_dir=td_p / "out_r07_bench")
            self.assertTrue(res.passed, f"Legal enum assertion failed: {res.first_fail}")

    @unittest.skipIf(detect_gpu() is None, "No CUDA GPU detected")
    def test_r06_unreset_dff_random_init_catches_bug_and_verilator_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sv = td_p / "missing_rst.sv"
            sv.write_text(
                """module missing_rst(
  input  logic clk,
  input  logic rst_n,
  input  logic [7:0] d,
  output logic [7:0] q_rst,
  output logic [7:0] q_unrst
);
  always_ff @(posedge clk) begin
    if (!rst_n) q_rst <= 8'd0;
    else q_rst <= q_rst ^ d;
  end
  // Classic missing-reset bug: forgot `if (!rst_n) q_unrst <= 8'd0;`!
  always_ff @(posedge clk) begin
    if (rst_n) q_unrst <= q_unrst ^ d;
  end
endmodule
""",
                encoding="utf-8",
            )
            # 1) Word mode: GPU vs Verilator 100% bit-exact parity with random_init=True!
            art_w = compile_design([sv], top="missing_rst", out_dir=td_p / "out_w", mode="word", random_init=True)
            mf_w = json.loads(art_w.manifest.read_text(encoding="utf-8"))
            self.assertTrue(mf_w["random_init"])
            self.assertGreater(len(mf_w["unreset_dffs"]), 0)
            par_w = verify_parity(art_w.manifest, instances=32, cycles=40, seed=77)
            self.assertTrue(par_w.passed, f"R06 word parity mismatch: {par_w.mismatches[:5]}")

            # 2) Bitsliced mode: GPU vs Verilator 100% bit-exact parity with random_init=True!
            art_b = compile_design([sv], top="missing_rst", out_dir=td_p / "out_b", mode="bitsliced", random_init=True)
            par_b = verify_parity(art_b.manifest, instances=32, cycles=40, seed=77)
            self.assertTrue(par_b.passed, f"R06 bitsliced parity mismatch: {par_b.mismatches[:5]}")

            # 3) Missing reset bug: passes with random_init=False, CAUGHT immediately with random_init=True!
            tb_zero = Bench(sources=[sv], top="missing_rst", mode="word", random_init=False)
            tb_zero.assert_always("eq_after_rst", "q_rst == q_unrst")
            r_zero = tb_zero.run(instances=64, cycles=20, seed=5, out_dir=td_p / "out_zero")
            self.assertTrue(r_zero.passed)

            tb_rand = Bench(sources=[sv], top="missing_rst", mode="word", random_init=True)
            tb_rand.assert_always("eq_after_rst", "q_rst == q_unrst")
            r_rand = tb_rand.run(instances=64, cycles=20, seed=5, out_dir=td_p / "out_rand")
            self.assertFalse(r_rand.passed, "random_init=True should expose missing-reset divergence!")
            self.assertGreater(r_rand.failed_instances, 0)

    @unittest.skipIf(detect_gpu() is None, "No CUDA GPU detected")
    def test_r13_effectiveness_and_assertion_vacuity_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sv = td_p / "vac_dut.sv"
            sv.write_text(
                """module vac_dut(
  input  logic clk,
  input  logic rst_n,
  input  logic in_vld,
  input  logic [7:0] in_data,
  output logic out_vld,
  output logic [7:0] out_data
);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      out_vld  <= 1'b0;
      out_data <= 8'd0;
    end else begin
      out_vld  <= in_vld;
      out_data <= in_data + 8'd1;
    end
  end
endmodule
""",
                encoding="utf-8",
            )
            c_ref = """
#include <stdint.h>
uint32_t inc8(uint32_t x) { return (x + 1u) & 0xFFu; }
"""
            ref = RefModel.from_c(c_ref, entry="inc8", inputs={"x": "in_data"}, outputs={"y": "out_data"})
            tb = Bench(sources=[sv], top="vac_dut", mode="word")
            s = tb.seq("s", RandomWords(count=16, width=8))
            tb.drive_stream(s, port="in_data", valid="in_vld")
            tb.compare(ref, name="cmp_inc", emit_on="in_vld", when="out_vld", align="ordered", depth=4)
            # Active assertion (always enabled)
            tb.assert_always("active_a", "out_data == out_data", when="out_vld")
            # Vacuous assertion (premise never true!)
            tb.assert_always("vacuous_a", "out_data == 0", when="out_vld && !out_vld")
            res = tb.run(instances=32, cycles=40, seed=3, out_dir=td_p / "out_r13")
            self.assertTrue(res.passed, f"Unexpected failure: {res.first_fail}")
            eff = res.effectiveness
            self.assertIsNotNone(eff)
            assert eff is not None
            self.assertFalse(eff.assertions["active_a"]["never_enabled"])
            self.assertGreater(eff.assertions["active_a"]["enabled"], 0)
            self.assertTrue(eff.assertions["vacuous_a"]["never_enabled"])
            self.assertEqual(eff.assertions["vacuous_a"]["enabled"], 0)
            self.assertGreater(eff.compares["cmp_inc"]["generated"], 0)
            self.assertGreater(eff.compares["cmp_inc"]["compared"], 0)
            self.assertGreater(eff.drivers["s"]["accepted"], 0)
            self.assertTrue(eff.has_vacuous)
            rep_txt = eff.format_report()
            self.assertIn("NEVER_ENABLED", rep_txt)
            self.assertIn("vacuous_a", rep_txt)


if __name__ == "__main__":
    unittest.main()
