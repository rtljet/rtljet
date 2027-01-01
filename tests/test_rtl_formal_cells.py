"""Tests for T1-C: R01 RTL $assert / $assume / $cover / $print / $check / $initstate across all 3 backends."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rtljet import Bench, detect_gpu
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.netlist import CellInfo, Netlist, PortInfo


class TestT1CR01FormalCells(unittest.TestCase):
    def test_r01_unsupported_live_fair_rejected(self) -> None:
        nl = Netlist(
            module_name="has_live",
            ports={"clk": PortInfo("clk", "input", [2]), "a": PortInfo("a", "input", [3])},
            comb_cells=[],
            dff_cells=[],
            mem_cells=[],
            ignored_formal_cells=(CellInfo("lv0", "$live", {}, {"A": [3], "EN": ["1"]}),),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported RTL formal/check cells.*\\$live"):
            emit_word_ir(nl)

    @unittest.skipIf(detect_gpu() is None, "No CUDA GPU detected")
    def test_r01_assert_assume_cover_all_three_backends_and_tape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Clean design where $assume filters out a==15 so assert(q != 15) passes,
            #    while cover(q == 7) is hit! Test across word, bitsliced, AND warp-kway!
            clean_sv = td_p / "formal_clean.sv"
            clean_sv.write_text(
                """module formal_clean(
  input  logic clk,
  input  logic rst_n,
  input  logic [3:0] a,
  output logic [3:0] q
);
  always_ff @(posedge clk) begin
    if (!rst_n) q <= 4'd0;
    else q <= a;
  end
  always @(posedge clk) begin
    if (rst_n) begin
      assume(a != 4'd15);
      assert(q != 4'd15);
      cover(q == 4'd7);
    end
  end
endmodule
""",
                encoding="utf-8",
            )
            for mode in ("word", "bitsliced", "warp-kway"):
                tb = Bench(sources=[clean_sv], top="formal_clean", mode=mode)
                res = tb.run(instances=64, cycles=40, seed=11, out_dir=td_p / f"clean_{mode}")
                self.assertTrue(res.passed, f"mode={mode} failed unexpectedly: {res.first_fail}")
                rtl_cov_keys = [k for k in res.coverage if k.startswith("rtl_cover:")]
                self.assertEqual(len(rtl_cov_keys), 1, f"mode={mode} missing rtl_cover in {res.coverage}")
                self.assertGreater(res.coverage[rtl_cov_keys[0]]["hit"], 0, f"mode={mode} rtl_cover hit=0")

            # 2. Buggy design where $assert fails -> caught on all 3 backends, and .tape repro works on word!
            bug_sv = td_p / "formal_bug.sv"
            bug_sv.write_text(
                """module formal_bug(
  input  logic clk,
  input  logic rst_n,
  input  logic [3:0] a,
  output logic [3:0] q
);
  always_ff @(posedge clk) begin
    if (!rst_n) q <= 4'd0;
    else q <= a;
  end
  always @(posedge clk) begin
    if (rst_n) begin
      assert(q != 4'd15);
    end
  end
endmodule
""",
                encoding="utf-8",
            )
            for mode in ("word", "bitsliced", "warp-kway"):
                tb = Bench(sources=[bug_sv], top="formal_bug", mode=mode)
                res = tb.run(instances=64, cycles=60, seed=17, out_dir=td_p / f"bug_{mode}")
                self.assertFalse(res.passed, f"mode={mode} should catch RTL $assert failure")
                self.assertIsNotNone(res.first_fail)
                assert res.first_fail is not None
                self.assertIn("assert", res.first_fail.reason.lower())
                if mode == "word":
                    repro = res.repro(waveform_out=td_p / "rtl_assert_fail.vcd")
                    self.assertTrue(repro.parity_ok)
                    self.assertIsNotNone(repro.waveform_path)
                    assert repro.waveform_path is not None
                    self.assertTrue(repro.waveform_path.is_file())

    @unittest.skipIf(detect_gpu() is None, "No CUDA GPU detected")
    def test_r01_initstate_and_print_cells_all_backends(self) -> None:
        """Verify $initstate (cyc==0) and $print cells execute cleanly on word, bitsliced, and warp-kway."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Construct a clean Yosys JSON netlist with explicit $initstate and $print cells
            import json

            for mode in ("word", "bitsliced", "warp-kway"):
                is_bs = mode == "bitsliced"
                dff_cell = (
                    {
                        "type": "$_SDFF_PN0_",
                        "parameters": {},
                        "connections": {"C": [2], "R": [3], "D": [4], "Q": [5]},
                    }
                    if is_bs
                    else {
                        "type": "$sdff",
                        "parameters": {"CLK_POLARITY": 1, "SRST_POLARITY": 0, "SRST_VALUE": 0, "WIDTH": 1},
                        "connections": {"CLK": [2], "SRST": [3], "D": [4], "Q": [5]},
                    }
                )
                not_cell = (
                    {"type": "$_NOT_", "parameters": {}, "connections": {"A": [6], "Y": [7]}}
                    if is_bs
                    else {"type": "$not", "parameters": {"A_SIGNED": 0, "A_WIDTH": 1, "Y_WIDTH": 1}, "connections": {"A": [6], "Y": [7]}}
                )
                jdata = {
                    "modules": {
                        "init_print_mod": {
                            "attributes": {"top": 1},
                            "ports": {
                                "clk": {"direction": "input", "bits": [2]},
                                "rst_n": {"direction": "input", "bits": [3]},
                                "d": {"direction": "input", "bits": [4]},
                                "q": {"direction": "output", "bits": [5]},
                            },
                            "cells": {
                                "u_dff": dff_cell,
                                "u_init": {"type": "$initstate", "parameters": {}, "connections": {"Y": [6]}},
                                "u_not_init": not_cell,
                                # After reset_cycles (cyc >= 2), $initstate MUST be 0, so !initstate MUST be 1!
                                "u_assert_not_init": {
                                    "type": "$assert",
                                    "parameters": {},
                                    "connections": {"A": [7], "EN": ["1"]},
                                },
                                "u_print": {
                                    "type": "$print",
                                    "parameters": {"FORMAT": "tick"},
                                    "connections": {"EN": [5], "ARGS": []},
                                },
                            },
                            "netnames": {},
                        }
                    }
                }
                jp = td_p / f"init_print_{mode}.json"
                jp.write_text(json.dumps(jdata), encoding="utf-8")
                tb = Bench(sources=[jp], top="init_print_mod", mode=mode, reset_cycles=2)
                res = tb.run(instances=32, cycles=30, seed=5, out_dir=td_p / f"ip_{mode}")
                self.assertTrue(res.passed, f"mode={mode} $initstate/$print failed: {res.first_fail}")
                p_keys = [k for k in res.coverage if k.startswith("rtl_print:")]
                self.assertEqual(len(p_keys), 1)
                self.assertGreater(res.coverage[p_keys[0]]["hit"], 0)
                # M4: native RTL $assert should be tracked in R13 effectiveness.assertions
                self.assertIsNotNone(res.effectiveness)
                assert res.effectiveness is not None
                ra_keys = [k for k in res.effectiveness.assertions if k.startswith("rtl_assert:")]
                self.assertEqual(len(ra_keys), 1)
                self.assertGreater(res.effectiveness.assertions[ra_keys[0]]["enabled"], 0)

    def test_stage3_m5_negedge_check_trigger_rejected(self) -> None:
        from rtljet.verify.ir import VerificationIR

        nl = Netlist(
            module_name="neg_trg",
            ports={"clk": PortInfo("clk", "input", [2]), "a": PortInfo("a", "input", [3])},
            comb_cells=[],
            dff_cells=[],
            mem_cells=[],
            formal_cells=(
                CellInfo(
                    "chk_neg",
                    "$check",
                    {"FLAVOR": "assert", "TRG_ENABLE": 1, "TRG_POLARITY": 0, "TRG_WIDTH": 1},
                    {"A": [3], "EN": ["1"], "TRG": [2]},
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "negative-edge TRG_POLARITY=0"):
            emit_word_ir(nl, verification_ir=VerificationIR())

    @unittest.skipIf(detect_gpu() is None, "No CUDA GPU detected")
    def test_stage3_m3_assume_invalidates_compare_and_suppresses_subcode5(self) -> None:
        from rtljet import RefModel

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sv = td_p / "assume_all.sv"
            sv.write_text(
                """module assume_all(input logic clk, input logic rst_n, input logic [3:0] a, output logic [3:0] q);
  always_ff @(posedge clk) if (!rst_n) q <= 4'd0; else q <= a;
  always @(posedge clk) begin
    if (rst_n) begin
      assume(1'b0); // Always violated on first active cycle!
    end
  end
endmodule
""",
                encoding="utf-8",
            )
            c_ref = "unsigned int id4(unsigned int x) { return x & 0xFu; }"
            ref = RefModel.from_c(c_ref, entry="id4", inputs={"x": "a"}, outputs={"y": "q"})
            tb = Bench(sources=[sv], top="assume_all", mode="word")
            # Compare that would normally fire subcode=5 (vacuous) if not suppressed by $assume invalidation
            tb.compare(ref, name="cmp_id", emit_on="1", when="0", align="same_cycle")
            res = tb.run(instances=32, cycles=20, seed=1, out_dir=td_p / "out_assume")
            self.assertTrue(res.passed, f"$assume violation must never fail with subcode=5: {res.first_fail}")
            assert res.effectiveness is not None
            self.assertEqual(res.effectiveness.compares["cmp_id"]["generated"], 0)
            self.assertEqual(res.effectiveness.compares["cmp_id"]["compared"], 0)


if __name__ == "__main__":
    unittest.main()
