"""Wave 2b tests: R19 Coverage Rare-Event ReproKey Witness Seed Retention."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.repro import export_gpu_tape, read_tape
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import Bench, CoverageWitness

HAS_FULL_STACK = bool(
    find_yosys()
    and find_verilator()
    and find_tool("opt")
    and find_tool("llc")
    and rtljet.detect_gpu()
)

WORD_RARE_SV = """module word_rare(
  input  logic       clk,
  input  logic       rst_n,
  input  logic [7:0] a,
  input  logic [7:0] b,
  output logic [7:0] ra,
  output logic [7:0] rb,
  output logic       rare_out
);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      ra <= 8'd0;
      rb <= 8'd0;
      rare_out <= 1'b0;
    end else begin
      ra <= a;
      rb <= b;
      rare_out <= (a == 8'hA5) && (b[3:0] == 4'h9);
    end
  end
endmodule
"""

BS_RARE_SV = """module bs_rare(
  input  logic       clk,
  input  logic       rst_n,
  input  logic [7:0] a,
  input  logic [1:0] b,
  output logic       rare_q,
  output logic       out_xor
);
  logic hit_d;
  assign hit_d = (a == 8'hA5) && (b == 2'b11);
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rare_q <= 1'b0;
      out_xor <= 1'b0;
    end else begin
      rare_q <= hit_d;
      out_xor <= (^a) ^ (^b) ^ rare_q;
    end
  end
  always_ff @(posedge clk) begin
    if (rst_n) begin
      c_rare: cover (rare_q);
    end
  end
endmodule
"""

KWAY_RARE_SV = """module kway_rare(
  input  logic       clk,
  input  logic       rst_n,
  input  logic [7:0] a,
  input  logic [7:0] b,
  output logic [7:0] ya,
  output logic [7:0] yb,
  output logic       rare_flag
);
  logic [7:0] pa, pb;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      pa <= 8'd0;
      pb <= 8'd0;
      ya <= 8'd0;
      yb <= 8'd0;
      rare_flag <= 1'b0;
    end else begin
      pa <= a ^ {pb[6:0], pb[7]};
      pb <= b + 8'd3;
      ya <= pa;
      yb <= pb;
      rare_flag <= (pa[5:0] == 6'h2B) && (pb[4:0] == 5'h13);
    end
  end
  always_ff @(posedge clk) begin
    if (rst_n) begin
      c_kw_rare: cover (rare_flag);
    end
  end
endmodule
"""


class TestWave2bR19Exports(unittest.TestCase):
    def test_coverage_witness_exported(self) -> None:
        self.assertIs(rtljet.verify.CoverageWitness, CoverageWitness)
        w = CoverageWitness(
            cover_name="cp_a",
            bin_name="rare",
            bin_index=2,
            cycle=17,
            instance_id=42,
            seed=7,
            artifact_hash="0123456789abcdef",
            mode="word",
        )
        key = w.to_repro_key()
        roundtrip = json.loads(json.dumps(key))
        self.assertEqual(roundtrip, key)
        self.assertEqual(roundtrip["artifact_hash"], "0123456789abcdef")
        self.assertEqual(roundtrip["mode"], "word")
        self.assertEqual(roundtrip["seed"], 7)
        self.assertEqual(roundtrip["instance_id"], 42)
        self.assertEqual(roundtrip["cycle"], 17)
        self.assertEqual(roundtrip["cover_name"], "cp_a")
        self.assertEqual(roundtrip["bin_name"], "rare")
        self.assertEqual(roundtrip["bin_index"], 2)


@unittest.skipUnless(HAS_FULL_STACK, "Requires yosys, verilator, opt, llc, and NVIDIA GPU")
class TestWave2bR19WitnessGPU(unittest.TestCase):
    def test_word_mode_coverpoint_and_cross_witness_and_negative_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rtljet_r19_word_") as td:
            root = Path(td)
            src = root / "word_rare.sv"
            src.write_text(WORD_RARE_SV, encoding="utf-8")

            tb = Bench(
                sources=[src],
                top="word_rare",
                mode="word",
                clock_port="clk",
                reset_port="rst_n",
                reset_active_low=True,
                reset_cycles=2,
            )
            # Odd total_cov_bins = 3 + 3 + 9 = 15 -> wit_base_u32 = 16 (8-byte aligned), cov_u32_count = 46
            cp_a = tb.cover("cp_a", "ra", bins={"low": (0, 63), "mid": (64, 127), "rare": 0xA5})
            cp_b = tb.cover("cp_b", "rb", bins={"lo": (0, 127), "hi": (128, 255), "never": 256})
            tb.cross("cx_ab", cp_a, cp_b)

            res1 = tb.run(instances=512, cycles=64, seed=2026, out_dir=root / "build1")
            res2 = tb.run(instances=512, cycles=64, seed=2026, out_dir=root / "build2")
            self.assertTrue(res1.passed)
            self.assertTrue(res2.passed)

            manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_cov_bins"], 15)
            self.assertEqual(manifest["witness_u32_offset"], 16)
            self.assertEqual(manifest["cov_u32_count"], 46)

            # Verify rare coverpoint + rare cross bin hit and deterministic min (cycle, instance_id)
            self.assertGreater(res1.coverage["cp_a"]["rare"], 0)
            self.assertGreater(res1.coverage["cx_ab"]["rarexhi"], 0)
            self.assertEqual(res1.coverage["cp_b"]["never"], 0)
            self.assertEqual(res1.coverage["cx_ab"]["rarexnever"], 0)

            w_cp1 = res1.witnesses["cp_a"]["rare"]
            w_cp2 = res2.witnesses["cp_a"]["rare"]
            self.assertEqual(w_cp1.to_repro_key(), w_cp2.to_repro_key())
            self.assertEqual(w_cp1.cycle, w_cp2.cycle)
            self.assertEqual(w_cp1.instance_id, w_cp2.instance_id)

            w_cr1 = res1.witnesses["cx_ab"]["rarexhi"]
            w_cr2 = res2.witnesses["cx_ab"]["rarexhi"]
            self.assertEqual(w_cr1.to_repro_key(), w_cr2.to_repro_key())

            # Unhit bins must NOT appear in witnesses
            self.assertNotIn("never", res1.witnesses.get("cp_b", {}))
            self.assertNotIn("rarexnever", res1.witnesses.get("cx_ab", {}))

            # Verify JSON roundtrip of ReproKey
            rkey = w_cr1.to_repro_key()
            self.assertEqual(json.loads(json.dumps(rkey)), rkey)
            self.assertEqual(rkey["mode"], "word")
            self.assertEqual(rkey["cover_name"], "cx_ab")
            self.assertEqual(rkey["bin_name"], "rarexhi")

            # Verify exact first-hit cycle: cycles == w.cycle must fail expected_cov_bin gate
            if w_cr1.cycle > 0:
                with self.assertRaises(RuntimeError):
                    export_gpu_tape(
                        res1.manifest_path,
                        instance_id=w_cr1.instance_id,
                        seed=w_cr1.seed,
                        cycles=w_cr1.cycle,
                        tape_out=root / "too_short.tape",
                        expected_cov_bin=w_cr1.bin_index,
                    )

            # Full witness replay: .tape v2 + .vcd + Verilator parity
            wf_path = root / "word_cross_witness.vcd"
            rep = w_cr1.repro(waveform_out=wf_path, extra_cycles=4)
            self.assertTrue(rep.parity_ok)
            self.assertEqual(rep.gpu_sig, rep.verilator_sig)
            self.assertTrue(rep.tape_path.is_file())
            self.assertTrue(wf_path.is_file())
            self.assertGreater(wf_path.stat().st_size, 0)
            hdr, _ = read_tape(rep.tape_path)
            self.assertEqual(hdr.version, 2)
            self.assertEqual(hdr.instance_id, w_cr1.instance_id)
            self.assertEqual(hdr.seed, w_cr1.seed)

            # Negative test: unhit bin ("never" -> index 5) must raise RuntimeError
            with self.assertRaises(RuntimeError):
                export_gpu_tape(
                    res1.manifest_path,
                    instance_id=w_cp1.instance_id,
                    seed=w_cp1.seed,
                    cycles=64,
                    tape_out=root / "unhit.tape",
                    expected_cov_bin=5,
                )

            # Negative test: out-of-range bin index raises ValueError
            with self.assertRaises(ValueError):
                export_gpu_tape(
                    res1.manifest_path,
                    instance_id=0,
                    seed=w_cp1.seed,
                    cycles=8,
                    tape_out=root / "oob.tape",
                    expected_cov_bin=15,
                )

    def test_bitsliced_mode_rtl_cover_and_coverpoint_witness(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rtljet_r19_bs_") as td:
            root = Path(td)
            src = root / "bs_rare.sv"
            src.write_text(BS_RARE_SV, encoding="utf-8")

            # No assertions -> also validates tape-mode lane masking applies to coverpoints/$cover
            tb = Bench(
                sources=[src],
                top="bs_rare",
                mode="bitsliced",
                clock_port="clk",
                reset_port="rst_n",
                reset_active_low=True,
                reset_cycles=2,
            )
            tb.cover("cp_rare", "rare_q", bins={"hit": 1})

            res1 = tb.run(instances=512, cycles=64, seed=77, out_dir=root / "bs1")
            res2 = tb.run(instances=512, cycles=64, seed=77, out_dir=root / "bs2")
            self.assertTrue(res1.passed)
            self.assertEqual(res1.mode, "bitsliced")

            manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_cov_bins"], 2)
            self.assertEqual(manifest["witness_u32_offset"], 2)
            self.assertEqual(manifest["cov_u32_count"], 6)

            rtl_cov_keys = [k for k in res1.coverage if k.startswith("rtl_cover:")]
            self.assertTrue(rtl_cov_keys, f"Expected rtl_cover bin, got {list(res1.coverage)}")
            rcov_key = rtl_cov_keys[0]
            self.assertGreater(res1.coverage["cp_rare"]["hit"], 0)
            self.assertGreater(res1.coverage[rcov_key]["hit"], 0)

            w_cp1 = res1.witnesses["cp_rare"]["hit"]
            w_cp2 = res2.witnesses["cp_rare"]["hit"]
            self.assertEqual(w_cp1.to_repro_key(), w_cp2.to_repro_key())

            w_rc1 = res1.witnesses[rcov_key]["hit"]
            w_rc2 = res2.witnesses[rcov_key]["hit"]
            self.assertEqual(w_rc1.to_repro_key(), w_rc2.to_repro_key())

            # Exact first-hit cycle check (one cycle earlier must fail expected_cov_bin gate)
            if w_rc1.cycle > 0:
                with self.assertRaises(RuntimeError):
                    export_gpu_tape(
                        res1.manifest_path,
                        instance_id=w_rc1.instance_id,
                        seed=w_rc1.seed,
                        cycles=w_rc1.cycle,
                        tape_out=root / "bs_short.tape",
                        expected_cov_bin=w_rc1.bin_index,
                    )

            # Lane-isolation check: an earlier lane in the same 32-lane group did NOT hit at w_rc1.cycle
            lane = w_rc1.instance_id & 31
            if lane > 0:
                earlier_inst = w_rc1.instance_id - 1
                with self.assertRaises(RuntimeError):
                    export_gpu_tape(
                        res1.manifest_path,
                        instance_id=earlier_inst,
                        seed=w_rc1.seed,
                        cycles=w_rc1.cycle + 1,
                        tape_out=root / "bs_wrong_lane.tape",
                        expected_cov_bin=w_rc1.bin_index,
                    )

            wf_path = root / "bs_witness.vcd"
            rep = w_rc1.repro(waveform_out=wf_path, extra_cycles=4)
            self.assertTrue(rep.parity_ok)
            self.assertEqual(rep.gpu_sig, rep.verilator_sig)
            self.assertTrue(rep.tape_path.is_file())
            self.assertTrue(wf_path.is_file())
            self.assertGreater(wf_path.stat().st_size, 0)
            hdr, _ = read_tape(rep.tape_path)
            self.assertEqual(hdr.version, 2)
            self.assertEqual(hdr.mode, "bitsliced")

    def test_warp_kway_mode_witness_and_repro(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rtljet_r19_kway_") as td:
            root = Path(td)
            src = root / "kway_rare.sv"
            src.write_text(KWAY_RARE_SV, encoding="utf-8")

            tb = Bench(
                sources=[src],
                top="kway_rare",
                mode="warp-kway",
                clock_port="clk",
                reset_port="rst_n",
                reset_active_low=True,
                reset_cycles=2,
            )
            tb.cover("cp_kw_rare", "rare_flag", bins={"hit": 1})

            res1 = tb.run(instances=256, cycles=64, seed=1337, kway=2, out_dir=root / "kw1")
            res2 = tb.run(instances=256, cycles=64, seed=1337, kway=2, out_dir=root / "kw2")
            self.assertTrue(res1.passed)
            self.assertEqual(res1.mode, "warp-kway")

            manifest = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_cov_bins"], 2)
            self.assertEqual(manifest["witness_u32_offset"], 2)
            self.assertEqual(manifest["cov_u32_count"], 6)

            self.assertGreater(res1.coverage["cp_kw_rare"]["hit"], 0)
            rtl_cov_keys = [k for k in res1.coverage if k.startswith("rtl_cover:")]
            self.assertTrue(rtl_cov_keys, f"Expected rtl_cover bin, got {list(res1.coverage)}")
            rcov_key = rtl_cov_keys[0]
            self.assertGreater(res1.coverage[rcov_key]["hit"], 0)

            w_cp1 = res1.witnesses["cp_kw_rare"]["hit"]
            w_cp2 = res2.witnesses["cp_kw_rare"]["hit"]
            self.assertEqual(w_cp1.to_repro_key(), w_cp2.to_repro_key())

            # Exact first-hit cycle gate check
            if w_cp1.cycle > 0:
                with self.assertRaises(RuntimeError):
                    export_gpu_tape(
                        res1.manifest_path,
                        instance_id=w_cp1.instance_id,
                        seed=w_cp1.seed,
                        cycles=w_cp1.cycle,
                        tape_out=root / "kw_short.tape",
                        expected_cov_bin=w_cp1.bin_index,
                    )

            wf_path = root / "kway_witness.vcd"
            rep = w_cp1.repro(waveform_out=wf_path, extra_cycles=4)
            self.assertTrue(rep.parity_ok)
            self.assertEqual(rep.gpu_sig, rep.verilator_sig)
            self.assertTrue(rep.tape_path.is_file())
            self.assertTrue(wf_path.is_file())
            self.assertGreater(wf_path.stat().st_size, 0)
            hdr, _ = read_tape(rep.tape_path)
            self.assertEqual(hdr.version, 2)
            self.assertEqual(hdr.mode, "warp-kway")

    def test_stage3_exact_cycle_artifact_hash_assume_and_partial_group_guards(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory(prefix="rtljet_r19_s3_") as td:
            root = Path(td)
            # 1. Word mode: hit on cycle 2, then violate $assume on cycle 4 -> NO witness published!
            assume_sv = """module assume_after_hit(
  input  logic clk,
  input  logic rst_n,
  input  logic din,
  output logic hit_sig
);
  logic [3:0] cnt;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cnt <= 4'd0;
    end else begin
      cnt <= cnt + 4'd1;
      assume (cnt != 4'd4);
    end
  end
  assign hit_sig = (cnt == 4'd2);
endmodule
"""
            a_src = root / "assume_after_hit.sv"
            a_src.write_text(assume_sv, encoding="utf-8")
            tb_a = Bench(sources=[a_src], top="assume_after_hit", mode="word", reset_cycles=2)
            tb_a.cover("cp_hit", "hit_sig", bins={"hit": 1})
            res_a = tb_a.run(instances=32, cycles=10, seed=5, out_dir=root / "assume_out")
            self.assertTrue(res_a.passed)
            self.assertNotIn("hit", res_a.witnesses.get("cp_hit", {}))

            # 2. Bitsliced partial final 32-lane group (instances=37) + exact-cycle & artifact-hash gates
            bs_src = root / "bs_rare.sv"
            bs_src.write_text(BS_RARE_SV, encoding="utf-8")
            tb_b = Bench(sources=[bs_src], top="bs_rare", mode="bitsliced", reset_cycles=2)
            tb_b.cover("cp_hit", "rare_q", bins={"hit": 1})
            res_b = tb_b.run(instances=37, cycles=128, seed=42, out_dir=root / "bs37_out")
            self.assertTrue(res_b.passed)
            w = res_b.witnesses["cp_hit"]["hit"]
            self.assertLess(w.instance_id, 37)

            # Wrong expected_cov_cycle must fail even though the real hit is inside the replay window!
            with self.assertRaisesRegex(RuntimeError, "first hit at cycle="):
                export_gpu_tape(
                    res_b.manifest_path,
                    instance_id=w.instance_id,
                    seed=w.seed,
                    cycles=w.cycle + 8,
                    tape_out=root / "wrong_cyc.tape",
                    expected_cov_bin=w.bin_index,
                    expected_cov_cycle=w.cycle + 1,
                )

            # Stale / mismatched artifact_hash must be rejected by CoverageWitness.repro()
            stale_w = replace(w, artifact_hash="deadbeef00001111")
            with self.assertRaisesRegex(RuntimeError, "artifact hash mismatch"):
                stale_w.repro(waveform_out=root / "stale.vcd")

            # Pre-R19 manifest missing witness_u32_offset / cov_u32_count must be rejected for expected_cov_bin
            legacy_m = json.loads(res_b.manifest_path.read_text(encoding="utf-8"))
            legacy_m.pop("witness_u32_offset", None)
            legacy_m.pop("cov_u32_count", None)
            legacy_path = root / "legacy.manifest.json"
            legacy_path.write_text(json.dumps(legacy_m), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "witness layout"):
                export_gpu_tape(
                    legacy_path,
                    instance_id=w.instance_id,
                    seed=w.seed,
                    cycles=w.cycle + 2,
                    tape_out=root / "legacy.tape",
                    expected_cov_bin=w.bin_index,
                )


if __name__ == "__main__":
    unittest.main()
