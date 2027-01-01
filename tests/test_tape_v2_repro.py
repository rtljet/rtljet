"""Wave 1b tests: .tape v2 / ReproCorpus + R22 full-backend failure capture (bitsliced & warp-kway)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.tape import (
    TAPE_MAGIC,
    TAPE_VERSION,
    TapeHeader,
    TapePortSchema,
    _generate_dumb_tape_verilator_cpp,
    export_gpu_tape,
    read_tape,
    replay_tape_verilator,
    write_tape,
)
from rtljet.verify import Bench, RandomWords, RefModel

_refmodel_spec = importlib.util.spec_from_file_location(
    "_rtljet_test_verify_ir_refmodel",
    Path(__file__).with_name("test_verify_ir_refmodel.py"),
)
assert _refmodel_spec is not None and _refmodel_spec.loader is not None
_refmodel_mod = importlib.util.module_from_spec(_refmodel_spec)
_refmodel_spec.loader.exec_module(_refmodel_mod)
BUGGY_CRC64_SV = _refmodel_mod.BUGGY_CRC64_SV
STATEFUL_CRC64_LL = _refmodel_mod.STATEFUL_CRC64_LL

HAS_FULL_STACK = bool(
    find_yosys()
    and shutil.which("verilator")
    and shutil.which("opt")
    and shutil.which("llc")
    and rtljet.detect_gpu()
)


BS_ASSERT_BUG_SV = """module bs_assert_bug(
  input  logic       clk,
  input  logic       rst_n,
  input  logic [7:0] a,
  input  logic [7:0] b,
  output logic [7:0] y
);
  logic [7:0] acc;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      acc <= 8'h00;
    end else begin
      acc <= acc + a ^ b;
    end
  end
  assign y = acc;
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert(acc != 8'h5a);
    end
  end
endmodule
"""

BS_RAND_INIT_ASSERT_SV = """module bs_rinit_bug(
  input  logic       clk,
  input  logic       rst_n,
  input  logic [3:0] d,
  output logic [3:0] q
);
  logic [3:0] unrst_reg;
  logic [3:0] rst_reg;
  always_ff @(posedge clk) begin
    unrst_reg <= unrst_reg + d;
    if (!rst_n) begin
      rst_reg <= 4'h0;
    end else begin
      rst_reg <= rst_reg ^ unrst_reg;
    end
  end
  assign q = rst_reg;
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert(rst_reg != 4'h9);
    end
  end
endmodule
"""

WARP_KWAY_ASSERT_SV = """module kw_assert_bug(
  input  logic       clk,
  input  logic       rst_n,
  input  logic [7:0] a,
  input  logic [7:0] b,
  output logic [7:0] y0,
  output logic [7:0] y1
);
  logic [7:0] r0, r1;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      r0 <= 8'h00;
      r1 <= 8'h00;
    end else begin
      r0 <= r0 + a;
      r1 <= r1 ^ r0 ^ b;
    end
  end
  assign y0 = r0;
  assign y1 = r1;
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert(r1 != 8'ha5);
    end
  end
endmodule
"""


def _write_raw_v1_tape(path: Path, header: TapeHeader, words: list[int]) -> Path:
    """Write a legacy v1 .tape binary file without v2 metadata keys."""
    hdr_dict = {
        "artifact_hash": header.artifact_hash,
        "module": header.module,
        "mode": header.mode,
        "seed": header.seed,
        "instance_id": header.instance_id,
        "cycles": header.cycles,
        "reset_cycles": header.reset_cycles,
        "total_cycles": header.total_cycles,
        "clock_port": header.clock_port,
        "words_per_cycle": header.words_per_cycle,
        "port_schema": [
            {"name": p.name, "width": p.width, "limbs": p.limbs} for p in header.port_schema
        ],
        "gpu_sig": header.gpu_sig,
    }
    hdr_bytes = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
    body = struct.pack(f"<{len(words)}I", *(int(w) & 0xFFFFFFFF for w in words))
    path.write_bytes(TAPE_MAGIC + struct.pack("<II", 1, len(hdr_bytes)) + hdr_bytes + body)
    return path


class TestWave1bR22TapeV2(unittest.TestCase):
    def test_tape_v1_v2_roundtrip_and_version_validation(self) -> None:
        self.assertEqual(TAPE_VERSION, 2)
        with tempfile.TemporaryDirectory() as td:
            schema = (TapePortSchema("in_data", 8, 1), TapePortSchema("rst_n", 1, 1))
            base = TapeHeader(
                artifact_hash="0123456789abcdef",
                module="demo",
                mode="bitsliced",
                seed=7,
                instance_id=45,
                cycles=3,
                reset_cycles=2,
                total_cycles=5,
                clock_port="clk",
                words_per_cycle=2,
                port_schema=schema,
                gpu_sig=0xCAFEBABE,
                init_policy="random_init",
            )
            words = [i + 1 for i in range(10)]
            t2 = write_tape(Path(td) / "v2.tape", base, words)
            hdr2, got2 = read_tape(t2)
            self.assertEqual(hdr2.version, 2)
            self.assertEqual(hdr2.init_policy, "random_init")
            self.assertEqual(got2, words)

            t1 = _write_raw_v1_tape(Path(td) / "v1.tape", base, words)
            hdr1, got1 = read_tape(t1)
            self.assertEqual(hdr1.version, 1)
            self.assertEqual(hdr1.init_policy, "zero")
            self.assertEqual(got1, words)

            # Unsupported version must fail closed
            bad_ver = Path(td) / "v99.tape"
            bad_ver.write_bytes(TAPE_MAGIC + struct.pack("<II", 99, 2) + b"{}")
            with self.assertRaisesRegex(ValueError, "Unsupported .tape version"):
                read_tape(bad_ver)

            # Invalid init_policy must fail closed
            with self.assertRaisesRegex(ValueError, "init_policy"):
                write_tape(
                    Path(td) / "bad_init.tape",
                    TapeHeader(**{**base.__dict__, "init_policy": "unknown"}),
                    words,
                )

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + verilator + LLVM + NVIDIA GPU")
    def test_bitsliced_rtl_assert_repro_v2_vcd_fst_and_nonzero_instance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "bs_assert_bug.sv"
            sv.write_text(BS_ASSERT_BUG_SV, encoding="utf-8")

            tb = Bench(sources=[sv], top="bs_assert_bug", mode="bitsliced", block_size=64)
            res = tb.run(instances=256, cycles=64, seed=2026, out_dir=Path(td) / "bs_out")
            self.assertEqual(res.mode, "bitsliced")
            self.assertFalse(res.passed)
            self.assertIsNotNone(res.first_fail)

            vcd_path = Path(td) / "bs_fail.vcd"
            repro = res.repro(waveform_out=vcd_path, extra_cycles=8)
            self.assertTrue(repro.parity_ok)
            self.assertEqual(repro.verilator_sig, repro.gpu_sig)
            self.assertTrue(vcd_path.is_file() and vcd_path.stat().st_size > 0)
            self.assertTrue(repro.tape_path.is_file())

            thdr, twords = read_tape(repro.tape_path)
            self.assertEqual(thdr.version, 2)
            self.assertEqual(thdr.mode, "bitsliced")
            self.assertEqual(thdr.init_policy, "zero")
            self.assertEqual(len(twords), thdr.total_cycles * thdr.words_per_cycle)
            self.assertEqual([p.name for p in thdr.port_schema], ["a", "b", "rst_n"])

            # Verify .fst C++ codegen for bitsliced tape replay emits VerilatedFstC cleanly
            bs_manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            fst_cpp = _generate_dumb_tape_verilator_cpp(bs_manifest, thdr, trace_fmt="fst")
            self.assertIn("VerilatedFstC", fst_cpp)
            self.assertIn("verilated_fst_c.h", fst_cpp)

            # Verify non-zero instance_id > 32 (second 32-lane thread, lane 13)
            nz_tape = Path(td) / "bs_inst45.tape"
            nz_hdr = export_gpu_tape(
                res.manifest_path,
                instance_id=45,
                seed=2026,
                cycles=24,
                tape_out=nz_tape,
            )
            self.assertEqual(nz_hdr.version, 2)
            self.assertEqual(nz_hdr.instance_id, 45)
            nz_vcd = Path(td) / "bs_inst45.vcd"
            nz_vsig, nz_wf = replay_tape_verilator(
                res.manifest_path, nz_tape, waveform_out=nz_vcd
            )
            self.assertEqual(nz_vsig, nz_hdr.gpu_sig)
            self.assertIsNotNone(nz_wf)
            self.assertTrue(nz_vcd.is_file() and nz_vcd.stat().st_size > 0)

            # Verify .tape v1 backward compatibility read + Verilator replay
            _, nz_words = read_tape(nz_tape)
            v1_tape = _write_raw_v1_tape(Path(td) / "bs_inst45_v1.tape", nz_hdr, nz_words)
            v1_hdr, _ = read_tape(v1_tape)
            self.assertEqual(v1_hdr.version, 1)
            v1_vsig, _ = replay_tape_verilator(res.manifest_path, v1_tape)
            self.assertEqual(v1_vsig, nz_hdr.gpu_sig)

            # Build a word manifest on the same RTL for cross_build=True replay tests
            tb_word = Bench(sources=[sv], top="bs_assert_bug", mode="word", block_size=64)
            res_word = tb_word.run(instances=64, cycles=16, seed=2026, out_dir=Path(td) / "word_out")
            self.assertEqual(res_word.mode, "word")

            # Strict replay (cross_build=False) must reject mode / artifact_hash mismatch
            with self.assertRaisesRegex(ValueError, "does not match manifest mode"):
                replay_tape_verilator(res_word.manifest_path, nz_tape)

            # Cross-build replay (bitsliced v2 tape -> word manifest) must succeed
            xb_vcd = Path(td) / "bs_on_word.vcd"
            xb_vsig, xb_wf = replay_tape_verilator(
                res_word.manifest_path,
                nz_tape,
                waveform_out=xb_vcd,
                cross_build=True,
            )
            self.assertIsNotNone(xb_wf)
            self.assertTrue(xb_vcd.is_file() and xb_vcd.stat().st_size > 0)
            self.assertIsInstance(xb_vsig, int)

            # Negative cross_build test: incompatible input pin schema must be rejected
            word_manifest = json.loads(res_word.manifest_path.read_text(encoding="utf-8"))
            bad_schema_manifest = dict(word_manifest)
            bad_schema_manifest["inputs"] = [
                {"name": "a", "width": 16, "signed": False},
                {"name": "b", "width": 8, "signed": False},
                {"name": "clk", "width": 1, "signed": False},
                {"name": "rst_n", "width": 1, "signed": False},
            ]
            bad_schema_path = Path(td) / "bad_schema.manifest.json"
            bad_schema_path.write_text(json.dumps(bad_schema_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema incompatible"):
                replay_tape_verilator(bad_schema_path, nz_tape, cross_build=True)

            # Negative cross_build test: clock_port mismatch must be rejected
            bad_clk_manifest = dict(word_manifest)
            bad_clk_manifest["clock_port"] = "clock"
            bad_clk_path = Path(td) / "bad_clk.manifest.json"
            bad_clk_path.write_text(json.dumps(bad_clk_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "clock_port"):
                replay_tape_verilator(bad_clk_path, nz_tape, cross_build=True)

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + verilator + LLVM + NVIDIA GPU")
    def test_bitsliced_random_init_tape_v2_and_cross_build_policy_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "bs_rinit_bug.sv"
            sv.write_text(BS_RAND_INIT_ASSERT_SV, encoding="utf-8")

            tb = Bench(
                sources=[sv],
                top="bs_rinit_bug",
                mode="bitsliced",
                block_size=64,
                random_init=True,
            )
            res = tb.run(instances=256, cycles=48, seed=99, out_dir=Path(td) / "rinit_out")
            self.assertEqual(res.mode, "bitsliced")
            self.assertFalse(res.passed)

            vcd_path = Path(td) / "rinit_fail.vcd"
            repro = res.repro(waveform_out=vcd_path, extra_cycles=4)
            self.assertTrue(repro.parity_ok)
            self.assertEqual(repro.verilator_sig, repro.gpu_sig)
            self.assertTrue(vcd_path.is_file() and vcd_path.stat().st_size > 0)

            thdr, _ = read_tape(repro.tape_path)
            self.assertEqual(thdr.version, 2)
            self.assertEqual(thdr.init_policy, "random_init")

            # Negative cross_build test: random_init tape rejected against zero-init manifest
            zero_manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            zero_manifest["random_init"] = False
            zero_manifest["unreset_dffs"] = []
            zero_path = Path(td) / "zero.manifest.json"
            zero_path.write_text(json.dumps(zero_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "random_init"):
                replay_tape_verilator(zero_path, repro.tape_path, cross_build=True)

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + verilator + LLVM + NVIDIA GPU")
    def test_warp_kway_assert_and_stateful_checker_repro_v2_and_nonzero_instance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. RTL $assert failure on warp-kway (K=2) + non-zero instance_id > 0
            sv = Path(td) / "kw_assert_bug.sv"
            sv.write_text(WARP_KWAY_ASSERT_SV, encoding="utf-8")
            tb = Bench(sources=[sv], top="kw_assert_bug", mode="warp-kway", block_size=128)
            res = tb.run(instances=256, cycles=64, seed=1337, kway=2, out_dir=Path(td) / "kw_out")
            self.assertEqual(res.mode, "warp-kway")
            self.assertFalse(res.passed)
            self.assertIsNotNone(res.first_fail)

            vcd_path = Path(td) / "kw_fail.vcd"
            repro = res.repro(waveform_out=vcd_path, extra_cycles=8)
            self.assertTrue(repro.parity_ok)
            self.assertEqual(repro.verilator_sig, repro.gpu_sig)
            self.assertTrue(vcd_path.is_file() and vcd_path.stat().st_size > 0)
            thdr, twords = read_tape(repro.tape_path)
            self.assertEqual(thdr.version, 2)
            self.assertEqual(thdr.mode, "warp-kway")
            self.assertEqual(thdr.init_policy, "zero")
            self.assertEqual(len(twords), thdr.total_cycles * thdr.words_per_cycle)

            # Non-zero instance_id > 0 (past first block of inst_per_blk=64)
            nz_tape = Path(td) / "kw_inst73.tape"
            nz_hdr = export_gpu_tape(
                res.manifest_path,
                instance_id=73,
                seed=1337,
                cycles=24,
                tape_out=nz_tape,
            )
            self.assertEqual(nz_hdr.instance_id, 73)
            nz_vsig, nz_wf = replay_tape_verilator(
                res.manifest_path, nz_tape, waveform_out=Path(td) / "kw_inst73.vcd"
            )
            self.assertEqual(nz_vsig, nz_hdr.gpu_sig)
            self.assertIsNotNone(nz_wf)

            # 2. Stateful RefModel checker failure on warp-kway (K=2)
            crc_sv = Path(td) / "crc64_buggy.sv"
            crc_sv.write_text(BUGGY_CRC64_SV, encoding="utf-8")
            tb_crc = Bench(sources=[crc_sv], top="crc64_stream", mode="warp-kway", block_size=128)
            words = tb_crc.seq("words", RandomWords(count=4, width=64, last_index=3))
            tb_crc.drive_stream(
                words,
                port="in_data",
                valid="in_valid",
                ready="in_ready",
                sideband={"in_last": "last"},
                bubble_prob=0.2,
            )
            tb_crc.drive_ready("out_ready", prob=0.7)
            tb_crc.compare(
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
            res_crc = tb_crc.run(instances=256, frames=8, seed=2026, kway=2, out_dir=Path(td) / "kw_crc_out")
            self.assertEqual(res_crc.mode, "warp-kway")
            self.assertFalse(res_crc.passed)
            crc_vcd = Path(td) / "kw_crc_fail.vcd"
            repro_crc = res_crc.repro(waveform_out=crc_vcd, extra_cycles=8)
            self.assertTrue(repro_crc.parity_ok)
            self.assertEqual(repro_crc.verilator_sig, repro_crc.gpu_sig)
            self.assertTrue(crc_vcd.is_file() and crc_vcd.stat().st_size > 0)

    def test_stage3_tape_v2_guards_and_stale_artifact_rejection(self) -> None:
        import struct

        from rtljet.repro.tape import TAPE_MAGIC

        with tempfile.TemporaryDirectory() as td:
            # 1. Stale pre-R22 bitsliced & warp-kway artifacts rejected (tape_capture_rev < 2)
            for stale_mode in ("bitsliced", "warp-kway"):
                stale_m = Path(td) / f"stale_{stale_mode}.manifest.json"
                stale_m.write_text(
                    json.dumps({"kernel_abi": "verify_v2", "mode": stale_mode}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "tape_capture_rev"):
                    export_gpu_tape(stale_m, instance_id=0, seed=1, cycles=4, tape_out=Path(td) / "x.tape")

            # 1b. export_gpu_tape host bounds checks: cycles < 0, total_cycles <= 0, instance_id < 0, 32-bit span overflow
            dummy_ptx = Path(td) / "dummy.ptx"
            dummy_ptx.write_text("// dummy", encoding="utf-8")
            import hashlib
            dhash = hashlib.sha256(dummy_ptx.read_bytes()).hexdigest()[:16]
            bounds_m = Path(td) / "bounds.manifest.json"
            bounds_m.write_text(
                json.dumps({
                    "kernel_abi": "verify_v2",
                    "tape_capture_rev": 2,
                    "mode": "bitsliced",
                    "module": "m",
                    "kernel_name": "k",
                    "block_size": 64,
                    "reset_cycles": 0,
                    "max_fail_limbs": 1,
                    "tape_schema": [{"name": "a", "width": 8, "limbs": 1}],
                    "artifact_hash": dhash,
                    "artifacts": {"ptx": str(dummy_ptx)},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "cycles >= 0"):
                export_gpu_tape(bounds_m, instance_id=0, seed=1, cycles=-1, tape_out=Path(td) / "b.tape")
            with self.assertRaisesRegex(ValueError, "total_cycles"):
                export_gpu_tape(bounds_m, instance_id=0, seed=1, cycles=0, tape_out=Path(td) / "b.tape")
            with self.assertRaisesRegex(ValueError, "instance_id >= 0"):
                export_gpu_tape(bounds_m, instance_id=-1, seed=1, cycles=4, tape_out=Path(td) / "b.tape")
            with self.assertRaisesRegex(ValueError, "overflows 32-bit"):
                export_gpu_tape(bounds_m, instance_id=0xFFFFFFFE, seed=1, cycles=4, tape_out=Path(td) / "b.tape")

            # 2. v1 tape rejects non-zero init_policy on write
            bad_v1 = TapeHeader(
                artifact_hash="abcd", module="m", mode="word", seed=1, instance_id=0,
                cycles=1, reset_cycles=0, total_cycles=1, clock_port="clk",
                words_per_cycle=1, port_schema=(TapePortSchema("a", 8, 1),),
                gpu_sig=0, version=1, init_policy="random_init",
            )
            with self.assertRaisesRegex(ValueError, "Tape v1 does not support"):
                write_tape(Path(td) / "bad_v1.tape", bad_v1, [0])

            # 3. v2 tape missing init_policy fails closed on read
            raw_hdr = json.dumps({
                "artifact_hash": "abcd", "module": "m", "mode": "word", "seed": 1, "instance_id": 0,
                "cycles": 1, "reset_cycles": 0, "total_cycles": 1, "clock_port": "clk",
                "words_per_cycle": 1, "port_schema": [{"name": "a", "width": 8, "limbs": 1}],
                "gpu_sig": 0,
            }).encode("utf-8")
            missing_pol = Path(td) / "missing_pol.tape"
            missing_pol.write_bytes(TAPE_MAGIC + struct.pack("<II", 2, len(raw_hdr)) + raw_hdr + struct.pack("<I", 0))
            with self.assertRaisesRegex(ValueError, "missing required 'init_policy'"):
                read_tape(missing_pol)

            # 4. v1 tape rejected under cross_build=True
            v1_hdr = TapeHeader(
                artifact_hash="abcd", module="m", mode="word", seed=1, instance_id=0,
                cycles=1, reset_cycles=0, total_cycles=1, clock_port="clk",
                words_per_cycle=1, port_schema=(TapePortSchema("a", 8, 1),),
                gpu_sig=0, version=1, init_policy="zero",
            )
            v1_path = Path(td) / "strict_v1.tape"
            write_tape(v1_path, v1_hdr, [0])
            m_path = Path(td) / "m.manifest.json"
            m_path.write_text(
                json.dumps({
                    "module": "m", "mode": "word", "clock_port": "clk",
                    "inputs": [{"name": "clk", "width": 1}, {"name": "a", "width": 8}],
                    "outputs": [], "sources": ["dummy.sv"],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "cross_build=True requires .tape v2"):
                replay_tape_verilator(m_path, v1_path, cross_build=True)

            # 5. random_init cross_build rejects mismatched unreset-DFF plan hash
            v2_rinit = TapeHeader(
                artifact_hash="abcd", module="m", mode="word", seed=1, instance_id=0,
                cycles=1, reset_cycles=0, total_cycles=1, clock_port="clk",
                words_per_cycle=1, port_schema=(TapePortSchema("a", 8, 1),),
                gpu_sig=0, version=2, init_policy="random_init", init_plan_hash="deadbeef00001111",
            )
            v2_rinit_path = Path(td) / "rinit_v2.tape"
            write_tape(v2_rinit_path, v2_rinit, [0])
            rinit_m = Path(td) / "rinit_m.manifest.json"
            rinit_m.write_text(
                json.dumps({
                    "module": "m", "mode": "word", "clock_port": "clk",
                    "random_init": True,
                    "unreset_dffs": [{"name": "r0", "width": 8, "u_sig_idx": 0, "public": True, "bit_mask": 255}],
                    "inputs": [{"name": "clk", "width": 1}, {"name": "a", "width": 8}],
                    "outputs": [], "sources": ["dummy.sv"],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unreset-DFF plan hash"):
                replay_tape_verilator(rinit_m, v2_rinit_path, cross_build=True)

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + verilator + LLVM + NVIDIA GPU")
    def test_stage3_bitsliced_wide_72bit_and_multilane_failure_target_isolation(self) -> None:
        # 72-bit (>64b, 3-limb) input port where ALL lanes fail on cycle 3:
        # exporting target lane instance_id=45 (lane 13 of chunk 32..63) must isolate lane 13
        # instead of being shadowed by lane 0 (instance_id=32) and must match Verilator 100%.
        wide_sv = """module bs_wide72_bug(
  input  logic        clk,
  input  logic        rst_n,
  input  logic [71:0] din,
  output logic [7:0]  dout
);
  logic [3:0] cnt;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      cnt  <= 4'd0;
      dout <= 8'd0;
    end else begin
      cnt  <= cnt + 4'd1;
      dout <= din[7:0] ^ din[39:32] ^ din[71:64];
      assert (cnt != 4'd3);
    end
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "bs_wide72_bug.sv"
            sv.write_text(wide_sv, encoding="utf-8")
            tb = Bench(sources=[sv], top="bs_wide72_bug", mode="bitsliced", block_size=64)
            res = tb.run(instances=64, cycles=16, seed=77, out_dir=Path(td) / "w72_out")
            self.assertFalse(res.passed)
            assert res.first_fail is not None

            # Export lane 45 (lane_off=13) with explicit expected_fail for instance 45
            # even though lane 32 (lane_off=0) ALSO fails on the exact same cycle!
            t45 = Path(td) / "w72_i45.tape"
            hdr = export_gpu_tape(
                res.manifest_path,
                instance_id=45,
                seed=77,
                cycles=10,
                tape_out=t45,
                expected_fail={
                    "artifact_hash": res.artifact_hash,
                    "instance_id": 45,
                    "fail_cycle": res.first_fail.fail_cycle,
                    "checker_id": res.first_fail.checker_id,
                    "subcode": res.first_fail.subcode,
                    "actual": res.first_fail.actual,
                    "expected": res.first_fail.expected,
                },
            )
            self.assertEqual(hdr.instance_id, 45)
            vsig, wf = replay_tape_verilator(res.manifest_path, t45, waveform_out=Path(td) / "w72_i45.vcd")
            self.assertEqual(vsig, hdr.gpu_sig)
            self.assertIsNotNone(wf)
            self.assertTrue(wf.is_file() and wf.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
