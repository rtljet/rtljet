"""Pre-Wave tests: R06 Verilator parity soundness, R20a shared lowering, and unified capability matrix."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from rtljet import Bench, InputConstraint, detect_gpu, inspect_design
from rtljet.compiler.capabilities import (
    BACKEND_CAPABILITIES,
    CAPABILITY_FEATURES,
    capability_matrix_dict,
    get_backend_capabilities,
    requested_features,
    supports_features,
    validate_backend_features,
)
from rtljet.compiler.lowering import SUPPORTED_WORD_COMB_TYPES, dff_ctrl_key
from rtljet.frontend.netlist import CellInfo
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.tape import (
    TapeHeader,
    _generate_dumb_tape_verilator_cpp,
    export_gpu_tape,
    replay_tape_verilator,
)
from rtljet.repro.verilator import (
    _generate_verilator_cpp,
    reproduce_seed,
    resolve_injectable_unreset_dffs,
    verify_parity,
)
from rtljet.verify.ir import VerificationIR

HAS_FULL_STACK = bool(
    find_yosys()
    and shutil.which("verilator")
    and shutil.which("opt")
    and shutil.which("llc")
    and detect_gpu()
)


class TestPreWaveR20aAndR06(unittest.TestCase):
    def test_r06_rejects_non_public_unreset_dff_in_direct_and_tape_repro(self) -> None:
        manifest = {
            "module": "anon_dut",
            "mode": "word",
            "clock_port": "clk",
            "reset_port": "rst_n",
            "reset_active_low": True,
            "reset_cycles": 2,
            "random_init": True,
            "inputs": [
                {"name": "clk", "width": 1},
                {"name": "rst_n", "width": 1},
                {"name": "d", "width": 8},
            ],
            "outputs": [{"name": "q", "width": 8}],
            "unreset_dffs": [
                {"name": "visible_q", "width": 8, "u_sig_idx": 0, "public": True},
                {"name": "__dff_3", "width": 4, "u_sig_idx": 1, "public": False},
            ],
        }
        with self.assertRaisesRegex(ValueError, "__dff_3"):
            resolve_injectable_unreset_dffs(manifest)

        with self.assertRaisesRegex(ValueError, "__dff_3"):
            _generate_verilator_cpp(manifest, trace_fmt=None)

        hdr = TapeHeader(
            artifact_hash="0123456789abcdef",
            module="anon_dut",
            mode="word",
            seed=7,
            instance_id=0,
            cycles=4,
            reset_cycles=2,
            total_cycles=6,
            clock_port="clk",
            words_per_cycle=0,
            port_schema=(),
            gpu_sig=0,
        )
        with self.assertRaisesRegex(ValueError, "__dff_3"):
            _generate_dumb_tape_verilator_cpp(manifest, hdr, trace_fmt=None)

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "anon.manifest.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "__dff_3"):
                reproduce_seed(mpath, instance_id=0, cycles=4, seed=7, check_gpu=False)
            with self.assertRaisesRegex(ValueError, "__dff_3"):
                verify_parity(mpath, instances=1, cycles=4, seed=7)
            with self.assertRaisesRegex(ValueError, "__dff_3"):
                replay_tape_verilator(mpath, Path(td) / "missing.tape")

        # random_init=False does not require public unreset DFFs
        manifest_off = dict(manifest, random_init=False)
        self.assertEqual(resolve_injectable_unreset_dffs(manifest_off), [])

    @unittest.skipUnless(HAS_FULL_STACK, "Requires yosys + verilator + LLVM + NVIDIA GPU")
    def test_r06_word_bench_repro_with_random_init_and_input_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sv = td_p / "missing_rst_constrained.sv"
            sv.write_text(
                """module missing_rst_constrained(
  input  logic       clk,
  input  logic       rst_n,
  input  logic       en,
  input  logic [7:0] d,
  output logic [7:0] q_rst,
  output logic [7:0] q_unrst
);
  always_ff @(posedge clk) begin
    if (!rst_n) q_rst <= 8'd0;
    else if (en) q_rst <= q_rst ^ d;
  end
  // Missing reset on q_unrst exposed only when random_init=True
  always_ff @(posedge clk) begin
    if (rst_n && en) q_unrst <= q_unrst ^ d;
  end
endmodule
""",
                encoding="utf-8",
            )
            tb = Bench(sources=[sv], top="missing_rst_constrained", mode="word", random_init=True)
            tb.constrain_input("en", InputConstraint.bias(0.5))
            tb.constrain_input("d", InputConstraint.enum([0x1, 0x3, 0x5, 0x7]))
            tb.assert_always("eq_after_rst", "q_rst == q_unrst")

            res = tb.run(instances=64, cycles=24, seed=42, out_dir=td_p / "out")
            self.assertFalse(res.passed, "Expected random_init=True to catch missing-reset bug")
            self.assertIsNotNone(res.first_fail)

            vcd_path = td_p / "r06_r07_fail.vcd"
            repro = res.repro(vcd_path, extra_cycles=8)
            self.assertTrue(repro.parity_ok)
            self.assertEqual(repro.verilator_sig, repro.gpu_sig)
            self.assertTrue(vcd_path.is_file())
            self.assertGreater(vcd_path.stat().st_size, 0)

            mf = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(mf["random_init"])
            self.assertIn("en", mf["input_constraints"])
            self.assertIn("d", mf["input_constraints"])
            self.assertTrue(all(u["public"] for u in mf["unreset_dffs"]))

    def test_capability_matrix_and_guard_alignment(self) -> None:
        mat = capability_matrix_dict()
        self.assertEqual(set(mat.keys()), {"word", "bitsliced", "warp-kway"})
        for mode in mat:
            self.assertEqual(tuple(mat[mode].keys()), CAPABILITY_FEATURES)

        self.assertTrue(all(get_backend_capabilities("word").to_dict().values()))
        self.assertTrue(supports_features("bitsliced", ("random_init", "rtl_formal_cells", "tape_repro")))
        self.assertFalse(supports_features("bitsliced", ("input_constraints",)))
        self.assertFalse(supports_features("bitsliced", ("mid_reset_prob",)))
        self.assertTrue(supports_features("warp-kway", ("rtl_formal_cells", "tape_repro")))
        self.assertFalse(supports_features("warp-kway", ("random_init",)))
        self.assertFalse(supports_features("warp-kway", ("input_constraints",)))
        self.assertFalse(supports_features("warp-kway", ("mid_reset_prob",)))

        with self.assertRaisesRegex(ValueError, "Unsupported backend mode"):
            get_backend_capabilities("unknown")
        with self.assertRaisesRegex(ValueError, "Unknown backend capability"):
            BACKEND_CAPABILITIES["word"].supports("nonexistent")

        reqs = requested_features(random_init=True, input_constraints=True, mid_reset_prob=0.1)
        self.assertEqual(reqs, ("random_init", "input_constraints", "mid_reset_prob"))
        with self.assertRaisesRegex(ValueError, "bitsliced"):
            validate_backend_features("bitsliced", reqs)
        with self.assertRaisesRegex(ValueError, "warp-kway"):
            validate_backend_features("warp-kway", ("random_init",))

        # VerificationIR & Bench._resolve_backend follow the same single source of truth
        vir_rinit = VerificationIR(random_init=True)
        self.assertTrue(vir_rinit.is_bitsliced_compatible())
        vir_ic = VerificationIR(input_constraints=(("a", InputConstraint.const(1)),))
        self.assertFalse(vir_ic.is_bitsliced_compatible())
        vir_mr = VerificationIR(mid_reset_prob=0.05)
        self.assertFalse(vir_mr.is_bitsliced_compatible())

        dummy_src = [Path("dummy.sv")]
        tb_auto_ic = Bench(sources=dummy_src, top="t", mode="auto")
        tb_auto_ic.constrain_input("a", InputConstraint.const(1))
        self.assertEqual(tb_auto_ic._resolve_backend(tb_auto_ic.lower(), recommended_mode="bitsliced"), "word")

        tb_auto_rinit = Bench(sources=dummy_src, top="t", mode="auto", random_init=True)
        self.assertEqual(tb_auto_rinit._resolve_backend(tb_auto_rinit.lower(), recommended_mode="bitsliced"), "bitsliced")

        tb_bs_mr = Bench(sources=dummy_src, top="t", mode="bitsliced", mid_reset_prob=0.05)
        with self.assertRaisesRegex(ValueError, "mid_reset_prob"):
            tb_bs_mr._resolve_backend(tb_bs_mr.lower(), recommended_mode="bitsliced")

        tb_kw_ic = Bench(sources=dummy_src, top="t", mode="warp-kway")
        tb_kw_ic.constrain_input("a", InputConstraint.const(1))
        with self.assertRaisesRegex(ValueError, "input_constraints"):
            tb_kw_ic._resolve_backend(tb_kw_ic.lower(), recommended_mode="warp-kway")

        # export_gpu_tape uses capability matrix for tape_repro (rejects unknown backend mode)
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "bad.manifest.json"
            mpath.write_text(
                json.dumps({"kernel_abi": "verify_v2", "mode": "unknown_backend"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unsupported backend mode"):
                export_gpu_tape(mpath, instance_id=0, seed=1, cycles=1, tape_out=Path(td) / "x.tape")

    def test_inspect_reports_capability_matrix_and_shared_lowering_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sv = Path(td) / "simple_cap.sv"
            sv.write_text(
                """module simple_cap(
  input  logic clk,
  input  logic rst_n,
  input  logic d,
  output logic q
);
  always_ff @(posedge clk) if (!rst_n) q <= 1'b0; else q <= d;
endmodule
""",
                encoding="utf-8",
            )
            rep = inspect_design([sv], top="simple_cap")
            self.assertEqual(rep.capabilities, capability_matrix_dict())
            self.assertEqual(rep.to_dict()["capabilities"], capability_matrix_dict())
            txt = rep.format_text()
            self.assertIn(f"caps({rep.recommended_mode}):", txt)
            self.assertIn("random_init=yes", txt)
            self.assertIn("tape_repro=yes", txt)

        # Verify shared lowering helpers are accessible and consistent
        self.assertIn("$add", SUPPORTED_WORD_COMB_TYPES)
        self.assertIn("$mux", SUPPORTED_WORD_COMB_TYPES)
        cell = CellInfo(
            name="ff0",
            cell_type="$sdffe",
            parameters={"EN_POLARITY": "1", "SRST_POLARITY": "0"},
            connections={"EN": [2], "SRST": [3], "D": [4], "Q": [5]},
        )
        self.assertEqual(dff_ctrl_key(cell), "$sdffe|2:1|S:3:0")

    def test_stage3_r06_explicit_zero_init_and_masked_partial_injection(self) -> None:
        from rtljet.frontend.netlist import load_yosys_json
        from rtljet.repro.tape import reproduce_from_tape
        from rtljet.repro.verilator import emit_random_init_verilator_lines, verify_parity

        # 1. Explicit init="0000" must NOT be randomized; mixed "x1x0" randomizes only the 'x' bits
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "mixed_init.json"
            jpath.write_text(
                json.dumps({
                    "modules": {
                        "mixed_init": {
                            "ports": {
                                "clk": {"direction": "input", "bits": [2]},
                                "q_zero": {"direction": "output", "bits": [3, 4, 5, 6]},
                                "q_mix": {"direction": "output", "bits": [7, 8, 9, 10]},
                            },
                            "netnames": {
                                "clk": {"hide_name": 0, "bits": [2]},
                                "q_zero": {"hide_name": 0, "bits": [3, 4, 5, 6], "attributes": {"init": "0000"}},
                                "q_mix": {"hide_name": 0, "bits": [7, 8, 9, 10], "attributes": {"init": "x1x0"}},
                            },
                            "cells": {
                                "ff_zero": {
                                    "type": "$dff",
                                    "parameters": {"CLK_POLARITY": "1", "WIDTH": "4"},
                                    "connections": {"CLK": [2], "D": [3, 4, 5, 6], "Q": [3, 4, 5, 6]},
                                },
                                "ff_mix": {
                                    "type": "$dff",
                                    "parameters": {"CLK_POLARITY": "1", "WIDTH": "4"},
                                    "connections": {"CLK": [2], "D": [7, 8, 9, 10], "Q": [7, 8, 9, 10]},
                                },
                            },
                        }
                    }
                }),
                encoding="utf-8",
            )
            nl = load_yosys_json(jpath, top="mixed_init")
            plan, bit_map = nl.unreset_dff_plan()
            self.assertEqual(len(plan), 1)
            self.assertEqual(plan[0]["name"], "q_mix")
            self.assertEqual(plan[0]["bit_mask"], 0b1010)
            self.assertEqual(sorted(bit_map.keys()), [8, 10])

            # Masked injection must emit read-modify-write preserving defined bits
            lines = emit_random_init_verilator_lines(plan, top="mixed_init", seed_expr="s", inst_expr="i")
            self.assertEqual(len(lines), 1)
            self.assertIn("& ~0xau", lines[0])
            self.assertIn("& 0xau", lines[0])

            # 2. Fail-closed resolve_injectable_unreset_dffs checks
            with self.assertRaisesRegex(ValueError, "missing a valid 'unreset_dffs'"):
                resolve_injectable_unreset_dffs({"random_init": True})
            with self.assertRaisesRegex(ValueError, "non-public/unnamed"):
                resolve_injectable_unreset_dffs({
                    "random_init": True,
                    "unreset_dffs": [{"name": "r", "width": 4, "u_sig_idx": 0}],
                })
            with self.assertRaisesRegex(ValueError, "'width' must be a positive int"):
                resolve_injectable_unreset_dffs({
                    "random_init": True,
                    "unreset_dffs": [{"name": "r", "width": 0, "u_sig_idx": 0, "public": True}],
                })

            # 3. verify_parity rejects Bench verify_v2 manifests
            v2_mpath = Path(td) / "v2.manifest.json"
            v2_mpath.write_text(json.dumps({"kernel_abi": "verify_v2", "mode": "word"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "verify_v2"):
                verify_parity(v2_mpath)

            # 4. reproduce_from_tape fails fast on non-public DFF before GPU export
            np_mpath = Path(td) / "np.manifest.json"
            np_mpath.write_text(
                json.dumps({
                    "kernel_abi": "verify_v2",
                    "mode": "word",
                    "random_init": True,
                    "unreset_dffs": [{"name": "__dff_0", "width": 4, "u_sig_idx": 0, "public": False}],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "non-public/unnamed"):
                reproduce_from_tape(
                    np_mpath,
                    instance_id=0,
                    seed=1,
                    fail_cycle=1,
                    expected_fail={"code": 1},
                    waveform_out=Path(td) / "f.vcd",
                )

    def test_stage3_mid_reset_prob_and_inspect_lut_width_guards(self) -> None:
        from rtljet.frontend.inspect import inspect_netlist
        from rtljet.frontend.netlist import Netlist, PortInfo

        for bad in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "mid_reset_prob"):
                requested_features(mid_reset_prob=bad)

        # inspect_netlist rejects oversized $lut for bitsliced (>3) and word (>5)
        nl_bs = Netlist(
            module_name="lut4_bs",
            ports={"clk": PortInfo("clk", "input", [2]), "y": PortInfo("y", "output", [7])},
            comb_cells=[
                CellInfo("l4", "$lut", {"WIDTH": "4", "LUT": "1"}, {"A": [3, 4, 5, 6], "Y": [7]}),
            ],
            dff_cells=[
                CellInfo("d0", "$_DFF_P_", {}, {"C": [2], "D": [7], "Q": [3]}),
            ],
            mem_cells=[],
        )
        rep_bs = inspect_netlist(nl_bs)
        self.assertFalse(rep_bs.simulatable)
        self.assertTrue(any("$lut input width > 3" in iss for iss in rep_bs.issues))

        nl_w = Netlist(
            module_name="lut6_w",
            ports={"clk": PortInfo("clk", "input", [2]), "y": PortInfo("y", "output", [9])},
            comb_cells=[
                CellInfo("l6", "$lut", {"WIDTH": "6", "LUT": "1"}, {"A": [3, 4, 5, 6, 7, 8], "Y": [9]}),
            ],
            dff_cells=[
                CellInfo("d0", "$dff", {"CLK_POLARITY": "1", "WIDTH": "1"}, {"CLK": [2], "D": [9], "Q": [3]}),
            ],
            mem_cells=[],
        )
        rep_w = inspect_netlist(nl_w)
        self.assertFalse(rep_w.simulatable)
        self.assertTrue(any("$lut input width > 5" in iss for iss in rep_w.issues))


if __name__ == "__main__":
    unittest.main()
