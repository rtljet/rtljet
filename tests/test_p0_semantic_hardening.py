"""P0-P2 hardening regressions and randomized GPU-vs-Verilator differential fuzz tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rtljet.compiler.bitsliced import emit_bitsliced_ir
from rtljet.compiler.nvptx import compile_design
from rtljet.compiler.prng import SIG_INIT, SIG_MULT, bs_input_triple
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.netlist import CellInfo, Netlist, PortInfo
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.verilator import verify_parity
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify.bench import Bench
from rtljet.verify.kernel import i32, ref_model, u32

HAS_YOSYS = find_yosys() is not None
HAS_LLVM = find_tool("opt") is not None and find_tool("llc") is not None
HAS_VERILATOR = find_verilator() is not None
HAS_GPU = detect_gpu() is not None
HAS_FULL_STACK = HAS_YOSYS and HAS_LLVM and HAS_VERILATOR and HAS_GPU


class TestP0SemanticHardening(unittest.TestCase):
    """Unit tests for P0-A through P0-I semantic hardening."""

    def test_p0_d_bitsliced_negedge_dff_rejected(self) -> None:
        nl = Netlist(
            module_name="neg_bs",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "d": PortInfo("d", "input", [3]),
                "q": PortInfo("q", "output", [4]),
            },
            comb_cells=[],
            dff_cells=[CellInfo("u_dff", "$_DFF_N_", {}, {"C": [2], "D": [3], "Q": [4]})],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Negative-edge clocked DFF"):
            emit_bitsliced_ir(nl)

    def test_p0_e_combinational_loop_rejected(self) -> None:
        nl = Netlist(
            module_name="comb_loop",
            ports={
                "x": PortInfo("x", "input", [2]),
                "y": PortInfo("y", "output", [3]),
            },
            comb_cells=[
                CellInfo("c1", "$xor", {}, {"A": [2], "B": [4], "Y": [3]}),
                CellInfo("c2", "$xor", {}, {"A": [3], "B": [2], "Y": [4]}),
            ],
            dff_cells=[],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Combinational loop"):
            nl.topo_sort_comb()

    def test_p0_e_undriven_net_rejected(self) -> None:
        nl = Netlist(
            module_name="undriven_mod",
            ports={
                "x": PortInfo("x", "input", [2]),
                "y": PortInfo("y", "output", [3]),
            },
            comb_cells=[
                CellInfo("c1", "$xor", {}, {"A": [2], "B": [99], "Y": [3]}),
            ],
            dff_cells=[],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Undriven net bit 99"):
            emit_word_ir(nl)

    def test_p0_c_internal_async_reset_rejected(self) -> None:
        nl = Netlist(
            module_name="int_arst",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "d": PortInfo("d", "input", [3]),
                "q": PortInfo("q", "output", [4]),
            },
            comb_cells=[
                CellInfo("c_ar", "$not", {}, {"A": [4], "Y": [5]}),
            ],
            dff_cells=[
                CellInfo(
                    "u_adff",
                    "$adff",
                    {"CLK_POLARITY": 1, "ARST_POLARITY": 1, "ARST_VALUE": 0},
                    {"CLK": [2], "ARST": [5], "D": [3], "Q": [4]},
                )
            ],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Internally-driven asynchronous reset"):
            emit_word_ir(nl)

    def test_p0_g_signature_bit31_no_cancellation(self) -> None:
        def sig_mix(sig: int, w: int) -> int:
            h = (((sig << 5) | (sig >> 27)) & 0xFFFFFFFF) ^ (w & 0xFFFFFFFF)
            h = (h * SIG_MULT) & 0xFFFFFFFF
            return h ^ (h >> 15)

        def run_seq(flip_cycles: set[int]) -> int:
            s = SIG_INIT
            for cyc in range(1000):
                w = (cyc * 0x12345) & 0xFFFFFFFF
                if cyc in flip_cycles:
                    w ^= 0x80000000
                s = sig_mix(s, w)
            return s

        base = run_seq(set())
        double_flip = run_seq({100, 777})
        self.assertNotEqual(base, double_flip)

    def test_p0_h_bs_input_triple_all_distinct(self) -> None:
        for cursor in range(32, 1024):
            i0, i1, i2 = bs_input_triple(cursor)
            self.assertEqual(len({i0, i1, i2}), 3, f"Collision at cursor={cursor}: {(i0, i1, i2)}")
            self.assertTrue(all(0 <= idx < 32 for idx in (i0, i1, i2)))

    def test_p1_reset_name_heuristic_no_false_active_low(self) -> None:
        nl = Netlist(
            module_name="rst_in_mod",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "reset_in": PortInfo("reset_in", "input", [3]),
                "y": PortInfo("y", "output", [4]),
            },
            comb_cells=[],
            dff_cells=[],
            mem_cells=[],
        )
        _, rst, rst_low = nl.detect_clock_and_reset(reset_override="reset_in")
        self.assertEqual(rst, "reset_in")
        self.assertFalse(rst_low)

    def test_p1_opt5a_single_buffer_and_ctpop(self) -> None:
        # 50 narrow DFFs + 8-bit reduce_xor -> single-buffer @sh_dff and @llvm.ctpop.i32
        ports = {
            "clk": PortInfo("clk", "input", [2]),
            "x": PortInfo("x", "input", list(range(10, 18))),
            "y": PortInfo("y", "output", [900]),
        }
        dffs = []
        next_bit = 100
        for i in range(50):
            q = [next_bit + j for j in range(4)]
            next_bit += 4
            dffs.append(
                CellInfo(
                    f"d_{i}",
                    "$dff",
                    {"CLK_POLARITY": 1},
                    {"CLK": [2], "D": list(range(10, 14)), "Q": q},
                )
            )
        combs = [
            CellInfo("rx", "$reduce_xor", {}, {"A": list(range(10, 18)), "Y": [900]}),
        ]
        nl = Netlist("opt5a_check", ports, combs, dffs, [])
        res = emit_word_ir(nl, opt5a=True, smem_dff_slots=2)
        self.assertIn("@sh_dff = internal addrspace(3) global [2 x [128 x i32]]", res.llvm_ir)
        self.assertNotIn("[2 x [2 x [128 x i32]]]", res.llvm_ir)
        self.assertIn("@llvm.ctpop.i32", res.llvm_ir)

    def test_p1_3_wide_then_narrow_input_no_chunk_collision(self) -> None:
        nl = Netlist(
            module_name="wide_narrow_in",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "a": PortInfo("a", "input", list(range(10, 74))),  # 64-bit wide port
                "b": PortInfo("b", "input", list(range(80, 88))),  # 8-bit narrow port right after
                "y": PortInfo("y", "output", list(range(90, 98))),
            },
            comb_cells=[
                CellInfo("c1", "$xor", {}, {"A": list(range(42, 50)), "B": list(range(80, 88)), "Y": list(range(90, 98))}),
            ],
            dff_cells=[],
            mem_cells=[],
        )
        ir = emit_word_ir(nl).llvm_ir
        # Wide a[31:0], a[63:32], and narrow b[7:0] must extract 3 distinct Philox4x32-10x4 lanes (0, 1, 2)
        self.assertIn("@rtljet_philox4x32_10x4(i32 %cyc, i32 0, i32 %base_seed, i32 %gid)", ir)
        self.assertIn("extractvalue { i32, i32, i32, i32 }", ir)
        self.assertIn(", 0", ir)
        self.assertIn(", 1", ir)
        self.assertIn(", 2", ir)

    def test_p0_i_kernel_div_mod_ub_guarded(self) -> None:
        @ref_model
        def safe_div_rm(a: i32, b: i32, c: u32, d: u32) -> i32:
            q1: i32 = a // b
            r1: i32 = a % b
            q2: u32 = c // d
            return q1 + r1 + i32(q2)

        ir = safe_div_rm.llvm_ir
        self.assertIn("divz", ir)
        self.assertIn("divovf", ir)
        self.assertIn("rvsafe", ir)

    def test_astra_p0_4_signed_shiftx_ssa_dominance(self) -> None:
        import subprocess

        nl = Netlist(
            module_name="signed_shiftx_mod",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "a": PortInfo("a", "input", list(range(10, 18))),
                "b": PortInfo("b", "input", list(range(20, 24))),
                "y": PortInfo("y", "output", [30]),
            },
            comb_cells=[
                CellInfo(
                    "shx",
                    "$shiftx",
                    {"A_SIGNED": 0, "B_SIGNED": 1, "A_WIDTH": 8, "B_WIDTH": 4, "Y_WIDTH": 1},
                    {"A": list(range(10, 18)), "B": list(range(20, 24)), "Y": [30]},
                )
            ],
            dff_cells=[],
            mem_cells=[],
        )
        ir = emit_word_ir(nl).llvm_ir
        if HAS_LLVM:
            opt_bin = find_tool("opt")
            assert opt_bin is not None
            proc = subprocess.run([opt_bin, "-O3", "-S", "-"], input=ir, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, f"opt -O3 failed on signed $shiftx:\n{proc.stderr}")

    def test_astra_p0_5_kernel_range_i64_no_infinite_loop(self) -> None:
        import subprocess

        @ref_model
        def edge_range(x: u32) -> u32:
            acc: u32 = x
            for j in range(2147483646, 2147483647, 2):
                acc = acc + u32(1)
            return acc

        ir = edge_range.llvm_ir
        self.assertIn("alloca i64", ir)
        if HAS_LLVM:
            opt_bin = find_tool("opt")
            assert opt_bin is not None
            proc = subprocess.run([opt_bin, "-O3", "-S", "-"], input=ir, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("noreturn", proc.stdout)

    def test_astra_p0_6_internal_clock_and_wrong_override_rejected(self) -> None:
        nl = Netlist(
            module_name="gclk_mod",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "en": PortInfo("en", "input", [3]),
                "d": PortInfo("d", "input", [4]),
                "q": PortInfo("q", "output", [5]),
            },
            comb_cells=[CellInfo("c_and", "$and", {}, {"A": [2], "B": [3], "Y": [6]})],
            dff_cells=[CellInfo("u_dff", "$dff", {"CLK_POLARITY": 1}, {"CLK": [6], "D": [4], "Q": [5]})],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Internally-driven or non-scalar clock"):
            emit_word_ir(nl)

        nl_good = Netlist(
            module_name="good_clk_mod",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "other": PortInfo("other", "input", [3]),
                "d": PortInfo("d", "input", [4]),
                "q": PortInfo("q", "output", [5]),
            },
            comb_cells=[],
            dff_cells=[CellInfo("u_dff", "$dff", {"CLK_POLARITY": 1}, {"CLK": [2], "D": [4], "Q": [5]})],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "does not match actual sequential clock"):
            emit_word_ir(nl_good, clock_port="other")

    def test_astra_p0_7_multi_driver_net_rejected(self) -> None:
        nl = Netlist(
            module_name="multi_drv",
            ports={
                "a": PortInfo("a", "input", [2]),
                "b": PortInfo("b", "input", [3]),
                "y": PortInfo("y", "output", [4]),
            },
            comb_cells=[
                CellInfo("c1", "$not", {}, {"A": [2], "Y": [4]}),
                CellInfo("c2", "$not", {}, {"A": [3], "Y": [4]}),
            ],
            dff_cells=[],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Multi-driver net bit 4"):
            emit_word_ir(nl)

    def test_astra_p0_10_bitsliced_non_boolean_literal_rejected(self) -> None:
        from rtljet.verify.expr import BinaryOp, IntLit, PortRef
        from rtljet.verify.ir import AssertionIR, VerificationIR

        nl = Netlist(
            module_name="bs_lit",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "a": PortInfo("a", "input", [3]),
                "flag": PortInfo("flag", "output", [4]),
            },
            comb_cells=[CellInfo("c0", "$_NOT_", {}, {"A": [3], "Y": [4]})],
            dff_cells=[],
            mem_cells=[],
        )
        vir = VerificationIR(
            assertions=(AssertionIR("bad_lit", BinaryOp("==", PortRef("flag"), IntLit(2)), None),),
        )
        self.assertFalse(vir.is_bitsliced_compatible(nl))
        with self.assertRaisesRegex(ValueError, "not supported by 'bitsliced'"):
            emit_bitsliced_ir(nl, verification_ir=vir)
        from rtljet.verify.bitsliced_adapter import BitslicedVerifyAdapter

        adapter = BitslicedVerifyAdapter(vir)
        with self.assertRaisesRegex(ValueError, "only supports boolean literals 0 or 1"):
            adapter._emit_bs_expr1(IntLit(2), lambda _: "0", nl, [], lambda p: f"%{p}")

    def test_deepseek_p0_2_formal_check_cells_rejected(self) -> None:
        nl = Netlist(
            module_name="has_check",
            ports={"clk": PortInfo("clk", "input", [2]), "a": PortInfo("a", "input", [3]), "q": PortInfo("q", "output", [4])},
            comb_cells=[CellInfo("c0", "$not", {"A_SIGNED": 0, "A_WIDTH": 1, "Y_WIDTH": 1}, {"A": [3], "Y": [4]})],
            dff_cells=[],
            mem_cells=[],
            ignored_formal_cells=(CellInfo("chk0", "$check", {}, {"A": [3], "EN": [3]}),),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported RTL formal/check cells.*\\$check"):
            emit_word_ir(nl)

    def test_deepseek_p1_1_dff_family_mismatch_rejected(self) -> None:
        nl_bs_dff = Netlist(
            module_name="mismatch_word",
            ports={"clk": PortInfo("clk", "input", [2]), "rst_n": PortInfo("rst_n", "input", [3]), "d": PortInfo("d", "input", [4]), "q": PortInfo("q", "output", [5])},
            comb_cells=[],
            dff_cells=[CellInfo("d0", "$_DFF_PN1_", {}, {"C": [2], "R": [3], "D": [4], "Q": [5]})],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Word backend expects word-level Yosys DFFs"):
            emit_word_ir(nl_bs_dff)

        nl_word_dff = Netlist(
            module_name="mismatch_bs",
            ports={"clk": PortInfo("clk", "input", [2]), "d": PortInfo("d", "input", [4]), "q": PortInfo("q", "output", [5])},
            comb_cells=[],
            dff_cells=[CellInfo("d0", "$dff", {"CLK_POLARITY": 1, "WIDTH": 1}, {"CLK": [2], "D": [4], "Q": [5]})],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Bit-sliced backend expects gate-level"):
            emit_bitsliced_ir(nl_word_dff)

    def test_deepseek_p1_2_bitsliced_adapter_uses_bs_input_triple_at_480(self) -> None:
        from rtljet.compiler.prng import bs_input_triple
        from rtljet.verify.ir import VerificationIR

        in_bits = list(range(10, 500))  # 490 input bits -> covers cursor=480
        nl = Netlist(
            module_name="wide_bs_in",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "wide_in": PortInfo("wide_in", "input", in_bits),
                "y": PortInfo("y", "output", [501]),
            },
            comb_cells=[CellInfo("c0", "$_NOT_", {}, {"A": [490], "Y": [501]})],
            dff_cells=[],
            mem_cells=[],
        )
        em = emit_bitsliced_ir(nl, verification_ir=VerificationIR())
        i0, i1, i2 = bs_input_triple(480)
        self.assertEqual(len({i0, i1, i2}), 3)
        self.assertIn(f"%lfsr_cur_{i0}, i32 %lfsr_cur_{i1}, i32 %lfsr_cur_{i2}", em.llvm_ir)

    def test_deepseek_p1_5_multi_reset_rejected_and_mem_only_clock_detected(self) -> None:
        nl_multi_rst = Netlist(
            module_name="multi_rst",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "rst_a": PortInfo("rst_a", "input", [3]),
                "rst_b": PortInfo("rst_b", "input", [4]),
                "d": PortInfo("d", "input", [5]),
                "q1": PortInfo("q1", "output", [6]),
                "q2": PortInfo("q2", "output", [7]),
            },
            comb_cells=[],
            dff_cells=[
                CellInfo("d0", "$sdff", {"CLK_POLARITY": 1, "SRST_POLARITY": 1, "SRST_VALUE": 0, "WIDTH": 1}, {"CLK": [2], "SRST": [3], "D": [5], "Q": [6]}),
                CellInfo("d1", "$sdff", {"CLK_POLARITY": 1, "SRST_POLARITY": 1, "SRST_VALUE": 0, "WIDTH": 1}, {"CLK": [2], "SRST": [4], "D": [5], "Q": [7]}),
            ],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "Multiple primary-input reset nets"):
            nl_multi_rst.validate_synchronous_semantics()

        nl_mem_clk = Netlist(
            module_name="mem_only_mclk",
            ports={"mclk": PortInfo("mclk", "input", [2]), "q": PortInfo("q", "output", [3])},
            comb_cells=[],
            dff_cells=[],
            mem_cells=[
                CellInfo("m0", "$mem_v2", {"WR_PORTS": 1, "RD_PORTS": 1, "WIDTH": 1, "SIZE": 4, "ABITS": 2, "WR_CLK_ENABLE": "1", "WR_CLK_POLARITY": "1", "RD_CLK_ENABLE": "1", "RD_CLK_POLARITY": "1"}, {"WR_CLK": [2], "RD_CLK": [2], "RD_DATA": [3]}),
            ],
        )
        clk, _, _ = nl_mem_clk.detect_clock_and_reset()
        self.assertEqual(clk, "mclk")

    def test_deepseek_p1_6_auto_routes_prev_and_wide_assert_to_word(self) -> None:
        from rtljet.verify.expr import parse_expr
        from rtljet.verify.ir import AssertionIR, VerificationIR

        vir_prev = VerificationIR(assertions=(AssertionIR("p0", parse_expr("prev(a) == a"), None),))
        self.assertFalse(vir_prev.is_bitsliced_compatible())

        nl_wide = Netlist(
            module_name="wide_p",
            ports={"clk": PortInfo("clk", "input", [2]), "a": PortInfo("a", "input", [3, 4])},
            comb_cells=[],
            dff_cells=[],
            mem_cells=[],
        )
        vir_wide = VerificationIR(assertions=(AssertionIR("w0", parse_expr("a == 0"), None),))
        self.assertFalse(vir_wide.is_bitsliced_compatible(nl_wide))

    def test_deepseek_p1_7_sshl_supported_in_word_and_warp_kway(self) -> None:
        nl = Netlist(
            module_name="sshl_top",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "a": PortInfo("a", "input", [3, 4, 5, 6]),
                "sh": PortInfo("sh", "input", [7, 8]),
                "y": PortInfo("y", "output", [9, 10, 11, 12]),
            },
            comb_cells=[
                CellInfo("s0", "$sshl", {"A_SIGNED": 1, "B_SIGNED": 0, "A_WIDTH": 4, "B_WIDTH": 2, "Y_WIDTH": 4}, {"A": [3, 4, 5, 6], "B": [7, 8], "Y": [9, 10, 11, 12]}),
            ],
            dff_cells=[],
            mem_cells=[],
        )
        em = emit_word_ir(nl)
        self.assertIn("shl i4", em.llvm_ir)

    def test_deepseek_p1_9_run_batch_manifest_mode_mismatch_rejected(self) -> None:
        import json

        from rtljet.runtime.runner import _resolve_kernel_spec

        with tempfile.TemporaryDirectory(prefix="rtljet_mode_mm_") as td:
            td_path = Path(td)
            ptx = td_path / "k.ptx"
            ptx.write_text("// dummy", encoding="utf-8")
            mf = td_path / "k.manifest.json"
            mf.write_text(
                json.dumps({"kernel_abi": "sim_v1", "mode": "word", "artifacts": {"ptx": str(ptx)}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Mode mismatch"):
                _resolve_kernel_spec(mf, mode="bitsliced")

    def test_deepseek_p1_5_explicit_reset_polarity_conflict_rejected(self) -> None:
        nl = Netlist(
            module_name="rst_pol_conflict",
            ports={
                "clk": PortInfo("clk", "input", [2]),
                "rst": PortInfo("rst", "input", [3]),
                "d": PortInfo("d", "input", [4]),
                "q": PortInfo("q", "output", [5]),
            },
            comb_cells=[],
            dff_cells=[
                CellInfo("d0", "$sdff", {"CLK_POLARITY": 1, "SRST_POLARITY": 1, "SRST_VALUE": 0, "WIDTH": 1}, {"CLK": [2], "SRST": [3], "D": [4], "Q": [5]}),
            ],
            mem_cells=[],
        )
        with self.assertRaisesRegex(ValueError, "conflicts with actual DFF reset polarity"):
            nl.detect_clock_and_reset(reset_override="rst", reset_active_low_override=True)


@unittest.skipUnless(HAS_FULL_STACK, "Requires yosys, opt, llc, verilator, and NVIDIA GPU")
class TestP0DifferentialParityGPU(unittest.TestCase):
    """End-to-end GPU vs Verilator bit-exact parity tests for all P0 fixes."""

    def _assert_gpu_verilator_parity(
        self,
        sv_code: str,
        top: str,
        *,
        mode: str = "word",
        instances: int = 128,
        cycles: int = 200,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix=f"rtljet_p0_{top}_") as td:
            td_path = Path(td)
            sv_path = td_path / f"{top}.sv"
            sv_path.write_text(sv_code, encoding="utf-8")
            art = compile_design([sv_path], top=top, out_dir=td_path / "build", mode=mode)
            rep = verify_parity(art.manifest, instances=instances, cycles=cycles, seed=42)
            self.assertTrue(
                rep.passed,
                f"Parity mismatch for {top} ({mode}): {rep.mismatches[:5]}",
            )

    def test_p0_a_mem_v2_read_first_and_non_pow2_bounds(self) -> None:
        sv = """
module mem_rf_bounds (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic       re,
    input  logic [4:0] waddr,
    input  logic [4:0] raddr,
    input  logic [7:0] wdata,
    output logic [7:0] rdata
);
    logic [7:0] mem [0:23]; // non-power-of-2 size (24) with 5-bit addr (0..31)
    always_ff @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        if (!rst_n)
            rdata <= 8'h00;
        else if (re)
            rdata <= mem[raddr];
    end
endmodule
"""
        self._assert_gpu_verilator_parity(sv, "mem_rf_bounds", mode="word", instances=256, cycles=300)

    def test_p1_1_and_p1_2_mem_offset_and_zero_upper_bits_parity(self) -> None:
        sv = """
module mem_offset_and_const_hi (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic [4:0] waddr,
    input  logic [4:0] raddr,
    input  logic [3:0] din,
    output logic [7:0] rdata
);
    logic [7:0] mem [16:31]; // OFFSET=16, SIZE=16, plus {4'h0, din} upper bits test P1-1
    always_ff @(posedge clk) begin
        if (we)
            mem[waddr] <= {4'h0, din};
        if (!rst_n)
            rdata <= 8'h00;
        else
            rdata <= mem[raddr];
    end
endmodule
"""
        self._assert_gpu_verilator_parity(sv, "mem_offset_and_const_hi", mode="word", instances=256, cycles=200)

    def test_p0_b_register_explicit_init_word_and_bitsliced(self) -> None:
        sv = """
module reg_init_test (
    input  logic       clk,
    input  logic [7:0] din,
    output logic [7:0] dout
);
    logic [7:0] acc = 8'hA5;
    always_ff @(posedge clk) begin
        acc <= acc ^ din;
    end
    assign dout = acc;
endmodule
"""
        self._assert_gpu_verilator_parity(sv, "reg_init_test", mode="word", instances=128, cycles=150)
        self._assert_gpu_verilator_parity(sv, "reg_init_test", mode="bitsliced", instances=128, cycles=150)

    def test_p0_c_primary_input_async_reset_word_and_bitsliced(self) -> None:
        sv = """
module adff_test (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] din,
    output logic [7:0] dout
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            dout <= 8'h5A;
        else
            dout <= dout + din;
    end
endmodule
"""
        self._assert_gpu_verilator_parity(sv, "adff_test", mode="word", instances=128, cycles=150)
        self._assert_gpu_verilator_parity(sv, "adff_test", mode="bitsliced", instances=128, cycles=150)

    def test_p0_f_wide_shift_no_truncation(self) -> None:
        sv = """
module wide_shift_test (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    input  logic [8:0] sh,
    input  logic signed [7:0] sa,
    output logic [7:0] y_shl,
    output logic [7:0] y_shr,
    output logic [7:0] y_sshr
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            y_shl  <= 8'h00;
            y_shr  <= 8'h00;
            y_sshr <= 8'h00;
        end else begin
            y_shl  <= a << sh;
            y_shr  <= a >> sh;
            y_sshr <= sa >>> sh;
        end
    end
endmodule
"""
        self._assert_gpu_verilator_parity(sv, "wide_shift_test", mode="word", instances=256, cycles=200)

    def test_p0_11_differential_fuzz_multi_op_rtl(self) -> None:
        sv = """
module diff_fuzz_alu (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [15:0] a,
    input  logic [15:0] b,
    input  logic [4:0]  sh,
    input  logic [2:0]  op,
    output logic [15:0] y,
    output logic        parity,
    output logic        cmp_u,
    output logic        cmp_s
);
    logic [15:0] acc = 16'h1357;
    logic signed [15:0] sa, sb;
    assign sa = a;
    assign sb = b;
    logic [15:0] comb;
    always_comb begin
        unique case (op)
            3'd0: comb = a + b;
            3'd1: comb = a - b;
            3'd2: comb = (a & 16'h00FF) * (b & 16'h00FF);
            3'd3: comb = a << sh;
            3'd4: comb = a >> sh;
            3'd5: comb = $unsigned(sa >>> sh);
            3'd6: comb = ~a ^ b;
            default: comb = (a < b) ? a : b;
        endcase
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc    <= 16'h1357;
            parity <= 1'b0;
            cmp_u  <= 1'b0;
            cmp_s  <= 1'b0;
        end else begin
            acc    <= acc ^ comb;
            parity <= ^comb;
            cmp_u  <= (a < b);
            cmp_s  <= (sa < sb);
        end
    end
    assign y = acc;
endmodule
"""
        self._assert_gpu_verilator_parity(sv, "diff_fuzz_alu", mode="word", instances=512, cycles=300)
        self._assert_gpu_verilator_parity(sv, "diff_fuzz_alu", mode="bitsliced", instances=512, cycles=300)

    def test_p0_i_kernel_div_zero_runtime_on_gpu(self) -> None:
        sv = """
module passthrough_div (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    input  logic [1:0] b,
    output logic [7:0] q
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            q <= 8'd0;
        else if (b == 2'd0)
            q <= 8'd0;
        else if (b == 2'd1)
            q <= a;
        else if (b == 2'd2)
            q <= a >> 1;
        else
            q <= a >> 2;
    end
endmodule
"""
        @ref_model
        def ref_div(a: u32, b: u32) -> u32:
            d: u32 = b & u32(3)
            if d == u32(3):
                return (a & u32(0xFF)) >> u32(2)
            return (a & u32(0xFF)) // d

        with tempfile.TemporaryDirectory(prefix="rtljet_kdiv_") as td:
            td_path = Path(td)
            sv_path = td_path / "passthrough_div.sv"
            sv_path.write_text(sv, encoding="utf-8")
            bench = Bench(sources=[sv_path], top="passthrough_div")
            bench.compare(ref_div, outputs="q", align="fixed", latency=1)
            res = bench.run(instances=256, cycles=100, seed=7, out_dir=td_path / "build")
            self.assertTrue(res.passed, f"Unexpected failure: {res.first_fail}")

    def test_astra_p0_9_vacuous_compare_caught_on_gpu(self) -> None:
        sv = """
module silent_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] a,
    output logic       valid_out,
    output logic [7:0] q
);
    always_ff @(posedge clk) begin
        valid_out <= 1'b0;
        q         <= 8'd0;
    end
endmodule
"""
        @ref_model
        def id_ref(a: u32) -> u32:
            return a & u32(0xFF)

        with tempfile.TemporaryDirectory(prefix="rtljet_vac_") as td:
            td_path = Path(td)
            sv_path = td_path / "silent_dut.sv"
            sv_path.write_text(sv, encoding="utf-8")
            bench = Bench(sources=[sv_path], top="silent_dut")
            bench.compare(id_ref, outputs="q", when="valid_out", align="fixed", latency=1)
            res = bench.run(instances=64, cycles=40, seed=3, out_dir=td_path / "build")
            self.assertFalse(res.passed, "Silent DUT with zero valid_out must fail vacuity check")
            self.assertIsNotNone(res.first_fail)
            self.assertEqual(res.first_fail.subcode, 5)
            self.assertEqual(res.first_fail.fail_cycle, 39)


if __name__ == "__main__":
    unittest.main()
