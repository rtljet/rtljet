"""Tests for W5-04 (-y / +libext+ library search) and W5-03 (-G / params scalar parameter overrides)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rtljet import Bench, inspect_design, ref_model, u8, u16
from rtljet import compile as rtljet_compile
from rtljet.cli import main as cli_main
from rtljet.frontend.filelist import (
    normalize_param_overrides,
    parse_cli_param_entry,
    parse_filelist,
    resolve_design_inputs,
)
from rtljet.frontend.yosys import FrontendSynthesisError, discover_yosys_slang, find_yosys
from rtljet.repro import verify_parity
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_verilator

HAS_YOSYS = find_yosys() is not None
HAS_SLANG = HAS_YOSYS and discover_yosys_slang().available
HAS_VERILATOR = find_verilator() is not None
HAS_GPU = detect_gpu() is not None


# ---------------------------------------------------------------------------
# W5-04: Filelist Library Directory Search (-y <dir> / +libext+.v+.sv)
# ---------------------------------------------------------------------------


def test_w5_04_filelist_parse_y_and_libext(tmp_path: Path) -> None:
    lib_a = tmp_path / "lib_a"
    lib_b = tmp_path / "lib_b"
    lib_a.mkdir()
    lib_b.mkdir()
    top = tmp_path / "top.sv"
    top.write_text("module top(input logic a, output logic b); assign b = a; endmodule\n", encoding="utf-8")

    fl = tmp_path / "design.f"
    fl.write_text(
        "\n".join([
            "# library search dirs and extensions",
            "-y lib_a",
            "-ylib_b",
            "+libext+.v+.sv+",
            "top.sv",
        ]) + "\n",
        encoding="utf-8",
    )

    spec = parse_filelist(fl, relative_to_file=True)
    assert spec.sources == (top.resolve(),)
    assert spec.lib_dirs == (lib_a.resolve(), lib_b.resolve())
    assert spec.lib_exts == (".v", ".sv")

    # Explicit lib_dirs / lib_exts precede filelist entries (first-occurrence wins)
    lib_c = tmp_path / "lib_c"
    lib_c.mkdir()
    merged = resolve_design_inputs(
        filelists_rel=[fl],
        lib_dirs=[lib_c, lib_a],
        lib_exts=[".sv", ".vs"],
    )
    assert merged.lib_dirs == (lib_c.resolve(), lib_a.resolve(), lib_b.resolve())
    assert merged.lib_exts == (".sv", ".vs", ".v")


def test_w5_04_filelist_y_and_libext_errors(tmp_path: Path) -> None:
    top = tmp_path / "top.v"
    top.write_text("module top; endmodule\n", encoding="utf-8")

    fl_missing_dir = tmp_path / "missing_dir.f"
    fl_missing_dir.write_text("-y does_not_exist\ntop.v\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="RTLJ_FILELIST_NOT_FOUND"):
        parse_filelist(fl_missing_dir, relative_to_file=True)

    fl_empty_ext = tmp_path / "empty_ext.f"
    fl_empty_ext.write_text("+libext+\ntop.v\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_FILELIST_SYNTAX_ERROR"):
        parse_filelist(fl_empty_ext, relative_to_file=True)

    fl_bad_ext = tmp_path / "bad_ext.f"
    fl_bad_ext.write_text("+libext+../bad\ntop.v\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_FILELIST_SYNTAX_ERROR"):
        parse_filelist(fl_bad_ext, relative_to_file=True)


def _create_multi_dir_rtl_tree(root: Path) -> tuple[Path, Path, Path, Path]:
    """Create a 3-level hierarchy across two library directories with custom +libext+."""
    lib1 = root / "lib_cells"
    lib2 = root / "lib_prims"
    inc = root / "inc"
    lib1.mkdir(parents=True)
    lib2.mkdir(parents=True)
    inc.mkdir(parents=True)

    (inc / "cfg.svh").write_text("`define ADD_BIAS 8'h03\n", encoding="utf-8")
    (lib2 / "leaf_xor.vs").write_text(
        """\
module leaf_xor (
    input  logic [7:0] x,
    output logic [7:0] y
);
`ifdef FLIP_LEAF
    assign y = x ^ 8'h5A;
`else
    assign y = x ^ 8'hA5;
`endif
endmodule
""",
        encoding="utf-8",
    )
    (lib1 / "mid_stage.sv").write_text(
        """\
`include "cfg.svh"
module mid_stage (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] din,
    output logic [7:0] dout
);
    logic [7:0] w_leaf;
    leaf_xor u_leaf (.x(din), .y(w_leaf));
    always_ff @(posedge clk) begin
        if (!rst_n)
            dout <= 8'h00;
        else
            dout <= w_leaf + `ADD_BIAS;
    end
endmodule
""",
        encoding="utf-8",
    )
    top = root / "top_lib_dut.sv"
    top.write_text(
        """\
module top_lib_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] din,
    output logic [7:0] dout
);
    mid_stage u_mid (.clk(clk), .rst_n(rst_n), .din(din), .dout(dout));
endmodule
""",
        encoding="utf-8",
    )
    fl = root / "design.f"
    fl.write_text(
        "\n".join([
            "+incdir+inc",
            "+define+FLIP_LEAF=1",
            "-y lib_cells",
            "-y lib_prims",
            "+libext+.sv+.vs",
            "top_lib_dut.sv",
        ]) + "\n",
        encoding="utf-8",
    )
    return fl, top, lib1, lib2


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
@pytest.mark.parametrize("frontend", ["yosys", pytest.param("slang", marks=pytest.mark.skipif(not HAS_SLANG, reason="yosys-slang not available"))])
def test_w5_04_inspect_and_cpu_bench_3way_parity(tmp_path: Path, frontend: str) -> None:
    fl, _top, _lib1, _lib2 = _create_multi_dir_rtl_tree(tmp_path / "tree")

    rep = inspect_design(filelists_rel=[fl], top="top_lib_dut", frontend=frontend)
    assert rep.simulatable, rep.issues
    assert rep.frontend_used == frontend
    assert rep.dff_cells >= 1

    if not HAS_VERILATOR:
        pytest.skip("verilator not installed")

    @ref_model
    def lib_ref(din: u8) -> u8:
        return ((din ^ u8(0x5A)) + u8(0x03)) & u8(0xFF)

    tb = Bench(
        filelists_rel=[fl],
        top="top_lib_dut",
        frontend=frontend,
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb.compare(lib_ref, name="match_spec", inputs={"din": "din"}, outputs="dout", align="fixed", latency=1)
    res_cpu = tb.run(instances=4, cycles=32, seed=7, backend="cpu", out_dir=tmp_path / f"cpu_{frontend}")
    assert res_cpu.passed, res_cpu.first_fail

    if HAS_GPU:
        res_gpu = tb.run(instances=16, cycles=32, seed=7, backend="gpu", out_dir=tmp_path / f"gpu_{frontend}")
        assert res_gpu.passed, res_gpu.first_fail


@pytest.mark.skipif(not (HAS_YOSYS and HAS_VERILATOR and HAS_GPU), reason="requires yosys + verilator + GPU")
def test_w5_04_compile_parity_and_m2_relocation(tmp_path: Path) -> None:
    orig_tree = tmp_path / "orig"
    fl_orig, _top, _lib1, _lib2 = _create_multi_dir_rtl_tree(orig_tree)

    sim = rtljet_compile(
        filelists_rel=[fl_orig],
        top="top_lib_dut",
        out_dir=tmp_path / "build",
        mode="word",
        frontend="yosys",
        reset_port="rst_n",
        reset_active_low=True,
    )
    manifest = json.loads(sim.manifest_path.read_text(encoding="utf-8"))
    dep_names = [d["logical_name"] for d in manifest["effective_recipe"]["resolved_deps"]]
    assert any(n.startswith("lib[0]:mid_stage.sv") for n in dep_names), dep_names
    assert any(n.startswith("lib[1]:leaf_xor.vs") for n in dep_names), dep_names

    # 1. In-place GPU vs Verilator parity
    par = verify_parity(sim.manifest_path, instances=8, cycles=32, seed=3)
    assert par.passed and par.rtl_provenance_verified

    # 2. Relocate tree, delete original, verify M2 relocation succeeds
    reloc_tree = tmp_path / "reloc"
    shutil.copytree(orig_tree, reloc_tree)
    shutil.rmtree(orig_tree)
    par_reloc = verify_parity(
        sim.manifest_path,
        instances=8,
        cycles=32,
        seed=3,
        filelists_rel=[reloc_tree / "design.f"],
    )
    assert par_reloc.passed and par_reloc.rtl_provenance_verified

    # 3. Mutate a -y library file -> M2 provenance check MUST fail closed
    (reloc_tree / "lib_prims" / "leaf_xor.vs").write_text(
        "module leaf_xor (input logic [7:0] x, output logic [7:0] y); assign y = x ^ 8'hFF; endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="resolved RTL dependency graph has changed"):
        verify_parity(
            sim.manifest_path,
            instances=4,
            cycles=16,
            seed=3,
            filelists_rel=[reloc_tree / "design.f"],
        )


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
def test_w5_04_cli_inspect_y_and_libext(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _fl, top, lib1, lib2 = _create_multi_dir_rtl_tree(tmp_path / "cli_tree")
    rc = cli_main([
        "inspect",
        str(top),
        "--top",
        "top_lib_dut",
        "-I",
        str(tmp_path / "cli_tree" / "inc"),
        "-y",
        str(lib1),
        "-y",
        str(lib2),
        "--libext",
        "+libext+.sv+.vs",
        "--json",
    ])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulatable"] is True
    assert data["module"] == "top_lib_dut"


# ---------------------------------------------------------------------------
# W5-03: Top-Level Scalar Parameter Override (-G KEY=VAL / params={...})
# ---------------------------------------------------------------------------


def test_w5_03_param_normalization_and_non_scalar_hint() -> None:
    assert normalize_param_overrides({"W": 16, "EN": True, "MASK": "8'h5A", "MODE": "XOR"}) == (
        ("EN", "1"),
        ("MASK", "8'h5A"),
        ("MODE", '"XOR"'),
        ("W", "16"),
    )
    assert parse_cli_param_entry("WIDTH=32") == ("WIDTH", "32")
    assert parse_cli_param_entry('OP="ADD"') == ("OP", '"ADD"')

    # Non-scalar SV parameter type / struct hints
    for bad in ("logic [7:0]", "struct packed { logic a; }", "'{1, 2}", "pkg::my_t"):
        with pytest.raises(ValueError, match="RTLJ_PARAM_NON_SCALAR"):
            normalize_param_overrides({"T": bad})

    with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
        normalize_param_overrides({"123BAD": 1})


def _write_param_dut(path: Path) -> Path:
    path.write_text(
        """\
module param_alu #(
    parameter WIDTH = 8,
    parameter BIAS  = 1,
    parameter MODE  = "ADD"
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic [WIDTH-1:0] din,
    output logic [WIDTH-1:0] dout
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dout <= {WIDTH{1'b0}};
        end else begin
            if (MODE == "XOR")
                dout <= din ^ BIAS;
            else
                dout <= din + BIAS;
        end
    end
endmodule
""",
        encoding="utf-8",
    )
    return path


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
@pytest.mark.parametrize("frontend", ["yosys", pytest.param("slang", marks=pytest.mark.skipif(not HAS_SLANG, reason="yosys-slang not available"))])
def test_w5_03_inspect_and_bench_multi_config_parity(tmp_path: Path, frontend: str) -> None:
    dut = _write_param_dut(tmp_path / "param_alu.sv")

    rep8 = inspect_design(dut, top="param_alu", params={"WIDTH": 8, "BIAS": 3, "MODE": "ADD"}, frontend=frontend)
    rep16 = inspect_design(dut, top="param_alu", params={"WIDTH": 16, "BIAS": 0x55, "MODE": "XOR"}, frontend=frontend)
    assert rep8.simulatable and rep16.simulatable
    assert rep8.output_bits == 8
    assert rep16.output_bits == 16

    if not HAS_VERILATOR:
        pytest.skip("verilator not installed")

    @ref_model
    def ref_add8(din: u8) -> u8:
        return (din + u8(3)) & u8(0xFF)

    @ref_model
    def ref_xor16(din: u16) -> u16:
        return (din ^ u16(0x0055)) & u16(0xFFFF)

    tb8 = Bench(
        sources=[dut],
        top="param_alu",
        params={"WIDTH": 8, "BIAS": 3, "MODE": "ADD"},
        frontend=frontend,
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb8.compare(ref_add8, name="chk8", inputs={"din": "din"}, outputs="dout", align="fixed", latency=1)

    tb16 = Bench(
        sources=[dut],
        top="param_alu",
        params={"WIDTH": 16, "BIAS": 0x55, "MODE": "XOR"},
        frontend=frontend,
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb16.compare(ref_xor16, name="chk16", inputs={"din": "din"}, outputs="dout", align="fixed", latency=1)

    r8_cpu = tb8.run(instances=4, cycles=24, seed=5, backend="cpu", out_dir=tmp_path / f"b8_cpu_{frontend}")
    r16_cpu = tb16.run(instances=4, cycles=24, seed=5, backend="cpu", out_dir=tmp_path / f"b16_cpu_{frontend}")
    assert r8_cpu.passed, r8_cpu.first_fail
    assert r16_cpu.passed, r16_cpu.first_fail

    if HAS_GPU:
        r8_gpu = tb8.run(instances=16, cycles=24, seed=5, backend="gpu", out_dir=tmp_path / f"b8_gpu_{frontend}")
        r16_gpu = tb16.run(instances=16, cycles=24, seed=5, backend="gpu", out_dir=tmp_path / f"b16_gpu_{frontend}")
        assert r8_gpu.passed, r8_gpu.first_fail
        assert r16_gpu.passed, r16_gpu.first_fail


@pytest.mark.skipif(not (HAS_YOSYS and HAS_VERILATOR and HAS_GPU), reason="requires yosys + verilator + GPU")
def test_w5_03_compile_verify_parity_and_cache_isolation(tmp_path: Path) -> None:
    dut = _write_param_dut(tmp_path / "param_alu.sv")
    sim_a = rtljet_compile(
        dut,
        top="param_alu",
        params={"WIDTH": 8, "BIAS": 7, "MODE": "ADD"},
        out_dir=tmp_path / "out_a",
        mode="word",
        frontend="yosys",
        reset_port="rst_n",
        reset_active_low=True,
    )
    sim_b = rtljet_compile(
        dut,
        top="param_alu",
        params={"WIDTH": 16, "BIAS": 0x1234, "MODE": "XOR"},
        out_dir=tmp_path / "out_b",
        mode="word",
        frontend="yosys",
        reset_port="rst_n",
        reset_active_low=True,
    )
    ma = json.loads(sim_a.manifest_path.read_text(encoding="utf-8"))
    mb = json.loads(sim_b.manifest_path.read_text(encoding="utf-8"))
    assert ma["params"] == {"BIAS": "7", "MODE": '"ADD"', "WIDTH": "8"}
    assert mb["params"] == {"BIAS": "4660", "MODE": '"XOR"', "WIDTH": "16"}
    assert ma["effective_recipe"]["params"] == ma["params"]
    assert mb["effective_recipe"]["params"] == mb["params"]

    par_a = verify_parity(sim_a.manifest_path, instances=8, cycles=32, seed=11)
    par_b = verify_parity(sim_b.manifest_path, instances=8, cycles=32, seed=11)
    assert par_a.passed and par_a.rtl_provenance_verified
    assert par_b.passed and par_b.rtl_provenance_verified


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
def test_w5_03_cli_inspect_minus_g_and_type_param_hint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dut = _write_param_dut(tmp_path / "param_alu.sv")
    rc = cli_main([
        "inspect",
        str(dut),
        "--top",
        "param_alu",
        "-G",
        "WIDTH=12",
        "-G",
        "MODE=XOR",
        "--json",
    ])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["simulatable"] is True
    assert data["output_bits"] == 12

    if HAS_SLANG:
        type_dut = tmp_path / "type_dut.sv"
        type_dut.write_text(
            """\
module type_dut #(
    parameter type T = logic [7:0]
) (
    input  T a,
    output T y
);
    assign y = ~a;
endmodule
""",
            encoding="utf-8",
        )
        with pytest.raises(FrontendSynthesisError, match="RTLJ_PARAM_OVERRIDE_FAILED"):
            inspect_design(type_dut, top="type_dut", params={"T": 8}, frontend="slang")
        # Unknown/misspelled parameter key must also fail fast on slang (not silently ignored)
        with pytest.raises(FrontendSynthesisError, match="RTLJ_PARAM_OVERRIDE_FAILED"):
            inspect_design(dut, top="param_alu", params={"NOSUCH_PARAM": 1}, frontend="slang")


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
def test_w5_04_native_explicit_helper_and_duplicate_in_libdir(tmp_path: Path) -> None:
    """Regression for Sol Blocker #1: explicit helper preserved & explicit module not reloaded from -y."""
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    # Explicitly listed helper used ONLY by library-loaded child
    helper = tmp_path / "helper.sv"
    helper.write_text("module helper(input logic [7:0] x, output logic [7:0] y); assign y = x ^ 8'hAA; endmodule\n", encoding="utf-8")
    # Explicitly listed counter ALSO present in -y dir (must NOT be reloaded!)
    counter = lib_dir / "counter.sv"
    counter.write_text(
        "module counter(input logic clk, input logic rst_n, input logic [7:0] d, output logic [7:0] q); "
        "always_ff @(posedge clk) if (!rst_n) q <= 8'h00; else q <= d; endmodule\n",
        encoding="utf-8",
    )
    (lib_dir / "child.sv").write_text(
        "module child(input logic [7:0] x, output logic [7:0] y); helper u_h(.x(x), .y(y)); endmodule\n",
        encoding="utf-8",
    )
    top = tmp_path / "top_h.sv"
    top.write_text(
        "module top_h(input logic clk, input logic rst_n, input logic [7:0] din, output logic [7:0] dout); "
        "logic [7:0] w; child u_c(.x(din), .y(w)); counter u_cnt(.clk(clk), .rst_n(rst_n), .d(w), .q(dout)); endmodule\n",
        encoding="utf-8",
    )
    rep = inspect_design(
        [top, helper, counter],
        top="top_h",
        lib_dirs=[lib_dir],
        frontend="yosys",
    )
    assert rep.simulatable, rep.issues


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
@pytest.mark.parametrize("frontend", ["yosys", pytest.param("slang", marks=pytest.mark.skipif(not HAS_SLANG, reason="yosys-slang not available"))])
def test_w5_03_negative_integer_param_override(tmp_path: Path, frontend: str) -> None:
    """Regression for Sol Major #1: negative scalar integer parameter (-1) works across yosys, slang, and Verilator."""
    dut = _write_param_dut(tmp_path / "param_alu.sv")
    rep = inspect_design(dut, top="param_alu", params={"WIDTH": 8, "BIAS": -1, "MODE": "ADD"}, frontend=frontend)
    assert rep.simulatable, rep.issues
    if HAS_VERILATOR:
        @ref_model
        def ref_minus1(din: u8) -> u8:
            return (din + u8(0xFF)) & u8(0xFF)

        tb = Bench(
            sources=[dut],
            top="param_alu",
            params={"WIDTH": 8, "BIAS": -1, "MODE": "ADD"},
            frontend=frontend,
            reset_port="rst_n",
            reset_active_low=True,
            reset_cycles=2,
        )
        tb.compare(ref_minus1, name="chk_neg1", inputs={"din": "din"}, outputs="dout", align="fixed", latency=1)
        res = tb.run(instances=4, cycles=16, seed=2, backend="cpu", out_dir=tmp_path / f"neg1_{frontend}")
        assert res.passed, res.first_fail


