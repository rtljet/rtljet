"""Tests for R24 v1: Yosys `src`-based lowered-cell line coverage (GPU `word`) and Verilator `--coverage-line` (CPU)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtljet import Bench, InputConstraint, State, bfm, u1, u8
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.netlist import (
    CellInfo,
    Netlist,
    PortInfo,
    apply_clock_aliases,
    apply_reset_aliases,
    load_yosys_json,
)
from rtljet.frontend.yosys import find_yosys, synthesize_to_json
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_verilator
from rtljet.verify import LineCoverageReport
from rtljet.verify.line_coverage import (
    MAX_LINE_PROBES,
    build_line_coverage_report_from_bitmap,
    extract_line_probes,
    parse_verilator_coverage_dat,
    parse_yosys_src_locations,
)

HAS_YOSYS = find_yosys() is not None
HAS_VERILATOR = find_verilator() is not None
HAS_GPU = detect_gpu() is not None


# ---------------------------------------------------------------------------
# 1. Pure-Host Unit Tests
# ---------------------------------------------------------------------------


def test_cell_src_preserved_across_clock_and_reset_aliases() -> None:
    nl = Netlist(
        module_name="alias_dut",
        ports={
            "clk": PortInfo("clk", "input", [2]),
            "clk_g": PortInfo("clk_g", "input", [3]),
            "rst_n": PortInfo("rst_n", "input", [4]),
            "rst_aux_n": PortInfo("rst_aux_n", "input", [5]),
            "d": PortInfo("d", "input", [6]),
            "q": PortInfo("q", "output", [7]),
        },
        comb_cells=[
            CellInfo(
                name="$mux0",
                cell_type="$mux",
                parameters={"WIDTH": 1},
                connections={"A": [6], "B": ["0"], "S": [5], "Y": [8]},
                src="dut.sv:10.5-10.20",
            )
        ],
        dff_cells=[
            CellInfo(
                name="$dff0",
                cell_type="$sdff",
                parameters={"WIDTH": 1, "CLK_POLARITY": 1, "SRST_POLARITY": 0, "SRST_VALUE": 0},
                connections={"CLK": [3], "SRST": [5], "D": [8], "Q": [7]},
                src="dut.sv:12.5-15.8",
            )
        ],
        mem_cells=[],
    )
    apply_clock_aliases(nl, {"clk_g": "clk"}, clock_port="clk")
    apply_reset_aliases(nl, {"rst_aux_n": "rst_n"}, reset_port="rst_n")
    assert nl.comb_cells[0].src == "dut.sv:10.5-10.20"
    assert nl.dff_cells[0].src == "dut.sv:12.5-15.8"


def test_parse_yosys_src_locations_and_extract_probes(tmp_path: Path) -> None:
    rtl_dir = tmp_path / "rtl"
    work_dir = tmp_path / "work"
    rtl_dir.mkdir()
    work_dir.mkdir()
    dut = (rtl_dir / "dut.sv").resolve()
    dut.write_text("// dummy\n", encoding="utf-8")
    other = (tmp_path / "other_dut.sv").resolve()
    other.write_text("// other\n", encoding="utf-8")

    # Relative path resolved against synth_cwd (slang-style ../rtl/dut.sv)
    locs = parse_yosys_src_locations(
        "../rtl/dut.sv:12.3-14.5|<yosys>:1|dut.sv:99|../other_dut.sv:5",
        synth_cwd=work_dir,
        allowed_files={dut.as_posix(): dut.as_posix()},
    )
    assert len(locs) == 1
    assert locs[0].file == dut.as_posix()
    assert locs[0].line == 12

    # All supported cell kinds ($mux, $pmux, 6 conditional WORD_DFF_TYPES, plus unconditional $dff excluded)
    nl = Netlist(
        module_name="probe_dut",
        ports={},
        comb_cells=[
            CellInfo("m1", "$mux", {"WIDTH": 1}, {"S": [2], "A": [3], "B": [4], "Y": [5]}, src=f"{dut}:10"),
            CellInfo("pm1", "$pmux", {"WIDTH": 1, "S_WIDTH": 2}, {"S": [2, 3], "A": [4], "B": [5, 6], "Y": [7]}, src=f"{dut}:20"),
        ],
        dff_cells=[
            CellInfo("d0", "$dff", {"WIDTH": 1}, {"CLK": [1], "D": [2], "Q": [3]}, src=f"{dut}:30"),
            CellInfo("d1", "$dffe", {"WIDTH": 1, "EN_POLARITY": 1}, {"CLK": [1], "EN": [2], "D": [3], "Q": [4]}, src=f"{dut}:31"),
            CellInfo("d2", "$sdff", {"WIDTH": 1, "SRST_POLARITY": 0}, {"CLK": [1], "SRST": [2], "D": [3], "Q": [4]}, src=f"{dut}:32"),
            CellInfo("d3", "$adff", {"WIDTH": 1, "ARST_POLARITY": 0}, {"CLK": [1], "ARST": [2], "D": [3], "Q": [4]}, src=f"{dut}:33"),
            CellInfo("d4", "$sdffe", {"WIDTH": 1}, {"CLK": [1], "SRST": [2], "EN": [3], "D": [4], "Q": [5]}, src=f"{dut}:34"),
            CellInfo("d5", "$sdffce", {"WIDTH": 1}, {"CLK": [1], "SRST": [2], "EN": [3], "D": [4], "Q": [5]}, src=f"{dut}:35"),
            CellInfo("d6", "$adffe", {"WIDTH": 1}, {"CLK": [1], "ARST": [2], "EN": [3], "D": [4], "Q": [5]}, src=f"{dut}:36"),
        ],
        mem_cells=[],
    )
    probes = extract_line_probes(nl, synth_cwd=work_dir, allowed_files=[dut])
    # 2 ($mux) + 3 ($pmux) + 1 ($dffe) + 1 ($sdff) + 1 ($adff) + 2 ($sdffe) + 2 ($sdffce) + 2 ($adffe) = 14
    assert len(probes) == 14
    kinds = [p.kind for p in probes]
    assert kinds.count("mux_true") == 1
    assert kinds.count("mux_false") == 1
    assert kinds.count("pmux_arm") == 2
    assert kinds.count("pmux_default") == 1
    assert kinds.count("dff_en") == 4
    assert kinds.count("dff_rst") == 5

    # Bitmap aggregation: all 14 bits set -> 1.0
    rep_full = build_line_coverage_report_from_bitmap(probes, [(1 << 14) - 1])
    assert rep_full.coverage_rate == 1.0
    assert rep_full.covered_probes == 14
    assert rep_full.covered_lines == rep_full.total_lines == 8

    # Limit exceeded error
    many_muxes = [
        CellInfo(f"m{i}", "$mux", {"WIDTH": 1}, {"S": [2], "A": [3], "B": [4], "Y": [5]}, src=f"{dut}:{10 + i}")
        for i in range((MAX_LINE_PROBES // 2) + 1)
    ]
    nl_big = Netlist("big", {}, many_muxes, [], [])
    with pytest.raises(ValueError, match="RTLJ_LINE_COV_LIMIT_EXCEEDED"):
        extract_line_probes(nl_big, synth_cwd=work_dir, allowed_files=[dut])


def test_parse_verilator_coverage_dat_robust(tmp_path: Path) -> None:
    dut = (tmp_path / "my dut.sv").resolve()
    dut.write_text("// dummy\n", encoding="utf-8")
    ignored = (tmp_path / "ignored.sv").resolve()
    ignored.write_text("// ignored\n", encoding="utf-8")

    dat = tmp_path / "coverage.dat"
    # Out-of-order keys, S ranges, multi-instance OR merge, non-line record ignored, external file ignored
    dat.write_text(
        "\n".join([
            "# SystemC::Coverage-3",
            f"C '\x01l\x0210\x01f\x02{dut}\x01t\x02line\x01S\x0211-12' 0",
            f"C '\x01f\x02{dut}\x01t\x02line\x01l\x0220' 3",
            f"C '\x01f\x02{dut}\x01t\x02toggle\x01l\x0299' 5",
            f"C '\x01f\x02{ignored}\x01t\x02line\x01l\x025' 7",
            "# SystemC::Coverage-3",
            f"C '\x01f\x02{dut}\x01l\x0210\x01t\x02line\x01S\x0211-12' 2",
            f"C '\x01f\x02{dut}\x01l\x0230\x01t\x02line' 0",
        ]) + "\n",
        encoding="utf-8",
    )
    rep = parse_verilator_coverage_dat(dat, allowed_files=[dut])
    assert rep.source_kind == "verilator_line"
    assert rep.total_lines == 5  # lines 10, 11, 12, 20, 30
    assert rep.covered_lines == 4  # 10, 11, 12, 20 covered; 30 uncovered
    assert rep.per_file[dut.as_posix()] == {10: True, 11: True, 12: True, 20: True, 30: False}
    assert "30" in rep.format_report()
    assert rep.to_dict()["per_file"][dut.as_posix()]["30"] is False

    # Regression for Sol Major #7: percent-escaped filename (Verilator encodes '%' as '%25')
    pct_dut = (tmp_path / "a%b.sv").resolve()
    pct_dut.write_text("// pct\n", encoding="utf-8")
    pct_dat = tmp_path / "pct.dat"
    pct_dat.write_text(
        "# SystemC::Coverage-3\n"
        f"C '\x01f\x02{str(pct_dut).replace('%', '%25')}\x01l\x027\x01t\x02line' 1\n",
        encoding="utf-8",
    )
    rep_pct = parse_verilator_coverage_dat(pct_dat, allowed_files=[pct_dut])
    assert rep_pct.total_lines == 1 and rep_pct.covered_lines == 1

    # Regression for Sol Minor #1: format_report prints line % for lines and probe % for probes
    mixed_rep = LineCoverageReport(
        total_lines=1,
        covered_lines=0,
        coverage_rate=0.5,
        per_file={dut.as_posix(): {10: False}},
        total_probes=2,
        covered_probes=1,
        source_kind="yosys_src_probes",
    )
    txt = mixed_rep.format_report()
    assert "0/1 lines (0.0%)" in txt
    assert "[probes: 1/2 (50.0%)]" in txt

    bad = tmp_path / "bad.dat"
    bad.write_text("not a coverage file\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_LINE_COV_DAT_MALFORMED"):
        parse_verilator_coverage_dat(bad, allowed_files=[dut])


def _write_branch_dut(path: Path) -> Path:
    path.write_text(
        """\
module branch_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       sel,
    input  logic [7:0] a,
    output logic [7:0] y
);
    logic [7:0] next_y;
    always_comb begin
        if (sel)
            next_y = a ^ 8'h55;
        else
            next_y = a + 8'h01;
    end
    always_ff @(posedge clk) begin
        if (!rst_n)
            y <= 8'h00;
        else
            y <= next_y;
    end
endmodule
""",
        encoding="utf-8",
    )
    return path


@pytest.mark.skipif(not HAS_YOSYS, reason="yosys not installed")
def test_line_coverage_unsupported_modes_and_zero_regression(tmp_path: Path) -> None:
    dut = _write_branch_dut(tmp_path / "branch_dut.sv")
    nl_json = synthesize_to_json([dut], "branch_dut", tmp_path / "branch_dut.json", mode="word")
    nl = load_yosys_json(nl_json, top="branch_dut")

    # Zero-regression: emit_word_ir with default line_probes=() matches explicit empty tuple byte-for-byte
    tb_off = Bench(sources=[dut], top="branch_dut", reset_port="rst_n", reset_active_low=True)
    ir_a = emit_word_ir(nl, reset_port="rst_n", reset_active_low=True, verification_ir=tb_off.lower()).llvm_ir
    ir_b = emit_word_ir(nl, reset_port="rst_n", reset_active_low=True, verification_ir=tb_off.lower(), line_probes=()).llvm_ir
    assert ir_a == ir_b

    # Unsupported modes fail fast with RTLJ_LINE_COV_UNSUPPORTED_MODE
    for bad_mode in ("bitsliced", "warp-kway"):
        tb_bad = Bench(sources=[dut], top="branch_dut", mode=bad_mode, enable_line_coverage=True)
        with pytest.raises(ValueError, match="RTLJ_LINE_COV_UNSUPPORTED_MODE"):
            tb_bad._resolve_backend(tb_bad.lower(), recommended_mode=bad_mode, netlist=nl)

    if HAS_GPU:
        tb_json = Bench(sources=[nl_json], top="branch_dut", enable_line_coverage=True)
        with pytest.raises(ValueError, match="RTLJ_LINE_COV_UNSUPPORTED_MODE"):
            tb_json.compile(backend="gpu", out_dir=tmp_path / "bad_json")


# ---------------------------------------------------------------------------
# 2. GPU `word` & CPU `Verilator --coverage-line` Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (HAS_YOSYS and HAS_GPU), reason="requires yosys + GPU")
def test_gpu_word_line_coverage_pure_and_mixed(tmp_path: Path) -> None:
    dut = _write_branch_dut(tmp_path / "branch_dut.sv")

    # Restricted stimulus: sel forced to 0 (never takes sel==1 branch), mid_reset_prob=0.25 so dff_rst reachable
    tb_part = Bench(
        sources=[dut],
        top="branch_dut",
        mode="word",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        mid_reset_prob=0.25,
        input_constraints={"sel": InputConstraint(kind="enum", values=(0,))},
        enable_line_coverage=True,
    )
    res_part = tb_part.run(instances=32, cycles=32, seed=1, backend="gpu", out_dir=tmp_path / "gpu_part")
    assert res_part.passed
    assert isinstance(res_part.line_coverage, LineCoverageReport)
    assert res_part.line_coverage.source_kind == "yosys_src_probes"
    assert res_part.line_coverage.total_probes > 0
    assert 0 < res_part.line_coverage.covered_probes < res_part.line_coverage.total_probes
    assert 0.0 < res_part.line_coverage.coverage_rate < 1.0

    # Full stimulus + mixed coverpoint (tests 3-section d_cov buffer with witness 0xFFFFFFFF + line bitmap)
    tb_full = Bench(
        sources=[dut],
        top="branch_dut",
        mode="word",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        mid_reset_prob=0.25,
        enable_line_coverage=True,
    )
    tb_full.cover("sel_cov", "sel", bins={"zero": 0, "one": 1})
    res_full = tb_full.run(instances=64, cycles=64, seed=2, backend="gpu", out_dir=tmp_path / "gpu_full")
    assert res_full.passed
    assert res_full.line_coverage is not None
    assert res_full.line_coverage.covered_probes == res_full.line_coverage.total_probes
    assert res_full.line_coverage.coverage_rate == 1.0
    assert res_full.coverage["sel_cov"]["zero"] > 0
    assert res_full.coverage["sel_cov"]["one"] > 0

    # Regression for Sol Minor #2: export_gpu_tape() works with enable_line_coverage=True (3-section d_cov)
    from rtljet.repro.tape import export_gpu_tape

    tape_p = tmp_path / "lcov.tape"
    hdr = export_gpu_tape(res_full.manifest_path, instance_id=0, seed=2, cycles=8, tape_out=tape_p)
    assert tape_p.is_file() and hdr.cycles == 8


@pytest.mark.skipif(not (HAS_YOSYS and HAS_VERILATOR), reason="requires yosys + verilator")
def test_cpu_verilator_line_coverage_multi_instance_merge_and_reset_exclusion(tmp_path: Path) -> None:
    dut = _write_branch_dut(tmp_path / "branch_dut.sv")

    class SplitBranchState(State):
        cnt: u8 = 0

    @bfm(name="SplitBranchDrv")
    class SplitBranchDrv:
        state: SplitBranchState
        drive_ports = {"sel": (u1, 0), "a": (u8, 1)}
        observe_ports = {}
        runtime_params = 1

        def drive(self, st: SplitBranchState, out) -> None:
            out.sel = u1(0)
            out.a = st.cnt

        def step(self, st: SplitBranchState, bus, rng, params) -> None:
            st.cnt = u8(params[0] & 0xFF)

    # 1. Restricted stimulus (sel == 0 only)
    tb_zero = Bench(
        sources=[dut],
        top="branch_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        input_constraints={"sel": InputConstraint(kind="enum", values=(0,))},
        enable_line_coverage=True,
    )
    res_zero = tb_zero.run(instances=2, cycles=16, seed=1, backend="cpu", out_dir=tmp_path / "cpu_zero")
    assert res_zero.passed
    assert res_zero.line_coverage is not None
    assert res_zero.line_coverage.source_kind == "verilator_line"
    assert 0 < res_zero.line_coverage.covered_lines < res_zero.line_coverage.total_lines

    # 2. Full stimulus across 4 instances (tests multi-instance merge without UAF & reset exclusion)
    tb_all = Bench(
        sources=[dut],
        top="branch_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        enable_line_coverage=True,
    )
    res_all = tb_all.run(instances=4, cycles=32, seed=3, backend="cpu", out_dir=tmp_path / "cpu_all")
    assert res_all.passed
    assert res_all.line_coverage is not None
    assert res_all.line_coverage.covered_lines > res_zero.line_coverage.covered_lines

    # 3. Coexistence of runtime_params (argv[10]) and cov_dat_path (argv[11])
    tb_rp = Bench(
        sources=[dut],
        top="branch_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        enable_line_coverage=True,
    )
    tb_rp.attach(SplitBranchDrv, name="drv", ports={"sel": "sel", "a": "a"})
    res_rp = tb_rp.run(
        instances=2,
        cycles=12,
        seed=1,
        backend="cpu",
        runtime_params={"drv": [7]},
        out_dir=tmp_path / "cpu_rp",
    )
    assert res_rp.passed
    assert res_rp.line_coverage is not None
    assert res_rp.line_coverage.total_lines > 0
