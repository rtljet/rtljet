"""Unit & integration tests for `rtljet info`, `InspectReport` fields, and diagnostic hints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtljet.cli import main as cli_main
from rtljet.frontend.inspect import inspect_design, inspect_netlist
from rtljet.frontend.netlist import CellInfo, Netlist, PortInfo
from rtljet.frontend.yosys import (
    FrontendSynthesisError,
    SlangPluginInfo,
    clear_slang_discovery_cache,
    discover_yosys_slang,
    synthesize_design,
    synthesize_to_json,
)

_HAS_SLANG = discover_yosys_slang().available


# ---------------------------------------------------------------------------
# 1. `rtljet info` Toolchain & yosys-slang Reporting
# ---------------------------------------------------------------------------


def test_rtljet_info_reports_builtin_slang_and_versions(capsys: pytest.CaptureFixture[str]) -> None:
    if not _HAS_SLANG:
        pytest.skip("requires Yosys with built-in read_slang")
    rc = cli_main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "yosys" in out
    assert "yosys-slang" in out
    assert "built-in" in out and "ready" in out
    assert "verilator" in out


def test_rtljet_info_legacy_system_yosys_reports_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import os
    import stat
    import subprocess
    import sys

    sys_yosys = Path("/usr/bin/yosys")
    use_real_sys = False
    if sys_yosys.is_file():
        chk = subprocess.run([str(sys_yosys), "-p", "slang_version"], capture_output=True, text=True)
        use_real_sys = chk.returncode != 0

    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)
    if use_real_sys:
        monkeypatch.setenv("RTLJET_YOSYS", str(sys_yosys))
        expected_path = str(sys_yosys)
    else:
        helper_py = tmp_path / "_mock_legacy_yosys.py"
        helper_py.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "if '-V' in args:\n"
            "    print('Yosys 0.33 (legacy mock)')\n"
            "    raise SystemExit(0)\n"
            "blob = ' '.join(args)\n"
            "for i, a in enumerate(args):\n"
            "    if a == '-c' and i + 1 < len(args):\n"
            "        try:\n"
            "            blob += '\\n' + Path(args[i + 1]).read_text(encoding='utf-8', errors='ignore')\n"
            "        except OSError:\n"
            "            pass\n"
            "if 'plugin -i' in blob:\n"
            "    sys.stderr.write(\"ERROR: Can't load module `slang': slang.so: cannot open shared object file: No such file or directory\\n\")\n"
            "    raise SystemExit(1)\n"
            "sys.stderr.write('ERROR: No such command: slang_version.\\n')\n"
            "raise SystemExit(1)\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            fake_yosys = tmp_path / "legacy_yosys.cmd"
            fake_yosys.write_text(f'@echo off\r\n"{sys.executable}" "{helper_py}" %*\r\n', encoding="utf-8")
        else:
            fake_yosys = tmp_path / "legacy_yosys.sh"
            fake_yosys.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper_py}" "$@"\n', encoding="utf-8")
            fake_yosys.chmod(fake_yosys.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("RTLJET_YOSYS", str(fake_yosys))
        expected_path = str(fake_yosys)

    clear_slang_discovery_cache()
    try:
        rc = cli_main(["info"])
        assert rc == 0
        out = capsys.readouterr().out
        assert expected_path in out
        slang_line = next((ln for ln in out.splitlines() if "yosys-slang" in ln), "")
        assert "not found" in slang_line and "toolchain install" in slang_line
    finally:
        clear_slang_discovery_cache()


def test_rtljet_info_external_plugin_display(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import rtljet.cli as cli_mod

    fake_info = SlangPluginInfo(
        available=True,
        builtin=False,
        load_arg="/opt/custom/plugins/slang.so",
        yosys_version="Yosys 0.52",
        slang_version="slang 12.0.0",
        plugin_path=Path("/opt/custom/plugins/slang.so"),
        error=None,
    )
    monkeypatch.setattr(cli_mod, "find_yosys", lambda: "/usr/bin/yosys")
    monkeypatch.setattr(cli_mod, "get_yosys_version", lambda _exe: "Yosys 0.52")
    monkeypatch.setattr(cli_mod, "discover_yosys_slang", lambda yosys_bin=None: fake_info)
    rc = cli_main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "/opt/custom/plugins/slang.so (slang 12.0.0, ready)" in out


# ---------------------------------------------------------------------------
# 2. InspectReport New Fields (`frontend_used`, `slang_version`, `filelists`, `hints`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_SLANG, reason="requires Yosys with built-in read_slang")
def test_inspect_report_slang_filelist_and_prebuilt_json_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sv = tmp_path / "clean_sv.sv"
    sv.write_text(
        "package p_insp; typedef struct packed { logic [7:0] v; } s_t; endpackage\n"
        "module clean_sv import p_insp::*; (input logic clk, input logic rst_n, input s_t d, output logic [7:0] q);\n"
        "  always_ff @(posedge clk) if (!rst_n) q <= 8'h00; else q <= d.v;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    fl = tmp_path / "design.f"
    fl.write_text("clean_sv.sv\n", encoding="utf-8")

    rep = inspect_design(filelists_rel=[fl], top="clean_sv", frontend="slang")
    assert rep.simulatable is True
    assert rep.frontend_used == "slang"
    assert rep.slang_version is not None and len(rep.slang_version) > 0
    assert rep.filelists == (str(fl.resolve()),)
    d = rep.to_dict()
    assert d["frontend_used"] == "slang"
    assert d["slang_version"] == rep.slang_version
    assert d["filelists"] == [str(fl.resolve())]
    assert isinstance(d["hints"], list)
    txt = rep.format_text()
    assert "frontend:   slang" in txt
    assert "filelists=1" in txt

    # CLI --json output includes all new InspectReport fields
    rc = cli_main(["inspect", "-F", str(fl), "--top", "clean_sv", "--frontend", "slang", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["frontend_used"] == "slang"
    assert parsed["filelists"] == [str(fl.resolve())]
    assert "hints" in parsed

    # Prebuilt JSON path reports frontend_used="prebuilt_json" and slang_version=None
    jpath = tmp_path / "clean_sv.json"
    synthesize_to_json([sv], "clean_sv", jpath, mode="word", frontend="slang")
    rep_j = inspect_design([jpath], top="clean_sv")
    assert rep_j.frontend_used == "prebuilt_json"
    assert rep_j.slang_version is None
    assert rep_j.filelists == ()


# ---------------------------------------------------------------------------
# 3. Clock & Reset Topology Hints (Scalar Primary Inputs vs Internal / Mixed Polarity)
# ---------------------------------------------------------------------------


def test_inspect_hints_multi_scalar_clocks_vs_internal_gated_clock(tmp_path: Path) -> None:
    # A) Two scalar primary-input clocks -> MUST suggest --clock + --clock-alias (and mention async CDC --top)
    sv_multi = tmp_path / "multi_clk.sv"
    sv_multi.write_text(
        "module multi_clk(\n"
        "  input logic clk_a, input logic clk_b, input logic rst_n,\n"
        "  input logic [7:0] d, output logic [7:0] qa, output logic [7:0] qb\n"
        ");\n"
        "  always_ff @(posedge clk_a) if (!rst_n) qa <= 8'h0; else qa <= d;\n"
        "  always_ff @(posedge clk_b) if (!rst_n) qb <= 8'h0; else qb <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_m = inspect_design([sv_multi], top="multi_clk")
    assert rep_m.simulatable is False
    assert any("--clock-alias" in h and "--top" in h for h in rep_m.hints)
    assert "[HINT]" in rep_m.format_text()

    # B) Internal gated / generated clock -> independent internal clock diagnostic, NEVER recommend --clock-alias!
    sv_gated = tmp_path / "gated_clk.sv"
    sv_gated.write_text(
        "module gated_clk(\n"
        "  input logic clk, input logic en, input logic rst_n,\n"
        "  input logic [7:0] d, output logic [7:0] q\n"
        ");\n"
        "  logic gclk;\n"
        "  assign gclk = clk & en;\n"
        "  always_ff @(posedge gclk) if (!rst_n) q <= 8'h0; else q <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_g = inspect_design([sv_gated], top="gated_clk")
    assert rep_g.simulatable is False
    assert any("Internal/generated" in h and "cannot use --clock-alias" in h for h in rep_g.hints)
    assert not any("pass '--clock " in h for h in rep_g.hints)


def test_inspect_hints_multi_reset_same_polarity_vs_mixed_vs_internal(tmp_path: Path) -> None:
    # A) Same-polarity scalar primary-input resets -> suggest --reset + --reset-alias
    sv_same = tmp_path / "same_rst.sv"
    sv_same.write_text(
        "module same_rst(\n"
        "  input logic clk, input logic rst_a_n, input logic rst_b_n,\n"
        "  input logic [7:0] d, output logic [7:0] qa, output logic [7:0] qb\n"
        ");\n"
        "  always_ff @(posedge clk) if (!rst_a_n) qa <= 8'h0; else qa <= d;\n"
        "  always_ff @(posedge clk) if (!rst_b_n) qb <= 8'h0; else qb <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_same = inspect_design([sv_same], top="same_rst")
    assert any("--reset-alias" in h and "active-low" in h for h in rep_same.hints)

    # B) Mixed-polarity primary-input resets -> independent hint, MUST NOT suggest --reset-alias merge!
    sv_mix = tmp_path / "mix_rst.sv"
    sv_mix.write_text(
        "module mix_rst(\n"
        "  input logic clk, input logic rst_n, input logic rst_p,\n"
        "  input logic [7:0] d, output logic [7:0] qa, output logic [7:0] qb\n"
        ");\n"
        "  always_ff @(posedge clk) if (!rst_n) qa <= 8'h0; else qa <= d;\n"
        "  always_ff @(posedge clk) if (rst_p)  qb <= 8'h0; else qb <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_mix = inspect_design([sv_mix], top="mix_rst")
    assert any("mixed/conflicting polarities" in h for h in rep_mix.hints)
    assert not any("pass '--reset " in h for h in rep_mix.hints)

    # C) Internal async reset -> independent internal reset hint, NEVER suggest --reset-alias merge!
    sv_int = tmp_path / "int_rst.sv"
    sv_int.write_text(
        "module int_rst(\n"
        "  input logic clk, input logic r0, input logic r1,\n"
        "  input logic [7:0] d, output logic [7:0] q\n"
        ");\n"
        "  logic arst;\n"
        "  assign arst = r0 & r1;\n"
        "  always_ff @(posedge clk or posedge arst) if (arst) q <= 8'h0; else q <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_int = inspect_design([sv_int], top="int_rst")
    assert rep_int.simulatable is False
    assert any("Internal/generated or non-scalar reset" in h for h in rep_int.hints)
    assert not any("pass '--reset " in h for h in rep_int.hints)


# ---------------------------------------------------------------------------
# 4. Blackbox, Latch, inout, $anyconst/$anyseq, $mem_v2 Boundary Hints
# ---------------------------------------------------------------------------


def test_inspect_hints_blackbox_latch_inout_anyconst_and_mem_v2(tmp_path: Path) -> None:
    # Synthetic Netlist tests for clean deterministic coverage of blackbox / inout / $anyconst / latch / $mem_v2
    nl_bb = Netlist(
        module_name="top_bb",
        ports={
            "clk": PortInfo("clk", "input", [2], False),
            "io_pad": PortInfo("io_pad", "inout", [3], False),
            "y": PortInfo("y", "output", [4], False),
        },
        comb_cells=[
            CellInfo("u_sram", "vendor_sram_macro", {}, {"Y": [4]}),
            CellInfo("$dlatch", "$dlatch", {}, {"D": [2], "EN": [2], "Q": [5]}),
            CellInfo("$any", "$anyconst", {}, {"Y": [6]}),
        ],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "$mem",
                "$mem_v2",
                {"WIDTH": 64, "WR_PORTS": 2, "RD_PORTS": 1, "ABITS": 4, "SIZE": 16},
                {"WR_CLK": [2, 2], "RD_CLK": [2]},
            )
        ],
    )
    rep = inspect_netlist(nl_bb)
    assert rep.simulatable is False
    joined = "\n".join(rep.hints)
    assert "Blackbox/undefined submodule" in joined and "vendor_sram_macro" in joined
    assert "Inferred latch" in joined
    assert "Bidirectional inout" in joined and "io_pad" in joined
    assert "$anyconst" in joined
    assert "$mem_v2 boundary exceeded" in joined and "WIDTH=64>32" in joined and "WR_PORTS=2>1" in joined


# ---------------------------------------------------------------------------
# 5. Strict SV-2012+ Error Classification & Shell Script Syntax Gate
# ---------------------------------------------------------------------------


def test_strict_sv2012_error_classification_and_install_script_syntax(tmp_path: Path) -> None:
    # 1) Plain Verilog typo with comment mentioning 'package' MUST NOT trigger RTLJ_FRONTEND_SV_NEEDS_SLANG
    plain_bad = tmp_path / "plain_typo.v"
    plain_bad.write_text(
        "// comment mentioning package and interface and typedef struct\n"
        "module plain_typo(input clk, output reg y);\n"
        "  always @(posedge clk) y <= ???;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(FrontendSynthesisError) as exc_plain:
        synthesize_design([plain_bad], "plain_typo", tmp_path / "o1", frontend="yosys")
    assert exc_plain.value.code not in ("RTLJ_FRONTEND_SV_NEEDS_SLANG", "RTLJ_FRONTEND_SLANG_NOT_INSTALLED")

    # 2) Genuine SV-2012 package + typedef struct on native yosys -> SV_NEEDS_SLANG (or NOT_INSTALLED)
    sv2012 = tmp_path / "sv2012_pkg.sv"
    sv2012.write_text(
        "package my_pkg;\n"
        "  typedef struct packed { logic [7:0] a; } pkt_t;\n"
        "endpackage\n"
        "module sv2012_pkg import my_pkg::*; (input logic clk, input pkt_t p, output logic [7:0] y);\n"
        "  always_ff @(posedge clk) y <= p.a;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(FrontendSynthesisError) as exc_sv:
        synthesize_design([sv2012], "sv2012_pkg", tmp_path / "o2", frontend="yosys")
    expected_code = "RTLJ_FRONTEND_SV_NEEDS_SLANG" if _HAS_SLANG else "RTLJ_FRONTEND_SLANG_NOT_INSTALLED"
    assert exc_sv.value.code == expected_code


# ---------------------------------------------------------------------------
# 6. Clock/Reset Edge-Case Regressions: Negedge Clock, Sole Internal Sync Reset,
#    Single-Net Conflicting Reset Polarity, Async-Read RAM False Clock,
#    Negedge/RD_ARST RAM, Missing Submodule Synthesis Hint
# ---------------------------------------------------------------------------


def test_inspect_negedge_clock_reset_conflicts_and_mem_v2_hints(tmp_path: Path) -> None:
    # 1) Multi scalar clocks where one is negedge -> MUST suppress --clock-alias and emit negedge hint!
    sv_neg = tmp_path / "neg_multi_clk.sv"
    sv_neg.write_text(
        "module neg_multi_clk(\n"
        "  input logic clk_a, input logic clk_b, input logic rst_n,\n"
        "  input logic [7:0] d, output logic [7:0] qa, output logic [7:0] qb\n"
        ");\n"
        "  always_ff @(posedge clk_a) if (!rst_n) qa <= 8'h0; else qa <= d;\n"
        "  always_ff @(negedge clk_b) if (!rst_n) qb <= 8'h0; else qb <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_neg = inspect_design([sv_neg], top="neg_multi_clk")
    assert rep_neg.simulatable is False
    assert any("Negative-edge clocked" in h for h in rep_neg.hints)
    assert not any("pass '--clock " in h for h in rep_neg.hints)

    # 2) Legal internal synchronous reset (e.g. `if (r0 & r1) q <= 0;`) MUST NOT emit a false
    #    internal-reset alarm (only internally-driven ASYNC reset ARST is illegal in RTLJet).
    sv_sync_int = tmp_path / "sole_int_sync_rst.sv"
    sv_sync_int.write_text(
        "module sole_int_sync_rst(\n"
        "  input logic clk, input logic r0, input logic r1,\n"
        "  input logic [7:0] d, output logic [7:0] q\n"
        ");\n"
        "  logic srst;\n"
        "  assign srst = r0 & r1;\n"
        "  always_ff @(posedge clk) if (srst) q <= 8'h0; else q <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_sr = inspect_design([sv_sync_int], top="sole_int_sync_rst")
    assert rep_sr.simulatable is True
    assert not any("Internal/generated or non-scalar reset" in h for h in rep_sr.hints)
    assert not any("pass '--reset " in h for h in rep_sr.hints)

    # 3) Single primary-input reset used with conflicting polarities -> MUST emit polarity conflict hint!
    sv_conf = tmp_path / "single_rst_conflict.sv"
    sv_conf.write_text(
        "module single_rst_conflict(\n"
        "  input logic clk, input logic rst, input logic [7:0] d,\n"
        "  output logic [7:0] qa, output logic [7:0] qb\n"
        ");\n"
        "  always_ff @(posedge clk or posedge rst) if (rst) qa <= 8'h0; else qa <= d;\n"
        "  always_ff @(posedge clk or negedge rst) if (!rst) qb <= 8'h0; else qb <= d;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_conf = inspect_design([sv_conf], top="single_rst_conflict")
    assert rep_conf.simulatable is False
    assert any("conflicting polarities on the same net" in h for h in rep_conf.hints)

    # 4) Async-read RAM (with RD_CLK_ENABLE="0" and RD_CLK_POLARITY="0") MUST NOT emit false
    #    `const(0)` internal clock OR false `negedge-read-clock` hint; negedge write & RD_ARST emit $mem_v2 hint
    nl_mem = Netlist(
        module_name="ram_edge_cases",
        ports={
            "clk": PortInfo("clk", "input", [2], False),
            "rst": PortInfo("rst", "input", [3], False),
        },
        comb_cells=[],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "$ram_async_rd",
                "$mem_v2",
                {
                    "WIDTH": 8, "WR_PORTS": 1, "RD_PORTS": 1, "ABITS": 4, "SIZE": 16,
                    "WR_CLK_ENABLE": "1", "WR_CLK_POLARITY": "0",
                    "RD_CLK_ENABLE": "0", "RD_CLK_POLARITY": "0",
                },
                {"WR_CLK": [2], "RD_CLK": ["0"], "RD_ARST": [3]},
            )
        ],
    )
    rep_mem = inspect_netlist(nl_mem)
    assert rep_mem.simulatable is False
    joined = "\n".join(rep_mem.hints)
    assert "const(0)" not in joined
    assert "negedge-read-clock" not in joined
    assert "negedge-write-clock" in joined
    assert "async-read" in joined
    assert "async-read-reset" in joined

    # 4b) Unsupported gate-level negedge DFF ($_DFF_NP0_ placed in comb_cells) suppresses --clock-alias
    nl_gate_neg = Netlist(
        module_name="gate_neg_multi",
        ports={
            "clk_a": PortInfo("clk_a", "input", [2], False),
            "clk_b": PortInfo("clk_b", "input", [3], False),
            "rst": PortInfo("rst", "input", [4], False),
            "d": PortInfo("d", "input", [5], False),
            "qa": PortInfo("qa", "output", [6], False),
            "qb": PortInfo("qb", "output", [7], False),
        },
        comb_cells=[
            CellInfo("$neg_ff", "$_DFF_NP0_", {}, {"C": [3], "R": [4], "D": [5], "Q": [7]}),
        ],
        dff_cells=[
            CellInfo("$pos_ff", "$_DFF_P_", {}, {"C": [2], "D": [5], "Q": [6]}),
        ],
        mem_cells=[],
    )
    rep_gn = inspect_netlist(nl_gate_neg)
    assert rep_gn.simulatable is False
    assert any("Negative-edge clocked" in h for h in rep_gn.hints)
    assert not any("pass '--clock " in h for h in rep_gn.hints)

    # 5) Omitted submodule source in native synthesis attaches actionable filelist hint
    sv_missing = tmp_path / "missing_sub.sv"
    sv_missing.write_text(
        "module missing_sub(input logic clk, input logic [7:0] a, output logic [7:0] y);\n"
        "  nonexistent_child u0(.a(a), .y(y));\n"
        "endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(FrontendSynthesisError) as exc_miss:
        inspect_design([sv_missing], top="missing_sub", frontend="yosys")
    assert exc_miss.value.hint is not None and "-f/-F filelist" in exc_miss.value.hint

    # 6) Active-low primary-input reset inverted into $mem_v2 RD_SRST and compound internal RD_SRST
    #    are both legal synchronous resets and MUST NOT emit false internal reset hints,
    #    while internal RD_ARST MUST emit the internal reset hint.
    sv_mem_al = tmp_path / "mem_active_low_rst.sv"
    sv_mem_al.write_text(
        "module mem_active_low_rst(\n"
        "  input logic clk, input logic rst_n, input logic we,\n"
        "  input logic [3:0] addr, input logic [15:0] wdata, output logic [15:0] rdata\n"
        ");\n"
        "  logic [15:0] mem [0:15];\n"
        "  always_ff @(posedge clk) if (we) mem[addr] <= wdata;\n"
        "  always_ff @(posedge clk) if (!rst_n) rdata <= 16'h0; else rdata <= mem[addr];\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_mem_al = inspect_design([sv_mem_al], top="mem_active_low_rst", frontend="yosys")
    assert rep_mem_al.simulatable is True
    assert rep_mem_al.mem_cells == 1
    assert not any("Internal/generated or non-scalar reset" in h for h in rep_mem_al.hints)

    nl_mem_int_srst = Netlist(
        module_name="mem_compound_srst",
        ports={
            "clk": PortInfo("clk", "input", [2], False),
            "rst_n": PortInfo("rst_n", "input", [3], False),
            "sw_clr": PortInfo("sw_clr", "input", [4], False),
        },
        comb_cells=[
            CellInfo("$or_rst", "$logic_or", {}, {"A": [3], "B": [4], "Y": [10]}),
        ],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "$ram_int_srst",
                "$mem_v2",
                {
                    "WIDTH": 8, "WR_PORTS": 1, "RD_PORTS": 1, "ABITS": 4, "SIZE": 16,
                    "WR_CLK_ENABLE": "1", "WR_CLK_POLARITY": "1",
                    "RD_CLK_ENABLE": "1", "RD_CLK_POLARITY": "1",
                },
                {"WR_CLK": [2], "RD_CLK": [2], "RD_SRST": [10]},
            )
        ],
    )
    rep_mem_srst = inspect_netlist(nl_mem_int_srst)
    assert rep_mem_srst.simulatable is True
    assert not any("Internal/generated or non-scalar reset" in h for h in rep_mem_srst.hints)

    nl_mem_int_arst = Netlist(
        module_name="mem_compound_arst",
        ports={
            "clk": PortInfo("clk", "input", [2], False),
            "rst_n": PortInfo("rst_n", "input", [3], False),
            "sw_clr": PortInfo("sw_clr", "input", [4], False),
        },
        comb_cells=[
            CellInfo("$or_rst", "$logic_or", {}, {"A": [3], "B": [4], "Y": [10]}),
        ],
        dff_cells=[],
        mem_cells=[
            CellInfo(
                "$ram_int_arst",
                "$mem_v2",
                {
                    "WIDTH": 8, "WR_PORTS": 1, "RD_PORTS": 1, "ABITS": 4, "SIZE": 16,
                    "WR_CLK_ENABLE": "1", "WR_CLK_POLARITY": "1",
                    "RD_CLK_ENABLE": "1", "RD_CLK_POLARITY": "1",
                },
                {"WR_CLK": [2], "RD_CLK": [2], "RD_ARST": [10]},
            )
        ],
    )
    rep_mem_arst = inspect_netlist(nl_mem_int_arst)
    assert rep_mem_arst.simulatable is False
    assert any("Internal/generated or non-scalar reset" in h for h in rep_mem_arst.hints)


# ---------------------------------------------------------------------------
# 7. W5-05-quickwins: Selective Small-Array memory_map, Vacuous Warning,
#    Auto-Frontend $readmemh Fallback, and Structured JSON CLI Error
# ---------------------------------------------------------------------------


def test_w5_05_quickwins_small_mem_map_vacuous_and_json_err(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1) Tiny unsupported register array (4x64b = 256b <= 1024b, WR_PORTS=2, WIDTH=64, async-read)
    #    is selectively mapped to DFFs and becomes cleanly simulatable.
    sv_tiny = tmp_path / "tiny_multi_wr_wide.sv"
    sv_tiny.write_text(
        "module tiny_multi_wr_wide(\n"
        "  input logic clk, input logic we0, input logic we1,\n"
        "  input logic [1:0] wa0, input logic [1:0] wa1,\n"
        "  input logic [63:0] wd0, input logic [63:0] wd1,\n"
        "  input logic [1:0] ra, output logic [63:0] rd\n"
        ");\n"
        "  logic [63:0] arr [0:3];\n"
        "  always_ff @(posedge clk) begin\n"
        "    if (we0) arr[wa0] <= wd0;\n"
        "    if (we1) arr[wa1] <= wd1;\n"
        "  end\n"
        "  assign rd = arr[ra];\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_tiny = inspect_design([sv_tiny], top="tiny_multi_wr_wide", frontend="yosys")
    assert rep_tiny.simulatable is True, rep_tiny.issues
    assert rep_tiny.mem_cells == 0
    assert rep_tiny.ff_bits >= 256

    # 2) Large unsupported array (64x32b = 2048b > 1024b, async-read) stays $mem_v2 and is still rejected.
    sv_big = tmp_path / "big_async_ram.sv"
    sv_big.write_text(
        "module big_async_ram(\n"
        "  input logic clk, input logic we,\n"
        "  input logic [5:0] wa, input logic [31:0] wd,\n"
        "  input logic [5:0] ra, output logic [31:0] rd\n"
        ");\n"
        "  logic [31:0] mem [0:63];\n"
        "  always_ff @(posedge clk) if (we) mem[wa] <= wd;\n"
        "  assign rd = mem[ra];\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_big = inspect_design([sv_big], top="big_async_ram", frontend="yosys")
    assert rep_big.simulatable is False
    assert rep_big.mem_cells == 1
    assert any("asynchronous read" in iss for iss in rep_big.issues)

    # 3) Vacuous 0-cell netlist emits a loud warning.
    nl_empty = Netlist(
        module_name="empty_shell",
        ports={"a": PortInfo("a", "input", [2], False), "y": PortInfo("y", "output", [2], False)},
        comb_cells=[],
        dff_cells=[],
        mem_cells=[],
    )
    rep_empty = inspect_netlist(nl_empty)
    assert rep_empty.simulatable is True
    assert any("Vacuous netlist" in w for w in rep_empty.warnings)

    # 4) `rtljet inspect --json` on synthesis failure returns rc=1 with structured JSON (no traceback).
    bad_v = tmp_path / "bad_synth.v"
    bad_v.write_text("module bad_synth(input clk, output reg y); always @(posedge clk) y <= ???; endmodule\n", encoding="utf-8")
    rc = cli_main(["inspect", str(bad_v), "--top", "bad_synth", "--frontend", "yosys", "--json"])
    out = capsys.readouterr()
    assert rc == 1
    assert "Traceback" not in out.err
    payload = json.loads(out.out)
    assert payload["simulatable"] is False
    assert payload["error_code"] == "RTLJ_SYNTHESIS_FAILED"
    assert payload["module"] == "bad_synth"
    assert payload["issues"]

    # 5) `frontend="auto"` falls back to `slang` on native Yosys `$readmemh` un-overridden default param error.
    if _HAS_SLANG:
        hex_f = tmp_path / "real_rom.hex"
        hex_f.write_text("AA\n55\n0F\nF0\n", encoding="utf-8")
        rom_v = tmp_path / "param_readmem_top.v"
        rom_v.write_text(
            "module rom_leaf #(parameter MEMFILE = \"nonexistent_default.hex\")(\n"
            "  input clk, input [1:0] a, output reg [7:0] q\n"
            ");\n"
            "  reg [7:0] mem [0:3];\n"
            "  initial $readmemh(MEMFILE, mem);\n"
            "  always @(posedge clk) q <= mem[a];\n"
            "endmodule\n"
            "module param_readmem_top(input clk, input [1:0] a, output [7:0] q);\n"
            f"  rom_leaf #(.MEMFILE(\"{hex_f.as_posix()}\")) u0(.clk(clk), .a(a), .q(q));\n"
            "endmodule\n",
            encoding="utf-8",
        )
        rep_auto = inspect_design([rom_v], top="param_readmem_top", frontend="auto")
        assert rep_auto.simulatable is True, rep_auto.issues
        assert rep_auto.frontend_used == "slang"
