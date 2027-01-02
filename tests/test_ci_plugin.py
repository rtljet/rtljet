"""Tests for W5-09: `rtljet-ci` export plugin (`CiExportPlugin` — JUnit XML + Cobertura XML)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from rtljet import Bench, InputConstraint
from rtljet.ci_plugin import (
    CiExportPlugin,
    CiExportReport,
    create_plugin,
    format_cobertura_xml,
    format_junit_xml,
)
from rtljet.cli import main as cli_main
from rtljet.frontend.yosys import find_yosys
from rtljet.plugins import RTLJetPlugin
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_verilator
from rtljet.verify import BenchFailRecord, BenchResult, EffectivenessReport, LineCoverageReport

HAS_YOSYS = find_yosys() is not None
HAS_VERILATOR = find_verilator() is not None
HAS_GPU = detect_gpu() is not None


def _make_stub_result(
    *,
    passed: bool = True,
    never_enabled: bool = False,
    with_line_cov: bool = True,
    tmp_path: Path,
) -> BenchResult:
    ff = None
    if not passed:
        ff = BenchFailRecord(
            artifact_hash="deadbeef12345678",
            instance_id=3,
            seed=42,
            fail_cycle=11,
            checker_id=0,
            checker_name="chk_out",
            subcode=0,
            actual=0xAB,
            expected=0xCD,
            reason="mismatch",
            manifest_path=tmp_path / "m.json",
            checker_kind="assertion",
        )
    eff = EffectivenessReport(
        assertions={
            "a_ok": {"enabled": 100, "never_enabled": False},
            **({"a_vac": {"enabled": 0, "never_enabled": True}} if never_enabled else {}),
        },
        compares={},
        drivers={},
        has_vacuous=never_enabled,
        red_flags=("assertion 'a_vac' was never_enabled",) if never_enabled else (),
    )
    lcov = None
    if with_line_cov:
        src_f = (tmp_path / "rtl" / "alu.sv").resolve()
        lcov = LineCoverageReport(
            total_lines=4,
            covered_lines=3,
            coverage_rate=0.75,
            per_file={src_f.as_posix(): {10: True, 11: True, 12: False, 15: True}},
            total_probes=4,
            covered_probes=3,
            source_kind="yosys_src_probes",
        )
    return BenchResult(
        module="alu",
        mode="word",
        artifact_hash="deadbeef12345678",
        passed=passed,
        total_instances=64,
        total_cycles=6400,
        seed=42,
        elapsed_ms=12.5,
        failed_instances=0 if passed else 1,
        first_fail=ff,
        coverage={},
        manifest_path=tmp_path / "m.json",
        gpu_name="stub",
        jit_registers=32,
        jit_spill_bytes=0,
        effectiveness=eff,
        backend="gpu",
        line_coverage=lcov,
    )


def test_w5_09_junit_xml_schema_and_strict_vacuity(tmp_path: Path) -> None:
    # 1. Passing run with vacuous assertion: strict_vacuity=False -> 0 failures; strict_vacuity=True -> 1 failure
    res_vac = _make_stub_result(passed=True, never_enabled=True, tmp_path=tmp_path)

    xml_lax, tot_lax, fail_lax, vfails_lax = format_junit_xml(res_vac, strict_vacuity=False)
    assert fail_lax == 0
    assert vfails_lax == ()
    root_lax = ET.fromstring(xml_lax)
    assert root_lax.tag == "testsuites"
    ts_lax = root_lax.find("testsuite")
    assert ts_lax is not None
    assert int(ts_lax.attrib["tests"]) == tot_lax == 3
    assert int(ts_lax.attrib["failures"]) == 0

    xml_strict, tot_s, fail_s, vfails_s = format_junit_xml(res_vac, strict_vacuity=True)
    assert fail_s == 1
    assert len(vfails_s) == 1
    root_s = ET.fromstring(xml_strict)
    ts_s = root_s.find("testsuite")
    assert ts_s is not None
    assert int(ts_s.attrib["failures"]) == 1
    failures = ts_s.findall(".//failure")
    assert len(failures) == 1
    assert failures[0].attrib["type"] == "RTLJetVacuityFailure"

    # 2. Functional failure emits RTLJetVerificationFailure with repro hint
    res_fail = _make_stub_result(passed=False, never_enabled=False, tmp_path=tmp_path)
    xml_f, _tot_f, fail_f, _vf_f = format_junit_xml(res_fail, strict_vacuity=True)
    assert fail_f == 1
    root_f = ET.fromstring(xml_f)
    f_el = root_f.find(".//failure")
    assert f_el is not None
    assert f_el.attrib["type"] == "RTLJetVerificationFailure"
    assert "chk_out" in f_el.attrib["message"]
    assert "repro" in (f_el.text or "")


def test_w5_09_cobertura_xml_schema(tmp_path: Path) -> None:
    res = _make_stub_result(passed=True, with_line_cov=True, tmp_path=tmp_path)
    assert res.line_coverage is not None
    xml_text = format_cobertura_xml(res.line_coverage, source_root=tmp_path, package_name="rtl", timestamp=1700000000)

    root = ET.fromstring(xml_text)
    assert root.tag == "coverage"
    assert root.attrib["version"] == "1.9"
    assert root.attrib["lines-valid"] == "4"
    assert root.attrib["lines-covered"] == "3"
    assert float(root.attrib["line-rate"]) == pytest.approx(0.75)

    cls = root.find("./packages/package/classes/class")
    assert cls is not None
    assert cls.attrib["filename"] == "rtl/alu.sv"
    line_els = cls.findall("./lines/line")
    assert [(int(el.attrib["number"]), int(el.attrib["hits"])) for el in line_els] == [
        (10, 1),
        (11, 1),
        (12, 0),
        (15, 1),
    ]


def test_w5_09_plugin_protocol_and_factory(tmp_path: Path) -> None:
    p = create_plugin(
        {
            "junit_xml": str(tmp_path / "junit.xml"),
            "cobertura_xml": str(tmp_path / "cov.xml"),
            "strict_vacuity": True,
        }
    )
    assert isinstance(p, CiExportPlugin)
    assert isinstance(p, RTLJetPlugin)
    assert p.enforce == "post"
    assert p.apply == "both"
    assert p.fingerprint().startswith("ci:v1:")

    # Regression for Sol Major #6: requesting Cobertura XML when line_coverage is None fails fast
    from rtljet.plugins import PluginContext

    res_no_cov = _make_stub_result(passed=True, with_line_cov=False, tmp_path=tmp_path)
    with pytest.raises(ValueError, match="RTLJ_CI_LINE_COV_REQUIRED"):
        p.on_run_result(res_no_cov, PluginContext(backend="gpu", mode="word", top="alu"))


@pytest.mark.skipif(not (HAS_YOSYS and HAS_VERILATOR), reason="requires yosys + verilator")
@pytest.mark.parametrize("backend", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not HAS_GPU, reason="GPU unavailable"))])
def test_w5_09_e2e_bench_plugin_junit_and_cobertura(tmp_path: Path, backend: str) -> None:
    dut = tmp_path / "ci_dut.sv"
    dut.write_text(
        """\
module ci_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] a,
    output logic [7:0] y
);
    logic [7:0] sel_a;
    always_comb begin
        if (a[0])
            sel_a = a + 8'h01;
        else
            sel_a = a ^ 8'h0F;
    end
    always_ff @(posedge clk) begin
        if (!rst_n)
            y <= 8'h00;
        else if (en)
            y <= sel_a ^ 8'h33;
        else
            y <= sel_a;
    end
endmodule
""",
        encoding="utf-8",
    )

    junit_p = tmp_path / f"out_{backend}" / "junit.xml"
    cob_p = tmp_path / f"out_{backend}" / "cobertura.xml"
    plugin = CiExportPlugin(
        junit_xml=junit_p,
        cobertura_xml=cob_p,
        strict_vacuity=True,
        source_root=tmp_path,
    )

    # Pin en=0 so an assertion conditioned on `en` is never_enabled (vacuous!)
    tb = Bench(
        sources=[dut],
        top="ci_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        input_constraints={"en": InputConstraint(kind="enum", values=(0,))},
        enable_line_coverage=True,
        plugins=[plugin],
    )
    tb.assert_always("en_never_fires", "y == y", when="en")
    res = tb.run(instances=4, cycles=16, seed=1, backend=backend, out_dir=tmp_path / f"build_{backend}")

    assert res.passed  # functional pass (no violation)
    ci_rep = res.plugin_outputs["ci"]
    assert isinstance(ci_rep, CiExportReport)
    assert ci_rep.strict_vacuity is True
    assert ci_rep.passed is False  # caught vacuous assertion under strict_vacuity!
    assert len(ci_rep.vacuity_failures) == 1
    assert junit_p.is_file()
    assert cob_p.is_file()

    j_root = ET.fromstring(junit_p.read_text(encoding="utf-8"))
    assert int(j_root.attrib["failures"]) == 1
    c_root = ET.fromstring(cob_p.read_text(encoding="utf-8"))
    assert int(c_root.attrib["lines-valid"]) > 0
    assert int(c_root.attrib["lines-covered"]) > 0


@pytest.mark.skipif(not (HAS_YOSYS and HAS_VERILATOR), reason="requires yosys + verilator")
def test_w5_09_cli_run_junit_cobertura_and_strict_vacuity(tmp_path: Path) -> None:
    proj = tmp_path / "ci_proj"
    rc_init = cli_main(["init", str(proj), "-t", "starter"])
    assert rc_init == 0
    # Enable line coverage in bench.py so Cobertura XML is emitted too
    bench_py = proj / "tb" / "bench.py"
    bench_py.write_text(
        bench_py.read_text(encoding="utf-8").replace(
            "reset_cycles=2,",
            "reset_cycles=2,\n        enable_line_coverage=True,",
        ),
        encoding="utf-8",
    )

    junit_out = tmp_path / "cli_junit.xml"
    cob_out = tmp_path / "cli_cobertura.xml"
    rc_run = cli_main([
        "run",
        str(proj),
        "--backend",
        "cpu",
        "--instances",
        "2",
        "--cycles",
        "16",
        "--junit-xml",
        str(junit_out),
        "--cobertura-xml",
        str(cob_out),
        "--strict-vacuity",
    ])
    assert rc_run == 0
    assert junit_out.is_file()
    assert cob_out.is_file()
    j_root = ET.fromstring(junit_out.read_text(encoding="utf-8"))
    assert int(j_root.attrib["failures"]) == 0
    c_root = ET.fromstring(cob_out.read_text(encoding="utf-8"))
    assert int(c_root.attrib["lines-valid"]) > 0
