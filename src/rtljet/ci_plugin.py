"""`rtljet-ci` export plugin (`W5-09`): native JUnit XML (with `--strict-vacuity`) and Cobertura line-coverage XML.

Implemented strictly as a zero-dependency `RTLJetPlugin` (`on_run_result`) using Python stdlib
`xml.etree.ElementTree`, keeping CI export logic decoupled from the core simulation engine.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from rtljet.plugins import BasePlugin, PluginContext
from rtljet.verify.line_coverage import LineCoverageReport


@dataclass(frozen=True)
class CiExportReport:
    """Summary returned by `CiExportPlugin.on_run_result()` into `BenchResult.plugin_outputs['ci']`."""

    junit_xml_path: Path | None
    cobertura_xml_path: Path | None
    passed: bool
    strict_vacuity: bool
    vacuity_failures: tuple[str, ...] = ()
    total_tests: int = 0
    failed_tests: int = 0
    line_coverage_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "junit_xml_path": str(self.junit_xml_path) if self.junit_xml_path is not None else None,
            "cobertura_xml_path": str(self.cobertura_xml_path) if self.cobertura_xml_path is not None else None,
            "passed": bool(self.passed),
            "strict_vacuity": bool(self.strict_vacuity),
            "vacuity_failures": list(self.vacuity_failures),
            "total_tests": int(self.total_tests),
            "failed_tests": int(self.failed_tests),
            "line_coverage_rate": self.line_coverage_rate,
        }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def format_junit_xml(
    result: Any,
    *,
    suite_name: str | None = None,
    strict_vacuity: bool = False,
) -> tuple[str, int, int, tuple[str, ...]]:
    """Serialize a `BenchResult` into a standard JUnit XML document.

    Returns ``(xml_text, total_tests, failed_tests, vacuity_failures)``.
    """
    module = str(getattr(result, "module", "dut"))
    sname = suite_name or f"rtljet.{module}"
    elapsed_s = max(0.0, float(getattr(result, "elapsed_ms", 0.0)) / 1000.0)
    classname = f"rtljet.{module}"

    testcases: list[ET.Element] = []
    vacuity_failures: list[str] = []
    failed_count = 0

    # 1. Core functional verification testcase
    tc_func = ET.Element(
        "testcase",
        {
            "classname": classname,
            "name": "functional_verification",
            "time": f"{elapsed_s:.6f}",
        },
    )
    if not bool(getattr(result, "passed", False)):
        failed_count += 1
        ff = getattr(result, "first_fail", None)
        if ff is not None:
            msg = (
                f"{ff.checker_name} failed at instance={ff.instance_id}, cycle={ff.fail_cycle} "
                f"(actual=0x{int(ff.actual):x}, expected=0x{int(ff.expected):x})"
            )
            detail_lines = [
                f"module:      {module}",
                f"backend:     {getattr(result, 'backend', 'gpu')} ({getattr(result, 'mode', 'word')})",
                f"seed:        {getattr(result, 'seed', 0)}",
                f"failed_inst: {getattr(result, 'failed_instances', 1)}/{getattr(result, 'total_instances', 1)}",
                f"checker:     {ff.checker_name} (kind={ff.checker_kind or 'check'}, id={ff.checker_id})",
                f"reason:      {ff.reason}",
                f"instance:    {ff.instance_id}",
                f"cycle:       {ff.fail_cycle}",
                f"actual:      0x{int(ff.actual):x}",
                f"expected:    0x{int(ff.expected):x}",
                "repro_hint:  call result.repro('fail.vcd') or re-run with `rtljet run --repro-fail fail.vcd`",
            ]
            body = "\n".join(detail_lines)
        else:
            msg = f"Verification failed ({getattr(result, 'failed_instances', 1)} failed instance(s))"
            body = msg
        fail_el = ET.SubElement(
            tc_func,
            "failure",
            {"type": "RTLJetVerificationFailure", "message": msg},
        )
        fail_el.text = body
    testcases.append(tc_func)

    # 2. Effectiveness / vacuity testcases (assertions & compares)
    eff = getattr(result, "effectiveness", None)
    if eff is not None:
        for aname, ainfo in sorted(eff.assertions.items()):
            tc_a = ET.Element("testcase", {"classname": classname, "name": f"assertion.{aname}", "time": "0.000000"})
            never_en = bool(ainfo.get("never_enabled", False))
            en_cnt = int(ainfo.get("enabled", 0))
            if never_en:
                vmsg = f"Assertion '{aname}' was never enabled (enabled={en_cnt}; vacuous check)"
                if strict_vacuity:
                    failed_count += 1
                    vacuity_failures.append(vmsg)
                    f_el = ET.SubElement(tc_a, "failure", {"type": "RTLJetVacuityFailure", "message": vmsg})
                    f_el.text = vmsg
                else:
                    so = ET.SubElement(tc_a, "system-out")
                    so.text = f"WARNING: {vmsg}"
            testcases.append(tc_a)

        for cname, cinfo in sorted(eff.compares.items()):
            tc_c = ET.Element("testcase", {"classname": classname, "name": f"compare.{cname}", "time": "0.000000"})
            is_vac = bool(cinfo.get("vacuous", False))
            is_leak = bool(cinfo.get("pending_leak", False))
            if is_vac or is_leak:
                vmsg = (
                    f"Compare '{cname}' vacuity/leak detected "
                    f"(generated={cinfo.get('generated', 0)}, compared={cinfo.get('compared', 0)}, "
                    f"pending={cinfo.get('pending', 0)})"
                )
                if strict_vacuity:
                    failed_count += 1
                    vacuity_failures.append(vmsg)
                    f_el = ET.SubElement(tc_c, "failure", {"type": "RTLJetVacuityFailure", "message": vmsg})
                    f_el.text = vmsg
                else:
                    so = ET.SubElement(tc_c, "system-out")
                    so.text = f"WARNING: {vmsg}"
            testcases.append(tc_c)

        if strict_vacuity and eff.has_vacuous and not vacuity_failures:
            vmsg = "; ".join(eff.red_flags) if eff.red_flags else "Verification effectiveness reported vacuous checks"
            vacuity_failures.append(vmsg)
            failed_count += 1
            tc_v = ET.Element("testcase", {"classname": classname, "name": "vacuity_guard", "time": "0.000000"})
            f_el = ET.SubElement(tc_v, "failure", {"type": "RTLJetVacuityFailure", "message": vmsg})
            f_el.text = vmsg
            testcases.append(tc_v)
    elif strict_vacuity:
        vmsg = "No effectiveness report available under --strict-vacuity"
        vacuity_failures.append(vmsg)
        failed_count += 1
        tc_v = ET.Element("testcase", {"classname": classname, "name": "vacuity_guard", "time": "0.000000"})
        f_el = ET.SubElement(tc_v, "failure", {"type": "RTLJetVacuityFailure", "message": vmsg})
        f_el.text = vmsg
        testcases.append(tc_v)

    total_tests = len(testcases)
    root = ET.Element(
        "testsuites",
        {
            "name": "rtljet",
            "tests": str(total_tests),
            "failures": str(failed_count),
            "errors": "0",
            "time": f"{elapsed_s:.6f}",
        },
    )
    suite = ET.SubElement(
        root,
        "testsuite",
        {
            "name": sname,
            "tests": str(total_tests),
            "failures": str(failed_count),
            "errors": "0",
            "skipped": "0",
            "time": f"{elapsed_s:.6f}",
        },
    )
    props = ET.SubElement(suite, "properties")
    prop_items: list[tuple[str, str]] = [
        ("rtljet.module", module),
        ("rtljet.backend", str(getattr(result, "backend", "gpu"))),
        ("rtljet.mode", str(getattr(result, "mode", "word"))),
        ("rtljet.seed", str(getattr(result, "seed", 0))),
        ("rtljet.total_instances", str(getattr(result, "total_instances", 0))),
        ("rtljet.total_cycles", str(getattr(result, "total_cycles", 0))),
        ("rtljet.gcycles_per_sec", f"{float(getattr(result, 'gcycles_per_sec', 0.0)):.6f}"),
        ("rtljet.artifact_hash", str(getattr(result, "artifact_hash", ""))),
        ("rtljet.strict_vacuity", "true" if strict_vacuity else "false"),
    ]
    lcov = getattr(result, "line_coverage", None)
    if isinstance(lcov, LineCoverageReport):
        prop_items.append(("rtljet.line_coverage_rate", f"{lcov.coverage_rate:.6f}"))
        prop_items.append(("rtljet.line_coverage_source", lcov.source_kind))
    for pk, pv in prop_items:
        ET.SubElement(props, "property", {"name": pk, "value": pv})

    for tc in testcases:
        suite.append(tc)

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    xml_text = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_body + "\n"
    return xml_text, total_tests, failed_count, tuple(vacuity_failures)


def format_cobertura_xml(
    report: LineCoverageReport,
    *,
    source_root: str | Path | None = None,
    package_name: str = "rtl",
    timestamp: int | None = None,
) -> str:
    """Serialize an R24 `LineCoverageReport` into standard Cobertura XML (v1.9 schema)."""
    file_paths = sorted(report.per_file.keys())
    if source_root is not None:
        base_dir = Path(source_root).resolve()
    elif file_paths:
        try:
            common = os.path.commonpath([str(Path(f).parent) for f in file_paths])
            base_dir = Path(common).resolve()
        except ValueError:
            base_dir = Path(file_paths[0]).resolve().parent
    else:
        base_dir = Path.cwd().resolve()

    lines_valid = int(report.total_lines)
    lines_covered = int(report.covered_lines)
    line_rate = (lines_covered / lines_valid) if lines_valid > 0 else 0.0
    ts = int(time.time()) if timestamp is None else int(timestamp)

    root = ET.Element(
        "coverage",
        {
            "line-rate": f"{line_rate:.6f}",
            "branch-rate": "0.0",
            "lines-valid": str(lines_valid),
            "lines-covered": str(lines_covered),
            "branches-valid": "0",
            "branches-covered": "0",
            "complexity": "0",
            "version": "1.9",
            "timestamp": str(ts),
        },
    )
    sources_el = ET.SubElement(root, "sources")
    src_el = ET.SubElement(sources_el, "source")
    src_el.text = base_dir.as_posix()

    packages_el = ET.SubElement(root, "packages")
    pkg_el = ET.SubElement(
        packages_el,
        "package",
        {
            "name": package_name,
            "line-rate": f"{line_rate:.6f}",
            "branch-rate": "0.0",
            "complexity": "0",
        },
    )
    classes_el = ET.SubElement(pkg_el, "classes")

    for fpath in file_paths:
        lmap = report.per_file[fpath]
        p_obj = Path(fpath)
        try:
            rel_name = p_obj.resolve().relative_to(base_dir).as_posix()
        except ValueError:
            rel_name = p_obj.name
        f_valid = len(lmap)
        f_cov = sum(1 for v in lmap.values() if v)
        f_rate = (f_cov / f_valid) if f_valid > 0 else 0.0
        cls_el = ET.SubElement(
            classes_el,
            "class",
            {
                "name": p_obj.stem,
                "filename": rel_name,
                "line-rate": f"{f_rate:.6f}",
                "branch-rate": "0.0",
                "complexity": "0",
            },
        )
        ET.SubElement(cls_el, "methods")
        lines_el = ET.SubElement(cls_el, "lines")
        for ln, covered in sorted(lmap.items()):
            ET.SubElement(
                lines_el,
                "line",
                {
                    "number": str(int(ln)),
                    "hits": "1" if covered else "0",
                    "branch": "false",
                },
            )

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_body + "\n"


class CiExportPlugin(BasePlugin):
    """`RTLJetPlugin` (`on_run_result`) exporting JUnit XML and Cobertura line-coverage XML."""

    name: str = "ci"
    enforce = "post"
    apply = "both"

    def __init__(
        self,
        *,
        name: str = "ci",
        junit_xml: str | Path | None = None,
        cobertura_xml: str | Path | None = None,
        strict_vacuity: bool = False,
        suite_name: str | None = None,
        source_root: str | Path | None = None,
        package_name: str = "rtl",
    ) -> None:
        self.name = name
        self.junit_xml = Path(junit_xml) if junit_xml is not None else None
        self.cobertura_xml = Path(cobertura_xml) if cobertura_xml is not None else None
        self.strict_vacuity = bool(strict_vacuity)
        self.suite_name = suite_name
        self.source_root = Path(source_root) if source_root is not None else None
        self.package_name = str(package_name)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "junit_xml": str(self.junit_xml) if self.junit_xml is not None else None,
                "cobertura_xml": str(self.cobertura_xml) if self.cobertura_xml is not None else None,
                "strict_vacuity": self.strict_vacuity,
                "suite_name": self.suite_name,
                "source_root": str(self.source_root) if self.source_root is not None else None,
                "package_name": self.package_name,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        return f"{self.name}:v1:{digest}"

    @staticmethod
    def _resolve_out_path(raw: Path, ctx: PluginContext) -> Path:
        if raw.is_absolute():
            return raw
        if ctx.out_dir is not None:
            return (Path(ctx.out_dir) / raw).resolve()
        return raw.resolve()

    def on_run_result(self, result: Any, ctx: PluginContext) -> CiExportReport:
        junit_out: Path | None = None
        cobertura_out: Path | None = None

        xml_text, total_tests, failed_tests, vac_fails = format_junit_xml(
            result,
            suite_name=self.suite_name,
            strict_vacuity=self.strict_vacuity,
        )
        if self.junit_xml is not None:
            junit_out = self._resolve_out_path(self.junit_xml, ctx)
            _atomic_write_text(junit_out, xml_text)

        lcov = getattr(result, "line_coverage", None)
        line_rate: float | None = None
        if isinstance(lcov, LineCoverageReport):
            line_rate = float(lcov.coverage_rate)
            if self.cobertura_xml is not None:
                cobertura_out = self._resolve_out_path(self.cobertura_xml, ctx)
                cob_text = format_cobertura_xml(
                    lcov,
                    source_root=self.source_root,
                    package_name=self.package_name,
                )
                _atomic_write_text(cobertura_out, cob_text)
        elif self.cobertura_xml is not None:
            raise ValueError(
                "RTLJ_CI_LINE_COV_REQUIRED: Cobertura XML export was requested, but BenchResult.line_coverage is None; "
                "enable line coverage via Bench(..., enable_line_coverage=True)."
            )

        overall_passed = bool(getattr(result, "passed", False)) and (len(vac_fails) == 0)
        return CiExportReport(
            junit_xml_path=junit_out,
            cobertura_xml_path=cobertura_out,
            passed=overall_passed,
            strict_vacuity=self.strict_vacuity,
            vacuity_failures=vac_fails,
            total_tests=total_tests,
            failed_tests=failed_tests,
            line_coverage_rate=line_rate,
        )


def create_plugin(config: Mapping[str, Any] | None = None) -> CiExportPlugin:
    """Entry-point factory for `rtljet.plugins` group (`ci = rtljet.ci_plugin:create_plugin`)."""
    cfg = dict(config or {})
    return CiExportPlugin(
        name=str(cfg.get("name", "ci")),
        junit_xml=cfg.get("junit_xml"),
        cobertura_xml=cfg.get("cobertura_xml"),
        strict_vacuity=bool(cfg.get("strict_vacuity", False)),
        suite_name=cfg.get("suite_name"),
        source_root=cfg.get("source_root"),
        package_name=str(cfg.get("package_name", "rtl")),
    )


__all__ = [
    "CiExportPlugin",
    "CiExportReport",
    "create_plugin",
    "format_cobertura_xml",
    "format_junit_xml",
]
