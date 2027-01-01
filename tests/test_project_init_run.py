"""Tests for `rtljet init` (built-in, rtljet:<name>, gh:<owner>/<repo>, URL/local) and project `rtljet run`."""

from __future__ import annotations

import functools
import http.server
import json
import stat
import threading
import zipfile
from pathlib import Path

import pytest

import rtljet
from rtljet.cli import main as cli_main
from rtljet.frontend.yosys import find_yosys
from rtljet.project import (
    BUILTIN_TEMPLATES,
    DEFAULT_TEMPLATE_NAME,
    CpuInfo,
    ProjectError,
    _parse_linux_cpuinfo,
    _parse_toml_fallback,
    detect_cpu,
    init_project,
    load_project_config,
    parse_template_spec,
    parse_toml_text,
    run_project,
    sanitize_module_identifier,
)
from rtljet.toolchain import compute_file_sha256, find_tool, find_verilator

HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++") and find_tool("clang"))
HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())


def _make_template_zip(
    out_path: Path,
    files: dict[str, str],
    *,
    top_dir: str = "rtl-tpl-v1.0",
    extra_entries: list[tuple[str, bytes, int]] | None = None,
) -> tuple[Path, str]:
    prefix = f"{top_dir}/" if top_dir else ""
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zi = zipfile.ZipInfo(f"{prefix}{rel}")
            zi.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(zi, content.encode("utf-8"))
        if extra_entries:
            for name, payload, mode in extra_entries:
                zi = zipfile.ZipInfo(name)
                zi.external_attr = mode << 16
                zf.writestr(zi, payload)
    return out_path, compute_file_sha256(out_path)


def test_cpu_detection_and_info_output(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu = detect_cpu()
    assert isinstance(cpu, CpuInfo)
    assert cpu.name and cpu.logical_cores >= 1
    summary = cpu.format_summary()
    assert cpu.name in summary and "T" in summary

    sample_cpuinfo = (
        "processor\t: 0\n"
        "cpu family\t: 23\n"
        "model\t\t: 8\n"
        "model name\t: AMD Ryzen 5 2600X   Six-Core Processor\n"
        "cpu MHz\t\t: 3600.000\n"
        "physical id\t: 0\n"
        "core id\t\t: 0\n\n"
        "processor\t: 1\n"
        "model\t\t: 8\n"
        "model name\t: AMD Ryzen 5 2600X   Six-Core Processor\n"
        "cpu MHz\t\t: 3600.000\n"
        "physical id\t: 0\n"
        "core id\t\t: 1\n\n"
        "processor\t: 2\n"
        "model\t\t: 8\n"
        "model name\t: AMD Ryzen 5 2600X   Six-Core Processor\n"
        "cpu MHz\t\t: 3600.000\n"
        "physical id\t: 0\n"
        "core id\t\t: 0\n"
    )
    name, phys, mhz = _parse_linux_cpuinfo(sample_cpuinfo)
    assert name == "AMD Ryzen 5 2600X Six-Core Processor"
    assert phys == 2
    assert mhz == 3600.0
    assert not cpu.name.isdigit()

    fmt_ht = CpuInfo(name="Test CPU", logical_cores=12, physical_cores=6, base_mhz=3600.0).format_summary()
    assert fmt_ht == "Test CPU (6C/12T, 3.60 GHz)"
    fmt_no_ht = CpuInfo(name="Test CPU", logical_cores=20, physical_cores=None, base_mhz=2300.0).format_summary()
    assert fmt_no_ht == "Test CPU (20T, 2.30 GHz)"

    # Live info check: assert stable CPU name & core/thread topology (instantaneous /proc/cpuinfo
    # MHz can drift between calls on virtualized Linux runners without cpufreq sysfs).
    expected_cores = (
        f"{cpu.physical_cores}C/{cpu.logical_cores}T"
        if cpu.physical_cores is not None and cpu.physical_cores > 0 and cpu.physical_cores != cpu.logical_cores
        else f"{cpu.logical_cores}T"
    )
    assert cli_main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"  cpu          {cpu.name} ({expected_cores}" in out

    # Exact format_summary rendering check with deterministic CPU probe
    fixed_cpu = CpuInfo(name="Mock EPYC", logical_cores=8, physical_cores=4, base_mhz=3650.0)
    monkeypatch.setattr("rtljet.cli.detect_cpu", lambda: fixed_cpu)
    assert cli_main(["info"]) == 0
    out_fixed = capsys.readouterr().out
    assert f"  cpu          {fixed_cpu.format_summary()}" in out_fixed


def test_parse_template_spec_and_identifier_sanitization(tmp_path: Path) -> None:
    assert sanitize_module_identifier("my-cool-ip") == "my_cool_ip"
    assert sanitize_module_identifier("123-core") == "dut_123_core"
    assert sanitize_module_identifier("   ") == "rtl_top"

    # Default & bare Vite-style names
    assert parse_template_spec(None).kind == "builtin"
    assert parse_template_spec(None).name == DEFAULT_TEMPLATE_NAME
    for name in BUILTIN_TEMPLATES:
        sp = parse_template_spec(name)
        assert sp.kind == "builtin" and sp.name == name
        sp_ns = parse_template_spec(f"rtljet:{name}")
        assert sp_ns.kind == "builtin" and sp_ns.name == name

    # Remote official namespace (`rtljet:<remote>`)
    sp_rem = parse_template_spec("rtljet:uart-core//basic")
    assert sp_rem.kind == "official_remote" and sp_rem.name == "uart-core" and sp_rem.subdir == "basic"

    # GitHub shorthand (`gh:` and `github:`)
    g1 = parse_template_spec("gh:rtljet/templates")
    assert (g1.kind, g1.owner, g1.repo, g1.ref, g1.subdir) == ("github", "rtljet", "templates", "HEAD", None)

    g2 = parse_template_spec("gh:rtljet/templates@v0.2.0//examples/apb3")
    assert (g2.kind, g2.owner, g2.repo, g2.ref, g2.subdir) == (
        "github",
        "rtljet",
        "templates",
        "v0.2.0",
        "examples/apb3",
    )

    g3 = parse_template_spec("github:acme-corp/ip_starters/uart/rx@main")
    assert (g3.kind, g3.owner, g3.repo, g3.ref, g3.subdir) == (
        "github",
        "acme-corp",
        "ip_starters",
        "main",
        "uart/rx",
    )

    # HTTP URL with fragment subdir
    scheme = "https"
    host = "127.0.0.1:8443"
    u1 = parse_template_spec(f"{scheme}://{host}/tpl.zip#subdir=sub/a")
    assert u1.kind == "url" and u1.url == f"{scheme}://{host}/tpl.zip" and u1.subdir == "sub/a"

    # Local dir and archive
    local_dir = tmp_path / "my_tpl"
    local_dir.mkdir()
    assert parse_template_spec(str(local_dir)).kind == "local_dir"
    assert parse_template_spec(local_dir.as_uri()).kind == "local_dir"

    # Error cases
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_TEMPLATE_NOT_FOUND"):
        parse_template_spec("does-not-exist-tpl")
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_INVALID_SPEC"):
        parse_template_spec("gh:onlyowner")
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_INVALID_SPEC"):
        parse_template_spec("gh:owner/repo//../escape")
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_INVALID_SPEC"):
        parse_template_spec(f"{'ftp'}://127.0.0.1/tpl.zip")


def test_python310_toml_fallback_parser_matches_stdlib() -> None:
    sample = """
# Top comment
[project]
name = "demo_proj"
entry = "tb/bench.py" # inline comment
default_profile = 'default'
filelists_rel = [
    "rtl/design.f",
    "rtl/extra.f", # comment inside list
]
defines = ["SYNTHESIS=1", "WIDTH=32"]
reset_cycles = 2

[profiles.default]
backend = "auto"
instances = 1_024
cycles = 256
seed = 0x2A
warmup = true
fast_compile = false
ratio = 0.25
"""
    fb = _parse_toml_fallback(sample)
    std = parse_toml_text(sample)
    assert fb == std
    assert fb["project"]["filelists_rel"] == ["rtl/design.f", "rtl/extra.f"]
    assert fb["profiles"]["default"]["instances"] == 1024
    assert fb["profiles"]["default"]["seed"] == 42
    assert fb["profiles"]["default"]["warmup"] is True
    assert fb["profiles"]["default"]["fast_compile"] is False
    assert fb["profiles"]["default"]["ratio"] == 0.25

    for tpl in BUILTIN_TEMPLATES.values():
        rendered = tpl.files["rtljet.toml"].replace("{{project_name}}", "p1").replace("{{module_name}}", "p1")
        assert _parse_toml_fallback(rendered) == parse_toml_text(rendered)


def test_init_cli_list_templates_non_empty_guard_and_remote_gh_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. `--list` (and hidden `--list-templates` alias) text and JSON
    assert cli_main(["init", "--list"]) == 0
    out_list = capsys.readouterr().out
    assert "Templates (project scaffolding):" in out_list
    assert "Examples (benchmarks & showcase demos):" in out_list
    for tname in ("starter", "blank", "apb3", "axi4-lite", "axis", "sram", "raw"):
        assert tname in out_list
    for ename in ("viterbi", "cipher", "dma-ctrl"):
        assert ename in out_list
    assert "gh:owner/repo" in out_list

    assert cli_main(["init", "--list", "--json"]) == 0
    payload_list = json.loads(capsys.readouterr().out)
    assert payload_list["default_template"] == DEFAULT_TEMPLATE_NAME
    tpl_names = {t["name"] for t in payload_list["templates"]}
    ex_names = {e["name"] for e in payload_list["examples"]}
    assert tpl_names == {"starter", "blank", "apb3", "axi4-lite", "axis", "sram", "raw"}
    assert ex_names == {"viterbi", "cipher", "dma-ctrl"}
    assert tpl_names | ex_names == set(BUILTIN_TEMPLATES.keys())

    # Reject specifying both -t and -e
    assert cli_main(["init", str(tmp_path / "conflict"), "-t", "starter", "-e", "viterbi"]) == 1
    assert "not both" in capsys.readouterr().err

    # 2. Built-in `rtljet:blank` renders module_name and enforces non-empty dir guard
    proj_dir = tmp_path / "my-ip"
    assert cli_main(["init", str(proj_dir), "-t", "rtljet:blank", "--json"]) == 0
    init_info = json.loads(capsys.readouterr().out)
    assert init_info["project_name"] == "my-ip"
    assert init_info["module_name"] == "my_ip"
    assert (proj_dir / "rtl" / "my_ip.sv").is_file()
    assert "module my_ip" in (proj_dir / "rtl" / "my_ip.sv").read_text(encoding="utf-8")

    # Non-empty dir fails closed without --force
    assert cli_main(["init", str(proj_dir), "-t", "starter"]) == 1
    assert "RTLJ_PROJECT_DIR_NOT_EMPTY" in capsys.readouterr().err

    # Existing dir containing ONLY `.git/` is allowed cleanly
    git_only = tmp_path / "git_only_repo"
    (git_only / ".git").mkdir(parents=True)
    res_git = init_project(git_only, template="starter")
    assert (res_git.project_dir / "rtljet.toml").is_file()

    # 3. Remote `gh:<owner>/<repo>@<ref>//<subdir>` + `rtljet:<name>` via loopback HTTP
    web_root = tmp_path / "web"
    (web_root / "acme" / "rtl-tpl" / "archive").mkdir(parents=True)
    (web_root / "templates" / "fallback").mkdir(parents=True)

    mini_files = {
        "examples/mini/rtljet.toml": (
            '[project]\nname = "{{project_name}}"\nentry = "tb/bench.py"\ndefault_profile = "default"\n\n'
            '[profiles.default]\nbackend = "cpu"\ninstances = 2\ncycles = 16\n'
        ),
        "examples/mini/rtl/design.f": "{{module_name}}.sv\n",
        "examples/mini/rtl/{{module_name}}.sv": (
            "module {{module_name}}(input logic clk, input logic rst_n, output logic y); assign y = rst_n; endmodule\n"
        ),
        "examples/mini/tb/bench.py": "# placeholder for {{project_name}}\n",
    }
    _, gh_sha = _make_template_zip(
        web_root / "acme" / "rtl-tpl" / "archive" / "v1.2.zip",
        mini_files,
        top_dir="rtl-tpl-v1.2",
    )
    _, reg_sha = _make_template_zip(
        web_root / "templates" / "fallback" / "custom-uart.zip",
        mini_files,
        top_dir="custom-uart",
    )
    _make_template_zip(
        web_root / "templates" / "zipslip.zip",
        {"rtljet.toml": "[project]\nname='x'\n"},
        top_dir="",
        extra_entries=[("../evil.txt", b"pwned", stat.S_IFREG | 0o644)],
    )

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    handler = functools.partial(_QuietHandler, directory=str(web_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        monkeypatch.setenv("RTLJET_GITHUB_BASE_URL", base_url)

        # 3a. `gh:acme/rtl-tpl@v1.2//examples/mini`
        gh_dest = tmp_path / "from-gh"
        res_gh = init_project(gh_dest, template="gh:acme/rtl-tpl@v1.2//examples/mini", sha256=gh_sha)
        assert res_gh.project_name == "from-gh"
        assert (gh_dest / "rtljet.toml").is_file()
        assert (gh_dest / "rtl" / "from_gh.sv").is_file()
        assert "module from_gh" in (gh_dest / "rtl" / "from_gh.sv").read_text(encoding="utf-8")

        # 3b. `rtljet:custom-uart` via remote registry with primary 404 -> fallback_urls + pinned SHA-256
        reg_payload = {
            "schema_version": 1,
            "templates": {
                "custom-uart": {
                    "url": f"{base_url}/templates/missing-404/custom-uart.zip",
                    "fallback_urls": [f"{base_url}/templates/fallback/custom-uart.zip"],
                    "sha256": reg_sha,
                    "subdir": "examples/mini",
                }
            },
        }
        reg_file = web_root / "templates" / "registry.json"
        reg_file.write_text(json.dumps(reg_payload, indent=2), encoding="utf-8")

        rem_dest = tmp_path / "from-official"
        res_rem = init_project(
            rem_dest,
            template="rtljet:custom-uart",
            registry=f"{base_url}/templates/registry.json",
        )
        assert res_rem.source == f"{base_url}/templates/fallback/custom-uart.zip"
        assert (rem_dest / "rtl" / "from_official.sv").is_file()

        # Checksum mismatch fails closed and cleans up new target directory
        bad_sha_dest = tmp_path / "bad_sha_proj"
        with pytest.raises(ProjectError, match="RTLJ_PROJECT_CHECKSUM_MISMATCH"):
            init_project(bad_sha_dest, template=f"{base_url}/acme/rtl-tpl/archive/v1.2.zip", sha256="0" * 64)
        assert not bad_sha_dest.exists()

        # Zip-slip archive fails closed and cleans up new target directory
        slip_dest = tmp_path / "slip_proj"
        with pytest.raises(ProjectError, match="RTLJ_PROJECT_ARCHIVE_UNSAFE"):
            init_project(slip_dest, template=f"{base_url}/templates/zipslip.zip")
        assert not slip_dest.exists()
        assert not (tmp_path / "evil.txt").exists()
    finally:
        server.shutdown()
        server.server_close()

    # 4. Local directory template with placeholder rendering
    local_tpl = tmp_path / "local_tpl"
    (local_tpl / "rtl").mkdir(parents=True)
    (local_tpl / "rtljet.toml").write_text('[project]\nname = "{{project_name}}"\ntop = "{{module_name}}"\n', encoding="utf-8")
    (local_tpl / "rtl" / "{{module_name}}.sv").write_text("module {{module_name}}; endmodule\n", encoding="utf-8")
    from_local = tmp_path / "local-proj"
    res_loc = init_project(from_local, template=str(local_tpl))
    assert (res_loc.project_dir / "rtl" / "local_proj.sv").is_file()
    cfg = load_project_config(from_local)
    assert cfg.name == "local-proj" and cfg.top == "local_proj"


@pytest.mark.skipif(not HAS_CPU_STACK, reason="Requires yosys + verilator + clang + g++")
def test_init_and_direct_run_starter_blank_and_auto_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. `rtljet init demo` (default `starter`) -> `cd demo` -> `rtljet run` (CPU profile + VCD + CLI --list-profiles)
    demo = tmp_path / "demo_starter"
    assert cli_main(["init", str(demo)]) == 0
    capsys.readouterr()

    monkeypatch.chdir(demo)
    assert cli_main(["run", "--list-profiles"]) == 0
    prof_out = capsys.readouterr().out
    assert "default" in prof_out and "cpu" in prof_out and "gpu" in prof_out

    report_json = demo / "build" / "cpu_report.json"
    rc_cpu = cli_main(["run", "--profile", "cpu", "-n", "2", "-c", "32", "--json-out", str(report_json)])
    assert rc_cpu == 0
    out_cpu = capsys.readouterr().out
    assert "PASS 'acc_dut'" in out_cpu
    assert "backend=cpu" in out_cpu
    assert (demo / "build" / "cpu" / "wave.vcd").is_file()
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["passed"] is True and rep["backend"] == "cpu"

    # 2. When no NVIDIA GPU is present, `backend="auto"` falls back cleanly to CPU with explicit notice,
    #    while explicit `--backend gpu` still fails honestly.
    monkeypatch.setattr("rtljet.project.detect_gpu", lambda _dev=0: None)
    monkeypatch.setattr("rtljet.verify.bench.detect_gpu", lambda _dev=0: None)
    pres_auto = run_project(demo, cycles=32)
    assert pres_auto.passed is True
    assert pres_auto.effective_backend == "cpu"
    assert pres_auto.fallback_note and "no NVIDIA GPU detected" in pres_auto.fallback_note
    assert pres_auto.bench_result is not None and pres_auto.bench_result.total_instances == 4

    with pytest.raises(RuntimeError, match="No CUDA GPU detected"):
        run_project(demo, backend="gpu", cycles=16)

    # 3. `blank` template initialized and run directly
    monkeypatch.undo()
    blank_dir = tmp_path / "my-blank"
    assert cli_main(["init", str(blank_dir), "-t", "blank"]) == 0
    capsys.readouterr()
    rc_blank = cli_main(["run", str(blank_dir), "--backend", "cpu", "-n", "2", "-c", "24"])
    assert rc_blank == 0
    assert "PASS 'my_blank'" in capsys.readouterr().out

    # 4. Failing bench returns exit code 1 and `--repro-fail` exports a waveform
    bad_proj = tmp_path / "failing_proj"
    init_project(bad_proj, template="blank")
    sv_p = bad_proj / "rtl" / "failing_proj.sv"
    sv_p.write_text(
        sv_p.read_text(encoding="utf-8").replace("out_data  <= in_data;", "out_data  <= in_data ^ 8'hFF;"),
        encoding="utf-8",
    )
    fail_vcd = bad_proj / "build" / "fail_repro.vcd"
    rc_fail = cli_main(
        ["run", str(bad_proj), "--backend", "cpu", "-n", "2", "-c", "16", "--repro-fail", str(fail_vcd)]
    )
    assert rc_fail == 1
    out_fail = capsys.readouterr().out
    assert "FAIL 'failing_proj'" in out_fail and "first_fail:" in out_fail
    assert fail_vcd.is_file() and fail_vcd.stat().st_size > 0


@pytest.mark.skipif(not (HAS_GPU_STACK and HAS_CPU_STACK), reason="Requires full GPU + CPU stack")
@pytest.mark.parametrize("tpl_name", ["starter", "apb3", "axi4-lite", "axis", "sram", "raw"])
def test_all_builtin_templates_init_and_run_gpu(tmp_path: Path, tpl_name: str) -> None:
    proj = tmp_path / f"tpl_{tpl_name.replace('-', '_')}"
    init_project(proj, template=tpl_name)
    res = run_project(proj, backend="gpu", instances=16, cycles=64, seed=7)
    assert res.passed is True
    assert res.effective_backend == "gpu"


@pytest.mark.skipif(not (HAS_GPU_STACK and HAS_CPU_STACK), reason="Requires full GPU + CPU stack")
def test_showcase_examples_viterbi_cipher_dma_ctrl_and_benchmark_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. `viterbi` example via `-e viterbi` -> `rtljet benchmark` (0-Diff + GPU vs CPU 1-core & multi-core)
    vit_dir = tmp_path / "vit_demo"
    assert cli_main(["init", str(vit_dir), "-e", "viterbi"]) == 0
    init_out = capsys.readouterr().out
    assert "rtljet benchmark" in init_out
    vit_json = vit_dir / "bench.json"
    assert (
        cli_main([
            "benchmark",
            str(vit_dir),
            "--gpu-instances",
            "512",
            "--cpu-instances",
            "16",
            "--cycles",
            "128",
            "--cpu-threads",
            "2",
            "--parity-instances",
            "8",
            "--parity-cycles",
            "128",
            "--json-out",
            str(vit_json),
        ])
        == 0
    )
    vit_out = capsys.readouterr().out
    assert "0-Diff PASS" in vit_out
    assert "CPU        :" in vit_out and "Verilator" in vit_out and "zero VPI" in vit_out
    assert "RTLJet CPU (Verilator+LLVM, 1T)" in vit_out
    assert "RTLJet CPU (Verilator+LLVM, 2T)" in vit_out
    assert "Speedup" in vit_out
    vit_rep = json.loads(vit_json.read_text(encoding="utf-8"))
    assert vit_rep["parity_passed"] is True
    assert vit_rep["cpu"]["name"] and vit_rep["cpu"]["logical_cores"] >= 1
    assert vit_rep["verilator_version"] and "Verilator" in vit_rep["verilator_version"]
    assert vit_rep["gpu"]["passed"] is True
    assert vit_rep["cpu_1t"]["passed"] is True
    assert vit_rep["cpu_mt"]["threads"] == 2
    assert vit_rep["speedup_vs_cpu_1t"] > 0.0

    # 2. `cipher` raw example (`bitsliced` mode) -> `rtljet bench` alias + `--cpu-only`
    cip_dir = tmp_path / "cipher_demo"
    assert cli_main(["init", str(cip_dir), "-e", "cipher"]) == 0
    capsys.readouterr()
    cip_json = cip_dir / "cipher_bench.json"
    assert (
        cli_main([
            "bench",
            str(cip_dir),
            "--gpu-instances",
            "512",
            "--cpu-instances",
            "32",
            "--cycles",
            "128",
            "--cpu-threads",
            "2",
            "--parity-instances",
            "16",
            "--parity-cycles",
            "64",
            "--json-out",
            str(cip_json),
        ])
        == 0
    )
    cip_rep = json.loads(cip_json.read_text(encoding="utf-8"))
    assert cip_rep["kind"] == "raw"
    assert cip_rep["parity_passed"] is True
    assert cip_rep["gpu"]["mode"] == "bitsliced"
    capsys.readouterr()

    assert (
        cli_main([
            "benchmark",
            str(cip_dir),
            "--cpu-only",
            "--cpu-instances",
            "16",
            "--cycles",
            "64",
            "--cpu-threads",
            "1",
        ])
        == 0
    )
    assert "Parity     : skipped" in capsys.readouterr().out

    # 3. `dma-ctrl` mini-UVM control+data example: clean benchmark PASS + `bug` profile catches stall bug & exports VCD
    dma_dir = tmp_path / "dma_demo"
    assert cli_main(["init", str(dma_dir), "-e", "dma-ctrl"]) == 0
    capsys.readouterr()
    assert (
        cli_main([
            "benchmark",
            str(dma_dir),
            "--gpu-instances",
            "128",
            "--cpu-instances",
            "8",
            "--cycles",
            "384",
            "--cpu-threads",
            "2",
            "--parity-instances",
            "8",
            "--parity-cycles",
            "384",
        ])
        == 0
    )
    assert "0-Diff PASS" in capsys.readouterr().out

    bug_vcd = dma_dir / "build" / "bug_repro.vcd"
    rc_bug = cli_main(
        ["run", str(dma_dir), "--profile", "bug", "-n", "128", "--repro-fail", str(bug_vcd)]
    )
    assert rc_bug == 1
    bug_out = capsys.readouterr().out
    assert "FAIL 'dma_sram_ctrl'" in bug_out
    assert "dma_xfer_crc_match" in bug_out
    assert bug_vcd.is_file() and bug_vcd.stat().st_size > 0


@pytest.mark.skipif(not HAS_CPU_STACK, reason="Requires Verilator + LLVM CPU stack")
def test_cpu_single_process_multithread_0diff_determinism(tmp_path: Path) -> None:
    from rtljet.project import _load_bench_from_entry, _run_raw_verilator_slice
    from rtljet.repro.verilator import _build_verilator_sim
    from rtljet.verify.cpu_runner import run_bench_cpu

    # 1. Clean Bench (`dma-ctrl`): 1T vs 4T bit-exact parity (sigs, coverage, witnesses, effectiveness)
    dma_dir = tmp_path / "dma_mt"
    init_project(dma_dir, template="dma-ctrl")
    cfg = load_project_config(dma_dir)
    tb_clean = _load_bench_from_entry(dma_dir / "tb" / "bench.py", project_dir=dma_dir, profile=cfg.profiles["default"])
    vir_clean = tb_clean.lower()

    res_1t, _ = run_bench_cpu(
        tb_clean, vir_clean, instances=32, cycles=384, seed=42, out_dir=dma_dir / "build" / "mt_clean", num_threads=1
    )
    res_4t, _ = run_bench_cpu(
        tb_clean, vir_clean, instances=32, cycles=384, seed=42, out_dir=dma_dir / "build" / "mt_clean", num_threads=4
    )
    assert res_1t.passed is True and res_4t.passed is True
    assert res_1t.output_sigs == res_4t.output_sigs

    # Verify raw C++ binary reports eff_threads=4 when passed explicit "-" placeholders (Windows argv safe)
    from rtljet.project import _run_bench_cpu_slice

    cpu_exe = str(json.loads(res_4t.manifest_path.read_text(encoding="utf-8"))["cpu_exe_path"])
    mt_json = dma_dir / "build" / "mt_clean" / "eff_threads_check.json"
    assert _run_bench_cpu_slice(cpu_exe, 0, 16, 64, 42, mt_json, num_threads=4) is True
    assert json.loads(mt_json.read_text(encoding="utf-8"))["eff_threads"] == 4

    # Regression: stale `cpu_exe_path` in an existing manifest file must be atomically refreshed
    stale_payload = json.loads(res_4t.manifest_path.read_text(encoding="utf-8"))
    stale_payload["cpu_exe_path"] = "/nonexistent/stale_verilator_exe"
    res_4t.manifest_path.write_text(json.dumps(stale_payload, indent=2) + "\n", encoding="utf-8")
    res_refreshed, _ = run_bench_cpu(
        tb_clean, vir_clean, instances=4, cycles=64, seed=42, out_dir=dma_dir / "build" / "mt_clean", num_threads=1
    )
    assert json.loads(res_refreshed.manifest_path.read_text(encoding="utf-8"))["cpu_exe_path"] == cpu_exe
    assert res_1t.coverage == res_4t.coverage
    assert res_1t.effectiveness is not None and res_4t.effectiveness is not None
    assert res_1t.effectiveness.assertions == res_4t.effectiveness.assertions
    w1 = {
        (cn, bn): (w.instance_id, w.cycle)
        for cn, bins in res_1t.witnesses.items()
        for bn, w in bins.items()
    }
    w4 = {
        (cn, bn): (w.instance_id, w.cycle)
        for cn, bins in res_4t.witnesses.items()
        for bn, w in bins.items()
    }
    assert w1 == w4 and len(w1) > 0

    # 2. Buggy Bench (`dma-ctrl` bug profile): 1T vs 4T identical failed_instances & minimum (fail_cycle, instance_id)
    tb_bug = _load_bench_from_entry(dma_dir / "tb" / "bench.py", project_dir=dma_dir, profile=cfg.profiles["bug"])
    vir_bug = tb_bug.lower()
    bug_1t, _ = run_bench_cpu(
        tb_bug, vir_bug, instances=64, cycles=384, seed=2026, out_dir=dma_dir / "build" / "mt_bug", num_threads=1
    )
    bug_4t, _ = run_bench_cpu(
        tb_bug, vir_bug, instances=64, cycles=384, seed=2026, out_dir=dma_dir / "build" / "mt_bug", num_threads=4
    )
    assert bug_1t.passed is False and bug_4t.passed is False
    assert bug_1t.failed_instances == bug_4t.failed_instances and bug_1t.failed_instances > 0
    assert bug_1t.first_fail is not None and bug_4t.first_fail is not None
    assert (
        bug_1t.first_fail.instance_id,
        bug_1t.first_fail.fail_cycle,
        bug_1t.first_fail.checker_id,
        bug_1t.first_fail.subcode,
        bug_1t.first_fail.actual,
        bug_1t.first_fail.expected,
    ) == (
        bug_4t.first_fail.instance_id,
        bug_4t.first_fail.fail_cycle,
        bug_4t.first_fail.checker_id,
        bug_4t.first_fail.subcode,
        bug_4t.first_fail.actual,
        bug_4t.first_fail.expected,
    )
    assert bug_1t.output_sigs == bug_4t.output_sigs

    # 3. Raw Verilator (`cipher`): 1T vs 4T bit-exact signatures (requires opt/llc for compile_design)
    if find_tool("opt") and find_tool("llc"):
        from rtljet.compiler import compile_design

        cip_dir = tmp_path / "cip_mt"
        init_project(cip_dir, template="cipher")
        art = compile_design(
            [],
            top="arx_cipher_pipe",
            filelists_rel=[cip_dir / "rtl" / "design.f"],
            mode="bitsliced",
            arch="sm_89",
            out_dir=cip_dir / "build" / "gpu",
        )
        manifest = json.loads(art.manifest.read_text(encoding="utf-8"))
        exe_path, _ = _build_verilator_sim(manifest, cip_dir / "build" / "vbuild", trace_fmt=None)
        s1 = _run_raw_verilator_slice(str(exe_path), 0, 64, 128, 42, cip_dir / "s1.txt", num_threads=1)
        s4 = _run_raw_verilator_slice(str(exe_path), 0, 64, 128, 42, cip_dir / "s4.txt", num_threads=4)
        assert s1 == s4 and len(s1) == 64


def test_run_project_forwards_mode_block_size_and_bench_cpu_num_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet.verify.cpu_runner as cpu_runner_mod
    from rtljet.verify.bench import Bench

    proj = tmp_path / "fwd_proj"
    init_project(proj, template="starter")

    seen: dict[str, object] = {}

    def _fake_run(self: Bench, **kwargs):
        seen["mode"] = self.mode
        seen["block_size"] = self.block_size
        seen["kwargs"] = kwargs
        return type("FakeRes", (), {"passed": True, "first_fail": None})()

    monkeypatch.setattr(Bench, "run", _fake_run)
    res = run_project(proj, backend="cpu", mode="word", block_size=256, instances=4, cycles=16)
    assert res.passed is True
    assert seen["mode"] == "word"
    assert seen["block_size"] == 256

    monkeypatch.undo()
    tb = Bench(sources=[proj / "rtl" / "counter_ip.sv"], top="counter_ip")
    with pytest.raises(ValueError, match="num_threads must be > 0"):
        tb.run(backend="cpu", instances=2, cycles=8, num_threads=0)

    captured_nt: list[int] = []

    def _fake_compile_bench_cpu(*args, **kwargs):
        return type(
            "FakeCpuArt",
            (),
            {
                "manifest_path": tmp_path / "m.json",
                "exe_hash": "deadbeef00000000",
                "exe_path": tmp_path / "fake_cpu_exe",
                "runtime_param_layout": (),
                "total_runtime_params_u32": 0,
                "ff_bits": 0,
                "comb_cells": 0,
            },
        )()

    def _fake_execute_compiled_cpu(*args, **kwargs):
        captured_nt.append(int(kwargs.get("num_threads", -1)))
        return type("FakeBenchRes", (), {"passed": True, "output_sigs": None})()

    monkeypatch.setattr(cpu_runner_mod, "compile_bench_cpu", _fake_compile_bench_cpu)
    monkeypatch.setattr(cpu_runner_mod, "execute_compiled_cpu", _fake_execute_compiled_cpu)
    tb.run(backend="cpu", instances=4, cycles=8, num_threads=4, return_sigs=True)
    assert captured_nt == [4]


def test_rtljet_toml_strict_key_validation_and_profile_params(tmp_path: Path) -> None:
    # 1. Valid schema_version=1 and [profiles.<name>.params]
    good = tmp_path / "good"
    good.mkdir()
    (good / "rtljet.toml").write_text(
        'schema_version = 1\n'
        '[project]\nname = "good"\nentry = "tb/bench.py"\n\n'
        '[profiles.default]\nbackend = "auto"\ninstances = 16\ncycles = 32\n\n'
        '[profiles.default.params]\nbug_en = true\nmode_tag = "fast"\n\n'
        '[benchmark]\ngpu_instances = 65536\ncpu_instances = 128\ncycles = 32\n',
        encoding="utf-8",
    )
    cfg = load_project_config(good)
    assert cfg.profiles["default"].params == {"bug_en": True, "mode_tag": "fast"}
    assert cfg.benchmark.gpu_instances == 65536

    # 2. Common typo in [benchmark]: `instances` instead of `gpu_instances` -> crisp suggestion
    bad_bench = tmp_path / "bad_bench"
    bad_bench.mkdir()
    (bad_bench / "rtljet.toml").write_text(
        '[project]\nname = "b"\nentry = "tb/bench.py"\n[benchmark]\ninstances = 65536\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match=r"RTLJ_PROJECT_CONFIG_INVALID.*'instances'.*gpu_instances"):
        load_project_config(bad_bench)

    # 3. Unknown key in [profiles.default] suggests using [profiles.<name>.params]
    bad_prof = tmp_path / "bad_prof"
    bad_prof.mkdir()
    (bad_prof / "rtljet.toml").write_text(
        '[project]\nname = "p"\nentry = "tb/bench.py"\n[profiles.default]\nwave = "a.vcd"\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match=r"RTLJ_PROJECT_CONFIG_INVALID.*'wave'.*waveform.*params"):
        load_project_config(bad_prof)

    # 4. Unknown top-level section & unsupported schema_version
    bad_top = tmp_path / "bad_top"
    bad_top.mkdir()
    (bad_top / "rtljet.toml").write_text(
        '[project]\nname = "t"\nentry = "tb/bench.py"\n[bench]\ngpu_instances = 1024\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match=r"RTLJ_PROJECT_CONFIG_INVALID.*'bench'.*benchmark"):
        load_project_config(bad_top)

    bad_ver = tmp_path / "bad_ver"
    bad_ver.mkdir()
    (bad_ver / "rtljet.toml").write_text(
        'schema_version = 99\n[project]\nname = "v"\nentry = "tb/bench.py"\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match=r"RTLJ_PROJECT_CONFIG_INVALID.*schema_version"):
        load_project_config(bad_ver)

    # 5. Built-in dma-ctrl example uses [profiles.bug.params]
    dma_dir = tmp_path / "dma_params_check"
    init_project(dma_dir, template="dma-ctrl")
    dma_cfg = load_project_config(dma_dir)
    assert dma_cfg.profiles["bug"].params.get("bug_stall_corrupt") is True


def test_cli_uniform_out_dir_and_json_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from rtljet.cli import build_parser

    parser = build_parser()
    # 1. `-o` and `--out-dir` accepted consistently by compile, run, and benchmark (plus `--out` on compile)
    a_c1 = parser.parse_args(["compile", "a.sv", "--top", "t", "-o", "out1"])
    a_c2 = parser.parse_args(["compile", "a.sv", "--top", "t", "--out-dir", "out2"])
    a_c3 = parser.parse_args(["compile", "a.sv", "--top", "t", "--out", "out3"])
    assert (a_c1.out, a_c2.out, a_c3.out) == ("out1", "out2", "out3")

    a_r1 = parser.parse_args(["run", "-o", "r1", "--json"])
    a_r2 = parser.parse_args(["run", "--out-dir", "r2", "--json-out", "rep.json"])
    assert (a_r1.out_dir, a_r1.json) == ("r1", True)
    assert (a_r2.out_dir, a_r2.json_out) == ("r2", "rep.json")

    a_b1 = parser.parse_args(["benchmark", "-o", "b1", "--json"])
    a_b2 = parser.parse_args(["bench", "--out-dir", "b2", "--json-out", "bench.json"])
    assert (a_b1.out_dir, a_b1.json) == ("b1", True)
    assert (a_b2.out_dir, a_b2.json_out) == ("b2", "bench.json")

    # 2. `rtljet info --json` outputs valid structured JSON
    assert cli_main(["info", "--json"]) == 0
    info_data = json.loads(capsys.readouterr().out)
    assert info_data["version"]
    assert "yosys" in info_data["tools"]
    assert "cpu" in info_data

    # 3. `rtljet run <proj> --list-profiles --json` outputs valid structured JSON
    proj = tmp_path / "lp_proj"
    init_project(proj, template="starter")
    capsys.readouterr()
    assert cli_main(["run", str(proj), "--list-profiles", "--json"]) == 0
    lp_data = json.loads(capsys.readouterr().out)
    assert lp_data["default_profile"] == "default"
    assert "default" in lp_data["profiles"]


def test_benchmark_zero_config_suite_mode_and_auto_install_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import rtljet.project as proj_mod

    # 1. Auto-install guard: when tools are missing, auto_install=False fails fast; auto_install=True invokes install_toolchain
    monkeypatch.setattr(proj_mod, "find_tool", lambda _name: None)
    with pytest.raises(ProjectError, match=r"RTLJ_BENCHMARK_TOOLCHAIN_MISSING"):
        proj_mod._ensure_benchmark_toolchain(auto_install=False, show_progress=False)

    called: list[bool] = []
    monkeypatch.setattr(proj_mod, "install_toolchain", lambda **kw: called.append(True))
    assert proj_mod._ensure_benchmark_toolchain(auto_install=True, show_progress=False) is True
    assert called == [True]
    monkeypatch.undo()

    # 2. Running `rtljet benchmark` outside any project directory executes built-in showcase suite
    empty_dir = tmp_path / "empty_cwd"
    empty_dir.mkdir()
    out_json = tmp_path / "suite_out.json"
    monkeypatch.chdir(empty_dir)
    capsys.readouterr()
    rc = cli_main(
        [
            "benchmark",
            "--cases",
            "viterbi",
            "--tag",
            "smoke-suite",
            "--cpu-only",
            "--cpu-instances",
            "4",
            "--cycles",
            "32",
            "--repeats",
            "1",
            "--no-auto-install",
            "--json-out",
            str(out_json),
            "--json",
        ]
    )
    assert rc == 0
    suite_data = json.loads(capsys.readouterr().out)
    assert suite_data["schema_version"] == 1
    assert suite_data["suite"] is True
    assert suite_data["tag"] == "smoke-suite"
    assert "viterbi" in suite_data["cases"]
    assert suite_data["cases"]["viterbi"]["cpu_1t"]["passed"] is True
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["tag"] == "smoke-suite"


def test_cpu_in_process_pure_sim_timing_both_paths(tmp_path: Path) -> None:
    """Verify both Bench CPU (`sim_elapsed_ms`) and raw-RTL Verilator (`# sim_elapsed_ms`)
    report positive in-process simulation timings excluding process launch & result I/O."""
    import time

    from rtljet.compiler import compile_design
    from rtljet.project import _run_raw_verilator_slice_timed, benchmark_project
    from rtljet.repro.verilator import _build_verilator_sim

    # 1. Bench CPU path (viterbi): in-process steady_clock sim_elapsed_ms <= outer subprocess wall time
    vit_dir = tmp_path / "vit_timing"
    init_project(vit_dir, template="viterbi")
    t_wall0 = time.perf_counter()
    bres_vit = benchmark_project(vit_dir, cpu_instances=16, cycles=64, cpu_threads=1, cpu_only=True)
    wall_vit_ms = (time.perf_counter() - t_wall0) * 1000.0
    assert bres_vit.cpu_1t.passed is True
    assert bres_vit.cpu_1t.elapsed_ms > 0.0
    assert bres_vit.cpu_1t.elapsed_ms < wall_vit_ms

    # 2. Raw-RTL CPU path (cipher): harness emits `# sim_elapsed_ms <val>` and benchmark_project consumes it
    cip_dir = tmp_path / "cip_timing"
    init_project(cip_dir, template="cipher")
    art = compile_design(
        [],
        filelists_rel=[cip_dir / "rtl" / "design.f"],
        top="arx_cipher_pipe",
        out_dir=cip_dir / "build",
        mode="bitsliced",
    )
    manifest = json.loads(art.manifest.read_text(encoding="utf-8"))
    exe_path, _ = _build_verilator_sim(manifest, cip_dir / "build", trace_fmt=None)
    raw_out = cip_dir / "raw_timed.txt"
    t_raw0 = time.perf_counter()
    sigs, sim_ms = _run_raw_verilator_slice_timed(str(exe_path), 0, 16, 128, 42, raw_out, num_threads=1)
    wall_raw_ms = (time.perf_counter() - t_raw0) * 1000.0
    assert len(sigs) == 16
    assert sim_ms is not None and sim_ms > 0.0
    assert sim_ms <= wall_raw_ms + 1.0
    first_line = raw_out.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("# sim_elapsed_ms ")

    bres_cip = benchmark_project(cip_dir, cpu_instances=16, cycles=128, cpu_threads=2, cpu_only=True)
    assert bres_cip.cpu_1t.elapsed_ms > 0.0
    assert bres_cip.cpu_mt is not None and bres_cip.cpu_mt.elapsed_ms > 0.0


