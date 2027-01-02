"""Public package contract tests for the rtljet v0.1.0 release surface."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import rtljet
from rtljet import compiler, frontend, repro, runtime, stdlib, toolchain, verify

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def test_version_is_valid_semver() -> None:
    assert isinstance(rtljet.__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[a-zA-Z0-9.\-+]+)?", rtljet.__version__)


def test_public_all_surface_is_explicit_and_importable() -> None:
    exported = list(rtljet.__all__)
    assert exported, "rtljet.__all__ must not be empty"
    assert len(exported) == len(set(exported)), "Duplicate symbols in rtljet.__all__"
    assert exported == sorted(exported), "Keep rtljet.__all__ sorted for clear API diffs"

    for sym in exported:
        assert sym == "__version__" or not sym.startswith("_"), (
            f"Private symbol {sym!r} must not be exported in rtljet.__all__"
        )
        assert hasattr(rtljet, sym), f"Exported symbol {sym!r} is missing from rtljet"

    # Slim top-level Tier-1 surface (40 symbols): keep low-level structs/helpers in submodules
    assert set(exported) == {
        "ActorModel",
        "Array",
        "Bench",
        "InputConstraint",
        "RandomBits",
        "RandomWords",
        "RefModel",
        "State",
        "__version__",
        "await_until",
        "bfm",
        "check",
        "check_eq",
        "comb",
        "compile",
        "compiler",
        "debug_log",
        "detect_gpu",
        "frontend",
        "i8",
        "i16",
        "i32",
        "i64",
        "inspect_design",
        "record_metric",
        "ref_model",
        "repro",
        "run",
        "runtime",
        "seq_task",
        "sequencer",
        "stdlib",
        "tick",
        "toolchain",
        "u1",
        "u8",
        "u16",
        "u32",
        "u64",
        "verify",
    }

    assert set(frontend.__all__) == {
        "FrontendSynthesisError",
        "InspectReport",
        "inspect_design",
        "inspect_netlist",
    }
    assert set(compiler.__all__) == {
        "CompileArtifacts",
        "EmitResult",
        "InputConstraint",
        "StreamMatrix",
        "assemble_ptx_to_cubin",
        "compile_design",
        "compile_ir_to_ptx",
        "emit_bitsliced_ir",
        "emit_warp_kway_ir",
        "emit_word_ir",
    }
    assert set(runtime.__all__) == {
        "CompiledSimulation",
        "CudaContext",
        "CudaDeviceInfo",
        "CudaError",
        "RunResult",
        "detect_gpu",
        "run_batch",
    }
    assert set(repro.__all__) == {
        "ParityReport",
        "PortMismatch",
        "ReproResult",
        "TapeDiffResult",
        "TapeHeader",
        "TapeMinimizeResult",
        "TapePortSchema",
        "TapeReproResult",
        "diff_tape_rtl",
        "export_gpu_tape",
        "make_cpu_actor_predicate",
        "make_diff_predicate",
        "make_verilator_assert_predicate",
        "minimize_tape",
        "read_tape",
        "replay_tape_verilator",
        "reproduce_from_tape",
        "reproduce_seed",
        "verify_parity",
        "write_tape",
    }
    assert set(stdlib.__all__) == {
        "apb3",
        "apb3_master_ports",
        "apb3_ports",
        "apb_poll",
        "apb_read",
        "apb_read64",
        "apb_read64_strb",
        "apb_read_strb",
        "apb_write",
        "apb_write64",
        "apb_write64_strb",
        "apb_write_strb",
        "attach_apb3_protocol_checks",
        "attach_axi4_lite_protocol_checks",
        "attach_axis_protocol_checks",
        "attach_sram_protocol_checks",
        "attach_valid_ready_checks",
        "axi4_lite",
        "axi4_lite_master_ports",
        "axi4_lite_ports",
        "axi4_stream",
        "axil_read",
        "axil_read64",
        "axil_write",
        "axil_write64",
        "axil_write64_skewed",
        "axil_write_skewed",
        "axis_ports",
        "make_apb3_slave_mem_bfm",
        "make_axi4_lite_slave_bfm",
        "make_axis_sink_bfm",
        "make_axis_source_bfm",
        "make_fifo_scoreboard_bfm",
        "make_sync_sram_bfm",
        "scoreboard",
        "scoreboard_ports",
        "sram",
        "sram_ports",
    }
    assert stdlib.__all__ == sorted(stdlib.__all__), "Keep rtljet.stdlib.__all__ sorted"
    assert set(verify.__all__) == {
        "ActorFaultDesc",
        "ActorMeta",
        "ActorModel",
        "ActorPortField",
        "Array",
        "ArrayType",
        "Bench",
        "BenchFailRecord",
        "BenchResult",
        "CombRef",
        "CompiledBench",
        "CoverHandle",
        "CoverageWitness",
        "CudaScratchPool",
        "EffectivenessReport",
        "FullRandom",
        "InspectBlockedError",
        "KernelRef",
        "LineCoverageReport",
        "Mask",
        "RandomBits",
        "RandomWords",
        "Range",
        "RefModel",
        "ScalarType",
        "SeqHandle",
        "SeqHelperRef",
        "State",
        "VerificationIR",
        "Weighted",
        "await_until",
        "bfm",
        "check",
        "check_eq",
        "comb",
        "debug_log",
        "i8",
        "i16",
        "i32",
        "i64",
        "ref_model",
        "record_metric",
        "seq_task",
        "sequencer",
        "tick",
        "u1",
        "u8",
        "u16",
        "u32",
        "u64",
    }
    import rtljet.plugins as plugins_mod

    assert set(plugins_mod.__all__) == {
        "PLUGIN_API_VERSION",
        "PLUGIN_ENTRY_POINT_GROUP",
        "BasePlugin",
        "PluginContext",
        "PluginOrder",
        "PluginTarget",
        "RTLJetPlugin",
        "discover_plugins",
        "implements_transform_netlist",
        "load_plugins_from_names",
        "resolve_plugins",
    }
    assert plugins_mod.PLUGIN_API_VERSION == 1
    assert plugins_mod.PLUGIN_ENTRY_POINT_GROUP == "rtljet.plugins"
    for excluded in ("Awgn", "BLECodedPhy", "Bsc", "RewardVector", "VerifySpec", "GoldenIR", "run_verify"):
        assert not hasattr(verify, excluded), f"Excluded symbol {excluded!r} leaked into rtljet.verify"
        assert not hasattr(rtljet, excluded), f"Excluded symbol {excluded!r} leaked into rtljet"
    assert "ToolchainError" in toolchain.__all__
    assert "install_toolchain" in toolchain.__all__


def test_py_typed_marker_and_apache_license_present() -> None:
    pkg_dir = Path(rtljet.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()

    license_path = PACKAGE_ROOT / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text


def test_zero_runtime_dependencies_in_pyproject() -> None:
    raw = (PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        project = tomllib.loads(raw)["project"]
        assert project["name"] == "rtljet"
        assert project["version"] == rtljet.__version__
        assert project["dependencies"] == []
    else:
        assert 'name = "rtljet"' in raw
        assert f'version = "{rtljet.__version__}"' in raw
        assert "dependencies = []" in raw


def test_package_resolves_from_public_root() -> None:
    expected_init = (PACKAGE_ROOT / "src" / "rtljet" / "__init__.py").resolve()
    actual_init = Path(rtljet.__file__).resolve()
    assert actual_init == expected_init


def test_cli_entrypoint_version() -> None:
    import shutil

    candidates = [
        Path(sys.executable).parent / "rtljet",
        Path(sys.executable).parent / "rtljet.exe",
        Path(sys.executable).parent / "Scripts" / "rtljet.exe",
    ]
    cli_exe: Path | None = next((p for p in candidates if p.is_file()), None)
    if cli_exe is None:
        which_exe = shutil.which("rtljet")
        if which_exe:
            cli_exe = Path(which_exe)
    if cli_exe is None:
        return
    proc = subprocess.run([str(cli_exe), "--version"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert f"rtljet {rtljet.__version__}" in proc.stdout


def test_cli_stability_surface_contract() -> None:
    """Lock public CLI commands, aliases, uniform core flags, and sync with docs/stability-contract.md."""
    import argparse

    from rtljet.cli import build_parser

    contract_path = PACKAGE_ROOT / "docs" / "stability-contract.md"
    assert contract_path.is_file(), "Public docs/stability-contract.md must be present"
    contract_text = contract_path.read_text(encoding="utf-8")

    parser = build_parser()
    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    cmds = sub_actions[0].choices

    required_cmds = {
        "init",
        "info",
        "inspect",
        "compile",
        "run",
        "benchmark",
        "bench",
        "repro",
        "diff",
        "minimize",
        "toolchain",
    }
    assert required_cmds.issubset(set(cmds.keys()))

    # Bidirectional check: every live top-level command must be documented in stability-contract.md
    for cname in sorted(cmds.keys()):
        if cname == "bench":
            assert "`bench`" in contract_text, "CLI alias `bench` missing from docs/stability-contract.md"
        else:
            assert f"`rtljet {cname}`" in contract_text, (
                f"CLI command `rtljet {cname}` missing from docs/stability-contract.md"
            )

    def _opt_strings(subparser: argparse.ArgumentParser) -> set[str]:
        opts: set[str] = set()
        for act in subparser._actions:
            opts.update(act.option_strings)
        return opts

    # Uniform `-o` / `--out-dir` on directory-emitting commands
    for cname in ("compile", "run", "benchmark"):
        opts = _opt_strings(cmds[cname])
        assert {"-o", "--out-dir"}.issubset(opts), f"`rtljet {cname}` missing -o/--out-dir"

    # Uniform frontend clock/reset flags on inspect & compile
    for cname in ("inspect", "compile"):
        opts = _opt_strings(cmds[cname])
        assert {
            "--top",
            "-f",
            "--filelist",
            "-F",
            "--filelist-rel",
            "--frontend",
            "--clock",
            "--clock-alias",
            "--reset",
            "--reset-alias",
            "--reset-active-low",
            "--reset-active-high",
        }.issubset(opts), f"`rtljet {cname}` missing core frontend clock/reset flags"

    # Uniform `--wave` / `--waveform` on waveform-emitting commands
    for cname in ("run", "repro"):
        opts = _opt_strings(cmds[cname])
        assert {"--wave", "--waveform"}.issubset(opts), f"`rtljet {cname}` missing --wave/--waveform"

    # Uniform `--json` (stdout) across ALL 9 non-toolchain top-level commands
    for cname in ("init", "info", "inspect", "compile", "run", "benchmark", "repro", "diff", "minimize"):
        assert "--json" in _opt_strings(cmds[cname]), f"`rtljet {cname}` missing --json"

    # `--json-out` (file) on execution/benchmark commands
    for cname in ("run", "benchmark"):
        assert "--json-out" in _opt_strings(cmds[cname]), f"`rtljet {cname}` missing --json-out"

    # Toolchain subcommands bidirectional check
    tc_subs = [a for a in cmds["toolchain"]._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(tc_subs) == 1
    tc_cmds = tc_subs[0].choices
    assert {"install", "status", "env"}.issubset(set(tc_cmds.keys()))
    for sub_name in sorted(tc_cmds.keys()):
        assert f"`{sub_name}`" in contract_text, (
            f"CLI subcommand `rtljet toolchain {sub_name}` missing from docs/stability-contract.md"
        )
    assert "--json" in _opt_strings(tc_cmds["install"])
    assert "--json" in _opt_strings(tc_cmds["status"])


def test_toml_schema_and_actor_abi_contract_in_sync() -> None:
    """Ensure rtljet.toml schema whitelists and Actor C-ABI constants match docs/stability-contract.md."""
    from rtljet.project import (
        PROJECT_TOML_BENCHMARK_KEYS,
        PROJECT_TOML_PROFILE_KEYS,
        PROJECT_TOML_PROJECT_KEYS,
        PROJECT_TOML_SCHEMA_VERSION,
        PROJECT_TOML_TOP_KEYS,
    )
    from rtljet.verify.actor import (
        ACTOR_CTX_ALIGN,
        ACTOR_FAULT_BAD_STATE,
        ACTOR_FAULT_CHECK_BASE,
        ACTOR_FAULT_OOB,
        ACTOR_FAULT_TIMEOUT,
        ACTOR_RC_DONE,
        ACTOR_RC_OK,
        ACTOR_STD_HEADER_BYTES,
    )

    contract_path = PACKAGE_ROOT / "docs" / "stability-contract.md"
    contract_text = contract_path.read_text(encoding="utf-8")

    # 1. rtljet.toml schema version & every whitelisted key must be documented
    assert f"schema_version = {PROJECT_TOML_SCHEMA_VERSION}" in contract_text
    all_toml_keys = (
        PROJECT_TOML_TOP_KEYS
        | PROJECT_TOML_PROJECT_KEYS
        | PROJECT_TOML_PROFILE_KEYS
        | PROJECT_TOML_BENCHMARK_KEYS
    )
    missing_keys = sorted(k for k in all_toml_keys if f"`{k}`" not in contract_text)
    assert not missing_keys, f"Undocumented rtljet.toml keys in docs/stability-contract.md: {missing_keys}"

    # 2. Actor C-ABI constants locked against accidental breakage
    assert ACTOR_STD_HEADER_BYTES == 48
    assert ACTOR_CTX_ALIGN == 16
    assert (ACTOR_RC_OK, ACTOR_RC_DONE) == (0, 1)
    assert (ACTOR_FAULT_OOB, ACTOR_FAULT_TIMEOUT, ACTOR_FAULT_BAD_STATE, ACTOR_FAULT_CHECK_BASE) == (-1, -2, -3, -16)
    for const_tok in (
        "ACTOR_STD_HEADER_BYTES = 48",
        "ACTOR_CTX_ALIGN = 16",
        "ACTOR_RC_OK",
        "ACTOR_RC_DONE",
        "ACTOR_FAULT_OOB",
        "ACTOR_FAULT_TIMEOUT",
        "ACTOR_FAULT_BAD_STATE",
        "ACTOR_FAULT_CHECK_BASE",
    ):
        assert const_tok in contract_text, f"Actor ABI constant {const_tok!r} missing from stability-contract.md"

    # 3. Monorepo mirror sync gate: docs/reference/stability-contract.md must be byte-identical if present
    monorepo_mirror = PACKAGE_ROOT.parent / "docs" / "reference" / "stability-contract.md"
    if monorepo_mirror.is_file():
        assert monorepo_mirror.read_text(encoding="utf-8") == contract_text, (
            "docs/reference/stability-contract.md drifted from public/docs/stability-contract.md"
        )


def test_diagnostic_code_namespace_contract_across_package() -> None:
    """Every RTLJ_* diagnostic code emitted anywhere in src/rtljet/**/*.py must belong to a
    registered prefix in docs/stability-contract.md."""
    contract_text = (PACKAGE_ROOT / "docs" / "stability-contract.md").read_text(encoding="utf-8")
    registered_prefixes = set(re.findall(r"`(RTLJ_[A-Z0-9]+_)`", contract_text))
    assert len(registered_prefixes) >= 20, "Failed to parse registered RTLJ_* prefixes from stability-contract.md"

    src_root = PACKAGE_ROOT / "src" / "rtljet"
    all_codes: set[str] = set()
    for pyf in src_root.rglob("*.py"):
        all_codes.update(re.findall(r"\bRTLJ_[A-Z0-9_]+\b", pyf.read_text(encoding="utf-8")))

    unregistered = sorted(
        code for code in all_codes if not any(code.startswith(pfx) for pfx in registered_prefixes)
    )
    assert not unregistered, (
        f"Unregistered RTLJ_* diagnostic code prefixes found in src/rtljet: {unregistered}"
    )


def test_compile_and_repro_cli_json_schema(monkeypatch, capsys, tmp_path: Path) -> None:
    """Verify `rtljet compile --json` and `rtljet repro --json` emit stable top-level JSON schemas."""
    import json

    import rtljet.cli as cli_mod
    from rtljet.cli import main as cli_main
    from rtljet.compiler import CompileArtifacts
    from rtljet.repro import ParityReport, ReproResult

    # 1. `rtljet compile --json`
    fake_art = CompileArtifacts(
        top="demo_ip",
        mode="word",
        arch="sm_89",
        kernel_name="rtljet_batch",
        netlist_json=tmp_path / "demo.json",
        llvm_ir=tmp_path / "demo.ll",
        llvm_opt_ir=tmp_path / "demo_O3.ll",
        ptx=tmp_path / "demo.ptx",
        cubin=None,
        manifest=tmp_path / "demo.manifest.json",
        stats={"comb_cells": 10, "dff_cells": 4, "ff_bits": 8, "mem_cells": 0, "pack_words": 1, "uniform_pack_words": 1, "shmem_bytes": 0, "clock_port": "clk", "reset_port": "rst_n", "reset_active_low": True},
    )
    monkeypatch.setattr(cli_mod, "compile_design", lambda *a, **kw: fake_art)
    assert cli_main(["compile", "demo.sv", "--top", "demo_ip", "-o", str(tmp_path), "--json"]) == 0
    comp_json = json.loads(capsys.readouterr().out)
    assert {"top", "mode", "arch", "kernel_name", "ptx", "cubin", "manifest", "stats"}.issubset(comp_json.keys())
    assert comp_json["top"] == "demo_ip"

    # 2. `rtljet repro --json` (single-seed)
    fake_repro = ReproResult(
        module="demo_ip",
        mode="word",
        instance_id=3,
        seed=42,
        cycles=128,
        verilator_sig=0x12345678,
        gpu_sig=0x12345678,
        parity_ok=True,
        waveform_path=tmp_path / "fail.vcd",
    )
    monkeypatch.setattr(cli_mod, "reproduce_seed", lambda *a, **kw: fake_repro)
    assert cli_main(["repro", "demo.manifest.json", "--waveform", str(tmp_path / "fail.vcd"), "--json"]) == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["command"] == "repro"
    assert {
        "command",
        "module",
        "mode",
        "instance_id",
        "seed",
        "cycles",
        "verilator_sig",
        "gpu_sig",
        "parity_ok",
        "waveform",
        "rtl_provenance_verified",
    }.issubset(rep_json.keys())

    # 3. `rtljet repro --verify-parity --json`
    fake_par = ParityReport(
        module="demo_ip",
        mode="word",
        checked_instances=16,
        cycles=64,
        seed=7,
        mismatches=[],
    )
    monkeypatch.setattr(cli_mod, "verify_parity", lambda *a, **kw: fake_par)
    assert cli_main(["repro", "demo.manifest.json", "--verify-parity", "--json"]) == 0
    par_json = json.loads(capsys.readouterr().out)
    assert par_json["command"] == "verify_parity"
    assert par_json["passed"] is True
    assert {
        "command",
        "module",
        "mode",
        "passed",
        "checked_instances",
        "cycles",
        "seed",
        "mismatches",
        "rtl_provenance_verified",
    }.issubset(par_json.keys())


def test_tier1_python_api_signatures_contract() -> None:
    """Lock Tier 1 Python API parameter names, keyword-only discipline, and contract doc presence."""
    import inspect

    from rtljet.verify import (
        ActorModel,
        Bench,
        BenchFailRecord,
        BenchResult,
        CoverageWitness,
        RefModel,
        await_until,
        bfm,
        check,
        check_eq,
        debug_log,
        ref_model,
        seq_task,
        sequencer,
        tick,
    )

    # rtljet.compile & rtljet.run keyword-only stability
    sig_compile = inspect.signature(rtljet.compile)
    for kw in ("top", "out_dir", "mode", "arch", "frontend", "filelists", "filelists_rel", "reset_cycles"):
        assert kw in sig_compile.parameters
        assert sig_compile.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    sig_rtl_run = inspect.signature(rtljet.run)
    for kw in ("instances", "cycles", "seed", "mode", "block_size", "max_registers", "device_id", "warmup"):
        assert kw in sig_rtl_run.parameters
        assert sig_rtl_run.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    # Bench.__init__ & core methods
    sig_bench = inspect.signature(Bench.__init__)
    for kw in ("sources", "top", "mode", "reset_cycles", "stop_on_all_done", "default_undriven", "plugins"):
        assert kw in sig_bench.parameters
        assert sig_bench.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    sig_compile_bench = inspect.signature(Bench.compile)
    for kw in (
        "backend",
        "kway",
        "out_dir",
        "arch",
        "device_id",
        "gpu_info",
        "fast_compile",
        "deadline",
        "inspect_before_compile",
        "trace_fmt",
    ):
        assert kw in sig_compile_bench.parameters
        assert sig_compile_bench.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    sig_run = inspect.signature(Bench.run)
    for kw in ("instances", "cycles", "seed", "backend", "out_dir", "waveform", "warmup", "runtime_params"):
        assert kw in sig_run.parameters
        assert sig_run.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY

    for meth in (
        "attach",
        "seq",
        "drive_stream",
        "drive_ready",
        "drive_const",
        "constrain_input",
        "compare",
        "assert_always",
        "cover",
        "cross",
        "lower",
    ):
        assert callable(getattr(Bench, meth)), f"Bench.{meth} missing"

    # DSL decorators & primitives
    assert inspect.signature(await_until).parameters["timeout"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "drive_ports" in inspect.signature(sequencer).parameters
    assert "observe_ports" in inspect.signature(sequencer).parameters
    for fn in (bfm, seq_task, ref_model, tick, check, check_eq, debug_log):
        assert callable(fn)
    for factory in (RefModel.from_c, ActorModel.from_c, ActorModel.from_llvm, ActorModel.from_sidecar):
        assert callable(factory)

    # Tier 1 result dataclass fields locked against accidental removal/renaming
    assert {
        "passed",
        "failed_instances",
        "total_instances",
        "total_cycles",
        "elapsed_ms",
        "mode",
        "gpu_name",
        "seed",
        "first_fail",
        "coverage",
        "effectiveness",
        "manifest_path",
        "jit_registers",
        "jit_spill_bytes",
        "witnesses",
        "actor_metrics",
        "plugin_outputs",
        "runtime_params",
    }.issubset(set(BenchResult.__dataclass_fields__.keys()))
    assert hasattr(BenchResult, "gcycles_per_sec") and callable(BenchResult.repro)

    assert {
        "artifact_hash",
        "instance_id",
        "seed",
        "fail_cycle",
        "checker_id",
        "checker_name",
        "checker_kind",
        "subcode",
        "reason",
        "actual",
        "expected",
        "manifest_path",
        "runtime_params",
    }.issubset(set(BenchFailRecord.__dataclass_fields__.keys()))
    assert callable(BenchFailRecord.repro)

    assert {
        "cover_name",
        "bin_name",
        "bin_index",
        "cycle",
        "instance_id",
        "seed",
        "artifact_hash",
        "mode",
        "runtime_params",
    }.issubset(set(CoverageWitness.__dataclass_fields__.keys()))
    assert callable(CoverageWitness.to_repro_key) and callable(CoverageWitness.repro)


def test_diff_and_minimize_cli_json_schema(monkeypatch, capsys, tmp_path: Path) -> None:
    """Verify `rtljet diff --json` and `rtljet minimize --json` emit all stability-contract keys."""
    import json

    import rtljet.cli as cli_mod
    from rtljet.cli import main as cli_main
    from rtljet.repro.diff import PortMismatch, TapeDiffResult
    from rtljet.repro.minimize import TapeMinimizeResult

    fake_diff = TapeDiffResult(
        equivalent=False,
        first_mismatch_cycle=3,
        mismatched_ports=(PortMismatch(name="y", width=8, gold_value=1, gate_value=2),),
        cycles_compared=10,
        gold_sig=0x11111111,
        gate_sig=0x22222222,
        tape_path=tmp_path / "fail.tape",
        check_reset_cycles=False,
        ports_compared=("y",),
    )
    monkeypatch.setattr(cli_mod, "diff_tape_rtl", lambda *a, **kw: fake_diff)
    rc = cli_main(
        ["diff", str(tmp_path / "fail.tape"), "g.json", "t.json", "--json"]
    )
    assert rc == 1
    diff_json = json.loads(capsys.readouterr().out)
    assert {
        "equivalent",
        "first_mismatch_cycle",
        "mismatched_ports",
        "checked_cycles",
        "ports_compared",
        "cycles_compared",
    }.issubset(diff_json.keys())
    assert diff_json["checked_cycles"] == 10
    assert diff_json["ports_compared"] == ["y"]

    gate_m = tmp_path / "gate.manifest.json"
    gate_m.write_text('{"module": "dut", "reset_port": "rst"}\n', encoding="utf-8")
    fake_min = TapeMinimizeResult(
        original_cycles=100,
        minimized_cycles=4,
        zeroed_ports=("b",),
        zeroed_bits=2,
        evaluations=11,
        out_tape=tmp_path / "min.tape",
        original_active_ports=3,
        minimized_active_ports=2,
    )
    monkeypatch.setattr(cli_mod, "make_diff_predicate", lambda *a, **kw: (lambda _p: True))
    monkeypatch.setattr(cli_mod, "minimize_tape", lambda *a, **kw: fake_min)
    rc = cli_main(
        [
            "minimize",
            str(tmp_path / "fail.tape"),
            "--gold",
            str(gate_m),
            "--gate",
            str(gate_m),
            "-o",
            str(tmp_path / "min.tape"),
            "--json",
        ]
    )
    assert rc == 0
    min_json = json.loads(capsys.readouterr().out)
    assert {
        "out_tape",
        "original_cycles",
        "minimized_cycles",
        "original_active_ports",
        "minimized_active_ports",
        "predicate_calls",
        "evaluations",
    }.issubset(min_json.keys())
    assert min_json["original_active_ports"] == 3
    assert min_json["minimized_active_ports"] == 2
    assert min_json["predicate_calls"] == 11
