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
        "CoverHandle",
        "CoverageWitness",
        "EffectivenessReport",
        "FullRandom",
        "KernelRef",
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
        "debug_log",
        "i8",
        "i16",
        "i32",
        "i64",
        "kernel",
        "seq_helper",
        "sequencer",
        "tick",
        "u1",
        "u8",
        "u16",
        "u32",
        "u64",
    }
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
