"""CI smoke tests ensuring all public runnable examples stay green across releases."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from rtljet import detect_gpu, inspect_design
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
_HAS_CPU_TOOLS = bool(find_yosys() and find_verilator() and find_tool("opt") and find_tool("llc") and find_tool("g++"))
_HAS_GPU_TOOLS = bool(_HAS_CPU_TOOLS and detect_gpu())


def _run_example(rel_script: str, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    script = EXAMPLES_DIR / rel_script
    assert script.is_file(), f"Missing example script: {script}"
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.skipif(not _HAS_CPU_TOOLS, reason="Requires yosys + verilator + LLVM + g++")
def test_examples_cpu_smoke(tmp_path: Path) -> None:
    # 01: Counter First Bench (CPU pass + bug-inject fail & VCD/tape repro)
    p1 = _run_example("01_counter_first_bench/bench.py", ["--backend", "cpu", "--instances", "4", "--cycles", "128"], cwd=tmp_path)
    assert p1.returncode == 0, p1.stderr + p1.stdout
    assert "passed=True" in p1.stdout

    vcd_out = tmp_path / "ex01_bug.vcd"
    p1_bug = _run_example(
        "01_counter_first_bench/bench.py",
        ["--backend", "cpu", "--instances", "128", "--cycles", "128", "--inject-bug", "--repro-out", str(vcd_out)],
        cwd=tmp_path,
    )
    assert p1_bug.returncode == 1, p1_bug.stderr + p1_bug.stdout
    assert "passed=False" in p1_bug.stdout and "parity_ok=True" in p1_bug.stdout
    assert vcd_out.is_file() and vcd_out.with_suffix(".tape").is_file()

    # 02: CRC64 Stream (CPU-only hosts still validate slang filelist & inspectability)
    rep = inspect_design(
        filelists_rel=[EXAMPLES_DIR / "02_crc64_stream" / "rtl" / "crc64_ip.f"],
        top="crc64_stream",
        frontend="slang",
    )
    assert rep.module == "crc64_stream" and rep.capabilities["word"]["tape_repro"]

    # 03: APB4 stdlib sequencer + slave BFM (CPU)
    p3 = _run_example("03_apb3_sram_bfm/bench.py", ["--backend", "cpu", "--instances", "4", "--cycles", "64"], cwd=tmp_path)
    assert p3.returncode == 0, p3.stderr + p3.stdout
    assert "passed=True" in p3.stdout

    # 04: Wireless compile-once SNR sweep (CPU)
    p4 = _run_example("04_viterbi_snr_sweep/bench.py", ["--backend", "cpu", "--instances", "16", "--cycles", "240"], cwd=tmp_path)
    assert p4.returncode == 0, p4.stderr + p4.stdout
    assert "Eb/N0=+6.0 dB" in p4.stdout


@pytest.mark.skipif(not _HAS_GPU_TOOLS, reason="Requires NVIDIA GPU + full toolchain")
def test_examples_gpu_smoke(tmp_path: Path) -> None:
    p1 = _run_example("01_counter_first_bench/bench.py", ["--backend", "gpu", "--instances", "1024", "--cycles", "128"], cwd=tmp_path)
    assert p1.returncode == 0, p1.stderr + p1.stdout
    assert "passed=True" in p1.stdout

    p2 = _run_example("02_crc64_stream/bench.py", ["--backend", "gpu", "--instances", "1024", "--frames", "4"], cwd=tmp_path)
    assert p2.returncode == 0, p2.stderr + p2.stdout
    assert "passed=True" in p2.stdout

    p3 = _run_example("03_apb3_sram_bfm/bench.py", ["--backend", "gpu", "--instances", "512", "--cycles", "64"], cwd=tmp_path)
    assert p3.returncode == 0, p3.stderr + p3.stdout
    assert "passed=True" in p3.stdout

    p4 = _run_example("04_viterbi_snr_sweep/bench.py", ["--backend", "gpu", "--instances", "1024", "--cycles", "240"], cwd=tmp_path)
    assert p4.returncode == 0, p4.stderr + p4.stdout
    assert "Eb/N0=+6.0 dB" in p4.stdout
