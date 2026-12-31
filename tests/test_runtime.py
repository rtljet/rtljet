"""GPU batch runtime unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.runtime.cuda import (
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
)
from rtljet.runtime.runner import parse_jit_stats
from rtljet.toolchain import find_tool

COUNTER_SV = """
module toy_counter (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] step,
    output logic [7:0] count
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            count <= 8'h00;
        else if (en)
            count <= count + step;
    end
endmodule
"""

HAS_FULL_GPU_STACK = bool(
    find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu()
)


def test_cuda_func_attribute_abi_constants() -> None:
    assert CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES == 1
    assert CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES == 2
    assert CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 3
    assert CU_FUNC_ATTRIBUTE_NUM_REGS == 4


def test_parse_jit_stats() -> None:
    sample = (
        "ptxas info    : Compiling entry function 'rtljet_sim_batch' for 'sm_89'\n"
        "ptxas info    : Function properties for rtljet_sim_batch\n"
        "    512 bytes stack frame, 384 bytes spill stores, 416 bytes spill loads\n"
        "ptxas info    : Used 160 registers, 16384 bytes smem, 368 bytes cmem[0]\n"
    )
    st = parse_jit_stats(sample)
    assert st["registers"] == 160
    assert st["spill_stores"] == 384
    assert st["spill_loads"] == 416
    assert st["stack_bytes"] == 512


@pytest.mark.skipif(not HAS_FULL_GPU_STACK, reason="Requires yosys + LLVM + NVIDIA GPU")
def test_python_api_bitsliced_and_word_determinism(tmp_path: Path) -> None:
    sv = tmp_path / "toy_counter.sv"
    sv.write_text(COUNTER_SV, encoding="utf-8")

    # 1. Bit-sliced mode (auto-selected for 8 FFs), including non-multiple-of-32 instance count
    sim_bs = rtljet.compile(sv, top="toy_counter", out_dir=tmp_path / "bs")
    assert sim_bs.mode == "bitsliced"
    r1 = sim_bs.run(instances=100, cycles=200, seed=42)
    r2 = sim_bs.run(instances=100, cycles=200, seed=42)
    r3 = sim_bs.run(instances=100, cycles=200, seed=99)
    assert len(r1.signatures) == 100
    assert r1.signatures == r2.signatures
    assert r1.xor_checksum == r2.xor_checksum
    assert r1.xor_checksum != r3.xor_checksum
    assert r1.gcycles_per_sec > 0.0

    # 2. Word-level mode
    sim_w = rtljet.compile(sv, top="toy_counter", mode="word", out_dir=tmp_path / "word")
    assert sim_w.mode == "word"
    rw1 = sim_w.run(instances=256, cycles=200, seed=42)
    rw2 = sim_w.run(instances=256, cycles=200, seed=42)
    assert rw1.signatures == rw2.signatures
    assert rw1.xor_checksum != 0

    # 3. Warp-kway mode + block_size guard
    sim_kw = rtljet.compile(sv, top="toy_counter", mode="warp-kway", kway=2, out_dir=tmp_path / "kw")
    assert sim_kw.mode == "warp-kway"
    rkw = sim_kw.run(instances=45, cycles=100, seed=7)
    assert len(rkw.signatures) == 45
    with pytest.raises(ValueError):
        rtljet.run_batch(sim_kw.manifest_path, instances=64, cycles=10, block_size=256)


def test_cuda_driver_probe_jit_error_hints_and_cli_info_gpu_display(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import rtljet.cli as cli_mod
    from rtljet.cli import main as cli_main
    from rtljet.runtime.cuda import (
        CUDA_ERROR_INVALID_PTX,
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
        CudaDeviceInfo,
        _extract_ptx_header_meta,
        _format_cuda_driver_version,
        _format_jit_load_error,
    )

    assert _format_cuda_driver_version(12080) == "12.8"
    assert _format_cuda_driver_version(0) is None
    dev = CudaDeviceInfo(
        device_id=0,
        name="NVIDIA GeForce RTX 4060 Ti",
        sm_major=8,
        sm_minor=9,
        sm_count=34,
        total_mem_bytes=16 * (1024**3),
        driver_version=12080,
    )
    assert dev.driver_cuda_version == "12.8"

    ver, tgt = _extract_ptx_header_meta(b"// header\n.version 8.7\n.target sm_120\n.address_size 64\n")
    assert ver == "8.7" and tgt == "sm_120"

    msg_222 = _format_jit_load_error(
        CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
        jit_err="",
        drv_err="the provided PTX was compiled with an unsupported toolchain.",
        ptx_ver="8.7",
        ptx_target="sm_120",
        driver_version=12040,
    )
    assert "RTLJ_CUDA_UNSUPPORTED_PTX_VERSION" in msg_222
    assert "target=sm_120" in msg_222 and "ptx=8.7" in msg_222
    assert "installed CUDA driver=12.4" in msg_222
    assert "Upgrade your NVIDIA GPU driver" in msg_222

    msg_218_old = _format_jit_load_error(
        CUDA_ERROR_INVALID_PTX,
        jit_err="Feature 'lop3' requires sm_50",
        drv_err="",
        ptx_ver="6.0",
        ptx_target="sm_35",
        driver_version=11040,
    )
    assert "RTLJ_CUDA_UNSUPPORTED_ARCH" in msg_218_old

    # CLI `rtljet info` renders supported GPU, unsupported sm_35 warning, and missing GPU cleanly
    monkeypatch.setattr(
        cli_mod,
        "_probe_cuda_status",
        lambda: {"gpu": dev, "driver_version": 12080, "driver_cuda_version": "12.8", "error": None},
    )
    assert cli_main(["info"]) == 0
    out_ok = capsys.readouterr().out
    assert "NVIDIA GeForce RTX 4060 Ti (sm_89, 34 SMs, 16.0 GiB, CUDA driver 12.8)" in out_ok
    assert "unsupported" not in out_ok

    kepler = CudaDeviceInfo(
        device_id=0,
        name="NVIDIA Tesla K40",
        sm_major=3,
        sm_minor=5,
        sm_count=15,
        total_mem_bytes=12 * (1024**3),
        driver_version=11040,
    )
    monkeypatch.setattr(
        cli_mod,
        "_probe_cuda_status",
        lambda: {"gpu": kepler, "driver_version": 11040, "driver_cuda_version": "11.4", "error": None},
    )
    assert cli_main(["info"]) == 0
    out_old = capsys.readouterr().out
    assert "NVIDIA Tesla K40 (sm_35" in out_old and "[unsupported: requires sm_50+]" in out_old

    monkeypatch.setattr(
        cli_mod,
        "_probe_cuda_status",
        lambda: {
            "gpu": None,
            "driver_version": 0,
            "driver_cuda_version": None,
            "error": "Could not load libcuda.so.1 (no NVIDIA driver found)",
        },
    )
    assert cli_main(["info"]) == 0
    out_none = capsys.readouterr().out
    assert "gpu          not found" in out_none
