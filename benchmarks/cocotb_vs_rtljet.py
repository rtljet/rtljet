#!/usr/bin/env python3
"""Standalone 3-way benchmark: Verilator + cocotb vs RTLJet CPU (Verilator+LLVM) vs RTLJet GPU.

Demonstrates RTLJet's two-tier speedup on unmodified Verilog/SystemVerilog RTL:
  1. Verilator + cocotb (1T): Python VPI/GPI per-cycle callbacks (pure sim loop, excluding build/startup).
  2. RTLJet CPU (Verilator+LLVM, 1T / all-T): Same Python @bfm/@sequencer statically compiled to native
     Host machine code and linked directly into Verilator (zero VPI overhead).
  3. RTLJet GPU: Exact same Python Bench statically fused into a massively parallel NVPTX64 GPU kernel
     with 0-Diff bit-exact parity against Verilator.

Requirements (kept out of rtljet's zero-dependency runtime):
    pip install rtljet cocotb
    rtljet toolchain install   # or system yosys / verilator / llvm / g++

Usage:
    python benchmarks/cocotb_vs_rtljet.py
    python benchmarks/cocotb_vs_rtljet.py --only viterbi --json-out bench_3way.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from rtljet.project import benchmark_project, init_project

COCOTB_VITERBI_PY = """\
import json
import os
import time
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


def _next_u32(state: int) -> int:
    # Fast deterministic xorshift32 PRNG (pure Python)
    x = state & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


@cocotb.test()
async def bench_viterbi_fec(dut):
    instances = int(os.environ.get("BENCH_INSTANCES", "20"))
    cycles = int(os.environ.get("BENCH_CYCLES", "1000"))
    out_json = Path(os.environ["BENCH_OUT_JSON"])

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    # Warmup reset
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.rx_llr.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)

    t0 = time.perf_counter()
    total_checked = 0
    for inst in range(instances):
        dut.rst_n.value = 0
        dut.in_valid.value = 0
        dut.rx_llr.value = 0
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1

        rng = (0x9E3779B9 ^ (inst + 1) * 0x85EBCA6B) & 0xFFFFFFFF
        phase = 0
        enc_sr = 0
        sym1_bit = 0
        tx_hist = 0
        flip_cd = 0

        for _ in range(cycles):
            await RisingEdge(dut.clk)
            if int(dut.out_valid.value) == 1:
                exp_bit = (tx_hist >> 8) & 1
                got_bit = int(dut.dec_bit.value)
                assert got_bit == exp_bit, f"inst={inst}: got {got_bit} != exp {exp_bit}"
                total_checked += 1

            rng = _next_u32(rng)
            dut.in_valid.value = 1
            if phase == 0:
                inp = rng & 1
                s0 = enc_sr & 1
                s1 = (enc_sr >> 1) & 1
                s2 = (enc_sr >> 2) & 1
                g0 = inp ^ s0 ^ s1 ^ s2
                g1 = inp ^ s1 ^ s2
                enc_sr = ((enc_sr << 1) | inp) & 7
                tx_hist = ((tx_hist << 1) | inp) & 0xFFFFFFFF
                sym = g0
                sym1_bit = g1
                phase = 1
            else:
                sym = sym1_bit
                phase = 0

            mag = 3
            noise_flip = 0
            if flip_cd > 0:
                flip_cd -= 1
            elif ((rng >> 8) & 31) == 0:
                noise_flip = 1
                mag = 1
                flip_cd = 16
            else:
                mag = 2 if (((rng >> 16) & 3) == 0) else 3

            eff_sym = sym ^ noise_flip
            dut.rx_llr.value = (mag & 7) if eff_sym == 1 else ((8 - mag) & 7)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_json.write_text(
        json.dumps(
            {
                "instances": instances,
                "cycles": cycles,
                "total_cycles": instances * cycles,
                "elapsed_ms": elapsed_ms,
                "checked_bits": total_checked,
                "passed": True,
            }
        ),
        encoding="utf-8",
    )
"""

COCOTB_DMA_PY = """\
import json
import os
import time
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

INIT_SRAM_WORDS = [
    (0xA500_0000 | ((i & 0x3F) << 16) | (((i * 37 + 11) & 0xFF) << 8) | ((i ^ 0x5A) & 0xFF))
    for i in range(64)
]


def _next_u32(state: int) -> int:
    x = state & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


@cocotb.test()
async def bench_dma_ctrl(dut):
    instances = int(os.environ.get("BENCH_INSTANCES", "20"))
    out_json = Path(os.environ["BENCH_OUT_JSON"])

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    # Persistent SRAM slave state controlled per-instance via reset flag
    sram_ctx = {"mem": list(INIT_SRAM_WORDS), "rng": 1, "cycles": 0, "active": False}

    async def sram_slave_bfm():
        ready = 1
        rvalid = 0
        rdata = 0
        dut.mem_ready.value = ready
        dut.mem_rvalid.value = rvalid
        dut.mem_rdata.value = rdata
        while True:
            await RisingEdge(dut.clk)
            if not sram_ctx["active"]:
                ready = 1
                rvalid = 0
                rdata = 0
                dut.mem_ready.value = ready
                dut.mem_rvalid.value = rvalid
                dut.mem_rdata.value = rdata
                continue
            sram_ctx["cycles"] += 1
            req = int(dut.mem_req.value)
            we = int(dut.mem_we.value)
            addr = int(dut.mem_addr.value) & 0x3F
            wdata = int(dut.mem_wdata.value) & 0xFFFFFFFF
            if req == 1 and ready == 1:
                if we == 1:
                    sram_ctx["mem"][addr] = wdata
                    rvalid = 0
                else:
                    rdata = sram_ctx["mem"][addr]
                    rvalid = 1
            else:
                rvalid = 0
            sram_ctx["rng"] = _next_u32(sram_ctx["rng"])
            ready = 1 if (sram_ctx["rng"] & 7) >= 3 else 0
            dut.mem_ready.value = ready
            dut.mem_rvalid.value = rvalid
            dut.mem_rdata.value = rdata

    cocotb.start_soon(sram_slave_bfm())

    async def apb_write(addr: int, data: int) -> None:
        dut.psel.value = 1
        dut.penable.value = 0
        dut.pwrite.value = 1
        dut.paddr.value = addr
        dut.pwdata.value = data
        await RisingEdge(dut.clk)
        dut.penable.value = 1
        while True:
            await RisingEdge(dut.clk)
            if int(dut.pready.value) == 1:
                break
        dut.psel.value = 0
        dut.penable.value = 0
        await RisingEdge(dut.clk)

    async def apb_read(addr: int) -> int:
        dut.psel.value = 1
        dut.penable.value = 0
        dut.pwrite.value = 0
        dut.paddr.value = addr
        await RisingEdge(dut.clk)
        dut.penable.value = 1
        while True:
            await RisingEdge(dut.clk)
            if int(dut.pready.value) == 1:
                val = int(dut.prdata.value) & 0xFFFFFFFF
                break
        dut.psel.value = 0
        dut.penable.value = 0
        await RisingEdge(dut.clk)
        return val

    async def dma_start(src: int, dst: int, xfer_len: int) -> None:
        await apb_write(0x00, src)
        await apb_write(0x04, dst)
        await apb_write(0x08, xfer_len)
        await apb_write(0x0C, 1)

    t0 = time.perf_counter()
    for inst in range(instances):
        sram_ctx["active"] = False
        sram_ctx["mem"] = list(INIT_SRAM_WORDS)
        sram_ctx["rng"] = (0x517CC1B7 ^ (inst + 1) * 0x9E3779B9) & 0xFFFFFFFF
        dut.rst_n.value = 0
        dut.psel.value = 0
        dut.penable.value = 0
        dut.pwrite.value = 0
        dut.paddr.value = 0
        dut.pwdata.value = 0
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        sram_ctx["active"] = True

        shadow = list(INIT_SRAM_WORDS)
        seq_rng = (0x12345678 ^ (inst + 1) * 0x27D4EB2D) & 0xFFFFFFFF
        last_dst = 32
        last_len = 4

        # 1. Negative LEN==0 check
        await dma_start(0, 32, 0)
        st_err = await apb_read(0x10)
        assert (st_err & 0x7) == 0x4
        assert int(dut.irq_done.value) == 0
        await apb_write(0x0C, 2)
        st_clr = await apb_read(0x10)
        assert (st_clr & 0x7) == 0x0

        # 2. Three chained randomized bursts
        for t in range(3):
            seq_rng = _next_u32(seq_rng)
            xfer_len = 4 + (seq_rng & 7)
            seq_rng = _next_u32(seq_rng)
            src = seq_rng & 15
            seq_rng = _next_u32(seq_rng)
            dst = 32 + (seq_rng & 3)
            if t == 1:
                src = last_dst
                dst = 48 + (seq_rng & 3)
                xfer_len = last_len
            else:
                last_dst = dst
                last_len = xfer_len

            exp_crc = 0
            for k in range(xfer_len):
                word = shadow[src + k]
                shadow[dst + k] = word
                exp_crc = (((exp_crc << 1) | (exp_crc >> 31)) & 0xFFFFFFFF) ^ word ^ 0x9E3779B9

            await dma_start(src, dst, xfer_len)
            while int(dut.irq_done.value) == 0:
                await RisingEdge(dut.clk)

            status = await apb_read(0x10)
            assert (status & 0x7) == 0x2
            assert ((status >> 4) & 0x1F) == xfer_len
            got_crc = await apb_read(0x14)
            assert got_crc == exp_crc, f"inst={inst} burst={t}: got 0x{got_crc:08x} != exp 0x{exp_crc:08x}"
            if t > 0:
                await apb_write(0x0C, 2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_cycles = sram_ctx["cycles"]
    out_json.write_text(
        json.dumps(
            {
                "instances": instances,
                "cycles": total_cycles // max(1, instances),
                "total_cycles": total_cycles,
                "elapsed_ms": elapsed_ms,
                "passed": True,
            }
        ),
        encoding="utf-8",
    )
"""

COCOTB_CIPHER_PY = """\
import json
import os
import time
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


def _next_u64(state: int) -> int:
    # Fast deterministic splitmix64 step (pure Python)
    x = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


@cocotb.test()
async def bench_arx_cipher(dut):
    instances = int(os.environ.get("BENCH_INSTANCES", "20"))
    cycles = int(os.environ.get("BENCH_CYCLES", "2000"))
    out_json = Path(os.environ["BENCH_OUT_JSON"])

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())

    dut.rst_n.value = 0
    dut.key.value = 0
    dut.pt.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)

    t0 = time.perf_counter()
    sig = 0x811C9DC5
    for inst in range(instances):
        dut.rst_n.value = 0
        dut.key.value = 0
        dut.pt.value = 0
        await RisingEdge(dut.clk)
        await RisingEdge(dut.clk)
        dut.rst_n.value = 1

        rng_k = (0x9E3779B97F4A7C15 ^ ((inst + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        rng_p = (0xD1B54A32D192ED03 ^ ((inst + 1) * 0x94D049BB133111EB)) & 0xFFFFFFFFFFFFFFFF
        for _ in range(cycles):
            rng_k = _next_u64(rng_k)
            rng_p = _next_u64(rng_p)
            dut.key.value = rng_k
            dut.pt.value = rng_p
            await RisingEdge(dut.clk)
            ct = int(dut.ct.value)
            sig = ((sig ^ (ct & 0xFFFFFFFF) ^ ((ct >> 32) & 0xFFFFFFFF)) * 0x01000193) & 0xFFFFFFFF

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_json.write_text(
        json.dumps(
            {
                "instances": instances,
                "cycles": cycles,
                "total_cycles": instances * cycles,
                "elapsed_ms": elapsed_ms,
                "signature": sig,
                "passed": True,
            }
        ),
        encoding="utf-8",
    )
"""


def _get_cocotb_runner():
    try:
        from cocotb_tools.runner import get_runner
    except ImportError:
        try:
            from cocotb.runner import get_runner  # type: ignore[no-redef]
        except ImportError as exc:
            raise SystemExit(
                "cocotb is required to run this standalone 3-way benchmark script.\n"
                "Install it in a separate virtual environment: pip install cocotb"
            ) from exc
    return get_runner("verilator")


def _run_cocotb_case(
    *,
    name: str,
    sv_file: Path,
    top: str,
    test_py: str,
    instances: int,
    cycles: int,
    work_dir: Path,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"test_cocotb_{name.replace('-', '_')}"
    (work_dir / f"{mod_name}.py").write_text(test_py, encoding="utf-8")
    out_json = work_dir / "cocotb_result.json"

    runner = _get_cocotb_runner()
    runner.build(
        sources=[sv_file],
        hdl_toplevel=top,
        build_dir=work_dir / "sim_build",
        build_args=["-Wno-fatal"],
        always=True,
    )
    old_sys_path = list(sys.path)
    sys.path.insert(0, str(work_dir))
    try:
        runner.test(
            hdl_toplevel=top,
            test_module=mod_name,
            build_dir=work_dir / "sim_build",
            extra_env={
                "PYTHONPATH": str(work_dir) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
                "BENCH_INSTANCES": str(instances),
                "BENCH_CYCLES": str(cycles),
                "BENCH_OUT_JSON": str(out_json),
            },
        )
    finally:
        sys.path[:] = old_sys_path

    data = json.loads(out_json.read_text(encoding="utf-8"))
    elapsed_s = data["elapsed_ms"] / 1000.0
    gcyc_s = (data["total_cycles"] / elapsed_s) / 1e9 if elapsed_s > 0 else 0.0
    data["gcycles_per_sec"] = gcyc_s
    data["mcycles_per_sec"] = gcyc_s * 1e3
    data["kcycles_per_sec"] = gcyc_s * 1e6
    return data


def _fmt_rate(gcyc_s: float) -> str:
    if gcyc_s >= 1.0:
        return f"{gcyc_s:.3f} Gcyc/s"
    if gcyc_s >= 1e-3:
        return f"{gcyc_s * 1e3:.2f} Mcyc/s"
    return f"{gcyc_s * 1e6:.1f} kcyc/s"


def main() -> int:
    ap = argparse.ArgumentParser(description="3-way benchmark: Verilator+cocotb vs RTLJet CPU vs RTLJet GPU")
    ap.add_argument(
        "--only",
        choices=["viterbi", "dma-ctrl", "cipher"],
        default=None,
        help="Run only one benchmark case",
    )
    ap.add_argument("--cocotb-instances", type=int, default=20, help="Instances for cocotb timing loop (default: 20)")
    ap.add_argument("--gpu-instances", type=int, default=None, help="Override GPU concurrent instances")
    ap.add_argument("--cpu-instances", type=int, default=None, help="Override RTLJet CPU instances")
    ap.add_argument("--cycles", type=int, default=None, help="Override RTLJet simulation cycles")
    ap.add_argument("--mode", default=None, help="Override RTLJet GPU mode (auto|word|bitsliced)")
    ap.add_argument("--device-id", type=int, default=0, help="CUDA device index (default: 0)")
    ap.add_argument("--cpu-threads", type=int, default=None, help="CPU threads for RTLJet multi-thread CPU row")
    ap.add_argument("--cpu-only", action="store_true", help="Skip GPU row (compare cocotb vs RTLJet CPU only)")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    import cocotb

    cases = [args.only] if args.only else ["viterbi", "dma-ctrl", "cipher"]
    results: dict[str, Any] = {"cocotb_version": getattr(cocotb, "__version__", "unknown"), "cases": {}}

    with tempfile.TemporaryDirectory(prefix="rtljet_cocotb_3way_") as td:
        root = Path(td)
        for cname in cases:
            proj_dir = root / cname
            init_project(proj_dir, template=cname)
            rtljet_res = benchmark_project(
                proj_dir,
                gpu_instances=args.gpu_instances,
                cpu_instances=args.cpu_instances,
                cycles=args.cycles,
                mode=args.mode,
                device_id=args.device_id,
                cpu_threads=args.cpu_threads,
                cpu_only=bool(args.cpu_only),
            )
            if cname == "viterbi":
                sv_file = proj_dir / "rtl" / "ble_viterbi.sv"
                top = "ble_viterbi"
                test_py = COCOTB_VITERBI_PY
                cocotb_cycles = 1000
            elif cname == "dma-ctrl":
                sv_file = proj_dir / "rtl" / "dma_sram_ctrl.sv"
                top = "dma_sram_ctrl"
                test_py = COCOTB_DMA_PY
                cocotb_cycles = 384
            else:
                sv_file = proj_dir / "rtl" / "arx_cipher_pipe.sv"
                top = "arx_cipher_pipe"
                test_py = COCOTB_CIPHER_PY
                cocotb_cycles = 2000

            cb_res = _run_cocotb_case(
                name=cname,
                sv_file=sv_file,
                top=top,
                test_py=test_py,
                instances=args.cocotb_instances,
                cycles=cocotb_cycles,
                work_dir=root / f"cocotb_{cname}",
            )

            cb_rate = cb_res["gcycles_per_sec"]
            cpu1_rate = rtljet_res.cpu_1t.gcycles_per_sec
            cpum_rate = rtljet_res.cpu_mt.gcycles_per_sec if rtljet_res.cpu_mt else None
            gpu_rate = rtljet_res.gpu.gcycles_per_sec if rtljet_res.gpu else None

            print(f"\n=== 3-Way Benchmark: {cname} ({top}) | cocotb {results['cocotb_version']} ===")
            if rtljet_res.cpu_info is not None:
                v_tag = rtljet_res.verilator_version or "Verilator"
                print(f"CPU    : {rtljet_res.cpu_info.format_summary()} | {v_tag} + LLVM (zero VPI)")
            if rtljet_res.gpu is not None:
                print(f"GPU    : {rtljet_res.gpu.device_name} (mode={rtljet_res.gpu.mode})")
            if rtljet_res.parity_checked:
                print(f"Parity : {'0-Diff PASS' if rtljet_res.parity_passed else 'FAIL'} (RTLJet GPU vs CPU)")

            rows = [
                (
                    "Verilator + cocotb (1T)",
                    f"{cb_res['total_cycles']:,} cyc",
                    f"{cb_res['elapsed_ms']:.1f} ms",
                    _fmt_rate(cb_rate),
                    "1.0x",
                    "-",
                ),
                (
                    rtljet_res.cpu_1t.label,
                    f"{rtljet_res.cpu_1t.total_cycles:,} cyc",
                    f"{rtljet_res.cpu_1t.elapsed_ms:.2f} ms",
                    _fmt_rate(cpu1_rate),
                    f"{cpu1_rate / cb_rate:,.1f}x" if cb_rate > 0 else "-",
                    "1.0x",
                ),
            ]
            if rtljet_res.cpu_mt is not None and cpum_rate is not None:
                rows.append((
                    rtljet_res.cpu_mt.label,
                    f"{rtljet_res.cpu_mt.total_cycles:,} cyc",
                    f"{rtljet_res.cpu_mt.elapsed_ms:.2f} ms",
                    _fmt_rate(cpum_rate),
                    f"{cpum_rate / cb_rate:,.1f}x" if cb_rate > 0 else "-",
                    f"{cpum_rate / cpu1_rate:,.1f}x" if cpu1_rate > 0 else "-",
                ))
            if rtljet_res.gpu is not None and gpu_rate is not None:
                rows.append((
                    rtljet_res.gpu.label,
                    f"{rtljet_res.gpu.total_cycles:,} cyc",
                    f"{rtljet_res.gpu.elapsed_ms:.2f} ms",
                    _fmt_rate(gpu_rate),
                    f"{gpu_rate / cb_rate:,.0f}x" if cb_rate > 0 else "-",
                    f"{gpu_rate / cpu1_rate:,.1f}x" if cpu1_rate > 0 else "-",
                ))

            hdr = ("Engine", "Total Cycles", "Sim Time", "Throughput", "vs cocotb", "vs CPU 1T")
            widths = [max(len(hdr[i]), *(len(r[i]) for r in rows)) for i in range(6)]
            print()
            print(
                f"  {hdr[0]:<{widths[0]}}  {hdr[1]:>{widths[1]}}  {hdr[2]:>{widths[2]}}  "
                f"{hdr[3]:>{widths[3]}}  {hdr[4]:>{widths[4]}}  {hdr[5]:>{widths[5]}}"
            )
            print("  " + "  ".join("-" * w for w in widths))
            for r in rows:
                print(
                    f"  {r[0]:<{widths[0]}}  {r[1]:>{widths[1]}}  {r[2]:>{widths[2]}}  "
                    f"{r[3]:>{widths[3]}}  {r[4]:>{widths[4]}}  {r[5]:>{widths[5]}}"
                )

            results["cases"][cname] = {
                "cocotb": cb_res,
                "rtljet": rtljet_res.to_dict(),
                "cpu_1t_vs_cocotb": (cpu1_rate / cb_rate) if cb_rate > 0 else None,
                "cpu_mt_vs_cocotb": (cpum_rate / cb_rate) if (cpum_rate is not None and cb_rate > 0) else None,
                "gpu_vs_cocotb": (gpu_rate / cb_rate) if (gpu_rate is not None and cb_rate > 0) else None,
                "gpu_vs_cpu_mt": (gpu_rate / cpum_rate) if (gpu_rate is not None and cpum_rate) else None,
            }

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report: {out_p.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
