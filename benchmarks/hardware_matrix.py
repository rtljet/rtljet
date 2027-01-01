#!/usr/bin/env python3
"""Cross-hardware RTLJet benchmark collector and Markdown matrix generator.

Run on any Linux/Windows/Colab host to collect standardized 0-Diff CPU/GPU
(and optional cocotb) throughput data across the built-in showcase designs
(``viterbi``, ``dma-ctrl``, ``cipher``), then merge multiple host JSON files
into Markdown comparison tables.

Examples:
    # Collect on a GPU or CPU-only machine (auto-detects hardware & cocotb)
    python benchmarks/hardware_matrix.py --tag colab-g4 --json-out results/colab_g4.json
    python benchmarks/hardware_matrix.py --tag local-4060ti --json-out results/local_4060ti.json
    python benchmarks/hardware_matrix.py --tag local-12700h --cpu-only --json-out results/local_12700h.json

    # Merge collected JSON reports into Markdown tables
    python benchmarks/hardware_matrix.py --merge results/*.json --md-out results/MATRIX.md
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import importlib.util
import json
import platform
import re
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import rtljet
from rtljet.project import benchmark_project, detect_cpu, init_project
from rtljet.runtime.cuda import CudaDeviceInfo, detect_gpu

DEFAULT_CASES: tuple[str, ...] = ("viterbi", "dma-ctrl", "cipher")


def _fmt_rate(gcyc_s: float | None) -> str:
    if gcyc_s is None or gcyc_s <= 0.0:
        return "—"
    if gcyc_s >= 1.0:
        return f"{gcyc_s:.2f} Gcyc/s"
    if gcyc_s >= 1e-3:
        return f"{gcyc_s * 1e3:.2f} Mcyc/s"
    return f"{gcyc_s * 1e6:.1f} kcyc/s"


def _fmt_speedup(ratio: float | None) -> str:
    if ratio is None or ratio <= 0.0:
        return "—"
    if ratio >= 1000.0:
        return f"{ratio:,.0f}x"
    if ratio >= 10.0:
        return f"{ratio:,.1f}x"
    return f"{ratio:.2f}x"


def _next_pow2(n: int) -> int:
    v = 1
    while v < n:
        v <<= 1
    return v


def _slugify(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return s or "host"


def _auto_saturated_config(case_name: str, gpu: CudaDeviceInfo) -> tuple[int, int | None]:
    """Choose an SM-saturated (gpu_instances, cycles_override) pair for a GPU.

    Note: ``dma-ctrl`` keeps its project-default ``cycles=384`` so every measured
    cycle executes active APB3/SRAM DMA work rather than post-completion idle cycles.
    """
    sm = max(1, gpu.sm_count)
    if case_name == "viterbi":
        inst = min(524_288, max(65_536, _next_pow2(sm * 2048)))
        cyc = 2000 if sm >= 80 else 1000
        return inst, cyc
    if case_name == "dma-ctrl":
        inst = min(262_144, max(16_384, _next_pow2(sm * 1024)))
        return inst, 384
    if case_name == "cipher":
        inst = min(1_048_576, max(65_536, _next_pow2(sm * 4096)))
        return inst, 2000
    return min(262_144, max(16_384, _next_pow2(sm * 1024))), None


def _gpu_info_to_dict(gpu: CudaDeviceInfo | None) -> dict[str, Any] | None:
    if gpu is None:
        return None
    return {
        "device_id": gpu.device_id,
        "name": gpu.name,
        "arch": gpu.arch,
        "sm_count": gpu.sm_count,
        "l2_cache_mb": round(gpu.l2_cache_bytes / (1024 * 1024), 2) if gpu.l2_cache_bytes else 0.0,
        "total_mem_gb": round(gpu.total_mem_bytes / (1024**3), 2) if gpu.total_mem_bytes else 0.0,
        "driver_cuda_version": gpu.driver_cuda_version,
    }


def _load_cocotb_helpers() -> Any | None:
    """Load helper functions from sibling cocotb_vs_rtljet.py if cocotb is installed."""
    if importlib.util.find_spec("cocotb") is None:
        return None
    helper_path = Path(__file__).resolve().parent / "cocotb_vs_rtljet.py"
    if not helper_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_rtljet_cocotb_helper", helper_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _measure_gpu_median(
    proj_dir: Path,
    *,
    gpu_instances: int,
    cycles: int | None,
    mode: str | None,
    device_id: int,
    repeats: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Run ``repeats`` warm GPU passes (reusing compiled cache) and return median stats."""
    samples: list[dict[str, Any]] = []
    for _ in range(max(1, repeats)):
        res = benchmark_project(
            proj_dir,
            gpu_instances=gpu_instances,
            cpu_instances=16,
            cycles=cycles,
            cpu_threads=1,
            mode=mode,
            device_id=device_id,
            skip_parity=True,
            out_dir=out_dir,
        )
        assert res.gpu is not None
        samples.append(res.gpu.to_dict())

    rates = [float(s["gcycles_per_sec"]) for s in samples]
    times = [float(s["elapsed_ms"]) for s in samples]
    med_rate = statistics.median(rates)
    med_ms = statistics.median(times)
    best = dict(samples[0])
    best["gcycles_per_sec"] = med_rate
    best["elapsed_ms"] = med_ms
    best["repeats"] = len(samples)
    best["all_gcycles_per_sec"] = [round(r, 4) for r in rates]
    best["min_gcycles_per_sec"] = min(rates)
    best["max_gcycles_per_sec"] = max(rates)
    return best


def collect_host(args: argparse.Namespace) -> dict[str, Any]:
    cpu_info = detect_cpu()
    gpu_info = None if args.cpu_only else detect_gpu(args.device_id)
    effective_cpu_only = bool(args.cpu_only or gpu_info is None)

    if not args.cpu_only and gpu_info is None:
        print("[info] No CUDA GPU detected; falling back to --cpu-only mode.", file=sys.stderr)

    cocotb_mod = None if args.no_cocotb else _load_cocotb_helpers()
    if args.with_cocotb and cocotb_mod is None:
        if importlib.util.find_spec("cocotb") is None:
            raise SystemExit(
                f"ERROR: --with-cocotb was requested, but `cocotb` is not installed in {sys.executable}.\n"
                f"Install it with: {sys.executable} -m pip install cocotb"
            )
        helper_path = Path(__file__).resolve().parent / "cocotb_vs_rtljet.py"
        raise SystemExit(
            f"ERROR: --with-cocotb requires sibling script {helper_path} (not found).\n"
            "Download it next to hardware_matrix.py:\n"
            "  curl -fsSLO https://raw.githubusercontent.com/rtljet/rtljet/main/benchmarks/cocotb_vs_rtljet.py"
        )

    cocotb_version: str | None = None
    if cocotb_mod is not None:
        import cocotb

        cocotb_version = getattr(cocotb, "__version__", "unknown")

    default_tag = (
        gpu_info.name if gpu_info is not None else (cpu_info.name if cpu_info is not None else platform.node())
    )
    tag = args.tag or _slugify(default_tag)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]

    report: dict[str, Any] = {
        "schema_version": 1,
        "tag": tag,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rtljet_version": rtljet.__version__,
        "python_version": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cocotb_version": cocotb_version,
        "verilator_version": None,
        "cpu": cpu_info.to_dict() if cpu_info is not None else None,
        "gpu": _gpu_info_to_dict(gpu_info),
        "cases": {},
    }

    print(f"=== RTLJet Hardware Matrix Collector: {tag} (rtljet {rtljet.__version__}) ===")
    if cpu_info is not None:
        print(f"CPU    : {cpu_info.format_summary()}")
    if gpu_info is not None:
        l2_mb = gpu_info.l2_cache_bytes / (1024 * 1024) if gpu_info.l2_cache_bytes else 0.0
        vram_gb = gpu_info.total_mem_bytes / (1024**3) if gpu_info.total_mem_bytes else 0.0
        print(
            f"GPU    : {gpu_info.name} ({gpu_info.arch}, {gpu_info.sm_count} SMs, "
            f"{l2_mb:.0f} MB L2, {vram_gb:.1f} GB VRAM, CUDA {gpu_info.driver_cuda_version or '?'})"
        )
    else:
        print("GPU    : none (CPU-only run)")
    print(f"Cases  : {', '.join(cases)} | cocotb: {cocotb_version or 'skipped'} | repeats: {args.repeats}")

    with tempfile.TemporaryDirectory(prefix="rtljet_hw_matrix_") as td:
        root = Path(td)
        for cname in cases:
            print(f"\n--- Running case: {cname} ---")
            proj_dir = root / cname
            out_dir = proj_dir / "build" / "benchmark"
            init_project(proj_dir, template=cname)

            base_res = benchmark_project(
                proj_dir,
                gpu_instances=args.gpu_instances,
                cpu_instances=args.cpu_instances,
                cycles=args.cycles,
                cpu_threads=args.cpu_threads,
                mode=args.mode,
                device_id=args.device_id,
                cpu_only=effective_cpu_only,
                out_dir=out_dir,
            )
            if report["verilator_version"] is None and base_res.verilator_version:
                report["verilator_version"] = base_res.verilator_version

            case_entry: dict[str, Any] = {
                "module": base_res.module,
                "parity_checked": base_res.parity_checked,
                "parity_passed": base_res.parity_passed,
                "cpu_compile_s": base_res.cpu_compile_s,
                "gpu_compile_s": base_res.gpu_compile_s,
                "cpu_1t": base_res.cpu_1t.to_dict(),
                "cpu_mt": base_res.cpu_mt.to_dict() if base_res.cpu_mt is not None else None,
                "gpu_default": base_res.gpu.to_dict() if base_res.gpu is not None else None,
                "gpu_saturated": None,
                "cocotb": None,
            }

            if not effective_cpu_only and gpu_info is not None and base_res.gpu is not None:
                # Median stabilization for default scale if repeats > 1
                if args.repeats > 1:
                    case_entry["gpu_default"] = _measure_gpu_median(
                        proj_dir,
                        gpu_instances=base_res.gpu.instances,
                        cycles=base_res.cycles,
                        mode=args.mode,
                        device_id=args.device_id,
                        repeats=args.repeats,
                        out_dir=out_dir,
                    )

                # Saturated GPU pass scaled to SM count (unless user disabled or overrode instances)
                if not args.no_saturated and args.gpu_instances is None:
                    sat_inst, sat_cyc = _auto_saturated_config(cname, gpu_info)
                    eff_sat_cyc = args.cycles if args.cycles is not None else sat_cyc
                    if sat_inst != base_res.gpu.instances or (eff_sat_cyc is not None and eff_sat_cyc != base_res.cycles):
                        case_entry["gpu_saturated"] = _measure_gpu_median(
                            proj_dir,
                            gpu_instances=sat_inst,
                            cycles=eff_sat_cyc,
                            mode=args.mode,
                            device_id=args.device_id,
                            repeats=args.repeats,
                            out_dir=out_dir,
                        )
                    else:
                        case_entry["gpu_saturated"] = dict(case_entry["gpu_default"])

            # Optional cocotb baseline for supported cases
            if cocotb_mod is not None and cname in ("viterbi", "dma-ctrl", "cipher"):
                if cname == "viterbi":
                    sv_file = proj_dir / "rtl" / "ble_viterbi.sv"
                    top = "ble_viterbi"
                    test_py = cocotb_mod.COCOTB_VITERBI_PY
                    cb_cyc = 1000
                elif cname == "dma-ctrl":
                    sv_file = proj_dir / "rtl" / "dma_sram_ctrl.sv"
                    top = "dma_sram_ctrl"
                    test_py = cocotb_mod.COCOTB_DMA_PY
                    cb_cyc = 384
                else:
                    sv_file = proj_dir / "rtl" / "arx_cipher_pipe.sv"
                    top = "arx_cipher_pipe"
                    test_py = cocotb_mod.COCOTB_CIPHER_PY
                    cb_cyc = 2000
                case_entry["cocotb"] = cocotb_mod._run_cocotb_case(
                    name=cname,
                    sv_file=sv_file,
                    top=top,
                    test_py=test_py,
                    instances=args.cocotb_instances,
                    cycles=cb_cyc,
                    work_dir=root / f"cocotb_{cname}",
                )

            report["cases"][cname] = case_entry

            # Concise per-case console summary
            parity_str = "0-Diff PASS" if base_res.parity_passed else ("N/A" if not base_res.parity_checked else "FAIL")
            cpu_mt_s = _fmt_rate(case_entry["cpu_mt"]["gcycles_per_sec"]) if case_entry["cpu_mt"] else "—"
            gpu_def = case_entry["gpu_default"]
            gpu_sat = case_entry["gpu_saturated"]
            print(
                f"  Parity: {parity_str} | CPU 1T: {_fmt_rate(case_entry['cpu_1t']['gcycles_per_sec'])} | "
                f"CPU MT: {cpu_mt_s}"
            )
            if gpu_def is not None:
                print(
                    f"  GPU default  ({gpu_def['mode']}, {gpu_def['instances']:,} inst): "
                    f"{_fmt_rate(gpu_def['gcycles_per_sec'])} ({gpu_def['elapsed_ms']:.2f} ms)"
                )
            if gpu_sat is not None and gpu_sat is not gpu_def:
                print(
                    f"  GPU saturated({gpu_sat['mode']}, {gpu_sat['instances']:,} inst): "
                    f"{_fmt_rate(gpu_sat['gcycles_per_sec'])} ({gpu_sat['elapsed_ms']:.2f} ms)"
                )
            if case_entry["cocotb"] is not None:
                print(f"  cocotb (1T)  : {_fmt_rate(case_entry['cocotb']['gcycles_per_sec'])}")

    out_path = Path(args.json_out) if args.json_out else Path(f"bench_{_slugify(tag)}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON report: {out_path.resolve()}")
    return report


def _best_gpu_row(case_data: dict[str, Any]) -> dict[str, Any] | None:
    d = case_data.get("gpu_default")
    s = case_data.get("gpu_saturated")
    if d is None:
        return s
    if s is None:
        return d
    return s if float(s["gcycles_per_sec"]) >= float(d["gcycles_per_sec"]) else d


def merge_reports(paths: list[str], *, md_out: str | None = None) -> str:
    expanded: list[Path] = []
    for p in paths:
        matches = sorted(glob.glob(p))
        if matches:
            expanded.extend(Path(m) for m in matches)
        else:
            expanded.append(Path(p))
    if not expanded:
        raise SystemExit("ERROR: --merge received no JSON files.")

    reports: list[dict[str, Any]] = []
    for fp in expanded:
        reports.append(json.loads(fp.read_text(encoding="utf-8")))

    all_cases: list[str] = []
    for r in reports:
        for cname in r.get("cases", {}):
            if cname not in all_cases:
                all_cases.append(cname)

    lines: list[str] = []
    lines.append("# RTLJet Cross-Hardware Benchmark Matrix")
    lines.append("")
    lines.append("## 1. Hardware & Toolchain Inventory")
    lines.append("")
    lines.append("| Tag | Platform | CPU | GPU | Arch / SMs / L2 | Verilator | RTLJet |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in reports:
        cpu = r.get("cpu") or {}
        cpu_str = cpu.get("name", "—")
        if cpu.get("logical_cores"):
            cpu_str = f"{cpu_str} ({cpu.get('physical_cores') or '?'}C/{cpu['logical_cores']}T)"
        gpu = r.get("gpu")
        if gpu:
            gpu_str = gpu.get("name", "—")
            spec_str = f"`{gpu.get('arch', '?')}` / {gpu.get('sm_count', '?')} SM / {gpu.get('l2_cache_mb', 0):.0f} MB L2"
        else:
            gpu_str = "*(CPU-only)*"
            spec_str = "—"
        lines.append(
            f"| `{r.get('tag', '?')}` | {r.get('platform', '—')} | {cpu_str} | {gpu_str} | "
            f"{spec_str} | {r.get('verilator_version') or '—'} | `{r.get('rtljet_version', '?')}` |"
        )

    lines.append("")
    lines.append("## 2. Throughput Comparison by Showcase")
    lines.append("")

    for cname in all_cases:
        # Reference baselines across all reports for cross-machine speedup comparison
        best_cocotb = max(
            (
                float(r["cases"][cname]["cocotb"]["gcycles_per_sec"])
                for r in reports
                if cname in r.get("cases", {}) and r["cases"][cname].get("cocotb")
            ),
            default=None,
        )
        best_cpu_mt = max(
            (
                float(r["cases"][cname]["cpu_mt"]["gcycles_per_sec"])
                for r in reports
                if cname in r.get("cases", {}) and r["cases"][cname].get("cpu_mt")
            ),
            default=None,
        )

        lines.append(f"### `{cname}`")
        lines.append("")
        lines.append(
            "| Host Tag | Engine / Device | Scale (inst × cyc) | Throughput | vs Best CPU MT | vs `cocotb` | Parity |"
        )
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :---: |")

        case_rows: list[tuple[float, str]] = []
        for r in reports:
            c = r.get("cases", {}).get(cname)
            if not c:
                continue
            tag = r.get("tag", "?")
            parity = "0-Diff" if c.get("parity_passed") else ("—" if not c.get("parity_checked") else "FAIL")

            cb = c.get("cocotb")
            if cb:
                rate = float(cb["gcycles_per_sec"])
                row = (
                    f"| `{tag}` | `Verilator + cocotb` (1T) | "
                    f"{cb['instances']:,} × {cb['cycles']:,} | {_fmt_rate(rate)} | "
                    f"{_fmt_speedup(rate / best_cpu_mt) if best_cpu_mt else '—'} | 1.0x | — |"
                )
                case_rows.append((rate, row))

            c1 = c.get("cpu_1t")
            if c1:
                rate = float(c1["gcycles_per_sec"])
                row = (
                    f"| `{tag}` | {c1.get('label', 'RTLJet CPU (1T)')} | "
                    f"{c1['instances']:,} × {c1['cycles']:,} | {_fmt_rate(rate)} | "
                    f"{_fmt_speedup(rate / best_cpu_mt) if best_cpu_mt else '—'} | "
                    f"{_fmt_speedup(rate / best_cocotb) if best_cocotb else '—'} | {parity} |"
                )
                case_rows.append((rate, row))

            cm = c.get("cpu_mt")
            if cm:
                rate = float(cm["gcycles_per_sec"])
                row = (
                    f"| `{tag}` | {cm.get('label', 'RTLJet CPU (MT)')} | "
                    f"{cm['instances']:,} × {cm['cycles']:,} | {_fmt_rate(rate)} | "
                    f"{_fmt_speedup(rate / best_cpu_mt) if best_cpu_mt else '—'} | "
                    f"{_fmt_speedup(rate / best_cocotb) if best_cocotb else '—'} | {parity} |"
                )
                case_rows.append((rate, row))

            g = _best_gpu_row(c)
            if g:
                rate = float(g["gcycles_per_sec"])
                dev = g.get("device_name") or (r.get("gpu") or {}).get("name") or "GPU"
                row = (
                    f"| `{tag}` | **RTLJet GPU** (`{g.get('mode', '?')}`, {dev}) | "
                    f"{g['instances']:,} × {g['cycles']:,} | **{_fmt_rate(rate)}** | "
                    f"**{_fmt_speedup(rate / best_cpu_mt) if best_cpu_mt else '—'}** | "
                    f"**{_fmt_speedup(rate / best_cocotb) if best_cocotb else '—'}** | {parity} |"
                )
                case_rows.append((rate, row))

        for _, row in sorted(case_rows, key=lambda x: x[0]):
            lines.append(row)
        lines.append("")

    md = "\n".join(lines).rstrip() + "\n"
    if md_out:
        out_p = Path(md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
        print(f"Saved Markdown matrix: {out_p.resolve()}")
    else:
        print(md)
    return md


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect and merge RTLJet cross-hardware benchmarks.")
    ap.add_argument("--merge", nargs="+", default=None, help="Merge JSON files/globs into Markdown tables")
    ap.add_argument("--md-out", default=None, help="Optional Markdown output path for --merge")
    ap.add_argument("--tag", default=None, help="Host label (e.g. colab-g4, local-4060ti, local-12700h)")
    ap.add_argument(
        "--cases",
        default=",".join(DEFAULT_CASES),
        help=f"Comma-separated showcase cases (default: {','.join(DEFAULT_CASES)})",
    )
    ap.add_argument("--gpu-instances", type=int, default=None, help="Override GPU instances (disables auto-saturation)")
    ap.add_argument("--cpu-instances", type=int, default=None, help="Override RTLJet CPU instances")
    ap.add_argument("--cycles", type=int, default=None, help="Override simulation cycles")
    ap.add_argument("--mode", default=None, help="Override GPU mode (auto|word|bitsliced)")
    ap.add_argument("--device-id", type=int, default=0, help="CUDA device index (default: 0)")
    ap.add_argument("--cpu-threads", type=int, default=None, help="CPU threads for RTLJet MT CPU row")
    ap.add_argument("--cpu-only", action="store_true", help="Skip GPU benchmarks")
    ap.add_argument("--no-saturated", action="store_true", help="Skip SM-saturated GPU pass")
    ap.add_argument("--repeats", type=int, default=3, help="Timed GPU repeats for median stability (default: 3)")
    ap.add_argument("--with-cocotb", action="store_true", help="Require cocotb 3-way timing")
    ap.add_argument("--no-cocotb", action="store_true", help="Skip cocotb even if installed")
    ap.add_argument("--cocotb-instances", type=int, default=20, help="Instances for cocotb loop (default: 20)")
    ap.add_argument("--json-out", default=None, help="Output JSON path (default: bench_<tag>.json)")
    args = ap.parse_args()

    if args.merge:
        merge_reports(args.merge, md_out=args.md_out)
        return 0

    collect_host(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
