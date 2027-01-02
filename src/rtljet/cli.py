"""RTLJet command-line interface (`init`, `info`, `inspect`, `compile`, `run`, `benchmark`, `repro`, `diff`, `minimize`, `toolchain`)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from rtljet import __version__
from rtljet.compiler import InputConstraint, compile_design
from rtljet.frontend.filelist import parse_cli_param_entry
from rtljet.frontend.inspect import inspect_design
from rtljet.frontend.yosys import FrontendSynthesisError, discover_yosys_slang, find_yosys, get_yosys_version
from rtljet.project import (
    DEFAULT_BENCHMARK_SUITE_CASES,
    DEFAULT_TEMPLATE_NAME,
    ProjectError,
    benchmark_project,
    benchmark_suite,
    detect_cpu,
    init_project,
    list_builtin_examples,
    list_builtin_templates,
    load_project_config,
    resolve_project_config_path,
    run_project,
)
from rtljet.repro import (
    diff_tape_rtl,
    make_diff_predicate,
    make_verilator_assert_predicate,
    minimize_tape,
    reproduce_seed,
    verify_parity,
)
from rtljet.runtime import run_batch
from rtljet.runtime.cuda import MIN_SUPPORTED_SM_MAJOR, _probe_cuda_status
from rtljet.toolchain import (
    ToolchainError,
    find_tool,
    find_verilator,
    format_toolchain_env,
    install_toolchain,
    toolchain_status,
)


class _OrderedFilelistAction(argparse.Action):
    """Argparse action recording ``(path, relative_to_file)`` pairs in exact CLI appearance order."""

    def __init__(self, option_strings, dest, relative_to_file: bool = False, **kwargs):
        self._relative_to_file = relative_to_file
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        items = list(getattr(namespace, self.dest, None) or [])
        items.append((values, self._relative_to_file))
        setattr(namespace, self.dest, items)


def _tool_version_line(exe: str, flag: str = "--version") -> str | None:
    try:
        proc = subprocess.run([exe, flag], capture_output=True, text=True, timeout=3.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = (proc.stdout or proc.stderr or "").strip()
    return out.splitlines()[0].strip() if out else None


def _cmd_info(args: argparse.Namespace) -> int:
    yosys_exe = find_yosys()
    verilator_exe = find_verilator()
    yver = get_yosys_version(yosys_exe) if yosys_exe else None
    sinfo = discover_yosys_slang(yosys_bin=yosys_exe) if yosys_exe else None
    vver = _tool_version_line(verilator_exe, "--version") if verilator_exe else None
    extra_tools = {
        name: (find_tool(name) if name not in ("ptxas", "nvidia-smi") else shutil.which(name))
        for name in ("opt", "llc", "llvm-link", "clang", "llvm-nm", "g++", "make", "ptxas", "nvidia-smi")
    }
    cpu = detect_cpu()
    cuda_st = _probe_cuda_status()
    gpu = cuda_st["gpu"]

    if getattr(args, "json", False):
        payload: dict[str, object] = {
            "version": __version__,
            "tools": {
                "yosys": {"path": yosys_exe, "version": yver},
                "yosys_slang": {
                    "available": bool(sinfo.available) if sinfo is not None else False,
                    "builtin": bool(sinfo.builtin) if sinfo is not None else False,
                    "version": sinfo.slang_version if sinfo is not None else None,
                    "error": sinfo.error if sinfo is not None else None,
                },
                "verilator": {"path": verilator_exe, "version": vver},
                **{name: {"path": path} for name, path in extra_tools.items()},
            },
            "cpu": cpu.to_dict(),
            "gpu": (
                {
                    "name": gpu.name,
                    "arch": gpu.arch,
                    "sm_major": gpu.sm_major,
                    "sm_minor": gpu.sm_minor,
                    "sm_count": gpu.sm_count,
                    "total_mem_bytes": gpu.total_mem_bytes,
                    "driver_cuda_version": gpu.driver_cuda_version,
                    "supported": gpu.sm_major >= MIN_SUPPORTED_SM_MAJOR,
                }
                if gpu is not None
                else None
            ),
            "cuda_driver_version": cuda_st["driver_cuda_version"],
            "cuda_error": cuda_st["error"],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"rtljet {__version__}")
    print("Toolchain availability:")
    if yosys_exe:
        print(f"  {'yosys':<12} {yosys_exe}" + (f" ({yver})" if yver else ""))
        assert sinfo is not None
        if sinfo.available:
            ver_part = f"{sinfo.slang_version}, ready" if sinfo.slang_version else "ready"
            if sinfo.builtin:
                print(f"  {'yosys-slang':<12} built-in ({ver_part})")
            else:
                loc = sinfo.load_arg or (str(sinfo.plugin_path) if sinfo.plugin_path else "slang")
                print(f"  {'yosys-slang':<12} {loc} ({ver_part})")
        else:
            err = sinfo.error or ""
            if err.startswith("RTLJ_SLANG_NOT_FOUND") or not err:
                print(
                    f"  {'yosys-slang':<12} not found "
                    "(use `rtljet toolchain install` or OSS CAD Suite)"
                )
            else:
                print(f"  {'yosys-slang':<12} unavailable ({err})")
    else:
        print(f"  {'yosys':<12} not found")
        print(f"  {'yosys-slang':<12} not found (requires yosys)")

    if verilator_exe:
        print(f"  {'verilator':<12} {verilator_exe}" + (f" ({vver})" if vver else ""))
    else:
        print(f"  {'verilator':<12} not found")

    for name, path in extra_tools.items():
        print(f"  {name:<12} {path if path else 'not found'}")

    print(f"  {'cpu':<12} {cpu.format_summary()}")

    if gpu is not None:
        vram_gib = gpu.total_mem_bytes / (1024**3)
        drv_part = f", CUDA driver {gpu.driver_cuda_version}" if gpu.driver_cuda_version else ""
        compat_note = (
            f" [unsupported: requires sm_{MIN_SUPPORTED_SM_MAJOR}0+]"
            if gpu.sm_major < MIN_SUPPORTED_SM_MAJOR
            else ""
        )
        print(
            f"  {'gpu':<12} {gpu.name} ({gpu.arch}, {gpu.sm_count} SMs, {vram_gib:.1f} GiB{drv_part}){compat_note}"
        )
    else:
        drv_str = cuda_st["driver_cuda_version"]
        err_msg = cuda_st["error"] or "no NVIDIA CUDA driver found"
        if drv_str:
            print(f"  {'gpu':<12} not found (CUDA driver {drv_str}: {err_msg})")
        else:
            print(f"  {'gpu':<12} not found ({err_msg})")

    return 0


def _parse_clock_div_arg(items: Sequence[str] | None) -> dict[str, tuple[int, int]] | None:
    if not items:
        return None
    out: dict[str, tuple[int, int]] = {}
    for raw in items:
        parts = raw.split("=")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(f"RTLJ_CLOCK_INVALID: invalid --clock-div value {raw!r}: expected PORT=DIV[:PHASE]")
        port = parts[0].strip()
        if port in out:
            raise ValueError(f"RTLJ_CLOCK_INVALID: duplicate --clock-div for '{port}'")
        rhs_parts = parts[1].strip().split(":")
        if len(rhs_parts) == 1:
            try:
                div = int(rhs_parts[0])
                phase = 0
            except ValueError as exc:
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: invalid --clock-div divider in {raw!r}: expected integer"
                ) from exc
        elif len(rhs_parts) == 2:
            try:
                div = int(rhs_parts[0])
                phase = int(rhs_parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"RTLJ_CLOCK_INVALID: invalid --clock-div divider/phase in {raw!r}: expected integers"
                ) from exc
        else:
            raise ValueError(f"RTLJ_CLOCK_INVALID: invalid --clock-div value {raw!r}: expected PORT=DIV[:PHASE]")
        if not (1 <= div <= 0xFFFFFFFF) or not (0 <= phase < div):
            raise ValueError(
                f"RTLJ_CLOCK_INVALID: --clock-div '{raw}' requires 1 <= DIV <= 4294967295 and 0 <= PHASE < DIV"
            )
        out[port] = (div, phase)
    return out


def _parse_aliases_arg(items: Sequence[str] | None, flag_name: str) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        parts = raw.split("=")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(f"Invalid {flag_name} value {raw!r}: expected ALIAS=PRIMARY")
        alias = parts[0].strip()
        primary = parts[1].strip()
        if alias in out:
            raise ValueError(f"Duplicate {flag_name} for '{alias}'")
        out[alias] = primary
    return out


def _parse_libext_args(items: Sequence[str] | None) -> list[str]:
    if not items:
        return []
    out: list[str] = []
    for raw in items:
        s = raw.strip()
        if s.startswith("+libext+"):
            s = s[len("+libext+") :]
        for part in s.split("+"):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _parse_params_arg(items: Sequence[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        k, v = parse_cli_param_entry(raw)
        out[k] = v
    return out


def _cmd_inspect(args: argparse.Namespace) -> int:
    rst_low: bool | None = None
    if args.reset_active_low:
        rst_low = True
    elif args.reset_active_high:
        rst_low = False
    clocks = _parse_clock_div_arg(args.clock_div)
    clock_aliases = _parse_aliases_arg(args.clock_alias, "--clock-alias")
    reset_aliases = _parse_aliases_arg(args.reset_alias, "--reset-alias")
    lib_exts = _parse_libext_args(args.libext)
    params = _parse_params_arg(args.param)
    try:
        rep = inspect_design(
            args.sources,
            top=args.top,
            include_dirs=args.include_dir,
            defines=args.define,
            lib_dirs=args.lib_dir,
            lib_exts=lib_exts,
            params=params,
            ordered_filelists=args.ordered_filelists,
            frontend=args.frontend,
            synthesis_define=not args.no_synthesis_define,
            ignore_assertions=args.ignore_assertions,
            clock_port=args.clock,
            clocks=clocks,
            clock_aliases=clock_aliases,
            reset_port=args.reset,
            reset_aliases=reset_aliases,
            reset_active_low=rst_low,
            block_size=args.block_size,
        )
    except (FrontendSynthesisError, FileNotFoundError) as exc:
        if args.json:
            err_code = exc.code if isinstance(exc, FrontendSynthesisError) else "RTLJ_INSPECT_ERROR"
            fe_used = exc.frontend_used if isinstance(exc, FrontendSynthesisError) else args.frontend
            hint = exc.hint if isinstance(exc, FrontendSynthesisError) else None
            payload = {
                "module": args.top,
                "simulatable": False,
                "error_code": err_code,
                "error": str(exc),
                "frontend_used": fe_used,
                "hint": hint,
                "issues": [str(exc)],
                "warnings": [],
                "hints": [hint] if hint else [],
            }
            print(json.dumps(payload, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.format_text())
    return 0 if rep.simulatable else 2


def _cmd_toolchain_install(args: argparse.Namespace) -> int:
    try:
        res = install_toolchain(
            version=args.version,
            registry=args.registry,
            mirror=args.mirror,
            from_archive=args.from_archive,
            sha256=args.sha256,
            allow_unverified=bool(args.allow_unverified),
            force=bool(args.force),
            show_progress=not bool(args.json),
        )
    except ToolchainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        tag = "reused" if res.reused_existing else "installed"
        chk = f"verified ({res.sha256[:12]}...)" if res.verified_checksum else "unverified"
        print(f"RTLJet toolchain {tag}: {res.version} ({res.platform_key})")
        print(f"  install_dir : {res.install_dir}")
        print(f"  current     : {res.current_link} -> {res.version}")
        print(f"  checksum    : {chk}")
        print(f"  yosys       : {res.yosys_path}")
        print(f"  verilator   : {res.verilator_path}")
        st = toolchain_status()
        for hint in st["hints"]:
            print(f"  hint        : {hint}")
    return 0


def _cmd_toolchain_status(args: argparse.Namespace) -> int:
    st = toolchain_status()
    if args.json:
        print(json.dumps(st, indent=2))
        return 0
    print(f"Toolchain root : {st['toolchain_root']}")
    print(f"Active version : {st['active_version'] or 'none'}")
    print("Resolved tools:")
    for tname, info in st["tools"].items():
        path = info["path"] or "not found"
        src = info["source"]
        ver = f" ({info['version']})" if info["version"] else ""
        print(f"  {tname:<12} [{src:<7}] {path}{ver}")
    for hint in st["hints"]:
        print(f"Hint: {hint}")
    return 0


def _load_input_constraints_arg(raw: str | None) -> dict[str, InputConstraint] | None:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_file():
        text = p.read_text(encoding="utf-8")
    elif raw.strip().endswith(".json"):
        raise FileNotFoundError(f"Input constraints JSON file not found: {raw}")
    else:
        text = raw
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("--input-constraints must be a JSON object mapping port names to constraint dicts")
    out: dict[str, InputConstraint] = {}
    for k, v in data.items():
        if not isinstance(v, dict):
            raise ValueError(f"--input-constraints entry for port '{k}' must be a JSON object, got {type(v).__name__}")
        out[str(k)] = InputConstraint.from_dict(v)
    return out


def _cmd_compile(args: argparse.Namespace) -> int:
    rst_low: bool | None = None
    if args.reset_active_low:
        rst_low = True
    elif args.reset_active_high:
        rst_low = False

    input_constraints = _load_input_constraints_arg(args.input_constraints)
    clocks = _parse_clock_div_arg(args.clock_div)
    clock_aliases = _parse_aliases_arg(args.clock_alias, "--clock-alias")
    reset_aliases = _parse_aliases_arg(args.reset_alias, "--reset-alias")
    lib_exts = _parse_libext_args(args.libext)
    params = _parse_params_arg(args.param)
    artifacts = compile_design(
        args.sources,
        top=args.top,
        out_dir=args.out,
        mode=args.mode,
        arch=args.arch,
        include_dirs=args.include_dir,
        defines=args.define,
        lib_dirs=args.lib_dir,
        lib_exts=lib_exts,
        params=params,
        ordered_filelists=args.ordered_filelists,
        frontend=args.frontend,
        synthesis_define=not args.no_synthesis_define,
        ignore_assertions=args.ignore_assertions,
        clock_port=args.clock,
        clocks=clocks,
        clock_aliases=clock_aliases,
        reset_port=args.reset,
        reset_aliases=reset_aliases,
        reset_active_low=rst_low,
        reset_cycles=args.reset_cycles,
        kway=args.kway,
        block_size=args.block_size,
        emit_cubin=args.cubin,
        input_constraints=input_constraints,
        mid_reset_prob=args.mid_reset_prob,
        random_init=args.random_init,
    )
    st = artifacts.stats
    if getattr(args, "json", False):
        print(
            json.dumps(
                {
                    "top": artifacts.top,
                    "mode": artifacts.mode,
                    "arch": artifacts.arch,
                    "kernel_name": artifacts.kernel_name,
                    "ptx": str(artifacts.ptx),
                    "cubin": str(artifacts.cubin) if artifacts.cubin else None,
                    "manifest": str(artifacts.manifest),
                    "stats": dict(st),
                },
                indent=2,
            )
        )
        return 0
    print(f"[rtljet] compiled '{artifacts.top}' -> mode={artifacts.mode} arch={artifacts.arch}")
    print(
        f"  cells: comb={st['comb_cells']} dffs={st['dff_cells']} (ff_bits={st['ff_bits']}) "
        f"mems={st['mem_cells']}"
    )
    if artifacts.mode == "bitsliced":
        print(f"  backend: 32-way bit-sliced | lop3.b32={st['lop3_count']}")
    elif artifacts.mode == "warp-kway":
        print(
            f"  backend: inter-warp K={st['kway']} | max_priv_words={st['pack_words']} "
            f"cut_words={st['cut_words']} shmem={st['shmem_bytes']} B block={st['block_size']}"
        )
    else:
        gmem_b = int(st.get("gmem_mem_bytes_per_inst", 0))
        gmem_s = f" gmem={gmem_b} B/inst" if gmem_b > 0 else ""
        print(
            f"  backend: word-level | pack_words={st['pack_words']} "
            f"(uniform={st['uniform_pack_words']}) shmem={st['shmem_bytes']} B{gmem_s}"
        )
    print(
        f"  clock={st['clock_port']} reset={st['reset_port']} "
        f"({'active-low' if st['reset_active_low'] else 'active-high'})"
    )
    print(f"  ptx:      {artifacts.ptx}")
    if artifacts.cubin:
        print(f"  cubin:    {artifacts.cubin}")
    print(f"  manifest: {artifacts.manifest}")
    return 0


def _parse_max_regs_arg(val: str) -> int | str | None:
    low = val.strip().lower()
    if low == "auto":
        return "auto"
    if low == "none":
        return None
    try:
        n = int(low)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --max-regs value {val!r} (expected 'auto', 'none', or integer in [16, 255])"
        ) from exc
    if not (16 <= n <= 255):
        raise argparse.ArgumentTypeError(f"--max-regs must be in [16, 255], got {n}")
    return n


def _cmd_init(args: argparse.Namespace) -> int:
    if args.list_items:
        tpls = list_builtin_templates()
        exs = list_builtin_examples()
        if args.json:
            print(
                json.dumps(
                    {
                        "default_template": DEFAULT_TEMPLATE_NAME,
                        "templates": [{"name": n, "summary": s} for n, s in tpls],
                        "examples": [{"name": n, "summary": s} for n, s in exs],
                    },
                    indent=2,
                )
            )
            return 0
        print("Templates (project scaffolding):")
        for tname, summary in tpls:
            tag = " (default)" if tname == DEFAULT_TEMPLATE_NAME else ""
            print(f"  {tname:<12} {summary}{tag}")
        print("\nExamples (benchmarks & showcase demos):")
        for ename, summary in exs:
            print(f"  {ename:<12} {summary}")
        print("\nUsage:")
        print("  rtljet init my_proj                       # default verify template (starter)")
        print("  rtljet init my_apb -t apb3                # built-in APB3/APB4 template")
        print("  rtljet init viterbi_demo -e viterbi       # FEC benchmark example (run `rtljet benchmark`)")
        print("  rtljet init dma_demo -e dma-ctrl          # mini-UVM control+data + bug repro example")
        print("  rtljet init my_gh -t gh:owner/repo        # GitHub repository (supports @ref and //subdir)")
        return 0

    if args.template is not None and args.example is not None:
        print("error: specify either -t/--template or -e/--example, not both", file=sys.stderr)
        return 1
    chosen_spec = args.example if args.example is not None else args.template

    try:
        res = init_project(
            args.directory,
            template=chosen_spec,
            name=args.name,
            subdir=args.subdir,
            registry=args.registry,
            sha256=args.sha256,
            force=bool(args.force),
            show_progress=not bool(args.json),
        )
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    print(f"Initialized RTLJet project '{res.project_name}' from '{res.template}'")
    print(f"  directory : {res.project_dir}")
    print(f"  source    : {res.source}")
    print(f"  files     : {len(res.files_created)} created")
    if res.profiles:
        prof_list = ", ".join(
            f"{p}*" if p == res.default_profile else p for p in res.profiles
        )
        print(f"  profiles  : {prof_list}")
    rel_hint = args.directory if args.directory not in (".", "./") else None
    print("\nNext steps:")
    if rel_hint:
        print(f"  cd {rel_hint}")
    if res.template in {"viterbi", "cipher", "dma-ctrl"}:
        print("  rtljet benchmark            # 0-Diff check + Verilator CPU vs GPU speedup")
    print("  rtljet run                  # Run default profile")
    if "cpu" in res.profiles:
        print("  rtljet run --profile cpu    # Verilator CPU + VCD waveform")
    if "bug" in res.profiles:
        print("  rtljet run --profile bug --repro-fail build/bug.vcd  # Catch bug & export VCD")
    elif "gpu" in res.profiles:
        print("  rtljet run --profile gpu    # Full-scale GPU verification")
    return 0


def _format_throughput(gcyc_s: float) -> str:
    if gcyc_s >= 1.0:
        return f"{gcyc_s:.3f} Gcyc/s"
    return f"{gcyc_s * 1e3:.2f} Mcyc/s"


def _suite_best_gpu(case_entry: dict[str, object]) -> dict[str, object] | None:
    gd = case_entry.get("gpu_default")
    gs = case_entry.get("gpu_saturated")
    if not isinstance(gd, dict):
        return gs if isinstance(gs, dict) else None
    if not isinstance(gs, dict):
        return gd
    return gs if float(gs["gcycles_per_sec"]) >= float(gd["gcycles_per_sec"]) else gd


def _cmd_benchmark_suite(args: argparse.Namespace) -> int:
    emit_json = bool(getattr(args, "json", False))
    cases_arg = (
        [c.strip() for c in str(args.cases).split(",") if c.strip()]
        if getattr(args, "cases", None) is not None
        else None
    )
    try:
        report = benchmark_suite(
            cases=cases_arg,
            tag=getattr(args, "tag", None),
            gpu_instances=args.gpu_instances,
            cpu_instances=args.cpu_instances,
            cycles=args.cycles,
            seed=args.seed,
            cpu_threads=args.cpu_threads,
            mode=args.mode,
            arch=args.arch,
            block_size=args.block_size,
            max_registers=args.max_regs if args.max_regs is not None else "auto",
            max_registers_override=(args.max_regs is not None),
            device_id=args.device,
            parity_instances=args.parity_instances,
            parity_cycles=args.parity_cycles,
            skip_parity=bool(args.skip_parity),
            cpu_only=bool(args.cpu_only),
            repeats=int(getattr(args, "repeats", 3) or 3),
            auto_install_toolchain=not bool(getattr(args, "no_auto_install", False)),
            show_progress=not emit_json,
            out_dir=args.out_dir,
        )
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    all_passed = True
    cases_map = report.get("cases", {})
    assert isinstance(cases_map, dict)
    for centry in cases_map.values():
        if centry.get("parity_checked") and not centry.get("parity_passed"):
            all_passed = False
        for k in ("cpu_1t", "cpu_mt", "gpu_default", "gpu_saturated"):
            side = centry.get(k)
            if isinstance(side, dict) and not side.get("passed", True):
                all_passed = False

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if emit_json:
        print(json.dumps(report, indent=2))
        return 0 if all_passed else 1

    if report.get("fallback_note"):
        print(f"[rtljet] note: {report['fallback_note']}", file=sys.stderr)

    print(f"[rtljet] benchmark suite (rtljet {report['rtljet_version']}, tag={report['tag']})")
    cpu = report.get("cpu")
    v_tag = report.get("verilator_version") or "Verilator"
    if isinstance(cpu, dict):
        cores = (
            f"{cpu['physical_cores']}C/{cpu['logical_cores']}T"
            if cpu.get("physical_cores") and cpu.get("physical_cores") != cpu.get("logical_cores")
            else f"{cpu.get('logical_cores', '?')}T"
        )
        print(f"  CPU        : {cpu.get('name', '?')} ({cores}) | {v_tag} + LLVM")
    gpu = report.get("gpu")
    if isinstance(gpu, dict):
        print(
            f"  GPU        : {gpu['name']} ({gpu['arch']}, {gpu['sm_count']} SMs, "
            f"{gpu['l2_cache_mb']:.0f} MB L2, CUDA {gpu.get('driver_cuda_version') or '?'})"
        )
    else:
        print("  GPU        : none (CPU-only)")

    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for cname, centry in cases_map.items():
        c1 = centry["cpu_1t"]
        cm = centry.get("cpu_mt")
        g = _suite_best_gpu(centry)
        c1_str = _format_throughput(float(c1["gcycles_per_sec"]))
        cm_rate = float(cm["gcycles_per_sec"]) if isinstance(cm, dict) else float(c1["gcycles_per_sec"])
        cm_str = _format_throughput(cm_rate) if isinstance(cm, dict) else "-"
        if isinstance(g, dict):
            mode_s = str(g.get("mode", "?"))
            g_rate = float(g["gcycles_per_sec"])
            g_str = f"{_format_throughput(g_rate)} ({g['instances']:,})"
            sp_str = f"{(g_rate / cm_rate):.1f}x" if cm_rate > 0 else "-"
        else:
            mode_s = "cpu"
            g_str = "-"
            sp_str = "-"
        if centry.get("parity_checked"):
            par_str = "0-Diff PASS" if centry.get("parity_passed") else "FAIL"
        else:
            par_str = "-"
        rows.append((str(cname), mode_s, c1_str, cm_str, g_str, sp_str, par_str))

    hdr = ("Case", "Mode", "CPU 1T", "CPU MT", "GPU Peak (inst)", "vs CPU MT", "Parity")
    widths = [max(len(hdr[i]), *(len(r[i]) for r in rows)) for i in range(7)]
    print()
    print(
        f"  {hdr[0]:<{widths[0]}}  {hdr[1]:<{widths[1]}}  {hdr[2]:>{widths[2]}}  "
        f"{hdr[3]:>{widths[3]}}  {hdr[4]:>{widths[4]}}  {hdr[5]:>{widths[5]}}  {hdr[6]:<{widths[6]}}"
    )
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print(
            f"  {r[0]:<{widths[0]}}  {r[1]:<{widths[1]}}  {r[2]:>{widths[2]}}  "
            f"{r[3]:>{widths[3]}}  {r[4]:>{widths[4]}}  {r[5]:>{widths[5]}}  {r[6]:<{widths[6]}}"
        )
    if args.json_out:
        print(f"\n  JSON saved : {Path(args.json_out).resolve()}")
    return 0 if all_passed else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    is_suite = bool(
        getattr(args, "suite", False)
        or getattr(args, "cases", None) is not None
        or (args.target is None and resolve_project_config_path(None) is None)
    )
    if is_suite:
        return _cmd_benchmark_suite(args)

    if not getattr(args, "json", False):
        mode_desc = "Verilator CPU-only" if args.cpu_only else "CPU + GPU & 0-Diff parity"
        print(f"[rtljet] Running project benchmark ({mode_desc})...", file=sys.stderr, flush=True)

    try:
        bres = benchmark_project(
            args.target,
            profile=args.profile,
            gpu_instances=args.gpu_instances,
            cpu_instances=args.cpu_instances,
            cycles=args.cycles,
            seed=args.seed,
            cpu_threads=args.cpu_threads,
            mode=args.mode,
            arch=args.arch,
            block_size=args.block_size,
            max_registers=args.max_regs if args.max_regs is not None else "auto",
            max_registers_override=(args.max_regs is not None),
            device_id=args.device,
            parity_instances=args.parity_instances,
            parity_cycles=args.parity_cycles,
            skip_parity=bool(args.skip_parity),
            cpu_only=bool(args.cpu_only),
            out_dir=args.out_dir,
        )
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    all_passed = bres.cpu_1t.passed and (bres.cpu_mt.passed if bres.cpu_mt else True) and (bres.gpu.passed if bres.gpu else True)
    payload = bres.to_dict()
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
        return 0 if all_passed else 1

    print(
        f"[rtljet] benchmark '{bres.module}' "
        f"[project={bres.project_name}, profile={bres.profile_name}, seed={bres.seed}]"
    )
    cpu_desc = bres.cpu_info.format_summary() if bres.cpu_info is not None else bres.cpu_1t.device_name
    v_tag = bres.verilator_version or "Verilator"
    if bres.kind == "bench":
        print(f"  CPU        : {cpu_desc} | {v_tag} + LLVM (zero VPI)")
    else:
        print(f"  CPU        : {cpu_desc} | {v_tag}")
    if bres.gpu is not None:
        print(f"  GPU        : {bres.gpu.device_name} (mode={bres.gpu.mode}, regs={bres.gpu.jit_registers}, spill={bres.gpu.jit_spill_bytes} B)")
    if bres.parity_checked:
        par_str = "0-Diff PASS" if bres.parity_passed else "FAIL"
        print(f"  Parity     : {par_str} ({bres.parity_instances} x {bres.parity_cycles} cycles, GPU vs CPU)")
    else:
        print("  Parity     : skipped")

    comp_parts = [f"cpu={bres.cpu_compile_s:.2f}s"]
    if bres.gpu_compile_s is not None:
        comp_parts.insert(0, f"gpu={bres.gpu_compile_s:.2f}s")
    print(f"  Compile    : {', '.join(comp_parts)} (excluded from simulation timings below)")

    rows: list[tuple[str, str, str, str, str]] = []
    base_1t = bres.cpu_1t.gcycles_per_sec

    def _add_row(side) -> None:
        wl = f"{side.instances:,} x {side.cycles:,}"
        sim_ms = f"{side.elapsed_ms:.2f} ms"
        tput = _format_throughput(side.gcycles_per_sec)
        spd = f"{(side.gcycles_per_sec / base_1t):.1f}x" if base_1t > 0.0 else "-"
        rows.append((side.label, wl, sim_ms, tput, spd))

    _add_row(bres.cpu_1t)
    if bres.cpu_mt is not None:
        _add_row(bres.cpu_mt)
    if bres.gpu is not None:
        _add_row(bres.gpu)

    hdr = ("Backend", "Workload", "Sim Time", "Throughput", "vs 1T")
    widths = [max(len(hdr[i]), *(len(r[i]) for r in rows)) for i in range(5)]
    sep = "  " + "  ".join("-" * w for w in widths)
    print()
    print(
        f"  {hdr[0]:<{widths[0]}}  {hdr[1]:>{widths[1]}}  {hdr[2]:>{widths[2]}}  "
        f"{hdr[3]:>{widths[3]}}  {hdr[4]:>{widths[4]}}"
    )
    print(sep)
    for r in rows:
        print(
            f"  {r[0]:<{widths[0]}}  {r[1]:>{widths[1]}}  {r[2]:>{widths[2]}}  "
            f"{r[3]:>{widths[3]}}  {r[4]:>{widths[4]}}"
        )

    if bres.speedup_vs_cpu_1t is not None:
        cpu_tag = "RTLJet CPU" if bres.kind == "bench" else "Verilator CPU"
        print()
        if bres.speedup_vs_cpu_mt is not None and bres.cpu_mt is not None:
            print(
                f"  Speedup    : {bres.speedup_vs_cpu_1t:,.1f}x vs {cpu_tag} (1T) | "
                f"{bres.speedup_vs_cpu_mt:,.1f}x vs {cpu_tag} ({bres.cpu_mt.threads}T)"
            )
        else:
            print(f"  Speedup    : {bres.speedup_vs_cpu_1t:,.1f}x vs {cpu_tag} (1T)")

    if args.json_out:
        print(f"  Report     : {Path(args.json_out).resolve()}")

    return 0 if all_passed else 1


def _print_raw_run_summary(res, json_out: str | None, *, emit_json: bool = False) -> None:
    summary = res.to_summary_dict()
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if emit_json:
        print(json.dumps(summary, indent=2))
        return
    print(f"[rtljet] ran '{res.module}' ({res.mode}) on {res.gpu_name}")
    print(
        f"  workload:   {res.num_instances:,} instances x {res.num_cycles:,} cycles "
        f"= {res.total_cycles / 1e6:.2f} Mcycles (seed={res.seed})"
    )
    print(f"  throughput: {res.gcycles_per_sec:.3f} Gcycles/s ({res.elapsed_ms:.2f} ms)")
    if res.jit_registers > 0:
        print(
            f"  jit_stats:  regs={res.jit_registers} spill={res.jit_spill_bytes} B "
            f"(max_regs={res.max_registers})"
        )
    print(
        f"  checksum:   xor_all=0x{res.xor_checksum:08x} "
        f"sig[0]=0x{res.signatures[0]:08x}"
        + (f" sig[1]=0x{res.signatures[1]:08x}" if len(res.signatures) > 1 else "")
    )
    if json_out:
        print(f"  report:     {Path(json_out).resolve()}")


def _cmd_run(args: argparse.Namespace) -> int:
    emit_json = bool(getattr(args, "json", False))
    if args.list_profiles:
        try:
            cfg = load_project_config(args.kernel)
        except ProjectError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if emit_json:
            print(
                json.dumps(
                    {
                        "project": cfg.name,
                        "config_path": str(cfg.config_path),
                        "default_profile": cfg.default_profile,
                        "profiles": {
                            pname: {
                                "backend": prof.backend,
                                "instances": prof.instances,
                                "cycles": prof.cycles,
                                "waveform": prof.waveform,
                                "out_dir": prof.out_dir,
                            }
                            for pname, prof in cfg.profiles.items()
                        },
                    },
                    indent=2,
                )
            )
            return 0
        print(f"Project '{cfg.name}' ({cfg.config_path}):")
        for pname, prof in cfg.profiles.items():
            mark = " (default)" if pname == cfg.default_profile else ""
            wf_part = f", wave={prof.waveform}" if prof.waveform else ""
            print(
                f"  {pname:<12} backend={prof.backend:<4} "
                f"instances={prof.instances:,} cycles={prof.cycles:,}{wf_part}{mark}"
            )
        return 0

    is_project_mode = args.kernel is None or resolve_project_config_path(args.kernel) is not None
    if not is_project_mode and (
        args.profile is not None
        or args.backend is not None
        or args.wave is not None
        or args.repro_fail is not None
    ):
        k_low = str(args.kernel).lower()
        if not k_low.endswith((".json", ".ptx", ".cubin")):
            is_project_mode = True

    if is_project_mode:
        extra_plugins: list[object] = []
        if args.junit_xml or args.cobertura_xml or args.strict_vacuity:
            from rtljet.ci_plugin import CiExportPlugin

            extra_plugins.append(
                CiExportPlugin(
                    name="cli-ci",
                    junit_xml=args.junit_xml,
                    cobertura_xml=args.cobertura_xml,
                    strict_vacuity=bool(args.strict_vacuity),
                )
            )
        try:
            pres = run_project(
                args.kernel,
                profile=args.profile,
                backend=args.backend,
                instances=args.instances,
                cycles=args.cycles,
                seed=args.seed,
                mode=args.mode,
                arch=args.arch,
                block_size=args.block_size,
                max_registers=args.max_regs if args.max_regs is not None else "auto",
                max_registers_override=(args.max_regs is not None),
                device_id=args.device,
                warmup=True if args.warmup else None,
                fast_compile=True if args.fast_compile else None,
                waveform=args.wave,
                out_dir=args.out_dir,
                repro_fail=args.repro_fail,
                extra_plugins=extra_plugins,
            )
        except ProjectError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        if pres.fallback_note:
            print(f"[rtljet] note: {pres.fallback_note}", file=sys.stderr)

        if pres.kind == "raw" and pres.raw_result is not None:
            if args.junit_xml or args.cobertura_xml or args.strict_vacuity:
                print(
                    "error: RTLJ_CI_UNSUPPORTED_TARGET: --junit-xml, --cobertura-xml, and --strict-vacuity "
                    "require a Bench verification project (with `entry = \"tb/bench.py\"`), not a raw-RTL project.",
                    file=sys.stderr,
                )
                return 1
            _print_raw_run_summary(pres.raw_result, args.json_out, emit_json=emit_json)
            return 0

        bres = pres.bench_result
        assert bres is not None
        from rtljet.ci_plugin import CiExportReport

        all_ci_reps = [
            v for v in bres.plugin_outputs.values() if isinstance(v, CiExportReport)
        ]
        all_vacuity_failures: list[str] = []
        ci_strict_failed = False
        for rep_i in all_ci_reps:
            if rep_i.strict_vacuity and rep_i.vacuity_failures:
                ci_strict_failed = True
                all_vacuity_failures.extend(rep_i.vacuity_failures)
        ci_rep = bres.plugin_outputs.get("cli-ci") or bres.plugin_outputs.get("ci") or (all_ci_reps[0] if all_ci_reps else None)
        eff_passed = bool(bres.passed) and not ci_strict_failed
        summary: dict[str, object] = {
            "project": pres.project_name,
            "profile": pres.profile_name,
            "backend": pres.effective_backend,
            "module": bres.module,
            "mode": bres.mode,
            "passed": eff_passed,
            "failed_instances": bres.failed_instances,
            "total_instances": bres.total_instances,
            "total_cycles": bres.total_cycles,
            "seed": bres.seed,
            "elapsed_ms": bres.elapsed_ms,
            "gcycles_per_sec": bres.gcycles_per_sec,
            "coverage": bres.coverage,
            "line_coverage": bres.line_coverage.to_dict() if bres.line_coverage is not None else None,
            "ci_export": ci_rep.to_dict() if (ci_rep is not None and hasattr(ci_rep, "to_dict")) else None,
            "waveform": str(pres.waveform_path) if pres.waveform_path else None,
            "repro_waveform": str(pres.repro_waveform_path) if pres.repro_waveform_path else None,
        }
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if emit_json:
            print(json.dumps(summary, indent=2))
            return 0 if eff_passed else 1

        status_str = "PASS" if eff_passed else "FAIL"
        print(
            f"[rtljet] {status_str} '{bres.module}' "
            f"[project={pres.project_name}, profile={pres.profile_name}, backend={pres.effective_backend}, mode={bres.mode}] "
            f"on {bres.gpu_name}"
        )
        per_inst_cycles = bres.total_cycles // max(1, bres.total_instances)
        print(
            f"  workload:   {bres.total_instances:,} instances x {per_inst_cycles:,} cycles "
            f"= {bres.total_cycles / 1e6:.2f} Mcycles (seed={bres.seed})"
        )
        print(f"  throughput: {bres.gcycles_per_sec:.3f} Gcycles/s ({bres.elapsed_ms:.2f} ms)")
        if bres.jit_registers > 0:
            print(f"  jit_stats:  regs={bres.jit_registers} spill={bres.jit_spill_bytes} B")
        if bres.coverage:
            cov_parts: list[str] = []
            for cname, bins in bres.coverage.items():
                hit = sum(1 for v in bins.values() if v > 0)
                cov_parts.append(f"{cname}={hit}/{len(bins)}")
            print(f"  coverage:   {', '.join(cov_parts)}")
        if pres.waveform_path is not None:
            print(f"  waveform:   {pres.waveform_path}")
        if not bres.passed and bres.first_fail is not None:
            ff = bres.first_fail
            kind_part = f"kind={ff.checker_kind}, " if ff.checker_kind else ""
            print(
                f"  first_fail: {ff.checker_name} ({kind_part}instance={ff.instance_id}, "
                f"cycle={ff.fail_cycle}, actual=0x{ff.actual:x}, expected=0x{ff.expected:x})"
            )
            if pres.repro_waveform_path is not None:
                print(f"  repro_wave: {pres.repro_waveform_path}")
            else:
                print("  hint:       re-run with `--repro-fail fail.vcd` or `--profile cpu` to capture a waveform")
        if args.json_out:
            print(f"  report:     {Path(args.json_out).resolve()}")
        if ci_strict_failed:
            for vf in all_vacuity_failures:
                print(f"  vacuity:    {vf}")
        return 0 if eff_passed else 1

    if args.junit_xml or args.cobertura_xml or args.strict_vacuity:
        print(
            "error: RTLJ_CI_UNSUPPORTED_TARGET: --junit-xml, --cobertura-xml, and --strict-vacuity "
            "require a Bench project directory or rtljet.toml (not a raw .manifest.json/.ptx/.cubin artifact).",
            file=sys.stderr,
        )
        return 1

    res = run_batch(
        args.kernel,
        instances=args.instances if args.instances is not None else 65536,
        cycles=args.cycles if args.cycles is not None else 1000,
        seed=args.seed if args.seed is not None else 1,
        mode=args.mode,
        block_size=args.block_size,
        max_registers=args.max_regs if args.max_regs is not None else "auto",
        device_id=args.device if args.device is not None else 0,
        warmup=args.warmup,
    )
    _print_raw_run_summary(res, args.json_out, emit_json=emit_json)
    return 0


def _cmd_repro(args: argparse.Namespace) -> int:
    emit_json = bool(getattr(args, "json", False))
    lib_exts = _parse_libext_args(args.libext)
    if args.verify_parity:
        rep = verify_parity(
            args.manifest,
            instances=args.instances,
            cycles=args.cycles,
            seed=args.seed,
            sources=args.sources,
            include_dirs=args.include_dir,
            lib_dirs=args.lib_dir,
            lib_exts=lib_exts,
            ordered_filelists=args.ordered_filelists,
            device_id=args.device,
        )
        if emit_json:
            print(
                json.dumps(
                    {
                        "command": "verify_parity",
                        "module": rep.module,
                        "mode": rep.mode,
                        "passed": rep.passed,
                        "checked_instances": rep.checked_instances,
                        "cycles": rep.cycles,
                        "seed": rep.seed,
                        "mismatches": [
                            {"instance_id": idx, "gpu_sig": gsig, "verilator_sig": vsig}
                            for idx, gsig, vsig in rep.mismatches
                        ],
                        "rtl_provenance_verified": rep.rtl_provenance_verified,
                    },
                    indent=2,
                )
            )
            return 0 if rep.passed else 1
        status = "PASS (100% bit-exact)" if rep.passed else f"FAIL ({len(rep.mismatches)} mismatches)"
        print(
            f"[rtljet] parity '{rep.module}' ({rep.mode}): {status} "
            f"[{rep.checked_instances} instances x {rep.cycles} cycles, seed={rep.seed}]"
        )
        for idx, gsig, vsig in rep.mismatches[:5]:
            print(f"  mismatch inst={idx}: gpu=0x{gsig:08x} verilator=0x{vsig:08x}")
        return 0 if rep.passed else 1

    res = reproduce_seed(
        args.manifest,
        instance_id=args.instance,
        cycles=args.cycles,
        seed=args.seed,
        waveform_out=args.wave,
        sources=args.sources,
        include_dirs=args.include_dir,
        lib_dirs=args.lib_dir,
        lib_exts=lib_exts,
        ordered_filelists=args.ordered_filelists,
        check_gpu=not args.no_gpu_check,
        device_id=args.device,
    )
    if emit_json:
        print(
            json.dumps(
                {
                    "command": "repro",
                    "module": res.module,
                    "mode": res.mode,
                    "instance_id": res.instance_id,
                    "seed": res.seed,
                    "cycles": res.cycles,
                    "verilator_sig": res.verilator_sig,
                    "gpu_sig": res.gpu_sig,
                    "parity_ok": res.parity_ok,
                    "waveform": str(res.waveform_path) if res.waveform_path else None,
                    "rtl_provenance_verified": res.rtl_provenance_verified,
                },
                indent=2,
            )
        )
        return 0 if (res.parity_ok is None or res.parity_ok) else 1
    print(
        f"[rtljet] repro '{res.module}' ({res.mode}) inst={res.instance_id} "
        f"seed={res.seed} cycles={res.cycles}"
    )
    print(f"  verilator_sig: 0x{res.verilator_sig:08x}")
    if res.gpu_sig is not None:
        tag = "MATCH" if res.parity_ok else "MISMATCH"
        print(f"  gpu_sig:       0x{res.gpu_sig:08x} ({tag})")
    if res.waveform_path:
        print(f"  waveform:      {res.waveform_path}")
    return 0 if (res.parity_ok is None or res.parity_ok) else 1


def _cmd_diff(args: argparse.Namespace) -> int:
    res = diff_tape_rtl(
        args.tape,
        args.gold,
        args.gate,
        gold_sources=args.gold_sources,
        gold_include_dirs=args.gold_include_dir,
        gold_ordered_filelists=args.gold_ordered_filelists,
        gate_sources=args.gate_sources,
        gate_include_dirs=args.gate_include_dir,
        gate_ordered_filelists=args.gate_ordered_filelists,
        check_reset_cycles=args.check_reset_cycles,
        ports=tuple(args.ports) if args.ports is not None else None,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "equivalent": res.equivalent,
                    "first_mismatch_cycle": res.first_mismatch_cycle,
                    "mismatched_ports": [
                        {
                            "name": pm.name,
                            "width": pm.width,
                            "gold_value": pm.gold_value,
                            "gate_value": pm.gate_value,
                        }
                        for pm in res.mismatched_ports
                    ],
                    "cycles_compared": res.cycles_compared,
                    "checked_cycles": res.cycles_compared,
                    "ports_compared": list(res.ports_compared),
                    "gold_sig": res.gold_sig,
                    "gate_sig": res.gate_sig,
                    "tape_path": str(res.tape_path),
                    "check_reset_cycles": res.check_reset_cycles,
                },
                indent=2,
            )
        )
    else:
        status = "EQUIVALENT" if res.equivalent else f"MISMATCH at cycle {res.first_mismatch_cycle}"
        print(
            f"[rtljet] diff {res.tape_path.name}: {status} "
            f"(cycles_compared={res.cycles_compared}, gold_sig=0x{res.gold_sig:08x}, gate_sig=0x{res.gate_sig:08x})"
        )
        for pm in res.mismatched_ports:
            print(f"  port '{pm.name}' ({pm.width}b): gold=0x{pm.gold_value:x} gate=0x{pm.gate_value:x}")
    return 0 if res.equivalent else 1


def _cmd_minimize(args: argparse.Namespace) -> int:
    skip_ports = list(args.skip_ports)
    if args.assert_manifest:
        if args.gold or args.gate:
            raise ValueError("Specify either --assert-manifest or (--gold and --gate), not both")
        if (
            args.target_port
            or args.check_reset_cycles
            or args.gold_sources
            or args.gate_sources
            or args.gold_include_dir
            or args.gate_include_dir
            or args.gold_ordered_filelists
            or args.gate_ordered_filelists
        ):
            raise ValueError(
                "--target-port, --check-reset-cycles, --gold-*, and --gate-* "
                "are only valid with --gold/--gate"
            )
        pred = make_verilator_assert_predicate(
            args.assert_manifest,
            sources=args.sources,
            include_dirs=args.include_dir,
            ordered_filelists=args.ordered_filelists,
            assert_match=args.assert_match,
        )
        manifest_path: str | None = args.assert_manifest
    else:
        if not (args.gold and args.gate):
            raise ValueError("Specify either --assert-manifest or both --gold and --gate")
        if args.assert_match is not None or args.sources or args.include_dir or args.ordered_filelists:
            raise ValueError(
                "--assert-match, --sources, -I/--include-dir, and -f/-F are only valid with --assert-manifest"
            )
        gate_data = json.loads(Path(args.gate).resolve().read_text(encoding="utf-8"))
        gate_rst = gate_data.get("reset_port")
        if isinstance(gate_rst, str) and gate_rst not in skip_ports:
            skip_ports.append(gate_rst)
        pred = make_diff_predicate(
            args.gold,
            args.gate,
            gold_sources=args.gold_sources,
            gold_include_dirs=args.gold_include_dir,
            gold_ordered_filelists=args.gold_ordered_filelists,
            gate_sources=args.gate_sources,
            gate_include_dirs=args.gate_include_dir,
            gate_ordered_filelists=args.gate_ordered_filelists,
            target_port=args.target_port,
            check_reset_cycles=args.check_reset_cycles,
        )
        manifest_path = args.gold

    res = minimize_tape(
        args.tape,
        pred,
        out_tape=args.out,
        manifest_path=manifest_path,
        minimize_cycles=not args.no_minimize_cycles,
        minimize_ports=not args.no_minimize_ports,
        minimize_bits=args.minimize_bits,
        skip_ports=tuple(skip_ports),
    )
    if args.json:
        print(
            json.dumps(
                {
                    "original_cycles": res.original_cycles,
                    "minimized_cycles": res.minimized_cycles,
                    "original_active_ports": res.original_active_ports,
                    "minimized_active_ports": res.minimized_active_ports,
                    "zeroed_ports": list(res.zeroed_ports),
                    "zeroed_bits": res.zeroed_bits,
                    "evaluations": res.evaluations,
                    "predicate_calls": res.evaluations,
                    "out_tape": str(res.out_tape),
                },
                indent=2,
            )
        )
    else:
        print(
            f"[rtljet] minimized {args.tape} -> {res.out_tape} "
            f"(cycles {res.original_cycles}->{res.minimized_cycles}, "
            f"zeroed_ports={list(res.zeroed_ports)}, zeroed_bits={res.zeroed_bits}, "
            f"evals={res.evaluations})"
        )
    return 0


def _cmd_toolchain_env(args: argparse.Namespace) -> int:
    try:
        snippet = format_toolchain_env(shell=args.shell)
    except ToolchainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(snippet)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rtljet",
        description="GPU-Accelerated Batch RTL Simulation & Python-Native Verification Engine",
    )
    parser.add_argument("--version", action="version", version=f"rtljet {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_init = sub.add_parser(
        "init",
        help="Scaffold a runnable RTLJet project from a template, showcase example, rtljet:<name>, gh:<owner>/<repo>, or URL",
    )
    p_init.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Target project directory (default: current directory)",
    )
    p_init.add_argument(
        "-t",
        "--template",
        default=None,
        help=(
            f"Template name or source (default: {DEFAULT_TEMPLATE_NAME}): "
            "starter, blank, apb3, axi4-lite, axis, sram, raw, rtljet:<name>, gh:<owner>/<repo>[@ref][//subdir], URL, or path"
        ),
    )
    p_init.add_argument(
        "-e",
        "--example",
        default=None,
        help="Showcase / benchmark example name (e.g. viterbi, cipher, dma-ctrl, or rtljet:/gh: source)",
    )
    p_init.add_argument(
        "-l",
        "--list",
        dest="list_items",
        action="store_true",
        help="List built-in templates and showcase examples and exit",
    )
    p_init.add_argument(
        "--list-templates",
        dest="list_items",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    p_init.add_argument("--name", default=None, help="Explicit project name (default: target directory name)")
    p_init.add_argument("--subdir", default=None, help="Subdirectory inside a remote or local template")
    p_init.add_argument(
        "--registry",
        default=None,
        help="Custom template registry JSON URL or local file path (overrides RTLJET_TEMPLATE_REGISTRY)",
    )
    p_init.add_argument("--sha256", default=None, help="Expected 64-hex SHA-256 digest for archive templates")
    p_init.add_argument("--force", action="store_true", help="Overwrite files if target directory is not empty")
    p_init.add_argument("--json", action="store_true", help="Output initialization result as JSON")
    p_init.set_defaults(func=_cmd_init)

    p_info = sub.add_parser("info", help="Show local EDA toolchain availability")
    p_info.add_argument("--json", action="store_true", help="Output environment info as JSON")
    p_info.set_defaults(func=_cmd_info)

    p_inspect = sub.add_parser(
        "inspect",
        help="Pure-Host pre-compilation simulatability & GPU resource inspection",
    )
    p_inspect.add_argument("sources", nargs="*", help="Verilog/SV source files or a single Yosys .json netlist")
    p_inspect.add_argument("-top", "--top", default=None, help="Top module name (required for Verilog/SV)")
    p_inspect.add_argument(
        "-f",
        "--filelist",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="EDA filelist resolved relative to CWD (repeatable)",
    )
    p_inspect.add_argument(
        "-F",
        "--filelist-rel",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="EDA filelist resolved relative to the filelist's own directory (repeatable)",
    )
    p_inspect.add_argument(
        "--frontend",
        choices=["auto", "yosys", "slang"],
        default="auto",
        help="RTL synthesis frontend (default: auto; prefers slang for .sv/SV-2012+ when available)",
    )
    p_inspect.add_argument("--no-synthesis-define", action="store_true", help="Do not implicitly define SYNTHESIS")
    p_inspect.add_argument("--ignore-assertions", action="store_true", help="Ignore RTL assertions during synthesis")
    p_inspect.add_argument("-I", "--include-dir", action="append", default=[], help="Verilog include directory")
    p_inspect.add_argument("-D", "--define", action="append", default=[], help="Verilog preprocessor macro")
    p_inspect.add_argument("-y", "--lib-dir", action="append", default=[], help="Library directory to search for undefined modules (repeatable)")
    p_inspect.add_argument("--libext", action="append", default=[], help="Library file extension(s), e.g. .v, .sv, or +libext+.v+.sv (repeatable)")
    p_inspect.add_argument("-G", "--param", action="append", default=[], metavar="KEY=VAL", help="Override top-level scalar RTL parameter (repeatable)")
    p_inspect.add_argument("--clock", default=None, help="Explicit clock port name")
    p_inspect.add_argument(
        "--clock-div",
        action="append",
        default=[],
        metavar="PORT=DIV[:PHASE]",
        help="Declare a multi-clock domain divider/phase (e.g. i_wclk=2, i_rclk=3, clk_slow=4:1; repeatable)",
    )
    p_inspect.add_argument(
        "--clock-alias",
        action="append",
        default=[],
        metavar="ALIAS=PRIMARY",
        help="Map an aliased synchronous gated-clock input port to the primary root clock (repeatable)",
    )
    p_inspect.add_argument("--reset", default=None, help="Explicit reset port name")
    p_inspect.add_argument(
        "--reset-alias",
        action="append",
        default=[],
        metavar="ALIAS=PRIMARY",
        help="Map an aliased reset input port to the primary root reset sharing the same polarity (repeatable)",
    )
    insp_rst = p_inspect.add_mutually_exclusive_group()
    insp_rst.add_argument("--reset-active-low", action="store_true", help="Force reset active-low")
    insp_rst.add_argument("--reset-active-high", action="store_true", help="Force reset active-high")
    p_inspect.add_argument("--block-size", type=int, default=128, help="Assumed CUDA block size (default: 128)")
    p_inspect.add_argument("--json", action="store_true", help="Output inspection report as JSON")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_compile = sub.add_parser(
        "compile",
        help="Compile Verilog/SV sources (or a Yosys JSON netlist) to NVPTX64 PTX/CUBIN",
    )
    p_compile.add_argument("sources", nargs="*", help="Verilog/SV source files or a single Yosys .json netlist")
    p_compile.add_argument("-top", "--top", default=None, help="Top module name (required for Verilog/SV)")
    p_compile.add_argument(
        "-f",
        "--filelist",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="EDA filelist resolved relative to CWD (repeatable)",
    )
    p_compile.add_argument(
        "-F",
        "--filelist-rel",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="EDA filelist resolved relative to the filelist's own directory (repeatable)",
    )
    p_compile.add_argument(
        "--frontend",
        choices=["auto", "yosys", "slang"],
        default="auto",
        help="RTL synthesis frontend (default: auto; prefers slang for .sv/SV-2012+ when available)",
    )
    p_compile.add_argument("--no-synthesis-define", action="store_true", help="Do not implicitly define SYNTHESIS")
    p_compile.add_argument("--ignore-assertions", action="store_true", help="Ignore RTL assertions during synthesis")
    p_compile.add_argument(
        "--mode",
        choices=["auto", "bitsliced", "word", "warp-kway"],
        default="auto",
        help="Backend compilation mode (default: auto)",
    )
    p_compile.add_argument(
        "--arch",
        default="auto",
        help="Target NVIDIA SM architecture (default: auto-detect local GPU or sm_89)",
    )
    p_compile.add_argument(
        "-o", "--out-dir", "--out", dest="out", default="build", help="Output directory (default: build)"
    )
    p_compile.add_argument("-I", "--include-dir", action="append", default=[], help="Verilog include directory")
    p_compile.add_argument("-D", "--define", action="append", default=[], help="Verilog preprocessor macro")
    p_compile.add_argument("-y", "--lib-dir", action="append", default=[], help="Library directory to search for undefined modules (repeatable)")
    p_compile.add_argument("--libext", action="append", default=[], help="Library file extension(s), e.g. .v, .sv, or +libext+.v+.sv (repeatable)")
    p_compile.add_argument("-G", "--param", action="append", default=[], metavar="KEY=VAL", help="Override top-level scalar RTL parameter (repeatable)")
    p_compile.add_argument("--clock", default=None, help="Explicit clock port name")
    p_compile.add_argument(
        "--clock-div",
        action="append",
        default=[],
        metavar="PORT=DIV[:PHASE]",
        help="Declare a multi-clock domain divider/phase (e.g. i_wclk=2, i_rclk=3, clk_slow=4:1; repeatable)",
    )
    p_compile.add_argument(
        "--clock-alias",
        action="append",
        default=[],
        metavar="ALIAS=PRIMARY",
        help="Map an aliased synchronous gated-clock input port to the primary root clock (repeatable)",
    )
    p_compile.add_argument("--reset", default=None, help="Explicit reset port name")
    p_compile.add_argument(
        "--reset-alias",
        action="append",
        default=[],
        metavar="ALIAS=PRIMARY",
        help="Map an aliased reset input port to the primary root reset sharing the same polarity (repeatable)",
    )
    rst_grp = p_compile.add_mutually_exclusive_group()
    rst_grp.add_argument("--reset-active-low", action="store_true", help="Force reset active-low")
    rst_grp.add_argument("--reset-active-high", action="store_true", help="Force reset active-high")
    p_compile.add_argument("--reset-cycles", type=int, default=2, help="Initial reset cycles (default: 2)")
    p_compile.add_argument(
        "--kway",
        type=int,
        choices=[2, 4, 8],
        default=None,
        help="Inter-Warp partition count K for warp-kway mode (default: auto 2 or 4)",
    )
    p_compile.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Threads/block for SharedMem layout (default: 128, or max(128, 32*K) for warp-kway)",
    )
    p_compile.add_argument("--cubin", action="store_true", help="Also assemble PTX to CUBIN via ptxas")
    p_compile.add_argument(
        "--random-init",
        action="store_true",
        help="Randomize unreset DFF initial values per instance",
    )
    p_compile.add_argument(
        "--mid-reset-prob",
        type=float,
        default=0.0,
        help="Per-cycle probability of mid-simulation reset assertion (word mode only)",
    )
    p_compile.add_argument(
        "--input-constraints",
        default=None,
        help="JSON string or file path mapping input port names to InputConstraint dicts (word mode only)",
    )
    p_compile.add_argument("--json", action="store_true", help="Output compilation summary as JSON")
    p_compile.set_defaults(func=_cmd_compile)

    p_run = sub.add_parser(
        "run",
        help="Run an RTLJet project (via rtljet.toml) or a compiled GPU batch kernel (.manifest.json/.ptx/.cubin)",
    )
    p_run.add_argument(
        "kernel",
        nargs="?",
        default=None,
        metavar="TARGET",
        help="Project directory / rtljet.toml (default: current directory) OR compiled .manifest.json/.ptx/.cubin",
    )
    p_run.add_argument("-p", "--profile", default=None, help="Profile name in rtljet.toml (e.g. default, gpu, cpu)")
    p_run.add_argument(
        "--list-profiles",
        action="store_true",
        help="List available profiles in rtljet.toml and exit",
    )
    p_run.add_argument(
        "--backend",
        choices=["auto", "gpu", "cpu"],
        default=None,
        help="Override execution backend for project runs ('auto', 'gpu', or 'cpu')",
    )
    p_run.add_argument(
        "-n",
        "--instances",
        type=int,
        default=None,
        help="Concurrent RTL instances (default: profile value in project mode, or 65536 for raw kernels)",
    )
    p_run.add_argument(
        "-c",
        "--cycles",
        type=int,
        default=None,
        help="Simulation cycles per instance (default: profile value in project mode, or 1000 for raw kernels)",
    )
    p_run.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base PRNG seed (default: profile value in project mode, or 1 for raw kernels)",
    )
    p_run.add_argument(
        "--mode",
        choices=["bitsliced", "word", "warp-kway"],
        default=None,
        help="Override kernel mode",
    )
    p_run.add_argument(
        "--arch",
        default=None,
        help="Override target NVIDIA SM architecture for project runs (e.g. sm_75, sm_89)",
    )
    p_run.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="CUDA threads per block (default: inherit from manifest or 128)",
    )
    p_run.add_argument(
        "--max-regs",
        type=_parse_max_regs_arg,
        default=None,
        help="Max registers per thread for PTX JIT ('auto', 'none', or integer in [16, 255])",
    )
    p_run.add_argument("--device", type=int, default=None, help="CUDA device index (default: 0)")
    p_run.add_argument("--warmup", action="store_true", help="Run one untimed warmup launch before timing")
    p_run.add_argument("--fast-compile", action="store_true", help="Use faster LLVM opt/llc passes for project runs")
    p_run.add_argument(
        "--wave",
        "--waveform",
        dest="wave",
        default=None,
        help="Output VCD/FST waveform path (project CPU backend)",
    )
    p_run.add_argument(
        "--repro-fail",
        default=None,
        help="On verification failure in project mode, auto-export a Verilator waveform (.vcd/.fst) to this path",
    )
    p_run.add_argument("-o", "--out-dir", default=None, help="Override build/cache directory for project runs")
    p_run.add_argument("--junit-xml", default=None, help="Export JUnit XML report via rtljet-ci plugin (project mode)")
    p_run.add_argument("--cobertura-xml", default=None, help="Export Cobertura line-coverage XML via rtljet-ci plugin (project mode)")
    p_run.add_argument(
        "--strict-vacuity",
        action="store_true",
        help="Fail CI export / exit non-zero if any assertion is never_enabled or any compare is vacuous",
    )
    p_run.add_argument("--json", action="store_true", help="Output JSON summary report to stdout")
    p_run.add_argument("--json-out", default=None, help="Write JSON summary report to this path")
    p_run.set_defaults(func=_cmd_run)

    p_bench = sub.add_parser(
        "benchmark",
        aliases=["bench"],
        help="Benchmark an RTLJet project (or built-in showcase suite when run outside a project)",
    )
    p_bench.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Project directory or rtljet.toml (omit outside a project to run built-in showcase suite)",
    )
    p_bench.add_argument(
        "--suite",
        action="store_true",
        help="Run the built-in showcase benchmark suite (viterbi, dma-ctrl, cipher) even inside a project",
    )
    p_bench.add_argument(
        "--cases",
        default=None,
        help=f"Comma-separated showcase cases for suite mode (default: {','.join(DEFAULT_BENCHMARK_SUITE_CASES)})",
    )
    p_bench.add_argument("--tag", default=None, help="Host tag recorded in suite JSON reports")
    p_bench.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed GPU repeats per scale in suite mode for median stability (default: 3)",
    )
    p_bench.add_argument(
        "--no-auto-install",
        action="store_true",
        help="Do not automatically install the managed EDA toolchain when missing in suite mode",
    )
    p_bench.add_argument("-p", "--profile", default=None, help="Profile name in rtljet.toml")
    p_bench.add_argument(
        "--gpu-instances",
        type=int,
        default=None,
        help="GPU concurrent instances (default: [benchmark].gpu_instances or 16384)",
    )
    p_bench.add_argument(
        "--cpu-instances",
        type=int,
        default=None,
        help="Verilator CPU instances per thread (default: [benchmark].cpu_instances or 128)",
    )
    p_bench.add_argument("-c", "--cycles", type=int, default=None, help="Simulation cycles per instance")
    p_bench.add_argument("--seed", type=int, default=None, help="Base PRNG seed")
    p_bench.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Parallel CPU workers for all-core Verilator benchmark (default: all logical CPU cores)",
    )
    p_bench.add_argument(
        "--mode",
        choices=["bitsliced", "word", "warp-kway"],
        default=None,
        help="Override GPU backend mode",
    )
    p_bench.add_argument("--arch", default=None, help="Override target NVIDIA SM architecture (e.g. sm_75, sm_89)")
    p_bench.add_argument("--block-size", type=int, default=None, help="CUDA threads per block")
    p_bench.add_argument(
        "--max-regs",
        type=_parse_max_regs_arg,
        default=None,
        help="Max registers per thread for PTX JIT ('auto', 'none', or integer in [16, 255])",
    )
    p_bench.add_argument("--device", type=int, default=None, help="CUDA device index (default: 0)")
    p_bench.add_argument("--parity-instances", type=int, default=None, help="Instances for 0-Diff parity check")
    p_bench.add_argument("--parity-cycles", type=int, default=None, help="Cycles for 0-Diff parity check")
    p_bench.add_argument("--skip-parity", action="store_true", help="Skip GPU vs Verilator 0-Diff parity check")
    p_bench.add_argument("--cpu-only", action="store_true", help="Benchmark Verilator CPU only (no CUDA GPU required)")
    p_bench.add_argument("-o", "--out-dir", default=None, help="Override benchmark build/cache directory")
    p_bench.add_argument("--json", action="store_true", help="Output JSON benchmark report to stdout")
    p_bench.add_argument("--json-out", default=None, help="Write JSON benchmark report to this path")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_repro = sub.add_parser(
        "repro",
        help="Reproduce a seed on Verilator (optional --wave .vcd/.fst) or verify GPU-vs-Verilator parity",
    )
    p_repro.add_argument("manifest", help="Compiled manifest (.manifest.json)")
    p_repro.add_argument("--instance", type=int, default=0, help="Instance ID to reproduce (default: 0)")
    p_repro.add_argument("--seed", type=int, default=1, help="Base PRNG seed (default: 1)")
    p_repro.add_argument("-c", "--cycles", type=int, default=1000, help="Simulation cycles (default: 1000)")
    p_repro.add_argument(
        "--wave",
        "--waveform",
        "--fst",
        dest="wave",
        default=None,
        help="Output waveform path (.vcd or .fst; .fst requires liblz4-dev)",
    )
    p_repro.add_argument("--verify-parity", action="store_true", help="Cross-check N instances against GPU")
    p_repro.add_argument("-n", "--instances", type=int, default=64, help="Instances for --verify-parity (default: 64)")
    p_repro.add_argument("--sources", nargs="*", default=[], help="Override Verilog/SV source paths")
    p_repro.add_argument("-I", "--include-dir", action="append", default=[], help="Override Verilog include directory")
    p_repro.add_argument("-y", "--lib-dir", action="append", default=[], help="Override library directory (repeatable)")
    p_repro.add_argument("--libext", action="append", default=[], help="Override library file extension(s) (repeatable)")
    p_repro.add_argument(
        "-f",
        "--filelist",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="Override filelist resolved relative to CWD (repeatable)",
    )
    p_repro.add_argument(
        "-F",
        "--filelist-rel",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="Override filelist resolved relative to filelist parent (repeatable)",
    )
    p_repro.add_argument("--no-gpu-check", action="store_true", help="Skip GPU comparison during single-seed repro")
    p_repro.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0)")
    p_repro.add_argument("--json", action="store_true", help="Output repro/parity result as JSON")
    p_repro.set_defaults(func=_cmd_repro)

    p_diff = sub.add_parser(
        "diff",
        help="Differential replay of a .tape v2 on gold vs gate RTL manifests",
    )
    p_diff.add_argument("tape", help="Input .tape v2 file")
    p_diff.add_argument("gold", help="Gold manifest (.manifest.json)")
    p_diff.add_argument("gate", help="Gate manifest (.manifest.json)")
    p_diff.add_argument("--gold-sources", nargs="*", default=[], help="Override gold Verilog/SV source paths")
    p_diff.add_argument("--gold-include-dir", action="append", default=[], help="Override gold include directory")
    p_diff.add_argument(
        "--gold-filelist",
        dest="gold_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="Override gold -f filelist (CWD-relative)",
    )
    p_diff.add_argument(
        "--gold-filelist-rel",
        dest="gold_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="Override gold -F filelist (filelist-dir-relative)",
    )
    p_diff.add_argument("--gate-sources", nargs="*", default=[], help="Override gate Verilog/SV source paths")
    p_diff.add_argument("--gate-include-dir", action="append", default=[], help="Override gate include directory")
    p_diff.add_argument(
        "--gate-filelist",
        dest="gate_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="Override gate -f filelist (CWD-relative)",
    )
    p_diff.add_argument(
        "--gate-filelist-rel",
        dest="gate_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="Override gate -F filelist (filelist-dir-relative)",
    )
    p_diff.add_argument("--check-reset-cycles", action="store_true", help="Include reset cycles in comparison")
    p_diff.add_argument("--ports", nargs="+", default=None, help="Compare only the specified output port(s)")
    p_diff.add_argument("--json", action="store_true", help="Output diff result as JSON")
    p_diff.set_defaults(func=_cmd_diff)

    p_min = sub.add_parser(
        "minimize",
        help="Delta-debug minimize a failing .tape v2 counterexample",
    )
    p_min.add_argument("tape", help="Input failing .tape v2 file")
    p_min.add_argument("-o", "--out", required=True, help="Output minimized .tape v2 path")
    p_min.add_argument(
        "--gold",
        default=None,
        help="Gold manifest (.manifest.json) for diff predicate (also used for compat & reset-port protection)",
    )
    p_min.add_argument("--gate", default=None, help="Gate manifest (.manifest.json) for diff predicate")
    p_min.add_argument("--gold-sources", nargs="*", default=[], help="Override gold Verilog/SV sources")
    p_min.add_argument("--gold-include-dir", action="append", default=[], help="Override gold include directory")
    p_min.add_argument(
        "--gold-filelist",
        dest="gold_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="Override gold -f filelist",
    )
    p_min.add_argument(
        "--gold-filelist-rel",
        dest="gold_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="Override gold -F filelist",
    )
    p_min.add_argument("--gate-sources", nargs="*", default=[], help="Override gate Verilog/SV sources")
    p_min.add_argument("--gate-include-dir", action="append", default=[], help="Override gate include directory")
    p_min.add_argument(
        "--gate-filelist",
        dest="gate_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="Override gate -f filelist",
    )
    p_min.add_argument(
        "--gate-filelist-rel",
        dest="gate_ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="Override gate -F filelist",
    )
    p_min.add_argument("--target-port", default=None, help="Focus diff predicate on a single output port")
    p_min.add_argument("--check-reset-cycles", action="store_true", help="Include reset cycles in diff predicate")
    p_min.add_argument("--assert-manifest", default=None, help="Manifest for Verilator RTL assert predicate")
    p_min.add_argument("--sources", nargs="*", default=[], help="Override sources for --assert-manifest")
    p_min.add_argument("-I", "--include-dir", action="append", default=[], help="Override include dir for --assert-manifest")
    p_min.add_argument(
        "-f",
        "--filelist",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=False,
        default=[],
        help="Override -f filelist for --assert-manifest",
    )
    p_min.add_argument(
        "-F",
        "--filelist-rel",
        dest="ordered_filelists",
        action=_OrderedFilelistAction,
        relative_to_file=True,
        default=[],
        help="Override -F filelist for --assert-manifest",
    )
    p_min.add_argument(
        "--assert-match",
        default=None,
        help="Case-insensitive substring filter to pin a specific RTL assertion",
    )
    p_min.add_argument("--no-minimize-cycles", action="store_true", help="Disable active-cycle bisection")
    p_min.add_argument("--no-minimize-ports", action="store_true", help="Disable port zeroing")
    p_min.add_argument("--minimize-bits", action="store_true", help="Enable per-bit zeroing (width <= 64)")
    p_min.add_argument("--skip-ports", nargs="*", default=[], help="Ports to keep unmodified")
    p_min.add_argument("--json", action="store_true", help="Output minimize summary as JSON")
    p_min.set_defaults(func=_cmd_minimize)

    p_tc = sub.add_parser(
        "toolchain",
        help="Manage user-space RTLJet EDA + LLVM toolchain",
    )
    tc_sub = p_tc.add_subparsers(dest="toolchain_cmd")

    p_tc_install = tc_sub.add_parser("install", help="Install and activate user-space toolchain")
    p_tc_install.add_argument("--version", default=None, help="Release version to install (default: registry default)")
    p_tc_install.add_argument(
        "--registry",
        default=None,
        help="Custom registry JSON URL (http/https/file) or local file path (overrides RTLJET_TOOLCHAIN_REGISTRY)",
    )
    p_tc_install.add_argument(
        "--mirror",
        default=None,
        help="Mirror base URL or local directory (preserves registry SHA-256 verification)",
    )
    p_tc_install.add_argument(
        "--from-archive",
        default=None,
        help="Offline installation from a local .tar.xz/.tgz/.zip archive",
    )
    p_tc_install.add_argument("--sha256", default=None, help="Expected 64-hex SHA-256 checksum")
    p_tc_install.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Explicitly allow installing an archive without a pinned SHA-256 checksum",
    )
    p_tc_install.add_argument("--force", action="store_true", help="Reinstall even if version already exists")
    p_tc_install.add_argument("--json", action="store_true", help="Output install result as JSON")
    p_tc_install.set_defaults(func=_cmd_toolchain_install)

    p_tc_status = tc_sub.add_parser("status", help="Show managed toolchain and external tool status")
    p_tc_status.add_argument("--json", action="store_true", help="Output status as JSON")
    p_tc_status.set_defaults(func=_cmd_toolchain_status)

    p_tc_env = tc_sub.add_parser("env", help="Print shell PATH export snippet for active managed toolchain")
    default_shell = "powershell" if os.name == "nt" else "sh"
    p_tc_env.add_argument(
        "--shell",
        choices=("sh", "fish", "powershell", "cmd"),
        default=default_shell,
        help=f"Target shell syntax (default: {default_shell})",
    )
    p_tc_env.set_defaults(func=_cmd_toolchain_env)

    p_tc.set_defaults(func=lambda _a: (p_tc.print_help() or 0))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
