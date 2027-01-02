"""Automatic failure minimization (.tape v2 Delta Debugging)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from rtljet.frontend.filelist import validate_top_identifier
from rtljet.repro.diff import diff_tape_rtl
from rtljet.repro.tape import (
    TapeHeader,
    _generate_dumb_tape_verilator_cpp,
    read_tape,
    validate_tape_manifest_compat,
    write_tape,
)
from rtljet.repro.verilator import (
    _build_cached_verilator_binary,
    normalize_clock_aliases,
    normalize_reset_aliases,
    resolve_manifest_lib_args,
    resolve_repro_overrides,
)


@dataclass(frozen=True)
class TapeMinimizeResult:
    original_cycles: int
    minimized_cycles: int
    zeroed_ports: tuple[str, ...]
    zeroed_bits: int
    evaluations: int
    out_tape: Path
    original_active_ports: int = 0
    minimized_active_ports: int = 0


def make_diff_predicate(
    gold_manifest_path: str | Path,
    gate_manifest_path: str | Path,
    *,
    gold_sources: Sequence[str | Path] = (),
    gold_include_dirs: Sequence[str | Path] = (),
    gold_filelists: Sequence[str | Path] = (),
    gold_filelists_rel: Sequence[str | Path] = (),
    gold_ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    gate_sources: Sequence[str | Path] = (),
    gate_include_dirs: Sequence[str | Path] = (),
    gate_filelists: Sequence[str | Path] = (),
    gate_filelists_rel: Sequence[str | Path] = (),
    gate_ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    target_port: str | None = None,
    check_reset_cycles: bool = False,
) -> Callable[[Path], bool]:
    """Build a failure predicate that returns True when gold and gate RTL diverge on the candidate tape."""

    def _pred(candidate_tape: Path) -> bool:
        res = diff_tape_rtl(
            candidate_tape,
            gold_manifest_path,
            gate_manifest_path,
            gold_sources=gold_sources,
            gold_include_dirs=gold_include_dirs,
            gold_filelists=gold_filelists,
            gold_filelists_rel=gold_filelists_rel,
            gold_ordered_filelists=gold_ordered_filelists,
            gate_sources=gate_sources,
            gate_include_dirs=gate_include_dirs,
            gate_filelists=gate_filelists,
            gate_filelists_rel=gate_filelists_rel,
            gate_ordered_filelists=gate_ordered_filelists,
            check_reset_cycles=check_reset_cycles,
            ports=(target_port,) if target_port is not None else None,
        )
        return not res.equivalent

    return _pred


def _classify_assert_run(
    returncode: int,
    stdout: str,
    stderr: str,
    *,
    assert_match: str | None = None,
) -> bool:
    """Return True only for a genuine Verilator RTL assertion failure matching assert_match (if given)."""
    if returncode == 0:
        return False
    diag = f"{stderr}\n{stdout}"
    assert_lines = [line.lower() for line in diag.splitlines() if "assertion failed" in line.lower()]
    if assert_lines:
        if assert_match is not None:
            needle = assert_match.strip().lower()
            return any(needle in line for line in assert_lines)
        return True
    raise RuntimeError(
        f"Verilator assert predicate runner failed unexpectedly (exit {returncode}):\n{diag.strip()}"
    )


def make_verilator_assert_predicate(
    manifest_path: str | Path,
    *,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    assert_match: str | None = None,
) -> Callable[[Path], bool]:
    """Build a failure predicate using a cached Verilator runner compiled with ``--assert``.

    Pass ``assert_match`` (case-insensitive substring, e.g. ``dut.sv:42`` or assertion label)
    to prevent minimizing into a *different* RTL assertion when multiple assertions exist.
    Non-assertion crashes or I/O errors raise ``RuntimeError`` instead of returning ``False``.
    """
    if assert_match is not None and not assert_match.strip():
        raise ValueError("assert_match must be a non-empty string")

    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    # Reject manifests compiled with ignore_assertions=True BEFORE Verilator lookup, provenance check, or build.
    rec_raw = manifest.get("effective_recipe")
    rec_ign = bool(rec_raw.get("ignore_assertions", False)) if isinstance(rec_raw, dict) else False
    if rec_ign or bool(manifest.get("ignore_assertions", False)):
        raise ValueError(
            "RTLJ_ASSERT_MANIFEST_IGNORED: this manifest was compiled with ignore_assertions=True "
            "and cannot be used for --assert-manifest minimization; recompile with ignore_assertions=False."
        )

    from rtljet.toolchain import find_verilator

    verilator = find_verilator()
    if not verilator:
        raise FileNotFoundError("verilator not found in PATH or managed toolchain")

    # Upfront provenance fail-fast verification at predicate creation
    resolve_repro_overrides(
        manifest,
        sources=sources,
        include_dirs=include_dirs,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        label="assert",
    )
    top = validate_top_identifier(str(manifest["module"]))
    # Closure-local cache keyed by the full pre-build-validated R26a cache_key (via _build_cached_verilator_binary)
    local_builds: dict[str, Path] = {}
    local_tmpdirs: list[tempfile.TemporaryDirectory[str]] = []

    def _cleanup_tmpdirs(dirs: list[tempfile.TemporaryDirectory[str]]) -> None:
        for d in dirs:
            d.cleanup()

    def _pred(candidate_tape: Path) -> bool:
        tpath = Path(candidate_tape).resolve()
        header, _ = read_tape(tpath)
        if header.version < 2:
            raise ValueError(
                "make_verilator_assert_predicate requires .tape v2 (v1 tapes are strict single-build only)"
            )
        if header.module != manifest.get("module"):
            raise ValueError(
                f"Tape module '{header.module}' does not match manifest module '{manifest.get('module')}'"
            )
        if header.total_cycles > 0xFFFFFFFF or header.reset_cycles > 0xFFFFFFFF or header.words_per_cycle > 0xFFFFFFFF:
            raise ValueError(
                f"Tape header counts exceed 32-bit runner limits "
                f"(total_cycles={header.total_cycles}, reset_cycles={header.reset_cycles}, wpc={header.words_per_cycle})"
            )
        # Re-verify provenance at every predicate invocation before build or cache lookup.
        src_list, eff_incdirs, eff_defines, _rtl_prov_ok = resolve_repro_overrides(
            manifest,
            sources=sources,
            include_dirs=include_dirs,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            label="assert",
        )
        eff_libdirs, eff_libexts = resolve_manifest_lib_args(
            manifest,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
        )
        public_unreset = validate_tape_manifest_compat(manifest, header, label="assert")
        cpp_src = _generate_dumb_tape_verilator_cpp(manifest, header, trace_fmt=None)
        td_obj = tempfile.TemporaryDirectory(prefix="rtljet_assert_pred_")
        exe_path, cache_hit = _build_cached_verilator_binary(
            verilator_exe=verilator,
            top=top,
            cpp_src=cpp_src,
            cpp_filename=f"tb_assert_{top}.cpp",
            sources=src_list,
            build_dir=Path(td_obj.name),
            extra_flags=("--assert",),
            include_dirs=eff_incdirs,
            defines=eff_defines,
            lib_dirs=eff_libdirs,
            lib_exts=eff_libexts,
            trace_fmt=None,
            public_flat_rw=bool(public_unreset),
            clock_aliases=normalize_clock_aliases(manifest.get("clock_aliases")),
            reset_aliases=normalize_reset_aliases(manifest.get("reset_aliases")),
            effective_recipe=manifest.get("effective_recipe"),
            recipe_mode="assert",
            local_cache=local_builds,
        )
        if cache_hit:
            td_obj.cleanup()
        else:
            local_tmpdirs.append(td_obj)
        run_cmd = [
            str(exe_path),
            str(tpath),
            str(header.total_cycles),
            str(header.reset_cycles),
            str(header.words_per_cycle),
            str(header.seed & 0xFFFFFFFF),
            str(header.instance_id & 0xFFFFFFFF),
        ]
        proc = subprocess.run(run_cmd, capture_output=True, text=True)
        return _classify_assert_run(proc.returncode, proc.stdout, proc.stderr, assert_match=assert_match)

    weakref.finalize(_pred, _cleanup_tmpdirs, local_tmpdirs)
    return _pred


def make_cpu_actor_predicate(
    bench: object,
    *,
    out_dir: str | Path,
    checker_id: int | None = None,
    subcode: int | None = None,
    vir: object | None = None,
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
) -> Callable[[Path], bool]:
    """Build a failure predicate using the cached CPU Verilator backend for Actor/Sequencer faults.

    Evaluates each candidate `.tape` horizon (`header.cycles`) on the exact `(seed, instance_id)`
    against the cached CPU Bench executable. Use with `minimize_tape(..., minimize_ports=False)`
    to bisect the minimal failing cycle horizon for Actor `check()`, `timeout`, or `oob` faults.
    """
    from rtljet.verify.cpu_runner import run_bench_cpu

    out_root = Path(out_dir).resolve()
    eff_vir = vir if vir is not None else bench.lower()  # type: ignore[attr-defined]
    baseline_words: list[int] | None = None

    def _pred(candidate_tape: Path) -> bool:
        nonlocal baseline_words
        tpath = Path(candidate_tape).resolve()
        header, words = read_tape(tpath)
        if header.version < 2:
            raise ValueError("make_cpu_actor_predicate requires .tape v2")
        if baseline_words is None:
            baseline_words = list(words)
        elif words != baseline_words[: len(words)]:
            raise ValueError(
                "make_cpu_actor_predicate is a horizon-only predicate (Actor stimulus is generated internally); "
                "pass minimize_ports=False and minimize_bits=False to minimize_tape()."
            )
        if header.cycles <= 0:
            return False
        res, _ = run_bench_cpu(
            bench,
            eff_vir,  # type: ignore[arg-type]
            instances=1,
            cycles=header.cycles,
            seed=header.seed,
            out_dir=out_root,
            waveform=None,
            waveform_instance=header.instance_id,
            inst_start=header.instance_id,
            runtime_params=runtime_params,
        )
        ff = res.first_fail
        if ff is None:
            return False
        if checker_id is not None and ff.checker_id != checker_id:
            return False
        if subcode is not None and ff.subcode != subcode:
            return False
        if checker_id is None and subcode is None and ff.subcode not in (6, 7, 8, 9):
            return False
        return True

    return _pred


def _candidate_header(header: TapeHeader, cycles: int) -> TapeHeader:
    eff = (
        min(header.effective_active_cycles, cycles)
        if header.effective_active_cycles is not None
        else None
    )
    return TapeHeader(
        artifact_hash=header.artifact_hash,
        module=header.module,
        mode=header.mode,
        seed=header.seed,
        instance_id=header.instance_id,
        cycles=cycles,
        reset_cycles=header.reset_cycles,
        total_cycles=header.reset_cycles + cycles,
        clock_port=header.clock_port,
        words_per_cycle=header.words_per_cycle,
        port_schema=header.port_schema,
        gpu_sig=0,
        version=header.version,
        init_policy=header.init_policy,
        init_plan_hash=header.init_plan_hash,
        effective_active_cycles=eff,
        clock_aliases=header.clock_aliases,
        reset_aliases=header.reset_aliases,
        clocks=header.clocks,
    )


def minimize_tape(
    tape_path: str | Path,
    predicate: Callable[[Path], bool],
    *,
    out_tape: str | Path,
    manifest_path: str | Path | None = None,
    minimize_cycles: bool = True,
    minimize_ports: bool = True,
    minimize_bits: bool = False,
    skip_ports: Sequence[str] = (),
) -> TapeMinimizeResult:
    """Delta-debug a failing .tape v2 by bisecting active cycles, zeroing ports, and optionally clearing bits.

    Notes:
    - Pass 1 (cycle bisection) assumes a prefix-monotone failure predicate; pass
      ``minimize_cycles=False`` for non-monotone predicates.
    - Phases 2 and 3 modify only active cycles (``reset_cycles .. total_cycles - 1``)
      and preserve reset-cycle stimulus intact. Pass ``manifest_path`` to validate
      compatibility and automatically protect its ``reset_port``, or pass reset ports
      explicitly in ``skip_ports`` so active-low resets are not clamped to 0.
    - Any rewritten tape clears ``gpu_sig=0`` (invalidating the original GPU signature);
      replay it using ``cross_build=True`` or the original failure predicate.
    """
    tpath = Path(tape_path).resolve()
    header, words = read_tape(tpath)
    if header.version < 2:
        raise ValueError(
            "minimize_tape requires .tape v2 (v1 tapes are immutable single-build artifacts)"
        )

    schema_names = {p.name for p in header.port_schema}
    skip_set = set(skip_ports)
    unknown_skips = sorted(skip_set - schema_names)
    if unknown_skips:
        raise ValueError(
            f"Unknown port(s) in skip_ports: {unknown_skips}; available: {sorted(schema_names)}"
        )
    if manifest_path is not None:
        mpath = Path(manifest_path).resolve()
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        validate_tape_manifest_compat(manifest, header, label="minimize")
        rst_port = manifest.get("reset_port")
        if isinstance(rst_port, str) and rst_port in schema_names:
            skip_set.add(rst_port)

    evaluations = 1
    if not predicate(tpath):
        raise ValueError("Original tape does not satisfy the failure predicate")

    cur_cycles = header.cycles
    cur_words = list(words)
    wpc = header.words_per_cycle
    rc = header.reset_cycles
    zeroed_ports: list[str] = []
    zeroed_bits = 0
    accepted_any_edit = False

    port_layout: list[tuple[str, int, int, int]] = []
    word_off = 0
    for p in header.port_schema:
        port_layout.append((p.name, p.width, word_off, p.limbs))
        word_off += p.limbs

    def _count_active_ports(buf: Sequence[int], active_cycles: int) -> int:
        if active_cycles <= 0:
            return 0
        cnt = 0
        for _pname, _pw, poff, plimbs in port_layout:
            if any(
                buf[cyc * wpc + poff + li] != 0
                for cyc in range(rc, rc + active_cycles)
                for li in range(plimbs)
            ):
                cnt += 1
        return cnt

    original_active_ports = _count_active_ports(cur_words, cur_cycles)

    with tempfile.TemporaryDirectory(prefix="rtljet_minimize_") as td:
        tmp_cand = Path(td) / "candidate.tape"

        def _test(cand_cycles: int, cand_words: list[int]) -> bool:
            nonlocal evaluations
            write_tape(tmp_cand, _candidate_header(header, cand_cycles), cand_words)
            evaluations += 1
            return bool(predicate(tmp_cand))

        # Pass 1: Binary-search shortest active cycle count in [1, cur_cycles].
        if minimize_cycles and cur_cycles > 1:
            lo, hi = 1, cur_cycles
            while lo < hi:
                mid = (lo + hi) // 2
                if _test(mid, cur_words[: (rc + mid) * wpc]):
                    hi = mid
                else:
                    lo = mid + 1
            if hi < cur_cycles:
                accepted_any_edit = True
            cur_cycles = hi
            cur_words = cur_words[: (rc + cur_cycles) * wpc]

        # Pass 2: Clamp each non-skipped input port to 0 across all active cycles.
        if minimize_ports and cur_cycles > 0:
            for pname, _pw, poff, plimbs in port_layout:
                if pname in skip_set:
                    continue
                has_nonzero = any(
                    cur_words[cyc * wpc + poff + li] != 0
                    for cyc in range(rc, rc + cur_cycles)
                    for li in range(plimbs)
                )
                if not has_nonzero:
                    continue
                cand_words = list(cur_words)
                for cyc in range(rc, rc + cur_cycles):
                    base = cyc * wpc + poff
                    for li in range(plimbs):
                        cand_words[base + li] = 0
                if _test(cur_cycles, cand_words):
                    cur_words = cand_words
                    zeroed_ports.append(pname)
                    accepted_any_edit = True

        # Pass 3: Optionally clear individual active bits on remaining ports (width <= 64).
        if minimize_bits and cur_cycles > 0:
            zeroed_set = set(zeroed_ports)
            for pname, pw, poff, plimbs in port_layout:
                if pname in skip_set or pname in zeroed_set or pw > 64:
                    continue
                active_mask = 0
                for cyc in range(rc, rc + cur_cycles):
                    base = cyc * wpc + poff
                    for li in range(plimbs):
                        active_mask |= cur_words[base + li] << (32 * li)
                if active_mask == 0:
                    continue
                for bit in range(pw):
                    if ((active_mask >> bit) & 1) == 0:
                        continue
                    li = bit // 32
                    clear_mask = ~(1 << (bit % 32)) & 0xFFFFFFFF
                    cand_words = list(cur_words)
                    for cyc in range(rc, rc + cur_cycles):
                        cand_words[cyc * wpc + poff + li] &= clear_mask
                    if _test(cur_cycles, cand_words):
                        cur_words = cand_words
                        zeroed_bits += 1
                        accepted_any_edit = True

    final_dest = Path(out_tape).resolve()
    final_dest.parent.mkdir(parents=True, exist_ok=True)
    final_hdr = _candidate_header(header, cur_cycles) if accepted_any_edit else header
    fd, tmp_name = tempfile.mkstemp(dir=final_dest.parent, prefix=f".{final_dest.name}.", suffix=".tmp")
    os.close(fd)
    tmp_out = Path(tmp_name)
    try:
        write_tape(tmp_out, final_hdr, cur_words)
        if not accepted_any_edit:
            evaluations += 1
            if not predicate(tmp_out):
                raise RuntimeError("Staged output tape unexpectedly failed the failure predicate")
        os.replace(tmp_out, final_dest)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise

    minimized_active_ports = _count_active_ports(cur_words, cur_cycles)
    return TapeMinimizeResult(
        original_cycles=header.cycles,
        minimized_cycles=cur_cycles,
        zeroed_ports=tuple(zeroed_ports),
        zeroed_bits=zeroed_bits,
        evaluations=evaluations,
        out_tape=final_dest,
        original_active_ports=original_active_ports,
        minimized_active_ports=minimized_active_ports,
    )
