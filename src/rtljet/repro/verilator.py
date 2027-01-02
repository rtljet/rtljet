"""Verilator single-seed waveform reproducer and bit-exact GPU parity verifier."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rtljet.compiler.nvptx import _get_cache_dir
from rtljet.compiler.prng import (
    MAX_BS_IN_BANKS,
    PHILOX_CPP_HELPER,
    SIG_INIT,
    SIG_MIX_CPP_HELPER,
    bs_input_triple,
)
from rtljet.compiler.stimulus import (
    MID_RESET_STREAM_KEY,
    RAND_INIT_C0,
    InputConstraint,
    emit_constrained_word_cpp,
)
from rtljet.frontend.filelist import (
    extract_verilator_prebuild_deps,
    resolve_design_inputs,
    validate_cpp_identifier,
    validate_hier_net_identifier,
    validate_libext_entry,
    validate_top_identifier,
)
from rtljet.frontend.netlist import normalize_clocks
from rtljet.frontend.yosys import EffectiveCompileRecipe
from rtljet.runtime.runner import run_batch
from rtljet.toolchain import find_tool


@dataclass(frozen=True)
class ReproResult:
    module: str
    mode: str
    instance_id: int
    seed: int
    cycles: int
    verilator_sig: int
    gpu_sig: int | None
    parity_ok: bool | None
    waveform_path: Path | None
    rtl_provenance_verified: bool = True


@dataclass(frozen=True)
class ParityReport:
    module: str
    mode: str
    checked_instances: int
    cycles: int
    seed: int
    mismatches: list[tuple[int, int, int]]  # (instance_id, gpu_sig, verilator_sig)
    rtl_provenance_verified: bool = True

    @property
    def passed(self) -> bool:
        return len(self.mismatches) == 0


def derive_verilator_flags(
    effective_recipe: EffectiveCompileRecipe | Mapping[str, Any] | None,
    *,
    mode: str = "raw",
    user_defines: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Derive 1:1 Verilator ``(extra_flags, extra_defines)`` from ``EffectiveCompileRecipe``.

    - Historical manifests without ``effective_recipe`` (``None``) strictly preserve legacy
      Verilator behavior (never retroactively injecting ``-DSYNTHESIS=1``, ``-DFORMAL=1``,
      ``--default-language 1800-2017``, ``--no-timing``, or ``--no-assert``).
    - ``mode="assert"`` (used by ``make_verilator_assert_predicate``) explicitly adds ``--assert``
      so Verilator 5.032/5.055 executes SV assertions.
    - ``mode="raw"`` adds ``--no-assert`` when ``ignore_assertions=True``; ``mode="replay"`` /
      ``mode="diff"`` / ``mode="cpu"`` leave assertion control to call-site ``extra_flags``.
    """
    if effective_recipe is None:
        return (("--assert",) if mode == "assert" else ()), ()

    if isinstance(effective_recipe, EffectiveCompileRecipe):
        fe = effective_recipe.frontend_used
        sv_std = effective_recipe.sv_std
        synth_def = effective_recipe.synthesis_define
        formal_def = effective_recipe.formal_define
        ign_timing = effective_recipe.ignore_timing
        ign_assert = effective_recipe.ignore_assertions
        rec_defs = effective_recipe.defines
        rec_params: tuple[tuple[str, str], ...] = effective_recipe.params
    elif isinstance(effective_recipe, Mapping):
        fe = str(effective_recipe.get("frontend_used", "yosys"))
        sv_std = str(effective_recipe.get("sv_std", "1800-2017" if fe == "slang" else "sv"))
        synth_def = bool(effective_recipe.get("synthesis_define", True))
        formal_def = bool(effective_recipe.get("formal_define", False))
        ign_timing = bool(effective_recipe.get("ignore_timing", True))
        ign_assert = bool(effective_recipe.get("ignore_assertions", False))
        rec_defs = tuple(str(d) for d in effective_recipe.get("defines", ()))
        raw_p = effective_recipe.get("params")
        rec_params = (
            tuple(sorted((str(k), str(v)) for k, v in raw_p.items()))
            if isinstance(raw_p, Mapping) and raw_p
            else ()
        )
    else:
        raise ValueError(f"Malformed effective_recipe: expected EffectiveCompileRecipe or mapping, got {type(effective_recipe).__name__}")

    flags: list[str] = ["--relative-includes"]
    if fe == "slang":
        flags.extend(["--default-language", sv_std or "1800-2017"])
    if ign_timing:
        flags.append("--no-timing")
    if mode == "assert":
        flags.append("--assert")
    elif mode == "raw" and ign_assert:
        flags.append("--no-assert")
    for pk, pv in rec_params:
        flags.append(f"-G{pk}={pv}")

    all_user_keys = {d.split("=", 1)[0].strip() for d in (*rec_defs, *user_defines)}
    extra_defs: list[str] = []
    if synth_def and "SYNTHESIS" not in all_user_keys:
        extra_defs.append("SYNTHESIS=1")
    if formal_def and "FORMAL" not in all_user_keys:
        extra_defs.append("FORMAL=1")
    return tuple(flags), tuple(extra_defs)


def effective_verilator_include_dirs(
    effective_recipe: EffectiveCompileRecipe | Mapping[str, Any] | None,
    sources: Sequence[str | Path],
    include_dirs: Sequence[str | Path],
) -> list[Path]:
    """Compute Verilator ``-I`` search dirs aligned with the synthesis frontend's include order.

    - ``frontend_used == "slang"``: locked ``read_slang --incdir-first`` + ``verilator --relative-includes``
      searches explicit ``-I`` dirs first, then source-local fallback. Keep ``include_dirs`` as-is.
    - ``frontend_used == "yosys"``: native ``read_verilog -sv`` searches source-local directories before
      ``-I`` dirs; prepend unique source parent directories ahead of ``include_dirs`` so Verilator
      matches native Yosys include precedence.
    - ``effective_recipe is None`` (legacy / prebuilt_json): preserve caller ``include_dirs`` unchanged.
    """
    res_incdirs = [Path(d).resolve() for d in include_dirs]
    fe: str | None = None
    if isinstance(effective_recipe, EffectiveCompileRecipe):
        fe = effective_recipe.frontend_used
    elif isinstance(effective_recipe, Mapping):
        raw_fe = effective_recipe.get("frontend_used")
        fe = str(raw_fe) if isinstance(raw_fe, str) else None
    if fe != "yosys":
        return res_incdirs

    out: list[Path] = []
    seen: set[Path] = set()
    for s in sources:
        p = Path(s).resolve().parent
        if p not in seen:
            seen.add(p)
            out.append(p)
    for d in res_incdirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def resolve_manifest_lib_args(
    manifest: Mapping[str, Any],
    *,
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
) -> tuple[list[Path], list[str]]:
    """Extract effective ``(lib_dirs, lib_exts)`` from overrides, filelists, or manifest provenance."""
    has_fl = bool(filelists or filelists_rel or ordered_filelists)
    if has_fl:
        spec = resolve_design_inputs(
            (),
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            allow_empty=True,
        )
        eff_libs = list(spec.lib_dirs)
        eff_exts = list(spec.lib_exts)
    else:
        if lib_dirs:
            eff_libs = [Path(d).resolve() for d in lib_dirs]
        else:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), Mapping) else {}
            raw_libs = prov.get("lib_dirs") if "lib_dirs" in prov else manifest.get("lib_dirs", [])
            eff_libs = [Path(d).resolve() for d in (raw_libs or ())]
        if lib_exts:
            eff_exts = [validate_libext_entry(e) for e in lib_exts]
        else:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), Mapping) else {}
            raw_exts = prov.get("lib_exts") if "lib_exts" in prov else manifest.get("lib_exts", [])
            eff_exts = [validate_libext_entry(str(e)) for e in (raw_exts or ())]
    return eff_libs, eff_exts


def resolve_repro_overrides(
    manifest: Mapping[str, Any],
    *,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    label: str = "target",
) -> tuple[list[Path], list[Path], list[str], bool]:
    """Resolve optional relocated sources/include_dirs/lib_dirs/filelists and verify source/filelist provenance BEFORE Verilator build/cache lookup.

    Returns ``(resolved_sources, resolved_include_dirs, resolved_defines, rtl_provenance_verified)``.
    """
    from rtljet.repro.tape import is_prebuilt_json_manifest, verify_manifest_source_hashes

    has_fl_override = bool(filelists or filelists_rel or ordered_filelists)
    has_src_override = bool(sources)
    has_inc_override = bool(include_dirs)
    base_defines = [str(d) for d in (manifest.get("defines") or ())]
    prebuilt_compat = is_prebuilt_json_manifest(manifest)

    if has_fl_override:
        spec = resolve_design_inputs(
            sources,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            include_dirs=include_dirs,
            defines=base_defines if prebuilt_compat else (),
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            allow_empty=False,
        )
        eff_sources = list(spec.sources)
        eff_incdirs = list(spec.include_dirs)
        eff_libdirs = list(spec.lib_dirs)
        eff_libexts = list(spec.lib_exts)
        if not has_inc_override and prebuilt_compat:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), Mapping) else {}
            raw_incs = prov.get("include_dirs") if "include_dirs" in prov else manifest.get("include_dirs", [])
            for d in (raw_incs or ()):
                dp = Path(d).resolve()
                if dp not in eff_incdirs:
                    eff_incdirs.append(dp)
        eff_defines = list(spec.defines) if prebuilt_compat else base_defines
        eff_fl_paths: Sequence[Path] | None = spec.filelist_paths
    else:
        if has_src_override:
            eff_sources = [Path(s).resolve() for s in sources]
        else:
            eff_sources = [Path(s) for s in manifest.get("sources", [])]
        if has_inc_override:
            eff_incdirs = [Path(d).resolve() for d in include_dirs]
        else:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), Mapping) else {}
            raw_incs = prov.get("include_dirs") if "include_dirs" in prov else manifest.get("include_dirs", [])
            eff_incdirs = [Path(d).resolve() for d in (raw_incs or ())]
        eff_libdirs, eff_libexts = resolve_manifest_lib_args(
            manifest, lib_dirs=lib_dirs, lib_exts=lib_exts
        )
        eff_defines = base_defines
        eff_fl_paths = None

    if not eff_sources or any(s.suffix.lower() == ".json" for s in eff_sources):
        raise ValueError(
            f"{label} Verilator reproduction requires original Verilog/SV source files "
            "(compile from .v/.sv or pass --sources / -f / -F)."
        )

    rtl_prov_ok = verify_manifest_source_hashes(
        dict(manifest),
        eff_sources,
        label=label,
        include_dirs=eff_incdirs,
        lib_dirs=eff_libdirs,
        lib_exts=eff_libexts,
        filelists=eff_fl_paths,
    )
    return [Path(s).resolve() for s in eff_sources], [Path(d).resolve() for d in eff_incdirs], eff_defines, rtl_prov_ok


def _bs_bit_expr(cursor: int, num_in_banks: int = 1) -> str:
    bank = cursor // 32
    if bank < num_in_banks:
        return f"((lfsr[{bank}] >> {cursor & 31}) & 1u)"
    i0, i1, i2 = bs_input_triple(cursor)
    return f"(((lfsr[0] >> {i0}) ^ (lfsr[0] >> {i1}) ^ (lfsr[0] >> {i2})) & 1u)"


def _verilator_port_write_bitsliced(name: str, width: int, start_cursor: int, num_in_banks: int = 1) -> str:
    if width <= 64:
        ctype = "uint64_t" if width > 32 else "uint32_t"
        lines = [f"      {ctype} v_{name} = 0;"]
        for i in range(width):
            lines.append(f"      v_{name} |= ({ctype}({_bs_bit_expr(start_cursor + i, num_in_banks)}) << {i});")
        lines.append(f"      dut->{name} = v_{name};")
        return "\n".join(lines)
    # Wide port (>64 bits): Verilator represents as VlWide<N> (uint32_t words)
    nwords = (width + 31) // 32
    lines = []
    for w in range(nwords):
        lines.append("      { uint32_t wv = 0;")
        bits_in_w = min(32, width - w * 32)
        for i in range(bits_in_w):
            lines.append(f"        wv |= ({_bs_bit_expr(start_cursor + w * 32 + i, num_in_banks)}) << {i};")
        lines.append(f"        dut->{name}[{w}] = wv; }}")
    return "\n".join(lines)


def _verilator_port_write_word(
    name: str,
    width: int,
    chunk_idx: int,
    emitted_blocks: set[int],
) -> tuple[str, int]:
    lines: list[str] = []

    def _word_expr(cidx: int) -> str:
        blk = cidx >> 2
        lane = cidx & 3
        if blk not in emitted_blocks:
            lines.append(f"      RtljetU32x4 _ph_{blk} = rtljet_philox4x32_10x4(cyc, {blk}u, base_seed, inst_id);")
            emitted_blocks.add(blk)
        return f"_ph_{blk}.w[{lane}]"

    if width <= 32:
        mask = (1 << width) - 1
        expr = _word_expr(chunk_idx)
        lines.append(f"      dut->{name} = {expr} & 0x{mask:x}u;")
        return "\n".join(lines), chunk_idx + 1

    if width <= 64:
        e0 = _word_expr(chunk_idx)
        e1 = _word_expr(chunk_idx + 1)
        hi_bits = width - 32
        hi_mask = (1 << hi_bits) - 1
        lines.append(
            f"      dut->{name} = uint64_t({e0}) | (uint64_t({e1} & 0x{hi_mask:x}u) << 32);"
        )
        return "\n".join(lines), chunk_idx + 2

    nwords = (width + 31) // 32
    cur = chunk_idx
    for w in range(nwords):
        cw = min(32, width - w * 32)
        mask = (1 << cw) - 1
        expr = _word_expr(cur)
        lines.append(f"      dut->{name}[{w}] = {expr} & 0x{mask:x}u;")
        cur += 1
    return "\n".join(lines), cur


def _verilator_port_read_bitsliced(name: str, width: int, out_cursor: int) -> str:
    if width <= 64:
        lines = []
        for i in range(width):
            j = out_cursor + i
            lane = (j + (j // 32) * 7) & 31
            lines.append(f"        fold ^= (uint32_t((dut->{name} >> {i}) & 1u) << {lane});")
        return "\n".join(lines)
    lines = []
    for i in range(width):
        w = i // 32
        bi = i % 32
        j = out_cursor + i
        lane = (j + (j // 32) * 7) & 31
        lines.append(f"        fold ^= (uint32_t((dut->{name}[{w}] >> {bi}) & 1u) << {lane});")
    return "\n".join(lines)


def _verilator_port_read_word(name: str, width: int) -> str:
    if width <= 32:
        mask = (1 << width) - 1
        return f"        sig = rtljet_sig_mix(sig, uint32_t(dut->{name}) & 0x{mask:x}u);"
    if width <= 64:
        hi_bits = width - 32
        hi_mask = (1 << hi_bits) - 1
        return (
            f"        sig = rtljet_sig_mix(sig, uint32_t(dut->{name} & 0xFFFFFFFFull));\n"
            f"        sig = rtljet_sig_mix(sig, uint32_t(dut->{name} >> 32) & 0x{hi_mask:x}u);"
        )
    lines = []
    nwords = (width + 31) // 32
    for w in range(nwords):
        cw = min(32, width - w * 32)
        mask = (1 << cw) - 1
        lines.append(f"        sig = rtljet_sig_mix(sig, uint32_t(dut->{name}[{w}]) & 0x{mask:x}u);")
    return "\n".join(lines)


def emit_verilator_obs_sig_lines(mode: str, outputs: Sequence[dict]) -> tuple[list[str], str]:
    """Return (C++ observation statements, sig_init_expr) shared by repro and dumb tape runners."""
    obs_lines: list[str] = []
    if mode == "bitsliced":
        out_cursor = 0
        obs_lines.append("        uint32_t fb = ((sig >> 31) ^ (sig >> 21) ^ (sig >> 1) ^ sig) & 1u;")
        obs_lines.append("        uint32_t fold = 0;")
        for p in outputs:
            pname, pw = p["name"], int(p["width"])
            obs_lines.append(_verilator_port_read_bitsliced(pname, pw, out_cursor))
            out_cursor += pw
        obs_lines.append("        sig = ((sig << 1) | fb) ^ fold;")
        return obs_lines, "0u"
    if mode == "warp-kway":
        obs_lines.append("        uint32_t cyc_acc = 0;")
        g_ci = 0
        for p in outputs:
            pname, pw = p["name"], int(p["width"])
            if pw <= 32:
                mask = (1 << pw) - 1
                wt = (((g_ci + 1) * 2654435761) | 1) & 0xFFFFFFFF
                obs_lines.append(
                    f"        cyc_acc += rtljet_chunk_hash(uint32_t(dut->{pname}) & 0x{mask:x}u, 0x{wt:08x}u);"
                )
                g_ci += 1
            elif pw <= 64:
                hi_mask = (1 << (pw - 32)) - 1
                wt0 = (((g_ci + 1) * 2654435761) | 1) & 0xFFFFFFFF
                wt1 = (((g_ci + 2) * 2654435761) | 1) & 0xFFFFFFFF
                obs_lines.append(
                    f"        cyc_acc += rtljet_chunk_hash(uint32_t(dut->{pname} & 0xFFFFFFFFull), 0x{wt0:08x}u);"
                )
                obs_lines.append(
                    f"        cyc_acc += rtljet_chunk_hash(uint32_t(dut->{pname} >> 32) & 0x{hi_mask:x}u, 0x{wt1:08x}u);"
                )
                g_ci += 2
            else:
                for w in range((pw + 31) // 32):
                    cw = min(32, pw - w * 32)
                    mask = (1 << cw) - 1
                    wt = (((g_ci + 1) * 2654435761) | 1) & 0xFFFFFFFF
                    obs_lines.append(
                        f"        cyc_acc += rtljet_chunk_hash(uint32_t(dut->{pname}[{w}]) & 0x{mask:x}u, 0x{wt:08x}u);"
                    )
                    g_ci += 1
        obs_lines.append("        sig = rtljet_sig_mix(sig, cyc_acc);")
        return obs_lines, f"{SIG_INIT}u"
    for p in outputs:
        pname, pw = p["name"], int(p["width"])
        obs_lines.append(_verilator_port_read_word(pname, pw))
    return obs_lines, f"{SIG_INIT}u"


def resolve_injectable_unreset_dffs(manifest: dict) -> list[dict]:
    """Return validated unreset DFFs for Verilator random-init injection; fail closed on malformed or non-public entries."""
    if not manifest.get("random_init"):
        return []
    if "unreset_dffs" not in manifest or not isinstance(manifest["unreset_dffs"], list):
        raise ValueError(
            "Manifest has random_init=True but is missing a valid 'unreset_dffs' list; "
            "cannot guarantee GPU/Verilator parity."
        )
    unreset_dffs = manifest["unreset_dffs"]
    non_public: list[str] = []
    validated: list[dict] = []
    for idx, u in enumerate(unreset_dffs):
        if not isinstance(u, dict):
            raise ValueError(f"Malformed unreset_dffs[{idx}] entry (expected dict, got {type(u).__name__})")
        name = u.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Malformed unreset_dffs[{idx}] entry: missing non-empty 'name'")
        if u.get("public") is not True:
            non_public.append(name)
            continue
        width = u.get("width")
        u_sig_idx = u.get("u_sig_idx")
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"Malformed unreset_dffs[{idx}] ('{name}'): 'width' must be a positive int")
        if isinstance(u_sig_idx, bool) or not isinstance(u_sig_idx, int) or u_sig_idx < 0:
            raise ValueError(f"Malformed unreset_dffs[{idx}] ('{name}'): 'u_sig_idx' must be a non-negative int")
        if "bit_mask" in u:
            bm = u["bit_mask"]
            if isinstance(bm, bool) or not isinstance(bm, int) or bm < 0:
                raise ValueError(f"Malformed unreset_dffs[{idx}] ('{name}'): 'bit_mask' must be a non-negative int")
        validated.append(u)
    if non_public:
        raise ValueError(
            f"Cannot guarantee GPU/Verilator parity for random_init=True: "
            f"{len(non_public)} non-public/unnamed unreset DFF(s) cannot be injected in Verilator: "
            f"{', '.join(non_public)}. Give them explicit RTL signal names, reset them, or disable random_init."
        )
    return validated


def emit_random_init_verilator_lines(
    public_unreset: Sequence[dict],
    *,
    top: str,
    seed_expr: str,
    inst_expr: str,
) -> list[str]:
    """Emit cycle-0 Philox random initial value injection statements, honoring per-signal bit_mask."""
    validate_top_identifier(top)
    lines: list[str] = []
    for u in public_unreset:
        raw_name = validate_hier_net_identifier(str(u["name"]))
        uname = raw_name.replace(".", "__DOT__")
        uw = int(u["width"])
        uidx = int(u["u_sig_idx"])
        full_mask = (1 << uw) - 1
        bit_mask = int(u.get("bit_mask", full_mask)) & full_mask
        if bit_mask == 0:
            continue
        member = f"dut->rootp->{top}__DOT__{uname}"
        if uw <= 32:
            rv = f"rtljet_philox4x32_10({RAND_INIT_C0}u, {uidx * 1009}u, {seed_expr}, {inst_expr})"
            if bit_mask == full_mask:
                lines.append(f"  {member} = {rv} & 0x{full_mask:x}u;")
            else:
                lines.append(f"  {member} = ({member} & ~0x{bit_mask:x}u) | ({rv} & 0x{bit_mask:x}u);")
        elif uw <= 64:
            lo_mask = bit_mask & 0xFFFFFFFF
            hi_mask = (bit_mask >> 32) & ((1 << (uw - 32)) - 1)
            lo_rv = f"uint64_t(rtljet_philox4x32_10({RAND_INIT_C0}u, {uidx * 1009}u, {seed_expr}, {inst_expr}) & 0x{lo_mask:x}u)"
            hi_rv = f"(uint64_t(rtljet_philox4x32_10({RAND_INIT_C0}u, {uidx * 1009 + 1}u, {seed_expr}, {inst_expr}) & 0x{hi_mask:x}u) << 32)"
            combined = f"({lo_rv} | {hi_rv})"
            if bit_mask == full_mask:
                lines.append(f"  {member} = {combined};")
            else:
                lines.append(
                    f"  {member} = ({member} & ~UINT64_C(0x{bit_mask:x})) | {combined};"
                )
        else:
            for li in range((uw + 31) // 32):
                cw = min(32, uw - li * 32)
                full_cm = (1 << cw) - 1
                lm = (bit_mask >> (li * 32)) & full_cm
                if lm == 0:
                    continue
                rv = f"rtljet_philox4x32_10({RAND_INIT_C0}u, {uidx * 1009 + li}u, {seed_expr}, {inst_expr})"
                if lm == full_cm:
                    lines.append(f"  {member}[{li}] = {rv} & 0x{full_cm:x}u;")
                else:
                    lines.append(
                        f"  {member}[{li}] = ({member}[{li}] & ~0x{lm:x}u) | ({rv} & 0x{lm:x}u);"
                    )
    return lines


def _normalize_port_aliases(raw: Any, kind: str) -> dict[str, str]:
    """Normalize manifest/header port aliases (mapping, pair sequence, or None) into a sorted dict."""
    if not raw:
        return {}
    if isinstance(raw, Mapping):
        items = raw.items()
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        raise ValueError(f"Malformed {kind}: expected mapping, got {type(raw).__name__}")
    out: dict[str, str] = {}
    for entry in items:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Malformed {kind} entry: {entry!r}")
        k, v = entry
        if not isinstance(k, str) or not isinstance(v, str) or not k or not v:
            raise ValueError(f"Malformed {kind} entry: ({k!r}, {v!r})")
        if k == v:
            raise ValueError(f"Self-aliasing port '{k}' is not allowed in {kind}")
        out[k] = v
    return dict(sorted(out.items()))


def normalize_clock_aliases(raw: Any) -> dict[str, str]:
    """Normalize manifest/header clock_aliases (mapping, pair sequence, or None) into a sorted dict."""
    return _normalize_port_aliases(raw, "clock_aliases")


def normalize_reset_aliases(raw: Any) -> dict[str, str]:
    """Normalize manifest/header reset_aliases (mapping, pair sequence, or None) into a sorted dict."""
    return _normalize_port_aliases(raw, "reset_aliases")


def all_clock_ports_from_manifest(
    clock_port: str | None,
    clock_aliases: Mapping[str, str] | None,
    clocks: Mapping[str, Any] | Sequence[tuple[str, int, int]] | None = None,
) -> list[str]:
    """Return ordered clock port names: declared multi-clocks, primary clock_port, and sorted aliases."""
    clks: list[str] = []
    norm_clocks = normalize_clocks(clocks)
    for cname in norm_clocks:
        if cname not in clks:
            clks.append(cname)
    if clock_port and clock_port not in clks:
        clks.append(clock_port)
    if clock_aliases:
        for alias in sorted(clock_aliases.keys()):
            if alias not in clks:
                clks.append(alias)
    return clks


def emit_verilator_clock_lines(
    all_clks: Sequence[str],
    *,
    clocks: Mapping[str, tuple[int, int]] | None = None,
    clock_aliases: Mapping[str, str] | None = None,
    indent: str = "      ",
    eval_indent: str = "    ",
) -> tuple[str, str, str]:
    """Return ``(clk_lo, clk_hi, clk_post_lo)`` C++ statements for single- or multi-clock toggling."""
    clk_lo = "\n".join(f"{indent}dut->{c} = 0;" for c in all_clks)
    norm_clocks = normalize_clocks(clocks)
    if not norm_clocks:
        clk_hi = "\n".join(f"{indent}dut->{c} = 1;" for c in all_clks)
        return clk_lo, clk_hi, ""
    aliases = clock_aliases or {}
    hi_lines: list[str] = []
    for c in all_clks:
        spec = norm_clocks.get(c)
        if spec is None and c in aliases:
            spec = norm_clocks.get(aliases[c])
        if spec is None or spec[0] == 1:
            hi_lines.append(f"{indent}dut->{c} = 1;")
        else:
            div, phase = spec
            hi_lines.append(f"{indent}dut->{c} = ((cyc % {div}u) == {phase}u) ? 1u : 0u;")
    clk_hi = "\n".join(hi_lines)
    clk_post_lo = f"\n{clk_lo}\n{eval_indent}dut->eval();" if all_clks else ""
    return clk_lo, clk_hi, clk_post_lo


def all_reset_ports_from_manifest(
    reset_port: str | None,
    reset_aliases: Mapping[str, str] | None,
) -> list[str]:
    """Return ordered reset port names to drive together: primary reset_port followed by sorted aliases."""
    rsts: list[str] = []
    if reset_port:
        rsts.append(reset_port)
    if reset_aliases:
        for alias in sorted(reset_aliases.keys()):
            if alias not in rsts:
                rsts.append(alias)
    return rsts


def emit_verilator_reset_prime_lines(
    all_clks: Sequence[str],
    all_rsts: Sequence[str],
    rst_low: bool,
    *,
    indent: str = "  ",
) -> str:
    """Prime active-low reset ports high before cycle 0 so cyc=0 driving 0 creates a real negedge."""
    if not (rst_low and all_rsts):
        return ""
    stmts = [
        *(f"{indent}dut->{c} = 0;" for c in all_clks),
        *(f"{indent}dut->{r} = 1;" for r in all_rsts),
        f"{indent}dut->eval();",
    ]
    return "\n".join(stmts) + "\n"


def _generate_verilator_cpp(manifest: dict, *, trace_fmt: str | None) -> str:
    top = validate_top_identifier(str(manifest["module"]))
    mode = manifest["mode"]
    clk = manifest.get("clock_port")
    clocks = normalize_clocks(manifest.get("clocks"))
    clock_aliases = normalize_clock_aliases(manifest.get("clock_aliases"))
    all_clks = [
        validate_cpp_identifier(c, kind="clock port")
        for c in all_clock_ports_from_manifest(clk, clock_aliases, clocks)
    ]
    clk_set = set(all_clks)
    rst = manifest.get("reset_port")
    reset_aliases = normalize_reset_aliases(manifest.get("reset_aliases"))
    all_rsts = [validate_cpp_identifier(r, kind="reset port") for r in all_reset_ports_from_manifest(rst, reset_aliases)]
    rst_set = set(all_rsts)
    rst_low = bool(manifest.get("reset_active_low", False))
    reset_cycles = int(manifest.get("reset_cycles", 2))
    inputs = manifest.get("inputs", [])
    outputs = manifest.get("outputs", [])
    for p in inputs:
        validate_cpp_identifier(str(p["name"]), kind="input port")
    for p in outputs:
        validate_cpp_identifier(str(p["name"]), kind="output port")

    drive_lines: list[str] = []
    obs_lines: list[str] = []

    num_bs_banks = 1
    if mode == "bitsliced":
        total_bs_in = sum(int(p["width"]) for p in inputs if p["name"] not in clk_set and p["name"] not in rst_set)
        num_bs_banks = min(MAX_BS_IN_BANKS, max(1, (total_bs_in + 31) // 32))
        in_cursor = 0
        for p in inputs:
            pname, pw = p["name"], int(p["width"])
            if pname in clk_set:
                continue
            if pname in rst_set:
                if pname == rst:
                    val_expr = "(is_active ? 1u : 0u)" if rst_low else "(is_active ? 0u : 1u)"
                    for rp in all_rsts:
                        drive_lines.append(f"      dut->{rp} = {val_expr};")
                continue
            drive_lines.append(_verilator_port_write_bitsliced(pname, pw, in_cursor, num_bs_banks))
            in_cursor += pw
    else:
        stimulus_consts = manifest.get("stimulus_consts", {})
        raw_constraints = manifest.get("input_constraints", {})
        constraints_map = {k: InputConstraint.from_dict(v) for k, v in raw_constraints.items()}
        mid_reset_prob = float(manifest.get("mid_reset_prob", 0.0))
        chunk_idx = 0
        emitted_blocks: set[int] = set()
        for p_idx, p in enumerate(inputs):
            pname, pw = p["name"], int(p["width"])
            if pname in clk_set:
                continue
            if pname in rst_set:
                if pname == rst:
                    if mid_reset_prob > 0.0:
                        mr_thresh = min(0xFFFFFFFF, max(1, int(round(mid_reset_prob * 4294967296.0))))
                        drive_lines.append(
                            f"      bool _mr_hit = rtljet_philox4x32_10(cyc, {MID_RESET_STREAM_KEY}u, base_seed, inst_id) < {mr_thresh}u;"
                        )
                        drive_lines.append("      bool _rst_assert = (!is_active) || _mr_hit;")
                        val_expr = "(_rst_assert ? 0u : 1u)" if rst_low else "(_rst_assert ? 1u : 0u)"
                    else:
                        val_expr = "(is_active ? 1u : 0u)" if rst_low else "(is_active ? 0u : 1u)"
                    for rp in all_rsts:
                        drive_lines.append(f"      dut->{rp} = {val_expr};")
                continue
            if pname in constraints_map:
                skey = (0xC0570000 + p_idx * 31337) & 0xFFFFFFFF
                drive_lines.append(emit_constrained_word_cpp(pname, pw, constraints_map[pname], skey))
                continue
            if pname in stimulus_consts:
                cval = int(stimulus_consts[pname]) & ((1 << pw) - 1)
                if pw <= 64:
                    drive_lines.append(f"      dut->{pname} = UINT64_C({cval});")
                else:
                    for w in range((pw + 31) // 32):
                        word_v = (cval >> (w * 32)) & 0xFFFFFFFF
                        drive_lines.append(f"      dut->{pname}[{w}] = 0x{word_v:08x}u;")
                continue
            code, chunk_idx = _verilator_port_write_word(pname, pw, chunk_idx, emitted_blocks)
            drive_lines.append(code)

    obs_lines, _ = emit_verilator_obs_sig_lines(mode, outputs)

    if trace_fmt == "fst":
        trace_inc = '#include "verilated_fst_c.h"'
        trace_decl = "  VerilatedFstC* tfp = nullptr;"
        trace_cls = "VerilatedFstC"
    elif trace_fmt == "vcd":
        trace_inc = '#include "verilated_vcd_c.h"'
        trace_decl = "  VerilatedVcdC* tfp = nullptr;"
        trace_cls = "VerilatedVcdC"
    else:
        trace_inc = ""
        trace_decl = ""
        trace_cls = ""

    trace_ctx_init = (
        '  if (wave_path && wave_path[0] != \'\\0\') {\n'
        "    trace_ctx_guard = std::make_unique<VerilatedContext>();\n"
        "    trace_ctx_guard->threads(1);\n"
        "    trace_ctx_guard->quiet(true);\n"
        "    trace_ctx_guard->traceEverOn(true);\n"
        "    inst_ctxp = trace_ctx_guard.get();\n"
        "    Verilated::threadContextp(inst_ctxp);\n"
        "  }"
        if trace_fmt
        else ""
    )
    trace_open = (
        f"""  if (wave_path && wave_path[0] != '\\0') {{
    tfp = new {trace_cls};
    dut->trace(tfp, 99);
    tfp->open(wave_path);
  }}"""
        if trace_fmt
        else ""
    )
    trace_dump0 = "      if (tfp) tfp->dump(static_cast<uint64_t>(cyc) * UINT64_C(10));" if trace_fmt else ""
    trace_dump1 = "      if (tfp) tfp->dump(static_cast<uint64_t>(cyc) * UINT64_C(10) + UINT64_C(5));" if trace_fmt else ""
    trace_close = "  if (tfp) { tfp->close(); delete tfp; }" if trace_fmt else ""

    clk_lo, clk_hi, clk_post_lo = emit_verilator_clock_lines(
        all_clks, clocks=clocks, clock_aliases=clock_aliases, indent="      ", eval_indent="    "
    )

    if mode == "bitsliced":
        init_rng = f"""  uint32_t lfsr[{num_bs_banks}];
  for (uint32_t b = 0; b < {num_bs_banks}u; ++b) {{
    uint32_t s0 = rtljet_philox4x32_10(0u, b, base_seed, inst_id);
    lfsr[b] = (s0 == 0u) ? 2463534242u : s0;
  }}
  uint32_t sig = 0u;"""
        step_rng_pre = ""
        step_rng_post = f"""      for (uint32_t b = 0; b < {num_bs_banks}u; ++b) {{
        lfsr[b] ^= lfsr[b] << 13;
        lfsr[b] ^= lfsr[b] >> 17;
        lfsr[b] ^= lfsr[b] << 5;
      }}"""
    else:
        init_rng = f"""  uint32_t sig = {SIG_INIT}u;"""
        step_rng_pre = ""
        step_rng_post = ""

    # Cycle-0 Philox random initial value injection for unreset DFFs (bit-exact with GPU!)
    public_unreset = resolve_injectable_unreset_dffs(manifest)
    root_inc = f'#include "V{top}___024root.h"' if public_unreset else ""
    rinit_inject_lines = emit_random_init_verilator_lines(
        public_unreset, top=top, seed_expr="base_seed", inst_expr="inst_id"
    )

    rst_prime_lines = emit_verilator_reset_prime_lines(all_clks, all_rsts, rst_low, indent="  ")

    return f"""#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>
#include "V{top}.h"
{root_inc}
#include "verilated.h"
{trace_inc}

{PHILOX_CPP_HELPER}

{SIG_MIX_CPP_HELPER}

static uint32_t run_one(
    uint32_t inst_id,
    uint32_t num_cycles,
    uint32_t base_seed,
    const char* wave_path,
    VerilatedContext* shared_ctxp) {{
  std::unique_ptr<VerilatedContext> trace_ctx_guard;
  VerilatedContext* inst_ctxp = shared_ctxp;
{trace_ctx_init}
  if (!inst_ctxp) {{
    trace_ctx_guard = std::make_unique<VerilatedContext>();
    trace_ctx_guard->threads(1);
    trace_ctx_guard->quiet(true);
    inst_ctxp = trace_ctx_guard.get();
    Verilated::threadContextp(inst_ctxp);
  }}
  inst_ctxp->gotFinish(false);
  inst_ctxp->time(0);
  V{top}* dut = new V{top}(inst_ctxp);
{chr(10).join(rinit_inject_lines)}
{rst_prime_lines}{trace_decl}
{trace_open}
{init_rng}
  uint32_t total_cyc = num_cycles + {reset_cycles}u;
  for (uint32_t cyc = 0; cyc < total_cyc; ++cyc) {{
    bool is_active = (cyc >= {reset_cycles}u);
{step_rng_pre}
{clk_lo}
{chr(10).join(drive_lines)}
    dut->eval();
    if (is_active) {{
{chr(10).join(obs_lines)}
    }}
{trace_dump0}
{clk_hi}
    dut->eval();
{trace_dump1}{clk_post_lo}
{step_rng_post}
  }}
{trace_close}
  delete dut;
  if (trace_ctx_guard && shared_ctxp) {{
    Verilated::threadContextp(shared_ctxp);
  }}
  return sig;
}}

static inline bool is_empty_arg(const char* s) {{
  return (!s) || (s[0] == '\\0') || (s[0] == '-' && s[1] == '\\0');
}}

int main(int argc, char** argv) {{
  Verilated::commandArgs(argc, argv);
  if (argc < 6) {{
    std::fprintf(stderr, "Usage: %s <start_inst> <count> <cycles> <seed> <result_path> [wave_path|-] [num_threads]\\n", argv[0]);
    return 1;
  }}
  uint32_t start_inst = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
  uint32_t count = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
  uint32_t cycles = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
  uint32_t seed = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
  const char* result_path = argv[5];
  const char* wave_path = (argc >= 7 && !is_empty_arg(argv[6])) ? argv[6] : "";
  uint32_t req_threads = (argc >= 8) ? static_cast<uint32_t>(std::strtoul(argv[7], nullptr, 10)) : 1u;

  uint32_t eff_threads = (req_threads > 1u && wave_path[0] == '\\0' && count > 1u)
                             ? ((req_threads < count) ? req_threads : count)
                             : 1u;

  std::vector<std::unique_ptr<VerilatedContext>> ctxs;
  ctxs.reserve(eff_threads);
  for (uint32_t w = 0; w < eff_threads; ++w) {{
    auto cp = std::make_unique<VerilatedContext>();
    cp->threads(1);
    cp->quiet(true);
    ctxs.push_back(std::move(cp));
  }}

  std::vector<uint32_t> sigs(count, 0u);
  std::atomic<uint32_t> next_i{{0u}};
  auto run_worker = [&](uint32_t wid) {{
    VerilatedContext* vl_ctxp = ctxs[wid].get();
    Verilated::threadContextp(vl_ctxp);
    while (true) {{
      uint32_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
      if (i >= count) break;
      uint32_t id = start_inst + i;
      sigs[i] = run_one(id, cycles, seed, (i == 0u) ? wave_path : "", vl_ctxp);
    }}
  }};

  const auto sim_t0 = std::chrono::steady_clock::now();
  if (eff_threads == 1u) {{
    run_worker(0u);
  }} else {{
    std::vector<std::thread> threads;
    threads.reserve(eff_threads - 1u);
    for (uint32_t w = 1u; w < eff_threads; ++w) {{
      threads.emplace_back(run_worker, w);
    }}
    run_worker(0u);
    for (auto& t : threads) t.join();
  }}
  const auto sim_t1 = std::chrono::steady_clock::now();
  const double sim_elapsed_ms =
      std::chrono::duration<double, std::milli>(sim_t1 - sim_t0).count();

  FILE* res_fp = std::fopen(result_path, "w");
  if (!res_fp) {{
    std::fprintf(stderr, "Failed to open result channel: %s\\n", result_path);
    return 2;
  }}
  if (std::fprintf(res_fp, "# sim_elapsed_ms %.6f\\n", sim_elapsed_ms) < 0) {{
    std::fclose(res_fp);
    return 3;
  }}
  for (uint32_t i = 0; i < count; ++i) {{
    if (std::fprintf(res_fp, "%u %08x\\n", start_inst + i, sigs[i]) < 0) {{
      std::fclose(res_fp);
      return 3;
    }}
  }}
  if (std::fclose(res_fp) != 0) {{
    return 4;
  }}
  return 0;
}}
"""


_VERILATOR_VERSION_CACHE: dict[str, str] = {}
_CXX_VERSION_CACHE: dict[str, str] = {}
_VERILATOR_WARN_FLAG_CACHE: dict[tuple[str, str], bool] = {}
_INCLUDE_EXTS = {".v", ".sv", ".vh", ".svh", ".h", ".hpp", ".inc"}
_BUILD_ENV_KEYS = ("CXX", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "VERILATOR_ROOT", "MAKEFLAGS")


def _verilator_version(verilator_exe: str, *, deadline: float | None = None) -> str:
    resolved = str(Path(verilator_exe).resolve())
    try:
        st = Path(resolved).stat()
        fp = f"{resolved}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        fp = resolved
    cached = _VERILATOR_VERSION_CACHE.get(fp)
    if cached is not None:
        return cached
    from rtljet.compiler.subprocess_util import run_with_deadline

    proc = run_with_deadline([verilator_exe, "--version"], deadline=deadline, label="verilator --version")
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to query verilator --version:\n{proc.stderr or proc.stdout}")
    ver = f"{resolved}|{(proc.stdout or proc.stderr).strip()}"
    _VERILATOR_VERSION_CACHE[fp] = ver
    return ver


def _verilator_supports_warn_flag(
    verilator_exe: str, flag: str, *, deadline: float | None = None
) -> bool:
    """Probe whether `verilator_exe` recognizes a `-Wno-*` warning flag (cached per binary)."""
    resolved = str(Path(verilator_exe).resolve())
    try:
        st = Path(resolved).stat()
        fp = f"{resolved}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        fp = resolved
    key = (fp, flag)
    cached = _VERILATOR_WARN_FLAG_CACHE.get(key)
    if cached is not None:
        return cached
    from rtljet.compiler.subprocess_util import run_with_deadline

    proc = run_with_deadline(
        [verilator_exe, flag, "--version"],
        deadline=deadline,
        label=f"verilator {flag} --version",
    )
    ok = proc.returncode == 0
    _VERILATOR_WARN_FLAG_CACHE[key] = ok
    return ok


def _cxx_version(*, deadline: float | None = None) -> str:
    cxx_env = os.environ.get("CXX", "").strip()
    if cxx_env:
        resolved = find_tool(cxx_env) or shutil.which(cxx_env) or cxx_env
    else:
        resolved = find_tool("g++") or find_tool("c++") or "g++"
    try:
        st = Path(resolved).stat()
        fp = f"{resolved}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        fp = resolved
    cached = _CXX_VERSION_CACHE.get(fp)
    if cached is not None:
        return cached
    from rtljet.compiler.subprocess_util import run_with_deadline

    try:
        proc = run_with_deadline([resolved, "--version"], deadline=deadline, label="cxx --version")
        first_line = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr).strip() else ""
        ver = f"{resolved}|{first_line}"
    except TimeoutError:
        raise
    except OSError:
        ver = resolved
    _CXX_VERSION_CACHE[fp] = ver
    return ver


def _hash_bytes(h: hashlib._Hash, tag: str, data: bytes) -> None:
    h.update(f"{tag}:{len(data)}:".encode("utf-8"))
    h.update(data)


def _hash_text(h: hashlib._Hash, tag: str, text: str) -> None:
    _hash_bytes(h, tag, text.encode("utf-8"))


def compute_verilator_cache_key(
    *,
    verilator_version: str,
    top: str,
    flags: Sequence[str],
    cpp_src: str,
    sources: Sequence[Path],
    include_dirs: Sequence[str | Path] = (),
    cxx_version: str | None = None,
    extra_artifact_digests: Sequence[tuple[str, str]] = (),
    clock_aliases: Mapping[str, str] | None = None,
    reset_aliases: Mapping[str, str] | None = None,
    cwd: str | None = None,
    prebuild_deps: Sequence[tuple[Path, str]] | None = None,
) -> str:
    """Compute a content-addressed single immutable SHA-256 cache key for a Verilator binary."""
    h = hashlib.sha256()
    _hash_text(h, "verilator_version", verilator_version)
    _hash_text(h, "cxx_version", cxx_version if cxx_version is not None else _cxx_version())
    _hash_text(h, "platform", f"{sys.platform}:{platform.machine()}")
    _hash_text(h, "cwd", cwd if cwd is not None else os.getcwd())
    for k in _BUILD_ENV_KEYS:
        v = os.environ.get(k)
        if v is not None:
            _hash_text(h, f"env:{k}", v)
    _hash_text(h, "top", top)
    for flag in flags:
        _hash_text(h, "flag", flag)
    _hash_text(h, "cpp", cpp_src)
    seen_parent_dirs: set[Path] = set()
    for src in sources:
        p = Path(src).resolve()
        _hash_text(h, "src_path", str(p))
        if p.is_file():
            _hash_bytes(h, "src_bytes", p.read_bytes())
            seen_parent_dirs.add(p.parent)
        else:
            _hash_text(h, "src_missing", str(p))
    for inc in include_dirs:
        inc_p = Path(inc).resolve()
        _hash_text(h, "inc_dir", str(inc_p))
        if prebuild_deps is None:
            if inc_p.is_dir():
                hdr_files = sorted(
                    (f for f in inc_p.rglob("*") if f.is_file() and f.suffix.lower() in _INCLUDE_EXTS),
                    key=lambda f: f.relative_to(inc_p).as_posix(),
                )
                for hf in hdr_files:
                    _hash_text(h, "inc_rel", hf.relative_to(inc_p).as_posix())
                    _hash_bytes(h, "inc_bytes", hf.read_bytes())
            else:
                _hash_text(h, "inc_missing", str(inc_p))
    if prebuild_deps is not None:
        for dep_p, dep_sha in sorted(((str(Path(p).resolve()), sha) for p, sha in prebuild_deps)):
            _hash_text(h, "prebuild_dep_path", dep_p)
            _hash_text(h, "prebuild_dep_sha256", dep_sha)
    else:
        # Legacy fallback when called directly without prebuild_deps
        for pdir in sorted(seen_parent_dirs, key=str):
            if pdir.is_dir():
                for hf in sorted(
                    (f for f in pdir.iterdir() if f.is_file() and f.suffix.lower() in {".vh", ".svh", ".h", ".hpp", ".inc"}),
                    key=lambda f: f.name,
                ):
                    _hash_text(h, "sib_hdr", str(hf))
                    _hash_bytes(h, "sib_bytes", hf.read_bytes())
    for label, digest in extra_artifact_digests:
        _hash_text(h, f"art:{label}", digest)
    if clock_aliases:
        for alias, primary in sorted(clock_aliases.items()):
            _hash_text(h, "clock_alias", f"{alias}={primary}")
    if reset_aliases:
        for alias, primary in sorted(reset_aliases.items()):
            _hash_text(h, "reset_alias", f"{alias}={primary}")
    return h.hexdigest()[:32]


def _atomic_publish_executable(src: Path, dst: Path) -> None:
    """Atomically copy an executable into the cache directory (thread- & process-safe)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copy2(src, tmp)
        os.chmod(tmp, tmp.stat().st_mode | 0o111)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _merge_flag_list(primary: Sequence[str], derived: Sequence[str]) -> list[str]:
    """Append derived Verilator flags without duplicating single flags or --default-language pairs."""
    out = list(primary)
    i = 0
    d_list = list(derived)
    while i < len(d_list):
        tok = d_list[i]
        if tok == "--default-language" and i + 1 < len(d_list):
            if "--default-language" not in out:
                out.extend([tok, d_list[i + 1]])
            i += 2
            continue
        if tok not in out:
            out.append(tok)
        i += 1
    return out


def _has_make_unsafe_chars(path_str: str) -> bool:
    # Exempt leading Windows drive-letter prefix (e.g. `C:\...` or `D:/...`) before checking ':'
    s = path_str[2:] if len(path_str) >= 2 and path_str[0].isalpha() and path_str[1] == ":" else path_str
    return any(ch in s for ch in (" ", "\t", "$", "#", ":", ";", "'", '"'))


def _verilator_path_arg(path: Path) -> str:
    """Format paths passed into `verilator --build` (POSIX slashes on Windows for GNU Make compatibility)."""
    return path.as_posix() if os.name == "nt" else str(path)


def _exe_suffix() -> str:
    return ".exe" if os.name == "nt" else ""


def _windows_short_path(path_str: str) -> str:
    """Best-effort Windows 8.3 short path conversion so Make/sh never split on spaces."""
    if sys.platform != "win32":
        return path_str
    try:
        import ctypes

        get_short = ctypes.windll.kernel32.GetShortPathNameW  # type: ignore[attr-defined]
        buf = ctypes.create_unicode_buffer(4096)
        n = get_short(path_str, buf, len(buf))
        if 0 < n < len(buf):
            return buf.value
    except Exception:
        pass
    return path_str


def _verilator_build_env_and_makeflags() -> tuple[dict[str, str] | None, list[str]]:
    """Build subprocess env & optional `-MAKEFLAGS` for `verilator --build`.

    On Windows, explicitly pin `PYTHON3` to the active `sys.executable` so GNU Make
    inside MSYS2 `sh.exe` never hits the broken Microsoft Store `WindowsApps\\python*.exe`
    App Execution Alias (which fails `verilator_includer` with exit code 49).
    """
    if sys.platform != "win32":
        return None, []
    env = os.environ.copy()
    if env.get("PYTHON3", "").strip():
        return env, []
    raw_py = sys.executable
    if not raw_py:
        return env, []
    py_path = Path(raw_py).resolve()
    py_str = str(py_path)
    if _has_make_unsafe_chars(py_str):
        py_str = _windows_short_path(py_str)
    py_posix = Path(py_str).as_posix()
    if _has_make_unsafe_chars(py_posix):
        env["PYTHON3"] = f'"{py_posix}"'
        return env, []
    env["PYTHON3"] = py_posix
    return env, ["-MAKEFLAGS", f"PYTHON3={py_posix}"]


def _make_safe_tempdir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create a TemporaryDirectory whose resolved path is free of GNU Make-unsafe characters (e.g. spaces)."""
    candidates: list[Path] = []
    if os.name == "nt":
        raw_cands: tuple[str | Path, ...] = (
            tempfile.gettempdir(),
            Path(os.environ.get("SystemDrive", "C:") + "\\Temp"),
            Path.home() / ".cache" / "rtljet" / "tmp",
        )
    else:
        raw_cands = (tempfile.gettempdir(), "/tmp", "/var/tmp", "/dev/shm")
    for raw in raw_cands:
        try:
            p = Path(raw).resolve()
        except OSError:
            continue
        if p not in candidates:
            candidates.append(p)
    for cand in candidates:
        if _has_make_unsafe_chars(str(cand)):
            continue
        if not cand.is_dir():
            if os.name == "nt":
                try:
                    cand.mkdir(parents=True, exist_ok=True)
                except OSError:
                    continue
            else:
                continue
        try:
            td = tempfile.TemporaryDirectory(prefix=prefix, dir=str(cand))
            if not _has_make_unsafe_chars(str(Path(td.name).resolve())):
                return td
            td.cleanup()
        except OSError:
            continue
    raise RuntimeError(
        "Verilator GNU Make build requires a temporary directory without spaces or Make metacharacters, "
        f"but TMPDIR ({tempfile.gettempdir()!r}) and standard fallbacks are unavailable or unsafe."
    )


def _build_cached_verilator_binary(
    *,
    verilator_exe: str,
    top: str,
    cpp_src: str,
    cpp_filename: str,
    sources: Sequence[Path],
    build_dir: Path,
    extra_flags: Sequence[str] = (),
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    trace_fmt: str | None = None,
    public_flat_rw: bool = False,
    extra_link_objects: Sequence[Path] = (),
    extra_artifact_digests: Sequence[tuple[str, str]] = (),
    clock_aliases: Mapping[str, str] | None = None,
    reset_aliases: Mapping[str, str] | None = None,
    effective_recipe: EffectiveCompileRecipe | Mapping[str, Any] | None = None,
    recipe_mode: str = "raw",
    local_cache: dict[str, Path] | None = None,
    deadline: float | None = None,
) -> tuple[Path, bool]:
    """Build or fetch a content-addressed Verilator executable via a single immutable cache key.

    Returns ``(exe_path, cache_hit)``. Respects ``RTLJET_NO_CACHE=1`` and ``RTLJET_CACHE_DIR``.
    """
    validate_top_identifier(top)
    res_sources = [Path(s).resolve() for s in sources]
    res_incdirs = effective_verilator_include_dirs(effective_recipe, res_sources, include_dirs)
    res_libdirs = [Path(d).resolve() for d in lib_dirs]
    norm_libexts = [validate_libext_entry(e) for e in lib_exts]
    res_link_objs = [Path(o).resolve() for o in extra_link_objects]

    recipe_flags, recipe_defines = derive_verilator_flags(
        effective_recipe, mode=recipe_mode, user_defines=defines
    )
    merged_extra_flags = _merge_flag_list(extra_flags, recipe_flags)
    # Apply implicit recipe defines BEFORE user defines so explicit user defines always win if duplicated
    user_keys = {d.split("=", 1)[0].strip() for d in defines}
    eff_defines = [*(d for d in recipe_defines if d.split("=", 1)[0].strip() not in user_keys), *defines]

    verilator_ver_str = _verilator_version(verilator_exe, deadline=deadline)
    supports_usebeforedecl = _verilator_supports_warn_flag(
        verilator_exe, "-Wno-USEBEFOREDECL", deadline=deadline
    )

    base_flags: list[str] = [
        "--cc",
        "--exe",
        "--build",
        "-j",
        "0",
        "--x-initial",
        "0",
        "--x-assign",
        "0",
        *merged_extra_flags,
        *(("-Wno-USEBEFOREDECL",) if supports_usebeforedecl else ()),
        "-Wno-fatal",
        "--top-module",
        top,
    ]
    if trace_fmt == "fst":
        base_flags.append("--trace-fst")
    elif trace_fmt == "vcd":
        base_flags.append("--trace")
    if public_flat_rw:
        base_flags.append("--public-flat-rw")
    for inc in res_incdirs:
        base_flags.append(f"-I{_verilator_path_arg(inc)}")
    if res_libdirs:
        for ld in res_libdirs:
            base_flags.extend(["-y", _verilator_path_arg(ld)])
        eff_exts = list(dict.fromkeys([".v", ".sv", *norm_libexts]))
        base_flags.append("+libext+" + "+".join(eff_exts))
    for d in eff_defines:
        base_flags.append(f"-D{d}")

    # Pre-build lightweight `verilator -E` (or `--lint-only --MMD` with `-y`) dependency discovery
    prebuild_deps: list[tuple[Path, str]] | None = None
    prebuild_ok = False
    try:
        prebuild_deps = extract_verilator_prebuild_deps(
            res_sources,
            include_dirs=res_incdirs,
            defines=eff_defines,
            lib_dirs=res_libdirs,
            lib_exts=norm_libexts,
            top=top,
            extra_flags=merged_extra_flags,
            verilator_exe=verilator_exe,
            deadline=deadline,
        )
        prebuild_ok = True
    except TimeoutError:
        raise
    except Exception:
        # Decoupled fallback: if pre-build -E cannot extract deps, disable cache lookup
        # for this invocation and compile directly (full Verilator compile will report any real error).
        prebuild_deps = None
        prebuild_ok = False

    link_digests: list[tuple[str, str]] = [
        (f"link_obj_{idx}_sha256", hashlib.sha256(op.read_bytes()).hexdigest())
        for idx, op in enumerate(res_link_objs)
    ]
    all_digests = (*link_digests, *extra_artifact_digests)
    key = compute_verilator_cache_key(
        verilator_version=verilator_ver_str,
        top=top,
        flags=base_flags,
        cpp_src=cpp_src,
        sources=res_sources,
        include_dirs=res_incdirs,
        cxx_version=_cxx_version(deadline=deadline),
        extra_artifact_digests=all_digests,
        clock_aliases=clock_aliases,
        reset_aliases=reset_aliases,
        prebuild_deps=prebuild_deps,
    )

    if local_cache is not None and prebuild_ok:
        local_exe = local_cache.get(key)
        if local_exe is not None and not local_exe.is_symlink() and local_exe.is_file() and os.access(local_exe, os.X_OK):
            return local_exe, True

    exe_suf = _exe_suffix()
    cache_root = _get_cache_dir() if prebuild_ok else None
    cache_exe: Path | None = None
    if cache_root is not None:
        cache_exe = cache_root / "verilator" / f"{key}_V{top}{exe_suf}"
        if not cache_exe.is_symlink() and cache_exe.is_file() and os.access(cache_exe, os.X_OK):
            if local_cache is not None:
                local_cache[key] = cache_exe
            return cache_exe, True

    build_dir.mkdir(parents=True, exist_ok=True)
    # GNU Make inside `verilator --build` splits `--Mdir` and `.o` prerequisites on spaces.
    # If `build_dir` itself contains Make-unsafe chars (like spaces), run the transient build in a
    # guaranteed Make-safe staging dir (even if TMPDIR contains spaces) and copy the executable back.
    need_clean_work = _has_make_unsafe_chars(str(build_dir.resolve()))
    temp_work_ctx = _make_safe_tempdir("rtljet_vbuild_") if need_clean_work else None
    try:
        work_dir = Path(temp_work_ctx.name) if temp_work_ctx is not None else build_dir.resolve()
        cpp_path = work_dir / cpp_filename
        cpp_path.write_text(cpp_src, encoding="utf-8")

        # Pass .o link objects directly as independent argv elements (NEVER `-LDFLAGS " "` shell splitting!).
        # If an .o path contains Make-unsafe spaces/metacharacters, symlink (or copy on Windows) into `work_dir`.
        argv_link_objs: list[str] = []
        for idx, obj_p in enumerate(res_link_objs):
            if _has_make_unsafe_chars(str(obj_p)):
                link_alias = work_dir / f"rtljet_link_{idx}.o"
                if link_alias.exists() or link_alias.is_symlink():
                    link_alias.unlink()
                try:
                    link_alias.symlink_to(obj_p)
                except OSError:
                    shutil.copy2(obj_p, link_alias)
                argv_link_objs.append(_verilator_path_arg(link_alias))
            else:
                argv_link_objs.append(_verilator_path_arg(obj_p))

        build_env, extra_makeflags = _verilator_build_env_and_makeflags()
        cmd = [
            verilator_exe,
            *base_flags,
            *extra_makeflags,
            "--Mdir",
            _verilator_path_arg(work_dir / "obj_dir"),
            *(_verilator_path_arg(s) for s in res_sources),
            _verilator_path_arg(cpp_path),
            *argv_link_objs,
        ]
        from rtljet.compiler.subprocess_util import run_with_deadline

        proc = run_with_deadline(cmd, env=build_env, deadline=deadline, label="verilator --build")
        if proc.returncode != 0:
            raise RuntimeError(
                f"Verilator build failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
            )
        built_exe = work_dir / "obj_dir" / f"V{top}{exe_suf}"
        if not built_exe.is_file() and exe_suf:
            alt_exe = work_dir / "obj_dir" / f"V{top}"
            if alt_exe.is_file():
                built_exe = alt_exe
        if not built_exe.is_file():
            raise RuntimeError(f"Expected Verilator executable not found: {built_exe}")

        if cache_exe is not None:
            try:
                _atomic_publish_executable(built_exe, cache_exe)
                if local_cache is not None and prebuild_ok:
                    local_cache[key] = cache_exe
                return cache_exe, False
            except OSError as exc:
                warnings.warn(
                    f"Failed to publish Verilator cache entry '{cache_exe}': {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if temp_work_ctx is not None:
            final_exe = build_dir / f"V{top}{exe_suf}"
            _atomic_publish_executable(built_exe, final_exe)
            if local_cache is not None and prebuild_ok:
                local_cache[key] = final_exe
            return final_exe, False
        if local_cache is not None and prebuild_ok:
            local_cache[key] = built_exe
        return built_exe, False
    finally:
        if temp_work_ctx is not None:
            temp_work_ctx.cleanup()


def _build_verilator_sim(
    manifest: dict,
    build_dir: Path,
    *,
    sources_override: Sequence[str | Path] = (),
    include_dirs_override: Sequence[str | Path] = (),
    lib_dirs_override: Sequence[str | Path] = (),
    lib_exts_override: Sequence[str] = (),
    filelists_override: Sequence[str | Path] = (),
    filelists_rel_override: Sequence[str | Path] = (),
    ordered_filelists_override: Sequence[tuple[str | Path, bool]] = (),
    trace_fmt: str | None = None,
) -> tuple[Path, bool]:
    from rtljet.toolchain import find_verilator

    verilator = find_verilator()
    if not verilator:
        raise FileNotFoundError("verilator not found in PATH or managed toolchain")

    top = validate_top_identifier(str(manifest["module"]))
    sources, include_dirs, eff_defines, rtl_prov_ok = resolve_repro_overrides(
        manifest,
        sources=sources_override,
        include_dirs=include_dirs_override,
        lib_dirs=lib_dirs_override,
        lib_exts=lib_exts_override,
        filelists=filelists_override,
        filelists_rel=filelists_rel_override,
        ordered_filelists=ordered_filelists_override,
        label="manifest",
    )
    eff_libdirs, eff_libexts = resolve_manifest_lib_args(
        manifest,
        lib_dirs=lib_dirs_override,
        lib_exts=lib_exts_override,
        filelists=filelists_override,
        filelists_rel=filelists_rel_override,
        ordered_filelists=ordered_filelists_override,
    )

    cpp_src = _generate_verilator_cpp(manifest, trace_fmt=trace_fmt)
    exe_path, _ = _build_cached_verilator_binary(
        verilator_exe=verilator,
        top=top,
        cpp_src=cpp_src,
        cpp_filename=f"tb_{top}.cpp",
        sources=sources,
        build_dir=build_dir,
        include_dirs=include_dirs,
        defines=eff_defines,
        lib_dirs=eff_libdirs,
        lib_exts=eff_libexts,
        trace_fmt=trace_fmt,
        public_flat_rw=bool(resolve_injectable_unreset_dffs(manifest)),
        clock_aliases=normalize_clock_aliases(manifest.get("clock_aliases")),
        reset_aliases=normalize_reset_aliases(manifest.get("reset_aliases")),
        effective_recipe=manifest.get("effective_recipe"),
        recipe_mode="raw",
    )
    return exe_path, rtl_prov_ok


def reproduce_seed(
    manifest_path: str | Path,
    *,
    instance_id: int = 0,
    cycles: int = 1000,
    seed: int = 1,
    waveform_out: str | Path | None = None,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    check_gpu: bool = True,
    device_id: int = 0,
) -> ReproResult:
    """Reproduce a single instance on Verilator, optionally dump FST waveform, and verify vs GPU."""
    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("kernel_abi") == "verify_v2":
        raise ValueError(
            "verify_parity() does not support Bench 'verify_v2' manifests; "
            "use BenchResult.repro() or reproduce_from_tape() instead."
        )
    resolve_injectable_unreset_dffs(manifest)
    wf_path = Path(waveform_out).resolve() if waveform_out else None
    if wf_path:
        wf_path.parent.mkdir(parents=True, exist_ok=True)

    trace_fmt: str | None = None
    if wf_path is not None:
        trace_fmt = "fst" if wf_path.suffix.lower() == ".fst" else "vcd"

    with tempfile.TemporaryDirectory(prefix="rtljet_repro_") as td:
        td_p = Path(td)
        exe, rtl_prov_ok = _build_verilator_sim(
            manifest,
            td_p,
            sources_override=sources,
            include_dirs_override=include_dirs,
            lib_dirs_override=lib_dirs,
            lib_exts_override=lib_exts,
            filelists_override=filelists,
            filelists_rel_override=filelists_rel,
            ordered_filelists_override=ordered_filelists,
            trace_fmt=trace_fmt,
        )
        res_file = td_p / "repro_result.txt"
        run_cmd = [str(exe), str(instance_id), "1", str(cycles), str(seed & 0xFFFFFFFF), str(res_file)]
        if wf_path:
            run_cmd.append(str(wf_path))
        proc = subprocess.run(run_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Verilator run failed:\n{proc.stderr or proc.stdout}")
        if not res_file.is_file():
            raise RuntimeError(f"Verilator run did not write result channel file: {res_file}")
        lines = [
            ln.strip()
            for ln in res_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not lines:
            raise RuntimeError("Verilator run produced empty result channel")
        _, sig_hex = lines[-1].split()
        verilator_sig = int(sig_hex, 16)

    gpu_sig: int | None = None
    parity_ok: bool | None = None
    if check_gpu:
        if manifest.get("kernel_abi") == "verify_v2":
            raise ValueError(
                "reproduce_seed(check_gpu=True) does not support Bench 'verify_v2' manifests; "
                "use BenchResult.repro() or reproduce_from_tape() instead."
            )
        gpu_res = run_batch(
            mpath,
            instances=instance_id + 1,
            cycles=cycles,
            seed=seed,
            device_id=device_id,
        )
        gpu_sig = gpu_res.signatures[instance_id]
        parity_ok = gpu_sig == verilator_sig

    return ReproResult(
        module=manifest["module"],
        mode=manifest["mode"],
        instance_id=instance_id,
        seed=seed,
        cycles=cycles,
        verilator_sig=verilator_sig,
        gpu_sig=gpu_sig,
        parity_ok=parity_ok,
        waveform_path=wf_path,
        rtl_provenance_verified=rtl_prov_ok,
    )


def verify_parity(
    manifest_path: str | Path,
    *,
    instances: int = 64,
    cycles: int = 500,
    seed: int = 1,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    device_id: int = 0,
) -> ParityReport:
    """Cross-check GPU batch outputs against Verilator across N instances for 100% bit-exact parity."""
    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("kernel_abi") == "verify_v2":
        raise ValueError(
            "verify_parity() does not support Bench 'verify_v2' manifests; "
            "use BenchResult.repro() or reproduce_from_tape() instead."
        )
    resolve_injectable_unreset_dffs(manifest)

    gpu_res = run_batch(mpath, instances=instances, cycles=cycles, seed=seed, device_id=device_id)

    with tempfile.TemporaryDirectory(prefix="rtljet_parity_") as td:
        td_p = Path(td)
        exe, rtl_prov_ok = _build_verilator_sim(
            manifest,
            td_p,
            sources_override=sources,
            include_dirs_override=include_dirs,
            lib_dirs_override=lib_dirs,
            lib_exts_override=lib_exts,
            filelists_override=filelists,
            filelists_rel_override=filelists_rel,
            ordered_filelists_override=ordered_filelists,
            trace_fmt=None,
        )
        res_file = td_p / "parity_result.txt"
        proc = subprocess.run(
            [str(exe), "0", str(instances), str(cycles), str(seed & 0xFFFFFFFF), str(res_file)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Verilator parity run failed:\n{proc.stderr or proc.stdout}")
        if not res_file.is_file():
            raise RuntimeError(f"Verilator parity run did not write result channel file: {res_file}")

        mismatches: list[tuple[int, int, int]] = []
        seen_ids: set[int] = set()
        for line in res_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise RuntimeError(f"Malformed Verilator parity output line: {line!r}")
            id_s, sig_hex = parts
            idx = int(id_s)
            if not (0 <= idx < instances):
                raise RuntimeError(f"Verilator parity output instance ID {idx} out of range [0, {instances})")
            if idx in seen_ids:
                raise RuntimeError(f"Duplicate instance ID {idx} in Verilator parity output")
            seen_ids.add(idx)
            vsig = int(sig_hex, 16)
            gsig = gpu_res.signatures[idx]
            if gsig != vsig:
                mismatches.append((idx, gsig, vsig))
        if len(seen_ids) != instances:
            raise RuntimeError(
                f"Incomplete Verilator parity output: expected {instances} instances, got {len(seen_ids)}"
            )

    return ParityReport(
        module=manifest["module"],
        mode=manifest["mode"],
        checked_instances=instances,
        cycles=cycles,
        seed=seed,
        mismatches=mismatches,
        rtl_provenance_verified=rtl_prov_ok,
    )
