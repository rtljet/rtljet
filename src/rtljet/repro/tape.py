"""GPU pin .tape exporter (single-workgroup replay + self-check) and Verilator tape replayer."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from rtljet.compiler.capabilities import validate_backend_features
from rtljet.compiler.prng import PHILOX_CPP_HELPER, SIG_MIX_CPP_HELPER
from rtljet.frontend.filelist import (
    compute_logical_dep_name,
    discover_readmem_deps,
    extract_verilator_prebuild_deps,
    validate_cpp_identifier,
    validate_top_identifier,
)
from rtljet.frontend.netlist import normalize_clocks
from rtljet.repro.verilator import (
    _build_cached_verilator_binary,
    all_clock_ports_from_manifest,
    all_reset_ports_from_manifest,
    emit_random_init_verilator_lines,
    emit_verilator_clock_lines,
    emit_verilator_obs_sig_lines,
    emit_verilator_reset_prime_lines,
    normalize_clock_aliases,
    normalize_reset_aliases,
    resolve_injectable_unreset_dffs,
    resolve_repro_overrides,
)
from rtljet.runtime.cuda import CudaContext, check_vram_budget

FAIL_HEADER_U32 = 8
TAPE_MAGIC = b"RTLJTAPE"
TAPE_VERSION = 2
SUPPORTED_TAPE_VERSIONS = (1, 2)
VALID_INIT_POLICIES = ("zero", "random_init")


@dataclass(frozen=True)
class TapePortSchema:
    name: str
    width: int
    limbs: int


@dataclass(frozen=True)
class TapeHeader:
    artifact_hash: str
    module: str
    mode: str
    seed: int
    instance_id: int
    cycles: int
    reset_cycles: int
    total_cycles: int
    clock_port: str | None
    words_per_cycle: int
    port_schema: tuple[TapePortSchema, ...]
    gpu_sig: int
    version: int = TAPE_VERSION
    init_policy: str = "zero"
    init_plan_hash: str = ""
    effective_active_cycles: int | None = None
    clock_aliases: tuple[tuple[str, str], ...] = ()
    reset_aliases: tuple[tuple[str, str], ...] = ()
    clocks: tuple[tuple[str, int, int], ...] = ()


def _unreset_dffs_fingerprint(manifest: dict) -> str:
    """Canonical SHA-256[:16] fingerprint of injectable unreset_dffs for random_init cross-build parity."""
    if not manifest.get("random_init"):
        return ""
    dffs = resolve_injectable_unreset_dffs(manifest)
    canon = sorted(
        (
            str(u["name"]),
            int(u["width"]),
            int(u["u_sig_idx"]),
            int(u.get("bit_mask", (1 << int(u["width"])) - 1)),
        )
        for u in dffs
    )
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class TapeReproResult:
    module: str
    artifact_hash: str
    instance_id: int
    seed: int
    cycles: int
    fail_cycle: int
    tape_path: Path
    waveform_path: Path | None
    gpu_sig: int
    verilator_sig: int
    parity_ok: bool
    rtl_provenance_verified: bool = True


def _validate_tape_header(header: TapeHeader) -> None:
    if header.version not in SUPPORTED_TAPE_VERSIONS:
        raise ValueError(
            f"Unsupported tape version {header.version} (expected one of {SUPPORTED_TAPE_VERSIONS})"
        )
    if header.init_policy not in VALID_INIT_POLICIES:
        raise ValueError(
            f"Invalid tape init_policy {header.init_policy!r} (expected one of {VALID_INIT_POLICIES})"
        )
    if header.cycles < 0 or header.reset_cycles < 0 or header.total_cycles != header.cycles + header.reset_cycles:
        raise ValueError(
            f"Inconsistent tape cycle counts: cycles={header.cycles}, "
            f"reset_cycles={header.reset_cycles}, total_cycles={header.total_cycles}"
        )
    if header.effective_active_cycles is not None:
        if (
            isinstance(header.effective_active_cycles, bool)
            or not (0 <= header.effective_active_cycles <= header.cycles)
        ):
            raise ValueError(
                f"Invalid tape effective_active_cycles={header.effective_active_cycles} "
                f"(expected 0 <= effective_active_cycles <= cycles={header.cycles})"
            )
    clocks_map = normalize_clocks(header.clocks)
    alias_map = normalize_clock_aliases(header.clock_aliases)
    if alias_map:
        alias_keys = set(alias_map.keys())
        alias_vals = set(alias_map.values())
        if alias_keys & alias_vals:
            raise ValueError(f"Clock alias chain/cycle in tape header: {alias_map!r}")
        if clocks_map:
            if alias_keys & set(clocks_map.keys()):
                raise ValueError(f"Tape clock_aliases keys overlap with clocks: {alias_map!r}")
            if not alias_vals.issubset(set(clocks_map.keys())):
                raise ValueError(
                    f"Tape clock_aliases targets {sorted(alias_vals)} not in clocks {sorted(clocks_map)}"
                )
        elif len(alias_vals) != 1 or next(iter(alias_vals)) != header.clock_port:
            raise ValueError(
                f"Tape clock_aliases targets {sorted(alias_vals)} do not match clock_port '{header.clock_port}'"
            )
    all_clks = set(all_clock_ports_from_manifest(header.clock_port, alias_map, clocks_map))
    rst_alias_map = normalize_reset_aliases(header.reset_aliases)
    rst_alias_keys: set[str] = set()
    rst_alias_primary: str | None = None
    if rst_alias_map:
        rst_alias_keys = set(rst_alias_map.keys())
        rst_alias_vals = set(rst_alias_map.values())
        if rst_alias_keys & rst_alias_vals:
            raise ValueError(f"Reset alias chain/cycle in tape header: {rst_alias_map!r}")
        if len(rst_alias_vals) != 1:
            raise ValueError(
                f"Tape reset_aliases must map to a single primary root reset, got {sorted(rst_alias_vals)}"
            )
        rst_alias_primary = next(iter(rst_alias_vals))
        if (rst_alias_keys | rst_alias_vals) & all_clks:
            raise ValueError(
                f"Tape reset_aliases {rst_alias_map!r} overlap with clock ports {sorted(all_clks)}"
            )
    seen: set[str] = set()
    total_limbs = 0
    for p in header.port_schema:
        if p.width <= 0:
            raise ValueError(f"Invalid tape port '{p.name}' width={p.width}")
        expected_limbs = (p.width + 31) // 32
        if p.limbs != expected_limbs:
            raise ValueError(
                f"Invalid tape port '{p.name}' limbs={p.limbs} (expected {expected_limbs} for width={p.width})"
            )
        if p.name in all_clks:
            raise ValueError(f"Clock port '{p.name}' must not appear in tape port_schema")
        if p.name in rst_alias_keys:
            raise ValueError(f"Aliased reset port '{p.name}' must not appear in tape port_schema")
        if p.name in seen:
            raise ValueError(f"Duplicate port '{p.name}' in tape port_schema")
        seen.add(p.name)
        total_limbs += p.limbs
    if rst_alias_primary is not None and rst_alias_primary not in seen:
        raise ValueError(
            f"Tape reset_aliases primary target '{rst_alias_primary}' missing from tape port_schema"
        )
    if header.words_per_cycle != total_limbs:
        raise ValueError(
            f"Inconsistent tape words_per_cycle={header.words_per_cycle} != sum(limbs)={total_limbs}"
        )


def write_tape(path: str | Path, header: TapeHeader, words: Sequence[int]) -> Path:
    """Write a binary RTLJet pin .tape file with JSON header and packed little-endian u32 body."""
    _validate_tape_header(header)
    out = Path(path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    expected_words = header.total_cycles * header.words_per_cycle
    if len(words) != expected_words:
        raise ValueError(f"Tape body length mismatch: got {len(words)} u32 words, expected {expected_words}")

    hdr_dict = {
        "artifact_hash": header.artifact_hash,
        "module": header.module,
        "mode": header.mode,
        "seed": header.seed,
        "instance_id": header.instance_id,
        "cycles": header.cycles,
        "reset_cycles": header.reset_cycles,
        "total_cycles": header.total_cycles,
        "clock_port": header.clock_port,
        "words_per_cycle": header.words_per_cycle,
        "port_schema": [
            {"name": p.name, "width": p.width, "limbs": p.limbs} for p in header.port_schema
        ],
        "gpu_sig": header.gpu_sig,
    }
    if header.version == 1 and header.init_policy != "zero":
        raise ValueError(
            f"Tape v1 does not support init_policy={header.init_policy!r}; use version=2"
        )
    if header.version == 1 and header.clock_aliases:
        raise ValueError("Tape v1 does not support clock_aliases; use version=2")
    if header.version == 1 and header.clocks:
        raise ValueError("Tape v1 does not support multi-clock clocks; use version=2")
    if header.version == 1 and header.reset_aliases:
        raise ValueError("Tape v1 does not support reset_aliases; use version=2")
    if header.version >= 2:
        hdr_dict["init_policy"] = header.init_policy
        if header.init_plan_hash:
            hdr_dict["init_plan_hash"] = header.init_plan_hash
        if header.effective_active_cycles is not None:
            hdr_dict["effective_active_cycles"] = int(header.effective_active_cycles)
        if header.clocks:
            hdr_dict["clocks"] = {p: [d, ph] for p, d, ph in sorted(header.clocks)}
        if header.clock_aliases:
            hdr_dict["clock_aliases"] = dict(sorted(header.clock_aliases))
        if header.reset_aliases:
            hdr_dict["reset_aliases"] = dict(sorted(header.reset_aliases))
    hdr_bytes = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
    body = struct.pack(f"<{len(words)}I", *(int(w) & 0xFFFFFFFF for w in words))
    with out.open("wb") as fp:
        fp.write(TAPE_MAGIC)
        fp.write(struct.pack("<II", header.version, len(hdr_bytes)))
        fp.write(hdr_bytes)
        fp.write(body)
    return out


def read_tape(path: str | Path) -> tuple[TapeHeader, list[int]]:
    """Read and validate a binary RTLJet pin .tape file (v1 or v2)."""
    p = Path(path).resolve()
    data = p.read_bytes()
    if len(data) < 16 or data[:8] != TAPE_MAGIC:
        raise ValueError(f"Invalid .tape file magic in '{p}'")
    ver, hdr_len = struct.unpack("<II", data[8:16])
    if ver not in SUPPORTED_TAPE_VERSIONS:
        raise ValueError(
            f"Unsupported .tape version {ver} in '{p}' (expected one of {SUPPORTED_TAPE_VERSIONS})"
        )
    if 16 + hdr_len > len(data):
        raise ValueError(f"Truncated .tape header in '{p}'")
    hdr_dict = json.loads(data[16 : 16 + hdr_len].decode("utf-8"))
    schema = tuple(
        TapePortSchema(name=e["name"], width=int(e["width"]), limbs=int(e["limbs"]))
        for e in hdr_dict["port_schema"]
    )
    if ver >= 2 and "init_policy" not in hdr_dict:
        raise ValueError(f"Tape v2 header in '{p}' is missing required 'init_policy' field")
    raw_eff = hdr_dict.get("effective_active_cycles") if ver >= 2 else None
    if raw_eff is not None and (isinstance(raw_eff, bool) or not isinstance(raw_eff, int)):
        raise ValueError(
            f"Invalid tape effective_active_cycles={raw_eff!r} in '{p}' (expected integer)"
        )
    raw_clocks = hdr_dict.get("clocks") if ver >= 2 else None
    parsed_clocks = tuple((k, d, ph) for k, (d, ph) in sorted(normalize_clocks(raw_clocks).items())) if raw_clocks else ()
    raw_aliases = hdr_dict.get("clock_aliases") if ver >= 2 else None
    parsed_aliases = tuple(sorted(normalize_clock_aliases(raw_aliases).items())) if raw_aliases else ()
    raw_rst_aliases = hdr_dict.get("reset_aliases") if ver >= 2 else None
    parsed_rst_aliases = tuple(sorted(normalize_reset_aliases(raw_rst_aliases).items())) if raw_rst_aliases else ()
    header = TapeHeader(
        artifact_hash=str(hdr_dict["artifact_hash"]),
        module=str(hdr_dict["module"]),
        mode=str(hdr_dict["mode"]),
        seed=int(hdr_dict["seed"]),
        instance_id=int(hdr_dict["instance_id"]),
        cycles=int(hdr_dict["cycles"]),
        reset_cycles=int(hdr_dict["reset_cycles"]),
        total_cycles=int(hdr_dict["total_cycles"]),
        clock_port=hdr_dict.get("clock_port"),
        words_per_cycle=int(hdr_dict["words_per_cycle"]),
        port_schema=schema,
        gpu_sig=int(hdr_dict["gpu_sig"]),
        version=ver,
        init_policy=str(hdr_dict["init_policy"]) if ver >= 2 else "zero",
        init_plan_hash=str(hdr_dict.get("init_plan_hash", "")) if ver >= 2 else "",
        effective_active_cycles=raw_eff,
        clock_aliases=parsed_aliases,
        reset_aliases=parsed_rst_aliases,
        clocks=parsed_clocks,
    )
    _validate_tape_header(header)
    body_bytes = data[16 + hdr_len :]
    expected_words = header.total_cycles * header.words_per_cycle
    if len(body_bytes) != expected_words * 4:
        raise ValueError(
            f"Corrupt .tape body in '{p}': got {len(body_bytes)} bytes, expected {expected_words * 4}"
        )
    words = list(struct.unpack(f"<{expected_words}I", body_bytes)) if expected_words else []
    return header, words


def _limbs_to_int(limbs: Sequence[int]) -> int:
    val = 0
    for i, limb in enumerate(limbs):
        val |= (int(limb) & 0xFFFFFFFF) << (32 * i)
    return val


def _sign_extend(val: int, width: int) -> int:
    if width <= 0:
        return val
    mask = (1 << width) - 1
    v = val & mask
    if v & (1 << (width - 1)):
        return v - (1 << width)
    return v


def decode_fail_payload(
    actual_limbs: Sequence[int],
    expected_limbs: Sequence[int],
    checker_payload_spec: tuple[bool, bool, int] | None,
    subcode: int,
) -> tuple[int, int]:
    """Decode actual/expected fail payload limbs with signed/unsigned two's-complement fidelity."""
    act_u = _limbs_to_int(actual_limbs)
    exp_u = _limbs_to_int(expected_limbs)
    if subcode == 6:
        return _sign_extend(act_u, 64), exp_u
    if subcode in (7, 9):
        return act_u, exp_u
    if subcode == 8 and checker_payload_spec is not None:
        act_s, exp_s, pwidth = checker_payload_spec
        act_v = _sign_extend(act_u, pwidth) if act_s else act_u
        exp_v = _sign_extend(exp_u, pwidth) if exp_s else exp_u
        return act_v, exp_v
    return act_u, exp_u


def emit_verilator_tape_drive_lines(
    port_schema: Sequence[TapePortSchema],
    *,
    row_var: str = "row",
    reset_aliases: Mapping[str, str] | None = None,
) -> tuple[list[str], int]:
    """Emit C++ statements driving DUT input ports from packed u32 tape limbs."""
    drive_lines: list[str] = []
    word_off = 0
    for p in port_schema:
        pname, pw, limbs = p.name, p.width, p.limbs
        if pw <= 32:
            mask = (1 << pw) - 1
            drive_lines.append(f"      dut->{pname} = {row_var}[{word_off}] & 0x{mask:x}u;")
        elif pw <= 64:
            hi_mask = (1 << (pw - 32)) - 1
            drive_lines.append(
                f"      dut->{pname} = uint64_t({row_var}[{word_off}]) | "
                f"(uint64_t({row_var}[{word_off + 1}] & 0x{hi_mask:x}u) << 32);"
            )
        else:
            for li in range(limbs):
                cw = min(32, pw - li * 32)
                mask = (1 << cw) - 1
                drive_lines.append(f"      dut->{pname}[{li}] = {row_var}[{word_off + li}] & 0x{mask:x}u;")
        word_off += limbs
    if reset_aliases:
        for alias, primary in sorted(reset_aliases.items()):
            drive_lines.append(f"      dut->{alias} = dut->{primary};")
    return drive_lines, word_off


def validate_tape_manifest_compat(
    manifest: dict,
    header: TapeHeader,
    *,
    label: str = "target",
) -> list[dict]:
    """Validate manifest clock, input pin schema, init_policy, and init_plan_hash against a .tape header."""
    public_unreset = resolve_injectable_unreset_dffs(manifest)
    target_clocks = normalize_clocks(manifest.get("clocks"))
    tape_clocks = normalize_clocks(header.clocks)
    if tape_clocks != target_clocks:
        raise ValueError(
            f"Tape clocks {tape_clocks!r} do not match {label} manifest clocks {target_clocks!r}"
        )
    if not target_clocks and header.clock_port != manifest.get("clock_port"):
        raise ValueError(
            f"Tape clock_port '{header.clock_port}' does not match {label} manifest "
            f"clock_port '{manifest.get('clock_port')}'"
        )
    target_aliases = normalize_clock_aliases(manifest.get("clock_aliases"))
    tape_aliases = normalize_clock_aliases(header.clock_aliases)
    if tape_aliases != target_aliases:
        raise ValueError(
            f"Tape clock_aliases {tape_aliases!r} does not match {label} manifest "
            f"clock_aliases {target_aliases!r}"
        )
    target_clks = set(all_clock_ports_from_manifest(manifest.get("clock_port"), target_aliases, target_clocks))
    target_rst_aliases = normalize_reset_aliases(manifest.get("reset_aliases"))
    tape_rst_aliases = normalize_reset_aliases(header.reset_aliases)
    if tape_rst_aliases != target_rst_aliases:
        raise ValueError(
            f"Tape reset_aliases {tape_rst_aliases!r} does not match {label} manifest "
            f"reset_aliases {target_rst_aliases!r}"
        )
    if target_rst_aliases:
        target_rst_root = next(iter(target_rst_aliases.values()))
        if manifest.get("reset_port") != target_rst_root:
            raise ValueError(
                f"{label} manifest reset_aliases target '{target_rst_root}' does not match "
                f"reset_port '{manifest.get('reset_port')}'"
            )
    excluded_inputs = target_clks | set(target_rst_aliases.keys())
    target_inputs = {
        str(p["name"]): int(p["width"])
        for p in manifest.get("inputs", [])
        if str(p["name"]) not in excluded_inputs
    }
    tape_inputs = {p.name: p.width for p in header.port_schema}
    if tape_inputs != target_inputs:
        missing = sorted(set(tape_inputs) - set(target_inputs))
        extra = sorted(set(target_inputs) - set(tape_inputs))
        mismatched = sorted(
            f"{n}({tape_inputs[n]}!={target_inputs[n]})"
            for n in (set(tape_inputs) & set(target_inputs))
            if tape_inputs[n] != target_inputs[n]
        )
        parts: list[str] = []
        if missing:
            parts.append(f"missing={missing}")
        if extra:
            parts.append(f"extra={extra}")
        if mismatched:
            parts.append(f"width_mismatch={mismatched}")
        raise ValueError(
            f"Tape input pin schema incompatible with {label} manifest ({', '.join(parts)})"
        )
    target_init_policy = "random_init" if manifest.get("random_init") else "zero"
    if header.init_policy != target_init_policy:
        raise ValueError(
            f"Tape init_policy '{header.init_policy}' does not match {label} manifest "
            f"init_policy '{target_init_policy}'"
        )
    if header.init_policy == "random_init":
        target_plan_hash = _unreset_dffs_fingerprint(manifest)
        if not header.init_plan_hash or header.init_plan_hash != target_plan_hash:
            raise ValueError(
                f"random_init tape unreset-DFF plan hash (init_plan_hash) '{header.init_plan_hash}' does not match "
                f"{label} manifest '{target_plan_hash}'"
            )
    return public_unreset


def is_prebuilt_json_manifest(manifest: Mapping[str, object]) -> bool:
    """Return True if the manifest was compiled from a pre-synthesized JSON netlist."""
    if manifest.get("frontend_used") == "prebuilt_json":
        return True
    if manifest.get("effective_recipe") is not None:
        return False
    raw_sources = manifest.get("sources")
    if isinstance(raw_sources, list) and len(raw_sources) == 1:
        if Path(str(raw_sources[0])).suffix.lower() == ".json":
            return True
    return False


def _validate_sha256_str(val: object, *, label: str, key_desc: str) -> str:
    if not isinstance(val, str) or len(val) != 64:
        raise ValueError(
            f"{label} manifest has malformed SHA-256 digest for '{key_desc}'."
        )
    try:
        int(val, 16)
    except ValueError as exc:
        raise ValueError(
            f"{label} manifest has malformed SHA-256 digest for '{key_desc}'."
        ) from exc
    return val


def _verify_filelist_hashes(
    manifest: dict,
    filelists: Sequence[str | Path] | None,
    *,
    label: str,
) -> None:
    """Verify recorded filelist hashes positionally (1:1) or on disk when no override is supplied."""
    prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
    rec_fls_raw = prov.get("filelists") if "filelists" in prov else manifest.get("filelists")
    rec_hashes_raw = (
        prov.get("filelist_hashes") if "filelist_hashes" in prov else manifest.get("filelist_hashes")
    )

    if rec_fls_raw is None and rec_hashes_raw is None:
        if filelists is not None and len(filelists) > 0:
            raise ValueError(
                f"{label} filelist count mismatch: manifest recorded 0 filelist(s), "
                f"but override provided {len(filelists)}."
            )
        return

    if not isinstance(rec_fls_raw, list) or not isinstance(rec_hashes_raw, dict):
        raise ValueError(
            f"{label} manifest has malformed 'filelists'/'filelist_hashes'; recompile to regenerate."
        )
    rec_fl_keys = [str(f) for f in rec_fls_raw]

    # Validate that every recorded filelist has a valid digest entry in rec_hashes_raw
    expected_per_slot: list[str] = []
    for orig_key in rec_fl_keys:
        norm_key = str(Path(orig_key).resolve())
        expected = rec_hashes_raw.get(orig_key, rec_hashes_raw.get(norm_key))
        expected_per_slot.append(_validate_sha256_str(expected, label=label, key_desc=orig_key))

    if filelists is not None:
        eff_fls = [Path(f).resolve() for f in filelists]
        if len(eff_fls) != len(rec_fl_keys):
            raise ValueError(
                f"{label} filelist count mismatch: manifest recorded {len(rec_fl_keys)} filelist(s), "
                f"but override provided {len(eff_fls)}."
            )
        for idx, fl_p in enumerate(eff_fls):
            expected_str = expected_per_slot[idx]
            if not fl_p.is_file():
                raise ValueError(
                    f"{label} filelist '{fl_p}' (position {idx}) is missing."
                )
            actual = hashlib.sha256(fl_p.read_bytes()).hexdigest()
            if actual != expected_str:
                raise ValueError(
                    f"{label} filelist '{fl_p}' (position {idx}) has been modified since compilation "
                    f"(manifest sha256={expected_str[:16]}..., disk sha256={actual[:16]}...)."
                )
    else:
        for idx, orig_key in enumerate(rec_fl_keys):
            expected_str = expected_per_slot[idx]
            fl_p = Path(orig_key)
            if not fl_p.is_file():
                raise ValueError(
                    f"{label} filelist '{orig_key}' recorded in manifest is missing; "
                    f"pass explicit relocated {label} filelists or recompile."
                )
            actual = hashlib.sha256(fl_p.read_bytes()).hexdigest()
            if actual != expected_str:
                raise ValueError(
                    f"{label} filelist '{orig_key}' has been modified since compilation "
                    f"(manifest sha256={expected_str[:16]}..., disk sha256={actual[:16]}...)."
                )


def _derive_prebuild_dep_args(manifest: dict) -> tuple[list[str], list[str]]:
    """Derive preprocessor defines and flags from manifest['effective_recipe'] for live provenance dependency checks."""
    recipe = manifest.get("effective_recipe")
    if not isinstance(recipe, dict):
        return list(manifest.get("defines", ())), ["--relative-includes"]
    defines = list(recipe.get("defines", ()))
    user_keys = {d.split("=", 1)[0].strip() for d in defines}
    if recipe.get("synthesis_define", True) and "SYNTHESIS" not in user_keys:
        defines.append("SYNTHESIS=1")
    if recipe.get("formal_define", False) and "FORMAL" not in user_keys:
        defines.append("FORMAL=1")
    flags: list[str] = ["--relative-includes"]
    if recipe.get("frontend_used") == "slang":
        sv_std = str(recipe.get("sv_std") or "1800-2017")
        flags.extend(["--default-language", sv_std])
    if recipe.get("ignore_timing", True):
        flags.append("--no-timing")
    raw_params = recipe.get("params")
    if isinstance(raw_params, dict):
        for pk, pv in sorted(raw_params.items()):
            flags.append(f"-G{pk}={pv}")
    return defines, flags


def verify_manifest_source_hashes(
    manifest: dict,
    sources: Sequence[str | Path],
    *,
    label: str = "target",
    include_dirs: Sequence[str | Path] | None = None,
    lib_dirs: Sequence[str | Path] | None = None,
    lib_exts: Sequence[str] | None = None,
    filelists: Sequence[str | Path] | None = None,
) -> bool:
    """Verify on-disk RTL source, header, and filelist SHA-256 hashes match manifest provenance.

    Returns ``rtl_provenance_verified: bool``:
      - ``True`` when full RTL source/dependency provenance was verified.
      - ``False`` for ``prebuilt_json`` / historical single-``.json`` manifests (after verifying
        the JSON netlist hash itself, allowing unverified external RTL ``sources=``) or for
        legacy manifests lacking ``source_hashes`` and ``effective_recipe``.

    Invariants enforced for regular RTL manifests:
      - Strict length equality: ``len(sources) == len(manifest['sources'])``.
      - Strict positional ``i -> i`` verification (no path-first lookup shortcut; reordered or
        duplicated source overrides always fail closed).
      - Positional 1:1 filelist hash verification (fail-closed when original ``.f`` is missing
        or modified and no relocated ``filelists=`` override is passed).
      - Full ``effective_recipe.resolved_deps`` verification via live ``verilator -E``
        pre-build dependency discovery (catches newly added shadowing headers and symlink changes
        both in-place and after relocating to a new tree with the original tree deleted).
    """
    # 1. Prebuilt JSON / single-.json manifest compatibility channel
    if is_prebuilt_json_manifest(manifest):
        if manifest.get("effective_recipe") is not None:
            raise ValueError(
                f"{label} prebuilt_json manifest must have 'effective_recipe' set to null/None."
            )
        if "source_hashes" in manifest:
            recorded = manifest["source_hashes"]
            if not isinstance(recorded, dict) or not recorded:
                raise ValueError(
                    f"{label} manifest has empty or malformed 'source_hashes'; recompile to regenerate valid hashes."
                )
            manifest_sources = manifest.get("sources", [])
            json_rec_key: str | None = None
            if manifest_sources:
                raw_j = str(manifest_sources[0])
                norm_j = str(Path(raw_j).resolve())
                if norm_j in recorded:
                    json_rec_key = norm_j
                elif raw_j in recorded:
                    json_rec_key = raw_j
            if json_rec_key is None:
                # Fall back to single .json entry in recorded if present
                json_keys = [k for k in recorded if Path(str(k)).suffix.lower() == ".json"]
                if len(json_keys) == 1:
                    json_rec_key = json_keys[0]
            if json_rec_key is not None:
                expected = _validate_sha256_str(recorded[json_rec_key], label=label, key_desc=json_rec_key)
                # If caller passed the .json itself as sources, verify that path; otherwise check recorded JSON path
                if len(sources) == 1 and Path(sources[0]).suffix.lower() == ".json":
                    json_path = Path(sources[0]).resolve()
                else:
                    json_path = Path(json_rec_key)
                    if not json_path.is_file():
                        art_nl = (manifest.get("artifacts") or {}).get("netlist_json")
                        if art_nl and Path(str(art_nl)).is_file():
                            json_path = Path(str(art_nl))
                if not json_path.is_file():
                    raise ValueError(
                        f"{label} prebuilt JSON netlist '{json_path}' recorded in manifest source_hashes is missing."
                    )
                actual = hashlib.sha256(json_path.read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(
                        f"{label} prebuilt JSON netlist '{json_path}' has been modified since compilation "
                        f"(manifest sha256={expected[:16]}..., disk sha256={actual[:16]}...)."
                    )
        return False

    # 2. Legacy manifest without source_hashes or effective_recipe
    raw_recipe = manifest.get("effective_recipe")
    if raw_recipe is not None and not isinstance(raw_recipe, dict):
        raise ValueError(
            f"{label} manifest has malformed 'effective_recipe' (expected dict or null)."
        )
    recipe: dict | None = raw_recipe
    has_source_hashes = "source_hashes" in manifest
    if not has_source_hashes and recipe is None:
        return False

    recorded: dict[str, object] = {}
    if has_source_hashes:
        raw_rec = manifest["source_hashes"]
        if not isinstance(raw_rec, dict) or not raw_rec:
            raise ValueError(
                f"{label} manifest has empty or malformed 'source_hashes'; recompile to regenerate valid hashes."
            )
        recorded = raw_rec

    raw_manifest_sources = manifest.get("sources", [])
    if not isinstance(raw_manifest_sources, list) or not raw_manifest_sources:
        raise ValueError(
            f"{label} manifest has empty or malformed 'sources'; recompile to regenerate."
        )
    # Use lexical normalization (without following live filesystem symlinks) for recorded slot identity,
    # so replacing recorded b.sv with a symlink to a.sv cannot collapse distinct manifest source slots.
    manifest_sources_lex = [os.path.normpath(os.path.abspath(str(s))) for s in raw_manifest_sources]
    effective_sources_lex = [os.path.normpath(os.path.abspath(str(s))) for s in sources]
    effective_sources = [Path(s).resolve() for s in sources]

    # 3. Strict length equality and slot-identity protection
    if len(effective_sources) != len(manifest_sources_lex):
        raise ValueError(
            f"{label} source count mismatch: manifest recorded {len(manifest_sources_lex)} source(s), "
            f"but {len(effective_sources)} source(s) were provided; "
            f"pass explicit matching {label}_sources= in exact original order or recompile."
        )
    # Prevent collapsing distinct recorded source slots into duplicated paths or swapping original slots
    # (even when two distinct RTL files happen to have identical byte contents or symlinks).
    orig_slot_by_path: dict[str, set[int]] = {}
    for idx, orig_lex in enumerate(manifest_sources_lex):
        orig_slot_by_path.setdefault(orig_lex, set()).add(idx)
    seen_eff_path_to_idx: dict[str, int] = {}
    for idx, (src_p, eff_lex) in enumerate(zip(effective_sources, effective_sources_lex)):
        eff_res = str(src_p)
        for cand_key in (eff_res, eff_lex):
            if cand_key in seen_eff_path_to_idx:
                prev_idx = seen_eff_path_to_idx[cand_key]
                if manifest_sources_lex[prev_idx] != manifest_sources_lex[idx]:
                    raise ValueError(
                        f"{label} source override duplicates '{eff_res}' across distinct manifest source slots "
                        f"[{prev_idx}] and [{idx}]; pass distinct matching {label}_sources= in original order."
                    )
        seen_eff_path_to_idx.setdefault(eff_res, idx)
        seen_eff_path_to_idx.setdefault(eff_lex, idx)
        for cand_key in (eff_lex, eff_res):
            if cand_key in orig_slot_by_path and idx not in orig_slot_by_path[cand_key]:
                raise ValueError(
                    f"{label} source override places original file '{cand_key}' at wrong position [{idx}] "
                    f"(expected slot(s) {sorted(orig_slot_by_path[cand_key])}); "
                    f"pass {label}_sources= in exact original order."
                )

    recipe_digests: list[str] | None = None
    if recipe is not None:
        if "source_content_digests" not in recipe:
            raise ValueError(
                f"{label} manifest 'effective_recipe' is missing required 'source_content_digests'."
            )
        raw_digests = recipe["source_content_digests"]
        if not isinstance(raw_digests, list) or len(raw_digests) != len(manifest_sources_lex):
            raise ValueError(
                f"{label} manifest has malformed 'effective_recipe.source_content_digests'."
            )
        recipe_digests = [
            _validate_sha256_str(d, label=label, key_desc=f"source_content_digests[{i}]")
            for i, d in enumerate(raw_digests)
        ]

    # 4. Strict positional i -> i verification (NO path-first shortcut!)
    checked_recorded_keys: set[str] = set()
    for idx, src_p in enumerate(effective_sources):
        orig_raw = str(raw_manifest_sources[idx])
        orig_lex = manifest_sources_lex[idx]
        expected: str | None = None

        if recorded:
            if orig_lex in recorded:
                expected = _validate_sha256_str(recorded[orig_lex], label=label, key_desc=orig_lex)
                checked_recorded_keys.add(orig_lex)
            elif orig_raw in recorded:
                expected = _validate_sha256_str(recorded[orig_raw], label=label, key_desc=orig_raw)
                checked_recorded_keys.add(orig_raw)
            elif recipe_digests is None:
                raise ValueError(
                    f"{label} source slot [{idx}] ('{orig_lex}') has no recorded SHA-256 digest in "
                    f"manifest 'source_hashes'; pass explicit matching {label}_sources= or recompile."
                )

        if recipe_digests is not None:
            r_exp = recipe_digests[idx]
            if expected is not None and expected != r_exp:
                raise ValueError(
                    f"{label} manifest has conflicting SHA-256 digests for source slot [{idx}] "
                    f"between 'source_hashes' and 'effective_recipe.source_content_digests'."
                )
            expected = r_exp

        if expected is None:
            raise ValueError(
                f"{label} source slot [{idx}] ('{orig_lex}') has no recorded SHA-256 digest in "
                f"'source_hashes' or 'effective_recipe.source_content_digests'."
            )
        if not src_p.is_file():
            raise ValueError(
                f"{label} source file '{src_p}' (position {idx}) recorded in manifest source_hashes is missing; "
                f"pass explicit {label}_sources= pointing to the original snapshot or recompile."
            )
        actual = hashlib.sha256(src_p.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"{label} source file '{src_p}' (position {idx}) has been modified since compilation "
                f"(manifest sha256={expected[:16]}..., disk sha256={actual[:16]}...). "
                f"Pass explicit {label}_sources= in exact original order pointing to the original snapshot or recompile."
            )

    # 5. Filelist hash verification (positional 1:1 when overridden, or on-disk fail-closed)
    _verify_filelist_hashes(manifest, filelists, label=label)

    # 6. Dependency graph verification
    if recipe is not None:
        if "resolved_deps" not in recipe or not isinstance(recipe["resolved_deps"], list):
            raise ValueError(
                f"{label} manifest 'effective_recipe' is missing or has malformed 'resolved_deps' (expected list)."
            )
        rec_deps_raw = recipe["resolved_deps"]
        expected_logical: list[tuple[str, str]] = []
        for idx, entry in enumerate(rec_deps_raw):
            if not isinstance(entry, dict) or "logical_name" not in entry or "sha256" not in entry:
                raise ValueError(
                    f"{label} manifest has malformed effective_recipe.resolved_deps[{idx}]."
                )
            lname = str(entry["logical_name"])
            dsha = _validate_sha256_str(entry["sha256"], label=label, key_desc=lname)
            expected_logical.append((lname, dsha))
        expected_logical.sort()

        if include_dirs is not None:
            eff_incs = [Path(d).resolve() for d in include_dirs]
        else:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
            raw_incs = prov.get("include_dirs") if "include_dirs" in prov else manifest.get("include_dirs", [])
            eff_incs = [Path(d).resolve() for d in (raw_incs or ())]

        if lib_dirs is not None:
            eff_libs = [Path(d).resolve() for d in lib_dirs]
        else:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
            raw_libs = prov.get("lib_dirs") if "lib_dirs" in prov else manifest.get("lib_dirs", [])
            eff_libs = [Path(d).resolve() for d in (raw_libs or ())]

        if lib_exts is not None:
            eff_lexts = [str(e) for e in lib_exts]
        else:
            prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
            raw_lexts = prov.get("lib_exts") if "lib_exts" in prov else manifest.get("lib_exts", [])
            eff_lexts = [str(e) for e in (raw_lexts or ())]

        from rtljet.toolchain import find_verilator

        verilator_exe = find_verilator()
        if not verilator_exe:
            raise ValueError(
                f"{label} Provenance dependency verification requires 'verilator' in PATH or managed toolchain to run live "
                "pre-build dependency discovery (verilator -E) and detect header shadowing."
            )
        pre_defs, pre_flags = _derive_prebuild_dep_args(manifest)
        from rtljet.repro.verilator import effective_verilator_include_dirs

        verilator_incs = effective_verilator_include_dirs(recipe, effective_sources, eff_incs)
        try:
            live_deps = extract_verilator_prebuild_deps(
                effective_sources,
                include_dirs=verilator_incs,
                defines=pre_defs,
                lib_dirs=eff_libs,
                lib_exts=eff_lexts,
                top=str(manifest.get("module") or "") or None,
                extra_flags=pre_flags,
                verilator_exe=verilator_exe,
            )
        except Exception as exc:
            raise ValueError(
                f"{label} pre-build dependency resolution failed during provenance verification: {exc}"
            ) from exc
        rec_params_raw = recipe.get("params") if isinstance(recipe, Mapping) else None
        rec_params_map = (
            {str(k): str(v) for k, v in rec_params_raw.items()}
            if isinstance(rec_params_raw, Mapping)
            else {}
        )
        live_dep_paths = [dep_p for dep_p, _ in live_deps]
        live_readmem = discover_readmem_deps(
            live_dep_paths,
            params=rec_params_map,
            defines=pre_defs,
            search_dirs=eff_incs,
            cwd=Path.cwd(),
            strict=True,
            top=str(manifest.get("module") or "") or None,
        )
        seen_live = {dep_p.resolve() for dep_p, _ in live_deps}
        for rm_p in live_readmem:
            if rm_p.resolve() not in seen_live and rm_p.is_file():
                seen_live.add(rm_p.resolve())
                live_deps.append((rm_p.resolve(), hashlib.sha256(rm_p.read_bytes()).hexdigest()))
        actual_logical = sorted(
            (compute_logical_dep_name(dep_p, effective_sources, eff_incs, lib_dirs=eff_libs), dep_sha)
            for dep_p, dep_sha in live_deps
        )
        if actual_logical != expected_logical:
            raise ValueError(
                f"{label} resolved RTL dependency graph has changed since compilation "
                f"(header modified, missing, symlink target changed, or shadowed by a higher-priority include). "
                f"Expected {len(expected_logical)} dep(s), resolved {len(actual_logical)} dep(s)."
            )
    elif recorded:
        # Legacy manifest without effective_recipe.resolved_deps: verify remaining recorded header paths
        for rec_path, raw_exp in recorded.items():
            if rec_path in checked_recorded_keys:
                continue
            expected_str = _validate_sha256_str(raw_exp, label=label, key_desc=rec_path)
            rp = Path(rec_path)
            if not rp.is_file():
                raise ValueError(
                    f"{label} source/header file '{rec_path}' recorded in manifest source_hashes is missing."
                )
            actual = hashlib.sha256(rp.read_bytes()).hexdigest()
            if actual != expected_str:
                raise ValueError(
                    f"{label} source/header file '{rec_path}' has been modified since compilation "
                    f"(manifest sha256={expected_str[:16]}..., disk sha256={actual[:16]}...)."
                )
    return True


def export_gpu_tape(
    manifest_path: str | Path,
    *,
    instance_id: int,
    seed: int,
    cycles: int,
    tape_out: str | Path,
    expected_fail: dict | None = None,
    expected_cov_bin: int | None = None,
    expected_cov_cycle: int | None = None,
    expected_artifact_hash: str | None = None,
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    device_id: int = 0,
) -> TapeHeader:
    """Single-workgroup GPU replay reusing the compiled .ptx/.cubin, self-checking failure, and writing .tape."""
    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("kernel_abi") != "verify_v2":
        raise ValueError(
            f"export_gpu_tape requires 'verify_v2' manifest, got {manifest.get('kernel_abi')!r}"
        )
    mode = str(manifest.get("mode", ""))
    validate_backend_features(mode, ("tape_repro",))
    if mode in ("bitsliced", "warp-kway") and int(manifest.get("tape_capture_rev", 1)) < 2:
        raise ValueError(
            f"Compiled '{mode}' artifact predates current tape capture (tape_capture_rev < 2); "
            "recompile the Bench to export .tape."
        )

    art = manifest["artifacts"]
    kernel_path = Path(art["cubin"]) if art.get("cubin") else Path(art["ptx"])
    if not kernel_path.is_file():
        raise FileNotFoundError(f"Compiled GPU artifact not found: {kernel_path}")

    ptx_bytes = kernel_path.read_bytes()
    mem_init_bytes = int(manifest.get("mem_init_bytes", 0))
    raw_mem_init_file = manifest.get("mem_init_file")
    mem_init_sha256 = str(manifest.get("mem_init_sha256", "") or "")
    if mem_init_bytes > 0:
        init_p_chk = Path(raw_mem_init_file) if raw_mem_init_file else None
        if init_p_chk is None or not init_p_chk.is_file():
            raise FileNotFoundError(
                f"Manifest references missing $mem_v2 init template file: {raw_mem_init_file}"
            )
        init_blob_chk = init_p_chk.read_bytes()
        if len(init_blob_chk) != mem_init_bytes:
            raise ValueError(
                f"$mem_v2 init template size mismatch: expected {mem_init_bytes} B, got {len(init_blob_chk)} B"
            )
        actual_init_sha = hashlib.sha256(init_blob_chk).hexdigest()
        if mem_init_sha256 and actual_init_sha != mem_init_sha256:
            raise ValueError(
                f"$mem_v2 init template SHA-256 mismatch: expected {mem_init_sha256}, got {actual_init_sha}"
            )
        actual_hash = hashlib.sha256(
            ptx_bytes + b"|mem_init:" + actual_init_sha.encode("ascii")
        ).hexdigest()[:16]
    else:
        actual_hash = hashlib.sha256(ptx_bytes).hexdigest()[:16]
    manifest_hash = manifest.get("artifact_hash")
    if not manifest_hash or actual_hash != manifest_hash:
        raise RuntimeError(
            f"GPU artifact hash mismatch: manifest expects {manifest_hash!r}, "
            f"but '{kernel_path}' has {actual_hash!r}"
        )
    if expected_fail is not None and "artifact_hash" in expected_fail:
        if expected_fail["artifact_hash"] != actual_hash:
            raise RuntimeError(
                f"GPU artifact hash mismatch vs FailRecord: recorded {expected_fail['artifact_hash']!r}, "
                f"but '{kernel_path}' has {actual_hash!r}"
            )
    if expected_artifact_hash is not None and expected_artifact_hash != actual_hash:
        raise RuntimeError(
            f"GPU artifact hash mismatch vs expected witness/record: recorded {expected_artifact_hash!r}, "
            f"but '{kernel_path}' has {actual_hash!r}"
        )

    kname = manifest["kernel_name"]
    block_size = int(manifest["block_size"])
    reset_cycles = int(manifest["reset_cycles"])
    max_fail_limbs = int(manifest["max_fail_limbs"])
    raw_cov_bins = int(manifest.get("total_cov_bins", 0))
    has_witness_layout = ("witness_u32_offset" in manifest) and ("cov_u32_count" in manifest)
    if expected_cov_bin is not None:
        if not has_witness_layout:
            raise ValueError(
                "Manifest lacks witness layout fields ('witness_u32_offset'/'cov_u32_count'); "
                "recompile the Bench to verify coverage witnesses."
            )
        if expected_cov_bin < 0 or expected_cov_bin >= raw_cov_bins:
            raise ValueError(
                f"expected_cov_bin={expected_cov_bin} out of range [0, {raw_cov_bins})"
            )
    wit_base_u32 = int(
        manifest.get("witness_u32_offset", (raw_cov_bins + 1) & ~1 if raw_cov_bins > 0 else 0)
    )
    cov_u32_count = int(
        manifest.get("cov_u32_count", (wit_base_u32 + 2 * raw_cov_bins) if raw_cov_bins > 0 else 0)
    )
    if raw_cov_bins > 0:
        if wit_base_u32 < raw_cov_bins or (wit_base_u32 & 1) != 0:
            raise ValueError(
                f"Invalid manifest witness_u32_offset={wit_base_u32} for total_cov_bins={raw_cov_bins}"
            )
        if cov_u32_count < wit_base_u32 + 2 * raw_cov_bins:
            raise ValueError(
                f"Invalid manifest cov_u32_count={cov_u32_count} < {wit_base_u32 + 2 * raw_cov_bins}"
            )
    n_cov = max(1, cov_u32_count)
    raw_schema = manifest["tape_schema"]
    port_schema = tuple(
        TapePortSchema(name=e["name"], width=int(e["width"]), limbs=int(e["limbs"]))
        for e in raw_schema
    )
    words_per_cycle = sum(p.limbs for p in port_schema)
    if cycles < 0:
        raise ValueError(f"export_gpu_tape requires cycles >= 0, got {cycles}")
    total_cycles = cycles + reset_cycles
    if total_cycles <= 0:
        raise ValueError(
            f"export_gpu_tape requires total_cycles (cycles + reset_cycles) > 0, got {total_cycles}"
        )
    if instance_id < 0:
        raise ValueError(f"export_gpu_tape requires instance_id >= 0, got {instance_id}")
    tape_u32_count = max(1, total_cycles * words_per_cycle)
    fail_u32_count = FAIL_HEADER_U32 + 2 * max_fail_limbs
    if mode == "bitsliced":
        inst_offset = (instance_id // 32) * 32
        max_launched_inst = inst_offset + block_size * 32
        d_sig_count = 32
        sig_read_idx = instance_id - inst_offset
    elif mode == "warp-kway":
        kway = max(1, int(manifest.get("kway", 2)))
        inst_per_blk = max(1, block_size // kway)
        inst_offset = instance_id
        max_launched_inst = inst_offset + inst_per_blk
        d_sig_count = inst_per_blk
        sig_read_idx = 0
    else:
        inst_offset = instance_id
        max_launched_inst = inst_offset + block_size
        d_sig_count = 1
        sig_read_idx = 0
    if max_launched_inst > 0xFFFFFFFF:
        raise ValueError(
            f"export_gpu_tape instance_id={instance_id} overflows 32-bit GPU instance index span "
            f"(max_launched_inst={max_launched_inst})"
        )

    gmem_mem_bytes_per_inst = int(manifest.get("gmem_mem_bytes_per_inst", 0))
    with CudaContext(device_id=device_id) as ctx:
        mod = ctx.load_module(kernel_path)
        assert isinstance(mod, ctypes.c_void_p)
        try:
            fn = ctx.get_function(mod, kname)
            d_sig = ctypes.c_uint64(0)
            d_fail = ctypes.c_uint64(0)
            d_cov = ctypes.c_uint64(0)
            d_tape = ctypes.c_uint64(0)
            d_thresh = ctypes.c_uint64(0)
            d_metrics = ctypes.c_uint64(0)
            d_gmem = ctypes.c_uint64(0)
            d_mem_init = ctypes.c_uint64(0)
            try:
                d_sig = ctx.alloc_u32(d_sig_count)
                d_fail = ctx.alloc_u32(fail_u32_count)
                d_cov = ctx.alloc_u32(n_cov)
                tape_tail_ver = int(manifest.get("tape_tail_meta_version", 0))
                has_tape_tail = tape_tail_ver >= 1
                d_tape_alloc = (total_cycles * words_per_cycle + 1) if has_tape_tail else tape_u32_count
                d_tape = ctx.alloc_u32(d_tape_alloc)
                from rtljet.verify.ir import pack_runtime_params

                rp_layout = manifest.get("runtime_param_layout") or ()
                total_rp = int(manifest.get("total_runtime_params_u32", 0))
                flat_rp, _ = pack_runtime_params(rp_layout, runtime_params, total_u32=total_rp)
                n_thresh = max(1, total_rp)
                d_thresh = ctx.alloc_u32(n_thresh)
                n_metrics = max(1, int(manifest.get("total_metric_u32", 0)))
                d_metrics = ctx.alloc_u64(n_metrics)
                ctx.zero_u32(d_sig, d_sig_count)
                ctx.zero_u32(d_fail, fail_u32_count)
                if cov_u32_count > 0:
                    if wit_base_u32 > 0:
                        ctx.zero_u32(d_cov, wit_base_u32)
                    wit_words = 2 * raw_cov_bins
                    if wit_words > 0:
                        ctx.fill_u32(ctypes.c_uint64(d_cov.value + wit_base_u32 * 4), wit_words, 0xFFFFFFFF)
                    tail_off = wit_base_u32 + wit_words
                    tail_words = cov_u32_count - tail_off
                    if tail_words > 0:
                        ctx.zero_u32(ctypes.c_uint64(d_cov.value + tail_off * 4), tail_words)
                else:
                    ctx.zero_u32(d_cov, n_cov)
                ctx.zero_u32(d_tape, d_tape_alloc)
                ctx.zero_u32(d_thresh, n_thresh)
                if flat_rp:
                    ctx.htod_u32(d_thresh, flat_rp)
                ctx.zero_u64(d_metrics, n_metrics)

                a0 = ctypes.c_uint32(instance_id + 1)
                a1 = ctypes.c_uint32(cycles)
                a2 = ctypes.c_uint32(seed & 0xFFFFFFFF)
                a3 = ctypes.c_uint64(d_sig.value)
                a4 = ctypes.c_uint64(d_fail.value)
                a5 = ctypes.c_uint64(d_cov.value)
                a6 = ctypes.c_uint32(inst_offset)  # %inst_offset
                a7 = ctypes.c_uint32(instance_id)  # %tape_inst_id
                a8 = ctypes.c_uint64(d_tape.value)  # %tape_out
                a9 = ctypes.c_uint64(d_thresh.value)
                a10 = ctypes.c_uint64(d_metrics.value)  # %metric_counts
                arg_list = [
                    ctypes.addressof(a0),
                    ctypes.addressof(a1),
                    ctypes.addressof(a2),
                    ctypes.addressof(a3),
                    ctypes.addressof(a4),
                    ctypes.addressof(a5),
                    ctypes.addressof(a6),
                    ctypes.addressof(a7),
                    ctypes.addressof(a8),
                    ctypes.addressof(a9),
                    ctypes.addressof(a10),
                ]
                if gmem_mem_bytes_per_inst > 0:
                    total_gmem_bytes = block_size * gmem_mem_bytes_per_inst
                    check_vram_budget(
                        ctx,
                        total_gmem_bytes,
                        bytes_per_inst=gmem_mem_bytes_per_inst,
                        instances=1,
                        block_size=block_size,
                    )
                    d_gmem = ctx.alloc_bytes(total_gmem_bytes)
                    ctx.zero_bytes(d_gmem, total_gmem_bytes)
                    a11 = ctypes.c_uint64(d_gmem.value)
                    arg_list.append(ctypes.addressof(a11))
                if mem_init_bytes > 0:
                    init_p = Path(raw_mem_init_file) if raw_mem_init_file else None
                    if init_p is None or not init_p.is_file():
                        raise FileNotFoundError(
                            f"Manifest references missing $mem_v2 init template file: {raw_mem_init_file}"
                        )
                    init_blob = init_p.read_bytes()
                    if len(init_blob) != mem_init_bytes:
                        raise ValueError(
                            f"$mem_v2 init template size mismatch: expected {mem_init_bytes} B, got {len(init_blob)} B"
                        )
                    if mem_init_sha256:
                        actual_sha = hashlib.sha256(init_blob).hexdigest()
                        if actual_sha != mem_init_sha256:
                            raise ValueError(
                                f"$mem_v2 init template SHA-256 mismatch: expected {mem_init_sha256}, got {actual_sha}"
                            )
                    d_mem_init = ctx.alloc_bytes(mem_init_bytes)
                    ctx.htod_bytes(d_mem_init, init_blob)
                    a12 = ctypes.c_uint64(d_mem_init.value)
                    arg_list.append(ctypes.addressof(a12))
                arg_ptrs = tuple(arg_list)
                # Single workgroup launch!
                ctx.launch_and_time(fn, 1, block_size, arg_ptrs)

                gpu_sig = ctx.dtoh_u32(d_sig, d_sig_count)[sig_read_idx]
                fail_host = ctx.dtoh_u32(d_fail, fail_u32_count)
                cov_host = (
                    ctx.dtoh_u32(d_cov, cov_u32_count)
                    if expected_cov_bin is not None
                    else []
                )
                if has_tape_tail:
                    raw_tape = ctx.dtoh_u32(d_tape, total_cycles * words_per_cycle + 1)
                    tape_words = raw_tape[: total_cycles * words_per_cycle]
                    effective_active_cycles: int | None = int(raw_tape[total_cycles * words_per_cycle])
                else:
                    tape_words = (
                        ctx.dtoh_u32(d_tape, total_cycles * words_per_cycle)
                        if words_per_cycle > 0
                        else []
                    )
                    effective_active_cycles = None
            finally:
                for buf in (d_mem_init, d_gmem, d_metrics, d_thresh, d_tape, d_cov, d_fail, d_sig):
                    if buf.value:
                        try:
                            ctx.free(buf)
                        except Exception:
                            pass
        finally:
            ctx.unload_module(mod)

    # Self-check invariant: replay MUST reproduce the exact same failure!
    if expected_fail is not None:
        if fail_host[0] == 0:
            raise RuntimeError(
                f"GPU replay self-check failed: expected failure at instance={instance_id} "
                f"cycle={expected_fail['fail_cycle']} checker={expected_fail['checker_id']}, "
                "but replay passed with 0 failures"
            )
        rep_inst = fail_host[2]
        rep_cyc = fail_host[3]
        rep_cid = fail_host[4]
        rep_sub = fail_host[5]
        raw_specs = manifest.get("checker_payload_specs", {})
        spec_entry = raw_specs.get(str(rep_cid)) if isinstance(raw_specs, dict) else None
        pspec = (
            (bool(spec_entry[0]), bool(spec_entry[1]), int(spec_entry[2]))
            if isinstance(spec_entry, (list, tuple)) and len(spec_entry) == 3
            else None
        )
        rep_act, rep_exp = decode_fail_payload(
            fail_host[FAIL_HEADER_U32 : FAIL_HEADER_U32 + max_fail_limbs],
            fail_host[FAIL_HEADER_U32 + max_fail_limbs : FAIL_HEADER_U32 + 2 * max_fail_limbs],
            pspec,
            rep_sub,
        )
        mismatches: list[str] = []
        if rep_inst != expected_fail["instance_id"]:
            mismatches.append(f"instance_id {rep_inst} != {expected_fail['instance_id']}")
        if rep_cyc != expected_fail["fail_cycle"]:
            mismatches.append(f"fail_cycle {rep_cyc} != {expected_fail['fail_cycle']}")
        if rep_cid != expected_fail["checker_id"]:
            mismatches.append(f"checker_id {rep_cid} != {expected_fail['checker_id']}")
        if "subcode" in expected_fail and rep_sub != expected_fail["subcode"]:
            mismatches.append(f"subcode {rep_sub} != {expected_fail['subcode']}")
        if rep_act != expected_fail["actual"]:
            mismatches.append(f"actual 0x{rep_act:x} != 0x{expected_fail['actual']:x}")
        if rep_exp != expected_fail["expected"]:
            mismatches.append(f"expected 0x{rep_exp:x} != 0x{expected_fail['expected']:x}")
        if mismatches:
            raise RuntimeError(
                "GPU replay self-check failed (refusing to emit misleading waveform): "
                + ", ".join(mismatches)
            )

    if expected_cov_bin is not None:
        hit_count = int(cov_host[expected_cov_bin])
        if hit_count == 0:
            raise RuntimeError(
                f"GPU replay coverage witness check failed: expected coverage bin {expected_cov_bin} "
                f"to hit for instance={instance_id} seed={seed} cycles={cycles}, but hit_count=0"
            )
        w_off = wit_base_u32 + 2 * expected_cov_bin
        w_inst = int(cov_host[w_off])
        w_cyc = int(cov_host[w_off + 1])
        if w_inst == 0xFFFFFFFF and w_cyc == 0xFFFFFFFF:
            raise RuntimeError(
                f"GPU replay coverage witness check failed: witness slot for bin {expected_cov_bin} "
                f"remained unset for instance={instance_id} seed={seed}"
            )
        if w_inst != instance_id:
            raise RuntimeError(
                f"GPU replay coverage witness check failed: bin {expected_cov_bin} hit on "
                f"instance={w_inst} != expected instance={instance_id}"
            )
        if expected_cov_cycle is not None and w_cyc != expected_cov_cycle:
            raise RuntimeError(
                f"GPU replay coverage witness check failed: bin {expected_cov_bin} first hit at "
                f"cycle={w_cyc} != expected cycle={expected_cov_cycle}"
            )

    header = TapeHeader(
        artifact_hash=actual_hash,
        module=manifest["module"],
        mode=manifest["mode"],
        seed=seed,
        instance_id=instance_id,
        cycles=cycles,
        reset_cycles=reset_cycles,
        total_cycles=total_cycles,
        clock_port=manifest.get("clock_port"),
        words_per_cycle=words_per_cycle,
        port_schema=port_schema,
        gpu_sig=gpu_sig,
        version=TAPE_VERSION,
        init_policy="random_init" if manifest.get("random_init") else "zero",
        init_plan_hash=_unreset_dffs_fingerprint(manifest),
        effective_active_cycles=effective_active_cycles,
        clock_aliases=tuple(sorted(normalize_clock_aliases(manifest.get("clock_aliases")).items())),
        reset_aliases=tuple(sorted(normalize_reset_aliases(manifest.get("reset_aliases")).items())),
        clocks=tuple((k, d, ph) for k, (d, ph) in sorted(normalize_clocks(manifest.get("clocks")).items())),
    )
    write_tape(tape_out, header, tape_words)
    return header


def _emit_verilator_window_port_json_lines(ports: Sequence[tuple[str, int]]) -> list[str]:
    """Emit C++ lines formatting each port as `"name": "0x..."` (supports <=64b scalar and >64b VlWide)."""
    lines: list[str] = []
    for pname, width in ports:
        if width <= 64:
            mask_hex = f"0x{((1 << width) - 1):x}ULL"
            lines.append(
                f'        std::fprintf(wfp, ", \\"{pname}\\": \\"0x%llx\\"", '
                f'(unsigned long long)(static_cast<uint64_t>(dut->{pname}) & {mask_hex}));'
            )
        else:
            n_limbs = (width + 31) // 32
            top_bits = width - (n_limbs - 1) * 32
            top_mask = (1 << top_bits) - 1
            lines.append(f'        std::fprintf(wfp, ", \\"{pname}\\": \\"0x");')
            lines.append(
                f'        {{ bool _started = false; '
                f'uint32_t _top = static_cast<uint32_t>(dut->{pname}[{n_limbs - 1}]) & 0x{top_mask:x}u; '
                f'if (_top != 0u) {{ std::fprintf(wfp, "%x", _top); _started = true; }}'
            )
            for li in range(n_limbs - 2, -1, -1):
                lines.append(
                    f'          uint32_t _l{li} = static_cast<uint32_t>(dut->{pname}[{li}]); '
                    f'if (_started) std::fprintf(wfp, "%08x", _l{li}); '
                    f'else if (_l{li} != 0u) {{ std::fprintf(wfp, "%x", _l{li}); _started = true; }}'
                )
            lines.append('          if (!_started) std::fprintf(wfp, "0"); std::fprintf(wfp, "\\""); }')
    return lines


def _generate_dumb_tape_verilator_cpp(
    manifest: dict,
    header: TapeHeader,
    *,
    trace_fmt: str | None,
    enable_window: bool = False,
) -> str:
    """Generate a pure dumb Verilator pin-tape replayer (ZERO stimulus/channel logic)."""
    top = validate_top_identifier(str(header.module))
    clk = header.clock_port
    clocks = normalize_clocks(manifest.get("clocks")) or normalize_clocks(header.clocks)
    clock_aliases = normalize_clock_aliases(manifest.get("clock_aliases")) or normalize_clock_aliases(header.clock_aliases)
    all_clks = [
        validate_cpp_identifier(c, kind="clock port")
        for c in all_clock_ports_from_manifest(clk, clock_aliases, clocks)
    ]
    reset_aliases = normalize_reset_aliases(manifest.get("reset_aliases")) or normalize_reset_aliases(header.reset_aliases)
    for alias, prim in reset_aliases.items():
        validate_cpp_identifier(alias, kind="reset alias")
        validate_cpp_identifier(prim, kind="reset port")
    outputs = manifest.get("outputs", [])
    for p in header.port_schema:
        validate_cpp_identifier(p.name, kind="input port")
    for p in outputs:
        validate_cpp_identifier(str(p["name"]), kind="output port")

    rst_port = manifest.get("reset_port")
    rst_low = bool(manifest.get("reset_active_low", False))
    all_rsts = [
        validate_cpp_identifier(r, kind="reset port")
        for r in all_reset_ports_from_manifest(rst_port, reset_aliases)
    ]
    rst_prime_lines = emit_verilator_reset_prime_lines(all_clks, all_rsts, rst_low, indent="  ")

    drive_lines, _ = emit_verilator_tape_drive_lines(
        header.port_schema, row_var="row", reset_aliases=reset_aliases
    )

    target_mode = str(manifest.get("mode", header.mode))
    if target_mode == "cpu":
        target_mode = "word"
    obs_lines, sig_init_expr = emit_verilator_obs_sig_lines(target_mode, outputs)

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

    trace_open = (
        f"""  if (wave_path && wave_path[0] != '\\0') {{
    Verilated::traceEverOn(true);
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

    public_unreset = resolve_injectable_unreset_dffs(manifest)
    root_inc = f'#include "V{top}___024root.h"' if public_unreset else ""
    philox_inc = PHILOX_CPP_HELPER if public_unreset else ""
    rinit_lines = emit_random_init_verilator_lines(
        public_unreset,
        top=top,
        seed_expr="base_seed",
        inst_expr="inst_id",
    )

    if not enable_window:
        return f"""#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "V{top}.h"
{root_inc}
#include "verilated.h"
{trace_inc}

{philox_inc}

{SIG_MIX_CPP_HELPER}

int main(int argc, char** argv) {{
  Verilated::commandArgs(argc, argv);
  if (argc < 7) {{
    std::fprintf(stderr, "Usage: %s <tape_path> <total_cycles> <reset_cycles> <wpc> <seed> <inst_id> [wave_path]\\n", argv[0]);
    return 1;
  }}
  const char* tape_path = argv[1];
  const uint32_t total_cycles = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
  const uint32_t reset_cycles = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
  const uint32_t wpc = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
  const uint32_t base_seed = static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 10));
  const uint32_t inst_id = static_cast<uint32_t>(std::strtoul(argv[6], nullptr, 10));
  const char* wave_path = (argc >= 8) ? argv[7] : "";
  const uint32_t default_eff = (total_cycles > reset_cycles) ? (total_cycles - reset_cycles) : 0u;
  const uint32_t eff_active_cycles = (argc >= 9) ? static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)) : default_eff;
  const char* result_path = (argc >= 10) ? argv[9] : "";
  (void)base_seed;
  (void)inst_id;

  FILE* fp = std::fopen(tape_path, "rb");
  if (!fp) {{
    std::fprintf(stderr, "Failed to open tape: %s\\n", tape_path);
    return 2;
  }}
  char magic[8];
  uint32_t ver = 0, hdr_len = 0;
  if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "RTLJTAPE", 8) != 0 ||
      std::fread(&ver, 4, 1, fp) != 1 || std::fread(&hdr_len, 4, 1, fp) != 1 ||
      (ver != 1u && ver != 2u)) {{
    std::fprintf(stderr, "Invalid tape header\\n");
    std::fclose(fp);
    return 3;
  }}
  if (std::fseek(fp, static_cast<long>(hdr_len), SEEK_CUR) != 0) {{
    std::fclose(fp);
    return 4;
  }}
  std::vector<uint32_t> body(static_cast<size_t>(total_cycles) * wpc);
  if (!body.empty() && std::fread(body.data(), 4, body.size(), fp) != body.size()) {{
    std::fprintf(stderr, "Truncated tape body\\n");
    std::fclose(fp);
    return 5;
  }}
  std::fclose(fp);

  V{top}* dut = new V{top};
{chr(10).join(rinit_lines)}
{trace_decl}
{trace_open}
{rst_prime_lines}  uint32_t sig = {sig_init_expr};
  for (uint32_t cyc = 0; cyc < total_cycles; ++cyc) {{
    const uint32_t* row = body.empty() ? nullptr : &body[static_cast<size_t>(cyc) * wpc];
    bool is_active = (cyc >= reset_cycles) && ((cyc - reset_cycles) < eff_active_cycles);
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
  }}
{trace_close}
  delete dut;
  if (result_path && result_path[0] != '\\0') {{
    FILE* rfp = std::fopen(result_path, "w");
    if (!rfp) {{
      std::fprintf(stderr, "Failed to open result channel: %s\\n", result_path);
      return 6;
    }}
    if (std::fprintf(rfp, "%08x\\n", sig) < 0 || std::fclose(rfp) != 0) {{
      return 7;
    }}
  }} else {{
    std::printf("%08x\\n", sig);
  }}
  return 0;
}}
"""

    win_ports: list[tuple[str, int]] = [(p.name, int(p.width)) for p in header.port_schema]
    seen_win_ports = {p[0] for p in win_ports}
    for op in outputs:
        oname = str(op["name"])
        if oname not in seen_win_ports:
            win_ports.append((oname, int(op["width"])))
            seen_win_ports.add(oname)
    win_port_lines = _emit_verilator_window_port_json_lines(win_ports)

    return f"""#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "V{top}.h"
{root_inc}
#include "verilated.h"
{trace_inc}

{philox_inc}

{SIG_MIX_CPP_HELPER}

int main(int argc, char** argv) {{
  Verilated::commandArgs(argc, argv);
  if (argc < 7) {{
    std::fprintf(stderr, "Usage: %s <tape_path> <total_cycles> <reset_cycles> <wpc> <seed> <inst_id> [wave_path] [eff_active_cycles] [result_path] [window_json] [window_k] [window_end_cyc]\\n", argv[0]);
    return 1;
  }}
  const char* tape_path = argv[1];
  const uint32_t total_cycles = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
  const uint32_t reset_cycles = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
  const uint32_t wpc = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
  const uint32_t base_seed = static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 10));
  const uint32_t inst_id = static_cast<uint32_t>(std::strtoul(argv[6], nullptr, 10));
  const char* wave_path = (argc >= 8) ? argv[7] : "";
  const uint32_t default_eff = (total_cycles > reset_cycles) ? (total_cycles - reset_cycles) : 0u;
  const uint32_t eff_active_cycles = (argc >= 9) ? static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)) : default_eff;
  const char* result_path = (argc >= 10) ? argv[9] : "";
  const char* window_path = (argc >= 11) ? argv[10] : "";
  const uint32_t window_k = (argc >= 12) ? static_cast<uint32_t>(std::strtoul(argv[11], nullptr, 10)) : 0u;
  const long window_end_arg = (argc >= 13) ? std::strtol(argv[12], nullptr, 10) : -1L;
  (void)base_seed;
  (void)inst_id;

  FILE* fp = std::fopen(tape_path, "rb");
  if (!fp) {{
    std::fprintf(stderr, "Failed to open tape: %s\\n", tape_path);
    return 2;
  }}
  char magic[8];
  uint32_t ver = 0, hdr_len = 0;
  if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "RTLJTAPE", 8) != 0 ||
      std::fread(&ver, 4, 1, fp) != 1 || std::fread(&hdr_len, 4, 1, fp) != 1 ||
      (ver != 1u && ver != 2u)) {{
    std::fprintf(stderr, "Invalid tape header\\n");
    std::fclose(fp);
    return 3;
  }}
  if (std::fseek(fp, static_cast<long>(hdr_len), SEEK_CUR) != 0) {{
    std::fclose(fp);
    return 4;
  }}
  std::vector<uint32_t> body(static_cast<size_t>(total_cycles) * wpc);
  if (!body.empty() && std::fread(body.data(), 4, body.size(), fp) != body.size()) {{
    std::fprintf(stderr, "Truncated tape body\\n");
    std::fclose(fp);
    return 5;
  }}
  std::fclose(fp);

  FILE* wfp = nullptr;
  bool win_enabled = (window_path && window_path[0] != '\\0');
  bool win_any_row = false;
  uint32_t win_start = 0u;
  uint32_t win_end = 0u;
  bool win_active_range = false;
  if (win_enabled) {{
    wfp = std::fopen(window_path, "w");
    if (!wfp) {{
      std::fprintf(stderr, "Failed to open window json: %s\\n", window_path);
      return 8;
    }}
    std::fprintf(wfp, "[");
    if (eff_active_cycles > 0u && window_k > 0u) {{
      uint32_t max_act = eff_active_cycles - 1u;
      win_end = (window_end_arg >= 0L && static_cast<uint64_t>(window_end_arg) <= max_act)
                    ? static_cast<uint32_t>(window_end_arg)
                    : max_act;
      win_start = (win_end + 1u > window_k) ? (win_end + 1u - window_k) : 0u;
      win_active_range = true;
    }}
  }}

  V{top}* dut = new V{top};
{chr(10).join(rinit_lines)}
{trace_decl}
{trace_open}
{rst_prime_lines}  uint32_t sig = {sig_init_expr};
  for (uint32_t cyc = 0; cyc < total_cycles; ++cyc) {{
    const uint32_t* row = body.empty() ? nullptr : &body[static_cast<size_t>(cyc) * wpc];
    bool is_active = (cyc >= reset_cycles) && ((cyc - reset_cycles) < eff_active_cycles);
{clk_lo}
{chr(10).join(drive_lines)}
    dut->eval();
    if (is_active) {{
{chr(10).join(obs_lines)}
      if (wfp && win_active_range) {{
        uint32_t active_cyc = cyc - reset_cycles;
        if (active_cyc >= win_start && active_cyc <= win_end) {{
          std::fprintf(wfp, "%s{{\\"cycle\\": %u", win_any_row ? ", " : "", active_cyc);
{chr(10).join(win_port_lines)}
          std::fprintf(wfp, "}}");
          win_any_row = true;
        }}
      }}
    }}
{trace_dump0}
{clk_hi}
    dut->eval();
{trace_dump1}{clk_post_lo}
  }}
{trace_close}
  delete dut;
  if (wfp) {{
    if (std::fprintf(wfp, "]\\n") < 0 || std::fclose(wfp) != 0) {{
      return 9;
    }}
  }}
  if (result_path && result_path[0] != '\\0') {{
    FILE* rfp = std::fopen(result_path, "w");
    if (!rfp) {{
      std::fprintf(stderr, "Failed to open result channel: %s\\n", result_path);
      return 6;
    }}
    if (std::fprintf(rfp, "%08x\\n", sig) < 0 || std::fclose(rfp) != 0) {{
      return 7;
    }}
  }} else {{
    std::printf("%08x\\n", sig);
  }}
  return 0;
}}
"""


def replay_tape_verilator(
    manifest_path: str | Path,
    tape_path: str | Path,
    *,
    waveform_out: str | Path | None = None,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    cross_build: bool = False,
    window_out: str | Path | None = None,
    window_cycles: int = 6,
    window_end_cycle: int | None = None,
) -> tuple[int, Path | None]:
    """Run the dumb Verilator pin-tape replayer on a .tape file (v1 or v2) and return (verilator_sig, waveform_path)."""
    from rtljet.toolchain import find_verilator

    verilator = find_verilator()
    if not verilator:
        raise FileNotFoundError("verilator not found in PATH or managed toolchain")

    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    resolve_injectable_unreset_dffs(manifest)
    tpath = Path(tape_path).resolve()
    header, _ = read_tape(tpath)
    if header.mode != "cpu":
        validate_backend_features(header.mode, ("tape_repro",))

    if header.module != manifest.get("module"):
        raise ValueError(
            f"Tape module '{header.module}' does not match manifest module '{manifest.get('module')}'"
        )
    manifest_clocks = normalize_clocks(manifest.get("clocks"))
    tape_clocks = normalize_clocks(header.clocks)
    if tape_clocks != manifest_clocks:
        raise ValueError(
            f"Tape clocks {tape_clocks!r} do not match manifest {manifest_clocks!r}"
        )
    if not manifest_clocks and header.clock_port != manifest.get("clock_port"):
        raise ValueError(
            f"Tape clock_port '{header.clock_port}' does not match manifest '{manifest.get('clock_port')}'"
        )
    manifest_aliases = normalize_clock_aliases(manifest.get("clock_aliases"))
    tape_aliases = normalize_clock_aliases(header.clock_aliases)
    if tape_aliases != manifest_aliases:
        raise ValueError(
            f"Tape clock_aliases {tape_aliases!r} does not match manifest {manifest_aliases!r}"
        )
    manifest_rst_aliases = normalize_reset_aliases(manifest.get("reset_aliases"))
    tape_rst_aliases = normalize_reset_aliases(header.reset_aliases)
    if tape_rst_aliases != manifest_rst_aliases:
        raise ValueError(
            f"Tape reset_aliases {tape_rst_aliases!r} does not match manifest {manifest_rst_aliases!r}"
        )
    if cross_build and header.version < 2:
        raise ValueError(
            "cross_build=True requires .tape v2 (v1 tapes enforce strict artifact/mode parity)"
        )
    if not cross_build:
        if header.mode != manifest.get("mode"):
            raise ValueError(
                f"Tape mode '{header.mode}' does not match manifest mode '{manifest.get('mode')}'"
            )
        manifest_hash = manifest.get("artifact_hash")
        if manifest_hash and header.artifact_hash != manifest_hash:
            raise ValueError(
                f"Tape artifact_hash '{header.artifact_hash}' does not match manifest '{manifest_hash}'"
            )
    else:
        validate_tape_manifest_compat(manifest, header, label="target")

    # Verify provenance BEFORE Verilator build or cache lookup (for both strict and cross_build replay)
    from rtljet.repro.verilator import resolve_manifest_lib_args

    src_list, eff_incdirs, eff_defines, _rtl_prov_ok = resolve_repro_overrides(
        manifest,
        sources=sources,
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        label="manifest",
    )
    eff_libdirs, eff_libexts = resolve_manifest_lib_args(
        manifest,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
    )

    wf_path = Path(waveform_out).resolve() if waveform_out else None
    win_path = Path(window_out).resolve() if window_out else None
    if win_path is not None and (isinstance(window_cycles, bool) or window_cycles < 0):
        raise ValueError(f"window_cycles must be a non-negative integer, got {window_cycles!r}")
    if window_end_cycle is not None and (isinstance(window_end_cycle, bool) or window_end_cycle < 0):
        raise ValueError(f"window_end_cycle must be a non-negative integer or None, got {window_end_cycle!r}")
    trace_fmt: str | None = None
    if wf_path is not None:
        trace_fmt = "fst" if wf_path.suffix.lower() == ".fst" else "vcd"

    with tempfile.TemporaryDirectory(prefix="rtljet_tape_repro_") as td:
        build_dir = Path(td)
        staged_wf = (build_dir / f"staged.{trace_fmt}") if trace_fmt else None
        staged_win = (build_dir / "staged_window.json") if win_path is not None else None
        res_file = build_dir / "tape_sig.txt"
        cpp_src = _generate_dumb_tape_verilator_cpp(
            manifest, header, trace_fmt=trace_fmt, enable_window=(win_path is not None)
        )
        exe_path, _ = _build_cached_verilator_binary(
            verilator_exe=verilator,
            top=header.module,
            cpp_src=cpp_src,
            cpp_filename=f"tb_tape_{header.module}.cpp",
            sources=src_list,
            build_dir=build_dir,
            extra_flags=("--no-assert",),
            include_dirs=eff_incdirs,
            defines=eff_defines,
            lib_dirs=eff_libdirs,
            lib_exts=eff_libexts,
            trace_fmt=trace_fmt,
            public_flat_rw=bool(resolve_injectable_unreset_dffs(manifest)),
            clock_aliases=manifest_aliases,
            reset_aliases=manifest_rst_aliases,
            effective_recipe=manifest.get("effective_recipe"),
            recipe_mode="replay",
        )
        eff_cyc = header.effective_active_cycles if header.effective_active_cycles is not None else header.cycles
        run_cmd = [
            str(exe_path),
            str(tpath),
            str(header.total_cycles),
            str(header.reset_cycles),
            str(header.words_per_cycle),
            str(header.seed & 0xFFFFFFFF),
            str(header.instance_id & 0xFFFFFFFF),
            str(staged_wf) if staged_wf is not None else "",
            str(eff_cyc),
            str(res_file),
        ]
        if staged_win is not None:
            run_cmd.extend([
                str(staged_win),
                str(int(window_cycles)),
                str(int(window_end_cycle)) if window_end_cycle is not None else "-1",
            ])
        rproc = subprocess.run(run_cmd, capture_output=True, text=True)
        if rproc.returncode != 0:
            raise RuntimeError(f"Verilator tape replay failed:\n{rproc.stderr or rproc.stdout}")
        if not res_file.is_file():
            raise RuntimeError(f"Verilator tape replay did not write result channel file: {res_file}")
        sig_lines = [ln.strip() for ln in res_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not sig_lines:
            raise RuntimeError("Verilator tape replay produced empty result channel")
        vsig = int(sig_lines[-1], 16)
        if not cross_build and vsig != header.gpu_sig:
            hint = (
                " (tape gpu_sig=0 indicates a minimized/rewritten tape; pass cross_build=True or replay with the original predicate)"
                if header.gpu_sig == 0
                else ""
            )
            raise RuntimeError(
                f"Verilator tape replay signature mismatch vs GPU (refusing to publish waveform): "
                f"verilator=0x{vsig:08x} != gpu=0x{header.gpu_sig:08x}{hint}"
            )
        if staged_win is not None and win_path is not None:
            if not staged_win.is_file():
                raise RuntimeError(f"Verilator failed to write window JSON to '{staged_win}'")
            raw_win = staged_win.read_text(encoding="utf-8")
            parsed_win = json.loads(raw_win)
            if not isinstance(parsed_win, list):
                raise RuntimeError("Verilator window JSON payload is not a JSON list")
            win_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=win_path.parent, prefix=f".{win_path.name}.", suffix=".tmp")
            os.close(fd)
            tmp_pub = Path(tmp_name)
            try:
                tmp_pub.write_text(raw_win, encoding="utf-8")
                os.replace(tmp_pub, win_path)
            except BaseException:
                tmp_pub.unlink(missing_ok=True)
                raise
        if wf_path is not None and staged_wf is not None:
            if not staged_wf.is_file() or staged_wf.stat().st_size == 0:
                raise RuntimeError(f"Verilator failed to write non-empty waveform to '{staged_wf}'")
            wf_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged_wf), str(wf_path))
    return vsig, wf_path


def reproduce_from_tape(
    manifest_path: str | Path,
    *,
    instance_id: int,
    seed: int,
    fail_cycle: int,
    expected_fail: dict,
    extra_cycles: int = 16,
    waveform_out: str | Path = "fail.vcd",
    tape_out: str | Path | None = None,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    device_id: int = 0,
) -> TapeReproResult:
    """End-to-end GPU single-workgroup .tape export (with mandatory self-check) -> Verilator dumb waveform replay."""
    if not isinstance(expected_fail, dict):
        raise ValueError("reproduce_from_tape requires expected_fail dict for mandatory GPU replay self-check")
    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    resolve_injectable_unreset_dffs(manifest)
    # Verify provenance BEFORE exporting/building!
    _, _, _, rtl_prov_ok = resolve_repro_overrides(
        manifest,
        sources=sources,
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        label="manifest",
    )
    orig_cycles = expected_fail.get("cycles")
    is_horizon_sensitive = (
        expected_fail.get("subcode") == 5
        or bool(manifest.get("stop_on_all_done", False))
    )
    if is_horizon_sensitive and isinstance(orig_cycles, int) and orig_cycles > 0:
        cycles = orig_cycles
    else:
        cycles = fail_cycle + 1 + max(0, extra_cycles)
    wf_path = Path(waveform_out).resolve()
    tpath = Path(tape_out).resolve() if tape_out else wf_path.with_suffix(".tape")

    header = export_gpu_tape(
        manifest_path,
        instance_id=instance_id,
        seed=seed,
        cycles=cycles,
        tape_out=tpath,
        expected_fail=expected_fail,
        runtime_params=runtime_params,
        device_id=device_id,
    )
    vsig, out_wf = replay_tape_verilator(
        manifest_path,
        tpath,
        waveform_out=wf_path,
        sources=sources,
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
    )
    return TapeReproResult(
        module=header.module,
        artifact_hash=header.artifact_hash,
        instance_id=instance_id,
        seed=seed,
        cycles=cycles,
        fail_cycle=fail_cycle,
        tape_path=tpath,
        waveform_path=out_wf,
        gpu_sig=header.gpu_sig,
        verilator_sig=vsig,
        parity_ok=True,
        rtl_provenance_verified=rtl_prov_ok,
    )
