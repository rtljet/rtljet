"""Yosys synthesis driver (native ``read_verilog -sv`` and ``yosys-slang`` ``read_slang``) -> canonical JSON netlist.

Uses unified Tcl script execution (``yosys -q -c <script.tcl>``), versioned
``EffectiveCompileRecipe`` (schema v1), atomic staging-then-replace publishing,
per-tool dependency capture, and AST-based top-level port
signedness recovery for ``read_slang``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rtljet.frontend.filelist import (
    build_resolved_deps_records,
    filter_rtl_deps,
    parse_makefile_deps,
    parse_slang_show_parsed_files,
    validate_define_entry,
    validate_top_identifier,
)

CONCRETE_FRONTENDS = ("yosys", "slang")
VALID_FRONTENDS = ("auto", "yosys", "slang")

# Strict SV-2012+ construct patterns used ONLY when native `read_verilog -sv` fails with a
# syntax/parse error (never triggered by bare `logic` or generic Verilog typos).
_SV2012_CONSTRUCT_RE = re.compile(
    r"\b(?:interface|modport|package|unique\s+case|unique0\s+case|priority\s+case)\b"
    r"|\btypedef\s+(?:struct|enum|union)\b"
    r"|\bstruct\s+packed\b"
    r"|\bimport\s+[A-Za-z_][A-Za-z0-9_]*::",
    re.MULTILINE,
)

_YOSYS_SYNTAX_ERR_RE = re.compile(
    r"(?:syntax error|unexpected\s+TOK_|parser error|unexpected\s+token|ERROR:\s*Parser)",
    re.IGNORECASE,
)

# Broader native-Yosys failure patterns eligible for a one-shot `frontend="auto"` retry via `slang`:
# includes syntax/parser errors and `$readmemh`/`$readmemb` open failures on un-elaborated default params.
_YOSYS_AUTO_FALLBACK_ERR_RE = re.compile(
    r"(?:syntax error|unexpected\s+TOK_|parser error|unexpected\s+token|ERROR:\s*Parser"
    r"|(?:Can\s*not|Cannot|Failed\s+to)\s+open\s+file\b[^\n]*\$readmem[hb])",
    re.IGNORECASE,
)

_ABI_ERR_RE = re.compile(
    r"(?:undefined symbol|symbol lookup error|\bABI\b|version mismatch|incompatible\s+yosys)",
    re.IGNORECASE,
)

# Pre-escaped Tcl command literal (raw `\$_DFF_*` prevents Tcl variable expansion).
# Must NEVER be wrapped in `_tcl_word()`.
_DFFLEGALIZE_TCL_LINE = (
    "yosys dfflegalize "
    r"-cell \$_DFF_P_ x -cell \$_DFFE_PP_ x "
    r"-cell \$_DFF_PN0_ x -cell \$_DFF_PN1_ x -cell \$_DFF_PP0_ x -cell \$_DFF_PP1_ x "
    r"-cell \$_DFFE_PN0P_ x -cell \$_DFFE_PN1P_ x -cell \$_DFFE_PP0P_ x -cell \$_DFFE_PP1P_ x "
    r"-cell \$_SDFF_PN0_ x -cell \$_SDFF_PN1_ x -cell \$_SDFF_PP0_ x -cell \$_SDFF_PP1_ x "
    r"-cell \$_SDFFE_PN0P_ x -cell \$_SDFFE_PN1P_ x -cell \$_SDFFE_PP0P_ x -cell \$_SDFFE_PP1P_ x"
)


class FrontendSynthesisError(RuntimeError):
    """Structured synthesis failure with machine-readable diagnostic code and actionable hint."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "RTLJ_SYNTHESIS_FAILED",
        frontend_used: str = "yosys",
        hint: str | None = None,
        stderr: str = "",
    ) -> None:
        full_msg = message if message.startswith(code) else f"{code}: {message}"
        super().__init__(full_msg)
        self.code = code
        self.frontend_used = frontend_used
        self.hint = hint
        self.stderr = stderr


@dataclass(frozen=True)
class SlangPluginInfo:
    """Discovery result for built-in or external ``yosys-slang`` (``read_slang``) support."""

    available: bool
    builtin: bool
    load_arg: str | None
    plugin_path: Path | None
    slang_version: str | None
    yosys_version: str | None
    error: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class EffectiveCompileRecipe:
    """Versioned (schema v1) compilation semantics shared between Yosys and Verilator."""

    schema_version: int
    frontend_used: str
    yosys_version: str
    slang_version: str | None
    sv_std: str
    synthesis_define: bool
    formal_define: bool
    ignore_timing: bool
    ignore_assertions: bool
    single_unit: bool
    defines: tuple[str, ...]
    source_content_digests: tuple[str, ...]
    resolved_deps: tuple[Mapping[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frontend_used": self.frontend_used,
            "yosys_version": self.yosys_version,
            "slang_version": self.slang_version,
            "sv_std": self.sv_std,
            "synthesis_define": self.synthesis_define,
            "formal_define": self.formal_define,
            "ignore_timing": self.ignore_timing,
            "ignore_assertions": self.ignore_assertions,
            "single_unit": self.single_unit,
            "defines": list(self.defines),
            "source_content_digests": list(self.source_content_digests),
            "resolved_deps": [dict(d) for d in self.resolved_deps],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EffectiveCompileRecipe:
        if not isinstance(data, Mapping):
            raise ValueError("Malformed effective_recipe: expected mapping.")
        ver = int(data.get("schema_version", 0))
        if ver != 1:
            raise ValueError(f"Unsupported effective_recipe schema_version={ver!r} (expected 1).")
        fe = str(data.get("frontend_used", ""))
        if fe not in CONCRETE_FRONTENDS:
            raise ValueError(f"Invalid effective_recipe.frontend_used={fe!r}.")
        raw_deps = data.get("resolved_deps", ())
        if not isinstance(raw_deps, list):
            raise ValueError("Malformed effective_recipe.resolved_deps (expected list).")
        return cls(
            schema_version=1,
            frontend_used=fe,
            yosys_version=str(data.get("yosys_version", "")),
            slang_version=(None if data.get("slang_version") is None else str(data.get("slang_version"))),
            sv_std=str(data.get("sv_std", "1800-2017" if fe == "slang" else "sv")),
            synthesis_define=bool(data.get("synthesis_define", True)),
            formal_define=bool(data.get("formal_define", False)),
            ignore_timing=bool(data.get("ignore_timing", True)),
            ignore_assertions=bool(data.get("ignore_assertions", False)),
            single_unit=bool(data.get("single_unit", True)),
            defines=tuple(str(d) for d in data.get("defines", ())),
            source_content_digests=tuple(str(d) for d in data.get("source_content_digests", ())),
            resolved_deps=tuple(
                {
                    "logical_name": str(item["logical_name"]),
                    "path": str(item["path"]),
                    "sha256": str(item["sha256"]),
                }
                for item in raw_deps
            ),
        )


@dataclass(frozen=True)
class SynthesisResult:
    """Structured result of ``synthesize_design()`` with immutable netlist digest and compile recipe."""

    netlist_path: Path
    netlist_digest: str
    recipe: EffectiveCompileRecipe
    warnings: tuple[str, ...] = ()


def _tcl_word(arg: str) -> str:
    """Escape an arbitrary path, identifier, or macro string into a safe Tcl double-quoted word."""
    escaped = (
        arg.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    return f'"{escaped}"'


def _define_key(entry: str) -> str:
    return entry.split("=", 1)[0].strip()


def _stat_fingerprint(path: str | Path | None) -> tuple[int, int, int] | None:
    if not path:
        return None
    try:
        st = Path(path).stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def find_yosys() -> str | None:
    """Locate a working yosys executable via unified toolchain priority (`RTLJET_YOSYS` > `RTLJET_TOOLCHAIN_DIR` > managed > `PATH`)."""
    from rtljet.toolchain import find_tool

    return find_tool("yosys", env_var="RTLJET_YOSYS")


_YOSYS_VERSION_CACHE: dict[tuple[str, tuple[int, int, int] | None], str] = {}
_SLANG_DISCOVERY_CACHE: dict[tuple[Any, ...], SlangPluginInfo] = {}


def clear_slang_discovery_cache() -> None:
    """Clear in-process caches for ``discover_yosys_slang()`` and Yosys version queries."""
    _SLANG_DISCOVERY_CACHE.clear()
    _YOSYS_VERSION_CACHE.clear()


def get_yosys_version(
    yosys_bin: str | None = None,
    *,
    timeout: float = 5.0,
    deadline: float | None = None,
) -> str | None:
    """Query ``yosys -V`` with stat-fingerprinted in-process caching."""
    exe = yosys_bin or find_yosys()
    if not exe:
        return None
    resolved = str(Path(exe).resolve())
    key = (resolved, _stat_fingerprint(resolved))
    if key in _YOSYS_VERSION_CACHE:
        return _YOSYS_VERSION_CACHE[key]
    try:
        if deadline is not None:
            import time as _time

            from rtljet.compiler.subprocess_util import run_with_deadline

            eff_dl = min(deadline, _time.monotonic() + timeout)
            try:
                proc = run_with_deadline([exe, "-V"], deadline=eff_dl, label="yosys -V")
            except TimeoutError:
                if _time.monotonic() >= deadline:
                    raise
                return None
        else:
            proc = subprocess.run([exe, "-V"], capture_output=True, text=True, timeout=timeout)
    except TimeoutError:
        raise
    except (OSError, subprocess.TimeoutExpired):
        return None
    ver = (proc.stdout or proc.stderr or "").strip().splitlines()[0] if (proc.stdout or proc.stderr or "").strip() else ""
    if proc.returncode == 0 and ver:
        _YOSYS_VERSION_CACHE[key] = ver
        return ver
    return None


def _tcl_path(path: Path) -> str:
    """Format a filesystem path for Yosys Tcl commands (POSIX slashes on Windows to avoid escape glitches)."""
    return path.as_posix() if os.name == "nt" else str(path)


def _find_yosys_datdir(
    yosys_exe: str,
    *,
    timeout: float = 5.0,
    deadline: float | None = None,
) -> Path | None:
    """Locate `<datdir>` for external `slang.so` lookup via sibling `yosys-config --datdir` or prefix."""
    exe_p = Path(yosys_exe).resolve()
    sibling_cfg: Path | None = None
    for cfg_name in (("yosys-config.exe", "yosys-config") if os.name == "nt" else ("yosys-config",)):
        cand_cfg = exe_p.parent / cfg_name
        if cand_cfg.is_file():
            sibling_cfg = cand_cfg
            break
    if sibling_cfg is not None:
        try:
            if deadline is not None:
                import time as _time

                from rtljet.compiler.subprocess_util import run_with_deadline

                eff_dl = min(deadline, _time.monotonic() + timeout)
                try:
                    proc = run_with_deadline(
                        [str(sibling_cfg), "--datdir"],
                        deadline=eff_dl,
                        label="yosys-config --datdir",
                    )
                except TimeoutError:
                    if _time.monotonic() >= deadline:
                        raise
                    proc = None
            else:
                proc = subprocess.run(
                    [str(sibling_cfg), "--datdir"],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            if proc is not None and proc.returncode == 0 and proc.stdout.strip():
                cand = Path(proc.stdout.strip())
                if cand.is_dir():
                    return cand
        except TimeoutError:
            raise
        except (OSError, subprocess.TimeoutExpired):
            pass
    for fallback in (
        exe_p.parent.parent / "share" / "yosys",
        exe_p.parent.parent / "opt" / "oss-cad-suite" / "share" / "yosys",
    ):
        if fallback.is_dir():
            return fallback
    return None


def _parse_slang_version_output(text: str) -> str | None:
    """Extract recognized slang / sv-elab version from ``yosys slang_version`` output."""
    if not text:
        return None
    if "no such command" in text.lower():
        return None
    slang_rev: str | None = None
    svelab_rev: str | None = None
    for line in text.splitlines():
        s = line.strip()
        m_sl = re.match(r"^slang\s+revision\s+([0-9A-Za-z._+\-]+)$", s, re.IGNORECASE)
        if m_sl:
            slang_rev = m_sl.group(1).strip()
            continue
        m_sv = re.match(r"^sv-elab\s+revision\s+([0-9A-Fa-f]{7,40}|[0-9A-Za-z._+\-]+)$", s, re.IGNORECASE)
        if m_sv:
            svelab_rev = m_sv.group(1).strip()
            continue
    if slang_rev and svelab_rev:
        return f"slang {slang_rev} (sv-elab {svelab_rev[:8]})"
    if slang_rev:
        return f"slang {slang_rev}"
    if svelab_rev:
        return f"sv-elab {svelab_rev[:8]}"
    # Fallback for older/custom external slang.so that prints a recognized version/revision string
    in_cmd = False
    for line in text.splitlines():
        s = line.strip()
        if "slang_version" in s and s.startswith("--"):
            in_cmd = True
            continue
        if in_cmd:
            if not s or s.startswith("End of script") or s.startswith("Time spent"):
                break
            if not s.startswith("ERROR:") and "yosys" not in s.lower():
                if re.search(r"\b(?:slang|sv-elab)\b", s, re.IGNORECASE) and re.search(
                    r"(?:\d+\.\d+|[0-9a-f]{7,})", s, re.IGNORECASE
                ):
                    return s
    return None


def _plugin_file_provides_slang(plugin_path: Path) -> bool:
    """Verify an external plugin binary references both ``read_slang`` and ``slang_version`` commands."""
    try:
        data = plugin_path.read_bytes()
    except OSError:
        return False
    return (b"read_slang" in data) and (b"slang_version" in data)


def _run_slang_tcl_probe(
    yosys_exe: str,
    *,
    plugin_load_arg: str | None,
    plugin_file_path: Path | None = None,
    timeout: float,
    deadline: float | None = None,
) -> tuple[bool, str | None, str, bool]:
    """Run a production-matching Tcl ``-c`` probe invoking ``yosys slang_version``.

    Returns ``(ok, version_str, error_text, timed_out)``.
    """
    lines: list[str] = []
    if plugin_load_arg is not None:
        lines.append('if {[catch {yosys slang_version}]} { puts "__RTLJ_PRE_BUILTIN=0__" } else { puts "__RTLJ_PRE_BUILTIN=1__" }')
        lines.append(f"yosys plugin -i {_tcl_word(plugin_load_arg)}")
        lines.append('puts "__RTLJ_POST_PLUGIN__"')
    lines.append("yosys slang_version")

    with tempfile.TemporaryDirectory(prefix="rtljet_slang_probe_") as td:
        probe_tcl = Path(td) / "probe.tcl"
        probe_tcl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            if deadline is not None:
                import time as _time

                from rtljet.compiler.subprocess_util import run_with_deadline

                eff_dl = min(deadline, _time.monotonic() + timeout)
                try:
                    proc = run_with_deadline(
                        [yosys_exe, "-c", str(probe_tcl)],
                        deadline=eff_dl,
                        label="yosys slang_probe",
                    )
                except TimeoutError:
                    if _time.monotonic() >= deadline:
                        raise
                    return False, None, f"probe timed out after {timeout:.1f}s", True
            else:
                proc = subprocess.run(
                    [yosys_exe, "-c", str(probe_tcl)],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
        except TimeoutError:
            raise
        except subprocess.TimeoutExpired:
            return False, None, f"probe timed out after {timeout:.1f}s", True
        except OSError as exc:
            return False, None, str(exc), False

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    combined = f"{stdout}\n{stderr}".strip()
    if proc.returncode != 0:
        return False, None, combined or f"yosys exited with code {proc.returncode}", False

    # Inspect only the post-plugin section when testing an external plugin
    post_text = combined
    pre_builtin = False
    if plugin_load_arg is not None:
        pre_builtin = "__RTLJ_PRE_BUILTIN=1__" in stdout
        marker_idx = stdout.find("__RTLJ_POST_PLUGIN__")
        if marker_idx >= 0:
            post_text = stdout[marker_idx + len("__RTLJ_POST_PLUGIN__") :] + "\n" + stderr

    if "no such command" in post_text.lower():
        return False, None, post_text.strip(), False
    ver = _parse_slang_version_output(post_text)
    if not ver:
        return False, None, post_text.strip() or "slang_version returned no valid version information", False

    # Guard against loading an unrelated plugin (e.g. eqy_combine.so) onto a Yosys that already
    # has built-in read_slang, where `yosys slang_version` would otherwise echo the built-in version.
    if plugin_load_arg is not None and pre_builtin:
        if plugin_file_path is None or not _plugin_file_provides_slang(plugin_file_path):
            return (
                False,
                None,
                (
                    f"plugin '{plugin_load_arg}' loaded, but does not provide read_slang/slang_version "
                    "(commands resolved to built-in read_slang instead)"
                ),
                False,
            )
    return True, ver, "", False


def _classify_plugin_error(err_text: str, plugin_desc: str, yosys_ver: str | None, *, timed_out: bool = False) -> str:
    if timed_out:
        return (
            f"RTLJ_SLANG_PLUGIN_LOAD_FAILED: probing yosys-slang plugin '{plugin_desc}' "
            f"with {yosys_ver or 'yosys'} failed: {err_text}"
        )
    # Strip plugin_desc and any absolute filesystem path prefixes (including spaces in directory names)
    # before matching ABI regex so paths like `/opt/CAD Suite ABI/plugins/slang.so` never trigger false ABI errors.
    sanitized_err = err_text.replace(plugin_desc, "<plugin>") if plugin_desc else err_text
    sanitized_err = re.sub(r"[A-Za-z]:[\\/][^:\n'\"]+", "<path>", sanitized_err)
    sanitized_err = re.sub(r"/(?:[^:\n'\"]+)", "<path>", sanitized_err)
    if _ABI_ERR_RE.search(sanitized_err):
        return (
            f"RTLJ_SLANG_ABI_MISMATCH: failed to load yosys-slang plugin '{plugin_desc}' "
            f"with {yosys_ver or 'yosys'}: {err_text}. "
            "Upgrade to an OSS CAD Suite Yosys with built-in read_slang or rebuild slang.so for this Yosys version."
        )
    return (
        f"RTLJ_SLANG_PLUGIN_LOAD_FAILED: failed to load yosys-slang plugin '{plugin_desc}': {err_text}"
    )


def _is_plugin_absent_error(err_text: str) -> bool:
    """Return True ONLY when Yosys reports that ``slang``/``slang.so`` itself is absent (not a missing dependency, permission error, or bad ELF)."""
    low = err_text.lower()
    if any(
        tok in low
        for tok in ("invalid elf", "wrong elf", "elf header", "undefined symbol", "symbol lookup error", "permission denied")
    ):
        return False
    if "cannot open shared object file" in low:
        if "no such file" not in low:
            return False
        # Capture the full target token preceding `: cannot open shared object file` (preserving spaces!)
        m_dl = re.search(r"(?:^|[:\n])([^:\n]+):\s*cannot open shared object file", low)
        if not m_dl:
            return False
        missing_target = m_dl.group(1).strip().strip("'\"`")
        return Path(missing_target).name in ("slang", "slang.so")
    if "cannot open shared object" in low:
        return False
    return any(tok in low for tok in ("no such file", "not found", "can't load module"))


def _find_env_plugin_candidates() -> list[Path]:
    """Resolve candidate ``slang.so`` paths from ``YOSYS_PLUGIN_PATH`` in search order."""
    raw = os.environ.get("YOSYS_PLUGIN_PATH", "")
    if not raw:
        return []
    out: list[Path] = []
    seen: set[Path] = set()
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        base = Path(entry).expanduser()
        for name in ("slang.so", "slang"):
            cand = base / name
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


def discover_yosys_slang(
    *,
    yosys_bin: str | None = None,
    timeout: float = 5.0,
    deadline: float | None = None,
) -> SlangPluginInfo:
    """Discover built-in or external ``yosys-slang`` support using a Tcl ``-c`` ``slang_version`` probe.

    3-Tier discovery order:
      1. ``RTLJET_YOSYS_SLANG_PLUGIN`` explicit override (highest priority; NEVER silently falls back
         to built-in ``read_slang`` if missing/invalid/unrelated/incompatible/timed out).
      2. Static built-in ``read_slang`` (``yosys slang_version`` without ``plugin -i``).
      3. External ``<datdir>/plugins/slang.so`` or ``YOSYS_PLUGIN_PATH`` / ``plugin -i slang``.

    Process-local cache key includes ``(yosys_exe, yosys_stat, plugin_path, plugin_stat)`` for
    every candidate file so replacing binaries/plugins invalidates immediately.
    """
    exe = yosys_bin or find_yosys()
    if not exe:
        return SlangPluginInfo(
            available=False,
            builtin=False,
            load_arg=None,
            plugin_path=None,
            slang_version=None,
            yosys_version=None,
            error=(
                "RTLJ_SLANG_NOT_FOUND: yosys executable not found in PATH or RTLJET_YOSYS. "
                "Install OSS CAD Suite (Yosys with built-in read_slang) via `rtljet toolchain install`."
            ),
        )

    resolved_exe = str(Path(exe).resolve())
    yosys_stat = _stat_fingerprint(resolved_exe)
    env_plugin = os.environ.get("RTLJET_YOSYS_SLANG_PLUGIN", "").strip()

    datdir: Path | None = None
    datdir_cand_so: Path | None = None
    env_candidates: list[Path] = []

    # Build stat-fingerprinted cache key ONCE BEFORE launching probes
    if env_plugin:
        plugin_path_key = str(Path(env_plugin).expanduser())
        plugin_stat = _stat_fingerprint(plugin_path_key)
        cache_key: tuple[Any, ...] = ("explicit", resolved_exe, yosys_stat, plugin_path_key, plugin_stat)
    else:
        datdir = _find_yosys_datdir(resolved_exe, timeout=timeout, deadline=deadline)
        datdir_cand_so = (datdir / "plugins" / "slang.so") if datdir else None
        env_candidates = _find_env_plugin_candidates()
        cand_fps = tuple(
            (str(c), _stat_fingerprint(c))
            for c in ([datdir_cand_so] if datdir_cand_so is not None else []) + env_candidates
        )
        cache_key = (
            "auto",
            resolved_exe,
            yosys_stat,
            cand_fps,
            os.environ.get("YOSYS_PLUGIN_PATH", ""),
        )

    cached = _SLANG_DISCOVERY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    yosys_ver = get_yosys_version(resolved_exe, timeout=timeout, deadline=deadline)

    # Tier 1: Explicit RTLJET_YOSYS_SLANG_PLUGIN override — FAIL FAST, NEVER fall back to built-in
    if env_plugin:
        p = Path(env_plugin).expanduser()
        if not p.is_file():
            info = SlangPluginInfo(
                available=False,
                builtin=False,
                load_arg=None,
                plugin_path=p,
                slang_version=None,
                yosys_version=yosys_ver,
                error=(
                    f"RTLJ_SLANG_PLUGIN_LOAD_FAILED: RTLJET_YOSYS_SLANG_PLUGIN='{env_plugin}' "
                    "does not exist or is not a file (refusing to silently fall back to built-in read_slang)."
                ),
            )
            _SLANG_DISCOVERY_CACHE[cache_key] = info
            return info
        p_res = p.resolve()
        ok, sver, err, timed_out = _run_slang_tcl_probe(
            resolved_exe, plugin_load_arg=str(p_res), plugin_file_path=p_res, timeout=timeout, deadline=deadline
        )
        if ok:
            info = SlangPluginInfo(
                available=True,
                builtin=False,
                load_arg=str(p_res),
                plugin_path=p_res,
                slang_version=f"{sver} (external)" if sver else None,
                yosys_version=yosys_ver,
                error=None,
                source="env",
            )
            _SLANG_DISCOVERY_CACHE[cache_key] = info
        else:
            info = SlangPluginInfo(
                available=False,
                builtin=False,
                load_arg=None,
                plugin_path=p_res,
                slang_version=None,
                yosys_version=yosys_ver,
                error=_classify_plugin_error(err, str(p_res), yosys_ver, timed_out=timed_out),
            )
            if not timed_out:
                _SLANG_DISCOVERY_CACHE[cache_key] = info
        return info

    # Tier 2: Static built-in read_slang (preferred over external .so)
    ok_bi, sver_bi, err_bi, timed_out_bi = _run_slang_tcl_probe(
        resolved_exe, plugin_load_arg=None, timeout=timeout, deadline=deadline
    )
    if ok_bi:
        info = SlangPluginInfo(
            available=True,
            builtin=True,
            load_arg=None,
            plugin_path=None,
            slang_version=f"{sver_bi} (builtin)" if sver_bi else "builtin",
            yosys_version=yosys_ver,
            error=None,
            source="builtin",
        )
        _SLANG_DISCOVERY_CACHE[cache_key] = info
        return info
    if timed_out_bi:
        # Never cache transient timeouts so retrying with a longer timeout can recover
        return SlangPluginInfo(
            available=False,
            builtin=False,
            load_arg=None,
            plugin_path=None,
            slang_version=None,
            yosys_version=yosys_ver,
            error=_classify_plugin_error(err_bi, f"built-in ({resolved_exe})", yosys_ver, timed_out=True),
        )
    tier2_init_err: str | None = (
        err_bi if (err_bi and "no such command" not in err_bi.lower()) else None
    )

    # Tier 3: External <datdir>/plugins/slang.so and YOSYS_PLUGIN_PATH absolute candidates
    searched: list[str] = [f"built-in ({resolved_exe})"]
    file_candidates: list[tuple[Path, str]] = []
    if datdir_cand_so is not None:
        file_candidates.append((datdir_cand_so, "datdir"))
    file_candidates.extend((c, "env") for c in env_candidates)

    for cand, cand_src in file_candidates:
        searched.append(str(cand))
        if not cand.is_file():
            continue
        cand_res = cand.resolve()
        ok_so, sver_so, err_so, timed_out_so = _run_slang_tcl_probe(
            resolved_exe, plugin_load_arg=str(cand_res), plugin_file_path=cand_res, timeout=timeout, deadline=deadline
        )
        if ok_so:
            info = SlangPluginInfo(
                available=True,
                builtin=False,
                load_arg=str(cand_res),
                plugin_path=cand_res,
                slang_version=f"{sver_so} (external)" if sver_so else None,
                yosys_version=yosys_ver,
                error=None,
                source=cand_src,
            )
            _SLANG_DISCOVERY_CACHE[cache_key] = info
            return info
        info = SlangPluginInfo(
            available=False,
            builtin=False,
            load_arg=None,
            plugin_path=cand_res,
            slang_version=None,
            yosys_version=yosys_ver,
            error=_classify_plugin_error(err_so, str(cand_res), yosys_ver, timed_out=timed_out_so),
        )
        if not timed_out_so:
            _SLANG_DISCOVERY_CACHE[cache_key] = info
        return info

    # Last-resort named `plugin -i slang` probe (never cached since no backing file path is fingerprinted)
    searched.append("plugin -i slang")
    ok_nm, sver_nm, err_nm, timed_out_nm = _run_slang_tcl_probe(
        resolved_exe, plugin_load_arg="slang", plugin_file_path=None, timeout=timeout, deadline=deadline
    )
    if ok_nm:
        return SlangPluginInfo(
            available=True,
            builtin=False,
            load_arg="slang",
            plugin_path=None,
            slang_version=f"{sver_nm} (external)" if sver_nm else None,
            yosys_version=yosys_ver,
            error=None,
        )

    if timed_out_nm:
        err_msg = _classify_plugin_error(err_nm, "slang", yosys_ver, timed_out=True)
    elif err_nm and not _is_plugin_absent_error(err_nm):
        err_msg = _classify_plugin_error(err_nm, "slang", yosys_ver, timed_out=False)
    elif tier2_init_err is not None:
        err_msg = _classify_plugin_error(tier2_init_err, f"built-in ({resolved_exe})", yosys_ver, timed_out=False)
    else:
        err_msg = (
            f"RTLJ_SLANG_NOT_FOUND: read_slang is not available in {yosys_ver or resolved_exe} "
            f"(searched: {', '.join(searched)}). "
            "Install OSS CAD Suite via `rtljet toolchain install` or set RTLJET_YOSYS "
            "to a Yosys binary with built-in read_slang."
        )
    return SlangPluginInfo(
        available=False,
        builtin=False,
        load_arg=None,
        plugin_path=None,
        slang_version=None,
        yosys_version=yosys_ver,
        error=err_msg,
    )


# ---------------------------------------------------------------------------
# Slang Top-Level Port Signedness Recovery
# ---------------------------------------------------------------------------

def _strip_brace_blocks(text: str) -> str:
    """Strip '{ ... }' struct/union member bodies so inner member 'signed' never leaks outward."""
    out: list[str] = []
    depth = 0
    for ch in text:
        if ch == "{":
            if depth == 0:
                out.append(" ")
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            if depth == 0:
                out.append(" ")
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _extract_ast_json(raw_output: str) -> dict[str, Any] | None:
    """Extract the top-level JSON object emitted by ``read_slang --dump-ast`` from Yosys stdout."""
    decoder = json.JSONDecoder()
    idx = 0
    n = len(raw_output)
    while idx < n:
        pos = raw_output.find("{", idx)
        if pos < 0:
            return None
        try:
            obj, _end = decoder.raw_decode(raw_output, pos)
            if isinstance(obj, dict) and "members" in obj:
                return obj
        except json.JSONDecodeError:
            pass
        idx = pos + 1
    return None


def extract_slang_port_signedness(
    sources: Sequence[Path],
    top: str,
    *,
    yosys_exe: str,
    plugin_info: SlangPluginInfo,
    include_dirs: Sequence[Path] = (),
    defines: Sequence[str] = (),
    synthesis_define: bool = True,
    ignore_timing: bool = True,
    ignore_assertions: bool = False,
    single_unit: bool = True,
    deadline: float | None = None,
) -> dict[str, bool]:
    """Recover exact SV-2017 top-level port signedness via ``read_slang --ast-compilation-only --dump-ast``."""
    user_def_keys = {_define_key(d) for d in defines}
    slang_args: list[str] = [
        "--std", "1800-2017",
        "--top", top,
        "--allow-use-before-declare",
        "--incdir-first",
        "--ast-compilation-only",
        "--dump-ast",
    ]
    if single_unit:
        slang_args.append("--single-unit")
    if ignore_timing:
        slang_args.append("--ignore-timing")
    if ignore_assertions:
        slang_args.append("--ignore-assertions")
    if not synthesis_define or "SYNTHESIS" in user_def_keys:
        slang_args.append("--no-synthesis-define")
    for inc in include_dirs:
        slang_args.extend(["-I", _tcl_path(inc)])
    for d in defines:
        slang_args.extend(["-D", d])
    for s in sources:
        slang_args.append(_tcl_path(s))

    tcl_lines: list[str] = []
    if not plugin_info.builtin and plugin_info.load_arg:
        tcl_lines.append(f"yosys plugin -i {_tcl_word(plugin_info.load_arg)}")
    tcl_lines.append("yosys read_slang " + " ".join(_tcl_word(a) for a in slang_args))

    with tempfile.TemporaryDirectory(prefix="rtljet_slang_ast_") as td:
        tcl_path = Path(td) / "ast.tcl"
        tcl_path.write_text("\n".join(tcl_lines) + "\n", encoding="utf-8")
        from rtljet.compiler.subprocess_util import run_with_deadline

        proc = run_with_deadline(
            [yosys_exe, "-c", str(tcl_path)],
            deadline=deadline,
            label="yosys read_slang --dump-ast",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"read_slang --dump-ast port signedness probe failed (exit {proc.returncode}):\n"
                f"{proc.stderr or proc.stdout}"
            )
        ast = _extract_ast_json(proc.stdout)
        if ast is None:
            raise RuntimeError("read_slang --dump-ast did not emit a parseable JSON AST.")

    aliases: dict[str, str] = {}

    def _walk_aliases(node: Any) -> None:
        if isinstance(node, dict):
            kind = node.get("kind")
            if kind == "TypeAlias" and "addr" in node and "target" in node:
                key = f"{node['addr']} {node.get('name', '')}".strip()
                aliases[key] = str(node["target"])
                aliases[str(node["addr"])] = str(node["target"])
            elif kind == "EnumType" and "addr" in node and "baseType" in node:
                key = f"{node['addr']} {node.get('name', '')}".strip()
                aliases[key] = str(node["baseType"])
                aliases[str(node["addr"])] = str(node["baseType"])
            for v in node.values():
                _walk_aliases(v)
        elif isinstance(node, list):
            for x in node:
                _walk_aliases(x)

    _walk_aliases(ast)

    def _is_type_signed(tstr: str) -> bool:
        cur = tstr.strip()
        for _ in range(24):
            if cur in aliases:
                cur = aliases[cur].strip()
                continue
            head = cur.split(" ", 1)[0]
            if head in aliases:
                cur = aliases[head].strip()
                continue
            break
        outer = _strip_brace_blocks(cur)
        if re.search(r"\bunsigned\b", outer):
            return False
        if re.search(r"\bsigned\b", outer):
            return True
        base = re.split(r"[\s\[]", outer.strip(), maxsplit=1)[0]
        return base in ("byte", "shortint", "int", "longint", "integer")

    out: dict[str, bool] = {}
    for mem in ast.get("members", []):
        if mem.get("kind") == "Instance" and mem.get("name") == top:
            for bm in mem.get("body", {}).get("members", []):
                if bm.get("kind") == "Port":
                    out[str(bm["name"])] = _is_type_signed(str(bm.get("type", "")))
            break
    return out


def _patch_json_port_signedness(json_path: Path, top: str, signed_map: Mapping[str, bool]) -> None:
    """Stamp ``"signed": 1`` onto signed top-level ports and netnames in staging JSON before atomic publish."""
    if not any(signed_map.values()):
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    mod = data.get("modules", {}).get(top)
    if not isinstance(mod, dict):
        return
    ports = mod.get("ports", {})
    netnames = mod.get("netnames", {})
    changed = False
    for pname, is_signed in signed_map.items():
        if not is_signed:
            continue
        if pname in ports and ports[pname].get("signed") != 1:
            ports[pname]["signed"] = 1
            changed = True
        if pname in netnames and netnames[pname].get("signed") != 1:
            netnames[pname]["signed"] = 1
            changed = True
    if changed:
        json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Strict SV-2012+ Syntax Failure Diagnosis
# ---------------------------------------------------------------------------

def _strip_sv_comments_and_strings(text: str) -> str:
    """Replace Verilog comments (//, /*...*/) and double-quoted string literals with spaces (preserving newlines)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_fault_locations(sources: Sequence[Path], stderr_text: str) -> tuple[list[tuple[Path, int]], str]:
    """Parse ``<path>:<line>:`` fault locations (including paths with spaces) and return path-stripped stderr."""
    locations: list[tuple[Path, int]] = []
    stripped_lines: list[str] = []
    src_strs = sorted((str(s) for s in sources), key=len, reverse=True)

    for line in stderr_text.splitlines():
        matched_line = False
        # First match known resolved source paths (handles arbitrary spaces in paths!)
        for s_str in src_strs:
            m = re.search(re.escape(s_str) + r":(\d+):", line)
            if m:
                locations.append((Path(s_str), int(m.group(1))))
                # Strip the path prefix before ':line:' so directory names like /tmp/package/ never match keywords
                stripped_lines.append(line[m.end() :])
                matched_line = True
                break
        if matched_line:
            continue
        # Fallback for included header files: match `ERROR: Parser error in line <path>:<line>:` or `<path>:<line>:`
        m_gen = re.search(r"(?:in line\s+|file\s+)?((?:/[^:\n]+)|(?:[A-Za-z]:[\\/][^:\n]+)):(\d+):", line)
        if m_gen:
            cand = Path(m_gen.group(1).strip().strip("'\""))
            if cand.is_file():
                locations.append((cand, int(m_gen.group(2))))
            stripped_lines.append(line[m_gen.end() :])
        else:
            stripped_lines.append(line)
    return locations, "\n".join(stripped_lines)


def _source_context_has_sv2012_construct(sources: Sequence[Path], stderr_text: str) -> bool:
    """Return True ONLY when Yosys hit a syntax/parser error AND SV-2012+ constructs appear in fault context."""
    if not _YOSYS_SYNTAX_ERR_RE.search(stderr_text):
        return False
    locations, cleaned_stderr = _extract_fault_locations(sources, stderr_text)
    if _SV2012_CONSTRUCT_RE.search(cleaned_stderr):
        return True
    for fpath, line_num in locations:
        try:
            raw_text = fpath.read_text(encoding="utf-8", errors="ignore")
            sanitized_lines = _strip_sv_comments_and_strings(raw_text).splitlines()
            ln = max(1, min(line_num, len(sanitized_lines)))
            lo = max(0, ln - 3)
            hi = min(len(sanitized_lines), ln + 1)
            snippet = "\n".join(sanitized_lines[lo:hi])
            if _SV2012_CONSTRUCT_RE.search(snippet):
                return True
        except OSError:
            continue
    return False


# ---------------------------------------------------------------------------
# Core Unified Tcl Synthesis Driver (synthesize_design & synthesize_to_json)
# ---------------------------------------------------------------------------

# Threshold (in total storage bits) below which unsupported `$mem_v2` cells
# (multi-write-port, width > 32, or async-read, with zero/x INIT) are selectively
# lowered to DFFs via `memory_map` in word mode.
_SMALL_UNSUPPORTED_MEM_MAX_BITS = 1024


def _build_selective_small_mem_map_tcl(memlist_path: Path, memdump_path: Path) -> list[str]:
    """Emit Tcl lines that selectively `memory_map` tiny unsupported `$mem_v2` arrays to DFFs."""
    ml = _tcl_word(_tcl_path(memlist_path))
    md = _tcl_word(_tcl_path(memdump_path))
    return [
        f"yosys tee -q -o {ml} select -list {{t:$mem_v2}}",
        f"if {{[file exists {ml}]}} {{",
        f"  set _rtljet_mfp [open {ml} r]",
        "  set _rtljet_mcells [split [string trim [read $_rtljet_mfp]] \"\\n\"]",
        "  close $_rtljet_mfp",
        "  foreach _rtljet_mc $_rtljet_mcells {",
        "    set _rtljet_mc [string trim $_rtljet_mc]",
        "    if {$_rtljet_mc eq \"\"} { continue }",
        "    if {[regexp {\\s} $_rtljet_mc]} { continue }",
        f"    yosys tee -q -o {md} dump $_rtljet_mc",
        f"    if {{![file exists {md}]}} {{ continue }}",
        f"    set _rtljet_dfp [open {md} r]",
        "    set _rtljet_dtxt [read $_rtljet_dfp]",
        "    close $_rtljet_dfp",
        "    set _w 0; set _s 0; set _wr 0; set _rd 0; set _rde \"\"; set _ini \"\"",
        "    foreach _ln [split $_rtljet_dtxt \"\\n\"] {",
        "      if {[regexp {^\\s*parameter\\s+\\\\WIDTH\\s+(\\d+)} $_ln -> _v]} { set _w $_v }",
        "      if {[regexp {^\\s*parameter\\s+\\\\SIZE\\s+(\\d+)} $_ln -> _v]} { set _s $_v }",
        "      if {[regexp {^\\s*parameter\\s+\\\\WR_PORTS\\s+(\\d+)} $_ln -> _v]} { set _wr $_v }",
        "      if {[regexp {^\\s*parameter\\s+\\\\RD_PORTS\\s+(\\d+)} $_ln -> _v]} { set _rd $_v }",
        "      if {[regexp {^\\s*parameter\\s+\\\\RD_CLK_ENABLE\\s+(\\S+)} $_ln -> _v]} { set _rde $_v }",
        "      if {[regexp {^\\s*parameter\\s+\\\\INIT\\s+(\\S+)} $_ln -> _v]} { set _ini $_v }",
        "    }",
        "    set _ini_bits $_ini",
        "    if {[regexp {'(.*)$} $_ini -> _b]} { set _ini_bits $_b }",
        "    set _rde_bits $_rde",
        "    if {[regexp {'(.*)$} $_rde -> _b]} { set _rde_bits $_b }",
        "    set _nz_init [expr {[string first \"1\" $_ini_bits] >= 0}]",
        "    set _async_rd [expr {$_rd > 0 && [string first \"0\" $_rde_bits] >= 0}]",
        f"    if {{$_s > 0 && $_w > 0 && ($_s * $_w) <= {_SMALL_UNSUPPORTED_MEM_MAX_BITS} && !$_nz_init && ($_wr > 1 || $_w > 32 || $_async_rd)}} {{",
        "      yosys memory_map $_rtljet_mc",
        "    }",
        "  }",
        "}",
    ]


def _build_pass_lines(
    *,
    top: str,
    mode: str,
    frontend: str,
    delete_print: bool,
    staging_json: Path,
    staging_memlist: Path | None = None,
    staging_memdump: Path | None = None,
) -> list[str]:
    lines = [
        f"yosys hierarchy -check -top {_tcl_word(top)}",
        "yosys proc",
        "yosys flatten",
    ]
    # Apply bmuxmap/bwmuxmap/demuxmap strictly on the slang path (native yosys untouched)
    if frontend == "slang":
        lines.extend(["yosys bmuxmap", "yosys bwmuxmap", "yosys demuxmap"])

    if mode == "bitsliced":
        lines.extend([
            "yosys opt",
            "yosys memory",
            "yosys opt",
            _DFFLEGALIZE_TCL_LINE,
            "yosys techmap",
            "yosys opt -fast",
        ])
        if delete_print:
            lines.append(f"yosys delete {_tcl_word('t:$print')}")
        lines.extend([
            "yosys abc -lut 3",
            "yosys setundef -undriven -zero",
            "yosys clean -purge",
            f"yosys write_json {_tcl_word(_tcl_path(staging_json))}",
        ])
    elif mode == "word":
        lines.extend([
            "yosys opt -full",
            "yosys wreduce",
            "yosys share",
            "yosys memory -nomap",
            "yosys memory_map -rom-only",
        ])
        if staging_memlist is not None and staging_memdump is not None:
            lines.extend(_build_selective_small_mem_map_tcl(staging_memlist, staging_memdump))
        lines.append("yosys opt -fast")
        if delete_print:
            lines.append(f"yosys delete {_tcl_word('t:$print')}")
        lines.extend([
            "yosys setundef -undriven -zero",
            "yosys opt_clean -purge",
            f"yosys write_json {_tcl_word(_tcl_path(staging_json))}",
        ])
    else:
        raise ValueError(f"Unsupported synthesis mode: {mode!r} (expected 'bitsliced' or 'word')")
    return lines


def _sources_have_sv2012_construct(sources: Sequence[Path]) -> bool:
    """Return True if any source file contains SystemVerilog-2012+ constructs requiring read_slang."""
    for s in sources:
        try:
            text = s.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _SV2012_CONSTRUCT_RE.search(text):
            return True
    return False


def validate_frontend_name(frontend: str) -> str:
    """Validate requested frontend name before synthesis or prebuilt-JSON fast paths."""
    if frontend not in VALID_FRONTENDS:
        raise ValueError(
            f"RTLJ_FRONTEND_INVALID: invalid frontend {frontend!r}; expected one of {VALID_FRONTENDS}."
        )
    return frontend


def synthesize_design(
    sources: Sequence[str | Path],
    top: str,
    out_dir: str | Path,
    *,
    mode: str = "word",
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    frontend: str = "auto",
    synthesis_define: bool = True,
    formal: bool = False,
    ignore_timing: bool = True,
    ignore_assertions: bool = False,
    single_unit: bool = True,
    delete_print: bool = False,
    out_json: str | Path | None = None,
    yosys_bin: str | None = None,
    deadline: float | None = None,
) -> SynthesisResult:
    """Synthesize Verilog/SV sources via unified Tcl ``-c`` and publish atomically.

    - ``frontend="auto"`` (default) uses ``slang`` for ``.sv``/``.svh``/SV-2012+ sources when
      ``read_slang`` is available, and uses native ``yosys`` with zero probe overhead on plain ``.v``.
    - ``frontend="yosys"`` completely bypasses ``discover_yosys_slang()``.
    - ``frontend="slang"`` uses ``read_slang --std 1800-2017 --single-unit --incdir-first``,
      slang-only ``bmuxmap; bwmuxmap; demuxmap``, ``--show-parsed-files`` log dep capture,
      and ``--ast-compilation-only --dump-ast`` top-level port signedness recovery.
    - Publishes via same-directory staging file + atomic ``os.replace()`` either to
      ``<out_dir>/<top>.<mode>.<digest>.netlist.json`` (default) or explicit ``out_json``.
    """
    validate_frontend_name(frontend)
    if mode not in ("word", "bitsliced"):
        raise ValueError(f"Unsupported synthesis mode: {mode!r} (expected 'bitsliced' or 'word')")

    validate_top_identifier(top)
    validated_defines = tuple(validate_define_entry(d) for d in defines)

    res_sources = tuple(Path(s).resolve() for s in sources)
    if not res_sources:
        raise ValueError("RTLJ_FILELIST_EMPTY: no source files provided to synthesize_design().")
    for s in res_sources:
        if not s.is_file():
            raise FileNotFoundError(f"RTLJ_FILELIST_NOT_FOUND: source file '{s}' does not exist.")
    res_incdirs = tuple(Path(d).resolve() for d in include_dirs)

    exe = yosys_bin or find_yosys()
    if not exe:
        raise FileNotFoundError(
            "yosys executable not found in PATH (or RTLJET_YOSYS). "
            "Install yosys (e.g. 'sudo apt install yosys' or OSS CAD Suite for Linux)."
        )

    requested_frontend = frontend
    plugin_info: SlangPluginInfo | None = None
    if frontend == "auto":
        # Prefer native yosys unless SV-2012+ constructs (package/interface/typedef struct/etc.)
        # are present; if native yosys hits a syntax error on auto, we retry once with slang below.
        if _sources_have_sv2012_construct(res_sources):
            probe = discover_yosys_slang(yosys_bin=exe, deadline=deadline)
            if probe.available:
                plugin_info = probe
                frontend = "slang"
            else:
                frontend = "yosys"
        else:
            frontend = "yosys"
    elif frontend == "slang":
        plugin_info = discover_yosys_slang(yosys_bin=exe, deadline=deadline)
        if not plugin_info.available:
            err_msg = plugin_info.error or "RTLJ_SLANG_NOT_FOUND: read_slang is not available."
            if err_msg.startswith("RTLJ_SLANG_NOT_FOUND"):
                raise FileNotFoundError(err_msg)
            raise RuntimeError(err_msg)

    # Zero-overhead rule: do NOT launch an extra `yosys -V` subprocess on frontend="yosys";
    # extract yosys_version directly from the emitted JSON's `creator` field after synthesis.
    yosys_ver: str | None = (
        plugin_info.yosys_version if plugin_info and plugin_info.yosys_version else None
    )
    source_content_digests = tuple(hashlib.sha256(s.read_bytes()).hexdigest() for s in res_sources)

    target_dir = Path(out_json).resolve().parent if out_json is not None else Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}_{secrets.token_hex(6)}"
    staging_json = target_dir / f".staging_{nonce}.json"
    staging_tcl = target_dir / f".staging_{nonce}.tcl"
    staging_mk = target_dir / f".staging_{nonce}.mk"
    staging_log = target_dir / f".staging_{nonce}.log"
    staging_memlist = target_dir / f".staging_{nonce}.memlist"
    staging_memdump = target_dir / f".staging_{nonce}.memdump"

    user_def_keys = {_define_key(d) for d in validated_defines}
    formal_eff = False

    try:
        tcl_lines: list[str] = []
        if frontend == "slang":
            assert plugin_info is not None
            if not plugin_info.builtin and plugin_info.load_arg:
                tcl_lines.append(f"yosys plugin -i {_tcl_word(plugin_info.load_arg)}")
            slang_args: list[str] = [
                "--std", "1800-2017",
                "--top", top,
                "--allow-use-before-declare",
                "--incdir-first",
                "--show-parsed-files",
            ]
            if single_unit:
                slang_args.append("--single-unit")
            if ignore_timing:
                slang_args.append("--ignore-timing")
            if ignore_assertions:
                slang_args.append("--ignore-assertions")
            if not synthesis_define or "SYNTHESIS" in user_def_keys:
                slang_args.append("--no-synthesis-define")
            for inc in res_incdirs:
                slang_args.extend(["-I", _tcl_path(inc)])
            for d in validated_defines:
                slang_args.extend(["-D", d])
            for s in res_sources:
                slang_args.append(_tcl_path(s))
            tcl_lines.append("yosys read_slang " + " ".join(_tcl_word(a) for a in slang_args))
            cmd = [exe, "-q", "-l", str(staging_log), "-c", str(staging_tcl)]
        else:
            rv_args: list[str] = ["-sv"]
            if ignore_assertions:
                rv_args.extend(["-noassert", "-noassume", "-norestrict"])
                formal_eff = False
            else:
                formal_eff = bool(formal)
                if formal_eff:
                    rv_args.append("-formal")

            if not synthesis_define or "SYNTHESIS" in user_def_keys:
                rv_args.append("-nosynthesis")
            elif formal_eff and synthesis_define and "SYNTHESIS" not in user_def_keys:
                # Native -formal replaces implicit SYNTHESIS with FORMAL; add -DSYNTHESIS=1 for 3-way parity
                rv_args.append("-DSYNTHESIS=1")

            # Yosys `read_verilog -formal` forces FORMAL=1 over inline `-DFORMAL=val`; apply explicit
            # user FORMAL override via `verilog_defines -D` before `read_verilog` so user values win.
            deferred_formal_defs: list[str] = []
            for inc in res_incdirs:
                rv_args.append(f"-I{_tcl_path(inc)}")
            for d in validated_defines:
                if formal_eff and _define_key(d) == "FORMAL":
                    deferred_formal_defs.append(d)
                else:
                    rv_args.append(f"-D{d}")
            for d in deferred_formal_defs:
                tcl_lines.append(f"yosys verilog_defines {_tcl_word(f'-D{d}')}")
            for s in res_sources:
                rv_args.append(_tcl_path(s))
            tcl_lines.append("yosys read_verilog " + " ".join(_tcl_word(a) for a in rv_args))
            cmd = [exe, "-q", "-E", str(staging_mk), "-c", str(staging_tcl)]

        tcl_lines.extend(
            _build_pass_lines(
                top=top,
                mode=mode,
                frontend=frontend,
                delete_print=delete_print,
                staging_json=staging_json,
                staging_memlist=staging_memlist,
                staging_memdump=staging_memdump,
            )
        )
        staging_tcl.write_text("\n".join(tcl_lines) + "\n", encoding="utf-8")

        from rtljet.compiler.subprocess_util import run_with_deadline

        proc = run_with_deadline(cmd, deadline=deadline, label=f"yosys({frontend})")
        if proc.returncode != 0:
            err_text = (proc.stderr or proc.stdout or "").strip()
            if (
                requested_frontend == "auto"
                and frontend == "yosys"
                and _YOSYS_AUTO_FALLBACK_ERR_RE.search(err_text)
            ):
                slang_probe = discover_yosys_slang(yosys_bin=exe, deadline=deadline)
                if slang_probe.available:
                    return synthesize_design(
                        sources,
                        top,
                        out_dir,
                        mode=mode,
                        include_dirs=include_dirs,
                        defines=defines,
                        frontend="slang",
                        synthesis_define=synthesis_define,
                        formal=formal,
                        ignore_timing=ignore_timing,
                        ignore_assertions=ignore_assertions,
                        single_unit=single_unit,
                        delete_print=delete_print,
                        out_json=out_json,
                        yosys_bin=yosys_bin,
                        deadline=deadline,
                    )
            if frontend == "yosys" and _source_context_has_sv2012_construct(res_sources, err_text):
                slang_probe = discover_yosys_slang(yosys_bin=exe, deadline=deadline)
                if slang_probe.available:
                    hint = "Re-run with '--frontend slang' (or frontend='slang') to parse SystemVerilog-2012/2017 constructs."
                    raise FrontendSynthesisError(
                        f"Native Yosys read_verilog -sv failed on SystemVerilog-2012+ syntax for top={top}. {hint}\n{err_text}",
                        code="RTLJ_FRONTEND_SV_NEEDS_SLANG",
                        frontend_used="yosys",
                        hint=hint,
                        stderr=err_text,
                    )
                hint = (
                    "Install OSS CAD Suite (Yosys with built-in read_slang) via `rtljet toolchain install`, "
                    "then run with '--frontend slang'."
                )
                raise FrontendSynthesisError(
                    f"Native Yosys read_verilog -sv failed on SystemVerilog-2012+ syntax for top={top} "
                    f"and yosys-slang is not installed. {hint}\n{err_text}",
                    code="RTLJ_FRONTEND_SLANG_NOT_INSTALLED",
                    frontend_used="yosys",
                    hint=hint,
                    stderr=err_text,
                )
            if re.search(r"is not part of the design|unknown module|Module .* not found", err_text, re.IGNORECASE):
                missing_hint = (
                    "Missing submodule definition detected: check that all RTL source files are included in "
                    "sources or your -f/-F filelist, substitute a behavioral model, or target a self-contained "
                    "submodule via --top <submodule>."
                )
                raise FrontendSynthesisError(
                    f"Yosys synthesis ({frontend}) failed for top={top} (exit {proc.returncode}). {missing_hint}\n{err_text}",
                    code="RTLJ_SYNTHESIS_FAILED",
                    frontend_used=frontend,
                    hint=missing_hint,
                    stderr=err_text,
                )
            raise FrontendSynthesisError(
                f"Yosys ({frontend}) synthesis failed (exit {proc.returncode}) for top={top}, mode={mode}:\n{err_text}",
                code="RTLJ_SYNTHESIS_FAILED",
                frontend_used=frontend,
                stderr=err_text,
            )

        if not staging_json.is_file():
            raise RuntimeError(f"Yosys did not produce expected staging JSON file: {staging_json}")

        # Capture exact resolved dependencies
        raw_dep_paths: list[str] = []
        if frontend == "slang":
            if staging_log.is_file():
                raw_dep_paths.extend(parse_slang_show_parsed_files(staging_log.read_text(encoding="utf-8", errors="replace")))
        else:
            if staging_mk.is_file():
                raw_dep_paths.extend(parse_makefile_deps(staging_mk.read_text(encoding="utf-8", errors="replace")))
        # Always include explicit sources so resolved_deps never omits empty/comment-only files
        raw_dep_paths.extend(str(s) for s in res_sources)
        filtered_deps = filter_rtl_deps(raw_dep_paths)
        # Filter out Yosys internal library files (e.g. <datdir>/techmap.v emitted by `yosys -E` in bitsliced mode)
        yosys_share_dir = (Path(exe).resolve().parent.parent / "share" / "yosys").resolve()
        yosys_opt_share_dir = (Path(exe).resolve().parent.parent / "opt" / "oss-cad-suite" / "share" / "yosys").resolve()
        yosys_datdir = _find_yosys_datdir(exe, deadline=deadline) if frontend == "yosys" and mode == "bitsliced" else None
        yosys_lib_roots = [
            d.resolve()
            for d in (yosys_share_dir, yosys_opt_share_dir, yosys_datdir)
            if d is not None and d.is_dir()
        ]
        if yosys_lib_roots:
            res_source_set = set(res_sources)
            filtered_deps = [
                p for p in filtered_deps
                if (p in res_source_set) or not any(p.is_relative_to(r) for r in yosys_lib_roots)
            ]
        resolved_dep_records = tuple(build_resolved_deps_records(filtered_deps, res_sources, res_incdirs))

        # Recover top-level port signedness on slang path BEFORE computing digest & atomic publish
        if frontend == "slang":
            assert plugin_info is not None
            signed_map = extract_slang_port_signedness(
                res_sources,
                top,
                yosys_exe=exe,
                plugin_info=plugin_info,
                include_dirs=res_incdirs,
                defines=validated_defines,
                synthesis_define=synthesis_define,
                ignore_timing=ignore_timing,
                ignore_assertions=ignore_assertions,
                single_unit=single_unit,
                deadline=deadline,
            )
            _patch_json_port_signedness(staging_json, top, signed_map)

        final_bytes = staging_json.read_bytes()
        if not yosys_ver:
            try:
                parsed_creator = json.loads(final_bytes.decode("utf-8")).get("creator")
                if isinstance(parsed_creator, str) and parsed_creator.strip():
                    yosys_ver = parsed_creator.strip()
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                pass
            if not yosys_ver:
                yosys_ver = get_yosys_version(exe, deadline=deadline) or "yosys"
        netlist_digest = hashlib.sha256(final_bytes).hexdigest()[:16]
        if out_json is not None:
            final_path = Path(out_json).resolve()
        else:
            final_path = Path(out_dir).resolve() / f"{top}.{mode}.{netlist_digest}.netlist.json"

        os.replace(staging_json, final_path)

        recipe = EffectiveCompileRecipe(
            schema_version=1,
            frontend_used=frontend,
            yosys_version=yosys_ver,
            slang_version=(plugin_info.slang_version if plugin_info is not None else None),
            sv_std=("1800-2017" if frontend == "slang" else "sv"),
            synthesis_define=bool(synthesis_define),
            formal_define=bool(formal_eff),
            ignore_timing=bool(ignore_timing),
            ignore_assertions=bool(ignore_assertions),
            single_unit=bool(single_unit) if frontend == "slang" else True,
            defines=validated_defines,
            source_content_digests=source_content_digests,
            resolved_deps=resolved_dep_records,
        )
        return SynthesisResult(
            netlist_path=final_path,
            netlist_digest=netlist_digest,
            recipe=recipe,
        )
    finally:
        for tmp_f in (staging_json, staging_tcl, staging_mk, staging_log, staging_memlist, staging_memdump):
            tmp_f.unlink(missing_ok=True)


def synthesize_to_json(
    sources: Sequence[str | Path],
    top: str,
    out_json: str | Path,
    *,
    mode: str = "word",
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    yosys_bin: str | None = None,
    frontend: str = "auto",
    synthesis_define: bool = True,
    formal: bool = False,
    ignore_timing: bool = True,
    ignore_assertions: bool = False,
    single_unit: bool = True,
    delete_print: bool = False,
) -> Path:
    """Synthesize Verilog/SV sources into a canonical JSON netlist at ``Path(out_json).resolve()``.

    Preserves the public ``-> Path`` wrapper contract while delegating to ``synthesize_design()``
    with same-directory atomic staging and ``os.replace()``.
    """
    out_path = Path(out_json).resolve()
    res = synthesize_design(
        sources,
        top,
        out_path.parent,
        mode=mode,
        include_dirs=include_dirs,
        defines=defines,
        frontend=frontend,
        synthesis_define=synthesis_define,
        formal=formal,
        ignore_timing=ignore_timing,
        ignore_assertions=ignore_assertions,
        single_unit=single_unit,
        delete_print=delete_print,
        out_json=out_path,
        yosys_bin=yosys_bin,
    )
    return res.netlist_path


__all__ = [
    "EffectiveCompileRecipe",
    "FrontendSynthesisError",
    "SlangPluginInfo",
    "SynthesisResult",
    "VALID_FRONTENDS",
    "clear_slang_discovery_cache",
    "discover_yosys_slang",
    "extract_slang_port_signedness",
    "find_yosys",
    "get_yosys_version",
    "synthesize_design",
    "synthesize_to_json",
]
