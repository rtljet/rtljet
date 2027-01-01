"""User-space EDA toolchain manager (`rtljet toolchain`) and unified tool lookup.

Pure Python, zero third-party runtime dependencies. Manages curated RTLJet
toolchain releases (Yosys with built-in `read_slang`, Verilator, LLVM
`opt`/`llc`/`llvm-link`/`clang`/`llvm-nm`, and Windows MinGW-w64 B2 build tools)
in `~/.cache/rtljet/toolchain` (overridable via `RTLJET_TOOLCHAIN_HOME`),
supporting:
- Built-in CDN primary (`dl.rtljet.com`) with automatic GitHub Releases fallback
- Custom `--registry` (HTTP/HTTPS URL, `file://` URI, or local JSON path)
- `--mirror` (HTTP/HTTPS prefix, `file://`, or local directory) with mandatory SHA-256 verification
- `--from-archive` for air-gapped / offline intranet installation (`.tar.xz`, `.tgz`, `.zip`)
- Fail-closed SHA-256 enforcement (`RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH` / `RTLJ_TOOLCHAIN_UNVERIFIED`)
- Tar-slip / Zip-slip / symlink-escape protection, pre-activation smoke verification, and atomic activation
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

_SHA256_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_VERSION_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_WIN_DRIVE_RE = re.compile(r"\A[A-Za-z]:")
_WIN_EXEC_EXTS = frozenset({".exe", ".cmd", ".bat", ".com"})
_INSTALL_META_FILENAME = ".rtljet-toolchain.json"
_CURRENT_PTR_FILENAME = "current.txt"

DEFAULT_TOOLCHAIN_VERSION = "2026-12-31"
_DEFAULT_LINUX_X64_SHA256 = "5be52e2bb6ce2c606ee511210643a7fcbabb974fe39d046d641a632376842729"
_DEFAULT_WINDOWS_X64_SHA256 = "cdfb86990835924f031fcf0e6dc18b0116d3bb8ab9b1d707335797b5abcc92c9"


def _default_cdn_base() -> str:
    scheme = "https"
    host = "dl.rtljet.com"
    return f"{scheme}://{host}/toolchain"


def _default_github_base() -> str:
    scheme = "https"
    host = "github.com"
    return f"{scheme}://{host}/rtljet/rtljet-toolchain/releases/download"


def build_default_registry() -> dict[str, Any]:
    """Return the built-in default RTLJet toolchain release registry (CDN primary + GitHub fallback)."""
    cdn_base = _default_cdn_base()
    gh_base = _default_github_base()
    ver = DEFAULT_TOOLCHAIN_VERSION
    platforms: dict[str, dict[str, Any]] = {}
    for plat_key, ext, digest in (
        ("linux-x64", ".tar.xz", _DEFAULT_LINUX_X64_SHA256),
        ("windows-x64", ".zip", _DEFAULT_WINDOWS_X64_SHA256),
    ):
        fname = f"rtljet-toolchain-{plat_key}-{ver}{ext}"
        platforms[plat_key] = {
            "filename": fname,
            "url": f"{cdn_base}/{ver}/{fname}",
            "fallback_urls": [f"{gh_base}/{ver}/{fname}"],
            "sha256": digest,
        }
    return {
        "schema_version": 1,
        "default_version": ver,
        "releases": {ver: platforms},
    }


class ToolchainError(RuntimeError):
    """Structured error raised by the RTLJet toolchain manager."""


@dataclass(frozen=True)
class ToolchainInstallResult:
    version: str
    platform_key: str
    install_dir: Path
    bin_dir: Path
    current_link: Path
    source: str
    sha256: str
    verified_checksum: bool
    yosys_path: str
    verilator_path: str
    reused_existing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "platform": self.platform_key,
            "install_dir": str(self.install_dir),
            "bin_dir": str(self.bin_dir),
            "current_link": str(self.current_link),
            "source": self.source,
            "sha256": self.sha256,
            "verified_checksum": self.verified_checksum,
            "yosys_path": self.yosys_path,
            "verilator_path": self.verilator_path,
            "reused_existing": self.reused_existing,
        }


# ---------------------------------------------------------------------------
# Unified Tool Resolution (Priority: Tool Env > TOOLCHAIN_DIR > Managed > PATH)
# ---------------------------------------------------------------------------


def get_toolchain_root() -> Path:
    """Return managed toolchain root (`RTLJET_TOOLCHAIN_HOME` or `~/.cache/rtljet/toolchain`)."""
    env_home = os.environ.get("RTLJET_TOOLCHAIN_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".cache" / "rtljet" / "toolchain"


def _candidate_exec_names(name: str, *, is_windows: bool | None = None) -> tuple[str, ...]:
    win = (os.name == "nt") if is_windows is None else is_windows
    if not win:
        return (name,)
    low = name.lower()
    if low.endswith((".exe", ".cmd", ".bat", ".com")):
        return (name,)
    return (f"{name}.exe", f"{name}.cmd", f"{name}.bat")


def get_managed_toolchain_dir(*, root: Path | None = None) -> Path | None:
    """Return active managed toolchain directory (`<root>/current` or `<root>/<version>` from `current.txt`)."""
    base = root if root is not None else get_toolchain_root()
    cur = base / "current"
    if cur.is_dir():
        return cur
    ptr = base / _CURRENT_PTR_FILENAME
    if ptr.is_file():
        try:
            ver = ptr.read_text(encoding="utf-8").strip()
            ver = _validate_version_token(ver)
        except (OSError, ToolchainError):
            return None
        cand = base / ver
        if cand.is_dir():
            return cand
    return None


def get_managed_toolchain_bin(*, root: Path | None = None) -> Path | None:
    """Return `<active_managed_toolchain>/bin` if active and existing, else None."""
    active_dir = get_managed_toolchain_dir(root=root)
    if active_dir is None:
        return None
    bin_dir = active_dir / "bin"
    if bin_dir.is_dir():
        return bin_dir
    return None


def _is_executable_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        if os.name == "nt":
            return path.suffix.lower() in _WIN_EXEC_EXTS
        return os.access(path, os.X_OK)
    except OSError:
        return False


def resolve_tool_with_source(
    name: str,
    *,
    env_var: str | None = None,
    root: Path | None = None,
) -> tuple[str | None, str]:
    """Resolve an executable with strict priority and return `(path, source)`.

    Priority:
      1. `env_var` (e.g. `RTLJET_YOSYS` / `RTLJET_VERILATOR`): FAIL-FAST if set and invalid.
      2. `RTLJET_TOOLCHAIN_DIR`: `<dir>/bin/<name>` or `<dir>/<name>` (falls through if absent).
      3. Managed toolchain: `<active_toolchain>/bin/<name>` (`.exe` preferred on Windows).
      4. System `PATH`: `shutil.which(name)`.
    """
    if env_var:
        explicit = os.environ.get(env_var, "").strip()
        if explicit:
            p = Path(explicit).expanduser()
            if _is_executable_file(p):
                return str(p.absolute()), "env"
            if os.name == "nt" and not p.suffix:
                for ext in (".exe", ".cmd", ".bat"):
                    p_ext = p.with_suffix(ext)
                    if _is_executable_file(p_ext):
                        return str(p_ext.absolute()), "env"
            return None, "missing"

    cnames = _candidate_exec_names(name)
    tc_dir = os.environ.get("RTLJET_TOOLCHAIN_DIR", "").strip()
    if tc_dir:
        base = Path(tc_dir).expanduser()
        for cname in cnames:
            for cand in (base / "bin" / cname, base / cname):
                if _is_executable_file(cand):
                    return str(cand.absolute()), "env"

    managed_bin = get_managed_toolchain_bin(root=root)
    if managed_bin is not None:
        for cname in cnames:
            cand = managed_bin / cname
            if _is_executable_file(cand):
                return str(cand.absolute()), "managed"

    found = shutil.which(name)
    if found:
        return str(Path(found).absolute()), "PATH"
    return None, "missing"


def find_tool(
    name: str,
    *,
    env_var: str | None = None,
    root: Path | None = None,
) -> str | None:
    """Resolve a tool executable using RTLJet's unified toolchain priority."""
    exe, _ = resolve_tool_with_source(name, env_var=env_var, root=root)
    return exe


def find_verilator(*, root: Path | None = None) -> str | None:
    """Locate a working `verilator` executable via unified toolchain lookup."""
    return find_tool("verilator", env_var="RTLJET_VERILATOR", root=root)


def platform_key(
    *,
    sys_platform: str | None = None,
    machine: str | None = None,
) -> str:
    """Map `(sys.platform, platform.machine())` to a canonical registry platform key."""
    plat = (sys_platform if sys_platform is not None else sys.platform).lower()
    mach = (machine if machine is not None else platform.machine()).lower()

    if plat.startswith("linux"):
        os_key = "linux"
    elif plat == "darwin":
        os_key = "darwin"
    elif plat in ("win32", "cygwin", "msys") or plat.startswith("win"):
        os_key = "windows"
    else:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_UNSUPPORTED_PLATFORM: unsupported OS '{plat}' (supported: linux, darwin, windows)."
        )

    if mach in ("x86_64", "amd64", "x64"):
        arch_key = "x64"
    elif mach in ("aarch64", "arm64"):
        arch_key = "arm64"
    else:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_UNSUPPORTED_PLATFORM: unsupported CPU architecture '{mach}' "
            "(supported: x86_64/amd64, arm64/aarch64)."
        )
    return f"{os_key}-{arch_key}"


# ---------------------------------------------------------------------------
# Registry Loading, URL/Path Resolution & SHA-256 Verification
# ---------------------------------------------------------------------------


def _safe_urlparse(s: str) -> urllib.parse.ParseResult:
    try:
        return urllib.parse.urlparse(s)
    except ValueError as exc:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: malformed URL {s!r}: {exc}"
        ) from exc


def _url_scheme(s: str) -> str | None:
    """Return lowercase URL scheme if `s` has a multi-character RFC 3986 scheme (e.g. `http`, `data`, `ftp`)."""
    scheme = _safe_urlparse(s).scheme.lower()
    return scheme if len(scheme) >= 2 else None


def _is_http_url(s: str) -> bool:
    parsed = _safe_urlparse(s)
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


class _RedirectPolicyError(urllib.error.URLError):
    """Non-retryable redirect security/malformed-URL rejection."""


class _StrictHttpRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow HTTP(S) redirects only; reject redirects to ftp://, file://, or malformed URLs."""

    def http_error_302(self, req, fp, code, msg, headers):  # type: ignore[override]
        try:
            return super().http_error_302(req, fp, code, msg, headers)
        except _RedirectPolicyError:
            raise
        except ValueError as exc:
            raise _RedirectPolicyError(f"malformed redirect Location header: {exc}") from exc

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        try:
            resolved = urllib.parse.urljoin(req.full_url, newurl)
            allowed = _is_http_url(resolved)
        except (ValueError, ToolchainError) as exc:
            raise _RedirectPolicyError(f"malformed redirect URL {newurl!r}: {exc}") from exc
        if not allowed:
            raise _RedirectPolicyError(
                f"redirect to disallowed URL scheme: {resolved!r} (only http/https allowed)"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _http_user_agent() -> str:
    """Return a non-default User-Agent header so CDNs/WAFs do not reject `Python-urllib/*`."""
    pkg = sys.modules.get("rtljet")
    ver = getattr(pkg, "__version__", None) if pkg is not None else None
    if not ver:
        try:
            from importlib.metadata import version as _pkg_version

            ver = _pkg_version("rtljet")
        except Exception:
            ver = "dev"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    return f"rtljet/{ver} (Python/{py_ver}; {sys.platform})"


def _urlopen_http(
    url: str,
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
):
    if not _is_http_url(url):
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: disallowed URL scheme in {url!r} (only http/https allowed)"
        )
    ua = _http_user_agent()
    opener = urllib.request.build_opener(_StrictHttpRedirectHandler)
    opener.addheaders = [("User-Agent", ua)]
    req_headers: dict[str, str] = {"User-Agent": ua}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    return opener.open(req, timeout=timeout)


def _file_uri_to_path(uri: str) -> Path:
    parsed = _safe_urlparse(uri)
    if parsed.scheme.lower() != "file":
        raise ToolchainError(f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: expected file:// URI, got {uri!r}")
    if parsed.netloc and parsed.netloc not in ("", "localhost"):
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: unsupported remote host in file:// URI {uri!r}"
        )
    return Path(urllib.request.url2pathname(parsed.path))


def _validate_sha256_hex(raw: Any, *, label: str) -> str:
    if not isinstance(raw, str) or not _SHA256_RE.fullmatch(raw.strip()):
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: {label} must be a 64-character hex SHA-256 digest, got {raw!r}"
        )
    return raw.strip().lower()


def _validate_version_token(version: str) -> str:
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: invalid version identifier {version!r} "
            "(must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$)"
        )
    if ".." in version:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: version identifier {version!r} cannot contain '..'"
        )
    if version.lower() == "current":
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: version identifier {version!r} is reserved"
        )
    return version


def load_registry(
    source: str | Path | None = None,
    *,
    timeout: float = 30.0,
) -> tuple[dict[str, Any], str | None]:
    """Load toolchain registry JSON from an explicit URL/path, `RTLJET_TOOLCHAIN_REGISTRY`, or built-in defaults.

    Returns `(registry_dict, base_location)` where `base_location` is used to resolve
    relative entry URLs (either an HTTP(S) URL string or a local directory path string).
    """
    raw_src: str | None = None
    if source is not None:
        raw_src = str(source).strip()
    else:
        env_reg = os.environ.get("RTLJET_TOOLCHAIN_REGISTRY", "").strip()
        if env_reg:
            raw_src = env_reg

    if not raw_src:
        return build_default_registry(), None

    if _is_http_url(raw_src):
        try:
            with _urlopen_http(raw_src, timeout=timeout) as resp:
                data = resp.read().decode("utf-8")
                final_url = resp.geturl()
        except ToolchainError:
            raise
        except (urllib.error.URLError, OSError, UnicodeDecodeError, ValueError) as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: failed to fetch registry from {raw_src!r}: {exc}"
            ) from exc
        if not _is_http_url(final_url):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: registry redirected to disallowed URL {final_url!r}"
            )
        base_loc: str | None = final_url
    else:
        reg_scheme = _url_scheme(raw_src)
        if reg_scheme is not None and reg_scheme != "file":
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: unsupported URL scheme {reg_scheme!r} in registry {raw_src!r} "
                "(supported: http, https, file, or local path)"
            )
        reg_path = _file_uri_to_path(raw_src) if reg_scheme == "file" else Path(raw_src).expanduser()
        reg_path = reg_path.resolve()
        if not reg_path.is_file():
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: local registry file not found: {reg_path}"
            )
        try:
            data = reg_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: failed to read local registry {reg_path}: {exc}"
            ) from exc
        base_loc = str(reg_path.parent)

    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: invalid JSON in registry {raw_src!r}: {exc}"
        ) from exc

    if not isinstance(parsed, dict) or parsed.get("schema_version") != 1:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: registry {raw_src!r} must be a JSON object with schema_version=1"
        )
    releases = parsed.get("releases")
    if not isinstance(releases, dict) or not releases:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: registry {raw_src!r} missing non-empty 'releases' mapping"
        )
    return parsed, base_loc


def _resolve_entry_source(
    entry_url: str,
    *,
    filename: str,
    registry_base: str | None,
    mirror: str | None,
) -> tuple[str, bool]:
    """Return `(resolved_location, is_http)` for downloading or reading an archive."""
    eff_mirror = mirror.strip() if mirror is not None else os.environ.get("RTLJET_TOOLCHAIN_MIRROR", "").strip()
    if eff_mirror:
        if _is_http_url(eff_mirror):
            return f"{eff_mirror.rstrip('/')}/{filename}", True
        mirror_scheme = _url_scheme(eff_mirror)
        if mirror_scheme == "file":
            mdir = _file_uri_to_path(eff_mirror)
            return str((mdir / filename).resolve()), False
        if mirror_scheme is not None:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: unsupported URL scheme {mirror_scheme!r} in mirror {eff_mirror!r} "
                "(supported: http, https, file, or local directory)"
            )
        return str((Path(eff_mirror).expanduser() / filename).resolve()), False

    # HTTP(S) registries may only resolve to HTTP(S) archive URLs (handles relative and root-relative paths)
    if registry_base is not None and _is_http_url(registry_base):
        try:
            joined = urllib.parse.urljoin(registry_base, entry_url)
        except ValueError as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: malformed HTTP registry entry URL {entry_url!r}: {exc}"
            ) from exc
        if not _is_http_url(joined):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: HTTP registry entry URL {entry_url!r} "
                f"resolved to disallowed URL {joined!r} (only http/https allowed)"
            )
        return joined, True

    if _is_http_url(entry_url):
        return entry_url, True
    entry_scheme = _url_scheme(entry_url)
    if entry_scheme == "file":
        return str(_file_uri_to_path(entry_url).resolve()), False
    if entry_scheme is not None:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: unsupported URL scheme {entry_scheme!r} in entry URL {entry_url!r}"
        )

    p = Path(entry_url).expanduser()
    if p.is_absolute():
        return str(p.resolve()), False
    if registry_base is not None:
        return str((Path(registry_base) / entry_url).resolve()), False
    return str(p.resolve()), False


def compute_file_sha256(path: Path) -> str:
    """Stream-compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


class _ProgressReporter:
    """Zero-dependency, pure-ASCII terminal progress reporter (safe on Windows GBK cmd.exe and CI pipes)."""

    def __init__(self, stream: TextIO | None) -> None:
        self._stream = stream
        self._is_tty = bool(stream is not None and hasattr(stream, "isatty") and stream.isatty())
        self._inline_active = False
        self._last_line_len = 0
        self._stage_start = 0.0
        self._last_emit = 0.0
        self._last_bucket = -1

    @property
    def enabled(self) -> bool:
        return self._stream is not None

    def _write(self, text: str) -> None:
        if self._stream is None:
            return
        try:
            self._stream.write(text)
            self._stream.flush()
        except OSError:
            pass

    def finish_inline(self) -> None:
        if self._inline_active:
            self._write("\n")
            self._inline_active = False
            self._last_line_len = 0

    def note(self, message: str) -> None:
        if not self.enabled:
            return
        self.finish_inline()
        self._write(f"[toolchain] {message}\n")

    def begin_stage(self) -> None:
        self.finish_inline()
        self._stage_start = time.monotonic()
        self._last_emit = 0.0
        self._last_bucket = -1

    @staticmethod
    def _format_eta(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        if secs >= 3600:
            h, rem = divmod(secs, 3600)
            m, s = divmod(rem, 60)
            return f"{h:d}:{m:02d}:{s:02d}"
        m, s = divmod(secs, 60)
        return f"{m:02d}:{s:02d}"

    def _emit_bar(self, line: str, *, pct: float | None, force: bool) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if self._is_tty:
            if not force and self._last_emit > 0.0 and (now - self._last_emit) < 0.12:
                return
            pad = max(0, self._last_line_len - len(line))
            self._write(f"\r{line}{' ' * pad}")
            self._last_line_len = len(line)
            self._last_emit = now
            self._inline_active = True
            if force:
                self.finish_inline()
            return

        # Non-TTY (piped / CI logs): emit newline milestones cleanly without `\r` spam
        bucket = int(pct // 20) if pct is not None else -1
        should_emit = force or self._last_emit == 0.0 or (now - self._last_emit) >= 5.0
        if pct is not None and bucket > self._last_bucket:
            should_emit = True
        if not should_emit:
            return
        self._last_emit = now
        if pct is not None:
            self._last_bucket = max(self._last_bucket, bucket)
        self._write(f"{line}\n")

    def update_bytes(self, label: str, done: int, total: int | None, *, force: bool = False) -> None:
        if not self.enabled:
            return
        elapsed = max(time.monotonic() - self._stage_start, 1e-6)
        done_mib = done / (1024 * 1024)
        speed_mib = done_mib / elapsed
        if total is not None and total > 0:
            pct = min(100.0, done * 100.0 / total)
            filled = int(round(24 * pct / 100.0))
            bar = "[" + "#" * filled + "-" * (24 - filled) + "]"
            total_mib = total / (1024 * 1024)
            eta_part = ""
            if 0 < done < total and elapsed >= 0.3:
                rate = done / elapsed
                if rate > 0:
                    eta_part = f"  ETA {self._format_eta((total - done) / rate)}"
            line = (
                f"[toolchain] {label} {bar} {pct:5.1f}%  "
                f"{done_mib:.1f}/{total_mib:.1f} MiB  {speed_mib:.2f} MiB/s{eta_part}"
            )
            self._emit_bar(line, pct=pct, force=force)
        else:
            line = f"[toolchain] {label} {done_mib:.1f} MiB  {speed_mib:.2f} MiB/s"
            self._emit_bar(line, pct=None, force=force)

    def update_count(
        self,
        label: str,
        done: int,
        total: int | None,
        *,
        unit: str = "files",
        force: bool = False,
    ) -> None:
        if not self.enabled:
            return
        if total is not None and total > 0:
            pct = min(100.0, done * 100.0 / total)
            filled = int(round(24 * pct / 100.0))
            bar = "[" + "#" * filled + "-" * (24 - filled) + "]"
            line = f"[toolchain] {label} {bar} {pct:5.1f}%  ({done}/{total} {unit})"
            self._emit_bar(line, pct=pct, force=force)
        else:
            line = f"[toolchain] {label} {done} {unit}"
            self._emit_bar(line, pct=None, force=force)


def _copy_local_to_and_hash(
    src: Path,
    dst: Path,
    *,
    progress: _ProgressReporter | None = None,
) -> str:
    """Stream-copy a local/NFS archive to a private temporary file while computing SHA-256."""
    h = hashlib.sha256()
    try:
        total_size = src.stat().st_size
        done = 0
        if progress is not None and progress.enabled:
            progress.begin_stage()
            progress.update_bytes("Reading", 0, total_size)
        with src.open("rb") as inp, dst.open("wb") as out:
            while True:
                chunk = inp.read(262144)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress is not None and progress.enabled:
                    progress.update_bytes("Reading", done, total_size)
        if progress is not None and progress.enabled:
            progress.update_bytes("Reading", done, total_size, force=True)
    except OSError as exc:
        if progress is not None:
            progress.finish_inline()
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_ARCHIVE_NOT_FOUND: failed to read local archive {src}: {exc}"
        ) from exc
    return h.hexdigest().lower()


_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_DOWNLOAD_RETRY_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0)
_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class _TruncatedDownloadError(OSError):
    """Raised when an HTTP response hits EOF before reaching its declared Content-Length."""


def _parse_content_range(raw: str | None) -> tuple[int, int, int | None] | None:
    if not raw:
        return None
    m = _CONTENT_RANGE_RE.fullmatch(raw.strip())
    if m is None:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = None if m.group(3) == "*" else int(m.group(3))
    if end < start:
        return None
    return start, end, total


def _download_http_to(
    url: str,
    dst: Path,
    *,
    timeout: float = 120.0,
    progress: _ProgressReporter | None = None,
    max_retries: int = 4,
    retry_delays: tuple[float, ...] = _DOWNLOAD_RETRY_DELAYS_S,
) -> str:
    """Stream-download HTTP(S) URL to `dst` with Content-Length check, Range 206 resume & SHA-256."""
    h = hashlib.sha256()
    done = 0
    total_size: int | None = None
    etag: str | None = None
    stage_started = False

    def _reset_state() -> None:
        nonlocal h, done, total_size, etag
        h = hashlib.sha256()
        done = 0
        total_size = None
        etag = None

    for attempt in range(max_retries + 1):
        req_headers: dict[str, str] | None = None
        if done > 0 and total_size is not None and dst.is_file() and dst.stat().st_size == done:
            req_headers = {"Range": f"bytes={done}-"}
            if etag:
                req_headers["If-Range"] = etag
        elif done > 0:
            _reset_state()

        try:
            with _urlopen_http(url, timeout=timeout, headers=req_headers) as resp:
                status = getattr(resp, "status", None)
                if status is None and hasattr(resp, "getcode"):
                    status = resp.getcode()
                resp_headers = resp.headers if hasattr(resp, "headers") else None
                raw_len = resp_headers.get("Content-Length") if resp_headers is not None else None
                parsed_len: int | None = None
                if raw_len is not None:
                    try:
                        val = int(raw_len.strip())
                        if val >= 0:
                            parsed_len = val
                    except ValueError:
                        parsed_len = None

                open_mode = "wb"
                if req_headers is not None and status == 206:
                    cr = _parse_content_range(
                        resp_headers.get("Content-Range") if resp_headers is not None else None
                    )
                    if cr is not None and cr[0] == done and (cr[2] is None or cr[2] == total_size):
                        open_mode = "ab"
                    else:
                        # Server returned unexpected Content-Range; restart cleanly on next attempt
                        _reset_state()
                        raise _TruncatedDownloadError("server returned mismatched Content-Range on resume")
                else:
                    # Fresh 200 download (or server ignored Range and sent full representation)
                    _reset_state()
                    if parsed_len is not None and parsed_len > 0:
                        total_size = parsed_len
                    raw_etag = resp_headers.get("ETag") if resp_headers is not None else None
                    if raw_etag and not raw_etag.strip().startswith("W/"):
                        etag = raw_etag.strip()

                if progress is not None and progress.enabled and not stage_started:
                    progress.begin_stage()
                    progress.update_bytes("Downloading", done, total_size)
                    stage_started = True

                with dst.open(open_mode) as out:
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        done += len(chunk)
                        if progress is not None and progress.enabled:
                            progress.update_bytes("Downloading", done, total_size)

            if total_size is not None and done < total_size:
                raise _TruncatedDownloadError(
                    f"incomplete HTTP stream ({done}/{total_size} bytes received)"
                )
            if total_size is not None and done > total_size:
                _reset_state()
                raise _TruncatedDownloadError(
                    f"HTTP stream exceeded Content-Length ({done}/{total_size} bytes)"
                )

            if progress is not None and progress.enabled:
                progress.update_bytes("Downloading", done, total_size, force=True)
            return h.hexdigest().lower()

        except ToolchainError:
            if progress is not None:
                progress.finish_inline()
            raise
        except _RedirectPolicyError as exc:
            if progress is not None:
                progress.finish_inline()
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_DOWNLOAD_FAILED: failed to download {url!r}: {exc}"
            ) from exc
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                _reset_state()
            elif exc.code not in _RETRYABLE_HTTP_STATUS or attempt >= max_retries:
                if progress is not None:
                    progress.finish_inline()
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_DOWNLOAD_FAILED: failed to download {url!r}: {exc}"
                ) from exc
            if attempt >= max_retries:
                if progress is not None:
                    progress.finish_inline()
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_DOWNLOAD_FAILED: failed to download {url!r}: {exc}"
                ) from exc
            if progress is not None:
                progress.note(
                    f"HTTP {exc.code} while downloading; retrying ({attempt + 1}/{max_retries}) ..."
                )
            delay = retry_delays[min(attempt, len(retry_delays) - 1)] if retry_delays else 0.0
            if delay > 0:
                time.sleep(delay)
        except (_TruncatedDownloadError, urllib.error.URLError, OSError, ValueError) as exc:
            if attempt >= max_retries:
                if progress is not None:
                    progress.finish_inline()
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_DOWNLOAD_FAILED: failed to download {url!r}: {exc}"
                ) from exc
            if progress is not None:
                if done > 0 and total_size:
                    done_mib = done / (1024 * 1024)
                    tot_mib = total_size / (1024 * 1024)
                    progress.note(
                        f"Download interrupted at {done_mib:.1f}/{tot_mib:.1f} MiB; "
                        f"resuming ({attempt + 1}/{max_retries}) ..."
                    )
                else:
                    progress.note(f"Download interrupted ({exc}); retrying ({attempt + 1}/{max_retries}) ...")
            delay = retry_delays[min(attempt, len(retry_delays) - 1)] if retry_delays else 0.0
            if delay > 0:
                time.sleep(delay)

    raise ToolchainError(f"RTLJ_TOOLCHAIN_DOWNLOAD_FAILED: failed to download {url!r}")


# ---------------------------------------------------------------------------
# Safe Tar Extraction, Layout Normalization & Pre-Activation Verification
# ---------------------------------------------------------------------------


def _resolve_virtual_path(
    cur_parts: list[str],
    pending_parts: list[str],
    sym_map: dict[tuple[str, ...], str],
    *,
    label: str,
    max_hops: int = 40,
) -> tuple[str, ...]:
    """Step-by-step virtual symlink resolution rejecting any root escape or symlink loop."""
    cur = list(cur_parts)
    pending = list(pending_parts)
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if not cur:
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: {label} traverses outside archive root"
                )
            cur.pop()
            continue
        cand = (*cur, part)
        if cand in sym_map:
            hops += 1
            if hops > max_hops:
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: {label} exceeds maximum symlink depth"
                )
            hop_target = sym_map[cand]
            if hop_target.startswith(("/", "\\")) or _WIN_DRIVE_RE.match(hop_target):
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: {label} resolves through absolute symlink {hop_target!r}"
                )
            pending = [p for p in hop_target.replace("\\", "/").split("/") if p not in ("", ".")] + pending
        else:
            cur.append(part)
    return tuple(cur)


def _validate_tar_members(tar: tarfile.TarFile, dest_dir: Path) -> None:
    """Reject absolute paths, `..` traversal, special device/FIFO nodes, chained & post-promotion escapes."""
    root_res = dest_dir.resolve()
    members = tar.getmembers()
    sym_map: dict[tuple[str, ...], str] = {}
    member_parts_list: list[tuple[tuple[str, ...], tarfile.TarInfo]] = []

    for member in members:
        mname = member.name
        if not mname or mname in (".", "./"):
            continue
        if mname.startswith("/") or mname.startswith("\\") or _WIN_DRIVE_RE.match(mname):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} uses an absolute path"
            )
        norm_parts = tuple(p for p in mname.replace("\\", "/").split("/") if p not in ("", "."))
        if any(part == ".." for part in norm_parts):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} attempts path traversal ('..')"
            )
        if not norm_parts:
            continue
        if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} is a forbidden special device/FIFO"
            )
        target_path = (root_res / mname).resolve()
        try:
            target_path.relative_to(root_res)
        except ValueError as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} escapes extraction root"
            ) from exc

        # Pre-extraction chained-symlink containment check (defense-in-depth before touching disk)
        live_parent = _resolve_virtual_path(
            [],
            list(norm_parts[:-1]),
            sym_map,
            label=f"parent of archive member {mname!r}",
        )
        live_target = (*live_parent, norm_parts[-1])
        if live_target in sym_map and not member.issym():
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} attempts to overwrite through symlink"
            )

        if member.issym() or member.islnk():
            linkname = member.linkname
            if linkname:
                if linkname.startswith("/") or linkname.startswith("\\") or _WIN_DRIVE_RE.match(linkname):
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: link {mname!r} -> {linkname!r} uses an absolute target"
                    )
                link_base = target_path.parent if member.issym() else root_res
                resolved_link = (link_base / linkname).resolve()
                try:
                    resolved_link.relative_to(root_res)
                except ValueError as exc:
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: link {mname!r} -> {linkname!r} escapes extraction root"
                    ) from exc
                base_parts = list(live_parent) if member.issym() else []
                _resolve_virtual_path(
                    base_parts,
                    [p for p in linkname.replace("\\", "/").split("/") if p not in ("", ".")],
                    sym_map,
                    label=f"link {mname!r} -> {linkname!r}",
                )
            if member.issym():
                sym_map[live_target] = member.linkname or ""

        member_parts_list.append((live_target, member))

    # Determine promoted root in-memory (either flat `bin/` or single top-level directory containing `bin/`)
    has_flat_bin = any(len(parts) >= 2 and parts[0] == "bin" for parts, _ in member_parts_list)
    non_hidden_tops = {parts[0] for parts, _ in member_parts_list if not parts[0].startswith(".")}
    promoted_prefix: str | None = None
    if not has_flat_bin and len(non_hidden_tops) == 1:
        only_top = next(iter(non_hidden_tops))
        if (only_top,) not in sym_map and any(
            len(parts) >= 3 and parts[0] == only_top and parts[1] == "bin" for parts, _ in member_parts_list
        ):
            promoted_prefix = only_top

    promoted_sym_map: dict[tuple[str, ...], str] = {}
    for parts, member in member_parts_list:
        if promoted_prefix is not None:
            if parts[0] != promoted_prefix or len(parts) == 1:
                continue
            rel_parts = parts[1:]
        else:
            rel_parts = parts
        if rel_parts == (_INSTALL_META_FILENAME,):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive contains reserved metadata path {_INSTALL_META_FILENAME!r}"
            )
        if member.issym():
            promoted_sym_map[rel_parts] = member.linkname or ""

    for rel_link, raw_target in promoted_sym_map.items():
        if not raw_target:
            continue
        _resolve_virtual_path(
            list(rel_link[:-1]),
            [p for p in raw_target.replace("\\", "/").split("/") if p not in ("", ".")],
            promoted_sym_map,
            label=f"symlink {'/'.join(rel_link)} -> {raw_target!r}",
        )


def _extract_tar_members_contained(
    tar: tarfile.TarFile,
    dest_dir: Path,
    *,
    members: list[tarfile.TarInfo] | None = None,
    progress: _ProgressReporter | None = None,
) -> None:
    """Fallback per-member contained tar extraction for Python runtimes without `tarfile.data_filter`."""
    root_res = dest_dir.resolve()
    mem_list = members if members is not None else tar.getmembers()
    total = len(mem_list)
    if progress is not None and progress.enabled:
        progress.begin_stage()
        progress.update_count("Extracting", 0, total, unit="entries")
    for idx, member in enumerate(mem_list, start=1):
        mname = member.name
        if not mname or mname in (".", "./"):
            if progress is not None and progress.enabled:
                progress.update_count("Extracting", idx, total, unit="entries")
            continue
        # Use the exact POSIX path passed to `tar.extract` (do not rewrite backslashes)
        rel = Path(mname)
        # Resolve parent live on disk to catch chained symlinks (e.g. `a -> .`, `a/b -> ..`, `b/evil`)
        live_parent = (root_res / rel.parent).resolve()
        try:
            live_parent.relative_to(root_res)
        except ValueError as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: parent of archive member {mname!r} escapes extraction root"
            ) from exc

        target_live = live_parent / rel.name
        try:
            target_live.resolve().relative_to(root_res)
        except ValueError as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} escapes extraction root"
            ) from exc

        if target_live.is_symlink() and not member.issym():
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive member {mname!r} attempts to overwrite through symlink"
            )

        if member.issym():
            linkname = member.linkname
            if linkname:
                if linkname.startswith("/") or linkname.startswith("\\"):
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: symlink {mname!r} -> {linkname!r} uses an absolute target"
                    )
                resolved_link = (live_parent / linkname).resolve()
                try:
                    resolved_link.relative_to(root_res)
                except ValueError as exc:
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: symlink {mname!r} -> {linkname!r} escapes extraction root"
                    ) from exc
        elif member.islnk():
            linkname = member.linkname
            if not linkname or linkname.startswith("/") or linkname.startswith("\\"):
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: hardlink {mname!r} -> {linkname!r} uses an unsafe target"
                )
            raw_target = root_res / Path(linkname)
            resolved_link = raw_target.resolve()
            try:
                resolved_link.relative_to(root_res)
            except ValueError as exc:
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: hardlink {mname!r} -> {linkname!r} escapes extraction root"
                ) from exc
            if raw_target.is_symlink():
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: hardlink {mname!r} -> {linkname!r} targets a symlink"
                )

        # Strip setuid/setgid/sticky bits like stdlib `data_filter`
        member.mode &= 0o777
        if hasattr(tar, "extraction_filter"):
            tar.extract(member, dest_dir, filter=lambda m, _p: m)
        else:
            tar.extract(member, dest_dir)
        if progress is not None and progress.enabled:
            progress.update_count("Extracting", idx, total, unit="entries")
    if progress is not None and progress.enabled:
        progress.update_count("Extracting", total, total, unit="entries", force=True)


def _safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    *,
    progress: _ProgressReporter | None = None,
) -> None:
    filter_err_cls = getattr(tarfile, "FilterError", None)
    try:
        with tarfile.open(archive_path, "r:*") as tar:
            _validate_tar_members(tar, dest_dir)
            members = tar.getmembers()
            if hasattr(tarfile, "data_filter"):
                if progress is not None and progress.enabled:
                    total = len(members)
                    progress.begin_stage()
                    progress.update_count("Extracting", 0, total, unit="entries")

                    def _iter_members():
                        for idx, m in enumerate(members, start=1):
                            yield m
                            progress.update_count("Extracting", idx, total, unit="entries")

                    tar.extractall(dest_dir, members=_iter_members(), filter="data")
                    progress.update_count("Extracting", total, total, unit="entries", force=True)
                else:
                    tar.extractall(dest_dir, filter="data")
            else:
                _extract_tar_members_contained(tar, dest_dir, members=members, progress=progress)
    except ToolchainError:
        if progress is not None:
            progress.finish_inline()
        raise
    except (tarfile.TarError, OSError) as exc:
        if progress is not None:
            progress.finish_inline()
        if filter_err_cls is not None and isinstance(exc, filter_err_cls):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: unsafe archive member rejected: {exc}"
            ) from exc
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_EXTRACT_FAILED: failed to extract archive {archive_path}: {exc}"
        ) from exc


def _verify_symlink_stays_contained(
    root_res: Path,
    rel_link: Path,
    raw_target: str,
    *,
    max_hops: int = 40,
) -> None:
    """Resolve `raw_target` from `rel_link.parent` step-by-step, following symlinks inside `root_res`.

    Rejects any absolute target, symlink loop, or intermediate `..` step that ever exits `root_res`
    (handling both symlink-shortened re-entry escapes and valid symlink-deepened internal paths).
    """
    if os.path.isabs(raw_target):
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: symlink {rel_link} -> {raw_target!r} uses an absolute target"
        )
    cur: list[str] = list(rel_link.parent.parts)
    pending: list[str] = list(Path(raw_target).parts)
    hops = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if not cur:
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: symlink {rel_link} -> {raw_target!r} "
                    "traverses outside promoted toolchain root"
                )
            cur.pop()
            continue
        cand = root_res.joinpath(*cur, part)
        if cand.is_symlink():
            hops += 1
            if hops > max_hops:
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: symlink {rel_link} -> {raw_target!r} "
                    "exceeds maximum symlink depth"
                )
            hop_target = os.readlink(cand)
            if os.path.isabs(hop_target):
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: symlink {rel_link} -> {raw_target!r} "
                    f"resolves through absolute symlink target {hop_target!r}"
                )
            pending = list(Path(hop_target).parts) + pending
        else:
            cur.append(part)


def _verify_extracted_links_contained(tc_root: Path) -> None:
    """Verify every symlink inside `tc_root` stays strictly within `tc_root` at every resolution step."""
    root_res = tc_root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
        dp = Path(dirpath)
        for name in (*dirnames, *filenames):
            p = dp / name
            if p.is_symlink():
                rel_p = p.relative_to(root_res)
                raw_target = os.readlink(p)
                _verify_symlink_stays_contained(root_res, rel_p, raw_target)


def _safe_extract_zip(
    archive_path: Path,
    dest_dir: Path,
    *,
    progress: _ProgressReporter | None = None,
) -> None:
    """Safely extract a ZIP archive with Zip-slip, drive-prefix, symlink, and device-node protection."""
    root_res = dest_dir.resolve()
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = zf.infolist()
            total = len(infos)
            if progress is not None and progress.enabled:
                progress.begin_stage()
                progress.update_count("Extracting", 0, total, unit="files")
            for idx, info in enumerate(infos, start=1):
                raw_name = info.filename
                if not raw_name or raw_name in (".", "./"):
                    if progress is not None and progress.enabled:
                        progress.update_count("Extracting", idx, total, unit="files")
                    continue
                if raw_name.startswith(("/", "\\")) or _WIN_DRIVE_RE.match(raw_name):
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: zip member {raw_name!r} uses an absolute or drive-prefixed path"
                    )
                norm = raw_name.replace("\\", "/")
                parts = [p for p in norm.split("/") if p not in ("", ".")]
                if any(p == ".." for p in parts):
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: zip member {raw_name!r} attempts path traversal ('..')"
                    )
                if not parts:
                    if progress is not None and progress.enabled:
                        progress.update_count("Extracting", idx, total, unit="files")
                    continue
                unix_mode = info.external_attr >> 16
                ftype = stat.S_IFMT(unix_mode)
                if ftype in (stat.S_IFLNK, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFIFO, stat.S_IFSOCK):
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: zip member {raw_name!r} is a forbidden symlink/special file"
                    )
                target_path = root_res.joinpath(*parts)
                try:
                    target_path.resolve().relative_to(root_res)
                except ValueError as exc:
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: zip member {raw_name!r} escapes extraction root"
                    ) from exc

                if info.is_dir() or raw_name.endswith(("/", "\\")):
                    target_path.mkdir(parents=True, exist_ok=True)
                    if progress is not None and progress.enabled:
                        progress.update_count("Extracting", idx, total, unit="files")
                    continue

                target_path.parent.mkdir(parents=True, exist_ok=True)
                if target_path.is_symlink():
                    raise ToolchainError(
                        f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: zip member {raw_name!r} attempts to overwrite through symlink"
                    )
                with zf.open(info, "r") as src_f, target_path.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=65536)
                perm = unix_mode & 0o777
                if perm and os.name == "posix":
                    os.chmod(target_path, perm)
                if progress is not None and progress.enabled:
                    progress.update_count("Extracting", idx, total, unit="files")
            if progress is not None and progress.enabled:
                progress.update_count("Extracting", total, total, unit="files", force=True)
    except ToolchainError:
        if progress is not None:
            progress.finish_inline()
        raise
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        if progress is not None:
            progress.finish_inline()
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_EXTRACT_FAILED: failed to extract zip archive {archive_path}: {exc}"
        ) from exc


def _safe_extract_archive(
    archive_path: Path,
    dest_dir: Path,
    *,
    source_name: str = "",
    progress: _ProgressReporter | None = None,
) -> None:
    """Dispatch archive extraction safely for `.zip` and `.tar.*`/`.tgz` archives."""
    is_zip = source_name.lower().endswith(".zip") or zipfile.is_zipfile(archive_path)
    if is_zip:
        _safe_extract_zip(archive_path, dest_dir, progress=progress)
    else:
        _safe_extract_tar(archive_path, dest_dir, progress=progress)


def _find_staged_bin(tc_root: Path, tool_name: str, *, is_windows: bool) -> Path | None:
    for cname in _candidate_exec_names(tool_name, is_windows=is_windows):
        cand = tc_root / "bin" / cname
        if _is_executable_file(cand):
            return cand
    return None


def _normalize_staged_root(staging_dir: Path, *, plat: str | None = None) -> Path:
    """Locate the normalized toolchain root containing `bin/yosys` and `bin/verilator`."""
    candidates: list[Path] = []
    if (staging_dir / "bin").is_dir():
        candidates.append(staging_dir)
    else:
        children = [c for c in staging_dir.iterdir() if not c.name.startswith(".")]
        if len(children) == 1 and children[0].is_dir() and (children[0] / "bin").is_dir():
            candidates.append(children[0])

    if not candidates:
        raise ToolchainError(
            "RTLJ_TOOLCHAIN_LAYOUT_INVALID: extracted archive does not contain a 'bin/' directory "
            "(nor a single top-level directory containing 'bin/')."
        )
    tc_root = candidates[0]
    _verify_extracted_links_contained(tc_root)
    is_win = plat.startswith("windows") if plat else (os.name == "nt")
    for req in ("yosys", "verilator"):
        if _find_staged_bin(tc_root, req, is_windows=is_win) is None:
            exp_name = f"{req}.exe" if is_win else req
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_LAYOUT_INVALID: extracted toolchain missing executable 'bin/{exp_name}'"
            )
    return tc_root


def _verify_staged_toolchain(
    tc_root: Path,
    *,
    timeout: float = 10.0,
    plat: str | None = None,
) -> tuple[str, str]:
    """Run live smoke checks on staged `yosys` (with `slang_version`) and `verilator` before activation."""
    is_win = plat.startswith("windows") if plat else (os.name == "nt")
    yosys_exe = _find_staged_bin(tc_root, "yosys", is_windows=is_win)
    verilator_exe = _find_staged_bin(tc_root, "verilator", is_windows=is_win)
    if yosys_exe is None:
        raise ToolchainError(f"RTLJ_TOOLCHAIN_LAYOUT_INVALID: missing executable yosys under {tc_root / 'bin'}")
    if verilator_exe is None:
        raise ToolchainError(f"RTLJ_TOOLCHAIN_LAYOUT_INVALID: missing executable verilator under {tc_root / 'bin'}")

    try:
        p_y = subprocess.run(
            [str(yosys_exe), "-q", "-p", "slang_version"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_VERIFY_FAILED: staged yosys smoke check failed to run: {exc}"
        ) from exc
    if p_y.returncode != 0:
        detail = (p_y.stderr or p_y.stdout or "").strip()
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_VERIFY_FAILED: staged yosys failed `slang_version` (rc={p_y.returncode}): {detail}"
        )

    try:
        p_v = subprocess.run(
            [str(verilator_exe), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_VERIFY_FAILED: staged verilator smoke check failed to run: {exc}"
        ) from exc
    if p_v.returncode != 0:
        detail = (p_v.stderr or p_v.stdout or "").strip()
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_VERIFY_FAILED: staged verilator failed `--version` (rc={p_v.returncode}): {detail}"
        )
    return str(yosys_exe), str(verilator_exe)


def _atomic_activate_pointer_file(root: Path, version_name: str) -> Path:
    """Atomically write `<root>/current.txt` pointing to `<version_name>` (Windows fallback without symlink privilege)."""
    ptr_path = root / _CURRENT_PTR_FILENAME
    tmp_ptr = root / f".current.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        tmp_ptr.write_text(f"{version_name}\n", encoding="utf-8")
        os.replace(tmp_ptr, ptr_path)
    except OSError:
        tmp_ptr.unlink(missing_ok=True)
        raise
    return ptr_path


def _atomic_activate_symlink(root: Path, version_name: str) -> Path:
    """Atomically activate `<version_name>` via `<root>/current` symlink (or `current.txt` fallback on Windows)."""
    current_link = root / "current"
    ptr_path = root / _CURRENT_PTR_FILENAME
    tmp_link = root / f".current.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    try:
        if os.name == "nt":
            os.symlink(version_name, tmp_link, target_is_directory=True)
        else:
            os.symlink(version_name, tmp_link)
        os.replace(tmp_link, current_link)
    except OSError:
        if tmp_link.exists() or tmp_link.is_symlink():
            try:
                tmp_link.unlink()
            except OSError:
                pass
        if os.name == "nt":
            if current_link.is_symlink():
                try:
                    current_link.unlink()
                except OSError:
                    pass
            return _atomic_activate_pointer_file(root, version_name)
        raise
    if ptr_path.is_file():
        try:
            ptr_path.unlink()
        except OSError:
            pass
    return current_link


def _read_install_meta(install_dir: Path) -> dict[str, Any] | None:
    meta_path = install_dir / _INSTALL_META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _write_install_meta(
    install_dir: Path,
    *,
    version: str,
    platform_key_val: str,
    sha256: str,
    verified_checksum: bool,
    source: str,
) -> None:
    meta_path = install_dir / _INSTALL_META_FILENAME
    if meta_path.exists() or meta_path.is_symlink():
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: archive contains reserved metadata path {_INSTALL_META_FILENAME!r}"
        )
    payload = {
        "schema_version": 1,
        "version": version,
        "platform": platform_key_val,
        "sha256": sha256,
        "verified_checksum": verified_checksum,
        "source": source,
    }
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(meta_path, flags, 0o644)
    except FileExistsError as exc:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE: reserved metadata path {_INSTALL_META_FILENAME!r} already exists"
        ) from exc
    with os.fdopen(fd, "wb") as f:
        f.write(raw)


# ---------------------------------------------------------------------------
# Public Operations: install / status / env
# ---------------------------------------------------------------------------


_RENAME_RETRY_DELAYS_S: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5, 0.5, 0.8, 1.0, 1.0, 1.5, 2.0)


def _is_transient_dir_lock_error(exc: OSError) -> bool:
    """Return True for transient Windows antivirus/indexer directory-rename locks."""
    if isinstance(exc, PermissionError):
        return True
    winerr = getattr(exc, "winerror", None)
    return winerr in (5, 32, 33)


def _promote_staged_dir(
    src: Path,
    dst: Path,
    *,
    allow_copy_fallback: bool = False,
    progress: _ProgressReporter | None = None,
    retry_delays: tuple[float, ...] = _RENAME_RETRY_DELAYS_S,
) -> None:
    """Promote ``src`` to ``dst`` with retry backoff (and optional copy fallback) for Windows AV locks.

    On Windows, running freshly extracted ``yosys.exe`` / ``verilator.exe`` during staging verification
    frequently triggers real-time antivirus (e.g. Windows Defender) or Search Indexer scans that hold
    brief read handles on files inside ``src``, causing ``os.replace(src, dst)`` to fail with
    ``[WinError 5] Access is denied`` or ``[WinError 32] Sharing violation``.
    """
    last_exc: OSError | None = None
    notified = False
    total_attempts = 1 + len(retry_delays)
    for attempt in range(total_attempts):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_exc = exc
            if not _is_transient_dir_lock_error(exc):
                raise
            if attempt < len(retry_delays):
                if not notified and attempt >= 1 and progress is not None:
                    progress.note("Waiting for OS/antivirus file handle release before activating ...")
                    notified = True
                time.sleep(retry_delays[attempt])

    if allow_copy_fallback and last_exc is not None:
        if progress is not None:
            progress.note("Directory rename still locked by OS/antivirus; activating via copy fallback ...")
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst, ignore_errors=True)
            else:
                try:
                    dst.unlink()
                except OSError:
                    pass
        try:
            shutil.copytree(src, dst, symlinks=True)
            return
        except OSError:
            if dst.exists() and dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst, ignore_errors=True)
            raise

    assert last_exc is not None
    raise last_exc


def install_toolchain(
    *,
    version: str | None = None,
    registry: str | Path | None = None,
    mirror: str | None = None,
    from_archive: str | Path | None = None,
    sha256: str | None = None,
    allow_unverified: bool = False,
    force: bool = False,
    root: Path | None = None,
    platform_override: str | None = None,
    timeout: float = 120.0,
    show_progress: bool = False,
    progress_stream: TextIO | None = None,
) -> ToolchainInstallResult:
    """Install and atomically activate a user-space EDA toolchain."""
    reporter = _ProgressReporter(
        progress_stream if progress_stream is not None else (sys.stderr if show_progress else None)
    )
    plat = platform_override or platform_key()
    tc_root = (root if root is not None else get_toolchain_root()).expanduser().resolve()
    tc_root.mkdir(parents=True, exist_ok=True)

    explicit_sha = _validate_sha256_hex(sha256, label="--sha256") if sha256 is not None else None

    fallback_sources: list[tuple[str, bool]] = []
    source_filename = ""

    if from_archive is not None:
        arch_path = Path(from_archive).expanduser().resolve()
        if not arch_path.is_file():
            raise ToolchainError(f"RTLJ_TOOLCHAIN_ARCHIVE_NOT_FOUND: archive not found: {arch_path}")
        eff_version = _validate_version_token(version or arch_path.stem.replace(".tar", ""))
        expected_sha = explicit_sha
        if registry is not None:
            reg_str = str(registry).strip()
            reg_scheme = _url_scheme(reg_str)
            if reg_scheme is not None and reg_scheme != "file":
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: --from-archive is strictly offline and cannot use "
                    f"non-local --registry scheme {reg_scheme!r} ({reg_str!r}); pass a local manifest path or --sha256."
                )
            if expected_sha is None:
                reg_dict, _ = load_registry(reg_str, timeout=timeout)
                rel = reg_dict.get("releases", {}).get(eff_version, {})
                entry = rel.get(plat) if isinstance(rel, dict) else None
                if isinstance(entry, dict) and entry.get("sha256") is not None:
                    expected_sha = _validate_sha256_hex(
                        entry["sha256"], label=f"registry[{eff_version}][{plat}].sha256"
                    )
        source_desc = str(arch_path)
        source_filename = arch_path.name
        is_http = False
        resolved_src = str(arch_path)
    else:
        reg_dict, reg_base = load_registry(registry, timeout=timeout)
        default_ver = reg_dict.get("default_version")
        eff_version = _validate_version_token(
            version if version is not None else (str(default_ver) if default_ver else "")
        )
        releases = reg_dict["releases"]
        if eff_version not in releases or not isinstance(releases[eff_version], dict):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: version {eff_version!r} not found in registry "
                f"(available: {sorted(releases.keys())})"
            )
        plat_map = releases[eff_version]
        if plat not in plat_map or not isinstance(plat_map[plat], dict):
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_UNSUPPORTED_PLATFORM: platform {plat!r} not available for version {eff_version!r} "
                f"(available: {sorted(plat_map.keys())})"
            )
        entry = plat_map[plat]
        raw_url = entry.get("url")
        filename = entry.get("filename")
        if not isinstance(raw_url, str) or not raw_url:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: missing 'url' for {eff_version}/{plat}"
            )
        if not isinstance(filename, str) or not filename or "/" in filename or "\\" in filename or ".." in filename:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_INVALID_REGISTRY: invalid 'filename' {filename!r} for {eff_version}/{plat}"
            )
        reg_sha = entry.get("sha256")
        expected_sha = explicit_sha
        if expected_sha is None and reg_sha is not None:
            expected_sha = _validate_sha256_hex(reg_sha, label=f"registry[{eff_version}][{plat}].sha256")
        resolved_src, is_http = _resolve_entry_source(
            raw_url, filename=filename, registry_base=reg_base, mirror=mirror
        )
        source_desc = resolved_src
        source_filename = filename

        eff_mirror = mirror.strip() if mirror is not None else os.environ.get("RTLJET_TOOLCHAIN_MIRROR", "").strip()
        raw_fallbacks = entry.get("fallback_urls")
        if not eff_mirror and isinstance(raw_fallbacks, list):
            for fb in raw_fallbacks:
                if isinstance(fb, str) and fb.strip():
                    fb_resolved, fb_is_http = _resolve_entry_source(
                        fb.strip(), filename=filename, registry_base=reg_base, mirror=None
                    )
                    if (fb_resolved, fb_is_http) != (resolved_src, is_http):
                        fallback_sources.append((fb_resolved, fb_is_http))

    if expected_sha is None and not allow_unverified:
        raise ToolchainError(
            f"RTLJ_TOOLCHAIN_UNVERIFIED: no pinned SHA-256 available for {eff_version}/{plat} ({source_desc}). "
            "Provide --sha256 <64-hex>, point --registry to a pinned JSON manifest, or pass --allow-unverified."
        )

    final_dir = tc_root / eff_version
    if final_dir.exists() and not force:
        meta = _read_install_meta(final_dir)
        installed_sha = str(meta.get("sha256", "")).strip().lower() if isinstance(meta, dict) else ""
        installed_plat = str(meta.get("platform", "")).strip() if isinstance(meta, dict) else ""
        installed_source = str(meta.get("source", "")).strip() if isinstance(meta, dict) else ""
        installed_verified = bool(meta.get("verified_checksum", False)) if isinstance(meta, dict) else False

        if installed_plat and installed_plat != plat:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_UNSUPPORTED_PLATFORM: existing installation {eff_version!r} is for "
                f"platform {installed_plat!r}, expected {plat!r}; pass --force to reinstall."
            )
        if expected_sha is not None:
            if not installed_sha or installed_sha != expected_sha:
                raise ToolchainError(
                    f"RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH: existing installation {eff_version!r} has "
                    f"sha256={installed_sha or '<unrecorded>'}, expected {expected_sha}; pass --force to reinstall."
                )
            reused_verified = True
        else:
            reused_verified = installed_verified

        yosys_p, verilator_p = _verify_staged_toolchain(final_dir, plat=plat)
        try:
            current_link = _atomic_activate_symlink(tc_root, eff_version)
        except OSError as exc:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ACTIVATE_FAILED: failed to activate existing toolchain {eff_version!r}: {exc}"
            ) from exc
        reporter.note(f"Reused verified installation {eff_version} ({plat}) at {final_dir}")
        return ToolchainInstallResult(
            version=eff_version,
            platform_key=plat,
            install_dir=final_dir,
            bin_dir=final_dir / "bin",
            current_link=current_link,
            source=installed_source or str(final_dir),
            sha256=installed_sha,
            verified_checksum=reused_verified,
            yosys_path=yosys_p,
            verilator_path=verilator_p,
            reused_existing=True,
        )

    staging_dir = Path(tempfile.mkdtemp(prefix=f".staging_{eff_version}_", dir=str(tc_root)))
    tmp_dl: Path | None = None
    rollback_stash: Path | None = None
    try:
        dl_suffix = ".zip" if source_filename.lower().endswith(".zip") else ".tar"
        fd, tmp_name = tempfile.mkstemp(prefix=f".dl_{eff_version}_", suffix=dl_suffix, dir=str(tc_root))
        os.close(fd)
        tmp_dl = Path(tmp_name)

        candidates = [(resolved_src, is_http), *fallback_sources]
        actual_sha: str | None = None
        last_dl_err: ToolchainError | None = None
        for idx, (cand_src, cand_is_http) in enumerate(candidates):
            try:
                if cand_is_http:
                    reporter.note(f"Downloading {source_filename or eff_version} ({plat}) from {cand_src}")
                    actual_sha = _download_http_to(cand_src, tmp_dl, timeout=timeout, progress=reporter)
                else:
                    local_src = Path(cand_src)
                    if not local_src.is_file():
                        raise ToolchainError(
                            f"RTLJ_TOOLCHAIN_ARCHIVE_NOT_FOUND: local archive not found: {local_src}"
                        )
                    reporter.note(f"Reading local archive {local_src}")
                    actual_sha = _copy_local_to_and_hash(local_src, tmp_dl, progress=reporter)
                source_desc = cand_src
                break
            except ToolchainError as exc:
                if cand_is_http and str(exc).startswith("RTLJ_TOOLCHAIN_DOWNLOAD_FAILED:"):
                    last_dl_err = exc
                    if idx + 1 < len(candidates):
                        next_src = candidates[idx + 1][0]
                        reporter.note(f"Primary download failed ({exc}); falling back to {next_src}")
                    continue
                raise
        if actual_sha is None:
            assert last_dl_err is not None
            raise last_dl_err

        if expected_sha is not None and actual_sha != expected_sha:
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH: SHA-256 mismatch for {source_desc}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        if expected_sha is not None:
            reporter.note(f"SHA-256 verified ({actual_sha[:12]}...)")

        _safe_extract_archive(tmp_dl, staging_dir, source_name=source_filename, progress=reporter)
        normalized_root = _normalize_staged_root(staging_dir, plat=plat)
        reporter.note("Verifying staged yosys (read_slang) and verilator ...")
        yosys_staged, verilator_staged = _verify_staged_toolchain(normalized_root, plat=plat)
        yosys_rel = Path(yosys_staged).relative_to(normalized_root)
        verilator_rel = Path(verilator_staged).relative_to(normalized_root)
        _write_install_meta(
            normalized_root,
            version=eff_version,
            platform_key_val=plat,
            sha256=actual_sha,
            verified_checksum=(expected_sha is not None),
            source=source_desc,
        )

        # Promote normalized_root -> final_dir safely (preserving & restoring old version on any failure)
        reporter.note(f"Activating toolchain {eff_version} ...")
        backup_dir: Path | None = None
        promoted = False
        try:
            if final_dir.exists() or final_dir.is_symlink():
                backup_dir = tc_root / f".backup_{eff_version}_{os.getpid()}_{secrets.token_hex(4)}"
                _promote_staged_dir(final_dir, backup_dir, allow_copy_fallback=False, progress=reporter)
            _promote_staged_dir(
                normalized_root,
                final_dir,
                allow_copy_fallback=(sys.platform == "win32" or plat.startswith("windows-")),
                progress=reporter,
            )
            promoted = True
            current_link = _atomic_activate_symlink(tc_root, eff_version)
        except OSError as exc:
            if promoted and (final_dir.exists() or final_dir.is_symlink()):
                rollback_stash = tc_root / f".rollback_{eff_version}_{os.getpid()}_{secrets.token_hex(4)}"
                try:
                    os.replace(final_dir, rollback_stash)
                except OSError:
                    pass
            if (
                backup_dir is not None
                and (backup_dir.exists() or backup_dir.is_symlink())
                and not (final_dir.exists() or final_dir.is_symlink())
            ):
                try:
                    _promote_staged_dir(backup_dir, final_dir, allow_copy_fallback=False, progress=None)
                except OSError:
                    pass
            raise ToolchainError(
                f"RTLJ_TOOLCHAIN_ACTIVATE_FAILED: failed to activate toolchain {eff_version!r}: {exc}"
            ) from exc
        if backup_dir is not None and (backup_dir.exists() or backup_dir.is_symlink()):
            shutil.rmtree(backup_dir, ignore_errors=True)

        return ToolchainInstallResult(
            version=eff_version,
            platform_key=plat,
            install_dir=final_dir,
            bin_dir=final_dir / "bin",
            current_link=current_link,
            source=source_desc,
            sha256=actual_sha,
            verified_checksum=(expected_sha is not None),
            yosys_path=str(final_dir / yosys_rel),
            verilator_path=str(final_dir / verilator_rel),
            reused_existing=False,
        )
    finally:
        if tmp_dl is not None and tmp_dl.exists():
            try:
                tmp_dl.unlink()
            except OSError:
                pass
        if rollback_stash is not None and (rollback_stash.exists() or rollback_stash.is_symlink()):
            shutil.rmtree(rollback_stash, ignore_errors=True)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _probe_version_line(exe: str, flag: str = "--version") -> str | None:
    try:
        proc = subprocess.run([exe, flag], capture_output=True, text=True, timeout=3.0)
    except (OSError, subprocess.SubprocessError):
        return None
    out = (proc.stdout or proc.stderr or "").strip()
    if not out:
        return None
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return None
    if lines[0].lower().startswith("llvm (http"):
        for ln in lines[1:]:
            if "version" in ln.lower():
                return ln
    return lines[0]


def toolchain_status(*, root: Path | None = None) -> dict[str, Any]:
    """Collect structured status of the managed toolchain and all external tools."""
    tc_root = (root if root is not None else get_toolchain_root()).expanduser()
    active_dir = get_managed_toolchain_dir(root=tc_root)
    active_version: str | None = None
    managed_bin: str | None = None
    if active_dir is not None:
        try:
            active_version = active_dir.resolve().name
        except OSError:
            active_version = active_dir.name
        mbin = get_managed_toolchain_bin(root=tc_root)
        if mbin is not None:
            managed_bin = str(mbin)

    tools_spec = (
        ("yosys", "RTLJET_YOSYS", "-V"),
        ("verilator", "RTLJET_VERILATOR", "--version"),
        ("opt", None, "--version"),
        ("llc", None, "--version"),
        ("llvm-link", None, "--version"),
        ("clang", None, "--version"),
        ("llvm-nm", None, "--version"),
        ("g++", None, "--version"),
        ("make", None, "--version"),
    )
    tools: dict[str, dict[str, Any]] = {}
    for tname, evar, vflag in tools_spec:
        exe, src = resolve_tool_with_source(tname, env_var=evar, root=tc_root)
        ver = _probe_version_line(exe, vflag) if exe else None
        tools[tname] = {"path": exe, "source": src, "version": ver}
        if tname == "yosys":
            if exe:
                from rtljet.frontend.yosys import discover_yosys_slang

                sinfo = discover_yosys_slang(yosys_bin=exe)
                if sinfo.available:
                    slang_path = (
                        "built-in"
                        if sinfo.builtin
                        else (str(sinfo.plugin_path) if sinfo.plugin_path else (sinfo.load_arg or "slang"))
                    )
                    slang_src = (
                        "env"
                        if (sinfo.source == "env" or os.environ.get("RTLJET_YOSYS_SLANG_PLUGIN", "").strip())
                        else src
                    )
                    tools["yosys-slang"] = {
                        "path": slang_path,
                        "source": slang_src,
                        "version": sinfo.slang_version,
                    }
                else:
                    tools["yosys-slang"] = {"path": None, "source": "missing", "version": None}
            else:
                tools["yosys-slang"] = {"path": None, "source": "missing", "version": None}

    hints: list[str] = []
    if tools["yosys"]["path"] is None or tools["verilator"]["path"] is None:
        hints.append(
            "Install the RTLJet toolchain via `rtljet toolchain install` "
            "(or pass `--registry <url_or_path>` / `--from-archive <path>`)."
        )
    elif tools["yosys-slang"]["path"] is None:
        hints.append(
            "Yosys lacks `yosys-slang`; install the managed toolchain via `rtljet toolchain install`."
        )
    if (
        tools["opt"]["path"] is None
        or tools["llc"]["path"] is None
        or tools["llvm-link"]["path"] is None
        or tools["clang"]["path"] is None
    ):
        hints.append(
            "Install LLVM (`opt`/`llc`/`llvm-link`/`clang`) via `rtljet toolchain install` "
            "(or system package manager)."
        )
    if tools["g++"]["path"] is None or tools["make"]["path"] is None:
        hints.append(
            "Install C++ build tools (`g++`/`make`), e.g. `sudo apt install build-essential` "
            "or `rtljet toolchain install` on Windows."
        )

    return {
        "toolchain_root": str(tc_root),
        "active_version": active_version,
        "managed_bin": managed_bin,
        "tools": tools,
        "hints": hints,
    }


def format_toolchain_env(*, shell: str = "sh", root: Path | None = None) -> str:
    """Return a shell command snippet adding the active managed toolchain `bin/` to `PATH`."""
    mbin = get_managed_toolchain_bin(root=root)
    if mbin is None:
        raise ToolchainError(
            "RTLJ_TOOLCHAIN_NOT_INSTALLED: no active managed toolchain found. "
            "Run `rtljet toolchain install` first."
        )
    mbin_str = str(mbin)
    if shell == "sh":
        return f"export PATH={shlex.quote(mbin_str)}:\"$PATH\""
    if shell == "fish":
        return f"fish_add_path -p {shlex.quote(mbin_str)}"
    if shell == "powershell":
        ps_escaped = mbin_str.replace("'", "''")
        return f"$env:PATH = '{ps_escaped};' + $env:PATH"
    if shell == "cmd":
        return f'set "PATH={mbin_str};%PATH%"'
    raise ToolchainError(
        f"RTLJ_TOOLCHAIN_INVALID_SHELL: unsupported shell {shell!r} (expected 'sh', 'fish', 'powershell', or 'cmd')"
    )


__all__ = [
    "DEFAULT_TOOLCHAIN_VERSION",
    "ToolchainError",
    "ToolchainInstallResult",
    "build_default_registry",
    "compute_file_sha256",
    "find_tool",
    "find_verilator",
    "format_toolchain_env",
    "get_managed_toolchain_bin",
    "get_managed_toolchain_dir",
    "get_toolchain_root",
    "install_toolchain",
    "load_registry",
    "platform_key",
    "resolve_tool_with_source",
    "toolchain_status",
]
