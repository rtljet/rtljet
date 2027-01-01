"""Offline test suite for `rtljet.toolchain` and `rtljet toolchain` CLI."""

from __future__ import annotations

import functools
import http.server
import io
import json
import os
import stat
import tarfile
import threading
import zipfile
from pathlib import Path

import pytest

from rtljet.cli import main as cli_main
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import (
    DEFAULT_TOOLCHAIN_VERSION,
    ToolchainError,
    build_default_registry,
    compute_file_sha256,
    find_tool,
    find_verilator,
    format_toolchain_env,
    get_managed_toolchain_bin,
    get_managed_toolchain_dir,
    install_toolchain,
    platform_key,
    resolve_tool_with_source,
    toolchain_status,
)


def _mock_exec_ext() -> str:
    return ".cmd" if os.name == "nt" else ""


def _mock_yosys_payload(*, yosys_rc: int = 0) -> bytes:
    if os.name == "nt":
        lines = [
            "@echo off",
            'if "%~1"=="-V" (echo Yosys 0.72+mock & exit /b 0)',
        ]
        if yosys_rc == 0:
            lines.append("echo slang revision 9.0")
        lines.append(f"exit /b {yosys_rc}")
        return ("\r\n".join(lines) + "\r\n").encode("utf-8")
    return (
        "#!/bin/sh\n"
        'if [ "$1" = "-V" ]; then echo "Yosys 0.72+mock"; exit 0; fi\n'
        f'if [ "{yosys_rc}" = "0" ]; then echo "slang revision 9.0"; fi\n'
        f"exit {yosys_rc}\n"
    ).encode("utf-8")


def _mock_verilator_payload(*, verilator_rc: int = 0) -> bytes:
    if os.name == "nt":
        return (
            "@echo off\r\n"
            f'if "%~1"=="--version" (echo Verilator 5.055 mock & exit /b {verilator_rc})\r\n'
            f"exit /b {verilator_rc}\r\n"
        ).encode("utf-8")
    return (
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "Verilator 5.055 mock"; '
        f"exit {verilator_rc}; fi\n"
        f"exit {verilator_rc}\n"
    ).encode("utf-8")


def _write_mock_exec(path: Path, *, exit_code: int = 0, out_line: str = "") -> Path:
    if os.name == "nt":
        lines = ["@echo off"]
        if out_line:
            lines.append(f"echo {out_line}")
        lines.append(f"exit /b {exit_code}")
        path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    else:
        lines = ["#!/bin/sh"]
        if out_line:
            lines.append(f'echo "{out_line}"')
        lines.append(f"exit {exit_code}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _assert_active_version(tc_home: Path, expected: str) -> None:
    cur_link = tc_home / "current"
    if cur_link.is_symlink():
        assert os.readlink(cur_link) == expected
    else:
        ptr = tc_home / "current.txt"
        assert ptr.is_file(), f"Neither 'current' symlink nor 'current.txt' found under {tc_home}"
        assert ptr.read_text(encoding="utf-8").strip() == expected
    active_dir = get_managed_toolchain_dir(root=tc_home)
    assert active_dir is not None and active_dir.resolve() == (tc_home / expected).resolve()


def _can_create_symlinks(tmp_path: Path) -> bool:
    probe_target = tmp_path / ".sym_probe_target"
    probe_link = tmp_path / ".sym_probe_link"
    try:
        probe_target.mkdir(exist_ok=True)
        if probe_link.exists() or probe_link.is_symlink():
            probe_link.unlink()
        os.symlink(probe_target, probe_link, target_is_directory=True)
        probe_link.unlink()
        probe_target.rmdir()
        return True
    except OSError:
        probe_target.rmdir()
        return False


def _make_mock_archive(
    out_path: Path,
    *,
    top_dir: str = "oss-cad-suite",
    yosys_rc: int = 0,
    verilator_rc: int = 0,
    extra_members: list[tuple[tarfile.TarInfo, bytes | None]] | None = None,
) -> tuple[Path, str]:
    """Create a real `.tgz` archive with executable mock `yosys` & `verilator` scripts."""
    ext = _mock_exec_ext()
    yosys_script = _mock_yosys_payload(yosys_rc=yosys_rc)
    verilator_script = _mock_verilator_payload(verilator_rc=verilator_rc)

    prefix = f"{top_dir}/" if top_dir else ""
    with tarfile.open(out_path, "w:gz") as tar:
        for rel, payload in (
            (f"{prefix}bin/yosys{ext}", yosys_script),
            (f"{prefix}bin/verilator{ext}", verilator_script),
        ):
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(payload)
            ti.mode = 0o755
            tar.addfile(ti, io.BytesIO(payload))
        if extra_members:
            for ti, payload in extra_members:
                if payload is not None:
                    ti.size = len(payload)
                    tar.addfile(ti, io.BytesIO(payload))
                else:
                    tar.addfile(ti)

    return out_path, compute_file_sha256(out_path)


def _write_registry(reg_path: Path, *, version: str, plat: str, filename: str, url: str, sha256: str | None) -> Path:
    reg = {
        "schema_version": 1,
        "default_version": version,
        "releases": {
            version: {
                plat: {
                    "filename": filename,
                    "url": url,
                    "sha256": sha256,
                }
            }
        },
    }
    reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return reg_path


def test_local_registry_file_uri_and_http_install_status_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plat = platform_key()
    tc_home = tmp_path / "tc_home"
    monkeypatch.setenv("RTLJET_TOOLCHAIN_HOME", str(tc_home))
    monkeypatch.delenv("RTLJET_YOSYS", raising=False)
    monkeypatch.delenv("RTLJET_VERILATOR", raising=False)
    monkeypatch.delenv("RTLJET_TOOLCHAIN_DIR", raising=False)
    monkeypatch.delenv("RTLJET_TOOLCHAIN_REGISTRY", raising=False)
    monkeypatch.delenv("RTLJET_TOOLCHAIN_MIRROR", raising=False)

    # 1. Local registry with relative archive URL + pinned SHA-256
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    arch_name = f"oss-cad-suite-{plat}-20261225.tgz"
    arch_path, arch_sha = _make_mock_archive(repo_dir / arch_name)
    reg_path = _write_registry(
        repo_dir / "registry.json",
        version="2026-12-25",
        plat=plat,
        filename=arch_name,
        url=arch_name,
        sha256=arch_sha,
    )

    rc = cli_main(["toolchain", "install", "--registry", str(reg_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "2026-12-25"
    assert payload["verified_checksum"] is True
    assert payload["sha256"] == arch_sha
    assert payload["reused_existing"] is False

    # Verify atomic activation (`current -> 2026-12-25` symlink or `current.txt` pointer on Windows)
    _assert_active_version(tc_home, "2026-12-25")

    # Re-running without --force reuses existing installation idempotently
    res2 = install_toolchain(registry=reg_path.as_uri(), root=tc_home)
    assert res2.reused_existing is True

    # Status & env CLI commands
    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)
    rc_st = cli_main(["toolchain", "status", "--json"])
    assert rc_st == 0
    st = json.loads(capsys.readouterr().out)
    assert st["active_version"] == "2026-12-25"
    assert st["tools"]["yosys"]["source"] == "managed"
    assert st["tools"]["yosys-slang"]["source"] == "managed"
    assert st["tools"]["yosys-slang"]["path"] == "built-in"
    assert st["tools"]["yosys-slang"]["version"] == "slang 9.0 (builtin)"
    assert st["tools"]["verilator"]["source"] == "managed"
    allowed_sources = {"env", "managed", "PATH", "missing"}
    assert all(info["source"] in allowed_sources for info in st["tools"].values())

    active_bin = get_managed_toolchain_bin(root=tc_home)
    assert active_bin is not None
    rc_env = cli_main(["toolchain", "env", "--shell", "sh"])
    assert rc_env == 0
    env_out = capsys.readouterr().out.strip()
    assert env_out.startswith("export PATH=") and str(active_bin) in env_out
    assert "fish_add_path" in format_toolchain_env(shell="fish", root=tc_home)

    # 2. Loopback HTTP registry + HTTP download
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(repo_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        scheme = "http"
        reg_url = f"{scheme}://127.0.0.1:{port}/registry.json"
        tc_http_home = tmp_path / "tc_http_home"
        res_http = install_toolchain(registry=reg_url, root=tc_http_home)
        assert res_http.verified_checksum is True
        assert res_http.sha256 == arch_sha
        http_bin = get_managed_toolchain_bin(root=tc_http_home)
        assert http_bin is not None and (http_bin / f"yosys{_mock_exec_ext()}").is_file()
    finally:
        server.shutdown()
        server.server_close()


def test_mirror_enforces_registry_checksum_and_from_archive_fail_closed(tmp_path: Path) -> None:
    plat = platform_key()
    tc_home = tmp_path / "tc_home"

    # Good archive & registry
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    fname = f"oss-cad-suite-{plat}-20261225.tgz"
    good_arch, good_sha = _make_mock_archive(good_dir / fname)
    reg_path = _write_registry(
        good_dir / "registry.json",
        version="2026-12-25",
        plat=plat,
        filename=fname,
        url=fname,
        sha256=good_sha,
    )

    # Poisoned mirror directory with same filename but tampered content
    bad_mirror = tmp_path / "bad_mirror"
    bad_mirror.mkdir()
    _make_mock_archive(bad_mirror / fname, yosys_rc=0, verilator_rc=1)

    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH"):
        install_toolchain(registry=reg_path, mirror=str(bad_mirror), root=tc_home)
    # Staging dirs must be cleaned up on checksum failure
    assert [p for p in tc_home.iterdir() if p.name.startswith(".staging_")] == []

    # Valid mirror succeeds
    res_m = install_toolchain(registry=reg_path, mirror=str(good_dir), root=tc_home)
    assert res_m.verified_checksum is True

    # --from-archive fail-closed without --sha256 or --allow-unverified
    tc_off = tmp_path / "tc_off"
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_UNVERIFIED"):
        install_toolchain(from_archive=good_arch, version="offline-1", root=tc_off)

    # Wrong --sha256 fails with CHECKSUM_MISMATCH
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH"):
        install_toolchain(from_archive=good_arch, version="offline-1", sha256="0" * 64, root=tc_off)

    # Correct --sha256 succeeds
    res_ok = install_toolchain(from_archive=good_arch, version="offline-1", sha256=good_sha, root=tc_off)
    assert res_ok.verified_checksum is True and res_ok.version == "offline-1"

    # Explicit --allow-unverified succeeds
    res_unv = install_toolchain(from_archive=good_arch, version="offline-2", allow_unverified=True, root=tc_off)
    assert res_unv.verified_checksum is False and res_unv.version == "offline-2"


def test_archive_safety_and_verify_failure_preserve_active_toolchain(tmp_path: Path) -> None:
    tc_home = tmp_path / "tc_home"

    # Install a known-good v1 first
    v1_arch, v1_sha = _make_mock_archive(tmp_path / "v1.tgz")
    install_toolchain(from_archive=v1_arch, version="v1", sha256=v1_sha, root=tc_home)
    _assert_active_version(tc_home, "v1")

    # 1. Tar-slip `../evil.txt` rejected with RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE
    slip_ti = tarfile.TarInfo(name="../evil.txt")
    slip_arch, slip_sha = _make_mock_archive(
        tmp_path / "slip.tgz", extra_members=[(slip_ti, b"pwned")]
    )
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=slip_arch, version="v_slip", sha256=slip_sha, root=tc_home)
    assert not (tc_home / "evil.txt").exists()
    _assert_active_version(tc_home, "v1")

    # 2. Escaping symlink rejected with RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE
    sym_ti = tarfile.TarInfo(name="oss-cad-suite/bin/escape")
    sym_ti.type = tarfile.SYMTYPE
    sym_ti.linkname = "../../../../etc/passwd"
    sym_arch, sym_sha = _make_mock_archive(
        tmp_path / "sym.tgz", extra_members=[(sym_ti, None)]
    )
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=sym_arch, version="v_sym", sha256=sym_sha, root=tc_home)
    _assert_active_version(tc_home, "v1")

    # 3. Smoke check failure (yosys exits 1) rejected with RTLJ_TOOLCHAIN_VERIFY_FAILED & preserves v1
    bad_y_arch, bad_y_sha = _make_mock_archive(tmp_path / "bad_y.tgz", yosys_rc=1)
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_VERIFY_FAILED"):
        install_toolchain(from_archive=bad_y_arch, version="v2", sha256=bad_y_sha, root=tc_home)
    assert not (tc_home / "v2").exists()
    _assert_active_version(tc_home, "v1")


def test_unified_tool_lookup_priority_yosys_and_verilator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ext = _mock_exec_ext()
    tc_home = tmp_path / "tc_home"
    monkeypatch.setenv("RTLJET_TOOLCHAIN_HOME", str(tc_home))
    monkeypatch.delenv("RTLJET_YOSYS", raising=False)
    monkeypatch.delenv("RTLJET_VERILATOR", raising=False)
    monkeypatch.delenv("RTLJET_TOOLCHAIN_DIR", raising=False)

    # Install managed toolchain
    arch, sha = _make_mock_archive(tmp_path / "m.tgz")
    install_toolchain(from_archive=arch, version="managed-1", sha256=sha, root=tc_home)
    mbin = get_managed_toolchain_bin(root=tc_home)
    assert mbin is not None

    # Tier 3: Managed beats system PATH
    y_exe, y_src = resolve_tool_with_source("yosys", env_var="RTLJET_YOSYS")
    v_exe, v_src = resolve_tool_with_source("verilator", env_var="RTLJET_VERILATOR")
    assert y_src == "managed" and find_yosys() == str(mbin / f"yosys{ext}")
    assert v_src == "managed" and find_verilator() == str(mbin / f"verilator{ext}")

    # Tier 2: RTLJET_TOOLCHAIN_DIR beats managed
    custom_dir = tmp_path / "custom_tc"
    (custom_dir / "bin").mkdir(parents=True)
    for t in ("yosys", "verilator"):
        _write_mock_exec(custom_dir / "bin" / f"{t}{ext}")
    monkeypatch.setenv("RTLJET_TOOLCHAIN_DIR", str(custom_dir))
    assert find_yosys() == str(custom_dir / "bin" / f"yosys{ext}")
    assert find_verilator() == str(custom_dir / "bin" / f"verilator{ext}")

    # Tier 1: Explicit RTLJET_YOSYS / RTLJET_VERILATOR beats RTLJET_TOOLCHAIN_DIR and fails fast if invalid
    explicit_y = _write_mock_exec(tmp_path / f"explicit_yosys{ext}")
    explicit_v = _write_mock_exec(tmp_path / f"explicit_verilator{ext}")
    monkeypatch.setenv("RTLJET_YOSYS", str(explicit_y))
    monkeypatch.setenv("RTLJET_VERILATOR", str(explicit_v))
    assert find_yosys() == str(explicit_y)
    assert find_verilator() == str(explicit_v)

    monkeypatch.setenv("RTLJET_YOSYS", str(tmp_path / f"does_not_exist_yosys{ext}"))
    monkeypatch.setenv("RTLJET_VERILATOR", str(tmp_path / f"does_not_exist_verilator{ext}"))
    assert find_yosys() is None
    assert find_verilator() is None

    # Tier 1 non-executable regular file & directory must fail fast (never fall back)
    non_exec = tmp_path / "not_exec_yosys"
    non_exec.write_text("not executable\n", encoding="utf-8")
    if os.name != "nt":
        non_exec.chmod(0o644)
    monkeypatch.setenv("RTLJET_YOSYS", str(non_exec))
    monkeypatch.setenv("RTLJET_VERILATOR", str(tmp_path))  # directory
    assert resolve_tool_with_source("yosys", env_var="RTLJET_YOSYS") == (None, "missing")
    assert resolve_tool_with_source("verilator", env_var="RTLJET_VERILATOR") == (None, "missing")
    assert find_yosys() is None
    assert find_verilator() is None

    # Tier 1 relative `./yosys` and symlink-parent `link/../tool` must stay absolute without lexical `..` collapse
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RTLJET_YOSYS", f"./explicit_yosys{ext}")
    monkeypatch.setenv("RTLJET_VERILATOR", f"./explicit_verilator{ext}")
    y_rel, y_rel_src = resolve_tool_with_source("yosys", env_var="RTLJET_YOSYS")
    v_rel, v_rel_src = resolve_tool_with_source("verilator", env_var="RTLJET_VERILATOR")
    assert y_rel_src == "env" and Path(y_rel or "").resolve() == explicit_y.resolve()
    assert v_rel_src == "env" and Path(v_rel or "").resolve() == explicit_v.resolve()

    real_parent = tmp_path / "real_parent"
    real_sub = real_parent / "sub"
    real_sub.mkdir(parents=True)
    real_tool = _write_mock_exec(real_parent / f"yosys{ext}")
    _write_mock_exec(tmp_path / f"yosys{ext}", exit_code=1)
    # POSIX resolves symlinks before `..` (`sym_sub/../yosys` -> `real_parent/yosys`), whereas
    # Windows Win32/NTFS collapses `..` lexically before symlink traversal (`sym_sub\..\yosys` -> `tmp_path\yosys`).
    if os.name != "nt" and _can_create_symlinks(tmp_path):
        sym_sub = tmp_path / "sym_sub"
        os.symlink(real_sub, sym_sub, target_is_directory=True)
        monkeypatch.setenv("RTLJET_YOSYS", f"sym_sub/../yosys{ext}")
        y_sym, y_sym_src = resolve_tool_with_source("yosys", env_var="RTLJET_YOSYS")
        assert y_sym_src == "env"
        assert y_sym is not None and os.path.isabs(y_sym)
        assert Path(y_sym).resolve() == real_tool.resolve()
    else:
        monkeypatch.setenv("RTLJET_YOSYS", f"real_parent/sub/../yosys{ext}")
        y_dotdot, y_dotdot_src = resolve_tool_with_source("yosys", env_var="RTLJET_YOSYS")
        assert y_dotdot_src == "env"
        assert y_dotdot is not None and os.path.isabs(y_dotdot)
        assert Path(y_dotdot).resolve() == real_tool.resolve()


def test_reused_existing_enforces_checksum_and_provenance(tmp_path: Path) -> None:
    tc_home = tmp_path / "tc_home"
    arch1, sha1 = _make_mock_archive(tmp_path / "v1_a.tgz")
    arch2, sha2 = _make_mock_archive(tmp_path / "v1_b.tgz", extra_members=[(tarfile.TarInfo("oss-cad-suite/marker"), b"b")])
    assert sha1 != sha2

    res1 = install_toolchain(from_archive=arch1, version="v1", sha256=sha1, root=tc_home)
    assert res1.verified_checksum is True and res1.sha256 == sha1

    # Reusing with a mismatched pinned SHA-256 must fail closed
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH"):
        install_toolchain(from_archive=arch2, version="v1", sha256=sha2, root=tc_home)

    # Reusing with matching SHA-256 succeeds and reports installed provenance
    res_reuse = install_toolchain(from_archive=arch1, version="v1", sha256=sha1, root=tc_home)
    assert res_reuse.reused_existing is True
    assert res_reuse.verified_checksum is True
    assert res_reuse.sha256 == sha1
    assert res_reuse.source == str(arch1.resolve())

    # Removing provenance metadata causes pinned reuse to fail closed
    (tc_home / "v1" / ".rtljet-toolchain.json").unlink()
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH"):
        install_toolchain(from_archive=arch1, version="v1", sha256=sha1, root=tc_home)

    # Unverified install reused with --allow-unverified must report verified_checksum=False
    res_unv = install_toolchain(from_archive=arch1, version="v_unv", allow_unverified=True, root=tc_home)
    assert res_unv.verified_checksum is False and res_unv.sha256 == sha1
    res_unv2 = install_toolchain(from_archive=arch2, version="v_unv", allow_unverified=True, root=tc_home)
    assert res_unv2.reused_existing is True
    assert res_unv2.verified_checksum is False
    assert res_unv2.sha256 == sha1


def test_chained_symlink_and_post_promotion_escape_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tc_home = tmp_path / "tc_home"

    # 1. Chained symlink attack: a -> ., a/b -> .., a/b/evil.txt
    sym_a = tarfile.TarInfo(name="a")
    sym_a.type = tarfile.SYMTYPE
    sym_a.linkname = "."
    sym_ab = tarfile.TarInfo(name="a/b")
    sym_ab.type = tarfile.SYMTYPE
    sym_ab.linkname = ".."
    evil_file = tarfile.TarInfo(name="a/b/evil.txt")
    chained_arch, chained_sha = _make_mock_archive(
        tmp_path / "chained.tgz",
        extra_members=[(sym_a, None), (sym_ab, None), (evil_file, b"pwned")],
    )

    # Test with current runtime (data_filter on Python 3.12+)
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=chained_arch, version="v_chain_modern", sha256=chained_sha, root=tc_home)
    assert not (tc_home / "evil.txt").exists()

    # Test fallback member-by-member path (simulating Python 3.10/3.11 without data_filter)
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=chained_arch, version="v_chain_legacy", sha256=chained_sha, root=tc_home)
    assert not (tc_home / "evil.txt").exists()

    # 2. Symlink valid inside staging dir, but escaping after promoting single top-level `oss-cad-suite/`
    esc_promo = tarfile.TarInfo(name="oss-cad-suite/bin/promo_esc")
    esc_promo.type = tarfile.SYMTYPE
    esc_promo.linkname = "../../sibling_outside_promoted_root"
    promo_arch, promo_sha = _make_mock_archive(
        tmp_path / "promo_esc.tgz",
        extra_members=[(esc_promo, None)],
    )
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=promo_arch, version="v_promo_esc", sha256=promo_sha, root=tc_home)

    # 3. Symlink leaving promoted dir and re-entering via staging name (`../../oss-cad-suite/bin/yosys`)
    reenter = tarfile.TarInfo(name="oss-cad-suite/bin/reenter")
    reenter.type = tarfile.SYMTYPE
    reenter.linkname = "../../oss-cad-suite/bin/yosys"
    reenter_arch, reenter_sha = _make_mock_archive(
        tmp_path / "reenter.tgz",
        extra_members=[(reenter, None)],
    )
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=reenter_arch, version="v_reenter", sha256=reenter_sha, root=tc_home)

    # 3b. Symlink re-entering via an intermediate depth-shortening symlink (`d/sub/up -> ../..`, `d/sub/esc -> up/../oss-cad-suite/bin/yosys`)
    d_up = tarfile.TarInfo(name="oss-cad-suite/d/sub/up")
    d_up.type = tarfile.SYMTYPE
    d_up.linkname = "../.."
    d_esc = tarfile.TarInfo(name="oss-cad-suite/d/sub/esc")
    d_esc.type = tarfile.SYMTYPE
    d_esc.linkname = "up/../oss-cad-suite/bin/yosys"
    d_dir1 = tarfile.TarInfo(name="oss-cad-suite/d")
    d_dir1.type = tarfile.DIRTYPE
    d_dir1.mode = 0o755
    d_dir2 = tarfile.TarInfo(name="oss-cad-suite/d/sub")
    d_dir2.type = tarfile.DIRTYPE
    d_dir2.mode = 0o755
    reenter2_arch, reenter2_sha = _make_mock_archive(
        tmp_path / "reenter_via_sym.tgz",
        extra_members=[(d_dir1, None), (d_dir2, None), (d_up, None), (d_esc, None)],
    )
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=reenter2_arch, version="v_reenter2", sha256=reenter2_sha, root=tc_home)

    # 3c. Valid internal symlink that deepens depth before walking `..` (`a/deep -> b/c/d`, `a/ok -> deep/../../../target.txt`)
    # Passes staging `data_filter` (depth 2+1-3=0 in staging) and stays inside promoted root (depth 1+3-3=1 via `a/deep`),
    # whereas naive lexical counting from `a/` (depth 1+1-3=-1) would falsely reject it.
    a_b = tarfile.TarInfo(name="oss-cad-suite/a/b/c/d")
    a_b.type = tarfile.DIRTYPE
    a_b.mode = 0o755
    a_target = tarfile.TarInfo(name="oss-cad-suite/a/target.txt")
    a_target.mode = 0o644
    a_deep = tarfile.TarInfo(name="oss-cad-suite/a/deep")
    a_deep.type = tarfile.SYMTYPE
    a_deep.linkname = "b/c/d"
    a_ok = tarfile.TarInfo(name="oss-cad-suite/a/ok")
    a_ok.type = tarfile.SYMTYPE
    a_ok.linkname = "deep/../../../target.txt"
    valid_deep_arch, valid_deep_sha = _make_mock_archive(
        tmp_path / "valid_deep.tgz",
        extra_members=[(a_b, None), (a_target, b"deep-ok"), (a_deep, None), (a_ok, None)],
    )
    if _can_create_symlinks(tmp_path):
        res_valid_deep = install_toolchain(
            from_archive=valid_deep_arch, version="v_valid_deep", sha256=valid_deep_sha, root=tc_home
        )
        assert res_valid_deep.version == "v_valid_deep"
        ok_link = res_valid_deep.install_dir / "a" / "ok"
        assert ok_link.is_symlink()
        if os.name != "nt":
            assert ok_link.read_text(encoding="utf-8") == "deep-ok"
        else:
            # Windows NTFS cannot dereference POSIX symlink-before-`..` links (`deep/../../../target.txt`)
            # materialized by tarfile; verify the validated link and target file were preserved intact.
            assert os.readlink(ok_link).replace("\\", "/") == "deep/../../../target.txt"
            assert (res_valid_deep.install_dir / "a" / "target.txt").read_text(encoding="utf-8") == "deep-ok"
    else:
        # Unprivileged Windows cannot materialize NTFS symlinks on disk; validate the exact
        # pre-extraction tar validator directly so valid deep internal links pass without error.
        import rtljet.toolchain as tc_mod

        with tarfile.open(valid_deep_arch, "r:*") as tar:
            tc_mod._validate_tar_members(tar, tmp_path / "virtual_stage")

    # 4. Archive containing reserved `.rtljet-toolchain.json` symlink/file aliasing an executable is rejected
    meta_sym = tarfile.TarInfo(name="oss-cad-suite/.rtljet-toolchain.json")
    meta_sym.type = tarfile.SYMTYPE
    meta_sym.linkname = "bin/yosys"
    meta_arch, meta_sha = _make_mock_archive(
        tmp_path / "meta_sym.tgz",
        extra_members=[(meta_sym, None)],
    )
    with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
        install_toolchain(from_archive=meta_arch, version="v_meta_sym", sha256=meta_sha, root=tc_home)


def test_http_scheme_allowlist_redirects_and_offline_from_archive(tmp_path: Path) -> None:
    plat = platform_key()
    tc_home = tmp_path / "tc_home"

    # Prepare directories for redirected HTTP registry + root-relative archive path
    web_root = tmp_path / "web"
    (web_root / "new").mkdir(parents=True)
    (web_root / "archives").mkdir(parents=True)
    fname = f"oss-cad-suite-{plat}-20261225.tgz"
    arch_path, arch_sha = _make_mock_archive(web_root / "archives" / fname)

    # Root-relative URL `/archives/<fname>` in redirected registry
    _write_registry(
        web_root / "new" / "registry.json",
        version="2026-12-25",
        plat=plat,
        filename=fname,
        url=f"/archives/{fname}",
        sha256=arch_sha,
    )
    # Disallowed `file://` entry inside HTTP registry
    _write_registry(
        web_root / "new" / "bad_file_entry.json",
        version="2026-12-25",
        plat=plat,
        filename=fname,
        url=arch_path.as_uri(),
        sha256=arch_sha,
    )
    # Archive URL that redirects to `ftp://` or malformed URL
    _write_registry(
        web_root / "new" / "redir_arch_ftp.json",
        version="2026-12-25",
        plat=plat,
        filename=fname,
        url="/redir_ftp",
        sha256=arch_sha,
    )
    _write_registry(
        web_root / "new" / "redir_arch_malformed.json",
        version="2026-12-25",
        plat=plat,
        filename=fname,
        url="/redir_malformed",
        sha256=arch_sha,
    )

    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(web_root), **kwargs)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/old/registry.json":
                self.send_response(302)
                self.send_header("Location", "/new/registry.json")
                self.end_headers()
                return
            if self.path == "/redir_ftp":
                self.send_response(302)
                self.send_header("Location", "ftp://127.0.0.1/evil.tgz")
                self.end_headers()
                return
            if self.path == "/redir_malformed":
                self.send_response(302)
                self.send_header("Location", "http://[bad")
                self.end_headers()
                return
            super().do_GET()

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        # 1. Redirected HTTP registry + root-relative archive URL succeeds
        res = install_toolchain(registry=f"{base_url}/old/registry.json", root=tc_home)
        assert res.verified_checksum is True and res.sha256 == arch_sha

        # 2. HTTP redirect to ftp:// or malformed Location is rejected (both registry and archive download)
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_INVALID_REGISTRY"):
            install_toolchain(registry=f"{base_url}/redir_ftp", root=tmp_path / "tc_ftp")
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_DOWNLOAD_FAILED"):
            install_toolchain(registry=f"{base_url}/new/redir_arch_ftp.json", root=tmp_path / "tc_arch_ftp")
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_INVALID_REGISTRY"):
            install_toolchain(registry=f"{base_url}/redir_malformed", root=tmp_path / "tc_malformed_reg")
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_DOWNLOAD_FAILED"):
            install_toolchain(
                registry=f"{base_url}/new/redir_arch_malformed.json", root=tmp_path / "tc_malformed_arch"
            )

        # 3. HTTP registry pointing to file:// is rejected
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_INVALID_REGISTRY"):
            install_toolchain(registry=f"{base_url}/new/bad_file_entry.json", root=tmp_path / "tc_bad_entry")

        # 4. --from-archive rejects remote, non-file, or malformed URL schemes even with --sha256
        for bad_reg in (f"{base_url}/old/registry.json", "data:text/plain,hello", "http://[bad"):
            with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_INVALID_REGISTRY"):
                install_toolchain(
                    from_archive=arch_path,
                    version="offline-strict",
                    registry=bad_reg,
                    sha256=arch_sha,
                    root=tmp_path / "tc_offline_reject",
                )
        # Non-HTTP/file scheme without `://` or malformed URL is also rejected by load_registry
        for bad_reg in ("data:text/plain,hello", "http://[bad"):
            with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_INVALID_REGISTRY"):
                install_toolchain(registry=bad_reg, root=tmp_path / "tc_data_reg")
    finally:
        server.shutdown()
        server.server_close()


def test_reserved_version_current_and_force_rollback_on_activate_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet.toolchain as tc_mod

    ext = _mock_exec_ext()
    tc_home = tmp_path / "tc_home"
    v1_arch, v1_sha = _make_mock_archive(tmp_path / "v1.tgz")
    v1_new_arch, v1_new_sha = _make_mock_archive(
        tmp_path / "v1_new.tgz",
        extra_members=[(tarfile.TarInfo("oss-cad-suite/new_marker"), b"new")],
    )
    install_toolchain(from_archive=v1_arch, version="v1", sha256=v1_sha, root=tc_home)
    _assert_active_version(tc_home, "v1")

    # Reserved version name `current` (case-insensitive) must be rejected
    for bad_ver in ("current", "CURRENT"):
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_INVALID_REGISTRY"):
            install_toolchain(from_archive=v1_arch, version=bad_ver, sha256=v1_sha, root=tc_home)
    _assert_active_version(tc_home, "v1")

    # Activation failure during --force must roll back cleanly for BOTH wrapped and flat archive layouts
    v1_flat_arch, v1_flat_sha = _make_mock_archive(
        tmp_path / "v1_flat.tgz",
        top_dir="",
        extra_members=[(tarfile.TarInfo("flat_marker"), b"flat")],
    )

    def _boom(_root: Path, _ver: str) -> Path:
        raise OSError("simulated symlink replace failure")

    monkeypatch.setattr(tc_mod, "_atomic_activate_symlink", _boom)
    for bad_arch, bad_sha, marker_name in (
        (v1_new_arch, v1_new_sha, "new_marker"),
        (v1_flat_arch, v1_flat_sha, "flat_marker"),
    ):
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ACTIVATE_FAILED"):
            install_toolchain(from_archive=bad_arch, version="v1", sha256=bad_sha, force=True, root=tc_home)
        # Original v1 is restored, current still points to v1, no temp dirs left
        assert not (tc_home / "v1" / marker_name).exists()
        assert (tc_home / "v1" / "bin" / f"yosys{ext}").is_file()
        _assert_active_version(tc_home, "v1")
        assert [
            p for p in tc_home.iterdir() if p.name.startswith((".staging_", ".backup_", ".dl_", ".rollback_"))
        ] == []


def test_status_reports_env_source_for_yosys_plugin_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet.frontend.yosys as yosys_mod
    from rtljet.frontend.yosys import SlangPluginInfo

    tc_home = tmp_path / "tc_home"
    arch, sha = _make_mock_archive(tmp_path / "m.tgz")
    install_toolchain(from_archive=arch, version="v1", sha256=sha, root=tc_home)

    monkeypatch.delenv("RTLJET_YOSYS", raising=False)
    monkeypatch.delenv("RTLJET_VERILATOR", raising=False)
    monkeypatch.delenv("RTLJET_TOOLCHAIN_DIR", raising=False)
    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)
    monkeypatch.setenv("RTLJET_TOOLCHAIN_HOME", str(tc_home))

    fake_so = tmp_path / "custom_plugins" / "slang.so"
    monkeypatch.setattr(
        yosys_mod,
        "discover_yosys_slang",
        lambda *, yosys_bin=None, timeout=5.0: SlangPluginInfo(
            available=True,
            builtin=False,
            load_arg=str(fake_so),
            plugin_path=fake_so,
            slang_version="slang 9.0 (external)",
            yosys_version="Yosys 0.72+mock",
            error=None,
            source="env",
        ),
    )
    st = toolchain_status(root=tc_home)
    assert st["tools"]["yosys"]["source"] == "managed"
    assert st["tools"]["yosys-slang"]["source"] == "env"
    assert st["tools"]["yosys-slang"]["path"] == str(fake_so)


def _make_mock_zip_archive(
    out_path: Path,
    *,
    top_dir: str = "rtljet-toolchain-windows-x64-2026-12-31",
    exe_suffix: str | None = None,
    extra_entries: list[tuple[str, bytes, int]] | None = None,
) -> tuple[Path, str]:
    """Create a `.zip` archive with mock executable scripts for offline ZIP/Windows tests."""
    suf = exe_suffix if exe_suffix is not None else (".cmd" if os.name == "nt" else ".exe")
    yosys_script = _mock_yosys_payload(yosys_rc=0)
    verilator_script = _mock_verilator_payload(verilator_rc=0)
    prefix = f"{top_dir}/" if top_dir else ""
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, payload in (
            (f"{prefix}bin/yosys{suf}", yosys_script),
            (f"{prefix}bin/verilator{suf}", verilator_script),
        ):
            zi = zipfile.ZipInfo(rel)
            zi.external_attr = (stat.S_IFREG | 0o755) << 16
            zf.writestr(zi, payload)
        if extra_entries:
            for name, payload, mode in extra_entries:
                zi = zipfile.ZipInfo(name)
                zi.external_attr = mode << 16
                zf.writestr(zi, payload)
    return out_path, compute_file_sha256(out_path)


def test_default_registry_pinned_dual_platform_and_platform_key() -> None:
    reg = build_default_registry()
    assert reg["schema_version"] == 1
    assert reg["default_version"] == DEFAULT_TOOLCHAIN_VERSION == "2026-12-31"
    rel = reg["releases"][DEFAULT_TOOLCHAIN_VERSION]
    assert set(rel.keys()) == {"linux-x64", "windows-x64"}
    assert rel["linux-x64"]["url"].startswith("https://dl.rtljet.com/toolchain/2026-12-31/")
    assert rel["linux-x64"]["fallback_urls"][0].startswith(
        "https://github.com/rtljet/rtljet-toolchain/releases/download/2026-12-31/"
    )
    assert rel["linux-x64"]["sha256"] == "5be52e2bb6ce2c606ee511210643a7fcbabb974fe39d046d641a632376842729"
    assert rel["windows-x64"]["filename"].endswith(".zip")
    assert rel["windows-x64"]["url"].startswith("https://dl.rtljet.com/toolchain/2026-12-31/")
    assert rel["windows-x64"]["fallback_urls"][0].startswith(
        "https://github.com/rtljet/rtljet-toolchain/releases/download/2026-12-31/"
    )
    assert rel["windows-x64"]["sha256"] == "cdfb86990835924f031fcf0e6dc18b0116d3bb8ab9b1d707335797b5abcc92c9"

    assert platform_key(sys_platform="win32", machine="AMD64") == "windows-x64"
    assert platform_key(sys_platform="linux", machine="x86_64") == "linux-x64"
    assert platform_key(sys_platform="darwin", machine="arm64") == "darwin-arm64"


def test_http_fallback_urls_and_zip_sandbox_security(tmp_path: Path) -> None:
    plat = platform_key()
    web_root = tmp_path / "web"
    (web_root / "fallback").mkdir(parents=True)
    fname = f"rtljet-toolchain-{plat}-2026-12-31.tgz"
    _, good_sha = _make_mock_archive(web_root / "fallback" / fname)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        reg = {
            "schema_version": 1,
            "default_version": "2026-12-31",
            "releases": {
                "2026-12-31": {
                    plat: {
                        "filename": fname,
                        "url": f"{base_url}/primary-404/{fname}",
                        "fallback_urls": [f"{base_url}/fallback/{fname}"],
                        "sha256": good_sha,
                    }
                }
            },
        }
        reg_path = tmp_path / "fallback_reg.json"
        reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")

        tc_home = tmp_path / "tc_fb"
        res = install_toolchain(registry=reg_path, root=tc_home)
        assert res.verified_checksum is True
        assert res.sha256 == good_sha
        assert res.source == f"{base_url}/fallback/{fname}"
    finally:
        server.shutdown()
        server.server_close()

    # Valid Windows-style `.zip` installation
    win_zip, win_sha = _make_mock_zip_archive(tmp_path / "win.zip")
    tc_zip = tmp_path / "tc_zip"
    res_z = install_toolchain(
        from_archive=win_zip,
        version="2026-12-31",
        sha256=win_sha,
        platform_override="windows-x64",
        root=tc_zip,
    )
    assert res_z.verified_checksum is True
    assert res_z.yosys_path.endswith(("yosys.exe", "yosys.cmd"))
    assert res_z.verilator_path.endswith(("verilator.exe", "verilator.cmd"))

    # Zip-slip / absolute / drive-prefix / symlink members must all fail closed
    for label, bad_entry in (
        ("traversal", ("../evil.txt", b"pwned", stat.S_IFREG | 0o644)),
        ("abs", ("/etc/evil.txt", b"pwned", stat.S_IFREG | 0o644)),
        ("drive", ("C:\\evil.txt", b"pwned", stat.S_IFREG | 0o644)),
        ("symlink", ("rtljet-toolchain-windows-x64-2026-12-31/bin/link", b"../../etc/passwd", stat.S_IFLNK | 0o777)),
    ):
        bad_zip, bad_sha = _make_mock_zip_archive(
            tmp_path / f"bad_{label}.zip",
            extra_entries=[bad_entry],
        )
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_ARCHIVE_UNSAFE"):
            install_toolchain(
                from_archive=bad_zip,
                version=f"v_{label}",
                sha256=bad_sha,
                platform_override="windows-x64",
                root=tc_zip,
            )


def test_pointer_file_activation_shells_and_windows_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet.toolchain as tc_mod
    from rtljet.frontend.filelist import is_verilator_tool_dep, parse_makefile_deps
    from rtljet.repro.verilator import _has_make_unsafe_chars
    from rtljet.verify.cpu_runner import _host_clang_target_flags

    # Simulate Windows `current.txt` pointer file activation without `current` symlink
    ext = _mock_exec_ext()
    tc_home = tmp_path / "tc_ptr"
    v_bin = tc_home / "2026-12-31" / "bin"
    v_bin.mkdir(parents=True)
    for tname in ("yosys", "verilator", "opt", "llc", "llvm-link", "clang", "llvm-nm"):
        _write_mock_exec(v_bin / f"{tname}{ext}", out_line="mock 1.0")

    ptr = tc_mod._atomic_activate_pointer_file(tc_home, "2026-12-31")
    assert ptr == tc_home / "current.txt"
    assert get_managed_toolchain_dir(root=tc_home) == tc_home / "2026-12-31"
    assert get_managed_toolchain_bin(root=tc_home) == v_bin

    monkeypatch.setenv("RTLJET_TOOLCHAIN_HOME", str(tc_home))
    monkeypatch.delenv("RTLJET_TOOLCHAIN_DIR", raising=False)
    for tname in ("opt", "llc", "llvm-link", "clang", "llvm-nm"):
        exe, src = resolve_tool_with_source(tname, root=tc_home)
        assert src == "managed" and exe == str(v_bin / f"{tname}{ext}")
        assert find_tool(tname, root=tc_home) == str(v_bin / f"{tname}{ext}")

    st = toolchain_status(root=tc_home)
    assert st["active_version"] == "2026-12-31"
    assert st["tools"]["clang"]["source"] == "managed"
    assert st["tools"]["llvm-nm"]["source"] == "managed"

    ps_env = format_toolchain_env(shell="powershell", root=tc_home)
    cmd_env = format_toolchain_env(shell="cmd", root=tc_home)
    assert "$env:PATH =" in ps_env and str(v_bin) in ps_env
    assert 'set "PATH=' in cmd_env and str(v_bin) in cmd_env

    # Windows depfile drive-letter handling
    deps = parse_makefile_deps("C:\\work\\out.json: C:\\rtl\\dut.sv D:/inc/defs.vh\n")
    assert deps == ["C:\\rtl\\dut.sv", "D:/inc/defs.vh"]

    # Windows drive-letter exemption in GNU Make path check
    assert not _has_make_unsafe_chars("C:\\Users\\runner\\vbuild")
    assert not _has_make_unsafe_chars("D:/work/obj_dir")
    assert _has_make_unsafe_chars("C:\\Users\\John Doe\\vbuild")
    assert _has_make_unsafe_chars("C:\\Users\\bad:colon\\vbuild")

    # Verilator `.exe` and isolated UCRT64 share dir dep filtering
    fake_vexe = tmp_path / "tc" / "bin" / "verilator.exe"
    fake_vshare_hdr = tmp_path / "tc" / "opt" / "ucrt64" / "share" / "verilator" / "include" / "verilated.h"
    fake_vexe.parent.mkdir(parents=True)
    fake_vshare_hdr.parent.mkdir(parents=True)
    fake_vexe.write_bytes(b"MZ")
    fake_vshare_hdr.write_text("// hdr\n", encoding="utf-8")
    assert is_verilator_tool_dep(str(fake_vexe), verilator_exe=str(fake_vexe))
    assert is_verilator_tool_dep(str(fake_vshare_hdr), verilator_exe=str(fake_vexe))

    # Windows Host COFF target flag alignment
    monkeypatch.setattr("rtljet.verify.cpu_runner.sys.platform", "win32")
    assert _host_clang_target_flags() == ["--target=x86_64-w64-mingw32"]
    monkeypatch.setattr("rtljet.verify.cpu_runner.sys.platform", "linux")
    assert _host_clang_target_flags() == []


def test_install_progress_reporting_ascii_tty_and_non_tty(tmp_path: Path) -> None:
    plat = platform_key()
    web_root = tmp_path / "web"
    (web_root / "fallback").mkdir(parents=True)
    fname = f"rtljet-toolchain-{plat}-2026-12-31.tgz"
    _, good_sha = _make_mock_archive(web_root / "fallback" / fname)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        reg = {
            "schema_version": 1,
            "default_version": "2026-12-31",
            "releases": {
                "2026-12-31": {
                    plat: {
                        "filename": fname,
                        "url": f"{base_url}/missing/{fname}",
                        "fallback_urls": [f"{base_url}/fallback/{fname}"],
                        "sha256": good_sha,
                    }
                }
            },
        }
        reg_path = tmp_path / "prog_reg.json"
        reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")

        # 1. Non-TTY stream (CI / redirected log): emits milestone lines + fallback notice
        buf_plain = io.StringIO()
        install_toolchain(
            registry=reg_path,
            root=tmp_path / "tc_plain",
            show_progress=True,
            progress_stream=buf_plain,
        )
        out_plain = buf_plain.getvalue()
        assert out_plain.encode("ascii")  # Safe for Windows GBK/CP936 consoles
        assert "falling back to" in out_plain
        assert "Downloading" in out_plain
        assert "SHA-256 verified" in out_plain
        assert "Extracting" in out_plain
        assert "Verifying staged yosys" in out_plain
        assert "Activating toolchain" in out_plain
        assert "\r" not in out_plain

        # 2. Fake TTY stream on ZIP extraction: emits inline `\r` progress bar
        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        win_zip, win_sha = _make_mock_zip_archive(tmp_path / "win_prog.zip")
        buf_tty = _FakeTTY()
        install_toolchain(
            from_archive=win_zip,
            version="2026-12-31",
            sha256=win_sha,
            platform_override="windows-x64",
            root=tmp_path / "tc_tty",
            show_progress=True,
            progress_stream=buf_tty,
        )
        out_tty = buf_tty.getvalue()
        assert out_tty.encode("ascii")
        assert "\r[toolchain] Reading" in out_tty
        assert "\r[toolchain] Extracting" in out_tty
        assert "100.0%" in out_tty
    finally:
        server.shutdown()
        server.server_close()


def test_probe_version_line_and_windows_verilator_python3_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    import rtljet.repro.verilator as verilator_mod
    import rtljet.toolchain as tc_mod

    # 1. _probe_version_line extracts "LLVM version X.Y.Z" instead of "LLVM (http://llvm.org/):"
    def _fake_llvm_run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="LLVM (http://llvm.org/):\n  LLVM version 21.1.8\n  Optimized build.\n",
            stderr="",
        )

    monkeypatch.setattr(tc_mod.subprocess, "run", _fake_llvm_run)
    assert tc_mod._probe_version_line("opt.exe", "--version") == "LLVM version 21.1.8"

    def _fake_yosys_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="Yosys 0.72+157\n", stderr="")

    monkeypatch.setattr(tc_mod.subprocess, "run", _fake_yosys_run)
    assert tc_mod._probe_version_line("yosys.exe", "-V") == "Yosys 0.72+157"

    # 2. _verilator_build_env_and_makeflags pins PYTHON3 on Windows (bypassing Microsoft Store alias)
    monkeypatch.setattr(verilator_mod.sys, "platform", "linux")
    assert verilator_mod._verilator_build_env_and_makeflags() == (None, [])

    monkeypatch.setattr(verilator_mod.sys, "platform", "win32")
    monkeypatch.delenv("PYTHON3", raising=False)
    fake_py = tmp_path / "Python311" / "python.exe"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_bytes(b"MZ")
    monkeypatch.setattr(verilator_mod.sys, "executable", str(fake_py))

    env_nt, mk_flags = verilator_mod._verilator_build_env_and_makeflags()
    expected_py = fake_py.resolve().as_posix()
    assert env_nt is not None and env_nt["PYTHON3"] == expected_py
    assert mk_flags == ["-MAKEFLAGS", f"PYTHON3={expected_py}"]

    # Respects explicit caller PYTHON3 override without injecting duplicate -MAKEFLAGS
    monkeypatch.setenv("PYTHON3", "D:/custom/python.exe")
    env_custom, mk_flags_custom = verilator_mod._verilator_build_env_and_makeflags()
    assert env_custom is not None and env_custom["PYTHON3"] == "D:/custom/python.exe"
    assert mk_flags_custom == []


def test_urlopen_http_sends_custom_user_agent_across_redirects() -> None:
    import rtljet
    import rtljet.toolchain as tc_mod

    seen_user_agents: list[str] = []

    class _UaCheckHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            ua = self.headers.get("User-Agent", "")
            seen_user_agents.append(ua)
            if not ua or "Python-urllib" in ua:
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b"error code: 1010")
                return
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/payload")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"ok-payload")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UaCheckHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with tc_mod._urlopen_http(f"http://127.0.0.1:{port}/redirect", timeout=5.0) as resp:
            body = resp.read()
        assert body == b"ok-payload"
        expected_ua = tc_mod._http_user_agent()
        assert expected_ua.startswith(f"rtljet/{rtljet.__version__} ")
        assert "Python-urllib" not in expected_ua
        assert seen_user_agents == [expected_ua, expected_ua]
    finally:
        server.shutdown()
        server.server_close()


def test_promote_staged_dir_retries_transient_lock_and_falls_back_to_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet.toolchain as tc_mod

    # 1. Transient PermissionError (simulating Windows Defender scan lock) succeeds on retry
    src1 = tmp_path / "staging_1"
    (src1 / "bin").mkdir(parents=True)
    (src1 / "bin" / "yosys.exe").write_text("bin", encoding="utf-8")
    dst1 = tmp_path / "final_1"

    real_replace = os.replace
    attempts1 = {"n": 0}

    def _flaky_replace(a: object, b: object) -> None:
        attempts1["n"] += 1
        if attempts1["n"] < 3:
            raise PermissionError(13, "Access is denied", str(a), 5, str(b))
        real_replace(a, b)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    tc_mod._promote_staged_dir(src1, dst1, allow_copy_fallback=False, retry_delays=(0.0, 0.0, 0.0))
    assert attempts1["n"] == 3
    assert (dst1 / "bin" / "yosys.exe").is_file()
    assert not src1.exists()

    # 2. Persistent PermissionError falls back cleanly to copytree when allow_copy_fallback=True
    src2 = tmp_path / "staging_2"
    (src2 / "bin").mkdir(parents=True)
    (src2 / "bin" / "verilator.exe").write_text("vbin", encoding="utf-8")
    dst2 = tmp_path / "final_2"

    def _always_locked(a: object, b: object) -> None:
        raise PermissionError(13, "Access is denied", str(a), 5, str(b))

    monkeypatch.setattr(os, "replace", _always_locked)
    tc_mod._promote_staged_dir(src2, dst2, allow_copy_fallback=True, retry_delays=(0.0, 0.0))
    assert (dst2 / "bin" / "verilator.exe").read_text(encoding="utf-8") == "vbin"


def test_download_http_detects_truncation_resumes_range_and_restarts(tmp_path: Path) -> None:
    import hashlib

    import rtljet.toolchain as tc_mod

    payload = (b"RTLJet-toolchain-payload-0123456789ABCDEF" * 4096)  # ~168 KiB
    expected_sha = hashlib.sha256(payload).hexdigest().lower()
    cut_point = len(payload) // 2
    state = {"range_reqs": 0, "restart_reqs": 0, "always_cut_reqs": 0}

    class _FlakyHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/resume":
                state["range_reqs"] += 1
                rng = self.headers.get("Range")
                if rng is None:
                    # Send full Content-Length, then drop connection halfway!
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("ETag", '"test-etag-1"')
                    self.end_headers()
                    self.wfile.write(payload[:cut_point])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                assert rng == f"bytes={cut_point}-"
                assert self.headers.get("If-Range") == '"test-etag-1"'
                rem = payload[cut_point:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(rem)))
                self.send_header("Content-Range", f"bytes {cut_point}-{len(payload) - 1}/{len(payload)}")
                self.end_headers()
                self.wfile.write(rem)
                return

            if self.path == "/no-range":
                state["restart_reqs"] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if state["restart_reqs"] == 1:
                    self.wfile.write(payload[:cut_point])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(payload)
                return

            if self.path == "/always-cut":
                state["always_cut_reqs"] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:cut_point])
                self.wfile.flush()
                self.close_connection = True
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Premature EOF resumes via HTTP 206 Range and matches exact SHA-256
        out1 = tmp_path / "resumed.zip"
        got_sha1 = tc_mod._download_http_to(
            f"http://127.0.0.1:{port}/resume",
            out1,
            timeout=5.0,
            max_retries=2,
            retry_delays=(0.0,),
        )
        assert got_sha1 == expected_sha
        assert out1.read_bytes() == payload
        assert state["range_reqs"] == 2

        # 2. Server ignoring Range (200 OK) resets cleanly and completes full file
        out2 = tmp_path / "restarted.zip"
        got_sha2 = tc_mod._download_http_to(
            f"http://127.0.0.1:{port}/no-range",
            out2,
            timeout=5.0,
            max_retries=2,
            retry_delays=(0.0,),
        )
        assert got_sha2 == expected_sha
        assert out2.read_bytes() == payload
        assert state["restart_reqs"] == 2

        # 3. Persistent truncation raises DOWNLOAD_FAILED (not CHECKSUM_MISMATCH)
        out3 = tmp_path / "cut.zip"
        with pytest.raises(ToolchainError, match="RTLJ_TOOLCHAIN_DOWNLOAD_FAILED"):
            tc_mod._download_http_to(
                f"http://127.0.0.1:{port}/always-cut",
                out3,
                timeout=5.0,
                max_retries=2,
                retry_delays=(0.0,),
            )
        assert state["always_cut_reqs"] == 3
    finally:
        server.shutdown()
        server.server_close()


