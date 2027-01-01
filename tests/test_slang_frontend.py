"""Tests for `discover_yosys_slang`, `EffectiveCompileRecipe`, Tcl `-c` synthesis, port signedness, and atomic publish."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from rtljet.compiler.capabilities import SUPPORTED_WORD_COMB_TYPES
from rtljet.frontend.netlist import BITSLICED_DFF_TYPES, WORD_DFF_TYPES, load_yosys_json
from rtljet.frontend.yosys import (
    EffectiveCompileRecipe,
    FrontendSynthesisError,
    SynthesisResult,
    clear_slang_discovery_cache,
    discover_yosys_slang,
    find_yosys,
    synthesize_design,
    synthesize_to_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYS_OLD_YOSYS = Path("/usr/bin/yosys")

clear_slang_discovery_cache()
_HAS_SLANG = discover_yosys_slang().available


# ---------------------------------------------------------------------------
# 1. Discovery, Explicit Override Fail-Fast, Stat Cache Invalidation, Old Yosys
# ---------------------------------------------------------------------------


def test_frontend_yosys_completely_bypasses_slang_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_slang_discovery_cache()
    called = False
    subproc_calls: list[list[str]] = []
    real_run = subprocess.run

    def _spy_discover(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("discover_yosys_slang must NOT be called for frontend='yosys'")

    def _spy_run(cmd, *args, **kwargs):
        subproc_calls.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("rtljet.frontend.yosys.discover_yosys_slang", _spy_discover)
    monkeypatch.setattr("rtljet.frontend.yosys.subprocess.run", _spy_run)
    src = tmp_path / "simple.v"
    src.write_text(
        "module simple(input wire clk, input wire [7:0] a, output reg [7:0] y);\n"
        "  always @(posedge clk) y <= a + 8'd1;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    res = synthesize_design([src], "simple", tmp_path / "out", mode="word", frontend="yosys")
    assert not called
    assert len(subproc_calls) == 1  # Zero extra probe subprocesses (no `yosys -V` on cold native synth!)
    assert res.recipe.frontend_used == "yosys"
    assert res.recipe.slang_version is None
    assert "Yosys" in res.recipe.yosys_version
    assert res.netlist_path.is_file()


@pytest.mark.skipif(not _HAS_SLANG, reason="built-in or plugin read_slang not available in current PATH")
def test_discover_yosys_slang_builtin_and_explicit_override_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_slang_discovery_cache()
    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)
    info = discover_yosys_slang()
    assert info.available is True
    assert info.builtin is True
    assert info.load_arg is None
    assert info.plugin_path is None
    assert info.slang_version and "slang" in info.slang_version.lower()
    assert info.yosys_version

    # Explicit override pointing to missing file MUST fail fast (NEVER fall back to built-in!)
    missing_so = tmp_path / "missing_slang.so"
    monkeypatch.setenv("RTLJET_YOSYS_SLANG_PLUGIN", str(missing_so))
    bad_info = discover_yosys_slang()
    assert bad_info.available is False
    assert bad_info.error and "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in bad_info.error

    src = tmp_path / "t.sv"
    src.write_text("module t(output logic y); assign y = 1'b1; endmodule\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="RTLJ_SLANG_PLUGIN_LOAD_FAILED"):
        synthesize_design([src], "t", tmp_path / "out", frontend="slang")

    # Replacing missing path with corrupt .so file MUST invalidate stat cache & classify as PLUGIN_LOAD_FAILED (not ABI_MISMATCH)!
    missing_so.write_bytes(b"not a valid ELF shared object")
    corrupt_info = discover_yosys_slang()
    assert corrupt_info.available is False
    assert corrupt_info.error and "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in corrupt_info.error
    assert corrupt_info.error != bad_info.error  # proves cache invalidated on stat change!

    # Corrupt .so file inside a directory literally named '/ABI/' MUST still classify as PLUGIN_LOAD_FAILED (not ABI_MISMATCH)!
    abi_dir = tmp_path / "ABI"
    abi_dir.mkdir()
    abi_corrupt = abi_dir / "slang.so"
    abi_corrupt.write_bytes(b"not an ELF")
    monkeypatch.setenv("RTLJET_YOSYS_SLANG_PLUGIN", str(abi_corrupt))
    abi_path_info = discover_yosys_slang()
    assert abi_path_info.available is False
    assert abi_path_info.error and "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in abi_path_info.error

    # Loading an unrelated valid Yosys plugin (e.g. eqy_combine.so) onto built-in read_slang Yosys
    # MUST fail fast with RTLJ_SLANG_PLUGIN_LOAD_FAILED (never masquerade as external slang!).
    exe = find_yosys()
    assert exe is not None
    eqy_so = Path(exe).resolve().parent.parent / "share" / "yosys" / "plugins" / "eqy_combine.so"
    if eqy_so.is_file():
        monkeypatch.setenv("RTLJET_YOSYS_SLANG_PLUGIN", str(eqy_so))
        unrelated_info = discover_yosys_slang()
        assert unrelated_info.available is False
        assert unrelated_info.error and "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in unrelated_info.error


def test_discover_yosys_slang_timeout_unversioned_and_yosys_plugin_path_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_slang_discovery_cache()
    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)

    # Create a fake slow yosys wrapper (sleeps 0.4s ONLY on `-c` probe, fast on `-V`) to test timeout & recovery!
    if os.name == "nt":
        py_exe = sys.executable
        fake_yosys = tmp_path / "slow_yosys.cmd"
        fake_yosys.write_text(
            "@echo off\r\n"
            f'"{py_exe}" -c "import sys, time; '
            "print('Yosys 0.99') if len(sys.argv)>1 and sys.argv[1]=='-V' "
            "else (time.sleep(0.4), print('slang revision 12.1.0+test'))\" %*\r\n",
            encoding="utf-8",
        )
    else:
        fake_yosys = tmp_path / "slow_yosys.sh"
        fake_yosys.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "-V" ]; then echo "Yosys 0.99"; exit 0; fi\n'
            "sleep 0.4\n"
            'echo "slang revision 12.1.0+test"\n'
            "exit 0\n",
            encoding="utf-8",
        )
        fake_yosys.chmod(fake_yosys.stat().st_mode | stat.S_IEXEC)

    # Auto-discovery timeout MUST report RTLJ_SLANG_PLUGIN_LOAD_FAILED (never downgraded to NOT_FOUND!)
    # AND MUST NOT be cached, so retrying with a longer timeout recovers cleanly!
    auto_to = discover_yosys_slang(yosys_bin=str(fake_yosys), timeout=0.1)
    assert auto_to.available is False
    assert auto_to.error and "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in auto_to.error and "timed out" in auto_to.error
    auto_recovered = discover_yosys_slang(yosys_bin=str(fake_yosys), timeout=2.0)
    assert auto_recovered.available is True and auto_recovered.builtin is True

    # Explicit override timeout also reports RTLJ_SLANG_PLUGIN_LOAD_FAILED
    dummy_so = tmp_path / "dummy.so"
    dummy_so.write_bytes(b"dummy")
    monkeypatch.setenv("RTLJET_YOSYS_SLANG_PLUGIN", str(dummy_so))
    info = discover_yosys_slang(yosys_bin=str(fake_yosys), timeout=0.15)
    assert info.available is False
    assert info.error and "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in info.error and "timed out" in info.error
    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)

    # Unversioned rc=0 output ("Not available") MUST NOT be accepted as healthy read_slang!
    if os.name == "nt":
        py_exe = sys.executable
        unver_yosys = tmp_path / "unver_yosys.cmd"
        unver_yosys.write_text(
            "@echo off\r\n"
            f'"{py_exe}" -c "import sys; '
            "print('Yosys 0.99') if len(sys.argv)>1 and sys.argv[1]=='-V' "
            "else print('-- Running command slang_version --\\nNot available')\" %*\r\n",
            encoding="utf-8",
        )
    else:
        unver_yosys = tmp_path / "unver_yosys.sh"
        unver_yosys.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "-V" ]; then echo "Yosys 0.99"; exit 0; fi\n'
            'echo "-- Running command `slang_version` --"\n'
            'echo "Not available"\n'
            "exit 0\n",
            encoding="utf-8",
        )
        unver_yosys.chmod(unver_yosys.stat().st_mode | stat.S_IEXEC)
    unver_info = discover_yosys_slang(yosys_bin=str(unver_yosys))
    assert unver_info.available is False

    # Replacing $YOSYS_PLUGIN_PATH/slang.so invalidates the auto discovery cache!
    plug_dir = tmp_path / "plugs"
    plug_dir.mkdir()
    plug_so = plug_dir / "slang.so"
    plug_so.write_bytes(b"bad1")
    monkeypatch.setenv("YOSYS_PLUGIN_PATH", str(plug_dir))
    probe_count = 0
    real_probe = __import__("rtljet.frontend.yosys", fromlist=["_run_slang_tcl_probe"])._run_slang_tcl_probe

    def _counting_probe(*args, **kwargs):
        nonlocal probe_count
        probe_count += 1
        return real_probe(*args, **kwargs)

    monkeypatch.setattr("rtljet.frontend.yosys._run_slang_tcl_probe", _counting_probe)
    clear_slang_discovery_cache()
    if SYS_OLD_YOSYS.is_file():
        r_a = discover_yosys_slang(yosys_bin=str(SYS_OLD_YOSYS))
        c_after_first = probe_count
        # Cache hit on unchanged plugin file
        r_a2 = discover_yosys_slang(yosys_bin=str(SYS_OLD_YOSYS))
        assert probe_count == c_after_first
        assert r_a == r_a2
        # Mutate plugin file size/mtime -> MUST invalidate cache and re-probe!
        plug_so.write_bytes(b"bad_replaced_longer_payload")
        discover_yosys_slang(yosys_bin=str(SYS_OLD_YOSYS))
        assert probe_count > c_after_first
    monkeypatch.delenv("YOSYS_PLUGIN_PATH", raising=False)

    # Name-only fallback: missing shared-library dependency & /ABI/ invalid ELF MUST classify as PLUGIN_LOAD_FAILED
    from rtljet.frontend.yosys import _classify_plugin_error, _is_plugin_absent_error

    assert _is_plugin_absent_error("ERROR: Can't load module `./slang': slang.so: cannot open shared object file: No such file or directory")
    assert not _is_plugin_absent_error("ERROR: Can't load module `slang': libslang_support.so: cannot open shared object file: No such file or directory")
    assert not _is_plugin_absent_error("ERROR: Can't load module `slang': lib support slang.so: cannot open shared object file: No such file or directory")
    assert not _is_plugin_absent_error("ERROR: Can't load module `slang': slang.so: cannot open shared object file: Permission denied")
    assert "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in _classify_plugin_error(
        "ERROR: Can't load module `slang': /opt/ABI/plugins/slang.so: invalid ELF header", "slang", "Yosys 0.52"
    )
    assert "RTLJ_SLANG_PLUGIN_LOAD_FAILED" in _classify_plugin_error(
        "ERROR: Can't load module `slang': /opt/CAD Suite ABI/plugins/slang.so: invalid ELF header", "slang", "Yosys 0.52"
    )
    assert "RTLJ_SLANG_ABI_MISMATCH" in _classify_plugin_error(
        "ERROR: Can't load module `slang': /opt/plugins/slang.so: undefined symbol: _ZN5Yosys4PassE", "slang", "Yosys 0.52"
    )

    # 'auto' resolves plain .v -> yosys (without invoking slang) and .sv -> slang when available; invalid fails
    src = tmp_path / "t.v"
    src.write_text("module t(output wire y); assign y = 1'b0; endmodule\n", encoding="utf-8")
    res_auto_v = synthesize_design([src], "t", tmp_path / "out_v", frontend="auto")
    assert res_auto_v.recipe.frontend_used == "yosys"
    if discover_yosys_slang().available:
        sv_src = tmp_path / "t_sv.sv"
        sv_src.write_text(
            "package p_auto; typedef struct packed { logic [3:0] a; } s_t; endpackage\n"
            "module t_sv(input logic [3:0] x, output logic [3:0] y); import p_auto::*; s_t v; assign v.a = x; assign y = v.a; endmodule\n",
            encoding="utf-8",
        )
        res_auto_sv = synthesize_design([sv_src], "t_sv", tmp_path / "out_sv", frontend="auto")
        assert res_auto_sv.recipe.frontend_used == "slang"
    with pytest.raises(ValueError, match="RTLJ_FRONTEND_INVALID"):
        synthesize_design([src], "t", tmp_path / "out", frontend="bogus")


def _resolve_legacy_yosys_without_slang(tmp_path: Path) -> Path:
    """Return a real legacy `/usr/bin/yosys` without slang if present, else a cross-platform proxy around real yosys."""
    if SYS_OLD_YOSYS.is_file():
        chk = subprocess.run([str(SYS_OLD_YOSYS), "-p", "slang_version"], capture_output=True, text=True)
        if chk.returncode != 0:
            return SYS_OLD_YOSYS

    real_yosys = find_yosys()
    assert real_yosys is not None, "Requires yosys (installed via `rtljet toolchain install` or PATH)"

    helper_py = tmp_path / "_legacy_yosys_proxy.py"
    helper_py.write_text(
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        f"REAL = {real_yosys!r}\n"
        "args = sys.argv[1:]\n"
        "blob = ' '.join(args)\n"
        "for i, a in enumerate(args):\n"
        "    if a == '-c' and i + 1 < len(args):\n"
        "        try:\n"
        "            blob += '\\n' + Path(args[i + 1]).read_text(encoding='utf-8', errors='ignore')\n"
        "        except OSError:\n"
        "            pass\n"
        "if 'plugin -i' in blob:\n"
        "    sys.stderr.write(\"ERROR: Can't load module `slang': slang.so: cannot open shared object file: No such file or directory\\n\")\n"
        "    raise SystemExit(1)\n"
        "if 'slang_version' in blob or 'read_slang' in blob:\n"
        "    sys.stderr.write('ERROR: No such command: slang_version.\\n')\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit(subprocess.call([REAL, *args]))\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = tmp_path / "legacy_yosys.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{helper_py}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "legacy_yosys.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper_py}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


def test_legacy_system_yosys_compat_and_slang_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify legacy Yosys without read_slang works for frontend='yosys' and reports RTLJ_SLANG_NOT_FOUND for 'slang'."""
    clear_slang_discovery_cache()
    monkeypatch.delenv("RTLJET_YOSYS", raising=False)
    monkeypatch.delenv("RTLJET_YOSYS_SLANG_PLUGIN", raising=False)

    legacy_yosys = _resolve_legacy_yosys_without_slang(tmp_path)

    info = discover_yosys_slang(yosys_bin=str(legacy_yosys))
    assert info.available is False
    assert info.error and "RTLJ_SLANG_NOT_FOUND" in info.error

    v = tmp_path / "old_ok.v"
    v.write_text(
        "module old_ok(input wire clk, input wire [7:0] a, output reg [7:0] y);\n"
        "  always @(posedge clk) y <= a;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    res = synthesize_design([v], "old_ok", tmp_path / "out", frontend="yosys", yosys_bin=str(legacy_yosys))
    assert res.netlist_path.is_file()
    assert res.recipe.frontend_used == "yosys"

    with pytest.raises(FileNotFoundError, match="RTLJ_SLANG_NOT_FOUND"):
        synthesize_design([v], "old_ok", tmp_path / "out", frontend="slang", yosys_bin=str(legacy_yosys))

    # SV-2012 package/import/typedef struct failing on legacy yosys -> RTLJ_FRONTEND_SLANG_NOT_INSTALLED
    sv_iface = tmp_path / "bad_pkg.sv"
    sv_iface.write_text(
        "package p; typedef struct packed { logic [3:0] a; } s_t; endpackage\n"
        "module top import p::*; (input logic clk, input s_t d, output s_t y); assign y = d; endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(FrontendSynthesisError, match="RTLJ_FRONTEND_SLANG_NOT_INSTALLED") as exc_info:
        synthesize_design([sv_iface], "top", tmp_path / "out_sv", frontend="yosys", yosys_bin=str(legacy_yosys))
    assert exc_info.value.code == "RTLJ_FRONTEND_SLANG_NOT_INSTALLED"


# ---------------------------------------------------------------------------
# 2. synthesize_to_json Relative Path Wrapper, Spaces, Atomic Immutable Publish
# ---------------------------------------------------------------------------


def test_synthesize_to_json_relative_path_and_spaces_both_frontends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "dir with spaces"
    inc = work / "inc dir"
    inc.mkdir(parents=True)
    hdr = inc / "my hdr.vh"
    hdr.write_text("`define MY_VAL 8'h3C\n", encoding="utf-8")
    src = work / "my top.v"
    src.write_text(
        '`include "my hdr.vh"\n'
        "module sp_top(input wire clk, input wire [7:0] a, output reg [7:0] y);\n"
        "  always @(posedge clk) y <= a ^ `MY_VAL;\n"
        "endmodule\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    frontends = ("yosys", "slang") if _HAS_SLANG else ("yosys",)
    for fe in frontends:
        for mode in ("word", "bitsliced"):
            rel_out = Path("rel_out") / f"{fe}_{mode}.json"
            ret = synthesize_to_json(
                [src],
                "sp_top",
                rel_out,
                mode=mode,
                include_dirs=[inc],
                defines=("EXTRA=1+2",),
                frontend=fe,
            )
            assert isinstance(ret, Path)
            assert ret.is_absolute()
            assert ret == (tmp_path / rel_out).resolve()
            assert ret.is_file()
            # No staging debris left behind
            assert not list(ret.parent.glob(".staging_*"))


def test_synthesize_design_immutable_publish_and_recipe_roundtrip(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    inc = tmp_path / "inc"
    inc.mkdir()
    hdr = inc / "k.vh"
    hdr.write_text("`define K 8'h01\n", encoding="utf-8")
    src = tmp_path / "dut.v"
    src.write_text(
        '`include "k.vh"\n'
        "module dut(input wire clk, input wire [7:0] a, output reg [7:0] y);\n"
        "`ifdef SYNTHESIS\n"
        "  always @(posedge clk) y <= a + `K;\n"
        "`else\n"
        "  always @(posedge clk) y <= a - `K;\n"
        "`endif\n"
        "endmodule\n",
        encoding="utf-8",
    )

    r1 = synthesize_design([src], "dut", out_dir, mode="word", include_dirs=[inc], frontend="yosys", synthesis_define=True)
    r2 = synthesize_design([src], "dut", out_dir, mode="word", include_dirs=[inc], frontend="yosys", synthesis_define=False)
    assert isinstance(r1, SynthesisResult)
    assert r1.netlist_path.name == f"dut.word.{r1.netlist_digest}.netlist.json"
    assert r1.netlist_digest == hashlib.sha256(r1.netlist_path.read_bytes()).hexdigest()[:16]
    assert r2.netlist_path != r1.netlist_path
    assert r1.netlist_path.is_file() and r2.netlist_path.is_file()  # Old netlist NOT overwritten!
    assert not list(out_dir.glob(".staging_*"))

    # EffectiveCompileRecipe round-trip & resolved_deps check
    rec_dict = r1.recipe.to_dict()
    assert rec_dict["schema_version"] == 1
    assert EffectiveCompileRecipe.from_dict(rec_dict) == r1.recipe
    dep_paths = {d["path"] for d in r1.recipe.resolved_deps}
    assert str(src.resolve()) in dep_paths
    assert str(hdr.resolve()) in dep_paths


# ---------------------------------------------------------------------------
# 3. Slang SV-2012/2017, bmuxmap/bwmuxmap/demuxmap, Port Signedness
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_SLANG, reason="read_slang not available")
def test_slang_sv2012_mux_maps_and_port_signedness_recovery(tmp_path: Path) -> None:
    """Verify SV-2012 synthesis (word + bitsliced) and exact port signedness recovery."""
    # 1) Complex SV-2017 port signedness edge cases:
    #    - direct signed/unsigned logic
    #    - typedef alias to signed logic
    #    - typedef enum logic signed vs unsigned
    #    - typedef struct packed { logic signed [7:0] x; } (unsigned outer struct must NOT leak inner signed!)
    #    - typedef struct packed signed { logic [7:0] x; } (signed outer struct!)
    #    - typedef logic [7:0] assigned_id_t (identifier containing 'signed' substring must NOT match!)
    sv = tmp_path / "signed_edge.sv"
    sv.write_text(
        "package spkg;\n"
        "  typedef logic signed [15:0] s16_t;\n"
        "  typedef enum logic signed [3:0] { E_NEG = -4'sd2, E_POS = 4'sd1 } se_t;\n"
        "  typedef enum logic [3:0] { U_A = 4'd0, U_B = 4'd1 } ue_t;\n"
        "  typedef struct packed { logic signed [7:0] inner_s; logic [7:0] inner_u; } u_struct_t;\n"
        "  typedef struct packed signed { logic [7:0] hi; logic [7:0] lo; } s_struct_t;\n"
        "  typedef logic [7:0] assigned_id_t;\n"
        "endpackage\n"
        "module signed_edge\n"
        "  import spkg::*;\n"
        "(\n"
        "  input  logic         clk,\n"
        "  input  s16_t         in_alias_s,\n"
        "  input  se_t          in_enum_s,\n"
        "  input  ue_t          in_enum_u,\n"
        "  input  u_struct_t    in_struct_u,\n"
        "  input  s_struct_t    in_struct_s,\n"
        "  input  assigned_id_t in_assigned_id,\n"
        "  input  int           in_int_s,\n"
        "  output logic signed [15:0] out_s,\n"
        "  output logic [15:0]        out_u\n"
        ");\n"
        "  always_ff @(posedge clk) begin\n"
        "    out_s <= in_alias_s + {{12{in_enum_s[3]}}, in_enum_s} + in_struct_s + in_int_s[15:0];\n"
        "    out_u <= {8'h0, in_assigned_id} + {12'h0, in_enum_u} + in_struct_u;\n"
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    res = synthesize_design([sv], "signed_edge", tmp_path / "out_sgn", mode="word", frontend="slang")
    nl = load_yosys_json(res.netlist_path, top="signed_edge")
    signed_map = {p.name: p.signed for p in (*nl.input_ports, *nl.output_ports)}
    assert signed_map == {
        "clk": False,
        "in_alias_s": True,
        "in_enum_s": True,
        "in_enum_u": False,
        "in_struct_u": False,     # inner signed member MUST NOT leak to unsigned outer struct!
        "in_struct_s": True,
        "in_assigned_id": False,  # 'assigned_id_t' substring MUST NOT trigger signed!
        "in_int_s": True,
        "out_s": True,
        "out_u": False,
    }
    assert res.recipe.frontend_used == "slang"
    assert res.recipe.sv_std == "1800-2017"
    assert res.recipe.single_unit is True
    assert str(sv.resolve()) in {d["path"] for d in res.recipe.resolved_deps}

    # 2) Inline package/struct/dynamic-slice -> 0 unsupported cells in word & bitsliced
    pkg_sv = tmp_path / "c2_pkg.sv"
    pkg_sv.write_text(
        "package c2_pkg; typedef struct packed { logic [7:0] val; logic [3:0] tag; } pkt_t; endpackage\n",
        encoding="utf-8",
    )
    top_sv = tmp_path / "c2_top.sv"
    top_sv.write_text(
        "module c2_top import c2_pkg::*; (input logic clk, input logic rst_n, input pkt_t d, input logic [1:0] sel, output logic [7:0] q);\n"
        "  logic [31:0] bank;\n"
        "  always_ff @(posedge clk) begin\n"
        "    if (!rst_n) begin bank <= 32'd0; q <= 8'd0; end\n"
        "    else begin bank[sel*8 +: 8] <= d.val ^ {4'd0, d.tag}; q <= bank[sel*8 +: 8]; end\n"
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    c2_srcs = [pkg_sv, top_sv]
    for mode in ("word", "bitsliced"):
        r_c2 = synthesize_design(c2_srcs, "c2_top", tmp_path / f"c2_{mode}", mode=mode, frontend="slang")
        nl_c2 = load_yosys_json(r_c2.netlist_path, top="c2_top")
        if mode == "word":
            bad_comb = [c.cell_type for c in nl_c2.comb_cells if c.cell_type not in SUPPORTED_WORD_COMB_TYPES]
            bad_dff = [c.cell_type for c in nl_c2.dff_cells if c.cell_type not in WORD_DFF_TYPES]
            assert not bad_comb and not bad_dff
        else:
            bad_dff = [c.cell_type for c in nl_c2.dff_cells if c.cell_type not in BITSLICED_DFF_TYPES]
            assert not bad_dff


# ---------------------------------------------------------------------------
# 4. Formal/Assertions, $print Tiering, and Strict SV-2012+ Error Diagnosis
# ---------------------------------------------------------------------------


def test_formal_ignore_assertions_print_tiering_and_sv_hint(tmp_path: Path) -> None:
    # 1) Native yosys formal=True vs ignore_assertions=True + delete_print
    v_formal = tmp_path / "f_dut.v"
    v_formal.write_text(
        "module f_dut(input wire clk, input wire [7:0] a, output reg [7:0] y);\n"
        "  always @(posedge clk) begin\n"
        "    y <= a;\n"
        "`ifdef FORMAL\n"
        "    assert(a != 8'hFF);\n"
        "`endif\n"
        "    $display(\"dbg %h\", a);\n"
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    r_keep = synthesize_design(
        [v_formal], "f_dut", tmp_path / "keep", frontend="yosys", formal=True, delete_print=False
    )
    assert r_keep.recipe.formal_define is True
    nl_keep = load_yosys_json(r_keep.netlist_path, top="f_dut")
    ftypes_keep = {c.cell_type for c in nl_keep.formal_cells}
    assert "$print" in ftypes_keep and ({"$assert", "$check"} & ftypes_keep)

    # Explicit user FORMAL=5 with formal=True MUST preserve value 5 (not forced to 1 by -formal!)
    v_fval = tmp_path / "f_val.v"
    v_fval.write_text(
        "module f_val(output wire [7:0] y);\n"
        "  assign y = `FORMAL;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    r_fval = synthesize_design(
        [v_fval], "f_val", tmp_path / "fval", frontend="yosys", formal=True, defines=("FORMAL=5",)
    )
    nl_fval = load_yosys_json(r_fval.netlist_path, top="f_val")
    # Constant bits of y must equal 5 (0b00000101 -> LSB-first ['1', '0', '1', '0', ...])
    y_bits = nl_fval.ports["y"].bits
    val = sum((1 << i) for i, b in enumerate(y_bits) if b == "1")
    assert val == 5

    r_strip = synthesize_design(
        [v_formal], "f_dut", tmp_path / "strip", frontend="yosys", formal=False, ignore_assertions=True, delete_print=True
    )
    assert r_strip.recipe.formal_define is False
    assert r_strip.recipe.ignore_assertions is True
    nl_strip = load_yosys_json(r_strip.netlist_path, top="f_dut")
    assert len(nl_strip.formal_cells) == 0

    if _HAS_SLANG:
        sv_f = tmp_path / "sf_dut.sv"
        sv_f.write_text(
            "module sf_dut(input logic clk, input logic [7:0] a, output logic [7:0] y);\n"
            "  always_ff @(posedge clk) begin\n"
            "    y <= a;\n"
            "    assert(a != 8'hFF);\n"
            "    $display(\"dbg %h\", a);\n"
            "  end\n"
            "endmodule\n",
            encoding="utf-8",
        )
        rs_keep = synthesize_design([sv_f], "sf_dut", tmp_path / "s_keep", frontend="slang", delete_print=False)
        nl_sk = load_yosys_json(rs_keep.netlist_path, top="sf_dut")
        assert "$print" in {c.cell_type for c in nl_sk.formal_cells}

        rs_ign = synthesize_design(
            [sv_f], "sf_dut", tmp_path / "s_ign", frontend="slang", ignore_assertions=True, delete_print=True
        )
        nl_si = load_yosys_json(rs_ign.netlist_path, top="sf_dut")
        assert len(nl_si.formal_cells) == 0

        # Strict SV-2012+ hint triggers ONLY on SV-2012+ constructs, NOT on generic Verilog typos!
        sv_pkg = tmp_path / "needs_slang.sv"
        sv_pkg.write_text(
            "package p; typedef struct packed { logic [3:0] a; } s_t; endpackage\n"
            "module needs_slang import p::*; (input logic clk, input s_t d, output s_t y); assign y = d; endmodule\n",
            encoding="utf-8",
        )
        with pytest.raises(FrontendSynthesisError, match="RTLJ_FRONTEND_SV_NEEDS_SLANG") as exc_sv:
            synthesize_design([sv_pkg], "needs_slang", tmp_path / "err_sv", frontend="yosys")
        assert exc_sv.value.code == "RTLJ_FRONTEND_SV_NEEDS_SLANG"

    # Plain Verilog syntax typo (even using `logic`, inside a `/package/` dir, or near a comment mentioning `package`)
    # MUST NOT misclassify as RTLJ_FRONTEND_SV_NEEDS_SLANG!
    pkg_dir = tmp_path / "package"
    pkg_dir.mkdir()
    typo = pkg_dir / "plain_typo.sv"
    typo.write_text(
        "// comment mentioning package and interface and typedef struct packed\n"
        "module plain_typo(input logic clk, output logic y);\n"
        "  assign y = clk + ;;;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    with pytest.raises(FrontendSynthesisError) as exc_typo:
        synthesize_design([typo], "plain_typo", tmp_path / "err_typo", frontend="yosys")
    assert exc_typo.value.code == "RTLJ_SYNTHESIS_FAILED"


def test_g_f1_3_reloc_delete_original_tree_gpu_cpu_witness_and_cli(tmp_path: Path) -> None:
    """End-to-end relocation gate: copy RTL + -I headers + .f to new tree, delete original tree,
    and verify CPU/GPU fail & witness repro plus CLI repro/diff all pass."""
    import shutil

    from rtljet.cli import main as cli_main
    from rtljet.compiler import compile_design
    from rtljet.repro import diff_tape_rtl, export_gpu_tape
    from rtljet.runtime.cuda import detect_gpu
    from rtljet.toolchain import find_tool, find_verilator
    from rtljet.verify import Bench

    if not (_HAS_SLANG and detect_gpu() is not None and find_verilator() is not None and find_tool("opt") is not None):
        pytest.skip("requires slang + GPU + verilator + LLVM opt")

    tree_a = tmp_path / "orig_tree_alpha"
    (tree_a / "rtl").mkdir(parents=True)
    (tree_a / "inc").mkdir()

    (tree_a / "inc" / "reloc_defs.svh").write_text("`define FAIL_TAG 8'hA5\n", encoding="utf-8")
    (tree_a / "rtl" / "reloc_pkg.sv").write_text(
        "package reloc_pkg;\n"
        "  typedef struct packed { logic [7:0] val; } pkt_t;\n"
        "endpackage\n",
        encoding="utf-8",
    )
    (tree_a / "rtl" / "reloc_top.sv").write_text(
        '`include "reloc_defs.svh"\n'
        "module reloc_top\n"
        "  import reloc_pkg::*;\n"
        "(\n"
        "  input  logic       clk,\n"
        "  input  logic       rst_n,\n"
        "  input  logic [7:0] din,\n"
        "  output logic [7:0] cnt,\n"
        "  output logic [7:0] q\n"
        ");\n"
        "  pkt_t p;\n"
        "  assign p.val = din ^ `FAIL_TAG;\n"
        "  always_ff @(posedge clk) begin\n"
        "    if (!rst_n) begin\n"
        "      cnt <= 8'h00;\n"
        "      q   <= 8'h00;\n"
        "    end else begin\n"
        "      cnt <= cnt + 8'h01;\n"
        "      q   <= p.val;\n"
        "    end\n"
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    fl_a = tree_a / "design.f"
    fl_a.write_text(
        "+incdir+inc\n"
        "rtl/reloc_pkg.sv\n"
        "rtl/reloc_top.sv\n",
        encoding="utf-8",
    )

    out_gpu = tmp_path / "out_gpu"
    out_cpu = tmp_path / "out_cpu"
    out_raw = tmp_path / "out_raw"

    tb_gpu = Bench(filelists_rel=[fl_a], top="reloc_top", mode="word", frontend="slang", reset_cycles=2)
    tb_gpu.cover("cnt_cov", "cnt", bins={"hit3": 3})
    tb_gpu.assert_always("cnt_lt_6", "cnt < 6")
    res_gpu = tb_gpu.run(instances=8, cycles=20, seed=42, backend="gpu", out_dir=out_gpu)
    assert not res_gpu.passed and res_gpu.first_fail is not None
    gpu_wit = res_gpu.witnesses["cnt_cov"]["hit3"]

    tb_cpu = Bench(filelists_rel=[fl_a], top="reloc_top", mode="word", frontend="slang", reset_cycles=2)
    tb_cpu.cover("cnt_cov", "cnt", bins={"hit3": 3})
    tb_cpu.assert_always("cnt_lt_6", "cnt < 6")
    res_cpu = tb_cpu.run(instances=4, cycles=20, seed=42, backend="cpu", out_dir=out_cpu)
    assert not res_cpu.passed and res_cpu.first_fail is not None
    cpu_wit = res_cpu.witnesses["cnt_cov"]["hit3"]

    art_raw = compile_design(filelists_rel=[fl_a], top="reloc_top", out_dir=out_raw, mode="word", frontend="slang")
    tape_v2 = tmp_path / "shared.tape"
    export_gpu_tape(res_gpu.manifest_path, instance_id=0, seed=42, cycles=15, tape_out=tape_v2)

    tree_b = tmp_path / "relocated_tree_beta" / "deep"
    shutil.copytree(tree_a, tree_b)
    shutil.rmtree(tree_a)
    assert not tree_a.exists()
    fl_b = tree_b / "design.f"

    with pytest.raises(ValueError, match="missing"):
        res_gpu.first_fail.repro(waveform_out=tmp_path / "should_fail.vcd")

    gpu_fail_rep = res_gpu.first_fail.repro(waveform_out=tmp_path / "gpu_fail.vcd", filelists_rel=[fl_b])
    assert gpu_fail_rep.parity_ok and gpu_fail_rep.waveform_path and gpu_fail_rep.waveform_path.is_file()
    assert gpu_fail_rep.rtl_provenance_verified is True

    gpu_wit_rep = gpu_wit.repro(waveform_out=tmp_path / "gpu_wit.vcd", filelists_rel=[fl_b])
    assert gpu_wit_rep.parity_ok and gpu_wit_rep.fail_cycle == gpu_wit.cycle
    assert gpu_wit_rep.waveform_path and gpu_wit_rep.waveform_path.is_file()

    cpu_fail_rep = res_cpu.first_fail.repro(waveform_out=tmp_path / "cpu_fail.vcd", filelists_rel=[fl_b])
    assert cpu_fail_rep.parity_ok and cpu_fail_rep.artifact_hash == res_cpu.artifact_hash
    assert cpu_fail_rep.waveform_path and cpu_fail_rep.waveform_path.is_file()

    cpu_wit_rep = cpu_wit.repro(waveform_out=tmp_path / "cpu_wit.vcd", filelists_rel=[fl_b])
    assert cpu_wit_rep.parity_ok and cpu_wit_rep.artifact_hash == res_cpu.artifact_hash
    assert cpu_wit_rep.waveform_path and cpu_wit_rep.waveform_path.is_file()

    assert cli_main(["inspect", "-F", str(fl_b), "--top", "reloc_top", "--frontend", "slang"]) == 0
    assert (
        cli_main([
            "repro",
            str(art_raw.manifest),
            "--verify-parity",
            "-n", "8",
            "-c", "20",
            "--seed", "42",
            "-F", str(fl_b),
        ])
        == 0
    )
    assert (
        cli_main([
            "diff",
            str(tape_v2),
            str(res_gpu.manifest_path),
            str(res_gpu.manifest_path),
            "--gold-filelist-rel", str(fl_b),
            "--gate-filelist-rel", str(fl_b),
        ])
        == 0
    )

    diff_res = diff_tape_rtl(
        tape_v2,
        res_gpu.manifest_path,
        res_gpu.manifest_path,
        gold_filelists_rel=[fl_b],
        gate_filelists_rel=[fl_b],
    )
    assert diff_res.equivalent is True and diff_res.rtl_provenance_verified is True
