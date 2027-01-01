"""Unit & integration tests for the filelist parser, identifier validation, and dependency extractors."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from rtljet.frontend.filelist import (
    FilelistSpec,
    build_resolved_deps_records,
    compute_logical_dep_name,
    extract_verilator_prebuild_deps,
    is_verilator_tool_dep,
    parse_filelist,
    parse_makefile_deps,
    parse_slang_show_parsed_files,
    parse_verilator_line_directives,
    resolve_design_inputs,
    validate_cpp_identifier,
    validate_define_entry,
    validate_hier_net_identifier,
    validate_top_identifier,
)
from rtljet.repro.tape import is_prebuilt_json_manifest, verify_manifest_source_hashes
from rtljet.toolchain import find_verilator


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Filelist Parsing (-f / -F / mixed nesting / comments / env / dedup)
# ---------------------------------------------------------------------------


def test_parse_filelist_f_vs_F_and_mixed_nesting(tmp_path: Path) -> None:
    """Verify -f (CWD), -F (filelist parent), and mixed -F -> -f / -f -> -F two-step base switching."""
    cwd_dir = tmp_path / "workspace"
    sub_a = cwd_dir / "sub_a"
    sub_b = sub_a / "sub_b"
    inc_cwd = cwd_dir / "inc_cwd"
    inc_sub_b = sub_b / "inc_sub_b"
    for d in (cwd_dir, sub_a, sub_b, inc_cwd, inc_sub_b):
        d.mkdir(parents=True, exist_ok=True)

    f_cwd_rtl = cwd_dir / "from_cwd.sv"
    f_sub_a_rtl = sub_a / "from_sub_a.sv"
    f_sub_b_rtl = sub_b / "from_sub_b.sv"
    for f in (f_cwd_rtl, f_sub_a_rtl, f_sub_b_rtl):
        f.write_text("module m; endmodule\n", encoding="utf-8")

    # Case A: -F outer (sub_a/outer_F.f) -> -f child_f.f
    # Step 1: child_f.f is resolved relative to sub_a (outer -F parent).
    # Step 2: entries INSIDE child_f.f resolve relative to cwd_dir!
    child_f = sub_a / "child_f.f"
    child_f.write_text(
        "+incdir+inc_cwd\n"
        "from_cwd.sv\n",
        encoding="utf-8",
    )
    outer_F = sub_a / "outer_F.f"
    outer_F.write_text(
        "// Outer -F file\n"
        "from_sub_a.sv\n"
        "-f child_f.f\n",
        encoding="utf-8",
    )
    spec_F_to_f = parse_filelist(outer_F, relative_to_file=True, cwd=cwd_dir)
    assert spec_F_to_f.sources == (f_sub_a_rtl.resolve(), f_cwd_rtl.resolve())
    assert spec_F_to_f.include_dirs == (inc_cwd.resolve(),)
    assert spec_F_to_f.filelist_paths == (outer_F.resolve(), child_f.resolve())
    assert spec_F_to_f.filelist_hashes[str(outer_F.resolve())] == _sha256(outer_F)
    assert spec_F_to_f.filelist_hashes[str(child_f.resolve())] == _sha256(child_f)

    # Case B: -f outer (sub_a/outer_f.f) -> -F sub_a/sub_b/child_F.f
    # Step 1: sub_a/sub_b/child_F.f is resolved relative to cwd_dir (outer -f base).
    # Step 2: entries INSIDE child_F.f resolve relative to sub_b!
    child_F = sub_b / "child_F.f"
    child_F.write_text(
        "+incdir+inc_sub_b\n"
        "from_sub_b.sv\n",
        encoding="utf-8",
    )
    outer_f = sub_a / "outer_f.f"
    outer_f.write_text(
        "# Outer -f file\n"
        "from_cwd.sv\n"
        "-F sub_a/sub_b/child_F.f\n",
        encoding="utf-8",
    )
    spec_f_to_F = parse_filelist(outer_f, relative_to_file=False, cwd=cwd_dir)
    assert spec_f_to_F.sources == (f_cwd_rtl.resolve(), f_sub_b_rtl.resolve())
    assert spec_f_to_F.include_dirs == (inc_sub_b.resolve(),)
    assert spec_f_to_F.filelist_paths == (outer_f.resolve(), child_F.resolve())


def test_filelist_tokenize_first_then_env_expansion_prevents_injection(tmp_path: Path) -> None:
    """Strict tokenize-first prevents env vars with spaces, flags, or '+' from splitting tokens."""
    space_dir = tmp_path / "dir with spaces"
    plus_inc = tmp_path / "inc+plus"
    other_inc = tmp_path / "other_inc"
    for d in (space_dir, plus_inc, other_inc):
        d.mkdir(parents=True)

    rtl = space_dir / "my top.sv"
    rtl.write_text("module top; endmodule\n", encoding="utf-8")
    weird_src = tmp_path / "-leading_dash.sv"
    weird_src.write_text("module w; endmodule\n", encoding="utf-8")

    fl = tmp_path / "design.f"
    fl.write_text(
        '/* multi-line\n   block comment */\n'
        '// line comment with $UNDEFINED_IN_COMMENT\n'
        '# hash comment with -y bad_flag\n'
        '+incdir+$PLUS_INC+other_inc+\n'
        '-I "$SPACE_DIR"\n'
        '+define+MSG=$INJECT_VAL+DOLLAR=$$100+QUOTED="a+b//not_comment"\n'
        '-D FULL=${INJECT_VAL}\n'
        '-DPAREN=$(PLAIN_VAL)\n'
        '$SPACE_DIR/"my top.sv"\n'
        '"-leading_dash.sv"\n',
        encoding="utf-8",
    )
    env = {
        "SPACE_DIR": str(space_dir),
        "PLUS_INC": str(plus_inc),
        "INJECT_VAL": "hello -D EVIL=1 +define+PWN=1",
        "PLAIN_VAL": "42",
    }
    spec = parse_filelist(fl, relative_to_file=True, cwd=tmp_path, env=env)
    assert spec.sources == (rtl.resolve(), weird_src.resolve())
    assert spec.include_dirs == (plus_inc.resolve(), other_inc.resolve(), space_dir.resolve())
    # Crucial: EVIL and PWN were NOT injected as separate defines!
    assert spec.defines == (
        "MSG=hello -D EVIL=1 +define+PWN=1",
        "DOLLAR=$100",
        "QUOTED=a+b//not_comment",
        "FULL=hello -D EVIL=1 +define+PWN=1",
        "PAREN=42",
    )
    # FilelistSpec.filelist_hashes is read-only
    with pytest.raises(TypeError):
        spec.filelist_hashes["x"] = "y"  # type: ignore[index]


def test_filelist_diamond_dag_ok_and_cycles_fail(tmp_path: Path) -> None:
    src = tmp_path / "a.sv"
    src.write_text("module a; endmodule\n", encoding="utf-8")
    common = tmp_path / "common.f"
    common.write_text("a.sv\n", encoding="utf-8")
    branch1 = tmp_path / "b1.f"
    branch1.write_text("-F common.f\n", encoding="utf-8")
    branch2 = tmp_path / "b2.f"
    branch2.write_text("-F common.f\n", encoding="utf-8")
    top_dag = tmp_path / "top.f"
    top_dag.write_text("-F b1.f\n-F b2.f\n", encoding="utf-8")

    spec = parse_filelist(top_dag, relative_to_file=True, cwd=tmp_path)
    assert spec.sources == (src.resolve(),)

    # Direct self-cycle
    self_cyc = tmp_path / "self.f"
    self_cyc.write_text("-F self.f\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_FILELIST_CYCLE"):
        parse_filelist(self_cyc, relative_to_file=True, cwd=tmp_path)

    # Mutual cycle a -> b -> a
    cyc_a = tmp_path / "cyc_a.f"
    cyc_b = tmp_path / "cyc_b.f"
    cyc_a.write_text("-F cyc_b.f\n", encoding="utf-8")
    cyc_b.write_text("-F cyc_a.f\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"RTLJ_FILELIST_CYCLE.*cyc_a\.f -> .*cyc_b\.f -> .*cyc_a\.f"):
        parse_filelist(cyc_a, relative_to_file=True, cwd=tmp_path)


def test_filelist_diagnostic_errors(tmp_path: Path) -> None:
    # Missing filelist
    with pytest.raises(FileNotFoundError, match="RTLJ_FILELIST_NOT_FOUND"):
        parse_filelist(tmp_path / "nonexistent.f", cwd=tmp_path)

    # Missing source inside filelist
    fl_miss = tmp_path / "miss.f"
    fl_miss.write_text("no_such.sv\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="RTLJ_FILELIST_NOT_FOUND"):
        parse_filelist(fl_miss, relative_to_file=True, cwd=tmp_path)

    # Missing include dir
    fl_miss_inc = tmp_path / "miss_inc.f"
    fl_miss_inc.write_text("+incdir+no_such_dir\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="RTLJ_FILELIST_NOT_FOUND"):
        parse_filelist(fl_miss_inc, relative_to_file=True, cwd=tmp_path)

    # Unresolved env var
    fl_env = tmp_path / "env.f"
    fl_env.write_text("$UNSET_XYZ/a.sv\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_FILELIST_UNRESOLVED_ENV.*UNSET_XYZ"):
        parse_filelist(fl_env, relative_to_file=True, cwd=tmp_path, env={})

    # Unclosed block comment / string / env brace / missing arg / invalid macro / empty define seg / option as arg
    for idx, bad_text in enumerate([
        "/* unclosed comment",
        '"unclosed string',
        "${UNCLOSED/a.sv",
        "-f",
        "-I",
        "-D",
        "-I -D OK=1",
        "-F -D OK=1",
        "+incdir+",
        "+incdir+a++b",
        "+define+",
        "+define+GOOD=1++ALSO=2",
        '+define+GOOD=1+""',
        "+define+123BAD=1",
    ]):
        fl_bad = tmp_path / f"bad_{idx}.f"
        fl_bad.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError, match="RTLJ_FILELIST_SYNTAX_ERROR"):
            parse_filelist(fl_bad, relative_to_file=True, cwd=tmp_path, env={})

    # Unsupported EDA flags
    for idx, flag_text in enumerate([
        "-sverilog",
        "-sv",
        "-y ./lib",
        "-v ./cell.v",
        "+libext+.v",
        "--top foo",
        "-GWIDTH=8",
        "-PWIDTH=8",
        "INCLUDE other.f",
    ]):
        fl_unsup = tmp_path / f"unsup_{idx}.f"
        fl_unsup.write_text(flag_text + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="RTLJ_FILELIST_UNSUPPORTED_FLAG"):
            parse_filelist(fl_unsup, relative_to_file=True, cwd=tmp_path)

    # Empty resolved inputs
    with pytest.raises(ValueError, match="RTLJ_FILELIST_EMPTY"):
        resolve_design_inputs(sources=(), cwd=tmp_path)


def test_resolve_design_inputs_merge_priority_and_dedup(tmp_path: Path) -> None:
    inc_fl = tmp_path / "inc_fl"
    inc_cli = tmp_path / "inc_cli"
    inc_fl.mkdir()
    inc_cli.mkdir()

    pkg = tmp_path / "pkg.sv"
    sub = tmp_path / "sub.sv"
    top = tmp_path / "top.sv"
    for f in (pkg, sub, top):
        f.write_text("module m; endmodule\n", encoding="utf-8")

    fl1 = tmp_path / "fl1.f"
    fl1.write_text(
        "+incdir+inc_fl\n"
        "+define+W=8+KEEP=1\n"
        "pkg.sv\n"
        "sub.sv\n",
        encoding="utf-8",
    )
    fl2 = tmp_path / "fl2.f"
    fl2.write_text(
        "+define+W=16\n"
        "sub.sv\n",
        encoding="utf-8",
    )

    spec = resolve_design_inputs(
        sources=[top, pkg],  # pkg duplicate must NOT move after top
        ordered_filelists=[(fl1, True), (fl2, True)],
        include_dirs=[inc_cli, inc_fl],  # explicit inc_cli must precede inc_fl
        defines=["W=32", "EXTRA"],
        cwd=tmp_path,
    )
    assert isinstance(spec, FilelistSpec)
    assert spec.sources == (pkg.resolve(), sub.resolve(), top.resolve())
    assert spec.include_dirs == (inc_cli.resolve(), inc_fl.resolve())
    assert spec.defines == ("KEEP=1", "W=32", "EXTRA")
    assert len(spec.resolved_digest) == 32


# ---------------------------------------------------------------------------
# 2. Safe Identifier Validation (RTLJ_INVALID_IDENTIFIER)
# ---------------------------------------------------------------------------


def test_identifier_validation_and_compile_design_rejection(tmp_path: Path) -> None:
    assert validate_top_identifier("my_top_0") == "my_top_0"
    assert validate_cpp_identifier("clk_i") == "clk_i"
    assert validate_hier_net_identifier("u_sub.u_leaf.r_unreset") == "u_sub.u_leaf.r_unreset"
    assert validate_define_entry("FOO=1+2") == "FOO=1+2"

    for bad_top in ["", "123mod", "bad mod", "../escape", "a/b", "top;rm", "class", "default", "xor", "int", "top\n", "class\n"]:
        with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
            validate_top_identifier(bad_top)

    for bad_port in ["", "\\escaped[0]", "a b", "a;b", "new", "register", "not", "clk\n"]:
        with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
            validate_cpp_identifier(bad_port)

    for bad_hier in ["", "u_sub..r", ".r", "u_sub.class", "u_sub.arr[0]", "u_sub.r;bad", "u_sub.r\n"]:
        with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
            validate_hier_net_identifier(bad_hier)

    with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
        validate_define_entry("FOO\n=1")

    # compile_design rejects invalid top identifier cleanly
    from rtljet.compiler import compile_design

    with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
        compile_design("dummy.sv", top="../evil")


# ---------------------------------------------------------------------------
# 3. Shared Dependency Extractors
# ---------------------------------------------------------------------------


def test_shared_dep_parsers_with_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    mk = (
        "/tmp/out.json: /tmp/dir\\ with\\ spaces/my\\ hdr.vh \\\n"
        "  /tmp/dir\\ with\\ spaces/my\\ top.v\n"
    )
    assert parse_makefile_deps(mk) == [
        "/tmp/dir with spaces/my hdr.vh",
        "/tmp/dir with spaces/my top.v",
    ]

    slang_log = (
        "1. Executing SLANG frontend.\n"
        "Parsing design file '/tmp/dir with spaces/my top.sv'.\n"
        "Parsing include file '/tmp/dir with spaces/my hdr.svh'.\n"
        "Parsing include file '/tmp/dir with spaces/my hdr.svh'.\n"
    )
    assert parse_slang_show_parsed_files(slang_log) == [
        "/tmp/dir with spaces/my top.sv",
        "/tmp/dir with spaces/my hdr.svh",
    ]

    v_pre = (
        '`line 1 "/opt/verilator/share/verilator/include/verilated_std.sv" 0\n'
        '`line 1 "/tmp/dir with spaces/my top.sv" 1\n'
        '`line 1 "/tmp/dir with spaces/my hdr.svh" 1\n'
        '`line 5 "/tmp/dir with spaces/my top.sv" 2\n'
    )
    assert parse_verilator_line_directives(v_pre) == [
        "/opt/verilator/share/verilator/include/verilated_std.sv",
        "/tmp/dir with spaces/my top.sv",
        "/tmp/dir with spaces/my hdr.svh",
    ]
    assert is_verilator_tool_dep("/usr/bin/verilator_bin")
    assert is_verilator_tool_dep("/opt/share/verilator/include/verilated_std.sv")
    assert not is_verilator_tool_dep("/tmp/dir with spaces/my top.sv")
    # Legitimate project headers named verilator / verilated_std* or under <prefix>/libexec/project MUST NOT be dropped
    assert not is_verilator_tool_dep("/tmp/project/inc/verilated_std_logic.svh")
    assert not is_verilator_tool_dep("/tmp/project/inc/verilator")
    assert not is_verilator_tool_dep("/opt/prefix/libexec/project/cfg.svh", verilator_exe="/opt/prefix/bin/verilator")
    assert is_verilator_tool_dep("/opt/prefix/libexec/verilator_bin", verilator_exe="/opt/prefix/bin/verilator")
    monkeypatch.setenv("VERILATOR_ROOT", "/opt/prefix")
    assert not is_verilator_tool_dep("/opt/prefix/libexec/project/cfg.svh", verilator_exe="/opt/prefix/bin/verilator")
    assert is_verilator_tool_dep("/opt/prefix/include/verilated_std.sv")


def test_external_symlink_logical_names_are_injective(tmp_path: Path) -> None:
    proj = tmp_path / "proj" / "rtl"
    ven_a = tmp_path / "vendor" / "a"
    ven_b = tmp_path / "vendor" / "b"
    for d in (proj, ven_a, ven_b):
        d.mkdir(parents=True)
    src = proj / "top.sv"
    src.write_text("module top; endmodule\n", encoding="utf-8")
    cfg_a = ven_a / "cfg.svh"
    cfg_b = ven_b / "cfg.svh"
    cfg_a.write_text("`define K 1\n", encoding="utf-8")
    cfg_b.write_text("`define K 1\n", encoding="utf-8")
    name_a = compute_logical_dep_name(cfg_a, [src], [])
    name_b = compute_logical_dep_name(cfg_b, [src], [])
    assert name_a != name_b
    assert name_a.startswith("rel:") and name_b.startswith("rel:")


@pytest.mark.skipif(find_verilator() is None, reason="verilator not found in PATH or managed toolchain")
def test_extract_verilator_prebuild_deps_live_spaces_shadow_symlink(tmp_path: Path) -> None:
    root = tmp_path / "proj with spaces"
    rtl_dir = root / "rtl"
    inc_hi = root / "inc hi"
    inc_lo = root / "inc lo"
    for d in (rtl_dir, inc_hi, inc_lo):
        d.mkdir(parents=True)

    # Extensionless include, local sibling header, shadowed header, and optional symlink target
    extless = inc_hi / "defs"
    extless.write_text("`define EXT_K 8'h11\n", encoding="utf-8")
    local_hdr = rtl_dir / "local hdr.svh"
    local_hdr.write_text("`define LOC_K 8'h22\n", encoding="utf-8")
    shadow_lo = inc_lo / "shadow.svh"
    shadow_lo.write_text("`define SH_K 8'h33\n", encoding="utf-8")
    shadow_hi = inc_hi / "shadow.svh"
    shadow_hi.write_text("`define SH_K 8'h44\n", encoding="utf-8")
    sym_target = root / "real target.svh"
    sym_target.write_text("`define SYM_K 8'h55\n", encoding="utf-8")
    has_sym = True
    try:
        (inc_hi / "sym.svh").symlink_to(sym_target)
    except OSError:
        has_sym = False

    top_sv = rtl_dir / "my top.sv"
    sym_inc = '`include "sym.svh"\n' if has_sym else ""
    sym_expr = " ^ `SYM_K" if has_sym else ""
    top_sv.write_text(
        '`include "defs"\n'
        '`include "local hdr.svh"\n'
        '`include "shadow.svh"\n'
        f"{sym_inc}"
        f"module my_top(output logic [7:0] y); assign y = `EXT_K ^ `LOC_K ^ `SH_K{sym_expr}; endmodule\n",
        encoding="utf-8",
    )

    deps = extract_verilator_prebuild_deps(
        [top_sv],
        include_dirs=[inc_hi, inc_lo],
        extra_flags=("--relative-includes", "--default-language", "1800-2017"),
    )
    dep_paths = [p for p, _ in deps]
    expected_deps = [
        top_sv.resolve(),
        extless.resolve(),
        local_hdr.resolve(),
        shadow_hi.resolve(),  # inc_hi shadows inc_lo!
    ]
    if has_sym:
        expected_deps.append(sym_target.resolve())  # symlink resolved via realpath!
    assert dep_paths == sorted(expected_deps, key=str)
    assert shadow_lo.resolve() not in dep_paths

    # Logical names distinguish inc[0] vs inc[1] and are relocation-invariant
    assert compute_logical_dep_name(shadow_hi, [top_sv], [inc_hi, inc_lo]) == "inc[0]:shadow.svh"
    assert compute_logical_dep_name(shadow_lo, [top_sv], [inc_hi, inc_lo]) == "inc[1]:shadow.svh"
    assert compute_logical_dep_name(local_hdr, [top_sv], [inc_hi, inc_lo]) == "src_dir[0]:local hdr.svh"
    if has_sym:
        assert compute_logical_dep_name(sym_target, [top_sv], [inc_hi, inc_lo]) == "tree:real target.svh"


# ---------------------------------------------------------------------------
# 4. Strict Positional M2 & Prebuilt JSON Compatibility (tape.py)
# ---------------------------------------------------------------------------


def test_m2_strict_positional_rejects_reordered_duplicate_and_length_mismatch(tmp_path: Path) -> None:
    a = tmp_path / "a.sv"
    b = tmp_path / "b.sv"
    a.write_text("module a; endmodule\n", encoding="utf-8")
    b.write_text("module b; endmodule\n", encoding="utf-8")

    manifest = {
        "sources": [str(a.resolve()), str(b.resolve())],
        "source_hashes": {
            str(a.resolve()): _sha256(a),
            str(b.resolve()): _sha256(b),
        },
    }

    assert verify_manifest_source_hashes(manifest, [a, b], label="target") is True

    with pytest.raises(ValueError, match="wrong position"):
        verify_manifest_source_hashes(manifest, [b, a], label="target")

    with pytest.raises(ValueError, match="duplicates"):
        verify_manifest_source_hashes(manifest, [a, a], label="target")

    reloc_dir = tmp_path / "reloc"
    reloc_dir.mkdir()
    ra = reloc_dir / "a.sv"
    rb = reloc_dir / "b.sv"
    ra.write_bytes(a.read_bytes())
    rb.write_bytes(b.read_bytes())
    assert verify_manifest_source_hashes(manifest, [ra, rb], label="target") is True
    with pytest.raises(ValueError, match="modified since compilation"):
        verify_manifest_source_hashes(manifest, [rb, ra], label="target")

    with pytest.raises(ValueError, match="source count mismatch"):
        verify_manifest_source_hashes(manifest, [a], label="target")
    with pytest.raises(ValueError, match="source count mismatch"):
        verify_manifest_source_hashes(manifest, [a, b, a], label="target")

    id1 = tmp_path / "id1.sv"
    id2 = tmp_path / "id2.sv"
    id1.write_text("module same; endmodule\n", encoding="utf-8")
    id2.write_text("module same; endmodule\n", encoding="utf-8")
    m_same = {
        "sources": [str(id1.resolve()), str(id2.resolve())],
        "source_hashes": {
            str(id1.resolve()): _sha256(id1),
            str(id2.resolve()): _sha256(id2),
        },
    }
    assert verify_manifest_source_hashes(m_same, [id1, id2], label="target") is True
    with pytest.raises(ValueError, match="duplicates"):
        verify_manifest_source_hashes(m_same, [id1, id1], label="target")
    with pytest.raises(ValueError, match="wrong position"):
        verify_manifest_source_hashes(m_same, [id2, id1], label="target")

    try:
        id2.unlink()
        id2.symlink_to(id1)
        with pytest.raises(ValueError, match="duplicates"):
            verify_manifest_source_hashes(m_same, [id1, id2], label="target")
    except OSError:
        pass


def test_m2_malformed_recipe_filelist_override_and_no_verilator_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sv = tmp_path / "top.sv"
    sv.write_text("module top; endmodule\n", encoding="utf-8")
    fl = tmp_path / "d.f"
    fl.write_text("top.sv\n", encoding="utf-8")

    m_no_fl = {"sources": [str(sv.resolve())], "source_hashes": {str(sv.resolve()): _sha256(sv)}}
    with pytest.raises(ValueError, match="filelist count mismatch"):
        verify_manifest_source_hashes(m_no_fl, [sv], filelists=[fl])

    m_one_fl = {
        **m_no_fl,
        "filelists": [str(fl.resolve())],
        "filelist_hashes": {str(fl.resolve()): _sha256(fl)},
    }
    with pytest.raises(ValueError, match="filelist count mismatch"):
        verify_manifest_source_hashes(m_one_fl, [sv], filelists=[])

    m_bad_rec1 = {"sources": [str(sv.resolve())], "effective_recipe": {"schema_version": 1, "resolved_deps": []}}
    with pytest.raises(ValueError, match="source_content_digests"):
        verify_manifest_source_hashes(m_bad_rec1, [sv])

    m_bad_rec2 = {
        **m_no_fl,
        "effective_recipe": {
            "schema_version": 1,
            "source_content_digests": [_sha256(sv)],
            "resolved_deps": {"not": "a_list"},
        },
    }
    with pytest.raises(ValueError, match="resolved_deps"):
        verify_manifest_source_hashes(m_bad_rec2, [sv])

    m_valid_rec = {
        **m_no_fl,
        "effective_recipe": {
            "schema_version": 1,
            "source_content_digests": [_sha256(sv)],
            "resolved_deps": [
                {"logical_name": "src[0]:top.sv", "path": str(sv.resolve()), "sha256": _sha256(sv)}
            ],
        },
    }
    monkeypatch.setattr("rtljet.toolchain.find_verilator", lambda: None)
    with pytest.raises(ValueError, match="requires 'verilator'"):
        verify_manifest_source_hashes(m_valid_rec, [sv])


def test_m2_prebuilt_json_and_legacy_single_json_channel(tmp_path: Path) -> None:
    nl = tmp_path / "prebuilt.json"
    nl.write_text('{"modules": {}}\n', encoding="utf-8")
    rtl1 = tmp_path / "pkg.sv"
    rtl2 = tmp_path / "top.sv"
    rtl1.write_text("package p; endpackage\n", encoding="utf-8")
    rtl2.write_text("module top; endmodule\n", encoding="utf-8")

    m_prebuilt = {
        "frontend_used": "prebuilt_json",
        "effective_recipe": None,
        "sources": [str(nl.resolve())],
        "source_hashes": {str(nl.resolve()): _sha256(nl)},
    }
    assert is_prebuilt_json_manifest(m_prebuilt)
    assert verify_manifest_source_hashes(m_prebuilt, [rtl1, rtl2], label="target") is False

    m_legacy_json = {
        "sources": [str(nl.resolve())],
        "source_hashes": {str(nl.resolve()): _sha256(nl)},
    }
    assert is_prebuilt_json_manifest(m_legacy_json)
    assert verify_manifest_source_hashes(m_legacy_json, [rtl1, rtl2], label="target") is False

    m_prebuilt_bad = {
        **m_prebuilt,
        "effective_recipe": [],
    }
    with pytest.raises(ValueError, match="effective_recipe"):
        verify_manifest_source_hashes(m_prebuilt_bad, [rtl1, rtl2], label="target")

    nl.write_text('{"modules": {"tampered": {}}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="modified since compilation"):
        verify_manifest_source_hashes(m_prebuilt, [rtl1, rtl2], label="target")


@pytest.mark.skipif(find_verilator() is None, reason="verilator not found")
def test_m2_relocation_after_delete_and_shadowing_detection(tmp_path: Path) -> None:
    tree_a = tmp_path / "orig_tree"
    (tree_a / "rtl").mkdir(parents=True)
    (tree_a / "inc_hi").mkdir()
    (tree_a / "inc_lo").mkdir()

    hdr_lo = tree_a / "inc_lo" / "cfg.svh"
    hdr_lo.write_text("`define CFG_K 8'hAA\n", encoding="utf-8")
    top_a = tree_a / "rtl" / "top.sv"
    top_a.write_text(
        '`include "cfg.svh"\n'
        'module top(output logic [7:0] y); assign y = `CFG_K; endmodule\n',
        encoding="utf-8",
    )
    fl_a = tree_a / "design.f"
    fl_a.write_text("+incdir+inc_hi+inc_lo\nrtl/top.sv\n", encoding="utf-8")

    spec_a = parse_filelist(fl_a, relative_to_file=True, cwd=tree_a)
    deps_a = extract_verilator_prebuild_deps(
        spec_a.sources,
        include_dirs=spec_a.include_dirs,
        extra_flags=("--relative-includes", "--default-language", "1800-2017"),
    )
    resolved_recs = build_resolved_deps_records(
        [p for p, _ in deps_a], spec_a.sources, spec_a.include_dirs
    )
    manifest = {
        "sources": [str(s) for s in spec_a.sources],
        "include_dirs": [str(d) for d in spec_a.include_dirs],
        "filelists": [str(f) for f in spec_a.filelist_paths],
        "filelist_hashes": dict(spec_a.filelist_hashes),
        "source_hashes": {str(s): _sha256(s) for s in spec_a.sources},
        "effective_recipe": {
            "schema_version": 1,
            "frontend_used": "slang",
            "sv_std": "1800-2017",
            "synthesis_define": True,
            "formal_define": False,
            "ignore_timing": True,
            "ignore_assertions": False,
            "single_unit": True,
            "defines": [],
            "source_content_digests": [_sha256(s) for s in spec_a.sources],
            "resolved_deps": resolved_recs,
        },
    }

    assert verify_manifest_source_hashes(manifest, spec_a.sources, include_dirs=spec_a.include_dirs) is True

    shadow_hdr = tree_a / "inc_hi" / "cfg.svh"
    shadow_hdr.write_text("`define CFG_K 8'hAA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="resolved RTL dependency graph has changed"):
        verify_manifest_source_hashes(manifest, spec_a.sources, include_dirs=spec_a.include_dirs)
    shadow_hdr.unlink()

    tree_b = tmp_path / "relocated_tree"
    shutil.copytree(tree_a, tree_b)
    shutil.rmtree(tree_a)
    assert not tree_a.exists()

    spec_b = parse_filelist(tree_b / "design.f", relative_to_file=True, cwd=tree_b)
    with pytest.raises(ValueError, match="filelist.*missing"):
        verify_manifest_source_hashes(manifest, spec_b.sources, include_dirs=spec_b.include_dirs)

    assert (
        verify_manifest_source_hashes(
            manifest,
            spec_b.sources,
            include_dirs=spec_b.include_dirs,
            filelists=spec_b.filelist_paths,
        )
        is True
    )


