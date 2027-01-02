"""Same-source Verilator CPU backend (`backend="cpu"`) and shared StimulusPlan.

Consumes the exact same bare-metal Actor LLVM IR, RefModel IR, VerificationIR, and StimulusPlan
as the GPU `word` backend to guarantee bit-exact 0-Diff parity without requiring CUDA hardware.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from rtljet.compiler.nvptx import check_llvm_toolchain_versions, compute_source_hashes, strip_llvm_module_headers
from rtljet.compiler.prng import SIG_INIT
from rtljet.compiler.stimulus import (
    MID_RESET_STREAM_KEY,
    emit_constrained_word_cpp,
)
from rtljet.frontend.filelist import (
    compute_logical_dep_name,
    discover_readmem_deps,
    extract_verilator_prebuild_deps,
    resolve_design_inputs,
    validate_cpp_identifier,
    validate_top_identifier,
)
from rtljet.frontend.netlist import Netlist, load_yosys_json
from rtljet.frontend.yosys import synthesize_design
from rtljet.repro.tape import (
    TAPE_VERSION,
    TapeHeader,
    TapePortSchema,
    TapeReproResult,
    _unreset_dffs_fingerprint,
    decode_fail_payload,
    write_tape,
)
from rtljet.repro.verilator import (
    PHILOX_CPP_HELPER,
    SIG_MIX_CPP_HELPER,
    _build_cached_verilator_binary,
    all_clock_ports_from_manifest,
    all_reset_ports_from_manifest,
    derive_verilator_flags,
    effective_verilator_include_dirs,
    emit_random_init_verilator_lines,
    emit_verilator_clock_lines,
    emit_verilator_obs_sig_lines,
    resolve_injectable_unreset_dffs,
    resolve_repro_overrides,
)
from rtljet.toolchain import find_tool
from rtljet.verify.actor import (
    ACTOR_RESET_EPOCH_MIX,
    DEFAULT_CPU_MAX_ACTOR_STATE_BYTES,
    DEFAULT_CPU_MAX_TOTAL_ACTOR_BYTES,
    ActorMeta,
    ActorModel,
    namespace_llvm_module,
)
from rtljet.verify.expr import (
    EXPR_BITWISE_OPS,
    EXPR_CMP_OPS,
    BinaryOp,
    Expr,
    IntLit,
    PortRef,
    PrevRef,
    UnaryOp,
    _expr_is_signed,
    collect_ports,
)
from rtljet.verify.ir import (
    FullRandom,
    Mask,
    MetricLayout,
    Range,
    VerificationIR,
    Weighted,
    audit_and_parse_ref_llvm,
    pack_runtime_params,
)
from rtljet.verify.word_adapter import (
    StimulusPlan,
    WordVerifyAdapter,
    build_stimulus_plan,
)

# =============================================================================
# Host .o Compilation, Fixed C-ABI RefModel Wrappers & Platform-Normalized nm -u Audit
# =============================================================================

_BARE_METAL_MEMOPS_C = """
#include <stddef.h>
#include <stdint.h>

void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    for (size_t i = 0; i < n; ++i) p[i] = v;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
    }
    return dst;
}
"""


def _host_clang_target_flags() -> list[str]:
    """Return explicit target triple flags for Windows COFF/MinGW-w64 ABI alignment with Verilator g++."""
    if sys.platform == "win32":
        return ["--target=x86_64-w64-mingw32"]
    return []


def audit_host_object_symbols(
    obj_path: Path,
    *,
    allow_debug_log: bool = False,
    nm_bin: str | None = None,
    deadline: float | None = None,
) -> list[str]:
    """Platform-normalized `nm -u -P` audit on emitted Host .o (zero libc/libm/malloc allowed)."""
    if nm_bin:
        nm_exe: str | None = nm_bin
    elif sys.platform == "win32":
        nm_exe = find_tool("llvm-nm") or find_tool("nm")
    else:
        nm_exe = find_tool("nm") or find_tool("llvm-nm")
    if not nm_exe:
        raise FileNotFoundError("'nm' / 'llvm-nm' not found in PATH or managed toolchain for Host .o symbol audit")
    from rtljet.compiler.subprocess_util import run_with_deadline

    proc = run_with_deadline([nm_exe, "-u", "-P", str(obj_path)], deadline=deadline, label="nm(cpu)")
    if proc.returncode != 0:
        raise RuntimeError(f"nm -u -P failed on '{obj_path}':\n{proc.stderr or proc.stdout}")
    allowed = {"rtljet_cpu_log"} if allow_debug_log else set()
    disallowed: list[str] = []
    for raw in proc.stdout.splitlines():
        toks = raw.strip().split()
        if not toks:
            continue
        sym = toks[0]
        # Platform normalization: strip Mach-O leading '_' ONLY on Darwin, and ELF '@VERSION' suffix
        if sys.platform == "darwin" and sym.startswith("_"):
            sym_norm = sym[1:]
        else:
            sym_norm = sym
        sym_norm = sym_norm.split("@", 1)[0]
        if sym_norm in allowed:
            continue
        disallowed.append(sym_norm)
    return disallowed


def _emit_refmodel_host_wrapper_ir(
    ci: int,
    rm: Any,
    entry_sym: str,
    host_entry_sig: Any,
    netlist: Netlist,
) -> str:
    """Emit fixed C-ABI LLVM wrapper: `define void @rtljet_rm_wrap_<i>(ptr %state, ptr %in_u64, ptr %out_u64)`."""
    lines = [
        f"define void @rtljet_rm_wrap_{ci}(ptr %state, ptr %in_u64, ptr %out_u64) {{",
        ".entry:",
    ]
    call_args: list[str] = []
    param_idx = 0
    if rm.state_bytes > 0:
        call_args.append("ptr %state")
        param_idx = 1
    host_in_types = host_entry_sig.param_types[param_idx : param_idx + len(rm.input_ports)]
    for idx, itype in enumerate(host_in_types):
        tw = int(itype[1:])
        gp = f"%.ip{idx}"
        lv = f"%.il{idx}"
        lines.append(f"  {gp} = getelementptr inbounds i64, ptr %in_u64, i64 {idx}")
        lines.append(f"  {lv} = load i64, ptr {gp}, align 8")
        if tw == 64:
            call_args.append(f"i64 {lv}")
        elif tw < 64:
            tr = f"%.it{idx}"
            lines.append(f"  {tr} = trunc i64 {lv} to i{tw}")
            call_args.append(f"i{tw} {tr}")
        else:
            ze = f"%.iz{idx}"
            lines.append(f"  {ze} = zext i64 {lv} to i{tw}")
            call_args.append(f"i{tw} {ze}")
    if rm.out_mode == "out_ptrs":
        for oi, op_name in enumerate(rm.output_ports):
            ow = max(64, netlist.ports[op_name].width)
            lines.append(f"  %.oa{oi} = alloca i{ow}, align 8")
            lines.append(f"  store i{ow} 0, ptr %.oa{oi}, align 8")
            call_args.append(f"ptr %.oa{oi}")
        lines.append(f"  call void @{entry_sym}({', '.join(call_args)})")
        for oi, op_name in enumerate(rm.output_ports):
            ow = netlist.ports[op_name].width
            lines.append(f"  %.ov{oi} = load i{ow}, ptr %.oa{oi}, align 8")
            if ow == 64:
                val64 = f"%.ov{oi}"
            else:
                lines.append(f"  %.oz{oi} = zext i{ow} %.ov{oi} to i64")
                val64 = f"%.oz{oi}"
            lines.append(f"  %.op{oi} = getelementptr inbounds i64, ptr %out_u64, i64 {oi}")
            lines.append(f"  store i64 {val64}, ptr %.op{oi}, align 8")
    else:
        ret_w = int(host_entry_sig.ret_type[1:])
        lines.append(f"  %.rv = call i{ret_w} @{entry_sym}({', '.join(call_args)})")
        ow = netlist.ports[rm.output_ports[0]].width
        port_s = netlist.ports[rm.output_ports[0]].signed
        ov_os = rm.output_signed[0] if rm.output_signed else None
        out_s = bool(ov_os) if ov_os is not None else port_s
        if ret_w == ow:
            cur = "%.rv"
        elif ret_w < ow:
            op = "sext" if out_s else "zext"
            lines.append(f"  %.rv2 = {op} i{ret_w} %.rv to i{ow}")
            cur = "%.rv2"
        else:
            lines.append(f"  %.rv2 = trunc i{ret_w} %.rv to i{ow}")
            cur = "%.rv2"
        if ow == 64:
            val64 = cur
        else:
            lines.append(f"  %.rv64 = zext i{ow} {cur} to i64")
            val64 = "%.rv64"
        lines.append(f"  store i64 {val64}, ptr %out_u64, align 8")
    lines.append("  ret void")
    lines.append("}")
    return "\n".join(lines)


def compile_host_models_object(
    vir: VerificationIR,
    netlist: Netlist,
    build_dir: Path,
    *,
    clang_bin: str | None = None,
    llvm_link_bin: str | None = None,
    nm_bin: str | None = None,
    deadline: float | None = None,
) -> tuple[Path | None, list[dict[str, str]], list[tuple[str, str | None]], tuple[tuple[str, str], ...]]:
    """Compile all attached Actors and RefModels into one audited Host `.o` file.

    Returns (obj_path_or_none, actor_syms, ref_syms, artifact_digests).
    """
    if not vir.actors and not vir.compares:
        return None, [], [], ()

    clang = clang_bin or find_tool("clang")
    linker = llvm_link_bin or find_tool("llvm-link")
    if not clang:
        raise FileNotFoundError("clang not found in PATH or managed toolchain for CPU backend Host .o compilation")
    if not linker:
        raise FileNotFoundError("llvm-link not found in PATH or managed toolchain for CPU backend Host .o compilation")
    vers = check_llvm_toolchain_versions(
        clang_bin=clang,
        llvm_link_bin=linker,
        required=("clang", "llvm-link", "opt", "llc"),
    )

    mod_ir_by_hash: dict[str, str] = {}
    mod_exports: dict[str, dict[str, str]] = {}
    wrapper_irs: list[str] = []
    actor_syms: list[dict[str, str]] = []
    ref_syms: list[tuple[str, str | None]] = []
    any_debug_log = False

    # 1. Actors (note: if two attachments of same actor have different debug_msg_base, resolve_ir produces distinct IRs)
    for _ai, att in enumerate(vir.actors):
        am: ActorModel = att.model  # type: ignore[assignment]
        meta: ActorMeta = am.meta
        if meta.uses_debug_log:
            any_debug_log = True
        ir_txt = am.resolve_ir("cpu", debug_msg_base=att.debug_msg_base)
        mhash = hashlib.sha256(ir_txt.encode("utf-8")).hexdigest()[:10]
        mod_ir_by_hash.setdefault(mhash, ir_txt)
        exp = mod_exports.setdefault(mhash, {})
        new_init = exp.setdefault(meta.init_symbol, f"__rtljet_cpu_m{mhash}_{meta.init_symbol}")
        new_drive = exp.setdefault(meta.drive_symbol, f"__rtljet_cpu_m{mhash}_{meta.drive_symbol}")
        new_step = exp.setdefault(meta.step_symbol, f"__rtljet_cpu_m{mhash}_{meta.step_symbol}")
        actor_syms.append({"init": new_init, "drive": new_drive, "step": new_step})

    # 2. RefModels + fixed C-ABI wrappers (re-parsed from Host IR signature!)
    for ci, cmp_ir in enumerate(vir.compares):
        rm = cmp_ir.model
        ir_txt = rm.resolve_ir("cpu")
        _, host_entry_sig, _ = audit_and_parse_ref_llvm(ir_txt, rm.entry, rm.reset_entry)
        expected_nparams = (1 if rm.state_bytes > 0 else 0) + len(rm.input_ports) + (
            len(rm.output_ports) if rm.out_mode == "out_ptrs" else 0
        )
        if len(host_entry_sig.param_types) != expected_nparams:
            raise ValueError(
                f"RTLJ_CPU_UNSUPPORTED_FEATURE: Host ABI for RefModel '{rm.entry}' lowered to "
                f"{len(host_entry_sig.param_types)} params {host_entry_sig.param_types} != expected {expected_nparams}."
            )
        p_off = 1 if rm.state_bytes > 0 else 0
        for itype in host_entry_sig.param_types[p_off : p_off + len(rm.input_ports)]:
            if not (itype.startswith("i") and itype[1:].isdigit() and int(itype[1:]) <= 64):
                raise ValueError(
                    f"RTLJ_CPU_UNSUPPORTED_FEATURE: Host ABI for RefModel '{rm.entry}' input type {itype!r} "
                    "is not a <=64-bit integer."
                )
        if rm.out_mode != "out_ptrs":
            rt = host_entry_sig.ret_type
            if not (rt.startswith("i") and rt[1:].isdigit() and int(rt[1:]) <= 64):
                raise ValueError(
                    f"RTLJ_CPU_UNSUPPORTED_FEATURE: Host ABI for RefModel '{rm.entry}' return type {rt!r} "
                    "is not a <=64-bit integer."
                )
        mhash = hashlib.sha256(ir_txt.encode("utf-8")).hexdigest()[:10]
        mod_ir_by_hash.setdefault(mhash, ir_txt)
        exp = mod_exports.setdefault(mhash, {})
        new_entry = exp.setdefault(rm.entry, f"__rtljet_cpu_m{mhash}_{rm.entry}")
        new_reset: str | None = None
        if rm.reset_entry is not None:
            new_reset = exp.setdefault(rm.reset_entry, f"__rtljet_cpu_m{mhash}_{rm.reset_entry}")
        param_sig = ", ".join(host_entry_sig.param_types)
        wrap_ir = (
            f"declare {host_entry_sig.ret_type} @{new_entry}({param_sig})\n"
            + _emit_refmodel_host_wrapper_ir(ci, rm, new_entry, host_entry_sig, netlist)
        )
        wrapper_irs.append(wrap_ir)
        ref_syms.append((f"rtljet_rm_wrap_{ci}", new_reset))

    build_dir.mkdir(parents=True, exist_ok=True)
    ll_paths: list[str] = []
    for idx, (mhash, ir_txt) in enumerate(mod_ir_by_hash.items()):
        ns_ir = namespace_llvm_module(ir_txt, f"cpu_{mhash}", mod_exports[mhash])
        p = build_dir / f"host_mod_{idx}.ll"
        p.write_text(ns_ir, encoding="utf-8")
        ll_paths.append(str(p))
    for wi, wir in enumerate(wrapper_irs):
        p = build_dir / f"host_wrap_{wi}.ll"
        p.write_text(wir, encoding="utf-8")
        ll_paths.append(str(p))

    from rtljet.compiler.subprocess_util import run_with_deadline

    linked_ll = build_dir / "host_all.ll"
    if len(ll_paths) == 1:
        shutil.copy2(ll_paths[0], linked_ll)
    else:
        proc = run_with_deadline([linker, "-S", *ll_paths, "-o", str(linked_ll)], deadline=deadline, label="llvm-link(cpu)")
        if proc.returncode != 0:
            raise RuntimeError(f"llvm-link failed for CPU Host .o:\n{proc.stderr or proc.stdout}")

    # Normalize source_filename so clang produces deterministic Host .o bytes across temp dirs
    linked_ir_txt = re.sub(
        r'^source_filename\s*=\s*"[^"]*"$',
        'source_filename = "rtljet_host_models.ll"',
        linked_ll.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    linked_ll.write_text(linked_ir_txt, encoding="utf-8")

    target_flags = _host_clang_target_flags()
    obj_path = build_dir / "host_models.o"
    compile_cmd = [clang, *target_flags, "-O2", "-c", "-x", "ir", "-fno-builtin", "-", "-o", str(obj_path)]
    proc_c = run_with_deadline(compile_cmd, input=linked_ir_txt, deadline=deadline, label="clang(cpu)")
    if proc_c.returncode != 0:
        raise RuntimeError(f"clang Host .o compilation failed:\n{proc_c.stderr or proc_c.stdout}")

    # Platform-normalized nm -u audit; if backend lowered llvm.memset/memcpy to libc calls, link bare-metal fallbacks
    undef = audit_host_object_symbols(obj_path, allow_debug_log=any_debug_log, nm_bin=nm_bin, deadline=deadline)
    mem_fallbacks = {"memset", "memcpy", "memmove"}
    if undef and set(undef).issubset(mem_fallbacks):
        mem_c = build_dir / "bare_memops.c"
        mem_ll = build_dir / "bare_memops.ll"
        mem_c.write_text(_BARE_METAL_MEMOPS_C, encoding="utf-8")
        p_m = run_with_deadline(
            [
                clang,
                *target_flags,
                "-O2",
                "-S",
                "-emit-llvm",
                "-ffreestanding",
                "-fno-builtin",
                str(mem_c),
                "-o",
                str(mem_ll),
            ],
            deadline=deadline,
            label="clang bare_memops(cpu)",
        )
        if p_m.returncode != 0:
            raise RuntimeError(f"clang bare_memops failed:\n{p_m.stderr or p_m.stdout}")
        # Mark memops internal and keep them alive past GlobalDCE so x86-64 lowering of
        # @llvm.memset/@llvm.memcpy/@llvm.memmove resolves against local symbols (`t`) without
        # colliding with libc in the Verilator binary.
        mem_ir = strip_llvm_module_headers(mem_ll.read_text(encoding="utf-8"))
        mem_ir = re.sub(r"^define\s+(?:dso_local\s+)?", "define internal ", mem_ir, flags=re.MULTILINE)
        mem_ir += (
            '\n@llvm.compiler.used = appending global [3 x ptr] '
            '[ptr @memset, ptr @memcpy, ptr @memmove], section "llvm.metadata"\n'
        )
        mem_ll.write_text(mem_ir, encoding="utf-8")
        linked2 = build_dir / "host_all_mem.ll"
        p_l2 = run_with_deadline(
            [linker, "-S", str(linked_ll), str(mem_ll), "-o", str(linked2)],
            deadline=deadline,
            label="llvm-link bare_memops(cpu)",
        )
        if p_l2.returncode == 0:
            linked2_txt = re.sub(
                r'^source_filename\s*=\s*"[^"]*"$',
                'source_filename = "rtljet_host_models.ll"',
                linked2.read_text(encoding="utf-8"),
                flags=re.MULTILINE,
            )
            p_c2 = run_with_deadline(
                [clang, *target_flags, "-O2", "-c", "-x", "ir", "-fno-builtin", "-", "-o", str(obj_path)],
                input=linked2_txt,
                deadline=deadline,
                label="clang host_models_mem(cpu)",
            )
            if p_c2.returncode == 0:
                undef = audit_host_object_symbols(
                    obj_path, allow_debug_log=any_debug_log, nm_bin=nm_bin, deadline=deadline
                )

    if undef:
        raise RuntimeError(
            f"RTLJ_ABI_UNRESOLVED_SYMBOL: Host object '{obj_path.name}' has forbidden undefined symbols: "
            f"{sorted(set(undef))}. Compile C models with -ffreestanding -fno-builtin and eliminate libc/libm calls."
        )

    obj_sha = hashlib.sha256(obj_path.read_bytes()).hexdigest()
    ver_str = ",".join(f"{k}={vers[k]}" for k in sorted(vers))
    flag_str = ",".join([*target_flags, "-O2", "-fno-builtin"])
    recipe = f"clang={Path(clang).resolve()}|arch={platform.machine()}|plat={sys.platform}|vers={ver_str}|flags={flag_str}"
    digests = (("host_models_o_sha256", obj_sha), ("host_models_recipe", recipe))
    return obj_path, actor_syms, ref_syms, digests


# =============================================================================
# C++ Expression Emitter for AssertionIR / CoverpointIR / CompareIR Conditions
# =============================================================================


def _cpp_mask_expr(val_expr: str, width: int) -> str:
    if width >= 64:
        return f"uint64_t({val_expr})"
    mask = (1 << width) - 1
    return f"(uint64_t({val_expr}) & UINT64_C(0x{mask:x}))"


def _cpp_sext_i64(val_expr: str, width: int) -> str:
    if width >= 64:
        return f"static_cast<int64_t>({val_expr})"
    sh = 64 - width
    return f"(static_cast<int64_t>(uint64_t({val_expr}) << {sh}) >> {sh})"


def _emit_expr_cpp_typed(
    expr: Expr,
    *,
    port_widths: Mapping[str, int],
    port_signed: Mapping[str, bool],
) -> tuple[str, int]:
    """Emit width- and signedness-exact C++ expression matching expr.py::emit_expr_ir (<=64b)."""
    if isinstance(expr, IntLit):
        if expr.value < 0:
            w = max(2, (-expr.value - 1).bit_length() + 1)
            uval = expr.value & ((1 << w) - 1)
            return f"UINT64_C(0x{uval:x})", w
        w = max(1, expr.value.bit_length())
        return f"UINT64_C(0x{expr.value:x})", w
    if isinstance(expr, PortRef):
        w = port_widths[expr.name]
        return _cpp_mask_expr(f"dut->{expr.name}", w), w
    if isinstance(expr, PrevRef):
        w = port_widths[expr.name]
        return _cpp_mask_expr(f"prev_{expr.name}", w), w
    if isinstance(expr, UnaryOp):
        inner, w = _emit_expr_cpp_typed(expr.operand, port_widths=port_widths, port_signed=port_signed)
        if expr.op == "!":
            return f"((({inner}) == UINT64_C(0)) ? UINT64_C(1) : UINT64_C(0))", 1
        if expr.op == "~":
            return _cpp_mask_expr(f"(~({inner}))", w), w
        if expr.op == "-":
            return _cpp_mask_expr(f"(UINT64_C(0) - ({inner}))", w), w
        raise ValueError(f"Unsupported unary op {expr.op!r} in CPU expr")
    if isinstance(expr, BinaryOp):
        lhs, lw = _emit_expr_cpp_typed(expr.left, port_widths=port_widths, port_signed=port_signed)
        rhs, rw = _emit_expr_cpp_typed(expr.right, port_widths=port_widths, port_signed=port_signed)
        if expr.op == "&&":
            return f"((({lhs}) != UINT64_C(0) && ({rhs}) != UINT64_C(0)) ? UINT64_C(1) : UINT64_C(0))", 1
        if expr.op == "||":
            return f"((({lhs}) != UINT64_C(0) || ({rhs}) != UINT64_C(0)) ? UINT64_C(1) : UINT64_C(0))", 1
        if expr.op == "->":
            return f"((({lhs}) == UINT64_C(0) || ({rhs}) != UINT64_C(0)) ? UINT64_C(1) : UINT64_C(0))", 1
        ls = _expr_is_signed(expr.left, port_signed)
        rs = _expr_is_signed(expr.right, port_signed)
        if expr.op in EXPR_CMP_OPS:
            if ls or rs:
                l_s = f"static_cast<__int128>({_cpp_sext_i64(lhs, lw)})" if ls else f"static_cast<__int128>({_cpp_mask_expr(lhs, lw)})"
                r_s = f"static_cast<__int128>({_cpp_sext_i64(rhs, rw)})" if rs else f"static_cast<__int128>({_cpp_mask_expr(rhs, rw)})"
                return f"((({l_s}) {expr.op} ({r_s})) ? UINT64_C(1) : UINT64_C(0))", 1
            return f"((({lhs}) {expr.op} ({rhs})) ? UINT64_C(1) : UINT64_C(0))", 1
        w = max(lw, rw)
        l_ext = _cpp_mask_expr(_cpp_sext_i64(lhs, lw), w) if (ls and lw < w) else _cpp_mask_expr(lhs, w)
        r_ext = _cpp_mask_expr(_cpp_sext_i64(rhs, rw), w) if (rs and rw < w) else _cpp_mask_expr(rhs, w)
        if expr.op in EXPR_BITWISE_OPS:
            return _cpp_mask_expr(f"(({l_ext}) {expr.op} ({r_ext}))", w), w
        raise ValueError(f"Unsupported binary op {expr.op!r} in CPU expr")
    raise TypeError(f"Unsupported expr node {type(expr).__name__} in CPU backend")


def _emit_expr_cpp(
    expr: Expr,
    *,
    port_widths: Mapping[str, int],
    port_signed: Mapping[str, bool],
) -> str:
    code, _ = _emit_expr_cpp_typed(expr, port_widths=port_widths, port_signed=port_signed)
    return code


def _cpp_port_read(dut_port: str, width: int, dst_ptr_expr: str, offset: int, pf_storage_bytes: int, pf_signed: bool, dut_signed: bool) -> list[str]:
    """Emit C++ lines packing DUT port into struct at `dst_ptr_expr + offset` (with >64b top-limb mask and safe copy size)."""
    lines: list[str] = []
    if width > 64:
        limbs = (width + 31) // 32
        lines.append(f"      std::memset({dst_ptr_expr} + {offset}, 0, {pf_storage_bytes});")
        for li in range(min(limbs, pf_storage_bytes // 4)):
            rem = min(32, width - li * 32)
            mask = f" & 0x{((1 << rem) - 1):x}u" if rem < 32 else ""
            lines.append(
                f"      {{ uint32_t _v = uint32_t(dut->{dut_port}[{li}]){mask}; "
                f"std::memcpy({dst_ptr_expr} + {offset + li * 4}, &_v, 4); }}"
            )
        return lines
    copy_bytes = min(8, pf_storage_bytes)
    mask_u = f" & 0x{((1 << width) - 1):x}ULL" if width < 64 else ""
    if pf_storage_bytes > 8:
        lines.append(f"      std::memset({dst_ptr_expr} + {offset}, 0, {pf_storage_bytes});")
    if pf_signed and dut_signed and width < copy_bytes * 8:
        lines.append(
            f"      {{ uint64_t _r = uint64_t(dut->{dut_port}){mask_u}; "
            f"if (_r & (1ULL << {width - 1})) _r |= (~0ULL << {width}); "
            f"std::memcpy({dst_ptr_expr} + {offset}, &_r, {copy_bytes}); }}"
        )
    else:
        lines.append(
            f"      {{ uint64_t _r = uint64_t(dut->{dut_port}){mask_u}; "
            f"std::memcpy({dst_ptr_expr} + {offset}, &_r, {copy_bytes}); }}"
        )
    return lines


def _cpp_port_write_from_struct(dut_port: str, width: int, src_ptr_expr: str, offset: int, pf_storage_bytes: int, reset_val: int, drv_rst_expr: str) -> list[str]:
    """Emit C++ lines unpacking struct field at `src_ptr_expr + offset` to DUT port with reset override & safe copy size."""
    lines: list[str] = []
    if width > 64:
        limbs = (width + 31) // 32
        for li in range(limbs):
            rem = min(32, width - li * 32)
            mask = (1 << rem) - 1
            rv_limb = (reset_val >> (li * 32)) & mask
            if (li + 1) * 4 <= pf_storage_bytes:
                lines.append(
                    f"      {{ uint32_t _v = 0; std::memcpy(&_v, {src_ptr_expr} + {offset + li * 4}, 4); "
                    f"_v &= 0x{mask:x}u; dut->{dut_port}[{li}] = ({drv_rst_expr}) ? {rv_limb}u : _v; }}"
                )
            else:
                lines.append(f"      dut->{dut_port}[{li}] = ({drv_rst_expr}) ? {rv_limb}u : 0u;")
        return lines
    copy_bytes = min(8, pf_storage_bytes)
    mask_u = f"0x{((1 << width) - 1):x}ULL"
    rval = reset_val & ((1 << width) - 1)
    lines.append(
        f"      {{ uint64_t _v = 0; std::memcpy(&_v, {src_ptr_expr} + {offset}, {copy_bytes}); "
        f"_v &= {mask_u}; dut->{dut_port} = ({drv_rst_expr}) ? {rval}ULL : _v; }}"
    )
    return lines


# =============================================================================
# Honest Support Matrix Validation
# =============================================================================


def validate_cpu_support_matrix(
    bench: Any,
    vir: VerificationIR,
    netlist: Netlist,
) -> None:
    """Enforce honest CPU support matrix, failing fast with RTLJ_CPU_UNSUPPORTED_FEATURE."""
    if any(Path(s).suffix.lower() == ".json" for s in bench.sources):
        raise ValueError(
            "RTLJ_CPU_UNSUPPORTED_FEATURE: backend='cpu' requires original Verilog/SV source files "
            "(JSON netlists cannot be compiled by Verilator)."
        )
    if vir.clocks and getattr(bench, "mode", "auto") in ("bitsliced", "warp-kway"):
        from rtljet.compiler.capabilities import validate_backend_features

        validate_backend_features(bench.mode, ("multi_clock",))
    if getattr(bench, "mode", "auto") not in ("auto", "word"):
        raise ValueError(
            f"RTLJ_CPU_UNSUPPORTED_FEATURE: backend='cpu' does not support mode={bench.mode!r}; "
            "use mode='auto' or mode='word'."
        )
    for drv in vir.stream_drivers:
        if isinstance(drv.sampler, Range) and drv.width > 128:
            raise ValueError(
                f"RTLJ_CPU_UNSUPPORTED_FEATURE: StreamDriver '{drv.name}' Range sampler "
                f"width={drv.width} > 128 is not supported on backend='cpu'."
            )
    if vir.crosses:
        raise ValueError("RTLJ_CPU_UNSUPPORTED_FEATURE: CrossIR is GPU-only on backend='cpu'.")
    for cmp_ir in vir.compares:
        for p in (*cmp_ir.model.input_ports, *cmp_ir.model.output_ports):
            if p in netlist.ports and netlist.ports[p].width > 64:
                raise ValueError(
                    f"RTLJ_CPU_UNSUPPORTED_FEATURE: Compare '{cmp_ir.name}' RefModel port '{p}' "
                    f"has width {netlist.ports[p].width} > 64 (not supported on CPU fixed-u64 wrapper on backend='cpu')."
                )
    # Reject >64-bit ports referenced in CPU Exprs (Assertions, Coverpoints, Compare gates)
    exprs_to_check: list[tuple[str, Expr | None]] = []
    for a in vir.assertions:
        exprs_to_check.extend([(f"assertion '{a.name}'", a.expr), (f"assertion '{a.name}'.when", a.when)])
    for c in vir.coverpoints:
        exprs_to_check.extend([(f"cover '{c.name}'", c.expr), (f"cover '{c.name}'.when", c.when)])
    for cm in vir.compares:
        exprs_to_check.extend([
            (f"compare '{cm.name}'.step_on", cm.model.step_on),
            (f"compare '{cm.name}'.emit_on", cm.emit_on),
            (f"compare '{cm.name}'.when", cm.when),
        ])
    def _check_expr_lits(ex: Expr, label: str) -> None:
        if isinstance(ex, IntLit):
            if ex.value < -(1 << 63) or ex.value >= (1 << 64):
                raise ValueError(
                    f"RTLJ_CPU_UNSUPPORTED_FEATURE: {label} contains >64-bit integer literal {ex.value}."
                )
        elif isinstance(ex, UnaryOp):
            _check_expr_lits(ex.operand, label)
        elif isinstance(ex, BinaryOp):
            _check_expr_lits(ex.left, label)
            _check_expr_lits(ex.right, label)

    for label, ex in exprs_to_check:
        if ex is None:
            continue
        _check_expr_lits(ex, label)
        p_set, prev_set = collect_ports(ex)
        for pname in p_set | prev_set:
            if pname in netlist.ports and netlist.ports[pname].width > 64:
                raise ValueError(
                    f"RTLJ_CPU_UNSUPPORTED_FEATURE: {label} references wide port '{pname}' "
                    f"({netlist.ports[pname].width}b > 64b) in CPU expression."
                )
    r_asserts, r_assumes, r_covers, r_prints, r_inits = netlist.classified_formal_cells()
    if r_asserts or r_assumes or r_covers or r_prints or r_inits:
        raise ValueError(
            "RTLJ_CPU_UNSUPPORTED_FEATURE: RTL native $assert/$assume/$cover/$print/$initstate cells are GPU-only "
            "in (Verilator uses --no-assert)."
        )


# =============================================================================
# Same-Source Moore C++ Verilator Harness Generator
# =============================================================================


def _generate_cpu_bench_cpp(
    *,
    top: str,
    netlist: Netlist,
    vir: VerificationIR,
    plan: StimulusPlan,
    adapter_meta: WordVerifyAdapter,
    actor_syms: Sequence[Mapping[str, str]],
    ref_syms: Sequence[tuple[str, str | None]],
    manifest_stub: dict[str, Any],
    trace_fmt: str | None,
) -> str:
    port_widths = {p.name: p.width for p in netlist.ports.values()}
    port_signed = {p.name: p.signed for p in netlist.ports.values()}

    # 1. Extern C declarations for Host .o Actors & RefModel wrappers
    extern_decls: list[str] = []
    seen_ext: set[str] = set()
    for art, sym in zip(adapter_meta._actor_rt, actor_syms):
        has_rt = int(art.get("rt_param_count", 0)) > 0
        step_sig = (
            f'int32_t {sym["step"]}(void*, const void*, const void*, const uint32_t*);'
            if has_rt
            else f'int32_t {sym["step"]}(void*, const void*, const void*);'
        )
        for fn_name, sig in (
            (sym["init"], f'void {sym["init"]}(void*, uint64_t);'),
            (sym["drive"], f'void {sym["drive"]}(void*, void*);'),
            (sym["step"], step_sig),
        ):
            if fn_name not in seen_ext:
                seen_ext.add(fn_name)
                extern_decls.append(f"  {sig}")
    for wrap_sym, rst_sym in ref_syms:
        if wrap_sym not in seen_ext:
            seen_ext.add(wrap_sym)
            extern_decls.append(f"  void {wrap_sym}(void*, const uint64_t*, uint64_t*);")
        if rst_sym is not None and rst_sym not in seen_ext:
            seen_ext.add(rst_sym)
            extern_decls.append(f"  void {rst_sym}(void*);")

    # 2. Global debug_log tag table (3-digit octal-escaped UTF-8 C++ string literals: fixed 3-char width, never eats following hex digits!)
    def _cpp_str_lit(s: str) -> str:
        esc = "".join(
            f"\\{b:03o}" if (b < 0x20 or b >= 0x7F or b in (0x22, 0x5C)) else chr(b)
            for b in s.encode("utf-8")
        )
        return f'"{esc}"'

    debug_entries: list[str] = []
    for att in vir.actors:
        meta: ActorMeta = att.model.meta  # type: ignore[attr-defined]
        for tag in meta.debug_log_tags:
            debug_entries.append("  " + _cpp_str_lit(f"{att.name}.{tag}"))
    debug_table_cpp = ",\n".join(debug_entries) if debug_entries else '  ""'

    # 3. random init lines (if random_init=True)
    public_unreset = resolve_injectable_unreset_dffs(manifest_stub) if manifest_stub.get("random_init") else []
    r06_lines = emit_random_init_verilator_lines(
        public_unreset,
        top=top,
        seed_expr="base_seed",
        inst_expr="inst_id",
    )

    # 4. Output signature mixing lines
    obs_sig_lines, _ = emit_verilator_obs_sig_lines(
        "word",
        [{"name": p.name, "width": p.width} for p in sorted(netlist.output_ports, key=lambda x: x.name)],
    )

    # 5. StimulusPlan remaining inputs driving (exact match to WordVerifyAdapter.emit_inputs!)
    stim_lines: list[str] = []
    for entry in plan.entries:
        if entry.kind == "actor":
            continue
        pname = entry.port_name
        w = entry.width
        if entry.kind == "const":
            if w <= 64:
                stim_lines.append(f"      dut->{pname} = {entry.const_val}ULL;")
            else:
                for li in range((w + 31) // 32):
                    rem = min(32, w - li * 32)
                    lv = (entry.const_val >> (li * 32)) & ((1 << rem) - 1)
                    stim_lines.append(f"      dut->{pname}[{li}] = {lv}u;")
        elif entry.kind == "undriven_zero":
            if w <= 64:
                stim_lines.append(f"      dut->{pname} = 0ULL;")
            else:
                for li in range((w + 31) // 32):
                    stim_lines.append(f"      dut->{pname}[{li}] = 0u;")
        elif entry.kind == "ready":
            if entry.ready_prob <= 0.0:
                stim_lines.append(f"      dut->{pname} = 0;")
            elif entry.ready_prob >= 1.0:
                stim_lines.append(f"      dut->{pname} = is_active ? 1 : 0;")
            else:
                thresh = min(0xFFFFFFFF, max(1, int(round(entry.ready_prob * 4294967296.0))))
                s_const = ((entry.ready_stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF
                stim_lines.append(
                    f"      dut->{pname} = (is_active && (rtljet_philox4x32_10(cyc, 19088743u ^ {s_const}u, base_seed, inst_id) < {thresh}u)) ? 1 : 0;"
                )
        elif entry.kind == "constraint":
            assert entry.constraint is not None
            skey = (0xC0570000 + entry.constraint_idx * 31337) & 0xFFFFFFFF
            stim_lines.append(emit_constrained_word_cpp(pname, w, entry.constraint, skey))
        elif entry.kind == "undriven":
            cidx = entry.undriven_chunk_idx
            sid_base = 0x5A5A + cidx
            n_limbs = (w + 31) // 32
            if w <= 32:
                s_const = ((sid_base + 1) * 0x9E3779B9) & 0xFFFFFFFF
                mask = (1 << w) - 1
                stim_lines.append(
                    f"      dut->{pname} = rtljet_philox4x32_10(cyc, {cidx + 1}u ^ {s_const}u, base_seed, inst_id) & 0x{mask:x}u;"
                )
            elif w <= 64:
                s0 = ((sid_base + 1) * 0x9E3779B9) & 0xFFFFFFFF
                s1 = ((sid_base + 1009 + 1) * 0x9E3779B9) & 0xFFFFFFFF
                rem = w - 32
                m1 = (1 << rem) - 1
                stim_lines.append(
                    f"      {{ uint64_t _lo = rtljet_philox4x32_10(cyc, {cidx + 1}u ^ {s0}u, base_seed, inst_id); "
                    f"uint64_t _hi = rtljet_philox4x32_10(cyc, {cidx + 1}u ^ {s1}u, base_seed, inst_id) & 0x{m1:x}u; "
                    f"dut->{pname} = _lo | (_hi << 32); }}"
                )
            else:
                for li in range(n_limbs):
                    s_c = ((sid_base + li * 1009 + 1) * 0x9E3779B9) & 0xFFFFFFFF
                    rem = min(32, w - li * 32)
                    m = (1 << rem) - 1
                    stim_lines.append(
                        f"      dut->{pname}[{li}] = rtljet_philox4x32_10(cyc, {cidx + 1}u ^ {s_c}u, base_seed, inst_id) & 0x{m:x}u;"
                    )

    all_rsts = all_reset_ports_from_manifest(plan.reset_port, dict(plan.reset_aliases))
    if all_rsts:
        rst_expr = "eff_reset ? 0 : 1" if plan.reset_active_low else "eff_reset ? 1 : 0"
        for rp in all_rsts:
            stim_lines.append(f"      dut->{rp} = {rst_expr};")

    # 6. Actor Phase A (drive) & Phase B (repack, reset/step, check_hits, fault latch)
    act_alloc_lines: list[str] = []
    act_init_lines: list[str] = []
    act_drive_lines: list[str] = []
    act_step_lines: list[str] = []
    seq_indices: list[int] = []
    ml = adapter_meta.metric_layout
    ac_slot_cursor = ml.actor_check_base_offset
    am_slot_cursor = ml.actor_metric_base_offset

    for art in adapter_meta._actor_rt:
        ai = art["idx"]
        att = art["att"]
        meta: ActorMeta = art["meta"]
        pmap: dict[str, str] = art["port_map"]
        sym = actor_syms[ai]
        if meta.is_sequencer:
            seq_indices.append(ai)
        in_sz = max(8, meta.in_struct_bytes)
        out_sz = max(8, meta.out_struct_bytes)
        s_mix = ((att.stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF

        act_alloc_lines.append(f"    alignas(16) uint8_t act_ctx_{ai}[{meta.state_bytes}];")
        act_alloc_lines.append(f"    alignas(8) uint8_t act_in_{ai}[{in_sz}];")
        act_alloc_lines.append(f"    alignas(8) uint8_t act_out_{ai}[{out_sz}];")
        act_alloc_lines.append(f"    bool act_done_{ai} = false;")
        act_alloc_lines.append(f"    uint32_t act_epoch_{ai} = 0;")

        act_init_lines.append(f"    std::memset(act_ctx_{ai}, 0, {meta.state_bytes});")
        act_init_lines.append(f"    std::memset(act_in_{ai}, 0, {in_sz});")
        act_init_lines.append(f"    std::memset(act_out_{ai}, 0, {out_sz});")
        act_init_lines.append(f"    const uint32_t act_k0_{ai} = base_seed ^ {s_mix}u;")
        act_init_lines.append(f"    const uint64_t act_seed_{ai} = uint64_t(act_k0_{ai}) | (uint64_t(inst_id) << 32);")
        act_init_lines.append(f"    {sym['init']}(act_ctx_{ai}, act_seed_{ai});")

        # Phase A: drive
        act_drive_lines.append(f"      {sym['drive']}(act_ctx_{ai}, act_in_{ai});")
        drv_rst = "eff_reset" if att.reset_policy == "effective" else "(!is_active)"
        for pf in meta.drive_fields:
            dut_p = pmap[pf.name]
            act_drive_lines.extend(
                _cpp_port_write_from_struct(dut_p, port_widths[dut_p], f"act_in_{ai}", pf.offset, pf.storage_bytes, pf.reset_val, drv_rst)
            )

        # Phase B: repack final effective DUT inputs into act_in, pack observe_ports into act_out
        for pf in meta.drive_fields:
            dut_p = pmap[pf.name]
            act_step_lines.extend(
                _cpp_port_read(dut_p, port_widths[dut_p], f"act_in_{ai}", pf.offset, pf.storage_bytes, pf.signed, port_signed[dut_p])
            )
        for pf in meta.observe_fields:
            dut_p = pmap[pf.name]
            act_step_lines.extend(
                _cpp_port_read(dut_p, port_widths[dut_p], f"act_out_{ai}", pf.offset, pf.storage_bytes, pf.signed, port_signed[dut_p])
            )

        step_rst = "eff_reset" if att.reset_policy == "effective" else "(!is_active)"
        act_step_lines.append(f"      if ({step_rst}) {{")
        if meta.has_std_header:
            if vir.mid_reset_prob > 0.0 and att.reset_policy == "effective":
                act_step_lines.append(f"        uint32_t _saved_ctr = 0; std::memcpy(&_saved_ctr, act_ctx_{ai} + 8, 4);")
                act_step_lines.append(f"        std::memset(act_ctx_{ai}, 0, {meta.state_bytes});")
                act_step_lines.append(f"        {sym['init']}(act_ctx_{ai}, act_seed_{ai});")
                act_step_lines.append(f"        uint32_t _new_ctr = is_active ? _saved_ctr : 0u; std::memcpy(act_ctx_{ai} + 8, &_new_ctr, 4);")
            else:
                act_step_lines.append(f"        std::memset(act_ctx_{ai}, 0, {meta.state_bytes});")
                act_step_lines.append(f"        {sym['init']}(act_ctx_{ai}, act_seed_{ai});")
        else:
            act_step_lines.append(f"        if (is_active) ++act_epoch_{ai};")
            act_step_lines.append(f"        uint32_t _ek0 = act_k0_{ai} ^ (act_epoch_{ai} * {ACTOR_RESET_EPOCH_MIX}u);")
            act_step_lines.append("        uint64_t _eseed = uint64_t(_ek0) | (uint64_t(inst_id) << 32);")
            act_step_lines.append(f"        std::memset(act_ctx_{ai}, 0, {meta.state_bytes});")
            act_step_lines.append(f"        {sym['init']}(act_ctx_{ai}, _eseed);")
        act_step_lines.append(f"        act_done_{ai} = false;")
        act_step_lines.append(f"      }} else if (!act_done_{ai}) {{")
        if meta.uses_debug_log:
            act_step_lines.append("        g_cur_cyc = cyc; g_cur_inst = inst_id;")
        rt_cnt = int(art.get("rt_param_count", 0))
        if rt_cnt > 0:
            rt_off = int(art["rt_param_offset"])
            act_step_lines.append(
                f"        int32_t _rc = {sym['step']}(act_ctx_{ai}, act_in_{ai}, act_out_{ai}, rt_params.data() + {rt_off}u);"
            )
        else:
            act_step_lines.append(f"        int32_t _rc = {sym['step']}(act_ctx_{ai}, act_in_{ai}, act_out_{ai});")
        has_chk = bool(meta.has_std_header and meta.check_sites)
        has_met = bool(meta.has_std_header and getattr(meta, "metric_names", ()))
        if has_chk or has_met:
            act_step_lines.append("        if (is_active) {")
            if has_chk:
                assert meta.check_hits_offset is not None
                for k in range(len(meta.check_sites)):
                    act_step_lines.append(
                        f"          {{ uint32_t _h = 0; std::memcpy(&_h, act_ctx_{ai} + {meta.check_hits_offset + 4 * k}, 4); "
                        f"metrics[{ac_slot_cursor}] += uint64_t(_h); }}"
                    )
                    ac_slot_cursor += 1
            if has_met:
                assert meta.metric_deltas_offset is not None
                for m in range(len(meta.metric_names)):
                    act_step_lines.append(
                        f"          {{ uint64_t _d = 0; std::memcpy(&_d, act_ctx_{ai} + {meta.metric_deltas_offset + 8 * m}, 8); "
                        f"metrics[{am_slot_cursor}] += _d; }}"
                    )
                    am_slot_cursor += 1
            act_step_lines.append("        }")
        act_step_lines.append(f"        if (_rc == 1) {{ act_done_{ai} = true; }}")
        act_step_lines.append("        else if (_rc < 0 && is_active) {")
        rt_cid = art["rt_cid"]
        chk_base = art["check_base_cid"]
        if meta.has_std_header:
            act_step_lines.append(f"          uint64_t _fa = 0, _fe = 0; std::memcpy(&_fa, act_ctx_{ai} + 32, 8); std::memcpy(&_fe, act_ctx_{ai} + 40, 8);")
            act_step_lines.append(f"          uint32_t _cid = (_rc <= -16) ? uint32_t({chk_base} + (-16 - _rc)) : {rt_cid}u;")
            act_step_lines.append("          uint32_t _sub = (_rc == -1) ? 6u : ((_rc == -2) ? 7u : ((_rc <= -16) ? 8u : 9u));")
            act_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
            act_step_lines.append("          _al[0] = uint32_t(_fa & 0xFFFFFFFFu); if (MAX_FAIL_LIMBS > 1) _al[1] = uint32_t(_fa >> 32);")
            act_step_lines.append("          _el[0] = uint32_t(_fe & 0xFFFFFFFFu); if (MAX_FAIL_LIMBS > 1) _el[1] = uint32_t(_fe >> 32);")
            act_step_lines.append("          latch_inst_fail(inst_fail, active_cyc, _cid, _sub, _al, _el);")
        else:
            act_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
            act_step_lines.append("          _al[0] = uint32_t(-_rc);")
            act_step_lines.append(f"          latch_inst_fail(inst_fail, active_cyc, {rt_cid}u, 9u, _al, _el);")
        act_step_lines.append("        }")
        act_step_lines.append("      }")

    # 6b. StreamDriverIR Phase A (drive) & Phase B (handshake update & metrics)
    drv_alloc_lines: list[str] = []
    drv_drive_lines: list[str] = []
    drv_step_lines: list[str] = []
    for di, drv in enumerate(vir.stream_drivers):
        w = drv.width
        n_limbs = (w + 31) // 32
        d_slot = ml.stream_drivers_offset + di * 2
        drv_alloc_lines.append(f"    bool drv_{di}_hold = false;")
        if w <= 64:
            drv_alloc_lines.append(f"    uint64_t drv_{di}_hdata = 0ULL;")
            drv_alloc_lines.append(f"    uint64_t drv_{di}_cur_d = 0ULL;")
        else:
            drv_alloc_lines.append(f"    uint32_t drv_{di}_hdata[{n_limbs}] = {{}};")
            drv_alloc_lines.append(f"    uint32_t drv_{di}_cur_d[{n_limbs}] = {{}};")
        drv_alloc_lines.append(f"    bool drv_{di}_hlast = false, drv_{di}_hfirst = false;")
        drv_alloc_lines.append(f"    uint32_t drv_{di}_hidx = 0u, drv_{di}_widx = 0u, drv_{di}_fidx = 0u;")
        drv_alloc_lines.append(f"    bool drv_{di}_cur_v = false, drv_{di}_cur_l = false, drv_{di}_cur_f = false;")
        drv_alloc_lines.append(f"    uint32_t drv_{di}_cur_i = 0u;")

        # Phase A: PRNG + sampler + bubble + hold mux + DUT port drive
        drv_drive_lines.append("      {")
        if w <= 64:
            mask_w = (1 << w) - 1
            raw_w = max(w, 32) if isinstance(drv.sampler, (Weighted, Range)) else w
            if raw_w <= 32:
                s0 = ((drv.stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF
                raw_mask = f" & 0x{((1 << raw_w) - 1):x}u" if raw_w < 32 else ""
                drv_drive_lines.append(
                    f"        uint64_t _raw = uint64_t(rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {s0}u, base_seed, inst_id){raw_mask});"
                )
            else:
                s0 = ((drv.stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF
                s1 = ((drv.stream_id + 1009 + 1) * 0x9E3779B9) & 0xFFFFFFFF
                rem = raw_w - 32
                m1 = (1 << rem) - 1
                drv_drive_lines.append(
                    f"        uint64_t _rlo = uint64_t(rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {s0}u, base_seed, inst_id));"
                )
                drv_drive_lines.append(
                    f"        uint64_t _rhi = uint64_t(rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {s1}u, base_seed, inst_id) & 0x{m1:x}u);"
                )
                drv_drive_lines.append("        uint64_t _raw = _rlo | (_rhi << 32);")

            if isinstance(drv.sampler, FullRandom):
                m_str = f" & UINT64_C(0x{mask_w:x})" if w < 64 else ""
                drv_drive_lines.append(f"        uint64_t _new_d = _raw{m_str};")
            elif isinstance(drv.sampler, Mask):
                m_val = drv.sampler.mask & mask_w
                f_val = drv.sampler.fixed_ones & mask_w
                drv_drive_lines.append(
                    f"        uint64_t _new_d = ((_raw & UINT64_C(0x{m_val:x})) | UINT64_C(0x{f_val:x})) & UINT64_C(0x{mask_w:x});"
                )
            elif isinstance(drv.sampler, Range):
                lo = drv.sampler.lo & mask_w
                hi = drv.sampler.hi & mask_w
                if lo == hi:
                    drv_drive_lines.append(f"        uint64_t _new_d = UINT64_C(0x{lo:x});")
                elif (hi - lo + 1) == (1 << w):
                    m_str = f" & UINT64_C(0x{mask_w:x})" if w < 64 else ""
                    drv_drive_lines.append(f"        uint64_t _new_d = _raw{m_str};")
                else:
                    span = hi - lo + 1
                    m_str = f" & UINT64_C(0x{mask_w:x})" if w < 64 else ""
                    drv_drive_lines.append(
                        f"        uint64_t _new_d = ((_raw % UINT64_C(0x{span:x})) + UINT64_C(0x{lo:x})){m_str};"
                    )
            elif isinstance(drv.sampler, Weighted):
                total_w = sum(wt for _, wt in drv.sampler.entries)
                drv_drive_lines.append(f"        uint32_t _pick = uint32_t(_raw & 0xFFFFFFFFULL) % {total_w}u;")
                drv_drive_lines.append(f"        uint64_t _new_d = UINT64_C(0x{(drv.sampler.entries[-1][0] & mask_w):x});")
                cum = 0
                for ei, (val, wt) in enumerate(drv.sampler.entries[:-1]):
                    cum += wt
                    kw = "if" if ei == 0 else "else if"
                    drv_drive_lines.append(
                        f"        {kw} (_pick < {cum}u) _new_d = UINT64_C(0x{(val & mask_w):x});"
                    )
            else:
                raise TypeError(f"Unsupported StreamDriver sampler on CPU: {drv.sampler!r}")
        else:
            drv_drive_lines.append(f"        uint32_t _new_d[{n_limbs}] = {{}};")
            if isinstance(drv.sampler, FullRandom):
                for li in range(n_limbs):
                    sc = ((drv.stream_id + li * 1009 + 1) * 0x9E3779B9) & 0xFFFFFFFF
                    rem = min(32, w - li * 32)
                    m = (1 << rem) - 1
                    drv_drive_lines.append(
                        f"        _new_d[{li}] = rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {sc}u, base_seed, inst_id) & 0x{m:x}u;"
                    )
            elif isinstance(drv.sampler, Mask):
                for li in range(n_limbs):
                    sc = ((drv.stream_id + li * 1009 + 1) * 0x9E3779B9) & 0xFFFFFFFF
                    rem = min(32, w - li * 32)
                    m = (1 << rem) - 1
                    ml_v = (drv.sampler.mask >> (li * 32)) & m
                    fl_v = (drv.sampler.fixed_ones >> (li * 32)) & m
                    drv_drive_lines.append(
                        f"        _new_d[{li}] = ((rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {sc}u, base_seed, inst_id) & 0x{ml_v:x}u) | 0x{fl_v:x}u) & 0x{m:x}u;"
                    )
            elif isinstance(drv.sampler, Weighted):
                s0 = ((drv.stream_id + 1) * 0x9E3779B9) & 0xFFFFFFFF
                total_w = sum(wt for _, wt in drv.sampler.entries)
                drv_drive_lines.append(
                    f"        uint32_t _pick = rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {s0}u, base_seed, inst_id) % {total_w}u;"
                )
                def _assign_wide(val_int: int) -> str:
                    parts = []
                    for li in range(n_limbs):
                        rem = min(32, w - li * 32)
                        lv = (val_int >> (li * 32)) & ((1 << rem) - 1)
                        parts.append(f"_new_d[{li}] = 0x{lv:x}u;")
                    return " ".join(parts)
                cum = 0
                for ei, (val, wt) in enumerate(drv.sampler.entries[:-1]):
                    cum += wt
                    kw = "if" if ei == 0 else "else if"
                    drv_drive_lines.append(f"        {kw} (_pick < {cum}u) {{ {_assign_wide(val)} }}")
                if len(drv.sampler.entries) > 1:
                    drv_drive_lines.append(f"        else {{ {_assign_wide(drv.sampler.entries[-1][0])} }}")
                else:
                    drv_drive_lines.append(f"        {{ {_assign_wide(drv.sampler.entries[0][0])} }}")
            elif isinstance(drv.sampler, Range):
                mask_w = (1 << w) - 1
                lo = drv.sampler.lo & mask_w
                hi = drv.sampler.hi & mask_w
                drv_drive_lines.append("        unsigned __int128 _raw128 = 0;")
                for li in range(n_limbs):
                    sc = ((drv.stream_id + li * 1009 + 1) * 0x9E3779B9) & 0xFFFFFFFF
                    rem = min(32, w - li * 32)
                    m = (1 << rem) - 1
                    drv_drive_lines.append(
                        f"        _raw128 |= (static_cast<unsigned __int128>(rtljet_philox4x32_10(drv_{di}_fidx, drv_{di}_widx ^ {sc}u, base_seed, inst_id) & 0x{m:x}u) << {li * 32});"
                    )
                if lo == hi:
                    lo_lo = lo & 0xFFFFFFFFFFFFFFFF
                    lo_hi = (lo >> 64) & 0xFFFFFFFFFFFFFFFF
                    drv_drive_lines.append(
                        f"        unsigned __int128 _res128 = (static_cast<unsigned __int128>(UINT64_C(0x{lo_hi:x})) << 64) | UINT64_C(0x{lo_lo:x});"
                    )
                elif (hi - lo + 1) == (1 << w):
                    drv_drive_lines.append("        unsigned __int128 _res128 = _raw128;")
                else:
                    span = hi - lo + 1
                    sp_lo = span & 0xFFFFFFFFFFFFFFFF
                    sp_hi = (span >> 64) & 0xFFFFFFFFFFFFFFFF
                    lo_lo = lo & 0xFFFFFFFFFFFFFFFF
                    lo_hi = (lo >> 64) & 0xFFFFFFFFFFFFFFFF
                    drv_drive_lines.append(
                        f"        unsigned __int128 _span128 = (static_cast<unsigned __int128>(UINT64_C(0x{sp_hi:x})) << 64) | UINT64_C(0x{sp_lo:x});"
                    )
                    drv_drive_lines.append(
                        f"        unsigned __int128 _lo128 = (static_cast<unsigned __int128>(UINT64_C(0x{lo_hi:x})) << 64) | UINT64_C(0x{lo_lo:x});"
                    )
                    drv_drive_lines.append("        unsigned __int128 _res128 = (_raw128 % _span128) + _lo128;")
                for li in range(n_limbs):
                    rem = min(32, w - li * 32)
                    m = (1 << rem) - 1
                    drv_drive_lines.append(f"        _new_d[{li}] = static_cast<uint32_t>(_res128 >> {li * 32}) & 0x{m:x}u;")
            else:
                raise TypeError(f"Unsupported StreamDriver sampler on CPU: {drv.sampler!r}")

        drv_drive_lines.append(f"        bool _new_l = (drv_{di}_widx == {drv.last_index}u);")
        drv_drive_lines.append(f"        bool _new_f = (drv_{di}_widx == 0u);")
        if drv.bubble_prob > 0.0:
            b_thresh = min(0xFFFFFFFF, max(1, int(round(drv.bubble_prob * 4294967296.0))))
            b_sconst = ((drv.stream_id + 7919 + 1) * 0x9E3779B9) & 0xFFFFFFFF
            drv_drive_lines.append(
                f"        bool _fresh_v = !(rtljet_philox4x32_10(cyc, 305419896u ^ {b_sconst}u, base_seed, inst_id) < {b_thresh}u);"
            )
        else:
            drv_drive_lines.append("        bool _fresh_v = true;")

        drv_drive_lines.append(f"        drv_{di}_cur_v = is_active && (drv_{di}_hold || _fresh_v);")
        drv_drive_lines.append(f"        drv_{di}_cur_l = drv_{di}_cur_v && (drv_{di}_hold ? drv_{di}_hlast : _new_l);")
        drv_drive_lines.append(f"        drv_{di}_cur_f = drv_{di}_cur_v && (drv_{di}_hold ? drv_{di}_hfirst : _new_f);")
        drv_drive_lines.append(f"        drv_{di}_cur_i = drv_{di}_cur_v ? (drv_{di}_hold ? drv_{di}_hidx : drv_{di}_widx) : 0u;")
        if w <= 64:
            drv_drive_lines.append(f"        drv_{di}_cur_d = drv_{di}_cur_v ? (drv_{di}_hold ? drv_{di}_hdata : _new_d) : 0ULL;")
            drv_drive_lines.append(f"        dut->{drv.port} = drv_{di}_cur_d;")
        else:
            for li in range(n_limbs):
                drv_drive_lines.append(
                    f"        drv_{di}_cur_d[{li}] = drv_{di}_cur_v ? (drv_{di}_hold ? drv_{di}_hdata[{li}] : _new_d[{li}]) : 0u;"
                )
                drv_drive_lines.append(f"        dut->{drv.port}[{li}] = drv_{di}_cur_d[{li}];")
        if drv.valid_port is not None:
            drv_drive_lines.append(f"        dut->{drv.valid_port} = drv_{di}_cur_v ? 1 : 0;")
        for sb_port, sb_kind in drv.sideband:
            if sb_kind == "last":
                drv_drive_lines.append(f"        dut->{sb_port} = drv_{di}_cur_l ? 1 : 0;")
            elif sb_kind == "first":
                drv_drive_lines.append(f"        dut->{sb_port} = drv_{di}_cur_f ? 1 : 0;")
            else:
                sb_w = port_widths[sb_port]
                if sb_w <= 64:
                    m_sb = f" & UINT64_C(0x{((1 << sb_w) - 1):x})" if sb_w < 64 else ""
                    drv_drive_lines.append(f"        dut->{sb_port} = uint64_t(drv_{di}_cur_i){m_sb};")
                else:
                    drv_drive_lines.append(f"        dut->{sb_port}[0] = drv_{di}_cur_i;")
                    for li in range(1, (sb_w + 31) // 32):
                        drv_drive_lines.append(f"        dut->{sb_port}[{li}] = 0u;")
        drv_drive_lines.append("      }")

        # Phase B: post-comb ready sampling, stall hold, frame/word counters, effectiveness metrics
        drv_step_lines.append("      {")
        if drv.ready_port is not None:
            drv_step_lines.append(f"        bool _rdy = (uint64_t(dut->{drv.ready_port}) & 1ULL) != 0ULL;")
        else:
            drv_step_lines.append("        bool _rdy = true;")
        drv_step_lines.append(f"        bool _fire = drv_{di}_cur_v && _rdy;")
        drv_step_lines.append(f"        bool _stall = drv_{di}_cur_v && !_rdy;")
        drv_step_lines.append(f"        drv_{di}_hold = is_active && _stall;")
        drv_step_lines.append("        if (_stall) {")
        if w <= 64:
            drv_step_lines.append(f"          drv_{di}_hdata = drv_{di}_cur_d;")
        else:
            drv_step_lines.append(f"          std::memcpy(drv_{di}_hdata, drv_{di}_cur_d, sizeof(drv_{di}_hdata));")
        drv_step_lines.append(f"          drv_{di}_hlast = drv_{di}_cur_l;")
        drv_step_lines.append(f"          drv_{di}_hfirst = drv_{di}_cur_f;")
        drv_step_lines.append(f"          drv_{di}_hidx = drv_{di}_cur_i;")
        drv_step_lines.append("        }")
        drv_step_lines.append(f"        uint32_t _winc = drv_{di}_widx + 1u;")
        drv_step_lines.append(f"        bool _wrap = (_winc == {drv.count}u);")
        drv_step_lines.append(
            f"        drv_{di}_widx = is_active ? (_fire ? (_wrap ? 0u : _winc) : drv_{di}_widx) : 0u;"
        )
        drv_step_lines.append(
            f"        drv_{di}_fidx = is_active ? (_fire ? (_wrap ? (drv_{di}_fidx + 1u) : drv_{di}_fidx) : drv_{di}_fidx) : 0u;"
        )
        drv_step_lines.append(f"        if (drv_{di}_cur_v) metrics[{d_slot + 0}]++;")
        drv_step_lines.append(f"        if (_fire) metrics[{d_slot + 1}]++;")
        drv_step_lines.append("      }")

    # 7. Priority 2: Compares (same_cycle, fixed, ordered)
    cmp_alloc_lines: list[str] = []
    cmp_init_lines: list[str] = []
    cmp_step_lines: list[str] = []
    cmp_vac_lines: list[str] = []
    for ci, cmp_ir in enumerate(vir.compares):
        cid = ci + 1
        rm = cmp_ir.model
        wrap_sym, rst_sym = ref_syms[ci]
        st_sz = max(8, rm.state_bytes)
        n_in = max(1, len(rm.input_ports))
        n_out = max(1, len(rm.output_ports))
        c_slot = ml.compares_offset + ci * 4

        cmp_alloc_lines.append(f"    alignas(8) uint8_t rm_st_{ci}[{st_sz}];")
        cmp_alloc_lines.append(f"    bool cmp_seen_{ci} = false;")
        if cmp_ir.align == "fixed" and cmp_ir.latency > 0:
            lat = cmp_ir.latency
            cmp_alloc_lines.append(f"    bool cmp_srv_{ci}[{lat}] = {{}};")
            cmp_alloc_lines.append(f"    uint64_t cmp_srd_{ci}[{lat}][{n_out}] = {{}};")
        elif cmp_ir.align == "ordered":
            depth = cmp_ir.depth
            cmp_alloc_lines.append(f"    uint32_t q_head_{ci} = 0u, q_tail_{ci} = 0u, q_cnt_{ci} = 0u;")
            cmp_alloc_lines.append(f"    uint32_t q_cyc_{ci}[{depth}] = {{}};")
            cmp_alloc_lines.append(f"    uint64_t q_data_{ci}[{depth}][{n_out}] = {{}};")

        cmp_init_lines.append(f"    std::memset(rm_st_{ci}, 0, {st_sz});")
        if rst_sym is not None:
            cmp_init_lines.append(f"    {rst_sym}(rm_st_{ci});")

        step_c = _emit_expr_cpp(rm.step_on, port_widths=port_widths, port_signed=port_signed) if rm.step_on is not None else "1ULL"
        emit_c = _emit_expr_cpp(cmp_ir.emit_on, port_widths=port_widths, port_signed=port_signed) if cmp_ir.emit_on is not None else step_c
        when_c = _emit_expr_cpp(cmp_ir.when, port_widths=port_widths, port_signed=port_signed) if cmp_ir.when is not None else "1ULL"

        cmp_step_lines.append("      {")
        cmp_step_lines.append("        bool _cmp_active = !eff_reset;")
        cmp_step_lines.append(f"        bool _step_c = _cmp_active && (({step_c}) != 0ULL);")
        cmp_step_lines.append(f"        bool _emit_c = _cmp_active && (({emit_c}) != 0ULL);")
        cmp_step_lines.append(f"        bool _when_c = _cmp_active && (({when_c}) != 0ULL);")
        cmp_step_lines.append(f"        uint64_t _rm_in[{n_in}] = {{}}; uint64_t _rm_out[{n_out}] = {{}};")
        if rm.state_bytes > 0:
            cmp_step_lines.append("        if (eff_reset) {")
            cmp_step_lines.append(f"          std::memset(rm_st_{ci}, 0, {rm.state_bytes});")
            if rst_sym is not None:
                cmp_step_lines.append(f"          {rst_sym}(rm_st_{ci});")
            cmp_step_lines.append("        } else if (_step_c) {")
        else:
            cmp_step_lines.append("        if (_step_c) {")
        for ii, ip in enumerate(rm.input_ports):
            iw = port_widths[ip]
            ov_s = rm.input_signed[ii] if ii < len(rm.input_signed) else None
            is_s = bool(ov_s) if ov_s is not None else port_signed[ip]
            if is_s and iw < 64:
                cmp_step_lines.append(
                    f"          {{ uint64_t _v = uint64_t(dut->{ip}) & 0x{((1 << iw) - 1):x}ULL; "
                    f"if (_v & (1ULL << {iw - 1})) _v |= (~0ULL << {iw}); _rm_in[{ii}] = _v; }}"
                )
            else:
                mask_s = f" & 0x{((1 << iw) - 1):x}ULL" if iw < 64 else ""
                cmp_step_lines.append(f"          _rm_in[{ii}] = uint64_t(dut->{ip}){mask_s};")
        cmp_step_lines.append(f"          {wrap_sym}(rm_st_{ci}, _rm_in, _rm_out);")
        cmp_step_lines.append("        }")
        cmp_step_lines.append(f"        if (_emit_c) metrics[{c_slot + 0}]++;")
        cmp_step_lines.append(f"        if (_step_c) metrics[{c_slot + 1}]++;")

        if cmp_ir.align == "same_cycle" or (cmp_ir.align == "fixed" and cmp_ir.latency == 0):
            cmp_step_lines.append("        bool _do_cmp = _emit_c && _when_c;")
            cmp_step_lines.append("        if (_do_cmp) {")
            cmp_step_lines.append(f"          cmp_seen_{ci} = true; metrics[{c_slot + 2}]++;")
            cmp_step_lines.append("          bool _mm = false;")
            cmp_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
            limb_off = 0
            for oi, op in enumerate(rm.output_ports):
                ow = port_widths[op]
                mask_s = f" & 0x{((1 << ow) - 1):x}ULL" if ow < 64 else ""
                cmp_step_lines.append(f"          uint64_t _d{oi} = uint64_t(dut->{op}){mask_s}; uint64_t _e{oi} = _rm_out[{oi}]{mask_s};")
                cmp_step_lines.append(f"          if (_d{oi} != _e{oi}) _mm = true;")
                n_l = (ow + 31) // 32
                for li in range(n_l):
                    cmp_step_lines.append(f"          _al[{limb_off + li}] = uint32_t((_d{oi} >> {li * 32}) & 0xFFFFFFFFu);")
                    cmp_step_lines.append(f"          _el[{limb_off + li}] = uint32_t((_e{oi} >> {li * 32}) & 0xFFFFFFFFu);")
                limb_off += n_l
            cmp_step_lines.append(f"          if (_mm) latch_inst_fail(inst_fail, active_cyc, {cid}u, 0u, _al, _el);")
            cmp_step_lines.append("        }")
        elif cmp_ir.align == "fixed":
            lat = cmp_ir.latency
            cmp_step_lines.append(f"        bool _do_cmp = _when_c && cmp_srv_{ci}[{lat - 1}];")
            cmp_step_lines.append("        if (_do_cmp) {")
            cmp_step_lines.append(f"          cmp_seen_{ci} = true; metrics[{c_slot + 2}]++;")
            cmp_step_lines.append("          bool _mm = false;")
            cmp_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
            limb_off = 0
            for oi, op in enumerate(rm.output_ports):
                ow = port_widths[op]
                mask_s = f" & 0x{((1 << ow) - 1):x}ULL" if ow < 64 else ""
                cmp_step_lines.append(f"          uint64_t _d{oi} = uint64_t(dut->{op}){mask_s}; uint64_t _e{oi} = cmp_srd_{ci}[{lat - 1}][{oi}]{mask_s};")
                cmp_step_lines.append(f"          if (_d{oi} != _e{oi}) _mm = true;")
                n_l = (ow + 31) // 32
                for li in range(n_l):
                    cmp_step_lines.append(f"          _al[{limb_off + li}] = uint32_t((_d{oi} >> {li * 32}) & 0xFFFFFFFFu);")
                    cmp_step_lines.append(f"          _el[{limb_off + li}] = uint32_t((_e{oi} >> {li * 32}) & 0xFFFFFFFFu);")
                limb_off += n_l
            cmp_step_lines.append(f"          if (_mm) latch_inst_fail(inst_fail, active_cyc, {cid}u, 0u, _al, _el);")
            cmp_step_lines.append("        }")
            # Advance shift register
            for s in range(lat - 1, 0, -1):
                cmp_step_lines.append(f"        cmp_srv_{ci}[{s}] = _cmp_active && cmp_srv_{ci}[{s - 1}];")
                for oi in range(n_out):
                    cmp_step_lines.append(f"        cmp_srd_{ci}[{s}][{oi}] = _cmp_active ? cmp_srd_{ci}[{s - 1}][{oi}] : 0ULL;")
            cmp_step_lines.append(f"        cmp_srv_{ci}[0] = _emit_c;")
            for oi in range(n_out):
                cmp_step_lines.append(f"        cmp_srd_{ci}[0][{oi}] = _cmp_active ? _rm_out[{oi}] : 0ULL;")
        else:
            # Ordered bounded ring buffer (exact mirror of word_adapter.py::_emit_compare_align)
            depth = cmp_ir.depth
            cmp_step_lines.append("        bool _do_push = _emit_c;")
            cmp_step_lines.append("        bool _do_pop = _when_c;")
            cmp_step_lines.append(f"        bool _cnt_eq0 = (q_cnt_{ci} == 0u);")
            cmp_step_lines.append(f"        bool _cnt_eqd = (q_cnt_{ci} == {depth}u);")
            cmp_step_lines.append("        bool _bypass = _do_push && _do_pop && _cnt_eq0;")
            cmp_step_lines.append("        bool _underflow = _do_pop && _cnt_eq0 && !_do_push;")
            cmp_step_lines.append("        bool _overflow = _do_push && !_do_pop && _cnt_eqd;")
            cmp_step_lines.append(f"        uint32_t _head_cyc = q_cyc_{ci}[q_head_{ci}];")
            cmp_step_lines.append("        uint32_t _pop_cyc = _bypass ? active_cyc : _head_cyc;")
            cmp_step_lines.append(f"        uint64_t _pop_out[{n_out}] = {{}};")
            for oi in range(n_out):
                cmp_step_lines.append(
                    f"        _pop_out[{oi}] = _bypass ? _rm_out[{oi}] : q_data_{ci}[q_head_{ci}][{oi}];"
                )
            cmp_step_lines.append("        uint32_t _dut_al[MAX_FAIL_LIMBS] = {}; uint32_t _pop_el[MAX_FAIL_LIMBS] = {};")
            cmp_step_lines.append("        bool _pop_mm = false;")
            limb_off = 0
            for oi, op in enumerate(rm.output_ports):
                ow = port_widths[op]
                mask_s = f" & 0x{((1 << ow) - 1):x}ULL" if ow < 64 else ""
                cmp_step_lines.append(
                    f"        uint64_t _d{oi} = uint64_t(dut->{op}){mask_s}; uint64_t _e{oi} = _pop_out[{oi}]{mask_s};"
                )
                cmp_step_lines.append(f"        if (_d{oi} != _e{oi}) _pop_mm = true;")
                n_l = (ow + 31) // 32
                for li in range(n_l):
                    cmp_step_lines.append(f"        _dut_al[{limb_off + li}] = uint32_t((_d{oi} >> {li * 32}) & 0xFFFFFFFFu);")
                    cmp_step_lines.append(f"        _pop_el[{limb_off + li}] = uint32_t((_e{oi} >> {li * 32}) & 0xFFFFFFFFu);")
                limb_off += n_l
            # Priority order matching GPU word_adapter.py: underflow(2) -> min_lat(3) -> max_lat(4) -> mismatch(0) -> overflow(1) -> timeout(4)
            cmp_step_lines.append("        if (_underflow) {")
            cmp_step_lines.append("          uint32_t _z[MAX_FAIL_LIMBS] = {};")
            cmp_step_lines.append(f"          latch_inst_fail(inst_fail, active_cyc, {cid}u, 2u, _dut_al, _z);")
            cmp_step_lines.append("        }")
            cmp_step_lines.append("        bool _valid_pop = _do_pop && !_underflow;")
            cmp_step_lines.append("        uint32_t _lat = active_cyc - _pop_cyc;")
            if cmp_ir.min_latency is not None:
                cmp_step_lines.append(f"        if (_valid_pop && _lat < {cmp_ir.min_latency}u) {{")
                cmp_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
                cmp_step_lines.append(f"          _al[0] = _lat; _el[0] = {cmp_ir.min_latency}u;")
                cmp_step_lines.append(f"          latch_inst_fail(inst_fail, active_cyc, {cid}u, 3u, _al, _el);")
                cmp_step_lines.append("        }")
            if cmp_ir.max_latency is not None:
                cmp_step_lines.append(f"        if (_valid_pop && _lat > {cmp_ir.max_latency}u) {{")
                cmp_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
                cmp_step_lines.append(f"          _al[0] = _lat; _el[0] = {cmp_ir.max_latency}u;")
                cmp_step_lines.append(f"          latch_inst_fail(inst_fail, active_cyc, {cid}u, 4u, _al, _el);")
                cmp_step_lines.append("        }")
            cmp_step_lines.append("        if (_valid_pop) {")
            cmp_step_lines.append(f"          cmp_seen_{ci} = true; metrics[{c_slot + 2}]++;")
            cmp_step_lines.append(f"          if (_pop_mm) latch_inst_fail(inst_fail, active_cyc, {cid}u, 0u, _dut_al, _pop_el);")
            cmp_step_lines.append("        }")
            cmp_step_lines.append("        if (_overflow) {")
            cmp_step_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
            cmp_step_lines.append(f"          _al[0] = q_cnt_{ci}; _el[0] = {depth}u;")
            cmp_step_lines.append(f"          latch_inst_fail(inst_fail, active_cyc, {cid}u, 1u, _al, _el);")
            cmp_step_lines.append("        }")
            if cmp_ir.max_latency is not None:
                cmp_step_lines.append(f"        if (_cmp_active && !_do_pop && (q_cnt_{ci} != 0u)) {{")
                cmp_step_lines.append("          uint32_t _age = active_cyc - _head_cyc;")
                cmp_step_lines.append(f"          if (_age > {cmp_ir.max_latency}u) {{")
                cmp_step_lines.append("            uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {};")
                cmp_step_lines.append(f"            _al[0] = _age; _el[0] = {cmp_ir.max_latency}u;")
                cmp_step_lines.append(f"            latch_inst_fail(inst_fail, active_cyc, {cid}u, 4u, _al, _el);")
                cmp_step_lines.append("          }")
                cmp_step_lines.append("        }")
            cmp_step_lines.append("        bool _real_push = _do_push && !_overflow && !_bypass;")
            cmp_step_lines.append("        bool _real_pop = _valid_pop && !_bypass;")
            cmp_step_lines.append("        if (!_cmp_active) {")
            cmp_step_lines.append(f"          q_head_{ci} = 0u; q_tail_{ci} = 0u; q_cnt_{ci} = 0u;")
            cmp_step_lines.append(f"          std::memset(q_cyc_{ci}, 0, sizeof(q_cyc_{ci}));")
            cmp_step_lines.append(f"          std::memset(q_data_{ci}, 0, sizeof(q_data_{ci}));")
            cmp_step_lines.append("        } else {")
            cmp_step_lines.append("          if (_real_push) {")
            cmp_step_lines.append(f"            q_cyc_{ci}[q_tail_{ci}] = active_cyc;")
            for oi in range(n_out):
                cmp_step_lines.append(f"            q_data_{ci}[q_tail_{ci}][{oi}] = _rm_out[{oi}];")
            cmp_step_lines.append(f"            q_tail_{ci} = (q_tail_{ci} + 1u == {depth}u) ? 0u : (q_tail_{ci} + 1u);")
            cmp_step_lines.append("          }")
            cmp_step_lines.append("          if (_real_pop) {")
            cmp_step_lines.append(f"            q_head_{ci} = (q_head_{ci} + 1u == {depth}u) ? 0u : (q_head_{ci} + 1u);")
            cmp_step_lines.append("          }")
            cmp_step_lines.append(f"          q_cnt_{ci} = q_cnt_{ci} + (_real_push ? 1u : 0u) - (_real_pop ? 1u : 0u);")
            cmp_step_lines.append("        }")
        cmp_step_lines.append("      }")

        if cmp_ir.align == "ordered":
            cmp_vac_lines.append(f"    metrics[{c_slot + 3}] += uint64_t(q_cnt_{ci});")
        cmp_vac_lines.append(f"    if (!inst_fail.failed && !cmp_seen_{ci}) {{")
        cmp_vac_lines.append("      uint32_t _z[MAX_FAIL_LIMBS] = {};")
        cmp_vac_lines.append(f"      latch_inst_fail(inst_fail, last_active_cyc, {cid}u, 5u, _z, _z);")
        cmp_vac_lines.append("    }")

    # 8. Priority 3: Assertions (with prev_* support)
    asrt_lines: list[str] = []
    for ai, asrt in enumerate(vir.assertions):
        cid = len(vir.compares) + ai + 1
        a_slot = ml.assertions_offset + ai
        cond_c = _emit_expr_cpp(asrt.expr, port_widths=port_widths, port_signed=port_signed)
        gate_c = _emit_expr_cpp(asrt.when, port_widths=port_widths, port_signed=port_signed) if asrt.when is not None else "1ULL"
        asrt_lines.append(f"      if (is_active && (({gate_c}) != 0ULL)) {{")
        asrt_lines.append(f"        metrics[{a_slot}]++;")
        asrt_lines.append(f"        if (({cond_c}) == 0ULL) {{")
        asrt_lines.append("          uint32_t _al[MAX_FAIL_LIMBS] = {}; uint32_t _el[MAX_FAIL_LIMBS] = {}; _el[0] = 1u;")
        asrt_lines.append(f"          latch_inst_fail(inst_fail, active_cyc, {cid}u, 0u, _al, _el);")
        asrt_lines.append("        }")
        asrt_lines.append("      }")

    # 9. Coverpoints + Witness
    cov_lines: list[str] = []
    flat_idx = 0
    for cov in vir.coverpoints:
        val_c = _emit_expr_cpp(cov.expr, port_widths=port_widths, port_signed=port_signed)
        gate_c = _emit_expr_cpp(cov.when, port_widths=port_widths, port_signed=port_signed) if cov.when is not None else "1ULL"
        cov_lines.append(f"      if (is_active && (({gate_c}) != 0ULL)) {{")
        cov_lines.append(f"        uint64_t _cv = ({val_c});")
        for b in cov.bins:
            cond = f"_cv == {b.lo}ULL" if b.lo == b.hi else f"(_cv >= {b.lo}ULL && _cv <= {b.hi}ULL)"
            cov_lines.append(f"        if ({cond}) {{")
            cov_lines.append(f"          cov_counts[{flat_idx}]++;")
            cov_lines.append("          uint64_t _wk = (uint64_t(active_cyc) << 32) | uint64_t(inst_id);")
            cov_lines.append(f"          if (_wk < cov_witness[{flat_idx}]) cov_witness[{flat_idx}] = _wk;")
            cov_lines.append("        }")
            flat_idx += 1
        cov_lines.append("      }")

    # 10. prev(port) declarations & unconditional updates (including reset cycles, matching GPU word_adapter.py!)
    prev_decl_lines = [f"    uint64_t prev_{p} = 0ULL;" for p in adapter_meta.prev_ports]
    prev_upd_lines = [f"      prev_{p} = uint64_t(dut->{p});" for p in adapter_meta.prev_ports]

    # 11. Freeze condition (D3)
    if vir.stop_on_all_done and seq_indices:
        all_done_expr = " && ".join(f"act_done_{si}" for si in seq_indices)
        freeze_line = f"      if (is_active && ({all_done_expr})) lane_frozen = true;"
    else:
        freeze_line = ""

    # 12. Optional tape recording lines (exact match to tape_schema!)
    tape_rec_lines: list[str] = []
    t_off = 0
    for entry in adapter_meta.tape_schema:
        pname = str(entry["name"])
        w = int(entry["width"])
        limbs = int(entry["limbs"])
        if w <= 64:
            for li in range(limbs):
                rem = min(32, w - li * 32)
                m = (1 << rem) - 1
                tape_rec_lines.append(f"        tape_buf[size_t(cyc) * {adapter_meta.tape_words_per_cycle} + {t_off + li}] = uint32_t((uint64_t(dut->{pname}) >> {li * 32}) & 0x{m:x}u);")
        else:
            for li in range(limbs):
                rem = min(32, w - li * 32)
                m = (1 << rem) - 1
                tape_rec_lines.append(f"        tape_buf[size_t(cyc) * {adapter_meta.tape_words_per_cycle} + {t_off + li}] = uint32_t(dut->{pname}[{li}]) & 0x{m:x}u;")
        t_off += limbs

    all_clks = all_clock_ports_from_manifest(plan.clock_port, dict(plan.clock_aliases), plan.clocks)
    clk_lo, clk_hi, clk_post_lo = emit_verilator_clock_lines(
        all_clks,
        clocks={k: (d, ph) for k, d, ph in plan.clocks} if plan.clocks else None,
        clock_aliases=dict(plan.clock_aliases),
        indent="      ",
        eval_indent="        ",
    )
    mr_thresh = min(0xFFFFFFFF, max(1, int(round(vir.mid_reset_prob * 4294967296.0)))) if vir.mid_reset_prob > 0.0 else 0

    trace_hdr = ""
    trace_ctx_init = ""
    trace_decl = ""
    trace_open = ""
    trace_dump0 = ""
    trace_dump1 = ""
    trace_close = ""
    if trace_fmt == "vcd":
        trace_hdr = "#include <verilated_vcd_c.h>"
        trace_ctx_init = (
            '      if (wave_path[0] != \'\\0\' && inst_id == wave_inst) {\n'
            "        trace_ctx_guard = std::make_unique<VerilatedContext>();\n"
            "        trace_ctx_guard->threads(1);\n"
            "        trace_ctx_guard->quiet(true);\n"
            "        trace_ctx_guard->traceEverOn(true);\n"
            "        inst_ctxp = trace_ctx_guard.get();\n"
            "        Verilated::threadContextp(inst_ctxp);\n"
            "      }"
        )
        trace_decl = "      VerilatedVcdC* trace = nullptr;"
        trace_open = (
            '      if (wave_path[0] != \'\\0\' && inst_id == wave_inst) {\n'
            "        trace = new VerilatedVcdC;\n"
            "        dut->trace(trace, 99);\n"
            "        trace->open(wave_path);\n"
            "      }"
        )
        trace_dump0 = "      if (trace) trace->dump(static_cast<uint64_t>(cyc) * UINT64_C(10));"
        trace_dump1 = "      if (trace) trace->dump(static_cast<uint64_t>(cyc) * UINT64_C(10) + UINT64_C(5));"
        trace_close = "      if (trace) { trace->close(); delete trace; }"
    elif trace_fmt == "fst":
        trace_hdr = "#include <verilated_fst_c.h>"
        trace_ctx_init = (
            '      if (wave_path[0] != \'\\0\' && inst_id == wave_inst) {\n'
            "        trace_ctx_guard = std::make_unique<VerilatedContext>();\n"
            "        trace_ctx_guard->threads(1);\n"
            "        trace_ctx_guard->quiet(true);\n"
            "        trace_ctx_guard->traceEverOn(true);\n"
            "        inst_ctxp = trace_ctx_guard.get();\n"
            "        Verilated::threadContextp(inst_ctxp);\n"
            "      }"
        )
        trace_decl = "      VerilatedFstC* trace = nullptr;"
        trace_open = (
            '      if (wave_path[0] != \'\\0\' && inst_id == wave_inst) {\n'
            "        trace = new VerilatedFstC;\n"
            "        dut->trace(trace, 99);\n"
            "        trace->open(wave_path);\n"
            "      }"
        )
        trace_dump0 = "      if (trace) trace->dump(static_cast<uint64_t>(cyc) * UINT64_C(10));"
        trace_dump1 = "      if (trace) trace->dump(static_cast<uint64_t>(cyc) * UINT64_C(10) + UINT64_C(5));"
        trace_close = "      if (trace) { trace->close(); delete trace; }"

    r06_hdr = f'#include "V{top}___024root.h"' if public_unreset else ""
    cov_enabled = bool(vir.enable_line_coverage)
    cov_hdr = '#include <string>\n#include "verilated_cov.h"\n' if cov_enabled else ""
    cov_argv_cpp = (
        '  const char* cov_dat_path = (argc >= 12 && !is_empty_arg(argv[11])) ? argv[11] : "";\n'
        "  const bool want_cov = (cov_dat_path[0] != '\\0');\n"
        "  if (want_cov) {\n"
        '    if (std::FILE* cf = std::fopen(cov_dat_path, "wb")) { std::fclose(cf); }\n'
        "  }\n"
        if cov_enabled
        else ""
    )
    allow_mt_expr = (
        "(!want_tape) && (!want_cov) && (wave_path[0] == '\\0') && (inst_count > 1u)"
        if cov_enabled
        else "(!want_tape) && (wave_path[0] == '\\0') && (inst_count > 1u)"
    )
    cov_ctx_init_cpp = (
        "      if (want_cov && !trace_ctx_guard) {\n"
        "        trace_ctx_guard = std::make_unique<VerilatedContext>();\n"
        "        trace_ctx_guard->threads(1);\n"
        "        trace_ctx_guard->quiet(true);\n"
        "        trace_ctx_guard->commandArgs(argc, argv);\n"
        "        inst_ctxp = trace_ctx_guard.get();\n"
        "        Verilated::threadContextp(inst_ctxp);\n"
        "      }\n"
        if cov_enabled
        else ""
    )
    cov_zero_cpp = (
        "        if (want_cov && RESET_CYCLES > 0u && cyc == RESET_CYCLES) {\n"
        "          inst_ctxp->coveragep()->zero();\n"
        "        }\n"
        if cov_enabled
        else ""
    )
    cov_write_cpp = (
        "      if (want_cov) {\n"
        '        std::string inst_cov_tmp = std::string(cov_dat_path) + ".inst_" + std::to_string(li) + ".tmp";\n'
        "        inst_ctxp->coveragep()->write(inst_cov_tmp.c_str());\n"
        '        std::FILE* fin = std::fopen(inst_cov_tmp.c_str(), "rb");\n'
        '        std::FILE* fout = std::fopen(cov_dat_path, "ab");\n'
        "        if (fin && fout) {\n"
        "          char buf[4096];\n"
        "          size_t nr = 0;\n"
        "          while ((nr = std::fread(buf, 1, sizeof(buf), fin)) > 0) {\n"
        "            std::fwrite(buf, 1, nr, fout);\n"
        "          }\n"
        "        }\n"
        "        if (fin) std::fclose(fin);\n"
        "        if (fout) std::fclose(fout);\n"
        "        std::remove(inst_cov_tmp.c_str());\n"
        "      }\n"
        if cov_enabled
        else ""
    )
    return f"""// RTLJet CPU Bench Harness (default_undriven={vir.default_undriven})
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "V{top}.h"
{r06_hdr}
#include "verilated.h"
{cov_hdr}{trace_hdr}

{PHILOX_CPP_HELPER}
{SIG_MIX_CPP_HELPER}

static thread_local uint32_t g_cur_cyc = 0;
static thread_local uint32_t g_cur_inst = 0;
static const char* kDebugTags[] = {{
{debug_table_cpp}
}};

extern "C" {{
  void rtljet_cpu_log(uint32_t msg_id, int64_t v0, int64_t v1) {{
    const char* tag = (msg_id < (sizeof(kDebugTags) / sizeof(kDebugTags[0]))) ? kDebugTags[msg_id] : "log";
    std::fprintf(stderr, "[cyc=%u, inst=%u] %s: v0=%lld v1=%lld\\n",
                 g_cur_cyc, g_cur_inst, tag, (long long)v0, (long long)v1);
  }}
{chr(10).join(extern_decls)}
}}

static constexpr int MAX_FAIL_LIMBS = {max(2, adapter_meta.max_fail_limbs)};
static constexpr int TOTAL_COV_BINS = {adapter_meta.total_cov_bins};
static constexpr int TOTAL_METRICS = {max(1, adapter_meta.total_metric_slots)};
static constexpr uint32_t RESET_CYCLES = {vir.reset_cycles}u;
static constexpr uint32_t MR_THRESH = {mr_thresh}u;
static constexpr bool HAS_MID_RESET = {"true" if vir.mid_reset_prob > 0.0 else "false"};
static constexpr uint32_t TAPE_WPC = {adapter_meta.tape_words_per_cycle}u;

struct InstFail {{
  bool failed = false;
  uint32_t fcyc = 0;
  uint32_t fcid = 0;
  uint32_t fsub = 0;
  uint32_t act[MAX_FAIL_LIMBS] = {{}};
  uint32_t exp[MAX_FAIL_LIMBS] = {{}};
}};

static inline void latch_inst_fail(
    InstFail& f, uint32_t cyc, uint32_t cid, uint32_t sub,
    const uint32_t* al, const uint32_t* el) {{
  if (f.failed) return;
  f.failed = true;
  f.fcyc = cyc;
  f.fcid = cid;
  f.fsub = sub;
  for (int i = 0; i < MAX_FAIL_LIMBS; ++i) {{ f.act[i] = al[i]; f.exp[i] = el[i]; }}
}}

struct WorkerAccum {{
  std::vector<uint32_t> cov_counts;
  std::vector<uint64_t> cov_witness;
  std::vector<uint64_t> metrics;
  uint32_t failed_instances = 0;
  uint64_t best_fail_key = UINT64_MAX;
  uint32_t best_fail_inst = 0;
  InstFail best_fail;
  WorkerAccum()
      : cov_counts(TOTAL_COV_BINS, 0u),
        cov_witness(TOTAL_COV_BINS, UINT64_MAX),
        metrics(TOTAL_METRICS, 0ULL) {{}}
}};

static inline bool is_empty_arg(const char* s) {{
  return (!s) || (s[0] == '\\0') || (s[0] == '-' && s[1] == '\\0');
}}

int main(int argc, char** argv) {{
  Verilated::commandArgs(argc, argv);
  if (argc < 6) {{
    std::fprintf(stderr, "Usage: %s <inst_start> <inst_count> <cycles> <seed> <res_json> [wave_path|-] [wave_inst] [tape_bin_path|-] [num_threads]\\n", argv[0]);
    return 1;
  }}
  const uint32_t inst_start = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
  const uint32_t inst_count = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
  const uint32_t num_cycles = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
  const uint32_t base_seed = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
  const char* res_json_path = argv[5];
  const char* wave_path = (argc >= 7 && !is_empty_arg(argv[6])) ? argv[6] : "";
  const uint32_t wave_inst = (argc >= 8) ? static_cast<uint32_t>(std::strtoul(argv[7], nullptr, 10)) : 0u;
  const char* tape_bin_path = (argc >= 9 && !is_empty_arg(argv[8])) ? argv[8] : "";
  const uint32_t req_threads = (argc >= 10) ? static_cast<uint32_t>(std::strtoul(argv[9], nullptr, 10)) : 1u;
  const char* rt_params_path = (argc >= 11 && !is_empty_arg(argv[10])) ? argv[10] : "";
{cov_argv_cpp}  std::vector<uint32_t> rt_params({max(1, adapter_meta.total_runtime_params_u32)}u, 0u);
  if (rt_params_path[0] != '\\0' && {adapter_meta.total_runtime_params_u32}u > 0u) {{
    std::FILE* rf = std::fopen(rt_params_path, "rb");
    if (!rf) {{
      std::fprintf(stderr, "Failed to open runtime_params file: %s\\n", rt_params_path);
      return 2;
    }}
    const size_t nread = std::fread(rt_params.data(), sizeof(uint32_t), {adapter_meta.total_runtime_params_u32}u, rf);
    std::fclose(rf);
    if (nread != {adapter_meta.total_runtime_params_u32}u) {{
      std::fprintf(stderr, "Short read on runtime_params file: got %zu expected %u\\n", nread, {adapter_meta.total_runtime_params_u32}u);
      return 2;
    }}
  }}

  const uint32_t total_cyc = num_cycles + RESET_CYCLES;
  std::vector<uint32_t> sigs(inst_count, 0u);
  uint32_t recorded_eff_active = num_cycles;
  std::vector<uint32_t> tape_buf;
  const bool want_tape = (tape_bin_path[0] != '\\0');
  if (want_tape) {{
    tape_buf.assign(static_cast<size_t>(total_cyc) * TAPE_WPC, 0u);
  }}

  const bool allow_mt = {allow_mt_expr};
  uint32_t eff_threads = (allow_mt && req_threads > 1u)
                             ? ((req_threads < inst_count) ? req_threads : inst_count)
                             : 1u;

  std::vector<std::unique_ptr<VerilatedContext>> ctxs;
  ctxs.reserve(eff_threads);
  for (uint32_t w = 0; w < eff_threads; ++w) {{
    auto cp = std::make_unique<VerilatedContext>();
    cp->threads(1);
    cp->quiet(true);
    ctxs.push_back(std::move(cp));
  }}
  std::vector<WorkerAccum> workers(eff_threads);
  std::atomic<uint32_t> next_li{{0u}};

  auto run_worker = [&](uint32_t wid) {{
    VerilatedContext* vl_ctxp = ctxs[wid].get();
    Verilated::threadContextp(vl_ctxp);
    WorkerAccum& ws = workers[wid];
    auto& cov_counts = ws.cov_counts;
    auto& cov_witness = ws.cov_witness;
    auto& metrics = ws.metrics;

    while (true) {{
      const uint32_t li = next_li.fetch_add(1u, std::memory_order_relaxed);
      if (li >= inst_count) break;
      const uint32_t inst_id = inst_start + li;
      std::unique_ptr<VerilatedContext> trace_ctx_guard;
      VerilatedContext* inst_ctxp = vl_ctxp;
{trace_ctx_init}
{cov_ctx_init_cpp}      inst_ctxp->gotFinish(false);
      inst_ctxp->time(0);
      V{top}* dut = new V{top}(inst_ctxp);
{chr(10).join(r06_lines)}
{(chr(10).join([*(f"      dut->{c} = 0;" for c in all_clks), *(f"      dut->{r} = 1;" for r in all_rsts), "      dut->eval();"]) + chr(10)) if (plan.reset_active_low and all_rsts) else ""}{trace_decl}
{trace_open}
{chr(10).join(prev_decl_lines)}
{chr(10).join(drv_alloc_lines)}
{chr(10).join(act_alloc_lines)}
{chr(10).join(act_init_lines)}
{chr(10).join(cmp_alloc_lines)}
{chr(10).join(cmp_init_lines)}

      uint32_t sig = {SIG_INIT}u;
      bool lane_frozen = false;
      uint32_t active_cyc_count = 0;
      InstFail inst_fail;

      for (uint32_t cyc = 0; cyc < total_cyc; ++cyc) {{
        const bool is_active = (cyc >= RESET_CYCLES);
        const uint32_t active_cyc = is_active ? (cyc - RESET_CYCLES) : 0u;
        const bool mr_hit = HAS_MID_RESET && is_active &&
                            (rtljet_philox4x32_10(cyc, {MID_RESET_STREAM_KEY}u, base_seed, inst_id) < MR_THRESH);
        const bool eff_reset = (!is_active) || mr_hit;

{clk_lo}
{chr(10).join(act_drive_lines)}
{chr(10).join(drv_drive_lines)}
{chr(10).join(stim_lines)}
{cov_zero_cpp}        dut->eval();

        if (want_tape && inst_id == wave_inst && TAPE_WPC > 0) {{
{chr(10).join(tape_rec_lines)}
        }}

        if (!lane_frozen) {{
          if (is_active) {{
{chr(10).join(obs_sig_lines)}
            ++active_cyc_count;
          }}
{chr(10).join(drv_step_lines)}
{chr(10).join(act_step_lines)}
{chr(10).join(cmp_step_lines)}
{chr(10).join(asrt_lines)}
{chr(10).join(cov_lines)}
{chr(10).join(prev_upd_lines)}
{freeze_line}
        }}
{trace_dump0}
{clk_hi}
        dut->eval();
{trace_dump1}{clk_post_lo}
        if (lane_frozen) break;
      }}
{trace_close}
{cov_write_cpp}      delete dut;
      if (trace_ctx_guard) {{
        Verilated::threadContextp(vl_ctxp);
      }}

      const uint32_t last_active_cyc = (active_cyc_count > 0u) ? (active_cyc_count - 1u) : 0u;
{chr(10).join(cmp_vac_lines)}
      sigs[li] = sig;
      if (want_tape && inst_id == wave_inst) {{
        recorded_eff_active = active_cyc_count;
      }}
      if (inst_fail.failed) {{
        ++ws.failed_instances;
        uint64_t fkey = (uint64_t(inst_fail.fcyc) << 32) | uint64_t(inst_id);
        if (fkey < ws.best_fail_key) {{
          ws.best_fail_key = fkey;
          ws.best_fail_inst = inst_id;
          ws.best_fail = inst_fail;
        }}
      }}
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

  std::vector<uint32_t> cov_counts(TOTAL_COV_BINS, 0u);
  std::vector<uint64_t> cov_witness(TOTAL_COV_BINS, UINT64_MAX);
  std::vector<uint64_t> metrics(TOTAL_METRICS, 0ULL);
  uint32_t failed_instances = 0;
  uint64_t best_fail_key = UINT64_MAX;
  uint32_t best_fail_inst = 0;
  InstFail best_fail;
  for (uint32_t w = 0; w < eff_threads; ++w) {{
    const WorkerAccum& ws = workers[w];
    for (int i = 0; i < TOTAL_COV_BINS; ++i) {{
      cov_counts[i] += ws.cov_counts[i];
      if (ws.cov_witness[i] < cov_witness[i]) cov_witness[i] = ws.cov_witness[i];
    }}
    for (int i = 0; i < TOTAL_METRICS; ++i) {{
      metrics[i] += ws.metrics[i];
    }}
    failed_instances += ws.failed_instances;
    if (ws.best_fail_key < best_fail_key) {{
      best_fail_key = ws.best_fail_key;
      best_fail_inst = ws.best_fail_inst;
      best_fail = ws.best_fail;
    }}
  }}

  if (want_tape) {{
    FILE* tf = std::fopen(tape_bin_path, "wb");
    if (!tf) return 10;
    if (!tape_buf.empty()) std::fwrite(tape_buf.data(), 4, tape_buf.size(), tf);
    std::fclose(tf);
  }}

  FILE* jf = std::fopen(res_json_path, "w");
  if (!jf) return 11;
  std::fprintf(jf, "{{\\n");
  std::fprintf(jf, "  \\"eff_threads\\": %u,\\n", eff_threads);
  std::fprintf(jf, "  \\"sim_elapsed_ms\\": %.6f,\\n", sim_elapsed_ms);
  std::fprintf(jf, "  \\"failed_instances\\": %u,\\n", failed_instances);
  std::fprintf(jf, "  \\"effective_active_cycles\\": %u,\\n", recorded_eff_active);
  if (failed_instances > 0) {{
    std::fprintf(jf, "  \\"first_fail\\": {{\\"instance_id\\": %u, \\"fail_cycle\\": %u, \\"checker_id\\": %u, \\"subcode\\": %u, \\"act\\": [",
                 best_fail_inst, best_fail.fcyc, best_fail.fcid, best_fail.fsub);
    for (int i = 0; i < MAX_FAIL_LIMBS; ++i) std::fprintf(jf, "%s%u", i ? "," : "", best_fail.act[i]);
    std::fprintf(jf, "], \\"exp\\": [");
    for (int i = 0; i < MAX_FAIL_LIMBS; ++i) std::fprintf(jf, "%s%u", i ? "," : "", best_fail.exp[i]);
    std::fprintf(jf, "]}},\\n");
  }} else {{
    std::fprintf(jf, "  \\"first_fail\\": null,\\n");
  }}
  std::fprintf(jf, "  \\"sigs\\": [");
  for (uint32_t i = 0; i < inst_count; ++i) std::fprintf(jf, "%s%u", i ? "," : "", sigs[i]);
  std::fprintf(jf, "],\\n  \\"cov_counts\\": [");
  for (int i = 0; i < TOTAL_COV_BINS; ++i) std::fprintf(jf, "%s%u", i ? "," : "", cov_counts[i]);
  std::fprintf(jf, "],\\n  \\"cov_witness\\": [");
  for (int i = 0; i < TOTAL_COV_BINS; ++i) {{
    uint32_t wi = (cov_witness[i] == UINT64_MAX) ? 0xFFFFFFFFu : uint32_t(cov_witness[i] & 0xFFFFFFFFu);
    uint32_t wc = (cov_witness[i] == UINT64_MAX) ? 0xFFFFFFFFu : uint32_t(cov_witness[i] >> 32);
    std::fprintf(jf, "%s[%u,%u]", i ? "," : "", wi, wc);
  }}
  std::fprintf(jf, "],\\n  \\"metrics\\": [");
  for (int i = 0; i < TOTAL_METRICS; ++i) std::fprintf(jf, "%s%llu", i ? "," : "", (unsigned long long)metrics[i]);
  std::fprintf(jf, "]\\n}}\\n");
  std::fclose(jf);
  return 0;
}}
"""


# =============================================================================
# Public CPU Runner Entry Points (compile_bench_cpu, execute_compiled_cpu, run_bench_cpu & repro)
# =============================================================================


@dataclass(frozen=True)
class CpuCompiledArtifact:
    """Pure picklable CPU compilation artifact (safe across multiprocessing 'spawn')."""

    top: str
    vir: VerificationIR
    exe_path: Path
    exe_hash: str
    manifest_path: Path
    out_root: Path
    trace_fmt: Literal["vcd", "fst"] | None
    clk_name: str | None
    random_init: bool
    unreset_dffs_fp: str
    clock_aliases: tuple[tuple[str, str], ...]
    reset_aliases: tuple[tuple[str, str], ...]
    tape_schema: tuple[dict[str, int | str], ...]
    tape_words_per_cycle: int
    checkers_meta: tuple[Any, ...]
    checker_payload_specs: Mapping[int, tuple[bool, bool, int]]
    metric_layout: MetricLayout
    runtime_param_layout: tuple[dict[str, int | str], ...]
    total_runtime_params_u32: int
    run_matrix: Any
    ff_bits: int
    comb_cells: int
    cache_hit: bool
    allowed_cov_files: tuple[str, ...] = ()
    compile_cwd: str = ""
    readmem_files: tuple[tuple[str, str], ...] = ()
    clocks: tuple[tuple[str, int, int], ...] = ()


def compile_bench_cpu(
    bench: Any,
    vir: VerificationIR,
    *,
    out_dir: str | Path,
    trace_fmt: Literal["vcd", "fst"] | None = None,
    deadline: float | None = None,
    inspect_before_compile: bool = False,
    plugin_fingerprints: Sequence[tuple[str, str]] = (),
) -> CpuCompiledArtifact:
    """Compile (via cache) a Bench into a reusable, spawn-picklable CpuCompiledArtifact."""
    from rtljet.frontend.inspect import inspect_netlist
    from rtljet.toolchain import find_verilator
    from rtljet.verify.bench import InspectBlockedError

    verilator = find_verilator()
    if not verilator:
        raise FileNotFoundError("verilator not found in PATH or managed toolchain for backend='cpu'")
    if trace_fmt not in (None, "vcd", "fst"):
        raise ValueError(f"Unsupported trace_fmt {trace_fmt!r}; expected None, 'vcd', or 'fst'")
    if any(Path(s).suffix.lower() == ".json" for s in bench.sources):
        raise ValueError(
            "RTLJ_CPU_UNSUPPORTED_FEATURE: backend='cpu' requires original Verilog/SV source files "
            "(JSON netlists cannot be compiled by Verilator)."
        )

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    validate_top_identifier(bench.top)

    _dl_kw = {"deadline": deadline} if deadline is not None else {}
    bench_lib_dirs = list(getattr(bench, "lib_dirs", ()))
    bench_lib_exts = list(getattr(bench, "lib_exts", ()))
    bench_params = dict(getattr(bench, "params", {}) or {})
    synth_res = synthesize_design(
        bench.sources,
        bench.top,
        out_root,
        mode="word",
        include_dirs=bench.include_dirs,
        defines=bench.defines,
        lib_dirs=bench_lib_dirs,
        lib_exts=bench_lib_exts,
        params=bench_params or None,
        frontend=getattr(bench, "frontend", "yosys"),
        synthesis_define=getattr(bench, "synthesis_define", True),
        ignore_assertions=getattr(bench, "ignore_assertions", False),
        delete_print=True,
        **_dl_kw,
    )
    word_json = synth_res.netlist_path
    resolved_dep_paths = [d["path"] for d in synth_res.recipe.resolved_deps]
    pre_hashes = compute_source_hashes(
        bench.sources, include_dirs=bench.include_dirs, resolved_deps=resolved_dep_paths
    )
    netlist = load_yosys_json(
        word_json,
        top=bench.top,
        clocks=getattr(bench, "clocks", None) or None,
        clock_aliases=bench.clock_aliases or None,
        reset_aliases=bench.reset_aliases or None,
    )
    if inspect_before_compile:
        rep = inspect_netlist(
            netlist,
            clock_port=bench.clock_port,
            clocks=getattr(bench, "clocks", None) or None,
            reset_port=bench.reset_port,
            reset_active_low=bench.reset_active_low,
            clock_aliases=bench.clock_aliases or None,
            reset_aliases=bench.reset_aliases or None,
            block_size=bench.block_size,
            frontend_used=synth_res.recipe.frontend_used,
            slang_version=synth_res.recipe.slang_version,
            filelists=tuple(str(f) for f in getattr(bench, "filelist_paths", ())),
        )
        if not rep.simulatable:
            raise InspectBlockedError(rep)

    nl_stats = netlist.stats()
    for p in (*netlist.input_ports, *netlist.output_ports):
        validate_cpp_identifier(p.name, kind="port")
    validate_cpu_support_matrix(bench, vir, netlist)

    clk_name, rst_name, rst_low = netlist.detect_clock_and_reset(
        clock_override=bench.clock_port,
        reset_override=bench.reset_port,
        reset_active_low_override=bench.reset_active_low,
    )
    netlist.validate_synchronous_semantics(
        clock_override=bench.clock_port,
        reset_override=bench.reset_port,
        allow_rtl_formal=False,
    )

    adapter_meta = WordVerifyAdapter(
        vir,
        block_size=bench.block_size,
        use_block_fail_reduce=True,
        max_actor_state_bytes=DEFAULT_CPU_MAX_ACTOR_STATE_BYTES,
        max_total_actor_bytes=DEFAULT_CPU_MAX_TOTAL_ACTOR_BYTES,
    )
    adapter_meta.validate(netlist, clk_name, rst_name)
    plan = build_stimulus_plan(vir, netlist, clk_name, rst_name, rst_low)

    unreset_manifest: list[dict] = []
    if vir.random_init:
        unreset_manifest, _ = netlist.unreset_dff_plan()

    manifest_stub = {
        "module": bench.top,
        "random_init": vir.random_init,
        "unreset_dffs": unreset_manifest,
    }
    if vir.random_init:
        try:
            resolve_injectable_unreset_dffs(manifest_stub)
        except ValueError as exc:
            raise ValueError(f"RTLJ_CPU_UNSUPPORTED_FEATURE: {exc}") from exc

    rec_flags, rec_defs = derive_verilator_flags(
        synth_res.recipe, mode="cpu", user_defines=bench.defines
    )
    user_def_keys = {d.split("=", 1)[0].strip() for d in bench.defines}
    v_eff_defs = [*(d for d in rec_defs if d.split("=", 1)[0].strip() not in user_def_keys), *bench.defines]
    v_incdirs = effective_verilator_include_dirs(synth_res.recipe, bench.sources, bench.include_dirs)
    try:
        v_live_deps = extract_verilator_prebuild_deps(
            bench.sources,
            include_dirs=v_incdirs,
            defines=v_eff_defs,
            lib_dirs=bench_lib_dirs,
            lib_exts=bench_lib_exts,
            top=bench.top,
            extra_flags=("--no-assert", *rec_flags),
            verilator_exe=verilator,
            deadline=deadline,
        )
    except TimeoutError:
        raise
    except Exception as exc:
        raise ValueError(
            f"RTLJ_DEP_GRAPH_DIVERGENCE: Verilator pre-build dependency resolution failed for CPU bench '{bench.top}': {exc}"
        ) from exc
    compile_cwd = Path.cwd().resolve()
    v_live_readmem = discover_readmem_deps(
        [dep_p for dep_p, _ in v_live_deps],
        params=synth_res.recipe.params,
        defines=v_eff_defs,
        search_dirs=bench.include_dirs,
        cwd=compile_cwd,
        strict=True,
        top=bench.top,
    )
    readmem_provenance: list[tuple[str, str]] = []
    v_seen = {dep_p.resolve() for dep_p, _ in v_live_deps}
    for rm_p in v_live_readmem:
        rm_logical = Path(os.path.normpath(str(rm_p)))
        if rm_logical.is_file():
            rm_sha = hashlib.sha256(rm_logical.read_bytes()).hexdigest()
            readmem_provenance.append((str(rm_logical), rm_sha))
            rm_res = rm_logical.resolve()
            if rm_res not in v_seen:
                v_seen.add(rm_res)
                v_live_deps.append((rm_logical, rm_sha))
    synth_logical = sorted(
        (str(d["logical_name"]), str(d["sha256"])) for d in synth_res.recipe.resolved_deps
    )
    veril_logical = sorted(
        (compute_logical_dep_name(dep_p, bench.sources, bench.include_dirs, lib_dirs=bench_lib_dirs), dep_sha)
        for dep_p, dep_sha in v_live_deps
    )
    if veril_logical != synth_logical:
        raise ValueError(
            f"RTLJ_DEP_GRAPH_DIVERGENCE: synthesis frontend ({synth_res.recipe.frontend_used}) and Verilator "
            f"resolved different RTL dependency graphs for '{bench.top}' "
            f"(synthesis={len(synth_logical)} dep(s), verilator={len(veril_logical)} dep(s)). "
            "Use frontend='slang' for unified -I-first include resolution or disambiguate colliding header names."
        )

    with tempfile.TemporaryDirectory(prefix="rtljet_cpu_build_") as td:
        td_p = Path(td)
        host_obj, actor_syms, ref_syms, art_digests = compile_host_models_object(
            vir, netlist, td_p / "host_obj", deadline=deadline
        )
        cpp_src = _generate_cpu_bench_cpp(
            top=bench.top,
            netlist=netlist,
            vir=vir,
            plan=plan,
            adapter_meta=adapter_meta,
            actor_syms=actor_syms,
            ref_syms=ref_syms,
            manifest_stub=manifest_stub,
            trace_fmt=trace_fmt,
        )

        cpu_extra_flags = ("--no-assert", "--coverage-line") if vir.enable_line_coverage else ("--no-assert",)
        exe_path, cache_hit = _build_cached_verilator_binary(
            verilator_exe=verilator,
            top=bench.top,
            cpp_src=cpp_src,
            cpp_filename=f"tb_cpu_{bench.top}.cpp",
            sources=bench.sources,
            build_dir=td_p / "vbuild",
            extra_flags=cpu_extra_flags,
            include_dirs=bench.include_dirs,
            defines=bench.defines,
            lib_dirs=bench_lib_dirs,
            lib_exts=bench_lib_exts,
            trace_fmt=trace_fmt,
            public_flat_rw=bool(unreset_manifest),
            extra_link_objects=(host_obj,) if host_obj is not None else (),
            extra_artifact_digests=art_digests,
            clock_aliases=netlist.clock_aliases,
            reset_aliases=netlist.reset_aliases,
            effective_recipe=synth_res.recipe,
            recipe_mode="cpu",
            deadline=deadline,
        )
        # When RTLJET_NO_CACHE=1 (or uncached build), _build_cached_verilator_binary returns
        # an executable inside td_p which would be deleted on exiting TemporaryDirectory.
        # Persist it atomically into out_root so CompiledBench.exe_path remains valid.
        resolved_exe = Path(exe_path).resolve()
        if resolved_exe.is_relative_to(td_p.resolve()):
            exe_digest = hashlib.sha256(resolved_exe.read_bytes()).hexdigest()[:16]
            persisted_exe = out_root / f"V{bench.top}.cpu.{exe_digest}"
            if not persisted_exe.is_file():
                stage_exe = out_root / f".V{bench.top}.cpu.{exe_digest}.{os.getpid()}.tmp"
                shutil.copy2(resolved_exe, stage_exe)
                os.replace(stage_exe, persisted_exe)
            exe_path = persisted_exe

    checker_payload_specs: dict[int, tuple[bool, bool, int]] = {
        int(m.checker_id): (m.actual_signed, m.expected_signed, m.payload_width)
        for m in adapter_meta.checkers
    }
    recipe = synth_res.recipe
    logical_dep_digests = sorted(
        [str(d["logical_name"]), str(d["sha256"])] for d in recipe.resolved_deps
    )
    recipe_semantic_basis = {
        "schema_version": recipe.schema_version,
        "frontend_used": recipe.frontend_used,
        "yosys_version": recipe.yosys_version,
        "slang_version": recipe.slang_version,
        "sv_std": recipe.sv_std,
        "synthesis_define": recipe.synthesis_define,
        "formal_define": recipe.formal_define,
        "ignore_timing": recipe.ignore_timing,
        "ignore_assertions": recipe.ignore_assertions,
        "single_unit": recipe.single_unit,
        **({"params": {k: v for k, v in recipe.params}} if recipe.params else {}),
    }
    unreset_fp = _unreset_dffs_fingerprint(manifest_stub)
    artifact_basis = {
        "module": bench.top,
        "mode": "cpu",
        "backend": "cpu",
        "host_digests": list(art_digests),
        "stimulus_plan": repr(plan),
        "vir_repr": repr(vir),
        "clock_port": clk_name,
        "clocks": {k: [d, ph] for k, (d, ph) in sorted(netlist.clocks.items())},
        "clock_aliases": dict(netlist.clock_aliases),
        "reset_port": rst_name,
        "reset_aliases": dict(netlist.reset_aliases),
        "reset_active_low": rst_low,
        "reset_cycles": vir.reset_cycles,
        "mid_reset_prob": vir.mid_reset_prob,
        "default_undriven": vir.default_undriven,
        "stop_on_all_done": vir.stop_on_all_done,
        "random_init": vir.random_init,
        "unreset_dffs": unreset_manifest,
        "init_plan_hash": unreset_fp,
        "checker_payload_specs": {str(k): list(v) for k, v in checker_payload_specs.items()},
        "tape_schema": adapter_meta.tape_schema,
        "defines": list(bench.defines),
        "inputs": [{"name": p.name, "width": p.width, "signed": p.signed} for p in sorted(netlist.input_ports, key=lambda x: x.name)],
        "outputs": [{"name": p.name, "width": p.width, "signed": p.signed} for p in sorted(netlist.output_ports, key=lambda x: x.name)],
        "recipe_semantics": recipe_semantic_basis,
        "source_content_digests": list(recipe.source_content_digests),
        "resolved_dep_digests": logical_dep_digests,
        **({"enable_line_coverage": True} if vir.enable_line_coverage else {}),
    }
    exe_hash = hashlib.sha256(
        json.dumps(artifact_basis, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    run_matrix = bench._build_run_stream_matrix(vir, netlist, rst_name)
    fl_paths = [str(f) for f in getattr(bench, "filelist_paths", ())]
    fl_hashes = dict(getattr(bench, "filelist_hashes", {}))
    fl_digest = str(getattr(bench, "filelist_digest", ""))
    fe_req = str(getattr(bench, "frontend", "yosys"))
    provenance_block = {
        "frontend_requested": fe_req,
        "sources": [str(p) for p in bench.sources],
        "include_dirs": [str(d) for d in bench.include_dirs],
        "lib_dirs": [str(d) for d in bench_lib_dirs],
        "lib_exts": list(bench_lib_exts),
        "filelists": fl_paths,
        "filelist_hashes": fl_hashes,
        "filelist_digest": fl_digest,
    }
    plugins_manifest = [{"name": n, "fingerprint": fp} for n, fp in plugin_fingerprints]
    manifest_core = {
        **artifact_basis,
        "artifact_hash": exe_hash,
        "frontend_requested": fe_req,
        "frontend_used": recipe.frontend_used,
        "ignore_assertions": recipe.ignore_assertions,
        "sources": provenance_block["sources"],
        "source_hashes": pre_hashes,
        "include_dirs": provenance_block["include_dirs"],
        "lib_dirs": provenance_block["lib_dirs"],
        "lib_exts": provenance_block["lib_exts"],
        **({"params": bench_params} if bench_params else {}),
        "filelists": fl_paths,
        "filelist_hashes": fl_hashes,
        "filelist_digest": fl_digest,
        "effective_recipe": recipe.to_dict(),
        "provenance": provenance_block,
        "artifacts": {"netlist_json": str(word_json)},
        "stream_matrix": run_matrix.to_manifest_list(),
        "metric_layout": adapter_meta.metric_layout.to_dict(),
        "runtime_param_layout": list(adapter_meta.runtime_param_layout),
        "total_runtime_params_u32": adapter_meta.total_runtime_params_u32,
        "plugins": plugins_manifest,
    }
    mhash = hashlib.sha256(
        json.dumps(manifest_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    manifest_payload = {
        **manifest_core,
        "cpu_exe_path": str(exe_path),
        **({"compile_cwd": str(compile_cwd)} if readmem_provenance else {}),
        **(
            {"readmem_provenance": [{"path": p, "sha256": s} for p, s in readmem_provenance]}
            if readmem_provenance
            else {}
        ),
    }
    manifest_path = out_root / f"{bench.top}.bench.{mhash}.manifest.json"
    need_write_manifest = not manifest_path.exists()
    if not need_write_manifest:
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing_manifest.get("cpu_exe_path") != str(exe_path):
                need_write_manifest = True
        except (OSError, ValueError, TypeError):
            need_write_manifest = True
    if need_write_manifest:
        m_stage = out_root / f".{bench.top}.bench.{mhash}.{os.getpid()}.manifest.json"
        m_stage.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
        m_stage.replace(manifest_path)

    return CpuCompiledArtifact(
        top=bench.top,
        vir=vir,
        exe_path=Path(exe_path),
        exe_hash=exe_hash,
        manifest_path=manifest_path,
        out_root=out_root,
        trace_fmt=trace_fmt,
        clk_name=clk_name,
        random_init=bool(vir.random_init),
        unreset_dffs_fp=unreset_fp,
        clock_aliases=tuple(sorted(netlist.clock_aliases.items())),
        reset_aliases=tuple(sorted(netlist.reset_aliases.items())),
        clocks=tuple((k, d, ph) for k, (d, ph) in sorted(netlist.clocks.items())),
        tape_schema=tuple(adapter_meta.tape_schema),
        tape_words_per_cycle=adapter_meta.tape_words_per_cycle,
        checkers_meta=tuple(adapter_meta.checkers),
        checker_payload_specs=checker_payload_specs,
        metric_layout=adapter_meta.metric_layout,
        runtime_param_layout=tuple(adapter_meta.runtime_param_layout),
        total_runtime_params_u32=adapter_meta.total_runtime_params_u32,
        run_matrix=run_matrix,
        ff_bits=int(nl_stats.ff_bits),
        comb_cells=int(nl_stats.comb_cells),
        cache_hit=bool(cache_hit),
        allowed_cov_files=(
            tuple(str(p) for p in (*bench.sources, *(Path(dp) for dp in resolved_dep_paths)))
            if vir.enable_line_coverage
            else ()
        ),
        compile_cwd=str(compile_cwd),
        readmem_files=tuple(readmem_provenance),
    )


def execute_compiled_cpu(
    cpu_art: CpuCompiledArtifact,
    *,
    instances: int,
    cycles: int,
    seed: int,
    waveform: str | Path | None = None,
    waveform_instance: int = 0,
    inst_start: int = 0,
    tape_out: str | Path | None = None,
    num_threads: int = 1,
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    orig_bench: Any = None,
) -> Any:
    """Execute a precompiled `CpuCompiledArtifact` and decode `BenchResult`."""
    from rtljet.verify.bench import (
        _FAIL_SUBCODES,
        BenchFailRecord,
        BenchResult,
        CoverageWitness,
        EffectivenessReport,
    )

    if waveform is not None and not (inst_start <= waveform_instance < inst_start + instances):
        raise ValueError(
            f"waveform_instance={waveform_instance} is out of range [{inst_start}, {inst_start + instances})"
        )
    wf_path = Path(waveform).resolve() if waveform is not None else None
    if wf_path is not None:
        req_fmt = "fst" if wf_path.suffix.lower() == ".fst" else "vcd"
        if cpu_art.trace_fmt != req_fmt:
            raise ValueError(
                f"CompiledBench(backend='cpu', trace_fmt={cpu_art.trace_fmt!r}) cannot capture {req_fmt!r} waveform "
                f"'{wf_path.name}'; compile with Bench.compile(backend='cpu', trace_fmt={req_fmt!r})."
            )

    for rm_path_s, expected_sha in cpu_art.readmem_files:
        rm_p = Path(rm_path_s)
        if not rm_p.is_file():
            raise ValueError(
                f"RTLJ_READMEM_PROVENANCE_MISMATCH: $readmem data file '{rm_path_s}' "
                "recorded at CPU compile time is missing."
            )
        actual_sha = hashlib.sha256(rm_p.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"RTLJ_READMEM_PROVENANCE_MISMATCH: $readmem data file '{rm_path_s}' "
                f"changed since CPU compilation (expected {expected_sha[:16]}..., got {actual_sha[:16]}...)."
            )

    flat_rp, by_actor_rp = pack_runtime_params(
        cpu_art.runtime_param_layout,
        runtime_params,
        total_u32=cpu_art.total_runtime_params_u32,
    )

    vir = cpu_art.vir
    with tempfile.TemporaryDirectory(prefix="rtljet_cpu_exec_") as td:
        td_p = Path(td)
        res_json = td_p / "cpu_res.json"
        tape_bin = (td_p / "cpu_tape.bin") if tape_out is not None else None
        if wf_path is not None:
            wf_path.parent.mkdir(parents=True, exist_ok=True)
        run_cmd = [
            str(cpu_art.exe_path),
            str(inst_start),
            str(instances),
            str(cycles),
            str(seed & 0xFFFFFFFF),
            str(res_json),
            str(wf_path) if wf_path is not None else "-",
            str(waveform_instance),
            str(tape_bin) if tape_bin is not None else "-",
            str(max(1, int(num_threads))),
        ]
        if cpu_art.total_runtime_params_u32 > 0:
            rt_bin = td_p / "rt_params.bin"
            rt_bin.write_bytes(struct.pack(f"<{len(flat_rp)}I", *flat_rp))
            run_cmd.append(str(rt_bin))
        elif vir.enable_line_coverage:
            run_cmd.append("-")

        cov_dat_path: Path | None = None
        if vir.enable_line_coverage:
            cov_dat_path = td_p / "coverage.dat"
            run_cmd.append(str(cov_dat_path))

        run_cwd = (
            cpu_art.compile_cwd
            if cpu_art.readmem_files and cpu_art.compile_cwd and Path(cpu_art.compile_cwd).is_dir()
            else None
        )
        t0 = time.perf_counter()
        proc = subprocess.run(run_cmd, capture_output=True, text=True, cwd=run_cwd)
        wall_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"CPU Verilator runner failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}")
        if proc.stderr:
            sys.stderr.write(proc.stderr)

        line_cov_report = None
        if cov_dat_path is not None:
            from rtljet.verify.line_coverage import parse_verilator_coverage_dat

            line_cov_report = parse_verilator_coverage_dat(
                cov_dat_path,
                allowed_files=cpu_art.allowed_cov_files,
            )

        data = json.loads(res_json.read_text(encoding="utf-8"))
        raw_sim_ms = data.get("sim_elapsed_ms")
        elapsed_ms = (
            float(raw_sim_ms)
            if (isinstance(raw_sim_ms, (int, float)) and not isinstance(raw_sim_ms, bool) and float(raw_sim_ms) > 0.0)
            else wall_elapsed_ms
        )

        if tape_out is not None and tape_bin is not None:
            raw_bytes = tape_bin.read_bytes()
            n_words = len(raw_bytes) // 4
            words = list(struct.unpack(f"<{n_words}I", raw_bytes)) if n_words else []
            schema = tuple(
                TapePortSchema(name=str(e["name"]), width=int(e["width"]), limbs=int(e["limbs"]))
                for e in cpu_art.tape_schema
            )
            sig_for_tape = int(data["sigs"][0]) if data["sigs"] else 0
            hdr = TapeHeader(
                artifact_hash=cpu_art.exe_hash,
                module=cpu_art.top,
                mode="cpu",
                seed=seed,
                instance_id=waveform_instance,
                cycles=cycles,
                reset_cycles=vir.reset_cycles,
                total_cycles=cycles + vir.reset_cycles,
                clock_port=cpu_art.clk_name,
                words_per_cycle=cpu_art.tape_words_per_cycle,
                port_schema=schema,
                gpu_sig=sig_for_tape,
                version=TAPE_VERSION,
                init_policy="random_init" if cpu_art.random_init else "zero",
                init_plan_hash=cpu_art.unreset_dffs_fp,
                effective_active_cycles=int(data["effective_active_cycles"]),
                clock_aliases=cpu_art.clock_aliases,
                reset_aliases=cpu_art.reset_aliases,
                clocks=cpu_art.clocks,
            )
            write_tape(tape_out, hdr, words)

    failed_instances = int(data["failed_instances"])
    first_fail: BenchFailRecord | None = None
    if data["first_fail"] is not None:
        ff = data["first_fail"]
        cid = int(ff["checker_id"])
        subcode = int(ff["subcode"])
        pspec = cpu_art.checker_payload_specs.get(cid)
        act_v, exp_v = decode_fail_payload(ff["act"], ff["exp"], pspec, subcode)
        meta_c = next((m for m in cpu_art.checkers_meta if m.checker_id == cid), None)
        cname = meta_c.name if meta_c else f"checker_{cid}"
        ckind = meta_c.kind if meta_c else ""
        detail = meta_c.detail if meta_c else cname
        sub_txt = _FAIL_SUBCODES.get(subcode, f"subcode_{subcode}")
        reason = f"{detail} ({sub_txt})" if subcode != 0 else detail
        first_fail = BenchFailRecord(
            artifact_hash=cpu_art.exe_hash,
            instance_id=int(ff["instance_id"]),
            seed=seed,
            fail_cycle=int(ff["fail_cycle"]),
            checker_id=cid,
            checker_name=cname,
            subcode=subcode,
            actual=act_v,
            expected=exp_v,
            reason=reason,
            manifest_path=cpu_art.manifest_path,
            device_id=0,
            cycles=cycles,
            backend="cpu",
            checker_payload_spec=pspec,
            checker_kind=ckind,
            runtime_params=flat_rp,
            _vir=vir,
            _cpu_bench=orig_bench,
            _cpu_out_dir=cpu_art.out_root,
        )

    cov_counts = data["cov_counts"]
    cov_wit = data["cov_witness"]
    cov_result: dict[str, dict[str, int]] = {}
    witnesses_result: dict[str, dict[str, CoverageWitness]] = {}
    cursor = 0
    for cov in vir.coverpoints:
        bmap: dict[str, int] = {}
        for b in cov.bins:
            bmap[b.label] = int(cov_counts[cursor])
            wi, wc = int(cov_wit[cursor][0]), int(cov_wit[cursor][1])
            if not (wi == 0xFFFFFFFF and wc == 0xFFFFFFFF):
                witnesses_result.setdefault(cov.name, {})[b.label] = CoverageWitness(
                    cover_name=cov.name,
                    bin_name=b.label,
                    bin_index=cursor,
                    cycle=wc,
                    instance_id=wi,
                    seed=seed,
                    artifact_hash=cpu_art.exe_hash,
                    mode="cpu",
                    manifest_path=cpu_art.manifest_path,
                    cycles=cycles,
                    backend="cpu",
                    runtime_params=flat_rp,
                    _vir=vir,
                    _cpu_bench=orig_bench,
                    _cpu_out_dir=cpu_art.out_root,
                )
            cursor += 1
        cov_result[cov.name] = bmap

    metrics_host = [int(x) for x in data["metrics"]]
    ml = cpu_art.metric_layout
    eff_assertions: dict[str, dict[str, int | bool]] = {}
    eff_compares: dict[str, dict[str, int | bool]] = {}
    red_flags: list[str] = []

    for ai, asrt in enumerate(vir.assertions):
        en_cnt = metrics_host[ml.assertions_offset + ai] if (ml.assertions_offset + ai) < len(metrics_host) else 0
        eff_assertions[asrt.name] = {"enabled": en_cnt, "never_enabled": en_cnt == 0}
        if en_cnt == 0:
            red_flags.append(f"assertion '{asrt.name}' was never_enabled (EN=0 across all instances/cycles)")

    for ci, cmp_ir in enumerate(vir.compares):
        off = ml.compares_offset + ci * 4
        c_gen = metrics_host[off] if off < len(metrics_host) else 0
        c_acc = metrics_host[off + 1] if (off + 1) < len(metrics_host) else 0
        c_cmp = metrics_host[off + 2] if (off + 2) < len(metrics_host) else 0
        c_pend = metrics_host[off + 3] if (off + 3) < len(metrics_host) else 0
        c_vac = c_cmp == 0
        c_leak = c_pend > 0 and (c_cmp == 0 or c_pend * 2 >= c_gen)
        eff_compares[cmp_ir.name] = {
            "generated": c_gen,
            "accepted": c_acc,
            "compared": c_cmp,
            "pending": c_pend,
            "vacuous": c_vac,
            "pending_leak": c_leak,
        }
        if c_vac:
            red_flags.append(f"compare '{cmp_ir.name}' compared=0 (generated={c_gen}, pending={c_pend})")
        elif c_leak:
            red_flags.append(f"compare '{cmp_ir.name}' pending queue stuck (pending={c_pend}, generated={c_gen})")

    eff_drivers: dict[str, dict[str, int]] = {}
    for di, drv in enumerate(vir.stream_drivers):
        off = ml.stream_drivers_offset + di * 2
        d_gen = metrics_host[off] if off < len(metrics_host) else 0
        d_acc = metrics_host[off + 1] if (off + 1) < len(metrics_host) else 0
        eff_drivers[drv.name] = {"generated": d_gen, "accepted": d_acc}

    for aname, site_name, slot_idx in ml.actor_check_offsets:
        en_cnt = metrics_host[slot_idx] if slot_idx < len(metrics_host) else 0
        key = f"{aname}.{site_name}"
        eff_assertions[key] = {"enabled": en_cnt, "never_enabled": en_cnt == 0}
        if en_cnt == 0:
            red_flags.append(f"actor check '{key}' was never_enabled (0 hits across all valid instances/cycles)")

    actor_metrics: dict[str, dict[str, int]] = {}
    for aname, mname, slot_idx in ml.actor_metric_offsets:
        val = metrics_host[slot_idx] if slot_idx < len(metrics_host) else 0
        actor_metrics.setdefault(aname, {})[mname] = val

    effectiveness = EffectivenessReport(
        assertions=eff_assertions,
        compares=eff_compares,
        drivers=eff_drivers,
        has_vacuous=len(red_flags) > 0,
        red_flags=tuple(red_flags),
    )

    sigs_tuple = tuple(int(x) for x in data["sigs"])
    return BenchResult(
        module=cpu_art.top,
        mode="cpu",
        artifact_hash=cpu_art.exe_hash,
        passed=(failed_instances == 0),
        total_instances=instances,
        total_cycles=instances * cycles,
        seed=seed,
        elapsed_ms=elapsed_ms,
        failed_instances=failed_instances,
        first_fail=first_fail,
        coverage=cov_result,
        manifest_path=cpu_art.manifest_path,
        gpu_name="cpu (verilator)",
        jit_registers=0,
        jit_spill_bytes=0,
        valid_samples=True,
        prng_streams=cpu_art.run_matrix.consumption_report(instances, cycles),
        effectiveness=effectiveness,
        witnesses=witnesses_result,
        backend="cpu",
        output_sigs=sigs_tuple,
        ff_bits=cpu_art.ff_bits,
        comb_cells=cpu_art.comb_cells,
        actor_metrics=actor_metrics,
        runtime_params=by_actor_rp,
        line_coverage=line_cov_report,
        _vir=vir,
    )


def run_bench_cpu(
    bench: Any,
    vir: VerificationIR,
    *,
    instances: int,
    cycles: int,
    seed: int,
    out_dir: str | Path,
    waveform: str | Path | None = None,
    waveform_instance: int = 0,
    inst_start: int = 0,
    tape_out: str | Path | None = None,
    num_threads: int = 1,
    deadline: float | None = None,
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    inspect_before_compile: bool = False,
    plugin_fingerprints: Sequence[tuple[str, str]] = (),
) -> tuple[Any, bool]:
    """Compile (via cache) and execute a Bench on Host CPU with Verilator.

    Returns (BenchResult, verilator_cache_hit).
    """
    wf_path = Path(waveform).resolve() if waveform is not None else None
    trace_fmt: Literal["vcd", "fst"] | None = None
    if wf_path is not None:
        trace_fmt = "fst" if wf_path.suffix.lower() == ".fst" else "vcd"

    cpu_art = compile_bench_cpu(
        bench,
        vir,
        out_dir=out_dir,
        trace_fmt=trace_fmt,
        deadline=deadline,
        inspect_before_compile=inspect_before_compile,
        plugin_fingerprints=plugin_fingerprints,
    )
    res = execute_compiled_cpu(
        cpu_art,
        instances=instances,
        cycles=cycles,
        seed=seed,
        waveform=waveform,
        waveform_instance=waveform_instance,
        inst_start=inst_start,
        tape_out=tape_out,
        num_threads=num_threads,
        runtime_params=runtime_params,
        orig_bench=bench,
    )
    return res, cpu_art.cache_hit


def _prepare_relocated_cpu_bench(
    orig_bench: Any,
    manifest_path: Path | None,
    *,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    label: str = "cpu_repro",
) -> tuple[Any, bool]:
    """Verify source provenance against the original CPU manifest and return a relocated Bench locked to original recipe."""
    if manifest_path is None or not Path(manifest_path).is_file():
        raise ValueError(
            f"{label} requires an existing original CPU manifest_path for mandatory provenance verification "
            f"(got {manifest_path!r})."
        )

    manifest = json.loads(Path(manifest_path).resolve().read_text(encoding="utf-8"))
    from rtljet.repro.verilator import resolve_manifest_lib_args

    eff_sources, eff_incdirs, eff_defines, rtl_prov_ok = resolve_repro_overrides(
        manifest,
        sources=sources,
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        label=label,
    )
    eff_libdirs, eff_libexts = resolve_manifest_lib_args(
        manifest,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
    )
    if orig_bench is not None:
        cloned = copy.copy(orig_bench)
        cloned.clock_aliases = dict(orig_bench.clock_aliases)
        cloned.reset_aliases = dict(orig_bench.reset_aliases)
    else:
        from rtljet.verify.bench import Bench

        cloned = Bench(
            sources=eff_sources,
            top=str(manifest["module"]),
            include_dirs=eff_incdirs,
            defines=list(eff_defines),
            lib_dirs=eff_libdirs,
            lib_exts=eff_libexts,
            clock_port=manifest.get("clock_port"),
            clock_aliases=manifest.get("clock_aliases") or None,
            reset_port=manifest.get("reset_port"),
            reset_aliases=manifest.get("reset_aliases") or None,
            reset_active_low=manifest.get("reset_active_low"),
            reset_cycles=int(manifest.get("reset_cycles", 2)),
            mid_reset_prob=float(manifest.get("mid_reset_prob", 0.0)),
            random_init=bool(manifest.get("random_init", False)),
            default_undriven=str(manifest.get("default_undriven", "random")),
            stop_on_all_done=bool(manifest.get("stop_on_all_done", False)),
        )
        cloned.filelist_paths = tuple(Path(p) for p in manifest.get("filelists", ()))
        cloned.filelist_hashes = dict(manifest.get("filelist_hashes", {}))
        cloned.filelist_digest = str(manifest.get("filelist_digest", ""))
    cloned.sources = eff_sources
    cloned.include_dirs = eff_incdirs
    cloned.defines = list(eff_defines)
    cloned.lib_dirs = eff_libdirs
    cloned.lib_exts = eff_libexts
    raw_m_params = manifest.get("params")
    if isinstance(raw_m_params, dict) and raw_m_params:
        cloned.params = {str(k): str(v) for k, v in raw_m_params.items()}
    elif not hasattr(cloned, "params"):
        cloned.params = {}
    # Lock relocated bench to the original manifest's frontend_used and recipe semantics
    rec = manifest.get("effective_recipe")
    if isinstance(rec, dict):
        fe_used = rec.get("frontend_used")
        if isinstance(fe_used, str) and fe_used in ("yosys", "slang"):
            cloned.frontend = fe_used
        cloned.synthesis_define = bool(rec.get("synthesis_define", True))
        cloned.ignore_assertions = bool(rec.get("ignore_assertions", False))
        if isinstance(rec.get("defines"), list):
            cloned.defines = [str(d) for d in rec["defines"]]
    if filelists or filelists_rel or ordered_filelists:
        fl_spec = resolve_design_inputs(
            sources,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            include_dirs=include_dirs,
            allow_empty=False,
        )
        cloned.filelist_paths = fl_spec.filelist_paths
        cloned.filelist_hashes = dict(fl_spec.filelist_hashes)
        cloned.filelist_digest = fl_spec.resolved_digest if fl_spec.filelist_paths else ""
    return cloned, rtl_prov_ok


def reproduce_cpu_fail(
    fail_rec: Any,
    waveform_out: str | Path = "fail.vcd",
    *,
    tape_out: str | Path | None = None,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
) -> TapeReproResult:
    """Re-run single failing instance on cached CPU Verilator binary, verifying provenance & exact fail tuple
    before publishing VCD/FST waveform and .tape v2 (zero CUDA dependency)."""
    orig_bench = getattr(fail_rec, "_cpu_bench", None)
    manifest_path = getattr(fail_rec, "manifest_path", None)
    out_dir = getattr(fail_rec, "_cpu_out_dir", None)
    vir_snap = getattr(fail_rec, "_vir", None)
    if out_dir is None and manifest_path is not None:
        out_dir = Path(manifest_path).resolve().parent
    if (orig_bench is None and (vir_snap is None or manifest_path is None)) or out_dir is None:
        raise ValueError(
            "CPU repro requires a BenchFailRecord produced by Bench.run(backend='cpu') or CompiledBench.run()"
        )
    bench, rtl_prov_ok = _prepare_relocated_cpu_bench(
        orig_bench,
        getattr(fail_rec, "manifest_path", None),
        sources=sources,
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        label="cpu_fail",
    )
    cycles = fail_rec.cycles if (isinstance(fail_rec.cycles, int) and fail_rec.cycles > 0) else (fail_rec.fail_cycle + 17)
    wf_path = Path(waveform_out).resolve()
    tpath = Path(tape_out).resolve() if tape_out else wf_path.with_suffix(".tape")

    with tempfile.TemporaryDirectory(prefix="rtljet_cpurepro_") as td:
        staged_wf = Path(td) / wf_path.name
        staged_tape = Path(td) / tpath.name
        vir = getattr(fail_rec, "_vir", None) or bench.lower()
        rp_snap = getattr(fail_rec, "runtime_params", ())
        rep_res, _ = run_bench_cpu(
            bench,
            vir,
            instances=1,
            cycles=cycles,
            seed=fail_rec.seed,
            out_dir=out_dir,
            waveform=staged_wf,
            waveform_instance=fail_rec.instance_id,
            inst_start=fail_rec.instance_id,
            tape_out=staged_tape,
            runtime_params=rp_snap if rp_snap else None,
        )
        if rep_res.artifact_hash != fail_rec.artifact_hash:
            raise RuntimeError(
                f"CPU repro artifact mismatch: rebuilt {rep_res.artifact_hash!r} != recorded {fail_rec.artifact_hash!r}; "
                "refusing to publish waveform/tape from a different build."
            )
        rf = rep_res.first_fail
        if rf is None:
            raise RuntimeError("CPU repro self-check failed: replay passed with 0 failures")
        if (
            rf.instance_id != fail_rec.instance_id
            or rf.fail_cycle != fail_rec.fail_cycle
            or rf.checker_id != fail_rec.checker_id
            or rf.subcode != fail_rec.subcode
            or rf.actual != fail_rec.actual
            or rf.expected != fail_rec.expected
        ):
            raise RuntimeError(
                f"CPU repro self-check mismatch: got {(rf.instance_id, rf.fail_cycle, rf.checker_id, rf.subcode, rf.actual, rf.expected)} "
                f"!= expected {(fail_rec.instance_id, fail_rec.fail_cycle, fail_rec.checker_id, fail_rec.subcode, fail_rec.actual, fail_rec.expected)}"
            )
        wf_path.parent.mkdir(parents=True, exist_ok=True)
        tpath.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged_wf), str(wf_path))
        shutil.move(str(staged_tape), str(tpath))
        sig_val = rep_res.output_sigs[0] if rep_res.output_sigs else 0
    return TapeReproResult(
        module=bench.top,
        artifact_hash=rep_res.artifact_hash,
        instance_id=fail_rec.instance_id,
        seed=fail_rec.seed,
        cycles=cycles,
        fail_cycle=fail_rec.fail_cycle,
        tape_path=tpath,
        waveform_path=wf_path,
        gpu_sig=sig_val,
        verilator_sig=sig_val,
        parity_ok=True,
        rtl_provenance_verified=rtl_prov_ok,
    )


def reproduce_cpu_witness(
    witness: Any,
    waveform_out: str | Path = "witness.vcd",
    *,
    extra_cycles: int = 8,
    tape_out: str | Path | None = None,
    sources: Sequence[str | Path] = (),
    include_dirs: Sequence[str | Path] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
) -> TapeReproResult:
    """Re-run single witness instance on cached CPU Verilator binary, verifying provenance & exact (cycle, instance_id)
    before publishing VCD/FST waveform and .tape v2 (zero CUDA dependency)."""
    orig_bench = getattr(witness, "_cpu_bench", None)
    manifest_path = getattr(witness, "manifest_path", None)
    out_dir = getattr(witness, "_cpu_out_dir", None)
    vir_snap = getattr(witness, "_vir", None)
    if out_dir is None and manifest_path is not None:
        out_dir = Path(manifest_path).resolve().parent
    if (orig_bench is None and (vir_snap is None or manifest_path is None)) or out_dir is None:
        raise ValueError(
            "CPU witness repro requires a CoverageWitness produced by Bench.run(backend='cpu') or CompiledBench.run()"
        )
    bench, rtl_prov_ok = _prepare_relocated_cpu_bench(
        orig_bench,
        getattr(witness, "manifest_path", None),
        sources=sources,
        include_dirs=include_dirs,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        label="cpu_witness",
    )
    rec_cycles = getattr(witness, "cycles", None)
    if isinstance(rec_cycles, int) and rec_cycles > 0:
        cycles = rec_cycles
    else:
        cycles = witness.cycle + 1 + max(0, extra_cycles)
    wf_path = Path(waveform_out).resolve()
    tpath = Path(tape_out).resolve() if tape_out else wf_path.with_suffix(".tape")

    with tempfile.TemporaryDirectory(prefix="rtljet_cpuwit_") as td:
        staged_wf = Path(td) / wf_path.name
        staged_tape = Path(td) / tpath.name
        vir = getattr(witness, "_vir", None) or bench.lower()
        rp_snap = getattr(witness, "runtime_params", ())
        rep_res, _ = run_bench_cpu(
            bench,
            vir,
            instances=1,
            cycles=cycles,
            seed=witness.seed,
            out_dir=out_dir,
            waveform=staged_wf,
            waveform_instance=witness.instance_id,
            inst_start=witness.instance_id,
            tape_out=staged_tape,
            runtime_params=rp_snap if rp_snap else None,
        )
        if rep_res.artifact_hash != witness.artifact_hash:
            raise RuntimeError(
                f"CPU witness repro artifact mismatch: rebuilt {rep_res.artifact_hash!r} != recorded {witness.artifact_hash!r}"
            )
        got_w = rep_res.witnesses.get(witness.cover_name, {}).get(witness.bin_name)
        if got_w is None or got_w.cycle != witness.cycle or got_w.instance_id != witness.instance_id:
            raise RuntimeError(
                f"CPU witness repro self-check mismatch for {witness.cover_name}.{witness.bin_name}: "
                f"got {got_w}, expected cycle={witness.cycle} instance_id={witness.instance_id}"
            )
        wf_path.parent.mkdir(parents=True, exist_ok=True)
        tpath.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged_wf), str(wf_path))
        shutil.move(str(staged_tape), str(tpath))
        sig_val = rep_res.output_sigs[0] if rep_res.output_sigs else 0
    return TapeReproResult(
        module=bench.top,
        artifact_hash=rep_res.artifact_hash,
        instance_id=witness.instance_id,
        seed=witness.seed,
        cycles=cycles,
        fail_cycle=witness.cycle,
        tape_path=tpath,
        waveform_path=wf_path,
        gpu_sig=sig_val,
        verilator_sig=sig_val,
        parity_ok=True,
        rtl_provenance_verified=rtl_prov_ok,
    )
