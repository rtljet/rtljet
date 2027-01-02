"""End-to-end NVPTX64 compilation pipeline (Yosys -> LLVM IR -> opt -O3 -> llc -> PTX/CUBIN)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rtljet.compiler.bitsliced import EmitResult, emit_bitsliced_ir
from rtljet.compiler.capabilities import (
    requested_features,
    supports_features,
    validate_backend_features,
)
from rtljet.compiler.prng import StreamMatrix
from rtljet.compiler.stimulus import InputConstraint
from rtljet.compiler.warp_kway import emit_warp_kway_ir
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.filelist import (
    normalize_param_overrides,
    resolve_design_inputs,
    validate_top_identifier,
)
from rtljet.frontend.netlist import Netlist, load_yosys_json, normalize_clocks
from rtljet.frontend.yosys import SynthesisResult, synthesize_design, validate_frontend_name
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool


@dataclass(frozen=True)
class CompileArtifacts:
    top: str
    mode: str
    arch: str
    kernel_name: str
    netlist_json: Path
    llvm_ir: Path
    llvm_opt_ir: Path
    ptx: Path
    cubin: Path | None
    manifest: Path
    stats: dict


def _get_cache_dir() -> Path | None:
    if os.environ.get("RTLJET_NO_CACHE") == "1":
        return None
    raw = os.environ.get("RTLJET_CACHE_DIR")
    return Path(raw).expanduser() if raw else (Path.home() / ".cache" / "rtljet")


_SOURCE_HEADER_EXTS = {".vh", ".svh", ".h", ".hpp", ".inc"}


def compute_source_hashes(
    sources: Sequence[str | Path],
    include_dirs: Sequence[str | Path] = (),
    *,
    resolved_deps: Sequence[str | Path] = (),
) -> dict[str, str]:
    """Compute SHA-256 content hashes keyed by resolved source and dependency/header file path."""
    hashes: dict[str, str] = {}
    seen_parent_dirs: set[Path] = set()
    for src in sources:
        p = Path(src).resolve()
        if p.is_file():
            hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            seen_parent_dirs.add(p.parent)
    for dep in resolved_deps:
        dp = Path(dep).resolve()
        if dp.is_file():
            resolved_dp = str(dp)
            if resolved_dp not in hashes:
                hashes[resolved_dp] = hashlib.sha256(dp.read_bytes()).hexdigest()
    for pdir in sorted(seen_parent_dirs, key=str):
        if pdir.is_dir():
            for hf in sorted(
                (f for f in pdir.iterdir() if f.is_file() and f.suffix.lower() in _SOURCE_HEADER_EXTS),
                key=lambda f: f.name,
            ):
                resolved_hf = str(hf.resolve())
                if resolved_hf not in hashes:
                    hashes[resolved_hf] = hashlib.sha256(hf.read_bytes()).hexdigest()
    for inc in include_dirs:
        inc_p = Path(inc).resolve()
        if inc_p.is_dir():
            for hf in sorted(
                (f for f in inc_p.rglob("*") if f.is_file() and f.suffix.lower() in _SOURCE_HEADER_EXTS),
                key=lambda f: f.relative_to(inc_p).as_posix(),
            ):
                resolved_hf = str(hf.resolve())
                if resolved_hf not in hashes:
                    hashes[resolved_hf] = hashlib.sha256(hf.read_bytes()).hexdigest()
    return hashes


def _tool_fingerprint(exe: str) -> str:
    try:
        st = Path(exe).stat()
        return f"{exe}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return exe


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


_GPU_AUDIT_VERSION = "no_indirect_v3"
_CALL_INSTR_RE = re.compile(
    r"(?:^|[\s=])(?:(?:tail|musttail|notail)\s+)?call\b",
)
_CALLBR_INSTR_RE = re.compile(r"(?:^|[\s=])callbr\b")
_MODULE_ASM_RE = re.compile(r"^\s*module\s+asm\b")
_INVOKE_INSTR_RE = re.compile(r"\binvoke\b")
_BITSLICED_LOP3_ASM_RE = re.compile(
    r'^i32\s+asm\s+"lop3\.b32\s+\$0,\s+\$1,\s+\$2,\s+\$3,\s+\$4;",\s+"=r,r,r,r,n"\('
)


def _strip_llvm_line_comment(raw_line: str) -> str:
    """Strip LLVM ';' line comment while respecting double-quoted string literals."""
    in_str = False
    escaped = False
    for idx, ch in enumerate(raw_line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
        elif ch == '"':
            in_str = not in_str
        elif ch == ";" and not in_str:
            return raw_line[:idx]
    return raw_line
_CALL_SKIP_PREFIX_WORDS = frozenset({
    "fastcc", "coldcc", "cc", "ccc", "spir_func", "ptx_device", "ptx_kernel",
    "swiftcc", "swifttailcc", "tailcc", "webkit_jscc", "anyregcc", "preserve_mostcc",
    "preserve_allcc", "cxx_fast_tlscc", "ghccc", "x86_stdcallcc", "x86_fastcallcc",
    "x86_thiscallcc", "x86_vectorcallcc", "arm_apcscc", "arm_aapcscc", "arm_aapcs_vfpcc",
    "zeroext", "signext", "inreg", "noalias", "noundef", "nonnull", "dereferenceable",
    "dereferenceable_or_null", "returned", "align", "range", "nofpclass", "dead_on_unwind",
    "writable", "readonly", "readnone", "writeonly", "captures",
    "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc", "fast",
})


def _skip_balanced(s: str, i: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _extract_call_callee_token(line_after_call: str) -> str | None:
    """Structurally parse LLVM IR call instruction after 'call' keyword to extract callee token."""
    s = line_after_call.strip()
    i = 0
    n = len(s)

    def _skip_ws(pos: int) -> int:
        while pos < n and s[pos].isspace():
            pos += 1
        return pos

    def _skip_type(pos: int) -> int:
        pos = _skip_ws(pos)
        if pos >= n:
            return pos
        ch = s[pos]
        if ch == "{":
            pos = _skip_balanced(s, pos, "{", "}")
        elif ch == "<":
            pos = _skip_balanced(s, pos, "<", ">")
        elif ch == "[":
            pos = _skip_balanced(s, pos, "[", "]")
        elif ch == "%":
            pos += 1
            while pos < n and (s[pos].isalnum() or s[pos] in "_.-$\""):
                pos += 1
        else:
            while pos < n and (s[pos].isalnum() or s[pos] in "_."):
                pos += 1
        # Optional addrspace(...) or pointer '*' suffix
        while True:
            pos = _skip_ws(pos)
            if pos < n and s[pos] == "*":
                pos += 1
                continue
            if s[pos:].startswith("addrspace("):
                pos = _skip_balanced(s, pos + len("addrspace"), "(", ")")
                continue
            # Optional function-type signature `(params)` right after return type
            if pos < n and s[pos] == "(":
                pos = _skip_balanced(s, pos, "(", ")")
                continue
            break
        return pos

    # 1. Skip optional calling conventions, fast-math flags, addrspace(N), and return attributes
    while True:
        i = _skip_ws(i)
        if i >= n:
            return None
        if s[i:].startswith("addrspace("):
            i = _skip_balanced(s, i + len("addrspace"), "(", ")")
            continue
        if s[i:].startswith("cc "):
            i += 3
            i = _skip_ws(i)
            while i < n and s[i].isdigit():
                i += 1
            continue
        m = re.match(r"([a-zA-Z_][a-zA-Z0-9_]*)", s[i:])
        if m and m.group(1) in _CALL_SKIP_PREFIX_WORDS:
            i += len(m.group(1))
            if i < n and s[i] == "(":
                i = _skip_balanced(s, i, "(", ")")
            continue
        break

    # 2. Skip return type (and optional explicit function signature `(arg_tys)` if present)
    i = _skip_type(i)
    i = _skip_ws(i)
    if i >= n:
        return None

    # 3. Extract callee token (could be @sym, %reg, asm ..., bitcast/inttoptr expr, etc.)
    if s[i] in ("@", "%"):
        j = i + 1
        if j < n and s[j] == '"':
            j += 1
            while j < n and s[j] != '"':
                j += 1
            if j < n:
                j += 1
        else:
            while j < n and (s[j].isalnum() or s[j] in "_.$"):
                j += 1
        return s[i:j]
    # Non-@ / non-% callee (e.g. `asm`, `bitcast`, `null`, `undef`)
    m = re.match(r"([^\s(]+)", s[i:])
    return m.group(1) if m else None


def _mask_llvm_quoted_strings(code: str) -> str:
    """Replace double-quoted string contents with spaces so opcode regexes never match inside identifiers/strings."""
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in code:
        if escaped:
            escaped = False
            out.append(" ")
            continue
        if ch == "\\" and in_str:
            escaped = True
            out.append(" ")
        elif ch == '"':
            in_str = not in_str
            out.append('"')
        elif in_str:
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


_LLVM_MAJOR_RE = re.compile(r"(?:LLVM|clang)\s+version\s+(\d+)\.", re.IGNORECASE)
_GPU_STRIP_ATTR_RE = re.compile(
    r'\s*"(?:target-cpu|target-features|tune-cpu|min-legal-vector-width|'
    r'stack-protector-buffer-size|frame-pointer|denormal-fp-math(?:-f32)?|'
    r'no-builtins|no-builtin-[^"]*)"(?:\s*=\s*"[^"]*")?'
)


def _probe_llvm_major(exe: str) -> int | None:
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10)
    except OSError:
        return None
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = _LLVM_MAJOR_RE.search(out)
    return int(m.group(1)) if m else None


def check_llvm_toolchain_versions(
    *,
    clang_bin: str | None = None,
    llvm_link_bin: str | None = None,
    opt_bin: str | None = None,
    llc_bin: str | None = None,
    required: Sequence[str] = ("clang", "llvm-link", "opt", "llc"),
) -> dict[str, int]:
    """Verify that all present/required LLVM tools share the same major version."""
    bins = {
        "clang": clang_bin or find_tool("clang"),
        "llvm-link": llvm_link_bin or find_tool("llvm-link"),
        "opt": opt_bin or find_tool("opt"),
        "llc": llc_bin or find_tool("llc"),
    }
    versions: dict[str, int] = {}
    for name in required:
        exe = bins.get(name)
        if not exe:
            continue
        ver = _probe_llvm_major(exe)
        if ver is not None:
            versions[name] = ver
    unique_vers = set(versions.values())
    if len(unique_vers) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(versions.items()))
        raise RuntimeError(
            f"RTLJ_TOOLCHAIN_VERSION_MISMATCH: LLVM toolchain major versions disagree ({detail}); "
            "align clang, llvm-link, opt, and llc to the same LLVM major version in PATH."
        )
    return versions


def strip_llvm_module_headers(ir_text: str) -> str:
    """Strip target datalayout/triple/source_filename lines so external LLVM IR can be fused."""
    out_lines: list[str] = []
    for line in ir_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("target datalayout", "target triple", "source_filename")):
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def internalize_linked_gpu_ir(ir_text: str, kernel_name: str) -> str:
    """Mark all non-kernel defined functions as `internal` and strip host target attributes for inlining."""
    out_lines: list[str] = []
    for line in ir_text.splitlines():
        s = line.lstrip()
        if s.startswith("define ") and "ptx_kernel" not in s and f"@{kernel_name}(" not in s:
            if not re.match(r"^\s*define\s+(?:internal|private)\b", line):
                line = re.sub(
                    r"^(\s*define\s+)(?:dso_local\s+|external\s+|linkonce_odr\s+|weak\s+)?",
                    r"\1internal ",
                    line,
                    count=1,
                )
        elif s.startswith("attributes #"):
            line = _GPU_STRIP_ATTR_RE.sub("", line)
            line = re.sub(r"\{\s*\}", "{ nounwind }", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def audit_gpu_opt_ir(opt_ll_text: str, *, allow_bitsliced_lop3: bool = False) -> None:
    """Authoritative structured GPU audit on opt-O3 LLVM IR right before llc.

    Mechanically proves zero indirect calls (every call target must start with '@'), zero `callbr`,
    zero `invoke`, and zero inline/module `asm` (except exact compiler-emitted bitsliced `lop3.b32`
    when `allow_bitsliced_lop3=True`).
    """
    for lineno, raw_line in enumerate(opt_ll_text.splitlines(), 1):
        code = _strip_llvm_line_comment(raw_line)
        if not code.strip():
            continue
        masked = _mask_llvm_quoted_strings(code)
        if _MODULE_ASM_RE.match(masked):
            raise RuntimeError(
                f"RTLJ_ABI_INDIRECT_CALL_FORBIDDEN: Optimized GPU IR line {lineno} contains module-level inline asm: {code.strip()}"
            )
        if _CALLBR_INSTR_RE.search(masked):
            raise RuntimeError(
                f"RTLJ_ABI_INDIRECT_CALL_FORBIDDEN: Optimized GPU IR line {lineno} contains forbidden 'callbr': {code.strip()}"
            )
        if _INVOKE_INSTR_RE.search(masked):
            raise RuntimeError(
                f"RTLJ_ABI_INVOKE_FORBIDDEN: Optimized GPU IR line {lineno} contains 'invoke': {code.strip()}"
            )
        m = _CALL_INSTR_RE.search(masked)
        if m:
            after_call = code[m.end() :].lstrip()
            callee = _extract_call_callee_token(after_call)
            if allow_bitsliced_lop3 and callee == "asm" and _BITSLICED_LOP3_ASM_RE.match(after_call):
                continue
            if callee is None or not callee.startswith("@"):
                raise RuntimeError(
                    f"RTLJ_ABI_INDIRECT_CALL_FORBIDDEN: Optimized GPU IR line {lineno} contains indirect or "
                    f"non-direct call target {callee!r} in: {code.strip()}"
                )


def link_gpu_llvm_modules(
    main_ll: str,
    extra_lls: Sequence[str],
    *,
    kernel_name: str,
    llvm_link_bin: str | None = None,
    deadline: float | None = None,
) -> str:
    """Link main GPU kernel IR with deduplicated external RefModel/Actor modules via llvm-link,
    then internalize all non-kernel definitions so opt -O3 can inline & forward constants.
    """
    if not extra_lls:
        return main_ll
    check_llvm_toolchain_versions(llvm_link_bin=llvm_link_bin, required=("llvm-link", "opt", "llc"))
    linker = llvm_link_bin or find_tool("llvm-link")
    if not linker:
        raise FileNotFoundError("LLVM 'llvm-link' not found in PATH or managed toolchain")
    with tempfile.TemporaryDirectory(prefix="rtljet_gpulink_") as td:
        td_p = Path(td)
        main_p = td_p / "main.ll"
        main_p.write_text(main_ll, encoding="utf-8")
        cmd = [linker, "-S", str(main_p)]
        for idx, ext_ir in enumerate(extra_lls):
            ep = td_p / f"ext_{idx}.ll"
            ep.write_text(ext_ir, encoding="utf-8")
            cmd.append(str(ep))
        out_p = td_p / "linked.ll"
        cmd.extend(["-o", str(out_p)])
        from rtljet.compiler.subprocess_util import run_with_deadline

        proc = run_with_deadline(cmd, deadline=deadline, label="llvm-link")
        if proc.returncode != 0:
            raise RuntimeError(f"llvm-link failed for GPU fused kernel:\n{proc.stderr or proc.stdout}")
        linked = out_p.read_text(encoding="utf-8")
    return internalize_linked_gpu_ir(linked, kernel_name)


MIN_SUPPORTED_SM = 50
_SM_ARCH_RE = re.compile(r"\Asm_(\d+)([a-z]?)\Z")
_LLC_CPU_LINE_RE = re.compile(r"^\s*(sm_(\d+)([a-z]?))\s+-", re.MULTILINE)
_LLC_SUPPORTED_SM_CACHE: dict[str, tuple[frozenset[str], tuple[tuple[int, str], ...]]] = {}


def _query_llc_supported_sms(llc_exe: str) -> tuple[frozenset[str], tuple[tuple[int, str], ...]]:
    """Query `llc -march=nvptx64 -mcpu=help` and cache `(all_exact_sms, sorted_base_sms)`."""
    fp = _tool_fingerprint(llc_exe)
    cached = _LLC_SUPPORTED_SM_CACHE.get(fp)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [llc_exe, "-march=nvptx64", "-mcpu=help"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset(), ()
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    exact: set[str] = set()
    base_map: dict[int, str] = {}
    for m in _LLC_CPU_LINE_RE.finditer(out):
        name = m.group(1).lower()
        num = int(m.group(2))
        suffix = m.group(3)
        exact.add(name)
        if not suffix:
            base_map[num] = name
    res = (frozenset(exact), tuple(sorted(base_map.items())))
    if exact:
        _LLC_SUPPORTED_SM_CACHE[fp] = res
    return res


def _resolve_nvptx_arch(arch: str, *, llc_exe: str | None = None, warn: bool = True) -> str:
    """Validate SM architecture (`sm_50+`) and downgrade unknown future SMs to highest `llc`-supported target."""
    norm = arch.strip().lower()
    m = _SM_ARCH_RE.match(norm)
    if not m:
        raise ValueError(
            f"RTLJ_CUDA_UNSUPPORTED_ARCH: invalid NVIDIA SM architecture {arch!r} "
            "(expected e.g. 'sm_75', 'sm_86', 'sm_89')."
        )
    sm_num = int(m.group(1))
    if sm_num < MIN_SUPPORTED_SM:
        raise ValueError(
            f"RTLJ_CUDA_UNSUPPORTED_ARCH: GPU architecture {norm!r} is below the minimum supported "
            f"Maxwell architecture 'sm_{MIN_SUPPORTED_SM}' (bitsliced lop3.b32 / PTX 6.0+ requires sm_50+). "
            "Use a Maxwell (GTX 900) or newer NVIDIA GPU, or run with backend='cpu'."
        )
    if llc_exe:
        exact_set, base_sms = _query_llc_supported_sms(llc_exe)
        if exact_set and norm not in exact_set:
            compat = [(num, name) for num, name in base_sms if MIN_SUPPORTED_SM <= num <= sm_num]
            if compat:
                fallback = compat[-1][1]
                if warn:
                    warnings.warn(
                        f"LLVM llc ({llc_exe}) does not recognize target '{norm}'; "
                        f"falling back to forward-compatible PTX target '{fallback}'.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return fallback
            raise ValueError(
                f"RTLJ_CUDA_UNSUPPORTED_ARCH: LLVM llc ({llc_exe}) does not support '{norm}' "
                f"or any compatible sm_{MIN_SUPPORTED_SM}+ fallback."
            )
    return norm


def _nvptx_min_ptx_attr(arch: str) -> str | None:
    """Return `-mattr=+ptx60` for pre-Volta (`sm_<70`) targets to avoid LLVM 21 emitting
    PTX 6.0 `.branchtargets` / `brx.idx` jump tables inside `.version 4.x/5.0` modules."""
    m = re.match(r"\Asm_(\d+)", arch.strip().lower())
    if m and int(m.group(1)) < 70:
        return "+ptx60"
    return None


def compile_ir_to_ptx(
    ll_path: Path,
    opt_ll_path: Path,
    ptx_path: Path,
    *,
    arch: str = "sm_89",
    opt5a: bool = False,
    fast_compile: bool = False,
    opt_bin: str | None = None,
    llc_bin: str | None = None,
    allow_bitsliced_lop3: bool = False,
    deadline: float | None = None,
) -> tuple[Path, Path]:
    """Run LLVM opt (-O3 default, -O2 when fast_compile=True), mandatory structured GPU audit,
    and llc -march=nvptx64 (-O3 default, -O1 when fast_compile=True), with isolated content-addressed cache.
    """
    opt_exe = opt_bin or find_tool("opt")
    llc_exe = llc_bin or find_tool("llc")
    if not opt_exe:
        raise FileNotFoundError("LLVM 'opt' not found in PATH or managed toolchain")
    if not llc_exe:
        raise FileNotFoundError("LLVM 'llc' not found in PATH or managed toolchain")

    check_llvm_toolchain_versions(opt_bin=opt_exe, llc_bin=llc_exe, required=("opt", "llc"))
    arch = _resolve_nvptx_arch(arch, llc_exe=llc_exe)

    opt_flag = "-O2" if fast_compile else "-O3"
    llc_opt_flag = "-O1" if fast_compile else "-O3"
    ptx_attr = _nvptx_min_ptx_attr(arch)

    cache_root = _get_cache_dir()
    cache_ptx: Path | None = None
    cache_opt: Path | None = None
    attr_tag = f":mattr={ptx_attr}" if ptx_attr else ""
    audit_tag = f"gpu_audit={_GPU_AUDIT_VERSION}:lop3={int(allow_bitsliced_lop3)}:fast={int(bool(fast_compile))}{attr_tag}"
    if cache_root is not None:
        ll_bytes = ll_path.read_bytes()
        key = hashlib.sha256(
            ll_bytes
            + f"|{arch}|opt5a={int(opt5a)}|{audit_tag}|{_tool_fingerprint(opt_exe)}|{_tool_fingerprint(llc_exe)}".encode("utf-8")
        ).hexdigest()[:24]
        ptx_cache_dir = cache_root / "ptx"
        cache_ptx = ptx_cache_dir / f"{key}.ptx"
        cache_opt = ptx_cache_dir / f"{key}.opt.ll"
        if cache_ptx.is_file() and cache_opt.is_file():
            shutil.copy2(cache_opt, opt_ll_path)
            shutil.copy2(cache_ptx, ptx_path)
            return opt_ll_path, ptx_path

    from rtljet.compiler.subprocess_util import run_with_deadline

    proc_opt = run_with_deadline(
        [opt_exe, opt_flag, "-S", str(ll_path), "-o", str(opt_ll_path)],
        deadline=deadline,
        label=f"opt {opt_flag}",
    )
    if proc_opt.returncode != 0:
        raise RuntimeError(f"LLVM opt {opt_flag} failed:\n{proc_opt.stderr or proc_opt.stdout}")

    audit_gpu_opt_ir(opt_ll_path.read_text(encoding="utf-8"), allow_bitsliced_lop3=allow_bitsliced_lop3)

    llc_cmd = [llc_exe, "-march=nvptx64", f"-mcpu={arch}"]
    if ptx_attr:
        llc_cmd.append(f"-mattr={ptx_attr}")
    llc_cmd.append(llc_opt_flag)
    if opt5a:
        llc_cmd.extend(["-pre-RA-sched=fast", "-disable-machine-cse"])
    llc_cmd.extend([str(opt_ll_path), "-o", str(ptx_path)])

    proc_llc = run_with_deadline(llc_cmd, deadline=deadline, label=f"llc {llc_opt_flag}")
    if proc_llc.returncode != 0:
        raise RuntimeError(f"LLVM llc (nvptx64, {arch}) failed:\n{proc_llc.stderr or proc_llc.stdout}")

    if cache_ptx is not None and cache_opt is not None:
        try:
            _atomic_copy(opt_ll_path, cache_opt)
            _atomic_copy(ptx_path, cache_ptx)
        except OSError:
            pass

    return opt_ll_path, ptx_path


def assemble_ptx_to_cubin(
    ptx_path: Path,
    cubin_path: Path,
    *,
    arch: str = "sm_89",
    ptxas_bin: str | None = None,
) -> Path:
    """Assemble PTX into a native CUBIN using ptxas (with content-addressed cache)."""
    ptxas_exe = ptxas_bin or find_tool("ptxas")
    if not ptxas_exe:
        raise FileNotFoundError("CUDA 'ptxas' not found in PATH or managed toolchain")

    cache_root = _get_cache_dir()
    cache_cubin: Path | None = None
    if cache_root is not None:
        key = hashlib.sha256(
            ptx_path.read_bytes() + f"|{arch}|{_tool_fingerprint(ptxas_exe)}".encode("utf-8")
        ).hexdigest()[:24]
        cache_cubin = cache_root / "cubin" / f"{key}.cubin"
        if cache_cubin.is_file():
            shutil.copy2(cache_cubin, cubin_path)
            return cubin_path

    proc = subprocess.run(
        [ptxas_exe, f"-arch={arch}", "-O3", str(ptx_path), "-o", str(cubin_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ptxas ({arch}) failed:\n{proc.stderr or proc.stdout}")

    if cache_cubin is not None:
        try:
            _atomic_copy(cubin_path, cache_cubin)
        except OSError:
            pass
    return cubin_path


def compile_design(
    sources: str | Path | Sequence[str | Path] = (),
    *,
    top: str | None = None,
    out_dir: str | Path = "build",
    mode: str = "auto",
    arch: str = "auto",
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    params: Mapping[str, int | str] | None = None,
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    frontend: str = "auto",
    synthesis_define: bool = True,
    ignore_assertions: bool = False,
    clock_port: str | None = None,
    clocks: Mapping[str, int | tuple[int, int]] | None = None,
    clock_aliases: Mapping[str, str] | None = None,
    reset_port: str | None = None,
    reset_aliases: Mapping[str, str] | None = None,
    reset_active_low: bool | None = None,
    reset_cycles: int = 2,
    enable_pack: bool = True,
    enable_shmem: bool = True,
    opt5a: bool = True,
    smem_dff_slots: int | None = None,
    kway: int | None = None,
    block_size: int | None = None,
    emit_cubin: bool = False,
    input_constraints: Mapping[str, InputConstraint] | None = None,
    mid_reset_prob: float = 0.0,
    random_init: bool = False,
) -> CompileArtifacts:
    """Compile Verilog/SV sources (or filelists / pre-synthesized Yosys JSON) to NVPTX64 PTX/CUBIN."""
    if isinstance(reset_cycles, bool) or not isinstance(reset_cycles, int) or not (0 <= reset_cycles <= 0x7FFFFFFF):
        raise ValueError(
            f"RTLJ_COMPILE_INVALID_ARG: reset_cycles must be an integer in [0, 2147483647], got {reset_cycles!r}"
        )
    if block_size is not None and (
        isinstance(block_size, bool) or not isinstance(block_size, int) or not (1 <= block_size <= 1024)
    ):
        raise ValueError(
            f"RTLJ_COMPILE_INVALID_ARG: block_size must be an integer in [1, 1024], got {block_size!r}"
        )
    fl_spec = resolve_design_inputs(
        sources,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        include_dirs=include_dirs,
        defines=defines,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        allow_empty=False,
    )
    src_paths = list(fl_spec.sources)
    eff_incdirs = list(fl_spec.include_dirs)
    eff_defines = list(fl_spec.defines)
    eff_libdirs = list(fl_spec.lib_dirs)
    eff_libexts = list(fl_spec.lib_exts)
    eff_params = dict(normalize_param_overrides(params))

    validate_frontend_name(frontend)
    if arch == "auto":
        gpu = detect_gpu()
        arch = gpu.arch if gpu else "sm_89"
    arch = _resolve_nvptx_arch(arch, llc_exe=find_tool("llc"))

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    norm_clocks = normalize_clocks(clocks)
    is_json_input = len(src_paths) == 1 and src_paths[0].suffix.lower() == ".json"
    reqs = requested_features(
        random_init=bool(random_init),
        input_constraints=bool(input_constraints),
        mid_reset_prob=mid_reset_prob,
        multi_clock=bool(norm_clocks),
    )

    stage_dir = out_root / f".staging_{os.getpid()}_{secrets.token_hex(6)}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    synth_res: SynthesisResult | None = None
    try:
        if is_json_input:
            netlist_json_final = src_paths[0].resolve()
            stage_netlist_json: Path | None = None
            netlist: Netlist = load_yosys_json(
                netlist_json_final,
                top=top,
                clocks=norm_clocks or None,
                clock_aliases=clock_aliases,
                reset_aliases=reset_aliases,
            )
            resolved_top = validate_top_identifier(netlist.module_name)
            nl_stats = netlist.stats()
            if mode == "auto":
                if nl_stats.is_bitsliced_netlist:
                    if not supports_features("bitsliced", reqs):
                        validate_backend_features("bitsliced", reqs)
                    chosen_mode = "bitsliced"
                elif nl_stats.recommended_mode == "warp-kway" and supports_features("warp-kway", reqs):
                    chosen_mode = "warp-kway"
                else:
                    chosen_mode = "word"
            else:
                chosen_mode = mode
        else:
            if not top:
                raise ValueError("--top <module> is required when compiling Verilog/SystemVerilog sources")
            resolved_top = validate_top_identifier(top)
            if mode == "auto":
                probe_res = synthesize_design(
                    src_paths,
                    resolved_top,
                    stage_dir,
                    mode="word",
                    include_dirs=eff_incdirs,
                    defines=eff_defines,
                    lib_dirs=eff_libdirs,
                    lib_exts=eff_libexts,
                    params=eff_params or None,
                    frontend=frontend,
                    synthesis_define=synthesis_define,
                    ignore_assertions=ignore_assertions,
                    delete_print=True,
                )
                probe_nl = load_yosys_json(
                    probe_res.netlist_path,
                    top=resolved_top,
                    clocks=norm_clocks or None,
                    clock_aliases=clock_aliases,
                    reset_aliases=reset_aliases,
                )
                chosen_mode = probe_nl.stats().recommended_mode
                if not supports_features(chosen_mode, reqs):
                    chosen_mode = "word"
                if chosen_mode == "bitsliced":
                    synth_res = synthesize_design(
                        src_paths,
                        resolved_top,
                        stage_dir,
                        mode="bitsliced",
                        include_dirs=eff_incdirs,
                        defines=eff_defines,
                        lib_dirs=eff_libdirs,
                        lib_exts=eff_libexts,
                        params=eff_params or None,
                        frontend=frontend,
                        synthesis_define=synthesis_define,
                        ignore_assertions=ignore_assertions,
                        delete_print=True,
                    )
                    netlist = load_yosys_json(
                        synth_res.netlist_path, top=resolved_top, clock_aliases=clock_aliases, reset_aliases=reset_aliases
                    )
                else:
                    synth_res = probe_res
                    netlist = probe_nl
            else:
                chosen_mode = mode
                validate_backend_features(chosen_mode, reqs)
                synth_mode = "bitsliced" if chosen_mode == "bitsliced" else "word"
                synth_res = synthesize_design(
                    src_paths,
                    resolved_top,
                    stage_dir,
                    mode=synth_mode,
                    include_dirs=eff_incdirs,
                    defines=eff_defines,
                    lib_dirs=eff_libdirs,
                    lib_exts=eff_libexts,
                    params=eff_params or None,
                    frontend=frontend,
                    synthesis_define=synthesis_define,
                    ignore_assertions=ignore_assertions,
                    delete_print=True,
                )
                netlist = load_yosys_json(
                    synth_res.netlist_path,
                    top=resolved_top,
                    clocks=norm_clocks or None,
                    clock_aliases=clock_aliases,
                    reset_aliases=reset_aliases,
                )
            stage_netlist_json = synth_res.netlist_path
            netlist_json_final = out_root / f"{resolved_top}.{chosen_mode}.json"

        kway_meta: dict[str, int] = {}
        resolved_bs = block_size if block_size is not None else 128
        validate_backend_features(chosen_mode, reqs)
        if chosen_mode == "bitsliced":
            emit: EmitResult = emit_bitsliced_ir(
                netlist,
                clock_port=clock_port,
                reset_port=reset_port,
                reset_active_low=reset_active_low,
                reset_cycles=reset_cycles,
                random_init=random_init,
            )
        elif chosen_mode == "word":
            emit = emit_word_ir(
                netlist,
                enable_pack=enable_pack,
                enable_shmem=enable_shmem,
                opt5a=opt5a,
                smem_dff_slots=smem_dff_slots,
                block_size=resolved_bs,
                clock_port=clock_port,
                reset_port=reset_port,
                reset_active_low=reset_active_low,
                reset_cycles=reset_cycles,
                input_constraints=input_constraints,
                mid_reset_prob=mid_reset_prob,
                random_init=random_init,
            )
        elif chosen_mode == "warp-kway":
            nl_ff = netlist.stats().ff_bits
            resolved_k = kway if kway is not None else (2 if nl_ff <= 5000 else 4)
            try:
                emit, kway_meta = emit_warp_kway_ir(
                    netlist,
                    k=resolved_k,
                    block_size=block_size,
                    clock_port=clock_port,
                    reset_port=reset_port,
                    reset_active_low=reset_active_low,
                    reset_cycles=reset_cycles,
                )
                resolved_bs = kway_meta["block_size"]
            except ValueError:
                if mode != "auto":
                    raise
                chosen_mode = "word"
                if not is_json_input:
                    netlist_json_final = out_root / f"{resolved_top}.{chosen_mode}.json"
                emit = emit_word_ir(
                    netlist,
                    enable_pack=enable_pack,
                    enable_shmem=enable_shmem,
                    opt5a=opt5a,
                    smem_dff_slots=smem_dff_slots,
                    block_size=resolved_bs,
                    clock_port=clock_port,
                    reset_port=reset_port,
                    reset_active_low=reset_active_low,
                    reset_cycles=reset_cycles,
                )
        else:
            raise ValueError(f"Unsupported backend mode: {chosen_mode!r}")

        # Build all intermediate artifacts inside staging dir, then atomically replace final paths
        stage_ll = stage_dir / f"{resolved_top}.{chosen_mode}.ll"
        stage_opt_ll = stage_dir / f"{resolved_top}.{chosen_mode}_O3.ll"
        stage_ptx = stage_dir / f"{resolved_top}.{chosen_mode}_{arch}.ptx"
        stage_ll.write_text(emit.llvm_ir, encoding="utf-8")

        use_opt5a_llc = opt5a and chosen_mode in ("word", "warp-kway")
        compile_ir_to_ptx(
            stage_ll,
            stage_opt_ll,
            stage_ptx,
            arch=arch,
            opt5a=use_opt5a_llc,
            allow_bitsliced_lop3=(chosen_mode == "bitsliced"),
        )

        stage_cubin: Path | None = None
        cubin_path: Path | None = None
        if emit_cubin:
            stage_cubin = stage_dir / f"{resolved_top}.{chosen_mode}_{arch}.cubin"
            cubin_path = out_root / f"{resolved_top}.{chosen_mode}_{arch}.cubin"
            assemble_ptx_to_cubin(stage_ptx, stage_cubin, arch=arch)

        ll_path = out_root / f"{resolved_top}.{chosen_mode}.ll"
        opt_ll_path = out_root / f"{resolved_top}.{chosen_mode}_O3.ll"
        ptx_path = out_root / f"{resolved_top}.{chosen_mode}_{arch}.ptx"

        stream_matrix = StreamMatrix()
        c_map = input_constraints or {}
        clk_ports = netlist.all_clock_port_names(emit.clock_port)
        rst_ports = netlist.all_reset_port_names(emit.reset_port)
        chunk_cursor = 0
        for p_idx, p in enumerate(sorted(netlist.input_ports, key=lambda x: x.name)):
            if p.name in clk_ports or p.name in rst_ports:
                continue
            wpc = max(1, (p.width + 31) // 32)
            if p.name in c_map:
                skey = (0xC0570000 + p_idx * 31337) & 0xFFFFFFFF
                stream_matrix.register("constrained_input", p.name, skey, words_per_cycle=wpc)
            else:
                stream_matrix.register("input_port", p.name, chunk_cursor, words_per_cycle=wpc)
                chunk_cursor += wpc
        if mid_reset_prob > 0.0:
            from rtljet.compiler.stimulus import MID_RESET_STREAM_KEY

            stream_matrix.register("mid_reset", emit.reset_port or "reset", MID_RESET_STREAM_KEY, words_per_cycle=1)
        if random_init:
            from rtljet.compiler.stimulus import RAND_INIT_C0

            stream_matrix.register("random_init", "unreset_dffs", RAND_INIT_C0, words_per_cycle=1)

        unreset_manifest: list[dict] = []
        if random_init:
            unreset_manifest, _ = netlist.unreset_dff_plan()

        if is_json_input:
            fe_requested = "prebuilt_json"
            fe_used = "prebuilt_json"
            eff_recipe_dict: dict[str, Any] | None = None
            source_hashes = compute_source_hashes(src_paths, include_dirs=())
            provenance_block: dict[str, Any] = {
                "frontend_requested": "prebuilt_json",
                "sources": [str(p.resolve()) for p in src_paths],
                "include_dirs": [str(d.resolve()) for d in eff_incdirs],
                "lib_dirs": [str(d.resolve()) for d in eff_libdirs],
                "lib_exts": list(eff_libexts),
                "filelists": [],
                "filelist_hashes": {},
                "filelist_digest": "",
            }
        else:
            assert synth_res is not None
            fe_requested = frontend
            fe_used = synth_res.recipe.frontend_used
            eff_recipe_dict = synth_res.recipe.to_dict()
            resolved_dep_paths = [d["path"] for d in synth_res.recipe.resolved_deps]
            source_hashes = compute_source_hashes(
                src_paths, include_dirs=eff_incdirs, resolved_deps=resolved_dep_paths
            )
            provenance_block = {
                "frontend_requested": fe_requested,
                "sources": [str(p.resolve()) for p in src_paths],
                "include_dirs": [str(d.resolve()) for d in eff_incdirs],
                "lib_dirs": [str(d.resolve()) for d in eff_libdirs],
                "lib_exts": list(eff_libexts),
                "filelists": [str(f) for f in fl_spec.filelist_paths],
                "filelist_hashes": dict(fl_spec.filelist_hashes),
                "filelist_digest": fl_spec.resolved_digest if fl_spec.filelist_paths else "",
            }

        mem_init_path: Path | None = None
        stage_mem_init: Path | None = None
        mem_init_sha256 = ""
        if emit.mem_init_bytes > 0:
            mem_init_sha256 = hashlib.sha256(emit.mem_init_blob).hexdigest()
            mem_init_path = out_root / f"{resolved_top}.{chosen_mode}.mem_init.bin"
            stage_mem_init = stage_dir / f"{resolved_top}.{chosen_mode}.mem_init.bin"
            stage_mem_init.write_bytes(emit.mem_init_blob)

        stats_dict = {
            "module": resolved_top,
            "mode": emit.mode,
            "arch": arch,
            "kernel_name": emit.kernel_name,
            "comb_cells": emit.comb_cells,
            "dff_cells": emit.dff_cells,
            "ff_bits": emit.ff_bits,
            "lop3_count": emit.lop3_count,
            "pack_words": emit.pack_words,
            "uniform_pack_words": emit.uniform_pack_words,
            "mem_cells": emit.mem_cells,
            "shmem_bytes": emit.shmem_bytes,
            "gmem_mem_bytes_per_inst": emit.gmem_mem_bytes_per_inst,
            "mem_placements": list(emit.mem_placements),
            "mem_init_bytes": emit.mem_init_bytes,
            "mem_init_file": str(mem_init_path) if mem_init_path is not None else None,
            "mem_init_sha256": mem_init_sha256,
            "block_size": resolved_bs,
            "kway": kway_meta.get("kway", 1),
            "cut_words": kway_meta.get("cut_words", 0),
            "clock_port": emit.clock_port,
            "clocks": {k: [d, ph] for k, (d, ph) in sorted(emit.clocks.items())},
            "clock_aliases": dict(emit.clock_aliases),
            "reset_port": emit.reset_port,
            "reset_aliases": dict(emit.reset_aliases),
            "reset_active_low": emit.reset_active_low,
            "reset_cycles": reset_cycles,
            "mid_reset_prob": float(mid_reset_prob),
            "input_constraints": {k: v.to_dict() for k, v in (input_constraints or {}).items()},
            "random_init": bool(random_init),
            "unreset_dffs": unreset_manifest,
            "frontend_requested": fe_requested,
            "frontend_used": fe_used,
            "ignore_assertions": bool(ignore_assertions) if not is_json_input else False,
            "sources": provenance_block["sources"],
            "include_dirs": provenance_block["include_dirs"],
            "lib_dirs": provenance_block["lib_dirs"],
            "lib_exts": provenance_block["lib_exts"],
            "defines": eff_defines,
            **({"params": eff_params} if eff_params else {}),
            "filelists": provenance_block["filelists"],
            "filelist_hashes": provenance_block["filelist_hashes"],
            "filelist_digest": provenance_block["filelist_digest"],
            "inputs": [
                {"name": p.name, "width": p.width, "signed": p.signed}
                for p in sorted(netlist.input_ports, key=lambda x: x.name)
            ],
            "outputs": [
                {"name": p.name, "width": p.width, "signed": p.signed}
                for p in sorted(netlist.output_ports, key=lambda x: x.name)
            ],
            "stream_matrix": stream_matrix.to_manifest_list(),
        }

        manifest_path = out_root / f"{resolved_top}.{chosen_mode}.manifest.json"
        stage_manifest = stage_dir / f"{resolved_top}.{chosen_mode}.manifest.json"
        manifest_payload = {
            **stats_dict,
            "source_hashes": source_hashes,
            "effective_recipe": eff_recipe_dict,
            "provenance": provenance_block,
            "artifacts": {
                "netlist_json": str(netlist_json_final),
                "llvm_ir": str(ll_path),
                "llvm_opt_ir": str(opt_ll_path),
                "ptx": str(ptx_path),
                "cubin": str(cubin_path) if cubin_path else None,
            },
        }
        stage_manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

        # Atomically replace all conventional outputs ONLY after the entire pipeline succeeded
        if stage_netlist_json is not None:
            os.replace(stage_netlist_json, netlist_json_final)
        os.replace(stage_ll, ll_path)
        os.replace(stage_opt_ll, opt_ll_path)
        os.replace(stage_ptx, ptx_path)
        if stage_cubin is not None and cubin_path is not None:
            os.replace(stage_cubin, cubin_path)
        if stage_mem_init is not None and mem_init_path is not None:
            os.replace(stage_mem_init, mem_init_path)
        os.replace(stage_manifest, manifest_path)

        return CompileArtifacts(
            top=resolved_top,
            mode=emit.mode,
            arch=arch,
            kernel_name=emit.kernel_name,
            netlist_json=netlist_json_final,
            llvm_ir=ll_path,
            llvm_opt_ir=opt_ll_path,
            ptx=ptx_path,
            cubin=cubin_path,
            manifest=manifest_path,
            stats=stats_dict,
        )
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
