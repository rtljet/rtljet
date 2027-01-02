"""Backend-independent, static, bounded VerificationIR for RTLJet Verify (M6)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping, Sequence

from rtljet.compiler.capabilities import requested_features, supports_features
from rtljet.compiler.nvptx import check_llvm_toolchain_versions, strip_llvm_module_headers
from rtljet.compiler.stimulus import InputConstraint
from rtljet.toolchain import find_tool
from rtljet.verify.expr import Expr, parse_expr

MAX_ORDERED_DEPTH = 16
MAX_FIXED_LATENCY = 16


# === Static Samplers & Sequence Generators ===


@dataclass(frozen=True)
class Sampler:
    """Base class for compile-time static samplers (zero runtime solver)."""


@dataclass(frozen=True)
class FullRandom(Sampler):
    """Uniform random across all bits of the target width."""


@dataclass(frozen=True)
class Range(Sampler):
    """Uniform integer in inclusive range [lo, hi]."""

    lo: int
    hi: int

    def __post_init__(self) -> None:
        if isinstance(self.lo, bool) or isinstance(self.hi, bool):
            raise ValueError("Range bounds must be integers")
        if self.lo < 0 or self.hi < self.lo:
            raise ValueError(f"Invalid Range(lo={self.lo}, hi={self.hi}); expected 0 <= lo <= hi")


@dataclass(frozen=True)
class Mask(Sampler):
    """Random value masked with (rand & mask) | fixed_ones."""

    mask: int
    fixed_ones: int = 0

    def __post_init__(self) -> None:
        if self.mask < 0 or self.fixed_ones < 0:
            raise ValueError("Mask values must be >= 0")


@dataclass(frozen=True)
class Weighted(Sampler):
    """Weighted discrete value distribution: sequence of (value, weight)."""

    entries: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.entries:
            raise ValueError("Weighted sampler must have at least one (value, weight) entry")
        total = 0
        for val, wt in self.entries:
            if isinstance(val, bool) or isinstance(wt, bool) or val < 0 or wt <= 0:
                raise ValueError(f"Invalid Weighted entry ({val!r}, {wt!r}); value >= 0 and weight > 0 required")
            total += wt
        if total <= 0:
            raise ValueError("Weighted sampler total weight must be > 0")


@dataclass(frozen=True)
class RandomWords:
    """Pull-based bounded frame/word stream descriptor."""

    count: int
    width: int
    last_index: int | None = None
    sampler: Sampler = field(default_factory=FullRandom)
    stream: str = "default"

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or self.count <= 0:
            raise ValueError(f"RandomWords.count must be > 0, got {self.count!r}")
        if isinstance(self.width, bool) or self.width <= 0:
            raise ValueError(f"RandomWords.width must be > 0, got {self.width!r}")
        if self.last_index is not None and not (0 <= self.last_index < self.count):
            raise ValueError(f"RandomWords.last_index={self.last_index} out of [0, {self.count - 1}]")


@dataclass(frozen=True)
class RandomBits:
    """Pull-based bounded 1-bit stream descriptor."""

    count: int
    stream: str = "default"

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or self.count <= 0:
            raise ValueError(f"RandomBits.count must be > 0, got {self.count!r}")


# === Driver IR ===


@dataclass(frozen=True)
class StreamDriverIR:
    """Stateful valid/ready handshake driver with automatic stall data-holding and sideband."""

    name: str
    port: str
    width: int
    count: int
    last_index: int
    stream_id: int
    valid_port: str | None = None
    ready_port: str | None = None
    sideband: tuple[tuple[str, str], ...] = ()  # ((port_name, "last" | "first" | "index"), ...)
    bubble_prob: float = 0.0
    sampler: Sampler = field(default_factory=FullRandom)

    def __post_init__(self) -> None:
        if not (0.0 <= self.bubble_prob < 1.0):
            raise ValueError(f"bubble_prob must be in [0.0, 1.0), got {self.bubble_prob!r}")
        for _, kind in self.sideband:
            if kind not in ("last", "first", "index"):
                raise ValueError(f"Unsupported sideband kind {kind!r}; expected 'last', 'first', or 'index'")


@dataclass(frozen=True)
class ReadyDriverIR:
    """Stochastic backpressure driver for a 1-bit ready port."""

    port: str
    prob: float
    stream_id: int

    def __post_init__(self) -> None:
        if not (0.0 <= self.prob <= 1.0):
            raise ValueError(f"drive_ready prob must be in [0.0, 1.0], got {self.prob!r}")


@dataclass(frozen=True)
class ConstDriverIR:
    """Constant value driver for an input port."""

    port: str
    value: int

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or self.value < 0:
            raise ValueError(f"ConstDriverIR value must be >= 0, got {self.value!r}")



# === Stateful Bare-Metal Reference Model & Audit ===

_FORBIDDEN_CALLS = frozenset({
    "malloc", "calloc", "realloc", "free", "_Znwm", "_Znam", "_ZdlPv", "_ZdaPv",
    "sin", "sinf", "cos", "cosf", "tan", "tanf", "exp", "expf", "log", "logf",
    "pow", "powf", "sqrt", "sqrtf", "floor", "ceil", "round",
    "printf", "fprintf", "sprintf", "snprintf", "puts", "putchar", "exit", "abort",
})

_SAFE_LLVM_INTRINSICS = (
    "llvm.fshl.", "llvm.fshr.", "llvm.bswap.", "llvm.bitreverse.",
    "llvm.ctpop.", "llvm.ctlz.", "llvm.cttz.", "llvm.smax.", "llvm.smin.",
    "llvm.umax.", "llvm.umin.", "llvm.abs.", "llvm.uadd.", "llvm.usub.",
    "llvm.sadd.", "llvm.ssub.", "llvm.umul.", "llvm.smul.",
    "llvm.memcpy.", "llvm.memmove.", "llvm.memset.", "llvm.lifetime.",
    "llvm.assume", "llvm.expect.",
)

_DEFINE_HDR_RE = re.compile(
    r"^\s*define\s+(?:(?:[a-zA-Z0-9_.\-]+(?:\([^)]*\))?)\s+)*?(void|i\d+)\s+@([a-zA-Z0-9_.$]+)\s*\(",
    re.MULTILINE,
)
_DECLARE_RE = re.compile(r"\bdeclare\b[^@\n]*?(?:\n[^@\n]*?)?@([a-zA-Z0-9_.$]+)\s*\(", re.MULTILINE)
_GLOBAL_RE = re.compile(r'^\s*@(?:"([^"]*)"|([a-zA-Z0-9_.\-$]+))\s*=\s*([^\n]+)', re.MULTILINE)
_CALL_RE = re.compile(r"\bcall\b[^@\n]*?(?:\n[^@\n]*?)?@([a-zA-Z0-9_.$]+)\s*\(", re.MULTILINE)


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int]:
    """Given index of '(' in text, return (inner_text, close_idx) handling nested parens."""
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
    raise ValueError("Unbalanced parentheses in LLVM IR function signature")


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


@dataclass(frozen=True)
class ParsedFuncSig:
    name: str
    ret_type: str  # "void" | "i<N>"
    param_types: tuple[str, ...]  # ("ptr", "i64", "i1", ...)
    param_names: tuple[str | None, ...] = ()


def _strip_ir_line_comment(line: str) -> str:
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
        elif ch == '"':
            in_str = not in_str
        elif ch == ";" and not in_str:
            return line[:idx]
    return line


def _strip_ir_comments(ir_text: str) -> str:
    return "\n".join(_strip_ir_line_comment(line) for line in ir_text.splitlines())


def audit_and_parse_ref_llvm(ir_text: str, entry: str, reset_entry: str | None = None) -> tuple[str, ParsedFuncSig, ParsedFuncSig | None]:
    """Audit bare-metal LLVM IR (no heap, no libm, no mutable globals) and parse signatures."""
    cleaned = strip_llvm_module_headers(ir_text)
    no_comments = _strip_ir_comments(cleaned)

    # 1. Reject mutable globals (allow constant globals / LUTs)
    for m in _GLOBAL_RE.finditer(no_comments):
        gname = m.group(1) or m.group(2)
        rhs = m.group(3)
        rhs_toks = rhs.split()
        if "global" in rhs_toks and "constant" not in rhs_toks:
            raise ValueError(
                f"RefModel forbids mutable global state '@{gname}' in GPU kernel; "
                "pass state via 'ptr %state' parameter instead."
            )

    # 2. Reject external non-whitelisted declarations (libm, libc, heap, math intrinsics)
    for m in _DECLARE_RE.finditer(no_comments):
        fname = m.group(1)
        if not fname.startswith(_SAFE_LLVM_INTRINSICS):
            raise ValueError(
                f"RefModel forbids external function declaration '@{fname}' "
                "(no heap allocation, libc, or libm allowed in bare-metal GPU kernels)."
            )

    # 3. Reject calls to forbidden functions or non-whitelisted llvm math intrinsics
    for m in _CALL_RE.finditer(no_comments):
        fname = m.group(1)
        if fname in _FORBIDDEN_CALLS or (fname.startswith("llvm.") and not fname.startswith(_SAFE_LLVM_INTRINSICS)):
            raise ValueError(f"RefModel forbids call to '@{fname}' in bare-metal GPU kernel.")

    # 4. Parse all defined functions (handling nested attribute parens like captures(none))
    funcs: dict[str, ParsedFuncSig] = {}
    for m in _DEFINE_HDR_RE.finditer(no_comments):
        ret_ty = m.group(1)
        fname = m.group(2)
        raw_params, _ = _extract_balanced_parens(no_comments, m.end() - 1)
        raw_params = raw_params.strip()
        ptypes: list[str] = []
        pnames: list[str | None] = []
        if raw_params:
            for p in _split_top_level_commas(raw_params):
                toks = p.split()
                if not toks:
                    continue
                ty = toks[0]
                if ty != "ptr" and not re.fullmatch(r"i\d+", ty):
                    raise ValueError(
                        f"RefModel function '@{fname}' has unsupported parameter type {ty!r}; "
                        "only 'ptr' and integer 'i<W>' types are supported."
                    )
                ptypes.append(ty)
                pname = toks[-1][1:] if toks[-1].startswith("%") else None
                pnames.append(pname)
        funcs[fname] = ParsedFuncSig(name=fname, ret_type=ret_ty, param_types=tuple(ptypes), param_names=tuple(pnames))

    if entry not in funcs:
        raise ValueError(f"RefModel entry function '@{entry}' not found in LLVM IR")
    entry_sig = funcs[entry]

    reset_sig: ParsedFuncSig | None = None
    if reset_entry is not None:
        if reset_entry not in funcs:
            raise ValueError(f"RefModel reset function '@{reset_entry}' not found in LLVM IR")
        reset_sig = funcs[reset_entry]
        if reset_sig.ret_type != "void" or reset_sig.param_types != ("ptr",):
            raise ValueError(
                f"RefModel reset function '@{reset_entry}' must have signature 'void (ptr)', "
                f"got '{reset_sig.ret_type} ({', '.join(reset_sig.param_types)})'"
            )

    return cleaned, entry_sig, reset_sig


def _load_ref_model_text(source: str | Path | None, llvm_ir: str | None) -> str:
    if llvm_ir is not None:
        return llvm_ir
    if source is None:
        raise ValueError("RefModel requires either 'source' path or 'llvm_ir' text")
    p = Path(source)
    if not p.is_file():
        raise FileNotFoundError(f"RefModel file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("llvm_ir"), str):
            return data["llvm_ir"]
        raise ValueError(
            f"RefModel JSON '{p}' does not contain a pre-compiled 'llvm_ir' string; "
            "pass a .ll file, inline llvm_ir=..., or JSON with 'llvm_ir'."
        )
    return text


@dataclass(frozen=True)
class RefModel:
    """Stateful or combinational bare-metal LLVM IR reference model fused into the GPU kernel.

    Accepts standard bare-metal LLVM IR (`.ll` file or inline `llvm_ir` string) produced by
    C/Clang (`RefModel.from_c(...)`), Rust, or any frontend emitting bare-metal LLVM IR.
    """

    source: str | Path | None = None
    entry: str = "step"
    reset_entry: str | None = None
    state_bytes: int = 0
    step_on: str | Expr | None = None
    inputs: Mapping[str, str] = field(default_factory=dict)  # {model_arg_name: dut_port_name}
    outputs: Mapping[str, str] = field(default_factory=dict)  # {model_out_name: dut_port_name}
    llvm_ir: str | None = None
    input_signed: Mapping[str, bool] | None = None  # optional explicit {dut_port_name: is_signed}
    output_signed: Mapping[str, bool] | None = None  # optional explicit {dut_port_name: is_signed}
    c_source: str | None = None
    c_flags: tuple[str, ...] = ()
    clang_bin: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.state_bytes, bool) or self.state_bytes < 0:
            raise ValueError(f"RefModel.state_bytes must be >= 0, got {self.state_bytes!r}")
        if not self.outputs:
            raise ValueError("RefModel.outputs must map at least one output port")
        if self.reset_entry is not None and self.state_bytes <= 0:
            raise ValueError("RefModel with reset_entry requires state_bytes > 0")

    @classmethod
    def from_c(
        cls,
        source_or_code: str | Path,
        *,
        entry: str = "step",
        reset_entry: str | None = None,
        state_bytes: int = 0,
        step_on: str | Expr | None = None,
        inputs: Mapping[str, str] = (),  # type: ignore[assignment]
        outputs: Mapping[str, str] = (),  # type: ignore[assignment]
        input_signed: Mapping[str, bool] | None = None,
        output_signed: Mapping[str, bool] | None = None,
        clang_bin: str | None = None,
        extra_flags: Sequence[str] = (),
    ) -> RefModel:
        """Compile a freestanding C file or inline C snippet to bare-metal NVPTX64 LLVM IR via clang."""
        clang = clang_bin or find_tool("clang")
        if not clang:
            raise FileNotFoundError(
                "clang not found in PATH or managed toolchain; install clang or pass pre-compiled bare-metal LLVM IR (.ll)"
            )
        with tempfile.TemporaryDirectory(prefix="rtljet_refc_") as td:
            td_p = Path(td)
            is_existing_file = False
            cand: Path | None = None
            if isinstance(source_or_code, Path):
                cand = source_or_code
                is_existing_file = cand.is_file()
            elif "\n" not in source_or_code:
                try:
                    cand = Path(source_or_code)
                    is_existing_file = cand.is_file()
                except OSError:
                    cand = None
                    is_existing_file = False
            if is_existing_file and cand is not None:
                c_path = cand.resolve()
            else:
                if isinstance(source_or_code, Path) or (
                    isinstance(source_or_code, str)
                    and "\n" not in source_or_code
                    and source_or_code.strip().endswith(".c")
                ):
                    raise FileNotFoundError(f"C reference model file not found: {source_or_code}")
                c_path = td_p / "ref_model.c"
                c_path.write_text(source_or_code, encoding="utf-8")
            ll_path = td_p / "ref_model.ll"
            cmd = [
                clang,
                "-O2",
                "-S",
                "-emit-llvm",
                "-fno-discard-value-names",
                "--target=nvptx64-nvidia-cuda",
                "-ffreestanding",
                "-fno-builtin",
                *extra_flags,
                str(c_path),
                "-o",
                str(ll_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"clang compilation of C RefModel failed:\n{proc.stderr or proc.stdout}")
            raw_ll = ll_path.read_text(encoding="utf-8")
        # Strip clang attribute groups / module metadata so the IR fuses cleanly into any NVPTX module
        cleaned_lines: list[str] = []
        for ln in raw_ll.splitlines():
            s = ln.strip()
            if s.startswith("attributes #") or s.startswith("!"):
                continue
            # Remove trailing `#0` attribute group refs and inline `!tbaa !3` metadata tags
            ln = re.sub(r"\s+#\d+(\s*\{)?$", r"\1", ln)
            ln = re.sub(r",\s*![a-zA-Z0-9_.]+\s+!\d+", "", ln)
            cleaned_lines.append(ln)
        return cls(
            llvm_ir="\n".join(cleaned_lines),
            entry=entry,
            reset_entry=reset_entry,
            state_bytes=state_bytes,
            step_on=step_on,
            inputs=dict(inputs),
            outputs=dict(outputs),
            input_signed=dict(input_signed) if input_signed is not None else None,
            output_signed=dict(output_signed) if output_signed is not None else None,
            c_source=c_path.read_text(encoding="utf-8") if is_existing_file else str(source_or_code),
            c_flags=tuple(
                [*((f"-I{c_path.parent}",) if is_existing_file else ()), *extra_flags]
            ),
            clang_bin=clang_bin,
        )

    def resolve(self) -> ResolvedRefModel:
        raw_ir = _load_ref_model_text(self.source, self.llvm_ir)
        cleaned, entry_sig, reset_sig = audit_and_parse_ref_llvm(raw_ir, self.entry, self.reset_entry)
        has_state = self.state_bytes > 0
        expected_in = len(self.inputs)
        expected_out = len(self.outputs)

        idx = 0
        if has_state:
            if not entry_sig.param_types or entry_sig.param_types[0] != "ptr":
                raise ValueError(
                    f"Stateful RefModel '@{self.entry}' (state_bytes={self.state_bytes}) "
                    "must take 'ptr %state' as its first parameter"
                )
            idx = 1

        in_types = entry_sig.param_types[idx : idx + expected_in]
        in_names = entry_sig.param_names[idx : idx + expected_in]
        if len(in_types) != expected_in or any(t == "ptr" for t in in_types):
            raise ValueError(
                f"RefModel '@{self.entry}' expected {expected_in} integer input params after state, "
                f"got {entry_sig.param_types}"
            )
        # Bind inputs by LLVM parameter name when names match the inputs dict keys
        if all(n is not None for n in in_names) and set(in_names) == set(self.inputs.keys()):
            ordered_in_ports = tuple(self.inputs[n] for n in in_names if n is not None)
        else:
            ordered_in_ports = tuple(self.inputs.values())

        rem_params = entry_sig.param_types[idx + expected_in :]
        rem_names = entry_sig.param_names[idx + expected_in :]

        if entry_sig.ret_type == "void":
            if len(rem_params) != expected_out or any(t != "ptr" for t in rem_params):
                raise ValueError(
                    f"Void RefModel '@{self.entry}' expected {expected_out} trailing 'ptr' output params, "
                    f"got {rem_params}"
                )
            out_mode = "out_ptrs"
            if all(n is not None for n in rem_names) and set(rem_names) == set(self.outputs.keys()):
                ordered_out_ports = tuple(self.outputs[n] for n in rem_names if n is not None)
            else:
                ordered_out_ports = tuple(self.outputs.values())
        else:
            if expected_out != 1 or rem_params:
                raise ValueError(
                    f"Value-returning RefModel '@{self.entry}' must map exactly 1 output with no trailing params, "
                    f"got outputs={expected_out}, trailing={rem_params}"
                )
            out_mode = "return_val"
            ordered_out_ports = tuple(self.outputs.values())

        return ResolvedRefModel(
            llvm_ir=cleaned,
            entry=self.entry,
            reset_entry=self.reset_entry,
            state_bytes=self.state_bytes,
            entry_sig=entry_sig,
            reset_sig=reset_sig,
            step_on=parse_expr(self.step_on) if self.step_on is not None else None,
            input_ports=ordered_in_ports,
            input_types=in_types,
            output_ports=ordered_out_ports,
            out_mode=out_mode,
            input_signed=tuple(
                self.input_signed.get(p) if self.input_signed is not None else None for p in ordered_in_ports
            ),
            output_signed=tuple(
                self.output_signed.get(p) if self.output_signed is not None else None for p in ordered_out_ports
            ),
            c_source=self.c_source,
            c_flags=self.c_flags,
            clang_bin=self.clang_bin,
        )


@dataclass(frozen=True)
class ResolvedRefModel:
    llvm_ir: str
    entry: str
    reset_entry: str | None
    state_bytes: int
    entry_sig: ParsedFuncSig
    reset_sig: ParsedFuncSig | None
    step_on: Expr | None
    input_ports: tuple[str, ...]
    input_types: tuple[str, ...]
    output_ports: tuple[str, ...]
    out_mode: str  # "return_val" | "out_ptrs"
    input_signed: tuple[bool | None, ...] = ()
    output_signed: tuple[bool | None, ...] = ()
    c_source: str | None = None
    c_flags: tuple[str, ...] = ()
    clang_bin: str | None = None

    def resolve_ir(self, target: str = "gpu") -> str:
        """Return target-specific bare-metal LLVM IR ('gpu' NVPTX64 or 'cpu' native host)."""
        if target == "gpu" or self.c_source is None:
            return self.llvm_ir
        clang = self.clang_bin or find_tool("clang")
        if not clang:
            raise FileNotFoundError("clang not found in PATH or managed toolchain for CPU RefModel compilation")
        check_llvm_toolchain_versions(clang_bin=clang, required=("clang", "llvm-link", "opt", "llc"))
        with tempfile.TemporaryDirectory(prefix="rtljet_refcpu_") as td:
            c_path = Path(td) / "ref_model.c"
            ll_path = Path(td) / "ref_model.ll"
            c_path.write_text(self.c_source, encoding="utf-8")
            cmd = [
                clang,
                *(["--target=x86_64-w64-mingw32"] if sys.platform == "win32" else []),
                "-O2",
                "-S",
                "-emit-llvm",
                "-fno-discard-value-names",
                "-ffreestanding",
                "-fno-builtin",
                *self.c_flags,
                str(c_path),
                "-o",
                str(ll_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"clang CPU compilation of RefModel failed:\n{proc.stderr or proc.stdout}")
            raw_ll = ll_path.read_text(encoding="utf-8")
        raw_ll = re.sub(
            r'^source_filename\s*=\s*"[^"]*"$',
            'source_filename = "ref_model.c"',
            raw_ll,
            flags=re.MULTILINE,
        )
        try:
            cleaned, _, _ = audit_and_parse_ref_llvm(raw_ll, self.entry, self.reset_entry)
        except ValueError as exc:
            raise ValueError(
                f"RTLJ_CPU_UNSUPPORTED_FEATURE: Host ABI for RefModel '{self.entry}' is not a supported "
                f"scalar <=64-bit C-ABI ({exc})"
            ) from exc
        return cleaned


# === Compare, Assertion, Coverpoint, Cross IR ===


@dataclass(frozen=True)
class CompareIR:
    """Reference model comparison with same_cycle / fixed / bounded ordered alignment."""

    name: str
    model: ResolvedRefModel
    emit_on: Expr | None
    when: Expr | None
    align: str = "same_cycle"  # "same_cycle" | "fixed" | "ordered"
    latency: int = 0
    min_latency: int | None = None
    max_latency: int | None = None
    depth: int = 4

    def __post_init__(self) -> None:
        if self.align not in ("same_cycle", "fixed", "ordered"):
            raise ValueError(f"Unsupported align mode {self.align!r}; expected 'same_cycle', 'fixed', or 'ordered'")
        if self.align == "fixed":
            if isinstance(self.latency, bool) or not (0 <= self.latency <= MAX_FIXED_LATENCY):
                raise ValueError(f"fixed align latency must be in [0, {MAX_FIXED_LATENCY}], got {self.latency!r}")
        if self.align == "ordered":
            if isinstance(self.depth, bool) or not (1 <= self.depth <= MAX_ORDERED_DEPTH):
                raise ValueError(f"ordered align depth must be in [1, {MAX_ORDERED_DEPTH}], got {self.depth!r}")
            if self.min_latency is not None and (isinstance(self.min_latency, bool) or not (0 <= self.min_latency <= 0x7FFFFFFF)):
                raise ValueError(f"min_latency must be an int in [0, 0x7FFFFFFF], got {self.min_latency!r}")
            if self.max_latency is not None and (isinstance(self.max_latency, bool) or not (0 <= self.max_latency <= 0x7FFFFFFF)):
                raise ValueError(f"max_latency must be an int in [0, 0x7FFFFFFF], got {self.max_latency!r}")
            if (
                self.min_latency is not None
                and self.max_latency is not None
                and self.max_latency < self.min_latency
            ):
                raise ValueError(
                    f"max_latency ({self.max_latency}) must be >= min_latency ({self.min_latency})"
                )


@dataclass(frozen=True)
class AssertionIR:
    """Immediate/gated assertion supporting 1-cycle prev(port) history."""

    name: str
    expr: Expr
    when: Expr | None = None


@dataclass(frozen=True)
class CoverBinIR:
    """Single explicit bin [lo, hi] (inclusive)."""

    label: str
    lo: int
    hi: int

    def __post_init__(self) -> None:
        if self.lo < 0 or self.hi < self.lo:
            raise ValueError(f"Invalid CoverBinIR '{self.label}' [{self.lo}, {self.hi}]")


@dataclass(frozen=True)
class CoverpointIR:
    """Explicit-bin coverpoint."""

    name: str
    expr: Expr
    bins: tuple[CoverBinIR, ...]
    when: Expr | None = None
    explicit_bins: bool = True

    def __post_init__(self) -> None:
        if not self.bins:
            raise ValueError(f"CoverpointIR '{self.name}' must have at least one bin")


@dataclass(frozen=True)
class CrossIR:
    """Pairwise cross coverage between two coverpoints."""

    name: str
    cov_a: str
    cov_b: str


@dataclass(frozen=True)
class AttachedActorIR:
    """Static attachment of a bare-metal ActorModel (@bfm / @sequencer / external) to a Bench."""

    name: str
    model: object  # ActorModel (kept untyped here to avoid circular import with actor.py)
    port_map: tuple[tuple[str, str], ...]  # ((actor_port, dut_port), ...)
    stream_id: int
    reset_policy: str = "effective"  # "effective" | "initial_only"
    debug_msg_base: int = 0

    def __post_init__(self) -> None:
        if self.reset_policy not in ("effective", "initial_only"):
            raise ValueError(
                f"AttachedActorIR '{self.name}' invalid reset_policy={self.reset_policy!r}; "
                "expected 'effective' or 'initial_only'"
            )


def pack_runtime_params(
    layout: Sequence[Mapping[str, object]],
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None,
    *,
    total_u32: int | None = None,
) -> tuple[tuple[int, ...], dict[str, tuple[int, ...]]]:
    """Validate and pack actor runtime_params into `(flat_u32, by_actor)` with RTLJ_PARAM_LEN_MISMATCH errors."""
    norm_layout: list[tuple[str, int, int]] = []
    computed_total = 0
    for entry in layout:
        aname = str(entry["actor"])
        off = int(entry["offset"])  # type: ignore[arg-type]
        cnt = int(entry["count"])  # type: ignore[arg-type]
        norm_layout.append((aname, off, cnt))
        computed_total = max(computed_total, off + cnt)
    total = computed_total if total_u32 is None else int(total_u32)

    def _check_u32_seq(vals: Sequence[int], label: str, expected_len: int) -> tuple[int, ...]:
        if isinstance(vals, (str, bytes)):
            raise ValueError(
                f"RTLJ_PARAM_LEN_MISMATCH: runtime_params for {label} must be a sequence of u32 ints, got {type(vals).__name__}"
            )
        seq = list(vals)
        if len(seq) != expected_len:
            raise ValueError(
                f"RTLJ_PARAM_LEN_MISMATCH: runtime_params for {label} length {len(seq)} != expected {expected_len}"
            )
        out: list[int] = []
        for idx, v in enumerate(seq):
            if isinstance(v, bool) or not isinstance(v, int) or not (0 <= v <= 0xFFFFFFFF):
                raise ValueError(
                    f"RTLJ_PARAM_LEN_MISMATCH: runtime_params for {label}[{idx}] must be u32 in [0, 0xFFFFFFFF], got {v!r}"
                )
            out.append(v)
        return tuple(out)

    if runtime_params is None:
        flat = (0,) * total
        by_actor = {aname: (0,) * cnt for aname, _, cnt in norm_layout}
        return flat, by_actor

    if isinstance(runtime_params, Mapping):
        known = {aname: (off, cnt) for aname, off, cnt in norm_layout}
        unknown = sorted(set(runtime_params.keys()) - set(known.keys()))
        if unknown:
            raise ValueError(
                f"RTLJ_PARAM_LEN_MISMATCH: runtime_params references unknown or non-parameterized actor(s): {unknown} "
                f"(declared: {sorted(known.keys())})"
            )
        buf = [0] * total
        by_actor: dict[str, tuple[int, ...]] = {}
        for aname, off, cnt in norm_layout:
            if aname in runtime_params:
                checked = _check_u32_seq(runtime_params[aname], f"actor '{aname}'", cnt)
            else:
                checked = (0,) * cnt
            buf[off : off + cnt] = checked
            by_actor[aname] = checked
        return tuple(buf), by_actor

    # Flat sequence form (e.g. from BenchFailRecord.runtime_params / CoverageWitness.runtime_params)
    flat = _check_u32_seq(runtime_params, "flat buffer", total)
    by_actor = {aname: flat[off : off + cnt] for aname, off, cnt in norm_layout}
    return flat, by_actor


@dataclass(frozen=True)
class MetricLayout:
    """Shared order-preserving layout of %metric_counts (i64 slots) across GPU and CPU backends.

    Order: [assertions | compares | stream_drivers | rtl_asserts | actor_checks | actor_metrics]
    """

    measures_offset: int
    assertions_offset: int
    compares_offset: int
    stream_drivers_offset: int
    rtl_asserts_offset: int
    actor_check_base_offset: int
    total_metric_slots: int
    actor_check_offsets: tuple[tuple[str, str, int], ...] = ()  # ((actor_name, check_name, slot_idx), ...)
    actor_metric_base_offset: int = 0
    actor_metric_offsets: tuple[tuple[str, str, int], ...] = ()  # ((actor_name, metric_name, slot_idx), ...)

    @classmethod
    def from_vir(cls, vir: VerificationIR, num_rtl_asserts: int = 0) -> MetricLayout:
        m_off = 0
        a_off = m_off
        c_off = a_off + len(vir.assertions)
        d_off = c_off + len(vir.compares) * 4
        ra_off = d_off + len(vir.stream_drivers) * 2
        ac_off = ra_off + num_rtl_asserts
        ac_entries: list[tuple[str, str, int]] = []
        cursor = ac_off
        for att in vir.actors:
            meta = getattr(att.model, "meta", None)
            if meta is not None and meta.has_std_header:
                for site_name in meta.check_sites:
                    ac_entries.append((att.name, site_name, cursor))
                    cursor += 1
        am_off = cursor
        am_entries: list[tuple[str, str, int]] = []
        for att in vir.actors:
            meta = getattr(att.model, "meta", None)
            if meta is not None and meta.has_std_header:
                for mname in getattr(meta, "metric_names", ()):
                    am_entries.append((att.name, mname, cursor))
                    cursor += 1
        return cls(
            measures_offset=m_off,
            assertions_offset=a_off,
            compares_offset=c_off,
            stream_drivers_offset=d_off,
            rtl_asserts_offset=ra_off,
            actor_check_base_offset=ac_off,
            total_metric_slots=cursor,
            actor_check_offsets=tuple(ac_entries),
            actor_metric_base_offset=am_off,
            actor_metric_offsets=tuple(am_entries),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "measures_offset": self.measures_offset,
            "assertions_offset": self.assertions_offset,
            "compares_offset": self.compares_offset,
            "stream_drivers_offset": self.stream_drivers_offset,
            "rtl_asserts_offset": self.rtl_asserts_offset,
            "actor_check_base_offset": self.actor_check_base_offset,
            "actor_metric_base_offset": self.actor_metric_base_offset,
            "total_metric_slots": self.total_metric_slots,
            "actor_check_offsets": [
                {"actor": a, "check": c, "slot": s} for a, c, s in self.actor_check_offsets
            ],
            "actor_metric_offsets": [
                {"actor": a, "metric": m, "slot": s} for a, m, s in self.actor_metric_offsets
            ],
        }


@dataclass(frozen=True)
class VerificationIR:
    """Complete, static, bounded verification IR lowered from rtljet.verify.Bench."""

    stream_drivers: tuple[StreamDriverIR, ...] = ()
    ready_drivers: tuple[ReadyDriverIR, ...] = ()
    const_drivers: tuple[ConstDriverIR, ...] = ()
    compares: tuple[CompareIR, ...] = ()
    assertions: tuple[AssertionIR, ...] = ()
    coverpoints: tuple[CoverpointIR, ...] = ()
    crosses: tuple[CrossIR, ...] = ()
    input_constraints: tuple[tuple[str, InputConstraint], ...] = ()
    actors: tuple[AttachedActorIR, ...] = ()
    stop_on_all_done: bool = False
    reset_cycles: int = 2
    mid_reset_prob: float = 0.0
    random_init: bool = False
    default_undriven: Literal["random", "zero"] = "random"
    enable_line_coverage: bool = field(default=False, repr=False)
    clocks: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.reset_cycles, bool) or not (0 <= self.reset_cycles <= 0x7FFFFFFF):
            raise ValueError(f"reset_cycles must be in [0, 0x7FFFFFFF], got {self.reset_cycles!r}")
        if isinstance(self.mid_reset_prob, bool) or not (0.0 <= float(self.mid_reset_prob) < 1.0):
            raise ValueError(f"mid_reset_prob must be in [0.0, 1.0), got {self.mid_reset_prob!r}")
        if not isinstance(self.default_undriven, str) or self.default_undriven not in ("random", "zero"):
            raise ValueError(
                f"default_undriven must be 'random' or 'zero', got {self.default_undriven!r}"
            )
        if self.stop_on_all_done:
            has_seq = any(
                bool(getattr(att.model, "meta", None) and att.model.meta.is_sequencer)
                for att in self.actors
            )
            if not has_seq:
                raise ValueError(
                    "RTLJ_SEQ_NONE_FOR_STOP_ON_DONE: stop_on_all_done=True requires at least one attached @sequencer"
                )
        cov_names = [c.name for c in self.coverpoints]
        if len(cov_names) != len(set(cov_names)):
            raise ValueError("Duplicate coverpoint name in VerificationIR")
        cov_set = set(cov_names)
        cross_names: set[str] = set()
        for cr in self.crosses:
            if cr.name in cross_names or cr.name in cov_set:
                raise ValueError(f"Duplicate coverage name '{cr.name}'")
            cross_names.add(cr.name)
            if cr.cov_a not in cov_set or cr.cov_b not in cov_set:
                raise ValueError(f"Cross '{cr.name}' references unknown coverpoint ({cr.cov_a!r}, {cr.cov_b!r})")

    @property
    def has_ref_model(self) -> bool:
        return len(self.compares) > 0

    def total_thresh_u32(self) -> int:
        return 0

    def total_metric_u32(self) -> int:
        # Layout of %metric_counts (i64 slots):
        #   assertions:     len(assertions) * 1 (enabled_count)
        #   compares:       len(compares) * 4   (generated, accepted, compared, pending)
        #   stream_drivers: len(stream_drivers) * 2 (generated, accepted)
        return (
            len(self.assertions)
            + len(self.compares) * 4
            + len(self.stream_drivers) * 2
        )

    def is_bitsliced_compatible(self, netlist: object | None = None) -> bool:
        if self.actors or self.enable_line_coverage or self.clocks:
            return False
        bs_reqs = requested_features(
            random_init=self.random_init,
            input_constraints=bool(self.input_constraints),
            mid_reset_prob=self.mid_reset_prob,
            actors=bool(self.actors),
            line_coverage=self.enable_line_coverage,
            multi_clock=bool(self.clocks),
        )
        if (
            self.has_ref_model
            or self.stream_drivers
            or self.ready_drivers
            or self.crosses
            or not supports_features("bitsliced", bs_reqs)
        ):
            return False
        if any(len(c.bins) > 2 for c in self.coverpoints):
            return False

        from rtljet.verify.expr import BinaryOp, IntLit, PortRef, PrevRef, UnaryOp

        bs_bin_ops = {"&", "|", "^", "&&", "||", "->", "==", "!="}
        bs_un_ops = {"!", "~"}
        ports_map = getattr(netlist, "ports", None) if netlist is not None else None

        def _expr_ok(expr: Expr | None) -> bool:
            if expr is None:
                return True
            if isinstance(expr, PrevRef):
                return False
            if isinstance(expr, IntLit):
                return expr.value in (0, 1)
            if isinstance(expr, PortRef):
                if ports_map is not None and expr.name in ports_map:
                    return ports_map[expr.name].width == 1
                return True
            if isinstance(expr, UnaryOp):
                return expr.op in bs_un_ops and _expr_ok(expr.operand)
            if isinstance(expr, BinaryOp):
                return expr.op in bs_bin_ops and _expr_ok(expr.left) and _expr_ok(expr.right)
            return False

        for asrt in self.assertions:
            if not _expr_ok(asrt.expr) or not _expr_ok(asrt.when):
                return False
        for cov in self.coverpoints:
            if not _expr_ok(cov.expr) or not _expr_ok(cov.when):
                return False
            for b in cov.bins:
                if b.hi < 0 or b.lo > 1 or b.lo < 0 or b.hi > 1:
                    return False
        return True

    def total_cov_bins(self) -> int:
        cov_map = {c.name: len(c.bins) for c in self.coverpoints}
        n = sum(cov_map.values())
        for cr in self.crosses:
            n += cov_map[cr.cov_a] * cov_map[cr.cov_b]
        return n
