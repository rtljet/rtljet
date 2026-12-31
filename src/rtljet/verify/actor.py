"""Unified zero-heap bare-metal Actor ABI, pre-link audit, and @bfm frontend."""

from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from rtljet.compiler.nvptx import check_llvm_toolchain_versions, strip_llvm_module_headers
from rtljet.compiler.prng import _PHILOX_M0, _PHILOX_M1, _PHILOX_W0, _PHILOX_W1
from rtljet.frontend.filelist import validate_cpp_identifier
from rtljet.toolchain import find_tool
from rtljet.verify.ir import (
    _DECLARE_RE,
    _FORBIDDEN_CALLS,
    _GLOBAL_RE,
    _SAFE_LLVM_INTRINSICS,
    _extract_balanced_parens,
    _split_top_level_commas,
    _strip_ir_comments,
)
from rtljet.verify.kernel import (
    _BUILTIN_SCALARS,
    DEFAULT_GPU_MAX_ARRAY_LEN,
    ArrayType,
    ScalarType,
    State,
    StateField,
    StateLayout,
    _infer_literal_type,
    _layout_state,
    _resolve_scalar,
    _resolve_type_expr,
    _Val,
    i32,
    i64,
    u1,
    u32,
    u64,
)

# === Actor ABI Constants ===

ACTOR_STD_HEADER_BYTES = 48
ACTOR_CTX_ALIGN = 16

ACTOR_STATUS_UNINIT = 0
ACTOR_STATUS_RUNNING = 1
ACTOR_STATUS_WAIT_TICKS = 2
ACTOR_STATUS_WAIT_UNTIL = 3
ACTOR_STATUS_DONE = 4
ACTOR_STATUS_FAULT = 5

ACTOR_RC_OK = 0
ACTOR_RC_DONE = 1
ACTOR_FAULT_OOB = -1
ACTOR_FAULT_TIMEOUT = -2
ACTOR_FAULT_BAD_STATE = -3
ACTOR_FAULT_CHECK_BASE = -16

ACTOR_RNG_SALT = 0xBB67AE85
ACTOR_RESET_EPOCH_MIX = 0x85EBCA6B

DEFAULT_GPU_MAX_ACTOR_STATE_BYTES = 4096
DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES = 8192
DEFAULT_GPU_HARD_TOTAL_ACTOR_BYTES = 16384
DEFAULT_CPU_MAX_ACTOR_STATE_BYTES = 65536
DEFAULT_CPU_MAX_TOTAL_ACTOR_BYTES = 262144

_INVOKE_RE = re.compile(r"\binvoke\b")
_ALLOWED_ABI_DEFINE_PRE_TOKENS = frozenset({
    "ccc", "dso_local", "dso_preemptable", "external", "default", "hidden", "protected",
    "zeroext", "signext", "inreg", "noalias", "noundef", "nonnull", "returned",
    "dead_on_unwind", "writable", "readonly", "readnone", "writeonly",
})
_ADDRSPACE_RE = re.compile(r"\baddrspace\s*\(")
_ALLOCA_KW_RE = re.compile(r"\balloca\b")
_ANY_DEFINE_HDR_RE = re.compile(
    r"^\s*define\b(?P<pre>[^\n@]*?)@(?P<name>\"[^\"]+\"|[a-zA-Z0-9_.\-$]+)\s*\(",
    re.MULTILINE,
)
_BAD_ABI_PARAM_ATTRS = frozenset({"byval", "inalloca", "sret"})
_SIMPLE_LLVM_IDENT_RE = re.compile(r"^[a-zA-Z0-9_.\-$]+$")


def _canonicalize_llvm_ir(ir_text: str, *, opt_bin: str | None = None) -> str:
    """Canonicalize and verify LLVM IR via `opt -passes=verify -S` so every instruction/global is
    single-line, comments are stripped, and LLVM escapes are normalized."""
    opt_exe = opt_bin or find_tool("opt")
    if not opt_exe:
        return ir_text
    with tempfile.TemporaryDirectory(prefix="rtljet_canon_") as td:
        in_p = Path(td) / "in.ll"
        out_p = Path(td) / "out.ll"
        in_p.write_text(ir_text, encoding="utf-8")
        proc = subprocess.run(
            [opt_exe, "-passes=verify", "-S", str(in_p), "-o", str(out_p)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise ValueError(f"RTLJ_ABI_BAD_SIGNATURE: LLVM IR verification failed:\n{proc.stderr or proc.stdout}")
        return out_p.read_text(encoding="utf-8")


def _fmt_llvm_global_sym(name: str) -> str:
    return f"@{name}" if _SIMPLE_LLVM_IDENT_RE.match(name) else f'@"{name}"'


def _mask_non_symbol_strings(line: str) -> str:
    """Mask string literals (`c"..."` or `"..."` not preceded by `@` or `%`) with spaces."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == '"':
            is_sym = i > 0 and line[i - 1] in ("@", "%")
            out.append(ch)
            i += 1
            escaped = False
            while i < n:
                c2 = line[i]
                if escaped:
                    escaped = False
                    out.append(c2 if is_sym else " ")
                elif c2 == "\\":
                    escaped = True
                    out.append(c2 if is_sym else " ")
                elif c2 == '"':
                    out.append('"')
                    i += 1
                    break
                else:
                    out.append(c2 if is_sym else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_dynamic_alloca(no_comments: str) -> str | None:
    """Structurally inspect all `alloca` instructions on canonicalized LLVM IR."""
    for line in no_comments.splitlines():
        m = _ALLOCA_KW_RE.search(line)
        if not m:
            continue
        buf = line[m.end() :].strip()
        parts = _split_top_level_commas(buf)
        if len(parts) < 2:
            continue
        for arg in parts[1:]:
            toks = arg.strip().split()
            if not toks:
                continue
            if toks[0] in ("align", "addrspace") or toks[0].startswith("!"):
                continue
            if re.fullmatch(r"i\d+", toks[0]):
                if len(toks) < 2 or not re.fullmatch(r"-?\d+", toks[1]):
                    return "alloca " + buf
    return None


# === User-Facing Stub Primitives (compiled statically by @bfm / @sequencer) ===


def check(cond: Any, name: str) -> None:
    """Compile-time assertion primitive inside @bfm.step() and @sequencer."""
    raise RuntimeError("check() can only be used inside @bfm or @sequencer compiled functions")


def check_eq(actual: Any, expected: Any, name: str) -> None:
    """Compile-time equality assertion primitive inside @bfm.step() and @sequencer."""
    raise RuntimeError("check_eq() can only be used inside @bfm or @sequencer compiled functions")


def debug_log(tag: str, v0: Any = 0, v1: Any = 0) -> None:
    """CPU-only diagnostic log primitive (folded to no-op on GPU with strict purity check)."""
    raise RuntimeError("debug_log() can only be used inside @bfm or @sequencer compiled functions")



# === Actor ABI Metadata & Strict Validation ===


def _field_storage_and_align(width: int) -> tuple[int, int]:
    if width <= 0:
        raise ValueError(f"RTLJ_ABI_BAD_METADATA: Port width must be >= 1, got {width}")
    if width > 64:
        limbs = (width + 31) // 32
        return limbs * 4, 4
    if width <= 8:
        return 1, 1
    if width <= 16:
        return 2, 2
    if width <= 32:
        return 4, 4
    return 8, 8


def _fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def compute_fault_table_hash(fault_table: Sequence[ActorFaultDesc]) -> int:
    payload = "|".join(
        f"{f.code}:{f.name}:{f.kind}:{int(f.actual_signed)}:{int(f.expected_signed)}:{f.payload_width}"
        for f in fault_table
    ).encode("utf-8")
    return _fnv1a_32(payload)


@dataclass(frozen=True)
class ActorPortField:
    name: str
    direction: Literal["drive", "observe"]
    offset: int
    width: int
    signed: bool
    reset_val: int = 0

    @property
    def storage_bytes(self) -> int:
        return _field_storage_and_align(self.width)[0]

    @property
    def align(self) -> int:
        return _field_storage_and_align(self.width)[1]


@dataclass(frozen=True)
class ActorFaultDesc:
    code: int
    name: str
    kind: Literal["check", "oob", "timeout", "external"]
    detail: str
    actual_signed: bool = False
    expected_signed: bool = False
    payload_width: int = 64


@dataclass(frozen=True)
class ActorMeta:
    name: str
    init_symbol: str
    drive_symbol: str
    step_symbol: str
    state_bytes: int
    state_align: int
    in_struct_bytes: int
    out_struct_bytes: int
    has_std_header: bool
    ports: tuple[ActorPortField, ...]
    fault_table: tuple[ActorFaultDesc, ...]
    fault_table_hash: int
    check_sites: tuple[str, ...] = ()
    check_hits_offset: int | None = None
    uses_prng: bool = False
    uses_debug_log: bool = False
    debug_log_tags: tuple[str, ...] = ()
    is_sequencer: bool = False

    def validate(self) -> None:
        if self.state_align != ACTOR_CTX_ALIGN:
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' state_align must be 16, got {self.state_align}"
            )
        if isinstance(self.state_bytes, bool) or self.state_bytes <= 0 or (self.state_bytes % 16) != 0:
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' state_bytes must be a positive multiple of 16, "
                f"got {self.state_bytes}"
            )
        if self.has_std_header and self.state_bytes < ACTOR_STD_HEADER_BYTES:
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' with has_std_header=True requires "
                f"state_bytes >= {ACTOR_STD_HEADER_BYTES}, got {self.state_bytes}"
            )
        if (
            isinstance(self.in_struct_bytes, bool)
            or self.in_struct_bytes < 0
            or (self.in_struct_bytes % 8) != 0
        ):
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' in_struct_bytes must be a non-negative multiple of 8, "
                f"got {self.in_struct_bytes}"
            )
        if (
            isinstance(self.out_struct_bytes, bool)
            or self.out_struct_bytes < 0
            or (self.out_struct_bytes % 8) != 0
        ):
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' out_struct_bytes must be a non-negative multiple of 8, "
                f"got {self.out_struct_bytes}"
            )

        intervals: dict[str, list[tuple[int, int, str]]] = {"drive": [], "observe": []}
        seen_ports: set[str] = set()
        for pf in self.ports:
            if pf.direction not in ("drive", "observe"):
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' port '{pf.name}' invalid direction {pf.direction!r}"
                )
            if pf.name in seen_ports:
                raise ValueError(f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' duplicate port '{pf.name}'")
            seen_ports.add(pf.name)
            if isinstance(pf.width, bool) or pf.width < 1:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' port '{pf.name}' width must be >= 1, got {pf.width}"
                )
            fbytes, falign = _field_storage_and_align(pf.width)
            if isinstance(pf.offset, bool) or pf.offset < 0:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' port '{pf.name}' offset must be >= 0, got {pf.offset}"
                )
            if (pf.offset % falign) != 0:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' port '{pf.name}' offset {pf.offset} "
                    f"is not aligned to {falign} bytes"
                )
            limit = self.in_struct_bytes if pf.direction == "drive" else self.out_struct_bytes
            if pf.offset + fbytes > limit:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' port '{pf.name}' [{pf.offset}, {pf.offset + fbytes}) "
                    f"exceeds {pf.direction} struct size {limit}"
                )
            intervals[pf.direction].append((pf.offset, pf.offset + fbytes, pf.name))

        for direction, ivs in intervals.items():
            ivs.sort(key=lambda x: (x[0], x[1]))
            for i in range(1, len(ivs)):
                prev_s, prev_e, prev_n = ivs[i - 1]
                cur_s, cur_e, cur_n = ivs[i]
                if cur_s < prev_e:
                    raise ValueError(
                        f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' {direction} ports '{prev_n}' "
                        f"[{prev_s}, {prev_e}) and '{cur_n}' [{cur_s}, {cur_e}) overlap"
                    )

        if self.has_std_header and len(self.check_sites) > 0 and self.check_hits_offset is None:
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' has {len(self.check_sites)} check_sites "
                "with has_std_header=True but check_hits_offset is None"
            )
        if self.check_hits_offset is not None:
            if not self.has_std_header:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' sets check_hits_offset={self.check_hits_offset} "
                    "but has_std_header=False"
                )
            if (
                isinstance(self.check_hits_offset, bool)
                or self.check_hits_offset < ACTOR_STD_HEADER_BYTES
                or (self.check_hits_offset % 4) != 0
                or self.check_hits_offset + 4 * len(self.check_sites) > self.state_bytes
            ):
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' invalid check_hits_offset={self.check_hits_offset} "
                    f"for {len(self.check_sites)} check_sites in state_bytes={self.state_bytes}"
                )

        seen_codes: set[int] = set()
        for fd in self.fault_table:
            if isinstance(fd.code, bool) or fd.code >= 0:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' fault code must be negative int, got {fd.code!r}"
                )
            if fd.code in seen_codes:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' duplicate fault code {fd.code}"
                )
            seen_codes.add(fd.code)
            if isinstance(fd.payload_width, bool) or not (1 <= fd.payload_width <= 64):
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' fault '{fd.name}' payload_width must be in [1, 64], "
                    f"got {fd.payload_width!r}"
                )
        expected_hash = compute_fault_table_hash(self.fault_table)
        if self.fault_table_hash != expected_hash:
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' fault_table_hash=0x{self.fault_table_hash:08x} "
                f"!= computed 0x{expected_hash:08x}"
            )

    @property
    def drive_fields(self) -> tuple[ActorPortField, ...]:
        return tuple(p for p in self.ports if p.direction == "drive")

    @property
    def observe_fields(self) -> tuple[ActorPortField, ...]:
        return tuple(p for p in self.ports if p.direction == "observe")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "init_symbol": self.init_symbol,
            "drive_symbol": self.drive_symbol,
            "step_symbol": self.step_symbol,
            "state_bytes": self.state_bytes,
            "state_align": self.state_align,
            "in_struct_bytes": self.in_struct_bytes,
            "out_struct_bytes": self.out_struct_bytes,
            "has_std_header": self.has_std_header,
            "ports": [
                {
                    "name": p.name,
                    "direction": p.direction,
                    "offset": p.offset,
                    "width": p.width,
                    "signed": p.signed,
                    "reset_val": p.reset_val,
                }
                for p in self.ports
            ],
            "fault_table": [
                {
                    "code": f.code,
                    "name": f.name,
                    "kind": f.kind,
                    "detail": f.detail,
                    "actual_signed": f.actual_signed,
                    "expected_signed": f.expected_signed,
                    "payload_width": f.payload_width,
                }
                for f in self.fault_table
            ],
            "fault_table_hash": self.fault_table_hash,
            "check_sites": list(self.check_sites),
            "check_hits_offset": self.check_hits_offset,
            "uses_prng": self.uses_prng,
            "uses_debug_log": self.uses_debug_log,
            "debug_log_tags": list(self.debug_log_tags),
            "is_sequencer": self.is_sequencer,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActorMeta:
        def _req_str(obj: Mapping[str, Any], key: str) -> str:
            v = obj.get(key)
            if not isinstance(v, str):
                raise ValueError(f"RTLJ_ABI_BAD_METADATA: Expected string for '{key}', got {v!r}")
            return v

        def _req_int(obj: Mapping[str, Any], key: str, default: int | None = None) -> int:
            v = obj.get(key, default)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"RTLJ_ABI_BAD_METADATA: Expected integer for '{key}', got {v!r}")
            return v

        def _req_bool(obj: Mapping[str, Any], key: str, default: bool = False) -> bool:
            v = obj.get(key, default)
            if not isinstance(v, bool):
                raise ValueError(f"RTLJ_ABI_BAD_METADATA: Expected boolean for '{key}', got {v!r}")
            return v

        if not isinstance(data, Mapping):
            raise ValueError(f"RTLJ_ABI_BAD_METADATA: Sidecar root must be a JSON object, got {type(data).__name__}")

        raw_ports = data.get("ports", ())
        if not isinstance(raw_ports, (list, tuple)):
            raise ValueError("RTLJ_ABI_BAD_METADATA: 'ports' must be a list")
        ports = tuple(
            ActorPortField(
                name=_req_str(p, "name"),
                direction=_req_str(p, "direction"),  # type: ignore[arg-type]
                offset=_req_int(p, "offset"),
                width=_req_int(p, "width"),
                signed=_req_bool(p, "signed", False),
                reset_val=_req_int(p, "reset_val", 0),
            )
            for p in raw_ports
        )
        raw_ft = data.get("fault_table", ())
        if not isinstance(raw_ft, (list, tuple)):
            raise ValueError("RTLJ_ABI_BAD_METADATA: 'fault_table' must be a list")
        fault_table = tuple(
            ActorFaultDesc(
                code=_req_int(f, "code"),
                name=_req_str(f, "name"),
                kind=_req_str(f, "kind"),  # type: ignore[arg-type]
                detail=_req_str(f, "detail") if "detail" in f else "",
                actual_signed=_req_bool(f, "actual_signed", False),
                expected_signed=_req_bool(f, "expected_signed", False),
                payload_width=_req_int(f, "payload_width", 64),
            )
            for f in raw_ft
        )
        raw_cho = data.get("check_hits_offset")
        if raw_cho is not None and (isinstance(raw_cho, bool) or not isinstance(raw_cho, int)):
            raise ValueError(f"RTLJ_ABI_BAD_METADATA: Expected integer or null for 'check_hits_offset', got {raw_cho!r}")
        raw_fth = data.get("fault_table_hash")
        if raw_fth is not None:
            if isinstance(raw_fth, bool) or not isinstance(raw_fth, int):
                raise ValueError(f"RTLJ_ABI_BAD_METADATA: Expected integer for 'fault_table_hash', got {raw_fth!r}")
            fth_val = raw_fth
        else:
            fth_val = compute_fault_table_hash(fault_table)

        def _req_str_list(obj: Mapping[str, Any], key: str) -> tuple[str, ...]:
            raw = obj.get(key, ())
            if not isinstance(raw, (list, tuple)) or any(not isinstance(x, str) for x in raw):
                raise ValueError(f"RTLJ_ABI_BAD_METADATA: Expected list of strings for '{key}', got {raw!r}")
            return tuple(raw)

        meta = cls(
            name=_req_str(data, "name"),
            init_symbol=_req_str(data, "init_symbol"),
            drive_symbol=_req_str(data, "drive_symbol"),
            step_symbol=_req_str(data, "step_symbol"),
            state_bytes=_req_int(data, "state_bytes"),
            state_align=_req_int(data, "state_align", 16),
            in_struct_bytes=_req_int(data, "in_struct_bytes", 0),
            out_struct_bytes=_req_int(data, "out_struct_bytes", 0),
            has_std_header=_req_bool(data, "has_std_header", False),
            ports=ports,
            fault_table=fault_table,
            fault_table_hash=fth_val,
            check_sites=_req_str_list(data, "check_sites"),
            check_hits_offset=raw_cho,
            uses_prng=_req_bool(data, "uses_prng", False),
            uses_debug_log=_req_bool(data, "uses_debug_log", False),
            debug_log_tags=_req_str_list(data, "debug_log_tags"),
            is_sequencer=_req_bool(data, "is_sequencer", False),
        )
        meta.validate()
        return meta


def compute_port_struct_layout(
    drive_ports: Mapping[str, Any],
    observe_ports: Mapping[str, Any],
    env: Mapping[str, Any] | None = None,
) -> tuple[tuple[ActorPortField, ...], int, int]:
    """Compute natural C-aligned offsets and 8-byte aligned sizes for %dut_in and %dut_out."""
    e = env or {}
    fields: list[ActorPortField] = []

    def _parse_width_signed(spec: Any, pname: str) -> tuple[int, bool]:
        if isinstance(spec, ScalarType):
            return spec.width, spec.signed
        if isinstance(spec, int) and not isinstance(spec, bool) and spec >= 1:
            return spec, False
        sc = _resolve_scalar(spec, e)
        if sc is not None:
            return sc.width, sc.signed
        raise ValueError(f"Unsupported port type {spec!r} for port '{pname}'")

    in_off = 0
    for pname, spec in drive_ports.items():
        if isinstance(spec, tuple) and len(spec) == 2:
            ty_spec, rst_val = spec
        else:
            ty_spec, rst_val = spec, 0
        w, sgn = _parse_width_signed(ty_spec, pname)
        if isinstance(rst_val, bool):
            rst_i = int(rst_val)
        elif isinstance(rst_val, int):
            rst_i = rst_val
        else:
            raise ValueError(f"Reset value for drive port '{pname}' must be int, got {rst_val!r}")
        fbytes, falign = _field_storage_and_align(w)
        in_off = (in_off + falign - 1) & ~(falign - 1)
        fields.append(
            ActorPortField(
                name=pname,
                direction="drive",
                offset=in_off,
                width=w,
                signed=sgn,
                reset_val=rst_i,
            )
        )
        in_off += fbytes
    in_bytes = (in_off + 7) & ~7

    out_off = 0
    for pname, spec in observe_ports.items():
        w, sgn = _parse_width_signed(spec, pname)
        fbytes, falign = _field_storage_and_align(w)
        out_off = (out_off + falign - 1) & ~(falign - 1)
        fields.append(
            ActorPortField(
                name=pname,
                direction="observe",
                offset=out_off,
                width=w,
                signed=sgn,
                reset_val=0,
            )
        )
        out_off += fbytes
    out_bytes = (out_off + 7) & ~7

    return tuple(fields), in_bytes, out_bytes


# === Self-Contained Target-Independent Actor Philox4x32-10 Helper (ccc) ===


def emit_actor_philox_llvm() -> str:
    """Emit self-contained standard-C-ABI (ccc) Philox4x32-10 helper matching prng.py bit-for-bit."""
    lines = [
        "define internal i32 @__rtljet_actor_philox4x32_10(i32 %c0, i32 %c1, i32 %k0, i32 %k1) {",
        ".entry:",
    ]
    x0, x1, x2, x3 = "%c0", "%c1", "0", "0"
    rk0, rk1 = "%k0", "%k1"
    for r in range(10):
        lines.extend([
            f"  %z0_{r} = zext i32 {x0} to i64",
            f"  %p0_{r} = mul i64 %z0_{r}, {_PHILOX_M0}",
            f"  %lo0_{r} = trunc i64 %p0_{r} to i32",
            f"  %hi0s_{r} = lshr i64 %p0_{r}, 32",
            f"  %hi0_{r} = trunc i64 %hi0s_{r} to i32",
            f"  %z2_{r} = zext i32 {x2} to i64",
            f"  %p2_{r} = mul i64 %z2_{r}, {_PHILOX_M1}",
            f"  %lo2_{r} = trunc i64 %p2_{r} to i32",
            f"  %hi2s_{r} = lshr i64 %p2_{r}, 32",
            f"  %hi2_{r} = trunc i64 %hi2s_{r} to i32",
            f"  %t0_{r} = xor i32 %hi2_{r}, {x1}",
            f"  %nx0_{r} = xor i32 %t0_{r}, {rk0}",
            f"  %t2_{r} = xor i32 %hi0_{r}, {x3}",
            f"  %nx2_{r} = xor i32 %t2_{r}, {rk1}",
        ])
        x0, x1, x2, x3 = f"%nx0_{r}", f"%lo2_{r}", f"%nx2_{r}", f"%lo0_{r}"
        if r < 9:
            lines.append(f"  %nk0_{r} = add i32 {rk0}, {_PHILOX_W0}")
            lines.append(f"  %nk1_{r} = add i32 {rk1}, {_PHILOX_W1}")
            rk0, rk1 = f"%nk0_{r}", f"%nk1_{r}"
    lines.append(f"  ret i32 {x0}")
    lines.append("}")
    return "\n".join(lines)


# === Stage 1: Pre-Link Single-Actor Audit & Multi-Module Link ===


def _parse_abi_func_signature(no_comments: str, match: re.Match[str]) -> tuple[str, str, tuple[str, ...], bool]:
    """Parse (name, ret_type, param_types, has_bad_abi_attr) for a `define` header.

    Uses a strict allowlist on pre-return header tokens so ANY non-default calling convention
    (fastcc, spir_func, ptx_kernel, preserve_nonecc, cc N, ...) and non-external linkage
    (internal, private, ...) is rejected on exported ABI entries.
    """
    fname = match.group("name").strip('"')
    pre = match.group("pre").strip()
    pre_clean = re.sub(r"[a-zA-Z0-9_.\-]+\([^)]*\)", " ", pre)
    pre_toks = pre_clean.split()
    ret_ty = pre_toks[-1] if pre_toks else ""
    prefix_toks = pre_toks[:-1] if len(pre_toks) > 1 else []
    has_bad_abi = any(tok not in _ALLOWED_ABI_DEFINE_PRE_TOKENS for tok in prefix_toks)
    raw_params, _ = _extract_balanced_parens(no_comments, match.end() - 1)
    raw_params = raw_params.strip()
    ptypes: list[str] = []
    if raw_params:
        for p in _split_top_level_commas(raw_params):
            for attr in _BAD_ABI_PARAM_ATTRS:
                if re.search(rf"\b{attr}\b", p):
                    has_bad_abi = True
            if _ADDRSPACE_RE.search(p):
                has_bad_abi = True
            p_clean = re.sub(r"[a-zA-Z0-9_.\-]+\([^)]*\)", " ", p)
            toks = p_clean.split()
            if not toks:
                continue
            ptypes.append(toks[0])
    return fname, ret_ty, tuple(ptypes), has_bad_abi


def _link_actor_ir_modules(
    ir_modules: Sequence[str],
    *,
    llvm_link_bin: str | None = None,
) -> str:
    if len(ir_modules) == 1:
        return ir_modules[0]
    check_llvm_toolchain_versions(llvm_link_bin=llvm_link_bin, required=("llvm-link", "opt", "llc"))
    linker = llvm_link_bin or find_tool("llvm-link")
    if not linker:
        raise FileNotFoundError("LLVM 'llvm-link' not found in PATH or managed toolchain")
    with tempfile.TemporaryDirectory(prefix="rtljet_actlink_") as td:
        td_p = Path(td)
        paths: list[str] = []
        for idx, text in enumerate(ir_modules):
            p = td_p / f"mod_{idx}.ll"
            # Strip conflicting target triple/datalayout before linking multi-module actors
            p.write_text(strip_llvm_module_headers(text), encoding="utf-8")
            paths.append(str(p))
        out_p = td_p / "linked.ll"
        proc = subprocess.run([linker, "-S", *paths, "-o", str(out_p)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"llvm-link failed while merging Actor modules:\n{proc.stderr or proc.stdout}")
        return out_p.read_text(encoding="utf-8")


def audit_and_parse_actor_llvm(
    ir_text_or_list: str | Sequence[str],
    *,
    init_symbol: str,
    drive_symbol: str,
    step_symbol: str,
    stage: Literal["pre_link"] = "pre_link",
    target: Literal["gpu", "cpu"] = "gpu",
    allow_debug_log: bool = False,
    llvm_link_bin: str | None = None,
) -> str:
    """pre-link single-actor bare-metal audit.

    Enforces exact 3-entry C-ABI signatures on exported init/drive/step, allows arbitrary LLVM types
    (double, structs) inside internal/private helper functions, and rejects mutable globals,
    non-whitelisted extern declarations, `invoke`, and dynamic `alloca`.
    """
    if isinstance(ir_text_or_list, str):
        merged = ir_text_or_list
    else:
        if not ir_text_or_list:
            raise ValueError("RTLJ_ABI_BAD_SIGNATURE: Empty LLVM IR module list")
        merged = _link_actor_ir_modules(list(ir_text_or_list), llvm_link_bin=llvm_link_bin)

    stripped_raw = strip_llvm_module_headers(merged)
    if _INVOKE_RE.search(_mask_non_symbol_strings(_strip_ir_comments(stripped_raw))):
        raise ValueError(
            "RTLJ_ABI_INVOKE_FORBIDDEN: Actor LLVM IR contains 'invoke' exception unwinding instruction; "
            "compile with -fno-exceptions."
        )
    cleaned = strip_llvm_module_headers(_canonicalize_llvm_ir(stripped_raw))
    cleaned = re.sub(r"^; ModuleID = .*\n?", "", cleaned, flags=re.MULTILINE)
    no_comments = _strip_ir_comments(cleaned)

    # 1. Reject `invoke` exception unwinding
    if _INVOKE_RE.search(_mask_non_symbol_strings(no_comments)):
        raise ValueError(
            "RTLJ_ABI_INVOKE_FORBIDDEN: Actor LLVM IR contains 'invoke' exception unwinding instruction; "
            "compile with -fno-exceptions."
        )

    # 2. Reject dynamic-size `alloca` (on canonical single-line verified LLVM IR)
    dyn_alloca = _find_dynamic_alloca(no_comments)
    if dyn_alloca is not None:
        raise ValueError(
            f"RTLJ_ABI_BAD_SIGNATURE: Dynamic-size alloca '{dyn_alloca}' is forbidden in bare-metal Actor IR."
        )

    # 3. Reject mutable globals (check mutability keyword before initializer/type; mask quoted strings)
    for m in _GLOBAL_RE.finditer(no_comments):
        gname = m.group(1) if m.group(1) is not None else m.group(2)
        rhs_masked = re.sub(r'"[^"]*"', '""', m.group(3))
        rhs_toks = rhs_masked.split()
        # In canonical LLVM IR, every global definition has either `global` or `constant` as its kind keyword
        for tok in rhs_toks:
            if tok == "constant":
                break
            if tok == "global":
                raise ValueError(
                    f"RTLJ_ABI_BAD_SIGNATURE: Actor LLVM IR forbids mutable global '@{gname}'; "
                    "store mutable state inside 16-byte aligned %ctx."
                )

    # 4. Reject non-whitelisted external declarations
    for m in _DECLARE_RE.finditer(no_comments):
        fname = m.group(1)
        if fname == "rtljet_cpu_log" and target == "cpu" and allow_debug_log:
            continue
        if not fname.startswith(_SAFE_LLVM_INTRINSICS):
            raise ValueError(
                f"RTLJ_ABI_BAD_SIGNATURE: Actor LLVM IR forbids external declaration '@{fname}' "
                "(no heap allocation, libc, or libm allowed)."
            )

    # 5. Reject direct calls to forbidden functions
    for m in re.finditer(r"\bcall\b[^@\n]*?@([a-zA-Z0-9_.$]+)\s*\(", no_comments):
        fname = m.group(1)
        if fname == "rtljet_cpu_log" and target == "cpu" and allow_debug_log:
            continue
        if fname in _FORBIDDEN_CALLS or (fname.startswith("llvm.") and not fname.startswith(_SAFE_LLVM_INTRINSICS)):
            raise ValueError(f"RTLJ_ABI_BAD_SIGNATURE: Actor LLVM IR forbids call to '@{fname}'.")

    # 6. Verify exact 3-entry exported ABI signatures (internal helpers may use double/structs)
    found: dict[str, tuple[str, tuple[str, ...], bool]] = {}
    for m in _ANY_DEFINE_HDR_RE.finditer(no_comments):
        fname, ret_ty, ptypes, has_bad_attr = _parse_abi_func_signature(no_comments, m)
        found[fname] = (ret_ty, ptypes, has_bad_attr)

    expected_sigs = {
        init_symbol: ("void", ("ptr", "i64")),
        drive_symbol: ("void", ("ptr", "ptr")),
        step_symbol: ("i32", ("ptr", "ptr", "ptr")),
    }
    for sym, (exp_ret, exp_params) in expected_sigs.items():
        if sym not in found:
            raise ValueError(
                f"RTLJ_ABI_BAD_SIGNATURE: Required Actor ABI symbol '@{sym}' not found in LLVM IR"
            )
        ret_ty, ptypes, has_bad_attr = found[sym]
        if has_bad_attr or ret_ty != exp_ret or ptypes != exp_params:
            raise ValueError(
                f"RTLJ_ABI_BAD_SIGNATURE: Actor ABI symbol '@{sym}' must have signature "
                f"'{exp_ret} ({', '.join(exp_params)})' without byval/inalloca/sret, "
                f"got '{ret_ty} ({', '.join(ptypes)})'"
            )

    return cleaned


# === Pre-Link Symbol Namespacing & Post-Link Internalization ===


def namespace_llvm_module(
    ir_text: str,
    mod_id: str,
    exported_symbols: Mapping[str, str],
) -> str:
    """Rename internal/private helpers, globals, and named structs with `mod_id`, and rename
    exported entry symbols to their prefixed external names while keeping external linkage for `llvm-link`.

    Args:
        ir_text: Cleaned LLVM IR module text.
        mod_id: Short unique hex identifier for this module.
        exported_symbols: Mapping {orig_sym_name: new_external_sym_name} (without '@').
    """
    ir_text = strip_llvm_module_headers(_canonicalize_llvm_ir(strip_llvm_module_headers(ir_text)))
    prefix = f"__rtljet_m{mod_id}_"
    no_comments = _strip_ir_comments(ir_text)

    # Collect defined functions, defined globals, and named struct types
    defined_funcs: set[str] = set()
    for m in _ANY_DEFINE_HDR_RE.finditer(no_comments):
        defined_funcs.add(m.group("name").strip('"'))

    defined_globals: set[str] = set()
    for m in _GLOBAL_RE.finditer(no_comments):
        defined_globals.add(m.group(1) or m.group(2))

    named_structs: set[str] = set()
    for m in re.finditer(r"^\s*%([a-zA-Z0-9_.\-]+)\s*=\s*type\b", no_comments, re.MULTILINE):
        named_structs.add(m.group(1))

    sym_rename: dict[str, str] = {}
    for orig, new_name in exported_symbols.items():
        sym_rename[orig] = new_name
    for fn in defined_funcs:
        if fn not in sym_rename:
            sym_rename[fn] = f"{prefix}fn_{fn}"
    for gl in defined_globals:
        if gl not in sym_rename:
            sym_rename[gl] = f"{prefix}gv_{gl}"

    struct_rename: dict[str, str] = {st: f"{prefix}ty_{st}" for st in named_structs}

    # Replace @symbol and @"symbol" occurrences (boundary-safe, quote-aware comments, preserve quotes when needed)
    out_lines: list[str] = []
    sym_keys = sorted(sym_rename, key=len, reverse=True)
    sym_pat = (
        re.compile(
            r'@(?:"('
            + "|".join(re.escape(k) for k in sym_keys)
            + r')"|('
            + "|".join(re.escape(k) for k in sym_keys)
            + r")(?![a-zA-Z0-9_.\-$]))"
        )
        if sym_keys
        else None
    )
    st_pat = (
        re.compile(r"%(" + "|".join(re.escape(k) for k in sorted(struct_rename, key=len, reverse=True)) + r")(?![a-zA-Z0-9_.\-])")
        if struct_rename
        else None
    )

    from rtljet.verify.ir import _strip_ir_line_comment

    def _rewrite_code_outside_strings(code: str) -> str:
        """Rewrite @sym and %struct tokens without touching contents of string literals (e.g. c\"...\")."""
        parts: list[str] = []
        i = 0
        n = len(code)
        buf_start = 0
        while i < n:
            if code[i] == '"' and (i == 0 or code[i - 1] not in ("@", "%")):
                # Flush unquoted segment
                seg = code[buf_start:i]
                if sym_pat is not None:
                    seg = sym_pat.sub(lambda m: _fmt_llvm_global_sym(sym_rename[m.group(1) or m.group(2)]), seg)
                if st_pat is not None:
                    seg = st_pat.sub(lambda m: "%" + struct_rename[m.group(1)], seg)
                parts.append(seg)
                # Copy string literal verbatim
                str_start = i
                i += 1
                escaped = False
                while i < n:
                    c2 = code[i]
                    if escaped:
                        escaped = False
                    elif c2 == "\\":
                        escaped = True
                    elif c2 == '"':
                        i += 1
                        break
                    i += 1
                parts.append(code[str_start:i])
                buf_start = i
            else:
                i += 1
        tail = code[buf_start:]
        if sym_pat is not None:
            tail = sym_pat.sub(lambda m: _fmt_llvm_global_sym(sym_rename[m.group(1) or m.group(2)]), tail)
        if st_pat is not None:
            tail = st_pat.sub(lambda m: "%" + struct_rename[m.group(1)], tail)
        parts.append(tail)
        return "".join(parts)

    exported_new_set = set(exported_symbols.values())
    for raw_line in ir_text.splitlines():
        code = _strip_ir_line_comment(raw_line)
        comment = raw_line[len(code) :]
        code = _rewrite_code_outside_strings(code)

        # Ensure non-exported defined functions and globals have `internal` linkage, while exported entries stay external
        stripped = code.lstrip()
        if stripped.startswith("define "):
            dm = _ANY_DEFINE_HDR_RE.match(code)
            if dm is not None:
                cur_name = dm.group("name").strip('"')
                if cur_name not in exported_new_set:
                    if not re.match(r"^\s*define\s+(?:internal|private)\b", code):
                        code = re.sub(r"^(\s*define\s+)(?:dso_local\s+|external\s+|linkonce_odr\s+|weak\s+)?", r"\1internal ", code, count=1)
                else:
                    code = re.sub(r"^(\s*define\s+)(?:internal|private)\s+", r"\1", code, count=1)
        elif stripped.startswith("@") and "=" in stripped:
            gm = _GLOBAL_RE.match(code)
            if gm is not None:
                gname = gm.group(1) if gm.group(1) is not None else gm.group(2)
                if gname not in exported_new_set:
                    rhs = gm.group(3).lstrip()
                    if not re.match(r"^(?:internal|private)\b", rhs):
                        code = re.sub(
                            r'^(\s*@(?:"[^"]*"|[a-zA-Z0-9_.\-$]+)\s*=\s*)(?:dso_local\s+|external\s+|linkonce_odr\s+|weak\s+)?',
                            r"\1internal ",
                            code,
                            count=1,
                        )
        out_lines.append(code + comment)

    return "\n".join(out_lines)



# === ActorModel ===


@dataclass(frozen=True)
class ActorModel:
    """Target-independent bare-metal Actor artifact (from @bfm, @sequencer, C99, or external .ll)."""

    meta: ActorMeta
    llvm_ir: str | None = None
    cpu_llvm_ir: str | None = None
    c_source: str | None = None
    c_flags: tuple[str, ...] = ()
    link_llvm: tuple[str, ...] = ()
    include_dirs: tuple[str, ...] = ()
    clang_bin: str | None = None

    def __post_init__(self) -> None:
        self.meta.validate()

    def _compile_c_for_target(self, target: Literal["gpu", "cpu"]) -> str:
        assert self.c_source is not None
        check_llvm_toolchain_versions(clang_bin=self.clang_bin, required=("clang", "llvm-link", "opt", "llc"))
        clang = self.clang_bin or find_tool("clang")
        if not clang:
            raise FileNotFoundError("clang not found in PATH or managed toolchain")
        with tempfile.TemporaryDirectory(prefix="rtljet_actc_") as td:
            td_p = Path(td)
            c_path = td_p / f"{self.meta.name}.c"
            c_path.write_text(self.c_source, encoding="utf-8")
            ll_path = td_p / f"{self.meta.name}.ll"
            cmd = [
                clang,
                "-O2",
                "-S",
                "-emit-llvm",
                "-fno-discard-value-names",
                "-ffreestanding",
                "-fno-builtin",
            ]
            if target == "gpu":
                cmd.append("--target=nvptx64-nvidia-cuda")
            elif sys.platform == "win32":
                cmd.append("--target=x86_64-w64-mingw32")
            for inc in self.include_dirs:
                cmd.extend(["-I", inc])
            cmd.extend(self.c_flags)
            cmd.extend([str(c_path), "-o", str(ll_path)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"clang compilation of ActorModel '{self.meta.name}' ({target}) failed:\n"
                    f"{proc.stderr or proc.stdout}"
                )
            shim_ll = ll_path.read_text(encoding="utf-8")
        shim_ll = re.sub(
            r'^source_filename\s*=\s*"[^"]*"$',
            f'source_filename = "{self.meta.name}.c"',
            shim_ll,
            flags=re.MULTILINE,
        )
        modules = [shim_ll, *self.link_llvm]
        return audit_and_parse_actor_llvm(
            modules,
            init_symbol=self.meta.init_symbol,
            drive_symbol=self.meta.drive_symbol,
            step_symbol=self.meta.step_symbol,
            stage="pre_link",
            target=target,
            allow_debug_log=(target == "cpu" and self.meta.uses_debug_log),
        )

    def resolve_ir(self, target: Literal["gpu", "cpu"] = "gpu", *, debug_msg_base: int = 0) -> str:
        """Return audited bare-metal LLVM IR for the requested target ('gpu' or 'cpu')."""
        if self.c_source is not None:
            return self._compile_c_for_target(target)
        raw = self.cpu_llvm_ir if (target == "cpu" and self.cpu_llvm_ir is not None) else self.llvm_ir
        if raw is None:
            raise ValueError(f"ActorModel '{self.meta.name}' has no LLVM IR or C source")
        if target == "cpu" and "__DEBUG_LOG_ID_" in raw:
            raw = re.sub(
                r"__DEBUG_LOG_ID_(\d+)__",
                lambda m: str(debug_msg_base + int(m.group(1))),
                raw,
            )
        return audit_and_parse_actor_llvm(
            raw,
            init_symbol=self.meta.init_symbol,
            drive_symbol=self.meta.drive_symbol,
            step_symbol=self.meta.step_symbol,
            stage="pre_link",
            target=target,
            allow_debug_log=(target == "cpu" and self.meta.uses_debug_log),
        )

    @classmethod
    def from_llvm(
        cls,
        sources_or_ir: str | Path | Sequence[str | Path],
        *,
        init_symbol: str,
        drive_symbol: str,
        step_symbol: str,
        state_bytes: int,
        drive_ports: Mapping[str, Any],
        observe_ports: Mapping[str, Any],
        name: str | None = None,
        has_std_header: bool = False,
        check_sites: Sequence[str] = (),
        check_hits_offset: int | None = None,
        uses_prng: bool = False,
        llvm_link_bin: str | None = None,
    ) -> ActorModel:
        """Load one or more bare-metal LLVM IR (.ll) files/strings into an audited ActorModel."""
        items = [sources_or_ir] if isinstance(sources_or_ir, (str, Path)) else list(sources_or_ir)
        ir_list: list[str] = []
        for item in items:
            if isinstance(item, Path):
                if not item.is_file():
                    raise FileNotFoundError(f"Actor LLVM IR file not found: {item}")
                ir_list.append(item.read_text(encoding="utf-8"))
            elif "\n" not in item and Path(item).is_file():
                ir_list.append(Path(item).read_text(encoding="utf-8"))
            else:
                ir_list.append(item)

        audited = audit_and_parse_actor_llvm(
            ir_list,
            init_symbol=init_symbol,
            drive_symbol=drive_symbol,
            step_symbol=step_symbol,
            stage="pre_link",
            target="gpu",
            llvm_link_bin=llvm_link_bin,
        )
        ports, in_bytes, out_bytes = compute_port_struct_layout(drive_ports, observe_ports)
        fault_table: tuple[ActorFaultDesc, ...] = (
            ActorFaultDesc(code=-1, name="external_fault", kind="external", detail="external actor fault"),
        )
        actor_name = name or step_symbol
        meta = ActorMeta(
            name=actor_name,
            init_symbol=init_symbol,
            drive_symbol=drive_symbol,
            step_symbol=step_symbol,
            state_bytes=state_bytes,
            state_align=ACTOR_CTX_ALIGN,
            in_struct_bytes=in_bytes,
            out_struct_bytes=out_bytes,
            has_std_header=has_std_header,
            ports=ports,
            fault_table=fault_table,
            fault_table_hash=compute_fault_table_hash(fault_table),
            check_sites=tuple(check_sites),
            check_hits_offset=check_hits_offset,
            uses_prng=uses_prng,
        )
        return cls(meta=meta, llvm_ir=audited)

    @classmethod
    def from_c(
        cls,
        source_or_code: str | Path,
        *,
        init_symbol: str,
        drive_symbol: str,
        step_symbol: str,
        state_bytes: int,
        drive_ports: Mapping[str, Any],
        observe_ports: Mapping[str, Any],
        link_llvm: Sequence[str | Path] = (),
        include_dirs: Sequence[str | Path] = (),
        extra_flags: Sequence[str] = (),
        name: str | None = None,
        has_std_header: bool = False,
        clang_bin: str | None = None,
    ) -> ActorModel:
        """Create a target-independent C99 ActorModel (deferred target compilation for GPU & CPU)."""
        inc_list = [str(Path(d).resolve()) for d in include_dirs]
        if isinstance(source_or_code, Path):
            if not source_or_code.is_file():
                raise FileNotFoundError(f"Actor C source file not found: {source_or_code}")
            c_code = source_or_code.read_text(encoding="utf-8")
            parent_dir = str(source_or_code.resolve().parent)
            if parent_dir not in inc_list:
                inc_list.insert(0, parent_dir)
        elif "\n" not in source_or_code and Path(source_or_code).is_file():
            p = Path(source_or_code).resolve()
            c_code = p.read_text(encoding="utf-8")
            parent_dir = str(p.parent)
            if parent_dir not in inc_list:
                inc_list.insert(0, parent_dir)
        else:
            if isinstance(source_or_code, str) and "\n" not in source_or_code and source_or_code.strip().endswith(".c"):
                raise FileNotFoundError(f"Actor C source file not found: {source_or_code}")
            c_code = str(source_or_code)

        linked_texts: list[str] = []
        for item in link_llvm:
            p = Path(item)
            if isinstance(item, Path) or ("\n" not in str(item) and p.is_file()):
                if not p.is_file():
                    raise FileNotFoundError(f"Actor link_llvm file not found: {p}")
                linked_texts.append(p.read_text(encoding="utf-8"))
                p_dir = str(p.resolve().parent)
                if p_dir not in inc_list:
                    inc_list.append(p_dir)
            else:
                linked_texts.append(str(item))

        ports, in_bytes, out_bytes = compute_port_struct_layout(drive_ports, observe_ports)
        fault_table: tuple[ActorFaultDesc, ...] = (
            ActorFaultDesc(code=-1, name="external_fault", kind="external", detail="external actor fault"),
        )
        actor_name = name or step_symbol
        meta = ActorMeta(
            name=actor_name,
            init_symbol=init_symbol,
            drive_symbol=drive_symbol,
            step_symbol=step_symbol,
            state_bytes=state_bytes,
            state_align=ACTOR_CTX_ALIGN,
            in_struct_bytes=in_bytes,
            out_struct_bytes=out_bytes,
            has_std_header=has_std_header,
            ports=ports,
            fault_table=fault_table,
            fault_table_hash=compute_fault_table_hash(fault_table),
        )
        return cls(
            meta=meta,
            c_source=c_code,
            c_flags=tuple(extra_flags),
            link_llvm=tuple(linked_texts),
            include_dirs=tuple(inc_list),
            clang_bin=clang_bin,
        )

    @classmethod
    def from_sidecar(cls, ll_path: str | Path, meta_json_path: str | Path) -> ActorModel:
        """Load an external ActorModel from a .ll file and its validated JSON metadata sidecar."""
        lp = Path(ll_path)
        mp = Path(meta_json_path)
        if not lp.is_file():
            raise FileNotFoundError(f"Actor LLVM IR file not found: {lp}")
        if not mp.is_file():
            raise FileNotFoundError(f"Actor metadata sidecar not found: {mp}")
        meta = ActorMeta.from_dict(json.loads(mp.read_text(encoding="utf-8")))
        audited = audit_and_parse_actor_llvm(
            lp.read_text(encoding="utf-8"),
            init_symbol=meta.init_symbol,
            drive_symbol=meta.drive_symbol,
            step_symbol=meta.step_symbol,
            stage="pre_link",
            target="gpu",
        )
        return cls(meta=meta, llvm_ir=audited)


# === Shared Expression / Statement Compiler Base for @bfm (and reused by @sequencer) ===


def _check_debug_log_arg_purity(
    node: ast.AST,
    *,
    rng_param: str | None,
    state_param: str | None,
    state_layout: StateLayout | None,
    const_env: Mapping[str, int],
) -> None:
    """Enforce strict purity on debug_log() arguments (Locked D5=A).

    Forbids rng.* calls, state/local mutations, and dynamic array subscripts that could trigger OOB.
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.NamedExpr):
            raise ValueError("RTLJ_DEBUG_LOG_IMPURE: Assignment expression forbidden inside debug_log()")
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                if rng_param is not None and sub.func.value.id == rng_param:
                    raise ValueError(
                        f"RTLJ_DEBUG_LOG_IMPURE: PRNG call '{ast.unparse(sub)}' is forbidden inside debug_log() "
                        "(would cause GPU/CPU PRNG stream divergence)."
                    )
            if isinstance(sub.func, ast.Name) and sub.func.id in _BUILTIN_SCALARS:
                continue
            raise ValueError(
                f"RTLJ_DEBUG_LOG_IMPURE: Call '{ast.unparse(sub)}' is forbidden inside debug_log()"
            )
        if isinstance(sub, ast.Subscript):
            # Allow only compile-time constant in-bounds subscript or unsigned-type-range proven subscript;
            # reject any general dynamic array subscript that could fault with OOB!
            is_const = False
            sl = sub.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, int) and not isinstance(sl.value, bool):
                is_const = True
            elif isinstance(sl, ast.Name) and sl.id in const_env:
                is_const = True
            if not is_const:
                raise ValueError(
                    f"RTLJ_DEBUG_LOG_IMPURE: Dynamic array subscript '{ast.unparse(sub)}' is forbidden inside "
                    "debug_log() (could trigger OOB fault only on CPU); compute into a local variable first."
                )


def _eval_const_if_atom(node: ast.expr, fold_env: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id in fold_env:
        return int(fold_env[node.id])
    return None


def _eval_const_if_test(node: ast.expr, fold_env: Mapping[str, int]) -> bool | None:
    """Evaluate a pure compile-time configuration predicate (strict overflow-free whitelist)."""
    atom = _eval_const_if_atom(node, fold_env)
    if atom is not None:
        return bool(atom)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _eval_const_if_test(node.operand, fold_env)
        return (not inner) if inner is not None else None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        vals = [_eval_const_if_test(v, fold_env) for v in node.values]
        if any(v is None for v in vals):
            return None
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare):
        lhs = _eval_const_if_atom(node.left, fold_env)
        if lhs is None:
            return None
        cur = lhs
        res = True
        for op, comp in zip(node.ops, node.comparators):
            rhs = _eval_const_if_atom(comp, fold_env)
            if rhs is None:
                return None
            if isinstance(op, ast.Eq):
                ok = cur == rhs
            elif isinstance(op, ast.NotEq):
                ok = cur != rhs
            elif isinstance(op, ast.Lt):
                ok = cur < rhs
            elif isinstance(op, ast.LtE):
                ok = cur <= rhs
            elif isinstance(op, ast.Gt):
                ok = cur > rhs
            elif isinstance(op, ast.GtE):
                ok = cur >= rhs
            else:
                return None
            res = res and ok
            cur = rhs
        return res
    return None


def _collect_lowered_assigned_names(
    stmts: Sequence[ast.stmt],
    fold_env: Mapping[str, int] = {},
) -> tuple[set[str], bool]:
    """Collect local names assigned before a terminator (`return`/`break`/`continue`), matching `_compile_stmts`."""
    assigned: set[str] = set()
    for s in stmts:
        if isinstance(s, (ast.Return, ast.Break, ast.Continue)):
            return assigned, True
        if isinstance(s, ast.Assign):
            for tgt in s.targets:
                if isinstance(tgt, ast.Name):
                    assigned.add(tgt.id)
        elif isinstance(s, (ast.AnnAssign, ast.AugAssign)):
            if isinstance(s.target, ast.Name):
                assigned.add(s.target.id)
        elif isinstance(s, ast.If):
            cval = _eval_const_if_test(s.test, fold_env) if fold_env else None
            if cval is True:
                b_ass, b_term = _collect_lowered_assigned_names(s.body, fold_env)
                assigned |= b_ass
                if b_term:
                    return assigned, True
            elif cval is False:
                e_ass, e_term = _collect_lowered_assigned_names(s.orelse, fold_env) if s.orelse else (set(), False)
                assigned |= e_ass
                if e_term:
                    return assigned, True
            else:
                b_ass, b_term = _collect_lowered_assigned_names(s.body, fold_env)
                e_ass, e_term = _collect_lowered_assigned_names(s.orelse, fold_env) if s.orelse else (set(), False)
                assigned |= b_ass | e_ass
                if b_term and e_term:
                    return assigned, True
        elif isinstance(s, ast.For):
            if isinstance(s.target, ast.Name):
                assigned.add(s.target.id)
            b_ass, _ = _collect_lowered_assigned_names(s.body, fold_env)
            e_ass, _ = _collect_lowered_assigned_names(s.orelse, fold_env) if s.orelse else (set(), False)
            assigned |= b_ass | e_ass
    return assigned, False


def _collect_lowered_referenced_names(
    stmts: Sequence[ast.stmt],
    fold_env: Mapping[str, int] = {},
) -> set[str]:
    """Collect `ast.Name` identifiers referenced in statements surviving constant pruning before a terminator."""
    names: set[str] = set()

    def _walk(nodes: Sequence[ast.stmt]) -> bool:
        for s in nodes:
            if isinstance(s, (ast.Return, ast.Break, ast.Continue)):
                for n in ast.walk(s):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
                return True
            if isinstance(s, ast.If):
                cval = _eval_const_if_test(s.test, fold_env) if fold_env else None
                if cval is True:
                    if _walk(s.body):
                        return True
                elif cval is False:
                    if s.orelse and _walk(s.orelse):
                        return True
                else:
                    for n in ast.walk(s.test):
                        if isinstance(n, ast.Name):
                            names.add(n.id)
                    bt = _walk(s.body)
                    et = _walk(s.orelse) if s.orelse else False
                    if bt and et:
                        return True
            elif isinstance(s, ast.For):
                for n in ast.walk(s.target):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
                for n in ast.walk(s.iter):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
                _walk(s.body)
                if s.orelse:
                    _walk(s.orelse)
            else:
                for n in ast.walk(s):
                    if isinstance(n, ast.Name):
                        names.add(n.id)
        return False

    _walk(stmts)
    return names


def _stmts_always_terminate(stmts: Sequence[ast.stmt], fold_env: Mapping[str, int]) -> bool:
    """Return True if `stmts` unconditionally terminates (`return`/`break`/`continue`) under `fold_env`."""
    for s in stmts:
        if isinstance(s, (ast.Return, ast.Break, ast.Continue)):
            return True
        if isinstance(s, ast.If):
            cval = _eval_const_if_test(s.test, fold_env)
            if cval is True:
                if _stmts_always_terminate(s.body, fold_env):
                    return True
            elif cval is False:
                if _stmts_always_terminate(s.orelse, fold_env):
                    return True
            elif _stmts_always_terminate(s.body, fold_env) and _stmts_always_terminate(s.orelse, fold_env):
                return True
    return False


def _prune_const_ifs_inner(
    stmts: Sequence[ast.stmt],
    fold_env: Mapping[str, int],
    declared: set[str],
    outer_after_names: frozenset[str],
) -> tuple[list[ast.stmt], bool]:
    """Terminator-aware constant-`if` pruning preserving exact local-variable type bindings."""
    out: list[ast.stmt] = []
    for idx, s in enumerate(stmts):
        if isinstance(s, (ast.Return, ast.Break, ast.Continue)):
            out.append(s)
            return out, True
        rest_names = _collect_lowered_referenced_names(stmts[idx + 1 :], fold_env)
        after_names = outer_after_names | rest_names
        if isinstance(s, ast.If):
            cval = _eval_const_if_test(s.test, fold_env)
            if cval is True or cval is False:
                live = s.body if cval is True else s.orelse
                dead = s.orelse if cval is True else s.body
                live_terminates = _stmts_always_terminate(live, fold_env)
                effective_after = outer_after_names if live_terminates else after_names
                live_decl = set(declared)
                live_pruned, live_term = _prune_const_ifs_inner(
                    live, fold_env, live_decl, effective_after
                )
                dead_assigned, _ = _collect_lowered_assigned_names(dead)
                dead_new_locals = dead_assigned - declared
                surviving_names = _collect_lowered_referenced_names(live_pruned, fold_env) | effective_after
                if not (dead_new_locals & surviving_names):
                    declared.update(live_decl)
                    out.extend(live_pruned)
                    if live_term:
                        return out, True
                    continue
            else_names = _collect_lowered_referenced_names(s.orelse, fold_env)
            both_term = (
                bool(s.orelse)
                and _stmts_always_terminate(s.body, fold_env)
                and _stmts_always_terminate(s.orelse, fold_env)
            )
            branch_after = outer_after_names if both_term else after_names
            new_body, body_term = _prune_const_ifs_inner(
                s.body, fold_env, declared, branch_after | else_names
            )
            new_body = new_body or [ast.copy_location(ast.Pass(), s)]
            if s.orelse:
                new_else, else_term = _prune_const_ifs_inner(
                    s.orelse, fold_env, declared, branch_after
                )
            else:
                new_else, else_term = [], False
            s_copy = ast.If(test=s.test, body=new_body, orelse=new_else)
            ast.copy_location(s_copy, s)
            out.append(s_copy)
            if body_term and else_term:
                return out, True
        elif isinstance(s, ast.For):
            if isinstance(s.target, ast.Name):
                declared.add(s.target.id)
            else_names = _collect_lowered_referenced_names(s.orelse, fold_env)
            new_body, _ = _prune_const_ifs_inner(
                s.body, fold_env, declared, after_names | else_names
            )
            new_body = new_body or [ast.copy_location(ast.Pass(), s)]
            if s.orelse:
                new_else, _ = _prune_const_ifs_inner(
                    s.orelse, fold_env, declared, after_names
                )
            else:
                new_else = []
            s_copy = ast.For(target=s.target, iter=s.iter, body=new_body, orelse=new_else)
            ast.copy_location(s_copy, s)
            out.append(s_copy)
        else:
            if isinstance(s, ast.Assign):
                for tgt in s.targets:
                    if isinstance(tgt, ast.Name):
                        declared.add(tgt.id)
            elif isinstance(s, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(s.target, ast.Name):
                    declared.add(s.target.id)
            out.append(s)
    return out, False


def _prune_const_ifs(stmts: Sequence[ast.stmt], fold_env: Mapping[str, int]) -> list[ast.stmt]:
    """Statically fold `if <const_pred>:` statements using compile-time `fold_env`."""
    pruned, _ = _prune_const_ifs_inner(stmts, fold_env, set(), frozenset())
    return pruned


class _BfmCompiler:
    """Compiles a `@bfm` Python class into a 3-entry zero-heap bare-metal ActorModel."""

    def __init__(
        self,
        cls: type,
        *,
        name: str | None = None,
        max_array_len: int = DEFAULT_GPU_MAX_ARRAY_LEN,
        max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
    ) -> None:
        self.cls = cls
        raw_name = name if name is not None else cls.__name__
        self.name = validate_cpp_identifier(raw_name, kind="actor")
        self.max_array_len = max_array_len
        self.max_actor_state_bytes = max_actor_state_bytes

        # Collect environment from module globals + defining frame
        self.env: dict[str, Any] = dict(_BUILTIN_SCALARS)
        mod = inspect.getmodule(cls)
        if mod is not None:
            self.env.update(vars(mod))
        frame = inspect.currentframe()
        # Walk up to caller outside actor.py
        while frame is not None:
            if frame.f_code.co_filename != __file__:
                self.env.update(frame.f_locals)
                break
            frame = frame.f_back
        self.const_env: dict[str, int] = {
            k: v for k, v in self.env.items() if isinstance(v, int) and not isinstance(v, bool)
        }

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas: list[str] = []
        self._body: list[str] = []
        self._locals: dict[str, tuple[str, ScalarType]] = {}
        self._init_locals: set[str] = set()
        self._terminated = False
        self._loop_stack: list[tuple[str, str]] = []

        self.uses_prng = False
        self.check_sites: list[str] = []
        self.check_descs: list[ActorFaultDesc] = []
        self.debug_log_tags: list[str] = []

        self.state_layout: StateLayout | None = None
        self.ports: tuple[ActorPortField, ...] = ()
        self.port_map: dict[str, ActorPortField] = {}
        self.in_struct_bytes = 0
        self.out_struct_bytes = 0
        self.check_hits_offset: int | None = None
        self.state_bytes = 0

        self._st_param = "st"
        self._bus_param = "bus"
        self._rng_param: str | None = "rng"
        self._emit_debug_log = False

    def _next_ssa(self, prefix: str = "t") -> str:
        s = f"%.{prefix}_{self._ssa_idx}"
        self._ssa_idx += 1
        return s

    def _next_label(self, prefix: str) -> str:
        s = f".{prefix}_{self._lbl_idx}"
        self._lbl_idx += 1
        return s

    def _emit(self, line: str) -> None:
        self._body.append(line)

    def _declare_local(self, name: str, dtype: ScalarType) -> str:
        if name in self._locals:
            return self._locals[name][0]
        ptr = f"%.loc.{name}"
        self._allocas.append(f"  {ptr} = alloca {dtype.llvm_type}, align {dtype.align}")
        self._locals[name] = (ptr, dtype)
        return ptr

    def _coerce(self, val: _Val, target: ScalarType) -> _Val:
        if val.const_int is not None:
            masked = target(val.const_int)
            return _Val(ssa=str(masked), dtype=target, const_int=masked)
        if val.dtype.width == target.width:
            return _Val(ssa=val.ssa, dtype=target)
        res = self._next_ssa("cv")
        if val.dtype.width > target.width:
            self._emit(f"  {res} = trunc {val.dtype.llvm_type} {val.ssa} to {target.llvm_type}")
        else:
            op = "sext" if val.dtype.signed else "zext"
            self._emit(f"  {res} = {op} {val.dtype.llvm_type} {val.ssa} to {target.llvm_type}")
        return _Val(ssa=res, dtype=target)

    def _to_i1(self, val: _Val) -> _Val:
        if val.const_int is not None:
            b = 1 if val.const_int != 0 else 0
            return _Val(ssa=str(b), dtype=u1, const_int=b)
        if val.dtype.width == 1:
            return _Val(ssa=val.ssa, dtype=u1)
        res = self._next_ssa("cond")
        self._emit(f"  {res} = icmp ne {val.dtype.llvm_type} {val.ssa}, 0")
        return _Val(ssa=res, dtype=u1)

    def _common_type(self, a: _Val, b: _Val) -> ScalarType:
        if a.const_int is not None and b.const_int is None and b.dtype.fits(a.const_int):
            return b.dtype
        if b.const_int is not None and a.const_int is None and a.dtype.fits(b.const_int):
            return a.dtype
        if a.dtype.signed != b.dtype.signed:
            raise ValueError(
                f"Cannot implicitly mix signed ({a.dtype if a.dtype.signed else b.dtype}) and "
                f"unsigned ({b.dtype if a.dtype.signed else a.dtype}) operands in @bfm '{self.name}'; "
                "use an explicit cast like i32(x) or u32(x)."
            )
        w = max(a.dtype.width, b.dtype.width)
        return ScalarType(f"{'i' if a.dtype.signed else 'u'}{w}", w, a.dtype.signed)

    def _eval_const_int(self, node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval_const_int(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._eval_const_int(node.operand)
        if isinstance(node, ast.Name) and node.id in self.const_env:
            return self.const_env[node.id]
        raise ValueError(f"Expected compile-time integer constant in @bfm '{self.name}', got {ast.dump(node)}")

    def _ctx_gep(self, offset: int) -> str:
        p = self._next_ssa("cgp")
        self._emit(f"  {p} = getelementptr inbounds i8, ptr %ctx, i64 {offset}")
        return p

    def _port_scalar_type(self, pf: ActorPortField) -> ScalarType:
        if pf.width > 64:
            raise ValueError(
                f"RTLJ_PORT_WIDTH_MISMATCH: @bfm '{self.name}' port '{pf.name}' width {pf.width} > 64; "
                "use ActorModel.from_c / from_llvm for >64-bit ports."
            )
        return ScalarType(f"{'i' if pf.signed else 'u'}{pf.width}", pf.width, pf.signed)

    def _load_port_field(self, pf: ActorPortField, struct_ptr: str) -> _Val:
        pty = self._port_scalar_type(pf)
        gp = self._next_ssa("pgp")
        self._emit(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {pf.offset}")
        if pty.width == 1:
            raw8 = self._next_ssa("pld8")
            v = self._next_ssa("pld1")
            self._emit(f"  {raw8} = load i8, ptr {gp}, align 1")
            self._emit(f"  {v} = trunc i8 {raw8} to i1")
            return _Val(ssa=v, dtype=u1)
        sb = pf.storage_bytes
        if sb * 8 == pty.width:
            v = self._next_ssa("pld")
            self._emit(f"  {v} = load i{pty.width}, ptr {gp}, align {pf.align}")
            return _Val(ssa=v, dtype=pty)
        raw = self._next_ssa("pldr")
        v = self._next_ssa("pldt")
        self._emit(f"  {raw} = load i{sb * 8}, ptr {gp}, align {pf.align}")
        self._emit(f"  {v} = trunc i{sb * 8} {raw} to i{pty.width}")
        return _Val(ssa=v, dtype=pty)

    def _store_port_field(self, pf: ActorPortField, struct_ptr: str, val: _Val) -> None:
        pty = self._port_scalar_type(pf)
        cv = self._coerce(val, pty)
        gp = self._next_ssa("pgp")
        self._emit(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {pf.offset}")
        sb = pf.storage_bytes
        if pty.width == 1:
            ext8 = self._next_ssa("pst8")
            self._emit(f"  {ext8} = zext i1 {cv.ssa} to i8")
            self._emit(f"  store i8 {ext8}, ptr {gp}, align 1")
        elif sb * 8 == pty.width:
            self._emit(f"  store i{pty.width} {cv.ssa}, ptr {gp}, align {pf.align}")
        else:
            op = "sext" if pty.signed else "zext"
            ext = self._next_ssa("pste")
            self._emit(f"  {ext} = {op} i{pty.width} {cv.ssa} to i{sb * 8}")
            self._emit(f"  store i{sb * 8} {ext}, ptr {gp}, align {pf.align}")

    def _emit_fault_return(self, code: int, actual_i64: str, expected_i64: str) -> None:
        """Write fault payload into 48B standard header and return negative fault code."""
        p_st = self._ctx_gep(0)
        p_fc = self._ctx_gep(24)
        p_act = self._ctx_gep(32)
        p_exp = self._ctx_gep(40)
        self._emit(f"  store i8 {ACTOR_STATUS_FAULT}, ptr {p_st}, align 1")
        self._emit(f"  store i32 {abs(code)}, ptr {p_fc}, align 4")
        self._emit(f"  store i64 {actual_i64}, ptr {p_act}, align 8")
        self._emit(f"  store i64 {expected_i64}, ptr {p_exp}, align 8")
        self._emit(f"  ret i32 {code}")

    def _compile_state_array_gep_guarded(self, node: ast.Subscript) -> tuple[StateField, str]:
        assert self.state_layout is not None
        if not (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == self._st_param
        ):
            raise ValueError(f"Unsupported subscript '{ast.unparse(node)}' in @bfm '{self.name}'")
        fname = node.value.attr
        if fname not in self.state_layout.field_map:
            raise ValueError(f"State '{self.state_layout.cls_name}' has no field '{fname}'")
        f = self.state_layout.field_map[fname]
        if not isinstance(f.dtype, ArrayType):
            raise ValueError(f"State field '{self.state_layout.cls_name}.{fname}' is scalar, not an Array")
        arr_ty = f.dtype
        idx_val = self._compile_expr(node.slice)

        # 1. Compile-time constant index: O(1) GEP, zero branch
        if idx_val.const_int is not None:
            k = idx_val.const_int
            if not (0 <= k < arr_ty.length):
                raise ValueError(
                    f"RTLJ_ARR_CONST_OOB: Constant index {k} out of range [0, {arr_ty.length - 1}] "
                    f"for '{self.state_layout.cls_name}.{fname}'"
                )
            return f, self._ctx_gep(f.offset + k * arr_ty.elem_stride)

        # Convert index to i64 (sext if signed, zext if unsigned)
        if idx_val.dtype.width == 64:
            idx64 = idx_val.ssa
        else:
            op = "sext" if idx_val.dtype.signed else "zext"
            idx64 = self._next_ssa("i64")
            self._emit(f"  {idx64} = {op} {idx_val.dtype.llvm_type} {idx_val.ssa} to i64")

        # 2. Unsigned type-range statically proven safe: zero branch!
        need_guard = not ((not idx_val.dtype.signed) and idx_val.dtype.max_value < arr_ty.length)
        if need_guard:
            oob_cmp = self._next_ssa("oob")
            oob_lbl = self._next_label("arr_oob")
            ok_lbl = self._next_label("arr_ok")
            self._emit(f"  {oob_cmp} = icmp uge i64 {idx64}, {arr_ty.length}")
            self._emit(f"  br i1 {oob_cmp}, label %{oob_lbl}, label %{ok_lbl}")
            self._emit(f"{oob_lbl}:")
            self._emit_fault_return(ACTOR_FAULT_OOB, idx64, str(arr_ty.length))
            self._emit(f"{ok_lbl}:")

        if arr_ty.elem_stride == 1:
            scaled = idx64
        else:
            scaled = self._next_ssa("ascl")
            self._emit(f"  {scaled} = mul i64 {idx64}, {arr_ty.elem_stride}")
        byte_off = self._next_ssa("aoff")
        self._emit(f"  {byte_off} = add i64 {scaled}, {f.offset}")
        p = self._next_ssa("agep")
        self._emit(f"  {p} = getelementptr inbounds i8, ptr %ctx, i64 {byte_off}")
        return f, p

    def _emit_rng_u32(self) -> _Val:
        self.uses_prng = True
        p_ctr = self._ctx_gep(8)
        p_salt = self._ctx_gep(12)
        p_seed = self._ctx_gep(16)
        p_inst = self._ctx_gep(20)
        ctr = self._next_ssa("rctr")
        ctr_n = self._next_ssa("rctrn")
        salt = self._next_ssa("rsalt")
        seed = self._next_ssa("rseed")
        inst = self._next_ssa("rinst")
        rv = self._next_ssa("rval")
        self._emit(f"  {ctr} = load i32, ptr {p_ctr}, align 4")
        self._emit(f"  {ctr_n} = add i32 {ctr}, 1")
        self._emit(f"  store i32 {ctr_n}, ptr {p_ctr}, align 4")
        self._emit(f"  {salt} = load i32, ptr {p_salt}, align 4")
        self._emit(f"  {seed} = load i32, ptr {p_seed}, align 4")
        self._emit(f"  {inst} = load i32, ptr {p_inst}, align 4")
        self._emit(
            f"  {rv} = call i32 @__rtljet_actor_philox4x32_10(i32 {ctr}, i32 {salt}, i32 {seed}, i32 {inst})"
        )
        return _Val(ssa=rv, dtype=u32)

    def _compile_expr(self, node: ast.expr) -> _Val:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                v = int(node.value)
                return _Val(ssa=str(v), dtype=u1, const_int=v)
            if isinstance(node.value, int):
                ty = _infer_literal_type(node.value)
                return _Val(ssa=str(node.value), dtype=ty, const_int=node.value)
            raise ValueError(f"Unsupported constant {node.value!r} in @bfm '{self.name}'")

        if isinstance(node, ast.Name):
            if node.id in self._locals:
                if node.id not in self._init_locals:
                    raise ValueError(f"Local variable '{node.id}' read before assignment in @bfm '{self.name}'")
                ptr, dtype = self._locals[node.id]
                v = self._next_ssa("ld")
                self._emit(f"  {v} = load {dtype.llvm_type}, ptr {ptr}, align {dtype.align}")
                return _Val(ssa=v, dtype=dtype)
            if node.id in self.const_env:
                c = self.const_env[node.id]
                return _Val(ssa=str(c), dtype=_infer_literal_type(c), const_int=c)
            raise ValueError(f"Undefined variable '{node.id}' in @bfm '{self.name}'")

        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base == self._st_param and self.state_layout is not None:
                if node.attr not in self.state_layout.field_map:
                    raise ValueError(f"State '{self.state_layout.cls_name}' has no field '{node.attr}'")
                f = self.state_layout.field_map[node.attr]
                if isinstance(f.dtype, ArrayType):
                    raise ValueError(f"Array field '{self.state_layout.cls_name}.{node.attr}' must be indexed")
                p = self._ctx_gep(f.offset)
                v = self._next_ssa("sld")
                self._emit(f"  {v} = load {f.dtype.llvm_type}, ptr {p}, align {f.dtype.align}")
                return _Val(ssa=v, dtype=f.dtype)
            if base == self._bus_param:
                if node.attr not in self.port_map:
                    raise ValueError(f"@bfm '{self.name}' has no port '{node.attr}'")
                pf = self.port_map[node.attr]
                sptr = "%dut_in" if pf.direction == "drive" else "%dut_out"
                return self._load_port_field(pf, sptr)
            raise ValueError(f"Unsupported attribute access '{ast.unparse(node)}' in @bfm '{self.name}'")

        if isinstance(node, ast.Subscript):
            f, elem_ptr = self._compile_state_array_gep_guarded(node)
            assert isinstance(f.dtype, ArrayType)
            elem_ty = f.dtype.elem
            if elem_ty.width == 1:
                raw8 = self._next_ssa("ald8")
                v = self._next_ssa("ald1")
                self._emit(f"  {raw8} = load i8, ptr {elem_ptr}, align 1")
                self._emit(f"  {v} = trunc i8 {raw8} to i1")
                return _Val(ssa=v, dtype=u1)
            v = self._next_ssa("ald")
            self._emit(f"  {v} = load {elem_ty.llvm_type}, ptr {elem_ptr}, align {elem_ty.align}")
            return _Val(ssa=v, dtype=elem_ty)

        if isinstance(node, ast.UnaryOp):
            operand = self._compile_expr(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                if operand.const_int is not None:
                    nv = -operand.const_int
                    return _Val(ssa=str(nv), dtype=_infer_literal_type(nv), const_int=nv)
                res = self._next_ssa("neg")
                self._emit(f"  {res} = sub {operand.dtype.llvm_type} 0, {operand.ssa}")
                return _Val(ssa=res, dtype=operand.dtype)
            if isinstance(node.op, ast.Invert):
                res = self._next_ssa("inv")
                self._emit(f"  {res} = xor {operand.dtype.llvm_type} {operand.ssa}, -1")
                return _Val(ssa=res, dtype=operand.dtype)
            if isinstance(node.op, ast.Not):
                b = self._to_i1(operand)
                res = self._next_ssa("not")
                self._emit(f"  {res} = xor i1 {b.ssa}, 1")
                return _Val(ssa=res, dtype=u1)
            raise ValueError(f"Unsupported unary operator {type(node.op).__name__} in @bfm")

        if isinstance(node, ast.BinOp):
            lhs = self._compile_expr(node.left)
            rhs = self._compile_expr(node.right)
            if isinstance(node.op, ast.Div):
                raise ValueError("Floating-point division '/' is forbidden in @bfm; use integer '//'")
            if isinstance(node.op, ast.Pow):
                raise ValueError("Power operator '**' is forbidden in @bfm")
            if isinstance(node.op, (ast.LShift, ast.RShift)):
                out_ty = lhs.dtype
                lv = self._coerce(lhs, out_ty)
                op_name = "shl" if isinstance(node.op, ast.LShift) else ("ashr" if out_ty.signed else "lshr")
                if rhs.const_int is not None:
                    if not (0 <= rhs.const_int < out_ty.width):
                        raise ValueError(f"Constant shift {rhs.const_int} out of range for {out_ty}")
                    rv = self._coerce(rhs, out_ty)
                    res = self._next_ssa("sh")
                    self._emit(f"  {res} = {op_name} {out_ty.llvm_type} {lv.ssa}, {rv.ssa}")
                    return _Val(ssa=res, dtype=out_ty)
                chk_ty = ScalarType(f"u{max(rhs.dtype.width, 32)}", max(rhs.dtype.width, 32), False)
                r_chk = self._coerce(rhs, chk_ty)
                in_rng = self._next_ssa("shrng")
                self._emit(f"  {in_rng} = icmp ult {chk_ty.llvm_type} {r_chk.ssa}, {out_ty.width}")
                rv_raw = self._coerce(rhs, out_ty)
                rv_safe = self._next_ssa("shamt")
                self._emit(f"  {rv_safe} = select i1 {in_rng}, {out_ty.llvm_type} {rv_raw.ssa}, {out_ty.llvm_type} 0")
                sh_v = self._next_ssa("sh")
                self._emit(f"  {sh_v} = {op_name} {out_ty.llvm_type} {lv.ssa}, {rv_safe}")
                if op_name == "ashr":
                    oob_v = self._next_ssa("shoob")
                    self._emit(f"  {oob_v} = ashr {out_ty.llvm_type} {lv.ssa}, {out_ty.width - 1}")
                else:
                    oob_v = "0"
                res = self._next_ssa("shres")
                self._emit(f"  {res} = select i1 {in_rng}, {out_ty.llvm_type} {sh_v}, {out_ty.llvm_type} {oob_v}")
                return _Val(ssa=res, dtype=out_ty)

            cty = self._common_type(lhs, rhs)
            lv = self._coerce(lhs, cty)
            rv = self._coerce(rhs, cty)
            op_map: dict[type[ast.operator], str] = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.BitAnd: "and",
                ast.BitOr: "or",
                ast.BitXor: "xor",
                ast.FloorDiv: "sdiv" if cty.signed else "udiv",
                ast.Mod: "srem" if cty.signed else "urem",
            }
            llvm_op = op_map.get(type(node.op))
            if llvm_op is None:
                raise ValueError(f"Unsupported binary operator {type(node.op).__name__} in @bfm")
            if llvm_op in ("sdiv", "udiv", "srem", "urem"):
                is_zero = self._next_ssa("divz")
                self._emit(f"  {is_zero} = icmp eq {cty.llvm_type} {rv.ssa}, 0")
                if cty.signed:
                    min_int = -(1 << (cty.width - 1))
                    is_min = self._next_ssa("divmin")
                    is_m1 = self._next_ssa("divm1")
                    is_ovf = self._next_ssa("divovf")
                    is_bad = self._next_ssa("divbad")
                    self._emit(f"  {is_min} = icmp eq {cty.llvm_type} {lv.ssa}, {min_int}")
                    self._emit(f"  {is_m1} = icmp eq {cty.llvm_type} {rv.ssa}, -1")
                    self._emit(f"  {is_ovf} = and i1 {is_min}, {is_m1}")
                    self._emit(f"  {is_bad} = or i1 {is_zero}, {is_ovf}")
                    rv_safe = self._next_ssa("rvsafe")
                    self._emit(f"  {rv_safe} = select i1 {is_bad}, {cty.llvm_type} 1, {cty.llvm_type} {rv.ssa}")
                    raw = self._next_ssa("divraw")
                    self._emit(f"  {raw} = {llvm_op} {cty.llvm_type} {lv.ssa}, {rv_safe}")
                    ovf_val = str(min_int) if llvm_op == "sdiv" else "0"
                    after_ovf = self._next_ssa("divao")
                    self._emit(f"  {after_ovf} = select i1 {is_ovf}, {cty.llvm_type} {ovf_val}, {cty.llvm_type} {raw}")
                    res = self._next_ssa("b")
                    self._emit(f"  {res} = select i1 {is_zero}, {cty.llvm_type} 0, {cty.llvm_type} {after_ovf}")
                else:
                    rv_safe = self._next_ssa("rvsafe")
                    self._emit(f"  {rv_safe} = select i1 {is_zero}, {cty.llvm_type} 1, {cty.llvm_type} {rv.ssa}")
                    raw = self._next_ssa("divraw")
                    self._emit(f"  {raw} = {llvm_op} {cty.llvm_type} {lv.ssa}, {rv_safe}")
                    res = self._next_ssa("b")
                    self._emit(f"  {res} = select i1 {is_zero}, {cty.llvm_type} 0, {cty.llvm_type} {raw}")
                return _Val(ssa=res, dtype=cty)
            res = self._next_ssa("b")
            self._emit(f"  {res} = {llvm_op} {cty.llvm_type} {lv.ssa}, {rv.ssa}")
            return _Val(ssa=res, dtype=cty)

        if isinstance(node, ast.Compare):
            cur_lhs = self._compile_expr(node.left)
            acc: _Val | None = None
            for op, comp_node in zip(node.ops, node.comparators):
                cur_rhs = self._compile_expr(comp_node)
                cty = self._common_type(cur_lhs, cur_rhs)
                lv = self._coerce(cur_lhs, cty)
                rv = self._coerce(cur_rhs, cty)
                if isinstance(op, ast.Eq):
                    pred = "eq"
                elif isinstance(op, ast.NotEq):
                    pred = "ne"
                elif isinstance(op, ast.Lt):
                    pred = "slt" if cty.signed else "ult"
                elif isinstance(op, ast.LtE):
                    pred = "sle" if cty.signed else "ule"
                elif isinstance(op, ast.Gt):
                    pred = "sgt" if cty.signed else "ugt"
                elif isinstance(op, ast.GtE):
                    pred = "sge" if cty.signed else "uge"
                else:
                    raise ValueError(f"Unsupported comparison operator {type(op).__name__} in @bfm")
                c = self._next_ssa("cmp")
                self._emit(f"  {c} = icmp {pred} {cty.llvm_type} {lv.ssa}, {rv.ssa}")
                cv = _Val(ssa=c, dtype=u1)
                if acc is None:
                    acc = cv
                else:
                    m = self._next_ssa("cand")
                    self._emit(f"  {m} = and i1 {acc.ssa}, {cv.ssa}")
                    acc = _Val(ssa=m, dtype=u1)
                cur_lhs = cur_rhs
            assert acc is not None
            return acc

        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            slot = self._next_ssa("boolslot")
            self._allocas.append(f"  {slot} = alloca i1, align 1")
            done_lbl = self._next_label("bool_done")
            for idx, vnode in enumerate(node.values):
                bv = self._to_i1(self._compile_expr(vnode))
                self._emit(f"  store i1 {bv.ssa}, ptr {slot}, align 1")
                if idx + 1 < len(node.values):
                    nxt_lbl = self._next_label("bool_rhs")
                    if is_and:
                        self._emit(f"  br i1 {bv.ssa}, label %{nxt_lbl}, label %{done_lbl}")
                    else:
                        self._emit(f"  br i1 {bv.ssa}, label %{done_lbl}, label %{nxt_lbl}")
                    self._emit(f"{nxt_lbl}:")
                else:
                    self._emit(f"  br label %{done_lbl}")
            self._emit(f"{done_lbl}:")
            out = self._next_ssa("bool")
            self._emit(f"  {out} = load i1, ptr {slot}, align 1")
            return _Val(ssa=out, dtype=u1)

        if isinstance(node, ast.IfExp):
            cond = self._to_i1(self._compile_expr(node.test))
            then_lbl = self._next_label("tern_t")
            else_lbl = self._next_label("tern_f")
            merge_lbl = self._next_label("tern_m")
            self._emit(f"  br i1 {cond.ssa}, label %{then_lbl}, label %{else_lbl}")
            self._emit(f"{then_lbl}:")
            tval = self._compile_expr(node.body)
            then_end_idx = len(self._body)
            self._emit(f"{else_lbl}:")
            fval = self._compile_expr(node.orelse)
            else_end_idx = len(self._body)
            cty = self._common_type(tval, fval)
            slot = self._next_ssa("ternslot")
            self._allocas.append(f"  {slot} = alloca {cty.llvm_type}, align {cty.align}")
            saved = self._body
            extra_f: list[str] = []
            self._body = extra_f
            fv = self._coerce(fval, cty)
            self._emit(f"  store {cty.llvm_type} {fv.ssa}, ptr {slot}, align {cty.align}")
            self._emit(f"  br label %{merge_lbl}")
            extra_t: list[str] = []
            self._body = extra_t
            tv = self._coerce(tval, cty)
            self._emit(f"  store {cty.llvm_type} {tv.ssa}, ptr {slot}, align {cty.align}")
            self._emit(f"  br label %{merge_lbl}")
            self._body = saved[:then_end_idx] + extra_t + saved[then_end_idx:else_end_idx] + extra_f + saved[else_end_idx:]
            self._emit(f"{merge_lbl}:")
            res = self._next_ssa("sel")
            self._emit(f"  {res} = load {cty.llvm_type}, ptr {slot}, align {cty.align}")
            return _Val(ssa=res, dtype=cty)

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BUILTIN_SCALARS:
                if len(node.args) != 1 or node.keywords:
                    raise ValueError(f"Cast '{node.func.id}(x)' requires exactly 1 positional argument")
                arg_val = self._compile_expr(node.args[0])
                if node.func.id == "bool":
                    return self._to_i1(arg_val)
                return self._coerce(arg_val, _BUILTIN_SCALARS[node.func.id])
            if (
                self._rng_param is not None
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == self._rng_param
            ):
                mname = node.func.attr
                if mname == "u32":
                    if node.args or node.keywords:
                        raise ValueError("rng.u32() takes no arguments")
                    return self._emit_rng_u32()
                if mname == "bits":
                    if len(node.args) != 1 or node.keywords:
                        raise ValueError("rng.bits(w) takes 1 compile-time width argument")
                    w = self._eval_const_int(node.args[0])
                    if not (1 <= w <= 32):
                        raise ValueError(f"rng.bits(w) width must be in [1, 32], got {w}")
                    r32 = self._emit_rng_u32()
                    if w == 32:
                        return r32
                    mask = (1 << w) - 1
                    m_ssa = self._next_ssa("rbm")
                    self._emit(f"  {m_ssa} = and i32 {r32.ssa}, {mask}")
                    return _Val(ssa=m_ssa, dtype=u32)
                if mname == "chance":
                    if len(node.args) != 2 or node.keywords:
                        raise ValueError("rng.chance(num, den) takes 2 compile-time int arguments")
                    num = self._eval_const_int(node.args[0])
                    den = self._eval_const_int(node.args[1])
                    if den <= 0 or num < 0 or num > den:
                        raise ValueError(f"Invalid rng.chance({num}, {den})")
                    if num == 0:
                        return _Val(ssa="0", dtype=u1, const_int=0)
                    if num == den:
                        return _Val(ssa="1", dtype=u1, const_int=1)
                    r32 = self._emit_rng_u32()
                    thresh = min(0xFFFFFFFF, max(1, (num * 4294967296) // den))
                    c = self._next_ssa("rchk")
                    self._emit(f"  {c} = icmp ult i32 {r32.ssa}, {thresh}")
                    return _Val(ssa=c, dtype=u1)
            raise ValueError(f"Unsupported call '{ast.unparse(node)}' in @bfm '{self.name}'")

        raise ValueError(f"Unsupported expression '{ast.unparse(node)}' in @bfm '{self.name}'")

    def _store_target(self, target: ast.AST, val: _Val, explicit_type: ScalarType | None = None) -> None:
        if isinstance(target, ast.Name):
            if target.id in (self._st_param, self._bus_param, self._rng_param):
                raise ValueError(f"Cannot reassign parameter '{target.id}' in @bfm '{self.name}'")
            if target.id in self._locals:
                ptr, dtype = self._locals[target.id]
                if explicit_type is not None and explicit_type != dtype:
                    raise ValueError(f"Cannot redeclare local '{target.id}' from {dtype} to {explicit_type}")
                if val.const_int is None and val.dtype.width > dtype.width:
                    raise ValueError(f"Implicit narrowing of local '{target.id}' from {val.dtype} to {dtype}")
            else:
                dtype = explicit_type if explicit_type is not None else val.dtype
                ptr = self._declare_local(target.id, dtype)
            cv = self._coerce(val, dtype)
            self._emit(f"  store {dtype.llvm_type} {cv.ssa}, ptr {ptr}, align {dtype.align}")
            self._init_locals.add(target.id)
            return
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == self._st_param:
            assert self.state_layout is not None
            if target.attr not in self.state_layout.field_map:
                raise ValueError(f"State '{self.state_layout.cls_name}' has no field '{target.attr}'")
            f = self.state_layout.field_map[target.attr]
            if isinstance(f.dtype, ArrayType):
                raise ValueError(f"Cannot assign whole array '{target.attr}'; index with [idx]")
            p = self._ctx_gep(f.offset)
            cv = self._coerce(val, f.dtype)
            self._emit(f"  store {f.dtype.llvm_type} {cv.ssa}, ptr {p}, align {f.dtype.align}")
            return
        if isinstance(target, ast.Subscript):
            f, elem_ptr = self._compile_state_array_gep_guarded(target)
            assert isinstance(f.dtype, ArrayType)
            elem_ty = f.dtype.elem
            cv = self._coerce(val, elem_ty)
            if elem_ty.width == 1:
                ext8 = self._next_ssa("ast8")
                self._emit(f"  {ext8} = zext i1 {cv.ssa} to i8")
                self._emit(f"  store i8 {ext8}, ptr {elem_ptr}, align 1")
            else:
                self._emit(f"  store {elem_ty.llvm_type} {cv.ssa}, ptr {elem_ptr}, align {elem_ty.align}")
            return
        raise ValueError(f"Unsupported assignment target '{ast.unparse(target)}' in @bfm '{self.name}'")

    def _emit_check_site(
        self,
        site_name: str,
        cond_i1: str,
        act_i64: str,
        exp_i64: str,
        *,
        actual_signed: bool = False,
        expected_signed: bool = False,
        payload_width: int = 64,
    ) -> None:
        if site_name in self.check_sites:
            raise ValueError(
                f"Duplicate static check site name '{site_name}' in @bfm '{self.name}'; "
                "each check() / check_eq() site must have a unique name."
            )
        site_idx = len(self.check_sites)
        self.check_sites.append(site_name)
        code = ACTOR_FAULT_CHECK_BASE - site_idx
        self.check_descs.append(
            ActorFaultDesc(
                code=code,
                name=site_name,
                kind="check",
                detail=f"actor check '{site_name}' failed",
                actual_signed=actual_signed,
                expected_signed=expected_signed,
                payload_width=payload_width,
            )
        )
        # Increment per-step check hit counter at check_hits_offset + 4 * site_idx
        # Use a placeholder offset token patched once check_hits_offset is finalized
        hp = self._next_ssa("chp")
        hv = self._next_ssa("chv")
        hn = self._next_ssa("chn")
        self._emit(f"  {hp} = getelementptr inbounds i8, ptr %ctx, i64 __CHECK_HITS_OFF_PLUS_{site_idx * 4}__")
        self._emit(f"  {hv} = load i32, ptr {hp}, align 4")
        self._emit(f"  {hn} = add i32 {hv}, 1")
        self._emit(f"  store i32 {hn}, ptr {hp}, align 4")

        fail_lbl = self._next_label("chk_fail")
        ok_lbl = self._next_label("chk_ok")
        self._emit(f"  br i1 {cond_i1}, label %{ok_lbl}, label %{fail_lbl}")
        self._emit(f"{fail_lbl}:")
        self._emit_fault_return(code, act_i64, exp_i64)
        self._emit(f"{ok_lbl}:")

    def _compile_stmts(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if self._terminated:
                break
            self._compile_stmt(stmt)

    def _compile_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
            cname = stmt.value.func.id
            call = stmt.value
            if cname == "check":
                if len(call.args) != 2 or call.keywords:
                    raise ValueError("check(cond, name) requires 2 positional arguments")
                if not isinstance(call.args[1], ast.Constant) or not isinstance(call.args[1].value, str):
                    raise ValueError("check() second argument 'name' must be a string literal")
                cv = self._to_i1(self._compile_expr(call.args[0]))
                self._emit_check_site(call.args[1].value, cv.ssa, "0", "1")
                return
            if cname == "check_eq":
                if len(call.args) != 3 or call.keywords:
                    raise ValueError("check_eq(actual, expected, name) requires 3 positional arguments")
                if not isinstance(call.args[2], ast.Constant) or not isinstance(call.args[2].value, str):
                    raise ValueError("check_eq() third argument 'name' must be a string literal")
                av = self._compile_expr(call.args[0])
                ev = self._compile_expr(call.args[1])
                cty = self._common_type(av, ev)
                ac = self._coerce(av, cty)
                ec = self._coerce(ev, cty)
                eq = self._next_ssa("ceq")
                self._emit(f"  {eq} = icmp eq {cty.llvm_type} {ac.ssa}, {ec.ssa}")
                a64 = self._coerce(ac, i64 if cty.signed else u64).ssa
                e64 = self._coerce(ec, i64 if cty.signed else u64).ssa
                self._emit_check_site(
                    call.args[2].value,
                    eq,
                    a64,
                    e64,
                    actual_signed=cty.signed,
                    expected_signed=cty.signed,
                    payload_width=cty.width,
                )
                return
            if cname == "debug_log":
                if not (1 <= len(call.args) <= 3) or call.keywords:
                    raise ValueError("debug_log(tag[, v0[, v1]]) takes 1 to 3 positional arguments")
                if not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
                    raise ValueError("debug_log() first argument 'tag' must be a string literal")
                tag = call.args[0].value
                for arg_expr in call.args[1:]:
                    _check_debug_log_arg_purity(
                        arg_expr,
                        rng_param=self._rng_param,
                        state_param=self._st_param,
                        state_layout=self.state_layout,
                        const_env=self.const_env,
                    )
                local_tag_id = len(self.debug_log_tags)
                self.debug_log_tags.append(tag)
                if self._emit_debug_log:
                    v0_i64 = "0"
                    v1_i64 = "0"
                    if len(call.args) >= 2:
                        v0 = self._compile_expr(call.args[1])
                        v0_i64 = self._coerce(v0, i64 if v0.dtype.signed else u64).ssa
                    if len(call.args) >= 3:
                        v1 = self._compile_expr(call.args[2])
                        v1_i64 = self._coerce(v1, i64 if v1.dtype.signed else u64).ssa
                    self._emit(
                        f"  call void @rtljet_cpu_log(i32 __DEBUG_LOG_ID_{local_tag_id}__, i64 {v0_i64}, i64 {v1_i64})"
                    )
                return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("Chained assignments are not supported in @bfm")
            val = self._compile_expr(stmt.value)
            self._store_target(stmt.targets[0], val)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                raise ValueError(f"Annotated variable '{ast.unparse(stmt.target)}' must have an initializer")
            dtype = _resolve_type_expr(ast.unparse(stmt.annotation), self.env)
            if not isinstance(dtype, ScalarType):
                raise ValueError(f"Local variable annotation must be a ScalarType, got {dtype!r}")
            val = self._compile_expr(stmt.value)
            self._store_target(stmt.target, val, explicit_type=dtype)
            return

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Subscript):
                # Evaluate and guard index ONCE so side-effecting indices (e.g. rng.u32()) are not evaluated twice
                f, elem_ptr = self._compile_state_array_gep_guarded(stmt.target)
                assert isinstance(f.dtype, ArrayType)
                elem_ty = f.dtype.elem
                if elem_ty.width == 1:
                    raw8 = self._next_ssa("ald8")
                    cur_ssa = self._next_ssa("ald1")
                    self._emit(f"  {raw8} = load i8, ptr {elem_ptr}, align 1")
                    self._emit(f"  {cur_ssa} = trunc i8 {raw8} to i1")
                    lhs_v = _Val(ssa=cur_ssa, dtype=u1)
                else:
                    cur_ssa = self._next_ssa("ald")
                    self._emit(f"  {cur_ssa} = load {elem_ty.llvm_type}, ptr {elem_ptr}, align {elem_ty.align}")
                    lhs_v = _Val(ssa=cur_ssa, dtype=elem_ty)
                # Bind loaded value into a fresh temp local and run standard BinOp lowering
                tmp_name = f"__aug_lhs_{self._ssa_idx}"
                tmp_ptr = self._declare_local(tmp_name, elem_ty)
                self._emit(f"  store {elem_ty.llvm_type} {lhs_v.ssa}, ptr {tmp_ptr}, align {elem_ty.align}")
                self._init_locals.add(tmp_name)
                val = self._compile_expr(ast.BinOp(left=ast.Name(id=tmp_name, ctx=ast.Load()), op=stmt.op, right=stmt.value))
                cv = self._coerce(val, elem_ty)
                if elem_ty.width == 1:
                    ext8 = self._next_ssa("ast8")
                    self._emit(f"  {ext8} = zext i1 {cv.ssa} to i8")
                    self._emit(f"  store i8 {ext8}, ptr {elem_ptr}, align 1")
                else:
                    self._emit(f"  store {elem_ty.llvm_type} {cv.ssa}, ptr {elem_ptr}, align {elem_ty.align}")
                return
            if isinstance(stmt.target, ast.Name):
                lt: ast.expr = ast.Name(id=stmt.target.id, ctx=ast.Load())
            elif isinstance(stmt.target, ast.Attribute):
                lt = ast.Attribute(value=stmt.target.value, attr=stmt.target.attr, ctx=ast.Load())
            else:
                raise ValueError(f"Unsupported augmented assignment target '{ast.unparse(stmt.target)}'")
            val = self._compile_expr(ast.BinOp(left=lt, op=stmt.op, right=stmt.value))
            self._store_target(stmt.target, val)
            return

        if isinstance(stmt, ast.If):
            cond = self._to_i1(self._compile_expr(stmt.test))
            then_lbl = self._next_label("if_then")
            else_lbl = self._next_label("if_else") if stmt.orelse else None
            merge_lbl = self._next_label("if_merge")
            self._emit(f"  br i1 {cond.ssa}, label %{then_lbl}, label %{else_lbl or merge_lbl}")
            pre_init = set(self._init_locals)
            self._emit(f"{then_lbl}:")
            self._terminated = False
            self._init_locals = set(pre_init)
            self._compile_stmts(stmt.body)
            then_term = self._terminated
            then_init = set(self._init_locals)
            if not then_term:
                self._emit(f"  br label %{merge_lbl}")
            if else_lbl is not None:
                self._emit(f"{else_lbl}:")
                self._terminated = False
                self._init_locals = set(pre_init)
                self._compile_stmts(stmt.orelse)
                else_term = self._terminated
                else_init = set(self._init_locals)
                if not else_term:
                    self._emit(f"  br label %{merge_lbl}")
            else:
                else_term = False
                else_init = set(pre_init)
            if then_term and else_term:
                self._terminated = True
                self._init_locals = pre_init
            else:
                self._emit(f"{merge_lbl}:")
                self._terminated = False
                if then_term:
                    self._init_locals = else_init
                elif else_term:
                    self._init_locals = then_init
                else:
                    self._init_locals = then_init & else_init
            return

        if isinstance(stmt, ast.For):
            if stmt.orelse:
                raise ValueError("for...else is not supported in @bfm")
            if not isinstance(stmt.target, ast.Name):
                raise ValueError("for-loop target must be a simple variable name in @bfm")
            if stmt.target.id in (self._st_param, self._bus_param, self._rng_param):
                raise ValueError(f"for-loop target cannot shadow parameter '{stmt.target.id}' in @bfm")
            if stmt.target.id in self._locals and self._locals[stmt.target.id][1] != i32:
                raise ValueError(
                    f"for-loop target '{stmt.target.id}' conflicts with existing local of type "
                    f"{self._locals[stmt.target.id][1]}; loop targets must be i32 or a fresh name."
                )
            if not (
                isinstance(stmt.iter, ast.Call)
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
                and not stmt.iter.keywords
                and 1 <= len(stmt.iter.args) <= 3
            ):
                raise ValueError("@bfm for-loops only support statically bounded 'range(start, stop, step)'")
            rargs = [self._eval_const_int(a) for a in stmt.iter.args]
            if len(rargs) == 1:
                start, stop, step = 0, rargs[0], 1
            elif len(rargs) == 2:
                start, stop, step = rargs[0], rargs[1], 1
            else:
                start, stop, step = rargs[0], rargs[1], rargs[2]
            if step == 0:
                raise ValueError("range() step cannot be 0 in @bfm")
            for bnd in (start, stop, step):
                if not i32.fits(bnd):
                    raise ValueError(f"range() bound {bnd} out of i32 range in @bfm")
            cnt_ptr = self._next_ssa("fcnt")
            self._allocas.append(f"  {cnt_ptr} = alloca i64, align 8")
            idx_ptr = self._declare_local(stmt.target.id, i32)
            self._emit(f"  store i64 {start}, ptr {cnt_ptr}, align 8")
            hdr_lbl = self._next_label("for_hdr")
            body_lbl = self._next_label("for_body")
            latch_lbl = self._next_label("for_latch")
            exit_lbl = self._next_label("for_exit")
            self._emit(f"  br label %{hdr_lbl}")
            self._emit(f"{hdr_lbl}:")
            iv64 = self._next_ssa("iv")
            self._emit(f"  {iv64} = load i64, ptr {cnt_ptr}, align 8")
            pred = "slt" if step > 0 else "sgt"
            cond = self._next_ssa("fcmp")
            self._emit(f"  {cond} = icmp {pred} i64 {iv64}, {stop}")
            self._emit(f"  br i1 {cond}, label %{body_lbl}, label %{exit_lbl}")
            pre_init = set(self._init_locals)
            self._emit(f"{body_lbl}:")
            iv32 = self._next_ssa("iv32")
            self._emit(f"  {iv32} = trunc i64 {iv64} to i32")
            self._emit(f"  store i32 {iv32}, ptr {idx_ptr}, align 4")
            self._terminated = False
            self._init_locals = set(pre_init) | {stmt.target.id}
            self._loop_stack.append((latch_lbl, exit_lbl))
            self._compile_stmts(stmt.body)
            self._loop_stack.pop()
            if not self._terminated:
                self._emit(f"  br label %{latch_lbl}")
            self._emit(f"{latch_lbl}:")
            iv2 = self._next_ssa("ivn")
            self._emit(f"  {iv2} = load i64, ptr {cnt_ptr}, align 8")
            iv_nxt = self._next_ssa("ivinc")
            self._emit(f"  {iv_nxt} = add i64 {iv2}, {step}")
            self._emit(f"  store i64 {iv_nxt}, ptr {cnt_ptr}, align 8")
            self._emit(f"  br label %{hdr_lbl}")
            self._emit(f"{exit_lbl}:")
            self._terminated = False
            self._init_locals = pre_init
            return

        if isinstance(stmt, ast.Break):
            if not self._loop_stack:
                raise ValueError("'break' outside loop in @bfm")
            self._emit(f"  br label %{self._loop_stack[-1][1]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Continue):
            if not self._loop_stack:
                raise ValueError("'continue' outside loop in @bfm")
            self._emit(f"  br label %{self._loop_stack[-1][0]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                raise ValueError(f"@bfm '{self.name}' step() must not return a value")
            self._emit(f"  ret i32 {ACTOR_RC_OK}")
            self._terminated = True
            return

        raise ValueError(f"Unsupported statement '{type(stmt).__name__}' in @bfm '{self.name}'")

    def _compile_drive_method(self, drive_ast: ast.FunctionDef) -> str:
        """Strictly Moore drive(self, st, out) -> void @<name>_drive(ptr %ctx, ptr %dut_in)."""
        args = [a.arg for a in drive_ast.args.args]
        if len(args) != 3:
            raise ValueError(
                f"RTLJ_BFM_IMPURE_DRIVE: @bfm '{self.name}'.drive() must take (self, st, out), got {args}"
            )
        _, st_p, out_p = args
        assigned_ports: set[str] = set()
        drive_names = {p.name for p in self.ports if p.direction == "drive"}

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas = []
        self._body = []
        self._locals = {}
        self._init_locals = set()
        self._st_param = st_p
        self._bus_param = "__forbidden_bus__"
        self._rng_param = None

        for stmt in drive_ast.body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == out_p
                ):
                    pname = tgt.attr
                    if pname not in drive_names:
                        raise ValueError(
                            f"RTLJ_BFM_IMPURE_DRIVE: @bfm '{self.name}'.drive() assigns unknown/non-drive port '{pname}'"
                        )
                    # Reject any calls (rng/check/debug_log) or subscripts on RHS? Allow pure scalar casts & st reads
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Call):
                            if not (isinstance(sub.func, ast.Name) and sub.func.id in _BUILTIN_SCALARS):
                                raise ValueError(
                                    f"RTLJ_BFM_IMPURE_DRIVE: @bfm '{self.name}'.drive() forbids call '{ast.unparse(sub)}'"
                                )
                        if isinstance(sub, ast.Subscript):
                            raise ValueError(
                                f"RTLJ_BFM_IMPURE_DRIVE: @bfm '{self.name}'.drive() forbids array subscript "
                                f"'{ast.unparse(sub)}' (cannot fail); read registered scalar fields from '{st_p}'."
                            )
                    val = self._compile_expr(stmt.value)
                    self._store_port_field(self.port_map[pname], "%dut_in", val)
                    assigned_ports.add(pname)
                    continue
            raise ValueError(
                f"RTLJ_BFM_IMPURE_DRIVE: @bfm '{self.name}'.drive() must only contain pure Moore assignments "
                f"'out.<drive_port> = <expr(st)>', found '{ast.unparse(stmt)}'"
            )

        missing = drive_names - assigned_ports
        if missing:
            raise ValueError(
                f"RTLJ_BFM_IMPURE_DRIVE: @bfm '{self.name}'.drive() must assign all drive_ports; "
                f"missing: {sorted(missing)}"
            )

        lines = [
            f"define void @{self.name}_drive(ptr %ctx, ptr %dut_in) {{",
            ".entry:",
            *self._allocas,
            *self._body,
            "  ret void",
            "}",
        ]
        return "\n".join(lines)

    def _compile_step_variant(self, step_ast: ast.FunctionDef, *, emit_debug_log: bool) -> str:
        args = [a.arg for a in step_ast.args.args]
        if len(args) not in (3, 4):
            raise ValueError(
                f"@bfm '{self.name}'.step() must take (self, st, bus) or (self, st, bus, rng), got {args}"
            )
        self._st_param = args[1]
        self._bus_param = args[2]
        self._rng_param = args[3] if len(args) == 4 else None
        self._emit_debug_log = emit_debug_log

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas = []
        self._body = []
        self._locals = {}
        self._init_locals = set()
        self._terminated = False
        self._loop_stack = []
        self.check_sites.clear()
        self.check_descs.clear()
        self.debug_log_tags.clear()

        self._compile_stmts(step_ast.body)
        if not self._terminated:
            self._emit(f"  ret i32 {ACTOR_RC_OK}")

        prologue: list[str] = []
        # Zero per-step check_hits area at entry if K > 0
        if self.check_sites:
            n_bytes = 4 * len(self.check_sites)
            prologue.append("  %.chk_base = getelementptr inbounds i8, ptr %ctx, i64 __CHECK_HITS_OFF_PLUS_0__")
            prologue.append(f"  call void @llvm.memset.p0.i32(ptr align 4 %.chk_base, i8 0, i32 {n_bytes}, i1 false)")

        lines = [
            f"define i32 @{self.name}_step(ptr %ctx, ptr %dut_in, ptr %dut_out) {{",
            ".entry:",
            *self._allocas,
            *prologue,
            *self._body,
            "}",
        ]
        return "\n".join(lines)

    def compile(self) -> ActorModel:
        # 1. Resolve State subclass from class annotation `state: MyState`
        cls_ann = getattr(self.cls, "__annotations__", {})
        if "state" not in cls_ann:
            raise ValueError(f"@bfm '{self.name}' must declare 'state: <StateSubclass>' annotation")
        state_cls = _resolve_type_expr(cls_ann["state"], self.env)
        if not (isinstance(state_cls, type) and issubclass(state_cls, State) and state_cls is not State):
            raise ValueError(f"@bfm '{self.name}' state annotation must be a State subclass, got {state_cls!r}")

        self.state_layout = _layout_state(
            state_cls,
            self.env,
            align_to=4,
            start_offset=ACTOR_STD_HEADER_BYTES,
            max_array_len=self.max_array_len,
        )

        # 2. Port layout
        drive_ports = getattr(self.cls, "drive_ports", {})
        observe_ports = getattr(self.cls, "observe_ports", {})
        if not isinstance(drive_ports, Mapping) or not isinstance(observe_ports, Mapping):
            raise ValueError(f"@bfm '{self.name}' drive_ports and observe_ports must be dicts")
        self.ports, self.in_struct_bytes, self.out_struct_bytes = compute_port_struct_layout(
            drive_ports, observe_ports, self.env
        )
        self.port_map = {p.name: p for p in self.ports}

        # 3. Parse drive() and step() methods
        drive_fn = getattr(self.cls, "drive", None)
        step_fn = getattr(self.cls, "step", None)
        if not inspect.isfunction(drive_fn) or not inspect.isfunction(step_fn):
            raise ValueError(f"@bfm '{self.name}' must define both drive(self, st, out) and step(self, st, bus, rng)")

        drive_ast = ast.parse(textwrap.dedent(inspect.getsource(drive_fn))).body[0]
        step_ast = ast.parse(textwrap.dedent(inspect.getsource(step_fn))).body[0]
        assert isinstance(drive_ast, ast.FunctionDef) and isinstance(step_ast, ast.FunctionDef)

        # Static compile-time `if` pruning (monotone fixed point excluding reachable step-assigned local names)
        drive_ast.body = _prune_const_ifs(drive_ast.body, self.const_env) or [ast.copy_location(ast.Pass(), drive_ast)]
        step_fold_env: dict[str, int] = {}
        while True:
            step_assigned, _ = _collect_lowered_assigned_names(step_ast.body, step_fold_env)
            next_fold_env = {k: v for k, v in self.const_env.items() if k not in step_assigned}
            if next_fold_env == step_fold_env:
                break
            step_fold_env = next_fold_env
        step_ast.body = _prune_const_ifs(step_ast.body, step_fold_env) or [ast.copy_location(ast.Pass(), step_ast)]

        drive_ir = self._compile_drive_method(drive_ast)
        step_ir_gpu = self._compile_step_variant(step_ast, emit_debug_log=False)
        uses_debug = len(self.debug_log_tags) > 0
        step_ir_cpu = self._compile_step_variant(step_ast, emit_debug_log=True) if uses_debug else None

        # 4. Finalize check_hits_offset and 16-byte aligned state_bytes
        raw_end = self.state_layout.state_bytes
        if self.check_sites:
            self.check_hits_offset = (raw_end + 3) & ~3
            raw_end = self.check_hits_offset + 4 * len(self.check_sites)
        else:
            self.check_hits_offset = None
        self.state_bytes = (raw_end + ACTOR_CTX_ALIGN - 1) & ~(ACTOR_CTX_ALIGN - 1)
        if self.state_bytes > self.max_actor_state_bytes:
            raise ValueError(
                f"RTLJ_MEM_ACTOR_BUDGET: @bfm '{self.name}' state_bytes={self.state_bytes} exceeds "
                f"max_actor_state_bytes={self.max_actor_state_bytes}"
            )

        # Patch check_hits offset placeholders
        def _patch_hits(ir_s: str) -> str:
            if self.check_hits_offset is None:
                return ir_s
            return re.sub(
                r"__CHECK_HITS_OFF_PLUS_(\d+)__",
                lambda m: str(self.check_hits_offset + int(m.group(1))),  # type: ignore[operator]
                ir_s,
            )

        step_ir_gpu = _patch_hits(step_ir_gpu)
        if step_ir_cpu is not None:
            step_ir_cpu = _patch_hits(step_ir_cpu)

        # 5. Assemble init() function (16-byte aligned memset + header + non-zero defaults)
        const_globals: list[str] = []
        needs_memcpy = False
        init_body: list[str] = [
            f"  call void @llvm.memset.p0.i32(ptr align 16 %ctx, i8 0, i32 {self.state_bytes}, i1 false)",
            f"  store i8 {ACTOR_STATUS_RUNNING}, ptr %ctx, align 1",
            "  %.p_salt = getelementptr inbounds i8, ptr %ctx, i64 12",
            f"  store i32 {ACTOR_RNG_SALT}, ptr %.p_salt, align 4",
            "  %.seed_lo = trunc i64 %seed to i32",
            "  %.seed_hi64 = lshr i64 %seed, 32",
            "  %.seed_hi = trunc i64 %.seed_hi64 to i32",
            "  %.p_seed = getelementptr inbounds i8, ptr %ctx, i64 16",
            "  store i32 %.seed_lo, ptr %.p_seed, align 4",
            "  %.p_inst = getelementptr inbounds i8, ptr %ctx, i64 20",
            "  store i32 %.seed_hi, ptr %.p_inst, align 4",
        ]
        for fi, f in enumerate(self.state_layout.fields):
            if isinstance(f.dtype, ArrayType):
                if isinstance(f.default, tuple):
                    needs_memcpy = True
                    elem_ir_ty = "i8" if f.dtype.elem.width == 1 else f.dtype.elem.llvm_type
                    vals_s = ", ".join(f"{elem_ir_ty} {v}" for v in f.default)
                    gname = f"@.{self.name}_arr_init_{fi}"
                    const_globals.append(
                        f"{gname} = private unnamed_addr constant [{f.dtype.length} x {elem_ir_ty}] [{vals_s}], align {f.dtype.align}"
                    )
                    init_body.append(f"  %.rp{fi} = getelementptr inbounds i8, ptr %ctx, i64 {f.offset}")
                    init_body.append(
                        f"  call void @llvm.memcpy.p0.p0.i32(ptr align {f.dtype.align} %.rp{fi}, "
                        f"ptr align {f.dtype.align} {gname}, i32 {f.dtype.storage_bytes}, i1 false)"
                    )
            else:
                if f.default != 0:
                    init_body.append(f"  %.rp{fi} = getelementptr inbounds i8, ptr %ctx, i64 {f.offset}")
                    init_body.append(f"  store {f.dtype.llvm_type} {f.default}, ptr %.rp{fi}, align {f.dtype.align}")
        init_ir = "\n".join([
            f"define void @{self.name}_init(ptr %ctx, i64 %seed) {{",
            ".entry:",
            *init_body,
            "  ret void",
            "}",
        ])

        def _assemble_module(step_ir: str, *, include_cpu_log_decl: bool) -> str:
            parts = [
                "declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1 immarg)",
            ]
            if needs_memcpy:
                parts.append(
                    "declare void @llvm.memcpy.p0.p0.i32(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i32, i1 immarg)"
                )
            if include_cpu_log_decl:
                parts.append("declare void @rtljet_cpu_log(i32, i64, i64)")
            parts.extend(const_globals)
            if self.uses_prng:
                parts.append("")
                parts.append(emit_actor_philox_llvm())
            parts.extend(["", init_ir, "", drive_ir, "", step_ir])
            return "\n".join(parts)

        gpu_ll = _assemble_module(step_ir_gpu, include_cpu_log_decl=False)
        cpu_ll = _assemble_module(step_ir_cpu, include_cpu_log_decl=True) if step_ir_cpu is not None else None

        fault_table: list[ActorFaultDesc] = [
            ActorFaultDesc(
                code=ACTOR_FAULT_OOB,
                name="oob",
                kind="oob",
                detail=f"actor '{self.name}' array index out of bounds",
                actual_signed=True,
                expected_signed=False,
                payload_width=64,
            ),
            *self.check_descs,
        ]
        meta = ActorMeta(
            name=self.name,
            init_symbol=f"{self.name}_init",
            drive_symbol=f"{self.name}_drive",
            step_symbol=f"{self.name}_step",
            state_bytes=self.state_bytes,
            state_align=ACTOR_CTX_ALIGN,
            in_struct_bytes=self.in_struct_bytes,
            out_struct_bytes=self.out_struct_bytes,
            has_std_header=True,
            ports=self.ports,
            fault_table=tuple(fault_table),
            fault_table_hash=compute_fault_table_hash(fault_table),
            check_sites=tuple(self.check_sites),
            check_hits_offset=self.check_hits_offset,
            uses_prng=self.uses_prng,
            uses_debug_log=uses_debug,
            debug_log_tags=tuple(self.debug_log_tags),
            is_sequencer=False,
        )
        return ActorModel(meta=meta, llvm_ir=gpu_ll, cpu_llvm_ir=cpu_ll)


def bfm(
    cls: type | None = None,
    *,
    name: str | None = None,
    max_array_len: int = DEFAULT_GPU_MAX_ARRAY_LEN,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> Any:
    """Compile a stateful Python BFM class into a 3-entry bare-metal ActorModel."""

    def _wrap(target_cls: type) -> ActorModel:
        if not inspect.isclass(target_cls):
            raise TypeError("@bfm can only decorate a Python class")
        return _BfmCompiler(
            target_cls,
            name=name,
            max_array_len=max_array_len,
            max_actor_state_bytes=max_actor_state_bytes,
        ).compile()

    if cls is not None:
        return _wrap(cls)
    return _wrap
