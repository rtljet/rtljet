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
from rtljet.frontend.filelist import validate_cpp_identifier
from rtljet.toolchain import find_tool
from rtljet.verify._actor_emitter import (
    ACTOR_CTX_ALIGN,
    ACTOR_FAULT_BAD_STATE,
    ACTOR_FAULT_CHECK_BASE,
    ACTOR_FAULT_OOB,
    ACTOR_FAULT_TIMEOUT,
    ACTOR_RC_DONE,
    ACTOR_RC_OK,
    ACTOR_RESET_EPOCH_MIX,
    ACTOR_RNG_SALT,
    ACTOR_STATUS_DONE,
    ACTOR_STATUS_FAULT,
    ACTOR_STATUS_RUNNING,
    ACTOR_STATUS_UNINIT,
    ACTOR_STATUS_WAIT_TICKS,
    ACTOR_STATUS_WAIT_UNTIL,
    ACTOR_STD_HEADER_BYTES,
    DEFAULT_CPU_MAX_ACTOR_STATE_BYTES,
    DEFAULT_CPU_MAX_TOTAL_ACTOR_BYTES,
    DEFAULT_GPU_HARD_TOTAL_ACTOR_BYTES,
    DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
    DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES,
    MAX_RUNTIME_PARAMS,
    ActorFaultDesc,
    ActorPortField,
    _ActorIrEmitterMixin,
    _check_debug_log_arg_purity,
    _field_storage_and_align,
    _fnv1a_32,
    _layout_actor_arrays,
    _patch_check_hits_placeholders,
    _validate_runtime_params_decl,
    compute_fault_table_hash,
    compute_port_struct_layout,
    emit_actor_philox_llvm,
)
from rtljet.verify._ast_codegen import (
    _BUILTIN_SCALARS,
    DEFAULT_GPU_MAX_ARRAY_LEN,
    ArrayType,
    ScalarType,
    State,
    StateLayout,
    _const_val,
    _layout_state,
    _prune_const_ifs,
    _prune_const_ifs_fixedpoint,
    _resolve_type_expr,
    _Val,
    i32,
    u1,
)
from rtljet.verify.ir import (
    _DECLARE_RE,
    _FORBIDDEN_CALLS,
    _GLOBAL_RE,
    _SAFE_LLVM_INTRINSICS,
    _extract_balanced_parens,
    _split_top_level_commas,
    _strip_ir_comments,
)
from rtljet.verify.kernel import CombRef, emit_comb_call, resolve_comb_ref

__all__ = [
    "ACTOR_CTX_ALIGN",
    "ACTOR_FAULT_BAD_STATE",
    "ACTOR_FAULT_CHECK_BASE",
    "ACTOR_FAULT_OOB",
    "ACTOR_FAULT_TIMEOUT",
    "ACTOR_RC_DONE",
    "ACTOR_RC_OK",
    "ACTOR_RESET_EPOCH_MIX",
    "ACTOR_RNG_SALT",
    "ACTOR_STATUS_DONE",
    "ACTOR_STATUS_FAULT",
    "ACTOR_STATUS_RUNNING",
    "ACTOR_STATUS_UNINIT",
    "ACTOR_STATUS_WAIT_TICKS",
    "ACTOR_STATUS_WAIT_UNTIL",
    "ACTOR_STD_HEADER_BYTES",
    "DEFAULT_CPU_MAX_ACTOR_STATE_BYTES",
    "DEFAULT_CPU_MAX_TOTAL_ACTOR_BYTES",
    "DEFAULT_GPU_HARD_TOTAL_ACTOR_BYTES",
    "DEFAULT_GPU_MAX_ACTOR_STATE_BYTES",
    "DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES",
    "MAX_RUNTIME_PARAMS",
    "ActorFaultDesc",
    "ActorMeta",
    "ActorModel",
    "ActorPortField",
    "audit_and_parse_actor_llvm",
    "bfm",
    "check",
    "check_eq",
    "compute_fault_table_hash",
    "compute_port_struct_layout",
    "debug_log",
    "emit_actor_philox_llvm",
    "namespace_llvm_module",
    "record_metric",
    # Internal re-exports
    "_check_debug_log_arg_purity",
    "_fnv1a_32",
    "_prune_const_ifs",
]

_INVOKE_RE = re.compile(r"\binvoke\b")
_ALLOWED_ABI_DEFINE_PRE_TOKENS = frozenset({
    "ccc", "dso_local", "dso_preemptable", "external", "default", "hidden", "protected",
    "zeroext", "signext", "inreg", "noalias", "noundef", "nonnull", "returned",
    "dead_on_unwind", "writable", "readonly", "readnone", "writeonly",
})
_ADDRSPACE_RE = re.compile(r"\baddrspace\s*\(")
_ALLOCA_KW_RE = re.compile(r"\balloca\b")
_ANY_DEFINE_HDR_RE = re.compile(
    r'^\s*define\b(?P<pre>[^\n@]*?)@(?P<name>"[^"]+"|[a-zA-Z0-9_.\-$]+)\s*\(',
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


def record_metric(name: str, delta: Any = 1) -> None:
    """Compile-time non-failing u64 metric accumulator inside @bfm.step() and @sequencer."""
    raise RuntimeError("record_metric() can only be used inside @bfm or @sequencer compiled functions")


# === Actor ABI Metadata & Strict Validation ===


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
    metric_names: tuple[str, ...] = ()
    metric_deltas_offset: int | None = None
    runtime_param_count: int = 0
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

        if (
            isinstance(self.runtime_param_count, bool)
            or not isinstance(self.runtime_param_count, int)
            or not (0 <= self.runtime_param_count <= MAX_RUNTIME_PARAMS)
        ):
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' runtime_param_count must be in [0, {MAX_RUNTIME_PARAMS}], "
                f"got {self.runtime_param_count!r}"
            )
        if len(self.metric_names) != len(set(self.metric_names)) or any(
            not isinstance(m, str) or not m.strip() for m in self.metric_names
        ):
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' metric_names must be unique non-empty strings"
            )
        if self.has_std_header and len(self.metric_names) > 0 and self.metric_deltas_offset is None:
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' has {len(self.metric_names)} metric_names "
                "with has_std_header=True but metric_deltas_offset is None"
            )
        if self.metric_deltas_offset is not None:
            if not self.has_std_header:
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' sets metric_deltas_offset={self.metric_deltas_offset} "
                    "but has_std_header=False"
                )
            if (
                isinstance(self.metric_deltas_offset, bool)
                or self.metric_deltas_offset < ACTOR_STD_HEADER_BYTES
                or (self.metric_deltas_offset % 8) != 0
                or self.metric_deltas_offset + 8 * len(self.metric_names) > self.state_bytes
            ):
                raise ValueError(
                    f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' invalid metric_deltas_offset={self.metric_deltas_offset} "
                    f"for {len(self.metric_names)} metric_names in state_bytes={self.state_bytes}"
                )
            if self.check_hits_offset is not None and len(self.check_sites) > 0 and len(self.metric_names) > 0:
                c_start, c_end = self.check_hits_offset, self.check_hits_offset + 4 * len(self.check_sites)
                m_start, m_end = self.metric_deltas_offset, self.metric_deltas_offset + 8 * len(self.metric_names)
                if max(c_start, m_start) < min(c_end, m_end):
                    raise ValueError(
                        f"RTLJ_ABI_BAD_METADATA: Actor '{self.name}' check_hits [{c_start}, {c_end}) and "
                        f"metric_deltas [{m_start}, {m_end}) overlap"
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
            "metric_names": list(self.metric_names),
            "metric_deltas_offset": self.metric_deltas_offset,
            "runtime_param_count": self.runtime_param_count,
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
        raw_mdo = data.get("metric_deltas_offset")
        if raw_mdo is not None and (isinstance(raw_mdo, bool) or not isinstance(raw_mdo, int)):
            raise ValueError(
                f"RTLJ_ABI_BAD_METADATA: Expected integer or null for 'metric_deltas_offset', got {raw_mdo!r}"
            )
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
            metric_names=_req_str_list(data, "metric_names"),
            metric_deltas_offset=raw_mdo,
            runtime_param_count=_req_int(data, "runtime_param_count", 0),
            uses_prng=_req_bool(data, "uses_prng", False),
            uses_debug_log=_req_bool(data, "uses_debug_log", False),
            debug_log_tags=_req_str_list(data, "debug_log_tags"),
            is_sequencer=_req_bool(data, "is_sequencer", False),
        )
        meta.validate()
        return meta


# === Stage 1: Pre-Link Single-Actor Audit & Multi-Module Link ===


def _parse_abi_func_signature(no_comments: str, match: re.Match[str]) -> tuple[str, str, tuple[str, ...], bool]:
    """Parse (name, ret_type, param_types, has_bad_abi_attr) for a `define` header."""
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
    has_arr_ctx: bool = False,
    has_rt_params: bool = False,
    llvm_link_bin: str | None = None,
) -> str:
    """Pre-link single-actor bare-metal audit."""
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

    if _INVOKE_RE.search(_mask_non_symbol_strings(no_comments)):
        raise ValueError(
            "RTLJ_ABI_INVOKE_FORBIDDEN: Actor LLVM IR contains 'invoke' exception unwinding instruction; "
            "compile with -fno-exceptions."
        )

    dyn_alloca = _find_dynamic_alloca(no_comments)
    if dyn_alloca is not None:
        raise ValueError(
            f"RTLJ_ABI_BAD_SIGNATURE: Dynamic-size alloca '{dyn_alloca}' is forbidden in bare-metal Actor IR."
        )

    for m in _GLOBAL_RE.finditer(no_comments):
        gname = m.group(1) if m.group(1) is not None else m.group(2)
        rhs_masked = re.sub(r'"[^"]*"', '""', m.group(3))
        for tok in rhs_masked.split():
            if tok == "constant":
                break
            if tok == "global":
                raise ValueError(
                    f"RTLJ_ABI_BAD_SIGNATURE: Actor LLVM IR forbids mutable global '@{gname}'; "
                    "store mutable state inside 16-byte aligned %ctx."
                )

    for m in _DECLARE_RE.finditer(no_comments):
        fname = m.group(1)
        if fname == "rtljet_cpu_log" and target == "cpu" and allow_debug_log:
            continue
        if not fname.startswith(_SAFE_LLVM_INTRINSICS):
            raise ValueError(
                f"RTLJ_ABI_BAD_SIGNATURE: Actor LLVM IR forbids external declaration '@{fname}' "
                "(no heap allocation, libc, or libm allowed)."
            )

    for m in re.finditer(r"\bcall\b[^@\n]*?@([a-zA-Z0-9_.$]+)\s*\(", no_comments):
        fname = m.group(1)
        if fname == "rtljet_cpu_log" and target == "cpu" and allow_debug_log:
            continue
        if fname in _FORBIDDEN_CALLS or (fname.startswith("llvm.") and not fname.startswith(_SAFE_LLVM_INTRINSICS)):
            raise ValueError(f"RTLJ_ABI_BAD_SIGNATURE: Actor LLVM IR forbids call to '@{fname}'.")

    found: dict[str, tuple[str, tuple[str, ...], bool]] = {}
    for m in _ANY_DEFINE_HDR_RE.finditer(no_comments):
        fname, ret_ty, ptypes, has_bad_attr = _parse_abi_func_signature(no_comments, m)
        found[fname] = (ret_ty, ptypes, has_bad_attr)

    step_params = (
        "ptr",
        "ptr",
        "ptr",
        *(("ptr",) if has_arr_ctx else ()),
        *(("ptr",) if has_rt_params else ()),
    )
    expected_sigs = {
        init_symbol: ("void", ("ptr", "i64", "ptr") if has_arr_ctx else ("ptr", "i64")),
        drive_symbol: ("void", ("ptr", "ptr")),
        step_symbol: ("i32", step_params),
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
    exported entry symbols to their prefixed external names while keeping external linkage for `llvm-link`."""
    ir_text = strip_llvm_module_headers(_canonicalize_llvm_ir(strip_llvm_module_headers(ir_text)))
    prefix = f"__rtljet_m{mod_id}_"
    no_comments = _strip_ir_comments(ir_text)

    defined_funcs: set[str] = set()
    for m in _ANY_DEFINE_HDR_RE.finditer(no_comments):
        defined_funcs.add(m.group("name").strip('"'))

    defined_globals: set[str] = set()
    for m in _GLOBAL_RE.finditer(no_comments):
        defined_globals.add(m.group(1) or m.group(2))

    named_structs: set[str] = set()
    for m in re.finditer(r"^\s*%([a-zA-Z0-9_.\-]+)\s*=\s*type\b", no_comments, re.MULTILINE):
        named_structs.add(m.group(1))

    sym_rename: dict[str, str] = dict(exported_symbols)
    for fn in defined_funcs:
        if fn not in sym_rename:
            sym_rename[fn] = f"{prefix}fn_{fn}"
    for gl in defined_globals:
        if gl not in sym_rename:
            sym_rename[gl] = f"{prefix}gv_{gl}"

    struct_rename: dict[str, str] = {st: f"{prefix}ty_{st}" for st in named_structs}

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
        re.compile(
            r"%(" + "|".join(re.escape(k) for k in sorted(struct_rename, key=len, reverse=True)) + r")(?![a-zA-Z0-9_.\-])"
        )
        if struct_rename
        else None
    )

    from rtljet.verify.ir import _strip_ir_line_comment

    def _rewrite_code_outside_strings(code: str) -> str:
        parts: list[str] = []
        i = 0
        n = len(code)
        buf_start = 0
        while i < n:
            if code[i] == '"' and (i == 0 or code[i - 1] not in ("@", "%")):
                seg = code[buf_start:i]
                if sym_pat is not None:
                    seg = sym_pat.sub(lambda m: _fmt_llvm_global_sym(sym_rename[m.group(1) or m.group(2)]), seg)
                if st_pat is not None:
                    seg = st_pat.sub(lambda m: "%" + struct_rename[m.group(1)], seg)
                parts.append(seg)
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

        stripped = code.lstrip()
        if stripped.startswith("define "):
            dm = _ANY_DEFINE_HDR_RE.match(code)
            if dm is not None:
                cur_name = dm.group("name").strip('"')
                if cur_name not in exported_new_set:
                    if not re.match(r"^\s*define\s+(?:internal|private)\b", code):
                        code = re.sub(
                            r"^(\s*define\s+)(?:dso_local\s+|external\s+|linkonce_odr\s+|weak\s+)?",
                            r"\1internal ",
                            code,
                            count=1,
                        )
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
    gpu_array_llvm_ir: str | None = None
    gpu_array_bytes: int = 0
    gpu_scalar_state_bytes: int = 0
    gpu_scalar_check_hits_offset: int | None = None
    gpu_scalar_metric_deltas_offset: int | None = None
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
            has_rt_params=(self.meta.runtime_param_count > 0),
        )

    def resolve_gpu_split_ir(self) -> str | None:
        """Return audited internal GPU-only compact split-array LLVM IR if available, else None."""
        if self.gpu_array_llvm_ir is None or self.gpu_array_bytes <= 0:
            return None
        return audit_and_parse_actor_llvm(
            self.gpu_array_llvm_ir,
            init_symbol=self.meta.init_symbol,
            drive_symbol=self.meta.drive_symbol,
            step_symbol=self.meta.step_symbol,
            stage="pre_link",
            target="gpu",
            allow_debug_log=False,
            has_arr_ctx=True,
            has_rt_params=(self.meta.runtime_param_count > 0),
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


# === @bfm Compiler Frontend ===


class _BfmCompiler(_ActorIrEmitterMixin):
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
        self._diag_context = f"@bfm '{self.name}'"
        self.max_array_len = max_array_len
        self.max_actor_state_bytes = max_actor_state_bytes

        # Collect environment from module globals + defining frame
        self.env: dict[str, Any] = dict(_BUILTIN_SCALARS)
        mod = inspect.getmodule(cls)
        if mod is not None:
            self.env.update(vars(mod))
        frame = inspect.currentframe()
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
        self._local_bounds: dict[str, int | None] = {}
        self._init_locals: set[str] = set()
        self._terminated = False
        self._loop_stack: list[tuple[str, str]] = []
        self._used_combs: dict[str, CombRef] = {}

        self.uses_prng = False
        self.check_sites: list[str] = []
        self.check_descs: list[ActorFaultDesc] = []
        self.metric_names: list[str] = []
        self.debug_log_tags: list[str] = []

        self.state_layout: StateLayout | None = None
        self.scalar_state_layout: StateLayout | None = None
        self._active_state_layout: StateLayout | None = None
        self.ports: tuple[ActorPortField, ...] = ()
        self.port_map: dict[str, ActorPortField] = {}
        self.in_struct_bytes = 0
        self.out_struct_bytes = 0
        self.check_hits_offset: int | None = None
        self.metric_deltas_offset: int | None = None
        self.state_bytes = 0
        self._split_arrays = False
        self._arr_offsets: dict[str, int] = {}

        self._st_param: str | None = "st"
        self._bus_param = "bus"
        self._rng_param: str | None = "rng"
        self._rt_params_param: str | None = None
        self.runtime_param_count: int = _validate_runtime_params_decl(
            getattr(cls, "runtime_params", 0), diag_context=self._diag_context
        )
        self._emit_debug_log = False
        self._register_checks = True
        self._register_metrics = True

    def _declare_local(self, name: str, dtype: ScalarType) -> str:
        if name in self._locals:
            return self._locals[name][0]
        ptr = f"%.loc.{name}"
        self._allocas.append(f"  {ptr} = alloca {dtype.slot_llvm_type}, align {dtype.align}")
        self._locals[name] = (ptr, dtype)
        return ptr

    def _compile_expr(self, node: ast.expr) -> _Val:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                v = int(node.value)
                return _Val(ssa=str(v), dtype=u1, const_int=v, max_bound=v)
            if isinstance(node.value, int):
                return _const_val(node.value)
            raise ValueError(f"Unsupported constant {node.value!r} in {self._diag_context}")

        if isinstance(node, ast.Name):
            if node.id in self._locals:
                if node.id not in self._init_locals:
                    raise ValueError(f"Local variable '{node.id}' read before assignment in {self._diag_context}")
                ptr, dtype = self._locals[node.id]
                return self._emit_mem_load(dtype, ptr, prefix="ld", max_bound=self._local_bounds.get(node.id))
            if node.id in self.const_env:
                return _const_val(self.const_env[node.id])
            raise ValueError(f"Undefined variable '{node.id}' in {self._diag_context}")

        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base == self._st_param:
                f = self._lookup_state_field(node.attr, require_scalar=True)
                assert isinstance(f.dtype, ScalarType)
                return self._emit_mem_load(f.dtype, self._ctx_gep(f.offset), prefix="sld")
            if base == self._bus_param:
                if node.attr not in self.port_map:
                    raise ValueError(f"{self._diag_context} has no port '{node.attr}'")
                pf = self.port_map[node.attr]
                sptr = "%dut_in" if pf.direction == "drive" else "%dut_out"
                return self._load_port_field(pf, sptr)
            raise ValueError(f"Unsupported attribute access '{ast.unparse(node)}' in {self._diag_context}")

        if isinstance(node, ast.Subscript):
            if self._is_rt_param_subscript(node):
                return self._compile_rt_param_load(node)
            f, elem_ptr = self._compile_state_array_gep_guarded(node)
            assert isinstance(f.dtype, ArrayType)
            return self._emit_mem_load(f.dtype.elem, elem_ptr, prefix="ald")

        if isinstance(node, ast.UnaryOp):
            return self._emit_scalar_unary(node.op, self._compile_expr(node.operand))

        if isinstance(node, ast.BinOp):
            return self._emit_scalar_binop(node.op, self._compile_expr(node.left), self._compile_expr(node.right))

        if isinstance(node, ast.Compare):
            return self._emit_scalar_compare(node)

        if isinstance(node, ast.BoolOp):
            return self._emit_scalar_boolop(node)

        if isinstance(node, ast.IfExp):
            return self._emit_scalar_ifexp(node)

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BUILTIN_SCALARS:
                return self._emit_scalar_cast(node.func.id, node)
            if (
                self._rng_param is not None
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == self._rng_param
            ):
                return self._emit_rng_call(node)
            comb_ref = resolve_comb_ref(node.func, self.env)
            if comb_ref is not None:
                return emit_comb_call(self, comb_ref, node, self._used_combs)
            raise ValueError(f"Unsupported call '{ast.unparse(node)}' in {self._diag_context}")

        raise ValueError(f"Unsupported expression '{ast.unparse(node)}' in {self._diag_context}")

    def _store_target(self, target: ast.AST, val: _Val, explicit_type: ScalarType | None = None) -> None:
        if isinstance(target, ast.Name):
            if self._rt_params_param is not None and target.id == self._rt_params_param:
                raise ValueError(
                    f"RTLJ_PARAM_READONLY: Cannot reassign read-only runtime_params handle '{target.id}' in {self._diag_context}"
                )
            if target.id in (self._st_param, self._bus_param, self._rng_param):
                raise ValueError(f"Cannot reassign parameter '{target.id}' in {self._diag_context}")
            if target.id in self._locals:
                ptr, dtype = self._locals[target.id]
                if explicit_type is not None and explicit_type != dtype:
                    raise ValueError(f"Cannot redeclare local '{target.id}' from {dtype} to {explicit_type}")
                if val.const_int is None and val.dtype.width > dtype.width:
                    raise ValueError(f"Implicit narrowing of local '{target.id}' from {val.dtype} to {dtype}")
            else:
                dtype = explicit_type if explicit_type is not None else val.dtype
                if val.const_int is None and val.dtype.width > dtype.width:
                    raise ValueError(
                        f"Implicit narrowing of local '{target.id}' from {val.dtype} to {dtype}; "
                        f"wrap RHS with {dtype}(...)."
                    )
                ptr = self._declare_local(target.id, dtype)
            cv = self._emit_mem_store(dtype, ptr, val, prefix="lst")
            self._init_locals.add(target.id)
            self._local_bounds[target.id] = cv.proven_nonneg_upper
            return
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == self._st_param:
            f = self._lookup_state_field(target.attr, require_scalar=True)
            assert isinstance(f.dtype, ScalarType)
            self._emit_mem_store(f.dtype, self._ctx_gep(f.offset), val, prefix="sst")
            return
        if isinstance(target, ast.Subscript):
            if self._is_rt_param_subscript(target):
                raise ValueError(
                    f"RTLJ_PARAM_READONLY: Cannot write to read-only runtime_params element '{ast.unparse(target)}' in {self._diag_context}"
                )
            f, elem_ptr = self._compile_state_array_gep_guarded(target)
            assert isinstance(f.dtype, ArrayType)
            self._emit_mem_store(f.dtype.elem, elem_ptr, val, prefix="ast")
            return
        raise ValueError(f"Unsupported assignment target '{ast.unparse(target)}' in {self._diag_context}")

    @staticmethod
    def _merge_bounds(a: dict[str, int | None], b: dict[str, int | None]) -> dict[str, int | None]:
        merged: dict[str, int | None] = {}
        for k in set(a.keys()) | set(b.keys()):
            va = a.get(k)
            vb = b.get(k)
            merged[k] = max(va, vb) if (va is not None and vb is not None) else None
        return merged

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
        if self._try_emit_actor_builtin_stmt(stmt, detail_prefix="actor"):
            return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError(f"Chained assignments are not supported in {self._diag_context}")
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
                if self._is_rt_param_subscript(stmt.target):
                    raise ValueError(
                        f"RTLJ_PARAM_READONLY: Cannot modify read-only runtime_params element '{ast.unparse(stmt.target)}' in {self._diag_context}"
                    )
                f, elem_ptr = self._compile_state_array_gep_guarded(stmt.target)
                assert isinstance(f.dtype, ArrayType)
                self._emit_subscript_augassign_with_gep(f.dtype.elem, elem_ptr, stmt.op, stmt.value)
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
            pre_bounds = dict(self._local_bounds)

            self._emit(f"{then_lbl}:")
            self._terminated = False
            self._init_locals = set(pre_init)
            self._local_bounds = dict(pre_bounds)
            self._compile_stmts(stmt.body)
            then_term = self._terminated
            then_init = set(self._init_locals)
            then_bounds = dict(self._local_bounds)
            if not then_term:
                self._emit(f"  br label %{merge_lbl}")

            if else_lbl is not None:
                self._emit(f"{else_lbl}:")
                self._terminated = False
                self._init_locals = set(pre_init)
                self._local_bounds = dict(pre_bounds)
                self._compile_stmts(stmt.orelse)
                else_term = self._terminated
                else_init = set(self._init_locals)
                else_bounds = dict(self._local_bounds)
                if not else_term:
                    self._emit(f"  br label %{merge_lbl}")
            else:
                else_term = False
                else_init = set(pre_init)
                else_bounds = dict(pre_bounds)

            if then_term and else_term:
                self._terminated = True
                self._init_locals = pre_init
                self._local_bounds = pre_bounds
            else:
                self._emit(f"{merge_lbl}:")
                self._terminated = False
                if then_term:
                    self._init_locals = else_init
                    self._local_bounds = else_bounds
                elif else_term:
                    self._init_locals = then_init
                    self._local_bounds = then_bounds
                else:
                    self._init_locals = then_init & else_init
                    self._local_bounds = self._merge_bounds(then_bounds, else_bounds)
            return

        if isinstance(stmt, ast.For):
            if stmt.orelse:
                raise ValueError(f"for...else is not supported in {self._diag_context}")
            if not isinstance(stmt.target, ast.Name):
                raise ValueError(f"for-loop target must be a simple variable name in {self._diag_context}")
            if stmt.target.id in (self._st_param, self._bus_param, self._rng_param, self._rt_params_param):
                raise ValueError(f"for-loop target cannot shadow parameter '{stmt.target.id}' in {self._diag_context}")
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
                raise ValueError(f"{self._diag_context} for-loops only support statically bounded 'range(start, stop, step)'")
            rargs = [self._eval_const_int(a) for a in stmt.iter.args]
            if len(rargs) == 1:
                start, stop, step = 0, rargs[0], 1
            elif len(rargs) == 2:
                start, stop, step = rargs[0], rargs[1], 1
            else:
                start, stop, step = rargs[0], rargs[1], rargs[2]
            if step == 0:
                raise ValueError(f"range() step cannot be 0 in {self._diag_context}")
            for bnd in (start, stop, step):
                if not i32.fits(bnd):
                    raise ValueError(f"range() bound {bnd} out of i32 range in {self._diag_context}")

            # Conservative sound bound reset for any variable mutated inside the loop body
            loop_mutated: set[str] = {stmt.target.id}
            for sub in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    loop_mutated.add(sub.id)
            for k in loop_mutated:
                self._local_bounds[k] = None
            loop_var_bound = (stop - 1) if (step > 0 and start >= 0 and stop > start) else None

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
            self._local_bounds[stmt.target.id] = loop_var_bound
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
            for k in loop_mutated:
                self._local_bounds[k] = None
            return

        if isinstance(stmt, ast.Break):
            if not self._loop_stack:
                raise ValueError(f"'break' outside loop in {self._diag_context}")
            self._emit(f"  br label %{self._loop_stack[-1][1]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Continue):
            if not self._loop_stack:
                raise ValueError(f"'continue' outside loop in {self._diag_context}")
            self._emit(f"  br label %{self._loop_stack[-1][0]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                raise ValueError(f"{self._diag_context} step() must not return a value")
            self._emit(f"  ret i32 {ACTOR_RC_OK}")
            self._terminated = True
            return

        raise ValueError(f"Unsupported statement '{type(stmt).__name__}' in {self._diag_context}")

    def _compile_drive_method(self, drive_ast: ast.FunctionDef, *, layout: StateLayout) -> str:
        """Strictly Moore drive(self, st, out) -> void @<name>_drive(ptr %ctx, ptr %dut_in)."""
        args = [a.arg for a in drive_ast.args.args]
        if len(args) != 3:
            raise ValueError(
                f"RTLJ_BFM_IMPURE_DRIVE: {self._diag_context}.drive() must take (self, st, out), got {args}"
            )
        _, st_p, out_p = args
        assigned_ports: set[str] = set()
        drive_names = {p.name for p in self.ports if p.direction == "drive"}

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas = []
        self._body = []
        self._locals = {}
        self._local_bounds = {}
        self._init_locals = set()
        self._active_state_layout = layout
        self._st_param = st_p
        self._bus_param = "__forbidden_bus__"
        self._rng_param = None
        self._rt_params_param = None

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
                            f"RTLJ_BFM_IMPURE_DRIVE: {self._diag_context}.drive() assigns unknown/non-drive port '{pname}'"
                        )
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Call):
                            if not (
                                (isinstance(sub.func, ast.Name) and sub.func.id in _BUILTIN_SCALARS)
                                or resolve_comb_ref(sub.func, self.env) is not None
                            ):
                                raise ValueError(
                                    f"RTLJ_BFM_IMPURE_DRIVE: {self._diag_context}.drive() forbids call '{ast.unparse(sub)}'"
                                )
                        if isinstance(sub, ast.Subscript):
                            raise ValueError(
                                f"RTLJ_BFM_IMPURE_DRIVE: {self._diag_context}.drive() forbids array subscript "
                                f"'{ast.unparse(sub)}' (cannot fail); read registered scalar fields from '{st_p}'."
                            )
                    val = self._compile_expr(stmt.value)
                    self._store_port_field(self.port_map[pname], "%dut_in", val)
                    assigned_ports.add(pname)
                    continue
            raise ValueError(
                f"RTLJ_BFM_IMPURE_DRIVE: {self._diag_context}.drive() must only contain pure Moore assignments "
                f"'out.<drive_port> = <expr(st)>', found '{ast.unparse(stmt)}'"
            )

        missing = drive_names - assigned_ports
        if missing:
            raise ValueError(
                f"RTLJ_BFM_IMPURE_DRIVE: {self._diag_context}.drive() must assign all drive_ports; "
                f"missing: {sorted(missing)}"
            )

        return "\n".join([
            f"define void @{self.name}_drive(ptr %ctx, ptr %dut_in) {{",
            ".entry:",
            *self._allocas,
            *self._body,
            "  ret void",
            "}",
        ])

    def _compile_step_variant(
        self,
        step_ast: ast.FunctionDef,
        *,
        emit_debug_log: bool,
        split_arrays: bool,
        register_checks: bool,
    ) -> str:
        args = [a.arg for a in step_ast.args.args]
        if self.runtime_param_count > 0:
            if len(args) not in (4, 5) or args[-1] != "params":
                raise ValueError(
                    f"RTLJ_PARAM_INVALID_DECL: {self._diag_context}.step() with runtime_params={self.runtime_param_count} "
                    f"must take (self, st, bus, params) or (self, st, bus, rng, params), got {args}"
                )
            self._st_param = args[1]
            self._bus_param = args[2]
            self._rng_param = args[3] if len(args) == 5 else None
            self._rt_params_param = "params"
        else:
            if len(args) not in (3, 4):
                raise ValueError(
                    f"{self._diag_context}.step() must take (self, st, bus) or (self, st, bus, rng), got {args}"
                )
            self._st_param = args[1]
            self._bus_param = args[2]
            self._rng_param = args[3] if len(args) == 4 else None
            self._rt_params_param = None
        self._emit_debug_log = emit_debug_log
        self._split_arrays = split_arrays
        self._register_checks = register_checks
        self._register_metrics = register_checks
        self._active_state_layout = self.scalar_state_layout if split_arrays else self.state_layout

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas = []
        self._body = []
        self._locals = {}
        self._local_bounds = {}
        self._init_locals = set()
        self._terminated = False
        self._loop_stack = []
        if register_checks:
            self.check_sites.clear()
            self.check_descs.clear()
            self.metric_names.clear()
        self.debug_log_tags.clear()

        self._compile_stmts(step_ast.body)
        if not self._terminated:
            self._emit(f"  ret i32 {ACTOR_RC_OK}")

        prologue: list[str] = []
        if self.check_sites:
            prologue.append("  __ZERO_CHECK_HITS_PROLOGUE__")
        if self.metric_names:
            prologue.append("  __ZERO_METRIC_DELTAS_PROLOGUE__")
        extra_sig = (", ptr %arr_ctx" if split_arrays else "") + (", ptr %rt_params" if self.runtime_param_count > 0 else "")
        lines = [
            f"define i32 @{self.name}_step(ptr %ctx, ptr %dut_in, ptr %dut_out{extra_sig}) {{",
            ".entry:",
            *self._allocas,
            *prologue,
            *self._body,
            "}",
        ]
        self._split_arrays = False
        return "\n".join(lines)

    def compile(self) -> ActorModel:
        cls_ann = getattr(self.cls, "__annotations__", {})
        if "state" not in cls_ann:
            raise ValueError(f"{self._diag_context} must declare 'state: <StateSubclass>' annotation")
        state_cls = _resolve_type_expr(cls_ann["state"], self.env)
        if not (isinstance(state_cls, type) and issubclass(state_cls, State) and state_cls is not State):
            raise ValueError(f"{self._diag_context} state annotation must be a State subclass, got {state_cls!r}")

        self.state_layout = _layout_state(
            state_cls,
            self.env,
            align_to=4,
            start_offset=ACTOR_STD_HEADER_BYTES,
            max_array_len=self.max_array_len,
        )
        self._arr_offsets, gpu_array_bytes = _layout_actor_arrays(self.state_layout)
        if gpu_array_bytes > 0:
            self.scalar_state_layout = _layout_state(
                state_cls,
                self.env,
                align_to=4,
                start_offset=ACTOR_STD_HEADER_BYTES,
                max_array_len=self.max_array_len,
                skip_arrays=True,
            )

        drive_ports = getattr(self.cls, "drive_ports", {})
        observe_ports = getattr(self.cls, "observe_ports", {})
        if not isinstance(drive_ports, Mapping) or not isinstance(observe_ports, Mapping):
            raise ValueError(f"{self._diag_context} drive_ports and observe_ports must be dicts")
        self.ports, self.in_struct_bytes, self.out_struct_bytes = compute_port_struct_layout(
            drive_ports, observe_ports, self.env
        )
        self.port_map = {p.name: p for p in self.ports}

        drive_fn = getattr(self.cls, "drive", None)
        step_fn = getattr(self.cls, "step", None)
        if not inspect.isfunction(drive_fn) or not inspect.isfunction(step_fn):
            raise ValueError(f"{self._diag_context} must define both drive(self, st, out) and step(self, st, bus, rng)")

        drive_ast = ast.parse(textwrap.dedent(inspect.getsource(drive_fn))).body[0]
        step_ast = ast.parse(textwrap.dedent(inspect.getsource(step_fn))).body[0]
        assert isinstance(drive_ast, ast.FunctionDef) and isinstance(step_ast, ast.FunctionDef)

        drive_ast.body = _prune_const_ifs(drive_ast.body, self.const_env) or [ast.copy_location(ast.Pass(), drive_ast)]
        step_ast.body = _prune_const_ifs_fixedpoint(step_ast.body, self.const_env) or [
            ast.copy_location(ast.Pass(), step_ast)
        ]

        drive_ir = self._compile_drive_method(drive_ast, layout=self.state_layout)
        drive_ir_split = (
            self._compile_drive_method(drive_ast, layout=self.scalar_state_layout)
            if self.scalar_state_layout is not None
            else None
        )

        step_ir_gpu = self._compile_step_variant(
            step_ast, emit_debug_log=False, split_arrays=False, register_checks=True
        )
        step_ir_gpu_split = (
            self._compile_step_variant(step_ast, emit_debug_log=False, split_arrays=True, register_checks=False)
            if gpu_array_bytes > 0
            else None
        )
        uses_debug = len(self.debug_log_tags) > 0
        step_ir_cpu = (
            self._compile_step_variant(step_ast, emit_debug_log=True, split_arrays=False, register_checks=False)
            if uses_debug
            else None
        )

        # Finalize unified state_bytes, check_hits_offset & metric_deltas_offset
        raw_end = self.state_layout.state_bytes
        if self.check_sites:
            self.check_hits_offset = (raw_end + 3) & ~3
            raw_end = self.check_hits_offset + 4 * len(self.check_sites)
        else:
            self.check_hits_offset = None
        if self.metric_names:
            self.metric_deltas_offset = (raw_end + 7) & ~7
            raw_end = self.metric_deltas_offset + 8 * len(self.metric_names)
        else:
            self.metric_deltas_offset = None
        self.state_bytes = (raw_end + ACTOR_CTX_ALIGN - 1) & ~(ACTOR_CTX_ALIGN - 1)
        if self.state_bytes > self.max_actor_state_bytes:
            raise ValueError(
                f"RTLJ_MEM_ACTOR_BUDGET: {self._diag_context} state_bytes={self.state_bytes} exceeds "
                f"max_actor_state_bytes={self.max_actor_state_bytes}"
            )

        # Finalize compact GPU scalar state_bytes, check_hits_offset & metric_deltas_offset (zero array dead space)
        gpu_scalar_state_bytes = 0
        gpu_scalar_check_hits_offset: int | None = None
        gpu_scalar_metric_deltas_offset: int | None = None
        if gpu_array_bytes > 0 and self.scalar_state_layout is not None:
            sc_end = self.scalar_state_layout.state_bytes
            if self.check_sites:
                gpu_scalar_check_hits_offset = (sc_end + 3) & ~3
                sc_end = gpu_scalar_check_hits_offset + 4 * len(self.check_sites)
            if self.metric_names:
                gpu_scalar_metric_deltas_offset = (sc_end + 7) & ~7
                sc_end = gpu_scalar_metric_deltas_offset + 8 * len(self.metric_names)
            gpu_scalar_state_bytes = (sc_end + ACTOR_CTX_ALIGN - 1) & ~(ACTOR_CTX_ALIGN - 1)

        n_sites = len(self.check_sites)
        n_metrics = len(self.metric_names)
        step_ir_gpu = _patch_check_hits_placeholders(
            step_ir_gpu, self.check_hits_offset, n_sites, self.metric_deltas_offset, n_metrics
        )
        if step_ir_gpu_split is not None:
            step_ir_gpu_split = _patch_check_hits_placeholders(
                step_ir_gpu_split,
                gpu_scalar_check_hits_offset,
                n_sites,
                gpu_scalar_metric_deltas_offset,
                n_metrics,
            )
        if step_ir_cpu is not None:
            step_ir_cpu = _patch_check_hits_placeholders(
                step_ir_cpu, self.check_hits_offset, n_sites, self.metric_deltas_offset, n_metrics
            )

        init_ir, init_ir_split, const_globals, needs_memcpy = self._emit_actor_init_pair(
            unified_state_bytes=self.state_bytes,
            unified_state_layout=self.state_layout,
            scalar_state_bytes=gpu_scalar_state_bytes,
            scalar_state_layout=self.scalar_state_layout,
            gpu_array_bytes=gpu_array_bytes,
            arr_offsets=self._arr_offsets,
        )

        gpu_ll = self._assemble_actor_ir_module(
            init_ir=init_ir,
            drive_ir=drive_ir,
            step_ir=step_ir_gpu,
            const_globals=const_globals,
            needs_memcpy=needs_memcpy,
            include_cpu_log_decl=False,
        )
        gpu_split_ll = (
            self._assemble_actor_ir_module(
                init_ir=init_ir_split,
                drive_ir=drive_ir_split,
                step_ir=step_ir_gpu_split,
                const_globals=const_globals,
                needs_memcpy=needs_memcpy,
                include_cpu_log_decl=False,
            )
            if (step_ir_gpu_split is not None and init_ir_split is not None and drive_ir_split is not None)
            else None
        )
        cpu_ll = (
            self._assemble_actor_ir_module(
                init_ir=init_ir,
                drive_ir=drive_ir,
                step_ir=step_ir_cpu,
                const_globals=const_globals,
                needs_memcpy=needs_memcpy,
                include_cpu_log_decl=True,
            )
            if step_ir_cpu is not None
            else None
        )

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
            metric_names=tuple(self.metric_names),
            metric_deltas_offset=self.metric_deltas_offset,
            runtime_param_count=self.runtime_param_count,
            uses_prng=self.uses_prng,
            uses_debug_log=uses_debug,
            debug_log_tags=tuple(self.debug_log_tags),
            is_sequencer=False,
        )
        return ActorModel(
            meta=meta,
            llvm_ir=gpu_ll,
            cpu_llvm_ir=cpu_ll,
            gpu_array_llvm_ir=gpu_split_ll,
            gpu_array_bytes=gpu_array_bytes,
            gpu_scalar_state_bytes=gpu_scalar_state_bytes,
            gpu_scalar_check_hits_offset=gpu_scalar_check_hits_offset,
            gpu_scalar_metric_deltas_offset=gpu_scalar_metric_deltas_offset,
        )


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
