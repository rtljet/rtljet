"""Shared bare-metal Actor ABI definitions, PRNG/check/debug_log emitters, and compact split-array layout.

Reused by both `@bfm` (`actor.py`) and `@sequencer` (`sequencer.py`) so 48-byte standard header
accesses, Philox4x32-10 PRNG calls, Known-Bits guarded array GEP, `check`/`check_eq`/`debug_log`
lowering, and `init`/`init_split` module assembly share a single authoritative implementation.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from rtljet.compiler.prng import _PHILOX_M0, _PHILOX_M1, _PHILOX_W0, _PHILOX_W1
from rtljet.verify._ast_codegen import (
    _BUILTIN_SCALARS,
    ArrayType,
    ScalarType,
    StateField,
    StateLayout,
    _resolve_scalar,
    _ScalarIrBuilderMixin,
    _Val,
    i64,
    u1,
    u32,
    u64,
)

# =============================================================================
# Actor ABI Constants
# =============================================================================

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
MAX_RUNTIME_PARAMS = 1024


def _validate_runtime_params_decl(count: Any, *, diag_context: str) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or not (0 <= count <= MAX_RUNTIME_PARAMS):
        raise ValueError(
            f"RTLJ_PARAM_INVALID_DECL: {diag_context} runtime_params must be an int in [0, {MAX_RUNTIME_PARAMS}], "
            f"got {count!r}"
        )
    return count


# =============================================================================
# Actor Port Layout, Fault Table & Philox Helper
# =============================================================================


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


def compute_fault_table_hash(fault_table: Sequence[ActorFaultDesc]) -> int:
    payload = "|".join(
        f"{f.code}:{f.name}:{f.kind}:{int(f.actual_signed)}:{int(f.expected_signed)}:{f.payload_width}"
        for f in fault_table
    ).encode("utf-8")
    return _fnv1a_32(payload)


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


def _check_debug_log_arg_purity(
    node: ast.AST,
    *,
    rng_param: str | None,
    state_param: str | None,
    state_layout: StateLayout | None,
    const_env: Mapping[str, int],
) -> None:
    """Enforce strict purity on debug_log() arguments (forbids rng.*, :=, dynamic array subscripts)."""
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


def _layout_actor_arrays(state_layout: StateLayout | None) -> tuple[dict[str, int], int]:
    """Pack all Array[T, N] fields of a StateLayout into a dedicated 16B-aligned `%arr_ctx`."""
    arr_offsets: dict[str, int] = {}
    if state_layout is None:
        return arr_offsets, 0
    cursor = 0
    for f in state_layout.fields:
        if isinstance(f.dtype, ArrayType):
            cursor = (cursor + f.dtype.align - 1) & ~(f.dtype.align - 1)
            arr_offsets[f.name] = cursor
            cursor += f.dtype.storage_bytes
    arr_bytes = ((cursor + ACTOR_CTX_ALIGN - 1) & ~(ACTOR_CTX_ALIGN - 1)) if cursor > 0 else 0
    return arr_offsets, arr_bytes


def _patch_check_hits_placeholders(
    ir_s: str,
    check_hits_offset: int | None,
    n_sites: int,
    metric_deltas_offset: int | None = None,
    n_metrics: int = 0,
) -> str:
    """Resolve check-hits and metric-deltas prologue/offset placeholder tokens."""
    if check_hits_offset is not None and n_sites > 0:
        n_bytes = 4 * n_sites
        zero_prol = (
            f"%.chk_base = getelementptr inbounds i8, ptr %ctx, i64 {check_hits_offset}\n"
            f"  call void @llvm.memset.p0.i32(ptr align 4 %.chk_base, i8 0, i32 {n_bytes}, i1 false)"
        )
        ir_s = ir_s.replace("__ZERO_CHECK_HITS_PROLOGUE__", zero_prol)
        ir_s = re.sub(
            r"__CHECK_HITS_OFF_PLUS_(\d+)__",
            lambda m: str(check_hits_offset + int(m.group(1))),
            ir_s,
        )
    else:
        ir_s = ir_s.replace("  __ZERO_CHECK_HITS_PROLOGUE__\n", "")

    if metric_deltas_offset is not None and n_metrics > 0:
        m_bytes = 8 * n_metrics
        m_prol = (
            f"%.met_base = getelementptr inbounds i8, ptr %ctx, i64 {metric_deltas_offset}\n"
            f"  call void @llvm.memset.p0.i32(ptr align 8 %.met_base, i8 0, i32 {m_bytes}, i1 false)"
        )
        ir_s = ir_s.replace("__ZERO_METRIC_DELTAS_PROLOGUE__", m_prol)
        ir_s = re.sub(
            r"__METRIC_DELTAS_OFF_PLUS_(\d+)__",
            lambda m: str(metric_deltas_offset + int(m.group(1))),
            ir_s,
        )
    else:
        ir_s = ir_s.replace("  __ZERO_METRIC_DELTAS_PROLOGUE__\n", "")
    return ir_s


# =============================================================================
# Shared Actor LLVM IR Emitter Mixin (for @bfm and @sequencer)
# =============================================================================


class _ActorIrEmitterMixin(_ScalarIrBuilderMixin):
    """Shared Actor IR helpers: 48B header, ports, PRNG, Known-Bits OOB guard, checks, metrics, init & module assembly."""

    name: str
    uses_prng: bool
    check_sites: list[str]
    check_descs: list[ActorFaultDesc]
    metric_names: list[str]
    debug_log_tags: list[str]
    _emit_debug_log: bool
    _register_checks: bool
    _register_metrics: bool
    _split_arrays: bool
    _arr_offsets: dict[str, int]
    _st_param: str | None
    _bus_param: str
    _rng_param: str | None
    _rt_params_param: str | None
    runtime_param_count: int
    _active_state_layout: StateLayout | None
    port_map: dict[str, ActorPortField]

    def _ctx_gep(self, offset: int) -> str:
        p = self._next_ssa("cgp")
        self._emit(f"  {p} = getelementptr inbounds i8, ptr %ctx, i64 {offset}")
        return p

    def _port_scalar_type(self, pf: ActorPortField) -> ScalarType:
        if pf.width > 64:
            raise ValueError(
                f"RTLJ_PORT_WIDTH_MISMATCH: {self._diag_context} port '{pf.name}' width {pf.width} > 64; "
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
            return _Val(ssa=v, dtype=u1, max_bound=1)
        sb = pf.storage_bytes
        if sb * 8 == pty.width:
            v = self._next_ssa("pld")
            self._emit(f"  {v} = load i{pty.width}, ptr {gp}, align {pf.align}")
        else:
            raw = self._next_ssa("pldr")
            v = self._next_ssa("pldt")
            self._emit(f"  {raw} = load i{sb * 8}, ptr {gp}, align {pf.align}")
            self._emit(f"  {v} = trunc i{sb * 8} {raw} to i{pty.width}")
        bound = pty.max_value if not pty.signed else None
        return _Val(ssa=v, dtype=pty, max_bound=bound)

    def _store_port_field(self, pf: ActorPortField, struct_ptr: str, val: _Val, *, offset_override: int | None = None) -> None:
        pty = self._port_scalar_type(pf)
        cv = self._coerce(val, pty)
        off = pf.offset if offset_override is None else offset_override
        gp = self._next_ssa("pgp")
        self._emit(f"  {gp} = getelementptr inbounds i8, ptr {struct_ptr}, i64 {off}")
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
        return _Val(ssa=rv, dtype=u32, max_bound=u32.max_value)

    def _emit_rng_call(self, call: ast.Call, *, shadowed: set[str] | None = None) -> _Val:
        assert isinstance(call.func, ast.Attribute)
        mname = call.func.attr
        if mname == "u32":
            if call.args or call.keywords:
                raise ValueError(f"RTLJ_RNG_INVALID_ARGS: rng.u32() takes no arguments in {self._diag_context}")
            return self._emit_rng_u32()
        if mname == "bits":
            if len(call.args) != 1 or call.keywords:
                raise ValueError(
                    f"RTLJ_RNG_INVALID_ARGS: rng.bits(w) takes 1 compile-time width argument in {self._diag_context}"
                )
            w = self._eval_const_int(call.args[0], shadowed=shadowed)
            if not (1 <= w <= 32):
                raise ValueError(
                    f"RTLJ_RNG_INVALID_ARGS: rng.bits(w) width must be in [1, 32], got {w} in {self._diag_context}"
                )
            r32 = self._emit_rng_u32()
            if w == 32:
                return r32
            mask = (1 << w) - 1
            m_ssa = self._next_ssa("rbm")
            self._emit(f"  {m_ssa} = and i32 {r32.ssa}, {mask}")
            return _Val(ssa=m_ssa, dtype=u32, max_bound=mask)
        if mname == "chance":
            if len(call.args) != 2 or call.keywords:
                raise ValueError(
                    f"RTLJ_RNG_INVALID_ARGS: rng.chance(num, den) takes 2 compile-time int arguments in {self._diag_context}"
                )
            num = self._eval_const_int(call.args[0], shadowed=shadowed)
            den = self._eval_const_int(call.args[1], shadowed=shadowed)
            if den <= 0 or num < 0 or num > den:
                raise ValueError(
                    f"RTLJ_RNG_INVALID_ARGS: Invalid rng.chance({num}, {den}) in {self._diag_context}; "
                    "requires den > 0 and 0 <= num <= den"
                )
            if num == 0:
                return _Val(ssa="0", dtype=u1, const_int=0, max_bound=0)
            if num == den:
                return _Val(ssa="1", dtype=u1, const_int=1, max_bound=1)
            r32 = self._emit_rng_u32()
            thresh = min(0xFFFFFFFF, max(1, (num * 4294967296) // den))
            c = self._next_ssa("rchk")
            self._emit(f"  {c} = icmp ult i32 {r32.ssa}, {thresh}")
            return _Val(ssa=c, dtype=u1, max_bound=1)
        raise ValueError(
            f"RTLJ_RNG_INVALID_ARGS: Unknown rng method '{mname}' in {self._diag_context}; "
            "supported: rng.u32(), rng.bits(w), rng.chance(num, den)"
        )

    def _lookup_state_field(self, fname: str, *, require_scalar: bool = False, require_array: bool = False) -> StateField:
        if self._active_state_layout is None:
            raise ValueError(f"{self._diag_context} has no State class declared")
        if fname not in self._active_state_layout.field_map:
            raise ValueError(
                f"State '{self._active_state_layout.cls_name}' has no field '{fname}' in {self._diag_context}"
            )
        f = self._active_state_layout.field_map[fname]
        if require_scalar and isinstance(f.dtype, ArrayType):
            raise ValueError(
                f"Array field '{self._active_state_layout.cls_name}.{fname}' must be indexed with [idx] in {self._diag_context}"
            )
        if require_array and not isinstance(f.dtype, ArrayType):
            raise ValueError(
                f"State field '{self._active_state_layout.cls_name}.{fname}' is scalar, not an Array in {self._diag_context}"
            )
        return f

    def _is_rt_param_subscript(self, node: ast.Subscript) -> bool:
        return (
            self._rt_params_param is not None
            and self.runtime_param_count > 0
            and isinstance(node.value, ast.Name)
            and node.value.id == self._rt_params_param
        )

    def _compile_rt_param_load(self, node: ast.Subscript) -> _Val:
        """Compile read-only `params[idx] -> u32` with compile-time / Known-Bits / runtime OOB checks."""
        idx_val = self._compile_expr(node.slice)
        k_len = self.runtime_param_count
        if idx_val.const_int is not None:
            k = idx_val.const_int
            if not (0 <= k < k_len):
                raise ValueError(
                    f"RTLJ_PARAM_INDEX_OOB: Constant runtime_params index {k} out of range "
                    f"[0, {k_len - 1}] in {self._diag_context}"
                )
            p = self._next_ssa("rtgp")
            v = self._next_ssa("rtld")
            self._emit(f"  {p} = getelementptr inbounds i32, ptr %rt_params, i64 {k}")
            self._emit(f"  {v} = load i32, ptr {p}, align 4")
            return _Val(ssa=v, dtype=u32, max_bound=u32.max_value)

        if idx_val.dtype.width == 64:
            idx64 = idx_val.ssa
        else:
            op = "sext" if idx_val.dtype.signed else "zext"
            idx64 = self._next_ssa("rti64")
            self._emit(f"  {idx64} = {op} {idx_val.dtype.llvm_type} {idx_val.ssa} to i64")

        upper = idx_val.proven_nonneg_upper
        if not (upper is not None and upper < k_len):
            oob_cmp = self._next_ssa("rtoob")
            oob_lbl = self._next_label("rtparam_oob")
            ok_lbl = self._next_label("rtparam_ok")
            self._emit(f"  {oob_cmp} = icmp uge i64 {idx64}, {k_len}")
            self._emit(f"  br i1 {oob_cmp}, label %{oob_lbl}, label %{ok_lbl}")
            self._emit(f"{oob_lbl}:")
            self._emit_fault_return(ACTOR_FAULT_OOB, idx64, str(k_len))
            self._emit(f"{ok_lbl}:")

        p = self._next_ssa("rtgp")
        v = self._next_ssa("rtld")
        self._emit(f"  {p} = getelementptr inbounds i32, ptr %rt_params, i64 {idx64}")
        self._emit(f"  {v} = load i32, ptr {p}, align 4")
        return _Val(ssa=v, dtype=u32, max_bound=u32.max_value)

    def _compile_state_array_gep_guarded(self, node: ast.Subscript) -> tuple[StateField, str]:
        if not (
            self._st_param is not None
            and self._active_state_layout is not None
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == self._st_param
        ):
            raise ValueError(f"Unsupported subscript '{ast.unparse(node)}' in {self._diag_context}")
        f = self._lookup_state_field(node.value.attr, require_array=True)
        assert isinstance(f.dtype, ArrayType)
        arr_ty = f.dtype
        idx_val = self._compile_expr(node.slice)

        base_ptr = "%arr_ctx" if self._split_arrays else "%ctx"
        base_off = self._arr_offsets[f.name] if self._split_arrays else f.offset

        # 1. Compile-time constant index: O(1) GEP, zero branch
        if idx_val.const_int is not None:
            k = idx_val.const_int
            if not (0 <= k < arr_ty.length):
                raise ValueError(
                    f"RTLJ_ARR_CONST_OOB: Constant index {k} out of range [0, {arr_ty.length - 1}] "
                    f"for '{self._active_state_layout.cls_name}.{f.name}'"
                )
            p = self._next_ssa("agepc")
            self._emit(f"  {p} = getelementptr inbounds i8, ptr {base_ptr}, i64 {base_off + k * arr_ty.elem_stride}")
            return f, p

        # Convert index to i64 (sext if signed, zext if unsigned)
        if idx_val.dtype.width == 64:
            idx64 = idx_val.ssa
        else:
            op = "sext" if idx_val.dtype.signed else "zext"
            idx64 = self._next_ssa("i64")
            self._emit(f"  {idx64} = {op} {idx_val.dtype.llvm_type} {idx_val.ssa} to i64")

        # 2. Known-Bits / unsigned type-range statically proven in-bounds: zero branch!
        upper = idx_val.proven_nonneg_upper
        need_guard = not (upper is not None and upper < arr_ty.length)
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
        if base_off == 0:
            byte_off = scaled
        else:
            byte_off = self._next_ssa("aoff")
            self._emit(f"  {byte_off} = add i64 {scaled}, {base_off}")
        p = self._next_ssa("agep")
        self._emit(f"  {p} = getelementptr inbounds i8, ptr {base_ptr}, i64 {byte_off}")
        return f, p

    def _emit_check_site(
        self,
        site_name: str,
        cond_i1: str,
        act_i64: str,
        exp_i64: str,
        *,
        detail_prefix: str = "actor",
        actual_signed: bool = False,
        expected_signed: bool = False,
        payload_width: int = 64,
    ) -> None:
        if self._register_checks:
            if site_name in self.check_sites:
                raise ValueError(
                    f"Duplicate static check site name '{site_name}' in {self._diag_context}; "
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
                    detail=f"{detail_prefix} check '{site_name}' failed",
                    actual_signed=actual_signed,
                    expected_signed=expected_signed,
                    payload_width=payload_width,
                )
            )
        else:
            site_idx = self.check_sites.index(site_name)
            code = ACTOR_FAULT_CHECK_BASE - site_idx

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

    def _try_emit_actor_builtin_stmt(self, stmt: ast.stmt, *, detail_prefix: str = "actor") -> bool:
        """Emit `check(...)`, `check_eq(...)`, or `debug_log(...)` statement if matched; return True if handled."""
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)):
            return False
        cname = stmt.value.func.id
        call = stmt.value
        if cname == "check":
            if len(call.args) != 2 or call.keywords:
                raise ValueError(f"check(cond, name) requires 2 positional arguments in {self._diag_context}")
            if not isinstance(call.args[1], ast.Constant) or not isinstance(call.args[1].value, str):
                raise ValueError(f"check() second argument 'name' must be a string literal in {self._diag_context}")
            cv = self._to_i1(self._compile_expr(call.args[0]))
            self._emit_check_site(call.args[1].value, cv.ssa, "0", "1", detail_prefix=detail_prefix)
            return True
        if cname == "check_eq":
            if len(call.args) != 3 or call.keywords:
                raise ValueError(
                    f"check_eq(actual, expected, name) requires 3 positional arguments in {self._diag_context}"
                )
            if not isinstance(call.args[2], ast.Constant) or not isinstance(call.args[2].value, str):
                raise ValueError(
                    f"check_eq() third argument 'name' must be a string literal in {self._diag_context}"
                )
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
                detail_prefix=detail_prefix,
                actual_signed=cty.signed,
                expected_signed=cty.signed,
                payload_width=cty.width,
            )
            return True
        if cname == "debug_log":
            if not (1 <= len(call.args) <= 3) or call.keywords:
                raise ValueError(
                    f"debug_log(tag[, v0[, v1]]) takes 1 to 3 positional arguments in {self._diag_context}"
                )
            if not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
                raise ValueError(
                    f"debug_log() first argument 'tag' must be a string literal in {self._diag_context}"
                )
            tag = call.args[0].value
            for arg_expr in call.args[1:]:
                _check_debug_log_arg_purity(
                    arg_expr,
                    rng_param=self._rng_param,
                    state_param=self._st_param,
                    state_layout=self._active_state_layout,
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
            return True
        if cname == "record_metric":
            if not (1 <= len(call.args) <= 2) or call.keywords:
                raise ValueError(
                    f"RTLJ_METRIC_INVALID: record_metric(name[, delta]) requires 1 or 2 positional arguments in {self._diag_context}"
                )
            if (
                not isinstance(call.args[0], ast.Constant)
                or not isinstance(call.args[0].value, str)
                or not call.args[0].value.strip()
            ):
                raise ValueError(
                    f"RTLJ_METRIC_INVALID: record_metric() first argument 'name' must be a non-empty string literal in {self._diag_context}"
                )
            mname = call.args[0].value
            if len(call.args) == 1:
                delta_ssa = "1"
            else:
                dv = self._compile_expr(call.args[1])
                if dv.const_int is not None:
                    if dv.const_int < 0:
                        raise ValueError(
                            f"RTLJ_TYPE_MIXED_SIGN: record_metric('{mname}', delta) delta must be non-negative in {self._diag_context}, got {dv.const_int}"
                        )
                    delta_ssa = self._coerce(dv, u64).ssa
                elif dv.dtype.signed:
                    raise ValueError(
                        f"RTLJ_TYPE_MIXED_SIGN: record_metric('{mname}', delta) requires an unsigned delta in {self._diag_context}, got {dv.dtype}; cast explicitly with u64(x)"
                    )
                else:
                    delta_ssa = self._coerce(dv, u64).ssa
            if mname in self.metric_names:
                m_idx = self.metric_names.index(mname)
            elif self._register_metrics:
                m_idx = len(self.metric_names)
                self.metric_names.append(mname)
            else:
                raise RuntimeError(f"Unregistered metric '{mname}' during secondary emission pass in {self._diag_context}")
            mp = self._next_ssa("mdp")
            mv = self._next_ssa("mdv")
            mn = self._next_ssa("mdn")
            self._emit(f"  {mp} = getelementptr inbounds i8, ptr %ctx, i64 __METRIC_DELTAS_OFF_PLUS_{m_idx * 8}__")
            self._emit(f"  {mv} = load i64, ptr {mp}, align 8")
            self._emit(f"  {mn} = add i64 {mv}, {delta_ssa}")
            self._emit(f"  store i64 {mn}, ptr {mp}, align 8")
            return True
        return False

    def _emit_actor_init_pair(
        self,
        *,
        unified_state_bytes: int,
        unified_state_layout: StateLayout | None,
        scalar_state_bytes: int,
        scalar_state_layout: StateLayout | None,
        gpu_array_bytes: int,
        arr_offsets: Mapping[str, int],
        reg_drive_offsets: Mapping[str, int] | None = None,
        ports: Sequence[ActorPortField] = (),
    ) -> tuple[str, str | None, list[str], bool]:
        """Emit standard `init(ctx, seed)` and optional compact split `init(ctx, seed, arr_ctx)`."""

        def _make_hdr(ctx_bytes: int) -> list[str]:
            lines = [
                f"  call void @llvm.memset.p0.i32(ptr align 16 %ctx, i8 0, i32 {ctx_bytes}, i1 false)",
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
            if reg_drive_offsets:
                for idx, pf in enumerate(ports):
                    if pf.direction == "drive" and pf.reset_val != 0:
                        off = reg_drive_offsets[pf.name]
                        sb_bits = pf.storage_bytes * 8
                        rval = pf.reset_val & ((1 << pf.width) - 1)
                        lines.append(f"  %.drp{idx} = getelementptr inbounds i8, ptr %ctx, i64 {off}")
                        lines.append(f"  store i{sb_bits} {rval}, ptr %.drp{idx}, align {pf.align}")
            return lines

        init_body = _make_hdr(unified_state_bytes)
        init_split_body: list[str] | None = (
            _make_hdr(scalar_state_bytes)
            + [f"  call void @llvm.memset.p0.i32(ptr align 16 %arr_ctx, i8 0, i32 {gpu_array_bytes}, i1 false)"]
            if gpu_array_bytes > 0
            else None
        )

        const_globals: list[str] = []
        needs_memcpy = False
        if unified_state_layout is not None:
            for fi, f in enumerate(unified_state_layout.fields):
                if isinstance(f.dtype, ArrayType):
                    if isinstance(f.default, tuple):
                        needs_memcpy = True
                        elem_ir_ty = f.dtype.elem.slot_llvm_type
                        vals_s = ", ".join(f"{elem_ir_ty} {v}" for v in f.default)
                        gname = f"@.{self.name}_arr_init_{fi}"
                        const_globals.append(
                            f"{gname} = private unnamed_addr constant [{f.dtype.length} x {elem_ir_ty}] "
                            f"[{vals_s}], align {f.dtype.align}"
                        )
                        init_body.append(f"  %.srp{fi} = getelementptr inbounds i8, ptr %ctx, i64 {f.offset}")
                        init_body.append(
                            f"  call void @llvm.memcpy.p0.p0.i32(ptr align {f.dtype.align} %.srp{fi}, "
                            f"ptr align {f.dtype.align} {gname}, i32 {f.dtype.storage_bytes}, i1 false)"
                        )
                        if init_split_body is not None:
                            aoff = arr_offsets[f.name]
                            init_split_body.append(f"  %.srp{fi} = getelementptr inbounds i8, ptr %arr_ctx, i64 {aoff}")
                            init_split_body.append(
                                f"  call void @llvm.memcpy.p0.p0.i32(ptr align {f.dtype.align} %.srp{fi}, "
                                f"ptr align {f.dtype.align} {gname}, i32 {f.dtype.storage_bytes}, i1 false)"
                            )
                elif f.default != 0:
                    slot_ty = f.dtype.slot_llvm_type
                    init_body.append(f"  %.srp{fi} = getelementptr inbounds i8, ptr %ctx, i64 {f.offset}")
                    init_body.append(f"  store {slot_ty} {f.default}, ptr %.srp{fi}, align {f.dtype.align}")

        if init_split_body is not None and scalar_state_layout is not None:
            for fi, f in enumerate(scalar_state_layout.fields):
                if not isinstance(f.dtype, ArrayType) and f.default != 0:
                    slot_ty = f.dtype.slot_llvm_type
                    init_split_body.append(f"  %.ssp{fi} = getelementptr inbounds i8, ptr %ctx, i64 {f.offset}")
                    init_split_body.append(f"  store {slot_ty} {f.default}, ptr %.ssp{fi}, align {f.dtype.align}")

        init_ir = "\n".join([
            f"define void @{self.name}_init(ptr %ctx, i64 %seed) {{",
            ".entry:",
            *init_body,
            "  ret void",
            "}",
        ])
        init_ir_split = (
            "\n".join([
                f"define void @{self.name}_init(ptr %ctx, i64 %seed, ptr %arr_ctx) {{",
                ".entry:",
                *init_split_body,
                "  ret void",
                "}",
            ])
            if init_split_body is not None
            else None
        )
        return init_ir, init_ir_split, const_globals, needs_memcpy

    def _assemble_actor_ir_module(
        self,
        *,
        init_ir: str,
        drive_ir: str,
        step_ir: str,
        const_globals: Sequence[str],
        needs_memcpy: bool,
        include_cpu_log_decl: bool,
    ) -> str:
        parts = ["declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1 immarg)"]
        if needs_memcpy:
            parts.append(
                "declare void @llvm.memcpy.p0.p0.i32(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i32, i1 immarg)"
            )
        if include_cpu_log_decl:
            parts.append("declare void @rtljet_cpu_log(i32, i64, i64)")
        parts.extend(const_globals)
        used_combs = getattr(self, "_used_combs", None)
        if used_combs:
            for c_ref in used_combs.values():
                parts.extend(["", c_ref.llvm_def])
        if self.uses_prng:
            parts.extend(["", emit_actor_philox_llvm()])
        parts.extend(["", init_ir, "", drive_ir, "", step_ir])
        return "\n".join(parts)
