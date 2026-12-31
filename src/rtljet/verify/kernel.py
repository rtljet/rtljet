"""Lightweight Python @kernel AST-to-bare-metal-LLVM-IR frontend for RTLJet RefModel.

Note on integer semantics:
- All values are fixed-width two's-complement integers (`u1`..`u64`, `i8`..`i64`).
- Signed `//` and `%` follow C / LLVM truncating-toward-zero semantics (`sdiv` / `srem`).
- Implicit mixing of signed and unsigned operands is rejected; use explicit casts (`i32(x)`, `u32(x)`).
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, get_args, get_origin

from rtljet.verify.expr import Expr
from rtljet.verify.ir import RefModel

_OUT_PARAM_RE = re.compile(r"^out_\d+$")


@dataclass(frozen=True)
class ScalarType:
    """Fixed-width integer type marker for @kernel annotations and casts."""

    name: str
    width: int
    signed: bool = False

    @property
    def llvm_type(self) -> str:
        return f"i{self.width}"

    @property
    def storage_bytes(self) -> int:
        return max(1, (self.width + 7) // 8)

    @property
    def align(self) -> int:
        sb = self.storage_bytes
        if sb <= 1:
            return 1
        if sb <= 2:
            return 2
        if sb <= 4:
            return 4
        return 8

    @property
    def min_value(self) -> int:
        if self.signed:
            return -(1 << (self.width - 1))
        return 0

    @property
    def max_value(self) -> int:
        if self.signed:
            return (1 << (self.width - 1)) - 1
        return (1 << self.width) - 1

    def fits(self, value: int) -> bool:
        return self.min_value <= value <= self.max_value

    def __call__(self, value: int) -> int:
        mask = (1 << self.width) - 1
        v = int(value) & mask
        if self.signed and (v & (1 << (self.width - 1))):
            return v - (1 << self.width)
        return v

    def __repr__(self) -> str:
        return self.name


u1 = ScalarType("u1", 1, False)
u8 = ScalarType("u8", 8, False)
u16 = ScalarType("u16", 16, False)
u32 = ScalarType("u32", 32, False)
u64 = ScalarType("u64", 64, False)
i8 = ScalarType("i8", 8, True)
i16 = ScalarType("i16", 16, True)
i32 = ScalarType("i32", 32, True)
i64 = ScalarType("i64", 64, True)

_BUILTIN_SCALARS: dict[str, ScalarType] = {
    "u1": u1,
    "u8": u8,
    "u16": u16,
    "u32": u32,
    "u64": u64,
    "i8": i8,
    "i16": i16,
    "i32": i32,
    "i64": i64,
    "bool": u1,
}

DEFAULT_GPU_MAX_ARRAY_LEN = 256
DEFAULT_CPU_MAX_ARRAY_LEN = 1024


_SUPPORTED_ARRAY_ELEMS = frozenset({u1, u8, u16, u32, u64, i8, i16, i32, i64})


@dataclass(frozen=True)
class ArrayType:
    """Fixed-length scalar array type marker `Array[T, N]` for State structs."""

    elem: ScalarType
    length: int

    def __post_init__(self) -> None:
        if not isinstance(self.elem, ScalarType) or self.elem not in _SUPPORTED_ARRAY_ELEMS:
            raise ValueError(
                f"RTLJ_ARR_UNSUPPORTED_ELEM: Array element type must be one of u1/u8/u16/u32/u64/i8/i16/i32/i64, "
                f"got {self.elem!r}"
            )
        if isinstance(self.length, bool) or not isinstance(self.length, int) or self.length <= 0:
            raise ValueError(
                f"RTLJ_ARR_INVALID_LEN: Array length must be a positive compile-time integer, got {self.length!r}"
            )

    @property
    def elem_stride(self) -> int:
        return self.elem.storage_bytes

    @property
    def align(self) -> int:
        return self.elem.align

    @property
    def storage_bytes(self) -> int:
        return self.elem_stride * self.length

    def __repr__(self) -> str:
        return f"Array[{self.elem.name}, {self.length}]"


class Array:
    """Subscriptable fixed-length array type marker: `Array[u32, 256]`."""

    def __class_getitem__(cls, params: Any) -> ArrayType:
        if not isinstance(params, tuple) or len(params) != 2:
            raise ValueError(
                f"RTLJ_ARR_INVALID_LEN: Array requires exactly 2 type arguments Array[T, N], got {params!r}"
            )
        elem_raw, length_raw = params
        elem = _resolve_scalar(elem_raw, {})
        if elem is None:
            raise ValueError(
                f"RTLJ_ARR_UNSUPPORTED_ELEM: Array element type must be a fixed-width ScalarType, got {elem_raw!r}"
            )
        if isinstance(length_raw, bool) or not isinstance(length_raw, int) or length_raw <= 0:
            raise ValueError(
                f"RTLJ_ARR_INVALID_LEN: Array length must be a positive compile-time integer, got {length_raw!r}"
            )
        return ArrayType(elem=elem, length=length_raw)


@dataclass(frozen=True)
class StateField:
    name: str
    dtype: ScalarType | ArrayType
    default: int | tuple[int, ...]
    offset: int

    @property
    def is_array(self) -> bool:
        return isinstance(self.dtype, ArrayType)


@dataclass(frozen=True)
class StateLayout:
    cls_name: str
    fields: tuple[StateField, ...]
    field_map: Mapping[str, StateField]
    state_bytes: int


class State:
    """Base class for fixed-width @kernel / @bfm / @sequencer state structs.

    Example::

        class Crc8State(State):
            reg: u8 = 0xFF
            lut: Array[u32, 16] = 0
    """


def _resolve_scalar(obj: Any, env: Mapping[str, Any]) -> ScalarType | None:
    if isinstance(obj, ScalarType):
        return obj
    if obj is bool:
        return u1
    if isinstance(obj, str):
        if obj in _BUILTIN_SCALARS:
            return _BUILTIN_SCALARS[obj]
        if obj in env:
            return _resolve_scalar(env[obj], env)
    return None


def _eval_type_const_int(node: ast.AST, env: Mapping[str, Any]) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_type_const_int(node.operand, env)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_type_const_int(node.operand, env)
    if isinstance(node, ast.Name) and node.id in env:
        v = env[node.id]
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    raise ValueError(
        f"RTLJ_ARR_INVALID_LEN: Array length must be a positive compile-time integer constant, got {ast.unparse(node)!r}"
    )


def _resolve_type_expr(ann: Any, env: Mapping[str, Any]) -> Any:
    """Resolve a type annotation (runtime object or PEP 563 string) without eval()."""
    if isinstance(ann, ArrayType):
        return ann
    sc = _resolve_scalar(ann, env)
    if sc is not None:
        return sc
    if isinstance(ann, type) and issubclass(ann, State) and ann is not State:
        return ann
    origin = get_origin(ann)
    if origin is tuple:
        args = get_args(ann)
        resolved = tuple(_resolve_scalar(a, env) for a in args)
        if not resolved or any(r is None for r in resolved):
            raise ValueError(f"Unsupported tuple return annotation {ann!r}; elements must be fixed-width scalar types")
        return resolved
    if isinstance(ann, str):
        tree = ast.parse(ann.strip(), mode="eval").body
        if isinstance(tree, ast.Name):
            if tree.id in _BUILTIN_SCALARS:
                return _BUILTIN_SCALARS[tree.id]
            if tree.id in env:
                return _resolve_type_expr(env[tree.id], env)
            raise ValueError(f"Unresolved type annotation '{tree.id}' in @kernel")
        if isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name) and tree.value.id == "Array":
            sl = tree.slice
            if not isinstance(sl, ast.Tuple) or len(sl.elts) != 2:
                raise ValueError(
                    f"RTLJ_ARR_INVALID_LEN: Array requires exactly 2 arguments Array[T, N], got {ann!r}"
                )
            elem_node, len_node = sl.elts
            if isinstance(elem_node, ast.Subscript):
                raise ValueError(
                    f"RTLJ_ARR_UNSUPPORTED_ELEM: Nested Array or generic element type is forbidden in {ann!r}"
                )
            if not isinstance(elem_node, ast.Name):
                raise ValueError(f"RTLJ_ARR_UNSUPPORTED_ELEM: Unsupported Array element annotation in {ann!r}")
            elem = _resolve_scalar(elem_node.id, env)
            if elem is None:
                raise ValueError(
                    f"RTLJ_ARR_UNSUPPORTED_ELEM: Array element '{elem_node.id}' must be a fixed-width ScalarType"
                )
            length = _eval_type_const_int(len_node, env)
            return ArrayType(elem=elem, length=length)
        if isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name) and tree.value.id == "tuple":
            sl = tree.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            resolved_elts: list[ScalarType] = []
            for e in elts:
                if not isinstance(e, ast.Name):
                    raise ValueError(f"Unsupported tuple element annotation in {ann!r}")
                r = _resolve_type_expr(e.id, env)
                if not isinstance(r, ScalarType):
                    raise ValueError(f"Tuple return element '{e.id}' must be a fixed-width scalar type")
                resolved_elts.append(r)
            return tuple(resolved_elts)
    raise ValueError(
        f"Unsupported @kernel type annotation {ann!r}; expected u1/u8/u16/u32/u64/i8/i16/i32/i64, bool, "
        "Array[T, N], tuple[...], or a State subclass"
    )


def _layout_state(
    state_cls: type[State],
    env: Mapping[str, Any],
    *,
    align_to: int = 8,
    start_offset: int = 0,
    max_array_len: int = DEFAULT_GPU_MAX_ARRAY_LEN,
) -> StateLayout:
    raw_ann: dict[str, Any] = {}
    for cls in reversed(state_cls.__mro__):
        if cls in (object, State):
            continue
        cls_ann = cls.__dict__.get("__annotations__", {})
        for fname, fann in cls_ann.items():
            raw_ann[fname] = fann
    if not raw_ann:
        raise ValueError(f"State subclass '{state_cls.__name__}' must declare at least one typed field")
    fields: list[StateField] = []
    offset = start_offset
    for fname, fann in raw_ann.items():
        if fname.startswith("_"):
            raise ValueError(f"State field '{fname}' cannot start with '_'")
        dtype = _resolve_type_expr(fann, env)
        if isinstance(dtype, ArrayType):
            if dtype.length > max_array_len:
                raise ValueError(
                    f"RTLJ_ARR_TOO_LARGE: State field '{state_cls.__name__}.{fname}' has length {dtype.length} "
                    f"> max_array_len={max_array_len}"
                )
            raw_default = getattr(state_cls, fname, 0)
            if isinstance(raw_default, int) and not isinstance(raw_default, bool) and raw_default == 0:
                default_val: int | tuple[int, ...] = 0
            elif isinstance(raw_default, tuple):
                if len(raw_default) != dtype.length:
                    raise ValueError(
                        f"RTLJ_ARR_INIT_MISMATCH: State field '{state_cls.__name__}.{fname}' default tuple "
                        f"length {len(raw_default)} != Array length {dtype.length}"
                    )
                parsed_elts: list[int] = []
                for idx_e, ev in enumerate(raw_default):
                    if isinstance(ev, bool):
                        if dtype.elem.width != 1:
                            raise ValueError(
                                f"RTLJ_ARR_INIT_MISMATCH: Boolean element at index {idx_e} for non-u1 array '{fname}'"
                            )
                        ev_i = int(ev)
                    elif isinstance(ev, int):
                        ev_i = ev
                    else:
                        raise ValueError(
                            f"RTLJ_ARR_INIT_MISMATCH: Array '{fname}' default element {idx_e} must be int, got {ev!r}"
                        )
                    if not dtype.elem.fits(ev_i):
                        raise ValueError(
                            f"RTLJ_ARR_INIT_MISMATCH: Array '{fname}' default element {idx_e} value {ev_i} "
                            f"out of range for {dtype.elem}"
                        )
                    parsed_elts.append(ev_i)
                default_val = 0 if all(v == 0 for v in parsed_elts) else tuple(parsed_elts)
            else:
                raise ValueError(
                    f"RTLJ_ARR_INIT_MISMATCH: State array field '{state_cls.__name__}.{fname}' default must be 0 "
                    f"or a {dtype.length}-tuple of {dtype.elem} constants, got {raw_default!r}"
                )
            align = dtype.align
            offset = (offset + align - 1) & ~(align - 1)
            fields.append(StateField(name=fname, dtype=dtype, default=default_val, offset=offset))
            offset += dtype.storage_bytes
        elif isinstance(dtype, ScalarType):
            raw_default = getattr(state_cls, fname, 0)
            if isinstance(raw_default, bool):
                if dtype.width != 1:
                    raise ValueError(f"Boolean default for non-u1 State field '{fname}'")
                default_val = int(raw_default)
            elif isinstance(raw_default, int):
                default_val = raw_default
            else:
                raise ValueError(f"State field '{state_cls.__name__}.{fname}' default must be an int, got {raw_default!r}")
            if not dtype.fits(default_val):
                raise ValueError(
                    f"State field '{state_cls.__name__}.{fname}' default {default_val} out of range for {dtype}"
                )
            align = dtype.align
            offset = (offset + align - 1) & ~(align - 1)
            fields.append(StateField(name=fname, dtype=dtype, default=default_val, offset=offset))
            offset += dtype.storage_bytes
        else:
            raise ValueError(
                f"State field '{state_cls.__name__}.{fname}' must be a ScalarType or Array[T, N], got {dtype!r}"
            )
    state_bytes = (offset + align_to - 1) & ~(align_to - 1)
    return StateLayout(
        cls_name=state_cls.__name__,
        fields=tuple(fields),
        field_map={f.name: f for f in fields},
        state_bytes=state_bytes,
    )


@dataclass(frozen=True)
class _Val:
    ssa: str  # "%.t0" or integer literal string like "42"
    dtype: ScalarType
    const_int: int | None = None  # Non-None for compile-time integer literals


def _infer_literal_type(v: int) -> ScalarType:
    if 0 <= v <= 0xFFFFFFFF:
        return u32
    if -(1 << 31) <= v < 0:
        return i32
    if 0 <= v <= 0xFFFFFFFFFFFFFFFF:
        return u64
    if -(1 << 63) <= v < 0:
        return i64
    raise ValueError(f"Integer constant {v} exceeds 64-bit range in @kernel")


class _KernelCompiler:
    def __init__(
        self,
        fn: Callable[..., Any],
        func_ast: ast.FunctionDef,
        env: Mapping[str, Any],
        const_env: Mapping[str, int],
    ) -> None:
        self.fn = fn
        self.func_ast = func_ast
        self.env = env
        self.const_env = const_env
        self.entry = fn.__name__

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas: list[str] = []
        self._body: list[str] = []
        self._locals: dict[str, tuple[str, ScalarType]] = {}
        self._init_locals: set[str] = set()
        self._terminated = False
        self._loop_stack: list[tuple[str, str]] = []

        self.state_param: str | None = None
        self.state_layout: StateLayout | None = None
        self.input_params: list[tuple[str, ScalarType]] = []
        self.return_types: tuple[ScalarType, ...] = ()
        self.is_multi_out = False

    def _next_ssa(self, prefix: str = "t") -> str:
        # Prefix with '.' (illegal in Python identifiers) so generated names never collide with params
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
                f"unsigned ({b.dtype if a.dtype.signed else a.dtype}) operands in @kernel; "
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
        raise ValueError(f"Expected compile-time integer constant in @kernel, got {ast.dump(node)}")

    def _state_field_gep(self, field: StateField) -> str:
        assert self.state_param is not None
        p = self._next_ssa("stf")
        self._emit(f"  {p} = getelementptr inbounds i8, ptr %{self.state_param}, i32 {field.offset}")
        return p

    def _compile_state_array_gep(self, node: ast.Subscript) -> tuple[StateField, str]:
        """Resolve `st.arr[idx]` in @kernel (Locked D2=B: const or unsigned-type-range proven only)."""
        if not (
            self.state_param is not None
            and self.state_layout is not None
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == self.state_param
        ):
            raise ValueError(f"Unsupported subscript '{ast.unparse(node)}' in @kernel; only State array fields can be indexed")
        fname = node.value.attr
        if fname not in self.state_layout.field_map:
            raise ValueError(f"State '{self.state_layout.cls_name}' has no field '{fname}'")
        f = self.state_layout.field_map[fname]
        if not isinstance(f.dtype, ArrayType):
            raise ValueError(f"State field '{self.state_layout.cls_name}.{fname}' is scalar, not an Array")
        arr_ty = f.dtype
        idx_val = self._compile_expr(node.slice)
        if idx_val.const_int is not None:
            k = idx_val.const_int
            if not (0 <= k < arr_ty.length):
                raise ValueError(
                    f"RTLJ_ARR_CONST_OOB: Constant index {k} out of range [0, {arr_ty.length - 1}] "
                    f"for '{self.state_layout.cls_name}.{fname}'"
                )
            byte_off = f.offset + k * arr_ty.elem_stride
            p = self._next_ssa("agep")
            self._emit(f"  {p} = getelementptr inbounds i8, ptr %{self.state_param}, i64 {byte_off}")
            return f, p
        # Locked D2=B: allow only statically provably safe unsigned type range (max_value < N)
        if (not idx_val.dtype.signed) and idx_val.dtype.max_value < arr_ty.length:
            idx64 = self._coerce(idx_val, u64).ssa
            if arr_ty.elem_stride == 1:
                scaled = idx64
            else:
                scaled = self._next_ssa("ascl")
                self._emit(f"  {scaled} = mul i64 {idx64}, {arr_ty.elem_stride}")
            if f.offset == 0:
                byte_off_ssa = scaled
            else:
                byte_off_ssa = self._next_ssa("aoff")
                self._emit(f"  {byte_off_ssa} = add i64 {scaled}, {f.offset}")
            p = self._next_ssa("agep")
            self._emit(f"  {p} = getelementptr inbounds i8, ptr %{self.state_param}, i64 {byte_off_ssa}")
            return f, p
        raise ValueError(
            f"RTLJ_KERNEL_DYNAMIC_ARR_IDX: Dynamic array index of type {idx_val.dtype} on "
            f"'{self.state_layout.cls_name}.{fname}' (length {arr_ty.length}) cannot be proven in-bounds "
            "at compile time in @kernel; use a constant index, an unsigned index type with max_value < N, "
            "or move guarded dynamic indexing to @bfm / @sequencer."
        )

    def _compile_expr(self, node: ast.expr) -> _Val:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                v = int(node.value)
                return _Val(ssa=str(v), dtype=u1, const_int=v)
            if isinstance(node.value, int):
                ty = _infer_literal_type(node.value)
                return _Val(ssa=str(node.value), dtype=ty, const_int=node.value)
            raise ValueError(f"Unsupported constant {node.value!r} in @kernel; only int/bool allowed")

        if isinstance(node, ast.Name):
            if node.id in self._locals:
                if node.id not in self._init_locals:
                    raise ValueError(
                        f"Local variable '{node.id}' may be read before assignment in @kernel '{self.entry}'"
                    )
                ptr, dtype = self._locals[node.id]
                v = self._next_ssa("ld")
                self._emit(f"  {v} = load {dtype.llvm_type}, ptr {ptr}, align {dtype.align}")
                return _Val(ssa=v, dtype=dtype)
            if node.id in self.const_env:
                c = self.const_env[node.id]
                ty = _infer_literal_type(c)
                return _Val(ssa=str(c), dtype=ty, const_int=c)
            raise ValueError(f"Undefined variable '{node.id}' in @kernel '{self.entry}'")

        if isinstance(node, ast.Attribute):
            if (
                self.state_param is not None
                and self.state_layout is not None
                and isinstance(node.value, ast.Name)
                and node.value.id == self.state_param
            ):
                if node.attr not in self.state_layout.field_map:
                    raise ValueError(f"State '{self.state_layout.cls_name}' has no field '{node.attr}'")
                f = self.state_layout.field_map[node.attr]
                if isinstance(f.dtype, ArrayType):
                    raise ValueError(
                        f"Array field '{self.state_layout.cls_name}.{node.attr}' must be indexed with [idx]"
                    )
                p = self._state_field_gep(f)
                v = self._next_ssa("sld")
                self._emit(f"  {v} = load {f.dtype.llvm_type}, ptr {p}, align {f.dtype.align}")
                return _Val(ssa=v, dtype=f.dtype)
            raise ValueError(f"Unsupported attribute access '{ast.unparse(node)}' in @kernel")

        if isinstance(node, ast.Subscript):
            f, elem_ptr = self._compile_state_array_gep(node)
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
                    ty = _infer_literal_type(nv)
                    return _Val(ssa=str(nv), dtype=ty, const_int=nv)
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
            raise ValueError(f"Unsupported unary operator {type(node.op).__name__} in @kernel")

        if isinstance(node, ast.BinOp):
            lhs = self._compile_expr(node.left)
            rhs = self._compile_expr(node.right)
            if isinstance(node.op, ast.Div):
                raise ValueError("Floating-point division '/' is forbidden in @kernel; use integer '//'")
            if isinstance(node.op, ast.Pow):
                raise ValueError("Power operator '**' is forbidden in @kernel; use shifts or multiplies")

            if isinstance(node.op, (ast.LShift, ast.RShift)):
                out_ty = lhs.dtype
                lv = self._coerce(lhs, out_ty)
                op_name = "shl" if isinstance(node.op, ast.LShift) else ("ashr" if out_ty.signed else "lshr")
                if rhs.const_int is not None:
                    if not (0 <= rhs.const_int < out_ty.width):
                        raise ValueError(
                            f"Constant shift amount {rhs.const_int} out of range [0, {out_ty.width - 1}] for {out_ty}"
                        )
                    rv = self._coerce(rhs, out_ty)
                    res = self._next_ssa("sh")
                    self._emit(f"  {res} = {op_name} {out_ty.llvm_type} {lv.ssa}, {rv.ssa}")
                    return _Val(ssa=res, dtype=out_ty)
                # Guard dynamic shift amounts against LLVM poison and premature truncation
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
                raise ValueError(f"Unsupported binary operator {type(node.op).__name__} in @kernel")
            if llvm_op in ("sdiv", "udiv", "srem", "urem"):
                # Guard against LLVM UB: division/remainder by 0 and signed INT_MIN / -1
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
                    raise ValueError(f"Unsupported comparison operator {type(op).__name__} in @kernel")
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

            # Record positions to insert slot stores once common type is known
            self._emit(f"{then_lbl}:")
            tval = self._compile_expr(node.body)
            then_end_idx = len(self._body)

            self._emit(f"{else_lbl}:")
            fval = self._compile_expr(node.orelse)
            else_end_idx = len(self._body)

            cty = self._common_type(tval, fval)
            slot = self._next_ssa("ternslot")
            self._allocas.append(f"  {slot} = alloca {cty.llvm_type}, align {cty.align}")

            # Insert coercions & stores at the end of each branch cleanly
            extra_f: list[str] = []
            saved = self._body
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
                target_ty = _BUILTIN_SCALARS[node.func.id]
                return self._coerce(arg_val, target_ty)
            raise ValueError(
                f"Arbitrary function call '{ast.unparse(node)}' is forbidden in @kernel; "
                "only fixed-width casts u1/u8/u16/u32/u64/i8/i16/i32/i64/bool are allowed"
            )

        raise ValueError(f"Unsupported expression '{ast.unparse(node)}' ({type(node).__name__}) in @kernel")

    def _store_target(self, target: ast.AST, val: _Val, explicit_type: ScalarType | None = None) -> None:
        if isinstance(target, ast.Name):
            if target.id == self.state_param:
                raise ValueError(f"Cannot reassign state parameter '{target.id}' in @kernel")
            if target.id in self._locals:
                ptr, dtype = self._locals[target.id]
                if explicit_type is not None and explicit_type != dtype:
                    raise ValueError(f"Cannot redeclare local '{target.id}' from {dtype} to {explicit_type}")
                if val.const_int is None and val.dtype.width > dtype.width:
                    raise ValueError(
                        f"Implicit narrowing of local '{target.id}' from {val.dtype} to {dtype}; "
                        f"annotate '{target.id}' explicitly or wrap RHS with {dtype}(...)."
                    )
            else:
                dtype = explicit_type if explicit_type is not None else val.dtype
                ptr = self._declare_local(target.id, dtype)
            cv = self._coerce(val, dtype)
            self._emit(f"  store {dtype.llvm_type} {cv.ssa}, ptr {ptr}, align {dtype.align}")
            self._init_locals.add(target.id)
            return
        if isinstance(target, ast.Attribute):
            if (
                self.state_param is not None
                and self.state_layout is not None
                and isinstance(target.value, ast.Name)
                and target.value.id == self.state_param
            ):
                if target.attr not in self.state_layout.field_map:
                    raise ValueError(f"State '{self.state_layout.cls_name}' has no field '{target.attr}'")
                f = self.state_layout.field_map[target.attr]
                if isinstance(f.dtype, ArrayType):
                    raise ValueError(
                        f"Cannot assign whole array '{self.state_layout.cls_name}.{target.attr}'; assign elements via [idx]"
                    )
                p = self._state_field_gep(f)
                cv = self._coerce(val, f.dtype)
                self._emit(f"  store {f.dtype.llvm_type} {cv.ssa}, ptr {p}, align {f.dtype.align}")
                return
        if isinstance(target, ast.Subscript):
            f, elem_ptr = self._compile_state_array_gep(target)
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
        raise ValueError(f"Unsupported assignment target '{ast.unparse(target)}' in @kernel")

    def _compile_stmts(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if self._terminated:
                break
            self._compile_stmt(stmt)

    def _compile_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Pass):
            return

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            # Ignore docstrings
            return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("Chained assignments 'a = b = ...' are not supported in @kernel")
            val = self._compile_expr(stmt.value)
            self._store_target(stmt.targets[0], val)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                raise ValueError(f"Annotated variable '{ast.unparse(stmt.target)}' must have an initializer in @kernel")
            dtype = _resolve_type_expr(ast.unparse(stmt.annotation), self.env)
            if not isinstance(dtype, ScalarType):
                raise ValueError(f"Local variable annotation must be a scalar type, got {dtype!r}")
            val = self._compile_expr(stmt.value)
            self._store_target(stmt.target, val, explicit_type=dtype)
            return

        if isinstance(stmt, ast.AugAssign):
            load_target: ast.expr
            if isinstance(stmt.target, ast.Name):
                load_target = ast.Name(id=stmt.target.id, ctx=ast.Load())
            elif isinstance(stmt.target, ast.Attribute):
                load_target = ast.Attribute(value=stmt.target.value, attr=stmt.target.attr, ctx=ast.Load())
            elif isinstance(stmt.target, ast.Subscript):
                load_target = ast.Subscript(value=stmt.target.value, slice=stmt.target.slice, ctx=ast.Load())
            else:
                raise ValueError(f"Unsupported augmented assignment target '{ast.unparse(stmt.target)}'")
            val = self._compile_expr(ast.BinOp(left=load_target, op=stmt.op, right=stmt.value))
            self._store_target(stmt.target, val)
            return

        if isinstance(stmt, ast.If):
            cond = self._to_i1(self._compile_expr(stmt.test))
            then_lbl = self._next_label("if_then")
            else_lbl = self._next_label("if_else") if stmt.orelse else None
            merge_lbl = self._next_label("if_merge")

            false_target = else_lbl if else_lbl is not None else merge_lbl
            self._emit(f"  br i1 {cond.ssa}, label %{then_lbl}, label %{false_target}")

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
                raise ValueError("for...else is not supported in @kernel")
            if not isinstance(stmt.target, ast.Name):
                raise ValueError("for-loop target must be a simple variable name in @kernel")
            if stmt.target.id == self.state_param:
                raise ValueError(f"for-loop target cannot shadow state parameter '{stmt.target.id}'")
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
                raise ValueError("@kernel for-loops only support statically bounded 'range(start, stop, step)'")

            rargs = [self._eval_const_int(a) for a in stmt.iter.args]
            if len(rargs) == 1:
                start, stop, step = 0, rargs[0], 1
            elif len(rargs) == 2:
                start, stop, step = rargs[0], rargs[1], 1
            else:
                start, stop, step = rargs[0], rargs[1], rargs[2]
            if step == 0:
                raise ValueError("range() step cannot be 0 in @kernel")
            for bnd in (start, stop, step):
                if not i32.fits(bnd):
                    raise ValueError(f"range() bound {bnd} out of i32 range in @kernel")

            # Use a dedicated hidden i64 induction variable so i32 step addition can NEVER wrap into an infinite loop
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
                raise ValueError("'break' outside loop in @kernel")
            self._emit(f"  br label %{self._loop_stack[-1][1]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Continue):
            if not self._loop_stack:
                raise ValueError("'continue' outside loop in @kernel")
            self._emit(f"  br label %{self._loop_stack[-1][0]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                raise ValueError("@kernel function must return a value")
            if not self.is_multi_out:
                val = self._coerce(self._compile_expr(stmt.value), self.return_types[0])
                self._emit(f"  ret {self.return_types[0].llvm_type} {val.ssa}")
            else:
                if not isinstance(stmt.value, ast.Tuple) or len(stmt.value.elts) != len(self.return_types):
                    raise ValueError(
                        f"Multi-output @kernel '{self.entry}' must return a {len(self.return_types)}-tuple"
                    )
                for oi, (elt, rty) in enumerate(zip(stmt.value.elts, self.return_types)):
                    val = self._coerce(self._compile_expr(elt), rty)
                    self._emit(f"  store {rty.llvm_type} {val.ssa}, ptr %out_{oi}, align {rty.align}")
                self._emit("  ret void")
            self._terminated = True
            return

        raise ValueError(f"Unsupported statement '{type(stmt).__name__}' in @kernel '{self.entry}'")

    def compile(self) -> tuple[str, str | None, int, tuple[str, ...], tuple[ScalarType, ...]]:
        args = self.func_ast.args
        if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults:
            raise ValueError(f"@kernel '{self.entry}' only supports plain positional parameters without defaults")

        sig_ann = getattr(self.fn, "__annotations__", {})
        if "return" not in sig_ann:
            raise ValueError(f"@kernel '{self.entry}' requires an explicit return type annotation")
        ret_resolved = _resolve_type_expr(sig_ann["return"], self.env)
        if isinstance(ret_resolved, ScalarType):
            self.return_types = (ret_resolved,)
            self.is_multi_out = False
        elif isinstance(ret_resolved, tuple):
            self.return_types = ret_resolved
            self.is_multi_out = len(ret_resolved) > 1
            if not self.is_multi_out:
                self.return_types = (ret_resolved[0],)
        else:
            raise ValueError(f"Unsupported return type {ret_resolved!r} in @kernel '{self.entry}'")

        for idx, arg in enumerate(args.args):
            if arg.arg not in sig_ann:
                raise ValueError(f"@kernel '{self.entry}' parameter '{arg.arg}' requires a type annotation")
            if self.is_multi_out and _OUT_PARAM_RE.match(arg.arg):
                raise ValueError(
                    f"Parameter '{arg.arg}' in multi-output @kernel '{self.entry}' collides with reserved output name"
                )
            resolved = _resolve_type_expr(sig_ann[arg.arg], self.env)
            if isinstance(resolved, type) and issubclass(resolved, State):
                if idx != 0:
                    raise ValueError(f"State parameter '{arg.arg}' must be the first parameter of @kernel")
                self.state_param = arg.arg
                self.state_layout = _layout_state(resolved, self.env)
            elif isinstance(resolved, ScalarType):
                self.input_params.append((arg.arg, resolved))
            else:
                raise ValueError(f"Unsupported parameter type {resolved!r} for '{arg.arg}' in @kernel")

        # Store input params into entry allocas so they can be read/reassigned cleanly
        for pname, pty in self.input_params:
            ptr = self._declare_local(pname, pty)
            self._emit(f"  store {pty.llvm_type} %{pname}, ptr {ptr}, align {pty.align}")
            self._init_locals.add(pname)

        self._compile_stmts(self.func_ast.body)
        if not self._terminated:
            raise ValueError(f"Not all control paths in @kernel '{self.entry}' return a value")

        # Assemble LLVM IR module text ('.entry:' avoids collision with any parameter named 'entry')
        ir_lines: list[str] = []
        reset_entry: str | None = None
        state_bytes = 0
        if self.state_layout is not None:
            reset_entry = f"{self.entry}_reset"
            state_bytes = self.state_layout.state_bytes
            ir_lines.append("declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1 immarg)")
            const_globals: list[str] = []
            needs_memcpy = False
            reset_body: list[str] = [
                f"  call void @llvm.memset.p0.i32(ptr align 8 %state, i8 0, i32 {state_bytes}, i1 false)"
            ]
            for fi, f in enumerate(self.state_layout.fields):
                if isinstance(f.dtype, ArrayType):
                    if isinstance(f.default, tuple):
                        needs_memcpy = True
                        elem_ir_ty = "i8" if f.dtype.elem.width == 1 else f.dtype.elem.llvm_type
                        vals_s = ", ".join(f"{elem_ir_ty} {v}" for v in f.default)
                        gname = f"@.{self.entry}_arr_init_{fi}"
                        const_globals.append(
                            f"{gname} = private unnamed_addr constant [{f.dtype.length} x {elem_ir_ty}] [{vals_s}], align {f.dtype.align}"
                        )
                        reset_body.append(f"  %.rp{fi} = getelementptr inbounds i8, ptr %state, i32 {f.offset}")
                        reset_body.append(
                            f"  call void @llvm.memcpy.p0.p0.i32(ptr align {f.dtype.align} %.rp{fi}, "
                            f"ptr align {f.dtype.align} {gname}, i32 {f.dtype.storage_bytes}, i1 false)"
                        )
                else:
                    if f.default != 0:
                        reset_body.append(f"  %.rp{fi} = getelementptr inbounds i8, ptr %state, i32 {f.offset}")
                        reset_body.append(f"  store {f.dtype.llvm_type} {f.default}, ptr %.rp{fi}, align {f.dtype.align}")
            if needs_memcpy:
                ir_lines.append(
                    "declare void @llvm.memcpy.p0.p0.i32(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i32, i1 immarg)"
                )
            ir_lines.extend(const_globals)
            ir_lines.append("")
            ir_lines.append(f"define void @{reset_entry}(ptr %state) {{")
            ir_lines.append(".entry:")
            ir_lines.extend(reset_body)
            ir_lines.append("  ret void")
            ir_lines.append("}")
            ir_lines.append("")

        sig_params: list[str] = []
        if self.state_param is not None:
            sig_params.append(f"ptr %{self.state_param}")
        for pname, pty in self.input_params:
            sig_params.append(f"{pty.llvm_type} %{pname}")
        if self.is_multi_out:
            for oi in range(len(self.return_types)):
                sig_params.append(f"ptr %out_{oi}")
            ret_ir = "void"
        else:
            ret_ir = self.return_types[0].llvm_type

        ir_lines.append(f"define {ret_ir} @{self.entry}({', '.join(sig_params)}) {{")
        ir_lines.append(".entry:")
        ir_lines.extend(self._allocas)
        ir_lines.extend(self._body)
        ir_lines.append("}")

        return (
            "\n".join(ir_lines),
            reset_entry,
            state_bytes,
            tuple(p for p, _ in self.input_params),
            self.return_types,
        )


@dataclass(frozen=True)
class KernelRef:
    """Compiled Python @kernel reference model ready to bind into Bench.compare() or RefModel."""

    entry: str
    llvm_ir: str
    reset_entry: str | None
    state_bytes: int
    input_names: tuple[str, ...]
    return_types: tuple[ScalarType, ...]
    py_func: Callable[..., Any]

    def to_ref_model(
        self,
        *,
        inputs: Mapping[str, str] | None = None,
        outputs: Mapping[str, str] | str | None = None,
        step_on: str | Expr | None = None,
    ) -> RefModel:
        if inputs is None:
            in_map = {n: n for n in self.input_names}
        else:
            in_map = dict(inputs)
            if set(in_map.keys()) != set(self.input_names):
                raise ValueError(
                    f"KernelRef '{self.entry}' inputs keys {sorted(in_map.keys())} "
                    f"do not match parameters {list(self.input_names)}"
                )
        if outputs is None:
            raise ValueError(f"KernelRef '{self.entry}' requires 'outputs' port mapping (e.g. outputs='out_port')")
        if isinstance(outputs, str):
            if len(self.return_types) != 1:
                raise ValueError(
                    f"Multi-output @kernel '{self.entry}' requires a dict mapping {len(self.return_types)} outputs"
                )
            out_map = {"return": outputs}
        else:
            out_map = dict(outputs)
            if len(self.return_types) > 1:
                expected_keys = {f"out_{i}" for i in range(len(self.return_types))}
                if set(out_map.keys()) != expected_keys:
                    raise ValueError(
                        f"Multi-output @kernel '{self.entry}' outputs keys must be {sorted(expected_keys)}, "
                        f"got {sorted(out_map.keys())}"
                    )
            elif len(out_map) != 1:
                raise ValueError(f"Single-output @kernel '{self.entry}' expects exactly 1 output mapping")
        return RefModel(
            llvm_ir=self.llvm_ir,
            entry=self.entry,
            reset_entry=self.reset_entry,
            state_bytes=self.state_bytes,
            step_on=step_on,
            inputs=in_map,
            outputs=out_map,
        )


def kernel(fn: Callable[..., Any]) -> KernelRef:
    """Compile a restricted typed Python function into a bare-metal NVPTX64 LLVM IR KernelRef."""
    if not inspect.isfunction(fn):
        raise TypeError("@kernel can only decorate a Python function")

    src = textwrap.dedent(inspect.getsource(fn))
    mod = ast.parse(src)
    func_nodes = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(func_nodes) != 1:
        raise ValueError(f"@kernel could not locate single function definition for '{fn.__name__}'")
    func_ast = func_nodes[0]

    # Collect type & read-only integer constant environment from globals, closure, and defining frame
    env: dict[str, Any] = {}
    env.update(_BUILTIN_SCALARS)
    env.update(fn.__globals__)
    if fn.__closure__:
        for free_name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            try:
                env[free_name] = cell.cell_contents
            except ValueError:
                pass
    frame = inspect.currentframe()
    if frame is not None and frame.f_back is not None:
        env.update(frame.f_back.f_locals)

    const_env: dict[str, int] = {}
    for k, v in env.items():
        if isinstance(v, int) and not isinstance(v, bool):
            const_env[k] = v

    compiler = _KernelCompiler(fn=fn, func_ast=func_ast, env=env, const_env=const_env)
    llvm_ir, reset_entry, state_bytes, input_names, return_types = compiler.compile()
    return KernelRef(
        entry=fn.__name__,
        llvm_ir=llvm_ir,
        reset_entry=reset_entry,
        state_bytes=state_bytes,
        input_names=input_names,
        return_types=return_types,
        py_func=fn,
    )
