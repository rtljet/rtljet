"""Shared fixed-width type system, compile-time constant-if pruning, and scalar LLVM IR codegen mixin.

Used as the single source of truth by `@ref_model`, `@bfm`, and `@sequencer` frontends so integer
semantics, UB guards (division by zero, INT_MIN // -1, dynamic/constant shift bounds), Known-Bits
non-negative upper bounds, `IfExp`, `BoolOp`, `Compare`, and `AugAssign` behave identically across
all Python-to-LLVM verification frontends.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, get_args, get_origin

# =============================================================================
# Fixed-Width Scalar & Array Type System + State Struct Layout
# =============================================================================


@dataclass(frozen=True)
class ScalarType:
    """Fixed-width integer type marker for @ref_model / @bfm / @sequencer annotations and casts."""

    name: str
    width: int
    signed: bool = False

    @property
    def llvm_type(self) -> str:
        return f"i{self.width}"

    @property
    def slot_llvm_type(self) -> str:
        """Memory storage LLVM type (`i8` for `u1` so alloca and byte-addressed %ctx slots match)."""
        return "i8" if self.width == 1 else f"i{self.width}"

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
                "RTLJ_ARR_UNSUPPORTED_ELEM: Array element type must be one of u1/u8/u16/u32/u64/i8/i16/i32/i64, "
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
    """Base class for fixed-width @ref_model / @bfm / @sequencer state structs.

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
            raise ValueError(f"Unresolved type annotation '{tree.id}'")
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
        f"Unsupported type annotation {ann!r}; expected u1/u8/u16/u32/u64/i8/i16/i32/i64, bool, "
        "Array[T, N], tuple[...], or a State subclass"
    )


def _layout_state(
    state_cls: type[State],
    env: Mapping[str, Any],
    *,
    align_to: int = 8,
    start_offset: int = 0,
    max_array_len: int = DEFAULT_GPU_MAX_ARRAY_LEN,
    skip_arrays: bool = False,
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
            if skip_arrays:
                # Preserve metadata entry with sentinel offset=-1 so field lookup still recognizes Array fields
                fields.append(StateField(name=fname, dtype=dtype, default=default_val, offset=-1))
            else:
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


# =============================================================================
# Compile-Time Constant-If Pruning (shared by @bfm & @sequencer)
# =============================================================================


def _eval_const_if_atom(node: ast.expr, fold_env: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _eval_const_if_atom(node.operand, fold_env)
        return (-inner) if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_const_if_atom(node.operand, fold_env)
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
    """Collect local names assigned before a terminator (`return`/`break`/`continue`)."""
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


def _prune_const_ifs_fixedpoint(
    stmts: Sequence[ast.stmt], const_env: Mapping[str, int]
) -> list[ast.stmt]:
    """Run monotone fixed-point constant-`if` pruning excluding reachable locally-assigned names."""
    fold_env: dict[str, int] = {}
    while True:
        assigned, _ = _collect_lowered_assigned_names(stmts, fold_env)
        next_fold_env = {k: v for k, v in const_env.items() if k not in assigned}
        if next_fold_env == fold_env:
            break
        fold_env = next_fold_env
    return _prune_const_ifs(stmts, fold_env)


# =============================================================================
# SSA Value Representation (with Known-Bits Non-Negative Upper Bound)
# =============================================================================


@dataclass(frozen=True)
class _Val:
    ssa: str  # "%.t0" or integer literal string like "42"
    dtype: ScalarType
    const_int: int | None = None
    # Statically proven non-negative inclusive upper bound (0 <= value <= max_bound)
    max_bound: int | None = None

    @property
    def proven_nonneg_upper(self) -> int | None:
        if self.const_int is not None:
            return self.const_int if self.const_int >= 0 else None
        if self.max_bound is not None:
            return self.max_bound
        if not self.dtype.signed:
            return self.dtype.max_value
        return None


def _infer_literal_type(v: int) -> ScalarType:
    if 0 <= v <= 0xFFFFFFFF:
        return u32
    if -(1 << 31) <= v < 0:
        return i32
    if 0 <= v <= 0xFFFFFFFFFFFFFFFF:
        return u64
    if -(1 << 63) <= v < 0:
        return i64
    raise ValueError(f"Integer constant {v} exceeds 64-bit range")


def _const_val(v: int, dtype: ScalarType | None = None) -> _Val:
    dt = dtype if dtype is not None else _infer_literal_type(v)
    return _Val(ssa=str(v), dtype=dt, const_int=v, max_bound=v if v >= 0 else None)


# =============================================================================
# Shared Scalar LLVM IR Codegen Mixin
# =============================================================================


class _ScalarIrBuilderMixin:
    """Shared scalar expression, UB-guard, Known-Bits, and memory load/store LLVM IR builder."""

    _ssa_idx: int
    _lbl_idx: int
    _allocas: list[str]
    _body: list[str]
    const_env: Mapping[str, int]
    _diag_context: str

    def _next_ssa(self, prefix: str = "t") -> str:
        # Leading '.' is illegal in Python identifiers, preventing collisions with parameter names
        s = f"%.{prefix}_{self._ssa_idx}"
        self._ssa_idx += 1
        return s

    def _next_label(self, prefix: str) -> str:
        s = f".{prefix}_{self._lbl_idx}"
        self._lbl_idx += 1
        return s

    def _emit(self, line: str) -> None:
        self._body.append(line)

    def _coerce(self, val: _Val, target: ScalarType) -> _Val:
        if val.const_int is not None:
            masked = target(val.const_int)
            return _Val(
                ssa=str(masked),
                dtype=target,
                const_int=masked,
                max_bound=masked if masked >= 0 else None,
            )

        # Compute sound non-negative upper bound after cast
        src_u = val.proven_nonneg_upper
        if target.signed:
            if src_u is not None and src_u <= target.max_value:
                new_bound: int | None = src_u
            else:
                new_bound = None
        else:
            if src_u is not None and src_u <= target.max_value:
                new_bound = src_u
            else:
                new_bound = target.max_value

        if val.dtype.width == target.width:
            return _Val(ssa=val.ssa, dtype=target, max_bound=new_bound)
        res = self._next_ssa("cv")
        if val.dtype.width > target.width:
            self._emit(f"  {res} = trunc {val.dtype.llvm_type} {val.ssa} to {target.llvm_type}")
        else:
            op = "sext" if val.dtype.signed else "zext"
            self._emit(f"  {res} = {op} {val.dtype.llvm_type} {val.ssa} to {target.llvm_type}")
        return _Val(ssa=res, dtype=target, max_bound=new_bound)

    def _to_i1(self, val: _Val) -> _Val:
        if val.const_int is not None:
            b = 1 if val.const_int != 0 else 0
            return _Val(ssa=str(b), dtype=u1, const_int=b, max_bound=b)
        if val.dtype.width == 1:
            return _Val(ssa=val.ssa, dtype=u1, max_bound=1)
        res = self._next_ssa("cond")
        self._emit(f"  {res} = icmp ne {val.dtype.llvm_type} {val.ssa}, 0")
        return _Val(ssa=res, dtype=u1, max_bound=1)

    def _common_type(self, a: _Val, b: _Val) -> ScalarType:
        if a.const_int is not None and b.const_int is None and b.dtype.fits(a.const_int):
            return b.dtype
        if b.const_int is not None and a.const_int is None and a.dtype.fits(b.const_int):
            return a.dtype
        if a.dtype.signed != b.dtype.signed:
            raise ValueError(
                f"RTLJ_TYPE_MIXED_SIGN: Cannot implicitly mix signed ({a.dtype if a.dtype.signed else b.dtype}) "
                f"and unsigned ({b.dtype if a.dtype.signed else a.dtype}) operands in {self._diag_context}; "
                "use an explicit cast like i32(x) or u32(x)."
            )
        w = max(a.dtype.width, b.dtype.width)
        return ScalarType(f"{'i' if a.dtype.signed else 'u'}{w}", w, a.dtype.signed)

    def _eval_const_int(self, node: ast.AST, *, shadowed: set[str] | None = None) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval_const_int(node.operand, shadowed=shadowed)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._eval_const_int(node.operand, shadowed=shadowed)
        if isinstance(node, ast.Name) and node.id in self.const_env:
            if shadowed is None or node.id not in shadowed:
                return self.const_env[node.id]
        raise ValueError(
            f"Expected compile-time integer constant in {self._diag_context}, got {ast.unparse(node)}"
        )

    def _emit_mem_load(self, dtype: ScalarType, ptr: str, *, prefix: str = "ld", max_bound: int | None = None) -> _Val:
        """Load a scalar value from a byte-aligned memory slot (`i8` for `u1`)."""
        if dtype.width == 1:
            raw8 = self._next_ssa(f"{prefix}8")
            v = self._next_ssa(f"{prefix}1")
            self._emit(f"  {raw8} = load i8, ptr {ptr}, align 1")
            self._emit(f"  {v} = trunc i8 {raw8} to i1")
            return _Val(ssa=v, dtype=u1, max_bound=1 if max_bound is None else min(1, max_bound))
        v = self._next_ssa(prefix)
        self._emit(f"  {v} = load {dtype.llvm_type}, ptr {ptr}, align {dtype.align}")
        eff_bound = max_bound if max_bound is not None else (dtype.max_value if not dtype.signed else None)
        return _Val(ssa=v, dtype=dtype, max_bound=eff_bound)

    def _emit_mem_store(self, dtype: ScalarType, ptr: str, val: _Val, *, prefix: str = "st") -> _Val:
        """Coerce and store a scalar value into a byte-aligned memory slot (`i8` for `u1`)."""
        cv = self._coerce(val, dtype)
        if dtype.width == 1:
            ext8 = self._next_ssa(f"{prefix}8")
            self._emit(f"  {ext8} = zext i1 {cv.ssa} to i8")
            self._emit(f"  store i8 {ext8}, ptr {ptr}, align 1")
        else:
            self._emit(f"  store {dtype.llvm_type} {cv.ssa}, ptr {ptr}, align {dtype.align}")
        return cv

    # --- Shared Expression Emitters ---

    def _compile_expr(self, node: ast.expr) -> _Val:
        raise NotImplementedError

    def _emit_scalar_unary(self, op: ast.unaryop, operand: _Val) -> _Val:
        if isinstance(op, ast.UAdd):
            return operand
        if isinstance(op, ast.USub):
            if operand.const_int is not None:
                nv = -operand.const_int
                return _const_val(nv)
            res = self._next_ssa("neg")
            self._emit(f"  {res} = sub {operand.dtype.llvm_type} 0, {operand.ssa}")
            return _Val(ssa=res, dtype=operand.dtype)
        if isinstance(op, ast.Invert):
            res = self._next_ssa("inv")
            self._emit(f"  {res} = xor {operand.dtype.llvm_type} {operand.ssa}, -1")
            return _Val(ssa=res, dtype=operand.dtype)
        if isinstance(op, ast.Not):
            b = self._to_i1(operand)
            if b.const_int is not None:
                nv = 1 - b.const_int
                return _Val(ssa=str(nv), dtype=u1, const_int=nv, max_bound=nv)
            res = self._next_ssa("not")
            self._emit(f"  {res} = xor i1 {b.ssa}, 1")
            return _Val(ssa=res, dtype=u1, max_bound=1)
        raise ValueError(
            f"RTLJ_EXPR_UNSUPPORTED_OP: Unsupported unary operator {type(op).__name__} in {self._diag_context}"
        )

    def _emit_scalar_binop(self, op: ast.operator, lhs: _Val, rhs: _Val) -> _Val:
        if isinstance(op, ast.Div):
            raise ValueError(
                f"RTLJ_EXPR_UNSUPPORTED_OP: Floating-point division '/' is forbidden in {self._diag_context}; "
                "use integer '//'"
            )
        if isinstance(op, ast.Pow):
            raise ValueError(
                f"RTLJ_EXPR_UNSUPPORTED_OP: Power operator '**' is forbidden in {self._diag_context}; "
                "use shifts or multiplies"
            )

        if isinstance(op, (ast.LShift, ast.RShift)):
            out_ty = lhs.dtype
            lv = self._coerce(lhs, out_ty)
            op_name = "shl" if isinstance(op, ast.LShift) else ("ashr" if out_ty.signed else "lshr")
            if rhs.const_int is not None:
                if not (0 <= rhs.const_int < out_ty.width):
                    raise ValueError(
                        f"RTLJ_EXPR_SHIFT_OOB: Constant shift amount {rhs.const_int} out of range "
                        f"[0, {out_ty.width - 1}] for {out_ty} in {self._diag_context}"
                    )
                rv = self._coerce(rhs, out_ty)
                res = self._next_ssa("sh")
                self._emit(f"  {res} = {op_name} {out_ty.llvm_type} {lv.ssa}, {rv.ssa}")
                sh_bound: int | None = None
                if op_name == "lshr" and lv.proven_nonneg_upper is not None:
                    sh_bound = lv.proven_nonneg_upper >> rhs.const_int
                elif op_name == "shl" and lv.proven_nonneg_upper is not None:
                    shifted = lv.proven_nonneg_upper << rhs.const_int
                    if shifted <= out_ty.max_value:
                        sh_bound = shifted
                return _Val(ssa=res, dtype=out_ty, max_bound=sh_bound)

            # Guard dynamic shift amounts against LLVM poison and premature truncation
            chk_w = max(rhs.dtype.width, 32)
            chk_ty = ScalarType(f"u{chk_w}", chk_w, False)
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
            dyn_bound = lv.proven_nonneg_upper if op_name == "lshr" else None
            return _Val(ssa=res, dtype=out_ty, max_bound=dyn_bound)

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
        llvm_op = op_map.get(type(op))
        if llvm_op is None:
            raise ValueError(
                f"RTLJ_EXPR_UNSUPPORTED_OP: Unsupported binary operator {type(op).__name__} in {self._diag_context}"
            )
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
                return _Val(ssa=res, dtype=cty)
            rv_safe = self._next_ssa("rvsafe")
            self._emit(f"  {rv_safe} = select i1 {is_zero}, {cty.llvm_type} 1, {cty.llvm_type} {rv.ssa}")
            raw = self._next_ssa("divraw")
            self._emit(f"  {raw} = {llvm_op} {cty.llvm_type} {lv.ssa}, {rv_safe}")
            res = self._next_ssa("b")
            self._emit(f"  {res} = select i1 {is_zero}, {cty.llvm_type} 0, {cty.llvm_type} {raw}")
            div_bound: int | None = None
            if llvm_op == "urem" and rv.const_int is not None and rv.const_int > 0:
                div_bound = rv.const_int - 1
            elif llvm_op == "udiv" and lv.proven_nonneg_upper is not None and rv.const_int is not None and rv.const_int > 0:
                div_bound = lv.proven_nonneg_upper // rv.const_int
            return _Val(ssa=res, dtype=cty, max_bound=div_bound)

        res = self._next_ssa("b")
        self._emit(f"  {res} = {llvm_op} {cty.llvm_type} {lv.ssa}, {rv.ssa}")

        # Propagate non-negative Known-Bits upper bounds
        res_bound: int | None = None
        lu = lv.proven_nonneg_upper
        ru = rv.proven_nonneg_upper
        if llvm_op == "and":
            # In two's complement, ANDing with ANY non-negative operand clears the sign bit -> result in [0, bound]
            if lu is not None and ru is not None:
                res_bound = min(lu, ru)
            elif lu is not None:
                res_bound = lu
            elif ru is not None:
                res_bound = ru
        elif llvm_op == "add" and lu is not None and ru is not None:
            s = lu + ru
            if s <= cty.max_value:
                res_bound = s
        elif llvm_op == "mul" and lu is not None and ru is not None:
            p = lu * ru
            if p <= cty.max_value:
                res_bound = p
        elif llvm_op in ("or", "xor") and lu is not None and ru is not None:
            # Bitwise OR/XOR of two non-negative numbers cannot exceed (1 << max_bit_len) - 1
            max_u = max(lu, ru)
            mask_u = (1 << max_u.bit_length()) - 1 if max_u > 0 else 0
            if mask_u <= cty.max_value:
                res_bound = mask_u
        return _Val(ssa=res, dtype=cty, max_bound=res_bound)

    def _emit_scalar_compare(self, node: ast.Compare) -> _Val:
        cur_lhs = self._compile_expr(node.left)
        acc: _Val | None = None
        for op, comp_node in zip(node.ops, node.comparators):
            cur_rhs = self._compile_expr(comp_node)
            cty = self._common_type(cur_lhs, cur_rhs)
            lv = self._coerce(cur_lhs, cty)
            rv = self._coerce(cur_rhs, cty)
            pred_map: dict[type[ast.cmpop], str] = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "slt" if cty.signed else "ult",
                ast.LtE: "sle" if cty.signed else "ule",
                ast.Gt: "sgt" if cty.signed else "ugt",
                ast.GtE: "sge" if cty.signed else "uge",
            }
            pred = pred_map.get(type(op))
            if pred is None:
                raise ValueError(
                    f"RTLJ_EXPR_UNSUPPORTED_OP: Unsupported comparison operator {type(op).__name__} in {self._diag_context}"
                )
            c = self._next_ssa("cmp")
            self._emit(f"  {c} = icmp {pred} {cty.llvm_type} {lv.ssa}, {rv.ssa}")
            cv = _Val(ssa=c, dtype=u1, max_bound=1)
            if acc is None:
                acc = cv
            else:
                m = self._next_ssa("cand")
                self._emit(f"  {m} = and i1 {acc.ssa}, {cv.ssa}")
                acc = _Val(ssa=m, dtype=u1, max_bound=1)
            cur_lhs = cur_rhs
        assert acc is not None
        return acc

    def _emit_scalar_boolop(self, node: ast.BoolOp) -> _Val:
        is_and = isinstance(node.op, ast.And)
        slot = self._next_ssa("boolslot")
        self._allocas.append(f"  {slot} = alloca i8, align 1")
        done_lbl = self._next_label("bool_done")
        for idx, vnode in enumerate(node.values):
            bv = self._to_i1(self._compile_expr(vnode))
            self._emit_mem_store(u1, slot, bv, prefix="bst")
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
        return self._emit_mem_load(u1, slot, prefix="bool")

    def _emit_scalar_ifexp(self, node: ast.IfExp) -> _Val:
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
        self._allocas.append(f"  {slot} = alloca {cty.slot_llvm_type}, align {cty.align}")

        saved = self._body
        extra_f: list[str] = []
        self._body = extra_f
        fv = self._emit_mem_store(cty, slot, fval, prefix="tfst")
        self._emit(f"  br label %{merge_lbl}")

        extra_t: list[str] = []
        self._body = extra_t
        tv = self._emit_mem_store(cty, slot, tval, prefix="ttst")
        self._emit(f"  br label %{merge_lbl}")

        self._body = (
            saved[:then_end_idx]
            + extra_t
            + saved[then_end_idx:else_end_idx]
            + extra_f
            + saved[else_end_idx:]
        )
        self._emit(f"{merge_lbl}:")
        tu = tv.proven_nonneg_upper
        fu = fv.proven_nonneg_upper
        merged_bound = max(tu, fu) if (tu is not None and fu is not None) else None
        return self._emit_mem_load(cty, slot, prefix="sel", max_bound=merged_bound)

    def _emit_scalar_cast(self, func_name: str, call: ast.Call) -> _Val:
        if len(call.args) != 1 or call.keywords:
            raise ValueError(
                f"Cast '{func_name}(x)' requires exactly 1 positional argument in {self._diag_context}"
            )
        arg_val = self._compile_expr(call.args[0])
        if func_name == "bool":
            return self._to_i1(arg_val)
        return self._coerce(arg_val, _BUILTIN_SCALARS[func_name])

    def _emit_subscript_augassign_with_gep(
        self,
        elem_ty: ScalarType,
        elem_ptr: str,
        op: ast.operator,
        rhs_node: ast.expr,
    ) -> None:
        """Execute `arr[idx] <op>= rhs` evaluating index ONCE without temporary alloca."""
        lhs_v = self._emit_mem_load(elem_ty, elem_ptr, prefix="ald")
        rhs_v = self._compile_expr(rhs_node)
        res_v = self._emit_scalar_binop(op, lhs_v, rhs_v)
        self._emit_mem_store(elem_ty, elem_ptr, res_v, prefix="ast")
