"""Lightweight Python @ref_model AST-to-bare-metal-LLVM-IR frontend for RTLJet RefModel.

Note on integer semantics:
- All values are fixed-width two's-complement integers (`u1`..`u64`, `i8`..`i64`).
- Signed `//` and `%` follow C / LLVM truncating-toward-zero semantics (`sdiv` / `srem`).
- Implicit mixing of signed and unsigned operands is rejected (`RTLJ_TYPE_MIXED_SIGN`).
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import re
import textwrap
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from rtljet.verify._ast_codegen import (
    _BUILTIN_SCALARS,
    DEFAULT_CPU_MAX_ARRAY_LEN,
    DEFAULT_GPU_MAX_ARRAY_LEN,
    Array,
    ArrayType,
    ScalarType,
    State,
    StateField,
    StateLayout,
    _const_val,
    _infer_literal_type,
    _layout_state,
    _resolve_scalar,
    _resolve_type_expr,
    _ScalarIrBuilderMixin,
    _Val,
    i8,
    i16,
    i32,
    i64,
    u1,
    u8,
    u16,
    u32,
    u64,
)
from rtljet.verify.expr import Expr
from rtljet.verify.ir import RefModel

__all__ = [
    "DEFAULT_CPU_MAX_ARRAY_LEN",
    "DEFAULT_GPU_MAX_ARRAY_LEN",
    "Array",
    "ArrayType",
    "KernelRef",
    "ScalarType",
    "State",
    "StateField",
    "StateLayout",
    "i8",
    "i16",
    "CombRef",
    "KernelRef",
    "comb",
    "i32",
    "i64",
    "ref_model",
    "u1",
    "u8",
    "u16",
    "u32",
    "u64",
    # Internal re-exports used across rtljet.verify
    "_BUILTIN_SCALARS",
    "_Val",
    "_infer_literal_type",
    "_layout_state",
    "_resolve_scalar",
    "_resolve_type_expr",
    "emit_comb_call",
    "resolve_comb_ref",
]

_OUT_PARAM_RE = re.compile(r"^out_\d+$")
_MAX_COMB_DEPTH = 16


@dataclass(frozen=True)
class CombRef:
    """Compiled pure combinational Python `@comb` helper function (0-cycle, stateless)."""

    name: str
    symbol: str
    param_names: tuple[str, ...]
    param_types: tuple[ScalarType, ...]
    return_type: ScalarType
    llvm_def: str
    deps: tuple[CombRef, ...]
    depth: int
    py_func: Callable[..., Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(
            f"@comb '{self.name}' is a compiled RTLJet combinational function; "
            "call it inside @ref_model, @bfm, @sequencer, @seq_task, or another @comb."
        )


def resolve_comb_ref(func_node: ast.expr, env: Mapping[str, Any]) -> CombRef | None:
    """Resolve an AST call target (`fn` or `mod.fn`) to a compiled `CombRef`, if present."""
    if isinstance(func_node, ast.Name):
        obj = env.get(func_node.id)
        return obj if isinstance(obj, CombRef) else None
    if isinstance(func_node, ast.Attribute):
        chain: list[str] = []
        cur: ast.expr = func_node
        while isinstance(cur, ast.Attribute):
            chain.append(cur.attr)
            cur = cur.value
        if not isinstance(cur, ast.Name):
            return None
        obj = env.get(cur.id)
        for attr in reversed(chain):
            if obj is None:
                return None
            obj = getattr(obj, attr, None)
        return obj if isinstance(obj, CombRef) else None
    return None


def emit_comb_call(
    emitter: Any,
    comb_ref: CombRef,
    call_node: ast.Call,
    used_combs: dict[str, CombRef],
) -> _Val:
    """Type-check arguments, register transitive deps, and emit an LLVM call to a `@comb` helper."""
    if call_node.keywords:
        raise ValueError(
            f"@comb '{comb_ref.name}' does not support keyword arguments in {emitter._diag_context}"
        )
    if len(call_node.args) != len(comb_ref.param_types):
        raise ValueError(
            f"@comb '{comb_ref.name}' expects {len(comb_ref.param_types)} argument(s), "
            f"got {len(call_node.args)} in {emitter._diag_context}"
        )
    ir_args: list[str] = []
    for idx, (arg_node, exp_ty) in enumerate(zip(call_node.args, comb_ref.param_types)):
        raw_val = emitter._compile_expr(arg_node)
        if raw_val.const_int is None and raw_val.dtype.signed != exp_ty.signed and raw_val.dtype != u1 and exp_ty != u1:
            raise ValueError(
                f"RTLJ_TYPE_MIXED_SIGN: argument {idx} ('{comb_ref.param_names[idx]}') to @comb '{comb_ref.name}' "
                f"has type {raw_val.dtype}, expected {exp_ty} in {emitter._diag_context}; cast explicitly."
            )
        if raw_val.const_int is None and raw_val.dtype.width > exp_ty.width:
            raise ValueError(
                f"Implicit narrowing of argument {idx} ('{comb_ref.param_names[idx]}') from {raw_val.dtype} "
                f"to {exp_ty} calling @comb '{comb_ref.name}' in {emitter._diag_context}; cast with {exp_ty}(...)."
            )
        coerced = emitter._coerce(raw_val, exp_ty)
        ir_args.append(f"{exp_ty.llvm_type} {coerced.ssa}")

    for dep in comb_ref.deps:
        used_combs.setdefault(dep.symbol, dep)
    used_combs.setdefault(comb_ref.symbol, comb_ref)

    res_reg = emitter._next_ssa("comb")
    emitter._emit(f"{res_reg} = call {comb_ref.return_type.llvm_type} @{comb_ref.symbol}({', '.join(ir_args)})")
    return _Val(ssa=res_reg, dtype=comb_ref.return_type)


class _KernelCompiler(_ScalarIrBuilderMixin):
    def __init__(
        self,
        fn: Callable[..., Any],
        func_ast: ast.FunctionDef,
        env: Mapping[str, Any],
        const_env: Mapping[str, int],
        *,
        is_comb: bool = False,
        comb_symbol: str | None = None,
    ) -> None:
        self.fn = fn
        self.func_ast = func_ast
        self.env = env
        self.const_env = const_env
        self.entry = fn.__name__
        self.is_comb = is_comb
        self.comb_symbol = comb_symbol
        self._diag_context = f"@comb '{self.entry}'" if is_comb else f"@ref_model '{self.entry}'"

        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas: list[str] = []
        self._body: list[str] = []
        self._locals: dict[str, tuple[str, ScalarType]] = {}
        self._init_locals: set[str] = set()
        self._terminated = False
        self._loop_stack: list[tuple[str, str]] = []
        self._used_combs: dict[str, CombRef] = {}
        self._max_called_comb_depth = 0

        self.state_param: str | None = None
        self.state_layout: StateLayout | None = None
        self.input_params: list[tuple[str, ScalarType]] = []
        self.return_types: tuple[ScalarType, ...] = ()
        self.is_multi_out = False

    def _declare_local(self, name: str, dtype: ScalarType) -> str:
        if name in self._locals:
            return self._locals[name][0]
        ptr = f"%.loc.{name}"
        self._allocas.append(f"  {ptr} = alloca {dtype.slot_llvm_type}, align {dtype.align}")
        self._locals[name] = (ptr, dtype)
        return ptr

    def _state_field_gep(self, field: StateField) -> str:
        assert self.state_param is not None
        p = self._next_ssa("stf")
        self._emit(f"  {p} = getelementptr inbounds i8, ptr %{self.state_param}, i64 {field.offset}")
        return p

    def _compile_state_array_gep(self, node: ast.Subscript) -> tuple[StateField, str]:
        """Resolve `st.arr[idx]` in @ref_model (const or Known-Bits statically proven in-bounds only)."""
        if not (
            self.state_param is not None
            and self.state_layout is not None
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == self.state_param
        ):
            raise ValueError(
                f"Unsupported subscript '{ast.unparse(node)}' in @ref_model; only State array fields can be indexed"
            )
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

        upper = idx_val.proven_nonneg_upper
        if upper is not None and upper < arr_ty.length:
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
            "at compile time in @ref_model; use a constant index, a bitmask / unsigned type with upper bound < N, "
            "or move guarded dynamic indexing to @bfm / @sequencer."
        )

    def _compile_expr(self, node: ast.expr) -> _Val:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                v = int(node.value)
                return _Val(ssa=str(v), dtype=u1, const_int=v, max_bound=v)
            if isinstance(node.value, int):
                return _const_val(node.value)
            raise ValueError(f"Unsupported constant {node.value!r} in @ref_model; only int/bool allowed")

        if isinstance(node, ast.Name):
            if node.id in self._locals:
                if node.id not in self._init_locals:
                    raise ValueError(
                        f"Local variable '{node.id}' may be read before assignment in @ref_model '{self.entry}'"
                    )
                ptr, dtype = self._locals[node.id]
                return self._emit_mem_load(dtype, ptr, prefix="ld")
            if node.id in self.const_env:
                return _const_val(self.const_env[node.id])
            raise ValueError(f"Undefined variable '{node.id}' in @ref_model '{self.entry}'")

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
                return self._emit_mem_load(f.dtype, self._state_field_gep(f), prefix="sld")
            raise ValueError(f"Unsupported attribute access '{ast.unparse(node)}' in @ref_model")

        if isinstance(node, ast.Subscript):
            f, elem_ptr = self._compile_state_array_gep(node)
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
            if self.is_comb and isinstance(node.func, ast.Name) and node.func.id == self.entry:
                raise ValueError(f"Recursion is forbidden in @comb '{self.entry}'")
            comb_ref = resolve_comb_ref(node.func, self.env)
            if comb_ref is not None:
                if self.is_comb and comb_ref.depth + 1 > _MAX_COMB_DEPTH:
                    raise ValueError(
                        f"@comb '{self.entry}' exceeds maximum nesting depth ({_MAX_COMB_DEPTH})"
                    )
                self._max_called_comb_depth = max(self._max_called_comb_depth, comb_ref.depth + 1)
                return emit_comb_call(self, comb_ref, node, self._used_combs)
            raise ValueError(
                f"Arbitrary function call '{ast.unparse(node)}' is forbidden in {self._diag_context}; "
                "only fixed-width casts u1..u64/i8..i64/bool and @comb helpers are allowed"
            )

        raise ValueError(f"Unsupported expression '{ast.unparse(node)}' ({type(node).__name__}) in @ref_model")

    def _store_target(self, target: ast.AST, val: _Val, explicit_type: ScalarType | None = None) -> None:
        if isinstance(target, ast.Name):
            if target.id == self.state_param:
                raise ValueError(f"Cannot reassign state parameter '{target.id}' in @ref_model")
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
                if val.const_int is None and val.dtype.width > dtype.width:
                    raise ValueError(
                        f"Implicit narrowing of local '{target.id}' from {val.dtype} to {dtype}; "
                        f"wrap RHS with {dtype}(...)."
                    )
                ptr = self._declare_local(target.id, dtype)
            self._emit_mem_store(dtype, ptr, val, prefix="lst")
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
                self._emit_mem_store(f.dtype, self._state_field_gep(f), val, prefix="sst")
                return
        if isinstance(target, ast.Subscript):
            f, elem_ptr = self._compile_state_array_gep(target)
            assert isinstance(f.dtype, ArrayType)
            self._emit_mem_store(f.dtype.elem, elem_ptr, val, prefix="ast")
            return
        raise ValueError(f"Unsupported assignment target '{ast.unparse(target)}' in @ref_model")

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

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("Chained assignments 'a = b = ...' are not supported in @ref_model")
            val = self._compile_expr(stmt.value)
            self._store_target(stmt.targets[0], val)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                raise ValueError(f"Annotated variable '{ast.unparse(stmt.target)}' must have an initializer in @ref_model")
            dtype = _resolve_type_expr(ast.unparse(stmt.annotation), self.env)
            if not isinstance(dtype, ScalarType):
                raise ValueError(f"Local variable annotation must be a scalar type, got {dtype!r}")
            val = self._compile_expr(stmt.value)
            self._store_target(stmt.target, val, explicit_type=dtype)
            return

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Subscript):
                f, elem_ptr = self._compile_state_array_gep(stmt.target)
                assert isinstance(f.dtype, ArrayType)
                self._emit_subscript_augassign_with_gep(f.dtype.elem, elem_ptr, stmt.op, stmt.value)
                return
            if isinstance(stmt.target, ast.Name):
                load_target: ast.expr = ast.Name(id=stmt.target.id, ctx=ast.Load())
            elif isinstance(stmt.target, ast.Attribute):
                load_target = ast.Attribute(value=stmt.target.value, attr=stmt.target.attr, ctx=ast.Load())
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
                raise ValueError("for...else is not supported in @ref_model")
            if not isinstance(stmt.target, ast.Name):
                raise ValueError("for-loop target must be a simple variable name in @ref_model")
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
                raise ValueError("@ref_model for-loops only support statically bounded 'range(start, stop, step)'")

            rargs = [self._eval_const_int(a) for a in stmt.iter.args]
            if len(rargs) == 1:
                start, stop, step = 0, rargs[0], 1
            elif len(rargs) == 2:
                start, stop, step = rargs[0], rargs[1], 1
            else:
                start, stop, step = rargs[0], rargs[1], rargs[2]
            if step == 0:
                raise ValueError("range() step cannot be 0 in @ref_model")
            for bnd in (start, stop, step):
                if not i32.fits(bnd):
                    raise ValueError(f"range() bound {bnd} out of i32 range in @ref_model")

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
                raise ValueError("'break' outside loop in @ref_model")
            self._emit(f"  br label %{self._loop_stack[-1][1]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Continue):
            if not self._loop_stack:
                raise ValueError("'continue' outside loop in @ref_model")
            self._emit(f"  br label %{self._loop_stack[-1][0]}")
            self._terminated = True
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                raise ValueError("@ref_model function must return a value")
            if not self.is_multi_out:
                val = self._coerce(self._compile_expr(stmt.value), self.return_types[0])
                self._emit(f"  ret {self.return_types[0].llvm_type} {val.ssa}")
            else:
                if not isinstance(stmt.value, ast.Tuple) or len(stmt.value.elts) != len(self.return_types):
                    raise ValueError(
                        f"Multi-output @ref_model '{self.entry}' must return a {len(self.return_types)}-tuple"
                    )
                for oi, (elt, rty) in enumerate(zip(stmt.value.elts, self.return_types)):
                    val = self._coerce(self._compile_expr(elt), rty)
                    self._emit(f"  store {rty.llvm_type} {val.ssa}, ptr %out_{oi}, align {rty.align}")
                self._emit("  ret void")
            self._terminated = True
            return

        raise ValueError(f"Unsupported statement '{type(stmt).__name__}' in @ref_model '{self.entry}'")

    def compile(self) -> tuple[str, str | None, int, tuple[str, ...], tuple[ScalarType, ...]]:
        args = self.func_ast.args
        if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults:
            raise ValueError(f"@ref_model '{self.entry}' only supports plain positional parameters without defaults")

        sig_ann = getattr(self.fn, "__annotations__", {})
        if "return" not in sig_ann:
            raise ValueError(f"@ref_model '{self.entry}' requires an explicit return type annotation")
        ret_resolved = _resolve_type_expr(sig_ann["return"], self.env)
        if isinstance(ret_resolved, ScalarType):
            self.return_types = (ret_resolved,)
            self.is_multi_out = False
        elif isinstance(ret_resolved, tuple):
            if self.is_comb:
                raise ValueError(f"@comb '{self.entry}' must return a single fixed-width scalar type, not a tuple")
            self.return_types = ret_resolved
            self.is_multi_out = len(ret_resolved) > 1
            if not self.is_multi_out:
                self.return_types = (ret_resolved[0],)
        else:
            raise ValueError(f"Unsupported return type {ret_resolved!r} in {self._diag_context}")

        for idx, arg in enumerate(args.args):
            if arg.arg not in sig_ann:
                raise ValueError(f"{self._diag_context} parameter '{arg.arg}' requires a type annotation")
            if self.is_multi_out and _OUT_PARAM_RE.match(arg.arg):
                raise ValueError(
                    f"Parameter '{arg.arg}' in multi-output @ref_model '{self.entry}' collides with reserved output name"
                )
            resolved = _resolve_type_expr(sig_ann[arg.arg], self.env)
            if isinstance(resolved, type) and issubclass(resolved, State):
                if self.is_comb:
                    raise ValueError(
                        f"@comb '{self.entry}' must be stateless (cannot accept State parameter '{arg.arg}'); "
                        "use @ref_model or @bfm for stateful logic"
                    )
                if idx != 0:
                    raise ValueError(f"State parameter '{arg.arg}' must be the first parameter of @ref_model")
                self.state_param = arg.arg
                self.state_layout = _layout_state(resolved, self.env)
            elif isinstance(resolved, ScalarType):
                self.input_params.append((arg.arg, resolved))
            else:
                raise ValueError(f"Unsupported parameter type {resolved!r} for '{arg.arg}' in {self._diag_context}")

        # Store input params into entry allocas so they can be read/reassigned cleanly
        for pname, pty in self.input_params:
            ptr = self._declare_local(pname, pty)
            self._emit_mem_store(pty, ptr, _Val(ssa=f"%{pname}", dtype=pty), prefix="pst")
            self._init_locals.add(pname)

        self._compile_stmts(self.func_ast.body)
        if not self._terminated:
            raise ValueError(f"Not all control paths in @ref_model '{self.entry}' return a value")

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
                        elem_ir_ty = f.dtype.elem.slot_llvm_type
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
                elif f.default != 0:
                    reset_body.append(f"  %.rp{fi} = getelementptr inbounds i8, ptr %state, i32 {f.offset}")
                    reset_body.append(
                        f"  store {f.dtype.slot_llvm_type} {f.default}, ptr %.rp{fi}, align {f.dtype.align}"
                    )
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

        if not self.is_comb and self._used_combs:
            for c_ref in self._used_combs.values():
                ir_lines.append(c_ref.llvm_def)
                ir_lines.append("")

        if self.is_comb:
            sym = self.comb_symbol or f"__rtljet_comb_{self.entry}"
            ir_lines.append(f"define internal {ret_ir} @{sym}({', '.join(sig_params)}) alwaysinline {{")
        else:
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
    """Compiled Python @ref_model reference model ready to bind into Bench.compare() or RefModel."""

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
                    f"Multi-output @ref_model '{self.entry}' requires a dict mapping {len(self.return_types)} outputs"
                )
            out_map = {"return": outputs}
        else:
            out_map = dict(outputs)
            if len(self.return_types) > 1:
                expected_keys = {f"out_{i}" for i in range(len(self.return_types))}
                if set(out_map.keys()) != expected_keys:
                    raise ValueError(
                        f"Multi-output @ref_model '{self.entry}' outputs keys must be {sorted(expected_keys)}, "
                        f"got {sorted(out_map.keys())}"
                    )
            elif len(out_map) != 1:
                raise ValueError(f"Single-output @ref_model '{self.entry}' expects exactly 1 output mapping")
        return RefModel(
            llvm_ir=self.llvm_ir,
            entry=self.entry,
            reset_entry=self.reset_entry,
            state_bytes=self.state_bytes,
            step_on=step_on,
            inputs=in_map,
            outputs=out_map,
        )


def _collect_kernel_env(fn: Callable[..., Any]) -> tuple[dict[str, Any], dict[str, int]]:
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
    # Walk up past `_collect_kernel_env` and its decorator caller (`ref_model` / `comb`)
    if frame is not None and frame.f_back is not None and frame.f_back.f_back is not None:
        env.update(frame.f_back.f_back.f_locals)
    const_env = {k: v for k, v in env.items() if isinstance(v, int) and not isinstance(v, bool)}
    return env, const_env


def comb(fn: Callable[..., Any]) -> CombRef:
    """Compile a pure stateless Python function into a reusable 0-cycle `@comb` helper.

    Callable inside `@ref_model`, `@bfm` (`drive` and `step`), `@sequencer`, `@seq_task`,
    and other `@comb` helpers (inlined directly into GPU and Verilator CPU code).
    """
    if inspect.iscoroutinefunction(fn):
        raise TypeError("@comb cannot decorate an 'async def' function; use @seq_task for multi-cycle async tasks")
    if not inspect.isfunction(fn):
        raise TypeError("@comb can only decorate a Python function")

    src = textwrap.dedent(inspect.getsource(fn))
    mod = ast.parse(src)
    func_nodes = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(func_nodes) != 1:
        raise ValueError(f"@comb could not locate single function definition for '{fn.__name__}'")
    func_ast = func_nodes[0]

    env, const_env = _collect_kernel_env(fn)
    digest = hashlib.sha256(f"{fn.__module__}.{fn.__qualname__}:{src}".encode("utf-8")).hexdigest()[:12]
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", fn.__name__)
    symbol = f"__rtljet_comb_{safe_name}_{digest}"

    compiler = _KernelCompiler(fn, func_ast, env, const_env, is_comb=True, comb_symbol=symbol)
    llvm_def, _reset, _sbytes, input_names, return_types = compiler.compile()
    return CombRef(
        name=fn.__name__,
        symbol=symbol,
        param_names=input_names,
        param_types=tuple(ty for _, ty in compiler.input_params),
        return_type=return_types[0],
        llvm_def=llvm_def,
        deps=tuple(compiler._used_combs.values()),
        depth=compiler._max_called_comb_depth,
        py_func=fn,
    )


def ref_model(fn: Callable[..., Any]) -> KernelRef:
    """Compile a restricted typed Python function into a bare-metal NVPTX64 LLVM IR KernelRef."""
    if not inspect.isfunction(fn):
        raise TypeError("@ref_model can only decorate a Python function")

    src = textwrap.dedent(inspect.getsource(fn))
    mod = ast.parse(src)
    func_nodes = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if len(func_nodes) != 1:
        raise ValueError(f"@ref_model could not locate single function definition for '{fn.__name__}'")
    func_ast = func_nodes[0]

    env, const_env = _collect_kernel_env(fn)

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
