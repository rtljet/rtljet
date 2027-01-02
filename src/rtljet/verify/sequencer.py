"""Restricted stackless coroutine @sequencer and compile-time @seq_task inliner.

Lowers bounded Python `async def` control sequences into the exact same 3-entry zero-heap bare-metal
Actor ABI (`init` / 2-arg void `drive` / 3-arg i32 `step` with `switch(pc)`) as `@bfm`.
"""

from __future__ import annotations

import ast
import copy
import inspect
import textwrap
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from rtljet.frontend.filelist import validate_cpp_identifier
from rtljet.verify._actor_emitter import (
    ACTOR_CTX_ALIGN,
    ACTOR_FAULT_BAD_STATE,
    ACTOR_FAULT_OOB,
    ACTOR_FAULT_TIMEOUT,
    ACTOR_RC_DONE,
    ACTOR_RC_OK,
    ACTOR_STATUS_DONE,
    ACTOR_STATUS_FAULT,
    ACTOR_STATUS_RUNNING,
    ACTOR_STATUS_WAIT_TICKS,
    ACTOR_STATUS_WAIT_UNTIL,
    ACTOR_STD_HEADER_BYTES,
    DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
    ActorFaultDesc,
    ActorPortField,
    _ActorIrEmitterMixin,
    _layout_actor_arrays,
    _patch_check_hits_placeholders,
    _validate_runtime_params_decl,
    compute_fault_table_hash,
    compute_port_struct_layout,
)
from rtljet.verify._ast_codegen import (
    _BUILTIN_SCALARS,
    DEFAULT_GPU_MAX_ARRAY_LEN,
    ArrayType,
    ScalarType,
    State,
    StateLayout,
    _const_val,
    _infer_literal_type,
    _layout_state,
    _prune_const_ifs_fixedpoint,
    _resolve_type_expr,
    _Val,
    i32,
    i64,
    u1,
    u32,
)
from rtljet.verify.actor import ActorMeta, ActorModel
from rtljet.verify.kernel import CombRef, emit_comb_call, resolve_comb_ref

DEFAULT_MAX_INLINE_DEPTH = 8
DEFAULT_MAX_INLINED_NODES = 512
DEFAULT_MAX_VISITED_CALLSITES = 1024
DEFAULT_MAX_SYNC_LOOP_ITERS = 4096
DEFAULT_MAX_TIMEOUT = 65535
DEFAULT_MAX_TICK = 65535


# === User-Facing Async Stub Primitives ===


async def tick(n: int = 1) -> None:
    """Advance `n` rising clock edges (compile-time constant 1..65535 in v1)."""
    raise RuntimeError("tick() can only be used inside @sequencer or @seq_task")


async def await_until(cond: Any, *, timeout: int) -> None:
    """Suspend at least 1 clock edge and poll `cond` post-comb up to `timeout` cycles."""
    raise RuntimeError("await_until() can only be used inside @sequencer or @seq_task")


@dataclass(frozen=True)
class SeqHelperRef:
    """Captured `@seq_task` async coroutine ready for compile-time static inlining."""

    name: str
    fn: Callable[..., Any]
    func_ast: ast.AsyncFunctionDef
    param_names: tuple[str, ...]
    param_types: Mapping[str, ScalarType | None]  # None for bus/rng handles
    return_type: ScalarType | None
    env: Mapping[str, Any]
    const_env: Mapping[str, int]


def _collect_func_env(fn: Callable[..., Any]) -> tuple[dict[str, Any], dict[str, int]]:
    env: dict[str, Any] = dict(_BUILTIN_SCALARS)
    env.update(fn.__globals__)
    if fn.__closure__:
        for free_name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, (int, ScalarType, ArrayType, SeqHelperRef, CombRef, type, types.ModuleType)) or callable(val):
                env[free_name] = val
            else:
                raise ValueError(
                    f"RTLJ_SEQ_UNSUPPORTED_CAPTURE: Coroutine '{fn.__name__}' captures mutable or "
                    f"unsupported closure variable '{free_name}' of type {type(val).__name__}"
                )
    frame = inspect.currentframe()
    while frame is not None:
        if frame.f_code.co_filename != __file__:
            for k, v in frame.f_locals.items():
                if k not in env:
                    env[k] = v
            break
        frame = frame.f_back
    const_env = {k: v for k, v in env.items() if isinstance(v, int) and not isinstance(v, bool)}
    return env, const_env


def seq_task(fn: Callable[..., Any]) -> SeqHelperRef:
    """Mark an `async def` coroutine as a compile-time statically inlined multi-cycle task for `@sequencer`."""
    if not inspect.iscoroutinefunction(fn):
        raise TypeError("@seq_task can only decorate an 'async def' function")
    src = textwrap.dedent(inspect.getsource(fn))
    mod = ast.parse(src)
    funcs = [n for n in mod.body if isinstance(n, ast.AsyncFunctionDef)]
    if len(funcs) != 1:
        raise ValueError(f"@seq_task could not locate single async def for '{fn.__name__}'")
    f_ast = funcs[0]
    if f_ast.args.posonlyargs or f_ast.args.kwonlyargs or f_ast.args.vararg or f_ast.args.kwarg or f_ast.args.defaults:
        raise ValueError(f"@seq_task '{fn.__name__}' only supports plain positional parameters")
    env, const_env = _collect_func_env(fn)
    sig_ann = getattr(fn, "__annotations__", {})
    ptypes: dict[str, ScalarType | None] = {}
    for a in f_ast.args.args:
        if a.arg in sig_ann:
            resolved = _resolve_type_expr(sig_ann[a.arg], env)
            if not isinstance(resolved, ScalarType):
                raise ValueError(f"@seq_task '{fn.__name__}' param '{a.arg}' must be ScalarType, got {resolved!r}")
            ptypes[a.arg] = resolved
        else:
            ptypes[a.arg] = None
    ret_ty: ScalarType | None = None
    if "return" in sig_ann and sig_ann["return"] is not None and sig_ann["return"] != "None":
        r = _resolve_type_expr(sig_ann["return"], env)
        if not isinstance(r, ScalarType):
            raise ValueError(f"@seq_task '{fn.__name__}' return type must be None or ScalarType, got {r!r}")
        ret_ty = r
    return SeqHelperRef(
        name=fn.__name__,
        fn=fn,
        func_ast=f_ast,
        param_names=tuple(a.arg for a in f_ast.args.args),
        param_types=ptypes,
        return_type=ret_ty,
        env=env,
        const_env=const_env,
    )


# === Static AST Inliner with Eager Call-by-Value & Anti-Explosion Budgets ===


class _AstVarRenamer(ast.NodeTransformer):
    """Rename local variables, alias bus/rng handles, substitute helper-local constants,
    and namespace check()/check_eq() site names inside an inlined helper body."""

    def __init__(self, rename_map: Mapping[str, str], const_env: Mapping[str, int], callsite_id: int) -> None:
        self.rename_map = rename_map
        self.const_env = const_env
        self.callsite_id = callsite_id

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.rename_map:
            return ast.copy_location(ast.Name(id=self.rename_map[node.id], ctx=node.ctx), node)
        if isinstance(node.ctx, ast.Load) and node.id in self.const_env:
            return ast.copy_location(ast.Constant(value=self.const_env[node.id]), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)  # type: ignore[assignment]
        if isinstance(node.func, ast.Name):
            if node.func.id == "check" and len(node.args) == 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                node.args[1] = ast.copy_location(ast.Constant(value=f"{node.args[1].value}_inl{self.callsite_id}"), node.args[1])
            elif node.func.id == "check_eq" and len(node.args) == 3 and isinstance(node.args[2], ast.Constant) and isinstance(node.args[2].value, str):
                node.args[2] = ast.copy_location(ast.Constant(value=f"{node.args[2].value}_inl{self.callsite_id}"), node.args[2])
        return node


class _HelperInliner:
    """Flattens all `await helper(...)` calls into a single flat `async def` AST."""

    def __init__(
        self,
        *,
        bus_param: str,
        rng_param: str | None,
        st_param: str | None,
        rt_params_param: str | None = None,
        env: Mapping[str, Any],
        max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
        max_inlined_nodes: int = DEFAULT_MAX_INLINED_NODES,
        max_visited_callsites: int = DEFAULT_MAX_VISITED_CALLSITES,
    ) -> None:
        self.bus_param = bus_param
        self.rng_param = rng_param
        self.st_param = st_param
        self.rt_params_param = rt_params_param
        self.env = env
        self.max_inline_depth = max_inline_depth
        self.max_inlined_nodes = max_inlined_nodes
        self.max_visited_callsites = max_visited_callsites

        self._inl_counter = 0
        self._visited_callsites = 0
        self._total_stmts = 0
        self._active_stack: list[tuple[int, str]] = []
        self.extra_env: dict[str, Any] = {}

    def _charge_stmts(self, count: int) -> None:
        self._total_stmts += count
        if self._total_stmts > self.max_inlined_nodes:
            raise ValueError(
                f"RTLJ_SEQ_INLINE_BUDGET: Expanded statement count ({self._total_stmts}) exceeded "
                f"max_inlined_nodes={self.max_inlined_nodes}"
            )

    def _resolve_helper(self, call: ast.Call, cur_env: Mapping[str, Any]) -> SeqHelperRef | None:
        if isinstance(call.func, ast.Name):
            obj = cur_env.get(call.func.id)
            if isinstance(obj, SeqHelperRef):
                return obj
            obj2 = self.env.get(call.func.id)
            if isinstance(obj2, SeqHelperRef):
                return obj2
            return None
        if isinstance(call.func, ast.Attribute):
            chain: list[str] = []
            node: ast.expr = call.func
            while isinstance(node, ast.Attribute):
                chain.append(node.attr)
                node = node.value
            if not isinstance(node, ast.Name):
                return None
            root_obj = cur_env.get(node.id, self.env.get(node.id))
            if not isinstance(root_obj, types.ModuleType):
                return None
            cur_obj: Any = root_obj
            mod_dict_desc = types.ModuleType.__dict__["__dict__"]
            for attr in reversed(chain):
                if not isinstance(cur_obj, types.ModuleType):
                    return None
                ns = mod_dict_desc.__get__(cur_obj, types.ModuleType)
                cur_obj = ns.get(attr)
                if cur_obj is None:
                    return None
            if isinstance(cur_obj, SeqHelperRef):
                return cur_obj
        return None

    def inline_stmts(
        self,
        stmts: Sequence[ast.stmt],
        *,
        cur_env: Mapping[str, Any],
        depth: int,
        ret_var: str | None = None,
        ret_type: ScalarType | None = None,
    ) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            self._total_stmts += 1
            if self._total_stmts > self.max_inlined_nodes:
                raise ValueError(
                    f"RTLJ_SEQ_INLINE_BUDGET: Inlined statement count exceeded max_inlined_nodes={self.max_inlined_nodes}"
                )

            resolved_helper: SeqHelperRef | None = None
            helper_call: ast.Call | None = None
            assign_target: ast.Name | None = None
            assign_ann: ast.expr | None = None

            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Await) and isinstance(stmt.value.value, ast.Call):
                h = self._resolve_helper(stmt.value.value, cur_env)
                if h is not None:
                    resolved_helper = h
                    helper_call = stmt.value.value
            elif (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Await)
                and isinstance(stmt.value.value, ast.Call)
            ):
                h = self._resolve_helper(stmt.value.value, cur_env)
                if h is not None:
                    resolved_helper = h
                    helper_call = stmt.value.value
                    assign_target = stmt.targets[0]
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and isinstance(stmt.value, ast.Await)
                and isinstance(stmt.value.value, ast.Call)
            ):
                h = self._resolve_helper(stmt.value.value, cur_env)
                if h is not None:
                    resolved_helper = h
                    helper_call = stmt.value.value
                    assign_target = stmt.target
                    assign_ann = stmt.annotation

            if helper_call is not None and resolved_helper is not None:
                out.extend(
                    self._expand_call(
                        resolved_helper,
                        helper_call,
                        depth=depth,
                        assign_target=assign_target,
                        assign_ann=assign_ann,
                    )
                )
                continue

            if isinstance(stmt, ast.Return):
                if ret_var is not None:
                    if stmt.value is None:
                        raise ValueError(f"@seq_task returning {ret_type} must return a value")
                    self._charge_stmts(1)
                    if ret_type is not None:
                        out.append(
                            ast.copy_location(
                                ast.AnnAssign(
                                    target=ast.Name(id=ret_var, ctx=ast.Store()),
                                    annotation=ast.Name(id=ret_type.name, ctx=ast.Load()),
                                    value=stmt.value,
                                    simple=1,
                                ),
                                stmt,
                            )
                        )
                    else:
                        out.append(
                            ast.copy_location(
                                ast.Assign(
                                    targets=[ast.Name(id=ret_var, ctx=ast.Store())],
                                    value=stmt.value,
                                ),
                                stmt,
                            )
                        )
                    continue
                if depth > 0:
                    if stmt.value is not None:
                        raise ValueError("@seq_task with None return type cannot return a value")
                    continue
                out.append(stmt)
                continue

            if isinstance(stmt, ast.If):
                new_if = copy.copy(stmt)
                new_if.body = self.inline_stmts(stmt.body, cur_env=cur_env, depth=depth, ret_var=ret_var, ret_type=ret_type)
                new_if.orelse = self.inline_stmts(stmt.orelse, cur_env=cur_env, depth=depth, ret_var=ret_var, ret_type=ret_type)
                out.append(new_if)
                continue

            if isinstance(stmt, ast.For):
                new_for = copy.copy(stmt)
                new_for.body = self.inline_stmts(stmt.body, cur_env=cur_env, depth=depth, ret_var=ret_var, ret_type=ret_type)
                new_for.orelse = self.inline_stmts(stmt.orelse, cur_env=cur_env, depth=depth, ret_var=ret_var, ret_type=ret_type)
                out.append(new_for)
                continue

            out.append(stmt)
        return out

    def _expand_call(
        self,
        helper: SeqHelperRef,
        call: ast.Call,
        *,
        depth: int,
        assign_target: ast.Name | None,
        assign_ann: ast.expr | None,
    ) -> list[ast.stmt]:
        self._visited_callsites += 1
        if self._visited_callsites > self.max_visited_callsites:
            raise ValueError(
                f"RTLJ_SEQ_INLINE_BUDGET: Total visited helper callsites exceeded "
                f"max_visited_callsites={self.max_visited_callsites}"
            )
        if any(fn_id == id(helper.fn) for fn_id, _ in self._active_stack):
            chain = " -> ".join([n for _, n in self._active_stack] + [helper.name])
            raise ValueError(f"RTLJ_SEQ_RECURSION: Recursive @seq_task call detected: {chain}")
        if depth + 1 > self.max_inline_depth:
            raise ValueError(
                f"RTLJ_SEQ_INLINE_DEPTH: Helper nesting depth {depth + 1} exceeds "
                f"max_inline_depth={self.max_inline_depth} at '{helper.name}'"
            )
        if call.keywords or len(call.args) != len(helper.param_names):
            raise ValueError(
                f"@seq_task '{helper.name}' expects {len(helper.param_names)} positional args, "
                f"got {len(call.args)} positional and {len(call.keywords)} keyword args"
            )
        if assign_target is not None and helper.return_type is None:
            raise ValueError(f"@seq_task '{helper.name}' has no return value to assign to '{assign_target.id}'")

        def _check_returns(stmts: Sequence[ast.stmt], is_tail: bool) -> None:
            for idx, s in enumerate(stmts):
                last = is_tail and (idx == len(stmts) - 1)
                if isinstance(s, ast.Return) and not last:
                    raise ValueError(
                        f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Early return in @seq_task '{helper.name}' is not supported; "
                        "place return at the end of the helper."
                    )
                if isinstance(s, ast.If):
                    _check_returns(s.body, False)
                    _check_returns(s.orelse, False)
                elif isinstance(s, ast.For):
                    _check_returns(s.body, False)

        _check_returns(helper.func_ast.body, True)

        self._inl_counter += 1
        cid = self._inl_counter
        prefix = f"__inl_{cid}_"

        prelude: list[ast.stmt] = []
        rename_map: dict[str, str] = {}

        for pname, arg_expr in zip(helper.param_names, call.args):
            pty = helper.param_types.get(pname)
            if isinstance(arg_expr, ast.Name) and arg_expr.id in (
                self.bus_param,
                self.rng_param,
                self.st_param,
                self.rt_params_param,
            ):
                rename_map[pname] = arg_expr.id
            else:
                tmp_name = f"{prefix}{pname}"
                rename_map[pname] = tmp_name
                if pty is not None:
                    prelude.append(
                        ast.AnnAssign(
                            target=ast.Name(id=tmp_name, ctx=ast.Store()),
                            annotation=ast.Name(id=pty.name, ctx=ast.Load()),
                            value=copy.deepcopy(arg_expr),
                            simple=1,
                        )
                    )
                else:
                    prelude.append(
                        ast.Assign(
                            targets=[ast.Name(id=tmp_name, ctx=ast.Store())],
                            value=copy.deepcopy(arg_expr),
                        )
                    )

        for sub in ast.walk(helper.func_ast):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                if sub.id not in rename_map:
                    rename_map[sub.id] = f"{prefix}{sub.id}"

        body_copy = [copy.deepcopy(s) for s in helper.func_ast.body]
        renamer = _AstVarRenamer(rename_map, helper.const_env, cid)
        renamed_body = [renamer.visit(s) for s in body_copy]

        self._charge_stmts(len(prelude))
        ret_tmp: str | None = f"{prefix}ret" if helper.return_type is not None else None
        self._active_stack.append((id(helper.fn), helper.name))
        try:
            for hk, hv in helper.env.items():
                if isinstance(hv, (CombRef, types.ModuleType)):
                    self.extra_env.setdefault(hk, hv)
            child_env = dict(helper.env)
            child_env[helper.name] = helper
            flat_body = self.inline_stmts(
                renamed_body,
                cur_env=child_env,
                depth=depth + 1,
                ret_var=ret_tmp,
                ret_type=helper.return_type,
            )
        finally:
            self._active_stack.pop()

        epilogue: list[ast.stmt] = []
        if assign_target is not None and ret_tmp is not None:
            self._charge_stmts(1)
            if assign_ann is not None:
                epilogue.append(
                    ast.AnnAssign(
                        target=copy.deepcopy(assign_target),
                        annotation=copy.deepcopy(assign_ann),
                        value=ast.Name(id=ret_tmp, ctx=ast.Load()),
                        simple=1,
                    )
                )
            else:
                epilogue.append(
                    ast.Assign(
                        targets=[copy.deepcopy(assign_target)],
                        value=ast.Name(id=ret_tmp, ctx=ast.Load()),
                    )
                )

        return prelude + flat_body + epilogue


# === CFG Construction, First-Class wait_poll, Sync Budget, Liveness & Stackless FSM ===


@dataclass
class _CfgBlock:
    bid: int
    stmts: list[ast.stmt] = field(default_factory=list)
    term: tuple[Any, ...] = ("done",)
    succs: list[int] = field(default_factory=list)
    loop_scoped_clears: set[str] = field(default_factory=set)
    pc_id: int | None = None


def _collect_expr_reads(node: ast.AST, exclude: set[str]) -> set[str]:
    reads: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id not in exclude:
                reads.add(sub.id)
    return reads


def _collect_stmt_use_def(stmt: ast.stmt, exclude: set[str]) -> tuple[set[str], set[str]]:
    """Return (uses_before_def, defs) for a single non-control-flow statement."""
    uses: set[str] = set()
    defs: set[str] = set()
    if isinstance(stmt, ast.Assign):
        uses |= _collect_expr_reads(stmt.value, exclude)
        tgt = stmt.targets[0]
        if isinstance(tgt, ast.Name):
            defs.add(tgt.id)
        elif isinstance(tgt, ast.Subscript):
            uses |= _collect_expr_reads(tgt.slice, exclude)
    elif isinstance(stmt, ast.AnnAssign):
        if stmt.value is not None:
            uses |= _collect_expr_reads(stmt.value, exclude)
        if isinstance(stmt.target, ast.Name):
            defs.add(stmt.target.id)
    elif isinstance(stmt, ast.AugAssign):
        uses |= _collect_expr_reads(stmt.value, exclude)
        if isinstance(stmt.target, ast.Name):
            uses.add(stmt.target.id)
            defs.add(stmt.target.id)
        elif isinstance(stmt.target, ast.Subscript):
            uses |= _collect_expr_reads(stmt.target.slice, exclude)
    elif isinstance(stmt, ast.Expr):
        uses |= _collect_expr_reads(stmt.value, exclude)
    return uses, defs


def _check_unsupported_ast(node: ast.AST, seq_name: str) -> None:
    """Fail-fast on unsupported Python constructs."""
    for sub in ast.walk(node):
        if isinstance(
            sub,
            (
                ast.While,
                ast.Try,
                ast.With,
                ast.AsyncWith,
                ast.Yield,
                ast.YieldFrom,
                ast.List,
                ast.Dict,
                ast.Set,
                ast.ListComp,
                ast.DictComp,
                ast.SetComp,
                ast.GeneratorExp,
                ast.Lambda,
                ast.ClassDef,
                ast.FunctionDef,
            ),
        ):
            raise ValueError(
                f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: '{type(sub).__name__}' is not supported in @sequencer '{seq_name}'"
            )
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("create_task", "gather", "wait", "wait_for"):
                raise ValueError(
                    f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Dynamic concurrency '{ast.unparse(sub)}' is not supported"
                )
            if isinstance(sub.func, ast.Name) and sub.func.id in ("create_task", "gather"):
                raise ValueError(
                    f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Dynamic concurrency '{ast.unparse(sub)}' is not supported"
                )


class _SequencerCompiler(_ActorIrEmitterMixin):
    """Compiles a `@sequencer` async def into a 3-entry zero-heap bare-metal ActorModel."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        drive_ports: Mapping[str, Any],
        observe_ports: Mapping[str, Any],
        state_cls: type[State] | None = None,
        runtime_params: int = 0,
        max_array_len: int = DEFAULT_GPU_MAX_ARRAY_LEN,
        max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
        max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
        max_inlined_nodes: int = DEFAULT_MAX_INLINED_NODES,
        max_visited_callsites: int = DEFAULT_MAX_VISITED_CALLSITES,
        max_sync_loop_iters: int = DEFAULT_MAX_SYNC_LOOP_ITERS,
        max_timeout: int = DEFAULT_MAX_TIMEOUT,
    ) -> None:
        self.fn = fn
        raw_name = name if name is not None else fn.__name__
        self.name = validate_cpp_identifier(raw_name, kind="actor")
        self._diag_context = f"@sequencer '{self.name}'"
        self.drive_ports_spec = drive_ports
        self.observe_ports_spec = observe_ports
        self.state_cls = state_cls
        self.runtime_param_count: int = _validate_runtime_params_decl(
            runtime_params, diag_context=self._diag_context
        )
        self.max_array_len = max_array_len
        self.max_actor_state_bytes = max_actor_state_bytes
        self.max_inline_depth = max_inline_depth
        self.max_inlined_nodes = max_inlined_nodes
        self.max_visited_callsites = max_visited_callsites
        self.max_sync_loop_iters = max_sync_loop_iters
        self.max_timeout = max_timeout

        self.env, self.const_env = _collect_func_env(fn)

        src = textwrap.dedent(inspect.getsource(fn))
        mod = ast.parse(src)
        funcs = [n for n in mod.body if isinstance(n, ast.AsyncFunctionDef)]
        if len(funcs) != 1:
            raise ValueError(f"@sequencer could not locate single async def for '{self.name}'")
        self.func_ast = funcs[0]

        args = [a.arg for a in self.func_ast.args.args]
        if self.runtime_param_count > 0:
            if not args or args[-1] != "params":
                raise ValueError(
                    f"RTLJ_PARAM_INVALID_DECL: {self._diag_context} with runtime_params={self.runtime_param_count} "
                    f"must end with reserved parameter 'params', got {args}"
                )
            self._rt_params_param: str | None = "params"
            core_args = args[:-1]
        else:
            self._rt_params_param = None
            core_args = args

        if state_cls is not None:
            if len(core_args) not in (2, 3):
                raise ValueError(
                    f"{self._diag_context} with state requires (st, bus[, rng]"
                    f"{', params' if self.runtime_param_count > 0 else ''}), got {args}"
                )
            self._st_param: str | None = core_args[0]
            self._bus_param = core_args[1]
            self._rng_param: str | None = core_args[2] if len(core_args) == 3 else None
        else:
            if len(core_args) not in (1, 2):
                raise ValueError(
                    f"{self._diag_context} requires (bus[, rng]"
                    f"{', params' if self.runtime_param_count > 0 else ''}), got {args}"
                )
            self._st_param = None
            self._bus_param = core_args[0]
            self._rng_param = core_args[1] if len(core_args) == 2 else None

        self.ports, self.in_struct_bytes, self.out_struct_bytes = compute_port_struct_layout(
            drive_ports, observe_ports, self.env
        )
        self.port_map: dict[str, ActorPortField] = {p.name: p for p in self.ports}

        # Codegen CFG state
        self._blocks: list[_CfgBlock] = []
        self._pc_to_bid: dict[int, int] = {}
        self._poll_pc_to_bid: dict[int, int] = {}
        self._next_pc = 1
        self._fcnt_idx = 0

        # Layout offsets inside %ctx (unified vs compact GPU scalar)
        self._reg_drive_offsets: dict[str, int] = {}
        self._state_layout: StateLayout | None = None
        self._scalar_state_layout: StateLayout | None = None
        self._active_state_layout: StateLayout | None = None
        self._lifted_vars: dict[str, tuple[int, ScalarType]] = {}
        self._lifted_vars_split: dict[str, tuple[int, ScalarType]] = {}
        self._active_lifted_vars: dict[str, tuple[int, ScalarType]] = {}
        self._var_types: dict[str, ScalarType] = {}
        self._assigned_locals: set[str] = set()
        self._loop_infos: list[tuple[int, int, int, set[str]]] = []

        # Per-variant LLVM emission state
        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas: list[str] = []
        self._body: list[str] = []
        self._local_allocas: dict[str, tuple[str, ScalarType]] = {}
        self._block_var_bounds: dict[str, int | None] = {}
        self._emit_debug_log = False
        self._register_checks = True
        self._register_metrics = True
        self.uses_prng = False
        self.check_sites: list[str] = []
        self.check_descs: list[ActorFaultDesc] = []
        self.metric_names: list[str] = []
        self.debug_log_tags: list[str] = []
        self.check_hits_offset: int | None = None
        self.metric_deltas_offset: int | None = None
        self.state_bytes = 0
        self._split_arrays = False
        self._arr_offsets: dict[str, int] = {}
        self._used_combs: dict[str, CombRef] = {}

    def _eval_const_int(self, node: ast.AST, *, shadowed: set[str] | None = None) -> int:
        eff_shadowed = self._assigned_locals if shadowed is None else shadowed
        return super()._eval_const_int(node, shadowed=eff_shadowed)

    def _new_block(self) -> _CfgBlock:
        b = _CfgBlock(bid=len(self._blocks))
        self._blocks.append(b)
        return b

    def _build_cfg(self, flat_stmts: Sequence[ast.stmt]) -> None:
        entry = self._new_block()
        entry.pc_id = 0
        self._pc_to_bid[0] = entry.bid
        done_blk = self._new_block()
        done_blk.term = ("done",)

        loop_stack: list[tuple[int, int]] = []

        def _lower_stmts(stmts: Sequence[ast.stmt], cur: _CfgBlock) -> _CfgBlock | None:
            for stmt in stmts:
                if isinstance(stmt, ast.Pass):
                    continue
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Await):
                    aw = stmt.value.value
                    if not isinstance(aw, ast.Call) or not isinstance(aw.func, ast.Name):
                        raise ValueError(
                            f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Unsupported await expression '{ast.unparse(stmt.value)}'"
                        )
                    fname = aw.func.id
                    if fname == "tick":
                        if aw.keywords or len(aw.args) > 1:
                            raise ValueError("RTLJ_SEQ_NONCONST_TICK: tick() takes at most 1 positional integer constant")
                        if len(aw.args) == 0:
                            n_ticks = 1
                        else:
                            try:
                                n_ticks = self._eval_const_int(aw.args[0])
                            except ValueError as exc:
                                raise ValueError(
                                    f"RTLJ_SEQ_NONCONST_TICK: await tick(n) requires compile-time integer constant, "
                                    f"got '{ast.unparse(aw.args[0])}'"
                                ) from exc
                        if n_ticks <= 0 or n_ticks > DEFAULT_MAX_TICK:
                            raise ValueError(
                                f"RTLJ_SEQ_ZERO_TICK: await tick({n_ticks}) must be in [1, {DEFAULT_MAX_TICK}]"
                            )
                        pc_id = self._next_pc
                        self._next_pc += 1
                        resume = self._new_block()
                        resume.pc_id = pc_id
                        self._pc_to_bid[pc_id] = resume.bid
                        cur.term = ("suspend_tick", n_ticks, pc_id, resume.bid)
                        cur.succs = [resume.bid]
                        cur = resume
                        continue

                    if fname == "await_until":
                        if len(aw.args) != 1:
                            raise ValueError("await_until(cond, timeout=N) requires 1 positional condition argument")
                        to_node: ast.expr | None = None
                        for kw in aw.keywords:
                            if kw.arg == "timeout":
                                to_node = kw.value
                            else:
                                raise ValueError(f"Unsupported keyword '{kw.arg}' in await_until()")
                        if to_node is None:
                            raise ValueError(
                                "RTLJ_SEQ_MISSING_TIMEOUT: await_until(cond, timeout=N) requires explicit constant timeout"
                            )
                        try:
                            to_val = self._eval_const_int(to_node)
                        except ValueError as exc:
                            raise ValueError(
                                f"RTLJ_SEQ_MISSING_TIMEOUT: await_until timeout must be compile-time integer constant, "
                                f"got '{ast.unparse(to_node)}'"
                            ) from exc
                        if to_val <= 0 or to_val > self.max_timeout:
                            raise ValueError(
                                f"RTLJ_SEQ_MISSING_TIMEOUT: await_until timeout={to_val} must be in [1, {self.max_timeout}]"
                            )
                        pc_id = self._next_pc
                        self._next_pc += 1
                        poll_blk = self._new_block()
                        resume = self._new_block()
                        resume.pc_id = pc_id
                        self._pc_to_bid[pc_id] = resume.bid
                        self._poll_pc_to_bid[pc_id] = poll_blk.bid
                        cur.term = ("suspend_until", to_val, pc_id, poll_blk.bid)
                        cur.succs = [poll_blk.bid]
                        poll_blk.term = ("wait_poll", aw.args[0], to_val, pc_id, resume.bid)
                        poll_blk.succs = [poll_blk.bid, resume.bid]
                        cur = resume
                        continue

                    raise ValueError(
                        f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Unknown await target '{fname}' (must be tick, await_until, or @seq_task)"
                    )

                if isinstance(stmt, ast.If):
                    then_blk = self._new_block()
                    else_blk = self._new_block() if stmt.orelse else None
                    merge_blk = self._new_block()
                    cur.term = ("branch", stmt.test, then_blk.bid, else_blk.bid if else_blk else merge_blk.bid)
                    cur.succs = [then_blk.bid, else_blk.bid if else_blk else merge_blk.bid]

                    then_end = _lower_stmts(stmt.body, then_blk)
                    if then_end is not None:
                        then_end.term = ("jump", merge_blk.bid)
                        then_end.succs = [merge_blk.bid]

                    if else_blk is not None:
                        else_end = _lower_stmts(stmt.orelse, else_blk)
                        if else_end is not None:
                            else_end.term = ("jump", merge_blk.bid)
                            else_end.succs = [merge_blk.bid]

                    if then_end is None and (else_blk is not None and else_end is None):
                        return None
                    cur = merge_blk
                    continue

                if isinstance(stmt, ast.For):
                    if stmt.orelse:
                        raise ValueError("RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: for...else is not supported in @sequencer")
                    if not isinstance(stmt.target, ast.Name):
                        raise ValueError("for-loop target must be a simple variable name in @sequencer")
                    if stmt.target.id in (self._bus_param, self._rng_param, self._st_param, self._rt_params_param):
                        raise ValueError(f"for-loop target cannot shadow parameter '{stmt.target.id}'")
                    if not (
                        isinstance(stmt.iter, ast.Call)
                        and isinstance(stmt.iter.func, ast.Name)
                        and stmt.iter.func.id == "range"
                        and not stmt.iter.keywords
                        and 1 <= len(stmt.iter.args) <= 3
                    ):
                        raise ValueError(
                            "RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: @sequencer for-loops only support constant range(start, stop, step)"
                        )
                    rargs = [self._eval_const_int(a) for a in stmt.iter.args]
                    if len(rargs) == 1:
                        start, stop, step = 0, rargs[0], 1
                    elif len(rargs) == 2:
                        start, stop, step = rargs[0], rargs[1], 1
                    else:
                        start, stop, step = rargs[0], rargs[1], rargs[2]
                    if step == 0:
                        raise ValueError("range() step cannot be 0 in @sequencer")
                    for bnd in (start, stop, step):
                        if not i32.fits(bnd):
                            raise ValueError(f"range() bound {bnd} out of i32 range in @sequencer")

                    cnt_var = f"__fcnt_{self._fcnt_idx}"
                    self._fcnt_idx += 1
                    self._var_types[cnt_var] = i64
                    self._var_types[stmt.target.id] = i32

                    hdr_blk = self._new_block()
                    body_blk = self._new_block()
                    latch_blk = self._new_block()
                    exit_blk = self._new_block()

                    cur.term = ("for_init", cnt_var, start, hdr_blk.bid)
                    cur.succs = [hdr_blk.bid]
                    hdr_blk.term = ("for_hdr", cnt_var, stmt.target.id, stop, step, body_blk.bid, exit_blk.bid)
                    hdr_blk.succs = [body_blk.bid, exit_blk.bid]

                    if (step > 0 and start >= stop) or (step < 0 and start <= stop):
                        trips = 0
                    else:
                        trips = (abs(stop - start) + abs(step) - 1) // abs(step)
                    body_defs: set[str] = set()
                    for sub in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            body_defs.add(sub.id)
                    latch_blk.loop_scoped_clears = body_defs
                    self._loop_infos.append((hdr_blk.bid, latch_blk.bid, trips, body_defs))

                    loop_stack.append((latch_blk.bid, exit_blk.bid))
                    body_end = _lower_stmts(stmt.body, body_blk)
                    loop_stack.pop()
                    if body_end is not None:
                        body_end.term = ("jump", latch_blk.bid)
                        body_end.succs = [latch_blk.bid]

                    latch_blk.term = ("for_latch", cnt_var, step, hdr_blk.bid)
                    latch_blk.succs = [hdr_blk.bid]
                    cur = exit_blk
                    continue

                if isinstance(stmt, ast.Break):
                    if not loop_stack:
                        raise ValueError("'break' outside loop in @sequencer")
                    cur.term = ("jump", loop_stack[-1][1])
                    cur.succs = [loop_stack[-1][1]]
                    return None

                if isinstance(stmt, ast.Continue):
                    if not loop_stack:
                        raise ValueError("'continue' outside loop in @sequencer")
                    cur.term = ("jump", loop_stack[-1][0])
                    cur.succs = [loop_stack[-1][0]]
                    return None

                if isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        raise ValueError(f"{self._diag_context} cannot return a value")
                    cur.term = ("jump", done_blk.bid)
                    cur.succs = [done_blk.bid]
                    return None

                if any(isinstance(sub, ast.Await) for sub in ast.walk(stmt)):
                    raise ValueError(
                        f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Nested 'await' inside '{ast.unparse(stmt)}' is not supported"
                    )
                cur.stmts.append(stmt)
            return cur

        end_blk = _lower_stmts(flat_stmts, entry)
        if end_blk is not None:
            end_blk.term = ("jump", done_blk.bid)
            end_blk.succs = [done_blk.bid]

    def _check_sync_loop_budget_cfg(self) -> None:
        """Compute worst-case non-yielding synchronous loop iterations over the constructed CFG."""
        back_edges: dict[tuple[int, int], int] = {}
        for hdr_bid, latch_bid, trips, _ in self._loop_infos:
            back_edges[(latch_bid, hdr_bid)] = trips

        def _non_yield_succs(bid: int, *, include_back: bool) -> list[int]:
            b = self._blocks[bid]
            if b.term[0] in ("suspend_tick", "suspend_until", "wait_poll", "done"):
                return []
            res: list[int] = []
            for s in b.succs:
                if not include_back and (bid, s) in back_edges:
                    continue
                res.append(s)
            return res

        loop_multiplier: dict[int, int] = {}
        for hdr_bid, latch_bid, trips, _ in self._loop_infos:
            body_bid = self._blocks[hdr_bid].succs[0]
            visited: set[int] = {body_bid}
            stack = [body_bid]
            can_reach_latch = False
            while stack:
                u = stack.pop()
                if u == latch_bid:
                    can_reach_latch = True
                    break
                for v in _non_yield_succs(u, include_back=True):
                    if v == hdr_bid:
                        continue
                    if v not in visited:
                        visited.add(v)
                        stack.append(v)
            loop_multiplier[hdr_bid] = max(1, trips) if can_reach_latch else 1

        def _dag_cost(
            bid: int,
            active_loops: frozenset[int],
            crossed_backs: frozenset[tuple[int, int]],
            rem_mult_override: dict[int, int] | None = None,
        ) -> int:
            b = self._blocks[bid]
            if b.term[0] in ("suspend_tick", "suspend_until", "wait_poll", "done"):
                return 0
            if b.term[0] == "for_hdr":
                body_bid, exit_bid = b.succs[0], b.succs[1]
                mult = (rem_mult_override or {}).get(bid, loop_multiplier.get(bid, 1))
                body_cost = _dag_cost(body_bid, active_loops | {bid}, crossed_backs, rem_mult_override)
                exit_cost = _dag_cost(exit_bid, active_loops, crossed_backs, rem_mult_override)
                total = mult * max(1, body_cost) + exit_cost if mult > 1 else max(body_cost, exit_cost)
            else:
                total = 0
                for s in b.succs:
                    edge = (bid, s)
                    if edge in back_edges:
                        trips = back_edges[edge]
                        if s not in active_loops and edge not in crossed_backs:
                            if trips > 1:
                                rem = (trips - 1) if loop_multiplier.get(s, 1) > 1 else 1
                                ov = dict(rem_mult_override or {})
                                ov[s] = rem
                                c = _dag_cost(s, active_loops | {s}, crossed_backs | {edge}, ov)
                            else:
                                exit_bid = self._blocks[s].succs[1]
                                c = _dag_cost(exit_bid, active_loops | {s}, crossed_backs | {edge}, rem_mult_override)
                            total = max(total, c)
                        continue
                    c = _dag_cost(s, active_loops, crossed_backs, rem_mult_override)
                    total = max(total, c)
            if total > self.max_sync_loop_iters:
                raise ValueError(
                    f"RTLJ_SEQ_SYNC_LOOP_BUDGET: Worst-case synchronous loop iterations ({total}) "
                    f"exceed max_sync_loop_iters={self.max_sync_loop_iters} in {self._diag_context}"
                )
            return total

        for pc_bid in self._pc_to_bid.values():
            _dag_cost(pc_bid, frozenset(), frozenset())

    def _check_definite_assignment(self) -> None:
        """Forward must-def analysis over the complete CFG (including wait_poll and loop back-edges)."""
        comb_or_mod = {k for k, v in self.env.items() if isinstance(v, (CombRef, types.ModuleType))}
        exclude = (
            (set(_BUILTIN_SCALARS.keys()) - self._assigned_locals)
            | (set(self.const_env.keys()) - self._assigned_locals)
            | (comb_or_mod - self._assigned_locals)
            | {
                self._bus_param,
                "check",
                "check_eq",
                "debug_log",
                "record_metric",
                "tick",
                "await_until",
                "range",
                "True",
                "False",
            }
        )
        if self._rng_param:
            exclude.add(self._rng_param)
        if self._st_param:
            exclude.add(self._st_param)
        if self._rt_params_param:
            exclude.add(self._rt_params_param)

        all_vars = set(self._var_types.keys())
        preds: dict[int, list[int]] = {b.bid: [] for b in self._blocks}
        for b in self._blocks:
            for s in b.succs:
                preds[s].append(b.bid)

        entry_bid = self._pc_to_bid[0]
        must_in: dict[int, set[str]] = {b.bid: (set() if b.bid == entry_bid else set(all_vars)) for b in self._blocks}
        must_out: dict[int, set[str]] = {b.bid: set(all_vars) for b in self._blocks}

        loop_trips_by_hdr: dict[int, int] = {hdr_bid: trips for hdr_bid, _, trips, _ in self._loop_infos}
        changed = True
        while changed:
            changed = False
            for b in self._blocks:
                if b.bid == entry_bid or not preds[b.bid]:
                    new_in: set[str] = set()
                else:
                    pre_loop_sets = [
                        must_out[p]
                        for p in preds[b.bid]
                        if not (self._blocks[p].term[0] == "for_latch" and b.bid == self._blocks[p].term[3])
                    ]
                    pre_loop_defs = set.intersection(*pre_loop_sets) if pre_loop_sets else set()
                    in_sets: list[set[str]] = []
                    for p in preds[b.bid]:
                        p_out = must_out[p]
                        p_term = self._blocks[p].term
                        if p_term[0] == "for_latch" and b.bid == p_term[3]:
                            loop_only_clears = self._blocks[p].loop_scoped_clears - pre_loop_defs
                            p_out = p_out - loop_only_clears
                        elif p_term[0] == "for_hdr":
                            # Loop variable is assigned on entry to the body (never before the bounds check).
                            # On the exit edge, it is definitely assigned only if the loop runs >= 1 trip.
                            loop_var = p_term[2]
                            body_bid = p_term[5]
                            if b.bid == body_bid or loop_trips_by_hdr.get(p, 0) > 0:
                                p_out = p_out | {loop_var}
                        in_sets.append(p_out)
                    new_in = set.intersection(*in_sets) if in_sets else set()

                cur = set(new_in)
                for s in b.stmts:
                    _, sd = _collect_stmt_use_def(s, exclude)
                    cur |= sd
                kind = b.term[0]
                if kind == "for_init":
                    cur.add(b.term[1])
                elif kind == "for_latch":
                    cur.add(b.term[1])

                if new_in != must_in[b.bid] or cur != must_out[b.bid]:
                    must_in[b.bid] = new_in
                    must_out[b.bid] = cur
                    changed = True

        for b in self._blocks:
            cur = set(must_in[b.bid])
            for s in b.stmts:
                su, sd = _collect_stmt_use_def(s, exclude)
                for v in sorted(su):
                    if v in self._assigned_locals and v not in cur:
                        raise ValueError(
                            f"Local variable '{v}' may be read before definite assignment in {self._diag_context}"
                        )
                cur |= sd
            kind = b.term[0]
            if kind in ("branch", "wait_poll"):
                su = _collect_expr_reads(b.term[1], exclude)
                for v in sorted(su):
                    if v in self._assigned_locals and v not in cur:
                        raise ValueError(
                            f"Local variable '{v}' may be read before definite assignment in {self._diag_context}"
                        )

    def _infer_var_types(self) -> None:
        """Infer ScalarType for all local variables declared in the flattened sequencer body."""

        def _guess_expr_type(node: ast.expr) -> ScalarType:
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool):
                    return u1
                if isinstance(node.value, int):
                    return _infer_literal_type(node.value)
            if isinstance(node, ast.Name):
                if node.id in self._var_types:
                    return self._var_types[node.id]
                if node.id in self.const_env:
                    return _infer_literal_type(self.const_env[node.id])
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _BUILTIN_SCALARS:
                    return _BUILTIN_SCALARS[node.func.id]
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.func.value.id == self._rng_param:
                        return u1 if node.func.attr == "chance" else u32
                comb_ref = resolve_comb_ref(node.func, self.env)
                if comb_ref is not None:
                    return comb_ref.return_type
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == self._bus_param and node.attr in self.port_map:
                    pf = self.port_map[node.attr]
                    return ScalarType(f"{'i' if pf.signed else 'u'}{pf.width}", pf.width, pf.signed)
                if node.value.id == self._st_param and self._state_layout is not None and node.attr in self._state_layout.field_map:
                    f = self._state_layout.field_map[node.attr]
                    if isinstance(f.dtype, ScalarType):
                        return f.dtype
            if isinstance(node, ast.Subscript):
                if (
                    self._rt_params_param is not None
                    and isinstance(node.value, ast.Name)
                    and node.value.id == self._rt_params_param
                ):
                    return u32
                if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                    if node.value.value.id == self._st_param and self._state_layout is not None and node.value.attr in self._state_layout.field_map:
                        f = self._state_layout.field_map[node.value.attr]
                        if isinstance(f.dtype, ArrayType):
                            return f.dtype.elem
            if isinstance(node, (ast.Compare, ast.BoolOp)):
                return u1
            if isinstance(node, ast.UnaryOp):
                return u1 if isinstance(node.op, ast.Not) else _guess_expr_type(node.operand)
            if isinstance(node, ast.BinOp):
                lt = _guess_expr_type(node.left)
                if isinstance(node.op, (ast.LShift, ast.RShift)):
                    return lt
                rt = _guess_expr_type(node.right)
                if lt.signed == rt.signed:
                    w = max(lt.width, rt.width)
                    return ScalarType(f"{'i' if lt.signed else 'u'}{w}", w, lt.signed)
                return lt
            if isinstance(node, ast.IfExp):
                return _guess_expr_type(node.body)
            return u32

        for b in self._blocks:
            for s in b.stmts:
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
                    dt = _resolve_type_expr(ast.unparse(s.annotation), self.env)
                    if not isinstance(dt, ScalarType):
                        raise ValueError(f"Local '{s.target.id}' annotation must be ScalarType, got {dt!r}")
                    if s.target.id in self._var_types and self._var_types[s.target.id] != dt:
                        raise ValueError(
                            f"Cannot redeclare local '{s.target.id}' from {self._var_types[s.target.id]} to {dt} in {self._diag_context}"
                        )
                    self._var_types[s.target.id] = dt
                elif isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                    vname = s.targets[0].id
                    if vname not in self._var_types:
                        self._var_types[vname] = _guess_expr_type(s.value)

    def _compute_lifted_vars(self) -> set[str]:
        """Backward Liveness analysis over complete CFG including first-class wait_poll nodes."""
        comb_or_mod = {k for k, v in self.env.items() if isinstance(v, (CombRef, types.ModuleType))}
        exclude = (
            (set(_BUILTIN_SCALARS.keys()) - self._assigned_locals)
            | (set(self.const_env.keys()) - self._assigned_locals)
            | (comb_or_mod - self._assigned_locals)
            | {
                self._bus_param,
                "check",
                "check_eq",
                "debug_log",
                "record_metric",
                "tick",
                "await_until",
                "range",
                "True",
                "False",
            }
        )
        if self._rng_param:
            exclude.add(self._rng_param)
        if self._st_param:
            exclude.add(self._st_param)
        if self._rt_params_param:
            exclude.add(self._rt_params_param)

        use_map: dict[int, set[str]] = {}
        def_map: dict[int, set[str]] = {}
        for b in self._blocks:
            b_use: set[str] = set()
            b_def: set[str] = set()
            for s in b.stmts:
                su, sd = _collect_stmt_use_def(s, exclude)
                b_use |= su - b_def
                b_def |= sd
            kind = b.term[0]
            if kind == "branch":
                b_use |= _collect_expr_reads(b.term[1], exclude) - b_def
            elif kind == "for_init":
                b_def.add(b.term[1])
            elif kind == "for_hdr":
                cnt_var = b.term[1]
                if cnt_var not in b_def:
                    b_use.add(cnt_var)
            elif kind == "for_latch":
                cnt_var = b.term[1]
                if cnt_var not in b_def:
                    b_use.add(cnt_var)
                b_def.add(cnt_var)
            elif kind == "wait_poll":
                b_use |= _collect_expr_reads(b.term[1], exclude) - b_def
            use_map[b.bid] = b_use
            def_map[b.bid] = b_def

        live_in: dict[int, set[str]] = {b.bid: set() for b in self._blocks}
        live_out: dict[int, set[str]] = {b.bid: set() for b in self._blocks}
        changed = True
        while changed:
            changed = False
            for b in reversed(self._blocks):
                new_out: set[str] = set()
                if b.term[0] == "for_hdr":
                    loop_var, body_bid, exit_bid = b.term[2], b.term[5], b.term[6]
                    new_out |= live_in[body_bid] - {loop_var}
                    new_out |= live_in[exit_bid]
                else:
                    for s_id in b.succs:
                        new_out |= live_in[s_id]
                new_in = use_map[b.bid] | (new_out - def_map[b.bid])
                if new_out != live_out[b.bid] or new_in != live_in[b.bid]:
                    live_out[b.bid] = new_out
                    live_in[b.bid] = new_in
                    changed = True

        lifted: set[str] = set()
        for b in self._blocks:
            if b.term[0] in ("suspend_tick", "suspend_until", "wait_poll"):
                lifted |= live_out[b.bid]
                if b.term[0] == "wait_poll":
                    lifted |= live_in[b.bid]
        return {v for v in lifted if v in self._var_types}

    # --- LLVM IR Emission Helpers ---

    def _var_ptr_and_type(self, name: str) -> tuple[str, ScalarType]:
        if name in self._active_lifted_vars:
            off, dt = self._active_lifted_vars[name]
            return self._ctx_gep(off), dt
        if name not in self._local_allocas:
            dt = self._var_types.get(name, u32)
            ptr = f"%.loc.{name}"
            self._allocas.append(f"  {ptr} = alloca {dt.slot_llvm_type}, align {dt.align}")
            self._local_allocas[name] = (ptr, dt)
        return self._local_allocas[name]

    def _compile_expr(self, node: ast.expr) -> _Val:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                v = int(node.value)
                return _Val(ssa=str(v), dtype=u1, const_int=v, max_bound=v)
            if isinstance(node.value, int):
                return _const_val(node.value)
            raise ValueError(f"Unsupported constant {node.value!r} in {self._diag_context}")

        if isinstance(node, ast.Name):
            if node.id in self._active_lifted_vars or node.id in self._var_types:
                ptr, dt = self._var_ptr_and_type(node.id)
                return self._emit_mem_load(dt, ptr, prefix="vld", max_bound=self._block_var_bounds.get(node.id))
            if node.id in self.const_env:
                return _const_val(self.const_env[node.id])
            raise ValueError(f"Undefined variable '{node.id}' in {self._diag_context}")

        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base == self._bus_param:
                if node.attr not in self.port_map:
                    raise ValueError(f"{self._diag_context} has no port '{node.attr}'")
                pf = self.port_map[node.attr]
                sptr = "%dut_in" if pf.direction == "drive" else "%dut_out"
                return self._load_port_field(pf, sptr)
            if self._st_param is not None and base == self._st_param:
                f = self._lookup_state_field(node.attr, require_scalar=True)
                assert isinstance(f.dtype, ScalarType)
                return self._emit_mem_load(f.dtype, self._ctx_gep(f.offset), prefix="sld")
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
                return self._emit_rng_call(node, shadowed=self._assigned_locals)
            comb_ref = resolve_comb_ref(node.func, self.env)
            if comb_ref is not None:
                return emit_comb_call(self, comb_ref, node, self._used_combs)
            raise ValueError(f"Unsupported call '{ast.unparse(node)}' in {self._diag_context}")

        raise ValueError(f"Unsupported expression '{ast.unparse(node)}' in {self._diag_context}")

    def _store_var(self, name: str, val: _Val, *, check_narrowing: bool = True) -> None:
        ptr, dt = self._var_ptr_and_type(name)
        if check_narrowing and val.const_int is None and val.dtype.width > dt.width:
            raise ValueError(
                f"Implicit narrowing of local '{name}' from {val.dtype} to {dt} in {self._diag_context}; "
                f"wrap RHS with {dt}(...)."
            )
        cv = self._emit_mem_store(dt, ptr, val, prefix="vst")
        self._block_var_bounds[name] = cv.proven_nonneg_upper

    def _emit_sync_stmt(self, stmt: ast.stmt) -> None:
        if self._try_emit_actor_builtin_stmt(stmt, detail_prefix="sequencer"):
            return

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError(
                    f"RTLJ_SEQ_UNSUPPORTED_CONSTRUCT: Chained assignment is not supported in {self._diag_context}"
                )
            val = self._compile_expr(stmt.value)
            self._store_sync_target(stmt.targets[0], val)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                raise ValueError(
                    f"Annotated variable '{ast.unparse(stmt.target)}' must have an initializer in {self._diag_context}"
                )
            val = self._compile_expr(stmt.value)
            self._store_sync_target(stmt.target, val)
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
                raise ValueError(f"Unsupported augmented assignment in {self._diag_context}")
            val = self._compile_expr(ast.BinOp(left=lt, op=stmt.op, right=stmt.value))
            self._store_sync_target(stmt.target, val)
            return

        raise ValueError(f"Unsupported statement '{type(stmt).__name__}' in {self._diag_context}")

    def _store_sync_target(self, tgt: ast.AST, val: _Val) -> None:
        if isinstance(tgt, ast.Name):
            if self._rt_params_param is not None and tgt.id == self._rt_params_param:
                raise ValueError(
                    f"RTLJ_PARAM_READONLY: Cannot reassign read-only runtime_params handle '{tgt.id}' in {self._diag_context}"
                )
            if tgt.id in (self._st_param, self._bus_param, self._rng_param):
                raise ValueError(f"Cannot reassign parameter '{tgt.id}' in {self._diag_context}")
            self._store_var(tgt.id, val)
            return
        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
            if tgt.value.id == self._bus_param:
                if tgt.attr not in self._reg_drive_offsets:
                    raise ValueError(f"{self._diag_context} cannot assign non-drive port '{tgt.attr}'")
                pf = self.port_map[tgt.attr]
                self._store_port_field(pf, "%ctx", val, offset_override=self._reg_drive_offsets[tgt.attr])
                return
            if self._st_param is not None and tgt.value.id == self._st_param:
                f = self._lookup_state_field(tgt.attr, require_scalar=True)
                assert isinstance(f.dtype, ScalarType)
                self._emit_mem_store(f.dtype, self._ctx_gep(f.offset), val, prefix="sst")
                return
        if isinstance(tgt, ast.Subscript):
            if self._is_rt_param_subscript(tgt):
                raise ValueError(
                    f"RTLJ_PARAM_READONLY: Cannot write to read-only runtime_params element '{ast.unparse(tgt)}' in {self._diag_context}"
                )
            f, elem_ptr = self._compile_state_array_gep_guarded(tgt)
            assert isinstance(f.dtype, ArrayType)
            self._emit_mem_store(f.dtype.elem, elem_ptr, val, prefix="ast")
            return
        raise ValueError(f"Unsupported assignment target '{ast.unparse(tgt)}' in {self._diag_context}")

    def _emit_step_variant(
        self,
        *,
        emit_debug_log: bool,
        split_arrays: bool,
        register_checks: bool,
    ) -> str:
        self._ssa_idx = 0
        self._lbl_idx = 0
        self._allocas = []
        self._body = []
        self._local_allocas = {}
        self._block_var_bounds = {}
        self._emit_debug_log = emit_debug_log
        self._split_arrays = split_arrays
        self._register_checks = register_checks
        self._register_metrics = register_checks
        self._active_state_layout = self._scalar_state_layout if split_arrays else self._state_layout
        self._active_lifted_vars = self._lifted_vars_split if split_arrays else self._lifted_vars
        if register_checks:
            self.check_sites.clear()
            self.check_descs.clear()
            self.metric_names.clear()
        self.debug_log_tags.clear()

        self._emit("  __ZERO_CHECK_HITS_PROLOGUE__")
        self._emit("  __ZERO_METRIC_DELTAS_PROLOGUE__")
        self._emit("  %.st_val = load i8, ptr %ctx, align 1")
        self._emit("  %.p_pc = getelementptr inbounds i8, ptr %ctx, i64 2")
        self._emit("  %.pc_val = load i16, ptr %.p_pc, align 2")
        self._emit(f"  %.is_done = icmp eq i8 %.st_val, {ACTOR_STATUS_DONE}")
        self._emit("  br i1 %.is_done, label %.ret_done, label %.chk_fault")
        self._emit(".ret_done:")
        self._emit(f"  ret i32 {ACTOR_RC_DONE}")
        self._emit(".chk_fault:")
        self._emit(f"  %.is_flt = icmp eq i8 %.st_val, {ACTOR_STATUS_FAULT}")
        self._emit("  br i1 %.is_flt, label %.ret_flt, label %.chk_wtick")
        self._emit(".ret_flt:")
        self._emit("  %.p_fc0 = getelementptr inbounds i8, ptr %ctx, i64 24")
        self._emit("  %.fc0 = load i32, ptr %.p_fc0, align 4")
        self._emit("  %.fc_neg = sub i32 0, %.fc0")
        self._emit("  ret i32 %.fc_neg")
        self._emit(".chk_wtick:")
        self._emit(f"  %.is_wt = icmp eq i8 %.st_val, {ACTOR_STATUS_WAIT_TICKS}")
        self._emit("  br i1 %.is_wt, label %.do_wtick, label %.chk_wuntil")
        self._emit(".do_wtick:")
        self._emit("  %.p_wrem = getelementptr inbounds i8, ptr %ctx, i64 4")
        self._emit("  %.wrem = load i32, ptr %.p_wrem, align 4")
        self._emit("  %.wrem_n = sub i32 %.wrem, 1")
        self._emit("  %.wrem_gt0 = icmp ugt i32 %.wrem_n, 0")
        self._emit("  br i1 %.wrem_gt0, label %.wt_keep, label %.wt_wake")
        self._emit(".wt_keep:")
        self._emit("  store i32 %.wrem_n, ptr %.p_wrem, align 4")
        self._emit(f"  ret i32 {ACTOR_RC_OK}")
        self._emit(".wt_wake:")
        self._emit(f"  store i8 {ACTOR_STATUS_RUNNING}, ptr %ctx, align 1")
        self._emit("  br label %.dispatch_pc")
        self._emit(".chk_wuntil:")
        self._emit(f"  %.is_wu = icmp eq i8 %.st_val, {ACTOR_STATUS_WAIT_UNTIL}")
        self._emit("  br i1 %.is_wu, label %.dispatch_poll, label %.dispatch_pc")

        self._emit(".dispatch_poll:")
        poll_cases = " ".join(f"i16 {pc}, label %.blk_{bid}" for pc, bid in sorted(self._poll_pc_to_bid.items()))
        self._emit(f"  switch i16 %.pc_val, label %.bad_pc [ {poll_cases} ]")

        self._emit(".dispatch_pc:")
        pc_cases = " ".join(f"i16 {pc}, label %.blk_{bid}" for pc, bid in sorted(self._pc_to_bid.items()))
        self._emit(f"  switch i16 %.pc_val, label %.bad_pc [ {pc_cases} ]")

        self._emit(".bad_pc:")
        self._emit_fault_return(ACTOR_FAULT_BAD_STATE, "0", "0")

        for b in self._blocks:
            # Reset intra-block Known-Bits bounds at each CFG basic block boundary (sound across merges/loops)
            self._block_var_bounds.clear()
            self._emit(f".blk_{b.bid}:")
            for s in b.stmts:
                self._emit_sync_stmt(s)
            kind = b.term[0]
            if kind == "jump":
                self._emit(f"  br label %.blk_{b.term[1]}")
            elif kind == "branch":
                cv = self._to_i1(self._compile_expr(b.term[1]))
                self._emit(f"  br i1 {cv.ssa}, label %.blk_{b.term[2]}, label %.blk_{b.term[3]}")
            elif kind == "for_init":
                cnt_var, start, hdr_bid = b.term[1], b.term[2], b.term[3]
                self._store_var(cnt_var, _const_val(start, i64), check_narrowing=False)
                self._emit(f"  br label %.blk_{hdr_bid}")
            elif kind == "for_hdr":
                cnt_var, loop_var, stop, step, body_bid, exit_bid = b.term[1:]
                cptr, _ = self._var_ptr_and_type(cnt_var)
                iv64 = self._next_ssa("fiv")
                self._emit(f"  {iv64} = load i64, ptr {cptr}, align 8")
                pred = "slt" if step > 0 else "sgt"
                cmp_v = self._next_ssa("fcmp")
                self._emit(f"  {cmp_v} = icmp {pred} i64 {iv64}, {stop}")
                bind_lbl = self._next_label("for_bind")
                self._emit(f"  br i1 {cmp_v}, label %{bind_lbl}, label %.blk_{exit_bid}")
                self._emit(f"{bind_lbl}:")
                iv32 = self._next_ssa("fiv32")
                self._emit(f"  {iv32} = trunc i64 {iv64} to i32")
                self._store_var(loop_var, _Val(ssa=iv32, dtype=i32), check_narrowing=False)
                self._emit(f"  br label %.blk_{body_bid}")
            elif kind == "for_latch":
                cnt_var, step, hdr_bid = b.term[1], b.term[2], b.term[3]
                cptr, _ = self._var_ptr_and_type(cnt_var)
                iv64 = self._next_ssa("fliv")
                iv_n = self._next_ssa("flin")
                self._emit(f"  {iv64} = load i64, ptr {cptr}, align 8")
                self._emit(f"  {iv_n} = add i64 {iv64}, {step}")
                self._emit(f"  store i64 {iv_n}, ptr {cptr}, align 8")
                self._emit(f"  br label %.blk_{hdr_bid}")
            elif kind == "suspend_tick":
                n_ticks, next_pc, _ = b.term[1:]
                p_pc = self._ctx_gep(2)
                p_wrem = self._ctx_gep(4)
                self._emit(f"  store i8 {ACTOR_STATUS_WAIT_TICKS}, ptr %ctx, align 1")
                self._emit(f"  store i16 {next_pc}, ptr {p_pc}, align 2")
                self._emit(f"  store i32 {n_ticks}, ptr {p_wrem}, align 4")
                self._emit(f"  ret i32 {ACTOR_RC_OK}")
            elif kind == "suspend_until":
                to_val, next_pc, _ = b.term[1:]
                p_pc = self._ctx_gep(2)
                p_wrem = self._ctx_gep(4)
                self._emit(f"  store i8 {ACTOR_STATUS_WAIT_UNTIL}, ptr %ctx, align 1")
                self._emit(f"  store i16 {next_pc}, ptr {p_pc}, align 2")
                self._emit(f"  store i32 {to_val}, ptr {p_wrem}, align 4")
                self._emit(f"  ret i32 {ACTOR_RC_OK}")
            elif kind == "wait_poll":
                cond_expr, orig_to, _, resume_bid = b.term[1:]
                cv = self._to_i1(self._compile_expr(cond_expr))
                hit_lbl = self._next_label("wp_hit")
                miss_lbl = self._next_label("wp_miss")
                to_lbl = self._next_label("wp_to")
                keep_lbl = self._next_label("wp_keep")
                self._emit(f"  br i1 {cv.ssa}, label %{hit_lbl}, label %{miss_lbl}")
                self._emit(f"{hit_lbl}:")
                self._emit(f"  store i8 {ACTOR_STATUS_RUNNING}, ptr %ctx, align 1")
                self._emit(f"  br label %.blk_{resume_bid}")
                self._emit(f"{miss_lbl}:")
                p_wr = self._ctx_gep(4)
                wr = self._next_ssa("wpr")
                wr_n = self._next_ssa("wprn")
                is_z = self._next_ssa("wpz")
                self._emit(f"  {wr} = load i32, ptr {p_wr}, align 4")
                self._emit(f"  {wr_n} = sub i32 {wr}, 1")
                self._emit(f"  {is_z} = icmp eq i32 {wr_n}, 0")
                self._emit(f"  br i1 {is_z}, label %{to_lbl}, label %{keep_lbl}")
                self._emit(f"{to_lbl}:")
                self._emit_fault_return(ACTOR_FAULT_TIMEOUT, str(orig_to), str(orig_to))
                self._emit(f"{keep_lbl}:")
                self._emit(f"  store i32 {wr_n}, ptr {p_wr}, align 4")
                self._emit(f"  ret i32 {ACTOR_RC_OK}")
            elif kind == "done":
                p_pc = self._ctx_gep(2)
                self._emit(f"  store i8 {ACTOR_STATUS_DONE}, ptr %ctx, align 1")
                self._emit(f"  store i16 {self._next_pc}, ptr {p_pc}, align 2")
                self._emit(f"  ret i32 {ACTOR_RC_DONE}")

        extra_sig = (", ptr %arr_ctx" if split_arrays else "") + (", ptr %rt_params" if self.runtime_param_count > 0 else "")
        lines = [
            f"define i32 @{self.name}_step(ptr %ctx, ptr %dut_in, ptr %dut_out{extra_sig}) {{",
            ".entry:",
            *self._allocas,
            *self._body,
            "}",
        ]
        self._split_arrays = False
        return "\n".join(lines)

    def compile(self) -> ActorModel:
        # 1. Static inlining of @seq_task calls + compile-time constant `if` pruning
        inliner = _HelperInliner(
            bus_param=self._bus_param,
            rng_param=self._rng_param,
            st_param=self._st_param,
            rt_params_param=self._rt_params_param,
            env=self.env,
            max_inline_depth=self.max_inline_depth,
            max_inlined_nodes=self.max_inlined_nodes,
            max_visited_callsites=self.max_visited_callsites,
        )
        flat_stmts = inliner.inline_stmts(self.func_ast.body, cur_env=self.env, depth=0)
        for ek, ev in inliner.extra_env.items():
            self.env.setdefault(ek, ev)
        flat_stmts = _prune_const_ifs_fixedpoint(flat_stmts, self.const_env) or [
            ast.copy_location(ast.Pass(), self.func_ast)
        ]

        # 2. Reject unsupported constructs & collect assigned locals (for shadowing over const_env)
        for s in flat_stmts:
            _check_unsupported_ast(s, self.name)
            for sub in ast.walk(s):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    self._assigned_locals.add(sub.id)

        # 3. Build CFG with first-class wait_poll nodes & verify sync loop budget
        self._build_cfg(flat_stmts)
        self._check_sync_loop_budget_cfg()

        # 4. Layout %ctx: [48B header | Registered Driven Outputs | Optional State | Lifted Locals | check_hits]
        cursor = ACTOR_STD_HEADER_BYTES
        for pf in self.ports:
            if pf.direction == "drive":
                cursor = (cursor + pf.align - 1) & ~(pf.align - 1)
                self._reg_drive_offsets[pf.name] = cursor
                cursor += pf.storage_bytes
        reg_end = cursor

        if self.state_cls is not None:
            self._state_layout = _layout_state(
                self.state_cls,
                self.env,
                align_to=4,
                start_offset=reg_end,
                max_array_len=self.max_array_len,
            )
            cursor = self._state_layout.state_bytes

        self._arr_offsets, gpu_array_bytes = _layout_actor_arrays(self._state_layout)
        scalar_cursor = reg_end
        if gpu_array_bytes > 0 and self.state_cls is not None:
            self._scalar_state_layout = _layout_state(
                self.state_cls,
                self.env,
                align_to=4,
                start_offset=reg_end,
                max_array_len=self.max_array_len,
                skip_arrays=True,
            )
            scalar_cursor = self._scalar_state_layout.state_bytes

        self._infer_var_types()
        self._check_definite_assignment()
        lifted_names = sorted(self._compute_lifted_vars())
        for vname in lifted_names:
            dt = self._var_types[vname]
            al = dt.align
            cursor = (cursor + al - 1) & ~(al - 1)
            self._lifted_vars[vname] = (cursor, dt)
            cursor += dt.storage_bytes
            if gpu_array_bytes > 0:
                scalar_cursor = (scalar_cursor + al - 1) & ~(al - 1)
                self._lifted_vars_split[vname] = (scalar_cursor, dt)
                scalar_cursor += dt.storage_bytes

        # 5. Emit step() (unified GPU + optional compact split-array GPU + optional CPU debug_log variant)
        step_ir_gpu = self._emit_step_variant(emit_debug_log=False, split_arrays=False, register_checks=True)
        step_ir_gpu_split = (
            self._emit_step_variant(emit_debug_log=False, split_arrays=True, register_checks=False)
            if gpu_array_bytes > 0
            else None
        )
        uses_debug = len(self.debug_log_tags) > 0
        step_ir_cpu = (
            self._emit_step_variant(emit_debug_log=True, split_arrays=False, register_checks=False)
            if uses_debug
            else None
        )

        # 6. Finalize unified and compact GPU scalar check_hits_offset, metric_deltas_offset & 16B aligned state_bytes
        if self.check_sites:
            self.check_hits_offset = (cursor + 3) & ~3
            cursor = self.check_hits_offset + 4 * len(self.check_sites)
        else:
            self.check_hits_offset = None
        if self.metric_names:
            self.metric_deltas_offset = (cursor + 7) & ~7
            cursor = self.metric_deltas_offset + 8 * len(self.metric_names)
        else:
            self.metric_deltas_offset = None
        self.state_bytes = (cursor + ACTOR_CTX_ALIGN - 1) & ~(ACTOR_CTX_ALIGN - 1)
        if self.state_bytes > self.max_actor_state_bytes:
            raise ValueError(
                f"RTLJ_MEM_ACTOR_BUDGET: {self._diag_context} state_bytes={self.state_bytes} exceeds "
                f"max_actor_state_bytes={self.max_actor_state_bytes}"
            )

        gpu_scalar_state_bytes = 0
        gpu_scalar_check_hits_offset: int | None = None
        gpu_scalar_metric_deltas_offset: int | None = None
        if gpu_array_bytes > 0:
            if self.check_sites:
                gpu_scalar_check_hits_offset = (scalar_cursor + 3) & ~3
                scalar_cursor = gpu_scalar_check_hits_offset + 4 * len(self.check_sites)
            if self.metric_names:
                gpu_scalar_metric_deltas_offset = (scalar_cursor + 7) & ~7
                scalar_cursor = gpu_scalar_metric_deltas_offset + 8 * len(self.metric_names)
            gpu_scalar_state_bytes = (scalar_cursor + ACTOR_CTX_ALIGN - 1) & ~(ACTOR_CTX_ALIGN - 1)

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

        # 7. Emit pure Moore void @<name>_drive(ptr %ctx, ptr %dut_in)
        #    (_reg_drive_offsets are identical in both unified and compact split layouts)
        drive_lines = [
            f"define void @{self.name}_drive(ptr %ctx, ptr %dut_in) {{",
            ".entry:",
        ]
        for idx, pf in enumerate(self.ports):
            if pf.direction != "drive":
                continue
            off = self._reg_drive_offsets[pf.name]
            sb_bits = pf.storage_bytes * 8
            drive_lines.append(f"  %.sp{idx} = getelementptr inbounds i8, ptr %ctx, i64 {off}")
            drive_lines.append(f"  %.sv{idx} = load i{sb_bits}, ptr %.sp{idx}, align {pf.align}")
            drive_lines.append(f"  %.dp{idx} = getelementptr inbounds i8, ptr %dut_in, i64 {pf.offset}")
            drive_lines.append(f"  store i{sb_bits} %.sv{idx}, ptr %.dp{idx}, align {pf.align}")
        drive_lines.append("  ret void")
        drive_lines.append("}")
        drive_ir = "\n".join(drive_lines)

        # 8. Emit unified & compact split init() + assemble modules
        init_ir, init_ir_split, const_globals, needs_memcpy = self._emit_actor_init_pair(
            unified_state_bytes=self.state_bytes,
            unified_state_layout=self._state_layout,
            scalar_state_bytes=gpu_scalar_state_bytes,
            scalar_state_layout=self._scalar_state_layout,
            gpu_array_bytes=gpu_array_bytes,
            arr_offsets=self._arr_offsets,
            reg_drive_offsets=self._reg_drive_offsets,
            ports=self.ports,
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
                drive_ir=drive_ir,
                step_ir=step_ir_gpu_split,
                const_globals=const_globals,
                needs_memcpy=needs_memcpy,
                include_cpu_log_decl=False,
            )
            if (step_ir_gpu_split is not None and init_ir_split is not None)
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
                detail=f"sequencer '{self.name}' array index out of bounds",
                actual_signed=True,
                expected_signed=False,
                payload_width=64,
            ),
            ActorFaultDesc(
                code=ACTOR_FAULT_TIMEOUT,
                name="timeout",
                kind="timeout",
                detail=f"sequencer '{self.name}' await_until timed out",
                actual_signed=False,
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
            is_sequencer=True,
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


def sequencer(
    *,
    name: str | None = None,
    drive_ports: Mapping[str, Any],
    observe_ports: Mapping[str, Any],
    state: type[State] | None = None,
    runtime_params: int = 0,
    max_array_len: int = DEFAULT_GPU_MAX_ARRAY_LEN,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
    max_inline_depth: int = DEFAULT_MAX_INLINE_DEPTH,
    max_inlined_nodes: int = DEFAULT_MAX_INLINED_NODES,
    max_visited_callsites: int = DEFAULT_MAX_VISITED_CALLSITES,
    max_sync_loop_iters: int = DEFAULT_MAX_SYNC_LOOP_ITERS,
    max_timeout: int = DEFAULT_MAX_TIMEOUT,
) -> Callable[[Callable[..., Any]], ActorModel]:
    """Compile a restricted Python `async def` control sequence into a 3-entry bare-metal ActorModel."""

    def _decorator(fn: Callable[..., Any]) -> ActorModel:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError("@sequencer can only decorate an 'async def' function")
        return _SequencerCompiler(
            fn,
            name=name,
            drive_ports=drive_ports,
            observe_ports=observe_ports,
            state_cls=state,
            runtime_params=runtime_params,
            max_array_len=max_array_len,
            max_actor_state_bytes=max_actor_state_bytes,
            max_inline_depth=max_inline_depth,
            max_inlined_nodes=max_inlined_nodes,
            max_visited_callsites=max_visited_callsites,
            max_sync_loop_iters=max_sync_loop_iters,
            max_timeout=max_timeout,
        ).compile()

    return _decorator
