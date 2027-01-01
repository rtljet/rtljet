"""Compact boolean/comparison expression AST, parser, and arbitrary-width LLVM IR emitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping


@dataclass(frozen=True)
class Expr:
    """Base class for VerificationIR expressions."""


@dataclass(frozen=True)
class PortRef(Expr):
    name: str


@dataclass(frozen=True)
class PrevRef(Expr):
    name: str


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # "!" | "~" | "-"
    operand: Expr


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str  # "&&" | "||" | "->" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "&" | "|" | "^"
    left: Expr
    right: Expr


EXPR_UNARY_OPS: frozenset[str] = frozenset({"!", "~", "-"})
EXPR_LOGIC_OPS: frozenset[str] = frozenset({"&&", "||", "->"})
EXPR_CMP_OPS: frozenset[str] = frozenset({"==", "!=", "<", "<=", ">", ">="})
EXPR_BITWISE_OPS: frozenset[str] = frozenset({"&", "|", "^"})
EXPR_BINARY_OPS: frozenset[str] = EXPR_LOGIC_OPS | EXPR_CMP_OPS | EXPR_BITWISE_OPS


_TOKEN_SPECS = (
    ("&&", "AND"),
    ("||", "OR"),
    ("->", "IMP"),
    ("==", "EQ"),
    ("!=", "NE"),
    ("<=", "LE"),
    (">=", "GE"),
    ("<", "LT"),
    (">", "GT"),
    ("!", "LNOT"),
    ("~", "BNOT"),
    ("-", "MINUS"),
    ("&", "BAND"),
    ("|", "BOR"),
    ("^", "BXOR"),
    ("(", "LPAREN"),
    (")", "RPAREN"),
)


def _tokenize(src: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        matched = False
        for sym, kind in _TOKEN_SPECS:
            if src.startswith(sym, i):
                tokens.append((kind, sym))
                i += len(sym)
                matched = True
                break
        if matched:
            continue
        if ch.isdigit():
            j = i
            if src[i : i + 2].lower() in ("0x", "0b", "0o"):
                j += 2
                while j < n and (src[j].isalnum() or src[j] == "_"):
                    j += 1
            else:
                while j < n and (src[j].isdigit() or src[j] == "_"):
                    j += 1
            tokens.append(("INT", src[i:j]))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(("IDENT", src[i:j]))
            i = j
            continue
        raise ValueError(f"Unexpected character {ch!r} at position {i} in expression {src!r}")
    tokens.append(("EOF", ""))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], src: str) -> None:
        self.tokens = tokens
        self.src = src
        self.pos = 0

    def peek(self) -> tuple[str, str]:
        return self.tokens[self.pos]

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected is not None and tok[0] != expected:
            raise ValueError(f"Expected {expected}, got {tok[1]!r} in expression {self.src!r}")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        expr = self._parse_imp()
        if self.peek()[0] != "EOF":
            raise ValueError(f"Unexpected trailing token {self.peek()[1]!r} in expression {self.src!r}")
        return expr

    def _parse_imp(self) -> Expr:
        left = self._parse_or()
        if self.peek()[0] == "IMP":
            self.consume("IMP")
            right = self._parse_imp()
            return BinaryOp("->", left, right)
        return left

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self.peek()[0] == "OR":
            self.consume("OR")
            left = BinaryOp("||", left, self._parse_and())
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_bor()
        while self.peek()[0] == "AND":
            self.consume("AND")
            left = BinaryOp("&&", left, self._parse_bor())
        return left

    def _parse_bor(self) -> Expr:
        left = self._parse_bxor()
        while self.peek()[0] == "BOR":
            self.consume("BOR")
            left = BinaryOp("|", left, self._parse_bxor())
        return left

    def _parse_bxor(self) -> Expr:
        left = self._parse_band()
        while self.peek()[0] == "BXOR":
            self.consume("BXOR")
            left = BinaryOp("^", left, self._parse_band())
        return left

    def _parse_band(self) -> Expr:
        left = self._parse_cmp()
        while self.peek()[0] == "BAND":
            self.consume("BAND")
            left = BinaryOp("&", left, self._parse_cmp())
        return left

    def _parse_cmp(self) -> Expr:
        left = self._parse_unary()
        if self.peek()[0] in ("EQ", "NE", "LT", "LE", "GT", "GE"):
            _, op = self.consume()
            right = self._parse_unary()
            return BinaryOp(op, left, right)
        return left

    def _parse_unary(self) -> Expr:
        kind, op = self.peek()
        if kind in ("LNOT", "BNOT", "MINUS"):
            self.consume()
            sub = self._parse_unary()
            if kind == "MINUS" and isinstance(sub, IntLit):
                return IntLit(-sub.value)
            return UnaryOp(op, sub)
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        kind, val = self.peek()
        if kind == "LPAREN":
            self.consume("LPAREN")
            e = self._parse_imp()
            self.consume("RPAREN")
            return e
        if kind == "INT":
            self.consume("INT")
            return IntLit(int(val.replace("_", ""), 0))
        if kind == "IDENT":
            self.consume("IDENT")
            if val == "prev" and self.peek()[0] == "LPAREN":
                self.consume("LPAREN")
                _, pname = self.consume("IDENT")
                self.consume("RPAREN")
                return PrevRef(pname)
            if val == "true":
                return IntLit(1)
            if val == "false":
                return IntLit(0)
            return PortRef(val)
        raise ValueError(f"Unexpected token {val!r} in expression {self.src!r}")


def parse_expr(expr: str | Expr) -> Expr:
    """Parse a string expression into an Expr AST (or pass through an existing Expr)."""
    if isinstance(expr, Expr):
        return expr
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"Expression must be a non-empty string or Expr, got {expr!r}")
    tokens = _tokenize(expr)
    return _Parser(tokens, expr).parse()


def collect_ports(expr: Expr) -> tuple[set[str], set[str]]:
    """Return (current_ports, prev_ports) referenced by an Expr."""
    cur: set[str] = set()
    prev: set[str] = set()

    def _walk(node: Expr) -> None:
        if isinstance(node, PortRef):
            cur.add(node.name)
        elif isinstance(node, PrevRef):
            prev.add(node.name)
        elif isinstance(node, UnaryOp):
            _walk(node.operand)
        elif isinstance(node, BinaryOp):
            _walk(node.left)
            _walk(node.right)

    _walk(expr)
    return cur, prev


def expr_width(expr: Expr, port_widths: dict[str, int]) -> int:
    """Compute the bit width of an Expr given port widths."""
    if isinstance(expr, PortRef):
        return port_widths[expr.name]
    if isinstance(expr, PrevRef):
        return port_widths[expr.name]
    if isinstance(expr, IntLit):
        if expr.value < 0:
            return max(2, (-expr.value - 1).bit_length() + 1)
        return max(1, expr.value.bit_length())
    if isinstance(expr, UnaryOp):
        if expr.op == "!":
            return 1
        return expr_width(expr.operand, port_widths)
    if isinstance(expr, BinaryOp):
        if expr.op in ("&&", "||", "->", "==", "!=", "<", "<=", ">", ">="):
            return 1
        return max(expr_width(expr.left, port_widths), expr_width(expr.right, port_widths))
    raise TypeError(f"Unsupported Expr node: {expr!r}")


_ICMP_OPS_UNSIGNED = {
    "==": "eq",
    "!=": "ne",
    "<": "ult",
    "<=": "ule",
    ">": "ugt",
    ">=": "uge",
}

_ICMP_OPS_SIGNED = {
    "==": "eq",
    "!=": "ne",
    "<": "slt",
    "<=": "sle",
    ">": "sgt",
    ">=": "sge",
}


def _expr_is_signed(expr: Expr, port_signed: Mapping[str, bool] | None) -> bool:
    ps = port_signed or {}
    if isinstance(expr, (PortRef, PrevRef)):
        return bool(ps.get(expr.name, False))
    if isinstance(expr, IntLit):
        return expr.value < 0
    if isinstance(expr, UnaryOp):
        if expr.op == "-":
            return True
        if expr.op == "~":
            return _expr_is_signed(expr.operand, ps)
        return False
    return False


def emit_expr_ir(
    expr: Expr,
    *,
    get_port: Callable[[str], tuple[str, int]],
    get_prev: Callable[[str], tuple[str, int]],
    next_ssa: Callable[[str], str],
    lines: list[str],
    port_signed: Mapping[str, bool] | None = None,
) -> tuple[str, int]:
    """Emit arbitrary-width LLVM IR for an Expr (with signedness support), returning (ssa_val, width)."""

    def _to_i1(val: str, w: int) -> str:
        if w == 1:
            return val
        r = next_ssa("eb")
        lines.append(f"  {r} = icmp ne i{w} {val}, 0")
        return r

    def _extend(val: str, w: int, target_w: int, signed: bool) -> str:
        if w == target_w:
            return val
        r = next_ssa("esx" if signed else "ez")
        if w < target_w:
            op = "sext" if signed else "zext"
            lines.append(f"  {r} = {op} i{w} {val} to i{target_w}")
        else:
            lines.append(f"  {r} = trunc i{w} {val} to i{target_w}")
        return r

    if isinstance(expr, PortRef):
        return get_port(expr.name)
    if isinstance(expr, PrevRef):
        return get_prev(expr.name)
    if isinstance(expr, IntLit):
        if expr.value < 0:
            w = max(2, (-expr.value - 1).bit_length() + 1)
            return (str(expr.value), w)
        w = max(1, expr.value.bit_length())
        return (str(expr.value), w)
    if isinstance(expr, UnaryOp):
        v, w = emit_expr_ir(
            expr.operand,
            get_port=get_port,
            get_prev=get_prev,
            next_ssa=next_ssa,
            lines=lines,
            port_signed=port_signed,
        )
        if expr.op == "!":
            b = _to_i1(v, w)
            r = next_ssa("enot")
            lines.append(f"  {r} = xor i1 {b}, 1")
            return (r, 1)
        if expr.op == "~":
            r = next_ssa("ebnot")
            lines.append(f"  {r} = xor i{w} {v}, -1")
            return (r, w)
        if expr.op == "-":
            r = next_ssa("eneg")
            lines.append(f"  {r} = sub i{w} 0, {v}")
            return (r, w)
        raise ValueError(f"Unsupported unary op: {expr.op!r}")
    if isinstance(expr, BinaryOp):
        lv, lw = emit_expr_ir(
            expr.left,
            get_port=get_port,
            get_prev=get_prev,
            next_ssa=next_ssa,
            lines=lines,
            port_signed=port_signed,
        )
        rv, rw = emit_expr_ir(
            expr.right,
            get_port=get_port,
            get_prev=get_prev,
            next_ssa=next_ssa,
            lines=lines,
            port_signed=port_signed,
        )
        if expr.op in ("&&", "||", "->"):
            lb = _to_i1(lv, lw)
            rb = _to_i1(rv, rw)
            if expr.op == "&&":
                r = next_ssa("eand")
                lines.append(f"  {r} = and i1 {lb}, {rb}")
                return (r, 1)
            if expr.op == "||":
                r = next_ssa("eor")
                lines.append(f"  {r} = or i1 {lb}, {rb}")
                return (r, 1)
            nlb = next_ssa("enimp")
            r = next_ssa("eimp")
            lines.append(f"  {nlb} = xor i1 {lb}, 1")
            lines.append(f"  {r} = or i1 {nlb}, {rb}")
            return (r, 1)
        ls = _expr_is_signed(expr.left, port_signed)
        rs = _expr_is_signed(expr.right, port_signed)
        use_signed_cmp = expr.op in _ICMP_OPS_UNSIGNED and (ls or rs)
        if use_signed_cmp:
            # Ensure unsigned operand has an extra zero sign bit when promoted against signed operand
            eff_lw = lw if ls else (lw + 1)
            eff_rw = rw if rs else (rw + 1)
            w = max(eff_lw, eff_rw)
            l_ext = _extend(lv, lw, w, ls)
            r_ext = _extend(rv, rw, w, rs)
            pred = _ICMP_OPS_SIGNED[expr.op]
            r = next_ssa("ecmp")
            lines.append(f"  {r} = icmp {pred} i{w} {l_ext}, {r_ext}")
            return (r, 1)
        w = max(lw, rw)
        l_ext = _extend(lv, lw, w, ls)
        r_ext = _extend(rv, rw, w, rs)
        if expr.op in _ICMP_OPS_UNSIGNED:
            r = next_ssa("ecmp")
            lines.append(f"  {r} = icmp {_ICMP_OPS_UNSIGNED[expr.op]} i{w} {l_ext}, {r_ext}")
            return (r, 1)
        if expr.op in ("&", "|", "^"):
            op_map = {"&": "and", "|": "or", "^": "xor"}
            r = next_ssa("ebit")
            lines.append(f"  {r} = {op_map[expr.op]} i{w} {l_ext}, {r_ext}")
            return (r, w)
        raise ValueError(f"Unsupported binary op: {expr.op!r}")
    raise TypeError(f"Unsupported Expr node: {expr!r}")


def emit_cond_i1(
    expr: Expr,
    *,
    get_port: Callable[[str], tuple[str, int]],
    get_prev: Callable[[str], tuple[str, int]],
    next_ssa: Callable[[str], str],
    lines: list[str],
    port_signed: Mapping[str, bool] | None = None,
) -> str:
    """Emit an Expr as an i1 boolean SSA value."""
    v, w = emit_expr_ir(
        expr,
        get_port=get_port,
        get_prev=get_prev,
        next_ssa=next_ssa,
        lines=lines,
        port_signed=port_signed,
    )
    if w == 1:
        return v
    r = next_ssa("ec1")
    lines.append(f"  {r} = icmp ne i{w} {v}, 0")
    return r
