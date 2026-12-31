"""Input distribution constraints & biased stimulus configuration.

Shared single source of truth for word/warp-kway/bitsliced LLVM IR emission,
manifest serialization, and Verilator C++ bit-exact parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

MID_RESET_STREAM_KEY = 0x52535431  # 'RST1'
RAND_INIT_C0 = 0x494E4954  # 'INIT'


@dataclass(frozen=True)
class InputConstraint:
    """Declarative per-port input distribution constraint."""

    kind: str  # "bias" | "sticky" | "enum" | "const"
    ones_prob: float = 0.5
    hold_cycles: int = 1
    values: tuple[int, ...] = ()
    value: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("bias", "sticky", "enum", "const"):
            raise ValueError(
                f"Unsupported InputConstraint kind {self.kind!r}; expected 'bias', 'sticky', 'enum', or 'const'"
            )
        if self.kind == "bias":
            if isinstance(self.ones_prob, bool) or not isinstance(self.ones_prob, (int, float)) or not math.isfinite(self.ones_prob) or not (0.0 <= self.ones_prob <= 1.0):
                raise ValueError(f"InputConstraint.bias ones_prob must be a finite float in [0.0, 1.0], got {self.ones_prob!r}")
        elif self.kind == "sticky":
            if isinstance(self.hold_cycles, bool) or not isinstance(self.hold_cycles, int) or self.hold_cycles < 1:
                raise ValueError(f"InputConstraint.sticky hold_cycles must be an int >= 1, got {self.hold_cycles!r}")
        elif self.kind == "enum":
            if not self.values:
                raise ValueError("InputConstraint.enum requires at least one legal value")
            for v in self.values:
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ValueError(f"InputConstraint.enum values must be ints >= 0, got {v!r}")
        elif self.kind == "const":
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0:
                raise ValueError(f"InputConstraint.const value must be an int >= 0, got {self.value!r}")

    @classmethod
    def bias(cls, ones_prob: float) -> InputConstraint:
        """Per-bit probability of 1 (supports dyadic 1/2^k, 1-1/2^k via zero-cost AND/OR, or 1-bit threshold)."""
        if isinstance(ones_prob, bool) or not isinstance(ones_prob, (int, float)):
            raise ValueError(f"InputConstraint.bias ones_prob must be a finite float in [0.0, 1.0], got {ones_prob!r}")
        return cls(kind="bias", ones_prob=float(ones_prob))

    @classmethod
    def sticky(cls, hold_cycles: int) -> InputConstraint:
        """Hold each random input value constant for `hold_cycles` consecutive cycles."""
        return cls(kind="sticky", hold_cycles=hold_cycles)

    @classmethod
    def enum(cls, values: Sequence[int]) -> InputConstraint:
        """Draw uniformly from a discrete set of legal values (e.g., valid opcodes)."""
        return cls(kind="enum", values=tuple(values))

    @classmethod
    def const(cls, value: int) -> InputConstraint:
        """Drive a constant value."""
        return cls(kind="const", value=value)

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "bias":
            return {"kind": "bias", "ones_prob": self.ones_prob}
        if self.kind == "sticky":
            return {"kind": "sticky", "hold_cycles": self.hold_cycles}
        if self.kind == "enum":
            return {"kind": "enum", "values": list(self.values)}
        return {"kind": "const", "value": self.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InputConstraint:
        if not isinstance(d, dict) or "kind" not in d:
            raise ValueError(f"InputConstraint must be a JSON object with 'kind', got {d!r}")
        k = str(d["kind"])
        if k == "bias":
            raw_p = d["ones_prob"]
            if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
                raise ValueError(f"InputConstraint.bias 'ones_prob' must be a number, got {raw_p!r}")
            return cls.bias(float(raw_p))
        if k == "sticky":
            raw_hc = d["hold_cycles"]
            if isinstance(raw_hc, bool) or not isinstance(raw_hc, int):
                raise ValueError(f"InputConstraint.sticky 'hold_cycles' must be an int, got {raw_hc!r}")
            return cls.sticky(raw_hc)
        if k == "enum":
            return cls.enum(d["values"])
        if k == "const":
            raw_v = d["value"]
            if isinstance(raw_v, bool) or not isinstance(raw_v, int):
                raise ValueError(f"InputConstraint.const 'value' must be an int, got {raw_v!r}")
            return cls.const(raw_v)
        raise ValueError(f"Unknown InputConstraint kind: {k!r}")


def dyadic_bias_spec(ones_prob: float) -> tuple[str, int] | None:
    """Return ('and', k) for 1/2^k or ('or', k) for 1 - 1/2^k (k in 2..6), else None."""
    if ones_prob <= 0.0 or ones_prob >= 1.0:
        return None
    for k in range(2, 7):
        if abs(ones_prob - (1.0 / (1 << k))) < 1e-6:
            return ("and", k)
        if abs(ones_prob - (1.0 - 1.0 / (1 << k))) < 1e-6:
            return ("or", k)
    return None


def emit_constrained_word_llvm(
    constraint: InputConstraint,
    width: int,
    stream_key: int,
    lines: list[str],
    next_ssa: Callable[[str], str],
    *,
    cyc_var: str = "%cyc",
    seed_var: str = "%base_seed",
    gid_var: str = "%gid",
) -> str:
    """Emit LLVM IR for a constrained input port of arbitrary `width`, returning an i<width> SSA value."""
    mask_w = (1 << width) - 1
    if constraint.kind == "const":
        c = next_ssa("ccst")
        lines.append(f"  {c} = or i{width} {constraint.value & mask_w}, 0")
        return c

    def _draw_u32(c0: str, c1: int) -> str:
        r = next_ssa("crng")
        lines.append(
            f"  {r} = call fastcc i32 @rtljet_philox4x32_10(i32 {c0}, i32 {c1 & 0xFFFFFFFF}, i32 {seed_var}, i32 {gid_var})"
        )
        return r

    def _assemble_u32_limbs(draw_fn: Callable[[int], str]) -> str:
        n_limbs = (width + 31) // 32
        if n_limbs == 1:
            r32 = draw_fn(0)
            if width == 32:
                return r32
            tr = next_ssa("ctr")
            lines.append(f"  {tr} = trunc i32 {r32} to i{width}")
            return tr
        acc = "0"
        for li in range(n_limbs):
            r32 = draw_fn(li)
            rem = min(32, width - li * 32)
            part = r32
            if rem < 32:
                m = (1 << rem) - 1
                pm = next_ssa("cmk")
                lines.append(f"  {pm} = and i32 {r32}, {m}")
                part = pm
            ext = next_ssa("cze")
            lines.append(f"  {ext} = zext i32 {part} to i{width}")
            if li > 0:
                sh = next_ssa("csh")
                lines.append(f"  {sh} = shl i{width} {ext}, {li * 32}")
                ext = sh
            if acc == "0":
                acc = ext
            else:
                o = next_ssa("cor")
                lines.append(f"  {o} = or i{width} {acc}, {ext}")
                acc = o
        return acc

    if constraint.kind == "sticky":
        eff_cyc = cyc_var
        if constraint.hold_cycles > 1:
            eff_cyc = next_ssa("scyc")
            lines.append(f"  {eff_cyc} = udiv i32 {cyc_var}, {constraint.hold_cycles}")
        return _assemble_u32_limbs(lambda li: _draw_u32(eff_cyc, stream_key + li * 1009))

    if constraint.kind == "enum":
        vals = constraint.values
        if len(vals) == 1:
            c = next_ssa("cenum")
            lines.append(f"  {c} = or i{width} {vals[0] & mask_w}, 0")
            return c
        r32 = _draw_u32(cyc_var, stream_key)
        idx = next_ssa("ceidx")
        lines.append(f"  {idx} = urem i32 {r32}, {len(vals)}")
        cur = str(vals[-1] & mask_w)
        for vi in range(len(vals) - 2, -1, -1):
            eq = next_ssa("ceeq")
            sel = next_ssa("cesel")
            lines.append(f"  {eq} = icmp eq i32 {idx}, {vi}")
            lines.append(f"  {sel} = select i1 {eq}, i{width} {vals[vi] & mask_w}, i{width} {cur}")
            cur = sel
        return cur

    # kind == "bias"
    p = constraint.ones_prob
    if p <= 0.0:
        c = next_ssa("cbz")
        lines.append(f"  {c} = or i{width} 0, 0")
        return c
    if p >= 1.0:
        c = next_ssa("cbo")
        lines.append(f"  {c} = or i{width} {mask_w}, 0")
        return c
    dyadic = dyadic_bias_spec(p)
    if dyadic is not None:
        op, k_words = dyadic

        def _draw_dyadic(li: int) -> str:
            acc = _draw_u32(cyc_var, stream_key + li * 1009)
            for ki in range(1, k_words):
                w_k = _draw_u32(cyc_var, stream_key + li * 1009 + ki * 7919)
                nxt = next_ssa("cbdy")
                lines.append(f"  {nxt} = {op} i32 {acc}, {w_k}")
                acc = nxt
            return acc

        return _assemble_u32_limbs(_draw_dyadic)

    thresh = min(0xFFFFFFFF, max(1, int(round(p * 4294967296.0))))
    if width == 1:
        r32 = _draw_u32(cyc_var, stream_key)
        cmp_v = next_ssa("cb1")
        lines.append(f"  {cmp_v} = icmp ult i32 {r32}, {thresh}")
        return cmp_v

    # General multi-bit arbitrary probability: per-bit threshold comparison
    acc = "0"
    for bi in range(width):
        r32 = _draw_u32(cyc_var, stream_key + bi * 1009)
        b1 = next_ssa("cbb")
        bz = next_ssa("cbz")
        lines.append(f"  {b1} = icmp ult i32 {r32}, {thresh}")
        lines.append(f"  {bz} = zext i1 {b1} to i{width}")
        term = bz
        if bi > 0:
            sh = next_ssa("cbs")
            lines.append(f"  {sh} = shl i{width} {bz}, {bi}")
            term = sh
        if acc == "0":
            acc = term
        else:
            o = next_ssa("cbo")
            lines.append(f"  {o} = or i{width} {acc}, {term}")
            acc = o
    return acc


def emit_constrained_word_cpp(
    name: str,
    width: int,
    constraint: InputConstraint,
    stream_key: int,
) -> str:
    """Emit Verilator C++ port drive code matching emit_constrained_word_llvm bit-for-bit."""
    mask_w = (1 << width) - 1
    if constraint.kind == "const":
        cval = constraint.value & mask_w
        if width <= 64:
            return f"      dut->{name} = UINT64_C({cval});"
        lines = []
        for li in range((width + 31) // 32):
            wv = (cval >> (li * 32)) & 0xFFFFFFFF
            lines.append(f"      dut->{name}[{li}] = 0x{wv:08x}u;")
        return "\n".join(lines)

    if constraint.kind == "enum":
        vals = constraint.values
        arr_vals = ", ".join(f"UINT64_C({v & mask_w})" for v in vals)
        if width <= 64:
            return (
                f"      {{ static const uint64_t _ev[] = {{{arr_vals}}}; "
                f"uint32_t _ei = rtljet_philox4x32_10(cyc, {stream_key & 0xFFFFFFFF}u, base_seed, inst_id) % {len(vals)}u; "
                f"dut->{name} = _ev[_ei]; }}"
            )
        nwords = (width + 31) // 32
        lines = [
            f"      {{ uint32_t _ei = rtljet_philox4x32_10(cyc, {stream_key & 0xFFFFFFFF}u, base_seed, inst_id) % {len(vals)}u;"
        ]
        for vi, v in enumerate(vals):
            mv = v & mask_w
            kw = "if" if vi == 0 else "else if"
            lines.append(f"        {kw} (_ei == {vi}u) {{")
            for li in range(nwords):
                wv = (mv >> (li * 32)) & 0xFFFFFFFF
                lines.append(f"          dut->{name}[{li}] = 0x{wv:08x}u;")
            lines.append("        }")
        lines.append("      }")
        return "\n".join(lines)

    def _assign_limb_expr(limb_expr_fn: Callable[[int], str]) -> str:
        if width <= 32:
            return f"      dut->{name} = ({limb_expr_fn(0)}) & 0x{mask_w:x}u;"
        if width <= 64:
            hi_mask = (1 << (width - 32)) - 1
            return (
                f"      dut->{name} = uint64_t({limb_expr_fn(0)}) | "
                f"(uint64_t(({limb_expr_fn(1)}) & 0x{hi_mask:x}u) << 32);"
            )
        lines = []
        for li in range((width + 31) // 32):
            cw = min(32, width - li * 32)
            cm = (1 << cw) - 1
            lines.append(f"      dut->{name}[{li}] = ({limb_expr_fn(li)}) & 0x{cm:x}u;")
        return "\n".join(lines)

    if constraint.kind == "sticky":
        ecyc = f"(cyc / {constraint.hold_cycles}u)" if constraint.hold_cycles > 1 else "cyc"
        return _assign_limb_expr(
            lambda li: f"rtljet_philox4x32_10({ecyc}, {(stream_key + li * 1009) & 0xFFFFFFFF}u, base_seed, inst_id)"
        )

    # kind == "bias"
    p = constraint.ones_prob
    if p <= 0.0:
        return emit_constrained_word_cpp(name, width, InputConstraint.const(0), stream_key)
    if p >= 1.0:
        return emit_constrained_word_cpp(name, width, InputConstraint.const(mask_w), stream_key)
    dyadic = dyadic_bias_spec(p)
    if dyadic is not None:
        op, k_words = dyadic
        cop = " & " if op == "and" else " | "

        def _dyadic_limb(li: int) -> str:
            parts = [
                f"rtljet_philox4x32_10(cyc, {(stream_key + li * 1009 + ki * 7919) & 0xFFFFFFFF}u, base_seed, inst_id)"
                for ki in range(k_words)
            ]
            return "(" + cop.join(parts) + ")"

        return _assign_limb_expr(_dyadic_limb)

    thresh = min(0xFFFFFFFF, max(1, int(round(p * 4294967296.0))))
    if width == 1:
        return (
            f"      dut->{name} = (rtljet_philox4x32_10(cyc, {stream_key & 0xFFFFFFFF}u, base_seed, inst_id) < {thresh}u) ? 1u : 0u;"
        )
    if width <= 64:
        ctype = "uint64_t" if width > 32 else "uint32_t"
        lines = [f"      {{ {ctype} _bv = 0;"]
        for bi in range(width):
            lines.append(
                f"        if (rtljet_philox4x32_10(cyc, {(stream_key + bi * 1009) & 0xFFFFFFFF}u, base_seed, inst_id) < {thresh}u) "
                f"_bv |= ({ctype}(1) << {bi});"
            )
        lines.append(f"        dut->{name} = _bv; }}")
        return "\n".join(lines)
    lines = []
    for li in range((width + 31) // 32):
        cw = min(32, width - li * 32)
        lines.append("      { uint32_t _wv = 0;")
        for b_off in range(cw):
            bi = li * 32 + b_off
            lines.append(
                f"        if (rtljet_philox4x32_10(cyc, {(stream_key + bi * 1009) & 0xFFFFFFFF}u, base_seed, inst_id) < {thresh}u) "
                f"_wv |= (1u << {b_off});"
            )
        lines.append(f"        dut->{name}[{li}] = _wv; }}")
    return "\n".join(lines)
