"""Shared validation, probability quantization, port mapping, and reset-guard helpers for `rtljet.stdlib`."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from rtljet.verify.kernel import ScalarType, u1, u8, u16, u32, u64

_SCALAR_BY_WIDTH: dict[int, ScalarType] = {
    8: u8,
    16: u16,
    32: u32,
    64: u64,
}


def validate_int_range(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be an int, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be <= {hi}, got {val}")
    return val


def validate_bool_flag(val: Any, name: str) -> int:
    if not isinstance(val, bool):
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be a bool, got {val!r}")
    return 1 if val else 0


def scalar_type_for_width(
    width: Any,
    *,
    allowed: Sequence[int] = (8, 16, 32, 64),
    param_name: str = "data_width",
) -> ScalarType:
    w = validate_int_range(width, param_name)
    if w not in allowed or w not in _SCALAR_BY_WIDTH:
        raise ValueError(
            f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}' must be one of {tuple(allowed)}, got {w}"
        )
    return _SCALAR_BY_WIDTH[w]


def carrier_type_for_width(
    width: Any,
    *,
    min_width: int = 1,
    max_width: int = 64,
    param_name: str = "addr_width",
) -> ScalarType:
    w = validate_int_range(width, param_name, lo=min_width, hi=max_width)
    if w == 1:
        return u1
    if w <= 8:
        return u8
    if w <= 16:
        return u16
    if w <= 32:
        return u32
    return u64


def prob_to_u16_thresh(
    prob: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_one: bool = True,
) -> int:
    """Quantize a probability in [0, 1] to a 16-bit integer threshold in [0, 65536].

    Interior probabilities (0.0 < p < 1.0) are strictly clamped to [1, 65535] so tiny
    non-zero readiness or near-1.0 stall probabilities never round to deadlock endpoints.
    """
    if isinstance(prob, bool) or not isinstance(prob, (int, float)):
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be a real number, got {prob!r}")
    p = float(prob)
    if math.isnan(p) or math.isinf(p):
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be finite, got {prob!r}")
    lo_cmp = p < 0.0 if allow_zero else p <= 0.0
    hi_cmp = p > 1.0 if allow_one else p >= 1.0
    if lo_cmp or hi_cmp:
        lb = "[" if allow_zero else "("
        rb = "]" if allow_one else ")"
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{name}' must be in {lb}0.0, 1.0{rb}, got {prob!r}")
    if p == 0.0:
        return 0
    if p == 1.0:
        return 65536
    raw = int(round(p * 65536.0))
    return max(1, min(65535, raw))


def normalize_array_init(
    init: Any,
    depth: int,
    data_width: int,
    *,
    param_name: str = "init",
    exact_len: bool = True,
) -> int | tuple[int, ...]:
    """Normalize scalar fill or sequence into `0` or an exact-length tuple of unsigned ints."""
    max_val = (1 << data_width) - 1
    if isinstance(init, int) and not isinstance(init, bool):
        if not exact_len:
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}' must be a non-empty sequence of ints, got {init!r}"
            )
        if not (0 <= init <= max_val):
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}' scalar value {init} out of range [0, {max_val}]"
            )
        return 0 if init == 0 else tuple(init for _ in range(depth))

    if isinstance(init, (str, bytes, bytearray)) or not isinstance(init, Sequence):
        raise ValueError(
            f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}' must be an int or sequence of ints, got {type(init).__name__}"
        )

    if exact_len:
        if len(init) != depth:
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}' length {len(init)} != depth {depth}"
            )
    else:
        if len(init) == 0:
            raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}' must be non-empty")

    out: list[int] = []
    for idx, v in enumerate(init):
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}[{idx}]' must be an int, got {v!r}"
            )
        if not (0 <= v <= max_val):
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: '{param_name}[{idx}]' value {v} out of range [0, {max_val}]"
            )
        out.append(v)

    if exact_len and all(v == 0 for v in out):
        return 0
    return tuple(out)


def build_port_map(
    canonical_ports: Sequence[str],
    *,
    prefix: str = "",
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    if not isinstance(prefix, str):
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: 'prefix' must be a str, got {prefix!r}")
    port_set = set(canonical_ports)
    pmap = {p: f"{prefix}{p}" for p in canonical_ports}
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: 'overrides' must be a mapping, got {type(overrides).__name__}"
            )
        unknown = sorted(set(overrides.keys()) - port_set)
        if unknown:
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: unknown port override key(s) {unknown}; "
                f"expected subset of {sorted(port_set)}"
            )
        for k, v in overrides.items():
            if not isinstance(v, str) or not v:
                raise ValueError(
                    f"RTLJ_STDLIB_INVALID_PARAM: override for '{k}' must be a non-empty str, got {v!r}"
                )
            pmap[k] = v
    return pmap


def resolve_bench_reset_guard(
    tb: Any,
    *,
    no_reset: bool = False,
) -> tuple[str | None, str | None]:
    """Derive active-cycle reset guards strictly from `tb.reset_port` / `tb.reset_active_low`.

    Returns `(not_rst_cur, not_rst_2)` where `not_rst_2` is safe for `expr.py` `prev(port)`:
    - active-low `rst_n`: `("rst_n", "(rst_n && prev(rst_n))")`
    - active-high `rst`:  `("!rst", "(!rst && !prev(rst))")`
    - `no_reset=True`:    `(None, None)` (requires `tb.reset_port is None`)
    """
    if not isinstance(no_reset, bool):
        raise ValueError(f"RTLJ_STDLIB_INVALID_PARAM: 'no_reset' must be a bool, got {no_reset!r}")
    rst_port = getattr(tb, "reset_port", None)
    rst_alow = getattr(tb, "reset_active_low", None)
    if no_reset:
        if rst_port is not None:
            raise ValueError(
                f"RTLJ_STDLIB_INVALID_PARAM: no_reset=True conflicts with Bench.reset_port={rst_port!r}"
            )
        return None, None
    if not rst_port or not isinstance(rst_alow, bool):
        raise ValueError(
            "RTLJ_STDLIB_INVALID_PARAM: protocol check attachment requires explicit Bench(reset_port=..., "
            "reset_active_low=True|False) to guarantee alignment with the runner's effective reset "
            "(or pass no_reset=True if the DUT has no reset pin)."
        )
    rst = str(rst_port)
    if rst_alow:
        return rst, f"({rst} && prev({rst}))"
    return f"!{rst}", f"(!{rst} && !prev({rst}))"


def attach_hold_assertion_and_cover(
    tb: Any,
    *,
    name: str,
    valid: str,
    ready: str,
    stable_ports: Sequence[str],
    guard_2: str | None,
    extra_prev_cond: str | None = None,
) -> None:
    """Attach an anti-vacuity implication hold assertion (`when=None`) and exact antecedent coverpoint."""
    ant_parts: list[str] = []
    if guard_2 is not None:
        ant_parts.append(guard_2)
    ant_parts.append(f"prev({valid})")
    ant_parts.append(f"!prev({ready})")
    if extra_prev_cond is not None:
        ant_parts.append(extra_prev_cond)
    antecedent = " && ".join(ant_parts)

    cons_parts = [valid] + [f"({p} == prev({p}))" for p in stable_ports]
    consequent = " && ".join(cons_parts)

    tb.assert_always(name, f"({antecedent}) -> ({consequent})")
    tb.cover(f"{name}_stall", antecedent)
