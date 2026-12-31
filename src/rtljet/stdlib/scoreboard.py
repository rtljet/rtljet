"""Zero-heap passive FIFO scoreboard `@bfm` and generic valid/ready protocol checks (`rtljet.stdlib.scoreboard`)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from rtljet.stdlib._common import (
    attach_hold_assertion_and_cover,
    build_port_map,
    resolve_bench_reset_guard,
    scalar_type_for_width,
    validate_bool_flag,
    validate_int_range,
)
from rtljet.verify.actor import (
    DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
    ActorModel,
    bfm,
    check,
    check_eq,
)
from rtljet.verify.kernel import DEFAULT_GPU_MAX_ARRAY_LEN, Array, State, u1, u32, u64


def scoreboard_ports(
    *,
    in_prefix: str = "in_",
    out_prefix: str = "out_",
    has_in_ready: bool = True,
    has_out_ready: bool = True,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a canonical port mapping for `make_fifo_scoreboard_bfm`."""
    validate_bool_flag(has_in_ready, "has_in_ready")
    validate_bool_flag(has_out_ready, "has_out_ready")
    if not isinstance(in_prefix, str) or not isinstance(out_prefix, str):
        raise ValueError("RTLJ_STDLIB_INVALID_PARAM: 'in_prefix' and 'out_prefix' must be str")

    canonical: list[str] = ["in_valid", "in_data"]
    if has_in_ready:
        canonical.append("in_ready")
    canonical.extend(["out_valid", "out_data"])
    if has_out_ready:
        canonical.append("out_ready")

    base_map: dict[str, str] = {
        "in_valid": f"{in_prefix}valid",
        "in_data": f"{in_prefix}data",
        "out_valid": f"{out_prefix}valid",
        "out_data": f"{out_prefix}data",
    }
    if has_in_ready:
        base_map["in_ready"] = f"{in_prefix}ready"
    if has_out_ready:
        base_map["out_ready"] = f"{out_prefix}ready"

    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError(
            f"RTLJ_STDLIB_INVALID_PARAM: 'overrides' must be a mapping, got {type(overrides).__name__}"
        )
    merged = dict(base_map)
    if overrides is not None:
        merged.update(overrides)
    return build_port_map(canonical, prefix="", overrides=merged)


def make_fifo_scoreboard_bfm(
    *,
    data_width: int = 32,
    depth: int = 64,
    has_in_ready: bool = True,
    has_out_ready: bool = True,
    mask: int | None = None,
    xor_const: int = 0,
    add_const: int = 0,
    max_latency: int = 0,
    name: str | None = None,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> ActorModel:
    """Create a passive (`drive_ports={}`) in-order circular-buffer FIFO scoreboard `@bfm`.

    Supports same-cycle empty bypass (0-cycle comb/cut-through) and full-queue simultaneous
    push+pop exchange (including `depth=1`), plus optional per-entry timestamp `max_latency`.
    """
    DATA_W = validate_int_range(data_width, "data_width")
    DATA_T = scalar_type_for_width(DATA_W, allowed=(8, 16, 32, 64), param_name="data_width")
    DEPTH = validate_int_range(depth, "depth", lo=1, hi=256)
    HAS_IN_RDY = validate_bool_flag(has_in_ready, "has_in_ready")
    HAS_OUT_RDY = validate_bool_flag(has_out_ready, "has_out_ready")
    MAX_LAT = validate_int_range(max_latency, "max_latency", lo=0)
    HAS_LAT = 1 if MAX_LAT > 0 else 0

    full_mask = (1 << DATA_W) - 1
    MASK_VAL = full_mask if mask is None else validate_int_range(mask, "mask", lo=0, hi=full_mask)
    XOR_VAL = validate_int_range(xor_const, "xor_const", lo=0, hi=full_mask)
    ADD_VAL = validate_int_range(add_const, "add_const", lo=0, hi=full_mask)

    model_name = name or f"FifoScoreboardBfm_d{DEPTH}_w{DATA_W}"
    max_arr_len = max(DEFAULT_GPU_MAX_ARRAY_LEN, DEPTH)

    if HAS_LAT == 0:
        class _SbState(State):
            q: Array[DATA_T, DEPTH] = 0
            head: u32 = 0
            tail: u32 = 0
            count: u32 = 0
    else:
        class _SbState(State):
            q: Array[DATA_T, DEPTH] = 0
            ts: Array[u32, DEPTH] = 0
            head: u32 = 0
            tail: u32 = 0
            count: u32 = 0
            cyc: u32 = 0

    obs_dict: dict[str, Any] = {
        "in_valid": u1,
        "in_data": DATA_T,
        "out_valid": u1,
        "out_data": DATA_T,
    }
    if HAS_IN_RDY == 1:
        obs_dict["in_ready"] = u1
    if HAS_OUT_RDY == 1:
        obs_dict["out_ready"] = u1

    @bfm(name=model_name, max_array_len=max_arr_len, max_actor_state_bytes=max_actor_state_bytes)
    class _FifoScoreboardBfm:
        state: _SbState
        drive_ports: dict[str, Any] = {}
        observe_ports = obs_dict

        def drive(self, st: _SbState, out) -> None:
            pass

        def step(self, st: _SbState, bus, rng) -> None:
            do_push: u1 = u1(0)
            if HAS_IN_RDY == 1:
                if bus.in_valid == 1 and bus.in_ready == 1:
                    do_push = u1(1)
            else:
                if bus.in_valid == 1:
                    do_push = u1(1)

            do_pop: u1 = u1(0)
            if HAS_OUT_RDY == 1:
                if bus.out_valid == 1 and bus.out_ready == 1:
                    do_pop = u1(1)
            else:
                if bus.out_valid == 1:
                    do_pop = u1(1)

            exp_in64: u64 = (((u64(bus.in_data) & u64(MASK_VAL)) ^ u64(XOR_VAL)) + u64(ADD_VAL)) & u64(MASK_VAL)

            # Ordinary-cycle anti-vacuity checks evaluated before state update
            check(
                not (do_push == 1 and do_pop == 0 and st.count == u32(DEPTH)),
                "sb_no_overflow",
            )
            check(
                not (do_pop == 1 and do_push == 0 and st.count == u32(0)),
                "sb_no_underflow",
            )
            if HAS_LAT == 1:
                age_ok: u1 = u1(1)
                if st.count > u32(0):
                    age: u32 = u32(st.cyc - st.ts[st.head])
                    if age > u32(MAX_LAT):
                        age_ok = u1(0)
                check(age_ok == 1, "sb_latency_ok")

            # Single sb_data_match check_eq site selecting expected from pre-update snapshot
            if do_pop == 1:
                exp_pop64: u64 = exp_in64
                if st.count > u32(0):
                    exp_pop64 = u64(st.q[st.head])
                act_pop64: u64 = u64(bus.out_data) & u64(MASK_VAL)
                check_eq(act_pop64, exp_pop64, "sb_data_match")

            # Update queue: empty same-cycle bypass leaves queue empty; otherwise pop before push
            if do_pop == 1 and do_push == 1 and st.count == u32(0):
                pass
            else:
                if do_pop == 1 and st.count > u32(0):
                    nxt_head: u32 = st.head + u32(1)
                    if nxt_head == u32(DEPTH):
                        nxt_head = u32(0)
                    st.head = nxt_head
                    st.count = st.count - u32(1)
                if do_push == 1:
                    st.q[st.tail] = exp_in64
                    if HAS_LAT == 1:
                        st.ts[st.tail] = st.cyc
                    nxt_tail: u32 = st.tail + u32(1)
                    if nxt_tail == u32(DEPTH):
                        nxt_tail = u32(0)
                    st.tail = nxt_tail
                    st.count = st.count + u32(1)

            if HAS_LAT == 1:
                st.cyc = st.cyc + u32(1)

    return _FifoScoreboardBfm


def attach_valid_ready_checks(
    tb: Any,
    *,
    valid: str,
    ready: str,
    payload: Sequence[str] = (),
    name_prefix: str = "vr",
    no_reset: bool = False,
) -> None:
    """Attach anti-vacuity valid/ready handshake stability assertion and antecedent coverpoint."""
    if not isinstance(valid, str) or not valid or not isinstance(ready, str) or not ready:
        raise ValueError("RTLJ_STDLIB_INVALID_PARAM: 'valid' and 'ready' must be non-empty port names")
    _, guard_2 = resolve_bench_reset_guard(tb, no_reset=no_reset)
    attach_hold_assertion_and_cover(
        tb,
        name=f"{name_prefix}_hold",
        valid=valid,
        ready=ready,
        stable_ports=tuple(payload),
        guard_2=guard_2,
    )
