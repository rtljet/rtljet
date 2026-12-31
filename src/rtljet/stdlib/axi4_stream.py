"""Standard AMBA AXI4-Stream Source/Sink `@bfm` factories and protocol checks (`rtljet.stdlib.axi4_stream`)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from rtljet.stdlib._common import (
    attach_hold_assertion_and_cover,
    build_port_map,
    carrier_type_for_width,
    normalize_array_init,
    prob_to_u16_thresh,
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
)
from rtljet.verify.kernel import DEFAULT_GPU_MAX_ARRAY_LEN, Array, State, u1, u8, u32, u64


def axis_ports(
    prefix: str = "",
    *,
    has_keep: bool = False,
    has_last: bool = True,
    has_user: bool = False,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a canonical port mapping shared by AXI4-Stream Source, Sink, and protocol checks."""
    validate_bool_flag(has_keep, "has_keep")
    validate_bool_flag(has_last, "has_last")
    validate_bool_flag(has_user, "has_user")
    ports: list[str] = ["tvalid", "tready", "tdata"]
    if has_keep:
        ports.append("tkeep")
    if has_last:
        ports.append("tlast")
    if has_user:
        ports.append("tuser")
    return build_port_map(ports, prefix=prefix, overrides=overrides)


def make_axis_source_bfm(
    *,
    data_width: int = 32,
    frame_len: int = 8,
    total_frames: int = 0,
    payload: Sequence[int] | None = None,
    bubble_prob: float = 0.0,
    has_keep: bool = False,
    has_last: bool = True,
    has_user: bool = False,
    user_width: int = 1,
    user_val: int = 0,
    name: str | None = None,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> ActorModel:
    """Create a strict-Moore AXI4-Stream frame generator Source `@bfm`."""
    DATA_W = validate_int_range(data_width, "data_width")
    DATA_T = scalar_type_for_width(DATA_W, allowed=(8, 16, 32, 64), param_name="data_width")
    FRAME_LEN = validate_int_range(frame_len, "frame_len", lo=1)
    TOTAL_FRAMES = validate_int_range(total_frames, "total_frames", lo=0)
    BUBBLE_THRESH = prob_to_u16_thresh(bubble_prob, "bubble_prob", allow_zero=True, allow_one=False)
    HAS_KEEP = validate_bool_flag(has_keep, "has_keep")
    HAS_LAST = validate_bool_flag(has_last, "has_last")
    HAS_USER = validate_bool_flag(has_user, "has_user")
    USER_W = validate_int_range(user_width, "user_width", lo=1, hi=32)
    USER_T = carrier_type_for_width(USER_W, min_width=1, max_width=32, param_name="user_width")
    USER_VAL = validate_int_range(user_val, "user_val", lo=0, hi=(1 << USER_W) - 1)

    HAS_PAYLOAD = 1 if payload is not None else 0
    if payload is not None:
        PAY_TUP = normalize_array_init(payload, 0, DATA_W, param_name="payload", exact_len=False)
        assert isinstance(PAY_TUP, tuple)
        PAY_LEN = len(PAY_TUP)
    else:
        PAY_TUP = 0
        PAY_LEN = 1

    DATA_IS_64 = 1 if DATA_W == 64 else 0
    KEEP_MASK = (1 << (DATA_W // 8)) - 1
    HAS_FINITE = 1 if TOTAL_FRAMES > 0 else 0

    model_name = name or f"AxisSourceBfm_w{DATA_W}_fl{FRAME_LEN}"
    max_arr_len = max(DEFAULT_GPU_MAX_ARRAY_LEN, PAY_LEN)

    if HAS_PAYLOAD == 1:
        class _AxisSrcState(State):
            pay: Array[DATA_T, PAY_LEN] = PAY_TUP
            tvalid: u1 = 0
            tdata: DATA_T = 0
            tkeep: u8 = KEEP_MASK
            tlast: u1 = 0
            tuser: USER_T = USER_VAL
            beat_idx: u32 = 0
            frame_idx: u32 = 0
            pay_idx: u32 = 0
            done: u1 = 0
    else:
        class _AxisSrcState(State):
            tvalid: u1 = 0
            tdata: DATA_T = 0
            tkeep: u8 = KEEP_MASK
            tlast: u1 = 0
            tuser: USER_T = USER_VAL
            beat_idx: u32 = 0
            frame_idx: u32 = 0
            done: u1 = 0

    drv_dict: dict[str, Any] = {
        "tvalid": (u1, 0),
        "tdata": (DATA_T, 0),
    }
    if HAS_KEEP == 1:
        drv_dict["tkeep"] = (u8, KEEP_MASK)
    if HAS_LAST == 1:
        drv_dict["tlast"] = (u1, 0)
    if HAS_USER == 1:
        drv_dict["tuser"] = (USER_T, USER_VAL)

    @bfm(name=model_name, max_array_len=max_arr_len, max_actor_state_bytes=max_actor_state_bytes)
    class _AxisSourceBfm:
        state: _AxisSrcState
        drive_ports = drv_dict
        observe_ports = {"tready": u1}

        def drive(self, st: _AxisSrcState, out) -> None:
            out.tvalid = st.tvalid
            out.tdata = st.tdata
            if HAS_KEEP == 1:
                out.tkeep = st.tkeep
            if HAS_LAST == 1:
                out.tlast = st.tlast
            if HAS_USER == 1:
                out.tuser = st.tuser

        def step(self, st: _AxisSrcState, bus, rng) -> None:
            # 1. Stall hold: if tvalid=1 and tready=0, hold all outputs unchanged
            if st.tvalid == 1 and bus.tready == 0:
                return

            # 2. Handshake accounting: advance beat/frame/payload indices ONLY on handshake
            if st.tvalid == 1 and bus.tready == 1:
                nxt_beat: u32 = st.beat_idx + u32(1)
                if nxt_beat == u32(FRAME_LEN):
                    st.beat_idx = u32(0)
                    st.frame_idx = st.frame_idx + u32(1)
                    if HAS_FINITE == 1:
                        if st.frame_idx >= u32(TOTAL_FRAMES):
                            st.done = u1(1)
                            st.tvalid = u1(0)
                else:
                    st.beat_idx = nxt_beat

                if HAS_PAYLOAD == 1:
                    nxt_p: u32 = st.pay_idx + u32(1)
                    if nxt_p == u32(PAY_LEN):
                        nxt_p = u32(0)
                    st.pay_idx = nxt_p

            # 3. Next-beat selection (strictly gated by st.done == 0 so finite streams never restart)
            if st.done == 1:
                st.tvalid = u1(0)
                return

            ins_bubble: u1 = u1(0)
            if BUBBLE_THRESH > 0:
                if (rng.u32() & u32(0xFFFF)) < u32(BUBBLE_THRESH):
                    ins_bubble = u1(1)

            if ins_bubble == 1:
                st.tvalid = u1(0)
            else:
                st.tvalid = u1(1)
                if HAS_PAYLOAD == 1:
                    st.tdata = st.pay[st.pay_idx]
                else:
                    if DATA_IS_64 == 1:
                        lo32: u64 = u64(rng.u32())
                        hi32: u64 = u64(rng.u32())
                        st.tdata = lo32 | (hi32 << u64(32))
                    else:
                        st.tdata = rng.u32()
                if HAS_KEEP == 1:
                    st.tkeep = u8(KEEP_MASK)
                if HAS_LAST == 1:
                    st.tlast = u1(1) if (st.beat_idx == u32(FRAME_LEN - 1)) else u1(0)
                if HAS_USER == 1:
                    st.tuser = USER_VAL

    return _AxisSourceBfm


def make_axis_sink_bfm(
    *,
    data_width: int = 32,
    ready_prob: float = 1.0,
    init_ready: int = 1,
    has_keep: bool = False,
    has_last: bool = True,
    has_user: bool = False,
    user_width: int = 1,
    expected_frame_len: int = 0,
    check_stall_hold: bool = True,
    name: str | None = None,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> ActorModel:
    """Create a strict-Moore AXI4-Stream Sink `@bfm` with random backpressure and early/missing `tlast` checks."""
    DATA_W = validate_int_range(data_width, "data_width")
    DATA_T = scalar_type_for_width(DATA_W, allowed=(8, 16, 32, 64), param_name="data_width")
    READY_THRESH = prob_to_u16_thresh(ready_prob, "ready_prob", allow_zero=False, allow_one=True)
    INIT_READY = validate_int_range(init_ready, "init_ready", lo=0, hi=1)
    HAS_KEEP = validate_bool_flag(has_keep, "has_keep")
    HAS_LAST = validate_bool_flag(has_last, "has_last")
    HAS_USER = validate_bool_flag(has_user, "has_user")
    USER_W = validate_int_range(user_width, "user_width", lo=1, hi=32)
    USER_T = carrier_type_for_width(USER_W, min_width=1, max_width=32, param_name="user_width")
    EXP_FLEN = validate_int_range(expected_frame_len, "expected_frame_len", lo=0)
    if EXP_FLEN > 0 and HAS_LAST == 0:
        raise ValueError(
            "RTLJ_STDLIB_INVALID_PARAM: 'expected_frame_len > 0' requires has_last=True"
        )
    CHECK_HOLD_FLAG = validate_bool_flag(check_stall_hold, "check_stall_hold")
    DO_CHECK_HOLD = 1 if (CHECK_HOLD_FLAG == 1 and (READY_THRESH < 65536 or INIT_READY == 0)) else 0
    DO_CHECK_FLEN = 1 if (EXP_FLEN > 0 and HAS_LAST == 1) else 0
    EXP_FLEN_M1 = EXP_FLEN - 1 if EXP_FLEN > 0 else 0

    model_name = name or f"AxisSinkBfm_w{DATA_W}"

    class _AxisSinkState(State):
        tready: u1 = INIT_READY
        beat_cnt: u32 = 0
        prev_stall: u1 = 0
        prev_tdata: DATA_T = 0
        prev_tkeep: u8 = 0
        prev_tlast: u1 = 0
        prev_tuser: USER_T = 0

    obs_dict: dict[str, Any] = {
        "tvalid": u1,
        "tdata": DATA_T,
    }
    if HAS_KEEP == 1:
        obs_dict["tkeep"] = u8
    if HAS_LAST == 1:
        obs_dict["tlast"] = u1
    if HAS_USER == 1:
        obs_dict["tuser"] = USER_T

    @bfm(name=model_name, max_actor_state_bytes=max_actor_state_bytes)
    class _AxisSinkBfm:
        state: _AxisSinkState
        drive_ports = {"tready": (u1, INIT_READY)}
        observe_ports = obs_dict

        def drive(self, st: _AxisSinkState, out) -> None:
            out.tready = st.tready

        def step(self, st: _AxisSinkState, bus, rng) -> None:
            if DO_CHECK_HOLD == 1:
                check((st.prev_stall == 0) or (bus.tvalid == 1), "axis_stall_valid_hold")
                check((st.prev_stall == 0) or (bus.tdata == st.prev_tdata), "axis_stall_tdata_hold")
                if HAS_KEEP == 1:
                    check((st.prev_stall == 0) or (bus.tkeep == st.prev_tkeep), "axis_stall_tkeep_hold")
                if HAS_LAST == 1:
                    check((st.prev_stall == 0) or (bus.tlast == st.prev_tlast), "axis_stall_tlast_hold")
                if HAS_USER == 1:
                    check((st.prev_stall == 0) or (bus.tuser == st.prev_tuser), "axis_stall_tuser_hold")

            accept: u1 = u1(1) if (bus.tvalid == 1 and bus.tready == 1) else u1(0)

            if DO_CHECK_FLEN == 1:
                exp_last: u1 = u1(1) if (st.beat_cnt == u32(EXP_FLEN_M1)) else u1(0)
                check((accept == 0) or (bus.tlast == exp_last), "axis_frame_len_ok")
                if accept == 1:
                    if st.beat_cnt == u32(EXP_FLEN_M1):
                        st.beat_cnt = u32(0)
                    else:
                        st.beat_cnt = st.beat_cnt + u32(1)

            if DO_CHECK_HOLD == 1:
                if bus.tvalid == 1 and bus.tready == 0:
                    st.prev_stall = u1(1)
                    st.prev_tdata = bus.tdata
                    if HAS_KEEP == 1:
                        st.prev_tkeep = bus.tkeep
                    if HAS_LAST == 1:
                        st.prev_tlast = bus.tlast
                    if HAS_USER == 1:
                        st.prev_tuser = bus.tuser
                else:
                    st.prev_stall = u1(0)

            if READY_THRESH == 65536:
                st.tready = u1(1)
            else:
                st.tready = u1(1) if ((rng.u32() & u32(0xFFFF)) < u32(READY_THRESH)) else u1(0)

    return _AxisSinkBfm


def attach_axis_protocol_checks(
    tb: Any,
    *,
    prefix: str = "",
    has_keep: bool = False,
    has_last: bool = True,
    has_user: bool = False,
    overrides: Mapping[str, str] | None = None,
    name_prefix: str = "axis",
    no_reset: bool = False,
) -> None:
    """Attach anti-vacuity AXI4-Stream hold assertion, stall antecedent cover, and frame-done cover."""
    pmap = axis_ports(
        prefix, has_keep=has_keep, has_last=has_last, has_user=has_user, overrides=overrides
    )
    guard_cur, guard_2 = resolve_bench_reset_guard(tb, no_reset=no_reset)

    stable: list[str] = [pmap["tdata"]]
    if has_keep:
        stable.append(pmap["tkeep"])
    if has_last:
        stable.append(pmap["tlast"])
    if has_user:
        stable.append(pmap["tuser"])

    attach_hold_assertion_and_cover(
        tb,
        name=f"{name_prefix}_hold",
        valid=pmap["tvalid"],
        ready=pmap["tready"],
        stable_ports=stable,
        guard_2=guard_2,
    )
    if has_last:
        fd_expr = f"{pmap['tvalid']} && {pmap['tready']} && {pmap['tlast']}"
        if guard_cur is not None:
            fd_expr = f"{guard_cur} && {fd_expr}"
        tb.cover(f"{name_prefix}_frame_done", fd_expr)
