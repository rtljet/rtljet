"""Standard synchronous SRAM responder `@bfm` and protocol checks (`rtljet.stdlib.sram`)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from rtljet.stdlib._common import (
    attach_hold_assertion_and_cover,
    build_port_map,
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

_SRAM_BASE_PORTS = ("req", "we", "addr", "wdata", "ready", "rvalid", "rdata")


def sram_ports(
    prefix: str = "mem_",
    *,
    has_wstrb: bool = False,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a canonical port mapping for `make_sync_sram_bfm` (default `prefix='mem_'`)."""
    validate_bool_flag(has_wstrb, "has_wstrb")
    ports = list(_SRAM_BASE_PORTS)
    if has_wstrb:
        ports.append("wstrb")
    return build_port_map(ports, prefix=prefix, overrides=overrides)


def make_sync_sram_bfm(
    depth: int = 64,
    *,
    data_width: int = 32,
    addr_width: int = 32,
    init: int | Sequence[int] = 0,
    rd_latency: int = 1,
    stall_prob: float = 0.0,
    init_ready: int = 1,
    has_wstrb: bool = False,
    check_stall_hold: bool = True,
    name: str | None = None,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> ActorModel:
    """Create a synchronous SRAM responder `@bfm` with configurable 1..4 cycle read pipeline."""
    DEPTH = validate_int_range(depth, "depth", lo=1)
    DATA_W = validate_int_range(data_width, "data_width")
    DATA_T = scalar_type_for_width(DATA_W, allowed=(8, 16, 32, 64), param_name="data_width")
    ADDR_W = validate_int_range(addr_width, "addr_width", lo=1, hi=64)
    RD_LAT = validate_int_range(rd_latency, "rd_latency", lo=1, hi=4)
    STALL_THRESH = prob_to_u16_thresh(stall_prob, "stall_prob", allow_zero=True, allow_one=False)
    INIT_READY = validate_int_range(init_ready, "init_ready", lo=0, hi=1)
    HAS_WSTRB = validate_bool_flag(has_wstrb, "has_wstrb")
    CHECK_HOLD_FLAG = validate_bool_flag(check_stall_hold, "check_stall_hold")
    DO_CHECK_HOLD = 1 if (CHECK_HOLD_FLAG == 1 and (STALL_THRESH > 0 or INIT_READY == 0)) else 0

    INIT_MEM = normalize_array_init(init, DEPTH, DATA_W, param_name="init", exact_len=True)
    ADDR_T = u64 if ADDR_W > 32 else u32
    ADDR_IS_64 = 1 if ADDR_W > 32 else 0
    NUM_BYTES = DATA_W // 8
    PIPE_STAGES = RD_LAT - 1
    HAS_PIPE = 1 if PIPE_STAGES > 0 else 0
    HAS_PIPE_SHIFT = 1 if PIPE_STAGES > 1 else 0
    PIPE_LAST = PIPE_STAGES - 1 if PIPE_STAGES > 0 else 0

    model_name = name or f"SyncSramBfm_d{DEPTH}_w{DATA_W}_lat{RD_LAT}"
    max_arr_len = max(DEFAULT_GPU_MAX_ARRAY_LEN, DEPTH)

    if RD_LAT == 1:
        class _SramState(State):
            mem: Array[DATA_T, DEPTH] = INIT_MEM
            ready: u1 = INIT_READY
            rvalid: u1 = 0
            rdata: DATA_T = 0
            prev_stall: u1 = 0
            prev_we: u1 = 0
            prev_addr: ADDR_T = 0
            prev_wdata: DATA_T = 0
            prev_wstrb: u8 = 0
    else:
        class _SramState(State):
            mem: Array[DATA_T, DEPTH] = INIT_MEM
            pipe_v: Array[u1, PIPE_STAGES] = 0
            pipe_d: Array[DATA_T, PIPE_STAGES] = 0
            ready: u1 = INIT_READY
            rvalid: u1 = 0
            rdata: DATA_T = 0
            prev_stall: u1 = 0
            prev_we: u1 = 0
            prev_addr: ADDR_T = 0
            prev_wdata: DATA_T = 0
            prev_wstrb: u8 = 0

    obs_dict: dict[str, Any] = {
        "req": u1,
        "we": u1,
        "addr": ADDR_T,
        "wdata": DATA_T,
    }
    if HAS_WSTRB == 1:
        obs_dict["wstrb"] = u8

    @bfm(name=model_name, max_array_len=max_arr_len, max_actor_state_bytes=max_actor_state_bytes)
    class _SyncSramBfm:
        state: _SramState
        drive_ports = {
            "ready": (u1, INIT_READY),
            "rvalid": (u1, 0),
            "rdata": (DATA_T, 0),
        }
        observe_ports = obs_dict

        def drive(self, st: _SramState, out) -> None:
            out.ready = st.ready
            out.rvalid = st.rvalid
            out.rdata = st.rdata

        def step(self, st: _SramState, bus, rng) -> None:
            if DO_CHECK_HOLD == 1:
                check((st.prev_stall == 0) or (bus.req == 1), "sram_stall_req_hold")
                check((st.prev_stall == 0) or (bus.we == st.prev_we), "sram_stall_we_hold")
                check((st.prev_stall == 0) or (bus.addr == st.prev_addr), "sram_stall_addr_hold")
                check(
                    (st.prev_stall == 0) or (st.prev_we == 0) or (bus.wdata == st.prev_wdata),
                    "sram_stall_wdata_hold",
                )
                if HAS_WSTRB == 1:
                    check(
                        (st.prev_stall == 0) or (st.prev_we == 0) or (bus.wstrb == st.prev_wstrb),
                        "sram_stall_wstrb_hold",
                    )

            idx: u32 = u32(0)
            if ADDR_IS_64 == 1:
                idx = u32(u64(bus.addr) % u64(DEPTH))
            else:
                idx = u32(u32(bus.addr) % u32(DEPTH))

            is_fire: u1 = u1(1) if (bus.req == 1 and bus.ready == 1) else u1(0)
            is_wr: u1 = u1(1) if (is_fire == 1 and bus.we == 1) else u1(0)
            is_rd: u1 = u1(1) if (is_fire == 1 and bus.we == 0) else u1(0)

            rd_word: DATA_T = 0
            if is_rd == 1:
                rd_word = st.mem[idx]

            if is_wr == 1:
                if HAS_WSTRB == 1:
                    old64: u64 = u64(st.mem[idx])
                    new64: u64 = u64(bus.wdata)
                    sv: u32 = u32(bus.wstrb)
                    bmask: u64 = u64(0)
                    for bi in range(NUM_BYTES):
                        if ((sv >> u32(bi)) & u32(1)) != u32(0):
                            bmask = bmask | (u64(0xFF) << u64(bi * 8))
                    if bmask != u64(0):
                        st.mem[idx] = (old64 & (~bmask)) | (new64 & bmask)
                else:
                    st.mem[idx] = bus.wdata

            if HAS_PIPE == 0:
                st.rvalid = is_rd
                if is_rd == 1:
                    st.rdata = rd_word
            else:
                st.rvalid = st.pipe_v[PIPE_LAST]
                st.rdata = st.pipe_d[PIPE_LAST]
                if HAS_PIPE_SHIFT == 1:
                    for pk in range(PIPE_LAST, 0, -1):
                        st.pipe_v[pk] = st.pipe_v[pk - 1]
                        st.pipe_d[pk] = st.pipe_d[pk - 1]
                st.pipe_v[0] = is_rd
                st.pipe_d[0] = rd_word

            if DO_CHECK_HOLD == 1:
                if bus.req == 1 and bus.ready == 0:
                    st.prev_stall = u1(1)
                    st.prev_we = bus.we
                    st.prev_addr = bus.addr
                    st.prev_wdata = bus.wdata
                    if HAS_WSTRB == 1:
                        st.prev_wstrb = bus.wstrb
                else:
                    st.prev_stall = u1(0)

            if STALL_THRESH == 0:
                st.ready = u1(1)
            else:
                st.ready = u1(0) if ((rng.u32() & u32(0xFFFF)) < u32(STALL_THRESH)) else u1(1)

    return _SyncSramBfm


def attach_sram_protocol_checks(
    tb: Any,
    *,
    prefix: str = "mem_",
    has_wstrb: bool = False,
    overrides: Mapping[str, str] | None = None,
    name_prefix: str = "sram",
    no_reset: bool = False,
) -> None:
    """Attach anti-vacuity SRAM stall-hold assertions and exact antecedent coverpoints."""
    pmap = sram_ports(prefix, has_wstrb=has_wstrb, overrides=overrides)
    _, guard_2 = resolve_bench_reset_guard(tb, no_reset=no_reset)

    attach_hold_assertion_and_cover(
        tb,
        name=f"{name_prefix}_ctrl_hold",
        valid=pmap["req"],
        ready=pmap["ready"],
        stable_ports=(pmap["we"], pmap["addr"]),
        guard_2=guard_2,
    )
    wr_stable = [pmap["wdata"]]
    if has_wstrb:
        wr_stable.append(pmap["wstrb"])
    attach_hold_assertion_and_cover(
        tb,
        name=f"{name_prefix}_wr_hold",
        valid=pmap["req"],
        ready=pmap["ready"],
        stable_ports=wr_stable,
        guard_2=guard_2,
        extra_prev_cond=f"prev({pmap['we']})",
    )
