"""Standard AMBA APB3 (and APB4 `PSTRB`) master helpers, slave memory `@bfm`, and protocol checks (`rtljet.stdlib.apb3`)."""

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
from rtljet.verify.sequencer import await_until, seq_helper, tick

_APB3_BASE_PORTS = ("psel", "penable", "pwrite", "paddr", "pwdata", "pready", "prdata")


def apb3_ports(
    prefix: str = "",
    *,
    has_pstrb: bool = False,
    has_pslverr: bool = False,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a canonical port mapping for APB3/APB4 actors and protocol checks."""
    validate_bool_flag(has_pstrb, "has_pstrb")
    validate_bool_flag(has_pslverr, "has_pslverr")
    ports = list(_APB3_BASE_PORTS)
    if has_pstrb:
        ports.append("pstrb")
    if has_pslverr:
        ports.append("pslverr")
    return build_port_map(ports, prefix=prefix, overrides=overrides)


def apb3_master_ports(
    *,
    addr_width: int = 32,
    data_width: int = 32,
    has_pstrb: bool = False,
    has_pslverr: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(drive_ports, observe_ports)` dicts for an APB3/APB4 master `@sequencer`."""
    addr_t = carrier_type_for_width(addr_width, min_width=1, max_width=64, param_name="addr_width")
    data_t = scalar_type_for_width(data_width, allowed=(8, 16, 32, 64), param_name="data_width")
    validate_bool_flag(has_pstrb, "has_pstrb")
    validate_bool_flag(has_pslverr, "has_pslverr")

    drive: dict[str, Any] = {
        "psel": (u1, 0),
        "penable": (u1, 0),
        "pwrite": (u1, 0),
        "paddr": (addr_t, 0),
        "pwdata": (data_t, 0),
    }
    if has_pstrb:
        drive["pstrb"] = (u8, 0)

    observe: dict[str, Any] = {
        "pready": u1,
        "prdata": data_t,
    }
    if has_pslverr:
        observe["pslverr"] = u1
    return drive, observe


# =============================================================================
# 32-bit APB3 / APB4 Master @seq_helper Coroutines
# =============================================================================


@seq_helper
async def apb_write(bus, addr: u32, data: u32) -> None:
    """APB3 32-bit write (for `has_pstrb=False`); returns on the completing ACCESS step."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(1)
    bus.paddr = addr
    bus.pwdata = data
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    bus.psel = u1(0)
    bus.penable = u1(0)


@seq_helper
async def apb_write_strb(bus, addr: u32, data: u32, strb: u8) -> None:
    """APB4 32-bit strobed write (for `has_pstrb=True`); returns on the completing ACCESS step."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(1)
    bus.paddr = addr
    bus.pwdata = data
    bus.pstrb = strb
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    bus.psel = u1(0)
    bus.penable = u1(0)
    bus.pstrb = u8(0)


@seq_helper
async def apb_read(bus, addr: u32) -> u32:
    """APB3 32-bit read (for `has_pstrb=False`); returns on the completing ACCESS step."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(0)
    bus.paddr = addr
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    val: u32 = u32(bus.prdata)
    bus.psel = u1(0)
    bus.penable = u1(0)
    return val


@seq_helper
async def apb_read_strb(bus, addr: u32) -> u32:
    """APB4 32-bit read (for `has_pstrb=True`, driving `pstrb=0`); returns on the completing ACCESS step."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(0)
    bus.paddr = addr
    bus.pstrb = u8(0)
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    val: u32 = u32(bus.prdata)
    bus.psel = u1(0)
    bus.penable = u1(0)
    return val


@seq_helper
async def apb_poll(bus, addr: u32, mask: u32, expected: u32, max_polls: u32) -> u32:
    """Bounded APB3 32-bit polling loop (up to `min(max_polls, 64)` reads) with unconditional `apb_poll_hit`."""
    val: u32 = u32(0)
    matched: u1 = u1(0)
    for i in range(64):
        if u32(i) >= max_polls:
            break
        val = await apb_read(bus, addr)
        if (val & mask) == expected:
            matched = u1(1)
            break
        await tick(1)
    check(matched == u1(1), "apb_poll_hit")
    return val


# =============================================================================
# 64-bit Full-Width APB3 / APB4 Master @seq_helper Coroutines
# =============================================================================


@seq_helper
async def apb_write64(bus, addr: u64, data: u64) -> None:
    """APB3 full-width 64-bit write (for `has_pstrb=False`)."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(1)
    bus.paddr = addr
    bus.pwdata = data
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    bus.psel = u1(0)
    bus.penable = u1(0)


@seq_helper
async def apb_write64_strb(bus, addr: u64, data: u64, strb: u8) -> None:
    """APB4 full-width 64-bit strobed write (for `has_pstrb=True`)."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(1)
    bus.paddr = addr
    bus.pwdata = data
    bus.pstrb = strb
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    bus.psel = u1(0)
    bus.penable = u1(0)
    bus.pstrb = u8(0)


@seq_helper
async def apb_read64(bus, addr: u64) -> u64:
    """APB3 full-width 64-bit read (for `has_pstrb=False`)."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(0)
    bus.paddr = addr
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    val: u64 = u64(bus.prdata)
    bus.psel = u1(0)
    bus.penable = u1(0)
    return val


@seq_helper
async def apb_read64_strb(bus, addr: u64) -> u64:
    """APB4 full-width 64-bit read (for `has_pstrb=True`, driving `pstrb=0`)."""
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(0)
    bus.paddr = addr
    bus.pstrb = u8(0)
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=64)
    val: u64 = u64(bus.prdata)
    bus.psel = u1(0)
    bus.penable = u1(0)
    return val


# =============================================================================
# APB3 / APB4 Slave Memory @bfm Factory
# =============================================================================


def make_apb3_slave_mem_bfm(
    depth: int = 64,
    *,
    data_width: int = 32,
    addr_width: int = 32,
    addr_lsb: int = 2,
    init: int | Sequence[int] = 0,
    wait_cycles: int = 0,
    wait_prob: float = 0.0,
    has_pstrb: bool = False,
    has_pslverr: bool = False,
    slverr_word_idx: int = -1,
    check_protocol: bool = True,
    name: str | None = None,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> ActorModel:
    """Create a strict-Moore APB3/APB4 slave memory `@bfm` supporting 0-wait 2-cycle transfers."""
    DEPTH = validate_int_range(depth, "depth", lo=1)
    DATA_W = validate_int_range(data_width, "data_width")
    DATA_T = scalar_type_for_width(DATA_W, allowed=(8, 16, 32, 64), param_name="data_width")
    ADDR_W = validate_int_range(addr_width, "addr_width", lo=1, hi=64)
    ADDR_LSB = validate_int_range(addr_lsb, "addr_lsb", lo=0, hi=63)
    WAIT_CYCLES = validate_int_range(wait_cycles, "wait_cycles", lo=0, hi=16)
    WAIT_THRESH = prob_to_u16_thresh(wait_prob, "wait_prob", allow_zero=True, allow_one=False)
    HAS_PSTRB = validate_bool_flag(has_pstrb, "has_pstrb")
    HAS_PSLVERR = validate_bool_flag(has_pslverr, "has_pslverr")
    SLVERR_IDX = validate_int_range(slverr_word_idx, "slverr_word_idx", lo=-1)
    if SLVERR_IDX >= 0 and HAS_PSLVERR == 0:
        raise ValueError(
            "RTLJ_STDLIB_INVALID_PARAM: 'slverr_word_idx >= 0' requires has_pslverr=True"
        )
    DO_CHECK_PROTO = validate_bool_flag(check_protocol, "check_protocol")

    INIT_MEM = normalize_array_init(init, DEPTH, DATA_W, param_name="init", exact_len=True)
    ADDR_T = u64 if ADDR_W > 32 else u32
    NUM_BYTES = DATA_W // 8
    HAS_SLVERR_MATCH = 1 if (HAS_PSLVERR == 1 and SLVERR_IDX >= 0) else 0

    model_name = name or f"Apb3SlaveMemBfm_d{DEPTH}_w{DATA_W}_wt{WAIT_CYCLES}"
    max_arr_len = max(DEFAULT_GPU_MAX_ARRAY_LEN, DEPTH)

    class _ApbState(State):
        mem: Array[DATA_T, DEPTH] = INIT_MEM
        pready: u1 = 0
        prdata: DATA_T = 0
        pslverr: u1 = 0
        in_access: u1 = 0
        req_we: u1 = 0
        req_addr: ADDR_T = 0
        req_wdata: DATA_T = 0
        req_strb: u8 = 0
        req_idx: u32 = 0
        latched_rdata: DATA_T = 0
        latched_slverr: u1 = 0
        wait_rem: u32 = 0

    drv_dict: dict[str, Any] = {
        "pready": (u1, 0),
        "prdata": (DATA_T, 0),
    }
    if HAS_PSLVERR == 1:
        drv_dict["pslverr"] = (u1, 0)

    obs_dict: dict[str, Any] = {
        "psel": u1,
        "penable": u1,
        "pwrite": u1,
        "paddr": ADDR_T,
        "pwdata": DATA_T,
    }
    if HAS_PSTRB == 1:
        obs_dict["pstrb"] = u8

    @bfm(name=model_name, max_array_len=max_arr_len, max_actor_state_bytes=max_actor_state_bytes)
    class _Apb3SlaveMemBfm:
        state: _ApbState
        drive_ports = drv_dict
        observe_ports = obs_dict

        def drive(self, st: _ApbState, out) -> None:
            out.pready = st.pready
            out.prdata = st.prdata
            if HAS_PSLVERR == 1:
                out.pslverr = st.pslverr

        def step(self, st: _ApbState, bus, rng) -> None:
            # 1. Prior-to-branching unconditional hold checks on active ACCESS phase
            if DO_CHECK_PROTO == 1:
                check(
                    (st.in_access == 0) or (bus.psel == 1 and bus.penable == 1),
                    "apb3_access_ctrl_hold",
                )
                check(
                    (st.in_access == 0) or (bus.pwrite == st.req_we),
                    "apb3_access_pwrite_hold",
                )
                check(
                    (st.in_access == 0) or (bus.paddr == st.req_addr),
                    "apb3_access_paddr_hold",
                )
                check(
                    (st.in_access == 0) or (st.req_we == 0) or (bus.pwdata == st.req_wdata),
                    "apb3_access_pwdata_hold",
                )
                if HAS_PSTRB == 1:
                    check(
                        (st.in_access == 0) or (st.req_we == 0) or (bus.pstrb == st.req_strb),
                        "apb4_access_pstrb_hold",
                    )
                    check(
                        (st.in_access == 0) or (st.req_we == 1) or (bus.pstrb == u8(0)),
                        "apb4_read_pstrb_zero",
                    )
                    is_setup_rd: u1 = u1(1) if (
                        st.in_access == 0 and bus.psel == 1 and bus.penable == 0 and bus.pwrite == 0
                    ) else u1(0)
                    check(
                        (is_setup_rd == 0) or (bus.pstrb == u8(0)),
                        "apb4_setup_read_pstrb_zero",
                    )

            # 2. SETUP -> ACCESS transition or ACCESS completion/wait recovery
            if st.in_access == 0:
                if bus.psel == 1 and bus.penable == 0:
                    widx64: u64 = u64(bus.paddr) >> u64(ADDR_LSB)
                    widx: u32 = u32(widx64 % u64(DEPTH))
                    st.req_we = bus.pwrite
                    st.req_addr = bus.paddr
                    st.req_wdata = bus.pwdata
                    st.req_idx = widx
                    if HAS_PSTRB == 1:
                        st.req_strb = bus.pstrb
                    st.latched_rdata = st.mem[widx]
                    if HAS_SLVERR_MATCH == 1:
                        st.latched_slverr = u1(1) if (widx == u32(SLVERR_IDX)) else u1(0)
                    else:
                        st.latched_slverr = u1(0)
                    st.in_access = u1(1)

                    if WAIT_CYCLES == 0:
                        do_wait: u1 = u1(0)
                        if WAIT_THRESH > 0:
                            if (rng.u32() & u32(0xFFFF)) < u32(WAIT_THRESH):
                                do_wait = u1(1)
                        if do_wait == 0:
                            st.pready = u1(1)
                            st.prdata = st.latched_rdata
                            st.pslverr = st.latched_slverr
                            st.wait_rem = u32(0)
                        else:
                            st.pready = u1(0)
                            st.pslverr = u1(0)
                            st.wait_rem = u32(0)
                    else:
                        st.pready = u1(0)
                        st.pslverr = u1(0)
                        st.wait_rem = u32(WAIT_CYCLES)
                else:
                    st.pready = u1(0)
                    st.pslverr = u1(0)
            else:
                if st.pready == 1:
                    # Commit write strictly on sampled PSEL && PENABLE && PREADY
                    if bus.psel == 1 and bus.penable == 1 and st.req_we == 1 and st.latched_slverr == 0:
                        cidx: u32 = st.req_idx
                        if HAS_PSTRB == 1:
                            old64: u64 = u64(st.mem[cidx])
                            new64: u64 = u64(st.req_wdata)
                            sv: u32 = u32(st.req_strb)
                            bmask: u64 = u64(0)
                            for bi in range(NUM_BYTES):
                                if ((sv >> u32(bi)) & u32(1)) != u32(0):
                                    bmask = bmask | (u64(0xFF) << u64(bi * 8))
                            if bmask != u64(0):
                                st.mem[cidx] = (old64 & (~bmask)) | (new64 & bmask)
                        else:
                            st.mem[cidx] = st.req_wdata
                    st.in_access = u1(0)
                    st.pready = u1(0)
                    st.pslverr = u1(0)
                else:
                    if st.wait_rem > u32(1):
                        st.wait_rem = st.wait_rem - u32(1)
                    else:
                        st.wait_rem = u32(0)
                        do_wait2: u1 = u1(0)
                        if WAIT_THRESH > 0:
                            if (rng.u32() & u32(0xFFFF)) < u32(WAIT_THRESH):
                                do_wait2 = u1(1)
                        if do_wait2 == 0:
                            st.pready = u1(1)
                            st.prdata = st.latched_rdata
                            st.pslverr = st.latched_slverr

    return _Apb3SlaveMemBfm


def attach_apb3_protocol_checks(
    tb: Any,
    *,
    prefix: str = "",
    has_pstrb: bool = False,
    has_pslverr: bool = False,
    overrides: Mapping[str, str] | None = None,
    name_prefix: str = "apb3",
    no_reset: bool = False,
) -> None:
    """Attach anti-vacuity APB3/APB4 ACCESS wait-state hold assertions and exact antecedent coverpoints."""
    pmap = apb3_ports(prefix, has_pstrb=has_pstrb, has_pslverr=has_pslverr, overrides=overrides)
    _, guard_2 = resolve_bench_reset_guard(tb, no_reset=no_reset)

    attach_hold_assertion_and_cover(
        tb,
        name=f"{name_prefix}_access_ctrl_hold",
        valid=pmap["penable"],
        ready=pmap["pready"],
        stable_ports=(pmap["psel"], pmap["pwrite"], pmap["paddr"]),
        guard_2=guard_2,
        extra_prev_cond=f"prev({pmap['psel']})",
    )
    wr_stable = [pmap["pwdata"]]
    if has_pstrb:
        wr_stable.append(pmap["pstrb"])
    attach_hold_assertion_and_cover(
        tb,
        name=f"{name_prefix}_access_wr_hold",
        valid=pmap["penable"],
        ready=pmap["pready"],
        stable_ports=wr_stable,
        guard_2=guard_2,
        extra_prev_cond=f"prev({pmap['psel']}) && prev({pmap['pwrite']})",
    )
