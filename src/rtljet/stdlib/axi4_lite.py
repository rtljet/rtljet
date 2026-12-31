"""Standard AMBA AXI4-Lite 5-channel decoupled master helpers, slave `@bfm`, and protocol checks (`rtljet.stdlib.axi4_lite`)."""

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
    check_eq,
)
from rtljet.verify.kernel import DEFAULT_GPU_MAX_ARRAY_LEN, Array, State, u1, u8, u32, u64
from rtljet.verify.sequencer import await_until, seq_helper, tick

_AXIL_PORTS = (
    "awvalid",
    "awready",
    "awaddr",
    "wvalid",
    "wready",
    "wdata",
    "wstrb",
    "bvalid",
    "bready",
    "bresp",
    "arvalid",
    "arready",
    "araddr",
    "rvalid",
    "rready",
    "rdata",
    "rresp",
)


def axi4_lite_ports(
    prefix: str = "",
    *,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a canonical 17-pin port mapping for AXI4-Lite actors and protocol checks."""
    return build_port_map(_AXIL_PORTS, prefix=prefix, overrides=overrides)


def axi4_lite_master_ports(
    *,
    addr_width: int = 32,
    data_width: int = 32,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(drive_ports, observe_ports)` dicts for an AXI4-Lite master `@sequencer`."""
    addr_t = carrier_type_for_width(addr_width, min_width=1, max_width=64, param_name="addr_width")
    data_t = scalar_type_for_width(data_width, allowed=(32, 64), param_name="data_width")
    strb_init = 0xFF if data_width == 64 else 0xF

    drive: dict[str, Any] = {
        "awvalid": (u1, 0),
        "awaddr": (addr_t, 0),
        "wvalid": (u1, 0),
        "wdata": (data_t, 0),
        "wstrb": (u8, strb_init),
        "bready": (u1, 0),
        "arvalid": (u1, 0),
        "araddr": (addr_t, 0),
        "rready": (u1, 0),
    }
    observe: dict[str, Any] = {
        "awready": u1,
        "wready": u1,
        "bvalid": u1,
        "bresp": u8,
        "arready": u1,
        "rvalid": u1,
        "rdata": data_t,
        "rresp": u8,
    }
    return drive, observe


# =============================================================================
# 32-bit AXI4-Lite Master @seq_helper Coroutines (Deadlock-Free Dual-Channel)
# =============================================================================


@seq_helper
async def axil_write_skewed(bus, addr: u32, data: u32, strb: u8, skew: u32) -> None:
    """Deadlock-free 32-bit AXI4-Lite write (`skew=0` simultaneous, `1` AW-leads-W by 1 cyc, `2` W-leads-AW by 1 cyc)."""
    aw_done: u1 = u1(0)
    w_done: u1 = u1(0)
    bus.awaddr = addr
    bus.wdata = data
    bus.wstrb = strb

    if skew == u32(1):
        bus.awvalid = u1(1)
        bus.wvalid = u1(0)
        await tick(1)
        if bus.awready == 1:
            aw_done = u1(1)
            bus.awvalid = u1(0)
        bus.wvalid = u1(1)
    elif skew == u32(2):
        bus.wvalid = u1(1)
        bus.awvalid = u1(0)
        await tick(1)
        if bus.wready == 1:
            w_done = u1(1)
            bus.wvalid = u1(0)
        bus.awvalid = u1(1)
    else:
        bus.awvalid = u1(1)
        bus.wvalid = u1(1)

    for _ in range(64):
        await tick(1)
        if aw_done == 0 and bus.awready == 1:
            aw_done = u1(1)
            bus.awvalid = u1(0)
        if w_done == 0 and bus.wready == 1:
            w_done = u1(1)
            bus.wvalid = u1(0)
        if aw_done == 1 and w_done == 1:
            break

    bus.awvalid = u1(0)
    bus.wvalid = u1(0)
    check(aw_done == u1(1) and w_done == u1(1), "axil_aw_w_handshake_ok")

    bus.bready = u1(1)
    await await_until(bus.bvalid == 1, timeout=96)
    check_eq(bus.bresp, u8(0), "axil_bresp_ok")
    bus.bready = u1(0)


@seq_helper
async def axil_write(bus, addr: u32, data: u32, strb: u8) -> None:
    """Simultaneous 32-bit AXI4-Lite write with independent AW/W handshake tracking."""
    await axil_write_skewed(bus, addr, data, strb, u32(0))


@seq_helper
async def axil_read(bus, addr: u32) -> u32:
    """32-bit AXI4-Lite read checking `rresp == OKAY (0)`."""
    bus.araddr = addr
    bus.arvalid = u1(1)
    await await_until(bus.arready == 1, timeout=64)
    bus.arvalid = u1(0)

    bus.rready = u1(1)
    await await_until(bus.rvalid == 1, timeout=96)
    got: u32 = u32(bus.rdata)
    check_eq(bus.rresp, u8(0), "axil_rresp_ok")
    bus.rready = u1(0)
    return got


# =============================================================================
# 64-bit Full-Width AXI4-Lite Master @seq_helper Coroutines
# =============================================================================


@seq_helper
async def axil_write64_skewed(bus, addr: u64, data: u64, strb: u8, skew: u32) -> None:
    """Deadlock-free 64-bit full-width AXI4-Lite write."""
    aw_done: u1 = u1(0)
    w_done: u1 = u1(0)
    bus.awaddr = addr
    bus.wdata = data
    bus.wstrb = strb

    if skew == u32(1):
        bus.awvalid = u1(1)
        bus.wvalid = u1(0)
        await tick(1)
        if bus.awready == 1:
            aw_done = u1(1)
            bus.awvalid = u1(0)
        bus.wvalid = u1(1)
    elif skew == u32(2):
        bus.wvalid = u1(1)
        bus.awvalid = u1(0)
        await tick(1)
        if bus.wready == 1:
            w_done = u1(1)
            bus.wvalid = u1(0)
        bus.awvalid = u1(1)
    else:
        bus.awvalid = u1(1)
        bus.wvalid = u1(1)

    for _ in range(64):
        await tick(1)
        if aw_done == 0 and bus.awready == 1:
            aw_done = u1(1)
            bus.awvalid = u1(0)
        if w_done == 0 and bus.wready == 1:
            w_done = u1(1)
            bus.wvalid = u1(0)
        if aw_done == 1 and w_done == 1:
            break

    bus.awvalid = u1(0)
    bus.wvalid = u1(0)
    check(aw_done == u1(1) and w_done == u1(1), "axil_aw_w_handshake_ok")

    bus.bready = u1(1)
    await await_until(bus.bvalid == 1, timeout=96)
    check_eq(bus.bresp, u8(0), "axil_bresp_ok")
    bus.bready = u1(0)


@seq_helper
async def axil_write64(bus, addr: u64, data: u64, strb: u8) -> None:
    """Simultaneous 64-bit full-width AXI4-Lite write."""
    await axil_write64_skewed(bus, addr, data, strb, u32(0))


@seq_helper
async def axil_read64(bus, addr: u64) -> u64:
    """64-bit full-width AXI4-Lite read checking `rresp == OKAY (0)`."""
    bus.araddr = addr
    bus.arvalid = u1(1)
    await await_until(bus.arready == 1, timeout=64)
    bus.arvalid = u1(0)

    bus.rready = u1(1)
    await await_until(bus.rvalid == 1, timeout=96)
    got: u64 = u64(bus.rdata)
    check_eq(bus.rresp, u8(0), "axil_rresp_ok")
    bus.rready = u1(0)
    return got


# =============================================================================
# 5-Channel Decoupled AXI4-Lite Slave Memory @bfm Factory
# =============================================================================


def make_axi4_lite_slave_bfm(
    depth: int = 64,
    *,
    data_width: int = 32,
    addr_width: int = 32,
    addr_lsb: int | None = None,
    init: int | Sequence[int] = 0,
    aw_ready_prob: float = 1.0,
    w_ready_prob: float = 1.0,
    ar_ready_prob: float = 1.0,
    resp_latency: int = 0,
    slverr_word_min: int = -1,
    check_stall_hold: bool = True,
    name: str | None = None,
    max_actor_state_bytes: int = DEFAULT_GPU_MAX_ACTOR_STATE_BYTES,
) -> ActorModel:
    """Create a strict-Moore 5-channel decoupled AXI4-Lite slave memory `@bfm`.

    - Strictly enforces 1-slot capacity per request/response channel (no combinational bypass).
    - Same-cycle AR handshake and write commit to the same word follows Read-Before-Write.
    - `resp_latency=0` asserts `bvalid`/`rvalid` on cycle `n + 1`; `resp_latency=L` asserts on `n + 1 + L`.
    """
    DEPTH = validate_int_range(depth, "depth", lo=1)
    DATA_W = validate_int_range(data_width, "data_width")
    DATA_T = scalar_type_for_width(DATA_W, allowed=(32, 64), param_name="data_width")
    ADDR_W = validate_int_range(addr_width, "addr_width", lo=1, hi=64)
    default_lsb = 3 if DATA_W == 64 else 2
    ADDR_LSB = default_lsb if addr_lsb is None else validate_int_range(addr_lsb, "addr_lsb", lo=0, hi=63)
    AW_THRESH = prob_to_u16_thresh(aw_ready_prob, "aw_ready_prob", allow_zero=False, allow_one=True)
    W_THRESH = prob_to_u16_thresh(w_ready_prob, "w_ready_prob", allow_zero=False, allow_one=True)
    AR_THRESH = prob_to_u16_thresh(ar_ready_prob, "ar_ready_prob", allow_zero=False, allow_one=True)
    RESP_LAT = validate_int_range(resp_latency, "resp_latency", lo=0, hi=8)
    SLVERR_MIN = validate_int_range(slverr_word_min, "slverr_word_min", lo=-1)
    DO_CHECK_HOLD = validate_bool_flag(check_stall_hold, "check_stall_hold")

    INIT_MEM = normalize_array_init(init, DEPTH, DATA_W, param_name="init", exact_len=True)
    ADDR_T = u64 if ADDR_W > 32 else u32
    NUM_BYTES = DATA_W // 8
    INIT_AW_RDY = 1 if AW_THRESH == 65536 else 0
    INIT_W_RDY = 1 if W_THRESH == 65536 else 0
    INIT_AR_RDY = 1 if AR_THRESH == 65536 else 0
    HAS_SLVERR = 1 if SLVERR_MIN >= 0 else 0

    model_name = name or f"Axi4LiteSlaveBfm_d{DEPTH}_w{DATA_W}"
    max_arr_len = max(DEFAULT_GPU_MAX_ARRAY_LEN, DEPTH)

    class _AxilSlaveState(State):
        mem: Array[DATA_T, DEPTH] = INIT_MEM
        awready: u1 = INIT_AW_RDY
        wready: u1 = INIT_W_RDY
        bvalid: u1 = 0
        bresp: u8 = 0
        arready: u1 = INIT_AR_RDY
        rvalid: u1 = 0
        rdata: DATA_T = 0
        rresp: u8 = 0

        aw_latched: u1 = 0
        aw_addr_q: ADDR_T = 0
        w_latched: u1 = 0
        w_data_q: DATA_T = 0
        w_strb_q: u8 = 0

        b_delay: u32 = 0
        b_pend_resp: u8 = 0
        r_delay: u32 = 0
        r_pend_data: DATA_T = 0
        r_pend_resp: u8 = 0

        prev_aw_stall: u1 = 0
        prev_aw_addr: ADDR_T = 0
        prev_w_stall: u1 = 0
        prev_w_data: DATA_T = 0
        prev_w_strb: u8 = 0
        prev_ar_stall: u1 = 0
        prev_ar_addr: ADDR_T = 0

    @bfm(name=model_name, max_array_len=max_arr_len, max_actor_state_bytes=max_actor_state_bytes)
    class _Axi4LiteSlaveBfm:
        state: _AxilSlaveState
        drive_ports = {
            "awready": (u1, INIT_AW_RDY),
            "wready": (u1, INIT_W_RDY),
            "bvalid": (u1, 0),
            "bresp": (u8, 0),
            "arready": (u1, INIT_AR_RDY),
            "rvalid": (u1, 0),
            "rdata": (DATA_T, 0),
            "rresp": (u8, 0),
        }
        observe_ports = {
            "awvalid": u1,
            "awaddr": ADDR_T,
            "wvalid": u1,
            "wdata": DATA_T,
            "wstrb": u8,
            "bready": u1,
            "arvalid": u1,
            "araddr": ADDR_T,
            "rready": u1,
        }

        def drive(self, st: _AxilSlaveState, out) -> None:
            out.awready = st.awready
            out.wready = st.wready
            out.bvalid = st.bvalid
            out.bresp = st.bresp
            out.arready = st.arready
            out.rvalid = st.rvalid
            out.rdata = st.rdata
            out.rresp = st.rresp

        def step(self, st: _AxilSlaveState, bus, rng) -> None:
            # 1. Ordinary-cycle anti-vacuity hold checks on AW/W/AR
            if DO_CHECK_HOLD == 1:
                check((st.prev_aw_stall == 0) or (bus.awvalid == 1), "axil_aw_stall_valid_hold")
                check((st.prev_aw_stall == 0) or (bus.awaddr == st.prev_aw_addr), "axil_aw_stall_addr_hold")
                check((st.prev_w_stall == 0) or (bus.wvalid == 1), "axil_w_stall_valid_hold")
                check((st.prev_w_stall == 0) or (bus.wdata == st.prev_w_data), "axil_w_stall_data_hold")
                check((st.prev_w_stall == 0) or (bus.wstrb == st.prev_w_strb), "axil_w_stall_strb_hold")
                check((st.prev_ar_stall == 0) or (bus.arvalid == 1), "axil_ar_stall_valid_hold")
                check((st.prev_ar_stall == 0) or (bus.araddr == st.prev_ar_addr), "axil_ar_stall_addr_hold")

            aw_fire: u1 = u1(1) if (bus.awvalid == 1 and bus.awready == 1) else u1(0)
            w_fire: u1 = u1(1) if (bus.wvalid == 1 and bus.wready == 1) else u1(0)
            b_fire: u1 = u1(1) if (bus.bvalid == 1 and bus.bready == 1) else u1(0)
            ar_fire: u1 = u1(1) if (bus.arvalid == 1 and bus.arready == 1) else u1(0)
            r_fire: u1 = u1(1) if (bus.rvalid == 1 and bus.rready == 1) else u1(0)

            # 2. Drain completed responses & advance latency countdowns
            if b_fire == 1:
                st.bvalid = u1(0)
                st.bresp = u8(0)
            elif st.b_delay > u32(0):
                st.b_delay = st.b_delay - u32(1)
                if st.b_delay == u32(0):
                    st.bvalid = u1(1)
                    st.bresp = st.b_pend_resp

            if r_fire == 1:
                st.rvalid = u1(0)
                st.rresp = u8(0)
            elif st.r_delay > u32(0):
                st.r_delay = st.r_delay - u32(1)
                if st.r_delay == u32(0):
                    st.rvalid = u1(1)
                    st.rdata = st.r_pend_data
                    st.rresp = st.r_pend_resp

            # 3. Read-Before-Write: sample memory for AR before committing any write this cycle
            if ar_fire == 1:
                r_widx64: u64 = u64(bus.araddr) >> u64(ADDR_LSB)
                r_idx: u32 = u32(r_widx64 % u64(DEPTH))
                r_err: u8 = u8(0)
                if HAS_SLVERR == 1:
                    if r_widx64 >= u64(SLVERR_MIN):
                        r_err = u8(2)
                r_val: DATA_T = 0
                if r_err == u8(0):
                    r_val = st.mem[r_idx]
                if RESP_LAT == 0:
                    st.rvalid = u1(1)
                    st.rdata = r_val
                    st.rresp = r_err
                else:
                    st.r_pend_data = r_val
                    st.r_pend_resp = r_err
                    st.r_delay = u32(RESP_LAT)

            # 4. Latch AW and W independently
            if aw_fire == 1:
                st.aw_latched = u1(1)
                st.aw_addr_q = bus.awaddr
            if w_fire == 1:
                st.w_latched = u1(1)
                st.w_data_q = bus.wdata
                st.w_strb_q = bus.wstrb

            # 5. Commit write when both AW and W are latched (B slot is guaranteed free)
            if st.aw_latched == 1 and st.w_latched == 1:
                w_widx64: u64 = u64(st.aw_addr_q) >> u64(ADDR_LSB)
                w_idx: u32 = u32(w_widx64 % u64(DEPTH))
                b_err: u8 = u8(0)
                if HAS_SLVERR == 1:
                    if w_widx64 >= u64(SLVERR_MIN):
                        b_err = u8(2)
                if b_err == u8(0):
                    old64: u64 = u64(st.mem[w_idx])
                    new64: u64 = u64(st.w_data_q)
                    sv: u32 = u32(st.w_strb_q)
                    bmask: u64 = u64(0)
                    for bi in range(NUM_BYTES):
                        if ((sv >> u32(bi)) & u32(1)) != u32(0):
                            bmask = bmask | (u64(0xFF) << u64(bi * 8))
                    if bmask != u64(0):
                        st.mem[w_idx] = (old64 & (~bmask)) | (new64 & bmask)
                st.aw_latched = u1(0)
                st.w_latched = u1(0)
                if RESP_LAT == 0:
                    st.bvalid = u1(1)
                    st.bresp = b_err
                else:
                    st.b_pend_resp = b_err
                    st.b_delay = u32(RESP_LAT)

            # 6. Update stall-hold snapshots
            if DO_CHECK_HOLD == 1:
                if bus.awvalid == 1 and bus.awready == 0:
                    st.prev_aw_stall = u1(1)
                    st.prev_aw_addr = bus.awaddr
                else:
                    st.prev_aw_stall = u1(0)

                if bus.wvalid == 1 and bus.wready == 0:
                    st.prev_w_stall = u1(1)
                    st.prev_w_data = bus.wdata
                    st.prev_w_strb = bus.wstrb
                else:
                    st.prev_w_stall = u1(0)

                if bus.arvalid == 1 and bus.arready == 0:
                    st.prev_ar_stall = u1(1)
                    st.prev_ar_addr = bus.araddr
                else:
                    st.prev_ar_stall = u1(0)

            # 7. Next-cycle strict-Moore READY admission (no combinational bypass on B/R slots)
            b_free: u1 = u1(1) if (st.bvalid == 0 and st.b_delay == u32(0)) else u1(0)
            r_free: u1 = u1(1) if (st.rvalid == 0 and st.r_delay == u32(0)) else u1(0)

            if st.aw_latched == 0 and b_free == 1:
                if AW_THRESH == 65536:
                    st.awready = u1(1)
                else:
                    st.awready = u1(1) if ((rng.u32() & u32(0xFFFF)) < u32(AW_THRESH)) else u1(0)
            else:
                st.awready = u1(0)

            if st.w_latched == 0 and b_free == 1:
                if W_THRESH == 65536:
                    st.wready = u1(1)
                else:
                    st.wready = u1(1) if ((rng.u32() & u32(0xFFFF)) < u32(W_THRESH)) else u1(0)
            else:
                st.wready = u1(0)

            if r_free == 1:
                if AR_THRESH == 65536:
                    st.arready = u1(1)
                else:
                    st.arready = u1(1) if ((rng.u32() & u32(0xFFFF)) < u32(AR_THRESH)) else u1(0)
            else:
                st.arready = u1(0)

    return _Axi4LiteSlaveBfm


def attach_axi4_lite_protocol_checks(
    tb: Any,
    *,
    prefix: str = "",
    overrides: Mapping[str, str] | None = None,
    name_prefix: str = "axil",
    no_reset: bool = False,
) -> None:
    """Attach anti-vacuity 5-channel AXI4-Lite hold assertions and reset-gated antecedent coverpoints."""
    pmap = axi4_lite_ports(prefix, overrides=overrides)
    _, guard_2 = resolve_bench_reset_guard(tb, no_reset=no_reset)

    attach_hold_assertion_and_cover(
        tb, name=f"{name_prefix}_aw_hold", valid=pmap["awvalid"], ready=pmap["awready"],
        stable_ports=(pmap["awaddr"],), guard_2=guard_2,
    )
    attach_hold_assertion_and_cover(
        tb, name=f"{name_prefix}_w_hold", valid=pmap["wvalid"], ready=pmap["wready"],
        stable_ports=(pmap["wdata"], pmap["wstrb"]), guard_2=guard_2,
    )
    attach_hold_assertion_and_cover(
        tb, name=f"{name_prefix}_b_hold", valid=pmap["bvalid"], ready=pmap["bready"],
        stable_ports=(pmap["bresp"],), guard_2=guard_2,
    )
    attach_hold_assertion_and_cover(
        tb, name=f"{name_prefix}_ar_hold", valid=pmap["arvalid"], ready=pmap["arready"],
        stable_ports=(pmap["araddr"],), guard_2=guard_2,
    )
    attach_hold_assertion_and_cover(
        tb, name=f"{name_prefix}_r_hold", valid=pmap["rvalid"], ready=pmap["rready"],
        stable_ports=(pmap["rdata"], pmap["rresp"]), guard_2=guard_2,
    )

    aw_lead = f"{pmap['awvalid']} && !{pmap['wvalid']}"
    w_lead = f"{pmap['wvalid']} && !{pmap['awvalid']}"
    if guard_2 is not None:
        aw_lead = f"{guard_2} && {aw_lead}"
        w_lead = f"{guard_2} && {w_lead}"
    tb.cover(f"{name_prefix}_aw_leads_w", aw_lead)
    tb.cover(f"{name_prefix}_w_leads_aw", w_lead)
