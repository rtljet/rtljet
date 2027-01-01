"""Phase 2 tests: @seq_helper static inlining, @sequencer stackless FSM, multi-actor composition & stop_on_all_done."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from rtljet.frontend.yosys import find_yosys
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool
from rtljet.verify import (
    Bench,
    State,
    await_until,
    bfm,
    check,
    check_eq,
    seq_helper,
    sequencer,
    tick,
    u1,
    u32,
)

HAS_OPT = find_tool("opt") is not None
HAS_YOSYS = find_yosys() is not None
HAS_VERILATOR = find_tool("verilator") is not None
HAS_GPU = detect_gpu() is not None


def _opt_verify(ir_text: str) -> None:
    opt_bin = find_tool("opt")
    if opt_bin is None:
        return
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "seq.ll"
        p.write_text(ir_text, encoding="utf-8")
        proc = subprocess.run([opt_bin, "-passes=verify", "-disable-output", str(p)], capture_output=True, text=True)
        assert proc.returncode == 0, f"opt -passes=verify failed:\n{proc.stderr}\nIR:\n{ir_text}"


# =============================================================================
# P2-1 & P2-2: Inlining, First-Class wait_poll Liveness & Negative Diagnostics
# =============================================================================


@seq_helper
async def _apb_write(bus, addr: u32, data: u32) -> None:
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(1)
    bus.paddr = addr
    bus.pwdata = data
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=16)
    bus.psel = u1(0)
    bus.penable = u1(0)
    await tick(1)


@seq_helper
async def _apb_read(bus, addr: u32) -> u32:
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(0)
    bus.paddr = addr
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=16)
    val: u32 = bus.prdata
    bus.psel = u1(0)
    bus.penable = u1(0)
    await tick(1)
    return val


@sequencer(
    drive_ports={"psel": (u1, 0), "penable": (u1, 0), "pwrite": (u1, 0), "paddr": (u32, 0), "pwdata": (u32, 0)},
    observe_ports={"pready": u1, "prdata": u32},
)
async def _apb_seq(bus, rng) -> None:
    for i in range(4):
        addr: u32 = u32(i)
        data: u32 = rng.u32()
        await _apb_write(bus, addr, data)
        got: u32 = await _apb_read(bus, addr)
        check_eq(got, data, "apb_rd_match")


def test_p2_1_2_sequencer_ir_verify_and_wait_poll_liveness() -> None:
    assert _apb_seq.meta.is_sequencer
    ir = _apb_seq.resolve_ir("gpu")
    assert "@llvm.memset.p0.i32(ptr align 16 %ctx" in ir
    _opt_verify(ir)

    # First-class wait_poll liveness: `target_val` used ONLY in await_until(cond) MUST be lifted into %ctx,
    # while non-crossing `local_tmp` MUST NOT be lifted!
    from rtljet.verify.sequencer import _SequencerCompiler

    async def _poll_live_seq(bus, rng) -> None:
        local_tmp: u32 = rng.u32() + u32(1)
        bus.d = local_tmp
        target_val: u32 = rng.u32()
        await await_until(bus.q == target_val, timeout=8)
        bus.d = u32(0)

    comp = _SequencerCompiler(_poll_live_seq, drive_ports={"d": (u32, 0)}, observe_ports={"q": u32})
    model = comp.compile()
    assert "target_val" in comp._lifted_vars, "Variable used only in await_until(cond) must be lifted into %ctx"
    assert "local_tmp" not in comp._lifted_vars, "Non-crossing temporary must remain in stack alloca"
    _opt_verify(model.resolve_ir("gpu"))


def test_p2_1_2_negative_diagnostics() -> None:
    # 1. Recursion (even inside dead branch) -> RTLJ_SEQ_RECURSION
    @seq_helper
    async def _rec_helper(bus) -> None:
        if 0 == 1:
            await _rec_helper(bus)
        await tick(1)

    with pytest.raises(ValueError, match="RTLJ_SEQ_RECURSION"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_rec(bus) -> None:
            await _rec_helper(bus)

    # 2. Missing timeout -> RTLJ_SEQ_MISSING_TIMEOUT
    with pytest.raises(ValueError, match="RTLJ_SEQ_MISSING_TIMEOUT"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_no_to(bus) -> None:
            await await_until(bus.q == 1)  # type: ignore[call-arg]

    # 3. Non-const tick -> RTLJ_SEQ_NONCONST_TICK
    with pytest.raises(ValueError, match="RTLJ_SEQ_NONCONST_TICK"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_dyn_tick(bus, rng) -> None:
            n: u32 = rng.u32() & u32(3)
            await tick(n)  # type: ignore[arg-type]

    # 4. Zero / out-of-range tick -> RTLJ_SEQ_ZERO_TICK
    with pytest.raises(ValueError, match="RTLJ_SEQ_ZERO_TICK"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_zero_tick(bus) -> None:
            await tick(0)

    # 5. Conditional-skip-await big loop -> RTLJ_SEQ_SYNC_LOOP_BUDGET
    with pytest.raises(ValueError, match="RTLJ_SEQ_SYNC_LOOP_BUDGET"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_sync_budget(bus) -> None:
            for i in range(5000):
                if bus.q == 1:
                    await tick(1)

    # 6. Unsupported Wave-2 construct (`while`) -> RTLJ_SEQ_UNSUPPORTED_CONSTRUCT
    with pytest.raises(ValueError, match="RTLJ_SEQ_UNSUPPORTED_CONSTRUCT"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_while(bus) -> None:
            while bus.q == 0:
                await tick(1)

    # 7. Inline depth budget -> RTLJ_SEQ_INLINE_DEPTH
    @seq_helper
    async def _h_leaf(bus) -> None:
        await tick(1)

    @seq_helper
    async def _h_mid(bus) -> None:
        await _h_leaf(bus)

    with pytest.raises(ValueError, match="RTLJ_SEQ_INLINE_DEPTH"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1}, max_inline_depth=1)
        async def _bad_depth(bus) -> None:
            await _h_mid(bus)


# =============================================================================
# P2-3: Multi-Actor GPU E2E, stop_on_all_done, Timeout & .tape v2 Repro
# =============================================================================


APB_REGFILE_SV = """
module apb_regfile(
    input  logic        clk,
    input  logic        rst,
    input  logic        psel,
    input  logic        penable,
    input  logic        pwrite,
    input  logic [31:0] paddr,
    input  logic [31:0] pwdata,
    input  logic        slave_ready,
    output logic        pready,
    output logic [31:0] prdata
);
    logic [31:0] r0, r1, r2, r3;
    assign pready = psel & penable & slave_ready;
    always_comb begin
        case (paddr[1:0])
            2'd0: prdata = r0;
            2'd1: prdata = r1;
            2'd2: prdata = r2;
            default: prdata = r3;
        endcase
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            r0 <= 32'd0; r1 <= 32'd0; r2 <= 32'd0; r3 <= 32'd0;
        end else if (psel && penable && pwrite && slave_ready) begin
            case (paddr[1:0])
                2'd0: r0 <= pwdata;
                2'd1: r1 <= pwdata;
                2'd2: r2 <= pwdata;
                default: r3 <= pwdata;
            endcase
        end
    end
endmodule
"""


class _ReadyBfmState(State):
    rdy: u1 = 0


@bfm
class _RandReadyBfm:
    state: _ReadyBfmState
    drive_ports = {"slave_ready": (u1, 0)}
    observe_ports = {"psel": u1}

    def drive(self, st: _ReadyBfmState, out) -> None:
        out.slave_ready = st.rdy

    def step(self, st: _ReadyBfmState, bus, rng) -> None:
        st.rdy = u1(1) if (rng.u32() & 3) != 0 else u1(0)


@pytest.mark.skipif(not (HAS_YOSYS and HAS_OPT and HAS_GPU), reason="Requires yosys + LLVM + GPU")
def test_p2_3_multi_actor_gpu_pass_stop_on_all_done_and_timeout_repro() -> None:
    with tempfile.TemporaryDirectory() as td:
        sv_p = Path(td) / "apb_regfile.sv"
        sv_p.write_text(APB_REGFILE_SV, encoding="utf-8")

        # 1. stop_on_all_done=True with ZERO sequencers -> RTLJ_SEQ_NONE_FOR_STOP_ON_DONE
        tb_bad = Bench(sources=[sv_p], top="apb_regfile", stop_on_all_done=True)
        tb_bad.attach(_RandReadyBfm, name="rdy", ports={"slave_ready": "slave_ready", "psel": "psel"})
        with pytest.raises(ValueError, match="RTLJ_SEQ_NONE_FOR_STOP_ON_DONE"):
            tb_bad.run(instances=32, cycles=32, out_dir=Path(td) / "out_none")

        # 2. Multi-actor composition (@sequencer + @bfm) with stop_on_all_done=True -> PASS + 0 spill
        tb = Bench(sources=[sv_p], top="apb_regfile", reset_cycles=2, stop_on_all_done=True)
        tb.attach(_RandReadyBfm, name="rdy", ports={"slave_ready": "slave_ready", "psel": "psel"})
        tb.attach(
            _apb_seq,
            name="apb",
            ports={
                "psel": "psel", "penable": "penable", "pwrite": "pwrite",
                "paddr": "paddr", "pwdata": "pwdata",
                "pready": "pready", "prdata": "prdata",
            },
        )
        res = tb.run(instances=64, cycles=128, seed=99, out_dir=Path(td) / "out_pass", max_registers=None)
        assert res.passed, f"Expected pass, got fail: {res.first_fail}"
        assert res.effectiveness is not None
        assert res.effectiveness.assertions["apb.apb_rd_match"]["enabled"] == 64 * 4
        assert res.jit_spill_bytes <= 64, f"Scalar @sequencer+@bfm local_bytes unexpectedly high: {res.jit_spill_bytes}"

        # 3. Timeout fault (slave_ready=0) with stop_on_all_done=True -> subcode=7 + .tape v2 repro 0-Diff!
        tb_to = Bench(sources=[sv_p], top="apb_regfile", reset_cycles=2, stop_on_all_done=True)
        tb_to.drive_const("slave_ready", 0)
        tb_to.attach(
            _apb_seq,
            name="apb",
            ports={
                "psel": "psel", "penable": "penable", "pwrite": "pwrite",
                "paddr": "paddr", "pwdata": "pwdata",
                "pready": "pready", "prdata": "prdata",
            },
        )
        res_to = tb_to.run(instances=32, cycles=64, seed=7, out_dir=Path(td) / "out_to")
        assert not res_to.passed
        assert res_to.first_fail is not None
        assert res_to.first_fail.instance_id == 0
        assert res_to.first_fail.subcode == 7
        assert res_to.first_fail.actual == 16
        assert res_to.first_fail.expected == 16
        if HAS_VERILATOR:
            rep = res_to.first_fail.repro(Path(td) / "to.vcd")
            assert rep.parity_ok


def test_p2_stage3_regression_fixes() -> None:
    # 1. `continue` skipping await inside range(5000) MUST trigger RTLJ_SEQ_SYNC_LOOP_BUDGET
    with pytest.raises(ValueError, match="RTLJ_SEQ_SYNC_LOOP_BUDGET"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _bad_cont_budget(bus) -> None:
            for i in range(5000):
                if bus.q == 1:
                    continue
                await tick(1)

    # 2. Definite assignment rejects conditional local read in wait_poll
    with pytest.raises(ValueError, match="definite assignment"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u32})
        async def _bad_def_assign(bus, rng) -> None:
            if bus.q == 1:
                x: u32 = rng.u32()
            await await_until(bus.q == x, timeout=4)

    # 3. @sequencer(state=...) emits non-zero scalar & array defaults and supports st.arr[idx]
    from rtljet.verify import Array

    class SeqSt(State):
        cfg: u32 = 7
        lut: Array[u32, 4] = (1, 2, 3, 4)

    @sequencer(drive_ports={"d": (u32, 0)}, observe_ports={"q": u32}, state=SeqSt)
    async def _st_seq(st, bus) -> None:
        bus.d = st.cfg + st.lut[2]
        await tick(1)

    st_ir = _st_seq.resolve_ir("gpu")
    assert "store i32 7" in st_ir
    assert "@llvm.memcpy.p0.p0.i32" in st_ir
    _opt_verify(st_ir)

    # 4. Reusable @seq_helper with check() can be inlined twice without duplicate check site collision
    @seq_helper
    async def _chk_helper(bus) -> None:
        await tick(1)
        check(bus.q == 0, "ok")

    @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
    async def _dup_helper_seq(bus) -> None:
        await _chk_helper(bus)
        await _chk_helper(bus)

    assert len(_dup_helper_seq.meta.check_sites) == 2
    _opt_verify(_dup_helper_seq.resolve_ir("gpu"))

    # 5. Local variable shadowing module-level constant in await tick(n) -> RTLJ_SEQ_NONCONST_TICK
    global _GLOBAL_N
    _GLOBAL_N = 5
    with pytest.raises(ValueError, match="RTLJ_SEQ_NONCONST_TICK"):
        @sequencer(drive_ports={"d": (u1, 0)}, observe_ports={"q": u1})
        async def _shadow_tick(bus, rng) -> None:
            _GLOBAL_N = rng.u32() & u32(3)
            await tick(_GLOBAL_N)  # type: ignore[arg-type]

