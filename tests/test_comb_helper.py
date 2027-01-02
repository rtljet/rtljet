"""End-to-end GPU & CPU 0-Diff tests for reusable 0-cycle `@comb` helpers across all frontends."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from rtljet import (
    Bench,
    State,
    bfm,
    check_eq,
    comb,
    detect_gpu,
    i32,
    ref_model,
    seq_task,
    sequencer,
    tick,
    u1,
    u8,
    u32,
)
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator

_HAS_CPU = bool(find_yosys() and find_verilator() and find_tool("opt") and find_tool("llc") and find_tool("g++"))
_HAS_BOTH = bool(_HAS_CPU and detect_gpu())

MIX_PIPE_SV = """
module mix_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] din,
    output logic [31:0] dout
);
    wire [31:0] rot = {din[24:0], din[31:25]};
    wire [31:0] nxt = (rot ^ 32'hA5A5_5A5A) + 32'd7;
    always_ff @(posedge clk) begin
        if (!rst_n)
            dout <= 32'd0;
        else
            dout <= nxt;
    end
endmodule
"""


@comb
def rotl32(x: u32, sh: u8) -> u32:
    s: u32 = u32(sh) & u32(31)
    return (x << s) | (x >> (u32(32) - s))


@comb
def mix_step(x: u32) -> u32:
    # Nested @comb call + local variable + constant
    r: u32 = rotl32(x, u8(7))
    return (r ^ u32(0xA5A5_5A5A)) + u32(7)


# Module-namespace holder to test attribute-qualified `comb_ns.mix_step(...)`
comb_ns = types.SimpleNamespace(mix_step=mix_step, rotl32=rotl32)


def test_comb_negative_guards() -> None:
    # 1. Direct Python invocation raises clear TypeError
    with pytest.raises(TypeError, match="compiled RTLJet combinational function"):
        rotl32(u32(1), u8(3))

    # 2. Async def rejected
    with pytest.raises(TypeError, match="cannot decorate an 'async def'"):
        @comb
        async def _bad_async(x: u32) -> u32:
            return x

    # 3. Stateless only: State parameter rejected
    class _St(State):
        v: u32 = 0

    with pytest.raises(ValueError, match="must be stateless"):
        @comb
        def _bad_state(st: _St, x: u32) -> u32:
            return st.v + x

    # 4. Self-recursion rejected
    with pytest.raises(ValueError, match="Recursion is forbidden"):
        @comb
        def _bad_rec(x: u32) -> u32:
            return _bad_rec(x) if x > u32(0) else u32(0)

    # 5. Mixed-sign argument rejected when called from @ref_model
    with pytest.raises(ValueError, match="RTLJ_TYPE_MIXED_SIGN"):
        @ref_model
        def _bad_sign(x: i32) -> u32:
            return mix_step(x)

    # 6. Wrong arity rejected
    with pytest.raises(ValueError, match="expects 2 argument"):
        @ref_model
        def _bad_arity(x: u32) -> u32:
            return rotl32(x)


@pytest.mark.skipif(not _HAS_CPU, reason="Requires yosys + verilator + LLVM + g++")
def test_comb_in_ref_model_bfm_and_sequencer_parity(tmp_path: Path) -> None:
    sv = tmp_path / "mix_pipe.sv"
    sv.write_text(MIX_PIPE_SV, encoding="utf-8")

    # 1. @comb + nested @comb inside @ref_model
    @ref_model
    def mix_ref(din: u32) -> u32:
        return mix_step(din)

    tb_ref = Bench(sources=[sv], top="mix_pipe", reset_port="rst_n", reset_active_low=True, reset_cycles=2)
    tb_ref.compare(mix_ref, inputs={"din": "din"}, outputs="dout", align="fixed", latency=1)

    rc_ref = tb_ref.run(backend="cpu", instances=8, cycles=64, seed=7, out_dir=tmp_path / "ref_c", return_sigs=True)
    assert rc_ref.passed, rc_ref.first_fail
    if _HAS_BOTH:
        rg_ref = tb_ref.run(backend="gpu", instances=8, cycles=64, seed=7, out_dir=tmp_path / "ref_g", return_sigs=True)
        assert rg_ref.passed, rg_ref.first_fail
        assert rg_ref.output_sigs == rc_ref.output_sigs

    # 2. @comb inside @bfm (both drive() and step(), including module-qualified `comb_ns.mix_step`)
    class MixBfmState(State):
        seed_val: u32 = 1
        prev_din: u32 = 0
        armed: u1 = 0

    @bfm(name="MixBfm")
    class MixBfm:
        state: MixBfmState
        drive_ports = {"din": (u32, 0)}
        observe_ports = {"dout": u32}

        def drive(self, st: MixBfmState, out) -> None:
            out.din = rotl32(st.seed_val, u8(3))

        def step(self, st: MixBfmState, bus, rng) -> None:
            if st.armed == 1:
                exp: u32 = comb_ns.mix_step(st.prev_din)
                check_eq(bus.dout, exp, "bfm_comb_match")
            st.prev_din = rotl32(st.seed_val, u8(3))
            st.seed_val = rng.u32()
            st.armed = u1(1)

    tb_bfm = Bench(sources=[sv], top="mix_pipe", reset_port="rst_n", reset_active_low=True, reset_cycles=2)
    tb_bfm.attach(MixBfm, name="drv", ports={"din": "din", "dout": "dout"})
    rc_bfm = tb_bfm.run(backend="cpu", instances=8, cycles=64, seed=19, out_dir=tmp_path / "bfm_c", return_sigs=True)
    assert rc_bfm.passed, rc_bfm.first_fail
    if _HAS_BOTH:
        rg_bfm = tb_bfm.run(backend="gpu", instances=8, cycles=64, seed=19, out_dir=tmp_path / "bfm_g", return_sigs=True)
        assert rg_bfm.passed, rg_bfm.first_fail
        assert rg_bfm.output_sigs == rc_bfm.output_sigs

    # 3. @comb inside @seq_task and @sequencer
    @seq_task
    async def drive_and_check(bus, val: u32) -> None:
        bus.din = val
        await tick(2)  # cycle N+1 drives Moore din; cycle N+2 observes registered dout
        exp: u32 = mix_step(val)
        check_eq(bus.dout, exp, "seq_task_comb_match")

    @sequencer(name="MixSeq", drive_ports={"din": (u32, 0)}, observe_ports={"dout": u32})
    async def mix_seq(bus, rng) -> None:
        for _ in range(8):
            v: u32 = rotl32(rng.u32(), u8(5))
            await drive_and_check(bus, v)

    tb_seq = Bench(sources=[sv], top="mix_pipe", reset_port="rst_n", reset_active_low=True, reset_cycles=2, stop_on_all_done=True)
    tb_seq.attach(mix_seq, name="seq", ports={"din": "din", "dout": "dout"})
    rc_seq = tb_seq.run(backend="cpu", instances=8, cycles=64, seed=29, out_dir=tmp_path / "seq_c", return_sigs=True)
    assert rc_seq.passed, rc_seq.first_fail
    if _HAS_BOTH:
        rg_seq = tb_seq.run(backend="gpu", instances=8, cycles=64, seed=29, out_dir=tmp_path / "seq_g", return_sigs=True)
        assert rg_seq.passed, rg_seq.first_fail
        assert rg_seq.output_sigs == rc_seq.output_sigs
