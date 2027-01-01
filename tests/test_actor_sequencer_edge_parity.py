"""Edge-case GPU vs CPU 0-Diff parity tests for Actor ABI, @bfm, and @sequencer.

Closes all 7 identified edge-case test gaps:
1. Multi-block cross-cycle competing first_fail (instances=300, block_size=64 -> 5 blocks) + .tape v2 repro.
2. Complex @sequencer control flow (if/else + single-branch if with await, for break/continue across await,
   nested for with inner await) & state= non-zero scalar + Array[u32, 4] defaults.
3. Dual @sequencer finishing at different cycles with stop_on_all_done=True + .tape v2 effective_active_cycles.
4. Stateful emit_cb=NULL indirect-call elimination across two-module C99 core.ll + shim.c (Stage 2 opt -O2).
5. Duplicate attachment of the exact same @bfm class (ch0, ch1) with independent PRNG streams +
   has_std_header=False (state_bytes=16 < 48) returning -42 and -1 (subcode=9, never colliding with OOB subcode=6).
6. reset_policy="effective" vs "initial_only" explicit comparison under mid_reset_prob=0.25.
7. External ActorModel >64b non-32-aligned wide port (72b, top-limb garbage masking) + Signed 8-bit GPU vs CPU parity.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from rtljet.compiler.nvptx import audit_gpu_opt_ir
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.tape import export_gpu_tape, read_tape, replay_tape_verilator
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    ActorModel,
    Array,
    Bench,
    State,
    await_until,
    bfm,
    check,
    check_eq,
    i8,
    sequencer,
    tick,
    u1,
    u8,
    u16,
    u32,
)
from rtljet.verify.cpu_runner import run_bench_cpu

_HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and detect_gpu())
_HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))

# =============================================================================
# Shared RTL Fixtures
# =============================================================================

_SIMPLE_REG8_SV = """\
module simple_reg8 (
  input  logic       clk,
  input  logic       rst,
  input  logic [7:0] d,
  output logic [7:0] q
);
  always_ff @(posedge clk) begin
    if (rst) q <= 8'd0;
    else     q <= d;
  end
endmodule
"""

_SEQ_CF_DUT_SV = """\
module seq_cf_dut (
  input  logic        clk,
  input  logic        rst,
  input  logic        en,
  input  logic [31:0] d,
  output logic [31:0] q,
  output logic        ready
);
  logic [1:0] cnt;
  assign ready = cnt[0];
  always_ff @(posedge clk) begin
    if (rst) begin
      q   <= 32'd0;
      cnt <= 2'd0;
    end else begin
      cnt <= cnt + 2'd1;
      if (en) q <= d;
    end
  end
endmodule
"""

_DUAL_REG32_SV = """\
module dual_reg32 (
  input  logic        clk,
  input  logic        rst,
  input  logic [31:0] d0,
  input  logic [31:0] d1,
  output logic [31:0] q0,
  output logic [31:0] q1
);
  always_ff @(posedge clk) begin
    if (rst) begin
      q0 <= 32'd0;
      q1 <= 32'd0;
    end else begin
      q0 <= d0;
      q1 <= d1;
    end
  end
endmodule
"""

_MID_RST_OBS_DUT_SV = """\
module mid_rst_obs_dut (
  input  logic        clk,
  input  logic        rst,
  input  logic [7:0]  d_cnt,
  input  logic [15:0] d_rnd,
  input  logic [7:0]  d_seq,
  input  logic        d_prng_adv,
  output logic [7:0]  q_cnt,
  output logic [15:0] q_rnd,
  output logic [7:0]  q_seq,
  output logic        q_prng_adv
);
  always_ff @(posedge clk) begin
    if (rst) begin
      q_cnt      <= 8'd0;
      q_rnd      <= 16'd0;
      q_seq      <= 8'd0;
      q_prng_adv <= 1'b0;
    end else begin
      q_cnt      <= d_cnt;
      q_rnd      <= d_rnd;
      q_seq      <= d_seq;
      q_prng_adv <= d_prng_adv;
    end
  end
endmodule
"""

_WIDE72_DUT_SV = """\
module wide72_dut (
  input  logic        clk,
  input  logic        rst,
  input  logic [71:0] din,
  output logic [71:0] dout
);
  always_ff @(posedge clk) begin
    if (rst) begin
      dout <= 72'd0;
    end else begin
      dout <= {din[71:64] ^ 8'h5A, din[63:32] + 32'h12345678, din[31:0] ^ 32'hA5A5A5A5};
    end
  end
endmodule
"""

_SIGNED8_DUT_SV = """\
module signed8_dut (
  input  logic              clk,
  input  logic              rst,
  input  logic signed [7:0] d,
  output logic signed [7:0] q
);
  always_ff @(posedge clk) begin
    if (rst) q <= 8'sd0;
    else     q <= d;
  end
endmodule
"""


# =============================================================================
# 1. Multi-Block Cross-Cycle Competing first_fail (5 blocks) + .tape v2 Repro
# =============================================================================

_COMPETING_FAIL_ACTOR_C = """\
#include <stdint.h>

typedef struct {
    uint32_t gid;
    uint32_t cyc;
    uint32_t d;
    uint32_t _pad;
} CompCtx;

typedef struct { uint8_t d; } CompIn;
typedef struct { uint8_t q; } CompOut;

void comp_init(void *raw_ctx, uint64_t seed) {
    CompCtx *c = (CompCtx *)raw_ctx;
    c->gid = (uint32_t)(seed >> 32);
    c->cyc = 0u;
    c->d = (uint32_t)(seed & 0xFFu);
    c->_pad = 0u;
}

void comp_drive(void *raw_ctx, void *raw_in) {
    const CompCtx *c = (const CompCtx *)raw_ctx;
    CompIn *in = (CompIn *)raw_in;
    in->d = (uint8_t)((c->d + c->cyc) & 0xFFu);
}

int32_t comp_step(void *raw_ctx, const void *raw_in, const void *raw_out) {
    CompCtx *c = (CompCtx *)raw_ctx;
    (void)raw_in;
    (void)raw_out;
    uint32_t cur = c->cyc;
    c->cyc = cur + 1u;
    if (c->gid == 0u && cur == 9u) {
        return -109;
    }
    if (c->gid == 210u && cur == 3u) {
        return -210;
    }
    if (c->gid == 150u && cur == 3u) {
        return -150;
    }
    return 0;
}
"""


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_multiblock_competing_first_fail_gpu_vs_cpu_and_tape_repro(tmp_path: Path) -> None:
    """5 blocks (300 instances, block_size=64): gid=0 fails @cyc 9, gid=210 @cyc 3, gid=150 @cyc 3.
    Both GPU and CPU must deterministically select winner (instance_id=150, fail_cycle=3)."""
    dut_sv = tmp_path / "simple_reg8.sv"
    dut_sv.write_text(_SIMPLE_REG8_SV, encoding="utf-8")
    act_c = tmp_path / "comp_actor.c"
    act_c.write_text(_COMPETING_FAIL_ACTOR_C, encoding="utf-8")

    actor = ActorModel.from_c(
        act_c,
        init_symbol="comp_init",
        drive_symbol="comp_drive",
        step_symbol="comp_step",
        state_bytes=16,
        drive_ports={"d": (u8, 0)},
        observe_ports={"q": u8},
        has_std_header=False,
    )

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="simple_reg8", block_size=64, reset_cycles=2)
        tb.attach(actor, name="comp", ports={"d": "d", "q": "q"})
        return tb

    res_gpu = _build().run(
        instances=300, cycles=20, seed=42, out_dir=tmp_path / "g", return_sigs=True, backend="gpu"
    )
    res_cpu = _build().run(
        instances=300, cycles=20, seed=42, out_dir=tmp_path / "c", return_sigs=True, backend="cpu"
    )

    assert not res_gpu.passed and not res_cpu.passed
    assert res_gpu.failed_instances == 3
    assert res_cpu.failed_instances == 3
    assert res_gpu.output_sigs == res_cpu.output_sigs

    fg, fc = res_gpu.first_fail, res_cpu.first_fail
    assert fg is not None and fc is not None
    assert (fg.instance_id, fg.fail_cycle, fg.subcode, fg.actual, fg.expected) == (150, 3, 9, 150, 0)
    assert (fg.instance_id, fg.fail_cycle, fg.checker_id, fg.subcode, fg.actual, fg.expected) == (
        fc.instance_id,
        fc.fail_cycle,
        fc.checker_id,
        fc.subcode,
        fc.actual,
        fc.expected,
    )

    # .tape v2 Verilator repro parity on both GPU and CPU
    gpu_tape = tmp_path / "comp_gpu.tape"
    rep_gpu = fg.repro(waveform_out=tmp_path / "comp_gpu.vcd", tape_out=gpu_tape)
    assert rep_gpu.parity_ok is True
    hdr_g, _ = read_tape(gpu_tape)
    assert hdr_g.version == 2
    assert hdr_g.instance_id == 150

    cpu_tape = tmp_path / "comp_cpu.tape"
    rep_cpu = fc.repro(waveform_out=tmp_path / "comp_cpu.vcd", tape_out=cpu_tape)
    assert rep_cpu.parity_ok is True
    hdr_c, _ = read_tape(cpu_tape)
    assert hdr_c.version == 2
    assert hdr_c.instance_id == 150
    assert hdr_g.gpu_sig == hdr_c.gpu_sig


# =============================================================================
# 2. Complex @sequencer Control Flow & state= Real GPU + CPU 0-Diff Execution
# =============================================================================


class _ComplexSeqState(State):
    base: u32 = 100
    lut: Array[u32, 4] = (11, 22, 33, 44)
    seen_br: u32 = 0


@sequencer(
    drive_ports={"en": (u1, 0), "d": (u32, 0)},
    observe_ports={"q": u32, "ready": u1},
    state=_ComplexSeqState,
)
async def _complex_cf_seq(st, bus, rng) -> None:
    # 1. Non-zero scalar + Array[u32, 4] defaults (Moore: tick(1) drives pin, tick(2) observes latched q)
    bus.en = u1(1)
    bus.d = st.base + st.lut[2]  # 100 + 33 = 133
    await tick(2)
    check_eq(bus.q, u32(133), "state_defaults")

    # 2. if / else with await tick(1) and await await_until(...) in BOTH branches
    r0: u32 = rng.u32()
    if (r0 & u32(1)) != u32(0):
        bus.d = st.lut[0] + (r0 & u32(0x3F))
        await tick(1)
        await await_until(bus.ready == 1, timeout=8)
        st.seen_br = st.seen_br + u32(1)
    else:
        bus.d = st.lut[1] + (r0 & u32(0x3F))
        await await_until(bus.ready == 1, timeout=8)
        await tick(1)
        st.seen_br = st.seen_br + u32(2)

    # 3. Single-branch if (no else) with await
    if (r0 & u32(2)) != u32(0):
        bus.d = st.lut[3] + st.seen_br
        await tick(2)
        check(bus.q >= u32(44), "single_if_ok")

    # 4. for loop with continue AND break across await
    stop_at: u32 = u32(4) + (rng.u32() & u32(3))
    for i in range(10):
        idx: u32 = u32(i) & u32(3)
        if (u32(i) & u32(1)) == u32(0):
            bus.d = st.base + st.lut[idx]
            await tick(1)
            continue
        bus.d = st.lut[idx] + u32(i)
        await tick(2)
        check(bus.q > u32(0), "for_odd_ok")
        if u32(i) >= stop_at:
            break

    # 5. Nested for loops with inner await
    for outer in range(3):
        for inner in range(2):
            exp_v: u32 = st.base + u32(outer) * u32(10) + st.lut[u32(inner)]
            bus.d = exp_v
            await tick(2)
            check_eq(bus.q, exp_v, "nested_ok")

    bus.en = u1(0)
    await tick(1)


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_complex_sequencer_control_flow_and_state_gpu_vs_cpu_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "seq_cf_dut.sv"
    dut_sv.write_text(_SEQ_CF_DUT_SV, encoding="utf-8")

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="seq_cf_dut", reset_cycles=2, stop_on_all_done=True)
        tb.attach(_complex_cf_seq, name="cf", ports={"en": "en", "d": "d", "q": "q", "ready": "ready"})
        tb.cover("q_bins", "q", bins={"default_133": 133, "low": (1, 132), "high": (134, 512)})
        return tb

    res_gpu = _build().run(
        instances=32, cycles=64, seed=17, out_dir=tmp_path / "g", return_sigs=True, backend="gpu"
    )
    res_cpu = _build().run(
        instances=32, cycles=64, seed=17, out_dir=tmp_path / "c", return_sigs=True, backend="cpu"
    )

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.coverage == res_cpu.coverage
    assert res_gpu.coverage["q_bins"]["default_133"] >= 32
    assert res_gpu.coverage["q_bins"]["low"] > 0
    assert res_gpu.coverage["q_bins"]["high"] > 0
    assert res_gpu.effectiveness is not None and res_cpu.effectiveness is not None
    assert res_gpu.effectiveness.assertions == res_cpu.effectiveness.assertions
    assert res_gpu.effectiveness.assertions["cf.state_defaults"]["enabled"] == 32
    assert res_gpu.effectiveness.assertions["cf.single_if_ok"]["enabled"] > 0
    assert res_gpu.effectiveness.assertions["cf.for_odd_ok"]["enabled"] > 0
    assert res_gpu.effectiveness.assertions["cf.nested_ok"]["enabled"] == 32 * 6


@sequencer(drive_ports={"d": (u32, 0)}, observe_ports={"q": u32})
async def _seq_fast(bus, rng) -> None:
    # 3 * 2 = 6 ticks -> completes on active cycle 6 (7 active cycles: 0..6)
    for i in range(3):
        bus.d = u32(i + 1) | ((rng.u32() & u32(0xFFFF)) << 16)
        await tick(2)
        check(bus.q != u32(0), "fast_ok")


@sequencer(drive_ports={"d": (u32, 0)}, observe_ports={"q": u32})
async def _seq_slow(bus, rng) -> None:
    # 11 * 2 = 22 ticks -> completes on active cycle 22 (23 active cycles: 0..22)
    for i in range(11):
        bus.d = u32(i + 100) | ((rng.u32() & u32(0xFFFF)) << 16)
        await tick(2)
        check(bus.q != u32(0), "slow_ok")


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_dual_sequencers_different_finish_cycles_stop_on_all_done_and_tape_v2(tmp_path: Path) -> None:
    dut_sv = tmp_path / "dual_reg32.sv"
    dut_sv.write_text(_DUAL_REG32_SV, encoding="utf-8")

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="dual_reg32", reset_cycles=2, stop_on_all_done=True)
        tb.attach(_seq_fast, name="fast", ports={"d": "d0", "q": "q0"})
        tb.attach(_seq_slow, name="slow", ports={"d": "d1", "q": "q1"})
        return tb

    res_gpu = _build().run(
        instances=32, cycles=64, seed=23, out_dir=tmp_path / "g", return_sigs=True, backend="gpu"
    )
    res_cpu = _build().run(
        instances=32, cycles=64, seed=23, out_dir=tmp_path / "c", return_sigs=True, backend="cpu"
    )

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.effectiveness is not None and res_cpu.effectiveness is not None
    assert res_gpu.effectiveness.assertions == res_cpu.effectiveness.assertions
    assert res_gpu.effectiveness.assertions["fast.fast_ok"]["enabled"] == 32 * 3
    assert res_gpu.effectiveness.assertions["slow.slow_ok"]["enabled"] == 32 * 11

    # Export .tape v2 from GPU and verify effective_active_cycles == 23 (slower sequencer's terminal cycle!)
    gpu_tape = tmp_path / "dual_seq_gpu.tape"
    hdr_g = export_gpu_tape(
        res_gpu.manifest_path,
        instance_id=0,
        seed=23,
        cycles=64,
        tape_out=gpu_tape,
    )
    assert hdr_g.version == 2
    assert hdr_g.effective_active_cycles == 23
    assert hdr_g.gpu_sig == res_gpu.output_sigs[0]

    vsig, wf = replay_tape_verilator(
        res_gpu.manifest_path, gpu_tape, waveform_out=tmp_path / "dual_seq_gpu.vcd"
    )
    assert vsig == hdr_g.gpu_sig
    assert wf is not None and wf.is_file() and wf.stat().st_size > 0

    # Verify CPU .tape v2 also records the exact same effective_active_cycles == 23 and sig
    cpu_tape = tmp_path / "dual_seq_cpu.tape"
    tb_cpu_t = _build()
    res_cpu_t, _ = run_bench_cpu(
        tb_cpu_t,
        tb_cpu_t.lower(),
        instances=1,
        cycles=64,
        seed=23,
        out_dir=tmp_path / "c_tape",
        tape_out=cpu_tape,
    )
    assert res_cpu_t.passed
    hdr_c, _ = read_tape(cpu_tape)
    assert hdr_c.version == 2
    assert hdr_c.effective_active_cycles == 23
    assert hdr_c.gpu_sig == hdr_g.gpu_sig


# =============================================================================
# 3. Stateful emit_cb = NULL Indirect-Call Elimination Positive Test (Stage 2)
# =============================================================================

_CORE_H = """\
#ifndef CORE_H
#define CORE_H
#include <stdint.h>

typedef void (*emit_cb_t)(void *user_ctx, uint32_t val);

typedef struct {
    emit_cb_t emit_cb;
    void     *user_ctx;
    uint32_t  acc;
    uint32_t  step_cnt;
} core_state_t;

void core_init(core_state_t *st, emit_cb_t cb, void *user_ctx, uint32_t seed_lo);
uint32_t core_step(core_state_t *st, uint32_t obs);

#endif
"""

_CORE_C = """\
#include "core.h"

void core_init(core_state_t *st, emit_cb_t cb, void *user_ctx, uint32_t seed_lo) {
    st->emit_cb = cb;
    st->user_ctx = user_ctx;
    st->acc = seed_lo & 0xFFu;
    st->step_cnt = 0u;
}

uint32_t core_step(core_state_t *st, uint32_t obs) {
    uint32_t next = ((st->acc * 5u + 3u) ^ (obs & 0xFFu)) & 0xFFu;
    st->acc = next;
    st->step_cnt += 1u;
    if (st->emit_cb) {
        st->emit_cb(st->user_ctx, next);
    }
    return next;
}
"""

_SHIM_C = """\
#include <stdint.h>
#include "core.h"

typedef struct {
    core_state_t core;
    uint32_t     driven;
    uint32_t     _pad;
} shim_ctx_t;

typedef struct { uint8_t d; } shim_in_t;
typedef struct { uint8_t q; } shim_out_t;

void shim_init(void *raw_ctx, uint64_t seed) {
    shim_ctx_t *ctx = (shim_ctx_t *)raw_ctx;
    /* emit_cb = NULL is ONLY set in shim_init, NEVER re-asserted in shim_step! */
    core_init(&ctx->core, (emit_cb_t)0, (void *)0, (uint32_t)seed);
    ctx->driven = (uint32_t)(seed & 0xFFu);
    ctx->_pad = 0u;
}

void shim_drive(void *raw_ctx, void *raw_in) {
    const shim_ctx_t *ctx = (const shim_ctx_t *)raw_ctx;
    shim_in_t *in = (shim_in_t *)raw_in;
    in->d = (uint8_t)(ctx->driven & 0xFFu);
}

int32_t shim_step(void *raw_ctx, const void *raw_in, const void *raw_out) {
    shim_ctx_t *ctx = (shim_ctx_t *)raw_ctx;
    (void)raw_in;
    const shim_out_t *out = (const shim_out_t *)raw_out;
    ctx->driven = core_step(&ctx->core, (uint32_t)(out->q & 0xFFu));
    return 0;
}
"""


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_stateful_emit_cb_null_indirect_call_elimination_gpu_vs_cpu(tmp_path: Path) -> None:
    clang = find_tool("clang")
    assert clang is not None, "clang is required"

    dut_sv = tmp_path / "simple_reg8.sv"
    dut_sv.write_text(_SIMPLE_REG8_SV, encoding="utf-8")
    (tmp_path / "core.h").write_text(_CORE_H, encoding="utf-8")
    core_c = tmp_path / "core.c"
    core_c.write_text(_CORE_C, encoding="utf-8")
    shim_c = tmp_path / "shim.c"
    shim_c.write_text(_SHIM_C, encoding="utf-8")

    # Compile core.c -> core.ll standalone with -O2 -S -emit-llvm (separate module from shim.c)
    core_ll = tmp_path / "core.ll"
    proc = subprocess.run(
        [clang, "-O2", "-S", "-emit-llvm", "-ffreestanding", "-fno-builtin", str(core_c), "-o", str(core_ll)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"clang core.c failed:\n{proc.stderr}"
    core_ll_text = core_ll.read_text(encoding="utf-8")
    # Prove core.ll genuinely contains an indirect call BEFORE Stage 2 post-link opt!
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir(core_ll_text, allow_bitsliced_lop3=False)

    actor = ActorModel.from_c(
        shim_c,
        init_symbol="shim_init",
        drive_symbol="shim_drive",
        step_symbol="shim_step",
        state_bytes=32,
        drive_ports={"d": (u8, 0)},
        observe_ports={"q": u8},
        has_std_header=False,
        link_llvm=(core_ll,),
        include_dirs=(tmp_path,),
    )

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="simple_reg8", reset_cycles=2)
        tb.attach(actor, name="cb_act", ports={"d": "d", "q": "q"})
        return tb

    gpu_out = tmp_path / "g"
    res_gpu = _build().run(instances=32, cycles=64, seed=31, out_dir=gpu_out, return_sigs=True, backend="gpu")
    res_cpu = _build().run(
        instances=32, cycles=64, seed=31, out_dir=tmp_path / "c", return_sigs=True, backend="cpu"
    )

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs

    # Explicitly verify post-link optimized GPU IR exists, passes audit_gpu_opt_ir, and inlined actor entries
    manifest = json.loads(res_gpu.manifest_path.read_text(encoding="utf-8"))
    opt_ll_path = Path(manifest["artifacts"]["llvm_opt_ir"])
    assert opt_ll_path.is_file(), f"Missing llvm_opt_ir at {opt_ll_path}"
    opt_ir_text = opt_ll_path.read_text(encoding="utf-8")
    audit_gpu_opt_ir(opt_ir_text, allow_bitsliced_lop3=False)
    defined_funcs = [line for line in opt_ir_text.splitlines() if line.lstrip().startswith("define ")]
    assert len(defined_funcs) == 1 and "ptx_kernel" in defined_funcs[0], (
        f"Expected actor init/drive/step + core_init/core_step to inline into ptx_kernel, got: {defined_funcs}"
    )


# =============================================================================
# 4. Duplicate Same @bfm Class (ch0, ch1) + has_std_header=False subcode=9 Fault
# =============================================================================


class _SameChanState(State):
    d: u32 = 0
    prev_d: u32 = 0
    has_prev: u1 = 0


@bfm
class _SameChanBfm:
    state: _SameChanState
    drive_ports = {"d": (u32, 0)}
    observe_ports = {"q": u32}

    def drive(self, st: _SameChanState, out) -> None:
        out.d = st.d

    def step(self, st: _SameChanState, bus, rng) -> None:
        if st.has_prev != 0:
            check_eq(bus.q, st.prev_d, "chan_echo")
        st.prev_d = bus.d
        st.d = rng.u32()
        st.has_prev = u1(1)


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_duplicate_same_bfm_class_distinct_prng_streams_gpu_vs_cpu(tmp_path: Path) -> None:
    dut_sv = tmp_path / "dual_reg32.sv"
    dut_sv.write_text(_DUAL_REG32_SV, encoding="utf-8")

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="dual_reg32", reset_cycles=2)
        tb.attach(_SameChanBfm, name="ch0", ports={"d": "d0", "q": "q0"})
        tb.attach(_SameChanBfm, name="ch1", ports={"d": "d1", "q": "q1"})
        tb.cover("stream_sep", "q0 != q1", bins={"same": 0, "diff": 1}, when="q0 != 0 || q1 != 0")
        return tb

    res_gpu = _build().run(
        instances=32, cycles=64, seed=55, out_dir=tmp_path / "g", return_sigs=True, backend="gpu"
    )
    res_cpu = _build().run(
        instances=32, cycles=64, seed=55, out_dir=tmp_path / "c", return_sigs=True, backend="cpu"
    )

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.coverage == res_cpu.coverage
    assert res_gpu.coverage["stream_sep"]["diff"] > 0
    assert res_gpu.coverage["stream_sep"]["same"] == 0
    assert res_gpu.effectiveness is not None and res_cpu.effectiveness is not None
    assert res_gpu.effectiveness.assertions == res_cpu.effectiveness.assertions
    assert res_gpu.effectiveness.assertions["ch0.chan_echo"]["enabled"] > 0
    assert res_gpu.effectiveness.assertions["ch1.chan_echo"]["enabled"] > 0
    assert res_gpu.prng_streams == res_cpu.prng_streams
    ch0_key = next(k for k in res_gpu.prng_streams if k.endswith(":ch0"))
    ch1_key = next(k for k in res_gpu.prng_streams if k.endswith(":ch1"))
    assert res_gpu.prng_streams[ch0_key]["stream_id"] != res_gpu.prng_streams[ch1_key]["stream_id"]


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
@pytest.mark.parametrize("ret_code,expected_actual", [(-42, 42), (-1, 1)])
def test_custom_ctx_no_std_header_subcode9_fault_gpu_vs_cpu(
    tmp_path: Path, ret_code: int, expected_actual: int
) -> None:
    """has_std_header=False with state_bytes=16 (< 48!) returning -42 and -1:
    MUST report subcode=9 (even for -1, never colliding with OOB subcode=6!) with GPU vs CPU 0-Diff."""
    dut_sv = tmp_path / "simple_reg8.sv"
    dut_sv.write_text(_SIMPLE_REG8_SV, encoding="utf-8")

    actor_c = tmp_path / f"ext_fault_{expected_actual}.c"
    actor_c.write_text(
        f"""\
#include <stdint.h>
typedef struct {{ uint32_t cyc; uint32_t d; uint32_t _p0; uint32_t _p1; }} SmallCtx;
typedef struct {{ uint8_t d; }} In;
typedef struct {{ uint8_t q; }} Out;

void sf_init(void *raw_ctx, uint64_t seed) {{
    SmallCtx *c = (SmallCtx *)raw_ctx;
    c->cyc = 0u;
    c->d = (uint32_t)(seed & 0xFFu);
    c->_p0 = 0u; c->_p1 = 0u;
}}
void sf_drive(void *raw_ctx, void *raw_in) {{
    const SmallCtx *c = (const SmallCtx *)raw_ctx;
    ((In *)raw_in)->d = (uint8_t)(c->d & 0xFFu);
}}
int32_t sf_step(void *raw_ctx, const void *raw_in, const void *raw_out) {{
    SmallCtx *c = (SmallCtx *)raw_ctx;
    (void)raw_in; (void)raw_out;
    uint32_t cur = c->cyc;
    c->cyc = cur + 1u;
    c->d = (c->d + 3u) & 0xFFu;
    if (cur == 4u) {{
        return {ret_code};
    }}
    return 0;
}}
""",
        encoding="utf-8",
    )

    actor = ActorModel.from_c(
        actor_c,
        init_symbol="sf_init",
        drive_symbol="sf_drive",
        step_symbol="sf_step",
        state_bytes=16,
        drive_ports={"d": (u8, 0)},
        observe_ports={"q": u8},
        has_std_header=False,
    )

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="simple_reg8", reset_cycles=2)
        tb.attach(actor, name="ext", ports={"d": "d", "q": "q"})
        return tb

    res_gpu = _build().run(
        instances=16, cycles=16, seed=13, out_dir=tmp_path / f"g_{expected_actual}", return_sigs=True, backend="gpu"
    )
    res_cpu = _build().run(
        instances=16, cycles=16, seed=13, out_dir=tmp_path / f"c_{expected_actual}", return_sigs=True, backend="cpu"
    )

    assert not res_gpu.passed and not res_cpu.passed
    assert res_gpu.failed_instances == res_cpu.failed_instances == 16
    assert res_gpu.output_sigs == res_cpu.output_sigs
    fg, fc = res_gpu.first_fail, res_cpu.first_fail
    assert fg is not None and fc is not None
    assert fg.subcode == 9
    assert fg.actual == expected_actual
    assert fg.expected == 0
    assert (fg.instance_id, fg.fail_cycle, fg.checker_id, fg.subcode, fg.actual, fg.expected) == (
        fc.instance_id,
        fc.fail_cycle,
        fc.checker_id,
        fc.subcode,
        fc.actual,
        fc.expected,
    )


# =============================================================================
# 5. reset_policy="effective" vs "initial_only" Under mid_reset_prob=0.25
# =============================================================================


class _MidRstBfmState(State):
    cnt: u8 = 0
    rnd: u16 = 0


@bfm
class _MidRstBfm:
    state: _MidRstBfmState
    drive_ports = {"d_cnt": (u8, 0), "d_rnd": (u16, 0)}
    observe_ports = {"q_cnt": u8}

    def drive(self, st: _MidRstBfmState, out) -> None:
        out.d_cnt = st.cnt
        out.d_rnd = st.rnd

    def step(self, st: _MidRstBfmState, bus, rng) -> None:
        if st.cnt == u8(0):
            st.rnd = u16(rng.u32() & u32(0xFFFF))
        st.cnt = u8((u32(st.cnt) + u32(1)) & u32(0xFF))


@sequencer(drive_ports={"d_seq": (u8, 0)}, observe_ports={"q_seq": u8})
async def _mid_rst_seq(bus, rng) -> None:
    for i in range(12):
        bus.d_seq = u8(i + 1)
        await tick(1)
        check(u32(bus.q_seq) <= u32(12), "seq_ok")


class _PrngAdvMonState(State):
    has_first: u1 = 0
    first_rnd: u16 = 0
    changed: u1 = 0


@bfm
class _PrngAdvMonitorBfm:
    """Attached with reset_policy='initial_only' to observe whether _MidRstBfm's PRNG keeps
    advancing across mid-reset restarts (when q_cnt returns to 1 with a new q_rnd != first_rnd)."""

    state: _PrngAdvMonState
    drive_ports = {"d_prng_adv": (u1, 0)}
    observe_ports = {"q_cnt": u8, "q_rnd": u16}

    def drive(self, st: _PrngAdvMonState, out) -> None:
        out.d_prng_adv = st.changed

    def step(self, st: _PrngAdvMonState, bus, rng) -> None:
        if bus.q_cnt == u8(1):
            if st.has_first == u1(0):
                st.has_first = u1(1)
                st.first_rnd = bus.q_rnd
            elif bus.q_rnd != st.first_rnd:
                st.changed = u1(1)


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_reset_policy_effective_vs_initial_only_under_mid_reset_gpu_vs_cpu(tmp_path: Path) -> None:
    dut_sv = tmp_path / "mid_rst_obs_dut.sv"
    dut_sv.write_text(_MID_RST_OBS_DUT_SV, encoding="utf-8")

    def _build(policy: str) -> Bench:
        tb = Bench(sources=[dut_sv], top="mid_rst_obs_dut", reset_cycles=2, mid_reset_prob=0.25)
        tb.attach(
            _MidRstBfm,
            name="bfm0",
            ports={"d_cnt": "d_cnt", "d_rnd": "d_rnd", "q_cnt": "q_cnt"},
            reset_policy=policy,  # type: ignore[arg-type]
        )
        tb.attach(
            _mid_rst_seq,
            name="seq0",
            ports={"d_seq": "d_seq", "q_seq": "q_seq"},
            reset_policy=policy,  # type: ignore[arg-type]
        )
        tb.attach(
            _PrngAdvMonitorBfm,
            name="mon0",
            ports={"d_prng_adv": "d_prng_adv", "q_cnt": "q_cnt", "q_rnd": "q_rnd"},
            reset_policy="initial_only",
        )
        tb.cover("cnt_bins", "q_cnt", bins={"one": 1, "high": (32, 255)}, when="rst == 0")
        tb.cover("prng_adv", "q_prng_adv", bins={"zero": 0, "changed": 1})
        return tb

    res_eff_gpu = _build("effective").run(
        instances=32, cycles=64, seed=73, out_dir=tmp_path / "eff_g", return_sigs=True, backend="gpu"
    )
    res_eff_cpu = _build("effective").run(
        instances=32, cycles=64, seed=73, out_dir=tmp_path / "eff_c", return_sigs=True, backend="cpu"
    )
    res_init_gpu = _build("initial_only").run(
        instances=32, cycles=64, seed=73, out_dir=tmp_path / "init_g", return_sigs=True, backend="gpu"
    )
    res_init_cpu = _build("initial_only").run(
        instances=32, cycles=64, seed=73, out_dir=tmp_path / "init_c", return_sigs=True, backend="cpu"
    )

    # Both policies achieve GPU vs CPU 0-Diff
    assert res_eff_gpu.passed and res_eff_cpu.passed
    assert res_eff_gpu.output_sigs == res_eff_cpu.output_sigs
    assert res_eff_gpu.coverage == res_eff_cpu.coverage
    assert res_eff_gpu.effectiveness == res_eff_cpu.effectiveness

    assert res_init_gpu.passed and res_init_cpu.passed
    assert res_init_gpu.output_sigs == res_init_cpu.output_sigs
    assert res_init_gpu.coverage == res_init_cpu.coverage
    assert res_init_gpu.effectiveness == res_init_cpu.effectiveness

    # Observable divergence between "effective" and "initial_only"
    assert res_eff_gpu.output_sigs != res_init_gpu.output_sigs

    # "effective" resets actor state/pc on mid-reset while keeping PRNG advancing
    assert res_eff_gpu.coverage["cnt_bins"]["one"] > 32
    assert res_eff_gpu.coverage["prng_adv"]["changed"] > 0

    # "initial_only" does NOT reset actor state/pc on mid-reset
    assert res_init_gpu.coverage["cnt_bins"]["one"] <= 32
    assert res_init_gpu.coverage["cnt_bins"]["high"] > 0
    assert res_init_gpu.effectiveness is not None and res_eff_gpu.effectiveness is not None
    assert res_init_gpu.effectiveness.assertions["seq0.seq_ok"]["enabled"] == 32 * 12
    assert (
        res_eff_gpu.effectiveness.assertions["seq0.seq_ok"]["enabled"]
        != res_init_gpu.effectiveness.assertions["seq0.seq_ok"]["enabled"]
    )


# =============================================================================
# 6. External ActorModel >64b Wide Port (72b) + Signed 8-bit GPU vs CPU Parity
# =============================================================================

_WIDE72_ACTOR_C = """\
#include <stdint.h>

typedef struct {
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
    uint32_t exp0;
    uint32_t exp1;
    uint32_t exp2;
    uint32_t step_cnt;
    uint32_t _pad;
} Wide72Ctx;

typedef struct {
    uint32_t din[3];
    uint32_t _pad;
} Wide72In;

typedef struct {
    uint32_t dout[3];
    uint32_t _pad;
} Wide72Out;

void w72_init(void *raw_ctx, uint64_t seed) {
    Wide72Ctx *c = (Wide72Ctx *)raw_ctx;
    uint32_t lo = (uint32_t)seed;
    uint32_t hi = (uint32_t)(seed >> 32);
    c->w0 = lo ^ 0x13579BDFu;
    c->w1 = (hi * 2654435761u) ^ 0x2468ACE0u;
    c->w2 = (lo ^ hi) & 0xFFu;
    c->exp0 = 0u;
    c->exp1 = 0u;
    c->exp2 = 0u;
    c->step_cnt = 0u;
    c->_pad = 0u;
}

void w72_drive(void *raw_ctx, void *raw_in) {
    const Wide72Ctx *c = (const Wide72Ctx *)raw_ctx;
    Wide72In *in = (Wide72In *)raw_in;
    in->din[0] = c->w0;
    in->din[1] = c->w1;
    /* Intentionally pollute unused upper 24 bits of limb 2 to verify top-limb masking! */
    in->din[2] = 0xDEADBE00u | (c->w2 & 0xFFu);
    in->_pad = 0u;
}

int32_t w72_step(void *raw_ctx, const void *raw_in, const void *raw_out) {
    Wide72Ctx *c = (Wide72Ctx *)raw_ctx;
    const Wide72In *in = (const Wide72In *)raw_in;
    const Wide72Out *out = (const Wide72Out *)raw_out;

    /* Repacked effective din[2] and observed dout[2] MUST have upper 24 bits masked to zero */
    if ((in->din[2] & 0xFFFFFF00u) != 0u) {
        return -11;
    }
    if ((out->dout[2] & 0xFFFFFF00u) != 0u) {
        return -12;
    }
    if (c->step_cnt > 0u) {
        if (out->dout[0] != c->exp0 || out->dout[1] != c->exp1 || out->dout[2] != c->exp2) {
            return -13;
        }
    }

    c->exp0 = in->din[0] ^ 0xA5A5A5A5u;
    c->exp1 = in->din[1] + 0x12345678u;
    c->exp2 = (in->din[2] ^ 0x5Au) & 0xFFu;

    c->w0 = (c->w0 * 1664525u + 1013904223u) ^ out->dout[1];
    c->w1 = (c->w1 * 22695477u + 1u) ^ out->dout[0];
    c->w2 = (c->w2 + out->dout[2] + 7u) & 0xFFu;
    c->step_cnt += 1u;
    return 0;
}
"""


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_external_actor_72bit_wide_port_top_limb_masking_gpu_vs_cpu_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "wide72_dut.sv"
    dut_sv.write_text(_WIDE72_DUT_SV, encoding="utf-8")
    act_c = tmp_path / "wide72_actor.c"
    act_c.write_text(_WIDE72_ACTOR_C, encoding="utf-8")

    actor = ActorModel.from_c(
        act_c,
        init_symbol="w72_init",
        drive_symbol="w72_drive",
        step_symbol="w72_step",
        state_bytes=32,
        drive_ports={"din": (72, 0)},
        observe_ports={"dout": 72},
        has_std_header=False,
    )

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="wide72_dut", reset_cycles=2)
        tb.attach(actor, name="w72", ports={"din": "din", "dout": "dout"})
        return tb

    res_gpu = _build().run(
        instances=32, cycles=64, seed=77, out_dir=tmp_path / "g", return_sigs=True, backend="gpu"
    )
    res_cpu = _build().run(
        instances=32, cycles=64, seed=77, out_dir=tmp_path / "c", return_sigs=True, backend="cpu"
    )

    assert res_gpu.passed, f"GPU 72-bit actor failed: {res_gpu.first_fail}"
    assert res_cpu.passed, f"CPU 72-bit actor failed: {res_cpu.first_fail}"
    assert res_gpu.output_sigs == res_cpu.output_sigs


class _Signed8BfmState(State):
    val: i8 = i8(-1)
    prev_val: i8 = i8(0)
    has_prev: u1 = 0


@bfm
class _Signed8Bfm:
    state: _Signed8BfmState
    drive_ports = {"d": (i8, 0)}
    observe_ports = {"q": i8}

    def drive(self, st: _Signed8BfmState, out) -> None:
        out.d = st.val

    def step(self, st: _Signed8BfmState, bus, rng) -> None:
        if st.has_prev != 0:
            check_eq(bus.q, st.prev_val, "s8_echo")
            if st.prev_val < i8(0):
                check(bus.q < i8(0), "s8_neg_ok")
        st.prev_val = bus.d
        # Alternate negative and non-negative 8-bit signed values including -1 (0xFF) and -128 (0x80)
        r: u32 = rng.u32() & u32(0xFF)
        st.val = i8(r)
        st.has_prev = u1(1)


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_signed_8bit_port_gpu_vs_cpu_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "signed8_dut.sv"
    dut_sv.write_text(_SIGNED8_DUT_SV, encoding="utf-8")

    # 1. Exact q < 0 on 8'hFF (-1) GPU vs CPU 0-Diff (passing)
    def _build_const_neg() -> Bench:
        tb = Bench(sources=[dut_sv], top="signed8_dut", reset_cycles=2)
        tb.drive_const("d", 0xFF)
        tb.assert_always("is_neg", "q < 0", when="q != 0")
        return tb

    rg_ok = _build_const_neg().run(
        instances=16, cycles=16, seed=1, out_dir=tmp_path / "ok_g", return_sigs=True, backend="gpu"
    )
    rc_ok = _build_const_neg().run(
        instances=16, cycles=16, seed=1, out_dir=tmp_path / "ok_c", return_sigs=True, backend="cpu"
    )
    assert rg_ok.passed and rc_ok.passed
    assert rg_ok.output_sigs == rc_ok.output_sigs
    assert rg_ok.effectiveness == rc_ok.effectiveness
    assert rg_ok.effectiveness is not None
    assert rg_ok.effectiveness.assertions["is_neg"]["enabled"] > 0

    # 2. Failing assertion q >= 0 on 8'hFF (-1) GPU vs CPU 0-Diff
    def _build_const_fail() -> Bench:
        tb = Bench(sources=[dut_sv], top="signed8_dut", reset_cycles=2)
        tb.drive_const("d", 0xFF)
        tb.assert_always("must_be_nonneg", "q >= 0", when="q != 0")
        return tb

    rg_fail = _build_const_fail().run(
        instances=16, cycles=16, seed=1, out_dir=tmp_path / "fl_g", return_sigs=True, backend="gpu"
    )
    rc_fail = _build_const_fail().run(
        instances=16, cycles=16, seed=1, out_dir=tmp_path / "fl_c", return_sigs=True, backend="cpu"
    )
    assert not rg_fail.passed and not rc_fail.passed
    assert rg_fail.failed_instances == rc_fail.failed_instances == 16
    assert rg_fail.output_sigs == rc_fail.output_sigs
    assert rg_fail.first_fail is not None and rc_fail.first_fail is not None
    assert (
        rg_fail.first_fail.instance_id,
        rg_fail.first_fail.fail_cycle,
        rg_fail.first_fail.checker_id,
        rg_fail.first_fail.subcode,
    ) == (
        rc_fail.first_fail.instance_id,
        rc_fail.first_fail.fail_cycle,
        rc_fail.first_fail.checker_id,
        rc_fail.first_fail.subcode,
    )

    # 3. Signed i8 @bfm driving full signed range [-128, 127] with GPU vs CPU 0-Diff
    def _build_bfm() -> Bench:
        tb = Bench(sources=[dut_sv], top="signed8_dut", reset_cycles=2)
        tb.attach(_Signed8Bfm, name="s8", ports={"d": "d", "q": "q"})
        tb.cover("q_sign", "q < 0", bins={"nonneg": 0, "neg": 1})
        return tb

    rg_b = _build_bfm().run(
        instances=32, cycles=64, seed=91, out_dir=tmp_path / "bfm_g", return_sigs=True, backend="gpu"
    )
    rc_b = _build_bfm().run(
        instances=32, cycles=64, seed=91, out_dir=tmp_path / "bfm_c", return_sigs=True, backend="cpu"
    )
    assert rg_b.passed and rc_b.passed
    assert rg_b.output_sigs == rc_b.output_sigs
    assert rg_b.coverage == rc_b.coverage
    assert rg_b.coverage["q_sign"]["neg"] > 0 and rg_b.coverage["q_sign"]["nonneg"] > 0
    assert rg_b.effectiveness == rc_b.effectiveness
