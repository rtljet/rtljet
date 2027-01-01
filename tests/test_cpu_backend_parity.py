"""Phase 3 tests: Same-source Verilator CPU backend, GPU vs CPU 0-Diff parity,
shared StimulusPlan, external bare-metal LLVM fixture, R26a caching,
immutable PTX/Manifest, CPU repro + R10 minimization, and negative gates."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import rtljet.verify.bench as bench_mod
from rtljet.compiler.stimulus import InputConstraint
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.minimize import make_cpu_actor_predicate, minimize_tape
from rtljet.repro.tape import read_tape
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    ActorModel,
    Array,
    Bench,
    RefModel,
    State,
    await_until,
    bfm,
    check,
    check_eq,
    debug_log,
    i32,
    seq_helper,
    sequencer,
    tick,
    u1,
    u8,
    u32,
)
from rtljet.verify.cpu_runner import run_bench_cpu

_HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and detect_gpu())
_HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "baremetal_llvm_actor"


# =============================================================================
# Shared RTL Fixtures
# =============================================================================

_DUAL_ECHO_SV = """\
module dual_echo (
  input  logic       clk,
  input  logic       rst,
  input  logic       en0,
  input  logic [7:0] d0,
  input  logic       en1,
  input  logic [7:0] d1,
  input  logic [7:0] cfg,
  output logic [7:0] q0,
  output logic [7:0] q1,
  output logic [7:0] sum_q
);
  logic [7:0] unreset_tag /* verilator public_flat_rw */;
  always_ff @(posedge clk) begin
    if (rst) begin
      q0 <= 8'd0;
      q1 <= 8'd0;
    end else begin
      if (en0) q0 <= d0;
      if (en1) q1 <= d1;
      unreset_tag <= unreset_tag ^ d0;
    end
  end
  assign sum_q = q0 + q1 + cfg + (unreset_tag & 8'h0F);
endmodule
"""

_WIDE_STIM_SV = """\
module wide_stim_dut (
  input  logic        clk,
  input  logic        rst,
  input  logic [7:0]  act_d,
  input  logic [7:0]  c_port,
  input  logic        r_port,
  input  logic [15:0] z_bias,
  input  logic [15:0] a_sticky,
  input  logic [7:0]  m_enum,
  input  logic [47:0] u_wide48,
  input  logic [95:0] u_wide96,
  output logic [31:0] out_fold
);
  always_ff @(posedge clk) begin
    if (rst) begin
      out_fold <= 32'd0;
    end else begin
      out_fold <= {act_d, c_port, a_sticky[7:0], m_enum}
                ^ {15'd0, r_port, z_bias}
                ^ u_wide48[31:0] ^ {16'd0, u_wide48[47:32]}
                ^ u_wide96[31:0] ^ u_wide96[63:32] ^ u_wide96[95:64];
    end
  end
endmodule
"""

_PRIORITY_FAIL_SV = """\
module prio_fail_dut (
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

_SIMPLE_REG_SV = """\
module simple_reg (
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

_RTL_ASSERT_SV = """\
module rtl_assert_dut (
  input  logic       clk,
  input  logic       rst,
  input  logic [7:0] d,
  output logic [7:0] q
);
  always_ff @(posedge clk) begin
    if (rst) q <= 8'd0;
    else begin
      q <= d;
      assert (d != 8'hFF);
    end
  end
endmodule
"""

_REF_SUM_C = """\
#include <stdint.h>
uint32_t ref_sum(uint32_t q0, uint32_t q1, uint32_t cfg) {
    return (q0 + q1 + cfg) & 0xFFu;
}
"""

_REF_BAD_EXPECT_C = """\
#include <stdint.h>
uint32_t ref_bad(uint32_t d) {
    return (d ^ 0xFFu) & 0xFFu;
}
"""

_CUSTOM_ACTOR_C = """\
#include <stdint.h>
typedef struct { uint32_t val; uint32_t seed_lo; uint32_t _p0; uint32_t _p1; } Ctx;
typedef struct { uint8_t cfg; } In;
typedef struct { uint8_t sum_q; } Out;

void cust_init(void *raw_ctx, uint64_t seed) {
    Ctx *c = (Ctx *)raw_ctx;
    c->seed_lo = (uint32_t)seed;
    c->val = (uint32_t)(seed & 0xFFu);
    c->_p0 = 0; c->_p1 = 0;
}
void cust_drive(void *raw_ctx, void *raw_in) {
    const Ctx *c = (const Ctx *)raw_ctx;
    In *in = (In *)raw_in;
    in->cfg = (uint8_t)(c->val & 0xFFu);
}
int32_t cust_step(void *raw_ctx, const void *raw_in, const void *raw_out) {
    Ctx *c = (Ctx *)raw_ctx;
    (void)raw_in; (void)raw_out;
    c->val = (c->val * 17u + 5u + (c->seed_lo & 7u)) & 0xFFu;
    return 0;
}
"""


# =============================================================================
# 1. Comprehensive GPU vs CPU 0-Diff Parity (32 inst x 256 cyc)
# =============================================================================


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_gpu_vs_cpu_full_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "dual_echo.sv"
    dut_sv.write_text(_DUAL_ECHO_SV, encoding="utf-8")
    ref_c = tmp_path / "ref_sum.c"
    ref_c.write_text(_REF_SUM_C, encoding="utf-8")
    cust_c = tmp_path / "cust_actor.c"
    cust_c.write_text(_CUSTOM_ACTOR_C, encoding="utf-8")

    class EchoState(State):
        mem: Array[u8, 8] = (0, 0, 0, 0, 0, 0, 0, 0)
        idx: u8 = 0
        last_d: u8 = 0
        has_prev: u1 = 0

    @bfm
    class DualEchoBfm:
        state: EchoState
        drive_ports = {"en": (u1, 0), "d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.en = u1(1)
            bus.d = st.last_d

        def step(self, st, bus, rng):
            if st.has_prev != 0:
                check_eq(bus.q, st.mem[st.idx], "echo_match")
            st.idx = u8((u32(st.idx) + 1) & 7)
            st.mem[st.idx] = bus.d
            st.last_d = u8(rng.bits(8))
            st.has_prev = u1(1)

    @seq_helper
    async def drive_pulse(bus, rng, n_ticks: u32) -> None:
        bus.en = u1(1)
        bus.d = u8(rng.bits(8))
        await tick(1)
        bus.en = u1(0)
        await tick(1)

    @sequencer(drive_ports={"en": (u1, 0), "d": (u8, 0)}, observe_ports={"q": u8})
    async def echo_seq(bus, rng) -> None:
        for i in range(6):
            await drive_pulse(bus, rng, u32(1))
            check(u32(bus.q) <= 255, "q_range")
        await await_until(u32(bus.q) <= 255, timeout=4)

    cust_actor = ActorModel.from_c(
        cust_c,
        init_symbol="cust_init",
        drive_symbol="cust_drive",
        step_symbol="cust_step",
        state_bytes=16,
        drive_ports={"cfg": (u8, 0)},
        observe_ports={"sum_q": u8},
        has_std_header=False,
    )

    def _build_bench() -> Bench:
        tb = Bench(
            sources=[dut_sv],
            top="dual_echo",
            reset_cycles=2,
            mid_reset_prob=0.02,
            random_init=True,
        )
        tb.attach(DualEchoBfm, name="ch0", ports={"en": "en0", "d": "d0", "q": "q0"})
        tb.attach(echo_seq, name="seq1", ports={"en": "en1", "d": "d1", "q": "q1"})
        tb.attach(cust_actor, name="cfg_drv", ports={"cfg": "cfg", "sum_q": "sum_q"})
        tb.compare(
            RefModel.from_c(
                "#include <stdint.h>\nuint32_t ref_q0(uint32_t q0) { return q0 & 0xFFu; }\n",
                entry="ref_q0",
                inputs={"q0": "q0"},
                outputs={"out": "q0"},
            ),
            name="q0_cmp",
            align="same_cycle",
        )
        tb.assert_always("prev_q0_ok", "q0 == prev(q0) || en0 == 1 || prev(en0) == 1 || rst == 1 || prev(rst) == 1")
        tb.assert_always("bitnot_ok", "~q0 == (q0 ^ 255)")
        tb.cover("q0_lo", "q0", bins={"zero": 0, "low": (1, 127), "high": (128, 255)})
        return tb

    tb_gpu = _build_bench()
    tb_cpu = _build_bench()

    res_gpu = tb_gpu.run(
        instances=32,
        cycles=256,
        seed=42,
        out_dir=tmp_path / "gpu_out",
        return_sigs=True,
        backend="gpu",
    )
    res_cpu = tb_cpu.run(
        instances=32,
        cycles=256,
        seed=42,
        out_dir=tmp_path / "cpu_out",
        return_sigs=True,
        backend="cpu",
    )

    assert res_gpu.passed is True
    assert res_cpu.passed is True
    assert res_gpu.failed_instances == res_cpu.failed_instances == 0
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.coverage == res_cpu.coverage
    assert set(res_gpu.witnesses.keys()) == set(res_cpu.witnesses.keys())
    for cname, bmap in res_gpu.witnesses.items():
        for bname, gw in bmap.items():
            cw = res_cpu.witnesses[cname][bname]
            assert (gw.cycle, gw.instance_id) == (cw.cycle, cw.instance_id)
    assert res_gpu.effectiveness is not None and res_cpu.effectiveness is not None
    assert res_gpu.effectiveness.assertions == res_cpu.effectiveness.assertions
    assert res_gpu.prng_streams == res_cpu.prng_streams
    assert len(res_cpu.prng_streams) > 0


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_gpu_vs_cpu_stop_on_all_done_and_refmodel_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "simple_reg.sv"
    dut_sv.write_text(_SIMPLE_REG_SV, encoding="utf-8")
    ref_c = tmp_path / "ref_echo.c"
    ref_c.write_text(
        "#include <stdint.h>\nuint32_t ref_echo(uint32_t d) { return d & 0xFFu; }\n",
        encoding="utf-8",
    )

    @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
    async def short_seq(bus, rng) -> None:
        for _ in range(10):
            bus.d = u8(rng.bits(8))
            await tick(1)
            check(u32(bus.q) <= 255, "q_ok")

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="simple_reg", reset_cycles=2, stop_on_all_done=True)
        tb.attach(short_seq, name="seq", ports={"d": "d", "q": "q"})
        tb.compare(
            RefModel.from_c(ref_c, entry="ref_echo", inputs={"d": "d"}, outputs={"out": "q"}),
            name="echo_cmp",
            align="fixed",
            latency=1,
        )
        return tb

    res_gpu = _build().run(instances=32, cycles=128, seed=7, out_dir=tmp_path / "g", return_sigs=True, backend="gpu")
    res_cpu = _build().run(instances=32, cycles=128, seed=7, out_dir=tmp_path / "c", return_sigs=True, backend="cpu")

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.effectiveness.compares == res_cpu.effectiveness.compares
    assert res_gpu.effectiveness.assertions == res_cpu.effectiveness.assertions


# =============================================================================
# 2. Shared StimulusPlan 0-Diff Parity (mixed driven/undriven/constraints/wide)
# =============================================================================


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_shared_stimulus_plan_gpu_vs_cpu_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "wide_stim_dut.sv"
    dut_sv.write_text(_WIDE_STIM_SV, encoding="utf-8")

    class StimSt(State):
        v: u8 = 1

    @bfm
    class ActDrv:
        state: StimSt
        drive_ports = {"act_d": (u8, 0)}
        observe_ports = {"out_fold": u32}

        def drive(self, st, bus):
            bus.act_d = st.v

        def step(self, st, bus, rng):
            st.v = u8(rng.bits(8))

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="wide_stim_dut", reset_cycles=2)
        tb.attach(ActDrv, name="drv", ports={"act_d": "act_d", "out_fold": "out_fold"})
        tb.drive_const("c_port", 0xA5)
        tb.drive_ready("r_port", prob=0.75)
        # Intentionally non-alphabetical declaration order!
        tb.constrain_input("z_bias", InputConstraint.bias(0.25))
        tb.constrain_input("a_sticky", InputConstraint.sticky(4))
        tb.constrain_input("m_enum", InputConstraint.enum([0x11, 0x22, 0x33, 0x44]))
        return tb

    res_gpu = _build().run(instances=32, cycles=128, seed=99, out_dir=tmp_path / "g", return_sigs=True, backend="gpu")
    res_cpu = _build().run(instances=32, cycles=128, seed=99, out_dir=tmp_path / "c", return_sigs=True, backend="cpu")

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.prng_streams == res_cpu.prng_streams
    assert len(res_cpu.prng_streams) > 0
    # Verify non-alphabetical declaration order is preserved in StimulusPlan constraint_idx
    from rtljet.frontend.netlist import load_yosys_json
    from rtljet.frontend.yosys import synthesize_to_json
    from rtljet.verify.word_adapter import build_stimulus_plan

    nl_j = tmp_path / "ws.json"
    synthesize_to_json([dut_sv], "wide_stim_dut", nl_j, mode="word")
    nl = load_yosys_json(nl_j, top="wide_stim_dut")
    plan = build_stimulus_plan(_build().lower(), nl, "clk", "rst", False)
    c_idx = {e.port_name: e.constraint_idx for e in plan.entries if e.kind == "constraint"}
    assert c_idx == {"z_bias": 0, "a_sticky": 1, "m_enum": 2}


# =============================================================================
# 3. Multi-Instance first_fail, Same-Cycle Priority & Signed/OOB 0-Diff
# =============================================================================


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_first_fail_priority_and_signed_payload_gpu_vs_cpu_parity(tmp_path: Path) -> None:
    dut_sv = tmp_path / "prio_fail_dut.sv"
    dut_sv.write_text(_PRIORITY_FAIL_SV, encoding="utf-8")
    ref_c = tmp_path / "ref_bad.c"
    ref_c.write_text(_REF_BAD_EXPECT_C, encoding="utf-8")

    class FailSt(State):
        cnt: u32 = 0

    @bfm
    class SignedFailBfm:
        state: FailSt
        drive_ports = {"d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.d = u8(st.cnt & 0xFF)

        def step(self, st, bus, rng):
            st.cnt += 1
            if st.cnt == 5:
                a: i32 = i32(-7)
                e: i32 = i32(-3)
                check_eq(a, e, "signed_cmp")

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="prio_fail_dut", reset_cycles=2)
        tb.attach(SignedFailBfm, name="act", ports={"d": "d", "q": "q"})
        tb.compare(
            RefModel.from_c(ref_c, entry="ref_bad", inputs={"d": "d"}, outputs={"out": "q"}),
            name="bad_cmp",
            align="same_cycle",
            when="d == 4",
        )
        tb.assert_always("bad_asrt", "d != 4")
        return tb

    res_gpu = _build().run(instances=16, cycles=32, seed=11, out_dir=tmp_path / "g", return_sigs=True, backend="gpu")
    res_cpu = _build().run(instances=16, cycles=32, seed=11, out_dir=tmp_path / "c", return_sigs=True, backend="cpu")

    assert not res_gpu.passed and not res_cpu.passed
    assert res_gpu.failed_instances == res_cpu.failed_instances == 16
    fg, fc = res_gpu.first_fail, res_cpu.first_fail
    assert fg is not None and fc is not None
    # Priority 1 (Actor check_eq) must win over Compare & Assertion on the same cycle!
    assert (fg.instance_id, fg.fail_cycle, fg.checker_id, fg.subcode, fg.actual, fg.expected) == (
        fc.instance_id,
        fc.fail_cycle,
        fc.checker_id,
        fc.subcode,
        fc.actual,
        fc.expected,
    )
    assert fg.actual == -7 and fg.expected == -3
    assert fg.subcode == 8  # actor_check_fail


# =============================================================================
# 4. External Bare-Metal LLVM Static Fixture GPU vs CPU 0-Diff
# =============================================================================


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_baremetal_llvm_actor_fixture_gpu_vs_cpu_parity(tmp_path: Path) -> None:
    proto_ll = FIXTURES_DIR / "proto_fsm.ll"
    proto_shim_c = FIXTURES_DIR / "proto_shim.c"
    assert proto_ll.is_file() and proto_shim_c.is_file(), "Static bare-metal LLVM fixture missing"

    dut_sv = tmp_path / "simple_reg.sv"
    dut_sv.write_text(_SIMPLE_REG_SV, encoding="utf-8")

    # Compile shim C + link external bare-metal proto_fsm.ll for both targets
    actor = ActorModel.from_c(
        proto_shim_c,
        init_symbol="proto_actor_init",
        drive_symbol="proto_actor_drive",
        step_symbol="proto_actor_step",
        state_bytes=16,
        drive_ports={"d": (u8, 0)},
        observe_ports={"q": u8},
        has_std_header=False,
        link_llvm=(proto_ll,),
        include_dirs=(FIXTURES_DIR,),
    )

    def _build() -> Bench:
        tb = Bench(sources=[dut_sv], top="simple_reg", reset_cycles=2)
        tb.attach(actor, name="bm_proto", ports={"d": "d", "q": "q"})
        return tb

    res_gpu = _build().run(instances=32, cycles=128, seed=123, out_dir=tmp_path / "g", return_sigs=True, backend="gpu")
    res_cpu = _build().run(instances=32, cycles=128, seed=123, out_dir=tmp_path / "c", return_sigs=True, backend="cpu")

    assert res_gpu.passed and res_cpu.passed
    assert res_gpu.output_sigs == res_cpu.output_sigs


# =============================================================================
# 5. R26a Cache Hit & Invalidation + Immutable PTX/Manifest Non-Overwrite
# =============================================================================


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_r26a_cache_hit_and_invalidation_and_immutable_manifests(tmp_path: Path) -> None:
    dut_sv = tmp_path / "simple_reg.sv"
    dut_sv.write_text(_SIMPLE_REG_SV, encoding="utf-8")
    cust_c = tmp_path / "cust.c"
    cust_c.write_text(_CUSTOM_ACTOR_C, encoding="utf-8")

    def _make_tb() -> Bench:
        tb = Bench(sources=[dut_sv], top="simple_reg", reset_cycles=2)
        tb.attach(
            ActorModel.from_c(
                cust_c,
                init_symbol="cust_init",
                drive_symbol="cust_drive",
                step_symbol="cust_step",
                state_bytes=16,
                drive_ports={"cfg": (u8, 0)},
                observe_ports={"sum_q": u8},
                has_std_header=False,
            ),
            name="c",
            ports={"cfg": "d", "sum_q": "q"},
        )
        return tb

    tb1 = _make_tb()
    res1, hit1 = run_bench_cpu(tb1, tb1.lower(), instances=4, cycles=16, seed=1, out_dir=tmp_path / "c1")
    tb2 = _make_tb()
    res2, hit2 = run_bench_cpu(tb2, tb2.lower(), instances=4, cycles=16, seed=1, out_dir=tmp_path / "c2")
    assert hit2 is True
    assert res1.output_sigs == res2.output_sigs

    # Modify actor C source -> R26a cache MUST invalidate!
    cust_c.write_text(_CUSTOM_ACTOR_C.replace("17u + 5u", "19u + 7u"), encoding="utf-8")
    tb3 = _make_tb()
    res3, hit3 = run_bench_cpu(tb3, tb3.lower(), instances=4, cycles=16, seed=1, out_dir=tmp_path / "c3")
    assert hit3 is False
    assert res3.output_sigs != res1.output_sigs

    # Immutable content-addressed GPU PTX & Manifest non-overwrite in shared out_dir
    shared_out = tmp_path / "shared_gpu"
    g1 = Bench(sources=[dut_sv], top="simple_reg", reset_cycles=2).run(instances=16, cycles=16, seed=1, out_dir=shared_out, backend="gpu")
    g2 = Bench(sources=[dut_sv], top="simple_reg", reset_cycles=3).run(instances=16, cycles=16, seed=1, out_dir=shared_out, backend="gpu")
    assert g1.manifest_path != g2.manifest_path
    assert g1.manifest_path.is_file() and g2.manifest_path.is_file()


# =============================================================================
# 6. CPU repro(), debug_log (GPU no-op vs CPU stderr), Witness repro & R10 Minimization
# =============================================================================


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_cpu_repro_debug_log_and_r10_actor_minimization(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dut_sv = tmp_path / "simple_reg.sv"
    dut_sv.write_text(_SIMPLE_REG_SV, encoding="utf-8")

    class LogFailSt(State):
        cnt: u32 = 0

    @bfm
    class LogFailBfm:
        state: LogFailSt
        drive_ports = {"d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.d = u8(st.cnt & 0xFF)

        def step(self, st, bus, rng):
            if st.cnt == 3:
                debug_log("step3", st.cnt, u32(bus.q))
            st.cnt += 1
            if st.cnt == 12:
                check(0, "late_fail")

    tb = Bench(sources=[dut_sv], top="simple_reg", reset_cycles=2)
    tb.attach(LogFailBfm, name="lf", ports={"d": "d", "q": "q"})
    tb.cover("q_hit", "q", bins={"five": 5})

    # GPU runs silently (debug_log folded to no-op)
    res_gpu = tb.run(instances=8, cycles=40, seed=5, out_dir=tmp_path / "g", backend="gpu")
    assert not res_gpu.passed
    assert res_gpu.first_fail is not None and res_gpu.first_fail.fail_cycle == 11

    # CPU emits debug_log to stderr & direct VCD
    direct_vcd = tmp_path / "direct.vcd"
    res_cpu = tb.run(
        instances=8,
        cycles=40,
        seed=5,
        out_dir=tmp_path / "c",
        backend="cpu",
        waveform=direct_vcd,
        waveform_instance=0,
    )
    err_txt = capsys.readouterr().err
    assert "lf.step3: v0=3" in err_txt
    assert direct_vcd.is_file() and direct_vcd.stat().st_size > 0
    assert not res_cpu.passed and res_cpu.first_fail is not None
    assert res_cpu.first_fail.fail_cycle == 11

    # Default non-waveform CPU run -> first_fail.repro() (trace-enabled) MUST succeed with matching artifact_hash!
    res_cpu_notrace = tb.run(instances=8, cycles=40, seed=5, out_dir=tmp_path / "c_nt", backend="cpu")
    assert not res_cpu_notrace.passed and res_cpu_notrace.first_fail is not None
    rep_nt = res_cpu_notrace.first_fail.repro(waveform_out=tmp_path / "repro_nt.vcd")
    assert rep_nt.parity_ok is True and (tmp_path / "repro_nt.vcd").is_file()

    # CPU first_fail.repro() produces verified VCD + .tape v2 without CUDA
    repro_vcd = tmp_path / "repro.vcd"
    repro_tape = tmp_path / "repro.tape"
    rep = res_cpu.first_fail.repro(waveform_out=repro_vcd, tape_out=repro_tape)
    assert rep.parity_ok is True
    assert repro_vcd.is_file() and repro_tape.is_file()
    hdr, _ = read_tape(repro_tape)
    assert hdr.cycles == 40  # Original horizon preserved

    # CPU witness.repro() produces verified VCD without CUDA
    wit = res_cpu.witnesses["q_hit"]["five"]
    wit_vcd = tmp_path / "wit.vcd"
    wrep = wit.repro(waveform_out=wit_vcd)
    assert wrep.parity_ok is True and wit_vcd.is_file()

    # R10 Actor minimization via make_cpu_actor_predicate shrinks 40 cycles -> 12 cycles
    min_tape = tmp_path / "min.tape"
    pred = make_cpu_actor_predicate(
        tb,
        out_dir=tmp_path / "min_cache",
        checker_id=res_cpu.first_fail.checker_id,
        subcode=res_cpu.first_fail.subcode,
    )
    mres = minimize_tape(repro_tape, pred, out_tape=min_tape, minimize_ports=False)
    assert mres.minimized_cycles == 12


# =============================================================================
# 7. Negative Gates (Support Matrix, nm -u Audit, D4=B No Silent Fallback)
# =============================================================================


@pytest.mark.skipif(not _HAS_CPU_STACK, reason="Requires CPU Verilator stack")
def test_cpu_negative_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dut_sv = tmp_path / "simple_reg.sv"
    dut_sv.write_text(_SIMPLE_REG_SV, encoding="utf-8")

    # 1. JSON-only rejected
    dummy_json = tmp_path / "net.json"
    dummy_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        Bench(sources=[dummy_json], top="simple_reg").run(instances=4, cycles=8, out_dir=tmp_path / "j", backend="cpu")

    # 2. RTL $assert rejected
    asrt_sv = tmp_path / "rtl_assert_dut.sv"
    asrt_sv.write_text(_RTL_ASSERT_SV, encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        Bench(sources=[asrt_sv], top="rtl_assert_dut").run(instances=4, cycles=8, out_dir=tmp_path / "a", backend="cpu")

    # 3. Cross rejected
    tb_cr = Bench(sources=[dut_sv], top="simple_reg")
    c1 = tb_cr.cover("c1", "q", bins={"z": 0})
    c2 = tb_cr.cover("c2", "d", bins={"z": 0})
    tb_cr.cross("cx", c1, c2)
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        tb_cr.run(instances=4, cycles=8, out_dir=tmp_path / "x", backend="cpu")

    # 4. align="ordered" rejected
    ref_c = tmp_path / "ref_o.c"
    ref_c.write_text("#include <stdint.h>\nuint32_t r(uint32_t d){return d;}\n", encoding="utf-8")
    tb_ord = Bench(sources=[dut_sv], top="simple_reg")
    tb_ord.compare(RefModel.from_c(ref_c, entry="r", inputs={"d": "d"}, outputs={"out": "q"}), name="co", align="ordered")
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        tb_ord.run(instances=4, cycles=8, out_dir=tmp_path / "o", backend="cpu")


    # 6. Stage 1 rejects libc/libm calls; Host .o nm -u audit catches unresolved symbols
    bad_c = tmp_path / "bad_libc.c"
    bad_c.write_text(
        """\
#include <stdint.h>
extern double sin(double);
void b_init(void *c, uint64_t s) { (void)c; (void)s; }
void b_drive(void *c, void *i) { (void)c; (void)i; }
int32_t b_step(void *c, const void *i, const void *o) {
    (void)c; (void)o;
    return (int32_t)sin((double)(*(const uint8_t *)i));
}
""",
        encoding="utf-8",
    )
    tb_bad = Bench(sources=[dut_sv], top="simple_reg")
    tb_bad.attach(
        ActorModel.from_c(
            bad_c,
            init_symbol="b_init",
            drive_symbol="b_drive",
            step_symbol="b_step",
            state_bytes=16,
            drive_ports={"d": (u8, 0)},
            observe_ports={"q": u8},
            has_std_header=False,
        ),
        name="bad",
        ports={"d": "d", "q": "q"},
    )
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        tb_bad.run(instances=2, cycles=8, out_dir=tmp_path / "bad", backend="cpu")

    # Directly verify platform-normalized nm -u audit catches unresolved libc/libm symbols in Host .o
    from rtljet.verify.cpu_runner import audit_host_object_symbols

    bad_o = tmp_path / "bad_libc.o"
    clang = find_tool("clang")
    assert clang is not None
    subprocess.run([clang, "-O2", "-c", str(bad_c), "-o", str(bad_o)], check=True)
    undef_syms = audit_host_object_symbols(bad_o, allow_debug_log=False)
    assert "sin" in undef_syms

    # 7. Locked D4=B: backend="auto" NEVER silently falls back to CPU when no GPU is detected
    monkeypatch.setattr(bench_mod, "detect_gpu", lambda device_id=0: None)
    with pytest.raises(RuntimeError, match="backend='cpu'"):
        Bench(sources=[dut_sv], top="simple_reg").run(instances=4, cycles=8, out_dir=tmp_path / "nogpu", backend="auto")

    # 8. Non-word mode rejected on CPU; >64b port in CPU expr rejected; signed 8b expr parity
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        Bench(sources=[dut_sv], top="simple_reg", mode="bitsliced").run(instances=2, cycles=8, out_dir=tmp_path / "bs", backend="cpu")

    ws_sv = tmp_path / "ws_expr.sv"
    ws_sv.write_text(_WIDE_STIM_SV, encoding="utf-8")
    tb_we = Bench(sources=[ws_sv], top="wide_stim_dut")
    tb_we.assert_always("wide_a", "u_wide96 == 0")
    with pytest.raises(ValueError, match="RTLJ_CPU_UNSUPPORTED_FEATURE"):
        tb_we.run(instances=2, cycles=8, out_dir=tmp_path / "we", backend="cpu")

    # 9. Signed 8-bit port comparison parity (q < 0 on 8'hFF must match GPU & CPU!)
    signed_sv = tmp_path / "signed_dut.sv"
    signed_sv.write_text(
        """\
module signed_dut (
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
""",
        encoding="utf-8",
    )
    tb_sgn = Bench(sources=[signed_sv], top="signed_dut", reset_cycles=2)
    tb_sgn.drive_const("d", 0xFF)  # -1 in signed 8-bit!
    tb_sgn.assert_always("is_neg", "q < 0", when="q != 0")
    r_sgn_cpu = tb_sgn.run(instances=4, cycles=8, seed=1, out_dir=tmp_path / "sgn_c", backend="cpu")
    assert r_sgn_cpu.passed is True

