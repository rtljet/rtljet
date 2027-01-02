"""Phase 1 tests: Array[T, N], unified bare-metal Actor ABI, @bfm, llvm-link, Stage 2 audit, lock-free block first_fail."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from rtljet.compiler.nvptx import audit_gpu_opt_ir
from rtljet.frontend.yosys import find_yosys
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool
from rtljet.verify import (
    ActorMeta,
    ActorModel,
    ActorPortField,
    Array,
    Bench,
    State,
    bfm,
    check,
    check_eq,
    debug_log,
    i8,
    i32,
    ref_model,
    u1,
    u8,
    u32,
)
from rtljet.verify.actor import audit_and_parse_actor_llvm, check_llvm_toolchain_versions

HAS_OPT = find_tool("opt") is not None
HAS_CLANG = find_tool("clang") is not None
HAS_YOSYS = find_yosys() is not None
HAS_VERILATOR = find_tool("verilator") is not None
HAS_GPU = detect_gpu() is not None


def _opt_verify(ir_text: str) -> None:
    opt_bin = find_tool("opt")
    if opt_bin is None:
        return
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mod.ll"
        p.write_text(ir_text, encoding="utf-8")
        proc = subprocess.run([opt_bin, "-passes=verify", "-disable-output", str(p)], capture_output=True, text=True)
        assert proc.returncode == 0, f"opt -passes=verify failed:\n{proc.stderr}\nIR:\n{ir_text}"


# =============================================================================
# P1-1: Array[T, N] in State & @ref_model + exact-aligned @llvm.memset
# =============================================================================


class _ArrKernelState(State):
    mem: Array[u32, 256] = 0
    lut: Array[u8, 4] = (10, 20, 30, 40)
    acc: u32 = 0


@ref_model
def arr_kernel_ref(st: _ArrKernelState, idx: u8, val: u32) -> u32:
    # u8 index into Array[u32, 256] is statically proven in-bounds (max 255 < 256)
    st.mem[idx] = val
    base: u32 = u32(st.lut[2])
    st.acc = st.mem[idx] + base
    return st.acc


def test_p1_1_array_kernel_layout_memset_align_and_verify() -> None:
    assert "@llvm.memset.p0.i32(ptr align 8 %state" in arr_kernel_ref.llvm_ir
    assert "@llvm.memcpy.p0.p0.i32" in arr_kernel_ref.llvm_ir
    assert "arr_oob" not in arr_kernel_ref.llvm_ir
    _opt_verify(arr_kernel_ref.llvm_ir)


def test_p1_1_array_negative_diagnostics() -> None:
    with pytest.raises(ValueError, match="RTLJ_ARR_UNSUPPORTED_ELEM"):
        _ = Array[float, 4]

    with pytest.raises(ValueError, match="RTLJ_ARR_INVALID_LEN"):
        _ = Array[u32, 0]

    with pytest.raises(ValueError, match="RTLJ_ARR_INVALID_LEN"):
        _ = Array[u32, -3]

    class TooBigState(State):
        buf: Array[u32, 512] = 0

    with pytest.raises(ValueError, match="RTLJ_ARR_TOO_LARGE"):
        @ref_model
        def _bad_big(st: TooBigState, x: u32) -> u32:
            return st.buf[0]

    class BadInitState(State):
        lut: Array[i8, 4] = (0, 1, 2, 200)  # 200 out of i8 range [-128, 127]

    with pytest.raises(ValueError, match="RTLJ_ARR_INIT_MISMATCH"):
        @ref_model
        def _bad_init(st: BadInitState, x: u8) -> i8:
            return st.lut[0]

    class ConstOobState(State):
        lut: Array[u32, 4] = 0

    with pytest.raises(ValueError, match="RTLJ_ARR_CONST_OOB"):
        @ref_model
        def _bad_oob(st: ConstOobState, x: u32) -> u32:
            return st.lut[4]

    class DynKernelState(State):
        lut: Array[u32, 16] = 0

    # Locked D2=B: @ref_model rejects dynamic index not proven in-bounds by unsigned type range
    with pytest.raises(ValueError, match="RTLJ_KERNEL_DYNAMIC_ARR_IDX"):
        @ref_model
        def _bad_dyn(st: DynKernelState, idx: u32) -> u32:
            return st.lut[idx]


def test_p1_1_dual_stateful_models_memset_dedup_opt_verify() -> None:
    """Two distinct stateful @ref_model models in one fused Bench must pass opt -passes=verify without duplicate decls."""
    class S1(State):
        acc: u32 = 1

    class S2(State):
        buf: Array[u8, 8] = (1, 2, 3, 4, 5, 6, 7, 8)
        cnt: u32 = 0

    @ref_model
    def m1(st: S1, x: u32) -> u32:
        st.acc = st.acc + x
        return st.acc

    @ref_model
    def m2(st: S2, x: u32) -> u32:
        st.cnt = st.cnt + u32(st.buf[3]) + x
        return st.cnt

    sv = """
    module dual_dut(input logic clk, input logic rst, input logic [31:0] x, output logic [31:0] y1, output logic [31:0] y2);
      always_ff @(posedge clk) begin
        if (rst) begin y1 <= 1; y2 <= 0; end
        else begin y1 <= y1 + x; y2 <= y2 + 4 + x; end
      end
    endmodule
    """
    with tempfile.TemporaryDirectory() as td:
        sv_p = Path(td) / "dual_dut.sv"
        sv_p.write_text(sv, encoding="utf-8")
        tb = Bench(sources=[sv_p], top="dual_dut", reset_cycles=2, mid_reset_prob=0.1)
        tb.compare(m1, inputs={"x": "x"}, outputs="y1", align="fixed", latency=1)
        tb.compare(m2, inputs={"x": "x"}, outputs="y2", align="fixed", latency=1)
        from rtljet.compiler.word import emit_word_ir
        from rtljet.frontend.netlist import load_yosys_json
        from rtljet.frontend.yosys import synthesize_to_json

        j = Path(td) / "dual.json"
        synthesize_to_json([sv_p], "dual_dut", j, mode="word")
        nl = load_yosys_json(j, top="dual_dut")
        vir = tb.lower()
        emit = emit_word_ir(nl, verification_ir=vir, mid_reset_prob=0.1)
        _opt_verify(emit.llvm_ir)


# =============================================================================
# P1-2: ActorMeta.validate, Stage 1 audit, @bfm frontend & purity checks
# =============================================================================


def test_p1_2_actor_meta_validation_negative() -> None:
    # Unaligned state_bytes
    bad1 = ActorMeta(
        name="a", init_symbol="i", drive_symbol="d", step_symbol="s",
        state_bytes=24, state_align=16, in_struct_bytes=8, out_struct_bytes=8,
        has_std_header=False, ports=(), fault_table=(), fault_table_hash=0,
    )
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_METADATA"):
        bad1.validate()

    # Overlapping drive ports
    bad2 = ActorMeta(
        name="a", init_symbol="i", drive_symbol="d", step_symbol="s",
        state_bytes=64, state_align=16, in_struct_bytes=8, out_struct_bytes=8,
        has_std_header=True,
        ports=(
            ActorPortField("p0", "drive", 0, 32, False),
            ActorPortField("p1", "drive", 2, 16, False),
        ),
        fault_table=(), fault_table_hash=0,
    )
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_METADATA"):
        bad2.validate()

    # Missing check_hits_offset when check_sites non-empty and has_std_header=True
    bad3 = ActorMeta(
        name="a", init_symbol="i", drive_symbol="d", step_symbol="s",
        state_bytes=64, state_align=16, in_struct_bytes=8, out_struct_bytes=8,
        has_std_header=True, ports=(), fault_table=(), fault_table_hash=0,
        check_sites=("c0",), check_hits_offset=None,
    )
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_METADATA"):
        bad3.validate()


def test_p1_2_stage1_audit_and_stage2_audit_negative() -> None:
    # Wrong drive signature (3 params instead of 2)
    bad_sig_ir = """
    define void @a_init(ptr %ctx, i64 %seed) { ret void }
    define i32 @a_drive(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    define i32 @a_step(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(bad_sig_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    # Forbidden invoke
    invoke_ir = """
    define void @a_init(ptr %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define i32 @a_step(ptr %ctx, ptr %in, ptr %out) {
      invoke void @a_init(ptr %ctx, i64 0) to label %ok unwind label %lp
    ok:
      ret i32 0
    lp:
      ret i32 -1
    }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_INVOKE_FORBIDDEN"):
        audit_and_parse_actor_llvm(invoke_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    # Stage 2 structured indirect call audit: catches `tail call void %cbfn(...)`
    indirect_opt_ir = """
    define ptx_kernel void @k(ptr %p) {
    entry:
      %cbfn = load ptr, ptr %p, align 8
      tail call void %cbfn(ptr null, i32 1)
      ret void
    }
    """
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir(indirect_opt_ir)


def test_p1_2_bfm_purity_and_debug_log_purity_negative() -> None:
    class S(State):
        v: u32 = 0
        arr: Array[u32, 8] = 0

    with pytest.raises(ValueError, match="RTLJ_BFM_IMPURE_DRIVE"):
        @bfm
        class ImpureDriveBfm:
            state: S
            drive_ports = {"d": (u32, 0)}
            observe_ports = {"q": u32}

            def drive(self, st: S, out) -> None:
                st.v = u32(1)  # forbidden state write in drive()
                out.d = st.v

            def step(self, st: S, bus, rng) -> None:
                pass

    with pytest.raises(ValueError, match="RTLJ_BFM_IMPURE_DRIVE"):
        @bfm
        class MissingDrivePortBfm:
            state: S
            drive_ports = {"d0": (u32, 0), "d1": (u32, 0)}
            observe_ports = {"q": u32}

            def drive(self, st: S, out) -> None:
                out.d0 = st.v  # missing out.d1

            def step(self, st: S, bus, rng) -> None:
                pass

    with pytest.raises(ValueError, match="RTLJ_DEBUG_LOG_IMPURE"):
        @bfm
        class ImpureDebugLogRng:
            state: S
            drive_ports = {"d": (u32, 0)}
            observe_ports = {"q": u32}

            def drive(self, st: S, out) -> None:
                out.d = st.v

            def step(self, st: S, bus, rng) -> None:
                debug_log("bad", rng.u32(), 0)

    with pytest.raises(ValueError, match="RTLJ_DEBUG_LOG_IMPURE"):
        @bfm
        class ImpureDebugLogArr:
            state: S
            drive_ports = {"d": (u32, 0)}
            observe_ports = {"q": u32}

            def drive(self, st: S, out) -> None:
                out.d = st.v

            def step(self, st: S, bus, rng) -> None:
                debug_log("bad", st.arr[bus.q], 0)


# =============================================================================
# P1-3: GPU E2E @bfm, Dual Mount, Lock-Free Multi-Block first_fail, Signed Decode, LOCAL_SIZE_BYTES
# =============================================================================


ECHO_REG_SV = """
module echo_reg(
    input  logic        clk,
    input  logic        rst,
    input  logic [7:0]  addr,
    input  logic [31:0] wdata,
    input  logic        we,
    output logic [31:0] rdata
);
    always_ff @(posedge clk) begin
        if (rst) begin
            rdata <= 32'd0;
        end else if (we) begin
            rdata <= wdata ^ {24'd0, addr};
        end
    end
endmodule
"""


class _EchoBfmState(State):
    mem: Array[u32, 256] = 0
    addr: u8 = 0
    wdata: u32 = 0
    we: u1 = 0
    prev_we: u1 = 0
    prev_addr: u8 = 0
    prev_exp: u32 = 0


@bfm
class EchoMasterBfm:
    state: _EchoBfmState
    drive_ports = {"addr": (u8, 0), "wdata": (u32, 0), "we": (u1, 0)}
    observe_ports = {"rdata": u32}

    def drive(self, st: _EchoBfmState, out) -> None:
        out.addr = st.addr
        out.wdata = st.wdata
        out.we = st.we

    def step(self, st: _EchoBfmState, bus, rng) -> None:
        if st.prev_we:
            check_eq(bus.rdata, st.prev_exp, "echo_match")
        # Record what DUT is latching on this posedge into st.mem[st.addr] (u8 -> 256, zero OOB branch)
        if st.we:
            st.mem[st.addr] = st.wdata
            st.prev_exp = st.mem[st.addr] ^ u32(st.addr)
        st.prev_addr = st.addr
        st.prev_we = st.we
        st.addr = u8(rng.u32())
        st.wdata = rng.u32()
        st.we = u1(1)


@pytest.mark.skipif(not (HAS_YOSYS and HAS_OPT and HAS_GPU), reason="Requires yosys + LLVM + GPU")
def test_p1_3_bfm_gpu_pass_r13_and_capabilities() -> None:
    # Check IR uses align 16 memset and zero OOB branch for u8 -> 256 array
    ir_txt = EchoMasterBfm.resolve_ir("gpu")
    assert "@llvm.memset.p0.i32(ptr align 16 %ctx" in ir_txt
    assert "arr_oob" not in ir_txt
    _opt_verify(ir_txt)

    with tempfile.TemporaryDirectory() as td:
        sv_p = Path(td) / "echo_reg.sv"
        sv_p.write_text(ECHO_REG_SV, encoding="utf-8")

        # Capabilities reject bitsliced & warp-kway with actors
        for bad_mode in ("bitsliced", "warp-kway"):
            tb_bad = Bench(sources=[sv_p], top="echo_reg", mode=bad_mode)
            tb_bad.attach(EchoMasterBfm, name="m0", ports={"addr": "addr", "wdata": "wdata", "we": "we", "rdata": "rdata"})
            with pytest.raises(ValueError, match="actors"):
                tb_bad.run(instances=32, cycles=16, out_dir=Path(td) / f"out_{bad_mode}")

        # Run on GPU word backend
        tb = Bench(sources=[sv_p], top="echo_reg", reset_cycles=2, mid_reset_prob=0.05)
        tb.attach(EchoMasterBfm, name="m0", ports={"addr": "addr", "wdata": "wdata", "we": "we", "rdata": "rdata"})
        res = tb.run(instances=64, cycles=64, seed=42, out_dir=Path(td) / "out_ok")
        assert res.passed, f"Expected pass, got fail: {res.first_fail}"
        assert res.effectiveness is not None
        assert "m0.echo_match" in res.effectiveness.assertions
        assert res.effectiveness.assertions["m0.echo_match"]["enabled"] > 0
        assert not res.effectiveness.assertions["m0.echo_match"]["never_enabled"]


@pytest.mark.skipif(not (HAS_YOSYS and HAS_OPT and HAS_GPU), reason="Requires yosys + LLVM + GPU")
def test_p1_3_multiblock_deterministic_first_fail_signed_and_oob() -> None:
    """Multi-block (300 instances, block_size=64 -> 5 blocks) deterministic min(cycle, instance_id) first_fail
    with negative-index actor_oob (-1) and signed check_eq (-5 vs 3)."""
    class OobState(State):
        buf: Array[u32, 4] = 0
        cyc: u32 = 0
        d: u32 = 0

    @bfm
    class OobBfm:
        state: OobState
        drive_ports = {"wdata": (u32, 0)}
        observe_ports = {"rdata": u32}

        def drive(self, st: OobState, out) -> None:
            out.wdata = st.d

        def step(self, st: OobState, bus, rng) -> None:
            st.cyc = st.cyc + 1
            if st.cyc == 5:
                neg_idx: i32 = i32(-1)
                st.d = st.buf[neg_idx]  # triggers ACTOR_FAULT_OOB (-1) with actual = -1, expected = 4

    class SignedChkState(State):
        cyc: u32 = 0
        d: u32 = 0

    @bfm
    class SignedChkBfm:
        state: SignedChkState
        drive_ports = {"wdata": (u32, 0)}
        observe_ports = {"rdata": u32}

        def drive(self, st: SignedChkState, out) -> None:
            out.wdata = st.d

        def step(self, st: SignedChkState, bus, rng) -> None:
            st.cyc = st.cyc + 1
            if st.cyc == 4:
                a: i32 = i32(-5)
                b: i32 = i32(3)
                check_eq(a, b, "signed_ne")

    with tempfile.TemporaryDirectory() as td:
        sv_p = Path(td) / "echo_reg.sv"
        sv_p.write_text(ECHO_REG_SV, encoding="utf-8")

        # 1. OOB negative index across 5 blocks -> deterministic winner MUST be instance_id=0
        tb1 = Bench(sources=[sv_p], top="echo_reg", block_size=64, reset_cycles=2)
        tb1.attach(OobBfm, name="oob", ports={"wdata": "wdata", "rdata": "rdata"})
        res1 = tb1.run(instances=300, cycles=20, seed=7, out_dir=Path(td) / "out_oob")
        assert not res1.passed
        assert res1.failed_instances == 300
        assert res1.first_fail is not None
        assert res1.first_fail.instance_id == 0
        assert res1.first_fail.fail_cycle == 4  # 0-based active cycle when cyc becomes 5
        assert res1.first_fail.subcode == 6
        assert res1.first_fail.actual == -1
        assert res1.first_fail.expected == 4
        if HAS_VERILATOR:
            rep = res1.first_fail.repro(Path(td) / "oob.vcd")
            assert rep.parity_ok

        # 2. Signed check_eq (-5 vs 3) across 5 blocks + scalar LOCAL_SIZE_BYTES == 0
        tb2 = Bench(sources=[sv_p], top="echo_reg", block_size=64, reset_cycles=2)
        tb2.attach(SignedChkBfm, name="schk", ports={"wdata": "wdata", "rdata": "rdata"})
        res2 = tb2.run(instances=300, cycles=20, seed=7, out_dir=Path(td) / "out_schk")
        assert not res2.passed
        assert res2.failed_instances == 300
        assert res2.first_fail is not None
        assert res2.first_fail.instance_id == 0
        assert res2.first_fail.subcode == 8
        assert res2.first_fail.actual == -5
        assert res2.first_fail.expected == 3
        assert res2.jit_spill_bytes == 0, f"Controlled scalar @bfm should SROA to 0 local_bytes, got {res2.jit_spill_bytes}"
        if HAS_VERILATOR:
            rep2 = res2.first_fail.repro(Path(td) / "schk.vcd")
            assert rep2.parity_ok


def test_p1_3_validation_guards() -> None:
    sv_no_rst = """
    module no_rst_dut(input logic clk, input logic [7:0] a, output logic [7:0] y);
      always_ff @(posedge clk) y <= a;
    endmodule
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "no_rst_dut.sv"
        p.write_text(sv_no_rst, encoding="utf-8")
        # mid_reset_prob > 0 without reset pin -> RTLJ_RESET_PIN_REQUIRED
        tb = Bench(sources=[p], top="no_rst_dut", mid_reset_prob=0.1)
        from rtljet.compiler.word import emit_word_ir
        from rtljet.frontend.netlist import load_yosys_json
        from rtljet.frontend.yosys import synthesize_to_json

        j = Path(td) / "nr.json"
        synthesize_to_json([p], "no_rst_dut", j, mode="word")
        nl = load_yosys_json(j, top="no_rst_dut")
        with pytest.raises(ValueError, match="RTLJ_RESET_PIN_REQUIRED"):
            emit_word_ir(nl, verification_ir=tb.lower(), mid_reset_prob=0.1)

        # Port width mismatch (u1 actor driving 8-bit DUT port)
        class NarrowS(State):
            v: u1 = 0

        @bfm
        class NarrowBfm:
            state: NarrowS
            drive_ports = {"a": (u1, 0)}
            observe_ports = {"y": u8}

            def drive(self, st: NarrowS, out) -> None:
                out.a = st.v

            def step(self, st: NarrowS, bus, rng) -> None:
                pass

        tb_w = Bench(sources=[p], top="no_rst_dut")
        tb_w.attach(NarrowBfm, name="n0", ports={"a": "a", "y": "y"})
        with pytest.raises(ValueError, match="RTLJ_PORT_WIDTH_MISMATCH"):
            emit_word_ir(nl, verification_ir=tb_w.lower())

        # Multi-driver conflict
        class WideS(State):
            v: u8 = 0

        @bfm
        class WideBfm:
            state: WideS
            drive_ports = {"a": (u8, 0)}
            observe_ports = {"y": u8}

            def drive(self, st: WideS, out) -> None:
                out.a = st.v

            def step(self, st: WideS, bus, rng) -> None:
                pass

        tb_m = Bench(sources=[p], top="no_rst_dut")
        tb_m.attach(WideBfm, name="w0", ports={"a": "a", "y": "y"})
        tb_m.attach(WideBfm, name="w1", ports={"a": "a", "y": "y"})
        with pytest.raises(ValueError, match="RTLJ_PORT_MULTI_DRIVER"):
            emit_word_ir(nl, verification_ir=tb_m.lower())

    # Toolchain version check sanity
    vers = check_llvm_toolchain_versions()
    assert len(set(vers.values())) <= 1


def test_p1_stage3_regression_fixes() -> None:
    # 1. Philox bit-for-bit parity against canonical Philox4x32-10 reference
    from rtljet.compiler.prng import _PHILOX_M0, _PHILOX_M1, _PHILOX_W0, _PHILOX_W1
    from rtljet.verify.actor import emit_actor_philox_llvm

    def _ref_philox4x32_10(c0: int, c1: int, k0: int, k1: int) -> int:
        c2, c3 = 0, 0
        for _ in range(10):
            p0 = (c0 * _PHILOX_M0) & 0xFFFFFFFFFFFFFFFF
            p1 = (c2 * _PHILOX_M1) & 0xFFFFFFFFFFFFFFFF
            hi0, lo0 = (p0 >> 32) & 0xFFFFFFFF, p0 & 0xFFFFFFFF
            hi1, lo1 = (p1 >> 32) & 0xFFFFFFFF, p1 & 0xFFFFFFFF
            c0 = (hi1 ^ c1 ^ k0) & 0xFFFFFFFF
            c1 = lo1
            c2 = (hi0 ^ c3 ^ k1) & 0xFFFFFFFF
            c3 = lo0
            k0 = (k0 + _PHILOX_W0) & 0xFFFFFFFF
            k1 = (k1 + _PHILOX_W1) & 0xFFFFFFFF
        return c0

    expected_zero = _ref_philox4x32_10(0, 0, 0, 0)
    ir = (
        emit_actor_philox_llvm()
        + "\ndefine i32 @test_vec() {\n  %r = call i32 @__rtljet_actor_philox4x32_10(i32 0, i32 0, i32 0, i32 0)\n  ret i32 %r\n}\n"
    )
    opt_bin = find_tool("opt")
    if opt_bin is not None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ph.ll"
            o = Path(td) / "ph_opt.ll"
            p.write_text(ir, encoding="utf-8")
            proc = subprocess.run([opt_bin, "-O3", "-S", str(p), "-o", str(o)], capture_output=True, text=True)
            assert proc.returncode == 0, proc.stderr
            opt_txt = o.read_text(encoding="utf-8")
            assert f"ret i32 {expected_zero}" in opt_txt, f"Expected ret i32 {expected_zero}, got:\n{opt_txt}"

    # 2. Stage 1 rejects fastcc & ptr addrspace(1)
    fastcc_ir = """
    define void @a_init(ptr %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define fastcc i32 @a_step(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(fastcc_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    as1_ir = """
    define void @a_init(ptr addrspace(1) %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define i32 @a_step(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(as1_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    # 3. Stage 2 rejects lop3 asm on word kernels (allow_bitsliced_lop3=False) and callbr
    lop3_ir = 'define ptx_kernel void @k(i32 %a, i32 %b, i32 %c) {\n  %r = call i32 asm "lop3.b32 $0, $1, $2, $3, $4;", "=r,r,r,r,n"(i32 %a, i32 %b, i32 %c, i32 150)\n  ret void\n}\n'
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir(lop3_ir, allow_bitsliced_lop3=False)
    audit_gpu_opt_ir(lop3_ir, allow_bitsliced_lop3=True)

    callbr_ir = "define ptx_kernel void @k(ptr %fn) {\n  callbr void %fn() to label %ok []\nok:\n  ret void\n}\n"
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir(callbr_ir, allow_bitsliced_lop3=False)

    # 4. ActorMeta.from_dict rejects coerced string bool / float int
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_METADATA"):
        ActorMeta.from_dict({
            "name": "x", "init_symbol": "i", "drive_symbol": "d", "step_symbol": "s",
            "state_bytes": 64, "has_std_header": "false",
        })
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_METADATA"):
        ActorMeta.from_dict({
            "name": "x", "init_symbol": "i", "drive_symbol": "d", "step_symbol": "s",
            "state_bytes": 64.5, "has_std_header": False,
        })

    # 5. Array rejects non-standard scalar width (u24)
    from rtljet.verify import ScalarType
    with pytest.raises(ValueError, match="RTLJ_ARR_UNSUPPORTED_ELEM"):
        _ = Array[ScalarType("u24", 24, False), 4]

    # 6. Duplicate check site name rejected; CPU debug_log IR passes opt -passes=verify
    class S(State):
        v: u32 = 0

    with pytest.raises(ValueError, match="Duplicate static check site name"):
        @bfm
        class DupChkBfm:
            state: S
            drive_ports = {"d": (u32, 0)}
            observe_ports = {"q": u32}

            def drive(self, st: S, out) -> None:
                out.d = st.v

            def step(self, st: S, bus, rng) -> None:
                check(bus.q == 0, "dup")
                check(bus.q == 1, "dup")

    @bfm
    class DbgBfm:
        state: S
        drive_ports = {"d": (u32, 0)}
        observe_ports = {"q": u32}

        def drive(self, st: S, out) -> None:
            out.d = st.v

        def step(self, st: S, bus, rng) -> None:
            debug_log("obs", bus.q, st.v)

    _opt_verify(DbgBfm.resolve_ir("cpu", debug_msg_base=10))

    # 7. Sol Round 1 regression checks: preserve_nonecc, ptr addrspace (1), aggregate dynamic alloca, quoted mutable global, callbr lop3, module asm
    pnone_ir = """
    define void @a_init(ptr %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define preserve_nonecc i32 @a_step(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(pnone_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    as_space_ir = """
    define void @a_init(ptr addrspace (1) %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define i32 @a_step(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(as_space_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    agg_alloca_ir = """
    define void @a_init(ptr %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define i32 @a_step(ptr %ctx, ptr %in, ptr %out) {
      %n = load i32, ptr %in, align 4
      %p = alloca { i32, i32 }, i32 %n, align 4
      ret i32 0
    }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(agg_alloca_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    quoted_glob_ir = """
    @"mut_g" = global i32 0, align 4
    define void @a_init(ptr %ctx, i64 %seed) { ret void }
    define void @a_drive(ptr %ctx, ptr %in) { ret void }
    define i32 @a_step(ptr %ctx, ptr %in, ptr %out) { ret i32 0 }
    """
    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_SIGNATURE"):
        audit_and_parse_actor_llvm(quoted_glob_ir, init_symbol="a_init", drive_symbol="a_drive", step_symbol="a_step")

    callbr_lop3_ir = 'define ptx_kernel void @k(i32 %a, i32 %b, i32 %c) {\n  %r = callbr i32 asm "lop3.b32 $0, $1, $2, $3, $4;", "=r,r,r,r,n"(i32 %a, i32 %b, i32 %c, i32 150) to label %ok []\nok:\n  ret void\n}\n'
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir(callbr_lop3_ir, allow_bitsliced_lop3=True)

    mod_asm_ir = 'module asm "nop"\ndefine ptx_kernel void @k() {\n  ret void\n}\n'
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir(mod_asm_ir, allow_bitsliced_lop3=False)

    with pytest.raises(ValueError, match="RTLJ_ABI_BAD_METADATA"):
        ActorMeta.from_dict({
            "name": "x", "init_symbol": "i", "drive_symbol": "d", "step_symbol": "s",
            "state_bytes": 64, "has_std_header": False, "check_sites": [123],
        })


def test_wave35_prep_actor_custom_name_factory_and_fast_compile_ptx(tmp_path: Path) -> None:
    """Verify @bfm(name=...) / @sequencer(name=...) factory specialization and fast_compile=True (opt -O2 + llc -O1)."""
    from rtljet.compiler.nvptx import compile_ir_to_ptx, link_gpu_llvm_modules
    from rtljet.verify import await_until, sequencer, tick

    def make_param_sram_bfm(depth: int) -> ActorModel:
        DEPTH = depth

        class _St(State):
            mem: Array[u32, DEPTH] = 0
            r: u32 = 0

        @bfm(name=f"SyncSramBfm_{depth}")
        class _FactoryBfm:
            state: _St
            drive_ports = {"rdata": (u32, 0)}
            observe_ports = {"addr": u8}

            def drive(self, st: _St, out) -> None:
                out.rdata = st.r

            def step(self, st: _St, bus, rng) -> None:
                idx: u32 = u32(bus.addr) & u32(DEPTH - 1)
                st.r = st.mem[idx]

        return _FactoryBfm

    b64 = make_param_sram_bfm(64)
    b128 = make_param_sram_bfm(128)
    assert b64.meta.name == "SyncSramBfm_64"
    assert b64.meta.init_symbol == "SyncSramBfm_64_init"
    assert b128.meta.name == "SyncSramBfm_128"
    assert b128.meta.state_bytes > b64.meta.state_bytes
    _opt_verify(b64.resolve_ir("gpu"))
    _opt_verify(b128.resolve_ir("gpu"))

    @sequencer(name="CustomNamedSeq", drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
    async def _anon_seq(bus) -> None:
        bus.d = u8(1)
        await tick(1)
        await await_until(bus.q == 1, timeout=4)

    assert _anon_seq.meta.name == "CustomNamedSeq"
    assert _anon_seq.meta.step_symbol == "CustomNamedSeq_step"
    _opt_verify(_anon_seq.resolve_ir("gpu"))

    # Invalid C++/LLVM identifiers (hyphen / C++ keyword) MUST fail fast with RTLJ_INVALID_IDENTIFIER
    with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
        @bfm(name="bad-name-with-hyphen")
        class _BadHyphen:
            state: _ArrKernelState
            drive_ports = {"d": (u32, 0)}
            observe_ports = {"q": u32}

            def drive(self, st, out) -> None:
                out.d = u32(0)

            def step(self, st, bus, rng) -> None:
                pass

    with pytest.raises(ValueError, match="RTLJ_INVALID_IDENTIFIER"):
        @sequencer(name="namespace", drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
        async def _bad_kw_seq(bus) -> None:
            await tick(1)

    # fast_compile=True (`opt -O2` + `llc -O1`) must inline/eliminate dead NULL callback pointers
    # so Stage 2 `audit_gpu_opt_ir` passes cleanly and produces isolated PTX from default `-O3`.
    if shutil.which("llc") is not None and shutil.which("llvm-link") is not None:
        ext_cb_ll = """\
define void @ext_cb_run(ptr %ctx, ptr %cb) {
entry:
  %is_null = icmp eq ptr %cb, null
  br i1 %is_null, label %done, label %call_it
call_it:
  call void %cb(ptr %ctx)
  br label %done
done:
  ret void
}
"""
        main_ll = """\
target triple = "nvptx64-nvidia-cuda"
declare void @ext_cb_run(ptr, ptr)
define ptx_kernel void @fast_test_k(ptr addrspace(1) %out) {
entry:
  %st = alloca [16 x i8], align 16
  call void @ext_cb_run(ptr %st, ptr null)
  store i32 7, ptr addrspace(1) %out, align 4
  ret void
}
"""
        fused = link_gpu_llvm_modules(main_ll, [ext_cb_ll], kernel_name="fast_test_k")
        ll_p = tmp_path / "fused.ll"
        ll_p.write_text(fused, encoding="utf-8")

        opt_fast, ptx_fast = compile_ir_to_ptx(
            ll_p, tmp_path / "fast.opt.ll", tmp_path / "fast.ptx", arch="sm_89", fast_compile=True
        )
        opt_full, ptx_full = compile_ir_to_ptx(
            ll_p, tmp_path / "full.opt.ll", tmp_path / "full.ptx", arch="sm_89", fast_compile=False
        )
        assert ptx_fast.is_file() and ".visible .entry fast_test_k" in ptx_fast.read_text(encoding="utf-8")
        assert ptx_full.is_file() and ".visible .entry fast_test_k" in ptx_full.read_text(encoding="utf-8")
        assert "call void %" not in opt_fast.read_text(encoding="utf-8")


