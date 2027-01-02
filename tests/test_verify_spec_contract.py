"""Contract and regression tests for the unified `rtljet.verify` language specification.

Verifies:
1. Unified semantics across `@ref_model`, `@bfm`, and `@sequencer` (UB guards, `IfExp`, subscript
   `AugAssign`, `rng.*` validation & exact 0/1 probability bounds, strict narrowing, constant-if pruning).
2. Known-Bits upper-bound elimination of redundant array OOB checks.
3. Compact Split-Array GPU layout (`gpu_scalar_state_bytes` has zero dead array hole).
4. Consistent `i8` storage for `u1` across all frontends.
5. Spec-to-code synchronization against `docs/reference/verify-spec.md` when present in repo.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Array,
    Bench,
    State,
    await_until,
    bfm,
    check_eq,
    i32,
    ref_model,
    sequencer,
    tick,
    u1,
    u8,
    u32,
)
from rtljet.verify._ast_codegen import _BUILTIN_SCALARS
from rtljet.verify.expr import EXPR_BINARY_OPS, EXPR_UNARY_OPS

HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())
HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))

ECHO_SV = """
module spec_echo (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       req_valid,
    input  logic [7:0] req_data,
    output logic       rsp_valid,
    output logic [7:0] rsp_data
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rsp_valid <= 1'b0;
            rsp_data  <= 8'h00;
        end else begin
            rsp_valid <= req_valid;
            rsp_data  <= req_data;
        end
    end
endmodule
"""


def test_unified_error_codes_across_kernel_bfm_and_sequencer() -> None:
    # 1. Mixed signed/unsigned -> RTLJ_TYPE_MIXED_SIGN in all 3 frontends
    with pytest.raises(ValueError, match="RTLJ_TYPE_MIXED_SIGN"):

        @ref_model
        def _bad_k_sign(a: u32, b: i32) -> u32:
            return a + b

    class _S(State):
        x: u32 = 0
        y: i32 = 0
        arr: Array[u32, 8] = 0

    with pytest.raises(ValueError, match="RTLJ_TYPE_MIXED_SIGN"):

        @bfm
        class _BadBfmSign:
            state: _S
            drive_ports = {"d": (u8, 0)}
            observe_ports = {"q": u8}

            def drive(self, st: _S, out) -> None:
                out.d = u8(st.x)

            def step(self, st: _S, bus, rng) -> None:
                st.x = st.x + st.y

    with pytest.raises(ValueError, match="RTLJ_TYPE_MIXED_SIGN"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, state=_S)
        async def _bad_seq_sign(st, bus, rng) -> None:
            st.x = st.x + st.y
            await tick(1)

    # 2. Constant shift OOB -> RTLJ_EXPR_SHIFT_OOB in @sequencer & @ref_model
    with pytest.raises(ValueError, match="RTLJ_EXPR_SHIFT_OOB"):

        @ref_model
        def _bad_k_sh(a: u32) -> u32:
            return a << 32

    with pytest.raises(ValueError, match="RTLJ_EXPR_SHIFT_OOB"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, state=_S)
        async def _bad_seq_sh(st, bus, rng) -> None:
            st.x = st.x << 32
            await tick(1)

    # 3. Forbidden '/' and '**' -> RTLJ_EXPR_UNSUPPORTED_OP
    with pytest.raises(ValueError, match="RTLJ_EXPR_UNSUPPORTED_OP"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, state=_S)
        async def _bad_seq_div(st, bus, rng) -> None:
            st.x = st.x / u32(2)
            await tick(1)

    # 4. rng validation -> RTLJ_RNG_INVALID_ARGS in @sequencer
    with pytest.raises(ValueError, match="RTLJ_RNG_INVALID_ARGS"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
        async def _bad_seq_rng_bits(bus, rng) -> None:
            v: u32 = rng.bits(0)
            bus.d = u8(v)
            await tick(1)

    with pytest.raises(ValueError, match="RTLJ_RNG_INVALID_ARGS"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
        async def _bad_seq_rng_chance(bus, rng) -> None:
            if rng.chance(1, 0):
                bus.d = u8(1)
            await tick(1)

    # 5. Strict narrowing & missing State field raise clean ValueError (not KeyError/AssertionError)
    with pytest.raises(ValueError, match="Implicit narrowing"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
        async def _bad_seq_narrow(bus, rng) -> None:
            v: u8 = u8(0)
            v = rng.u32()
            bus.d = v
            await tick(1)

    with pytest.raises(ValueError, match="has no field 'missing'"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, state=_S)
        async def _bad_seq_field(st, bus, rng) -> None:
            st.x = st.missing
            await tick(1)

    with pytest.raises(ValueError, match="must be indexed"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, state=_S)
        async def _bad_seq_unindexed_arr(st, bus, rng) -> None:
            st.x = st.arr
            await tick(1)


def test_known_bits_eliminates_oob_and_compact_split_array_removes_dead_hole() -> None:
    class _KbState(State):
        mem: Array[u32, 64] = 0
        flag: u1 = 1
        acc: u32 = 0

    # 1. @ref_model accepts masked dynamic index via Known-Bits (0 <= (x & 63) < 64)
    @ref_model
    def _kb_kernel(st: _KbState, idx: u32, val: u32) -> u32:
        st.mem[idx & u32(0x3F)] += val
        return st.mem[idx & u32(0x3F)]

    assert "@_kb_kernel" in _kb_kernel.llvm_ir

    # Unmasked u32 index is still rejected in @ref_model
    with pytest.raises(ValueError, match="RTLJ_KERNEL_DYNAMIC_ARR_IDX"):

        @ref_model
        def _bad_kb_kernel(st: _KbState, idx: u32) -> u32:
            return st.mem[idx]

    # 2. @bfm with masked index & rng.bits(6) emits ZERO arr_oob branch and compact gpu_scalar_state_bytes
    @bfm
    class _KbBfm:
        state: _KbState
        drive_ports = {"d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st: _KbState, out) -> None:
            out.d = u8(st.acc)

        def step(self, st: _KbState, bus, rng) -> None:
            a: u32 = u32(bus.q) & u32(0x3F)
            st.mem[a] += u32(1)
            r: u32 = rng.bits(6)
            st.acc = st.mem[r]
            check_eq(st.flag, u1(1), "flag_one")

    split_bfm = _KbBfm.resolve_gpu_split_ir()
    assert split_bfm is not None
    assert "arr_oob" not in split_bfm
    assert _KbBfm.gpu_array_bytes == 256
    assert _KbBfm.gpu_scalar_state_bytes < _KbBfm.meta.state_bytes
    assert _KbBfm.gpu_scalar_state_bytes <= 80  # 48B header + scalar fields + 4B check_hit, zero 256B hole!
    assert _KbBfm.gpu_scalar_check_hits_offset is not None
    assert _KbBfm.gpu_scalar_check_hits_offset + 4 <= _KbBfm.gpu_scalar_state_bytes
    # Consistent i8 storage for u1 (no `alloca i1`)
    assert "alloca i1" not in split_bfm

    # 3. @sequencer with constant-if pruning, IfExp, subscript AugAssign, Known-Bits & compact split
    ENABLE_EXTRA = 0

    @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, state=_KbState)
    async def _kb_seq(st, bus, rng) -> None:
        if ENABLE_EXTRA:
            await tick(99)  # Pruned statically at compile time!
        idx: u32 = rng.bits(6)
        st.mem[idx] += u32(3)
        pick: u32 = st.mem[idx] if st.flag == u1(1) else u32(0)
        bus.d = u8(pick)
        await tick(1)
        check_eq(st.flag, u1(1), "seq_flag_ok")

    split_seq = _kb_seq.resolve_gpu_split_ir()
    assert split_seq is not None
    assert "arr_oob" not in split_seq
    assert "i32 99" not in split_seq  # Dead const-if branch was pruned
    assert _kb_seq.gpu_array_bytes == 256
    assert _kb_seq.gpu_scalar_state_bytes < _kb_seq.meta.state_bytes
    assert _kb_seq.gpu_scalar_check_hits_offset is not None
    assert "alloca i1" not in split_seq


@pytest.mark.skipif(not (HAS_GPU_STACK and HAS_CPU_STACK), reason="Requires GPU + CPU stacks")
def test_sequencer_unified_features_gpu_cpu_zero_diff(tmp_path: Path) -> None:
    sv = tmp_path / "spec_echo.sv"
    sv.write_text(ECHO_SV, encoding="utf-8")

    class _SeqTestState(State):
        buf: Array[u32, 16] = 0
        flag: u1 = 1

    USE_FAST_PATH = 1

    @sequencer(
        drive_ports={"req_valid": (u1, 0), "req_data": (u8, 0)},
        observe_ports={"rsp_valid": u1, "rsp_data": u8},
        state=_SeqTestState,
    )
    async def _spec_seq(st, bus, rng) -> None:
        # Exercise constant-if pruning, IfExp, UB-safe //0, %0, dynamic shift >= 32,
        # exact rng.chance(0, 8) / rng.chance(8, 8), and subscript AugAssign!
        if USE_FAST_PATH == 0:
            await tick(50)
        z: u32 = u32(0)
        big_sh: u32 = u32(40)
        safe_div: u32 = u32(123) // z
        safe_mod: u32 = u32(123) % z
        safe_sh: u32 = u32(0xFF) << big_sh
        check_eq(safe_div, u32(0), "div_zero_safe")
        check_eq(safe_mod, u32(0), "mod_zero_safe")
        check_eq(safe_sh, u32(0), "shift_oob_safe")

        never_hit: u1 = rng.chance(0, 8)
        always_hit: u1 = rng.chance(8, 8)
        check_eq(never_hit, u1(0), "chance_zero")
        check_eq(always_hit, u1(1), "chance_one")

        # Signed INT_MIN // -1 and % -1 UB guard
        imin: i32 = i32(-2147483648)
        m1: i32 = i32(-1)
        check_eq(imin // m1, imin, "sdiv_intmin_safe")
        check_eq(imin % m1, i32(0), "srem_intmin_safe")

        for i in range(4):
            idx: u32 = rng.bits(4)
            st.buf[idx] = u32(i) + u32(10)
            st.buf[idx] += u32(5)
            chosen: u32 = st.buf[idx] if st.flag == u1(1) else u32(99)
            bus.req_valid = u1(1)
            bus.req_data = u8(chosen)
            await tick(1)
            bus.req_valid = u1(0)
            await await_until(bus.rsp_valid == 1, timeout=4)
            check_eq(bus.rsp_data, u8(chosen), "echo_match")

    ports = {
        "req_valid": "req_valid",
        "req_data": "req_data",
        "rsp_valid": "rsp_valid",
        "rsp_data": "rsp_data",
    }
    tb_g = Bench(sources=[sv], top="spec_echo", reset_cycles=2, stop_on_all_done=True)
    tb_g.attach(_spec_seq, name="seq", ports=ports)
    rg = tb_g.run(instances=32, cycles=48, seed=123, backend="gpu", out_dir=tmp_path / "gpu")
    assert rg.passed is True, rg.first_fail

    tb_c = Bench(sources=[sv], top="spec_echo", reset_cycles=2, stop_on_all_done=True)
    tb_c.attach(_spec_seq, name="seq", ports=ports)
    rc = tb_c.run(instances=32, cycles=48, seed=123, backend="cpu", out_dir=tmp_path / "cpu")
    assert rc.passed is True, rc.first_fail
    assert rg.effectiveness is not None and rc.effectiveness is not None
    assert rg.effectiveness.assertions == rc.effectiveness.assertions


def test_verify_spec_doc_in_sync_with_source() -> None:
    """Ensure docs/verify-spec.md documents every RTLJ_* error code, ScalarType, and Expr DSL
    operator defined in src/rtljet/verify/, and stays byte-identical to docs/reference/verify-spec.md."""
    tests_dir = Path(__file__).resolve().parent
    pkg_root = tests_dir.parent
    verify_dir = pkg_root / "src" / "rtljet" / "verify"
    spec_path = pkg_root / "docs" / "verify-spec.md"
    assert spec_path.is_file(), "Public docs/verify-spec.md must be present"

    spec_text = spec_path.read_text(encoding="utf-8")

    # 1. Every RTLJ_* code in src/rtljet/verify/*.py must appear in verify-spec.md
    src_codes: set[str] = set()
    for pyf in verify_dir.glob("*.py"):
        src_codes.update(re.findall(r"\bRTLJ_[A-Z0-9_]+\b", pyf.read_text(encoding="utf-8")))
    missing_codes = sorted(c for c in src_codes if c not in spec_text)
    assert not missing_codes, f"Undocumented RTLJ_* error codes in verify-spec.md: {missing_codes}"

    # 2. Every built-in scalar type name must appear in verify-spec.md
    for tname in _BUILTIN_SCALARS:
        assert f"`{tname}`" in spec_text, f"Scalar type `{tname}` missing from verify-spec.md"

    # 3. Every Expr DSL unary/binary operator must appear in verify-spec.md
    for op in sorted(EXPR_UNARY_OPS | EXPR_BINARY_OPS):
        assert op in spec_text, f"Expr operator {op!r} missing from verify-spec.md"

    # 4. Monorepo mirror sync gate: docs/reference/verify-spec.md must be byte-identical if present
    monorepo_mirror = pkg_root.parent / "docs" / "reference" / "verify-spec.md"
    if monorepo_mirror.is_file():
        assert monorepo_mirror.read_text(encoding="utf-8") == spec_text, (
            "docs/reference/verify-spec.md drifted from public/docs/verify-spec.md"
        )
