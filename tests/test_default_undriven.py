"""Tests for `default_undriven: Literal['random', 'zero']` on Bench & VerificationIR."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtljet.compiler.stimulus import InputConstraint
from rtljet.frontend.netlist import load_yosys_json
from rtljet.frontend.yosys import find_yosys, synthesize_to_json
from rtljet.repro.tape import export_gpu_tape, read_tape, replay_tape_verilator
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Bench,
    State,
    VerificationIR,
    bfm,
    check,
    sequencer,
    tick,
    u1,
    u8,
)
from rtljet.verify.word_adapter import build_stimulus_plan

_HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and detect_gpu())
_HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))

# Synthetic IP-agnostic multi-input DUT with narrow, wide (>64b), and sideband inputs.
_MULTI_IN_SV = """\
module multi_in_dut (
  input  logic        clk,
  input  logic        rst_n,
  input  logic [7:0]  in_a,
  input  logic [7:0]  in_b,
  input  logic        in_ready,
  input  logic [7:0]  in_constr,
  input  logic [7:0]  in_bfm,
  input  logic [7:0]  in_seq,
  input  logic [71:0] in_wide72,
  input  logic        side_abort,
  input  logic [15:0] side_diag,
  output logic [31:0] out_acc,
  output logic [7:0]  out_bfm_echo,
  output logic [7:0]  out_seq_echo,
  output logic        any_wide72,
  output logic        side_abort_seen,
  output logic        side_diag_seen,
  output logic        in_b_seen,
  output logic        in_ready_seen,
  output logic        in_constr_seen
);
  logic [31:0] acc_r;
  logic [7:0]  bfm_r;
  logic [7:0]  seq_r;
  logic        wide_r;
  logic        abort_r;
  logic        diag_r;
  logic        inb_r;
  logic        rdy_r;
  logic        constr_r;

  wire wide_nz = |in_wide72;
  wire diag_nz = |side_diag;
  wire inb_nz  = |in_b;
  wire con_nz  = |in_constr;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc_r    <= 32'd0;
      bfm_r    <= 8'd0;
      seq_r    <= 8'd0;
      wide_r   <= 1'b0;
      abort_r  <= 1'b0;
      diag_r   <= 1'b0;
      inb_r    <= 1'b0;
      rdy_r    <= 1'b0;
      constr_r <= 1'b0;
    end else begin
      acc_r    <= acc_r + {24'd0, in_a} + {24'd0, in_b} + {24'd0, in_bfm}
                        + {24'd0, in_seq} + {24'd0, in_constr}
                        + {31'd0, in_ready} + in_wide72[31:0]
                        + in_wide72[63:32] + {24'd0, in_wide72[71:64]}
                        + {16'd0, side_diag} + {31'd0, side_abort};
      bfm_r    <= in_bfm;
      seq_r    <= in_seq;
      wide_r   <= wide_r | wide_nz;
      abort_r  <= abort_r | side_abort;
      diag_r   <= diag_r | diag_nz;
      inb_r    <= inb_r | inb_nz;
      rdy_r    <= rdy_r | in_ready;
      constr_r <= constr_r | con_nz;
    end
  end

  assign out_acc        = acc_r;
  assign out_bfm_echo   = bfm_r;
  assign out_seq_echo   = seq_r;
  assign any_wide72     = wide_r | wide_nz;
  assign side_abort_seen = abort_r | side_abort;
  assign side_diag_seen  = diag_r | diag_nz;
  assign in_b_seen      = inb_r | inb_nz;
  assign in_ready_seen  = rdy_r | in_ready;
  assign in_constr_seen = constr_r | con_nz;
endmodule
"""


def _assert_tape_port_always_zero(tape_path: Path, port_names: set[str]) -> None:
    """Assert every recorded limb of each port in `port_names` is strictly 0 across all cycles."""
    header, words = read_tape(tape_path)
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for p in header.port_schema:
        offsets[p.name] = (cursor, p.limbs)
        cursor += p.limbs
    for pname in port_names:
        assert pname in offsets, f"Port '{pname}' missing from tape schema"
        off, limbs = offsets[pname]
        for cyc in range(header.total_cycles):
            base = cyc * header.words_per_cycle + off
            for li in range(limbs):
                assert words[base + li] == 0, (
                    f"Expected port '{pname}' limb {li} == 0 at cycle {cyc}, got 0x{words[base + li]:x}"
                )


def test_default_undriven_validation_fail_fast(tmp_path: Path) -> None:
    dut = tmp_path / "multi_in_dut.sv"
    dut.write_text(_MULTI_IN_SV, encoding="utf-8")

    with pytest.raises(ValueError, match="default_undriven"):
        Bench(sources=[dut], top="multi_in_dut", default_undriven="one")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="default_undriven"):
        Bench(sources=[dut], top="multi_in_dut", default_undriven=0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="default_undriven"):
        VerificationIR(default_undriven="one")  # type: ignore[arg-type]

    # Default remains "random" for backward compatibility
    tb_default = Bench(sources=[dut], top="multi_in_dut")
    assert tb_default.default_undriven == "random"
    assert tb_default.lower().default_undriven == "random"

    tb_zero = Bench(sources=[dut], top="multi_in_dut", default_undriven="zero")
    assert tb_zero.default_undriven == "zero"
    assert tb_zero.lower().default_undriven == "zero"


def test_stimulus_plan_zero_avoids_keyed_draws(tmp_path: Path) -> None:
    dut = tmp_path / "multi_in_dut.sv"
    dut.write_text(_MULTI_IN_SV, encoding="utf-8")
    nl_json = tmp_path / "multi_in_dut.json"
    synthesize_to_json([dut], "multi_in_dut", nl_json, mode="word")
    nl = load_yosys_json(nl_json, top="multi_in_dut")

    tb_zero = Bench(sources=[dut], top="multi_in_dut", default_undriven="zero")
    tb_zero.drive_const("in_a", 0x12)
    plan_zero = build_stimulus_plan(tb_zero.lower(), nl, "clk", "rst_n", True)
    assert plan_zero.default_undriven == "zero"
    by_name_z = {e.port_name: e for e in plan_zero.entries}
    assert by_name_z["in_a"].kind == "const"
    assert by_name_z["in_a"].const_val == 0x12
    for pname in ("in_b", "in_ready", "in_constr", "in_bfm", "in_seq", "in_wide72", "side_abort", "side_diag"):
        assert by_name_z[pname].kind == "undriven_zero"
        assert by_name_z[pname].undriven_chunk_idx == -1

    tb_rand = Bench(sources=[dut], top="multi_in_dut", default_undriven="random")
    tb_rand.drive_const("in_a", 0x12)
    plan_rand = build_stimulus_plan(tb_rand.lower(), nl, "clk", "rst_n", True)
    assert plan_rand.default_undriven == "random"
    by_name_r = {e.port_name: e for e in plan_rand.entries}
    assert by_name_r["in_wide72"].kind == "undriven"
    assert by_name_r["in_wide72"].undriven_chunk_idx >= 0


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
@pytest.mark.parametrize("mode", ["word", "bitsliced", "warp-kway"])
def test_default_undriven_zero_across_all_gpu_backends_and_tape_repro(tmp_path: Path, mode: str) -> None:
    dut = tmp_path / "multi_in_dut.sv"
    dut.write_text(_MULTI_IN_SV, encoding="utf-8")

    # 1. With default_undriven="zero", all undriven inputs (including wide 72b) stay strictly 0
    tb_z = Bench(
        sources=[dut],
        top="multi_in_dut",
        mode=mode,
        reset_cycles=2,
        default_undriven="zero",
    )
    tb_z.drive_const("in_a", 0x05)
    tb_z.assert_always("wide72_is_zero", "!any_wide72")
    tb_z.assert_always("abort_is_zero", "!side_abort_seen")
    tb_z.assert_always("diag_is_zero", "!side_diag_seen")
    tb_z.assert_always("in_b_is_zero", "!in_b_seen")
    tb_z.cover("abort_zero_cov", "side_abort_seen", bins={"zero": 0, "one": 1})

    res_z = tb_z.run(instances=64, cycles=40, seed=7, kway=2, out_dir=tmp_path / f"gpu_{mode}", return_sigs=True)
    assert res_z.passed
    assert res_z.mode == mode
    assert res_z.coverage["abort_zero_cov"]["zero"] == 64 * 40
    assert res_z.coverage["abort_zero_cov"]["one"] == 0
    assert res_z.prng_streams == {}
    manifest_z = json.loads(res_z.manifest_path.read_text(encoding="utf-8"))
    assert manifest_z["default_undriven"] == "zero"

    # 2. Export .tape v2 and verify dumb Verilator VCD replay matches 100% and tape records 0s
    tape_path = tmp_path / f"{mode}_zero.tape"
    vcd_path = tmp_path / f"{mode}_zero.vcd"
    hdr = export_gpu_tape(
        res_z.manifest_path,
        instance_id=3,
        seed=7,
        cycles=40,
        tape_out=tape_path,
    )
    vsig, out_wf = replay_tape_verilator(res_z.manifest_path, tape_path, waveform_out=vcd_path)
    assert vsig == hdr.gpu_sig
    assert out_wf is not None and out_wf.is_file() and out_wf.stat().st_size > 0
    _assert_tape_port_always_zero(
        tape_path, {"in_b", "in_ready", "in_constr", "in_bfm", "in_seq", "in_wide72", "side_abort", "side_diag"}
    )

    # 3. Switching to default_undriven="random" in SAME out_dir must NOT hit stale cache
    tb_r = Bench(
        sources=[dut],
        top="multi_in_dut",
        mode=mode,
        reset_cycles=2,
        default_undriven="random",
    )
    tb_r.drive_const("in_a", 0x05)
    tb_r.assert_always("wide72_is_zero", "!any_wide72")
    tb_r.assert_always("abort_is_zero", "!side_abort_seen")
    tb_r.assert_always("diag_is_zero", "!side_diag_seen")
    tb_r.assert_always("in_b_is_zero", "!in_b_seen")
    tb_r.cover("abort_zero_cov", "side_abort_seen", bins={"zero": 0, "one": 1})

    res_r = tb_r.run(instances=64, cycles=40, seed=7, kway=2, out_dir=tmp_path / f"gpu_{mode}", return_sigs=True)
    assert not res_r.passed
    assert res_r.artifact_hash != res_z.artifact_hash
    assert res_r.manifest_path != res_z.manifest_path
    manifest_r = json.loads(res_r.manifest_path.read_text(encoding="utf-8"))
    assert manifest_r["default_undriven"] == "random"


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_default_undriven_zero_overrides_and_gpu_vs_cpu_0diff(tmp_path: Path) -> None:
    dut = tmp_path / "multi_in_dut.sv"
    dut.write_text(_MULTI_IN_SV, encoding="utf-8")

    class BfmState(State):
        step_val: u8 = 0x10

    @bfm
    class SideBfm:
        state: BfmState
        drive_ports = {"in_bfm": (u8, 0)}
        observe_ports = {"out_bfm_echo": u8, "any_wide72": u1}

        def drive(self, st, bus):
            bus.in_bfm = st.step_val

        def step(self, st, bus, rng):
            check(bus.any_wide72 == 0, "wide72_must_stay_zero")
            st.step_val = u8((st.step_val + 3) & 0xFF)

    @sequencer(
        drive_ports={"in_seq": (u8, 0)},
        observe_ports={"out_seq_echo": u8},
    )
    async def seq_driver(bus, rng):
        for i in range(8):
            bus.in_seq = u8(0x20 + i)
            await tick(1)
        bus.in_seq = u8(0x7F)
        await tick(1)

    def _build(default_mode: str) -> Bench:
        tb = Bench(
            sources=[dut],
            top="multi_in_dut",
            mode="word",
            reset_cycles=2,
            default_undriven=default_mode,  # type: ignore[arg-type]
        )
        tb.drive_const("in_a", 0x33)
        tb.drive_ready("in_ready", prob=0.5)
        tb.constrain_input("in_constr", InputConstraint.enum([0x11, 0x22, 0x44]))
        tb.attach(
            SideBfm,
            name="bfm0",
            ports={"in_bfm": "in_bfm", "out_bfm_echo": "out_bfm_echo", "any_wide72": "any_wide72"},
        )
        tb.attach(
            seq_driver,
            name="seq0",
            ports={"in_seq": "in_seq", "out_seq_echo": "out_seq_echo"},
        )
        # Undriven ports: in_b, in_wide72 (72b), side_abort, side_diag
        tb.assert_always("undriven_wide72_zero", "!any_wide72")
        tb.assert_always("undriven_abort_zero", "!side_abort_seen")
        tb.assert_always("undriven_diag_zero", "!side_diag_seen")
        tb.assert_always("undriven_in_b_zero", "!in_b_seen")
        # Confirm explicit overrides actually drove non-zero values
        tb.cover("bfm_echo_nz", "out_bfm_echo != 0", bins={"zero": 0, "nz": 1})
        tb.cover("seq_echo_nz", "out_seq_echo != 0", bins={"zero": 0, "nz": 1})
        tb.cover("ready_seen", "in_ready_seen", bins={"no": 0, "yes": 1})
        tb.cover("constr_seen", "in_constr_seen", bins={"no": 0, "yes": 1})
        return tb

    gpu_dir = tmp_path / "gpu_out"
    cpu_dir = tmp_path / "cpu_out"

    res_gpu = _build("zero").run(instances=32, cycles=48, seed=42, out_dir=gpu_dir, return_sigs=True, backend="gpu")
    res_cpu = _build("zero").run(instances=32, cycles=48, seed=42, out_dir=cpu_dir, return_sigs=True, backend="cpu")

    assert res_gpu.passed and res_cpu.passed
    # 100% GPU vs CPU 0-Diff across output_sigs, coverage, effectiveness, and prng_streams
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.coverage == res_cpu.coverage
    assert res_gpu.effectiveness == res_cpu.effectiveness
    assert res_gpu.prng_streams == res_cpu.prng_streams
    assert res_gpu.effectiveness is not None and not res_gpu.effectiveness.has_vacuous

    # Explicit overrides worked (non-zero hits on every explicitly driven port)
    assert res_gpu.coverage["bfm_echo_nz"]["nz"] > 0
    assert res_gpu.coverage["seq_echo_nz"]["nz"] > 0
    assert res_gpu.coverage["ready_seen"]["yes"] > 0
    assert res_gpu.coverage["constr_seen"]["yes"] > 0

    # Manifest persists default_undriven on both GPU and CPU
    assert json.loads(res_gpu.manifest_path.read_text(encoding="utf-8"))["default_undriven"] == "zero"
    assert json.loads(res_cpu.manifest_path.read_text(encoding="utf-8"))["default_undriven"] == "zero"

    # Witness .tape v2 -> Verilator VCD repro passes parity_ok=True
    wit = res_gpu.witnesses["seq_echo_nz"]["nz"]
    repro_res = wit.repro(waveform_out=tmp_path / "witness.vcd", extra_cycles=8)
    assert repro_res.parity_ok is True
    assert repro_res.waveform_path is not None and repro_res.waveform_path.is_file()
    _assert_tape_port_always_zero(repro_res.tape_path, {"in_b", "in_wide72", "side_abort", "side_diag"})

    # Switching to default_undriven="random" in SAME out_dir changes artifact_hash on both GPU & CPU
    res_gpu_r = _build("random").run(instances=32, cycles=48, seed=42, out_dir=gpu_dir, return_sigs=True, backend="gpu")
    res_cpu_r = _build("random").run(instances=32, cycles=48, seed=42, out_dir=cpu_dir, return_sigs=True, backend="cpu")
    assert not res_gpu_r.passed and not res_cpu_r.passed
    assert res_gpu_r.output_sigs == res_cpu_r.output_sigs
    assert res_gpu_r.artifact_hash != res_gpu.artifact_hash
    assert res_cpu_r.artifact_hash != res_cpu.artifact_hash
    assert json.loads(res_gpu_r.manifest_path.read_text(encoding="utf-8"))["default_undriven"] == "random"
    assert json.loads(res_cpu_r.manifest_path.read_text(encoding="utf-8"))["default_undriven"] == "random"

