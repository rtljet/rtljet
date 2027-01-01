"""Tests for explicit opt-in synchronous `clock_aliases` across frontend, compilers, Bench, CPU backend, CLI, and repro."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rtljet
from rtljet.cli import main as cli_main
from rtljet.compiler import compile_design
from rtljet.compiler.stimulus import InputConstraint
from rtljet.frontend import inspect_design
from rtljet.frontend.yosys import find_yosys
from rtljet.repro import diff_tape_rtl, verify_parity
from rtljet.repro.tape import export_gpu_tape, read_tape, replay_tape_verilator
from rtljet.repro.verilator import compute_verilator_cache_key
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Bench,
    State,
    bfm,
    check,
    check_eq,
    sequencer,
    tick,
    u1,
    u8,
    u32,
)

_HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and detect_gpu())
_HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))

# Synthetic IP-agnostic multi-gated-clock RTL with cross-domain registers and gclken output.
_MULTI_GCLK_SV = """\
module multi_gclk_dut (
  input  logic       clk_main,
  input  logic       clk_g1,
  input  logic       clk_g2,
  input  logic       rst_n,
  input  logic       en1,
  input  logic [7:0] d1,
  input  logic       en2,
  input  logic [7:0] d2,
  input  logic [1:0] mode,
  output logic [7:0] q_main,
  output logic [7:0] q_g1,
  output logic [7:0] q_g2,
  output logic [7:0] sum_out,
  output logic       gclken
);
  always_ff @(posedge clk_g1) begin
    if (!rst_n) begin
      q_g1 <= 8'd0;
    end else if (en1) begin
      q_g1 <= d1;
    end
  end

  always_ff @(posedge clk_g2) begin
    if (!rst_n) begin
      q_g2 <= 8'd0;
    end else if (en2) begin
      q_g2 <= q_g1 ^ d2;
    end
  end

  always_ff @(posedge clk_main) begin
    if (!rst_n) begin
      q_main <= 8'd0;
      gclken <= 1'b0;
    end else begin
      q_main <= q_g1 + q_g2 + {6'd0, mode};
      gclken <= en1 | en2 | (mode != 2'b00);
    end
  end

  assign sum_out = q_main ^ q_g1 ^ q_g2;
endmodule
"""

# Gate variant with an intentional bug in q_g2 domain for diff_tape_rtl mismatch verification.
_MULTI_GCLK_BUGGY_SV = _MULTI_GCLK_SV.replace(
    "q_g2 <= q_g1 ^ d2;",
    "q_g2 <= (q_g1 ^ d2) ^ 8'h01;",
)

# Synthetic RTL where an aliased clock port is illegally used as combinational data.
_CLK_AS_DATA_SV = """\
module clk_as_data_dut (
  input  logic       clk_main,
  input  logic       clk_g1,
  input  logic       rst_n,
  input  logic [7:0] d,
  output logic [7:0] q,
  output logic       leak
);
  always_ff @(posedge clk_main) begin
    if (!rst_n) q <= 8'd0;
    else        q <= d;
  end
  always_ff @(posedge clk_g1) begin
    if (!rst_n) leak <= 1'b0;
    else        leak <= d[0] ^ clk_g1;
  end
endmodule
"""

_ALIASES = {"clk_g1": "clk_main", "clk_g2": "clk_main"}


def test_multiclock_rejected_without_aliases(tmp_path: Path) -> None:
    dut = tmp_path / "multi_gclk_dut.sv"
    dut.write_text(_MULTI_GCLK_SV, encoding="utf-8")

    rep = inspect_design(dut, top="multi_gclk_dut")
    assert not rep.simulatable
    assert any("Multi-clock" in iss for iss in rep.issues)

    with pytest.raises(ValueError, match="Multi-clock"):
        compile_design([dut], top="multi_gclk_dut", out_dir=tmp_path / "build", mode="word")


def test_inspect_and_cli_with_clock_aliases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dut = tmp_path / "multi_gclk_dut.sv"
    dut.write_text(_MULTI_GCLK_SV, encoding="utf-8")

    rep = inspect_design(dut, top="multi_gclk_dut", clock_aliases=_ALIASES)
    assert rep.simulatable
    assert rep.clock_port == "clk_main"
    assert rep.clock_aliases == _ALIASES
    assert rep.to_dict()["clock_aliases"] == _ALIASES
    assert "SIMULATABLE" in rep.format_text()

    rc = cli_main([
        "inspect",
        str(dut),
        "--top",
        "multi_gclk_dut",
        "--clock-alias",
        "clk_g1=clk_main",
        "--clock-alias",
        "clk_g2=clk_main",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["simulatable"] is True
    assert payload["clock_port"] == "clk_main"
    assert payload["clock_aliases"] == _ALIASES

    out_dir = tmp_path / "cli_compile"
    rc_c = cli_main([
        "compile",
        str(dut),
        "--top",
        "multi_gclk_dut",
        "--mode",
        "word",
        "-o",
        str(out_dir),
        "--clock-alias",
        "clk_g1=clk_main",
        "--clock-alias",
        "clk_g2=clk_main",
    ])
    assert rc_c == 0
    _ = capsys.readouterr()
    manifest = json.loads((out_dir / "multi_gclk_dut.word.manifest.json").read_text(encoding="utf-8"))
    assert manifest["clock_port"] == "clk_main"
    assert manifest["clock_aliases"] == _ALIASES
    sm_names = {e["name"] for e in manifest["stream_matrix"]}
    assert "clk_main" not in sm_names
    assert "clk_g1" not in sm_names
    assert "clk_g2" not in sm_names

    # Malformed & duplicate CLI --clock-alias flags fail fast
    with pytest.raises(ValueError, match="ALIAS=PRIMARY"):
        cli_main(["inspect", str(dut), "--top", "multi_gclk_dut", "--clock-alias", "badformat"])
    with pytest.raises(ValueError, match="Duplicate --clock-alias"):
        cli_main([
            "inspect",
            str(dut),
            "--top",
            "multi_gclk_dut",
            "--clock-alias",
            "clk_g1=clk_main",
            "--clock-alias",
            "clk_g1=clk_main",
        ])


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
@pytest.mark.parametrize("mode", ["bitsliced", "word", "warp-kway"])
def test_compile_and_verilator_parity_all_modes(tmp_path: Path, mode: str) -> None:
    dut = tmp_path / "multi_gclk_dut.sv"
    dut.write_text(_MULTI_GCLK_SV, encoding="utf-8")

    build_dir = tmp_path / f"build_{mode}"
    sim = rtljet.compile(
        dut,
        top="multi_gclk_dut",
        out_dir=build_dir,
        mode=mode,
        kway=2 if mode == "warp-kway" else None,
        clock_aliases=_ALIASES,
    )
    manifest = json.loads(sim.manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == mode
    assert manifest["clock_port"] == "clk_main"
    assert manifest["clock_aliases"] == _ALIASES
    sm_names = {e["name"] for e in manifest["stream_matrix"]}
    assert sm_names.isdisjoint({"clk_main", "clk_g1", "clk_g2"})

    parity = verify_parity(sim.manifest_path, instances=32, cycles=64, seed=42)
    assert parity.passed, f"Parity mismatches for mode={mode}: {parity.mismatches[:5]}"


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_bench_bfm_sequencer_gpu_vs_cpu_zero_diff_tape_repro_and_diff(tmp_path: Path) -> None:
    dut_gold = tmp_path / "multi_gclk_dut.sv"
    dut_gold.write_text(_MULTI_GCLK_SV, encoding="utf-8")
    dut_bug = tmp_path / "multi_gclk_buggy.sv"
    dut_bug.write_text(_MULTI_GCLK_BUGGY_SV, encoding="utf-8")

    class G1State(State):
        expected_q1: u8 = 0
        next_d1: u8 = 1
        armed: u1 = 0

    @bfm
    class G1DriverBfm:
        state: G1State
        drive_ports = {"en": (u1, 0), "d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.en = u1(1)
            bus.d = st.next_d1

        def step(self, st, bus, rng):
            if st.armed != 0:
                check_eq(bus.q, st.expected_q1, "g1_reg_echo")
            st.expected_q1 = bus.d
            st.next_d1 = u8(rng.bits(8))
            st.armed = u1(1)

    @sequencer(drive_ports={"en": (u1, 0), "d": (u8, 0)}, observe_ports={"q": u8})
    async def g2_seq(bus, rng) -> None:
        for _ in range(12):
            bus.en = u1(1)
            bus.d = u8(rng.bits(8))
            await tick(1)
            check(u32(bus.q) <= 255, "g2_q_valid")
            bus.en = u1(0)
            await tick(1)

    def _make_bench(src: Path) -> Bench:
        tb = Bench(
            sources=[src],
            top="multi_gclk_dut",
            mode="word",
            clock_aliases=_ALIASES,
            reset_cycles=2,
        )
        tb.attach(G1DriverBfm, name="g1_bfm", ports={"en": "en1", "d": "d1", "q": "q_g1"})
        tb.attach(g2_seq, name="g2_seq", ports={"en": "en2", "d": "d2", "q": "q_g2"})
        tb.drive_const("mode", 1)
        # On active cycles after first clock edge (prev(en1)==1), gclken must assert high.
        tb.assert_always("gclken_high", "gclken == 1", when="prev(en1) == 1")
        tb.cover("gclken_cov", "gclken", bins={"low": 0, "high": 1})
        tb.cover("sum_nonzero", "sum_out != 0")
        return tb

    tb_gpu = _make_bench(dut_gold)
    gpu_res = tb_gpu.run(
        instances=16,
        cycles=40,
        seed=123,
        out_dir=tmp_path / "gpu_out",
        backend="gpu",
        return_sigs=True,
    )
    assert gpu_res.passed, f"GPU bench failed: {gpu_res.first_fail}"
    assert not gpu_res.effectiveness.has_vacuous, f"Vacuous: {gpu_res.effectiveness.red_flags}"

    tb_cpu = _make_bench(dut_gold)
    cpu_res = tb_cpu.run(
        instances=16,
        cycles=40,
        seed=123,
        out_dir=tmp_path / "cpu_out",
        backend="cpu",
        return_sigs=True,
    )
    assert cpu_res.passed, f"CPU bench failed: {cpu_res.first_fail}"

    # Strict GPU vs CPU 0-Diff checks
    assert gpu_res.output_sigs == cpu_res.output_sigs
    assert gpu_res.coverage == cpu_res.coverage
    assert gpu_res.effectiveness.assertions == cpu_res.effectiveness.assertions

    # Verify manifest and tape_schema exclude all clock ports (primary + aliases)
    gpu_manifest = json.loads(gpu_res.manifest_path.read_text(encoding="utf-8"))
    assert gpu_manifest["clock_port"] == "clk_main"
    assert gpu_manifest["clock_aliases"] == _ALIASES
    schema_names = {e["name"] for e in gpu_manifest["tape_schema"]}
    assert schema_names.isdisjoint({"clk_main", "clk_g1", "clk_g2"})
    assert {"rst_n", "en1", "d1", "en2", "d2", "mode"} == schema_names

    # Export .tape v2 from GPU and verify Verilator VCD repro parity_ok=True
    tape_path = tmp_path / "repro.tape"
    hdr = export_gpu_tape(
        gpu_res.manifest_path,
        instance_id=3,
        seed=123,
        cycles=40,
        tape_out=tape_path,
    )
    assert hdr.clock_port == "clk_main"
    assert dict(hdr.clock_aliases) == _ALIASES
    read_hdr, _ = read_tape(tape_path)
    assert dict(read_hdr.clock_aliases) == _ALIASES
    assert {p.name for p in read_hdr.port_schema} == schema_names

    vcd_path = tmp_path / "repro.vcd"
    vsig, out_wf = replay_tape_verilator(gpu_res.manifest_path, tape_path, waveform_out=vcd_path)
    assert vsig == hdr.gpu_sig
    assert out_wf is not None and out_wf.is_file() and out_wf.stat().st_size > 0

    # Witness repro via BenchResult.witnesses also passes with parity_ok=True
    wit = gpu_res.witnesses["gclken_cov"]["high"]
    wit_repro = wit.repro(tmp_path / "witness.vcd")
    assert wit_repro.parity_ok is True
    assert wit_repro.waveform_path is not None and wit_repro.waveform_path.is_file()

    # diff_tape_rtl: gold vs gold -> equivalent, gold vs buggy gate -> mismatch detected
    diff_ok = diff_tape_rtl(tape_path, gpu_res.manifest_path, gpu_res.manifest_path)
    assert diff_ok.equivalent is True
    assert diff_ok.gold_sig == diff_ok.gate_sig

    bug_art = compile_design(
        [dut_bug],
        top="multi_gclk_dut",
        out_dir=tmp_path / "bug_build",
        mode="word",
        clock_aliases=_ALIASES,
    )
    diff_bad = diff_tape_rtl(tape_path, gpu_res.manifest_path, bug_art.manifest)
    assert diff_bad.equivalent is False
    assert diff_bad.first_mismatch_cycle is not None
    assert any(pm.name in ("q_g2", "sum_out") for pm in diff_bad.mismatched_ports)


def test_verilator_cache_key_includes_clock_aliases(tmp_path: Path) -> None:
    dut = tmp_path / "multi_gclk_dut.sv"
    dut.write_text(_MULTI_GCLK_SV, encoding="utf-8")

    k_none = compute_verilator_cache_key(
        verilator_version="5.0",
        top="multi_gclk_dut",
        flags=("--cc",),
        cpp_src="int main(){return 0;}",
        sources=[dut],
        clock_aliases=None,
    )
    k_empty = compute_verilator_cache_key(
        verilator_version="5.0",
        top="multi_gclk_dut",
        flags=("--cc",),
        cpp_src="int main(){return 0;}",
        sources=[dut],
        clock_aliases={},
    )
    k_aliased = compute_verilator_cache_key(
        verilator_version="5.0",
        top="multi_gclk_dut",
        flags=("--cc",),
        cpp_src="int main(){return 0;}",
        sources=[dut],
        clock_aliases=_ALIASES,
    )
    assert k_none == k_empty
    assert k_aliased != k_none


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_clock_aliases_negative_validation(tmp_path: Path) -> None:
    dut = tmp_path / "multi_gclk_dut.sv"
    dut.write_text(_MULTI_GCLK_SV, encoding="utf-8")
    clk_data_dut = tmp_path / "clk_as_data_dut.sv"
    clk_data_dut.write_text(_CLK_AS_DATA_SV, encoding="utf-8")

    # 1. Unknown alias port
    with pytest.raises(ValueError, match="not found"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"no_such_clk": "clk_main"})

    # 2. Unknown primary port
    with pytest.raises(ValueError, match="not found"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_g1": "no_such_root"})

    # 3. Non-1-bit port
    with pytest.raises(ValueError, match="1-bit input port"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"d1": "clk_main"})
    with pytest.raises(ValueError, match="1-bit input port"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_g1": "d1"})

    # 4. Output port
    with pytest.raises(ValueError, match="must be an input port"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"gclken": "clk_main"})
    with pytest.raises(ValueError, match="must be an input port"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_g1": "gclken"})

    # 5. Self-alias
    with pytest.raises(ValueError, match="Self-aliasing"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_main": "clk_main"})

    # 6. Chain / cycle
    with pytest.raises(ValueError, match="chain/cycle"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_g2": "clk_g1", "clk_g1": "clk_main"})

    # 7. Multiple distinct root clocks
    with pytest.raises(ValueError, match="single primary root clock"):
        inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_g1": "clk_main", "clk_g2": "en1"})

    # 8. Mismatched explicit clock_port vs clock_aliases primary
    with pytest.raises(ValueError, match="does not match clock_aliases primary target"):
        compile_design(
            [dut],
            top="multi_gclk_dut",
            out_dir=tmp_path / "mismatch_root",
            mode="word",
            clock_port="en1",
            clock_aliases=_ALIASES,
        )

    # 9. Incomplete alias map leaving 2 clocks
    rep_incomplete = inspect_design(dut, top="multi_gclk_dut", clock_aliases={"clk_g1": "clk_main"})
    assert not rep_incomplete.simulatable
    assert any("Multi-clock" in iss for iss in rep_incomplete.issues)
    with pytest.raises(ValueError, match="Multi-clock"):
        compile_design(
            [dut],
            top="multi_gclk_dut",
            out_dir=tmp_path / "incomplete",
            mode="word",
            clock_aliases={"clk_g1": "clk_main"},
        )

    # 10. Aliased clock consumed as combinational data
    with pytest.raises(ValueError, match="combinational"):
        inspect_design(clk_data_dut, top="clk_as_data_dut", clock_aliases={"clk_g1": "clk_main"})

    # 11. Driving an aliased clock port via drive_const
    tb_const = Bench(
        sources=[dut],
        top="multi_gclk_dut",
        mode="word",
        clock_aliases=_ALIASES,
    )
    tb_const.drive_const("clk_g1", 1)
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'clk_g1'"):
        tb_const.run(instances=4, cycles=4, out_dir=tmp_path / "neg_const", backend="cpu")

    # 12. Driving an aliased clock port via constrain_input
    tb_constr = Bench(
        sources=[dut],
        top="multi_gclk_dut",
        mode="word",
        clock_aliases=_ALIASES,
    )
    tb_constr.constrain_input("clk_g2", InputConstraint.const(1))
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'clk_g2'"):
        tb_constr.run(instances=4, cycles=4, out_dir=tmp_path / "neg_constr", backend="cpu")

    # 13. Driving an aliased clock port via @bfm
    class DummyState(State):
        x: u1 = 0

    @bfm
    class BadClkBfm:
        state: DummyState
        drive_ports = {"c": (u1, 0)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.c = u1(1)

        def step(self, st, bus, rng):
            st.x = u1(1)

    tb_bfm = Bench(
        sources=[dut],
        top="multi_gclk_dut",
        mode="word",
        clock_aliases=_ALIASES,
    )
    tb_bfm.attach(BadClkBfm, name="bad_clk_bfm", ports={"c": "clk_g1", "q": "q_g1"})
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'clk_g1'"):
        tb_bfm.run(instances=4, cycles=4, out_dir=tmp_path / "neg_bfm", backend="cpu")
