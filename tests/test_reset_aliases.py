"""Tests for explicit opt-in `reset_aliases` across frontend, compilers, Bench, CPU backend, CLI, and repro."""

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
from rtljet.repro.tape import (
    TapeHeader,
    TapePortSchema,
    export_gpu_tape,
    read_tape,
    replay_tape_verilator,
    write_tape,
)
from rtljet.repro.verilator import compute_verilator_cache_key
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Bench,
    RandomWords,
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

# Synthetic IP-agnostic dual-reset + dual-gated-clock RTL:
# - rst_a_n (active-low): async reset DFFs
# - rst_b_n (active-low): async reset DFFs, sync reset DFFs, combinational logic, AND direct output pass-through
# - clk_main & clk_g1: dual gated clocks combined with clock_aliases
_DUAL_RST_GCLK_SV = """\
module dual_rst_gclk_dut (
  input  logic       clk_main,
  input  logic       clk_g1,
  input  logic       rst_a_n,
  input  logic       rst_b_n,
  input  logic       en1,
  input  logic [7:0] d1,
  input  logic       en2,
  input  logic [7:0] d2,
  input  logic [1:0] mode,
  output logic [7:0] q_a,
  output logic [7:0] q_b_async,
  output logic [7:0] q_b_sync,
  output logic [7:0] sum_out,
  output logic       rst_comb_out,
  output logic       rst_passthru
);
  // Async active-low reset on primary rst_a_n (clk_main)
  always_ff @(posedge clk_main or negedge rst_a_n) begin
    if (!rst_a_n) begin
      q_a <= 8'd0;
    end else if (en1) begin
      q_a <= d1;
    end
  end

  // Async active-low reset on aliased rst_b_n (clk_g1)
  always_ff @(posedge clk_g1 or negedge rst_b_n) begin
    if (!rst_b_n) begin
      q_b_async <= 8'd0;
    end else if (en2) begin
      q_b_async <= q_a ^ d2;
    end
  end

  // Synchronous active-low reset on aliased rst_b_n (clk_main)
  always_ff @(posedge clk_main) begin
    if (!rst_b_n) begin
      q_b_sync <= 8'h5A;
    end else begin
      q_b_sync <= q_a + q_b_async + {6'd0, mode};
    end
  end

  // Combinational logic AND direct pass-through consuming aliased rst_b_n
  assign rst_comb_out = rst_b_n & (en1 | en2 | (mode != 2'b00));
  assign rst_passthru = rst_b_n;
  assign sum_out = q_a ^ q_b_async ^ q_b_sync;
endmodule
"""

# Buggy gate variant in q_b_async domain for diff_tape_rtl mismatch verification.
_DUAL_RST_GCLK_BUGGY_SV = _DUAL_RST_GCLK_SV.replace(
    "q_b_async <= q_a ^ d2;",
    "q_b_async <= (q_a ^ d2) ^ 8'h01;",
)

# Three-reset RTL for incomplete alias & chain/multi-root negative tests.
_TRIPLE_RST_SV = """\
module triple_rst_dut (
  input  logic       clk,
  input  logic       rst_a_n,
  input  logic       rst_b_n,
  input  logic       rst_c_n,
  input  logic       en,
  input  logic [7:0] d,
  output logic [7:0] q
);
  logic [7:0] qa, qb, qc;
  always_ff @(posedge clk or negedge rst_a_n) begin
    if (!rst_a_n) qa <= 8'd0;
    else if (en)  qa <= d;
  end
  always_ff @(posedge clk or negedge rst_b_n) begin
    if (!rst_b_n) qb <= 8'd0;
    else          qb <= qa;
  end
  always_ff @(posedge clk or negedge rst_c_n) begin
    if (!rst_c_n) qc <= 8'd0;
    else          qc <= qb;
  end
  assign q = qa ^ qb ^ qc;
endmodule
"""

# Conflicting polarity RTL: active-low rst_a_n vs active-high rst_b (async).
_CONFLICT_POL_ASYNC_SV = """\
module conflict_pol_async_dut (
  input  logic       clk,
  input  logic       rst_a_n,
  input  logic       rst_b,
  input  logic [7:0] d,
  output logic [7:0] q
);
  logic [7:0] qa, qb;
  always_ff @(posedge clk or negedge rst_a_n) begin
    if (!rst_a_n) qa <= 8'd0;
    else          qa <= d;
  end
  always_ff @(posedge clk or posedge rst_b) begin
    if (rst_b) qb <= 8'd0;
    else       qb <= qa;
  end
  assign q = qa ^ qb;
endmodule
"""

# Conflicting polarity RTL: active-low rst_a_n vs active-high rst_b (sync).
_CONFLICT_POL_SYNC_SV = """\
module conflict_pol_sync_dut (
  input  logic       clk,
  input  logic       rst_a_n,
  input  logic       rst_b,
  input  logic [7:0] d,
  output logic [7:0] q
);
  logic [7:0] qa, qb;
  always_ff @(posedge clk) begin
    if (!rst_a_n) qa <= 8'd0;
    else          qa <= d;
  end
  always_ff @(posedge clk) begin
    if (rst_b) qb <= 8'd0;
    else       qb <= qa;
  end
  assign q = qa ^ qb;
endmodule
"""

_CLK_ALIASES = {"clk_g1": "clk_main"}
_RST_ALIASES = {"rst_b_n": "rst_a_n"}


def test_dual_reset_rejected_without_aliases(tmp_path: Path) -> None:
    dut = tmp_path / "dual_rst_gclk_dut.sv"
    dut.write_text(_DUAL_RST_GCLK_SV, encoding="utf-8")

    rep = inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES)
    assert not rep.simulatable
    assert any("Multiple primary-input reset" in iss for iss in rep.issues)

    with pytest.raises(ValueError, match="Multiple primary-input reset"):
        compile_design(
            [dut],
            top="dual_rst_gclk_dut",
            out_dir=tmp_path / "build",
            mode="word",
            clock_aliases=_CLK_ALIASES,
        )


def test_inspect_and_cli_with_reset_aliases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dut = tmp_path / "dual_rst_gclk_dut.sv"
    dut.write_text(_DUAL_RST_GCLK_SV, encoding="utf-8")

    rep = inspect_design(
        dut,
        top="dual_rst_gclk_dut",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    assert rep.simulatable
    assert rep.clock_port == "clk_main"
    assert rep.clock_aliases == _CLK_ALIASES
    assert rep.reset_port == "rst_a_n"
    assert rep.reset_aliases == _RST_ALIASES
    assert rep.reset_active_low is True
    assert rep.to_dict()["reset_aliases"] == _RST_ALIASES
    assert "SIMULATABLE" in rep.format_text()
    assert "reset_aliases=" in rep.format_text()

    rc = cli_main([
        "inspect",
        str(dut),
        "--top",
        "dual_rst_gclk_dut",
        "--clock-alias",
        "clk_g1=clk_main",
        "--reset-alias",
        "rst_b_n=rst_a_n",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["simulatable"] is True
    assert payload["clock_port"] == "clk_main"
    assert payload["clock_aliases"] == _CLK_ALIASES
    assert payload["reset_port"] == "rst_a_n"
    assert payload["reset_aliases"] == _RST_ALIASES

    out_dir = tmp_path / "cli_compile"
    rc_c = cli_main([
        "compile",
        str(dut),
        "--top",
        "dual_rst_gclk_dut",
        "--mode",
        "word",
        "-o",
        str(out_dir),
        "--clock-alias",
        "clk_g1=clk_main",
        "--reset-alias",
        "rst_b_n=rst_a_n",
    ])
    assert rc_c == 0
    _ = capsys.readouterr()
    manifest = json.loads((out_dir / "dual_rst_gclk_dut.word.manifest.json").read_text(encoding="utf-8"))
    assert manifest["clock_port"] == "clk_main"
    assert manifest["clock_aliases"] == _CLK_ALIASES
    assert manifest["reset_port"] == "rst_a_n"
    assert manifest["reset_aliases"] == _RST_ALIASES
    sm_names = {e["name"] for e in manifest["stream_matrix"]}
    assert sm_names.isdisjoint({"clk_main", "clk_g1", "rst_a_n", "rst_b_n"})

    # Malformed & duplicate CLI --reset-alias flags fail fast
    with pytest.raises(ValueError, match="ALIAS=PRIMARY"):
        cli_main([
            "inspect",
            str(dut),
            "--top",
            "dual_rst_gclk_dut",
            "--clock-alias",
            "clk_g1=clk_main",
            "--reset-alias",
            "badformat",
        ])
    with pytest.raises(ValueError, match="Duplicate --reset-alias"):
        cli_main([
            "inspect",
            str(dut),
            "--top",
            "dual_rst_gclk_dut",
            "--clock-alias",
            "clk_g1=clk_main",
            "--reset-alias",
            "rst_b_n=rst_a_n",
            "--reset-alias",
            "rst_b_n=rst_a_n",
        ])


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
@pytest.mark.parametrize("mode", ["bitsliced", "word", "warp-kway"])
def test_compile_and_verilator_parity_all_modes(tmp_path: Path, mode: str) -> None:
    dut = tmp_path / "dual_rst_gclk_dut.sv"
    dut.write_text(_DUAL_RST_GCLK_SV, encoding="utf-8")

    build_dir = tmp_path / f"build_{mode}"
    sim = rtljet.compile(
        dut,
        top="dual_rst_gclk_dut",
        out_dir=build_dir,
        mode=mode,
        kway=2 if mode == "warp-kway" else None,
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
        mid_reset_prob=0.15 if mode == "word" else 0.0,
    )
    manifest = json.loads(sim.manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == mode
    assert manifest["clock_port"] == "clk_main"
    assert manifest["clock_aliases"] == _CLK_ALIASES
    assert manifest["reset_port"] == "rst_a_n"
    assert manifest["reset_aliases"] == _RST_ALIASES
    sm_names = {e["name"] for e in manifest["stream_matrix"]}
    assert sm_names.isdisjoint({"clk_main", "clk_g1", "rst_b_n"})

    parity = verify_parity(sim.manifest_path, instances=32, cycles=64, seed=42)
    assert parity.passed, f"Parity mismatches for mode={mode}: {parity.mismatches[:5]}"


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_bench_bfm_sequencer_mid_reset_gpu_vs_cpu_zero_diff_tape_repro_and_diff(tmp_path: Path) -> None:
    dut_gold = tmp_path / "dual_rst_gclk_dut.sv"
    dut_gold.write_text(_DUAL_RST_GCLK_SV, encoding="utf-8")
    dut_bug = tmp_path / "dual_rst_gclk_buggy.sv"
    dut_bug.write_text(_DUAL_RST_GCLK_BUGGY_SV, encoding="utf-8")

    class DomainAState(State):
        expected_qa: u8 = 0
        next_d1: u8 = 1
        armed: u1 = 0

    @bfm
    class DomainABfm:
        state: DomainAState
        drive_ports = {"en": (u1, 0), "d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.en = u1(1)
            bus.d = st.next_d1

        def step(self, st, bus, rng):
            if st.armed != 0:
                check_eq(bus.q, st.expected_qa, "qa_reg_echo")
            st.expected_qa = bus.d
            st.next_d1 = u8(rng.bits(8))
            st.armed = u1(1)

    @sequencer(drive_ports={"en": (u1, 0), "d": (u8, 0)}, observe_ports={"q": u8})
    async def domain_b_seq(bus, rng) -> None:
        for _ in range(12):
            bus.en = u1(1)
            bus.d = u8(rng.bits(8))
            await tick(1)
            check(u32(bus.q) <= 255, "qb_valid")
            bus.en = u1(0)
            await tick(1)

    def _make_bench(src: Path) -> Bench:
        tb = Bench(
            sources=[src],
            top="dual_rst_gclk_dut",
            mode="word",
            clock_aliases=_CLK_ALIASES,
            reset_aliases=_RST_ALIASES,
            reset_cycles=2,
            mid_reset_prob=0.15,
        )
        tb.attach(DomainABfm, name="dom_a_bfm", ports={"en": "en1", "d": "d1", "q": "q_a"})
        tb.attach(domain_b_seq, name="dom_b_seq", ports={"en": "en2", "d": "d2", "q": "q_b_async"})
        tb.drive_const("mode", 1)
        # On every cycle (including mid-reset!), rst_passthru (driven by aliased rst_b_n) must equal rst_a_n,
        # and rst_comb_out == rst_a_n (since mode==1 makes the OR term 1).
        tb.assert_always("rst_passthru_matches", "rst_passthru == rst_a_n")
        tb.assert_always("rst_comb_matches", "rst_comb_out == rst_a_n")
        tb.cover("rst_comb_cov", "rst_comb_out", bins={"low": 0, "high": 1})
        tb.cover("sum_nonzero", "sum_out != 0")
        return tb

    tb_gpu = _make_bench(dut_gold)
    gpu_res = tb_gpu.run(
        instances=16,
        cycles=48,
        seed=123,
        out_dir=tmp_path / "gpu_out",
        backend="gpu",
        return_sigs=True,
    )
    assert gpu_res.passed, f"GPU bench failed: {gpu_res.first_fail}"
    assert not gpu_res.effectiveness.has_vacuous, f"Vacuous: {gpu_res.effectiveness.red_flags}"
    # Mid-reset must have triggered so both low (mid-reset active) and high bins were hit!
    assert gpu_res.coverage["rst_comb_cov"]["low"] > 0
    assert gpu_res.coverage["rst_comb_cov"]["high"] > 0

    tb_cpu = _make_bench(dut_gold)
    cpu_res = tb_cpu.run(
        instances=16,
        cycles=48,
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

    # Verify manifest and tape_schema exclude clocks & aliased resets, while keeping primary rst_a_n
    gpu_manifest = json.loads(gpu_res.manifest_path.read_text(encoding="utf-8"))
    cpu_manifest = json.loads(cpu_res.manifest_path.read_text(encoding="utf-8"))
    for mf in (gpu_manifest, cpu_manifest):
        assert mf["clock_port"] == "clk_main"
        assert mf["clock_aliases"] == _CLK_ALIASES
        assert mf["reset_port"] == "rst_a_n"
        assert mf["reset_aliases"] == _RST_ALIASES
        schema_names = {e["name"] for e in mf["tape_schema"]}
        assert schema_names.isdisjoint({"clk_main", "clk_g1", "rst_b_n"})
        assert {"rst_a_n", "en1", "d1", "en2", "d2", "mode"} == schema_names

    # Export .tape v2 from GPU and verify Verilator VCD repro parity_ok=True
    tape_path = tmp_path / "repro.tape"
    hdr = export_gpu_tape(
        gpu_res.manifest_path,
        instance_id=3,
        seed=123,
        cycles=48,
        tape_out=tape_path,
    )
    assert hdr.clock_port == "clk_main"
    assert dict(hdr.clock_aliases) == _CLK_ALIASES
    assert dict(hdr.reset_aliases) == _RST_ALIASES
    read_hdr, _ = read_tape(tape_path)
    assert dict(read_hdr.reset_aliases) == _RST_ALIASES
    assert {p.name for p in read_hdr.port_schema} == {"rst_a_n", "en1", "d1", "en2", "d2", "mode"}

    vcd_path = tmp_path / "repro.vcd"
    vsig, out_wf = replay_tape_verilator(gpu_res.manifest_path, tape_path, waveform_out=vcd_path)
    assert vsig == hdr.gpu_sig
    assert out_wf is not None and out_wf.is_file() and out_wf.stat().st_size > 0

    # Witness repro via BenchResult.witnesses (both mid-reset low and active high bins)
    wit = gpu_res.witnesses["rst_comb_cov"]["low"]
    wit_repro = wit.repro(tmp_path / "witness.vcd")
    assert wit_repro.parity_ok is True
    assert wit_repro.waveform_path is not None and wit_repro.waveform_path.is_file()

    # diff_tape_rtl: gold vs gold -> equivalent, gold vs buggy gate -> mismatch detected
    diff_ok = diff_tape_rtl(tape_path, gpu_res.manifest_path, gpu_res.manifest_path)
    assert diff_ok.equivalent is True
    assert diff_ok.gold_sig == diff_ok.gate_sig

    bug_art = compile_design(
        [dut_bug],
        top="dual_rst_gclk_dut",
        out_dir=tmp_path / "bug_build",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    diff_bad = diff_tape_rtl(tape_path, gpu_res.manifest_path, bug_art.manifest)
    assert diff_bad.equivalent is False
    assert diff_bad.first_mismatch_cycle is not None
    assert any(pm.name in ("q_b_async", "sum_out") for pm in diff_bad.mismatched_ports)


def test_verilator_cache_key_and_tape_backcompat(tmp_path: Path) -> None:
    dut = tmp_path / "dual_rst_gclk_dut.sv"
    dut.write_text(_DUAL_RST_GCLK_SV, encoding="utf-8")

    k_none = compute_verilator_cache_key(
        verilator_version="5.0",
        top="dual_rst_gclk_dut",
        flags=("--cc",),
        cpp_src="int main(){return 0;}",
        sources=[dut],
        reset_aliases=None,
    )
    k_empty = compute_verilator_cache_key(
        verilator_version="5.0",
        top="dual_rst_gclk_dut",
        flags=("--cc",),
        cpp_src="int main(){return 0;}",
        sources=[dut],
        reset_aliases={},
    )
    k_aliased = compute_verilator_cache_key(
        verilator_version="5.0",
        top="dual_rst_gclk_dut",
        flags=("--cc",),
        cpp_src="int main(){return 0;}",
        sources=[dut],
        reset_aliases=_RST_ALIASES,
    )
    assert k_none == k_empty
    assert k_aliased != k_none

    # Backwards-compatible .tape v2 without reset_aliases field reads cleanly with reset_aliases=()
    legacy_tape = tmp_path / "legacy.tape"
    legacy_hdr = TapeHeader(
        artifact_hash="deadbeef12345678",
        module="dummy",
        mode="word",
        seed=1,
        instance_id=0,
        cycles=2,
        reset_cycles=1,
        total_cycles=3,
        clock_port="clk",
        words_per_cycle=1,
        port_schema=(TapePortSchema(name="rst_n", width=1, limbs=1),),
        gpu_sig=0x12345678,
        version=2,
    )
    write_tape(legacy_tape, legacy_hdr, [0, 1, 1])
    loaded_hdr, loaded_words = read_tape(legacy_tape)
    assert loaded_hdr.reset_aliases == ()
    assert loaded_words == [0, 1, 1]


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_reset_aliases_negative_validation(tmp_path: Path) -> None:
    dut = tmp_path / "dual_rst_gclk_dut.sv"
    dut.write_text(_DUAL_RST_GCLK_SV, encoding="utf-8")
    triple_dut = tmp_path / "triple_rst_dut.sv"
    triple_dut.write_text(_TRIPLE_RST_SV, encoding="utf-8")
    pol_async_dut = tmp_path / "conflict_pol_async_dut.sv"
    pol_async_dut.write_text(_CONFLICT_POL_ASYNC_SV, encoding="utf-8")
    pol_sync_dut = tmp_path / "conflict_pol_sync_dut.sv"
    pol_sync_dut.write_text(_CONFLICT_POL_SYNC_SV, encoding="utf-8")

    # 1. Conflicting polarity (active-high rst_b aliased to active-low rst_a_n) MUST fail (async & sync)
    with pytest.raises(ValueError, match="Conflicting reset polarities"):
        inspect_design(pol_async_dut, top="conflict_pol_async_dut", reset_aliases={"rst_b": "rst_a_n"})
    with pytest.raises(ValueError, match="Conflicting reset polarities"):
        compile_design(
            [pol_async_dut],
            top="conflict_pol_async_dut",
            out_dir=tmp_path / "pol_async",
            mode="word",
            reset_aliases={"rst_b": "rst_a_n"},
        )
    with pytest.raises(ValueError, match="Conflicting reset polarities"):
        inspect_design(pol_sync_dut, top="conflict_pol_sync_dut", reset_aliases={"rst_b": "rst_a_n"})

    # 2. Unknown alias / primary port
    with pytest.raises(ValueError, match="not found"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"no_such_rst": "rst_a_n"})
    with pytest.raises(ValueError, match="not found"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"rst_b_n": "no_such_root"})

    # 3. Non-1-bit port
    with pytest.raises(ValueError, match="1-bit input port"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"d1": "rst_a_n"})
    with pytest.raises(ValueError, match="1-bit input port"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"rst_b_n": "d1"})

    # 4. Output port
    with pytest.raises(ValueError, match="must be an input port"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"rst_passthru": "rst_a_n"})
    with pytest.raises(ValueError, match="must be an input port"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"rst_b_n": "rst_passthru"})

    # 5. Self-alias
    with pytest.raises(ValueError, match="Self-aliasing"):
        inspect_design(dut, top="dual_rst_gclk_dut", clock_aliases=_CLK_ALIASES, reset_aliases={"rst_a_n": "rst_a_n"})

    # 6. Chain / cycle
    with pytest.raises(ValueError, match="chain/cycle"):
        inspect_design(
            triple_dut,
            top="triple_rst_dut",
            reset_aliases={"rst_c_n": "rst_b_n", "rst_b_n": "rst_a_n"},
        )

    # 7. Multiple distinct root resets
    with pytest.raises(ValueError, match="single primary root reset"):
        inspect_design(
            triple_dut,
            top="triple_rst_dut",
            reset_aliases={"rst_b_n": "rst_a_n", "rst_c_n": "en"},
        )

    # 8. Mismatched explicit reset_port vs reset_aliases primary
    with pytest.raises(ValueError, match="does not match reset_aliases primary target"):
        compile_design(
            [dut],
            top="dual_rst_gclk_dut",
            out_dir=tmp_path / "mismatch_root",
            mode="word",
            clock_aliases=_CLK_ALIASES,
            reset_port="en1",
            reset_aliases=_RST_ALIASES,
        )

    # 9. Incomplete alias map leaving 2 reset domains
    rep_incomplete = inspect_design(triple_dut, top="triple_rst_dut", reset_aliases={"rst_b_n": "rst_a_n"})
    assert not rep_incomplete.simulatable
    assert any("Multiple primary-input reset" in iss for iss in rep_incomplete.issues)
    with pytest.raises(ValueError, match="Multiple primary-input reset"):
        compile_design(
            [triple_dut],
            top="triple_rst_dut",
            out_dir=tmp_path / "incomplete",
            mode="word",
            reset_aliases={"rst_b_n": "rst_a_n"},
        )

    # 10. Overlap with clock_aliases or primary clock port
    with pytest.raises(ValueError, match="overlap with clock_aliases"):
        inspect_design(
            dut,
            top="dual_rst_gclk_dut",
            clock_aliases=_CLK_ALIASES,
            reset_aliases={"clk_g1": "rst_a_n"},
        )
    with pytest.raises(ValueError, match="overlap with clock_aliases"):
        inspect_design(
            dut,
            top="dual_rst_gclk_dut",
            clock_aliases=_CLK_ALIASES,
            reset_aliases={"rst_b_n": "clk_main"},
        )
    with pytest.raises(ValueError, match="overlaps with sequential clock port"):
        inspect_design(
            triple_dut,
            top="triple_rst_dut",
            reset_aliases={"clk": "rst_a_n"},
        )

    # 11. Driving an aliased reset port via drive_const
    tb_const = Bench(
        sources=[dut],
        top="dual_rst_gclk_dut",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    tb_const.drive_const("rst_b_n", 1)
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'rst_b_n'"):
        tb_const.run(instances=4, cycles=4, out_dir=tmp_path / "neg_const", backend="cpu")

    # 12. Driving an aliased reset port via constrain_input
    tb_constr = Bench(
        sources=[dut],
        top="dual_rst_gclk_dut",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    tb_constr.constrain_input("rst_b_n", InputConstraint.const(1))
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'rst_b_n'"):
        tb_constr.run(instances=4, cycles=4, out_dir=tmp_path / "neg_constr", backend="cpu")

    # 13. Driving an aliased reset port via drive_ready
    tb_rdy = Bench(
        sources=[dut],
        top="dual_rst_gclk_dut",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    tb_rdy.drive_ready("rst_b_n", prob=0.5)
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'rst_b_n'"):
        tb_rdy.run(instances=4, cycles=4, out_dir=tmp_path / "neg_rdy", backend="cpu")

    # 14. Driving an aliased reset port via drive_stream
    tb_str = Bench(
        sources=[dut],
        top="dual_rst_gclk_dut",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    seq_h = tb_str.seq("s_bad", RandomWords(count=4, width=1))
    tb_str.drive_stream(seq_h, port="rst_b_n")
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'rst_b_n'"):
        tb_str.run(instances=4, cycles=4, out_dir=tmp_path / "neg_stream", backend="gpu")


    # 16. Driving an aliased reset port via @bfm
    class DummyState(State):
        x: u1 = 0

    @bfm
    class BadRstBfm:
        state: DummyState
        drive_ports = {"r": (u1, 1)}
        observe_ports = {"q": u8}

        def drive(self, st, bus):
            bus.r = u1(1)

        def step(self, st, bus, rng):
            st.x = u1(1)

    tb_bfm = Bench(
        sources=[dut],
        top="dual_rst_gclk_dut",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    tb_bfm.attach(BadRstBfm, name="bad_rst_bfm", ports={"r": "rst_b_n", "q": "q_a"})
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'rst_b_n'"):
        tb_bfm.run(instances=4, cycles=4, out_dir=tmp_path / "neg_bfm", backend="cpu")

    # 17. Driving an aliased reset port via @sequencer
    @sequencer(drive_ports={"r": (u1, 1)}, observe_ports={"q": u8})
    async def bad_rst_seq(bus, rng) -> None:
        bus.r = u1(1)
        await tick(1)

    tb_seq = Bench(
        sources=[dut],
        top="dual_rst_gclk_dut",
        mode="word",
        clock_aliases=_CLK_ALIASES,
        reset_aliases=_RST_ALIASES,
    )
    tb_seq.attach(bad_rst_seq, name="bad_rst_seq", ports={"r": "rst_b_n", "q": "q_a"})
    with pytest.raises(ValueError, match="cannot drive clock/reset port 'rst_b_n'"):
        tb_seq.run(instances=4, cycles=4, out_dir=tmp_path / "neg_seq", backend="cpu")

