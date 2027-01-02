"""Targeted regression tests for the 18 adjudicated Multi-Review findings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import rtljet
from rtljet import (
    Bench,
    State,
    bfm,
    check_eq,
    ref_model,
    sequencer,
    tick,
    u8,
    u32,
)
from rtljet.compiler.nvptx import compile_design
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.filelist import discover_readmem_deps
from rtljet.frontend.netlist import load_yosys_json
from rtljet.frontend.yosys import synthesize_design
from rtljet.plugins import BasePlugin, load_plugins_from_names
from rtljet.project import ProjectError, _load_bench_from_entry, load_project_config
from rtljet.repro.diff import _generate_diff_verilator_cpp, diff_tape_rtl
from rtljet.repro.minimize import make_verilator_assert_predicate
from rtljet.repro.tape import TapeHeader, TapePortSchema, write_tape
from rtljet.runtime.runner import _resolve_kernel_spec
from rtljet.toolchain import find_verilator


def _write_file(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


# --- Finding #2: rtljet diff active-low async reset prime ---
def test_diff_cpp_includes_active_low_reset_prime() -> None:
    manifest = {
        "module": "async_rst_dut",
        "clock_port": "clk",
        "reset_port": "rst_n",
        "reset_active_low": True,
        "outputs": [{"name": "y", "width": 8}],
    }
    schema = (TapePortSchema("rst_n", 1, 1), TapePortSchema("a", 8, 1))
    cpp = _generate_diff_verilator_cpp(manifest, schema, (("y", 8),))
    # emit_verilator_reset_prime_lines primes rst_n = 1; dut->eval(); before the loop
    assert "dut->rst_n = 1;" in cpp
    assert cpp.index("dut->rst_n = 1;") < cpp.index("for (uint32_t cyc = 0;")


# --- Finding #3: diff and minimize forward -y / +libext+ ---
@pytest.mark.skipif(find_verilator() is None, reason="verilator required")
def test_diff_and_minimize_forward_lib_dirs_and_exts(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    _write_file(
        libdir / "leaf.sv",
        """module leaf(input logic [7:0] a, output logic [7:0] y);
  assign y = a + 8'd1;
endmodule
""",
    )
    top_sv = _write_file(
        tmp_path / "top.sv",
        """module top(input logic clk, input logic rst, input logic [7:0] a, output logic [7:0] y);
  logic [7:0] w;
  leaf u_leaf(.a(a), .y(w));
  always_ff @(posedge clk) begin
    if (rst) y <= 8'd0;
    else y <= w;
  end
  always_ff @(posedge clk) begin
    if (!rst) assert(a != 8'hFF);
  end
endmodule
""",
    )
    art = compile_design(
        [top_sv],
        top="top",
        out_dir=tmp_path / "build",
        mode="word",
        lib_dirs=[libdir],
        lib_exts=[".sv"],
        ignore_assertions=True,
        reset_cycles=1,
    )
    manifest = json.loads(art.manifest.read_text(encoding="utf-8"))
    hdr = TapeHeader(
        artifact_hash=manifest.get("artifact_hash", "0" * 16),
        module="top",
        mode="word",
        seed=1,
        instance_id=0,
        cycles=3,
        reset_cycles=1,
        total_cycles=4,
        clock_port="clk",
        words_per_cycle=2,
        port_schema=(TapePortSchema("a", 8, 1), TapePortSchema("rst", 1, 1)),
        gpu_sig=0,
        version=2,
    )
    # cyc0: rst=1, a=0; cyc1: rst=0, a=5; cyc2: rst=0, a=0xFF (assert fail); cyc3: rst=0, a=1
    tape_path = tmp_path / "t.tape"
    write_tape(tape_path, hdr, [0, 1, 5, 0, 0xFF, 0, 1, 0])

    dres = diff_tape_rtl(tape_path, art.manifest, art.manifest)
    assert dres.equivalent is True
    assert dres.ports_compared == ("y",)

    # Create an assertion-enabled copy of the manifest to test make_verilator_assert_predicate
    asrt_manifest = dict(manifest)
    asrt_manifest["ignore_assertions"] = False
    if isinstance(asrt_manifest.get("effective_recipe"), dict):
        asrt_manifest["effective_recipe"] = {
            **asrt_manifest["effective_recipe"],
            "ignore_assertions": False,
        }
    asrt_manifest_path = tmp_path / "asrt.manifest.json"
    asrt_manifest_path.write_text(json.dumps(asrt_manifest), encoding="utf-8")
    pred = make_verilator_assert_predicate(asrt_manifest_path)
    assert pred(tape_path) is True


# --- Finding #4: diff bounds comparison to effective_active_cycles ---
@pytest.mark.skipif(find_verilator() is None, reason="verilator required")
def test_diff_respects_effective_active_cycles(tmp_path: Path) -> None:
    gold_sv = _write_file(
        tmp_path / "gold.sv",
        """module top(input logic clk, input logic rst, input logic [7:0] a, output logic [7:0] y);
  always_ff @(posedge clk) begin
    if (rst) y <= 8'd0;
    else y <= a;
  end
endmodule
""",
    )
    gate_sv = _write_file(
        tmp_path / "gate.sv",
        """module top(input logic clk, input logic rst, input logic [7:0] a, output logic [7:0] y);
  logic [3:0] cnt;
  always_ff @(posedge clk) begin
    if (rst) begin
      cnt <= 4'd0;
      y <= 8'd0;
    end else begin
      cnt <= cnt + 4'd1;
      // Diverge only after 2 active cycles (in zero-padded tail)
      y <= (cnt >= 4'd2) ? (a ^ 8'hFF) : a;
    end
  end
endmodule
""",
    )
    gold_art = compile_design([gold_sv], top="top", out_dir=tmp_path / "g", mode="word", reset_cycles=1)
    gate_art = compile_design([gate_sv], top="top", out_dir=tmp_path / "t", mode="word", reset_cycles=1)
    gman = json.loads(gold_art.manifest.read_text(encoding="utf-8"))
    hdr = TapeHeader(
        artifact_hash=gman.get("artifact_hash", "0" * 16),
        module="top",
        mode="word",
        seed=1,
        instance_id=0,
        cycles=6,
        reset_cycles=1,
        total_cycles=7,
        clock_port="clk",
        words_per_cycle=2,
        port_schema=(TapePortSchema("a", 8, 1), TapePortSchema("rst", 1, 1)),
        gpu_sig=0,
        version=2,
        effective_active_cycles=2,
    )
    tape_path = tmp_path / "short_eff.tape"
    # 1 reset cycle + 6 cycles total, only first 2 active cycles are effective
    words = [0, 1, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    write_tape(tape_path, hdr, words)
    dres = diff_tape_rtl(tape_path, gold_art.manifest, gate_art.manifest)
    assert dres.equivalent is True
    assert dres.cycles_compared == 2


# --- Finding #5: @sequencer loop variable preserves last value on exit & empty loop def-assign ---
@pytest.mark.skipif(find_verilator() is None, reason="verilator required")
def test_sequencer_for_loop_exit_value_and_empty_loop_def_assign(tmp_path: Path) -> None:
    sv = _write_file(
        tmp_path / "reg.sv",
        """module reg_dut(input logic clk, input logic rst, input logic [7:0] d, output logic [7:0] q);
  always_ff @(posedge clk) begin
    if (rst) q <= 8'd0;
    else q <= d;
  end
endmodule
""",
    )

    @sequencer(drive_ports={"d": u8}, observe_ports={"q": u8})
    async def seq_exit_val(bus):
        for i in range(3):
            bus.d = u8(i)
            await tick(1)
        # After range(3), i MUST be 2 (not 3!)
        bus.d = u8(i)
        await tick(1)
        check_eq(bus.q, u8(2), "exit_i")

    tb = Bench(sources=[sv], top="reg_dut", reset_cycles=1)
    tb.attach(seq_exit_val, name="seq1", ports={"d": "d", "q": "q"})
    res = tb.run(instances=2, cycles=8, seed=1, backend="cpu", out_dir=tmp_path / "out1")
    assert res.passed, res.first_fail

    # Empty loop must NOT mark loop variable as definitely assigned on exit
    with pytest.raises(ValueError, match="definite assignment"):

        @sequencer(drive_ports={"d": u8}, observe_ports={"q": u8})
        async def seq_empty_loop_bad(bus):
            for i in range(0):
                await tick(1)
            bus.d = u8(i)
            await tick(1)


# --- Finding #6: RTLJET_NO_CACHE=1 CPU CompiledBench persists exe_path ---
@pytest.mark.skipif(find_verilator() is None, reason="verilator required")
def test_cpu_compiled_bench_survives_no_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RTLJET_NO_CACHE", "1")
    sv = _write_file(
        tmp_path / "inv.sv",
        """module inv(input logic clk, input logic rst, input logic [7:0] a, output logic [7:0] y);
  always_ff @(posedge clk) begin
    if (rst) y <= 8'd0;
    else y <= ~a;
  end
endmodule
""",
    )
    tb = Bench(sources=[sv], top="inv", reset_cycles=1)
    compiled = tb.compile(backend="cpu", out_dir=tmp_path / "nocache_out")
    man = json.loads(compiled.manifest_path.read_text(encoding="utf-8"))
    assert Path(man["cpu_exe_path"]).is_file()
    res = compiled.run(instances=4, cycles=5, seed=1)
    assert res.passed


# --- Finding #7: rtljet.toml preserves valid 0 values ---
def test_project_toml_preserves_zero_values(tmp_path: Path) -> None:
    _write_file(
        tmp_path / "rtljet.toml",
        """[project]
name = "zero_cfg"
top = "dut"
sources = ["dut.sv"]
reset_cycles = 0

[profiles.default]
instances = 8
cycles = 10
seed = 0
device_id = 0
waveform_instance = 0

[benchmark]
gpu_instances = 16
cpu_instances = 4
parity_instances = 0
cycles = 10
parity_cycles = 4
seed = 0
""",
    )
    cfg = load_project_config(tmp_path)
    assert cfg.reset_cycles == 0
    prof = cfg.profiles["default"]
    assert prof.cycles == 10
    assert prof.seed == 0
    assert prof.device_id == 0
    assert prof.waveform_instance == 0
    assert cfg.benchmark.parity_instances == 0
    assert cfg.benchmark.cycles == 10
    assert cfg.benchmark.parity_cycles == 4
    assert cfg.benchmark.seed == 0

    # Negative reset_cycles or zero cycles must fail explicitly
    _write_file(
        tmp_path / "bad.toml",
        """[project]
top = "dut"
reset_cycles = -1
""",
    )
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_CONFIG_INVALID"):
        load_project_config(tmp_path / "bad.toml")

    _write_file(
        tmp_path / "bad_cycles.toml",
        """[project]
top = "dut"

[profiles.default]
cycles = 0
""",
    )
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_CONFIG_INVALID"):
        load_project_config(tmp_path / "bad_cycles.toml")


# --- Finding #8: Raw emit_word_ir rejects mid_reset_prob > 0 on resetless DUT ---
def test_raw_word_compile_rejects_mid_reset_without_reset_pin(tmp_path: Path) -> None:
    sv = _write_file(
        tmp_path / "norst.sv",
        """module norst(input logic clk, input logic [7:0] a, output logic [7:0] y);
  always_ff @(posedge clk) y <= a;
endmodule
""",
    )
    synth = synthesize_design([sv], "norst", tmp_path / "synth", mode="word")
    nl = load_yosys_json(synth.netlist_path, top="norst")
    with pytest.raises(ValueError, match="RTLJ_RESET_PIN_REQUIRED"):
        emit_word_ir(nl, mid_reset_prob=0.1)


# --- Finding #9: Initial $print does not underflow witness cycle & word/bitsliced align ---
def test_initial_print_witness_no_underflow_word_and_bitsliced(tmp_path: Path) -> None:
    from rtljet.compiler.bitsliced import emit_bitsliced_ir
    from rtljet.verify.bitsliced_adapter import BitslicedVerifyAdapter
    from rtljet.verify.ir import VerificationIR

    sv = _write_file(
        tmp_path / "init_print.sv",
        """module init_print(input logic clk, input logic rst, input logic a, output logic y);
  initial $display("boot");
  always_ff @(posedge clk) begin
    if (rst) y <= 1'b0;
    else y <= a;
  end
endmodule
""",
    )
    s_word = synthesize_design([sv], "init_print", tmp_path / "sw", mode="word", delete_print=False)
    nl_w = load_yosys_json(s_word.netlist_path, top="init_print")
    vir = VerificationIR(reset_cycles=2)
    w_emit = emit_word_ir(nl_w, reset_cycles=2, verification_ir=vir)
    # Witness recording must gate on %is_active so cyc==0 (< reset_cycles) never writes 4294967294
    assert "icmp eq i32 %v_cov_w_0, -1" in w_emit.llvm_ir
    assert "%cwa_" in w_emit.llvm_ir and ", %is_active" in w_emit.llvm_ir

    s_bs = synthesize_design([sv], "init_print", tmp_path / "sbs", mode="bitsliced", delete_print=False)
    nl_bs = load_yosys_json(s_bs.netlist_path, top="init_print")
    bs_adapter = BitslicedVerifyAdapter(vir)
    bs_adapter.validate(nl_bs, "clk", "rst")
    bs_emit = emit_bitsliced_ir(nl_bs, reset_cycles=2, verification_ir=vir)
    # Both word and bitsliced must check %cyc == 0 for initial-only $print and gate witness on %is_active
    assert "icmp eq i32 %cyc, 0" in w_emit.llvm_ir
    assert "icmp eq i32 %cyc, 0" in bs_emit.llvm_ir
    assert "icmp eq i32 %bv_wcyc_0, -1" in bs_emit.llvm_ir
    assert "%bcwa2_" in bs_emit.llvm_ir and ", %is_active" in bs_emit.llvm_ir


# --- Finding #11: load_plugins_from_names only loads requested entry points ---
def test_load_plugins_from_names_lazy_entry_points(monkeypatch) -> None:
    import rtljet.plugins as plugins_mod

    class _GoodPlugin(BasePlugin):
        name = "good_plug"

    loaded_names: list[str] = []

    class _FakeEP:
        def __init__(self, name: str, broken: bool = False):
            self.name = name
            self._broken = broken

        def load(self):
            loaded_names.append(self.name)
            if self._broken:
                raise ImportError("broken unrelated plugin")
            return lambda _cfg: _GoodPlugin()

    monkeypatch.setattr(
        plugins_mod,
        "_select_entry_points",
        lambda _grp: [_FakeEP("good_plug"), _FakeEP("unrelated_broken", broken=True)],
    )
    res = load_plugins_from_names(["good_plug"])
    assert len(res) == 1
    assert res[0].name == "good_plug"
    assert loaded_names == ["good_plug"]


# --- Finding #12: compile_design validates reset_cycles and block_size upfront ---
def test_compile_design_validates_reset_cycles_and_block_size(tmp_path: Path) -> None:
    sv = _write_file(tmp_path / "m.sv", "module m(input logic a, output logic y); assign y = a; endmodule\n")
    with pytest.raises(ValueError, match="reset_cycles"):
        compile_design([sv], top="m", out_dir=tmp_path / "o1", reset_cycles=-1)
    with pytest.raises(ValueError, match="reset_cycles"):
        compile_design([sv], top="m", out_dir=tmp_path / "o2", reset_cycles=0x80000000)
    with pytest.raises(ValueError, match="block_size"):
        compile_design([sv], top="m", out_dir=tmp_path / "o3", block_size=0)
    with pytest.raises(ValueError, match="block_size"):
        compile_design([sv], top="m", out_dir=tmp_path / "o4", block_size=2048)


# --- Finding #13: _load_bench_from_entry isolates sys.modules across projects ---
def test_load_bench_from_entry_cleans_sys_modules(tmp_path: Path) -> None:
    from rtljet.project import ProjectProfile

    for tag in ("proj_a", "proj_b"):
        pdir = tmp_path / tag
        sv_f = _write_file(pdir / "dut.sv", f"module {tag}(input logic a, output logic y); assign y = a; endmodule\n")
        _write_file(pdir / "tb" / "shared_helper.py", f"TAG = {tag!r}\n")
        _write_file(pdir / "tb" / "ns_pkg" / "leaf.py", f"NS_TAG = {tag!r}\n")
        _write_file(
            pdir / "tb" / "bench.py",
            f"""from shared_helper import TAG
from ns_pkg.leaf import NS_TAG
from rtljet import Bench

def build_bench():
    assert NS_TAG == TAG
    return Bench(sources=[{str(sv_f)!r}], top=TAG)
""",
        )
        tb = _load_bench_from_entry(pdir / "tb" / "bench.py", project_dir=pdir, profile=ProjectProfile(name="default"))
        assert tb.top == tag
        assert "shared_helper" not in sys.modules
        assert "ns_pkg" not in sys.modules


# --- Finding #14: discover_readmem_deps comma-params, ifdef, cross-module, strict empty ---
def test_discover_readmem_deps_hardening(tmp_path: Path) -> None:
    hex_a = _write_file(tmp_path / "a.hex", "01\n02\n")
    hex_b = _write_file(tmp_path / "b.hex", "03\n04\n")

    # 1. Comma-separated parameter declaration (including parenthesized expressions like $clog2)
    sv_comma = _write_file(
        tmp_path / "comma.sv",
        """module comma #(parameter int W = $clog2(16), FILE = "a.hex")();
  logic [7:0] mem [0:1];
  initial $readmemh(FILE, mem);
endmodule
""",
    )
    assert discover_readmem_deps([sv_comma], cwd=tmp_path, strict=True) == [hex_a.resolve()]

    # 2. Inactive `ifdef branch with missing file must not fail, and `include macro enables branch
    _write_file(tmp_path / "z_cfg.svh", "`define ENABLE_ROM 1\n")
    sv_ifdef = _write_file(
        tmp_path / "a_ifdef.sv",
        """`include "z_cfg.svh"
module ifdef_m();
  logic [7:0] mem [0:1];
`ifdef MISSING_BRANCH
  initial $readmemh("does_not_exist.hex", mem);
`elsif ENABLE_ROM
  initial $readmemh("a.hex", mem);
`endif
endmodule
""",
    )
    assert discover_readmem_deps([sv_ifdef], cwd=tmp_path, strict=True) == [hex_a.resolve()]

    # 3. Cross-module parameter shadowing and unrelated named string args stay isolated
    sv_multi = _write_file(
        tmp_path / "multi.sv",
        """module m1 #(parameter FILE = "a.hex")();
  logic [7:0] mem [0:1];
  initial $readmemh(FILE, mem);
endmodule
module m2 #(parameter FILE = "b.hex")();
  logic [7:0] mem [0:1];
  initial $readmemh(FILE, mem);
endmodule
""",
    )
    assert discover_readmem_deps([sv_multi], cwd=tmp_path, strict=True) == sorted(
        [hex_a.resolve(), hex_b.resolve()]
    )

    sv_named_noise = _write_file(
        tmp_path / "named_noise.sv",
        """module child #(parameter LABEL = "a.hex")();
  logic [7:0] mem [0:1];
  initial $readmemh(UNDECLARED_PARAM, mem);
endmodule
module top_n();
  child #(.LABEL("a.hex")) u0();
endmodule
""",
    )
    with pytest.raises(ValueError, match="RTLJ_READMEM_PROVENANCE_UNRESOLVED"):
        discover_readmem_deps([sv_named_noise], cwd=tmp_path, strict=True, top="top_n")

    # 3b. Hierarchical parameter forwarding: top -> wrap(.FILE("b.hex")) -> child(.FILE(FILE))
    hex_c = _write_file(tmp_path / "c.hex", "05\n06\n")
    sv_fwd = _write_file(
        tmp_path / "fwd.sv",
        """module child #(parameter FILE = "a.hex")();
  logic [7:0] mem [0:1];
  initial $readmemh(FILE, mem);
endmodule
module wrap #(parameter FILE = "c.hex")();
  child #(.FILE(FILE)) u0();
endmodule
module top_f();
  wrap #(.FILE("b.hex")) w0();
endmodule
""",
    )
    assert discover_readmem_deps([sv_fwd], cwd=tmp_path, strict=True, top="top_f") == sorted(
        [hex_a.resolve(), hex_b.resolve(), hex_c.resolve()]
    )

    # 4. strict=True must fail-closed when an active $readmem* bare identifier is unresolved
    sv_unres = _write_file(
        tmp_path / "unres.sv",
        """module unres();
  logic [7:0] mem [0:1];
  initial $readmemh(UNKNOWN_FILE_PARAM, mem);
endmodule
""",
    )
    with pytest.raises(ValueError, match="RTLJ_READMEM_PROVENANCE_UNRESOLVED"):
        discover_readmem_deps([sv_unres], cwd=tmp_path, strict=True)


# --- Finding #15: mid_reset_prob > 0 with stateful RefModel & fixed/ordered compares ---
@pytest.mark.skipif(find_verilator() is None, reason="verilator required")
def test_mid_reset_prob_with_stateful_refmodel_and_fixed_compare(tmp_path: Path) -> None:
    sv = _write_file(
        tmp_path / "acc.sv",
        """module acc(input logic clk, input logic rst, input logic [7:0] x, output logic [7:0] y);
  always_ff @(posedge clk) begin
    if (rst) y <= 8'd0;
    else y <= y + x;
  end
endmodule
""",
    )

    class AccState(State):
        acc: u8 = 0

    @ref_model
    def acc_ref(st: AccState, x: u8) -> u8:
        prev = st.acc
        st.acc = u8(st.acc + x)
        return prev

    tb = Bench(sources=[sv], top="acc", reset_cycles=2, mid_reset_prob=0.25)
    tb.compare(acc_ref, inputs={"x": "x"}, outputs="y", align="same_cycle")
    cpu_res = tb.run(instances=8, cycles=40, seed=7, backend="cpu", out_dir=tmp_path / "cpu")
    assert cpu_res.passed, cpu_res.first_fail

    if rtljet.detect_gpu() is not None:
        gpu_res = tb.run(instances=8, cycles=40, seed=7, backend="gpu", out_dir=tmp_path / "gpu")
        assert gpu_res.passed, gpu_res.first_fail


# --- Finding #16: First annotated assignment narrowing rejected across all 3 frontends ---
def test_first_annassign_narrowing_rejected_all_three_frontends() -> None:
    # 1. @ref_model
    with pytest.raises(ValueError, match="Implicit narrowing"):

        @ref_model
        def bad_ref(a: u32) -> u8:
            y: u8 = a
            return y

    # 2. @bfm
    class _EmptySt(State):
        dummy: u8 = 0

    with pytest.raises(ValueError, match="Implicit narrowing"):

        @bfm
        class BadBfm:
            state: _EmptySt
            drive_ports = {"a": u32}
            observe_ports = {"y": u8}

            def drive(self, st, out):
                out.a = u32(1)

            def step(self, st, bus):
                v: u8 = bus.a
                _ = v

    # 3. @sequencer
    with pytest.raises(ValueError, match="Implicit narrowing"):

        @sequencer(drive_ports={"a": u32}, observe_ports={"y": u8})
        async def bad_seq(bus):
            v: u8 = bus.a
            _ = v
            await tick(1)


# --- Finding #17: Bare .ptx/.cubin with fixed-SMEM globals rejected ---
def test_bare_ptx_and_cubin_with_fixed_smem_rejected(tmp_path: Path) -> None:
    ptx = _write_file(
        tmp_path / "m.word.ptx",
        """.version 8.0
.target sm_89
.shared .align 4
.b8 sh_mem_0[1024];
.visible .entry rtljet_sim_batch(.param .u64 p0, .param .u32 p1, .param .u32 p2, .param .u32 p3) {
  ret;
}
""",
    )
    with pytest.raises(ValueError, match="fixed-block-size shared memory"):
        _resolve_kernel_spec(ptx)

    cubin = _write_file(tmp_path / "m.word.cubin", "fake_cubin")
    with pytest.raises(ValueError, match="fixed-block-size shared memory"):
        _resolve_kernel_spec(cubin)


# --- Finding #18: CPU CompiledBench validates $readmem* provenance and CWD ---
@pytest.mark.skipif(find_verilator() is None, reason="verilator required")
def test_cpu_compiled_bench_readmem_provenance_and_cwd(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "work"
    other = tmp_path / "other"
    work.mkdir()
    other.mkdir()
    hex_p = _write_file(work / "rom.hex", "AA\nBB\n")
    sv = _write_file(
        work / "rom_dut.sv",
        """module rom_dut(input logic clk, input logic rst, input logic addr, output logic [7:0] y);
  logic [7:0] mem [0:1];
  initial $readmemh("rom.hex", mem);
  always_ff @(posedge clk) begin
    if (rst) y <= 8'd0;
    else y <= mem[addr];
  end
endmodule
""",
    )
    monkeypatch.chdir(work)
    tb = Bench(sources=[sv], top="rom_dut", reset_cycles=1)
    compiled = tb.compile(backend="cpu", out_dir=tmp_path / "out")

    # Running after chdir to another directory still succeeds using recorded compile_cwd
    monkeypatch.chdir(other)
    res = compiled.run(instances=2, cycles=4, seed=1)
    assert res.passed

    # Modifying rom.hex after compile must fail closed before execution
    hex_p.write_text("CC\nDD\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_READMEM_PROVENANCE_MISMATCH"):
        compiled.run(instances=2, cycles=4, seed=1)
