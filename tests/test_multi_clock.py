"""R14: Rational & Integer Multi-Clock Functional Simulation tests (GPU vs Verilator 0-Diff)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rtljet import Bench
from rtljet import compile as rtljet_compile
from rtljet.cli import main as cli_main
from rtljet.compiler import compile_design
from rtljet.compiler.capabilities import BACKEND_CAPABILITIES, validate_backend_features
from rtljet.frontend.inspect import inspect_design
from rtljet.project import load_project_config, run_project
from rtljet.repro import diff_tape_rtl, export_gpu_tape, replay_tape_verilator, verify_parity
from rtljet.runtime.cuda import detect_gpu
from rtljet.toolchain import find_tool, find_verilator

_HAS_GPU_STACK = (
    detect_gpu() is not None
    and find_tool("yosys") is not None
    and find_tool("opt") is not None
    and find_tool("llc") is not None
)
_HAS_CPU_STACK = find_tool("yosys") is not None and find_verilator() is not None

_DIV_CLOCK_SV = """\
module div_clock_dut (
    input  logic       clk_fast,
    input  logic       clk_slow,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] din,
    output logic [7:0] fast_cnt,
    output logic [7:0] slow_cnt,
    output logic [7:0] mixed_out
);
    always_ff @(posedge clk_fast) begin
        if (!rst_n)
            fast_cnt <= 8'h00;
        else if (en)
            fast_cnt <= fast_cnt + din;
    end

    always_ff @(posedge clk_slow) begin
        if (!rst_n)
            slow_cnt <= 8'h00;
        else
            slow_cnt <= slow_cnt + fast_cnt + 8'h01;
    end

    assign mixed_out = fast_cnt ^ slow_cnt;
endmodule
"""

_ASYNC_RESET_SV = """\
module async_rst_mc_dut (
    input  logic       clk_fast,
    input  logic       clk_slow,
    input  logic       arst_n,
    input  logic       en,
    input  logic [7:0] din,
    output logic [7:0] q_fast,
    output logic [7:0] q_slow,
    output logic [7:0] q_slow_en
);
    always_ff @(posedge clk_fast or negedge arst_n) begin
        if (!arst_n)
            q_fast <= 8'hA5;
        else
            q_fast <= q_fast + din + 8'h01;
    end

    always_ff @(posedge clk_slow or negedge arst_n) begin
        if (!arst_n)
            q_slow <= 8'h3C;
        else
            q_slow <= q_slow ^ q_fast;
    end

    always_ff @(posedge clk_slow or negedge arst_n) begin
        if (!arst_n)
            q_slow_en <= 8'h5A;
        else if (en)
            q_slow_en <= q_slow_en + din;
    end
endmodule
"""

_DUAL_CLK_SYNC_MEM_SV = """\
module dual_clk_sync_mem #(
    parameter int DEPTH = 32,
    parameter int ABITS = 5
) (
    input  logic             wclk,
    input  logic             rclk,
    input  logic             rst_n,
    input  logic             we,
    input  logic [ABITS-1:0] waddr,
    input  logic [31:0]      wdata,
    input  logic             re,
    input  logic [ABITS-1:0] raddr,
    output logic [31:0]      rdata
);
    logic [31:0] mem [0:DEPTH-1];

    always_ff @(posedge wclk) begin
        if (we)
            mem[waddr] <= wdata;
    end

    always_ff @(posedge rclk) begin
        if (!rst_n)
            rdata <= 32'h0;
        else if (re)
            rdata <= mem[raddr];
    end
endmodule
"""

_DUAL_CLK_ASYNC_MEM_SV = """\
module dual_clk_async_mem #(
    parameter int DEPTH = 32,
    parameter int ABITS = 5
) (
    input  logic             wclk,
    input  logic             rclk,
    input  logic             rst_n,
    input  logic             we,
    input  logic [ABITS-1:0] waddr,
    input  logic [15:0]      wdata,
    input  logic [ABITS-1:0] raddr,
    output logic [15:0]      rdata_async,
    output logic [15:0]      rdata_reg
);
    logic [15:0] mem [0:DEPTH-1];

    always_ff @(posedge wclk) begin
        if (we)
            mem[waddr] <= wdata;
    end

    assign rdata_async = mem[raddr];

    always_ff @(posedge rclk) begin
        if (!rst_n)
            rdata_reg <= 16'h0;
        else
            rdata_reg <= rdata_async ^ 16'h1234;
    end
endmodule
"""

_SINGLE_CLK_SV = """\
module single_clk_ref (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] din,
    output logic [7:0] q
);
    always_ff @(posedge clk) begin
        if (!rst_n) q <= 8'h00;
        else q <= q + din;
    end
endmodule
"""


def test_multi_clock_capability_matrix_and_negative_validation(tmp_path: Path) -> None:
    assert BACKEND_CAPABILITIES["word"].multi_clock is True
    assert BACKEND_CAPABILITIES["bitsliced"].multi_clock is False
    assert BACKEND_CAPABILITIES["warp-kway"].multi_clock is False

    for bad_mode in ("bitsliced", "warp-kway"):
        with pytest.raises(ValueError, match="RTLJ_MULTI_CLOCK_UNSUPPORTED"):
            validate_backend_features(bad_mode, ("multi_clock",))

    dut = tmp_path / "div_clock_dut.sv"
    dut.write_text(_DIV_CLOCK_SV, encoding="utf-8")

    # 1. Inspect without clocks= reports blocked and mentions both --clock-div and --clock-alias
    rep_unconf = inspect_design([dut], top="div_clock_dut")
    assert not rep_unconf.simulatable
    assert any("--clock-div" in h and "--clock-alias" in h for h in rep_unconf.hints)

    # 2. Inspect with clocks= succeeds and recommends word mode
    rep_ok = inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": 1, "clk_slow": (4, 1)})
    assert rep_ok.simulatable, f"Issues: {rep_ok.issues}"
    assert rep_ok.recommended_mode == "word"
    assert rep_ok.clocks == {"clk_fast": [1, 0], "clk_slow": [4, 1]}
    assert "clocks=" in rep_ok.format_text()

    # 3. Invalid divider / phase
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": 0, "clk_slow": 2})
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": 1, "clk_slow": (4, 4)})
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": 1, "clk_slow": (4, -1)})
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": True, "clk_slow": 2})
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": 1, "clk_slow": 0x1_0000_0000})

    # 3b. Declared clock consumed as combinational/output data must be rejected by inspect
    clk_as_data = tmp_path / "clk_as_data_mc.sv"
    clk_as_data.write_text(
        "module clk_as_data_mc(\n"
        "  input logic clk_a, input logic clk_b, input logic d,\n"
        "  output logic qa, output logic qb, output logic leak\n"
        ");\n"
        "  always_ff @(posedge clk_a) qa <= d;\n"
        "  always_ff @(posedge clk_b) qb <= d;\n"
        "  assign leak = clk_b;\n"
        "endmodule\n",
        encoding="utf-8",
    )
    rep_leak = inspect_design([clk_as_data], top="clk_as_data_mc", clocks={"clk_a": 1, "clk_b": 2})
    assert not rep_leak.simulatable
    assert any("RTLJ_CLOCK_INVALID" in iss for iss in rep_leak.issues)

    # 4. Non-1-bit, output, or unknown clock port
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"din": 1, "clk_slow": 2})
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"fast_cnt": 1, "clk_slow": 2})
    with pytest.raises(ValueError, match="RTLJ_CLOCK_INVALID"):
        inspect_design([dut], top="div_clock_dut", clocks={"no_such_clk": 1, "clk_slow": 2})

    # 5. Undeclared clock domain
    rep_undecl = inspect_design([dut], top="div_clock_dut", clocks={"clk_fast": 1})
    assert not rep_undecl.simulatable
    assert any("RTLJ_CLOCK_UNDECLARED" in iss for iss in rep_undecl.issues)

    # 6. Overlap with reset_port
    rep_overlap = inspect_design(
        [dut], top="div_clock_dut", clocks={"clk_fast": 1, "clk_slow": 2}, reset_port="clk_slow"
    )
    assert not rep_overlap.simulatable
    assert any("RTLJ_CLOCK_INVALID" in iss for iss in rep_overlap.issues)

    # 7. Explicit rejection on bitsliced / warp-kway in compile_design and Bench
    for bad_mode in ("bitsliced", "warp-kway"):
        with pytest.raises(ValueError, match="RTLJ_MULTI_CLOCK_UNSUPPORTED"):
            compile_design(
                [dut],
                top="div_clock_dut",
                out_dir=tmp_path / f"bad_{bad_mode}",
                mode=bad_mode,
                clocks={"clk_fast": 1, "clk_slow": 2},
            )
        tb = Bench(
            sources=[dut],
            top="div_clock_dut",
            mode=bad_mode,
            clocks={"clk_fast": 1, "clk_slow": 2},
        )
        with pytest.raises(ValueError, match="RTLJ_MULTI_CLOCK_UNSUPPORTED"):
            tb._resolve_backend(tb.lower(), recommended_mode=bad_mode)


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_single_clock_ir_unchanged_when_clocks_none(tmp_path: Path) -> None:
    dut = tmp_path / "single_clk_ref.sv"
    dut.write_text(_SINGLE_CLK_SV, encoding="utf-8")
    art = compile_design([dut], top="single_clk_ref", out_dir=tmp_path / "build", mode="word")
    ir_text = art.llvm_ir.read_text(encoding="utf-8")
    assert "%clk_en_" not in ir_text
    assert "%clk_rem_" not in ir_text
    assert art.stats["clocks"] == {}
    rep = verify_parity(art.manifest, instances=16, cycles=64, seed=7)
    assert rep.passed


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
@pytest.mark.parametrize(
    "clocks_cfg",
    [
        {"clk_fast": 1, "clk_slow": 2},
        {"clk_fast": 1, "clk_slow": (4, 1)},
        {"clk_fast": 2, "clk_slow": 3},
        {"clk_fast": 3, "clk_slow": 2},
    ],
    ids=["int_1_2", "int_1_4_phase1", "rat_2_3", "rat_3_2"],
)
def test_multi_clock_integer_and_rational_gpu_verilator_zero_diff(
    tmp_path: Path, clocks_cfg: dict[str, int | tuple[int, int]]
) -> None:
    dut = tmp_path / "div_clock_dut.sv"
    dut.write_text(_DIV_CLOCK_SV, encoding="utf-8")

    sim = rtljet_compile(
        [dut],
        top="div_clock_dut",
        out_dir=tmp_path / "build",
        mode="auto",
        clocks=clocks_cfg,
        reset_cycles=4,
    )
    manifest = json.loads(sim.manifest_path.read_text(encoding="utf-8"))
    assert manifest["mode"] == "word"
    assert set(manifest["clocks"].keys()) == {"clk_fast", "clk_slow"}
    # Declared clocks must be excluded from StreamMatrix
    sm_names = {entry["name"] for entry in manifest["stream_matrix"]}
    assert "clk_fast" not in sm_names
    assert "clk_slow" not in sm_names

    rep = verify_parity(sim.manifest_path, instances=32, cycles=200, seed=42)
    assert rep.passed, f"Mismatches for clocks={clocks_cfg}: {rep.mismatches[:5]}"


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_multi_clock_async_reset_non_edge_ticks_zero_diff(tmp_path: Path) -> None:
    dut = tmp_path / "async_rst_mc_dut.sv"
    dut.write_text(_ASYNC_RESET_SV, encoding="utf-8")

    # clk_slow only ticks at cyc % 4 == 3, so initial reset_cycles=2 has NO clk_slow posedge!
    # Plus mid_reset_prob=0.15 fires async reset on non-edge ticks throughout simulation.
    art = compile_design(
        [dut],
        top="async_rst_mc_dut",
        out_dir=tmp_path / "build",
        mode="word",
        clocks={"clk_fast": 1, "clk_slow": (4, 3)},
        reset_port="arst_n",
        reset_active_low=True,
        reset_cycles=2,
        mid_reset_prob=0.15,
    )
    rep = verify_parity(art.manifest, instances=32, cycles=250, seed=99)
    assert rep.passed, f"Async reset non-edge mismatch: {rep.mismatches[:5]}"


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_multi_clock_mem_v2_smem_and_gmem_sync_and_async_read_zero_diff(tmp_path: Path) -> None:
    # 1. SMEM-resident sync read across 2:3 clock domains
    sync_sv = tmp_path / "dual_clk_sync_mem.sv"
    sync_sv.write_text(_DUAL_CLK_SYNC_MEM_SV, encoding="utf-8")
    art_smem = compile_design(
        [sync_sv],
        top="dual_clk_sync_mem",
        out_dir=tmp_path / "smem_sync",
        mode="word",
        params={"DEPTH": 32, "ABITS": 5},
        clocks={"wclk": 2, "rclk": 3},
        reset_cycles=6,
    )
    assert art_smem.stats["mem_cells"] == 1
    assert art_smem.stats["mem_placements"][0]["storage"] == "smem"
    rep_smem = verify_parity(art_smem.manifest, instances=16, cycles=180, seed=11)
    assert rep_smem.passed, f"SMEM sync mem mismatch: {rep_smem.mismatches[:5]}"

    # 2. GMEM-spilled sync read (2048 x 32-bit * 128 threads = 1 MiB >> 48 KiB SMEM) across 3:2 domains
    art_gmem = compile_design(
        [sync_sv],
        top="dual_clk_sync_mem",
        out_dir=tmp_path / "gmem_sync",
        mode="word",
        params={"DEPTH": 2048, "ABITS": 11},
        clocks={"wclk": 3, "rclk": (2, 1)},
        reset_cycles=6,
    )
    assert art_gmem.stats["mem_cells"] == 1
    assert art_gmem.stats["mem_placements"][0]["storage"] == "gmem"
    assert art_gmem.stats["gmem_mem_bytes_per_inst"] > 0
    rep_gmem = verify_parity(art_gmem.manifest, instances=16, cycles=180, seed=17)
    assert rep_gmem.passed, f"GMEM sync mem mismatch: {rep_gmem.mismatches[:5]}"

    # 3. Async read port (combinational) + write on wclk + output reg on rclk (128x16b = 2048b > 1024b Yosys threshold, fits SMEM)
    async_sv = tmp_path / "dual_clk_async_mem.sv"
    async_sv.write_text(_DUAL_CLK_ASYNC_MEM_SV, encoding="utf-8")
    art_async = compile_design(
        [async_sv],
        top="dual_clk_async_mem",
        out_dir=tmp_path / "smem_async",
        mode="word",
        params={"DEPTH": 128, "ABITS": 7},
        clocks={"wclk": 2, "rclk": (5, 2)},
        reset_cycles=6,
    )
    assert art_async.stats["mem_cells"] == 1
    rep_async = verify_parity(art_async.manifest, instances=16, cycles=180, seed=23)
    assert rep_async.passed, f"Async-read dual-clock mem mismatch: {rep_async.mismatches[:5]}"


@pytest.mark.skipif(not (_HAS_GPU_STACK and _HAS_CPU_STACK), reason="Requires GPU + Verilator stack")
def test_multi_clock_bench_gpu_cpu_zero_diff_tape_v2_vcd_and_diff(tmp_path: Path) -> None:
    dut_gold = tmp_path / "div_gold.sv"
    dut_gold.write_text(_DIV_CLOCK_SV, encoding="utf-8")
    dut_bug = tmp_path / "div_bug.sv"
    dut_bug.write_text(_DIV_CLOCK_SV.replace("fast_cnt ^ slow_cnt", "fast_cnt + slow_cnt"), encoding="utf-8")

    clocks_cfg = {"clk_fast": 2, "clk_slow": (3, 1)}

    def _make_bench(src: Path) -> Bench:
        tb = Bench(
            sources=[src],
            top="div_clock_dut",
            mode="auto",
            clocks=clocks_cfg,
            reset_port="rst_n",
            reset_active_low=True,
            reset_cycles=6,
        )
        tb.assert_always("mixed_xor", "mixed_out == (fast_cnt ^ slow_cnt)")
        tb.cover("slow_nonzero", "slow_cnt != 0")
        return tb

    tb_gpu = _make_bench(dut_gold)
    cb_gpu = tb_gpu.compile(backend="gpu", out_dir=tmp_path / "gpu_build")
    assert cb_gpu.chosen_mode == "word"
    assert cb_gpu.clocks == (("clk_fast", 2, 0), ("clk_slow", 3, 1))
    res_gpu = cb_gpu.run(instances=16, cycles=120, seed=77, return_sigs=True)
    assert res_gpu.passed, f"GPU bench failed: {res_gpu.first_fail}"

    tb_cpu = _make_bench(dut_gold)
    cb_cpu = tb_cpu.compile(backend="cpu", out_dir=tmp_path / "cpu_build")
    assert cb_cpu.clocks == (("clk_fast", 2, 0), ("clk_slow", 3, 1))
    res_cpu = cb_cpu.run(instances=16, cycles=120, seed=77, return_sigs=True)
    assert res_cpu.passed, f"CPU bench failed: {res_cpu.first_fail}"

    # Bit-exact GPU vs CPU 0-Diff across all instances + coverage
    assert res_gpu.output_sigs == res_cpu.output_sigs
    assert res_gpu.coverage == res_cpu.coverage

    # Export .tape v2 from GPU and replay on Verilator with VCD output
    tape_path = tmp_path / "mc.tape"
    vcd_path = tmp_path / "mc.vcd"
    hdr = export_gpu_tape(
        res_gpu.manifest_path,
        instance_id=3,
        seed=77,
        cycles=120,
        tape_out=tape_path,
    )
    assert hdr.clocks == (("clk_fast", 2, 0), ("clk_slow", 3, 1))
    vsig, out_wf = replay_tape_verilator(res_gpu.manifest_path, tape_path, waveform_out=vcd_path)
    assert vsig == hdr.gpu_sig == res_gpu.output_sigs[3]
    assert out_wf is not None and out_wf.is_file() and out_wf.stat().st_size > 0

    # Differential replay: gold vs gold == equivalent; gold vs bug == divergence detected
    diff_eq = diff_tape_rtl(tape_path, res_gpu.manifest_path, res_cpu.manifest_path)
    assert diff_eq.equivalent

    art_bug = compile_design(
        [dut_bug],
        top="div_clock_dut",
        out_dir=tmp_path / "bug_build",
        mode="word",
        clocks=clocks_cfg,
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=6,
    )
    diff_neq = diff_tape_rtl(tape_path, res_gpu.manifest_path, art_bug.manifest)
    assert not diff_neq.equivalent
    assert any(pm.name == "mixed_out" for pm in diff_neq.mismatched_ports)


@pytest.mark.skipif(not _HAS_GPU_STACK, reason="Requires GPU stack")
def test_multi_clock_cli_and_rtljet_toml(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dut = tmp_path / "div_clock_dut.sv"
    dut.write_text(_DIV_CLOCK_SV, encoding="utf-8")

    # CLI inspect with --clock-div
    rc = cli_main([
        "inspect",
        str(dut),
        "--top",
        "div_clock_dut",
        "--clock-div",
        "clk_fast=1",
        "--clock-div",
        "clk_slow=4:1",
        "--json",
    ])
    assert rc == 0
    rep_j = json.loads(capsys.readouterr().out)
    assert rep_j["simulatable"] is True
    assert rep_j["clocks"] == {"clk_fast": [1, 0], "clk_slow": [4, 1]}

    # CLI compile with --clock-div
    out_dir = tmp_path / "cli_compile"
    rc_c = cli_main([
        "compile",
        str(dut),
        "--top",
        "div_clock_dut",
        "-o",
        str(out_dir),
        "--clock-div",
        "clk_fast=2",
        "--clock-div",
        "clk_slow=3:1",
        "--json",
    ])
    assert rc_c == 0
    comp_j = json.loads(capsys.readouterr().out)
    assert comp_j["mode"] == "word"
    assert comp_j["stats"]["clocks"] == {"clk_fast": [2, 0], "clk_slow": [3, 1]}

    # rtljet.toml [project.clocks]
    proj_dir = tmp_path / "mc_proj"
    proj_dir.mkdir()
    shutil.copy2(dut, proj_dir / "div_clock_dut.sv")
    (proj_dir / "rtljet.toml").write_text(
        """\
[project]
name = "mc_demo"
top = "div_clock_dut"
sources = ["div_clock_dut.sv"]
reset_cycles = 4

[project.clocks]
clk_fast = 1
clk_slow = [4, 1]

[profiles.default]
backend = "gpu"
instances = 16
cycles = 64
seed = 5
out_dir = "build/default"
""",
        encoding="utf-8",
    )
    cfg = load_project_config(proj_dir)
    assert cfg.clocks == {"clk_fast": (1, 0), "clk_slow": (4, 1)}
    run_res = run_project(proj_dir, profile="default")
    assert run_res.passed

    # rtljet.toml [project.clocks] with a Bench entry ("tb/bench.py")
    bench_proj = tmp_path / "mc_bench_proj"
    (bench_proj / "tb").mkdir(parents=True)
    shutil.copy2(dut, bench_proj / "div_clock_dut.sv")
    (bench_proj / "tb" / "bench.py").write_text(
        """\
from pathlib import Path
from rtljet import Bench

ROOT = Path(__file__).resolve().parent.parent

def build_bench() -> Bench:
    tb = Bench(sources=[ROOT / "div_clock_dut.sv"], top="div_clock_dut", reset_cycles=4)
    tb.assert_always("mixed_xor", "mixed_out == (fast_cnt ^ slow_cnt)")
    return tb
""",
        encoding="utf-8",
    )
    (bench_proj / "rtljet.toml").write_text(
        """\
[project]
name = "mc_bench_demo"
entry = "tb/bench.py"

[project.clocks]
clk_fast = 1
clk_slow = [4, 1]

[profiles.default]
backend = "gpu"
instances = 16
cycles = 64
seed = 5
out_dir = "build/default"
""",
        encoding="utf-8",
    )
    bench_run_res = run_project(bench_proj, profile="default")
    assert bench_run_res.passed
