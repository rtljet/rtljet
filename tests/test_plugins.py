"""Tests for `rtljet.plugins`, `Bench.compile()` / `CompiledBench`, `runtime_params`, and `record_metric`."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import pytest

import rtljet
from rtljet.frontend.yosys import find_yosys
from rtljet.plugins import (
    BasePlugin,
    PluginContext,
    load_plugins_from_names,
    resolve_plugins,
)
from rtljet.project import ProjectError, _parse_toml_fallback, load_project_config
from rtljet.repro import make_cpu_actor_predicate, minimize_tape
from rtljet.runtime.cuda import CudaContext
from rtljet.toolchain import find_tool, find_verilator
from rtljet.verify import (
    Array,
    Bench,
    CudaScratchPool,
    InspectBlockedError,
    State,
    bfm,
    check_eq,
    i32,
    record_metric,
    seq_helper,
    sequencer,
    tick,
    u1,
    u8,
    u32,
)

HAS_GPU_STACK = bool(find_yosys() and find_tool("opt") and find_tool("llc") and rtljet.detect_gpu())
HAS_CPU_STACK = bool(find_yosys() and find_verilator() and find_tool("g++"))

ECHO_SV = """
module plug_echo (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    input  logic [7:0] in_data,
    output logic       out_valid,
    output logic [7:0] out_data
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_data  <= 8'h00;
        end else begin
            out_valid <= in_valid;
            out_data  <= in_data;
        end
    end
endmodule
"""

LATCH_SV = """
module bad_latch (
    input  logic en,
    input  logic d,
    output logic q
);
    always_latch begin
        if (en) q = d;
    end
endmodule
"""


# =============================================================================
# 1. Plugin Protocol, Ordering, Validation & Pre-Filter CPU Guard
# =============================================================================


def test_plugin_resolution_ordering_and_validation() -> None:
    class _P(BasePlugin):
        def __init__(self, name: str, enforce: str = "normal", apply: str = "both") -> None:
            self.name = name
            self.enforce = enforce  # type: ignore[assignment]
            self.apply = apply  # type: ignore[assignment]

    p_post = _P("p.post", enforce="post")
    p_norm1 = _P("p.norm1", enforce="normal")
    p_pre = _P("p.pre", enforce="pre")
    p_norm2 = _P("p.norm2", enforce="normal", apply="gpu")
    p_cpu = _P("p.cpu", enforce="pre", apply="cpu")

    gpu_order = resolve_plugins([p_post, p_norm1, p_pre, p_norm2, p_cpu], backend="gpu")
    assert [p.name for p in gpu_order] == ["p.pre", "p.norm1", "p.norm2", "p.post"]

    cpu_order = resolve_plugins([p_post, p_norm1, p_pre, p_norm2, p_cpu], backend="cpu")
    assert [p.name for p in cpu_order] == ["p.pre", "p.cpu", "p.norm1", "p.post"]

    # Duplicate plugin name rejected
    with pytest.raises(ValueError, match="RTLJ_PLUGIN_DUPLICATE"):
        resolve_plugins([_P("dup"), _P("dup")], backend="gpu")

    # Invalid enforce / apply / name rejected
    with pytest.raises(ValueError, match="RTLJ_PLUGIN_INVALID"):
        resolve_plugins([_P("bad", enforce="middle")], backend="gpu")
    with pytest.raises(ValueError, match="RTLJ_PLUGIN_INVALID"):
        resolve_plugins([_P("bad", apply="tpu")], backend="gpu")
    with pytest.raises(ValueError, match="RTLJ_PLUGIN_INVALID"):
        resolve_plugins([_P("")], backend="gpu")


def test_transform_netlist_requires_apply_gpu_and_fails_fast_before_cpu_filter() -> None:
    class _BadNetlistBoth(BasePlugin):
        name = "bad.nl"
        apply = "both"

        def transform_netlist(self, netlist: Any, ctx: PluginContext) -> Any:
            return netlist

    with pytest.raises(ValueError, match="RTLJ_PLUGIN_INVALID"):
        resolve_plugins([_BadNetlistBoth()], backend="gpu")

    class _GoodNetlistGpu(BasePlugin):
        name = "good.nl"
        apply = "gpu"

        def transform_netlist(self, netlist: Any, ctx: PluginContext) -> Any:
            return netlist

    # Passes on GPU
    assert [p.name for p in resolve_plugins([_GoodNetlistGpu()], backend="gpu")] == ["good.nl"]
    # Fails fast BEFORE apply filtering on CPU (never silently skipped!)
    with pytest.raises(ValueError, match="RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED"):
        resolve_plugins([_GoodNetlistGpu()], backend="cpu")


def test_plugin_factory_loading_and_toml_schema_and_py310_quoted_section(tmp_path: Path) -> None:
    class _DemoPlug(BasePlugin):
        def __init__(self, cfg: dict[str, Any]) -> None:
            self.name = "domain.demo"
            self.cfg = cfg

    # Explicit factory registry tests
    loaded = load_plugins_from_names(
        ["domain.demo"],
        {"domain.demo": {"threshold": 7}},
        registry={"domain.demo": lambda cfg: _DemoPlug(dict(cfg))},
    )
    assert len(loaded) == 1 and loaded[0].cfg == {"threshold": 7}

    with pytest.raises(ValueError, match="RTLJ_PLUGIN_NOT_FOUND"):
        load_plugins_from_names(["missing"], {}, registry={})

    with pytest.raises(ValueError, match="RTLJ_PLUGIN_LOAD_FAILED"):
        load_plugins_from_names(["boom"], {}, registry={"boom": lambda _c: 1 / 0})

    # Non-RTLJetPlugin factory returns (primitive or partial object missing hooks) -> RTLJ_PLUGIN_LOAD_FAILED
    class _PartialPlugin:
        name = "partial.plug"
        enforce = "normal"
        apply = "both"

        def fingerprint(self) -> str:
            return "partial:v1"

    for bad_ret in (None, 123, _PartialPlugin()):
        with pytest.raises(ValueError, match="RTLJ_PLUGIN_LOAD_FAILED"):
            load_plugins_from_names(["bad"], {}, registry={"bad": lambda _c, r=bad_ret: r})

    # Python 3.10 fallback TOML parser handles quoted dotted plugin table headers without splitting inside quotes
    toml_txt = (
        'schema_version = 1\n'
        '[project]\n'
        'name = "plug_proj"\n'
        'entry = "tb/bench.py"\n'
        'plugins = ["domain.demo"]\n\n'
        '[plugins."domain.demo"]\n'
        'threshold = 7\n'
        'enabled = true\n'
    )
    parsed_fb = _parse_toml_fallback(toml_txt)
    assert "domain.demo" in parsed_fb["plugins"]
    assert parsed_fb["plugins"]["domain.demo"] == {"threshold": 7, "enabled": True}

    proj = tmp_path / "p_good"
    proj.mkdir()
    (proj / "rtljet.toml").write_text(toml_txt, encoding="utf-8")
    cfg = load_project_config(proj)
    assert cfg.plugins == ("domain.demo",)
    assert cfg.plugin_configs["domain.demo"] == {"threshold": 7, "enabled": True}

    # Raw-RTL project declaring plugins (even empty []) must fail with RTLJ_PROJECT_CONFIG_INVALID
    proj_raw = tmp_path / "p_raw"
    proj_raw.mkdir()
    (proj_raw / "rtljet.toml").write_text(
        '[project]\nname = "r"\ntop = "dut"\nplugins = ["domain.demo"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_CONFIG_INVALID"):
        load_project_config(proj_raw)

    proj_raw_empty = tmp_path / "p_raw_empty"
    proj_raw_empty.mkdir()
    (proj_raw_empty / "rtljet.toml").write_text(
        '[project]\nname = "r"\ntop = "dut"\nplugins = []\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_CONFIG_INVALID"):
        load_project_config(proj_raw_empty)

    # Bench project declaring [project].plugins as bare string instead of array must fail
    proj_str_plug = tmp_path / "p_str_plug"
    proj_str_plug.mkdir()
    (proj_str_plug / "rtljet.toml").write_text(
        '[project]\nname = "s"\nentry = "tb/bench.py"\nplugins = "domain.demo"\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_CONFIG_INVALID"):
        load_project_config(proj_str_plug)

    # Undeclared plugin config table under [plugins] rejected
    proj_undecl = tmp_path / "p_undecl"
    proj_undecl.mkdir()
    (proj_undecl / "rtljet.toml").write_text(
        '[project]\nname = "u"\nentry = "tb/bench.py"\nplugins = ["a"]\n[plugins.b]\nx = 1\n',
        encoding="utf-8",
    )
    with pytest.raises(ProjectError, match="RTLJ_PROJECT_CONFIG_INVALID"):
        load_project_config(proj_undecl)


# =============================================================================
# 2. DSL Validation: runtime_params, Backward-Compat Zero-Param Naming & record_metric
# =============================================================================


def test_runtime_params_and_record_metric_dsl_validation() -> None:
    class _St(State):
        v: u32 = 0

    # Zero-parameter Actor MAY still name its RNG arg `params` (backward compat M3)
    @bfm
    class _ZeroParamNamedParams:
        state: _St
        drive_ports = {"d": (u8, 0)}
        observe_ports = {"q": u8}

        def drive(self, st: _St, out) -> None:
            out.d = u8(st.v)

        def step(self, st: _St, bus, params) -> None:
            st.v = params.u32()

    assert _ZeroParamNamedParams.meta.runtime_param_count == 0
    assert "define i32 @_ZeroParamNamedParams_step(ptr %ctx, ptr %dut_in, ptr %dut_out)" in _ZeroParamNamedParams.resolve_ir("gpu")

    # Missing trailing `params` when runtime_params > 0 -> RTLJ_PARAM_INVALID_DECL
    with pytest.raises(ValueError, match="RTLJ_PARAM_INVALID_DECL"):

        @bfm
        class _MissingParamsArg:
            state: _St
            runtime_params = 4
            drive_ports = {"d": (u8, 0)}
            observe_ports = {"q": u8}

            def drive(self, st: _St, out) -> None:
                out.d = u8(st.v)

            def step(self, st: _St, bus, rng) -> None:
                st.v = rng.u32()

    # Writing to params[0] -> RTLJ_PARAM_READONLY
    with pytest.raises(ValueError, match="RTLJ_PARAM_READONLY"):

        @bfm
        class _WriteParams:
            state: _St
            runtime_params = 2
            drive_ports = {"d": (u8, 0)}
            observe_ports = {"q": u8}

            def drive(self, st: _St, out) -> None:
                out.d = u8(st.v)

            def step(self, st: _St, bus, params) -> None:
                params[0] = u32(1)

    # Constant OOB index -> RTLJ_PARAM_INDEX_OOB
    with pytest.raises(ValueError, match="RTLJ_PARAM_INDEX_OOB"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8}, runtime_params=2)
        async def _SeqParamOob(bus, params) -> None:
            bus.d = u8(params[2])
            await tick(1)

    # record_metric invalid name / signed delta rejected
    with pytest.raises(ValueError, match="RTLJ_METRIC_INVALID"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
        async def _BadMetName(bus) -> None:
            record_metric("")
            await tick(1)

    with pytest.raises(ValueError, match="RTLJ_TYPE_MIXED_SIGN"):

        @sequencer(drive_ports={"d": (u8, 0)}, observe_ports={"q": u8})
        async def _BadMetSigned(bus) -> None:
            s: i32 = i32(-1)
            record_metric("bad", s)
            await tick(1)


# =============================================================================
# 3. End-to-End GPU & CPU 0-Diff: runtime_params + record_metric + Plugins + Repro
# =============================================================================


class _ParamSplitState(State):
    hist: Array[u32, 16] = 0
    in_valid: u1 = 0
    in_data: u8 = 0
    step_cnt: u32 = 0


@bfm
class _ParamMetricBfm:
    """5-arg Split-Array + runtime_params + record_metric BFM."""

    state: _ParamSplitState
    runtime_params = 8
    drive_ports = {"in_valid": (u1, 0), "in_data": (u8, 0)}
    observe_ports = {"out_valid": u1, "out_data": u8}

    def drive(self, st: _ParamSplitState, out) -> None:
        out.in_valid = st.in_valid
        out.in_data = st.in_data

    def step(self, st: _ParamSplitState, bus, rng, params) -> None:
        # Read both low and high parameter slots (params[0], params[7]) to prove full buffer allocation on repro!
        base_val: u32 = params[0]
        fail_trigger: u32 = params[7]
        idx: u32 = st.step_cnt & u32(15)
        st.hist[idx] = base_val + st.step_cnt
        if bus.out_valid:
            record_metric("rx_beats")
            record_metric("rx_sum", u32(bus.out_data))
            if fail_trigger != u32(0) and st.step_cnt >= u32(4):
                check_eq(bus.out_data, u8(0xFF), "param_triggered_fail")
        st.in_valid = u1(1)
        st.in_data = u8((base_val + (rng.u32() & u32(3))) & u32(0xFF))
        st.step_cnt = st.step_cnt + u32(1)


@seq_helper
async def _helper_emit_with_params(bus, params, slot_val: u32) -> None:
    bus.in_valid = u1(1)
    bus.in_data = u8((params[0] + slot_val) & u32(0xFF))
    await tick(1)
    record_metric("tx_total", u32(1))
    record_metric("tx_payload_sum", u32(bus.in_data))


@sequencer(
    drive_ports={"in_valid": (u1, 0), "in_data": (u8, 0)},
    observe_ports={"out_valid": u1, "out_data": u8},
    runtime_params=4,
)
async def _ParamMetricSeq(bus, params) -> None:
    # Two helper calls must share the SAME `tx_total` / `tx_payload_sum` metric slots (no `_inl<id>` suffix!)
    await _helper_emit_with_params(bus, params, u32(1))
    await _helper_emit_with_params(bus, params, u32(2))
    bus.in_valid = u1(0)
    await tick(1)
    if params[3] != u32(0):
        check_eq(bus.out_data, u8(0xFE), "seq_param_fail")


def test_split_array_plus_runtime_params_5arg_abi_audit() -> None:
    std_ir = _ParamMetricBfm.resolve_ir("gpu")
    split_ir = _ParamMetricBfm.resolve_gpu_split_ir()
    assert split_ir is not None
    assert "define i32 @_ParamMetricBfm_step(ptr %ctx, ptr %dut_in, ptr %dut_out, ptr %rt_params)" in std_ir
    assert "define i32 @_ParamMetricBfm_step(ptr %ctx, ptr %dut_in, ptr %dut_out, ptr %arr_ctx, ptr %rt_params)" in split_ir
    assert _ParamMetricBfm.meta.metric_names == ("rx_beats", "rx_sum")
    assert _ParamMetricSeq.meta.metric_names == ("tx_total", "tx_payload_sum")


@pytest.mark.skipif(not (HAS_GPU_STACK and HAS_CPU_STACK), reason="Requires GPU + CPU stacks")
def test_runtime_params_record_metric_and_repro_gpu_cpu_zero_diff(tmp_path: Path) -> None:
    sv = tmp_path / "plug_echo.sv"
    sv.write_text(ECHO_SV, encoding="utf-8")
    ports = {"in_valid": "in_valid", "in_data": "in_data", "out_valid": "out_valid", "out_data": "out_data"}

    # 1. Single compile -> multi-point runtime_params sweep on GPU (with CudaScratchPool) vs CPU 0-Diff
    tb = Bench(sources=[sv], top="plug_echo", reset_cycles=2)
    tb.attach(_ParamMetricBfm, name="pbfm", ports=ports)

    cb_gpu = tb.compile(backend="gpu", out_dir=tmp_path / "g_build")
    cb_cpu = tb.compile(backend="cpu", out_dir=tmp_path / "c_build")

    # Spawn picklability check (M7)
    cb_gpu_rt = pickle.loads(pickle.dumps(cb_gpu))
    cb_cpu_rt = pickle.loads(pickle.dumps(cb_cpu))

    # Mismatch runtime_params length -> RTLJ_PARAM_LEN_MISMATCH
    with pytest.raises(ValueError, match="RTLJ_PARAM_LEN_MISMATCH"):
        cb_gpu_rt.run(instances=4, cycles=8, runtime_params={"pbfm": [1, 2]})

    with CudaContext(device_id=0) as ctx:
        pool = CudaScratchPool(ctx)
        try:
            for base_v in (0x10, 0x40):
                rp = {"pbfm": [base_v, 0, 0, 0, 0, 0, 0, 0]}
                rg = cb_gpu_rt.run(
                    instances=8,
                    cycles=16,
                    seed=7,
                    runtime_params=rp,
                    cuda_ctx=ctx,
                    scratch_pool=pool,
                    return_sigs=True,
                )
                rc = cb_cpu_rt.run(
                    instances=8,
                    cycles=16,
                    seed=7,
                    runtime_params=rp,
                    return_sigs=True,
                )
                assert rg.passed and rc.passed
                assert rg.output_sigs == rc.output_sigs
                assert rg.actor_metrics == rc.actor_metrics
                assert rg.actor_metrics["pbfm"]["rx_beats"] > 0
                assert rg.actor_metrics["pbfm"]["rx_sum"] > 0
        finally:
            pool.close()

    # 2. Non-zero params[7]=1 triggers failure -> GPU repro() & public CompiledBench CPU repro() & minimize_tape()!
    fail_rp = {"pbfm": [0x20, 0, 0, 0, 0, 0, 0, 1]}
    rg_fail = cb_gpu_rt.run(instances=4, cycles=16, seed=11, runtime_params=fail_rp)
    rc_fail = cb_cpu_rt.run(instances=4, cycles=16, seed=11, runtime_params=fail_rp)
    assert cb_cpu_rt.cpu_exe_path is not None and cb_cpu_rt.cpu_exe_path.is_file()
    assert not rg_fail.passed and not rc_fail.passed
    assert rg_fail.first_fail is not None and rc_fail.first_fail is not None
    assert rg_fail.first_fail.fail_cycle == rc_fail.first_fail.fail_cycle
    assert rg_fail.first_fail.runtime_params == (0x20, 0, 0, 0, 0, 0, 0, 1)

    # Verify both manifests include metric_layout with actor_metric_offsets
    gm = json.loads(cb_gpu_rt.manifest_path.read_text(encoding="utf-8"))
    cm = json.loads(cb_cpu_rt.manifest_path.read_text(encoding="utf-8"))
    assert "metric_layout" in gm and "metric_layout" in cm
    assert gm["metric_layout"]["actor_metric_offsets"] == cm["metric_layout"]["actor_metric_offsets"]
    assert len(gm["metric_layout"]["actor_metric_offsets"]) == 2

    gpu_repro = rg_fail.repro(waveform_out=tmp_path / "gpu_fail.vcd", tape_out=tmp_path / "gpu_fail.tape")
    assert gpu_repro.parity_ok and gpu_repro.waveform_path.is_file()

    cpu_repro = rc_fail.repro(waveform_out=tmp_path / "cpu_fail.vcd", tape_out=tmp_path / "cpu_fail.tape")
    assert cpu_repro.parity_ok and cpu_repro.waveform_path.is_file()

    # Public CompiledBench CPU witness replay (no _orig_bench!)
    tb_wit = Bench(sources=[sv], top="plug_echo", reset_cycles=2)
    tb_wit.attach(_ParamMetricBfm, name="pbfm", ports=ports)
    tb_wit.cover("ov", "out_valid", bins={"hi": 1})
    cb_cpu_wit = tb_wit.compile(backend="cpu", out_dir=tmp_path / "cpu_wit")
    rw = cb_cpu_wit.run(instances=4, cycles=12, seed=7, runtime_params={"pbfm": [0x10, 0, 0, 0, 0, 0, 0, 0]})
    assert rw.passed and "ov" in rw.witnesses and "hi" in rw.witnesses["ov"]
    wit_repro = rw.witnesses["ov"]["hi"].repro(waveform_out=tmp_path / "cpu_wit.vcd")
    assert wit_repro.parity_ok and wit_repro.waveform_path.is_file()

    pred = make_cpu_actor_predicate(
        tb,
        out_dir=tmp_path / "min_cpu",
        checker_id=rg_fail.first_fail.checker_id,
        subcode=rg_fail.first_fail.subcode,
        vir=rg_fail.first_fail._vir,
        runtime_params=rg_fail.first_fail.runtime_params,
    )
    min_res = minimize_tape(
        gpu_repro.tape_path,
        pred,
        out_tape=tmp_path / "min.tape",
        minimize_ports=False,
        minimize_bits=False,
    )
    assert min_res.minimized_cycles <= min_res.original_cycles

    # 3. @sequencer + @seq_helper shared metric slots + runtime_params GPU/CPU 0-Diff
    tb_seq = Bench(sources=[sv], top="plug_echo", reset_cycles=2, stop_on_all_done=True)
    tb_seq.attach(_ParamMetricSeq, name="pseq", ports=ports)
    seq_rp = {"pseq": [0x30, 0, 0, 0]}
    rs_g = tb_seq.run(instances=8, cycles=12, seed=5, backend="gpu", out_dir=tmp_path / "seq_g", runtime_params=seq_rp)
    rs_c = tb_seq.run(instances=8, cycles=12, seed=5, backend="cpu", out_dir=tmp_path / "seq_c", runtime_params=seq_rp)
    assert rs_g.passed and rs_c.passed
    assert rs_g.actor_metrics == rs_c.actor_metrics
    assert rs_g.actor_metrics["pseq"]["tx_total"] == 16  # 8 instances * 2 helper calls
    assert rs_g.actor_metrics["pseq"]["tx_payload_sum"] == 8 * (0x31 + 0x32)


@pytest.mark.skipif(not (HAS_GPU_STACK and HAS_CPU_STACK), reason="Requires GPU + CPU stacks")
def test_plugin_lifecycle_reentrancy_manifest_isolation_and_inspect_blocked(tmp_path: Path) -> None:
    sv = tmp_path / "plug_echo.sv"
    sv.write_text(ECHO_SV, encoding="utf-8")
    ports = {"in_valid": "in_valid", "in_data": "in_data", "out_valid": "out_valid", "out_data": "out_data"}

    events: list[str] = []

    class _AttachAndScorePlugin(BasePlugin):
        name = "test.attach_score"

        def __init__(self, ver: str = "v1") -> None:
            self._ver = ver

        def fingerprint(self) -> str:
            return f"{self.name}:{self._ver}"

        def on_bench_build(self, tb: Any, ctx: PluginContext) -> None:
            events.append(f"build:{ctx.backend}")
            tb.attach(_ParamMetricSeq, name="pseq", ports=ports)

        def transform_vir(self, vir: Any, ctx: PluginContext) -> Any:
            events.append(f"vir:{ctx.backend}")
            return vir

        def on_compiled(self, manifest_path: Path, ctx: PluginContext) -> None:
            events.append(f"compiled:{ctx.mode}")

        def on_run_result(self, result: Any, ctx: PluginContext) -> Any:
            events.append(f"result:{ctx.backend}:{ctx.mode}")
            return {"passed": result.passed, "tx": result.actor_metrics.get("pseq", {}).get("tx_total", 0)}

    # 1. Re-entrancy safety: calling compile() twice on same Bench never duplicates attached Actor!
    p1 = _AttachAndScorePlugin("v1")
    tb = Bench(sources=[sv], top="plug_echo", reset_cycles=2, plugins=[p1])
    cb1 = tb.compile(backend="gpu", out_dir=tmp_path / "p_v1")
    cb2 = tb.compile(backend="gpu", out_dir=tmp_path / "p_v1")
    assert len(tb._actors) == 0  # Original Bench untouched
    assert cb1.manifest_path == cb2.manifest_path
    assert cb1.artifact_hash == cb2.artifact_hash

    # Manifest fingerprint isolation + artifact_hash == sha256(ptx_bytes)[:16]
    m1 = json.loads(cb1.manifest_path.read_text(encoding="utf-8"))
    assert m1["plugins"] == [{"name": "test.attach_score", "fingerprint": "test.attach_score:v1"}]
    assert cb1.ptx_path is not None
    assert m1["artifact_hash"] == hashlib.sha256(cb1.ptx_path.read_bytes()).hexdigest()[:16]

    tb_v2 = Bench(sources=[sv], top="plug_echo", reset_cycles=2, plugins=[_AttachAndScorePlugin("v2")])
    cb_v2 = tb_v2.compile(backend="gpu", out_dir=tmp_path / "p_v1")
    assert cb_v2.manifest_path != cb1.manifest_path

    # 1b. transform_netlist (Tier 2) runs on GPU and fails fast on CPU before apply filtering
    nl_seen: list[str] = []

    class _ObserveNetlistPlugin(BasePlugin):
        name = "test.obs_nl"
        apply = "gpu"

        def transform_netlist(self, netlist: Any, ctx: PluginContext) -> Any:
            nl_seen.append(f"{ctx.mode}:{netlist.module_name}")
            return netlist

    tb_nl = Bench(sources=[sv], top="plug_echo", reset_cycles=2, plugins=[_ObserveNetlistPlugin()])
    tb_nl.compile(backend="gpu", out_dir=tmp_path / "nl_gpu")
    assert nl_seen and nl_seen[0].endswith(":plug_echo")
    with pytest.raises(ValueError, match="RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED"):
        tb_nl.compile(backend="cpu", out_dir=tmp_path / "nl_cpu")

    # 2. Bench.run() forwards plugins -> BenchResult.plugin_outputs populated on both GPU and CPU
    rg = tb.run(instances=4, cycles=10, seed=3, backend="gpu", out_dir=tmp_path / "run_g", runtime_params={"pseq": [5, 0, 0, 0]})
    rc = tb.run(instances=4, cycles=10, seed=3, backend="cpu", out_dir=tmp_path / "run_c", runtime_params={"pseq": [5, 0, 0, 0]})
    assert rg.plugin_outputs["test.attach_score"] == {"passed": True, "tx": 8}
    assert rc.plugin_outputs["test.attach_score"] == {"passed": True, "tx": 8}
    assert "result:cpu:word" in events

    # 2b. transform_vir updating reset_cycles propagates consistently to GPU manifest & tape capture
    from dataclasses import replace as _dc_replace

    class _BumpResetVirPlugin(BasePlugin):
        name = "test.bump_reset"

        def transform_vir(self, vir: Any, ctx: PluginContext) -> Any:
            return _dc_replace(vir, reset_cycles=5)

    tb_rst = Bench(sources=[sv], top="plug_echo", reset_cycles=2, plugins=[_BumpResetVirPlugin()])
    tb_rst.attach(_ParamMetricBfm, name="pbfm", ports=ports)
    cb_rst = tb_rst.compile(backend="gpu", out_dir=tmp_path / "rst_gpu")
    m_rst = json.loads(cb_rst.manifest_path.read_text(encoding="utf-8"))
    assert m_rst["reset_cycles"] == 5
    r_rst = cb_rst.run(instances=2, cycles=12, seed=9, runtime_params={"pbfm": [0x10, 0, 0, 0, 0, 0, 0, 1]})
    assert not r_rst.passed and r_rst.first_fail is not None
    rep_rst = r_rst.repro(waveform_out=tmp_path / "rst_fail.vcd")
    assert rep_rst.parity_ok and rep_rst.waveform_path.is_file()

    # 3. CPU trace_fmt mismatch fails fast on CompiledBench.run(waveform=...)
    cb_cpu_notrace = tb.compile(backend="cpu", out_dir=tmp_path / "cpu_nt")
    with pytest.raises(ValueError, match="trace_fmt"):
        cb_cpu_notrace.run(instances=2, cycles=8, waveform=tmp_path / "w.vcd", runtime_params={"pseq": [1, 0, 0, 0]})

    # 4. inspect_before_compile=True raises InspectBlockedError with `.report`
    bad_sv = tmp_path / "bad_latch.sv"
    bad_sv.write_text(LATCH_SV, encoding="utf-8")
    tb_bad = Bench(sources=[bad_sv], top="bad_latch")
    with pytest.raises(InspectBlockedError) as exc_info:
        tb_bad.compile(backend="gpu", out_dir=tmp_path / "bad_insp", inspect_before_compile=True)
    assert exc_info.value.report is not None
    assert not exc_info.value.report.simulatable
