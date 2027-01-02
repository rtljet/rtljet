"""Python build-time verification frontend (`rtljet.verify.Bench`) lowering to VerificationIR."""

from __future__ import annotations

import ctypes
import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from rtljet.compiler.bitsliced import emit_bitsliced_ir
from rtljet.compiler.capabilities import (
    requested_features,
    supports_features,
    validate_backend_features,
)
from rtljet.compiler.nvptx import _resolve_nvptx_arch, compile_ir_to_ptx, compute_source_hashes
from rtljet.compiler.prng import StreamMatrix
from rtljet.compiler.stimulus import InputConstraint
from rtljet.compiler.warp_kway import emit_warp_kway_ir
from rtljet.compiler.word import emit_word_ir
from rtljet.frontend.filelist import (
    normalize_param_overrides,
    resolve_design_inputs,
    validate_top_identifier,
)
from rtljet.frontend.inspect import inspect_netlist
from rtljet.frontend.netlist import Netlist, load_yosys_json, normalize_clocks
from rtljet.frontend.yosys import SynthesisResult, synthesize_design, validate_frontend_name
from rtljet.plugins import PluginContext, implements_transform_netlist, resolve_plugins
from rtljet.repro.tape import (
    TapeReproResult,
    decode_fail_payload,
    export_gpu_tape,
    replay_tape_verilator,
    reproduce_from_tape,
)
from rtljet.repro.verilator import resolve_repro_overrides
from rtljet.runtime.cuda import (
    CudaContext,
    check_vram_budget,
    compute_gmem_wave_instances,
    detect_gpu,
)
from rtljet.runtime.runner import _validate_max_registers, parse_jit_stats, select_max_registers_for_l2
from rtljet.verify.actor import (
    DEFAULT_GPU_HARD_TOTAL_ACTOR_BYTES,
    DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES,
    ActorModel,
)
from rtljet.verify.bitsliced_adapter import BitslicedVerifyAdapter
from rtljet.verify.expr import Expr, parse_expr
from rtljet.verify.ir import (
    AssertionIR,
    AttachedActorIR,
    CompareIR,
    ConstDriverIR,
    CoverBinIR,
    CoverpointIR,
    CrossIR,
    MetricLayout,
    RandomBits,
    RandomWords,
    ReadyDriverIR,
    RefModel,
    StreamDriverIR,
    VerificationIR,
    pack_runtime_params,
)
from rtljet.verify.kernel import KernelRef
from rtljet.verify.line_coverage import (
    LineCoverageReport,
    LineProbe,
    build_line_coverage_report_from_bitmap,
    extract_line_probes,
)
from rtljet.verify.word_adapter import FAIL_HEADER_U32, WordVerifyAdapter

_FAIL_SUBCODES = {
    0: "mismatch",
    1: "ordered_queue_overflow",
    2: "ordered_queue_underflow",
    3: "min_latency_violation",
    4: "max_latency_violation_or_timeout",
    5: "vacuous_compare_zero_observations",
    6: "actor_oob",
    7: "actor_timeout",
    8: "actor_check",
    9: "actor_external_fault",
}



def _reduce_block_fail_recs(
    fail_host: Sequence[int],
    grid_x: int,
    record_stride: int,
) -> tuple[int, list[int] | None]:
    """Deterministically reduce per-block lock-free fail records to (total_failed, winner_record).

    Winner is min((uint64(fail_cycle) << 32) | uint64(instance_id)) across all blocks with valid_flag==1.
    """
    total_failed = 0
    best_key: int | None = None
    best_rec: list[int] | None = None
    for b in range(grid_x):
        base = b * record_stride
        if base + record_stride > len(fail_host):
            break
        blk_cnt = int(fail_host[base])
        total_failed += blk_cnt
        valid_flag = int(fail_host[base + 1])
        if valid_flag == 1:
            inst_id = int(fail_host[base + 2]) & 0xFFFFFFFF
            f_cyc = int(fail_host[base + 3]) & 0xFFFFFFFF
            key = (f_cyc << 32) | inst_id
            if best_key is None or key < best_key:
                best_key = key
                best_rec = [int(x) for x in fail_host[base : base + record_stride]]
    if best_rec is not None:
        best_rec[0] = total_failed
    return total_failed, best_rec


@dataclass(frozen=True)
class SeqHandle:
    name: str
    spec: RandomWords | RandomBits
    stream_id: int
    _bench: Bench | None = None


@dataclass(frozen=True)
class CoverHandle:
    name: str


class InspectBlockedError(ValueError):
    """Raised when `Bench.compile(..., inspect_before_compile=True)` detects a non-simulatable netlist."""

    def __init__(self, report: Any) -> None:
        self.report = report
        issues = list(getattr(report, "issues", ()))
        msg = "; ".join(str(x) for x in issues) if issues else "design is not simulatable"
        super().__init__(f"RTLJ_INSPECT_BLOCKED: {msg}")


class CudaScratchPool:
    """Grow-only reusable device scratch buffers owned by a persistent CudaContext."""

    def __init__(self, ctx: CudaContext) -> None:
        self._ctx = ctx
        self._bufs: dict[str, tuple[ctypes.c_uint64, int]] = {}

    def ensure_u32(self, key: str, count: int) -> ctypes.c_uint64:
        need = max(1, int(count))
        cur = self._bufs.get(key)
        if cur is not None and cur[1] >= need:
            return cur[0]
        if cur is not None:
            self._bufs.pop(key, None)
            if cur[0].value:
                self._ctx.free(cur[0])
        buf = self._ctx.alloc_u32(need)
        self._bufs[key] = (buf, need)
        return buf

    def ensure_u64(self, key: str, count: int) -> ctypes.c_uint64:
        need = max(1, int(count))
        cur = self._bufs.get(key)
        if cur is not None and cur[1] >= need:
            return cur[0]
        if cur is not None:
            self._bufs.pop(key, None)
            if cur[0].value:
                self._ctx.free(cur[0])
        buf = self._ctx.alloc_u64(need)
        self._bufs[key] = (buf, need)
        return buf

    def ensure_bytes(
        self,
        key: str,
        num_bytes: int,
        *,
        bytes_per_inst: int = 0,
        instances: int = 1,
        block_size: int = 128,
    ) -> ctypes.c_uint64:
        need = max(1, int(num_bytes))
        cur = self._bufs.get(key)
        if cur is not None and cur[1] >= need:
            return cur[0]
        existing_bytes = cur[1] if cur is not None else 0
        check_vram_budget(
            self._ctx,
            need,
            bytes_per_inst=bytes_per_inst or need,
            instances=instances,
            block_size=block_size,
            existing_bytes=existing_bytes,
        )
        if cur is not None:
            self._bufs.pop(key, None)
            if cur[0].value:
                self._ctx.free(cur[0])
        buf = self._ctx.alloc_bytes(need)
        self._bufs[key] = (buf, need)
        return buf

    def close(self) -> None:
        for buf, _ in list(self._bufs.values()):
            if buf.value:
                try:
                    self._ctx.free(buf)
                except Exception:
                    pass
        self._bufs.clear()


@dataclass(frozen=True)
class BenchFailRecord:
    artifact_hash: str
    instance_id: int
    seed: int
    fail_cycle: int
    checker_id: int
    checker_name: str
    subcode: int
    actual: int
    expected: int
    reason: str
    manifest_path: Path | None = None
    device_id: int = 0
    cycles: int | None = None
    backend: str = "gpu"
    checker_payload_spec: tuple[bool, bool, int] | None = None
    checker_kind: str = ""
    runtime_params: tuple[int, ...] = ()
    _vir: VerificationIR | None = field(default=None, repr=False, compare=False)
    _cpu_bench: Any = field(default=None, repr=False, compare=False)
    _cpu_out_dir: Path | None = field(default=None, repr=False, compare=False)

    def repro(
        self,
        waveform_out: str | Path = "fail.vcd",
        *,
        extra_cycles: int = 16,
        tape_out: str | Path | None = None,
        sources: Sequence[str | Path] = (),
        include_dirs: Sequence[str | Path] = (),
        lib_dirs: Sequence[str | Path] = (),
        lib_exts: Sequence[str] = (),
        filelists: Sequence[str | Path] = (),
        filelists_rel: Sequence[str | Path] = (),
        ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    ) -> TapeReproResult:
        """Export pin .tape (with replay self-check) and run Verilator waveform replay."""
        if self.backend == "cpu":
            from rtljet.verify.cpu_runner import reproduce_cpu_fail

            return reproduce_cpu_fail(
                self,
                waveform_out=waveform_out,
                tape_out=tape_out,
                sources=sources,
                include_dirs=include_dirs,
                lib_dirs=lib_dirs,
                lib_exts=lib_exts,
                filelists=filelists,
                filelists_rel=filelists_rel,
                ordered_filelists=ordered_filelists,
            )
        if self.manifest_path is None:
            raise ValueError("Cannot repro: manifest_path is not attached to this BenchFailRecord")
        return reproduce_from_tape(
            self.manifest_path,
            instance_id=self.instance_id,
            seed=self.seed,
            fail_cycle=self.fail_cycle,
            extra_cycles=extra_cycles,
            waveform_out=waveform_out,
            tape_out=tape_out,
            expected_fail={
                "artifact_hash": self.artifact_hash,
                "instance_id": self.instance_id,
                "fail_cycle": self.fail_cycle,
                "checker_id": self.checker_id,
                "subcode": self.subcode,
                "actual": self.actual,
                "expected": self.expected,
                "cycles": self.cycles,
            },
            sources=sources,
            include_dirs=include_dirs,
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            runtime_params=self.runtime_params if self.runtime_params else None,
            device_id=self.device_id,
        )


@dataclass(frozen=True)
class EffectivenessReport:
    """Verification effectiveness & assertion vacuity report."""

    assertions: dict[str, dict[str, int | bool]] = field(default_factory=dict)
    compares: dict[str, dict[str, int | bool]] = field(default_factory=dict)
    drivers: dict[str, dict[str, int]] = field(default_factory=dict)
    has_vacuous: bool = False
    red_flags: tuple[str, ...] = ()

    def format_report(self) -> str:
        lines = ["[rtljet effectiveness]"]
        for name, info in self.assertions.items():
            tag = " [RED: NEVER_ENABLED]" if info["never_enabled"] else " [OK]"
            lines.append(f"  assertion '{name}': enabled={info['enabled']}{tag}")
        for name, info in self.compares.items():
            tags = []
            if info["vacuous"]:
                tags.append("RED: VACUOUS_ZERO_COMPARED")
            if info["pending_leak"]:
                tags.append(f"RED: PENDING_STUCK={info['pending']}")
            tag_s = f" [{' | '.join(tags)}]" if tags else " [OK]"
            lines.append(
                f"  compare   '{name}': generated={info['generated']} accepted={info['accepted']} "
                f"compared={info['compared']} pending={info['pending']}{tag_s}"
            )
        for name, info in self.drivers.items():
            lines.append(f"  driver    '{name}': generated={info['generated']} accepted={info['accepted']}")

        for rf in self.red_flags:
            lines.append(f"  [RED] {rf}")
        return "\n".join(lines)


@dataclass(frozen=True)
class CoverageWitness:
    """Immutable ReproKey witness for deterministic min (cycle, instance_id) coverage bin hit."""

    cover_name: str
    bin_name: str
    bin_index: int
    cycle: int
    instance_id: int
    seed: int
    artifact_hash: str
    mode: str
    manifest_path: Path | None = None
    device_id: int = 0
    cycles: int | None = None
    backend: str = "gpu"
    runtime_params: tuple[int, ...] = ()
    _vir: VerificationIR | None = field(default=None, repr=False, compare=False)
    _cpu_bench: Any = field(default=None, repr=False, compare=False)
    _cpu_out_dir: Path | None = field(default=None, repr=False, compare=False)

    def to_repro_key(self) -> dict[str, Any]:
        return {
            "artifact_hash": self.artifact_hash,
            "mode": self.mode,
            "seed": self.seed,
            "instance_id": self.instance_id,
            "cycle": self.cycle,
            "cover_name": self.cover_name,
            "bin_name": self.bin_name,
            "bin_index": self.bin_index,
        }

    def repro(
        self,
        waveform_out: str | Path = "witness.vcd",
        *,
        extra_cycles: int = 8,
        tape_out: str | Path | None = None,
        sources: Sequence[str | Path] = (),
        include_dirs: Sequence[str | Path] = (),
        lib_dirs: Sequence[str | Path] = (),
        lib_exts: Sequence[str] = (),
        filelists: Sequence[str | Path] = (),
        filelists_rel: Sequence[str | Path] = (),
        ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    ) -> TapeReproResult:
        """Export verified .tape v2 for this witness hit and replay in Verilator to emit a waveform."""
        if self.backend == "cpu":
            from rtljet.verify.cpu_runner import reproduce_cpu_witness

            return reproduce_cpu_witness(
                self,
                waveform_out=waveform_out,
                extra_cycles=extra_cycles,
                tape_out=tape_out,
                sources=sources,
                include_dirs=include_dirs,
                lib_dirs=lib_dirs,
                lib_exts=lib_exts,
                filelists=filelists,
                filelists_rel=filelists_rel,
                ordered_filelists=ordered_filelists,
            )
        if self.manifest_path is None:
            raise ValueError("Cannot repro: manifest_path is not attached to this CoverageWitness")
        # Verify provenance BEFORE GPU tape export or Verilator replay while preserving dedicated witness verification!
        manifest_data = json.loads(Path(self.manifest_path).resolve().read_text(encoding="utf-8"))
        _, _, _, rtl_prov_ok = resolve_repro_overrides(
            manifest_data,
            sources=sources,
            include_dirs=include_dirs,
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            label="witness",
        )
        cycles = self.cycle + 1 + max(0, extra_cycles)
        wf_path = Path(waveform_out).resolve()
        tpath = Path(tape_out).resolve() if tape_out else wf_path.with_suffix(".tape")
        header = export_gpu_tape(
            self.manifest_path,
            instance_id=self.instance_id,
            seed=self.seed,
            cycles=cycles,
            tape_out=tpath,
            expected_fail=None,
            expected_cov_bin=self.bin_index,
            expected_cov_cycle=self.cycle,
            expected_artifact_hash=self.artifact_hash,
            runtime_params=self.runtime_params if self.runtime_params else None,
            device_id=self.device_id,
        )
        if header.mode != self.mode:
            raise RuntimeError(
                f"CoverageWitness mode mismatch: recorded {self.mode!r}, manifest has {header.mode!r}"
            )
        vsig, out_wf = replay_tape_verilator(
            self.manifest_path,
            tpath,
            waveform_out=wf_path,
            sources=sources,
            include_dirs=include_dirs,
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
        )
        return TapeReproResult(
            module=header.module,
            artifact_hash=header.artifact_hash,
            instance_id=self.instance_id,
            seed=self.seed,
            cycles=cycles,
            fail_cycle=self.cycle,
            tape_path=tpath,
            waveform_path=out_wf,
            gpu_sig=header.gpu_sig,
            verilator_sig=vsig,
            parity_ok=(header.gpu_sig == vsig),
            rtl_provenance_verified=rtl_prov_ok,
        )


@dataclass(frozen=True)
class BenchResult:
    module: str
    mode: str
    artifact_hash: str
    passed: bool
    total_instances: int
    total_cycles: int
    seed: int
    elapsed_ms: float
    failed_instances: int
    first_fail: BenchFailRecord | None
    coverage: dict[str, dict[str, int]]
    manifest_path: Path
    gpu_name: str
    jit_registers: int
    jit_spill_bytes: int
    valid_samples: bool = True
    prng_streams: dict[str, dict[str, int | str]] = field(default_factory=dict)
    effectiveness: EffectivenessReport | None = None
    witnesses: dict[str, dict[str, CoverageWitness]] = field(default_factory=dict)
    backend: str = "gpu"
    output_sigs: tuple[int, ...] | None = None
    ff_bits: int | None = None
    comb_cells: int | None = None
    actor_metrics: dict[str, dict[str, int]] = field(default_factory=dict)
    plugin_outputs: dict[str, Any] = field(default_factory=dict)
    runtime_params: dict[str, tuple[int, ...]] = field(default_factory=dict)
    line_coverage: LineCoverageReport | None = None
    _vir: VerificationIR | None = field(default=None, repr=False, compare=False)

    @property
    def gcycles_per_sec(self) -> float:
        if self.elapsed_ms <= 0.0:
            return 0.0
        return (self.total_cycles / (self.elapsed_ms / 1000.0)) / 1e9


    def repro(
        self,
        waveform_out: str | Path = "fail.vcd",
        *,
        extra_cycles: int = 16,
        tape_out: str | Path | None = None,
        sources: Sequence[str | Path] = (),
        include_dirs: Sequence[str | Path] = (),
        lib_dirs: Sequence[str | Path] = (),
        lib_exts: Sequence[str] = (),
        filelists: Sequence[str | Path] = (),
        filelists_rel: Sequence[str | Path] = (),
        ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    ) -> TapeReproResult:
        """Convenience wrapper delegating to first_fail.repro()."""
        if self.first_fail is None:
            raise ValueError("Cannot repro: verification passed with no failures")
        return self.first_fail.repro(
            waveform_out=waveform_out,
            extra_cycles=extra_cycles,
            tape_out=tape_out,
            sources=sources,
            include_dirs=include_dirs,
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
        )



def _resolve_cycles_for_vir(vir: VerificationIR, cycles: int | None, frames: int | None) -> int:
    if cycles is None:
        if frames is None:
            cycles = 200
        else:
            if frames <= 0:
                raise ValueError("frames must be > 0")
            max_cnt = max((d.count for d in vir.stream_drivers), default=0)
            if max_cnt == 0:
                max_cnt = 16
            cycles = max(frames * max_cnt + 64, frames * max_cnt * (3 if vir.stream_drivers else 1) + 32)
    if cycles <= 0:
        raise ValueError("cycles must be > 0")
    return cycles


@dataclass(frozen=True)
class CompiledBench:
    """Reusable, spawn-picklable compiled Bench artifact (GPU or CPU).

    Holds strictly data/metadata (no live `CudaContext`, `PluginContext`, or plugin instances).
    """

    top: str
    backend: Literal["gpu", "cpu"]
    vir: VerificationIR
    chosen_mode: str
    manifest_path: Path
    artifact_hash: str
    plugin_fingerprints: tuple[tuple[str, str], ...] = ()
    trace_fmt: Literal["vcd", "fst"] | None = None
    runtime_param_layout: tuple[dict[str, int | str], ...] = ()
    total_runtime_params_u32: int = 0
    ff_bits: int | None = None
    comb_cells: int | None = None
    # GPU-specific fields (None/defaults when backend == "cpu")
    kname: str = ""
    resolved_arch: str = ""
    gpu_info: Any = None
    gpu_name: str = ""
    resolved_bs: int = 128
    kway_meta: dict[str, int] = field(default_factory=dict)
    ptx_path: Path | None = None
    run_matrix: StreamMatrix | None = None
    max_fail_limbs: int = 1
    total_cov_bins: int = 0
    witness_u32_offset: int = 0
    line_cov_u32_offset: int = 0
    line_cov_u32_count: int = 0
    line_probes: tuple[LineProbe, ...] = ()
    cov_u32_count: int = 0
    total_metric_slots: int = 0
    fail_u32: int = 0
    checkers_meta: tuple[Any, ...] = ()
    fail_buf_layout: Literal["per_block", "single"] = "single"
    metric_layout: MetricLayout | None = None
    checker_payload_specs: dict[int, tuple[bool, bool, int]] = field(default_factory=dict)
    rtl_assert_names: tuple[str, ...] = ()
    rtl_cover_names: tuple[str, ...] = ()
    rtl_print_names: tuple[str, ...] = ()
    max_total_actor_bytes: int = DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES
    gmem_mem_bytes_per_inst: int = 0
    mem_init_bytes: int = 0
    mem_init_blob: bytes = b""
    clocks: tuple[tuple[str, int, int], ...] = ()
    # CPU-specific fields (None when backend == "gpu")
    cpu_exe_path: Path | None = None
    cpu_artifact: Any = None

    def run(
        self,
        *,
        instances: int = 4096,
        cycles: int | None = None,
        frames: int | None = None,
        seed: int = 1,
        max_registers: int | str | None = "auto",
        device_id: int = 0,
        warmup: bool = False,
        return_sigs: bool = False,
        waveform: str | Path | None = None,
        waveform_instance: int = 0,
        num_threads: int = 1,
        runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
        cuda_ctx: CudaContext | None = None,
        scratch_pool: CudaScratchPool | None = None,
        plugins: Sequence[Any] = (),
        _orig_bench: Any = None,
    ) -> BenchResult:
        """Execute this precompiled Bench on GPU or CPU, collecting optional `on_run_result` plugin outputs."""
        if instances <= 0:
            raise ValueError("instances must be > 0")
        if num_threads <= 0:
            raise ValueError("num_threads must be > 0")
        eff_cycles = _resolve_cycles_for_vir(self.vir, cycles, frames)
        active_plugins = resolve_plugins(plugins, backend=self.backend) if plugins else ()

        if self.backend == "cpu":
            from rtljet.verify.cpu_runner import execute_compiled_cpu

            res = execute_compiled_cpu(
                self.cpu_artifact,
                instances=instances,
                cycles=eff_cycles,
                seed=seed,
                waveform=waveform,
                waveform_instance=waveform_instance,
                num_threads=num_threads,
                runtime_params=runtime_params,
                orig_bench=_orig_bench,
            )
            if not return_sigs:
                res = replace(res, output_sigs=None)
        else:
            if waveform is not None:
                raise ValueError(
                    "waveform=... direct capture is supported on backend='cpu'; "
                    "on GPU use res.first_fail.repro(waveform_out=...) or witness.repro(waveform_out=...)"
                )
            eff_max_regs = _validate_max_registers(max_registers)
            if cuda_ctx is not None:
                res = _execute_compiled_gpu_on_ctx(
                    self,
                    cuda_ctx,
                    instances=instances,
                    cycles=eff_cycles,
                    seed=seed,
                    max_registers=eff_max_regs,
                    device_id=device_id,
                    warmup=warmup,
                    return_sigs=return_sigs,
                    runtime_params=runtime_params,
                    scratch_pool=scratch_pool,
                )
            else:
                with CudaContext(device_id=device_id) as ctx:
                    res = _execute_compiled_gpu_on_ctx(
                        self,
                        ctx,
                        instances=instances,
                        cycles=eff_cycles,
                        seed=seed,
                        max_registers=eff_max_regs,
                        device_id=device_id,
                        warmup=warmup,
                        return_sigs=return_sigs,
                        runtime_params=runtime_params,
                        scratch_pool=None,
                    )

        if active_plugins:
            pctx = PluginContext(
                backend=self.backend,
                mode="word" if self.backend == "cpu" else self.chosen_mode,
                top=self.top,
                out_dir=self.manifest_path.parent,
            )
            plugin_outputs: dict[str, Any] = {}
            for p in active_plugins:
                out = p.on_run_result(res, pctx)
                if out is not None:
                    plugin_outputs[p.name] = out
                    pctx.shared[p.name] = out
            if plugin_outputs:
                res = replace(res, plugin_outputs=plugin_outputs)
        return res


_CompiledBench = CompiledBench


def _parse_cover_bins(
    name: str,
    bins: Mapping[str, int | tuple[int, int]] | Sequence[int | tuple[int, int]] | None,
) -> tuple[CoverBinIR, ...]:
    if bins is None:
        return (CoverBinIR("0", 0, 0), CoverBinIR("1", 1, 1))
    out: list[CoverBinIR] = []
    if isinstance(bins, Mapping):
        for label, spec in bins.items():
            if isinstance(spec, tuple):
                lo, hi = spec
                out.append(CoverBinIR(str(label), int(lo), int(hi)))
            else:
                v = int(spec)
                out.append(CoverBinIR(str(label), v, v))
    else:
        for spec in bins:
            if isinstance(spec, tuple):
                lo, hi = spec
                out.append(CoverBinIR(f"{lo}..{hi}", int(lo), int(hi)))
            else:
                v = int(spec)
                out.append(CoverBinIR(str(v), v, v))
    if not out:
        raise ValueError(f"Coverpoint '{name}' must define at least one bin")
    return tuple(out)


def _limbs_to_int(limbs: Sequence[int]) -> int:
    val = 0
    for i, limb in enumerate(limbs):
        val |= (int(limb) & 0xFFFFFFFF) << (32 * i)
    return val


class Bench:
    """Build-time Python verification bench that lowers to static VerificationIR."""

    def __init__(
        self,
        *,
        sources: str | Path | Sequence[str | Path] = (),
        top: str,
        mode: str = "auto",
        clock_port: str | None = None,
        clocks: Mapping[str, int | tuple[int, int]] | None = None,
        clock_aliases: Mapping[str, str] | None = None,
        reset_port: str | None = None,
        reset_aliases: Mapping[str, str] | None = None,
        reset_active_low: bool | None = None,
        reset_cycles: int = 2,
        block_size: int = 128,
        opt5a: bool = True,
        smem_dff_slots: int | None = None,
        include_dirs: Sequence[str | Path] = (),
        defines: Sequence[str] = (),
        lib_dirs: Sequence[str | Path] = (),
        lib_exts: Sequence[str] = (),
        params: Mapping[str, int | str] | None = None,
        filelists: Sequence[str | Path] = (),
        filelists_rel: Sequence[str | Path] = (),
        ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
        frontend: str = "auto",
        synthesis_define: bool = True,
        ignore_assertions: bool = False,
        input_constraints: Mapping[str, InputConstraint] | None = None,
        mid_reset_prob: float = 0.0,
        random_init: bool = False,
        stop_on_all_done: bool = False,
        default_undriven: Literal["random", "zero"] = "random",
        enable_line_coverage: bool = False,
        plugins: Sequence[Any] = (),
    ) -> None:
        validate_top_identifier(top)
        validate_frontend_name(frontend)
        fl_spec = resolve_design_inputs(
            sources,
            filelists=filelists,
            filelists_rel=filelists_rel,
            ordered_filelists=ordered_filelists,
            include_dirs=include_dirs,
            defines=defines,
            lib_dirs=lib_dirs,
            lib_exts=lib_exts,
            allow_empty=False,
        )
        self.sources = list(fl_spec.sources)
        self.include_dirs = list(fl_spec.include_dirs)
        self.defines = list(fl_spec.defines)
        self.lib_dirs = list(fl_spec.lib_dirs)
        self.lib_exts = list(fl_spec.lib_exts)
        self.params: dict[str, str] = dict(normalize_param_overrides(params))
        self.filelist_paths: tuple[Path, ...] = fl_spec.filelist_paths
        self.filelist_hashes: dict[str, str] = dict(fl_spec.filelist_hashes)
        self.filelist_digest: str = fl_spec.resolved_digest if fl_spec.filelist_paths else ""
        self.frontend: str = frontend
        self.synthesis_define: bool = bool(synthesis_define)
        self.ignore_assertions: bool = bool(ignore_assertions)
        if not (0.0 <= mid_reset_prob < 1.0):
            raise ValueError(f"mid_reset_prob must be in [0.0, 1.0), got {mid_reset_prob!r}")
        if not isinstance(default_undriven, str) or default_undriven not in ("random", "zero"):
            raise ValueError(
                f"default_undriven must be 'random' or 'zero', got {default_undriven!r}"
            )
        self.top = top
        self.mode = mode
        self.clock_port = clock_port
        self.clocks: dict[str, tuple[int, int]] = normalize_clocks(clocks)
        if clock_aliases is not None and not isinstance(clock_aliases, Mapping):
            raise ValueError(
                f"clock_aliases must be a mapping of alias -> primary clock port names, got {type(clock_aliases).__name__}"
            )
        self.clock_aliases: dict[str, str] = dict(clock_aliases) if clock_aliases else {}
        self.reset_port = reset_port
        if reset_aliases is not None and not isinstance(reset_aliases, Mapping):
            raise ValueError(
                f"reset_aliases must be a mapping of alias -> primary reset port names, got {type(reset_aliases).__name__}"
            )
        self.reset_aliases: dict[str, str] = dict(reset_aliases) if reset_aliases else {}
        self.reset_active_low = reset_active_low
        self.reset_cycles = reset_cycles
        self.block_size = block_size
        self.opt5a = opt5a
        self.smem_dff_slots = smem_dff_slots
        self.mid_reset_prob = float(mid_reset_prob)
        self.random_init = bool(random_init)
        self.default_undriven: Literal["random", "zero"] = default_undriven
        self.enable_line_coverage: bool = bool(enable_line_coverage)
        self._input_constraints: dict[str, InputConstraint] = dict(input_constraints or {})

        self._next_stream_id = 1
        self._stream_matrix = StreamMatrix()
        self._stream_drivers: list[StreamDriverIR] = []
        self._ready_drivers: list[ReadyDriverIR] = []
        self._const_drivers: list[ConstDriverIR] = []
        self._compares: list[CompareIR] = []
        self._assertions: list[AssertionIR] = []
        self._coverpoints: list[CoverpointIR] = []
        self._crosses: list[CrossIR] = []
        self._actors: list[AttachedActorIR] = []
        self._debug_msg_cursor: int = 0
        self._stop_on_all_done: bool = bool(stop_on_all_done)
        self._max_total_actor_bytes: int = DEFAULT_GPU_MAX_TOTAL_ACTOR_BYTES
        self._plugins: tuple[Any, ...] = tuple(plugins)

    @property
    def plugins(self) -> tuple[Any, ...]:
        """Configured RTLJetPlugin objects attached to this Bench."""
        return self._plugins

    def _clone_for_build(self) -> Bench:
        """Create an isolated mutable clone for compile-time plugin hooks (`on_bench_build`)."""
        cloned = Bench.__new__(Bench)
        cloned.sources = list(self.sources)
        cloned.include_dirs = list(self.include_dirs)
        cloned.defines = list(self.defines)
        cloned.lib_dirs = list(self.lib_dirs)
        cloned.lib_exts = list(self.lib_exts)
        cloned.params = dict(self.params)
        cloned.filelist_paths = tuple(self.filelist_paths)
        cloned.filelist_hashes = dict(self.filelist_hashes)
        cloned.filelist_digest = self.filelist_digest
        cloned.frontend = self.frontend
        cloned.synthesis_define = self.synthesis_define
        cloned.ignore_assertions = self.ignore_assertions
        cloned.top = self.top
        cloned.mode = self.mode
        cloned.clock_port = self.clock_port
        cloned.clocks = dict(self.clocks)
        cloned.clock_aliases = dict(self.clock_aliases)
        cloned.reset_port = self.reset_port
        cloned.reset_aliases = dict(self.reset_aliases)
        cloned.reset_active_low = self.reset_active_low
        cloned.reset_cycles = self.reset_cycles
        cloned.block_size = self.block_size
        cloned.opt5a = self.opt5a
        cloned.smem_dff_slots = self.smem_dff_slots
        cloned.mid_reset_prob = self.mid_reset_prob
        cloned.random_init = self.random_init
        cloned.default_undriven = self.default_undriven
        cloned.enable_line_coverage = self.enable_line_coverage
        cloned._input_constraints = dict(self._input_constraints)
        cloned._next_stream_id = self._next_stream_id
        sm = StreamMatrix()
        for e in self._stream_matrix.entries:
            sm.register(e.role, e.name, e.stream_id, words_per_cycle=e.words_per_cycle)
        cloned._stream_matrix = sm
        cloned._stream_drivers = list(self._stream_drivers)
        cloned._ready_drivers = list(self._ready_drivers)
        cloned._const_drivers = list(self._const_drivers)
        cloned._compares = list(self._compares)
        cloned._assertions = list(self._assertions)
        cloned._coverpoints = list(self._coverpoints)
        cloned._crosses = list(self._crosses)
        cloned._actors = list(self._actors)
        cloned._debug_msg_cursor = self._debug_msg_cursor
        cloned._stop_on_all_done = self._stop_on_all_done
        cloned._max_total_actor_bytes = self._max_total_actor_bytes
        cloned._plugins = self._plugins
        return cloned

    def attach(
        self,
        actor: ActorModel,
        *,
        name: str,
        ports: Mapping[str, str],
        reset_policy: Literal["effective", "initial_only"] = "effective",
    ) -> None:
        """Statically attach a @bfm, @sequencer, or external ActorModel to this Bench."""
        if not isinstance(actor, ActorModel):
            raise TypeError(f"Bench.attach() expects an ActorModel (from @bfm, @sequencer, or ActorModel.from_*), got {type(actor).__name__}")
        if any(a.name == name for a in self._actors):
            raise ValueError(f"Duplicate attached actor name {name!r}")
        sid = self._alloc_stream(f"actor:{name}", role="actor")
        msg_base = self._debug_msg_cursor
        self._debug_msg_cursor += len(actor.meta.debug_log_tags)
        self._actors.append(
            AttachedActorIR(
                name=name,
                model=actor,
                port_map=tuple((str(k), str(v)) for k, v in ports.items()),
                stream_id=sid,
                reset_policy=reset_policy,
                debug_msg_base=msg_base,
            )
        )


    def _alloc_stream(self, name: str | None = None, *, role: str = "stream", words_per_cycle: int = 1) -> int:
        sid = self._stream_matrix.allocate(role, name or f"s{self._next_stream_id}", words_per_cycle=words_per_cycle)
        self._next_stream_id += 1
        return sid

    def _build_run_stream_matrix(
        self,
        vir: VerificationIR,
        netlist: Netlist,
        reset_port: str | None,
    ) -> StreamMatrix:
        """Build run-time StreamMatrix snapshot shared by GPU and CPU backends."""
        run_matrix = StreamMatrix()
        for e in self._stream_matrix.entries:
            run_matrix.register(e.role, e.name, e.stream_id, words_per_cycle=e.words_per_cycle)
        for ci_idx, (pname, _) in enumerate(vir.input_constraints):
            skey = (0xC0570000 + ci_idx * 31337) & 0xFFFFFFFF
            pw = netlist.ports[pname].width if pname in netlist.ports else 32
            run_matrix.register("constrained_input", pname, skey, words_per_cycle=max(1, (pw + 31) // 32))
        if vir.mid_reset_prob > 0.0:
            from rtljet.compiler.stimulus import MID_RESET_STREAM_KEY

            run_matrix.register("mid_reset", reset_port or "reset", MID_RESET_STREAM_KEY, words_per_cycle=1)
        if vir.random_init:
            from rtljet.compiler.stimulus import RAND_INIT_C0

            run_matrix.register("random_init", "unreset_dffs", RAND_INIT_C0, words_per_cycle=1)
        return run_matrix

    def seq(self, name: str, spec: RandomWords | RandomBits) -> SeqHandle:
        if not isinstance(spec, (RandomWords, RandomBits)):
            raise TypeError(f"Bench.seq expects RandomWords or RandomBits, got {type(spec).__name__}")
        wpc = max(1, (spec.width + 31) // 32) if isinstance(spec, RandomWords) else 1
        role = "stream_driver" if isinstance(spec, RandomWords) else "payload"
        return SeqHandle(
            name=name,
            spec=spec,
            stream_id=self._alloc_stream(f"{name}:{spec.stream}", role=role, words_per_cycle=wpc),
            _bench=self,
        )

    def drive_stream(
        self,
        seq: SeqHandle,
        *,
        port: str,
        valid: str | None = None,
        ready: str | None = None,
        sideband: Mapping[str, str] | None = None,
        bubble_prob: float = 0.0,
    ) -> None:

        if isinstance(seq.spec, RandomWords):
            width = seq.spec.width
            count = seq.spec.count
            last_idx = seq.spec.last_index if seq.spec.last_index is not None else (count - 1)
            sampler = seq.spec.sampler
        else:
            width = 1
            count = seq.spec.count
            last_idx = count - 1
            from rtljet.verify.ir import FullRandom

            sampler = FullRandom()
        sb_items = tuple(sorted((str(k), str(v)) for k, v in (sideband or {}).items()))
        self._stream_drivers.append(
            StreamDriverIR(
                name=seq.name,
                port=port,
                width=width,
                count=count,
                last_index=last_idx,
                stream_id=seq.stream_id,
                valid_port=valid,
                ready_port=ready,
                sideband=sb_items,
                bubble_prob=bubble_prob,
                sampler=sampler,
            )
        )


    def drive_ready(self, port: str, *, prob: float = 1.0, stream: str | None = None) -> None:
        self._ready_drivers.append(
            ReadyDriverIR(port=port, prob=prob, stream_id=self._alloc_stream(stream or f"rdy:{port}", role="ready_driver"))
        )

    def drive_const(self, port: str, value: int) -> None:
        self._const_drivers.append(ConstDriverIR(port=port, value=value))

    def constrain_input(self, port: str, constraint: InputConstraint) -> None:
        """Apply an InputConstraint (bias / sticky / enum / const) to an input port."""
        self._input_constraints[port] = constraint


    def compare(
        self,
        model: RefModel | KernelRef,
        *,
        name: str | None = None,
        step_on: str | Expr | None = None,
        inputs: Mapping[str, str] | None = None,
        outputs: Mapping[str, str] | str | None = None,
        emit_on: str | Expr | None = None,
        when: str | Expr | None = None,
        align: str = "same_cycle",
        latency: int = 0,
        min_latency: int | None = None,
        max_latency: int | None = None,
        depth: int = 4,
    ) -> None:
        if isinstance(model, KernelRef):
            rm = model.to_ref_model(inputs=inputs, outputs=outputs, step_on=step_on)
        else:
            if step_on is not None or inputs is not None or outputs is not None:
                raise TypeError(
                    "step_on/inputs/outputs may only be passed to Bench.compare() when model is a @ref_model function; "
                    "pass them on RefModel(...) directly."
                )
            rm = model
        resolved = rm.resolve()
        cname = name or f"compare_{len(self._compares)}_{resolved.entry}"
        self._compares.append(
            CompareIR(
                name=cname,
                model=resolved,
                emit_on=parse_expr(emit_on) if emit_on is not None else None,
                when=parse_expr(when) if when is not None else None,
                align=align,
                latency=latency,
                min_latency=min_latency,
                max_latency=max_latency,
                depth=depth,
            )
        )

    def assert_always(self, name: str, expr: str | Expr, *, when: str | Expr | None = None) -> None:
        self._assertions.append(
            AssertionIR(
                name=name,
                expr=parse_expr(expr),
                when=parse_expr(when) if when is not None else None,
            )
        )

    def cover(
        self,
        name: str,
        expr: str | Expr,
        *,
        bins: Mapping[str, int | tuple[int, int]] | Sequence[int | tuple[int, int]] | None = None,
        when: str | Expr | None = None,
    ) -> CoverHandle:
        parsed_bins = _parse_cover_bins(name, bins)
        self._coverpoints.append(
            CoverpointIR(
                name=name,
                expr=parse_expr(expr),
                bins=parsed_bins,
                when=parse_expr(when) if when is not None else None,
                explicit_bins=(bins is not None),
            )
        )
        return CoverHandle(name=name)

    def cross(self, name: str, cov_a: CoverHandle | str, cov_b: CoverHandle | str) -> CoverHandle:
        na = cov_a.name if isinstance(cov_a, CoverHandle) else str(cov_a)
        nb = cov_b.name if isinstance(cov_b, CoverHandle) else str(cov_b)
        self._crosses.append(CrossIR(name=name, cov_a=na, cov_b=nb))
        return CoverHandle(name=name)

    def lower(self) -> VerificationIR:
        return VerificationIR(
            stream_drivers=tuple(self._stream_drivers),
            ready_drivers=tuple(self._ready_drivers),
            const_drivers=tuple(self._const_drivers),
            compares=tuple(self._compares),
            assertions=tuple(self._assertions),
            coverpoints=tuple(self._coverpoints),
            crosses=tuple(self._crosses),
            input_constraints=tuple(self._input_constraints.items()),
            actors=tuple(self._actors),
            stop_on_all_done=self._stop_on_all_done,
            reset_cycles=self.reset_cycles,
            mid_reset_prob=self.mid_reset_prob,
            random_init=self.random_init,
            default_undriven=self.default_undriven,
            enable_line_coverage=self.enable_line_coverage,
            clocks=tuple((k, d, ph) for k, (d, ph) in sorted(self.clocks.items())),
        )

    def _resolve_backend(
        self,
        vir: VerificationIR,
        *,
        recommended_mode: str = "word",
        netlist: object | None = None,
    ) -> str:
        reqs = requested_features(
            random_init=vir.random_init,
            input_constraints=bool(vir.input_constraints),
            mid_reset_prob=vir.mid_reset_prob,
            actors=bool(vir.actors),
            line_coverage=vir.enable_line_coverage,
            multi_clock=bool(vir.clocks),
        )
        if self.mode == "auto":
            if vir.has_ref_model or not vir.is_bitsliced_compatible(netlist):
                return "word"
            if recommended_mode == "bitsliced" and supports_features("bitsliced", reqs):
                return "bitsliced"
            return "word"
        if self.mode == "word":
            validate_backend_features("word", reqs)
            return "word"
        if self.mode == "bitsliced":
            if vir.enable_line_coverage:
                raise ValueError(
                    "RTLJ_LINE_COV_UNSUPPORTED_MODE: enable_line_coverage=True is not supported on mode='bitsliced'; "
                    "use mode='word' or mode='auto'."
                )
            validate_backend_features("bitsliced", reqs)
            if not vir.is_bitsliced_compatible(netlist):
                raise ValueError(
                    "Backend 'bitsliced' cannot run scalar RefModel / StreamDriver / Cross / prev() / multi-bit expr; "
                    "use mode='auto' or mode='word'."
                )
            return "bitsliced"
        if self.mode == "warp-kway":
            if vir.enable_line_coverage:
                raise ValueError(
                    "RTLJ_LINE_COV_UNSUPPORTED_MODE: enable_line_coverage=True is not supported on mode='warp-kway'; "
                    "use mode='word' or mode='auto'."
                )
            validate_backend_features("warp-kway", reqs)
            return "warp-kway"
        raise ValueError(f"Unsupported Bench backend mode: {self.mode!r}")


    def _resolve_cycles(self, cycles: int | None, frames: int | None) -> int:
        if cycles is None:
            if frames is None:
                cycles = 200
            else:
                if frames <= 0:
                    raise ValueError("frames must be > 0")
                max_cnt = max((d.count for d in self._stream_drivers), default=0)
                if max_cnt == 0:
                    max_cnt = 16
                cycles = max(frames * max_cnt + 64, frames * max_cnt * (3 if self._stream_drivers else 1) + 32)
        if cycles <= 0:
            raise ValueError("cycles must be > 0")
        return cycles

    def _compile_bench(
        self,
        *,
        vir: VerificationIR,
        kway: int,
        out_dir: str | Path,
        arch: str,
        device_id: int,
        gpu_info: Any = None,
        fast_compile: bool = False,
        deadline: float | None = None,
        inspect_before_compile: bool = False,
        active_plugins: Sequence[Any] = (),
        plugin_ctx: PluginContext | None = None,
    ) -> CompiledBench:
        if gpu_info is None:
            gpu_info = detect_gpu(device_id)
        if gpu_info is None:
            raise RuntimeError(
                f"No CUDA GPU detected (device_id={device_id}). "
                "Bench.run(backend='auto'|'gpu') never silently falls back to CPU; "
                "for CPU runs, reduce instances and pass backend='cpu' explicitly."
            )
        from rtljet.toolchain import find_tool

        resolved_arch = gpu_info.arch if arch == "auto" else arch
        resolved_arch = _resolve_nvptx_arch(resolved_arch, llc_exe=find_tool("llc"))
        gpu_name = f"{gpu_info.name} ({gpu_info.arch})"

        out_root = Path(out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        clocks_arg = self.clocks or None
        aliases_arg = self.clock_aliases or None
        rst_aliases_arg = self.reset_aliases or None
        is_json_input = len(self.sources) == 1 and self.sources[0].suffix.lower() == ".json"
        if vir.enable_line_coverage and is_json_input:
            raise ValueError(
                "RTLJ_LINE_COV_UNSUPPORTED_MODE: enable_line_coverage=True is not supported for prebuilt .json netlist inputs."
            )
        synth_cwd = Path.cwd().resolve()
        synth_res: SynthesisResult | None = None
        ppa_ff_bits: int | None = None
        ppa_comb_cells: int | None = None

        def _maybe_inspect(nl: Netlist, *, fe_used: str, slang_ver: str | None) -> None:
            if not inspect_before_compile:
                return
            rep = inspect_netlist(
                nl,
                clock_port=self.clock_port,
                clocks=clocks_arg,
                reset_port=self.reset_port,
                reset_active_low=self.reset_active_low,
                clock_aliases=aliases_arg,
                reset_aliases=rst_aliases_arg,
                block_size=self.block_size,
                frontend_used=fe_used,
                slang_version=slang_ver,
                filelists=tuple(str(f) for f in self.filelist_paths),
            )
            if not rep.simulatable:
                raise InspectBlockedError(rep)

        if is_json_input:
            netlist_json = self.sources[0]
            netlist = load_yosys_json(
                netlist_json,
                top=self.top,
                clocks=clocks_arg,
                clock_aliases=aliases_arg,
                reset_aliases=rst_aliases_arg,
            )
            _maybe_inspect(netlist, fe_used="prebuilt_json", slang_ver=None)
            json_rec = "bitsliced" if netlist.stats().is_bitsliced_netlist else "word"
            chosen_mode = self._resolve_backend(vir, recommended_mode=json_rec, netlist=netlist)
        else:
            _dl_kw = {"deadline": deadline} if deadline is not None else {}
            if self.mode == "bitsliced":
                chosen_mode = self._resolve_backend(vir, recommended_mode="bitsliced")
                synth_res = synthesize_design(
                    self.sources,
                    self.top,
                    out_root,
                    mode="bitsliced",
                    include_dirs=self.include_dirs,
                    defines=self.defines,
                    lib_dirs=self.lib_dirs,
                    lib_exts=self.lib_exts,
                    params=self.params or None,
                    frontend=self.frontend,
                    synthesis_define=self.synthesis_define,
                    ignore_assertions=self.ignore_assertions,
                    delete_print=False,
                    **_dl_kw,
                )
                netlist_json = synth_res.netlist_path
                netlist = load_yosys_json(
                    netlist_json, top=self.top, clock_aliases=aliases_arg, reset_aliases=rst_aliases_arg
                )
                _maybe_inspect(
                    netlist,
                    fe_used=synth_res.recipe.frontend_used,
                    slang_ver=synth_res.recipe.slang_version,
                )
            else:
                word_res = synthesize_design(
                    self.sources,
                    self.top,
                    out_root,
                    mode="word",
                    include_dirs=self.include_dirs,
                    defines=self.defines,
                    lib_dirs=self.lib_dirs,
                    lib_exts=self.lib_exts,
                    params=self.params or None,
                    frontend=self.frontend,
                    synthesis_define=self.synthesis_define,
                    ignore_assertions=self.ignore_assertions,
                    delete_print=False,
                    **_dl_kw,
                )
                word_nl = load_yosys_json(
                    word_res.netlist_path,
                    top=self.top,
                    clocks=clocks_arg,
                    clock_aliases=aliases_arg,
                    reset_aliases=rst_aliases_arg,
                )
                _maybe_inspect(
                    word_nl,
                    fe_used=word_res.recipe.frontend_used,
                    slang_ver=word_res.recipe.slang_version,
                )
                word_st = word_nl.stats()
                ppa_ff_bits = int(word_st.ff_bits)
                ppa_comb_cells = int(word_st.comb_cells)
                chosen_mode = self._resolve_backend(
                    vir,
                    recommended_mode=word_st.recommended_mode,
                    netlist=word_nl,
                )
                if chosen_mode == "bitsliced":
                    synth_res = synthesize_design(
                        self.sources,
                        self.top,
                        out_root,
                        mode="bitsliced",
                        include_dirs=self.include_dirs,
                        defines=self.defines,
                        lib_dirs=self.lib_dirs,
                        lib_exts=self.lib_exts,
                        params=self.params or None,
                        frontend=self.frontend,
                        synthesis_define=self.synthesis_define,
                        ignore_assertions=self.ignore_assertions,
                        delete_print=False,
                        **_dl_kw,
                    )
                    netlist_json = synth_res.netlist_path
                    netlist = load_yosys_json(
                        netlist_json, top=self.top, clock_aliases=aliases_arg, reset_aliases=rst_aliases_arg
                    )
                else:
                    synth_res = word_res
                    netlist_json = word_res.netlist_path
                    netlist = word_nl

        if plugin_ctx is not None:
            plugin_ctx.mode = chosen_mode

        # Tier-2 GPU-only transform_netlist hooks + post-transform re-validation
        netlist_transformed = False
        for p in active_plugins:
            if implements_transform_netlist(p):
                assert plugin_ctx is not None
                new_nl = p.transform_netlist(netlist, plugin_ctx)
                if not isinstance(new_nl, Netlist):
                    raise ValueError(
                        f"RTLJ_PLUGIN_INVALID: plugin '{p.name}'.transform_netlist() must return a Netlist, "
                        f"got {type(new_nl).__name__}"
                    )
                netlist = new_nl
                netlist_transformed = True
        if netlist_transformed:
            netlist.validate_synchronous_semantics(
                clock_override=self.clock_port,
                reset_override=self.reset_port,
                allow_rtl_formal=True,
            )
            if chosen_mode == "bitsliced" and not vir.is_bitsliced_compatible(netlist):
                raise ValueError(
                    "Backend 'bitsliced' is incompatible with transformed Netlist; use mode='word' or mode='auto'."
                )

        if is_json_input:
            fe_requested = "prebuilt_json"
            fe_used = "prebuilt_json"
            eff_recipe_dict = None
            pre_compile_source_hashes = compute_source_hashes(self.sources, include_dirs=())
            provenance_block: dict[str, Any] = {
                "frontend_requested": "prebuilt_json",
                "sources": [str(p) for p in self.sources],
                "include_dirs": [str(d) for d in self.include_dirs],
                "lib_dirs": [str(d) for d in self.lib_dirs],
                "lib_exts": list(self.lib_exts),
                "filelists": [],
                "filelist_hashes": {},
                "filelist_digest": "",
            }
        else:
            assert synth_res is not None
            fe_requested = self.frontend
            fe_used = synth_res.recipe.frontend_used
            eff_recipe_dict = synth_res.recipe.to_dict()
            resolved_dep_paths = [d["path"] for d in synth_res.recipe.resolved_deps]
            pre_compile_source_hashes = compute_source_hashes(
                self.sources, include_dirs=self.include_dirs, resolved_deps=resolved_dep_paths
            )
            provenance_block = {
                "frontend_requested": fe_requested,
                "sources": [str(p) for p in self.sources],
                "include_dirs": [str(d) for d in self.include_dirs],
                "lib_dirs": [str(d) for d in self.lib_dirs],
                "lib_exts": list(self.lib_exts),
                "filelists": [str(f) for f in self.filelist_paths],
                "filelist_hashes": dict(self.filelist_hashes),
                "filelist_digest": self.filelist_digest,
            }

        kname = "rtljet_bench_batch"
        clk_name, rst_name, _ = netlist.detect_clock_and_reset(
            clock_override=self.clock_port,
            reset_override=self.reset_port,
            reset_active_low_override=self.reset_active_low,
        )

        kway_meta: dict[str, int] = {}
        resolved_bs = self.block_size
        runtime_param_layout: tuple[dict[str, int | str], ...] = ()
        total_runtime_params_u32 = 0
        line_probes: tuple[LineProbe, ...] = ()
        line_cov_u32_offset = 0
        line_cov_u32_count = 0
        if chosen_mode == "bitsliced":
            bs_meta = BitslicedVerifyAdapter(vir)
            bs_meta.validate(netlist, clk_name, rst_name)
            emit = emit_bitsliced_ir(
                netlist,
                clock_port=self.clock_port,
                reset_port=self.reset_port,
                reset_active_low=self.reset_active_low,
                reset_cycles=vir.reset_cycles,
                kernel_name=kname,
                verification_ir=vir,
                random_init=vir.random_init,
            )
            max_fail_limbs = bs_meta.max_fail_limbs
            total_cov_bins = bs_meta.total_cov_bins
            witness_u32_offset = bs_meta.witness_u32_offset
            cov_u32_count = bs_meta.cov_u32_count
            total_metric_slots = bs_meta.total_metric_slots
            fail_u32 = bs_meta.fail_buf_u32_count
            tape_schema = bs_meta.tape_schema
            checkers_meta: list = bs_meta.checkers
            use_opt5a = False
        elif chosen_mode == "warp-kway":
            adapter_meta = WordVerifyAdapter(vir, block_size=resolved_bs)
            adapter_meta.validate(netlist, clk_name, rst_name)
            emit, kway_meta = emit_warp_kway_ir(
                netlist,
                k=kway,
                block_size=resolved_bs,
                clock_port=self.clock_port,
                reset_port=self.reset_port,
                reset_active_low=self.reset_active_low,
                reset_cycles=vir.reset_cycles,
                kernel_name=kname,
                verification_ir=vir,
            )
            resolved_bs = kway_meta["block_size"]
            max_fail_limbs = adapter_meta.max_fail_limbs
            total_cov_bins = adapter_meta.total_cov_bins
            witness_u32_offset = adapter_meta.witness_u32_offset
            cov_u32_count = adapter_meta.cov_u32_count
            total_metric_slots = adapter_meta.total_metric_slots
            fail_u32 = adapter_meta.fail_buf_u32_count
            tape_schema = adapter_meta.tape_schema
            checkers_meta = adapter_meta.checkers
            use_opt5a = self.opt5a
        else:
            if vir.enable_line_coverage:
                allowed_cov_files = [*self.sources, *(Path(p) for p in resolved_dep_paths)]
                line_probes = extract_line_probes(
                    netlist,
                    synth_cwd=synth_cwd,
                    allowed_files=allowed_cov_files,
                )
            adapter_meta = WordVerifyAdapter(
                vir,
                block_size=resolved_bs,
                use_block_fail_reduce=True,
                max_total_actor_bytes=self._max_total_actor_bytes,
                line_probes=line_probes,
            )
            adapter_meta.validate(netlist, clk_name, rst_name)
            emit = emit_word_ir(
                netlist,
                enable_pack=True,
                enable_shmem=True,
                opt5a=self.opt5a,
                smem_dff_slots=self.smem_dff_slots,
                block_size=resolved_bs,
                clock_port=self.clock_port,
                reset_port=self.reset_port,
                reset_active_low=self.reset_active_low,
                reset_cycles=vir.reset_cycles,
                kernel_name=kname,
                verification_ir=vir,
                mid_reset_prob=vir.mid_reset_prob,
                random_init=vir.random_init,
                line_probes=line_probes,
                deadline=deadline,
            )
            max_fail_limbs = adapter_meta.max_fail_limbs
            total_cov_bins = adapter_meta.total_cov_bins
            witness_u32_offset = adapter_meta.witness_u32_offset
            line_cov_u32_offset = adapter_meta.line_cov_u32_offset
            line_cov_u32_count = adapter_meta.line_cov_u32_count
            cov_u32_count = adapter_meta.cov_u32_count
            total_metric_slots = adapter_meta.total_metric_slots
            fail_u32 = adapter_meta.fail_buf_u32_count
            tape_schema = adapter_meta.tape_schema
            checkers_meta = adapter_meta.checkers
            metric_layout = adapter_meta.metric_layout
            runtime_param_layout = tuple(adapter_meta.runtime_param_layout)
            total_runtime_params_u32 = adapter_meta.total_runtime_params_u32
            use_opt5a = self.opt5a

        if chosen_mode != "word":
            rtl_asserts_cnt = len(netlist.classified_formal_cells()[0])
            metric_layout = MetricLayout.from_vir(vir, num_rtl_asserts=rtl_asserts_cnt)

        fail_buf_layout: Literal["per_block", "single"] = "per_block" if chosen_mode == "word" else "single"
        checker_payload_specs: dict[int, tuple[bool, bool, int]] = {
            int(m.checker_id): (
                bool(getattr(m, "actual_signed", False)),
                bool(getattr(m, "expected_signed", False)),
                int(getattr(m, "payload_width", 64)),
            )
            for m in checkers_meta
        }

        import os as _os
        import uuid

        nonce = f"{_os.getpid()}_{uuid.uuid4().hex[:8]}"
        ll_stage = out_root / f".{self.top}.bench.{chosen_mode}.{nonce}.ll"
        opt_ll_stage = out_root / f".{self.top}.bench.{chosen_mode}.{nonce}_O3.ll"
        staging_ptx = out_root / f".{self.top}.bench.{chosen_mode}.{resolved_arch}.{nonce}.staging.ptx"
        ll_stage.write_text(emit.llvm_ir, encoding="utf-8")
        compile_ir_to_ptx(
            ll_stage,
            opt_ll_stage,
            staging_ptx,
            arch=resolved_arch,
            opt5a=use_opt5a,
            fast_compile=fast_compile,
            allow_bitsliced_lop3=(chosen_mode == "bitsliced"),
            deadline=deadline,
        )

        ptx_bytes = staging_ptx.read_bytes()
        mem_init_sha256 = (
            hashlib.sha256(emit.mem_init_blob).hexdigest() if emit.mem_init_bytes > 0 else ""
        )
        if emit.mem_init_bytes > 0:
            artifact_hash = hashlib.sha256(
                ptx_bytes + b"|mem_init:" + mem_init_sha256.encode("ascii")
            ).hexdigest()[:16]
        else:
            artifact_hash = hashlib.sha256(ptx_bytes).hexdigest()[:16]
        ll_path = out_root / f"{self.top}.bench.{chosen_mode}.{artifact_hash}.ll"
        opt_ll_path = out_root / f"{self.top}.bench.{chosen_mode}.{artifact_hash}_O3.ll"
        ptx_path = out_root / f"{self.top}.bench.{chosen_mode}.{resolved_arch}.{artifact_hash}.ptx"
        for src_p, dst_p in ((ll_stage, ll_path), (opt_ll_stage, opt_ll_path), (staging_ptx, ptx_path)):
            if not dst_p.exists():
                src_p.replace(dst_p)
            else:
                src_p.unlink(missing_ok=True)
        # Build truthful run-time StreamMatrix snapshot (including input_constraints, mid_reset, random_init)
        run_matrix = self._build_run_stream_matrix(vir, netlist, emit.reset_port)

        unreset_manifest: list[dict] = []
        if vir.random_init:
            unreset_manifest, _ = netlist.unreset_dff_plan()
        plugin_fps = tuple((p.name, p.fingerprint()) for p in active_plugins)
        mem_init_path: Path | None = None
        if emit.mem_init_bytes > 0:
            mem_init_path = out_root / f"{self.top}.bench.{mem_init_sha256[:16]}.mem_init.bin"
            if not mem_init_path.exists():
                mi_stage = out_root / f".{self.top}.bench.{mem_init_sha256[:16]}.{nonce}.mem_init.bin"
                mi_stage.write_bytes(emit.mem_init_blob)
                mi_stage.replace(mem_init_path)

        manifest_payload = {
            "module": self.top,
            "mode": chosen_mode,
            "kernel_abi": "verify_v2",
            "tape_capture_rev": 2,
            "tape_tail_meta_version": 1 if chosen_mode == "word" else 0,
            "stop_on_all_done": bool(vir.stop_on_all_done),
            "artifact_hash": artifact_hash,
            "arch": resolved_arch,
            "kernel_name": kname,
            "block_size": resolved_bs,
            "kway": kway_meta.get("kway", 1),
            "shmem_bytes": emit.shmem_bytes,
            "gmem_mem_bytes_per_inst": emit.gmem_mem_bytes_per_inst,
            "mem_placements": list(emit.mem_placements),
            "mem_init_bytes": emit.mem_init_bytes,
            "mem_init_file": str(mem_init_path) if mem_init_path is not None else None,
            "mem_init_sha256": mem_init_sha256,
            "clock_port": emit.clock_port,
            "clocks": {k: [d, ph] for k, (d, ph) in sorted(emit.clocks.items())},
            "clock_aliases": dict(emit.clock_aliases),
            "reset_port": emit.reset_port,
            "reset_aliases": dict(emit.reset_aliases),
            "reset_active_low": emit.reset_active_low,
            "reset_cycles": vir.reset_cycles,
            "mid_reset_prob": vir.mid_reset_prob,
            "default_undriven": vir.default_undriven,
            "input_constraints": {k: v.to_dict() for k, v in vir.input_constraints},
            "random_init": vir.random_init,
            "unreset_dffs": unreset_manifest,
            "max_fail_limbs": max_fail_limbs,
            "fail_buf_layout": fail_buf_layout,
            "checker_payload_specs": {str(k): list(v) for k, v in checker_payload_specs.items()},
            "total_cov_bins": total_cov_bins,
            "witness_u32_offset": witness_u32_offset,
            "line_cov_u32_offset": line_cov_u32_offset,
            "line_cov_u32_count": line_cov_u32_count,
            "cov_u32_count": cov_u32_count,
            "total_metric_u32": total_metric_slots,
            "metric_layout": metric_layout.to_dict(),
            "runtime_param_layout": list(runtime_param_layout),
            "total_runtime_params_u32": total_runtime_params_u32,
            "plugins": [{"name": n, "fingerprint": fp} for n, fp in plugin_fps],
            "tape_schema": tape_schema,
            "frontend_requested": fe_requested,
            "frontend_used": fe_used,
            "ignore_assertions": bool(self.ignore_assertions) if not is_json_input else False,
            "sources": provenance_block["sources"],
            "source_hashes": pre_compile_source_hashes,
            "include_dirs": provenance_block["include_dirs"],
            "lib_dirs": provenance_block["lib_dirs"],
            "lib_exts": provenance_block["lib_exts"],
            "defines": list(self.defines),
            **({"params": dict(self.params)} if self.params else {}),
            "filelists": provenance_block["filelists"],
            "filelist_hashes": provenance_block["filelist_hashes"],
            "filelist_digest": provenance_block["filelist_digest"],
            "effective_recipe": eff_recipe_dict,
            "provenance": provenance_block,
            "inputs": [
                {"name": p.name, "width": p.width, "signed": p.signed}
                for p in sorted(netlist.input_ports, key=lambda x: x.name)
            ],
            "outputs": [
                {"name": p.name, "width": p.width, "signed": p.signed}
                for p in sorted(netlist.output_ports, key=lambda x: x.name)
            ],
            "stream_matrix": run_matrix.to_manifest_list(),
            "artifacts": {
                "netlist_json": str(netlist_json),
                "llvm_ir": str(ll_path),
                "llvm_opt_ir": str(opt_ll_path),
                "ptx": str(ptx_path),
                "cubin": None,
            },
        }
        manifest_hash = hashlib.sha256(
            json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        manifest_path = out_root / f"{self.top}.bench.{manifest_hash}.manifest.json"
        if not manifest_path.exists():
            m_stage = out_root / f".{self.top}.bench.{manifest_hash}.{nonce}.manifest.json"
            m_stage.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
            m_stage.replace(manifest_path)

        rtl_asserts_c, _, rtl_covers_c, rtl_prints_c, _ = netlist.classified_formal_cells()
        return CompiledBench(
            top=self.top,
            backend="gpu",
            vir=vir,
            chosen_mode=chosen_mode,
            manifest_path=manifest_path,
            artifact_hash=artifact_hash,
            plugin_fingerprints=plugin_fps,
            trace_fmt=None,
            runtime_param_layout=runtime_param_layout,
            total_runtime_params_u32=total_runtime_params_u32,
            ff_bits=ppa_ff_bits,
            comb_cells=ppa_comb_cells,
            kname=kname,
            resolved_arch=resolved_arch,
            gpu_info=gpu_info,
            gpu_name=gpu_name,
            resolved_bs=resolved_bs,
            kway_meta=kway_meta,
            ptx_path=ptx_path,
            run_matrix=run_matrix,
            max_fail_limbs=max_fail_limbs,
            total_cov_bins=total_cov_bins,
            witness_u32_offset=witness_u32_offset,
            line_cov_u32_offset=line_cov_u32_offset,
            line_cov_u32_count=line_cov_u32_count,
            line_probes=line_probes,
            cov_u32_count=cov_u32_count,
            total_metric_slots=total_metric_slots,
            fail_u32=fail_u32,
            checkers_meta=tuple(checkers_meta),
            fail_buf_layout=fail_buf_layout,
            metric_layout=metric_layout,
            checker_payload_specs=checker_payload_specs,
            rtl_assert_names=tuple(name for name, _ in rtl_asserts_c),
            rtl_cover_names=tuple(name for name, _ in rtl_covers_c),
            rtl_print_names=tuple(name for name, _ in rtl_prints_c),
            max_total_actor_bytes=self._max_total_actor_bytes,
            gmem_mem_bytes_per_inst=emit.gmem_mem_bytes_per_inst,
            mem_init_bytes=emit.mem_init_bytes,
            mem_init_blob=emit.mem_init_blob,
            clocks=tuple((k, d, ph) for k, (d, ph) in sorted(emit.clocks.items())),
        )

    @staticmethod
    def _load_bench_module(
        ctx: CudaContext,
        gpu_info: object,
        ptx_path: Path,
        kname: str,
        resolved_bs: int,
        max_registers: int | None | str,
        *,
        local_mem_budget_bytes: int | None = None,
    ) -> tuple[ctypes.c_void_p, dict[str, int]]:
        mod: ctypes.c_void_p | None = None
        try:
            if max_registers == "auto":
                mod, _, jit_stats = select_max_registers_for_l2(
                    ctx, gpu_info, ptx_path, kname, resolved_bs
                )
            elif isinstance(max_registers, int):
                mod, jit_log = ctx.load_module(
                    ptx_path, max_registers=max_registers, return_jit_log=True
                )
                fn_tmp = ctx.get_function(mod, kname)
                jit_stats = ctx.get_func_stats(fn_tmp)
                parsed = parse_jit_stats(jit_log)
                jit_stats["effective_spill"] = max(
                    jit_stats["local_bytes"], parsed["spill_stores"], parsed["stack_bytes"]
                )
            else:
                loaded = ctx.load_module(ptx_path)
                assert isinstance(loaded, ctypes.c_void_p)
                mod = loaded
                fn_tmp = ctx.get_function(loaded, kname)
                jit_stats = ctx.get_func_stats(fn_tmp)
                jit_stats["effective_spill"] = jit_stats["local_bytes"]

            if local_mem_budget_bytes is not None:
                local_bytes = int(jit_stats.get("local_bytes", 0))
                if local_bytes > local_mem_budget_bytes:
                    raise RuntimeError(
                        f"RTLJ_MEM_TOTAL_BUDGET: Fused GPU kernel CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES="
                        f"{local_bytes} B exceeds budget limit {local_mem_budget_bytes} B"
                    )
            return mod, jit_stats
        except Exception:
            if mod is not None:
                try:
                    ctx.unload_module(mod)
                except Exception:
                    pass
            raise

    def _decode_first_fail_record(
        self,
        cb: _CompiledBench,
        f_host: list[int],
        *,
        seed: int,
        device_id: int,
        cycles: int | None = None,
    ) -> BenchFailRecord | None:
        if not f_host or f_host[0] <= 0:
            return None
        cid = f_host[4]
        subcode = f_host[5]
        act_limbs = f_host[FAIL_HEADER_U32 : FAIL_HEADER_U32 + cb.max_fail_limbs]
        exp_limbs = f_host[FAIL_HEADER_U32 + cb.max_fail_limbs : FAIL_HEADER_U32 + 2 * cb.max_fail_limbs]
        pspec = cb.checker_payload_specs.get(cid)
        act_val, exp_val = decode_fail_payload(act_limbs, exp_limbs, pspec, subcode)
        meta = next((m for m in cb.checkers_meta if m.checker_id == cid), None)
        cname = meta.name if meta else f"checker_{cid}"
        ckind = meta.kind if meta else ""
        sub_txt = _FAIL_SUBCODES.get(subcode, f"subcode_{subcode}")
        detail = meta.detail if meta else cname
        reason = f"{detail} ({sub_txt})" if subcode != 0 else detail
        return BenchFailRecord(
            artifact_hash=cb.artifact_hash,
            instance_id=f_host[2],
            seed=seed,
            fail_cycle=f_host[3],
            checker_id=cid,
            checker_name=cname,
            subcode=subcode,
            actual=act_val,
            expected=exp_val,
            reason=reason,
            manifest_path=cb.manifest_path,
            device_id=device_id,
            cycles=cycles,
            backend="gpu",
            checker_payload_spec=pspec,
            checker_kind=ckind,
        )

    @staticmethod
    def _init_cov_buf(
        ctx: CudaContext,
        d_cov: ctypes.c_uint64,
        total_cov_bins: int,
        wit_base_u32: int,
        cov_u32_count: int,
    ) -> None:
        if cov_u32_count <= 0:
            ctx.zero_u32(d_cov, 1)
            return
        if wit_base_u32 > 0:
            ctx.zero_u32(d_cov, wit_base_u32)
        wit_words = 2 * total_cov_bins
        if wit_words > 0:
            ctx.fill_u32(ctypes.c_uint64(d_cov.value + wit_base_u32 * 4), wit_words, 0xFFFFFFFF)
        tail_off = wit_base_u32 + wit_words
        tail_words = cov_u32_count - tail_off
        if tail_words > 0:
            ctx.zero_u32(ctypes.c_uint64(d_cov.value + tail_off * 4), tail_words)

    def _grid_x(self, cb: _CompiledBench, instances: int) -> int:
        if cb.chosen_mode == "bitsliced":
            total_threads = (instances + 31) // 32
            return (total_threads + cb.resolved_bs - 1) // cb.resolved_bs
        if cb.chosen_mode == "warp-kway":
            inst_per_blk = cb.kway_meta["inst_per_blk"]
            return (instances + inst_per_blk - 1) // inst_per_blk
        return (instances + cb.resolved_bs - 1) // cb.resolved_bs


    def compile(
        self,
        *,
        backend: Literal["auto", "gpu", "cpu"] = "auto",
        kway: int = 2,
        out_dir: str | Path = ".rtljet_cache/bench",
        arch: str = "auto",
        device_id: int = 0,
        gpu_info: Any = None,
        fast_compile: bool = False,
        deadline: float | None = None,
        inspect_before_compile: bool = False,
        trace_fmt: Literal["vcd", "fst"] | None = None,
    ) -> CompiledBench:
        """Run compile-time plugin hooks, synthesize, compile, and return a reusable `CompiledBench`."""
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if backend not in ("auto", "gpu", "cpu"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'gpu', or 'cpu'")
        eff_backend: Literal["gpu", "cpu"] = "cpu" if backend == "cpu" else "gpu"
        if eff_backend == "gpu" and trace_fmt is not None:
            raise ValueError("trace_fmt is only supported on backend='cpu'")

        build_tb = self._clone_for_build()
        active_plugins = resolve_plugins(self._plugins, backend=eff_backend) if self._plugins else ()
        out_root = Path(out_dir).resolve()
        pctx = PluginContext(backend=eff_backend, mode=build_tb.mode, top=build_tb.top, out_dir=out_root)
        for p in active_plugins:
            p.on_bench_build(build_tb, pctx)

        vir = build_tb.lower()
        for p in active_plugins:
            vir = p.transform_vir(vir, pctx)
            if not isinstance(vir, VerificationIR):
                raise ValueError(
                    f"RTLJ_PLUGIN_INVALID: plugin '{p.name}'.transform_vir() must return a VerificationIR, "
                    f"got {type(vir).__name__}"
                )

        if eff_backend == "cpu":
            from rtljet.verify.cpu_runner import compile_bench_cpu

            pctx.mode = "word"
            plugin_fps = tuple((p.name, p.fingerprint()) for p in active_plugins)
            cpu_art = compile_bench_cpu(
                build_tb,
                vir,
                out_dir=out_root,
                trace_fmt=trace_fmt,
                deadline=deadline,
                inspect_before_compile=inspect_before_compile,
                plugin_fingerprints=plugin_fps,
            )
            for p in active_plugins:
                p.on_compiled(cpu_art.manifest_path, pctx)
            return CompiledBench(
                top=build_tb.top,
                backend="cpu",
                vir=vir,
                chosen_mode="cpu",
                manifest_path=cpu_art.manifest_path,
                artifact_hash=cpu_art.exe_hash,
                plugin_fingerprints=plugin_fps,
                trace_fmt=trace_fmt,
                runtime_param_layout=cpu_art.runtime_param_layout,
                total_runtime_params_u32=cpu_art.total_runtime_params_u32,
                ff_bits=cpu_art.ff_bits,
                comb_cells=cpu_art.comb_cells,
                cpu_exe_path=cpu_art.exe_path,
                cpu_artifact=cpu_art,
                clocks=getattr(cpu_art, "clocks", ()),
            )

        cb = build_tb._compile_bench(
            vir=vir,
            kway=kway,
            out_dir=out_root,
            arch=arch,
            device_id=device_id,
            gpu_info=gpu_info,
            fast_compile=fast_compile,
            deadline=deadline,
            inspect_before_compile=inspect_before_compile,
            active_plugins=active_plugins,
            plugin_ctx=pctx,
        )
        for p in active_plugins:
            p.on_compiled(cb.manifest_path, pctx)
        return cb

    def run(
        self,
        *,
        instances: int = 4096,
        cycles: int | None = None,
        frames: int | None = None,
        seed: int = 1,
        kway: int = 2,
        out_dir: str | Path = ".rtljet_cache/bench",
        arch: str = "auto",
        max_registers: int | str | None = "auto",
        device_id: int = 0,
        warmup: bool = False,
        return_sigs: bool = False,
        backend: Literal["auto", "gpu", "cpu"] = "auto",
        waveform: str | Path | None = None,
        waveform_instance: int = 0,
        num_threads: int = 1,
        fast_compile: bool = False,
        runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    ) -> BenchResult:
        """Lower to VerificationIR, compile once, and execute on GPU ('auto'|'gpu') or CPU ('cpu')."""
        if instances <= 0:
            raise ValueError("instances must be > 0")
        if cycles is not None and cycles <= 0:
            raise ValueError("cycles must be > 0")
        if frames is not None and frames <= 0:
            raise ValueError("frames must be > 0")
        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if num_threads <= 0:
            raise ValueError("num_threads must be > 0")
        if backend == "cpu" and waveform is not None and not (0 <= waveform_instance < instances):
            raise ValueError(f"waveform_instance={waveform_instance} out of range [0, {instances})")
        if backend not in ("auto", "gpu", "cpu"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'gpu', or 'cpu'")

        if backend != "cpu" and waveform is not None:
            raise ValueError(
                "waveform=... direct capture is supported on backend='cpu'; "
                "on GPU use res.first_fail.repro(waveform_out=...) or witness.repro(waveform_out=...)"
            )
        trace_fmt: Literal["vcd", "fst"] | None = None
        if backend == "cpu" and waveform is not None:
            trace_fmt = "fst" if Path(waveform).suffix.lower() == ".fst" else "vcd"

        cb = self.compile(
            backend=backend,
            kway=kway,
            out_dir=out_dir,
            arch=arch,
            device_id=device_id,
            fast_compile=fast_compile,
            trace_fmt=trace_fmt,
        )
        return cb.run(
            instances=instances,
            cycles=cycles,
            frames=frames,
            seed=seed,
            max_registers=max_registers,
            device_id=device_id,
            warmup=warmup,
            return_sigs=return_sigs,
            waveform=waveform,
            waveform_instance=waveform_instance,
            num_threads=num_threads,
            runtime_params=runtime_params,
            plugins=self._plugins,
            _orig_bench=self,
        )

    def _execute_compiled_on_ctx(
        self,
        cb: CompiledBench,
        ctx: CudaContext,
        *,
        instances: int,
        cycles: int,
        seed: int,
        max_registers: int | str | None = "auto",
        device_id: int = 0,
        warmup: bool = False,
        return_sigs: bool = False,
        runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
        scratch_pool: CudaScratchPool | None = None,
    ) -> BenchResult:
        """Execute a precompiled GPU `CompiledBench` on an existing `CudaContext`."""
        return _execute_compiled_gpu_on_ctx(
            cb,
            ctx,
            instances=instances,
            cycles=cycles,
            seed=seed,
            max_registers=max_registers,
            device_id=device_id,
            warmup=warmup,
            return_sigs=return_sigs,
            runtime_params=runtime_params,
            scratch_pool=scratch_pool,
        )


def _grid_x_for_cb(cb: CompiledBench, instances: int) -> int:
    if cb.chosen_mode == "bitsliced":
        total_threads = (instances + 31) // 32
        return (total_threads + cb.resolved_bs - 1) // cb.resolved_bs
    if cb.chosen_mode == "warp-kway":
        inst_per_blk = cb.kway_meta["inst_per_blk"]
        return (instances + inst_per_blk - 1) // inst_per_blk
    return (instances + cb.resolved_bs - 1) // cb.resolved_bs


def _decode_gpu_first_fail_record(
    cb: CompiledBench,
    f_host: list[int],
    *,
    seed: int,
    device_id: int,
    cycles: int | None = None,
    flat_runtime_params: tuple[int, ...] = (),
) -> BenchFailRecord | None:
    if not f_host or f_host[0] <= 0:
        return None
    cid = f_host[4]
    subcode = f_host[5]
    act_limbs = f_host[FAIL_HEADER_U32 : FAIL_HEADER_U32 + cb.max_fail_limbs]
    exp_limbs = f_host[FAIL_HEADER_U32 + cb.max_fail_limbs : FAIL_HEADER_U32 + 2 * cb.max_fail_limbs]
    pspec = cb.checker_payload_specs.get(cid)
    act_val, exp_val = decode_fail_payload(act_limbs, exp_limbs, pspec, subcode)
    meta = next((m for m in cb.checkers_meta if m.checker_id == cid), None)
    cname = meta.name if meta else f"checker_{cid}"
    ckind = meta.kind if meta else ""
    sub_txt = _FAIL_SUBCODES.get(subcode, f"subcode_{subcode}")
    detail = meta.detail if meta else cname
    reason = f"{detail} ({sub_txt})" if subcode != 0 else detail
    return BenchFailRecord(
        artifact_hash=cb.artifact_hash,
        instance_id=f_host[2],
        seed=seed,
        fail_cycle=f_host[3],
        checker_id=cid,
        checker_name=cname,
        subcode=subcode,
        actual=act_val,
        expected=exp_val,
        reason=reason,
        manifest_path=cb.manifest_path,
        device_id=device_id,
        cycles=cycles,
        backend="gpu",
        checker_payload_spec=pspec,
        checker_kind=ckind,
        runtime_params=flat_runtime_params,
        _vir=cb.vir,
    )


def _execute_compiled_gpu_on_ctx(
    cb: CompiledBench,
    ctx: CudaContext,
    *,
    instances: int,
    cycles: int,
    seed: int,
    max_registers: int | str | None = "auto",
    device_id: int = 0,
    warmup: bool = False,
    return_sigs: bool = False,
    runtime_params: Mapping[str, Sequence[int]] | Sequence[int] | None = None,
    scratch_pool: CudaScratchPool | None = None,
) -> BenchResult:
    """Execute a precompiled GPU `CompiledBench` on an existing `CudaContext` (optional `CudaScratchPool`)."""
    vir = cb.vir
    chosen_mode = cb.chosen_mode
    kname = cb.kname
    gpu_info = cb.gpu_info
    gpu_name = cb.gpu_name
    resolved_bs = cb.resolved_bs
    assert cb.ptx_path is not None and cb.run_matrix is not None
    ptx_path = cb.ptx_path
    manifest_path = cb.manifest_path
    artifact_hash = cb.artifact_hash
    run_matrix = cb.run_matrix
    total_cov_bins = cb.total_cov_bins
    witness_u32_offset = cb.witness_u32_offset
    cov_u32_count = cb.cov_u32_count
    total_metric_slots = cb.total_metric_slots
    fail_u32 = cb.fail_u32

    flat_rp, by_actor_rp = pack_runtime_params(
        cb.runtime_param_layout,
        runtime_params,
        total_u32=cb.total_runtime_params_u32,
    )

    n_cov = max(1, cov_u32_count)
    n_metrics = max(1, total_metric_slots)
    n_thresh = max(1, cb.total_runtime_params_u32)
    wave_inst = (
        compute_gmem_wave_instances(
            instances,
            resolved_bs,
            cb.gmem_mem_bytes_per_inst,
            gpu_info.l2_cache_bytes,
        )
        if (cb.gmem_mem_bytes_per_inst > 0 and chosen_mode == "word")
        else instances
    )
    wave_grid_x = _grid_x_for_cb(cb, wave_inst)
    fail_alloc_u32 = (wave_grid_x * fail_u32) if cb.fail_buf_layout == "per_block" else fail_u32

    local_budget = (
        max(cb.max_total_actor_bytes, DEFAULT_GPU_HARD_TOTAL_ACTOR_BYTES)
        if (vir.actors or any(c.model.state_bytes > 0 for c in vir.compares))
        else None
    )
    mod: ctypes.c_void_p | None = None
    jit_stats: dict[str, int] = {}
    owned_bufs: list[ctypes.c_uint64] = []
    failed_instances = 0
    fail_host: list[int] | None = None
    try:
        mod, jit_stats = Bench._load_bench_module(
            ctx,
            gpu_info,
            ptx_path,
            kname,
            resolved_bs,
            max_registers,
            local_mem_budget_bytes=local_budget,
        )
        fn = ctx.get_function(mod, kname)

        if scratch_pool is not None:
            d_sig = scratch_pool.ensure_u32("sig", instances)
            d_fail = scratch_pool.ensure_u32("fail", fail_alloc_u32)
            d_cov = scratch_pool.ensure_u32("cov", n_cov)
            d_thresh = scratch_pool.ensure_u32("thresh", n_thresh)
            d_metrics = scratch_pool.ensure_u64("metrics", n_metrics)
        else:
            d_sig = ctx.alloc_u32(instances)
            owned_bufs.append(d_sig)
            d_fail = ctx.alloc_u32(fail_alloc_u32)
            owned_bufs.append(d_fail)
            d_cov = ctx.alloc_u32(n_cov)
            owned_bufs.append(d_cov)
            d_thresh = ctx.alloc_u32(n_thresh)
            owned_bufs.append(d_thresh)
            d_metrics = ctx.alloc_u64(n_metrics)
            owned_bufs.append(d_metrics)

        d_gmem = ctypes.c_uint64(0)
        if cb.gmem_mem_bytes_per_inst > 0:
            wave_gmem_bytes = wave_grid_x * resolved_bs * cb.gmem_mem_bytes_per_inst
            if scratch_pool is not None:
                d_gmem = scratch_pool.ensure_bytes(
                    "gmem_mem",
                    wave_gmem_bytes,
                    bytes_per_inst=cb.gmem_mem_bytes_per_inst,
                    instances=wave_inst,
                    block_size=resolved_bs,
                )
            else:
                check_vram_budget(
                    ctx,
                    wave_gmem_bytes,
                    bytes_per_inst=cb.gmem_mem_bytes_per_inst,
                    instances=wave_inst,
                    block_size=resolved_bs,
                )
                d_gmem = ctx.alloc_bytes(wave_gmem_bytes)
                owned_bufs.append(d_gmem)

        d_mem_init = ctypes.c_uint64(0)
        if cb.mem_init_bytes > 0:
            d_mem_init = ctx.alloc_bytes(cb.mem_init_bytes)
            owned_bufs.append(d_mem_init)
            ctx.htod_bytes(d_mem_init, cb.mem_init_blob)

        def _launch_bench_wave(inst_offset: int, wave_n: int) -> tuple[float, int]:
            w_grid = _grid_x_for_cb(cb, wave_n)
            w_fail_u32 = (w_grid * fail_u32) if cb.fail_buf_layout == "per_block" else fail_u32
            ctx.zero_u32(d_fail, w_fail_u32)
            if cb.gmem_mem_bytes_per_inst > 0:
                w_gmem = w_grid * resolved_bs * cb.gmem_mem_bytes_per_inst
                ctx.zero_bytes(d_gmem, w_gmem)
            wa0 = ctypes.c_uint32(inst_offset + wave_n)
            wa1 = ctypes.c_uint32(cycles)
            wa2 = ctypes.c_uint32(seed & 0xFFFFFFFF)
            wa3 = ctypes.c_uint64(d_sig.value + inst_offset * 4)
            wa4 = ctypes.c_uint64(d_fail.value)
            wa5 = ctypes.c_uint64(d_cov.value)
            wa6 = ctypes.c_uint32(inst_offset)
            wa7 = ctypes.c_uint32(0xFFFFFFFF)
            wa8 = ctypes.c_uint64(0)
            wa9 = ctypes.c_uint64(d_thresh.value)
            wa10 = ctypes.c_uint64(d_metrics.value)
            w_arg_list = [
                ctypes.addressof(wa0),
                ctypes.addressof(wa1),
                ctypes.addressof(wa2),
                ctypes.addressof(wa3),
                ctypes.addressof(wa4),
                ctypes.addressof(wa5),
                ctypes.addressof(wa6),
                ctypes.addressof(wa7),
                ctypes.addressof(wa8),
                ctypes.addressof(wa9),
                ctypes.addressof(wa10),
            ]
            if cb.gmem_mem_bytes_per_inst > 0:
                wa11 = ctypes.c_uint64(d_gmem.value)
                w_arg_list.append(ctypes.addressof(wa11))
            if cb.mem_init_bytes > 0:
                wa12 = ctypes.c_uint64(d_mem_init.value)
                w_arg_list.append(ctypes.addressof(wa12))
            w_ms = ctx.launch_and_time(fn, w_grid, resolved_bs, tuple(w_arg_list))
            return w_ms, w_grid

        ctx.zero_u32(d_thresh, n_thresh)
        if flat_rp:
            ctx.htod_u32(d_thresh, flat_rp)
        if warmup:
            Bench._init_cov_buf(ctx, d_cov, total_cov_bins, witness_u32_offset, cov_u32_count)
            ctx.zero_u64(d_metrics, n_metrics)
            _launch_bench_wave(0, min(instances, wave_inst))

        Bench._init_cov_buf(ctx, d_cov, total_cov_bins, witness_u32_offset, cov_u32_count)
        ctx.zero_u64(d_metrics, n_metrics)
        elapsed_ms = 0.0
        best_fail_key: int | None = None
        for inst_offset in range(0, instances, wave_inst):
            wave_n = min(wave_inst, instances - inst_offset)
            w_ms, w_grid = _launch_bench_wave(inst_offset, wave_n)
            elapsed_ms += w_ms
            w_fail_u32 = (w_grid * fail_u32) if cb.fail_buf_layout == "per_block" else fail_u32
            raw_fail_w = ctx.dtoh_u32(d_fail, w_fail_u32)
            if cb.fail_buf_layout == "per_block":
                w_failed, w_rec = _reduce_block_fail_recs(raw_fail_w, w_grid, fail_u32)
            else:
                w_failed = int(raw_fail_w[0]) if raw_fail_w else 0
                w_rec = raw_fail_w if w_failed > 0 else None
            failed_instances += w_failed
            if w_rec is not None and len(w_rec) >= 4:
                w_key = ((int(w_rec[3]) & 0xFFFFFFFF) << 32) | (int(w_rec[2]) & 0xFFFFFFFF)
                if best_fail_key is None or w_key < best_fail_key:
                    best_fail_key = w_key
                    fail_host = w_rec

        cov_host = ctx.dtoh_u32(d_cov, cov_u32_count) if cov_u32_count > 0 else []
        metrics_host = ctx.dtoh_u64(d_metrics, n_metrics) if total_metric_slots > 0 else []
        sigs_host: tuple[int, ...] | None = (
            tuple(int(x) for x in ctx.dtoh_u32(d_sig, instances)) if return_sigs else None
        )
    finally:
        for buf in reversed(owned_bufs):
            if buf.value:
                try:
                    ctx.free(buf)
                except Exception:
                    pass
        if mod is not None:
            try:
                ctx.unload_module(mod)
            except Exception:
                pass

    first_fail = (
        _decode_gpu_first_fail_record(
            cb,
            fail_host,
            seed=seed,
            device_id=device_id,
            cycles=cycles,
            flat_runtime_params=flat_rp,
        )
        if fail_host is not None
        else None
    )

    cov_result: dict[str, dict[str, int]] = {}
    witnesses_result: dict[str, dict[str, CoverageWitness]] = {}
    cov_by_name = {c.name: c for c in vir.coverpoints}

    def _decode_witness(cover_name: str, bin_name: str, bidx: int) -> None:
        w_off = witness_u32_offset + 2 * bidx
        if w_off + 2 <= len(cov_host):
            w_inst = int(cov_host[w_off])
            w_cyc = int(cov_host[w_off + 1])
            if not (w_inst == 0xFFFFFFFF and w_cyc == 0xFFFFFFFF):
                witnesses_result.setdefault(cover_name, {})[bin_name] = CoverageWitness(
                    cover_name=cover_name,
                    bin_name=bin_name,
                    bin_index=bidx,
                    cycle=w_cyc,
                    instance_id=w_inst,
                    seed=seed,
                    artifact_hash=artifact_hash,
                    mode=chosen_mode,
                    manifest_path=manifest_path,
                    device_id=device_id,
                    cycles=cycles,
                    backend="gpu",
                    runtime_params=flat_rp,
                    _vir=vir,
                )

    cursor = 0
    for cov in vir.coverpoints:
        bmap: dict[str, int] = {}
        for b in cov.bins:
            bmap[b.label] = cov_host[cursor]
            _decode_witness(cov.name, b.label, cursor)
            cursor += 1
        cov_result[cov.name] = bmap
    for cr in vir.crosses:
        ca = cov_by_name[cr.cov_a]
        cov_b_ir = cov_by_name[cr.cov_b]
        bmap = {}
        for ba in ca.bins:
            for bb in cov_b_ir.bins:
                blabel = f"{ba.label}x{bb.label}"
                bmap[blabel] = cov_host[cursor]
                _decode_witness(cr.name, blabel, cursor)
                cursor += 1
        cov_result[cr.name] = bmap
    for cname in cb.rtl_cover_names:
        if cursor < total_cov_bins:
            cov_result[f"rtl_cover:{cname}"] = {"hit": cov_host[cursor]}
            _decode_witness(f"rtl_cover:{cname}", "hit", cursor)
            cursor += 1
    for pname in cb.rtl_print_names:
        if cursor < total_cov_bins:
            cov_result[f"rtl_print:{pname}"] = {"hit": cov_host[cursor]}
            _decode_witness(f"rtl_print:{pname}", "hit", cursor)
            cursor += 1

    eff_assertions: dict[str, dict[str, int | bool]] = {}
    eff_compares: dict[str, dict[str, int | bool]] = {}
    eff_drivers: dict[str, dict[str, int]] = {}
    red_flags: list[str] = []

    a_base = 0
    for ai, asrt in enumerate(vir.assertions):
        en_cnt = int(metrics_host[a_base + ai]) if (a_base + ai) < len(metrics_host) else 0
        never_en = en_cnt == 0
        eff_assertions[asrt.name] = {"enabled": en_cnt, "never_enabled": never_en}
        if never_en:
            red_flags.append(f"assertion '{asrt.name}' was never_enabled (EN=0 across all instances/cycles)")

    c_base = a_base + len(vir.assertions)
    for ci, cmp_ir in enumerate(vir.compares):
        off = c_base + ci * 4
        if off + 3 < len(metrics_host):
            c_gen, c_acc, c_cmp, c_pend = (
                int(metrics_host[off]),
                int(metrics_host[off + 1]),
                int(metrics_host[off + 2]),
                int(metrics_host[off + 3]),
            )
        else:
            c_gen = c_acc = c_cmp = c_pend = 0
        c_vac = c_cmp == 0
        c_leak = c_pend > 0 and (c_cmp == 0 or c_pend * 2 >= c_gen)
        eff_compares[cmp_ir.name] = {
            "generated": c_gen,
            "accepted": c_acc,
            "compared": c_cmp,
            "pending": c_pend,
            "vacuous": c_vac,
            "pending_leak": c_leak,
        }
        if c_vac:
            red_flags.append(f"compare '{cmp_ir.name}' compared=0 (generated={c_gen}, pending={c_pend})")
        elif c_leak:
            red_flags.append(f"compare '{cmp_ir.name}' pending queue stuck (pending={c_pend}, generated={c_gen})")

    d_base = c_base + len(vir.compares) * 4
    for di, drv in enumerate(vir.stream_drivers):
        off = d_base + di * 2
        if off + 1 < len(metrics_host):
            d_gen, d_acc = int(metrics_host[off]), int(metrics_host[off + 1])
        else:
            d_gen = d_acc = 0
        eff_drivers[drv.name] = {"generated": d_gen, "accepted": d_acc}

    ml = cb.metric_layout or MetricLayout.from_vir(vir, num_rtl_asserts=len(cb.rtl_assert_names))
    ra_base = ml.rtl_asserts_offset
    for ri, aname in enumerate(cb.rtl_assert_names):
        en_cnt = int(metrics_host[ra_base + ri]) if (ra_base + ri) < len(metrics_host) else 0
        never_en = en_cnt == 0
        key = f"rtl_assert:{aname}"
        eff_assertions[key] = {"enabled": en_cnt, "never_enabled": never_en}
        if never_en:
            red_flags.append(f"RTL assertion '{aname}' was never_enabled (EN=0 across all valid instances/cycles)")

    for aname, site_name, slot_idx in ml.actor_check_offsets:
        en_cnt = int(metrics_host[slot_idx]) if slot_idx < len(metrics_host) else 0
        never_en = en_cnt == 0
        key = f"{aname}.{site_name}"
        eff_assertions[key] = {"enabled": en_cnt, "never_enabled": never_en}
        if never_en:
            red_flags.append(f"actor check '{key}' was never_enabled (0 hits across all valid instances/cycles)")

    actor_metrics: dict[str, dict[str, int]] = {}
    for aname, mname, slot_idx in ml.actor_metric_offsets:
        val = int(metrics_host[slot_idx]) if slot_idx < len(metrics_host) else 0
        actor_metrics.setdefault(aname, {})[mname] = val

    effectiveness = EffectivenessReport(
        assertions=eff_assertions,
        compares=eff_compares,
        drivers=eff_drivers,
        has_vacuous=(len(red_flags) > 0),
        red_flags=tuple(red_flags),
    )

    line_cov_report: LineCoverageReport | None = None
    if vir.enable_line_coverage:
        l_off = cb.line_cov_u32_offset
        l_cnt = cb.line_cov_u32_count
        l_words = cov_host[l_off : l_off + l_cnt] if l_cnt > 0 else []
        line_cov_report = build_line_coverage_report_from_bitmap(cb.line_probes, l_words)

    return BenchResult(
        module=cb.top,
        mode=chosen_mode,
        artifact_hash=artifact_hash,
        passed=(failed_instances == 0),
        total_instances=instances,
        total_cycles=instances * cycles,
        seed=seed,
        elapsed_ms=elapsed_ms,
        failed_instances=failed_instances,
        first_fail=first_fail,
        coverage=cov_result,
        manifest_path=manifest_path,
        gpu_name=gpu_name,
        jit_registers=jit_stats.get("registers", 0),
        jit_spill_bytes=jit_stats.get("effective_spill", jit_stats.get("local_bytes", 0)),
        valid_samples=True,
        prng_streams=run_matrix.consumption_report(instances, cycles),
        effectiveness=effectiveness,
        witnesses=witnesses_result,
        backend="gpu",
        output_sigs=sigs_host,
        ff_bits=cb.ff_bits,
        comb_cells=cb.comb_cells,
        actor_metrics=actor_metrics,
        runtime_params=by_actor_rp,
        line_coverage=line_cov_report,
        _vir=vir,
    )
