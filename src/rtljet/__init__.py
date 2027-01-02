"""RTLJet: GPU-Accelerated Batch RTL Simulation & Python-Native Parallel Verification Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from rtljet import compiler, frontend, repro, runtime, stdlib, toolchain, verify
from rtljet.compiler import InputConstraint, compile_design
from rtljet.frontend import inspect_design
from rtljet.runtime import CompiledSimulation, detect_gpu, run_batch
from rtljet.verify import (
    ActorModel,
    Array,
    Bench,
    RandomBits,
    RandomWords,
    RefModel,
    State,
    await_until,
    bfm,
    check,
    check_eq,
    comb,
    debug_log,
    i8,
    i16,
    i32,
    i64,
    record_metric,
    ref_model,
    seq_task,
    sequencer,
    tick,
    u1,
    u8,
    u16,
    u32,
    u64,
)

__version__ = "0.2.0"


def compile(
    sources: str | Path | Sequence[str | Path] = (),
    *,
    top: str | None = None,
    out_dir: str | Path = ".rtljet_cache",
    mode: str = "auto",
    arch: str = "auto",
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
    clock_port: str | None = None,
    clock_aliases: Mapping[str, str] | None = None,
    reset_port: str | None = None,
    reset_aliases: Mapping[str, str] | None = None,
    reset_active_low: bool | None = None,
    reset_cycles: int = 2,
    kway: int | None = None,
    block_size: int | None = None,
    emit_cubin: bool = False,
    input_constraints: Mapping[str, InputConstraint] | None = None,
    mid_reset_prob: float = 0.0,
    random_init: bool = False,
) -> CompiledSimulation:
    """Compile Verilog/SV sources (or filelists / Yosys JSON) and return a runnable CompiledSimulation."""
    src_list = [sources] if isinstance(sources, (str, Path)) else list(sources)
    art = compile_design(
        src_list,
        top=top,
        out_dir=out_dir,
        mode=mode,
        arch=arch,
        include_dirs=include_dirs,
        defines=defines,
        lib_dirs=lib_dirs,
        lib_exts=lib_exts,
        params=params,
        filelists=filelists,
        filelists_rel=filelists_rel,
        ordered_filelists=ordered_filelists,
        frontend=frontend,
        synthesis_define=synthesis_define,
        ignore_assertions=ignore_assertions,
        clock_port=clock_port,
        clock_aliases=clock_aliases,
        reset_port=reset_port,
        reset_aliases=reset_aliases,
        reset_active_low=reset_active_low,
        reset_cycles=reset_cycles,
        kway=kway,
        block_size=block_size,
        emit_cubin=emit_cubin,
        input_constraints=input_constraints,
        mid_reset_prob=mid_reset_prob,
        random_init=random_init,
    )
    return CompiledSimulation(art.manifest, block_size=art.stats["block_size"])


run = run_batch

__all__ = [
    "ActorModel",
    "Array",
    "Bench",
    "InputConstraint",
    "RandomBits",
    "RandomWords",
    "RefModel",
    "State",
    "__version__",
    "await_until",
    "bfm",
    "check",
    "check_eq",
    "comb",
    "compile",
    "compiler",
    "debug_log",
    "detect_gpu",
    "frontend",
    "i16",
    "i32",
    "i64",
    "i8",
    "inspect_design",
    "record_metric",
    "ref_model",
    "repro",
    "run",
    "runtime",
    "seq_task",
    "sequencer",
    "stdlib",
    "tick",
    "toolchain",
    "u1",
    "u16",
    "u32",
    "u64",
    "u8",
    "verify",
]
