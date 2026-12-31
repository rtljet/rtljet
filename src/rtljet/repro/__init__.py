"""Verilator single-seed waveform reproducer, parity checker, GPU .tape replayer, diff, and minimization."""

from __future__ import annotations

from rtljet.repro.diff import PortMismatch, TapeDiffResult, diff_tape_rtl
from rtljet.repro.minimize import (
    TapeMinimizeResult,
    make_cpu_actor_predicate,
    make_diff_predicate,
    make_verilator_assert_predicate,
    minimize_tape,
)
from rtljet.repro.tape import (
    TapeHeader,
    TapePortSchema,
    TapeReproResult,
    export_gpu_tape,
    read_tape,
    replay_tape_verilator,
    reproduce_from_tape,
    write_tape,
)
from rtljet.repro.verilator import ParityReport, ReproResult, reproduce_seed, verify_parity

__all__ = [
    "ParityReport",
    "PortMismatch",
    "ReproResult",
    "TapeDiffResult",
    "TapeHeader",
    "TapeMinimizeResult",
    "TapePortSchema",
    "TapeReproResult",
    "diff_tape_rtl",
    "export_gpu_tape",
    "make_cpu_actor_predicate",
    "make_diff_predicate",
    "make_verilator_assert_predicate",
    "minimize_tape",
    "read_tape",
    "replay_tape_verilator",
    "reproduce_from_tape",
    "reproduce_seed",
    "verify_parity",
    "write_tape",
]
