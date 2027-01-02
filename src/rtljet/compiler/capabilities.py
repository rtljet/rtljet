"""Single-source-of-truth feature capability matrix across RTLJet GPU backends."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

SUPPORTED_WORD_COMB_TYPES = frozenset({
    "$lut", "$pos", "$neg", "$add", "$sub", "$mul", "$and", "$or", "$xor", "$xnor",
    "$shl", "$sshl", "$shr", "$sshr", "$shift", "$shiftx",
    "$eq", "$ne", "$eqx", "$nex", "$lt", "$le", "$gt", "$ge",
    "$logic_and", "$logic_or", "$logic_not",
    "$reduce_or", "$reduce_bool", "$reduce_and", "$reduce_xor", "$reduce_xnor",
    "$not", "$mux", "$pmux", "$slice", "$concat",
})


@dataclass(frozen=True)
class BackendCapabilities:
    mode: str
    random_init: bool
    input_constraints: bool
    mid_reset_prob: bool
    tape_repro: bool
    rtl_formal_cells: bool
    actors: bool = False
    line_coverage: bool = False
    multi_clock: bool = False

    def supports(self, feature: str) -> bool:
        try:
            return bool(getattr(self, feature))
        except AttributeError as exc:
            raise ValueError(f"Unknown backend capability feature: {feature!r}") from exc

    def unsupported_features(self, requested: Iterable[str]) -> tuple[str, ...]:
        return tuple(f for f in requested if not self.supports(f))

    def to_dict(self) -> dict[str, bool]:
        return {
            "random_init": self.random_init,
            "input_constraints": self.input_constraints,
            "mid_reset_prob": self.mid_reset_prob,
            "tape_repro": self.tape_repro,
            "rtl_formal_cells": self.rtl_formal_cells,
            "actors": self.actors,
            "line_coverage": self.line_coverage,
            "multi_clock": self.multi_clock,
        }


CAPABILITY_FEATURES: tuple[str, ...] = (
    "random_init",
    "input_constraints",
    "mid_reset_prob",
    "tape_repro",
    "rtl_formal_cells",
    "actors",
    "line_coverage",
    "multi_clock",
)

BACKEND_CAPABILITIES: dict[str, BackendCapabilities] = {
    "word": BackendCapabilities(
        mode="word",
        random_init=True,
        input_constraints=True,
        mid_reset_prob=True,
        tape_repro=True,
        rtl_formal_cells=True,
        actors=True,
        line_coverage=True,
        multi_clock=True,
    ),
    "bitsliced": BackendCapabilities(
        mode="bitsliced",
        random_init=True,
        input_constraints=False,
        mid_reset_prob=False,
        tape_repro=True,
        rtl_formal_cells=True,
        actors=False,
        line_coverage=False,
        multi_clock=False,
    ),
    "warp-kway": BackendCapabilities(
        mode="warp-kway",
        random_init=False,
        input_constraints=False,
        mid_reset_prob=False,
        tape_repro=True,
        rtl_formal_cells=True,
        actors=False,
        line_coverage=False,
        multi_clock=False,
    ),
}


def get_backend_capabilities(mode: str) -> BackendCapabilities:
    caps = BACKEND_CAPABILITIES.get(mode)
    if caps is None:
        raise ValueError(f"Unsupported backend mode: {mode!r}")
    return caps


def requested_features(
    *,
    random_init: bool = False,
    input_constraints: bool = False,
    mid_reset_prob: float | bool = False,
    tape_repro: bool = False,
    rtl_formal_cells: bool = False,
    actors: bool = False,
    line_coverage: bool = False,
    multi_clock: bool = False,
) -> tuple[str, ...]:
    reqs: list[str] = []
    if random_init:
        reqs.append("random_init")
    if input_constraints:
        reqs.append("input_constraints")
    if isinstance(mid_reset_prob, bool):
        if mid_reset_prob:
            reqs.append("mid_reset_prob")
    else:
        mrp = float(mid_reset_prob)
        if not math.isfinite(mrp) or mrp < 0.0 or mrp >= 1.0:
            raise ValueError(f"mid_reset_prob must be finite and in [0.0, 1.0), got {mid_reset_prob!r}")
        if mrp > 0.0:
            reqs.append("mid_reset_prob")
    if tape_repro:
        reqs.append("tape_repro")
    if rtl_formal_cells:
        reqs.append("rtl_formal_cells")
    if actors:
        reqs.append("actors")
    if line_coverage:
        reqs.append("line_coverage")
    if multi_clock:
        reqs.append("multi_clock")
    return tuple(reqs)


def supports_features(mode: str, features: Iterable[str]) -> bool:
    return not get_backend_capabilities(mode).unsupported_features(features)


def validate_backend_features(mode: str, features: Iterable[str]) -> None:
    missing = get_backend_capabilities(mode).unsupported_features(features)
    if missing:
        feat_str = ", ".join(missing)
        alt_modes = [m for m, c in BACKEND_CAPABILITIES.items() if not c.unsupported_features(missing)]
        hint = f"use mode='{alt_modes[0]}' or mode='auto'" if alt_modes else "no backend supports all requested features"
        prefix = "RTLJ_MULTI_CLOCK_UNSUPPORTED: " if "multi_clock" in missing else ""
        raise ValueError(f"{prefix}Backend '{mode}' does not support {feat_str}; {hint}.")


def capability_matrix_dict() -> dict[str, dict[str, bool]]:
    return {mode: caps.to_dict() for mode, caps in BACKEND_CAPABILITIES.items()}


CUDA_STATIC_SMEM_LIMIT_BYTES = 49152  # 48 KiB


def mem_elem_bytes(width: int) -> int:
    """Return compact storage element size in bytes (1, 2, or 4) for a $mem_v2 width <= 32."""
    if width <= 8:
        return 1
    if width <= 16:
        return 2
    return 4


@dataclass(frozen=True)
class MemStoragePlan:
    storage: str  # "smem" or "gmem"
    elem_bytes: int  # 1, 2, or 4
    smem_bytes: int  # >0 if storage == "smem", else 0
    gmem_byte_offset: int  # per-instance byte offset in GMEM scratch (4-byte aligned), 0 if smem
    gmem_bytes_per_inst: int  # size * elem_bytes if storage == "gmem", else 0


def plan_mem_v2_storage(
    mem_sizes_and_widths: Sequence[tuple[int, int]],
    *,
    block_size: int,
    base_shmem_bytes: int = 0,
    smem_budget_bytes: int = CUDA_STATIC_SMEM_LIMIT_BYTES,
) -> tuple[list[MemStoragePlan], int, int]:
    """SMEM-first (smallest-first greedy) + GMEM spill planner for $mem_v2 cells.

    Returns (plans_in_mem_order, total_mem_shmem_bytes, gmem_mem_bytes_per_inst).
    """
    n = len(mem_sizes_and_widths)
    if n == 0:
        return [], 0, 0

    elem_sizes = [mem_elem_bytes(w) for _, w in mem_sizes_and_widths]
    # Round each SMEM global up to 8-byte alignment to conservatively account for inter-global SMEM padding
    cand_smem = [((sz * block_size * eb) + 7) & ~7 for (sz, _), eb in zip(mem_sizes_and_widths, elem_sizes)]

    used_smem = (base_shmem_bytes + 7) & ~7 if base_shmem_bytes > 0 else 0
    storage_choice = ["gmem"] * n
    for idx in sorted(range(n), key=lambda i: (cand_smem[i], i)):
        if used_smem + cand_smem[idx] <= smem_budget_bytes:
            storage_choice[idx] = "smem"
            used_smem += cand_smem[idx]

    gmem_cursor = 0
    plans: list[MemStoragePlan] = []
    total_mem_shmem = 0
    for i, (sz, _w) in enumerate(mem_sizes_and_widths):
        eb = elem_sizes[i]
        if storage_choice[i] == "smem":
            total_mem_shmem += cand_smem[i]
            plans.append(MemStoragePlan("smem", eb, cand_smem[i], 0, 0))
        else:
            gmem_cursor = (gmem_cursor + 3) & ~3
            raw_bytes = sz * eb
            plans.append(MemStoragePlan("gmem", eb, 0, gmem_cursor, raw_bytes))
            gmem_cursor += raw_bytes

    gmem_bytes_per_inst = ((gmem_cursor + 3) & ~3) if gmem_cursor > 0 else 0
    return plans, total_mem_shmem, gmem_bytes_per_inst
