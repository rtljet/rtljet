"""LLVM NVPTX64 compiler backends (32-way bit-sliced, word-level, and inter-warp K-way)."""

from __future__ import annotations

from rtljet.compiler.bitsliced import EmitResult, emit_bitsliced_ir
from rtljet.compiler.nvptx import (
    CompileArtifacts,
    assemble_ptx_to_cubin,
    compile_design,
    compile_ir_to_ptx,
)
from rtljet.compiler.prng import StreamMatrix
from rtljet.compiler.stimulus import InputConstraint
from rtljet.compiler.warp_kway import emit_warp_kway_ir
from rtljet.compiler.word import emit_word_ir

__all__ = [
    "CompileArtifacts",
    "EmitResult",
    "InputConstraint",
    "StreamMatrix",
    "assemble_ptx_to_cubin",
    "compile_design",
    "compile_ir_to_ptx",
    "emit_bitsliced_ir",
    "emit_warp_kway_ir",
    "emit_word_ir",
]
