"""Inter-warp K-way partitioning backend tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtljet.compiler import compile_design, emit_warp_kway_ir
from rtljet.frontend.netlist import load_yosys_json
from rtljet.frontend.yosys import find_yosys, synthesize_design
from rtljet.toolchain import find_tool

COUPLED_FSM_SV = """
module coupled_pipes (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [15:0] x,
    input  logic [15:0] y,
    output logic [15:0] out_a,
    output logic [15:0] out_b,
    output logic [15:0] out_c,
    output logic [15:0] out_d
);
    logic [15:0] r0, r1, r2, r3, r4, r5, r6, r7;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            r0 <= 16'h1111; r1 <= 16'h2222; r2 <= 16'h3333; r3 <= 16'h4444;
            r4 <= 16'h5555; r5 <= 16'h6666; r6 <= 16'h7777; r7 <= 16'h8888;
        end else begin
            r0 <= (r0 + x) ^ r7;
            r1 <= (r1 ^ r0) + y;
            r2 <= (r2 + r1) ^ x;
            r3 <= (r3 ^ r2) + r0;
            r4 <= (r4 + r3) ^ y;
            r5 <= (r5 ^ r4) + r2;
            r6 <= (r6 + r5) ^ x;
            r7 <= (r7 ^ r6) + r4;
        end
    end
    assign out_a = r0 ^ r1;
    assign out_b = r2 + r3;
    assign out_c = r4 ^ r5;
    assign out_d = r6 + r7;
endmodule
"""

_HAS_YOSYS = bool(find_yosys())
_HAS_YOSYS_LLVM = bool(_HAS_YOSYS and find_tool("opt") and find_tool("llc"))


def test_unsupported_bitsliced_dff_and_double_buffered_sh_sig(tmp_path: Path) -> None:
    bs_json = {
        "modules": {
            "bs_mod": {
                "ports": {
                    "clk": {"direction": "input", "bits": [2]},
                    "rst_n": {"direction": "input", "bits": [3]},
                    "d": {"direction": "input", "bits": [4]},
                    "q": {"direction": "output", "bits": [5]},
                },
                "cells": {
                    "$dff0": {
                        "type": "$_SDFF_PN0_",
                        "parameters": {},
                        "connections": {"C": [2], "R": [3], "D": [4], "Q": [5]},
                    }
                },
            }
        }
    }
    jp = tmp_path / "bs.json"
    jp.write_text(json.dumps(bs_json), encoding="utf-8")
    nl = load_yosys_json(jp, top="bs_mod")
    with pytest.raises(ValueError):
        emit_warp_kway_ir(nl, k=2)

    w_json = {
        "modules": {
            "w_mod": {
                "ports": {
                    "clk": {"direction": "input", "bits": [2]},
                    "d": {"direction": "input", "bits": [3]},
                    "q": {"direction": "output", "bits": [4]},
                },
                "cells": {
                    "$dff0": {
                        "type": "$dff",
                        "parameters": {"CLK_POLARITY": 1, "WIDTH": 1},
                        "connections": {"CLK": [2], "D": [3], "Q": [4]},
                    }
                },
            }
        }
    }
    wjp = tmp_path / "w.json"
    wjp.write_text(json.dumps(w_json), encoding="utf-8")
    wnl = load_yosys_json(wjp, top="w_mod")
    emit_res, meta = emit_warp_kway_ir(wnl, k=2)
    assert meta["cut_words"] == 0
    assert "@sh_sig = internal addrspace(3) global [2 x [2 x [64 x i32]]]" in emit_res.llvm_ir


@pytest.mark.skipif(not _HAS_YOSYS, reason="Requires yosys")
def test_invalid_kway_and_block_size_rejected(tmp_path: Path) -> None:
    sv = tmp_path / "coupled_pipes.sv"
    sv.write_text(COUPLED_FSM_SV, encoding="utf-8")
    sres = synthesize_design([sv], "coupled_pipes", tmp_path / "synth", mode="word")
    nl = load_yosys_json(sres.netlist_path, top="coupled_pipes")

    with pytest.raises(ValueError):
        emit_warp_kway_ir(nl, k=3)
    with pytest.raises(ValueError):
        emit_warp_kway_ir(nl, k=4, block_size=64)  # < 32 * 4
    with pytest.raises(ValueError):
        emit_warp_kway_ir(nl, k=2, block_size=2048)  # > 1024


@pytest.mark.skipif(not _HAS_YOSYS_LLVM, reason="Requires yosys + LLVM (opt/llc)")
def test_warp_kway_compiles_k2_and_k4_to_ptx(tmp_path: Path) -> None:
    sv = tmp_path / "coupled_pipes.sv"
    sv.write_text(COUPLED_FSM_SV, encoding="utf-8")
    for k in (2, 4):
        art = compile_design(
            [sv],
            top="coupled_pipes",
            out_dir=tmp_path / f"k{k}",
            mode="warp-kway",
            kway=k,
            arch="sm_89",
        )
        assert art.mode == "warp-kway"
        assert art.stats["kway"] == k
        assert art.stats["cut_words"] > 0
        assert art.ptx.is_file()
