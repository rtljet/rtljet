"""Compiler unit and integration tests for RTLJet NVPTX64 backends and `rtljet compile` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtljet.cli import main as cli_main
from rtljet.compiler import InputConstraint, compile_design, emit_bitsliced_ir, emit_word_ir
from rtljet.compiler.nvptx import audit_gpu_opt_ir
from rtljet.frontend.netlist import load_yosys_json
from rtljet.frontend.yosys import find_yosys
from rtljet.toolchain import find_tool

COUNTER_SV = """
module toy_counter (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] step,
    output logic [7:0] count
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            count <= 8'h00;
        else if (en)
            count <= count + step;
    end
endmodule
"""

SIMPLE_BITSLICED_JSON = {
    "modules": {
        "toy_lut": {
            "ports": {
                "clk": {"direction": "input", "bits": [2]},
                "rst_n": {"direction": "input", "bits": [3]},
                "a": {"direction": "input", "bits": [4]},
                "b": {"direction": "input", "bits": [5]},
                "q": {"direction": "output", "bits": [6]},
            },
            "cells": {
                "$lut0": {
                    "type": "$lut",
                    "parameters": {"WIDTH": 3, "LUT": "10010110"},
                    "connections": {"A": [4, 5, 6], "Y": [7]},
                },
                "$dff0": {
                    "type": "$_SDFF_PN0_",
                    "parameters": {},
                    "connections": {"C": [2], "R": [3], "D": [7], "Q": [6]},
                },
            },
        }
    }
}

SIMPLE_WORD_JSON = {
    "modules": {
        "toy_word": {
            "ports": {
                "clk": {"direction": "input", "bits": [2]},
                "rst_n": {"direction": "input", "bits": [3]},
                "en": {"direction": "input", "bits": [4]},
                "d": {"direction": "input", "bits": [5, 6, 7, 8]},
                "q": {"direction": "output", "bits": [9, 10, 11, 12]},
            },
            "cells": {
                "$add0": {
                    "type": "$add",
                    "parameters": {"A_SIGNED": 0, "B_SIGNED": 0, "A_WIDTH": 4, "B_WIDTH": 4, "Y_WIDTH": 4},
                    "connections": {"A": [9, 10, 11, 12], "B": [5, 6, 7, 8], "Y": [13, 14, 15, 16]},
                },
                "$sdffe0": {
                    "type": "$sdffe",
                    "parameters": {
                        "CLK_POLARITY": 1,
                        "EN_POLARITY": 1,
                        "SRST_POLARITY": 0,
                        "SRST_VALUE": "0000",
                        "WIDTH": 4,
                    },
                    "connections": {
                        "CLK": [2],
                        "EN": [4],
                        "SRST": [3],
                        "D": [13, 14, 15, 16],
                        "Q": [9, 10, 11, 12],
                    },
                },
            },
        }
    }
}

_HAS_LLVM = bool(find_tool("opt") and find_tool("llc"))
_HAS_YOSYS_LLVM = bool(find_yosys() and _HAS_LLVM)


def test_bitsliced_json_to_ptx(tmp_path: Path) -> None:
    jpath = tmp_path / "toy_lut.json"
    jpath.write_text(json.dumps(SIMPLE_BITSLICED_JSON), encoding="utf-8")
    nl = load_yosys_json(jpath)
    st = nl.stats()
    assert st.is_bitsliced_netlist is True
    assert st.recommended_mode == "bitsliced"

    res = emit_bitsliced_ir(nl)
    assert "lop3.b32" in res.llvm_ir
    assert res.lop3_count > 0

    if _HAS_LLVM:
        art = compile_design([jpath], out_dir=tmp_path / "out", mode="auto", arch="sm_89")
        assert art.mode == "bitsliced"
        ptx_text = art.ptx.read_text(encoding="utf-8")
        assert ".entry rtljet_sim_batch" in ptx_text
        assert "lop3.b32" in ptx_text
        assert art.manifest.is_file()


def test_word_json_to_ptx(tmp_path: Path) -> None:
    jpath = tmp_path / "toy_word.json"
    jpath.write_text(json.dumps(SIMPLE_WORD_JSON), encoding="utf-8")
    nl = load_yosys_json(jpath)
    res = emit_word_ir(nl, enable_pack=True, enable_shmem=True)
    assert res.pack_words == 1
    assert res.uniform_pack_words == 1
    assert "@rtljet_sim_batch" in res.llvm_ir

    if _HAS_LLVM:
        art = compile_design([jpath], out_dir=tmp_path / "out", mode="word", arch="sm_89")
        assert art.mode == "word"
        ptx_text = art.ptx.read_text(encoding="utf-8")
        assert ".entry rtljet_sim_batch" in ptx_text


def test_input_constraint_validation_and_roundtrip() -> None:
    for c in (
        InputConstraint.bias(0.125),
        InputConstraint.sticky(4),
        InputConstraint.enum([0x1, 0x3, 0x7]),
        InputConstraint.const(0xA),
    ):
        assert InputConstraint.from_dict(c.to_dict()) == c

    with pytest.raises(ValueError):
        InputConstraint.bias(1.5)
    with pytest.raises(ValueError):
        InputConstraint.sticky(0)
    with pytest.raises(ValueError):
        InputConstraint.enum([])


def test_gpu_ir_audit_rejects_indirect_call_and_inline_asm() -> None:
    audit_gpu_opt_ir("  %x = call fastcc i32 @rtljet_philox4x32_10(i32 0, i32 0, i32 1, i32 2)\n")
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir("  %x = call i32 %fn_ptr(i32 1)\n")
    with pytest.raises(RuntimeError, match="RTLJ_ABI_INDIRECT_CALL_FORBIDDEN"):
        audit_gpu_opt_ir('  module asm "nop"\n')


@pytest.mark.skipif(not _HAS_YOSYS_LLVM, reason="Requires yosys + LLVM (opt/llc)")
def test_end_to_end_sv_compile_cli_and_constraint_routing(tmp_path: Path) -> None:
    sv_path = tmp_path / "toy_counter.sv"
    sv_path.write_text(COUNTER_SV, encoding="utf-8")
    out_bs = tmp_path / "out_auto"
    out_w = tmp_path / "out_word"
    out_c = tmp_path / "out_constrained"

    # Auto mode routes small design (8 FFs <= 600) to bitsliced
    rc1 = cli_main(["compile", str(sv_path), "--top", "toy_counter", "--arch", "sm_89", "--out", str(out_bs)])
    assert rc1 == 0
    assert (out_bs / "toy_counter.bitsliced_sm_89.ptx").is_file()

    # Explicit word mode succeeds end-to-end
    rc2 = cli_main(
        ["compile", str(sv_path), "--top", "toy_counter", "--mode", "word", "--arch", "sm_89", "--out", str(out_w)]
    )
    assert rc2 == 0
    assert (out_w / "toy_counter.word_sm_89.ptx").is_file()

    # Auto mode with input constraints routes cleanly to word backend
    art = compile_design(
        [sv_path],
        top="toy_counter",
        out_dir=out_c,
        mode="auto",
        arch="sm_89",
        input_constraints={"step": InputConstraint.enum([1, 2, 4])},
    )
    assert art.mode == "word"

    # Explicit warp-kway rejects unsupported features
    with pytest.raises(ValueError, match="warp-kway"):
        compile_design([sv_path], top="toy_counter", out_dir=tmp_path / "out_kw_err", mode="warp-kway", random_init=True)


@pytest.mark.skipif(not _HAS_LLVM, reason="Requires LLVM (opt/llc)")
def test_pre_volta_sm61_switch_emits_valid_ptx60_for_branchtargets(tmp_path: Path) -> None:
    """Guard against LLVM 21 emitting PTX 6.0 `.branchtargets` / `brx.idx` under `.version 5.0` on sm_<70."""
    from rtljet.compiler.nvptx import _nvptx_min_ptx_attr, compile_ir_to_ptx

    assert _nvptx_min_ptx_attr("sm_50") == "+ptx60"
    assert _nvptx_min_ptx_attr("sm_61") == "+ptx60"
    assert _nvptx_min_ptx_attr("sm_70") is None
    assert _nvptx_min_ptx_attr("sm_89") is None

    switch_ll = tmp_path / "switch_test.ll"
    switch_ll.write_text(
        'target triple = "nvptx64-nvidia-cuda"\n'
        "define ptx_kernel void @k_sw(i32 %sel, ptr %out) {\n"
        "entry:\n"
        "  switch i32 %sel, label %def [i32 0, label %b0 i32 1, label %b1 i32 2, label %b2 i32 3, label %b3]\n"
        "b0: store volatile i32 11, ptr %out, align 4\n  ret void\n"
        "b1: store volatile i32 22, ptr %out, align 4\n  ret void\n"
        "b2: store volatile i32 33, ptr %out, align 4\n  ret void\n"
        "b3: store volatile i32 44, ptr %out, align 4\n  ret void\n"
        "def: store volatile i32 99, ptr %out, align 4\n  ret void\n"
        "}\n",
        encoding="utf-8",
    )
    opt_ll = tmp_path / "switch_test.opt.ll"
    ptx_p = tmp_path / "switch_test.ptx"
    compile_ir_to_ptx(switch_ll, opt_ll, ptx_p, arch="sm_61")
    ptx_txt = ptx_p.read_text(encoding="utf-8")
    assert ".version 6.0" in ptx_txt
    assert ".target sm_61" in ptx_txt

    ptxas = find_tool("ptxas")
    if ptxas:
        import subprocess

        proc = subprocess.run(
            [ptxas, "-arch=sm_61", str(ptx_p), "-o", str(tmp_path / "switch_test.cubin")],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


def test_nvptx_arch_validation_and_future_sm_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rtljet.compiler.nvptx as nvptx_mod

    # 1. Invalid arch string and pre-Maxwell (<sm_50) fail fast with RTLJ_CUDA_UNSUPPORTED_ARCH
    with pytest.raises(ValueError, match="RTLJ_CUDA_UNSUPPORTED_ARCH"):
        nvptx_mod._resolve_nvptx_arch("not_an_arch")
    for old_arch in ("sm_30", "sm_35", "sm_37"):
        with pytest.raises(ValueError, match="RTLJ_CUDA_UNSUPPORTED_ARCH"):
            nvptx_mod._resolve_nvptx_arch(old_arch)

    # 2. Unknown future SM (e.g. sm_199) downgrades to highest base SM supported by llc (skipping a/f variants)
    fake_exact = frozenset({"sm_50", "sm_75", "sm_89", "sm_90", "sm_90a", "sm_120", "sm_120a"})
    fake_base = ((50, "sm_50"), (75, "sm_75"), (89, "sm_89"), (90, "sm_90"), (120, "sm_120"))
    monkeypatch.setattr(nvptx_mod, "_query_llc_supported_sms", lambda _exe: (fake_exact, fake_base))

    assert nvptx_mod._resolve_nvptx_arch("sm_89", llc_exe="fake_llc") == "sm_89"
    with pytest.warns(RuntimeWarning, match="falling back to forward-compatible PTX target 'sm_120'"):
        assert nvptx_mod._resolve_nvptx_arch("sm_199", llc_exe="fake_llc") == "sm_120"
    with pytest.warns(RuntimeWarning, match="falling back to forward-compatible PTX target 'sm_75'"):
        assert nvptx_mod._resolve_nvptx_arch("sm_86", llc_exe="fake_llc") == "sm_75"

    # 3. Live llc end-to-end compile with unknown future arch sm_199 downgrades cleanly & produces valid PTX
    if _HAS_LLVM:
        monkeypatch.undo()
        trivial_ll = tmp_path / "future_sm.ll"
        trivial_ll.write_text(
            'target triple = "nvptx64-nvidia-cuda"\n'
            "define ptx_kernel void @k_noop(ptr %out) {\n"
            "  store volatile i32 7, ptr %out, align 4\n"
            "  ret void\n"
            "}\n",
            encoding="utf-8",
        )
        opt_ll = tmp_path / "future_sm.opt.ll"
        ptx_p = tmp_path / "future_sm.ptx"
        with pytest.warns(RuntimeWarning, match="falling back to forward-compatible PTX target"):
            nvptx_mod.compile_ir_to_ptx(trivial_ll, opt_ll, ptx_p, arch="sm_199")
        ptx_txt = ptx_p.read_text(encoding="utf-8")
        assert ".target sm_" in ptx_txt and ".target sm_199" not in ptx_txt
