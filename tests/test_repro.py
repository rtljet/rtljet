"""Unit and integration tests for Verilator parity, waveform reproduction, and .tape serialization."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import rtljet
from rtljet.frontend.yosys import EffectiveCompileRecipe, find_yosys
from rtljet.repro import TapeHeader, TapePortSchema, read_tape, reproduce_seed, verify_parity, write_tape
from rtljet.repro.tape import decode_fail_payload, verify_manifest_source_hashes
from rtljet.repro.verilator import compute_verilator_cache_key, derive_verilator_flags
from rtljet.toolchain import find_tool, find_verilator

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

HAS_REPRO_STACK = bool(
    find_yosys()
    and find_verilator()
    and find_tool("opt")
    and find_tool("llc")
    and rtljet.detect_gpu()
)


def test_tape_binary_roundtrip_and_decode_fail_payload(tmp_path: Path) -> None:
    schema = (
        TapePortSchema(name="rst_n", width=1, limbs=1),
        TapePortSchema(name="en", width=1, limbs=1),
        TapePortSchema(name="step", width=8, limbs=1),
    )
    header = TapeHeader(
        artifact_hash="0123456789abcdef",
        module="toy_counter",
        mode="word",
        seed=42,
        instance_id=3,
        cycles=4,
        reset_cycles=2,
        total_cycles=6,
        clock_port="clk",
        words_per_cycle=3,
        port_schema=schema,
        gpu_sig=0xCAFEBABE,
        init_policy="zero",
        effective_active_cycles=4,
        clock_aliases=(("clk_en", "clk"),),
        reset_aliases=(("rst_b_n", "rst_n"),),
    )
    words = [i * 3 + 1 for i in range(header.total_cycles * header.words_per_cycle)]
    tape_path = tmp_path / "sample.tape"
    write_tape(tape_path, header, words)

    read_hdr, read_words = read_tape(tape_path)
    assert read_hdr == header
    assert read_words == words

    # decode_fail_payload: signed OOB index (subcode 6) and signed actor check (subcode 8)
    act_oob, exp_oob = decode_fail_payload([0xFFFFFFFF, 0xFFFFFFFF], [16, 0], None, subcode=6)
    assert (act_oob, exp_oob) == (-1, 16)
    act_chk, exp_chk = decode_fail_payload([0xFE], [0x01], (True, False, 8), subcode=8)
    assert (act_chk, exp_chk) == (-2, 1)


def test_derive_verilator_flags_and_source_provenance_check(tmp_path: Path) -> None:
    recipe = EffectiveCompileRecipe(
        schema_version=1,
        frontend_used="slang",
        yosys_version="Yosys 0.72",
        slang_version="slang 9.0",
        sv_std="1800-2017",
        synthesis_define=True,
        formal_define=False,
        ignore_timing=True,
        ignore_assertions=True,
        single_unit=True,
        defines=("FOO=1",),
        source_content_digests=(),
        resolved_deps=(),
    )
    flags, defs = derive_verilator_flags(recipe, mode="raw")
    assert "--default-language" in flags and "1800-2017" in flags
    assert "--no-timing" in flags
    assert "--no-assert" in flags
    assert "SYNTHESIS=1" in defs

    sv = tmp_path / "dut.sv"
    sv.write_text(COUNTER_SV, encoding="utf-8")
    digest = hashlib.sha256(sv.read_bytes()).hexdigest()
    manifest = {
        "module": "toy_counter",
        "sources": [str(sv)],
        "source_hashes": {str(sv.resolve()): digest},
    }
    assert verify_manifest_source_hashes(manifest, [sv]) is True

    # Tampering with RTL source on disk must fail closed
    sv.write_text(COUNTER_SV + "\n// modified\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modified since compilation"):
        verify_manifest_source_hashes(manifest, [sv])


@pytest.mark.skipif(not HAS_REPRO_STACK, reason="Requires yosys + verilator + LLVM + NVIDIA GPU")
def test_gpu_verilator_parity_and_vcd_repro(tmp_path: Path) -> None:
    sv = tmp_path / "toy_counter.sv"
    sv.write_text(COUNTER_SV, encoding="utf-8")

    # 1. Bit-sliced parity + single-seed VCD waveform reproduction
    sim_bs = rtljet.compile(sv, top="toy_counter", mode="bitsliced", out_dir=tmp_path / "bs")
    rep_bs = verify_parity(sim_bs.manifest_path, instances=32, cycles=100, seed=123)
    assert rep_bs.passed, f"Bit-sliced mismatches: {rep_bs.mismatches[:3]}"

    vcd_path = tmp_path / "wave_bs.vcd"
    res = reproduce_seed(
        sim_bs.manifest_path,
        instance_id=7,
        seed=123,
        cycles=50,
        waveform_out=vcd_path,
    )
    assert res.parity_ok is True
    assert res.verilator_sig == res.gpu_sig
    assert vcd_path.is_file() and vcd_path.stat().st_size > 0

    # 2. Word-level parity
    sim_w = rtljet.compile(sv, top="toy_counter", mode="word", out_dir=tmp_path / "word")
    rep_w = verify_parity(sim_w.manifest_path, instances=32, cycles=100, seed=123)
    assert rep_w.passed, f"Word-level mismatches: {rep_w.mismatches[:3]}"


def test_verilator_cache_key_invalidation(tmp_path: Path) -> None:
    src = tmp_path / "dut.sv"
    src.write_text("module dut(input logic a, output logic b); assign b = a; endmodule\n", encoding="utf-8")
    inc = tmp_path / "inc"
    inc.mkdir()
    hdr = inc / "defs.svh"
    hdr.write_text("`define W 1\n", encoding="utf-8")

    k0 = compute_verilator_cache_key(
        verilator_version="Verilator 5.0",
        top="dut",
        flags=["--cc", "--trace"],
        cpp_src="int main(){}",
        sources=[src],
        include_dirs=[inc],
    )
    assert k0 == compute_verilator_cache_key(
        verilator_version="Verilator 5.0",
        top="dut",
        flags=["--cc", "--trace"],
        cpp_src="int main(){}",
        sources=[src],
        include_dirs=[inc],
    )
    assert k0 != compute_verilator_cache_key(
        verilator_version="Verilator 5.1",
        top="dut",
        flags=["--cc", "--trace"],
        cpp_src="int main(){}",
        sources=[src],
        include_dirs=[inc],
    )
    assert k0 != compute_verilator_cache_key(
        verilator_version="Verilator 5.0",
        top="dut",
        flags=["--cc", "--trace-fst"],
        cpp_src="int main(){}",
        sources=[src],
        include_dirs=[inc],
    )
    hdr.write_text("`define W 2\n", encoding="utf-8")
    assert k0 != compute_verilator_cache_key(
        verilator_version="Verilator 5.0",
        top="dut",
        flags=["--cc", "--trace"],
        cpp_src="int main(){}",
        sources=[src],
        include_dirs=[inc],
    )
