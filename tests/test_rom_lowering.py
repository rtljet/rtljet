"""Constant-ROM lowering and writable-RAM guardrail tests across frontend & compiler backends."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtljet import inspect_design
from rtljet.compiler import compile_design
from rtljet.frontend.netlist import load_yosys_json
from rtljet.frontend.yosys import find_yosys, synthesize_design
from rtljet.toolchain import find_tool

_INIT_ROM_16 = tuple(((i * 17 + 0x23) ^ 0x5A) & 0xFF for i in range(16))

INIT_CONST_ROM_SV = (
    """
module init_const_rom (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [3:0] addr,
    output logic [7:0] dout_sync,
    output logic [7:0] dout_comb
);
    reg [7:0] rom [0:15];
    initial begin
"""
    + "\n".join(f"        rom[{i}] = 8'h{v:02x};" for i, v in enumerate(_INIT_ROM_16))
    + """
    end

    assign dout_comb = rom[addr];
    always_ff @(posedge clk) begin
        if (!rst_n)
            dout_sync <= 8'h00;
        else if (en)
            dout_sync <= rom[addr];
    end
endmodule
"""
)

MIXED_ROM_RAM_SV = (
    """
module mixed_rom_ram (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic [4:0] waddr,
    input  logic [7:0] wdata,
    input  logic [4:0] raddr,
    input  logic [3:0] rom_addr,
    output logic [7:0] dout
);
    reg [7:0] ram [0:31];
    logic [7:0] ram_q;
    always_ff @(posedge clk) begin
        if (we)
            ram[waddr] <= wdata;
        ram_q <= ram[raddr];
    end

    reg [7:0] const_rom [0:15];
    initial begin
"""
    + "\n".join(f"        const_rom[{i}] = 8'h{v:02x};" for i, v in enumerate(_INIT_ROM_16))
    + """
    end

    always_ff @(posedge clk) begin
        if (!rst_n)
            dout <= 8'h00;
        else
            dout <= ram_q ^ const_rom[rom_addr];
    end
endmodule
"""
)

WRITABLE_NONZERO_INIT_RAM_SV = """
module writable_nonzero_init_ram (
    input  logic       clk,
    input  logic       we,
    input  logic [3:0] waddr,
    input  logic [7:0] wdata,
    input  logic [3:0] raddr,
    output logic [7:0] dout
);
    reg [7:0] ram [0:15];
    initial begin
        ram[0] = 8'h55;
        ram[1] = 8'hAA;
    end
    always_ff @(posedge clk) begin
        if (we)
            ram[waddr] <= wdata;
        dout <= ram[raddr];
    end
endmodule
"""

_HAS_YOSYS = bool(find_yosys())
_HAS_YOSYS_LLVM = bool(_HAS_YOSYS and find_tool("opt") and find_tool("llc"))


@pytest.mark.skipif(not _HAS_YOSYS_LLVM, reason="Requires yosys + LLVM (opt/llc)")
def test_constant_rom_lowers_cleanly_across_backends(tmp_path: Path) -> None:
    sv = tmp_path / "init_const_rom.sv"
    sv.write_text(INIT_CONST_ROM_SV, encoding="utf-8")

    rep = inspect_design([sv], top="init_const_rom")
    assert rep.simulatable is True, rep.issues
    assert rep.mem_cells == 0
    assert rep.recommended_mode == "bitsliced"

    for mode in ("bitsliced", "word"):
        art = compile_design([sv], top="init_const_rom", out_dir=tmp_path / f"out_{mode}", mode=mode, arch="sm_89")
        assert art.mode == mode
        assert art.ptx.is_file()


@pytest.mark.skipif(not _HAS_YOSYS_LLVM, reason="Requires yosys + LLVM (opt/llc)")
def test_mixed_rom_and_writable_ram_preserves_ram_mem_v2(tmp_path: Path) -> None:
    sv = tmp_path / "mixed_rom_ram.sv"
    sv.write_text(MIXED_ROM_RAM_SV, encoding="utf-8")

    rep = inspect_design([sv], top="mixed_rom_ram")
    assert rep.simulatable is True, rep.issues
    assert rep.mem_cells == 1
    assert rep.recommended_mode == "word"

    art = compile_design([sv], top="mixed_rom_ram", out_dir=tmp_path / "out_word", mode="word", arch="sm_89")
    assert art.mode == "word"
    assert art.stats["mem_cells"] == 1
    assert art.ptx.is_file()


@pytest.mark.skipif(not _HAS_YOSYS, reason="Requires yosys")
def test_writable_nonzero_init_ram_supported(tmp_path: Path) -> None:
    sv = tmp_path / "writable_nonzero_init_ram.sv"
    sv.write_text(WRITABLE_NONZERO_INIT_RAM_SV, encoding="utf-8")

    sres = synthesize_design([sv], "writable_nonzero_init_ram", tmp_path / "synth", mode="word")
    nl = load_yosys_json(sres.netlist_path, top="writable_nonzero_init_ram")
    assert len(nl.mem_cells) == 1
    nl.validate_synchronous_semantics()

    rep = inspect_design([sv], top="writable_nonzero_init_ram")
    assert rep.simulatable is True, rep.issues
    assert rep.mem_cells == 1

    if _HAS_YOSYS_LLVM:
        for mode in ("word", "auto"):
            art = compile_design(
                [sv],
                top="writable_nonzero_init_ram",
                out_dir=tmp_path / f"out_{mode}",
                mode=mode,
                arch="sm_89",
            )
            assert art.mode == "word"
            assert art.stats["mem_init_bytes"] > 0
            assert art.ptx.is_file()
