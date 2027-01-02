"""W5-02 tests: Writable $mem_v2 non-zero INIT (SMEM + GMEM) and $readmemh/$readmemb M2 provenance."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from rtljet.compiler.nvptx import compile_design
from rtljet.frontend.filelist import discover_readmem_deps
from rtljet.frontend.netlist import parse_mem_init_bytes
from rtljet.frontend.yosys import find_yosys
from rtljet.repro.tape import export_gpu_tape, replay_tape_verilator, verify_manifest_source_hashes
from rtljet.repro.verilator import verify_parity
from rtljet.runtime.cuda import detect_gpu
from rtljet.verify import Bench

HAS_FULL_STACK = bool(
    find_yosys()
    and shutil.which("verilator")
    and shutil.which("opt")
    and shutil.which("llc")
    and detect_gpu()
)


def test_parse_mem_init_bytes_widths_and_xz() -> None:
    assert parse_mem_init_bytes("", 4, 8, 1) is None
    assert parse_mem_init_bytes("0000xxxxzzzz", 3, 4, 1) is None
    # 2 words x 12-bit stored in i16 (2 bytes each): word[0] = 0xABC, word[1] = 0x123
    init_bits = f"{0x123:012b}{0xABC:012b}"
    blob = parse_mem_init_bytes(init_bits, 2, 12, 2)
    assert blob is not None
    assert len(blob) == 4
    assert int.from_bytes(blob[0:2], "little") == 0xABC
    assert int.from_bytes(blob[2:4], "little") == 0x123


def test_discover_readmem_deps_literal_and_param(tmp_path: Path) -> None:
    hex_a = tmp_path / "fw_a.hex"
    hex_b = tmp_path / "fw_b.bin"
    hex_ovr = tmp_path / "fw_override.hex"
    hex_a.write_text("01\n02\n", encoding="utf-8")
    hex_b.write_text("0101\n1010\n", encoding="utf-8")
    hex_ovr.write_text("ff\nfe\n", encoding="utf-8")

    sv = tmp_path / "rom_ram.sv"
    sv.write_text(
        'module m #(parameter memfile = "fw_a.hex") ();\n'
        '  // $readmemh("commented_out.hex", mem);\n'
        "  initial begin\n"
        "    $readmemh(memfile, mem0);\n"
        '    $readmemb("fw_b.bin", mem1);\n'
        "  end\n"
        "endmodule\n",
        encoding="utf-8",
    )
    deps_default = discover_readmem_deps([sv], cwd=tmp_path)
    assert deps_default == sorted([hex_a.resolve(), hex_b.resolve()])

    deps_ovr = discover_readmem_deps([sv], params={"memfile": '"fw_override.hex"'}, cwd=tmp_path)
    assert deps_ovr == sorted([hex_ovr.resolve(), hex_b.resolve()])


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
def test_writable_readmemh_smem_gmem_0diff_determinism_and_m2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify writable $readmemh/$readmemb RAM on SMEM & GMEM:
    - GPU vs Verilator 0-Diff
    - Bench GPU vs CPU 0-Diff
    - Repeated CompiledBench.run() zero-stale-state determinism (even after writes overwrite INIT)
    - .tape v2 export & Verilator replay
    - M2 provenance: tamper detection when .hex changes + relocation pass when tree moves.
    """
    proj_a = tmp_path / "proj_a"
    proj_a.mkdir()
    smem_hex = proj_a / "smem_init.hex"
    gmem_bin = proj_a / "gmem_init.bin"

    # 32 x 8-bit SMEM init hex
    smem_hex.write_text(
        "\n".join(f"{((i * 19 + 0xA5) & 0xFF):02x}" for i in range(32)) + "\n",
        encoding="utf-8",
    )
    # 320 x 16-bit GMEM init bin (320 * 2B * 128 = 81920 B > 48 KiB -> spills to GMEM!)
    gmem_bin.write_text(
        "\n".join(f"{(((i * 37 + 0x1357) ^ (i << 5)) & 0xFFFF):016b}" for i in range(320)) + "\n",
        encoding="utf-8",
    )

    sv = proj_a / "preloaded_ram.sv"
    sv.write_text(
        """
module preloaded_ram (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        we,
    input  logic [8:0]  waddr,
    input  logic [8:0]  raddr,
    input  logic [15:0] wdata,
    output logic [7:0]  rd_smem,
    output logic [15:0] rd_gmem
);
    logic [7:0]  sram [0:31];
    logic [15:0] gram [0:319];

    initial begin
        $readmemh("smem_init.hex", sram);
        $readmemb("gmem_init.bin", gram);
    end

    always_ff @(posedge clk) begin
        if (we) begin
            sram[waddr[4:0]] <= wdata[7:0];
            if (waddr < 9'd320)
                gram[waddr] <= wdata;
        end
        if (!rst_n) begin
            rd_smem <= 8'd0;
            rd_gmem <= 16'd0;
        end else begin
            rd_smem <= sram[raddr[4:0]];
            rd_gmem <= (raddr < 9'd320) ? gram[raddr] : 16'd0;
        end
    end
endmodule
""",
        encoding="utf-8",
    )

    monkeypatch.chdir(proj_a)

    # 1. Raw compile + verify_parity GPU vs Verilator 0-Diff
    cres = compile_design([sv], top="preloaded_ram", out_dir=tmp_path / "comp", mode="word")
    man = json.loads(cres.manifest.read_text(encoding="utf-8"))
    assert man["mem_init_bytes"] > 0
    assert man["gmem_mem_bytes_per_inst"] > 0
    assert Path(man["mem_init_file"]).is_file()
    dep_names = [d["logical_name"] for d in man["effective_recipe"]["resolved_deps"]]
    assert any("smem_init.hex" in n for n in dep_names), dep_names
    assert any("gmem_init.bin" in n for n in dep_names), dep_names

    rep = verify_parity(cres.manifest, instances=16, cycles=128, seed=31)
    assert rep.passed, f"GPU vs Verilator mismatch: {rep.mismatches[:4]}"

    # 2. Bench GPU vs CPU 0-Diff + repeated CompiledBench.run() determinism (zero stale state)
    tb = Bench(sources=[sv], top="preloaded_ram", reset_cycles=2, mode="word")
    cb = tb.compile(out_dir=tmp_path / "bench_gpu", backend="gpu")
    r1 = cb.run(instances=32, cycles=96, seed=55, return_sigs=True)
    r2 = cb.run(instances=32, cycles=96, seed=55, return_sigs=True)
    assert r1.output_sigs == r2.output_sigs

    tb_cpu = Bench(sources=[sv], top="preloaded_ram", reset_cycles=2, mode="word")
    r_cpu = tb_cpu.run(instances=32, cycles=96, seed=55, out_dir=tmp_path / "bench_cpu", return_sigs=True, backend="cpu")
    assert r1.output_sigs == r_cpu.output_sigs

    # 3. .tape v2 export & Verilator replay
    tape_path = tmp_path / "preloaded.tape"
    vcd_path = tmp_path / "preloaded.vcd"
    export_gpu_tape(cb.manifest_path, instance_id=0, cycles=64, seed=55, tape_out=tape_path)
    replay_tape_verilator(cb.manifest_path, tape_path, waveform_out=vcd_path)
    assert vcd_path.is_file() and vcd_path.stat().st_size > 0

    # 4. M2 Relocation: copy proj_a -> proj_b, chdir to proj_b, verify provenance passes!
    proj_b = tmp_path / "proj_b"
    shutil.copytree(proj_a, proj_b)
    monkeypatch.chdir(proj_b)
    assert verify_manifest_source_hashes(man, sources=[proj_b / "preloaded_ram.sv"], label="reloc") is True

    # 5. M2 Tamper detection: modify smem_init.hex in proj_b -> MUST raise ValueError!
    (proj_b / "smem_init.hex").write_text("ff\n" * 32, encoding="utf-8")
    with pytest.raises(ValueError, match="dependency graph has changed"):
        verify_manifest_source_hashes(man, sources=[proj_b / "preloaded_ram.sv"], label="tamper")
    os.chdir(proj_a)


def test_discover_readmem_child_param_override_macro_and_strict(tmp_path: Path) -> None:
    """Blocker #1 regression: child .FILE("boot_b.hex"), macro `FW_HEX, and strict unresolved failure."""
    boot_a = tmp_path / "boot_a.hex"
    boot_b = tmp_path / "boot_b.hex"
    boot_m = tmp_path / "boot_macro.hex"
    boot_a.write_text("00\n", encoding="utf-8")
    boot_b.write_text("aa\n", encoding="utf-8")
    boot_m.write_text("bb\n", encoding="utf-8")

    child = tmp_path / "child_ram.sv"
    child.write_text(
        'module child_ram #(parameter FILE = "boot_a.hex") ();\n'
        "  initial $readmemh(FILE, mem);\n"
        "endmodule\n",
        encoding="utf-8",
    )
    parent = tmp_path / "top_soc.sv"
    parent.write_text(
        '`define FW_MACRO "boot_macro.hex"\n'
        "module top_soc ();\n"
        '  child_ram #(.FILE("boot_b.hex")) u_ram ();\n'
        "  initial $readmemh(`FW_MACRO, rom);\n"
        "endmodule\n",
        encoding="utf-8",
    )
    deps = discover_readmem_deps([child, parent], cwd=tmp_path, strict=True)
    assert boot_b.resolve() in deps
    assert boot_m.resolve() in deps

    # Unresolvable macro must fail when strict=True
    bad_sv = tmp_path / "bad_macro.sv"
    bad_sv.write_text("module b; initial $readmemh(`NO_SUCH_MACRO, m); endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RTLJ_READMEM_PROVENANCE_UNRESOLVED"):
        discover_readmem_deps([bad_sv], cwd=tmp_path, strict=True)


def test_bare_cubin_extended_abi_rejected(tmp_path: Path) -> None:
    """Major #3 regression: bare .cubin with extended ABI (or word-mode without sibling .ptx) is rejected."""
    from rtljet.runtime.runner import _resolve_kernel_spec

    cubin_only = tmp_path / "foo.word_sm_89.cubin"
    cubin_only.write_bytes(b"\x7fELF")
    with pytest.raises(ValueError, match="launch via its .manifest.json"):
        _resolve_kernel_spec(cubin_only)

    ptx_ext = tmp_path / "foo.word_sm_89.ptx"
    ptx_ext.write_text(
        ".visible .entry rtljet_sim_batch(\n"
        "  .param .u32 p0,\n  .param .u32 p1,\n  .param .u32 p2,\n  .param .u64 p3,\n  .param .u64 p4\n"
        ") { ret; }\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires extra parameters"):
        _resolve_kernel_spec(cubin_only)


@pytest.mark.skipif(not HAS_FULL_STACK, reason="Requires Yosys + LLVM + Verilator + NVIDIA GPU")
def test_nonzero_init_artifact_hash_multiwave_and_tape_reset_prime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Major #1, Major #2, and Minor #3 regressions:
    - Different non-zero INIT images produce distinct Bench artifact_hash values.
    - Forced multi-wave GMEM chunking with non-zero INIT is bit-identical to single-wave
      in both raw run_batch() and Bench.run().
    - Active-low async-reset cycle-0 memory write reproduces identically in .tape v2 Verilator replay.
    """
    import rtljet.runtime.runner as runner_mod
    import rtljet.verify.bench as bench_mod

    sv_tpl = """
module init_wave_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        we,
    input  logic [8:0]  addr,
    input  logic [15:0] wd,
    output logic [15:0] rd
);
    logic [15:0] ram [0:299]; // 300 x 2B x 128 = 76800 B -> GMEM spill
    logic [3:0]  arst_tag;
    initial begin
        ram[0] = 16'h{SEED_HEX};
        ram[1] = 16'h5A5A;
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) arst_tag <= 4'hA;
        else        arst_tag <= arst_tag + 4'd1;
    end
    always_ff @(posedge clk) begin
        if (we && (addr < 9'd300))
            ram[addr] <= wd ^ {12'd0, arst_tag};
        rd <= (addr < 9'd300) ? ram[addr] : 16'd0;
    end
endmodule
"""
    sv1 = tmp_path / "dut1.sv"
    sv2 = tmp_path / "dut2.sv"
    sv1.write_text(sv_tpl.replace("{SEED_HEX}", "1234"), encoding="utf-8")
    sv2.write_text(sv_tpl.replace("{SEED_HEX}", "9ABC"), encoding="utf-8")

    # 1. Distinct non-zero INIT images MUST produce distinct Bench artifact_hash values
    cb1 = Bench(sources=[sv1], top="init_wave_dut", reset_cycles=2, mode="word").compile(
        out_dir=tmp_path / "cb1", backend="gpu"
    )
    cb2 = Bench(sources=[sv2], top="init_wave_dut", reset_cycles=2, mode="word").compile(
        out_dir=tmp_path / "cb2", backend="gpu"
    )
    assert cb1.artifact_hash != cb2.artifact_hash

    # 2. Forced multi-wave GMEM chunking with non-zero INIT (Bench & raw run_batch)
    b_single = cb1.run(instances=300, cycles=48, seed=19, return_sigs=True)
    monkeypatch.setattr(bench_mod, "compute_gmem_wave_instances", lambda inst, bs, bpi, l2: min(inst, 128))
    b_chunked = cb1.run(instances=300, cycles=48, seed=19, return_sigs=True)
    assert b_chunked.output_sigs == b_single.output_sigs

    cres = compile_design([sv1], top="init_wave_dut", out_dir=tmp_path / "raw_w", mode="word")
    r_single = runner_mod.run_batch(cres.manifest, instances=300, cycles=48, seed=19)
    monkeypatch.setattr(runner_mod, "compute_gmem_wave_instances", lambda inst, bs, bpi, l2: min(inst, 128))
    r_chunked = runner_mod.run_batch(cres.manifest, instances=300, cycles=48, seed=19)
    assert r_chunked.signatures == r_single.signatures

    # 3. Strict .tape v2 Verilator replay with cycle-0 active-low async-reset feeding RAM write
    tape_p = tmp_path / "cycle0_arst.tape"
    vcd_p = tmp_path / "cycle0_arst.vcd"
    export_gpu_tape(cb1.manifest_path, instance_id=0, cycles=48, seed=19, tape_out=tape_p)
    replay_tape_verilator(cb1.manifest_path, tape_p, waveform_out=vcd_p)
    assert vcd_p.is_file() and vcd_p.stat().st_size > 0
