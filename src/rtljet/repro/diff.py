"""Cross-version .tape v2 differential RTL regression (cycle- & port-exact)."""

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rtljet.compiler.prng import PHILOX_CPP_HELPER, SIG_INIT, SIG_MIX_CPP_HELPER
from rtljet.frontend.filelist import validate_cpp_identifier, validate_top_identifier
from rtljet.frontend.netlist import normalize_clocks
from rtljet.repro.tape import (
    TapeHeader,
    TapePortSchema,
    _limbs_to_int,
    emit_verilator_tape_drive_lines,
    read_tape,
    validate_tape_manifest_compat,
)
from rtljet.repro.verilator import (
    _build_cached_verilator_binary,
    all_clock_ports_from_manifest,
    all_reset_ports_from_manifest,
    emit_random_init_verilator_lines,
    emit_verilator_clock_lines,
    emit_verilator_reset_prime_lines,
    normalize_clock_aliases,
    normalize_reset_aliases,
    resolve_injectable_unreset_dffs,
    resolve_manifest_lib_args,
    resolve_repro_overrides,
)


@dataclass(frozen=True)
class PortMismatch:
    name: str
    width: int
    gold_value: int
    gate_value: int


@dataclass(frozen=True)
class TapeDiffResult:
    """Result of cycle-by-cycle differential replay of a .tape v2 on gold vs gate RTL.

    ``first_mismatch_cycle`` is 0-based relative to the compared window:
    active cycle index when ``check_reset_cycles=False``, or absolute tape cycle
    when ``check_reset_cycles=True``.
    """

    equivalent: bool
    first_mismatch_cycle: int | None
    mismatched_ports: tuple[PortMismatch, ...]
    cycles_compared: int
    gold_sig: int
    gate_sig: int
    tape_path: Path
    check_reset_cycles: bool = False
    rtl_provenance_verified: bool = True
    ports_compared: tuple[str, ...] = ()


def _canonical_output_schema(manifest: dict) -> tuple[tuple[str, int], ...]:
    """Return output ports as sorted ``(name, width)`` tuples."""
    return tuple(sorted((str(p["name"]), int(p["width"])) for p in manifest.get("outputs", [])))


def _generate_diff_verilator_cpp(
    manifest: dict,
    port_schema: Sequence[TapePortSchema],
    output_schema: Sequence[tuple[str, int]],
) -> str:
    """Generate a tape-invariant Verilator C++ harness capturing per-cycle canonical output limbs."""
    top = validate_top_identifier(str(manifest["module"]))
    clk = manifest.get("clock_port")
    clocks = normalize_clocks(manifest.get("clocks"))
    clock_aliases = normalize_clock_aliases(manifest.get("clock_aliases"))
    all_clks = [
        validate_cpp_identifier(c, kind="clock port")
        for c in all_clock_ports_from_manifest(clk, clock_aliases, clocks)
    ]
    reset_aliases = normalize_reset_aliases(manifest.get("reset_aliases"))
    for alias, prim in reset_aliases.items():
        validate_cpp_identifier(alias, kind="reset alias")
        validate_cpp_identifier(prim, kind="reset port")
    for p in port_schema:
        validate_cpp_identifier(p.name, kind="input port")
    for pname, _pw in output_schema:
        validate_cpp_identifier(pname, kind="output port")

    drive_lines, in_wpc = emit_verilator_tape_drive_lines(
        port_schema, row_var="row", reset_aliases=reset_aliases
    )

    capture_lines: list[str] = []
    out_wpc = 0
    for pname, pw in output_schema:
        if pw <= 32:
            mask = (1 << pw) - 1
            capture_lines.append(
                f"      {{ uint32_t _v = uint32_t(dut->{pname}) & 0x{mask:x}u; "
                f"out_row[{out_wpc}] = _v; "
                f"if (is_active) sig = rtljet_sig_mix(sig, _v); }}"
            )
            out_wpc += 1
        elif pw <= 64:
            hi_mask = (1 << (pw - 32)) - 1
            capture_lines.append(
                f"      {{ uint32_t _v0 = uint32_t(uint64_t(dut->{pname}) & 0xFFFFFFFFull); "
                f"uint32_t _v1 = uint32_t((uint64_t(dut->{pname}) >> 32) & 0x{hi_mask:x}u); "
                f"out_row[{out_wpc}] = _v0; out_row[{out_wpc + 1}] = _v1; "
                f"if (is_active) {{ sig = rtljet_sig_mix(sig, _v0); sig = rtljet_sig_mix(sig, _v1); }} }}"
            )
            out_wpc += 2
        else:
            limbs = (pw + 31) // 32
            for li in range(limbs):
                cw = min(32, pw - li * 32)
                mask = (1 << cw) - 1
                capture_lines.append(
                    f"      {{ uint32_t _v = uint32_t(dut->{pname}[{li}]) & 0x{mask:x}u; "
                    f"out_row[{out_wpc + li}] = _v; "
                    f"if (is_active) sig = rtljet_sig_mix(sig, _v); }}"
                )
            out_wpc += limbs

    clk_lo, clk_hi, clk_post_lo = emit_verilator_clock_lines(
        all_clks, clocks=clocks, clock_aliases=clock_aliases, indent="      ", eval_indent="    "
    )

    rst_port = manifest.get("reset_port")
    rst_low = bool(manifest.get("reset_active_low", False))
    all_rsts = [
        validate_cpp_identifier(r, kind="reset port")
        for r in all_reset_ports_from_manifest(rst_port, reset_aliases)
    ]
    rst_prime_lines = emit_verilator_reset_prime_lines(all_clks, all_rsts, rst_low, indent="  ")

    public_unreset = resolve_injectable_unreset_dffs(manifest)
    root_inc = f'#include "V{top}___024root.h"' if public_unreset else ""
    philox_inc = PHILOX_CPP_HELPER if public_unreset else ""
    rinit_lines = emit_random_init_verilator_lines(
        public_unreset,
        top=top,
        seed_expr="base_seed",
        inst_expr="inst_id",
    )

    return f"""#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "V{top}.h"
{root_inc}
#include "verilated.h"

{philox_inc}

{SIG_MIX_CPP_HELPER}

int main(int argc, char** argv) {{
  Verilated::commandArgs(argc, argv);
  if (argc < 9) {{
    std::fprintf(stderr, "Usage: %s <tape_path> <dump_path> <total_cycles> <reset_cycles> <wpc> <seed> <inst_id> <sig_path>\\n", argv[0]);
    return 1;
  }}
  const char* tape_path = argv[1];
  const char* dump_path = argv[2];
  const uint32_t total_cycles = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));
  const uint32_t reset_cycles = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10));
  const uint32_t wpc = static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 10));
  const uint32_t base_seed = static_cast<uint32_t>(std::strtoul(argv[6], nullptr, 10));
  const uint32_t inst_id = static_cast<uint32_t>(std::strtoul(argv[7], nullptr, 10));
  const char* sig_path = argv[8];
  (void)base_seed;
  (void)inst_id;

  if (wpc != {in_wpc}u) {{
    std::fprintf(stderr, "Input words_per_cycle mismatch: got %u, expected {in_wpc}u\\n", wpc);
    return 2;
  }}

  FILE* fp = std::fopen(tape_path, "rb");
  if (!fp) {{
    std::fprintf(stderr, "Failed to open tape: %s\\n", tape_path);
    return 3;
  }}
  char magic[8];
  uint32_t ver = 0, hdr_len = 0;
  if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "RTLJTAPE", 8) != 0 ||
      std::fread(&ver, 4, 1, fp) != 1 || std::fread(&hdr_len, 4, 1, fp) != 1 ||
      ver != 2u) {{
    std::fprintf(stderr, "Invalid .tape v2 header\\n");
    std::fclose(fp);
    return 4;
  }}
  if (std::fseek(fp, static_cast<long>(hdr_len), SEEK_CUR) != 0) {{
    std::fclose(fp);
    return 5;
  }}
  std::vector<uint32_t> body(static_cast<size_t>(total_cycles) * wpc);
  if (!body.empty() && std::fread(body.data(), 4, body.size(), fp) != body.size()) {{
    std::fprintf(stderr, "Truncated tape body\\n");
    std::fclose(fp);
    return 6;
  }}
  std::fclose(fp);

  const uint32_t out_wpc = {out_wpc}u;
  std::vector<uint32_t> out_buf(static_cast<size_t>(total_cycles) * out_wpc);

  VerilatedContext vl_ctx;
  V{top}* dut = new V{top}(&vl_ctx);
{chr(10).join(rinit_lines)}
{rst_prime_lines}  uint32_t sig = {SIG_INIT}u;
  for (uint32_t cyc = 0; cyc < total_cycles; ++cyc) {{
    const uint32_t* row = body.empty() ? nullptr : &body[static_cast<size_t>(cyc) * wpc];
    uint32_t* out_row = out_buf.empty() ? nullptr : &out_buf[static_cast<size_t>(cyc) * out_wpc];
    (void)row;
    (void)out_row;
    bool is_active = (cyc >= reset_cycles);
    (void)is_active;
{clk_lo}
{chr(10).join(drive_lines)}
    dut->eval();
{chr(10).join(capture_lines)}
{clk_hi}
    dut->eval();{clk_post_lo}
  }}
  delete dut;

  FILE* dfp = std::fopen(dump_path, "wb");
  if (!dfp) {{
    std::fprintf(stderr, "Failed to open dump output: %s\\n", dump_path);
    return 7;
  }}
  if (!out_buf.empty() && std::fwrite(out_buf.data(), 4, out_buf.size(), dfp) != out_buf.size()) {{
    std::fprintf(stderr, "Failed to write dump output: %s\\n", dump_path);
    std::fclose(dfp);
    return 8;
  }}
  if (std::fclose(dfp) != 0) {{
    std::fprintf(stderr, "Failed to close dump output: %s\\n", dump_path);
    return 9;
  }}
  FILE* sfp = std::fopen(sig_path, "w");
  if (!sfp) {{
    std::fprintf(stderr, "Failed to open sig output: %s\\n", sig_path);
    return 10;
  }}
  if (std::fprintf(sfp, "%08x\\n", sig) < 0 || std::fclose(sfp) != 0) {{
    return 11;
  }}
  return 0;
}}
"""


def _run_diff_binary(
    exe_path: Path,
    tape_path: Path,
    dump_path: Path,
    sig_path: Path,
    header: TapeHeader,
    out_wpc: int,
    *,
    effective_total_cycles: int | None = None,
    label: str,
) -> tuple[int, list[int]]:
    run_total = header.total_cycles if effective_total_cycles is None else int(effective_total_cycles)
    if run_total > 0xFFFFFFFF or header.reset_cycles > 0xFFFFFFFF or header.words_per_cycle > 0xFFFFFFFF:
        raise ValueError(
            f"Tape header counts exceed 32-bit runner limits "
            f"(total_cycles={run_total}, reset_cycles={header.reset_cycles}, wpc={header.words_per_cycle})"
        )
    cmd = [
        str(exe_path),
        str(tape_path),
        str(dump_path),
        str(run_total),
        str(header.reset_cycles),
        str(header.words_per_cycle),
        str(header.seed & 0xFFFFFFFF),
        str(header.instance_id & 0xFFFFFFFF),
        str(sig_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Verilator diff runner ({label}) failed (exit {proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    if not sig_path.is_file():
        raise RuntimeError(f"Verilator diff runner ({label}) did not write sig file: {sig_path}")
    out_lines = [ln.strip() for ln in sig_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not out_lines:
        raise RuntimeError(f"Verilator diff runner ({label}) produced empty sig channel")
    sig = int(out_lines[-1], 16)
    expected_words = run_total * out_wpc
    raw = dump_path.read_bytes()
    if len(raw) != expected_words * 4:
        raise RuntimeError(
            f"Verilator diff dump ({label}) size mismatch: got {len(raw)} bytes, "
            f"expected {expected_words * 4}"
        )
    words = list(struct.unpack(f"<{expected_words}I", raw)) if expected_words else []
    return sig, words


def diff_tape_rtl(
    tape_path: str | Path,
    gold_manifest_path: str | Path,
    gate_manifest_path: str | Path,
    *,
    gold_sources: Sequence[str | Path] = (),
    gold_include_dirs: Sequence[str | Path] = (),
    gold_filelists: Sequence[str | Path] = (),
    gold_filelists_rel: Sequence[str | Path] = (),
    gold_ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    gate_sources: Sequence[str | Path] = (),
    gate_include_dirs: Sequence[str | Path] = (),
    gate_filelists: Sequence[str | Path] = (),
    gate_filelists_rel: Sequence[str | Path] = (),
    gate_ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    check_reset_cycles: bool = False,
    ports: Sequence[str] | None = None,
) -> TapeDiffResult:
    """Replay a .tape v2 on gold and gate RTL via cached Verilator binaries and report the first divergence."""
    tpath = Path(tape_path).resolve()
    header, _ = read_tape(tpath)
    if header.version < 2:
        raise ValueError(
            "diff_tape_rtl requires .tape v2 (v1 tapes are strict single-build only)"
        )

    gold_manifest = json.loads(Path(gold_manifest_path).resolve().read_text(encoding="utf-8"))
    gate_manifest = json.loads(Path(gate_manifest_path).resolve().read_text(encoding="utf-8"))

    gold_unreset = validate_tape_manifest_compat(gold_manifest, header, label="gold")
    gate_unreset = validate_tape_manifest_compat(gate_manifest, header, label="gate")

    gold_outputs = _canonical_output_schema(gold_manifest)
    gate_outputs = _canonical_output_schema(gate_manifest)
    if gold_outputs != gate_outputs:
        gold_map = dict(gold_outputs)
        gate_map = dict(gate_outputs)
        missing = sorted(set(gold_map) - set(gate_map))
        extra = sorted(set(gate_map) - set(gold_map))
        mismatched = sorted(
            f"{n}({gold_map[n]}!={gate_map[n]})"
            for n in (set(gold_map) & set(gate_map))
            if gold_map[n] != gate_map[n]
        )
        parts: list[str] = []
        if missing:
            parts.append(f"missing_in_gate={missing}")
        if extra:
            parts.append(f"extra_in_gate={extra}")
        if mismatched:
            parts.append(f"width_mismatch={mismatched}")
        raise ValueError(f"Output port schema mismatch between gold and gate ({', '.join(parts)})")

    output_schema = gold_outputs
    if not output_schema:
        raise ValueError("diff_tape_rtl requires at least one output port in gold/gate manifests")
    port_filter: set[str] | None = None
    if ports is not None:
        avail_out = {pname for pname, _ in output_schema}
        port_filter = set(ports)
        if not port_filter:
            raise ValueError(
                "diff_tape_rtl requires at least one output port to compare (ports cannot be empty)"
            )
        unknown_out = sorted(port_filter - avail_out)
        if unknown_out:
            raise ValueError(
                f"Unknown output port(s) in diff filter: {unknown_out}; available: {sorted(avail_out)}"
            )
    start_cyc = 0 if check_reset_cycles else header.reset_cycles
    eff_active = header.effective_active_cycles if header.effective_active_cycles is not None else header.cycles
    eff_total = header.reset_cycles + eff_active
    cycles_compared = eff_total - start_cyc
    if cycles_compared <= 0:
        raise ValueError(
            f"diff_tape_rtl comparison window is empty "
            f"(cycles_compared={cycles_compared}, total_cycles={eff_total}, "
            f"reset_cycles={header.reset_cycles}, check_reset_cycles={check_reset_cycles})"
        )

    gold_srcs, gold_incdirs, gold_defines, gold_prov_ok = resolve_repro_overrides(
        gold_manifest,
        sources=gold_sources,
        include_dirs=gold_include_dirs,
        filelists=gold_filelists,
        filelists_rel=gold_filelists_rel,
        ordered_filelists=gold_ordered_filelists,
        label="gold",
    )
    gold_libdirs, gold_libexts = resolve_manifest_lib_args(
        gold_manifest,
        filelists=gold_filelists,
        filelists_rel=gold_filelists_rel,
        ordered_filelists=gold_ordered_filelists,
    )
    gate_srcs, gate_incdirs, gate_defines, gate_prov_ok = resolve_repro_overrides(
        gate_manifest,
        sources=gate_sources,
        include_dirs=gate_include_dirs,
        filelists=gate_filelists,
        filelists_rel=gate_filelists_rel,
        ordered_filelists=gate_ordered_filelists,
        label="gate",
    )
    gate_libdirs, gate_libexts = resolve_manifest_lib_args(
        gate_manifest,
        filelists=gate_filelists,
        filelists_rel=gate_filelists_rel,
        ordered_filelists=gate_ordered_filelists,
    )
    both_prov_ok = gold_prov_ok and gate_prov_ok

    from rtljet.toolchain import find_verilator

    verilator = find_verilator()
    if not verilator:
        raise FileNotFoundError("verilator not found in PATH or managed toolchain")
    out_layout: list[tuple[str, int, int, int]] = []
    out_wpc = 0
    for pname, pw in output_schema:
        limbs = (pw + 31) // 32
        out_layout.append((pname, pw, out_wpc, limbs))
        out_wpc += limbs
    compare_layout = (
        [entry for entry in out_layout if entry[0] in port_filter]
        if port_filter is not None
        else out_layout
    )
    compared_port_names = tuple(entry[0] for entry in compare_layout)

    with tempfile.TemporaryDirectory(prefix="rtljet_diff_") as td:
        work = Path(td)
        gold_top = validate_top_identifier(str(gold_manifest["module"]))
        gate_top = validate_top_identifier(str(gate_manifest["module"]))

        gold_cpp = _generate_diff_verilator_cpp(gold_manifest, header.port_schema, output_schema)
        gold_exe, _ = _build_cached_verilator_binary(
            verilator_exe=verilator,
            top=gold_top,
            cpp_src=gold_cpp,
            cpp_filename=f"tb_diff_{gold_top}.cpp",
            sources=gold_srcs,
            build_dir=work / "gold_build",
            extra_flags=("--no-assert",),
            include_dirs=gold_incdirs,
            defines=gold_defines,
            lib_dirs=gold_libdirs,
            lib_exts=gold_libexts,
            public_flat_rw=bool(gold_unreset),
            clock_aliases=normalize_clock_aliases(gold_manifest.get("clock_aliases")),
            reset_aliases=normalize_reset_aliases(gold_manifest.get("reset_aliases")),
            effective_recipe=gold_manifest.get("effective_recipe"),
            recipe_mode="diff",
        )

        gate_cpp = _generate_diff_verilator_cpp(gate_manifest, header.port_schema, output_schema)
        gate_exe, _ = _build_cached_verilator_binary(
            verilator_exe=verilator,
            top=gate_top,
            cpp_src=gate_cpp,
            cpp_filename=f"tb_diff_{gate_top}.cpp",
            sources=gate_srcs,
            build_dir=work / "gate_build",
            extra_flags=("--no-assert",),
            include_dirs=gate_incdirs,
            defines=gate_defines,
            lib_dirs=gate_libdirs,
            lib_exts=gate_libexts,
            public_flat_rw=bool(gate_unreset),
            clock_aliases=normalize_clock_aliases(gate_manifest.get("clock_aliases")),
            reset_aliases=normalize_reset_aliases(gate_manifest.get("reset_aliases")),
            effective_recipe=gate_manifest.get("effective_recipe"),
            recipe_mode="diff",
        )

        gold_sig, gold_words = _run_diff_binary(
            gold_exe,
            tpath,
            work / "gold.bin",
            work / "gold.sig",
            header,
            out_wpc,
            effective_total_cycles=eff_total,
            label="gold",
        )
        gate_sig, gate_words = _run_diff_binary(
            gate_exe,
            tpath,
            work / "gate.bin",
            work / "gate.sig",
            header,
            out_wpc,
            effective_total_cycles=eff_total,
            label="gate",
        )

    for cyc in range(start_cyc, eff_total):
        base = cyc * out_wpc
        mismatches: list[PortMismatch] = []
        for pname, pw, off, limbs in compare_layout:
            g_limbs = gold_words[base + off : base + off + limbs]
            t_limbs = gate_words[base + off : base + off + limbs]
            if g_limbs != t_limbs:
                mismatches.append(
                    PortMismatch(
                        name=pname,
                        width=pw,
                        gold_value=_limbs_to_int(g_limbs),
                        gate_value=_limbs_to_int(t_limbs),
                    )
                )
        if mismatches:
            return TapeDiffResult(
                equivalent=False,
                first_mismatch_cycle=cyc - start_cyc,
                mismatched_ports=tuple(mismatches),
                cycles_compared=cycles_compared,
                gold_sig=gold_sig,
                gate_sig=gate_sig,
                tape_path=tpath,
                check_reset_cycles=check_reset_cycles,
                rtl_provenance_verified=both_prov_ok,
                ports_compared=compared_port_names,
            )

    return TapeDiffResult(
        equivalent=True,
        first_mismatch_cycle=None,
        mismatched_ports=(),
        cycles_compared=cycles_compared,
        gold_sig=gold_sig,
        gate_sig=gate_sig,
        tape_path=tpath,
        check_reset_cycles=check_reset_cycles,
        rtl_provenance_verified=both_prov_ok,
        ports_compared=compared_port_names,
    )
