"""Yosys `src`-based lowered-cell line coverage probes (GPU `word`) and Verilator `--coverage-line` parser (CPU)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from rtljet.frontend.netlist import Netlist, parse_param_int

MAX_LINE_PROBES = 1024  # Bounded at <= 32 u32 SSA bitmap words (zero explicit local-memory allocation)

_SRC_ENTRY_RE = re.compile(
    r"\A(?P<path>.+?):(?P<line>\d+)(?:\.\d+)?(?:-(?P<end_line>\d+)(?:\.\d+)?)?\Z"
)

_CONDITIONAL_WORD_DFFS = frozenset({"$dffe", "$sdff", "$adff", "$sdffe", "$sdffce", "$adffe"})


@dataclass(frozen=True)
class SourceLocation:
    """Canonical source file + 1-based line number."""

    file: str
    line: int


@dataclass(frozen=True)
class LineProbe:
    """Single lowered-cell outcome probe tracked in the GPU `word` line-coverage bitmap."""

    probe_id: int
    cell_name: str
    kind: Literal["mux_true", "mux_false", "pmux_arm", "pmux_default", "dff_en", "dff_rst"]
    arm_index: int = 0
    locations: tuple[SourceLocation, ...] = ()


@dataclass(frozen=True)
class LineCoverageReport:
    """Source line coverage summary across GPU (`yosys_src_probes`) or CPU (`verilator_line`) runs."""

    total_lines: int
    covered_lines: int
    coverage_rate: float
    per_file: dict[str, dict[int, bool]]
    total_probes: int = 0
    covered_probes: int = 0
    source_kind: Literal["yosys_src_probes", "verilator_line"] = "yosys_src_probes"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_lines": int(self.total_lines),
            "covered_lines": int(self.covered_lines),
            "coverage_rate": float(self.coverage_rate),
            "total_probes": int(self.total_probes),
            "covered_probes": int(self.covered_probes),
            "source_kind": self.source_kind,
            "per_file": {
                fpath: {str(ln): bool(cov) for ln, cov in sorted(lines.items())}
                for fpath, lines in sorted(self.per_file.items())
            },
        }

    def format_report(self, *, max_uncovered: int = 16) -> str:
        line_pct = (self.covered_lines / self.total_lines * 100.0) if self.total_lines > 0 else 0.0
        probe_pct = self.coverage_rate * 100.0
        lines_out = [
            f"Line Coverage ({self.source_kind}): "
            f"{self.covered_lines}/{self.total_lines} lines ({line_pct:.1f}%)"
            + (
                f" [probes: {self.covered_probes}/{self.total_probes} ({probe_pct:.1f}%)]"
                if self.source_kind == "yosys_src_probes"
                else ""
            )
        ]
        uncovered: list[str] = []
        for fpath, lmap in sorted(self.per_file.items()):
            tot_f = len(lmap)
            hit_f = sum(1 for v in lmap.values() if v)
            lines_out.append(f"  {Path(fpath).name}: {hit_f}/{tot_f} lines")
            for ln, cov in sorted(lmap.items()):
                if not cov:
                    uncovered.append(f"{Path(fpath).name}:{ln}")
        if uncovered and max_uncovered > 0:
            shown = ", ".join(uncovered[:max_uncovered])
            extra = f" (+{len(uncovered) - max_uncovered} more)" if len(uncovered) > max_uncovered else ""
            lines_out.append(f"  uncovered: {shown}{extra}")
        return "\n".join(lines_out)


def _canonicalize_allowed_files(allowed_files: Sequence[str | Path]) -> dict[str, str]:
    """Map resolved path strings (POSIX) to canonical POSIX path strings."""
    out: dict[str, str] = {}
    for item in allowed_files:
        p = Path(item)
        try:
            rp = p.resolve()
        except OSError:
            continue
        posix = rp.as_posix()
        out[posix] = posix
    return out


def parse_yosys_src_locations(
    src_attr: str,
    *,
    synth_cwd: Path,
    allowed_files: dict[str, str],
) -> tuple[SourceLocation, ...]:
    """Parse a Yosys `src` attribute string (`file:line.col-end.col|...`) into canonical `SourceLocation`s.

    Relative paths are resolved strictly against `synth_cwd` and matched against `allowed_files`
    (no basename guessing). Pseudo-paths (e.g. `<yosys>`) and non-positive lines are dropped.
    """
    if not src_attr:
        return ()
    seen: set[SourceLocation] = set()
    locs: list[SourceLocation] = []
    for raw_part in src_attr.split("|"):
        part = raw_part.strip()
        if not part:
            continue
        m = _SRC_ENTRY_RE.match(part)
        if not m:
            continue
        raw_file = m.group("path").strip()
        if not raw_file or raw_file.startswith("<"):
            continue
        line_no = int(m.group("line"))
        if line_no <= 0:
            continue
        p = Path(raw_file)
        cand = p if p.is_absolute() else (synth_cwd / p)
        try:
            resolved_posix = cand.resolve().as_posix()
        except OSError:
            continue
        canon = allowed_files.get(resolved_posix)
        if canon is None:
            continue
        loc = SourceLocation(file=canon, line=line_no)
        if loc not in seen:
            seen.add(loc)
            locs.append(loc)
    locs.sort(key=lambda x: (x.file, x.line))
    return tuple(locs)


def extract_line_probes(
    netlist: Netlist,
    *,
    synth_cwd: str | Path,
    allowed_files: Sequence[str | Path],
) -> tuple[LineProbe, ...]:
    """Extract deterministic lowered-cell outcome probes for GPU `word` line coverage."""
    cwd_path = Path(synth_cwd).resolve()
    allowed_map = _canonicalize_allowed_files(allowed_files)
    probes: list[LineProbe] = []

    def _add(
        cell_name: str,
        kind: Literal["mux_true", "mux_false", "pmux_arm", "pmux_default", "dff_en", "dff_rst"],
        locs: tuple[SourceLocation, ...],
        arm_index: int = 0,
    ) -> None:
        if len(probes) >= MAX_LINE_PROBES:
            raise ValueError(
                f"RTLJ_LINE_COV_LIMIT_EXCEEDED: design exceeds MAX_LINE_PROBES={MAX_LINE_PROBES} "
                f"while extracting probe for cell '{cell_name}'; reduce design scope or inspect a submodule."
            )
        probes.append(
            LineProbe(
                probe_id=len(probes),
                cell_name=cell_name,
                kind=kind,
                arm_index=arm_index,
                locations=locs,
            )
        )

    # 1. Combinational control cells ($mux, $pmux)
    for cell in sorted(netlist.comb_cells, key=lambda c: c.name):
        ctype = cell.cell_type
        if ctype not in ("$mux", "$pmux"):
            continue
        locs = parse_yosys_src_locations(cell.src, synth_cwd=cwd_path, allowed_files=allowed_map)
        if not locs:
            continue
        s_bits = cell.connections.get("S", [])
        if ctype == "$mux":
            if len(s_bits) == 1:
                _add(cell.name, "mux_true", locs)
                _add(cell.name, "mux_false", locs)
        elif ctype == "$pmux":
            s_width = parse_param_int(cell.parameters.get("S_WIDTH", len(s_bits)))
            if s_width >= 1 and len(s_bits) >= s_width:
                for arm_idx in range(s_width):
                    _add(cell.name, "pmux_arm", locs, arm_index=arm_idx)
                _add(cell.name, "pmux_default", locs)

    # 2. Conditional DFF cells (strictly matching WORD_DFF_TYPES; unconditional $dff excluded)
    for dff in sorted(netlist.dff_cells, key=lambda c: c.name):
        ctype = dff.cell_type
        if ctype not in _CONDITIONAL_WORD_DFFS:
            continue
        locs = parse_yosys_src_locations(dff.src, synth_cwd=cwd_path, allowed_files=allowed_map)
        if not locs:
            continue
        if ctype == "$dffe":
            _add(dff.name, "dff_en", locs)
        elif ctype in ("$sdff", "$adff"):
            _add(dff.name, "dff_rst", locs)
        elif ctype in ("$sdffe", "$sdffce", "$adffe"):
            _add(dff.name, "dff_rst", locs)
            _add(dff.name, "dff_en", locs)

    return tuple(probes)


def build_line_coverage_report_from_bitmap(
    probes: Sequence[LineProbe],
    bitmap_u32: Sequence[int],
) -> LineCoverageReport:
    """Aggregate a GPU `word` line-coverage u32 bitmap into a `LineCoverageReport`."""
    total_probes = len(probes)
    covered_probes = 0
    line_probe_hits: dict[str, dict[int, list[bool]]] = {}

    for p in probes:
        widx = p.probe_id >> 5
        bidx = p.probe_id & 31
        hit = bool((int(bitmap_u32[widx]) >> bidx) & 1) if widx < len(bitmap_u32) else False
        if hit:
            covered_probes += 1
        for loc in p.locations:
            line_probe_hits.setdefault(loc.file, {}).setdefault(loc.line, []).append(hit)

    per_file: dict[str, dict[int, bool]] = {}
    total_lines = 0
    covered_lines = 0
    for fpath in sorted(line_probe_hits):
        lmap: dict[int, bool] = {}
        for ln in sorted(line_probe_hits[fpath]):
            # Conservative completeness: line is covered iff all probes attributed to it were hit
            is_cov = all(line_probe_hits[fpath][ln])
            lmap[ln] = is_cov
            total_lines += 1
            if is_cov:
                covered_lines += 1
        per_file[fpath] = lmap

    rate = (covered_probes / total_probes) if total_probes > 0 else 0.0
    return LineCoverageReport(
        total_lines=total_lines,
        covered_lines=covered_lines,
        coverage_rate=rate,
        per_file=per_file,
        total_probes=total_probes,
        covered_probes=covered_probes,
        source_kind="yosys_src_probes",
    )


_PCT_HEX_RE = re.compile(r"%([0-9A-Fa-f]{2})")


def _unescape_verilator_cov_string(raw: str) -> str:
    """Unescape Verilator `coverage.dat` backslash escapes (e.g. `\\x01`) and `%XX` percent-escapes (e.g. `%25`)."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt == "x" and i + 3 < n:
                hex_part = raw[i + 2 : i + 4]
                try:
                    out.append(chr(int(hex_part, 16)))
                    i += 4
                    continue
                except ValueError:
                    pass
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt in ("\\", "'", '"'):
                out.append(nxt)
                i += 2
                continue
        out.append(ch)
        i += 1
    unescaped = "".join(out)
    if "%" in unescaped:
        unescaped = _PCT_HEX_RE.sub(lambda m: chr(int(m.group(1), 16)), unescaped)
    return unescaped


def _parse_verilator_line_set(primary_line: str | None, extra_lines: str | None) -> list[int]:
    lines: list[int] = []
    if primary_line:
        try:
            v = int(primary_line)
            if v > 0:
                lines.append(v)
        except ValueError:
            pass
    if extra_lines:
        for seg in extra_lines.split(","):
            seg = seg.strip()
            if not seg:
                continue
            if "-" in seg:
                parts = seg.split("-", 1)
                try:
                    lo = int(parts[0])
                    hi = int(parts[1])
                    if 0 < lo <= hi and (hi - lo) <= 10000:
                        lines.extend(range(lo, hi + 1))
                except ValueError:
                    continue
            else:
                try:
                    v = int(seg)
                    if v > 0:
                        lines.append(v)
                except ValueError:
                    continue
    return lines


def parse_verilator_coverage_dat(
    dat_path: str | Path,
    *,
    allowed_files: Sequence[str | Path],
) -> LineCoverageReport:
    """Parse a Verilator `--coverage-line` `coverage.dat` (including concatenated multi-instance dumps)."""
    p = Path(dat_path)
    if not p.is_file():
        raise FileNotFoundError(
            f"RTLJ_LINE_COV_DAT_MISSING: Verilator coverage data file not found: {p}"
        )
    text = p.read_text(encoding="utf-8", errors="replace")
    allowed_map = _canonicalize_allowed_files(allowed_files)

    has_header = False
    per_file_hits: dict[str, dict[int, bool]] = {}

    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "SystemC::Coverage" in s:
                has_header = True
            continue
        if not s.startswith("C "):
            continue
        # Format: C '<kv-payload>' <count>
        first_q = s.find("'")
        last_q = s.rfind("'")
        if first_q < 0 or last_q <= first_q:
            raise ValueError(
                f"RTLJ_LINE_COV_DAT_MALFORMED: invalid coverage record in {p}: {s!r}"
            )
        payload = s[first_q + 1 : last_q]
        count_str = s[last_q + 1 :].strip()
        try:
            count = int(count_str)
        except ValueError as exc:
            raise ValueError(
                f"RTLJ_LINE_COV_DAT_MALFORMED: invalid coverage count {count_str!r} in {p}"
            ) from exc

        # Parse order-independent \x01<key>\x02<val> pairs
        kv: dict[str, str] = {}
        for chunk in payload.split("\x01"):
            if not chunk:
                continue
            if "\x02" not in chunk:
                continue
            k, v = chunk.split("\x02", 1)
            kv[k] = _unescape_verilator_cov_string(v)

        cov_type = kv.get("t", "line")
        if cov_type != "line":
            continue
        raw_file = kv.get("f", "")
        if not raw_file:
            continue
        try:
            resolved_posix = Path(raw_file).resolve().as_posix()
        except OSError:
            continue
        canon = allowed_map.get(resolved_posix)
        if canon is None:
            continue
        line_nums = _parse_verilator_line_set(kv.get("l"), kv.get("S"))
        if not line_nums:
            continue
        fdict = per_file_hits.setdefault(canon, {})
        hit = count > 0
        for ln in line_nums:
            fdict[ln] = fdict.get(ln, False) or hit

    if not has_header and not per_file_hits:
        raise ValueError(
            f"RTLJ_LINE_COV_DAT_MALFORMED: '{p}' is not a valid Verilator coverage.dat file."
        )

    per_file: dict[str, dict[int, bool]] = {
        fpath: dict(sorted(lmap.items())) for fpath, lmap in sorted(per_file_hits.items())
    }
    total_lines = sum(len(lmap) for lmap in per_file.values())
    covered_lines = sum(sum(1 for v in lmap.values() if v) for lmap in per_file.values())
    rate = (covered_lines / total_lines) if total_lines > 0 else 0.0
    return LineCoverageReport(
        total_lines=total_lines,
        covered_lines=covered_lines,
        coverage_rate=rate,
        per_file=per_file,
        total_probes=total_lines,
        covered_probes=covered_lines,
        source_kind="verilator_line",
    )


__all__ = [
    "MAX_LINE_PROBES",
    "LineCoverageReport",
    "LineProbe",
    "SourceLocation",
    "build_line_coverage_report_from_bitmap",
    "extract_line_probes",
    "parse_verilator_coverage_dat",
    "parse_yosys_src_locations",
]
