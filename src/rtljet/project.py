"""Project scaffolding (`rtljet init`), manifest-driven runner (`rtljet run`), and CPU-vs-GPU benchmark (`rtljet benchmark`).

Pure Python, zero third-party runtime dependencies (Python 3.10+).
Supports:
- Built-in project templates (`starter`, `blank`, `apb3`, `axi4-lite`, `axis`, `sram`, `raw`)
- Built-in showcase & benchmark examples (`viterbi`, `cipher`, `dma-ctrl`)
- Official namespace (`rtljet:<name>`) with built-in fast path and remote template registry
- GitHub shorthand (`gh:<owner>/<repo>[@ref][//subdir]` or `gh:<owner>/<repo>/<subdir>`)
- Direct HTTP(S) archive URLs, `file://` URIs, local template directories, and local `.zip`/`.tar.*` archives
- Fail-closed archive extraction sandboxing (Zip-slip / Tar-slip / symlink containment) and optional SHA-256 pinning
- Declarative `rtljet.toml` project manifest with runnable profiles (`default`, `gpu`, `cpu`, custom) and `[benchmark]` config
"""

from __future__ import annotations

import datetime as _dt
import difflib
import importlib.util
import inspect
import json
import os
import platform
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence, TextIO

from rtljet.compiler import compile_design
from rtljet.plugins import load_plugins_from_names
from rtljet.runtime.cuda import MIN_SUPPORTED_SM_MAJOR, CudaContext, CudaDeviceInfo, detect_gpu
from rtljet.runtime.runner import RunResult, run_batch
from rtljet.toolchain import (
    ToolchainError,
    _copy_local_to_and_hash,
    _default_cdn_base,
    _download_http_to,
    _file_uri_to_path,
    _is_http_url,
    _ProgressReporter,
    _safe_extract_archive,
    _url_scheme,
    _urlopen_http,
    _validate_sha256_hex,
    find_tool,
    find_verilator,
    install_toolchain,
)
from rtljet.verify.bench import Bench, BenchResult

DEFAULT_TEMPLATE_NAME = "starter"
PROJECT_CONFIG_FILENAME = "rtljet.toml"
PROJECT_TOML_SCHEMA_VERSION = 1

PROJECT_TOML_TOP_KEYS: frozenset[str] = frozenset({"schema_version", "project", "profiles", "benchmark", "plugins"})
PROJECT_TOML_PROJECT_KEYS: frozenset[str] = frozenset({
    "schema_version",
    "name",
    "entry",
    "default_profile",
    "top",
    "sources",
    "filelists",
    "filelists_rel",
    "include_dirs",
    "lib_dirs",
    "lib_exts",
    "defines",
    "params",
    "frontend",
    "mode",
    "reset_cycles",
    "clocks",
    "plugins",
})
PROJECT_TOML_PROFILE_KEYS: frozenset[str] = frozenset({
    "backend",
    "instances",
    "cpu_instances",
    "cycles",
    "frames",
    "seed",
    "mode",
    "arch",
    "kway",
    "block_size",
    "max_registers",
    "device_id",
    "warmup",
    "fast_compile",
    "waveform",
    "waveform_instance",
    "out_dir",
    "params",
})
PROJECT_TOML_BENCHMARK_KEYS: frozenset[str] = frozenset({
    "gpu_instances",
    "cpu_instances",
    "cycles",
    "parity_instances",
    "parity_cycles",
    "seed",
})
_VALID_PROJECT_FRONTENDS: frozenset[str] = frozenset({"auto", "yosys", "slang"})
_VALID_PROJECT_MODES: frozenset[str] = frozenset({"auto", "bitsliced", "word", "warp-kway"})
_COMMON_KEY_HINTS: dict[tuple[str, str], str] = {
    ("benchmark", "instances"): "gpu_instances",
    ("benchmark", "gpu"): "gpu_instances",
    ("benchmark", "cpu"): "cpu_instances",
    ("profiles", "wave"): "waveform",
    ("profiles", "out"): "out_dir",
    ("profiles", "max_regs"): "max_registers",
    ("profiles", "device"): "device_id",
    ("top", "profile"): "profiles",
    ("top", "bench"): "benchmark",
}

_TEMPLATE_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_GH_OWNER_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\Z")
_GH_REPO_RE = re.compile(r"\A[A-Za-z0-9._-]{1,100}\Z")
_GH_REF_RE = re.compile(r"\A[A-Za-z0-9._/+~^-]{1,128}\Z")
_WIN_DRIVE_RE = re.compile(r"\A[A-Za-z]:")

_TEXT_RENDER_EXTS = frozenset({
    ".toml",
    ".py",
    ".sv",
    ".svh",
    ".v",
    ".vh",
    ".f",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".cfg",
    ".ini",
})
_TEXT_RENDER_NAMES = frozenset({".gitignore", "Makefile", "README"})
_SKIP_COPY_DIRS = frozenset({".git", "__pycache__", ".rtljet_cache", ".pytest_cache", "build"})


class ProjectError(RuntimeError):
    """Structured error raised by `rtljet init` and project-mode `rtljet run`."""


def _default_template_registry_url() -> str:
    base = _default_cdn_base().rsplit("/", 1)[0]
    return f"{base}/templates/registry.json"


def _default_github_base_url() -> str:
    env_base = os.environ.get("RTLJET_GITHUB_BASE_URL", "").strip()
    if env_base:
        return env_base.rstrip("/")
    scheme = "https"
    host = "github.com"
    return f"{scheme}://{host}"


def sanitize_module_identifier(name: str) -> str:
    """Derive a valid SystemVerilog / Python identifier from a project directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_").lower()
    if not cleaned:
        return "rtl_top"
    if cleaned[0].isdigit():
        cleaned = f"dut_{cleaned}"
    return cleaned


# ---------------------------------------------------------------------------
# Built-in Project Templates (Offline, Zero-Dependency, Immediately Runnable)
# ---------------------------------------------------------------------------

_COMMON_GITIGNORE = """\
build/
.rtljet_cache/
__pycache__/
*.pyc
*.vcd
*.fst
*.tape
"""


@dataclass(frozen=True)
class BuiltinTemplate:
    name: str
    summary: str
    files: Mapping[str, str]
    category: str = "template"  # "template" | "example"


def _make_builtin_templates() -> dict[str, BuiltinTemplate]:
    starter_sv = """\
module acc_dut (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] step,
    output logic [7:0] count,
    output logic       parity
);
    always_ff @(posedge clk) begin
        if (!rst_n)
            count <= 8'h00;
        else if (en)
            count <= count + step;
    end
    assign parity = ^count;
endmodule
"""
    starter_bench = """\
\"\"\"RTLJet verification bench for {{project_name}} (@bfm + stateful @ref_model + assertions + coverage).\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet.verify import Bench, State, bfm, ref_model, u1, u8

ROOT = Path(__file__).resolve().parent.parent


class DriverState(State):
    en: u1 = 0
    step: u8 = 1


@bfm(name="AccDriver")
class AccDriver:
    state: DriverState
    drive_ports = {"en": (u1, 0), "step": (u8, 1)}
    observe_ports = {}

    def drive(self, st: DriverState, out) -> None:
        out.en = st.en
        out.step = st.step

    def step(self, st: DriverState, bus, rng) -> None:
        r = rng.u32()
        st.en = u1(1) if ((r & 3) != 0) else u1(0)
        st.step = u8(((r >> 2) % 15) + 1)


class AccState(State):
    acc: u8 = 0


@ref_model
def acc_ref(st: AccState, step: u8) -> u8:
    st.acc = (st.acc + step) & u8(0xFF)
    return st.acc


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="acc_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb.attach(AccDriver, name="drv", ports={"en": "en", "step": "step"})
    tb.compare(
        acc_ref,
        name="acc_model",
        step_on="en",
        inputs={"step": "step"},
        outputs="count",
        align="fixed",
        latency=1,
    )
    tb.assert_always("nonzero_step_when_en", "en -> (step > 0)")
    tb.cover("count_range", "count", bins={"low": (0, 63), "mid": (64, 191), "high": (192, 255)})
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=64, cycles=128, seed=1, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed} throughput={res.gcycles_per_sec:.3f} Gcycles/s")
"""
    starter_toml = """\
[project]
name = "{{project_name}}"
entry = "tb/bench.py"
default_profile = "default"

[profiles.default]
backend = "auto"
instances = 256
cpu_instances = 4
cycles = 128
seed = 1
out_dir = "build/default"

[profiles.gpu]
backend = "gpu"
instances = 16384
cycles = 1000
seed = 1
out_dir = "build/gpu"

[profiles.cpu]
backend = "cpu"
instances = 4
cycles = 128
seed = 1
waveform = "build/cpu/wave.vcd"
out_dir = "build/cpu"
"""
    starter_readme = """\
# {{project_name}}

RTLJet verification project initialized from the `starter` template.

## Quick Start

```bash
rtljet run                  # Run default profile (auto GPU, or Verilator CPU if no GPU)
rtljet run --profile cpu    # Run on Verilator CPU and dump build/cpu/wave.vcd
rtljet run --profile gpu    # Run full-scale GPU batch verification
```
"""

    blank_sv = """\
module {{module_name}} (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    input  logic [7:0] in_data,
    output logic       out_valid,
    output logic [7:0] out_data
);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_data  <= 8'h00;
        end else begin
            out_valid <= in_valid;
            out_data  <= in_data;
        end
    end
endmodule
"""
    blank_bench = """\
\"\"\"Minimal RTLJet verification bench for {{project_name}}.\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet.verify import Bench, State, bfm, u1, u8

ROOT = Path(__file__).resolve().parent.parent


class PipeDriverState(State):
    in_valid: u1 = 0
    in_data: u8 = 0


@bfm(name="PipeDriver")
class PipeDriver:
    state: PipeDriverState
    drive_ports = {"in_valid": (u1, 0), "in_data": (u8, 0)}
    observe_ports = {}

    def drive(self, st: PipeDriverState, out) -> None:
        out.in_valid = st.in_valid
        out.in_data = st.in_data

    def step(self, st: PipeDriverState, bus, rng) -> None:
        r = rng.u32()
        st.in_valid = u1(1) if ((r & 3) != 0) else u1(0)
        st.in_data = u8((r >> 2) & 0xFF)


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="{{module_name}}",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb.attach(PipeDriver, name="drv", ports={"in_valid": "in_valid", "in_data": "in_data"})
    tb.assert_always("pipe_valid", "prev(in_valid) -> out_valid")
    tb.assert_always("pipe_data", "prev(in_valid) -> (out_data == prev(in_data))")
    tb.cover("out_seen", "out_valid")
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=64, cycles=64, seed=1, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed}")
"""
    blank_readme = """\
# {{project_name}}

Minimal RTLJet verification project initialized from the `blank` template.

## Quick Start

```bash
rtljet run
rtljet run --profile cpu
```
"""

    apb3_sv = """\
module apb_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_psel,
    input  logic        m_penable,
    input  logic        m_pwrite,
    input  logic [31:0] m_paddr,
    input  logic [31:0] m_pwdata,
    input  logic [3:0]  m_pstrb,
    output logic        m_pready,
    output logic [31:0] m_prdata,
    output logic        m_pslverr,
    output logic        s_psel,
    output logic        s_penable,
    output logic        s_pwrite,
    output logic [31:0] s_paddr,
    output logic [31:0] s_pwdata,
    output logic [3:0]  s_pstrb,
    input  logic        s_pready,
    input  logic [31:0] s_prdata,
    input  logic        s_pslverr
);
    assign s_psel    = m_psel;
    assign s_penable = m_penable;
    assign s_pwrite  = m_pwrite;
    assign s_paddr   = m_paddr;
    assign s_pwdata  = m_pwdata;
    assign s_pstrb   = m_pstrb;
    assign m_pready  = s_pready;
    assign m_prdata  = s_prdata;
    assign m_pslverr = s_pslverr;
endmodule
"""
    apb3_bench = """\
\"\"\"APB3/APB4 verification bench for {{project_name}} using rtljet.stdlib.\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet import Bench, check_eq, sequencer, stdlib, u1, u8, u32

ROOT = Path(__file__).resolve().parent.parent

_DRV, _OBS = stdlib.apb3_master_ports(addr_width=32, data_width=32, has_pstrb=True, has_pslverr=True)


@sequencer(name="Apb4MasterSeq", drive_ports=_DRV, observe_ports=_OBS)
async def _apb_seq(bus) -> None:
    await stdlib.apb_write_strb(bus, u32(0x08), u32(0x1122_3344), u8(0xF))
    check_eq(bus.pslverr, u1(0), "apb_wr_ok")
    await stdlib.apb_write_strb(bus, u32(0x08), u32(0x00AA_00BB), u8(0x5))
    got: u32 = await stdlib.apb_read_strb(bus, u32(0x08))
    check_eq(got, u32(0x11AA_33BB), "apb_rd_match")


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="apb_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        stop_on_all_done=True,
    )
    tb.attach(_apb_seq, name="master", ports=stdlib.apb3_ports("m_", has_pstrb=True, has_pslverr=True))
    tb.attach(
        stdlib.make_apb3_slave_mem_bfm(depth=16, wait_cycles=1, has_pstrb=True, has_pslverr=True),
        name="slave",
        ports=stdlib.apb3_ports("s_", has_pstrb=True, has_pslverr=True),
    )
    stdlib.attach_apb3_protocol_checks(tb, prefix="s_", has_pstrb=True, has_pslverr=True, name_prefix="apb4")
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=64, cycles=64, seed=1, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed}")
"""
    apb3_readme = """\
# {{project_name}}

APB3/APB4 protocol verification starter using `rtljet.stdlib`.

## Quick Start

```bash
rtljet run
rtljet run --profile cpu
rtljet run --profile gpu
```
"""

    axil_sv = """\
module axil_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_awvalid, output logic        m_awready, input  logic [31:0] m_awaddr,
    input  logic        m_wvalid,  output logic        m_wready,  input  logic [31:0] m_wdata,  input logic [3:0] m_wstrb,
    output logic        m_bvalid,  input  logic        m_bready,  output logic [1:0]  m_bresp,
    input  logic        m_arvalid, output logic        m_arready, input  logic [31:0] m_araddr,
    output logic        m_rvalid,  input  logic        m_rready,  output logic [31:0] m_rdata,  output logic [1:0] m_rresp,
    output logic        s_awvalid, input  logic        s_awready, output logic [31:0] s_awaddr,
    output logic        s_wvalid,  input  logic        s_wready,  output logic [31:0] s_wdata,  output logic [3:0] s_wstrb,
    input  logic        s_bvalid,  output logic        s_bready,  input  logic [1:0]  s_bresp,
    output logic        s_arvalid, input  logic        s_arready, output logic [31:0] s_araddr,
    input  logic        s_rvalid,  output logic        s_rready,  input  logic [31:0] s_rdata,  input  logic [1:0] s_rresp
);
    assign s_awvalid = m_awvalid; assign m_awready = s_awready; assign s_awaddr = m_awaddr;
    assign s_wvalid  = m_wvalid;  assign m_wready  = s_wready;  assign s_wdata  = m_wdata;  assign s_wstrb = m_wstrb;
    assign m_bvalid  = s_bvalid;  assign s_bready  = m_bready;  assign m_bresp  = s_bresp;
    assign s_arvalid = m_arvalid; assign m_arready = s_arready; assign s_araddr = m_araddr;
    assign m_rvalid  = s_rvalid;  assign s_rready  = m_rready;  assign m_rdata  = s_rdata;  assign m_rresp = s_rresp;
endmodule
"""
    axil_bench = """\
\"\"\"AXI4-Lite verification bench for {{project_name}} using rtljet.stdlib.\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet import Bench, check_eq, sequencer, stdlib, u8, u32

ROOT = Path(__file__).resolve().parent.parent

_DRV, _OBS = stdlib.axi4_lite_master_ports(addr_width=32, data_width=32)


@sequencer(name="AxilMasterSeq", drive_ports=_DRV, observe_ports=_OBS)
async def _axil_seq(bus) -> None:
    await stdlib.axil_write_skewed(bus, u32(0x10), u32(0xDEAD_BEEF), u8(0xF), u32(1))
    await stdlib.axil_write_skewed(bus, u32(0x10), u32(0x0000_CAFE), u8(0x3), u32(2))
    got: u32 = await stdlib.axil_read(bus, u32(0x10))
    check_eq(got, u32(0xDEAD_CAFE), "axil_rd_match")


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="axil_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        stop_on_all_done=True,
    )
    tb.attach(_axil_seq, name="master", ports=stdlib.axi4_lite_ports("m_"))
    tb.attach(
        stdlib.make_axi4_lite_slave_bfm(depth=16, aw_ready_prob=0.8, w_ready_prob=0.8, ar_ready_prob=0.8),
        name="slave",
        ports=stdlib.axi4_lite_ports("s_"),
    )
    stdlib.attach_axi4_lite_protocol_checks(tb, prefix="s_", name_prefix="axil")
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=64, cycles=96, seed=1, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed}")
"""
    axil_readme = """\
# {{project_name}}

AXI4-Lite protocol verification starter using `rtljet.stdlib`.

## Quick Start

```bash
rtljet run
rtljet run --profile cpu
rtljet run --profile gpu
```
"""

    axis_sv = """\
module axis_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_tvalid,
    output logic        m_tready,
    input  logic [31:0] m_tdata,
    input  logic        m_tlast,
    output logic        s_tvalid,
    input  logic        s_tready,
    output logic [31:0] s_tdata,
    output logic        s_tlast
);
    assign s_tvalid = m_tvalid;
    assign m_tready = s_tready;
    assign s_tdata  = m_tdata;
    assign s_tlast  = m_tlast;
endmodule
"""
    axis_bench = """\
\"\"\"AXI4-Stream verification bench for {{project_name}} using rtljet.stdlib.\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet import Bench, stdlib

ROOT = Path(__file__).resolve().parent.parent


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="axis_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb.attach(
        stdlib.make_axis_source_bfm(data_width=32, frame_len=4, total_frames=4, bubble_prob=0.2, has_last=True),
        name="src",
        ports=stdlib.axis_ports("m_", has_last=True),
    )
    tb.attach(
        stdlib.make_axis_sink_bfm(data_width=32, ready_prob=0.75, has_last=True, expected_frame_len=4),
        name="snk",
        ports=stdlib.axis_ports("s_", has_last=True),
    )
    stdlib.attach_axis_protocol_checks(tb, prefix="s_", has_last=True, name_prefix="axis")
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=64, cycles=96, seed=1, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed}")
"""
    axis_readme = """\
# {{project_name}}

AXI4-Stream verification starter using `rtljet.stdlib`.

## Quick Start

```bash
rtljet run
rtljet run --profile cpu
rtljet run --profile gpu
```
"""

    sram_sv = """\
module sram_dut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        m_req,
    input  logic        m_we,
    input  logic [31:0] m_addr,
    input  logic [31:0] m_wdata,
    input  logic [3:0]  m_wstrb,
    output logic        m_ready,
    output logic        m_rvalid,
    output logic [31:0] m_rdata,
    output logic        s_req,
    output logic        s_we,
    output logic [31:0] s_addr,
    output logic [31:0] s_wdata,
    output logic [3:0]  s_wstrb,
    input  logic        s_ready,
    input  logic        s_rvalid,
    input  logic [31:0] s_rdata
);
    assign s_req    = m_req;
    assign s_we     = m_we;
    assign s_addr   = m_addr;
    assign s_wdata  = m_wdata;
    assign s_wstrb  = m_wstrb;
    assign m_ready  = s_ready;
    assign m_rvalid = s_rvalid;
    assign m_rdata  = s_rdata;
endmodule
"""
    sram_bench = """\
\"\"\"Synchronous SRAM verification bench for {{project_name}} using rtljet.stdlib.\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet import Bench, await_until, check_eq, sequencer, stdlib, tick, u1, u8, u32

ROOT = Path(__file__).resolve().parent.parent


@sequencer(
    name="SramTestSeq",
    drive_ports={"req": (u1, 0), "we": (u1, 0), "addr": (u32, 0), "wdata": (u32, 0), "wstrb": (u8, 0xF)},
    observe_ports={"ready": u1, "rvalid": u1, "rdata": u32},
)
async def _sram_seq(bus) -> None:
    bus.req = u1(1)
    bus.we = u1(1)
    bus.addr = u32(3)
    bus.wdata = u32(0x1122_3344)
    bus.wstrb = u8(0xF)
    await await_until(bus.ready == 1, timeout=16)
    bus.addr = u32(3)
    bus.wdata = u32(0x00AA_00BB)
    bus.wstrb = u8(0x5)
    await await_until(bus.ready == 1, timeout=16)
    bus.we = u1(0)
    bus.addr = u32(3)
    await await_until(bus.ready == 1, timeout=16)
    bus.req = u1(0)
    await await_until(bus.rvalid == 1, timeout=16)
    check_eq(bus.rdata, u32(0x11AA_33BB), "sram_wstrb_readback")
    await tick(1)


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="sram_dut",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        stop_on_all_done=True,
    )
    tb.attach(_sram_seq, name="master", ports=stdlib.sram_ports("m_", has_wstrb=True))
    tb.attach(
        stdlib.make_sync_sram_bfm(depth=16, rd_latency=2, stall_prob=0.25, has_wstrb=True),
        name="sram",
        ports=stdlib.sram_ports("s_", has_wstrb=True),
    )
    stdlib.attach_sram_protocol_checks(tb, prefix="s_", has_wstrb=True, name_prefix="sram_chk")
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=64, cycles=64, seed=1, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed}")
"""
    sram_readme = """\
# {{project_name}}

Synchronous SRAM protocol verification starter using `rtljet.stdlib`.

## Quick Start

```bash
rtljet run
rtljet run --profile cpu
rtljet run --profile gpu
```
"""

    raw_sv = """\
module {{module_name}} (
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
    raw_toml = """\
[project]
name = "{{project_name}}"
top = "{{module_name}}"
filelists_rel = ["rtl/design.f"]
frontend = "yosys"
mode = "auto"
default_profile = "default"

[profiles.default]
backend = "gpu"
instances = 4096
cycles = 1000
seed = 1
out_dir = "build/default"

[profiles.stress]
backend = "gpu"
instances = 65536
cycles = 10000
seed = 1
out_dir = "build/stress"
"""
    raw_readme = """\
# {{project_name}}

Pure-RTL GPU batch simulation project initialized from the `raw` template.

## Quick Start

```bash
rtljet run
rtljet run --profile stress
```
"""

    return {
        "starter": BuiltinTemplate(
            name="starter",
            summary="Verify starter with @bfm driver, stateful @ref_model reference model, assertions & coverage (GPU+CPU)",
            files={
                "rtljet.toml": starter_toml,
                "rtl/design.f": "acc_dut.sv\n",
                "rtl/acc_dut.sv": starter_sv,
                "tb/bench.py": starter_bench,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": starter_readme,
            },
        ),
        "blank": BuiltinTemplate(
            name="blank",
            summary="Minimal runnable RTL + Bench skeleton ready for your own Verilog/SV IP",
            files={
                "rtljet.toml": starter_toml,
                "rtl/design.f": "{{module_name}}.sv\n",
                "rtl/{{module_name}}.sv": blank_sv,
                "tb/bench.py": blank_bench,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": blank_readme,
            },
        ),
        "apb3": BuiltinTemplate(
            name="apb3",
            summary="APB3/APB4 verification starter with @sequencer, Slave Memory BFM & protocol checks",
            files={
                "rtljet.toml": starter_toml,
                "rtl/design.f": "apb_dut.sv\n",
                "rtl/apb_dut.sv": apb3_sv,
                "tb/bench.py": apb3_bench,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": apb3_readme,
            },
        ),
        "axi4-lite": BuiltinTemplate(
            name="axi4-lite",
            summary="AXI4-Lite verification starter with skewed AW/W @sequencer, Slave BFM & protocol checks",
            files={
                "rtljet.toml": starter_toml,
                "rtl/design.f": "axil_dut.sv\n",
                "rtl/axil_dut.sv": axil_sv,
                "tb/bench.py": axil_bench,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": axil_readme,
            },
        ),
        "axis": BuiltinTemplate(
            name="axis",
            summary="AXI4-Stream verification starter with Source/Sink BFMs & backpressure checks",
            files={
                "rtljet.toml": starter_toml,
                "rtl/design.f": "axis_dut.sv\n",
                "rtl/axis_dut.sv": axis_sv,
                "tb/bench.py": axis_bench,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": axis_readme,
            },
        ),
        "sram": BuiltinTemplate(
            name="sram",
            summary="Synchronous SRAM verification starter with byte-strobe @sequencer & pipelined SRAM BFM",
            files={
                "rtljet.toml": starter_toml,
                "rtl/design.f": "sram_dut.sv\n",
                "rtl/sram_dut.sv": sram_sv,
                "tb/bench.py": sram_bench,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": sram_readme,
            },
        ),
        "raw": BuiltinTemplate(
            name="raw",
            summary="Pure-RTL GPU batch simulation project (no Python testbench; compiles & runs rtljet.toml directly)",
            files={
                "rtljet.toml": raw_toml,
                "rtl/design.f": "{{module_name}}.sv\n",
                "rtl/{{module_name}}.sv": raw_sv,
                ".gitignore": _COMMON_GITIGNORE,
                "README.md": raw_readme,
            },
        ),
        "viterbi": _make_viterbi_example(),
        "cipher": _make_cipher_example(),
        "dma-ctrl": _make_dma_ctrl_example(),
    }


def _make_viterbi_example() -> BuiltinTemplate:
    viterbi_sv = """\
module ble_viterbi (
    input  logic              clk,
    input  logic              rst_n,
    input  logic signed [2:0] rx_llr,
    input  logic              in_valid,
    output logic              dec_bit,
    output logic              out_valid
);
    // K=4 rate-1/2 soft-decision Viterbi decoder (8 states, 8-step register-exchange traceback)
    // Generator polynomials: g0 = 1+X+X^2+X^3 (0xF), g1 = 1+X^2+X^3 (0xD)
    logic              have_first;
    logic signed [2:0] sym0;
    logic signed [7:0] pm   [0:7];
    logic [7:0]        surv [0:7];
    logic [3:0]        fill_cnt;
    logic              out_v_reg;
    logic              out_b_reg;

    wire signed [7:0] l0 = {{5{sym0[2]}}, sym0};
    wire signed [7:0] l1 = {{5{rx_llr[2]}}, rx_llr};

    logic signed [7:0] pm_next   [0:7];
    logic [7:0]        surv_next [0:7];
    logic signed [7:0] pm_norm   [0:7];

    function automatic logic [1:0] enc_dibit(input logic [2:0] st, input logic inp);
        logic g0, g1;
        g0 = inp ^ st[0] ^ st[1] ^ st[2];
        g1 = inp ^ st[1] ^ st[2];
        enc_dibit = {g1, g0};
    endfunction

    function automatic logic signed [7:0] bm_val(
        input logic [1:0]        dib,
        input logic signed [7:0] a,
        input logic signed [7:0] b
    );
        logic signed [7:0] t0, t1;
        t0 = dib[0] ? a : -a;
        t1 = dib[1] ? b : -b;
        bm_val = t0 + t1;
    endfunction

    integer sc, sf;
    logic [2:0] p0, p1;
    logic inp_b;
    logic signed [7:0] m0, m1, base_pm;
    logic [2:0] best_st;
    logic signed [7:0] best_pm;

    always_comb begin
        for (sc = 0; sc < 8; sc = sc + 1) begin
            inp_b = sc[0];
            p0 = {1'b0, sc[2:1]};
            p1 = {1'b1, sc[2:1]};
            m0 = pm[p0] + bm_val(enc_dibit(p0, inp_b), l0, l1);
            m1 = pm[p1] + bm_val(enc_dibit(p1, inp_b), l0, l1);
            if (m0 >= m1) begin
                pm_next[sc]   = m0;
                surv_next[sc] = {surv[p0][6:0], inp_b};
            end else begin
                pm_next[sc]   = m1;
                surv_next[sc] = {surv[p1][6:0], inp_b};
            end
        end
        base_pm = pm_next[0];
        for (sc = 0; sc < 8; sc = sc + 1)
            pm_norm[sc] = pm_next[sc] - base_pm;

        best_st = 3'd0;
        best_pm = pm_norm[0];
        for (sc = 1; sc < 8; sc = sc + 1) begin
            if (pm_norm[sc] > best_pm) begin
                best_pm = pm_norm[sc];
                best_st = sc[2:0];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            have_first <= 1'b0;
            sym0       <= 3'sd0;
            fill_cnt   <= 4'd0;
            out_v_reg  <= 1'b0;
            out_b_reg  <= 1'b0;
            pm[0]      <= 8'sd0;
            surv[0]    <= 8'd0;
            for (sf = 1; sf < 8; sf = sf + 1) begin
                pm[sf]   <= -8'sd64;
                surv[sf] <= 8'd0;
            end
        end else begin
            out_v_reg <= 1'b0;
            if (in_valid) begin
                if (!have_first) begin
                    sym0       <= rx_llr;
                    have_first <= 1'b1;
                end else begin
                    have_first <= 1'b0;
                    for (sf = 0; sf < 8; sf = sf + 1) begin
                        pm[sf]   <= pm_norm[sf];
                        surv[sf] <= surv_next[sf];
                    end
                    if (fill_cnt < 4'd7) begin
                        fill_cnt <= fill_cnt + 4'd1;
                    end else begin
                        out_v_reg <= 1'b1;
                        out_b_reg <= surv_next[best_st][7];
                    end
                end
            end
        end
    end

    assign dec_bit   = out_b_reg;
    assign out_valid = out_v_reg;
endmodule
"""
    viterbi_bench = """\
\"\"\"Soft-decision K=4 Viterbi FEC channel bench (GPU + Verilator CPU 0-Diff).\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet.verify import Bench, State, bfm, check_eq, u1, u8, u32

ROOT = Path(__file__).resolve().parent.parent


class FecChannelState(State):
    in_valid: u1 = 0
    rx_llr: u8 = 0
    phase: u1 = 0
    enc_sr: u8 = 0
    sym1_bit: u1 = 0
    tx_hist: u32 = 0
    flip_cd: u8 = 0


@bfm(name="FecChannelBfm")
class FecChannelBfm:
    state: FecChannelState
    drive_ports = {"in_valid": (u1, 0), "rx_llr": (u8, 0)}
    observe_ports = {"dec_bit": u1, "out_valid": u1}

    def drive(self, st: FecChannelState, out) -> None:
        out.in_valid = st.in_valid
        out.rx_llr = st.rx_llr

    def step(self, st: FecChannelState, bus, rng) -> None:
        if bus.out_valid == 1:
            exp_bit: u1 = u1((st.tx_hist >> u32(8)) & u32(1))
            check_eq(bus.dec_bit, exp_bit, "viterbi_fec_match")

        r: u32 = rng.u32()
        st.in_valid = u1(1)
        sym: u1 = u1(0)
        if st.phase == 0:
            inp: u1 = u1(r & u32(1))
            s0: u1 = u1(st.enc_sr & u8(1))
            s1: u1 = u1((st.enc_sr >> u8(1)) & u8(1))
            s2: u1 = u1((st.enc_sr >> u8(2)) & u8(1))
            g0: u1 = inp ^ s0 ^ s1 ^ s2
            g1: u1 = inp ^ s1 ^ s2
            st.enc_sr = u8(((st.enc_sr << u8(1)) | u8(inp)) & u8(7))
            st.tx_hist = (st.tx_hist << u32(1)) | u32(inp)
            sym = g0
            st.sym1_bit = g1
            st.phase = u1(1)
        else:
            sym = st.sym1_bit
            st.phase = u1(0)

        # Inject sparse soft-decision channel flips & fading that K=4 Viterbi must correct 100%
        mag: u8 = u8(3)
        noise_flip: u1 = u1(0)
        if st.flip_cd > u8(0):
            st.flip_cd = st.flip_cd - u8(1)
        elif ((r >> u32(8)) & u32(31)) == u32(0):
            noise_flip = u1(1)
            mag = u8(1)
            st.flip_cd = u8(16)
        else:
            mag = u8(2) if (((r >> u32(16)) & u32(3)) == u32(0)) else u8(3)

        eff_sym: u1 = sym ^ noise_flip
        if eff_sym == 1:
            st.rx_llr = mag & u8(7)
        else:
            st.rx_llr = (u8(8) - mag) & u8(7)


def build_bench() -> Bench:
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="ble_viterbi",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb.attach(
        FecChannelBfm,
        name="chan",
        ports={
            "in_valid": "in_valid",
            "rx_llr": "rx_llr",
            "dec_bit": "dec_bit",
            "out_valid": "out_valid",
        },
    )
    tb.cover("decoded", "out_valid")
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=4096, cycles=1000, seed=42, warmup=True, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed} throughput={res.gcycles_per_sec:.3f} Gcycles/s ({res.elapsed_ms:.2f} ms)")
"""
    viterbi_toml = """\
[project]
name = "{{project_name}}"
entry = "tb/bench.py"
default_profile = "default"

[profiles.default]
backend = "auto"
instances = 1024
cpu_instances = 8
cycles = 512
seed = 42
out_dir = "build/default"

[profiles.gpu]
backend = "gpu"
instances = 65536
cycles = 1000
seed = 42
warmup = true
out_dir = "build/gpu"

[profiles.cpu]
backend = "cpu"
instances = 8
cycles = 512
seed = 42
waveform = "build/cpu/wave.vcd"
out_dir = "build/cpu"

[benchmark]
gpu_instances = 65536
cpu_instances = 256
cycles = 1000
parity_instances = 16
parity_cycles = 512
seed = 42
"""
    viterbi_readme = """\
# {{project_name}}

K=4 rate-1/2 soft-decision Viterbi FEC channel benchmark & verification showcase.

## Quick Start

```bash
rtljet benchmark              # 0-Diff check + Verilator (1-core & all-core) vs GPU speedup
rtljet run                    # Run default profile
rtljet run --profile cpu      # Run on Verilator CPU and dump build/cpu/wave.vcd
rtljet run --profile gpu      # Run 65,536 parallel channels on GPU
```
"""
    return BuiltinTemplate(
        name="viterbi",
        summary="K=4 rate-1/2 soft-decision Viterbi FEC channel (GPU vs Verilator benchmark)",
        category="example",
        files={
            "rtljet.toml": viterbi_toml,
            "rtl/design.f": "ble_viterbi.sv\n",
            "rtl/ble_viterbi.sv": viterbi_sv,
            "tb/bench.py": viterbi_bench,
            ".gitignore": _COMMON_GITIGNORE,
            "README.md": viterbi_readme,
        },
    )


def _make_cipher_example() -> BuiltinTemplate:
    cipher_sv = """\
module arx_cipher_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [63:0] key,
    input  logic [63:0] pt,
    output logic [63:0] ct
);
    logic [31:0] l0, r0, l1, r1;
    logic [31:0] f0, f1;

    always_comb begin
        f0 = ((r0 << 7) | (r0 >> 25)) + (key[31:0] ^ l0);
        f1 = ((r1 << 11) | (r1 >> 21)) + (key[63:32] ^ l1);
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            l0 <= 32'h0123_4567;
            r0 <= 32'h89ab_cdef;
            l1 <= 32'hfedc_ba98;
            r1 <= 32'h7654_3210;
        end else begin
            l0 <= r0 ^ pt[31:0];
            r0 <= l0 ^ f0 ^ pt[63:32];
            l1 <= r1 ^ l0;
            r1 <= l1 ^ f1 ^ r0;
        end
    end

    assign ct = {l1, r1};
endmodule
"""
    cipher_toml = """\
[project]
name = "{{project_name}}"
top = "arx_cipher_pipe"
filelists_rel = ["rtl/design.f"]
frontend = "yosys"
mode = "bitsliced"
default_profile = "default"

[profiles.default]
backend = "gpu"
mode = "bitsliced"
instances = 65536
cycles = 2000
seed = 42
warmup = true
out_dir = "build/bitsliced"

[profiles.word]
backend = "gpu"
mode = "word"
instances = 65536
cycles = 2000
seed = 42
warmup = true
out_dir = "build/word"

[benchmark]
gpu_instances = 65536
cpu_instances = 512
cycles = 2000
parity_instances = 32
parity_cycles = 200
seed = 42
"""
    cipher_readme = """\
# {{project_name}}

64-bit ARX/Feistel cipher pipeline throughput showcase (`bitsliced` `lop3.b32` & `word` backends).

## Quick Start

```bash
rtljet benchmark              # Compare 32-way bitsliced GPU vs Verilator (1-core & all-core)
rtljet benchmark --mode word  # Compare word-level GPU backend vs Verilator
rtljet run                    # Run 65,536 x 2,000 batch simulation on GPU
```
"""
    return BuiltinTemplate(
        name="cipher",
        summary="64-bit ARX/Feistel cipher pipeline (bitsliced lop3.b32 & word throughput benchmark)",
        category="example",
        files={
            "rtljet.toml": cipher_toml,
            "rtl/design.f": "arx_cipher_pipe.sv\n",
            "rtl/arx_cipher_pipe.sv": cipher_sv,
            ".gitignore": _COMMON_GITIGNORE,
            "README.md": cipher_readme,
        },
    )


def _make_dma_ctrl_example() -> BuiltinTemplate:
    dma_sv = """\
`ifndef DMA_BUG_STALL_CORRUPT
`define DMA_BUG_STALL_CORRUPT 0
`endif

module dma_sram_ctrl #(
    parameter int BUG_STALL_CORRUPT = `DMA_BUG_STALL_CORRUPT
) (
    input  logic        clk,
    input  logic        rst_n,

    // APB3 Slave CSR Interface
    input  logic        psel,
    input  logic        penable,
    input  logic        pwrite,
    input  logic [7:0]  paddr,
    input  logic [31:0] pwdata,
    output logic        pready,
    output logic [31:0] prdata,

    // Hardware Status & Interrupt Outputs
    output logic        irq_done,
    output logic        dma_busy,

    // Master SRAM Bus Interface (64-word address space)
    output logic        mem_req,
    output logic        mem_we,
    output logic [5:0]  mem_addr,
    output logic [31:0] mem_wdata,
    input  logic        mem_ready,
    input  logic        mem_rvalid,
    input  logic [31:0] mem_rdata
);
    localparam logic [7:0] ADDR_SRC_ADDR   = 8'h00;
    localparam logic [7:0] ADDR_DST_ADDR   = 8'h04;
    localparam logic [7:0] ADDR_LEN        = 8'h08;
    localparam logic [7:0] ADDR_CTRL       = 8'h0C;
    localparam logic [7:0] ADDR_STATUS     = 8'h10;
    localparam logic [7:0] ADDR_XFER_CRC   = 8'h14;
    localparam logic [7:0] ADDR_XFER_COUNT = 8'h18;

    localparam logic [2:0] S_IDLE    = 3'd0;
    localparam logic [2:0] S_RD_REQ  = 3'd1;
    localparam logic [2:0] S_RD_WAIT = 3'd2;
    localparam logic [2:0] S_WR_REQ  = 3'd3;
    localparam logic [2:0] S_WR_DONE = 3'd4;
    localparam logic [2:0] S_DONE    = 3'd5;

    logic [5:0]  src_addr_q;
    logic [5:0]  dst_addr_q;
    logic [4:0]  len_q;
    logic [2:0]  state_q;
    logic [5:0]  cur_src_q;
    logic [5:0]  cur_dst_q;
    logic [4:0]  beats_done_q;
    logic [31:0] rd_data_q;
    logic [31:0] xfer_crc_q;
    logic [15:0] xfer_count_q;
    logic [1:0]  wr_stall_cnt_q;
    logic        done_q;
    logic        err_q;

    wire apb_access = psel && penable;
    wire apb_write  = apb_access && pwrite;
    wire is_active  = (state_q != S_IDLE) && (state_q != S_DONE);
    wire len_valid  = (len_q != 5'd0) && (len_q <= 5'd16);

    assign pready   = apb_access;
    assign irq_done = done_q;
    assign dma_busy = is_active;

    always_comb begin
        prdata = 32'd0;
        case (paddr)
            ADDR_SRC_ADDR:   prdata = {26'd0, src_addr_q};
            ADDR_DST_ADDR:   prdata = {26'd0, dst_addr_q};
            ADDR_LEN:        prdata = {27'd0, len_q};
            ADDR_CTRL:       prdata = 32'd0;
            ADDR_STATUS:     prdata = {23'd0, beats_done_q, 1'b0, err_q, done_q, is_active};
            ADDR_XFER_CRC:   prdata = xfer_crc_q;
            ADDR_XFER_COUNT: prdata = {16'd0, xfer_count_q};
            default:         prdata = 32'd0;
        endcase
    end

    always_comb begin
        mem_req   = 1'b0;
        mem_we    = 1'b0;
        mem_addr  = 6'd0;
        mem_wdata = 32'd0;
        case (state_q)
            S_RD_REQ: begin
                mem_req  = 1'b1;
                mem_we   = 1'b0;
                mem_addr = cur_src_q;
            end
            S_WR_REQ: begin
                mem_req   = 1'b1;
                mem_we    = 1'b1;
                mem_addr  = cur_dst_q;
                mem_wdata = rd_data_q;
            end
            default: begin
                mem_req   = 1'b0;
                mem_we    = 1'b0;
                mem_addr  = 6'd0;
                mem_wdata = 32'd0;
            end
        endcase
    end

    wire [31:0] crc_rot    = {xfer_crc_q[30:0], xfer_crc_q[31]};
    wire [31:0] crc_next   = crc_rot ^ rd_data_q ^ 32'h9E37_79B9;
    wire [4:0]  beats_next = beats_done_q + 5'd1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            src_addr_q     <= 6'd0;
            dst_addr_q     <= 6'd0;
            len_q          <= 5'd0;
            state_q        <= S_IDLE;
            cur_src_q      <= 6'd0;
            cur_dst_q      <= 6'd0;
            beats_done_q   <= 5'd0;
            rd_data_q      <= 32'd0;
            xfer_crc_q     <= 32'd0;
            xfer_count_q   <= 16'd0;
            wr_stall_cnt_q <= 2'd0;
            done_q         <= 1'b0;
            err_q          <= 1'b0;
        end else begin
            if (apb_write && !is_active) begin
                case (paddr)
                    ADDR_SRC_ADDR: src_addr_q <= pwdata[5:0];
                    ADDR_DST_ADDR: dst_addr_q <= pwdata[5:0];
                    ADDR_LEN:      len_q      <= pwdata[4:0];
                    default: ;
                endcase
            end

            case (state_q)
                S_IDLE, S_DONE: begin
                    if (apb_write && (paddr == ADDR_CTRL)) begin
                        if (pwdata[1]) begin
                            done_q  <= 1'b0;
                            err_q   <= 1'b0;
                            state_q <= S_IDLE;
                        end else if (pwdata[0]) begin
                            done_q         <= 1'b0;
                            err_q          <= 1'b0;
                            beats_done_q   <= 5'd0;
                            xfer_crc_q     <= 32'd0;
                            wr_stall_cnt_q <= 2'd0;
                            if (!len_valid) begin
                                err_q   <= 1'b1;
                                state_q <= S_IDLE;
                            end else begin
                                cur_src_q <= src_addr_q;
                                cur_dst_q <= dst_addr_q;
                                state_q   <= S_RD_REQ;
                            end
                        end
                    end
                end

                S_RD_REQ: begin
                    if (mem_ready) begin
                        state_q <= S_RD_WAIT;
                    end
                end

                S_RD_WAIT: begin
                    if (mem_rvalid) begin
                        rd_data_q      <= mem_rdata;
                        wr_stall_cnt_q <= 2'd0;
                        state_q        <= S_WR_REQ;
                    end
                end

                S_WR_REQ: begin
                    if (!mem_ready) begin
                        if (wr_stall_cnt_q != 2'd3) begin
                            wr_stall_cnt_q <= wr_stall_cnt_q + 2'd1;
                        end
                    end else begin
                        wr_stall_cnt_q <= 2'd0;
                        beats_done_q   <= beats_next;
                        xfer_crc_q     <= crc_next;
                        cur_dst_q      <= cur_dst_q + 6'd1;

                        // Subtle multi-cycle write-stall control bug (enabled by profile 'bug'):
                        // After >=2 consecutive !mem_ready cycles on an odd destination address,
                        // cur_src_q fails to advance, duplicating the prior word on the next beat.
                        if ((BUG_STALL_CORRUPT != 0) &&
                            (wr_stall_cnt_q >= 2'd2) &&
                            (beats_next < len_q) &&
                            (cur_dst_q[0] == 1'b1)) begin
                            cur_src_q <= cur_src_q;
                        end else begin
                            cur_src_q <= cur_src_q + 6'd1;
                        end

                        state_q <= S_WR_DONE;
                    end
                end

                S_WR_DONE: begin
                    if (beats_done_q >= len_q) begin
                        done_q       <= 1'b1;
                        xfer_count_q <= xfer_count_q + 16'd1;
                        state_q      <= S_DONE;
                    end else begin
                        state_q <= S_RD_REQ;
                    end
                end

                default: begin
                    state_q <= S_IDLE;
                end
            endcase
        end
    end
endmodule
"""
    dma_bench = """\
\"\"\"Control+Data DMA controller verification bench (@sequencer + @bfm + protocol checks).\"\"\"

from __future__ import annotations

from pathlib import Path

from rtljet.verify import (
    Array,
    Bench,
    State,
    await_until,
    bfm,
    check_eq,
    seq_task,
    sequencer,
    tick,
    u1,
    u8,
    u32,
)

ROOT = Path(__file__).resolve().parent.parent

INIT_SRAM_WORDS: tuple[int, ...] = tuple(
    (0xA500_0000 | ((i & 0x3F) << 16) | (((i * 37 + 11) & 0xFF) << 8) | ((i ^ 0x5A) & 0xFF))
    for i in range(64)
)


class SramSlaveState(State):
    mem: Array[u32, 64] = INIT_SRAM_WORDS
    ready: u1 = 1
    rvalid: u1 = 0
    rdata: u32 = 0
    prev_stall: u1 = 0
    prev_we: u1 = 0
    prev_addr: u8 = 0
    prev_wdata: u32 = 0


@bfm
class SramSlaveBfm:
    state: SramSlaveState
    drive_ports = {
        "mem_ready": (u1, 0),
        "mem_rvalid": (u1, 0),
        "mem_rdata": (u32, 0),
    }
    observe_ports = {
        "mem_req": u1,
        "mem_we": u1,
        "mem_addr": u8,
        "mem_wdata": u32,
    }

    def drive(self, st: SramSlaveState, out) -> None:
        out.mem_ready = st.ready
        out.mem_rvalid = st.rvalid
        out.mem_rdata = st.rdata

    def step(self, st: SramSlaveState, bus, rng) -> None:
        if st.prev_stall == 1:
            check_eq(bus.mem_req, u1(1), "sram_stall_req_hold")
            check_eq(bus.mem_we, st.prev_we, "sram_stall_we_hold")
            check_eq(bus.mem_addr, st.prev_addr, "sram_stall_addr_hold")
            if st.prev_we == 1:
                check_eq(bus.mem_wdata, st.prev_wdata, "sram_stall_wdata_hold")

        addr: u32 = u32(bus.mem_addr) & u32(0x3F)
        if bus.mem_req == 1 and bus.mem_ready == 1:
            if bus.mem_we == 1:
                st.mem[addr] = bus.mem_wdata
                st.rvalid = u1(0)
            else:
                st.rdata = st.mem[addr]
                st.rvalid = u1(1)
            st.prev_stall = u1(0)
        else:
            st.rvalid = u1(0)
            if bus.mem_req == 1:
                st.prev_stall = u1(1)
                st.prev_we = bus.mem_we
                st.prev_addr = bus.mem_addr
                st.prev_wdata = bus.mem_wdata
            else:
                st.prev_stall = u1(0)

        st.ready = u1(1) if rng.bits(3) >= u32(3) else u1(0)


@seq_task
async def apb_write(bus, addr: u8, data: u32) -> None:
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(1)
    bus.paddr = addr
    bus.pwdata = data
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=16)
    bus.psel = u1(0)
    bus.penable = u1(0)
    await tick(1)


@seq_task
async def apb_read(bus, addr: u8) -> u32:
    bus.psel = u1(1)
    bus.penable = u1(0)
    bus.pwrite = u1(0)
    bus.paddr = addr
    await tick(1)
    bus.penable = u1(1)
    await await_until(bus.pready == 1, timeout=16)
    val: u32 = bus.prdata
    bus.psel = u1(0)
    bus.penable = u1(0)
    await tick(1)
    return val


@seq_task
async def dma_start_transfer(bus, src: u32, dst: u32, xfer_len: u32) -> None:
    await apb_write(bus, u8(0x00), src)
    await apb_write(bus, u8(0x04), dst)
    await apb_write(bus, u8(0x08), xfer_len)
    await apb_write(bus, u8(0x0C), u32(1))


class DmaSeqState(State):
    shadow: Array[u32, 64] = INIT_SRAM_WORDS
    last_dst: u32 = 32
    last_len: u32 = 4


@sequencer(
    drive_ports={
        "psel": (u1, 0),
        "penable": (u1, 0),
        "pwrite": (u1, 0),
        "paddr": (u8, 0),
        "pwdata": (u32, 0),
    },
    observe_ports={
        "pready": u1,
        "prdata": u32,
        "irq_done": u1,
        "dma_busy": u1,
    },
    state=DmaSeqState,
)
async def dma_control_seq(st, bus, rng) -> None:
    # 1. Negative CSR test: LEN == 0 raises STATUS.ERR without irq_done
    await dma_start_transfer(bus, u32(0), u32(32), u32(0))
    st_err: u32 = await apb_read(bus, u8(0x10))
    check_eq(st_err & u32(0x7), u32(0x4), "dma_len0_err_flag")
    check_eq(bus.irq_done, u1(0), "dma_len0_no_irq")
    await apb_write(bus, u8(0x0C), u32(2))
    st_clr: u32 = await apb_read(bus, u8(0x10))
    check_eq(st_clr & u32(0x7), u32(0x0), "dma_err_cleared")

    # 2. Three randomized burst transfers (burst 1 chains from burst 0's SRAM write!)
    for t in range(3):
        xfer_len: u32 = u32(4) + (rng.bits(3) & u32(7))
        src: u32 = rng.bits(4)
        dst: u32 = u32(32) + (rng.bits(2) & u32(3))
        if t == 1:
            src = st.last_dst
            dst = u32(48) + (rng.bits(2) & u32(3))
            xfer_len = st.last_len
        else:
            st.last_dst = dst
            st.last_len = xfer_len

        exp_crc: u32 = u32(0)
        for k in range(16):
            if u32(k) < xfer_len:
                word: u32 = st.shadow[src + u32(k)]
                st.shadow[dst + u32(k)] = word
                exp_crc = ((exp_crc << u32(1)) | (exp_crc >> u32(31))) ^ word ^ u32(0x9E3779B9)

        await dma_start_transfer(bus, src, dst, xfer_len)
        await await_until(bus.irq_done == 1, timeout=180)

        status: u32 = await apb_read(bus, u8(0x10))
        check_eq(status & u32(0x7), u32(0x2), "dma_status_done")
        check_eq((status >> u32(4)) & u32(0x1F), xfer_len, "dma_beats_done")

        got_crc: u32 = await apb_read(bus, u8(0x14))
        check_eq(got_crc, exp_crc, "dma_xfer_crc_match")

        if t > 0:
            await apb_write(bus, u8(0x0C), u32(2))
            check_eq(bus.irq_done, u1(0), "dma_irq_cleared")


def build_bench(profile=None) -> Bench:
    bug_en = bool(
        profile is not None
        and (profile.name == "bug" or profile.params.get("bug_stall_corrupt"))
    )
    defines = ["DMA_BUG_STALL_CORRUPT=1"] if bug_en else []
    tb = Bench(
        filelists_rel=[ROOT / "rtl" / "design.f"],
        top="dma_sram_ctrl",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        defines=defines,
        stop_on_all_done=True,
    )
    tb.attach(
        SramSlaveBfm,
        name="sram",
        ports={
            "mem_ready": "mem_ready",
            "mem_rvalid": "mem_rvalid",
            "mem_rdata": "mem_rdata",
            "mem_req": "mem_req",
            "mem_we": "mem_we",
            "mem_addr": "mem_addr",
            "mem_wdata": "mem_wdata",
        },
    )
    tb.attach(
        dma_control_seq,
        name="dma_seq",
        ports={
            "psel": "psel",
            "penable": "penable",
            "pwrite": "pwrite",
            "paddr": "paddr",
            "pwdata": "pwdata",
            "pready": "pready",
            "prdata": "prdata",
            "irq_done": "irq_done",
            "dma_busy": "dma_busy",
        },
    )
    tb.assert_always(
        "mem_stall_stable",
        "(prev(mem_req) && !prev(mem_ready) && prev(rst_n) && rst_n) -> "
        "(mem_req && mem_we == prev(mem_we) && mem_addr == prev(mem_addr) && mem_wdata == prev(mem_wdata))",
    )
    tb.assert_always("irq_mutex_busy", "!(irq_done && dma_busy)")
    tb.assert_always("irq_mutex_mem_req", "!(irq_done && mem_req)")
    tb.assert_always("apb_pready_access_only", "pready -> (psel && penable)")

    tb.cover("stall_on_write", "mem_req && mem_we && !mem_ready")
    tb.cover("stall_on_read", "mem_req && !mem_we && !mem_ready")
    tb.cover(
        "back_to_back_start",
        "psel && penable && pwrite && (paddr == 0x0C) && ((pwdata & 1) != 0) && irq_done",
    )
    tb.cover(
        "wr_dst_region",
        "mem_addr",
        bins={"dst_primary": (32, 47), "dst_chained": (48, 63)},
        when="mem_req && mem_we && mem_ready",
    )
    return tb


if __name__ == "__main__":
    res = build_bench().run(instances=1024, cycles=384, seed=42, out_dir=ROOT / "build" / "direct")
    print(f"passed={res.passed} throughput={res.gcycles_per_sec:.3f} Gcycles/s ({res.elapsed_ms:.2f} ms)")
"""
    dma_toml = """\
[project]
name = "{{project_name}}"
entry = "tb/bench.py"
default_profile = "default"

[profiles.default]
backend = "auto"
instances = 256
cpu_instances = 8
cycles = 384
seed = 42
out_dir = "build/default"

[profiles.gpu]
backend = "gpu"
instances = 16384
cycles = 384
seed = 42
warmup = true
out_dir = "build/gpu"

[profiles.cpu]
backend = "cpu"
instances = 8
cycles = 384
seed = 42
waveform = "build/cpu/wave.vcd"
out_dir = "build/cpu"

[profiles.bug]
backend = "auto"
instances = 256
cpu_instances = 16
cycles = 384
seed = 2026
out_dir = "build/bug"

[profiles.bug.params]
bug_stall_corrupt = true

[benchmark]
gpu_instances = 16384
cpu_instances = 256
cycles = 384
parity_instances = 16
parity_cycles = 384
seed = 42
"""
    dma_readme = """\
# {{project_name}}

Control+Data APB3 CSR + 64-word SRAM DMA controller showcase (mini-UVM `@sequencer` + `@bfm` + assertions + coverage).

## Quick Start

```bash
rtljet benchmark                                  # 0-Diff check + CPU vs GPU speedup
rtljet run                                        # Verify clean RTL (default profile)
rtljet run --profile cpu                          # Run on Verilator CPU + dump build/cpu/wave.vcd
rtljet run --profile bug --repro-fail build/bug.vcd  # Catch write-stall bug & export Verilator VCD
```
"""
    return BuiltinTemplate(
        name="dma-ctrl",
        summary="APB3 CSR + 64-word SRAM DMA controller (mini-UVM @sequencer/@bfm + bug repro demo)",
        category="example",
        files={
            "rtljet.toml": dma_toml,
            "rtl/design.f": "dma_sram_ctrl.sv\n",
            "rtl/dma_sram_ctrl.sv": dma_sv,
            "tb/bench.py": dma_bench,
            ".gitignore": _COMMON_GITIGNORE,
            "README.md": dma_readme,
        },
    )


BUILTIN_TEMPLATES: dict[str, BuiltinTemplate] = _make_builtin_templates()


def list_builtin_templates() -> list[tuple[str, str]]:
    """Return `(name, summary)` pairs for built-in project scaffolding templates."""
    return [(t.name, t.summary) for t in BUILTIN_TEMPLATES.values() if t.category == "template"]


def list_builtin_examples() -> list[tuple[str, str]]:
    """Return `(name, summary)` pairs for built-in showcase & benchmark examples."""
    return [(t.name, t.summary) for t in BUILTIN_TEMPLATES.values() if t.category == "example"]


# ---------------------------------------------------------------------------
# Template Spec Parsing & Remote/Local Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemplateSpec:
    kind: str  # "builtin" | "official_remote" | "github" | "url" | "local_dir" | "local_archive"
    raw: str
    name: str | None = None
    owner: str | None = None
    repo: str | None = None
    ref: str | None = None
    url: str | None = None
    local_path: Path | None = None
    subdir: str | None = None


def _validate_subdir(subdir: str | None) -> str | None:
    if subdir is None:
        return None
    s = subdir.strip().replace("\\", "/").strip("/")
    if not s:
        return None
    if _WIN_DRIVE_RE.match(s) or s.startswith("/"):
        raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: template subdir {subdir!r} cannot be an absolute path")
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: template subdir {subdir!r} cannot contain '..'")
    return "/".join(parts)


def parse_template_spec(
    raw_spec: str | None,
    *,
    subdir: str | None = None,
    registry: str | Path | None = None,
) -> TemplateSpec:
    """Parse a template specifier (`starter`, `rtljet:apb3`, `gh:owner/repo[@ref][//subdir]`, URL, or path)."""
    spec = (raw_spec or DEFAULT_TEMPLATE_NAME).strip()
    if not spec:
        spec = DEFAULT_TEMPLATE_NAME
    cli_subdir = _validate_subdir(subdir)

    # 1. Explicit `rtljet:<name>[//subdir]` namespace
    if spec.lower().startswith("rtljet:"):
        rest = spec[len("rtljet:") :].strip()
        inline_sub: str | None = None
        if "//" in rest:
            rest, inline_sub = rest.split("//", 1)
        eff_sub = cli_subdir or _validate_subdir(inline_sub)
        tname = rest.strip()
        if not _TEMPLATE_NAME_RE.fullmatch(tname) or ".." in tname:
            raise ProjectError(
                f"RTLJ_PROJECT_INVALID_SPEC: invalid official template name {tname!r} in {spec!r}"
            )
        if tname in BUILTIN_TEMPLATES and registry is None and eff_sub is None:
            return TemplateSpec(kind="builtin", raw=spec, name=tname)
        return TemplateSpec(kind="official_remote", raw=spec, name=tname, subdir=eff_sub)

    # 2. GitHub shorthand `gh:<owner>/<repo>[@ref][//subdir]` or `github:...`
    if spec.lower().startswith(("gh:", "github:")):
        prefix_len = 3 if spec.lower().startswith("gh:") else 7
        rest = spec[prefix_len:].strip()
        inline_sub = None
        if "//" in rest:
            rest, inline_sub = rest.split("//", 1)
        ref = "HEAD"
        if "@" in rest:
            rest, ref_raw = rest.rsplit("@", 1)
            ref = ref_raw.strip()
            if not _GH_REF_RE.fullmatch(ref) or ".." in ref:
                raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: invalid GitHub ref {ref!r} in {spec!r}")
        path_parts = [p for p in rest.strip("/").split("/") if p]
        if len(path_parts) < 2:
            raise ProjectError(
                f"RTLJ_PROJECT_INVALID_SPEC: invalid GitHub template {spec!r}; "
                "expected 'gh:<owner>/<repo>[@ref][//subdir]'."
            )
        owner, repo = path_parts[0], path_parts[1]
        if not _GH_OWNER_RE.fullmatch(owner):
            raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: invalid GitHub owner {owner!r} in {spec!r}")
        if not _GH_REPO_RE.fullmatch(repo) or ".." in repo:
            raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: invalid GitHub repository {repo!r} in {spec!r}")
        if len(path_parts) > 2:
            if inline_sub is not None:
                raise ProjectError(
                    f"RTLJ_PROJECT_INVALID_SPEC: ambiguous subdirectory in {spec!r}; use either '//subdir' or '/subdir'."
                )
            inline_sub = "/".join(path_parts[2:])
        eff_sub = cli_subdir or _validate_subdir(inline_sub)
        return TemplateSpec(kind="github", raw=spec, owner=owner, repo=repo, ref=ref, subdir=eff_sub)

    # 3. Direct HTTP(S) URL (optional `#subdir=...` fragment or `--subdir`)
    if _is_http_url(spec):
        parsed = urllib.parse.urlparse(spec)
        frag_sub: str | None = None
        clean_url = spec
        if parsed.fragment:
            if parsed.fragment.startswith("subdir="):
                frag_sub = parsed.fragment[len("subdir=") :]
            else:
                frag_sub = parsed.fragment
            clean_url = urllib.parse.urlunparse(parsed._replace(fragment=""))
        eff_sub = cli_subdir or _validate_subdir(frag_sub)
        return TemplateSpec(kind="url", raw=spec, url=clean_url, subdir=eff_sub)

    # 4. `file://` URI or disallowed scheme
    scheme = _url_scheme(spec)
    if scheme == "file":
        local_p = _file_uri_to_path(spec).resolve()
        if local_p.is_dir():
            return TemplateSpec(kind="local_dir", raw=spec, local_path=local_p, subdir=cli_subdir)
        if local_p.is_file():
            return TemplateSpec(kind="local_archive", raw=spec, local_path=local_p, subdir=cli_subdir)
        raise ProjectError(f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: local template path not found: {local_p}")
    if scheme is not None:
        raise ProjectError(
            f"RTLJ_PROJECT_INVALID_SPEC: unsupported template scheme {scheme!r} in {spec!r} "
            "(supported: built-in name, rtljet:<name>, gh:<owner>/<repo>, http/https, file, or local path)."
        )

    # 5. Existing local directory or archive path (or explicit relative/absolute path syntax)
    looks_like_path = (
        spec.startswith(("./", "../", ".\\", "..\\", "/", "~"))
        or bool(_WIN_DRIVE_RE.match(spec))
        or "/" in spec
        or "\\" in spec
    )
    cand_local = Path(spec).expanduser()
    if cand_local.exists() or looks_like_path:
        resolved = cand_local.resolve()
        if resolved.is_dir():
            return TemplateSpec(kind="local_dir", raw=spec, local_path=resolved, subdir=cli_subdir)
        if resolved.is_file():
            return TemplateSpec(kind="local_archive", raw=spec, local_path=resolved, subdir=cli_subdir)
        raise ProjectError(f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: local template path not found: {resolved}")

    # 6. Vite-style bare template name (`starter`, `apb3`, `blank`, ...)
    if _TEMPLATE_NAME_RE.fullmatch(spec) and ".." not in spec:
        if spec in BUILTIN_TEMPLATES and registry is None and cli_subdir is None:
            return TemplateSpec(kind="builtin", raw=spec, name=spec)
        if registry is not None or os.environ.get("RTLJET_TEMPLATE_REGISTRY", "").strip():
            return TemplateSpec(kind="official_remote", raw=spec, name=spec, subdir=cli_subdir)
        avail = ", ".join(BUILTIN_TEMPLATES.keys())
        raise ProjectError(
            f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: unknown built-in template {spec!r} (available: {avail}). "
            "Use 'rtljet:<name>' for official remote templates, 'gh:<owner>/<repo>' for GitHub, "
            "or pass an archive URL / local path."
        )

    raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: unrecognized template specifier {spec!r}")


def _load_template_registry(
    registry: str | Path | None,
    *,
    timeout: float = 30.0,
) -> tuple[dict[str, Any], str | None]:
    raw_src = str(registry).strip() if registry is not None else os.environ.get("RTLJET_TEMPLATE_REGISTRY", "").strip()
    if not raw_src:
        raw_src = _default_template_registry_url()

    if _is_http_url(raw_src):
        try:
            with _urlopen_http(raw_src, timeout=timeout) as resp:
                data = resp.read().decode("utf-8")
                final_url = resp.geturl()
        except (ToolchainError, urllib.error.URLError, OSError, UnicodeDecodeError, ValueError) as exc:
            raise ProjectError(
                f"RTLJ_PROJECT_FETCH_FAILED: failed to fetch template registry {raw_src!r}: {exc}"
            ) from exc
        if not _is_http_url(final_url):
            raise ProjectError(
                f"RTLJ_PROJECT_INVALID_SPEC: template registry redirected to disallowed URL {final_url!r}"
            )
        base_loc: str | None = final_url
    else:
        reg_scheme = _url_scheme(raw_src)
        if reg_scheme is not None and reg_scheme != "file":
            raise ProjectError(
                f"RTLJ_PROJECT_INVALID_SPEC: unsupported registry scheme {reg_scheme!r} in {raw_src!r}"
            )
        reg_path = _file_uri_to_path(raw_src) if reg_scheme == "file" else Path(raw_src).expanduser()
        reg_path = reg_path.resolve()
        if not reg_path.is_file():
            raise ProjectError(f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: template registry file not found: {reg_path}")
        try:
            data = reg_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ProjectError(f"RTLJ_PROJECT_FETCH_FAILED: failed to read template registry {reg_path}: {exc}") from exc
        base_loc = str(reg_path.parent)

    try:
        parsed = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: invalid JSON in template registry {raw_src!r}: {exc}") from exc
    if not isinstance(parsed, dict) or parsed.get("schema_version") != 1:
        raise ProjectError(
            f"RTLJ_PROJECT_INVALID_SPEC: template registry {raw_src!r} must be a JSON object with schema_version=1"
        )
    templates = parsed.get("templates")
    if not isinstance(templates, dict) or not templates:
        raise ProjectError(
            f"RTLJ_PROJECT_INVALID_SPEC: template registry {raw_src!r} missing non-empty 'templates' mapping"
        )
    return parsed, base_loc


def _resolve_registry_template_url(raw_url: str, *, registry_base: str | None) -> tuple[str, bool]:
    if registry_base is not None and _is_http_url(registry_base):
        joined = urllib.parse.urljoin(registry_base, raw_url)
        if not _is_http_url(joined):
            raise ProjectError(
                f"RTLJ_PROJECT_INVALID_SPEC: HTTP template registry entry {raw_url!r} resolved to disallowed URL {joined!r}"
            )
        return joined, True
    if _is_http_url(raw_url):
        return raw_url, True
    sc = _url_scheme(raw_url)
    if sc == "file":
        return str(_file_uri_to_path(raw_url).resolve()), False
    if sc is not None:
        raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: unsupported URL scheme {sc!r} in template entry {raw_url!r}")
    p = Path(raw_url).expanduser()
    if p.is_absolute():
        return str(p.resolve()), False
    if registry_base is not None:
        return str((Path(registry_base) / raw_url).resolve()), False
    return str(p.resolve()), False


def _render_placeholders(text: str, *, project_name: str, module_name: str) -> str:
    return text.replace("{{project_name}}", project_name).replace("{{module_name}}", module_name)


def _should_render_file(path: Path) -> bool:
    return path.suffix.lower() in _TEXT_RENDER_EXTS or path.name in _TEXT_RENDER_NAMES


def _unwrap_extracted_root(staging_dir: Path, *, subdir: str | None) -> Path:
    children = [c for c in staging_dir.iterdir() if c.name != "__MACOSX" and not c.name.startswith(".")]
    base = children[0] if (len(children) == 1 and children[0].is_dir()) else staging_dir
    if subdir is None:
        return base
    target = (base / Path(*subdir.split("/"))).resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError as exc:
        raise ProjectError(
            f"RTLJ_PROJECT_ARCHIVE_UNSAFE: template subdir {subdir!r} escapes archive root"
        ) from exc
    if not target.is_dir():
        raise ProjectError(
            f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: template subdirectory {subdir!r} not found inside archive"
        )
    return target


def _copy_template_tree(
    src_root: Path,
    dst_root: Path,
    *,
    project_name: str,
    module_name: str,
) -> list[str]:
    """Copy a template directory tree into `dst_root`, rejecting symlinks and rendering placeholders."""
    src_res = src_root.resolve()
    dst_res = dst_root.resolve()
    created: list[str] = []

    for dirpath, dirnames, filenames in os.walk(src_res, followlinks=False):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _SKIP_COPY_DIRS:
                continue
            cand_dir = dp / d
            if cand_dir.is_symlink():
                raise ProjectError(
                    f"RTLJ_PROJECT_ARCHIVE_UNSAFE: template contains forbidden symlink directory {cand_dir.relative_to(src_res)}"
                )
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            src_file = dp / fname
            if src_file.is_symlink():
                raise ProjectError(
                    f"RTLJ_PROJECT_ARCHIVE_UNSAFE: template contains forbidden symlink file {src_file.relative_to(src_res)}"
                )
            rel_posix = src_file.relative_to(src_res).as_posix()
            rendered_rel = _render_placeholders(rel_posix, project_name=project_name, module_name=module_name)
            dst_file = (dst_res / Path(*rendered_rel.split("/"))).resolve()
            try:
                dst_file.relative_to(dst_res)
            except ValueError as exc:
                raise ProjectError(
                    f"RTLJ_PROJECT_ARCHIVE_UNSAFE: rendered template path {rendered_rel!r} escapes destination"
                ) from exc
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if _should_render_file(src_file):
                try:
                    txt = src_file.read_text(encoding="utf-8")
                    dst_file.write_text(
                        _render_placeholders(txt, project_name=project_name, module_name=module_name),
                        encoding="utf-8",
                    )
                except UnicodeDecodeError:
                    shutil.copy2(src_file, dst_file)
            else:
                shutil.copy2(src_file, dst_file)
            created.append(rendered_rel)
    return created


@dataclass(frozen=True)
class ProjectInitResult:
    project_name: str
    module_name: str
    project_dir: Path
    template: str
    source: str
    files_created: tuple[str, ...]
    profiles: tuple[str, ...]
    default_profile: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "module_name": self.module_name,
            "project_dir": str(self.project_dir),
            "template": self.template,
            "source": self.source,
            "files_created": list(self.files_created),
            "profiles": list(self.profiles),
            "default_profile": self.default_profile,
        }


def init_project(
    target_dir: str | Path = ".",
    *,
    template: str | None = None,
    name: str | None = None,
    subdir: str | None = None,
    registry: str | Path | None = None,
    sha256: str | None = None,
    force: bool = False,
    timeout: float = 60.0,
    show_progress: bool = False,
    progress_stream: TextIO | None = None,
) -> ProjectInitResult:
    """Initialize a new RTLJet project from a built-in, `rtljet:`, `gh:`, URL, or local template."""
    dest = Path(target_dir).expanduser().resolve()
    existed_before = dest.exists()
    if existed_before:
        if not dest.is_dir():
            raise ProjectError(f"RTLJ_PROJECT_DIR_NOT_EMPTY: destination exists and is not a directory: {dest}")
        existing_entries = [p for p in dest.iterdir() if p.name != ".git"]
        if existing_entries and not force:
            raise ProjectError(
                f"RTLJ_PROJECT_DIR_NOT_EMPTY: destination directory {dest} is not empty "
                f"({len(existing_entries)} existing item(s)); pass --force to overwrite."
            )

    spec = parse_template_spec(template, subdir=subdir, registry=registry)
    eff_name = (name or dest.name or "rtljet_project").strip()
    mod_name = sanitize_module_identifier(eff_name)
    explicit_sha: str | None = None
    if sha256 is not None:
        try:
            explicit_sha = _validate_sha256_hex(sha256, label="--sha256")
        except ToolchainError as exc:
            raise ProjectError(str(exc)) from exc

    reporter = _ProgressReporter(
        progress_stream if progress_stream is not None else (sys.stderr if show_progress else None)
    )

    dest.mkdir(parents=True, exist_ok=True)
    try:
        if spec.kind == "builtin":
            assert spec.name is not None
            tpl = BUILTIN_TEMPLATES[spec.name]
            created: list[str] = []
            for rel_tpl, content in tpl.files.items():
                rel_out = _render_placeholders(rel_tpl, project_name=eff_name, module_name=mod_name)
                out_p = (dest / Path(*rel_out.split("/"))).resolve()
                out_p.relative_to(dest)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(
                    _render_placeholders(content, project_name=eff_name, module_name=mod_name),
                    encoding="utf-8",
                )
                created.append(rel_out)
            source_desc = f"builtin:{tpl.name}"
            tpl_label = tpl.name
        elif spec.kind == "local_dir":
            assert spec.local_path is not None
            src_dir = spec.local_path
            if spec.subdir is not None:
                src_dir = (src_dir / Path(*spec.subdir.split("/"))).resolve()
                try:
                    src_dir.relative_to(spec.local_path.resolve())
                except ValueError as exc:
                    raise ProjectError(
                        f"RTLJ_PROJECT_ARCHIVE_UNSAFE: template subdir {spec.subdir!r} escapes {spec.local_path}"
                    ) from exc
                if not src_dir.is_dir():
                    raise ProjectError(
                        f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: subdir {spec.subdir!r} not found in {spec.local_path}"
                    )
            created = _copy_template_tree(src_dir, dest, project_name=eff_name, module_name=mod_name)
            source_desc = str(src_dir)
            tpl_label = spec.raw
        else:
            candidates: list[tuple[str, bool]] = []
            expected_sha = explicit_sha
            eff_subdir = spec.subdir
            archive_hint = ""

            if spec.kind == "official_remote":
                assert spec.name is not None
                reg_dict, reg_base = _load_template_registry(registry, timeout=timeout)
                tpl_map = reg_dict["templates"]
                entry = tpl_map.get(spec.name)
                if not isinstance(entry, dict):
                    avail_remote = ", ".join(sorted(tpl_map.keys()))
                    raise ProjectError(
                        f"RTLJ_PROJECT_TEMPLATE_NOT_FOUND: template {spec.name!r} not found in registry "
                        f"(available: {avail_remote})"
                    )
                raw_url = entry.get("url")
                if not isinstance(raw_url, str) or not raw_url.strip():
                    raise ProjectError(
                        f"RTLJ_PROJECT_INVALID_SPEC: registry entry {spec.name!r} missing 'url'"
                    )
                candidates.append(_resolve_registry_template_url(raw_url.strip(), registry_base=reg_base))
                raw_fbs = entry.get("fallback_urls")
                if isinstance(raw_fbs, list):
                    for fb in raw_fbs:
                        if isinstance(fb, str) and fb.strip():
                            candidates.append(_resolve_registry_template_url(fb.strip(), registry_base=reg_base))
                if expected_sha is None and entry.get("sha256") is not None:
                    try:
                        expected_sha = _validate_sha256_hex(
                            entry["sha256"], label=f"templates[{spec.name}].sha256"
                        )
                    except ToolchainError as exc:
                        raise ProjectError(str(exc)) from exc
                if eff_subdir is None and isinstance(entry.get("subdir"), str) and entry["subdir"].strip():
                    eff_subdir = _validate_subdir(entry["subdir"])
                archive_hint = str(entry.get("filename") or raw_url)
                tpl_label = f"rtljet:{spec.name}"
            elif spec.kind == "github":
                assert spec.owner and spec.repo and spec.ref
                gh_base = _default_github_base_url()
                ref_quoted = urllib.parse.quote(spec.ref, safe="/")
                gh_url = f"{gh_base}/{spec.owner}/{spec.repo}/archive/{ref_quoted}.zip"
                candidates.append((gh_url, True))
                archive_hint = f"{spec.repo}-{spec.ref}.zip"
                tpl_label = spec.raw
            elif spec.kind == "url":
                assert spec.url is not None
                candidates.append((spec.url, True))
                archive_hint = spec.url
                tpl_label = spec.raw
            elif spec.kind == "local_archive":
                assert spec.local_path is not None
                candidates.append((str(spec.local_path), False))
                archive_hint = spec.local_path.name
                tpl_label = spec.raw
            else:
                raise ProjectError(f"RTLJ_PROJECT_INVALID_SPEC: unsupported template kind {spec.kind!r}")

            with tempfile.TemporaryDirectory(prefix="rtljet_init_") as td:
                td_p = Path(td)
                dl_suffix = ".zip" if archive_hint.lower().endswith(".zip") else ".tar"
                dl_file = td_p / f"template_{secrets.token_hex(4)}{dl_suffix}"
                staging_dir = td_p / "extract"
                staging_dir.mkdir()

                actual_sha: str | None = None
                source_desc = ""
                last_err: Exception | None = None
                for idx, (cand_src, cand_is_http) in enumerate(candidates):
                    try:
                        if cand_is_http:
                            reporter.note(f"Fetching template from {cand_src}")
                            actual_sha = _download_http_to(cand_src, dl_file, timeout=timeout, progress=reporter)
                        else:
                            actual_sha = _copy_local_to_and_hash(Path(cand_src), dl_file, progress=reporter)
                        source_desc = cand_src
                        break
                    except ToolchainError as exc:
                        last_err = exc
                        if cand_is_http and idx + 1 < len(candidates):
                            reporter.note(f"Primary template source failed; falling back to {candidates[idx + 1][0]}")
                            continue
                        raise ProjectError(f"RTLJ_PROJECT_FETCH_FAILED: {exc}") from exc
                if actual_sha is None:
                    raise ProjectError(f"RTLJ_PROJECT_FETCH_FAILED: {last_err}")

                if expected_sha is not None and actual_sha != expected_sha:
                    raise ProjectError(
                        f"RTLJ_PROJECT_CHECKSUM_MISMATCH: SHA-256 mismatch for template {source_desc}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

                try:
                    _safe_extract_archive(dl_file, staging_dir, source_name=archive_hint, progress=reporter)
                except ToolchainError as exc:
                    msg = str(exc)
                    if "ARCHIVE_UNSAFE" in msg:
                        raise ProjectError(f"RTLJ_PROJECT_ARCHIVE_UNSAFE: {msg}") from exc
                    raise ProjectError(f"RTLJ_PROJECT_FETCH_FAILED: {msg}") from exc

                extracted_root = _unwrap_extracted_root(staging_dir, subdir=eff_subdir)
                created = _copy_template_tree(extracted_root, dest, project_name=eff_name, module_name=mod_name)
    except Exception:
        if not existed_before and dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        raise

    profiles: tuple[str, ...] = ()
    default_profile: str | None = None
    cfg_file = dest / PROJECT_CONFIG_FILENAME
    if cfg_file.is_file():
        try:
            cfg = load_project_config(cfg_file)
            profiles = tuple(cfg.profiles.keys())
            default_profile = cfg.default_profile
        except ProjectError:
            pass

    return ProjectInitResult(
        project_name=eff_name,
        module_name=mod_name,
        project_dir=dest,
        template=tpl_label,
        source=source_desc,
        files_created=tuple(created),
        profiles=profiles,
        default_profile=default_profile,
    )


# ---------------------------------------------------------------------------
# Zero-Dependency TOML Loader (stdlib `tomllib` on 3.11+, subset parser on 3.10)
# ---------------------------------------------------------------------------


def _strip_toml_comment(line: str) -> str:
    in_dq = False
    in_sq = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_dq:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
        elif in_sq:
            if ch == "'":
                in_sq = False
        else:
            if ch == '"':
                in_dq = True
            elif ch == "'":
                in_sq = True
            elif ch == "#":
                return line[:idx]
    return line


def _split_toml_array(inner: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    in_dq = False
    in_sq = False
    escaped = False
    depth = 0
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_dq:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
            continue
        if in_sq:
            buf.append(ch)
            if ch == "'":
                in_sq = False
            continue
        if ch == '"':
            in_dq = True
            buf.append(ch)
        elif ch == "'":
            in_sq = True
            buf.append(ch)
        elif ch == "[":
            depth += 1
            buf.append(ch)
        elif ch == "]":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                items.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _parse_toml_value_fallback(raw: str) -> Any:
    val = raw.strip()
    if not val:
        raise ValueError("empty TOML value")
    if val == "true":
        return True
    if val == "false":
        return False
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return json.loads(val)
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_toml_value_fallback(item) for item in _split_toml_array(inner)]
    num_clean = val.replace("_", "")
    if re.fullmatch(r"[+-]?0x[0-9a-fA-F]+", num_clean):
        return int(num_clean, 16)
    if re.fullmatch(r"[+-]?\d+", num_clean):
        return int(num_clean, 10)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", num_clean):
        return float(num_clean)
    raise ValueError(f"unsupported TOML value {raw!r}")


def _split_toml_section_path(section: str) -> list[str]:
    """Split a TOML table header path respecting single/double quoted segments (e.g. `plugins."domain.p"`)."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in section:
        if quote is not None:
            if escaped:
                buf.append(ch)
                escaped = False
            elif quote == '"' and ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            else:
                buf.append(ch)
        else:
            if ch in ('"', "'"):
                quote = ch
            elif ch == ".":
                seg = "".join(buf).strip()
                if not seg:
                    raise ValueError(f"invalid TOML section header '[{section}]'")
                parts.append(seg)
                buf = []
            else:
                buf.append(ch)
    if quote is not None:
        raise ValueError(f"unterminated quote in TOML section header '[{section}]'")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    elif parts:
        raise ValueError(f"trailing dot in TOML section header '[{section}]'")
    return parts


def _parse_toml_fallback(text: str) -> dict[str, Any]:
    """Minimal read-only TOML subset parser for Python 3.10 (zero third-party dependencies)."""
    root: dict[str, Any] = {}
    cur: dict[str, Any] = root
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = _strip_toml_comment(lines[i]).strip()
        i += 1
        if not line:
            continue
        if line.startswith("[") and line.endswith("]") and not line.startswith("[["):
            section = line[1:-1].strip()
            parts = _split_toml_section_path(section)
            if not parts:
                raise ValueError(f"invalid TOML section header {line!r}")
            node = root
            for part in parts:
                nxt = node.setdefault(part, {})
                if not isinstance(nxt, dict):
                    raise ValueError(f"TOML section conflict at {section!r}")
                node = nxt
            cur = node
            continue
        if "=" not in line:
            raise ValueError(f"invalid TOML statement {line!r}")
        key_raw, val_raw = line.split("=", 1)
        key = key_raw.strip().strip('"').strip("'")
        val_acc = val_raw.strip()
        if val_acc.startswith("[") and not val_acc.endswith("]"):
            while i < n and not val_acc.endswith("]"):
                nxt_line = _strip_toml_comment(lines[i]).strip()
                i += 1
                if nxt_line:
                    val_acc = f"{val_acc} {nxt_line}"
        cur[key] = _parse_toml_value_fallback(val_acc)
    return root


def parse_toml_text(text: str) -> dict[str, Any]:
    """Parse TOML text using stdlib `tomllib` (3.11+) or zero-dependency fallback (3.10)."""
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(text)
    return _parse_toml_fallback(text)


# ---------------------------------------------------------------------------
# Project Configuration (`rtljet.toml`) & Direct Runner (`rtljet run`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectProfile:
    name: str
    backend: str = "auto"  # "auto" | "gpu" | "cpu"
    instances: int = 256
    cpu_instances: int | None = None
    cycles: int = 200
    frames: int | None = None
    seed: int = 1
    mode: str | None = None
    arch: str = "auto"
    kway: int = 2
    block_size: int | None = None
    max_registers: int | str | None = "auto"
    device_id: int = 0
    warmup: bool = False
    fast_compile: bool = False
    waveform: str | None = None
    waveform_instance: int = 0
    out_dir: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectBenchmarkConfig:
    gpu_instances: int = 16384
    cpu_instances: int = 128
    cycles: int | None = None
    parity_instances: int = 16
    parity_cycles: int | None = None
    seed: int | None = None


@dataclass(frozen=True)
class ProjectConfig:
    config_path: Path
    project_dir: Path
    name: str
    entry: str | None
    default_profile: str
    top: str | None
    sources: tuple[str, ...]
    filelists: tuple[str, ...]
    filelists_rel: tuple[str, ...]
    include_dirs: tuple[str, ...]
    defines: tuple[str, ...]
    frontend: str
    mode: str
    reset_cycles: int
    profiles: Mapping[str, ProjectProfile]
    benchmark: ProjectBenchmarkConfig = field(default_factory=ProjectBenchmarkConfig)
    plugins: tuple[str, ...] = ()
    plugin_configs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    lib_dirs: tuple[str, ...] = ()
    lib_exts: tuple[str, ...] = ()
    params: Mapping[str, int | str] = field(default_factory=dict)
    clocks: Mapping[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkSideResult:
    label: str
    backend: str  # "cpu_1t" | "cpu_mt" | "gpu"
    threads: int
    instances: int
    cycles: int
    elapsed_ms: float
    passed: bool
    device_name: str = ""
    mode: str = ""
    jit_registers: int = 0
    jit_spill_bytes: int = 0

    @property
    def total_cycles(self) -> int:
        return self.instances * self.cycles

    @property
    def gcycles_per_sec(self) -> float:
        if self.elapsed_ms <= 0.0:
            return 0.0
        return (self.total_cycles / (self.elapsed_ms / 1000.0)) / 1e9

    @property
    def mcycles_per_sec(self) -> float:
        return self.gcycles_per_sec * 1e3

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "backend": self.backend,
            "threads": self.threads,
            "instances": self.instances,
            "cycles": self.cycles,
            "total_cycles": self.total_cycles,
            "elapsed_ms": self.elapsed_ms,
            "mcycles_per_sec": self.mcycles_per_sec,
            "gcycles_per_sec": self.gcycles_per_sec,
            "passed": self.passed,
            "device_name": self.device_name,
            "mode": self.mode,
            "jit_registers": self.jit_registers,
            "jit_spill_bytes": self.jit_spill_bytes,
        }


@dataclass(frozen=True)
class CpuInfo:
    """Host CPU model and core/clock metadata probed via zero-dependency OS interfaces."""

    name: str
    logical_cores: int
    physical_cores: int | None = None
    base_mhz: float | None = None
    arch: str = ""

    def format_summary(self) -> str:
        specs: list[str] = []
        if self.physical_cores is not None and self.physical_cores > 0 and self.physical_cores != self.logical_cores:
            specs.append(f"{self.physical_cores}C/{self.logical_cores}T")
        else:
            specs.append(f"{self.logical_cores}T")
        if self.base_mhz is not None and self.base_mhz > 0:
            specs.append(f"{self.base_mhz / 1000.0:.2f} GHz")
        return f"{self.name} ({', '.join(specs)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "logical_cores": self.logical_cores,
            "physical_cores": self.physical_cores,
            "base_mhz": self.base_mhz,
            "arch": self.arch,
        }


def _parse_linux_cpuinfo(text: str) -> tuple[str | None, int | None, float | None]:
    """Parse Linux `/proc/cpuinfo` for `(model_name, physical_cores, mhz)`."""
    model_name: str | None = None
    fallback_model: str | None = None
    fallback_hw: str | None = None
    mhz: float | None = None
    cur_phys: str | None = None
    cur_core: str | None = None
    core_pairs: set[tuple[str, str]] = set()
    cpu_cores_hint: int | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if cur_phys is not None and cur_core is not None:
                core_pairs.add((cur_phys, cur_core))
            cur_phys = None
            cur_core = None
            continue
        if ":" not in line:
            continue
        key, val = (p.strip() for p in line.split(":", 1))
        klow = key.lower()
        if model_name is None and klow == "model name" and val:
            model_name = " ".join(val.split())
        elif fallback_model is None and klow == "model" and val and not val.isdigit():
            fallback_model = " ".join(val.split())
        elif fallback_hw is None and klow == "hardware" and val:
            fallback_hw = " ".join(val.split())
        elif mhz is None and klow == "cpu mhz" and val:
            try:
                mhz = float(val)
            except ValueError:
                pass
        elif klow == "physical id" and val:
            cur_phys = val
        elif klow == "core id" and val:
            cur_core = val
        elif cpu_cores_hint is None and klow == "cpu cores" and val:
            try:
                n = int(val)
                if n > 0:
                    cpu_cores_hint = n
            except ValueError:
                pass

    if cur_phys is not None and cur_core is not None:
        core_pairs.add((cur_phys, cur_core))
    phys_cores = len(core_pairs) if core_pairs else cpu_cores_hint
    name = model_name or fallback_model or fallback_hw
    return name, phys_cores, mhz


def detect_cpu() -> CpuInfo:
    """Detect host CPU brand name, core/thread count, and base clock without third-party dependencies."""
    logical = max(1, os.cpu_count() or 1)
    arch = platform.machine() or ""
    name: str | None = None
    physical: int | None = None
    base_mhz: float | None = None

    if sys.platform == "win32":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                try:
                    raw_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                    if isinstance(raw_name, str) and raw_name.strip():
                        name = " ".join(raw_name.split())
                except OSError:
                    pass
                try:
                    raw_mhz, _ = winreg.QueryValueEx(key, "~MHz")
                    if isinstance(raw_mhz, (int, float)) and raw_mhz > 0:
                        base_mhz = float(raw_mhz)
                except OSError:
                    pass
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            cpuinfo_txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            name, physical, mhz_proc = _parse_linux_cpuinfo(cpuinfo_txt)
        except OSError:
            mhz_proc = None

        # Prefer nominal base/max frequency from sysfs over instantaneous idle cpu MHz
        for freq_path in (
            Path("/sys/devices/system/cpu/cpu0/cpufreq/base_frequency"),
            Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
        ):
            try:
                khz = int(freq_path.read_text(encoding="utf-8").strip())
                if khz > 0:
                    base_mhz = khz / 1000.0
                    break
            except (OSError, ValueError):
                pass
        if base_mhz is None and mhz_proc is not None and mhz_proc > 0:
            base_mhz = mhz_proc
    elif sys.platform == "darwin":
        for sysctl_key, target in (
            ("machdep.cpu.brand_string", "name"),
            ("hw.physicalcpu", "phys"),
            ("hw.cpufrequency", "hz"),
        ):
            try:
                proc = subprocess.run(
                    ["sysctl", "-n", sysctl_key],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                val = proc.stdout.strip()
                if proc.returncode == 0 and val:
                    if target == "name":
                        name = " ".join(val.split())
                    elif target == "phys":
                        n = int(val)
                        if n > 0:
                            physical = n
                    elif target == "hz":
                        hz = float(val)
                        if hz > 0:
                            base_mhz = hz / 1e6
            except (OSError, ValueError, subprocess.SubprocessError):
                pass

    if not name:
        fallback = " ".join((platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or "").split())
        name = fallback or arch or "Unknown CPU"

    return CpuInfo(
        name=name,
        logical_cores=logical,
        physical_cores=physical,
        base_mhz=base_mhz,
        arch=arch,
    )


def _detect_verilator_version_short() -> str | None:
    """Return concise Verilator version label (e.g. 'Verilator 5.054')."""
    v_exe = find_verilator()
    if not v_exe:
        return None
    try:
        proc = subprocess.run([v_exe, "--version"], capture_output=True, text=True, timeout=3.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    first = ((proc.stdout or proc.stderr or "").strip().splitlines() or [""])[0].strip()
    if not first:
        return None
    m = re.search(r"Verilator\s+\d+(?:\.\d+)*", first)
    return m.group(0) if m else first


@dataclass(frozen=True)
class ProjectBenchmarkResult:
    project_name: str
    project_dir: Path
    profile_name: str
    module: str
    kind: str  # "bench" | "raw"
    seed: int
    cycles: int
    gpu_compile_s: float | None
    cpu_compile_s: float
    parity_checked: bool
    parity_passed: bool | None
    parity_instances: int
    parity_cycles: int
    cpu_1t: BenchmarkSideResult
    cpu_mt: BenchmarkSideResult | None
    gpu: BenchmarkSideResult | None
    cpu_info: CpuInfo | None = None
    verilator_version: str | None = None

    @property
    def speedup_vs_cpu_1t(self) -> float | None:
        if self.gpu is None or self.cpu_1t.gcycles_per_sec <= 0.0:
            return None
        return self.gpu.gcycles_per_sec / self.cpu_1t.gcycles_per_sec

    @property
    def speedup_vs_cpu_mt(self) -> float | None:
        if self.gpu is None or self.cpu_mt is None or self.cpu_mt.gcycles_per_sec <= 0.0:
            return None
        return self.gpu.gcycles_per_sec / self.cpu_mt.gcycles_per_sec

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project_name,
            "profile": self.profile_name,
            "module": self.module,
            "kind": self.kind,
            "seed": self.seed,
            "cycles": self.cycles,
            "cpu": self.cpu_info.to_dict() if self.cpu_info is not None else None,
            "verilator_version": self.verilator_version,
            "gpu_compile_s": self.gpu_compile_s,
            "cpu_compile_s": self.cpu_compile_s,
            "parity_checked": self.parity_checked,
            "parity_passed": self.parity_passed,
            "parity_instances": self.parity_instances,
            "parity_cycles": self.parity_cycles,
            "cpu_1t": self.cpu_1t.to_dict(),
            "cpu_mt": self.cpu_mt.to_dict() if self.cpu_mt is not None else None,
            "gpu": self.gpu.to_dict() if self.gpu is not None else None,
            "speedup_vs_cpu_1t": self.speedup_vs_cpu_1t,
            "speedup_vs_cpu_mt": self.speedup_vs_cpu_mt,
        }


@dataclass(frozen=True)
class ProjectRunResult:
    project_name: str
    project_dir: Path
    profile_name: str
    kind: str  # "bench" | "raw"
    effective_backend: str  # "gpu" | "cpu"
    passed: bool
    bench_result: BenchResult | None = None
    raw_result: RunResult | None = None
    fallback_note: str | None = None
    waveform_path: Path | None = None
    repro_waveform_path: Path | None = None


def _as_str_tuple(raw: Any, *, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, list) and all(isinstance(x, str) for x in raw):
        return tuple(raw)
    raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: '{field_name}' must be a list of strings")


def _as_opt_int(
    raw: Any,
    *,
    field_name: str,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: '{field_name}' must be an integer")
    if min_value is not None and raw < min_value:
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: '{field_name}' must be >= {min_value}, got {raw}"
        )
    if max_value is not None and raw > max_value:
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: '{field_name}' must be <= {max_value}, got {raw}"
        )
    return raw


def _as_int_default(
    raw: Any,
    default: int,
    *,
    field_name: str,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    val = _as_opt_int(raw, field_name=field_name, min_value=min_value, max_value=max_value)
    return default if val is None else val


def resolve_project_config_path(target: str | Path | None = None) -> Path | None:
    """Resolve `rtljet.toml` from `None` (cwd), a directory path, or an explicit `.toml` path."""
    if target is None:
        cand = Path.cwd() / PROJECT_CONFIG_FILENAME
        return cand.resolve() if cand.is_file() else None
    p = Path(target).expanduser()
    if p.is_dir():
        cand = p / PROJECT_CONFIG_FILENAME
        return cand.resolve() if cand.is_file() else None
    if p.is_file() and p.suffix.lower() == ".toml":
        return p.resolve()
    return None


def _validate_toml_keys(
    tbl: Mapping[str, Any],
    allowed: frozenset[str],
    *,
    section: str,
    hint_group: str,
    cfg_path: Path,
) -> None:
    unknown = sorted(k for k in tbl.keys() if k not in allowed)
    if not unknown:
        return
    bad = unknown[0]
    hint_key = _COMMON_KEY_HINTS.get((hint_group, bad))
    if hint_key is None:
        close = difflib.get_close_matches(bad, sorted(allowed), n=1, cutoff=0.5)
        hint_key = close[0] if close else None
    hint_msg = f" Did you mean {hint_key!r}?" if hint_key else ""
    extra_note = (
        " Custom user parameters belong under `[profiles.<name>.params]`."
        if hint_group == "profiles"
        else ""
    )
    raise ProjectError(
        f"RTLJ_PROJECT_CONFIG_INVALID: unknown key {bad!r} in {section} of {cfg_path}.{hint_msg}{extra_note} "
        f"(allowed keys: {', '.join(sorted(allowed))})"
    )


def _validate_schema_version(raw_ver: Any, *, where: str, cfg_path: Path) -> None:
    if raw_ver is None:
        return
    if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver != PROJECT_TOML_SCHEMA_VERSION:
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: unsupported schema_version={raw_ver!r} in {where} of {cfg_path} "
            f"(supported: {PROJECT_TOML_SCHEMA_VERSION})"
        )


def load_project_config(path: str | Path | None = None) -> ProjectConfig:
    """Load and validate an `rtljet.toml` project manifest."""
    cfg_path = resolve_project_config_path(path)
    if cfg_path is None:
        where = str(Path(path).expanduser()) if path is not None else str(Path.cwd())
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_NOT_FOUND: no '{PROJECT_CONFIG_FILENAME}' found in {where}. "
            "Run `rtljet init <dir>` to create a project or pass a compiled .manifest.json/.ptx to `rtljet run`."
        )
    try:
        parsed = parse_toml_text(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: failed to parse {cfg_path}: {exc}") from exc

    _validate_toml_keys(parsed, PROJECT_TOML_TOP_KEYS, section="top-level", hint_group="top", cfg_path=cfg_path)
    _validate_schema_version(parsed.get("schema_version"), where="top-level", cfg_path=cfg_path)

    proj_tbl = parsed.get("project")
    if not isinstance(proj_tbl, dict):
        raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: {cfg_path} missing [project] table")
    _validate_toml_keys(proj_tbl, PROJECT_TOML_PROJECT_KEYS, section="[project]", hint_group="project", cfg_path=cfg_path)
    _validate_schema_version(proj_tbl.get("schema_version"), where="[project]", cfg_path=cfg_path)

    proj_dir = cfg_path.parent.resolve()
    proj_name = str(proj_tbl.get("name") or proj_dir.name)
    entry_raw = proj_tbl.get("entry")
    entry = str(entry_raw).strip() if isinstance(entry_raw, str) and entry_raw.strip() else None
    top_raw = proj_tbl.get("top")
    top = str(top_raw).strip() if isinstance(top_raw, str) and top_raw.strip() else None

    if entry is None and top is None:
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: [project] in {cfg_path} must set either 'entry' (Bench Python file) "
            "or 'top' (pure-RTL top module)."
        )

    proj_frontend = str(proj_tbl.get("frontend", "auto")).strip().lower()
    if proj_frontend not in _VALID_PROJECT_FRONTENDS:
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: [project].frontend={proj_frontend!r} in {cfg_path} "
            f"(expected one of {sorted(_VALID_PROJECT_FRONTENDS)})"
        )
    proj_mode = str(proj_tbl.get("mode", "auto")).strip().lower()
    if proj_mode not in _VALID_PROJECT_MODES:
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: [project].mode={proj_mode!r} in {cfg_path} "
            f"(expected one of {sorted(_VALID_PROJECT_MODES)})"
        )

    raw_profiles = parsed.get("profiles")
    profiles: dict[str, ProjectProfile] = {}
    if raw_profiles is not None and not isinstance(raw_profiles, dict):
        raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: [profiles] in {cfg_path} must be a table")
    if isinstance(raw_profiles, dict):
        for pname, pdata in raw_profiles.items():
            if not isinstance(pdata, dict):
                raise ProjectError(
                    f"RTLJ_PROJECT_CONFIG_INVALID: [profiles.{pname}] must be a table"
                )
            _validate_toml_keys(
                pdata,
                PROJECT_TOML_PROFILE_KEYS,
                section=f"[profiles.{pname}]",
                hint_group="profiles",
                cfg_path=cfg_path,
            )
            backend = str(pdata.get("backend", "auto")).strip().lower()
            if backend not in ("auto", "gpu", "cpu"):
                raise ProjectError(
                    f"RTLJ_PROJECT_CONFIG_INVALID: [profiles.{pname}].backend={backend!r} "
                    "(expected 'auto', 'gpu', or 'cpu')"
                )
            prof_mode = str(pdata["mode"]).strip().lower() if pdata.get("mode") is not None else None
            if prof_mode is not None and prof_mode not in _VALID_PROJECT_MODES:
                raise ProjectError(
                    f"RTLJ_PROJECT_CONFIG_INVALID: [profiles.{pname}].mode={prof_mode!r} "
                    f"(expected one of {sorted(_VALID_PROJECT_MODES)})"
                )
            raw_params = pdata.get("params")
            if raw_params is not None and not isinstance(raw_params, dict):
                raise ProjectError(
                    f"RTLJ_PROJECT_CONFIG_INVALID: [profiles.{pname}.params] must be a table"
                )
            max_regs = pdata.get("max_registers", "auto")
            if isinstance(max_regs, str) and max_regs.lower() == "none":
                max_regs = None
            profiles[pname] = ProjectProfile(
                name=pname,
                backend=backend,
                instances=_as_int_default(
                    pdata.get("instances"), 256, field_name=f"profiles.{pname}.instances", min_value=1
                ),
                cpu_instances=_as_opt_int(
                    pdata.get("cpu_instances"), field_name=f"profiles.{pname}.cpu_instances", min_value=1
                ),
                cycles=_as_int_default(
                    pdata.get("cycles"), 200, field_name=f"profiles.{pname}.cycles", min_value=1
                ),
                frames=_as_opt_int(pdata.get("frames"), field_name=f"profiles.{pname}.frames", min_value=1),
                seed=_as_int_default(pdata.get("seed"), 1, field_name=f"profiles.{pname}.seed"),
                mode=prof_mode,
                arch=str(pdata.get("arch", "auto")),
                kway=_as_int_default(
                    pdata.get("kway"), 2, field_name=f"profiles.{pname}.kway", min_value=1
                ),
                block_size=_as_opt_int(
                    pdata.get("block_size"),
                    field_name=f"profiles.{pname}.block_size",
                    min_value=1,
                    max_value=1024,
                ),
                max_registers=max_regs,
                device_id=_as_int_default(
                    pdata.get("device_id"), 0, field_name=f"profiles.{pname}.device_id", min_value=0
                ),
                warmup=bool(pdata.get("warmup", False)),
                fast_compile=bool(pdata.get("fast_compile", False)),
                waveform=str(pdata["waveform"]) if pdata.get("waveform") is not None else None,
                waveform_instance=_as_int_default(
                    pdata.get("waveform_instance"),
                    0,
                    field_name=f"profiles.{pname}.waveform_instance",
                    min_value=0,
                ),
                out_dir=str(pdata["out_dir"]) if pdata.get("out_dir") is not None else None,
                params=dict(raw_params) if isinstance(raw_params, dict) else {},
                raw=dict(pdata),
            )

    if not profiles:
        profiles["default"] = ProjectProfile(name="default")

    default_profile = str(proj_tbl.get("default_profile") or ("default" if "default" in profiles else next(iter(profiles))))
    if default_profile not in profiles:
        raise ProjectError(
            f"RTLJ_PROJECT_PROFILE_NOT_FOUND: default_profile {default_profile!r} not defined in [profiles] "
            f"(available: {sorted(profiles.keys())})"
        )

    raw_bench = parsed.get("benchmark")
    bench_cfg = ProjectBenchmarkConfig()
    if raw_bench is not None:
        if not isinstance(raw_bench, dict):
            raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: [benchmark] in {cfg_path} must be a table")
        _validate_toml_keys(
            raw_bench,
            PROJECT_TOML_BENCHMARK_KEYS,
            section="[benchmark]",
            hint_group="benchmark",
            cfg_path=cfg_path,
        )
        bench_cfg = ProjectBenchmarkConfig(
            gpu_instances=_as_int_default(
                raw_bench.get("gpu_instances"), 16384, field_name="benchmark.gpu_instances", min_value=1
            ),
            cpu_instances=_as_int_default(
                raw_bench.get("cpu_instances"), 128, field_name="benchmark.cpu_instances", min_value=1
            ),
            cycles=_as_opt_int(raw_bench.get("cycles"), field_name="benchmark.cycles", min_value=1),
            parity_instances=_as_int_default(
                raw_bench.get("parity_instances"), 16, field_name="benchmark.parity_instances", min_value=0
            ),
            parity_cycles=_as_opt_int(
                raw_bench.get("parity_cycles"), field_name="benchmark.parity_cycles", min_value=1
            ),
            seed=_as_opt_int(raw_bench.get("seed"), field_name="benchmark.seed"),
        )

    has_proj_plugins_key = "plugins" in proj_tbl
    raw_proj_plugins = proj_tbl.get("plugins")
    if raw_proj_plugins is None:
        proj_plugins: tuple[str, ...] = ()
    elif isinstance(raw_proj_plugins, list) and all(isinstance(x, str) for x in raw_proj_plugins):
        proj_plugins = tuple(raw_proj_plugins)
    else:
        raise ProjectError("RTLJ_PROJECT_CONFIG_INVALID: 'project.plugins' must be a list of strings")
    raw_plugins = parsed.get("plugins")
    if entry is None and (has_proj_plugins_key or raw_plugins is not None):
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: plugins in {cfg_path} are only supported for Bench projects "
            "(set `[project].entry = \"tb/bench.py\"`)."
        )
    plugin_configs: dict[str, dict[str, Any]] = {}
    if raw_plugins is not None:
        if not isinstance(raw_plugins, dict):
            raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: [plugins] in {cfg_path} must be a table")
        declared_plugins = frozenset(proj_plugins)
        _validate_toml_keys(
            raw_plugins,
            declared_plugins,
            section="[plugins]",
            hint_group="plugins",
            cfg_path=cfg_path,
        )
        for pname, pcfg in raw_plugins.items():
            if not isinstance(pcfg, dict):
                raise ProjectError(
                    f"RTLJ_PROJECT_CONFIG_INVALID: [plugins.{pname}] in {cfg_path} must be a table"
                )
            plugin_configs[pname] = dict(pcfg)

    raw_proj_params = proj_tbl.get("params")
    if raw_proj_params is not None and not isinstance(raw_proj_params, dict):
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: project.params in {cfg_path} must be a table of KEY = VALUE"
        )
    proj_params: dict[str, int | str] = {}
    if isinstance(raw_proj_params, dict):
        for pk, pv in raw_proj_params.items():
            if not isinstance(pv, (int, str)):
                raise ProjectError(
                    f"RTLJ_PROJECT_CONFIG_INVALID: project.params.{pk} in {cfg_path} must be an int or string"
                )
            proj_params[str(pk)] = pv

    raw_proj_clocks = proj_tbl.get("clocks")
    if raw_proj_clocks is not None and not isinstance(raw_proj_clocks, dict):
        raise ProjectError(
            f"RTLJ_PROJECT_CONFIG_INVALID: project.clocks in {cfg_path} must be a table of PORT = DIV or PORT = [DIV, PHASE]"
        )
    proj_clocks: dict[str, tuple[int, int]] = {}
    if isinstance(raw_proj_clocks, dict):
        from rtljet.frontend.netlist import normalize_clocks

        try:
            proj_clocks = normalize_clocks(raw_proj_clocks)
        except ValueError as exc:
            raise ProjectError(f"RTLJ_PROJECT_CONFIG_INVALID: {exc}") from exc

    return ProjectConfig(
        config_path=cfg_path,
        project_dir=proj_dir,
        name=proj_name,
        entry=entry,
        default_profile=default_profile,
        top=top,
        sources=_as_str_tuple(proj_tbl.get("sources"), field_name="project.sources"),
        filelists=_as_str_tuple(proj_tbl.get("filelists"), field_name="project.filelists"),
        filelists_rel=_as_str_tuple(proj_tbl.get("filelists_rel"), field_name="project.filelists_rel"),
        include_dirs=_as_str_tuple(proj_tbl.get("include_dirs"), field_name="project.include_dirs"),
        lib_dirs=_as_str_tuple(proj_tbl.get("lib_dirs"), field_name="project.lib_dirs"),
        lib_exts=_as_str_tuple(proj_tbl.get("lib_exts"), field_name="project.lib_exts"),
        defines=_as_str_tuple(proj_tbl.get("defines"), field_name="project.defines"),
        params=proj_params,
        clocks=proj_clocks,
        frontend=proj_frontend,
        mode=proj_mode,
        reset_cycles=_as_int_default(
            proj_tbl.get("reset_cycles"), 2, field_name="project.reset_cycles", min_value=0
        ),
        profiles=profiles,
        benchmark=bench_cfg,
        plugins=proj_plugins,
        plugin_configs=plugin_configs,
    )


def _load_bench_from_entry(entry_path: Path, *, project_dir: Path, profile: ProjectProfile) -> Bench:
    if not entry_path.is_file():
        raise ProjectError(f"RTLJ_PROJECT_ENTRY_INVALID: project entry file not found: {entry_path}")

    mod_name = f"_rtljet_proj_{secrets.token_hex(6)}"
    spec = importlib.util.spec_from_file_location(mod_name, str(entry_path))
    if spec is None or spec.loader is None:
        raise ProjectError(f"RTLJ_PROJECT_ENTRY_INVALID: cannot load Python entry module: {entry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module

    pre_modules = set(sys.modules.keys())
    added_paths: list[str] = []
    project_roots = (project_dir.resolve(), entry_path.parent.resolve())
    for p in (str(project_dir), str(entry_path.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
            added_paths.append(p)
    try:
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise ProjectError(f"RTLJ_PROJECT_ENTRY_INVALID: failed to import {entry_path}: {exc}") from exc

        builder = getattr(module, "build_bench", None)
        if callable(builder):
            sig = inspect.signature(builder)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if positional:
                tb = builder(profile)
            else:
                tb = builder()
        else:
            tb = getattr(module, "bench", None)
    finally:
        for p in added_paths:
            try:
                sys.path.remove(p)
            except ValueError:
                pass
        sys.modules.pop(mod_name, None)
        for mname in list(sys.modules.keys()):
            if mname in pre_modules:
                continue
            mod_obj = sys.modules.get(mname)
            cand_paths: list[str] = []
            mfile = getattr(mod_obj, "__file__", None)
            if mfile:
                cand_paths.append(str(mfile))
            else:
                mpath_list = getattr(mod_obj, "__path__", None)
                if mpath_list:
                    cand_paths.extend(str(p) for p in mpath_list)
            for raw_p in cand_paths:
                try:
                    mpath = Path(raw_p).resolve()
                except OSError:
                    continue
                if any(mpath.is_relative_to(root) for root in project_roots):
                    sys.modules.pop(mname, None)
                    break

    if not isinstance(tb, Bench):
        raise ProjectError(
            f"RTLJ_PROJECT_ENTRY_INVALID: {entry_path} must define `build_bench() -> Bench` "
            f"(or module-level `bench: Bench`), got {type(tb).__name__}."
        )
    return tb


def _resolve_project_path(project_dir: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (project_dir / p).resolve()


def run_project(
    target: str | Path | None = None,
    *,
    profile: str | None = None,
    backend: str | None = None,
    instances: int | None = None,
    cycles: int | None = None,
    seed: int | None = None,
    mode: str | None = None,
    arch: str | None = None,
    block_size: int | None = None,
    max_registers: int | str | None = "auto",
    max_registers_override: bool = False,
    device_id: int | None = None,
    warmup: bool | None = None,
    fast_compile: bool | None = None,
    waveform: str | Path | None = None,
    waveform_instance: int | None = None,
    out_dir: str | Path | None = None,
    repro_fail: str | Path | None = None,
    extra_plugins: Sequence[Any] = (),
) -> ProjectRunResult:
    """Load `rtljet.toml`, apply profile + CLI overrides, and run the project immediately."""
    cfg = load_project_config(target)
    prof_name = profile or cfg.default_profile
    if prof_name not in cfg.profiles:
        raise ProjectError(
            f"RTLJ_PROJECT_PROFILE_NOT_FOUND: profile {prof_name!r} not found in {cfg.config_path} "
            f"(available: {sorted(cfg.profiles.keys())})"
        )
    prof = cfg.profiles[prof_name]

    eff_instances = instances if instances is not None else prof.instances
    eff_cycles = cycles if cycles is not None else prof.cycles
    eff_frames = prof.frames if cycles is None else None
    eff_seed = seed if seed is not None else prof.seed
    eff_arch = arch if arch is not None else prof.arch
    eff_device = device_id if device_id is not None else prof.device_id
    eff_warmup = warmup if warmup is not None else prof.warmup
    eff_fast = fast_compile if fast_compile is not None else prof.fast_compile
    eff_max_regs = max_registers if max_registers_override else prof.max_registers
    eff_wf_inst = waveform_instance if waveform_instance is not None else prof.waveform_instance
    eff_out = (
        Path(out_dir).expanduser().resolve()
        if out_dir is not None
        else _resolve_project_path(cfg.project_dir, prof.out_dir or f"build/{prof_name}")
    )

    eff_wf_path: Path | None = None
    if waveform is not None:
        eff_wf_path = Path(waveform).expanduser().resolve()
    elif prof.waveform is not None:
        eff_wf_path = _resolve_project_path(cfg.project_dir, prof.waveform)

    req_backend = (backend or prof.backend or "auto").lower()

    if cfg.entry is not None:
        entry_path = _resolve_project_path(cfg.project_dir, cfg.entry)
        tb = _load_bench_from_entry(entry_path, project_dir=cfg.project_dir, profile=prof)
        if cfg.plugins:
            toml_plugins = load_plugins_from_names(cfg.plugins, cfg.plugin_configs)
            tb._plugins = (*toml_plugins, *tb._plugins)
        if extra_plugins:
            tb._plugins = (*tb._plugins, *extra_plugins)
        if cfg.clocks and not tb.clocks:
            tb.clocks = dict(cfg.clocks)
        eff_mode = mode if mode is not None else prof.mode
        if eff_mode is not None:
            tb.mode = eff_mode
        eff_bs = block_size if block_size is not None else prof.block_size
        if eff_bs is not None:
            tb.block_size = eff_bs

        fallback_note: str | None = None
        if req_backend == "auto":
            if eff_wf_path is not None:
                eff_backend = "cpu"
            else:
                gpu = detect_gpu(eff_device)
                if gpu is not None and gpu.sm_major >= MIN_SUPPORTED_SM_MAJOR:
                    eff_backend = "gpu"
                else:
                    eff_backend = "cpu"
                    if instances is None:
                        eff_instances = prof.cpu_instances if prof.cpu_instances is not None else min(eff_instances, 8)
                    reason = (
                        f"GPU {gpu.arch} < sm_{MIN_SUPPORTED_SM_MAJOR}0"
                        if gpu is not None
                        else "no NVIDIA GPU detected"
                    )
                    fallback_note = (
                        f"{reason}; running profile '{prof_name}' on Verilator CPU backend "
                        f"(instances={eff_instances}). Pass --backend gpu to require CUDA."
                    )
        else:
            eff_backend = req_backend

        if eff_backend == "cpu" and eff_wf_path is not None:
            eff_wf_path.parent.mkdir(parents=True, exist_ok=True)

        run_kwargs: dict[str, Any] = {
            "instances": eff_instances,
            "seed": eff_seed,
            "kway": prof.kway,
            "out_dir": eff_out,
            "arch": eff_arch,
            "max_registers": eff_max_regs,
            "device_id": eff_device,
            "warmup": eff_warmup,
            "backend": eff_backend,
            "fast_compile": eff_fast,
        }
        if eff_frames is not None:
            run_kwargs["frames"] = eff_frames
        else:
            run_kwargs["cycles"] = eff_cycles
        if eff_backend == "cpu":
            run_kwargs["waveform"] = eff_wf_path
            run_kwargs["waveform_instance"] = eff_wf_inst

        res = tb.run(**run_kwargs)
        repro_wf: Path | None = None
        if not res.passed and repro_fail is not None and res.first_fail is not None:
            repro_out = Path(repro_fail).expanduser().resolve()
            repro_out.parent.mkdir(parents=True, exist_ok=True)
            rep = res.repro(waveform_out=repro_out)
            repro_wf = rep.waveform_path

        return ProjectRunResult(
            project_name=cfg.name,
            project_dir=cfg.project_dir,
            profile_name=prof_name,
            kind="bench",
            effective_backend=eff_backend,
            passed=res.passed,
            bench_result=res,
            fallback_note=fallback_note,
            waveform_path=eff_wf_path if eff_backend == "cpu" else None,
            repro_waveform_path=repro_wf,
        )

    assert cfg.top is not None
    if req_backend == "cpu":
        raise ProjectError(
            "RTLJ_PROJECT_CONFIG_INVALID: pure-RTL raw projects (without `entry = \"tb/bench.py\"`) "
            "run via GPU `run_batch()`. Add a Bench entry or use a verify template for CPU/Verilator execution."
        )
    src_paths = [_resolve_project_path(cfg.project_dir, s) for s in cfg.sources]
    fl_paths = [_resolve_project_path(cfg.project_dir, f) for f in cfg.filelists]
    fl_rel_paths = [_resolve_project_path(cfg.project_dir, f) for f in cfg.filelists_rel]
    inc_paths = [_resolve_project_path(cfg.project_dir, d) for d in cfg.include_dirs]
    lib_paths = [_resolve_project_path(cfg.project_dir, d) for d in cfg.lib_dirs]
    eff_mode = mode or prof.mode or cfg.mode
    eff_bs = block_size if block_size is not None else prof.block_size

    art = compile_design(
        src_paths,
        top=cfg.top,
        out_dir=eff_out,
        mode=eff_mode,
        arch=eff_arch,
        include_dirs=inc_paths,
        defines=cfg.defines,
        lib_dirs=lib_paths,
        lib_exts=cfg.lib_exts,
        params=cfg.params or None,
        filelists=fl_paths,
        filelists_rel=fl_rel_paths,
        frontend=cfg.frontend,
        clocks=cfg.clocks or None,
        reset_cycles=cfg.reset_cycles,
        kway=prof.kway if eff_mode == "warp-kway" else None,
        block_size=eff_bs,
    )
    raw_res = run_batch(
        art.manifest,
        instances=eff_instances,
        cycles=eff_cycles,
        seed=eff_seed,
        mode=mode or prof.mode,
        block_size=eff_bs,
        max_registers=eff_max_regs,
        device_id=eff_device,
        warmup=eff_warmup,
    )
    return ProjectRunResult(
        project_name=cfg.name,
        project_dir=cfg.project_dir,
        profile_name=prof_name,
        kind="raw",
        effective_backend="gpu",
        passed=True,
        raw_result=raw_res,
    )


def _run_bench_cpu_slice(
    cpu_exe: str,
    inst_start: int,
    count: int,
    cycles: int,
    seed: int,
    out_json: Path,
    *,
    num_threads: int = 1,
) -> bool:
    req_t = max(1, int(num_threads))
    proc = subprocess.run(
        [
            cpu_exe,
            str(inst_start),
            str(count),
            str(cycles),
            str(seed & 0xFFFFFFFF),
            str(out_json),
            "-",
            "0",
            "-",
            str(req_t),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ProjectError(
            f"RTLJ_BENCHMARK_CPU_FAILED: Verilator CPU runner exited {proc.returncode}:\n{proc.stderr or proc.stdout}"
        )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    exp_t = min(req_t, max(1, int(count)))
    got_t = int(data.get("eff_threads", 1))
    if exp_t > 1 and got_t != exp_t:
        raise ProjectError(
            f"RTLJ_BENCHMARK_CPU_THREADS_MISMATCH: requested {exp_t} CPU threads, "
            f"but Verilator runner executed with eff_threads={got_t}."
        )
    return int(data.get("failed_instances", 0)) == 0


def _run_raw_verilator_slice_timed(
    cpu_exe: str,
    inst_start: int,
    count: int,
    cycles: int,
    seed: int,
    out_txt: Path,
    *,
    num_threads: int = 1,
) -> tuple[list[int], float | None]:
    proc = subprocess.run(
        [
            cpu_exe,
            str(inst_start),
            str(count),
            str(cycles),
            str(seed & 0xFFFFFFFF),
            str(out_txt),
            "-",
            str(max(1, int(num_threads))),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ProjectError(
            f"RTLJ_BENCHMARK_CPU_FAILED: Verilator runner exited {proc.returncode}:\n{proc.stderr or proc.stdout}"
        )
    sigs: list[int] = [0] * count
    seen = 0
    sim_elapsed_ms: float | None = None
    for line in out_txt.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].strip().split()
            if len(parts) == 2 and parts[0] == "sim_elapsed_ms":
                try:
                    val = float(parts[1])
                    if val > 0.0:
                        sim_elapsed_ms = val
                except ValueError:
                    pass
            continue
        id_s, sig_hex = line.split()
        idx = int(id_s) - inst_start
        if 0 <= idx < count:
            sigs[idx] = int(sig_hex, 16)
            seen += 1
    if seen != count:
        raise ProjectError(
            f"RTLJ_BENCHMARK_CPU_FAILED: incomplete Verilator output ({seen}/{count} instances)"
        )
    return sigs, sim_elapsed_ms


def _run_raw_verilator_slice(
    cpu_exe: str,
    inst_start: int,
    count: int,
    cycles: int,
    seed: int,
    out_txt: Path,
    *,
    num_threads: int = 1,
) -> list[int]:
    sigs, _ = _run_raw_verilator_slice_timed(
        cpu_exe, inst_start, count, cycles, seed, out_txt, num_threads=num_threads
    )
    return sigs


def benchmark_project(
    target: str | Path | None = None,
    *,
    profile: str | None = None,
    gpu_instances: int | None = None,
    cpu_instances: int | None = None,
    cycles: int | None = None,
    seed: int | None = None,
    cpu_threads: int | None = None,
    mode: str | None = None,
    arch: str | None = None,
    block_size: int | None = None,
    max_registers: int | str | None = "auto",
    max_registers_override: bool = False,
    device_id: int | None = None,
    parity_instances: int | None = None,
    parity_cycles: int | None = None,
    skip_parity: bool = False,
    cpu_only: bool = False,
    out_dir: str | Path | None = None,
) -> ProjectBenchmarkResult:
    """Benchmark an RTLJet project: 0-Diff parity check + Verilator (1-core & all-core) vs GPU full speed."""
    cfg = load_project_config(target)
    prof_name = profile or cfg.default_profile
    if prof_name not in cfg.profiles:
        raise ProjectError(
            f"RTLJ_PROJECT_PROFILE_NOT_FOUND: profile {prof_name!r} not found in {cfg.config_path} "
            f"(available: {sorted(cfg.profiles.keys())})"
        )
    prof = cfg.profiles[prof_name]
    bcfg = cfg.benchmark

    eff_gpu_inst = gpu_instances if gpu_instances is not None else bcfg.gpu_instances
    eff_cpu_inst = cpu_instances if cpu_instances is not None else bcfg.cpu_instances
    eff_cycles = cycles if cycles is not None else (bcfg.cycles if bcfg.cycles is not None else prof.cycles)
    eff_seed = seed if seed is not None else (bcfg.seed if bcfg.seed is not None else prof.seed)
    eff_threads = cpu_threads if cpu_threads is not None else max(1, os.cpu_count() or 1)
    eff_par_inst = parity_instances if parity_instances is not None else bcfg.parity_instances
    eff_par_cyc = (
        parity_cycles
        if parity_cycles is not None
        else (bcfg.parity_cycles if bcfg.parity_cycles is not None else min(eff_cycles, 512))
    )
    eff_arch = arch if arch is not None else prof.arch
    eff_device = device_id if device_id is not None else prof.device_id
    eff_max_regs = max_registers if max_registers_override else prof.max_registers
    eff_out = (
        Path(out_dir).expanduser().resolve()
        if out_dir is not None
        else _resolve_project_path(cfg.project_dir, "build/benchmark")
    )
    eff_out.mkdir(parents=True, exist_ok=True)

    if eff_gpu_inst <= 0 or eff_cpu_inst <= 0 or eff_cycles <= 0 or eff_threads <= 0:
        raise ProjectError("RTLJ_BENCHMARK_INVALID_ARGS: instances, cycles, and cpu_threads must be > 0")

    host_cpu = detect_cpu()
    verilator_ver = _detect_verilator_version_short()

    gpu_info = None if cpu_only else detect_gpu(eff_device)
    if not cpu_only and (gpu_info is None or gpu_info.sm_major < MIN_SUPPORTED_SM_MAJOR):
        if gpu_info is None:
            raise ProjectError(
                "RTLJ_BENCHMARK_NO_GPU: no NVIDIA CUDA GPU detected. "
                "Pass --cpu-only to benchmark Verilator CPU alone, or run `rtljet info` to inspect drivers."
            )
        raise ProjectError(
            f"RTLJ_BENCHMARK_NO_GPU: detected GPU {gpu_info.name} ({gpu_info.arch}) is below minimum sm_{MIN_SUPPORTED_SM_MAJOR}0. "
            "Pass --cpu-only to benchmark Verilator CPU alone."
        )

    if cfg.entry is not None:
        entry_path = _resolve_project_path(cfg.project_dir, cfg.entry)
        tb = _load_bench_from_entry(entry_path, project_dir=cfg.project_dir, profile=prof)
        if cfg.plugins:
            toml_plugins = load_plugins_from_names(cfg.plugins, cfg.plugin_configs)
            tb._plugins = (*toml_plugins, *tb._plugins)
        if cfg.clocks and not tb.clocks:
            tb.clocks = dict(cfg.clocks)
        eff_mode_b = mode if mode is not None else prof.mode
        if eff_mode_b is not None:
            tb.mode = eff_mode_b
        eff_bs_b = block_size if block_size is not None else prof.block_size
        if eff_bs_b is not None:
            tb.block_size = eff_bs_b

        # 1. Compile Verilator CPU binary via unified Bench.compile() (and capture parity outputs if enabled)
        par_inst = max(1, min(eff_par_inst, eff_gpu_inst))
        par_cyc = max(1, min(eff_par_cyc, eff_cycles))
        do_parity = (not skip_parity) and (not cpu_only)

        t_cpu0 = time.perf_counter()
        cb_cpu = tb.compile(
            backend="cpu",
            out_dir=eff_out / "cpu",
        )
        cpu_compile_s = time.perf_counter() - t_cpu0
        cpu_probe = (
            cb_cpu.run(
                instances=par_inst,
                cycles=par_cyc,
                seed=eff_seed,
                return_sigs=True,
                plugins=tb.plugins,
                _orig_bench=tb,
            )
            if do_parity
            else None
        )

        # 2. Compile GPU via unified Bench.compile(), run 0-Diff parity check, and run warmed GPU benchmark
        gpu_compile_s: float | None = None
        parity_passed: bool | None = None
        gpu_side: BenchmarkSideResult | None = None

        if not cpu_only:
            t_gpu0 = time.perf_counter()
            cb_gpu = tb.compile(
                backend="gpu",
                kway=prof.kway,
                out_dir=eff_out / "gpu",
                arch=eff_arch,
                device_id=eff_device,
                gpu_info=gpu_info,
            )
            gpu_compile_s = time.perf_counter() - t_gpu0
            with CudaContext(device_id=eff_device) as ctx:
                if do_parity:
                    assert cpu_probe is not None
                    gpu_probe = cb_gpu.run(
                        instances=par_inst,
                        cycles=par_cyc,
                        seed=eff_seed,
                        max_registers=eff_max_regs,
                        device_id=eff_device,
                        warmup=False,
                        return_sigs=True,
                        cuda_ctx=ctx,
                        plugins=tb.plugins,
                    )
                    parity_passed = (
                        gpu_probe.passed == cpu_probe.passed
                        and gpu_probe.output_sigs == cpu_probe.output_sigs
                        and gpu_probe.coverage == cpu_probe.coverage
                        and gpu_probe.actor_metrics == cpu_probe.actor_metrics
                    )
                    if not parity_passed:
                        raise ProjectError(
                            f"RTLJ_BENCHMARK_PARITY_MISMATCH: GPU vs Verilator CPU mismatch on '{tb.top}' "
                            f"(gpu_passed={gpu_probe.passed}, cpu_passed={cpu_probe.passed}, "
                            f"sigs_match={gpu_probe.output_sigs == cpu_probe.output_sigs})."
                        )

                gpu_res = cb_gpu.run(
                    instances=eff_gpu_inst,
                    cycles=eff_cycles,
                    seed=eff_seed,
                    max_registers=eff_max_regs,
                    device_id=eff_device,
                    warmup=True,
                    return_sigs=False,
                    cuda_ctx=ctx,
                    plugins=tb.plugins,
                )
            gpu_side = BenchmarkSideResult(
                label=f"RTLJet GPU ({gpu_res.mode})",
                backend="gpu",
                threads=1,
                instances=eff_gpu_inst,
                cycles=eff_cycles,
                elapsed_ms=gpu_res.elapsed_ms,
                passed=gpu_res.passed,
                device_name=gpu_res.gpu_name,
                mode=gpu_res.mode,
                jit_registers=gpu_res.jit_registers,
                jit_spill_bytes=gpu_res.jit_spill_bytes,
            )

        # 3. Verilator CPU 1T & all-T single-process dynamic work-stealing benchmarks via CompiledBench.run()
        cpu_res_1t = cb_cpu.run(
            instances=eff_cpu_inst,
            cycles=eff_cycles,
            seed=eff_seed,
            num_threads=1,
            plugins=tb.plugins,
            _orig_bench=tb,
        )
        cpu_1t = BenchmarkSideResult(
            label="RTLJet CPU (Verilator+LLVM, 1T)",
            backend="cpu_1t",
            threads=1,
            instances=eff_cpu_inst,
            cycles=eff_cycles,
            elapsed_ms=cpu_res_1t.elapsed_ms,
            passed=cpu_res_1t.passed,
            device_name="RTLJet CPU (Verilator+LLVM, 1 thread)",
            mode="cpu",
        )

        cpu_mt: BenchmarkSideResult | None = None
        if eff_threads > 1:
            mt_insts = eff_cpu_inst * eff_threads
            cpu_res_mt = cb_cpu.run(
                instances=mt_insts,
                cycles=eff_cycles,
                seed=eff_seed,
                num_threads=eff_threads,
                plugins=tb.plugins,
                _orig_bench=tb,
            )
            cpu_mt = BenchmarkSideResult(
                label=f"RTLJet CPU (Verilator+LLVM, {eff_threads}T)",
                backend="cpu_mt",
                threads=eff_threads,
                instances=mt_insts,
                cycles=eff_cycles,
                elapsed_ms=cpu_res_mt.elapsed_ms,
                passed=cpu_res_mt.passed,
                device_name=f"RTLJet CPU (Verilator+LLVM, {eff_threads} threads)",
                mode="cpu",
            )

        return ProjectBenchmarkResult(
            project_name=cfg.name,
            project_dir=cfg.project_dir,
            profile_name=prof_name,
            module=tb.top,
            kind="bench",
            seed=eff_seed,
            cycles=eff_cycles,
            gpu_compile_s=gpu_compile_s,
            cpu_compile_s=cpu_compile_s,
            parity_checked=do_parity,
            parity_passed=parity_passed,
            parity_instances=par_inst if do_parity else 0,
            parity_cycles=par_cyc if do_parity else 0,
            cpu_1t=cpu_1t,
            cpu_mt=cpu_mt,
            gpu=gpu_side,
            cpu_info=host_cpu,
            verilator_version=verilator_ver,
        )

    # Pure-RTL raw mode benchmark
    from rtljet.repro.verilator import _build_verilator_sim

    assert cfg.top is not None
    src_paths = [_resolve_project_path(cfg.project_dir, s) for s in cfg.sources]
    fl_paths = [_resolve_project_path(cfg.project_dir, f) for f in cfg.filelists]
    fl_rel_paths = [_resolve_project_path(cfg.project_dir, f) for f in cfg.filelists_rel]
    inc_paths = [_resolve_project_path(cfg.project_dir, d) for d in cfg.include_dirs]
    lib_paths = [_resolve_project_path(cfg.project_dir, d) for d in cfg.lib_dirs]
    eff_mode = mode or prof.mode or cfg.mode
    eff_bs = block_size if block_size is not None else prof.block_size

    t_gpu0 = time.perf_counter()
    art = compile_design(
        src_paths,
        top=cfg.top,
        out_dir=eff_out / "gpu",
        mode=eff_mode,
        arch=eff_arch if not cpu_only else "sm_89",
        include_dirs=inc_paths,
        defines=cfg.defines,
        lib_dirs=lib_paths,
        lib_exts=cfg.lib_exts,
        params=cfg.params or None,
        filelists=fl_paths,
        filelists_rel=fl_rel_paths,
        frontend=cfg.frontend,
        clocks=cfg.clocks or None,
        reset_cycles=cfg.reset_cycles,
        kway=prof.kway if eff_mode == "warp-kway" else None,
        block_size=eff_bs,
    )
    gpu_compile_s_raw = time.perf_counter() - t_gpu0
    manifest_data = json.loads(art.manifest.read_text(encoding="utf-8"))

    t_cpu0 = time.perf_counter()
    cpu_exe_path, _ = _build_verilator_sim(manifest_data, eff_out / "cpu_vbuild", trace_fmt=None)
    cpu_compile_s = time.perf_counter() - t_cpu0
    cpu_exe = str(cpu_exe_path)

    par_inst = max(1, min(eff_par_inst, eff_gpu_inst))
    par_cyc = max(1, min(eff_par_cyc, eff_cycles))
    do_parity = (not skip_parity) and (not cpu_only)
    parity_passed = None
    gpu_side = None

    with tempfile.TemporaryDirectory(prefix="rtljet_bench_raw_") as td:
        td_p = Path(td)
        if not cpu_only:
            if do_parity:
                gpu_par = run_batch(
                    art.manifest,
                    instances=par_inst,
                    cycles=par_cyc,
                    seed=eff_seed,
                    mode=mode or prof.mode,
                    block_size=eff_bs,
                    max_registers=eff_max_regs,
                    device_id=eff_device,
                )
                cpu_par_sigs = _run_raw_verilator_slice(
                    cpu_exe, 0, par_inst, par_cyc, eff_seed, td_p / "par.txt"
                )
                parity_passed = list(gpu_par.signatures) == cpu_par_sigs
                if not parity_passed:
                    raise ProjectError(
                        f"RTLJ_BENCHMARK_PARITY_MISMATCH: GPU vs Verilator signature mismatch on '{art.top}'"
                    )

            raw_res = run_batch(
                art.manifest,
                instances=eff_gpu_inst,
                cycles=eff_cycles,
                seed=eff_seed,
                mode=mode or prof.mode,
                block_size=eff_bs,
                max_registers=eff_max_regs,
                device_id=eff_device,
                warmup=True,
            )
            gpu_side = BenchmarkSideResult(
                label=f"RTLJet GPU ({raw_res.mode})",
                backend="gpu",
                threads=1,
                instances=eff_gpu_inst,
                cycles=eff_cycles,
                elapsed_ms=raw_res.elapsed_ms,
                passed=True,
                device_name=raw_res.gpu_name,
                mode=raw_res.mode,
                jit_registers=raw_res.jit_registers,
                jit_spill_bytes=raw_res.jit_spill_bytes,
            )

        t1 = time.perf_counter()
        _, sim_1t_ms = _run_raw_verilator_slice_timed(
            cpu_exe, 0, eff_cpu_inst, eff_cycles, eff_seed, td_p / "c1.txt", num_threads=1
        )
        wall_1t_ms = (time.perf_counter() - t1) * 1000.0
        dt_1t_ms = sim_1t_ms if (sim_1t_ms is not None and sim_1t_ms > 0.0) else wall_1t_ms
        cpu_1t = BenchmarkSideResult(
            label="Verilator CPU (1T)",
            backend="cpu_1t",
            threads=1,
            instances=eff_cpu_inst,
            cycles=eff_cycles,
            elapsed_ms=dt_1t_ms,
            passed=True,
            device_name="Verilator CPU (1 thread)",
            mode="cpu",
        )

        cpu_mt = None
        if eff_threads > 1:
            mt_insts = eff_cpu_inst * eff_threads
            t_mt = time.perf_counter()
            _, sim_mt_ms = _run_raw_verilator_slice_timed(
                cpu_exe, 0, mt_insts, eff_cycles, eff_seed, td_p / "cmt.txt", num_threads=eff_threads
            )
            wall_mt_ms = (time.perf_counter() - t_mt) * 1000.0
            dt_mt_ms = sim_mt_ms if (sim_mt_ms is not None and sim_mt_ms > 0.0) else wall_mt_ms
            cpu_mt = BenchmarkSideResult(
                label=f"Verilator CPU ({eff_threads}T)",
                backend="cpu_mt",
                threads=eff_threads,
                instances=mt_insts,
                cycles=eff_cycles,
                elapsed_ms=dt_mt_ms,
                passed=True,
                device_name=f"Verilator CPU ({eff_threads} threads)",
                mode="cpu",
            )

    return ProjectBenchmarkResult(
        project_name=cfg.name,
        project_dir=cfg.project_dir,
        profile_name=prof_name,
        module=art.top,
        kind="raw",
        seed=eff_seed,
        cycles=eff_cycles,
        gpu_compile_s=None if cpu_only else gpu_compile_s_raw,
        cpu_compile_s=cpu_compile_s,
        parity_checked=do_parity,
        parity_passed=parity_passed,
        parity_instances=par_inst if do_parity else 0,
        parity_cycles=par_cyc if do_parity else 0,
        cpu_1t=cpu_1t,
        cpu_mt=cpu_mt,
        gpu=gpu_side,
        cpu_info=host_cpu,
        verilator_version=verilator_ver,
    )


DEFAULT_BENCHMARK_SUITE_CASES: tuple[str, ...] = ("viterbi", "dma-ctrl", "cipher")


def _suite_slugify(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("_")
    return s or "host"


def _suite_next_pow2(n: int) -> int:
    v = 1
    while v < n:
        v <<= 1
    return v


def _suite_saturated_config(case_name: str, gpu: CudaDeviceInfo) -> tuple[int, int | None]:
    """Choose SM-saturated ``(gpu_instances, cycles_override)`` for built-in suite cases."""
    sm = max(1, gpu.sm_count)
    if case_name == "viterbi":
        inst = min(524_288, max(65_536, _suite_next_pow2(sm * 2048)))
        cyc = 2000 if sm >= 80 else 1000
        return inst, cyc
    if case_name == "dma-ctrl":
        inst = min(262_144, max(16_384, _suite_next_pow2(sm * 1024)))
        return inst, 384
    if case_name == "cipher":
        inst = min(1_048_576, max(65_536, _suite_next_pow2(sm * 4096)))
        return inst, 2000
    return min(262_144, max(16_384, _suite_next_pow2(sm * 1024))), None


def _ensure_benchmark_toolchain(
    *,
    auto_install: bool,
    show_progress: bool,
    stream: TextIO | None = None,
) -> bool:
    """Ensure required EDA + LLVM tools exist; auto-install managed toolchain if enabled."""
    req = ["yosys", "verilator", "opt", "llc", "llvm-link", "clang"]
    if sys.platform == "win32":
        req.extend(["g++", "make"])
    missing = [t for t in req if find_tool(t) is None]
    if not missing:
        return False
    if not auto_install:
        raise ProjectError(
            f"RTLJ_BENCHMARK_TOOLCHAIN_MISSING: missing required tools: {', '.join(missing)}. "
            "Run `rtljet toolchain install` (or omit --no-auto-install) to provision the managed toolchain."
        )
    out = stream if stream is not None else sys.stderr
    print(
        f"[rtljet] Missing EDA tools ({', '.join(missing)}); "
        "installing verified user-space toolchain (one-time, cached in ~/.cache/rtljet/toolchain)...",
        file=out,
        flush=True,
    )
    try:
        install_toolchain(show_progress=show_progress, progress_stream=out)
    except (ToolchainError, OSError) as exc:
        raise ProjectError(
            f"RTLJ_BENCHMARK_TOOLCHAIN_INSTALL_FAILED: automatic toolchain installation failed: {exc}\n"
            "For offline/air-gapped hosts, run: rtljet toolchain install --from-archive <archive> --sha256 <hex>"
        ) from exc
    return True


def _measure_suite_gpu_median(
    proj_dir: Path,
    *,
    gpu_instances: int,
    cycles: int | None,
    mode: str | None,
    arch: str | None,
    block_size: int | None,
    max_registers: int | str | None,
    max_registers_override: bool,
    device_id: int | None,
    repeats: int,
    out_dir: Path,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    for _ in range(max(1, repeats)):
        res = benchmark_project(
            proj_dir,
            gpu_instances=gpu_instances,
            cpu_instances=16,
            cycles=cycles,
            cpu_threads=1,
            mode=mode,
            arch=arch,
            block_size=block_size,
            max_registers=max_registers,
            max_registers_override=max_registers_override,
            device_id=device_id,
            skip_parity=True,
            out_dir=out_dir,
        )
        assert res.gpu is not None
        samples.append(res.gpu.to_dict())

    rates = [float(s["gcycles_per_sec"]) for s in samples]
    times = [float(s["elapsed_ms"]) for s in samples]
    out = dict(samples[0])
    out["gcycles_per_sec"] = statistics.median(rates)
    out["mcycles_per_sec"] = out["gcycles_per_sec"] * 1e3
    out["elapsed_ms"] = statistics.median(times)
    out["repeats"] = len(samples)
    out["all_gcycles_per_sec"] = [round(r, 4) for r in rates]
    out["min_gcycles_per_sec"] = min(rates)
    out["max_gcycles_per_sec"] = max(rates)
    return out


def benchmark_suite(
    *,
    cases: Sequence[str] | None = None,
    tag: str | None = None,
    gpu_instances: int | None = None,
    cpu_instances: int | None = None,
    cycles: int | None = None,
    seed: int | None = None,
    cpu_threads: int | None = None,
    mode: str | None = None,
    arch: str | None = None,
    block_size: int | None = None,
    max_registers: int | str | None = "auto",
    max_registers_override: bool = False,
    device_id: int | None = None,
    parity_instances: int | None = None,
    parity_cycles: int | None = None,
    skip_parity: bool = False,
    cpu_only: bool = False,
    repeats: int = 3,
    auto_install_toolchain: bool = True,
    show_progress: bool = True,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the zero-config built-in showcase benchmark suite (``viterbi``, ``dma-ctrl``, ``cipher``).

    Returns a ``schema_version: 1`` dictionary directly compatible with
    ``benchmarks/hardware_matrix.py --merge``.
    """
    from rtljet import __version__ as rtljet_version

    selected_cases = tuple(cases) if cases is not None else DEFAULT_BENCHMARK_SUITE_CASES
    if not selected_cases:
        raise ProjectError("RTLJ_BENCHMARK_INVALID_ARGS: --cases must specify at least one showcase case")
    valid_cases = {name for name, _ in list_builtin_examples()}
    unknown = [c for c in selected_cases if c not in valid_cases]
    if unknown:
        raise ProjectError(
            f"RTLJ_BENCHMARK_INVALID_ARGS: unknown showcase case(s) {unknown!r} "
            f"(available: {sorted(valid_cases)})"
        )
    if repeats <= 0:
        raise ProjectError("RTLJ_BENCHMARK_INVALID_ARGS: --repeats must be > 0")

    _ensure_benchmark_toolchain(auto_install=auto_install_toolchain, show_progress=show_progress)

    host_cpu = detect_cpu()
    eff_device = 0 if device_id is None else device_id
    raw_gpu = None if cpu_only else detect_gpu(eff_device)
    fallback_note: str | None = None
    if raw_gpu is not None and raw_gpu.sm_major < MIN_SUPPORTED_SM_MAJOR:
        fallback_note = (
            f"Detected GPU {raw_gpu.name} ({raw_gpu.arch}) is below sm_{MIN_SUPPORTED_SM_MAJOR}0; "
            "running Verilator CPU-only suite."
        )
        raw_gpu = None
    elif not cpu_only and raw_gpu is None:
        fallback_note = "No NVIDIA CUDA GPU detected; running Verilator CPU-only suite."

    effective_cpu_only = bool(cpu_only or raw_gpu is None)
    default_tag = raw_gpu.name if raw_gpu is not None else (host_cpu.name if host_cpu is not None else platform.node())
    eff_tag = tag or _suite_slugify(default_tag)

    gpu_dict: dict[str, Any] | None = None
    if raw_gpu is not None:
        gpu_dict = {
            "device_id": raw_gpu.device_id,
            "name": raw_gpu.name,
            "arch": raw_gpu.arch,
            "sm_count": raw_gpu.sm_count,
            "l2_cache_mb": round(raw_gpu.l2_cache_bytes / (1024 * 1024), 2) if raw_gpu.l2_cache_bytes else 0.0,
            "total_mem_gb": round(raw_gpu.total_mem_bytes / (1024**3), 2) if raw_gpu.total_mem_bytes else 0.0,
            "driver_cuda_version": raw_gpu.driver_cuda_version,
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "suite": True,
        "tag": eff_tag,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rtljet_version": rtljet_version,
        "python_version": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cocotb_version": None,
        "verilator_version": None,
        "fallback_note": fallback_note,
        "cpu": host_cpu.to_dict() if host_cpu is not None else None,
        "gpu": gpu_dict,
        "cases": {},
    }

    def _fmt_rate_short(gcyc_s: float) -> str:
        if gcyc_s >= 1.0:
            return f"{gcyc_s:.2f} Gcyc/s"
        if gcyc_s >= 1e-3:
            return f"{gcyc_s * 1e3:.2f} Mcyc/s"
        return f"{gcyc_s * 1e6:.1f} kcyc/s"

    def _log_progress(msg: str) -> None:
        if show_progress:
            print(msg, file=sys.stderr, flush=True)

    target_desc = f"{raw_gpu.name} ({raw_gpu.arch})" if raw_gpu is not None else "CPU-only (Verilator)"
    _log_progress(
        f"[rtljet] Running benchmark suite ({len(selected_cases)} case(s): "
        f"{', '.join(selected_cases)}) on {target_desc}..."
    )

    def _run_cases_in(root: Path) -> None:
        total_cases = len(selected_cases)
        for idx, cname in enumerate(selected_cases, 1):
            t_case = time.perf_counter()
            if effective_cpu_only:
                _log_progress(f"[rtljet] [{idx}/{total_cases}] {cname}: compiling Verilator CPU & timing...")
            else:
                parity_desc = "skipping parity" if skip_parity else "checking 0-Diff parity"
                _log_progress(
                    f"[rtljet] [{idx}/{total_cases}] {cname}: compiling CPU + GPU kernels & {parity_desc}..."
                )
            proj_dir = root / cname
            case_out = proj_dir / "build" / "benchmark"
            init_project(proj_dir, template=cname, force=True)
            base_res = benchmark_project(
                proj_dir,
                gpu_instances=gpu_instances,
                cpu_instances=cpu_instances,
                cycles=cycles,
                seed=seed,
                cpu_threads=cpu_threads,
                mode=mode,
                arch=arch,
                block_size=block_size,
                max_registers=max_registers,
                max_registers_override=max_registers_override,
                device_id=device_id,
                parity_instances=parity_instances,
                parity_cycles=parity_cycles,
                skip_parity=skip_parity,
                cpu_only=effective_cpu_only,
                out_dir=case_out,
            )
            if report["verilator_version"] is None and base_res.verilator_version:
                report["verilator_version"] = base_res.verilator_version

            case_entry: dict[str, Any] = {
                "module": base_res.module,
                "parity_checked": base_res.parity_checked,
                "parity_passed": base_res.parity_passed,
                "cpu_compile_s": base_res.cpu_compile_s,
                "gpu_compile_s": base_res.gpu_compile_s,
                "cpu_1t": base_res.cpu_1t.to_dict(),
                "cpu_mt": base_res.cpu_mt.to_dict() if base_res.cpu_mt is not None else None,
                "gpu_default": base_res.gpu.to_dict() if base_res.gpu is not None else None,
                "gpu_saturated": None,
                "cocotb": None,
            }

            if not effective_cpu_only and raw_gpu is not None and base_res.gpu is not None:
                if repeats > 1:
                    case_entry["gpu_default"] = _measure_suite_gpu_median(
                        proj_dir,
                        gpu_instances=base_res.gpu.instances,
                        cycles=base_res.cycles,
                        mode=mode,
                        arch=arch,
                        block_size=block_size,
                        max_registers=max_registers,
                        max_registers_override=max_registers_override,
                        device_id=device_id,
                        repeats=repeats,
                        out_dir=case_out,
                    )
                if gpu_instances is None:
                    sat_inst, sat_cyc = _suite_saturated_config(cname, raw_gpu)
                    eff_sat_cyc = cycles if cycles is not None else sat_cyc
                    if sat_inst != base_res.gpu.instances or (eff_sat_cyc is not None and eff_sat_cyc != base_res.cycles):
                        case_entry["gpu_saturated"] = _measure_suite_gpu_median(
                            proj_dir,
                            gpu_instances=sat_inst,
                            cycles=eff_sat_cyc,
                            mode=mode,
                            arch=arch,
                            block_size=block_size,
                            max_registers=max_registers,
                            max_registers_override=max_registers_override,
                            device_id=device_id,
                            repeats=repeats,
                            out_dir=case_out,
                        )
                    else:
                        case_entry["gpu_saturated"] = dict(case_entry["gpu_default"])

            report["cases"][cname] = case_entry
            dt_case = time.perf_counter() - t_case
            cm_side = case_entry.get("cpu_mt") or case_entry["cpu_1t"]
            cm_rate = float(cm_side["gcycles_per_sec"])
            gd_side = case_entry.get("gpu_default")
            gs_side = case_entry.get("gpu_saturated")
            best_g = (
                gs_side
                if (
                    isinstance(gs_side, dict)
                    and (not isinstance(gd_side, dict) or float(gs_side["gcycles_per_sec"]) >= float(gd_side["gcycles_per_sec"]))
                )
                else gd_side
            )
            if isinstance(best_g, dict):
                g_rate = float(best_g["gcycles_per_sec"])
                sp_txt = f", {g_rate / cm_rate:.1f}x vs CPU MT" if cm_rate > 0 else ""
                par_txt = (
                    ", 0-Diff PASS"
                    if (base_res.parity_checked and base_res.parity_passed)
                    else (", parity FAIL" if base_res.parity_checked else "")
                )
                _log_progress(
                    f"[rtljet] [{idx}/{total_cases}] {cname}: done in {dt_case:.1f}s "
                    f"({_fmt_rate_short(g_rate)}{sp_txt}{par_txt})"
                )
            else:
                _log_progress(
                    f"[rtljet] [{idx}/{total_cases}] {cname}: done in {dt_case:.1f}s "
                    f"(CPU MT {_fmt_rate_short(cm_rate)})"
                )

    if out_dir is not None:
        root_p = Path(out_dir).expanduser().resolve()
        root_p.mkdir(parents=True, exist_ok=True)
        _run_cases_in(root_p)
    else:
        with tempfile.TemporaryDirectory(prefix="rtljet_bench_suite_") as td:
            _run_cases_in(Path(td))

    return report


__all__ = [
    "BUILTIN_TEMPLATES",
    "DEFAULT_BENCHMARK_SUITE_CASES",
    "DEFAULT_TEMPLATE_NAME",
    "PROJECT_CONFIG_FILENAME",
    "PROJECT_TOML_BENCHMARK_KEYS",
    "PROJECT_TOML_PROFILE_KEYS",
    "PROJECT_TOML_PROJECT_KEYS",
    "PROJECT_TOML_SCHEMA_VERSION",
    "PROJECT_TOML_TOP_KEYS",
    "BenchmarkSideResult",
    "BuiltinTemplate",
    "CpuInfo",
    "ProjectBenchmarkConfig",
    "ProjectBenchmarkResult",
    "ProjectConfig",
    "ProjectError",
    "ProjectInitResult",
    "ProjectProfile",
    "ProjectRunResult",
    "TemplateSpec",
    "benchmark_project",
    "benchmark_suite",
    "detect_cpu",
    "init_project",
    "list_builtin_examples",
    "list_builtin_templates",
    "load_project_config",
    "parse_template_spec",
    "parse_toml_text",
    "resolve_project_config_path",
    "run_project",
    "sanitize_module_identifier",
]
