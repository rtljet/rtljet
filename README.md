<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-stacked-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-stacked-light.svg">
    <img alt="RTLJet" src="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-stacked-light.svg" width="150">
  </picture>
</p>

<p align="center">
  <strong>GPU-accelerated batch simulation &amp; Python-native verification for Verilog/SystemVerilog</strong><br>
  <sub>Bit-exact CPU/GPU parity · Zero Python dependencies · Linux &amp; Windows</sub>
</p>

<p align="center">
  <a href="https://pypi.org/project/rtljet/"><img alt="PyPI" src="https://img.shields.io/pypi/v/rtljet"></a>
  <a href="https://docs.rtljet.com"><img alt="Docs" src="https://img.shields.io/badge/docs-docs.rtljet.com-2563EB"></a>
  <a href="https://github.com/rtljet/rtljet/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rtljet/rtljet/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/rtljet/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue"></a>
  <a href="#platform--scope"><img alt="Platforms" src="https://img.shields.io/badge/platform-linux--x64%20%7C%20win--x64-lightgrey"></a>
  <a href="https://github.com/rtljet/rtljet/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green"></a>
</p>

`rtljet` compiles Python testbenches (golden models, reactive bus slaves, coroutines, assertions, and coverage) together with unmodified Verilog / SystemVerilog IP into a single fused CUDA kernel—while sharing a bit-exact Verilator CPU backend (`backend="cpu"`) for local waveform debugging.

## Highlights

- **Python-native verification (`rtljet.verify`)**: Static Python DSL with fixed-width types (`u1`..`u64`, `i8`..`i64`), `State` / `Array`, C99/LLVM `RefModel`, reactive `@bfm` slaves, stackless `@sequencer` coroutines, assertions, coverage, anti-vacuity reports, and `rtljet.stdlib` protocol BFMs (**APB3/4**, **AXI4-Lite**, **AXI4-Stream**, **SRAM**, **FIFO Scoreboard**).
- **Zero Python dependencies & managed EDA toolchain**: `dependencies = []` (pure Python + `ctypes` CUDA Driver API); `rtljet toolchain install` provisions SHA-256-verified Yosys (`read_slang`), Verilator, LLVM 21 (+ MSYS2 UCRT64 on Windows) in user space without admin rights or `PATH` edits.
- **Deterministic debug & triage (`rtljet.repro`)**: 0-Diff GPU-vs-Verilator parity, `.tape` v2 pin captures, VCD/FST waveform replay (`repro`), cross-RTL differential checking (`diff`), and Delta Debugging minimization (`minimize`).
- **Declarative plugin architecture (`rtljet.plugins`)**: Extend compilation and result pipelines via `RTLJetPlugin` / `entry_points` / `rtljet.toml`, backed by reusable `Bench.compile()` handles, read-only `runtime_params`, and `record_metric` counters.

## Quick Start

### 1. Run the 2-Line GPU vs Verilator Benchmark

```bash
pip install rtljet
rtljet benchmark
```

When run outside a project directory, `rtljet benchmark` automatically provisions the verified user-space EDA + LLVM toolchain on first run (cached in `~/.cache/rtljet/toolchain`), verifies **0-Diff bit-exact parity** against Verilator, and benchmarks the built-in showcase suite (`viterbi`, `dma-ctrl`, `cipher`) across CPU (1T & all-T) and GPU (falling back to CPU-only if no CUDA GPU is present). For explicit or air-gapped setup, run `rtljet toolchain install` (or `--from-archive <file> --sha256 <hex>`) and `rtljet info`.

<p align="center">
  <a href="https://docs.rtljet.com/benchmarks">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://docs.rtljet.com/assets/rtljet-summary-grid-linear-dark_1440w.png">
      <source media="(prefers-color-scheme: light)" srcset="https://docs.rtljet.com/assets/rtljet-summary-grid-linear-light_1440w.png">
      <img alt="RTLJet 7-GPU Cross-Hardware Benchmark Matrix (GTX 1060 to RTX 5090)" src="https://docs.rtljet.com/assets/rtljet-summary-grid-linear-light_1440w.png" width="100%">
    </picture>
  </a>
</p>

*Aggregate batch throughput (pure simulation, compile excluded; 100% 0-Diff vs Verilator 5.055). Full 7-GPU & 100k-LOC RTL tables and methodology at [docs.rtljet.com/benchmarks](https://docs.rtljet.com/benchmarks).*

### 2. Scaffold a Project, Run Profiles & Inspect RTL

```bash
# Scaffold: rtljet init <dir> [-e/--example NAME | -t/--template NAME]
# Run `rtljet init --list` to see all built-in examples & templates
rtljet init viterbi_demo --example viterbi
cd viterbi_demo

# Run the default profile in rtljet.toml (or pass --profile cpu / --profile gpu)
rtljet run

# Pre-check clocks, resets & simulatability on your own RTL filelists
rtljet inspect -F rtl/design.f --top dut_top --frontend slang
```

## Python API (`rtljet.verify`)

`@kernel` compiles a statically typed Python function (`State` + fixed-width `u1`..`u64`) at **build time** into bare-metal LLVM IR fused directly into the GPU kernel and Verilator CPU binary—zero runtime Python or VPI overhead. `Bench` binds your RTL, streams, `@kernel` golden models, and assertions into one runnable plan:

```python
from rtljet.verify import Bench, RandomWords, State, kernel, u1, u64


# 1. Define persistent golden-model state (auto-reset to 0 before each run)
class CrcState(State):
    acc: u64 = 0


# @kernel compiles this function to bare-metal LLVM IR (no Python at runtime)
@kernel
def crc64_ref(st: CrcState, data: u64, last: u1) -> u64:
    nxt = ((st.acc << 1) | (st.acc >> 63)) ^ data ^ 0x9E3779B97F4A7C15
    st.acc = u64(0) if last else nxt    # clear accumulator at end of packet
    return nxt


# 2. Load unmodified SystemVerilog via a standard -F filelist
tb = Bench(
    filelists_rel=["rtl/crc64_ip.f"],   # paths resolved relative to the .f file
    top="crc64_stream",
    frontend="slang",                   # SV-2012/2017 (packages, structs, etc.)
    random_init=True,                   # randomize unreset FFs to catch reset bugs
)

# 3. Drive randomized 16-word packets with valid/ready bubbles & backpressure
words = tb.seq("words", RandomWords(count=16, width=64, last_index=15))
tb.drive_stream(
    words,
    port="in_data",
    valid="in_valid",
    ready="in_ready",
    sideband={"in_last": "last"},       # assert in_last on word 15
    bubble_prob=0.2,                    # 20% idle bubbles between beats
)
tb.drive_ready("out_ready", prob=0.7)   # 30% downstream backpressure

# 4. Fuse golden model comparison (ordered FIFO queue for variable latency)
tb.compare(
    crc64_ref,
    step_on="in_valid && in_ready",     # advance model on each accepted beat
    inputs={"data": "in_data", "last": "in_last"},
    outputs="out_crc",
    emit_on="in_valid && in_ready && in_last",  # push expected CRC on last beat
    when="out_valid && out_ready",      # compare when DUT outputs a valid CRC
    align="ordered",                    # bounded in-order scoreboard (depth=4)
    min_latency=1,
    max_latency=32,
    depth=4,
)

# 5. Protocol assertion using 1-cycle history: held data must stay stable on stall
tb.assert_always(
    "stall_hold",
    "(prev(in_valid) && !prev(in_ready)) -> (in_valid && in_data == prev(in_data))",
)

# 6. Run 65,536 parallel seeds on GPU; replay any failure on Verilator -> VCD
res = tb.run(instances=65536, frames=16, seed=2026)
if not res.passed:
    res.first_fail.repro("fail_crc64.vcd", extra_cycles=16)
```

## Platform & Scope

- **Platforms**: Linux x64 and Windows x64 (native `cmd` / PowerShell, no WSL or admin privileges).
- **NVIDIA GPUs**: Maxwell (`sm_50`) through Blackwell (`sm_121`), with automatic PTX fallback; no-GPU hosts use `backend="cpu"` (`rtljet run --profile cpu`).
- **RTL Scope**: Single-clock, 2-state (`0`/`1`), cycle-accurate synchronous Verilog & SystemVerilog-2012/2017 (`frontend="slang"`, `-f`/`-F` filelists, explicit `clock_aliases` / `reset_aliases`). Multi-clock async CDC, latches, 4-state `X`/`Z` propagation, and `#delay` timing are rejected fail-fast at compile time.

## Documentation

Full guides, 7-GPU benchmarks, stability contracts, and language specs live at **[docs.rtljet.com](https://docs.rtljet.com)** ([简体中文](https://docs.rtljet.com/zh/)).

## Development

```bash
pip install -e ".[dev]"
ruff check src tests benchmarks
pytest -q
```

## License

Apache-2.0. See [LICENSE](https://github.com/rtljet/rtljet/blob/main/LICENSE).
