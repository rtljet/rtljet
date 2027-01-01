<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rtljet-stacked-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/rtljet-stacked-light.svg">
    <img alt="RTLJet" src="docs/assets/rtljet-stacked-light.svg" width="150">
  </picture>
</p>

<p align="center">
  <strong>GPU-accelerated batch simulation &amp; Python-native verification for Verilog/SystemVerilog with bit-exact CPU/GPU parity.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/rtljet/"><img alt="PyPI" src="https://img.shields.io/pypi/v/rtljet?include_prereleases"></a>
  <a href="https://github.com/rtljet/rtljet/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rtljet/rtljet/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/rtljet/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue"></a>
  <a href="#platform--scope"><img alt="Platforms" src="https://img.shields.io/badge/platform-linux--x64%20%7C%20win--x64-lightgrey"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green"></a>
</p>

`rtljet` compiles Python testbenches (`Bench`, `@kernel`, `@bfm`, `@sequencer`, `RefModel`) and unmodified Verilog / SystemVerilog IP into a single fused NVPTX64 GPU kernel—while sharing a bit-exact Verilator CPU backend (`backend="cpu"`) for local waveform debugging.

## Highlights

- **Python-native verification (`rtljet.verify`)**: Static Python DSL with fixed-width types (`u1`..`u64`, `i8`..`i64`), `State` / `Array`, C99/LLVM `RefModel`, reactive `@bfm` slaves, stackless `@sequencer` coroutines, assertions, coverage, anti-vacuity reports, and `rtljet.stdlib` protocol BFMs (**APB3/4**, **AXI4-Lite**, **AXI4-Stream**, **SRAM**, **FIFO Scoreboard**).
- **Zero Python dependencies & managed EDA toolchain**: `dependencies = []` (pure Python + `ctypes` CUDA Driver API); `rtljet toolchain install` provisions SHA-256-verified Yosys (`read_slang`), Verilator, LLVM 21 (+ MSYS2 UCRT64 on Windows) in user space without admin rights or `PATH` edits.
- **Deterministic debug & triage (`rtljet.repro`)**: 0-Diff GPU-vs-Verilator parity, `.tape` v2 pin captures, VCD/FST waveform replay (`repro`), cross-RTL differential checking (`diff`), and Delta Debugging minimization (`minimize`).
- **Declarative plugin architecture (`rtljet.plugins`)**: Extend compilation and result pipelines via `RTLJetPlugin` / `entry_points` / `rtljet.toml`, backed by reusable `Bench.compile()` handles, read-only `runtime_params`, and `record_metric` counters.

## Quick Start

### 1. Install

```bash
pip install rtljet
rtljet toolchain install
rtljet info
```

### 2. Run a 3-Line GPU vs Verilator Benchmark

```bash
rtljet init viterbi_demo -e viterbi
cd viterbi_demo
rtljet benchmark
```

`rtljet benchmark` verifies **0-Diff bit-exact parity** against Verilator first, separates compile from simulation time, and reports side-by-side CPU & GPU throughput:

| Benchmark (0-Diff) | `Verilator + cocotb` (1T) | `RTLJet CPU` (12T) | `RTLJet GPU` (RTX 4060 Ti) |
| :--- | ---: | ---: | ---: |
| **`viterbi`** *(K=4 FEC, 65k inst)* | `58.0 kcyc/s` | `21.76 Mcyc/s` *(375×)* | **`16.26 Gcyc/s`** *(280,276× / 747× vs 12T)* |
| **`dma-ctrl`** *(APB3+SRAM, 16k inst)* | `28.8 kcyc/s` | `43.71 Mcyc/s` *(1,518×)* | **`4.99 Gcyc/s`** *(173,264× / 114× vs 12T)* |

*Measured on Ryzen 5 2600X (6C/12T) + RTX 4060 Ti 16 GB, Verilator 5.032, `cocotb` 2.1.0 (pure simulation time; reproduce via `rtljet benchmark` or `python benchmarks/cocotb_vs_rtljet.py`).*

### 3. Explore Templates, Profiles & RTL Inspection

```bash
rtljet init --list                                             # built-in examples (viterbi, cipher, dma-ctrl) & templates
rtljet run --profile cpu                                       # local Verilator CPU + VCD waveform (no GPU needed)
rtljet run --profile gpu                                       # full-scale GPU verification from rtljet.toml
rtljet inspect -F rtl/design.f --top dut_top --frontend slang  # pre-check clocks, resets & simulatability
```

## Python API (`rtljet.verify`)

Write once, run bit-exact on Verilator CPU (`backend="cpu"`, `waveform="trace.vcd"`) or scale to tens of thousands of parallel GPU instances:

```python
from rtljet.verify import Bench, RandomWords, State, kernel, u1, u64


class CrcState(State):
    acc: u64 = 0


@kernel
def crc64_ref(st: CrcState, data: u64, last: u1) -> u64:
    nxt = ((st.acc << 1) | (st.acc >> 63)) ^ data ^ 0x9E3779B97F4A7C15
    st.acc = u64(0) if last else nxt
    return nxt


tb = Bench(filelists_rel=["rtl/crc64_ip.f"], top="crc64_stream", frontend="slang", random_init=True)
words = tb.seq("words", RandomWords(count=16, width=64, last_index=15))
tb.drive_stream(words, port="in_data", valid="in_valid", ready="in_ready", sideband={"in_last": "last"}, bubble_prob=0.2)
tb.drive_ready("out_ready", prob=0.7)
tb.compare(
    crc64_ref,
    step_on="in_valid && in_ready",
    inputs={"data": "in_data", "last": "in_last"},
    outputs="out_crc",
    emit_on="in_valid && in_ready && in_last",
    when="out_valid && out_ready",
    align="ordered",
    min_latency=1,
    max_latency=32,
    depth=4,
)
tb.assert_always("stall_hold", "(prev(in_valid) && !prev(in_ready)) -> (in_valid && in_data == prev(in_data))")

res = tb.run(instances=65536, frames=16, seed=2026)
if not res.passed:
    res.first_fail.repro("fail_crc64.vcd", extra_cycles=16)
```

## Platform & Scope

- **Platforms**: Linux x64 and Windows x64 (native `cmd` / PowerShell, no WSL or admin privileges).
- **NVIDIA GPUs**: Maxwell (`sm_50`) through Blackwell (`sm_121`), with automatic PTX fallback; no-GPU hosts use `backend="cpu"` (`rtljet run --profile cpu`).
- **RTL Scope**: Single-clock, 2-state (`0`/`1`), cycle-accurate synchronous Verilog & SystemVerilog-2012/2017 (`frontend="slang"`, `-f`/`-F` filelists, explicit `clock_aliases` / `reset_aliases`). Multi-clock async CDC, latches, 4-state `X`/`Z` propagation, and `#delay` timing are rejected fail-fast at compile time.

## Specifications & Development

- **[Stability & Compatibility Contract](docs/stability-contract.md)** — Tiered compatibility guarantees for CLI, `rtljet.toml`, Python APIs, `rtljet.plugins`, Actor C-ABI, and `.tape v2` (enforced in CI).
- **[RTLJet Verify Language & Semantics Spec](docs/verify-spec.md)** — Authoritative specification of types, `@kernel`/`@bfm`/`@sequencer` syntax, expression DSL, Moore semantics, and `RTLJ_*` diagnostic codes.

```bash
pip install -e ".[dev]"
ruff check src tests benchmarks
pytest -q
```

## License

Apache-2.0. See [LICENSE](LICENSE).
