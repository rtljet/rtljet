<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-stacked-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-stacked-light.svg">
    <img alt="RTLJet" src="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-stacked-light.svg" width="150">
  </picture>
</p>

<p align="center">
  <strong>GPU-accelerated batch simulation &amp; Python-native verification for Verilog/SystemVerilog with bit-exact CPU/GPU parity.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/rtljet/"><img alt="PyPI" src="https://img.shields.io/pypi/v/rtljet?include_prereleases"></a>
  <a href="https://docs.rtljet.com"><img alt="Docs" src="https://img.shields.io/badge/docs-docs.rtljet.com-2563EB"></a>
  <a href="https://github.com/rtljet/rtljet/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/rtljet/rtljet/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/rtljet/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue"></a>
  <a href="#platform--scope"><img alt="Platforms" src="https://img.shields.io/badge/platform-linux--x64%20%7C%20win--x64-lightgrey"></a>
  <a href="https://github.com/rtljet/rtljet/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-green"></a>
</p>

`rtljet` compiles Python testbenches (`Bench`, `@kernel`, `@bfm`, `@sequencer`, `RefModel`) and unmodified Verilog / SystemVerilog IP into a single fused NVPTX64 GPU kernel—while sharing a bit-exact Verilator CPU backend (`backend="cpu"`) for local waveform debugging.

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

| Benchmark (`0-Diff`) | `Verilator + cocotb` (1T) | `RTLJet CPU` (`Xeon 8470Q` 25T) | `RTLJet GPU` (`RTX 4060 Ti`) | `RTLJet GPU` (`RTX 5090`) |
| :--- | ---: | ---: | ---: | ---: |
| **`viterbi`** *(word, K=4 FEC)* | `52.6 kcyc/s` | `66.24 Mcyc/s` *(1,259×)* | `17.52 Gcyc/s` *(264×)* | **`96.37 Gcyc/s`** *(1,455×)* |
| **`dma-ctrl`** *(word, APB3+SRAM)* | `26.6 kcyc/s` | `104.84 Mcyc/s` *(3,938×)* | `7.72 Gcyc/s` *(74×)* | **`29.06 Gcyc/s`** *(277×)* |
| **`cipher`** *(bitsliced, 64b ARX)* | `42.1 kcyc/s` | `131.16 Mcyc/s` *(3,116×)* | `34.78 Gcyc/s` *(265×)* | **`111.83 Gcyc/s`** *(853×)* |

*Aggregate batch throughput (pure simulation, compile excluded) on `rtljet 0.1.0b3` (Verilator 5.055): `Xeon Platinum 8470Q` (25T) & `RTX 5090` (`sm_120`, 524k/262k/1M inst); `RTX 4060 Ti` (`sm_89`, 131k/65k/262k inst) & `cocotb 2.1.0` (Ryzen 5 2600X). Also verified on `A100 40GB` (`30.80` / `9.23` / `74.85 Gcyc/s`), `L4` (`23.18` / `10.28` / `35.47 Gcyc/s`), `RTX 3070 Laptop` (`12.58` / `5.61` / `26.93 Gcyc/s`), `T4` (`6.41` / `1.50` / `12.05 Gcyc/s`), and `GTX 1060 6GB` (`3.43` / `0.65` / `10.62 Gcyc/s`). GPU speedups are relative to 25T `Xeon 8470Q`; `RTLJet CPU` speedups are relative to `cocotb`.*

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-summary-grid-linear-dark_1440w.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-summary-grid-linear-light_1440w.png">
    <img alt="RTLJet 7-GPU Cross-Hardware Benchmark Matrix (GTX 1060 to RTX 5090)" src="https://raw.githubusercontent.com/rtljet/rtljet/main/docs/assets/rtljet-summary-grid-linear-light_1440w.png" width="100%">
  </picture>
</p>

> **Backends & fair comparison**: `word` runs 1 full-featured RTL + `@bfm`/`@sequencer` instance per GPU thread; `bitsliced` packs 32 independent 1-bit instances per 32-bit register via `lop3.b32` for pure datapath/crypto cores. `cocotb` and `Verilator` optimize for different architectural trade-offs—`cocotb` offers full dynamic Python + VPI flexibility across simulators (incurring per-cycle VPI/GIL boundary overhead), and `Verilator` excels at general-purpose CPU simulation (RTLJet uses Verilator as its own bit-exact CPU and waveform backend). RTLJet trades dynamic Python, 4-state, and multi-clock generality for static compilation and massive SIMT batch parallelism.

### 2. Scaffold a Project, Run Profiles & Inspect RTL

```bash
rtljet init viterbi_demo -e viterbi                            # scaffold a runnable example (or `rtljet init --list`)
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

## Documentation, Specifications & Development

- **[Documentation Site (docs.rtljet.com)](https://docs.rtljet.com)** — Quick Start, Core Concepts, 7-GPU Benchmarks, Architecture, and `cocotb`/`Verilator` Migration Guides ([简体中文](https://docs.rtljet.com/zh/)).
- **[Stability & Compatibility Contract](https://github.com/rtljet/rtljet/blob/main/docs/stability-contract.md)** — Tiered compatibility guarantees for CLI, `rtljet.toml`, Python APIs, `rtljet.plugins`, Actor C-ABI, and `.tape v2` (enforced in CI).
- **[RTLJet Verify Language & Semantics Spec](https://github.com/rtljet/rtljet/blob/main/docs/verify-spec.md)** — Authoritative specification of types, `@kernel`/`@bfm`/`@sequencer` syntax, expression DSL, Moore semantics, and `RTLJ_*` diagnostic codes.

```bash
pip install -e ".[dev]"
ruff check src tests benchmarks
pytest -q
```

## License

Apache-2.0. See [LICENSE](https://github.com/rtljet/rtljet/blob/main/LICENSE).
