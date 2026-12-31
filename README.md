# RTLJet

**GPU-Accelerated Batch RTL Simulation & Python-Native Parallel Verification Engine**

`rtljet` centers on **`rtljet.verify`**—write verification logic in Python (`Bench`, `@kernel`, `@bfm`, `@sequencer`, `RefModel`) and statically fuse it with unmodified Verilog / SystemVerilog IP into a single GPU kernel, while keeping a same-source Verilator CPU backend (`backend="cpu"`) for local waveform debugging.

## Highlights

- **Zero Python runtime dependencies** (`dependencies = []`): pure Python + `ctypes` CUDA Driver API + LLVM NVPTX64 codegen (`opt` / `llc`) + Yosys / `read_slang` + Verilator.
- **Zero-install cross-platform toolchain (Linux x64 & Windows x64)**: `rtljet toolchain install` provisions a SHA-256-verified, user-space EDA + LLVM (+ Windows MinGW-w64) bundle with CDN primary and GitHub Releases fallback—no admin rights or manual `PATH` edits required.
- **Instant project scaffolding, examples & CPU-vs-GPU benchmark (`rtljet init` / `rtljet run` / `rtljet benchmark`)**: start from built-in project templates (`starter`, `blank`, `apb3`, `axi4-lite`, `axis`, `sram`, `raw`), built-in showcase examples (`viterbi`, `cipher`, `dma-ctrl`), official remote templates (`rtljet:<name>`), or GitHub repos (`gh:<owner>/<repo>[@ref][//subdir]`), then verify or benchmark against Verilator (1-core & all-core) in one command.
- **Python-native verification (`rtljet.verify`)**: `Bench`, `@kernel` (`State`, `Array`), `@bfm`, `@sequencer` / `@seq_helper` (`tick`, `await_until`), C99 / LLVM `RefModel`, assertions, functional coverage, effectiveness / anti-vacuity reports, and deterministic coverage witnesses.
- **Standard protocol library (`rtljet.stdlib`)**: GPU/CPU 0-Diff BFMs, `@seq_helper` master coroutines, and protocol checks for **APB3/APB4**, **AXI4-Lite**, **AXI4-Stream**, **Synchronous SRAM**, and passive **FIFO Scoreboard**.
- **Deterministic replay & minimization (`rtljet.repro`)**: bit-exact GPU vs Verilator parity, `.tape` v2 pin captures, VCD/FST waveform replay, cross-RTL differential replay (`diff_tape_rtl`), and Delta Debugging minimization (`minimize_tape`).
- **CLI workflow**: `rtljet init`, `rtljet info`, `rtljet inspect`, `rtljet compile`, `rtljet run`, `rtljet benchmark`, `rtljet repro`, `rtljet diff`, `rtljet minimize`, and `rtljet toolchain`.

## Quick Start

### 1. Install `rtljet` and Managed EDA Toolchain (Linux & Windows)

```bash
pip install rtljet
rtljet toolchain install
rtljet info
```

`rtljet toolchain install` installs a curated user-space bundle (Yosys with built-in `read_slang`, Verilator, LLVM 21 `opt`/`llc`/`llvm-link`/`clang`/`llvm-nm`, plus MSYS2 UCRT64 `g++`/`make` on Windows) into `~/.cache/rtljet/toolchain` with mandatory SHA-256 verification. `rtljet` automatically resolves managed tools without changing your global `PATH` (or run `eval "$(rtljet toolchain env)"` / `Invoke-Expression (rtljet toolchain env --shell powershell)` if you want them on your shell `PATH`).

### 2. Run a 3-Line GPU vs Verilator Benchmark

```bash
rtljet init viterbi_demo -e viterbi
cd viterbi_demo
rtljet benchmark
```

`rtljet benchmark` checks **0-Diff bit-exact parity** against Verilator first, separates compile time from simulation time, warms up the GPU kernel, and prints a side-by-side table comparing **RTLJet CPU (`Verilator+LLVM`, 1T & all-T)** and **RTLJet GPU**.

Measured on **AMD Ryzen 5 2600X (6C/12T, 3.60 GHz) + NVIDIA RTX 4060 Ti (16 GB)** with Verilator 5.032 and `cocotb 2.1.0` (pure simulation time excluding compile/startup; reproduce locally with `python benchmarks/cocotb_vs_rtljet.py`):

| Benchmark | Engine | Throughput | vs `cocotb` (1T) | vs Native CPU (12T) |
| :--- | :--- | ---: | ---: | ---: |
| **`viterbi`**<br>*(K=4 FEC channel, 0-Diff)* | `Verilator + cocotb` (1T, VPI) | `58.0 kcyc/s` | `1.0x` | — |
| | **`RTLJet CPU`** (`Verilator+LLVM`, 1T) | **`3.08 Mcyc/s`** | **`53.1x`** | `0.14x` |
| | **`RTLJet CPU`** (`Verilator+LLVM`, 12T) | **`21.76 Mcyc/s`** | **`375x`** | `1.0x` |
| | **`RTLJet GPU`** (`word`, 65,536 inst) | **`16.256 Gcyc/s`** | **`280,276x`** | **`747x`** |
| **`dma-ctrl`**<br>*(APB3+SRAM mini-UVM, 0-Diff)* | `Verilator + cocotb` (1T, VPI) | `28.8 kcyc/s` | `1.0x` | — |
| | **`RTLJet CPU`** (`Verilator+LLVM`, 1T) | **`8.31 Mcyc/s`** | **`288.5x`** | `0.19x` |
| | **`RTLJet CPU`** (`Verilator+LLVM`, 12T) | **`43.71 Mcyc/s`** | **`1,518x`** | `1.0x` |
| | **`RTLJet GPU`** (`word`, 16,384 inst) | **`4.990 Gcyc/s`** | **`173,264x`** | **`114x`** |

Explore more built-in showcase examples and project templates:

```bash
rtljet init --list

# Built-in showcase examples
rtljet init cipher_demo -e cipher            # 64-bit ARX cipher (bitsliced lop3.b32 vs word)
rtljet init dma_demo -e dma-ctrl             # APB3 + SRAM DMA mini-UVM (@sequencer/@bfm)
cd dma_demo && rtljet run -p bug --repro-fail build/bug.vcd   # catch stall bug & dump VCD

# Project scaffolding templates (ready for your own RTL)
rtljet init my_proj                          # default starter (@bfm + @kernel + coverage)
rtljet init my_apb -t apb3                   # APB3/APB4 stdlib starter
rtljet init my_axil -t rtljet:axi4-lite      # official namespace (built-in or remote)
rtljet init my_gh -t gh:owner/repo@v1//sub   # GitHub repository template
```

In any initialized project, run profiles from `rtljet.toml` directly:

```bash
rtljet run                  # default profile (auto GPU, or Verilator CPU if no GPU)
rtljet run --profile cpu    # Verilator CPU + build/cpu/wave.vcd
rtljet run --profile gpu    # full-scale GPU verification
```

### 3. Pre-Check Existing RTL & Filelists

Before writing or scaling a testbench, inspect port topology, clock/reset polarity, and simulatability:

```bash
rtljet inspect -F rtl/design.f --top dut_top --frontend slang
```

### 4. Python API: `rtljet.verify` (`Bench`)

`rtljet.verify` is the main workflow for engineers coming from `cocotb`, `Verilator`, or `UVM`—avoiding per-cycle VPI callback overhead while keeping CPU/GPU 0-Diff parity:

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

### 5. Platform & GPU Support

- **Operating systems**: Linux x64 and Windows x64 (native `cmd` / PowerShell, no WSL or admin privileges required).
- **NVIDIA GPUs**: Maxwell (`sm_50`) through Blackwell (`sm_121`) are supported out of the box (including automatic PTX 6.0 handling on Maxwell/Pascal and forward-compatible PTX fallback for future SM generations). Run `rtljet info` to check your detected GPU and CUDA driver version.
- **No-GPU workflow**: Use `backend="cpu"` (or `rtljet run --profile cpu`) for bit-exact Verilator simulation and VCD/FST waveform capture on any CPU machine.

### 6. Standard Protocols & Local Bring-Up

- **Stimulus & reactive slaves**: `@sequencer` / `@seq_helper` (`tick`, `await_until`) and `@bfm` (`State`, `Array`) replace ad-hoc VPI coroutines and rigid UVM drivers.
- **Standard protocols**: `rtljet.stdlib` (`axi4_lite`, `apb3`, `axi4_stream`, `sram`, `scoreboard`) accelerates common bus/handshake bring-up.
- **Local debug & triage**: Use `backend="cpu"` (Verilator) with `waveform="trace.vcd"` for no-GPU bring-up, then scale on GPU and export `.tape` captures for waveform replay (`repro`), differential RTL checking (`diff`), and counterexample shrinking (`minimize`).

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q -m "not full"
```

Run the heavy end-to-end suite explicitly when GPU/Verilator fixtures are available:

```bash
pytest -q -m full
```

## License

Apache-2.0. See [LICENSE](LICENSE).
