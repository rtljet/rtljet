# Changelog

All notable changes to `rtljet` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-02

### Added
- **Filelist Library Directory Search (`-y` / `+libext+`)**: Added library search directory and extension support (`lib_dirs`, `lib_exts`, `-y <dir>`, `+libext+.v+.sv`) across `Bench`, `compile`, `inspect_design`, `rtljet.toml`, and CLI with 3-way parity across native Yosys, `read_slang`, and Verilator, plus full dependency tracking and `.tape v2` relocation support.
- **Top-Level Scalar Parameter Overrides (`-G KEY=VAL` / `params=`)**: Added scalar parameter override support (`params`, `-G KEY=VAL`, `[project.params]`) mirrored across native Yosys (`chparam -set`, including negative integers), `read_slang -G` (with AST validation for unknown or non-scalar parameters), and Verilator (`-GKEY=VAL`), with full cache-key, manifest, and `.tape v2` repro isolation.
- **Source Line Coverage (GPU `word` + CPU Verilator)**: Added `enable_line_coverage=True` on `Bench` using Yosys `src`-attributed surviving-cell bitmap instrumentation on GPU (`word`) and multi-instance Verilator `--coverage-line` merging on CPU (`backend="cpu"`), surfacing `LineCoverageReport` on `BenchResult`.
- **Built-in CI Export Plugin (JUnit XML & Cobertura XML)**: Added zero-dependency `CiExportPlugin` (`rtljet.ci_plugin`, registered as `ci` under `rtljet.plugins`) exporting native JUnit XML (with `--strict-vacuity` to fail CI on vacuous or never-enabled assertions) and Cobertura line-coverage XML via `rtljet run --junit-xml ... --cobertura-xml ...`.
- **Asynchronous-Read `$mem_v2` Support**: Decoupled asynchronous combinational `$mem_v2` reads (`RD_CLK_ENABLE == 0`) from posedge writes in netlist topology sorting and `word` lowering across both SMEM and GMEM-spilled arrays, unblocking real-world FPGA register files, `prim_ram_1p`, and distributed FIFOs (`wb2axip` `axidma`) with GPU vs Verilator 0-Diff parity.
- **Writable Non-Zero `INIT` `$mem_v2` & `$readmem*` M2 Provenance**: Added read-only device initialization template broadcast for writable preloaded RAMs (both SMEM and GMEM-spilled, deterministic across repeated `CompiledBench` runs and multi-wave L2 chunking), plus full `$readmemh`/`$readmemb` dependency discovery and M2 tamper checking (unlocking preloaded firmware SoCs such as `serv/servant`).
- **4-Path Compiler Differential Fuzzer**: Added deterministic random synchronous netlist differential fuzzing across `bitsliced`, `word`, `warp-kway`, and `cpu` vs Verilator covering mixed-width arithmetic, DFF packing/reset/init, and `$mem_v2` semantics.
- **Rational & Integer Multi-Clock Functional Simulation**: Added `clocks={"clk_a": 2, "clk_b": 3}` / `--clock-div PORT=DIV[:PHASE]` / `[project.clocks]` across `compile`, `Bench`, `inspect`, `word` GPU, `cpu` Verilator, `.tape v2`, `diff`, and `minimize` (gating DFFs and synchronous `$mem_v2` ports per domain while preserving immediate asynchronous reset override), unlocking divided-clock designs and dual-clock async FIFOs (`wb2axip` `afifo`) with GPU vs Verilator 0-Diff parity.

### Fixed
- **Verilator Warning Flag Probing**: Replaced version-number checks for `-Wno-USEBEFOREDECL` with a cached per-binary probe so all Verilator 4.x/5.x versions (including Verilator 5.054 on Windows) work cleanly without unknown-warning errors.
- **Full-Project Multi-Review Hardening**: Fixed `@sequencer` `for` loop variable binding on body entry, `rtljet diff`/`minimize` active-low reset priming, `-y`/`+libext+` forwarding, and CPU `effective_active_cycles` windowing, `RTLJET_NO_CACHE=1` CPU `CompiledBench` executable persistence, `rtljet.toml` zero-value preservation (`seed=0`, `reset_cycles=0`), `mid_reset_prob > 0` consistency across stateful/queued compares and resetless raw compiles, three-frontend implicit narrowing parity, initial `$print` witness bounds, CLI `diff --json`/`minimize --json` contract keys, lazy plugin entry-point loading, `sys.modules` project isolation, and bare PTX/CUBIN fixed-SMEM launch guards.

## [0.1.5] - 2027-01-02

### Added
- **Compact Narrow-RAM Sizing & Coalesced Global Memory Fallback**: `$mem_v2` arrays now store `WIDTH <= 8` as `i8`, `WIDTH <= 16` as `i16`, and `WIDTH <= 32` as `i32`, keeping arrays within the 48 KiB static CUDA SMEM budget in shared memory with zero regression while automatically spilling larger memories to a block-tiled, coalesced SoA global memory scratch buffer (`CudaScratchPool` + VRAM budget guard + deterministic zero-init across repeated runs and `.tape v2` repro). Unlocks large open-source IP such as `openwifi` `dot11_tx` / `ifftmain` / `axi_fifo_bram` and `serv_rf_top` on GPU with Verilator 0-Diff parity.
- **L2-Aware Auto Wave Chunking & GMEM Enable-Gated Short-Circuit**: Automatically partitions spilled-GMEM GPU launches in `run_batch` and `Bench.run` into balanced L2-resident waves to prevent L2 cache thrashing at high instance counts, and short-circuits dead global memory loads when `RD_EN == 0`, `RD_SRST == 1`, or out-of-bounds.
- **CPU Backend Streaming & Ordered Alignment**: Added `backend="cpu"` (Verilator) support for `tb.drive_stream()` (`StreamDriverIR`) and `tb.compare(..., align="ordered")` with bit-exact GPU/CPU 0-Diff parity, enabling `examples/02_crc64_stream` and streaming testbenches to run end-to-end without a GPU.
- **Small-Array Selective `memory_map`**: Selectively lowers tiny (`<= 1024 bit`, zero/x-init) multi-write-port, wide (`>32b`), or async-read `$mem_v2` register arrays to DFFs in `word` mode, immediately unblocking real-world IP caches and crossbars (`ibex_rf_fpga`, `ibex_icache`, `wb2axip/axilxbar`, `wb2axip/wbm2axisp`).

### Fixed
- **`rtljet inspect` & `frontend="auto"` Polish**: Stopped flagging legal internal synchronous `SRST` / `$mem_v2 RD_SRST` nets as internal-reset errors, added vacuous 0-cell netlist warnings, emitted structured JSON error payloads on `rtljet inspect --json` synthesis failures, surfaced `estimated_gmem_mem_bytes_per_inst`, and broadened `frontend="auto"` fallback to retry `read_slang` on native Yosys `$readmemh`/`$readmemb` default-parameter open failures.
- **Verilator 5.x Compatibility**: Automatically pass `-Wno-USEBEFOREDECL` on Verilator 5.x so unmodified Verilog-2001 designs (such as `openwifi/dot11_tx.v`) run cleanly in Verilator CPU 0-Diff and `.vcd` witness replay.

## [0.1.4] - 2027-01-01

### Added
- **Reusable `@comb` Combinational Helper Decorator (`verify/kernel.py`, `actor.py`, `sequencer.py`)**: Added `@comb` for pure stateless 0-cycle helper functions (supporting nested `@comb` calls with recursion/depth guards and module-qualified lookups), callable across `@ref_model`, `@bfm` (`drive` and `step`), `@sequencer`, and `@seq_task` with bit-exact GPU/CPU 0-Diff parity.
- **Expanded Top-Level Exports (`rtljet.__all__`: 39 → 40)**: Exported `comb` directly from top-level `rtljet`.

### Changed
- **Finalized 5-Decorator Hardware Naming (`@kernel` → `@ref_model`, `@seq_helper` → `@seq_task`)**: Standardized the complete 5-decorator verification family (`@ref_model`, `@bfm`, `@sequencer` for top-level roles; `@comb` and `@seq_task` for reusable building blocks) across code, stdlib, templates, examples, and documentation, and unified "golden model" terminology to "reference model".

## [0.1.3] - 2027-01-01

### Added
- **Smart Default `frontend="auto"` (`yosys.py`, `inspect.py`, `nvptx.py`, `bench.py`, `cli.py`, `project.py`)**: Enabled `frontend="auto"` as the default across `Bench`, `compile`, `inspect_design`, `rtljet.toml`, and `rtljet inspect/compile --frontend`. Plain `.v` and basic `.sv` files stay on zero-overhead native Yosys, while SystemVerilog-2012/2017 constructs (`package`, `import`, `interface`, `modport`, `typedef struct/enum/union`, `struct packed`, `unique/priority case`) or native Yosys syntax failures automatically route to `read_slang` when available.
- **Expanded Top-Level Exports (`rtljet.__all__`: 35 → 39)**: Added `InputConstraint`, `RandomBits`, `RandomWords`, and `record_metric` to top-level `rtljet` so testbenches can import common verification primitives from `rtljet` directly.

### Changed
- **Examples & Documentation (`README.md`, `examples/02_crc64_stream`)**: Added graceful no-GPU `inspect_design` fallback and clear documentation for `examples/02_crc64_stream`, removed the paused `/zh/` link from `README.md`, tightened prose, and unified introductory `Bench.run()` examples on `cycles=512`.

## [0.1.2] - 2027-01-01

### Fixed
- **Resumable Toolchain Downloads (`toolchain.py`)**: Enforced strict `Content-Length` truncation detection in `_download_http_to()` with automatic HTTP `Range` (`206 Partial Content`) / `If-Range` resume and retry backoff (up to 4 retries) before falling back to secondary mirrors. Eliminates false `RTLJ_TOOLCHAIN_CHECKSUM_MISMATCH` failures when a mid-stream network/CDN disconnect truncates the archive transfer, while continuing to fail fast on disallowed redirect schemes.

### Changed
- **Documentation (`README.md`)**: Expanded `@kernel` explanation and step-by-step inline comments on the Python `Bench` verification example.

## [0.1.1] - 2027-01-01

### Added
- Added real-time `stderr` progress reporting to `rtljet benchmark` (both built-in suite mode and single-project mode), suppressed automatically when `--json` is passed.

### Fixed
- **Windows Toolchain Activation Resilience (`toolchain.py`)**: Added retry backoff (`_promote_staged_dir`) and a `shutil.copytree` fallback when promoting the staged toolchain directory on Windows encounters transient `[WinError 5]` / `[WinError 32]` locks held by Windows Defender, antivirus scanners, or Search Indexer immediately after staging verification.
- **Symmetric CPU/GPU Benchmark Timing (`cpu_runner.py`, `repro/verilator.py`, `project.py`)**: Instrumented both Verilator C++ harnesses (`Bench` CPU mode and raw-RTL CPU mode) with in-process `std::chrono::steady_clock` timing around the worker simulation loop only (`sim_elapsed_ms`), excluding OS process startup (`CreateProcess` / `fork+exec`), pre-allocation, and result-file I/O so CPU timings match GPU's pure kernel execution timing methodology.

### Changed
- Translated bundled `docs/stability-contract.md` and `docs/verify-spec.md` to English as the primary public specifications (aligned with `https://docs.rtljet.com`).

## [0.1.0] - 2027-01-01

First public release of RTLJet (`v0.1.0`), consolidating the zero-dependency Python verification engine, 3-backend NVPTX64 compiler, same-source Verilator CPU backend, standard protocol library (`rtljet.stdlib`), declarative plugin architecture (`rtljet.plugins`), cross-platform managed toolchain (Linux x64 & Windows x64), and CI-enforced stability contracts.

### Added
- **Zero-Config 2-Line Benchmark Suite (`rtljet benchmark`)**:
  - Running `rtljet benchmark` outside a project directory (or passing `--suite` / `--cases`) now automatically runs the built-in showcase suite (`viterbi`, `dma-ctrl`, `cipher`) with 0-Diff Verilator parity checking, SM-saturated GPU scaling, automatic CPU-only fallback when no CUDA GPU is present, and `schema_version: 1` JSON export (`--json` / `--json-out` / `--tag` / `--repeats`).
  - Automatically provisions the verified user-space EDA + LLVM toolchain on first run when required tools are missing (disable via `--no-auto-install`).
- **Cross-Hardware Benchmark Tooling (`benchmarks/`)**:
  - Added `cipher` (`arx_cipher_pipe`) 3-way `Verilator + cocotb` comparison support to `benchmarks/cocotb_vs_rtljet.py` and `benchmarks/hardware_matrix.py`, with clearer `--with-cocotb` diagnostics when the sibling helper script is missing.

### Changed
- Unified package `Homepage`, `Documentation`, and README documentation links to `https://rtljet.com`, updated Quick Start to the 2-line `pip install rtljet && rtljet benchmark` workflow, refreshed verified benchmark numbers and dark/light 7-GPU overview charts (`GTX 1060` through `RTX 5090` vs 25T `Xeon 8470Q`), and synced `docs/stability-contract.md` with the new `rtljet benchmark` flags.

## [0.1.0b3] - 2027-01-01

### Added
- **Declarative Plugin Architecture & Reusable Compile Handles (`rtljet.plugins`, `rtljet.verify`)**:
  - Added public `rtljet.plugins` submodule (`RTLJetPlugin`, `BasePlugin`, `PluginContext`, `PLUGIN_API_VERSION = 1`, `PLUGIN_ENTRY_POINT_GROUP = "rtljet.plugins"`, `discover_plugins`) supporting deterministic `pre`/`normal`/`post` hook ordering, `importlib.metadata.entry_points` discovery, and `rtljet.toml` declarative configuration (`[project].plugins` and `[plugins.<name>]`), with Fail-Fast CPU netlist-transform guards (`RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED`).
  - Exposed `Bench.compile()` returning spawn-picklable `CompiledBench`, plus `CudaScratchPool` and `InspectBlockedError` (`RTLJ_INSPECT_BLOCKED`) for zero-recompilation parameter sweeps and multi-process batch pipelines.
  - Added read-only per-actor `runtime_params` (`params[idx]` on `@bfm` / `@sequencer` with Known-Bits bounds-check elimination, GPU/CPU 0-Diff, and full `.tape` / `repro` / `minimize` propagation) and non-failing `u64` `record_metric(name, delta=1)` counters (`BenchResult.actor_metrics`), alongside `BenchResult.plugin_outputs` and `BenchResult.runtime_params`.
- **Stability & Verification Contracts (`docs/stability-contract.md`, `docs/verify-spec.md`)**:
  - Published Tier-1 / Tier-2 API, CLI, `rtljet.toml`, diagnostic code, and verification DSL specifications locked by automated contract tests (`test_public_contract.py`, `test_verify_spec_contract.py`).
  - Unified machine-readable `--json` output across CLI subcommands and standardized `rtljet.toml` schema validation.

### Changed
- **Slimmed Top-Level `rtljet.__all__` Surface (Breaking)**:
  - Reduced top-level `rtljet` exports to 35 Tier-1 symbols (`Bench`, `@kernel`, `@bfm`, `@sequencer`, `State`, `Array`, fixed-width types, `compile`, `run`, `inspect_design`, `detect_gpu`, and public submodules); low-level data structures and helpers remain available from their respective submodules (`rtljet.compiler`, `rtljet.frontend`, `rtljet.repro`, `rtljet.runtime`, `rtljet.stdlib`, `rtljet.verify`, `rtljet.plugins`).
- **Unified AST Codegen & GPU Execution Performance**:
  - Consolidated `@kernel`, `@bfm`, and `@sequencer` lowering into shared `_ast_codegen.py` and `_actor_emitter.py` modules with Known-Bits width/bounds analysis and compact split-array context lowering for GPU SROA.
  - Hoisted in-loop actor reset logic and added `stop_on_all_done` warp early exit in GPU `word` kernels.

### Fixed
- Sent a custom `rtljet` `User-Agent` header in HTTP toolchain requests (`_urlopen_http`) to avoid CDN/WAF `403` blocks.
- Fixed Python 3.10 TOML fallback parser (`_parse_toml_fallback`) to handle quoted dotted table keys such as `[plugins."domain.plugin"]`.
- Aligned `LICENSE` with the verbatim official Apache License 2.0 text.

## [0.1.0b2] - 2026-12-31

### Added
- **Project Scaffolding, Showcase Examples & Benchmark (`rtljet init`, `rtljet run`, `rtljet benchmark`)**:
  - Added `rtljet init` (`-l/--list`, `-t/--template`, `-e/--example`) with 7 built-in project templates (`starter`, `blank`, `apb3`, `axi4-lite`, `axis`, `sram`, `raw`), 3 built-in showcase examples (`viterbi` FEC channel, `cipher` ARX pipeline, `dma-ctrl` APB3+SRAM mini-UVM controller with `bug` repro profile), official namespace (`rtljet:<name>` + remote registry), GitHub shorthand (`gh:<owner>/<repo>[@ref][//subdir]`), HTTP(S) archive URLs, and local directories/archives with Zip-slip/Tar-slip sandboxing and optional `--sha256` verification.
  - Added declarative `rtljet.toml` project manifests with runnable profiles (`default`, `gpu`, `cpu`, custom) and `[benchmark]` settings, plus zero-argument `rtljet run` (`--profile`, `--list-profiles`, `--backend`, `--wave`, `--repro-fail`, `--json-out`, keeping `.manifest.json`/`.ptx`/`.cubin` runs 100% backward compatible).
  - Added `rtljet benchmark` (alias `rtljet bench`) to run bit-exact 0-Diff parity verification and separate-compile throughput comparisons across single-process multi-threaded `RTLJet CPU (Verilator+LLVM)` (1T & all-T with `std::thread` dynamic work-stealing and per-worker `VerilatedContext` reuse) and warmed-up `RTLJet GPU` kernels, zero-dependency host CPU detection (`detect_cpu()`) in `rtljet info` / `rtljet benchmark`, plus a standalone 3-way `Verilator+cocotb` comparison script (`benchmarks/cocotb_vs_rtljet.py`).
- **Full Windows + Linux Managed Toolchain (`2026-12-31`)**:
  - Switched default managed toolchain to `rtljet-toolchain 2026-12-31` (`linux-x64` `.tar.xz` and `windows-x64` `.zip`) with pinned SHA-256 digests, Cloudflare R2 CDN primary (`dl.rtljet.com`), and automatic GitHub Releases fallback.
  - Added sandboxed `.zip` extraction, non-privileged Windows `current.txt` atomic pointer activation, PowerShell/CMD `rtljet toolchain env --shell` support, and a pure-ASCII live download/extraction/verification progress bar.
  - Unified tool resolution (`find_tool()`) across `compiler`, `verify`, `repro`, `cli`, and tests so managed `yosys` (built-in `read_slang`), `verilator`, `opt`, `llc`, `llvm-link`, `clang`, `llvm-nm`, `g++`, and `make` work out of the box without editing system `PATH`.
- **Cross-Generation NVIDIA GPU Guardrails & Diagnostics**:
  - Added `sm_50+` minimum architecture validation, automatic forward-compatible PTX fallback when targeting future `sm_XX` GPUs beyond the installed `llc` CPU table, `CU_JIT_ERROR_LOG_BUFFER` capture, actionable `RTLJ_CUDA_UNSUPPORTED_PTX_VERSION` driver upgrade guidance, and live GPU/CUDA driver reporting in `rtljet info`.

### Fixed
- Enforced `-mattr=+ptx60` on pre-Volta (`sm_<70`, Maxwell/Pascal) targets so LLVM 21 `.branchtargets` / `brx.idx` jump tables emit valid PTX 6.0 instead of failing NVIDIA driver JIT with error 218.
- Pinned `PYTHON3` to the active `sys.executable` (with 8.3 short-path fallback) during Windows `verilator --build` to bypass broken Microsoft Store `WindowsApps` aliases (exit code 49).
- Aligned Windows CPU backend Host `.o` compilation with MSYS2 UCRT64 `g++` via `--target=x86_64-w64-mingw32`, exempted Windows drive-letter colons in Makefile depfile / GNU Make path checks, and added `taskkill /F /T` subprocess-tree termination on Windows timeouts.
- Cleaned LLVM `--version` line probing in `rtljet toolchain status` and made the entire test suite cross-platform with zero skips on managed toolchains.

## [0.1.0b1] - 2026-12-31

### Added
- **Compiler & CUDA Runtime (`rtljet.compiler`, `rtljet.runtime`)**:
  - Three NVPTX64 LLVM IR backends (`bitsliced` 32-way `lop3.b32`, `word` with narrow DFF packing & shared-memory `$mem_v2` lowering, and `warp-kway` inter-warp partitioning) with structured GPU IR audit and PTX/CUBIN compilation (`compile_design`, `rtljet.compile`).
  - Zero-dependency `ctypes` CUDA Driver API wrapper (`CudaContext`, `CudaDeviceInfo`, `detect_gpu`) and batch execution engine (`run_batch`, `CompiledSimulation`, `RunResult`, L2-aware `maxrregcount` tuning).
  - Counter-based Philox4x32-10 PRNG stream matrix (`StreamMatrix`) and declarative per-port stimulus constraints (`InputConstraint`: `bias`, `sticky`, `enum`, `const`, `mid_reset_prob`, `random_init`).
- **Python-Native Verification (`rtljet.verify`)**:
  - `Bench` unified frontend with `VerificationIR`, expression assertions, functional coverage & crosses, effectiveness / anti-vacuity reports (`EffectivenessReport`), and deterministic coverage witnesses (`CoverageWitness`).
  - `@kernel` (`State`, `Array`, fixed-width integer types `u1`..`u64` / `i8`..`i64`), C99 / LLVM `RefModel` fusion, `@bfm` reactive actors (`check`, `check_eq`, `debug_log`), and `@sequencer` / `@seq_helper` (`tick`, `await_until`, `stop_on_all_done`).
  - Same-source Verilator CPU backend (`backend="cpu"`) with bit-exact GPU/CPU 0-Diff parity and direct VCD/FST waveform capture.
- **Standard Verification Library (`rtljet.stdlib`)**:
  - GPU/CPU 0-Diff protocol BFMs, `@seq_helper` master coroutines, port-map builders, and protocol checks for **APB3/APB4**, **AXI4-Lite**, **AXI4-Stream**, **Synchronous SRAM**, and passive **FIFO Scoreboard**.
- **Deterministic Replay & Minimization (`rtljet.repro`)**:
  - Single-seed Verilator waveform reproduction & GPU parity verification (`reproduce_seed`, `verify_parity`), `.tape` v2 binary capture/replay (`export_gpu_tape`, `replay_tape_verilator`, `reproduce_from_tape`), cross-RTL differential replay (`diff_tape_rtl`), and Delta Debugging counterexample minimization (`minimize_tape`).
- **CLI**:
  - Added `rtljet compile`, `rtljet run`, `rtljet repro`, `rtljet diff`, and `rtljet minimize` alongside `info`, `inspect`, and `toolchain`.

### Changed
- Upgraded `pyproject.toml` packaging metadata to PEP 639 (`license = "Apache-2.0"`, `license-files = ["LICENSE"]`, `setuptools>=77.0`) and `Development Status :: 4 - Beta`.
- Scoped a per-instance `VerilatedContext` in Verilator C++ harnesses to prevent trace-model registration collisions when capturing non-zero `waveform_instance` waveforms across multi-instance CPU runs.

## [0.1.0a1] - 2026-12-30

### Added
- Initial `0.1.0a1` alpha preview release with Batch 1 foundation (`toolchain`, `frontend` synthesis/filelist/inspection, and CLI `info` / `inspect` / `toolchain`).
- Public package skeleton (`pyproject.toml`, `LICENSE`, `README.md`, CI workflow, and public API contract tests).
