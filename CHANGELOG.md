# Changelog

All notable changes to `rtljet` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
