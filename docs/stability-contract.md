# RTLJet Stability & Compatibility Contract

> **Applies to**: RTLJet `0.1.0+` (enforced by automated CI contract gates since `0.1.0b2`)  
> **Document Role**: Authoritative, CI-enforced compatibility contract. For a 1-page summary see the Contract Cheatsheet; for daily CLI/Python signatures see the CLI & Python API Reference.  
> **Scope**: Authoritative public compatibility contract covering **CLI commands, flags, and JSON outputs**, **`rtljet.toml` and `tb/bench.py` project entrypoints**, **Python public APIs**, **`rtljet.plugins`**, **`rtljet.verify` language semantics & bare-metal Actor C-ABI**, **`.tape v2` capture format**, and the **package-wide `RTLJ_*` diagnostic code namespace**.  
> **Language Spec**: Exact types, EBNF grammar, four-frontend capability matrix, and verification error codes are defined in [RTLJet Verify Language & Semantics Spec](./verify-spec.md).

---

## 1. SemVer Policy & Compatibility Tiers

During `0.x` evolution, RTLJet divides public interfaces into three stability tiers. All **Tier 1** surfaces are locked by automated CI contract tests (`tests/test_public_contract.py`, `tests/test_verify_spec_contract.py`):

| Tier | Covered Surfaces | Guarantee | Evolution Discipline |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Strong Compatibility)** | Public CLI commands/flags/JSON top-level keys/exit codes, `rtljet.toml` & `tb/bench.py` entrypoints, 40 top-level `rtljet` symbols, `rtljet.plugins` high-level hooks & discovery, core `rtljet.verify` / `rtljet.stdlib` / `rtljet.repro` / `rtljet.toolchain` APIs, `verify-spec.md` semantics & 3-entry Actor C-ABI, `.tape v2` format, registered `RTLJ_*` prefixes | Backward-compatible across minor releases (`0.x` → `0.y`); no silent removal, rename, or observable semantic drift | Functions add keyword-only parameters with defaults; CLI adds new flags/aliases only; optimizations preserve observable semantics |
| **Tier 2 (Submodule / Advanced)** | Advanced submodule APIs & data structures (`rtljet.project`, `rtljet.compiler.compile_design`, `rtljet.runtime.run_batch`, `rtljet.plugins` `transform_netlist` / `transform_vir` and future `SimulationBackend` SPI, `VerificationIR`, `ActorMeta`, `CompileArtifacts`, `EmitResult`) | Core fields and signatures remain stable; breaking changes receive at least 1 minor-version deprecation notice | Additive read-only properties or optional metadata fields allowed |
| **Private (`_*`)** | Any module, class, function, parameter starting with `_`, or internal GPU optimization variants (`_ast_codegen.py`, `_actor_emitter.py`, internal GPU split-array ABI) | No compatibility guarantee | May be refactored freely without affecting Tier 1/2 |

---

## 2. CLI Commands, Uniform Flags & JSON Output Contract

### 2.1 Top-Level Commands & Subcommands

| Command | Alias / Subcommands | Responsibility | Stable Core Flags |
| :--- | :--- | :--- | :--- |
| `rtljet --version` | — | Print version (`rtljet <version>`) | — |
| `rtljet init` | — | Scaffold project template or showcase example | `-t/--template`, `-e/--example`, `-l/--list`, `--name`, `--subdir`, `--registry`, `--sha256`, `--force`, `--json` |
| `rtljet info` | — | Probe local toolchain, host CPU & NVIDIA GPU | `--json` |
| `rtljet inspect` | — | Pure host pre-compile simulatability audit | `--top` (compat `-top`), `-f/--filelist`, `-F/--filelist-rel`, `--frontend`, `--no-synthesis-define`, `--ignore-assertions`, `-I`, `-D`, `--clock`, `--clock-alias`, `--reset`, `--reset-alias`, `--reset-active-low`, `--reset-active-high`, `--block-size`, `--json` |
| `rtljet compile` | — | Compile RTL / Yosys JSON to NVPTX64 PTX/CUBIN | `--top` (compat `-top`), `-f`, `-F`, `--frontend`, `--no-synthesis-define`, `--ignore-assertions`, `--mode`, `--arch`, `-o/--out-dir` (compat `--out`), `--clock`, `--clock-alias`, `--reset`, `--reset-alias`, `--reset-active-low`, `--reset-active-high`, `--reset-cycles`, `--kway`, `--block-size`, `--cubin`, `--random-init`, `--mid-reset-prob`, `--input-constraints`, `--json` |
| `rtljet run` | — | Run a `rtljet.toml` project or compiled kernel | `-p/--profile`, `--list-profiles`, `--backend`, `-n/--instances`, `-c/--cycles`, `--seed`, `--mode`, `--arch`, `--block-size`, `--max-regs`, `--device`, `--warmup`, `--fast-compile`, `--wave/--waveform`, `--repro-fail`, `-o/--out-dir`, `--json`, `--json-out` |
| `rtljet benchmark` | `bench` | 0-Diff check + CPU (1T & all-core) vs GPU benchmark (auto-runs built-in suite when no `rtljet.toml` is present) | `-p/--profile`, `--suite`, `--cases`, `--tag`, `--repeats`, `--no-auto-install`, `--gpu-instances`, `--cpu-instances`, `-c/--cycles`, `--seed`, `--cpu-threads`, `--mode`, `--arch`, `--block-size`, `--max-regs`, `--device`, `--parity-instances`, `--parity-cycles`, `--skip-parity`, `--cpu-only`, `-o/--out-dir`, `--json`, `--json-out` |
| `rtljet repro` | — | Single-instance Verilator waveform or GPU/CPU 0-Diff parity | `--instance`, `--seed`, `-c/--cycles`, `--wave/--waveform/--fst`, `--verify-parity`, `-n/--instances`, `--sources`, `-I`, `-f`, `-F`, `--no-gpu-check`, `--device`, `--json` |
| `rtljet diff` | — | Cross-RTL differential replay on a `.tape v2` | `--gold-sources`, `--gold-include-dir`, `--gold-filelist`, `--gold-filelist-rel`, `--gate-sources`, `--gate-include-dir`, `--gate-filelist`, `--gate-filelist-rel`, `--check-reset-cycles`, `--ports`, `--json` |
| `rtljet minimize` | — | Delta Debugging minimization of a failing `.tape v2` | `-o/--out`, `--gold`, `--gate`, `--gold-*`, `--gate-*`, `--assert-manifest`, `--sources`, `--assert-match`, `--target-port`, `--no-minimize-cycles`, `--no-minimize-ports`, `--minimize-bits`, `--skip-ports`, `--json` |
| `rtljet toolchain` | `install`, `status`, `env` | Manage user-space EDA + LLVM toolchain | `install`: `--version`, `--registry`, `--mirror`, `--from-archive`, `--sha256`, `--allow-unverified`, `--force`, `--json`<br>`status`: `--json`<br>`env`: `--shell {sh,fish,powershell,cmd}` |

### 2.2 Global CLI Conventions & Exit Codes

* **Uniform output directory flag**: All directory-output commands (`compile`, `run`, `benchmark`) accept **`-o` / `--out-dir`** (`compile` retains `--out` alias; `minimize -o/--out` targets a single `.tape` file).
* **Uniform waveform flag**: `run` and `repro` accept **`--wave` / `--waveform`** (`repro` retains `--fst` alias).
* **Uniform JSON output**:
  * **`--json`**: All 9 non-`toolchain` top-level commands plus `toolchain install` and `toolchain status` emit structured JSON to `stdout` and suppress human tables.
  * **`--json-out <path>`**: Writes structured JSON reports to file (`run`, `benchmark`), composable with human output or `--json`.
* **Standard exit codes**:
  * `0`: Success / verification passed / 0-Diff match;
  * `1`: Invalid arguments, config error, verification failure, or diff mismatch;
  * `2`: `rtljet inspect` determined the RTL is not simulatable (fail-closed pre-check).

### 2.3 `--json` Top-Level Key Contract (Additive-Only)

| Command | Stable Top-Level JSON Keys |
| :--- | :--- |
| `rtljet info --json` | `version`, `tools`, `cpu`, `gpu`, `cuda_driver_version`, `cuda_error` |
| `rtljet init --json` | Project init: `project_name`, `project_dir`, `template`, `source`, `files_created`, `profiles`, `default_profile`<br>`--list --json`: `default_template`, `templates`, `examples` |
| `rtljet inspect --json` | `module`, `simulatable`, `recommended_mode`, `frontend_used`, `warnings`, `hints`, `clocks`, `clock_aliases`, `reset_aliases` |
| `rtljet compile --json` | `top`, `mode`, `arch`, `kernel_name`, `ptx`, `cubin`, `manifest`, `stats` |
| `rtljet run --json` | Project mode: `project`, `profile`, `backend`, `module`, `mode`, `passed`, `failed_instances`, `total_instances`, `total_cycles`, `seed`, `elapsed_ms`, `gcycles_per_sec`, `coverage`, `waveform`, `repro_waveform`<br>`--list-profiles --json`: `project`, `config_path`, `default_profile`, `profiles` |
| `rtljet benchmark --json` | Project mode: `project_name`, `profile_name`, `module`, `kind`, `seed`, `parity_checked`, `parity_passed`, `gpu_compile_s`, `cpu_compile_s`, `cpu_1t`, `cpu_mt`, `gpu`, `speedup_vs_cpu_1t`, `speedup_vs_cpu_mt`<br>Suite mode: `schema_version`, `suite`, `tag`, `rtljet_version`, `cpu`, `gpu`, `cases` |
| `rtljet repro --json` | Single instance: `command` (`"repro"`), `module`, `mode`, `instance_id`, `seed`, `cycles`, `verilator_sig`, `gpu_sig`, `parity_ok`, `waveform`, `rtl_provenance_verified`<br>`--verify-parity`: `command` (`"verify_parity"`), `module`, `mode`, `passed`, `checked_instances`, `cycles`, `seed`, `mismatches`, `rtl_provenance_verified` |
| `rtljet diff --json` | `equivalent`, `first_mismatch_cycle`, `mismatched_ports`, `checked_cycles`, `ports_compared` |
| `rtljet minimize --json` | `out_tape`, `original_cycles`, `minimized_cycles`, `original_active_ports`, `minimized_active_ports`, `predicate_calls` |
| `rtljet toolchain status --json` | `toolchain_root`, `active_version`, `tools`, `hints` |

---

## 3. `rtljet.toml` & `tb/bench.py` Project Entry Contract

### 3.1 `rtljet.toml` Schema (`schema_version = 1`)

`load_project_config()` enforces a **strict key whitelist** (unknown keys fail fast with `RTLJ_PROJECT_CONFIG_INVALID` and typo suggestions):

* **Top-level allowed keys**: `schema_version` (optional, currently `1` only), `project` (required), `profiles`, `benchmark`, `plugins`.
* **`[project]` allowed keys**: `schema_version`, `name`, `entry`, `default_profile`, `top`, `sources`, `filelists`, `filelists_rel`, `include_dirs`, `lib_dirs`, `lib_exts`, `defines`, `params`, `frontend` (`auto` | `yosys` | `slang`), `mode` (`auto` | `bitsliced` | `word` | `warp-kway`), `reset_cycles`, `clocks` (rational/integer multi-clock `{port: div | [div, phase]}` for functional simulation on `word`/`cpu`; does not replace static/formal physical CDC metastability sign-off), `plugins` (`Bench` projects only; raw-RTL projects declaring `plugins` fail with `RTLJ_PROJECT_CONFIG_INVALID`). At least one of `entry` or `top` is required.
* **`[plugins.<name>]`**: Only plugin names listed in `[project].plugins` are permitted; their table is passed as `config` to `create_plugin(config)`.
* **`[profiles.<name>]` allowed keys**: `backend` (`auto` | `gpu` | `cpu`), `instances`, `cpu_instances`, `cycles`, `frames`, `seed`, `mode`, `arch`, `kway`, `block_size`, `max_registers`, `device_id`, `warmup`, `fast_compile`, `waveform`, `waveform_instance`, `out_dir`, `params` (user-defined custom parameters read via `profile.params`).
* **`[benchmark]` allowed keys**: `gpu_instances`, `cpu_instances`, `cycles`, `parity_instances`, `parity_cycles`, `seed`.

### 3.2 `tb/bench.py` Entry Resolution & `rtljet.project` (Tier 2)

1. Callable `build_bench(profile) -> Bench` (passed active `ProjectProfile`);
2. Zero-arg callable `build_bench() -> Bench`;
3. Module-level `bench: Bench` attribute (otherwise `RTLJ_PROJECT_ENTRY_INVALID`).

Programmatic helpers (`rtljet.project.load_project_config`, `run_project`, `benchmark_project`, `benchmark_suite`, `init_project`, `ProjectProfile`, `ProjectConfig`, `ProjectError`) are **Tier 2**.

---

## 4. Python Public API Contract

All Tier 1 functions follow **keyword-only (`*`) additive evolution**.

### 4.1 Slim Top-Level `rtljet` Export Surface (40 Symbols, Tier 1)

* **Version & submodules (8)**: `__version__`, `compiler`, `frontend`, `repro`, `runtime`, `stdlib`, `toolchain`, `verify`
* **Core top-level functions (4)**: `compile`, `run`, `inspect_design`, `detect_gpu`
* **Core Verify DSL, streams & models (28)**:
  * Containers & specs: `Bench`, `State`, `Array`, `RefModel`, `ActorModel`, `InputConstraint`, `RandomWords`, `RandomBits`
  * Decorators & primitives: `ref_model`, `bfm`, `sequencer`, `comb`, `seq_task`, `tick`, `await_until`, `check`, `check_eq`, `debug_log`, `record_metric`
  * Fixed-width scalar types: `u1`, `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`

### 4.2 Core Signatures (Tier 1)

* `rtljet.compile(sources=(), *, top=None, out_dir=..., mode="auto", arch="auto", include_dirs=(), defines=(), lib_dirs=(), lib_exts=(), params=None, filelists=(), filelists_rel=(), ordered_filelists=(), frontend="auto", synthesis_define=True, ignore_assertions=False, clock_port=None, clocks=None, clock_aliases=None, reset_port=None, reset_aliases=None, reset_active_low=None, reset_cycles=2, kway=None, block_size=None, emit_cubin=False, input_constraints=None, mid_reset_prob=0.0, random_init=False) -> CompiledSimulation`
* `rtljet.run(target, *, instances=65536, cycles=1000, seed=1, mode=None, kernel_name=None, block_size=None, max_registers="auto", device_id=0, warmup=False) -> RunResult`
* `rtljet.inspect_design(...) -> InspectReport`
* `rtljet.detect_gpu(device_id=0) -> CudaDeviceInfo | None`

### 4.3 Verification Frontend (`rtljet.verify`)

* **`Bench`**:
  * `Bench(*, sources=(), top, mode="auto", clock_port=None, clocks=None, clock_aliases=None, reset_port=None, reset_aliases=None, reset_active_low=None, reset_cycles=2, block_size=128, include_dirs=(), defines=(), lib_dirs=(), lib_exts=(), params=None, filelists=(), filelists_rel=(), ordered_filelists=(), frontend="auto", synthesis_define=True, ignore_assertions=False, input_constraints=None, mid_reset_prob=0.0, random_init=False, stop_on_all_done=False, default_undriven="random", enable_line_coverage=False, plugins=())` (Tier 2 tuning knobs: `opt5a: bool = True`, `smem_dff_slots: int | None = None`; `clocks` supports rational/integer multi-clock functional simulation on `word`/`cpu` including dual-clock async FIFOs, and does not replace static/formal physical CDC metastability sign-off)
  * `attach()`, `seq()`, `drive_stream()`, `drive_ready()`, `drive_const()`, `constrain_input()`, `compare()`, `assert_always()`, `cover()`, `cross()`, `lower() -> VerificationIR`
  * `compile(*, backend="auto", kway=2, out_dir=..., arch="auto", device_id=0, gpu_info=None, fast_compile=False, deadline=None, inspect_before_compile=False, trace_fmt=None) -> CompiledBench`
  * `CompiledBench.run(*, instances=4096, cycles=None, frames=None, seed=1, max_registers="auto", device_id=0, warmup=False, return_sigs=False, waveform=None, waveform_instance=0, num_threads=1, runtime_params=None, cuda_ctx=None, scratch_pool=None, plugins=()) -> BenchResult`
  * `run(*, instances=4096, cycles=None, frames=None, seed=1, kway=2, out_dir=..., arch="auto", max_registers="auto", device_id=0, warmup=False, return_sigs=False, backend="auto", waveform=None, waveform_instance=0, num_threads=1, fast_compile=False, runtime_params=None) -> BenchResult`
* **Reusable handles, counters, samplers & external models**: `CompiledBench`, `CudaScratchPool`, `InspectBlockedError`, `record_metric(name, delta=1)`, `FullRandom`, `Range`, `Mask`, `Weighted`, `RandomWords`, `RandomBits`, `RefModel.from_c(...)`, `ActorModel.from_c(...)` / `from_llvm(...)` / `from_sidecar(...)`.
* **Result objects**:
  * `BenchResult` Tier 1: `passed`, `failed_instances`, `total_instances`, `total_cycles`, `elapsed_ms`, `gcycles_per_sec`, `mode`, `gpu_name`, `seed`, `first_fail`, `coverage`, `line_coverage`, `effectiveness`, `manifest_path`, `jit_registers`, `jit_spill_bytes`, `witnesses`, `actor_metrics`, `plugin_outputs`, `runtime_params`, `repro(...)` (Tier 2: `valid_samples`, `prng_streams`, `output_sigs`, `ff_bits`, `comb_cells`)
  * `BenchFailRecord` Tier 1: `artifact_hash`, `instance_id`, `seed`, `fail_cycle`, `checker_id`, `checker_name`, `checker_kind`, `subcode`, `reason`, `actual`, `expected`, `manifest_path`, `runtime_params`, `repro(...)`
  * `CoverageWitness` Tier 1: `cover_name`, `bin_name`, `bin_index`, `cycle`, `instance_id`, `seed`, `artifact_hash`, `mode`, `runtime_params`, `to_repro_key()`, `repro(...)`

### 4.4 Public Submodules (`plugins`, `stdlib`, `repro`, `compiler`, `toolchain`)

* **`rtljet.plugins`** (public submodule; does not expand the 40 top-level exports):
  * **Tier 1**: `RTLJetPlugin`, `BasePlugin`, `PluginContext`, `PLUGIN_API_VERSION = 1`, `PLUGIN_ENTRY_POINT_GROUP = "rtljet.plugins"`, `discover_plugins`, `load_plugins_from_names`, `resolve_plugins`; high-level hooks `fingerprint()`, `on_bench_build(tb, ctx)`, `on_compiled(manifest_path, ctx)`, `on_run_result(result, ctx) -> Any | None`.
  * **Tier 2**: `transform_netlist(netlist, ctx)` (must set `apply="gpu"`, fails fast with `RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED` on `backend="cpu"`; topology rewrites are not guaranteed `.tape`-equivalent to unmodified Verilator RTL) and `transform_vir(vir, ctx)`.
* **`rtljet.stdlib`**: `apb3`, `axi4_lite`, `axi4_stream`, `sram`, `scoreboard`.
* **`rtljet.repro`**: `reproduce_seed`, `verify_parity`, `export_gpu_tape`, `read_tape`, `write_tape`, `replay_tape_verilator`, `reproduce_from_tape`, `diff_tape_rtl`, `minimize_tape`.
* **`rtljet.compiler`** (Tier 2): `compile_design`, `CompileArtifacts`, `EmitResult`, `InputConstraint`, `StreamMatrix`.
* **`rtljet.toolchain`**: `install_toolchain`, `toolchain_status`, `format_toolchain_env`, `find_tool`, `find_verilator`, `ToolchainError`.

---

## 5. `rtljet.verify` Invariants, Actor C-ABI & `.tape v2` Contract

1. **Fixed-width arithmetic & UB protection**: Two's-complement `u1..u64`/`i8..i64`; wrapping `+ - *`; truncate-toward-zero `// %` returning `0` on div-by-zero and `INT_MIN // -1 == INT_MIN`; mixed signed/unsigned forbidden (`RTLJ_TYPE_MIXED_SIGN`); constant OOB shifts fail (`RTLJ_EXPR_SHIFT_OOB`) and dynamic OOB shifts zero/sign-fill.
2. **Declaration styles**: `@bfm` uses class attributes (`state`, `drive_ports`, `observe_ports`, `drive`/`step`); `@sequencer` uses decorator args + `async def`; `@ref_model` uses typed function signatures.
3. **Moore 2-phase cycle order & NBA writes**: `eff_reset` → Phase A Moore `drive()` → DUT comb → Phase B `step()`/`compare()`/assertions/coverage → DFF clock edge; `@sequencer` `bus.<drive_port>` writes take effect next cycle for GPU/CPU 0-Diff.
4. **External Actor Bare-Metal C-ABI (immutable)**:
   * 3-entry ABI: `void <name>_init(void *ctx, uint64_t seed)`, `void <name>_drive(void *ctx, void *dut_in)`, `int32_t <name>_step(void *ctx, const void *dut_in, const void *dut_out)`;
   * Standard header: `ACTOR_STD_HEADER_BYTES = 48`, `ACTOR_CTX_ALIGN = 16`;
   * Return codes: `0` (`ACTOR_RC_OK`), `1` (`ACTOR_RC_DONE`), `-1` (`ACTOR_FAULT_OOB`), `-2` (`ACTOR_FAULT_TIMEOUT`), `-3` (`ACTOR_FAULT_BAD_STATE`), `<= -16` (`ACTOR_FAULT_CHECK_BASE - site_idx`).
5. **Expression DSL precedence**: `()`/`prev()` > `! ~ -` > `== != < <= > >=` > `&` > `^` > `|` > `&&` > `||` > `->`.
6. **`.tape v2` format**: Backward-readable binary pin capture locking `artifact_hash`, `module`, `seed`, `instance_id`, `cycles`, `reset_cycles`, and ordered `port_schema`.

---

## 6. Package-Wide Diagnostic Code Namespace (`RTLJ_*`)

All user-facing diagnostic codes follow `RTLJ_<DOMAIN>_<REASON>`. Every `RTLJ_*` code emitted anywhere in `src/rtljet/**/*.py` must belong to one of these registered prefixes (enforced in CI):

| Domain | Registered Prefixes |
| :--- | :--- |
| **Frontend & Synthesis** | `RTLJ_FILELIST_`, `RTLJ_FRONTEND_`, `RTLJ_INSPECT_`, `RTLJ_READMEM_`, `RTLJ_SLANG_`, `RTLJ_SYNTHESIS_`, `RTLJ_INVALID_`, `RTLJ_CLOCK_` |
| **Compiler, CUDA & Toolchain** | `RTLJ_COMPILE_`, `RTLJ_CUDA_`, `RTLJ_TOOLCHAIN_`, `RTLJ_MULTI_` |
| **Project, Plugins & Benchmark** | `RTLJ_PROJECT_`, `RTLJ_PLUGIN_`, `RTLJ_BENCHMARK_`, `RTLJ_CI_` |
| **Verify Types, Expr & State** | `RTLJ_TYPE_`, `RTLJ_EXPR_`, `RTLJ_ARR_`, `RTLJ_RNG_`, `RTLJ_KERNEL_`, `RTLJ_MEM_`, `RTLJ_PORT_`, `RTLJ_RESET_`, `RTLJ_PARAM_`, `RTLJ_METRIC_`, `RTLJ_LINE_` |
| **Actors, BFM, Sequencer & ABI** | `RTLJ_ABI_`, `RTLJ_BFM_`, `RTLJ_DEBUG_`, `RTLJ_SEQ_` |
| **CPU Backend, Stdlib & Repro** | `RTLJ_CPU_`, `RTLJ_DEP_`, `RTLJ_STDLIB_`, `RTLJ_ASSERT_` |

---

## 7. Automated CI Compatibility Gates

Every push, PR, and release runs 5 fail-closed contract gates (`tests/test_public_contract.py`, `tests/test_verify_spec_contract.py`):

1. **Bidirectional CLI gate**: Locks all 10 top-level commands, `bench` alias, `toolchain {install,status,env}`, uniform `-o/--out-dir`, `--wave/--waveform`, `--json`, and `--json-out` against this document.
2. **`rtljet.toml` schema gate**: Verifies `PROJECT_TOML_*_KEYS`, `schema_version = 1`, typo suggestions, and `[profiles.<name>.params]`.
3. **Python surface & ABI gate**: Locks the 40 top-level `rtljet.__all__` exports, submodule `__all__`, Tier 1 signatures, and Actor ABI constants.
4. **Package-wide `RTLJ_*` prefix gate**: Scans `src/rtljet/**/*.py` to ensure zero unregistered prefixes.
5. **Verify Spec & monorepo mirror gate**: Verifies `docs/verify-spec.md` covers all `verify/` error codes, `ScalarType`s, and `Expr` operators, and stays byte-identical with `docs/reference/`.
