# RTLJet 稳定兼容契约（Stability & Compatibility Contract）

> **适用版本**：RTLJet `0.1.0+`（从 `0.1.0b2` 起按本契约受 CI 自动化门禁锁定）  
> **定位**：汇总 RTLJet 后续必须长期保持向后兼容的全部公开契约面——涵盖 **CLI 命令、标志与 JSON 输出**、**`rtljet.toml` 与 `tb/bench.py` 项目入口**、**Python 公开 API**、**`rtljet.verify` 语言语义与裸机 Actor ABI**、**`.tape v2` 产物格式** 以及 **全仓 `RTLJ_*` 诊断码命名空间**。  
> **完整语法真源**：`rtljet.verify` 的精确类型系统、EBNF 文法、四前端能力矩阵与验证错误码详见同目录的 [Verify 语言与语义规范（`verify-spec.md`）](./verify-spec.md)。

---

## 1. 语义化版本策略与分层兼容承诺

RTLJet 在 `0.x` 演进阶段将对外接口分为三个稳定性层级，凡标记为 **Tier 1** 的契约面均由 CI 门禁测试（`tests/test_public_contract.py`、`tests/test_verify_spec_contract.py`）自动锁定：

| 层级 | 覆盖范围 | 兼容承诺 | 演进纪律 |
| :--- | :--- | :--- | :--- |
| **Tier 1（强兼容面）** | CLI 公开命令/标志/JSON 顶层键/退出码、`rtljet.toml` 与 `tb/bench.py` 入口、`rtljet` 顶层 35 个导出符号、`rtljet.plugins` 高层钩子与发现协议、`rtljet.verify` / `rtljet.stdlib` / `rtljet.repro` 核心入口、`verify-spec.md` 语义与 Actor 3 入口 ABI、`.tape v2` 格式、稳定 `RTLJ_*` 错误码前缀 | 跨次版本（`0.x` → `0.y`）保持向后兼容；禁止静默删除、重命名或改变可观测语义 | 函数只增带默认值的 keyword-only 参数；CLI 只增新标志或兼容别名；优化只做语义等价变换 |
| **Tier 2（进阶/底层结构）** | 子模块导出的进阶/底层结构与编程入口（如 `rtljet.project`、`rtljet.compiler.compile_design`、`rtljet.runtime.run_batch`、`rtljet.plugins` 的 `transform_netlist` / `transform_vir` 及未来预留的 `SimulationBackend` SPI、`VerificationIR`、`ActorMeta`、`CompileArtifacts`、`EmitResult`） | 保持核心字段与签名向后兼容，确需变更时提前 1 个次版本弃用预告 | 允许新增只读属性或可选元数据字段 |
| **Private（内部实现）** | 任何以下划线 `_` 开头的模块、类、函数、参数或 GPU 内部优化变体（如 `_ast_codegen.py`、`_actor_emitter.py`、内部 4 参 Split-Array 链接变体） | 无兼容承诺 | 可随时重构与替换，不得影响 Tier 1/2 |

---

## 2. CLI 命令、统一标志与 JSON 输出契约

### 2.1 一级命令与子命令表

| 命令 | 别名 / 子命令 | 职责 | 稳定核心标志 |
| :--- | :--- | :--- | :--- |
| `rtljet --version` | — | 打印版本号（`rtljet <version>`） | — |
| `rtljet init` | — | 初始化项目模板或示例 | `-t/--template`, `-e/--example`, `-l/--list`, `--name`, `--subdir`, `--registry`, `--sha256`, `--force`, `--json` |
| `rtljet info` | — | 探测本机工具链、CPU 与 NVIDIA GPU 状态 | `--json` |
| `rtljet inspect` | — | 纯 Host 预编译可仿真性体检 | `--top`（兼容 `-top`）, `-f/--filelist`, `-F/--filelist-rel`, `--frontend`, `--no-synthesis-define`, `--ignore-assertions`, `-I`, `-D`, `--clock`, `--clock-alias`, `--reset`, `--reset-alias`, `--reset-active-low`, `--reset-active-high`, `--block-size`, `--json` |
| `rtljet compile` | — | 编译 RTL / Yosys JSON 为 NVPTX64 PTX/CUBIN | `--top`（兼容 `-top`）, `-f`, `-F`, `--frontend`, `--no-synthesis-define`, `--ignore-assertions`, `--mode`, `--arch`, `-o/--out-dir`（兼容 `--out`）, `--clock`, `--clock-alias`, `--reset`, `--reset-alias`, `--reset-active-low`, `--reset-active-high`, `--reset-cycles`, `--kway`, `--block-size`, `--cubin`, `--random-init`, `--mid-reset-prob`, `--input-constraints`, `--json` |
| `rtljet run` | — | 运行 `rtljet.toml` 项目或已编译内核 | `-p/--profile`, `--list-profiles`, `--backend`, `-n/--instances`, `-c/--cycles`, `--seed`, `--mode`, `--arch`, `--block-size`, `--max-regs`, `--device`, `--warmup`, `--fast-compile`, `--wave/--waveform`, `--repro-fail`, `-o/--out-dir`, `--json`, `--json-out` |
| `rtljet benchmark` | `bench` | 0-Diff 校验 + CPU（1T & 全核）vs GPU 基准对比（无 `rtljet.toml` 时自动跑内置三件套） | `-p/--profile`, `--suite`, `--cases`, `--tag`, `--repeats`, `--no-auto-install`, `--gpu-instances`, `--cpu-instances`, `-c/--cycles`, `--seed`, `--cpu-threads`, `--mode`, `--arch`, `--block-size`, `--max-regs`, `--device`, `--parity-instances`, `--parity-cycles`, `--skip-parity`, `--cpu-only`, `-o/--out-dir`, `--json`, `--json-out` |
| `rtljet repro` | — | 单实例 Verilator 波形复现或 GPU/CPU 0-Diff 校验 | `--instance`, `--seed`, `-c/--cycles`, `--wave/--waveform/--fst`, `--verify-parity`, `-n/--instances`, `--sources`, `-I`, `-f`, `-F`, `--no-gpu-check`, `--device`, `--json` |
| `rtljet diff` | — | 同一 `.tape v2` 跨金/门控 RTL 差分回放 | `--gold-sources`, `--gold-include-dir`, `--gold-filelist`, `--gold-filelist-rel`, `--gate-sources`, `--gate-include-dir`, `--gate-filelist`, `--gate-filelist-rel`, `--check-reset-cycles`, `--ports`, `--json` |
| `rtljet minimize` | — | Delta Debugging 最小化失败 `.tape v2` | `-o/--out`, `--gold`, `--gate`, `--gold-*`, `--gate-*`, `--assert-manifest`, `--sources`, `--assert-match`, `--target-port`, `--no-minimize-cycles`, `--no-minimize-ports`, `--minimize-bits`, `--skip-ports`, `--json` |
| `rtljet toolchain` | `install`, `status`, `env` | 管理用户态 EDA + LLVM 工具链 | `install`: `--version`, `--registry`, `--mirror`, `--from-archive`, `--sha256`, `--allow-unverified`, `--force`, `--json`<br>`status`: `--json`<br>`env`: `--shell {sh,fish,powershell,cmd}` |

> 上表汇总全部一级命令、子命令及核心稳定标志；各命令完整选项说明以 `docs/reference/api.md` 与 `rtljet <cmd> --help` 为准。

### 2.2 全局 CLI 约定与退出码

* **输出目录标志统一**：所有目录级输出命令（`compile`、`run`、`benchmark`）统一支持 **`-o` / `--out-dir`**（`compile` 保留 `--out` 兼容别名；`minimize` 的 `-o/--out` 指向单个输出 `.tape` 文件）。
* **波形输出标志统一**：`run` 与 `repro` 统一支持 **`--wave` / `--waveform`**（`repro` 保留 `--fst` 兼容别名）。
* **JSON 输出分工统一**：
  * **`--json`**：全部 9 个非 `toolchain` 一级命令及 `toolchain install` / `toolchain status` 均支持将结构化 JSON 直接输出到 `stdout` 并抑制人类可读表格，便于脚本、CI 与 AI Agent 解析。
  * **`--json-out <path>`**：将结构化 JSON 报告写入指定文件（`run`、`benchmark`），可与人类可读输出或 `--json` 组合使用。
* **标准退出码**：
  * `0`：执行成功 / 验证通过 / 0-Diff 匹配；
  * `1`：命令行参数错误、配置错误、验证失败或差分不一致；
  * `2`：`rtljet inspect` 判定当前 RTL 不可仿真（Fail-Closed 预检阻断）。

### 2.3 `--json` 顶层字段契约（允许增量追加新字段，禁止删除或改名已有键）

| 命令 | 稳定顶层 JSON 键 |
| :--- | :--- |
| `rtljet info --json` | `version`, `tools`, `cpu`, `gpu`, `cuda_driver_version`, `cuda_error` |
| `rtljet init --json` | 项目初始化：`project_name`, `project_dir`, `template`, `source`, `files_created`, `profiles`, `default_profile`<br>`--list --json`：`default_template`, `templates`, `examples` |
| `rtljet inspect --json` | `module`, `simulatable`, `recommended_mode`, `frontend_used`, `warnings`, `hints`, `clock_aliases`, `reset_aliases` |
| `rtljet compile --json` | `top`, `mode`, `arch`, `kernel_name`, `ptx`, `cubin`, `manifest`, `stats` |
| `rtljet run --json` | 项目模式：`project`, `profile`, `backend`, `module`, `mode`, `passed`, `failed_instances`, `total_instances`, `total_cycles`, `seed`, `elapsed_ms`, `gcycles_per_sec`, `coverage`, `waveform`, `repro_waveform`<br>`--list-profiles --json`：`project`, `config_path`, `default_profile`, `profiles` |
| `rtljet benchmark --json` | 项目模式：`project_name`, `profile_name`, `module`, `kind`, `seed`, `parity_checked`, `parity_passed`, `gpu_compile_s`, `cpu_compile_s`, `cpu_1t`, `cpu_mt`, `gpu`, `speedup_vs_cpu_1t`, `speedup_vs_cpu_mt`<br>内置套件模式：`schema_version`, `suite`, `tag`, `rtljet_version`, `cpu`, `gpu`, `cases` |
| `rtljet repro --json` | 单实例：`command` (`"repro"`), `module`, `mode`, `instance_id`, `seed`, `cycles`, `verilator_sig`, `gpu_sig`, `parity_ok`, `waveform`, `rtl_provenance_verified`<br>`--verify-parity`：`command` (`"verify_parity"`), `module`, `mode`, `passed`, `checked_instances`, `cycles`, `seed`, `mismatches`, `rtl_provenance_verified` |
| `rtljet diff --json` | `equivalent`, `first_mismatch_cycle`, `mismatched_ports`, `checked_cycles`, `ports_compared` |
| `rtljet minimize --json` | `out_tape`, `original_cycles`, `minimized_cycles`, `original_active_ports`, `minimized_active_ports`, `predicate_calls` |
| `rtljet toolchain status --json` | `toolchain_root`, `active_version`, `tools`, `hints` |

---

## 3. `rtljet.toml` 与 `tb/bench.py` 项目入口契约

### 3.1 `rtljet.toml` Schema（`schema_version = 1`）

`load_project_config()` 对 `rtljet.toml` 采用**严格白名单校验**（未知键立即报 `RTLJ_PROJECT_CONFIG_INVALID` 并给出拼写建议，禁止静默忽略）：

* **顶层允许键**：`schema_version`（可选，当前仅支持 `1`）、`project`（必填）、`profiles`、`benchmark`、`plugins`。
* **`[project]` 允许键**：`schema_version`、`name`、`entry`、`default_profile`、`top`、`sources`、`filelists`、`filelists_rel`、`include_dirs`、`defines`、`frontend`（`yosys` | `slang`）、`mode`（`auto` | `bitsliced` | `word` | `warp-kway`）、`reset_cycles`、`plugins`（仅 `Bench` 项目支持；raw-RTL 项目配置 `plugins` 直接报 `RTLJ_PROJECT_CONFIG_INVALID`）。其中 `entry` 与 `top` 至少填一项。
* **`[plugins.<name>]` 允许键**：仅允许在 `[project].plugins` 中已声明的插件名（未声明表名报 `RTLJ_PROJECT_CONFIG_INVALID`），其键值对作为 `config` 传入插件工厂 `create_plugin(config)`。
* **`[profiles.<name>]` 允许键**：`backend`（`auto` | `gpu` | `cpu`）、`instances`、`cpu_instances`、`cycles`、`frames`、`seed`、`mode`、`arch`、`kway`、`block_size`、`max_registers`、`device_id`、`warmup`、`fast_compile`、`waveform`、`waveform_instance`、`out_dir`、`params`。
  * 用户自定义 Profile 参数统一放置在子表 **`[profiles.<name>.params]`**，在 `tb/bench.py` 中通过 `profile.params` 读取。
* **`[benchmark]` 允许键**：`gpu_instances`、`cpu_instances`、`cycles`、`parity_instances`、`parity_cycles`、`seed`。

### 3.2 `tb/bench.py` 入口协议与 `rtljet.project`（Tier 2）

当 `[project].entry` 指向一个 Python 文件（如 `tb/bench.py`）时，项目运行器按以下优先级解析并构建 `Bench` 实例：

1. 若模块定义了可调用的 `build_bench(profile)`（接受至少 1 个位置参数）：传入当前激活的 `ProjectProfile` 实例（可通过 `profile.name` 与 `profile.params` 切换 RTL 宏/参数）并返回 `Bench`。
2. 若模块定义了无参的 `build_bench()`：直接调用并返回 `Bench`。
3. 否则读取模块级变量 `bench`（必须为 `Bench` 实例）；均不满足时 Fail-Fast 报 `RTLJ_PROJECT_ENTRY_INVALID`。

编程式项目接口（`rtljet.project.load_project_config`、`run_project`、`benchmark_project`、`init_project`、`ProjectProfile`、`ProjectConfig`、`ProjectError`）归属 **Tier 2**，位于 `rtljet.project` 子模块。

---

## 4. Python 公开 API 分层契约

所有 Tier 1 函数与方法坚持 **keyword-only（`*`）参数演进原则**：后续仅允许新增带默认值的 keyword-only 参数，绝不改动已有参数名、位置顺序或默认语义。

### 4.1 顶层 `rtljet` 精简导出面（共 35 个符号，Tier 1）

为保持顶层命名空间干净、降低长期兼容包袱，`import rtljet` 顶层严格只导出以下 35 个符号（底层/进阶类型保留在各自子模块中）：

* **版本与子模块（8）**：`__version__`、`compiler`、`frontend`、`repro`、`runtime`、`stdlib`、`toolchain`、`verify`
* **顶层核心函数（4）**：`compile`、`run`、`inspect_design`、`detect_gpu`
* **核心验证 DSL 与模型（23）**：
  * 入口与容器：`Bench`、`State`、`Array`、`RefModel`、`ActorModel`
  * 装饰器与原语：`kernel`、`bfm`、`sequencer`、`seq_helper`、`tick`、`await_until`、`check`、`check_eq`、`debug_log`
  * 定宽标量类型：`u1`、`u8`、`u16`、`u32`、`u64`、`i8`、`i16`、`i32`、`i64`

### 4.2 核心函数签名（Tier 1）

* `rtljet.compile(sources=(), *, top=None, out_dir=..., mode="auto", arch="auto", include_dirs=(), defines=(), filelists=(), filelists_rel=(), ordered_filelists=(), frontend="yosys", synthesis_define=True, ignore_assertions=False, clock_port=None, clock_aliases=None, reset_port=None, reset_aliases=None, reset_active_low=None, reset_cycles=2, kway=None, block_size=None, emit_cubin=False, input_constraints=None, mid_reset_prob=0.0, random_init=False) -> CompiledSimulation`
* `rtljet.run(target, *, instances=65536, cycles=1000, seed=1, mode=None, kernel_name=None, block_size=None, max_registers="auto", device_id=0, warmup=False) -> RunResult`（底层原名 `rtljet.runtime.run_batch`）
* `rtljet.inspect_design(...) -> InspectReport`（完整前端接口位于 `rtljet.frontend`）
* `rtljet.detect_gpu(device_id=0) -> CudaDeviceInfo | None`（完整运行时接口位于 `rtljet.runtime`）

### 4.3 验证框架入口（`rtljet.verify`）

* **`Bench` 主构造与构建方法**：
  * `Bench(*, sources=(), top, mode="auto", clock_port=None, clock_aliases=None, reset_port=None, reset_aliases=None, reset_active_low=None, reset_cycles=2, block_size=128, include_dirs=(), defines=(), filelists=(), filelists_rel=(), ordered_filelists=(), frontend="yosys", synthesis_define=True, ignore_assertions=False, input_constraints=None, mid_reset_prob=0.0, random_init=False, stop_on_all_done=False, default_undriven="random", plugins=())`
    * *注（Tier 2 后端调优参数）*：`Bench.__init__` 另接受底层 GPU 调优参数 `opt5a: bool = True` 与 `smem_dff_slots: int | None = None`，归属 Tier 2（仅用于特定 SM/共享内存调优，不作为 Tier 1 长期稳定语义承诺）。
  * `attach(actor, *, name, ports, reset_policy="effective")`
  * `seq(name, spec)`、`drive_stream(seq, *, port, valid=None, ready=None, sideband=None, bubble_prob=0.0)`、`drive_ready(port, *, prob=1.0, stream=None)`、`drive_const(port, value)`、`constrain_input(port, constraint)`
  * `compare(model, *, name=None, step_on=None, inputs=None, outputs=None, emit_on=None, when=None, align="same_cycle", latency=0, min_latency=None, max_latency=None, depth=4)`
  * `assert_always(name, expr, *, when=None)`、`cover(name, expr, *, bins=None, when=None)`、`cross(name, cov_a, cov_b)`
  * `lower() -> VerificationIR`
  * `compile(*, backend="auto", kway=2, out_dir=..., arch="auto", device_id=0, gpu_info=None, fast_compile=False, deadline=None, inspect_before_compile=False, trace_fmt=None) -> CompiledBench`
  * `CompiledBench.run(*, instances=4096, cycles=None, frames=None, seed=1, max_registers="auto", device_id=0, warmup=False, return_sigs=False, waveform=None, waveform_instance=0, num_threads=1, runtime_params=None, cuda_ctx=None, scratch_pool=None, plugins=()) -> BenchResult`
  * `run(*, instances=4096, cycles=None, frames=None, seed=1, kway=2, out_dir=..., arch="auto", max_registers="auto", device_id=0, warmup=False, return_sigs=False, backend="auto", waveform=None, waveform_instance=0, num_threads=1, fast_compile=False, runtime_params=None) -> BenchResult`
* **批编译句柄、计数器原语、采样器与外部模型**：`CompiledBench`、`CudaScratchPool`、`InspectBlockedError`、`record_metric(name, delta=1)`、`FullRandom`、`Range`、`Mask`、`Weighted`、`RandomWords`、`RandomBits`、`RefModel.from_c(...)`、`ActorModel.from_c(...)` / `from_llvm(...)` / `from_sidecar(...)`（均位于 `rtljet.verify`）。
* **结果对象核心属性**：
  * `BenchResult`：
    * Tier 1 核心字段：`passed`、`failed_instances`、`total_instances`、`total_cycles`、`elapsed_ms`、`gcycles_per_sec`、`mode`、`gpu_name`、`seed`、`first_fail`、`coverage`、`effectiveness`、`manifest_path`、`jit_registers`、`jit_spill_bytes`、`witnesses`、`actor_metrics`、`plugin_outputs`、`runtime_params`、`repro(...)`
    * Tier 2 诊断/扩展字段：`valid_samples`、`prng_streams`、`output_sigs`、`ff_bits`、`comb_cells`
  * `BenchFailRecord`：
    * Tier 1 核心字段：`artifact_hash`、`instance_id`、`seed`、`fail_cycle`、`checker_id`、`checker_name`、`checker_kind`、`subcode`、`reason`、`actual`、`expected`、`manifest_path`、`runtime_params`、`repro(...)`
  * `CoverageWitness`：`cover_name`、`bin_name`、`bin_index`、`cycle`、`instance_id`、`seed`、`artifact_hash`、`mode`、`runtime_params`、`to_repro_key()`、`repro(...)`

### 4.4 插件子模块、协议标准库、复现与工具链子模块

* **`rtljet.plugins`**（公开子模块，不增顶层 35 符号）：
  * **Tier 1**：`RTLJetPlugin`、`BasePlugin`、`PluginContext`、`PLUGIN_API_VERSION = 1`、`PLUGIN_ENTRY_POINT_GROUP = "rtljet.plugins"`、`discover_plugins`、`load_plugins_from_names`、`resolve_plugins`；稳定高层钩子：`fingerprint()`、`on_bench_build(tb, ctx)`、`on_compiled(manifest_path, ctx)`、`on_run_result(result, ctx) -> Any | None`。
  * **Tier 2**：中层 Typed IR 变换钩子 `transform_netlist(netlist, ctx)`（必须声明 `apply="gpu"`，在 `backend="cpu"` 上于过滤前 Fail-Fast 报 `RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED`；改写网表拓扑后不保证与未改写 Verilator RTL 的 `.tape` 引脚等价）与 `transform_vir(vir, ctx)`。
* **`rtljet.stdlib`**：`apb3`、`axi4_lite`、`axi4_stream`、`sram`、`scoreboard` 协议协程、从机 BFM 工厂与断言挂载函数。
* **`rtljet.repro`**：`reproduce_seed`、`verify_parity`、`export_gpu_tape`、`read_tape`、`write_tape`、`replay_tape_verilator`、`reproduce_from_tape`、`diff_tape_rtl`、`minimize_tape`。
* **`rtljet.compiler`**（Tier 2）：`compile_design`、`CompileArtifacts`、`EmitResult`、`InputConstraint`、`StreamMatrix` 等。
* **`rtljet.toolchain`**：`install_toolchain`、`toolchain_status`、`format_toolchain_env`、`find_tool`、`find_verilator`、`ToolchainError`。

---

## 5. `rtljet.verify` 语言不变量与 ABI / 产物格式契约

以下语义不变量被锁定为长期契约，任何后端代码生成或性能优化都必须严格等价保持（完整语法、EBNF、能力矩阵与错误码见 [`verify-spec.md`](./verify-spec.md)）：

1. **定宽算术与 UB 保护**：所有值为固定位宽二补码（`u1..u64`, `i8..i64`）；加减乘静默回绕；`//` 与 `%` 向零截断且除零返回 `0`、`INT_MIN // -1 == INT_MIN`；禁用隐式混用有/无符号（`RTLJ_TYPE_MIXED_SIGN`）；移位常量越界报 `RTLJ_EXPR_SHIFT_OOB`、动态移位越界确定性清零/符号填充。
2. **声明风格锁定**：`@bfm` 采用类属性声明（`state: S`、`drive_ports`、`observe_ports` + `drive()`/`step()`）；`@sequencer` 采用装饰器声明（`@sequencer(drive_ports=..., observe_ports=..., state=...)` + `async def`）；`@kernel` 采用函数类型注解。
3. **周期级 Moore 两相序与 NBA 语义**：每拍严格按「复位计算 → Phase A Moore `drive()` → DUT 组合求值 → Phase B `step()` / `compare()` / 断言 / 覆盖率 → DFF 时序更新」推进；`@sequencer` 对 `bus.<drive_port>` 的写入在**下一拍**生效，保证 GPU `word` 与 CPU `Verilator` 0-Diff 一致。
4. **外部 Actor 裸机 C-ABI（不可破坏）**：
   * 3 入口签名：`void <name>_init(void *ctx, uint64_t seed)`、`void <name>_drive(void *ctx, void *dut_in)`、`int32_t <name>_step(void *ctx, const void *dut_in, const void *dut_out)`；
   * 16B 对齐 48B 标准头（`ACTOR_STD_HEADER_BYTES = 48`, `ACTOR_CTX_ALIGN = 16`）；
   * 返回码：`0` (`ACTOR_RC_OK`)、`1` (`ACTOR_RC_DONE`)、`-1` (`ACTOR_FAULT_OOB`)、`-2` (`ACTOR_FAULT_TIMEOUT`)、`-3` (`ACTOR_FAULT_BAD_STATE`)、`<= -16` (`ACTOR_FAULT_CHECK_BASE - site_idx`)。
5. **表达式 DSL 优先级锁定**：`()`/`prev()` > `! ~ -` > `== != < <= > >=` > `&` > `^` > `|` > `&&` > `||` > `->`；未来扩展算术或移位运算符时不得改变既有优先级关系。
6. **`.tape v2` 引脚捕获格式**：保持向后可读（头部固化 `artifact_hash`、`module`、`seed`、`instance_id`、`cycles`、`reset_cycles` 与有序 `port_schema`）。

---

## 6. 全仓诊断码命名空间契约（`RTLJ_*`）

所有面向用户的结构化诊断码均采用 `RTLJ_<DOMAIN>_<REASON>` 大写下划线命名。已有错误码前缀与触发语义只增不改，全仓所有 `src/rtljet/**/*.py` 抛出的 `RTLJ_*` 码必须归属以下已登记前缀（受 CI 门禁自动校验）：

| 归属领域 | 稳定前缀清单 |
| :--- | :--- |
| **前端与综合** | `RTLJ_FILELIST_`、`RTLJ_FRONTEND_`、`RTLJ_INSPECT_`、`RTLJ_SLANG_`、`RTLJ_SYNTHESIS_`、`RTLJ_INVALID_` |
| **编译器、CUDA 与工具链** | `RTLJ_COMPILE_`、`RTLJ_CUDA_`、`RTLJ_TOOLCHAIN_` |
| **项目脚手架、插件与基准** | `RTLJ_PROJECT_`、`RTLJ_PLUGIN_`、`RTLJ_BENCHMARK_` |
| **Verify 类型、表达式与状态** | `RTLJ_TYPE_`、`RTLJ_EXPR_`、`RTLJ_ARR_`、`RTLJ_RNG_`、`RTLJ_KERNEL_`、`RTLJ_MEM_`、`RTLJ_PORT_`、`RTLJ_RESET_`、`RTLJ_PARAM_`、`RTLJ_METRIC_` |
| **Actor、BFM、Sequencer 与 ABI** | `RTLJ_ABI_`、`RTLJ_BFM_`、`RTLJ_DEBUG_`、`RTLJ_SEQ_` |
| **CPU 后端、标准库与复现** | `RTLJ_CPU_`、`RTLJ_DEP_`、`RTLJ_STDLIB_`、`RTLJ_ASSERT_` |

---

## 7. 自动化兼容性门禁（CI Gate）

每次 `push` / `PR`（GitHub Actions `ci.yml`）以及开源发布前（`publish_to_sibling.py`）都会自动执行以下 5 道 Fail-Closed 门禁，阻止代码、契约与规范发生漂移：

| 门禁层 | 执行位置 | 校验内容 |
| :--- | :--- | :--- |
| **CLI 表面双向门禁** | `tests/test_public_contract.py` | 校验 `rtljet.cli.build_parser()` 与 `docs/stability-contract.md` 双向一致：锁定 10 个一级命令、`bench` 别名、`toolchain {install,status,env}`、`-o/--out-dir`、`--wave/--waveform`、全命令 `--json` 与 `--json-out` |
| **`rtljet.toml` Schema 门禁** | `tests/test_public_contract.py` + `tests/test_project_init_run.py` | 校验 `PROJECT_TOML_*_KEYS` 与 `docs/stability-contract.md` 一致；验证未知键拼写提示、`schema_version` 与 `[profiles.<name>.params]` |
| **Python 公开面与 ABI 门禁** | `tests/test_public_contract.py` | 锁定精简后的顶层 35 个 `rtljet.__all__` 符号、各子模块 `__all__`、Tier 1 核心签名及 keyword-only 约束、Actor ABI 常量 |
| **全仓 `RTLJ_*` 前缀门禁** | `tests/test_public_contract.py` | 扫描 `src/rtljet/**/*.py` 全部 `RTLJ_*` 诊断码，强制全部命中本契约第 6 节登记前缀 |
| **Verify Spec 同步 + 双仓镜像门禁** | `tests/test_verify_spec_contract.py` + `tests/test_public_contract.py` | 校验 `docs/verify-spec.md` 覆盖全部 `verify/` 错误码、`ScalarType` 与 `Expr` 运算符，并在完整仓库下强制 `docs/reference/` 与 `public/docs/` 字节级一致 |
