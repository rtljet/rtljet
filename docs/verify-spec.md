# RTLJet Verify 语言与语义规范（`rtljet.verify` Spec）

> **适用版本**：RTLJet `0.1.0b2+`  
> **受众**：验证工程师、编译器维护者、以及自动生成/审查 `tb/bench.py` 的 AI Agent。  
> **定位**：定义 `rtljet.verify` 的**精确语法、类型规则、周期级执行契约、后端能力边界与诊断错误码**。凡本文未列入支持的 Python 语法，默认视为编译期拒绝（Fail-Closed）。

---

## 1. 体系总览：四套受限前端与两条后端路径

`rtljet.verify` 将用户编写的受限 Python 验证逻辑在**编译期**静态降级为后端无关、固定状态、零动态堆分配的 `VerificationIR` 及裸机 LLVM IR，再融合编译进 GPU NVPTX64 Kernel 或同源 Verilator C++ 仿真器：

| 组件 | 装饰器 / 入口 | 编译产物 | 典型职责 |
| :--- | :--- | :--- | :--- |
| **参考模型前端** | `@kernel` / `RefModel.from_c` / `.from_llvm` | `reset(ptr)` + `step(ptr, inputs..., [out_ptrs...])` | 无状态或有状态的周期级黄金模型（配合 `tb.compare()`） |
| **响应式从机前端** | `@bfm` | 3 入口 Actor ABI（`init` / `drive` / `step`） | 严格 Moore 型从机/Responder/Scoreboard（每拍驱动并采样） |
| **协程激励前端** | `@sequencer` + `@seq_helper` | 3 入口 Actor ABI（无栈 `switch(pc)` 状态机） | 事务级主设备序列（`await tick()` / `await await_until()`） |
| **表达式 DSL** | `assert_always` / `cover` / `when` / `step_on` 字符串 | 任意位宽 LLVM IR（GPU）或 64 位 C++（CPU） | 组合/1 拍历史断言、门控条件与分桶覆盖率 |

---

## 2. 固定位宽类型系统与算术语义

### 2.1 标量类型（`ScalarType`）

所有值均为**固定位宽二补码整数**，不支持 `float`、`str`（检查名与日志 tag 字面量除外）、`None` 运算及任意精度 Python `int`。

| 类型名 | 位宽 | 符号 | 存储字节 / 对齐 | 值域 |
| :--- | ---: | :--- | :---: | :--- |
| `u1`（别名 `bool`） | 1 | 无符号 | `1 B` / `1 B` | `[0, 1]` |
| `u8` / `i8` | 8 | 无 / 有 | `1 B` / `1 B` | `[0, 255]` / `[-128, 127]` |
| `u16` / `i16` | 16 | 无 / 有 | `2 B` / `2 B` | `[0, 65535]` / `[-32768, 32767]` |
| `u32` / `i32` | 32 | 无 / 有 | `4 B` / `4 B` | `[0, 2^32-1]` / `[-2^31, 2^31-1]` |
| `u64` / `i64` | 64 | 无 / 有 | `8 B` / `8 B` | `[0, 2^64-1]` / `[-2^63, 2^63-1]` |

* **显式强转**：支持 `u1(x)`..`u64(x)`、`i8(x)`..`i64(x)` 与 `bool(x)`（单位置参数，无关键字参数）。
  * 窄化按截断（`trunc`），宽化按源类型符号扩展（有符号 `sext`，无符号 `zext`）。
  * `bool(x)` 等价于 `x != 0`，结果为 `u1`。

### 2.2 整数字面量与二元类型提升（`_common_type`）

1. **字面量默认类型**：
   * `True` / `False` → `u1`
   * `[0, 2^32-1]` → `u32`；`[-2^31, -1]` → `i32`
   * `[2^32, 2^64-1]` → `u64`；`[-2^63, -2^31-1]` → `i64`
   * 超出 64 位有/无符号范围的常量直接报错。
2. **二元运算 / 比较类型提升**：
   * 若一侧是**编译期常量**且数值落入另一侧非常量类型的值域内，则常量自动适配为非常量侧的类型（因此 `u8_val + 1`、`i16_val == -3` 合法）。
   * **禁止隐式混用有符号与无符号非常量**：`i32` 与 `u32` 运算/比较直接报编译错（`RTLJ_TYPE_MIXED_SIGN`），必须显式写 `i32(x)` 或 `u32(x)`。
   * 同符号不同位宽时，提升至 `max(width_a, width_b)`。
3. **局部变量类型锁定**：
   * 首次赋值确定类型（有类型注解用注解类型，否则取 RHS 类型）。
   * 再次赋值时禁止更改类型注解；禁止无显式强转的非常量窄化赋值（`@kernel` / `@bfm` / `@sequencer` 统一编译期拒绝）。

### 2.3 算术、位运算与未定义行为（UB）保护

* **加/减/乘（`+`, `-`, `*`）**：固定位宽二补码静默回绕（wrapping）。
* **禁用浮点除法与幂**：`/` 与 `**` 一律编译期拒绝（`RTLJ_EXPR_UNSUPPORTED_OP`）；整数除法必须用 `//`，取余用 `%`。
* **整数除法与取余（`//`, `%`）**：采用 **C / LLVM 向零截断语义**（`sdiv`/`srem`、`udiv`/`urem`），**不同于 Python 的向下取整**（例如 `i32(-7) // i32(2) == -3`、`i32(-7) % i32(2) == -1`）。
* **UB 保护规则**（`@kernel`、`@bfm` 与 `@sequencer` 统一共享同一代码生成内核）：
  * 除数为 `0` 时，`//` 与 `%` 确定性返回 `0`（不触发硬件异常）。
  * 有符号 `INT_MIN // -1` 返回 `INT_MIN`、`INT_MIN % -1` 返回 `0`。
  * 移位 `lhs << rhs` / `lhs >> rhs` 结果类型与 `lhs` 相同；有符号右移为算术右移（`ashr`），无符号右移为逻辑右移（`lshr`）。
  * 常量移位量必须在 `[0, lhs.width - 1]` 内，否则编译报错（`RTLJ_EXPR_SHIFT_OOB`）；动态移位量 `>= lhs.width` 时，左移与逻辑右移返回 `0`，算术右移返回全符号位（`0` 或 `-1`）。

### 2.4 状态结构体（`State`）与定长数组（`Array[T, N]`）

```python
class MyState(State):
    cnt: u32 = 0
    mem: Array[u32, 64] = 0          # 全零初值
    lut: Array[u8, 4] = (1, 2, 3, 4) # 长度精确匹配的常量元组初值
```

* `State` 子类必须至少声明 1 个字段，字段名不得以 `_` 开头；**支持类继承**（按 Python `__mro__` 从基类到子类收集字段，子类同名字段可覆盖基类声明），并按最终声明顺序采用自然 C 对齐布局。
* `Array[T, N]` 约束：
  * 元素 `T` 必须为 9 种 `ScalarType` 之一，**禁止嵌套数组**（`RTLJ_ARR_UNSUPPORTED_ELEM`）。
  * 长度 `N` 必须为正编译期整数常量（`RTLJ_ARR_INVALID_LEN`），默认上限 GPU `256` / CPU `1024`（可通过 `max_array_len` 调整，超限报 `RTLJ_ARR_TOO_LARGE`）。
  * 默认值只允许整数 `0` 或长度严格等于 `N` 的整数常量 `tuple`（`RTLJ_ARR_INIT_MISMATCH`）。
  * 禁止整数组读写（`st.a = st.b`），只能通过 `st.arr[idx]` 按元素访问。
* **数组越界检查规则（含 Known-Bits 静态消枝）**：
  * 常量下标编译期校验 `[0, N-1]`（`RTLJ_ARR_CONST_OOB`）。
  * 编译器对表达式执行非负上界推导（Known-Bits：`x & mask`、`rng.bits(w)`、`x % const`、无符号窄类型、`for` 循环变量范围等）；凡能静态证明 `0 <= idx < N` 的动态下标：
    * 在 `@kernel` 中直接允许且零分支（无法证明时拒绝并报 `RTLJ_KERNEL_DYNAMIC_ARR_IDX`）；
    * 在 `@bfm.step` / `@sequencer` 中自动消除运行期 OOB 分支；无法静态证明时自动插入运行期无符号边界检查，越界写入故障码 `ACTOR_FAULT_OOB (-1)` 并立即终止当前 `step()`。

---

## 3. 受限 Python 子集能力矩阵

### 3.1 入口签名与基本规则

| 前端 | 合法签名 | 返回值 | 说明 |
| :--- | :--- | :--- | :--- |
| `@kernel` | `def f([st: MyState,] a: u32, ...) -> u32 \| tuple[u32, ...]` | 必填标量或标量元组注解 | 仅位置参数、无默认值；所有路径必须 `return` |
| `@bfm.drive` | `def drive(self, st, out) -> None` | 无 | **严格 Moore 纯函数**：仅允许 `out.<drive_port> = <expr(st)>`，必须覆盖全部 `drive_ports`（`RTLJ_BFM_IMPURE_DRIVE`） |
| `@bfm.step` | `def step(self, st, bus[, rng][, params]) -> None` | 无（`return` 不带值） | 不可写 `bus.<port>`，仅读 `bus`、读写 `st`、调用 `rng`/`check`/`check_eq`/`record_metric`/`debug_log`；当类声明 `runtime_params = K > 0` 时，末尾形参**必须命名为 `params`**（零参时保持位置参数兼容） |
| `@sequencer` | `async def seq([st,] bus[, rng][, params]) -> None` | 无（`return` 表示 `DONE`） | 写 `bus.<drive_port>` 为**非阻塞寄存写**（更新 `%ctx` 驱动槽，**下一拍** `drive()` 生效）；读 `bus.<port>` 读**当拍**有效 DUT 输入/输出；读写 `st.<field>` 与局部变量为**立即生效**；当装饰器声明 `runtime_params = K > 0` 时，末尾形参**必须命名为 `params`** |
| `@seq_helper` | `async def h(bus, addr: u8, ...) -> None \| ScalarType` | 可选单标量注解 | 编译期静态内联展开；`return` 仅允许位于函数末尾，禁止分支内早返回；支持模块限定调用（如 `await stdlib.apb_write(...)`）与 `bus`/`rng`/`st`/`params` 句柄别名透传 |

* **端口与运行时参数声明格式（`@bfm` / `@sequencer` 通用）**：
  * `observe_ports` 每项值可为 `ScalarType`（如 `u8`、`i16`）或正整数位宽（如 `12`，按无符号处理；Python 前端限 `<= 64` 位，外部 C/LLVM Actor 支持任意位宽）。
  * `drive_ports` 除上述类型/位宽外，支持 `(type_or_width, reset_val)` 二元组（如 `{"psel": (u1, 0), "pwdata": (u32, 0)}`），用于指定复位态及初始驱动值（省略时默认复位值为 `0`）。
  * **运行时只读参数表（`runtime_params = K`，`K ∈ [0, 1024]`）**：
    * 合法完整签名矩阵（仅当 `runtime_params > 0` 时保留末尾 `params` 形参名，零参保持既有位置解析兼容）：
      * `@bfm.step`：`K == 0` 为 `(self, st, bus)` / `(self, st, bus, rng)`；`K > 0` 为 `(self, st, bus, params)` / `(self, st, bus, rng, params)`。
      * `@sequencer`：`K == 0` 为 `(bus)` / `(bus, rng)` / `(st, bus)` / `(st, bus, rng)`；`K > 0` 为 `(bus, params)` / `(bus, rng, params)` / `(st, bus, params)` / `(st, bus, rng, params)`。
    * `params[idx]` 返回只读 `u32`（禁写入或自增，报 `RTLJ_PARAM_READONLY`；`@bfm.drive` 禁止访问 `params`）；常量下标编译期校验 `[0, K-1]`（`RTLJ_PARAM_INDEX_OOB`），动态下标按 Known-Bits 消枝或自动插运行期 `ACTOR_FAULT_OOB (-1)` 检查。
  * **非失败 `u64` 累计计数器（`record_metric(name, delta=1)`）**：
    * `name` 必须为非空字符串字面量（`RTLJ_METRIC_INVALID`），`delta` 必须为无符号标量或非负常量（`RTLJ_TYPE_MIXED_SIGN`）；
    * 同一 Actor 内（含 `@seq_helper` 多调用点）同名 `record_metric` 共享累加槽位（不加 `_inl<id>` 后缀），与 `check_hits` 使用完全一致的步进门控（GPU `active_unfrozen && inst_valid`、CPU `is_active`），汇总至 `BenchResult.actor_metrics[actor][name]`。

### 3.2 语句与表达式横向对照表

| 语法特性 | `@kernel` | `@bfm.drive` | `@bfm.step` | `@sequencer` / `@seq_helper` |
| :--- | :---: | :---: | :---: | :---: |
| `Assign` (`x = expr`) / `AnnAssign` (`x: T = expr`) | 支持 | 仅 `out.p = expr` | 支持 | 支持（无初值 `AnnAssign` 拒绝） |
| 链式赋值 (`a = b = 0`) / 解包赋值 (`a, b = ...`) | 禁止 | 禁止 | 禁止 | 禁止 |
| `AugAssign` (`+=`, `-=`, `&=`, ...) — 标量/字段 | 支持 | 禁止 | 支持 | 支持 |
| `AugAssign` — 数组元素 (`st.a[i] += 1`) | 支持（下标单次求值） | 禁止 | 支持（下标单次求值） | 支持（下标单次求值） |
| `if / elif / else` | 支持 | 仅编译期常量裁剪 | 支持（含编译期常量裁剪） | 支持（含编译期常量裁剪，可跨 `await`） |
| `for i in range(const...)` | 支持（`i` 为 `i32`，支持负步长） | 禁止 | 支持（`i` 为 `i32`，支持负步长） | 支持（支持负步长，可含 `await`，受同步迭代预算限制） |
| `break` / `continue` | 支持 | 禁止 | 支持 | 支持 |
| `while` / `for...else` / `try` / `with` / 推导式 / `lambda` | 禁止 | 禁止 | 禁止 | 禁止（`RTLJ_SEQ_UNSUPPORTED_CONSTRUCT`） |
| 逻辑短路 `and` / `or` / `not` | 支持 | 支持 | 支持 | 支持 |
| 链式比较 (`a <= x < b`) | 支持 | 支持 | 支持 | 支持 |
| 三元表达式 `a if cond else b` (`IfExp`) | 支持 | 支持 | 支持 | 支持 |
| 动态数组下标 `st.arr[i]` | Known-Bits 证安全 (`< N`) | 禁止 | 支持（Known-Bits 消枝 + OOB） | 支持（Known-Bits 消枝 + OOB） |
| 确定性 PRNG：`rng.u32()` / `rng.bits(w)` / `rng.chance(n, d)` | 禁止 | 禁止 | 支持（`RTLJ_RNG_INVALID_ARGS`） | 支持（`RTLJ_RNG_INVALID_ARGS`） |
| 断言原语：`check(cond, "name")` / `check_eq(a, b, "name")` | 禁止 | 禁止 | 支持（静态名称唯一） | 支持（内联自动加 `_inl<id>` 后缀） |
| 累计计数：`record_metric("name"[, delta])` | 禁止 | 禁止 | 支持（非失败 `u64` 累加） | 支持（同名共享槽位，不加 `_inl` 后缀） |
| 运行时只读参数：`params[i]` (`runtime_params=K`) | 禁止 | 禁止 | 支持（只读 `u32`） | 支持（只读 `u32`，支持 `@seq_helper` 别名） |
| CPU 日志：`debug_log("tag"[, v0[, v1]])` | 禁止 | 禁止 | 支持（参数须纯，GPU 自动剔除） | 支持（参数须纯，GPU 自动剔除） |
| `await tick([N])` / `await await_until(cond, timeout=T)` | 禁止 | 禁止 | 禁止 | 支持（`tick()` 默认 `N=1`；`N`, `T` 为 `1..65535` 常量） |
| 任意 Python 函数调用 / `asyncio.gather` / `create_task` | 禁止 | 禁止 | 禁止 | 禁止（仅允许标量强转与 `@seq_helper`） |

### 3.3 关键静态规则与防爆炸预算

* **明确赋值分析（Definite Assignment）**：所有局部变量在任意控制流路径被读取前必须已赋值（`@sequencer` 在含 `wait_poll` 与循环回边的完整 CFG 上做前向必定义分析）。
* **闭包与全局捕获**：仅允许捕获只读标量常量、类型名、模块、`State` 子类与 `@seq_helper`；`@sequencer` 捕获可变 Python 容器（`list`/`dict`/`set` 等）直接报错（`RTLJ_SEQ_UNSUPPORTED_CAPTURE`）。
* **`debug_log()` 参数纯度规则**（`RTLJ_DEBUG_LOG_IMPURE`）：禁止在 `debug_log` 参数中调用 `rng.*`、使用海象运算符 `:=`、或对数组做动态下标访问（防止 CPU 独有 OOB 或 PRNG 流漂移破坏 0-Diff）。
* **`@sequencer` 写端口的 NBA 语义**：写 `bus.psel = u1(1)` 后若在同一拍立刻读 `bus.psel`，读到的是**当拍实际驱动到 DUT 的旧值**（`%dut_in`），而非刚写入的新值；需要至少经过一次 `await tick()` / `await await_until()` 后，新驱动值才会在下一拍 Phase A 生效。
* **编译期常量 `if` 裁剪**：`@bfm` 与 `@sequencer` 均支持由 `const_env` 构成的纯常量比较/`not`/`and`/`or` 谓词在编译期折叠死分支（常用于 `rtljet.stdlib` 参数化协议配置）。

### 3.4 声明式 `Bench` 原语边界（`verify/ir.py`）

* **静态采样器（零运行期求解器）**：`FullRandom()`、`Range(lo, hi)`（闭区间 `0 <= lo <= hi`）、`Mask(mask, fixed_ones=0)`（`(rand & mask) | fixed_ones`）、`Weighted(((val, wt), ...))`（`val >= 0, wt > 0`）。
* **流驱动器（`StreamDriverIR`）**：配合 `RandomWords(count, width, last_index=..., sampler=...)` 或 `RandomBits(count)`，`bubble_prob in [0.0, 1.0)`，`sideband` 仅支持 `"last"` / `"first"` / `"index"`；`valid && !ready` 期间自动锁存数据与 sideband。
* **比对对齐（`CompareIR`）**：`align="same_cycle"`、`"fixed"`（`latency in [0, 16]`）、`"ordered"`（有界 FIFO 环缓 `depth in [1, 16]`，支持 `min_latency` / `max_latency` 防止空过假通过）。
* **未驱动端口策略**：`Bench(..., default_undriven="random" | "zero")`；`reset_cycles in [0, 0x7FFFFFFF]`。
* **默认预算上限**：
  * 单个 Actor 状态上限：GPU `4,096 B` / CPU `65,536 B`（`RTLJ_MEM_ACTOR_BUDGET`）；
  * 全部 Actor + RefModel 状态总计：GPU 软上限 `8,192 B`、硬上限 `16,384 B` / CPU `262,144 B`（`RTLJ_MEM_TOTAL_BUDGET`）；
  * `@seq_helper` 静态内联预算：深度 `<= 8`（`RTLJ_SEQ_INLINE_DEPTH`）、展开语句数 `<= 512`、访问调用点 `<= 1024`（`RTLJ_SEQ_INLINE_BUDGET`）、严禁递归（`RTLJ_SEQ_RECURSION`）；
  * `@sequencer` 单拍最大无让出（non-yielding）同步循环迭代预算：`<= 4096`（`RTLJ_SEQ_SYNC_LOOP_BUDGET`）。

---

## 4. 断言与覆盖率表达式 DSL 规范（`verify/expr.py`）

用于 `tb.assert_always(name, expr, when=...)`、`tb.cover(name, expr, bins=..., when=...)` 以及 `tb.compare(..., step_on=..., emit_on=..., when=...)`。

### 4.1 词法与 EBNF 文法

```ebnf
expr        := imp_expr ;
imp_expr    := or_expr ( "->" imp_expr )? ;                         (* 右结合逻辑蕴含 *)
or_expr     := and_expr ( "||" and_expr )* ;                        (* 左结合逻辑或 *)
and_expr    := bor_expr ( "&&" bor_expr )* ;                        (* 左结合逻辑与 *)
bor_expr    := bxor_expr ( "|" bxor_expr )* ;                       (* 按位或 *)
bxor_expr   := band_expr ( "^" band_expr )* ;                       (* 按位异或 *)
band_expr   := cmp_expr ( "&" cmp_expr )* ;                         (* 按位与 *)
cmp_expr    := unary_expr ( ("==" | "!=" | "<" | "<=" | ">" | ">=") unary_expr )? ;
unary_expr  := ("!" | "~" | "-") unary_expr | primary ;
primary     := "(" expr ")"
             | "prev" "(" IDENT ")"
             | "true" | "false"
             | INT_LIT
             | IDENT ;

INT_LIT     := DEC_DIGITS | "0x" HEX_DIGITS | "0b" BIN_DIGITS | "0o" OCT_DIGITS ; (* 支持 "_" 分隔 *)
IDENT       := [A-Za-z_][A-Za-z0-9_]* ;
```

### 4.2 优先级与语义注意点

* **优先级（从高到低）**：`()` / `prev()` → `! ~ -` → `== != < <= > >=` → `&` → `^` → `|` → `&&` → `||` → `->`。
  * **易错点**：比较运算符优先级**高于**按位运算符 `&`/`^`/`|`（与 C/SystemVerilog 一致），写掩码比较时**必须加括号**：`(pwdata & 1) != 0`。
  * 不支持链式比较（`a < b < c` 非法，需写 `(a < b) && (b < c)`）。
  * 不支持算术运算符 `+`、`-`（二元）、`*`、`/`、`<<`、`>>`。
* **布尔转换**：`&&`、`||`、`->`、`!` 以及顶层断言/`when` 条件将任意位宽值按 `val != 0` 转为 `i1`。
* **`prev(port)` 语义**：读取上一时钟周期（含复位周期）该端口的采样值；第 0 拍初值为 `0`。仅 `word` 与 `cpu` 后端支持。
* **位宽与有符号规则**：
  * 端口符号性继承自 RTL 综合网表端口属性；负整数字面量与一元 `-` 结果为有符号。
  * 比较运算符两侧只要有一侧为有符号，则按有符号精确比较（无符号侧额外扩 1 位符号零位后再对齐至 `max(eff_lw, eff_rw)`，避免高位截断误判）。
  * 按位 `&`/`|`/`^` 对齐到 `max(lw, rw)`；GPU `word` 后端支持任意位宽（`>64b`），CPU 后端限 `<= 64b` 端口与 `<= 64b` 字面量。

---

## 5. 拍内时序模型、Actor ABI 与 0-Diff 契约

### 5.1 单拍精确求值顺序（GPU `word` 与 CPU `Verilator` 严格同源）

每个时钟周期 `cyc`（`0 .. reset_cycles + cycles - 1`，有效周期 `is_active = (cyc >= reset_cycles)`）按以下严格 Moore 两相顺序推进：

1. **复位计算**：计算 `eff_reset = (!is_active) || mid_reset_hit`（仅当 `mid_reset_prob > 0` 时产生随机中途复位）。
2. **Phase A — 输入驱动（Moore，仅依赖上一拍已寄存状态）**：
   * 依次调用每个挂载 Actor 的 `void actor_drive(ctx, act_in)`；若该 Actor 处于其 `reset_policy` 对应的复位态（`"effective"` 随 `eff_reset`，`"initial_only"` 仅随 `!is_active`），驱动端口以无分支 `select` 强制输出 `reset_val`。
   * 推进 `StreamDriver` / `ReadyDriver` / `ConstDriver` / `InputConstraint` / 未驱动端口默认值（`default_undriven = "random" | "zero"`）。
   * 若开启 `.tape` 录制且命中 `tape_inst_id`，记录本拍所有最终有效输入引脚向量。
3. **DUT 组合逻辑求值**：基于当前 DFF `Q` 与本拍有效输入计算全部 DUT 组合输出（CPU 侧对应 `dut->eval()` 组合收敛）。
4. **Phase B — 采样、校验与验证组件步进**（按确定性故障优先级收集首错）：
   * **RTL `$assume` 过滤**：若实例触发 `$assume` 违例，标记该实例无效，停止后续失败/计数/覆盖率统计。
   * **重打包输入/输出并执行 Actor `step()`**：若处于复位态则清零上下文并重新 `actor_init()`（`has_std_header=True` 且中途复位时保留 `rng_ctr` 防随机流重复）；否则若未 `done` 且未 `lane_frozen`，调用 `int32_t actor_step(ctx, act_in, act_out)`，并累加 `check_hits`。
   * **`stop_on_all_done` 冻结判定**：当所有挂载的 `@sequencer` 均返回 `ACTOR_RC_DONE (1)`，该实例从**下一拍起**进入 `v_lane_frozen = true`（签名、断言、覆盖率、Actor 均冻结不再更新）。
   * **RefModel `compare()`**：按 `same_cycle` / `fixed(latency=L)` / `ordered(depth<=16)` 推进并比对。
   * **Assertions & RTL `$assert`** → **Coverpoints & Cross & Witness** → **更新 `prev(port)` 寄存器**。
5. **DUT 时序边沿更新**：锁存下一拍 DFF `Q` 与 `$mem_v2` 写端口（CPU 侧对应时钟上升沿 `clk=1; eval(); clk=0; eval()`）。

### 5.2 统一 Actor 裸机 ABI（供 `ActorModel.from_c` / `from_llvm` / `from_sidecar`）

外部 C / LLVM Actor 与 Python `@bfm`/`@sequencer` 共享同一套零堆、3 入口 C-ABI：

```c
void    <name>_init (void *ctx, uint64_t seed);          // seed = (inst_id << 32) | mixed_seed
void    <name>_drive(void *ctx, void *dut_in);           // 严格 Moore，不得失败
int32_t <name>_step (void *ctx, const void *dut_in, const void *dut_out);
```

* **返回码**：`0` (`ACTOR_RC_OK`)、`1` (`ACTOR_RC_DONE`)、`< 0`（故障：`-1` OOB、`-2` Timeout、`-3` BadState、`-16 - site_idx` 静态检查失败）。
* **48 字节标准头布局**（`has_std_header=True`，16 字节对齐）：
  * `[0]` `u8 status`（0=UNINIT, 1=RUNNING, 2=WAIT_TICKS, 3=WAIT_UNTIL, 4=DONE, 5=FAULT）
  * `[2..3]` `u16 pc`；`[4..7]` `u32 wait_rem`
  * `[8..23]` Philox4x32-10 状态（`rng_ctr`, `rng_salt`, `rng_seed`, `rng_inst`）
  * `[24..27]` `u32 fault_code`；`[32..39]` `u64 fault_actual`；`[40..47]` `u64 fault_expected`
* **内部 GPU 紧凑 Split-Array 与 `runtime_params` 变体**：
  * 对含 `Array[T, N]` 的 Python `@bfm`/`@sequencer`，GPU 内部链接路径会额外生成紧凑标量上下文（`gpu_scalar_state_bytes`，不含数组空洞）+ 独立 `%arr_ctx` 变体（`init(ctx, seed, arr_ctx)` / `step(ctx, dut_in, dut_out, arr_ctx)`），使 LLVM SROA 将全部热标量提升进寄存器；
  * 对显式声明 `runtime_params > 0` 的内部生成 Python `@bfm`/`@sequencer`，`step` 按 `(has_arr_ctx, has_rt_params)` 顺序在末尾追加 `ptr %rt_params`（CPU 侧为 4 参 `step(ctx, dut_in, dut_out, rt_params)`；GPU 侧为 4 参或含 `%arr_ctx` 的 5 参）；
  * 外部 `ActorModel.from_c` / `from_llvm` / `from_sidecar` 以及零参（`runtime_params == 0`）Python Actor 在 GPU（非 Split）与 CPU 上始终保持标准 3 参 `step(ctx, dut_in, dut_out)` ABI。
* **裸机安全审计红线（GPU 与 CPU 通用）**：禁止可变全局变量（允许 `constant` 常量表）、禁止 `invoke` 异常展开（需 `-fno-exceptions`）、禁止动态尺寸 `alloca`、禁止非白名单外部函数声明（禁止 `malloc`/`free`/`printf`/libc/libm；仅允许 `llvm.fshl`/`fshr`/`bswap`/`bitreverse`/`ctpop`/`ctlz`/`cttz`/`smax`/`smin`/`umax`/`umin`/`abs`/`uadd`/`usub`/`sadd`/`ssub`/`umul`/`smul`/`memcpy`/`memmove`/`memset`/`lifetime`/`assume`/`expect`，CPU 调试变体额外放行 `rtljet_cpu_log`）。

---

## 6. 四后端能力与约束矩阵

| 特性 | GPU `word` | GPU `bitsliced` | GPU `warp-kway` | CPU `verilator` (`backend="cpu"`) |
| :--- | :---: | :---: | :---: | :---: |
| `@bfm` / `@sequencer` / 外部 `ActorModel` | **支持** | 拒绝（`auto` 路由至 `word`） | 拒绝 | **支持**（`<=64b` 端口） |
| `@kernel` / `RefModel` (`same_cycle` / `fixed`) | **支持**（任意位宽） | 拒绝（`auto` 路由至 `word`） | 支持（Leader Warp） | **支持**（端口 `<=64b`） |
| `compare(align="ordered")` 环缓（`depth<=16`） | **支持** | 拒绝 | 支持 | 拒绝（`RTLJ_CPU_UNSUPPORTED_FEATURE`） |
| `StreamDriver` / `ReadyDriver` | **支持** | 拒绝 | 支持 | 拒绝（`RTLJ_CPU_UNSUPPORTED_FEATURE`） |
| `InputConstraint` / `mid_reset_prob > 0` | **支持** | 拒绝 | 拒绝 | **支持** |
| `random_init=True` | **支持** | **支持** | 拒绝 | 支持（Verilator 随机初始化） |
| 断言 / 覆盖率：`prev(port)` 与 `>1b` 端口 | **支持**（任意位宽） | 仅 1-bit 无 `prev()` | **支持** | **支持**（`<=64b`） |
| `Cross` 交叉覆盖率 | **支持** | 拒绝 | **支持** | 拒绝（`RTLJ_CPU_UNSUPPORTED_FEATURE`） |
| RTL 原生 `$assert/$assume/$cover/$print` | **支持** | **支持** | **支持** | 拒绝（`RTLJ_CPU_UNSUPPORTED_FEATURE`） |
| `debug_log()` 运行期打印 | 自动编译期剔除 | 不适用 | 不适用 | **支持**（输出至日志） |
| `.tape v2` 录制与 VCD/FST 波形复现 | **支持** | **支持** | **支持** | 直接输出原生 VCD/FST |

---

## 7. 规范诊断错误码索引（`RTLJ_*`）

| 类别 | 错误码 | 触发原因与修复方向 |
| :--- | :--- | :--- |
| **类型与运算** | `RTLJ_TYPE_MIXED_SIGN` | 隐式混用有符号与无符号非常量操作数；需显式写 `i32(x)` / `u32(x)` |
| | `RTLJ_EXPR_UNSUPPORTED_OP` | 使用了禁用的运算符（如浮点 `/`、幂 `**` 或不支持的一元/比较运算符） |
| | `RTLJ_EXPR_SHIFT_OOB` | 常量移位量超出 `[0, lhs.width - 1]` 合法范围 |
| | `RTLJ_RNG_INVALID_ARGS` | `rng.u32()` / `rng.bits(w)` / `rng.chance(num, den)` 参数个数、类型或范围非法 |
| **数组与状态** | `RTLJ_ARR_UNSUPPORTED_ELEM` | `Array[T, N]` 元素非 9 种标量类型或存在嵌套数组 |
| | `RTLJ_ARR_INVALID_LEN` | `Array` 参数个数非 2 或长度非正编译期常量 |
| | `RTLJ_ARR_TOO_LARGE` | 数组长度超过 `max_array_len`（默认 GPU 256 / CPU 1024） |
| | `RTLJ_ARR_INIT_MISMATCH` | 数组默认值非 `0` 或长度/元素范围不匹配的常量元组 |
| | `RTLJ_ARR_CONST_OOB` | 编译期常量下标越界 `[0, N-1]` |
| | `RTLJ_KERNEL_DYNAMIC_ARR_IDX` | `@kernel` 中动态下标无法由无符号类型值域静态证明安全；改用常量、窄无符号索引或迁至 `@bfm`/`@sequencer` |
| **内存与端口** | `RTLJ_MEM_ACTOR_BUDGET` | 单 Actor 状态字节数超过上限（默认 GPU 4 KiB） |
| | `RTLJ_MEM_TOTAL_BUDGET` | 总 Actor + RefModel 状态或最终 `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` 超过预算 |
| | `RTLJ_PORT_INVALID` | 引用不存在的 DUT 端口、驱动时钟/复位端口或端口映射缺失/多余 |
| | `RTLJ_PORT_MULTI_DRIVER` | 同一 DUT 输入端口被多个驱动源同时绑定 |
| | `RTLJ_PORT_WIDTH_MISMATCH` | Actor 端口位宽小于 DUT 端口位宽，或 Python `@bfm` 端口宽于 64 位 |
| | `RTLJ_RESET_PIN_REQUIRED` | 设置 `mid_reset_prob > 0` 但 DUT 无复位引脚 |
| **BFM 与日志** | `RTLJ_BFM_IMPURE_DRIVE` | `@bfm.drive()` 含非法语句、数组下标、调用或未覆盖全部 `drive_ports` |
| | `RTLJ_DEBUG_LOG_IMPURE` | `debug_log()` 参数含 `rng.*`、动态下标或赋值表达式 |
| **协程激励** | `RTLJ_SEQ_UNSUPPORTED_CAPTURE` | `@sequencer` / `@seq_helper` 捕获了可变 Python 对象 |
| | `RTLJ_SEQ_UNSUPPORTED_CONSTRUCT` | 使用了 `while`/`try`/`with`/推导式/嵌套 `await`/分支早 `return`/非常量 `range` 等受限语法 |
| | `RTLJ_SEQ_NONCONST_TICK` / `RTLJ_SEQ_ZERO_TICK` | `tick(n)` 参数非常量或不在 `[1, 65535]` |
| | `RTLJ_SEQ_MISSING_TIMEOUT` | `await_until(cond, timeout=N)` 缺少常量 `timeout` 或超限 |
| | `RTLJ_SEQ_RECURSION` | `@seq_helper` 存在直接或间接递归调用 |
| | `RTLJ_SEQ_INLINE_DEPTH` / `RTLJ_SEQ_INLINE_BUDGET` | `@seq_helper` 嵌套深度（>8）、展开语句数（>512）或调用点数（>1024）超预算 |
| | `RTLJ_SEQ_SYNC_LOOP_BUDGET` | 单拍最坏无 `await` 同步循环迭代次数超过 `max_sync_loop_iters`（默认 4096） |
| | `RTLJ_SEQ_NONE_FOR_STOP_ON_DONE` | 启用 `stop_on_all_done=True` 但未挂载任何 `@sequencer` |
| **裸机 ABI** | `RTLJ_ABI_BAD_METADATA` | `ActorMeta` 对齐、端口偏移重叠、`check_hits_offset` 或故障表非法 |
| | `RTLJ_ABI_BAD_SIGNATURE` | 外部 Actor LLVM IR 签名不匹配、含可变全局、动态 `alloca` 或非白名单外部调用 |
| | `RTLJ_ABI_INVOKE_FORBIDDEN` | LLVM IR 含 C++ 异常 `invoke` 指令（编译需加 `-fno-exceptions`） |
| | `RTLJ_ABI_UNRESOLVED_SYMBOL` | CPU Host 目标文件存在未解析的非法外部符号 |
| **CPU 后端** | `RTLJ_CPU_UNSUPPORTED_FEATURE` | 在 `backend="cpu"` 上使用了仅 GPU 支持的特性（如 `StreamDriver`/`Cross`/`ordered`/`>64b` 端口/RTL `$assert`） |
| | `RTLJ_DEP_GRAPH_DIVERGENCE` | 综合前端与 Verilator 预编译的源文件依赖图不一致 |
| **参数、计数与预检** | `RTLJ_PARAM_INVALID_DECL` | `runtime_params` 声明非法、形参 `params` 缺失或位置非末尾 |
| | `RTLJ_PARAM_READONLY` | 试图对只读 `params` 句柄或 `params[i]` 赋值/自增 |
| | `RTLJ_PARAM_INDEX_OOB` | `params[k]` 编译期常量下标越界 `[0, K-1]` |
| | `RTLJ_PARAM_LEN_MISMATCH` | `Bench.run(runtime_params=...)` 引用未知 Actor、长度不符或元素超出 `u32` 范围 |
| | `RTLJ_METRIC_INVALID` | `record_metric()` 名称非非空字符串字面量或参数个数非法 |
| | `RTLJ_INSPECT_BLOCKED` | `Bench.compile(inspect_before_compile=True)` 判定 RTL 不可仿真（异常携带 `.report`） |
| | `RTLJ_PLUGIN_INVALID` | 插件返回非法的 `Netlist` / `VerificationIR` 或违反 `RTLJetPlugin` 协议约束 |

---

## 8. 编写与 AI 生成 `tb/bench.py` 快速自检清单

1. **类型显式且不混符号**：所有状态字段、局部变量（尤其是窄位宽/有符号）显式标注 `u1..u64`/`i8..i64`；有符号与无符号运算前必须显式强转。
2. **禁止动态控制流与容器**：不写 `while`、`list`/`dict`、动态 `range(n)`、`float`、`/`、`**` 或普通 Python 辅助函数（协程复用统一用 `@seq_helper`）。
3. **区分 NBA 端口写与即时状态写**：`@sequencer` 里 `bus.<p> = v` 下拍才上总线；不要在 `await tick()` 之前回读刚写的 `bus.<p>`。
4. **表达式 DSL 括号与符号**：`assert_always`/`cover` 字符串里 `&`/`|`/`^` 低于 `==`/`!=`，务必写 `(sig & mask) != 0`；不要写 `+`/`-`/`<<`/`>>` 或链式比较。
5. **`debug_log` 保持纯洁、检查名唯一**：不在 `debug_log()` 中调用 `rng.*` 或动态数组索引；同一 Actor 内每个 `check`/`check_eq` 名称唯一。
