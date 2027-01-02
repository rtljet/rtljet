# RTLJet Verify Language & Semantics Spec (`rtljet.verify`)

> **Applies to**: RTLJet `0.1.0+`  
> **Audience**: Verification engineers, compiler maintainers, and AI Agents generating or reviewing `tb/bench.py`.  
> **Document Role**: Authoritative, CI-enforced specification of **`rtljet.verify` syntax, type rules, cycle-accurate execution order, backend capability boundaries, and diagnostic error codes** (any unlisted Python construct is rejected fail-closed). For daily symbol lookups see the CLI & Python API Reference; for a 1-page summary see the Verify Language Cheatsheet.

---

## 1. Overview: Four Restricted Frontends & Two Execution Paths

`rtljet.verify` statically lowers restricted Python verification logic at **compile time** into backend-independent, fixed-state, zero-heap `VerificationIR` and bare-metal LLVM IR, fusing it into either NVPTX64 GPU kernels or a same-source Verilator C++ binary:

| Frontend | Entry | Compiled Artifact | Typical Role |
| :--- | :--- | :--- | :--- |
| **Reference Model** | `@ref_model` / `RefModel.from_c` / `.from_llvm` | `reset(ptr)` + `step(ptr, inputs..., [out_ptrs...])` | Stateless or stateful cycle-accurate reference model (`tb.compare()`) |
| **Combinational Helper** | `@comb` | `internal alwaysinline` LLVM helper function | Stateless 0-cycle reusable function callable in `@ref_model`, `@bfm`, `@sequencer`, `@seq_task`, and nested `@comb` |
| **Reactive BFM** | `@bfm` | 3-entry Actor ABI (`init` / `drive` / `step`) | Strict Moore slave / responder / scoreboard |
| **Coroutine Sequencer** | `@sequencer` + `@seq_task` | 3-entry Actor ABI (stackless `switch(pc)` FSM) | Multi-cycle master transactions (`await tick()` / `await await_until()`) |
| **Expression DSL** | `assert_always` / `cover` / `when` / `step_on` | Arbitrary-width LLVM IR (GPU) or 64-bit C++ (CPU) | Combinational / 1-cycle history assertions, gating & binned coverage |

---

## 2. Fixed-Width Type System & Arithmetic Semantics

### 2.1 Scalar Types (`ScalarType`)

All values are **fixed-width two's-complement integers** (`float`, `str` outside literal check/metric/log names, `None` arithmetic, and arbitrary-precision `int` are forbidden):

| Type | Width | Signed | Storage / Align | Range |
| :--- | ---: | :--- | :---: | :--- |
| `u1` (alias `bool`) | 1 | Unsigned | `1 B` / `1 B` | `[0, 1]` |
| `u8` / `i8` | 8 | Unsigned / Signed | `1 B` / `1 B` | `[0, 255]` / `[-128, 127]` |
| `u16` / `i16` | 16 | Unsigned / Signed | `2 B` / `2 B` | `[0, 65535]` / `[-32768, 32767]` |
| `u32` / `i32` | 32 | Unsigned / Signed | `4 B` / `4 B` | `[0, 2^32-1]` / `[-2^31, 2^31-1]` |
| `u64` / `i64` | 64 | Unsigned / Signed | `8 B` / `8 B` | `[0, 2^64-1]` / `[-2^63, 2^63-1]` |

* **Explicit casts**: `u1(x)`..`u64(x)`, `i8(x)`..`i64(x)`, and `bool(x)` (single positional argument). Narrowing truncates (`trunc`), widening zero- or sign-extends by source signedness (`zext`/`sext`), and `bool(x)` computes `x != 0` as `u1`.

### 2.2 Literals & Binary Type Promotion (`_common_type`)

1. **Literal default types**: `True`/`False` → `u1`; `[0, 2^32-1]` → `u32`; `[-2^31, -1]` → `i32`; `[2^32, 2^64-1]` → `u64`; `[-2^63, -2^31-1]` → `i64`; out-of-64-bit constants fail at compile time.
2. **Binary promotion**: A compile-time constant whose value fits inside the other operand's type adapts automatically (`u8_val + 1`, `i16_val == -3`). **Mixing signed and unsigned non-constants is forbidden** (`RTLJ_TYPE_MIXED_SIGN`)—explicitly cast via `i32(x)` / `u32(x)`. Same-sign operands promote to `max(width_a, width_b)`.
3. **Local variable locking**: First assignment locks type; re-annotating or implicit non-constant narrowing fails at compile time.

### 2.3 Arithmetic, Bitwise Ops & UB Protection

* **`+`, `-`, `*`**: Fixed-width two's-complement wrapping.
* **`/` and `**`**: Forbidden (`RTLJ_EXPR_UNSUPPORTED_OP`); use `//` and `%`.
* **`//` and `%`**: **C / LLVM truncate-toward-zero** (`sdiv`/`srem`, `udiv`/`urem`), e.g. `i32(-7) // i32(2) == -3`, `i32(-7) % i32(2) == -1`.
* **UB protection** (shared across `@ref_model`, `@bfm`, `@sequencer`):
  * Division/modulo by `0` deterministically returns `0`.
  * Signed `INT_MIN // -1` returns `INT_MIN`; `INT_MIN % -1` returns `0`.
  * Shifts `lhs << rhs` / `lhs >> rhs` keep `lhs`'s type (signed `>>` is arithmetic `ashr`, unsigned is `lshr`).
  * Constant shift amounts must lie in `[0, lhs.width - 1]` (`RTLJ_EXPR_SHIFT_OOB`); dynamic shifts `>= lhs.width` return `0` (logical) or all sign bits (`0` / `-1`, arithmetic).

### 2.4 State Structs (`State`) & Fixed Arrays (`Array[T, N]`)

```python
class MyState(State):
    cnt: u32 = 0
    mem: Array[u32, 64] = 0
    lut: Array[u8, 4] = (1, 2, 3, 4)
```

* `State` subclasses declare at least 1 non-`_` field, support inheritance (`__mro__`), and use natural C alignment.
* `Array[T, N]` requires scalar `T` (no nested arrays, `RTLJ_ARR_UNSUPPORTED_ELEM`), positive constant `N` (`RTLJ_ARR_INVALID_LEN`, default cap GPU `256` / CPU `1024`, `RTLJ_ARR_TOO_LARGE`), and initializer `0` or exact-length constant tuple (`RTLJ_ARR_INIT_MISMATCH`). Whole-array assignment is forbidden.
* **Bounds checking & Known-Bits elision**: Constant indices check `[0, N-1]` at compile time (`RTLJ_ARR_CONST_OOB`). Known-Bits analysis proves `0 <= idx < N` for masked/bounded expressions (`x & mask`, `rng.bits(w)`, `x % const`, narrow unsigned types, `for` variables), allowing zero-branch dynamic indexing in `@ref_model` (unprovable → `RTLJ_KERNEL_DYNAMIC_ARR_IDX`) and eliminating runtime OOB checks in `@bfm`/`@sequencer` (unprovable → inserts runtime `ACTOR_FAULT_OOB (-1)` guard).

---

## 3. Restricted Python Capability Matrix

### 3.1 Entry Signatures & Rules

| Frontend | Valid Signatures | Return | Rules |
| :--- | :--- | :--- | :--- |
| `@ref_model` | `def f([st: MyState,] a: u32, ...) -> u32 \| tuple[u32, ...]` | Required scalar or scalar tuple | Positional args only; all paths must `return` |
| `@bfm.drive` | `def drive(self, st, out) -> None` | None | **Strict Moore**: only `out.<drive_port> = <expr(st)>`, covering all `drive_ports` (`RTLJ_BFM_IMPURE_DRIVE`) |
| `@bfm.step` | `def step(self, st, bus[, rng][, params]) -> None` | None | Cannot write `bus`; when `runtime_params = K > 0`, trailing param must be named `params` |
| `@sequencer` | `async def seq([st,] bus[, rng][, params]) -> None` | None (`return` = `DONE`) | `bus.<drive_port> = v` is **NBA** (effective next cycle Phase A); `st` & locals take effect immediately; when `runtime_params = K > 0`, trailing param must be named `params` |
| `@seq_task` | `async def h(bus, addr: u8, ...) -> None \| ScalarType` | Optional single scalar | Statically inlined; `return` only at tail; supports module-qualified calls and handle aliasing (`bus`/`rng`/`st`/`params`) |

* **Port & runtime-parameter declarations (`@bfm` / `@sequencer`)**:
  * `observe_ports` accepts `ScalarType` or positive int width (`<= 64` bits for Python frontends); `drive_ports` also accepts `(type_or_width, reset_val)` (default `0`).
  * **Read-only `runtime_params = K` (`K ∈ [0, 1024]`)**:
    * `@bfm.step`: `K == 0` → `(self, st, bus)` / `(self, st, bus, rng)`; `K > 0` → `(self, st, bus, params)` / `(self, st, bus, rng, params)`.
    * `@sequencer`: `K == 0` → `(bus)` / `(bus, rng)` / `(st, bus)` / `(st, bus, rng)`; `K > 0` → `(bus, params)` / `(bus, rng, params)` / `(st, bus, params)` / `(st, bus, rng, params)`.
    * `params[idx]` returns read-only `u32` (writes fail `RTLJ_PARAM_READONLY`; `@bfm.drive` forbids `params`; constant OOB fails `RTLJ_PARAM_INDEX_OOB`; dynamic OOB uses Known-Bits or runtime `ACTOR_FAULT_OOB (-1)`).
  * **Non-failing `u64` counters (`record_metric(name, delta=1)`)**:
    * `name` must be a non-empty string literal (`RTLJ_METRIC_INVALID`); `delta` must be unsigned or non-negative constant (`RTLJ_TYPE_MIXED_SIGN`).
    * Repeated calls with the same `name` inside an Actor (including inlined `@seq_task` calls) share one `u64` accumulator gated identically to `check_hits` and exposed in `BenchResult.actor_metrics[actor][name]`.

### 3.2 Statement & Expression Matrix

| Construct | `@ref_model` | `@bfm.drive` | `@bfm.step` | `@sequencer` / `@seq_task` |
| :--- | :---: | :---: | :---: | :---: |
| `Assign` / `AnnAssign` | Yes | `out.p = e` only | Yes | Yes (init required) |
| Chained / unpacking assign | No | No | No | No |
| `AugAssign` (`+=`, `-=`, `&=`, ...) — scalar & `st.a[i]` | Single-eval | No | Single-eval | Single-eval |
| `if / elif / else` | Yes | Const-prune only | Yes (const-prune) | Yes (const-prune + across `await`) |
| `for i in range(const...)` | `i: i32` | No | `i: i32` | Yes (sync loop budget `<= 4096`) |
| `break` / `continue` | Yes | No | Yes | Yes |
| `while` / `for...else` / `try` / `with` / comprehensions / `lambda` | No | No | No | No (`RTLJ_SEQ_UNSUPPORTED_CONSTRUCT`) |
| Short-circuit `and`/`or`/`not`, chained cmp, `IfExp` | Yes | Yes | Yes | Yes |
| Dynamic `st.arr[i]` | Known-Bits safe | No | Elision + OOB | Elision + OOB |
| `rng.u32()` / `bits(w)` / `chance(n, d)` | No | No | Yes (`RTLJ_RNG_INVALID_ARGS`) | Yes (`RTLJ_RNG_INVALID_ARGS`) |
| `check` / `check_eq` | No | No | Yes | Yes (`_inl<id>` suffix) |
| `record_metric("name"[, delta])` | No | No | Yes (`u64`) | Yes (shared slot) |
| `params[i]` (`runtime_params=K`) | No | No | Yes (`u32`) | Yes (`u32`) |
| `debug_log("tag"[, v0[, v1]])` | No | No | Pure args (no-op on GPU) | Pure args (no-op on GPU) |
| `await tick([N])` / `await_until(c, timeout=T)` | No | No | No | `N, T ∈ [1, 65535]` const |
| Arbitrary Python calls / `asyncio.gather` | Casts only | Casts only | Casts only | Casts + `@seq_task` |

### 3.3 Static Analyses & Resource Budgets

* **Definite assignment**: Every local variable must be assigned on all paths before use.
* **Captures**: Read-only scalar constants, types, modules, `State` classes, and `@seq_task` only (`RTLJ_SEQ_UNSUPPORTED_CAPTURE` on mutable containers).
* **`debug_log()` purity (`RTLJ_DEBUG_LOG_IMPURE`)**: Forbids `rng.*`, walrus `:=`, and dynamic array/param indexing inside log arguments.
* **Declarative `Bench` primitives (`verify/ir.py`)**: `FullRandom()`, `Range(lo, hi)`, `Mask(mask, fixed_ones=0)`, `Weighted(((v, w), ...))`; `StreamDriverIR` (`bubble_prob ∈ [0, 1)`, `sideband ∈ {"last","first","index"}`); `CompareIR` (`same_cycle`, `fixed` `0..16`, `ordered` `depth 1..16`); `default_undriven ∈ {"random","zero"}`.
* **Default budgets**: Per-Actor state GPU `4,096 B` / CPU `65,536 B` (`RTLJ_MEM_ACTOR_BUDGET`); total state GPU soft `8,192 B` / hard `16,384 B` / CPU `262,144 B` (`RTLJ_MEM_TOTAL_BUDGET`); `@seq_task` depth `<= 8` (`RTLJ_SEQ_INLINE_DEPTH`), statements `<= 512`, callsites `<= 1024` (`RTLJ_SEQ_INLINE_BUDGET`), no recursion (`RTLJ_SEQ_RECURSION`); sync loop budget `<= 4096` (`RTLJ_SEQ_SYNC_LOOP_BUDGET`).

---

## 4. Assertion & Coverage Expression DSL (`verify/expr.py`)

### 4.1 Lexical & EBNF Grammar

```ebnf
expr        := imp_expr ;
imp_expr    := or_expr ( "->" imp_expr )? ;                         (* right-associative implication *)
or_expr     := and_expr ( "||" and_expr )* ;                        (* left-associative logical OR *)
and_expr    := bor_expr ( "&&" bor_expr )* ;                        (* left-associative logical AND *)
bor_expr    := bxor_expr ( "|" bxor_expr )* ;                       (* bitwise OR *)
bxor_expr   := band_expr ( "^" band_expr )* ;                       (* bitwise XOR *)
band_expr   := cmp_expr ( "&" cmp_expr )* ;                         (* bitwise AND *)
cmp_expr    := unary_expr ( ("==" | "!=" | "<" | "<=" | ">" | ">=") unary_expr )? ;
unary_expr  := ("!" | "~" | "-") unary_expr | primary ;
primary     := "(" expr ")"
             | "prev" "(" IDENT ")"
             | "true" | "false"
             | INT_LIT
             | IDENT ;

INT_LIT     := DEC_DIGITS | "0x" HEX_DIGITS | "0b" BIN_DIGITS | "0o" OCT_DIGITS ;
IDENT       := [A-Za-z_][A-Za-z0-9_]* ;
```

### 4.2 Precedence & Semantics

* **Precedence (highest → lowest)**: `()`/`prev()` → `! ~ -` → `== != < <= > >=` → `&` → `^` → `|` → `&&` → `||` → `->`.
  * Comparison binds **tighter** than `&`/`^`/`|`—always parenthesize bitmasks: `(pwdata & 1) != 0`.
  * Chained comparisons (`a < b < c`) and binary arithmetic (`+ - * / << >>`) are not supported.
* **Boolean coercion**: `&&`, `||`, `->`, `!`, and top-level predicates convert arbitrary widths via `val != 0`.
* **`prev(port)`**: Reads the previous cycle's sampled port value (`0` at cycle 0); supported on `word` and `cpu`.
* **Signedness**: Inherited from synthesized RTL port attributes; negative literals and unary `-` are signed; mixed-sign comparisons sign-extend precisely by zero-extending the unsigned side by 1 bit before widening to `max(eff_lw, eff_rw)`.

---

## 5. Single-Cycle Timing Model, Actor ABI & 0-Diff Contract

### 5.1 Exact Per-Cycle Order (GPU `word` ≡ CPU `Verilator`)

For each cycle `cyc ∈ [0, reset_cycles + cycles - 1]` (`is_active = cyc >= reset_cycles`):
1. **Reset evaluation**: `eff_reset = (!is_active) || mid_reset_hit`.
2. **Phase A (Moore input drive)**: Invoke each Actor's `actor_drive(ctx, act_in)` (forcing `reset_val` if Actor is in reset per `reset_policy`); advance `StreamDriver`/`ReadyDriver`/`ConstDriver`/`InputConstraint`/`default_undriven`; record `.tape` pins if active.
3. **DUT combinational evaluation**: Compute combinational outputs (and asynchronous `$mem_v2` reads where `RD_CLK_ENABLE[p] == 0`, reading pre-posedge memory state in topological order) from current DFF `Q` and effective inputs.
4. **Phase B (sampling, checks & step)**: Filter RTL `$assume` violations → repack inputs/outputs & invoke `actor_step` (re-initializing on reset while preserving `rng_ctr` on mid-reset) → check `stop_on_all_done` (freezes lane starting next cycle) → `compare()` → assertions & RTL `$assert` → coverpoints/crosses/witnesses → update `prev(port)`.
5. **DUT clock edge**: Latch next-cycle DFF `Q`, synchronous `$mem_v2` reads (read-first before write, write-first after write), and `$mem_v2` writes (SMEM or coalesced GMEM; writable non-zero `INIT` templates are broadcast per instance prior to cycle 0, and `$readmemh`/`$readmemb` data files are tracked in M2 `resolved_deps`).
   * **Multi-clock domains (`clocks` / `--clock-div PORT=DIV[:PHASE]`)**: When `clocks` is declared (`word` GPU and `cpu` Verilator only; rejected on `bitsliced`/`warp-kway` with `RTLJ_MULTI_CLOCK_UNSUPPORTED`), each clock domain `d` with `(div, phase)` (`div >= 1`, `0 <= phase < div`) has a posedge on base tick `cyc` iff `(cyc % div) == phase`. Every DFF's synchronous update and every synchronous `$mem_v2` write/read port is gated by its domain's clock enable, while asynchronous reset (`ARST`) still overrides immediately even on non-edge ticks. This supports rational and integer multi-clock functional simulation (including divided-clock peripherals and dual-clock async FIFOs), and does **not** replace static/formal physical CDC metastability sign-off. When `clocks` is `None`/omitted, single-clock IR and timing remain 100% unchanged.

### 5.2 Bare-Metal Actor C-ABI (`from_c` / `from_llvm` / `from_sidecar`)

```c
void    <name>_init (void *ctx, uint64_t seed);          // seed = (inst_id << 32) | mixed_seed
void    <name>_drive(void *ctx, void *dut_in);           // strict Moore, cannot fail
int32_t <name>_step (void *ctx, const void *dut_in, const void *dut_out);
```

* **Return codes**: `0` (`ACTOR_RC_OK`), `1` (`ACTOR_RC_DONE`), `< 0` (`-1` OOB, `-2` Timeout, `-3` BadState, `-16 - site_idx` static check failure).
* **48-byte standard header** (`has_std_header=True`, 16-byte aligned): `[0]` `u8 status`, `[2..3]` `u16 pc`, `[4..7]` `u32 wait_rem`, `[8..23]` Philox4x32-10 (`rng_ctr`, `rng_salt`, `rng_seed`, `rng_inst`), `[24..27]` `u32 fault_code`, `[32..39]` `u64 fault_actual`, `[40..47]` `u64 fault_expected`.
* **Internal GPU compact split-array & `runtime_params` ABI**: Internal Python Actors with `Array[T, N]` emit a compact scalar context + `%arr_ctx` GPU variant for SROA; internal Python Actors with `runtime_params > 0` append `ptr %rt_params` to `step` (4-arg on CPU, 4/5-arg on GPU). External `from_c`/`from_llvm`/`from_sidecar` Actors and zero-param Python Actors always retain the standard 3-arg `step(ctx, dut_in, dut_out)` ABI.
* **Bare-metal security audit**: Forbids mutable globals, `invoke`, dynamic `alloca`, and non-whitelisted external calls (`libc`/`libm`); allows safe LLVM integer/memory intrinsics (plus `rtljet_cpu_log` on CPU debug builds).

---

## 6. Four-Backend Capability Matrix

| Feature | GPU `word` | GPU `bitsliced` | GPU `warp-kway` | CPU `verilator` |
| :--- | :---: | :---: | :---: | :---: |
| `@bfm` / `@sequencer` / external `ActorModel` | **Yes** | Rejected (`auto`→`word`) | Rejected | **Yes** (`<=64b`) |
| `@ref_model` / `RefModel` (`same_cycle`/`fixed`) | **Yes** | Rejected (`auto`→`word`) | Yes (Leader) | **Yes** (`<=64b`) |
| `compare(align="ordered")` (`depth<=16`) | **Yes** | Rejected | Yes | **Yes** (`<=64b`) |
| `StreamDriver` / `ReadyDriver` | **Yes** | Rejected | Yes | **Yes** |
| `InputConstraint` / `mid_reset_prob > 0` | **Yes** | Rejected | Rejected | **Yes** |
| `random_init=True` | **Yes** | **Yes** | Rejected | **Yes** |
| Multi-clock (`clocks` / `--clock-div`) | **Yes** | Rejected (`RTLJ_MULTI_CLOCK_UNSUPPORTED`) | Rejected (`RTLJ_MULTI_CLOCK_UNSUPPORTED`) | **Yes** |
| Assertions/Coverage `prev()` & `>1b` | **Yes** | 1-bit no `prev()` | **Yes** | **Yes** (`<=64b`) |
| `Cross` coverage | **Yes** | Rejected | **Yes** | Rejected (`RTLJ_CPU_UNSUPPORTED_FEATURE`) |
| RTL `$assert/$assume/$cover/$print` | **Yes** | **Yes** | **Yes** | Rejected (`RTLJ_CPU_UNSUPPORTED_FEATURE`) |
| `debug_log()` | Stripped | N/A | N/A | **Yes** |
| `.tape v2` & VCD/FST waveforms | **Yes** | **Yes** | **Yes** | Direct VCD/FST |

---

## 7. Canonical Diagnostic Code Index (`RTLJ_*`)

| Category | Code | Trigger & Remedy |
| :--- | :--- | :--- |
| **Types & Ops** | `RTLJ_TYPE_MIXED_SIGN` | Implicit signed/unsigned mix; add explicit `i32(x)` / `u32(x)` |
| | `RTLJ_EXPR_UNSUPPORTED_OP` | Forbidden operator (`/`, `**`, or unsupported op) |
| | `RTLJ_EXPR_SHIFT_OOB` | Constant shift amount outside `[0, lhs.width - 1]` |
| | `RTLJ_RNG_INVALID_ARGS` | Invalid arguments to `rng.u32()` / `bits(w)` / `chance(n, d)` |
| **Arrays & State** | `RTLJ_ARR_UNSUPPORTED_ELEM` | Non-scalar or nested `Array[T, N]` element |
| | `RTLJ_ARR_INVALID_LEN` | Non-constant or non-positive array length |
| | `RTLJ_ARR_TOO_LARGE` | Array length exceeds `max_array_len` (default GPU 256 / CPU 1024) |
| | `RTLJ_ARR_INIT_MISMATCH` | Initializer is neither `0` nor an exact-length constant tuple |
| | `RTLJ_ARR_CONST_OOB` | Compile-time constant index outside `[0, N-1]` |
| | `RTLJ_KERNEL_DYNAMIC_ARR_IDX` | Dynamic index in `@ref_model` not provably in-bounds; use Known-Bits pattern or `@bfm` |
| **Memory & Ports** | `RTLJ_MEM_ACTOR_BUDGET` | Single-Actor state exceeds budget (default GPU 4 KiB) |
| | `RTLJ_MEM_TOTAL_BUDGET` | Total Actor+RefModel state or `LOCAL_SIZE_BYTES` exceeds budget |
| | `RTLJ_PORT_INVALID` | Unknown DUT port, driving clock/reset, or incomplete port map |
| | `RTLJ_PORT_MULTI_DRIVER` | Multiple drivers bound to the same DUT input port |
| | `RTLJ_PORT_WIDTH_MISMATCH` | Actor port narrower than DUT port or Python port `> 64b` |
| | `RTLJ_RESET_PIN_REQUIRED` | `mid_reset_prob > 0` on a resetless DUT |
| **BFM & Logging** | `RTLJ_BFM_IMPURE_DRIVE` | Impure statement/index/call or missing `drive_ports` in `@bfm.drive()` |
| | `RTLJ_DEBUG_LOG_IMPURE` | `rng.*`, dynamic indexing, or `:=` inside `debug_log()` |
| **Sequencer** | `RTLJ_SEQ_UNSUPPORTED_CAPTURE` | Mutable Python object captured by `@sequencer` / `@seq_task` |
| | `RTLJ_SEQ_UNSUPPORTED_CONSTRUCT` | Forbidden construct (`while`/`try`/`with`/comprehensions/early `return`/non-const `range`) |
| | `RTLJ_SEQ_NONCONST_TICK` / `RTLJ_SEQ_ZERO_TICK` | Non-constant or out-of-range `[1, 65535]` `tick(n)` |
| | `RTLJ_SEQ_MISSING_TIMEOUT` | Missing or invalid constant `timeout=` in `await_until()` |
| | `RTLJ_SEQ_RECURSION` | Direct or indirect `@seq_task` recursion |
| | `RTLJ_SEQ_INLINE_DEPTH` / `RTLJ_SEQ_INLINE_BUDGET` | `@seq_task` depth (>8), statements (>512), or callsites (>1024) exceeded |
| | `RTLJ_SEQ_SYNC_LOOP_BUDGET` | Non-yielding loop iterations exceed `max_sync_loop_iters` (default 4096) |
| | `RTLJ_SEQ_NONE_FOR_STOP_ON_DONE` | `stop_on_all_done=True` with no attached `@sequencer` |
| **Bare-Metal ABI** | `RTLJ_ABI_BAD_METADATA` | Invalid `ActorMeta` alignment, overlapping offsets, or fault table |
| | `RTLJ_ABI_BAD_SIGNATURE` | External Actor LLVM signature mismatch, mutable global, or forbidden external call |
| | `RTLJ_ABI_INVOKE_FORBIDDEN` | LLVM `invoke` instruction present (compile with `-fno-exceptions`) |
| | `RTLJ_ABI_UNRESOLVED_SYMBOL` | Illegal unresolved external symbol in CPU host `.o` |
| **CPU Backend** | `RTLJ_CPU_UNSUPPORTED_FEATURE` | GPU-only feature used with `backend="cpu"` |
| | `RTLJ_DEP_GRAPH_DIVERGENCE` | Synthesis and Verilator dependency graphs diverged |
| | `RTLJ_READMEM_PROVENANCE_MISMATCH` | `$readmem*` data file missing or modified after CPU compilation |
| **Params, Metrics & Plugins** | `RTLJ_PARAM_INVALID_DECL` | Invalid `runtime_params` declaration or missing trailing `params` argument |
| | `RTLJ_PARAM_READONLY` | Attempted write/mutation on read-only `params` |
| | `RTLJ_PARAM_INDEX_OOB` | Constant `params[k]` index outside `[0, K-1]` |
| | `RTLJ_PARAM_LEN_MISMATCH` | Unknown Actor, length mismatch, or non-`u32` element in `runtime_params` |
| | `RTLJ_METRIC_INVALID` | Invalid metric name or arity in `record_metric()` |
| | `RTLJ_INSPECT_BLOCKED` | `Bench.compile(inspect_before_compile=True)` blocked RTL (carries `.report`) |
| | `RTLJ_PLUGIN_INVALID` | Invalid `RTLJetPlugin` metadata or transform return type |
| **Line Coverage** | `RTLJ_LINE_COV_UNSUPPORTED_MODE` | `enable_line_coverage=True` used on unsupported `bitsliced`/`warp-kway` mode or prebuilt `.json` netlist |
| | `RTLJ_LINE_COV_LIMIT_EXCEEDED` | Extracted line-coverage probe count exceeds `MAX_LINE_PROBES` (1024) |
| | `RTLJ_LINE_COV_DAT_MISSING` | Verilator `--coverage-line` output `coverage.dat` missing |
| | `RTLJ_LINE_COV_DAT_MALFORMED` | Malformed Verilator `coverage.dat` header or record |

---

## 8. Quick Authoring & AI-Generation Self-Check

1. **Explicit fixed-width types**: Annotate `u1..u64`/`i8..i64` on state fields and locals; cast before mixed-sign ops.
2. **Zero dynamic control/containers**: No `while`, `list`/`dict`, dynamic `range`, `float`, `/`, `**`; reuse coroutines via `@seq_task`.
3. **Respect NBA port writes**: Do not read back `bus.<p>` on the same cycle before `await tick()` in `@sequencer`.
4. **Parenthesize bitmasks in DSL strings**: Write `(sig & mask) != 0`; avoid binary arithmetic or chained comparisons.
5. **Pure `debug_log` & unique check names**: No `rng.*` or dynamic indexing in `debug_log()`; keep `check`/`check_eq` names unique per Actor.
