"""First RTLJet Bench: 8-bit loadable counter verified on CPU and GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from rtljet.verify import Bench, State, ref_model, u1, u8

HERE = Path(__file__).resolve().parent


# 1. Persistent reference-model state (auto-reset to 0 before each run)
class CounterState(State):
    count: u8 = 0


# 2. @ref_model compiles this Python function to bare-metal LLVM IR (no Python at runtime)
@ref_model
def counter_ref(st: CounterState, load: u1, en: u1, load_val: u8) -> u8:
    nxt = load_val if load else ((st.count + u8(1)) if en else st.count)
    st.count = nxt
    return nxt


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify rtl/counter.sv with RTLJet.")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--instances", type=int, default=4)
    ap.add_argument("--cycles", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--inject-bug", action="store_true")
    ap.add_argument("--repro-out", type=Path, default=HERE / "fail_counter.vcd")
    args = ap.parse_args()

    # 3. Assemble the verification bench around unmodified SystemVerilog
    tb = Bench(
        sources=[HERE / "rtl" / "counter.sv"],
        top="counter",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        defines=["INJECT_BUG=1"] if args.inject_bug else [],
        random_init=True,  # randomize unreset FFs to catch missing-reset bugs
    )

    # 4. Fuse reference-model check (1-cycle latency from inputs to registered count)
    tb.compare(
        counter_ref,
        inputs={"load": "load", "en": "en", "load_val": "load_val"},
        outputs="count",
        align="fixed",
        latency=1,
    )

    # 5. Add a combinational protocol assertion and functional coverage
    tb.assert_always("wrap_exact", "wrap == (en && !load && count == 255)")
    tb.cover("count_bins", "count", bins={"zero": 0, "mid": (1, 254), "max": 255})

    # 6. Run on CPU (Verilator) or GPU (CUDA) with the exact same testbench
    res = tb.run(
        backend=args.backend,
        instances=args.instances,
        cycles=args.cycles,
        seed=args.seed,
    )

    print(
        f"backend={res.backend} | passed={res.passed} | "
        f"failed={res.failed_instances}/{res.total_instances} | "
        f"cycles={res.total_cycles:,} | time={res.elapsed_ms:.2f} ms"
    )
    print(f"coverage={res.coverage['count_bins']}")

    if not res.passed and res.first_fail is not None:
        ff = res.first_fail
        print(
            f"fail: inst={ff.instance_id} cycle={ff.fail_cycle} "
            f"checker={ff.checker_name} actual={ff.actual:#x} "
            f"expected={ff.expected:#x}"
        )
        repro = ff.repro(
            args.repro_out,
            extra_cycles=8,
            tape_out=args.repro_out.with_suffix(".tape"),
        )
        print(
            f"repro: waveform={repro.waveform_path.name} "
            f"tape={repro.tape_path.name} parity_ok={repro.parity_ok}"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
