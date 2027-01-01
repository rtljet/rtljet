"""Example 02: Streaming CRC64 with valid/ready backpressure, @ref_model & assertions."""

from __future__ import annotations

import argparse
from pathlib import Path

from rtljet import detect_gpu, inspect_design
from rtljet.verify import Bench, RandomWords, State, ref_model, u1, u64

HERE = Path(__file__).resolve().parent


class CrcState(State):
    acc: u64 = 0


@ref_model
def crc64_ref(st: CrcState, data: u64, last: u1) -> u64:
    nxt = ((st.acc << 1) | (st.acc >> 63)) ^ data ^ 0x9E3779B97F4A7C15
    st.acc = u64(0) if last else nxt
    return nxt


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify streaming crc64_stream.sv.")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--instances", type=int, default=4096)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.backend == "gpu" and detect_gpu() is None:
        rep = inspect_design(
            filelists_rel=[HERE / "rtl" / "crc64_ip.f"],
            top="crc64_stream",
            frontend="slang",
        )
        print(
            f"[no-gpu] Verified SV filelist via inspect_design(top={rep.module!r}); "
            "skipping GPU execution (drive_stream + align='ordered' currently requires "
            "an NVIDIA GPU; see examples 01/03/04 for CPU-only runnable demos)."
        )
        return 0

    tb = Bench(
        filelists_rel=[HERE / "rtl" / "crc64_ip.f"],
        top="crc64_stream",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        frontend="slang",
        random_init=True,
    )
    words = tb.seq("words", RandomWords(count=16, width=64, last_index=15))
    tb.drive_stream(
        words,
        port="in_data",
        valid="in_valid",
        ready="in_ready",
        sideband={"in_last": "last"},
        bubble_prob=0.2,
    )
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
    tb.assert_always(
        "stall_hold",
        "(prev(in_valid) && !prev(in_ready)) -> (in_valid && in_data == prev(in_data))",
    )

    res = tb.run(
        backend=args.backend,
        instances=args.instances,
        frames=args.frames,
        seed=args.seed,
    )
    print(
        f"backend={res.backend} | passed={res.passed} | "
        f"failed={res.failed_instances}/{res.total_instances} | "
        f"cycles={res.total_cycles:,} | time={res.elapsed_ms:.2f} ms"
    )
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
