"""Example 04: Compile-once multi-SNR BER sweep via runtime_params & record_metric."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from rtljet.verify import Bench, State, bfm, record_metric, u1, u8, u32

HERE = Path(__file__).resolve().parent


def awgn_llr_thresholds(ebn0_db: float, rate: float = 1.0 / 3.0) -> tuple[int, ...]:
    """Precompute 7 monotonic u32 Gaussian quantile thresholds for bit=1 (+1.0)."""
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    sigma = math.sqrt(1.0 / (2.0 * rate * ebn0))
    cuts = (-2.0, -1.2, -0.4, 0.0, 0.4, 1.2, 2.0)
    out = []
    for c in cuts:
        p = 0.5 * math.erfc(-(c - 1.0) / (sigma * math.sqrt(2.0)))
        out.append(max(0, min(0xFFFF_FFFF, int(round(p * 0x1_0000_0000)))))
    return tuple(out)


class ChannelState(State):
    llr: u8 = 0
    valid: u1 = 0


@bfm
class SoftAwgnBfm:
    state: ChannelState
    runtime_params = 7  # updated per SNR point with zero kernel recompilation
    drive_ports = {"in_valid": (u1, 0), "rx_llr": (u8, 0)}
    observe_ports = {"out_valid": u1, "dec_bit": u1}

    def drive(self, st: ChannelState, out) -> None:
        out.in_valid = st.valid
        out.rx_llr = st.llr

    def step(self, st: ChannelState, bus, rng, params) -> None:
        # All-ones codeword transmitted (+1.0 BPSK): decoded bit != 1 is an error
        if bus.out_valid == 1:
            record_metric("total_bits", u32(1))
            if bus.dec_bit == 0:
                record_metric("bit_errors", u32(1))

        u: u32 = rng.u32()
        q: u8 = u8(0)
        for i in range(7):
            if u >= params[i]:
                q = q + u8(1)
        st.llr = q
        st.valid = u1(1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile-once AWGN SNR sweep.")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--instances", type=int, default=32)
    ap.add_argument("--cycles", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0xB1E5)
    args = ap.parse_args()

    tb = Bench(
        sources=[HERE / "rtl" / "soft_rep3_dec.sv"],
        top="soft_rep3_dec",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
    )
    tb.attach(
        SoftAwgnBfm,
        name="chan",
        ports={
            "in_valid": "in_valid",
            "rx_llr": "rx_llr",
            "out_valid": "out_valid",
            "dec_bit": "dec_bit",
        },
    )

    compiled = tb.compile(backend=args.backend)
    bers: list[float] = []
    for snr_db in (-2.0, 0.0, 2.0, 4.0, 6.0):
        res = compiled.run(
            instances=args.instances,
            cycles=args.cycles,
            seed=args.seed,
            runtime_params={"chan": awgn_llr_thresholds(snr_db)},
        )
        m = res.actor_metrics["chan"]
        total = max(1, m["total_bits"])
        errs = m["bit_errors"]
        ber = errs / total
        bers.append(ber)
        print(
            f"Eb/N0={snr_db:+4.1f} dB | bits={total:,} | errors={errs:,} | "
            f"BER={ber:.4e} | time={res.elapsed_ms:.2f} ms"
        )

    assert bers[-1] < bers[0], f"Expected BER to decrease with SNR, got {bers}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
