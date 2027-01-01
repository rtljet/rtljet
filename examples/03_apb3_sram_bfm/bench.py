"""Example 03: APB4 @sequencer master + reactive slave BFM via rtljet.stdlib."""

from __future__ import annotations

import argparse
from pathlib import Path

from rtljet import Bench, check_eq, sequencer, stdlib, u1, u8, u32

HERE = Path(__file__).resolve().parent

DRV_PORTS, OBS_PORTS = stdlib.apb3_master_ports(
    addr_width=32, data_width=32, has_pstrb=True, has_pslverr=True
)


@sequencer(name="Apb4MasterSeq", drive_ports=DRV_PORTS, observe_ports=OBS_PORTS)
async def apb4_master(bus) -> None:
    await stdlib.apb_write_strb(bus, u32(0x08), u32(0x1122_3344), u8(0xF))
    check_eq(bus.pslverr, u1(0), "wr_full_ok")
    await stdlib.apb_write_strb(bus, u32(0x08), u32(0x00AA_00BB), u8(0x5))
    check_eq(bus.pslverr, u1(0), "wr_strb_ok")
    got: u32 = await stdlib.apb_read_strb(bus, u32(0x08))
    check_eq(got, u32(0x11AA_33BB), "rd_masked_match")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify APB4 bus using rtljet.stdlib.")
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--instances", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tb = Bench(
        sources=[HERE / "rtl" / "apb4_passthru.sv"],
        top="apb4_passthru",
        reset_port="rst_n",
        reset_active_low=True,
        reset_cycles=2,
        stop_on_all_done=True,
    )
    tb.attach(
        apb4_master,
        name="master",
        ports=stdlib.apb3_ports("m_", has_pstrb=True, has_pslverr=True),
    )
    tb.attach(
        stdlib.make_apb3_slave_mem_bfm(
            depth=16, wait_cycles=1, has_pstrb=True, has_pslverr=True
        ),
        name="slave",
        ports=stdlib.apb3_ports("s_", has_pstrb=True, has_pslverr=True),
    )
    stdlib.attach_apb3_protocol_checks(
        tb, prefix="s_", has_pstrb=True, has_pslverr=True, name_prefix="apb4"
    )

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
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
