"""RTLJet Standard Verification Library (`rtljet.stdlib`).

Provides GPU/CPU 0-Diff standard protocol BFMs, `@seq_helper` master coroutines,
canonical port-mapping builders, and anti-vacuity protocol check attachements for:
- `sram`: Synchronous SRAM slave responder (1..4 cycle read pipeline, optional byte strobes)
- `scoreboard`: Passive (`drive_ports={}`) circular-buffer FIFO scoreboard & valid/ready checks
- `apb3`: AMBA APB3 (and APB4 `PSTRB`) 32/64-bit master helpers & slave memory BFM
- `axi4_lite`: AMBA AXI4-Lite 5-channel decoupled 32/64-bit master helpers & slave memory BFM
- `axi4_stream`: AMBA AXI4-Stream Source/Sink BFMs & frame/sideband protocol checks
"""

from __future__ import annotations

from rtljet.stdlib import apb3, axi4_lite, axi4_stream, scoreboard, sram
from rtljet.stdlib.apb3 import (
    apb3_master_ports,
    apb3_ports,
    apb_poll,
    apb_read,
    apb_read64,
    apb_read64_strb,
    apb_read_strb,
    apb_write,
    apb_write64,
    apb_write64_strb,
    apb_write_strb,
    attach_apb3_protocol_checks,
    make_apb3_slave_mem_bfm,
)
from rtljet.stdlib.axi4_lite import (
    attach_axi4_lite_protocol_checks,
    axi4_lite_master_ports,
    axi4_lite_ports,
    axil_read,
    axil_read64,
    axil_write,
    axil_write64,
    axil_write64_skewed,
    axil_write_skewed,
    make_axi4_lite_slave_bfm,
)
from rtljet.stdlib.axi4_stream import (
    attach_axis_protocol_checks,
    axis_ports,
    make_axis_sink_bfm,
    make_axis_source_bfm,
)
from rtljet.stdlib.scoreboard import (
    attach_valid_ready_checks,
    make_fifo_scoreboard_bfm,
    scoreboard_ports,
)
from rtljet.stdlib.sram import (
    attach_sram_protocol_checks,
    make_sync_sram_bfm,
    sram_ports,
)

__all__ = [
    "apb3",
    "apb3_master_ports",
    "apb3_ports",
    "apb_poll",
    "apb_read",
    "apb_read64",
    "apb_read64_strb",
    "apb_read_strb",
    "apb_write",
    "apb_write64",
    "apb_write64_strb",
    "apb_write_strb",
    "attach_apb3_protocol_checks",
    "attach_axi4_lite_protocol_checks",
    "attach_axis_protocol_checks",
    "attach_sram_protocol_checks",
    "attach_valid_ready_checks",
    "axi4_lite",
    "axi4_lite_master_ports",
    "axi4_lite_ports",
    "axi4_stream",
    "axil_read",
    "axil_read64",
    "axil_write",
    "axil_write64",
    "axil_write64_skewed",
    "axil_write_skewed",
    "axis_ports",
    "make_apb3_slave_mem_bfm",
    "make_axi4_lite_slave_bfm",
    "make_axis_sink_bfm",
    "make_axis_source_bfm",
    "make_fifo_scoreboard_bfm",
    "make_sync_sram_bfm",
    "scoreboard",
    "scoreboard_ports",
    "sram",
    "sram_ports",
]
