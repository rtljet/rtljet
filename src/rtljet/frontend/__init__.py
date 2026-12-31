"""Verilog/SystemVerilog frontend: synthesis ingestion, filelists, and pre-compile inspection."""

from __future__ import annotations

from rtljet.frontend.inspect import InspectReport, inspect_design, inspect_netlist
from rtljet.frontend.yosys import FrontendSynthesisError

__all__ = [
    "FrontendSynthesisError",
    "InspectReport",
    "inspect_design",
    "inspect_netlist",
]
