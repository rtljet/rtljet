# Example 02 — Streaming CRC64 with Backpressure & Ordered Comparison

Companion project for the homepage example and [Bench Verification Guide](https://rtljet.com/guide/verify-guide).

Runs end-to-end on both **CPU (`--backend cpu`, Verilator)** and **NVIDIA GPU (`--backend gpu`, `mode="word"`)** with bit-exact 0-Diff parity for `drive_stream` (`StreamDriverIR`) and `compare(align="ordered")`.

## Quick Run (CPU — no GPU required)

```bash
python bench.py --backend cpu --instances 16 --frames 4
```

## Quick Run (NVIDIA GPU)

```bash
python bench.py --backend gpu --instances 4096 --frames 8
```
