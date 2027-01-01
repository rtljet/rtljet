# Example 04 — Compile-Once Wireless AWGN SNR Sweep (`runtime_params`)

Companion project for [Wireless / DSP & Zero-Recompilation SNR Sweeps](https://rtljet.com/guide/wireless-dsp).

## Quick Run

```bash
# Local Verilator CPU verification (no GPU required)
python bench.py --backend cpu --instances 32 --cycles 300

# Scale to 16,384 parallel seeds on GPU (single compile across all 5 SNR points)
python bench.py --backend gpu --instances 16384 --cycles 600
```
