# Example 03 — APB4 `@sequencer` Master + Reactive Slave BFM (`rtljet.stdlib`)

Companion project for [`@bfm` & `@sequencer`](https://rtljet.com/guide/actors-bfm-sequencer) and [`rtljet.stdlib`](https://rtljet.com/guide/stdlib).

## Quick Run

```bash
# Local Verilator CPU bring-up (no GPU required)
python bench.py --backend cpu --instances 16 --cycles 64

# Scale to 16,384 parallel seeds on GPU (0-Diff identical)
python bench.py --backend gpu --instances 16384 --cycles 64
```
