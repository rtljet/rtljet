# Example 01 — Your First RTLJet Bench (`counter`)

Self-contained companion project for the **Your First Bench in 10 Minutes** tutorial (`https://rtljet.com/guide/first-bench`).

## Quick Run

```bash
# 1. Local CPU bring-up (Verilator backend, no GPU required)
python bench.py --backend cpu --instances 4 --cycles 512

# 2. Scale to 16,384 parallel seeds on GPU (same testbench)
python bench.py --backend gpu --instances 16384 --cycles 512

# 3. Inject a corner-case bug, catch it on GPU, and export VCD + .tape v2
python bench.py --backend gpu --instances 16384 --cycles 512 --inject-bug
```
