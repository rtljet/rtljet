# Example 02 — Streaming CRC64 with Backpressure & Ordered Comparison

Companion project for the homepage example and [Bench Verification Guide](https://rtljet.com/guide/verify-guide).

> **GPU Required (`mode="word"`)**: This example uses `drive_stream` + `align="ordered"` (`StreamDriverIR`), which currently targets the NVIDIA GPU `word` backend. Running with `--backend cpu` fails fast by design with `RTLJ_CPU_UNSUPPORTED_FEATURE: StreamDriverIR is GPU-only on backend='cpu'`.
>
> **No NVIDIA GPU?** You can still validate the SystemVerilog `-F` filelist offline:
> ```bash
> rtljet inspect -F rtl/crc64_ip.f --top crc64_stream --frontend slang
> ```
> For full end-to-end CPU-only runnable examples, run [`01_counter_first_bench`](../01_counter_first_bench/), [`03_apb3_sram_bfm`](../03_apb3_sram_bfm/), or [`04_viterbi_snr_sweep`](../04_viterbi_snr_sweep/).

## Quick Run (NVIDIA GPU)

```bash
python bench.py --backend gpu --instances 4096 --frames 8
```
