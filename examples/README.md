# RTLJet Runnable Examples (`examples/`)

Self-contained, CI-verified projects matching the tutorials at [https://rtljet.com](https://rtljet.com).

| Example | Features Demonstrated | Backends | Quick Run |
| :--- | :--- | :---: | :--- |
| [`01_counter_first_bench`](01_counter_first_bench/) | First `Bench`, `@ref_model`, `assert_always`, `cover`, bug inject + `.repro()` VCD | CPU & GPU | `python examples/01_counter_first_bench/bench.py --backend cpu` |
| [`02_crc64_stream`](02_crc64_stream/) | `-F` filelist + `frontend="slang"`, `drive_stream` backpressure, `align="ordered"`, `prev()` | GPU (`word`) | `python examples/02_crc64_stream/bench.py --backend gpu` |
| [`03_apb3_sram_bfm`](03_apb3_sram_bfm/) | `rtljet.stdlib` APB4 `@sequencer` master + reactive slave BFM + protocol checks | CPU & GPU | `python examples/03_apb3_sram_bfm/bench.py --backend cpu` |
| [`04_viterbi_snr_sweep`](04_viterbi_snr_sweep/) | `Bench.compile()`, `runtime_params`, `record_metric()` compile-once AWGN BER sweep | CPU & GPU | `python examples/04_viterbi_snr_sweep/bench.py --backend cpu` |
