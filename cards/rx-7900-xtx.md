---
card: RX 7900 XTX 24GB
baseline: 101.0
mtp: 123.9
n-max: 2
acceptance: 0.70
build: stock
by: "[@revre73](https://github.com/revre73)"
---
UD-IQ4_XS (unsloth GGUF, 2 shards), 131,072 window, q4_0 KV cache, llama.cpp b12966-8c5da94e7 (unsloth build), Windows/ROCm, 22.4 GB VRAM in use, `probe.py` unchanged at 7f8c075, median of 3 runs after a warmup, both arms `--parallel 1`. The embedding layer stays on CPU (`-ot per_layer_token_embd=CPU`, mmap/lazy load) because the machine has 16 GB of system RAM. Single runs: 94.1 / 101.0 / 103.4 off, 115.8 / 123.9 / 126.0 on. Whether `-bs` was on isn't noted.
