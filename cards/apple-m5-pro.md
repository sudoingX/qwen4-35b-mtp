---
card: Apple M5 Pro 48GB
baseline: 62.9
mtp: 80.2
n-max: 2
acceptance: 0.76
build: stock
by: "[@unfinishedlumen](https://x.com/unfinishedlumen)"
---
[OBLITERATED Q4_K_M](https://huggingface.co/dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF/blob/6a04ed5bc9d472aec0bd130ad5d40d6bc7143d66/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf) (dmognie community quant of Qwen4-35B-A3B) with Unsloth's separate [MTP Q8_0 head](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/93903a4ac761af2b3f55e5f42e42a5264031f542/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf) (the 4 Dec file, before Unsloth's 7 Dec MTP update) loaded via -md, 131,072 window, f16 cache, llama.cpp commit 7a7142b (local master build, llama-server 1.1.1-dev), macOS 27.2.1 / Metal, both arms --parallel 1 --fit off -fa on -ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU, `probe.py` unchanged at 0b2d2c3, median of 5 runs after a warmup. The MTP-off arm is the same command with --spec-type none and no -md. `-bs` was off in both arms (not passed, and this build defaults to off). Single runs, tok/s: MTP off 63.03, 63.00, 62.95, 62.81, 62.80; n-max 2 80.24, 80.65, 81.01, 79.51, 76.08 (307/405 drafts accepted in every run). Memory in use wasn't recorded.
