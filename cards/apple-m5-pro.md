---
card: Apple M5 Pro 48GB
baseline: 62.9
mtp: 80.2
n-max: 2
acceptance: 0.76
build: stock
by: "[@unfinishedlumen](https://x.com/unfinishedlumen)"
---
OBLITERATED Q4_K_M (dmognie community quant of Qwen4-35B-A3B) with Unsloth's separate MTP Q8_0 head loaded via -md, 131,072 window, f16 cache, llama.cpp commit 7a7142b (local master build, llama-server 1.1.1-dev), macOS 27.2.1 / Metal, both arms --parallel 1 --fit off -fa on -ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU, probe.py unchanged, median of 5 runs after a warmup. The MTP-off arm is the same command with --spec-type none and no -md. Whether `-bs` was on and the memory in use aren't noted.
