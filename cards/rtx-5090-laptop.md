---
card: RTX 5090 laptop 24GB
baseline: 146.8
mtp: 241.4
n-max: 2
acceptance: 0.81
build: stock
by: "[@sudoingX](https://x.com/sudoingX)"
---
UD-IQ4_XS, 131,072 window, f16 cache, llama.cpp master de96f03 (Dec 8 2026) with `-bs` in both arms, Linux/CUDA, VRAM 22,577 MiB off / 23,875 MiB on, `probe.py` median of 3 runs after a warmup, both arms started by `serve.sh` (`--no-mtp` and the default). On b13005 without `-bs` the same pair was 134.0 / 212.7 on Dec 6 and 137.4 / 218.5 on Dec 8.
