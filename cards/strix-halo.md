---
card: Radeon 8060S 128GB (Strix Halo)
baseline: 45.4
mtp: 77.6
n-max: 3
acceptance: 0.84
build: stock
by: "[@sudoingX](https://x.com/sudoingX)"
---
Framework Desktop, Ryzen AI Max+ 395, unsloth **Q8_0**, 131,072 window, f16 cache, llama.cpp b13085 (`aa16847d7`) on Vulkan (Mesa 25.2.8 RADV), Linux, `-bs` in both arms (worth nothing here), platform profile `performance` with the GPU clock pinned high, GTT 39.01 GiB off / 40.71 GiB on plus 20.8 GiB of n-gram table and token embeddings in system RAM, `probe.py` median of 3 runs after a warmup, both arms started by `serve.sh` (`--no-mtp` and `--n-max 3`). The full 1,048,576 window fits on the GPU too: 45.4 / 78.0 tok/s at 68.95 GiB of GTT, 89.4 GiB of RAM in all.
