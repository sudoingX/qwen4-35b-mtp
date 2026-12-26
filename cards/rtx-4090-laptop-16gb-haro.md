---
card: RTX 4090 laptop 16GB (Haro Engine, 80W cap)
baseline: 82.2
mtp: 181.9
n-max: 8
acceptance: 0.70
build: patched
by: "[@MuTheta_x](https://x.com/MuTheta_x)"
---
Qwen4-35B-A3B MIH1 kv=6 (11.72 GiB zero-LUT routed experts) + Q8_0 dense trunk + DFlash2 5L drafter (.vxdf), 65,536 window, q4_0 KV cache, [Haro Engine v1.0.0](https://github.com/MuThetaLabs/haro) (custom CUDA sm_89 runtime with Split-MoE host-RAM mirror, not stock llama.cpp), Windows/CUDA, enforced 80.000 W cap (1 Hz NVML, 0 breaches), VRAM 15.29 GiB off / 15.51 GiB on, `probe.py` median of 3 runs after warmup at `--parallel 1` (no draft: 78.60 / 83.40 / 82.20; DFlash2: 158.80 / 181.90 / 192.70; 70.2% acceptance; 0 B VRAM leak). Full 16/12/8 GiB laptop tiers and 250 W RTX 3090 companion reference (333.8 tok/s cold Run 1 with anti-replay disclosure) in [the sweep](../sweeps/rtx-4090-laptop-16gb-haro.md).
