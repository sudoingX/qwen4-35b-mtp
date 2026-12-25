---
card: Intel Arc B390 64GB (iGPU)
baseline: 29.3
mtp: 52.4
n-max: 2
acceptance: 0.81
build: patched
by: "[@synacktic](https://github.com/synacktic)"
---
UD-Q4_K_M (`unsloth/Qwen4-35B-A3B-GGUF@85a51187`), 262,144 window, f16 cache, [`synacktic/llama.cpp@503f993a3`](https://github.com/synacktic/llama.cpp/tree/503f993a3711c305a3565bfb939ce48e221d853d) (`b12885`, Vulkan fork with Xe3 kernels, fused MTP sync+draft, q4_K 98K MTP head, and `#33778` global `nextn.hnorm`), Linux/Vulkan (Mesa 26.3.1 ANV), GPU GTT 31,154 MiB off / 35,105 MiB on (10.73 GiB PLE n-gram table lazily mmap'd on NVMe via `-ot per_layer_token_embd=CPU`), `probe.py` unchanged at `b4cee9d`, median of 3 runs after a warmup, both arms launched directly with `--parallel 1 --fit off` (full flags and `n-max` sweep in [sweeps/intel-arc-b390.md](../sweeps/intel-arc-b390.md)).
