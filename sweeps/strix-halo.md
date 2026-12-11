# Radeon 8060S (Strix Halo, 128 GB): sweeps and studies

Deep dives for Qwen4-35B-A3B MTP on my Framework Desktop, the Ryzen AI Max+ 395 with the Radeon 8060S iGPU and 128 GB of LPDDR5X-8000 shared between CPU and GPU (256 GB/s on paper). The row and footnote live in the main [speed table](../README.md#speed-table).

Setup for every section: Linux (Ubuntu 24.04, kernel 7.0), llama.cpp b13085 (`aa16847d7`) built twice, Vulkan on Mesa 25.2.8 RADV and HIP on ROCm 7.2.1 (gfx1151, rocWMMA flash attention), unsloth **Q8_0** (not the UD-IQ4_XS of the 24 GB rows, with 128 GB there's no reason to shrink it, see [why Q8_0](#radeon-8060s-128gb-why-q8_0)), f16 cache, and the `performance` platform profile with the GPU clock pinned high, except in the power table, which tests each state. The box boots with `ttm.pages_limit=30146560`, which lets the GPU address 115 GiB of the RAM. Measured Dec 8 2026.

**Dec 10, patched llama.cpp:** the same box and Q8_0 run 102.9 tok/s in one chat and 97.93 tok/s 1M tokens deep on a llama.cpp branch with new Vulkan kernels for Qwen4, everything below is stock b13085. The branch, its switches and the numbers: [strix-halo/](../strix-halo/README.md).

To run it on a Strix Halo (the Vulkan packages on mine are libvulkan-dev, glslc and spirv-headers):

```bash
git clone https://github.com/sudoingX/qwen4-35b-mtp && cd qwen4-35b-mtp
git clone --branch b13085 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_VULKAN=ON
cmake --build llama.cpp/build -j --target llama-server
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir qwen4
LLAMA_SERVER=llama.cpp/build/bin/llama-server ./serve.sh --n-max 3 --model qwen4/Q8_0
```

In a second terminal `python3 probe.py` gives the speed-table number and `python3 depth.py 131072` a row of the depth ladder, with the prompt taken from that same b13085 tree. Newer llama.cpp works too, it just sends a different prompt. The power state is worth 1.5% decode at depth 0 and 3.3% at 32K deep over `balanced`: `powerprofilesctl set performance` and `echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level` (card1 on mine), and `balanced` and `auto` put it back.

### Radeon 8060S 128GB: serve.sh A/B, MTP off against MTP on
*by [@sudoingX](https://x.com/sudoingX)*

`./serve.sh --no-mtp`, then `./serve.sh --n-max 3` (the fast preset: 131,072 window, f16 cache, `-bs` on), with `probe.py` against each: the is_prime chat, greedy, 512 tokens out, one warmup and then 3 runs, decode from the server's timings. `LLAMA_SERVER` points at the Vulkan build and `QWEN4_MODEL` at the Q8_0. GPU memory is the amdgpu GTT in use after serve.sh's first request. The other arms ran in the same sitting, minutes apart.

| arm | run 1 | run 2 | run 3 | median | drafts accepted | GTT |
|---|---|---|---|---|---|---|
| MTP off | 45.01 | 45.39 | 45.39 | 45.4 | | 39.01 GiB |
| **MTP n-max 3** | 77.19 | 77.58 | 78.65 | **77.6** | 84% | 40.71 GiB |
| MTP n-max 2 (serve.sh default) | 73.35 | 72.86 | 72.86 | 72.9 | 88% | 40.71 GiB |
| MTP n-max 3, `--no-bs` | 77.10 | 77.40 | 78.52 | 77.4 | 84% | 40.70 GiB |
| MTP off, `--no-bs` | 45.36 | 45.37 | 45.38 | 45.4 | | 39.00 GiB |

All numbers in tok/s.

- **+71% (1.71x)** at the same window and cache, and n-max 3 beats serve.sh's default of 2 by 6.4%.
- **`-bs` is worth nothing here,** 45.4 tok/s with and without it, and 77.6 against 77.4 with MTP, where it gave the RTX 5090 laptop 5-6%. Sampling on the CPU is a small share of a 22 ms token.
- MTP takes 1.70 GiB of GPU memory at this window.
- GTT counts the GPU's share only. The n-gram table and token embeddings stay in system RAM, 20.8 GiB more at Q8_0, so the model takes 61.0 GiB of the box at this window, measured in [the whole 1M window](#radeon-8060s-128gb-the-whole-1m-window-on-the-gpu).
- **The CUDA fusions don't apply here:** master's two Qwen4 fusions ([#33707](https://github.com/ggml-org/llama.cpp/pull/33707), [#33868](https://github.com/ggml-org/llama.cpp/pull/33868)) only touch the CUDA backend, so they change nothing on Vulkan.

### Radeon 8060S 128GB: the whole 1M window on the GPU
*by [@sudoingX](https://x.com/sudoingX)*

Qwen4-35B-A3B's native window is 1,048,576 tokens, and here the whole of it fits on the GPU at Q8_0 with an f16 cache and MTP on, no expert layers in system RAM. `./serve.sh --ctx 1048576 --no-mtp`, then `./serve.sh --ctx 1048576 --n-max 3`, same probe:

| arm | run 1 | run 2 | run 3 | median | drafts accepted | GTT |
|---|---|---|---|---|---|---|
| MTP off | 44.67 | 45.51 | 45.36 | 45.4 | | 63.22 GiB |
| **MTP n-max 3** | 77.79 | 77.96 | 78.08 | **78.0** | 84% | 68.95 GiB |

All numbers in tok/s.

- The full window with MTP takes 68.95 GiB of GTT, and the short-chat speed doesn't move from the 131,072 window (78.0 against 77.6 tok/s).
- **GTT is only the GPU's share.** llama.cpp keeps the n-gram table (`per_layer_token_embd`, 20,752 MiB at Q8_0) and the token embeddings (515 MiB) in system RAM by design, 20.8 GiB more out of the same 128 GB. Measured on Dec 10 with `serve.sh --n-max 3` and one short chat: the whole 1M window takes 89.4 GiB of RAM in all and leaves 30.8 GiB available of the 125.1 GiB Linux sees, and the 131,072 window takes 61.0 GiB and leaves 59.2 GiB.
- How much RAM the GPU may take is a kernel setting. Mine boots with `ttm.pages_limit=30146560` (115 GiB in 4 KiB pages), check yours with `cat /sys/class/drm/card*/device/mem_info_gtt_total` before asking for the full window.
- Skip `./serve.sh 1m` here: that preset is built for 24 GB cards and runs a q4_0 cache with 16 expert layers on the CPU, and `--ctx 1048576` on the fast preset keeps everything on the GPU at f16.

### Radeon 8060S 128GB: why Q8_0
*by [@sudoingX](https://x.com/sudoingX)*

Decode on this box is set by the bytes read per token, so I read them from the GGUF headers before pulling anything. unsloth keeps the always-active path (attention, linear attention, router, shared expert, output head) at 8-bit in every one of its quants and only shrinks the routed experts, so the quants sit closer together than their file sizes suggest:

| quant | file | read per token | ceiling at 256 GB/s |
|---|---|---|---|
| **Q8_0** | 59.99 GB | **3.610 GB** | **70.9 tok/s** |
| UD-Q6_K | 50.95 GB | 3.350 GB | 76.4 tok/s |
| UD-Q5_K_XL | 43.20 GB | 3.315 GB | 77.2 tok/s |
| UD-Q4_K_XL | 36.24 GB | 3.106 GB | 82.4 tok/s |
| UD-Q8_K_XL | 62.29 GB | 5.104 GB | 50.2 tok/s |

Q8_0 costs 16% of the ceiling against UD-Q4_K_XL and keeps the routed experts near lossless. UD-Q8_K_XL keeps attention and linear attention in BF16 and reads 41% more per token for it. Q8_0 also carries the MTP block inside the main file (0.915 GB), so the flags are the same as on the other cards.

### Radeon 8060S 128GB: Vulkan or HIP, and what more power buys
*by [@sudoingX](https://x.com/sudoingX)*

llama-bench, MTP off, f16 cache, flash attention on, 16 threads, 3 reps: pp512 and tg128 at depth 0 and 32,768. Watts are the amdgpu PPT sensor averaged over each run. The power states are the `balanced` and `performance` platform profiles, and on top of `performance` the GPU clock pinned with `power_dpm_force_performance_level high`.

| backend | power | pp512 | tg128 | pp512 at 32K | tg128 at 32K | avg W |
|---|---|---|---|---|---|---|
| HIP | balanced | 1,198.24 | 40.38 | 727.24 | 34.16 | 86.0 |
| Vulkan | balanced | 1,114.92 | 45.04 | 730.12 | 39.95 | 86.6 |
| HIP | performance | 1,226.59 | 40.40 | 753.77 | 34.19 | 110.7 |
| Vulkan | performance | 1,132.30 | 45.03 | 739.21 | 40.53 | 106.8 |
| **Vulkan** | **performance + clock high** | 1,125.73 | **45.73** | **772.17** | **41.27** | 110.1 |

All numbers in tok/s.

- **Vulkan decodes 11.5% faster** at depth 0 and 17% faster 32K deep, and HIP prefills 7-8% faster at depth 0 and lands within 2% at 32K, so every other server in this doc runs on Vulkan.
- **ROCm works with the same scripts.** On Dec 9 `serve.sh` on the HIP build ran 40.7 tok/s with MTP off and 73.2 with n-max 3 (1.80x, 83% of drafts accepted), and `depth.py` 32K deep gave 34.23 and 66.37 tok/s. A Vulkan `serve.sh` start in the same sitting (1M window, MTP n-max 3) ran 75.5 tok/s on `probe.py` and 76.92 tok/s 32K deep, so Vulkan stays ahead, most of all deep in the window.
- **The performance profile adds 20-25 W and moves decode by 0.0% at depth 0** (Vulkan 45.04 to 45.03 tok/s, HIP 40.38 to 40.40) and 1.5% at 32K on Vulkan, the GPU mostly waits on memory, not on its clock. Pinning the clock on top buys 1.6% decode and 4.5% prefill 32K deep for about 3 W more.
- 45.73 tok/s is 64.5% of the 70.9 tok/s ceiling, so there's room left that MTP and kernel work can go after.

### Radeon 8060S 128GB: n-max 3 wins here
*by [@sudoingX](https://x.com/sudoingX)*

`probe.py` (the is_prime chat, greedy, 512 tokens out, one warmup and 3 runs) against one server per n-max, 131,072 window, Vulkan, sampling on the CPU, llama-server started directly:

```bash
llama-server -m qwen4/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -ngl 99 -fa on -c 131072 -ctk f16 -ctv f16 --parallel 1 --fit off -t 16 --jinja \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

MTP off swaps the two spec flags for `--spec-type none`.

| arm | run 1 | run 2 | run 3 | median | drafts accepted |
|---|---|---|---|---|---|
| MTP off | 44.81 | 44.82 | 44.83 | 44.8 | |
| n-max 1 | 61.71 | 61.92 | 61.70 | 61.7 | 95% |
| n-max 2 | 71.38 | 72.19 | 71.87 | 71.9 | 90% |
| **n-max 3** | 74.42 | 74.81 | 75.62 | **74.8** | 83% |
| n-max 4 | 77.39 | 72.58 | 73.75 | 73.8 | 76% |
| n-max 5 | 74.51 | 72.79 | 71.76 | 72.8 | 71% |

All numbers in tok/s.

- **n-max 3 wins on this box,** where n-max 2 won on both CUDA cards, so pass `--n-max 3` to `serve.sh` on a Strix Halo.
- n-max 4 had the best single run (77.39 tok/s) and the widest spread, its acceptance falls to 76%.
- These runs land under the serve.sh arms (74.8 against 77.6 tok/s at n-max 3, 44.8 against 45.4 with MTP off) and I haven't found why, so compare inside a section.

### Radeon 8060S 128GB: depth ladder to 1M, MTP against base
*by [@sudoingX](https://x.com/sudoingX)*

One server per arm with the full 1,048,576 window, and at each depth MTP n-max 3 and MTP off ran back to back, so clock and heat drift hit both alike. Each request is the one [`depth.py`](../depth.py) sends: llama.cpp's source at b13085 fed as token ids up to the depth, 256 tokens out, greedy, prompt cache off, every token clocked as it streams (the client clock agreed with the server's timings within 0.03 tok/s). Vulkan, f16 cache, sampling on the CPU, the n-max section's command with `-c 1048576`.

| depth | MTP off | MTP n-max 3 | speedup | drafts accepted | first token, off / on |
|---|---|---|---|---|---|
| 1,024 | 44.30 | 72.96 | 1.65x | 81% | 1.1 / 1.2 s |
| 8,192 | 42.49 | 62.36 | 1.47x | 67% | 8.1 / 8.5 s |
| 32,768 | 40.26 | 77.35 | 1.92x | 98% | 35.8 / 37.9 s |
| 65,536 | 37.98 | 66.32 | 1.75x | 84% | 78.2 / 83.3 s |
| 131,072 | 33.69 | 64.54 | 1.92x | 90% | 2.9 / 3.2 min |
| 262,144 | 28.01 | 52.59 | 1.88x | 86% | 7.3 / 7.9 min |
| 524,288 | 21.37 | 45.22 | 2.12x | 99% | 18.1 / 20.2 min |
| **1,048,064** | **14.46** | **33.26** | **2.30x** | 98% | 47.4 / 53.5 min |

Decode in tok/s.

- **MTP pays more the deeper the window gets.** MTP off loses 67% from 1K to 1M deep (44.30 to 14.46 tok/s), MTP on loses 54% (72.96 to 33.26).
- **Each depth is one request on a different stretch of code,** so acceptance moves with the text (67% to 99%). The 524,288 and 1,048,064 cells drew 98-99%, which flatters MTP there, and about 1.9x from 128K to 256K deep at 86-90% acceptance is the safer read.
- MTP costs 5-11% of prefill: 748.9 against 682.7 tok/s at 131,072 deep, 368.4 against 326.6 at 1M.
- `depth.py` sends the ladder's prompt token for token (1,209,886 tokens checked), and on the ladder's own server on Dec 9 it gave 73.31 and 77.32 tok/s at 1K and 32K deep, against 72.96 and 77.35 in the table, with the same drafts accepted.
- Deep prefill draws 118-133 W. A full 1M prompt takes 47.4 minutes to the first token without MTP and 53.5 with it.

