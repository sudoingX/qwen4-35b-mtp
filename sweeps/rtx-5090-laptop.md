# RTX 5090 laptop: sweeps and studies

Deep dives for Qwen4-35B-A3B MTP on the RTX 5090 Laptop GPU (24 GB). The row and footnote live in the main [speed table](../README.md#speed-table).

Setup for every section: my RTX 5090 laptop (llama.cpp sees 23,981 MiB), Linux/CUDA, llama.cpp b13005 (`0a069810e`) unless the section says otherwise, unsloth UD-IQ4_XS. The desktop runs on the integrated GPU, so the 5090 holds nothing else (16 MiB in use with the server stopped). Measured Dec 6 and Dec 8 2026.

### RTX 5090 laptop 24GB: serve.sh A/B, MTP off against MTP on
*by [@sudoingX](https://x.com/sudoingX)*

`./serve.sh --no-mtp`, then `./serve.sh` (the fast preset: 131,072 window, f16 cache), with `probe.py` against each: the is_prime chat, greedy, 512 tokens out, one warmup and then 3 runs, decode from the server's timings. VRAM from `nvidia-smi` after serve.sh's first request.

| arm | run 1 | run 2 | run 3 | median | drafts accepted | VRAM |
|---|---|---|---|---|---|---|
| MTP off | 132.54 | 134.04 | 134.04 | 134.0 | | 22,578 MiB |
| **MTP n-max 2** | 209.29 | 212.71 | 216.73 | **212.7** | 317/387 = 82% | 23,876 MiB |

- **+59% (1.59x)** at the same window and cache. The 3090's +45% ran on b12974 at an 8K window, so the gap between the two cards isn't the card alone.
- MTP takes 1,298 MiB of VRAM at this window, against 776 MiB at an 8K window on the 3090, so its cost grows with the window.
- Deeper in the window, MTP off and on, on both builds: [128K deep, 109.3 to 185.0 tok/s](#rtx-5090-laptop-24gb-128k-deep-1093-to-1850-toks).

### RTX 5090 laptop 24GB: `long` steps itself down to 270,336
*by [@sudoingX](https://x.com/sudoingX)*

`./serve.sh long` asks for 278,528 with a q4_0 cache and MTP on, the validated ceiling on the 3090. The laptop has a little less VRAM to give, and serve.sh walked the window down on its own:

| window | what happened |
|---|---|
| 278,528 | loaded, but MTP's 64 MiB h_nextn buffer didn't fit, and llama.cpp moved those rows to system RAM, so serve.sh stopped it |
| 274,432 | loaded and passed `/health`, then died on the first request (`cublasCreate_v2`: the resource allocation failed) |
| **270,336** | served, 23,942 MiB in use |

`probe.py` at 270,336: 206.01 / 211.98 / 212.19 tok/s, median **212.0**, 318/383 = 83% of drafts accepted. At shallow depth the q4_0 cache with MTP runs as fast as f16 with MTP (212.7).

Both failure modes showed up on real hardware: the MTP buffer landing in system RAM at load, and the load that passes `/health` and dies on its first request. A launcher that only waits for `/health` would have handed you the 274,432 server.

### RTX 5090 laptop 24GB: llama.cpp master and `-bs`, 218.5 to 241.4 tok/s with MTP on
*by [@sudoingX](https://x.com/sudoingX)*

Two builds: b13005 (`0a069810e`, Dec 5) and master `de96f03` (Dec 8, b13085 plus 10 commits), which adds two Qwen4 kernel fusions, [#33707](https://github.com/ggml-org/llama.cpp/pull/33707) and [#33868](https://github.com/ggml-org/llama.cpp/pull/33868). Six `serve.sh` starts back to back (fast preset: 131,072 window, f16 cache), `probe.py` after each, the is_prime chat, greedy, 512 tokens out, median of 3 runs after a warmup.

| start | llama.cpp | sampling | MTP | runs (tok/s) | median | drafts accepted | VRAM |
|---|---|---|---|---|---|---|---|
| 1 | b13005 | CPU (`--no-bs`) | off | 135.61 / 137.36 / 137.71 | 137.4 | | 22,577 MiB |
| 2 | b13005 | CPU (`--no-bs`) | n-max 2 | 218.46 / 217.69 / 218.72 | 218.5 | 317/387 = 82% | 23,875 MiB |
| 3 | master | GPU (`-bs`) | off | 147.22 / 146.78 / 146.53 | 146.8 | | 22,577 MiB |
| 4 | master | GPU (`-bs`) | n-max 2 | 241.35 / 243.76 / 240.15 | **241.4** | 316/389 = 81% | 23,875 MiB |
| 5 | master | GPU (`-bs`) | n-max 2 | 239.02 / 240.31 / 239.92 | 239.9 | 316/389 = 81% | 23,875 MiB |
| 6 | b13005 | CPU (`--no-bs`) | n-max 2 | 216.44 / 216.02 / 216.14 | 216.1 | 317/387 = 82% | 23,875 MiB |

- Starts 3 and 4 are the speed-table row: +64% (1.64x) from MTP on master with `-bs`.
- Starts 1 and 2 re-run the Dec 6 row's exact commands: 137.4 to 218.5 (+59%, the Dec 6 row was 134.0 to 212.7).
- Master with `-bs` over b13005 with MTP on: +10.5% (start 2 to 4) and +11.0% in the reverse order (6 to 5). With MTP off: +6.8% (1 to 3).
- Every start answered a tool-call request (`get_weather`, `{"city":"Bangkok"}`) and kept serving.

To split the build from `-bs`, a second A/B with my own client: the is_prime chat and a prose prompt, both greedy, plus the prose prompt at Qwen's sampling (temp 1.0, top-p 0.95, top-k 20, seed 42), 512 tokens out, median of 3 runs each, `-t 8`. The arms ran in this order, and b13005 drifted 3.6% on heat between its first and last arm, so read neighbours or the means.

| arm | is_prime | prose | prose, sampled |
|---|---|---|---|
| b13005 | 221.9 | 179.3 | 175.0 |
| master | 230.9 | 184.5 | 181.1 |
| master `-bs` | **244.0** | **195.3** | **190.6** |
| master `-bs`, n-max 3 | 231.8 | 173.6 | 152.1 |
| b13005 `-bs` | 230.8 | 182.6 | 177.7 |
| master `-bs` (again) | 238.5 | 193.1 | 188.0 |
| b13005 (again) | 214.0 | 174.3 | 170.8 |

- The build alone is worth 3-4% (+4.0%, +2.8% and +3.5% on master's first arm), `-bs` alone 5-6% on either build, and together about 10% on all three prompts: 218.0 to 241.3, 176.8 to 194.2 and 172.9 to 189.3 tok/s (means of the two arms each).
- **Same text:** every n-max 2 arm, both builds, with and without `-bs`, gave byte-identical output per prompt, the seeded sampled one included, and drafts were accepted at the same rates (82% / 55% / 53%).
- **n-max 3 still loses** on master: -3.9% on is_prime, -10.6% on prose and -19.6% at Qwen's sampling, where its depth-3 acceptance falls to 33%.
- **Tool calls with `-bs`:** a request with tools carries a grammar, and llama.cpp turns backend sampling off for that request by itself (it logs `backend sampling is not compatible with grammar, disabling`), so it samples on the CPU at the usual speed.
- **The power cap is the next wall:** during decode the GPU draws 165-169 W against the laptop's 175 W limit and reports the power cap as its throttle reason.

### RTX 5090 laptop 24GB: ten more flags on b13005, one helped
*by [@sudoingX](https://x.com/sudoingX)*

b13005, MTP n-max 2, 131,072 window, f16 cache, one flag changed per arm, the same client as above (is_prime and prose, greedy, median of 3 runs). The control ran first and last and moved 0.4%.

| arm | is_prime | prose | vs control | drafts accepted (is_prime / prose) |
|---|---|---|---|---|
| control (mean of 2) | 221.6 | 176.6 | | 82% / 55% |
| `-bs` | **231.6** | **186.1** | **+4.5% / +5.4%** | 82% / 55% |
| `-t 1` | 222.0 | 176.3 | +0.2% / -0.2% | 82% / 55% |
| `-t 4` | 217.4 | 176.8 | -1.9% / +0.2% | 82% / 55% |
| `GGML_CUDA_GRAPH_OPT=1` | 215.5 | 173.3 | -2.8% / -1.8% | 82% / 55% |
| `--poll 100` | 215.3 | 174.0 | -2.9% / -1.5% | 82% / 55% |
| n-max 1 | 186.4 | 171.4 | -15.9% / -2.9% | 97% / 74% |
| n-max 3 | 211.3 | 161.4 | -4.6% / -8.6% | 67% / 42% |
| n-max 4 | 206.0 | 149.7 | -7.1% / -15.2% | 54% / 31% |
| n-max 3, `--spec-draft-p-min 0.7` | 173.0 | 137.8 | -21.9% / -22.0% | 86% / 87% |
| n-max 4, `--spec-draft-p-min 0.7` | 171.5 | 135.2 | -22.6% / -23.4% | 83% / 81% |

- Only `-bs` beat the control. p-min stops drafting early, which lifts acceptance and costs a fifth of the speed.
- Thread count and polling don't help: the CPU only reads a few rows of the n-gram table per token.

### RTX 5090 laptop 24GB: 128K deep, 109.3 to 185.0 tok/s
*by [@sudoingX](https://x.com/sudoingX)*

Both builds, MTP off and on, from 1K to 130,816 deep in the fast preset's window (131,072, f16 cache). Each arm is a fresh `serve.sh` start (`--no-bs` on b13005, `-bs` on master), then two passes of a client that sends real llama.cpp source as the prompt (the b13005 tree, tokenized, each depth a prefix of the next), greedy, 256 tokens out, prompt cache off. Decode and prefill come from the server's timings. The arms ran in this order: master with MTP, master, b13005 with MTP, b13005, master with MTP again. The two master + MTP arms are pooled (4 passes), and the second one ran 0.6-2.3% slower.

Decode, tok/s:

| depth | b13005, MTP off | b13005, MTP | master `-bs`, MTP off | master `-bs`, MTP | drafts accepted (master, MTP) |
|---|---|---|---|---|---|
| 1,024 | 134.3 | 201.0 | 142.6 | **223.8** | 74% |
| 8,192 | 131.8 | 170.2 | 140.4 | **188.4** | 59% |
| 32,768 | 126.5 | 191.7 | 134.9 | **221.3** | 83% |
| 65,536 | 119.4 | 184.5 | 127.3 | **198.9** | 76% |
| 130,816 | 109.3 | 165.5 | 116.1 | **185.0** | 81% |

Prefill on master with `-bs`:

| depth | time, MTP off | time, MTP | rate, MTP off | rate, MTP |
|---|---|---|---|---|
| 1,024 | 0.31 s | 0.35 s | 3,342 tok/s | 2,999 tok/s |
| 8,192 | 1.72 s | 1.82 s | 4,763 tok/s | 4,493 tok/s |
| 32,768 | 7.52 s | 8.03 s | 4,360 tok/s | 4,080 tok/s |
| 65,536 | 15.03 s | 16.09 s | 4,362 tok/s | 4,073 tok/s |
| 130,816 | 31.60 s | **34.22 s** | 4,139 tok/s | **3,823 tok/s** |

- **130,816 deep:** master with `-bs` and MTP decodes 185.0 tok/s, 1.69x b13005 without MTP (109.3) and +11.8% over b13005 with MTP (165.5), and prefills the 130,816 tokens in 34.2 s.
- **MTP's gain holds with depth:** 1.34-1.64x on master and 1.29-1.55x on b13005, above the 3090's 1.36-1.39x on f16 (b12974).
- **The build and `-bs`:** +6-7% at every depth with MTP off and +8-15% with MTP on.
- **The 8K dip is the text:** that stretch of source accepted 59% of drafts on both builds, against 74-83% at the other depths, so MTP's gain follows the text more than the depth.
- **Prefill:** MTP costs 5.7-7.6% of it from 8K deep on (7.6% at 130,816), and master prefills about 2% faster than b13005 from 8K on. A 1K prompt is too short for a steady rate.
- **Greedy text deep in the window isn't bit-exact across setups:** every arm's passes ended on the same text, and so did the two master + MTP arms, but on each build MTP on and off ended differently at every depth, and the two builds ended differently from 32,768 deep (compared on the last 160 characters of each answer). Most likely near-tie tokens flipping on small float differences between kernels. The three chat prompts above stay byte-identical across both builds and `-bs`.
- **VRAM and power:** 23,875 to 23,935 MiB with MTP and 22,577 to 22,621 MiB without, from 1K to 130,816 deep, out of the 23,981 MiB llama.cpp sees, and the GPU averaged 167.5 W while busy (max 172.1 W) against its 175 W cap.
