# Qwen4-35B-A3B MTP: up to 2x decode in llama.cpp, on your own hardware

Two llama.cpp flags turn on the multi-token-prediction head that already ships inside unsloth's Qwen4-35B-A3B GGUF. One chat on my RTX 5090 laptop went from 146.8 to 241.4 tok/s (+64%), on my RTX 3090 from 122.3 to 177.7 (+45%) and on my AMD Strix Halo (Radeon 8060S, Vulkan) from 45.4 to 77.6 (+71%), where the whole 1M window fits on the GPU and still runs 78.0 tok/s. Deep in the window it pays more: 262K deep on a q4_0 cache the 3090 went from 38.0 to 76.2 tok/s (2.01x). All it takes is llama.cpp b12969 or newer, on CUDA, Vulkan or ROCm, and on CUDA llama.cpp master from Dec 8 2026 with `-bs` adds another 10% on top of MTP: [Newer llama.cpp and `-bs`](#newer-llamacpp-and--bs).

`serve.sh` starts it with the measured config and checks the engine, the model and the VRAM before and after the start, `probe.py` measures your card with MTP off and on, and `depth.py` does the same deep in the window. Bring any card, NVIDIA, AMD, Intel or Apple Silicon, and add your row to the [speed table](#speed-table).

## Strix Halo on a patched llama.cpp

On a llama.cpp branch with new Vulkan kernels for Qwen4, the same Q8_0 on my Strix Halo goes from 77.6 to 95.6 tok/s in one chat at n-max 3, the setting that kept stock's answers at every depth I tested, or 102.9 tok/s at n-max 4, and from 33.26 to 97.93 tok/s 1M tokens deep (n-max 4, 82.97 at n-max 3). The branch, one `env.sh` and one serve command are in [strix-halo/](strix-halo/).

## RTX 3060 on a patched llama.cpp

A 12 GB RTX 3060 runs the same UD-IQ4_XS with the experts in system RAM and llama.cpp's MoE cache on the card. On a llama.cpp branch with new CUDA kernels for that setup, one chat goes from 108.1 to 170.5 tok/s against stock master with the same flags, and the whole 1M window fills and decodes 36.7 tok/s 1,033,591 tokens deep, where master can't open it on 12 GB. The scripts, the numbers, an uncensored option and a Strata comparison are in [rtx-3060/](rtx-3060/).

## The flags

```
--spec-type draft-mtp --spec-draft-n-max 2
```

MTP is off by default (`--spec-type none`). n-max 2 beat the default of 3 on both NVIDIA cards and 3 won on the Strix Halo (77.6 against 72.9 tok/s), so try both on yours (`./serve.sh --n-max 3`). Older recipes use `--draft-max`, which current llama.cpp rejects.

## Newer llama.cpp and `-bs`

Two more changes stack on top of MTP. My RTX 5090 laptop on Dec 8, same GGUF, window and cache, `probe.py` after each `serve.sh` start:

| llama.cpp | sampling | MTP off | MTP on |
|---|---|---|---|
| b13005 (Dec 5) | CPU | 137.4 | 218.5 |
| master `de96f03` (Dec 8) | GPU (`-bs`) | 146.8 | **241.4** |

- **The build:** master has two Qwen4 kernel fusions that b13005 lacks, [#33707](https://github.com/ggml-org/llama.cpp/pull/33707) (160 fewer kernel launches per token) and [#33868](https://github.com/ggml-org/llama.cpp/pull/33868) (the linear-attention layers), worth 3-4% on their own. b13085, the newest tag on Dec 8, doesn't have #33868 yet, so build master until the next tag. Both fusions only touch the CUDA backend, so Vulkan and ROCm don't get them.
- **`-bs`** samples the next token on the GPU instead of the CPU, worth 5-6% on either build on the laptop and nothing on the Strix Halo with Vulkan (77.6 tok/s with it, 77.4 without). llama.cpp still calls it experimental, so I checked two things: every n-max 2 run gave byte-identical text on three prompts with it on and off, and tool calls still work, because llama.cpp samples any request with a grammar on the CPU by itself.
- **Together** they're +10.5% with MTP on (218.5 to 241.4 tok/s), and the gain held on prose (176.8 to 194.2) and at Qwen's sampling settings (172.9 to 189.3). The runs are in the [laptop sweeps](sweeps/rtx-5090-laptop.md).
- `serve.sh` turns `-bs` on when your llama-server has it, `--no-bs` turns it off.

## Speed table

Every card is welcome here: NVIDIA, AMD, Intel, Apple Silicon, unified-memory boxes and multi-GPU rigs, on any backend llama.cpp runs there. Run the A/B from [Measure it yourself](#measure-it-yourself) and open a PR with one new file in [cards/](cards/), [CONTRIBUTING.md](CONTRIBUTING.md) has the contract.

Each row is a paired A/B on one machine with the GGUF and config unchanged and only the MTP flags changing. The test is the is_prime chat, greedy, 512 tokens out, read from the server's own timings, which is exactly what `probe.py` runs.

<!-- speed-table:start -->
| Card | Baseline tok/s | With MTP tok/s | n-max | Acceptance | Contributor |
|---|---|---|---|---|---|
| [RTX 5090 laptop 24GB](sweeps/rtx-5090-laptop.md) | 146.8 | 241.4 | 2 | 0.81 | [@sudoingX](https://x.com/sudoingX) |
| [RTX 3090 24GB](sweeps/rtx-3090.md) | 122.3 | 177.7 | 2 | 0.80 | [@sudoingX](https://x.com/sudoingX) |
| [Tesla V100 32GB](sweeps/v100.md) | 80.2 | 125.6 | 2 | 0.81 | [@macdoctor-ca](https://github.com/macdoctor-ca) |
| RX 7900 XTX 24GB | 101.0 | 123.9 | 2 | 0.70 | [@revre73](https://github.com/revre73) |
| RTX 3060 12GB | 68.3 | 108.1 | 4 | 0.79 | [@sudoingX](https://x.com/sudoingX) |
| [Apple M5 Pro 48GB](sweeps/apple-m5-pro.md) | 62.9 | 80.2 | 2 | 0.76 | [@unfinishedlumen](https://x.com/unfinishedlumen) |
| [Radeon 8060S 128GB (Strix Halo)](sweeps/strix-halo.md) | 45.4 | 77.6 | 3 | 0.84 | [@sudoingX](https://x.com/sudoingX) |
| [4× Tesla T4 15GB](sweeps/4x-tesla-t4.md) | 28.1 | 37.6 | 2 | 0.80 | [@maicent](https://github.com/maicent) |

\* RTX 5090 laptop 24GB: UD-IQ4_XS, 131,072 window, f16 cache, llama.cpp master de96f03 (Dec 8 2026) with `-bs` in both arms, Linux/CUDA, VRAM 22,577 MiB off / 23,875 MiB on, `probe.py` median of 3 runs after a warmup, both arms started by `serve.sh` (`--no-mtp` and the default). On b13005 without `-bs` the same pair was 134.0 / 212.7 on Dec 6 and 137.4 / 218.5 on Dec 8.
\* RTX 3090 24GB: UD-IQ4_XS, 8K window, f16 cache, llama.cpp b12974 (72a780e), Linux/CUDA, 390 W limit, mean of 2 runs.
\* Tesla V100 32GB: UD-Q4_K_M (unsloth/Qwen4-35B-A3B-GGUF), 262,144 window, q8_0 cache, llama.cpp master de96f03 (b13095) custom CUDA 12.9.1 sm_70 build with `-bs` in both arms, Linux/CUDA, VRAM 26,653 MiB off / 28,499 MiB on, n-gram engram + token embeddings CPU-offloaded (mmap + lazy-mode), `probe.py` unchanged at 7f8c075, median of 3 runs after a warmup, both arms launched directly with `--parallel 1 --fit off`. On b12991 (7a7142b20) without `-bs` the same pair was 69.7 / 106.9 on Dec 6 (#2); with `-bs` on b12991 the MTP arm was 115.1. Full flags and the engine/`-bs` split in [sweeps/v100.md](sweeps/v100.md).
\* RX 7900 XTX 24GB: UD-IQ4_XS (unsloth GGUF, 2 shards), 131,072 window, q4_0 KV cache, llama.cpp b12966-8c5da94e7 (unsloth build), Windows/ROCm, 22.4 GB VRAM in use, `probe.py` unchanged at 7f8c075, median of 3 runs after a warmup, both arms `--parallel 1`. The embedding layer stays on CPU (`-ot per_layer_token_embd=CPU`, mmap/lazy load) because the machine has 16 GB of system RAM. Single runs: 94.1 / 101.0 / 103.4 off, 115.8 / 123.9 / 126.0 on. Whether `-bs` was on isn't noted.
\* RTX 3060 12GB: UD-IQ4_XS, 32,768 window, f16 cache, the experts in system RAM with llama.cpp's MoE cache on the card (`-cmoe -lm none --moe-cache-mib 6912 --moe-cache-cpu-share 0 -t 8`), llama.cpp master b580dc116e (Dec 22 2026) with `-bs` in both arms, Linux/CUDA, 170 W, VRAM 10,223 MiB off / 10,459 MiB on, `probe.py`'s request, median of 3 runs after a warmup, both arms launched directly with `--parallel 1 --fit off`. The [patched branch](rtx-3060/) runs 77.5 / 170.5 tok/s on the same card.
\* Apple M5 Pro 48GB: OBLITERATED Q4_K_M (dmognie community quant of Qwen4-35B-A3B) with Unsloth's separate MTP Q8_0 head loaded via -md, 131,072 window, f16 cache, llama.cpp commit 7a7142b (local master build, llama-server 1.1.1-dev), macOS 27.2.1 / Metal, both arms --parallel 1 --fit off -fa on -ngl 99 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU, probe.py unchanged, median of 5 runs after a warmup. The MTP-off arm is the same command with --spec-type none and no -md. Whether `-bs` was on and the memory in use aren't noted.
\* Radeon 8060S 128GB (Strix Halo): Framework Desktop, Ryzen AI Max+ 395, unsloth **Q8_0**, 131,072 window, f16 cache, llama.cpp b13085 (`aa16847d7`) on Vulkan (Mesa 25.2.8 RADV), Linux, `-bs` in both arms (worth nothing here), platform profile `performance` with the GPU clock pinned high, GTT 39.01 GiB off / 40.71 GiB on plus 20.8 GiB of n-gram table and token embeddings in system RAM, `probe.py` median of 3 runs after a warmup, both arms started by `serve.sh` (`--no-mtp` and `--n-max 3`). The full 1,048,576 window fits on the GPU too: 45.4 / 78.0 tok/s at 68.95 GiB of GTT, 89.4 GiB of RAM in all.
\* 4× Tesla T4 15GB: UD-IQ4_XS, 262,144 window, f16 cache, llama.cpp b12973 (59b7165), Windows Server 2025 / CUDA 12.2, TCC, layer split across four cards, VRAM 8,156 / 7,218 / 7,678 / 7,736 MiB, `probe.py` median of 3 runs after a warmup at 7f8c075, both arms `--parallel 1` without `-bs`.

### On a patched llama.cpp

Same test on a fork with its own kernels, so these don't compare with the stock rows above. My own patched builds are in [strix-halo/](strix-halo/) and [rtx-3060/](rtx-3060/).

| Card | Baseline tok/s | With MTP tok/s | n-max | Acceptance | Contributor |
|---|---|---|---|---|---|
| [Intel Arc B390 64GB (iGPU)](sweeps/intel-arc-b390.md) | 29.3 | 52.4 | 2 | 0.81 | [@synacktic](https://github.com/synacktic) |

\* Intel Arc B390 64GB (iGPU): UD-Q4_K_M (`unsloth/Qwen4-35B-A3B-GGUF@85a51187`), 262,144 window, f16 cache, [`synacktic/llama.cpp@503f993a3`](https://github.com/synacktic/llama.cpp/tree/503f993a3711c305a3565bfb939ce48e221d853d) (`b12885`, Vulkan fork with Xe3 kernels, fused MTP sync+draft, q4_K 98K MTP head, and `#33778` global `nextn.hnorm`), Linux/Vulkan (Mesa 26.3.1 ANV), GPU GTT 31,154 MiB off / 35,105 MiB on (10.73 GiB PLE n-gram table lazily mmap'd on NVMe via `-ot per_layer_token_embd=CPU`), `probe.py` unchanged at `b4cee9d`, median of 3 runs after a warmup, both arms launched directly with `--parallel 1 --fit off` (full flags and `n-max` sweep in [sweeps/intel-arc-b390.md](sweeps/intel-arc-b390.md)).
<!-- speed-table:end -->

A card's name links to its deeper study in [sweeps/](sweeps/) when it has one. My patched llama.cpp builds have their own pages: [Strix Halo](strix-halo/) and [RTX 3060 12GB](rtx-3060/).

## Run it

```bash
git clone https://github.com/sudoingX/qwen4-35b-mtp && cd qwen4-35b-mtp
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir qwen4
./serve.sh
```

That serves an OpenAI-compatible API at `http://127.0.0.1:8080/v1` (model `qwen4-35b-a3b`) for any chat UI or agent.

On AMD, build llama.cpp with `-DGGML_VULKAN=ON`: on my Strix Halo Vulkan beat ROCm 75.5 to 73.2 tok/s in one chat and by 16% at 32K deep. On a 128 GB unified-memory box take Q8_0 (60 GB) and `--n-max 3`: it takes 61.0 GiB of RAM in all at the 131,072 window and 89.4 GiB with the whole 1M window, and the [Strix Halo sweep](sweeps/strix-halo.md) has the whole run block. The patched build behind 102.9 tok/s is in [strix-halo/](strix-halo/).

Before the start, `serve.sh` checks that `llama-server` knows `draft-mtp` and sees a GPU, that every shard is there and that the card has room. After the start it sends one real request, because one step past the VRAM ceiling the server can load fine and then die on its first request. If the card runs out of memory, say with a desktop on the same GPU, it steps the window down 4,096 tokens and tries again. On my 5090 laptop `long` lands at 270,336 that way. It also turns on `-bs` when llama-server has it, and if a start with `-bs` fails for any other reason than memory, it tries again without it.

| preset | window | KV cache | MTP |
|---|---|---|---|
| `./serve.sh` (fast) | 131,072 | f16 | on |
| `./serve.sh long` | 278,528 | q4_0 | on |
| `./serve.sh max` | 462,848 | q4_0 | off, it doesn't fit there |
| `./serve.sh 1m` | 1,048,576 | q4_0 | off, 16 expert layers in system RAM |

`--no-mtp` runs any preset without MTP (the baseline for `probe.py`), and `./serve.sh --help` lists the rest: `--ctx`, `--kv`, `--n-max`, `--no-bs`, `--port`, `--model`, and extra llama-server flags after `--`. `--model` takes a quant's folder (`--model qwen4/Q8_0`) or its first shard. It finds `llama-server` on your PATH, or set `LLAMA_SERVER=/path/to/llama-server`.

## Full launch command

To run llama-server yourself, this is the `fast` preset:

```bash
llama-server -m qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 99 -fa on -c 131072 --parallel 1 --fit off \
  --spec-type draft-mtp --spec-draft-n-max 2 -bs \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

- `-bs` samples on the GPU, see [Newer llama.cpp and `-bs`](#newer-llamacpp-and--bs). Drop it if your backend misbehaves with it.

- `--parallel 1` gives one chat the whole window. The default (auto) makes several slots that share it, and speculative decoding is a single-stream speedup anyway.
- `--fit off` runs exactly these settings and fails loudly if they don't fit. The default `--fit on` may change any setting you didn't pin to keep 1 GiB free. Every number here was measured with it off.
- `--min-p 0` matches Qwen's card, where llama.cpp's default is 0.05.
- Point `-m` at the first shard and the second loads on its own. The MTP head is inside the main file, so skip unsloth's separate MTP Q8_0 file: it's no faster (176.9 vs 177.7 tok/s) and at an 8K window costs 2,164 MiB of VRAM against the built-in head's 776 MiB.

## What you need

- **GPU:** 24 GB for the default UD-IQ4_XS, from any vendor llama.cpp supports (on NVIDIA: RTX 3090 / 3090 Ti / 4090 or an RTX 5090 laptop). The weights take 18,656 MiB of VRAM on CUDA, the rest is context. A unified-memory box like a 128 GB Strix Halo holds Q8_0 and the whole 1M window, 68.95 GiB on the GPU plus 20.8 GiB in system RAM, 89.4 GiB in all, see the [Strix Halo sweep](sweeps/strix-halo.md#radeon-8060s-128gb-the-whole-1m-window-on-the-gpu). A 12 GB card runs it with the experts in system RAM, see [rtx-3060/](rtx-3060/).
- **System RAM:** ~12 GB free for the n-gram table (10,987 MiB) + token embeddings (333 MiB), ~22 GB at Q8_0 (20,752 + 515 MiB). llama.cpp keeps them in RAM by design and reads a few rows per token, so they cost no speed. 32 GB of system RAM is the comfortable floor. On a unified-memory box this comes out of the same pool as the GPU's share.
- **Disk:** 32 GB for the two IQ4_XS shards (20.5 GB + 11.5 GB), 60 GB for Q8_0.
- **llama.cpp b12969 or newer** (the `model: qwen4` commit, Dec 3 2026). Older builds lack the qwen4 tokenizer and chat template. Master from Dec 8 2026 (`de96f03`) or newer is 3-4% faster, see [Newer llama.cpp and `-bs`](#newer-llamacpp-and--bs).
- **Why IQ4_XS:** the UD-Q4_K_XL weights are 24.72 GB, which leaves no room for context on 24 GB. With room to spare, Q8_0 is the pick: [why Q8_0 on the Strix Halo](sweeps/strix-halo.md#radeon-8060s-128gb-why-q8_0).

## Deeper in the window it pays more

RTX 3090, real source code as the prompt, 256 tokens out:

| depth | f16 cache | f16 + MTP | q4_0 cache | q4_0 + MTP |
|---|---|---|---|---|
| 1K | 121.0 | 164.9 | 119.7 | 145.0 |
| 32K | 113.9 | 157.4 | | |
| 130,816 | 98.2 | 136.8 | 58.3 | 109.6 |
| 262,144 | | | 38.0 | **76.2** |

On f16 the gain holds near 1.4x all the way down. On a quantized cache it grows with depth (1.21x at 1K, 1.88x at 130K, 2.01x at 262K): without MTP, llama.cpp b12974 decodes a q8_0 / q4_0 cache with a kernel that reads every cached token, where f16 gets the sparse path that reads only the ~2,048 selected keys, and MTP's 3-token verify batches take a different kernel that recovers most of that loss.

RTX 5090 laptop, f16 cache, llama.cpp master `de96f03` with `-bs`, the same kind of prompt ([both builds, prefill and the method](sweeps/rtx-5090-laptop.md#rtx-5090-laptop-24gb-128k-deep-1093-to-1850-toks)):

| depth | f16 cache | f16 + MTP | prefill, MTP |
|---|---|---|---|
| 1,024 | 142.6 | 223.8 | 0.35 s |
| 32,768 | 134.9 | 221.3 | 8.03 s |
| 130,816 | 116.1 | **185.0** | 34.22 s |

The laptop's gain is 1.57-1.64x at these depths, and 1.34x at 8,192 deep, where only 59% of drafts are accepted on that stretch of the prompt.

Strix Halo (Radeon 8060S), Q8_0 on Vulkan, f16 cache, n-max 3, the whole 1,048,576 window allocated ([the full ladder and the method](sweeps/strix-halo.md#radeon-8060s-128gb-depth-ladder-to-1m-mtp-against-base)):

| depth | f16 cache | f16 + MTP | first token, MTP |
|---|---|---|---|
| 1,024 | 44.30 | 72.96 | 1.2 s |
| 131,072 | 33.69 | 64.54 | 3.2 min |
| 262,144 | 28.01 | 52.59 | 7.9 min |
| 1,048,064 | 14.46 | **33.26** | 53.5 min |

About 1.9x from 128K to 256K deep at 86-90% acceptance is the safe read there. The 1M request drew 98% acceptance, which flatters its 2.30x.

n-max sweep on the 3090, built-in head: n1 160.6, **n2 177.7**, n3 172.0, n4 165.3 tok/s (means of 2 runs). On the laptop (b13005, Dec 8, medians of 3): n1 186.4, **n2 221.6**, n3 211.3, n4 206.0, and on master with `-bs` n2 still beats n3, 241.3 to 231.8. On the Strix Halo (Vulkan, medians of 3) n3 wins: n1 61.7, n2 71.9, **n3 74.8**, n4 73.8, n5 72.8 tok/s.

## Pick your window

Turn MTP on whenever it fits.

| window you need | flags after `-ngl 99 -fa on --parallel 1 --fit off` | decode at 1K / 130K / 262K deep | first token at 130K / 262K |
|---|---|---|---|
| up to **131,072** | `-c 131072 --spec-type draft-mtp --spec-draft-n-max 2` (f16 cache) | **164.9 / 136.8** / n.a. | 41.6 s |
| up to **278,528** | `-c 278528 -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 2` | **145.0 / 109.6 / 76.2** | 42.3 s / 95.7 s |
| up to **462,848** | `-c 462848 -ctk q4_0 -ctv q4_0` (MTP no longer fits) | 117.6 / 58.3 / 38.0; 28.3 at 392,704 | 38.0 s / 85.3 s; 141 s at 392,704 |
| up to **507,904** | `-c 507904 -ctk q4_0 -ctv q4_0 -ub 256` | 118.1 / n.a. / 38.0; 23.2 at 507,392 | 112 s at 262K; 256 s at 507,392 |
| up to **532,480** | `-c 532480 -ctk q4_0 -ctv q4_0 -ub 128` | 118.7 / n.a. / 38.0 | 143 s at 262K |
| **1M** | see [The full 1M window](#the-full-1m-window) | 63.3 at 1K; 11.6 at 1,048,064 | 22 min at 1M |

- **With MTP and a smaller ubatch** the q4_0 window grows to 323,584 (`-ub 256`) or 344,064 (`-ub 128`).
- **Without MTP, a quantized cache costs ~40% of decode deep in the window.** At 130,816 deep: f16 98.2 tok/s, q8_0 59.7, q4_0 58.3. At 1K deep all three are within 3%, and prefill is the same. q8_0 and q4_0 run at the same speed and q4_0 fits more. KV quality wasn't measured beyond MTP acceptance. That's b12974: since [#33682](https://github.com/ggml-org/llama.cpp/pull/33682) (Dec 7) a q8_0 cache takes the same sparse kernel as f16, and upstream measured 67.91 to 121.93 tok/s at 131,072 deep on an RTX 5090 Laptop with this IQ4_XS. q4_0 is unchanged, and I haven't re-run these tables on it yet.
- **No drafter, f16:** `-c 188416` is the biggest f16 window (98.2 tok/s at 130,816 deep). Use it if MTP acceptance is poor on your text.
- **`-ub 256` / `-ub 128` buy window and leave decode alone,** because the compute buffer is the wall (the indexer scores scale with ubatch x context). They cost prefill: at 262,144 deep the first token takes 85 s at the default `-ub 512` (3,080 tok/s), 112 s at `-ub 256` (2,346) and 143 s at `-ub 128` (1,837). Decode is 38.0 tok/s in all three.

All ceilings, searched to 4,096 tokens, that load **and serve a request** on a 24 GB RTX 3090 with nothing else on it:

| KV cache | no MTP | `-ub 256` | `-ub 128` | MTP n2 | MTP, `-ub 256` | MTP, `-ub 128` |
|---|---|---|---|---|---|---|
| f16 | **188,416** | | | **135,168** | | |
| q8_0 | **290,816** | 311,296 | | **196,608** | | |
| q4_0 | **462,848** | **507,904** | **532,480** | **278,528** | 323,584 | 344,064 |

- **If the card also drives your display,** take this much window off per 100 MiB your desktop holds (see `nvidia-smi`). `serve.sh` does the stepping down on its own.

  | KV cache | no MTP | MTP n2 |
  |---|---|---|
  | f16 | 3,800 tokens | 3,300 |
  | q8_0 | 5,900 | 4,700 |
  | q4_0 | 9,400 (10,200 at `-ub 256`) | 6,700 |

  Example: a desktop holding 500 MiB puts the MTP f16 ceiling near 118K, so the fast preset becomes `--ctx 114688`.
- **Stay under these numbers.** One step past most of these ceilings the server still loads at ~24,000-24,120 of 24,123 MiB, then dies on its first request, because cuBLAS allocates its handle on first use. A load-only test overstates them by up to 12,288 tokens.
- **Leave the MTP draft cache at its default.** `-ctkd q8_0 -ctvd q8_0` uses *more* VRAM (22,674 vs 22,556 MiB at 131,072) and drops the MTP ceilings to 188,416 (q8_0), 274,432 (q4_0) and 315,392 (q4_0, `-ub 256`). A q4_0 draft cache gives the same acceptance (81%) and speed.

## The full 1M window

```bash
llama-server -m qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 99 -fa on -c 1048576 -ctk q4_0 -ctv q4_0 --n-cpu-moe 16 --parallel 1 --fit off
```

- `--n-cpu-moe 16` is the smallest of 4 / 8 / 12 / 16 that loads at the default `-ub 512`. It uses 23,788 MiB of VRAM plus ~17.6 GiB of system RAM (6.5 GiB of experts + the 11 GiB n-gram table).

  | depth | decode | first token | prefill |
  |---|---|---|---|
  | 1K | 63.3 tok/s | 1.5 s | |
  | 256K | 30.6 tok/s | 293 s | 895 tok/s |
  | 512K | 19.8 tok/s | 637 s | 823 tok/s |
  | **1M (1,048,064)** | **11.6 tok/s** | **1,328 s (22 min)** | 789 tok/s |

- **The CPU share sets the 1K speed:** with 16 expert layers on the CPU it's about half the all-GPU speed (63.3 against 117.6 tok/s), and how much you get back depends on your CPU and RAM. The depth cost is on the GPU either way.
- **`-ub 256` only helps decode here:** it fits with `--n-cpu-moe 14` and decodes a little faster (68.5 tok/s at 1K deep, 31.4 at 256K), but prefill drops 34% (588 vs 895 tok/s at 256K deep). With experts in system RAM, llama.cpp copies them to the GPU for every prompt chunk, so a smaller ubatch means more copies. At 1M, filling the window is the long wait, so keep the default ubatch.
- **Under ~500K, stay all-GPU instead:** at 507,392 deep, `-c 507904 -ctk q4_0 -ctv q4_0 -ub 256` decodes 23.2 tok/s with 4.3 min to the first token. The 1M config does 19.8 tok/s and 10.6 min at 512K deep.

## Thinking

- Thinking is on by default (`--reasoning auto` reads it from the template). `--reasoning off` turns it off for the server, `--reasoning-effort low|medium|high` sets the level, and `"reasoning_effort": "off"` turns it off per request.
- Sampling per Qwen's card:
  - thinking: `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0` (the launch command's)
  - non-thinking: `--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5`
- `--no-reasoning-preserve` keeps old reasoning out of long multi-turn histories (it's on by default and costs context).

## How it works

Qwen trained a multi-token-prediction (nextn) layer into Qwen4-35B-A3B, and unsloth's GGUF keeps it: one nextn layer, 0.594 GB inside the main file. llama.cpp only loads it when `--spec-type draft-mtp` asks for it. The head then drafts 2 tokens a step at n-max 2, the main model checks both in one batched forward pass, and every accepted draft is a token that didn't need a pass of its own.

## Caveats

- **Acceptance depends on the text and the sampler:** 80% on the greedy chat, 59-83% on code continuation deep in the window, and lower on sampled agent work, so the gain shrinks there too. Measure your own workload, `probe.py` or the `draft acceptance` lines in the server log.
- **`--parallel 1`, always:** speculative decoding is a single-stream speedup, and a baseline measured with more slots reads low and inflates the gain.
- **MTP costs 6-10% of prefill** (at 128K, 41.6 s vs 37.4 s to the first token on the 3090 and 34.2 s vs 31.6 s of prefill on the laptop) and VRAM that grows with the window, 776 MiB at 8K on the 3090 and 1,298 MiB at 131,072 on the laptop, which is why the MTP windows are smaller.
- **These are early llama.cpp speeds** for a new architecture, and upstream is still working on it: two kernel fusions merged Dec 6 to 8 added 3-4% on the laptop.
- **Your absolute numbers will differ** with the card, driver and power limit. The paired deltas are the durable part.

## Measure it yourself

`probe.py` sends the request behind the speed table and reads the server's timings: decode tok/s and, with MTP on, how many drafted tokens were accepted.

```bash
./serve.sh --no-mtp      # terminal 1: the baseline
python3 probe.py         # terminal 2
# Ctrl+C the server, then
./serve.sh               # terminal 1: MTP on
python3 probe.py         # terminal 2
```

Keep the card and the window fixed between the two runs, that pairing is the whole method. Then open a PR with your card's file for the [speed table](#speed-table), the steps are in [CONTRIBUTING.md](CONTRIBUTING.md).

`depth.py` does the same deeper in the window: each depth you pass is one request with exactly that many tokens of llama.cpp's own source as the prompt and 256 tokens out, the request behind the depth tables in [sweeps/](sweeps/). It takes the prompt from the llama.cpp tree your llama-server was built in, or from `--corpus PATH`. A 1M-deep prompt can take close to an hour to prefill.

```bash
python3 depth.py 32768 131072   # terminal 2, against each of the two servers
```

## How it compares on my RTX 3090 (all three on llama.cpp b12974, Dec 4)

| | Qwen4-35B-A3B IQ4_XS | Inkling 2 Mini UD-Q4_K_XL | Qwen3.8-27B UD-Q4_K_XL |
|---|---|---|---|
| tg128, llama-bench | **127.19** | 90.55 | 43.70 |
| pp512, llama-bench | **3,051** | 2,368 | 1,636 |
| one chat, no drafter | **122.3** | 87.7 | 42.9 |
| one chat, best drafter | **177.7** (MTP n2) | 124.2 (DSpark n3) | 141.8 (MTP n7) |
| 128K deep (130,816) | **98.2** f16 (37 s to first token) | 55.9 f16 (169 s) | 23.5 q8_0, f16 doesn't fit (150 s) |
| ~384K deep (392,704), q4_0 | 28.3 (141 s) | **33.0** (1,133 s) | n/a (262K max) |
| 8 parallel requests, total | **485.8** | 240.4 | 256.1 |

## License

Apache-2.0. The numbers and verdicts are real, the conclusions are mine.
