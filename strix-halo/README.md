# Radeon 8060S (Strix Halo): Qwen4-35B-A3B on a patched llama.cpp

On Dec 10 I wrote new Vulkan kernels and fusions for Qwen4 in llama.cpp and tuned the MTP draft side, on my Framework Desktop (Ryzen AI Max+ 395, Radeon 8060S, 128 GB). The unsloth Q8_0 file, the prompts and the box are the ones behind the [stock Strix Halo sweep](../sweeps/strix-halo.md). The build is [sudoingX/llama.cpp, branch `qwen4-strix-halo`](https://github.com/sudoingX/llama.cpp/tree/qwen4-strix-halo), one commit on llama.cpp master `5e01c729d` from Dec 9. [`env.sh`](env.sh) holds the switches that turn it on.

## The numbers

Decode in tok/s. Stock is llama.cpp b13085 with MTP n-max 3, measured Dec 8:

| | stock | patched, n-max 3 | patched, n-max 4 |
|---|---|---|---|
| one chat (`probe.py`) | 77.6 | 95.6 | **102.9** |
| 32,768 deep | 77.35 | 91.31 | **94.65** |
| 131,072 deep | 64.54 | **92.62** | 91.62 |
| 262,144 deep | 52.59 | **90.22** | 89.31 |
| 524,288 deep | 45.22 | 92.92 | **103.99** |
| 1,048,064 deep | 33.26 | 82.97 | **97.93** |

Time to the first token:

| | stock | patched, n-max 3 | patched, n-max 4 |
|---|---|---|---|
| 32,768 deep | 37.9 s | 30.2 s | 30.3 s |
| 131,072 deep | 3.2 min | 2.2 min | 2.2 min |
| 262,144 deep | 7.9 min | 4.8 min | 4.8 min |
| 524,288 deep | 20.2 min | 11.1 min | 11.2 min |
| 1,048,064 deep | 53.5 min | 28.8 min | **28.7 min** |

- **n-max 3 kept stock's answers at all five depths:** each one ends in the same 160 characters as the Dec 8 stock answer, the part that run saved.
- **n-max 4 is the fastest setting.** It verifies 5 tokens at a time and that rounds a little differently, so one near-tie word flips at 32K and 256K, and the text matches at 128K, 512K and 1M. The full Q8_0 model still checks every draft.
- **512K and 1M are the friendly case for long drafts.** The prompt is llama.cpp source and the answer continues it, so the drafts land 96-100% of the time there. Drafts accepted from 32K to 1M: 89 / 86 / 86 / 100 / 96% with n-max 3, 82 / 75 / 75 / 100 / 98% with n-max 4. I haven't measured prose that deep.
- **The speedup grows with the context,** 1.22x at 32K to 2.94x at 1M with n-max 4 and 2.49x at 1M with n-max 3, because the new sparse attention kernels save more the deeper the prompt goes.
- **Method:** the deep rows are `depth.py`, one fresh request per depth with 256 tokens out, greedy, the whole 1,048,576 window allocated and `-b 4096 -ub 4096`, one run per depth. One chat is `probe.py` at the 131,072 window, the median of 3 runs after a warmup. Q8_0, f16 cache, Vulkan on Mesa 25.2.8 RADV, and the `performance` platform profile with the GPU clock pinned high, as in the stock sweep.
- **Short chats are speed-only here.** Through serve.sh the greedy is_prime answer changed between server starts on Dec 11, for stock b13085 (512 tokens), the branch with every switch off (508) and the patched build (496 on one start, 512 on the next), so I compare short chats by speed.
- **Dec 11 re-check:** the branch on GitHub matches the tested tree file for file and `env.sh` sets exactly the tested switches. With Chrome and the desktop using the GPU (45% and 33% busy), the Dec 10 config ran 97.3 tok/s at n-max 4 with the same 4 test answers as Dec 10, the full `env.sh` with `-b 4096 -ub 4096` 97.5 tok/s with the same answers, and the run block below 98.0 tok/s at n-max 4. Stock b13085 through serve.sh read 74.0 tok/s against 90.0 for the run block at n-max 3, 1.22x, where Dec 10 had 1.23x.

## Run it

```bash
git clone https://github.com/sudoingX/qwen4-35b-mtp && cd qwen4-35b-mtp
git clone --depth 1 --branch qwen4-strix-halo https://github.com/sudoingX/llama.cpp llama.cpp-strix
cmake -S llama.cpp-strix -B llama.cpp-strix/build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp-strix/build -j --target llama-server
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir qwen4
source strix-halo/env.sh
LLAMA_SERVER=llama.cpp-strix/build/bin/llama-server ./serve.sh --model qwen4/Q8_0 --n-max 3 -- -b 4096 -ub 4096
```

- `--n-max 4` for the fastest setting, `--ctx 1048576` for the whole window, which fits on the GPU: 69.82 GiB of GTT plus 20.8 GiB of n-gram table and token embeddings in system RAM.
- `env.sh` sets 31 switches in commented groups and checks that you sourced it from this folder. Without it the branch runs like stock llama.cpp, except the dense pooled-key store, which is on by default (`LLAMA_KPOOL_DENSE=0` turns it off).
- My build: Ubuntu 24.04, kernel 7.0, Mesa 25.2.8 RADV, the distro's glslc (shaderc 2023.8) and `GGML_NATIVE` on. A newer glslc from the Vulkan SDK turns on integer dot product shaders, which moved the output on this model (KLD 0.025 against stock), so I kept the distro one.
- The power state: `powerprofilesctl set performance` and `echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level` (your card number may differ), `balanced` and `auto` to undo it.
- In a second terminal `python3 probe.py` gives the one-chat number. The depth rows took their prompt from the b13085 tree the stock sweep used, so to repeat them: `git clone --depth 1 --branch b13085 https://github.com/ggml-org/llama.cpp llama.cpp-b13085`, serve with `--ctx 1048576`, then `python3 depth.py 131072 --corpus llama.cpp-b13085`.

## What's in the branch

Deep in the window, decode:
- Qwen4's sparse attention picks 512 pools of 4 cells for each token. Stock decode copies every pooled key into a new buffer before it scores them, 3.34 ms a token at 128K, and the copy grows with the context. The branch keeps the pooled keys in a dense store, scores them with a new lightning indexer kernel and attends through a sorted list of the picked cells.
- The MTP draft layer attends its newest 32K cells only. The target model still reads the whole window for every token it keeps.

Prefill:
- 4,096-token batches that give the same text as 512-token ones. Three things changed the text with bigger batches, split-k picked by the batch size, where the prompt's tail gets cut, and the GDN layers switching to their chunked scan at 4,096 tokens, and all three are pinned.
- Past 512K the f16 attention mask of a 4,096-token batch outgrew Vulkan's 4 GB buffer limit and attention quietly ran on the CPU, with no error. The batch is now capped by depth so the mask fits.
- An exact radix top-k (2.9x faster at 512K, the same picks as stock), a chunked top-k for the decode pick, a packed-f16 indexer kernel (1.41x) and head-packed flash attention.
- Three exact fusions in the GDN layers, q/k norm with its scale, the gated norm, and the conv window read in place instead of copied: +8-10% prefill at every depth and +1% decode.

One chat, `probe.py` after each change, n-max 4 from step 1:

| step | tok/s |
|---|---|
| llama.cpp master `5e01c729d`, n-max 3 | 73.3 |
| draft head cut to the 32K most used tokens at q4_0, n-max 4 | 88.0 |
| more rows per workgroup for the 5-token matvecs | 89.9 |
| expert dedup kernel, each routed expert read once per verify | 91.7 |
| MTP layer at q4_0, draft side only | 92.6 |
| a second scheduler for the draft, small-K expert rows | 94.0 |
| dedup kernel compiled for 5 columns | 95.5 |
| hyper-connection fusion, 2 new kernels | 97.1 |
| submit work every 30 graph nodes instead of 100 | 100.6 |
| clean build plus the deep-context switches | 101.6 |
| three exact GDN fusions and two smaller MTP changes | **102.9** |

- Step 8 is `GGML_VK_MAX_NODES_PER_SUBMIT=30`, a stock llama.cpp switch: the CPU was holding the GPU back. It's worth a try on any Vulkan build.
- Every kernel change was checked bit for bit against the same build's own output with its switch off, and the whole set against the stock text.

## What it costs

- **GPU memory:** 69.82 GiB of GTT with the whole 1M window against 68.95 GiB on stock, +0.87 GiB, mostly the dense key store (640 MiB).
- **The draft side isn't Q8_0 anymore.** The MTP head scores the 32,768 most frequent tokens at q4_0 and the MTP layer runs at q4_0. The target model is the untouched Q8_0 file and decides every token. The token list, [`draft_vocab.txt`](draft_vocab.txt), was counted over wikitext-2 train (2.51M tokens) and 24 MB of llama.cpp sources (7.94M tokens), never the test prompts, and its top 32,768 cover 99.34% of that text. The 33 control tokens are always kept.
- **Speed I left off because it moved the output:** sparse prefill (+33-35% deep prefill, KLD 0.0063, `GGML_VK_QSA_SPARSE_PREFILL=1` in the branch) and the integer dot product shaders above (+7.5% prefill, KLD 0.025).
- **Prefill is still the slow part.** A full 1M prompt is 28.7 min before the first token. Don't prefill twice: a 512K context saved to a 15 GB slot file (`--slot-save-path` and the server's `/slots` endpoint) comes back in 5.2 s.
- Tested on my Strix Halo only. The other switches in the branch are experiments I measured and dropped, all off unless set.
