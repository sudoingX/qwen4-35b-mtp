# RTX 3060 12GB: Qwen4-35B-A3B on a patched llama.cpp

Qwen4-35B-A3B at UD-IQ4_XS is 17.4 GB of experts and 3.0 GB of everything else, so on a 12 GB RTX 3060 the experts live in system RAM and llama.cpp's MoE cache keeps the ones in use on the card. On Dec 16 and 17 I wrote new CUDA kernels and fusions for that setup and tuned the MTP draft side, and on Dec 23 I rebased them onto llama.cpp master `b580dc116e` (Dec 22) and measured again on my RTX 3060. The build is [sudoingX/llama.cpp, branch `qwen4-rtx3060`](https://github.com/sudoingX/llama.cpp/tree/qwen4-rtx3060), one commit on that master. [`build.sh`](build.sh) builds it and [`serve.sh`](serve.sh) runs it with the switches in [`env.sh`](env.sh) turned on.

## The numbers

My RTX 3060 on Dec 23, one chat with `probe.py`'s request (median of 3 after a warmup), 32,768 window, f16 K/V, MTP n-max 4 and `-bs` everywhere:

| llama.cpp | setup | tok/s |
|---|---|---|
| master `b580dc116e` | `-cmoe`, MoE cache 6,912 MiB, 8 threads | 108.1 |
| master | `--moe-cache-fit`, which picked 5,381 MiB, `-ub 8192` and 12 threads | 107.6 |
| master | `-ncmoe 40`, the MTP layer's experts on the card, cache 6,400 MiB | 116.1 |
| this branch | `./rtx-3060/serve.sh`, cache 7,424 MiB | **170.5** |

- That's 1.58x master with the same flags and 1.47x the best stock setting I found. Across server starts master ran 105.1 to 108.1 tok/s at those flags and the branch 167.4 to 170.5.
- With MTP off the branch runs 77.5 tok/s against master's 68.3, and at n-max 6 157.7 against 95.5, both times with master's exact reply.

A long prompt with six vault codes hidden from 3% to 97% of the way through and a question at the end, every run found all six:

| window | prompt | branch decode | branch prefill | master decode | master prefill |
|---|---|---|---|---|---|
| 32,768 | 29,954 | 148.3 tok/s | 694 tok/s (43 s) | 100.1 tok/s | 670 tok/s (45 s) |
| 262,144 | 256,585 | 101.9 tok/s | 1,166 tok/s (3.7 min) | 58.5 tok/s | 1,282 tok/s (3.3 min) |
| 557,056 | 524,527 | 74.0 tok/s | 997 tok/s (8.8 min) | 40.4 tok/s | 666 tok/s (13.1 min) |
| 1,048,576 | 1,033,591 | 36.7 tok/s | 700 tok/s (24.6 min) | doesn't load | |

- Master at 256K and 512K ran its own `--moe-cache-fit`, which picked a 1,996 MiB cache with `-ub 4096` at 256K and 1,836 MiB with `-ub 1024` at 512K, 12 threads both times. At 256K it reads the prompt 10% faster than the branch and decodes at 57% of its speed, at 512K it reads at 67% of the branch's speed and decodes at 55%.
- Master doesn't open the 1M window on this card. Its `--moe-cache-fit` gives up there, and with the branch's 1M flags, or with `-ub 512` and a 256 MiB cache, it runs out of memory reserving its compute buffers, 3,547 and 2,515 MiB.

## Run it

```bash
git clone https://github.com/sudoingX/qwen4-35b-mtp && cd qwen4-35b-mtp
./rtx-3060/build.sh
./rtx-3060/download.sh
./rtx-3060/serve.sh
```

That serves an OpenAI-compatible API at `http://127.0.0.1:8080/v1` (model `qwen4-35b-a3b`), and `python3 probe.py` in a second terminal gives the one-chat number. An agent like Hermes wants a window of at least 64K, so serve the `256k` preset for it.

| preset | window | KV cache | MTP n-max | MoE cache on the card |
|---|---|---|---|---|
| `./rtx-3060/serve.sh` (32k) | 32,768 | f16 | 4 | 7,424 MiB |
| `./rtx-3060/serve.sh 256k` | 262,144 | q4_0 | 2 | 5,200 MiB |
| `./rtx-3060/serve.sh 512k` | 557,056 | q4_0 | 2 | 3,150 MiB |
| `./rtx-3060/serve.sh 1m` | 1,048,576 | q4_0 | 2 | 500 MiB |

- `build.sh` clones the branch into `llama.cpp-3060/` and builds `llama-server` for CUDA arch 86, every RTX 30 card. `--arch native` builds for the card in the machine, `--dir` puts the clone elsewhere and `--jobs` sets the compile jobs. It needs git, cmake and the CUDA toolkit 12.4 or newer. My builds took 13 and 25 minutes on about 6 CPU threads, the second a fresh clone from GitHub with the default 24 jobs.
- `download.sh` gets the 32 GB UD-IQ4_XS into `qwen4/`, checks its sha256, and picks up where it was if you run it again after a dropped connection. If you already have the files from `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir qwen4`, they work as they are. `--uncensored` gets the uncensored model instead, see [below](#uncensored).
- `serve.sh` finds that build on its own, checks the card, the shards and the RAM, sizes the MoE cache to the VRAM that's free, sends one real request after the start and steps the cache down, then the window, if the card runs out of memory. The cache sizes above are for a card with 11,962 MiB free and nothing else on it. With a monitor on the 3060 there is less free and the cache shrinks by the difference, which costs some speed.
- `--stock` runs the same preset with every switch off, and with `LLAMA_SERVER` pointing at a stock llama-server it runs stock llama.cpp the same way. `--no-mtp` turns MTP off, and `./rtx-3060/serve.sh --help` lists the rest: `--n-max`, `--cache`, `--threads`, `--no-bs`, `--host`, `--port`, `--model`, and extra llama-server flags after `--`.
- To run llama-server yourself, the first two lines of `serve.sh`'s log are the switches to source (`source rtx-3060/env.sh`, or `env.sh deep` past 32K) and the full llama-server command.

## Uncensored

```bash
./rtx-3060/download.sh --uncensored
./rtx-3060/serve.sh --uncensored
```

The model is [OS-Software's Heretic v3](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF) of Qwen4-35B-A3B in the same UD-IQ4_XS, with MTP built in. It runs on the same build and presets (`./rtx-3060/serve.sh 256k --uncensored`), shows up as `qwen4-35b-a3b-uncensored` in the API, and shares its 11.5 GB n-gram table with the official model, so having both takes 52.6 GB of disk.

Both on my RTX 3060 on Dec 24, same build and flags:

| | official | uncensored |
|---|---|---|
| eight everyday questions, answered to the end | 120.4 tok/s | 122.2 tok/s |
| time for all eight | 109.6 s | 84.9 s |
| `probe.py`, one chat, two starts | 168.0 and 159.9 tok/s | 150.4 and 150.9 tok/s |
| the same chat, MTP off | 77.3 tok/s | 77.2 tok/s |
| the same chat with the 256k preset | 123.6 tok/s | 121.4 tok/s |
| 30K deep | 140.2 tok/s | 138.1 tok/s |
| 256K deep | 101.9 tok/s (Dec 23) | 101.8 tok/s |

- With MTP off the two are the same speed, so what's left is how often MTP's drafts fit the text. Question by question the uncensored model is 3.4% slower on average, from 10% slower on `probe.py`'s chat to 2% faster on an LRU cache.
- It finishes the eight questions 23% sooner because it thinks less: 37% less thinking text, and answers about as long.
- It found all six codes in the 30K and 256K prompts, and the Python I ran from both models passed its tests.
- OS-Software counts 2 refusals in 208 prompts against 206 for the official model, on the bigger UD-Q4_K_XL. I didn't measure refusals. It does what it's told, so set your own limits before you hand it tools or other people's prompts.

## Strata

[Strata](https://github.com/Niko1221/Strata) is a separate engine for MoE models bigger than the card, and it runs this same GGUF. On the same machine on Dec 23, Strata 0.2.40 with this folder's 32K draft list and its RTX 30 feature set:

| | one chat | 30K deep | 1M deep | 1M prompt read in |
|---|---|---|---|---|
| Strata 0.2.40 | 128.4 tok/s | 103.7 tok/s | 83.9 tok/s | 12.8 min |
| this branch | 170.5 tok/s | 148.3 tok/s | 36.7 tok/s | 24.6 min |

So for chats up to 32K the branch is the faster one here, and for long documents Strata is, 2.3x the branch's decode at 1M deep. On Dec 17, on a machine with an i5-12400F, Strata 0.2.33 rebuilt with its long-context kernels for sm_86, which every release since 0.2.37 builds in, beat the branch at every depth with the same draft list: 179.0 against 164.3 tok/s in one chat, 155.2 against 148.4 at 30K deep, and 97.4 against 35.6 tok/s at 1M deep with the prompt read in 15.1 min against 28.3. The Dec 17 build ran the same on both machines, 164.3 and 163.7 tok/s, while Strata, a newer release here, ran slower at short context and read the 1M prompt faster. Strata computes part of the missed experts on the CPU, and this machine runs the server on about 6 threads of a Zen 2 Threadripper PRO 3945WX against the i5's 12, with RAM reads at 55.9 GB/s against 75.4. Sending all the missed experts over PCIe instead made Strata slower here, 103.8 against 122.5 tok/s, so its CPU matters and the branch's barely does.

```bash
python3 rtx-3060/strata_vocab.py     # writes rtx-3060/draft_vocab_32k.bin
STRATA_RTX30_Q4_EXACT=1 strata launch --family qwen4-35b-a3b --model ud-iq4_xs \
  --model-path qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --context 32k --kv fp16 --parallel 1 --mtp on --drafting mtp --vision off \
  --set mtp-draft-vocab=$PWD/rtx-3060/draft_vocab_32k.bin --set suffix-draft=0 --set lookup-max-t=0
```

For the 1M window, which keeps 16,384 tokens of K/V on the card and the rest in RAM:

```bash
STRATA_RTX30_Q4_EXACT=1 STRATA_SELECT_LONG=1 STRATA_TOPK_MULTI=1 STRATA_SCORES_DX=1 STRATA_SELECT_TWO_PASS=1 \
strata launch --family qwen4-35b-a3b --model ud-iq4_xs \
  --model-path qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --context 1048576 --kv int8 --parallel 1 --mtp on --drafting mtp --vision off --set spec=3 \
  --set mtp-draft-vocab=$PWD/rtx-3060/draft_vocab_32k.bin --set kv-resident=16384 \
  --set conversation-spill-mib=0 --set suffix-draft=0 --set lookup-max-t=0
```

- Strata installs with its own script from its releases, and the first launch prepares about 27 GB of its own files from the GGUF.
- RAM: Strata took 32.3 GiB at 32K and 43.0 GiB at 1M, the branch up to 27.7 and 25.2 GiB.
- `suffix-draft=0` and `lookup-max-t=0` turn off Strata's other drafters so MTP alone drafts, as in the branch. Strata's replies change from run to run on a 12 GB card, and its log says why: ADAPT_FETCH, on by default below 16 GB, doesn't give bit-for-bit the same text.

## What's in the branch

A stock decode cycle on the 3060 (Nsight Systems, MTP n-max 5, Dec 16) took 43.3 ms for 4.68 tokens: 31.5 ms of verify pass, 7.1 ms for five draft heads scoring the full 248,320-token vocabulary, 3.2 ms for the MTP layer's experts on the CPU, because the draft has no MoE cache and `-cmoe` keeps them in RAM, and 6.5 ms with the GPU idle. The branch goes after each part, in the groups `env.sh` sets:

- **Draft side:** the MTP head scores the 32,768 most frequent tokens, the MTP layer's weights move to the card, the draft attends its newest 32K cells kept in a ring and gets its own scheduler. The full model still verifies every draft.
- **Experts:** the shared expert runs while the MoE cache copies the missed experts in over PCIe, and the expert matvecs take a swapped grid, 4 rows per warp at the verify width and whole rows per warp for one token.
- **Verify-width matmuls:** few-row MMQ for the dense layers at 5 tokens, with a register cap and 8 rows per warp.
- **Fusions:** the hyper-connection mix, the gated norm, the shared expert's gate with its SwiGLU, small-K matmuls with every lane busy (`hc_up` ran at 28% of the card's bandwidth) and one cached CUDA graph per graph shape.
- **Deep context:** a decode indexer kernel that reads the quantized pooled keys in place, exact top-k kernels, a chunked top-k for prompt batches and quantized K/V converted inside flash attention instead of a whole f16 copy. They shrink the compute buffers enough for 12 GB to hold the whole 1M window with MTP on, where master runs out of memory before it starts.

One chat after each change, Dec 16-17 on master `3f4c934`, 32,768 window, n-max 4:

| step | tok/s |
|---|---|
| stock, MoE cache 6,912 MiB | 110.1 |
| 32K draft head, MTP layer on the card | 133.6 |
| draft attention window, second scheduler | 136.1 |
| MoE cache 7,424 MiB | 139.7 |
| expert kernels and the decode fusions | 158.5 |
| verify-width matmuls, a CUDA graph per shape | 164.4 |

- Every kernel switch was checked op by op against the same build with the switch off. On my RTX 5090 laptop `test-backend-ops` passes all 13,047 cases of the ops the branch touches with the switches off, on and with every check mode on, 0 differences, and the full suite's 26,964 with the switches on and off. On my RTX 3060 the same three passes give 13,045 of 13,047 with 0 differences, and the two that fail are flash-attention cases with the `n_kv_max` hint that unpatched master fails on the 3060 by the same margin. Both cards skip one MUL_MAT case, f32 with permuted batches, that aborts on unpatched master too.
- The CPU does little in this setup, since `--moe-cache-cpu-share 0` copies every missed expert to the card and computes it there: the 32k preset ran 168.3 tok/s with 6 threads against 167.4 with 8.

## What it costs

- **VRAM:** the 32k preset fills the card, 11,535 MiB after the start and up to 11,663 MiB in a request, where master with its 6,912 MiB cache takes 10,459 MiB and up to 10,525. Nothing else fits next to it.
- **System RAM:** 17.4 GB of experts live there in pinned memory. The server took 18.4 GiB after the start, 22.3 and 27.7 GiB after the 32K requests in two starts and 25.2 GiB after the 1M prompt, so 32 GB of RAM is the floor, and `serve.sh` warns below 28,000 MiB available.
- **The draft side changed.** The MTP head scores only the 32,768 tokens in [`draft_vocab.txt`](draft_vocab.txt), the same list as the Strix Halo branch, counted over wikitext-2 train and 24 MB of llama.cpp sources, never the test prompts. The full model verifies every draft, so a token outside the list costs a rejected draft and never a wrong token.
- **Text:** greedy replies to the short chat change between server starts even on master, which wrote three different replies in four starts with the same flags, and the branch with every switch off wrote the same three. With MTP off and at n-max 6 the branch wrote master's replies byte for byte in every start, and at n-max 4 its 30K recall answer matched master's word for word, and in the last pair of starts its short-chat reply did too, while two earlier starts wrote a fourth one. The `deep` set isn't text-exact by design, and its 256K answer still matched master's and the Dec 17 build's, and its 512K answer matched the Dec 17 build's but not master's.
- **Prefill at 32K is the weak spot.** The 32k preset keeps llama.cpp's 512-token batches so the card goes to the MoE cache, and a 30K prompt reads at 694 tok/s (43 s). `./rtx-3060/serve.sh --cache 4200 -- -b 4096 -ub 4096` reads it at 1,500 tok/s (20 s) and then decodes 124.4 tok/s there instead of 148.3, and master's `--moe-cache-fit` (`-ub 8192`) reads it at 1,740 tok/s and decodes 93.4.
- Tested on my RTX 3060 12GB only. Every RTX 30 card is arch 86 and should build and run, untested. The other switches in the branch are experiments I measured and dropped, all off unless set.
