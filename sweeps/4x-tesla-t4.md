# 4× Tesla T4: sweeps and studies

Deep dives for Qwen4-35B-A3B MTP on a four-card layer split. The row and footnote live in the main [speed table](../README.md#speed-table).

Setup for every section: 4× Tesla T4 15GB (TCC), Windows Server 2025, 2× Xeon Gold 6330 (56C/112T), 255.6 GB RAM, PCIe 3.0 x16, no NVLink, CUDA 12.2, llama.cpp b12973 (`59b7165`), unsloth UD-IQ4_XS, `-ngl 99 -fa on --parallel 1 -sm layer -ts 1,1,1,1 -c 262144 -ctk f16 -ctv f16 -b 1024 -ub 256`, built-in MTP head. Measured Dec 7 2026.

T4 is sm_75 with no bf16/fp8 tensor cores, so this is the "four cheap cards" case rather than one fast card.

### 4× T4: paired A/B, MTP off against the built-in head at n-max 2
*by [@maicent](https://github.com/maicent)*

The is_prime chat, greedy, 512 tokens out, 262,144 window, f16 cache, read from the server's timings (`probe.py` unchanged, 3 runs after a warmup):

| arm | run 1 | run 2 | run 3 | median | drafts accepted |
|---|---|---|---|---|---|
| MTP off | 28.07 | 28.12 | 28.09 | 28.1 | |
| built-in head, n-max 2 | 37.48 | 37.61 | 37.57 | **37.6** | 314/393 = 80% |

+33.8% decode at 80% acceptance, with VRAM at 8,156 / 7,218 / 7,678 / 7,736 MiB across the four cards.

- The absolute numbers are far below a single 24 GB card. A layer split makes every token cross all four cards, and the T4 is a 70 W part, so the gain here is what transfers rather than the peak.
- The run-to-run spread is under 0.4%, so the pairing is clean.

### 4× T4: MTP at depth, f16 cache
*by [@maicent](https://github.com/maicent)*

Synthetic repeated-text prompts, 48-64 tokens out, temperature 0, `cache_prompt: false`, decode read from the server's timings (not `probe.py`, labeled as a screen):

| depth (prompt tokens) | prefill tok/s | decode tok/s |
|---|---|---|
| 12,081 | 1,270.4 | 62.9 |
| 18,121 | 1,222.9 | 64.1 |
| 24,162 | 1,167.4 | 45.5 |
| 147,465 | 633.0 | 30.1 |

Same ladder on the older q8_0-cache plus sidecar-head config at `-ub 128`:

| depth (prompt tokens) | prefill tok/s | decode tok/s |
|---|---|---|
| 12,081 | 1,055 | 62.9 |
| 147,465 | 586 | 23.9 |

- At 12K the two setups tie (62.9 both). At 147K the f16 one is 1.26x ahead (30.1 against 23.9), but the MTP head and `-ub` changed along with the cache, so that gap isn't the cache alone.
- Prompts are synthetic repeated text; real code will land somewhere else on the curve. Repeated text is easy to draft, which is likely why 12K reads faster here than the short chat's 37.6.

### 4× T4: the built-in head beats unsloth's MTP Q8_0 sidecar
*by [@maicent](https://github.com/maicent)*

| head | acceptance observed | extra VRAM |
|---|---|---|
| `-md mtp-Qwen4-35B-A3B-Q8_0.gguf` | 0.21-0.76 | ~2 GB |
| built-in (`--spec-type draft-mtp`, no `-md`) | 0.50-0.91 | none, it is in the GGUF |

Dropping `-md` also lowered VRAM at the same window from 8,668 / 6,750 / 7,094 / 7,770 to 8,156 / 7,218 / 7,678 / 7,736 MiB (the second number is with f16 cache instead of q8_0, so the sidecar saving is the difference plus the cache delta).

### 4× T4: 1M plus f16 plus MTP does not fit
With `-c 1048576 -ctk f16 -ctv f16` the server loads the weights and the main cache, then dies on the MTP context (its own 1M KV, about 2.5 GB, plus compute buffers) with `cudaMalloc failed` around 1 GB on the last card. 1M needs q8_0 KV or MTP off. On 61 GB of T4 this is per-card imbalance, not total capacity.

### 4× T4: two cards against four
262k, q8_0 cache, sidecar head, `-ub 128` on both arms, same prompts:

| cards | prefill 12k | decode 12k | prefill 24k |
|---|---|---|---|
| 4 | 1,055 | 63 | 1,023 |
| 2 | 765 | 65 | 694 |

- Decode ties (65 against 63, inside run-to-run noise). A layer split is a pipeline: per-token latency is the sum of all layers either way, so moving layers between cards cannot make one token cheaper.
- Prefill loses 27% on two cards, the only phase that scales with card count.
- One card cannot hold the weights (about 19 GB once the n-gram table stays in system RAM), so two is the floor here.
