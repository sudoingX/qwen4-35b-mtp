# Intel Arc B390 64GB (Panther Lake / Xe3 iGPU, Vulkan)

Integrated 12-Xe3-core GPU on an Intel Core Ultra X7 358H laptop with 64 GB unified LPDDR5X (~115 GB/s peak bandwidth), Arch Linux / Omarchy (kernel `7.3.6-11-omarchy`, `mesa 1:26.3.1-3` / `vulkan-intel 1:26.3.1-3` ANV), `performance` power profile.

Paired A/B per [CONTRIBUTING](../CONTRIBUTING.md): unmodified `probe.py` at `b4cee9d`, same GGUF, same binary, same 256K `f16` KV window, `--parallel 1 --fit off`, with only `--spec-type none` vs `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0` changing. No other GPU processes ran during the test.

## Setup

- **Weights:** `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c`, **UD-Q4_K_M** (2 shards, 22.04 GiB GPU backbone + 10.73 GiB per-layer n-gram PLE table lazily memory-mapped from NVMe via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`).
- **Engine:** [`synacktic/llama.cpp@503f993a3`](https://github.com/synacktic/llama.cpp/tree/503f993a3711c305a3565bfb939ce48e221d853d) (`b12885`, branch `qwen4-b390-vulkan`) — Vulkan fork adding Intel Xe3 QSA sparse FA / XMX `LIGHTNING_INDEXER` / `O(N)` radix top-k, load-time Qwen4 auto-folding, `RMS_NORM_MUL_SIGMOID_MUL` & `SILU_MUL_MAT` fusions, transfer-aware `GGML_VK_COMPUTE_BARRIER_ONLY=1`, fused MTP `sync+draft`, model-owned draft-only `q4_K` MTP LM head (`LLAMA_MTP_HEAD_QUANT=q4_K`, `LLAMA_MTP_HEAD_ROWS=98304`), and upstream `#33778` global `hc*n_embd` `nextn.hnorm`.
- **Launch flags (shared across both arms):**
  ```bash
  GGML_VK_COMPUTE_BARRIER_ONLY=1 GGML_VK_MAX_NODES_PER_SUBMIT=1500 GGML_VK_RM_IQ=2 \
  LLAMA_MTP_HEAD_ROWS=98304 LLAMA_MTP_HEAD_QUANT=q4_K \
  llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b \
    -c 262144 -np 1 -ngl 999 --fit off -fa on \
    -ctk f16 -ctv f16 -b 4096 -ub 2048 --ctx-checkpoints 4 --cache-ram 0 \
    -lm mmap -lzm on -ot per_layer_token_embd=CPU \
    --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --no-webui
  ```

## Paired `probe.py` A/B (`is_prime`, greedy, 512 tokens, 262,144 `f16` KV)

| Arm | Run 1 | Run 2 | Run 3 | Median | Mean | Acceptance | GPU GTT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--spec-type none` (baseline) | 28.17 | 29.31 | 29.31 | **29.3** | 28.9 | — | 31,154 MiB |
| `--spec-type draft-mtp --spec-draft-n-max 2` | 50.77 | 52.66 | 52.36 | **52.4** (+78.8%) | 51.9 | **81%** (315/390) | 35,105 MiB |
| `--spec-type draft-mtp --spec-draft-n-max 3` | 43.25 | 51.56 | 51.52 | 51.5 (+75.8%) | 48.8 | 64% (336/523) | 35,103 MiB |

`n-max 2` beat `n-max 3` on both greedy `probe.py` (`52.4` vs `51.5 tok/s`) and sampled multi-task work (`temp=1.0`, below). The `~3.95 GiB` GTT increase with MTP on reflects the 262,144-token `f16` draft KV cache plus the 113 MiB draft-only `q4_K` MTP head slice.

## Sampled multi-task & `p-min` sweep (`temp=1.0`, 256K `f16` KV + BF16 mmproj)

With `#33778` (global `hc*n_embd` `nextn.hnorm`), `n-max 2` beat `n-max 1` across all 5 sampled tasks (`code`, `code_edit`, `math`, `prose`, and uncapped `story`), while non-zero `p-min` regressed because alternating verify batch size (`n=2 ↔ n=3`) dropped `ctx_tgt` compute-graph reuse from **98% → 51%**:

| Config (`temp=1.0`) | Code | Code edit | Math | Prose | Mean4 | Story | Graph reuse (`code`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `n-max=1, p-min=0, prob` | 39.09 | 41.22 | 42.12 | 40.53 | 40.74 | 37.10 | 98.6% |
| **`n-max=2, p-min=0, prob`** | **39.39** | **41.83** | **47.62** | **42.58** | **42.85** | **37.70** | **98.0%** |
| `n-max=3, p-min=0, prob` | 41.75 | 40.51 | 46.69 | 38.52 | 41.87 | 34.60 | 97.7% |
| `n-max=2, p-min=0.50, prob` | 34.52 | 38.42 | 45.49 | 37.93 | 39.09 | 32.64 | 52.0% |
| `n-max=2, p-min=0.65, prob` | 35.46 | 40.41 | 45.89 | 37.03 | 39.70 | 41.86 | 50.9% |
| `n-max=2, p-min=0, greedy` | 37.42 | 39.55 | 47.49 | 40.37 | 41.21 | 38.74 | 98.9% |

At **213,582 tokens deep** in the same 256K `f16` KV window (with BF16 vision loaded), prefill averaged **837 tok/s** end-to-end (`255.3 s`) and decode held **37.93 tok/s** (`mean len 2.33`, exact needle recall).
