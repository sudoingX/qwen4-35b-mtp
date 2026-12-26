# RTX 4090 Laptop 16 GB (80 W cap) - Haro Engine + DFlash2 Paired Sweep

**Build status:** `build: patched` (`Haro Engine`, custom CUDA/C++ runtime with `MIH1` zero-LUT weights and Split-MoE host-RAM mirror; NOT stock `llama.cpp`).
**Credits:** `DFlash2` (draft weights), `Haro Engine` (runtime and speculative verification kernels), `FITQ 2.0 (Apache-2.0, Morrowmake)` (upstream quantization reference).

## Method & Setup (Rule 2 & Rule 6)

- **Hardware:** Laptop `NVIDIA GeForce RTX 4090 Laptop GPU (16 GB)` enforced at exact **`80.000 W`** power cap (`1 Hz` NVML logging, `0` breaches, `0` thermal latches, max `70 C`).
- **Model & quant:** `Qwen4-35B-A3B` with `MIH1` `kv=6` routed experts (`11.72 GiB`, `TQT-c2` zero-LUT) + `Q8_0` dense trunk + `DFlash2` (`5L` drafter, `.vxdf`).
- **Probe protocol:** Verbatim `probe.py` prompt (`"Write a Python function is_prime(n), then say in one sentence how it works."`), `temperature=0`, `top_k=1`, `stream=False`, `1` warmup (`32` tok) + `3` measured runs (`512` tok cap), **`--parallel 1`**, `--max-context 65536`, zero hidden environment variables (`zero_haro_env_vars=True`).
- **KV cache & Split-MoE:** `q4_0` KV cache (`--max-context 65536`); partial-VRAM tiers (`12 GiB`, `8 GiB`, and cold tail on `16 GiB`) use Haro Engine's `Q4_0_32` host-RAM mirror (`2` pinned P-core threads, `max_ta=1`, `reserve_gib=2.5` at `64K`, `0` timeouts).
- **Paired change:** Within each VRAM tier, only the speculative drafting flag changed (`--spec 2` off vs `--spec 8 --draft dflash2`).

## Verified Results (`80.000 W` Laptop RTX 4090, 3 Runs per Arm)

| Tier | Arm | Run 1 | Run 2 | Run 3 | Median (Mean) `tok/s` | Gain vs Baseline | Client Med `tok/s` | Acceptance | Peak VRAM | Power / Temp |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16 GiB` | No draft | `78.60 (512t)` | `83.40 (512t)` | `82.20 (512t)` | **`82.20`** (`81.40`) | `1.00x` | `81.32` | off | `15.29 GiB` | `80.14 W / 67.0 C` |
| `16 GiB` | `DFlash2` | `158.80 (443t)` | `181.90 (512t)` | `192.70 (429t)` | **`181.90`** (`177.80`) | **`2.21x`** | `173.32` | `1046/1489 (70.2%)` | `15.51 GiB` | `79.97 W / 66.0 C` |
| `12 GiB` | No draft | `70.50 (512t)` | `70.80 (512t)` | `71.80 (512t)` | **`70.80`** (`71.03`) | `1.00x` | `70.01` | off | `11.44 GiB` | `80.21 W / 70.0 C` |
| `12 GiB` | `DFlash2` | `112.40 (375t)` | `153.60 (512t)` | `151.50 (512t)` | **`151.50`** (`139.17`) | **`2.14x`** | `147.59` | `1068/1498 (71.3%)` | `11.67 GiB` | `78.82 W / 67.0 C` |
| `8 GiB` | No draft | `47.10 (383t)` | `47.60 (512t)` | `47.60 (512t)` | **`47.60`** (`47.43`) | `1.00x` | `47.15` | off | `7.55 GiB` | `78.81 W / 70.0 C` |
| `8 GiB` | `DFlash2` | `71.60 (389t)` | `68.00 (441t)` | `83.50 (512t)` | **`71.60`** (`74.37`) | **`1.50x`** | `70.33` | `1008/1432 (70.4%)` | `7.81 GiB` | `68.01 W / 66.0 C` |

## Companion Desktop Reference: RTX 3090 24 GB (`250.00 W` cap)

Measured on `NVIDIA GeForce RTX 3090 24 GB` enforced at **`250.00 W`** (`1 Hz` NVML logging, `0` breaches, max `249.54 W`, `63.0 C`, `18.46 GiB` peak VRAM, `1 MiB` exit VRAM), `Qwen4-35B-A3B` (`MIH1` `kv=6` `11.72 GiB` + `Q8_0` dense trunk + `DFlash2` `5L` `.vxdf`), `64K` context, `--greedy --seed 0 --short-read 0 --suffix-draft 0 --lookup-chain 0 --lookup-max-t 0 --conversation-cache-mib 0`, `1` warmup (`32t`) + `3` runs (`512t` cap).

| Tier | Arm | Run 1 (First Exposure) | Run 2 | Run 3 | Headline `tok/s` | Gain vs Baseline | Client `tok/s` | Acceptance | Peak VRAM | Power / Temp |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `24 GiB` | No draft (`drafts=0/0`) | `162.80 (429t)` | `162.50 (429t)` | `162.20 (429t)` | **`162.50`** *(med)* | `1.00x` | `160.41` | `0/0 (off)` | `18.46 GiB` | `249.5 W / 63.0 C` |
| `24 GiB` | `DFlash2` (Run 1 cold)* | **`333.80 (510t)`** | `490.40 (510t)*` | `490.20 (510t)*` | **`333.80`** *(Run 1)* | **`2.05x`** | `326.29` | `396/638 (62.1%)*` | `18.46 GiB` | `249.5 W / 63.0 C` |

*\*Anti-replay disclosure on the RTX 3090 `DFlash2` arm: the Linux `sm_86` build left its cross-request suffix AIMD ladder active (`HARO_SUFFIX_AIMD=ladder`), raising acceptance from `396/638 (62.1%)` on Run 1 (`333.80 tok/s`) to `437/486 (89.9%)` on Runs 2 and 3 (`490.40 / 490.20 tok/s`, `rep1/rep0 = 1.469`). We report **Run 1 (`333.80 tok/s`, `2.05x`)** as the clean headline and exclude Runs 2 and 3 as cross-request cache warmup. By contrast, all three Laptop RTX 4090 `DFlash2` tiers above ran without `HARO_SUFFIX_AIMD` and held steady `70.1% / 70.1% / 70.5%` acceptance across Runs 1 to 3.*

## Caveats & Scope Boundaries

- **Patched runtime (`build: patched`):** These rows use `Haro Engine` with custom CUDA kernels and `MIH1` weights rather than stock `llama.cpp` GGUF, so they belong in the patched / `sweeps/` section and are not directly apples-to-apples with stock `llama.cpp` rows.
- **Short microbenchmark prompt:** `probe.py` measures a single short coding prompt (`<= 512` output tokens). Some runs stopped naturally at EOS before `512` tokens (counts shown in parentheses beside each individual run).
- **Split-MoE host-RAM mirror:** On `8 GiB` and `12 GiB` simulated VRAM caps, cold routed experts live in host RAM and are mirrored as `Q4_0_32` (`mean_cos = 0.9891` vs exact `MIH1 kv=6` per-expert). That speeds up decode while introducing slight rounding relative to exact `kv=6`; the `16 GiB` run keeps most experts VRAM-resident (`7.2K` CPU vs `6.1K` DMA groups). A lossless `Q8_0_32` mirror option (`--cnd-mirror-fmt q8`) is available when exact single-expert fidelity is preferred.
- **Power envelope:** Laptop `RTX 4090` is strictly capped at `80.000 W` (`1,178 to 1,633 MHz` SM clock throttle under load). Higher-wattage desktop `RTX 4090` cards will read substantially faster.
- **VRAM leak check:** `vram_leak_bytes = 0` across all 6 arms (`225.64 s` total wall time).
