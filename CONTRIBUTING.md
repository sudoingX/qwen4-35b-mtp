# Adding your row

Every card is welcome: NVIDIA, AMD, Intel, Apple Silicon, unified-memory boxes and multi-GPU rigs, on whichever llama.cpp backend runs there (CUDA, ROCm, Vulkan, Metal, SYCL). Name it in your footnote.

The table's contract: a **paired A/B on one machine with the GGUF and serving config unchanged, only the MTP flags changing**. The baseline runs with MTP off and the flag arm with it on. Rows that compare two caches, two builds, or arrive without a baseline are welcome as sections in `sweeps/`, not as main-table rows.

The easy way to get a clean pair: `./serve.sh --no-mtp` and `python3 probe.py`, then `./serve.sh` and `python3 probe.py`, same window, nothing else on the card changing in between.

A mergeable PR has:

1. **One table row:** card, baseline tok/s, with-MTP tok/s, n-max used, acceptance, contributor link.
2. **One footnote** (`\* ` prefix, matching the block): quant + repo, window, KV cache type, llama.cpp build, whether `-bs` was on (`serve.sh` turns it on when your llama-server has it), OS/backend, VRAM in use (GTT on a unified-memory AMD box), and your method (`probe.py` unchanged at a stated commit is the default; if your method differs, say exactly how).
3. **Both arms at `--parallel 1`.** `serve.sh` sets it. If you run llama-server yourself, set it too: a baseline with more slots reads low and inflates your gain.
4. **Medians of at least 3 runs** (`probe.py` runs 3 after a warmup). Single-run screens belong in prose, labeled as screens.
5. **Sweeps, findings and analysis go in `sweeps/<card-family>.md`** (see the [sweeps index](sweeps/README.md)), the README stays row plus footnote only. Honest caveats raise the odds of a merge, they never lower them.

Fixes to `serve.sh` or `probe.py` are welcome as their own PR, with the card and llama.cpp build you tested on. Edits to other contributors' rows don't merge.
