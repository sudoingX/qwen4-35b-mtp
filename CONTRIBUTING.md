# Adding your card

Every card is welcome: NVIDIA, AMD, Intel, Apple Silicon, unified-memory boxes and multi-GPU rigs, on whichever llama.cpp backend runs there (CUDA, ROCm, Vulkan, Metal, SYCL). Name it in your footnote.

The table's contract: a **paired A/B on one machine with the GGUF and serving config unchanged, only the MTP flags changing**. The baseline runs with MTP off and the flag arm with it on. Rows that compare two caches, two builds, or arrive without a baseline are welcome in `sweeps/`, not in the table.

The easy way to get a clean pair: `./serve.sh --no-mtp` and `python3 probe.py`, then `./serve.sh` and `python3 probe.py`, same window, nothing else on the card changing in between.

A mergeable PR has:

1. **One new file, `cards/<your-card>.md`.** Copy [an existing one](cards/v100.md) and change the values: card, baseline tok/s, with-MTP tok/s, n-max, acceptance, build, contributor link. The README table is built from these files, so leave `README.md` alone and your PR won't conflict with anyone else's.
2. **The footnote, under the second `---` in the same file:** quant + repo, window, KV cache type, llama.cpp build, whether `-bs` was on (`serve.sh` turns it on when your llama-server has it), OS/backend, VRAM in use (GTT on a unified-memory AMD box), and your method (`probe.py` unchanged at a stated commit is the default; if your method differs, say exactly how).
3. **`build: stock` or `build: patched`.** Upstream llama.cpp at any commit is stock, custom compile flags included. A fork with its own kernels or changes is patched and goes in the second table, linked in the footnote.
4. **Both arms at `--parallel 1`.** `serve.sh` sets it. If you run llama-server yourself, set it too: a baseline with more slots reads low and inflates your gain.
5. **Medians of at least 3 runs** (`probe.py` runs 3 after a warmup), with the single runs in the footnote or the sweep. If they're still climbing, warm the server up and run it again. Single-run screens belong in prose, labeled as screens.
6. **Sweeps, findings and analysis are optional and go in `sweeps/<your-card>.md`,** the same file name as in `cards/`, and the table links to it by itself. When you compare two settings change one thing at a time, or name everything that changed. Honest caveats raise the odds of a merge, they never lower them.

Run `python3 table.py --check` before you open the PR. I run `python3 table.py` after the merge, which puts your card in the README.

To refresh your own card, edit its file and keep the old pair in the footnote.

Fixes to `serve.sh` or `probe.py` are welcome as their own PR, with the card and llama.cpp build you tested on. Edits to other contributors' rows don't merge.
