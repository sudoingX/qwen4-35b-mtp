#!/usr/bin/env python3
"""Deep-window speed probe for a live llama-server running Qwen4-35B-A3B.

probe.py times a short chat. depth.py fills the window first: exactly <depth> tokens of real source code as the
prompt, then 256 tokens out, greedy, every token clocked as it streams in. It prints the time to the first token,
the prefill and decode speed from the server's own timings, and with MTP on, how many drafted tokens were accepted.
It's the request behind the depth tables in sweeps/.

The prompt is llama.cpp's source tree, tokenized by the server: --corpus PATH, or else the tree that LLAMA_SERVER or
the llama-server on your PATH was built in, ./llama.cpp, ../llama.cpp or ~/llama.cpp. Each sweep names the tag its
tree was at (b13085 for the Strix Halo ladder), check that tag out to send the same tokens. Each depth is one request
with the prompt cache off, since each depth is a prefix of the next and a cache hit would fake the prefill. Run it
against `./serve.sh --no-mtp` and `./serve.sh` with the same window, as with probe.py. A 1M-deep prompt can take an
hour to prefill.

Usage:
    python3 depth.py 131072                                # http://127.0.0.1:8080
    python3 depth.py 1024 32768 131072 --out depth.jsonl   # plus one JSON line per depth
    python3 depth.py http://127.0.0.1:8090 262144 --corpus ~/src/llama.cpp
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

N_OUT = 256
CHUNK = 400_000  # characters of source per /tokenize call
PATTERNS = ["src/*.cpp", "src/*.h", "ggml/src/*.c", "ggml/src/*.cpp", "ggml/src/ggml-cuda/*.cu",
            "ggml/src/ggml-cuda/*.cuh", "tools/server/*.cpp", "common/*.cpp", "ggml/src/ggml-cpu/*.c",
            "ggml/src/ggml-cpu/*.cpp", "ggml/src/ggml-vulkan/*.cpp", "ggml/src/ggml-sycl/*.cpp",
            "ggml/src/ggml-metal/*.m", "ggml/src/ggml-metal/*.metal", "tests/*.cpp", "tools/*/*.cpp",
            "examples/*/*.cpp", "vendor/*/*.hpp", "vendor/*/*.h"]


def call(url, body=None, timeout=10800):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def find_corpus(given):
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [given] if given else []
    for srv in (os.environ.get("LLAMA_SERVER"), shutil.which("llama-server")):
        if srv:  # <tree>/build/bin/llama-server
            cands.append(os.path.join(os.path.dirname(os.path.realpath(srv)), "..", ".."))
    cands += [os.path.join(here, "llama.cpp"), os.path.join(here, "..", "llama.cpp"), "~/llama.cpp"]
    for c in cands:
        c = os.path.realpath(os.path.expanduser(c))
        if os.path.isdir(os.path.join(c, "ggml", "src")):
            return c
    if given:
        sys.exit(f"depth.py: {given} isn't a llama.cpp source tree (no ggml/src in it)")
    sys.exit("depth.py: no llama.cpp source tree found for the prompt, point --corpus at one "
             "(git clone https://github.com/ggml-org/llama.cpp)")


def git_rev(root):
    try:
        return subprocess.run(["git", "-C", root, "describe", "--tags", "--always"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def corpus_tokens(url, root, need):
    """The first `need` tokens of the tree in a fixed file order, tokenized by the server ~400 KB at a time."""
    files = [f for p in PATTERNS for f in sorted(glob.glob(os.path.join(root, p)))]
    toks, chunk, size = [], [], 0
    for f in files:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            part = f"// file: {os.path.relpath(f, root)}\n" + fh.read() + "\n\n"
        chunk.append(part)
        size += len(part)
        if size > CHUNK:
            toks += json.load(call(url + "/tokenize", {"content": "".join(chunk), "add_special": False}))["tokens"]
            chunk, size = [], 0
            if len(toks) >= need:
                return toks
    if chunk:
        toks += json.load(call(url + "/tokenize", {"content": "".join(chunk), "add_special": False}))["tokens"]
    if len(toks) < need:
        sys.exit(f"depth.py: {root} gives {len(toks):,} tokens of prompt, {need:,} needed")
    return toks


def run(url, depth, toks):
    body = {"prompt": toks[:depth], "n_predict": N_OUT, "ignore_eos": True, "temperature": 0,
            "cache_prompt": False, "stream": True}
    t0 = time.perf_counter()
    first = last = None
    chunks, final = 0, {}
    with call(url + "/completion", body) as r:
        for raw in r:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            d = json.loads(line[5:].strip())
            now = time.perf_counter()
            if d.get("content"):
                first = first or now
                last = now
                chunks += 1
            if d.get("stop"):
                final = d
                break
    t = final.get("timings", {})
    n = final.get("tokens_predicted") or t.get("predicted_n") or chunks
    return {
        "depth": depth, "prompt_n": t.get("prompt_n"), "n_out": n,
        "ttft_s": round(first - t0, 3) if first else None,
        "prefill_tok_s": round(t.get("prompt_per_second", 0), 1),
        "decode_tok_s": round(t.get("predicted_per_second", 0), 2),
        "decode_tok_s_client": round((n - 1) / (last - first), 2) if first and last and last > first and n > 1 else None,
        "draft_n": t.get("draft_n") or 0, "draft_n_accepted": t.get("draft_n_accepted") or 0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def took(s):
    if s is None:
        return "?"
    return f"{s / 60:.1f} min" if s >= 120 else f"{s:.1f} s"


def main():
    args, url, depths = sys.argv[1:], "http://127.0.0.1:8080", []
    opts = {"--corpus": None, "--out": None, "--label": None}
    while args:
        a = args.pop(0)
        if a in ("-h", "--help"):
            print(__doc__.strip())
            return
        if a in opts:
            if not args:
                sys.exit(f"depth.py: {a} needs a value")
            opts[a] = args.pop(0)
        elif a.startswith("http"):
            url = a
        elif a.replace(",", "").replace("_", "").isdigit():
            depths.append(int(a.replace(",", "").replace("_", "")))
        else:
            sys.exit(f"depth.py: unknown argument {a} (see --help)")
    if not depths:
        sys.exit("depth.py: give at least one depth in tokens, like: python3 depth.py 131072 (see --help)")
    url, corpus, out, label = url.rstrip("/"), opts["--corpus"], opts["--out"], opts["--label"]

    try:
        props = json.load(call(url + "/props", timeout=10))
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"depth.py: no llama-server at {url} ({e}). Start one with ./serve.sh first.")
    build = props.get("build_info", "unknown build")
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    deepest = max(depths)
    if n_ctx and deepest + N_OUT > n_ctx:
        sys.exit(f"depth.py: {deepest:,} deep plus {N_OUT} tokens out doesn't fit the server's window of {n_ctx:,}, "
                 f"start it with a bigger --ctx or go {n_ctx - 512:,} deep at most")
    root = find_corpus(corpus)
    rev = git_rev(root)

    print(f"server  {url}, llama.cpp {build}" + (f", window {n_ctx:,}" if n_ctx else ""))
    toks = corpus_tokens(url, root, deepest)
    print(f"prompt  llama.cpp source from {root}" + (f" ({rev})" if rev else "") + f", {len(toks):,} tokens read")
    try:
        for d in depths:
            print(f"depth {d:<11,}", end="", flush=True)
            try:
                r = run(url, d, toks)
            except urllib.error.HTTPError as e:
                sys.exit(f"\ndepth.py: the server answered {e.code}: {e.read().decode(errors='ignore')[:300]}")
            acc = (f", drafts accepted {r['draft_n_accepted']}/{r['draft_n']} ({r['draft_n_accepted'] / r['draft_n']:.0%})"
                   if r["draft_n"] else ", no drafts (MTP off)")
            clock = f" (client {r['decode_tok_s_client']})" if r["decode_tok_s_client"] else ""
            short = f", only {r['n_out']} tokens out: the window filled up" if r["n_out"] < N_OUT else ""
            print(f"first token {took(r['ttft_s'])}, prefill {r['prefill_tok_s']} tok/s, "
                  f"decode {r['decode_tok_s']} tok/s{clock}{acc}{short}", flush=True)
            if out:
                row = dict(r, time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), url=url, build=build, n_ctx=n_ctx,
                           corpus=root, corpus_rev=rev, label=label)
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    except KeyboardInterrupt:
        sys.exit("\nstopped")


if __name__ == "__main__":
    main()
