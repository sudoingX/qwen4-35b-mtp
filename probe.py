#!/usr/bin/env python3
"""Speed probe for a live llama-server running Qwen4-35B-A3B.

It sends the request behind every number in the README (the is_prime chat, greedy, 512 tokens out) and reads the
server's own timings: decode tok/s, and with MTP on, how many drafted tokens the model accepted. Run it once against
`./serve.sh --no-mtp` and once against `./serve.sh`, same card, same window, nothing else changed. The paired
difference is the number worth sharing.

Usage:
    python3 probe.py                              # http://127.0.0.1:8080, one warmup and 3 runs
    python3 probe.py http://127.0.0.1:8090 --runs 5
"""
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import urllib.error
import urllib.request

PROMPT = "Write a Python function is_prime(n), then say in one sentence how it works."


def call(url, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gpu_name(url):
    """the GPU behind a local server: nvidia-smi, else the first device llama-server lists (AMD, Intel, Apple)"""
    if not any(h in url for h in ("127.0.0.1", "localhost", "[::1]")):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if out:
            return out.splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    for srv in (os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
                os.path.join(here, "llama.cpp", "build", "bin", "llama-server")):
        if not srv or not os.path.isfile(srv):
            continue
        try:
            r = subprocess.run([srv, "--list-devices"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        # e.g. "  Vulkan0: Radeon 8060S Graphics (RADV GFX1151) (117760 MiB, 117755 MiB free)"
        names = re.findall(r"^\s*[A-Za-z]+\d+: (.+?) \(\d+ MiB, \d+ MiB free\)\s*$", r.stdout + r.stderr, re.M)
        if names:
            return names[0]
    return None


def main():
    args, url, runs = sys.argv[1:], "http://127.0.0.1:8080", 3
    while args:
        a = args.pop(0)
        if a == "--runs":
            runs = int(args.pop(0))
        elif a in ("-h", "--help"):
            print(__doc__.strip())
            return
        else:
            url = a
    url = url.rstrip("/")

    try:
        props = call(url + "/props", timeout=10)
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"probe.py: no llama-server at {url} ({e}). Start one with ./serve.sh first.")
    build = props.get("build_info", "unknown build")
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 512,
            "temperature": 0, "top_k": 1, "stream": False}

    print(f"server  {url}, llama.cpp {build}")
    call(url + "/v1/chat/completions", dict(body, max_tokens=32))          # warmup
    speeds, drafted, accepted = [], 0, 0
    for i in range(1, runs + 1):
        t = call(url + "/v1/chat/completions", body)["timings"]
        speeds.append(t["predicted_per_second"])
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        drafted, accepted = drafted + dn, accepted + da
        acc = f", drafts accepted {da}/{dn} ({da / dn:.0%})" if dn else ", no drafts (MTP off)"
        print(f"run {i}   {t['predicted_n']} tokens, {t['predicted_per_second']:.2f} tok/s{acc}")

    med, mean = statistics.median(speeds), statistics.mean(speeds)
    mtp = f"MTP on, {accepted / drafted:.0%} of drafts accepted" if drafted else "MTP off"
    print(f"\nmedian  {med:.1f} tok/s (mean {mean:.1f}) over {runs} runs, {mtp}")
    gpu = gpu_name(url)
    print(f"share   Qwen4-35B-A3B{' on ' + gpu if gpu else ''}, llama.cpp {build}: {med:.1f} tok/s, {mtp}")


if __name__ == "__main__":
    main()
