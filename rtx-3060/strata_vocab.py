#!/usr/bin/env python3
"""strata_vocab.py [OUT.bin]: write draft_vocab.txt as the draft token file Strata's --mtp-draft-vocab reads.

Takes the same tokens the llama.cpp branch drafts over: the ids in file order, without repeats or ids past the
248,320-token vocabulary, the first 32,768 of them, sorted. Strata reads raw little-endian int32 ids.
Default output: draft_vocab_32k.bin next to this script."""
import hashlib
import os
import struct
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "draft_vocab.txt")
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "draft_vocab_32k.bin")
n_keep, n_vocab = 32768, 248320

ids, seen = [], set()
with open(src, encoding="ascii") as f:
    for tok in f.read().split():
        if len(ids) >= n_keep:
            break
        v = int(tok)
        if 0 <= v < n_vocab and v not in seen:
            seen.add(v)
            ids.append(v)
ids.sort()
blob = struct.pack("<%di" % len(ids), *ids)
with open(out, "wb") as f:
    f.write(blob)
print(f"{out}: {len(ids)} token ids, sha256 {hashlib.sha256(blob).hexdigest()[:16]}")
