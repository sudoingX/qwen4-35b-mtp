#!/usr/bin/env python3
"""Builds the speed table in README.md from cards/, one file per card.

A new card is one new file in cards/, so two people adding cards never touch the same lines. The README part between
the speed-table markers is generated, don't edit it by hand.

Usage:
    python3 table.py            # rewrite the tables in README.md
    python3 table.py --check    # check every card file, change nothing (run this before a PR)
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
README = ROOT / "README.md"
START, END = "<!-- speed-table:start -->", "<!-- speed-table:end -->"
KEYS = ("card", "baseline", "mtp", "n-max", "acceptance", "build", "by")
HEAD = ("| Card | Baseline tok/s | With MTP tok/s | n-max | Acceptance | Contributor |\n"
        "|---|---|---|---|---|---|")


def load(path):
    """One card file: `key: value` lines between two --- lines, then the footnote."""
    m = re.match(r"---\n(.*?)\n---\n(.*)\Z", path.read_text(encoding="utf-8").replace("\r\n", "\n"), re.S)
    if not m:
        raise ValueError("needs a --- block at the top, copy an existing card")
    row = {}
    for line in filter(str.strip, m[1].split("\n")):
        key, sep, value = line.partition(":")
        if not sep or key.strip() not in KEYS:
            raise ValueError(f"unknown line {line!r}, the keys are {', '.join(KEYS)}")
        row[key.strip()] = value.strip().strip('"')
    missing = [k for k in KEYS if not row.get(k)]
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")
    for key in ("baseline", "mtp", "acceptance"):
        if not re.fullmatch(r"\d+\.\d+", row[key]):
            raise ValueError(f"{key} should be a plain number like 62.9, not {row[key]!r}")
    if not row["n-max"].isdigit():
        raise ValueError(f"n-max should be a whole number, not {row['n-max']!r}")
    if not 0 < float(row["acceptance"]) <= 1:
        raise ValueError(f"acceptance goes from 0 to 1, not {row['acceptance']}")
    if row["build"] not in ("stock", "patched"):
        raise ValueError(f"build is stock or patched, not {row['build']!r}")
    if any("|" in v for v in row.values()):
        raise ValueError("no | in the values, it breaks the table")
    row["note"] = " ".join(m[2].split()).replace("](../", "](")  # links are written from cards/, the README sits one up
    if not row["note"]:
        raise ValueError("the footnote under the second --- is empty")
    row["sweep"] = f"sweeps/{path.name}" if (ROOT / "sweeps" / path.name).exists() else ""
    return row


def table(rows):
    rows = sorted(rows, key=lambda r: (-float(r["mtp"]), r["card"]))
    out = [HEAD]
    for r in rows:
        name = f"[{r['card']}]({r['sweep']})" if r["sweep"] else r["card"]
        out.append(f"| {name} | {r['baseline']} | {r['mtp']} | {r['n-max']} | {r['acceptance']} | {r['by']} |")
    out.append("")
    out += [f"\\* {r['card']}: {r['note']}" for r in rows]
    return "\n".join(out)


def main():
    if sys.argv[1:] not in ([], ["--check"]):
        sys.exit(__doc__)
    rows, bad = [], 0
    for path in sorted((ROOT / "cards").glob("*.md")):
        try:
            rows.append(load(path))
        except ValueError as e:
            print(f"cards/{path.name}: {e}", file=sys.stderr)
            bad += 1
    if bad:
        sys.exit(1)
    if sys.argv[1:]:
        print(f"{len(rows)} cards, all good")
        return
    text = table([r for r in rows if r["build"] == "stock"])
    patched = [r for r in rows if r["build"] == "patched"]
    if patched:
        text += ("\n\n### On a patched llama.cpp\n\nSame test on a fork with its own kernels, so these don't compare "
                 "with the stock rows above. My own patched builds are in [strix-halo/](strix-halo/) and "
                 "[rtx-3060/](rtx-3060/).\n\n" + table(patched))
    readme = README.read_text(encoding="utf-8")
    if readme.count(START) != 1 or readme.count(END) != 1:
        sys.exit("README.md needs one pair of speed-table markers")
    before, rest = readme.split(START)
    after = rest.split(END)[1]
    README.write_text(f"{before}{START}\n{text}\n{END}{after}", encoding="utf-8")
    print(f"README.md: {len(rows)} cards")


if __name__ == "__main__":
    main()
