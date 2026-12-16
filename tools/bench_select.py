#!/usr/bin/env python3
"""The benchmark's instance list: every chart set under bench/ (bench_charts.py output) that passes
  1. the UVs it uses lie in [0, 1] (tolerance 0.001): no repeated (tiled) texture
  2. at least 100 charts
An instance already has a texture (bench_charts.py skips parts without one) and is one texture's charts.
usage: bench_select.py <data dir>   writes <data dir>/bench_all.txt and prints what was excluded and why
bench_all.txt: path (relative to the data directory), charts, atlas side, source; sorted by chart count."""
import json
import sys
from collections import Counter
from pathlib import Path

if len(sys.argv) != 2: sys.exit(__doc__)
HERE = Path(sys.argv[1])   # the data directory: holds bench/ and receives the lists
TOL, MIN_CHARTS = 0.001, 100
rows, why = [], Counter()
for f in sorted((HERE / "bench").glob("*/*.json")):
    d = json.load(open(f))
    src, n = f.parent.name, len(d["charts"])
    if min(d["uv_min"]) < -TOL or max(d["uv_max"]) > 1 + TOL:
        why[(src, "UVs outside [0, 1]")] += 1
    elif n < MIN_CHARTS:
        why[(src, f"fewer than {MIN_CHARTS} charts")] += 1
    else:
        rows.append((n, f"bench/{src}/{f.name}", d["atlas"], src))
rows.sort()
with open(HERE / "bench_all.txt", "w") as out:
    for n, p, a, s in rows:
        out.write(f"{p} {n} {a} {s}\n")
kept = Counter(s for _, _, _, s in rows)
print("kept:", dict(kept), "total", len(rows))
for (s, r), c in sorted(why.items()):
    print(f"excluded: {s:10s} {r:28s} {c}")
print("atlas sides:", dict(sorted(Counter(a for _, _, a, _ in rows).items())))
