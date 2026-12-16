#!/usr/bin/env python3
"""bench80.txt and bench_excluded.txt: the instances of bench_all.txt that the paper reports on, and those it leaves out.
Rule: an instance is left out when at least 30% of its charts are shorter than two texels at half atlas
size, before any downscaling (the longer side of the chart's bounding box, in texels of the half-size atlas, < 2).
Reason: xatlas enlarges every chart to whole texels (paper, Appendix "Validating the Scale of xatlas"), so on such
instances its scale is set by the footprint of the small charts and not by its placement. The rule looks at the
input only, not at any packer's result. It leaves out 8 of the 88 (the next share below the threshold is 25%).
Same columns as bench_all.txt; bench_excluded.txt has the share as a fifth column.
usage: bench_exclude.py <data dir>   (after bench_select.py)"""
import json
import sys
from pathlib import Path

if len(sys.argv) != 2: sys.exit(__doc__)
HERE = Path(sys.argv[1])   # the data directory: holds bench/ and receives the lists
THRESHOLD, SHORT = 0.30, 2.0
keep, drop = [], []
for line in open(HERE / "bench_all.txt"):
    path = line.split()[0]
    charts = json.load(open(HERE / path))["charts"]
    long_side = [max(max(p[0] for p in c) - min(p[0] for p in c), max(p[1] for p in c) - min(p[1] for p in c)) / 2 for c in charts]
    share = sum(v < SHORT for v in long_side) / len(charts)
    (drop if share >= THRESHOLD else keep).append((line.rstrip("\n"), share))
with open(HERE / "bench80.txt", "w") as f:
    f.writelines(l + "\n" for l, _ in keep)
with open(HERE / "bench_excluded.txt", "w") as f:
    f.writelines(f"{l} {s:.3f}\n" for l, s in sorted(drop, key=lambda r: -r[1]))
print(f"kept {len(keep)} (largest share {max(s for _, s in keep):.3f}), left out {len(drop)}:")
for l, s in sorted(drop, key=lambda r: -r[1]): print(f"  {Path(l.split()[0]).stem:28s} {int(l.split()[1]):6d} charts  share {s:.3f}")
