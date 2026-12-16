#!/usr/bin/env python3
"""Summary of run.sh bench: mean stretch (64 / best scale index) and median time per method.
The time of an instance is the median of its warm runs: every process prints the time of each repeat
("times ..."), and the first repeat of a process, which allocates the buffers, is dropped.
usage: summary.py out/bench.raw"""
import re
import statistics as st
import sys
from collections import defaultdict

if len(sys.argv) != 2:
    sys.exit(__doc__)
K, R, bad = defaultdict(dict), defaultdict(lambda: defaultdict(list)), set()
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) < 5 or not f[0].startswith("pass"):
        continue
    k = re.search(r"best (\d+)/64", l)
    t = re.search(r"times ([\d. ]+)", l)
    if not k or not t or len(t[1].split()) < 2:
        bad.add((f[1], f[2]))
        continue
    K[f[1]][f[2]] = int(k[1])
    R[f[1]][f[2]] += [float(x) for x in t[1].split()][1:]


def iqr(v):
    s = sorted(v)
    return (s[min(len(s) - 1, int(.75 * len(s)))] - s[int(.25 * len(s))]) / st.median(s)


T = {m: {b: st.median(v) for b, v in R[m].items()} for m in R}
for meth in K:
    fit = [b for b in K[meth] if K[meth][b] > 0]
    print(f"{meth:6s} {len(fit)} of {len(K[meth])} instances fit; mean stretch {st.mean(64 / K[meth][b] for b in fit):.3f}; "
          f"median time {st.median(T[meth][b] for b in fit):.2f} ms; slowest {max(T[meth][b] for b in fit):.1f} ms; "
          f"runs per instance {min(len(R[meth][b]) for b in fit)}; interquartile range / median: "
          f"median {100 * st.median(iqr(R[meth][b]) for b in fit):.1f}%, largest {100 * max(iqr(R[meth][b]) for b in fit):.1f}%")
if "pinch" in K and "tabi" in K:
    both = [b for b in K["pinch"] if K["tabi"].get(b, 0) > 0 and K["pinch"][b] > 0]
    print(f"PINCH against TABI on {len(both)}: scale larger on {sum(K['pinch'][b] > K['tabi'][b] for b in both)}, "
          f"equal on {sum(K['pinch'][b] == K['tabi'][b] for b in both)}, smaller on {sum(K['pinch'][b] < K['tabi'][b] for b in both)}; "
          f"time ratio per instance, median {st.median(T['pinch'][b] / T['tabi'][b] for b in both):.2f}")
if bad:
    print(f"NO RESULT on {len(bad)} runs (see the raw file): " + ", ".join(f"{m} {b}" for m, b in sorted(bad)[:8]))
    sys.exit(1)
