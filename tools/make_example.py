#!/usr/bin/env python3
"""A synthetic chart set for a first run without any download: rectangles, L shapes, C shapes (with a
cavity) and discs, sizes in texels of a 1024 x 1024 texture. Fixed seed, so the file is reproducible.
usage: make_example.py [charts=600] > examples/synthetic_600.txt"""
import math
import random
import sys

n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
r = random.Random(1)
out = []
for i in range(n):
    big = i < n // 12
    w = r.uniform(90, 220) if big else r.uniform(6, 60)
    h = r.uniform(90, 220) if big else r.uniform(6, 60)
    kind = r.choice("RRLCD") if not big else r.choice("LCC")
    if kind == "R":
        p = [(0, 0), (w, 0), (w, h), (0, h)]
    elif kind == "L":
        a, b = w * r.uniform(0.25, 0.5), h * r.uniform(0.25, 0.5)
        p = [(0, 0), (w, 0), (w, b), (a, b), (a, h), (0, h)]
    elif kind == "C":
        t = min(w, h) * r.uniform(0.15, 0.3)
        p = [(0, 0), (w, 0), (w, t), (t, t), (t, h - t), (w, h - t), (w, h), (0, h)]
    else:
        m = 16
        p = [(w / 2 + w / 2 * math.cos(2 * math.pi * j / m), w / 2 + w / 2 * math.sin(2 * math.pi * j / m)) for j in range(m)]
    out.append(p)
print(len(out))
for p in out:
    print(len(p), " ".join(f"{x:.3f} {y:.3f}" for x, y in p))
