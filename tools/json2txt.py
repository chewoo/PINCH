#!/usr/bin/env python3
"""A chart set {"charts": [[[x, y], ...], ...]} as the packers' text input: n, then per chart m and m "x y" pairs.
usage: json2txt.py <in.json> <out.txt>"""
import json
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
charts = json.load(open(sys.argv[1]))["charts"]
with open(sys.argv[2], "w") as f:
    f.write(f"{len(charts)}\n")
    for c in charts:
        f.write(f"{len(c)} " + " ".join(f"{x} {y}" for x, y in c) + "\n")
