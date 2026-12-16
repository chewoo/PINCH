#!/usr/bin/env python3
"""Largest uniform chart scale at which xatlas packs a chart set into one W x W atlas.
usage: pack_xatlas.py <charts.json> [random|brute] [padding] [full|half]
Prints: name, mode, charts, best scale s, density s^2, seconds of the successful pack at s, total seconds.
With full | half (chart sets in texels, charts.py --texels) the atlas side is the one stored in the
file or half of it, and the scale is searched the way the TABI paper does for xatlas: a binary
search over the 64 scales k/64. Prints the best k, the L2 stretch 64/k, and the same two times.
XATLAS_REPEAT=n (full | half only): the whole search n times, the fastest kept; then also printed: "setup" = the
seconds of building the xatlas mesh (Atlas() + add_uv_mesh) and "generate" = the seconds inside atlas.generate(),
both summed over the packs of the fastest search, and "repeats n". Clock: time.perf_counter().
XATLAS_ABOVE=<k> (full | half only): k is the bisection's result; pack every larger scale, largest first, until one
fits (the bisection misses these when success is not monotonic in the scale); scales above scale_bound() are skipped
(charts cannot fit by area). Prints "bisection k", the area bound, the true best,
the seconds of the pack at it (nan if k stands) and the seconds and number of the extra packs.
XATLAS_LAYOUT=<dir> (full | half only): also save the layout at the best scale as <dir>/<name>.json."""
import json
import os
import sys
import time

import mapbox_earcut as earcut
import numpy as np
import xatlas

W = 1024


def uv_mesh(charts):
    """All charts triangulated into one UV mesh, laid out apart from each other (input layout is irrelevant)."""
    uvs, idx, x0 = [], [], 0.0
    for c in charts:
        v = np.asarray(c, dtype=np.float64)
        tri = earcut.triangulate_float64(v, np.array([len(v)], dtype=np.uint32)).reshape(-1, 3)
        idx.append(tri + sum(len(u) for u in uvs))
        uvs.append(v + [x0, 0.0])
        x0 += v[:, 0].max() + 8.0
    return np.concatenate(uvs).astype(np.float32), np.concatenate(idx).astype(np.uint32)


def pack(uvs, idx, scale, brute, padding, W=W, times=None):
    s0 = time.perf_counter()
    atlas = xatlas.Atlas()
    atlas.add_uv_mesh(uvs, idx)
    po = xatlas.PackOptions()
    po.resolution, po.texels_per_unit, po.padding = W, scale, padding
    po.bruteForce, po.rotate_charts, po.rotate_charts_to_axis = brute, True, False
    po.bilinear, po.blockAlign, po.create_image = os.environ.get("XATLAS_BILINEAR", "1") == "1", False, False
    t0 = time.perf_counter()
    atlas.generate(pack_options=po)
    t1 = time.perf_counter()
    if times is not None:
        times[0] += t0 - s0; times[1] += t1 - t0
    ok = atlas.atlas_count == 1 and atlas.width <= W and atlas.height <= W
    return ok, t1 - t0, atlas


def save_layout(d, uvs, idx, atlas, k, aw, out):
    """The packing as a layout file (tabi's format): every chart's polygon in atlas texels. Returns notes for a log."""
    vmap, _, uv = atlas[0]
    pos = np.zeros((len(uvs), 2)); pos[vmap] = uv * [atlas.width, atlas.height]
    used = np.zeros(len(uvs), bool); used[np.unique(idx)] = True   # vertices the triangulation dropped have no position
    charts, o, shrunk = [], 0, 0
    for i, c in enumerate(d["charts"]):
        u = used[o:o + len(c)]; p = pos[o:o + len(c)][u]; v = np.asarray(c, float)[u]; o += len(c)
        want, got = np.sort(np.ptp(v, axis=0)) * k / 64, np.sort(np.ptp(p, axis=0))
        shrunk += bool(got[1] < want[1] - 3)                       # xatlas scales down a chart larger than the atlas
        charts.append({"id": i, "poly": p.round(6).tolist()})
    json.dump({"atlas": aw, "scale": k / 64, "charts": charts}, open(out, "w"))
    return f"dropped vertices {int((~used).sum())} shrunk charts {shrunk}"


def bisection_failures(kb, NS=64):
    """The scales the bisection tried and found too large, given that it ended at kb."""
    lo, hi, bad, first = 0, NS + 1, set(), True
    while hi - lo > 1:
        k = NS if first else (lo + hi) // 2
        first = False
        if k <= kb:
            lo = k
        else:
            hi = k; bad.add(k)
    return bad


def scale_bound(charts, aw, NS=64, g=0.5):
    """Largest k whose charts can fit by area: charts kept one texel apart are disjoint after growing each by half a
    texel, and the grown charts lie inside the atlas grown by half a texel. No packing above it can succeed."""
    A = P = 0.0
    for c in charts:
        v = np.asarray(c, float); x, y = v[:, 0], v[:, 1]
        A += abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2
        P += np.hypot(*(v - np.roll(v, -1, 0)).T).sum()
    k = NS
    while k > 0 and (k / NS) ** 2 * A + (k / NS) * g * P + len(charts) * np.pi * g * g > (aw + 2 * g) ** 2:
        k -= 1
    return k


def above(d, uvs, idx, mode, padding, size, aw, kb, NS=64):
    """Every scale above the bisection's result kb, largest first, until one fits: the true best of the 64 scales.
    Scales the bisection already found too large are not packed again, nor those above the area bound."""
    bad, packs, t0, best, t_best, charts = bisection_failures(kb), 0, time.perf_counter(), kb, float("nan"), 0
    kmax = scale_bound(d["charts"], aw)
    for k in range(kmax, kb, -1):
        if k in bad:
            continue
        ok, secs, atlas = pack(uvs, idx, k / NS, mode == "brute", padding, aw)
        packs += 1
        if ok:
            best, t_best, charts = k, secs, atlas.chart_count
            if os.environ.get("XATLAS_LAYOUT"):
                note = save_layout(d, uvs, idx, atlas, k, aw, f"{os.environ['XATLAS_LAYOUT']}/{d['name']}.json")
                print(d["name"], size, "k", k, note, file=sys.stderr, flush=True)
            break
    print(f"{d['name']:26s} xatlas-{mode:6s} pad {padding} charts {len(d['charts']):5d}  atlas {aw} ({size})  bisection {kb}/{NS}  bound {kmax}/{NS}  "
          f"best {best}/{NS}  stretch {NS / best:.3f}  pack {t_best:9.3f} s  extra {time.perf_counter() - t0:10.3f} s  packs {packs}", flush=True)


def main():
    d = json.load(open(sys.argv[1]))
    mode = sys.argv[2] if len(sys.argv) > 2 else "random"
    padding = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    uvs, idx = uv_mesh(d["charts"])
    t_start = time.time()
    size = sys.argv[4] if len(sys.argv) > 4 else None
    if size:
        aw = d["atlas"] if size == "full" else d["atlas"] // 2
        if os.environ.get("XATLAS_ABOVE"):
            return above(d, uvs, idx, mode, padding, size, aw, int(os.environ["XATLAS_ABOVE"]))
        rep = int(os.environ.get("XATLAS_REPEAT", "0"))
        best = None
        for _ in range(max(1, rep)):
            t_start = time.perf_counter()
            NS, lo, hi, t_lo, charts, packs, times = 64, 0, 65, float("nan"), 0, 0, [0.0, 0.0]   # lo fits, hi does not
            while hi - lo > 1:
                k = 64 if packs == 0 else (lo + hi) // 2                    # scale 1 first: often it fits
                ok, secs, atlas = pack(uvs, idx, k / NS, mode == "brute", padding, aw, times)
                packs += 1
                if ok:
                    lo, t_lo, charts, kept = k, secs, atlas.chart_count, atlas
                else:
                    hi = k
            run = (time.perf_counter() - t_start, lo, t_lo, charts, packs, times)
            if best is not None and run[1] != best[1]:
                print(f"{d['name']} xatlas-{mode} {size}: best {run[1]} differs from an earlier repeat ({best[1]})", file=sys.stderr)
            if best is None or run[0] < best[0]:
                best = run
        search, lo, t_lo, charts, packs, times = best
        st = f"{NS / lo:.3f}" if lo else "inf"
        if os.environ.get("XATLAS_LAYOUT") and lo:                          # the layout of the last repeat's best scale
            note = save_layout(d, uvs, idx, kept, lo, aw, f"{os.environ['XATLAS_LAYOUT']}/{d['name']}.json")
            print(d["name"], size, "k", lo, note, file=sys.stderr, flush=True)
        extra = f"  setup {times[0]:.3f} s  generate {times[1]:.3f} s  repeats {rep}" if rep else ""
        print(f"{d['name']:26s} xatlas-{mode:6s} pad {padding} charts {charts:5d}/{len(d['charts']):5d}  atlas {aw} ({size})  "
              f"best {lo}/{NS}  stretch {st}  pack {t_lo:7.3f} s  search {search:7.3f} s  packs {packs}{extra}", flush=True)
        return
    lo, hi, t_lo, charts = 0.0, 1.0, float("nan"), 0
    s = 0.7
    for _ in range(11):  # bisection, final interval about 0.1% of the scale
        ok, secs, atlas = pack(uvs, idx, s, mode == "brute", padding)
        if ok:
            lo, t_lo, charts = s, secs, atlas.chart_count
        else:
            hi = s
        s = (lo + hi) / 2 if lo > 0 else s / 2
    print(f"{d['name']:26s} xatlas-{mode:6s} pad {padding} charts {charts:5d}/{len(d['charts']):5d}  scale {lo:.4f}  "
          f"density {lo * lo * 100:5.1f}%  pack {t_lo:7.2f} s  search {time.time() - t_start:7.1f} s", flush=True)


if __name__ == "__main__":
    main()
