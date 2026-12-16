#!/usr/bin/env python3
"""Check a packing on the texel grid, the same way for both packers, and draw it.
usage: validate.py xatlas <charts.json> <scale> <random|brute> <out.png> [full|half]
       validate.py tabi <tabi out.json> <out.png> [label]     (PINCH writes the same format)
The atlas side is 1024, except: tabi takes it from the packer's output file, and xatlas with
full | half takes the side stored in the chart set (charts.py --texels) or half of it.
<out.png> = - skips the drawing.
A chart owns every texel its polygon touches (conservative rasterisation). Reported:
overlap texels (owned by two charts), and the smallest gap between texels of different charts
(1 = touching texels, 2 = one empty texel in between, ...), plus texels outside the W x W atlas."""
import json
import sys

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely import affinity
from shapely.geometry import Polygon

W = 1024


def xatlas_polys(charts_json, scale, brute, size=W):
    import xatlas
    from pack_xatlas import pack, uv_mesh
    uvs, idx = uv_mesh(json.load(open(charts_json))["charts"])
    ok, _, atlas = pack(uvs, idx, scale, brute, 1, size)
    assert ok, "xatlas does not fit at this scale"
    _, tri, uv = atlas.get_mesh(0)
    uv = uv * [atlas.width, atlas.height]
    parent = np.arange(len(uv))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in tri:
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = ra
    groups = {}
    for t in tri:
        groups.setdefault(find(t[0]), []).append(Polygon(uv[t]))
    out = []
    for ps in groups.values():
        u = shapely.union_all(shapely.set_precision(np.array([p for p in ps if p.area > 0]), 1e-5))
        out.append(max(u.geoms, key=lambda g: g.area) if hasattr(u, "geoms") else u)
    return out, float(atlas.width)


def raster_check(polys, size):
    owner = np.full((size, size), -1, dtype=np.int32)
    overlap = outside = 0
    for k, p in enumerate(polys):
        if not p.is_valid:  # a self-touching outline: same area, valid topology
            p = p.buffer(0)
        minx, miny, maxx, maxy = p.bounds
        x0, y0, x1, y1 = int(np.floor(minx)), int(np.floor(miny)), int(np.ceil(maxx)), int(np.ceil(maxy))
        shapely.prepare(p)
        if (x1 - x0) * (y1 - y0) > 4096:
            # Large chart: the exact test only where it can matter. A plain polygon fill (accurate to about
            # a texel) splits the box into texels at least 3 from the fill's boundary on the inside (owned),
            # on the outside (not owned), and a band in between that gets the exact test below.
            pad = 4
            img = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
            dr = ImageDraw.Draw(img)
            for g in (p.geoms if hasattr(p, "geoms") else [p]):
                dr.polygon([(x - x0 + pad, y - y0 + pad) for x, y in g.exterior.coords], fill=1)
                for ring in g.interiors:
                    dr.polygon([(x - x0 + pad, y - y0 + pad) for x, y in ring.coords], fill=0)
            m = np.asarray(img, dtype=bool)
            dil, ero = m.copy(), m.copy()
            for _ in range(3):  # 3 x 3 dilation / erosion, three times
                d2, e2 = dil.copy(), ero.copy()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        sh = np.roll(np.roll(dil, dy, 0), dx, 1); d2 |= sh
                        sh = np.roll(np.roll(ero, dy, 0), dx, 1); e2 &= sh
                dil, ero = d2, e2
            core = ero[pad:-pad, pad:-pad]
            by, bx = np.nonzero((dil & ~ero)[pad:-pad, pad:-pad])
            hit = core.copy()
            if len(bx):
                boxes = shapely.box(bx + x0, by + y0, bx + x0 + 1, by + y0 + 1)
                inb = shapely.contains(p, boxes)
                edge = shapely.intersects(p, boxes) & ~inb
                inb[edge] = shapely.area(shapely.intersection(p, boxes[edge])) > 1e-9
                hit[by, bx] = inb
            ty, tx = np.nonzero(hit)
            tx, ty = tx + x0, ty + y0
            inside = (tx >= 0) & (tx < size) & (ty >= 0) & (ty < size)
            outside += int((~inside).sum())
            tx, ty = tx[inside], ty[inside]
            overlap += int((owner[ty, tx] >= 0).sum())
            owner[ty, tx] = k
            continue
        for yb in range(y0, y1, 256):                    # bands of rows keep the box arrays small
            xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(yb, min(y1, yb + 256)))
            boxes = shapely.box(xs, ys, xs + 1, ys + 1)
            hit = shapely.contains(p, boxes)             # texels inside the chart need no area test
            edge = shapely.intersects(p, boxes) & ~hit
            # a polygon that only touches a texel's edge does not use it
            hit[edge] = shapely.area(shapely.intersection(p, boxes[edge])) > 1e-9
            tx, ty = xs[hit], ys[hit]
            inside = (tx >= 0) & (tx < size) & (ty >= 0) & (ty < size)
            outside += int((~inside).sum())
            tx, ty = tx[inside], ty[inside]
            overlap += int((owner[ty, tx] >= 0).sum())
            owner[ty, tx] = k
    gap = None
    for dist in (1, 2, 3, 4):
        bad = False
        for dx in range(-dist, dist + 1):
            for dy in range(-dist, dist + 1):
                if max(abs(dx), abs(dy)) != dist:
                    continue
                a = owner[max(dy, 0):size + min(dy, 0), max(dx, 0):size + min(dx, 0)]
                b = owner[max(-dy, 0):size + min(-dy, 0), max(-dx, 0):size + min(-dx, 0)]
                if ((a >= 0) & (b >= 0) & (a != b)).any():
                    bad = True
        if bad:
            gap = dist
            break
    return overlap, outside, gap, float((owner >= 0).mean())


def draw(polys, size, title, path, flip=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    rng = np.random.default_rng(1)
    ax.add_collection(PolyCollection([np.asarray(p.exterior.coords) for p in polys if p.geom_type == "Polygon"],
                                     facecolors=rng.uniform(0.35, 0.95, (len(polys), 3)), edgecolors="k", linewidths=0.2))
    ax.plot([0, size, size, 0, 0], [0, 0, size, size, 0], "k-", lw=1)
    ax.set_xlim(-4, size + 4); ax.set_ylim(-4, size + 4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
    if flip:
        ax.invert_yaxis()  # this packer has y = 0 at the top
    fig.savefig(path, bbox_inches="tight")


def main():
    size = W
    if sys.argv[1] == "tabi":
        d = json.load(open(sys.argv[2]))
        polys = [Polygon(c["poly"]) for c in d["charts"]]
        size = int(d.get("atlas", W))
        name = sys.argv[4] if len(sys.argv) > 4 else "TABI re-implementation"
        label, png = f"{name}, scale {d['scale']:.4f}", sys.argv[3]
    else:
        if len(sys.argv) > 6:
            a = json.load(open(sys.argv[2]))["atlas"]
            size = a if sys.argv[6] == "full" else a // 2
        polys, extent = xatlas_polys(sys.argv[2], float(sys.argv[3]), sys.argv[4] == "brute", size)
        label, png = f"xatlas {sys.argv[4]}, scale {sys.argv[3]}", sys.argv[5]
    area = sum(p.area for p in polys) / (size * size)
    overlap, outside, gap, cover = raster_check(polys, size)
    print(f"{label}: atlas {size}, charts {len(polys)}, chart area {area * 100:.1f}% of the atlas, texels used {cover * 100:.1f}%, "
          f"overlap texels {overlap}, texels outside {outside}, smallest gap between charts "
          f"{'more than 4' if gap is None else gap} texel(s)")
    if png != "-":
        draw(polys, size, f"{label} — chart area {area * 100:.1f}%", png, flip=sys.argv[1] == "tabi")


if __name__ == "__main__":
    main()
