#!/usr/bin/env python3
"""Benchmark instances from a 3D model: one chart set per texture, sized in texels.
usage: bench_charts.py <model.glb|model.obj> <out dir> <name>

For every texture of the model, the UV charts drawn from it (as charts.py extracts them: outer
boundary, holes filled, rotated so the minimum-area bounding box is axis aligned), with UV coordinates
multiplied by the texture's width and height. Scale 1 is then the resolution the texture has, and 1/s
is the L2 stretch of a packing at scale s (TABI paper, appendix B). The atlas side is the texture's
longer side rounded down to a power of two (the paper's rule).

Writes <out dir>/<name>.json, or <name>_t0.json, <name>_t1.json, ... if the model has several
textures: {"name", "model", "atlas", "texture": [w, h], "uv_min": [u, v], "uv_max": [u, v],
"area_ratio": chart area / atlas area, "charts": [[[x, y], ...], ...]}, and prints one line per file.
Parts of the model without a texture are skipped and reported. Nothing is filtered here: bench_select.py
applies the benchmark's rules (UV range, chart count).

Real-World Textured Things models are an .obj without the texture images. The texture sizes come from
the texmetro.json next to the model ("texture_<i>"[0]: original "rw" x "rh"). trimesh splits the .obj
into one part per material. With as many parts as textures, each part is one instance (if the sizes
differ, the i-th material named by a usemtl line is taken to use texture i and parts are matched to
materials by their number of faces). With one texture, all parts form one instance. Anything else is
reported and skipped."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely import affinity
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))  # charts.py, also under python -I
from charts import axis_align, islands, outline, pow2_floor, texture_size  # noqa: E402


def obj_groups(src, scene):
    """{part name: (width, height, key)} for an .obj with a texmetro.json, None if it cannot be decided."""
    t = json.load(open(Path(src).with_name("texmetro.json")))
    sizes = [(t[f"texture_{i}"][0]["rw"], t[f"texture_{i}"][0]["rh"]) for i in range(t["ntex"])]
    parts = list(scene.geometry)
    if len(sizes) == 1:
        return {n: (*sizes[0], 0) for n in parts}
    if len(parts) != len(sizes):
        return None
    if len(set(sizes)) == 1:
        return {n: (*sizes[0], i) for i, n in enumerate(parts)}
    order, faces, cur = [], {}, None
    for line in open(src, errors="replace"):
        if line.startswith("usemtl"):
            cur = line.split(None, 1)[1].strip()
            if cur not in faces:
                order.append(cur)
                faces[cur] = 0
        elif line.startswith("f ") and cur is not None:
            faces[cur] += 1
    by_count = {faces[m]: i for i, m in enumerate(order)}
    if len(order) != len(sizes) or len(by_count) != len(order):
        return None
    out = {}
    for n, g in scene.geometry.items():
        i = by_count.get(len(g.faces))
        if i is None:
            return None
        out[n] = (*sizes[i], i)
    return out


def main():
    src, outdir, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    scene = trimesh.load(src, force="scene", process=False)
    meta = None
    if Path(src).suffix.lower() == ".obj":
        meta = obj_groups(src, scene)
        if meta is None:
            print(f"{name:28s} skipped: parts and textures cannot be matched")
            return
    groups, untextured = {}, 0  # key -> [w, h, [uv arrays with faces]]
    for gname, geom in scene.geometry.items():
        uv = getattr(geom.visual, "uv", None)
        if uv is None or len(uv) != len(geom.vertices):
            continue
        w, h, key = meta[gname] if meta else texture_size_or_none(geom)
        if key is None:
            untextured += 1
            continue
        groups.setdefault(key, [w, h, []])[2].append((np.asarray(uv, dtype=np.float64), np.asarray(geom.faces)))
    if not groups:
        print(f"{name:28s} skipped: no textured part ({untextured} without a texture)")
        return
    for k, (key, (w, h, parts)) in enumerate(groups.items()):
        inst = name if len(groups) == 1 else f"{name}_t{k}"
        used = np.concatenate([uv[np.unique(f)] for uv, f in parts])
        lo, hi = used.min(axis=0), used.max(axis=0)
        out, dropped = [], 0
        for uv, faces in parts:
            for tris in islands(uv, faces):
                for p in outline(tris):
                    p = axis_align(affinity.scale(p, w, h, origin=(0, 0))).simplify(0.1, preserve_topology=True)
                    if p.geom_type != "Polygon" or p.area < 1.0 or len(p.exterior.coords) < 4:
                        dropped += 1  # smaller than one texel
                        continue
                    minx, miny, _, _ = p.bounds
                    p = shapely.geometry.polygon.orient(affinity.translate(p, -minx, -miny))
                    out.append([[round(x, 3), round(y, 3)] for x, y in p.exterior.coords[:-1]])
        if not out:
            print(f"{inst:28s} skipped: no chart of at least one texel")
            continue
        atlas = pow2_floor(max(w, h))
        ratio = sum(Polygon(c).area for c in out) / (atlas * atlas)
        json.dump({"name": inst, "model": name, "atlas": atlas, "texture": [w, h],
                   "uv_min": [round(float(v), 4) for v in lo], "uv_max": [round(float(v), 4) for v in hi],
                   "area_ratio": round(ratio, 4), "charts": out}, open(outdir / f"{inst}.json", "w"))
        print(f"{inst:28s} charts {len(out):6d}  dropped(<1 texel) {dropped:6d}  texture {w} x {h}  atlas {atlas:5d}  "
              f"uv [{lo[0]:.3f}, {hi[0]:.3f}] x [{lo[1]:.3f}, {hi[1]:.3f}]  chart area / atlas {ratio:.3f}"
              + (f"  ({untextured} part(s) without a texture skipped)" if untextured and k == 0 else ""))


def texture_size_or_none(geom):
    w, h, key = texture_size(geom)
    return (w, h, key)  # key is None when the part has no texture image


if __name__ == "__main__":
    main()
