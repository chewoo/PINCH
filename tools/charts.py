#!/usr/bin/env python3
"""Extract the UV charts (islands) of a 3D model as polygons.
usage: charts.py <model.glb> <out.json> [--texels]
Output: {"name", "charts": [[[x, y], ...], ...]} — outer boundary of every chart, holes filled,
pre-rotated so its minimum-area bounding box is axis aligned, and scaled so that the total chart
area equals W*W with W = 1024. A packing at uniform scale s into a W x W atlas then has density s^2.

--texels sizes the charts the way the TABI paper does (appendix B) instead: UV coordinates times the
dimensions of the texture the chart is drawn from (1024 x 1024 if it has none), so that scale 1 is
the resolution the artist chose and 1/s is the L2 stretch of a packing at scale s. The output gets
"atlas": the "full" atlas side. One texture: its longer side rounded down to a power of two (the
paper's rule). Several textures (the paper has one per chart set; we merge a model into one atlas):
the smallest power of two whose square holds the squares of all of them.

Real-World Textured Things models come as an .obj without its texture images. Their sizes are then read
from the texmetro.json next to the model (the dataset's own statistics: "texture_<i>"[0] has the
original width "rw" and height "rh"). If the textures differ in size, the i-th material named by a
usemtl line in the .obj is taken to use texture i, and the parts trimesh splits the model into are
matched to the materials by their number of faces."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely import affinity
from shapely.geometry import Polygon

W = 1024.0


def islands(uv, faces):
    """Triangles grouped by UV connectivity (shared welded UV vertices)."""
    key = np.round(uv, 6)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    f = inv[faces]
    parent = np.arange(inv.max() + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in f:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    groups = {}
    for tri, (a, _, _) in zip(faces, f):
        groups.setdefault(find(a), []).append(uv[tri])
    return list(groups.values())


def outline(tris):
    """Outer boundaries of the union of an island's triangles (one polygon per connected part)."""
    polys = [Polygon(t) for t in tris]
    polys = [p for p in polys if p.is_valid and p.area > 0]
    if not polys:
        return []
    u = shapely.union_all(shapely.set_precision(np.array(polys), 1e-7))
    parts = list(u.geoms) if u.geom_type in ("MultiPolygon", "GeometryCollection") else [u]
    return [Polygon(p.exterior) for p in parts if p.geom_type == "Polygon" and p.area > 0]


def axis_align(p):
    r = p.minimum_rotated_rectangle
    if r.geom_type != "Polygon":
        return p
    xs, ys = r.exterior.coords.xy
    ang = math.degrees(math.atan2(ys[1] - ys[0], xs[1] - xs[0]))
    return affinity.rotate(p, -ang, origin="centroid")


def texture_size(geom):
    """(width, height, key) of the image a geometry's UVs address; key tells textures apart."""
    m = getattr(geom.visual, "material", None)
    for a in ("baseColorTexture", "image", "emissiveTexture", "normalTexture", "metallicRoughnessTexture", "occlusionTexture"):
        img = getattr(m, a, None)
        if img is not None:
            return img.size[0], img.size[1], hashlib.md5(img.tobytes()).hexdigest()
    return int(W), int(W), None


def texmetro_sizes(src, scene):
    """{geometry name: (width, height, key)} from the texmetro.json next to an .obj, or {} if there is none."""
    meta = Path(src).with_name("texmetro.json")
    if Path(src).suffix.lower() != ".obj" or not meta.exists():
        return {}
    t = json.load(open(meta))
    sizes = [(t[f"texture_{i}"][0]["rw"], t[f"texture_{i}"][0]["rh"]) for i in range(t["ntex"])]
    if len(set(sizes)) == 1:  # every part has the same size: all textures count once for the atlas side
        names = list(scene.geometry)
        return {n: (*sizes[0], f"tex{min(i, len(sizes) - 1)}") for i, n in enumerate(names)} | {"_ntex": len(sizes), "_size": sizes[0]}
    order, faces = [], {}
    cur = None
    for line in open(src, errors="replace"):
        if line.startswith("usemtl"):
            cur = line.split(None, 1)[1].strip()
            if cur not in faces:
                order.append(cur); faces[cur] = 0
        elif line.startswith("f ") and cur is not None:
            faces[cur] += 1
    if len(order) != len(sizes):
        raise SystemExit(f"{src}: {len(order)} materials but {len(sizes)} textures of different sizes")
    by_count = {faces[m]: i for i, m in enumerate(order)}
    if len(by_count) != len(order):
        raise SystemExit(f"{src}: two materials have the same number of faces")
    out = {}
    for n, g in scene.geometry.items():
        i = by_count.get(len(g.faces))
        if i is None:
            raise SystemExit(f"{src}: part {n} ({len(g.faces)} faces) matches no material")
        out[n] = (*sizes[i], f"tex{i}")
    return out


def pow2_floor(v):
    return 1 << (int(v).bit_length() - 1)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    texels = "--texels" in sys.argv[3:]
    scene = trimesh.load(src, force="scene", process=False)
    polys, sides = [], {}
    meta = texmetro_sizes(src, scene) if texels else {}
    for gname, geom in scene.geometry.items():
        uv = getattr(geom.visual, "uv", None)
        if uv is None or len(uv) != len(geom.vertices):
            continue
        tw, th, key = meta[gname] if gname in meta else texture_size(geom) if texels else (1, 1, None)
        found = []
        for tris in islands(np.asarray(uv, dtype=np.float64), np.asarray(geom.faces)):
            found.extend(outline(tris))
        if found:
            sides[key] = pow2_floor(max(tw, th))
        polys.extend(affinity.scale(p, tw, th, origin=(0, 0)) for p in found)
    if "_ntex" in meta:  # same-size textures: the atlas has to hold all of them, used by a part or not
        sides = {f"tex{i}": pow2_floor(max(meta["_size"])) for i in range(meta["_ntex"])}
    total = sum(p.area for p in polys)
    k = 1.0 if texels else math.sqrt(W * W / total)
    full = 1
    while texels and full * full < sum(v * v for v in sides.values()):
        full *= 2
    out, dropped = [], 0
    for p in polys:
        p = axis_align(affinity.scale(p, k, k, origin=(0, 0)))
        p = p.simplify(0.1, preserve_topology=True)
        if p.geom_type != "Polygon" or p.area < 1.0 or len(p.exterior.coords) < 4:
            dropped += 1  # smaller than one texel at 100% fill
            continue
        minx, miny, _, _ = p.bounds
        p = shapely.geometry.polygon.orient(affinity.translate(p, -minx, -miny))
        out.append([[round(x, 3), round(y, 3)] for x, y in p.exterior.coords[:-1]])
    area = sum(Polygon(c).area for c in out)
    if texels:
        json.dump({"name": Path(src).stem, "atlas": full, "textures": sorted(sides.values(), reverse=True), "charts": out}, open(dst, "w"))
        bw = max(max(x for x, _ in c) for c in out)
        bh = max(max(y for _, y in c) for c in out)
        print(f"{Path(src).stem:26s} charts {len(out):5d}  dropped(<1 texel) {dropped:5d}  textures {len(sides):3d}  full atlas {full:5d}  "
              f"chart area / full atlas {area / (full * full):.3f}  largest chart box {bw:.0f} x {bh:.0f}")
        return
    json.dump({"name": Path(src).stem, "charts": out}, open(dst, "w"))
    print(f"{Path(src).stem:26s} charts {len(out):5d}  dropped(<1 texel) {dropped:5d}  area kept {area / (W * W):.3f}  "
          f"max vertices {max(len(c) for c in out)}  largest chart {max(Polygon(c).area for c in out) / (W * W):.3f}")


if __name__ == "__main__":
    main()
