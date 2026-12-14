#!/usr/bin/env python3
"""Fragmentation of an object table: objects of one category (synonym family) that touch (point gap < 10 cm) are linked;
connected groups of >= 2 objects are taken as one real object split into pieces. Same rule for our tables (objects'
own points) and for the reviewed Recon3D v4.x tables (their Gaussians, from objects.bin + the scene .splat, moved into
our frame). Reports the number of objects, of such groups, pieces per group, per category, and the largest groups.

    .venv/bin/python -m autonav.objects.fragments --scene i2103 i1811 ib95 --methods o3d
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from autonav.objects.scene import OUT

FAM = {"table": "table", "desk": "table", "coffee table": "table", "cabinet": "cabinet", "wardrobe": "cabinet",
       "shelf": "cabinet", "bookshelf": "cabinet", "nightstand": "cabinet", "sofa": "sofa", "armchair": "sofa",
       "monitor": "monitor", "tv": "monitor", "lamp": "light", "ceiling light": "light", "floor lamp": "light",
       "chair": "chair", "stool": "chair"}
GAP = 0.10


def fam(l):
    return FAM.get(l, l)


def groups(objs, pts, gap=GAP):
    """objs: list of (id, label); pts: {id: (n, 3)}; returns list of groups (lists of ids) with >= 2 members"""
    by = defaultdict(list)
    for i, l in objs:
        if l and len(pts.get(i, [])) > 0:
            by[fam(l)].append(i)
    out = []
    for f, ids in by.items():
        if len(ids) < 2:
            continue
        trees = {i: cKDTree(pts[i][:: max(1, len(pts[i]) // 3000)]) for i in ids}
        par = {i: i for i in ids}

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for a_ in range(len(ids)):
            for b_ in range(a_ + 1, len(ids)):
                i, j = ids[a_], ids[b_]
                lo_i, hi_i = pts[i].min(0), pts[i].max(0)
                lo_j, hi_j = pts[j].min(0), pts[j].max(0)
                if np.any(lo_i - gap > hi_j) or np.any(lo_j - gap > hi_i):
                    continue
                d, _ = trees[i].query(pts[j][:: max(1, len(pts[j]) // 3000)], k=1, distance_upper_bound=gap)
                if np.isfinite(d).any():
                    par[find(i)] = find(j)
        g = defaultdict(list)
        for i in ids:
            g[find(i)].append(i)
        out += [(f, sorted(v)) for v in g.values() if len(v) >= 2]
    return out


def ours(scene, method):
    from autonav.objects.scene import Scene
    sc = Scene(scene)
    J = json.load(open(os.path.join(OUT, scene, method, "objects.json")))["objects"]
    Z = np.load(os.path.join(OUT, scene, method, "objects_points.npz"))
    pts = {o["id"]: sc.points[Z[str(o["id"])]] for o in J if str(o["id"]) in Z.files}
    return [(o["id"], o.get("label")) for o in J], pts


def v4(scene):
    from autonav.objects.iphone import V44, ark_to_world, meta
    m = meta(scene)
    d = os.path.dirname(V44[scene])
    J = json.load(open(V44[scene]))["objects"]
    ids = np.fromfile(os.path.join(d, "objects.bin"), "<u2")
    splat = os.path.join(os.path.dirname(d), "scenes", "lidar_final.splat")
    dt = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    pos = ark_to_world(np.fromfile(splat, dt)["pos"].astype(np.float64), m)
    assert len(pos) == len(ids), (len(pos), len(ids))
    pts = {o["id"]: pos[ids == o["id"]] for o in J if o.get("level") != "structure"}
    return [(o["id"], o.get("label")) for o in J if o.get("level") != "structure"], pts


def report(name, objs, pts, webmap=None):
    G = groups(objs, pts)
    lab = dict(objs)
    n = sum(1 for i, l in objs if l)
    pieces = sum(len(g) for _, g in G)
    per = Counter()
    for f, g in G:
        per[f] += len(g) - 1  # extra pieces
    big = sorted(G, key=lambda t: -len(t[1]))[:6]
    ex = [(f, [webmap.get(i, i) if webmap else i for i in g]) for f, g in big]
    print(f"{name}: {n} labelled objects; {len(G)} groups of touching same-category objects holding {pieces} objects "
          f"({pieces - len(G)} extra pieces = {(pieces - len(G)) / max(n, 1):.0%} of the table); sizes "
          f"{dict(Counter(len(g) for _, g in G))}; extra pieces per category {dict(per.most_common(8))}; largest {ex}")
    return dict(n=n, groups=len(G), pieces=pieces, extra=pieces - len(G), per=dict(per), largest=ex)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", nargs="+", default=["i2103", "i1811", "ib95"])
    ap.add_argument("--methods", nargs="+", default=["o3d"])
    ap.add_argument("--v4", action="store_true")
    a = ap.parse_args()
    for s in a.scene:
        for m in a.methods:
            wm = None
            wp = os.path.join(OUT, "web_iphone", s[1:], "objects", m, "objects.json")
            if os.path.exists(wp):
                wm = {o["src_id"]: o["id"] for o in json.load(open(wp))["objects"] if o.get("level") != "structure"}
            o, p = ours(s, m)
            report(f"{s} {m}", o, p, wm)
        if a.v4:
            o, p = v4(s)
            report(f"{s} v4.4", o, p)
