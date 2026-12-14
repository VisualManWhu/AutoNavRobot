#!/usr/bin/env python3
"""O3f: fragment merging after O3d (same pipeline, one extra step on the finished object table).

Objects of one category family (fragments.FAM: table / desk / coffee table, cabinet / wardrobe / shelf ..., lights,
monitor / tv, chair / stool, sofa; any other label: itself) are merged when (1) their observed points come within
10 cm of each other, (2) one SAM 3 mask covers both (>= 15 points each) in >= 2 keyframes (view consensus: two
monitors side by side are never one mask, the patches of one fixture are), and (3) the merged box still fits the
family's vocabulary size prior (longest side and height <= max + 0.3 m, as the L1 merge rule). Wall-mounted concepts (whiteboard, picture frame ...) take part too - in O3d they were
excluded from same-concept unions. Merging is greedy, smallest gap first, re-checking the prior on the growing group.
Why: on the iPhone scenes 13-28 % of the LiDAR pixels have no confident depth, so a light fixture, whiteboard or desk
is often observed as several disconnected patches, each accepted as its own hypothesis.

    .venv/bin/python -m autonav.objects.postmerge --scene i2103 [--src o3d --out o3f]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from autonav.objects.fragments import fam
from autonav.objects.scene import OUT, Scene

GAP, SLACK = 0.10, 0.3


def prior(sc, label):
    f = fam(label)
    cs = [c for c in sc.vocab if fam(c) == f] or ([label] if label in sc.vocab else [])
    if not cs:
        return None
    return max(sc.vocab[c]["l"][1] for c in cs), max(sc.vocab[c]["h"][1] for c in cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--src", default="o3d")
    ap.add_argument("--out", default="o3f")
    a = ap.parse_args()
    sc = Scene(a.scene)
    src, out = os.path.join(OUT, a.scene, a.src), os.path.join(OUT, a.scene, a.out)
    os.makedirs(out, exist_ok=True)
    J = json.load(open(os.path.join(src, "objects.json")))
    Z = np.load(os.path.join(src, "objects_points.npz"))
    objs = {o["id"]: dict(o, pts=Z[str(o["id"])]) for o in J["objects"]}
    P = sc.points
    # candidate pairs: same family, gap < GAP
    ids = [i for i, o in objs.items() if o.get("label") and len(o["pts"])]
    pairs = []
    trees = {i: cKDTree(P[objs[i]["pts"]]) for i in ids}
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            i, j = ids[x], ids[y]
            if fam(objs[i]["label"]) != fam(objs[j]["label"]):
                continue
            Pi, Pj = P[objs[i]["pts"]], P[objs[j]["pts"]]
            if np.any(Pi.min(0) - GAP > Pj.max(0)) or np.any(Pj.min(0) - GAP > Pi.max(0)):
                continue
            d, _ = trees[i].query(Pj[:: max(1, len(Pj) // 2000)], k=1, distance_upper_bound=GAP)
            if np.isfinite(d).any():
                pairs.append((float(d[np.isfinite(d)].min()), i, j))
    # view-consensus evidence: one SAM 3 mask covering both objects (>= 15 points each) in >= 2 keyframes - two
    # monitors side by side or two chairs are never one mask; patches of one light fixture / whiteboard / desk are
    owner = np.full(len(P), -1, np.int64)
    for i, o in objs.items():
        owner[o["pts"]] = i
    co = {}
    for f in range(len(sc.names)):
        px = np.asarray(sc.pix[f])
        lab = sc.label(f)
        ok = (px >= 0) & (lab > 0)
        if not ok.any():
            continue
        ow = owner[px[ok]]
        mk = lab[ok].astype(np.int64)
        sel = ow >= 0
        if not sel.any():
            continue
        key, cnt = np.unique(np.stack([mk[sel], ow[sel]], 1), axis=0, return_counts=True)
        by = {}
        for (m_, o_), c_ in zip(key, cnt):
            if c_ >= 15:
                by.setdefault(int(m_), []).append(int(o_))
        for lst in by.values():
            for x in range(len(lst)):
                for y in range(x + 1, len(lst)):
                    k_ = (min(lst[x], lst[y]), max(lst[x], lst[y]))
                    co[k_] = co.get(k_, 0) + 1
    pairs = [t for t in pairs if co.get((min(t[1], t[2]), max(t[1], t[2])), 0) >= 2]
    pairs.sort()
    par = {i: i for i in objs}

    def find(a_):
        while par[a_] != a_:
            par[a_] = par[par[a_]]
            a_ = par[a_]
        return a_
    gpts = {i: objs[i]["pts"] for i in objs}
    merges = []
    for d, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        allp = np.union1d(gpts[ri], gpts[rj])
        X = P[allp]
        lo, hi = np.percentile(X, 2, 0), np.percentile(X, 98, 0)
        pr = prior(sc, objs[i]["label"])
        if pr is None or max(hi[:2] - lo[:2]) > pr[0] + SLACK or hi[2] - lo[2] > pr[1] + SLACK:
            continue
        keep, drop = (ri, rj) if len(gpts[ri]) >= len(gpts[rj]) else (rj, ri)
        par[drop] = keep
        gpts[keep] = allp
        merges.append((objs[keep]["label"], drop, keep, round(d, 3)))
    groups = {}
    for i in objs:
        groups.setdefault(find(i), []).append(i)
    res, pz = [], {}
    for k, (root, mem) in enumerate(sorted(groups.items())):
        o = dict(objs[root])
        o.pop("pts", None)
        pts = gpts[root]
        if len(mem) > 1:
            lo = np.min([objs[m]["lo"] for m in mem], 0)
            hi = np.max([objs[m]["hi"] for m in mem], 0)
            o.update(lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), center=((lo + hi) / 2).round(3).tolist(),
                     merged_from=[objs[m]["id"] for m in mem], n_pts=int(len(pts)))
        o["src_o3d"] = root
        o["id"] = k
        res.append(o)
        pz[str(k)] = pts
    J["objects"] = res
    J.setdefault("stats", {})["postmerge"] = dict(merges=len(merges), before=len(objs), after=len(res))
    json.dump(J, open(os.path.join(out, "objects.json"), "w"), indent=0, default=float, ensure_ascii=False)
    np.savez_compressed(os.path.join(out, "objects_points.npz"), **pz)
    print(f"[{a.scene}] {len(objs)} -> {len(res)} objects ({len(merges)} merges): "
          f"{sorted({m[0] for m in merges})}")


if __name__ == "__main__":
    main()
