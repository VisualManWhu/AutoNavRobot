#!/usr/bin/env python3
"""S2: 3D-first instance segmentation from keyframe depth + SAM 3 masks (offline batch).

1. surface points: every keyframe's depth (half resolution) back-projected into the map frame, 2 cm voxels;
   structure first: floor (z < FLOOR_Z) and ceiling (z > CEIL_Z) points never belong to an object.
2. mask graph: each SAM 3 mask (frame, id) becomes the voxel set of its points (>= MIN_MASK_VOX voxels). Two masks
   of different frames are linked when their voxel sets overlap (|A n B| / min(|A|, |B|) >= LINK_OV) and their
   concepts agree (shared concept or same vocabulary level). Instances = connected components (union-find): identity
   is decided in 3D, not by centre gates.
3. per instance: voxels = union of member masks (voxels claimed by >= 2 member masks, or all if few); class =
   concept score vote over member masks; kept if seen in >= MIN_VIEWS frames and the vocabulary size gate passes
   (height / longest side within the entry's range +- SIZE_TOL).
Output: objects.json (SemanticMap3D-compatible landmarks + vocabulary label + frames), consumed by eval3d.py.

    .venv/bin/python -m autonav.semantic.instances3d --kf outputs/pointnav/840873_X_exactcol/kf \
        --sam3 outputs/semantic/840873/sam3 --out outputs/semantic/840873/s2
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

VOX = 0.02
FLOOR_Z, CEIL_Z = 0.03, 2.4
MIN_MASK_VOX, LINK_OV, MIN_VIEWS, SIZE_TOL = 25, 0.4, 3, 0.10


class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def mask_voxels(kf, sam3, scale, max_depth=5.0):
    """{(frame, mask_id): set(voxel)}, {(frame, mask_id): concepts}"""
    idx = [json.loads(l) for l in open(os.path.join(kf, "index.jsonl"))]
    minfo = {}
    for l in open(os.path.join(sam3, "masks.jsonl")):
        r = json.loads(l)
        minfo[r["name"]] = {m["id"]: m for m in r["masks"]}
    out, conc = {}, {}
    for r in idx:
        if r["name"] not in minfo or not minfo[r["name"]]:
            continue
        lab = np.load(os.path.join(sam3, r["name"] + ".npz"))["labels"]
        D = cv2.imread(os.path.join(kf, r["name"] + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        T, K = np.array(r["T"]), np.array(r["K"])
        lh, lw = lab.shape
        v, u = np.mgrid[0:lh, 0:lw]
        uu, vv = u * scale + scale // 2, v * scale + scale // 2
        z = D[vv, uu]
        ok = (lab > 0) & (z > 0.25) & (z < max_depth)
        z, uu, vv, ids = z[ok], uu[ok], vv[ok], lab[ok]
        x = (uu - K[0, 2]) / K[0, 0] * z
        y = (vv - K[1, 2]) / K[1, 1] * z
        P = (T @ np.stack([x, y, z, np.ones_like(z)]))[:3].T
        keep = (P[:, 2] > FLOOR_Z) & (P[:, 2] < CEIL_Z)
        P, ids = P[keep], ids[keep]
        V = np.floor(P / VOX).astype(np.int64)
        for mid in np.unique(ids):
            s = {tuple(t) for t in V[ids == mid]}
            if len(s) >= MIN_MASK_VOX and int(mid) in minfo[r["name"]]:
                out[(r["name"], int(mid))] = s
                conc[(r["name"], int(mid))] = minfo[r["name"]][int(mid)]["concepts"]
    return out, conc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kf", required=True)
    ap.add_argument("--sam3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--link_ov", type=float, default=LINK_OV)
    ap.add_argument("--min_views", type=int, default=MIN_VIEWS)
    ap.add_argument("--merge_touch", type=float, default=1.01, help="second-pass merge: touching voxels / smaller set")
    ap.add_argument("--feat", default="", help="mask_features.py npz: merge touching groups only if they look alike")
    ap.add_argument("--cos_same", type=float, default=0.80)
    ap.add_argument("--cos_any", type=float, default=0.90)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.sam3, "vocab.json")))
    vocab = {v["concept"]: v for v in meta["vocab"]}
    MV, conc = mask_voxels(a.kf, a.sam3, meta["scale"])
    keys = list(MV)
    level = {k: Counter(vocab.get(c, {}).get("level", "item") for c in conc[k]).most_common(1)[0][0] for k in keys}
    # candidate pairs through an inverted voxel index (only masks sharing voxels)
    inv = defaultdict(list)
    for i, k in enumerate(keys):
        for v in MV[k]:
            inv[v].append(i)
    shared = Counter()
    for v, L in inv.items():
        if 1 < len(L) <= 60:
            for x in range(len(L)):
                for y in range(x + 1, len(L)):
                    shared[(L[x], L[y])] += 1
    uf = UF()
    for k in range(len(keys)):
        uf.find(k)
    for (i, j), n in shared.items():
        ki, kj = keys[i], keys[j]
        if ki[0] == kj[0]:
            continue
        if n / min(len(MV[ki]), len(MV[kj])) < a.link_ov:
            continue
        if not (set(conc[ki]) & set(conc[kj]) or level[ki] == level[kj]):
            continue
        uf.union(i, j)
    groups = defaultdict(list)
    for i in range(len(keys)):
        groups[uf.find(i)].append(i)
    # second pass: merge groups whose voxel sets touch / overlap (dilated by one voxel) and whose top concepts agree -
    # one object seen from different sides yields masks that do not overlap each other but meet in 3D
    G = list(groups.values())
    gvox = [set().union(*(MV[keys[i]] for i in g)) for g in G]
    gtop = []
    for g in G:
        v = defaultdict(float)
        for i in g:
            for c, s_ in conc[keys[i]].items():
                v[c] += s_
        gtop.append(max(v, key=v.get))
    NB = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    owner = {}
    for gi, vs in enumerate(gvox):
        for v in vs:
            owner.setdefault(v, []).append(gi)
    uf2 = UF()
    touch = Counter()
    for gi, vs in enumerate(gvox):
        if len(vs) < MIN_MASK_VOX:
            continue
        for v in vs:
            for d in NB:
                for gj in owner.get((v[0] + d[0], v[1] + d[1], v[2] + d[2]), ()):
                    if gj > gi:
                        touch[(gi, gj)] += 1
    gfeat = None
    if a.feat:
        z = np.load(a.feat)
        F = {k: f for k, f in zip(z["keys"], z["feats"])}
        gfeat = []
        for g in G:
            fs = [F[f"{keys[i][0]}:{keys[i][1]}"] for i in g if f"{keys[i][0]}:{keys[i][1]}" in F]
            m = np.mean(fs, axis=0) if fs else None
            gfeat.append(m / np.linalg.norm(m) if m is not None else None)
    for (gi, gj), n in touch.items():
        if n / min(len(gvox[gi]), len(gvox[gj])) < a.merge_touch:
            continue
        if gfeat is None:
            ok = gtop[gi] == gtop[gj]
        else:
            if gfeat[gi] is None or gfeat[gj] is None:
                continue
            cos = float(gfeat[gi] @ gfeat[gj])
            ok = (gtop[gi] == gtop[gj] and cos >= a.cos_same) or cos >= a.cos_any
        if ok:
            uf2.union(gi, gj)
    # absorb: a small group lying inside a bigger same-top-concept group's box joins it (parts of one object)
    gbox = []
    for vs in gvox:
        V = np.array(list(vs)) if vs else np.zeros((1, 3))
        gbox.append((V.min(0) - 2, V.max(0) + 2))
    order = sorted(range(len(G)), key=lambda i: -len(gvox[i]))
    for bi, big in enumerate(order):
        lo, hi = gbox[big]
        for small in order[bi + 1:]:
            if gtop[small] != gtop[big] or len(gvox[small]) > 0.5 * len(gvox[big]) or len(gvox[small]) == 0:
                continue
            V = np.array(list(gvox[small]))
            if ((V >= lo) & (V <= hi)).all(1).mean() >= 0.8:
                uf2.union(big, small)
    merged = defaultdict(list)
    for gi, g in enumerate(G):
        merged[uf2.find(gi)].extend(g)
    groups = merged
    objs = []
    for g in groups.values():
        frames = {keys[i][0] for i in g}
        if len(frames) < a.min_views:
            continue
        cnt = Counter()
        for i in g:
            cnt.update(MV[keys[i]])
        vox = [v for v, c in cnt.items() if c >= 2] if len(g) >= 4 else list(cnt)
        if len(vox) < MIN_MASK_VOX:
            continue
        P = (np.array(vox) + 0.5) * VOX
        lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
        votes = defaultdict(float)
        for i in g:
            for c, s in conc[keys[i]].items():
                votes[c] += s
        height, longest = hi[2] - lo[2], max(hi[0] - lo[0], hi[1] - lo[1])
        label, why = None, []
        for c, _ in sorted(votes.items(), key=lambda kv: -kv[1])[:3]:
            v = vocab.get(c)
            if v is None:
                continue
            if v["level"] == "structure":
                why.append(f"{c}:structure")
                continue
            okh = v["h"][0] - SIZE_TOL <= height <= v["h"][1] + SIZE_TOL
            okl = v["l"][0] - SIZE_TOL <= longest <= v["l"][1] + SIZE_TOL
            if okh and okl:
                label = c
                break
            why.append(f"{c}:size h{height:.2f} l{longest:.2f}")
        best_view = max(g, key=lambda i: len(MV[keys[i]]))
        objs.append(dict(id=len(objs), label=label, votes={k: round(v, 3) for k, v in votes.items()},
                         center=((lo + hi) / 2).round(3).tolist(), lo=lo.round(3).tolist(), hi=hi.round(3).tolist(),
                         n_masks=len(g), n_frames=len(frames), n_vox=len(vox), rejected=why,
                         best_view=dict(frame=keys[best_view][0], mask=keys[best_view][1]),
                         views=sorted({(keys[i][0], keys[i][1]) for i in g})[:200]))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(params=dict(link_ov=a.link_ov, min_views=a.min_views, vox=VOX), objects=objs),
              open(os.path.join(a.out, "objects.json"), "w"), indent=0)
    lab = Counter(o["label"] for o in objs)
    print(f"{len(MV)} masks -> {len(groups)} groups -> {len(objs)} instances ({sum(1 for o in objs if o['label'])} labelled)")
    print(lab.most_common(25))


if __name__ == "__main__":
    main()
