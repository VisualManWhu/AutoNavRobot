#!/usr/bin/env python3
"""View-consensus mask merging baseline (MaskClustering, Yan et al., CVPR 2024), re-implemented on our data.

Core idea (as in the official code, github.com/PKU-EPIC/MaskClustering: graph/construction.py,
graph/iterative_clustering.py, utils/post_process.py; rewritten here in numpy on the fused 2 cm scene points instead of
CropFormer masks + ScanNet meshes + pytorch3d):
  1. every SAM 3 mask -> its scene point ids (label-map pixel -> depth -> voxel; masks eroded by 1 px against
     boundary bleeding; floor z < 0.03 and ceiling z > 2.4 removed as in S2).
  2. per mask and per other frame: if >= 30 % of its points (or >= 500) fall in some mask of that frame, the frame
     observes it; if one mask of that frame holds > 80 % of those points, the mask is "contained" by it (supporter),
     otherwise it is split there. Masks split in > 30 % of their observing frames are under-segmented and dropped,
     and their containment / visibility contributions are undone.
  3. view consensus rate(i, j) = #frames where one mask contains both / #frames observing both. Iterative clustering:
     observer-count thresholds from the 95th percentile down to 0 (step 5); in each round nodes with >= threshold
     common observers and consensus >= 0.9 are merged (connected components); merged node = union of visibility,
     containment and points.
  4. post-process: nodes from >= 2 masks; split into spatially connected parts (DBSCAN-like, 0.1 m); keep points
     detected in > 50 % of the node's frames in which they are visible; drop objects 80 % inside another.
Label: concept-score vote over the member masks with the S2 vocabulary size gate (same as instances3d.py), so the
comparison isolates the grouping.

    .venv/bin/python -m autonav.objects.maskclust --scene 0016 --out outputs/objects/0016/mc
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict

import cv2
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from autonav.objects.scene import Scene

FLOOR_Z, CEIL_Z = 0.03, 2.4
MIN_FURN_PTS = 400
P = dict(mask_visible=0.3, undersegment=0.3, consensus=0.9, contained=0.8, point_filter=0.5, min_pts=25, dbscan=0.1,
         size_tol=0.10)


POROUS_C = {"potted plant", "chair", "armchair", "stool", "lamp", "floor lamp", "ceiling light", "coat rack", "fan",
            "hanging clothes", "basket", "trash can", "shelf", "bookshelf"}
GAP = dict(porous=0.10, solid=0.25)


def front_layer(sc: Scene, f, ids, concept):
    """keep the mask's front depth layer: walking from the near end of the mask's depth histogram (2.5 cm bins,
    from the 5th percentile), cut at the first empty depth band >= gap (0.10 m for see-through concepts such as
    plants, lamp shades, chair backs; 0.25 m otherwise). Pixels behind the cut are what the camera saw *through* the
    object (the wall behind a plant) and do not belong to it. ids: per-pixel point ids (>= 0)."""
    if len(ids) < 10:
        return ids
    T = sc.T[f]
    z = (sc.points[ids] - T[:3, 3]) @ T[:3, 2]
    gap = GAP["porous" if concept in POROUS_C else "solid"]
    z0 = np.percentile(z, 5)
    bins = np.arange(z0, z.max() + 0.05, 0.025)
    if len(bins) < 3:
        return ids
    h, _ = np.histogram(z, bins=bins)
    occ = h >= max(2, 0.01 * len(z))
    run, cut = 0, None
    for i, o in enumerate(occ):
        if o:
            run = 0
            continue
        run += 1
        if run * 0.025 >= gap:
            cut = bins[i - run + 1]
            break
    return ids if cut is None else ids[z <= cut]


def mask_points(sc: Scene, keep_point=None, erode=1, depth_layer=False):
    """[(frame, mask_id)], [point id arrays], [concepts]; keep_point: bool (N,) points allowed in masks;
    depth_layer: keep only each mask's front depth layer (front_layer)"""
    info = sc.masks()
    keys, pts, conc = [], [], []
    k = np.ones((3, 3), np.uint8)
    for f, name in enumerate(sc.names):
        ms = info.get(name)
        if not ms:
            continue
        lab = sc.label(f)
        pix = np.asarray(sc.pix[f])
        for mid, m in ms.items():
            bm = (lab == mid).astype(np.uint8)
            if erode:
                bm = cv2.erode(bm, k, iterations=erode)
            ids = pix[bm > 0]
            ids = ids[ids >= 0]
            if depth_layer:
                ids = front_layer(sc, f, ids, max(m["concepts"], key=m["concepts"].get))
            ids = np.unique(ids)
            if keep_point is not None:
                ids = ids[keep_point[ids]]
            if len(ids) >= P["min_pts"]:
                keys.append((f, mid))
                pts.append(ids)
                conc.append(m["concepts"])
    return keys, pts, conc


def build_graph(n_points, n_frames, keys, pts):
    """visible (M, F), contained (M, M) float32, undersegmented mask indices"""
    M = len(keys)
    active = np.unique(np.concatenate(pts))
    remap = np.full(n_points, -1, np.int64)
    remap[active] = np.arange(len(active))
    PM = np.zeros((len(active), n_frames), np.uint16)  # point-in-mask matrix: global mask index + 1
    for i, ((f, _), ids) in enumerate(zip(keys, pts)):
        PM[remap[ids], f] = i + 1
    vis = np.zeros((M, n_frames), np.float32)
    con = np.zeros((M, M), np.float32)
    under = []
    for i, ids in enumerate(pts):
        sub = PM[remap[ids]]
        n = len(ids)
        split = visible = 0
        for f in np.where(sub.any(0))[0]:
            col = sub[:, f]
            col = col[col > 0]
            if len(col) / n < P["mask_visible"] and len(col) < 500:
                continue
            visible += 1
            ids_, cnt = np.unique(col, return_counts=True)
            j = int(np.argmax(cnt))
            if cnt[j] / len(col) > P["contained"]:
                vis[i, f] = 1
                con[i, ids_[j] - 1] = 1
            else:
                split += 1
        if visible == 0 or split / visible > P["undersegment"]:
            under.append(i)
    for i in under:  # undo the effect of under-segmented observer masks
        f = keys[i][0]
        rows = np.where(con[:, i] > 0)[0]
        con[:, i] = 0
        vis[rows, f] = 0
    return vis, con, under


def observer_thresholds(vis):
    O = vis @ vis.T
    o = O[O > 0]
    th = []
    for pc in range(95, -5, -5):
        x = np.percentile(o, pc)
        if x <= 1:
            if pc < 50:
                break
            x = 1
        th.append(x)
    return th


def iterative_clustering(nodes, thresholds, consensus):
    """nodes: list of dict(masks=[i], vis=(F,), con=(M,)); returns merged nodes"""
    for th in thresholds:
        V = np.stack([n["vis"] for n in nodes])
        C = np.stack([n["con"] for n in nodes])
        obs = V @ V.T
        sup = C @ C.T
        rate = sup / (obs + 1e-7)
        A = (rate >= consensus) & (obs >= th)
        np.fill_diagonal(A, False)
        G = nx.from_numpy_array(A)
        new = []
        for comp in nx.connected_components(G):
            comp = list(comp)
            new.append(dict(masks=sum((nodes[c]["masks"] for c in comp), []),
                            vis=np.max(V[comp], 0), con=np.max(C[comp], 0)))
        nodes = new
    return nodes


def components(points, ids, eps):
    """split point ids into spatially connected parts (eps)"""
    if len(ids) < 2:
        return [ids]
    X = points[ids]
    pr = cKDTree(X).query_pairs(eps, output_type="ndarray")
    if len(pr) == 0:
        return [ids[[i]] for i in range(len(ids))]
    g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(ids), len(ids)))
    n, lab = connected_components(g, directed=False)
    return [ids[lab == k] for k in range(n)]


def frame_visible_sets(sc: Scene):
    return [np.unique(np.asarray(sc.pix[f])[np.asarray(sc.pix[f]) >= 0]) for f in range(len(sc.names))]


def post_process(sc, nodes, keys, pts, conc, fvis, min_masks=2):
    objs = []
    for nd in nodes:
        if len(nd["masks"]) < min_masks:
            continue
        allp = np.unique(np.concatenate([pts[i] for i in nd["masks"]]))
        frames = np.where(nd["vis"] > 0)[0]
        for part in components(sc.points, allp, P["dbscan"]):
            if len(part) < P["min_pts"]:
                continue
            # which masks belong to this part (largest intersection), detection ratio per point
            det = np.zeros(len(part))
            mem = []
            for i in nd["masks"]:
                inter = np.isin(part, pts[i], assume_unique=True)
                if inter.sum() == 0:
                    continue
                det += inter
                mem.append(i)
            if len(mem) < min_masks:
                continue
            seen_n = np.zeros(len(part))
            for f in set(frames.tolist()) | {keys[i][0] for i in mem}:
                seen_n += np.isin(part, fvis[f], assume_unique=True)
            keep = part[det / np.maximum(seen_n, 1) > P["point_filter"]]
            if len(keep) < P["min_pts"]:
                continue
            objs.append(dict(pts=keep, masks=mem))
    # drop objects mostly (> 80 %) inside another
    objs.sort(key=lambda o: -len(o["pts"]))
    alive = [True] * len(objs)
    for a in range(len(objs)):
        for b in range(a + 1, len(objs)):
            if alive[b] and alive[a]:
                inter = np.isin(objs[b]["pts"], objs[a]["pts"], assume_unique=True).sum()
                if inter / len(objs[b]["pts"]) > 0.8:
                    alive[b] = False
    return [o for o, al in zip(objs, alive) if al]


def label_object(sc, X, masks, conc, size_tol=P["size_tol"], partial=False):
    """partial=True: the fused geometry of an object is usually incomplete (seen from 0.35 m, one side), so the size
    gate only rejects objects clearly too large, and accepts down to half the vocabulary minimum; a furniture-level
    concept also needs >= MIN_FURN_PTS surface points (~0.16 m2: a large object shows a large surface)"""
    lo, hi = np.percentile(X, 2, axis=0), np.percentile(X, 98, axis=0)
    votes = defaultdict(float)
    for i in masks:
        for c, s in conc[i].items():
            votes[c] += s
    height, longest = hi[2] - lo[2], max(hi[0] - lo[0], hi[1] - lo[1])
    label, why = None, []
    for c, _ in sorted(votes.items(), key=lambda kv: -kv[1])[:3]:
        v = sc.vocab.get(c)
        if v is None:
            continue
        if v["level"] == "structure":
            why.append(f"{c}:structure")
            continue
        if partial:
            ok = (0.5 * v["h"][0] <= height <= v["h"][1] + size_tol and 0.5 * v["l"][0] <= longest <= v["l"][1] + size_tol
                  and (v["level"] != "furniture" or len(X) >= MIN_FURN_PTS))
        else:
            ok = (v["h"][0] - size_tol <= height <= v["h"][1] + size_tol and v["l"][0] - size_tol <= longest <= v["l"][1] + size_tol)
        if ok:
            label = c
            break
        why.append(f"{c}:size h{height:.2f} l{longest:.2f}")
    return label, dict(votes), lo, hi, why


def export(sc, objs, keys, conc, out, params, extra=None, mpts=None, partial=False):
    os.makedirs(out, exist_ok=True)
    js, pts = [], {}
    for k, o in enumerate(objs):
        X = sc.points[o["pts"]]
        label, votes, lo, hi, why = label_object(sc, X, o["masks"], conc, partial=partial)
        if o.get("label_override") is not None:
            label = o["label_override"]
        frames = sorted({keys[i][0] for i in o["masks"]})
        bv = max(o["masks"], key=lambda i: len(mpts[i]) if mpts is not None else 0)
        d = dict(id=k, label=label, votes={c: round(v, 3) for c, v in votes.items()}, center=((lo + hi) / 2).round(3).tolist(),
                 lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), n_masks=len(o["masks"]), n_frames=len(frames),
                 n_pts=int(len(o["pts"])), rejected=why,
                 best_view=dict(frame=sc.names[keys[bv][0]], mask=int(keys[bv][1])),
                 views=sorted({(sc.names[keys[i][0]], int(keys[i][1])) for i in o["masks"]})[:400])
        for kk in ("layer", "why", "vlm", "fam", "seed", "status", "obb", "support", "parts", "llr"):
            if kk in o:
                d[kk] = o[kk]
        js.append(d)
        pts[str(k)] = o["pts"]
    json.dump(dict(params=params, objects=js, **(extra or {})), open(os.path.join(out, "objects.json"), "w"), indent=0)
    np.savez_compressed(os.path.join(out, "objects_points.npz"), **pts)
    c = Counter(o["label"] for o in js)
    print(f"{len(js)} objects ({sum(1 for o in js if o['label'])} labelled) -> {out}")
    print(c.most_common(20))


def run_consensus(sc, keep_point, log=print, depth_layer=False):
    t0 = time.time()
    keys, pts, conc = mask_points(sc, keep_point, depth_layer=depth_layer)
    log(f"{len(keys)} masks ({time.time() - t0:.0f} s)")
    vis, con, under = build_graph(len(sc.points), len(sc.names), keys, pts)
    log(f"graph: {len(under)} under-segmented masks dropped ({time.time() - t0:.0f} s)")
    th = observer_thresholds(vis)
    nodes = [dict(masks=[i], vis=vis[i], con=con[i]) for i in range(len(keys)) if i not in set(under)]
    nodes = iterative_clustering(nodes, th, P["consensus"])
    log(f"clustering: thresholds {[round(float(t), 1) for t in th]} -> {len(nodes)} nodes ({time.time() - t0:.0f} s)")
    return keys, pts, conc, vis, con, under, nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial_label", action="store_true", help="size gate for partially observed objects (as O1)")
    a = ap.parse_args()
    sc = Scene(a.scene)
    z = sc.points[:, 2]
    keep = (z > FLOOR_Z) & (z < CEIL_Z)
    keys, pts, conc, vis, con, under, nodes = run_consensus(sc, keep)
    fvis = frame_visible_sets(sc)
    objs = post_process(sc, nodes, keys, pts, conc, fvis)
    export(sc, objs, keys, conc, a.out, dict(P, method="maskclustering-reimpl", partial_label=a.partial_label), mpts=pts,
           partial=a.partial_label)


if __name__ == "__main__":
    main()
