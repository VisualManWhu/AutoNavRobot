#!/usr/bin/env python3
"""O1: structure (L0) + large objects (L1) on the fused scene.

  1. L0 (autonav.objects.l0): floor / ceiling / wall planes and door / window points are removed first; SAM 3 masks
     are restricted to the remaining points (a mask bleeding onto the wall behind loses those points).
  2. view consensus (autonav.objects.maskclust, MaskClustering idea) on the remaining points -> fragments.
  3. L1 grouping: fragments whose concept vote is large furniture (cabinet / wardrobe / shelf / bookshelf, table /
     desk / coffee table, sofa, bed, nightstand, bench, refrigerator) are linked when they touch in 3D (>= MIN_CONTACT
     point pairs within 4 cm):
       * same family and the merged box still fits the family's vocabulary size prior (+0.3 m) -> merged
         (geometric connectivity + semantic agreement: the doors of one kitchen run);
       * different families, a same-family pair exceeding the size prior (two wardrobes side by side?), or an L1
         fragment touching a fragment voted "door" (cabinet doors are often called doors) -> ambiguous: a 2x2 mosaic
         of the views that see both best (red / blue overlay) goes to the local Qwen3-VL ("one piece of furniture or
         two?"); merged only on "same".
     Medium / small fragments (chairs, lamps, items ...) are never merged here, so chairs side by side stay apart.
  4. (ablation --grow, off by default) shape from fused geometry: unmasked surface points of the remaining (non-structure) cloud join the L1 object
     they are geodesically closest to (3 cm surface steps, <= 0.5 m, other fragments block), unless the completed
     box breaks the family size prior - the sofa back / sides SAM 3 never masked. Off: it grew dining tables through
     the chairs standing against them (0016 chairs 171-173, 0013 chairs 387 / 390 absorbed).
  5. labels: concept vote over all member masks with the vocabulary size gate, relaxed for partial views: reject a
     concept only if the object is clearly larger than its prior (or below half its minimum); S2 / baseline use the
     two-sided gate, which turned a sofa seen 0.48 m high into "bed" and a bed into "sofa".

    .venv/bin/python -m autonav.objects.o1 --scene 0016
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from autonav.objects import l0 as L0
from autonav.objects.maskclust import P as MCP, export, frame_visible_sets, post_process, run_consensus
from autonav.objects.scene import Scene

FAMILY = {"cabinet": "cab", "wardrobe": "cab", "shelf": "cab", "bookshelf": "cab", "nightstand": "nightstand",
          "table": "table", "desk": "table", "coffee table": "table", "bench": "bench", "sofa": "sofa", "bed": "bed",
          "refrigerator": "fridge"}
MIN_CONTACT = 10
CONTACT_R = 0.04
SIZE_SLACK = 0.3
GROW = 0.5  # shape completion: geodesic reach from the object's own points
BLOB_GAP = 0.3  # fragments of one blob are linked when their boxes come within 0.3 m
VLM_PY = os.path.expanduser("~/Recon3D/server/vision/.venv/bin/python")
PROMPT = ("这几张图是同一个室内场景从不同角度拍的。图中用红色和蓝色高亮了两块区域。"
          "红色区域和蓝色区域是同一件家具（一个整体，例如一整排连在一起的橱柜、一张床、一张桌子）的不同部分，"
          "还是两件各自独立的物体？只回答“同一件”或“两件”。")


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a


def votes_of(masks, conc):
    v = defaultdict(float)
    for i in masks:
        for c, s in conc[i].items():
            v[c] += s
    return v


def family_prior(sc, fam):
    cs = [c for c, f in FAMILY.items() if f == fam and c in sc.vocab]
    return max(sc.vocab[c]["l"][1] for c in cs), max(sc.vocab[c]["h"][1] for c in cs)


def contacts(points, frags):
    idx = np.concatenate([f["pts"] for f in frags])
    own = np.concatenate([np.full(len(f["pts"]), k) for k, f in enumerate(frags)])
    pr = cKDTree(points[idx]).query_pairs(CONTACT_R, output_type="ndarray")
    a, b = own[pr[:, 0]], own[pr[:, 1]]
    m = a != b
    a, b = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
    cnt = Counter(zip(a.tolist(), b.tolist()))
    # shared points (fragments may overlap)
    return cnt


def blobs(points, keep, r=0.03):
    """connected components of the non-structure points (r = 3 cm on the 2 cm grid); -1 for structure"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.where(keep)[0]
    pr = cKDTree(points[idx]).query_pairs(r, output_type="ndarray")
    g = coo_matrix((np.ones(len(pr), np.int8), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx)))
    _, lab = connected_components(g, directed=False)
    out = np.full(len(points), -1, np.int64)
    out[idx] = lab
    return out


def complete_shape(sc, keep, objs, claimed, limit, normals=None):
    """L1 shape from the fused geometry: unclaimed non-structure points (in no fragment) join the L1 object they are
    geodesically closest to through the surface graph (3 cm steps, <= limit m); other fragments are barriers. An
    object whose completed box would break its family size prior keeps its original points."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    free = keep.copy()
    free[claimed] = False
    seeds = {}
    for k, o in enumerate(objs):
        if o["layer"] == "L1" and len(o["pts"]) >= 400:
            for p_ in o["pts"]:
                seeds.setdefault(int(p_), k)
    if not seeds:
        return 0
    node = np.union1d(np.where(free)[0], np.fromiter(seeds.keys(), np.int64))
    X = sc.points[node]
    pr = cKDTree(X).query_pairs(0.03, output_type="ndarray")
    w = np.linalg.norm(X[pr[:, 0]] - X[pr[:, 1]], axis=1)
    G = coo_matrix((w, (pr[:, 0], pr[:, 1])), shape=(len(node), len(node))).tocsr()
    sid = np.searchsorted(node, np.fromiter(seeds.keys(), np.int64))
    dist, _, src = dijkstra(G, directed=False, indices=sid, min_only=True, limit=limit, return_predecessors=True)
    owner_of_seed = dict(zip(sid.tolist(), seeds.values()))
    add = defaultdict(list)
    # support relation: observed points above an object's top surface belong to the things standing on it, not to it
    tops = {}
    for k, o in enumerate(objs):
        if o["layer"] == "L1" and normals is not None:
            hz = o["pts"][np.abs(normals[o["pts"], 2]) > 0.85]
            tops[k] = float(np.percentile(sc.points[hz, 2], 95)) + 0.03 if len(hz) >= 20 else np.inf
    for i in np.where(np.isfinite(dist) & free[node])[0]:
        k = owner_of_seed[int(src[i])]
        if sc.points[node[i], 2] > tops.get(k, np.inf):
            continue
        add[k].append(node[i])
    n = 0
    for k, extra in add.items():
        o = objs[k]
        allp = np.union1d(o["pts"], np.array(extra))
        lo, hi = box(sc.points, allp)
        lmax, hmax = family_prior(sc, o["fam"])
        if max(hi[:2] - lo[:2]) <= lmax + SIZE_SLACK and hi[2] - lo[2] <= hmax + SIZE_SLACK:
            o["pts"] = allp
            o["grown"] = len(extra)
            n += len(extra)
    return n


def box(points, ids):
    X = points[ids]
    return np.percentile(X, 2, axis=0), np.percentile(X, 98, axis=0)


def render_pair(sc, A, B, out_png, k=4):
    inA = np.zeros(len(sc.points), bool)
    inB = np.zeros(len(sc.points), bool)
    inA[A] = True
    inB[B] = True
    sc_ = []
    for f in range(len(sc.names)):
        px = np.asarray(sc.pix[f])
        v = px >= 0
        a = int(inA[px[v]].sum())
        b = int(inB[px[v]].sum())
        sc_.append(min(a, b))
    order = np.argsort(sc_)[::-1]
    frames = []
    for f in order:
        if sc_[f] < 40:
            break
        if all(abs(int(f) - g) >= 8 for g in frames):
            frames.append(int(f))
        if len(frames) == k:
            break
    if not frames:
        return []
    tiles = []
    for f in frames:
        img = sc.rgb_image(f).astype(np.float32)
        px = np.asarray(sc.pix[f])
        ma = np.where(px >= 0, inA[np.maximum(px, 0)], False)
        mb = np.where(px >= 0, inB[np.maximum(px, 0)], False)
        ma = cv2.resize(ma.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        mb = cv2.resize(mb.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img[ma] = 0.5 * img[ma] + 0.5 * np.array([255, 0, 0])
        img[mb] = 0.5 * img[mb] + 0.5 * np.array([0, 90, 255])
        img = img.astype(np.uint8)
        ys, xs = np.where(ma | mb)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w = max(x1 - x0, 200) * 1.4
        h = max(y1 - y0, 150) * 1.4
        w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
        X0, Y0 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
        X1, Y1 = int(min(cx + w / 2, img.shape[1])), int(min(cy + h / 2, img.shape[0]))
        crop = img[Y0:Y1, X0:X1]
        s = min(400 / crop.shape[1], 300 / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)))
        t = np.full((300, 400, 3), 255, np.uint8)
        t[:crop.shape[0], :crop.shape[1]] = crop
        tiles.append(t)
    while len(tiles) < 4:
        tiles.append(np.full((300, 400, 3), 255, np.uint8))
    m = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    m[298:302, :] = 0
    m[:, 398:402] = 0
    cv2.imwrite(out_png, m[:, :, ::-1])
    return frames


PROMPT_CROPS = ("左图里红色高亮的是物体A（它最清楚的一个视角），中图里蓝色高亮的是物体B（它最清楚的一个视角），"
                "右图是它们在同一视野中的位置（A红、B蓝）。A和B是同一件家具（一个整体，例如一整排连在一起的橱柜、一张床、"
                "一张桌子）的不同部分，还是两件各自独立的物体？只回答“同一件”或“两件”。")


def _tile(sc, f, masks_cols):
    img = sc.rgb_image(f).astype(np.float32)
    px = np.asarray(sc.pix[f])
    allm = np.zeros(img.shape[:2], bool)
    for inX, col in masks_cols:
        m = np.where(px >= 0, inX[np.maximum(px, 0)], False)
        m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img[m] = 0.55 * img[m] + 0.45 * np.array(col)
        allm |= m
    img = img.astype(np.uint8)
    ys, xs = np.where(allm)
    if len(xs) == 0:
        return np.full((300, 400, 3), 255, np.uint8)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    w = max(xs.max() - xs.min(), 160) * 1.6
    h = max(ys.max() - ys.min(), 120) * 1.6
    w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    X0, Y0 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
    X1, Y1 = int(min(cx + w / 2, img.shape[1])), int(min(cy + h / 2, img.shape[0]))
    crop = img[Y0:Y1, X0:X1]
    s_ = min(400 / crop.shape[1], 300 / crop.shape[0])
    crop = cv2.resize(crop, (int(crop.shape[1] * s_), int(crop.shape[0] * s_)))
    t = np.full((300, 400, 3), 255, np.uint8)
    t[:crop.shape[0], :crop.shape[1]] = crop
    return t


def render_crops(sc, A, B, out_png):
    """VLM input variant: A alone in its best view (red), B alone in its best view (blue), one small context view
    with both; returns the frames used or [] if never seen together"""
    inA = np.zeros(len(sc.points), bool)
    inB = np.zeros(len(sc.points), bool)
    inA[A] = True
    inB[B] = True
    ca, cb = [], []
    for f in range(len(sc.names)):
        v = np.asarray(sc.pix[f])
        v = v[v >= 0]
        ca.append(int(inA[v].sum()))
        cb.append(int(inB[v].sum()))
    ca, cb = np.array(ca), np.array(cb)
    both = np.minimum(ca, cb)
    if both.max() < 40:
        return []
    fa, fb, fab = int(np.argmax(ca)), int(np.argmax(cb)), int(np.argmax(both))
    tiles = [_tile(sc, fa, [(inA, (255, 0, 0))]), _tile(sc, fb, [(inB, (0, 90, 255))]),
             _tile(sc, fab, [(inA, (255, 0, 0)), (inB, (0, 90, 255))])]
    m = np.concatenate(tiles, 1)
    m[:, 398:402] = 0
    m[:, 798:802] = 0
    cv2.imwrite(out_png, m[:, :, ::-1])
    return [fa, fb, fab]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--strict_label", action="store_true", help="S2 size gate instead of the partial-view gate (ablation)")
    ap.add_argument("--grow", action="store_true", help="shape completion from the fused geometry (ablation: leaks through "
                    "chairs touching a table, off by default)")
    ap.add_argument("--no_vlm", action="store_true", help="ambiguous pairs stay separate (ablation)")
    ap.add_argument("--vlm_all_merge", action="store_true", help="ambiguous pairs all merged (ablation)")
    ap.add_argument("--vlm_mode", choices=["mosaic", "crops"], default="mosaic",
                    help="mosaic: 4 views with both regions; crops: each region alone in its best view + one context view")
    ap.add_argument("--depth_layer", action="store_true", help="masks keep only their front depth layer (see-through fix)")
    ap.add_argument("--vlm_debias", action="store_true", help="ask each pair twice (colours swapped), merge only if both say same")
    a = ap.parse_args()
    sc = Scene(a.scene)
    out = a.out or os.path.join(sc.c["out"], "o1")
    os.makedirs(os.path.join(out, "vlm"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    sp = os.path.join(sc.c["out"], "l0", "structure.npz")
    if not os.path.exists(sp):
        L0.run(sc, log)
    lab = np.load(sp)["label"]
    keep = lab == 0
    log(f"L0: {int((~keep).sum())} structure points removed, {int(keep.sum())} remain")
    keys, pts, conc, vis, con, under, nodes = run_consensus(sc, keep, log, depth_layer=a.depth_layer)
    fvis = frame_visible_sets(sc)
    frags = post_process(sc, nodes, keys, pts, conc, fvis)
    log(f"view consensus: {len(frags)} fragments")
    for f in frags:
        v = votes_of(f["masks"], conc)
        f["top"] = max(v, key=v.get)
        f["fam"] = FAMILY.get(f["top"])
    cnt = contacts(sc.points, frags)
    # geometric connectivity through all remaining (non-structure) surface points, masked or not: fragments of one
    # piece of furniture whose masks leave gaps (sofa seat / back) still lie in one connected blob
    blob = blobs(sc.points, keep)
    fblob = [Counter(blob[f["pts"]].tolist()).most_common(1)[0][0] for f in frags]
    fbox = [box(sc.points, f["pts"]) for f in frags]
    for i in range(len(frags)):
        if frags[i]["fam"] is None:
            continue
        for j in range(len(frags)):
            if j == i or fblob[j] != fblob[i] or fblob[i] < 0 or (min(i, j), max(i, j)) in cnt:
                continue
            if frags[j]["fam"] is None and frags[j]["top"] != "door":
                continue
            (l1, h1), (l2, h2) = fbox[i], fbox[j]
            if np.all(l1 - BLOB_GAP <= h2) and np.all(l2 - BLOB_GAP <= h1):
                cnt[(min(i, j), max(i, j))] = MIN_CONTACT  # connected through unmasked surface
    log(f"blobs: {len(set(fblob))} distinct among fragments; {len(cnt)} candidate pairs")
    uf = UF(len(frags))
    auto, amb = [], []
    for (i, j), n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        if n < MIN_CONTACT:
            continue
        fi, fj = frags[i]["fam"], frags[j]["fam"]
        if fi is None and fj is None:
            continue
        if fi is not None and fj is not None and fi == fj:
            lo, hi = box(sc.points, np.concatenate([frags[i]["pts"], frags[j]["pts"]]))
            lmax, hmax = family_prior(sc, fi)
            if max(hi[:2] - lo[:2]) <= lmax + SIZE_SLACK and hi[2] - lo[2] <= hmax + SIZE_SLACK:
                auto.append((i, j, n))
            else:
                amb.append((i, j, n, f"same family {fi}, merged size beyond prior"))
        elif fi is not None and fj is not None:
            amb.append((i, j, n, f"families {fi} / {fj}"))
        elif "door" in (frags[i]["top"], frags[j]["top"]):
            amb.append((i, j, n, f"{fi or fj} touches a 'door' fragment"))
    # auto merges, re-checking the size prior on the growing group
    gpts = {k: f["pts"] for k, f in enumerate(frags)}
    n_auto = 0
    for i, j, n in auto:
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj:
            continue
        allp = np.union1d(gpts[ri], gpts[rj])
        lo, hi = box(sc.points, allp)
        lmax, hmax = family_prior(sc, frags[i]["fam"])
        if max(hi[:2] - lo[:2]) <= lmax + SIZE_SLACK and hi[2] - lo[2] <= hmax + SIZE_SLACK:
            uf.union(ri, rj)
            gpts[uf.find(ri)] = allp
            n_auto += 1
        else:
            amb.append((i, j, n, f"same family {frags[i]['fam']}, group size beyond prior"))
    log(f"L1 auto merges: {n_auto} (of {len(auto)} same-family touching pairs); ambiguous pairs: {len(amb)}")
    # ambiguous -> VLM (one request per pair of current groups)
    reqs, seen_pairs, pair_pts = [], set(), {}
    for i, j, n, why in amb:
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj or (ri, rj) in seen_pairs:
            continue
        seen_pairs.add((ri, rj))
        A, B = gpts[ri], gpts[rj]
        rid = hashlib.md5(f"{a.scene}:{len(A)}:{A[:5].tolist()}:{len(B)}:{B[:5].tolist()}".encode()).hexdigest()[:12]
        png = os.path.join(out, "vlm", f"pair_{rid}.png")
        rend = render_crops if a.vlm_mode == "crops" else render_pair
        prompt = PROMPT_CROPS if a.vlm_mode == "crops" else PROMPT
        frames = rend(sc, A, B, png) if not os.path.exists(png) else [-1]
        pair_pts[f"{rid}_a"], pair_pts[f"{rid}_b"] = A, B
        reqs.append(dict(id=rid, image=png, prompt=prompt, ri=ri, rj=rj, why=why, contact=n,
                         a=frags[i]["top"], b=frags[j]["top"], frames=frames))
        if a.vlm_debias and frames:  # same pair, colours swapped (B red, A blue)
            png2 = os.path.join(out, "vlm", f"pair_{rid}_sw.png")
            if not os.path.exists(png2):
                rend(sc, B, A, png2)
            reqs[-1]["image_sw"] = png2
    reqs_ok = [r for r in reqs if r["frames"]]
    log(f"VLM requests: {len(reqs_ok)} ({len(reqs) - len(reqs_ok)} pairs never seen together -> kept apart)")
    ans = {}
    ans_path = os.path.join(out, "vlm", "answers.jsonl")
    if reqs_ok and not a.no_vlm and not a.vlm_all_merge:
        req_path = os.path.join(out, "vlm", "requests.jsonl")
        with open(req_path, "w") as f:
            for r in reqs_ok:
                f.write(json.dumps(dict(id=r["id"], image=r["image"], prompt=r["prompt"]), ensure_ascii=False) + "\n")
                if "image_sw" in r:
                    f.write(json.dumps(dict(id=r["id"] + "_sw", image=r["image_sw"], prompt=r["prompt"]), ensure_ascii=False) + "\n")
        t0 = time.time()
        subprocess.run([VLM_PY, os.path.join(os.path.dirname(__file__), "vlm_judge.py"), "--req", req_path, "--out", ans_path],
                       check=True)
        log(f"VLM judged in {time.time() - t0:.0f} s")
    if os.path.exists(ans_path):
        ans = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(ans_path)}
    decisions = []
    for r in reqs_ok:
        if a.no_vlm:
            same, txt = False, "(ablation: kept apart)"
        elif a.vlm_all_merge:
            same, txt = True, "(ablation: merged)"
        else:
            txt = ans.get(r["id"], "")
            same = "同一" in txt
            if a.vlm_debias:  # both orders must say "same"; disagreement counts as two objects
                txt2 = ans.get(r["id"] + "_sw", "")
                same = same and "同一" in txt2
                txt = f"{txt} | swapped: {txt2}"
        decisions.append(dict(id=r["id"], why=r["why"], a=r["a"], b=r["b"], contact=r["contact"], answer=txt, merge=same,
                              image=os.path.relpath(r["image"], out)))
        if same:
            ri, rj = uf.find(r["ri"]), uf.find(r["rj"])
            if ri != rj:
                uf.union(ri, rj)
                gpts[uf.find(ri)] = np.union1d(gpts[ri], gpts[rj])
    log(f"VLM decisions: {sum(d['merge'] for d in decisions)} merge / {sum(not d['merge'] for d in decisions)} apart")
    groups = defaultdict(list)
    for k in range(len(frags)):
        groups[uf.find(k)].append(k)
    objs = []
    for g in groups.values():
        o = dict(pts=np.unique(np.concatenate([frags[k]["pts"] for k in g])), masks=sum((frags[k]["masks"] for k in g), []))
        fams = {frags[k]["fam"] for k in g} - {None}
        o["layer"] = "L1" if fams else "other"
        o["fam"] = Counter(frags[k]["fam"] for k in g if frags[k]["fam"]).most_common(1)[0][0] if fams else None
        o["why"] = dict(n_fragments=len(g), tops=Counter(frags[k]["top"] for k in g).most_common(5))
        objs.append(o)
    if a.grow:
        grown = complete_shape(sc, keep, objs, np.unique(np.concatenate([f["pts"] for f in frags])), GROW)
        log(f"shape completion: {grown} unmasked surface points added to L1 objects (geodesic <= {GROW} m)")
    # judge the judge: do the two sides belong to the same GT object (majority of points, GT point assignment)?
    from autonav.objects.eval_obj import assign_points, load_gt
    gts = load_gt(sc.c["labels"]) if sc.c["labels"] else []
    own = assign_points(sc.points, gts) if gts else np.full(len(sc.points), -1)
    for d in decisions:
        ga = [Counter(own[pair_pts[f"{d['id']}_{x}"]].tolist()).most_common(1)[0] for x in "ab"]
        d["gt"] = [(gts[g]["label"] if g >= 0 else "none", g, round(n / len(pair_pts[f"{d['id']}_{x}"]), 2)) for (g, n), x in zip(ga, "ab")]
        d["gt_same"] = bool(ga[0][0] >= 0 and ga[0][0] == ga[1][0])
    log(f"VLM vs GT: {sum(d['merge'] == d['gt_same'] for d in decisions)}/{len(decisions)} decisions agree with GT "
        f"(GT same object in {sum(d['gt_same'] for d in decisions)} pairs)")
    json.dump(decisions, open(os.path.join(out, "vlm", "decisions.json"), "w"), indent=1, ensure_ascii=False)
    export(sc, objs, keys, conc, out, dict(MCP, method="o1", min_contact=MIN_CONTACT, contact_r=CONTACT_R, size_slack=SIZE_SLACK),
           extra=dict(stats=dict(fragments=len(frags), auto_merges=n_auto, ambiguous=len(amb),
                                 vlm_calls=(len(reqs_ok) * (2 if a.vlm_debias else 1)) if not (a.no_vlm or a.vlm_all_merge) else 0,
                                 vlm_merge=sum(d["merge"] for d in decisions))), mpts=pts, partial=not a.strict_label)


if __name__ == "__main__":
    main()
