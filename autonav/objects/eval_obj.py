#!/usr/bin/env python3
"""O0 evaluation: layered (L1 large / L2 medium-small) 3D instance metrics with over- / under-segmentation and part
level attribution, for any method that writes an S2-style objects.json (id, label, lo, hi, center).

Layer rule for GT objects (InteriorGS labels.json, annotation -> world: xy -> -xy):
  * structure (not evaluated as objects): label in STRUCT (wall, floor, ceiling, door, window, downlights, curtain,
    carpet, flat panel light, shower partition, ...).
  * L1 (large): evaluation class in {bed, sofa, table, cabinet, refrigerator, washing_machine} (every kind of
    cabinet / wardrobe / bookshelf / dresser / cupboard / desk / dining table / teatable / bedside table, via
    eval_memory.GT_MAP), or any other floor-standing furniture-like object: bottom < 0.3 m, height >= 0.4 m, longest
    side >= 1.0 m, shorter horizontal side >= 0.3 m, not soft goods / decoration (e.g. a storage rack). InteriorGS
    boxes of some small labels are group boxes (a 1.7 m "bottle" row, "flowers"), hence the shape conditions.
  * L2 (medium / small): every other non-structural object with longest side >= 0.2 m (chairs, lamps, plants, TV,
    toilet, boxes, ...). Smaller GT (cups, books, ...) are not counted in this round.
  Predicted objects belong to the layer of their evaluation class (L1 / L2 classes above); unlabelled or
  non-evaluation-class predictions count only in the class-agnostic metrics.

Point-level coverage (needs the fused scene, autonav.objects.scene): every scene point is assigned to the smallest
non-structural GT box containing it (+2 cm). A prediction's point set is its own point ids when the method provides
them (<objects>_points.npz), otherwise the scene points inside its box. cov(p, g) = |pts(g) n pts(p)| / |pts(g)|.
  * over-segmented GT: >= 2 predictions each cover > 20 % of it.
  * under-segmenting prediction: covers >= 2 GT objects > 20 % each (rate over predictions that cover any GT > 20 %).
  * fragmented GT (looser over-segmentation): >= 2 predictions each with >= 50 % of their points inside it and
    covering >= 5 % of it (parts of it, e.g. single cabinet doors).
  * part hit: some prediction centre inside the GT box (+0.1 m).
  * attribution of each seen GT: found (IoU >= 0.25 with any prediction) / split (over-segmented or fragmented) / merged (its best
    covering prediction under-segments) / partial (part hit or cover > 20 % only) / missed.
Class-aware precision / recall: Hungarian per evaluation class, 3D box IoU >= 0.25 (and the old centre <= 1 m), recall
over GT seen in the keyframes (eval3d.seen).

    .venv/bin/python -m autonav.objects.eval_obj --scene 0016 --objects outputs/objects/0016/mc/objects.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from autonav.eval.eval_memory import LABEL_TO_CLASS
from autonav.objects.scene import Scene
from autonav.semantic.eval3d import iou3d, seen, to_class

IOU_THR = 0.25
COV = 0.20
STRUCT = {"wall", "floor", "ceiling", "door", "window", "downlights", "doorframe", "curtain", "beam", "baseboard",
          "carpet", "flat panel light", "shower room partition", "pool", "other"}
SOFT = {"quilt", "blanket", "flowers", "pillow", "body pillow", "clothes", "towel", "decorative painting", "mirror"}
L1_CLASSES = {"bed", "sofa", "table", "cabinet", "refrigerator", "washing_machine"}
L2_CLASSES = {"chair", "lamp", "plant", "tv", "toilet"}


def gt_layer(label, lo, hi):
    l = label.strip().lower()
    if l in STRUCT:
        return "S"
    ext = hi - lo
    cls = LABEL_TO_CLASS.get(l)
    furn = (lo[2] < 0.3 and ext[2] >= 0.4 and max(ext[:2]) >= 1.0 and min(ext[:2]) >= 0.3 and l not in SOFT)
    if cls in L1_CLASSES or (cls is None and furn):
        return "L1"
    if max(ext) >= 0.2:
        return "L2"
    return None


def load_gt(labels):
    out = []
    for o in json.load(open(labels)):
        if "bounding_box" not in o:
            continue
        b = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        b[:, :2] *= -1
        lo, hi = b.min(0), b.max(0)
        out.append(dict(gid=o.get("ins_id"), label=o["label"], cls=LABEL_TO_CLASS.get(o["label"].strip().lower()),
                        lo=lo, hi=hi, center=(lo + hi) / 2, layer=gt_layer(o["label"], lo, hi)))
    return out


def pred_layer(cls):
    return "L1" if cls in L1_CLASSES else "L2" if cls in L2_CLASSES else None


def in_box(P, lo, hi, m=0.0):
    return np.all((P >= lo - m) & (P <= hi + m), axis=1)


def assign_points(points, gts):
    """scene point -> index of the smallest non-structural GT box containing it (-1 none)"""
    own = np.full(len(points), -1, np.int32)
    best = np.full(len(points), np.inf)
    for i, g in enumerate(gts):
        if g["layer"] not in ("L1", "L2"):
            continue
        sel = np.where(in_box(points, g["lo"], g["hi"], 0.02))[0]
        vol = float(np.prod(g["hi"] - g["lo"] + 0.04))
        b = sel[vol < best[sel]]
        own[b], best[b] = i, vol
    return own


def match(P, G, metric):
    if not P or not G:
        return []
    if metric == "iou":
        C = np.array([[-iou3d(np.array(p["lo"]), np.array(p["hi"]), g["lo"], g["hi"]) for g in G] for p in P])
        r, c = linear_sum_assignment(C)
        return [(i, j) for i, j in zip(r, c) if -C[i, j] >= IOU_THR]
    C = np.array([[np.linalg.norm(np.array(p["center"]) - g["center"]) for g in G] for p in P])
    r, c = linear_sum_assignment(C)
    return [(i, j) for i, j in zip(r, c) if C[i, j] <= 1.0]


def evaluate(scene: Scene, objs, pts_of=None, name=""):
    gts = load_gt(scene.c["labels"])
    vis = seen(gts, scene.c["kf"])
    own = assign_points(scene.points, gts)
    gpts = defaultdict(list)
    for pid, gi in enumerate(own):
        if gi >= 0:
            gpts[gi].append(pid)
    gn = {gi: len(v) for gi, v in gpts.items()}
    for i, g in enumerate(gts):
        g["seen"] = bool(vis[i])
        g["npts"] = gn.get(i, 0)
    for o in objs:
        o["cls"] = to_class(o.get("label"))
        o["layer"] = pred_layer(o["cls"])
    # coverage matrix cov[p][g] = fraction of g's points inside p
    cov = defaultdict(dict)
    pfrac_in = defaultdict(dict)  # fraction of p's points inside g
    ppts = {}
    for pi, o in enumerate(objs):
        if pts_of is not None and str(o["id"]) in pts_of:
            pids = np.asarray(pts_of[str(o["id"])])
        else:
            pids = np.where(in_box(scene.points, np.array(o["lo"]), np.array(o["hi"])))[0]
        ppts[pi] = pids
        if len(pids) == 0:
            continue
        gi, n = np.unique(own[pids], return_counts=True)
        for g_, n_ in zip(gi, n):
            if g_ >= 0:
                cov[pi][int(g_)] = n_ / gn[int(g_)]
                pfrac_in[pi][int(g_)] = n_ / len(pids)
    res = dict(method=name, scene=scene.scene, n_pred=len(objs), n_labelled=sum(1 for o in objs if o.get("label")))
    lines = [f"== {name} on {scene.scene}: {len(objs)} instances, {res['n_labelled']} labelled, "
             f"{sum(1 for o in objs if o['cls'])} in evaluation classes"]
    ov_min = 50  # GT needs >= 50 observed points for coverage-based metrics
    for layer in ("L1", "L2"):
        G_all = [i for i, g in enumerate(gts) if g["layer"] == layer]
        Gs = [i for i in G_all if gts[i]["seen"]]
        # class-aware
        R = {}
        for metric in ("iou", "center"):
            tp = tps = npred = nseen = 0
            for c in sorted({gts[i]["cls"] for i in G_all if gts[i]["cls"]}):
                P = [o for o in objs if o["cls"] == c]
                G = [gts[i] for i in G_all if gts[i]["cls"] == c]
                tp += len(match(P, G, metric))
                tps += len(match(P, [g for g in G if g["seen"]], metric))
                npred += len(P)
                nseen += sum(g["seen"] for g in G)
            R[metric] = dict(prec=tp / max(npred, 1), rec=tps / max(nseen, 1), tp=tp, n_pred=npred, tps=tps, n_seen=nseen)
        # point-level: Hungarian per class on point IoU (prediction's points vs the GT's assigned points) >= 0.25
        tp = tps = npred = nseen = 0
        gset = {i: set(gpts[i]) for i in G_all}
        for c in sorted({gts[i]["cls"] for i in G_all if gts[i]["cls"]}):
            Pi = [pi for pi, o in enumerate(objs) if o["cls"] == c]
            Gi = [i for i in G_all if gts[i]["cls"] == c]
            npred += len(Pi)
            nseen += sum(gts[i]["seen"] for i in Gi)
            if not Pi or not Gi:
                continue
            C = np.zeros((len(Pi), len(Gi)))
            for a_, pi in enumerate(Pi):
                ps = set(ppts.get(pi, np.zeros(0, int)).tolist())
                for b_, i in enumerate(Gi):
                    inter = len(ps & gset[i]) if gset[i] else 0
                    C[a_, b_] = inter / max(len(ps) + len(gset[i]) - inter, 1)
            r_, c_ = linear_sum_assignment(-C)
            m_ = [(x, y) for x, y in zip(r_, c_) if C[x, y] >= IOU_THR]
            tp += len(m_)
            tps += sum(gts[Gi[y]]["seen"] for _, y in m_)
        R["piou"] = dict(prec=tp / max(npred, 1), rec=tps / max(nseen, 1), tp=tp, n_pred=npred, tps=tps, n_seen=nseen)
        # class-agnostic recall
        Gg = [gts[i] for i in Gs]
        m = match(objs, Gg, "iou")
        found = {Gs[j] for _, j in m}
        # coverage based
        Gc = [i for i in Gs if gts[i]["npts"] >= ov_min]
        covers = {i: [(pi, cov[pi][i]) for pi in cov if cov[pi].get(i, 0) > COV] for i in Gc}
        over = {i for i in Gc if len(covers[i]) >= 2}
        under_p = {pi for pi in cov if sum(1 for g_, c_ in cov[pi].items() if c_ > COV and gts[g_]["layer"] == layer) >= 2}
        cover_p = {pi for pi in cov if any(c_ > COV and gts[g_]["layer"] == layer for g_, c_ in cov[pi].items())}
        under_g = {i for i in Gc if any(pi in under_p for pi, _ in covers[i])}
        parts = {i: sum(1 for pi in pfrac_in if pfrac_in[pi].get(i, 0) >= 0.5 and cov[pi].get(i, 0) >= 0.05) for i in Gc}
        frag = {i for i in Gc if parts[i] >= 2}

        def part_hit(g):
            return any(all(g["lo"][k] - 0.1 <= o["center"][k] <= g["hi"][k] + 0.1 for k in range(3)) for o in objs)

        att = Counter()
        attr = {}
        for i in Gs:
            g = gts[i]
            if i in found:
                a_ = "found"
            elif i in over or i in frag:
                a_ = "split"
            elif i in under_g:
                a_ = "merged"
            elif part_hit(g) or covers.get(i):
                a_ = "partial"
            else:
                a_ = "missed"
            att[a_] += 1
            attr[i] = a_
        res[layer] = dict(cls=R, agn_rec=len(found) / max(len(Gs), 1), n_seen=len(Gs), n_cov=len(Gc),
                          over=len(over) / max(len(Gc), 1), under=len(under_p) / max(len(cover_p), 1),
                          under_gt=len(under_g) / max(len(Gc), 1), n_under_p=len(under_p), n_cover_p=len(cover_p),
                          frag=len(frag) / max(len(Gc), 1),
                          parts_per_gt=float(np.mean([parts[i] for i in Gc])) if Gc else 0.0,
                          part_hit=sum(part_hit(gts[i]) for i in Gs) / max(len(Gs), 1), attribution=dict(att))
        r = res[layer]
        lines.append(f"[{layer}] class-aware IoU>={IOU_THR}: P {R['iou']['tp']}/{R['iou']['n_pred']} = {R['iou']['prec']:.0%}, "
                     f"R {R['iou']['tps']}/{R['iou']['n_seen']} = {R['iou']['rec']:.0%} | centre 1 m: P {R['center']['prec']:.0%} "
                     f"R {R['center']['rec']:.0%} | point IoU: P {R['piou']['prec']:.0%} R {R['piou']['rec']:.0%}")
        lines.append(f"     class-agnostic recall {len(found)}/{len(Gs)} = {r['agn_rec']:.0%}; part hit {r['part_hit']:.0%}; "
                     f"over-seg {len(over)}/{len(Gc)} = {r['over']:.0%}; under-seg preds {len(under_p)}/{len(cover_p)} = "
                     f"{r['under']:.0%} (GT involved {r['under_gt']:.0%}); fragmented {len(frag)}/{len(Gc)} = {r['frag']:.0%}, "
                     f"parts/GT {r['parts_per_gt']:.2f}")
        lines.append(f"     attribution (seen GT): {dict(att)}")
        res[layer]["per_gt"] = [dict(gid=gts[i]["gid"], label=gts[i]["label"], attr=attr[i], npts=gts[i]["npts"],
                                     covers=[(objs[pi]["id"], round(c_, 2)) for pi, c_ in sorted(covers.get(i, []), key=lambda t: -t[1])])
                                for i in Gs]
    return res, "\n".join(lines)


def load_points(path):
    if path and os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--objects", required=True)
    ap.add_argument("--points", default="", help="npz {id: point ids}; default <objects>_points.npz if present")
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default="", help="default <objects dir>/eval_obj.{txt,json}")
    a = ap.parse_args()
    sc = Scene(a.scene)
    objs = json.load(open(a.objects))["objects"]
    pp = a.points or os.path.splitext(a.objects)[0] + "_points.npz"
    res, txt = evaluate(sc, objs, load_points(pp), a.name or os.path.basename(os.path.dirname(a.objects)))
    print(txt)
    base = a.out or os.path.join(os.path.dirname(a.objects), "eval_obj")
    open(base + ".txt", "w").write(txt + "\n")
    json.dump(res, open(base + ".json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
