#!/usr/bin/env python3
"""Evaluate 3D object instances (instances3d.py objects.json) against the scene GT (InteriorGS labels.json).

Matching (per class, Hungarian): primary = axis-aligned 3D box IoU >= IOU_THR between the predicted box and the GT
box (labels.json corners, annotation -> world: xy -> -xy); reference = centre distance <= 1 m (the earlier metric).
Reports per-class and overall precision, recall of *seen* GT objects (in view in some keyframe, not occluded), and a
class-agnostic instance recall over all non-structural GT objects (>= 0.2 m): is every object found as *some*
instance? Vocabulary labels are mapped to the 11 navigation-relevant evaluation classes.

    .venv/bin/python -m autonav.semantic.eval3d --objects outputs/semantic/840873/s2/objects.json \
        --kf outputs/pointnav/840873_X_exactcol/kf --labels data/InteriorGS/0016_840873/labels.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from autonav.eval.eval_memory import LABEL_TO_CLASS

IOU_THR = 0.25
# vocabulary concept / name keywords -> evaluation class
VOCAB_TO_CLASS = [("washing machine", "washing_machine"), ("refrigerator", "refrigerator"), ("fridge", "refrigerator"),
                  ("toilet", "toilet"), ("television", "tv"), ("tv", "tv"), ("plant", "plant"), ("lamp", "lamp"),
                  ("chandelier", "lamp"), ("light", "lamp"), ("sofa", "sofa"), ("couch", "sofa"), ("bed", "bed"),
                  ("armchair", "chair"), ("chair", "chair"), ("stool", "chair"), ("nightstand", "table"),
                  ("bedside", "table"), ("desk", "table"), ("table", "table"), ("wardrobe", "cabinet"),
                  ("cabinet", "cabinet"), ("bookshelf", "cabinet"), ("bookcase", "cabinet"), ("shelf", "cabinet"),
                  ("dresser", "cabinet"), ("cupboard", "cabinet"), ("drawer", "cabinet")]
STRUCT = {"wall", "floor", "ceiling", "door", "window", "downlights", "doorframe", "curtain", "beam", "baseboard"}


def to_class(label):
    if not label:
        return None
    s = label.lower()
    for k, c in VOCAB_TO_CLASS:
        if k in s:
            return c
    return None


def gt_objects(labels):
    out = []
    for o in json.load(open(labels)):
        if "bounding_box" not in o:
            continue
        b = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        b[:, :2] *= -1
        lo, hi = b.min(0), b.max(0)
        out.append(dict(label=o["label"], cls=LABEL_TO_CLASS.get(o["label"].strip().lower()), lo=lo, hi=hi,
                        center=(lo + hi) / 2, struct=o["label"].strip().lower() in STRUCT))
    return out


def iou3d(a_lo, a_hi, b_lo, b_hi):
    ov = np.clip(np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo), 0, None)
    inter = float(np.prod(ov))
    va, vb = float(np.prod(a_hi - a_lo)), float(np.prod(b_hi - b_lo))
    return inter / max(va + vb - inter, 1e-9)


def seen(gts, kf):
    idx = [json.loads(l) for l in open(os.path.join(kf, "index.jsonl"))]
    s = np.zeros(len(gts), bool)
    for r in idx[::2]:
        T, K = np.array(r["T"]), np.array(r["K"])
        Ti = np.linalg.inv(T)
        D = cv2.imread(os.path.join(kf, r["name"] + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
        h, w = D.shape
        for i, g in enumerate(gts):
            if s[i]:
                continue
            p = Ti[:3, :3] @ g["center"] + Ti[:3, 3]
            if not (0.3 < p[2] < 4.0):
                continue
            u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
            if 0 <= u < w and 0 <= v < h:
                d = D[int(v), int(u)]
                if d <= 0 or d + 0.3 + 0.5 * float(np.max(g["hi"][:2] - g["lo"][:2])) >= p[2]:
                    s[i] = True
    return s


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", required=True)
    ap.add_argument("--kf", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    objs = json.load(open(a.objects))["objects"]
    gts = gt_objects(a.labels)
    vis = seen(gts, a.kf)
    for g, s in zip(gts, vis):
        g["seen"] = bool(s)
    for o in objs:
        o["cls"] = to_class(o.get("label"))
    classes = sorted({g["cls"] for g in gts if g["cls"]})
    res = {}
    lines = []
    for metric in ("iou", "center"):
        tp = tps = npred = nseen = 0
        rows = []
        for c in classes:
            P = [o for o in objs if o["cls"] == c]
            G = [g for g in gts if g["cls"] == c]
            Gs = [g for g in G if g["seen"]]
            m, ms = match(P, G, metric), match(P, Gs, metric)
            tp += len(m)
            tps += len(ms)
            npred += len(P)
            nseen += len(Gs)
            rows.append((c, len(P), len(Gs), len(m), len(ms)))
        res[metric] = dict(prec=tp / max(npred, 1), rec_seen=tps / max(nseen, 1), n_pred=npred, n_seen=nseen)
        lines.append(f"[{metric}] precision {tp}/{npred} = {tp / max(npred, 1):.0%}, recall(seen) {tps}/{nseen} = "
                     f"{tps / max(nseen, 1):.0%}")
        if metric == "iou":
            lines += [f"   {c:16s} pred {p:3d} seen-GT {s:3d} TP {t:3d} TP_seen {ts:3d}" for c, p, s, t, ts in rows]
    # part level: a seen GT object is "covered" if the centre of some predicted instance (its class / any class) lies
    # inside its box (+0.1 m) - separates "not found" from "found but split into parts / merged"
    def covered(g, P):
        return any(all(g["lo"][k] - 0.1 <= o["center"][k] <= g["hi"][k] + 0.1 for k in range(3)) for o in P)
    Gs_cls = [g for g in gts if g["seen"] and g["cls"]]
    cov_cls = sum(covered(g, [o for o in objs if o["cls"] == g["cls"]]) for g in Gs_cls)
    Gs_all = [g for g in gts if g["seen"] and not g["struct"] and float(np.max(g["hi"] - g["lo"])) >= 0.2]
    cov_all = sum(covered(g, objs) for g in Gs_all)
    res["part"] = dict(cov_cls=cov_cls / max(len(Gs_cls), 1), cov_any=cov_all / max(len(Gs_all), 1))
    lines.append(f"[part level] seen GT covered by a same-class instance centre {cov_cls}/{len(Gs_cls)} = "
                 f"{cov_cls / max(len(Gs_cls), 1):.0%}; by any instance {cov_all}/{len(Gs_all)} = {cov_all / max(len(Gs_all), 1):.0%}")
    # class-agnostic instance recall (any instance, IoU) over seen non-structural GT >= 0.2 m
    G = [g for g in gts if g["seen"] and not g["struct"] and float(np.max(g["hi"] - g["lo"])) >= 0.2]
    m = match(objs, G, "iou")
    res["agnostic"] = dict(rec_seen=len(m) / max(len(G), 1), n_seen=len(G))
    lines.append(f"[class-agnostic] instance recall (IoU >= {IOU_THR}) {len(m)}/{len(G)} = {len(m) / max(len(G), 1):.0%}; "
                 f"{len(objs)} instances, {sum(1 for o in objs if o['label'])} labelled, "
                 f"{sum(1 for o in objs if o['cls'])} in evaluation classes")
    txt = "\n".join(lines)
    print(txt)
    base = os.path.splitext(a.objects)[0]
    open(base + "_eval.txt", "w").write(txt + "\n")
    json.dump(res, open(base + "_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
