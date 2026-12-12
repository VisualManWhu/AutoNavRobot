#!/usr/bin/env python3
"""Why are seen GT objects missing from the 3D semantic memory? (plan step 3a)

For every GT object (labels.json, mapped classes) that was in view in some keyframe, classify:
  found              - matched by a confirmed memory object (1 m)
  not_confirmed      - same-class detections within 1 m exist, but the fusion did not keep / confirm an object there
  wrong_class        - detections of another class within 0.6 m, none of the right class
  only_close         - visible only from < 1.2 m (inside the distance gate; 3DGS blur zone)
  too_small          - largest projection < 1.5 % of the image
  glimpsed           - in view in fewer than 3 keyframes
  missed_visible     - clearly visible (>= 3 frames, >= 1.5 % of the image, >= 1.2 m) but never detected
Inputs: seg_bench outputs (<out>_metrics.json with per-detection frame / centre, <out>_memory.json), the keyframe dir.

    .venv/bin/python -m autonav.eval.miss_analysis --bench outputs/seg_bench/840873_gdb_sam_split_v2 \
        --kf outputs/pointnav/840873_X_exactcol/kf --labels data/InteriorGS/0016_840873/labels.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import cv2
import numpy as np

from autonav.eval.eval_memory import LABEL_TO_CLASS, match


def gt_boxes(labels):
    out = []
    for o in json.load(open(labels)):
        c = LABEL_TO_CLASS.get(o["label"].strip().lower())
        if c is None or "bounding_box" not in o:
            continue
        b = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        b[:, :2] *= -1  # annotation -> world
        out.append(dict(cls=c, label=o["label"], corners=b, center=(b.min(0) + b.max(0)) / 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--kf", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    dets = json.load(open(a.bench + "_metrics.json"))["detections"]
    mem = json.load(open(a.bench + "_memory.json"))
    preds = [dict(cls=max(l["class_votes"], key=l["class_votes"].get), center=np.array(l["center"]), id=l["id"])
             for l in mem["landmarks"] if l.get("state") == "CONFIRMED"]
    gts = gt_boxes(a.labels)
    idx = [json.loads(ln) for ln in open(os.path.join(a.kf, "index.jsonl"))]
    # visibility per GT per keyframe: centre in image, not occluded (depth), distance, projected size
    vis = defaultdict(list)
    for r in idx:
        T, K = np.array(r["T"]), np.array(r["K"])
        Ti = np.linalg.inv(T)
        D = cv2.imread(os.path.join(a.kf, r["name"] + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(float) / 1000.0
        h, w = D.shape
        for i, g in enumerate(gts):
            p = Ti[:3, :3] @ g["center"] + Ti[:3, 3]
            if not (0.3 < p[2] < 6.0):
                continue
            u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
            if not (0 <= u < w and 0 <= v < h):
                continue
            d = D[int(v), int(u)]
            ext = float(np.max(np.ptp(g["corners"][:, :2], axis=0)))
            if d > 0 and d + 0.3 + 0.5 * ext < p[2]:
                continue  # occluded
            C = (Ti[:3, :3] @ g["corners"].T).T + Ti[:3, 3]
            C = C[C[:, 2] > 0.1]
            if len(C) == 0:
                continue
            uu, vv = K[0, 0] * C[:, 0] / C[:, 2] + K[0, 2], K[1, 1] * C[:, 1] / C[:, 2] + K[1, 2]
            area = (np.clip(uu.max(), 0, w) - np.clip(uu.min(), 0, w)) * (np.clip(vv.max(), 0, h) - np.clip(vv.min(), 0, h))
            vis[i].append(dict(frame=r["name"], dist=float(np.linalg.norm(p)), area=float(area / (w * h))))
    seen = [i for i in range(len(gts)) if vis[i]]
    found_ids = set()
    for c in {gts[i]["cls"] for i in seen}:  # per-class matching, as eval_memory
        G = [i for i in seen if gts[i]["cls"] == c]
        P = [p for p in preds if p["cls"] == c]
        found_ids |= {G[gj] for _, gj, _ in match(P, [gts[i] for i in G], 1.0)}
    cats, per_cls = Counter(), defaultdict(Counter)
    rows = []
    for i in seen:
        g = gts[i]
        V = vis[i]
        near_same = [d for d in dets if d["cls"] == g["cls"] and np.linalg.norm(np.array(d["center"][:2]) - g["center"][:2]) < 1.0]
        near_other = [d for d in dets if d["cls"] != g["cls"] and np.linalg.norm(np.array(d["center"][:2]) - g["center"][:2]) < 0.6]
        far = [v for v in V if v["dist"] >= 1.2]
        if i in found_ids:
            c = "found"
        elif near_same:
            c = "not_confirmed"
        elif near_other:
            c = "wrong_class:" + Counter(d["cls"] for d in near_other).most_common(1)[0][0]
        elif not far:
            c = "only_close"
        elif max(v["area"] for v in V) < 0.015:
            c = "too_small"
        elif len(V) < 3:
            c = "glimpsed"
        else:
            c = "missed_visible"
        cats[c.split(":")[0]] += 1
        per_cls[g["cls"]][c.split(":")[0]] += 1
        rows.append(dict(cls=g["cls"], label=g["label"], center=[round(float(v), 2) for v in g["center"]], cat=c,
                         n_frames=len(V), min_dist=round(min(v["dist"] for v in V), 2),
                         max_area=round(max(v["area"] for v in V), 4), n_same_dets=len(near_same)))
    lines = [f"{len(seen)} GT objects in view (of {len(gts)}); categories:"]
    for k, n in cats.most_common():
        lines.append(f"  {k:16s} {n:3d}  ({n / len(seen):.0%})")
    lines.append("per class:")
    for c, cc in sorted(per_cls.items()):
        lines.append(f"  {c:16s} " + ", ".join(f"{k} {n}" for k, n in cc.most_common()))
    txt = "\n".join(lines)
    print(txt)
    open(a.bench + "_misses.txt", "w").write(txt + "\n")
    json.dump(rows, open(a.bench + "_misses.json", "w"), indent=1)


if __name__ == "__main__":
    main()
