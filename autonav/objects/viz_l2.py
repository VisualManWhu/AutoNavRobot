#!/usr/bin/env python3
"""Draw O2 L2 hypotheses (oriented boxes, colour per object, label + seed frame) and GT boxes (thin white) on
keyframes chosen as the best views of given GT objects.

    .venv/bin/python -m autonav.objects.viz_l2 --scene 0013 --gt 387 390 --method o2
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from autonav.objects.eval_obj import assign_points, load_gt
from autonav.objects.l2 import obb_corners
from autonav.objects.scene import Scene
from autonav.objects.viz import PAL, best_frames

EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_box(img, sc, f, C, col, th):
    Ti = np.linalg.inv(sc.T[f])
    K = sc.K[f]
    pc = (Ti[:3, :3] @ C.T).T + Ti[:3, 3]
    for a, b in EDGES:
        p, q = pc[a], pc[b]
        if p[2] < 0.1 and q[2] < 0.1:
            continue
        if p[2] < 0.1 or q[2] < 0.1:  # clip to the near plane
            t = (0.1 - p[2]) / (q[2] - p[2])
            r = p + t * (q - p)
            p, q = (r, q) if p[2] < 0.1 else (p, r)
        uv = [(int(K[0, 0] * x[0] / x[2] + K[0, 2]), int(K[1, 1] * x[1] / x[2] + K[1, 2])) for x in (p, q)]
        cv2.line(img, uv[0], uv[1], col, th, cv2.LINE_AA)
    return pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--method", default="o2")
    ap.add_argument("--gt", nargs="*", default=[])
    ap.add_argument("--frames", nargs="*", type=int, default=[])
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    sc = Scene(a.scene)
    d = os.path.join(sc.c["out"], a.method)
    objs = [o for o in json.load(open(os.path.join(d, "objects.json")))["objects"] if o.get("layer") == "L2"]
    gts = load_gt(sc.c["labels"])
    own = assign_points(sc.points, gts)
    out = os.path.join(d, "viz_l2")
    os.makedirs(out, exist_ok=True)
    jobs = [(f"frame{f}", f) for f in a.frames]
    for gid in a.gt:
        gi = [i for i, g in enumerate(gts) if g["gid"] == gid][0]
        for f in best_frames(sc, np.where(own == gi)[0], a.k, min_gap=15):
            jobs.append((f"gt{gid}_{gts[gi]['label'].replace(' ', '_')}_f{f}", f))
    for name, f in jobs:
        img = sc.rgb_image(f).copy()
        for g in gts:
            if g["layer"] in ("L1", "L2"):
                lo, hi = g["lo"], g["hi"]
                C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                draw_box(img, sc, f, C, (255, 255, 255), 1)
        for o in objs:
            ob = o["obb"]
            R = np.array([[np.cos(ob["yaw"]), -np.sin(ob["yaw"]), 0], [np.sin(ob["yaw"]), np.cos(ob["yaw"]), 0], [0, 0, 1]])
            C = obb_corners(np.array(ob["c"]), R, np.array(ob["e"]))
            col = tuple(int(x) for x in PAL[o["id"] % len(PAL)])
            pc = draw_box(img, sc, f, C, col, 2)
            c = pc.mean(0)
            if c[2] > 0.3:
                K = sc.K[f]
                u, v = int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])
                if 0 <= u < 640 and 0 <= v < 480:
                    t = f"{o['id']}:{o['label']} (seed {o['seed']['frame']})"
                    cv2.putText(img, t, (u - 40, v), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
                    cv2.putText(img, t, (u - 40, v), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        cv2.imwrite(os.path.join(out, name + ".jpg"), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(os.path.join(out, name + ".jpg"))


if __name__ == "__main__":
    main()
