#!/usr/bin/env python3
"""Instance overlays on keyframes: every pixel coloured by the instance that owns its scene point, one panel per
method, side by side with the RGB keyframe. Frames are chosen as the ones that see most of a given GT object.

    .venv/bin/python -m autonav.objects.viz --scene 0016 --gt 245 --methods s2 mc o1 --out outputs/objects/0016/viz
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from autonav.objects.eval_obj import assign_points, load_gt
from autonav.objects.scene import Scene

RNG = np.random.default_rng(3)
PAL = (RNG.random((4096, 3)) * 200 + 55).astype(np.uint8)


def load_method(sc, m):
    d = os.path.join(sc.c["out"], m)
    objs = json.load(open(os.path.join(d, "objects.json")))["objects"]
    owner = np.full(len(sc.points), -1, np.int32)
    p = os.path.join(d, "objects_points.npz")
    z = np.load(p) if os.path.exists(p) else None
    for o in sorted(objs, key=lambda o: -int(o.get("n_pts", 0) or 0)):  # small objects drawn on top
        if z is not None and str(o["id"]) in z.files:
            owner[z[str(o["id"])]] = o["id"]
        else:
            lo, hi = np.array(o["lo"]), np.array(o["hi"])
            owner[np.all((sc.points >= lo) & (sc.points <= hi), 1)] = o["id"]
    return objs, owner


def best_frames(sc, pids, k=2, min_gap=20):
    pids = np.asarray(pids)
    sel = np.zeros(len(sc.points), bool)
    sel[pids] = True
    score = []
    for f in range(len(sc.names)):
        px = np.asarray(sc.pix[f])
        v = px[px >= 0]
        score.append(sel[v].sum())
    order = np.argsort(score)[::-1]
    out = []
    for f in order:
        if all(abs(int(f) - g) >= min_gap for g in out):
            out.append(int(f))
        if len(out) == k:
            break
    return out


def overlay(sc, f, owner, objs, title):
    img = sc.rgb_image(f).copy()
    px = np.asarray(sc.pix[f])
    h, w = px.shape
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    inst = np.where(px >= 0, owner[np.maximum(px, 0)], -1)
    col = small.copy()
    m = inst >= 0
    col[m] = (0.35 * small[m] + 0.65 * PAL[inst[m] % len(PAL)]).astype(np.uint8)
    col[~m] = (0.5 * small[~m]).astype(np.uint8)
    # instance borders
    e = np.zeros_like(m)
    e[1:, :] |= inst[1:, :] != inst[:-1, :]
    e[:, 1:] |= inst[:, 1:] != inst[:, :-1]
    col[e & m] = 255
    col = cv2.resize(col, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    lab = {o["id"]: (o.get("label") or "-") for o in objs}
    for i in np.unique(inst[m]):
        ys, xs = np.where(inst == i)
        if len(xs) < 150:
            continue
        cv2.putText(col, f"{i}:{lab.get(int(i), '?')}"[:22], (int(np.median(xs)) * 2 - 30, int(np.median(ys)) * 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(col, f"{i}:{lab.get(int(i), '?')}"[:22], (int(np.median(xs)) * 2 - 30, int(np.median(ys)) * 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    n = len(np.unique(inst[m]))
    cv2.rectangle(col, (0, 0), (w * 2, 26), (0, 0, 0), -1)
    cv2.putText(col, f"{title}  ({n} instances in view)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return col


def strip(sc, f, methods, loaded):
    rgb = sc.rgb_image(f)
    rgb = cv2.resize(rgb, (640, 480))
    rgb = rgb.copy()
    cv2.rectangle(rgb, (0, 0), (640, 26), (0, 0, 0), -1)
    cv2.putText(rgb, f"keyframe {sc.names[f]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    panels = [rgb] + [overlay(sc, f, loaded[m][1], loaded[m][0], m) for m in methods]
    return np.concatenate(panels, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--gt", nargs="*", default=[], help="GT ins_id(s) to find frames for")
    ap.add_argument("--frames", nargs="*", type=int, default=[])
    ap.add_argument("--methods", nargs="+", default=["s2", "mc"])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = Scene(a.scene)
    loaded = {m: load_method(sc, m) for m in a.methods}
    os.makedirs(a.out, exist_ok=True)
    jobs = [(f"frame{f}", f) for f in a.frames]
    if a.gt:
        gts = load_gt(sc.c["labels"])
        own = assign_points(sc.points, gts)
        for gid in a.gt:
            gi = [i for i, g in enumerate(gts) if g["gid"] == gid][0]
            for f in best_frames(sc, np.where(own == gi)[0], a.k):
                jobs.append((f"gt{gid}_{gts[gi]['label'].replace(' ', '_')}_f{f}", f))
    for name, f in jobs:
        im = strip(sc, f, a.methods, loaded)
        p = os.path.join(a.out, f"{name}.jpg")
        cv2.imwrite(p, im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(p)


if __name__ == "__main__":
    main()
