#!/usr/bin/env python3
"""Bring existing results into the O0 evaluation format (outputs/objects/<scene>/<method>/objects.json [+ _points.npz]).

  * S2 (autonav.semantic.instances3d objects.json): copied; point ids rebuilt from each instance's listed views
    (frame, mask) on the fused scene (views are capped at 200 per instance in S2's file).
  * M2 (SemanticMap3D memory.json): landmarks -> boxes (centre +- extent / 2), label = top class vote; box only.

    .venv/bin/python -m autonav.objects.convert --scene 0016
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np

from autonav.objects.scene import Scene


def s2(sc: Scene):
    d = json.load(open(sc.c["s2"]))
    name2f = {n: i for i, n in enumerate(sc.names)}
    cache = {}
    pts = {}
    for o in d["objects"]:
        cnt = Counter()
        for fr, mid in o["views"]:
            f = name2f[fr]
            if f not in cache:
                cache = {f: sc.label(f)}
            lab = cache[f]
            ids = np.asarray(sc.pix[f])[lab == mid]
            cnt.update(np.unique(ids[ids >= 0]).tolist())
        keep = [p for p, c in cnt.items() if c >= 2] if len(o["views"]) >= 4 else list(cnt)
        pts[str(o["id"])] = np.array(sorted(keep), np.int64)
    out = os.path.join(sc.c["out"], "s2")
    os.makedirs(out, exist_ok=True)
    json.dump(d, open(os.path.join(out, "objects.json"), "w"))
    np.savez_compressed(os.path.join(out, "objects_points.npz"), **pts)
    print(f"S2 {len(d['objects'])} objects -> {out}")


def m2(sc: Scene):
    mem = json.load(open(os.path.join(sc.c["m2"], "memory.json")))
    objs = []
    for L in mem["landmarks"]:
        if L.get("state") != "CONFIRMED":  # as eval_memory (confirmed only)
            continue
        c, e = np.array(L["center"]), np.array(L["extent"])
        lab = max(L["class_votes"], key=L["class_votes"].get) if L["class_votes"] else None
        lab = {"plant": "potted plant", "washing_machine": "washing machine"}.get(lab, lab)
        objs.append(dict(id=L["id"], label=lab, lo=(c - e / 2).tolist(), hi=(c + e / 2).tolist(), center=c.tolist(),
                         state=L.get("state")))
    out = os.path.join(sc.c["out"], "m2")
    os.makedirs(out, exist_ok=True)
    json.dump(dict(objects=objs), open(os.path.join(out, "objects.json"), "w"))
    print(f"M2 {len(objs)} landmarks -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    a = ap.parse_args()
    sc = Scene(a.scene)
    s2(sc)
    if not a.scene.endswith("h"):  # M2 exists only for the dog runs
        m2(sc)
