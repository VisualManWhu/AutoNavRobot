#!/usr/bin/env python3
"""Carry the human verdicts of one reviewed run (web annotations + that run's web objects.json) over to another run
of the same scene by 3D position (as iphone_captures/checks/eval_annotations.py: centre within max(0.3 m, half the
reviewed object's longest side), box IoU >= 0.1, best unique match), and report what happened to every reviewed
object: kept with the same label, relabelled, gone; plus the candidate's unmatched (unreviewed) objects.

    .venv/bin/python -m autonav.objects.transfer --scene 0016h --reviewed o3 --candidate o3d
"""
import argparse
import json
import os
from collections import Counter

import numpy as np

from autonav.objects.scene import OUT


def box(o):
    return np.array(o["lo"], float), np.array(o["hi"], float)


def iou(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    return float(inter / max(np.prod(a[1] - a[0]) + np.prod(b[1] - b[0]) - inter, 1e-12))


def run(scene, reviewed, candidate, verbose=True):
    A = json.load(open(os.path.join(OUT, "web", "annotations", f"scene_{scene}_{reviewed}.json")))["objects"]
    W = {o["id"]: o for o in json.load(open(os.path.join(OUT, "web", scene, "objects", reviewed, "objects.json")))["objects"]}
    OLD = {o["id"]: o for o in json.load(open(os.path.join(OUT, scene, reviewed, "objects.json")))["objects"]}
    NEW = json.load(open(os.path.join(OUT, scene, candidate, "objects.json")))["objects"]
    obj = {int(k): v for k, v in A.items() if W[int(k)]["level"] != "structure"}
    refs = {k: OLD[W[k]["src_id"]] for k in obj}
    pairs = []
    for k, r in refs.items():
        rb = box(r)
        rad = max(0.3, 0.5 * float(max(rb[1] - rb[0])))
        for j, c in enumerate(NEW):
            if np.linalg.norm(np.array(c["center"]) - (rb[0] + rb[1]) / 2) <= rad:
                v = iou(box(c), rb)
                if v >= 0.1:
                    pairs.append((v, j, k))
    pairs.sort(reverse=True)
    uc, ur, m = set(), set(), {}
    for v, j, k in pairs:
        if j not in uc and k not in ur:
            uc.add(j)
            ur.add(k)
            m[k] = j
    out, rows = Counter(), []
    for k, v in sorted(obj.items()):
        if k in m:
            same = NEW[m[k]].get("label") == refs[k].get("label")
            st = "kept" if same else "relabelled"
        else:
            st = "gone"
        out[(v["verdict"], st)] += 1
        if v["verdict"] == "wrong" or st != "kept":
            rows.append((k, refs[k].get("label"), v["verdict"], st if st != "relabelled" else f"-> {NEW[m[k]].get('label')}"))
    est = out[("ok", "kept")] / max(out[("ok", "kept")] + out[("wrong", "kept")], 1)
    res = dict(scene=scene, reviewed=reviewed, candidate=candidate, counts={f"{a}/{b}": n for (a, b), n in out.items()},
               unreviewed=len(NEW) - len(uc), est_precision_unchanged=est, changed=rows)
    if verbose:
        print(f"{scene} {reviewed} -> {candidate}: {res['counts']}, unreviewed new {res['unreviewed']}, "
              f"precision over unchanged verdicts {est:.0%}")
        for r in rows:
            print("  ", r)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--reviewed", default="o3")
    ap.add_argument("--candidate", required=True)
    a = ap.parse_args()
    run(a.scene, a.reviewed, a.candidate)
