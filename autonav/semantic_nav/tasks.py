#!/usr/bin/env python3
"""Semantic-instruction navigation tasks with ground truth (plan step 5b, N2), and the GT-label memory.

Task kinds (first round): "object" - find any instance of a class ("找一把椅子" / "find a chair"); "relation" - the
instance of class A next to an instance of class B ("沙发旁边的植物" / "the plant next to the sofa").
Each task: id, kind, zh / en instruction (one of them is used, ~2/3 Chinese), target class, valid GT instance ids
(any of them counts), start pose (from the PointNav start pool, seeded), time limit.
Only targets the dog can stand next to count: some free map cell within REACH m of the target footprint.

GT memory (upper-bound tier): labels.json objects in the 11 evaluation classes as SemanticMap3D-style landmarks
(world = map frame: xy -> -xy of the annotation).

    .venv/bin/python -m autonav.semantic_nav.tasks --igs data/InteriorGS/0016_840873 --n 20 --out config/semnav_840873.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from autonav.eval.eval_memory import LABEL_TO_CLASS

ZH = {"chair": "椅子", "table": "桌子", "sofa": "沙发", "bed": "床", "cabinet": "柜子", "tv": "电视", "plant": "绿植",
      "lamp": "灯", "toilet": "马桶", "refrigerator": "冰箱", "washing_machine": "洗衣机"}
EN = {"washing_machine": "washing machine", "tv": "TV"}
ZH_OBJ = ["找一下{c}", "带我去{c}那里", "{c}在哪里？去看看", "去找{c}"]
EN_OBJ = ["find the {c}", "go to the {c}", "where is the {c}? take me there"]
REACH = 1.0
RELATION_M = 1.2


def gt_landmarks(labels):
    out = []
    for o in json.load(open(labels)):
        c = LABEL_TO_CLASS.get(o["label"].strip().lower())
        if c is None or "bounding_box" not in o:
            continue
        b = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        b[:, :2] *= -1
        lo, hi = b.min(0), b.max(0)
        out.append(dict(id=str(o["ins_id"]), label=c, name=o["label"], center=((lo + hi) / 2).round(3).tolist(),
                        extent=(hi - lo).round(3).tolist(), lo=lo.round(3).tolist(), hi=hi.round(3).tolist(),
                        state="CONFIRMED"))
    return out


def footprint_dist(x, y, lm):
    dx = max(lm["lo"][0] - x, 0, x - lm["hi"][0])
    dy = max(lm["lo"][1] - y, 0, y - lm["hi"][1])
    return math.hypot(dx, dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--igs", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avoid", default="", help="earlier task file: draw fresh start poses away from its starts")
    a = ap.parse_args()
    sid = a.igs.rstrip("/").split("_")[-1]
    rng = np.random.default_rng(a.seed)
    meta = json.load(open(f"{a.igs}/occupancy.json"))
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    gmap = np.array(Image.open(f"data/pointnav/{sid}/map.pgm")) == 255
    clear = distance_transform_edt(gmap) * s
    stand = gmap & (clear >= 0.3)  # where the dog's centre can stand
    rr, cc = np.nonzero(stand)
    SX, SY = (cc + 0.5) * s - mx[0], -(mn[1] + (rr + 0.5) * s)
    lms = gt_landmarks(f"{a.igs}/labels.json")

    def reachable(lm):
        dx = np.maximum(np.maximum(lm["lo"][0] - SX, 0), SX - lm["hi"][0])
        dy = np.maximum(np.maximum(lm["lo"][1] - SY, 0), SY - lm["hi"][1])
        return bool((np.hypot(dx, dy) <= REACH - 0.2).any())

    lms = [l for l in lms if reachable(l)]
    starts = [e["start"] for e in json.load(open(f"config/pointnav_{sid}.json"))]
    if a.avoid:  # fresh start poses: open floor (>= 0.5 m clearance, main free component), > 1 m from earlier starts
        from scipy.ndimage import label
        old = [tk["start"] for tk in json.load(open(a.avoid))["tasks"]]
        lab, _ = label(gmap)
        main = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        r2, c2 = np.nonzero(main & (clear >= 0.5))
        X2, Y2 = (c2 + 0.5) * s - mx[0], -(mn[1] + (r2 + 0.5) * s)
        far = np.array([min(math.hypot(x - o[0], y - o[1]) for o in old) > 1.0 for x, y in zip(X2, Y2)])
        idx = rng.choice(np.nonzero(far)[0], size=min(200, int(far.sum())), replace=False)
        starts = [[round(float(X2[i]), 3), round(float(Y2[i]), 3), round(float(rng.uniform(-math.pi, math.pi)), 3)] for i in idx]
    by_cls = {}
    for l in lms:
        by_cls.setdefault(l["label"], []).append(l)
    tasks = []
    n_obj = int(round(a.n * 0.7))
    classes = sorted(by_cls, key=lambda c: -len(by_cls[c]))
    for k in range(n_obj):
        c = classes[k % len(classes)]
        zh = rng.random() < 0.67
        tmpl = (ZH_OBJ if zh else EN_OBJ)[int(rng.integers(4 if zh else 3))]
        tasks.append(dict(kind="object", lang="zh" if zh else "en",
                          instruction=tmpl.format(c=ZH[c] if zh else EN.get(c, c)), cls=c,
                          targets=[l["id"] for l in by_cls[c]]))
    # relations: A next to B, unique: exactly one A within RELATION_M of some B
    rel = []
    for A in lms:
        for B in lms:
            if A["label"] == B["label"]:
                continue
            d = math.hypot(A["center"][0] - B["center"][0], A["center"][1] - B["center"][1])
            if d < RELATION_M:
                n_a = sum(1 for A2 in by_cls[A["label"]] if any(
                    math.hypot(A2["center"][0] - B2["center"][0], A2["center"][1] - B2["center"][1]) < RELATION_M
                    for B2 in by_cls[B["label"]]))
                if n_a < len(by_cls[A["label"]]):  # the relation actually narrows the choice
                    rel.append((A, B))
    rng.shuffle(rel)
    seen = set()
    for A, B in rel:
        if len([t for t in tasks if t["kind"] == "relation"]) >= a.n - n_obj:
            break
        key = (A["label"], B["label"])
        if key in seen:
            continue
        seen.add(key)
        valid = [A2["id"] for A2 in by_cls[A["label"]] if any(
            math.hypot(A2["center"][0] - B2["center"][0], A2["center"][1] - B2["center"][1]) < RELATION_M
            for B2 in by_cls[B["label"]])]
        zh = rng.random() < 0.67
        instr = (f"去{ZH[B['label']]}旁边的{ZH[A['label']]}" if zh else
                 f"go to the {EN.get(A['label'], A['label'])} next to the {EN.get(B['label'], B['label'])}")
        tasks.append(dict(kind="relation", lang="zh" if zh else "en", instruction=instr, cls=A["label"],
                          anchor=B["label"], targets=valid))
    for i, t in enumerate(tasks):
        st = starts[int(rng.integers(len(starts)))]
        t.update(id=i, start=st, time_limit_s=150.0)
    json.dump(dict(scene=sid, reach_m=REACH, relation_m=RELATION_M, tasks=tasks, memory_gt=lms), open(a.out, "w"), indent=1)
    from collections import Counter
    print(sid, len(tasks), "tasks", Counter(t["kind"] for t in tasks), Counter(t["cls"] for t in tasks))


if __name__ == "__main__":
    main()
