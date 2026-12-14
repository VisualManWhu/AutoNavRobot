#!/usr/bin/env python3
"""O2: O1 large objects (L1, debiased VLM) + L2 hypotheses with multi-view free-space falsification + L1 shape
completion blocked by the accepted L2 hypotheses.

  1. L1 from an O1 run with --vlm_debias (outputs/objects/<scene>/o1d).
  2. L2 (autonav.objects.l2) on the masks of medium / small concepts, outside structure and L1 objects.
  3. L1 points inside accepted L2 boxes go to the L2 object (unless that would take half of the L1 object).
     L1 shape completion along the fused geometry (o1.complete_shape, geodesic <= 0.5 m) where the accepted L2 boxes
     (+5 cm) and the remaining view-consensus fragments are barriers - chairs standing against a table are inside a
     chair hypothesis and cannot be grown into; points above the object's top surface (things standing on it) are
     never added (support relation). The added points are observed surface, so they satisfy the free-space
     test by construction; the family size prior still bounds the completed box.
  4. output: L1 objects + accepted L2 hypotheses (box = the oriented box's axis-aligned hull, points = non-structure
     scene points inside it), objects.json / objects_points.npz for eval_obj, hypotheses.json with every hypothesis
     (seed frame / mask and score, support, status, LLR, refit, competition).
Falsification precision (evaluation only, uses GT): a hypothesis is "wrong" if its centre lies in no non-structural
GT box (+0.1 m); reported for rejected and accepted hypotheses.

    .venv/bin/python -m autonav.objects.o2 --scene 0016 [--random_seeds] [--no_grow]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np

from autonav.objects.eval_obj import L1_CLASSES, L2_CLASSES, load_gt
from autonav.objects.l2 import L2, aabb, inside_shape, shape_aabb
from autonav.objects.maskclust import components, label_object
from autonav.objects.o1 import GROW, complete_shape
from autonav.objects.scene import Scene
from autonav.semantic.eval3d import to_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--l1", default="o1d", help="O1 run providing the L1 objects")
    ap.add_argument("--out", default="")
    ap.add_argument("--random_seeds", action="store_true", help="seed ablation: random order instead of scored")
    ap.add_argument("--no_grow", action="store_true")
    ap.add_argument("--depth_layer", action="store_true", help="seed masks keep only their front depth layer")
    ap.add_argument("--hull", action="store_true", help="O4: item-level hypotheses take the observed convex hull as shape")
    ap.add_argument("--split", action="store_true", help="O4: split hypotheses holding several stable separate masks")
    ap.add_argument("--hanging", action="store_true", help="O4: lamps / ceiling lights hanging from one ceiling area -> one")
    a = ap.parse_args()
    sc = Scene(a.scene)
    out = a.out or os.path.join(sc.c["out"], "o2" + ("_rand" if a.random_seeds else ""))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")

    st = np.load(os.path.join(sc.c["out"], "l0", "structure.npz"))
    lab, N = st["label"], st["normals"]
    keep = lab == 0
    d1 = os.path.join(sc.c["out"], a.l1)
    J1 = json.load(open(os.path.join(d1, "objects.json")))
    z1 = np.load(os.path.join(d1, "objects_points.npz"))
    L1o = [dict(o, pts=z1[str(o["id"])]) for o in J1["objects"] if o.get("layer") == "L1"]
    other = [z1[str(o["id"])] for o in J1["objects"] if o.get("layer") != "L1"]
    l1_pts = np.unique(np.concatenate([o["pts"] for o in L1o])) if L1o else np.zeros(0, np.int64)
    log(f"L1 from {a.l1}: {len(L1o)} objects, {len(l1_pts)} points")
    info = sc.masks()
    l2 = L2(sc, keep, l1_pts, lab, N, info, log, random_order=a.random_seeds, hull_shapes=a.hull,
            mask_split=a.split, hanging=a.hanging, depth_layer=a.depth_layer)
    acc, hyps = l2.run()
    # L2 objects: points inside the oriented box
    P = sc.points
    inl1 = np.zeros(len(P), bool)
    inl1[l1_pts] = True
    block = np.zeros(len(P), bool)
    objs = []
    for h in acc:
        ins = inside_shape(h, P, 0.02)
        block |= inside_shape(h, P, 0.05)
        cand = np.where(ins & keep & ~inl1)[0]
        # the object's points: the parts of the box contents connected (3 cm) to what the hypothesis observed - not
        # the neighbours a completed box reaches into (several items on one table top)
        pts = np.concatenate([c_ for c_ in components(P, cand, 0.03) if np.isin(c_, h["obs"]).any()] or [np.zeros(0, np.int64)])
        lo, hi = shape_aabb(h)
        objs.append(dict(layer="L2", label=h["concept"], lo=lo, hi=hi, pts=pts, seed=h["seed"], support=h["support"],
                         llr=h["llr"], parts=h.get("parts", []), refit=bool(h.get("refit", False)),
                         shape="hull" if h.get("hull") is not None else "box", split=bool(h.get("split", False)),
                         hanging_group=bool(h.get("hanging_group", False)),
                         obb=dict(c=np.round(h["c"], 3).tolist(), yaw=float(np.arctan2(h["R"][1, 0], h["R"][0, 0])),
                                  e=np.round(h["e"], 3).tolist())))
    # L1 vs L2: the volume of an accepted L2 hypothesis is claimed by it - L1 points inside it are given up (a chair
    # seat that view consensus had merged into the dining table)
    inbox = np.zeros(len(P), bool)
    for h in acc:
        inbox |= inside_shape(h, P, 0.02)
    carved = 0
    for o in L1o:
        k = ~inbox[o["pts"]]
        if k.sum() >= 0.5 * len(o["pts"]):  # never let small boxes eat most of a large object
            carved += int((~k).sum())
            o["pts"] = o["pts"][k]
    log(f"L1 points given up to L2 boxes: {carved}")
    # L1 completion blocked by L2 boxes and remaining fragments
    l1objs = [dict(layer="L1", fam=o.get("fam") or "cab", pts=o["pts"], src=o) for o in L1o]
    if not a.no_grow and l1objs:
        claimed = np.unique(np.concatenate([l1_pts] + other + [np.where(block)[0]]))
        n = complete_shape(sc, keep, l1objs, claimed, GROW, normals=N)
        log(f"L1 shape completion (blocked by {len(acc)} L2 boxes): {n} points added")
    keys = [tuple(k) for k in []]
    for o in l1objs:
        X = P[o["pts"]]
        lo, hi = np.percentile(X, 2, 0), np.percentile(X, 98, 0)
        src = o["src"]
        objs.insert(0, dict(layer="L1", label=src["label"], lo=lo, hi=hi, pts=o["pts"], votes=src.get("votes"),
                            grown=int(o.get("grown", 0)), why=src.get("why")))
    js, pz = [], {}
    for k, o in enumerate(objs):
        d = {kk: v for kk, v in o.items() if kk not in ("pts", "lo", "hi")}
        d.update(id=k, lo=np.round(o["lo"], 3).tolist(), hi=np.round(o["hi"], 3).tolist(),
                 center=np.round((np.asarray(o["lo"]) + np.asarray(o["hi"])) / 2, 3).tolist(), n_pts=int(len(o["pts"])))
        js.append(d)
        pz[str(k)] = o["pts"]
    # falsification precision (GT used for evaluation only)
    gts = [g for g in load_gt(sc.c["labels"]) if g["layer"] in ("L1", "L2")] if sc.c["labels"] else []  # iPhone: no GT

    def gt_of(h):
        """smallest GT box (+0.1 m) containing the hypothesis centre, or -1"""
        c, best, bv = h["c"], -1, np.inf
        for i, g in enumerate(gts):
            if np.all(c >= g["lo"] - 0.1) and np.all(c <= g["hi"] + 0.1):
                v = float(np.prod(g["hi"] - g["lo"]))
                if v < bv:
                    best, bv = i, v
        return best

    def real(h, same_class=False):
        i = gt_of(h)
        if i < 0:
            return False
        return not same_class or (to_class(h["concept"]) is not None and to_class(h["concept"]) == gts[i]["cls"])

    stats = Counter(h["status"] for h in hyps)
    rej = [h for h in hyps if h["status"] == "rejected"]
    acc_all = [h for h in hyps if h["status"] in ("accepted", "part")]
    fp = dict(rejected=len(rej), rejected_wrong=sum(not real(h) for h in rej),
              accepted=len(acc), accepted_real=sum(real(h) for h in acc),
              accepted_real_class=sum(real(h, True) for h in acc if to_class(h["concept"])),
              accepted_evalclass=sum(1 for h in acc if to_class(h["concept"])),
              insufficient=stats.get("insufficient", 0), parts=stats.get("part", 0))
    # rejected hypotheses about a real object: was the object still found by another (accepted) hypothesis?
    acc_gt = {gt_of(h) for h in acc} - {-1}
    rej_gt = {gt_of(h) for h in rej} - {-1}
    fp.update(rejected_real_gt=len(rej_gt), lost_gt=len(rej_gt - acc_gt),
              lost=sorted(f"{gts[i]['label']}#{gts[i]['gid']}" for i in rej_gt - acc_gt))
    log(f"falsification: {fp['rejected_wrong']}/{fp['rejected']} rejected hypotheses are wrong (centre in no GT box); "
        f"accepted: {fp['accepted_real']}/{fp['accepted']} centre in a GT box, "
        f"{fp['accepted_real_class']}/{fp['accepted_evalclass']} in a same-class GT box; rejected hypotheses touch "
        f"{fp['rejected_real_gt']} real GT objects, {fp['lost_gt']} of them found by no accepted hypothesis")
    json.dump(dict(objects=js, stats=dict(hyp_status=dict(stats), falsification=fp, random_seeds=a.random_seeds)),
              open(os.path.join(out, "objects.json"), "w"), indent=0, default=float)
    np.savez_compressed(os.path.join(out, "objects_points.npz"), **pz)
    H = []
    for h in hyps:
        H.append({k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for k, v in h.items() if not k.startswith("_") and k not in ("part_of", "obs", "hull")}
                 | dict(real=real(h)))
    json.dump(H, open(os.path.join(out, "hypotheses.json"), "w"), indent=0, default=float)
    log(f"{len(js)} objects ({len(l1objs)} L1, {len(acc)} L2) -> {out}; L2 labels {Counter(h['concept'] for h in acc).most_common(12)}")


if __name__ == "__main__":
    main()
