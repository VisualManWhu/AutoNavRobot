#!/usr/bin/env python3
"""Diagnosis: why are the simulation scores far below the iPhone ones (82-96 %)?

  iphone   - the iPhone-style score: every *labelled prediction* (fragments included) counts as correct when most of
             its points (>= 50 %) lie inside the GT boxes (+5 cm) of the same or a synonymous category (SYN), so a
             pillow inside a sofa box is judged by the pillow box; wrong class: >= 50 % inside one other GT box;
             no IoU, no recall. Reported per prediction, with the split correct / wrong class / not inside a GT box.
  gtmasks  - input ceiling: per keyframe, GT 2D instance masks from the dataset's instance boxes (each pixel's scene
             point -> the smallest non-structural GT box containing it, label -> vocabulary concept via REV), written
             in the SAM 3 cache format, so the same O3 fusion can run on them (scene keys <scene>g / <scene>hg).
  render   - 3DGS image quality and SAM 3 detection rate on sampled keyframes: Laplacian variance (sharpness) and, for
             GT objects of the evaluation classes visible with >= 300 px, the share covered (>= 30 %) by a SAM 3 mask
             of a synonymous concept.
  audit    - sample unmatched GT objects of a method for manual review (image + text line per object).

    .venv/bin/python -m autonav.objects.diag iphone --scenes 0016 0016h 0013 0013h --methods s2 o3
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict

import cv2
import numpy as np

from autonav.objects.eval_obj import assign_points, in_box, load_gt
from autonav.objects.scene import OUT, Scene

CAB = {"cabinet", "wardrobe", "wall cabinet", "basin cabinet", "tv cabinet", "storage cabinet", "cupboard", "dresser",
       "bookshelf", "storage rack", "cooking bench"}
TAB = {"dining table", "desk", "teatable", "side table", "bedside table", "table"}
SYN = {
    "cabinet": CAB, "wardrobe": CAB, "shelf": CAB, "bookshelf": CAB, "nightstand": {"bedside table", "side table"} | CAB,
    "table": TAB, "desk": TAB, "coffee table": TAB, "bench": TAB | {"stool"},
    "chair": {"chair", "stool"}, "armchair": {"chair", "multi person sofa"}, "stool": {"chair", "stool"},
    "sofa": {"multi person sofa"}, "bed": {"bed", "quilt", "blanket"}, "refrigerator": {"refrigerator"},
    "tv": {"tv"}, "monitor": {"tv", "notebook computer"}, "curtain": {"curtain"}, "mirror": {"mirror"},
    "floor lamp": {"floor lamp"},
    "lamp": {"table lamp", "floor lamp", "wall lamp", "chandelier", "ceiling lamp", "linear lamp", "decorative pendant"},
    "ceiling light": {"chandelier", "ceiling lamp", "downlights", "flat panel light", "linear lamp"},
    "air conditioner": {"wall-mounted air conditioner", "tuyere"}, "sink": {"basin cabinet", "pool", "faucet"},
    "cup": {"cup"}, "bottle": {"bottle", "wine", "jar", "toiletries"},
    "book": {"book", "book combination", "newspaper", "envelope"}, "laptop": {"notebook computer"},
    "keyboard": {"keyboard"}, "box": {"box", "storage basket"}, "basket": {"basket", "storage basket"},
    "potted plant": {"plant", "flowerpot", "flowers", "pot"}, "vase": {"vase", "flowers"},
    "pillow": {"pillow", "body pillow"}, "clock": {"clock"}, "picture frame": {"decorative painting", "photo"},
    "towel": {"towel"}, "bowl": {"bowl", "dish", "dining plate"}, "kettle": {"kitchenware", "pot"},
    "hanging clothes": {"clothes hanger"}, "shoes": {"shoe", "slippers"}, "pen": {"pen"}, "door": {"door"},
    "window": {"window"}, "trash can": set(), "fan": set(), "microwave": {"sterilizer"}, "speaker": set(),
}
# GT label -> one vocabulary concept (for the GT masks)
REV = {}
for c in ["chair", "sofa", "bed", "refrigerator", "tv", "curtain", "mirror", "floor lamp", "cup", "laptop", "keyboard",
          "clock", "towel", "pen", "pillow", "picture frame", "bowl", "bottle", "book", "potted plant", "vase", "basket",
          "box", "air conditioner", "hanging clothes", "shoes", "kettle", "table", "cabinet", "lamp", "ceiling light"]:
    for l in SYN[c]:
        REV.setdefault(l, c)
REV.update({"bedside table": "nightstand", "bookshelf": "bookshelf", "wardrobe": "wardrobe", "desk": "desk",
            "teatable": "coffee table", "stool": "stool", "storage rack": "shelf", "chandelier": "lamp"})


def pred_points(sc, d, o):
    p = os.path.join(d, "objects_points.npz")
    if not hasattr(pred_points, "_z") or pred_points._z[0] != p:
        pred_points._z = (p, np.load(p) if os.path.exists(p) else None)
    z = pred_points._z[1]
    if z is not None and str(o["id"]) in z.files:
        return z[str(o["id"])]
    return np.where(in_box(sc.points, np.array(o["lo"]), np.array(o["hi"])))[0]


def iphone(scenes, methods):
    rows = []
    for s in scenes:
        sc = Scene(s)
        gts = load_gt(sc.c["labels"])
        nonstruct = [g for g in gts if g["layer"] in ("L1", "L2", None)] + [g for g in gts if g["label"].lower() in ("door", "window", "curtain")]
        for m in methods:
            d = os.path.join(sc.c["out"], m)
            if not os.path.exists(os.path.join(d, "objects.json")):
                continue
            objs = json.load(open(os.path.join(d, "objects.json")))["objects"]
            cnt = Counter()
            per_c = defaultdict(Counter)
            for o in objs:
                c = o.get("label")
                if not c:
                    continue
                ids = pred_points(sc, d, o)
                if len(ids) == 0:
                    continue
                X = sc.points[ids]
                syn = SYN.get(c, {c})
                in_syn = np.zeros(len(X), bool)
                best_other = 0
                for g in nonstruct:
                    inb = in_box(X, g["lo"], g["hi"], 0.05)
                    if g["label"].strip().lower() in syn:
                        in_syn |= inb
                    else:
                        best_other = max(best_other, int(inb.sum()))
                # like a person looking at it: correct when it sits on an object of its (or a synonymous) category -
                # most of its points inside the union of such GT boxes; small things inside big boxes (a pillow on a
                # sofa) are judged by the small box
                if in_syn.mean() >= 0.5:
                    k = "correct"
                elif best_other >= 0.5 * len(ids):
                    k = "wrong_class"
                else:
                    k = "not_in_gt"
                cnt[k] += 1
                per_c[c][k] += 1
            n = sum(cnt.values())
            rows.append(dict(scene=s, method=m, n=n, **cnt, precision=cnt["correct"] / max(n, 1),
                             worst=sorted(((c, v["correct"], sum(v.values())) for c, v in per_c.items()), key=lambda t: t[1] - t[2])[:6]))
    L = ["| scene | method | labelled predictions | correct (iPhone-style) | wrong class | not inside a GT box | most frequent misses (concept: correct/total) |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['scene']} | {r['method']} | {r['n']} | {r['precision']:.0%} ({r.get('correct', 0)}) | {r.get('wrong_class', 0)} | "
                 f"{r.get('not_in_gt', 0)} | {', '.join(f'{c}: {a}/{b}' for c, a, b in r['worst'])} |")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "diag_iphone.md"), "w").write(txt + "\n")
    json.dump(rows, open(os.path.join(OUT, "diag_iphone.json"), "w"), indent=1)


def gtmasks(scene):
    sc = Scene(scene)
    gts = load_gt(sc.c["labels"])
    own = assign_points(sc.points, gts)
    concept = {i: REV.get(g["label"].strip().lower()) for i, g in enumerate(gts)}
    out = os.path.join(OUT, "gtmask", scene)
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(sc.c["sam3"], "vocab.json")))
    json.dump(meta, open(os.path.join(out, "vocab.json"), "w"))
    n_m = 0
    with open(os.path.join(out, "masks.jsonl"), "w") as f:
        for k, name in enumerate(sc.names):
            px = np.asarray(sc.pix[k])
            g = np.where(px >= 0, own[np.maximum(px, 0)], -1)
            lab = np.zeros(px.shape, np.uint8)
            masks = []
            for gi in np.unique(g[g >= 0]):
                c = concept.get(int(gi))
                if c is None or c not in sc.vocab:
                    continue
                mk = g == gi
                if mk.sum() < 20 or len(masks) >= 250:
                    continue
                masks.append(dict(id=len(masks) + 1, concepts={c: 1.0}, box=[0, 0, 0, 0], area=int(mk.sum()) * 4, gt=gts[gi]["gid"]))
                lab[mk] = len(masks)
            np.savez_compressed(os.path.join(out, name + ".npz"), labels=lab)
            f.write(json.dumps(dict(name=name, masks=masks)) + "\n")
            n_m += len(masks)
    print(f"{scene}: GT instance masks for {len(sc.names)} frames, {n_m} masks -> {out}")


def render_quality(scenes, n=20, seed=0):
    rows = []
    for s in scenes:
        sc = Scene(s)
        gts = load_gt(sc.c["labels"])
        own = assign_points(sc.points, gts)
        info = sc.masks()
        rng = random.Random(seed)
        fr = sorted(rng.sample(range(len(sc.names)), n))
        sharp, det, vis, tiles = [], 0, 0, []
        miss = Counter()
        for f in fr:
            img = sc.rgb_image(f)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            sharp.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            px = np.asarray(sc.pix[f])
            g = np.where(px >= 0, own[np.maximum(px, 0)], -1)
            lab = sc.label(f)
            ms = info.get(sc.names[f], {})
            for gi in np.unique(g[g >= 0]):
                gl = gts[gi]["label"].strip().lower()
                if gts[gi]["cls"] is None:
                    continue
                mk = g == gi
                if mk.sum() < 75:  # 300 px at full resolution
                    continue
                vis += 1
                ok = False
                for mid in np.unique(lab[mk]):
                    if mid == 0:
                        continue
                    cs = ms.get(int(mid), {}).get("concepts", {})
                    if any(gl in SYN.get(c, set()) for c in cs) and (lab[mk] == mid).mean() >= 0.3:
                        ok = True
                det += ok
                if not ok:
                    miss[gl] += 1
            if len(tiles) < 6:
                tiles.append(cv2.resize(img, (320, 240)))
        rows.append(dict(scene=s, sharp=float(np.median(sharp)), det=det / max(vis, 1), vis=vis, miss=miss.most_common(6)))
        grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0)
        os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)
        cv2.imwrite(os.path.join(OUT, "diag", f"render_{s}.jpg"), grid[:, :, ::-1])
    L = ["| data | median Laplacian variance (sharpness) | SAM 3 detection of visible eval-class GT (>= 300 px) | most missed |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['scene']} | {r['sharp']:.0f} | {r['det']:.0%} of {r['vis']} | {r['miss']} |")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "diag_render.md"), "w").write(txt + "\n")


def audit(scenes, method, n=30, seed=1):
    """sample seen L1/L2 GT not matched class-aware (IoU >= 0.25) by the method; one image per object: its best
    keyframe with the GT box (white) and the method's instances overlaid"""
    from autonav.objects.viz import best_frames, load_method, overlay
    from autonav.objects.viz_l2 import draw_box
    from autonav.semantic.eval3d import iou3d, to_class
    pool = []
    for s in scenes:
        r = json.load(open(os.path.join(OUT, s, method, "eval_obj.json")))
        for layer in ("L1", "L2"):
            for g in r[layer]["per_gt"]:
                if g["attr"] != "found":
                    pool.append((s, layer, g))
    rng = random.Random(seed)
    pick = rng.sample(pool, min(n, len(pool)))
    out = os.path.join(OUT, "diag", "audit")
    os.makedirs(out, exist_ok=True)
    lines = []
    cache = {}
    for k, (s, layer, g) in enumerate(pick):
        if s not in cache:
            sc = Scene(s)
            gts = load_gt(sc.c["labels"])
            cache[s] = (sc, gts, assign_points(sc.points, gts), load_method(sc, method),
                        json.load(open(os.path.join(sc.c["out"], method, "objects.json")))["objects"])
        sc, gts, own, (objs, owner), O = cache[s]
        gi = [i for i, x in enumerate(gts) if x["gid"] == g["gid"]][0]
        G = gts[gi]
        fr = best_frames(sc, np.where(own == gi)[0], 1) if g["npts"] > 0 else [0]
        f = fr[0]
        img = sc.rgb_image(f).copy()
        C = np.array([[x, y, z] for x in (G["lo"][0], G["hi"][0]) for y in (G["lo"][1], G["hi"][1]) for z in (G["lo"][2], G["hi"][2])])
        draw_box(img, sc, f, C, (255, 255, 255), 2)
        ov = overlay(sc, f, owner, objs, method)
        best = max(O, key=lambda o: iou3d(np.array(o["lo"]), np.array(o["hi"]), G["lo"], G["hi"]))
        bi = iou3d(np.array(best["lo"]), np.array(best["hi"]), G["lo"], G["hi"])
        same_cls_pred = [o for o in O if to_class(o.get("label")) and to_class(o.get("label")) == G["cls"]]
        txt = (f"{k:02d} {s} {layer} gt{g['gid']} '{G['label']}' size {np.round(G['hi'] - G['lo'], 2).tolist()} obs_pts {g['npts']} "
               f"attr {g['attr']} | best pred IoU {bi:.2f} '{best.get('label')}' | covers {g['covers'][:3]} | same-class preds {len(same_cls_pred)}")
        lines.append(txt)
        im = np.concatenate([cv2.resize(img, (640, 480)), ov], 1)
        cv2.putText(im, txt[:120], (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.imwrite(os.path.join(out, f"{k:02d}_{s}_gt{g['gid']}.jpg"), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    open(os.path.join(out, "list.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["iphone", "gtmasks", "render", "audit"])
    ap.add_argument("--scenes", nargs="+", default=["0016", "0016h", "0013", "0013h"])
    ap.add_argument("--methods", nargs="+", default=["s2", "o3"])
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "iphone":
        iphone(a.scenes, a.methods)
    elif a.cmd == "gtmasks":
        for s in a.scenes:
            gtmasks(s)
    elif a.cmd == "render":
        render_quality(a.scenes, n=a.n)
    else:
        audit(a.scenes, a.methods[0], n=a.n)
