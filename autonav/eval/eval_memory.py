#!/usr/bin/env python3
"""Evaluate a SemanticMap3D memory against InteriorGS labels.json.

GT objects: labels.json boxes whose label maps to one of our classes; annotation frame -> world: xy -> -xy.
Matching: per class, Hungarian assignment on 3D center distance; a match counts if distance <= threshold
(0.5 m, 1.0 m), or for "box" if the predicted center lies inside the GT footprint grown by 0.25 m (fairer for
large objects such as beds and wardrobes, whose GT center is far from any visible surface).
Reports per-class precision / recall at 0.5 m and 1.0 m, plus "seen recall" (only GT objects that were actually
in view during the run: center inside a keyframe image, within 4 m, not occluded according to that keyframe's depth).

    .venv/bin/python -m autonav.eval.eval_memory --mem outputs/m2/840873/memory.json \
        --keyframes outputs/m2/840873/keyframes.json --labels data/InteriorGS/0016_840873/labels.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

GT_MAP = {
    "chair": {"chair", "armchair", "stool"},
    "table": {"dining table", "teatable", "side table", "desk", "bedside table", "table"},
    "sofa": {"multi person sofa", "sofa"},
    "bed": {"bed", "functional bed combination"},
    "cabinet": {"wardrobe", "cabinet", "wall cabinet", "tv cabinet", "basin cabinet", "storage cabinet", "cupboard",
                "dresser", "bookshelf"},
    "tv": {"tv"},
    "plant": {"plant", "flowerpot"},
    "lamp": {"table lamp", "floor lamp", "chandelier", "wall lamp", "ceiling lamp"},
    "toilet": {"toilet"},
    "refrigerator": {"refrigerator"},
    "washing_machine": {"washing_machine", "washing machine"},
}
LABEL_TO_CLASS = {l: c for c, ls in GT_MAP.items() for l in ls}


def load_gt(path):
    out = []
    for o in json.load(open(path)):
        cls = LABEL_TO_CLASS.get(o["label"].strip().lower())
        if cls is None or "bounding_box" not in o:
            continue
        b = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        lo, hi = b.min(0), b.max(0)
        c = (lo + hi) / 2
        out.append(dict(cls=cls, label=o["label"], center=np.array([-c[0], -c[1], c[2]]), extent=hi - lo,
                        id=o.get("ins_id")))
    return out


def seen_mask(gt, kf_path, max_range=4.0):
    kf = json.load(open(kf_path))
    K = np.array(kf["K"])
    seen = np.zeros(len(gt), bool)
    for f in kf["keyframes"]:
        T = np.array(f["T"])
        Tinv = np.linalg.inv(T)
        D = np.array(f["depth_ds"], float)  # every 8th pixel, -1 = invalid
        for i, g in enumerate(gt):
            if seen[i]:
                continue
            p = Tinv[:3, :3] @ g["center"] + Tinv[:3, 3]
            if not (0.3 < p[2] < max_range):
                continue
            u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
            if not (0 <= u < 640 and 0 <= v < 480):
                continue
            d = D[min(int(v) // 8, D.shape[0] - 1), min(int(u) // 8, D.shape[1] - 1)]
            margin = 0.3 + 0.5 * float(max(g["extent"][:2]))
            if d < 0 or d + margin >= p[2]:
                seen[i] = True
    return seen


def _box_dist(p, g, margin=0.25):
    """0 if the predicted center lies inside the GT box (grown by margin in x/y), else a large number."""
    d = np.abs(p["center"][:2] - g["center"][:2]) - (g["extent"][:2] / 2 + margin)
    return 0.0 if np.all(d <= 0) else 1e3


def match(preds, gts, thr):
    """thr = float: center distance (m); thr = "box": predicted center inside the GT footprint (+0.25 m)."""
    if not preds or not gts:
        return []
    if thr == "box":
        C = np.array([[_box_dist(p, g) + 1e-3 * np.linalg.norm(p["center"] - g["center"]) for g in gts] for p in preds])
        r, c = linear_sum_assignment(C)
        return [(i, j, float(np.linalg.norm(preds[i]["center"] - gts[j]["center"]))) for i, j in zip(r, c) if C[i, j] < 1.0]
    C = np.array([[np.linalg.norm(p["center"] - g["center"]) for g in gts] for p in preds])
    r, c = linear_sum_assignment(C)
    return [(i, j, C[i, j]) for i, j in zip(r, c) if C[i, j] <= thr]


def evaluate(mem_path, labels_path, kf_path=None, confirmed_only=True):
    mem = json.load(open(mem_path))
    preds = []
    for lm in mem["landmarks"]:
        if confirmed_only and lm["state"] != "CONFIRMED":
            continue
        votes = lm["class_votes"]
        preds.append(dict(cls=max(votes, key=votes.get), center=np.array(lm["center"]), id=lm["id"]))
    gt = load_gt(labels_path)
    seen = seen_mask(gt, kf_path) if kf_path else np.ones(len(gt), bool)
    for g, s in zip(gt, seen):
        g["seen"] = bool(s)
    classes = sorted(set(LABEL_TO_CLASS.values()))
    rows, tot = [], defaultdict(float)
    for cls in classes:
        P = [p for p in preds if p["cls"] == cls]
        G = [g for g in gt if g["cls"] == cls]
        Gs = [g for g in G if g["seen"]]
        if not P and not G:
            continue
        row = dict(cls=cls, n_pred=len(P), n_gt=len(G), n_gt_seen=len(Gs))
        for thr in (0.5, 1.0, "box"):
            m = match(P, G, thr)
            ms = match(P, Gs, thr)
            row[f"tp@{thr}"] = len(m)
            row[f"prec@{thr}"] = len(m) / len(P) if P else None
            row[f"rec@{thr}"] = len(m) / len(G) if G else None
            row[f"rec_seen@{thr}"] = len(ms) / len(Gs) if Gs else None
            row[f"err@{thr}"] = float(np.mean([e for _, _, e in m])) if m else None
            tot[f"tp@{thr}"] += len(m)
            tot[f"tp_seen@{thr}"] += len(ms)
        tot["n_pred"] += len(P)
        tot["n_gt"] += len(G)
        tot["n_gt_seen"] += len(Gs)
        rows.append(row)
    summary = {}
    for thr in (0.5, 1.0, "box"):
        summary[f"prec@{thr}"] = tot[f"tp@{thr}"] / tot["n_pred"] if tot["n_pred"] else None
        summary[f"rec@{thr}"] = tot[f"tp@{thr}"] / tot["n_gt"] if tot["n_gt"] else None
        summary[f"rec_seen@{thr}"] = tot[f"tp_seen@{thr}"] / tot["n_gt_seen"] if tot["n_gt_seen"] else None
    summary.update(n_pred=int(tot["n_pred"]), n_gt=int(tot["n_gt"]), n_gt_seen=int(tot["n_gt_seen"]))
    return rows, summary, preds, gt


def fmt(v, pct=True):
    if v is None:
        return "  -  "
    return f"{100 * v:4.0f}%" if pct else f"{v:4.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--keyframes", default=None)
    ap.add_argument("--out", default=None, help="write metrics json + top-down png with this prefix")
    a = ap.parse_args()
    rows, summary, preds, gt = evaluate(a.mem, a.labels, a.keyframes)
    hdr = f"{'class':>16} {'pred':>4} {'gt':>3} {'seen':>4}"
    for thr in (0.5, 1.0, "box"):
        hdr += f" | {'P@' + str(thr):>6} {'R':>5} {'Rseen':>5} {'err':>5}"
    print(hdr)
    for r in rows + [dict(cls="ALL", **summary)]:
        line = f"{r['cls']:>16} {r['n_pred']:4d} {r['n_gt']:3d} {r['n_gt_seen']:4d}"
        for thr in (0.5, 1.0, "box"):
            line += (f" | {fmt(r.get(f'prec@{thr}')):>6} {fmt(r.get(f'rec@{thr}'))} {fmt(r.get(f'rec_seen@{thr}'))} "
                     f"{fmt(r.get(f'err@{thr}'), False)}")
        print(line)
    if a.out:
        json.dump(dict(rows=rows, summary=summary), open(a.out + "_metrics.json", "w"), indent=1)
        plot_topdown(preds, gt, a.keyframes, a.out + "_topdown.png")


def plot_topdown(preds, gt, kf_path, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = plt.cm.tab10(np.linspace(0, 1, 11))
    cidx = {c: i for i, c in enumerate(sorted(GT_MAP))}
    fig, ax = plt.subplots(figsize=(9, 9))
    if kf_path:
        T = np.array([np.array(f["T"])[:2, 3] for f in json.load(open(kf_path))["keyframes"]])
        if len(T):
            ax.plot(T[:, 0], T[:, 1], "-", color="0.6", lw=1, label="camera path")
    for g in gt:
        c = cols[cidx[g["cls"]]]
        x, y = g["center"][:2]
        w, h = g["extent"][:2]
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec=c, lw=1.2, ls="-" if g["seen"] else ":"))
    for p in preds:
        ax.plot(*p["center"][:2], "o", color=cols[cidx[p["cls"]]], ms=7, mec="k")
        ax.annotate(p["cls"], p["center"][:2], fontsize=6, xytext=(3, 3), textcoords="offset points")
    for c, i in cidx.items():
        ax.plot([], [], "s", color=cols[i], label=c)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("GT boxes (solid = seen, dotted = never in view) vs memory (dots)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
