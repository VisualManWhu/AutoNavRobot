#!/usr/bin/env python3
"""Replay cached per-frame detections (seg_bench <out>_metrics.json) through SemanticMap3D with different fusion
settings - no detector needed. Reports P / R_seen @1 m per setting.
    .venv/bin/python -m autonav.eval.fusion_sweep --bench outputs/seg_bench/840873_gdb_sam_split_v3 \
        --kf outputs/pointnav/840873_X_exactcol/kf --labels data/InteriorGS/0016_840873/labels.json"""
import argparse
import itertools
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from autonav.eval.eval_memory import evaluate
from autonav.memory.semantic_map3d import FusionConfig, SemanticMap3D


def run(dets_by_frame, idx, kf, cfg, out):
    mem = SemanticMap3D(cfg)
    for r in idx:
        for d in dets_by_frame.get(r["name"], []):
            mem.add_detection(d["cls"], d["score"], np.array(d["center"]), np.array(d["extent"]), tuple(d["cam_pose"]),
                              now=d["t"])
        D = cv2.imread(os.path.join(kf, r["name"] + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        D[D == 0] = np.nan
        mem.end_frame(np.array(r["T"]), np.array(r["K"]), (D.shape[1], D.shape[0]), D, now=r["t"])
    mem.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--kf", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    dets = json.load(open(a.bench + "_metrics.json"))["detections"]
    by = defaultdict(list)
    for d in dets:
        by[d["frame"]].append(d)
    idx = [json.loads(ln) for ln in open(os.path.join(a.kf, "index.jsonl"))]
    kfj = a.bench + "_keyframes.json"
    grid = dict(confirm_min_obs=[2, 3], confirm_min_viewpoints=[1, 2], miss_prune=[6, 20], miss_demote=[6, 1000],
                tentative_stale_sec=[60.0, 1e9])
    rows = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        out = f"/tmp/fusion_sweep_{os.getpid()}.json"
        run(by, idx, a.kf, FusionConfig(**kw), out)
        _, s, _, _ = evaluate(out, a.labels, kfj)
        rows.append((kw, s["prec@1.0"], s["rec_seen@1.0"], s["n_pred"]))
        print(kw, f"P {s['prec@1.0']:.2f} R_seen {s['rec_seen@1.0']:.2f} n {s['n_pred']}", flush=True)
    best = max(rows, key=lambda r: (min(r[1] / 0.85, r[2] / 0.70)))
    print("best (balanced vs targets):", best)


if __name__ == "__main__":
    main()
