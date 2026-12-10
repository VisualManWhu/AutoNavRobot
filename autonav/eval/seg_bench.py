#!/usr/bin/env python3
"""3D semantic mapping benchmark (plan step 3a): replay recorded RGB-D keyframes (autonav.ros.keyframe_recorder)
through a perception pipeline into a SemanticMap3D and score it against the scene GT (InteriorGS labels.json).

Reported: object-level precision / recall (@0.5 m, @1.0 m, box) and recall of *seen* GT objects (eval_memory), plus
per-detection precision vs. viewing distance (is the 3DGS close-range blur / far-range size the problem?).
Pipelines: "m2" = the M2 node (Grounding DINO tiny boxes + nearest-cluster depth back-projection + multi-view votes).
Further pipelines (stronger detectors, SAM2 masks, CLIP re-scoring, voxel fusion) plug in via PIPELINES.

    .venv/bin/python -m autonav.eval.seg_bench --kf outputs/pointnav/840873_M_memory/kf \
        --labels data/InteriorGS/0016_840873/labels.json --pipeline m2 --out outputs/seg_bench/840873_m2
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np

from autonav.eval.eval_memory import GT_MAP, evaluate, load_gt
from autonav.memory.semantic_map3d import SemanticMap3D

DIST_BINS = [(0.3, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 8.0)]


def load_kf(kf_dir, stride=1):
    idx = [json.loads(ln) for ln in open(os.path.join(kf_dir, "index.jsonl"))][::stride]
    for r in idx:
        rgb = cv2.imread(os.path.join(kf_dir, r["name"] + ".jpg"))[:, :, ::-1].copy()
        d = cv2.imread(os.path.join(kf_dir, r["name"] + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        d[d == 0] = np.nan
        yield r, rgb, d, np.array(r["T"]), np.array(r["K"])


class M2Pipeline:
    """the M2 perception node, offline."""

    def __init__(self, box_thr=0.35):
        from autonav.perception.detector import GroundingDinoDetector

        self.det = GroundingDinoDetector(box_thr=box_thr)

    def detect(self, rgb, depth, T, K):
        from autonav.perception.detector import backproject_box

        out = []
        for d in self.det(rgb):
            bp = backproject_box(depth, K, d["box"], T)
            if bp is None:
                continue
            ctr, ext, _, info = bp
            out.append(dict(cls=d["cls"], score=d["score"], box=d["box"], center=ctr, extent=ext, dist=info["cam_dist"],
                            front_frac=info["front_frac"]))
        return out


PIPELINES = {"m2": M2Pipeline}


def nearest_gt(det, gt, thr=1.0):
    best = None
    for g in gt:
        if g["cls"] != det["cls"]:
            continue
        dd = float(np.linalg.norm(np.asarray(det["center"])[:2] - np.asarray(g["center"])[:2]))
        if dd <= thr and (best is None or dd < best[0]):
            best = (dd, g)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kf", required=True, nargs="+", help="one or more kf directories (same scene)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pipeline", default="m2", choices=sorted(PIPELINES))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pipe = PIPELINES[a.pipeline]()
    mem = SemanticMap3D()
    gt = load_gt(a.labels)
    kf_log, dets_log, t_det = [], [], []
    K0 = None
    for kd in a.kf:
        for r, rgb, depth, T, K in load_kf(kd, a.stride):
            K0 = K
            t0 = time.monotonic()
            dets = pipe.detect(rgb, depth, T, K)
            t_det.append(time.monotonic() - t0)
            fwd = T[:3, 2]
            cam_pose = (T[0, 3], T[1, 3], T[2, 3], float(np.arctan2(fwd[1], fwd[0])))
            for d in dets:
                mem.add_detection(d["cls"], d["score"], d["center"], d["extent"], cam_pose, now=r["t"])
                m = nearest_gt(d, gt)
                dets_log.append(dict(cls=d["cls"], score=round(d["score"], 3), dist=round(d["dist"], 2),
                                     tp=m is not None, err=round(m[0], 3) if m else None))
            mem.end_frame(T, K, (rgb.shape[1], rgb.shape[0]), depth, now=r["t"])
            kf_log.append(dict(t=r["t"], T=T.tolist(),
                               depth_ds=np.nan_to_num(depth[::8, ::8], nan=-1).round(2).tolist()))
    mem.save(a.out + "_memory.json")
    json.dump(dict(K=K0.tolist() if K0 is not None else None, keyframes=kf_log), open(a.out + "_keyframes.json", "w"))
    rows, summary, preds, gtv = evaluate(a.out + "_memory.json", a.labels, a.out + "_keyframes.json")
    # per-detection precision vs. distance
    by = defaultdict(lambda: [0, 0])
    for d in dets_log:
        for lo, hi in DIST_BINS:
            if lo <= d["dist"] < hi:
                by[(lo, hi)][0] += 1
                by[(lo, hi)][1] += d["tp"]
    lines = [f"pipeline {a.pipeline}: {len(kf_log)} keyframes, {len(dets_log)} detections, "
             f"{np.mean(t_det) * 1000:.0f} ms/frame",
             f"memory (confirmed): P@1.0 {summary.get('prec@1.0')}, R@1.0 {summary.get('rec@1.0')}, "
             f"R_seen@1.0 {summary.get('rec_seen@1.0')}, P@box {summary.get('prec@box')}, "
             f"R_seen@box {summary.get('rec_seen@box')}",
             "per-detection precision (same class GT within 1 m) vs. viewing distance:"]
    for lo, hi in DIST_BINS:
        n, tp = by[(lo, hi)]
        lines.append(f"  {lo:.1f}-{hi:.1f} m: {tp}/{n} = {tp / n:.0%}" if n else f"  {lo:.1f}-{hi:.1f} m: -")
    lines.append(f"{'class':>16} {'pred':>4} {'gt':>3} {'seen':>4} | {'P@1.0':>6} {'R_seen':>6}")
    for r in rows:
        lines.append(f"{r['cls']:>16} {r['n_pred']:4d} {r['n_gt']:3d} {r['n_gt_seen']:4d} | "
                     f"{str(r.get('prec@1.0')):>6} {str(r.get('rec_seen@1.0')):>6}")
    txt = "\n".join(lines)
    print(txt)
    open(a.out + "_summary.txt", "w").write(txt + "\n")
    json.dump(dict(summary=summary, rows=rows, detections=dets_log), open(a.out + "_metrics.json", "w"))


if __name__ == "__main__":
    main()
