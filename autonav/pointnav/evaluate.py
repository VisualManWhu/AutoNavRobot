#!/usr/bin/env python3
"""Evaluate a point-goal navigation run: metrics per distance bin, failure reasons, trajectory plots, and
time-synchronised clips  [follow cam | head RGB | top-down map]  for one success and one failure.

    .venv/bin/python -m autonav.pointnav.evaluate --scene 840873 --igs data/InteriorGS/0016_840873
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from autonav.eval.eval_memory import load_gt

CAM_DT = 0.06  # bridge: one video frame every cam_every(3) * 0.02 s of sim time


class MapView:
    def __init__(self, igs):
        self.meta = json.load(open(f"{igs}/occupancy.json"))
        occ = np.array(Image.open(f"{igs}/occupancy.png"))
        self.s, self.mn, self.mx = self.meta["scale"], self.meta["min"], self.meta["max"]
        self.H, self.W = occ.shape
        img = np.full((self.H, self.W, 3), 200, np.uint8)
        img[occ == 255] = (255, 255, 255)
        img[occ == 0] = (60, 60, 60)
        self.base = img

    def px(self, x, y):  # world -> occupancy pixel (col, row)
        c = (x + self.mx[0]) / self.s - 0.5
        r = (-y - self.mn[1]) / self.s - 0.5
        return c, r


def classify(run, gt, mv):
    if run["result"] == "success":
        return "success"
    tr = np.array([[p[1], p[2]] for p in run["traj"]]) if run["traj"] else np.zeros((0, 2))
    g = np.array(run["goal"])
    if len(tr) == 0:
        return "no motion data"
    if run["falls"] > 0 and len(tr) > 20 and np.linalg.norm(tr[-1] - tr[-20]) < 0.3:
        why = "fell (and stayed stuck after the recovery stand)"
    elif not run["plans"]:
        return "planner failure (no global plan)"
    else:
        last = tr[-min(len(tr), 300):]  # last ~30 s
        moved = np.linalg.norm(last.max(0) - last.min(0))
        why = "stuck" if moved < 0.6 else "timeout (slow / oscillating progress)"
    # what is it next to?
    p = tr[-1]
    near = [(math.hypot(o["center"][0] - p[0], o["center"][1] - p[1]) - 0.5 * max(o["extent"][:2]), o["label"])
            for o in gt]
    near = sorted(x for x in near if x[0] < 0.6)
    c, r = mv.px(*p)
    wall = False
    rr, cc = int(round(r)), int(round(c))
    patch = mv.base[max(0, rr - 8):rr + 9, max(0, cc - 8):cc + 9]
    wall = (patch[..., 0] == 60).any()
    what = near[0][1] if near else ("wall/door" if wall else "open floor?")
    return f"{why} near {what} ({np.linalg.norm(p - g):.1f} m from goal)"


def plot_episode(mv, run, path):
    img = cv2.resize(mv.base, (mv.W * 3, mv.H * 3), interpolation=cv2.INTER_NEAREST)
    S = 3
    pts = [mv.px(p[1], p[2]) for p in run["traj"]]
    col = (60, 170, 60) if run["result"] == "success" else (40, 40, 220)
    for a, b in zip(pts, pts[1:]):
        cv2.line(img, (int(a[0] * S), int(a[1] * S)), (int(b[0] * S), int(b[1] * S)), col, 2)
    sx, sy = mv.px(*run["start"][:2])
    gx, gy = mv.px(*run["goal"])
    cv2.circle(img, (int(sx * S), int(sy * S)), 7, (200, 120, 0), -1)
    cv2.drawMarker(img, (int(gx * S), int(gy * S)), (0, 0, 255) if run["result"] != "success" else (0, 140, 0),
                   cv2.MARKER_STAR, 22, 2)
    cv2.putText(img, f"ep {run['id']} {run['bin']} m: {run['result']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 2)
    cv2.imwrite(path, img)
    return img


def map_panel(mv, run, t, size=(640, 480)):
    W, H = size
    S = min(W / mv.W, (H - 70) / mv.H)
    img = np.full((H, W, 3), 255, np.uint8)
    base = cv2.resize(mv.base, (int(mv.W * S), int(mv.H * S)), interpolation=cv2.INTER_NEAREST)
    oy = 70
    img[oy:oy + base.shape[0], :base.shape[1]] = base

    def P(x, y):
        c, r = mv.px(x, y)
        return int(c * S), int(r * S) + oy

    plans = [p for p in run["plans"] if p["t"] <= t]
    if plans:
        pl = [P(*q) for q in plans[-1]["pts"]]
        for a, b in zip(pl, pl[1:]):
            cv2.line(img, a, b, (255, 140, 0), 2)
    dv = [e for e in run.get("doors", []) if e["t"] <= t]
    if dv:  # perceived passage: jambs (magenta), midline / direction (purple), phase
        e = dv[-1]
        d = e["door"]
        j0, j1 = P(*d["jambs"][0]), P(*d["jambs"][1])
        cv2.line(img, j0, j1, (200, 0, 200), 3)
        cv2.circle(img, j0, 4, (200, 0, 200), -1)
        cv2.circle(img, j1, 4, (200, 0, 200), -1)
        c, n, L = np.array(d["center"]), np.array(d["n"]), max(d.get("length", 0.0), 0.1)
        cv2.arrowedLine(img, P(*(c - n * (L / 2 + 0.6))), P(*(c + n * (L / 2 + 0.45))), (150, 0, 120), 1, tipLength=0.15)
        cv2.putText(img, f"passage {e['phase']}  w={d['width']:.2f} m", (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (150, 0, 120), 1, cv2.LINE_AA)
    tr = [p for p in run["traj"] if p[0] <= t]
    for a, b in zip(tr, tr[1:]):
        cv2.line(img, P(a[1], a[2]), P(b[1], b[2]), (40, 160, 40), 2)
    cv2.circle(img, P(*run["start"][:2]), 6, (200, 120, 0), -1)
    cv2.drawMarker(img, P(*run["goal"]), (0, 0, 230), cv2.MARKER_STAR, 20, 2)
    state = "navigating"
    for s in run["states"]:
        if s["t"] <= t:
            state = s["s"]
    if tr:
        x, y, yaw = tr[-1][1], tr[-1][2], tr[-1][3]
        p0 = P(x, y)
        p1 = P(x + 0.5 * math.cos(yaw), y + 0.5 * math.sin(yaw))
        cv2.arrowedLine(img, p0, p1, (0, 0, 0), 2, tipLength=0.4)
        dist = math.hypot(x - run["goal"][0], y - run["goal"][1])
    else:
        dist = float("nan")
    el = t - run["t_start"]
    if t >= run["t_end"]:
        state = run["result"]
    cv2.putText(img, f"episode {run['id']}  ({run['bin']} m, L={run['shortest_m']} m)", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"t={el:5.1f}s  to goal {dist:4.2f} m  state: {state}", (8, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 180) if state in ("recovering", "timeout") else (0, 0, 0), 1, cv2.LINE_AA)
    return img


def _writer(path):  # H.264 so the clips play in browsers / on phones
    import imageio.v2 as imageio
    return imageio.get_writer(path, fps=round(1 / CAM_DT), codec="libx264", quality=7, macro_block_size=8,
                              ffmpeg_params=["-pix_fmt", "yuv420p"])


def draw_jambs_rgb(rgb, run, t, cam=(0.32, 0.0, 0.34), f=320.0):
    """project the perceived jambs (vertical posts 0-1 m) into the head camera (pose from the trajectory, no pitch)."""
    dv = [e for e in run.get("doors", []) if e["t"] <= t]
    tr = [p for p in run["traj"] if p[0] <= t]
    if not dv or not tr or t - dv[-1]["t"] > 30:
        return
    _, x, y, yaw = tr[-1]
    cx, cy = x + cam[0] * math.cos(yaw), y + cam[0] * math.sin(yaw)
    for j in dv[-1]["door"]["jambs"]:
        dx, dy = j[0] - cx, j[1] - cy
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if fwd < 0.2:
            continue
        u = int(320 - f * left / fwd)
        v0, v1 = int(240 + f * (cam[2] - 0.0) / fwd), int(240 + f * (cam[2] - 1.0) / fwd)
        if -50 < u < 690:
            cv2.line(rgb, (u, max(v1, 0)), (u, min(v0, 479)), (200, 0, 200), 3)


def make_clip(video, mv, run, out_path, speed=2):
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        return False
    i0 = max(0, int(run["t_start"] / CAM_DT) - 1)
    i1 = min(n - 1, int((run["t_end"] + 2.0) / CAM_DT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    wr = None
    for i in range(i0, i1 + 1):
        ok, f = cap.read()
        if not ok:
            break
        if (i - i0) % speed:
            continue
        t = (i + 1) * CAM_DT
        rgb, follow = f[:, :640].copy(), f[:, 1280:1920]
        draw_jambs_rgb(rgb, run, t)
        panel = map_panel(mv, run, t)
        frame = np.concatenate([follow, rgb, panel], axis=1)
        if wr is None:
            wr = _writer(out_path)
        wr.append_data(frame[:, :, ::-1])
    if wr is not None:
        wr.close()
    return wr is not None


def make_full_video(video, mv, runs, out_path, speed=2):
    """whole benchmark run: every frame [follow cam | head RGB | nav map of the episode active at that time]."""
    cap = cv2.VideoCapture(video)
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= 0:
        return False
    runs = sorted(runs, key=lambda r: r["t_start"])
    wr, i, k = None, -1, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % speed:
            continue
        t = (i + 1) * CAM_DT
        while k + 1 < len(runs) and t >= runs[k + 1]["t_start"] - 3.0:  # next episode starts (incl. reset)
            k += 1
        if t < runs[0]["t_start"] - 3.0 or t > runs[-1]["t_end"] + 3.0:
            continue
        rgb = f[:, :640].copy()
        draw_jambs_rgb(rgb, runs[k], t)
        frame = np.concatenate([f[:, 1280:1920], rgb, map_panel(mv, runs[k], t)], axis=1)
        if wr is None:
            wr = _writer(out_path)
        wr.append_data(frame[:, :, ::-1])
    if wr is not None:
        wr.close()
    return wr is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--igs", required=True)
    ap.add_argument("--clips", type=int, default=1, help="clips per outcome (success / failure)")
    a = ap.parse_args()
    out = f"outputs/pointnav/{a.scene}"
    runs = json.load(open(f"{out}/runs.json"))
    gt = load_gt(f"{a.igs}/labels.json")
    # all labelled objects count as "things the robot can get stuck on"
    gt_all = []
    for o in json.load(open(f"{a.igs}/labels.json")):
        if "bounding_box" not in o or o["label"].lower() in ("wall", "floor", "ceiling", "downlights", "window", "chandelier", "ceiling lamp"):
            continue
        b = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        if b[:, 2].min() > 0.5:
            continue
        c = (b.min(0) + b.max(0)) / 2
        gt_all.append(dict(label=o["label"], center=[-c[0], -c[1]], extent=b.max(0) - b.min(0)))
    mv = MapView(a.igs)
    os.makedirs(f"{out}/plots", exist_ok=True)
    os.makedirs(f"{out}/clips", exist_ok=True)
    os.makedirs("docs/pointnav", exist_ok=True)
    rows, tiles = [], []
    for r in runs:
        succ = r["result"] == "success"
        L, p = r["shortest_m"], max(r["path_m"], 1e-6)
        r["spl"] = (L / max(p, L)) if succ else 0.0
        r["reason"] = classify(r, gt_all, mv)
        # time to first come within 0.3 m of the goal (Nav2's own goal checker may keep fine-positioning longer)
        gx, gy = r["goal"]
        hit = [p[0] for p in r["traj"] if math.hypot(p[1] - gx, p[2] - gy) <= 0.3]
        r["time_reach_s"] = round(hit[0] - r["t_start"], 1) if (succ and hit) else None
        tiles.append(plot_episode(mv, r, f"{out}/plots/ep_{r['id']:02d}.png"))
        rows.append(r)
    by = defaultdict(list)
    for r in rows:
        by[r["bin"]].append(r)
    lines = [f"scene {a.scene}: {len(rows)} episodes",
             f"{'bin':>6} {'n':>3} {'success':>8} {'SPL':>5} {'time(s, succ)':>13} {'falls':>5} {'recov':>5}"]
    order = sorted(by, key=lambda b: float(b.strip(">").split("-")[0]))
    for b in order + ["all"]:
        R = rows if b == "all" else by[b]
        S = [r for r in R if r["result"] == "success"]
        lines.append(f"{b:>6} {len(R):3d} {len(S):3d}/{len(R):<3d}  {np.mean([r['spl'] for r in R]):5.2f} "
                     f"{(np.mean([r['time_reach_s'] or r['time_s'] for r in S]) if S else float('nan')):13.1f} "
                     f"{sum(r['falls'] for r in R):5d} {sum(r['recoveries'] for r in R):5d}")
    lines.append("failures:")
    for r in rows:
        if r["result"] != "success":
            lines.append(f"  ep {r['id']:2d} ({r['bin']} m): {r['reason']}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{out}/summary.txt", "w").write(txt + "\n")
    open(f"docs/pointnav/{a.scene}_summary.txt", "w").write(txt + "\n")
    json.dump(rows, open(f"{out}/runs_scored.json", "w"))
    # contact sheet of all trajectories
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    cols = 7
    sheet = np.full((h * math.ceil(len(tiles) / cols), w * cols, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        sheet[(i // cols) * h:(i // cols) * h + t.shape[0], (i % cols) * w:(i % cols) * w + t.shape[1]] = t
    sc = min(1.0, 2400 / sheet.shape[1])
    cv2.imwrite(f"docs/pointnav/{a.scene}_trajectories.png", cv2.resize(sheet, None, fx=sc, fy=sc))
    # clips: the longest success and the most typical failure (stuck preferred)
    video = f"{out}/sim_view.mp4"
    succ = sorted([r for r in rows if r["result"] == "success"], key=lambda r: -r["shortest_m"])[:a.clips]
    fail = sorted([r for r in rows if r["result"] != "success"], key=lambda r: ("stuck" not in r["reason"], -r["shortest_m"]))[:a.clips]
    for tag, R in (("success", succ), ("failure", fail)):
        for r in R:
            path = f"{out}/clips/{tag}_ep{r['id']:02d}.mp4"
            if make_clip(video, mv, r, path):
                print("clip:", path)
    if make_full_video(video, mv, rows, f"{out}/clips/all_episodes_2x.mp4"):
        print("full video:", f"{out}/clips/all_episodes_2x.mp4")


if __name__ == "__main__":
    main()
