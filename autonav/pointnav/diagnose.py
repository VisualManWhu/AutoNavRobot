#!/usr/bin/env python3
"""Doorway diagnostics for a PointNav run: where does the dog get stuck, and why?

For every watchdog recovery ("no progress for 10 s") and every failed episode's final pose:
  * the nearest labelled door (within 1.2 m) and its clear width (GT map + collision-mesh obstacles in the robot's
    height band) and whether mesh geometry missing from occupancy.png (e.g. an open door leaf) narrows it;
  * lateral offset of the dog from the latest Nav2 global plan and from the door midline, heading error w.r.t. the
    door's passage direction;
  * which layer stopped it: robot fell (bridge log), collision_monitor StopZone (nav2 log), physical contact
    (footprint within ~3 cm of mesh geometry), else slow / oscillating.

    .venv/bin/python -m autonav.pointnav.diagnose --run outputs/pointnav/840873 --igs data/InteriorGS/0016_840873
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

FOOT = (0.34, 0.19)  # half length / half width of the Nav2 footprint


def wall_to_sim(run_dir, runs):
    """linear map wall-clock log stamps -> sim time, from the runner's per-episode result lines."""
    W, S = [], []
    by = {r["id"]: r for r in runs}
    for ln in open(f"{run_dir}/runner.log"):
        m = re.search(r"\[(\d+\.\d+)\].*episode (\d+) \(", ln)
        if m and int(m.group(2)) in by:
            W.append(float(m.group(1)))
            S.append(by[int(m.group(2))]["t_end"])
    a, b = np.polyfit(W, S, 1)
    return lambda w: a * w + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--igs", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sid = a.igs.rstrip("/").split("_")[-1]
    runs = json.load(open(f"{a.run}/runs.json"))
    meta = json.load(open(f"{a.igs}/occupancy.json"))
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    occ = np.array(Image.open(f"{a.igs}/occupancy.png"))
    gmap = np.array(Image.open(f"data/pointnav/{sid}/map.pgm"))
    om = np.load(f"data/pointnav/{sid}/obstacle_mask.npy")
    H, W = occ.shape
    # physical geometry = collision mesh in the robot's height band (occupancy.png can be more conservative)
    edt = distance_transform_edt(~om) * s  # metres to the nearest mesh obstacle cell (centre)

    def px(x, y):
        return int((-y - mn[1]) / s - 0.5), int((x + mx[0]) / s - 0.5)

    def free_at(mask, x, y):
        r, c = px(x, y)
        return 0 <= r < H and 0 <= c < W and not mask[r, c]

    # doors
    doors = []
    for o in json.load(open(f"{a.igs}/labels.json")):
        if o["label"].lower() != "door" or "bounding_box" not in o:
            continue
        b = np.array([[p["x"], p["y"]] for p in o["bounding_box"]])
        lo, hi = -b.max(0), -b.min(0)  # world = -annotation
        c = (lo + hi) / 2
        ext = hi - lo
        u = np.array([1.0, 0.0]) if ext[0] >= ext[1] else np.array([0.0, 1.0])  # door axis (across the opening)
        n = np.array([-u[1], u[0]])  # passage direction
        doors.append(dict(id=o["ins_id"], c=c, u=u, n=n, leaf=float(max(ext))))

    def clear_width(d, mask):
        best = 1e9
        for off in np.arange(-0.25, 0.26, 0.05):
            base = d["c"] + off * d["n"]
            w = 0.0
            for sgn in (1, -1):
                k = 0.0
                while k < 2.0 and free_at(mask, *(base + sgn * k * d["u"])):
                    k += s / 2
                w += k
            best = min(best, w)
        return best

    occ_blocked = occ != 255
    for d in doors:
        d["width_map"] = round(clear_width(d, occ_blocked), 2)
        d["width_mesh"] = round(clear_width(d, om), 2)
        d["events"], d["fail_eps"] = [], set()

    # stop sources
    to_sim = wall_to_sim(a.run, runs)
    cm_stops = np.array(sorted(to_sim(float(m.group(1))) for ln in open(f"{a.run}/nav2.log")
                               if (m := re.search(r"\[(\d+\.\d+)\] \[collision_monitor\]: Robot to stop", ln))))
    falls = [float(m.group(1)) for ln in open(f"{a.run}/sim.log")
             if (m := re.search(r"t=\s*([\d.]+)s robot fell", ln))]

    def footprint_clear(x, y, yaw):
        cy, sy = math.cos(yaw), math.sin(yaw)
        best = 9.0
        for t in np.linspace(-1, 1, 9):
            for (lx, ly) in ((t * FOOT[0], FOOT[1]), (t * FOOT[0], -FOOT[1]), (FOOT[0], t * FOOT[1]), (-FOOT[0], t * FOOT[1])):
                r, c = px(x + cy * lx - sy * ly, y + sy * lx + cy * ly)
                if 0 <= r < H and 0 <= c < W:
                    best = min(best, edt[r, c] - s / 2)
        return best

    def dist_to_plan(p, plan):
        P = np.array(plan)
        if len(P) < 2:
            return float("nan")
        A, B = P[:-1], P[1:]
        AB = B - A
        t = np.clip(((p - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-9), 0, 1)
        return float(np.min(np.linalg.norm(A + t[:, None] * AB - p, axis=1)))

    events = []
    for r in runs:
        traj = np.array(r["traj"]) if r["traj"] else np.zeros((0, 4))
        times = [st["t"] for st in r["states"] if st["s"] == "recovering"]
        if r["result"] != "success":
            times.append(r["t_end"])
        for t in times:
            i = int(np.searchsorted(traj[:, 0], t)) - 1 if len(traj) else -1
            if i < 0:
                continue
            _, x, y, yaw = traj[i]
            p = np.array([x, y])
            plans = [q for q in r["plans"] if q["t"] <= t]
            dp = dist_to_plan(p, plans[-1]["pts"]) if plans else float("nan")
            n_cm = int(((cm_stops > t - 10) & (cm_stops <= t)).sum())
            fell = any(t - 15 <= f <= t + 1 for f in falls)
            fc = footprint_clear(x, y, yaw)
            layer = "fall" if fell else ("collision_monitor" if n_cm >= 3 else ("contact" if fc <= 0.03 else "slow/oscillating"))
            ev = dict(ep=r["id"], t=round(t, 1), final=(t == r["t_end"]), result=r["result"], x=round(x, 2), y=round(y, 2),
                      plan_dev=round(dp, 2), cm_stops_10s=n_cm, fell=fell, foot_clear=round(fc, 3), layer=layer)
            dd = [(np.linalg.norm(p - d["c"]), d) for d in doors]
            dist, d = min(dd, key=lambda z: z[0]) if dd else (9, None)
            if d is not None and dist < 1.2:
                rel = p - d["c"]
                ev.update(door=d["id"], door_dist=round(float(dist), 2), mid_off=round(float(rel @ d["u"]), 2),
                          head_err=round(math.degrees(abs(math.asin(max(-1, min(1, abs(math.cos(yaw) * d["u"][0] + math.sin(yaw) * d["u"][1])))))), 0))
                d["events"].append(ev)
                if r["result"] != "success":
                    d["fail_eps"].add(r["id"])
            else:
                ev.update(door=None)
            events.append(ev)

    lines = [f"run {a.run}: {len(events)} stuck events (watchdog recoveries + failed-episode end poses)"]
    lay = defaultdict(int)
    for e in events:
        lay[e["layer"]] += 1
    lines.append("stopping layer: " + ", ".join(f"{k} {v}" for k, v in sorted(lay.items(), key=lambda z: -z[1])))
    near = [e for e in events if e["door"]]
    lines.append(f"events within 1.2 m of a door: {len(near)}/{len(events)}")
    lines.append(f"{'door':>6} {'leaf':>5} {'w_map':>6} {'w_mesh':>6} {'events':>6} {'fail_eps':>9} {'|mid_off|':>9} "
                 f"{'head_err':>8} {'plan_dev':>8} {'foot_clr':>8}  layers")
    for d in sorted(doors, key=lambda d: -len(d["events"])):
        E = d["events"]
        if not E:
            continue
        L = defaultdict(int)
        for e in E:
            L[e["layer"]] += 1
        lines.append(f"{d['id']:>6} {d['leaf']:5.2f} {d['width_map']:6.2f} {d['width_mesh']:6.2f} {len(E):6d} "
                     f"{len(d['fail_eps']):9d} {np.median([abs(e['mid_off']) for e in E]):9.2f} "
                     f"{np.median([e['head_err'] for e in E]):8.0f} {np.nanmedian([e['plan_dev'] for e in E]):8.2f} "
                     f"{np.median([e['foot_clear'] for e in E]):8.3f}  " + ", ".join(f"{k} {v}" for k, v in L.items()))
    lines.append("(leaf = labelled door width; w_map / w_mesh = clear width at the door in occupancy.png (what "
                 "the planner sees) / in the collision mesh (physical); mid_off = offset from door midline; head_err = heading vs passage direction "
                 "[deg]; plan_dev = distance to Nav2 global plan; foot_clr = footprint clearance to collision-mesh geometry [m]; "
                 "medians over events)")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")
        json.dump(events, open(a.out.replace(".txt", ".json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
