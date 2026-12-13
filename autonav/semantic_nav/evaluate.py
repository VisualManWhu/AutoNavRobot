#!/usr/bin/env python3
"""Evaluate semantic-instruction navigation runs against ground truth.

Success: the dog stopped (final pose) within REACH m of the footprint of ANY valid target instance, facing it
(|bearing to the target centre - heading| <= FACE_DEG), with line of sight on the GT map (no occupied cell between the
robot and the footprint), within the time limit.
Failure attribution: instruction (parsed class / anchor wrong), wrong_target (the runner chose an object that is not a
valid target), navigation (valid target chosen but not reached / not facing / no line of sight / timeout), not_found
(no candidate or none reachable). "False claim" = the runner claimed found but the GT check fails.

    .venv/bin/python -m autonav.semantic_nav.evaluate --tasks config/semnav_840873.json --runs outputs/semnav/840873_gt/runs.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from autonav.semantic_nav.instruction import parse_instruction
from autonav.semantic_nav.tasks import footprint_dist

REACH, REACH_HIGH, FACE_DEG, NEAR = 1.0, 1.3, 45.0, 0.3
ARRIVE_M, BEAR_TOL, DIST_TOL = 2.0, 30.0, 0.30  # official since 2026-12-13 (user): within 2 m + report errors
STRICT = False  # --strict: no raised-object relaxation (1 m + 2D line of sight for every object)


def los(gmap, meta, p, lm):
    """line of sight from the robot to the nearest footprint point (occupied cells inside the footprint ignored)."""
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    qx = min(max(p[0], lm["lo"][0]), lm["hi"][0])
    qy = min(max(p[1], lm["lo"][1]), lm["hi"][1])
    n = max(2, int(math.hypot(qx - p[0], qy - p[1]) / (s / 2)))
    for t in np.linspace(0.15, 1.0, n):
        x, y = p[0] + (qx - p[0]) * t, p[1] + (qy - p[1]) * t
        # the map draws the object itself (and its inflation in the drawing) a bit larger than the label box:
        # occupied cells within NEAR m of the target box belong to the target, not to something in between
        if lm["lo"][0] - NEAR <= x <= lm["hi"][0] + NEAR and lm["lo"][1] - NEAR <= y <= lm["hi"][1] + NEAR:
            break
        r, c = int((-y - mn[1]) / s), int((x + mx[0]) / s)
        if 0 <= r < gmap.shape[0] and 0 <= c < gmap.shape[1] and gmap[r, c] == 0:
            return False
    return True


def _rel(p, tx, ty):
    a = math.atan2(ty - p[1], tx - p[0]) - p[2]
    return math.degrees(math.atan2(math.sin(a), math.cos(a)))


def _near(p, b):
    return min(max(p[0], b[0]), b[2]), min(max(p[1], b[1]), b[3])


def report_check(p, rep, gt_lm):
    """errors of the dog's report against the GT object (nearest footprint point), and whether it is within 2 m."""
    b = (gt_lm["lo"][0], gt_lm["lo"][1], gt_lm["hi"][0], gt_lm["hi"][1])
    nx, ny = _near(p, b)
    d_gt = math.hypot(nx - p[0], ny - p[1])
    be = abs((rep["bearing_deg"] - _rel(p, nx, ny) + 180) % 360 - 180)
    de = abs(rep["dist_m"] - d_gt)
    cbe = abs((rep.get("bearing_center_deg", rep["bearing_deg"]) - _rel(p, gt_lm["center"][0], gt_lm["center"][1]) + 180) % 360 - 180)
    cde = abs(rep.get("dist_center_m", rep["dist_m"]) - math.hypot(gt_lm["center"][0] - p[0], gt_lm["center"][1] - p[1]))
    ok = d_gt <= ARRIVE_M and be < BEAR_TOL and de < DIST_TOL
    return ok, dict(d_gt=round(d_gt, 2), bear_err=round(be, 1), dist_err=round(de, 3), center_bear_err=round(cbe, 1),
                    center_dist_err=round(cde, 3))


def rebuild_report(p, lm):
    """the report the dog would have given (runs from before reports were logged): from the remembered object."""
    if "lo" in lm:
        b = (lm["lo"][0], lm["lo"][1], lm["hi"][0], lm["hi"][1])
    else:
        b = (lm["center"][0] - lm["extent"][0] / 2, lm["center"][1] - lm["extent"][1] / 2,
             lm["center"][0] + lm["extent"][0] / 2, lm["center"][1] + lm["extent"][1] / 2)
    nx, ny = _near(p, b)
    return dict(bearing_deg=_rel(p, nx, ny), dist_m=math.hypot(nx - p[0], ny - p[1]),
                bearing_center_deg=_rel(p, lm["center"][0], lm["center"][1]),
                dist_center_m=math.hypot(lm["center"][0] - p[0], lm["center"][1] - p[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--memory_file", default="", help="own-memory runs: the memory json used (to rebuild old reports)")
    ap.add_argument("--time_limit", type=float, default=0, help="the runner's --time_limit override, if used")
    a = ap.parse_args()
    global STRICT
    STRICT = a.strict
    T = json.load(open(a.tasks))
    sid = T["scene"]
    igs = [d for d in os.listdir("data/InteriorGS") if d.endswith(sid)][0]
    meta = json.load(open(f"data/InteriorGS/{igs}/occupancy.json"))
    gmap = np.array(Image.open(f"data/pointnav/{sid}/map.pgm"))
    lms = {l["id"]: l for l in T["memory_gt"]}
    tasks = {t["id"]: t for t in T["tasks"]}
    mem = {}
    if a.memory_file and os.path.exists(a.memory_file):
        for l in json.load(open(a.memory_file))["landmarks"]:
            mem[str(l["id"])] = l
    rows = []
    for r in json.load(open(a.runs)):
        t = tasks[r["id"]]
        if a.time_limit:
            t["time_limit_s"] = a.time_limit
        cls, anchor = parse_instruction(t["instruction"])
        p = r.get("final_pose")
        best = None
        for tid in t["targets"]:
            lm = lms[tid]
            if p is None:
                continue
            d = footprint_dist(p[0], p[1], lm)
            def _bear(tx, ty):
                a_ = math.atan2(ty - p[1], tx - p[0]) - p[2]
                return math.degrees(abs(math.atan2(math.sin(a_), math.cos(a_))))
            nx, ny = min(max(p[0], lm["lo"][0]), lm["hi"][0]), min(max(p[1], lm["lo"][1]), lm["hi"][1])
            # facing the object: its centre or its nearest footprint point within FACE_DEG (long objects)
            bear = min(_bear(lm["center"][0], lm["center"][1]), _bear(nx, ny) if (nx, ny) != (p[0], p[1]) else 180.0)
            raised = lm["lo"][2] > 0.6 and not STRICT
            reach = REACH_HIGH if raised else REACH  # lamps over tables, wall-hung objects
            # raised objects are seen over furniture: the 2D map (furniture = occupied) cannot judge their line of sight
            ok = d <= reach and bear <= FACE_DEG and (raised or los(gmap, meta, p, lm))
            if best is None or (ok, -d) > (best[0], -best[1]):
                best = (ok, d, bear, tid)
        success_1m = bool(best and best[0]) and r["time_s"] <= t["time_limit_s"] + 1
        # official report criterion
        rep, rebuilt = r.get("report"), False
        if rep is None and r.get("chosen") is not None and p is not None:
            src = lms.get(str(r["chosen"])) if a.memory_file == "" else mem.get(str(r["chosen"]))
            if src is not None:
                rep, rebuilt = rebuild_report(p, src), True
        rep_ok, rep_info = False, None
        if rep is not None and p is not None:
            for tid in t["targets"]:
                ok_, info = report_check(p, rep, lms[tid])
                if rep_info is None or (ok_, -info["d_gt"]) > (rep_ok, -rep_info["d_gt"]):
                    rep_ok, rep_info = ok_, info
        success = rep_ok and r["time_s"] <= t["time_limit_s"] + 1
        if success:
            why = "success"
        elif cls != t["cls"] or (t["kind"] == "relation" and anchor != t.get("anchor")):
            why = "instruction"
        elif r.get("chosen") is None:
            why = "not_found"
        elif r["chosen"] not in t["targets"] and not any(  # own memory: ids differ - match the chosen object's centre
                math.hypot(r["goal"][0] - lms[tid]["center"][0], r["goal"][1] - lms[tid]["center"][1]) <= 1.0
                for tid in t["targets"]):
            why = "wrong_target"
        elif rep_info is not None and rep_info["d_gt"] <= ARRIVE_M:
            why = "report_error"  # close enough, but the reported direction / distance is off (memory geometry)
        else:
            why = "navigation"
        rows.append(dict(id=r["id"], kind=t["kind"], lang=t["lang"], instruction=t["instruction"], success=success,
                         success_1m=success_1m, report=rep_info, report_rebuilt=rebuilt,
                         claimed=r["result"] == "claimed", why=why, chosen=r.get("chosen"),
                         nearest_valid_m=round(best[1], 2) if best else None,
                         bearing_deg=round(best[2], 0) if best else None, time_s=r["time_s"], falls=r["falls"]))
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    claims = [r for r in rows if r["claimed"]]
    ok1m = sum(r["success_1m"] for r in rows)
    ok150 = sum(r["success"] and r["time_s"] <= 150 for r in rows)
    lines = [f"scene {sid}: {ok}/{n} = {ok / max(n, 1):.0%} success ({ok150} within 150 s); mean time {np.mean([r['time_s'] for r in rows]):.0f} s; "
             f"falls {sum(r['falls'] for r in rows)}",
             f"claimed found {len(claims)}, of which wrong (false claims) {sum(not r['success'] for r in claims)}"]
    rr = [r["report"] for r in rows if r["report"]]
    if rr:
        be = np.array([x["bear_err"] for x in rr]); de = np.array([x["dist_err"] for x in rr])
        lines.append(f"report errors over {len(rr)} reports: direction median {np.median(be):.1f} deg (max {be.max():.1f}), "
                     f"distance median {np.median(de) * 100:.0f} cm (max {de.max() * 100:.0f} cm); "
                     f"{'rebuilt from memory + final pose' if any(r['report_rebuilt'] for r in rows) else 'as reported'}")
    lines.append(f"(earlier criterion {'strict 1 m' if STRICT else '1 m / raised 1.3 m'}: {ok1m}/{n})")
    for k in ("object", "relation"):
        R = [r for r in rows if r["kind"] == k]
        if R:
            lines.append(f"  {k:9s} {sum(r['success'] for r in R)}/{len(R)}")
    for lg in ("zh", "en"):
        R = [r for r in rows if r["lang"] == lg]
        if R:
            lines.append(f"  lang {lg}   {sum(r['success'] for r in R)}/{len(R)}")
    lines.append("outcomes: " + ", ".join(f"{k} {v}" for k, v in Counter(r["why"] for r in rows).most_common()))
    for r in rows:
        if not r["success"]:
            lines.append(f"  task {r['id']:2d} [{r['kind']}] {r['instruction']}: {r['why']} (chosen {r['chosen']}, nearest valid "
                         f"{r['nearest_valid_m']} m, bearing {r['bearing_deg']} deg, {r['time_s']} s)")
    txt = "\n".join(lines)
    print(txt)
    base = os.path.dirname(a.runs)
    sfx = "_strict" if a.strict else ""
    open(os.path.join(base, f"semnav_eval{sfx}.txt"), "w").write(txt + "\n")
    json.dump(rows, open(os.path.join(base, f"semnav_eval{sfx}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
