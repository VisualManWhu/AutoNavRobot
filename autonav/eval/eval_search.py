#!/usr/bin/env python3
"""Score object-search runs against InteriorGS ground truth.

Success (GT): the robot (base center) ends within 1.0 m (also reported: 1.5 m) of the footprint of a GT instance of the queried class, and that instance's
center is in the front camera's horizontal FOV (+-45 deg) - i.e. the object is in view from where the robot stopped.
SPL = S * l / max(p, l), l = geodesic shortest path (on the GT occupancy map, 0.15 m inflation) from the query's start
pose to any free cell within 1.0 m of such an instance; p = path actually travelled.

    .venv/bin/python -m autonav.eval.eval_search --search outputs/m3/840873/search.json --igs data/InteriorGS/0016_840873
"""
from __future__ import annotations

import argparse
import json
import math
from collections import deque

import numpy as np

from autonav.eval.eval_memory import load_gt
from autonav.nav.room_tour import OccGrid


def box_dist(x, y, g):
    dx = max(0.0, abs(x - g["center"][0]) - g["extent"][0] / 2)
    dy = max(0.0, abs(y - g["center"][1]) - g["extent"][1] / 2)
    return math.hypot(dx, dy)


def geodesic(grid: OccGrid, start_xy, targets_mask):
    """BFS (8-connected, metric) distance from start to the nearest cell of targets_mask on free cells."""
    H, W = grid.H, grid.W
    free = ~grid.blocked | targets_mask
    s = grid.to_pixel(*start_xy)
    if not grid.inside(*s):
        return None
    dist = np.full((H, W), np.inf)
    dist[s] = 0.0
    q = deque([s])
    steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    # Dijkstra-lite: BFS with relaxation (grid is small)
    while q:
        r, c = q.popleft()
        for dr, dc, w in steps:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and free[rr, cc] and dist[r, c] + w < dist[rr, cc]:
                dist[rr, cc] = dist[r, c] + w
                q.append((rr, cc))
    d = dist[targets_mask]
    return float(d.min() * grid.s) if len(d) and np.isfinite(d.min()) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True)
    ap.add_argument("--igs", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs_all = json.load(open(a.search))
    runs = [r for r in runs_all if not r.get("skipped")]
    n_skipped = len(runs_all) - len(runs)
    gt = load_gt(f"{a.igs}/labels.json")
    grid = OccGrid(a.igs, inflate_m=0.15)
    rr, cc = np.mgrid[0:grid.H, 0:grid.W]
    wx, wy = grid.to_world(rr, cc)
    rows = []
    for r in runs:
        cls = r["cls"]
        G = [g for g in gt if g["cls"] == cls]
        end, start = r.get("end_world"), r.get("start_world")
        succ = succ15 = False
        if end and G:
            for g in G:
                bearing = math.atan2(g["center"][1] - end[1], g["center"][0] - end[0]) - end[2]
                in_view = abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= math.radians(45)
                bd = box_dist(end[0], end[1], g)
                succ |= in_view and bd <= 1.0
                succ15 |= in_view and bd <= 1.5
        l = None
        if start and G:
            mask = np.zeros((grid.H, grid.W), bool)
            for g in G:
                dx = np.maximum(0, np.abs(wx - g["center"][0]) - g["extent"][0] / 2)
                dy = np.maximum(0, np.abs(wy - g["center"][1]) - g["extent"][1] / 2)
                mask |= np.hypot(dx, dy) <= 1.0
            mask &= ~grid.blocked
            l = geodesic(grid, start[:2], mask)
        p = r.get("path_m", 0.0)
        spl = (l / max(p, l)) if (succ and l is not None and max(p, l) > 0) else (1.0 if succ and l == 0 else 0.0)
        rows.append(dict(query=r["query"], cls=cls, n_gt=len(G), self_reported=r.get("found", False), success=succ,
                         success_1_5m=succ15,
                         rescues=r.get("rescues", 0),
                         spl=spl, shortest_m=l, path_m=p, time_s=r.get("time_s"), reason=r.get("reason", "")))
    print(f"{'query':>22} {'class':>14} {'gt':>3} {'self':>5} {'GT ok':>5} {'SPL':>5} {'short':>6} {'path':>6} {'time':>6} {'resc':>4}")
    for x in rows:
        print(f"{x['query']:>22} {str(x['cls']):>14} {x['n_gt']:3d} {str(x['self_reported']):>5} {str(x['success']):>5} "
              f"{x['spl']:5.2f} {x['shortest_m'] if x['shortest_m'] is None else round(x['shortest_m'], 1)!s:>6} "
              f"{x['path_m']:6.1f} {x['time_s'] or 0:6.0f} {x['rescues'] or 0:4d}")
    n = len(rows)
    summ = dict(n=n, success_rate=sum(x["success"] for x in rows) / n if n else 0,
                success_rate_1_5m=sum(x["success_1_5m"] for x in rows) / n if n else 0,
                self_reported_rate=sum(x["self_reported"] for x in rows) / n if n else 0,
                spl=float(np.mean([x["spl"] for x in rows])) if n else 0,
                mean_time_s=float(np.mean([x["time_s"] or 0 for x in rows])) if n else 0,
                precision_of_self_report=(sum(x["success"] and x["self_reported"] for x in rows) /
                                          max(1, sum(x["self_reported"] for x in rows))),
                n_skipped=n_skipped, rescues=int(sum(x["rescues"] or 0 for x in rows)))
    print(json.dumps(summ))
    if a.out:
        json.dump(dict(rows=rows, summary=summ), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
