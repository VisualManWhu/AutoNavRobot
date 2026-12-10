#!/usr/bin/env python3
"""Evaluation start poses for object search: for every query, a seeded random free start (scene world frame) whose
geodesic distance (GT occupancy map) to the success region of the queried class (free cells within 1.0 m of any GT
instance) is >= --min_dist m. Written as JSON [{query, cls, start:[x, y, yaw], shortest_m}, ...].

    .venv/bin/python -m autonav.eval.make_starts --igs data/InteriorGS/0016_840873 --queries config/search_queries.txt \
        --out config/search_starts_840873.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from autonav.eval.eval_memory import load_gt
from autonav.eval.eval_search import geodesic
from autonav.nav.nl_query import parse_query
from autonav.nav.room_tour import OccGrid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--igs", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_dist", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    gt = load_gt(f"{a.igs}/labels.json")
    grid = OccGrid(a.igs, inflate_m=0.15)
    rr, cc = np.mgrid[0:grid.H, 0:grid.W]
    wx, wy = grid.to_world(rr, cc)
    cand = np.argwhere(~grid.blocked & (grid.clear >= 0.5))
    out = []
    for q in [l.strip() for l in open(a.queries, encoding="utf-8") if l.strip()]:
        cls = parse_query(q)
        G = [g for g in gt if g["cls"] == cls]
        rec = dict(query=q, cls=cls, start=None, shortest_m=None)
        if G:
            mask = np.zeros((grid.H, grid.W), bool)
            for g in G:
                dx = np.maximum(0, np.abs(wx - g["center"][0]) - g["extent"][0] / 2)
                dy = np.maximum(0, np.abs(wy - g["center"][1]) - g["extent"][1] / 2)
                mask |= np.hypot(dx, dy) <= 1.0
            mask &= ~grid.blocked
            # classes with many instances (plants, cabinets) may have no free cell 3 m away from all of them:
            # relax the minimum distance step by step and record the one used
            for need in (a.min_dist, 2.0, 1.5):
                for _ in range(400):
                    r, c = cand[rng.integers(len(cand))]
                    x, y = grid.to_world(r, c)
                    l = geodesic(grid, (x, y), mask)
                    if l is not None and l >= need:
                        rec.update(start=[round(float(x), 3), round(float(y), 3),
                                          round(float(rng.uniform(-math.pi, math.pi)), 3)],
                                   shortest_m=round(l, 2), min_dist_used=need)
                        break
                if rec["start"]:
                    break
        out.append(rec)
        print(q, cls, rec["start"], rec["shortest_m"])
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
