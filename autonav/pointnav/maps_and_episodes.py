#!/usr/bin/env python3
"""Point-goal navigation benchmark data: GT static map for Nav2's map_server and seeded start/goal episodes.

Map: the InteriorGS occupancy.png in the scene world frame (world x = (c+0.5)s - max_x, world y = -(min_y+(r+0.5)s),
so the image is already in map_server orientation: row 0 = max y, column 0 = min x). Values 0 occupied / 255 free /
127 unknown -> trinary map.
Episodes: start and goal in the main free component with >= 0.35 m clearance, binned by GT geodesic length
(2-4, 4-8, >8 m); timeout = max(60 s, 6 * L / 0.4 m/s).

    .venv/bin/python -m autonav.pointnav.maps_and_episodes --igs data/InteriorGS/0016_840873 --n 21 \
        --map_out data/pointnav/840873 --episodes_out config/pointnav_840873.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections import deque

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label

BINS = [(2.0, 4.0), (4.0, 8.0), (8.0, 1e9)]


def geodesic_from(free, s, start):
    H, W = free.shape
    dist = np.full((H, W), np.inf)
    dist[start] = 0.0
    q = deque([start])
    steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while q:
        r, c = q.popleft()
        for dr, dc, w in steps:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and free[rr, cc] and dist[r, c] + w < dist[rr, cc]:
                dist[rr, cc] = dist[r, c] + w
                q.append((rr, cc))
    return dist * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--igs", required=True)
    ap.add_argument("--n", type=int, default=21)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map_out", required=True, help="directory for map.pgm/map.yaml")
    ap.add_argument("--episodes_out", required=True)
    ap.add_argument("--depth_mesh", default="", help="data/scenes_usda/<id>_depthmesh.usda: restrict to floored cells")
    a = ap.parse_args()
    meta = json.load(open(f"{a.igs}/occupancy.json"))
    occ = np.array(Image.open(f"{a.igs}/occupancy.png"))
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    H, W = occ.shape
    # ---- map for map_server
    os.makedirs(a.map_out, exist_ok=True)
    Image.fromarray(occ.astype(np.uint8)).save(f"{a.map_out}/map.pgm")
    x0, y0 = -mx[0], -(mn[1] + H * s)
    with open(f"{a.map_out}/map.yaml", "w") as f:
        f.write(f"image: map.pgm\nmode: trinary\nresolution: {s}\norigin: [{x0}, {y0}, 0.0]\nnegate: 0\n"
                f"occupied_thresh: 0.65\nfree_thresh: 0.25\n")
    # ---- episodes
    free = occ == 255
    occ_map = occ.copy()
    if a.depth_mesh:
        from autonav.pointnav.floor_mask import floor_mask, obstacle_mask
        # (1) only where the collision mesh has a floor - elsewhere the robot falls through
        fm = floor_mask(a.depth_mesh, meta, occ.shape)
        fm = cv2.morphologyEx(fm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        # (2) collision geometry at robot height that occupancy.png calls free (e.g. walls on the image border)
        om = obstacle_mask(a.depth_mesh, meta, occ.shape)
        np.save(f"{a.map_out}/floor_mask.npy", fm)
        np.save(f"{a.map_out}/obstacle_mask.npy", om)
        print(a.igs, f"free cells with floor: {(free & fm).sum() / free.sum():.2f}, "
                     f"free cells with mesh obstacles: {(free & om).sum() / free.sum():.3f}")
        # GT map = occupancy.png corrected with the collision mesh (holes and missing obstacles -> occupied)
        occ_map[(occ == 255) & (~fm | om)] = 0
        Image.fromarray(occ_map.astype(np.uint8)).save(f"{a.map_out}/map.pgm")
        free = occ_map == 255
    clear = distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * s  # image border = obstacle
    lab, _ = label(free)
    main_c = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    ok = main_c & (clear >= 0.35)
    passable = main_c & (clear >= 0.20)  # the dog (0.38 m wide) needs ~0.2 m to each side
    cells = np.argwhere(ok)
    rng = np.random.default_rng(a.seed)

    def to_world(r, c):
        return (c + 0.5) * s - mx[0], -(mn[1] + (r + 0.5) * s)

    per_bin = [a.n // 3 + (1 if i < a.n % 3 else 0) for i in range(3)]
    eps, tries = [], 0
    counts = [0, 0, 0]
    while sum(counts) < a.n and tries < 400:
        tries += 1
        st = tuple(cells[rng.integers(len(cells))])
        d = geodesic_from(passable, s, st)
        for b, (lo, hi) in enumerate(BINS):
            if counts[b] >= per_bin[b]:
                continue
            cand = np.argwhere(ok & (d >= lo) & (d < hi) & np.isfinite(d))
            if len(cand) == 0:
                continue
            g = tuple(cand[rng.integers(len(cand))])
            L = float(d[g])
            sx, sy = to_world(*st)
            gx, gy = to_world(*g)
            eps.append(dict(id=len(eps), bin=f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}",
                            start=[round(sx, 3), round(sy, 3), round(float(rng.uniform(-math.pi, math.pi)), 3)],
                            goal=[round(gx, 3), round(gy, 3)], shortest_m=round(L, 2),
                            timeout_s=round(max(60.0, 6 * L / 0.4), 1)))
            counts[b] += 1
            break
    # if the scene has no long paths, fill up with the other bins
    print(a.igs, "episodes per bin", counts, "(requested", per_bin, ")")
    json.dump(eps, open(a.episodes_out, "w"), indent=1)


if __name__ == "__main__":
    main()
