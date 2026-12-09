"""Scripted exploration route for InteriorGS scenes: visit every room (from structure.json), spin to look around.

Planning is A* on the InteriorGS occupancy map (inflated), in the scene world ("map") frame.
Frame conventions: see sim/interiorgs_utils.py (world_xy = -annotation_xy; occupancy row -> +y from min_y,
column -> -x from max_x).
"""
from __future__ import annotations

import heapq
import json
import math

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt


class OccGrid:
    def __init__(self, igs_dir: str, inflate_m: float = 0.30):
        self.meta = json.load(open(f"{igs_dir}/occupancy.json"))
        occ = np.array(Image.open(f"{igs_dir}/occupancy.png"))
        self.s = self.meta["scale"]
        self.free = occ == 255
        r = int(math.ceil(inflate_m / self.s))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        self.blocked = binary_dilation(~self.free, structure=(xx ** 2 + yy ** 2) <= r * r)
        self.clear = distance_transform_edt(self.free) * self.s
        self.H, self.W = occ.shape

    # pixel <-> world
    def to_world(self, r, c):
        mn, mx = self.meta["min"], self.meta["max"]
        ax = mx[0] - (c + 0.5) * self.s
        ay = mn[1] + (r + 0.5) * self.s
        return -ax, -ay

    def to_pixel(self, x, y):
        mn, mx = self.meta["min"], self.meta["max"]
        ax, ay = -x, -y
        c = int(round((mx[0] - ax) / self.s - 0.5))
        r = int(round((ay - mn[1]) / self.s - 0.5))
        return r, c

    def inside(self, r, c):
        return 0 <= r < self.H and 0 <= c < self.W

    def nearest_free(self, r, c, max_r=40, want_clear=0.6):
        """Closest reachable cell with >= want_clear m of free space around it (open floor, not next to
        furniture); falls back to the cell with the most clearance within max_r pixels."""
        r0, r1 = max(0, r - max_r), min(self.H, r + max_r + 1)
        c0, c1 = max(0, c - max_r), min(self.W, c + max_r + 1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        ok = ~self.blocked[r0:r1, c0:c1]
        if not ok.any():
            return None
        clear = self.clear[r0:r1, c0:c1]
        d2 = (rr - r) ** 2 + (cc - c) ** 2
        good = ok & (clear >= want_clear)
        if good.any():
            i = np.argmin(np.where(good, d2, 1e18))
        else:
            i = np.argmax(np.where(ok, clear, -1))
        return int(rr.flat[i]), int(cc.flat[i])

    def astar(self, start, goal):
        """8-connected A* on the inflated grid; start may be inside the inflation (it is released)."""
        blocked = self.blocked.copy()
        sr, sc = start
        blocked[max(0, sr - 6):sr + 7, max(0, sc - 6):sc + 7] &= ~self.free[max(0, sr - 6):sr + 7, max(0, sc - 6):sc + 7]
        cost_extra = np.clip(0.6 - self.clear, 0, None) * 10  # stay away from walls when possible
        g = {start: 0.0}
        came = {}
        pq = [(0.0, start)]
        nbrs = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414),
                (1, 1, 1.414)]
        while pq:
            _, cur = heapq.heappop(pq)
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                return path[::-1]
            for dr, dc, w in nbrs:
                nr, nc = cur[0] + dr, cur[1] + dc
                if not self.inside(nr, nc) or blocked[nr, nc]:
                    continue
                ng = g[cur] + w + cost_extra[nr, nc]
                if ng < g.get((nr, nc), 1e18):
                    g[(nr, nc)] = ng
                    came[(nr, nc)] = cur
                    heapq.heappush(pq, (ng + math.hypot(nr - goal[0], nc - goal[1]), (nr, nc)))
        return None


def room_goals(igs_dir: str, grid: OccGrid, min_area=2.0):
    """One goal per room: the free cell nearest the room centroid (world frame)."""
    st = json.load(open(f"{igs_dir}/structure.json"))
    goals = []
    for i, room in enumerate(st.get("rooms", [])):
        prof = np.asarray(room["profile"], float)[:, :2]
        x, y = prof[:, 0], prof[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if area < min_area:
            continue
        cx, cy = -prof.mean(axis=0)  # annotation -> world
        rc = grid.nearest_free(*grid.to_pixel(cx, cy))
        if rc is None:
            continue
        goals.append(dict(room=i, area=float(area), xy=grid.to_world(*rc), rc=rc,
                          room_type=room.get("room_type")))
    return goals


def order_goals(start_xy, goals):
    rest, out, cur = list(goals), [], start_xy
    while rest:
        j = min(range(len(rest)), key=lambda k: math.hypot(rest[k]["xy"][0] - cur[0], rest[k]["xy"][1] - cur[1]))
        out.append(rest.pop(j))
        cur = out[-1]["xy"]
    return out


def simplify(path_xy, step=4):
    return path_xy[::step] + [path_xy[-1]] if path_xy else []
