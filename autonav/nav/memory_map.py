"""Updatable 2D navigation memory (pure numpy; the ROS wrapper is autonav/ros/nav_memory_node.py).

Geometry layer: log-odds occupancy on the prior map's grid (5 cm), initialised from the dataset map (prior:
occupied +2.0, free -1.5, unknown 0), updated from range data in the robot's body-height band (L1 points 5-50 cm,
2D scan, depth-camera points): +HIT at the end of a ray, -MISS along it (ray clearing), plus the robot's own
footprint (where the body has been is free). Per cell: last-seen time.

Experience layer (after EmbodiedAgent laptop/slam/traverse_grid.py): a coarse 25 cm lattice, per node
visits / danger / clear count / kind. SAFE where the robot has driven, DANGER where it got stuck (node under and
ahead of it), blocked (ahead) or fell (patch around it), NEAR next to a danger node; a danger node driven across
CLEAR_PASSES times becomes safe again (furniture moves).

Output grid (nav_msgs/OccupancyGrid values, read by Nav2's static layer with trinary_costmap: false):
occupied 100, free 0, unknown -1; on free cells DANGER -> DANGER_COST, NEAR -> NEAR_COST (high but passable:
the planner avoids them if there is another way).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

L_PRIOR_OCC, L_PRIOR_FREE = 2.0, -1.5
L_HIT, L_MISS = 0.9, 0.4
L_MIN, L_MAX = -3.0, 3.5
L_OCC, L_FREE = 0.7, -0.7
CLEAR_PASSES = 2
LOCK_M = 0.15
DANGER_COST, NEAR_COST = 95, 50


class NavMemoryMap:
    def __init__(self, prior_pgm: np.ndarray, res: float, origin, spacing=0.25):
        """prior_pgm: map.pgm image (row 0 = max y; 0 occupied, 255 free, else unknown)."""
        g = np.flipud(prior_pgm)  # -> row 0 = min y (OccupancyGrid convention)
        self.res, self.ox, self.oy = float(res), float(origin[0]), float(origin[1])
        self.h, self.w = g.shape
        self.L = np.zeros(g.shape, np.float32)
        self.L[g == 0] = L_PRIOR_OCC
        self.L[g == 255] = L_PRIOR_FREE
        self.prior = self.L.copy()
        # trust the prior's gross structure, let the sensors refine its boundaries: prior-occupied cells farther than
        # LOCK_M from prior free space (furniture / wall interiors, which rays passing under tables or a sparse L1 band
        # would otherwise clear) stay occupied; boundary cells (e.g. door jambs drawn too wide) can be corrected
        free0 = g == 255
        near = free0.copy()
        for _ in range(int(round(LOCK_M / res))):
            p = np.pad(near, 1)
            near = near | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        self.locked = (g == 0) & ~near
        self.seen = np.full(g.shape, -1.0, np.float32)  # last observation time (sim s), -1 never
        # experience lattice
        self.sp = spacing
        self.nh, self.nw = int(math.ceil(self.h * res / spacing)), int(math.ceil(self.w * res / spacing))
        self.visits = np.zeros((self.nh, self.nw), np.int32)
        self.danger = np.zeros((self.nh, self.nw), bool)
        self.clear = np.zeros((self.nh, self.nw), np.int16)
        self.kind = np.zeros((self.nh, self.nw), np.int8)  # 0 none, 1 obstacle (sensed / blocked / stuck), 2 trapped
        self._last_node = None
        self.events = []

    # ------------------------------------------------------------ indexing
    def cell(self, xy):
        xy = np.asarray(xy, float)
        c = np.floor((xy[..., 0] - self.ox) / self.res).astype(int)
        r = np.floor((xy[..., 1] - self.oy) / self.res).astype(int)
        return r, c

    def node(self, x, y):
        i, j = int((y - self.oy) // self.sp), int((x - self.ox) // self.sp)
        return (i, j) if 0 <= i < self.nh and 0 <= j < self.nw else None

    def node_xy(self, k):
        return self.ox + (k[1] + 0.5) * self.sp, self.oy + (k[0] + 0.5) * self.sp

    # ------------------------------------------------------------ geometry
    def integrate(self, origin_xy, ends_xy, hit_mask, t, max_range=4.0, step=None):
        """rays from origin_xy (2,) to ends_xy (N,2); hit_mask[i] True if the ray ended on an obstacle
        (False: free up to the end, e.g. a floor point or a no-return ray clipped at max_range)."""
        if len(ends_xy) == 0:
            return
        o = np.asarray(origin_xy, float)
        E = np.asarray(ends_xy, float)
        hit = np.asarray(hit_mask, bool)
        d = E - o
        dist = np.linalg.norm(d, axis=1)
        far = dist > max_range
        if far.any():
            E[far] = o + d[far] / dist[far, None] * max_range
            hit[far] = False
            dist[far] = max_range
        step = step or self.res * 0.5
        # free samples along each ray, stopping one cell short of a hit end
        n = np.maximum(1, (dist / step).astype(int))
        tot = int(n.sum())
        if tot > 0:
            idx = np.repeat(np.arange(len(E)), n)
            k = np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
            frac = (k + 0.5) / np.repeat(n, n)
            P = o + d[idx] / np.maximum(dist[idx], 1e-9)[:, None] * (frac * dist[idx])[:, None]
            keep = ~hit[idx] | ((dist[idx] * (1 - frac)) > self.res * 1.0)
            r, c = self.cell(P[keep])
            ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
            flat = np.unique(r[ok] * self.w + c[ok])
            self.L.flat[flat] -= L_MISS
            self.seen.flat[flat] = t
        if hit.any():
            r, c = self.cell(E[hit])
            ok = (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)
            flat = np.unique(r[ok] * self.w + c[ok])
            self.L.flat[flat] += L_HIT
            self.seen.flat[flat] = t
        np.clip(self.L, L_MIN, L_MAX, out=self.L)
        self.L[self.locked] = np.maximum(self.L[self.locked], L_PRIOR_OCC)

    def mark_body(self, x, y, radius=0.15):
        """the body has been here: free."""
        r0, c0 = self.cell(np.array([x, y]))
        k = int(math.ceil(radius / self.res))
        rr, cc = np.mgrid[r0 - k:r0 + k + 1, c0 - k:c0 + k + 1]
        ok = (rr >= 0) & (rr < self.h) & (cc >= 0) & (cc < self.w) & ((rr - r0) ** 2 + (cc - c0) ** 2 <= k * k)
        self.L[rr[ok], cc[ok]] = np.minimum(self.L[rr[ok], cc[ok]], -2.0)

    # ------------------------------------------------------------ experience
    def _visit(self, k):
        if k == self._last_node:
            return
        self._last_node = k
        self.visits[k] += 1
        if self.danger[k]:
            self.clear[k] += 1
            if self.clear[k] >= CLEAR_PASSES:
                self.danger[k], self.clear[k], self.kind[k] = False, 0, 0
                self.events.append(dict(kind="danger_cleared", node=list(map(int, k))))

    def mark_path(self, a, b):
        steps = max(1, int(math.ceil(math.dist(a[:2], b[:2]) / (self.sp / 2))))
        for i in range(steps + 1):
            f = i / steps
            k = self.node(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
            if k is not None:
                self._visit(k)
        self.mark_body(b[0], b[1])

    def _set_danger(self, k, kind):
        self.danger[k], self.clear[k], self.kind[k] = True, 0, kind
        if k == self._last_node:
            self._last_node = None

    def mark_stuck(self, pose, t, ahead=0.25):
        x, y, yaw = pose
        marked = []
        for tx, ty in ((x, y), (x + ahead * math.cos(yaw), y + ahead * math.sin(yaw))):
            k = self.node(tx, ty)
            if k is not None and k not in marked:
                self._set_danger(k, 1)
                marked.append(k)
        self.events.append(dict(t=round(t, 2), kind="stuck", pose=[round(v, 3) for v in pose],
                                nodes=[list(map(int, k)) for k in marked]))
        return marked

    def mark_trapped(self, pose, t, radius=0.4):
        x, y = pose[0], pose[1]
        ci, cj = self.node(x, y) or (None, None)
        if ci is None:
            return 0
        r = int(math.ceil(radius / self.sp))
        n = 0
        for i in range(ci - r, ci + r + 1):
            for j in range(cj - r, cj + r + 1):
                if 0 <= i < self.nh and 0 <= j < self.nw:
                    cx, cy = self.node_xy((i, j))
                    if math.hypot(cx - x, cy - y) <= radius + 1e-9 and self.kind[i, j] != 1:
                        self._set_danger((i, j), 2)
                        n += 1
        self.events.append(dict(t=round(t, 2), kind="fell", pose=[round(v, 3) for v in pose[:2]], nodes=n))
        return n

    def near(self):
        d = self.danger
        p = np.pad(d, 1)
        nb = np.zeros_like(d)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    nb |= p[1 + di:1 + di + d.shape[0], 1 + dj:1 + dj + d.shape[1]]
        return nb & ~d

    def _upsample(self, m):
        k = int(round(self.sp / self.res))
        return np.kron(m, np.ones((k, k), m.dtype))[:self.h, :self.w]

    # ------------------------------------------------------------ output
    def grid(self):
        """OccupancyGrid data (row 0 = min y), int8."""
        out = np.full((self.h, self.w), -1, np.int8)
        out[self.L < L_FREE] = 0
        out[self.L > L_OCC] = 100
        free = out == 0
        dn = self._upsample(self.danger)
        nr = self._upsample(self.near())
        out[free & nr] = NEAR_COST
        out[free & dn] = DANGER_COST
        return out

    def experience_grid(self):
        """for visualisation: 0 unknown, 30 safe, 60 near, 100 danger (same grid as grid())."""
        e = np.zeros((self.nh, self.nw), np.int8)
        e[self.visits > 0] = 30
        e[self.near()] = 60
        e[self.danger] = 100
        return self._upsample(e)

    def stats(self):
        g = self.grid()
        changed = (np.sign(self.L - L_OCC) != np.sign(self.prior - L_OCC)) & (np.abs(self.L) > 0.7)
        return dict(occupied=int((g == 100).sum()), free=int((g == 0).sum()), unknown=int((g == -1).sum()),
                    changed_vs_prior=int(changed.sum()), danger_nodes=int(self.danger.sum()),
                    safe_nodes=int((self.visits > 0).sum()))

    # ------------------------------------------------------------ persistence
    def save(self, path):
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, L=self.L, seen=self.seen, visits=self.visits, danger=self.danger, clear=self.clear,
                            kind=self.kind, meta=np.array([self.res, self.ox, self.oy, self.sp]))
        os.replace(tmp, path)
        with open(path.replace(".npz", "_events.json"), "w") as f:
            json.dump(self.events, f)

    def load(self, path):
        if not os.path.exists(path):
            return False
        z = np.load(path)
        if z["L"].shape != self.L.shape or not np.allclose(z["meta"], [self.res, self.ox, self.oy, self.sp]):
            return False
        self.L, self.seen = z["L"], z["seen"]
        self.visits, self.danger, self.clear, self.kind = z["visits"], z["danger"], z["clear"], z["kind"]
        return True
