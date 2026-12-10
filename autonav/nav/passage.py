"""Doorway ("passage") perception from the robot's own range sensors + a small passage memory.

The robot accumulates range hits in the obstacle height band (L1 points 5-50 cm, the 2D scan, depth-camera points)
into a 5 cm hit grid in the map frame. A doorway is a short narrow section of free space with wider space on both
sides. Given the global plan it is found by measuring the free width perpendicular to the path, then refined by
the "shortest chord" through the opening: the chord across the opening is the door axis u (jamb to jamb), its
length the clear width, its midpoint the centre; the passage normal n is perpendicular to u (oriented along the
path). Pure numpy (runs in the ROS container and offline).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class HitGrid:
    def __init__(self, res=0.05, half=40.0, min_hits=2):
        self.res, self.half, self.min_hits = res, half, min_hits
        n = int(2 * half / res)
        self.cnt = np.zeros((n, n), np.int16)

    def idx(self, xy):
        ij = np.floor((np.asarray(xy, float) + self.half) / self.res).astype(int)
        return ij

    def add(self, xy):
        if len(xy) == 0:
            return
        ij = self.idx(xy)
        n = self.cnt.shape[0]
        ok = (ij >= 0).all(1) & (ij < n).all(1)
        ij = ij[ok]
        np.add.at(self.cnt, (ij[:, 1], ij[:, 0]), 1)
        np.minimum(self.cnt, 1000, out=self.cnt)

    def occ(self, x, y):
        i, j = int((x + self.half) / self.res), int((y + self.half) / self.res)
        if not (0 <= i < self.cnt.shape[1] and 0 <= j < self.cnt.shape[0]):
            return True
        return self.cnt[j, i] >= self.min_hits

    def cast(self, p, d, max_d=1.5, step=0.025):
        """distance from p along unit d to the first occupied cell (inf if none within max_d)."""
        k = step
        while k <= max_d:
            if self.occ(p[0] + d[0] * k, p[1] + d[1] * k):
                return k
            k += step
        return math.inf


class MaskGrid(HitGrid):
    """offline stand-in: a boolean obstacle image with the occupancy.png pixel convention."""

    def __init__(self, mask, meta):
        self.m, self.s, self.mn, self.mx = mask, meta["scale"], meta["min"], meta["max"]

    def occ(self, x, y):
        r, c = int((-y - self.mn[1]) / self.s), int((x + self.mx[0]) / self.s)
        if not (0 <= r < self.m.shape[0] and 0 <= c < self.m.shape[1]):
            return True
        return bool(self.m[r, c])


@dataclass
class Door:
    center: np.ndarray
    u: np.ndarray  # axis, jamb to jamb
    n: np.ndarray  # passage normal (along the direction of travel)
    width: float
    jambs: tuple = ()
    s: float = 0.0  # arc length along the path from the robot
    length: float = 0.0  # extent of the narrow section along n (door frame / short channel)

    def to_dict(self):
        return dict(center=[round(float(v), 3) for v in self.center], u=[round(float(v), 3) for v in self.u],
                    n=[round(float(v), 3) for v in self.n], width=round(float(self.width), 3),
                    jambs=[[round(float(v), 3) for v in j] for j in self.jambs], s=round(float(self.s), 2),
                    length=round(float(self.length), 2))

    def entry(self):  # where the narrow section starts, on the midline, coming along n
        return self.center - self.n * self.length / 2

    def exit(self):
        return self.center + self.n * self.length / 2


def refine(grid, c0, n_hint=None, iters=2, max_half=0.9):
    """shortest chord through the opening around c0 -> Door (or None if not enclosed by two jambs)."""
    c = np.asarray(c0, float)
    best = None
    for _ in range(iters):
        best = None
        for ang in np.radians(np.arange(0, 180, 2)):
            d = np.array([math.cos(ang), math.sin(ang)])
            a, b = grid.cast(c, d, max_half), grid.cast(c, -d, max_half)
            if math.isfinite(a) and math.isfinite(b) and (best is None or a + b < best[0]):
                best = (a + b, d, a, b)
        if best is None:
            return None
        w, d, a, b = best
        c = c + d * (a - b) / 2  # recentre between the jambs
    w, u, a, b = best
    n = np.array([-u[1], u[0]])
    if n_hint is not None and float(n @ np.asarray(n_hint)) < 0:
        n = -n
    # extent of the narrow section along n (thick door frames, a short channel behind the door)
    ext = []
    for sg in (1, -1):
        k = 0.0
        while k < 1.5:
            q = c + sg * (k + 0.05) * n
            if grid.cast(q, u, max_half) + grid.cast(q, -u, max_half) > w + 0.12:
                break
            k += 0.05
        ext.append(k)
    if max(ext) >= 1.5:
        return None  # a corridor, not a door
    c = c + n * (ext[0] - ext[1]) / 2
    L = ext[0] + ext[1]
    # open on both sides beyond the narrow section
    f, r = grid.cast(c + n * L / 2, n, 1.2), grid.cast(c - n * L / 2, -n, 1.2)
    if min(f, r) < 0.4:
        return None
    return Door(center=c, u=u, n=n, width=w, jambs=(c + u * w / 2, c - u * w / 2), length=L)


def detect_on_path(grid, path, max_s=3.0, step=0.05, w_max=0.9, short=1.0, wider=0.2):
    """first doorway along a path (N x 2, starting at the robot) within max_s metres, or None."""
    P = np.asarray(path, float)
    if len(P) < 3:
        return None
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    S = np.arange(0, min(max_s + 1.0, s[-1]), step)
    if len(S) < 10:
        return None
    Q = np.stack([np.interp(S, s, P[:, 0]), np.interp(S, s, P[:, 1])], 1)
    W = np.full(len(S), math.inf)
    T = np.zeros((len(S), 2))
    k = 4
    for i in range(len(S)):
        t = Q[min(i + k, len(S) - 1)] - Q[max(i - k, 0)]
        t = t / (np.linalg.norm(t) + 1e-9)
        T[i] = t
        m = np.array([-t[1], t[0]])
        a, b = grid.cast(Q[i], m, 1.0), grid.cast(Q[i], -m, 1.0)
        W[i] = a + b
    for i in np.argsort(W):
        if not (W[i] < w_max) or S[i] > max_s:
            continue
        narrow = W < W[i] + 0.15
        j0 = i
        while j0 > 0 and narrow[j0 - 1]:
            j0 -= 1
        j1 = i
        while j1 < len(S) - 1 and narrow[j1 + 1]:
            j1 += 1
        if S[j1] - S[j0] > short:
            continue  # long narrow section = corridor
        before = W[max(0, j0 - int(0.8 / step)):max(0, j0 - int(0.15 / step)) + 1]
        after = W[j1 + int(0.15 / step):j1 + int(0.8 / step) + 1]
        if len(before) == 0 or len(after) == 0:
            continue
        if before.max() < W[i] + wider or after.max() < W[i] + wider:
            continue
        d = refine(grid, Q[i], n_hint=T[i])
        if d is None:
            continue
        d.s = float(S[i])
        return d
    return None


@dataclass
class Passage:
    center: list
    u: list
    width: float
    n_seen: int = 1
    n_passed: int = 0
    n_stuck: int = 0
    widths: list = field(default_factory=list)


class PassageMemory:
    def __init__(self, match=0.4):
        self.items: list[Passage] = []
        self.match = match

    def update(self, door: Door):
        for p in self.items:
            if math.dist(p.center, door.center) < self.match:
                p.n_seen += 1
                p.widths.append(round(float(door.width), 3))
                k = min(p.n_seen, 10)
                p.center = [(pc * (k - 1) + float(dc)) / k for pc, dc in zip(p.center, door.center)]
                p.width = float(np.median(p.widths))
                return p
        p = Passage(center=[float(v) for v in door.center], u=[float(v) for v in door.u], width=float(door.width),
                    widths=[round(float(door.width), 3)])
        self.items.append(p)
        return p

    def to_list(self):
        return [dict(center=[round(v, 3) for v in p.center], u=[round(v, 3) for v in p.u], width=round(p.width, 3),
                     n_seen=p.n_seen, n_passed=p.n_passed, n_stuck=p.n_stuck) for p in self.items]
