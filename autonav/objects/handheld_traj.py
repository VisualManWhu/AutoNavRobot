#!/usr/bin/env python3
"""Hand-held camera trajectory for an InteriorGS scene (no robot): a person walking slowly through the walkable area
holding a phone at ~1.4 m, tilted 10-30 deg down, turning once around in every room-sized open spot (like the
iPhone recordings), for the 1.4 m viewpoint segmentation data (rendered by sim/handheld_render.py).

  * route (default): the dog run's own camera path in this scene, smoothed - same places, only the viewpoint
    changes; a slow 360 deg turn every 3 m of path. (--free_route: own route over the occupancy map:)
  * walkable: occupancy free cells with >= 0.35 m clearance (paths); look-around stations: cells with >= 0.6 m
    clearance, farthest-point sampled >= 1.8 m apart (one per room-sized open area).
  * order: greedy nearest station by walking distance from the spawn; path between stations: Dijkstra on the
    walkable grid with cost 1 / clearance (keeps to the middle of corridors and doors), smoothed.
  * camera: height 1.40 m +- 0.06 m (walking bob), pitch 20 +- 9 deg down (slow variation), heading = walking
    direction +- 25 deg sway; at each station a slow 360 deg turn. 0.4 m/s walking, 30 deg/s turning.
  * keyframes like the dog's recorder: a new one after >= DIST m or >= TURN deg; DIST / TURN scaled so that the
    keyframe count matches the dog run of the same scene.
Output: outputs/objects/handheld/<scene>/traj.json [{t, eye, target}]

    .venv/bin/python -m autonav.objects.handheld_traj --scene 0016
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import sys

import numpy as np
from scipy import ndimage

from autonav.objects.scene import OUT, Scene

sys.path.insert(0, "/home/admine/AutoNavRobot/sim")
os.environ.setdefault("AUTONAV_ROOT", "/home/admine/AutoNavRobot")
from interiorgs_utils import free_space_clearance, load_occupancy, occ_pixel_to_world, pick_spawn  # noqa: E402

V_WALK, W_TURN, DT = 0.4, np.radians(30), 0.1


def dijkstra(cost, start, goal):
    h, w = cost.shape
    dist = np.full((h, w), np.inf)
    prev = -np.ones((h, w, 2), int)
    dist[start] = 0
    pq = [(0.0, start)]
    nb = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if (r, c) == goal:
            break
        if d > dist[r, c]:
            continue
        for dr, dc in nb:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and np.isfinite(cost[rr, cc]):
                nd = d + cost[rr, cc] * (1.414 if dr and dc else 1.0)
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    prev[rr, cc] = (r, c)
                    heapq.heappush(pq, (nd, (rr, cc)))
    if not np.isfinite(dist[goal]):
        return None
    path = [goal]
    while path[-1] != start:
        path.append(tuple(prev[path[-1]]))
    return path[::-1]


def geodesic(walk, start):
    d = np.full(walk.shape, np.inf)
    d[start] = 0
    q = [start]
    for r, c in q:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < walk.shape[0] and 0 <= cc < walk.shape[1] and walk[rr, cc] and not np.isfinite(d[rr, cc]):
                d[rr, cc] = d[r, c] + 1
                q.append((rr, cc))
    return d


def build(scene_id, seed=0):
    occ, meta = load_occupancy(scene_id)
    s = meta["scale"]
    clr = free_space_clearance(occ, meta)
    walk = clr >= 0.35
    sx, sy, syaw, _, _ = pick_spawn(scene_id)
    cells = np.argwhere(walk)
    W = np.stack(occ_pixel_to_world(cells[:, 0], cells[:, 1], meta), 1)
    start = tuple(cells[np.argmin(np.linalg.norm(W - [sx, sy], axis=1))])
    lab, _ = ndimage.label(walk)
    walk &= lab == lab[start]
    reach = geodesic(walk, start)
    st_cand = np.argwhere((clr >= 0.6) & np.isfinite(reach))
    Wc = np.stack(occ_pixel_to_world(st_cand[:, 0], st_cand[:, 1], meta), 1)
    # farthest-point sampling of look-around stations
    chosen = [int(np.argmin(np.linalg.norm(Wc - [sx, sy], axis=1)))]
    dmin = np.linalg.norm(Wc - Wc[chosen[0]], axis=1)
    while dmin.max() >= 1.8:
        k = int(np.argmax(dmin))
        chosen.append(k)
        dmin = np.minimum(dmin, np.linalg.norm(Wc - Wc[k], axis=1))
    stations = [tuple(st_cand[k]) for k in chosen]
    # greedy order by walking distance
    order, cur, left = [stations[0]], stations[0], stations[1:]
    while left:
        g = geodesic(walk, cur)
        k = int(np.argmin([g[p] for p in left]))
        cur = left.pop(k)
        order.append(cur)
    cost = np.where(walk, 1.0 / np.maximum(clr, 0.05), np.inf)
    poses, t = [], 0.0
    rng = np.random.default_rng(seed)
    yaw = syaw
    ph = rng.uniform(0, 6.28, 3)

    def emit(x, y, yaw_):
        nonlocal t
        z = 1.40 + 0.06 * np.sin(2 * np.pi * t / 1.2 + ph[0]) * (1 if moving else 0.3)
        pitch = np.radians(20 + 9 * np.sin(2 * np.pi * t / 11 + ph[1]))
        eye = np.array([x, y, z])
        d = np.array([np.cos(yaw_) * np.cos(pitch), np.sin(yaw_) * np.cos(pitch), -np.sin(pitch)])
        poses.append(dict(t=round(t, 2), eye=eye.round(4).tolist(), target=(eye + d).round(4).tolist()))
        t += DT

    for i, st in enumerate(order):
        if i > 0:
            p = dijkstra(cost, order[i - 1], st)
            if p is None:
                continue
            P = np.stack(occ_pixel_to_world(np.array([q[0] for q in p]), np.array([q[1] for q in p]), meta), 1)
            P = ndimage.uniform_filter1d(P, 7, axis=0, mode="nearest")  # smooth the grid path
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            sc = np.concatenate([[0], np.cumsum(seg)])
            moving = True
            for dd in np.arange(0, sc[-1], V_WALK * DT):
                x, y = np.interp(dd, sc, P[:, 0]), np.interp(dd, sc, P[:, 1])
                a = np.interp(min(dd + 0.4, sc[-1]), sc, P[:, 0]) - x, np.interp(min(dd + 0.4, sc[-1]), sc, P[:, 1]) - y
                head = np.arctan2(a[1], a[0]) if np.hypot(*a) > 1e-3 else yaw
                want = head + np.radians(25) * np.sin(2 * np.pi * t / 7 + ph[2])
                dy = (want - yaw + np.pi) % (2 * np.pi) - np.pi
                yaw += np.clip(dy, -W_TURN * DT, W_TURN * DT)
                emit(x, y, yaw)
        x, y = occ_pixel_to_world(st[0], st[1], meta)
        moving = False
        for k in range(int(2 * np.pi / (W_TURN * DT))):  # look around once
            yaw += W_TURN * DT
            emit(float(x), float(y), yaw)
    return poses, len(order)


def from_dog(sc, seed=0, station_every=3.0):
    """same route as the dog run of this scene (its camera positions in time order, smoothed), walked by a person:
    keeps the comparison to the viewpoint only; a look-around every station_every m of path"""
    P = sc.T[:, :2, 3]
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) >= 0.1:
            keep.append(i)
    P = ndimage.uniform_filter1d(P[keep], 5, axis=0, mode="nearest")
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    sc_ = np.concatenate([[0], np.cumsum(seg)])
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, 3)
    poses, t, yaw = [], 0.0, None
    next_station = 0.0
    n_st = 0

    def emit(x, y, yaw_, moving):
        nonlocal t
        z = 1.40 + 0.06 * np.sin(2 * np.pi * t / 1.2 + ph[0]) * (1 if moving else 0.3)
        pitch = np.radians(20 + 9 * np.sin(2 * np.pi * t / 11 + ph[1]))
        eye = np.array([x, y, z])
        d = np.array([np.cos(yaw_) * np.cos(pitch), np.sin(yaw_) * np.cos(pitch), -np.sin(pitch)])
        poses.append(dict(t=round(t, 2), eye=eye.round(4).tolist(), target=(eye + d).round(4).tolist()))
        t += DT

    for dd in np.arange(0, sc_[-1], V_WALK * DT):
        x, y = np.interp(dd, sc_, P[:, 0]), np.interp(dd, sc_, P[:, 1])
        a = (np.interp(min(dd + 0.4, sc_[-1]), sc_, P[:, 0]) - x, np.interp(min(dd + 0.4, sc_[-1]), sc_, P[:, 1]) - y)
        head = np.arctan2(a[1], a[0]) if np.hypot(*a) > 1e-3 else (yaw or 0.0)
        if yaw is None:
            yaw = head
        want = head + np.radians(25) * np.sin(2 * np.pi * t / 7 + ph[2])
        dy = (want - yaw + np.pi) % (2 * np.pi) - np.pi
        yaw += np.clip(dy, -W_TURN * DT, W_TURN * DT)
        emit(x, y, yaw, True)
        if dd >= next_station:
            n_st += 1
            next_station += station_every
            for k in range(int(2 * np.pi / (W_TURN * DT))):
                yaw += W_TURN * DT
                emit(x, y, yaw, False)
    return poses, n_st


def select(poses, dist, turn):
    out, last = [], None
    for p in poses:
        e, tg = np.array(p["eye"]), np.array(p["target"])
        d = tg - e
        if last is not None:
            ang = np.degrees(np.arccos(np.clip(d @ last[1], -1, 1)))
            if np.linalg.norm(e - last[0]) < dist and ang < turn:
                continue
        out.append(p)
        last = (e, d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--free_route", action="store_true", help="own route over the occupancy map instead of the dog's")
    a = ap.parse_args()
    sc = Scene(a.scene)
    poses, n_st = from_dog(sc) if not a.free_route else build(sc.c["sid"])
    target = len(sc.names)
    lo, hi = 0.3, 10.0
    for _ in range(25):  # scale the keyframe thresholds to match the dog run's keyframe count
        m = (lo + hi) / 2
        k = len(select(poses, 0.15 * m, 10 * m))
        lo, hi = (m, hi) if k > target else (lo, m)
    kf = select(poses, 0.15 * m, 10 * m)
    out = os.path.join(OUT, "handheld", a.scene)
    os.makedirs(out, exist_ok=True)
    json.dump(dict(scene=sc.c["sid"], stations=n_st, dist=0.15 * m, turn=10 * m, n_poses=len(poses), keyframes=kf),
              open(os.path.join(out, "traj.json"), "w"))
    L = sum(np.linalg.norm(np.diff([p["eye"][:2] for p in poses], axis=0), axis=1))
    print(f"{a.scene}: {n_st} look-around stations, {L:.0f} m walked, {poses[-1]['t']:.0f} s, {len(kf)} keyframes "
          f"(dog run {target}; thresholds {0.15 * m:.2f} m / {10 * m:.1f} deg) -> {out}/traj.json")


if __name__ == "__main__":
    main()
