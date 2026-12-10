#!/usr/bin/env python3
"""Evaluate a point-goal navigation run: metrics per distance bin, failure reasons, trajectory plots, and
time-synchronised clips  [follow cam | head RGB | top-down map]  for one success and one failure.

    .venv/bin/python -m autonav.pointnav.evaluate --scene 840873 --igs data/InteriorGS/0016_840873
"""
from __future__ import annotations

import argparse
import base64
import zlib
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
        nav_map = f"data/pointnav/{igs.rstrip('/').split('_')[-1]}/map.pgm"  # the (corrected) GT map Nav2 uses
        if os.path.exists(nav_map):
            occ = np.array(Image.open(nav_map))
        self.s, self.mn, self.mx = self.meta["scale"], self.meta["min"], self.meta["max"]
        self.H, self.W = occ.shape
        img = np.full((self.H, self.W, 3), 200, np.uint8)
        img[occ == 255] = (255, 255, 255)
        img[occ == 0] = (60, 60, 60)
        self.base = img
        self.free = occ == 255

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


class CostLog:
    """costmaps.jsonl recorded by the runner: local / global costmap (OccupancyGrid 0-100, -1) and /scan_l1."""

    def __init__(self, path):
        import bisect  # noqa: F401
        self.rec = {"local": [], "global": [], "scan_l1": [], "experience": []}
        if os.path.exists(path):
            for ln in open(path):
                try:
                    r = json.loads(ln)
                except Exception:  # noqa: BLE001
                    continue
                self.rec.setdefault(r["kind"], []).append(r)
        for k in self.rec:
            self.rec[k].sort(key=lambda r: r["t"])
        self.ts = {k: [r["t"] for r in v] for k, v in self.rec.items()}
        self.odom_tf = None  # map <- odom = robot spawn pose (bridge), for logs recorded without the tf
        sim_log = os.path.join(os.path.dirname(path), "sim.log")
        if os.path.exists(sim_log):
            import re
            for ln in open(sim_log):
                m = re.search(r"spawn=\(([-\d.]+),([-\d.]+),([-\d.]+)deg\)", ln)
                if m:
                    self.odom_tf = [float(m.group(1)), float(m.group(2)), math.radians(float(m.group(3)))]
                    break
        self._cache = {}

    def __bool__(self):
        return bool(self.rec["local"] or self.rec["global"])

    def get(self, kind, t, max_age=5.0):
        import bisect
        i = bisect.bisect_right(self.ts.get(kind, []), t) - 1
        if i < 0:
            return None
        r = self.rec[kind][i]
        if kind == "local" and t - r["t"] > max_age:
            return None
        if kind == "scan_l1":
            return r if t - r["t"] <= max_age else None
        key = (kind, i)
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            g = np.frombuffer(zlib.decompress(base64.b64decode(r["data"])), np.int8).reshape(r["h"], r["w"])
            self._cache[key] = (r, g)
        return self._cache[key]


def cost_colors(g):
    """OccupancyGrid costs -> BGR + alpha: inflation gradient (yellow -> orange), inscribed 99 (orange-red),
    lethal 100 (red), unknown/free transparent."""
    v = g.astype(np.int16)
    rgb = np.zeros(g.shape + (3,), np.uint8)
    a = np.zeros(g.shape, np.float32)
    inf = (v > 0) & (v < 99)
    f = (v[inf] / 98.0).astype(np.float32)
    rgb[inf] = np.stack([(40 * (1 - f)), (230 - 130 * f), (255 * np.ones_like(f))], 1).astype(np.uint8)
    a[inf] = 0.2 + 0.4 * f
    rgb[v == 99] = (0, 80, 255)
    a[v == 99] = 0.75
    rgb[v == 100] = (0, 0, 200)
    a[v == 100] = 0.85
    return rgb, a


def grid_to_px_affine(mv, rec, tf=None):
    """2x3 affine: costmap cell (col j, row i; row 0 = min y of the grid) -> occupancy pixel (col, row)."""
    x0, y0, th = tf if tf else (0.0, 0.0, 0.0)
    c, s_ = math.cos(th), math.sin(th)
    res = rec["res"]
    # grid -> costmap frame: (ox + (j+0.5) res, oy + (i+0.5) res); -> map: R(th) p + (x0, y0)
    A = np.array([[c * res, -s_ * res], [s_ * res, c * res]])
    b = np.array([c * (rec["ox"] + 0.5 * res) - s_ * (rec["oy"] + 0.5 * res) + x0,
                  s_ * (rec["ox"] + 0.5 * res) + c * (rec["oy"] + 0.5 * res) + y0])
    # map -> occupancy pixel: col = (x + mx0)/s - 0.5, row = (-y - mn1)/s - 0.5
    M = np.array([[1 / mv.s, 0], [0, -1 / mv.s]])
    m0 = np.array([mv.mx[0] / mv.s - 0.5, -mv.mn[1] / mv.s - 0.5])
    return np.hstack([M @ A, (M @ b + m0)[:, None]])


def overlay_grid(img, mv, rec, g, alpha_scale=1.0, tf=None):
    """blend a costmap (any frame given by tf = map <- costmap frame (x, y, yaw)) onto the occupancy-pixel image."""
    rgb, a = cost_colors(g)
    A = grid_to_px_affine(mv, rec, tf)
    H, W = img.shape[:2]
    rgb_w = cv2.warpAffine(rgb, A, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    a_w = cv2.warpAffine(a, A, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    al = (a_w * alpha_scale * mv.free)[..., None]  # only on free map cells: walls stay grey
    img[:] = (img.astype(np.float32) * (1 - al) + rgb_w.astype(np.float32) * al).astype(np.uint8)


def overlay_experience(img, mv, rec, g):
    if abs(rec["res"] - mv.s) > 1e-6:
        return
    col0 = int(round((rec["ox"] + mv.mx[0]) / mv.s))
    row_top = int(round((-(rec["oy"] + rec["h"] * rec["res"]) - mv.mn[1]) / mv.s))
    e = np.flipud(g)
    H, W = img.shape[:2]
    r0, c0 = max(0, row_top), max(0, col0)
    r1, c1 = min(H, row_top + e.shape[0]), min(W, col0 + e.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    sub = e[r0 - row_top:r1 - row_top, c0 - col0:c1 - col0]
    view = img[r0:r1, c0:c1]
    for val, col, al in ((30, (150, 230, 150), 0.35), (60, (200, 150, 255), 0.5), (100, (180, 0, 180), 0.7)):
        m = (sub == val) & mv.free[r0:r1, c0:c1]
        view[m] = (view[m] * (1 - al) + np.array(col) * al).astype(np.uint8)


FOOT = (0.34, 0.19)


def footprint_pts(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * lx - s * ly, y + s * lx + c * ly) for lx, ly in
            ((FOOT[0], FOOT[1]), (FOOT[0], -FOOT[1]), (-FOOT[0], -FOOT[1]), (-FOOT[0], FOOT[1]))]


def map_panel(mv, run, t, size=(640, 480), costlog=None):
    if costlog:
        return nav_panel(mv, run, t, costlog)
    return _map_panel(mv, run, t, size)


def nav_panel(mv, run, t, costlog, size=(960, 480)):
    """[global map + global costmap + local costmap window + plan + trajectory + scan | zoomed local view]"""
    W, H = size
    out = np.full((H, W, 3), 255, np.uint8)
    # composite at occupancy-pixel resolution
    comp = mv.base.copy()
    gl = costlog.get("global", t)
    if gl is not None:
        overlay_grid(comp, mv, gl[0], gl[1], 0.8)
    ex = costlog.get("experience", t, max_age=1e9)
    if ex is not None:  # nav memory experience: SAFE (driven) light green, NEAR pink, DANGER magenta
        overlay_experience(comp, mv, ex[0], ex[1])
    lc = costlog.get("local", t)
    lc_tf = None
    if lc is not None:
        lc_tf = lc[0].get("tf") or costlog.odom_tf
        overlay_grid(comp, mv, lc[0], lc[1], 1.0, tf=lc_tf)
    tr = [p for p in run["traj"] if p[0] <= t]
    pose = tr[-1][1:] if tr else None
    sc = costlog.get("scan_l1", t)
    scan_w = []
    if sc is not None and pose is not None:
        # scan is in base_footprint at (about) the pose of its time stamp
        tp = [p for p in run["traj"] if p[0] <= sc["t"]]
        px_, py_, pyaw = (tp[-1][1:] if tp else pose)
        for a, r in zip(sc["a"], sc["r"]):
            scan_w.append((px_ + r * math.cos(pyaw + a), py_ + r * math.sin(pyaw + a)))
    # --- left: whole map
    LW, oy = 600, 70
    S = min(LW / mv.W, (H - oy) / mv.H)
    big = cv2.resize(comp, (int(mv.W * S), int(mv.H * S)), interpolation=cv2.INTER_NEAREST)
    out[oy:oy + big.shape[0], :big.shape[1]] = big

    def P(x, y):
        c, r = mv.px(x, y)
        return int((c + 0.5) * S), int((r + 0.5) * S) + oy

    _draw_vectors(out, P, run, t, tr, scan_w, 1)
    if lc is not None:  # local costmap outline (rotated into the map frame)
        r = lc[0]
        x0, y0, th = lc_tf or (0.0, 0.0, 0.0)
        cs = [(r["ox"], r["oy"]), (r["ox"] + r["w"] * r["res"], r["oy"]), (r["ox"] + r["w"] * r["res"], r["oy"] + r["h"] * r["res"]),
              (r["ox"], r["oy"] + r["h"] * r["res"])]
        pts = np.array([P(x0 + math.cos(th) * a - math.sin(th) * b, y0 + math.sin(th) * a + math.cos(th) * b) for a, b in cs],
                       np.int32)
        cv2.polylines(out, [pts], True, (120, 120, 120), 1)
    # --- right: zoomed local view (3.2 m x 3.2 m around the robot, north up)
    IW = 340
    ix0, iy0 = W - IW - 10, 70
    if pose is not None:
        half = 1.6
        Z = IW / (2 * half / mv.s)
        cx, cy = mv.px(pose[0], pose[1])
        c0, r0 = int(cx - half / mv.s), int(cy - half / mv.s)
        n = int(2 * half / mv.s)
        crop = np.full((n, n, 3), 200, np.uint8)
        a0, b0 = max(0, r0), max(0, c0)
        a1, b1 = min(mv.H, r0 + n), min(mv.W, c0 + n)
        if a1 > a0 and b1 > b0:
            crop[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = comp[a0:a1, b0:b1]
        zoom = cv2.resize(crop, (IW, IW), interpolation=cv2.INTER_NEAREST)
        out[iy0:iy0 + IW, ix0:ix0 + IW] = zoom

        def Q(x, y):
            c, r = mv.px(x, y)
            return int((c + 0.5 - c0) * Z) + ix0, int((r + 0.5 - r0) * Z) + iy0

        sub = out[iy0:iy0 + IW, ix0:ix0 + IW]  # draw clipped to the inset
        tmp = out.copy()
        _draw_vectors(tmp, Q, run, t, tr, scan_w, 3)
        out[iy0:iy0 + IW, ix0:ix0 + IW] = tmp[iy0:iy0 + IW, ix0:ix0 + IW]
        del sub
        cv2.rectangle(out, (ix0, iy0), (ix0 + IW - 1, iy0 + IW - 1), (80, 80, 80), 1)
        cv2.putText(out, "local view 3.2 x 3.2 m", (ix0, iy0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1,
                    cv2.LINE_AA)
    # legend
    ly = iy0 + IW + 18
    for i, (col, txt) in enumerate((((0, 0, 200), "live obstacle"), ((0, 80, 255), "inscribed"), ((40, 180, 255), "inflation"),
                                    ((255, 140, 0), "global plan"), ((40, 160, 40), "trajectory"),
                                    ((0, 0, 255), "L1 scan"), ((200, 0, 200), "passage"),
                                    ((150, 230, 150), "driven (safe)"), ((180, 0, 180), "danger"))):
        x = ix0 + (i % 4) * 88
        y = ly + (i // 4) * 18
        cv2.rectangle(out, (x, y - 9), (x + 10, y + 1), col, -1)
        cv2.putText(out, txt, (x + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA)
    _header(out, run, t, tr)
    return out


def _draw_vectors(img, P, run, t, tr, scan_w, k):
    plans = [p for p in run["plans"] if p["t"] <= t]
    if plans:
        pl = [P(*q) for q in plans[-1]["pts"]]
        for a, b in zip(pl, pl[1:]):
            cv2.line(img, a, b, (255, 140, 0), 1 + k // 2)
    for a, b in zip(tr, tr[1:]):
        cv2.line(img, P(a[1], a[2]), P(b[1], b[2]), (40, 160, 40), 1 + k // 2)
    for x, y in scan_w:
        cv2.circle(img, P(x, y), max(1, k - 1), (0, 0, 255), -1)
    dv = [e for e in run.get("doors", []) if e["t"] <= t]
    if dv:
        d = dv[-1]["door"]
        j0, j1 = P(*d["jambs"][0]), P(*d["jambs"][1])
        cv2.line(img, j0, j1, (200, 0, 200), 1 + k)
        c, n, L = np.array(d["center"]), np.array(d["n"]), max(d.get("length", 0.0), 0.1)
        cv2.arrowedLine(img, P(*(c - n * (L / 2 + 0.6))), P(*(c + n * (L / 2 + 0.45))), (150, 0, 120), 1,
                        tipLength=0.15)
    cv2.circle(img, P(*run["start"][:2]), 2 + k, (200, 120, 0), -1)
    cv2.drawMarker(img, P(*run["goal"]), (0, 0, 230), cv2.MARKER_STAR, 8 + 4 * k, 2)
    if tr:
        x, y, yaw = tr[-1][1:]
        fp = np.array([P(*q) for q in footprint_pts(x, y, yaw)], np.int32)
        cv2.polylines(img, [fp], True, (0, 0, 0), 1 + k // 2)
        cv2.arrowedLine(img, P(x, y), P(x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw)), (0, 0, 0), 1 + k // 2,
                        tipLength=0.3)


def _header(img, run, t, tr):
    state = "navigating"
    for s in run["states"]:
        if s["t"] <= t:
            state = s["s"]
    if t >= run["t_end"]:
        state = run["result"]
    dist = math.hypot(tr[-1][1] - run["goal"][0], tr[-1][2] - run["goal"][1]) if tr else float("nan")
    cv2.putText(img, f"episode {run['id']}  ({run['bin']} m, L={run['shortest_m']} m)", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"t={t - run['t_start']:5.1f}s  to goal {dist:4.2f} m  state: {state}", (8, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 180) if state in ("recovering", "timeout", "stuck") else (0, 0, 0),
                1, cv2.LINE_AA)
    dv = [e for e in run.get("doors", []) if e["t"] <= t]
    if dv:
        d = dv[-1]
        cv2.putText(img, f"passage {d['phase']}  clear width {d['door']['width']:.2f} m", (8, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 0, 120), 1, cv2.LINE_AA)


def _map_panel(mv, run, t, size=(640, 480)):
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


def make_clip(video, mv, run, out_path, speed=2, costlog=None):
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
        panel = map_panel(mv, run, t, costlog=costlog)
        frame = np.concatenate([follow, rgb, panel], axis=1)
        if wr is None:
            wr = _writer(out_path)
        wr.append_data(frame[:, :, ::-1])
    if wr is not None:
        wr.close()
    return wr is not None


def make_full_video(video, mv, runs, out_path, speed=2, costlog=None):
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
        frame = np.concatenate([f[:, 1280:1920], rgb, map_panel(mv, runs[k], t, costlog=costlog)], axis=1)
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
    costlog = CostLog(f"{out}/costmaps.jsonl")
    succ = sorted([r for r in rows if r["result"] == "success"], key=lambda r: -r["shortest_m"])[:a.clips]
    fail = sorted([r for r in rows if r["result"] != "success"], key=lambda r: ("stuck" not in r["reason"], -r["shortest_m"]))[:a.clips]
    for tag, R in (("success", succ), ("failure", fail)):
        for r in R:
            path = f"{out}/clips/{tag}_ep{r['id']:02d}.mp4"
            if make_clip(video, mv, r, path, costlog=costlog):
                print("clip:", path)
    if make_full_video(video, mv, rows, f"{out}/clips/all_episodes_2x.mp4", costlog=costlog):
        print("full video:", f"{out}/clips/all_episodes_2x.mp4")


if __name__ == "__main__":
    main()
