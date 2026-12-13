#!/usr/bin/env python3
"""L0 structure: floor, ceiling and wall planes on the fused point cloud, with gravity (+z) known, fixed first and
removed before any object grouping.

  * normals: PCA over 32 neighbours on a 5 cm downsample (recorded walls are a few voxels thick).
  * floor: peak of the height histogram of horizontal points (|n_z| > 0.85) below 0.6 m; floor = horizontal points
    within 4 cm of it plus everything below it. ceiling: same above 1.8 m (horizontal points at every significant
    peak, so lowered ceilings count), plus everything above the main ceiling peak.
  * walls: vertical points (|n_z| < 0.15) vote in a (normal azimuth 1 deg, offset 2 cm) Hough space; planes are
    taken greedily from the strongest bin (inliers: azimuth within 8 deg, offset within 5 cm), split into connected
    in-plane segments (5 cm grid), and a segment is a wall if it is large (>= 1.0 m2) and tall (z span >= 1.5 m, or >= 1.0 m when
    hardly any of it is inside object masks: walls partly hidden behind furniture).
  * semantic lock: a wall segment whose points lie inside SAM 3 object masks in > 50 % of the frames that see them
    is a furniture front (tall wardrobe / kitchen run), not a wall; inside accepted wall segments points with such a
    high object-mask ratio stay too (pictures, flush cabinets). Points mostly inside door / window masks are structure.
Output: outputs/objects/<scene>/l0/structure.npz (label per point: 0 object candidate, 1 floor, 2 ceiling, 3 wall,
4 door/window, 5 below floor) + summary json.

    .venv/bin/python -m autonav.objects.l0 --scene 0016
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from autonav.objects.scene import Scene

OBJ_RATIO = 0.5


def normals(P, k=32, cell=0.05):
    """PCA normals on a 5 cm downsample (k neighbours, ~0.15 m radius; recorded surfaces are a few voxels thick),
    copied to every point of the cell"""
    key = np.floor(P / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    C = np.zeros((len(uk), 3))
    np.add.at(C, inv, P)
    C /= np.bincount(inv)[:, None]
    _, nn = cKDTree(C).query(C, k=k, workers=-1)
    out = np.zeros_like(C)
    for s in range(0, len(C), 500000):
        Q = C[nn[s:s + 500000]]
        Q = Q - Q.mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
        out[s:s + 500000] = v[:, :, 0]
    return out[inv]


def mask_ratios(sc: Scene):
    """per point: frames seen, frames inside an object mask, frames inside a door / window mask"""
    info = sc.masks()
    N = len(sc.points)
    seen = np.zeros(N, np.int32)
    obj = np.zeros(N, np.int32)
    dw = np.zeros(N, np.int32)
    for f, name in enumerate(sc.names):
        px = np.asarray(sc.pix[f])
        v = px >= 0
        u = np.unique(px[v])
        seen[u] += 1
        ms = info.get(name)
        if not ms:
            continue
        lab = sc.label(f)
        objm = np.zeros(256, bool)
        dwm = np.zeros(256, bool)
        for mid, m in ms.items():
            top = max(m["concepts"], key=m["concepts"].get)
            lvl = sc.vocab.get(top, {}).get("level", "item")
            (dwm if lvl == "structure" else objm)[mid] = True
        o = v & objm[lab]
        obj[np.unique(px[o])] += 1
        d = v & dwm[lab]
        dw[np.unique(px[d])] += 1
    return seen, obj, dw


def peaks(z, lo, hi, bin_=0.01, min_frac=0.2):
    h, e = np.histogram(z, bins=np.arange(lo, hi + bin_, bin_))
    if h.max() == 0:
        return []
    hs = ndimage.uniform_filter1d(h.astype(float), 3)
    out = []
    for i in range(1, len(hs) - 1):
        if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] >= min_frac * hs.max():
            out.append((float(e[i] + bin_ / 2), float(hs[i])))
    # merge peaks closer than 5 cm
    out.sort()
    m = []
    for z_, c in out:
        if m and z_ - m[-1][0] < 0.05:
            if c > m[-1][1]:
                m[-1] = (z_, c)
        else:
            m.append((z_, c))
    return m


def walls(P, N, cand, log):
    idx = np.where(cand)[0]
    th = np.degrees(np.arctan2(N[idx, 1], N[idx, 0])) % 180.0
    nx_, ny_ = np.cos(np.radians(th)), np.sin(np.radians(th))
    remaining = np.ones(len(idx), bool)
    segs = []
    fails = 0
    for it in range(80):
        r = np.where(remaining)[0]
        if len(r) < 2000:
            break
        d = P[idx[r], 0] * nx_[r] + P[idx[r], 1] * ny_[r]
        H, te, de = np.histogram2d(th[r], d, bins=[np.arange(0, 181, 1.0), np.arange(d.min() - 0.02, d.max() + 0.04, 0.02)])
        H = ndimage.uniform_filter(H, size=(3, 3), mode="wrap")
        ti, di = np.unravel_index(np.argmax(H), H.shape)
        t0, d0 = te[ti] + 0.5, de[di] + 0.01
        n0 = np.array([np.cos(np.radians(t0)), np.sin(np.radians(t0))])
        dt = np.abs((th[r] - t0 + 90) % 180 - 90)
        dd = np.abs(P[idx[r], :2] @ n0 - d0)
        inl = r[(dt < 8) & (dd < 0.05)]
        if len(inl) < 1500:
            remaining[inl] = False
            fails += 1
            if fails > 10:
                break
            continue
        remaining[inl] = False
        # in-plane segments
        tvec = np.array([-n0[1], n0[0]])
        s = P[idx[inl], :2] @ tvec
        z = P[idx[inl], 2]
        gs, gz = np.floor((s - s.min()) / 0.05).astype(int), np.floor((z - z.min()) / 0.05).astype(int)
        G = np.zeros((gs.max() + 1, gz.max() + 1), bool)
        G[gs, gz] = True
        G = ndimage.binary_closing(G, np.ones((3, 3)))
        lab, n = ndimage.label(G, np.ones((3, 3)))
        pl = lab[gs, gz]
        for k in range(1, n + 1):
            sel = inl[pl == k]
            if len(sel) == 0:
                continue
            zz = P[idx[sel], 2]
            area = (lab == k).sum() * 0.0025
            segs.append(dict(pts=idx[sel], theta=float(t0), d=float(d0), zspan=float(np.percentile(zz, 98) - np.percentile(zz, 2)),
                             area=float(area), length=float(np.ptp(s[pl == k]))))
    log(f"walls: {len(segs)} vertical plane segments")
    return segs


def grow(P, N, lab, ratio, sg, seed):
    """recorded walls are a few cm thick and their normals noisy in places: take the remaining points of the plane
    band (6 cm) inside the segment's extent that lie within 10 cm of its accepted points"""
    if len(seed) == 0:
        return
    n0 = np.array([np.cos(np.radians(sg["theta"])), np.sin(np.radians(sg["theta"]))])
    lo, hi = P[seed].min(0) - 0.05, P[seed].max(0) + 0.05
    c = np.where((lab == 0) & np.all((P >= lo) & (P <= hi), 1) & (np.abs(N[:, 2]) < 0.5) & (ratio <= OBJ_RATIO))[0]
    c = c[np.abs(P[c, :2] @ n0 - sg["d"]) < 0.06]
    if len(c) == 0:
        return
    d, _ = cKDTree(P[seed]).query(P[c], distance_upper_bound=0.1)
    lab[c[np.isfinite(d)]] = 3


def run(sc: Scene, log=print):
    P = sc.points.astype(np.float64)
    N = normals(P)
    seen, obj, dw = mask_ratios(sc)
    ratio = obj / np.maximum(seen, 1)
    lab = np.zeros(len(P), np.uint8)
    hor = np.abs(N[:, 2]) > 0.85
    z = P[:, 2]
    fl = peaks(z[hor & (z < 0.6)], -0.5, 0.6)
    z_floor = max(fl, key=lambda t: t[1])[0] if fl else 0.0
    cl = [p for p in peaks(z[hor & (z > 1.8)], 1.8, 3.5, min_frac=0.15)]
    z_ceil = max(cl, key=lambda t: t[1])[0] if cl else 2.5  # everything above the main ceiling peak
    lab[(hor & (np.abs(z - z_floor) < 0.04)) | (z < z_floor + 0.02)] = 1
    lab[z < z_floor - 0.05] = 5
    ceil = (z > z_ceil - 0.03)
    for c, _ in cl:
        ceil |= hor & (np.abs(z - c) < 0.04)
    lab[ceil & (lab == 0)] = 2
    vert = (np.abs(N[:, 2]) < 0.15) & (lab == 0)
    segs = walls(P, N, vert, log)
    acc = rej_sem = 0
    for sg in segs:
        r = float(np.mean(ratio[sg["pts"]] > OBJ_RATIO))
        sg["obj_frac"] = r
        if sg["area"] >= 1.0 and (sg["zspan"] >= 1.5 or (sg["zspan"] >= 1.0 and r <= 0.1)):
            if r > 0.5:
                sg["wall"] = False
                rej_sem += 1
                continue
            sg["wall"] = True
            acc += 1
            keep = sg["pts"][ratio[sg["pts"]] <= OBJ_RATIO]
            lab[keep] = 3
            grow(P, N, lab, ratio, sg, keep)
        else:
            sg["wall"] = False
    dwr = dw / np.maximum(seen, 1)
    lab[(lab == 0) & (dwr > 0.5) & (ratio < 0.3)] = 4
    out = os.path.join(sc.c["out"], "l0")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "structure.npz"), label=lab, normals=N.astype(np.float32), obj_ratio=ratio.astype(np.float32),
                        seen=seen)
    summ = dict(z_floor=z_floor, ceiling_peaks=cl, z_ceil=z_ceil, wall_segments=acc, rejected_as_furniture_front=rej_sem,
                counts={k: int((lab == i).sum()) for i, k in enumerate(["object", "floor", "ceiling", "wall", "door_window", "below_floor"])},
                segments=[{k: v for k, v in s.items() if k != "pts"} | dict(n=int(len(s["pts"]))) for s in segs if s["zspan"] >= 1.0])
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log(f"L0: floor z {z_floor:.2f}, ceiling peaks {[(round(c, 2), int(n)) for c, n in cl]}, {acc} wall segments, "
        f"{rej_sem} tall vertical segments kept as furniture fronts; {summ['counts']}")
    return lab, N, ratio


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    a = ap.parse_args()
    run(Scene(a.scene))
