#!/usr/bin/env python3
"""L2 medium / small objects: hypothesis + multi-view free-space falsification.

1. seeds: every SAM 3 mask (frame, id) of a medium / small concept (not structure, not large furniture), scored by
     completeness  - not touching the image border (0.25), not occluded: few pixels of a 5 px ring outside the
                     contour are >= 0.15 m nearer than the mask (0.25)
     depth         - median distance 0.5-3 m (falls to 0 at 5 m) (0.15) and valid-depth ratio (0.10)
     viewpoint     - number of distinct surface orientations among its points (top + sides), up to 3 (0.10)
     stability     - same-concept mask overlapping in 3D in the neighbouring keyframes f+-1, f+-2 (0.15)
   processed best first. An accepted hypothesis marks the pixels it explains (its visible projection in every frame); a waiting seed is re-scored by its unexplained fraction and dropped when > 50 % is explained
   (explained-away queue). Every object records the frame / mask it started from.
2. hypothesis: gravity-aligned oriented box from the seed's 3D points (largest connected part, yaw by PCA), resting on
   a support: the highest horizontal surface under its footprint (floor, table / cabinet top), the wall behind it for
   wall-mounted concepts (picture frame, clock, mirror, ...), the ceiling for ceiling lights, and only the floor for
   floor-standing concepts (chair, stool, floor lamp ...; otherwise a chair back seed "stands" on its own seat).
   Unseen extent is completed with the concept's size prior: the thinner horizontal side becomes >= 0.6 x the wider
   (extended away from the camera), the longest side >= the vocabulary minimum; no generative model.
3. falsification, in every keyframe where the box is in view: per pixel ray the box spans [t_near, t_far];
   observed depth < t_near - m: occluded (ignored); inside [t_near - m, t_far + m] and above the support plane:
   support; beyond t_far + m, no return, or the support plane inside the footprint: free-space violation - the camera
   saw through the volume. Frame log-likelihood ratio = mean per-ray Bernoulli LLR of "object" (see-through
   probability tau = 0.7 porous concepts: chair, plant, lamp ...; 0.3 solid) vs "empty" (1 - 0.05), clipped to
   [-1.5, 1]; +0.3 when masks of the same concept cover the projection (> 30 %), -0.3 when other concepts do.
   Rejected if the sum < -3; accepted if not rejected, sum > 0 and >= 3 supporting views. A rejected / weak
   hypothesis with >= 3 supporting views is refitted once to the observed points inside it and tested again.
   Thin wall-mounted concepts: depth cannot falsify them, so mask agreement decides, with the same kind of LLR:
   per visible view a same-concept mask over the projection or not, "object" (detected with prob. 0.3) vs "bare
   wall" (false mask 0.02); accepted above +3, rejected below -3 (was: >= 40 % of the visible views, which rejected
   most pictures: SAM 3 finds a picture in ~30 % of the views that see it).
4. competition (fewer objects explaining more observations): an accepted hypothesis and a same-concept accepted
   neighbour are first tried as one box (solid concepts only if their observed parts touch; if it fits the concept's size prior and passes the falsification test with
   at least the larger evidence, it replaces both, e.g. the shades of one chandelier); then an accepted hypothesis
   overlapping an earlier one (box IoU >= 0.15 or 50 % of the smaller inside)
   competes: the one explaining more (support - 2 x violation pixels) wins, the loser is kept as its part.

    used by autonav.objects.o2
"""
from __future__ import annotations

import heapq
import json
import os
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from autonav.objects.maskclust import components, front_layer
from autonav.objects.o1 import FAMILY
from autonav.objects.scene import Scene, depth

G = 4  # falsification grid: every 4th pixel of the 640 x 480 depth (160 x 120)
WALL = {"picture frame", "clock", "mirror", "whiteboard", "air conditioner", "radiator"}
CEIL = {"ceiling light"}
POROUS = {"chair", "armchair", "stool", "lamp", "floor lamp", "potted plant", "coat rack", "fan", "hanging clothes",
          "trash can", "basket", "bag", "shoulder bag"}
SKIP = {"door", "window", "curtain"}
FLOOR_STANDING = {"chair", "armchair", "stool", "floor lamp", "coat rack", "trash can", "water dispenser"}
REJECT_LLR, ACCEPT_VIEWS = -3.0, 3
# see-through probability of a box hypothesis that holds a real object: porous concepts (chairs with open frames, plants,
# lamps; 0.45-0.75 observed for the 0013 dining chairs) vs solid ones; empty space is seen through except EPS
TAU_POROUS, TAU_SOLID, EPS = 0.7, 0.3, 0.05
# wall-mounted concepts: per-view detection probability of a present object vs false masks on a bare wall (assumed)
P_DET, P_FA = 0.3, 0.02
HANG_R = 1.0  # shades hanging from one ceiling area within 1 m (horizontal) may be one fixture


def l2_concepts(sc):
    return {c for c, v in sc.vocab.items() if v["level"] != "structure" and c not in FAMILY and c not in SKIP}


class Frames:
    """per-frame grid data: observed depth (120 x 160), pose, rays"""

    def __init__(self, sc: Scene):
        self.sc = sc
        cache = os.path.join(sc.c["out"], "cache", "depth_g4.npy")
        if os.path.exists(cache):
            self.D = np.load(cache)
        else:
            self.D = np.stack([depth(sc.c["kf"], n)[G // 2::G, G // 2::G] for n in sc.names]).astype(np.float32)
            np.save(cache, self.D)
        self.D[(self.D < 0.25)] = 0
        h, w = self.D.shape[1:]
        v, u = np.mgrid[0:h, 0:w]
        self.u, self.v = u * G + G // 2, v * G + G // 2
        K = sc.K[0]
        self.rays = np.stack([(self.u - K[0, 2]) / K[0, 0], (self.v - K[1, 2]) / K[1, 1], np.ones_like(self.u, float)], -1)
        self.cam = sc.T[:, :3, 3]
        self.Rc = sc.T[:, :3, :3]
        self.K = K


def obb_corners(c, R, e):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return c + (s * e) @ R.T


def aabb(c, R, e):
    C = obb_corners(c, R, e)
    return C.min(0), C.max(0)


def iou_aabb(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = float(np.prod(np.clip(hi - lo, 0, None)))
    va, vb = float(np.prod(a[1] - a[0])), float(np.prod(b[1] - b[0]))
    return inter / max(va + vb - inter, 1e-9), inter / max(min(va, vb), 1e-9)


def render(F: Frames, f, c, R, e, Ti=None):
    """(rows, cols, t_near, t_far) of grid pixels whose ray hits the box, or None"""
    Ti = np.linalg.inv(F.sc.T[f]) if Ti is None else Ti
    C = obb_corners(c, R, e)
    pc = (Ti[:3, :3] @ C.T).T + Ti[:3, 3]
    if np.all(pc[:, 2] < 0.2) or np.min(np.linalg.norm(pc, axis=1)) > 6.0:
        return None
    front = pc[pc[:, 2] > 0.05]
    if len(front) < 8:  # box crosses the camera plane: use the whole image
        r0, r1, c0, c1 = 0, F.D.shape[1], 0, F.D.shape[2]
    else:
        uu = F.K[0, 0] * front[:, 0] / front[:, 2] + F.K[0, 2]
        vv = F.K[1, 1] * front[:, 1] / front[:, 2] + F.K[1, 2]
        c0, c1 = int(max(uu.min() // G, 0)), int(min(uu.max() // G + 1, F.D.shape[2]))
        r0, r1 = int(max(vv.min() // G, 0)), int(min(vv.max() // G + 1, F.D.shape[1]))
        if c0 >= c1 or r0 >= r1:
            return None
    d = F.rays[r0:r1, c0:c1] @ F.Rc[f].T  # world directions (camera z = 1, so t = depth)
    o = R.T @ (F.cam[f] - c)
    dl = d @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-e - o) / dl
        t2 = (e - o) / dl
    tn = np.nanmax(np.minimum(t1, t2), -1)
    tf = np.nanmin(np.maximum(t1, t2), -1)
    hit = (tn < tf) & (tf > 0.2)
    if not hit.any():
        return None
    rr, cc = np.nonzero(hit)
    return rr + r0, cc + c0, np.maximum(tn[hit], 0.0), tf[hit]


def make_hull(X, cam):
    """convex hull of the observed points, thickened 2 cm away from the camera (a one-view shell is flat);
    returns dict(A, b, pts) with A x + b <= 0 inside"""
    from scipy.spatial import ConvexHull
    d = X - cam
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    Xp = np.vstack([X, X + 0.02 * d])
    try:
        H = ConvexHull(Xp, qhull_options="QJ")
    except Exception:
        return None
    return dict(A=H.equations[:, :3], b=H.equations[:, 3], pts=Xp[H.vertices])


def hull_of(X):
    from scipy.spatial import ConvexHull
    try:
        H = ConvexHull(X, qhull_options="QJ")
    except Exception:
        return None
    return dict(A=H.equations[:, :3], b=H.equations[:, 3], pts=X[H.vertices])


def inside_shape(h, P, m=0.02):
    """bool mask of points P inside the hypothesis shape (hull or oriented box) grown by m"""
    lo, hi = shape_aabb(h)
    sel = np.all((P >= lo - m) & (P <= hi + m), 1)
    out = np.zeros(len(P), bool)
    idx = np.where(sel)[0]
    if "hull" in h and h["hull"] is not None:
        out[idx] = np.all(P[idx] @ h["hull"]["A"].T + h["hull"]["b"] <= m, 1)
    else:
        L = (P[idx] - h["c"]) @ h["R"]
        out[idx] = np.all(np.abs(L) <= h["e"] + m, 1)
    return out


def shape_aabb(h):
    if "hull" in h and h["hull"] is not None:
        return h["hull"]["pts"].min(0), h["hull"]["pts"].max(0)
    return aabb(h["c"], h["R"], h["e"])


def render_hull(F: Frames, f, hull, Ti):
    pc = (Ti[:3, :3] @ hull["pts"].T).T + Ti[:3, 3]
    if np.all(pc[:, 2] < 0.2) or np.min(np.linalg.norm(pc, axis=1)) > 6.0:
        return None
    front = pc[pc[:, 2] > 0.05]
    if len(front) < len(pc):
        r0, r1, c0, c1 = 0, F.D.shape[1], 0, F.D.shape[2]
    else:
        uu = F.K[0, 0] * front[:, 0] / front[:, 2] + F.K[0, 2]
        vv = F.K[1, 1] * front[:, 1] / front[:, 2] + F.K[1, 2]
        c0, c1 = int(max(uu.min() // G, 0)), int(min(uu.max() // G + 1, F.D.shape[2]))
        r0, r1 = int(max(vv.min() // G, 0)), int(min(vv.max() // G + 1, F.D.shape[1]))
        if c0 >= c1 or r0 >= r1:
            return None
    d = (F.rays[r0:r1, c0:c1] @ F.Rc[f].T).reshape(-1, 3)
    o = F.cam[f]
    num = hull["A"] @ o + hull["b"]  # > 0: camera outside that face
    den = d @ hull["A"].T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -num[None, :] / den
    tn = np.where(den < 0, t, -np.inf).max(1)
    tf = np.where(den > 0, t, np.inf).min(1)
    miss = ((den == 0) & (num[None, :] > 0)).any(1)
    hit = (tn < tf) & (tf > 0.2) & ~miss
    if not hit.any():
        return None
    k = np.nonzero(hit)[0]
    w = c1 - c0
    return k // w + r0, k % w + c0, np.maximum(tn[k], 0.0), tf[k]


class L2:
    def __init__(self, sc: Scene, keep, l1_pts, struct_lab, normals, conc_info, log=print, random_order=False, seed=0,
                 hull_shapes=False, mask_split=False, hanging=False, depth_layer=False):
        self.sc, self.log = sc, log
        self.depth_layer = depth_layer
        # simulation depth: 0 = beyond range (free space); iPhone LiDAR: 0 = no confident return (unknown)
        self.invalid_unknown = sc.scene.startswith("i")
        self.hull_shapes, self.mask_split, self.hanging = hull_shapes, mask_split, hanging
        self.split_stats, self.hang_stats = Counter(), Counter()
        self.F = Frames(sc)
        self.keep = keep
        self.inl1 = np.zeros(len(sc.points), bool)
        if len(l1_pts):
            self.inl1[l1_pts] = True
        self.lab, self.N = struct_lab, normals
        self.info = conc_info
        self.random_order, self.rseed = random_order, seed
        self.concepts = l2_concepts(sc)
        h, w = self.F.D.shape[1:]
        self.explained = np.zeros((len(sc.names), h, w), bool)
        self.labels = np.stack([sc.label(f) for f in range(len(sc.names))])
        self.Ti = np.linalg.inv(sc.T)
        self.hor = np.abs(normals[:, 2]) > 0.85
        self.tree_h = cKDTree(sc.points[self.hor][:, :2])
        self.hor_idx = np.where(self.hor)[0]
        self.wall_idx = np.where(struct_lab == 3)[0]
        self.tree_w = cKDTree(sc.points[self.wall_idx])

    # ---------------- seeds
    def seeds(self):
        sc = self.sc
        out = []
        prev = {}
        for f, name in enumerate(sc.names):
            ms = self.info.get(name)
            if not ms:
                continue
            lab = self.labels[f]
            px = np.asarray(sc.pix[f])
            D = depth(sc.c["kf"], name)[1::2, 1::2]
            for mid, m in ms.items():
                top = max(m["concepts"], key=m["concepts"].get)
                if top not in self.concepts:
                    continue
                mk = lab == mid
                area = int(mk.sum())
                if area < 100:
                    continue
                ids = px[mk]
                ids = ids[ids >= 0]
                if self.depth_layer:
                    ids = front_layer(self.sc, f, ids, top)
                ok = ids[self.keep[ids] & ~self.inl1[ids]]
                if len(ok) < 20 or len(ok) < 0.4 * max(len(ids), 1):
                    continue
                ys, xs = np.nonzero(mk)
                H, W = mk.shape
                border = xs.min() <= 2 or ys.min() <= 2 or xs.max() >= W - 3 or ys.max() >= H - 3
                dm = float(np.median(D[mk][D[mk] > 0])) if (D[mk] > 0).any() else 0.0
                ring = cv2.dilate(mk.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~mk
                rd = D[ring]
                rd = rd[rd > 0]
                occl = float(np.mean(rd < dm - 0.15)) if len(rd) else 0.0
                valid = float(np.mean(D[mk] > 0))
                dscore = 1.0 if 0.5 <= dm <= 3.0 else max(0.0, 1 - (dm - 3.0) / 2.0) if dm > 3 else dm / 0.5
                n = self.N[ok]
                bins = Counter(np.where(np.abs(n[:, 2]) > 0.8, 4, (np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 360 // 90).astype(int)))
                faces = sum(1 for b, c_ in bins.items() if c_ >= 0.15 * len(n))
                out.append(dict(f=f, mid=mid, concept=top, cscore=m["concepts"][top], pts=np.unique(ok), area=area,
                                border=border, occl=occl, valid=valid, dist=dm, faces=faces,
                                base=0.25 * (not border) + 0.25 * (occl < 0.2) + 0.15 * dscore + 0.10 * valid
                                + 0.10 * min(faces, 3) / 3))
        # stability: same concept, 3D overlap, keyframes f +- 1, 2
        byf = defaultdict(list)
        for i, s in enumerate(out):
            byf[s["f"]].append(i)
        for i, s in enumerate(out):
            hits = 0
            for df in (-2, -1, 1, 2):
                for j in byf.get(s["f"] + df, []):
                    t = out[j]
                    if t["concept"] != s["concept"]:
                        continue
                    inter = len(np.intersect1d(s["pts"], t["pts"], assume_unique=True))
                    if inter >= 0.2 * min(len(s["pts"]), len(t["pts"])):
                        hits += 1
                        break
            s["stab"] = hits / 4
            s["score"] = s["base"] + 0.15 * s["stab"]
        self.log(f"L2 seeds: {len(out)} masks of {len(self.concepts)} medium / small concepts")
        return out

    # ---------------- hypothesis
    def fit(self, pts, concept, f):
        P = self.sc.points
        parts = components(P, pts, 0.06)
        ids = max(parts, key=len)
        if len(ids) < 15:
            return None
        X = P[ids]
        xy = X[:, :2] - X[:, :2].mean(0)
        if len(xy) >= 3:
            w, V = np.linalg.eigh(np.cov(xy.T))
            ax = V[:, 1]
        else:
            ax = np.array([1.0, 0.0])
        yaw = np.arctan2(ax[1], ax[0])
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        L = X @ R
        lo, hi = np.percentile(L, 2, 0), np.percentile(L, 98, 0)
        hi = np.maximum(hi, lo + 0.02)
        v = self.sc.vocab.get(concept, dict(h=[0.05, 2.0], l=[0.05, 2.0]))
        support = "none"
        cam = self.F.cam[f]
        if concept in WALL:
            # wall behind: nearest wall points around the object, snap the far face to their plane
            cw = (lo + hi) / 2 @ R.T
            d, j = self.tree_w.query(cw, k=30, distance_upper_bound=0.6)
            j = j[np.isfinite(d)]
            if len(j) >= 10:
                n = np.median(self.N[self.wall_idx[j]], 0)
                n[2] = 0
                if np.linalg.norm(n) > 0.3:
                    n /= np.linalg.norm(n)
                    if n @ (cam - cw) < 0:
                        n = -n  # normal towards the camera side
                    yaw = np.arctan2(n[1], n[0])  # local x = wall normal (thin axis)
                    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                    L = X @ R
                    lo, hi = np.percentile(L, 2, 0), np.percentile(L, 98, 0)
                    wd = float(np.median(self.sc.points[self.wall_idx[j]] @ R[:, 0]))
                    lo[0] = min(lo[0], wd)
                    hi[0] = max(hi[0], lo[0] + 0.03)
                    support = "wall"
        elif concept in CEIL:
            ce = np.where(self.lab == 2)[0]
            zc = np.median(self.sc.points[ce, 2]) if len(ce) else None
            if zc is not None and zc - hi[2] < 0.6:
                hi[2] = zc
                support = "ceiling"
        if support == "none":
            # highest horizontal surface under the footprint (excluding the object's own points)
            cw = (lo + hi) / 2 @ R.T
            rad = float(np.linalg.norm((hi - lo)[:2]) / 2 + 0.05)
            j = self.tree_h.query_ball_point(cw[:2], rad)
            j = self.hor_idx[j]
            own = np.zeros(len(self.sc.points), bool)
            own[ids] = True
            j = j[~own[j]]
            z = self.sc.points[j, 2]
            if concept in FLOOR_STANDING:  # class prior on the support: these stand on the floor
                z = z[self.lab[j] == 1]
                z = z[z >= lo[2] - 1.0]
            else:
                z = z[(z <= lo[2] + 0.1) & (z >= lo[2] - 0.6)]
            if len(z) >= 8:
                zs = np.sort(z)[::-1]
                s = zs[min(7, len(zs) - 1)]  # highest level with >= 8 points
                lo[2] = s
                support = "floor" if s < 0.1 else "surface"
        # complete the side away from the camera with the size prior
        e = (hi - lo) / 2
        c_l = (lo + hi) / 2
        dirl = R.T @ (c_l @ R.T - cam)
        dirl[2] = 0
        if 2 * max(e[0], e[1]) < v["l"][0]:
            k = int(np.argmax(e[:2]))
            e[k] = v["l"][0] / 2
        if np.linalg.norm(dirl) > 1e-6 and support != "wall":
            # the thinner horizontal side is mostly the unseen depth: at least 0.6 x the wider one (capped by the
            # prior), extended away from the camera
            k = int(np.argmin(e[:2]))
            o = 1 - k
            want = min(max(2 * e[k], 0.6 * 2 * e[o]), v["l"][1])
            if want > 2 * e[k]:
                add = want - 2 * e[k]
                c_l[k] += (np.sign(dirl[k]) or 1.0) * add / 2
                e[k] = want / 2
        if 2 * e[2] < v["h"][0] and support in ("floor", "surface"):
            c_l[2] += (v["h"][0] / 2 - e[2])
            e[2] = v["h"][0] / 2
        e = np.maximum(e, 0.015)
        out = dict(c=c_l @ R.T, R=R, e=e, support=support, n_obs=len(ids), obs=ids)
        if self.hull_shapes and v.get("level") == "item" and concept not in WALL and concept not in CEIL:
            out["hull"] = make_hull(X, cam)  # the observed shape itself, no prior completion
        return out

    # ---------------- falsification
    def test(self, h, concept):
        F, sc = self.F, self.sc
        c, R, e = h["c"], h["R"], h["e"]
        Ti = self.Ti
        pc = np.einsum("fij,j->fi", Ti[:, :3, :3], c) + Ti[:, :3, 3]
        cand = np.where((pc[:, 2] > -np.linalg.norm(e)) & (np.linalg.norm(pc, axis=1) < 5.5))[0]
        tau = TAU_POROUS if concept in POROUS else TAU_SOLID
        llr, sup_views, vis_views, sv, vv = 0.0, 0, 0, 0, 0
        per = []
        wall = concept in WALL
        for f in cand:
            r = render_hull(F, f, h["hull"], Ti[f]) if h.get("hull") is not None else render(F, f, c, R, e, Ti[f])
            if r is None:
                continue
            rr, cc, tn, tf = r
            D = F.D[f, rr, cc]
            m = 0.03 + 0.01 * tn
            occ = (D > 0) & (D < tn - m)
            inr = (D >= tn - m) & (D <= tf + m) & (D > 0)
            if h["support"] in ("floor", "surface"):
                # the support plane itself is not evidence: a ray reaching the floor / table top inside the footprint
                # has passed through the whole volume
                dz = (F.rays[rr, cc] @ F.Rc[f].T)[:, 2]
                zo = F.cam[f][2] + D * dz
                zb = h["hull"]["pts"][:, 2].min() if h.get("hull") is not None else h["c"][2] - e[2]
                inr &= zo > zb + 0.04
            sup = inr
            vio = ~occ & ~sup
            if self.invalid_unknown:  # LiDAR: no depth = low confidence / no return, not "seen through"
                vio &= D > 0
            n = int(sup.sum() + vio.sum())
            if n < 15 or occ.mean() > 0.7:
                continue
            # mask agreement over the visible projection
            lab = self.labels[f]
            li = lab[np.minimum(rr * 2, lab.shape[0] - 1), np.minimum(cc * 2, lab.shape[1] - 1)][~occ]
            same = other = 0
            ms = self.info.get(sc.names[f], {})
            for mid, cnt in zip(*np.unique(li[li > 0], return_counts=True)):
                cs = ms.get(int(mid), {}).get("concepts", {})
                if concept in cs:
                    same += cnt
                elif cs and max(cs, key=cs.get) in self.concepts:
                    other += cnt
            cm, co = same / max(len(li), 1), other / max(len(li), 1)
            vis_views += 1
            if wall:
                ok = cm > 0.3
                sup_views += ok
                per.append((int(f), round(cm, 2)))
                lf = 0.0
            else:
                fv = vio.sum() / n
                # per-ray Bernoulli LLR, object (see-through prob. tau) vs empty space (1 - EPS), averaged per frame
                lr = fv * np.log(tau / (1 - EPS)) + (1 - fv) * np.log((1 - tau) / EPS)
                lf = float(np.clip(lr, -1.5, 1.0)) + (0.3 if cm > 0.3 else 0) - (0.3 if co > 0.5 else 0)
                llr += lf
                if lr > 0:
                    sup_views += 1
                sv += int(sup.sum())
                vv += int(vio.sum())
                per.append((int(f), round(float(fv), 2), round(cm, 2)))
            h.setdefault("_vis", []).append((int(f), rr[~occ], cc[~occ]))  # its visible projection is explained
        if wall:
            # per visible view: a same-concept mask over the projection or not; Bernoulli LLR of "object there" (SAM 3
            # finds it in a view with prob. P_DET) vs "bare wall" (false mask with prob. P_FA)
            llr = float(sup_views * np.log(P_DET / P_FA) + (vis_views - sup_views) * np.log((1 - P_DET) / (1 - P_FA)))
            if vis_views < ACCEPT_VIEWS:
                status = "insufficient"
            elif llr > -REJECT_LLR:
                status = "accepted"
            elif llr < REJECT_LLR:
                status = "rejected"
            else:
                status = "insufficient"
        else:
            if llr < REJECT_LLR:
                status = "rejected"
            elif llr > 0 and sup_views >= ACCEPT_VIEWS:
                status = "accepted"
            else:
                status = "insufficient"
        h.update(status=status, llr=round(llr, 2), sup_views=sup_views, vis_views=vis_views, support_px=sv, viol_px=vv,
                 frames=per[:60])
        return h

    def refit(self, h):
        """shrink to the observed (non-structure, non-L1) points inside the box, keep orientation and support"""
        if h.get("hull") is not None:
            return None  # a hull is already the observed shape
        P = self.sc.points
        L = (P - h["c"]) @ h["R"]
        inside = np.all(np.abs(L) <= h["e"] + 0.02, 1) & self.keep & ~self.inl1
        if inside.sum() < 15:
            return None
        Li = L[inside]
        lo, hi = np.percentile(Li, 2, 0), np.percentile(Li, 98, 0)
        if h["support"] in ("floor", "surface"):
            lo[2] = -h["e"][2]
        c_l = (lo + hi) / 2
        e = np.maximum((hi - lo) / 2, 0.015)
        return dict(c=h["c"] + h["R"] @ c_l, R=h["R"], e=e, support=h["support"], n_obs=int(inside.sum()), refit=True,
                    obs=np.where(inside)[0])

    # ---------------- main loop
    def run(self):
        S = self.seeds()
        if self.random_order:
            rng = random.Random(self.rseed)
            order = list(range(len(S)))
            rng.shuffle(order)
            heap = [(k, i, 0.0) for k, i in enumerate(order)]  # random priority
        else:
            heap = [(-s["score"], i, 0.0) for i, s in enumerate(S)]
        heapq.heapify(heap)
        acc, hyps = [], []
        n_explained = 0
        while heap:
            pr, i, last_ex = heapq.heappop(heap)
            s = S[i]
            ex = self.explained_frac(s)
            if ex > 0.5:
                s["status"] = "explained"
                n_explained += 1
                continue
            if not self.random_order and ex - last_ex > 0.1:
                heapq.heappush(heap, (-s["score"] * (1 - ex), i, ex))
                continue
            h = self.fit(s["pts"], s["concept"], s["f"])
            if h is None:
                continue
            h.update(concept=s["concept"], seed=dict(frame=self.sc.names[s["f"]], mask=int(s["mid"]), score=round(s["score"], 3),
                                                    border=bool(s["border"]), occl=round(s["occl"], 2), dist=round(s["dist"], 2),
                                                    faces=s["faces"], stab=s["stab"]))
            self.test(h, s["concept"])
            if h["status"] != "accepted" and h["sup_views"] >= ACCEPT_VIEWS:
                h2 = self.refit(h)
                if h2 is not None:
                    h2.update(concept=h["concept"], seed=h["seed"])
                    self.test(h2, s["concept"])
                    h2["first"] = dict(status=h["status"], llr=h["llr"])
                    if h2["status"] == "accepted" or h2["llr"] > h["llr"]:
                        h = h2
            if self.mask_split and h["status"] == "accepted":
                subs = self.split(h)
                if subs:
                    h["status"] = "split"
                    hyps.append(h)
                    for u in subs:
                        hyps.append(u)
                        if u["status"] == "accepted":
                            self._new = []
                            self.compete(u, acc)
                            hyps.extend(self._new)
                    continue
            hyps.append(h)
            if h["status"] != "accepted":
                continue
            self._new = []
            self.compete(h, acc)
            hyps.extend(self._new)
        self.log(f"L2: {len(hyps)} hypotheses tested, {sum(h['status'] == 'accepted' for h in hyps)} accepted "
                 f"({sum(h.get('refit', False) and h['status'] == 'accepted' for h in hyps)} after refit), "
                 f"{sum(h['status'] == 'rejected' for h in hyps)} rejected, {sum(h['status'] == 'insufficient' for h in hyps)} "
                 f"insufficient views, {sum(h['status'] == 'part' for h in hyps)} parts after competition; "
                 f"{n_explained} seeds explained away; split {dict(self.split_stats)}; hanging {dict(self.hang_stats)}")
        return [h for h in hyps if h["status"] == "accepted"], hyps

    def split(self, h):
        """several separate masks inside one hypothesis, stable over views -> one hypothesis per mask group.
        Points of the hypothesis (connected to its observation) are linked when one mask covers both in some view;
        masks covering >= 80 % of the hypothesis (whole-group masks) do not link. Split if >= 2 groups of >= 15 % and
        >= 3 views show >= 2 groups as separate masks; every part is fitted and tested on its own."""
        P = self.sc.points
        cand = np.where(inside_shape(h, P) & self.keep & ~self.inl1)[0]
        comps = [c_ for c_ in components(P, cand, 0.03) if np.isin(c_, h["obs"]).any()]
        st = self.split_stats
        st["called"] += 1
        if not comps:
            return None
        ph = np.concatenate(comps)
        if len(ph) < 30:
            st["small"] += 1
            return None
        # 5 cm cells of the hypothesis; per view the mask label of each cell (masks covering >= 80 % of the cells are
        # whole-group masks and do not count); two cells are linked when they share a mask in >= half of the views
        # that see both inside masks (view consensus, so occasional mask bleeding does not glue items together)
        key = np.floor(P[ph] / 0.05).astype(np.int64)
        _, cell = np.unique(key, axis=0, return_inverse=True)
        cell = cell.ravel()
        nc = cell.max() + 1
        if nc < 4:
            st["small"] += 1
            return None
        pos = -np.ones(len(P), np.int64)
        pos[ph] = cell
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        V = []
        masks_by_view = []
        for f, _, _ in h.get("_vis", []):
            px = np.asarray(self.sc.pix[f])
            lab = self.labels[f]
            sel = px >= 0
            sel[sel] = pos[px[sel]] >= 0
            if not sel.any():
                continue
            cs, ms = pos[px[sel]], lab[sel].astype(np.int64)
            row = np.zeros(nc, np.int64)
            mv = []
            for m in np.unique(ms[ms > 0]):
                cm = np.unique(cs[ms == m])
                if len(cm) >= 0.8 * nc or len(cm) < 2:
                    continue
                row[cm] = m
                mv.append((f, int(m), cm))
            if mv:
                V.append(row)
                masks_by_view.append(mv)
        if len(V) < 3:
            st["no_masks"] += 1
            return None
        V = np.array(V)
        on = (V > 0).astype(np.float32)
        vis = on.T @ on
        same = np.zeros((nc, nc), np.float32)
        for row in V:
            for m in np.unique(row[row > 0]):
                x = (row == m).astype(np.float32)
                same += np.outer(x, x)
        A = (vis >= 2) & (same >= 0.5 * vis)
        np.fill_diagonal(A, False)
        n, labcell = connected_components(coo_matrix(A), directed=False)
        labc = labcell[cell]
        big = [k for k in range(n) if (labc == k).sum() >= max(15, 0.15 * len(ph))]
        if len(big) < 2:
            st["one_group"] += 1
            return None
        split_views = sum(1 for mv in masks_by_view if len({int(np.bincount(labcell[cm]).argmax()) for _, _, cm in mv} & set(big)) >= 2)
        if split_views < 3:
            st["few_views"] += 1
            return None
        st["split"] += 1
        subs = []
        for k in big:
            pts = ph[labc == k]
            votes = defaultdict(float)
            for mv in masks_by_view:
                for f, m, cm in mv:
                    if np.bincount(labcell[cm]).argmax() == k:
                        for c_, sc_ in self.info.get(self.sc.names[f], {}).get(m, {}).get("concepts", {}).items():
                            votes[c_] += sc_
            concept = max(votes, key=votes.get) if votes else h["concept"]
            if concept not in self.concepts:
                concept = h["concept"]
            f0 = h["_vis"][0][0]
            u = self.fit(pts, concept, f0)
            if u is None:
                continue
            u.update(concept=concept, seed=dict(h["seed"], split_of=h["concept"]), split=True)
            self.test(u, concept)
            subs.append(u)
        if not any(u["status"] == "accepted" for u in subs):
            st["subs_rejected"] += 1
            return None
        h["split_views"] = split_views
        return subs

    def explained_frac(self, s):
        f = s["f"]
        mk = self.labels[f] == s["mid"]
        g = mk[1::2, 1::2][: self.explained.shape[1], : self.explained.shape[2]]
        if not g.any():
            return 0.0
        return float(self.explained[f][g].mean())

    def is_hanging(self, h):
        """bottom above 1.2 m with ceiling straight above (within 0.3 m of its footprint centre)"""
        lo, hi = shape_aabb(h)
        if lo[2] < 1.2:
            return False
        ce = self.lab == 2
        c = (lo + hi) / 2
        P = self.sc.points
        near = ce & (np.abs(P[:, 0] - c[0]) < 0.3) & (np.abs(P[:, 1] - c[1]) < 0.3) & (P[:, 2] > hi[2])
        return bool(near.sum() >= 5)

    def score_of(self, h):
        return h["support_px"] - 2 * h["viol_px"] if h["concept"] not in WALL else h["sup_views"] * 100

    def mark(self, h):
        for f, rr, cc in h.get("_vis", []):
            self.explained[f, rr, cc] = True

    def union(self, h, o, group=False):
        """one shape for two same-concept hypotheses, if it still fits the concept's size prior (+0.1 m);
        group=True (hanging from one ceiling point): no size prior"""
        C = np.vstack([obb_corners(h["c"], h["R"], h["e"]), obb_corners(o["c"], o["R"], o["e"])])
        L = C @ h["R"]
        lo, hi = L.min(0), L.max(0)
        v = self.sc.vocab.get(h["concept"])
        if v is None or (not group and (max(hi[:2] - lo[:2]) > v["l"][1] + 0.1 or hi[2] - lo[2] > v["h"][1] + 0.1)):
            return None
        if h["concept"] not in ("lamp", "ceiling light", "floor lamp"):  # only the shades of one light fixture
            # may join without touching; everything else (plants side by side on a shelf too) needs touching parts
            d, _ = cKDTree(self.sc.points[o["obs"]]).query(self.sc.points[h["obs"]], k=1, distance_upper_bound=0.05)
            if not np.isfinite(d).any():
                return None
        u = dict(c=h["R"] @ ((lo + hi) / 2), R=h["R"], e=(hi - lo) / 2, support=h["support"], n_obs=h["n_obs"] + o["n_obs"],
                 concept=h["concept"], seed=o["seed"], union=True, obs=np.union1d(h["obs"], o["obs"]))
        if h.get("hull") is not None and o.get("hull") is not None:
            u["hull"] = hull_of(np.vstack([h["hull"]["pts"], o["hull"]["pts"]]))
        if group:
            u["hanging_group"] = True
        self.test(u, h["concept"])
        return u if u["status"] == "accepted" else None

    def compete(self, h, acc):
        # fewer objects explaining more: a same-concept neighbour within the concept's size is first tried as one box
        for o in acc:
            if o["status"] != "accepted" or o["concept"] != h["concept"] or h["concept"] in WALL:
                continue
            v = self.sc.vocab.get(h["concept"])
            group = (self.hanging and h["concept"] in ("lamp", "ceiling light") and self.is_hanging(h) and self.is_hanging(o)
                     and np.linalg.norm((h["c"] - o["c"])[:2]) <= HANG_R)
            if self.hanging and h["concept"] in ("lamp", "ceiling light"):
                self.hang_stats["pairs"] += 1
                self.hang_stats["h_hanging"] += self.is_hanging(h)
                self.hang_stats["group"] += bool(group)
            if v is None or (np.linalg.norm(h["c"] - o["c"]) > v["l"][1] and not group):
                continue
            u = self.union(h, o, group=group)
            if u is not None and self.score_of(u) >= max(self.score_of(h), self.score_of(o)):
                o["status"] = "part"
                h["status"] = "part"
                u["parts"] = o.get("parts", []) + [o["concept"], h["concept"]]
                self.mark(h)
                self.mark(o)
                self._new.append(u)
                h = u
                break
        bh = shape_aabb(h)
        for o in acc:
            if o["status"] != "accepted":
                continue
            iou, cont = iou_aabb(bh, shape_aabb(o))
            if iou >= 0.15 or cont >= 0.5:
                if self.score_of(h) > self.score_of(o):
                    o["status"] = "part"
                    o["part_of"] = id(h)
                    h.setdefault("parts", []).append(o["concept"])
                else:
                    h["status"] = "part"
                    h["part_of"] = id(o)
                    o.setdefault("parts", []).append(h["concept"])
                    self.mark(h)
                    return
        acc.append(h)
        self.mark(h)
