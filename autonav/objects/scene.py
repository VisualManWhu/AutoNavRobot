#!/usr/bin/env python3
"""Shared scene data for the object-centric segmentation experiments (O0 / O1).

One fused surface point cloud per scene, built from the recorded keyframe depth (16UC1 mm, sim depth = ground truth
geometry) on a 2 cm voxel grid, and for every keyframe the scene point id behind each pixel of the SAM 3 label map
(1/2 resolution). Everything downstream (mask point sets, view consensus, GT point assignment, evaluation) works on
these point ids, so all methods are compared on the same points.

Cache: outputs/objects/<scene>/cache/{points.npz, pix.npy}

    .venv/bin/python -m autonav.objects.scene --scene 0016
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

ROOT = os.environ.get("AUTONAV_DATA", "/home/admine/AutoNavRobot")
OUT = os.path.join(ROOT, "outputs", "objects")
VOX = 0.02
MAX_DEPTH = 5.0
SCENES = {
    "0016": dict(sid="840873", igs="0016_840873", kf="outputs/pointnav/840873_X_exactcol/kf",
                 sam3="outputs/semantic/840873/sam3", s2="outputs/semantic/840873/s2/objects.json", m2="outputs/m2/840873"),
    "0013": dict(sid="840910", igs="0013_840910", kf="outputs/pointnav/840910_exactcol/kf",
                 sam3="outputs/semantic/840910/sam3", s2="outputs/semantic/840910/s2/objects.json", m2="outputs/m2/840910"),
    # hand-held 1.4 m viewpoint (autonav/objects/handheld_traj.py + sim/handheld_render.py), same scenes and GT
    "0016h": dict(sid="840873", igs="0016_840873", kf="outputs/objects/handheld/0016/kf",
                  sam3="outputs/objects/handheld/0016/sam3", s2="outputs/objects/handheld/0016/s2/objects.json",
                  m2="outputs/m2/840873"),
    "0013h": dict(sid="840910", igs="0013_840910", kf="outputs/objects/handheld/0013/kf",
                  sam3="outputs/objects/handheld/0013/sam3", s2="outputs/objects/handheld/0013/s2/objects.json",
                  m2="outputs/m2/840910"),
}
# input ceiling: the same keyframes with GT 2D instance masks (autonav/objects/diag.py gtmasks) instead of SAM 3
for _k in ("0016", "0013", "0016h", "0013h"):
    SCENES[_k + "g"] = dict(SCENES[_k], sam3=f"outputs/objects/gtmask/{_k}")


# iPhone LiDAR captures (autonav/objects/iphone.py prepare): no InteriorGS GT
for _k in ("i2103", "i1811", "ib95"):
    SCENES[_k] = dict(sid=_k, igs=None, kf=f"outputs/objects/iphone/{_k}/kf", sam3=f"outputs/objects/iphone/{_k}/sam3",
                      s2=f"outputs/objects/iphone/{_k}/s2/objects.json", m2="")


def cfg(scene):
    c = dict(SCENES[scene])
    for k in ("kf", "sam3", "s2", "m2"):
        c[k] = os.path.join(ROOT, c[k])
    c["labels"] = os.path.join(ROOT, "data/InteriorGS", c["igs"], "labels.json") if c.get("igs") else None
    c["out"] = os.path.join(OUT, scene)
    return c


def frames(kf):
    return [json.loads(l) for l in open(os.path.join(kf, "index.jsonl"))]


def depth(kf, name):
    return cv2.imread(os.path.join(kf, name + "_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0


def backproject(D, T, K, scale):
    """world points (h, w, 3) of the label-map grid (1/scale resolution) and a validity mask"""
    H, W = D.shape
    v, u = np.mgrid[0:H // scale, 0:W // scale]
    uu, vv = u * scale + scale // 2, v * scale + scale // 2
    z = D[vv, uu]
    ok = (z > 0.25) & (z < MAX_DEPTH)
    x = (uu - K[0, 2]) / K[0, 0] * z
    y = (vv - K[1, 2]) / K[1, 1] * z
    P = np.einsum("ij,hwj->hwi", T[:3, :3], np.stack([x, y, z], -1)) + T[:3, 3]
    return P, ok


def vkey(P):
    V = np.floor(P / VOX).astype(np.int64) + (1 << 20)
    return (V[..., 0] << 42) | (V[..., 1] << 21) | V[..., 2]


class Scene:
    """points (N, 3) voxel centres, rgb (N, 3), nobs (N,), pix (F, h, w) int32 point id or -1, names, T, K"""

    def __init__(self, scene, build=False):
        self.c = cfg(scene)
        self.scene = scene
        cd = os.path.join(self.c["out"], "cache")
        self.idx = frames(self.c["kf"])
        self.names = [r["name"] for r in self.idx]
        self.T = np.array([r["T"] for r in self.idx])
        self.K = np.array([r["K"] for r in self.idx])
        meta = json.load(open(os.path.join(self.c["sam3"], "vocab.json")))
        self.scale = meta["scale"]
        self.vocab = {v["concept"]: v for v in meta["vocab"]}
        if build or not os.path.exists(os.path.join(cd, "pix.npy")):
            self._build(cd)
        z = np.load(os.path.join(cd, "points.npz"))
        self.points, self.rgb, self.nobs = z["points"], z["rgb"], z["nobs"]
        self.pix = np.load(os.path.join(cd, "pix.npy"), mmap_mode="r")

    def _build(self, cd, min_obs=2):
        os.makedirs(cd, exist_ok=True)
        keys, cols = [], []
        for r in self.idx:
            D = depth(self.c["kf"], r["name"])
            P, ok = backproject(D, np.array(r["T"]), np.array(r["K"]), self.scale)
            img = cv2.imread(os.path.join(self.c["kf"], r["name"] + ".jpg"))[:, :, ::-1]
            img = cv2.resize(img, (P.shape[1], P.shape[0]), interpolation=cv2.INTER_AREA)
            k = vkey(P)[ok]
            keys.append(np.unique(k))
            cols.append((k, img[ok]))
        allk = np.concatenate(keys)
        uk, nobs = np.unique(allk, return_counts=True)  # frames observing each voxel
        keep = nobs >= min_obs
        uk, nobs = uk[keep], nobs[keep]
        rgb = np.zeros((len(uk), 3))
        cnt = np.zeros(len(uk))
        pix = np.full((len(self.idx),) + P.shape[:2], -1, np.int32)
        for f, r in enumerate(self.idx):
            D = depth(self.c["kf"], r["name"])
            P, ok = backproject(D, np.array(r["T"]), np.array(r["K"]), self.scale)
            k = vkey(P)
            j = np.searchsorted(uk, k)
            j = np.clip(j, 0, len(uk) - 1)
            hit = ok & (uk[j] == k)
            pix[f][hit] = j[hit]
            kk, cc = cols[f]
            jj = np.clip(np.searchsorted(uk, kk), 0, len(uk) - 1)
            h = uk[jj] == kk
            np.add.at(rgb, jj[h], cc[h])
            np.add.at(cnt, jj[h], 1)
        V = np.stack([(uk >> 42) & ((1 << 21) - 1), (uk >> 21) & ((1 << 21) - 1), uk & ((1 << 21) - 1)], 1) - (1 << 20)
        pts = (V + 0.5) * VOX
        rgb = (rgb / np.maximum(cnt, 1)[:, None]).astype(np.uint8)
        np.savez(os.path.join(cd, "points.npz"), points=pts.astype(np.float32), rgb=rgb, nobs=nobs.astype(np.int32))
        np.save(os.path.join(cd, "pix.npy"), pix)
        print(f"[scene {self.scene}] {len(self.idx)} frames, {len(uk)} points ({min_obs}+ frames)")

    def masks(self):
        """per frame {mask_id: concepts}, label maps loaded lazily via label(f)"""
        info = {}
        for l in open(os.path.join(self.c["sam3"], "masks.jsonl")):
            r = json.loads(l)
            info[r["name"]] = {m["id"]: m for m in r["masks"]}
        return info

    def label(self, f):
        return np.load(os.path.join(self.c["sam3"], self.names[f] + ".npz"))["labels"]

    def rgb_image(self, f):
        return cv2.imread(os.path.join(self.c["kf"], self.names[f] + ".jpg"))[:, :, ::-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    a = ap.parse_args()
    s = Scene(a.scene, build=True)
    print(s.points.shape, s.pix.shape, s.points.min(0), s.points.max(0))
