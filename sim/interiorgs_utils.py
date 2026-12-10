"""Helpers for InteriorGS / SAGE-3D scenes (no Isaac imports here).

Frame convention (verified on scene 840873 by matching labels.json boxes against SAGE-3D collision meshes):
  The SAGE-3D template rotates the collision mesh by 180 deg about Z, and the 3DGS volume is aligned with it.
  InteriorGS annotations (labels.json, occupancy.*, structure.json) live in the original 3DGS frame, so
      world_xy = -annotation_xy
  In occupancy.png (verified on 3 scenes with furniture boxes): row r -> annotation y = min_y + (r+0.5)*scale,
  column c -> annotation x = max_x - (c+0.5)*scale. Hence world x = (c+0.5)*s - max_x, world y = -(min_y + (r+0.5)*s).
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

ROOT = os.environ.get("AUTONAV_ROOT", "/workspace/autonav")

# InteriorGS folder name for each SAGE-3D scene id we downloaded
SCENES = {
    "840154": "0010_840154",
    "840910": "0013_840910",
    "840873": "0016_840873",
    "840447": "0019_840447",
    "839882": "0040_839882",
}


def scene_paths(scene_id: str) -> dict:
    return {
        "usda": f"{ROOT}/data/scenes_usda/{scene_id}.usda",
        "depth_mesh": f"{ROOT}/data/scenes_usda/{scene_id}_depthmesh.usda",
        "igs": f"{ROOT}/data/InteriorGS/{SCENES[scene_id]}",
    }


def annot_to_world(xy):
    xy = np.asarray(xy, dtype=float)
    return -xy


def load_occupancy(scene_id: str):
    igs = scene_paths(scene_id)["igs"]
    meta = json.load(open(f"{igs}/occupancy.json"))
    occ = np.array(Image.open(f"{igs}/occupancy.png"))
    return occ, meta


def occ_pixel_to_world(r, c, meta):
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    ax = mx[0] - (np.asarray(c) + 0.5) * s
    ay = mn[1] + (np.asarray(r) + 0.5) * s
    return -ax, -ay


def free_space_clearance(occ, meta):
    """Distance (m) from each free pixel to the nearest non-free pixel."""
    from scipy.ndimage import distance_transform_edt

    free = occ == 255
    return distance_transform_edt(free) * meta["scale"]


def pick_spawn(scene_id: str, min_clearance: float = 0.6, ray_len_m: float = 4.0):
    """Pick a spawn (x, y, yaw) in world frame: a free cell with good clearance, facing the longest free ray."""
    occ, meta = load_occupancy(scene_id)
    clr = free_space_clearance(occ, meta)
    s = meta["scale"]
    cand = np.argwhere(clr >= min_clearance)
    if len(cand) == 0:
        cand = np.argwhere(clr >= clr.max() * 0.8)
    best = None
    angles = np.deg2rad(np.arange(0, 360, 15))
    for r, c in cand[:: max(1, len(cand) // 400)]:
        for a in angles:
            # march in pixel space; pixel direction (dc, dr) = (cos a, sin a) is world direction (cos a, -sin a)
            n = 0
            for k in range(1, int(ray_len_m / s)):
                rr, cc = int(round(r + k * np.sin(a))), int(round(c + k * np.cos(a)))
                if not (0 <= rr < occ.shape[0] and 0 <= cc < occ.shape[1]) or clr[rr, cc] < 0.35:
                    break
                n = k
            score = n * s + 0.5 * clr[r, c]
            if best is None or score > best[0]:
                best = (score, r, c, a, n * s)
    _, r, c, a, free_len = best
    x, y = occ_pixel_to_world(r, c, meta)
    yaw = -a
    return float(x), float(y), float(np.arctan2(np.sin(yaw), np.cos(yaw))), float(clr[r, c]), float(free_len)
