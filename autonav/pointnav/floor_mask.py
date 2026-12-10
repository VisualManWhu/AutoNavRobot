"""Where does the scene's collision mesh actually have a floor? (some InteriorGS/SAGE-3D areas that the occupancy
map calls free have no floor geometry - the robot falls through). Rasterises near-horizontal triangles at floor
height from data/scenes_usda/<id>_depthmesh.usda into the occupancy-map grid."""
from __future__ import annotations

import re

import cv2
import numpy as np


def load_depth_mesh(path):
    txt = open(path).read()
    pts = np.array(re.findall(r"\(([-0-9.e]+), ([-0-9.e]+), ([-0-9.e]+)\)", txt.split("point3f[] points = [", 1)[1]
                              .split("]", 1)[0]), float)
    idx = np.array(txt.split("int[] faceVertexIndices = [", 1)[1].split("]", 1)[0].split(","), int).reshape(-1, 3)
    return pts, idx


def floor_mask(depth_mesh_path, meta, shape, z_max=0.05):
    """bool mask over occupancy pixels (r, c) that lie on floor geometry with top surface below z_max."""
    pts, tri = load_depth_mesh(depth_mesh_path)
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    H, W = shape
    T = pts[tri]  # (n, 3, 3)
    flat = (np.abs(T[:, :, 2] - T[:, :, 2].mean(1, keepdims=True)).max(1) < 0.02) & (np.abs(T[:, :, 2]).max(1) < z_max)
    T = T[flat]
    mask = np.zeros((H, W), np.uint8)
    # world -> pixel: c = (x + max_x)/s - 0.5, r = (-y - min_y)/s - 0.5
    C = (T[:, :, 0] + mx[0]) / s - 0.5
    R = (-T[:, :, 1] - mn[1]) / s - 0.5
    poly = np.stack([C, R], -1).round().astype(np.int32)
    for p in poly:
        cv2.fillConvexPoly(mask, p, 1)
    return mask.astype(bool)


def obstacle_mask(depth_mesh_path, meta, shape, z_lo=0.05, z_hi=0.45):
    """bool mask over occupancy pixels covered by collision geometry in the robot's height band (z_lo..z_hi).
    The InteriorGS occupancy.png misses some walls (e.g. exterior walls lying on the image border)."""
    pts, tri = load_depth_mesh(depth_mesh_path)
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    H, W = shape
    T = pts[tri]
    z = T[:, :, 2]
    T = T[(z.max(1) > z_lo) & (z.min(1) < z_hi)]
    mask = np.zeros((H, W), np.uint8)
    C = (T[:, :, 0] + mx[0]) / s - 0.5
    R = (-T[:, :, 1] - mn[1]) / s - 0.5
    for p in np.stack([C, R], -1).round().astype(np.int32):
        cv2.fillConvexPoly(mask, p, 1)
        cv2.polylines(mask, [p], True, 1, 1)  # vertical faces project to lines
    return mask.astype(bool)
