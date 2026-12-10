#!/usr/bin/env python3
"""GT 2D map straight from the collision mesh (what the robot physically meets), instead of InteriorGS occupancy.png
(which draws some door openings ~15 cm narrower than they are). occupied = mesh geometry in the robot's height band
(0.05-0.50 m, the band /scan_l1 sees) or no floor; free otherwise. Same grid / origin as occupancy.png.

    .venv/bin/python -m autonav.pointnav.mesh_map --igs data/InteriorGS/0016_840873 --out data/pointnav/840873_meshmap
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

from autonav.pointnav.floor_mask import floor_mask, obstacle_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--igs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--z_hi", type=float, default=0.50)
    ap.add_argument("--doors_only", action="store_true", help="occupancy.png with door openings widened to the mesh")
    a = ap.parse_args()
    sid = a.igs.rstrip("/").split("_")[-1]
    meta = json.load(open(f"{a.igs}/occupancy.json"))
    occ = np.array(Image.open(f"{a.igs}/occupancy.png"))
    s, mn, mx = meta["scale"], meta["min"], meta["max"]
    H, W = occ.shape
    mesh = f"data/scenes_usda/{sid}_depthmesh.usda"
    fm = floor_mask(mesh, meta, occ.shape)
    fm = cv2.morphologyEx(fm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    om = obstacle_mask(mesh, meta, occ.shape, z_hi=a.z_hi)
    free = fm & ~om
    # furniture is only outlined in the band (its top may be higher) -> keep only the main connected free region
    from scipy.ndimage import label
    lab, _ = label(free)
    free = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    if a.doors_only:
        # keep occupancy.png everywhere, but open each labelled door's bounding box (+0.15 m) to what the mesh allows
        gm = np.array(Image.open(f"data/pointnav/{sid}/map.pgm")) == 255  # baseline GT map (floor/mesh-corrected)
        dm = np.zeros_like(gm)
        k = int(round(0.15 / s))
        for o in json.load(open(f"{a.igs}/labels.json")):
            if o["label"].lower() != "door" or "bounding_box" not in o:
                continue
            b = -np.array([[p["x"], p["y"]] for p in o["bounding_box"]])  # world = -annotation
            (x0, y0), (x1, y1) = b.min(0), b.max(0)
            c0, c1 = int((x0 + mx[0]) / s - 0.5) - k, int((x1 + mx[0]) / s - 0.5) + k
            r0, r1 = int((-y1 - mn[1]) / s - 0.5) - k, int((-y0 - mn[1]) / s - 0.5) + k
            dm[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1] = True
        free = gm | (dm & free)
    m = np.where(free, 255, 0).astype(np.uint8)
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray(m).save(f"{a.out}/map.pgm")
    with open(f"{a.out}/map.yaml", "w") as f:
        f.write(f"image: map.pgm\nmode: trinary\nresolution: {s}\norigin: [{-mx[0]}, {-(mn[1] + H * s)}, 0.0]\nnegate: 0\n"
                f"occupied_thresh: 0.65\nfree_thresh: 0.25\n")
    print(f"mesh map: free {(m == 255).mean():.2f}; occupancy.png free {(occ == 255).mean():.2f}; "
          f"free only in mesh map {((m == 255) & (occ != 255)).mean():.3f}, only in occupancy {((m != 255) & (occ == 255)).mean():.3f}")


if __name__ == "__main__":
    main()
