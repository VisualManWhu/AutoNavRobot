#!/usr/bin/env python3
"""iPhone scenes (Recon3D / Remy LiDAR captures, read-only) in the object-centric pipeline.

prepare: from the job dir (capture.zip, poses_cv.npy = the precise poses the 3DGS scene was trained with, scene.splat)
  * keyframes: 600 evenly spaced frames (the frame set of Recon3D's step 2, select_keyframes(n, 600));
  * RGB resized to 1024 x 768 (SAM 3 resizes to ~1008 px anyway), intrinsics scaled;
  * depth: ARKit LiDAR (256 x 192, mm) with confidence >= medium (127 of 0 / 127 / 255), nearest-upsampled to the
    RGB size, written as 16UC1 mm like the simulation keyframes;
  * frame: ARKit world (+Y up, = the .splat / viewer frame) -> our z-up world: (x, y, z) -> (x, -z, y), then shifted
    so that the floor (the strongest height peak below the cameras) is at z = 0; T = camera (OpenCV) -> world.
  writes outputs/objects/iphone/<key>/kf/{NNNNN.jpg, NNNNN_depth.png, index.jsonl} and meta.json (transform, job).
Scene keys: i2103 (12-05 office, pass2_job), i1811, ib95 (retrain-final).

    .venv/bin/python -m autonav.objects.iphone prepare --scene i2103
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile

import cv2
import numpy as np
from PIL import Image

from autonav.objects.scene import OUT

IP = "/home/admine/AutoNavRobot/iphone_captures"
JOBS = {"i2103": f"{IP}/objects/pass2_job", "i1811": f"{IP}/scene_1811/retrain-final", "ib95": f"{IP}/scene_b95/retrain-final"}
# reviewed v4.x object tables + user annotations (read-only) for the objective comparison
REVIEWED = {"i2103": (f"{IP}/results/web_v4_backup/objects/objects.json", f"{IP}/results/annotations/lidar_final_v4.json"),
            "i1811": (f"{IP}/results/web/s1811/objects/objects.json", f"{IP}/results/annotations/scene_1811.json"),
            "ib95": (f"{IP}/results/web/sb95/objects/objects.json", f"{IP}/results/annotations/scene_b95.json")}
V44 = {"i2103": f"{IP}/results/web/objects/objects.json", "i1811": f"{IP}/results/web/s1811/objects/objects.json",
       "ib95": f"{IP}/results/web/sb95/objects/objects.json"}
W, H = 1024, 768
N_KF = 600
C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)  # ARKit (y up) -> z up


def select_keyframes(n, target):
    if n <= target:
        return list(range(n))
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, target)})


def meta(key):
    return json.load(open(os.path.join(OUT, "iphone", key, "meta.json")))


def ark_to_world(P, m):
    P = np.asarray(P, float)
    q = P @ C[:3, :3].T
    q[..., 2] -= m["floor_z"]
    return q


def world_to_ark(P, m):
    P = np.array(P, float)
    P[..., 2] += m["floor_z"]
    return P @ C[:3, :3]


def prepare(key):
    job = JOBS[key]
    out = os.path.join(OUT, "iphone", key)
    kf = os.path.join(out, "kf")
    os.makedirs(kf, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(job, "capture.zip"))
    frames = [json.loads(l) for l in z.read("frames.jsonl").decode().splitlines()]
    man = json.loads(z.read("manifest.json"))
    c2w = np.load(os.path.join(job, "poses_cv.npy"))
    assert len(c2w) == len(frames)
    sel = select_keyframes(len(frames), N_KF)
    sx, sy = W / man["image_width"], H / man["image_height"]
    Ts = [C @ c2w[i] for i in sel]
    # floor: strongest height peak below the cameras, from a sample of LiDAR points
    zs = []
    for k in sel[::10]:
        f = frames[k]
        d = np.array(Image.open(io.BytesIO(z.read(f["depth"]))), np.float32) / 1000.0
        cf = np.array(Image.open(io.BytesIO(z.read(f["confidence"])))) if f.get("confidence") else np.full(d.shape, 255)
        dh, dw = d.shape
        v, u = np.mgrid[0:dh, 0:dw]
        ok = (d > 0.2) & (cf >= 127)
        fx, fy = f["fx"] * dw / man["image_width"], f["fy"] * dh / man["image_height"]
        cx, cy = f["cx"] * dw / man["image_width"], f["cy"] * dh / man["image_height"]
        X = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1)[ok]
        T = C @ c2w[k]
        zs.append((X @ T[:3, :3].T + T[:3, 3])[:, 2])
    zs = np.concatenate(zs)
    cam_z = np.median([T[2, 3] for T in Ts])
    h, e = np.histogram(zs[zs < cam_z - 0.5], bins=np.arange(zs.min(), cam_z - 0.5, 0.02))
    floor_z = float(e[np.argmax(h)] + 0.01)
    m = dict(key=key, job=job, floor_z=floor_z, n_frames=len(frames), keyframes=sel, size=[W, H],
             note="world = ARKit (x, -z, y) - floor_z; ARKit = viewer / .splat frame")
    json.dump(m, open(os.path.join(out, "meta.json"), "w"))
    with open(os.path.join(kf, "index.jsonl"), "w") as idx:
        for n, (k, T) in enumerate(zip(sel, Ts)):
            f = frames[k]
            img = Image.open(io.BytesIO(z.read(f["image"]))).convert("RGB").resize((W, H), Image.BILINEAR)
            img.save(os.path.join(kf, f"{n:05d}.jpg"), quality=92)
            d = np.array(Image.open(io.BytesIO(z.read(f["depth"]))), np.float32)
            if f.get("confidence"):
                cf = np.array(Image.open(io.BytesIO(z.read(f["confidence"]))))
                d[cf < 127] = 0
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(kf, f"{n:05d}_depth.png"), np.clip(d, 0, 65535).astype(np.uint16))
            T2 = T.copy()
            T2[2, 3] -= floor_z
            K = [[f["fx"] * sx, 0, f["cx"] * sx], [0, f["fy"] * sy, f["cy"] * sy], [0, 0, 1]]
            idx.write(json.dumps(dict(name=f"{n:05d}", t=f.get("t_ns", 0) / 1e9, T=np.round(T2, 6).tolist(), K=K, src=int(k))) + "\n")
    print(f"[{key}] {len(sel)} of {len(frames)} frames -> {kf}; floor at ARKit y = {floor_z:.3f} m")


def compare(key, method="o3d"):
    """objective comparison with the reviewed v4.x table: v4.x user verdicts carried over by position
    (iphone_captures/checks/eval_annotations.py matching: centre within max(0.3 m, half the reviewed object's longest
    side), box IoU >= 0.1, best unique) -> how many of our objects inherit a verdict, and the share 'ok' among them;
    same label (v4 label vs ours, vocabulary names) reported separately."""
    from collections import Counter
    m = meta(key)
    ours = json.load(open(os.path.join(OUT, key, method, "objects.json")))["objects"]
    for o in ours:
        C8 = np.array([[x, y, z] for x in (o["lo"][0], o["hi"][0]) for y in (o["lo"][1], o["hi"][1]) for z in (o["lo"][2], o["hi"][2])])
        A = world_to_ark(C8, m)
        o["blo"], o["bhi"] = A.min(0), A.max(0)
        o["bc"] = (o["blo"] + o["bhi"]) / 2
    rv_path, an_path = REVIEWED[key]
    rv = {o["id"]: o for o in json.load(open(rv_path))["objects"] if o.get("level") != "structure"}
    ann = json.load(open(an_path))["objects"]
    verd = {int(k): v for k, v in ann.items() if int(k) in rv}

    def iou(a0, a1, b0, b1):
        lo, hi = np.maximum(a0, b0), np.minimum(a1, b1)
        inter = np.prod(np.clip(hi - lo, 0, None))
        return float(inter / max(np.prod(a1 - a0) + np.prod(b1 - b0) - inter, 1e-12))
    pairs = []
    for rid, r in rv.items():
        if rid not in verd:
            continue
        r0, r1 = np.array(r["bbox"]["min"]), np.array(r["bbox"]["max"])
        rad = max(0.3, 0.5 * max(r.get("size", [0])))
        for j, o in enumerate(ours):
            if np.linalg.norm(o["bc"] - np.array(r["center"])) <= rad:
                v = iou(o["blo"], o["bhi"], r0, r1)
                if v >= 0.1:
                    pairs.append((v, j, rid))
    pairs.sort(reverse=True)
    uc, ur, mm = set(), set(), {}
    for v, j, rid in pairs:
        if j not in uc and rid not in ur:
            uc.add(j)
            ur.add(rid)
            mm[rid] = j
    cnt = Counter()
    for rid, j in mm.items():
        v = verd[rid]
        same = (ours[j].get("label") or "") == rv[rid].get("label")
        corr = v.get("correct") or ""
        cnt[(v["verdict"], "same label" if same else "other label")] += 1
    v44 = json.load(open(V44[key]))["objects"]
    res = dict(scene=key, method=method, ours=len(ours), ours_l1=sum(o.get("layer") == "L1" for o in ours),
               ours_l2=sum(o.get("layer") == "L2" for o in ours), v44=sum(o.get("level") != "structure" for o in v44),
               v44_structure=sum(o.get("level") == "structure" for o in v44), reviewed=len(verd),
               reviewed_ok=sum(v["verdict"] == "ok" for v in verd.values()), matched=len(mm),
               counts={f"{a}/{b}": n for (a, b), n in cnt.items()})
    ok_same = cnt[("ok", "same label")]
    res["inherited_precision_same_label"] = ok_same / max(sum(n for (a, b), n in cnt.items() if b == "same label"), 1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "compare"])
    ap.add_argument("--scene", nargs="+", default=list(JOBS))
    a = ap.parse_args()
    for s in a.scene:
        if a.cmd == "prepare":
            prepare(s)
        else:
            for meth in ("o3d", "o3n"):
                if os.path.exists(os.path.join(OUT, s, meth, "objects.json")):
                    print(json.dumps(compare(s, meth), ensure_ascii=False))
