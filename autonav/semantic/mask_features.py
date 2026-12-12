#!/usr/bin/env python3
"""Appearance feature per SAM 3 mask: CLIP image embedding of the masked crop (background greyed out), for the
instance merging in instances3d.py (parts of one object - cabinet doors, bed frame / mattress - look alike and touch
in 3D; two neighbouring chairs touch less and are separated by the overlap test).

    .venv/bin/python -m autonav.semantic.mask_features --kf outputs/pointnav/840873_X_exactcol/kf \
        --sam3 outputs/semantic/840873/sam3 --out outputs/semantic/840873/mask_clip.npz
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kf", required=True)
    ap.add_argument("--sam3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    a = ap.parse_args()
    proc = CLIPProcessor.from_pretrained(a.model)
    model = CLIPModel.from_pretrained(a.model).to("cuda").eval()
    keys, feats, batch, bkeys = [], [], [], []

    def flush():
        if not batch:
            return
        with torch.inference_mode():
            ii = proc(images=batch, return_tensors="pt").to("cuda")
            e = model.get_image_features(**ii)
            e = getattr(e, "pooler_output", e)
            e = (e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy()
        feats.append(e)
        keys.extend(bkeys)
        batch.clear()
        bkeys.clear()

    for ln in open(os.path.join(a.sam3, "masks.jsonl")):
        r = json.loads(ln)
        if not r["masks"]:
            continue
        img = cv2.imread(os.path.join(a.kf, r["name"] + ".jpg"))[:, :, ::-1]
        lab = np.load(os.path.join(a.sam3, r["name"] + ".npz"))["labels"]
        lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        for m in r["masks"]:
            mk = lab == m["id"]
            if mk.sum() < 50:
                continue
            ys, xs = np.nonzero(mk)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            crop = img[y0:y1, x0:x1].copy()
            crop[~mk[y0:y1, x0:x1]] = 128
            batch.append(Image.fromarray(crop))
            bkeys.append(f"{r['name']}:{m['id']}")
            if len(batch) >= 64:
                flush()
    flush()
    np.savez_compressed(a.out, keys=np.array(keys), feats=np.concatenate(feats) if feats else np.zeros((0, 768)))
    print(len(keys), "mask features ->", a.out)


if __name__ == "__main__":
    main()
