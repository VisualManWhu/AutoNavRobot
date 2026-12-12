#!/usr/bin/env python3
"""S1: SAM 3 concept masks for recorded keyframes, reusing the Recon3D (Remy) SAM 3 code and vocabulary
READ-ONLY: run with Recon3D's vision-sidecar interpreter (it has the sam3 package); imports
recon3d_vision.sam3 (merge_detections, label_map) and recon3d.objects.vocab (VOCAB) from ~/Recon3D/server
without changing anything there.

Per keyframe <kf>/<name>.jpg -> <out>/<name>.npz (labels: uint8 map at 1/SCALE resolution, mask ids 1..N) and a
line in <out>/masks.jsonl {name, masks: [{id, concepts {concept: score}, box, area}]}.

    ~/Recon3D/server/vision/.venv/bin/python -m autonav.semantic.sam3_masks --kf outputs/pointnav/840873_X_exactcol/kf \
        --out outputs/semantic/840873/sam3
"""
import argparse
import json
import os
import sys
import time

R3D = os.path.expanduser("~/Recon3D/server")
sys.path[:0] = [os.path.join(R3D, "vision"), R3D]

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

SCALE = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=os.path.expanduser("~/Recon3D/checkpoints/sam3/3c879f3/sam3.pt"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    import torch
    from recon3d.objects.vocab import VOCAB
    from recon3d_vision.sam3 import Sam3Runner, _to_numpy, _to_numpy_masks, label_map, merge_detections

    concepts = sorted({v.concept for v in VOCAB})
    os.makedirs(a.out, exist_ok=True)
    done = set()
    jl = os.path.join(a.out, "masks.jsonl")
    if os.path.exists(jl):
        done = {json.loads(l)["name"] for l in open(jl)}
    runner = Sam3Runner(a.ckpt, "cuda")
    idx = [json.loads(l) for l in open(os.path.join(a.kf, "index.jsonl"))][::a.stride]
    t0 = time.time()
    with open(jl, "a") as f:
        for k, r in enumerate(idx):
            if r["name"] in done:
                continue
            img = Image.open(os.path.join(a.kf, r["name"] + ".jpg")).convert("RGB")
            w, h = img.size
            dets = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = runner.processor.set_image(img)
                for c in concepts:
                    res = runner.processor.set_text_prompt(state=state, prompt=c)
                    sc = _to_numpy(res["scores"]).reshape(-1)
                    if len(sc) == 0:
                        continue
                    ms = _to_numpy_masks(res["masks"])
                    bs = _to_numpy(res["boxes"]).reshape(-1, 4)
                    for s, m, b in zip(sc, ms, bs):
                        if s < a.threshold:
                            continue
                        if m.shape != (h, w):
                            m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
                        dets.append((c, float(s), m, np.clip(b, 0, [w, h, w, h])))
            merged = merge_detections(dets, (h, w))
            np.savez_compressed(os.path.join(a.out, r["name"] + ".npz"), labels=label_map(merged, (h, w), scale=SCALE))
            f.write(json.dumps(dict(name=r["name"], masks=[dict(id=i + 1, concepts=m["concepts"], box=m["box"], area=m["area"])
                                                          for i, m in enumerate(merged)])) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"{k}/{len(idx)} {(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
    json.dump(dict(concepts=concepts, scale=SCALE, vocab=[dict(en=v.en, zh=v.zh, level=v.level, concept=v.concept, h=[v.h_min, v.h_max],
                                                             l=[v.l_min, v.l_max], supports=sorted(v.supports)) for v in VOCAB]),
              open(os.path.join(a.out, "vocab.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
