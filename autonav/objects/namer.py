#!/usr/bin/env python3
"""O3n: category check with the local Qwen3-VL on top of a finished run (default O3d).

Asked objects: every object without a category, and every object of a confusable category (TV / picture frame -
posters and range hoods were called TV; speaker - a washing machine; lamp - a range hood; sink - a counter top).
Per object: its 2-3 best keyframes (most of its points visible, at least 15 frames apart), each cropped around the
object with its outline drawn, side by side; open question "what is the outlined object? one short Chinese noun".
The answer is mapped to the vocabulary (ZH2C, the vocabulary's Chinese names plus a few synonyms) or kept as an open
name (e.g. 吸油烟机, 洗衣机, 海报). A mapped vocabulary concept is rejected only if the object is clearly larger
than the concept's size prior (+0.3 m), as in the O3 label gate. Objects not asked keep their label.

    .venv/bin/python -m autonav.objects.namer --scene 0016h [--src o3d --out o3n]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import Counter

import cv2
import numpy as np

from autonav.objects.o1 import VLM_PY
from autonav.objects.scene import Scene
from autonav.objects.viz import best_frames

CONFUSABLE = {"tv", "picture frame", "speaker", "lamp", "sink", "monitor", "air conditioner", "refrigerator"}
PROMPT = ("这几张图是同一个室内场景的不同视角，黄色轮廓圈出的是同一个物体。它是什么东西？"
          "只用一个简短的中文名词回答（例如：柜子、洗衣机、吸油烟机、海报、电视、灶台、门、玩偶）。")
EXTRA = {"电视机": "tv", "海报": None, "挂画": "picture frame", "装饰画": "picture frame", "画": "picture frame", "画框": "picture frame",
         "相框": "picture frame", "照片": "picture frame", "盆栽": "potted plant", "绿植": "potted plant", "花": "potted plant",
         "植物": "potted plant", "橱柜": "cabinet", "柜": "cabinet", "储物柜": "cabinet", "鞋柜": "cabinet", "电视柜": "cabinet",
         "吊柜": "cabinet", "书柜": "bookshelf", "置物架": "shelf", "架子": "shelf", "搁板": "shelf", "层板": "shelf",
         "床头柜": "nightstand", "餐桌": "table", "桌子": "table", "桌": "table", "台灯": "lamp", "吊灯": "lamp", "灯": "lamp",
         "落地灯": "floor lamp", "吸顶灯": "ceiling light", "靠垫": "pillow", "抱枕": "pillow", "枕头": "pillow", "被子": None,
         "音响": "speaker", "水龙头": None, "洗手台": "sink", "洗漱台": "sink", "洗手盆": "sink", "水池": "sink", "椅": "chair",
         "凳": "stool", "衣服": "hanging clothes", "镜": "mirror", "钟表": "clock", "时钟": "clock", "挂钟": "clock"}


def zh2concept(sc):
    m = {v["zh"]: c for c, v in sc.vocab.items()}
    for k, c in EXTRA.items():
        m.setdefault(k, c)
    return m


def clean(ans):
    a = ans.strip().strip("。.！!，,：: \n\"'“”")
    for p in ("这是", "是", "一个", "一台", "一张", "一把", "一盏", "一幅"):
        if a.startswith(p):
            a = a[len(p):]
    return a[:12]


def crop_views(sc, ids, out_png, k=3):
    sel = np.zeros(len(sc.points), bool)
    sel[ids] = True
    tiles = []
    for f in best_frames(sc, ids, k, min_gap=15):
        img = sc.rgb_image(f).copy()
        px = np.asarray(sc.pix[f])
        mk = np.where(px >= 0, sel[np.maximum(px, 0)], False).astype(np.uint8)
        if mk.sum() < 8:
            continue
        mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 0, 0), 4)
        cv2.drawContours(img, cs, -1, (255, 230, 0), 2)
        ys, xs = np.nonzero(mk)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        w = max(xs.max() - xs.min(), 120) * 1.8
        h = max(ys.max() - ys.min(), 90) * 1.8
        w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
        X0, Y0 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
        X1, Y1 = int(min(cx + w / 2, img.shape[1])), int(min(cy + h / 2, img.shape[0]))
        crop = img[Y0:Y1, X0:X1]
        s = min(400 / crop.shape[1], 300 / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)))
        t = np.full((300, 400, 3), 255, np.uint8)
        t[:crop.shape[0], :crop.shape[1]] = crop
        tiles.append(t)
    if not tiles:
        return False
    m = np.concatenate(tiles, 1)
    cv2.imwrite(out_png, m[:, :, ::-1])
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--src", default="o3d")
    ap.add_argument("--out", default="o3n")
    a = ap.parse_args()
    sc = Scene(a.scene)
    src = os.path.join(sc.c["out"], a.src)
    out = os.path.join(sc.c["out"], a.out)
    os.makedirs(os.path.join(out, "vlm"), exist_ok=True)
    J = json.load(open(os.path.join(src, "objects.json")))
    Z = np.load(os.path.join(src, "objects_points.npz"))
    zmap = zh2concept(sc)
    reqs, asked = [], {}
    for o in J["objects"]:
        lab = o.get("label")
        if lab and lab not in CONFUSABLE:
            continue
        ids = Z[str(o["id"])]
        if len(ids) < 30:
            continue
        png = os.path.join(out, "vlm", f"obj{o['id']:03d}.png")
        if crop_views(sc, ids, png):
            reqs.append(dict(id=f"{a.scene}_{o['id']}", image=png, prompt=PROMPT))
            asked[o["id"]] = "unnamed" if not lab else "confusable"
    rq = os.path.join(out, "vlm", "requests.jsonl")
    with open(rq, "w") as f:
        for r in reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ans_path = os.path.join(out, "vlm", "answers.jsonl")
    t0 = time.time()
    if reqs:
        subprocess.run([VLM_PY, os.path.join(os.path.dirname(__file__), "vlm_judge.py"), "--req", rq, "--out", ans_path], check=True)
    dt = time.time() - t0
    ans = {json.loads(l)["id"]: json.loads(l) for l in open(ans_path)} if os.path.exists(ans_path) else {}
    changes = []
    for o in J["objects"]:
        if o["id"] not in asked:
            continue
        r = ans.get(f"{a.scene}_{o['id']}")
        if r is None:
            continue
        name = clean(r["answer"])
        c = zmap.get(name)
        if c is None:  # partial match ("白色柜子" -> 柜子)
            for k_, v_ in sorted(zmap.items(), key=lambda kv: -len(kv[0])):
                if k_ and k_ in name:
                    name_c = v_
                    c = name_c
                    break
        lo, hi = np.array(o["lo"]), np.array(o["hi"])
        size_ok = True
        if c and c in sc.vocab:
            v = sc.vocab[c]
            size_ok = max(hi[:2] - lo[:2]) <= v["l"][1] + 0.3 and hi[2] - lo[2] <= v["h"][1] + 0.3
        new = c if (c and size_ok) else (None if c else name)  # open name kept when it maps to nothing
        if c and not size_ok:
            new = o.get("label")  # VLM's concept clearly too small for this object: keep the old label
        o["vlm"] = dict(answer=r["answer"], name=name, concept=c, size_ok=size_ok, why=asked[o["id"]])
        if new != o.get("label"):
            changes.append((o["id"], o.get("label"), new, r["answer"]))
            o["label_before_vlm"] = o.get("label")
            o["label"] = new
            if new and new not in sc.vocab:
                o["open_name"] = new
    J.setdefault("stats", {})["namer"] = dict(asked=len(asked), unnamed=sum(v == "unnamed" for v in asked.values()),
                                              confusable=sum(v == "confusable" for v in asked.values()), vlm_seconds=round(dt, 1),
                                              changed=len(changes))
    json.dump(J, open(os.path.join(out, "objects.json"), "w"), indent=0, default=float, ensure_ascii=False)
    shutil.copy(os.path.join(src, "objects_points.npz"), os.path.join(out, "objects_points.npz"))
    json.dump(changes, open(os.path.join(out, "vlm", "changes.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[{a.scene}] asked {len(asked)} ({J['stats']['namer']['unnamed']} unnamed, {J['stats']['namer']['confusable']} confusable), "
          f"VLM {dt:.0f} s, {len(changes)} labels changed")
    for ch in changes:
        print("  ", ch)


if __name__ == "__main__":
    main()
