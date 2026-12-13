#!/usr/bin/env python3
"""Evidence cards for O1 large objects (layer L1): per object the three keyframes that see most of it with the
object's own points highlighted, label / votes / fragments / size and its best GT box; plus every VLM decision with
the mosaic the model saw. -> outputs/objects/<scene>/<method>/cards/index.html

    .venv/bin/python -m autonav.objects.cards --scene 0016 --method o1
"""
from __future__ import annotations

import argparse
import html
import json
import os

import cv2
import numpy as np

from autonav.objects.eval_obj import load_gt
from autonav.objects.scene import Scene
from autonav.objects.viz import best_frames
from autonav.semantic.eval3d import iou3d


def view(sc, f, sel):
    img = sc.rgb_image(f).astype(np.float32)
    px = np.asarray(sc.pix[f])
    m = np.where(px >= 0, sel[np.maximum(px, 0)], False).astype(np.uint8)
    m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    img[m == 0] *= 0.45
    img = img.astype(np.uint8).copy()
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, (255, 230, 0), 2)
    return cv2.resize(img, (320, 240))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--method", default="o1")
    ap.add_argument("--all", action="store_true", help="cards for every object, not only L1")
    a = ap.parse_args()
    sc = Scene(a.scene)
    d = os.path.join(sc.c["out"], a.method)
    J = json.load(open(os.path.join(d, "objects.json")))
    z = np.load(os.path.join(d, "objects_points.npz"))
    gts = [g for g in load_gt(sc.c["labels"]) if g["layer"] in ("L1", "L2")]
    out = os.path.join(d, "cards")
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    cards = []
    objs = [o for o in J["objects"] if a.all or o.get("layer") == "L1"]
    for o in sorted(objs, key=lambda o: -o["n_pts"]):
        ids = z[str(o["id"])]
        sel = np.zeros(len(sc.points), bool)
        sel[ids] = True
        fr = best_frames(sc, ids, 3, min_gap=10)
        im = np.concatenate([view(sc, f, sel) for f in fr], 1)
        name = f"obj{o['id']:03d}.jpg"
        cv2.imwrite(os.path.join(out, "img", name), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        lo, hi = np.array(o["lo"]), np.array(o["hi"])
        best = max(((iou3d(lo, hi, g["lo"], g["hi"]), g) for g in gts), key=lambda t: t[0], default=(0, None))
        top = sorted(o["votes"].items(), key=lambda kv: -kv[1])[:3]
        why = o.get("why", {})
        cards.append(f"""<article><img src="img/{name}" loading="lazy"><div><b>#{o['id']} {html.escape(o['label'] or '(unlabelled)')}</b>
 &middot; {why.get('n_fragments', 1)} fragment(s) &middot; {o['n_masks']} masks / {o['n_frames']} frames &middot; size {hi[0]-lo[0]:.2f} x {hi[1]-lo[1]:.2f} x {hi[2]-lo[2]:.2f} m<br>
votes: {html.escape(', '.join(f'{k} {v:.1f}' for k, v in top))}<br>
best GT: {html.escape(best[1]['label']) + f' (IoU {best[0]:.2f})' if best[1] is not None and best[0] > 0 else '-'}</div></article>""")
    dec = []
    p = os.path.join(d, "vlm", "decisions.json")
    if os.path.exists(p):
        for r in json.load(open(p)):
            dec.append(f"""<article><img src="../{html.escape(r['image'])}" loading="lazy"><div><b>{'MERGE' if r['merge'] else 'apart'}</b>
 &middot; red = {html.escape(r['a'])}, blue = {html.escape(r['b'])} &middot; {html.escape(r['why'])} &middot; contact {r['contact']}<br>
Qwen3-VL: {html.escape(r['answer'])}</div></article>""")
    st = J.get("stats", {})
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{a.scene} {a.method} L1 evidence</title>
<style>body{{font-family:system-ui,sans-serif;margin:20px;background:#f4f4f4;color:#222}}article{{background:#fff;margin:10px 0;padding:8px;border-radius:6px}}
article img{{max-width:100%;display:block;margin-bottom:6px}}h2{{margin-top:28px}}</style>
<h1>{a.scene} &middot; {a.method} &middot; large objects (L1)</h1>
<p>{len(cards)} L1 objects. Fragments after view consensus {st.get('fragments', '-')}, automatic merges {st.get('auto_merges', '-')},
ambiguous pairs {st.get('ambiguous', '-')}, VLM calls {st.get('vlm_calls', '-')} ({st.get('vlm_merge', '-')} merged).</p>
<h2>Objects</h2>{''.join(cards)}<h2>VLM decisions</h2>{''.join(dec) or '<p>none</p>'}</html>"""
    open(os.path.join(out, "index.html"), "w").write(page)
    print(os.path.join(out, "index.html"))


if __name__ == "__main__":
    main()
