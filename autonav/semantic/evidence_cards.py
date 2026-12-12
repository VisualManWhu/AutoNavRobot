#!/usr/bin/env python3
"""Object evidence cards: one card per 3D instance (instances3d.py) with its best view (mask outline drawn on the
keyframe), label + vote, size, number of views, and the GT match (class-specific / class-agnostic IoU) - an HTML page
for checking the semantic map by eye.

    .venv/bin/python -m autonav.semantic.evidence_cards --objects outputs/semantic/840873/s2/objects.json \
        --kf outputs/pointnav/840873_X_exactcol/kf --sam3 outputs/semantic/840873/sam3 \
        --labels data/InteriorGS/0016_840873/labels.json --out outputs/semantic/840873/cards
"""
import argparse
import html
import json
import os

import cv2
import numpy as np

from autonav.semantic.eval3d import gt_objects, iou3d, to_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", required=True)
    ap.add_argument("--kf", required=True)
    ap.add_argument("--sam3", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Object evidence cards")
    a = ap.parse_args()
    objs = json.load(open(a.objects))["objects"]
    gts = [g for g in gt_objects(a.labels) if not g["struct"]]
    scale = json.load(open(os.path.join(a.sam3, "vocab.json")))["scale"]
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    cards = []
    for o in sorted(objs, key=lambda o: (o["label"] is None, o["label"] or "", -o["n_frames"])):
        lo, hi = np.array(o["lo"]), np.array(o["hi"])
        best = max(((iou3d(lo, hi, g["lo"], g["hi"]), g) for g in gts), key=lambda z: z[0], default=(0, None))
        cls = to_class(o["label"])
        if best[0] >= 0.25:
            ok = "match" if (cls and cls == best[1]["cls"]) else ("instance ok, class " + ("differs" if cls else "n/a"))
        else:
            ok = "no GT object"
        f, mid = o["best_view"]["frame"], o["best_view"]["mask"]
        img = cv2.imread(os.path.join(a.kf, f + ".jpg"))
        lab = np.load(os.path.join(a.sam3, f + ".npz"))["labels"]
        m = cv2.resize((lab == mid).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 230, 255), 3)
        name = f"obj{o['id']:03d}.jpg"
        cv2.imwrite(os.path.join(a.out, "img", name), cv2.resize(img, (480, 360)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        size = hi - lo
        top = sorted(o["votes"].items(), key=lambda kv: -kv[1])[:3]
        cards.append(dict(img=f"img/{name}", label=o["label"] or "(unlabelled)", cls=cls or "-", ok=ok,
                          gt=f"{best[1]['label']} (IoU {best[0]:.2f})" if best[1] is not None and best[0] > 0 else "-",
                          votes=", ".join(f"{k} {v:.1f}" for k, v in top), views=o["n_frames"],
                          size=f"{size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m", rej="; ".join(o.get("rejected", []))))
    n_ok = sum(c["ok"] == "match" for c in cards)
    rows = "\n".join(
        f"""<article class="card {'good' if c['ok'] == 'match' else ('mid' if c['ok'].startswith('instance') else 'bad')}">
<img src="{c['img']}" alt="{html.escape(c['label'])}" loading="lazy">
<h3>{html.escape(c['label'])} <span class="cls">{html.escape(c['cls'])}</span></h3>
<dl><dt>GT</dt><dd>{html.escape(c['gt'])} - <b>{html.escape(c['ok'])}</b></dd>
<dt>votes</dt><dd>{html.escape(c['votes'])}</dd><dt>views</dt><dd>{c['views']}</dd><dt>size</dt><dd>{c['size']}</dd>
{f"<dt>gate</dt><dd>{html.escape(c['rej'])}</dd>" if c['rej'] else ''}</dl></article>""" for c in cards)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(a.title)}</title>
<meta name="claude:search" content="A grid of object evidence cards from a 3D semantic mapping run in a simulated apartment. Each card shows the best camera view of one detected object with its mask outlined, its label, vote scores, size, number of views and whether it matches a ground-truth object. Colour-coded borders mark matches, partial matches and misses."><style>
:root{{--bg:#f6f6f4;--card:#fff;--ink:#222;--mute:#666;--good:#2e8b57;--mid:#c88a00;--bad:#c0392b;--line:#ddd}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#16181a;--card:#202326;--ink:#eee;--mute:#aaa;--line:#333}}}}
:root[data-theme="dark"]{{--bg:#16181a;--card:#202326;--ink:#eee;--mute:#aaa;--line:#333}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif;padding:16px}}
h1{{font-size:20px;margin:0 0 4px}} p.sum{{color:var(--mute);margin:0 0 16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--bad);border-radius:8px;overflow:hidden}}
.card.good{{border-left-color:var(--good)}} .card.mid{{border-left-color:var(--mid)}}
.card img{{width:100%;display:block;aspect-ratio:4/3;object-fit:cover}}
.card h3{{margin:8px 10px 4px;font-size:15px}} .cls{{color:var(--mute);font-weight:400;font-size:12px}}
dl{{margin:0 10px 10px;display:grid;grid-template-columns:auto 1fr;gap:2px 8px;font-size:12px}} dt{{color:var(--mute)}} dd{{margin:0;overflow-wrap:anywhere}}
</style></head><body><h1>{html.escape(a.title)}</h1>
<p class="sum">{len(cards)} instances; green = matches a GT object of the same class (3D IoU &ge; 0.25), amber = right object, other or no
evaluation class, red = no GT object there. Outline = the instance's mask in its best view.</p>
<div class="grid">{rows}</div></body></html>"""
    open(os.path.join(a.out, "index.html"), "w").write(page)
    print(f"{len(cards)} cards, {n_ok} class matches -> {a.out}/index.html")


if __name__ == "__main__":
    main()
