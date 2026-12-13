#!/usr/bin/env python3
"""Collect eval_obj.json of several methods into one markdown table (outputs/objects/summary.md).

    .venv/bin/python -m autonav.objects.summary --methods s2 m2 mc o1
"""
import argparse
import json
import os

from autonav.objects.scene import OUT


def row(r, layer):
    x = r[layer]
    c = x["cls"]["iou"]
    return (f"{c['prec']:.0%} ({c['tp']}/{c['n_pred']}) | {c['rec']:.0%} ({c['tps']}/{c['n_seen']}) | "
            f"{x['cls']['center']['prec']:.0%} / {x['cls']['center']['rec']:.0%} | "
            f"{(x['cls'].get('piou') or {}).get('prec', float('nan')):.0%} / {(x['cls'].get('piou') or {}).get('rec', float('nan')):.0%} | "
            f"{x['agn_rec']:.0%} | {x['over']:.0%} | "
            f"{x['frag']:.0%} | {x['under']:.0%} ({x['n_under_p']}/{x['n_cover_p']}) | {x['part_hit']:.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--scenes", nargs="+", default=["0016", "0013"])
    ap.add_argument("--out", default=os.path.join(OUT, "summary.md"))
    a = ap.parse_args()
    L = []
    for layer in ("L1", "L2"):
        L.append(f"\n### {layer}\n")
        L.append("| scene | method | #inst | P (IoU>=0.25) | R seen (IoU>=0.25) | P / R centre 1 m | P / R point IoU | class-agnostic R | over-seg | "
                 "fragmented | under-seg (preds) | part hit |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in a.scenes:
            for m in a.methods:
                p = os.path.join(OUT, s, m, "eval_obj.json")
                if not os.path.exists(p):
                    continue
                r = json.load(open(p))
                L.append(f"| {s} | {m} | {r['n_pred']} | {row(r, layer)} |")
    L.append("\n### attribution of seen GT (found / split / merged / partial / missed)\n")
    L.append("| scene | method | L1 | L2 |")
    L.append("|---|---|---|---|")
    for s in a.scenes:
        for m in a.methods:
            p = os.path.join(OUT, s, m, "eval_obj.json")
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            f = lambda d: " / ".join(str(d.get(k, 0)) for k in ("found", "split", "merged", "partial", "missed"))
            L.append(f"| {s} | {m} | {f(r['L1']['attribution'])} | {f(r['L2']['attribution'])} |")
    txt = "\n".join(L)
    print(txt)
    open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
