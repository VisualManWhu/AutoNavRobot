#!/usr/bin/env python3
"""Case checks for the O1 pass criteria, from eval_obj.json per-GT coverage:
  * kitchen run / large cabinets: how many predictions cover each GT (> 20 %), best cover, attribution;
  * chairs side by side: is any prediction covering two chairs (> 20 % each)?

    .venv/bin/python -m autonav.objects.cases --methods s2 mc o1
"""
import argparse
import json
import os
from collections import defaultdict

from autonav.objects.scene import OUT

CASES = {"0016": dict(cabinets=["244", "245", "236", "313", "116"], chairs=["170", "171", "172", "173", "299", "300", "331", "332"]),
         "0013": dict(cabinets=["99", "107", "116", "91", "109"], chairs=["387", "389", "390", "391"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    a = ap.parse_args()
    L = []
    for s, c in CASES.items():
        for m in a.methods:
            p = os.path.join(OUT, s, m, "eval_obj.json")
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            per = {g["gid"]: g for layer in ("L1", "L2") for g in r[layer]["per_gt"]}
            cab = []
            for gid in c["cabinets"]:
                g = per.get(gid)
                if g:
                    cab.append(f"{gid} {g['label']}: {g['attr']}, covers {g['covers'][:3]}")
            by_pred = defaultdict(list)
            for gid in c["chairs"]:
                g = per.get(gid)
                if not g:
                    continue
                for pid, cv in g["covers"]:
                    by_pred[pid].append(gid)
            merged = {pid: gs for pid, gs in by_pred.items() if len(gs) >= 2}
            ch = [f"{gid}: {per[gid]['attr']} {per[gid]['covers'][:2]}" for gid in c["chairs"] if gid in per]
            L.append(f"## {s} {m}\n- cabinets: " + "; ".join(cab) + f"\n- chairs: " + "; ".join(ch)
                     + f"\n- predictions covering >= 2 chairs: {merged or 'none'}\n")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "cases.md"), "w").write(txt)


if __name__ == "__main__":
    main()
