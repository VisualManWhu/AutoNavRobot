#!/usr/bin/env python3
"""Aggregate the semantic-navigation campaign (official 'report' criterion) into one table + pooled statistics.

  python3 scripts/semnav_report.py [--out docs/semnav/campaign_report.json]

Reads outputs/semnav/<scene>_<cfg><set>/semnav_eval_strict.json for the GT tier and the three own-memory configs.
"""
import argparse
import json
import os
import statistics as st

SCENES = [("840873", "0016"), ("840910", "0013")]
SETS = [("", "orig"), ("_set2", "set2")]
CFGS = [("gt_report", "GT labels (upper bound)"), ("rep_own", "own memory, pre-built"),
        ("rep_own_explore", "own memory, pre-built + explore"), ("rep_cold_safeexplore", "cold start + safe explore")]
CAUSE = {"not_found": "not in memory / not found", "report_error": "position/report error",
         "wrong_target": "wrong target", "navigation": "navigation", "fall": "fall"}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def load(scene, cfg, s):
    p = f"outputs/semnav/{scene}_{cfg}{s}/semnav_eval_strict.json"
    return json.load(open(p)) if os.path.exists(p) else None


def summarise(rows):
    n = len(rows)
    succ = sum(r["success"] for r in rows)
    s150 = sum(r["success"] and (r.get("time_s") or 1e9) <= 150 for r in rows)
    claimed = [r for r in rows if r.get("claimed")]
    rep = [r["report"] for r in claimed if r.get("report")]
    repc = [r["report"] for r in claimed if r.get("report") and r["why"] != "wrong_target"]
    causes = {}
    for r in rows:
        if not r["success"]:
            causes[r["why"]] = causes.get(r["why"], 0) + 1
    t = [r["time_s"] for r in rows if r["success"] and r.get("time_s") is not None]
    by_kind = {k: (sum(r["success"] for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows))
               for k in ("object", "relation")}
    return dict(n=n, success=succ, within150=s150, claimed=len(claimed),
                false_claims=sum(1 for r in claimed if r["why"] == "wrong_target"),
                bear=[x["bear_err"] for x in rep], dist=[x["dist_err"] * 100 for x in rep],
                bearc=[x["bear_err"] for x in repc], distc=[x["dist_err"] * 100 for x in repc],
                causes=causes, mean_time=(sum(t) / len(t)) if t else None,
                falls=sum(r.get("falls", 0) for r in rows), by_kind=by_kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/semnav/campaign_report.json")
    a = ap.parse_args()
    table, pooled = [], {}
    for cfg, label in CFGS:
        allrows = []
        for s, sname in SETS:
            for scene, short in SCENES:
                rows = load(scene, cfg, s)
                if rows is None:
                    table.append(dict(cfg=cfg, label=label, set=sname, scene=short, missing=True))
                    continue
                allrows += rows
                d = summarise(rows)
                table.append(dict(cfg=cfg, label=label, set=sname, scene=short, **{k: v for k, v in d.items()
                                                                                      if k not in ("bear", "dist", "bearc", "distc")},
                                  bear_med=st.median(d["bear"]) if d["bear"] else None,
                                  dist_med=st.median(d["dist"]) if d["dist"] else None))
        if allrows:
            d = summarise(allrows)
            pooled[cfg] = dict(label=label, n=d["n"], success=d["success"], within150=d["within150"],
                               claimed=d["claimed"], false_claims=d["false_claims"], causes=d["causes"],
                               falls=d["falls"], by_kind=d["by_kind"], mean_time=d["mean_time"],
                               bear_med=st.median(d["bear"]), bear_p90=pct(d["bear"], .9),
                               dist_med=st.median(d["dist"]), dist_p90=pct(d["dist"], .9),
                               right_n=len(d["bearc"]), bearc_med=st.median(d["bearc"]),
                               bearc_p90=pct(d["bearc"], .9), distc_med=st.median(d["distc"]),
                               distc_p90=pct(d["distc"], .9),
                               bearc_ok=sum(b < 30 for b in d["bearc"]), distc_ok=sum(x < 30 for x in d["distc"]),
                               bear_ok=sum(b < 30 for b in d["bear"]), dist_ok=sum(x < 30 for x in d["dist"]),
                               both_ok=sum(b < 30 and x < 30 for b, x in zip(d["bear"], d["dist"])))
    json.dump(dict(table=table, pooled=pooled), open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"{'config':<34}{'set':<6}{'scene':<6}{'succ':>6}{'<=150s':>8}{'claim':>7}{'wrong':>7}"
          f"{'bear°':>7}{'dist cm':>9}  causes")
    for r in table:
        if r.get("missing"):
            print(f"{r['label']:<34}{r['set']:<6}{r['scene']:<6}  (missing)")
            continue
        print(f"{r['label']:<34}{r['set']:<6}{r['scene']:<6}{r['success']:>3}/20{r['within150']:>8}{r['claimed']:>7}"
              f"{r['false_claims']:>7}{r['bear_med']:>7.1f}{r['dist_med']:>9.0f}  {r['causes']}")
    print()
    for cfg, p in pooled.items():
        print(f"{p['label']}: {p['success']}/{p['n']} ({100 * p['success'] / p['n']:.0f}%), <=150 s {p['within150']}, "
              f"false claims {p['false_claims']}/{p['claimed']}, bearing med {p['bear_med']:.1f}° p90 "
              f"{p['bear_p90']:.0f}°, dist med {p['dist_med']:.0f} cm p90 {p['dist_p90']:.0f} cm, "
              f"report ok {p['both_ok']}/{p['claimed']}; correct-target reports n={p['right_n']}: bearing med "
              f"{p['bearc_med']:.1f}° p90 {p['bearc_p90']:.0f}° (<30° {p['bearc_ok']}), dist med {p['distc_med']:.0f} cm "
              f"p90 {p['distc_p90']:.0f} cm (<30 cm {p['distc_ok']}); causes {p['causes']}, by kind {p['by_kind']}, falls {p['falls']}")


if __name__ == "__main__":
    main()
