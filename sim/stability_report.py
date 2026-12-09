"""Summarize a --cmd_test trajectory_log.json: per command, body roll/pitch, height, tracking of vx / wz."""
import collections
import json
import statistics as st
import sys

for path in sys.argv[1:]:
    L = json.load(open(path))
    g = collections.defaultdict(list)
    for l in L:
        if l["t"] >= 1.5:
            g[(l["vx_cmd"], l["wz_cmd"])].append(l)
    print(f"== {path}")
    print(f"{'cmd (vx,wz)':>12} | {'|roll| mean/max':>15} | {'pitch mean':>10} | {'tilt max':>8} | {'height':>6} | {'vx':>5} | {'wz':>5}")
    for k, v in g.items():
        v = v[25:] if len(v) > 50 else v  # skip the transition
        print(f"{str(k):>12} | {st.mean(abs(x['roll']) for x in v):6.1f} / {max(abs(x['roll']) for x in v):5.1f} | "
              f"{st.mean(x['pitch'] for x in v):10.1f} | {max(x['tilt'] for x in v):8.1f} | "
              f"{st.mean(x['pos'][2] for x in v):6.2f} | {st.mean(x['vx'] for x in v):5.2f} | {st.mean(x['wz'] for x in v):5.2f}")
