"""Summarize a --cmd_seq 'wedged' test: push into an obstacle, then turn, then back off.
Usage: python3 sim/stuck_test.py outputs/<run>/trajectory_log.json ..."""
import json, math, sys

for path in sys.argv[1:]:
    L = json.load(open(path))
    def phase(vx, wz):
        return [l for l in L if abs(l["vx_cmd"] - vx) < 1e-6 and abs(l["wz_cmd"] - wz) < 1e-6]
    push, turn, back = phase(0.4, 0.0), phase(0.0, 0.8), phase(-0.3, 0.0)
    def dyaw(seg):
        tot = 0.0
        for a, b in zip(seg, seg[1:]):
            tot += math.atan2(math.sin(math.radians(b["yaw"] - a["yaw"])), math.cos(math.radians(b["yaw"] - a["yaw"])))
        return math.degrees(tot)
    def dist(seg):
        return math.hypot(seg[-1]["pos"][0] - seg[0]["pos"][0], seg[-1]["pos"][1] - seg[0]["pos"][1]) if seg else 0
    print(f"{path}: max tilt {max(l['tilt'] for l in L):.0f} deg, min height {min(l['pos'][2] for l in L):.2f} m, "
          f"push moved {dist(push):.2f} m, turned {dyaw(turn):.0f} deg (cmd 0.8 rad/s x {len(turn)*0.02:.0f} s), "
          f"backed off {dist(back):.2f} m, max body contact {max(l['nonfoot_contact'] for l in L):.0f} N")
