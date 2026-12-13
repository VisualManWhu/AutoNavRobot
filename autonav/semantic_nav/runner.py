#!/usr/bin/env python3
"""Navigation by semantic instructions (plan step 5b, N1): instruction -> target class (+ anchor) -> candidate objects
from the semantic memory -> Nav2 (default stack) to a viewpoint next to the object, facing it -> claim "found".

Memory tiers: --memory gt (labels.json landmarks from the task file: upper bound) or --memory topic (the dog's own
/semantic_memory from the perception node). Candidates: landmarks of the class (relation tasks: within RELATION_M of
an anchor-class landmark), nearest by planned path first; the next one is tried if the viewpoint is unreachable or
the drive fails, until the time limit. Logs per task (trajectory / plans / costmaps through PointNavRunner) for the
GT evaluation (autonav.semantic_nav.evaluate) and the videos.

    python3 -m autonav.semantic_nav.runner --tasks config/semnav_840873.json --log outputs/semnav/840873_gt/runs.json  (scripts/run_semnav.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

from autonav.semantic_nav.instruction import parse_instruction
from autonav.ros.pointnav_runner import PointNavRunner

RELATION_M = 1.2
ARRIVE_M = 2.0  # report criterion (user decision 2026-12-13): within 2 m of the target + direction / distance report


class SemNavRunner(PointNavRunner):
    def __init__(self, a):
        super().__init__(a)
        self.mem_gt = None
        self.memory = None
        if a.memory.startswith("file:"):
            mem = json.load(open(a.memory[5:]))
            self.mem_gt = [dict(id=str(l["id"]), label=max(l["class_votes"], key=l["class_votes"].get), center=l["center"],
                                extent=l["extent"], state=l.get("state", "CONFIRMED")) for l in mem["landmarks"]]
        self.explore = a.explore
        self.safe_explore = a.safe_explore
        self.report_mode = a.criterion == "report"
        self.seen = None  # camera coverage on the map grid (for exploration when the memory has no answer)
        self._cov_t = -1e9
        self.explored = []  # exploration targets already tried (reached or not) - never chosen again
        if a.memory == "topic":
            self.create_subscription(String, "/semantic_memory", lambda m: setattr(self, "memory", json.loads(m.data)), 10)

    # ---------------- camera coverage + exploration (memory has no usable candidate)
    def tick(self):
        super().tick()
        t = self.now()
        if self.explore and self.map is not None and t - self._cov_t >= 0.5:
            self._cov_t = t
            p = self.pose(retries=1)
            if p:
                self.update_coverage(p)

    def update_coverage(self, p, fov=np.radians(90), rng=3.5):
        m = self.map
        H, W = m.info.height, m.info.width
        if self.seen is None:
            self.seen = np.zeros((H, W), bool)
            self.occ = np.array(m.data, np.int16).reshape(H, W)
        res, ox, oy = m.info.resolution, m.info.origin.position.x, m.info.origin.position.y
        for a in np.linspace(p[2] - fov / 2, p[2] + fov / 2, 46):
            for k in np.arange(0.1, rng, res):
                c, r = int((p[0] + k * math.cos(a) - ox) / res), int((p[1] + k * math.sin(a) - oy) / res)
                if not (0 <= r < H and 0 <= c < W):
                    break
                self.seen[r, c] = True
                if self.occ[r, c] > 50:
                    break

    def explore_step(self, timeout):
        """go to the reachable place with the most unseen free area per metre of path, then look around."""
        if self.seen is None or self.map is None:
            return False
        m = self.map
        res, ox, oy = m.info.resolution, m.info.origin.position.x, m.info.origin.position.y
        free_unseen = ((self.occ == 0) & ~self.seen).astype(np.int32)
        if free_unseen.sum() < 50:
            return False
        ii = np.pad(free_unseen, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        k = int(2.0 / res)
        p = self.pose()
        step = int(0.5 / res)
        cands = []
        H, W = free_unseen.shape
        for r in range(k, H - k, step):
            for c in range(k, W - k, step):
                if self.occ[r, c] != 0:
                    continue
                gain = ii[r + k, c + k] - ii[r - k, c + k] - ii[r + k, c - k] + ii[r - k, c - k]
                if gain < 30:
                    continue
                x, y = ox + (c + 0.5) * res, oy + (r + 0.5) * res
                cands.append((gain / (1.0 + math.hypot(x - p[0], y - p[1])), x, y, gain))
        cands = [c for c in cands if all(math.hypot(c[1] - bx, c[2] - by) > 1.0 for bx, by in self.explored)]
        cands.sort(reverse=True)
        for _, x, y, gain in cands[:8]:
            g = self.safe_goal(x, y, p, radius=0.5, max_cost=20 if self.safe_explore else 40)  # (safe: open spots only)
            if g is None or self.plan_length(*g) is None:
                continue
            self.explored.append((x, y))
            self.log_state("exploring")
            self.rec["tries"].append(dict(explore=[round(g[0], 2), round(g[1], 2)], gain=int(gain)))
            self.go(g[0], g[1], math.atan2(g[1] - p[1], g[0] - p[0]), timeout=timeout)
            if not self.safe_explore or self.clear_around(0.5):
                self.do_spin()  # look around: the perception node updates the memory
            else:
                self.rec["tries"].append(dict(spin_skipped="obstacle within 0.5 m"))
            self.wait_s(1.0)
            self.log_state("navigating")
            return True
        return False

    def clear_around(self, r=0.5):
        """no /scan_l1 point within r of the body outline (turning in place there can catch a leg)."""
        if self.scan_l1 is None:
            return True
        a, rr = self.scan_l1
        ok = np.isfinite(rr)
        x, y = rr[ok] * np.cos(a[ok]), rr[ok] * np.sin(a[ok])
        dx = np.maximum(np.abs(x) - 0.36, 0)
        dy = np.maximum(np.abs(y) - 0.2, 0)
        return bool((np.hypot(dx, dy) > r).all())

    def stop_box_blocked(self):
        if self.scan_l1 is None:
            return False
        a, r = self.scan_l1
        ok = np.isfinite(r)
        x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        return int(((x > -0.38) & (x < 0.46) & (np.abs(y) < 0.24)).sum()) >= 4

    def open_heading(self, x, y, yaw):
        for _ in range(3):
            self.wait_s(0.5)
            if not self.stop_box_blocked():
                return yaw
            a, r = self.scan_l1
            rr = np.where(np.isfinite(r), r, 6.0)
            # most open direction (smoothed over +-20 deg), relative to the current heading
            k = max(1, int(np.radians(20) / max(abs(a[1] - a[0]), 1e-3)))
            sm = np.convolve(np.concatenate([rr[-k:], rr, rr[:k]]), np.ones(2 * k + 1) / (2 * k + 1), "valid")
            p = self.pose()
            yaw = (p[2] if p else yaw) + float(a[int(np.argmax(sm))])
            self.get_logger().info(f"start pose blocked in the stop box -> re-placed facing {math.degrees(yaw):.0f} deg")
            for _ in range(3):
                self.pub_reset.publish(String(data=f"{x} {y} {yaw}"))
                self.wait_s(0.3)
            self.wait_s(2.5)
        return yaw

    def landmarks(self):
        if self.mem_gt is not None:
            return self.mem_gt
        return (self.memory or {}).get("landmarks", [])

    def candidates(self, cls, anchor):
        L = [l for l in self.landmarks() if l["label"] == cls]
        L.sort(key=lambda l: l.get("state") != "CONFIRMED")
        if anchor:
            A = [l for l in self.landmarks() if l["label"] == anchor]
            L = [l for l in L if any(math.hypot(l["center"][0] - b["center"][0], l["center"][1] - b["center"][1]) < RELATION_M
                                     for b in A)]
        p = self.pose()
        L.sort(key=lambda l: math.hypot(l["center"][0] - p[0], l["center"][1] - p[1]) if p else 0)
        # re-rank the nearest few by the planned path to a reachable viewpoint (unreachable ones last)
        head, tail = L[:3], L[3:]
        scored = []
        self.vp_cache = {}
        for l in head:
            vp = self.viewpoint(l)
            self.vp_cache[str(l["id"])] = vp
            scored.append((vp[3] if vp else 1e9, l))
        scored.sort(key=lambda z: z[0])
        return [l for _, l in scored] + tail

    @staticmethod
    def box(lm):
        if "lo" in lm and "hi" in lm:
            return lm["lo"][0], lm["lo"][1], lm["hi"][0], lm["hi"][1]
        cx, cy, ex, ey = lm["center"][0], lm["center"][1], lm["extent"][0], lm["extent"][1]
        return cx - ex / 2, cy - ey / 2, cx + ex / 2, cy + ey / 2

    @staticmethod
    def box_dist(x, y, b):
        return math.hypot(max(b[0] - x, 0, x - b[2]), max(b[1] - y, 0, y - b[3]))

    @staticmethod
    def near_point(x, y, b):
        return min(max(x, b[0]), b[2]), min(max(y, b[1]), b[3])

    def report(self, q, lm):
        """what the dog tells: direction (deg, relative to its heading, + = left) and distance (m) to the nearest point
        of the remembered object's footprint; the centre-based values as a note."""
        b = self.box(lm)
        nx, ny = self.near_point(q[0], q[1], b)
        def rel(tx, ty):
            a = math.atan2(ty - q[1], tx - q[0]) - q[2]
            return math.degrees(math.atan2(math.sin(a), math.cos(a)))
        cx, cy = lm["center"][0], lm["center"][1]
        return dict(bearing_deg=round(rel(nx, ny), 1), dist_m=round(math.hypot(nx - q[0], ny - q[1]), 3),
                    bearing_center_deg=round(rel(cx, cy), 1), dist_center_m=round(math.hypot(cx - q[0], cy - q[1]), 3),
                    pose=[round(v, 3) for v in q])

    def los(self, x, y, b, near=0.3):
        """line of sight on the nav map from (x, y) to the nearest box point; occupied cells within `near` of the box
        belong to the object (same rule as the evaluation)."""
        m = self.map
        if m is None:
            return True
        if not hasattr(self, "_occ") or self._occ is None:
            self._occ = np.array(m.data, np.int16).reshape(m.info.height, m.info.width)
        res, ox, oy = m.info.resolution, m.info.origin.position.x, m.info.origin.position.y
        qx, qy = self.near_point(x, y, b)
        n = max(2, int(math.hypot(qx - x, qy - y) / (res / 2)))
        for s in np.linspace(0.15, 1.0, n):
            px, py = x + (qx - x) * s, y + (qy - y) * s
            if b[0] - near <= px <= b[2] + near and b[1] - near <= py <= b[3] + near:
                return True
            c, r = int((px - ox) / res), int((py - oy) / res)
            if 0 <= r < self._occ.shape[0] and 0 <= c < self._occ.shape[1] and self._occ[r, c] > 50:
                return False
        return True

    def viewpoint(self, lm):
        """stand-off measured from the footprint's EDGE (not half its longest side - long wardrobes): candidates on rings
        0.45 / 0.65 / 0.85 m outside the box, every 15 deg, the robot's side first; the reached cell must stay within
        0.95 m of the box (1.25 m for raised objects). Objects in small rooms: rings out to 1.2 m (doorways)."""
        b = self.box(lm)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        p = self.pose(retries=50)
        if p is None:
            return None
        raised = lm.get("lo", [0, 0, 0])[2] > 0.6 if "lo" in lm else lm["center"][2] - lm["extent"][2] / 2 > 0.6
        lim = 1.2 if raised else 0.8  # (report criterion: anywhere within ARRIVE_M of the box counts)
        if self.report_mode:
            lim = ARRIVE_M - 0.4  # margin for Nav2's goal tolerance
        ang0 = math.atan2(p[1] - cy, p[0] - cx)
        angs = sorted((math.radians(a) for a in range(0, 360, 15)),
                      key=lambda a: abs(math.atan2(math.sin(a - ang0), math.cos(a - ang0))))
        # last pass: small rooms - spots close to walls carry inflation cost ~50-70 (still far from lethal)
        passes = (((0.45, 0.65, 0.85), lim, 50), ((1.0, 1.2), lim + 0.35, 50), ((0.45, 0.65, 0.85, 1.0), lim + 0.2, 85))
        if self.report_mode:  # any easy spot within reach: no line of sight needed, wide rings, low cost first
            passes = (((0.6, 0.9, 1.2), lim, 40), ((0.6, 0.9, 1.2, 1.4), lim + 0.2, 85))
        for rings, limit, max_cost in passes:
            for a in angs:
                dx, dy = math.cos(a), math.sin(a)
                # exit point of the ray from the centre through the box, then out by the ring distance
                tx = (b[2] - cx) / dx if dx > 1e-6 else ((b[0] - cx) / dx if dx < -1e-6 else 1e9)
                ty = (b[3] - cy) / dy if dy > 1e-6 else ((b[1] - cy) / dy if dy < -1e-6 else 1e9)
                te = min(tx, ty)
                for d in rings:
                    x, y = cx + (te + d) * dx, cy + (te + d) * dy
                    g = self.safe_goal(x, y, p, radius=0.15, max_cost=max_cost)
                    if g is None or self.box_dist(g[0], g[1], b) > limit:
                        continue
                    if not raised and not self.report_mode and not self.los(g[0], g[1], b):
                        continue
                    L = self.plan_length(*g)
                    if L is not None:
                        nx, ny = self.near_point(g[0], g[1], b)
                        return g[0], g[1], math.atan2(ny - g[1], nx - g[0]), L
        return None

    def face(self, x, y, tol=0.1, max_s=8.0):
        t0 = self.now()
        while self.now() - t0 < max_s:
            p = self.pose(retries=2)
            if p is None:
                self.wait_s(0.1)
                continue
            err = math.atan2(y - p[1], x - p[0]) - p[2]
            err = math.atan2(math.sin(err), math.cos(err))
            if abs(err) < tol:
                break
            m = Twist()
            m.angular.z = math.copysign(0.6, err)
            self.pub_cmd.publish(m)
            self.wait_s(0.05)
        self.pub_cmd.publish(Twist())

    def run_task(self, task):
        x, y, yaw = task["start"]
        for _ in range(3):
            self.pub_reset.publish(String(data=f"{x} {y} {yaw}"))
            self.wait_s(0.3)
        self.wait_s(3.0)
        # episode setup: a random start heading can face a wall inside the collision_monitor stop box (0.44 m ahead),
        # which blocks every motion incl. turning - then re-place the robot at the same spot facing the open side
        yaw = self.open_heading(x, y, yaw)
        self.clear_costmaps()
        self.wait_s(1.0)
        cls, anchor = parse_instruction(task["instruction"])
        f0, r0 = self.falls, self.n_recoveries
        self.rec = dict(id=task["id"], bin=task["kind"], start=task["start"], goal=[x, y], shortest_m=0.0,
                        timeout_s=task["time_limit_s"], traj=[], plans=[], states=[], path_m=0.0, goal_t=None,
                        instruction=task["instruction"], parsed=dict(cls=cls, anchor=anchor), tries=[])
        t0 = self.now()
        self.rec["t_start"] = round(t0, 2)
        self.log_state("navigating")
        claimed, chosen = False, None
        if cls is None:
            self.rec["tries"].append(dict(reason="instruction not understood"))
        else:
            tried = set()
            while self.now() - t0 < task["time_limit_s"] - 8:
                cands = [l for l in self.candidates(cls, anchor) if str(l["id"]) not in tried]
                if not cands:
                    if not self.explore or not self.explore_step(min(40.0, task["time_limit_s"] - (self.now() - t0) - 5)):
                        break
                    continue
                lm = cands[0]
                tried.add(str(lm["id"]))
                remaining = task["time_limit_s"] - (self.now() - t0)
                cache = getattr(self, "vp_cache", {})
                vp = cache.pop(str(lm["id"])) if str(lm["id"]) in cache else self.viewpoint(lm)
                if vp is None:
                    self.rec["tries"].append(dict(id=lm["id"], reason="no reachable viewpoint"))
                    continue
                self.rec["goal"] = [round(lm["center"][0], 3), round(lm["center"][1], 3)]
                # per-candidate budget: one wedged drive must not eat the whole task (try the next candidate)
                budget = min(remaining - 3, max(45.0, 30.0 + 2.5 * vp[3] / 0.35))
                ok = self.go(vp[0], vp[1], vp[2], timeout=budget)
                p = self.pose()
                b = self.box(lm)
                arrived = p and (self.box_dist(p[0], p[1], b) <= ARRIVE_M - 0.2 if self.report_mode
                                 else math.hypot(p[0] - vp[0], p[1] - vp[1]) < 0.35)
                if arrived:
                    if not self.report_mode:
                        for _ in range(2):  # face the near side of the footprint, check, retry once
                            q = self.pose()
                            nx, ny = self.near_point(q[0], q[1], b) if q else (lm["center"][0], lm["center"][1])
                            if q and math.hypot(nx - q[0], ny - q[1]) < 0.05:
                                nx, ny = lm["center"][0], lm["center"][1]
                            self.face(nx, ny, tol=0.1, max_s=12.0)
                            q = self.pose()
                            if q and abs(math.atan2(math.sin(math.atan2(ny - q[1], nx - q[0]) - q[2]),
                                                    math.cos(math.atan2(ny - q[1], nx - q[0]) - q[2]))) < 0.25:
                                break
                    q = self.pose()
                    self.rec["report"] = self.report(q, lm)
                    self.get_logger().info(f"report: the {lm['label']} is {self.rec['report']['bearing_deg']:+.0f} deg, "
                                           f"{self.rec['report']['dist_m']:.2f} m away")
                    claimed, chosen = True, lm["id"]
                    self.rec["tries"].append(dict(id=lm["id"], reason="arrived"))
                    break
                self.rec["tries"].append(dict(id=lm["id"], reason="drive failed" if not ok else "stopped short"))
        t_end = self.now()
        p = self.pose()
        self.rec.update(result="claimed" if claimed else "not_found", chosen=chosen, t_end=round(t_end, 2),
                        time_s=round(t_end - t0, 1), final_pose=[round(v, 3) for v in p] if p else None,
                        falls=self.falls - f0, recoveries=self.n_recoveries - r0, final_dist=None)
        self.log_state("claimed" if claimed else "not_found")
        rec, self.rec = self.rec, None
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--memory", default="gt", help="gt | topic | file:<SemanticMap3D json in the map frame>")
    ap.add_argument("--explore", action="store_true", help="explore unseen areas when the memory has no usable candidate")
    ap.add_argument("--time_limit", type=float, default=0, help="override the tasks' time limit (s)")
    ap.add_argument("--safe_explore", action="store_true", help="open exploration targets only, no spin near obstacles")
    ap.add_argument("--criterion", default="report", choices=["report", "near1m"],
                    help="report: stop anywhere within 2 m and report direction / distance (official since 2026-12-13); "
                         "near1m: the earlier 1 m / facing / line-of-sight behaviour")
    ap.add_argument("--max_time", type=float, default=0)
    ap.add_argument("--min_size", type=int, default=8)
    a = ap.parse_args()
    rclpy.init()
    n = SemNavRunner(a)
    T = json.load(open(a.tasks))
    if a.memory == "gt":
        n.mem_gt = T["memory_gt"]
    t0 = time.monotonic()
    while n.pose() is None and time.monotonic() - t0 < 120:
        rclpy.spin_once(n, timeout_sec=0.2)
    n.nav.wait_for_server(timeout_sec=60)
    out = []
    for task in T["tasks"]:
        if a.time_limit:
            task["time_limit_s"] = a.time_limit
        r = n.run_task(task)
        out.append(r)
        n.get_logger().info(f"task {r['id']} [{task['kind']}] '{task['instruction']}' -> {r['parsed']}: {r['result']} "
                            f"(target {r['chosen']}) in {r['time_s']:.0f}s, falls {r['falls']}")
        json.dump(out, open(a.log, "w"))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
