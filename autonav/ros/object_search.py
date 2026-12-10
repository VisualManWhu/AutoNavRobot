#!/usr/bin/env python3
"""M3 object search: "找椅子" / "find the sofa" -> spatial memory -> Nav2 -> verify by detection on arrival.

For each query: parse the object class (autonav.nav.nl_query); take CONFIRMED landmarks of that class from the
spatial memory (/semantic_memory, published by the perception node) nearest first; drive with Nav2 to a viewpoint
~0.8 m from the object's footprint, facing it; wait for the perception node and check that the object was
re-detected after arrival (else the memory's negative evidence applies and the next candidate is tried). If the
memory has no candidate, explore frontiers until one appears or the time budget runs out.
Runs in the autonav-nav2 container (needs nav2_msgs). Writes one JSON record per query.

    python3 -m autonav.ros.object_search --queries "找椅子" "find the sofa" --log outputs/m3/840873/search.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.time import Time
from std_msgs.msg import String

from autonav.nav.nl_query import parse_query
from autonav.nav.verify import ArrivalVerifier
from std_msgs.msg import Int32
from autonav.ros.frontier_explorer import FrontierExplorer


def quat_to_yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class ObjectSearch(FrontierExplorer):
    def __init__(self, a):
        super().__init__(a)
        self.memory = None
        self.create_subscription(String, "/semantic_memory", self.on_memory, 10)
        self.verifier = ArrivalVerifier()
        self.create_subscription(String, "/detections", lambda m: self.verifier.on_msg(m.data), 10)
        self.rescues = 0
        self.create_subscription(Int32, "/rescue_count", lambda m: setattr(self, "rescues", m.data), 10)
        self.pub_reset = self.create_publisher(String, "/reset_pose", 10)
        self.T_map_world = None

    def on_memory(self, m):
        self.memory = json.loads(m.data)

    def world_to_map(self, x, y):
        if self.T_map_world is None:
            t = None
            for _ in range(200):  # static frames can arrive late; wait up to ~10 s
                try:
                    t = self.tf.lookup_transform("map", "world", Time())
                    break
                except Exception:  # noqa: BLE001
                    self.wait_spin(0.05)
            if t is None:
                raise RuntimeError("no map -> world transform")
            yaw = quat_to_yaw(t.transform.rotation)
            self.T_map_world = (t.transform.translation.x, t.transform.translation.y, yaw)
        tx, ty, yaw = self.T_map_world
        c, s = math.cos(yaw), math.sin(yaw)
        return tx + c * x - s * y, ty + s * x + c * y

    def world_pose(self):
        try:
            t = self.tf.lookup_transform("world", "base_footprint", Time())
        except Exception:  # noqa: BLE001
            return None
        return t.transform.translation.x, t.transform.translation.y, quat_to_yaw(t.transform.rotation)

    def candidates(self, cls):
        if not self.memory:
            return []
        # CONFIRMED first; TENTATIVE too (negative evidence demotes landmarks that were "expected but not seen"
        # from far away / odd angles while the robot moves around - they are still the best guesses we have)
        lms = [l for l in self.memory["landmarks"] if l["label"] == cls]
        wp = self.world_pose()
        lms.sort(key=lambda l: (l["state"] != "CONFIRMED",
                                math.hypot(l["center"][0] - wp[0], l["center"][1] - wp[1]) if wp else 0))
        return lms

    def viewpoint(self, lm):
        """Point ~0.8 m outside the object's footprint on the robot's side, facing the object (map frame)."""
        cx, cy = self.world_to_map(lm["center"][0], lm["center"][1])
        p = self.pose(retries=200)
        if p is None:
            return None
        ang = math.atan2(p[1] - cy, p[0] - cx)
        half = 0.5 * max(lm["extent"][0], lm["extent"][1])
        best = None
        for dang in (0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 2.4, -2.4, math.pi):  # try around the object
            for standoff in (0.8, 1.1, 0.6):
                r = half + standoff
                x, y = cx + r * math.cos(ang + dang), cy + r * math.sin(ang + dang)
                g = self.safe_goal(x, y, p, radius=0.25, max_cost=40)
                if g is None:
                    continue
                L = self.plan_length(*g)
                if L is not None:
                    best = (g[0], g[1], math.atan2(cy - g[1], cx - g[0]), L)
                    break
            if best:
                break
        return best

    def face(self, wx, wy, tol=0.12, max_s=8.0):
        """Turn in place (direct velocity commands) until the robot faces the world point (wx, wy)."""
        t0 = self.now()
        while self.now() - t0 < max_s:
            wp = self.world_pose()
            if wp is None:
                self.wait_spin(0.1)
                continue
            err = math.atan2(wy - wp[1], wx - wp[0]) - wp[2]
            err = math.atan2(math.sin(err), math.cos(err))
            if abs(err) < tol:
                break
            m = Twist()
            m.angular.z = math.copysign(0.6, err)
            self.pub_cmd.publish(m)
            self.wait_spin(0.05)
        self.pub_cmd.publish(Twist())

    def verified(self, cls, lm, t_arrive, wait_s=3.0):
        """Strict check (autonav.nav.verify): face the landmark, then the detector must see the class in the image
        center, 0.5-1.5 m away, unoccluded, near the landmark; look a bit left / right if not."""
        self.face(lm["center"][0], lm["center"][1])
        for turn in (0.0, 0.45, -0.9):
            if turn:
                wp = self.world_pose()
                if wp:
                    a = wp[2] + turn
                    self.face(wp[0] + math.cos(a), wp[1] + math.sin(a))
            t_check = self.now()
            t0 = self.now()
            while self.now() - t0 < wait_s:
                self.wait_spin(0.2)
                v = self.verifier.check(cls, lm, t_check)
                if v is not None:
                    return v
        return None

    def wait_spin(self, s):
        t0 = time.monotonic()
        while time.monotonic() - t0 < s:
            rclpy.spin_once(self, timeout_sec=0.05)

    def search(self, query, budget):
        rec = dict(query=query, cls=parse_query(query))
        t_start = self.now()
        path0 = self.log["path_len"]
        rec["start_world"] = self.world_pose()
        rec["tries"] = []
        if rec["cls"] is None:
            rec.update(found=False, reason="unparsed")
            return rec
        tried = set()
        while self.now() - t_start < budget:
            cands = [l for l in self.candidates(rec["cls"]) if l["id"] not in tried]
            if not cands:
                # nothing (left) in memory: explore one frontier and look again
                p = self.pose()
                fr = self.pick(p) if p else []
                goal = None
                for c in fr[:10]:
                    if self.plan_length(c[1], c[2]) is not None:
                        goal = c
                        break
                    self.blacklist.append((c[1], c[2]))
                if goal is None:
                    rec.update(found=False, reason="not in memory, nothing left to explore")
                    break
                ok = self.go(goal[1], goal[2], math.atan2(goal[2] - p[1], goal[1] - p[0]), timeout=60)
                self.blacklist.append((goal[1], goal[2]))
                rec["tries"].append(dict(kind="explore", ok=ok))
                if ok:
                    self.do_spin()
                continue
            lm = cands[0]
            tried.add(lm["id"])
            vp = self.viewpoint(lm)
            if vp is None:
                rec["tries"].append(dict(kind="landmark", id=lm["id"], ok=False, reason="no reachable viewpoint"))
                continue
            ok = self.go(vp[0], vp[1], vp[2], timeout=max(60.0, 12 * vp[3]))
            t_arr = self.now()
            v = self.verified(rec["cls"], lm, t_arr) if ok else None
            rec["tries"].append(dict(kind="landmark", id=lm["id"], ok=ok, verified=v is not None))
            if v is not None:
                rec.update(found=True, landmark=v)
                break
        rec.setdefault("found", False)
        rec.setdefault("reason", "timeout" if not rec["found"] else "")
        rec["time_s"] = self.now() - t_start
        rec["path_m"] = self.log["path_len"] - path0
        rec["end_world"] = self.world_pose()
        return rec

    def run_queries(self, queries, budget, starts=None):
        t0 = time.monotonic()
        while (self.memory is None or self.pose() is None or self.world_pose() is None) and time.monotonic() - t0 < 180:
            rclpy.spin_once(self, timeout_sec=0.2)
        if self.memory is None or self.world_pose() is None:
            raise RuntimeError("no /semantic_memory or no 'world' frame received - check DDS / the bridge")
        for srv in (self.nav, self.spin, self.planner):
            srv.wait_for_server(timeout_sec=60)
        out = []
        for i, q in enumerate(queries):
            self.blacklist = []
            st = starts[i] if starts else None
            if starts is not None and (st is None or st.get("start") is None):
                out.append(dict(query=q, cls=parse_query(q), skipped=True, reason="no valid start pose"))
                continue
            if st:
                x, y, yaw = st["start"]
                for _ in range(3):
                    self.pub_reset.publish(String(data=f"{x} {y} {yaw}"))
                    self.wait_spin(0.3)
                t_r = self.now()
                while self.now() - t_r < 3.0:  # let the robot settle and the costmaps see the new place
                    self.wait_spin(0.2)
                self.clear_costmaps()
            r0 = self.rescues
            r = self.search(q, budget)
            r["rescues"] = self.rescues - r0
            if st:
                r["start_world"] = st["start"]
            self.get_logger().info(f"query '{q}' -> {r['cls']}: found={r['found']} {r.get('reason', '')} "
                                   f"time {r['time_s']:.0f}s path {r['path_m']:.1f} m rescues {r['rescues']}")
            out.append(r)
            if self.a.log:
                json.dump(out, open(self.a.log, "w"), indent=1)
        return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="+", default=None)
    ap.add_argument("--queries_file", default=None, help="one query per line (UTF-8)")
    ap.add_argument("--starts", default=None, help="evaluation start poses (autonav.eval.make_starts)")
    ap.add_argument("--budget", type=float, default=150.0, help="sim seconds per query")
    ap.add_argument("--log", default=None)
    ap.add_argument("--max_time", type=float, default=0)
    ap.add_argument("--min_size", type=int, default=8)
    a = ap.parse_args()
    rclpy.init()
    n = ObjectSearch(a)
    qs = a.queries or [l.strip() for l in open(a.queries_file, encoding="utf-8") if l.strip()]
    starts = [s if s.get("start") else None for s in json.load(open(a.starts))] if a.starts else None
    n.run_queries(qs, a.budget, starts)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
