#!/usr/bin/env python3
"""Option 3 object search (no Nav2): same query -> memory -> viewpoint -> verify logic as object_search.py, but
navigation is the M2 room-tour stack: A* on the InteriorGS occupancy map + pure pursuit + lidar slow-down +
stuck back-off. NB: this uses the GT occupancy map for planning (like the M2 room tour), so it is an upper-bound
style baseline for the search layer, not a mapping result. Host side (uv venv), frame 'map' = scene world.

    .venv/bin/python -m autonav.ros.object_search_simple --igs data/InteriorGS/0016_840873 \
        --queries_file config/search_queries.txt --log outputs/m3_rooms/840873/search.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from autonav.nav.nl_query import parse_query
from autonav.nav.verify import ArrivalVerifier
from std_msgs.msg import Int32
from autonav.nav.room_tour import OccGrid


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class SimpleSearch(Node):
    def __init__(self, a):
        super().__init__("autonav_object_search_simple", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        self.grid = OccGrid(a.igs, inflate_m=0.20)
        self.grid_tight = OccGrid(a.igs, inflate_m=0.10)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.memory = None
        self.create_subscription(String, "/semantic_memory", lambda m: setattr(self, "memory", json.loads(m.data)), 10)
        self.front_min = 10.0
        self.create_subscription(LaserScan, "/scan_l1", self.on_scan, qos_profile_sensor_data)
        self.verifier = ArrivalVerifier()
        self.create_subscription(String, "/detections", lambda m: self.verifier.on_msg(m.data), 10)
        self.rescues = 0
        self.create_subscription(Int32, "/rescue_count", lambda m: setattr(self, "rescues", m.data), 10)
        self.pub_reset = self.create_publisher(String, "/reset_pose", 10)
        self.path_len = 0.0
        self.last_p = None

    def on_scan(self, m):
        r = np.asarray(m.ranges, float)
        ang = m.angle_min + np.arange(len(r)) * m.angle_increment
        v = r[(np.abs(ang) < math.radians(30)) & np.isfinite(r)]
        self.front_min = float(v.min()) if len(v) else 10.0

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self):
        try:
            t = self.tf.lookup_transform("map", "base_footprint", Time())
        except Exception:  # noqa: BLE001
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def step(self, vx=0.0, wz=0.0, dt=0.05):
        m = Twist()
        m.linear.x, m.angular.z = float(vx), float(wz)
        self.pub.publish(m)
        rclpy.spin_once(self, timeout_sec=dt)
        p = self.pose()
        if p and self.last_p:
            self.path_len += math.hypot(p[0] - self.last_p[0], p[1] - self.last_p[1])
        self.last_p = p or self.last_p
        return p

    def plan(self, p, goal_rc):
        s = self.grid.to_pixel(p[0], p[1])
        if not self.grid.inside(*s) or self.grid_tight.blocked[s]:
            # the robot stands where the GT map is blocked (e.g. in a door that the annotations have closed):
            # start from the nearest free cell
            s = self.grid_tight.nearest_free(*s, max_r=20, want_clear=0.0) or s
        path = self.grid.astar(s, goal_rc) or self.grid_tight.astar(s, goal_rc)
        if path is None:
            return None
        return [self.grid.to_world(r, c) for r, c in path][::3] + [self.grid.to_world(*goal_rc)]

    def drive(self, path, final_yaw, timeout):
        t0 = self.now()
        pi, stuck, prog_xy, prog_t = 0, 0, None, t0
        goal = path[-1]
        while self.now() - t0 < timeout:
            p = self.step()
            if p is None:
                continue
            dgoal = math.hypot(goal[0] - p[0], goal[1] - p[1])
            if dgoal < 0.3:
                break
            if prog_xy is None or math.hypot(p[0] - prog_xy[0], p[1] - prog_xy[1]) > 0.25:
                prog_xy, prog_t = p[:2], self.now()
            elif self.now() - prog_t > 8.0:
                if dgoal < 1.0:  # close enough to look at the object from here
                    break
                stuck += 1
                if stuck > 5:
                    return False
                # back off, turn a little, replan from here
                for _ in range(30):
                    self.step(-0.3, 0.0)
                for _ in range(20):
                    self.step(0.0, 0.7 if stuck % 2 else -0.7)
                rc = self.grid.to_pixel(*goal)
                new_path = self.plan(self.pose(), rc)
                if new_path:
                    path, pi = new_path, 0
                prog_t = self.now()
                continue
            while pi < len(path) - 1 and math.hypot(path[pi][0] - p[0], path[pi][1] - p[1]) < 0.5:
                pi += 1
            err = wrap(math.atan2(path[pi][1] - p[1], path[pi][0] - p[0]) - p[2])
            if abs(err) > math.radians(50):
                self.step(0.0, math.copysign(0.7, err))
            elif self.front_min < 0.30:  # something right in front: step back instead of pushing into it
                for _ in range(10):
                    self.step(-0.25, 0.0)
            else:
                v = 0.45 * max(0.3, math.cos(err)) * min(1.0, max(0.4, (self.front_min - 0.30) / 0.6))
                self.step(v, float(np.clip(1.5 * err, -0.8, 0.8)))
        else:
            return False
        # face the object
        for _ in range(200):
            p = self.step()
            e = wrap(final_yaw - p[2])
            if abs(e) < 0.15:
                break
            self.step(0.0, math.copysign(0.7, e))
        self.step(0, 0)
        return True

    def viewpoint(self, lm, p):
        cx, cy = lm["center"][0], lm["center"][1]
        half = 0.5 * max(lm["extent"][0], lm["extent"][1])
        ang0 = math.atan2(p[1] - cy, p[0] - cx)
        for dang in (0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 2.4, -2.4, math.pi):
            for standoff in (0.8, 1.1, 0.6):
                x, y = cx + (half + standoff) * math.cos(ang0 + dang), cy + (half + standoff) * math.sin(ang0 + dang)
                rc = self.grid.to_pixel(x, y)
                if not self.grid.inside(*rc) or self.grid.blocked[rc]:
                    continue
                path = self.plan(p, rc)
                if path:
                    return path, math.atan2(cy - y, cx - x)
        return None

    def face(self, wx, wy, tol=0.12, max_s=8.0):
        t0 = self.now()
        while self.now() - t0 < max_s:
            p = self.step()
            if p is None:
                continue
            err = wrap(math.atan2(wy - p[1], wx - p[0]) - p[2])
            if abs(err) < tol:
                break
            self.step(0.0, math.copysign(0.6, err))
        self.step(0, 0)

    def verified(self, cls, lm, t_arr, wait_s=3.0):
        """Strict check (autonav.nav.verify) after facing the landmark; look a bit left / right if needed."""
        self.face(lm["center"][0], lm["center"][1])
        for turn in (0.0, 0.45, -0.9):
            if turn:
                p = self.pose()
                if p:
                    self.face(p[0] + math.cos(p[2] + turn), p[1] + math.sin(p[2] + turn))
            t_check = self.now()
            while self.now() - t_check < wait_s:
                self.step()
                v = self.verifier.check(cls, lm, t_check)
                if v is not None:
                    return v
        return None

    def search(self, query, budget):
        rec = dict(query=query, cls=parse_query(query), tries=[])
        t_start, path0 = self.now(), self.path_len
        p = self.pose()
        rec["start_world"] = p
        tried = set()
        while rec["cls"] and self.now() - t_start < budget:
            cands = [l for l in (self.memory or {}).get("landmarks", [])
                     if l["label"] == rec["cls"] and l["id"] not in tried]
            if not cands:
                rec["reason"] = "nothing (left) in memory"
                break
            p = self.pose()
            cands.sort(key=lambda l: (l["state"] != "CONFIRMED", math.hypot(l["center"][0] - p[0], l["center"][1] - p[1])))
            lm = cands[0]
            tried.add(lm["id"])
            vp = self.viewpoint(lm, p)
            if vp is None:
                rec["tries"].append(dict(id=lm["id"], ok=False, reason="no viewpoint"))
                continue
            ok = self.drive(vp[0], vp[1], timeout=max(60.0, 15 * len(vp[0]) * 0.15))
            v = self.verified(rec["cls"], lm, self.now()) if ok else None
            rec["tries"].append(dict(id=lm["id"], ok=ok, verified=v is not None))
            if v is not None:
                rec.update(found=True, landmark=v)
                break
        rec.setdefault("found", False)
        rec.setdefault("reason", "" if rec["found"] else "timeout")
        rec.update(time_s=self.now() - t_start, path_m=self.path_len - path0, end_world=self.pose())
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--igs", required=True)
    ap.add_argument("--queries_file", required=True)
    ap.add_argument("--starts", default=None, help="evaluation start poses (autonav.eval.make_starts)")
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    rclpy.init()
    n = SimpleSearch(a)
    t0 = time.monotonic()
    while (n.memory is None or n.pose() is None) and time.monotonic() - t0 < 120:
        rclpy.spin_once(n, timeout_sec=0.2)
    qs = [l.strip() for l in open(a.queries_file, encoding="utf-8") if l.strip()]
    starts = json.load(open(a.starts)) if a.starts else None
    out = []
    for i, q in enumerate(qs):
        st = starts[i] if starts else None
        if starts is not None and not st.get("start"):
            out.append(dict(query=q, cls=parse_query(q), skipped=True, reason="no valid start pose"))
            continue
        if st:
            for _ in range(3):
                n.pub_reset.publish(String(data="%f %f %f" % tuple(st["start"])))
                n.step()
            t_r = n.now()
            while n.now() - t_r < 3.0:
                n.step()
        r0 = n.rescues
        r = n.search(q, a.budget)
        r["rescues"] = n.rescues - r0
        if st:
            r["start_world"] = st["start"]
        n.get_logger().info(f"query '{q}' -> {r['cls']}: found={r['found']} {r['reason']} time {r['time_s']:.0f}s "
                            f"path {r['path_m']:.1f} m rescues {r['rescues']}")
        out.append(r)
        json.dump(out, open(a.log, "w"), indent=1)
    n.step(0, 0)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
