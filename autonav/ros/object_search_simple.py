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
        path = self.grid.astar(s, goal_rc) or self.grid_tight.astar(s, goal_rc)
        if path is None:
            return None
        return [self.grid.to_world(r, c) for r, c in path][::3] + [self.grid.to_world(*goal_rc)]

    def drive(self, path, final_yaw, timeout):
        t0 = self.now()
        pi, stuck, prog_xy, prog_t = 0, 0, None, t0
        while self.now() - t0 < timeout:
            p = self.step()
            if p is None:
                continue
            if prog_xy is None or math.hypot(p[0] - prog_xy[0], p[1] - prog_xy[1]) > 0.25:
                prog_xy, prog_t = p[:2], self.now()
            elif self.now() - prog_t > 6.0:
                stuck += 1
                if stuck > 3:
                    return False
                for _ in range(30):
                    self.step(-0.3, 0.0)
                prog_t = self.now()
            while pi < len(path) - 1 and math.hypot(path[pi][0] - p[0], path[pi][1] - p[1]) < 0.5:
                pi += 1
            if math.hypot(path[-1][0] - p[0], path[-1][1] - p[1]) < 0.3:
                break
            err = wrap(math.atan2(path[pi][1] - p[1], path[pi][0] - p[0]) - p[2])
            if abs(err) > math.radians(50) or self.front_min < 0.35:
                self.step(0.0, math.copysign(0.7, err if abs(err) > 0.05 else 1.0))
            else:
                v = 0.45 * max(0.3, math.cos(err)) * min(1.0, max(0.4, (self.front_min - 0.35) / 0.6))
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

    def verified(self, cls, lm, t_arr, wait_s=4.0):
        t0 = self.now()
        while self.now() - t0 < wait_s:
            self.step()
            for l in (self.memory or {}).get("landmarks", []):
                if l["label"] == cls and l["last_seen"] >= t_arr - 0.2 and \
                        math.hypot(l["center"][0] - lm["center"][0], l["center"][1] - lm["center"][1]) < 1.5:
                    return l
        return None

    def search(self, query, budget):
        rec = dict(query=query, cls=parse_query(query), tries=[])
        t_start, path0 = self.now(), self.path_len
        p = self.pose()
        rec["start_world"] = p
        tried = set()
        while rec["cls"] and self.now() - t_start < budget:
            cands = [l for l in (self.memory or {}).get("landmarks", [])
                     if l["label"] == rec["cls"] and l["state"] == "CONFIRMED" and l["id"] not in tried]
            if not cands:
                rec["reason"] = "nothing (left) in memory"
                break
            p = self.pose()
            cands.sort(key=lambda l: math.hypot(l["center"][0] - p[0], l["center"][1] - p[1]))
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
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    rclpy.init()
    n = SimpleSearch(a)
    t0 = time.monotonic()
    while (n.memory is None or n.pose() is None) and time.monotonic() - t0 < 120:
        rclpy.spin_once(n, timeout_sec=0.2)
    out = []
    for q in [l.strip() for l in open(a.queries_file, encoding="utf-8") if l.strip()]:
        r = n.search(q, a.budget)
        n.get_logger().info(f"query '{q}' -> {r['cls']}: found={r['found']} {r['reason']} time {r['time_s']:.0f}s "
                            f"path {r['path_m']:.1f} m")
        out.append(r)
        json.dump(out, open(a.log, "w"), indent=1)
    n.step(0, 0)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
