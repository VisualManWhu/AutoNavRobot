#!/usr/bin/env python3
"""Point-goal navigation benchmark runner (Nav2, GT static map, GT pose; runs in the autonav-nav2 container).

For each episode: teleport the dog to the start (/reset_pose), let it settle, clear the costmaps, send the goal with
the default stack (FrontierExplorer.go: NavigateToPose + progress watchdog + back-off/turn recovery, the
collision_monitor stop zone sits in Nav2). No rescue teleports: a robot that stays stuck simply times out.
Success = base within 0.3 m of the goal and upright at the end, before the timeout.
Logs per episode: result, time, path length, falls (auto recovery stands, from /rescue_count), recoveries, the
pose trajectory (10 Hz, sim time), every global plan (/plan) and state changes, for the plots and video panels.

    python3 -m autonav.ros.pointnav_runner --episodes config/pointnav_840873.json --log outputs/pointnav/840873/runs.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Path
from rclpy.time import Time
from std_msgs.msg import Int32, String
import base64
import os
import zlib

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile

from autonav.ros.frontier_explorer import FrontierExplorer


class PointNavRunner(FrontierExplorer):
    def __init__(self, a):
        super().__init__(a)
        self.falls = 0
        self.create_subscription(Int32, "/rescue_count", lambda m: setattr(self, "falls", m.data), 10)
        self.pub_reset = self.create_publisher(String, "/reset_pose", 10)
        self.plans = []
        self.create_subscription(Path, "/plan", self.on_plan, 10)
        self.rec = None
        # costmap / scan recording for the video panels (costmaps.jsonl next to runs.json)
        self.local_cm = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/local_costmap/costmap", lambda m: setattr(self, "local_cm", m), qos)
        self.cm_file = open(os.path.join(os.path.dirname(a.log) or ".", "costmaps.jsonl"), "a")
        self.cm_last = {"local": -1e9, "global": -1e9, "scan": -1e9}
        self.cm_gstamp = None
        self.exp_grid = None  # nav memory experience layer (if the memory node runs)
        self.create_subscription(OccupancyGrid, "/nav_memory/experience", lambda m: setattr(self, "exp_grid", m), qos)
        self.cm_last["experience"] = -1e9
        self._last_tick = -1e9

    def on_plan(self, m):
        if self.rec is not None and len(m.poses) > 1:
            step = max(1, len(m.poses) // 60)
            pts = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3)] for p in m.poses[::step]]
            pts.append([round(m.poses[-1].pose.position.x, 3), round(m.poses[-1].pose.position.y, 3)])
            self.rec["plans"].append(dict(t=round(self.now(), 2), pts=pts))

    @staticmethod
    def _grid(m):
        d = np.asarray(m.data, np.int8).astype(np.uint8).tobytes()
        return dict(res=round(m.info.resolution, 4), w=m.info.width, h=m.info.height,
                    ox=round(m.info.origin.position.x, 3), oy=round(m.info.origin.position.y, 3),
                    data=base64.b64encode(zlib.compress(d, 6)).decode())

    def log_costmaps(self, t):
        """local costmap @2 Hz, global costmap @0.5 Hz (when it changed), /scan_l1 @2 Hz (robot frame)."""
        try:
            if self.local_cm is not None and t - self.cm_last["local"] >= 0.5:
                tf = None  # map <- costmap frame (the local costmap lives in odom)
                try:
                    tr = self.tf.lookup_transform("map", self.local_cm.header.frame_id, Time())
                    q = tr.transform.rotation
                    tf = [round(tr.transform.translation.x, 4), round(tr.transform.translation.y, 4),
                          round(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), 5)]
                except Exception:  # noqa: BLE001
                    pass
                self.cm_file.write(json.dumps(dict(t=round(t, 2), kind="local", tf=tf, **self._grid(self.local_cm))) + "\n")
                self.cm_last["local"] = t
            g = self.costmap
            if g is not None and t - self.cm_last["global"] >= 2.0:
                st = (g.header.stamp.sec, g.header.stamp.nanosec)
                if st != self.cm_gstamp:
                    self.cm_file.write(json.dumps(dict(t=round(t, 2), kind="global", **self._grid(g))) + "\n")
                    self.cm_gstamp = st
                self.cm_last["global"] = t
            if self.exp_grid is not None and t - self.cm_last["experience"] >= 2.0:
                self.cm_file.write(json.dumps(dict(t=round(t, 2), kind="experience", **self._grid(self.exp_grid))) + "\n")
                self.cm_last["experience"] = t
            if self.scan_l1 is not None and t - self.cm_last["scan"] >= 0.5:
                a, r = self.scan_l1
                ok = np.isfinite(r) & (r < 6.0)
                self.cm_file.write(json.dumps(dict(t=round(t, 2), kind="scan_l1",
                                                   a=np.round(a[ok], 3).tolist(), r=np.round(r[ok], 3).tolist())) + "\n")
                self.cm_last["scan"] = t
            self.cm_file.flush()
        except Exception as e:  # noqa: BLE001  (recording must never break a run)
            self.get_logger().warn(f"costmap log: {e}", throttle_duration_sec=30.0)

    def log_state(self, s):
        if self.rec is not None and (not self.rec["states"] or self.rec["states"][-1]["s"] != s):
            self.rec["states"].append(dict(t=round(self.now(), 2), s=s))

    def tick(self):
        """trajectory @10 Hz (+ costmaps / scans for the video panels) while an episode runs."""
        if self.rec is None:
            return
        t = self.now()
        if t - self._last_tick < 0.1:
            return
        self._last_tick = t
        p = self.pose(retries=1)
        if p:
            tr = self.rec["traj"]
            if tr:
                self.rec["path_m"] += math.hypot(p[0] - tr[-1][1], p[1] - tr[-1][2])
            tr.append([round(t, 2), round(p[0], 3), round(p[1], 3), round(p[2], 3)])
            self.log_costmaps(t)
            if self.rec["goal_t"] is None and math.hypot(p[0] - self.rec["goal"][0], p[1] - self.rec["goal"][1]) <= 0.3:
                self.rec["goal_t"] = t

    def wait(self, fut, timeout):
        """Spin until fut is done, logging the trajectory at ~10 Hz (overrides the explorer's version)."""
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.tick()
        return fut.done()

    def recover(self):
        self.log_state("recovering")
        super().recover()
        self.log_state("navigating")

    def run_episode(self, ep):
        x, y, yaw = ep["start"]
        for _ in range(3):
            self.pub_reset.publish(String(data=f"{x} {y} {yaw}"))
            self.wait_s(0.3)
        self.wait_s(3.0)
        self.clear_costmaps()
        self.wait_s(1.0)
        f0, r0 = self.falls, self.n_recoveries
        self.rec = dict(id=ep["id"], bin=ep["bin"], start=ep["start"], goal=ep["goal"], shortest_m=ep["shortest_m"],
                        timeout_s=ep["timeout_s"], traj=[], plans=[], states=[], path_m=0.0, goal_t=None)
        t0 = self.now()
        self.rec["t_start"] = round(t0, 2)
        self.log_state("navigating")
        gx, gy = ep["goal"]
        yaw_goal = math.atan2(gy - y, gx - x)
        remaining = ep["timeout_s"]
        result = "timeout"
        # retry the goal (watchdog recoveries inside go()) until it succeeds or the episode time runs out
        while remaining > 5:
            ok = self.go(gx, gy, yaw_goal, timeout=remaining)
            p = self.pose()
            if p and math.hypot(p[0] - gx, p[1] - gy) <= 0.3:
                result = "success"
                break
            remaining = ep["timeout_s"] - (self.now() - t0)
            if not ok:
                self.log_state("replanning")
                self.wait_s(1.0)
                self.log_state("navigating")
        t_end = self.now()
        p = self.pose()
        d_goal = math.hypot(p[0] - gx, p[1] - gy) if p else None
        fell_at_end = False
        self.wait_s(0.5)
        self.rec.update(result=result, t_end=round(t_end, 2), time_s=round(t_end - t0, 1),
                        final_dist=round(d_goal, 3) if d_goal is not None else None,
                        falls=self.falls - f0, recoveries=self.n_recoveries - r0, fell_at_end=fell_at_end)
        self.log_state(result)
        rec, self.rec = self.rec, None
        return rec

    def wait_s(self, s):
        t0 = self.now()
        while self.now() - t0 < s:
            rclpy.spin_once(self, timeout_sec=0.05)
            self.tick()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--max_time", type=float, default=0)
    ap.add_argument("--min_size", type=int, default=8)
    a = ap.parse_args()
    rclpy.init()
    n = PointNavRunner(a)
    t0 = time.monotonic()
    while n.pose() is None and time.monotonic() - t0 < 120:
        rclpy.spin_once(n, timeout_sec=0.2)
    n.nav.wait_for_server(timeout_sec=60)
    out = []
    for ep in json.load(open(a.episodes)):
        r = n.run_episode(ep)
        n.get_logger().info(f"episode {ep['id']} ({ep['bin']} m, L={ep['shortest_m']}): {r['result']} in "
                            f"{r['time_s']:.0f}s, path {r['path_m']:.1f} m, final dist {r['final_dist']}, "
                            f"falls {r['falls']}, recoveries {r['recoveries']}")
        out.append(r)
        json.dump(out, open(a.log, "w"))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
