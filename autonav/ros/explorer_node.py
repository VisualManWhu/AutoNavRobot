#!/usr/bin/env python3
"""Scripted exploration for M2: visit every room of an InteriorGS scene and look around, via /cmd_vel.

Plans A* paths on the occupancy map between room goals (structure.json), follows them with a pure-pursuit
controller on the ground-truth pose (TF map -> base_link), spins 360 deg at each room goal, publishes
/explore/status = "done" at the end.

    source /opt/ros/jazzy/setup.bash
    .venv/bin/python -m autonav.ros.explorer_node --igs data/InteriorGS/0016_840873
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from autonav.nav.room_tour import OccGrid, order_goals, room_goals


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Explorer(Node):
    def __init__(self, a):
        super().__init__("autonav_explorer", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        self.grid = OccGrid(a.igs, inflate_m=a.inflate)
        self.grid_tight = OccGrid(a.igs, inflate_m=0.10)  # fallback through narrow doorways
        self.goals = room_goals(a.igs, self.grid)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_status = self.create_publisher(String, "/explore/status", 10)
        self.front_min = 10.0
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.state = "init"
        self.queue, self.path, self.pi = [], [], 0
        self.spin_acc, self.spin_prev = 0.0, None
        self.progress_t, self.progress_xy = None, None
        self.log = []
        self.create_timer(0.05, self.tick)

    def on_scan(self, m):
        r = np.asarray(m.ranges, float)
        ang = m.angle_min + np.arange(len(r)) * m.angle_increment
        front = np.abs(np.arctan2(np.sin(ang), np.cos(ang))) < math.radians(30)
        vals = r[front & np.isfinite(r)]
        self.front_min = float(vals.min()) if len(vals) else 10.0

    def pose(self):
        try:
            t = self.tf.lookup_transform("map", "base_link", Time())
        except Exception:  # noqa: BLE001
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return t.transform.translation.x, t.transform.translation.y, yaw

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def send(self, vx, wz):
        m = Twist()
        m.linear.x, m.angular.z = float(vx), float(wz)
        self.pub.publish(m)

    def plan_to(self, p, goal):
        s = self.grid.to_pixel(p[0], p[1])
        path = self.grid.astar(s, goal["rc"])
        if path is None:
            path = self.grid_tight.astar(s, goal["rc"])
        if path is None:
            return False
        self.path = [self.grid.to_world(r, c) for r, c in path][::3] + [goal["xy"]]
        self.pi = 0
        return True

    def tick(self):
        p = self.pose()
        if p is None:
            return
        t = self.now()
        if self.state == "init":
            self.queue = order_goals(p[:2], self.goals)
            self.get_logger().info(f"{len(self.queue)} room goals: " + ", ".join(
                f"({g['xy'][0]:.1f},{g['xy'][1]:.1f})" for g in self.queue))
            self.state = "spin"  # look around at the start too
            self.spin_acc, self.spin_prev = 0.0, p[2]
            return
        self.log.append((round(t, 2), round(p[0], 3), round(p[1], 3), round(p[2], 3), self.state))
        if self.state == "next":
            while self.queue:
                g = self.queue.pop(0)
                if self.plan_to(p, g):
                    self.cur_goal = g
                    self.stuck_count = 0
                    self.state = "go"
                    self.progress_t, self.progress_xy = t, p[:2]
                    self.get_logger().info(f"-> room {g['room']} at ({g['xy'][0]:.2f},{g['xy'][1]:.2f}), "
                                           f"{len(self.path)} waypoints")
                    return
                self.get_logger().warn(f"no path to room {g['room']}, skipping")
            self.send(0, 0)
            self.state = "done"
            self.get_logger().info("tour finished")
            json.dump(self.log, open(self.a.log, "w")) if self.a.log else None
            for _ in range(5):
                self.pub_status.publish(String(data="done"))
            return
        if self.state == "done":
            self.send(0, 0)
            self.pub_status.publish(String(data="done"))
            return
        if self.state == "spin":
            self.spin_acc += abs(wrap(p[2] - self.spin_prev))
            self.spin_prev = p[2]
            if self.spin_acc >= 2 * math.pi * 0.95:
                self.state = "next"
                self.send(0, 0)
            else:
                self.send(0.0, self.a.spin_rate)
            return
        if self.state == "go":
            dist_goal = math.hypot(self.path[-1][0] - p[0], self.path[-1][1] - p[1])
            # progress watchdog: if stuck for 6 s, back up briefly and replan to the same goal
            if math.hypot(p[0] - self.progress_xy[0], p[1] - self.progress_xy[1]) > 0.3:
                self.progress_t, self.progress_xy = t, p[:2]
            elif t - self.progress_t > 6.0:
                self.stuck_count += 1
                if dist_goal < 1.2:  # close enough to look around the room from here
                    self.get_logger().info("stuck near the goal -> look around here")
                    self.send(0, 0)
                    self.state, self.spin_acc, self.spin_prev = "spin", 0.0, p[2]
                    return
                if self.stuck_count > 3:
                    self.get_logger().warn(f"stuck {self.stuck_count}x -> skipping room {self.cur_goal['room']}")
                    self.state = "next"
                    return
                self.get_logger().warn("stuck -> back up and replan")
                self.state, self.backup_until = "backup", t + 1.5
                return
            # advance along the path (lookahead)
            while self.pi < len(self.path) - 1 and math.hypot(self.path[self.pi][0] - p[0],
                                                              self.path[self.pi][1] - p[1]) < self.a.lookahead:
                self.pi += 1
            tx, ty = self.path[self.pi]
            if dist_goal < 0.5:
                self.send(0, 0)
                self.state, self.spin_acc, self.spin_prev = "spin", 0.0, p[2]
                return
            err = wrap(math.atan2(ty - p[1], tx - p[0]) - p[2])
            if abs(err) > math.radians(50):
                self.send(0.0, math.copysign(self.a.spin_rate, err))
            elif self.front_min < 0.35:  # something right in front (lidar): don't push into it, turn toward the path
                self.send(0.0, math.copysign(self.a.spin_rate, err if abs(err) > 0.05 else 1.0))
            else:
                v = self.a.speed * max(0.3, math.cos(err)) * min(1.0, max(0.4, (self.front_min - 0.35) / 0.6))
                self.send(v, np.clip(1.5 * err, -0.8, 0.8))
            return
        if self.state == "backup":
            if t < self.backup_until:
                self.send(-0.3, 0.0)
            else:
                self.state = "go" if self.plan_to(p, self.cur_goal) else "next"
                self.progress_t, self.progress_xy = t, p[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--igs", required=True)
    ap.add_argument("--speed", type=float, default=0.45)
    ap.add_argument("--spin_rate", type=float, default=0.7)
    ap.add_argument("--lookahead", type=float, default=0.5)
    ap.add_argument("--inflate", type=float, default=0.20)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    rclpy.init()
    n = Explorer(a)
    try:
        while rclpy.ok() and n.state != "done":
            rclpy.spin_once(n, timeout_sec=0.05)
        for _ in range(20):
            rclpy.spin_once(n, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    n.send(0, 0)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
