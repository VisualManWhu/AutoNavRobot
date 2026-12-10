#!/usr/bin/env python3
"""Updatable navigation map node (replaces map_server): prior = dataset map, corrected live (see
autonav/nav/memory_map.py), published as /map (OccupancyGrid, transient local, 1 Hz) for Nav2's static layer
(trinary_costmap: false so DANGER / NEAR costs pass through) and /nav_memory/experience for visualisation.

Inputs: /scan (lidar_link, yaw-only frame), /scan_l1 (L1 band 5-50 cm, base_footprint), depth camera points in the
5-50 cm band (hits) and on the floor (free), TF map -> base_footprint (GT pose for now), /cmd_vel_smoothed (stuck
detection: commanded motion but < 0.1 m in 8 s), /rescue_count (falls).

    python3 -m autonav.ros.nav_memory_node --prior /ws/data/pointnav/840873/map.yaml --save /ws/outputs/.../nav_memory.npz
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Int32, String
from tf2_ros import Buffer, TransformListener

from autonav.nav.memory_map import NavMemoryMap


def read_pgm(path):
    """binary P5 PGM (map_server format) without PIL (not in the Nav2 container)."""
    data = open(path, "rb").read()
    tok, i = [], 0
    while len(tok) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tok.append(data[i:j])
        i = j
    assert tok[0] == b"P5", tok[0]
    w, h = int(tok[1]), int(tok[2])
    return np.frombuffer(data[i + 1:i + 1 + w * h], np.uint8).reshape(h, w)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def tf_matrix(t):
    q = t.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    tr = t.transform.translation
    return R, np.array([tr.x, tr.y, tr.z])


class NavMemoryNode(Node):
    def __init__(self, a):
        super().__init__("nav_memory", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        y = {}
        for ln in open(a.prior):
            if ":" in ln:
                k, v = ln.split(":", 1)
                y[k.strip()] = v.strip()
        img = read_pgm(os.path.join(os.path.dirname(a.prior), y["image"]))
        origin = [float(v) for v in y["origin"].strip("[]").split(",")[:2]]
        self.m = NavMemoryMap(img, float(y["resolution"]), origin)
        if a.resume and self.m.load(a.save):
            self.get_logger().info(f"resumed memory from {a.save}")
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(OccupancyGrid, "/map", qos)
        self.pub_exp = self.create_publisher(OccupancyGrid, "/nav_memory/experience", qos)
        self.pub_ev = self.create_publisher(String, "/nav_memory/events", 10)
        self.create_subscription(LaserScan, "/scan", lambda m: self.on_scan(m, "lidar_link", 3.0), qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan_l1", lambda m: self.on_scan(m, "base_footprint", 1.5),
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel_smoothed", self.on_cmd, 10)
        self.create_subscription(Int32, "/rescue_count", self.on_rescue, 10)
        self.K = None
        self.last = {}
        self.cmd = (0.0, -1e9)
        self.hist = deque(maxlen=200)
        self.prev_pose = None
        self.n_rescue = None
        self.stuck_t = -1e9
        self.n_ev = 0
        self.create_timer(1.0, self.publish)
        self.create_timer(0.2, self.on_pose)
        self.create_timer(30.0, self.save)
        self.publish()

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def lookup(self, frame):
        try:
            return self.tf.lookup_transform("map", frame, Time())
        except Exception:  # noqa: BLE001
            return None

    def rate_ok(self, key, period):
        t = self.now()
        if t - self.last.get(key, -1e9) < period:
            return False
        self.last[key] = t
        return True

    # ---------------- sensors
    def on_scan(self, m, frame, clear_range):
        if not self.rate_ok(m.header.frame_id + str(clear_range), 0.2):
            return
        t = self.lookup(frame)
        if t is None:
            return
        r = np.asarray(m.ranges, float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment + yaw_of(t.transform.rotation)
        x0, y0 = t.transform.translation.x, t.transform.translation.y
        hit = np.isfinite(r) & (r > 0.1) & (r < 4.0)
        rr = np.where(hit, r, clear_range)
        E = np.stack([x0 + rr * np.cos(a), y0 + rr * np.sin(a)], 1)
        self.m.integrate((x0, y0), E, hit, self.now())

    def on_info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def on_depth(self, m):
        if self.K is None or not self.rate_ok("depth", 0.5):
            return
        t = self.lookup(m.header.frame_id or "camera_optical_frame")
        if t is None:
            return
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width)[::8, ::8].astype(float) * 1e-3
        v, u = np.mgrid[0:m.height:8, 0:m.width:8]
        ok = (d > 0.3) & (d < 4.0)
        z = d[ok]
        x = (u[ok] - self.K[0, 2]) * z / self.K[0, 0]
        y = (v[ok] - self.K[1, 2]) * z / self.K[1, 1]
        R, tr = tf_matrix(t)
        P = np.stack([x, y, z], 1) @ R.T + tr
        band = (P[:, 2] > 0.05) & (P[:, 2] < 0.5)
        floor = np.abs(P[:, 2]) < 0.03
        sel = band | floor
        self.m.integrate(tr[:2], P[sel, :2], band[sel], self.now())

    # ---------------- experience
    def on_cmd(self, m):
        if abs(m.linear.x) > 0.05 or abs(m.linear.y) > 0.05:
            self.cmd = (abs(m.linear.x) + abs(m.linear.y), self.now())

    def pose(self):
        t = self.lookup("base_footprint")
        if t is None:
            return None
        return (t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation))

    def on_pose(self):
        p = self.pose()
        if p is None:
            return
        t = self.now()
        if self.prev_pose is not None and math.dist(self.prev_pose[:2], p[:2]) < 1.0:  # (teleports between episodes)
            self.m.mark_path(self.prev_pose, p)
        self.prev_pose = p
        self.hist.append((t, p))
        # stuck: motion commanded during the last 8 s, but moved < 0.1 m
        old = [q for tq, q in self.hist if t - tq >= 8.0]
        if old and t - self.cmd[1] < 0.5 and t - self.stuck_t > 10.0:
            if math.dist(old[-1][:2], p[:2]) < 0.1:
                self.stuck_t = t
                self.m.mark_stuck(p, t)
                self.emit()

    def on_rescue(self, m):
        if self.n_rescue is not None and m.data > self.n_rescue:
            p = self.pose()
            if p is not None:
                self.m.mark_trapped(p, self.now())
                self.emit()
        self.n_rescue = m.data

    def emit(self):
        for e in self.m.events[self.n_ev:]:
            self.pub_ev.publish(String(data=json.dumps(e)))
            self.get_logger().info(f"experience: {e}")
        self.n_ev = len(self.m.events)

    # ---------------- output
    def _msg(self, data):
        g = OccupancyGrid()
        g.header.frame_id = "map"
        g.header.stamp = self.get_clock().now().to_msg()
        g.info.resolution = self.m.res
        g.info.width, g.info.height = self.m.w, self.m.h
        g.info.origin.position.x, g.info.origin.position.y = self.m.ox, self.m.oy
        g.info.origin.orientation.w = 1.0
        g.data = data.ravel().tolist()
        return g

    def publish(self):
        self.pub.publish(self._msg(self.m.grid()))
        self.pub_exp.publish(self._msg(self.m.experience_grid()))
        self.emit()

    def save(self):
        if self.a.save:
            os.makedirs(os.path.dirname(self.a.save) or ".", exist_ok=True)
            self.m.save(self.a.save)
            json.dump(self.m.stats(), open(self.a.save.replace(".npz", "_stats.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", required=True, help="map.yaml of the prior (dataset) map")
    ap.add_argument("--save", default="")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    n = NavMemoryNode(a)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001
        pass
    n.save()


if __name__ == "__main__":
    main()
