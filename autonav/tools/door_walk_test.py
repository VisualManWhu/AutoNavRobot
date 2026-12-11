#!/usr/bin/env python3
"""Physical doorway test without navigation: teleport the dog onto the midline in front of a door, facing through it,
command a constant straight walk, log pose / height / tilt. Separates locomotion + collision geometry from Nav2.

    (bridge running)  .venv/bin/python -m autonav.tools.door_walk_test --x -1.96 --y 0.45 --yaw -1.5708 \
        --vx 0.3 --secs 12 --out outputs/door_test/door67_vx03.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, required=True)
    ap.add_argument("--y", type=float, required=True)
    ap.add_argument("--yaw", type=float, required=True)
    ap.add_argument("--vx", type=float, default=0.3)
    ap.add_argument("--secs", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rclpy.init()
    n = Node("door_walk_test", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
    tf = Buffer()
    TransformListener(tf, n)
    pub_reset = n.create_publisher(String, "/reset_pose", 10)
    pub_cmd = n.create_publisher(Twist, "/cmd_vel", 10)

    def now():
        return n.get_clock().now().nanoseconds * 1e-9

    def spin_for(s):
        t0 = now()
        while now() - t0 < s:
            rclpy.spin_once(n, timeout_sec=0.05)

    def pose():
        try:
            fp = tf.lookup_transform("map", "base_footprint", Time())
            bl = tf.lookup_transform("map", "base_link", Time())
        except Exception:  # noqa: BLE001
            return None
        q = bl.transform.rotation
        # tilt = angle between the body z axis and the world z axis
        zz = 1 - 2 * (q.x * q.x + q.y * q.y)
        qf = fp.transform.rotation
        return dict(x=round(fp.transform.translation.x, 3), y=round(fp.transform.translation.y, 3),
                    yaw=round(math.atan2(2 * (qf.w * qf.z + qf.x * qf.y), 1 - 2 * (qf.y * qf.y + qf.z * qf.z)), 3),
                    z=round(bl.transform.translation.z, 3), tilt_deg=round(math.degrees(math.acos(max(-1, min(1, zz)))), 1))

    t0 = time.monotonic()
    while pose() is None and time.monotonic() - t0 < 60:
        rclpy.spin_once(n, timeout_sec=0.2)
    for _ in range(3):
        pub_reset.publish(String(data=f"{a.x} {a.y} {a.yaw}"))
        spin_for(0.3)
    spin_for(3.0)
    log = []
    t0 = now()
    m = Twist()
    m.linear.x = a.vx
    while now() - t0 < a.secs:
        pub_cmd.publish(m)
        spin_for(0.1)
        p = pose()
        if p:
            p["t"] = round(now() - t0, 2)
            log.append(p)
    pub_cmd.publish(Twist())
    spin_for(1.0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(args=vars(a), log=log), open(a.out, "w"), indent=0)
    last = log[-1] if log else {}
    print(f"door walk: start ({a.x},{a.y}) vx={a.vx}: end {last}; max tilt {max((p['tilt_deg'] for p in log), default=0)}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
