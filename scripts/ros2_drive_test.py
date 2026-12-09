#!/usr/bin/env python3
"""Host-side check of the Go2 ROS 2 bridge: drive with /cmd_vel and print how /odom changes.

    source /opt/ros/jazzy/setup.bash && python3 scripts/ros2_drive_test.py
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

PLAN = [("stand", 2.0, 0.0, 0.0), ("forward", 5.0, 0.5, 0.0), ("turn left", 4.0, 0.0, 0.8),
        ("forward", 4.0, 0.5, 0.0), ("turn right", 4.0, 0.0, -0.8), ("stop", 2.0, 0.0, 0.0)]


def yaw_of(q):
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def main():
    rclpy.init()
    n = rclpy.create_node("go2_drive_test")
    pub = n.create_publisher(Twist, "/cmd_vel", 10)
    st = {"odom": None, "scan": None}
    n.create_subscription(Odometry, "/odom", lambda m: st.__setitem__("odom", m), 10)
    from rclpy.qos import qos_profile_sensor_data
    n.create_subscription(LaserScan, "/scan", lambda m: st.__setitem__("scan", m), qos_profile_sensor_data)
    t0 = time.monotonic()
    while st["odom"] is None and time.monotonic() - t0 < 60:
        rclpy.spin_once(n, timeout_sec=0.1)
    if st["odom"] is None:
        print("no /odom received"); return

    def report(tag):
        p, q = st["odom"].pose.pose.position, st["odom"].pose.pose.orientation
        front = None
        if st["scan"] is not None:
            r = st["scan"].ranges
            i0 = int(round((0.0 - st["scan"].angle_min) / st["scan"].angle_increment))
            front = min(r[(i0 + j) % len(r)] for j in range(-10, 11))
        print(f"{tag:>11s}: odom x={p.x:+.2f} y={p.y:+.2f} z={p.z:.2f} yaw={yaw_of(q):+6.1f}deg  "
              f"front_scan_min={front if front is None else round(front, 2)}")

    report("start")
    for name, dur, vx, wz in PLAN:
        msg = Twist(); msg.linear.x = vx; msg.angular.z = wz
        te = time.monotonic() + dur
        while time.monotonic() < te:
            pub.publish(msg)
            rclpy.spin_once(n, timeout_sec=0.05)
        report(name)
    pub.publish(Twist())
    n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
