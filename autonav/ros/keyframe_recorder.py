#!/usr/bin/env python3
"""Record RGB-D keyframes with their camera pose during a sim run (host side, uv venv, CPU only) - the offline
dataset for the 3D semantic segmentation benchmark (plan step 3a).

Every --period s (sim time): <out>/kf/NNNNN.jpg (RGB), NNNNN_depth.png (16-bit mm), and a line in index.jsonl with
t, T_map_cam (4x4), K. Only when the camera moved >= 0.15 m or turned >= 10 deg since the last keyframe.

    .venv/bin/python -m autonav.ros.keyframe_recorder --out outputs/pointnav/840873_M_memory
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from autonav.ros.perception_node import tf_to_matrix


class Recorder(Node):
    def __init__(self, a):
        super().__init__("keyframe_recorder", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        self.dir = os.path.join(a.out, "kf")
        os.makedirs(self.dir, exist_ok=True)
        self.idx = open(os.path.join(self.dir, "index.jsonl"), "a")
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.K, self.depths, self.last_t, self.last_T, self.n = None, {}, -1e9, None, 0
        self.create_subscription(CameraInfo, "/camera/camera_info", lambda m: setattr(self, "K", np.array(m.k).reshape(3, 3)),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_rgb, qos_profile_sensor_data)

    def on_depth(self, m):
        self.depths[m.header.stamp.sec + m.header.stamp.nanosec * 1e-9] = np.frombuffer(m.data, np.uint16).reshape(
            m.height, m.width).copy()
        if len(self.depths) > 10:
            self.depths.pop(next(iter(self.depths)))

    def on_rgb(self, m):
        st = m.header.stamp
        t = st.sec + st.nanosec * 1e-9
        if self.K is None or not self.depths or t - self.last_t < self.a.period:
            return
        td = min(self.depths, key=lambda s: abs(s - t))
        if abs(td - t) > 0.07:
            return
        try:
            T = tf_to_matrix(self.tf.lookup_transform("map", m.header.frame_id, Time(seconds=st.sec, nanoseconds=st.nanosec)))
        except Exception:  # noqa: BLE001
            return
        if self.last_T is not None:
            dpos = np.linalg.norm(T[:3, 3] - self.last_T[:3, 3])
            dang = math.degrees(math.acos(max(-1.0, min(1.0, float(T[:3, 2] @ self.last_T[:3, 2])))))
            if dpos < 0.15 and dang < 10:
                return
        self.last_t, self.last_T = t, T
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        name = f"{self.n:05d}"
        cv2.imwrite(os.path.join(self.dir, name + ".jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(self.dir, name + "_depth.png"), self.depths[td])
        self.idx.write(json.dumps(dict(name=name, t=round(t, 3), T=np.round(T, 5).tolist(),
                                       K=np.round(self.K, 4).tolist())) + "\n")
        self.idx.flush()
        self.n += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--period", type=float, default=1.0)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    n = Recorder(a)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
