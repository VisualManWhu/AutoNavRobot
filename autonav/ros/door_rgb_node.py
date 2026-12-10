#!/usr/bin/env python3
"""RGB door cue for the passage skill (host side, uv venv): Grounding DINO "door / doorway" on the head camera at
~2 Hz, back-projected with the depth image to a map-frame position. Publishes /door_rgb (JSON) and logs every
detection to <out>/door_rgb.json. The geometric passage detector (depth / L1) decides; this is a semantic trigger /
cross-check, disagreements are logged by the runner.

    .venv/bin/python -m autonav.ros.door_rgb_node --out outputs/pointnav/840873_guided
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from autonav.perception.detector import GroundingDinoDetector, backproject_box
from autonav.ros.perception_node import tf_to_matrix

PHRASES = {"door": "door", "doorway": "door", "door frame": "door", "open door": "door"}


class DoorRGB(Node):
    def __init__(self, a):
        super().__init__("door_rgb", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        self.det = GroundingDinoDetector(box_thr=a.box_thr)
        self.det.phrase_to_class = dict(PHRASES)
        self.det.phrases = sorted(PHRASES, key=len, reverse=True)
        self.det.prompt = ". ".join(self.det.phrases) + "."
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.K, self.depths, self.last = None, {}, -1e9
        self.log = []
        self.pub = self.create_publisher(String, "/door_rgb", 10)
        self.create_subscription(CameraInfo, "/camera/camera_info", lambda m: setattr(self, "K", np.array(m.k).reshape(3, 3)),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_rgb, qos_profile_sensor_data)
        os.makedirs(a.out, exist_ok=True)

    def on_depth(self, m):
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(np.float32) / 1000.0
        d[d == 0] = np.nan
        self.depths[m.header.stamp.sec + m.header.stamp.nanosec * 1e-9] = d
        if len(self.depths) > 10:
            self.depths.pop(next(iter(self.depths)))

    def on_rgb(self, m):
        st = m.header.stamp
        t = st.sec + st.nanosec * 1e-9
        if self.K is None or not self.depths or t - self.last < 1.0 / self.a.rate:
            return
        td = min(self.depths, key=lambda s: abs(s - t))
        if abs(td - t) > 0.07:
            return
        try:
            T = tf_to_matrix(self.tf.lookup_transform("map", m.header.frame_id, Time(seconds=st.sec, nanoseconds=st.nanosec)))
        except Exception:  # noqa: BLE001
            return
        self.last = t
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        out = []
        for d in self.det(rgb):
            bp = backproject_box(self.depths[td], self.K, d["box"], T)
            if bp is None:
                continue
            ctr, ext, _, info = bp
            out.append(dict(score=round(d["score"], 3), box=[round(v, 1) for v in d["box"]],
                            center=[round(float(v), 3) for v in ctr[:2]], dist=round(info["cam_dist"], 2)))
        msg = dict(t=round(t, 2), cam=[round(float(T[0, 3]), 3), round(float(T[1, 3]), 3)], doors=out)
        self.pub.publish(String(data=json.dumps(msg)))
        self.log.append(msg)
        if len(self.log) % 20 == 0:
            json.dump(self.log, open(f"{self.a.out}/door_rgb.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--box_thr", type=float, default=0.35)
    a = ap.parse_args()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    n = DoorRGB(a)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001
        pass
    json.dump(n.log, open(f"{a.out}/door_rgb.json", "w"))


if __name__ == "__main__":
    main()
