#!/usr/bin/env python3
"""M2 perception + spatial memory node (host side, ROS 2 Jazzy, runs in the repo's uv venv).

Subscribes /camera/color/image_raw, /camera/depth/image_raw, /camera/camera_info, TF (map -> camera_optical_frame)
Every keyframe (default 2 Hz sim time): Grounding DINO tiny open-vocabulary detection -> depth back-projection
-> 3D boxes in the map frame -> SemanticMap3D (multi-view vote fusion, TENTATIVE/CONFIRMED, negative evidence).
Publishes /semantic_map (visualization_msgs/MarkerArray); saves memory JSON, keyframe log and an annotated video.

    source /opt/ros/jazzy/setup.bash
    .venv/bin/python -m autonav.ros.perception_node --out outputs/m2/840873
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from autonav.memory.semantic_map3d import CONFIRMED, SemanticMap3D
from autonav.perception.detector import GroundingDinoDetector, backproject_box

COLORS = {"chair": (0.9, 0.3, 0.2), "table": (0.6, 0.4, 0.2), "sofa": (0.2, 0.5, 0.9), "bed": (0.6, 0.2, 0.8),
          "cabinet": (0.5, 0.5, 0.5), "tv": (0.1, 0.1, 0.1), "plant": (0.1, 0.7, 0.2), "lamp": (1.0, 0.85, 0.1),
          "toilet": (0.3, 0.8, 0.8), "refrigerator": (0.8, 0.8, 0.9), "washing_machine": (0.9, 0.6, 0.8)}


def tf_to_matrix(t):
    q = t.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
    return T


class PerceptionNode(Node):
    def __init__(self, a):
        super().__init__("autonav_perception", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        os.makedirs(a.out, exist_ok=True)
        self.precise = None
        if a.pipeline == "precise":  # Grounding DINO base, split prompts, CLIP verification, SAM2 masks, distance gate
            from autonav.eval.seg_bench import SamSplitClip
            self.precise = SamSplitClip()
            self.det = self.precise.det
            self.det.prompt = "split prompts (base) + CLIP + SAM2"
        else:
            self.det = GroundingDinoDetector(box_thr=a.box_thr)
        self.get_logger().info(f"detector ready, prompt: {self.det.prompt}")
        from autonav.memory.semantic_map3d import FusionConfig
        if a.fusion == "relaxed":
            cfg = FusionConfig(confirm_min_obs=2, confirm_min_viewpoints=1, miss_prune=20, miss_demote=1000,
                               tentative_stale_sec=1e9)
        elif a.fusion == "balanced":  # 3 observations, or 2 viewpoints, or 2 CLIP-strong observations; forget after 8 misses
            cfg = FusionConfig(confirm_min_obs=3, confirm_min_viewpoints=1, confirm_alt_views=2, confirm_strong=2,
                               miss_prune=8, miss_demote=8, tentative_stale_sec=1e9)
        else:
            cfg = FusionConfig()
        self.mem = SemanticMap3D.load(a.memory_init, cfg) if a.memory_init else SemanticMap3D(cfg)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.K = None
        self.rgb = None
        self.depths = {}
        self.last_kf_t = -1e9
        self.kf_log = []
        self.n_kf = 0
        self.n_det = 0
        self.t_det = []
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(String, "/explore/status", self.on_status, 10)
        self.pub = self.create_publisher(MarkerArray, "/semantic_map", 10)
        self.pub_mem = self.create_publisher(String, "/semantic_memory", 10)  # JSON snapshot for other nodes
        self.pub_det = self.create_publisher(String, "/detections", 10)  # per-keyframe detections (arrival checks)
        self.writer = None
        if a.video:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(os.path.join(a.out, "detections.mp4"), fps=a.rate, codec="libx264",
                                             quality=7)
        self.done = False

    def on_status(self, msg):
        if msg.data == "done":
            self.get_logger().info("explorer finished -> saving and exiting")
            self.done = True

    def on_info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def on_depth(self, m):
        if m.encoding == "16UC1":
            d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(np.float32) / 1000.0
            d[d == 0] = np.nan
        else:
            d = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
        self.depths[m.header.stamp.sec + m.header.stamp.nanosec * 1e-9] = d
        if len(self.depths) > 10:
            self.depths.pop(next(iter(self.depths)))

    def on_rgb(self, m):
        st = m.header.stamp
        t = st.sec + st.nanosec * 1e-9
        if self.K is None or t - self.last_kf_t < 1.0 / self.a.rate:
            return
        if not self.depths:
            return
        td = min(self.depths, key=lambda s: abs(s - t))  # depth with the closest stamp (same render normally)
        if abs(td - t) > 0.07:
            return
        depth = self.depths[td]
        try:
            T = tf_to_matrix(self.tf.lookup_transform(self.a.frame, m.header.frame_id, Time(seconds=st.sec, nanoseconds=st.nanosec)))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"tf: {e}", throttle_duration_sec=5.0)
            return
        self.last_kf_t = t
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        self.process(rgb, depth, T, t)

    def process(self, rgb, depth, T, t):
        t0 = time.monotonic()
        if self.precise is not None:
            return self.process_precise(rgb, depth, T, t, t0)
        dets = self.det(rgb)
        self.t_det.append(time.monotonic() - t0)
        fwd = T[:3, 2]
        cam_pose = (T[0, 3], T[1, 3], T[2, 3], float(np.arctan2(fwd[1], fwd[0])))
        kept = []
        frame_dets = []
        for d in dets:
            bp = backproject_box(depth, self.K, d["box"], T)
            if bp is None:
                continue
            ctr, ext, _, info = bp
            lm = self.mem.add_detection(d["cls"], d["score"], ctr, ext, cam_pose, now=t)
            if lm is not None:
                kept.append((d, lm.id))
                w = rgb.shape[1]
                frame_dets.append(dict(cls=d["cls"], score=round(d["score"], 3), lm=lm.id,
                                       cx_frac=round(0.5 * (d["box"][0] + d["box"][2]) / w, 3),
                                       center=[round(float(v), 3) for v in ctr], dist=round(info["cam_dist"], 3),
                                       front_frac=round(info["front_frac"], 3)))
        self.mem.end_frame(T, self.K, (rgb.shape[1], rgb.shape[0]), depth, now=t)
        self.n_kf += 1
        self.n_det += len(kept)
        self.kf_log.append(dict(t=t, T=T.tolist(), depth_ds=np.nan_to_num(depth[::8, ::8], nan=-1).round(2).tolist(),
                                dets=[dict(cls=d["cls"], score=round(d["score"], 3), box=[round(v, 1) for v in d["box"]],
                                           lm=i) for d, i in kept]))
        self.publish_markers()
        self.pub_mem.publish(String(data=json.dumps(dict(frame=self.a.frame, t=t, landmarks=self.mem.snapshot()))))
        self.pub_det.publish(String(data=json.dumps(dict(frame=self.a.frame, t=t, cam=[round(float(v), 3) for v in cam_pose],
                                                         dets=frame_dets))))
        if self.writer is not None:
            self.writer.append_data(self.draw(rgb, kept))
        if self.n_kf % 20 == 0:
            snap = self.mem.snapshot()
            nconf = sum(s["state"] == CONFIRMED for s in snap)
            self.get_logger().info(f"t={t:.1f}s kf={self.n_kf} dets={self.n_det} landmarks={len(snap)} confirmed={nconf} "
                                   f"det_time={np.mean(self.t_det[-20:]) * 1000:.0f}ms")
            self.save()

    def process_precise(self, rgb, depth, T, t, t0):
        dets = self.precise.detect(rgb, depth, T, self.K)
        self.t_det.append(time.monotonic() - t0)
        fwd = T[:3, 2]
        cam_pose = (T[0, 3], T[1, 3], T[2, 3], float(np.arctan2(fwd[1], fwd[0])))
        kept, frame_dets = [], []
        for d in dets:
            lm = self.mem.add_detection(d["cls"], d["score"], d["center"], d["extent"], cam_pose, now=t,
                                        strong=d.get("clip_p", 0.0) >= 0.6)
            if lm is not None:
                kept.append((d, lm.id))
                frame_dets.append(dict(cls=d["cls"], score=round(d["score"], 3), lm=lm.id,
                                       cx_frac=round(0.5 * (d["box"][0] + d["box"][2]) / rgb.shape[1], 3),
                                       center=[round(float(v), 3) for v in d["center"]], dist=round(d["dist"], 3),
                                       front_frac=1.0))
        self.mem.end_frame(T, self.K, (rgb.shape[1], rgb.shape[0]), depth, now=t)
        self.n_kf += 1
        self.n_det += len(kept)
        self.publish_markers()
        self.pub_mem.publish(String(data=json.dumps(dict(frame=self.a.frame, t=t, landmarks=self.mem.snapshot()))))
        self.pub_det.publish(String(data=json.dumps(dict(frame=self.a.frame, t=t, cam=[round(float(v), 3) for v in cam_pose],
                                                         dets=frame_dets))))
        if self.writer is not None:
            self.writer.append_data(self.draw(rgb, kept))
        if self.n_kf % 20 == 0:
            self.get_logger().info(f"t={t:.1f}s kf={self.n_kf} landmarks={len(self.mem.landmarks)} "
                                   f"det_time={np.mean(self.t_det[-20:]) * 1000:.0f}ms")
            self.save()

    def draw(self, rgb, kept):
        import cv2

        img = rgb.copy()
        for d, lid in kept:
            x0, y0, x1, y1 = map(int, d["box"])
            c = tuple(int(255 * v) for v in COLORS.get(d["cls"], (1, 1, 1)))
            cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
            cv2.putText(img, f"{d['cls']} {d['score']:.2f} #{lid}", (x0 + 2, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, c, 1, cv2.LINE_AA)
        return img

    def publish_markers(self):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        now = self.get_clock().now().to_msg()
        for s in self.mem.snapshot():
            c = COLORS.get(s["label"], (1, 1, 1))
            alpha = 0.6 if s["state"] == CONFIRMED else 0.2
            box = Marker()
            box.header.frame_id, box.header.stamp = self.a.frame, now
            box.ns, box.id, box.type, box.action = "objects", s["id"], Marker.CUBE, Marker.ADD
            box.pose.position.x, box.pose.position.y, box.pose.position.z = s["center"]
            box.pose.orientation.w = 1.0
            box.scale.x, box.scale.y, box.scale.z = [max(0.05, v) for v in s["extent"]]
            box.color.r, box.color.g, box.color.b, box.color.a = (*c, alpha)
            txt = Marker()
            txt.header = box.header
            txt.ns, txt.id, txt.type, txt.action = "labels", s["id"], Marker.TEXT_VIEW_FACING, Marker.ADD
            txt.pose.position.x, txt.pose.position.y = s["center"][0], s["center"][1]
            txt.pose.position.z = s["center"][2] + s["extent"][2] / 2 + 0.15
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.15
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            txt.text = f"{s['label']}#{s['id']}{'' if s['state'] == CONFIRMED else '?'}"
            ma.markers += [box, txt]
        self.pub.publish(ma)

    def save(self):
        self.mem.save(os.path.join(self.a.out, "memory.json"))
        with open(os.path.join(self.a.out, "memory_snapshot.json"), "w") as f:
            json.dump(self.mem.snapshot(), f, indent=1)

    def finish(self):
        self.save()
        with open(os.path.join(self.a.out, "keyframes.json"), "w") as f:
            json.dump(dict(K=self.K.tolist() if self.K is not None else None, keyframes=self.kf_log,
                           det_ms_mean=float(np.mean(self.t_det) * 1000) if self.t_det else None), f)
        if self.writer is not None:
            self.writer.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--rate", type=float, default=2.0, help="keyframes per sim second")
    p.add_argument("--box_thr", type=float, default=0.35)
    p.add_argument("--no_video", dest="video", action="store_false")
    p.add_argument("--memory_init", default=None, help="start from a saved memory.json (e.g. after exploration)")
    p.add_argument("--pipeline", default="m2", choices=["m2", "precise"])
    p.add_argument("--fusion", default="default", choices=["default", "relaxed", "balanced"],
                   help="relaxed: confirm after 2 observations from 1 view, prune after 20 misses, never demote / expire")
    p.add_argument("--frame", default="map", help="memory frame (scene world frame); 'world' when SLAM owns 'map'")
    a = p.parse_args()
    rclpy.init()
    n = PerceptionNode(a)
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    n.finish()
    n.get_logger().info(f"saved memory ({len(n.mem.landmarks)} landmarks) to {a.out}")
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
