#!/usr/bin/env python3
"""PointNav runner with the "see the passage, align, go straight" skill (GT pose, same Nav2 stack / RPP).

Perception (robot's own sensors only, no labels / mesh at runtime): /scan (lidar_link), /scan_l1 (L1 points 5-50 cm,
base_footprint) and depth-camera points in the 5-50 cm band are accumulated in a 5 cm hit grid (map frame). While Nav2
drives, the current global plan (/plan) is checked for a narrow short passage (autonav.nav.passage: door frame or
short channel, clear width < --guide_width) within 2.5 m. Then:
  1. cancel the Nav2 goal, go (Nav2) to a pre-passage pose 0.6 m before the entry on the midline, facing along the
     passage normal;
  2. fine-align with direct velocity commands (yaw + sidestep vy) to the live-measured midline;
  3. drive straight through at 0.2 m/s with lateral / heading correction from the live jamb measurement, until
     0.45 m past the exit; then resume Nav2 to the goal.
Commands go to /cmd_vel_smoothed, i.e. through Nav2's collision_monitor (the geometric safety layer stays).
Passages narrower than body + 2 x 3 cm are reported impassable (no attempt). Passage memory (centre, width, seen /
passed / stuck counts) persists across episodes and is saved with the runs.

    python3 -m autonav.ros.door_guide_runner --episodes config/pointnav_840873.json --log outputs/.../runs.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2
from std_msgs.msg import String

from autonav.nav.passage import HitGrid, PassageMemory, detect_on_path, refine
from autonav.ros.pointnav_runner import PointNavRunner

BODY_W = 0.38
BODY_H = 0.42  # the dog's height incl. the head-mounted L1: geometry above it is passed under


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def dz(v, vmin, vmax):
    """dead-zone compensation: keep the sign, magnitude clipped to [vmin, vmax]."""
    return math.copysign(min(max(abs(v), vmin), vmax), v) if v != 0 else 0.0


def tf_matrix(t):
    q = t.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    tr = t.transform.translation
    return R, np.array([tr.x, tr.y, tr.z])


class DoorGuideRunner(PointNavRunner):
    def __init__(self, a):
        super().__init__(a)
        self.grid = HitGrid(res=0.05, min_hits=2)
        self.memory = PassageMemory()
        self.guiding = False
        self.pending = None
        self.last_door_t = -1e9
        self.plan_xy = None
        self.K = None
        # into Nav2's command chain (controller output -> velocity_smoother -> collision_monitor -> /cmd_vel): the
        # geometric safety layer stays in force for every guide command
        self.pub_guide = self.create_publisher(Twist, "/cmd_vel_smoothed", 10)  # into collision_monitor (the smoother allows no vy)
        # inside a tight passage the collision_monitor stop box (0.80 x 0.44 m) cannot pass a 0.57 m opening with a few
        # degrees of yaw; there the guide drives /cmd_vel directly with its own body-outline stop check (body_blocked)
        self.pub_direct = self.create_publisher(Twist, "/cmd_vel", 10)
        self.direct = False
        self.n_body_stops = 0
        from lifecycle_msgs.srv import ChangeState
        self.cm_lc = self.create_client(ChangeState, "/collision_monitor/change_state")
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        # L1 3D points filtered to the body-height band (0.05-BODY_H): /scan_l1 is flattened up to 0.5 m and would count
        # overhangs the 0.4 m tall dog passes under (door 67 channel: an object at 0.45 m)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_points, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Path, "/plan", self.on_plan_xy, 10)
        self.rgb_doors = []  # (t, x, y) from door_rgb_node (semantic cue / cross-check)
        self.create_subscription(String, "/door_rgb", self.on_rgb_doors, 10)
        self.n_depth = 0
        self.attempts = {}

    def run_episode(self, ep):
        self.attempts = {}
        self.pending = None
        return super().run_episode(ep)

    # ---------------- perception
    def lookup(self, frame):
        try:
            return self.tf.lookup_transform("map", frame, Time())
        except Exception:  # noqa: BLE001
            return None

    def add_scan(self, m, frame):
        t = self.lookup(frame)
        if t is None:
            return
        r = np.asarray(m.ranges, float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > 0.1) & (r < 4.0)
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x0, y0 = t.transform.translation.x, t.transform.translation.y
        ang = a[ok] + yaw  # scans are binned relative to the heading (yaw-only frame)
        self.grid.add(np.stack([x0 + r[ok] * np.cos(ang), y0 + r[ok] * np.sin(ang)], 1))

    def on_scan(self, m):
        self.add_scan(m, "lidar_link")

    def on_scan_l1_hits(self, m):
        self.add_scan(m, "base_footprint")

    def on_points(self, m):
        if not hasattr(self, "_pc_n"):
            self._pc_n = 0
        self._pc_n += 1
        if self._pc_n % 2:
            return
        t = self.lookup(m.header.frame_id or "lidar_link")
        if t is None or m.point_step != 12:
            return
        P = np.frombuffer(m.data, np.float32).reshape(-1, 3).astype(float)
        R, tr = tf_matrix(t)
        W = P @ R.T + tr
        band = (W[:, 2] > 0.05) & (W[:, 2] < BODY_H) & (np.linalg.norm(W[:, :2] - tr[:2], axis=1) < 4.0)
        self.grid.add(W[band, :2])

    def on_info(self, m):
        self.K = np.array(m.k, float).reshape(3, 3)

    def on_depth(self, m):
        self.n_depth += 1
        if self.K is None or self.n_depth % 2:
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
        band = (P[:, 2] > 0.05) & (P[:, 2] < BODY_H)
        self.grid.add(P[band, :2])

    def on_rgb_doors(self, m):
        msg = json.loads(m.data)
        for d in msg["doors"]:
            self.rgb_doors.append((msg["t"], d["center"][0], d["center"][1]))

    def rgb_support(self, d, radius=0.8):
        """number of RGB door detections near the passage centre (any time so far: doors do not move)."""
        return sum(1 for _, x, y in self.rgb_doors if math.hypot(x - d.center[0], y - d.center[1]) < radius)

    def on_plan_xy(self, m):
        if len(m.poses) > 1:
            self.plan_xy = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses])

    # ---------------- passage check while Nav2 drives
    def check_passage(self):
        if self.guiding or self.plan_xy is None or self.now() - self.last_door_t < 3.0:
            return None
        p = self.pose(retries=1)
        if p is None:
            return None
        P = self.plan_xy
        i0 = int(np.argmin(np.linalg.norm(P - np.array(p[:2]), axis=1)))
        d = detect_on_path(self.grid, P[i0:], max_s=2.5)
        if d is None or d.width >= self.a.guide_width:
            return None
        for m in self.memory.items:  # give up guiding a passage after 3 failed attempts in this episode
            if math.dist(m.center, d.center) < self.memory.match and self.attempts.get(id(m), 0) >= 3:
                return None
        before = float((np.array(p[:2]) - d.entry()) @ d.n)
        if before > -0.3:  # already at / in the passage
            return None
        return d

    def _go_once(self, x, y, yaw, timeout):
        """same as FrontierExplorer._go_once, plus: abort ("door") when a narrow passage shows up on the plan."""
        from action_msgs.msg import GoalStatus
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import NavigateToPose
        g = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.pose = ps
        self.plan_xy = None
        f = self.nav.send_goal_async(g)
        if not self.wait(f, 10) or not f.result().accepted:
            return "rejected"
        h = f.result()
        rf = h.get_result_async()
        t0 = self.now()
        p0, tp = self.pose(), self.now()
        while not rf.done():
            self.wait(rf, 1.0)
            p = self.pose()
            if not self.guiding:
                d = self.check_passage()
                if d is not None:
                    h.cancel_goal_async()
                    self.wait(rf, 5)
                    self.pending = d
                    return "door"
            if p and p0 and math.hypot(p[0] - p0[0], p[1] - p0[1]) > 0.2:
                p0, tp = p, self.now()
            elif p and math.hypot(p[0] - x, p[1] - y) > 0.5 and self.now() - tp > 10.0:
                h.cancel_goal_async()
                self.wait(rf, 5)
                return "stuck"
            if self.now() - t0 > timeout:
                h.cancel_goal_async()
                self.wait(rf, 5)
                return "timeout"
        return "ok" if rf.result().status == GoalStatus.STATUS_SUCCEEDED else "failed"

    def go(self, x, y, yaw, timeout, attempts=3):
        if self.guiding:
            return super().go(x, y, yaw, timeout, attempts)
        t_end = self.now() + timeout
        while True:
            ok = super().go(x, y, yaw, max(5.0, t_end - self.now()), attempts)
            if self.pending is None:
                return ok
            d, self.pending = self.pending, None
            self.pass_passage(d, t_end)
            if self.now() > t_end - 5:
                return False

    # ---------------- the skill
    def collision_monitor(self, active):
        """pause Nav2's collision_monitor (lifecycle deactivate) for the tight straight pass, then re-activate it -
        otherwise it keeps relaying the smoother's zero commands onto /cmd_vel. The guide's own body-outline check
        replaces it meanwhile."""
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState
        if not self.cm_lc.service_is_ready():
            self.get_logger().warn("collision_monitor lifecycle service not ready")
            return False
        req = ChangeState.Request()
        req.transition.id = Transition.TRANSITION_ACTIVATE if active else Transition.TRANSITION_DEACTIVATE
        f = self.cm_lc.call_async(req)
        self.wait(f, 3.0)
        ok = f.done() and f.result() is not None and f.result().success
        self.get_logger().info(f"collision_monitor {'activate' if active else 'deactivate'}: {ok}")
        return ok

    def body_blocked(self, vx_b, vy_b, margin=0.01):
        """own geometric safety check: any /scan_l1 point inside the true body outline (Go2 ~0.70 x 0.31 m) grown by
        `margin`, on the side we are moving to."""
        if self.scan_l1 is None:
            return False
        a, r = self.scan_l1
        ok = np.isfinite(r)
        x, y = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        inside = (x > -0.36 - margin) & (x < 0.38 + margin) & (np.abs(y) < 0.165 + margin)
        if not inside.any():
            return False
        xi, yi = x[inside], y[inside]
        return bool(((xi * vx_b + yi * vy_b) > 0).any())  # only block motion toward the contact

    def send(self, vx_w, vy_w, wz, yaw):
        m = Twist()
        c, s = math.cos(yaw), math.sin(yaw)
        m.linear.x = c * vx_w + s * vy_w
        m.linear.y = -s * vx_w + c * vy_w
        m.angular.z = wz
        if self.direct:
            if self.body_blocked(m.linear.x, m.linear.y):
                self.n_body_stops += 1
                m.linear.x = m.linear.y = 0.0
            self.pub_direct.publish(m)
        else:
            self.pub_guide.publish(m)

    def stop(self):
        (self.pub_direct if self.direct else self.pub_guide).publish(Twist())

    def event(self, phase, d, **kw):
        if self.rec is not None:
            self.rec.setdefault("doors", []).append(dict(t=round(self.now(), 2), phase=phase, door=d.to_dict(), **kw))
        self.get_logger().info(f"passage {phase}: centre ({d.center[0]:.2f},{d.center[1]:.2f}) width {d.width:.2f} "
                               f"length {d.length:.2f} {kw}")

    def live(self, d):
        """re-measure the passage around its remembered centre from the current hit grid (robot-centric jambs)."""
        d2 = refine(self.grid, d.center, n_hint=d.n)
        if d2 is not None and math.dist(d2.center, d.center) < 0.3 and abs(d2.width - d.width) < 0.12:
            return d2
        return d

    def align(self, d, max_s):
        """turn to the passage normal, then sidestep onto the midline (live-measured)."""
        yaw_n = math.atan2(d.n[1], d.n[0])
        t0 = self.now()
        e_lat = e_yaw = 0.0
        while self.now() - t0 < max_s:
            p = self.pose(retries=2)
            if p is None:
                break
            e_lat = float((np.array(p[:2]) - d.center) @ d.u)
            e_yaw = wrap(yaw_n - p[2])
            if abs(e_yaw) > 0.035:
                self.send(0.0, 0.0, dz(1.5 * e_yaw, 0.3, 0.6), p[2])
            elif abs(e_lat) > 0.02:
                v = -dz(1.5 * e_lat, 0.2, 0.25) * d.u
                self.send(v[0], v[1], 0.0, p[2])
            else:
                break
            self.wait_s(0.1)
        self.stop()
        self.wait_s(0.3)
        return e_lat, e_yaw

    def cost_at(self, x, y):
        """global costmap value (0-100, -1 unknown) at a map point, or None."""
        cm = self.costmap
        if cm is None:
            return None
        res, ox, oy = cm.info.resolution, cm.info.origin.position.x, cm.info.origin.position.y
        c, r = int((x - ox) / res), int((y - oy) / res)
        if 0 <= r < cm.info.height and 0 <= c < cm.info.width:
            return int(cm.data[r * cm.info.width + c])
        return None

    def pick_pre_pose(self, d, max_cost=60):
        """line-up pose on the passage midline before the entry: the closest of 0.5-1.2 m whose costmap cost (and that
        of the cells under the body's front and rear) is low enough for Nav2 to reach and stop there."""
        for back in np.arange(0.5, 1.25, 0.1):
            q = d.entry() - back * d.n
            pts = [q, q + 0.3 * d.n, q - 0.3 * d.n]
            costs = [self.cost_at(*p) for p in pts]
            if all(c is not None and 0 <= c <= max_cost for c in costs):
                return q
        return None

    def pass_passage(self, d, t_end):
        mem = self.memory.update(d)
        self.attempts[id(mem)] = self.attempts.get(id(mem), 0) + 1
        self.last_door_t = self.now()
        if d.width < BODY_W + 0.06:
            self.event("impassable", d)
            self.attempts[id(mem)] = 99  # do not re-trigger (and abort Nav2) on it again this episode
            return
        self.event("detected", d, n_seen=mem.n_seen, rgb_door_hits=self.rgb_support(d))
        self.guiding = True
        try:
            yaw_n = math.atan2(d.n[1], d.n[0])
            pre = self.pick_pre_pose(d)
            if pre is None:  # no reachable line-up pose on the midline: leave this passage to Nav2
                self.attempts[id(mem)] = 99
                self.event("no_lineup_pose", d)
                return
            self.log_state("passage_approach")
            ok = super().go(float(pre[0]), float(pre[1]), yaw_n, min(20.0, max(5.0, t_end - self.now())), attempts=1)
            if not ok:
                self.attempts[id(mem)] = self.attempts.get(id(mem), 0) + 1  # an approach failure costs double
                self.event("approach_failed", d)
                return
            # fine alignment: yaw first, then sidestep (commands with a minimum magnitude - the walking policy
            # stands still on small commands)
            self.log_state("passage_align")
            d = self.live(d)
            e_lat, e_yaw = self.align(d, 12.0)
            self.event("aligned", d, e_lat=round(e_lat, 3), e_yaw_deg=round(math.degrees(e_yaw), 1))
            # straight through: forward along n; before the entry, re-align in place if off the midline
            self.log_state("passage_through")
            self.n_body_stops = 0
            t0 = self.now()
            last_live = t0
            prog = (None, t0)
            n_realign = 0
            while self.now() - t0 < 40.0:
                p = self.pose(retries=2)
                if p is None:
                    break
                if self.now() - last_live > 0.5:
                    d = self.live(d)
                    last_live = self.now()
                q = np.array(p[:2])
                past = float((q - d.exit()) @ d.n)
                to_entry = float((q - d.entry()) @ d.n)  # < 0: centre before the entry
                if past > 0.25:  # centre out of the narrow part: Nav2 takes over (it can turn, the straight drive cannot)
                    break
                e_lat = float((q - d.center) @ d.u)
                e_yaw = wrap(math.atan2(d.n[1], d.n[0]) - p[2])
                # re-align in place only while the body is still clear of the opening (centre >= 0.35 m before it)
                if to_entry < -0.35 and (abs(e_lat) > 0.06 or abs(e_yaw) > 0.1) and n_realign < 1:
                    self.stop()
                    n_realign += 1
                    self.align(d, 8.0)
                    prog = (None, self.now())
                    continue
                # in the opening: heading correction only; sidestep only if clearly off the midline
                vy = -dz(1.5 * e_lat, 0.15, 0.2) if (abs(e_lat) > 0.08 or (to_entry < -0.35 and abs(e_lat) > 0.04)) else 0.0
                wz = dz(2.0 * e_yaw, 0.25, 0.5) if abs(e_yaw) > 0.035 else 0.0
                v = 0.45 * d.n + vy * d.u  # the walking policy barely moves at <= 0.2 m/s (door walk test)
                self.send(v[0], v[1], wz, p[2])
                self.wait_s(0.1)
                if prog[0] is None or math.dist(prog[0], p[:2]) > 0.05:
                    prog = (p[:2], self.now())
                elif self.now() - prog[1] > 6.0:
                    break
            self.stop()
            p = self.pose()
            past = float((np.array(p[:2]) - d.exit()) @ d.n) if p else -9
            if past > 0.0:  # body centre out of the narrow part: Nav2 takes over
                mem.n_passed += 1
                self.event("passed", d, t_through=round(self.now() - t0, 1), body_stops=self.n_body_stops)
            else:
                mem.n_stuck += 1
                self.event("stuck", d, past=round(past, 2), body_stops=self.n_body_stops)
                t1 = self.now()
                while self.now() - t1 < 1.5:  # back out along -n
                    self.send(*(-0.2 * d.n), 0.0, self.pose(retries=1)[2] if self.pose(retries=1) else 0.0)
                    self.wait_s(0.1)
                self.stop()
            self.clear_costmaps()
            self.log_state("navigating")
        finally:
            if self.direct:
                self.stop()
                self.direct = False
                self.collision_monitor(True)
            self.guiding = False
            self.last_door_t = self.now()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--max_time", type=float, default=0)
    ap.add_argument("--min_size", type=int, default=8)
    ap.add_argument("--guide_width", type=float, default=0.7, help="use the skill for passages narrower than this")
    a = ap.parse_args()
    rclpy.init()
    n = DoorGuideRunner(a)
    t0 = time.monotonic()
    while n.pose() is None and time.monotonic() - t0 < 120:
        rclpy.spin_once(n, timeout_sec=0.2)
    n.nav.wait_for_server(timeout_sec=60)
    out = []
    for ep in json.load(open(a.episodes)):
        r = n.run_episode(ep)
        r["passage_memory"] = n.memory.to_list()
        out.append(r)
        n.get_logger().info(f"episode {r['id']} ({r['bin']} m, L={r['shortest_m']}): {r['result']} in {r['time_s']:.0f}s, "
                            f"path {r['path_m']:.1f} m, final dist {r['final_dist']}, falls {r['falls']}, "
                            f"recoveries {r['recoveries']}, passages {sum(1 for e in r.get('doors', []) if e['phase'] == 'passed')}"
                            f"/{sum(1 for e in r.get('doors', []) if e['phase'] == 'detected')}")
        json.dump(out, open(a.log, "w"))
    json.dump(dict(passages=n.memory.to_list()), open(a.log.replace("runs.json", "passages.json"), "w"), indent=1)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
