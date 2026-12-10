#!/usr/bin/env python3
"""Frontier-based exploration on the online SLAM map, driving Nav2 (runs in the autonav-nav2 container).

Loop: frontiers = free cells of /map next to unknown cells, clustered (8-connected); pick the cluster with the best
size / distance trade-off, send NavigateToPose to it, spin 360 deg on arrival (look around for the object memory),
blacklist frontiers that fail or time out. Stops when no frontier is left or after --max_time sim seconds and
publishes /explore/status = "done".

    python3 -m autonav.ros.frontier_explorer --max_time 600 --log outputs/m3/840873/explore.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose, Spin
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


def find_frontiers(grid: np.ndarray, min_size: int):
    """grid: int8 HxW (-1 unknown, 0 free, >0 occupied). Returns list of (cells Nx2 [r,c])."""
    free = grid == 0
    unk = grid == -1
    nb_unk = np.zeros_like(free)
    nb_unk[1:, :] |= unk[:-1, :]
    nb_unk[:-1, :] |= unk[1:, :]
    nb_unk[:, 1:] |= unk[:, :-1]
    nb_unk[:, :-1] |= unk[:, 1:]
    fr = free & nb_unk
    seen = np.zeros_like(fr)
    out = []
    H, W = fr.shape
    for r0, c0 in zip(*np.nonzero(fr)):
        if seen[r0, c0]:
            continue
        q, cells = deque([(r0, c0)]), []
        seen[r0, c0] = True
        while q:
            r, c = q.popleft()
            cells.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and fr[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        q.append((rr, cc))
        if len(cells) >= min_size:
            out.append(np.array(cells))
    return out


class FrontierExplorer(Node):
    def __init__(self, a):
        super().__init__("autonav_frontier_explorer", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.a = a
        self.map = None
        self.create_subscription(OccupancyGrid, "/map", self.on_map,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.costmap = None
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: setattr(self, "costmap", m),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.spin = ActionClient(self, Spin, "spin")
        self.planner = ActionClient(self, ComputePathToPose, "compute_path_to_pose")
        self.pub_status = self.create_publisher(String, "/explore/status", 10)
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.n_recoveries = 0
        self.scan_l1 = None
        self.create_subscription(LaserScan, "/scan_l1", self.on_scan_l1, qos_profile_sensor_data)
        self.clear_srv = [self.create_client(ClearEntireCostmap, s) for s in
                          ("/local_costmap/clear_entirely_local_costmap", "/global_costmap/clear_entirely_global_costmap")]
        self.blacklist = []
        self.log = dict(goals=[], path_len=0.0)

    def on_scan_l1(self, m):
        r = np.asarray(m.ranges, float)
        self.scan_l1 = (m.angle_min + np.arange(len(r)) * m.angle_increment, r)

    def on_map(self, m):
        self.map = m

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def pose(self, retries=20):
        for _ in range(retries):  # TF can be briefly unavailable (e.g. while slam_toolbox updates map -> odom)
            try:
                t = self.tf.lookup_transform("map", "base_footprint", Time())
                break
            except Exception:  # noqa: BLE001
                rclpy.spin_once(self, timeout_sec=0.05)
        else:
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def wait(self, fut, timeout):
        t0 = time.monotonic()
        last = self.pose()
        while not fut.done() and time.monotonic() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            p = self.pose()
            if p and last:
                self.log["path_len"] += math.hypot(p[0] - last[0], p[1] - last[1])
            last = p or last
        return fut.done()

    def do_spin(self):
        g = Spin.Goal()
        g.target_yaw = 2 * math.pi * 0.98
        g.time_allowance.sec = 30
        f = self.spin.send_goal_async(g)
        if not self.wait(f, 10) or not f.result().accepted:
            return
        self.wait(f.result().get_result_async(), 40)

    def cost_at(self, x, y):
        cm = self.costmap
        if cm is None:
            return None
        res, ox, oy = cm.info.resolution, cm.info.origin.position.x, cm.info.origin.position.y
        c, r = int((x - ox) / res), int((y - oy) / res)
        if 0 <= r < cm.info.height and 0 <= c < cm.info.width:
            return int(cm.data[r * cm.info.width + c])
        return "out"

    def unstick(self):
        """Robot ended up inside the inflated zone of an obstacle (the planner refuses to start there): step away
        from the nearest obstacle with direct velocity commands, then clear the costmaps."""
        p = self.pose()
        cm = self.costmap
        vx = -0.25
        if p and cm is not None:
            res, ox, oy = cm.info.resolution, cm.info.origin.position.x, cm.info.origin.position.y
            g = np.array(cm.data, np.int16).reshape(cm.info.height, cm.info.width)
            c0, r0 = int((p[0] - ox) / res), int((p[1] - oy) / res)
            rr, cc = np.nonzero(g[max(0, r0 - 10):r0 + 11, max(0, c0 - 10):c0 + 11] >= 99)
            if len(rr):
                dx = (cc + max(0, c0 - 10) - c0).mean()
                dy = (rr + max(0, r0 - 10) - r0).mean()
                ahead = dx * math.cos(p[2]) + dy * math.sin(p[2])
                vx = -0.25 if ahead > 0 else 0.25  # obstacles mostly in front -> back up, else step forward
        m = Twist()
        m.linear.x = vx
        t0 = self.now()
        while self.now() - t0 < 1.6:
            self.pub_cmd.publish(m)
            rclpy.spin_once(self, timeout_sec=0.05)
        self.pub_cmd.publish(Twist())
        self.clear_costmaps()

    def clear_costmaps(self):
        for c in self.clear_srv:
            if c.service_is_ready():
                self.wait(c.call_async(ClearEntireCostmap.Request()), 3)

    def plan_length(self, x, y):
        """Length of the global plan to (x, y), or None if Nav2 cannot plan there (skip unreachable frontiers)."""
        g = ComputePathToPose.Goal()
        g.goal.header.frame_id = "map"
        g.goal.pose.position.x, g.goal.pose.position.y = float(x), float(y)
        g.goal.pose.orientation.w = 1.0
        g.use_start = False
        f = self.planner.send_goal_async(g)
        if not self.wait(f, 5) or not f.result().accepted:
            return None
        rf = f.result().get_result_async()
        if not self.wait(rf, 5) or rf.result().status != GoalStatus.STATUS_SUCCEEDED:
            return None
        P = np.array([[p.pose.position.x, p.pose.position.y] for p in rf.result().result.path.poses])
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0

    def go(self, x, y, yaw, timeout, attempts=3):
        """NavigateToPose with a progress watchdog: if the robot moves < 0.2 m in 10 s (wedged against furniture,
        a door leaf, ...), cancel, run the recovery (back off, turn away, clear costmaps) and retry; give up after
        `attempts` tries (the caller blacklists the goal)."""
        for k in range(attempts):
            res = self._go_once(x, y, yaw, timeout)
            if res == "ok":
                return True
            if res != "stuck":
                return False
            self.n_recoveries += 1
            self.get_logger().warn(f"no progress -> recovery #{self.n_recoveries} (attempt {k + 1}/{attempts})")
            self.recover()
        return False

    def _go_once(self, x, y, yaw, timeout):
        g = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.pose = ps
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

    def recover(self):
        """Back off from whatever the robot is pressed against and turn toward the most open direction
        (from /scan_l1, which includes obstacles up to head height), then clear the costmaps."""
        rng = self.scan_l1
        turn = 1.0
        back = -0.25
        if rng is not None:
            r = np.where(np.isfinite(rng[1]), rng[1], 10.0)
            a = rng[0]
            front = r[np.abs(a) < 0.6].min() if (np.abs(a) < 0.6).any() else 10
            rear = r[np.abs(np.abs(a) - math.pi) < 0.6].min() if (np.abs(np.abs(a) - math.pi) < 0.6).any() else 10
            back = -0.25 if rear > front else 0.25  # move away from the closer side
            left = r[(a > 0.4) & (a < 2.0)].mean() if ((a > 0.4) & (a < 2.0)).any() else 0
            right = r[(a < -0.4) & (a > -2.0)].mean() if ((a < -0.4) & (a > -2.0)).any() else 0
            turn = 1.0 if left >= right else -1.0
        for vx, wz, dur in ((back, 0.0, 1.5), (0.0, 0.8 * turn, 2.0)):
            m = Twist()
            m.linear.x, m.angular.z = vx, wz
            t0 = self.now()
            while self.now() - t0 < dur:
                self.pub_cmd.publish(m)
                rclpy.spin_once(self, timeout_sec=0.05)
        self.pub_cmd.publish(Twist())
        self.clear_costmaps()

    def pick(self, p):
        m = self.map
        res, ox, oy = m.info.resolution, m.info.origin.position.x, m.info.origin.position.y
        grid = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        cands = []
        # long frontiers (e.g. a ring around the robot) are split into 1 m bins; each bin is a candidate
        for cells in find_frontiers(grid, self.a.min_size):
            bins = {}
            for rc in cells:
                bins.setdefault((int(rc[0] * res), int(rc[1] * res)), []).append(rc)
            for bcells in bins.values():
                if len(bcells) < self.a.min_size // 2:
                    continue
                bcells = np.array(bcells)
                ctr = bcells.mean(axis=0)
                rc = bcells[np.argmin(((bcells - ctr) ** 2).sum(1))]
                x, y = ox + (rc[1] + 0.5) * res, oy + (rc[0] + 0.5) * res
                if any(math.hypot(x - bx, y - by) < 0.6 for bx, by in self.blacklist):
                    continue
                g = self.safe_goal(x, y, p)
                if g is None:
                    continue
                x, y = g
                d = math.hypot(x - p[0], y - p[1])
                if d < 0.8:
                    continue
                cands.append((len(bcells) * res - 0.5 * d, x, y, len(bcells) * res, d))
        return sorted(cands, reverse=True)

    def safe_goal(self, x, y, p, radius=0.8, max_cost=35):
        """Low-cost known cell of the global costmap within radius of (x, y) (frontier cells themselves sit next
        to unknown space / walls, where the planner refuses to end); the one closest to (x, y) wins."""
        cm = self.costmap
        if cm is None:
            return x, y
        res, ox, oy = cm.info.resolution, cm.info.origin.position.x, cm.info.origin.position.y
        g = np.array(cm.data, np.int16).reshape(cm.info.height, cm.info.width)
        c0, r0 = int((x - ox) / res), int((y - oy) / res)
        k = int(radius / res)
        r_lo, r_hi, c_lo, c_hi = max(0, r0 - k), min(g.shape[0], r0 + k + 1), max(0, c0 - k), min(g.shape[1], c0 + k + 1)
        if r_lo >= r_hi or c_lo >= c_hi:  # (x, y) is outside the costmap
            return None
        sub = g[r_lo:r_hi, c_lo:c_hi]
        rr, cc = np.mgrid[r_lo:r_hi, c_lo:c_hi]
        ok = (sub >= 0) & (sub <= max_cost)
        if not ok.any():
            return None
        d2 = (rr - r0) ** 2 + (cc - c0) ** 2
        i = np.argmin(np.where(ok, d2, 1 << 30))
        return ox + (cc.flat[i] + 0.5) * res, oy + (rr.flat[i] + 0.5) * res

    def run(self):
        self.get_logger().info("waiting for map, TF and Nav2 ...")
        t0 = time.monotonic()
        while (self.map is None or self.pose() is None) and time.monotonic() - t0 < 120:
            rclpy.spin_once(self, timeout_sec=0.2)
        self.nav.wait_for_server(timeout_sec=60)
        self.spin.wait_for_server(timeout_sec=60)
        start = self.now()
        self.do_spin()
        while self.now() - start < self.a.max_time:
            for _ in range(5):
                rclpy.spin_once(self, timeout_sec=0.05)
            p = self.pose()
            cands = self.pick(p) if p else []
            best = None
            for cand in cands[:20]:  # best-scored frontier that Nav2 can actually plan to
                L = self.plan_length(cand[1], cand[2])
                if L is not None:
                    best = cand
                    break
                self.blacklist.append((cand[1], cand[2]))
                self.get_logger().info(f"  no plan to ({cand[1]:.2f},{cand[2]:.2f}): cost start={self.cost_at(p[0], p[1])} "
                                       f"goal={self.cost_at(cand[1], cand[2])}")
            if best is None:
                if not cands:
                    self.get_logger().info("no frontiers left")
                    break
                start_cost = self.cost_at(p[0], p[1])
                if isinstance(start_cost, int) and 0 <= start_cost < 50:
                    # start is fine, so the remaining frontiers look unreachable (seen through windows / closed
                    # doors); planning can fail transiently, so only give up after 3 rounds with cleared costmaps
                    self.n_unreachable_rounds = getattr(self, "n_unreachable_rounds", 0) + 1
                    if self.n_unreachable_rounds >= 3:
                        self.get_logger().info("no reachable frontier left")
                        break
                    self.blacklist = self.blacklist[:-len(cands[:20])] if cands else self.blacklist
                    self.clear_costmaps()
                    self.do_spin()
                    continue
                self.get_logger().info(f"start cell cost {start_cost} -> unstick")
                self.unstick()
                continue
            self.n_unreachable_rounds = 0
            _, x, y, size, d = best
            yaw = math.atan2(y - p[1], x - p[0])
            self.get_logger().info(f"frontier ({x:.2f},{y:.2f}) size {size:.1f} m, {d:.1f} m away")
            ok = self.go(x, y, yaw, timeout=max(40.0, 15 * d))
            if not ok:
                self.clear_costmaps()  # drop stale / spurious obstacles before the next attempt
            self.log["goals"].append(dict(t=round(self.now() - start, 1), x=x, y=y, ok=ok))
            self.blacklist.append((x, y))
            if ok:
                self.do_spin()
        self.log["duration"] = self.now() - start
        self.log["recoveries"] = self.n_recoveries
        self.get_logger().info(f"exploration done: {len(self.log['goals'])} goals, path {self.log['path_len']:.1f} m, "
                               f"{self.log['duration']:.0f} s")
        if self.a.log:
            json.dump(self.log, open(self.a.log, "w"), indent=1)
        for _ in range(10):
            self.pub_status.publish(String(data="done"))
            rclpy.spin_once(self, timeout_sec=0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_time", type=float, default=600.0)
    ap.add_argument("--min_size", type=int, default=8, help="min frontier cells (5 cm each)")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    rclpy.init()
    n = FrontierExplorer(a)
    n.run()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
