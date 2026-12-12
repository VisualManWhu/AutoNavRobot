"""M1: Unitree Go2 in an InteriorGS scene, driven over ROS 2 like the real robot.

Subscribes
  /cmd_vel                      geometry_msgs/Twist   (clamped to the policy command ranges, 0.5 s timeout)
Publishes
  /clock                        rosgraph_msgs/Clock   (sim time; use use_sim_time:=true on the host side)
  /odom                         nav_msgs/Odometry     (ground truth, odom frame = robot start pose)
  /tf                           odom -> base_footprint (planar) -> base_link
  /tf_static                    base_link -> camera_link -> camera_optical_frame, base_link -> lidar_link
  /camera/color/image_raw       sensor_msgs/Image rgb8   (RTX camera, renders the 3DGS scene)
  /camera/depth/image_raw       sensor_msgs/Image 16UC1  (millimeters like a RealSense, 0 = invalid; ray cast on the
                                scene collision mesh, aligned to color; 32FC1 frames got dropped over UDP)
  /camera/camera_info, /camera/depth/camera_info
  /scan                         sensor_msgs/LaserScan (360 deg single-plane ray cast, "L1-like" mount on the head)
  /lidar/points                 sensor_msgs/PointCloud2 (3D ray cast approximating the Unitree L1, frame lidar_link)
  /scan_l1                      sensor_msgs/LaserScan: L1 points 6-50 cm above the floor flattened to 360 deg
                                (frame base_footprint) - low and overhanging obstacles for Nav2
  /tf_static also has map -> odom (map = scene world frame, so InteriorGS annotations map with world_xy = -xy)

Sensor placement (guesses for the Go2 EDU, adjust later):
  front camera  0.32 m ahead of base, 0.04 m up, 90 deg HFOV, 640x480 @ ~16.7 Hz
  lidar         0.28 m ahead, -0.05 m (chin, like the Unitree L1), 1 deg resolution, 0.1-20 m, 10 Hz
  L1 3D lidar   same mount; Unitree L1 spec: 360 x 90 deg FOV, 21.6k effective pts/s, 11 Hz, 0.05-30 m.
                Approximated as 16 channels over -45..+45 deg (tilting with the body) x 2 deg azimuth = 2880 pts/scan
                at 10 Hz (~29k pts/s); real L1 uses a non-repetitive pattern, this is a regular grid (guess).

The locomotion policy is the Isaac Lab pretrained rough-terrain Go2 velocity policy (height scan on the scene mesh).

Run (inside the container via the wrapper; host networking, Jazzy, UDP transport):
  sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene 840873 [--record outputs/m1/drive.mp4] [--duration 120]
"""
import argparse
import builtins
import functools
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default="840873")
parser.add_argument("--policy", choices=["indoor", "indoor_rough", "rough", "flat"], default="indoor",
                    help="indoor = our fine-tuned flat policy (sim/train_go2_indoor.py); rough/flat = Isaac Lab pretrained")
parser.add_argument("--duration", type=float, default=0.0, help="sim seconds to run (0 = forever)")
parser.add_argument("--no_realtime", action="store_true", help="run as fast as possible instead of <= real time")
parser.add_argument("--exact_collision", action="store_true", help="(default now; kept for old scripts)")
parser.add_argument("--convex_collision", action="store_true",
                    help="use the dataset's convexDecomposition colliders. Default (since 2026-12-11): "
                         "data/scenes_usda/<id>_exactcol.usda if it exists - static colliders as exact triangle meshes "
                         "(convex hulls closed parts of door openings; see sim/make_exact_collision.py)")
parser.add_argument("--record", default=None, help="mp4 path (relative to repo) for front RGB | depth | follow cam")
parser.add_argument("--cam_every", type=int, default=3, help="render/publish cameras every N policy steps (50 Hz / N)")
parser.add_argument("--no_recover", dest="recover", action="store_false",
                    help="disable the automatic recovery stand (reset upright in place after a fall, like Go2's recovery)")
parser.add_argument("--world_frame", default="map",
                    help="name of the scene world frame published as <world_frame> -> odom. Use 'world' when a SLAM node "
                         "owns 'map' (M3); default 'map' for teleop/rviz without SLAM")
parser.add_argument("--rescue", action="store_true",
                    help="eval aid: if the robot is wedged (commanded to move but no motion for 8 s), lift it 0.4 m "
                         "away from the obstacle and count it as a rescue (a human would have to free the real robot)")
parser.add_argument("--gui", action="store_true", help="open the Isaac Sim window (needs DISPLAY in the container)")
parser.add_argument("--l1_band_max", type=float, default=0.42,
                    help="upper height of the L1 points flattened into /scan_l1 (m): the dog's height - geometry above "
                         "it (an open door leaf hanging 0.45 m above the floor) is passed under and must not stop it "
                         "(was 0.50 before 2026-12-12)")
parser.add_argument("--cmd_timeout", type=float, default=0.5,
                    help="stop if no /cmd_vel for this many seconds (<=0: keep the last command, like keyboard teleop)")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = not args.gui
args.enable_cameras = True
args.kit_args = (getattr(args, "kit_args", "") or "") + " --enable isaacsim.ros2.bridge"
print = functools.partial(builtins.print, flush=True)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _die(exc_type, exc, tb):  # Kit keeps running after an uncaught exception; exit hard instead of hanging
    import traceback

    traceback.print_exception(exc_type, exc, tb)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


sys.excepthook = _die

import math
import numpy as np
import torch

import rclpy
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, RayCasterCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, quat_inv, quat_apply, quat_apply_inverse
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg_PLAY
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg_PLAY
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
    UnitreeGo2RoughPPORunnerCfg,
)
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, "/workspace/autonav/sim")
from interiorgs_utils import pick_spawn, scene_paths

paths = scene_paths(args.scene)
_exact = paths["usda"].replace(".usda", "_exactcol.usda")
if not args.convex_collision and os.path.exists(_exact):
    paths["usda"] = _exact
    print(f"[BRIDGE] exact-triangle collision scene: {paths['usda']}")
else:
    print(f"[BRIDGE] dataset convexDecomposition collision scene: {paths['usda']}")
sx, sy, syaw, _, _ = pick_spawn(args.scene)

# ---------------- sensor geometry ----------------
CAM_W, CAM_H, CAM_HFOV = 640, 480, 90.0
CAM_POS = (0.32, 0.0, 0.04)
H_APERTURE = 20.955
FOCAL = H_APERTURE / (2 * np.tan(np.radians(CAM_HFOV / 2)))  # mm, gives the requested HFOV
FX = CAM_W / 2 / np.tan(np.radians(CAM_HFOV / 2))  # pixels
LIDAR_POS = (0.28, 0.0, -0.05)
LIDAR_RES_DEG = 1.0
LIDAR_RANGE = (0.10, 20.0)

# ---------------- env cfg ----------------
cfg = UnitreeGo2RoughEnvCfg_PLAY() if "rough" in args.policy else UnitreeGo2FlatEnvCfg_PLAY()  # indoor = flat cfg
cfg.curriculum.terrain_levels = None
cfg.scene.num_envs = 1
cfg.scene.env_spacing = 0.0
cfg.episode_length_s = 1e6
cfg.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="usd", usd_path=paths["usda"])
cfg.scene.depth_mesh = AssetBaseCfg(
    prim_path="/World/depth_mesh", spawn=sim_utils.UsdFileCfg(usd_path=paths["depth_mesh"], visible=False)
)
if "rough" in args.policy:
    cfg.scene.height_scanner.mesh_prim_paths = ["/World/depth_mesh"]
    cfg.scene.height_scanner.offset.pos = (0.0, 0.0, 0.6)  # below the ceiling
cfg.scene.robot.init_state.pos = (sx, sy, 0.42)
q0 = quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(syaw))
cfg.scene.robot.init_state.rot = tuple(float(v) for v in q0)
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
cfg.commands.base_velocity.heading_command = False
cfg.commands.base_velocity.rel_standing_envs = 0.0
cfg.commands.base_velocity.debug_vis = False
cfg.terminations.base_contact = None
cfg.scene.front_cam = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
    update_period=0.0,
    width=CAM_W,
    height=CAM_H,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=H_APERTURE, clipping_range=(0.05, 30.0)),
    offset=CameraCfg.OffsetCfg(pos=CAM_POS, rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
)
cfg.scene.depth_cam = RayCasterCameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    mesh_prim_paths=["/World/depth_mesh"],
    update_period=0.0,
    offset=RayCasterCameraCfg.OffsetCfg(pos=CAM_POS, rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
    data_types=["distance_to_image_plane"],
    max_distance=20.0,
    pattern_cfg=patterns.PinholeCameraPatternCfg(
        focal_length=FOCAL, horizontal_aperture=H_APERTURE, width=CAM_W, height=CAM_H
    ),
)
cfg.scene.lidar = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    mesh_prim_paths=["/World/depth_mesh"],
    update_period=0.0,
    offset=RayCasterCfg.OffsetCfg(pos=LIDAR_POS),
    ray_alignment="yaw",  # keep the scan plane horizontal
    pattern_cfg=patterns.LidarPatternCfg(
        channels=1, vertical_fov_range=(0.0, 0.0), horizontal_fov_range=(-180.0, 180.0 - LIDAR_RES_DEG),
        horizontal_res=LIDAR_RES_DEG,
    ),
    max_distance=LIDAR_RANGE[1],
)
cfg.scene.lidar3d = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    mesh_prim_paths=["/World/depth_mesh"],
    update_period=0.0,
    offset=RayCasterCfg.OffsetCfg(pos=LIDAR_POS),
    ray_alignment="base",
    pattern_cfg=patterns.LidarPatternCfg(
        channels=16, vertical_fov_range=(-45.0, 45.0), horizontal_fov_range=(-180.0, 178.0), horizontal_res=2.0
    ),
    max_distance=30.0,
)
if args.record or args.gui:
    cfg.scene.follow_cam = CameraCfg(
        prim_path="/World/follow_cam", update_period=0.0, width=640, height=480, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
        offset=CameraCfg.OffsetCfg(pos=(sx + 1.3, sy, 1.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
    )
cfg.sim.render_interval = cfg.decimation * args.cam_every  # render (and update cameras) every cam_every policy steps

env = ManagerBasedRLEnv(cfg=cfg)
agent_cfg = UnitreeGo2RoughPPORunnerCfg() if "rough" in args.policy else UnitreeGo2FlatPPORunnerCfg()
wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(wenv, agent_cfg.to_dict(), log_dir=None, device=env.device)
runner.load(f"/workspace/autonav/data/checkpoints/go2_{args.policy}/checkpoint.pt")
policy = runner.get_inference_policy(device=env.device)

robot = env.scene["robot"]
front, dcam, lidar = env.scene["front_cam"], env.scene["depth_cam"], env.scene["lidar"]
lidar3d = env.scene["lidar3d"]
cmd_term = env.command_manager.get_term("base_velocity")
rng = cmd_term.cfg.ranges
VX_LIM, VY_LIM, WZ_LIM = rng.lin_vel_x, rng.lin_vel_y, rng.ang_vel_z
dt = env.step_dt

# ---------------- ROS 2 ----------------
rclpy.init()
node = rclpy.create_node("go2_isaac_bridge")
qos_sensor = QoSProfile(depth=5, reliability=QoSReliabilityPolicy.BEST_EFFORT, history=QoSHistoryPolicy.KEEP_LAST)
qos_rel = QoSProfile(depth=10)
qos_static = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
pub_clock = node.create_publisher(Clock, "/clock", qos_rel)
pub_odom = node.create_publisher(Odometry, "/odom", qos_rel)
pub_tf = node.create_publisher(TFMessage, "/tf", qos_rel)
pub_tf_static = node.create_publisher(TFMessage, "/tf_static", qos_static)
pub_rgb = node.create_publisher(Image, "/camera/color/image_raw", qos_sensor)
pub_depth = node.create_publisher(Image, "/camera/depth/image_raw", qos_sensor)
pub_info = node.create_publisher(CameraInfo, "/camera/camera_info", qos_sensor)
pub_dinfo = node.create_publisher(CameraInfo, "/camera/depth/camera_info", qos_sensor)
pub_scan = node.create_publisher(LaserScan, "/scan", qos_sensor)
pub_points = node.create_publisher(PointCloud2, "/lidar/points", qos_sensor)
pub_scan_l1 = node.create_publisher(LaserScan, "/scan_l1", qos_sensor)
PC_FIELDS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
last_cmd = {"v": (0.0, 0.0, 0.0), "t": -1e9}


def on_cmd(msg: Twist):
    last_cmd["v"] = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
    last_cmd["t"] = time.monotonic()


node.create_subscription(Twist, "/cmd_vel", on_cmd, qos_rel)
from std_msgs.msg import Int32, String as StringMsg

reset_req = {"pose": None}
node.create_subscription(StringMsg, "/reset_pose",  # "x y yaw" in the scene world frame (evaluation start poses)
                         lambda m: reset_req.__setitem__("pose", [float(v) for v in m.data.split()]), qos_rel)
pub_rescues = node.create_publisher(Int32, "/rescue_count", qos_rel)
stop_req = {"stop": False}
node.create_subscription(StringMsg, "/sim_shutdown",  # graceful stop: finish the step, close the video, exit
                         lambda m: stop_req.__setitem__("stop", True), qos_rel)


def stamp(t):
    m = TimeMsg()
    m.sec = int(t)
    m.nanosec = int((t - int(t)) * 1e9)
    return m


def tf(parent, child, t, xyz, q_wxyz):
    ts = TransformStamped()
    ts.header.stamp = stamp(t)
    ts.header.frame_id = parent
    ts.child_frame_id = child
    ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = map(float, xyz)
    ts.transform.rotation.w, ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z = map(float, q_wxyz)
    return ts


def camera_info(t, frame):
    ci = CameraInfo()
    ci.header.stamp = stamp(t)
    ci.header.frame_id = frame
    ci.width, ci.height = CAM_W, CAM_H
    ci.distortion_model = "plumb_bob"
    ci.d = [0.0] * 5
    cx, cy = CAM_W / 2.0, CAM_H / 2.0
    ci.k = [FX, 0.0, cx, 0.0, FX, cy, 0.0, 0.0, 1.0]
    ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    ci.p = [FX, 0.0, cx, 0.0, 0.0, FX, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return ci


# static TFs: camera_link (x fwd, z up) and REP-103 optical frame (z fwd, x right, y down); lidar_link
q_opt = (0.5, -0.5, 0.5, -0.5)  # camera_link -> camera_optical_frame
# odom frame = start pose of the robot (yaw only); map frame = scene world frame
obs = wenv.get_observations()
p0 = robot.data.root_pos_w[0].clone()
p0[2] = 0.0  # odom origin on the floor (z = 0), so odom/map heights are heights above the floor (costmaps need it)
yaw0 = float(robot.data.heading_w[0])
q_odom = quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(yaw0)).to(env.device)
# a frame can only have one parent: with SLAM owning map -> odom, the scene world frame hangs below odom instead
q_inv = quat_inv(q_odom)
p_inv = quat_apply(q_inv, -p0)
world_tf = (tf(args.world_frame, "odom", 0.0, p0.tolist(), q_odom.tolist()) if args.world_frame == "map"
            else tf("odom", args.world_frame, 0.0, p_inv.tolist(), q_inv.tolist()))
STATIC_TFS = TFMessage(transforms=[
    world_tf,
    tf("base_link", "camera_link", 0.0, CAM_POS, (1, 0, 0, 0)),
    tf("camera_link", "camera_optical_frame", 0.0, (0, 0, 0), q_opt),
    tf("base_link", "lidar_link", 0.0, LIDAR_POS, (1, 0, 0, 0)),
])
pub_tf_static.publish(STATIC_TFS)

writer = None
follow = None
if args.record:
    import imageio.v2 as imageio
    from matplotlib import cm

    os.makedirs(os.path.dirname(os.path.join("/workspace/autonav", args.record)), exist_ok=True)
    writer = imageio.get_writer(os.path.join("/workspace/autonav", args.record), fps=int(round(1 / (dt * args.cam_every))),
                                codec="libx264", quality=7)
if args.record or args.gui:
    from omni.physx import get_physx_scene_query_interface

    sq = get_physx_scene_query_interface()
    follow = env.scene["follow_cam"]
    follow_heading = None
if args.gui:  # show the follow camera in the main viewport
    from omni.kit.viewport.utility import get_active_viewport

    get_active_viewport().camera_path = "/World/follow_cam"

print(f"[BRIDGE] ready: scene={args.scene} spawn=({sx:.2f},{sy:.2f},{np.degrees(syaw):.0f}deg) policy={args.policy} "
      f"dt={dt} cam every {args.cam_every} steps; ranges vx={VX_LIM} vy={VY_LIM} wz={WZ_LIM}")
k = 0
fallen_steps, n_recover = 0, 0
wedge_ref, n_rescue = None, 0
t_wall0 = time.monotonic()
stats = {"rgb": 0, "scan": 0, "odom": 0}
while simulation_app.is_running():
    t_step = time.monotonic()
    rclpy.spin_once(node, timeout_sec=0.0)
    fresh = args.cmd_timeout <= 0 or time.monotonic() - last_cmd["t"] < args.cmd_timeout
    vx, vy, wz = last_cmd["v"] if fresh else (0.0, 0.0, 0.0)
    cmd_term.vel_command_b[:, 0] = float(np.clip(vx, *VX_LIM))
    cmd_term.vel_command_b[:, 1] = float(np.clip(vy, *VY_LIM))
    cmd_term.vel_command_b[:, 2] = float(np.clip(wz, *WZ_LIM))
    if follow is not None and (args.gui or k % args.cam_every == args.cam_every - 1):  # pose the follow cam
        bp = robot.data.root_pos_w[0]
        hq = robot.data.heading_w[0]
        fwd = torch.stack([torch.cos(hq), torch.sin(hq), torch.zeros_like(hq)])
        follow_heading = fwd if follow_heading is None else 0.8 * follow_heading + 0.2 * fwd
        boom = (-1.3 * follow_heading + torch.tensor([0.0, 0.0, 0.8], device=bp.device)).cpu().numpy()
        org = bp.cpu().numpy() + np.array([0.0, 0.0, 0.35])
        L = float(np.linalg.norm(boom))
        hit = sq.raycast_closest(tuple(org.tolist()), tuple((boom / L).tolist()), L + 0.2)
        s = min(1.0, max(0.25, (hit["distance"] - 0.2) / L)) if hit["hit"] else 1.0
        eye = torch.tensor(org + boom * s, device=bp.device, dtype=torch.float32)
        target = bp + 0.8 * follow_heading - torch.tensor([0.0, 0.0, 0.1], device=bp.device)
        follow.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
    with torch.inference_mode():
        actions = policy(obs)
        obs, _, _, _ = wenv.step(actions)
    k += 1
    # wedged detection (eval aid, --rescue): commanded motion but neither translation nor rotation for 8 s
    if args.rescue:
        moving_cmd = abs(vx) > 0.1 or abs(wz) > 0.3
        pw_now = robot.data.root_pos_w[0, :2]
        hq_now = float(robot.data.heading_w[0])
        if wedge_ref is None or not moving_cmd or float(torch.linalg.norm(pw_now - wedge_ref[0])) > 0.08 or \
                abs(math.atan2(math.sin(hq_now - wedge_ref[1]), math.cos(hq_now - wedge_ref[1]))) > 0.1:
            wedge_ref = (pw_now.clone(), hq_now, k)
        elif (k - wedge_ref[2]) * dt > 8.0:
            # move 0.4 m toward the most open direction of the 2D scan
            hits_w = lidar.data.ray_hits_w[0, :, :2]
            rel_w = hits_w - pw_now
            dist_w = torch.linalg.norm(rel_w, dim=-1)
            fin_w = torch.isfinite(dist_w)
            if bool(fin_w.any()):  # most open direction among rays that hit something (misses have inf coords)
                score = torch.where(fin_w, torch.clamp(dist_w, max=3.0), torch.full_like(dist_w, -1.0))
                j = int(torch.argmax(score + 0.01 * torch.rand_like(dist_w)))
                dirv = rel_w[j] / max(float(dist_w[j]), 1e-3)
            else:
                dirv = -torch.tensor([math.cos(hq_now), math.sin(hq_now)], device=env.device)
            with torch.inference_mode():
                pose = robot.data.default_root_state[:, :7].clone()
                pose[:, :2] = pw_now + 0.4 * dirv
                hqt = torch.tensor([hq_now + math.pi / 2], device=env.device)
                pose[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(hqt), torch.zeros_like(hqt), hqt)
                robot.write_root_pose_to_sim(pose)
                robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))
                robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
                obs = wenv.get_observations()
            n_rescue += 1
            wedge_ref = None
            print(f"[BRIDGE] t={k * dt:.1f}s robot wedged -> rescue #{n_rescue}: moved 0.4 m to "
                  f"({float(pose[0, 0]):.2f},{float(pose[0, 1]):.2f})")
    # evaluation: teleport to a requested start pose
    if reset_req["pose"] is not None:
        rx, ry, ryaw = reset_req["pose"]
        reset_req["pose"] = None
        with torch.inference_mode():
            pose = robot.data.default_root_state[:, :7].clone()
            pose[:, 0], pose[:, 1] = rx, ry
            ty = torch.tensor([ryaw], device=env.device)
            pose[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(ty), torch.zeros_like(ty), ty)
            robot.write_root_pose_to_sim(pose)
            robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
            obs = wenv.get_observations()
        wedge_ref = None
        print(f"[BRIDGE] t={k * dt:.1f}s reset to start ({rx:.2f},{ry:.2f},{math.degrees(ryaw):.0f}deg)")
    if k % 50 == 0:
        pub_rescues.publish(Int32(data=n_rescue + n_recover))
    # fall detection -> recovery stand: put the robot back upright where it lies (heading kept), counted in the log
    g_b = robot.data.projected_gravity_b[0]
    fallen_steps = fallen_steps + 1 if float(-g_b[2]) < 0.5 else 0  # tilt > 60 deg
    if args.recover and fallen_steps > int(1.5 / dt):
        with torch.inference_mode():
            pose = robot.data.default_root_state[:, :7].clone()
            pose[:, :2] = robot.data.root_pos_w[:, :2]
            hq = robot.data.heading_w
            pose[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(hq), torch.zeros_like(hq), hq)
            robot.write_root_pose_to_sim(pose)
            robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
            obs = wenv.get_observations()
        n_recover += 1
        fallen_steps = 0
        print(f"[BRIDGE] t={k * dt:.1f}s robot fell -> recovery stand #{n_recover} at "
              f"({float(pose[0, 0]):.2f},{float(pose[0, 1]):.2f})")
    t = k * dt
    pub_clock.publish(Clock(clock=stamp(t)))

    # odometry (ground truth) in the odom frame
    pw = robot.data.root_pos_w[0]
    qw = robot.data.root_quat_w[0]
    p_o = quat_apply_inverse(q_odom, pw - p0)
    q_o = quat_mul(quat_inv(q_odom), qw)
    od = Odometry()
    od.header.stamp = stamp(t)
    od.header.frame_id = "odom"
    od.child_frame_id = "base_link"
    od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = map(float, p_o.tolist())
    od.pose.pose.orientation.w, od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z = map(
        float, q_o.tolist())
    lv, av = robot.data.root_lin_vel_b[0].tolist(), robot.data.root_ang_vel_b[0].tolist()
    od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.linear.z = lv
    od.twist.twist.angular.x, od.twist.twist.angular.y, od.twist.twist.angular.z = av
    pub_odom.publish(od)
    # odom -> base_footprint (planar: x, y, yaw on the floor) -> base_link (height, roll, pitch); 2D SLAM and
    # Nav2 use base_footprint so that their map frame stays at floor height
    yaw_o = torch.atan2(2 * (q_o[0] * q_o[3] + q_o[1] * q_o[2]), 1 - 2 * (q_o[2] ** 2 + q_o[3] ** 2))
    q_fp = torch.stack([torch.cos(yaw_o / 2), torch.zeros_like(yaw_o), torch.zeros_like(yaw_o), torch.sin(yaw_o / 2)])
    q_bl = quat_mul(quat_inv(q_fp), q_o)
    pub_tf.publish(TFMessage(transforms=[
        tf("odom", "base_footprint", t, (float(p_o[0]), float(p_o[1]), 0.0), q_fp.tolist()),
        tf("base_footprint", "base_link", t, (0.0, 0.0, float(p_o[2])), q_bl.tolist()),
    ]))
    stats["odom"] += 1

    if k % 100 == 0:  # re-send the static transforms every 2 s (late joiners that miss the latched copy)
        pub_tf_static.publish(STATIC_TFS)
    # 2D scan at 10 Hz (not while the body is strongly tilted / fallen: the scans would paint the floor
    # into the costmaps as obstacles)
    if k % 5 == 0 and float(-g_b[2]) > 0.9:
        # NB: RayCaster.data.pos_w is the *body* origin; the mount offset is only applied to the ray starts,
        # so the sensor origin is body origin + offset rotated by the alignment (yaw here, full body below)
        lid_off = torch.tensor(LIDAR_POS, device=env.device)
        hq = robot.data.heading_w[0]
        q_yaw = torch.stack([torch.cos(hq / 2), torch.zeros_like(hq), torch.zeros_like(hq), torch.sin(hq / 2)])
        origin2d = lidar.data.pos_w[0] + quat_apply(q_yaw, lid_off)
        hits = lidar.data.ray_hits_w[0]
        # NB: the ray directions of this RayCaster did not follow the body yaw (a spin in place produced a spiral in
        # the map), so the scan is binned from the hit points themselves: bearing relative to the current heading
        rel_h = (hits - origin2d).cpu().numpy()
        fin = np.isfinite(rel_h).all(axis=1)
        rng_h = np.hypot(rel_h[fin, 0], rel_h[fin, 1])
        brg = np.arctan2(rel_h[fin, 1], rel_h[fin, 0]) - float(hq)
        n_scan = int(round(360.0 / LIDAR_RES_DEG))
        bidx = np.round((np.arctan2(np.sin(brg), np.cos(brg)) + np.pi) / np.radians(LIDAR_RES_DEG)).astype(int) % n_scan
        d = np.full(n_scan, np.inf, np.float32)
        np.minimum.at(d, bidx, rng_h.astype(np.float32))
        d = np.where(np.isfinite(d) & (d >= LIDAR_RANGE[0]) & (d <= LIDAR_RANGE[1]), d, np.inf)
        sc = LaserScan()
        sc.header.stamp = stamp(t)
        sc.header.frame_id = "lidar_link"
        sc.angle_min = float(np.radians(-180.0))
        sc.angle_max = float(np.radians(180.0 - LIDAR_RES_DEG))
        sc.angle_increment = float(np.radians(LIDAR_RES_DEG))
        sc.scan_time = 0.1
        sc.range_min, sc.range_max = LIDAR_RANGE
        sc.ranges = d.astype(np.float32).tolist()
        pub_scan.publish(sc)
        stats["scan"] += 1
        # 3D lidar (rays tilt with the body, points in lidar_link)
        h3 = lidar3d.data.ray_hits_w[0]
        origin3d = lidar3d.data.pos_w[0] + quat_apply(robot.data.root_quat_w[0], lid_off)
        rel = h3 - origin3d
        ok = torch.isfinite(rel).all(dim=-1)
        pts = quat_apply_inverse(robot.data.root_quat_w[0].repeat(int(ok.sum()), 1), rel[ok])
        rng_ = torch.linalg.norm(pts, dim=-1)
        pts = pts[(rng_ > 0.05) & (rng_ < 30.0)].cpu().numpy().astype(np.float32)
        pc = PointCloud2()
        pc.header.stamp = stamp(t)
        pc.header.frame_id = "lidar_link"
        pc.height, pc.width = 1, len(pts)
        pc.fields, pc.is_bigendian, pc.point_step, pc.row_step, pc.is_dense = PC_FIELDS, False, 12, 12 * len(pts), True
        pc.data = pts.tobytes()
        pub_points.publish(pc)
        # /scan_l1: the L1 points 6-50 cm above the floor (stool legs, table tops, bed edges ...) flattened into
        # a 360 deg LaserScan around base_footprint (what Nav2's costmaps use for low/overhanging obstacles)
        hw = h3[ok]
        band = (hw[:, 2] > 0.06) & (hw[:, 2] < args.l1_band_max)
        rel2 = (hw[band, :2] - robot.data.root_pos_w[0, :2]).cpu().numpy()
        ang = np.arctan2(rel2[:, 1], rel2[:, 0]) - float(hq)
        ang = np.arctan2(np.sin(ang), np.cos(ang))
        rr = np.hypot(rel2[:, 0], rel2[:, 1])
        n_bins = 180
        idx = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
        ranges = np.full(n_bins, np.inf, np.float32)
        np.minimum.at(ranges, idx, rr.astype(np.float32))
        sl = LaserScan()
        sl.header.stamp = stamp(t)
        sl.header.frame_id = "base_footprint"
        sl.angle_min, sl.angle_increment = float(-np.pi), float(2 * np.pi / n_bins)
        sl.angle_max = float(-np.pi + (n_bins - 1) * sl.angle_increment)
        sl.scan_time, sl.range_min, sl.range_max = 0.1, 0.05, 30.0
        sl.ranges = ranges.tolist()
        pub_scan_l1.publish(sl)

    # cameras right after a render
    if k % args.cam_every == 0:
        rgb = front.data.output["rgb"][0, :, :, :3].contiguous().cpu().numpy().astype(np.uint8)
        dep = dcam.data.output["distance_to_image_plane"][0, :, :, 0].cpu().numpy().astype(np.float32)
        dep = np.where(np.isfinite(dep) & (dep < 19.9), dep, np.nan).astype(np.float32)
        dep_mm = np.nan_to_num(dep * 1000.0, nan=0.0).clip(0, 65535).astype(np.uint16)
        for img, enc, step, pub in ((rgb, "rgb8", CAM_W * 3, pub_rgb), (dep_mm, "16UC1", CAM_W * 2, pub_depth)):
            m = Image()
            m.header.stamp = stamp(t)
            m.header.frame_id = "camera_optical_frame"
            m.height, m.width, m.encoding, m.is_bigendian, m.step = CAM_H, CAM_W, enc, 0, step
            m.data = img.tobytes()
            pub.publish(m)
        pub_info.publish(camera_info(t, "camera_optical_frame"))
        pub_dinfo.publish(camera_info(t, "camera_optical_frame"))
        stats["rgb"] += 1
        if writer is not None:
            dv = (cm.turbo(np.clip(np.nan_to_num(dep, nan=6.0) / 6.0, 0, 1))[:, :, :3] * 255).astype(np.uint8)
            fc = follow.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)
            writer.append_data(np.concatenate([rgb, dv, fc], axis=1))

    if k % 250 == 0 or (k < 600 and k % 50 == 0):
        wall = time.monotonic() - t_wall0
        g = robot.data.projected_gravity_b[0]
        tilt = float(torch.rad2deg(torch.arccos(torch.clamp(-g[2], -1, 1))))
        print(f"[BRIDGE] t={t:6.1f}s base_z={float(pw[2]):.3f} tilt={tilt:.1f}deg")
        print(f"[BRIDGE] t={t:6.1f}s rtf={t / wall:.2f} odom=({p_o[0]:.2f},{p_o[1]:.2f}) cmd=({vx:.2f},{vy:.2f},{wz:.2f}) "
              f"published rgb/depth={stats['rgb']} scan={stats['scan']} odom={stats['odom']}")
    if args.duration and t >= args.duration:
        break
    if stop_req["stop"]:
        print(f"[BRIDGE] t={t:.1f}s shutdown requested")
        break
    if not args.no_realtime:
        rest = dt - (time.monotonic() - t_step)
        if rest > 0:
            time.sleep(rest)

if writer is not None:
    writer.close()
    if os.environ.get("HOST_UID"):
        os.chown(os.path.join("/workspace/autonav", args.record), int(os.environ["HOST_UID"]), int(os.environ["HOST_GID"]))
print(f"[BRIDGE] done: sim {k * dt:.1f}s in {time.monotonic() - t_wall0:.1f}s wall, recoveries={n_recover}, rescues={n_rescue}")
node.destroy_node()
rclpy.shutdown()
env.close()
simulation_app.close()
