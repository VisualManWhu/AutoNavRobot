"""M0 demo: Unitree Go2 walking inside an InteriorGS (SAGE-3D) 3DGS scene in Isaac Sim 5.1 / Isaac Lab 2.3.

- Scene: SAGE-3D USDA (3DGS USDZ volume + convex collision meshes), imported as a USD terrain.
- Robot: Unitree Go2, Isaac Lab pretrained velocity policy (rsl_rl): rough (default, height scan on the scene
  mesh) or flat.
- Sensors on the head: RTX RGB camera (renders the 3DGS) + ray-cast depth camera on the merged collision mesh
  (the 3DGS volume does not write the RTX depth AOV) + a chase camera for the video.
- Spawn: free floor cell with the largest clearance / longest free ray in the InteriorGS occupancy map.
- Commands: reactive exploration (walk forward; when the depth camera sees an obstacle < 0.8 m, turn toward
  the more open side), then a final "bump test" that walks straight ahead with no stop to check collisions.

Run:  sim/run_in_isaaclab.sh sim/go2_interiorgs_demo.py --scene 840873
"""
import argparse
import functools
import builtins
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--scene", default="840873")
parser.add_argument("--policy", choices=["indoor", "indoor_rough", "rough", "flat"], default="indoor",
                    help="indoor = our fine-tuned flat policy (sim/train_go2_indoor.py); rough (height scan on the scene mesh) / flat = Isaac Lab pretrained")
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--out", default=None)
parser.add_argument("--seconds", type=float, default=30.0)
parser.add_argument("--cmd_test", action="store_true", help="debug: fixed list of (vx, wz) commands, 3 s each")
parser.add_argument("--spawn", default=None, help="x,y,yaw_deg in the scene world frame (default: auto)")
parser.add_argument("--cmd_seq", default=None,
                    help="debug: 'vx,wz,seconds;...' fixed command sequence (overrides cmd_test)")
parser.add_argument("--stand_s", type=float, default=3.0, help="cmd_test: duration of the initial standing phase")
parser.add_argument("--scan_start", type=float, default=0.6, help="height-scan ray start above the base (m)")
parser.add_argument("--plane", action="store_true", help="debug: flat ground plane instead of the scene (height reference)")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
print = functools.partial(builtins.print, flush=True)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _die(exc_type, exc, tb):  # Kit keeps running after an uncaught exception; exit hard instead of hanging
    import traceback
    traceback.print_exception(exc_type, exc, tb)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)


sys.excepthook = _die

import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image
import matplotlib

matplotlib.use("Agg")
from matplotlib import cm

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import CameraCfg, RayCasterCameraCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg_PLAY
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg_PLAY
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
    UnitreeGo2RoughPPORunnerCfg,
)
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, "/workspace/autonav/sim")
from interiorgs_utils import scene_paths, pick_spawn, load_occupancy, free_space_clearance, occ_pixel_to_world

paths = scene_paths(args.scene)
out_dir = args.out or f"/workspace/autonav/outputs/go2_interiorgs_{args.scene}"
import shutil
shutil.rmtree(f"{out_dir}/frames", ignore_errors=True)
os.makedirs(f"{out_dir}/frames", exist_ok=True)

# ---------------- spawn ----------------
sx, sy, syaw, sclr, sfree = pick_spawn(args.scene)
if args.spawn:
    sx, sy, _yd = (float(v) for v in args.spawn.split(","))
    syaw = float(np.radians(_yd))
print(f"[DEMO] spawn candidate x={sx:.2f} y={sy:.2f} yaw={np.degrees(syaw):.0f}deg clearance={sclr:.2f}m free_ahead={sfree:.2f}m")

# ---------------- env cfg ----------------
args.checkpoint = args.checkpoint or f"/workspace/autonav/data/checkpoints/go2_{args.policy}/checkpoint.pt"
cfg = UnitreeGo2RoughEnvCfg_PLAY() if "rough" in args.policy else UnitreeGo2FlatEnvCfg_PLAY()  # indoor = flat cfg
cfg.curriculum.terrain_levels = None
cfg.scene.num_envs = 1
cfg.scene.env_spacing = 0.0
cfg.episode_length_s = 1e4
if not args.plane:
    cfg.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="usd", usd_path=paths["usda"])
else:
    cfg.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
if "rough" in args.policy and not args.plane:  # the policy's height scan rays hit the merged collision mesh
    cfg.scene.height_scanner.mesh_prim_paths = ["/World/depth_mesh"]
    # rays normally start 20 m above the base; indoors that hits the ceiling, so start them 0.6 m above the base
    # (the observation is base_z - hit_z - 0.5, independent of where the rays start)
    cfg.scene.height_scanner.offset.pos = (0.0, 0.0, args.scan_start)
cfg.scene.depth_mesh = AssetBaseCfg(
    prim_path="/World/depth_mesh", spawn=sim_utils.UsdFileCfg(usd_path=paths["depth_mesh"], visible=False)
)
cfg.scene.robot.init_state.pos = (sx, sy, 0.42)
# PhysX puts a standing articulation to sleep and new joint targets do not wake it (the robot "freezes" when a
# command changes while it stands still); disable sleeping for the robot.
cfg.scene.robot.spawn.articulation_props.sleep_threshold = 0.0
cfg.scene.robot.spawn.articulation_props.stabilization_threshold = 0.0
q = quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(syaw))
cfg.scene.robot.init_state.rot = tuple(float(v) for v in q)
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
cfg.commands.base_velocity.heading_command = False
cfg.commands.base_velocity.rel_standing_envs = 0.0
cfg.commands.base_velocity.debug_vis = False
cfg.terminations.base_contact = None  # we log contacts ourselves instead of resetting
# head sensors (Go2 head ~0.28 m ahead of base origin)
HEAD = (0.30, 0.0, 0.07)
cfg.scene.front_cam = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
    update_period=0.0,
    width=640,
    height=480,
    data_types=["rgb", "distance_to_image_plane"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
    offset=CameraCfg.OffsetCfg(pos=HEAD, rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
)
cfg.scene.depth_cam = RayCasterCameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    mesh_prim_paths=["/World/depth_mesh"],
    update_period=0.0,
    offset=RayCasterCameraCfg.OffsetCfg(pos=HEAD, rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
    data_types=["distance_to_image_plane"],
    max_distance=20.0,
    pattern_cfg=patterns.PinholeCameraPatternCfg(focal_length=12.0, horizontal_aperture=20.955, width=320, height=240),
)
# follow camera: world-fixed prim, re-posed every step behind the robot (no body roll/pitch in the video)
cfg.scene.chase_cam = CameraCfg(
    prim_path="/World/follow_cam",
    update_period=0.0,
    width=640,
    height=480,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
    offset=CameraCfg.OffsetCfg(pos=(sx + 1.3, sy, 1.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
)
cfg.sim.render_interval = cfg.decimation

env = ManagerBasedRLEnv(cfg=cfg)
agent_cfg = UnitreeGo2RoughPPORunnerCfg() if "rough" in args.policy else UnitreeGo2FlatPPORunnerCfg()
wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(wenv, agent_cfg.to_dict(), log_dir=None, device=env.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.device)
print(f"[DEMO] policy loaded from {args.checkpoint}; step_dt={env.step_dt}")

robot = env.scene["robot"]
front = env.scene["front_cam"]
dcam = env.scene["depth_cam"]
chase = env.scene["chase_cam"]
contact = env.scene["contact_forces"]
cmd_term = env.command_manager.get_term("base_velocity")
from omni.physx import get_physx_scene_query_interface
sq = get_physx_scene_query_interface()
body_names = contact.body_names
base_idx = body_names.index("base")
foot_ids = [i for i, n in enumerate(body_names) if n.endswith("_foot")]
other_ids = [i for i in range(len(body_names)) if i not in foot_ids]


def set_cmd(vx, wz):
    cmd_term.vel_command_b[:, 0] = vx
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = wz


def depth_colormap(d, vmax=6.0):
    d = np.nan_to_num(d, nan=vmax, posinf=vmax)
    rgb = (cm.turbo(np.clip(d / vmax, 0, 1))[:, :, :3] * 255).astype(np.uint8)
    return rgb


FX = 12.0 / 20.955 * 320  # pinhole focal length in pixels of the 320x240 ray-cast depth camera
CX, CY = 160.0, 120.0
_v, _u = np.mgrid[0:240, 0:320].astype(np.float32) + 0.5


def front_clearance(d, cam_pos_w, cam_quat_w, base_pos_w, heading):
    """Distance ahead (along the robot heading) to the nearest depth point that is 8-60 cm above the floor
    and within +-0.3 m laterally of the robot. Points are transformed to world with the camera pose."""
    d = np.nan_to_num(d, nan=20.0, posinf=20.0)
    pts_c = np.stack([d, -(_u - CX) / FX * d, -(_v - CY) / FX * d], axis=-1).reshape(-1, 3)  # x fwd, y left, z up
    pts_w = quat_apply(cam_quat_w.repeat(pts_c.shape[0], 1), torch.from_numpy(pts_c).to(cam_quat_w.device)) + cam_pos_w
    rel = (pts_w - base_pos_w).cpu().numpy()
    c, s = np.cos(heading), np.sin(heading)
    fwd = rel[:, 0] * c + rel[:, 1] * s
    lat = -rel[:, 0] * s + rel[:, 1] * c
    z = pts_w[:, 2].cpu().numpy()
    m = (np.abs(lat) < 0.3) & (z > 0.08) & (z < 0.6) & (fwd > 0) & (d.reshape(-1) < 19.0)
    return float(fwd[m].min()) if m.any() else 20.0


# ---------------- command plan ----------------
# Phase 1 (settle), phase 2 (reactive exploration: walk forward, when the depth camera sees an obstacle closer than
# 0.8 m stop and turn toward the more open side until >1.5 m is free), phase 3 (bump test: walk straight into the
# nearest obstacle with no safety stop, to check that collisions hold).
dt = env.step_dt
T_SETTLE, T_EXPLORE, T_BUMP = 2.0, max(5.0, args.seconds - 6.0), 4.0
total_steps = int((T_SETTLE + T_EXPLORE + T_BUMP) / dt)
turn_dir = 0.0
turn_start_step, turn_start_yaw, backup_until = 0, 0.0, -1


def depth_side_open(d):
    d = np.nan_to_num(d, nan=20.0, posinf=20.0)
    h, w = d.shape
    mid = d[int(h * 0.3):int(h * 0.6)]
    return float(np.median(mid[:, : w // 3])), float(np.median(mid[:, 2 * w // 3:]))


writer = imageio.get_writer(f"{out_dir}/go2_{args.scene}.mp4", fps=int(round(1.0 / (2 * dt))), codec="libx264", quality=7)
log = []
peak_mem = 0
obs = wenv.get_observations()
t0 = time.time()
saved = 0
rtx_depth_stats = None
phase = "settle"
for k in range(total_steps):
    tk = k * dt
    d_rc = dcam.data.output["distance_to_image_plane"][0, :, :, 0].cpu().numpy() if k > 0 else None
    clr = (front_clearance(d_rc, dcam.data.pos_w[0], dcam.data.quat_w_world[0], robot.data.root_pos_w[0],
                           float(robot.data.heading_w[0])) if d_rc is not None else 20.0)
    stopped = False
    if args.cmd_seq:
        seq = [tuple(float(v) for v in s.split(",")) for s in args.cmd_seq.split(";")]
        phase, safe = "cmd_seq", True
        acc, (vx, wz) = 0.0, (0.0, 0.0)
        for svx, swz, sdur in seq:
            if tk < acc + sdur:
                vx, wz = svx, swz
                break
            acc += sdur
    elif args.cmd_test:
        tests = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.8), (0.3, 0.8), (-0.2, 0.8), (0.5, 0.5), (0.0, -0.8), (0.2, -0.8), (0.5, 0.0)]
        phase, safe = "cmd_test", True
        tt = tk - args.stand_s + 3.0 if tk >= args.stand_s else 0.0  # first (standing) entry lasts stand_s
        vx, wz = tests[min(int(tt // 3.0), len(tests) - 1)]
    elif tk < T_SETTLE:
        phase, vx, wz, safe = "settle", 0.0, 0.0, True
    elif tk < T_SETTLE + T_EXPLORE:
        phase, safe = "explore", True
        yaw_now = float(robot.data.heading_w[0])
        if turn_dir == 0.0 and clr < 0.8 and d_rc is not None:
            left, right = depth_side_open(d_rc)
            turn_dir = 1.0 if left >= right else -1.0
            turn_start_step, turn_start_yaw = k, yaw_now
        if turn_dir != 0.0 and clr > 1.1:
            turn_dir = 0.0
        # stuck recovery: turning for 3 s with < 30 deg of yaw change -> back up for 1.5 s, then flip direction
        if turn_dir != 0.0 and k - turn_start_step > int(3.0 / dt):
            dyaw = abs(np.arctan2(np.sin(yaw_now - turn_start_yaw), np.cos(yaw_now - turn_start_yaw)))
            if dyaw < np.radians(30):
                backup_until = k + int(1.5 / dt)
                turn_dir = -turn_dir
            turn_start_step, turn_start_yaw = k, yaw_now
        # NB: the flat policy stands still for pure yaw commands (its stepping reward is gated on |v_xy| > 0.1),
        # so with it we turn while backing up slowly; the rough policy turns in place fine
        turn_cmd = (0.0, 0.9 * turn_dir) if args.policy != "flat" else (-0.2, 0.9 * turn_dir)
        vx, wz = turn_cmd if turn_dir != 0.0 else (0.5, 0.0)
        if k < backup_until:
            phase, vx, wz = "explore_backup", -0.3, 0.0
        stopped = turn_dir != 0.0
    else:
        phase, vx, wz, safe = "bump", 0.4, 0.0, False
    set_cmd(vx, wz)
    # re-pose the follow camera: 1.4 m behind along the heading, 1.0 m above the base, looking ahead
    bp = robot.data.root_pos_w[0]
    hq = robot.data.heading_w[0]
    fwd = torch.stack([torch.cos(hq), torch.sin(hq), torch.zeros_like(hq)])
    follow_heading = fwd if k == 0 else 0.9 * follow_heading + 0.1 * fwd
    # shorten the boom if a wall is between the robot and the desired camera position
    boom = (-1.3 * follow_heading + torch.tensor([0.0, 0.0, 0.8], device=bp.device)).cpu().numpy()
    org = bp.cpu().numpy() + np.array([0.0, 0.0, 0.35])
    L = float(np.linalg.norm(boom)); hit = sq.raycast_closest(tuple(org.tolist()), tuple((boom / L).tolist()), L + 0.2)
    scale = min(1.0, max(0.25, (hit["distance"] - 0.2) / L)) if hit["hit"] else 1.0
    eye = torch.tensor(org + boom * scale, device=bp.device, dtype=torch.float32)
    target = bp + 0.8 * follow_heading - torch.tensor([0.0, 0.0, 0.1], device=bp.device)
    chase.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
    with torch.inference_mode():
        actions = policy(obs)
        obs, _, dones, _ = wenv.step(actions)
    pos = robot.data.root_pos_w[0].cpu().numpy()
    up = robot.data.projected_gravity_b[0].cpu().numpy()
    vel = robot.data.root_lin_vel_b[0].cpu().numpy()
    wz_meas = float(robot.data.root_ang_vel_b[0, 2])
    obs_cmd = None
    f = contact.data.net_forces_w[0].norm(dim=-1).cpu().numpy()
    log.append(dict(t=round(k * dt, 3), phase=phase, pos=pos.round(3).tolist(), vx_cmd=vx, wz_cmd=wz, vx=float(vel[0]),
                    tilt=float(np.degrees(np.arccos(np.clip(-up[2], -1, 1)))), clearance=round(clr, 3),
                    roll=float(np.degrees(np.arctan2(up[1], -up[2]))), pitch=float(np.degrees(np.arctan2(-up[0], -up[2]))),
                    yaw=float(np.degrees(float(robot.data.heading_w[0]))), wz=wz_meas,
                    stopped=stopped, base_contact=float(f[base_idx]), nonfoot_contact=float(f[other_ids].max()),
                    safe=safe))
    if k % 2 == 1:
        rgb = front.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)
        ch = chase.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)
        dvis = depth_colormap(d_rc if d_rc is not None else np.full((240, 320), 20.0))
        dvis = np.array(Image.fromarray(dvis).resize((640, 480), Image.NEAREST))
        frame = np.concatenate([rgb, dvis, ch], axis=1)
        writer.append_data(frame)
        if k % 300 == 101 or k == total_steps - 1:
            Image.fromarray(rgb).save(f"{out_dir}/frames/rgb_{k:04d}.png")
            Image.fromarray(ch).save(f"{out_dir}/frames/chase_{k:04d}.png")
            Image.fromarray(dvis).save(f"{out_dir}/frames/depth_vis_{k:04d}.png")
            if d_rc is not None:
                np.save(f"{out_dir}/frames/depth_m_{k:04d}.npy", d_rc.astype(np.float32))
            d_rtx = front.data.output["distance_to_image_plane"][0, :, :, 0].cpu().numpy()
            rtx_depth_stats = dict(finite_frac=float(np.isfinite(d_rtx).mean()),
                                   median=float(np.nanmedian(np.where(np.isfinite(d_rtx), d_rtx, np.nan))) if np.isfinite(d_rtx).any() else None)
            saved += 1
    if k % 100 == 0 or (args.cmd_test and k % 25 == 0):
        peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1e9)
        L = log[-1]
        print(f"[DEMO] t={L['t']:5.1f}s pos=({L['pos'][0]:.2f},{L['pos'][1]:.2f},{L['pos'][2]:.2f}) cmd=({L['vx_cmd']:.1f},{L['wz_cmd']:.1f}) "
              f"vx={L['vx']:.2f} wz={wz_meas:.2f} yaw={np.degrees(float(robot.data.heading_w[0])):.0f} obs_cmd={obs_cmd} tilt={L['tilt']:.1f} clear={L['clearance']:.2f} stop={L['stopped']} nonfoot_contact={L['nonfoot_contact']:.0f}N")
writer.close()
wall = time.time() - t0

# ---------------- summary ----------------
P = np.array([l["pos"] for l in log])
z = P[:, 2]
bump = [l for l in log if l["phase"] == "bump"]
backups = sum(1 for a, b in zip(log, log[1:]) if b["phase"] == "explore_backup" and a["phase"] != "explore_backup")
summary = dict(
    scene=args.scene,
    spawn=dict(x=sx, y=sy, yaw_deg=float(np.degrees(syaw)), clearance_m=sclr),
    steps=len(log), sim_seconds=len(log) * dt, wall_seconds=wall,
    distance_travelled_m=float(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()),
    base_height_min=float(z.min()), base_height_max=float(z.max()), base_height_final=float(z[-1]),
    max_tilt_deg=float(max(l["tilt"] for l in log)),
    fell=bool(z.min() < 0.08 or max(l["tilt"] for l in log) > 45),  # this policy walks with the base at ~0.14 m
    turning_steps_due_to_obstacles=int(sum(l["stopped"] for l in log)),
    stuck_recoveries=int(backups),
    max_nonfoot_contact_N=float(max(l["nonfoot_contact"] for l in log)),
    bump_test=dict(
        start_pos=bump[0]["pos"] if bump else None, end_pos=bump[-1]["pos"] if bump else None,
        start_clearance=bump[0]["clearance"] if bump else None, min_clearance=min(l["clearance"] for l in bump) if bump else None,
        progress_m=float(np.linalg.norm(np.array(bump[-1]["pos"][:2]) - np.array(bump[0]["pos"][:2]))) if bump else None,
        max_nonfoot_contact_N=float(max(l["nonfoot_contact"] for l in bump)) if bump else None,
    ),
    rtx_depth_on_3dgs=rtx_depth_stats,
    torch_peak_mem_gb=peak_mem,
    video=f"{out_dir}/go2_{args.scene}.mp4",
)
json.dump(log, open(f"{out_dir}/trajectory_log.json", "w"))
json.dump(summary, open(f"{out_dir}/summary.json", "w"), indent=2)
print("[DEMO] SUMMARY " + json.dumps(summary))
if os.environ.get("HOST_UID"):  # files are written as root inside the container; hand them back to the host user
    uid, gid = int(os.environ["HOST_UID"]), int(os.environ.get("HOST_GID", os.environ["HOST_UID"]))
    for dp, dns, fns in os.walk(out_dir):
        for n in [dp] + [os.path.join(dp, f) for f in fns]:
            os.chown(n, uid, gid)
env.close()
simulation_app.close()
