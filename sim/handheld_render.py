"""Render a hand-held RGB-D keyframe sequence in an InteriorGS scene (no robot), same output format as the dog's
keyframe recorder: <out>/kf/NNNNN.jpg, NNNNN_depth.png (16UC1 mm, 0 = invalid), index.jsonl {name, t, T (camera
optical -> world), K}.

RGB: RTX camera on the 3DGS volume (as the bridge's front camera); depth: RayCasterCamera on the scene collision mesh
(data/scenes_usda/<id>_depthmesh.usda), same pinhole as the dog camera (640 x 480, 90 deg HFOV) so that only the
viewpoint differs. Poses from autonav/objects/handheld_traj.py (traj.json: eye / target per keyframe).

    scripts/objects/isaac_worktree.sh sim/handheld_render.py --scene 840873 --traj outputs/objects/handheld/0016/traj.json \
        --out outputs/objects/handheld/0016 [--limit 20] [--settle 4]
"""
import argparse
import builtins
import functools
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--scene", required=True)
parser.add_argument("--traj", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--settle", type=int, default=4, help="render steps per keyframe (3DGS / RTX accumulation)")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
print = functools.partial(builtins.print, flush=True)
app = AppLauncher(args).app


def _die(exc_type, exc, tb):
    import traceback

    traceback.print_exception(exc_type, exc, tb)
    os._exit(1)


sys.excepthook = _die

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg, RayCasterCameraCfg  # noqa: E402
from isaaclab.sensors.ray_caster import patterns  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

sys.path.insert(0, "/workspace/autonav/sim")
from interiorgs_utils import scene_paths  # noqa: E402

paths = scene_paths(args.scene)
_exact = paths["usda"].replace(".usda", "_exactcol.usda")
if os.path.exists(_exact):
    paths["usda"] = _exact
W, H, HFOV = 640, 480, 90.0
H_AP = 20.955
FOCAL = H_AP / (2 * np.tan(np.radians(HFOV / 2)))
FX = W / 2 / np.tan(np.radians(HFOV / 2))
K = [[FX, 0.0, W / 2], [0.0, FX, H / 2], [0.0, 0.0, 1.0]]


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="usd", usd_path=paths["usda"])
    depth_mesh = AssetBaseCfg(prim_path="/World/depth_mesh", spawn=sim_utils.UsdFileCfg(usd_path=paths["depth_mesh"], visible=False))
    rig = AssetBaseCfg(prim_path="/World/rig", spawn=sim_utils.CuboidCfg(size=(0.01, 0.01, 0.01), visible=False))
    cam = CameraCfg(prim_path="/World/rig/cam", update_period=0.0, width=W, height=H, data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=H_AP, clipping_range=(0.05, 30.0)),
                    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"))
    dcam = RayCasterCameraCfg(prim_path="/World/rig", mesh_prim_paths=["/World/depth_mesh"], update_period=0.0,
                              offset=RayCasterCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
                              data_types=["distance_to_image_plane"], max_distance=20.0,
                              pattern_cfg=patterns.PinholeCameraPatternCfg(focal_length=FOCAL, horizontal_aperture=H_AP, width=W, height=H))


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.02, render_interval=1))
scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=0.0))
sim.reset()
cam, dcam = scene["cam"], scene["dcam"]
traj = json.load(open(os.path.join("/workspace/autonav", args.traj)))["keyframes"]
if args.limit:
    traj = traj[:: max(1, len(traj) // args.limit)][: args.limit]
out = os.path.join("/workspace/autonav", args.out, "kf")
os.makedirs(out, exist_ok=True)
idx = open(os.path.join(out, "index.jsonl"), "w")
dev = sim.device
for _ in range(20):  # warm up the renderer
    sim.step(render=True)
for n, p in enumerate(traj):
    eye = torch.tensor([p["eye"]], device=dev, dtype=torch.float32)
    tg = torch.tensor([p["target"]], device=dev, dtype=torch.float32)
    cam.set_world_poses_from_view(eye, tg)
    dcam.set_world_poses_from_view(eye, tg)
    for _ in range(args.settle):
        sim.step(render=True)
    scene.update(sim.get_physics_dt())
    rgb = cam.data.output["rgb"][0, :, :, :3].contiguous().cpu().numpy().astype(np.uint8)
    dep = dcam.data.output["distance_to_image_plane"][0, :, :, 0].cpu().numpy().astype(np.float32)
    dep = np.where(np.isfinite(dep) & (dep < 19.9), dep, 0.0)
    dep_mm = (dep * 1000.0).clip(0, 65535).astype(np.uint16)
    name = f"{n:05d}"
    cv2.imwrite(os.path.join(out, name + ".jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(out, name + "_depth.png"), dep_mm)
    # camera optical frame (x right, y down, z forward) -> world, from the look-at pose (world up = +z, no roll), as
    # set_world_poses_from_view places both cameras (the sensors' own pose buffers are not filled for a rig without
    # physics); checked: back-projected depth lands within ~1 cm of the dog run's fused surface
    e_, t_ = np.array(p["eye"]), np.array(p["target"])
    z = (t_ - e_) / np.linalg.norm(t_ - e_)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([x, np.cross(z, x), z], 1), e_
    idx.write(json.dumps(dict(name=name, t=p["t"], T=np.round(T, 5).tolist(), K=K)) + "\n")
    if n % 50 == 0:
        print(f"[HANDHELD] {n}/{len(traj)} eye={np.round(p['eye'], 2).tolist()} valid depth {np.mean(dep > 0):.2f}")
idx.close()
if os.environ.get("HOST_UID"):
    uid, gid = int(os.environ["HOST_UID"]), int(os.environ.get("HOST_GID", os.environ["HOST_UID"]))
    for root, ds, fs in os.walk(os.path.join("/workspace/autonav", args.out)):
        for x in ds + fs:
            os.chown(os.path.join(root, x), uid, gid)
        os.chown(root, uid, gid)
print("[HANDHELD] done", len(traj))
os._exit(0)  # app.close() hung after the smoke test (container stayed up)
