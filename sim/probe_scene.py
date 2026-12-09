"""Probe a SAGE-3D USDA scene: collision prim stats, floor height via raycasts, and one 3DGS render."""
import argparse, json, os, sys
parser = argparse.ArgumentParser()
parser.add_argument("--scene", default="840873")
parser.add_argument("--igs", default="0016_840873")
args = parser.parse_args()
import functools, builtins
print = functools.partial(builtins.print, flush=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 1280, "height": 720})
import numpy as np
from PIL import Image
import omni.usd
from pxr import Usd, UsdPhysics, UsdGeom, Gf
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera
import isaacsim.core.utils.numpy.rotations as rot_utils
from omni.physx import get_physx_scene_query_interface

root = "/workspace/autonav"
usda = f"{root}/data/scenes_usda/{args.scene}.usda"
omni.usd.get_context().open_stage(usda)
for _ in range(50): app.update()
stage = omni.usd.get_context().get_stage()
world = World(stage_units_in_meters=1.0)
# stats
n_col = n_mesh = 0; types = {}
for p in Usd.PrimRange(stage.GetPrimAtPath("/World/scene_collision"), Usd.TraverseInstanceProxies()):
    t = p.GetTypeName(); types[t] = types.get(t, 0) + 1
    if p.HasAPI(UsdPhysics.CollisionAPI): n_col += 1
print("COLLISION prim types:", dict(sorted(types.items(), key=lambda x: -x[1])[:8]), "with CollisionAPI:", n_col)
for path in ["/World/gauss", "/World/scene_collision"]:
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], useExtentsHint=False).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    print("BBOX", path, bb.GetMin(), bb.GetMax())
gauss_children = [str(c.GetPath()) + ":" + c.GetTypeName() for c in Usd.PrimRange(stage.GetPrimAtPath("/World/gauss"))][:12]
print("GAUSS prims:", gauss_children)
world.reset()
for _ in range(10): world.step(render=True)
# occupancy -> free cells
igs = f"{root}/data/InteriorGS/{args.igs}"
meta = json.load(open(f"{igs}/occupancy.json"))
occ = np.array(Image.open(f"{igs}/occupancy.png"))
s = meta["scale"]; mn = meta["min"]; mx = meta["max"]
free = np.argwhere(occ == 255)
rng = np.random.default_rng(0)
sq = get_physx_scene_query_interface()
print("OCC shape", occ.shape, "free frac", (occ == 255).mean())
for conv in ["rowTopMaxY", "rowTopMinY"]:
    hits = []
    for r, c in free[rng.choice(len(free), 20, replace=False)]:
        x = mn[0] + (c + 0.5) * s
        y = (mx[1] - (r + 0.5) * s) if conv == "rowTopMaxY" else (mn[1] + (r + 0.5) * s)
        h = sq.raycast_closest(carb_origin := (float(x), float(y), 3.0), (0.0, 0.0, -1.0), 10.0)
        hits.append((round(x, 2), round(y, 2), round(3.0 - h["distance"], 3) if h["hit"] else None))
    print("RAYCAST", conv, hits)
# render one view of gauss from room center at 1.2 m height
cx, cy = meta["center"][0], meta["center"][1]
cam = Camera(prim_path="/World/probe_cam", position=np.array([cx, cy, 1.2]), resolution=(1280, 720),
             orientation=rot_utils.euler_angles_to_quats(np.array([0, 10, 0]), degrees=True))
cam.initialize(); cam.add_distance_to_image_plane_to_frame()
for _ in range(80): world.step(render=True)
os.makedirs(f"{root}/outputs/probe", exist_ok=True)
for yaw in [0, 90, 180, 270]:
    cam.set_world_pose(np.array([cx, cy, 1.2]), rot_utils.euler_angles_to_quats(np.array([0, 10, yaw]), degrees=True))
    for _ in range(30): world.step(render=True)
    rgba = cam.get_rgba(); d = cam.get_current_frame().get("distance_to_image_plane")
    Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(f"{root}/outputs/probe/{args.scene}_yaw{yaw}.png")
    print("RENDER yaw", yaw, "rgb mean", rgba[:, :, :3].mean(), "depth finite", None if d is None else float(np.isfinite(d).mean()), "depth median", None if d is None else float(np.nanmedian(np.where(np.isfinite(d), d, np.nan))))
app.close()
