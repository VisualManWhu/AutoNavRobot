"""Find occupancy-map -> world mapping (by raycasting free cells) and check gauss/collision alignment visually."""
import argparse, json, os, functools, builtins
parser = argparse.ArgumentParser(); parser.add_argument("--scene", default="840873"); parser.add_argument("--igs", default="0016_840873")
args = parser.parse_args(); print = functools.partial(builtins.print, flush=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
from PIL import Image
import omni.usd
from pxr import UsdGeom
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera
import isaacsim.core.utils.numpy.rotations as rot_utils
from omni.physx import get_physx_scene_query_interface
root = "/workspace/autonav"
omni.usd.get_context().open_stage(f"{root}/data/scenes_usda/{args.scene}.usda")
for _ in range(50): app.update()
stage = omni.usd.get_context().get_stage()
world = World(stage_units_in_meters=1.0); world.reset()
for _ in range(5): world.step(render=False)
igs = f"{root}/data/InteriorGS/{args.igs}"
meta = json.load(open(f"{igs}/occupancy.json")); occ = np.array(Image.open(f"{igs}/occupancy.png"))
s, mn, mx = meta["scale"], meta["min"], meta["max"]
sq = get_physx_scene_query_interface()
free = np.argwhere(occ == 255); occd = np.argwhere(occ == 0)
rng = np.random.default_rng(1)
def to_xy(r, c, mode):
    x = mn[0] + (c + 0.5) * s
    y = mx[1] - (r + 0.5) * s if mode[0] == "T" else mn[1] + (r + 0.5) * s
    if mode[1] == "F": x, y = -x, -y
    return x, y
def floor_ok(x, y):
    h = sq.raycast_closest((float(x), float(y), 1.2), (0.0, 0.0, -1.0), 3.0)
    return h["hit"] and abs(1.2 - h["distance"]) < 0.05
for mode in ["TN", "BN", "TF", "BF"]:
    fs = [floor_ok(*to_xy(r, c, mode)) for r, c in free[rng.choice(len(free), 300, replace=False)]]
    os_ = [floor_ok(*to_xy(r, c, mode)) for r, c in occd[rng.choice(len(occd), 300, replace=False)]]
    print(f"MAPPING {mode}: free->clear floor {np.mean(fs):.2f}  occupied->clear floor {np.mean(os_):.2f}")
cam = Camera(prim_path="/World/probe_cam", resolution=(960, 540)); cam.initialize()
os.makedirs(f"{root}/outputs/probe", exist_ok=True)
col = UsdGeom.Imageable(stage.GetPrimAtPath("/World/scene_collision")); gs = UsdGeom.Imageable(stage.GetPrimAtPath("/World/gauss"))
pose = (np.array([meta["center"][0] - 2.0, meta["center"][1], 1.4]), rot_utils.euler_angles_to_quats(np.array([0, 15, 0]), degrees=True))
for name, vis_col in [("gauss", False), ("collision", True)]:
    if vis_col: col.MakeVisible(); gs.MakeInvisible()
    cam.set_world_pose(*pose)
    for _ in range(40): world.step(render=True)
    Image.fromarray(cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{root}/outputs/probe/{args.scene}_align_{name}.png")
print("ALIGN_DONE")
app.close()
