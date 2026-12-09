# Isaac Sim 5.1 headless smoke test: build a tiny scene, render one camera frame, save PNG.
import sys, time
t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 1280, "height": 720})
import numpy as np
from PIL import Image
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.sensors.camera import Camera
import isaacsim.core.utils.numpy.rotations as rot_utils
from pxr import UsdLux
import omni.usd

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
world.scene.add(DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([0, 0, 0.5]),
                              scale=np.array([0.5, 0.5, 0.5]), color=np.array([0.9, 0.2, 0.1])))
stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(1000)
cam = Camera(prim_path="/World/cam", position=np.array([3.0, 3.0, 2.0]), frequency=20, resolution=(1280, 720),
             orientation=rot_utils.euler_angles_to_quats(np.array([0, 22, -135]), degrees=True))
world.reset()
cam.initialize()
for _ in range(60):
    world.step(render=True)
rgba = cam.get_rgba()
out = sys.argv[1] if len(sys.argv) > 1 else "/outputs/smoke_render.png"
Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(out)
print(f"SMOKE_OK shape={rgba.shape} mean={rgba[:, :, :3].mean():.1f} saved={out} elapsed={time.time()-t0:.1f}s", flush=True)
app.close()
