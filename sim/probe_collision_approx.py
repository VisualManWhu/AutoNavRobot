"""Which collision approximation do the scene's meshes use, and which collision prims cover a given point?
    sim/run_in_isaaclab.sh sim/probe_collision_approx.py 840873 -1.96 -0.75"""
import sys, functools, builtins
print = functools.partial(builtins.print, flush=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from collections import Counter
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics
sys.path.insert(0, "/workspace/autonav/sim")
from interiorgs_utils import scene_paths
sid, qx, qy = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
omni.usd.get_context().open_stage(scene_paths(sid)["usda"])
for _ in range(20):
    app.update()
stage = omni.usd.get_context().get_stage()
bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
appr = Counter()
hits = []
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/scene_collision"), Usd.TraverseInstanceProxies()):
    if prim.GetTypeName() != "Mesh":
        continue
    a = prim.GetAttribute("physics:approximation")
    av = a.Get() if a and a.HasAuthoredValue() else "none(=triangle mesh if static)"
    col = prim.HasAPI(UsdPhysics.CollisionAPI)
    appr[(str(av), col)] += 1
    b = bc.ComputeWorldBound(prim).ComputeAlignedRange()
    lo, hi = b.GetMin(), b.GetMax()
    if lo[0] <= qx <= hi[0] and lo[1] <= qy <= hi[1] and lo[2] < 0.5:
        hits.append((str(prim.GetPath()), str(av), col, [round(v, 2) for v in lo], [round(v, 2) for v in hi]))
print("APPROX", dict(appr))
print("PRIMS COVERING", qx, qy, ":", len(hits))
for h in hits[:30]:
    print("  ", h)
app.close()
