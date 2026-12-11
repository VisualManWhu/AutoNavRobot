"""Scene variant whose static collision meshes use the exact triangles (physics:approximation = "none") instead of
convexDecomposition - convex hulls can close part of a door opening that the ray-cast sensors (exact triangles) see
as free. Writes data/scenes_usda/<id>_exactcol.usda (root-layer overrides on top of the original scene).
    sim/run_in_isaaclab.sh sim/make_exact_collision.py 840873"""
import sys, functools, builtins, os
print = functools.partial(builtins.print, flush=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import omni.usd
from pxr import Usd, UsdPhysics
sys.path.insert(0, "/workspace/autonav/sim")
from interiorgs_utils import scene_paths
for sid in sys.argv[1:]:
    src = scene_paths(sid)["usda"]
    stage = Usd.Stage.Open(src)
    stage.SetEditTarget(stage.GetRootLayer())
    n = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/scene_collision"), Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() == "Mesh" and prim.HasAPI(UsdPhysics.CollisionAPI):
            if prim.IsInstanceProxy():
                continue
            api = UsdPhysics.MeshCollisionAPI.Apply(prim)
            if api.GetApproximationAttr().Get() != "none":
                api.CreateApproximationAttr().Set("none")
                n += 1
    out = os.path.join(os.path.dirname(src), f"{sid}_exactcol.usda")
    stage.GetRootLayer().Export(out)
    print("EXACTCOL", sid, "meshes switched:", n, "->", out)
app.close()
