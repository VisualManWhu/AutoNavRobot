import functools, builtins, json; print = functools.partial(builtins.print, flush=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import omni.usd
from pxr import Usd, UsdGeom
omni.usd.get_context().open_stage("/workspace/autonav/data/scenes_usda/840873.usda")
for _ in range(20): app.update()
st = omni.usd.get_context().get_stage()
bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], useExtentsHint=False)
out = []
for p in Usd.PrimRange(st.GetPrimAtPath("/World/scene_collision")):
    if p.GetTypeName() == "Mesh":
        r = bc.ComputeWorldBound(p).ComputeAlignedRange(); c = (r.GetMin() + r.GetMax()) / 2; sz = r.GetMax() - r.GetMin()
        out.append((str(p.GetPath()), [round(v, 2) for v in c], [round(v, 2) for v in sz]))
for o in out[:100]: print("COLMESH", o)
app.close()
