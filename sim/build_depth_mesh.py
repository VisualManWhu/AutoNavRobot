"""Merge all SAGE-3D collision meshes of a scene into one triangle mesh (world frame) for ray-cast depth.

Why: the 3DGS volume renders in RGB but produces no depth in the RTX depth AOV, and Isaac Lab's RayCaster
only supports a single static mesh. Output: data/scenes_usda/<id>_depthmesh.usda (defaultPrim Xform /Root with child Mesh).
Usage (inside container): sim/run_in_isaaclab.sh sim/build_depth_mesh.py 840873 840154 ...
"""
import sys, functools, builtins
print = functools.partial(builtins.print, flush=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, Gf, Vt, Sdf
sys.path.insert(0, "/workspace/autonav/sim")
from interiorgs_utils import scene_paths

for scene_id in sys.argv[1:]:
    p = scene_paths(scene_id)
    omni.usd.get_context().open_stage(p["usda"])
    for _ in range(20):
        app.update()
    stage = omni.usd.get_context().get_stage()
    xc = UsdGeom.XformCache()
    all_pts, all_tris, off = [], [], 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/scene_collision"), Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() != "Mesh":
            continue
        m = UsdGeom.Mesh(prim)
        pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(m.GetFaceVertexCountsAttr().Get())
        idx = np.asarray(m.GetFaceVertexIndicesAttr().Get())
        if pts.size == 0 or counts.size == 0:
            continue
        M = np.array(xc.GetLocalToWorldTransform(prim))  # row-vector convention
        pts_w = pts @ M[:3, :3] + M[3, :3]
        tris, k = [], 0
        for n in counts:  # fan triangulation
            f = idx[k:k + n]
            for j in range(1, n - 1):
                tris.append((f[0], f[j], f[j + 1]))
            k += n
        all_pts.append(pts_w)
        all_tris.append(np.asarray(tris) + off)
        off += len(pts_w)
    P = np.concatenate(all_pts).astype(np.float32)
    T = np.concatenate(all_tris).astype(np.int32)
    out = Usd.Stage.CreateNew(p["depth_mesh"])
    UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(out, 1.0)
    root = UsdGeom.Xform.Define(out, "/Root")  # Isaac Lab spawners create an Xform at the target path,
    mesh = UsdGeom.Mesh.Define(out, "/Root/DepthMesh")  # so the Mesh must be a child of the default prim
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(T)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(T.reshape(-1)))
    out.SetDefaultPrim(root.GetPrim())
    out.GetRootLayer().Save()
    print(f"DEPTHMESH {scene_id}: {len(P)} verts, {len(T)} tris, bbox {P.min(0).round(2)} {P.max(0).round(2)} -> {p['depth_mesh']}")
app.close()
