# sim/ — Go2 in InteriorGS (Isaac Sim 5.1 + Isaac Lab 2.3.2)

All scripts run inside the `isaac-lab-base` image via `sim/run_in_isaaclab.sh <script> [args]`
(mounts this repo at /workspace/autonav).

| file | what |
|---|---|
| `go2_interiorgs_demo.py` | main M0 demo: scene + Go2 + pretrained policy + head RGB / ray-cast depth + follow cam, video into `outputs/go2_interiorgs_<id>/` |
| `interiorgs_utils.py` | scene paths, occupancy-map ↔ world transform, spawn picking |
| `go2_ros2_bridge.py` | M1: Go2 driven over ROS 2 (`/cmd_vel` in; `/odom`, `/tf`, `/camera/*`, `/scan`, `/clock` out). Host check: `scripts/ros2_drive_test.py` |
| `build_depth_mesh.py` | merges SAGE-3D collision meshes into one mesh (`data/scenes_usda/<id>_depthmesh.usda`) for ray-cast depth + height scan |
| `probe_scene.py`, `probe_align.py`, `probe_colnames.py` | one-off probes used to check rendering and frame alignment |

Data prep (already done for 840154 / 840910 / 840873 / 840447):
```
python third_party/SAGE-3D_Official/Code/benchmark/scene_data/sage3d_usda_builder.py \
  --usdz-dir data/SAGE-3D_InteriorGS_usdz/InteriorGS_usdz --out-dir data/scenes_usda \
  --template third_party/SAGE-3D_Official/Data/template.usda \
  --usdz-placeholder "@usdz_root[gauss.usda]@" --collision-placeholder "@collision_root@" \
  --usdz-path-template "../SAGE-3D_InteriorGS_usdz/InteriorGS_usdz/{scene_id}.usdz[gauss.usda]" \
  --collision-path-template "../SAGE-3D_Collision_Mesh/Collision_Mesh/{scene_id}/{scene_id}_collision.usd" --overwrite
sim/run_in_isaaclab.sh sim/build_depth_mesh.py 840873 840910 ...
sim/run_in_isaaclab.sh sim/go2_interiorgs_demo.py --scene 840873 --seconds 60   # --policy flat|rough
```

Findings (Dec 2026):
- 3DGS (NuRec volume) renders in RTX RGB cameras, but writes **no depth** (distance_to_image_plane is all inf) → depth comes from ray casting the collision mesh.
- InteriorGS annotations (labels/occupancy/structure) are rotated 180° about Z relative to the SAGE-3D scene: world_xy = -annotation_xy. occupancy.png: row → +y from min_y, column → -x from max_x (see interiorgs_utils.py).
- Floor is at z = 0; scene has a ceiling (~2.8 m), so the rough policy's height-scan rays must start below it (offset 0.6 m instead of 20 m).
- Pretrained *flat* Go2 policy does not turn in place (stands still for pure yaw commands); the *rough* policy does.
- ROS 2: the container uses Isaac Sim's internal Jazzy libs (`isaacsim.ros2.bridge/jazzy`, rclpy for py3.11). Host and container (root) cannot share Fast DDS shared memory, so the wrapper sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4`; discovery worked without it but no data arrived.
- Door collision meshes can be in a different open/closed state than the 3DGS appearance.
- The 2D `/scan` (one horizontal plane at ~0.28 m) misses thin obstacles such as bar-stool legs and seats above the plane; the dog can walk into them.
