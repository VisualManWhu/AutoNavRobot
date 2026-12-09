#!/bin/bash
# Download the 4 InteriorGS scenes used so far (+ SAGE-3D USDZ and collision meshes) and build the USDA scenes.
# Requires: `hf auth login` and accepting the InteriorGS terms on huggingface.co/datasets/spatialverse/InteriorGS
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/data"
SCENES=(0010_840154 0013_840910 0016_840873 0019_840447)
inc_igs=(); inc_usdz=(); inc_col=()
for s in "${SCENES[@]}"; do
  id=${s#*_}
  inc_igs+=(--include "$s/*"); inc_usdz+=(--include "InteriorGS_usdz/$id.usdz"); inc_col+=(--include "Collision_Mesh/$id/*")
done
hf download spatialverse/InteriorGS --repo-type dataset "${inc_igs[@]}" --local-dir "$D/InteriorGS"
hf download spatialverse/SAGE-3D_InteriorGS_usdz --repo-type dataset "${inc_usdz[@]}" --local-dir "$D/SAGE-3D_InteriorGS_usdz"
hf download spatialverse/SAGE-3D_Collision_Mesh --repo-type dataset "${inc_col[@]}" --local-dir "$D/SAGE-3D_Collision_Mesh"
python3 "$ROOT/third_party/SAGE-3D_Official/Code/benchmark/scene_data/sage3d_usda_builder.py" \
  --usdz-dir "$D/SAGE-3D_InteriorGS_usdz/InteriorGS_usdz" --out-dir "$D/scenes_usda" \
  --template "$ROOT/third_party/SAGE-3D_Official/Data/template.usda" \
  --usdz-placeholder "@usdz_root[gauss.usda]@" --collision-placeholder "@collision_root@" \
  --usdz-path-template "../SAGE-3D_InteriorGS_usdz/InteriorGS_usdz/{scene_id}.usdz[gauss.usda]" \
  --collision-path-template "../SAGE-3D_Collision_Mesh/Collision_Mesh/{scene_id}/{scene_id}_collision.usd" --overwrite
# pretrained Go2 velocity policies (Isaac Lab, public)
for p in Flat Rough; do
  dst="$D/checkpoints/go2_$(echo $p | tr A-Z a-z)"; mkdir -p "$dst"
  curl -sfL -o "$dst/checkpoint.pt" "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-$p-Unitree-Go2-v0/checkpoint.pt"
done
"$ROOT/sim/run_in_isaaclab.sh" sim/build_depth_mesh.py 840154 840910 840873 840447
