#!/bin/bash
# Recreate third_party/ at the pinned versions and apply local patches.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/third_party"
cd "$ROOT/third_party"

# Isaac Lab v2.3.2 (matches Isaac Sim 5.1.0)
if [ ! -d IsaacLab ]; then
  git clone --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
fi
if git -C IsaacLab apply --check "$ROOT/patches/isaaclab-v2.3.2-dockerfile.patch" 2>/dev/null; then
  git -C IsaacLab apply "$ROOT/patches/isaaclab-v2.3.2-dockerfile.patch"
  echo "[setup] applied isaaclab-v2.3.2-dockerfile.patch"
else
  echo "[setup] Isaac Lab patch already applied (or does not apply cleanly) - skipped"
fi

# SAGE-3D official code (USDA scene builder + template)
SAGE_COMMIT=69e60c2123aca55ff2ad96d66a80a9bac5a7912d
if [ ! -d SAGE-3D_Official ]; then
  git clone https://github.com/Galery23/SAGE-3D_Official.git
fi
git -C SAGE-3D_Official checkout -q "$SAGE_COMMIT"
echo "[setup] done. Build the Isaac Lab image with: cd third_party/IsaacLab && echo n | python3 docker/container.py build base"
