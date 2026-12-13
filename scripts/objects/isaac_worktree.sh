#!/bin/bash
# Like sim/run_in_isaaclab.sh, but mounts this worktree at /workspace/autonav (and the main checkout at its own path,
# so the worktree's data/ and outputs/ symlinks resolve). No ROS. Usage: scripts/objects/isaac_worktree.sh sim/x.py [args]
set -e
WT="$(cd "$(dirname "$0")/../.." && pwd)"
MAIN=/home/admine/AutoNavRobot
exec docker run --rm --gpus all --name "${CONTAINER_NAME:-objects-handheld}" \
  -e HOST_UID=$(id -u) -e HOST_GID=$(id -g) -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ALLOW_ROOT=1 \
  -v docker_isaac-cache-kit:/isaac-sim/kit/cache \
  -v docker_isaac-cache-ov:/root/.cache/ov \
  -v docker_isaac-cache-pip:/root/.cache/pip \
  -v docker_isaac-cache-gl:/root/.cache/nvidia/GLCache \
  -v docker_isaac-cache-compute:/root/.nv/ComputeCache \
  -v docker_isaac-logs:/root/.nvidia-omniverse/logs \
  -v docker_isaac-data:/root/.local/share/ov/data \
  -v $WT:/workspace/autonav -v $MAIN:$MAIN \
  -w /workspace/autonav \
  --entrypoint /workspace/isaaclab/isaaclab.sh isaac-lab-base:latest -p "$@"
