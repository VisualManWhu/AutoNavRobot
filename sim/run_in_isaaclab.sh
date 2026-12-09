#!/bin/bash
# Run a python script inside the isaac-lab-base image with AutoNavRobot mounted at /workspace/autonav.
# Host network + IPC and the Isaac Sim internal ROS 2 Jazzy libs, so host-side Jazzy tools see the topics.
# Usage: sim/run_in_isaaclab.sh sim/some_script.py [args...]   (paths relative to /home/admine/AutoNavRobot)
# Optional env: AUTONAV_GUI=1 (pass the host X display into the container), CONTAINER_NAME=<name>
set -e
ROOT=/home/admine/AutoNavRobot
EXTRA=()
if [ "${AUTONAV_GUI:-0}" = "1" ]; then
  EXTRA+=(-e DISPLAY="${DISPLAY:-:1}" -v /tmp/.X11-unix:/tmp/.X11-unix)
fi
[ -n "${CONTAINER_NAME:-}" ] && EXTRA+=(--name "$CONTAINER_NAME")
exec docker run --rm --gpus all --network=host --ipc=host "${EXTRA[@]}" \
  -e ROS_DISTRO=jazzy -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 -e ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} \
  -e LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.bridge/jazzy/lib \
  -e HOST_UID=$(id -u) -e HOST_GID=$(id -g) -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ALLOW_ROOT=1 \
  -v docker_isaac-cache-kit:/isaac-sim/kit/cache \
  -v docker_isaac-cache-ov:/root/.cache/ov \
  -v docker_isaac-cache-pip:/root/.cache/pip \
  -v docker_isaac-cache-gl:/root/.cache/nvidia/GLCache \
  -v docker_isaac-cache-compute:/root/.nv/ComputeCache \
  -v docker_isaac-logs:/root/.nvidia-omniverse/logs \
  -v docker_isaac-data:/root/.local/share/ov/data \
  -v $ROOT:/workspace/autonav \
  -w /workspace/autonav \
  --entrypoint /workspace/isaaclab/isaaclab.sh isaac-lab-base:latest -p "$@"
