#!/bin/bash
# Start the simulator (ROS 2 bridge, world frame 'world') + slam_toolbox + Nav2 and wait until Nav2 is active.
#   scripts/m3_up.sh <scene_id> <log_dir> [extra bridge args...]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCENE=$1; LOG=$2; shift 2
mkdir -p "$LOG"
sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
while sg docker -c "docker ps -a --format '{{.Names}}'" | grep -qE "^autonav-(sim|nav2)$"; do sleep 1; done
cd "$ROOT"
CONTAINER_NAME=autonav-sim sg docker -c "sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene $SCENE --world_frame world --rescue $*" >"$LOG/sim.log" 2>&1 &
until grep -q "\[BRIDGE\] ready" "$LOG/sim.log" 2>/dev/null; do
  grep -q "Traceback\|Error response" "$LOG/sim.log" 2>/dev/null && { echo "[m3] sim failed"; exit 1; }; sleep 2; done
echo "[m3] sim ready"
scripts/nav2_up.sh >"$LOG/nav2.log" 2>&1 &
until grep -q "lifecycle_manager_navigation.*Managed nodes are active" "$LOG/nav2.log" 2>/dev/null; do sleep 2; done
echo "[m3] nav2 active"
