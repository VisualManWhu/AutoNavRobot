#!/bin/bash
# PointNav with a configurable runner / map (copy of run_pointnav.sh): RUNNER=autonav.ros.door_guide_runner, MAP_NAME=840873_doorfix, RGB_DOORS=1
# follow-cam recording) + Nav2 on the GT static map (map_server, no SLAM) + the episode runner; then evaluation.
#   scripts/run_pointnav.sh 0016_840873
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"
TAG="${TAG:-}"  # e.g. TAG=_infl015 NAV2_PARAMS=/ws/config/nav2/variants/infl015.yaml for parameter variants
OUT="$ROOT/outputs/pointnav/$SCENE$TAG"; REL="outputs/pointnav/$SCENE$TAG"
mkdir -p "$OUT"; cd "$ROOT"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
while sg docker -c "docker ps -a --format '{{.Names}}'" | grep -qE "^autonav-(sim|nav2)$"; do sleep 1; done
CONTAINER_NAME=autonav-sim sg docker -c "sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene $SCENE --record $REL/sim_view.mp4 ${SIM_ARGS:-}" >"$OUT/sim.log" 2>&1 &
until grep -q "\[BRIDGE\] ready" "$OUT/sim.log" 2>/dev/null; do grep -q Traceback "$OUT/sim.log" && exit 1; sleep 2; done
echo "[pointnav] sim ready"
MAP_YAML=/ws/data/pointnav/${MAP_NAME:-$SCENE}/map.yaml NAV2_PARAMS=${NAV2_PARAMS:-} MEMORY_MAP=${MEMORY_MAP:+/ws/$REL/nav_memory.npz} scripts/nav2_up.sh >"$OUT/nav2.log" 2>&1 &
until grep -q "lifecycle_manager_navigation.*Managed nodes are active" "$OUT/nav2.log" 2>/dev/null; do sleep 2; done
echo "[pointnav] nav2 active"
if [ "${RECORD_KF:-1}" = "1" ]; then .venv/bin/python -m autonav.ros.keyframe_recorder --out "$OUT" >"$OUT/kf.log" 2>&1 & KFPID=$!; fi
if [ -n "${RGB_DOORS:-}" ]; then .venv/bin/python -m autonav.ros.door_rgb_node --out "$OUT" >"$OUT/door_rgb.log" 2>&1 & RGBPID=$!; fi
sg docker -c "docker exec --user $(id -u):$(id -g) -e HOME=/tmp -w /ws autonav-nav2 bash -c 'source /opt/ros/jazzy/setup.bash && python3 -m ${RUNNER:-autonav.ros.pointnav_runner} --episodes ${EPISODES:-config/pointnav_$SCENE.json} --log $REL/runs.json'" >"$OUT/runner.log" 2>&1
echo "[pointnav] episodes done"
[ -n "${RGBPID:-}" ] && kill $RGBPID && sleep 3
[ -n "${KFPID:-}" ] && kill $KFPID
scripts/sim_stop.sh
.venv/bin/python -m autonav.pointnav.evaluate --scene "$SCENE$TAG" --igs "data/InteriorGS/$IGS" | tee "$OUT/summary.txt"
