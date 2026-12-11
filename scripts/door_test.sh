#!/bin/bash
# Physical doorway walk test (no Nav2): scripts/door_test.sh [sim args, e.g. --exact_collision]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
TAG="${TAG:-orig}"; OUT="outputs/door_test/$TAG"; mkdir -p "$OUT"
source /opt/ros/jazzy/setup.bash; source scripts/ros_env.sh
sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
while sg docker -c "docker ps -a --format '{{.Names}}'" | grep -qE "^autonav-(sim|nav2)$"; do sleep 1; done
CONTAINER_NAME=autonav-sim sg docker -c "sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene 840873 --record $OUT/sim_view.mp4 $*" >"$OUT/sim.log" 2>&1 &
until grep -q "\[BRIDGE\] ready" "$OUT/sim.log" 2>/dev/null; do grep -q Traceback "$OUT/sim.log" && exit 1; sleep 2; done
# door 67 (0.57 m, then a 0.58 m x 0.7 m channel) from the north, facing south; door 61 (0.68 m) as a control
for spec in "d67 -1.96 0.45 -1.5708 0.3" "d67 -1.96 0.45 -1.5708 0.2" "d67 -1.96 0.45 -1.5708 0.5" "d67rev -1.93 -1.45 1.5708 0.3" "d61 -0.84 0.45 -1.5708 0.3"; do
  set -- $spec
  .venv/bin/python -m autonav.tools.door_walk_test --x $2 --y $3 --yaw $4 --vx $5 --secs 10 --out "$OUT/$1_vx$5.json" | tail -1
done
scripts/sim_stop.sh
