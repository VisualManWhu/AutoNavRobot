#!/bin/bash
# Option 3 baseline: M2 room-tour exploration (A* on the GT occupancy map) + memory, then object search with the
# same planner (no Nav2).   scripts/run_m3_rooms.sh 0016_840873
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"
OUT="$ROOT/outputs/m3_rooms/$SCENE"
mkdir -p "$OUT"; cd "$ROOT"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
NAME=autonav-sim
sg docker -c "docker kill $NAME autonav-nav2" >/dev/null 2>&1
while sg docker -c "docker ps -a --format '{{.Names}}'" | grep -qE "^autonav-(sim|nav2)$"; do sleep 1; done
CONTAINER_NAME=$NAME sg docker -c "sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene $SCENE --rescue --record outputs/m3_rooms/$SCENE/sim_view.mp4" >"$OUT/sim.log" 2>&1 &
until grep -q "\[BRIDGE\] ready" "$OUT/sim.log" 2>/dev/null; do grep -q Traceback "$OUT/sim.log" && exit 1; sleep 2; done
.venv/bin/python -m autonav.ros.perception_node --out "$OUT" >"$OUT/perception.log" 2>&1 &
PERC=$!
until grep -q "detector ready" "$OUT/perception.log" 2>/dev/null; do sleep 2; done
.venv/bin/python -m autonav.ros.explorer_node --igs "data/InteriorGS/$IGS" --log "$OUT/explore_log.json" >"$OUT/explorer.log" 2>&1
sleep 3; kill -INT $PERC 2>/dev/null; wait $PERC
.venv/bin/python -m autonav.ros.perception_node --out "$OUT/search_perception" --memory_init "$OUT/memory.json" >"$OUT/search_perception.log" 2>&1 &
PERC=$!
until grep -q "detector ready" "$OUT/search_perception.log" 2>/dev/null; do sleep 2; done
.venv/bin/python -m autonav.ros.object_search_simple --igs "data/InteriorGS/$IGS" --queries_file config/search_queries.txt --starts config/search_starts_$SCENE.json \
  --log "$OUT/search.json" >"$OUT/search.log" 2>&1
kill -INT $PERC 2>/dev/null; wait $PERC
sg docker -c "docker kill $NAME" >/dev/null 2>&1
.venv/bin/python -m autonav.eval.eval_memory --mem "$OUT/memory.json" --keyframes "$OUT/keyframes.json" \
  --labels "data/InteriorGS/$IGS/labels.json" --out "$OUT/eval" > "$OUT/eval.txt"
.venv/bin/python -m autonav.eval.eval_search --search "$OUT/search.json" --igs "data/InteriorGS/$IGS" --out "$OUT/search_eval.json" > "$OUT/search_eval.txt"
cat "$OUT/eval.txt" "$OUT/search_eval.txt"
