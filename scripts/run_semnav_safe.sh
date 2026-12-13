#!/bin/bash
# Semantic-instruction navigation run on one scene (default stack: exact collision, L1 band 0.42 m, default Nav2):
#   MEMORY=gt|topic scripts/run_semnav.sh 0016_840873
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"; MEM="${MEMORY:-gt}"; MEMNAME="${MEMORY_NAME:-$MEM}"
OUT="$ROOT/outputs/semnav/${SCENE}_${MEMNAME}${TAG:-}"; REL="outputs/semnav/${SCENE}_${MEMNAME}${TAG:-}"
mkdir -p "$OUT"; cd "$ROOT"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
while sg docker -c "docker ps -a --format '{{.Names}}'" | grep -qE "^autonav-(sim|nav2)$"; do sleep 1; done
CONTAINER_NAME=autonav-sim sg docker -c "sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene $SCENE --record $REL/sim_view.mp4" >"$OUT/sim.log" 2>&1 &
until grep -q "\[BRIDGE\] ready" "$OUT/sim.log" 2>/dev/null; do grep -q Traceback "$OUT/sim.log" && exit 1; sleep 2; done
MAP_YAML=/ws/data/pointnav/$SCENE/map.yaml scripts/nav2_up.sh >"$OUT/nav2.log" 2>&1 &
until grep -q "lifecycle_manager_navigation.*Managed nodes are active" "$OUT/nav2.log" 2>/dev/null; do sleep 2; done
if [ "$MEM" = "topic" ]; then
  .venv/bin/python -m autonav.ros.perception_node --out "$OUT/perception" --frame map --rate ${PERCEPTION_RATE:-1.0} \
    --pipeline ${PERCEPTION_PIPELINE:-precise} --fusion ${PERCEPTION_FUSION:-relaxed} ${MEMORY_INIT:+--memory_init $MEMORY_INIT} --no_video >"$OUT/perception.log" 2>&1 & PPID_=$!
  until grep -q "detector ready" "$OUT/perception.log" 2>/dev/null; do grep -q Traceback "$OUT/perception.log" && break; sleep 3; done
fi
sg docker -c "docker exec --user $(id -u):$(id -g) -e HOME=/tmp -w /ws autonav-nav2 bash -c 'source /opt/ros/jazzy/setup.bash && python3 -m autonav.semantic_nav.runner --tasks ${TASKS:-config/semnav_$SCENE.json} --memory $MEM ${EXPLORE:+--explore} ${SAFE_EXPLORE:+--safe_explore} ${TIME_LIMIT:+--time_limit $TIME_LIMIT} --log $REL/runs.json'" >"$OUT/runner.log" 2>&1
[ -n "${PPID_:-}" ] && kill $PPID_
scripts/sim_stop.sh
.venv/bin/python -m autonav.semantic_nav.evaluate --tasks ${TASKS:-config/semnav_$SCENE.json} --runs $REL/runs.json ${TIME_LIMIT:+--time_limit $TIME_LIMIT} | tee "$OUT/summary.txt"
.venv/bin/python -m autonav.semantic_nav.evaluate --tasks ${TASKS:-config/semnav_$SCENE.json} --runs $REL/runs.json ${TIME_LIMIT:+--time_limit $TIME_LIMIT} --strict > "$OUT/summary_strict.txt"
.venv/bin/python - <<PY
from autonav.pointnav import evaluate as E
import json, os
runs = json.load(open("$REL/runs.json"))
for r in runs:
    r.setdefault("result", "claimed")
os.makedirs("$REL/clips", exist_ok=True)
E.make_full_video("$REL/sim_view.mp4", E.MapView("data/InteriorGS/$IGS"), runs, "$REL/clips/all_tasks_2x.mp4", costlog=E.CostLog("$REL/costmaps.jsonl"))
PY
