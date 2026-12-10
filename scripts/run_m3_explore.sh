#!/bin/bash
# M3 exploration + memory for one scene: sim + slam_toolbox + Nav2 + frontier exploration + perception/memory,
# then the same evaluation as M2.   scripts/run_m3_explore.sh 0016_840873 [max_time_s]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"; MAXT="${2:-600}"
OUT="$ROOT/outputs/m3/$SCENE"
mkdir -p "$OUT"
cd "$ROOT"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
scripts/m3_up.sh "$SCENE" "$OUT" --record "outputs/m3/$SCENE/sim_view.mp4" || exit 1
.venv/bin/python -m autonav.ros.perception_node --out "$OUT" --frame world >"$OUT/perception.log" 2>&1 &
PERC=$!
until grep -q "detector ready" "$OUT/perception.log" 2>/dev/null; do sleep 2; done
echo "[m3] perception ready"
sg docker -c "docker exec --user $(id -u):$(id -g) -e HOME=/tmp -w /ws autonav-nav2 bash -c 'source /opt/ros/jazzy/setup.bash && python3 -m autonav.ros.frontier_explorer --max_time $MAXT --log outputs/m3/$SCENE/explore.json'" >"$OUT/explorer.log" 2>&1
echo "[m3] exploration finished"
sleep 3; kill -INT $PERC 2>/dev/null; wait $PERC
# keep the sim + Nav2 running if KEEP_UP=1 (object search runs next)
[ "${KEEP_UP:-0}" = "1" ] || sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
.venv/bin/python -m autonav.eval.eval_memory --mem "$OUT/memory.json" --keyframes "$OUT/keyframes.json" \
  --labels "data/InteriorGS/$IGS/labels.json" --out "$OUT/eval" | tee "$OUT/eval.txt"
