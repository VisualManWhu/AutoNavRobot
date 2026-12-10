#!/bin/bash
# M3 for one scene: Nav2 frontier exploration + memory (evaluated like M2), then object-search queries (evaluated
# against GT: success / SPL / time).   scripts/run_m3.sh 0016_840873 [explore_seconds]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"; MAXT="${2:-480}"
OUT="$ROOT/outputs/m3/$SCENE"
cd "$ROOT"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
QFILE="$ROOT/config/search_queries.txt"
KEEP_UP=1 scripts/run_m3_explore.sh "$IGS" "$MAXT"
# perception keeps running during the search (memory updates + verification)
.venv/bin/python -m autonav.ros.perception_node --out "$OUT/search_perception" --frame world \
  --memory_init "$OUT/memory.json" >"$OUT/search_perception.log" 2>&1 &
PERC=$!
until grep -q "detector ready" "$OUT/search_perception.log" 2>/dev/null; do sleep 2; done
sg docker -c "docker exec --user $(id -u):$(id -g) -e HOME=/tmp -w /ws autonav-nav2 bash -c 'source /opt/ros/jazzy/setup.bash && python3 -m autonav.ros.object_search --budget 150 --log outputs/m3/$SCENE/search.json --queries_file config/search_queries.txt'" >"$OUT/search.log" 2>&1
kill -INT $PERC 2>/dev/null; wait $PERC
sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
.venv/bin/python -m autonav.eval.eval_search --search "$OUT/search.json" --igs "data/InteriorGS/$IGS" --out "$OUT/search_eval.json" | tee "$OUT/search_eval.txt"
