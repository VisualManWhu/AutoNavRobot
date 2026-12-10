#!/bin/bash
# Re-run only the object-search part of M3 from a saved exploration memory (fresh sim + SLAM + Nav2).
#   scripts/run_m3_search_only.sh 0016_840873
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"
OUT="$ROOT/outputs/m3/$SCENE"; cd "$ROOT"
# optional: TAG=<name> writes results to outputs/m3/<scene>_<tag>/ ; BRIDGE_ARGS="--policy indoor_rough" etc.
MEM="$OUT/memory.json"
if [ -n "${TAG:-}" ]; then OUT="$OUT"_"$TAG"; mkdir -p "$OUT"; fi
REL="${OUT#$ROOT/}"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
scripts/m3_up.sh "$SCENE" "$OUT/search_only" --record "$REL/search_only/sim_view.mp4" ${BRIDGE_ARGS:-} || exit 1
.venv/bin/python -m autonav.ros.perception_node --out "$OUT/search_only/perception" --frame world \
  --memory_init "$MEM" >"$OUT/search_only/perception.log" 2>&1 &
PERC=$!
until grep -q "detector ready" "$OUT/search_only/perception.log" 2>/dev/null; do sleep 2; done
sg docker -c "docker exec --user $(id -u):$(id -g) -e HOME=/tmp -w /ws autonav-nav2 bash -c 'source /opt/ros/jazzy/setup.bash && python3 -m autonav.ros.object_search --budget 150 --log $REL/search.json --queries_file config/search_queries.txt --starts config/search_starts_$SCENE.json'" >"$OUT/search.log" 2>&1
kill -INT $PERC 2>/dev/null; wait $PERC
sg docker -c "docker kill autonav-sim autonav-nav2" >/dev/null 2>&1
.venv/bin/python -m autonav.eval.eval_search --search "$OUT/search.json" --igs "data/InteriorGS/$IGS" --out "$OUT/search_eval.json" | tee "$OUT/search_eval.txt"
