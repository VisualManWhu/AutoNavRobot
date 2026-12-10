#!/bin/bash
# M2 end to end for one scene: sim (headless, ROS 2 bridge, video) + perception/memory node + room-tour explorer,
# then evaluation against InteriorGS labels.
#   scripts/run_m2.sh 0016_840873
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IGS="${1:-0016_840873}"; SCENE="${IGS##*_}"
OUT="$ROOT/outputs/m2/$SCENE"
mkdir -p "$OUT"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
cd "$ROOT"
NAME=autonav-m2
cleanup() { sg docker -c "docker kill $NAME" >/dev/null 2>&1; kill $PERC_PID 2>/dev/null; }
trap cleanup EXIT

sg docker -c "docker kill $NAME" >/dev/null 2>&1
CONTAINER_NAME=$NAME sg docker -c "$ROOT/sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene $SCENE --record outputs/m2/$SCENE/sim_view.mp4" >"$OUT/sim.log" 2>&1 &
until grep -q "\[BRIDGE\] ready" "$OUT/sim.log" 2>/dev/null; do
  grep -q Traceback "$OUT/sim.log" 2>/dev/null && { echo "sim failed"; tail -20 "$OUT/sim.log"; exit 1; }
  sleep 2
done
echo "[m2] sim ready"
.venv/bin/python -m autonav.ros.perception_node --out "$OUT" >"$OUT/perception.log" 2>&1 &
PERC_PID=$!
until grep -q "detector ready" "$OUT/perception.log" 2>/dev/null; do sleep 2; done
echo "[m2] perception ready"
.venv/bin/python -m autonav.ros.explorer_node --igs "data/InteriorGS/$IGS" --log "$OUT/explore_log.json" >"$OUT/explorer.log" 2>&1
echo "[m2] exploration finished"
sleep 3
kill -INT $PERC_PID 2>/dev/null   # perception saves memory/keyframes on SIGINT (normally it already exited on "done")
wait $PERC_PID
sg docker -c "docker kill $NAME" >/dev/null 2>&1
grep "\[BRIDGE\] t=" "$OUT/sim.log" | tail -1
.venv/bin/python -m autonav.eval.eval_memory --mem "$OUT/memory.json" --keyframes "$OUT/keyframes.json" \
  --labels "data/InteriorGS/$IGS/labels.json" --out "$OUT/eval" | tee "$OUT/eval.txt"
