#!/bin/bash
# Drive the simulated Go2 yourself: Isaac Sim window + rviz2 + keyboard teleop, one command.
#   scripts/play.sh            # scene 840873 (InteriorGS 0016)
#   scripts/play.sh 840910     # or 0013_840910 / 840154 / 840447
#   HEADLESS=1 scripts/play.sh # no Isaac Sim window (rviz2 + teleop only)
# Quit: close the "Go2 keyboard" terminal or press Ctrl+C in this terminal.
# (no "set -u": ROS setup.bash uses unset variables)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCENE="${1:-840873}"; SCENE="${SCENE##*_}"
export DISPLAY="${DISPLAY:-:1}"
[ -z "${XAUTHORITY:-}" ] && [ -f /run/user/$(id -u)/gdm/Xauthority ] && export XAUTHORITY=/run/user/$(id -u)/gdm/Xauthority
NAME=autonav-play
LOG="$ROOT/outputs/play_${SCENE}.log"
mkdir -p "$ROOT/outputs"
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"

cleanup() {
  echo; echo "[play] stopping..."
  sg docker -c "docker kill $NAME" >/dev/null 2>&1
  [ -n "${RVIZ_PID:-}" ] && kill "$RVIZ_PID" 2>/dev/null
  [ -n "${TELEOP_PID:-}" ] && kill "$TELEOP_PID" 2>/dev/null
  pkill -f "teleop_twist_keyboard --ros-args -p speed:=0.5" 2>/dev/null   # closes the keyboard terminal too
  [ "${XHOST_ADDED:-0}" = "1" ] && xhost -si:localuser:root >/dev/null 2>&1
  echo "[play] done"
}
trap cleanup EXIT INT TERM

sg docker -c "docker kill $NAME" >/dev/null 2>&1   # leftover from a previous run
GUI_ARGS=()
if [ "${HEADLESS:-0}" != "1" ]; then
  xhost +si:localuser:root >/dev/null 2>&1 && XHOST_ADDED=1   # let the container (root) open a window on this display
  export AUTONAV_GUI=1
  GUI_ARGS=(--gui --cam_every 2)
fi
echo "[play] starting Isaac Sim (scene $SCENE), first start takes ~1 min; log: $LOG"
CONTAINER_NAME=$NAME sg docker -c "$ROOT/sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene $SCENE --cmd_timeout 0 ${GUI_ARGS[*]}" >"$LOG" 2>&1 &
SIM_PID=$!

for i in $(seq 1 180); do
  grep -q "\[BRIDGE\] ready" "$LOG" 2>/dev/null && break
  if ! kill -0 $SIM_PID 2>/dev/null; then echo "[play] simulator exited, see $LOG"; tail -20 "$LOG"; exit 1; fi
  sleep 1
done
echo "[play] simulator ready"

rviz2 -d "$ROOT/config/play.rviz" --ros-args -p use_sim_time:=true >/dev/null 2>&1 &
RVIZ_PID=$!

gnome-terminal --wait --title="Go2 keyboard" --geometry=70x22 -- bash -c "
  source /opt/ros/jazzy/setup.bash
  echo '=== Go2 keyboard control: keep THIS window focused ==='
  echo 'i forward   , backward   j turn left   l turn right   k stop'
  echo 'u / o forward+turn   m / . backward+turn   q/z faster/slower   Ctrl+C quit'
  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.5 -p turn:=0.8
" &
TELEOP_PID=$!
echo "[play] rviz2 and the 'Go2 keyboard' terminal are open. Close that terminal (or Ctrl+C here) to quit."
wait $TELEOP_PID
