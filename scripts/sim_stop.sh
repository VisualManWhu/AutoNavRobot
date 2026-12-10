#!/bin/bash
# Gracefully stop the simulator container (so the sim_view.mp4 recording is finalized), then the Nav2 container.
#   scripts/sim_stop.sh [sim_container_name]
NAME=${1:-autonav-sim}
source /opt/ros/jazzy/setup.bash
source "$(dirname "$0")/ros_env.sh"
if sg docker -c "docker ps --format '{{.Names}}'" | grep -q "^$NAME$"; then
  timeout 10 ros2 topic pub -t 5 -w 0 /sim_shutdown std_msgs/msg/String "{data: stop}" >/dev/null 2>&1
  for i in $(seq 1 60); do sg docker -c "docker ps --format '{{.Names}}'" | grep -q "^$NAME$" || break; sleep 1; done
  sg docker -c "docker kill $NAME" >/dev/null 2>&1   # only if it did not exit by itself
fi
sg docker -c "docker kill autonav-nav2" >/dev/null 2>&1
exit 0
