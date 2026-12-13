#!/bin/bash
# wait until no robot-dog sim (go2_ros2_bridge) of another thread has been running for 60 s
n=0
while [ $n -lt 4 ]; do
  if pgrep -f go2_ros2_bridge >/dev/null; then n=0; else n=$((n+1)); fi
  sleep 15
done
