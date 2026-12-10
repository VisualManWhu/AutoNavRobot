#!/bin/bash
# runs inside autonav-nav2:jazzy (see nav2_up.sh)
#   default: slam_toolbox (online map from /scan) + Nav2
#   MAP_YAML=/ws/data/pointnav/<id>/map.yaml: static GT map via map_server (no SLAM) + Nav2
source /opt/ros/jazzy/setup.bash
if [ -n "${MAP_YAML:-}" ] && [ -n "${MEMORY_MAP:-}" ]; then
  # updatable navigation memory (prior = MAP_YAML) instead of a static map_server
  cd /ws && python3 -m autonav.ros.nav_memory_node --prior $MAP_YAML --save "$MEMORY_MAP" &
elif [ -n "${MAP_YAML:-}" ]; then
  ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=$MAP_YAML -p use_sim_time:=true &
  ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=lifecycle_manager_map \
    -p use_sim_time:=true -p autostart:=true -p node_names:="['map_server']" &
else
  ros2 launch slam_toolbox online_async_launch.py slam_params_file:=/ws/config/nav2/slam_toolbox.yaml use_sim_time:=true &
fi
ros2 launch nav2_bringup navigation_launch.py params_file:=${NAV2_PARAMS:-/ws/config/nav2/nav2_params.yaml} use_sim_time:=true &
wait
