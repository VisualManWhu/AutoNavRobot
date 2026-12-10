#!/bin/bash
# runs inside autonav-nav2:jazzy (see nav2_up.sh)
source /opt/ros/jazzy/setup.bash
ros2 launch slam_toolbox online_async_launch.py slam_params_file:=/ws/config/nav2/slam_toolbox.yaml use_sim_time:=true &
ros2 launch nav2_bringup navigation_launch.py params_file:=/ws/config/nav2/nav2_params.yaml use_sim_time:=true &
wait
