# Common ROS 2 / DDS settings for every process of this project (host and containers), so that the root
# simulator container, the Nav2 container and host nodes always talk the same way:
#  - Fast DDS over UDPv4 only (shared memory does not work between the root containers and the host user)
#  - default discovery range
# Source after /opt/ros/jazzy/setup.bash.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
# (ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST broke discovery with the simulator container; default range is used)
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
