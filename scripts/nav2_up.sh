#!/bin/bash
# Start slam_toolbox (online mapping from /scan) + Nav2 (config/nav2) in the autonav-nav2:jazzy container.
# Runs as the host user (same UID as the host nodes). The simulator must run with --world_frame world (slam_toolbox owns map -> odom).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME=${NAV2_CONTAINER:-autonav-nav2}
sg docker -c "docker kill $NAME" >/dev/null 2>&1
exec sg docker -c "docker run --rm --name $NAME --network host --ipc host --user $(id -u):$(id -g) -e HOME=/tmp -e MAP_YAML=${MAP_YAML:-} -e NAV2_PARAMS=${NAV2_PARAMS:-} -e MEMORY_MAP=${MEMORY_MAP:-} -e ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} -v $ROOT:/ws -w /ws autonav-nav2:jazzy /ws/scripts/nav2_inner.sh"
