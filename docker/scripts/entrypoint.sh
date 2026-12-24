#!/bin/bash
# Source the workspace, then run the given command.
set -e
source /opt/ros/noetic/setup.bash
source /ws/devel/setup.bash
exec "$@"
