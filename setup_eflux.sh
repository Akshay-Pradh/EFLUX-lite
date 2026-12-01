#!/bin/bash

source /opt/ros/jazzy/setup.bash
source ~/turtlebot3_ws/install/setup.bash
source ~/eflux_ws/install/setup.bash

export TURTLEBOT3_MODEL=burger

export GZ_SIM_RESOURCE_PATH="$(ros2 pkg prefix --share turtlebot3_gazebo)/models:${GZ_SIM_RESOURCE_PATH}"
