#!/usr/bin/env python3

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    ExecuteProcess,
    TimerAction,
    SetEnvironmentVariable
)
from launch_ros.actions import Node

from ament_index_python.packages import (
    get_package_share_directory
)

import os


def generate_launch_description():

    package_dir = (
        Path.home() / "eflux_ws/src/eflux_ros2"
    )

    tb3_dir = Path(
        get_package_share_directory("turtlebot3_gazebo")
    )

    world_file = package_dir / "worlds/combined.sdf"

    robot1_model = package_dir / "models/robot1/model.sdf"
    robot2_model = package_dir / "models/robot2/model.sdf"

    bridge_config = package_dir / "config/bridge.yaml"

    # Gazebo mesh resource paths
    resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=os.pathsep.join([
            str(tb3_dir / "models"),
            str(package_dir / "models"),
            os.environ.get("GZ_SIM_RESOURCE_PATH", "")
        ])
    )

    # Launch Gazebo
    gazebo = ExecuteProcess(
        cmd=[
            "gz", "sim", "-r",
            str(world_file)
        ],
        output="screen"
    )

    # Spawn Robot 1
    robot1 = Node(
        package="ros_gz_sim",
        executable="create",
        name="spawn_robot1",
        arguments=[
            "-world", "combined",
            "-file", str(robot1_model),
            "-name", "robot1",
            "-x", "-9.0",
            "-y", "0.25",
            "-z", "0.01",
            "-Y", "0.0"
        ],
        output="screen"
    )

    # Spawn Robot 2
    robot2 = Node(
        package="ros_gz_sim",
        executable="create",
        name="spawn_robot2",
        arguments=[
            "-world", "combined",
            "-file", str(robot2_model),
            "-name", "robot2",
            "-x", "-9.0",
            "-y", "-0.25",
            "-z", "0.01",
            "-Y", "0.0"
        ],
        output="screen"
    )

    # ROS 2 / Gazebo bridge
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="eflux_bridge",
        parameters=[
            {"config_file": str(bridge_config)},
            {"use_sim_time": True}
        ],
        output="screen"
    )

    # Robot 1 world-to-odom transform
    robot1_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="robot1_world_tf",
        arguments=[
            "--x", "-9.0",
            "--y", "0.25",
            "--z", "0.0",
            "--yaw", "0.0",
            "--pitch", "0.0",
            "--roll", "0.0",
            "--frame-id", "world",
            "--child-frame-id", "robot1/odom"
        ],
        parameters=[{"use_sim_time": True}],
        output="screen"
    )

    # Robot 2 world-to-odom transform
    robot2_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="robot2_world_tf",
        arguments=[
            "--x", "-9.0",
            "--y", "-0.25",
            "--z", "0.0",
            "--yaw", "0.0",
            "--pitch", "0.0",
            "--roll", "0.0",
            "--frame-id", "world",
            "--child-frame-id", "robot2/odom"
        ],
        parameters=[{"use_sim_time": True}],
        output="screen"
    )

    return LaunchDescription([
        resource_path,
        gazebo,

        # Allow Gazebo time to initialize
        TimerAction(
            period=8.0,
            actions=[robot1, robot2]
        ),

        TimerAction(
            period=12.0,
            actions=[bridge]
        ),

        robot1_tf,
        robot2_tf
    ])
