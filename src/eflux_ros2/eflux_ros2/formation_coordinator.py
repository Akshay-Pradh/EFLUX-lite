#!/usr/bin/env python3

from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
import json
import math
import csv
from pathlib import Path
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Twist
from tf2_ros import Buffer, TransformListener
from tf2_ros import TransformException


class FormationCoordinator(Node):

    def __init__(self):
        super().__init__("formation_coordinator")

        # ==============================
        # Parameters
        # ==============================

        self.declare_parameter("robot1_waypoints", [
            -7.0, 0.25,
            -5.0, 0.25,
            -3.0, 0.25,
            -2.0, 0.25
        ])

        self.declare_parameter("robot2_waypoints", [
            -7.0, -0.25,
            -5.0, -0.25,
            -3.0, -0.25,
            -2.0, -0.25
        ])

        self.declare_parameter("linear_gain", 0.8)
        self.declare_parameter("angular_gain", 2.0)
        self.declare_parameter("max_linear_speed", 0.15)
        self.declare_parameter("max_angular_speed", 0.8)
        self.declare_parameter("goal_tolerance", 0.05)
        self.declare_parameter("minimum_separation", 0.34)
        self.declare_parameter("tf_timeout", 0.5)

        self.declare_parameter("trajectory_file", "")

        self.kv = self.get_parameter("linear_gain").value
        self.kw = self.get_parameter("angular_gain").value

        self.max_v = self.get_parameter(
            "max_linear_speed"
        ).value

        self.max_w = self.get_parameter(
            "max_angular_speed"
        ).value

        self.tolerance = self.get_parameter(
            "goal_tolerance"
        ).value

        self.min_separation = self.get_parameter(
            "minimum_separation"
        ).value

        self.tf_timeout = self.get_parameter(
            "tf_timeout"
        ).value

        self.robot_names = ["robot1", "robot2"]

        self.waypoints = {
            "robot1": self.parse_waypoints(
                self.get_parameter("robot1_waypoints").value
            ),
            "robot2": self.parse_waypoints(
                self.get_parameter("robot2_waypoints").value
            )
        }

        
        trajectory_file = self.get_parameter(
            "trajectory_file"
        ).value

        if trajectory_file:

            with open(trajectory_file, "r") as f:

                trajectory = json.load(f)

            if not trajectory.get(
                "validation", {}
            ).get("valid", False):

                raise ValueError(
                    "Trajectory has not passed validation"
                )

            self.waypoints = {
                "robot1": [
                    tuple(p)
                    for p in trajectory["robot1"]
                ],
                "robot2": [
                    tuple(p)
                    for p in trajectory["robot2"]
                ]
            }

            self.get_logger().info(
                f"Loaded trajectory: {trajectory_file}"
            )


        if len(self.waypoints["robot1"]) != len(
            self.waypoints["robot2"]
        ):
            raise ValueError(
                "Both robots must have the same number "
                "of synchronized waypoints"
            )

        self.num_waypoints = len(
            self.waypoints["robot1"]
        )

        self.waypoint_index = 0
        self.finished = False
        self.emergency_stop = False
        self.start_time = None
        self.last_log_time = -1.0

        # ==============================
        # Publishers
        # ==============================

        self.cmd_pubs = {}

        for robot in self.robot_names:

            self.cmd_pubs[robot] = self.create_publisher(
                Twist,
                f"/{robot}/cmd_vel",
                10
            )

        # ==============================
        # TF2
        # ==============================

        self.ground_truth = {
            "robot1": None,
            "robot2": None
        }

        self.ground_truth_subs = {}

        for robot in self.robot_names:

            self.ground_truth_subs[robot] = (
                self.create_subscription(
                   Odometry,
                   f"/{robot}/ground_truth",
                   lambda msg, name=robot:
                       self.ground_truth_callback(msg, name),
                   qos_profile_sensor_data
            )
         )

        # ==============================
        # Experimental data logging
        # ==============================

        results_dir = (
            Path.home()
            / "eflux_ws/src/eflux_ros2/results"
        )

        results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.csv_path = (
            results_dir
            / f"formation_{timestamp}.csv"
        )

        self.csv_file = open(
            self.csv_path,
            "w",
            newline=""
        )

        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            "time",
            "waypoint_index",
            "robot1_x",
            "robot1_y",
            "robot1_yaw",
            "robot2_x",
            "robot2_y",
            "robot2_yaw",
            "centroid_x",
            "centroid_y",
            "separation",
            "desired_separation",
            "separation_error",
            "formation_error",
            "robot1_goal_error",
            "robot2_goal_error"
        ])

        # 10 Hz control loop
        self.timer = self.create_timer(
            0.1,
            self.control_loop
        )

        self.get_logger().info(
            "Formation coordinator initialized"
        )

        self.get_logger().info(
            f"Number of waypoints: {self.num_waypoints}"
        )

        self.get_logger().info(
            f"Logging to: {self.csv_path}"
        )

    # ==============================
    # Utility functions
    # ==============================

    @staticmethod
    def parse_waypoints(raw):

        if len(raw) == 0 or len(raw) % 2:
            raise ValueError(
                "Waypoints must contain x,y pairs"
            )

        return [
            (raw[i], raw[i + 1])
            for i in range(0, len(raw), 2)
        ]

    @staticmethod
    def wrap_angle(angle):

        return math.atan2(
            math.sin(angle),
            math.cos(angle)
        )

    @staticmethod
    def quaternion_to_yaw(q):

        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y**2 + q.z**2)
        )

    def stop_robot(self, robot):

        self.cmd_pubs[robot].publish(Twist())

    def stop_all(self):

        for robot in self.robot_names:
            self.stop_robot(robot)

    # ==============================
    # Global robot pose
    # ==============================

    
    def get_robot_pose(self, robot):

        msg = self.ground_truth[robot]

        if msg is None:
            return None

        stamp = Time.from_msg(
            msg.header.stamp,
            clock_type=self.get_clock().clock_type
        )

        age = (
            self.get_clock().now() - stamp
        ).nanoseconds / 1e9

        if age > self.tf_timeout or age < 0:
            return None

        position = msg.pose.pose.position

        orientation = msg.pose.pose.orientation

        x = position.x
        y = position.y

        yaw = self.quaternion_to_yaw(
            orientation
        )

        return x, y, yaw


        stamp = Time.from_msg(
            transform.header.stamp,
            clock_type=self.get_clock().clock_type
        )

        age = (
            self.get_clock().now() - stamp
        ).nanoseconds / 1e9

        if age > self.tf_timeout or age < 0:
            return None

        x = transform.transform.translation.x
        y = transform.transform.translation.y

        yaw = self.quaternion_to_yaw(
            transform.transform.rotation
        )

        return x, y, yaw

    # ==============================
    # Individual waypoint control
    # ==============================

    def calculate_command(self, pose, goal):

        x, y, yaw = pose
        gx, gy = goal

        dx = gx - x
        dy = gy - y

        distance = math.hypot(dx, dy)

        cmd = Twist()

        if distance <= self.tolerance:

            return cmd, distance, True

        desired_heading = math.atan2(dy, dx)

        heading_error = self.wrap_angle(
            desired_heading - yaw
        )

        cmd.linear.x = min(
            self.kv * distance,
            self.max_v
        ) * max(
            0.0,
            math.cos(heading_error)
        )

        cmd.angular.z = max(
            -self.max_w,
            min(
                self.max_w,
                self.kw * heading_error
            )
        )

        return cmd, distance, False

    # ==============================
    # Formation control loop
    # ==============================

    def control_loop(self):

        if self.finished or self.emergency_stop:

            self.stop_all()
            return

        pose1 = self.get_robot_pose("robot1")
        pose2 = self.get_robot_pose("robot2")

        if pose1 is None or pose2 is None:

            self.stop_all()
            return

        now = self.get_clock().now()

        if self.start_time is None:
            self.start_time = now

        elapsed = (
            now - self.start_time
        ).nanoseconds / 1e9

        x1, y1, yaw1 = pose1
        x2, y2, yaw2 = pose2

        goal1 = self.waypoints["robot1"][
            self.waypoint_index
        ]

        goal2 = self.waypoints["robot2"][
            self.waypoint_index
        ]

        # Formation centroid
        centroid_x = (x1 + x2) / 2.0
        centroid_y = (y1 + y2) / 2.0

        # Actual robot separation
        separation = math.hypot(
            x2 - x1,
            y2 - y1
        )

        # Desired formation vector
        desired_dx = goal2[0] - goal1[0]
        desired_dy = goal2[1] - goal1[1]

        desired_separation = math.hypot(
            desired_dx,
            desired_dy
        )

        separation_error = abs(
            separation - desired_separation
        )

        formation_error = math.hypot(
            (x2 - x1) - desired_dx,
            (y2 - y1) - desired_dy
        )

        # Calculate individual commands
        cmd1, error1, reached1 = (
            self.calculate_command(pose1, goal1)
        )

        cmd2, error2, reached2 = (
            self.calculate_command(pose2, goal2)
        )

        # Record experimental data
        self.csv_writer.writerow([
            elapsed,
            self.waypoint_index + 1,
            x1,
            y1,
            yaw1,
            x2,
            y2,
            yaw2,
            centroid_x,
            centroid_y,
            separation,
            desired_separation,
            separation_error,
            formation_error,
            error1,
            error2
        ])

        self.csv_file.flush()

        # Emergency inter-robot stopping
        if separation <= self.min_separation:

            self.stop_all()

            self.emergency_stop = True

            self.get_logger().error(
                "EMERGENCY STOP: "
                f"Robot separation = {separation:.3f} m"
            )

            return

        # Synchronized waypoint progression
        if reached1 and reached2:

            self.stop_all()

            self.get_logger().info(
                f"Both robots reached waypoint "
                f"{self.waypoint_index + 1}/"
                f"{self.num_waypoints}"
            )

            self.waypoint_index += 1

            if self.waypoint_index >= self.num_waypoints:

                self.finished = True

                self.get_logger().info(
                    "Formation trajectory completed!"
                )

                self.get_logger().info(
                    f"Completion time: {elapsed:.2f} s"
                )

            return

        # A robot that reaches its waypoint
        # waits until the other robot arrives.
        self.cmd_pubs["robot1"].publish(cmd1)
        self.cmd_pubs["robot2"].publish(cmd2)

        # Print formation status every second
        if elapsed - self.last_log_time >= 1.0:

            self.last_log_time = elapsed

            self.get_logger().info(
                f"WP {self.waypoint_index + 1}/"
                f"{self.num_waypoints} | "
                f"Centroid=({centroid_x:.2f},"
                f"{centroid_y:.2f}) | "
                f"Separation={separation:.3f} m | "
                f"Formation error={formation_error:.3f} m"
            )
    def ground_truth_callback(self, msg, robot):

        self.ground_truth[robot] = msg

def main(args=None):

    rclpy.init(args=args)

    node = FormationCoordinator()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        if rclpy.ok():
            node.stop_all()

        node.csv_file.close()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":

    main()
