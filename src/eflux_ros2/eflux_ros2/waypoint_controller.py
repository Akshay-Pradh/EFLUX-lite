#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Twist
from tf2_ros import Buffer, TransformListener
from tf2_ros import TransformException


class WaypointController(Node):

    def __init__(self):
        super().__init__("waypoint_controller")

        # ROS 2 parameters
        self.declare_parameter("robot_name", "robot1")
        self.declare_parameter(
            "waypoints",
            [-7.0, 0.25, -5.0, 0.25,
             -3.0, 0.25, -2.0, 0.25]
        )

        self.declare_parameter("linear_gain", 0.8)
        self.declare_parameter("angular_gain", 2.0)
        self.declare_parameter("max_linear_speed", 0.15)
        self.declare_parameter("max_angular_speed", 0.8)
        self.declare_parameter("goal_tolerance", 0.05)
        self.declare_parameter("tf_timeout", 0.5)

        self.robot_name = (
            self.get_parameter("robot_name").value
        )

        raw_waypoints = (
            self.get_parameter("waypoints").value
        )

        if len(raw_waypoints) == 0 or len(raw_waypoints) % 2:
            raise ValueError(
                "Waypoints must contain x,y pairs"
            )

        self.waypoints = [
            (raw_waypoints[i], raw_waypoints[i + 1])
            for i in range(0, len(raw_waypoints), 2)
        ]

        self.kv = self.get_parameter("linear_gain").value
        self.kw = self.get_parameter("angular_gain").value

        self.max_v = (
            self.get_parameter("max_linear_speed").value
        )

        self.max_w = (
            self.get_parameter("max_angular_speed").value
        )

        self.tolerance = (
            self.get_parameter("goal_tolerance").value
        )

        self.tf_timeout = (
            self.get_parameter("tf_timeout").value
        )

        self.waypoint_index = 0
        self.finished = False

        # Velocity publisher
        self.cmd_pub = self.create_publisher(
            Twist,
            f"/{self.robot_name}/cmd_vel",
            10
        )

        # TF2 listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        # Control loop: 10 Hz simulation time
        self.timer = self.create_timer(
            0.1,
            self.control_loop
        )

        self.get_logger().info(
            f"Controller started for {self.robot_name}"
        )

        self.get_logger().info(
            f"Waypoints: {self.waypoints}"
        )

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

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def get_robot_pose(self):

        try:
            transform = self.tf_buffer.lookup_transform(
                "world",
                f"{self.robot_name}/base_footprint",
                Time()
            )

        except TransformException:
            return None

        # Reject stale transformations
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

    def control_loop(self):

        if self.finished:
            self.stop_robot()
            return

        pose = self.get_robot_pose()

        if pose is None:
            self.stop_robot()
            return

        x, y, yaw = pose

        goal_x, goal_y = self.waypoints[
            self.waypoint_index
        ]

        dx = goal_x - x
        dy = goal_y - y

        distance = math.hypot(dx, dy)

        # Check whether waypoint has been reached
        if distance <= self.tolerance:

            self.stop_robot()

            self.get_logger().info(
                f"{self.robot_name}: Reached waypoint "
                f"{self.waypoint_index + 1}/"
                f"{len(self.waypoints)} "
                f"at ({x:.3f}, {y:.3f})"
            )

            self.waypoint_index += 1

            if self.waypoint_index >= len(self.waypoints):

                self.finished = True

                self.get_logger().info(
                    f"{self.robot_name}: "
                    "All waypoints completed!"
                )

            return

        desired_heading = math.atan2(dy, dx)

        heading_error = self.wrap_angle(
            desired_heading - yaw
        )

        # Proportional controller
        linear_velocity = min(
            self.kv * distance,
            self.max_v
        )

        linear_velocity *= max(
            0.0,
            math.cos(heading_error)
        )

        angular_velocity = max(
            -self.max_w,
            min(
                self.max_w,
                self.kw * heading_error
            )
        )

        cmd = Twist()

        cmd.linear.x = linear_velocity
        cmd.angular.z = angular_velocity

        self.cmd_pub.publish(cmd)


def main(args=None):

    rclpy.init(args=args)

    node = WaypointController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.stop_robot()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
