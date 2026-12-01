#!/usr/bin/env python3

import math
import json

from pathlib import Path

from eflux_ros2.geometric_grounding import (
    GeometricGrounding
)


class WaypointValidator:

    def __init__(
        self,
        geometry,
        minimum_separation=0.34,
        sample_resolution=0.02
    ):

        self.geometry = geometry

        self.minimum_separation = (
            minimum_separation
        )

        self.sample_resolution = (
            sample_resolution
        )

    @staticmethod
    def interpolate(a, b, t):

        return (
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1])
        )

    
    @staticmethod
    def point_segment_distance(p, a, b):

        dx = b[0] - a[0]
        dy = b[1] - a[1]

        length_squared = dx * dx + dy * dy

        if length_squared < 1e-12:
            return math.dist(p, a)

        t = (
            (p[0] - a[0]) * dx
            + (p[1] - a[1]) * dy
        ) / length_squared

        t = max(0.0, min(1.0, t))

        closest = (
            a[0] + t * dx,
            a[1] + t * dy
        )

        return math.dist(p, closest)

    @staticmethod
    def segments_intersect(a, b, c, d):

        def cross(p, q, r):
            return (
                (q[0] - p[0]) * (r[1] - p[1])
                - (q[1] - p[1]) * (r[0] - p[0])
            )

        def on_segment(p, q, r):
            return (
                min(p[0], r[0]) - 1e-9
                <= q[0]
                <= max(p[0], r[0]) + 1e-9
                and
                min(p[1], r[1]) - 1e-9
                <= q[1]
                <= max(p[1], r[1]) + 1e-9
            )

        o1 = cross(a, b, c)
        o2 = cross(a, b, d)
        o3 = cross(c, d, a)
        o4 = cross(c, d, b)

        if o1 * o2 < 0 and o3 * o4 < 0:
            return True

        if abs(o1) < 1e-9 and on_segment(a, c, b):
            return True

        if abs(o2) < 1e-9 and on_segment(a, d, b):
            return True

        if abs(o3) < 1e-9 and on_segment(c, a, d):
            return True

        if abs(o4) < 1e-9 and on_segment(c, b, d):
            return True

        return False

    def segment_distance(self, a, b, c, d):

        if self.segments_intersect(a, b, c, d):
            return 0.0

        return min(
            self.point_segment_distance(a, c, d),
            self.point_segment_distance(b, c, d),
            self.point_segment_distance(c, a, b),
            self.point_segment_distance(d, a, b)
        )

    def validate_asynchronous(
        self, path1, path2, tracking_margin=0.05
    ):

        result = self.validate(path1, path2)

        if len(path1) != len(path2) or len(path1) < 2:
            return result

        violations = result["violations"]

        minimum_async_separation = float("inf")

        required_separation = (
            self.minimum_separation
            + 2 * tracking_margin
        )

        for i in range(len(path1) - 1):

            distance = self.segment_distance(
                path1[i],
                path1[i + 1],
                path2[i],
                path2[i + 1]
            )

            minimum_async_separation = min(
                minimum_async_separation,
                distance
            )

            if distance < required_separation - 1e-9:

                violations.append({
                    "type": "asynchronous_separation",
                    "segment": i,
                    "separation": distance,
                    "required": required_separation
                })

        result["valid"] = len(violations) == 0

        result["violation_count"] = len(violations)

        result["minimum_asynchronous_separation"] = (
            minimum_async_separation
        )

        return result


    def validate(self, path1, path2):

        violations = []

        minimum_clearance = float("inf")
        minimum_separation = float("inf")

        if len(path1) != len(path2):

            return {
                "valid": False,
                "violations": [
                    "Waypoint counts do not match"
                ]
            }

        if len(path1) < 2:

            return {
                "valid": False,
                "violations": [
                    "At least two waypoints required"
                ]
            }

        for i in range(len(path1) - 1):

            a1 = path1[i]
            b1 = path1[i + 1]

            a2 = path2[i]
            b2 = path2[i + 1]

            segment_length = max(
                math.dist(a1, b1),
                math.dist(a2, b2)
            )

            samples = max(
                1,
                math.ceil(
                    segment_length
                    / self.sample_resolution
                )
            )

            # Additional clearance accounts for
            # motion between sampled points.
            required_clearance = (
                self.geometry.clearance
                + segment_length / (2 * samples)
            )

            for j in range(samples + 1):

                t = j / samples

                p1 = self.interpolate(a1, b1, t)
                p2 = self.interpolate(a2, b2, t)

                for name, point in [
                    ("robot1", p1),
                    ("robot2", p2)
                ]:

                    clearance = (
                        self.geometry.obstacle_clearance(
                            *point
                        )
                    )

                    minimum_clearance = min(
                        minimum_clearance,
                        clearance
                    )

                    if clearance < required_clearance:

                        violations.append({
                            "type": "obstacle_clearance",
                            "robot": name,
                            "segment": i,
                            "position": point,
                            "clearance": clearance,
                            "required":
                                required_clearance
                        })

                separation = math.dist(p1, p2)

                minimum_separation = min(
                    minimum_separation,
                    separation
                )

                # Both robots can move between
                # consecutive samples.
                required_separation = (
                    self.minimum_separation
                    + segment_length / samples
                )

                if separation < required_separation:

                    violations.append({
                        "type": "robot_separation",
                        "segment": i,
                        "robot1": p1,
                        "robot2": p2,
                        "separation": separation,
                        "required":
                            required_separation
                    })

        return {
            "valid": len(violations) == 0,
            "minimum_obstacle_clearance":
                minimum_clearance,
            "minimum_robot_separation":
                minimum_separation,
            "violation_count": len(violations),
            "violations": violations
        }


def main():

    package_dir = (
        Path.home()
        / "eflux_ws/src/eflux_ros2"
    )

    geometry = GeometricGrounding(
        package_dir / "worlds/combined.sdf"
    )

    validator = WaypointValidator(geometry)

    # Known preserve trajectory
    robot1 = [
        (-9.0, 0.25),
        (-7.0, 0.25),
        (-5.0, 0.25),
        (-3.0, 0.25),
        (-2.0, 0.25)
    ]

    robot2 = [
        (-9.0, -0.25),
        (-7.0, -0.25),
        (-5.0, -0.25),
        (-3.0, -0.25),
        (-2.0, -0.25)
    ]

    result = validator.validate(
        robot1, robot2
    )

    print(json.dumps(result, indent=2))

    # Intentionally invalid trajectory:
    # preserve formation through narrow corridor.
    robot1.append((2.0, 0.25))
    robot2.append((2.0, -0.25))

    result = validator.validate(
        robot1, robot2
    )

    print("\nInvalid trajectory test:")

    print("Valid:", result["valid"])

    print(
        "Violations:",
        result["violation_count"]
    )

    print(
        json.dumps(
            result["violations"][:3],
            indent=2
        )
    )


if __name__ == "__main__":

    main()
