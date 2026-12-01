#!/usr/bin/env python3

import math
import json

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from eflux_ros2.geometric_grounding import (
    GeometricGrounding
)

from eflux_ros2.waypoint_validator import (
    WaypointValidator
)


class FormationTrajectory:

    def __init__(self):

        self.robot1 = []
        self.robot2 = []
        self.phases = []

    def add(self, p1, p2, phase):

        self.robot1.append(tuple(p1))
        self.robot2.append(tuple(p2))
        self.phases.append(phase)

    def generate(self):

        # ==============================
        # Phase 1: Preserve
        # ==============================

        self.add(
            (-9.0, 0.25),
            (-9.0, -0.25),
            "start"
        )

        for x in [-7.0, -5.0, -3.0]:

            self.add(
                (x, 0.25),
                (x, -0.25),
                "preserve"
            )

        # ==============================
        # Phase 2: Deform
        # ==============================

        # Robot 1 moves ahead while
        # robot 2 remains stationary.

        self.add(
            (-2.2, 0.25),
            (-3.0, -0.25),
            "stagger"
        )

        # Both align with corridor center.

        self.add(
            (-2.2, 0.0),
            (-3.0, 0.0),
            "deform"
        )

        # ==============================
        # Phase 3: Single-file navigation
        # ==============================

        leader_start = -2.2
        leader_end = 2.3

        separation = 0.8
        spacing = 0.25

        steps = math.ceil(
            (leader_end - leader_start)
            / spacing
        )

        for i in range(1, steps + 1):

            x = (
                leader_start
                + i / steps
                * (leader_end - leader_start)
            )

            self.add(
                (x, 0.0),
                (x - separation, 0.0),
                "single_file"
            )

        # ==============================
        # Phase 4: Restore formation
        # ==============================

        # Both robots have cleared the
        # orange obstacle before turning.

        self.add(
            (2.3, 0.25),
            (1.5, -0.25),
            "restore_lateral"
        )

        # Robot 2 catches up.

        self.add(
            (2.3, 0.25),
            (2.3, -0.25),
            "restore_parallel"
        )

        # ==============================
        # Phase 5: Reconfigure
        # ==============================

        # Move to the staging area
        # before the purple obstacle.

        self.add(
            (3.5, 0.25),
            (3.5, -0.25),
            "approach_split"
        )

        # Split into upper/lower routes.

        self.add(
            (3.5, 3.775),
            (3.5, -3.775),
            "split"
        )

        # Pass around the obstacle.

        self.add(
            (6.5, 3.775),
            (6.5, -3.775),
            "bypass"
        )

        # ==============================
        # Phase 6: Merge
        # ==============================

        self.add(
            (6.5, 0.25),
            (6.5, -0.25),
            "merge"
        )

        # ==============================
        # Phase 7: Final preserve
        # ==============================

        self.add(
            (7.5, 0.25),
            (7.5, -0.25),
            "preserve"
        )

        self.add(
            (9.0, 0.25),
            (9.0, -0.25),
            "goal"
        )

    def save(self, output_file, validation):

        data = {
            "robot1": self.robot1,
            "robot2": self.robot2,
            "phases": self.phases,
            "validation": validation
        }

        with open(output_file, "w") as f:

            json.dump(data, f, indent=2)

    def visualize(self, geometry, output_file):

        fig, ax = plt.subplots(
            figsize=(15, 7)
        )

        ax.imshow(
            geometry.occupancy,
            origin="lower",
            extent=[
                geometry.xmin,
                geometry.xmax,
                geometry.ymin,
                geometry.ymax
            ],
            cmap="gray_r"
        )

        p1 = np.asarray(self.robot1)
        p2 = np.asarray(self.robot2)

        ax.plot(
            p1[:, 0],
            p1[:, 1],
            "b-o",
            markersize=3,
            label="Robot 1"
        )

        ax.plot(
            p2[:, 0],
            p2[:, 1],
            "r-o",
            markersize=3,
            label="Robot 2"
        )

        # Draw formation vectors at
        # synchronized waypoints.

        for a, b in zip(
            self.robot1,
            self.robot2
        ):

            ax.plot(
                [a[0], b[0]],
                [a[1], b[1]],
                color="gray",
                linestyle="--",
                alpha=0.3
            )

        ax.set_title(
            "Complete Formation Trajectory"
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        ax.set_aspect("equal")
        ax.legend()
        ax.grid(alpha=0.2)

        plt.tight_layout()

        plt.savefig(
            output_file,
            dpi=200
        )

        plt.show()


def main():

    package_dir = (
        Path.home()
        / "eflux_ws/src/eflux_ros2"
    )

    maps_dir = package_dir / "maps"

    maps_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    geometry = GeometricGrounding(
        package_dir / "worlds/combined.sdf"
    )

    validator = WaypointValidator(
        geometry
    )

    trajectory = FormationTrajectory()

    trajectory.generate()

    result = validator.validate_asynchronous(
        trajectory.robot1,
        trajectory.robot2
    )

    print("\nTrajectory validation")

    print("Valid:", result["valid"])

    print(
        "Number of waypoints:",
        len(trajectory.robot1)
    )

    print(
        "Minimum obstacle clearance:",
        result["minimum_obstacle_clearance"]
    )

    print(
        "Minimum synchronized separation:",
        result["minimum_robot_separation"]
    )

    print(
        "Minimum asynchronous separation:",
        result["minimum_asynchronous_separation"]
    )

    print(
        "Violation count:",
        result["violation_count"]
    )

    if not result["valid"]:

        print(
            json.dumps(
                result["violations"][:10],
                indent=2
            )
        )

        raise RuntimeError(
            "Formation trajectory failed validation"
        )

    trajectory.save(
        maps_dir / "formation_trajectory.json",
        result
    )

    print("\nValidated formation trajectory saved.")

    trajectory.visualize(
        geometry,
        maps_dir / "formation_trajectory.png"
    )


if __name__ == "__main__":

    main()
