#!/usr/bin/env python3

import math
import json
import xml.etree.ElementTree as ET

from pathlib import Path
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import distance_transform_edt


@dataclass
class Obstacle:

    name: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def distance(self, x, y):

        dx = max(
            self.xmin - x,
            0.0,
            x - self.xmax
        )

        dy = max(
            self.ymin - y,
            0.0,
            y - self.ymax
        )

        return math.hypot(dx, dy)


class GeometricGrounding:

    def __init__(
        self,
        world_file,
        resolution=0.05,
        robot_radius=0.12,
        safety_margin=0.05
    ):

        self.world_file = Path(world_file)

        self.resolution = resolution
        self.robot_radius = robot_radius
        self.safety_margin = safety_margin

        self.clearance = (
            robot_radius + safety_margin
        )

        self.xmin = -10.0
        self.xmax = 10.0

        self.ymin = -4.0
        self.ymax = 4.0

        self.obstacles = []

        self.load_obstacles()

        self.create_occupancy_grid()

    # ==============================
    # Extract obstacle geometry
    # ==============================

    def load_obstacles(self):

        tree = ET.parse(self.world_file)
        root = tree.getroot()

        world = root.find("world")

        if world is None:
            raise ValueError("No world found in SDF")

        for model in world.findall("model"):

            name = model.attrib.get(
                "name", "unnamed"
            )

            static = model.findtext(
                "static", "false"
            ).strip().lower()

            if static not in ("true", "1"):
                continue

            model_pose = self.read_pose(model)

            self.check_rotation(model_pose)

            for link in model.findall("link"):

                link_pose = self.read_pose(link)

                self.check_rotation(link_pose)

                for collision in link.findall(
                    "collision"
                ):

                    box = collision.find(
                        "geometry/box/size"
                    )

                    if box is None:
                        continue

                    collision_pose = self.read_pose(
                        collision
                    )

                    self.check_rotation(
                        collision_pose
                    )

                    sx, sy, sz = map(
                        float, box.text.split()
                    )

                    x = (
                        model_pose[0]
                        + link_pose[0]
                        + collision_pose[0]
                    )

                    y = (
                        model_pose[1]
                        + link_pose[1]
                        + collision_pose[1]
                    )

                    z = (
                        model_pose[2]
                        + link_pose[2]
                        + collision_pose[2]
                    )

                    # Ignore boxes entirely below
                    # the floor or above robot height.
                    if z + sz / 2 <= 0.0:
                        continue

                    if z - sz / 2 >= 0.25:
                        continue

                    obstacle = Obstacle(
                        name=name,
                        xmin=x - sx / 2,
                        xmax=x + sx / 2,
                        ymin=y - sy / 2,
                        ymax=y + sy / 2
                    )

                    self.obstacles.append(obstacle)

        print(
            f"Loaded {len(self.obstacles)} "
            "box obstacles"
        )

    @staticmethod
    def read_pose(element):

        pose = element.find("pose")

        if pose is None:
            return [0.0] * 6

        if pose.get("relative_to"):
            raise ValueError(
                "Custom relative_to frames "
                "are not supported"
            )

        values = list(
            map(float, pose.text.split())
        )

        if len(values) != 6:
            raise ValueError(
                "Expected six-element SDF pose"
            )

        return values

    @staticmethod
    def check_rotation(pose):

        if any(
            abs(a) > 1e-8 for a in pose[3:]
        ):
            raise ValueError(
                "Rotated obstacles are not "
                "supported by this version"
            )

    # ==============================
    # Occupancy grid
    # ==============================

    def create_occupancy_grid(self):

        self.nx = int(round(
            (self.xmax - self.xmin)
            / self.resolution
        ))

        self.ny = int(round(
            (self.ymax - self.ymin)
            / self.resolution
        ))

        self.x_values = (
            self.xmin
            + (np.arange(self.nx) + 0.5)
            * self.resolution
        )

        self.y_values = (
            self.ymin
            + (np.arange(self.ny) + 0.5)
            * self.resolution
        )

        X, Y = np.meshgrid(
            self.x_values,
            self.y_values
        )

        self.occupancy = np.zeros(
            (self.ny, self.nx),
            dtype=bool
        )

        half_cell = self.resolution / 2

        for obs in self.obstacles:

            mask = (
                (X >= obs.xmin - half_cell)
                & (X <= obs.xmax + half_cell)
                & (Y >= obs.ymin - half_cell)
                & (Y <= obs.ymax + half_cell)
            )

            self.occupancy |= mask

        # Treat map boundaries as occupied.
        self.occupancy[0, :] = True
        self.occupancy[-1, :] = True
        self.occupancy[:, 0] = True
        self.occupancy[:, -1] = True

        # Distance from occupied cells, in meters.
        self.distance_field = (
            distance_transform_edt(
                ~self.occupancy
            ) * self.resolution
        )

        # Conservative grid inflation.
        self.inflated_grid = (
            self.distance_field
            <= self.clearance
            + self.resolution / math.sqrt(2)
        )

        print(
            f"Occupancy grid: "
            f"{self.nx} x {self.ny}"
        )

    # ==============================
    # Exact geometric clearance
    # ==============================

    def obstacle_clearance(self, x, y):

        boundary_distance = min(
            x - self.xmin,
            self.xmax - x,
            y - self.ymin,
            self.ymax - y
        )

        distances = [
            obs.distance(x, y)
            for obs in self.obstacles
        ]

        return min(
            [boundary_distance] + distances
        )

    def point_is_safe(self, x, y):

        return (
            self.obstacle_clearance(x, y)
            >= self.clearance
        )

    # ==============================
    # Corridor width analysis
    # ==============================

    def corridor_intervals(self, x):

        blocked = []

        for obs in self.obstacles:

            if obs.xmin <= x <= obs.xmax:

                low = max(
                    self.ymin, obs.ymin
                )

                high = min(
                    self.ymax, obs.ymax
                )

                if high > low:
                    blocked.append((low, high))

        blocked.sort()

        merged = []

        for low, high in blocked:

            if not merged:
                merged.append([low, high])

            elif low <= merged[-1][1]:

                merged[-1][1] = max(
                    merged[-1][1], high
                )

            else:
                merged.append([low, high])

        free = []
        cursor = self.ymin

        for low, high in merged:

            if low > cursor:
                free.append((cursor, low))

            cursor = max(cursor, high)

        if cursor < self.ymax:
            free.append((cursor, self.ymax))

        return [
            {
                "ymin": low,
                "ymax": high,
                "width": high - low,
                "center_y": (low + high) / 2
            }
            for low, high in free
        ]

    # ==============================
    # Save map and geometry
    # ==============================

    def save(self, output_dir):

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            output_dir / "geometry_map.npz",
            occupancy=self.occupancy,
            inflated=self.inflated_grid,
            distance_field=self.distance_field,
            resolution=self.resolution,
            xmin=self.xmin,
            xmax=self.xmax,
            ymin=self.ymin,
            ymax=self.ymax
        )

        data = {
            "world_bounds": {
                "xmin": self.xmin,
                "xmax": self.xmax,
                "ymin": self.ymin,
                "ymax": self.ymax
            },
            "robot_radius": self.robot_radius,
            "safety_margin": self.safety_margin,
            "required_clearance": self.clearance,
            "obstacles": [
                vars(obs)
                for obs in self.obstacles
            ],
            "cross_sections": [
                {
                    "x": float(x),
                    "free_intervals":
                        self.corridor_intervals(x)
                }
                for x in np.arange(
                    -9.5, 10.0, 0.5
                )
            ]
        }

        with open(
            output_dir / "geometry.json", "w"
        ) as f:

            json.dump(data, f, indent=2)

        print(f"Saved geometry to {output_dir}")

    # ==============================
    # Visualization
    # ==============================

    def visualize(self, output_dir):

        extent = [
            self.xmin,
            self.xmax,
            self.ymin,
            self.ymax
        ]

        fig, axes = plt.subplots(
            3, 1, figsize=(12, 10)
        )

        axes[0].imshow(
            self.occupancy,
            origin="lower",
            extent=extent,
            cmap="gray_r",
            interpolation="nearest"
        )

        axes[0].set_title(
            "Raw occupancy grid"
        )

        axes[1].imshow(
            self.inflated_grid,
            origin="lower",
            extent=extent,
            cmap="gray_r",
            interpolation="nearest"
        )

        axes[1].set_title(
            "Inflated occupancy grid"
        )

        im = axes[2].imshow(
            self.distance_field,
            origin="lower",
            extent=extent,
            cmap="viridis"
        )

        axes[2].set_title(
            "Obstacle distance field"
        )

        fig.colorbar(
            im,
            ax=axes[2],
            label="Distance (m)"
        )

        for ax in axes:

            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_aspect("equal")

        plt.tight_layout()

        plt.savefig(
            Path(output_dir)
            / "geometric_grounding.png",
            dpi=200
        )

        plt.show()


def main():

    package_dir = (
        Path.home()
        / "eflux_ws/src/eflux_ros2"
    )

    geometry = GeometricGrounding(
        package_dir / "worlds/swapped.sdf"
    )

    for x in [-5.0, 0.0, 5.0]:

        print(f"\nCross-section at x={x} m")

        for corridor in geometry.corridor_intervals(x):

            print(
                f"  Y interval: "
                f"[{corridor['ymin']:.3f}, "
                f"{corridor['ymax']:.3f}] m"
                f" | Width: "
                f"{corridor['width']:.3f} m"
            )

    geometry.save(
        package_dir / "maps"
    )

    geometry.visualize(
        package_dir / "maps"
    )


if __name__ == "__main__":

    main()
