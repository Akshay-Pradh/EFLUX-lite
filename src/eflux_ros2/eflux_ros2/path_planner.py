#!/usr/bin/env python3

import math
import heapq
import json

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from eflux_ros2.geometric_grounding import (
    GeometricGrounding
)


class AStarPlanner:

    def __init__(
        self,
        geometry,
        clearance_weight=0.5,
        clearance_scale=0.25
    ):

        self.geometry = geometry

        self.resolution = geometry.resolution

        self.clearance_weight = clearance_weight
        self.clearance_scale = clearance_scale

        self.nx = geometry.nx
        self.ny = geometry.ny

        # Construct grid using exact geometric
        # clearance at each cell center.
        self.clearance_grid = np.zeros(
            (self.ny, self.nx)
        )

        for iy in range(self.ny):
            for ix in range(self.nx):

                x, y = self.grid_to_world(
                    (ix, iy)
                )

                self.clearance_grid[iy, ix] = (
                    geometry.obstacle_clearance(x, y)
                )

        self.blocked = (
            self.clearance_grid
            < geometry.clearance
        )

        # Eight-connected grid
        self.neighbors = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1)
        ]

    # ==============================
    # Coordinate conversion
    # ==============================

    def world_to_grid(self, point):

        x, y = point

        ix = math.floor(
            (x - self.geometry.xmin)
            / self.resolution
        )

        iy = math.floor(
            (y - self.geometry.ymin)
            / self.resolution
        )

        return ix, iy

    def grid_to_world(self, cell):

        ix, iy = cell

        x = (
            self.geometry.xmin
            + (ix + 0.5) * self.resolution
        )

        y = (
            self.geometry.ymin
            + (iy + 0.5) * self.resolution
        )

        return float(x), float(y)

    def is_free(self, cell):

        ix, iy = cell

        if not (
            0 <= ix < self.nx
            and 0 <= iy < self.ny
        ):
            return False

        return not self.blocked[iy, ix]

    # ==============================
    # Segment safety
    # ==============================

    def segment_is_safe(self, a, b):

        length = math.dist(a, b)

        samples = max(
            1,
            math.ceil(length / 0.01)
        )

        required = (
            self.geometry.clearance
            + length / (2 * samples)
        )

        for i in range(samples + 1):

            t = i / samples

            x = a[0] + t * (b[0] - a[0])
            y = a[1] + t * (b[1] - a[1])

            if (
                self.geometry.obstacle_clearance(x, y)
                < required
            ):
                return False

        return True

    # ==============================
    # A* heuristic and movement cost
    # ==============================

    def heuristic(self, cell, goal):

        return (
            math.dist(cell, goal)
            * self.resolution
        )

    def movement_cost(self, current, neighbor):

        ix, iy = neighbor

        step_distance = (
            math.dist(current, neighbor)
            * self.resolution
        )

        clearance = self.clearance_grid[iy, ix]

        penalty = (
            self.clearance_weight
            * math.exp(
                -clearance
                / self.clearance_scale
            )
        )

        return step_distance * (1.0 + penalty)

    # ==============================
    # A* path search
    # ==============================

    def plan(self, start_world, goal_world):

        start = self.world_to_grid(start_world)
        goal = self.world_to_grid(goal_world)

        if not self.is_free(start):
            raise ValueError(
                "Start cell is occupied"
            )

        if not self.is_free(goal):
            raise ValueError(
                "Goal cell is occupied"
            )

        if not self.segment_is_safe(
            start_world,
            self.grid_to_world(start)
        ):
            raise ValueError(
                "Start connection is unsafe"
            )

        if not self.segment_is_safe(
            self.grid_to_world(goal),
            goal_world
        ):
            raise ValueError(
                "Goal connection is unsafe"
            )

        open_set = []

        heapq.heappush(
            open_set,
            (self.heuristic(start, goal), 0.0, start)
        )

        came_from = {}

        g_score = {
            start: 0.0
        }

        expanded = 0

        while open_set:

            _, current_g, current = (
                heapq.heappop(open_set)
            )

            if current_g > g_score[current]:
                continue

            expanded += 1

            if current == goal:

                cells = self.reconstruct_path(
                    came_from,
                    current
                )

                path = [
                    self.grid_to_world(cell)
                    for cell in cells
                ]

                path.insert(0, start_world)
                path.append(goal_world)

                print(
                    f"A* expanded {expanded} cells"
                )

                return path

            cx, cy = current

            for dx, dy in self.neighbors:

                neighbor = (
                    cx + dx,
                    cy + dy
                )

                if not self.is_free(neighbor):
                    continue

                # Prevent diagonal corner cutting.
                if dx != 0 and dy != 0:

                    if not self.is_free(
                        (cx + dx, cy)
                    ):
                        continue

                    if not self.is_free(
                        (cx, cy + dy)
                    ):
                        continue

                # Check continuous segment clearance.
                if not self.segment_is_safe(
                    self.grid_to_world(current),
                    self.grid_to_world(neighbor)
                ):
                    continue

                tentative_g = (
                    current_g
                    + self.movement_cost(
                        current,
                        neighbor
                    )
                )

                if tentative_g < g_score.get(
                    neighbor,
                    float("inf")
                ):

                    came_from[neighbor] = current

                    g_score[neighbor] = tentative_g

                    f_score = (
                        tentative_g
                        + self.heuristic(
                            neighbor,
                            goal
                        )
                    )

                    heapq.heappush(
                        open_set,
                        (
                            f_score,
                            tentative_g,
                            neighbor
                        )
                    )

        raise RuntimeError(
            "A* could not find a safe path"
        )

    @staticmethod
    def reconstruct_path(came_from, current):

        path = [current]

        while current in came_from:

            current = came_from[current]

            path.append(current)

        path.reverse()

        return path

    # ==============================
    # Path simplification
    # ==============================

    def simplify_path(self, path):

        if len(path) <= 2:
            return path

        simplified = [path[0]]

        anchor = 0

        while anchor < len(path) - 1:

            candidate = len(path) - 1

            while candidate > anchor + 1:

                if self.segment_is_safe(
                    path[anchor],
                    path[candidate]
                ):
                    break

                candidate -= 1

            if not self.segment_is_safe(
                path[anchor],
                path[candidate]
            ):
                raise RuntimeError(
                    "Unsafe simplified segment"
                )

            simplified.append(path[candidate])

            anchor = candidate

        return simplified

    # ==============================
    # Uniform waypoint spacing
    # ==============================

    @staticmethod
    def resample_path(path, spacing=0.25):

        result = [path[0]]

        for a, b in zip(path[:-1], path[1:]):

            length = math.dist(a, b)

            if length < 1e-9:
                continue

            steps = max(
                1,
                math.ceil(length / spacing)
            )

            for i in range(1, steps + 1):

                t = i / steps

                result.append((
                    a[0] + t * (b[0] - a[0]),
                    a[1] + t * (b[1] - a[1])
                ))

        return result

    @staticmethod
    def path_length(path):

        return sum(
            math.dist(a, b)
            for a, b in zip(
                path[:-1],
                path[1:]
            )
        )

    # ==============================
    # Extract path geometry
    # ==============================

    def analyze_path(self, path):

        analysis = []

        for i, point in enumerate(path):

            x, y = point

            clearance = (
                self.geometry.obstacle_clearance(x, y)
            )

            corridors = (
                self.geometry.corridor_intervals(x)
            )

            current_corridor = None

            for corridor in corridors:

                if (
                    corridor["ymin"]
                    <= y
                    <= corridor["ymax"]
                ):

                    current_corridor = corridor
                    break

            analysis.append({
                "index": i,
                "x": float(x),
                "y": float(y),
                "obstacle_clearance":
                    float(clearance),
                "current_corridor":
                    current_corridor,
                "available_corridors":
                    corridors
            })

        return analysis

    # ==============================
    # Visualization
    # ==============================

    def visualize(
        self,
        raw_path,
        simplified_path,
        output_file
    ):

        extent = [
            self.geometry.xmin,
            self.geometry.xmax,
            self.geometry.ymin,
            self.geometry.ymax
        ]

        fig, ax = plt.subplots(
            figsize=(14, 6)
        )

        ax.imshow(
            self.geometry.occupancy,
            origin="lower",
            extent=extent,
            cmap="gray_r",
            interpolation="nearest"
        )

        ax.contour(
            self.geometry.x_values,
            self.geometry.y_values,
            self.clearance_grid,
            levels=[self.geometry.clearance],
            colors=["orange"],
            linewidths=0.8
        )

        raw = np.asarray(raw_path)

        simple = np.asarray(
            simplified_path
        )

        ax.plot(
            raw[:, 0],
            raw[:, 1],
            "b--",
            linewidth=1.2,
            label="Raw A* path"
        )

        ax.plot(
            simple[:, 0],
            simple[:, 1],
            "g-o",
            linewidth=2,
            markersize=4,
            label="Simplified path"
        )

        ax.scatter(
            raw[0, 0],
            raw[0, 1],
            color="blue",
            s=70,
            label="Start"
        )

        ax.scatter(
            raw[-1, 0],
            raw[-1, 1],
            color="red",
            s=70,
            label="Goal"
        )

        ax.set_title(
            "EFLUX A* Reference Path"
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
        package_dir / "worlds/swapped.sdf"
    )

    planner = AStarPlanner(geometry)

    start = (-9.0, 0.0)
    goal = (9.0, 0.0)

    raw_path = planner.plan(
        start,
        goal
    )

    simplified_path = planner.simplify_path(
        raw_path
    )

    reference_path = planner.resample_path(
        simplified_path,
        spacing=0.25
    )

    path_analysis = planner.analyze_path(
        reference_path
    )

    data = {
        "start": start,
        "goal": goal,
        "grid_resolution":
            geometry.resolution,
        "raw_path_length":
            planner.path_length(raw_path),
        "simplified_path_length":
            planner.path_length(simplified_path),
        "raw_path": raw_path,
        "simplified_path": simplified_path,
        "reference_path": reference_path,
        "path_analysis": path_analysis
    }

    output_file = (
        maps_dir / "reference_path.json"
    )

    with open(output_file, "w") as f:

        json.dump(
            data,
            f,
            indent=2
        )

    print("\nA* planning complete")

    print(
        f"Raw waypoints: {len(raw_path)}"
    )

    print(
        f"Simplified waypoints: "
        f"{len(simplified_path)}"
    )

    print(
        f"Reference waypoints: "
        f"{len(reference_path)}"
    )

    print(
        f"Raw path length: "
        f"{planner.path_length(raw_path):.3f} m"
    )

    print(
        f"Simplified path length: "
        f"{planner.path_length(simplified_path):.3f} m"
    )

    print("\nSimplified path:")

    for i, (x, y) in enumerate(
        simplified_path
    ):

        print(
            f"WP {i}: ({x:.3f}, {y:.3f})"
        )

    print(f"\nSaved to {output_file}")

    planner.visualize(
        raw_path,
        simplified_path,
        maps_dir / "astar_path.png"
    )


if __name__ == "__main__":

    main()
