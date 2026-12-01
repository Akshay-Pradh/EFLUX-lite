import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


package_dir = (
    Path.home() / "eflux_ws/src/eflux_ros2"
)

maps_dir = package_dir / "maps"

geometry = np.load(
    maps_dir / "geometry_map.npz"
)

with open(
    maps_dir / "stage3_trajectory.json"
) as f:

    trajectory = json.load(f)

path1 = np.array(trajectory["robot1"])

path2 = np.array(trajectory["robot2"])

fig, ax = plt.subplots(figsize=(14, 7))

ax.imshow(

    geometry["occupancy"],

    origin="lower",

    extent=[

        float(geometry["xmin"]),

        float(geometry["xmax"]),

        float(geometry["ymin"]),

        float(geometry["ymax"])
    ],

    cmap="Greys",

    alpha=0.65
)

ax.plot(

    path1[:, 0],

    path1[:, 1],

    "b.-",

    label="Robot 1",

    markersize=3
)

ax.plot(

    path2[:, 0],

    path2[:, 1],

    "r.--",

    label="Robot 2",

    markersize=3
)

for i in range(0, len(path1), 5):

    ax.plot(

        [path1[i, 0], path2[i, 0]],

        [path1[i, 1], path2[i, 1]],

        color="green",

        alpha=0.3,

        linewidth=0.8
    )

ax.scatter(

    [path1[0, 0], path2[0, 0]],

    [path1[0, 1], path2[0, 1]],

    color="green",

    s=60,

    label="Start"
)

ax.scatter(

    [path1[-1, 0], path2[-1, 0]],

    [path1[-1, 1], path2[-1, 1]],

    color="purple",

    s=60,

    label="Goal"
)

ax.set_title(
    "Gemini Autonomous Formation Trajectory"
)

ax.set_xlabel("X position (m)")

ax.set_ylabel("Y position (m)")

ax.set_aspect("equal")

ax.legend()

ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(

    maps_dir / "stage3_trajectory.png",

    dpi=200
)

plt.show()
