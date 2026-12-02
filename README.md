# EFLUX-Lite: LLM-Planned Elastic Formation Navigation in ROS 2

## Overview
A simplified ROS 2 implementation of [EFLUX](https://arxiv.org/abs/2607.12050) (Zhang et al., 2026), where an LLM decides how a robot formation should adapt to clutter. Two TurtleBot3 Burgers start side by side in a 20 × 8 m Gazebo world and must pass a 1.2 m corridor (**Preserve**), a central obstacle with 0.45 m passages on each side (**Reconfigure**: split and regroup), and a 0.45 m corridor (**Deform**: single file).

https://github.com/user-attachments/assets/bcea12ce-63ad-47c7-8c9d-0ccb523eb422

Planning runs offline:
1. **Geometric grounding:** parse the SDF world into an occupancy grid, clearance field, and corridor cross-sections
2. **A\*:** clearance-weighted path for the team's centroid
3. **Gemini Stages I–III:** scene interpretation → per-region strategy → synchronized waypoints for both robots
4. **Validator:** checks clearance and robot separation; failed plans go back to Gemini with the violations (up to 5 attempts)

A ROS 2 coordinator then executes the validated plan in Gazebo, with barrier synchronization at each waypoint. The LLM never computes geometry, and safety is guaranteed by the validator, not the LLM.

## Requirements
- Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic
- TurtleBot3 workspace built at `~/turtlebot3_ws` ([instructions](https://emanual.robotis.com/docs/en/platform/turtlebot3/quick-start/))
- A Gemini API key (only needed to generate new plans)

The workspace is assumed to be at `~/eflux_ws`, since some paths are hardcoded.

## Installation
```bash
mkdir -p ~/eflux_ws/src && cd ~/eflux_ws/src
git clone <REPO_URL> eflux_ros2
cd ~/eflux_ws
source /opt/ros/jazzy/setup.bash && source ~/turtlebot3_ws/install/setup.bash
rosdep install --from-paths src --ignore-src -r -y --rosdistro jazzy
colcon build --symlink-install
```

Create `~/eflux_ws/setup_eflux.sh` and source it in every terminal:
```bash
#!/bin/bash
source /opt/ros/jazzy/setup.bash
source "$HOME/turtlebot3_ws/install/setup.bash"
source "$HOME/eflux_ws/install/setup.bash"
export TURTLEBOT3_MODEL=burger
export GZ_SIM_RESOURCE_PATH="$(ros2 pkg prefix --share turtlebot3_gazebo)/models:$HOME/eflux_ws/src/eflux_ros2/models:${GZ_SIM_RESOURCE_PATH}"
```

Set up the planner's Python environment and API key:
```bash
cd ~/eflux_ws
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install google-genai python-dotenv
printf "GEMINI_API_KEY=YOUR_KEY\nGEMINI_MODEL=gemini-3.7-flash\n" > src/eflux_ros2/.env
python3 src/eflux_ros2/scripts/test_gemini.py   # prints JSON on success
```
`.env` is gitignored. Never commit your key.

## Usage

**1. Select a world** (`combined` is the main one; `swapped` exchanges the central obstacle and narrow corridor):
```bash
cd ~/eflux_ws/src/eflux_ros2
WORLD=combined
sed -i -E "s/(combined|swapped)\.sdf/${WORLD}.sdf/g" \
  eflux_ros2/geometric_grounding.py eflux_ros2/path_planner.py eflux_ros2/llm_planner.py
```

**2. Generate a plan** (skip this to reuse the saved one):
```bash
source ~/eflux_ws/setup_eflux.sh && source ~/eflux_ws/.venv/bin/activate
cd ~/eflux_ws/src/eflux_ros2 && mkdir -p maps results
python3 -m eflux_ros2.geometric_grounding
python3 -m eflux_ros2.path_planner
python3 -m eflux_ros2.llm_planner --stage all --max-attempts 5   # or --stage 1|2|3
python3 scripts/plot_llm_trajectory.py
```
This takes about 3–10 minutes. Check that `maps/stage3_trajectory.png` matches the selected world before executing.

**3. Launch Gazebo** (use `two_robot_swapped.launch.py` for the swapped world):
```bash
source ~/eflux_ws/setup_eflux.sh
ros2 launch eflux_ros2 two_robot.launch.py
```
Verify both robots with `gz model --list` and `ros2 topic echo /robot1/ground_truth --once`.

<details>
<summary>Manual spawn fallback (only if a robot is missing)</summary>

```bash
WORLD=combined
for i in 1 2; do y=$([ $i = 1 ] && echo 0.25 || echo -0.25)
  ros2 run ros_gz_sim create -world "$WORLD" -name robot$i -x -9.0 -y $y -z 0.01 \
    -file "$HOME/eflux_ws/src/eflux_ros2/models/robot$i/model.sdf"; done
# If the bridge isn't running:
ros2 run ros_gz_bridge parameter_bridge --ros-args \
  -p config_file:=$HOME/eflux_ws/src/eflux_ros2/config/bridge.yaml -p use_sim_time:=true
```
</details>

**4. Execute:**
```bash
source ~/eflux_ws/setup_eflux.sh
ros2 run eflux_ros2 formation_coordinator --ros-args -p use_sim_time:=true \
  -p goal_tolerance:=0.015 -p max_linear_speed:=0.10 \
  -p trajectory_file:=$HOME/eflux_ws/src/eflux_ros2/maps/stage3_trajectory.json
```
To repeat a trial, restart Gazebo and the coordinator. No new API calls are needed.

## Project Layout
```text
src/eflux_ros2/
  eflux_ros2/
    geometric_grounding.py    # SDF parsing, grids, clearance field, cross-sections
    path_planner.py           # Clearance-weighted A*
    llm_planner.py            # Gemini Stages I-III + validator retry loop
    waypoint_validator.py     # Clearance and separation checks
    formation_coordinator.py  # ROS 2 execution node + CSV logging
  prompts/      # Stage I-III system prompts
  worlds/       # combined.sdf, swapped.sdf
  models/       # robot1, robot2 SDFs
  launch/       # two_robot(_swapped).launch.py
  maps/         # Latest planning outputs (overwritten each run)
  results/      # Timestamped Gemini call logs and execution CSVs
```

## Reading the Outputs
- **`maps/stage3_trajectory.json`:** the plan to execute. It's safe to run when `validation.valid` is `true`, with clearance ≥ 0.17 m, separation ≥ 0.34 m, and asynchronous separation ≥ 0.44 m. The earlier stages' outputs are `stage1_scene.json` (region analysis) and `stage2_strategy.json` (per-region strategy).
- **`results/stage*_<time>.json`:** each Gemini call's prompt, response, time, and token usage.
- **`results/formation_<time>.csv`:** one row per control cycle (10 Hz): poses, centroid, separation, `formation_error` (actual vs. planned robot-to-robot vector), and each robot's distance to its waypoint. A run is complete when `waypoint_index` reaches the plan length. Brief `formation_error` spikes during split and merge are expected, because one robot waits at the waypoint for the other.

## Results
In the `combined` world, Gemini chose **Preserve → split around the obstacle → single file → restore**.

![Stage III trajectory](src/eflux_ros2/maps/stage3_trajectory.png)

- **Planning:** about 4.5 min and 127k tokens in total. The 94-waypoint plan passed validation on the first attempt (min clearance 0.225 m, min separation 0.50 m).
- **Execution:** completed in 386 s of simulated time. Both robots ended within 0.015 m of their goals, minimum separation was 0.50 m, and there were no emergency stops. Executed path length was within 0.6% of the plan.

See the final report for the full analysis.

## Known Limitations
- The workspace path and world filename are hardcoded, and planning outputs reuse the same filenames, so always check that the plan matches the running world.
- `experiments/swapped_shared/` was planned on the `combined` geometry, not `swapped.sdf`.
- Planning takes minutes, so it runs offline only.
- Execution is slow (~0.06 m/s) because of barrier synchronization.
- Gemini model availability depends on your account.

## Reference
J. Zhang et al., "EFLUX: Elastic Multi-Robot Formation Navigation and Adaptation with Agentic LLMs," arXiv:2607.12050, 2026.

**Authors:** Akshay Pradhan and Will Sammons, ECE 591 Advanced Robotics, NC State University
