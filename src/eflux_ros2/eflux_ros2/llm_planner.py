#!/usr/bin/env python3
import random

from google.genai import errors
import math

from eflux_ros2.geometric_grounding import GeometricGrounding

from eflux_ros2.waypoint_validator import WaypointValidator
import argparse
import os
import json
import time

from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types


class LLMPlanner:

    def __init__(self):

        # ======================================
        # Project directories
        # ======================================

        self.package_dir = (
            Path.home()
            / "eflux_ws/src/eflux_ros2"
        )

        self.maps_dir = self.package_dir / "maps"
        self.prompts_dir = self.package_dir / "prompts"
        self.results_dir = self.package_dir / "results"

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ======================================
        # Gemini API configuration
        # ======================================

        load_dotenv(
            self.package_dir / ".env"
        )

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:

            raise RuntimeError(
                "GEMINI_API_KEY not found in .env"
            )

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )

        self.client = genai.Client(
            api_key=api_key
        )

        # ======================================
        # Robot constraints
        # ======================================

        self.robot_radius = 0.12

        self.safety_margin = 0.05

        self.nominal_separation = 0.50

        self.minimum_separation = 0.34

        self.single_file_separation = 0.80

        self.single_robot_width = (
            2 * (
                self.robot_radius
                + self.safety_margin
            )
        )

        self.formation_width = (
            self.nominal_separation
            + self.single_robot_width
        )

    # ==========================================
    # Load JSON files
    # ==========================================

    def load_json(self, file_path):

        with open(file_path, "r") as f:

            return json.load(f)

    # ==========================================
    # Load system prompts
    # ==========================================

    def load_prompt(self, filename):

        with open(
            self.prompts_dir / filename,
            "r"
        ) as f:

            return f.read()

    # ==========================================
    # Construct Stage I input
    # ==========================================

    def build_scene_input(self):

        geometry = self.load_json(
            self.maps_dir / "geometry.json"
        )

        reference = self.load_json(
            self.maps_dir / "reference_path.json"
        )

        scene = {

            "environment": geometry,

            "reference_path": {

                "start": reference["start"],

                "goal": reference["goal"],

                "waypoints":
                    reference["reference_path"],

                "path_analysis":
                    reference["path_analysis"]
            },

            "robot_constraints": {

                "number_of_robots": 2,

                "robot_radius":
                    self.robot_radius,

                "safety_margin":
                    self.safety_margin,

                "minimum_robot_width":
                    self.single_robot_width,

                "minimum_robot_separation":
                    self.minimum_separation,

                "nominal_formation_separation":
                    self.nominal_separation,

                "nominal_formation_width":
                    self.formation_width,

                "nominal_single_file_separation":
                    self.single_file_separation
            },

            "initial_formation": {

                "type": "side_by_side",

                "robot1": [-9.0, 0.25],

                "robot2": [-9.0, -0.25]
            },

            "goal_formation": {

                "type": "side_by_side",

                "robot1": [9.0, 0.25],

                "robot2": [9.0, -0.25]
            },

            "mission_objectives": [

                "Reach the goal safely",

                "Avoid robot-obstacle collisions",

                "Avoid inter-robot collisions",

                "Preserve nominal formation when feasible",

                "Restore nominal formation when feasible"
            ]
        }

        return scene

    # ==========================================
    # Generic Gemini API request
    # ==========================================

    
    def query_llm(self, system_prompt, input_data):

        start_time = time.perf_counter()

        max_api_attempts = 6

        response = None

        for api_attempt in range(1, max_api_attempts + 1):

            try:

                response = self.client.models.generate_content(

                    model=self.model,

                    contents=json.dumps(input_data),

                    config=types.GenerateContentConfig(

                        system_instruction=system_prompt,

                        response_mime_type="application/json",

                        temperature=0.0
                    )
                )

                # Successful API response
                break

            except errors.APIError as e:

                status_code = getattr(e, "code", None)

                retryable_codes = [
                    429,
                    500,
                    502,
                    503,
                    504
                ]

                # Do not retry permanent errors.
                if status_code not in retryable_codes:

                    raise

                # Stop after maximum API attempts.
                if api_attempt == max_api_attempts:

                    print("\nMaximum API retries reached.")

                    raise

                # Exponential backoff with jitter.
                wait_time = min(
                    120,
                    10 * (2 ** (api_attempt - 1))
                ) + random.uniform(0, 2)

                print(
                    f"\nGemini API error: {status_code}"
                )

                print(
                    f"API attempt "
                    f"{api_attempt}/{max_api_attempts} failed."
                )

                print(
                    f"Retrying in {wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

        elapsed = time.perf_counter() - start_time

        raw_output = response.text

        if not raw_output:

            raise RuntimeError(
                "Gemini returned an empty response"
            )

        try:

            result = json.loads(raw_output)

        except json.JSONDecodeError as e:

            raise RuntimeError(
                "Gemini did not return valid JSON"
            ) from e

        usage = response.usage_metadata

        metadata = {

            "provider": "Google Gemini",

            "model": self.model,

            "model_version": getattr(
                response,
                "model_version",
                None
            ),

            "planning_time_seconds": elapsed,

            "api_attempts": api_attempt,

            "api_retries": api_attempt - 1,

            "input_tokens": (
                usage.prompt_token_count
                if usage else None
            ),

            "output_tokens": (
                usage.candidates_token_count
                if usage else None
            ),

            "thinking_tokens": (
                getattr(
                    usage,
                    "thoughts_token_count",
                    None
                )
                if usage else None
            ),

            "total_tokens": (
                usage.total_token_count
                if usage else None
            )
        }

        return result, metadata


    # ==========================================
    # Stage I response validation
    # ==========================================

    def validate_stage1_response(self, result):

        if not isinstance(result, dict):

            raise ValueError(
                "Stage I response must be a JSON object"
            )

        required_keys = [

            "scene_summary",

            "regions",

            "transition_zones",

            "risks",

            "uncertainties"
        ]

        for key in required_keys:

            if key not in result:

                raise ValueError(
                    f"Stage I missing key: {key}"
                )

        if not isinstance(
            result["scene_summary"], str
        ):

            raise ValueError(
                "scene_summary must be a string"
            )

        for key in required_keys[1:]:

            if not isinstance(result[key], list):

                raise ValueError(
                    f"{key} must be a list"
                )

        if not result["regions"]:

            raise ValueError(
                "Gemini returned no scene regions"
            )

        allowed_region_types = {

            "open_space",

            "wide_corridor",

            "narrow_corridor",

            "blocked_centerline",

            "impassable"
        }

        region_keys = [

            "region_id",

            "x_start",

            "x_end",

            "obstacle_names",

            "region_type",

            "passages",

            "nominal_formation_feasible",

            "single_robot_feasible",

            "direct_centerline_blocked",

            "reasoning"
        ]

        for region in result["regions"]:

            if not isinstance(region, dict):

                raise ValueError(
                    "Each region must be an object"
                )

            for key in region_keys:

                if key not in region:

                    raise ValueError(
                        f"Region missing key: {key}"
                    )

            if (
                region["region_type"]
                not in allowed_region_types
            ):

                raise ValueError(
                    "Invalid region type"
                )

            if region["x_start"] > region["x_end"]:

                raise ValueError(
                    "Invalid region boundaries"
                )

            if not isinstance(
                region["passages"], list
            ):

                raise ValueError(
                    "Region passages must be a list"
                )

            for key in [
                "nominal_formation_feasible",
                "single_robot_feasible",
                "direct_centerline_blocked"
            ]:

                if not isinstance(region[key], bool):

                    raise ValueError(
                        f"{key} must be a boolean"
                    )

        return True

    # ==========================================
    # Stage I: Scene interpretation
    # ==========================================

    def stage1_scene_interpretation(self):

        print("\n==============================")
        print("Stage I: Scene Interpretation")
        print("==============================")

        scene_input = self.build_scene_input()

        system_prompt = self.load_prompt(
            "stage1_scene.txt"
        )

        # Save exact input sent to Gemini

        input_file = (
            self.results_dir / "stage1_input.json"
        )

        with open(input_file, "w") as f:

            json.dump(
                scene_input,
                f,
                indent=2
            )

        print("Provider: Google Gemini")

        print("Model:", self.model)

        print(
            "Minimum single-robot width:",
            self.single_robot_width
        )

        print(
            "Nominal formation width:",
            self.formation_width
        )

        print("\nSending geometry to Gemini...")

        result, metadata = self.query_llm(
            system_prompt,
            scene_input
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output = {

            "metadata": metadata,

            "system_prompt": system_prompt,

            "input": scene_input,

            "scene_interpretation": result
        }

        # Save response before validation so that
        # failed interpretations can be analyzed.

        output_file = (
            self.results_dir
            / f"stage1_{timestamp}.json"
        )

        with open(output_file, "w") as f:

            json.dump(
                output,
                f,
                indent=2
            )

        # Validate response structure

        self.validate_stage1_response(result)

        # Save latest valid interpretation
        # for use by Stage II.

        latest_file = (
            self.maps_dir
            / "stage1_scene.json"
        )

        with open(latest_file, "w") as f:

            json.dump(
                result,
                f,
                indent=2
            )

        print("\nScene interpretation:")

        print(
            json.dumps(
                result,
                indent=2
            )
        )

        print("\nPlanning metadata:")

        print(
            json.dumps(
                metadata,
                indent=2
            )
        )

        print("\nStage I completed successfully.")

        print("Saved:", output_file)

        print("Latest scene:", latest_file)

        return result

    
    def build_strategy_input(self):

        scene_input = self.build_scene_input()

        stage1 = self.load_json(
            self.maps_dir / "stage1_scene.json"
        )

        strategy_input = {

            "scene_interpretation": stage1,

            "environment": scene_input["environment"],

            "reference_path":
                scene_input["reference_path"],

            "robot_constraints":
                scene_input["robot_constraints"],

            "initial_formation":
                scene_input["initial_formation"],

            "goal_formation":
                scene_input["goal_formation"],

            "mission_objectives":
                scene_input["mission_objectives"],

            "available_strategies": [

                "PRESERVE",

                "DEFORM",

                "RECONFIGURE",

                "RESTORE",

                "REPLAN"
            ]
        }

        return strategy_input

    
    def validate_stage2_response(self, result):

        if not isinstance(result, dict):

            raise ValueError(
                "Stage II response must be an object"
            )

        required_keys = [

            "mission_feasible",

            "strategy_summary",

            "strategy_sequence",

            "alternative_strategies",

            "risks",

            "uncertainties"
        ]

        for key in required_keys:

            if key not in result:

                raise ValueError(
                    f"Stage II missing key: {key}"
                )

        if not isinstance(
            result["mission_feasible"], bool
        ):

            raise ValueError(
                "mission_feasible must be boolean"
            )

        if not isinstance(
            result["strategy_summary"], str
        ):

            raise ValueError(
                "strategy_summary must be a string"
            )

        for key in required_keys[2:]:

            if not isinstance(result[key], list):

                raise ValueError(
                    f"{key} must be a list"
                )

        sequence = result["strategy_sequence"]

        if not sequence:

            raise ValueError(
                "Strategy sequence is empty"
            )

        allowed_strategies = {

            "PRESERVE",

            "DEFORM",

            "RECONFIGURE",

            "RESTORE",

            "REPLAN"
        }

        allowed_formations = {

            "side_by_side",

            "single_file",

            "split",

            "other"
        }

        required_step_keys = [

            "step_id",

            "region_ids",

            "strategy",

            "x_start",

            "x_end",

            "entry_formation",

            "exit_formation",

            "target_separation",

            "leader",

            "robot1_route",

            "robot2_route",

            "reasoning",

            "constraints"
        ]

        previous_formation = "side_by_side"

        stage1 = self.load_json(
            self.maps_dir / "stage1_scene.json"
        )

        valid_region_ids = {

            region["region_id"]

            for region in stage1["regions"]
        }

        for i, step in enumerate(sequence, start=1):

            if not isinstance(step, dict):

                raise ValueError(
                    "Each strategy step must be an object"
                )

            for key in required_step_keys:

                if key not in step:

                    raise ValueError(
                        f"Strategy step missing key: {key}"
                    )

            if step["step_id"] != i:

                raise ValueError(
                    "Strategy step IDs must be sequential"
                )

            if step["strategy"] not in allowed_strategies:

                raise ValueError(
                    f"Invalid strategy in step {i}"
                )

            if not isinstance(step["region_ids"], list):

                raise ValueError(
                    f"Invalid region IDs in step {i}"
                )

            for region_id in step["region_ids"]:

                if region_id not in valid_region_ids:

                    raise ValueError(
                        f"Unknown region ID: {region_id}"
                    )

            if step["entry_formation"] not in allowed_formations:

                raise ValueError(
                    f"Invalid entry formation in step {i}"
                )

            if step["exit_formation"] not in allowed_formations:

                raise ValueError(
                    f"Invalid exit formation in step {i}"
                )

            if step["entry_formation"] != previous_formation:

                raise ValueError(
                    f"Formation discontinuity in step {i}"
                )

            previous_formation = step["exit_formation"]

            if step["leader"] not in [
                None, "robot1", "robot2"
            ]:

                raise ValueError(
                    f"Invalid leader in step {i}"
                )

            separation = step["target_separation"]

            if separation is not None:

                if not isinstance(separation, (int, float)):

                    raise ValueError(
                        f"Invalid separation in step {i}"
                    )

                if separation < self.minimum_separation:

                    raise ValueError(
                        f"Unsafe separation in step {i}"
                    )

            if not (
                -10.0 <= step["x_start"]
                <= step["x_end"] <= 10.0
            ):

                raise ValueError(
                    f"Invalid x boundaries in step {i}"
                )

            if (
                result["mission_feasible"]
                and step["strategy"] == "REPLAN"
            ):

                raise ValueError(
                    "Feasible mission contains REPLAN"
                )

        if result["mission_feasible"]:

            if previous_formation != "side_by_side":

                raise ValueError(
                    "Final formation must be side_by_side"
                )

        return True

    
    def stage2_strategy_selection(self):

        print("\n==============================")
        print("Stage II: Strategy Selection")
        print("==============================")

        strategy_input = self.build_strategy_input()

        system_prompt = self.load_prompt(
            "stage2_strategy.txt"
        )

        input_file = (
            self.results_dir / "stage2_input.json"
        )

        with open(input_file, "w") as f:

            json.dump(
                strategy_input,
                f,
                indent=2
            )

        print("Provider: Google Gemini")

        print("Model:", self.model)

        print("\nSending scene to Gemini...")

        result, metadata = self.query_llm(
            system_prompt,
            strategy_input
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output = {

            "metadata": metadata,

            "system_prompt": system_prompt,

            "input": strategy_input,

            "strategy_selection": result
        }

        output_file = (
            self.results_dir
            / f"stage2_{timestamp}.json"
        )

        with open(output_file, "w") as f:

            json.dump(
                output,
                f,
                indent=2
            )

        self.validate_stage2_response(result)

        latest_file = (
            self.maps_dir / "stage2_strategy.json"
        )

        with open(latest_file, "w") as f:

            json.dump(
                result,
                f,
                indent=2
            )

        print("\nStrategy selection:")

        print(
            json.dumps(
                result,
                indent=2
            )
        )

        print("\nPlanning metadata:")

        print(
            json.dumps(
                metadata,
                indent=2
            )
        )

        print("\nStage II completed successfully.")

        print("Saved:", output_file)

        print("Latest strategy:", latest_file)

        return result

    
    def build_trajectory_input(self):

        scene_input = self.build_scene_input()

        stage1 = self.load_json(
            self.maps_dir / "stage1_scene.json"
        )

        stage2 = self.load_json(
            self.maps_dir / "stage2_strategy.json"
        )

        if not stage2["mission_feasible"]:

            raise RuntimeError(
                "Stage II reported an infeasible mission"
            )

        trajectory_input = {

            "environment":
                scene_input["environment"],

            "reference_path":
                scene_input["reference_path"],

            "robot_constraints":
                scene_input["robot_constraints"],

            "initial_formation":
                scene_input["initial_formation"],

            "goal_formation":
                scene_input["goal_formation"],

            "mission_objectives":
                scene_input["mission_objectives"],

            "scene_interpretation": stage1,

            "formation_strategy": stage2,

            "execution_constraints": {

                "maximum_waypoint_spacing": 0.30,

                "required_obstacle_clearance": 0.17,

                "minimum_robot_separation": 0.34,

                "tracking_margin_per_robot": 0.05,

                "minimum_asynchronous_separation": 0.44,

                "synchronized_waypoint_arrival": True,

                "allow_stationary_robot": True,

                "interpolation": "straight_line"
            }
        }

        return trajectory_input

    
    def validate_stage3_response(self, result):

        violations = []

        if not isinstance(result, dict):

            return {
                "valid": False,
                "violations": [
                    "Response must be a JSON object"
                ]
            }

        required_keys = [
            "trajectory_summary",
            "robot1",
            "robot2",
            "phases",
            "reasoning"
        ]

        for key in required_keys:

            if key not in result:

                violations.append(
                    f"Missing key: {key}"
                )

        if violations:

            return {
                "valid": False,
                "violations": violations
            }

        path1 = result["robot1"]
        path2 = result["robot2"]
        phases = result["phases"]

        if not all(
            isinstance(p, list)
            for p in [path1, path2, phases]
        ):

            return {
                "valid": False,
                "violations": [
                    "Trajectory arrays must be lists"
                ]
            }

        if not (
            len(path1) == len(path2) == len(phases)
        ):

            violations.append(
                "Waypoint and phase counts must match"
            )

        if len(path1) < 2 or len(path2) < 2:

            violations.append(
                "At least two waypoints are required"
            )

        for name, path in [
            ("robot1", path1),
            ("robot2", path2)
        ]:

            for i, point in enumerate(path):

                if not isinstance(point, list):

                    violations.append(
                        f"{name} waypoint {i} is invalid"
                    )

                    continue

                if len(point) != 2:

                    violations.append(
                        f"{name} waypoint {i} "
                        "must contain two coordinates"
                    )

                    continue

                if not all(
                    type(v) in (int, float)
                    and math.isfinite(v)
                    for v in point
                ):

                    violations.append(
                        f"{name} waypoint {i} "
                        "contains invalid coordinates"
                    )

        if violations:

            return {
                "valid": False,
                "violations": violations
            }

        # Verify start and goal positions.

        scene = self.build_scene_input()

        for name, path in [
            ("robot1", path1),
            ("robot2", path2)
        ]:

            expected_start = (
                scene["initial_formation"][name]
            )

            expected_goal = (
                scene["goal_formation"][name]
            )

            if math.dist(
                path[0], expected_start
            ) > 1e-6:

                violations.append(
                    f"{name} incorrect start position"
                )

            if math.dist(
                path[-1], expected_goal
            ) > 1e-6:

                violations.append(
                    f"{name} incorrect goal position"
                )

        # Check consecutive waypoint spacing.

        for name, path in [
            ("robot1", path1),
            ("robot2", path2)
        ]:

            for i in range(len(path) - 1):

                distance = math.dist(
                    path[i], path[i + 1]
                )

                if distance > 0.300001:

                    violations.append({

                        "type": "waypoint_spacing",

                        "robot": name,

                        "segment": i,

                        "start": path[i],

                        "end": path[i + 1],

                        "distance": distance,

                        "maximum": 0.30
                    })

        if violations:

            return {
                "valid": False,
                "violations": violations
            }

        # Load deterministic environment geometry.

        geometry = GeometricGrounding(

            self.package_dir / "worlds/swapped.sdf",

            resolution=0.05,

            robot_radius=self.robot_radius,

            safety_margin=self.safety_margin
        )

        validator = WaypointValidator(

            geometry,

            minimum_separation=self.minimum_separation,

            sample_resolution=0.02
        )

        # Check synchronized and asynchronous
        # trajectory safety.

        validation = validator.validate_asynchronous(

            path1,

            path2,

            tracking_margin=0.05
        )

        return validation
    
    def stage3_trajectory_generation(
        self, max_attempts=5
    ):

        print("\n==============================")
        print("Stage III: Waypoint Generation")
        print("==============================")

        trajectory_input = (
            self.build_trajectory_input()
        )

        system_prompt = self.load_prompt(
            "stage3_trajectory.txt"
        )

        input_file = (
            self.results_dir / "stage3_input.json"
        )

        with open(input_file, "w") as f:

            json.dump(
                trajectory_input,
                f,
                indent=2
            )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        latest_file = (
            self.maps_dir / "stage3_trajectory.json"
        )

        # Prevent accidental execution of an older
        # trajectory if this planning run fails.

        latest_file.unlink(missing_ok=True)

        attempt_input = trajectory_input.copy()

        attempt_history = []

        total_planning_time = 0.0

        for attempt in range(1, max_attempts + 1):

            print(
                f"\nAttempt {attempt}/{max_attempts}"
            )

            print("Requesting trajectory from Gemini...")

            result, metadata = self.query_llm(

                system_prompt,

                attempt_input
            )

            total_planning_time += metadata[
                "planning_time_seconds"
            ]

            validation = (
                self.validate_stage3_response(result)
            )

            attempt_output = {

                "attempt": attempt,

                "metadata": metadata,

                "system_prompt": system_prompt,

                "input": attempt_input,

                "trajectory": result,

                "validation": validation
            }

            attempt_file = (

                self.results_dir /

                f"stage3_{timestamp}_"
                f"attempt_{attempt}.json"
            )

            with open(attempt_file, "w") as f:

                json.dump(

                    attempt_output,

                    f,

                    indent=2
                )

            violations = validation.get(
                "violations", []
            )

            attempt_history.append({

                "attempt": attempt,

                "valid": validation["valid"],

                "violation_count": len(violations),

                "metadata": metadata
            })

            print(
                "Trajectory valid:",
                validation["valid"]
            )

            print(
                "Number of violations:",
                len(violations)
            )

            print("Saved attempt:", attempt_file)

            if validation["valid"]:

                result["validation"] = validation

                result["planning_metadata"] = {

                    "model": self.model,

                    "attempts": attempt,

                    "total_planning_time_seconds":
                        total_planning_time,

                    "attempt_history":
                        attempt_history
                }

                with open(latest_file, "w") as f:

                    json.dump(
                        result,
                        f,
                        indent=2
                    )

                print("\nVALID TRAJECTORY GENERATED")

                print(
                    "Waypoint pairs:",
                    len(result["robot1"])
                )

                print(
                    "Attempts required:",
                    attempt
                )

                print(
                    "Total planning time:",
                    total_planning_time
                )

                print(
                    "Validation:",
                    json.dumps(
                        validation,
                        indent=2
                    )
                )

                print("Saved:", latest_file)

                return result

            print("\nValidator feedback:")

            print(
                json.dumps(
                    violations[:20],
                    indent=2
                )
            )

            # Construct the next refinement request.

            attempt_input = {

                **trajectory_input,

                "refinement_feedback": {

                    "previous_trajectory": result,

                    "total_violations":
                        len(violations),

                    "violations":
                        violations[:100],

                    "instruction": (

                        "Correct the unsafe trajectory. "
                        "Return the complete revised "
                        "trajectory for both robots. "
                        "Maintain the selected strategy "
                        "and satisfy all constraints."
                    )
                }
            }

        print(
            "\nNo valid trajectory generated "
            "within the allowed attempts."
        )

        failure_file = (

            self.results_dir /

            f"stage3_{timestamp}_failure.json"
        )

        with open(failure_file, "w") as f:

            json.dump({

                "success": False,

                "attempt_history": attempt_history,

                "total_planning_time_seconds":
                    total_planning_time

            }, f, indent=2)

        raise RuntimeError(
            "Stage III trajectory validation failed"
        )



def main():

    parser = argparse.ArgumentParser(
        description="EFLUX Gemini formation planner"
    )

    parser.add_argument(

        "--stage",

        choices=["1", "2", "3", "all"],

        default="all"
    )

    parser.add_argument(

        "--max-attempts",

        type=int,

        default=5
    )

    args = parser.parse_args()

    if args.max_attempts < 1:

        parser.error(
            "--max-attempts must be at least 1"
        )

    planner = LLMPlanner()

    if args.stage in ["1", "all"]:

        planner.stage1_scene_interpretation()

    if args.stage in ["2", "all"]:

        planner.stage2_strategy_selection()

    if args.stage in ["3", "all"]:

        planner.stage3_trajectory_generation(

            max_attempts=args.max_attempts
        )


if __name__ == "__main__":

    main()

