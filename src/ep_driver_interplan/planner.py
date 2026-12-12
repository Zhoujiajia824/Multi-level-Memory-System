"""nuPlan AbstractPlanner entry point; no numerical SDK dependency mixing."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from .input_adapter import InterplanInputAdapter, trajectory_rows


class EPPlanInterplanPlanner(AbstractPlanner):
    """Full EP-Plan: one persistent pipeline per official simulation instance."""

    requires_scenario = False

    def __init__(self, config_path, settings_path, numerical_python, output_dir,
                 map_radius_m=160., pipeline_factory=None):
        self.config_path = Path(config_path).resolve()
        self.settings_path = str(Path(settings_path).resolve())
        self.numerical_python = str(numerical_python)
        self.output_dir = Path(output_dir).resolve()
        self.map_radius_m = float(map_radius_m)
        self.pipeline_factory = pipeline_factory
        self.adapter = self.pipeline = None

    def name(self):
        return "EP-Plan-Qwen3-VL-32B"

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        self.close()
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        # UUID avoids colliding scenario archives in parallel workers without
        # reseeding Python/NumPy or passing scenario-type labels into the model.
        identity = "simulation_" + uuid4().hex
        self.run_dir = self.output_dir / identity
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.adapter = InterplanInputAdapter(initialization, self.config, identity, self.map_radius_m)
        metadata = dict(input_condition="current_simulated_tracks_public_map_and_mission_goal",
                        requires_scenario=False, cameras="no_replayed_RGB",
                        public_route_roadblock_ids=[str(key) for key in initialization.route_roadblock_ids],
                        mission_goal=[initialization.mission_goal.x, initialization.mission_goal.y,
                                      initialization.mission_goal.heading],
                        numerical_environment="separate_RPC_process", official_metrics_modified=False)
        (self.run_dir / "adapter_initialization.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.pipeline_factory is None:
            settings = json.loads(Path(self.settings_path).read_text(encoding="utf-8"))
            mode = settings.get("memory_runtime_mode", "episode")
            if mode == "run_shared":
                from .run_session import SharedRpcPipelineClient
                client = SharedRpcPipelineClient
            elif mode == "episode":
                from .rpc import RpcPipelineClient
                client = RpcPipelineClient
            else:
                raise ValueError("Unsupported interPlan memory runtime mode")
            self.pipeline = client(self.numerical_python, self.settings_path, str(self.run_dir))
        else:
            self.pipeline = self.pipeline_factory(self.config, self.run_dir)

    def compute_planner_trajectory(self, current_input):
        if self.pipeline is None or self.adapter is None:
            raise RuntimeError("Planner must be initialized for each official simulation")
        try:
            return self._compute(current_input)
        except Exception:
            # nuPlan's AbstractCallback has no failure hook. Close immediately
            # if this scenario fails, then preserve the failure for its runner.
            self.close()
            raise

    def _compute(self, current_input):
        try:
            scene = self.adapter.snapshot(current_input)
        except Exception as exc:
            try:
                diagnostic = getattr(self.adapter, 'failure_diagnostics', lambda: {})()
                diagnostic.update(error_type=type(exc).__name__, error=str(exc),
                                  exposed_to_model=False, official_score_modified=False)
                with (self.run_dir / 'input_adapter_failure.json').open('x', encoding='utf-8') as stream:
                    json.dump(diagnostic, stream, ensure_ascii=False, indent=2, allow_nan=False)
            except Exception:
                pass  # Preserve the original failure, including if archiving fails.
            raise
        plan = self.pipeline.step(scene)
        if plan.frame_id != scene.frame_id or abs(plan.time - scene.time) > 1e-8:
            raise ValueError("Numerical result belongs to a different simulation source frame")
        current_state, _ = current_input.history.current_state
        rows = trajectory_rows(plan, current_state, float(self.config["mpc"]["step_s"]))
        states = [current_state]
        vehicle = current_state.car_footprint.vehicle_parameters
        for row in rows:
            states.append(EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(*row["rear_axle_pose"]),
                rear_axle_velocity_2d=StateVector2D(*row["rear_axle_velocity"]),
                rear_axle_acceleration_2d=StateVector2D(*row["rear_axle_acceleration"]),
                tire_steering_angle=row["tire_steering_angle"],
                time_point=TimePoint(row["time_us"]), vehicle_parameters=vehicle,
                angular_vel=row["angular_velocity"], angular_accel=row["angular_acceleration"],
                tire_steering_rate=row["tire_steering_rate"]))
        trajectory = InterpolatedTrajectory(states)
        if hasattr(self.adapter, 'register_borrowing_plan'):
            self.adapter.register_borrowing_plan(scene, plan)
        return trajectory

    def close(self):
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None and hasattr(pipeline, "close"):
            pipeline.close()
        self.pipeline = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
