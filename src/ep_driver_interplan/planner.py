"""nuPlan AbstractPlanner entry point; no numerical SDK dependency mixing."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
from uuid import uuid4

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from .input_adapter import InterplanInputAdapter, trajectory_rows


_CONTROLLER_TARGET="nuplan.planning.simulation.controller.two_stage_controller.TwoStageController"
_TRACKER_TARGET="nuplan.planning.simulation.controller.tracker.lqr.LQRTracker"
_MOTION_TARGET="nuplan.planning.simulation.controller.motion_model.kinematic_bicycle.KinematicBicycleModel"


def _vehicle_wheelbase(value):
    """Read the effective SDK vehicle, never substitute a numerical constant."""
    if isinstance(value,dict):
        target=value.get('_target_')
        if target not in (
                "nuplan.common.actor_state.vehicle_parameters.get_pacifica_parameters",
                "nuplan.common.actor_state.vehicle_parameters.VehicleParameters"):
            raise ValueError("Unsupported official execution vehicle parameter factory")
        # The pinned Hydra config uses the explicit VehicleParameters data
        # constructor, while the tracker's default uses its Pacifica factory.
        # Neither builds a controller, motion model or world.  Do not delegate
        # to generic Hydra instantiation or accept arbitrary nested targets.
        if any(key.startswith('_') and key not in ('_target_','_convert_') for key in value):
            raise ValueError("Unsupported official execution vehicle configuration directive")
        module,name=target.rsplit('.',1)
        factory=getattr(importlib.import_module(module),name)
        supplied={key:item for key,item in value.items() if not key.startswith('_')}
        arguments=inspect.signature(factory).bind(**supplied)
        value=factory(*arguments.args,**arguments.kwargs)
    wheelbase=float(value.wheel_base)
    if not math.isfinite(wheelbase) or wheelbase<=0:
        raise ValueError("Official execution vehicle wheelbase must be finite positive metres")
    return wheelbase


def _effective_component(spec,expected):
    if not isinstance(spec,dict) or spec.get('_target_')!=expected:
        raise ValueError("Unsupported official execution component; expected "+expected)
    if '_args_' in spec:
        raise ValueError("Positional official execution configuration is unsupported")
    supplied={key:value for key,value in spec.items() if not key.startswith('_')}
    module,name=expected.rsplit('.',1)
    component=getattr(importlib.import_module(module),name)
    # Inspect the actual installed pinned SDK class, including omitted motion
    # lag/steering defaults; do not instantiate or replace its controller.
    effective=inspect.signature(component).bind(**supplied)
    effective.apply_defaults()
    profile={'_target_':expected}
    for key,value in effective.arguments.items():
        if key=='vehicle':
            profile['vehicle_wheelbase_m']=_vehicle_wheelbase(value)
        else:
            profile[key]=deepcopy(value)
    json.dumps(profile,allow_nan=False)
    return profile,dict(hydra_explicit_fields=sorted(supplied),
        installed_constructor_default_fields=sorted(set(effective.arguments)-set(supplied)),
        defaults_source='inspect.signature_of_actual_pinned_official_SDK_class',
        controller_instantiated=False)


class EPPlanInterplanPlanner(AbstractPlanner):
    """Full EP-Plan: one persistent pipeline per official simulation instance."""

    requires_scenario = False

    def __init__(self, config_path, settings_path, numerical_python, output_dir,
                 map_radius_m=160., pipeline_factory=None, require_execution_model=False,
                 execution_controller_target=None,execution_tracker_config=None,execution_motion_config=None):
        self.config_path = Path(config_path).resolve()
        self.settings_path = str(Path(settings_path).resolve())
        self.numerical_python = str(numerical_python)
        self.output_dir = Path(output_dir).resolve()
        self.map_radius_m = float(map_radius_m)
        self.pipeline_factory = pipeline_factory
        if type(require_execution_model) is not bool:
            raise ValueError("require_execution_model must be boolean")
        self.require_execution_model=require_execution_model
        self.execution_profile=self.execution_binding=None
        supplied=execution_tracker_config is not None or execution_motion_config is not None
        if supplied or require_execution_model:
            if execution_controller_target!=_CONTROLLER_TARGET:
                raise ValueError("Official execution model requires the pinned TwoStageController")
            tracker,tracker_source=_effective_component(execution_tracker_config,_TRACKER_TARGET)
            motion,motion_source=_effective_component(execution_motion_config,_MOTION_TARGET)
            self.execution_profile=dict(schema='interplan-official-controller-model-1',controller_target=execution_controller_target,
                tracker=tracker,motion_model=motion)
            self.execution_binding=dict(bound=True,
                source='read_only_resolved_ego_controller_Hydra_interpolation_and_installed_constructor_defaults',
                tracker=tracker_source,motion_model=motion_source,
                components_sha256=hashlib.sha256(json.dumps(self.execution_profile,
                    sort_keys=True,allow_nan=False).encode('utf-8')).hexdigest(),
                controller_modified=False)
        self.adapter = self.pipeline = None

    def name(self):
        return "EP-Plan-Qwen3-VL-32B"

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        self.close()
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        required=(self.require_execution_model or self.config.get('interplan',{}).get('require_execution_model') is True)
        if required and self.execution_profile is None:
            raise ValueError("Official interPlan execution parameters were not bound from its controller")
        # UUID avoids colliding scenario archives in parallel workers without
        # reseeding Python/NumPy or passing scenario-type labels into the model.
        identity = "simulation_" + uuid4().hex
        self.run_dir = self.output_dir / identity
        self.run_dir.mkdir(parents=True, exist_ok=False)
        if self.execution_profile is None:
            # Legacy injected unit fixtures have no official execution profile.
            # Formal YAML and frozen runtime both require the real binding.
            self.adapter = InterplanInputAdapter(initialization, self.config, identity, self.map_radius_m)
        else:
            self.adapter = InterplanInputAdapter(initialization,self.config,identity,self.map_radius_m,
                execution_profile=self.execution_profile,require_execution_model=required)
        metadata = dict(input_condition="current_simulated_tracks_public_map_and_mission_goal",
                        requires_scenario=False, cameras="no_replayed_RGB",
                        public_route_roadblock_ids=[str(key) for key in initialization.route_roadblock_ids],
                        mission_goal=[initialization.mission_goal.x, initialization.mission_goal.y,
                                      initialization.mission_goal.heading],
                        numerical_environment="separate_RPC_process", official_metrics_modified=False,
                        execution_model_binding=(dict(bound=False,mode='legacy_injected_fixture_not_official_execution_validation')
                            if self.execution_binding is None else deepcopy(self.execution_binding)),
                        execution_model_components=deepcopy(self.execution_profile))
        (self.run_dir / "adapter_initialization.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.pipeline_factory is None:
            settings = json.loads(Path(self.settings_path).read_text(encoding="utf-8"))
            mode = settings.get("memory_runtime_mode", "episode")
            if mode in ("run_shared", "disabled"):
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
        rows = trajectory_rows(plan, current_state, float(self.config["mpc"]["step_s"]), source_scene=scene)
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
