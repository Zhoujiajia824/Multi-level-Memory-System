"""nuPlan v1.2 planner and scenario lifecycle. No access to future trajectories."""
from __future__ import annotations

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from nine_grid.runtime import EpisodeWriter
from .input_adapter import NuPlanInputAdapter, trajectory_rows
from .pipeline import Episode


class EPPlan(AbstractPlanner):
    requires_scenario = False

    def __init__(self, services, output_dir, group):
        self.services, self.output_dir, self.group = services, output_dir, group
        self.token = None
        self.counter = 0

    def name(self):
        return 'EP_Plan_' + self.group

    def __reduce__(self):
        # SimulationLog serializes the planner for nuBoard display. Never put
        # credentials, model weights, solver handles or writer locks in it.
        return type(self), (None, None, self.group)

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        # A single sequential SDK worker can reuse model weights, never control or prediction history.
        self.counter += 1
        scenario_id = self.token or f'scenario_{self.counter:06d}'
        self.token = None
        self._compute_trajectory_runtimes = []
        self.writer = EpisodeWriter(self.output_dir, scenario_id)
        config = self.services.config
        self.last_target = self.adapter = self.episode = None
        try:
            self.adapter = NuPlanInputAdapter(initialization, config, scenario_id, config['nuplan']['map_radius_m'])
            self.episode = Episode(self.services, self.writer)
        except Exception as error:
            self.writer.save('failure.json', dict(stage='initialization', error=repr(error)))
            raise

    def compute_planner_trajectory(self, current_input):
        observed, _ = current_input.history.current_state
        try:
            scene = self.adapter.snapshot(current_input)
            if self.last_target is None:
                nav = scene.diagnostics['route_association']
                self.writer.save('route_initialization.json', {
                    key: nav[key] for key in ('supplied_roadblock_ids', 'public_roadblock_ids',
                        'goal_world', 'global_route_connected', 'initial_route_join',
                        'public_route_gap', 'local_prefix', 'source')})
            if self.last_target is not None:
                actual = np.r_[scene.ego.position, scene.ego.heading, np.linalg.norm(scene.ego.velocity)]
                self.writer.append('responses', dict(frame_id=scene.frame_id, time=scene.time, observed=actual,
                    actual_control=scene.diagnostics['previous_control'], **self.last_target))
            plan = self.episode.step(scene)
            dt = self.services.config['mpc']['step_s']
            rows = trajectory_rows(plan, observed, dt, source_scene=scene)
            states = [observed]
            for row in rows:
                states.append(EgoState.build_from_rear_axle(
                    rear_axle_pose=StateSE2(*row['rear_axle_pose']),
                    rear_axle_velocity_2d=StateVector2D(*row['rear_axle_velocity']),
                    rear_axle_acceleration_2d=StateVector2D(*row['rear_axle_acceleration']),
                    tire_steering_angle=row['tire_steering_angle'], time_point=TimePoint(row['time_us']),
                    vehicle_parameters=observed.car_footprint.vehicle_parameters,
                    angular_vel=row['angular_velocity'], angular_accel=row['angular_acceleration'],
                    tire_steering_rate=row['tire_steering_rate']))
            self.last_target = dict(previous_frame_id=plan.frame_id, planned_first=plan.states[1],
                                    planned_time=scene.time+dt, planned_control=plan.controls[0])
            return InterpolatedTrajectory(states)
        except Exception as error:
            self.writer.save('failure.json', dict(stage='planning', error=repr(error),
                                                  context=self.adapter._failure_context))
            raise


class ScenarioLog(AbstractCallback):
    """Only a logging identity enters the planner, never the scenario or its annotations."""
    def on_initialization_start(self, setup, planner):
        planner.token = str(setup.scenario.token)

    def on_simulation_end(self, setup, planner, history):
        p = planner.episode
        latency = {name: dict(n=len(values), mean_s=float(np.mean(values)),
                             p95_s=float(np.percentile(values,95)))
                   for name,values in p.samples.items() if values}
        planner.writer.save('summary.json', dict(steps=p.steps, model_calls=p.calls, group=planner.group,
                                                 pdm=p.runtime.summary(), latency=latency))

    def on_initialization_end(self, setup, planner):
        pass

    def on_step_start(self, setup, planner):
        pass

    def on_step_end(self, setup, planner, sample):
        pass

    def on_planner_start(self, setup, planner):
        pass

    def on_planner_end(self, setup, planner, trajectory):
        pass

    def on_simulation_start(self, setup):
        pass
