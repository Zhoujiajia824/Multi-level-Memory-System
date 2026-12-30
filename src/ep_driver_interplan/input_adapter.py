"""Causal nuPlan/interPlan observations -> world-coordinate planning snapshots.

Only PlannerInitialization and PlannerInput are consumed.  This module does not
receive a scenario object, original sensor blobs, scorer caches or future tracks.
It intentionally uses NumPy/Shapely APIs available in the official SDK runtime.
"""
from __future__ import annotations

import heapq
import hashlib
import json
import math
from collections import deque
from copy import copy, deepcopy
from dataclasses import replace

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, substring

from nine_grid.contracts import Actor, Lane, SceneSnapshot, plain
from nine_grid.geometry import covers_at_coordinate_precision
from . import INPUT_CONDITION


def _xy(value):
    result = np.asarray([value.x, value.y], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite current SDK vector")
    return result


def _rotate(value, heading):
    c, s = math.cos(heading), math.sin(heading)
    return np.asarray(value, float) @ np.asarray([[c, s], [-s, c]])


def _wrap(value):
    return (float(value) + math.pi) % (2 * math.pi) - math.pi


def _clean(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Map baseline must contain finite world XY points")
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-7]]
    if len(points) < 2:
        raise ValueError("Degenerate public map baseline")
    return points


def project(points, position):
    """Exact Euclidean residual, including displacement beyond either endpoint."""
    points = _clean(points)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    fraction = np.clip(np.sum((np.asarray(position) - points[:-1]) * delta, axis=1) / lengths ** 2, 0, 1)
    feet = points[:-1] + fraction[:, None] * delta
    distances = np.linalg.norm(feet - position, axis=1)
    index = int(np.argmin(distances))
    arc = np.r_[0., np.cumsum(lengths)]
    return (float(arc[index] + fraction[index] * lengths[index]),
            float(distances[index]), float(math.atan2(delta[index, 1], delta[index, 0])))


def ego_actor(state, time_s):
    """Convert body-frame rear-axle dynamics to world-frame centre dynamics."""
    vehicle = state.car_footprint.vehicle_parameters
    pose = state.rear_axle
    heading = float(pose.heading)
    rear = float(vehicle.rear_axle_to_center)
    omega = float(state.dynamic_car_state.angular_velocity)
    alpha = float(state.dynamic_car_state.angular_acceleration)
    velocity = _xy(state.dynamic_car_state.rear_axle_velocity_2d) + [0., rear * omega]
    acceleration = (_xy(state.dynamic_car_state.rear_axle_acceleration_2d)
                    + [-rear * omega ** 2, rear * alpha])
    position = _xy(pose) + rear * np.array([math.cos(heading), math.sin(heading)])
    if not all(math.isfinite(x) and x > 0 for x in (rear, vehicle.length, vehicle.width, vehicle.wheel_base)):
        raise ValueError("Invalid official ego vehicle dimensions")
    return Actor("ego", "vehicle", position, _rotate(velocity, heading),
                 _rotate(acceleration, heading), heading, float(vehicle.length), float(vehicle.width),
                 wheelbase_m=float(vehicle.wheel_base), rear_axle_to_center_m=rear,
                 history=[dict(time=time_s, position=position.tolist(),
                               velocity=_rotate(velocity, heading).tolist(), observed=True)])


class InterplanInputAdapter:
    """Persistent directed-map adapter; observations always come from simulation."""

    def __init__(self, initialization, config, scenario_id="interplan", map_radius_m=160.,
                 execution_profile=None,require_execution_model=False):
        self.map_api = initialization.map_api
        self.public_order = []
        for key in map(str, initialization.route_roadblock_ids):
            if not self.public_order or key != self.public_order[-1]:
                self.public_order.append(key)
        if not self.public_order:
            raise ValueError("interPlan planner requires the public roadblock route")
        self.goal = initialization.mission_goal
        self.config = config
        if type(require_execution_model) is not bool:
            raise ValueError("require_execution_model must be boolean")
        self.require_execution_model=(require_execution_model or
            config.get('interplan',{}).get('require_execution_model') is True)
        self.execution_profile=deepcopy(execution_profile)
        if self.require_execution_model and self.execution_profile is None:
            raise ValueError("Official execution profile is required by this interPlan run")
        if self.execution_profile is not None and not isinstance(self.execution_profile,dict):
            raise ValueError("Official execution profile must be a resolved component mapping")
        self.desired_speed = float(config.get("environment", {}).get(
            "desired_speed_mps", config.get("desired_speed_mps", 10.)))
        if not math.isfinite(self.desired_speed) or self.desired_speed <= 0:
            raise ValueError("desired_speed_mps must be a finite positive planner setting")
        self.scenario_id = str(scenario_id)
        self.map_radius = float(map_radius_m)
        if not math.isfinite(self.map_radius) or self.map_radius < 60:
            raise ValueError("map_radius_m must cover at least the configured local lane range")
        self.t0_us = None
        self.previous_time_us = None
        self.previous_lane_id = None
        self.previous_physical_lane_id = None
        self.route_cursor = 0
        self._goal_binding = None
        self.objects = {}
        self._lane_cache = {}
        self._route_blocks = {}
        self._connector_blocks = set()
        self._route_bridge = None
        self._failure_context = {}
        self._last_observation = None
        self._navigation_observation = None
        self._history_velocity_alignment = {}
        self._bootstrap_position_evidence = {}
        self._history = {}
        self._borrowing = None
        self._completed_borrowing_ids = set()
        self._last_completed_borrowing = None

    def _execution_observation(self,state,history,frame_id,time_s,observed_dt_s):
        if self.execution_profile is None:
            return None
        sample_interval=getattr(history,'sample_interval',None)
        if isinstance(sample_interval,bool):
            raise ValueError("Official history sample interval must be finite positive seconds")
        try:
            interval=float(sample_interval)
        except (TypeError,ValueError):
            raise ValueError("Official history sample interval is required for execution forecasting") from None
        nominal=float(self.config.get('mpc',{}).get('step_s',float('nan')))
        if (not math.isfinite(interval) or interval<=0 or not math.isfinite(nominal)
                or not math.isclose(interval,nominal,rel_tol=0.,abs_tol=1e-8)):
            raise ValueError("Official history sample interval differs from the planner control step")
        profile=deepcopy(self.execution_profile);profile['control_step_s']=interval
        from nine_grid.interplan_execution import validate_execution_profile
        validate_execution_profile(profile)
        vehicle=state.car_footprint.vehicle_parameters
        dimensions=dict(wheelbase_m=float(vehicle.wheel_base),
            rear_axle_to_center_m=float(vehicle.rear_axle_to_center),
            length_m=float(vehicle.length),width_m=float(vehicle.width))
        if any(not math.isfinite(value) or value<=0 for value in dimensions.values()):
            raise ValueError("Official observed execution vehicle geometry must be finite positive metres")
        motion_wheelbase=profile['motion_model'].get('vehicle_wheelbase_m')
        if motion_wheelbase is None or not math.isclose(float(motion_wheelbase),dimensions['wheelbase_m'],rel_tol=0.,abs_tol=1e-8):
            raise ValueError("Official motion model vehicle differs from the observed execution vehicle")
        dynamic=state.dynamic_car_state
        actual=dict(source_frame_id=frame_id,source_time=float(time_s),time_us=int(state.time_point.time_us),
            rear_axle_pose=[float(state.rear_axle.x),float(state.rear_axle.y),float(state.rear_axle.heading)],
            rear_axle_velocity=_xy(dynamic.rear_axle_velocity_2d).tolist(),
            rear_axle_acceleration=_xy(dynamic.rear_axle_acceleration_2d).tolist(),
            tire_steering_angle=float(state.tire_steering_angle),tire_steering_rate=float(dynamic.tire_steering_rate),
            angular_velocity=float(dynamic.angular_velocity),angular_acceleration=float(dynamic.angular_acceleration),
            vehicle=dimensions)
        numeric=[*actual['rear_axle_pose'],*actual['rear_axle_velocity'],*actual['rear_axle_acceleration'],
            actual['tire_steering_angle'],actual['tire_steering_rate'],actual['angular_velocity'],actual['angular_acceleration']]
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Official current execution state contains nonfinite values")
        return dict(schema='interplan-official-controller-model-1',profile=profile,current_state=actual,
            profile_sha256=hashlib.sha256(json.dumps(profile,sort_keys=True,allow_nan=False).encode('utf-8')).hexdigest(),
            history_sample_interval_s=interval,observed_dt_s=observed_dt_s,next_dt_known=False,
            forecast_time_source='history_sample_interval_not_future_timestamp',
            source='actual_current_EgoState_and_effective_official_controller_parameters',
            controller_modified=False)

    def _borrowing_enabled(self):
        return self.config.get('interplan', {}).get('temporary_oncoming_borrowing', {}).get('enabled') is True

    @staticmethod
    def _body_polygon(position, heading, length, width):
        c, s = math.cos(heading), math.sin(heading)
        corners = np.asarray([[length/2, width/2], [length/2, -width/2],
                              [-length/2, -width/2], [-length/2, width/2]])
        return Polygon(corners @ np.asarray([[c, s], [-s, c]]) + position)

    @staticmethod
    def _registration_geometry(scene, registration):
        from nine_grid.borrowing_contract import borrowing_geometry
        diagnostic = deepcopy(scene.diagnostics)
        diagnostic['interplan_borrowing'] = dict(active=True, registration=registration)
        return borrowing_geometry(replace(scene, diagnostics=diagnostic), require_active=False)

    def register_borrowing_plan(self, scene, plan):
        """Register only the selected, source-bound candidate's native map area.

        The numerical process sends lane IDs and a frozen PUBLIC source chart,
        never a polygon granting itself permission. The official SDK rebuilds
        this area before accepting the next physical opposite-lane observation.
        A missing/cancelled update retains an already occupied bounded area solely
        for a currently observed return/braking manoeuvre; it cannot expand it.
        """
        if not self._borrowing_enabled():
            return
        payload = plan.diagnostics.get('interplan_borrowing', {})
        old = self._borrowing
        if (old is not None and plan.frame_id==scene.frame_id
                and math.isfinite(float(plan.time)) and abs(float(plan.time)-scene.time)<=1e-8
                and (not isinstance(payload,dict) or payload.get('execution_admitted') is not True)):
            # Superseding the old maneuver invalidates its control suffix.
            # Keep the physical return area for the next observation.
            old.get('reference_metadata',{}).pop('motion_witness',None)
        registration = payload.get('registration') if isinstance(payload, dict) else None
        if registration is None:
            return
        old = self._borrowing
        if (isinstance(registration, dict) and old is not None
                and registration.get('maneuver_id') == old['registration']['maneuver_id']
                and registration.get('phase') in ('cancelled', 'cancelled_before_borrow')
                and plan.frame_id == scene.frame_id and abs(float(plan.time)-scene.time) <= 1e-8):
            lanes = {lane.id: lane for lane in scene.lanes}
            source = unary_union([Polygon(lanes[key].polygon) for key in old['registration']['source_lane_ids']])
            body = self._body_polygon(scene.ego.position, scene.ego.heading, scene.ego.length, scene.ego.width)
            heading = project(np.asarray(old['registration']['source_route_points'], float), scene.ego.position)[2]
            if (not old.get('observed_outside_source', False) and covers_at_coordinate_precision(source,body)
                    and abs(_wrap(heading-scene.ego.heading)) <= .35):
                self._completed_borrowing_ids.add(registration['maneuver_id'])
                self._last_completed_borrowing = dict(active=False, phase='cancelled',
                    cancelled_before_borrow=True, observed_return_complete=False,
                    completion_time=float(scene.time), registration=deepcopy(plain(old['registration'])),
                    physical_lane_id=scene.ego.lane_id,
                    source_lane_id=scene.diagnostics.get('stable_navigation_lane_id',scene.ego.lane_id))
                self._borrowing = None
            else:
                old.update(last_selected_phase='returning', return_requested=True)
                old['registration']['phase'] = 'returning'
            return
        if (payload.get('active') is not True or payload.get('gap_accepted') is not True
                or payload.get('request_phase') == 'proposal'):
            return
        if (not plan.valid or plan.frame_id != scene.frame_id
                or not math.isclose(float(plan.time), scene.time, rel_tol=0., abs_tol=1e-8)):
            return
        if not isinstance(registration, dict) or registration.get('schema') != 'interplan-temporary-borrowing-1':
            raise ValueError('Malformed temporary-borrowing registration schema')
        registration = deepcopy(plain(registration))
        if not isinstance(registration.get('maneuver_id'), str) or not registration['maneuver_id']:
            raise ValueError('Borrowing registration requires a manoeuvre identity')
        if registration['maneuver_id'] in self._completed_borrowing_ids:
            # The worker may observe completion one request after the SDK's
            # full-body hold. An old phase cannot re-open a returned permission.
            return
        old = self._borrowing
        same = old is not None and registration['maneuver_id'] == old['registration']['maneuver_id']
        admitted = payload.get('execution_admitted')
        # A proposal alone cannot register a new maneuver. The selected
        # borrowing intent and its source map are independent of MPC residuals.
        if not same and (admitted is False or (self.require_execution_model and admitted is not True)):
            return
        if same:
            frozen = ('source_frame_id', 'source_time', 'source_route_points', 'source_lane_ids',
                      'source_anchor_lane_id', 'borrowed_lane_ids', 'entry_s', 'pass_s', 'return_s',
                      'additional_same_direction_lane_ids', 'max_duration_s', 'body_margin_m', 'max_lateral_m',
                      'side', 'lateral_extent_m')
            if any(registration.get(key) != old['registration'].get(key) for key in frozen):
                raise ValueError('An active borrowing registration cannot change its frozen map or deadline')
            geometry = old['geometry']
        else:
            if old is not None and not old.get('observed_return_complete', False):
                raise ValueError('Cannot replace a borrowing manoeuvre before an observed return')
            if (registration.get('source_frame_id') != scene.frame_id
                    or type(registration.get('source_time')) not in (int, float)
                    or abs(registration['source_time']-scene.time) > 1e-8):
                raise ValueError('Initial borrowing registration must use its current source observation')
            points = np.asarray(registration.get('source_route_points'), dtype=float)
            if (points.shape != scene.route.shape or not np.isfinite(points).all()
                    or not np.allclose(points, scene.route, rtol=0., atol=1e-6)):
                raise ValueError('Borrowing source chart differs from the current public navigation')
            source_ids = registration.get('source_lane_ids')
            prefix = scene.diagnostics.get('route_association', {}).get('reference_prefix', {}).get('lane_ids', [])
            expected_source_ids = list(dict.fromkeys(list(prefix)+list(scene.route_lane_ids)))
            if (not isinstance(source_ids, list) or not source_ids
                    or source_ids != expected_source_ids[:len(source_ids)]
                    or registration.get('source_anchor_lane_id') != scene.diagnostics.get(
                        'stable_navigation_lane_id', scene.ego.lane_id)):
                raise ValueError('Borrowing source lanes must retain current ordered public navigation')
            duration = registration.get('max_duration_s')
            if type(duration) not in (int, float) or not math.isfinite(duration) or not 0. < duration <= 30.:
                raise ValueError('Temporary borrowing needs a finite, at most 30-second deadline')
            body_margin = registration.get('body_margin_m', scene.ego.length/2+.5)
            if not math.isfinite(float(body_margin)) or not 0. <= body_margin <= scene.ego.length/2+1.:
                raise ValueError('Borrowing longitudinal body margin exceeds the real vehicle allowance')
            geometry = self._registration_geometry(scene, registration)
            if geometry is None:
                raise ValueError('Borrowing registration has no validated native corridor')
        timing_clock=payload.get('timing_clock')
        clock_required=(self.require_execution_model or admitted is True)
        from nine_grid.borrowing_timing import make_timing_clock,validate_timing_clock,sample_bounded_return_timing
        if same:
            previous_clock=old.get('timing_clock')
            if previous_clock is not None:
                validate_timing_clock(previous_clock,registration=registration,config=self.config)
                if timing_clock is not None and timing_clock!=previous_clock:
                    raise ValueError('An active borrowing timing clock cannot change')
                if admitted is True and timing_clock is None:
                    raise ValueError('A normal registered maneuver must carry its original timing clock')
                timing_clock=deepcopy(previous_clock)
            elif timing_clock is not None or (clock_required and admitted is True):
                raise ValueError('An existing unbound maneuver cannot acquire a later timing clock')
        elif timing_clock is not None or clock_required:
            validate_timing_clock(timing_clock,registration=registration,config=self.config)
            path=payload.get('traversal_points')
            if path is None:
                raise ValueError('Initial timing clock needs the selected complete traversal')
            options=self.config.get('interplan',{}).get('temporary_oncoming_borrowing',{})
            cap=payload.get('speed_cap_mps');floor=payload.get('minimum_traversal_speed_mps')
            progress_a=float(options.get('progress_acceleration',1.5))
            progress_j=float(options.get('progress_jerk',3.5))
            if (type(cap) not in (int,float) or not math.isfinite(cap) or cap<=0.
                    or type(floor) not in (int,float) or not math.isfinite(floor)
                    or floor!=float(options.get('traversal_speed_fraction',.8))*cap
                    or registration.get('speed_cap_mps')!=cap
                    or payload.get('traversal_acceleration_mps2',progress_a)!=progress_a
                    or payload.get('traversal_jerk_mps3',progress_j)!=progress_j):
                raise ValueError('Initial timing clock differs from the selected bounded schedule')
            expected=make_timing_clock(scene,registration,path,self.config,speed_cap=cap,
                minimum_speed=floor,progress_acceleration=progress_a,progress_jerk=progress_j)
            if timing_clock!=expected:
                raise ValueError('Initial timing clock is not bound to the actual selected source')
        if payload.get('normal_through_allowed') is False and admitted is True:
            if not same or not any(payload.get(key) for key in ('early_return','recovery_only','aborted_before_obstacle')):
                raise ValueError('A bounded return cannot create a new borrowing permission')
            sample_bounded_return_timing(payload.get('bounded_return_timing'),timing_clock,scene,self.config,[0.])
            if not np.array_equal(np.asarray(payload['bounded_return_timing']['path_points'],float),
                    np.asarray(payload.get('traversal_points'),float)):
                raise ValueError('Bounded return timing must bind its selected current reference')
        lane_table = {lane.id: lane for lane in scene.lanes}
        source_road = unary_union([Polygon(lane_table[key].polygon) for key in registration['source_lane_ids']])
        permitted = source_road.union(geometry['corridor']).intersection(scene.drivable)
        tolerance = float(self.config.get('mpc', {}).get('body_constraint_tolerance_m', .001))
        accepted = permitted.buffer(min(.01, max(0., tolerance)))
        metadata_keys = ('out_end_s', 'obstacle_ids', 'speed_cap_mps', 'offset_m', 'kind',
                         'side', 'traversal_points', 'world_path', 'settings',
                         'minimum_traversal_speed_mps', 'nominal_speed_cap_mps',
                         'traversal_acceleration_mps2', 'traversal_jerk_mps3',
                         'gap_review_end_world', 'early_return', 'physical_borrow_started',
                         'recovery_only', 'aborted_before_obstacle', 'early_return_end_s',
                         'remaining_duration_s', 'complete_since', 'motion_witness',
                         'normal_through_allowed','bounded_return_timing')
        metadata = {key: deepcopy(plain(payload[key])) for key in metadata_keys if key in payload}
        if timing_clock is not None:metadata['timing_clock']=deepcopy(timing_clock)
        if 'motion_witness' in metadata:
            witness=metadata['motion_witness']
            if (not isinstance(witness,dict) or witness.get('schema')!='interplan-selected-motion-1'
                    or witness.get('source_frame_id')!=plan.frame_id
                    or type(witness.get('source_time')) not in (int,float)
                    or not math.isfinite(witness['source_time'])
                    or abs(witness['source_time']-scene.time)>1e-8
                    or type(witness.get('step_s')) not in (int,float)
                    or not math.isfinite(witness['step_s'])
                    or abs(witness['step_s']-float(self.config.get('mpc',{}).get('step_s',.1)))>1e-10
                    or payload.get('execution_admitted') is not True):
                raise ValueError('Motion reference must bind the actual selected current plan')
            try:
                controls=np.asarray(witness.get('controls'),dtype=float)
                selected_controls=np.asarray(plan.controls,dtype=float)
            except (ValueError,TypeError) as exc:
                raise ValueError('Motion reference controls must match the selected plan') from exc
            if (controls.ndim!=2 or controls.shape[1]!=2 or not len(controls)
                    or controls.shape!=selected_controls.shape or not np.isfinite(controls).all()
                    or not np.array_equal(controls,selected_controls)):
                raise ValueError('Motion reference controls differ from the actual selected plan')
        for key in ('traversal_points', 'world_path'):
            if key in metadata:
                points = np.asarray(metadata[key], dtype=float)
                if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                        or not np.isfinite(points).all()):
                    raise ValueError('Borrowing reference metadata must have finite world XY points')
                # A reconnected reference can carry a Taylor prefix solely
                # for derivatives at its EXACT current observed anchor. It is
                # not an executable past manoeuvre or extra map permission.
                # Check the reference used to define map permission. The
                # selected MPC state sequence does not define or widen it.
                anchors = np.flatnonzero(np.linalg.norm(points-np.asarray(scene.ego.position), axis=1) <= 1e-6)
                future_points = points[int(anchors[0]):] if len(anchors) else points
                if not all(accepted.covers(Point(point)) for point in future_points):
                    raise ValueError('Borrowing reference metadata leaves its native permission')
        if not same:
            self._last_completed_borrowing = None
            self._borrowing = dict(registration=registration, geometry=geometry,
                timing_clock=deepcopy(timing_clock),
                registered_time=float(scene.time), registered_cursor=self.route_cursor,
                source_navigation_ids=list(scene.route_lane_ids),
                observed_outside_source=not covers_at_coordinate_precision(source_road,self._body_polygon(
                    scene.ego.position, scene.ego.heading, scene.ego.length, scene.ego.width)),
                return_since=None, observed_return_complete=False)
        else:
            self._borrowing['registration']['phase'] = registration.get('phase')
        self._borrowing.update(last_selected_frame_id=scene.frame_id, last_selected_time=float(scene.time),
                               last_selected_phase=registration.get('phase'))
        self._borrowing['reference_metadata'] = metadata

    def _borrowing_association(self, ego, lanes, time_s):
        """Return physical lane plus a separately verified public-route proxy."""
        stored = self._borrowing
        if not self._borrowing_enabled() or stored is None:
            return None
        registration, geometry = stored['registration'], stored['geometry']
        source_ids = registration['source_lane_ids']
        borrow_ids = registration['borrowed_lane_ids']+registration.get('additional_same_direction_lane_ids', [])
        if any(key not in lanes for key in source_ids+borrow_ids):
            raise ValueError('Registered borrowing native geometry disappeared from current map')
        source_road = unary_union([Polygon(lanes[key].polygon) for key in source_ids])
        point = Point(ego.position)
        body = self._body_polygon(ego.position, ego.heading, ego.length, ego.width)
        source_body_strict=bool(source_road.covers(body))
        source_body_covered=covers_at_coordinate_precision(source_road,body)
        if not source_body_covered:
            stored['observed_outside_source'] = True
        route = np.asarray(registration['source_route_points'], dtype=float)
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
        margin = float(registration.get('body_margin_m', 0.))
        begin, finish = max(0.,float(registration['entry_s'])-margin), min(
            float(distances[-1]),float(registration['return_s'])+margin)
        stations = np.r_[begin,distances[(distances>begin)&(distances<finish)],finish]
        chart = np.column_stack([np.interp(stations, distances, route[:,axis]) for axis in (0,1)])
        station, _, _ = project(chart, ego.position)
        s = station+begin
        source_candidates = []
        for index, key in enumerate(stored['source_navigation_ids']):
            arc, residual, heading = project(lanes[key].center, ego.position)
            difference = abs(_wrap(heading-ego.heading))
            if difference <= math.pi/2:
                line = LineString(lanes[key].center)
                foot = np.asarray(line.interpolate(arc).coords[0])
                longitudinal_error = abs(project(chart,foot)[0]-station)
                source_candidates.append((residual+difference+2*longitudinal_error,index,key,arc,difference))
        if not source_candidates:
            raise ValueError('Borrowing pose has no forward public source reference')
        _, _, proxy, _, source_angle = min(source_candidates)
        phase = str(stored.get('last_selected_phase', '')).lower()
        returning = phase in ('return', 'returning', 'abort', 'aborting', 'complete', 'completed', 'cancel', 'cancelled')
        if (source_body_covered and source_angle <= .35
                and (s >= float(registration['return_s'])-.35 or returning)):
            if stored['return_since'] is None:
                stored['return_since'] = float(time_s)
            if time_s-stored['return_since'] >= .3-1e-8:
                stored['observed_return_complete'] = True
                self._completed_borrowing_ids.add(registration['maneuver_id'])
                self._last_completed_borrowing = dict(active=False, phase='completed',
                    observed_return_complete=True, completion_time=float(time_s),
                    registration=deepcopy(registration),physical_lane_id=proxy,source_lane_id=proxy)
                self._borrowing = None
                return None
        else:
            stored['return_since'] = None
        # Before entry the vehicle may still be wholly on its original lane.
        # Only actual borrowed-area occupancy needs the opposite-heading exception.
        allowed = geometry['corridor'].union(source_road)
        if not allowed.buffer(.05).covers(point):
            raise ValueError('Actual borrowing pose left the bounded registered native corridor')
        candidates = []
        for key in dict.fromkeys(source_ids+borrow_ids):
            polygon = Polygon(lanes[key].polygon)
            covered = polygon.covers(point)
            if not covered and not polygon.buffer(.05).covers(point):
                continue
            arc, residual, heading = project(lanes[key].center, ego.position)
            candidates.append((not covered, residual, abs(_wrap(heading-ego.heading)), key, arc))
        if not candidates:
            raise ValueError('Borrowing observation does not occupy a registered native lane')
        _, residual, angle, physical, arc = min(candidates)
        expired = time_s > float(registration['source_time'])+float(registration['max_duration_s'])
        status = deepcopy(stored.get('reference_metadata', {}))
        status.update({key: deepcopy(value) for key,value in registration.items()
                       if key not in ('schema', 'phase')})
        status.update(active=True, committed=True, already_committed=True,
            registration_confirmed_by_sdk=True,
            registration=deepcopy(registration),
            phase=stored.get('last_selected_phase'), request_phase='registered_previous_plan',
            source_lane_id=proxy, physical_lane_id=physical,
            corridor_wkt=geometry['corridor'].wkt, borrow_corridor_wkt=geometry['borrow_corridor'].wkt,
            gap_accepted=False, expired=bool(expired),
            requires_return_or_brake=bool(expired or stored.get('return_requested', False)),
            observed_return_since=stored.get('return_since'),
            authorization_source='previous_selected_plan_and_native_map',
            last_selected_frame_id=stored.get('last_selected_frame_id'),
            source_heading_error_rad=source_angle,
            actual_body_within_registered_road=bool(covers_at_coordinate_precision(allowed,body)),
            actual_body_within_registered_road_strict=bool(allowed.covers(body)),
            actual_body_within_source_road_strict=source_body_strict,
            native_body_coverage_policy='unchanged_native_faces_with_float64_coordinate_precision_predicate')
        if stored.get('timing_clock') is not None:
            status['timing_clock']=deepcopy(stored['timing_clock'])
        if 'traversal_points' not in status:
            status['traversal_points'] = np.asarray(geometry['traversal_points'],float).tolist()
        association = dict(projection_residual_m=residual, lane_s_m=arc, valid=True,
            source='actual_current_pose_native_map_with_registered_temporary_borrowing',
            physical_heading_error_rad=angle, native_direction_unchanged=True)
        self._failure_context['temporary_borrowing'] = dict(
            registration=deepcopy(registration), physical_lane_id=physical,
            navigation_lane_id=proxy, observed_source_s_m=s, expired=bool(expired),
            current_gap_certificate=False,
            actual_body_within_registered_road=status['actual_body_within_registered_road'])
        return physical, association, proxy, status

    def failure_diagnostics(self):
        """Current observation/map evidence for an offline failure archive only."""
        result = deepcopy(self._failure_context)
        observation = self._last_observation
        container = getattr(observation, "tracked_objects", None)
        values = getattr(container, "tracked_objects", container) if container is not None else []
        tracks = []
        def finite(value):
            value = float(value)
            return value if math.isfinite(value) else None
        for item in values:
            pose, box = getattr(item, "center", None), getattr(item, "box", None)
            kind = getattr(item, "tracked_object_type", None)
            row = dict(id=str(getattr(item, "track_token", "")),
                       kind=str(getattr(kind, "fullname", getattr(kind, "name", "unknown"))))
            if pose is not None:
                row.update(position=[finite(pose.x), finite(pose.y)], heading=finite(pose.heading))
            velocity = getattr(item, "velocity", None)
            if velocity is not None:
                row["velocity"] = [finite(velocity.x), finite(velocity.y)]
            if box is not None:
                row.update(length=finite(box.length), width=finite(box.width))
            tracks.append(row)
        result["current_observed_objects"] = tracks
        result["bootstrap_velocity_alignment"] = deepcopy(self._history_velocity_alignment)
        result["unverified_bootstrap_position_evidence"] = deepcopy(self._bootstrap_position_evidence)
        return result

    def _block(self, key):
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        if str(key) not in self._route_blocks:
            obj = self.map_api.get_map_object(str(key), Layer.ROADBLOCK)
            if obj is None:
                obj = self.map_api.get_map_object(str(key), Layer.ROADBLOCK_CONNECTOR)
                if obj is not None:
                    self._connector_blocks.add(str(key))
            if obj is None:
                raise ValueError("Missing public roadblock: " + str(key))
            self._route_blocks[str(key)] = obj
        return self._route_blocks[str(key)]

    def _link_blocks(self):
        """Repair only directed gaps between ordered public roadblock waypoints."""
        result = [self.public_order[0]]
        for target in self.public_order[1:]:
            source = result[-1]
            if source == target:
                continue
            queue, visited, found = deque([(self._block(source), [source])]), {source}, None
            while queue:
                block, path = queue.popleft()
                if len(path) > 30:
                    continue
                for neighbor in block.outgoing_edges:
                    key = str(neighbor.id)
                    if key == target:
                        found = path + [key]
                        break
                    if key not in visited and key not in self.public_order:
                        visited.add(key)
                        queue.append((neighbor, path + [key]))
                if found:
                    break
            if found is None:
                raise ValueError("Public roadblock order has no directed connection: %s -> %s" % (source, target))
            result.extend(found[1:])
        return result

    def _lane(self, obj, fallback_speed):
        key = str(obj.id)
        cached = self._lane_cache.get(key)
        if cached is not None:
            return cached
        center = _clean([[point.x, point.y] for point in obj.baseline_path.discrete_path])
        polygon = obj.polygon
        if polygon.is_empty or not polygon.is_valid or polygon.geom_type != "Polygon":
            raise ValueError("Invalid public lane polygon: " + key)
        left, right = obj.adjacent_edges
        neighbors = lambda edge: str(edge.id) if edge is not None else None
        baseline = obj.baseline_path.linestring
        probes = [baseline.interpolate(fraction, normalized=True) for fraction in (.2, .4, .6, .8)]
        width = float(np.median([p.distance(obj.left_boundary.linestring) +
                                 p.distance(obj.right_boundary.linestring) for p in probes]))
        speed = obj.speed_limit_mps
        speed = float(speed) if speed is not None and math.isfinite(float(speed)) and speed > 0 else fallback_speed
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Invalid public lane width: " + key)
        boundaries = []
        for side, neighbor in (("left", left), ("right", right)):
            boundaries.append(dict(id=key + ":" + side, kind="virtual_lane_boundary",
                points=np.asarray(getattr(obj, side + "_boundary").linestring.coords, float).tolist(),
                crossable=neighbor is not None, marking="unknown",
                permission_source="nuplan_directed_lane_adjacency_assumption_no_paint_labels",
                geometry_source="nuplan_vector_lane_boundary_not_painted_line"))
        lane = Lane(key, center, np.asarray(polygon.exterior.coords, float), width, speed,
                    successors=[str(edge.id) for edge in obj.outgoing_edges],
                    left=neighbors(left), right=neighbors(right), boundaries=boundaries)
        self._lane_cache[key] = lane
        self.objects[key] = obj
        return lane

    def _map(self, ego):
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        layers = [Layer.LANE, Layer.LANE_CONNECTOR, Layer.CROSSWALK,
                  Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA]
        nearby = self.map_api.get_proximal_map_objects(Point2D(*ego.position), self.map_radius, layers)
        fallback = self.desired_speed
        lane_objects = {str(obj.id): obj for layer in (Layer.LANE, Layer.LANE_CONNECTOR)
                        for obj in nearby[layer]}
        if not self._route_blocks:
            self.public_order = self._link_blocks()
        # Public route geometry is known beforehand; keep it instead of losing
        # the goal or required turn at the edge of a moving spatial query.
        for block_id in self.public_order:
            for obj in self._block(block_id).interior_edges:
                lane_objects[str(obj.id)] = obj
        if self._borrowing is not None:
            # The immutable public map does not disappear when the moving
            # proximal query drops a lane just passed during this manoeuvre.
            # Keep only previously registered native map objects, never actors.
            registration = self._borrowing['registration']
            for key in registration['borrowed_lane_ids']+registration.get('additional_same_direction_lane_ids', []):
                if key in self.objects:
                    lane_objects.setdefault(key, self.objects[key])
        lanes = {key: self._lane(obj, fallback) for key, obj in lane_objects.items()}
        self._connector_blocks.update(str(obj.get_roadblock_id()) for obj in nearby[Layer.LANE_CONNECTOR])
        if not lanes:
            raise ValueError("No usable current map lanes")
        road_parts = [obj.polygon for layer in (Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA)
                      for obj in nearby[layer] if not obj.polygon.is_empty and obj.polygon.is_valid]
        road_parts.extend(self._block(key).polygon for key in self.public_order)
        road = unary_union(road_parts)
        if road.is_empty or not road.is_valid or road.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError("Official drivable map layers are empty or invalid")
        crosswalks = [np.asarray(obj.polygon.exterior.coords, float).tolist()
                      for obj in nearby[Layer.CROSSWALK] if obj.polygon.geom_type == "Polygon"]
        return lanes, road, crosswalks

    def _associate(self, actor, lanes, *, strict=False):
        candidates = []
        evidence = []
        previous = lanes.get(self.previous_physical_lane_id or self.previous_lane_id) if strict else None
        active_order = self.public_order[self.route_cursor:self.route_cursor + 3]
        for key, lane in lanes.items():
            arc, residual, heading = project(lane.center, actor.position)
            difference = abs(_wrap(heading - actor.heading))
            polygon = Polygon(lane.polygon)
            inside = polygon.covers(Point(actor.position))
            covers = inside or polygon.buffer(.05).covers(Point(actor.position))
            block = str(self.objects[key].get_roadblock_id())
            relation = ("previous_lane" if previous is not None and key == previous.id else
                        "direct_successor" if previous is not None and key in previous.successors else
                        "adjacent_lane" if previous is not None and key in (previous.left, previous.right) else
                        "unconnected_or_initial")
            rejection = None
            if difference > math.pi / 2:
                rejection = "opposite_heading"
            elif not covers and residual > lane.width / 2 + (2. if strict else .5):
                rejection = "outside_current_lane_geometry"
            if strict:
                evidence.append(dict(lane_id=key, roadblock_id=block, inside_polygon=bool(inside),
                    within_boundary_tolerance=bool(covers), projection_residual_m=residual,
                    heading_error_rad=difference, lane_s_m=arc, relation=relation, rejection=rejection))
            if rejection is not None:
                continue
            if strict:
                # Geometry is authoritative. Topology only disambiguates lanes
                # that actually cover the observed centre; never snap a real
                # wrong turn or a completed parallel lane change onto the route.
                containment = 0 if inside else (1 if covers else 2)
                continuity = {"previous_lane": 0, "direct_successor": 1, "adjacent_lane": 2}.get(relation, 3)
                order = active_order.index(block) if block in active_order else len(active_order)
                rank = (containment, continuity if containment < 2 else 3,
                        order if containment < 2 else len(active_order), residual + difference, key)
            else:
                rank = (not covers, residual + difference, key)
            candidates.append((rank, key, residual, arc))
        if strict:
            self._failure_context["association_candidates"] = sorted(evidence,
                key=lambda row: (row["rejection"] is not None, row["projection_residual_m"],
                                 row["heading_error_rad"], row["lane_id"]))[:32]
        if not candidates:
            if strict:
                raise ValueError("Current ego cannot be associated with nearby directed map geometry")
            return None, None
        if strict:
            # Continuity is a tie-break within a small geometric ambiguity,
            # not a reason to retain an old lane whose tangent/centre is now
            # materially worse than the current observation's best match.
            geometric = min(candidates, key=lambda item: (item[0][0], item[0][3], item[1]))
            best_rank, best_key, best_residual, _ = geometric
            angles = {row["lane_id"]: row["heading_error_rad"] for row in evidence}
            # At a junction several turn connectors can share an entrance
            # and cover the same pose. Within the original combined tie
            # tolerance, a better heading match may compensate for lateral
            # error only while both baselines still run under the ego body.
            def shared_entrance(item):
                rank, key, residual, _ = item
                entering = previous is not None and key in previous.successors
                target = 1 if entering else 0
                if (previous is None or previous.id != self.previous_lane_id
                        or rank[0] != 0 or (not entering and key != previous.id)
                        or target >= len(active_order) or rank[2] != target
                        or best_rank[2] < len(active_order)
                        or max(residual, best_residual) > actor.width / 2
                        or angles[key] > min(.35, angles[best_key])
                        or active_order[target] not in self._connector_blocks
                        or str(self.objects[best_key].get_roadblock_id()) not in self._connector_blocks):
                    return False
                return any(self._continuous_successor(lanes, source.id, key)
                           and self._continuous_successor(lanes, source.id, best_key)
                           for source in ([previous] if entering else lanes.values()))

            plausible = [item for item in candidates
                if item[0][0] == best_rank[0] and item[0][3] <= best_rank[3] + .25
                and angles[item[1]] <= angles[best_key] + .15
                and (item[2] <= best_residual + .25 or shared_entrance(item))]
            # At a shared connector seam, the previous *navigation* lane
            # can already be one occurrence ahead of the physical polygon.
            # At a merge, a closer inbound baseline may be unreachable
            # from the observed lane. Require evidence on the current span.
            retained = next((item for item in candidates if item[1] == self.previous_lane_id), None)
            overlap = None
            if (previous is not None and retained is not None and retained not in plausible and active_order
                    and retained[0][0] == best_rank[0] == 0 and retained[0][2] == 0
                    and best_rank[2] == len(active_order)
                    and active_order[0] in self._connector_blocks
                    and str(self.objects[best_key].get_roadblock_id()) in self._connector_blocks
                    and max(retained[2], best_residual) <= actor.width / 2
                    and angles[retained[1]] <= min(.35, angles[best_key] + .15)):
                overlap = self._connector_overlap(actor, lanes, previous, best_key, angles)
                if overlap is not None:
                    plausible.append(retained)
            _, key, residual, arc = min(plausible or [geometric])
            self._failure_context["association_policy"] = dict(
                geometry_first=True, topology_tie_score_tolerance=.25,
                topology_tie_heading_tolerance_rad=.15,
                connector_overlap=overlap,
                geometric_best_lane_id=best_key, topological_tie_lane_ids=[item[1] for item in plausible])
        else:
            _, key, residual, arc = min(candidates)
        if strict:
            self._failure_context["selected_lane_id"] = key
            self._failure_context["selected_roadblock_id"] = str(self.objects[key].get_roadblock_id())
        return key, dict(projection_residual_m=residual, lane_s_m=arc,
                         valid=True, source="actual_current_pose_native_map")

    def _connector_overlap(self, ego, lanes, previous, other, angles):
        """Disambiguate the existing ordered connector, never advance a cursor."""
        lane = lanes[self.previous_lane_id]
        observed = self._navigation_observation
        if observed is None:
            return None
        face = Polygon(previous.polygon)
        if not face.covers(Point(observed["position"])):
            return None
        if previous.id != lane.id:
            # The previously verified connector started before its polygon.
            # Both turns must come from that exact physical predecessor.
            if (self.route_cursor == 0 or str(self.objects[previous.id].get_roadblock_id())
                    != self.public_order[self.route_cursor - 1]
                    or not self._continuous_successor(lanes, previous.id, lane.id)
                    or not self._continuous_successor(lanes, previous.id, other)
                    or angles[lane.id] >= angles[other]):
                return None
            face = face.union(Polygon(lane.polygon))
            junction = "shared_entry_after_polygon_lag"
        else:
            # Both connectors must feed the very same next ordered lane.
            if (self.route_cursor + 1 >= len(self.public_order)
                    or not any(self._continuous_successor(lanes, lane.id, key)
                               and self._continuous_successor(lanes, other, key)
                               and str(self.objects[key].get_roadblock_id()) == self.public_order[self.route_cursor + 1]
                               for key in lane.successors)):
                return None
            junction = "shared_exit"
        span = self._observed_lane_span(ego, lane, face)
        return dict(kind=junction, lane_id=lane.id, **span) if span is not None else None

    def _observed_lane_span(self, ego, lane, face):
        """Check forward motion on one baseline and native coverage of both spans."""
        before = np.asarray(self._navigation_observation["position"])
        line = LineString(lane.center)
        start, r0, _ = project(lane.center, before)
        finish, r1, tangent = project(lane.center, ego.position)
        motion = self._observed_travel_bound(ego)
        limit = motion["maximum_distance_m"]
        if (motion["dt_s"] <= 0 or not line.is_simple or line.is_ring
                or not 0 < start <= finish < line.length
                or max(finish - start, np.linalg.norm(ego.position - before)) > limit
                or max(r0, r1) > min(ego.width, lane.width) / 2
                or abs(_wrap(ego.heading - tangent)) > .35):
            return None
        chord = LineString([before, ego.position]) if not np.array_equal(before, ego.position) else Point(before)
        if not (covers_at_coordinate_precision(face, chord)
                and covers_at_coordinate_precision(face, substring(line, start, finish))):
            return None
        return dict(previous_s_m=start, current_s_m=finish, observed_motion=motion)

    def _bind_mission_goal(self, lanes, groups):
        """Associate the supplied goal with its actual ordered public route.

        interPlan can keep the original full-log roadblock list while supplying
        a shorter scenario's expert goal. The last roadblock is consequently
        not necessarily the roadblock containing PlannerInitialization's goal.
        """
        if self._goal_binding is not None:
            return self._goal_binding
        goal_position = np.array([float(self.goal.x), float(self.goal.y)])
        public = set(self.public_order)
        goal_lanes = [lane for lane in lanes.values() if groups[lane.id] in public]
        if not goal_lanes:
            raise ValueError("Mission-goal public route has no native lane geometry")
        def goal_rank(lane):
            _, residual, heading = project(lane.center, goal_position)
            difference = abs(_wrap(heading - self.goal.heading))
            return (difference > math.pi / 2, Polygon(lane.polygon).distance(Point(goal_position)),
                    residual, difference, lane.id)
        goal_lane = min(goal_lanes, key=goal_rank)
        rank = goal_rank(goal_lane)
        if rank[0] or rank[1] > 3.:
            raise ValueError("Mission goal cannot be associated with its directed public roadblock")
        goal_block = groups[goal_lane.id]
        occurrences = [i for i, key in enumerate(self.public_order) if key == goal_block]
        # Keep explicitly ordered loops. A repeated goal block is not a reason
        # to skip the intervening route or rebind to a different lap each frame.
        self._goal_binding = dict(lane_id=goal_lane.id, roadblock_id=goal_block,
            route_index=occurrences[-1], matching_route_indices=occurrences,
            polygon_distance_m=rank[1], baseline_residual_m=rank[2], heading_error_rad=rank[3],
            policy="original_goal_geometry_direction_and_last_ordered_roadblock_occurrence")
        return self._goal_binding

    def _goal_exit_boundary(self, ego, lanes, goal_lane, groups, binding):
        """Handle the one observed step before the official goal-stop check.

        Official interPlan asks for a trajectory before propagate() checks the
        current state against its goal. This is a bounded directed transition,
        not permission to resume a route suffix or claim official completion.
        """
        current = lanes[ego.lane_id]
        distance = float(np.linalg.norm(ego.position - [self.goal.x, self.goal.y]))
        limit = max(ego.length, .2 * float(np.linalg.norm(ego.velocity)) + ego.length / 2)
        if (self.route_cursor != binding["route_index"] or self.previous_lane_id != goal_lane.id
                or current.id not in goal_lane.successors
                or groups[current.id] == binding["roadblock_id"]
                or np.linalg.norm(goal_lane.center[-1] - current.center[0]) > 2.
                or distance > limit):
            return None
        route = current.center.copy()
        arc, residual, _ = project(route, ego.position)
        if arc > limit:
            return None
        return route, [current.id], groups, dict(route_s=arc, projection_residual_m=residual,
            valid=True, route_cursor=self.route_cursor, public_roadblock_ids=self.public_order,
            selected_navigation_lane_ids=[current.id], source="observed_directed_goal_exit_boundary",
            goal_world=[float(self.goal.x), float(self.goal.y), float(self.goal.heading)],
            goal_lane_id=goal_lane.id, goal_route_index=binding["route_index"],
            goal_roadblock_id=binding["roadblock_id"], goal_association=dict(binding),
            goal_exit_pending_official_check=True,
            adjacent_navigation_intent=dict(source="public_mission_goal_boundary",
                source_lane_id=current.id, goal_lane_id=goal_lane.id, remaining_lane_changes=0,
                candidate_remaining_lane_changes={}, next_lane_id=None, next_direction=None))

    @staticmethod
    def _continuous_successor(lanes, source, target):
        return bool(source in lanes and target in lanes and target in lanes[source].successors
                    and np.linalg.norm(lanes[source].center[-1] - lanes[target].center[0]) <= 2.)

    def _connector_bridge(self, current, lanes, groups, end):
        """A native alternative connector may rejoin the next public road.

        No roadblock containing road lanes may be skipped. The observed entry
        must be a direct successor of the preceding actual lane; a route-wide
        nearest-lane search or an arbitrary detour is never used.
        """
        cached = self._route_bridge
        if cached is not None and cached["source_cursor"] == self.route_cursor:
            path = cached["lane_path"]
            if current.id in path[:-1]:
                index = path.index(current.id)
                if (self.previous_lane_id == current.id or
                        self._continuous_successor(lanes, self.previous_lane_id, current.id)):
                    return path[index:], cached["join_index"]
            return None
        previous = lanes.get(self.previous_lane_id)
        if (previous is None or groups.get(previous.id) != self.public_order[self.route_cursor]
                or groups[current.id] not in self._connector_blocks
                or not self._continuous_successor(lanes, previous.id, current.id)):
            return None
        for join in range(self.route_cursor + 1, min(end, self.route_cursor + 5)):
            skipped = self.public_order[self.route_cursor + 1:join]
            if any(key not in self._connector_blocks for key in skipped):
                break
            target_block = self.public_order[join]
            queue, found = deque([[current.id]]), None
            while queue:
                path = queue.popleft()
                if len(path) > 5:
                    continue
                for successor in lanes[path[-1]].successors:
                    if successor in path or not self._continuous_successor(lanes, path[-1], successor):
                        continue
                    block = groups[successor]
                    if block == target_block:
                        found = path + [successor]
                        break
                    if block in self._connector_blocks and block not in self.public_order:
                        queue.append(path + [successor])
                if found is not None:
                    break
            if found is not None:
                self._route_bridge = dict(source_cursor=self.route_cursor, join_index=join,
                    lane_path=found, skipped_connector_ids=list(skipped),
                    policy="observed_native_connector_entry_to_next_ordered_public_block")
                return found, join
        return None

    def _observed_travel_bound(self, ego):
        observed = self._navigation_observation
        dt = float(self._failure_context["time"] - observed["time"])
        initial_speed = float(np.linalg.norm(observed["velocity"]))
        current_speed = float(np.linalg.norm(ego.velocity))
        acceleration = float(self.config.get("mpc", {}).get("acceleration_max_mps2", 3.))
        # One allowance over the entire transition, never per native segment.
        tolerance = 2.
        upper = max(initial_speed, current_speed) * dt + .5 * acceleration * dt ** 2 + tolerance
        return dict(dt_s=dt, previous_speed_mps=initial_speed, current_speed_mps=current_speed,
                    acceleration_max_mps2=acceleration, geometry_allowance_m=tolerance,
                    maximum_distance_m=upper, allowance_policy="one_global_2m_allowance_not_per_segment")

    def _navigation_after_return(self, ego, lanes):
        """Retain an observed successor baseline while its predecessor polygon lags.

        A registered return can finish after crossing the baseline seam, before
        crossing the polygon seam. Keep the physical association unchanged. Only
        the same two consecutive native lanes can support the existing cursor.
        """
        physical = lanes[ego.lane_id]
        stable = lanes.get(self.previous_lane_id)
        if (stable is None or stable.id == physical.id or self._navigation_observation is None
                or self.previous_physical_lane_id != physical.id or self.route_cursor == 0
                or str(self.objects[physical.id].get_roadblock_id()) != self.public_order[self.route_cursor - 1]
                or str(self.objects[stable.id].get_roadblock_id()) != self.public_order[self.route_cursor]
                or not self._continuous_successor(lanes, physical.id, stable.id)):
            return ego
        before = np.asarray(self._navigation_observation["position"])
        physical_end = LineString(physical.center).length
        for point in (before, ego.position):
            if project(physical.center, point)[0] < physical_end - 1e-7:
                return ego
        span = self._observed_lane_span(ego, stable, Polygon(physical.polygon))
        if span is None:
            return ego
        self._failure_context["retained_successor"] = dict(
            physical_lane_id=physical.id, navigation_lane_id=stable.id, **span)
        return replace(ego, lane_id=stable.id)

    def _ordered_advance(self, ego, current, target_index, lanes, groups):
        """Verify an observed transition before advancing a public occurrence.

        Being located on a later public block is not proof that its earlier
        roads were traversed. Between consecutive observations, a short chain
        of native connector segments may be crossed, but an unobserved public
        road cannot be silently counted as completed. Alternative connectors
        can rejoin only the join occurrence retained by an existing bridge.
        """
        previous = lanes.get(self.previous_lane_id)
        evidence = dict(from_cursor=self.route_cursor, to_cursor=target_index,
            previous_lane_id=self.previous_lane_id, current_lane_id=current.id,
            policy="observed_native_successors;ordered_occurrences;no_unobserved_public_road_skip")
        self._failure_context["navigation"]["ordered_advance"] = evidence
        def observed_motion_allows(path):
            observed = self._navigation_observation
            if observed is None:
                evidence["motion_check"] = "no_previous_snapshot_anchor_for_direct_adapter_call"
                return True
            motion = self._observed_travel_bound(ego)
            dt, upper = motion["dt_s"], motion["maximum_distance_m"]
            previous_s, previous_residual, _ = project(lanes[path[0]].center, np.asarray(observed["position"]))
            current_s, _, _ = project(lanes[path[-1]].center, ego.position)
            distance = float(LineString(lanes[path[0]].center).length) - previous_s + current_s
            distance += sum(float(LineString(lanes[key].center).length) for key in path[1:-1])
            distance += sum(float(np.linalg.norm(lanes[a].center[-1] - lanes[b].center[0]))
                            for a, b in zip(path, path[1:]))
            endpoint_distance = distance
            prefix_bridge = None
            overlap_bridge = None
            if dt > 0 and distance > upper and len(path) == 2:
                # A successor's polygon may begin well before its baseline.
                # Changing native polygon membership there does not mean that
                # the untravelled predecessor baseline tail was just driven.
                # Reproject only these two observed poses onto this already
                # verified direct native edge; never search another road/lap.
                first, last = lanes[path[0]], lanes[path[-1]]
                before = np.asarray(observed["position"], dtype=float)
                prefix_s, prefix_residual, prefix_heading = project(last.center, ego.position)
                prefix_offset = float(np.dot(ego.position - last.center[0],
                    [math.cos(prefix_heading), math.sin(prefix_heading)]))
                native = unary_union([Polygon(first.polygon), Polygon(last.polygon)])
                prefix_case = (prefix_s <= 1e-7 and prefix_offset < -1e-7
                        and prefix_residual > last.width / 2 + .3
                        and Polygon(first.polygon).covers(Point(before))
                        and Polygon(last.polygon).covers(Point(ego.position))
                        and abs(_wrap(ego.heading - prefix_heading)) <= .35)
                # Native polygons may hand off AFTER their common baseline
                # endpoint. The previous pose then already has positive arc
                # on this direct successor although its polygon is still the
                # predecessor's. Charging that arc again invents travel.
                first_length=float(LineString(first.center).length)
                last_length=float(LineString(last.center).length)
                end_tangent=first.center[-1]-first.center[-2]
                end_tangent=end_tangent/float(np.linalg.norm(end_tangent))
                previous_end_offset=float(np.dot(before-first.center[-1],end_tangent))
                successor_before_s, _, _ = project(last.center,before)
                overlap_case=bool(previous_s >= first_length-1e-7 and previous_end_offset>1e-7
                    and 1e-7 < successor_before_s < prefix_s < last_length-1e-7
                    and Polygon(first.polygon).covers(Point(before))
                    and Polygon(last.polygon).covers(Point(ego.position))
                    and abs(_wrap(ego.heading-prefix_heading))<=.35)
                # On a curved entry the successor's tangent can be several
                # metres ahead. Check the tangent at the observed position
                # on the continuous predecessor arc, with full span coverage.
                curved_prefix = prefix_residual > last.width/2+.3
                handoff_heading = math.atan2(end_tangent[1], end_tangent[0]) if curved_prefix else ego.heading
                predecessor_case=bool(not prefix_case and target_index == self.route_cursor+1
                    and groups[first.id] == self.public_order[self.route_cursor]
                    and groups[last.id] == self.public_order[target_index]
                    and prefix_s <= 1e-7 and prefix_offset < -1e-7
                    and abs(_wrap(handoff_heading-prefix_heading)) <= .35
                    and Polygon(first.polygon).covers(Point(before))
                    and Polygon(last.polygon).covers(Point(ego.position)))
                if prefix_case or overlap_case or predecessor_case:
                    chart = _clean(np.vstack([first.center, last.center]))
                    start, start_residual, _ = project(chart, before)
                    finish, finish_residual, tangent = project(chart, ego.position)
                    observed_distance = finish - start
                    displacement = float(np.linalg.norm(ego.position - before))
                    # This is a geometric bridge between the two actual
                    # observations, not an invented executed trajectory.
                    observed_bridge = LineString([before, ego.position])
                    strict_covered = bool(native.covers(observed_bridge))
                    covered = bool(strict_covered or covers_at_coordinate_precision(native, observed_bridge))
                    chart_line=LineString(chart)
                    native_chart_covered=True
                    if overlap_case:
                        native_chart_covered=bool(chart_line.is_simple and not chart_line.is_ring
                            and start>first_length and finish>start
                            and covers_at_coordinate_precision(native,substring(chart_line,start,finish)))
                    elif predecessor_case:
                        native_chart_covered=bool(chart_line.is_simple and not chart_line.is_ring
                            and 0 < start < finish < first_length
                            and covers_at_coordinate_precision(native,substring(chart_line,start,finish)))
                    accepted = bool(covered and native_chart_covered and 0 < observed_distance <= upper and displacement <= upper
                        and start_residual <= first.width / 2 + .3
                        and finish_residual <= first.width / 2 + .3
                        and abs(_wrap(ego.heading - tangent)) <= .35)
                    review = dict(valid=accepted,
                        policy=("observed_direct_native_overlap_common_chart;unchanged_travel_bound" if overlap_case else
                            "observed_direct_native_curved_prefix_common_chart;unchanged_travel_bound" if predecessor_case and curved_prefix else
                            "observed_direct_native_near_prefix_common_chart;unchanged_travel_bound" if predecessor_case else
                            "observed_direct_native_prefix_common_chart;unchanged_travel_bound"),
                        lane_path=list(path), previous_chart_s_m=start, current_chart_s_m=finish,
                        previous_residual_m=start_residual, current_residual_m=finish_residual,
                        current_baseline_residual_m=prefix_residual,
                        current_baseline_prefix_offset_m=prefix_offset,
                        projected_travel_m=observed_distance, actual_displacement_m=displacement,
                        observed_position_bridge_inside_native_union=covered,
                        observed_position_bridge_strict_native_covers=strict_covered,
                        observed_position_bridge_roundoff_qualified=bool(covered and not strict_covered),
                        native_union_coverage_policy='strict_covers_or_bounded_float64_coordinate_roundoff')
                    if overlap_case:
                        review.update(previous_baseline_s_m=previous_s,previous_baseline_residual_m=previous_residual,
                            previous_baseline_forward_endpoint_offset_m=previous_end_offset,
                            previous_successor_s_m=successor_before_s,native_common_chart_span_covered=native_chart_covered)
                        overlap_bridge=review
                    else:
                        if predecessor_case:
                            review.update(previous_baseline_s_m=previous_s,
                                native_common_chart_span_covered=native_chart_covered,
                                predecessor_baseline_length_m=first_length)
                        prefix_bridge=review
                    if accepted:
                        distance = observed_distance
            evidence["observed_motion"] = dict(motion, native_path_distance_m=distance,
                                               valid=bool(dt > 0 and distance <= upper))
            if prefix_bridge is not None:
                evidence["observed_motion"].update(baseline_endpoint_distance_m=endpoint_distance,
                    native_prefix_bridge=prefix_bridge)
            if overlap_bridge is not None:
                evidence["observed_motion"].update(baseline_endpoint_distance_m=endpoint_distance,
                    native_overlap_bridge=overlap_bridge)
            return dt > 0 and distance <= upper
        if self.previous_lane_id is None:
            evidence.update(valid=True, reason="initial_observed_pose_earliest_matching_occurrence")
            return True
        if previous is None:
            evidence.update(valid=False, reason="previous_observed_lane_geometry_missing")
            return False
        bridge = self._route_bridge
        if (bridge is not None and bridge["source_cursor"] == self.route_cursor
                and bridge["join_index"] == target_index and previous.id in bridge["lane_path"][:-1]):
            retained = bridge["lane_path"]
            start = retained.index(previous.id)
            path = retained[start:-1] + [current.id]
            if (all(self._continuous_successor(lanes, a, b) for a, b in zip(path, path[1:]))
                    and observed_motion_allows(path)):
                evidence.update(valid=True, reason="verified_connector_bridge_rejoin", lane_path=path)
                return True
        if groups[previous.id] != self.public_order[self.route_cursor]:
            evidence.update(valid=False, reason="previous_lane_not_on_expected_public_occurrence_or_bridge")
            return False
        queue = deque([(previous.id, self.route_cursor, [previous.id])])
        visited = {(previous.id, self.route_cursor)}
        while queue:
            identity, index, path = queue.popleft()
            if len(path) >= 12:
                continue
            for successor in lanes[identity].successors:
                if not self._continuous_successor(lanes, identity, successor):
                    continue
                block = groups[successor]
                next_index = (index if block == self.public_order[index] else
                              index + 1 if index < target_index and block == self.public_order[index + 1] else None)
                if next_index is None or next_index > target_index:
                    continue
                if successor == current.id and next_index == target_index:
                    if observed_motion_allows(path + [successor]):
                        evidence.update(valid=True, reason="ordered_native_transition", lane_path=path + [successor])
                        return True
                    continue
                # The previous road may have several native longitudinal
                # segments; any intermediate NEW public occurrence must be a
                # connector, not a road skipped by a route-wide graph search.
                if next_index > self.route_cursor and block not in self._connector_blocks:
                    continue
                node = (successor, next_index)
                if node not in visited:
                    visited.add(node)
                    queue.append((successor, next_index, path + [successor]))
        evidence.update(valid=False, reason=("native_path_exceeds_observed_travel_bound"
            if evidence.get("observed_motion", {}).get("valid") is False else
            "no_observed_ordered_native_transition_without_public_road_skip"))
        return False

    def _reference_prefix(self, ego, current, route, lanes, groups):
        """Complete a truncated source chart with verified native incoming tails.

        nuPlan lane polygons can begin before their own baseline. This prefix
        supplies map geometry for the already occupied approach and rear range;
        it never changes the current lane, public route cursor or mission.
        """
        arc, _, heading = project(current.center, ego.position)
        along = arc
        if arc < 1e-6:
            along = min(0., float(np.dot(ego.position - current.center[0],
                                        [math.cos(heading), math.sin(heading)])))
        rear = float(self.config.get("planning_objects", {}).get("rear_m", 20.))
        needed = max(0., rear - along)
        evidence = dict(lane_ids=[], length_m=0., required_rear_m=rear,
            source_lane_id=current.id, source_baseline_s_m=arc,
            policy="verified_native_incoming_geometry_only;chart_prefix_not_task_progress")
        if needed <= 1e-6:
            return route, current.center, evidence
        parts, visited, tail, occurrence = [], {current.id}, current, self.route_cursor
        history = [row for row in ego.history if row.get("observed") is True]
        history.append(dict(position=ego.position.tolist(), heading=ego.heading))
        while needed > 1e-6 and len(parts) < 8:
            candidates = []
            for identity, candidate in lanes.items():
                if identity in visited or not self._continuous_successor(lanes, identity, tail.id):
                    continue
                group = groups[identity]
                previous_index = (occurrence if group == groups[tail.id] else
                                  occurrence - 1 if occurrence > 0 and group == self.public_order[occurrence - 1] else None)
                observed = identity == self.previous_lane_id
                if previous_index is None and not observed:
                    continue
                matches = []
                length = float(LineString(candidate.center).length)
                for row in history:
                    s, residual, tangent = project(candidate.center, np.asarray(row["position"]))
                    angle = abs(_wrap(tangent - row.get("heading", ego.heading)))
                    if 1e-6 < s < length - 1e-6 and residual <= candidate.width / 2 + .3 and angle <= .35:
                        matches.append(residual + angle)
                candidates.append((not observed, not bool(matches), min(matches) if matches else float("inf"),
                                   identity, previous_index))
            supported = [candidate for candidate in candidates if not candidate[0] or not candidate[1]]
            # A unique directed public predecessor is also unambiguous map
            # evidence when the supplied history starts at the current lane.
            choices = supported or (candidates if len(candidates) == 1 else [])
            if not choices:
                evidence["stopped_reason"] = "no_unambiguous_observed_or_public_native_predecessor"
                break
            _, _, _, identity, previous_index = min(choices)
            predecessor = lanes[identity]
            points = predecessor.center
            lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            gap = float(np.linalg.norm(points[-1] - tail.center[0]))
            start = max(0., float(lengths[-1]) - max(1e-3, needed - gap))
            first = np.array([np.interp(start, lengths, points[:, axis]) for axis in (0, 1)])
            piece = _clean(np.vstack([first, points[lengths > start + 1e-7]]))
            parts.insert(0, piece)
            evidence["lane_ids"].insert(0, identity)
            added = float(LineString(piece).length) + gap
            evidence["length_m"] += added
            needed -= added
            visited.add(identity)
            tail = predecessor
            if previous_index is not None:
                occurrence = previous_index
        if not parts:
            return route, current.center, evidence
        return (_clean(np.vstack(parts + [route])),
                _clean(np.vstack(parts + [current.center])), evidence)

    def _navigation(self, ego, lanes):
        current = lanes[ego.lane_id]
        block = str(self.objects[current.id].get_roadblock_id())
        groups = {key: str(self.objects[key].get_roadblock_id()) for key in lanes}
        binding = self._bind_mission_goal(lanes, groups)
        self._failure_context["navigation"] = dict(current_lane_id=current.id,
            current_roadblock_id=block, current_lane_successors=list(current.successors),
            current_block_successors=[str(item.id) for item in self._block(block).outgoing_edges],
            route_cursor=self.route_cursor, expected_roadblock_id=self.public_order[self.route_cursor],
            goal_association=deepcopy(binding), connector_bridge=deepcopy(self._route_bridge))
        goal_lane = lanes[binding["lane_id"]]
        exit_boundary = self._goal_exit_boundary(ego, lanes, goal_lane, groups, binding)
        if exit_boundary is not None:
            return exit_boundary
        end = binding["route_index"] + 1
        indices = [i for i in range(self.route_cursor, end) if self.public_order[i] == block]
        if not indices:
            # Only a real immediate predecessor may join the retained route.
            # A discarded suffix or an earlier lap must not become a new route.
            if block in self.public_order:
                raise ValueError("Ego left the retained ordered route to the original mission goal")
            bridge = self._connector_bridge(current, lanes, groups, end)
            if bridge is not None:
                path, join = bridge
                connector_order = []
                for key in path[:-1]:
                    if not connector_order or groups[key] != connector_order[-1]:
                        connector_order.append(groups[key])
                order = connector_order + self.public_order[join:end]
                self._failure_context["navigation"]["connector_bridge"] = deepcopy(self._route_bridge)
            elif (self.previous_lane_id is None and self.route_cursor == 0
                    and self.public_order[0] in {str(item.id) for item in self._block(block).outgoing_edges}):
                order = [block] + self.public_order[:end]
            else:
                raise ValueError("Ego left the ordered public route; no arbitrary global route projection")
        else:
            target_index = min(indices)
            if target_index > self.route_cursor and not self._ordered_advance(ego, current, target_index, lanes, groups):
                raise ValueError("Public route occurrence transition invalid: cannot skip unobserved public roads or exceed observed travel bound")
            self.route_cursor = target_index
            order = self.public_order[self.route_cursor:end]
            self._route_bridge = None
        # Separate mission routing from the *current* geometric reference.
        # A final goal three lanes away must not become today's Frenet source.
        nodes = {(index, key) for index, roadblock in enumerate(order)
                 for key in lanes if groups[key] == roadblock}
        reverse, forward = {}, {}
        for node in nodes:
            index, key = node
            lane = lanes[key]
            edges = []
            for successor in lane.successors:
                if successor not in lanes:
                    continue
                gap = float(np.linalg.norm(lane.center[-1] - lanes[successor].center[0]))
                if gap > 2.:
                    continue
                for next_index in (index, index + 1):
                    target = (next_index, successor)
                    if target in nodes:
                        edges.append((target, 0, float(LineString(lane.center).length + gap)))
            for adjacent in (lane.left, lane.right):
                target = (index, adjacent)
                if target in nodes and self._adjacent_valid(lane, lanes[adjacent]):
                    edges.append((target, 1, 0.))
            forward[node] = edges
            for target, changes, length in edges:
                reverse.setdefault(target, []).append((node, changes, length))
        goal_node = (len(order) - 1, goal_lane.id)
        remaining, queue = {}, [(0, 0., goal_node)]
        while queue:
            changes, length, node = heapq.heappop(queue)
            if (changes, length) >= remaining.get(node, (float("inf"), float("inf"))):
                continue
            remaining[node] = (changes, length)
            for predecessor, increment, distance in reverse.get(node, []):
                heapq.heappush(queue, (changes + increment, length + distance, predecessor))
        source_node = (0, current.id)
        if source_node not in remaining:
            raise ValueError("Public route has no connected native lane path, including legal adjacent steps, to mission goal")
        source_changes = remaining[source_node][0]
        candidate_changes, preferred = {}, []
        for side in ("left", "right"):
            identity = getattr(current, side)
            node = (0, identity)
            if identity not in lanes or not self._adjacent_valid(current, lanes[identity], ego.position):
                continue
            count = remaining[node][0] if node in remaining else None
            candidate_changes[identity] = count
            if count is not None and count == source_changes - 1:
                preferred.append((remaining[node], side, identity))
        next_step = min(preferred) if preferred else None
        def longitudinal_ids(start):
            ids, node, visited = [start[1]], start, {start}
            while len(ids) < 128:
                options = [(remaining[target], distance, target) for target, changes, distance in forward.get(node, [])
                           if changes == 0 and target in remaining and target not in visited]
                if not options:
                    break
                _, _, node = min(options)
                visited.add(node)
                ids.append(node[1])
            return ids
        continuation_ids = {key: longitudinal_ids((0, key)) for key in (current.id, current.left, current.right)
                            if key in lanes and (0, key) in remaining}
        # Distinguish the lateral moves needed BEFORE the next branch from
        # optional/required changes on a later roadblock near the mission goal.
        pre_branch_ids = [current.id]
        branch_node = source_node
        if len(order) > 1:
            while not any(changes == 0 and target[0] == 1 and target in remaining
                          for target, changes, _ in forward.get(branch_node, [])):
                moves = [(remaining[target], target) for target, changes, _ in forward.get(branch_node, [])
                         if changes == 1 and target in remaining and target[0] == 0
                         and remaining[target][0] == remaining[branch_node][0] - 1
                         and target[1] not in pre_branch_ids]
                if not moves:
                    break
                _, branch_node = min(moves)
                pre_branch_ids.append(branch_node[1])
        intent = dict(source="public_mission_goal_and_directed_crossable_same_direction_map",
            source_lane_id=current.id, goal_lane_id=goal_lane.id,
            remaining_lane_changes=int(source_changes),
            candidate_remaining_lane_changes=candidate_changes,
            next_lane_id=next_step[2] if next_step else None,
            next_direction=next_step[1] if next_step else None,
            lane_continuations=continuation_ids,
            pre_branch_lane_ids=pre_branch_ids,
            pre_branch_remaining_lane_changes=len(pre_branch_ids) - 1,
            current_roadblock_remaining_lane_changes={key: value[0] for (index, key), value in remaining.items()
                                                     if index == 0},
            ordered_roadblock_ids=list(order),
            continuation_policy="native_successors_only;ordered_occurrences;no_lateral_path_jumps",
            definition="one_adjacent_lane_at_a_time;current_traffic_and_MPC_constraints_still_apply")
        # Use only directed longitudinal edges in the source reference. Legal
        # lateral graph edges above describe intent, never jump the path across lanes.
        ids = continuation_ids[current.id]
        route = _clean(np.vstack([lanes[key].center for key in ids]))
        route, source_chart, prefix = self._reference_prefix(ego, current, route, lanes, groups)
        self._failure_context["navigation"]["reference_prefix"] = deepcopy(prefix)
        # The first native lane is the current navigation occurrence.  Do not
        # let a spatially close later lap minimize the projection residual.
        arc, residual, _ = project(source_chart, ego.position)
        # A nearby parallel lane is legitimate navigation for a required lane
        # change. A distant return branch is never accepted as valid progress.
        if residual > max(12., 3 * current.width):
            raise ValueError("Navigation projection invalid: Euclidean residual %.3fm" % residual)
        return route, ids, groups, dict(route_s=arc, projection_residual_m=residual,
            valid=True, route_cursor=self.route_cursor, public_roadblock_ids=self.public_order,
            selected_navigation_lane_ids=ids, source="directed_public_route_and_mission_goal",
            goal_world=[float(self.goal.x), float(self.goal.y), float(self.goal.heading)],
            connector_bridge=deepcopy(self._route_bridge),
            reference_prefix=prefix,
            goal_lane_id=goal_lane.id, goal_route_index=binding["route_index"],
            goal_roadblock_id=binding["roadblock_id"], goal_association=dict(binding),
            adjacent_navigation_intent=intent)

    @staticmethod
    def _adjacent_valid(source, target, position=None):
        """Native adjacency plus current shared boundary and same-direction evidence."""
        if target.id not in (source.left, source.right):
            return False
        line = LineString(source.center)
        anchor = (line.interpolate(.5, normalized=True) if position is None else
                  line.interpolate(line.project(Point(position))))
        _, _, source_heading = project(source.center, np.asarray(anchor.coords[0]))
        other_line = LineString(target.center)
        other = other_line.interpolate(other_line.project(anchor))
        _, _, target_heading = project(target.center, np.asarray(other.coords[0]))
        if math.cos(target_heading - source_heading) <= 0:
            return False
        middle = Point((np.asarray(anchor.coords[0]) + np.asarray(other.coords[0])) / 2)
        for lane in (source, target):
            nearby = [edge for edge in lane.boundaries if len(edge.get("points", [])) >= 2
                      and LineString(edge["points"]).distance(middle) <= .3]
            if not nearby or not all(edge.get("crossable") is True for edge in nearby):
                return False
        return True

    def _actors(self, observation, time_s, lanes):
        kinds = {"vehicle": "vehicle", "bicycle": "bicycle", "pedestrian": "pedestrian",
                 "traffic_cone": "static_obstacle", "czone_sign": "static_obstacle"}
        values = getattr(observation.tracked_objects, "tracked_objects", observation.tracked_objects)
        actors, ignored = [], {}
        for item in values:
            name = str(getattr(item.tracked_object_type, "fullname", item.tracked_object_type.name)).lower()
            if name not in kinds:
                ignored[name] = ignored.get(name, 0) + 1
                continue
            identity = str(item.track_token)
            center, box = item.center, item.box
            velocity = _xy(item.velocity) if hasattr(item, "velocity") else np.zeros(2)
            state = dict(time=time_s, position=_xy(center).tolist(), velocity=velocity.tolist(),
                         heading=float(center.heading), observed=True)
            previous = self._history.get(identity, [])
            dt = time_s - previous[-1]["time"] if previous else None
            acceleration = (velocity - previous[-1]["velocity"]) / dt if dt is not None and dt > 0 else np.zeros(2)
            history = [row for row in previous if row["time"] >= time_s - 2.]
            if not history or history[-1]["time"] < time_s:
                history.append(state)
            self._history[identity] = history
            actor = Actor(identity, kinds[name], _xy(center), velocity, acceleration, float(center.heading),
                          float(box.length), float(box.width), history=history,
                          radius=float(box.width) / 2 if kinds[name] == "pedestrian" else None)
            actor.lane_id = self._associate(actor, lanes)[0]
            actors.append(actor)
        current_ids = {actor.id for actor in actors}
        self._history = {key: rows for key, rows in self._history.items() if key in current_ids}
        return actors, ignored

    @staticmethod
    def _align_bootstrap_velocity(rows):
        """Check initial supplied history against observed past motion.

        Official interPlan's spawned history preserves a body-frame velocity
        while its live IDM detections explicitly expose world-frame velocity.
        The planner API does not label that distinction. A least-squares fit
        over at least three supplied past poses is used ONLY to distinguish
        these frame hypotheses; noisy synthetic positions never become an
        acceleration measurement or replace a trusted velocity magnitude.
        """
        report = dict(source="initial_supplied_history_only", observations=len(rows),
            position_fit_use="velocity_frame_evidence_only_not_acceleration",
            raw_velocity_frame="SDK_unspecified", action="omit_unverified_velocity_history")
        if len(rows) < 3:
            report["reason"] = "fewer_than_three_observed_past_poses"
            return [], report
        times = np.asarray([row["time"] for row in rows], dtype=float)
        position = np.asarray([row["position"] for row in rows], dtype=float)
        velocity = np.asarray([row["velocity"] for row in rows], dtype=float)
        headings = np.asarray([row["heading"] for row in rows], dtype=float)
        if (not np.isfinite(times).all() or not np.isfinite(position).all()
                or not np.isfinite(velocity).all() or not np.isfinite(headings).all()
                or np.any(np.diff(times) <= 0)):
            raise ValueError("Invalid supplied past tracked-object history")
        span = float(times[-1] - times[0])
        report["time_span_s"] = span
        if span < .2 - 1e-8:
            report["reason"] = "observed_past_span_too_short"
            return [], report
        centered = times - float(np.mean(times))
        fitted = np.sum(centered[:, None] * (position - np.mean(position, axis=0)), axis=0) / np.sum(centered ** 2)
        rotated = np.asarray([_rotate(value, heading) for value, heading in zip(velocity, headings)])
        raw_error = float(np.linalg.norm(np.mean(velocity, axis=0) - fitted))
        rotated_error = float(np.linalg.norm(np.mean(rotated, axis=0) - fitted))
        scale = max(float(np.median(np.linalg.norm(velocity, axis=1))), float(np.linalg.norm(fitted)))
        tolerance = max(.75, .15 * scale)
        report.update(observed_position_fit_mps=fitted.tolist(), world_hypothesis_error_mps=raw_error,
                      body_rotated_hypothesis_error_mps=rotated_error, evidence_tolerance_mps=tolerance)
        if (rotated_error <= tolerance and raw_error > tolerance
                and rotated_error + .25 < raw_error and rotated_error < .35 * raw_error):
            result = [dict(row, velocity=value.tolist(), velocity_frame="world_xy_mps",
                           velocity_source="SDK_body_rotated_verified_by_observed_past_poses")
                      for row, value in zip(rows, rotated)]
            report.update(action="rotate_verified_body_velocity_to_world",
                          reason="body_hypothesis_explains_observed_past_motion")
            return result, report
        if raw_error <= tolerance:
            report.update(action="retain_verified_world_velocity", reason="native_world_velocity_matches_past_motion")
            return rows, report
        report["reason"] = "neither_velocity_frame_explains_observed_past_motion"
        return [], report

    def _seed_observed_history(self, history, timestamp_us):
        """Bootstrap only past entries already supplied in the live history buffer."""
        ego_states = list(getattr(history, "ego_states", []) or [])
        observations = list(getattr(history, "observations", []) or [])
        if len(ego_states) != len(observations):
            raise ValueError("Live ego/object histories have different lengths")
        previous_us = None
        ego_rows = []
        pending = {}
        for state, observation in zip(ego_states, observations):
            when = int(state.time_point.time_us)
            if previous_us is not None and when <= previous_us:
                raise ValueError("Live history timestamps must increase")
            previous_us = when
            if when > timestamp_us:
                raise ValueError("Future observation was included in the planner history")
            time_s = (when - self.t0_us) / 1e6
            historical_ego = ego_actor(state, time_s)
            ego_rows.append(dict(time=time_s, position=historical_ego.position.tolist(),
                velocity=historical_ego.velocity.tolist(), heading=historical_ego.heading, observed=True))
            if when == timestamp_us:
                continue
            values = getattr(observation.tracked_objects, "tracked_objects", observation.tracked_objects)
            for item in values:
                if not hasattr(item, "velocity"):
                    continue
                identity = str(item.track_token)
                known = self._history.get(identity, [])
                if known and known[-1]["time"] >= time_s:
                    continue
                row = dict(time=time_s, position=_xy(item.center).tolist(),
                           velocity=_xy(item.velocity).tolist(), heading=float(item.center.heading), observed=True)
                pending.setdefault(identity, []).append(row)
        for identity, rows in pending.items():
            known = self._history.setdefault(identity, [])
            if known:
                # These entries follow this adapter's already observed live
                # frames; do not reinterpret current/global velocities as body.
                known.extend(rows)
                continue
            aligned, report = self._align_bootstrap_velocity(rows)
            self._history_velocity_alignment[identity] = report
            if not aligned:
                # Keep the position evidence for diagnostics, but never turn
                # an unverified velocity convention into a fictitious delta-v.
                self._bootstrap_position_evidence[identity] = [
                    {key: row[key] for key in ("time", "position", "heading", "observed")} for row in rows]
            known.extend(aligned)
        return ego_rows

    def _rules(self, data, lanes, route, ids, ego, crosswalks, timestamp_us, navigation_anchor_s):
        signals, stops = [], []
        _, navigation_offset, _ = project(lanes[ids[0]].center, ego.position)
        ego_s = float(navigation_anchor_s)
        current_lane = lanes[ego.lane_id]
        current_group = str(self.objects[current_lane.id].get_roadblock_id())
        next_group = next((str(self.objects[key].get_roadblock_id()) for key in ids
                           if str(self.objects[key].get_roadblock_id()) != current_group), None)
        for signal in data or []:
            key = str(signal.lane_connector_id)
            status = str(signal.status.name).lower()
            row = dict(id=key, state=status, is_red=status == "red", lane_ids=[key],
                       observed_at_us=int(timestamp_us), stop_s=None)
            obj = self.objects.get(key)
            current_approach = (obj is not None and key in current_lane.successors and
                                str(obj.get_roadblock_id()) == next_group)
            # Same controlled lane, current public route, and real Euclidean
            # residual are all required; an unrelated crossing light cannot stop ego.
            if obj is not None and key in lanes and (key in ids or current_approach or key == current_lane.id):
                native = list(getattr(obj, "stop_lines", []) or [])
                point = (min((line.polygon.centroid for line in native),
                             key=lambda p: p.distance(LineString(route))) if native else Point(lanes[key].center[0]))
                arc, residual, _ = project(route, np.asarray(point.coords[0]))
                row.update(stop_s=arc, projection_residual_m=residual,
                           relation="current_approach" if current_approach else "navigation_lane",
                           stop_source="nuplan_map_stop_line" if native else "controlled_lane_connector_entry")
                # When a public goal calls for a lane change, the actual source
                # lane's red light still applies until ego has changed lanes.
                # Only its directed successor in the SAME public next roadblock
                # group is considered; crossing/different-turn lights are not.
                allowed_residual = lanes[key].width + (navigation_offset if current_approach else 0.)
                if status == "red" and residual <= allowed_residual and arc >= ego_s - ego.length / 2:
                    stops.append(arc)
            signals.append(row)
        limit = lanes[ego.lane_id].speed_limit
        desired = min(self.desired_speed, limit)
        stop_s = min(stops) if stops else None
        return dict(desired_speed=desired, speed_limit=limit, traffic_lights=signals,
                    must_wait=stop_s is not None, stop_s=stop_s,
                    wait_reason="red_light" if stop_s is not None else None,
                    crosswalks=crosswalks, road_priority_available=False,
                    map_available=dict(crosswalk=True, traffic_light=True, stop_line=True))

    def snapshot(self, current_input):
        state, observation = current_input.history.current_state
        self._last_observation = observation
        timestamp_us = int(state.time_point.time_us)
        self._failure_context = dict(schema="interplan-current-input-failure-1",
            frame_id="%s:%d" % (self.scenario_id, timestamp_us), source_timestamp_us=timestamp_us,
            previous_lane_id=self.previous_lane_id, route_cursor=self.route_cursor,
            previous_physical_lane_id=self.previous_physical_lane_id,
            public_roadblock_ids=list(self.public_order), goal_association=deepcopy(self._goal_binding),
            official_goal=[float(self.goal.x), float(self.goal.y), float(self.goal.heading)],
            use="offline_failure_diagnosis_only", exposed_to_planner_or_model=False)
        if timestamp_us != int(current_input.iteration.time_point.time_us):
            raise ValueError("Current ego and simulation iteration timestamps differ")
        if self.previous_time_us is not None and timestamp_us <= self.previous_time_us:
            raise ValueError("Simulation source timestamps must strictly increase")
        if self.t0_us is None:
            self.t0_us = timestamp_us
        time_s = (timestamp_us - self.t0_us) / 1e6
        execution=self._execution_observation(state,current_input.history,
            self._failure_context['frame_id'],time_s,
            None if self.previous_time_us is None else (timestamp_us-self.previous_time_us)/1e6)
        if execution is not None:
            self._failure_context['interplan_execution_model']=deepcopy(execution)
        ego = ego_actor(state, time_s)
        self._failure_context.update(time=time_s, ego=dict(id=ego.id,
            position=ego.position.tolist(), velocity=ego.velocity.tolist(), acceleration=ego.acceleration.tolist(),
            heading=ego.heading, length=ego.length, width=ego.width))
        ego_history = self._seed_observed_history(current_input.history, timestamp_us)
        if ego_history:
            ego.history = ego_history
        lanes, road, crosswalks = self._map(ego)
        borrowed = self._borrowing_association(ego, lanes, time_s)
        if borrowed is None:
            ego.lane_id, association = self._associate(ego, lanes, strict=True)
            navigation_ego, borrowing_status = self._navigation_after_return(ego, lanes), None
            if navigation_ego is not ego:
                association["retained_successor"] = self._failure_context["retained_successor"]
        else:
            ego.lane_id, association, navigation_id, borrowing_status = borrowed
            navigation_ego = copy(ego)
            navigation_ego.lane_id = navigation_id
        route, ids, groups, navigation = self._navigation(navigation_ego, lanes)
        actors, ignored = self._actors(observation, time_s, lanes)
        rules = self._rules(current_input.traffic_light_data, lanes, route, ids, navigation_ego, crosswalks, timestamp_us,
                            navigation["route_s"])
        if navigation.get("goal_exit_pending_official_check"):
            rules["desired_speed"] = 0.
        self.previous_time_us = timestamp_us
        self.previous_lane_id = navigation_ego.lane_id
        self.previous_physical_lane_id = ego.lane_id
        self._navigation_observation = dict(time=time_s, position=ego.position.tolist(),
                                            velocity=ego.velocity.tolist())
        acceleration = float(np.dot(ego.acceleration, [math.cos(ego.heading), math.sin(ego.heading)]))
        diagnostics = dict(route_s=navigation["route_s"], reference_anchor_s=navigation["route_s"],
            route_association=navigation, current_lane_association=association,
            stable_navigation_lane_id=navigation_ego.lane_id, physical_lane_id=ego.lane_id,
            navigation_lane_groups=groups,
            lane_map_complete=True, lane_map_complete_scope="proximal_map_plus_public_route",
            reference_revision=0, has_occlusion=False, observation_policy=INPUT_CONDITION,
            visibility_source="range_filtered_current_simulated_truth_no_occlusion",
            ignored_object_types=ignored, source_timestamp_us=timestamp_us,
            coordinate_contract="world_XY;ego_geometric_center;SDK_rear_velocity_body_to_world",
            history_velocity_alignment=dict(
                policy="observed_past_position_evidence_for_initial_velocity_frame_only",
                verified_world_tracks=sum(report["action"] == "retain_verified_world_velocity"
                                          for report in self._history_velocity_alignment.values()),
                corrected_or_unverified={identity: deepcopy(report) for identity, report in self._history_velocity_alignment.items()
                                         if report["action"] != "retain_verified_world_velocity"}),
            official_mission_goal=navigation["goal_world"], mission_goal_lane_id=navigation["goal_lane_id"],
            interplan_navigation=navigation["adjacent_navigation_intent"],
            previous_control=[acceleration, float(state.tire_steering_angle)],
            bev_label_options=self.config.get("bev", {}).get("labels", {}),
            planning_objects_config=self.config.get("planning_objects", {}),
            camera_input_policy="no_logged_RGB_in_closed_loop",
            map_radius_m=self.map_radius,
            observed_actor_radius_m=100.,
            observed_track_coverage='official_current_tracked_objects_radius_filtered_no_occlusion;adapter_does_not_filter_tracks',
            observation_scope=dict(source='pinned_official_idm_modified_agents_observation',
                radius_m=100., ordinary_agents_beyond_radius_removed=True,
                special_tracks_may_extend_beyond_radius=True, adapter_actor_filter='none',
                full_global_or_continuous_coverage_claim=False),
            oncoming_corridor_support=('bounded_registered_temporary_borrowing;native_direction_unchanged'
                if self._borrowing_enabled() else 'no_direction_or_permission_fabrication'))
        if execution is not None:
            diagnostics['interplan_execution_model']=execution
        if borrowing_status is not None:
            diagnostics['interplan_borrowing'] = borrowing_status
        elif self._last_completed_borrowing is not None:
            diagnostics['interplan_borrowing'] = deepcopy(self._last_completed_borrowing)
        diagnostics['interplan_borrowing_observed_state'] = dict(
            frame_id="%s:%d" % (self.scenario_id,timestamp_us),time=float(time_s),
            state=deepcopy(diagnostics.get('interplan_borrowing',{})))
        return SceneSnapshot("%s:%d" % (self.scenario_id, timestamp_us), time_s, ego, actors,
            list(lanes.values()), route, ids, road, "interplan", rules=rules,
            assets={"camera_images": []}, diagnostics=diagnostics)


def trajectory_rows(plan, current_state, step_s, *, source_scene=None):
    """Convert centre states into exact-time rear-axle trajectory quantities.

    Row zero remains the actual observed nuPlan EgoState at the caller.  This
    helper emits rows one onward, using the MPC bicycle's centre slip relation.
    """
    states, controls = np.asarray(plan.states, float), np.asarray(plan.controls, float)
    if (not plan.valid or states.ndim != 2 or states.shape[1] != 4 or
            controls.shape != (len(states) - 1, 2) or len(states) < 2 or
            not np.isfinite(states).all() or not np.isfinite(controls).all()):
        raise ValueError("No finite executable MPC trajectory for the official controller")
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("Trajectory step must be positive")
    source = ego_actor(current_state, float(plan.time))
    if (np.linalg.norm(states[0, :2] - source.position) > 1e-3 or
            abs(_wrap(states[0, 2] - source.heading)) > 1e-3 or
            abs(states[0, 3] - np.linalg.norm(source.velocity)) > 1e-3):
        raise ValueError("MPC trajectory is not anchored to the actual current ego state")
    if source_scene is not None and (plan.frame_id != source_scene.frame_id
            or plan.version != source_scene.version
            or not math.isclose(plan.time, source_scene.time, rel_tol=0., abs_tol=1e-8)):
        raise ValueError("MPC trajectory belongs to a different source frame")
    vehicle = current_state.car_footprint.vehicle_parameters
    rear, wheelbase = float(vehicle.rear_axle_to_center), float(vehicle.wheel_base)
    # State k+1 is the endpoint of control segment k.  Binding its steering
    # to segment k+1 would shift the controller intention one time step early.
    delta = np.r_[float(current_state.tire_steering_angle), controls[:, 1]]
    beta = np.arctan(rear / wheelbase * np.tan(delta))
    rear_speed = states[:, 3] * np.cos(beta)
    omega = rear_speed * np.tan(delta) / wheelbase
    rear_speed[0] = float(current_state.dynamic_car_state.rear_axle_velocity_2d.x)
    omega[0] = float(current_state.dynamic_car_state.angular_velocity)
    rear_acceleration = np.diff(rear_speed) / step_s
    angular_acceleration = np.diff(omega) / step_s
    source_us = int(current_state.time_point.time_us)
    rows = []
    for index, value in enumerate(states[1:], start=1):
        x, y, heading, _ = value
        timestamp_us = source_us + int(round(index * step_s * 1e6))
        rows.append(dict(time_us=timestamp_us,
            rear_axle_pose=[x - rear * math.cos(heading), y - rear * math.sin(heading), heading],
            rear_axle_velocity=[float(rear_speed[index]), 0.],
            rear_axle_acceleration=[float(rear_acceleration[index - 1]), 0.],
            tire_steering_angle=float(delta[index]), angular_velocity=float(omega[index]),
            angular_acceleration=float(angular_acceleration[index - 1]),
            tire_steering_rate=float((delta[index] - delta[index - 1]) / step_s)))
    if any(b["time_us"] <= a["time_us"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Trajectory timestamps must strictly increase")
    return rows
