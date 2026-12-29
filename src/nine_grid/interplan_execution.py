"""Numerical prediction of the pinned official two-stage execution controller.

This is an execution MODEL, never a replacement controller or a safety label.
It consumes a declared rear-axle pose reference and the actual current state.
The reference is fitted as in nuPlan ce3c323; no acceleration/steering intent is
silently substituted for the tracker's response, and negative speed is retained.
Only NumPy is required so the profile validator is importable by the SDK.
"""
from __future__ import annotations

from copy import deepcopy
from functools import wraps
import hashlib
import json
import math
import time
import numpy as np

SCHEMA = 'interplan-official-controller-model-1'
CONTROLLER_TARGET = 'nuplan.planning.simulation.controller.two_stage_controller.TwoStageController'
TRACKER_TARGET = 'nuplan.planning.simulation.controller.tracker.lqr.LQRTracker'
MOTION_TARGET = 'nuplan.planning.simulation.controller.motion_model.kinematic_bicycle.KinematicBicycleModel'


class ExecutionBindingError(ValueError):
    """Invalid effective controller configuration or inconsistent actual source."""


class ExecutionCandidateError(FloatingPointError, ValueError):
    """A particular declared reference cannot be numerically forecast safely.

    This is distinct from a missing/mismatched actual-source binding, and is
    compatible with the core's explicit candidate FloatingPointError boundary.
    """


def _finite_result(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite_result(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_result(item)
    elif isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ExecutionCandidateError('Official execution forecast contains nonfinite numerical output')
    elif isinstance(value, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(value)):
            raise ExecutionCandidateError('Official execution forecast contains nonfinite numerical output')


def _candidate_numerics(function):
    """Only expected floating/linear-algebra failures become candidate failures."""
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                result = function(*args, **kwargs)
            _finite_result(result)
            return result
        except (ExecutionBindingError, ExecutionCandidateError):
            raise
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as error:
            raise ExecutionCandidateError('Official execution candidate numerical failure: ' + type(error).__name__) from error
    return checked


def _scalar(value, name, *, positive=False, nonnegative=False, error=ExecutionBindingError):
    if isinstance(value, (bool, np.bool_)):
        raise error(name + ' must be finite numeric')
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise error(name + ' must be finite numeric') from None
    if not math.isfinite(number) or (positive and number <= 0) or (nonnegative and number < 0):
        raise error(name + ' is outside the supported finite range')
    return number


def _vector(value, length, name):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ExecutionBindingError(name + ' must be finite numeric') from None
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ExecutionBindingError(name + ' must be a finite vector of length ' + str(length))
    return result


def validate_execution_profile(profile):
    """Validate effective public parameters; missing values never get defaults."""
    if not isinstance(profile, dict):
        raise ExecutionBindingError('Official execution profile must be a mapping')
    result = deepcopy(profile)
    if result.get('schema') != SCHEMA:
        raise ExecutionBindingError('Unsupported official execution profile schema')
    if result.get('controller_target') != CONTROLLER_TARGET:
        raise ExecutionBindingError('Unsupported official controller target')
    for key, target in (('tracker', TRACKER_TARGET), ('motion_model', MOTION_TARGET)):
        if not isinstance(result.get(key), dict) or result[key].get('_target_') != target:
            raise ExecutionBindingError('Unsupported official execution ' + key)
    tracker, motion = result['tracker'], result['motion_model']
    for name, size, positive in (('q_longitudinal', 1, False), ('r_longitudinal', 1, True),
                                ('q_lateral', 3, False), ('r_lateral', 1, True)):
        value = _vector(tracker.get(name), size, 'tracker.' + name)
        if np.any(value <= 0 if positive else value < 0):
            raise ExecutionBindingError('Unsupported official tracker weight: ' + name)
        tracker[name] = value.tolist()
    for name in ('discretization_time', 'jerk_penalty', 'curvature_rate_penalty',
                 'stopping_proportional_gain', 'stopping_velocity', 'vehicle_wheelbase_m'):
        tracker[name] = _scalar(tracker.get(name), 'tracker.' + name, positive=True)
    horizon = tracker.get('tracking_horizon')
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or not 2 <= horizon <= 200:
        raise ExecutionBindingError('Unsupported official tracker tracking_horizon')
    tracker['tracking_horizon'] = int(horizon)
    for name in ('accel_time_constant', 'steering_angle_time_constant'):
        motion[name] = _scalar(motion.get(name), 'motion_model.' + name, nonnegative=True)
    motion['max_steering_angle'] = _scalar(motion.get('max_steering_angle'), 'motion_model.max_steering_angle', positive=True)
    motion['vehicle_wheelbase_m'] = _scalar(motion.get('vehicle_wheelbase_m'), 'motion_model.vehicle_wheelbase_m', positive=True)
    if motion['max_steering_angle'] >= math.pi / 2:
        raise ExecutionBindingError('Unsupported official steering range across a tangent singularity')
    result['control_step_s'] = _scalar(result.get('control_step_s'), 'control_step_s', positive=True)
    if not math.isclose(result['control_step_s'], tracker['discretization_time'], rel_tol=0., abs_tol=1e-8):
        raise ExecutionBindingError('Official execution control and tracker fitting grids differ')
    return result


def _current(current, profile):
    if not isinstance(current, dict) or not isinstance(current.get('vehicle'), dict):
        raise ExecutionBindingError('Official execution requires the actual rear state and vehicle')
    pose = _vector(current.get('rear_axle_pose'), 3, 'rear_axle_pose')
    velocity = _vector(current.get('rear_axle_velocity'), 2, 'rear_axle_velocity')
    acceleration = _vector(current.get('rear_axle_acceleration'), 2, 'rear_axle_acceleration')
    vehicle = {name: _scalar(current['vehicle'].get(name), 'vehicle.' + name, positive=True)
               for name in ('wheelbase_m', 'rear_axle_to_center_m', 'length_m', 'width_m')}
    if not math.isclose(vehicle['wheelbase_m'], profile['motion_model']['vehicle_wheelbase_m'], rel_tol=0., abs_tol=1e-8):
        raise ExecutionBindingError('Official motion vehicle and current vehicle differ')
    delta = _scalar(current.get('tire_steering_angle'), 'tire_steering_angle')
    omega = _scalar(current.get('angular_velocity'), 'angular_velocity')
    alpha = _scalar(current.get('angular_acceleration'), 'angular_acceleration')
    return (np.r_[pose, velocity[0], acceleration[0], delta], vehicle, omega, alpha,
            float(velocity[1]), float(acceleration[1]))


def _wrap(value):
    return (np.asarray(value) + np.pi) % (2 * np.pi) - np.pi


def _fit_profiles(poses, tracker, cache=None):
    """Official regularized velocity and curvature fits, including pinv."""
    try:
        poses = np.asarray(poses, float)
    except (TypeError, ValueError):
        raise ExecutionCandidateError('Official rear pose reference must be numeric') from None
    if poses.ndim != 2 or poses.shape[1] != 3 or len(poses) < 4 or not np.isfinite(poses).all():
        raise ExecutionCandidateError('Official rear pose reference needs at least four finite poses')
    dt = tracker['discretization_time']
    displacement = np.diff(poses[:, :2], axis=0)
    heading_displacement = _wrap(np.diff(poses[:, 2]))
    count = len(displacement)
    fit_key = (count, dt, tracker['jerk_penalty'], poses[:-1, 2].tobytes())
    operator = None if cache is None else cache.get(fit_key)
    if operator is None:
        coefficient = np.zeros((count, count))
        coefficient[:, 0] = dt
        coefficient[:, 1:] = np.tril(np.ones((count, count - 1)), k=-1) * dt ** 2
        direction = np.c_[np.cos(poses[:-1, 2]), np.sin(poses[:-1, 2])]
        design = (direction[:, :, None] * coefficient[:, None, :]).reshape(2 * count, count)
        difference = np.diff(np.eye(count - 1), axis=0)
        regularizer = np.c_[np.zeros(len(difference)), difference]
        operator = np.linalg.pinv(design.T @ design + tracker['jerk_penalty'] * regularizer.T @ regularizer) @ design.T
        if cache is not None:
            cache[fit_key] = operator
    solution = operator @ displacement.ravel()
    velocity = np.r_[solution[0], solution[0] + np.cumsum(solution[1:] * dt)]
    curvature_design = np.tril(np.ones((count, count)))
    curvature_design[:, 0] = velocity * dt
    curvature_design[:, 1:] *= velocity[:, None] * dt ** 2
    curvature_regularizer = tracker['curvature_rate_penalty'] * np.eye(count)
    curvature_regularizer[0, 0] = 1e-10
    fitted = np.linalg.pinv(curvature_design.T @ curvature_design + curvature_regularizer) @ curvature_design.T @ heading_displacement
    curvature = np.r_[fitted[0], fitted[0] + np.cumsum(fitted[1:] * dt)]
    return velocity, curvature


def _lateral_command(lateral, speed, acceleration, curvature, tracker):
    horizon, dt = tracker['tracking_horizon'], tracker['discretization_time']
    matrix = np.eye(3)
    control = np.zeros(3)
    affine = np.zeros(3)
    for index in range(horizon):
        value = speed + index * dt * acceleration
        transition = np.eye(3)
        transition[0, 1] = value * dt
        transition[1, 2] = value * dt / tracker['vehicle_wheelbase_m']
        matrix = transition @ matrix
        control = transition @ control + [0., 0., dt]
        affine = transition @ affine + [0., -value * dt * curvature[index], 0.]
    error = matrix @ lateral + affine
    error[1:] = _wrap(error[1:])
    weight = np.asarray(tracker['q_lateral'])
    return -float((control * weight) @ error) / float((control * weight) @ control + tracker['r_lateral'][0])


def _center_states(rear, vehicle, angular_velocity):
    radius = vehicle['rear_axle_to_center_m']
    yaw = rear[:, 2]
    result = rear[:, :4].copy()
    result[:, :2] += radius * np.c_[np.cos(yaw), np.sin(yaw)]
    result[:, 3] = np.hypot(rear[:, 3], radius * angular_velocity)
    return result


def _fit_profiles_batch(poses, tracker, cache):
    """Same fitted equations for finite-difference references in one batch."""
    batch, count = poses.shape[0], poses.shape[1] - 1
    dt = tracker['discretization_time']
    displacement = np.diff(poses[:, :, :2], axis=1).reshape(batch, 2 * count)
    groups = {}
    for index in range(batch):
        key = (count, dt, tracker['jerk_penalty'], poses[index, :-1, 2].tobytes())
        groups.setdefault(key, []).append(index)
    solution = np.empty((batch, count))
    for key, indices in groups.items():
        if key not in cache:
            _fit_profiles(poses[indices[0]], tracker, cache)
        solution[indices] = displacement[indices] @ cache[key].T
    velocity = np.c_[solution[:, 0], solution[:, :1] + np.cumsum(solution[:, 1:] * dt, axis=1)]
    design = np.tril(np.ones((count, count)))[None] * velocity[:, :, None] * dt ** 2
    design[:, :, 0] = velocity * dt
    regularizer = tracker['curvature_rate_penalty'] * np.eye(count)
    regularizer[0, 0] = 1e-10
    transposed = design.transpose(0, 2, 1)
    inverse = np.linalg.pinv(transposed @ design + regularizer[None])
    heading_delta = _wrap(np.diff(poses[:, :, 2], axis=1))
    fitted = ((inverse @ transposed) @ heading_delta[:, :, None])[:, :, 0]
    curvature = np.c_[fitted[:, 0], fitted[:, :1] + np.cumsum(fitted[:, 1:] * dt, axis=1)]
    return velocity, curvature


def _forecast_batch(current, poses, profile, cache):
    """Shared forward equations for candidate batches and numerical Jacobians."""
    initial, vehicle, initial_omega, _, initial_vy, _ = _current(current, profile)
    tracker, motion = profile['tracker'], profile['motion_model']
    dt, fit_dt = profile['control_step_s'], tracker['discretization_time']
    batch, count = poses.shape[0], poses.shape[1]
    velocity, curvature = _fit_profiles_batch(poses, tracker, cache)
    yaw_reference = np.unwrap(poses[:, :, 2], axis=1)
    rear = np.empty((batch, count, 6))
    rear[:, 0] = initial
    omega = np.empty((batch, count)); omega[:, 0] = initial_omega
    stopping_history = np.empty((batch, count - 1), dtype=bool)
    clipping_history = np.empty((batch, count - 1), dtype=bool)
    def interpolate(values, seconds):
        index = np.clip(np.asarray(seconds) / fit_dt, 0., values.shape[1] - 1)
        left = np.floor(index).astype(int); right = np.minimum(left + 1, values.shape[1] - 1)
        fraction = index - left
        return values[:, left] * (1. - fraction) + values[:, right] * fraction
    horizon = tracker['tracking_horizon']
    q_long, r_long = tracker['q_longitudinal'][0], tracker['r_longitudinal'][0]
    span = horizon * fit_dt
    weight = np.asarray(tracker['q_lateral'])
    for index in range(count - 1):
        state = rear[:, index]
        now = index * dt
        reference_velocity = interpolate(velocity, now + span)
        reference_curvature = interpolate(curvature, now + np.arange(horizon) * fit_dt)
        stopping = (reference_velocity <= tracker['stopping_velocity']) & (state[:, 3] <= tracker['stopping_velocity'])
        stopping_history[:, index] = stopping
        acceleration = np.where(stopping,
            -tracker['stopping_proportional_gain'] * (state[:, 3] - reference_velocity),
            -span * q_long * (state[:, 3] - reference_velocity) / (span ** 2 * q_long + r_long))
        rate = np.zeros(batch)
        active = np.flatnonzero(~stopping)
        if len(active):
            heading = _wrap(interpolate(yaw_reference, now))[active]
            difference = state[active, :2] - np.c_[interpolate(poses[:, :, 0], now), interpolate(poses[:, :, 1], now)][active]
            lateral = -difference[:, 0] * np.sin(heading) + difference[:, 1] * np.cos(heading)
            lateral_state = np.c_[lateral, _wrap(state[active, 2] - heading), state[active, 5]]
            matrix = np.broadcast_to(np.eye(3), (len(active), 3, 3)).copy()
            control = np.zeros((len(active), 3)); affine = control.copy()
            for step in range(horizon):
                value = state[active, 3] + step * fit_dt * acceleration[active]
                transition = np.broadcast_to(np.eye(3), matrix.shape).copy()
                transition[:, 0, 1] = value * fit_dt
                transition[:, 1, 2] = value * fit_dt / tracker['vehicle_wheelbase_m']
                matrix = transition @ matrix
                control = (transition @ control[:, :, None])[:, :, 0] + [0., 0., fit_dt]
                affine = (transition @ affine[:, :, None])[:, :, 0]
                affine[:, 1] -= value * fit_dt * reference_curvature[active, step]
            error = (matrix @ lateral_state[:, :, None])[:, :, 0] + affine
            error[:, 1:] = _wrap(error[:, 1:])
            rate[active] = -np.sum(control * weight * error, axis=1) / (
                np.sum(control ** 2 * weight, axis=1) + tracker['r_lateral'][0])
        updated_a = state[:, 4] + dt / (dt + motion['accel_time_constant']) * (acceleration - state[:, 4])
        wanted_delta = state[:, 5] + dt / (dt + motion['steering_angle_time_constant']) * dt * rate
        updated_delta = np.clip(wanted_delta, -motion['max_steering_angle'], motion['max_steering_angle'])
        clipping_history[:, index] = updated_delta != wanted_delta
        rear[:, index + 1] = np.c_[state[:, 0] + dt * state[:, 3] * np.cos(state[:, 2]),
            state[:, 1] + dt * state[:, 3] * np.sin(state[:, 2]),
            _wrap(state[:, 2] + dt * state[:, 3] * np.tan(state[:, 5]) / vehicle['wheelbase_m']),
            state[:, 3] + dt * updated_a, updated_a, updated_delta]
        omega[:, index + 1] = rear[:, index + 1, 3] * np.tan(updated_delta) / vehicle['wheelbase_m']
    centre = rear[:, :, :4].copy()
    radius = vehicle['rear_axle_to_center_m']
    centre[:, :, 0] += radius * np.cos(rear[:, :, 2])
    centre[:, :, 1] += radius * np.sin(rear[:, :, 2])
    centre[:, :, 3] = np.hypot(rear[:, :, 3], radius * omega)
    centre[:, 0, 3] = math.hypot(initial[3], initial_vy + radius * initial_omega)
    return centre, rear, stopping_history, clipping_history


@_candidate_numerics
def forecast_rear_reference(current_state, rear_poses, profile, *, control_dt_s=None,
                            steps=None, reference_start_s=0., _fit_cache=None):
    """Preview a fixed published reference, without fabricating a reference tail.

    The official np.interp endpoint rule for velocity/curvature lookahead is
    preserved and reported. A controller invocation beyond the final declared
    pose is rejected. Desired poses are not claimed to be actual vehicle poses.
    """
    started = time.perf_counter()
    effective = validate_execution_profile(profile)
    initial, vehicle, initial_omega, initial_alpha, initial_vy, initial_ay = _current(current_state, effective)
    tracker, motion = effective['tracker'], effective['motion_model']
    try:
        poses = np.asarray(rear_poses, float)
    except (TypeError, ValueError):
        raise ExecutionCandidateError('Official rear pose reference must be numeric') from None
    velocity, curvature = _fit_profiles(poses, tracker, _fit_cache)
    fit_dt = tracker['discretization_time']
    pose_times = np.arange(len(poses)) * fit_dt + _scalar(reference_start_s, 'reference_start_s', error=ExecutionCandidateError)
    profile_times = pose_times[:-1]
    dt = effective['control_step_s'] if control_dt_s is None else _scalar(control_dt_s, 'control_dt_s', positive=True, error=ExecutionCandidateError)
    count = len(poses) - 1 if steps is None else steps
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ExecutionCandidateError('Execution forecast steps must be a positive integer')
    if count * dt > pose_times[-1] - pose_times[0] + 1e-9:
        raise ExecutionCandidateError('Execution forecast would invoke the controller beyond its declared reference')
    rear = [initial.copy()]
    omegas = [initial_omega]
    alphas = [initial_alpha]
    branches, evidence = [], []
    unwrapped = np.unwrap(poses[:, 2])
    for index in range(int(count)):
        now = pose_times[0] + index * dt
        state = rear[-1]
        reference_pose = np.array([np.interp(now, pose_times, poses[:, 0]),
                                   np.interp(now, pose_times, poses[:, 1]),
                                   _wrap(np.interp(now, pose_times, unwrapped))])
        lookahead = now + tracker['tracking_horizon'] * fit_dt
        reference_velocity = float(np.interp(lookahead, profile_times, velocity))
        query = now + np.arange(tracker['tracking_horizon']) * fit_dt
        reference_curvature = np.interp(query, profile_times, curvature)
        stopping = bool(reference_velocity <= tracker['stopping_velocity'] and state[3] <= tracker['stopping_velocity'])
        if stopping:
            acceleration = -tracker['stopping_proportional_gain'] * (state[3] - reference_velocity)
            steering_rate = 0.
        else:
            span = tracker['tracking_horizon'] * fit_dt
            q, r = tracker['q_longitudinal'][0], tracker['r_longitudinal'][0]
            acceleration = -span * q * (state[3] - reference_velocity) / (span ** 2 * q + r)
            error = state[:2] - reference_pose[:2]
            lateral = -error[0] * np.sin(reference_pose[2]) + error[1] * np.cos(reference_pose[2])
            steering_rate = _lateral_command(np.array([lateral, _wrap(state[2] - reference_pose[2]), state[5]]),
                state[3], acceleration, reference_curvature, tracker)
        updated_acceleration = state[4] + dt / (dt + motion['accel_time_constant']) * (acceleration - state[4])
        unbounded_steering = state[5] + dt / (dt + motion['steering_angle_time_constant']) * dt * steering_rate
        updated_steering = float(np.clip(unbounded_steering, -motion['max_steering_angle'], motion['max_steering_angle']))
        # Official forward Euler uses the CURRENT wheel angle for yaw, then
        # integrates the filtered steering rate into the next wheel angle.
        updated = np.array([state[0] + dt * state[3] * np.cos(state[2]),
                            state[1] + dt * state[3] * np.sin(state[2]),
                            _wrap(state[2] + dt * state[3] * np.tan(state[5]) / vehicle['wheelbase_m']),
                            state[3] + dt * updated_acceleration, updated_acceleration, updated_steering])
        omega = updated[3] * np.tan(updated[5]) / vehicle['wheelbase_m']
        alpha = (omega - omegas[-1]) / dt
        rear.append(updated)
        omegas.append(omega)
        alphas.append(alpha)
        branches.append('P_stop' if stopping else 'LQR')
        evidence.append(dict(reference_velocity_mps=reference_velocity,
            reference_velocity_query_s=lookahead, reference_velocity_query_clamped=bool(lookahead > profile_times[-1]),
            reference_curvature_queries_clamped=int(np.count_nonzero(query > profile_times[-1])),
            acceleration_command_mps2=float(acceleration), steering_rate_command_radps=float(steering_rate),
            filtered_acceleration_mps2=float(updated_acceleration),
            filtered_steering_rate_radps=float((unbounded_steering - state[5]) / dt),
            steering_angle_clipped=bool(updated_steering != unbounded_steering)))
    rear = np.asarray(rear)
    omegas, alphas = np.asarray(omegas), np.asarray(alphas)
    centre = _center_states(rear, vehicle, omegas)
    radius = vehicle['rear_axle_to_center_m']
    tangent = np.c_[np.cos(rear[:, 2]), np.sin(rear[:, 2])]
    normal = np.c_[-np.sin(rear[:, 2]), np.cos(rear[:, 2])]
    centre_velocity = tangent * rear[:, 3, None] + normal * (radius * omegas[:, None])
    centre_acceleration = tangent * (rear[:, 4] - radius * omegas ** 2)[:, None] + normal * (radius * alphas[:, None])
    centre_velocity[0] += normal[0] * initial_vy
    centre_acceleration[0] += normal[0] * initial_ay
    centre[0, 3] = float(np.linalg.norm(centre_velocity[0]))
    return dict(supported=True, reason=None, states_world=centre, rear_states=rear,
        times=np.arange(len(rear)) * dt, branch_names=branches, evidence=evidence,
        center_velocity_world=centre_velocity, center_acceleration_world=centre_acceleration,
        angular_velocity=omegas, angular_acceleration=alphas,
        fitted_reference_velocity=velocity, fitted_reference_curvature=curvature,
        rear_poses=poses.copy(), profile=effective,
        valid_reference_interval_s=[float(pose_times[0]), float(pose_times[-1])],
        current_reference_queries_within_interval=True,
        speed_is_not_clamped=True, negative_rear_speed_indices=np.flatnonzero(rear[:, 3] < 0).tolist(),
        actual_future_claim=False, controller_modified=False, prediction_wall_s=time.perf_counter() - started)


def _source_binding(scene, bundle, profile, config):
    """Check actual SDK identity and the same rear-to-centre observation map.

    The profile digest is an integrity check using the producer's exact JSON
    representation; it is not a safety certificate or a substitute for state
    consistency. Development fixtures without complete absolute identity are
    explicitly marked legacy and cannot satisfy require_execution_model.
    """
    required = (config or {}).get('interplan', {}).get('require_execution_model', False)
    if type(required) is not bool:
        raise ExecutionBindingError('require_execution_model must be boolean')
    actual = bundle.get('current_state')
    if (not isinstance(actual, dict) or actual.get('source_frame_id') != scene.frame_id
            or not math.isclose(_scalar(actual.get('source_time'), 'source_time'), scene.time, rel_tol=0., abs_tol=1e-8)):
        raise ExecutionBindingError('Official execution state is not bound to the current source')
    missing = []
    digest = bundle.get('profile_sha256')
    if 'profile_sha256' not in bundle:
        missing.append('profile_sha256')
    else:
        try:
            encoded = json.dumps(bundle['profile'], sort_keys=True, allow_nan=False).encode('utf-8')
        except (TypeError, ValueError):
            raise ExecutionBindingError('Official execution raw profile cannot be hashed') from None
        if not isinstance(digest, str) or digest != hashlib.sha256(encoded).hexdigest():
            raise ExecutionBindingError('Official execution profile_sha256 does not match the bound raw profile')

    def timestamp(value, name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ExecutionBindingError(name + ' must be a positive absolute integer timestamp')
        return int(value)

    actual_us = timestamp(actual['time_us'], 'actual.time_us') if 'time_us' in actual else None
    source_us = timestamp(scene.diagnostics['source_timestamp_us'], 'source_timestamp_us') if 'source_timestamp_us' in scene.diagnostics else None
    if actual_us is None:
        missing.append('actual.time_us')
    if source_us is None:
        missing.append('source_timestamp_us')
    if actual_us is not None and source_us is not None and actual_us != source_us:
        raise ExecutionBindingError('Official execution absolute source timestamps differ')
    suffix = str(scene.frame_id).rsplit(':', 1)[-1]
    frame_us = int(suffix) if ':' in str(scene.frame_id) and suffix.isdigit() else None
    if frame_us is None:
        missing.append('absolute frame timestamp suffix')
    for value in (actual_us, source_us):
        if value is not None and frame_us is not None and value != frame_us:
            raise ExecutionBindingError('Official execution timestamp differs from the source frame suffix')

    rear, vehicle, omega, alpha, lateral_velocity, lateral_acceleration = _current(actual, profile)
    yaw = rear[2]
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    radius = vehicle['rear_axle_to_center_m']
    position = rear[:2] + radius * rotation[:, 0]
    velocity = rotation @ np.array([rear[3], lateral_velocity + radius * omega])
    acceleration = rotation @ np.array([rear[4] - radius * omega ** 2, lateral_acceleration + radius * alpha])
    if (np.max(np.abs(position - _vector(scene.ego.position, 2, 'ego.position'))) > 1e-7
            or abs(float(_wrap(yaw - _scalar(scene.ego.heading, 'ego.heading')))) > 1e-9):
        raise ExecutionBindingError('Official rear pose and actual centre observation disagree')
    if np.max(np.abs(velocity - _vector(scene.ego.velocity, 2, 'ego.velocity'))) > 1e-8:
        raise ExecutionBindingError('Official rear velocity and actual centre observation disagree')
    if np.max(np.abs(acceleration - _vector(scene.ego.acceleration, 2, 'ego.acceleration'))) > 1e-8:
        raise ExecutionBindingError('Official rear acceleration and actual centre observation disagree')
    for key, attribute in (('wheelbase_m', 'wheelbase_m'), ('rear_axle_to_center_m', 'rear_axle_to_center_m'),
                           ('length_m', 'length'), ('width_m', 'width')):
        observed = getattr(scene.ego, attribute, None)
        if observed is None:
            missing.append('ego.' + attribute)
        elif abs(_scalar(observed, 'ego.' + attribute, positive=True) - vehicle[key]) > 1e-8:
            raise ExecutionBindingError('Official execution vehicle and actual centre geometry disagree')
    previous = scene.diagnostics.get('previous_control')
    if previous is None:
        missing.append('previous_control')
    else:
        previous = _vector(previous, 2, 'previous_control')
        if abs(previous[1] - rear[5]) > 1e-10:
            raise ExecutionBindingError('Official wheel angle and actual previous_control disagree')
    if required and missing:
        raise ExecutionBindingError('Required strict official execution binding is missing: ' + ', '.join(missing))
    return dict(strict_source_binding=not missing,
        source_binding_status='strict_official_source' if not missing else 'legacy_not_strict_binding',
        source_binding_missing=missing, profile_sha256=digest,
        source_timestamp_us=source_us, actual_time_us=actual_us)


@_candidate_numerics
def forecast_references(scene, references, config, step_s):
    """Batch the unchanged official tracker equations after binding the actual SDK state."""
    bundle = scene.diagnostics.get('interplan_execution_model')
    if scene.scenario != 'interplan' or not isinstance(bundle, dict) or bundle.get('schema') != SCHEMA:
        raise ExecutionBindingError('Missing interPlan tracker state')
    profile = validate_execution_profile(bundle.get('profile'))
    binding = _source_binding(scene, bundle, profile, config)
    if not math.isclose(step_s, profile['control_step_s'], rel_tol=0., abs_tol=1.e-8):
        raise ExecutionBindingError('interPlan controller and candidate time grids differ')
    actual = bundle['current_state']
    nominal = np.asarray(references, float)
    if nominal.ndim != 3 or nominal.shape[2] != 4 or nominal.shape[1]<4 or not np.isfinite(nominal).all():
        raise ExecutionCandidateError('Invalid candidate batch')
    initial = np.r_[scene.ego.position, scene.ego.heading, np.linalg.norm(scene.ego.velocity)]
    def aligned(states):
        error = states[:, 0] - initial
        error[:, 2] = _wrap(error[:, 2])
        return np.max(np.abs(error)) <= 1.e-6
    if not aligned(nominal):
        raise ExecutionCandidateError('Reference origin differs from actual ego')
    offset = float(actual['vehicle']['rear_axle_to_center_m'])
    poses = nominal[:, :, :3].copy()
    yaw = poses[:, :, 2]
    poses[:, :, :2] -= offset * np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
    centre, rear, stopping, clipping = _forecast_batch(actual, poses, profile, {})
    if not np.isfinite(centre).all() or not np.isfinite(rear).all():
        raise ExecutionCandidateError('Non-finite execution forecast')
    if not aligned(centre):
        raise ExecutionBindingError('Rear state and centre observation disagree')
    omega = rear[:, :, 3]*np.tan(rear[:, :, 5])/actual['vehicle']['wheelbase_m']
    lateral = offset * omega
    lateral[:, 0] = actual['rear_axle_velocity'][1] + offset * actual['angular_velocity']
    direction = rear[:, :, 2] + np.arctan2(lateral, rear[:, :, 3])
    binding.update(source_frame_id=scene.frame_id, source_time=float(scene.time), supported=True,
                   actual_future_claim=False, controller_modified=False, step_s=step_s)
    return centre, rear, direction, stopping, clipping, binding


def forecast_from_reference(scene, world_nominal_states, config=None, step_s=.1, *,
                            with_jacobian=False, tail_steps=0):
    """Source-bound wrapper for the MPC's unchanged published centre poses."""
    bundle = scene.diagnostics.get('interplan_execution_model')
    if scene.scenario != 'interplan' or not isinstance(bundle, dict) or bundle.get('schema') != SCHEMA:
        raise ExecutionBindingError('Missing source-bound official interPlan execution model')
    profile = validate_execution_profile(bundle.get('profile'))
    binding = _source_binding(scene, bundle, profile, config)
    actual = bundle['current_state']
    if not math.isclose(_scalar(step_s, 'step_s', positive=True), profile['control_step_s'], rel_tol=0., abs_tol=1e-8):
        raise ExecutionBindingError('MPC and official execution sampling grids differ')
    try:
        nominal = np.asarray(world_nominal_states, float)
    except (TypeError, ValueError):
        raise ExecutionCandidateError('Published MPC reference must be numeric') from None
    if nominal.ndim != 2 or nominal.shape[1] != 4 or len(nominal) < 4 or not np.isfinite(nominal).all():
        raise ExecutionCandidateError('Published MPC reference needs finite world (N,4) states')
    initial = np.r_[scene.ego.position, scene.ego.heading, np.linalg.norm(scene.ego.velocity)]
    difference = nominal[0] - initial
    difference[2] = _wrap(difference[2])
    if np.max(np.abs(difference)) > 1e-6:
        raise ExecutionCandidateError('Published execution reference does not start at actual current state')
    if tail_steps:
        raise ExecutionCandidateError('A fixed published reference has no implicit execution tail; declare a new contingency reference')
    rear_poses = nominal[:, :3].copy()
    offset = float(actual['vehicle']['rear_axle_to_center_m'])
    rear_poses[:, :2] -= offset * np.c_[np.cos(rear_poses[:, 2]), np.sin(rear_poses[:, 2])]
    fit_cache = {} if with_jacobian else None
    result = forecast_rear_reference(actual, rear_poses, profile, _fit_cache=fit_cache)
    if (np.max(np.abs(result['states_world'][0, :2] - initial[:2])) > 1e-6
            or abs(float(_wrap(result['states_world'][0, 2] - initial[2]))) > 1e-6
            or abs(float(result['states_world'][0, 3] - initial[3])) > 1e-6):
        raise ExecutionBindingError('Official rear state and actual centre observation disagree')
    result.update(source_frame_id=scene.frame_id, source_time=float(scene.time),
        reference_policy='unchanged_current_published_rear_poses', contingency=None)
    result.update(binding)
    if with_jacobian:
        jac_started = time.perf_counter()
        count, inputs = len(result['states_world']), len(nominal)
        states_jacobian = np.zeros((count, 4, inputs, 3))
        rear_jacobian = np.zeros((count, 6, inputs, 3))
        steps = (1e-4, 1e-4, 1e-5)
        references = []
        columns = []
        for index in range(1, inputs):
            for axis, epsilon in enumerate(steps):
                for sign in (1., -1.):
                    changed = nominal[:, :3].copy()
                    changed[index, axis] += sign * epsilon
                    changed[:, :2] -= offset * np.c_[np.cos(changed[:, 2]), np.sin(changed[:, 2])]
                    references.append(changed)
                columns.append((index, axis, epsilon))
        batch_centre, batch_rear, batch_stopping, batch_clipping = _forecast_batch(actual,
            np.asarray(references), profile, fit_cache)
        base_stopping = np.array([name == 'P_stop' for name in result['branch_names']])
        base_clipping = np.array([row['steering_angle_clipped'] for row in result['evidence']])
        branch_changes = []
        for column, (index, axis, epsilon) in enumerate(columns):
            plus, minus = 2 * column, 2 * column + 1
            centre_difference = batch_centre[plus] - batch_centre[minus]
            rear_difference = batch_rear[plus] - batch_rear[minus]
            centre_difference[:, 2] = _wrap(centre_difference[:, 2])
            rear_difference[:, 2] = _wrap(rear_difference[:, 2])
            states_jacobian[:, :, index, axis] = centre_difference / (2 * epsilon)
            rear_jacobian[:, :, index, axis] = rear_difference / (2 * epsilon)
            if (np.any(batch_stopping[[plus, minus]] != base_stopping)
                    or np.any(batch_clipping[[plus, minus]] != base_clipping)):
                branch_changes.append([index, axis])
        result.update(states_jacobian=states_jacobian, rear_jacobian=rear_jacobian,
            jacobian_branch_stable=not branch_changes, jacobian_branch_changes=branch_changes,
            jacobian_policy='batched_central_difference_of_same_official_forward_equations;fixed_actual_first_pose',
            jacobian_steps={'world_position_m': 1e-4, 'heading_rad': 1e-5},
            jacobian_wall_s=time.perf_counter() - jac_started)
    return result
