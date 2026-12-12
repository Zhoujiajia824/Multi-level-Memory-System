"""Reintegrate a causal selected-control suffix from the actual current state.

The result is a geometric proposal. It neither executes controls nor inherits
the previous plan's traffic/map safety certificate. Current actors, permitted
map area and the complete maneuver timing must all be checked by the caller.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


SELECTED_MOTION_SCHEMA = 'interplan-selected-motion-1'
_NUMERICAL_TOLERANCE = 1e-9


def _finite_number(value):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(float(value)))


def selected_motion_prefix(scene, witness, config):
    """Return remaining witnessed controls re-rolled from ``scene``, or None.

    Age must lie on the current MPC time grid within the bounded official
    sampling jitter ``min(0.001, 0.01*step_s)``. This tolerance only chooses
    consumed segment indices; source causality is checked independently and
    the exact current state/time are retained. A suffix is never interpolated,
    extended or padded. At most the original configured horizon and three
    seconds can be witnessed. No pose, actuator, command or speed is clipped.

    ``source_frame_id`` must name a prior/current frame, not a new episode;
    the canonical ``episode:frame`` prefix is checked when present. Identity
    alone does not authenticate a selected plan: only the caller's causal
    final-selection/registration path may supply this witness.
    """
    if not isinstance(witness, Mapping) or witness.get('schema') != SELECTED_MOTION_SCHEMA:
        return None
    if not isinstance(config, Mapping) or not isinstance(config.get('mpc', {}), Mapping):
        return None
    p = config.get('mpc', {})
    dt = p.get('step_s', .1)
    step = witness.get('step_s')
    source_time = witness.get('source_time')
    current_time = getattr(scene, 'time', None)
    if not all(_finite_number(value) for value in (dt, step, source_time, current_time)):
        return None
    dt, step, source_time, current_time = map(float, (dt, step, source_time, current_time))
    if dt <= 0. or step <= 0. or step != dt:
        return None
    horizon_steps = p.get('horizon_steps', 30)
    substeps = p.get('physics_substeps', 5)
    if (not isinstance(horizon_steps, Integral) or isinstance(horizon_steps, (bool, np.bool_))
            or horizon_steps < 1 or not isinstance(substeps, Integral)
            or isinstance(substeps, (bool, np.bool_)) or substeps < 1):
        return None
    source_frame = witness.get('source_frame_id')
    current_frame = getattr(scene, 'frame_id', None)
    if (not isinstance(source_frame, str) or not source_frame.strip()
            or not isinstance(current_frame, str) or not current_frame.strip()):
        return None
    source_episode = source_frame.rsplit(':', 1)[0] if ':' in source_frame else None
    current_episode = current_frame.rsplit(':', 1)[0] if ':' in current_frame else None
    if source_episode != current_episode:
        return None
    age = current_time-source_time
    if age < -_NUMERICAL_TOLERANCE:
        return None
    offset = int(round(age/dt))
    grid_error = age-offset*dt
    grid_tolerance = min(.001, .01*dt)
    if offset < 0 or abs(grid_error) > grid_tolerance:
        return None
    if offset == 0 and source_frame != current_frame:
        return None
    if offset > 0 and source_frame == current_frame:
        return None
    if source_episode is not None and offset > 0:
        try:
            if int(source_frame.rsplit(':', 1)[1]) >= int(current_frame.rsplit(':', 1)[1]):
                return None
        except ValueError:
            # Some platform frame suffixes are opaque. Their causal time is
            # still checked; episode ownership comes from the final selector.
            pass
    raw_controls = witness.get('controls')
    try:
        count = len(raw_controls)
    except (TypeError, ValueError):
        return None
    if (count < 1 or count > int(horizon_steps) or count*dt > 3.+_NUMERICAL_TOLERANCE
            or offset >= count):
        return None
    try:
        controls = np.asarray(raw_controls)
        if controls.dtype.kind not in 'fiu' or controls.shape != (count, 2):
            return None
        controls = controls.astype(float, copy=True)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(controls).all():
        return None
    limits = [p.get('acceleration_min_mps2', -6.), p.get('acceleration_max_mps2', 3.),
              p.get('steering_abs_max_rad', .6), p.get('jerk_abs_max_mps3', 8.),
              p.get('steering_rate_abs_max_radps', .8)]
    if not all(_finite_number(value) for value in limits):
        return None
    min_a, max_a, max_delta, max_jerk, max_rate = map(float, limits)
    if (not min_a < 0. < max_a or not 0. < max_delta < math.pi/2
            or max_jerk <= 0. or max_rate <= 0.):
        return None
    try:
        ego = scene.ego
        position, velocity = np.asarray(ego.position, float), np.asarray(ego.velocity, float)
        previous = np.asarray(scene.diagnostics['previous_control'], float)
        heading, length = float(ego.heading), float(ego.length)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
    if (position.shape != (2,) or velocity.shape != (2,) or previous.shape != (2,)
            or not np.isfinite(position).all() or not np.isfinite(velocity).all()
            or not np.isfinite(previous).all() or not math.isfinite(heading)
            or not math.isfinite(length) or length <= 0.):
        return None
    speed = float(np.linalg.norm(velocity))
    if float(velocity @ np.array([math.cos(heading), math.sin(heading)])) < -_NUMERICAL_TOLERANCE:
        return None
    # Lazy imports permit the numerical worker's planner to import this helper
    # without a module cycle. No numerical dependency is imported by the SDK
    # merely validating/storing the small witness dictionary.
    from .planner import propagate
    from .realtime_solver import bicycle_geometry
    from .stop_control import brake_acceleration_limit
    try:
        wheelbase, rear = bicycle_geometry(length, ego.wheelbase_m, ego.rear_axle_to_center_m)
    except (TypeError, ValueError, OverflowError):
        return None
    state = np.r_[position, heading, speed]
    source_anchor = state.copy()
    witness_end_time = source_time+count*dt
    suffix_end = count
    # Sampling jitter may place the current timestamp just after a nominal
    # control boundary. Only whole original controls are reusable, so omit
    # the last whole segment rather than extending the old horizon or
    # interpolating/partially replaying an old command.
    while (suffix_end > offset and
            current_time+(suffix_end-offset)*dt > witness_end_time+_NUMERICAL_TOLERANCE):
        suffix_end -= 1
    if suffix_end <= offset:
        return None
    used = controls[offset:suffix_end].copy()
    states, dense = [state.copy()], [state.copy()]
    for command in used:
        acceleration, steering = map(float, command)
        if (acceleration < min_a-_NUMERICAL_TOLERANCE
                or acceleration > max_a+_NUMERICAL_TOLERANCE
                or abs(steering) > max_delta+_NUMERICAL_TOLERANCE
                or abs(acceleration-previous[0]) > max_jerk*dt+_NUMERICAL_TOLERANCE
                or abs(steering-previous[1]) > max_rate*dt+_NUMERICAL_TOLERANCE
                or state[3] < 0.):
            return None
        if acceleration < -brake_acceleration_limit(float(state[3]), dt, max_jerk)-_NUMERICAL_TOLERANCE:
            return None
        for _ in range(int(substeps)):
            state = propagate(state, command, length, dt/int(substeps), 1, wheelbase, rear)
            if not np.isfinite(state).all() or state[3] < -_NUMERICAL_TOLERANCE:
                return None
            dense.append(state.copy())
        states.append(state.copy())
        previous = command
    states = np.asarray(states, float)
    dense = np.asarray(dense, float)
    beta = math.atan(rear/wheelbase*math.tan(float(used[-1, 1])))
    terminal_velocity = states[-1, 3]*np.array([
        math.cos(states[-1, 2]+beta), math.sin(states[-1, 2]+beta)])
    if len(used) > 1:
        previous_beta = math.atan(rear/wheelbase*math.tan(float(used[-2, 1])))
        previous_velocity = states[-2, 3]*np.array([
            math.cos(states[-2, 2]+previous_beta), math.sin(states[-2, 2]+previous_beta)])
    else:
        previous_velocity = velocity
    times = np.arange(len(states), dtype=float)*dt
    return dict(schema=SELECTED_MOTION_SCHEMA, states_world=states, used_controls=used, times=times,
        dense_states_world=dense, dense_times=np.arange(len(dense), dtype=float)*(dt/int(substeps)),
        terminal_state_world=states[-1].copy(), terminal_world_velocity=terminal_velocity,
        terminal_world_acceleration=(terminal_velocity-previous_velocity)/dt,
        terminal_speed_mps=float(states[-1, 3]), terminal_heading_rad=float(states[-1, 2]),
        terminal_acceleration_mps2=float(used[-1, 0]), terminal_steering_rad=float(used[-1, 1]),
        terminal_time_offset_s=float(times[-1]), remaining_duration_s=float(times[-1]),
        source_anchor_world=source_anchor, age_s=float(age), start_segment_index=offset,
        witness_source_frame_id=source_frame, witness_source_time=source_time,
        current_frame_id=current_frame, current_time=current_time,
        witness_horizon_end_time=float(witness_end_time),
        remaining_end_time=float(current_time+times[-1]),
        source_tail_segments_omitted=int(count-suffix_end),
        age_grid_error_s=float(abs(grid_error)), age_grid_signed_error_s=float(grid_error),
        grid_tolerance_s=float(grid_tolerance), numerical_time_tolerance_s=_NUMERICAL_TOLERANCE,
        control_constraints_checked=('acceleration', 'steering', 'jerk', 'steering_rate',
                                     'nonnegative_speed', 'brake_release_viability'),
        safety_certificate=False, future_state_kind='modelled_not_observed',
        requires_current_actor_map_and_complete_maneuver_review=True)
