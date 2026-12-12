"""Reachable traversal-time bounds shared by borrowing admission and MPC.

These curves describe an admitted progress schedule, not road or collision
safety. Both consumers must use the same current state, limits and time grid.
Distances use conservative endpoint-speed bounds for every constant-control
segment, independently of the number of integration substeps.
"""
from __future__ import annotations

import math
from numbers import Real

from .stop_control import brake_acceleration_limit


VERSION = 'interplan-reachable-traversal-envelope-1'


def _number(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('Traversal '+name+' must be a finite number')
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0.) or (nonnegative and value < 0.):
        raise ValueError('Traversal '+name+' is outside its finite bounds')
    return value


def _profile(speed, initial_acceleration, target, dt, max_acceleration,
             max_braking, max_jerk, steps, *, slow, progress_acceleration, progress_jerk):
    velocities, accelerations = [float(speed)], []
    previous = float(initial_acceleration)
    recovery = False
    for index in range(steps):
        # Fastest physical deceleration bounds the slow schedule from above
        # the floor. Below it, the slow schedule deliberately uses the declared
        # progress acceleration/jerk; it never invents an instantaneous v jump.
        increasing = speed < target-1e-10
        jerk = min(max_jerk, progress_jerk) if slow and increasing else max_jerk
        limit = min(max_acceleration, progress_acceleration) if slow and increasing else max_acceleration
        if increasing and previous > limit:
            # Release an inherited positive acceleration above the slow bound
            # fast enough to keep the cap recovery envelope nested.
            jerk = max_jerk
            recovery = True

        def interval(bound):
            physical_release = brake_acceleration_limit(speed, dt, max_jerk)
            return (max(-max_braking, previous-bound*dt, -physical_release),
                    min(max_acceleration, previous+bound*dt))

        low, high = interval(jerk)
        if low > high+1e-10 and jerk < max_jerk:
            jerk = max_jerk
            low, high = interval(jerk)
            recovery = True
        if low > high+1e-10:
            return dict(feasible=False, reason='no_jerk_control_nonnegative_speed_intersection',
                        failed_step=index+1)
        if speed > target+1e-10:
            # S-shaped braking includes the release to zero acceleration. A
            # strong inherited brake may unavoidably undershoot the target.
            release = brake_acceleration_limit(speed-target, dt, max_jerk)
            desired = -min(max_braking, release)
        elif speed < target-1e-10:
            # The same discrete release formula applies to positive a: there
            # must be enough velocity headroom to release it at the target.
            release = brake_acceleration_limit(target-speed, dt, jerk)
            desired = min(limit, release)
        else:
            desired = 0.
        acceleration = min(high, max(low, desired))
        if abs(acceleration) < 1e-10:
            acceleration = 0.
        following = speed+acceleration*dt
        if following < -1e-9 or not math.isfinite(following):
            return dict(feasible=False, reason='nonnegative_speed_not_reachable', failed_step=index+1)
        following = max(0., following)
        if ((speed <= target and following > target+1e-8)
                or (speed >= target and following < target-1e-8)):
            recovery = True
        accelerations.append(float(acceleration))
        velocities.append(float(following))
        speed, previous = following, acceleration
    return dict(feasible=True, velocities=velocities, accelerations=accelerations, recovery=recovery)


def maneuver_timing(speed, initial_acceleration, speed_cap, minimum_speed, dt,
                    max_acceleration, max_braking, max_jerk, *, steps,
                    progress_acceleration=1.5, progress_jerk=3.5, progress_tolerance_m=.25):
    """Return one reachable slow/fast envelope on the caller's discrete grid.

    ``lower_v/upper_v`` and ``lower_s/upper_s`` contain the initial observation
    and ``steps`` future samples. Distances are relative to the current station
    on the SAME traversal path. The source distance bounds are exactly zero;
    subsequent lower/upper distance bounds subtract/add the declared tolerance.
    Acceleration arrays have ``steps`` samples and include no invented past a.

    A speed initially above the cap recovers through a physical S-curve; an
    unavoidable initial acceleration overshoot is explicit in the envelope.
    An impossible observed actuator state returns ``feasible=False`` and empty
    curves, so the caller can choose its existing minimum-risk braking policy.
    Invalid static configuration raises ValueError rather than fabricating it.
    """
    speed_cap = _number(speed_cap, 'speed_cap', nonnegative=True)
    minimum_speed = _number(minimum_speed, 'minimum_speed', nonnegative=True)
    dt = _number(dt, 'dt', positive=True)
    max_acceleration = _number(max_acceleration, 'max_acceleration', positive=True)
    max_braking = _number(max_braking, 'max_braking', positive=True)
    max_jerk = _number(max_jerk, 'max_jerk', positive=True)
    progress_acceleration = _number(progress_acceleration, 'progress_acceleration', positive=True)
    progress_jerk = _number(progress_jerk, 'progress_jerk', positive=True)
    progress_tolerance_m = _number(progress_tolerance_m, 'progress_tolerance_m', nonnegative=True)
    if type(steps) is not int or steps < 1:
        raise ValueError('Traversal steps must be a positive integer')
    if minimum_speed > speed_cap:
        raise ValueError('Traversal minimum_speed cannot exceed speed_cap')
    configuration = dict(speed_cap=speed_cap, minimum_speed=minimum_speed, dt=dt, steps=steps,
        max_acceleration=max_acceleration, max_braking=max_braking, max_jerk=max_jerk,
        progress_acceleration=progress_acceleration, progress_jerk=progress_jerk,
        progress_tolerance_m=progress_tolerance_m,
        integration='lower:sum(min_endpoint_v)*dt;upper:sum(max_endpoint_v)*dt',
        progress_frame='relative_station_on_current_traversal;source_zero')
    base = dict(version=VERSION, configuration=configuration, feasible=False, reason=None,
                lower_s=[], upper_s=[], lower_v=[], upper_v=[], lower_a=[], upper_a=[],
                safety_certificate=False)
    try:
        speed = _number(speed, 'initial_speed', nonnegative=True)
        initial_acceleration = _number(initial_acceleration, 'initial_acceleration')
    except ValueError:
        base['reason'] = 'invalid_observed_initial_state'
        return base
    base.update(initial_speed=speed, initial_acceleration=initial_acceleration)
    profiles = []
    for target, slow in ((minimum_speed, True), (speed_cap, False)):
        value = _profile(speed, initial_acceleration, target, dt, max_acceleration,
            max_braking, max_jerk, steps, slow=slow,
            progress_acceleration=progress_acceleration, progress_jerk=progress_jerk)
        if not value['feasible']:
            base.update(reason=value['reason'], failed_step=value.get('failed_step'),
                        failed_bound='lower' if slow else 'upper')
            return base
        profiles.append(value)
    lower, upper = profiles
    if any(low > high+1e-8 for low, high in zip(lower['velocities'], upper['velocities'])):
        base['reason'] = 'reachable_timing_envelopes_cross'
        return base
    lower_s, upper_s = [0.], [0.]
    lower_distance = upper_distance = 0.
    for index in range(steps):
        lower_distance += min(lower['velocities'][index:index+2])*dt
        upper_distance += max(upper['velocities'][index:index+2])*dt
        lower_s.append(max(0., lower_distance-progress_tolerance_m))
        upper_s.append(upper_distance+progress_tolerance_m)
    base.update(feasible=True, reason=None, lower_s=lower_s, upper_s=upper_s,
        lower_v=lower['velocities'], upper_v=upper['velocities'],
        lower_a=lower['accelerations'], upper_a=upper['accelerations'],
        lower_recovery=lower['recovery'], upper_recovery=upper['recovery'],
        source_speed_above_cap=bool(speed>speed_cap+1e-8))
    return base
