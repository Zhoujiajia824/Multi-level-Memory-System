"""离散制动释放包络；速度m/s，加速度m/s²，jerk为m/s³，步长s。

模型与MPC一致：每段加速度恒定，下一段最多以jerk*dt提高加速度。
这是非倒退与制动释放的纵向可行条件，不证明道路或交通安全。
"""
from __future__ import annotations

import math


def _inputs(value, dt, jerk):
    value, dt, jerk = float(value), float(dt), float(jerk)
    if not all(math.isfinite(v) for v in (value, dt, jerk)) or dt <= 0 or jerk <= 0:
        raise ValueError('制动释放包络需要有限状态、正步长和正jerk上限')
    return value, dt, jerk


def stopping_speed_required(acceleration, dt, jerk):
    """从本段负加速度开始，以最大正jerk逐段释放到0所需的最小速度。"""
    acceleration, dt, jerk = _inputs(acceleration, dt, jerk)
    b = max(0., -acceleration)
    q = jerk * dt
    n = max(1, int(math.ceil(b / q)))
    return dt * (n * b - q * n * (n - 1) / 2)


def brake_acceleration_limit(speed, dt, jerk):
    """返回非负b_max；若本段a>=-b_max，最快释放制动可保持未来速度非负。

    可行带还必须与前一真实加速度的jerk区间相交。初态区间为空时，
    不能通过本函数声称同时满足jerk与非倒退。
    """
    speed, dt, jerk = _inputs(speed, dt, jerk)
    if speed < 0:
        raise ValueError('制动释放包络不接受负速度')
    q = jerk * dt
    ratio = speed / (q * dt)
    n = max(1, int(math.ceil((math.sqrt(1 + 8 * ratio) - 1) / 2)))
    return (speed / dt + q * n * (n - 1) / 2) / n


def jerk_limited_speed_transition(speed, target_speed, initial_acceleration, dt, jerk,
                                  max_braking, *, max_acceleration=3., steps=None):
    """A discrete braking/holding/release profile with terminal acceleration 0.

    ``target_speed`` is an upper target: a strong initial negative acceleration
    may require safely undershooting it. This helper never clips negative
    physical speed or invents an instantaneous acceleration change. An initial
    state outside the jerk/non-reversing viable band raises ValueError.

    ``distance_upper_m`` covers the complete transition, including release,
    even when the returned arrays are truncated/padded to ``steps``. Its
    left/right endpoint bound also covers MPC's forward integration substeps.
    """
    speed, dt, jerk = _inputs(speed, dt, jerk)
    target_speed, initial_acceleration = float(target_speed), float(initial_acceleration)
    max_braking, max_acceleration = float(max_braking), float(max_acceleration)
    if (speed < 0. or not all(math.isfinite(value) for value in
            (target_speed, initial_acceleration, max_braking, max_acceleration))
            or target_speed < 0. or max_braking <= 0. or max_acceleration <= 0.
            or (steps is not None and (type(steps) is not int or steps < 1))):
        raise ValueError('离散速度过渡需要非负速度、有限加速度及正制动/驱动界限')
    accelerations, speeds = [], [speed]
    previous, distance, recovery = initial_acceleration, 0., False
    q = jerk*dt
    for _ in range(5000):
        if speed <= target_speed+1e-8 and abs(previous) <= 1e-10:
            break
        low, high = max(-max_braking, previous-q), min(max_acceleration, previous+q)
        if low > high+1e-10:
            raise ValueError('初始加速度的jerk区间与纵向控制限幅无交集')
        if speed <= target_speed+1e-8:
            desired = max(0., previous-q) if previous > 0. else min(0., previous+q)
            acceleration = min(high, max(low, desired))
        else:
            release = brake_acceleration_limit(max(0., speed-target_speed), dt, jerk)
            acceleration = max(low, -min(max_braking, release))
            if acceleration > high+1e-10:
                # Exact target speed cannot be maintained from this observed
                # braking state. Release as fast as jerk permits, keeping the
                # physical zero-speed viability bound below.
                acceleration, recovery = high, True
            else:
                acceleration = min(high, acceleration)
        physical_limit = brake_acceleration_limit(speed, dt, jerk)
        if acceleration < -physical_limit-1e-9:
            raise ValueError('初态无法同时满足jerk、制动释放和非倒退约束')
        if abs(acceleration) <= 1e-10:
            acceleration = 0.
        following = speed+acceleration*dt
        if following < -1e-9:
            raise ValueError('速度过渡不能生成负物理速度')
        following = max(0., following)
        distance += max(speed, following)*dt
        accelerations.append(float(acceleration)); speeds.append(float(following))
        speed, previous = following, acceleration
    else:
        raise ValueError('离散速度过渡未在有限时间内达到稳定速度')
    completion_steps = len(accelerations)
    output_steps = completion_steps if steps is None else steps
    if output_steps > completion_steps:
        accelerations += [0.]*(output_steps-completion_steps)
        speeds += [speed]*(output_steps-completion_steps)
    return dict(accelerations=accelerations[:output_steps], speeds=speeds[:output_steps+1],
        distance_upper_m=float(distance), complete=bool(completion_steps <= output_steps),
        profile_complete=True, completion_steps=completion_steps,
        duration_s=float(completion_steps*dt), terminal_acceleration=0.,
        recovery=bool(recovery), feasible=True,
        policy='same_dt_piecewise_acceleration_jerk_bounded_release_to_zero')
