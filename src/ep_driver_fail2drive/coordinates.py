"""Planar conversions without guessing where the SDK measures velocity.

CARLA uses x-forward/y-right, degrees; core uses x-forward/y-left, radians.
Point-motion shifts require an established reference in core axes. They do
not establish the reference of CARLA get_velocity().
"""
from __future__ import annotations

import math
from .contracts import ContractError, finite


def _xy(value, name):
    try:
        result = tuple(finite(x, name) for x in value)
    except TypeError as exc:
        raise ContractError(f"{name} must contain two components") from exc
    if len(result) != 2:
        raise ContractError(f"{name} must contain two components")
    return result


def carla_xy_to_core(value):
    """Position or polar vector, CARLA world axes to core world axes."""
    x, y = _xy(value, "carla_xy")
    return x, -y


def core_xy_to_carla(value):
    x, y = _xy(value, "core_xy")
    return x, -y


def carla_yaw_to_core(yaw_degrees):
    return -math.radians(finite(yaw_degrees, "yaw_degrees"))


def core_yaw_to_carla(yaw_radians):
    return -math.degrees(finite(yaw_radians, "yaw_radians"))


def carla_yaw_rate_to_core(degrees_per_second):
    return -math.radians(finite(degrees_per_second, "degrees_per_second"))


def shift_point_motion(velocity, acceleration, offset_world_m, yaw_rate_radps, yaw_accel_radps2):
    """v_c=v_r+omega cross r; a_c=a_r+alpha cross r-omega^2*r.

    Inputs refer to one instant in CORE axes. Caller must establish the
    measurement point. Missing angular acceleration is not replaced by zero.
    """
    vx, vy = _xy(velocity, "velocity")
    ax, ay = _xy(acceleration, "acceleration")
    rx, ry = _xy(offset_world_m, "offset_world_m")
    omega = finite(yaw_rate_radps, "yaw_rate_radps")
    alpha = finite(yaw_accel_radps2, "yaw_accel_radps2")
    return ((vx - omega * ry, vy + omega * rx),
            (ax - alpha * ry - omega**2 * rx, ay + alpha * rx - omega**2 * ry))


def center_speed_and_acceleration(velocity, acceleration):
    """Core v=norm(center velocity), a=dv/dt; derivative is undefined at rest."""
    vx, vy = _xy(velocity, "center_velocity")
    ax, ay = _xy(acceleration, "center_acceleration")
    speed = math.hypot(vx, vy)
    return speed, (vx * ax + vy * ay) / speed if speed > 1e-8 else None
