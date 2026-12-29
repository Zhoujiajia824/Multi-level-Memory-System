"""统一评分和PDM-MPC共用的控制节点舒适性指标。"""
from __future__ import annotations

import numpy as np


_KEYS = (
    "long_accel_min_mps2",
    "long_accel_max_mps2",
    "lateral_accel_abs_max_mps2",
    "long_jerk_abs_max_mps3",
    "jerk_magnitude_derivative_abs_max_mps3",
    "yaw_rate_abs_max_radps",
    "yaw_accel_abs_max_radps2",
)


def comfort_channels(states, chi, dt, cfg, *, state_jac=None, chi_jac=None):
    """把七项统一为上界判断。支持批量评分，仅单条轨迹线性化时传入导数。"""
    yaw, speed = states[..., 2], states[..., 3]
    cx, sx = np.cos(chi), np.sin(chi)
    vx, vy = speed*cx, speed*sx
    # 时间轴含初始和终端，首尾单边差分，其余中心差分。
    ax, ay, rate = np.gradient(np.stack((vx, vy, np.unwrap(yaw, axis=-1))), dt, axis=-1)
    c, s = np.cos(yaw), np.sin(yaw)
    acc, lat = ax*c + ay*s, -ax*s + ay*c
    magnitude = np.hypot(acc, lat)
    jerk, magnitude_rate, yaw_acc = np.gradient(np.stack((acc, magnitude, rate)), dt, axis=-1)

    values = np.stack((-acc, acc, lat, jerk, magnitude_rate, rate, yaw_acc))
    bounds = np.array([cfg[key] for key in _KEYS], float)
    bounds[0] *= -1.
    jac = None
    if state_jac is not None:
        dyaw, dspeed = state_jac[:, 2], state_jac[:, 3]
        dvx = cx[:, None]*dspeed - vy[:, None]*chi_jac
        dvy = sx[:, None]*dspeed + vx[:, None]*chi_jac
        # unwrap 在同一连续分支上仅对航向加减常数。时间差分与控制求导可交换。
        dax, day, drate = np.gradient(np.stack((dvx, dvy, dyaw)), dt, axis=1)
        dacc = c[:, None]*dax + s[:, None]*day + lat[:, None]*dyaw
        dlat = -s[:, None]*dax + c[:, None]*day - acc[:, None]*dyaw
        # 加速度模长在原点取零次梯度。
        dmag = np.divide(acc[:, None]*dacc + lat[:, None]*dlat, magnitude[:, None],
                         out=np.zeros_like(dacc), where=magnitude[:, None] > 0.)
        djerk, dmag_rate, dyaw_acc = np.gradient(np.stack((dacc, dmag, drate)), dt, axis=1)
        jac = np.stack((-dacc, dacc, dlat, djerk, dmag_rate, drate, dyaw_acc))
        jac[2:] *= np.sign(values[2:, :, None])
    # 纵向加速度有方向，其余五项按绝对值评估。
    np.abs(values[2:], out=values[2:])
    return values, bounds, jac


def comfort_residuals(states, controls, dt, ratio, cfg, *, state_jac=None, steer_jac=None):
    """返回各项归一化超限量及相对于展平控制序列的Jacobian，线搜索只求原值。"""
    if (state_jac is None) != (steer_jac is None):
        raise ValueError("舒适性线性化需要同时提供状态和转角导数")
    # 终端没有新控制，沿用最后一个控制段的转角及其导数。
    steer = np.concatenate((controls[:, 1], controls[-1:, 1]))
    tangent = np.tan(steer)
    chi = states[:, 2] + np.arctan(ratio*tangent)
    chi_jac = None
    if state_jac is not None:
        beta_prime = ratio*(1. + tangent**2)/(1. + (ratio*tangent)**2)
        chi_jac = state_jac[:, 2] + beta_prime[:, None]*np.vstack((steer_jac, steer_jac[-1:]))
    return response_residuals(states, chi, dt, cfg, state_jac, chi_jac)


def response_residuals(states, chi, dt, cfg, state_jac=None, chi_jac=None):
    values, bounds, jac = comfort_channels(states, chi, dt, cfg, state_jac=state_jac, chi_jac=chi_jac)
    residual = np.maximum(values - bounds[:, None], 0.) / bounds[:, None]
    if jac is not None:
        jac /= bounds[:, None, None]
        jac[~(np.isfinite(residual) & (residual > 0.))] = 0.
    return {key: (residual[i], None if jac is None else jac[i]) for i, key in enumerate(_KEYS)}
