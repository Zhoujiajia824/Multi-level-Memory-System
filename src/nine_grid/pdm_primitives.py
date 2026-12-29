"""自车 IDM 与 LQR。周车预测不读取这里的驾驶参数。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .geometry import wrap_angle


def idm_acceleration(speed, desired, gap, lead_speed, params, exponent):
    """实体净距的标准 IDM。gap=inf 表示自由通行，零速度目标独立停车。"""
    a = params["acceleration_mps2"]
    b = params["deceleration_mps2"]
    speed = np.asarray(speed, dtype=float)
    desired = np.asarray(desired, dtype=float)
    wanted = params["min_gap_m"] + np.maximum(
        0., speed * (params["headway_s"] + (speed - lead_speed)/(2*np.sqrt(a*b))))
    interaction = (wanted / np.maximum(gap, 1.e-6))**2
    ratio = np.divide(speed, desired, out=np.zeros_like(speed), where=desired > 0.)
    return np.where(desired > 0., a*(1. - ratio**exponent - interaction),
                    np.where(speed > 0., -b, 0.))


@lru_cache(maxsize=16)
def gain_table(wheelbase, rear, dt, maximum_speed, min_speed, horizon,
               q_lateral, r_lateral, q_longitudinal, r_longitudinal):
    """按0.1 m/s制表并插值，有限时域Riccati递推只依赖共用物理参数。

    横向状态为车体中心横差、车体航向误差。输入为相对前馈的转角。
    中心侧偏在小角度下约为 rear*delta/wheelbase，不能套用后轴模型。
    第三个权重惩罚转角本身。纵向在 IDM 前馈之外跟踪参考速度。
    """
    v = np.maximum(min_speed, np.arange(int(np.ceil(maximum_speed*10))+2) / 10.)
    ds = v*dt
    a = np.broadcast_to(np.eye(2), (len(v),2,2)).copy()
    a[:,0,1] = ds
    b = np.column_stack(((rear+.5*ds)*ds/wheelbase, ds/wheelbase))
    q = np.diag(q_lateral[:2])
    p, pv = q, q_longitudinal
    for _ in range(horizon):
        pb = (p @ b[...,None])[...,0]
        denom = r_lateral+q_lateral[2]+(pb*b).sum(axis=1)
        atp = a.transpose(0,2,1) @ p
        k = (atp @ b[...,None])[...,0]/denom[:,None]
        p = q + atp @ (a - b[:,:,None]*k[:,None,:])
        kv = dt*pv/(r_longitudinal + dt*dt*pv)
        pv = q_longitudinal + (1.-dt*kv)*pv
    return k, kv


def lqr_control(state, reference, delta_ff, acceleration, target_v, gains):
    longitudinal = state[:,3]
    table, kv = gains
    row = np.clip(longitudinal*10., 0., len(table)-1.)
    i = np.minimum(row.astype(int), len(table)-2)
    k = table[i] + (row-i)[:,None]*(table[i+1]-table[i])
    dx, dy = (state[:,:2]-reference[:,:2]).T
    lateral = dy*np.cos(reference[:,2])-dx*np.sin(reference[:,2])
    heading = wrap_angle(state[:,2]-reference[:,3])
    steering = delta_ff-k[:,0]*lateral-k[:,1]*heading
    return acceleration+kv*(target_v-longitudinal), steering


def _release_limit(speed, dt, jerk):
    # stop_control.brake_acceleration_limit 的批量形式。正向也预留释放加速度所需空间。
    q = jerk*dt
    speed = np.maximum(0., speed)
    n = np.maximum(1., np.ceil((np.sqrt(1.+8.*speed/(q*dt))-1.)/2.))
    return (speed/dt + q*n*(n-1.)/2.)/n


def limited_controls(speed, previous, acceleration, steering, limits, dt, wheelbase, rear):
    """按上一实际控制限幅，含恒加速度段两端的横向加速度界。"""
    jerk = limits["jerk_abs_max_mps3"]
    rate = limits["steering_rate_abs_max_radps"]*dt
    longitudinal = np.clip(acceleration, previous[:,0]-jerk*dt, previous[:,0]+jerk*dt)
    # 若初态已超速，不要求一帧恢复限速。控制序列的违规由统一质量评分记录。
    room = limits["maximum_speed_mps"]-speed
    longitudinal = np.maximum(longitudinal, -_release_limit(speed, dt, jerk))
    longitudinal = np.minimum(longitudinal, np.maximum(previous[:,0]-jerk*dt,
                                                       _release_limit(room, dt, jerk)))
    longitudinal = np.clip(longitudinal, limits["acceleration_min_mps2"], limits["acceleration_max_mps2"])
    peak = speed + dt*np.maximum(longitudinal, 0.)
    sin_beta = np.minimum(1., limits["lateral_acceleration_abs_max_mps2"]*rear/np.maximum(peak**2, 1.e-9))
    bound = np.minimum(limits["steering_abs_max_rad"],
                       np.arctan2(wheelbase*sin_beta, rear*np.sqrt(1.-sin_beta**2)))
    lateral = np.clip(steering, previous[:,1]-rate, previous[:,1]+rate)
    return np.column_stack((longitudinal, np.clip(lateral, -bound, bound)))


def propagate_batch(state, controls, wheelbase, rear, dt, substeps):
    """对候选并行执行 planner.propagate 同一显式Euler积分，保存几何中心状态。"""
    x, y, psi, v = state.T.copy()
    a, delta = controls.T
    beta = np.arctan((rear/wheelbase)*np.tan(delta))
    factor = np.sin(beta)/rear
    step = dt/substeps
    for _ in range(substeps):
        ds = v*step
        x += ds*np.cos(psi+beta)
        y += ds*np.sin(psi+beta)
        psi += ds*factor
        v += a*step
    return np.column_stack((x, y, psi, np.maximum(0.,v)))


def supported_control(envelope, speed, requested, previous, limits, dt):
    """Respect the authenticated held-control union before integrating a proposal."""
    da = limits["jerk_abs_max_mps3"] * dt
    ds = limits["steering_rate_abs_max_radps"] * dt
    steer = limits["steering_abs_max_rad"]
    command, _ = envelope.bound_held_feedback(float(speed), requested, dt,
        acceleration_bounds=(max(limits["acceleration_min_mps2"], previous[0]-da),
                             min(limits["acceleration_max_mps2"], previous[0]+da)),
        steering_bounds=(max(-steer, previous[1]-ds), min(steer, previous[1]+ds)))
    return command
