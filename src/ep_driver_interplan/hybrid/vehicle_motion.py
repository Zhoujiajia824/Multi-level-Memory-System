"""仅对周车做因果预测。沿自由运动确定车道几何，IDM 在相同几何上同步更新行程。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _defaults():
    # 兼容未带新参数的旧运行配置。唯一数值来源仍为项目参数表。
    path = Path(__file__).resolve().parents[3] / "config" / "interplan" / "hybrid.json"
    return json.loads(path.read_text(encoding="utf8"))["prediction"]["vehicle_motion"]


def motion_parameters(cfg):
    supplied = cfg.get("vehicle_motion", {})
    if not isinstance(supplied, dict) or supplied.keys() - _defaults().keys():
        raise ValueError("prediction.vehicle_motion 有未知参数或类型错误")
    params = {**_defaults(), **supplied}
    for key, value in params.items():
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"prediction.vehicle_motion.{key} 必须是有限正数")
    if params["same_direction_rad"] >= math.pi / 2:
        raise ValueError("同向夹角必须小于直角")
    if params["idm_max_braking_mps2"] < params["idm_comfort_braking_mps2"]:
        raise ValueError("IDM最大减速度不能小于舒适减速度")
    return params


def free_motion(actor, track, times, low_speed, params, *, release_ceiling=None):
    """积分衰减加速度，减速至零时精确截断。无地图时转率也衰减，不持续绕圈。"""
    vx, vy = actor.velocity
    speed = math.hypot(vx, vy)
    reverse = vx * math.cos(actor.heading) + vy * math.sin(actor.heading) < 0
    chi = math.atan2(vy, vx) if speed > 0 else actor.heading
    a = float(track["z"][3])
    omega = float(track["z"][5])
    if speed < low_speed:
        # 低速不从单帧踏板信号推断起步。只接纳速度确实增长支持的加速度。
        growth = track.get("measured_dv_dt", 0.0) if track.get("advancing") else 0.0
        a = min(a, max(0.0, growth))
        omega = 0.0
    if reverse:
        # 车身与运动方向相反时，沿实际速度而非地图正向推进。
        a = min(0.0, a)
        omega = 0.0
    if speed == 0:
        a = 0.0
        mode = "stationary"
    elif reverse:
        mode = "reverse"
    elif speed < low_speed:
        mode = "creep"
    else:
        mode = "moving"
    if release_ceiling is not None and a > 0:
        # 跟驰起步时，瞬时加速度很小。放开自由速度上界后仍逐步由IDM决定实际加速量。
        a = max(a, release_ceiling)
    tau = params["acceleration_decay_s"]
    t = times
    if speed + a * tau < 0:
        stop = -tau * math.log1p(speed / (a * tau))
        t = np.minimum(times, stop)
    gain = -tau * np.expm1(-t / tau)
    speeds = np.maximum(0.0, speed + a * gain)
    speeds[speeds < 1e-10] = 0.0
    distance = speed * t + a * tau * (t - gain)
    turn_tau = params["turn_decay_s"]
    turn = -omega * turn_tau * np.expm1(-t / turn_tau)
    angles = chi + (turn[1:] + turn[:-1]) * 0.5
    delta = np.diff(distance)[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    xy = np.vstack((actor.position, actor.position + np.cumsum(delta, axis=0)))
    heading = (actor.heading + turn + np.pi) % (2 * np.pi) - np.pi
    result = np.column_stack((xy, heading, speeds))
    result[0, 2:] = actor.heading, speed
    return (
        result,
        distance,
        {
            "motion_state": mode,
            "acceleration_mps2": a,
            "filtered_acceleration_mps2": float(track["z"][3]),
            "measured_dv_dt_mps2": track.get("measured_dv_dt"),
            "observed_progress": track.get("advancing"),
            "decay_s": tau,
        },
    )


@dataclass
class Occupancy:
    """同一条有向车道链上的站距、横向投影、车身半长半宽及沿道方向余弦。"""

    s: np.ndarray
    d: np.ndarray
    length: np.ndarray
    width: np.ndarray
    alignment: np.ndarray

    @classmethod
    def projected(cls, actor, trajectory, s, d, tangent):
        angle = trajectory[:, 2] - tangent
        c, u = np.cos(angle), np.abs(np.sin(angle))
        half_l = 0.5 * (actor.length * np.abs(c) + actor.width * u)
        half_w = 0.5 * (actor.width * np.abs(c) + actor.length * u)
        return cls(s, d, half_l, half_w, c)

    def sample(self, phase):
        j = int(phase)
        if j >= len(self.s) - 1 or j == phase:
            return self.s[j], self.d[j], self.length[j], self.width[j], self.alignment[j]
        r = phase - j
        return tuple(a[j] + r * (a[j + 1] - a[j]) for a in (self.s, self.d, self.length, self.width, self.alignment))


def idm_acceleration(v, v_lead, gap, body_offset, desired, p):
    """以轴向车身投影还原 highway-env 的中心距口径，记录仍用净距。"""
    a, b = p["idm_acceleration_mps2"], p["idm_comfort_braking_mps2"]
    target = (
        body_offset + p["idm_min_gap_m"] + max(0.0, v * p["idm_headway_s"] + v * (v - v_lead) / (2 * math.sqrt(a * b)))
    )
    if gap <= 0:
        return -p["idm_max_braking_mps2"]
    return max(
        -p["idm_max_braking_mps2"], a * (1 - (v / desired) ** p["idm_exponent"] - (target / (gap + body_offset)) ** 2)
    )


def nearest_leader(own, neighbors, phase, key, i, cos_limit):
    s, d, length, width, _ = own.sample(phase[key][i])
    nearest = None
    for other, occ in neighbors.items():
        lead_s, lead_d, lead_l, lead_w, alignment = occ.sample(phase[other][i])
        if alignment < cos_limit or lead_s <= s or abs(lead_d - d) >= width + lead_w:
            continue
        candidate = (lead_s - lead_l - s - length, other, alignment, length + lead_l)
        if nearest is None or candidate < nearest:
            nearest = candidate
    return nearest


def queue_releases(paths, corridors, diagnostics, times, params):
    """只处理已有位移、速率上升且前车正在拉开距离的低速车队，静止不作起步假设。"""
    cos_limit = math.cos(params["same_direction_rad"])
    headway, jam = params["idm_headway_s"], params["idm_min_gap_m"]
    phase = {key: (0,) for key in paths}
    for key, (own, neighbors, _) in corridors.items():
        motion = diagnostics[key]["motion"]
        v = paths[key][0, 3]
        if (v * headway >= jam or not motion["observed_progress"]
                or (motion["measured_dv_dt_mps2"] or 0) <= 0 or motion["acceleration_mps2"] <= 0):
            continue
        nearest = nearest_leader(own, neighbors, phase, key, 0, cos_limit)
        if nearest is None:
            continue
        gap, leader, alignment, _ = nearest
        lead_v = paths[leader][0, 3] * alignment
        if lead_v <= v or not 0 < gap <= jam + lead_v * headway:
            continue
        # 前车第一个预测步完全来自本帧已知状态，不访问仿真下一帧。
        a_lead = (paths[leader][1, 3] * alignment - lead_v) / (times[1] - times[0])
        ceiling = min(params["idm_acceleration_mps2"], float(a_lead))
        if ceiling > motion["acceleration_mps2"]:
            yield key, leader, ceiling


def interact(paths, distances, corridors, diagnostics, times, params):
    """每步先读所有车上一步的状态，再同时更新。IDM只约束自由预测，不生成自车控制。"""
    if not corridors:
        return
    cos_limit = math.cos(params["same_direction_rad"])
    phase = {key: np.arange(len(times), dtype=float) for key in paths}
    speeds = {key: path[:, 3].copy() for key, path in paths.items()}
    progress = {key: 0.0 for key in corridors}
    for i, dt in enumerate(np.diff(times)):
        for key, (own, neighbors, desired) in corridors.items():
            nearest = nearest_leader(own, neighbors, phase, key, i, cos_limit)

            free = paths[key][:, 3]
            v = speeds[key][i]
            next_v = free[i + 1]
            follower_acc = 0.0
            if nearest is not None:
                gap, leader, alignment, body_offset = nearest
                follower_acc = idm_acceleration(v, speeds[leader][i] * alignment, gap, body_offset, desired, params)
                next_v = min(next_v, max(0.0, v + follower_acc * dt))
                if next_v < free[i + 1] - 1e-9:
                    diag = diagnostics[key]["idm"]
                    if not diag["leaders"] or diag["leaders"][-1]["id"] != leader:
                        diag["leaders"].append({"id": leader, "step": i, "gap_m": float(gap)})
                    diag["limited_steps"] += 1
            # 前车离开后可以回升，但不能瞬间跳回自由流速度。
            if v < free[i] - 1e-9:
                next_v = min(next_v, v + params["idm_acceleration_mps2"] * dt)
            speeds[key][i + 1] = next_v
            arc = distances[key]
            if v == free[i] and next_v == free[i + 1]:
                progress[key] += arc[i + 1] - arc[i]
            else:
                # 末速截断为零时只积分到停车点。
                elapsed = dt
                if next_v == 0 and follower_acc < 0:
                    elapsed = min(dt, v / -follower_acc)
                progress[key] += min(arc[i + 1] - arc[i], (v + next_v) * 0.5 * elapsed)
            # 自由运动可能停在时域中部。选择首个到达该位置的节点。
            if abs(progress[key] - arc[i + 1]) < 1e-9:
                continue
            j = max(1, min(i + 1, int(np.searchsorted(arc, progress[key]))))
            phase[key][i + 1] = j - 1 + (progress[key] - arc[j - 1]) / max(arc[j] - arc[j - 1], 1e-12)

    for key in corridors:
        if not diagnostics[key]["idm"]["limited_steps"]:
            continue
        path = paths[key]
        grid = np.arange(len(path))
        path[:, 0] = np.interp(phase[key], grid, path[:, 0])
        path[:, 1] = np.interp(phase[key], grid, path[:, 1])
        path[1:, 2] = (np.interp(phase[key][1:], grid, np.unwrap(path[:, 2])) + np.pi) % (2 * np.pi) - np.pi
        path[:, 3] = speeds[key]
