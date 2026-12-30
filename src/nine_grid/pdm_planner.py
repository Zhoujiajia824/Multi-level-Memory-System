"""PDM-Closed候选生成。仅产生候选，不裁决或改写规划器状态。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from .contracts import PlanResult
from .geometry import lane_speed_limits, polyline_lengths, project_polyline, sample_polyline
from .pdm_parameters import default_parameters
from .pdm_paths import build_path, path_choices, samples, transition_error
from .pdm_topology import KEEP, LEFT, RIGHT
from .pdm_primitives import gain_table, idm_acceleration, limited_controls, lqr_control, propagate_batch
from .realtime_solver import bicycle_geometry


def _prediction_data(predictions, n, dt):
    ids = sorted(predictions.actors)
    times = np.arange(n)*dt
    if ids and predictions.times[-1] < n*dt-1.e-8:
        raise ValueError("PDM预测时域不足")
    rows = []
    for name in ids:
        obj = predictions.actors[name]
        xyhv = predictions.trajectories[name]
        h = np.unwrap(xyhv[:,2])
        half_w = obj.width/2.
        half_l = obj.length/2.
        if obj.kind=="pedestrian":
            half_w = obj.radius or half_w
            half_l = 0.  # 圆形单独处理
        rows.append(np.column_stack([np.interp(times, predictions.times, col)
                    for col in (xyhv[:,0],xyhv[:,1],h,xyhv[:,3])] +
                    [np.full(n,half_l),np.full(n,half_w)]))
    return ids, np.stack(rows,axis=1) if rows else None


def _actor_stations(path, observed, step):
    """一次性投影该路径上所有预测节点，矩形用切向/法向支撑，行人用圆半径。"""
    x, y, h, v, length, width = np.moveaxis(observed, 2, 0)
    index = cKDTree(path[:,:2]).query(observed[:,:,:2])[1]
    local = path[index]
    dx, dy, angle = x-local[:,:,0], y-local[:,:,1], local[:,:,2]
    c, s = np.cos(angle), np.sin(angle)
    along = index*step+c*dx+s*dy
    across = c*dy-s*dx
    cosine, sine = np.cos(h-angle), np.abs(np.sin(h-angle))
    half_l = np.where(length>0.,np.abs(cosine)*length+sine*width,width)
    half_w = np.where(length>0.,np.abs(cosine)*width+sine*length,width)
    return np.stack((along, across, half_l, half_w, np.maximum(v*cosine,0.)),axis=-1)


def _at(paths, rows, stations, step):
    key = np.clip(stations/step,0.,paths.shape[1]-1.)
    idx = np.minimum(key.astype(int), paths.shape[1]-2)
    value = paths[rows,idx]
    return value + (key-idx)[:,None]*(paths[rows,idx+1]-value)


def _fractions(settings, answer):
    if answer is None:
        return settings["speed_fractions"]
    r = answer.pdm_parameters["speed_fraction"]
    dr = settings["sampling"]["reflection" if answer.source=="reflection" else "regular"][1]
    lo, hi = settings["continuous_bounds"]["speed_fraction"]
    return [x for x in (r, round(r-dr,8), round(r+dr,8)) if lo <= x <= hi]


def _rollout(scene, config, paths, rows, fractions, params, actor_data, stop, wheelbase, rear):
    """所有候选并行推进，逐段重算真实状态下的净距、约束前车和LQR误差。"""
    m, p = config["mpc"], config["pdm"]
    dt, n = m["step_s"], m["horizon_steps"]
    spacing = config["local_reference"]["sample_m"]
    ego = scene.ego
    size = len(rows)
    states = np.empty((size,n+1,4))
    controls = np.empty((size,n,2))
    states[:,0] = [*ego.position, ego.heading, np.linalg.norm(ego.velocity)]
    previous = np.broadcast_to(scene.diagnostics.get("previous_control",(0.,0.)),(size,2))
    target_v = states[:,0,3]
    station = np.zeros(size)
    gains = gain_table(wheelbase, rear, dt, m["maximum_speed_mps"], p["lqr_min_speed_mps"],
                       p["lqr_horizon_steps"],tuple(p["q_lateral"]),p["r_lateral"],
                       p["q_longitudinal"],p["r_longitudinal"])
    ids, projected = actor_data
    preference = ids.index(params["leading_agent"]) if params["leading_agent"] in ids else None
    clearance = config["risk"]["body_clearance_margin_m"]
    lead_ids = np.full((size,n), -1, int)
    gaps = np.full((size,n), np.inf)
    targets = np.empty((size,n))
    batch = np.arange(size)
    b = params["deceleration_mps2"]
    for k in range(n):
        state = states[:,k]
        v = state[:,3]
        ref = _at(paths, rows, station, spacing)
        cos, sin = np.cos(ref[:,2]), np.sin(ref[:,2])
        dx, dy = (state[:,:2]-ref[:,:2]).T
        station += cos*dx + sin*dy
        d = cos*dy-sin*dx
        phi = state[:,2]-ref[:,2]
        c, s = np.abs(np.cos(phi)), np.abs(np.sin(phi))
        front = (ego.length*c + ego.width*s)/2.
        width = (ego.width*c + ego.length*s)/2.
        target = np.minimum(np.minimum(ref[:,5]*fractions, params["speed_cap_mps"]),ref[:,6])
        lead_v = np.zeros(size)
        if ids:
            along, lateral, half_l, half_w, speed = projected[rows,k].transpose(2,0,1)
            overlap = (np.abs(lateral-d[:,None]) <= half_w+width[:,None]+clearance)
            ahead = overlap & (along>station[:,None])
            direct = np.where(ahead, along-half_l-(station+front)[:,None], np.inf)
            index = direct.argmin(axis=1)
            gap = direct[batch,index]
            lead_ids[:,k] = np.where(np.isfinite(gap), index, -1)
            gaps[:,k] = gap
            lead_v = speed[batch,index]
            if preference is not None:
                # 指名对象可提前要求减速，但不能覆盖更近的约束对象。
                preferred = idm_acceleration(v,target,direct[:,preference],speed[:,preference],
                                             params,p["idm_exponent"])
        if stop is not None:
            distance = stop[rows]-station-front
            target = np.minimum(target,np.sqrt(2.*b*np.maximum(distance,0.)))
            mask = distance < gaps[:,k]
            lead_ids[mask,k] = -2
            gaps[mask,k] = distance[mask]
            lead_v[mask] = 0.
        targets[:,k] = target
        acceleration = idm_acceleration(v,target,gaps[:,k],lead_v,params,p["idm_exponent"])
        if preference is not None:
            acceleration = np.minimum(acceleration,preferred)
        acceleration = np.clip(acceleration,m["acceleration_min_mps2"],m["acceleration_max_mps2"])
        # 路径起点的切向已绑定上一实际转角。重规划时首段稍前视，避免每次
        # 重新衔接都重复引入半个控制周期的滞后。后续段仍用中点积分前馈。
        preview = p["lqr_first_preview_ratio"] if k == 0 else .5
        delta_ff = _at(paths,rows,station+preview*v*dt,spacing)[:,4]
        a, delta = lqr_control(state, ref, delta_ff, acceleration, target_v, gains)
        actual = limited_controls(v,previous,a,delta,m,dt,wheelbase,rear)
        controls[:,k] = previous = actual
        next_state = propagate_batch(state,actual,wheelbase,rear,dt,m["physics_substeps"])
        states[:,k+1] = next_state
        target_v = np.maximum(0.,v+acceleration*dt)
        station += .5*dt*(v+next_state[:,3])
    return states, controls, targets, gaps, lead_ids


def trajectory_key(plan):
    """只合并实际控制和状态序列都完全相同的样本。"""
    return plan.controls.tobytes(), plan.states.tobytes()


def _branch_stop(scene, config, lane_id, road):
    """仅该纵向链在分叉前必须换道时，于真实链尾预留停车余量。"""
    nav = scene.diagnostics.get("nuplan_navigation", {})
    chain = nav.get("lane_continuations", {}).get(lane_id)
    if not chain:
        return None
    if "branch_chain_ends" in nav:
        if nav["branch_chain_ends"].get(lane_id) != chain[-1]:
            return None
    elif not (lane_id == nav.get("source_lane_id") and nav.get("pre_branch_remaining_lane_changes", 0)):
        return None
    anchor = scene.diagnostics.get("route_s") if np.array_equal(road, scene.route) else None
    start = project_polyline(scene.ego.position, road, anchor, scene.ego.heading)[0]
    return float(polyline_lengths(road)[-1] - start - config["rules"]["stop_margin_m"])


def generate(scene, predictions, config, selection, stop_s, answer=None, *, prefix=None):
    """返回独立基础候选或仅语义新增候选，所有状态均为限幅后实际控制的仿真值。"""
    p, m = config["pdm"], config["mpc"]
    ego = scene.ego
    wheelbase,rear = bicycle_geometry(ego.length,ego.wheelbase_m,ego.rear_axle_to_center_m)
    params = default_parameters(scene, config) if answer is None else answer.pdm_parameters
    step = config["local_reference"]["sample_m"]
    speed = scene.rules.get("speed_limit")
    if speed is None or not np.isfinite(speed) or speed <= 0.:
        mapped = next((l.speed_limit for l in scene.lanes if l.id == ego.lane_id), None)
        if mapped is None or not np.isfinite(mapped) or mapped <= 0.:
            mapped = default_parameters(scene, config)["speed_cap_mps"]
        scene = replace(scene, rules=dict(scene.rules, speed_limit=mapped))
    limits_at = lane_speed_limits(scene,m["maximum_speed_mps"])
    fractions = _fractions(p,answer)
    paths, rows, proposed, samples_by_lane = [], [], [], {}
    path_stops = []
    lanes = {lane.id: lane for lane in scene.lanes}
    for lane, label, offset, choice in list(path_choices(scene,config,selection,answer)):
        road, info = choice.road_center, choice.diagnostics
        source = lanes.get(info["source_lane_id"])
        target = lanes[lane]
        behavior = info.get("lateral_behavior", KEEP)
        if source is not None and source.id != lane:
            behavior = LEFT if lane == source.left else RIGHT
        if lane not in samples_by_lane:
            samples_by_lane[lane] = samples(scene,config,road,target)
        path = build_path(scene,config,samples_by_lane[lane],offset,wheelbase,rear,
                          limits_at,params["deceleration_mps2"],target.width)
        if behavior != KEEP and info["maneuver_active"]:
            reason = transition_error(scene,config,source,target,road,path,offset,lanes)
            if reason:
                if answer is None:
                    selection.reject(behavior, reason)
                continue
        paths.append(path)
        branch_stop = _branch_stop(scene, config, lane, road)
        path_stops.append(branch_stop)
        if answer is None:
            selection.directions[behavior]["branch_stop_distance_m"] = branch_stop
        for fraction in fractions:
            rows.append(len(paths)-1)
            proposed.append((info["source_lane_id"],lane,behavior,
                             dict(params,centerline=label,lateral_offset_m=float(offset),
                                  speed_fraction=float(fraction))))
    if not proposed:
        if answer is None and selection.recovery is not None:
            selection.recover()
            return generate(scene, predictions, config, selection, stop_s)
        return []
    ids, predicted = _prediction_data(predictions,m["horizon_steps"],m["step_s"])
    actors = np.stack([_actor_stations(path,predicted,step) for path in paths]) if ids else None
    stop = None
    if stop_s is not None:
        line = sample_polyline(scene.route,stop_s)
        origin = project_polyline(ego.position,scene.route,scene.diagnostics.get("route_s"),ego.heading)[0]
        stop = np.array([project_polyline(line,path[:,:2],stop_s-origin)[0] for path in paths])
    if any(value is not None for value in path_stops):
        limits = np.array([v if v is not None else np.inf for v in path_stops])
        stop = limits if stop is None else np.minimum(stop, limits)
    target_fractions = np.array([item[-1]["speed_fraction"] for item in proposed])
    states, controls, targets, gaps, leads = _rollout(
        scene,config,np.stack(paths),np.asarray(rows),target_fractions,params,(ids,actors),stop,wheelbase,rear)
    prefix = prefix or ("base" if answer is None else
                        ("reflection" if answer.source=="reflection" else "semantic"))
    source_kind = "base_pdm" if answer is None else "semantic_pdm"
    output, seen = [], {}
    for i,(source,lane,behavior,theta) in enumerate(proposed):
        metadata = dict(candidate_id=f"{prefix}_{i:02d}",
                        candidate_source="reflection_pdm" if prefix=="reflection" else source_kind,
                        lateral_behavior=behavior, source_lane_id=source, target_lane_id=lane,
                        reference_centerline=theta["centerline"], speed_fraction=theta["speed_fraction"],
                        desired_speed=float(targets[i,0]),
                        following_parameters={k:theta[k] for k in ("leading_agent","headway_s","min_gap_m")},
                        dynamics_parameters={k:theta[k] for k in
                                             ("acceleration_mps2","deceleration_mps2","speed_cap_mps")})
        result = PlanResult(scene.frame_id,scene.time,True,states[i].copy(),controls[i].copy())
        identity = trajectory_key(result)
        if identity in seen:
            original = seen[identity].diagnostics
            original.setdefault("equivalent_parameters",[]).append(theta)
            original.setdefault("equivalent_candidates",[]).append(dict(
                metadata, parameters=theta, duplicate_of=original["candidate_id"]))
            continue
        lead = [ids[j] if j>=0 else ("stop_line" if j==-2 else None) for j in leads[i]]
        result.diagnostics = dict(metadata, source=source_kind,
                           branch_stop_distance_m=path_stops[rows[i]],
                           pdm_parameters=theta, lateral_offset_m=theta["lateral_offset_m"],
                           speed_target={"values_mps":targets[i].tolist()},
                           following=dict(lead_ids=lead,initial_net_gap_m=float(gaps[i,0]) if np.isfinite(gaps[i,0]) else None,
                                          net_gap_m=[float(g) if np.isfinite(g) else None for g in gaps[i]]))
        seen[identity] = result
        output.append(result)
    return output
