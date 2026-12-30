"""NAVSIM 的 PDM-Closed 候选生成。仅产生候选，不裁决或改写规划器状态。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
from shapely.errors import GEOSException

from ..contracts import PlanResult
from ..geometry import lane_speed_limits, polyline_lengths, project_polyline, sample_polyline
from .pdm_parameters import default_parameters
from ..goals import _native_forward_evidence
from .pdm_topology import KEEP, check_transition
from .pdm_paths import build_path, path_choices, samples
from .pdm_primitives import gain_table, idm_acceleration, limited_controls, lqr_control, propagate_batch
from ..realtime_solver import bicycle_geometry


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


def motion_key(states, controls):
    # Equality is exact. The same command and rollout can contain signed zeros.
    return tuple(np.where(a == 0., 0., a).tobytes() for a in (states, controls))


def generate(scene, predictions, config, selection, stop_s, answer=None, *, road_surface=None):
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
    lanes = {l.id:l for l in scene.lanes}
    road_ends = []
    horizon = m["step_s"] * m["horizon_steps"]
    reach = min(m["maximum_speed_mps"] * horizon,
                np.linalg.norm(ego.velocity)*horizon + .5*m["acceleration_max_mps2"]*horizon**2)
    reach += np.hypot(ego.length, ego.width)/2
    for lane, label, offset, road, behavior, origin in list(path_choices(scene,config,selection,answer)):
        try:
            if lane not in samples_by_lane:
                samples_by_lane[lane] = samples(scene,config,road)
            path = build_path(scene,config,samples_by_lane[lane],offset,wheelbase,rear,
                              limits_at,params["deceleration_mps2"])
            if answer is None and behavior != KEEP:
                reason = check_transition(scene,config,road,path,lanes[origin],lanes[lane],road_surface)
                if reason:
                    selection.reject(behavior, reason)
                    continue
        except (ValueError, TypeError, ArithmeticError, IndexError, GEOSException):
            if answer is not None:
                raise
            selection.reject(behavior, "invalid_transition_geometry")
            continue
        # The preview extends the last tangent for finite LQR queries. A lane
        # without a verified continuation must end in a stop, not a new branch.
        anchor = scene.diagnostics.get("route_s") if np.array_equal(road, scene.route) else None
        start = project_polyline(ego.position, road, anchor, ego.heading)[0]
        distance = float(polyline_lengths(road)[-1]-start)
        evidence = _native_forward_evidence(scene, lane)
        if evidence and (not evidence.get("forward_valid", True) or evidence.get("rejected_connections")):
            distance = min(distance, float(evidence["verified_forward_until_m"]))
        road_ends.append(distance if distance <= reach else np.inf)
        if answer is None and distance <= reach:
            # A broad drivable polygon can include an unrelated exit beyond
            # this lane's verified tail. Check this section for every rollout.
            end = sample_polyline(road, start+distance)
            _, _, tangent = project_polyline(end, road, start+distance)
            normal = np.array([-np.sin(tangent), np.cos(tangent)])
            width = lanes[lane].width if lane in lanes else ego.width
            edge = end + np.array([-.5, .5])[:,None]*width*normal
            selection.directions[behavior].update(verified_end_m=distance, end_section=edge.tolist())
        paths.append(path)
        for fraction in fractions:
            rows.append(len(paths)-1)
            proposed.append((lane,origin,behavior,dict(params,centerline=label,lateral_offset_m=float(offset),
                                                       speed_fraction=float(fraction))))
    if not proposed:
        return []
    ids, predicted = _prediction_data(predictions,m["horizon_steps"],m["step_s"])
    actors = np.stack([_actor_stations(path,predicted,step) for path in paths]) if ids else None
    stop = None
    if stop_s is not None:
        line = sample_polyline(scene.route,stop_s)
        origin = project_polyline(ego.position,scene.route,scene.diagnostics.get("route_s"),ego.heading)[0]
        stop = np.array([project_polyline(line,path[:,:2],stop_s-origin)[0] for path in paths])
    if np.isfinite(road_ends).any():
        stop = np.asarray(road_ends) if stop is None else np.minimum(road_ends, stop)
    target_fractions = np.array([theta["speed_fraction"] for _,_,_,theta in proposed])
    states, controls, targets, gaps, leads = _rollout(
        scene,config,np.stack(paths),np.asarray(rows),target_fractions,params,(ids,actors),stop,wheelbase,rear)
    prefix = "base" if answer is None else ("reflection" if answer.source=="reflection" else "semantic")
    output, seen = [], {}
    for i,(lane,origin,behavior,theta) in enumerate(proposed):
        source = "base_pdm" if answer is None else "semantic_pdm"
        entry = dict(candidate_id=f"{prefix}_{i:02d}", candidate_source=source,
                     lateral_behavior=behavior, source_lane_id=origin, target_lane_id=lane,
                     reference_centerline=theta["centerline"], speed_fraction=theta["speed_fraction"],
                     desired_speed=float(targets[i,0]),
                     following_parameters={k:theta[k] for k in ("leading_agent","headway_s","min_gap_m")},
                     dynamics_parameters={k:theta[k] for k in ("acceleration_mps2","deceleration_mps2")})
        identity = motion_key(states[i], controls[i])
        if identity in seen:
            original = seen[identity].diagnostics
            original.setdefault("equivalent_parameters",[]).append(theta)
            original.setdefault("duplicates",[]).append(dict(entry,duplicate_of=original["candidate_id"]))
            continue
        end = road_ends[rows[i]]
        barrier = "road_end" if np.isfinite(end) and end == stop[rows[i]] else "stop_line"
        lead = [ids[j] if j>=0 else (barrier if j==-2 else None) for j in leads[i]]
        diagnostics = dict(**entry, source=source,
                           pdm_parameters=theta, lateral_offset_m=theta["lateral_offset_m"],
                           speed_target={"values_mps":targets[i].tolist(),
                                         "verified_end_m":float(end) if np.isfinite(end) else None},
                           following=dict(lead_ids=lead,initial_net_gap_m=float(gaps[i,0]) if np.isfinite(gaps[i,0]) else None,
                                          net_gap_m=[float(g) if np.isfinite(g) else None for g in gaps[i]]))
        result = PlanResult(scene.frame_id,scene.time,True,states[i].copy(),controls[i].copy(),
                            diagnostics=diagnostics)
        seen[identity] = result
        output.append(result)
    return output
