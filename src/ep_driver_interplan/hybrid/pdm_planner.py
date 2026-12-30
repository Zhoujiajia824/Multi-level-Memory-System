"""interPlan 的 PDM-Closed 候选生成。仅产生候选，不裁决或改写规划器状态。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from nine_grid.contracts import PlanResult
from .road import lane_speed_limits
from nine_grid.geometry import project_polyline, sample_polyline
from .pdm_parameters import default_parameters
from .pdm_paths import build_path, path_choices, samples, transition_length
from .pdm_topology import BasePaths, KEEP, base_paths, branch_end, transition_issue
from .pdm_primitives import gain_table, idm_acceleration, limited_controls, lqr_control, propagate_batch
from nine_grid.realtime_solver import bicycle_geometry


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


def _body_gaps(ego, poses, tracks):
    """同一车体轴上的纵向、左侧和右侧投影净距，正值表示分离。"""
    x, y, heading, _, length, width = np.moveaxis(tracks, -1, 0)
    dx, dy = x-poses[..., 0], y-poses[..., 1]
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    along = c*dx+s*dy
    across = c*dy-s*dx
    angle = heading-poses[..., 2]
    a, b = np.abs(np.cos(angle)), np.abs(np.sin(angle))
    # tracks保存半长、半宽，半长为零表示圆形行人。
    half_l = ego.length/2.+np.where(length>0., a*length+b*width, width)
    half_w = ego.width/2.+np.where(length>0., b*length+a*width, width)
    return np.abs(along)-half_l, across-half_w, -across-half_w


def _separated_alongside(ego, states, tracks, clearance, paths, rows, station, actor_s, step):
    """仅排除实际并排、周车预测不切入且自车候选路径也不会转向对方的对象。"""
    longitudinal, left, right = _body_gaps(ego, states, tracks)
    on_left = np.all(left > clearance, axis=0)
    separated = (longitudinal[0] < 0.) & (on_left | np.all(right > clearance, axis=0))
    if np.any(separated):
        # 在当前并排路段检查候选车身航向，覆盖双方外接圆半径之和。
        arc = np.arange(paths.shape[1])*step
        reach = np.hypot(ego.length, ego.width)/2.+np.hypot(tracks[0,:,4], tracks[0,:,5])+clearance
        i, j = np.nonzero(separated[:,None] & (arc >= station[:,None]) & (arc <= (actor_s+reach)[:,None]))
        poses = paths[rows[i], j][:, [0, 1, 3]]
        longitudinal, left, right = _body_gaps(ego, poses, tracks[0,i])
        conflict = (longitudinal <= clearance) & (np.where(on_left[i], left, right) <= clearance)
        separated[i[conflict]] = False
    return separated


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
    ids, projected, predicted = actor_data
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
        target = np.minimum(target, scene.rules.get('desired_speed', np.inf))
        clock = scene.diagnostics.get('borrow_timing')
        if clock is not None:
            target = np.minimum(target, clock['upper_v'][k+1])
        lead_v = np.zeros(size)
        if ids:
            along, lateral, half_l, half_w, speed = projected[rows,k].transpose(2,0,1)
            overlap = (np.abs(lateral-d[:,None]) <= half_w+width[:,None]+clearance)
            ahead = overlap & (along>station[:,None])
            direct = np.where(ahead, along-half_l-(station+front)[:,None], np.inf)
            # 弯道两次独立投影的法向不同，负净距可能来自实际并排的对象。
            # 每个控制步重新检验，保留前方车距、预测切入及碰撞评价所用的全部对象。
            trial, actor = np.nonzero(direct < 0.)
            if len(trial):
                side = _separated_alongside(ego, state[trial], predicted[k:, actor], clearance,
                                            paths, rows[trial], station[trial], along[trial, actor], spacing)
                direct[trial[side], actor[side]] = np.inf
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


def generate(scene, predictions, config, selection, stop_s, answer=None):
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
    lanes = {l.id:l for l in scene.lanes}
    if answer is None and not isinstance(selection, BasePaths):
        from .local_reference import LocalReferenceManager
        selection = base_paths(scene, config, LocalReferenceManager(config).export_state())
    behaviors, ends = [], []
    paths, rows, proposed, samples_by_lane = [], [], [], {}
    for lane, label, offset, road, behavior in path_choices(scene,config,selection,answer):
        if lane not in samples_by_lane:
            samples_by_lane[lane] = samples(scene,config,road)
        budget = scene.diagnostics.get('navigation_budget', {})
        transition = (budget.get('blend_m') if budget.get('reachable')
                      and budget.get('target_lane_id') == lane else None)
        center_sample = samples_by_lane[lane]
        changing = behavior is not None and behavior != KEEP
        # Only a full crossing changes the existing within-lane blending scale.
        # The landing position always comes from the selected map centerline.
        width = lanes[lane].width if changing else 3.5
        path = build_path(scene,config,center_sample,offset,wheelbase,rear,limits_at,
                          params["deceleration_mps2"],transition,width=width)
        if changing:
            xy, chi = center_sample
            normal = [-np.sin(chi[0]), np.cos(chi[0])]
            length = transition_length(scene, config, (ego.position-xy[0])@normal-offset, width)
            if transition is not None:
                length = min(length, float(transition))
            reason = transition_issue(scene, config, selection, behavior, lanes, road, path, length)
            if reason:
                selection.unavailable[behavior] = reason
                del selection.choices[behavior]
                if lane == selection.required_lane_id:
                    selection.required_lane_id = None
                continue
        paths.append(path)
        ends.append(branch_end(scene,config,lane,road))
        for fraction in fractions:
            behaviors.append(behavior)
            rows.append(len(paths)-1)
            proposed.append((lane,dict(params,centerline=label,lateral_offset_m=float(offset),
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
    if any(end is not None for end in ends):
        stops = np.array([np.inf if end is None else end for end in ends])
        stop = stops if stop is None else np.minimum(stop, stops)
    target_fractions = np.array([theta["speed_fraction"] for _,theta in proposed])
    states, controls, targets, gaps, leads = _rollout(
        scene,config,np.stack(paths),np.asarray(rows),target_fractions,params,(ids,actors,predicted),stop,wheelbase,rear)
    prefix = "base" if answer is None else ("reflection" if answer.source=="reflection" else "semantic")
    output, seen = [], {}
    for i,(lane,theta) in enumerate(proposed):
        # 从同一状态出发，完全相同的控制必然得到同一轨迹。保留参数别名便于追溯。
        identity = (controls[i].tobytes(), states[i].tobytes())
        if identity in seen:
            seen[identity].diagnostics.setdefault("equivalent_parameters",[]).append(theta)
            if answer is None:
                seen[identity].diagnostics.setdefault("base_aliases", []).append(dict(
                    candidate_id=f"{prefix}_{i:02d}", target_lane_id=lane, lateral_behavior=behaviors[i],
                    pdm_parameters=theta, desired_speed=float(targets[i,0])))
            continue
        lead = [ids[j] if j>=0 else ("stop_line" if j==-2 else None) for j in leads[i]]
        diagnostics = dict(candidate_id=f"{prefix}_{i:02d}",
                           source="base_pdm" if answer is None else "semantic_pdm",
                           branch_end_m=ends[rows[i]], lateral_behavior=behaviors[i], pdm_parameters=theta,
                           target_lane_id=lane, lateral_offset_m=theta["lateral_offset_m"],
                           speed_target={"values_mps":targets[i].tolist()},
                           following=dict(lead_ids=lead,initial_net_gap_m=float(gaps[i,0]) if np.isfinite(gaps[i,0]) else None,
                                          net_gap_m=[float(g) if np.isfinite(g) else None for g in gaps[i]]))
        result = PlanResult(scene.frame_id,scene.time,True,states[i].copy(),controls[i].copy(),
                            diagnostics=diagnostics)
        seen[identity] = result
        output.append(result)
    return output
