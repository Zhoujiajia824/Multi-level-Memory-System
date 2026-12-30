"""同帧轨迹质量评分。只使用预测计算指标，不干预控制执行。"""
from __future__ import annotations
import numpy as np
from shapely import prepare
from .contracts import QualityReport
from .geometry import lane_speed_limits, actor_shape, project_polyline, signed_body_distance,rectangle_corners
from .realtime_solver import bicycle_geometry


def _route_projection(scene,states):
    """逐状态连续投影；每步窗口按实际位移展开，防止环道重复路段跳段。"""
    previous=scene.diagnostics.get('route_s')
    values=[]
    for index,state in enumerate(states):
        travel=0. if index==0 else np.linalg.norm(state[:2]-states[index-1,:2])
        value=project_polyline(state[:2],scene.route,previous_s=previous,heading=state[2],window=max(10.,3*travel+5))
        previous=value[0]
        values.append(value)
    return np.asarray(values).T


def _progress(scene,states):
    s,_,_=_route_projection(scene,states)
    return float(max(0.,s[-1]-s[0]))


def _collision_checker(ego,predictions):
    """仅在一次审计内复用同一预测时刻的朝向/实体；不跨原帧缓存。"""
    times=predictions.times
    headings={key:np.unwrap(trajectory[:,2]) for key,trajectory in predictions.trajectories.items()}
    cache={key:{} for key in predictions.trajectories}
    def intersects(position,heading,ego_shape,identity,t):
        if t>times[-1]+1e-7:raise ValueError('预测时域不足')
        actor=predictions.actors[identity]
        if t not in cache[identity]:
            trajectory=predictions.trajectories[identity]
            p=np.array([np.interp(t,times,trajectory[:,j]) for j in (0,1)])
            yaw=np.interp(t,times,headings[identity])
            shape=None if ego.kind=='pedestrian' or actor.kind=='pedestrian' else actor_shape(actor,p,yaw)
            cache[identity][t]=(p,yaw,shape)
        p,yaw,shape=cache[identity][t]
        if shape is None:return signed_body_distance(ego,actor,position,heading,p,yaw)<=0.
        return ego_shape.intersects(shape)
    return intersects


def evaluate(scene, plan, baseline, predictions, config=None):
    cfg = (config or {}).get('quality', {})
    rule_config=(config or {}).get('rules',{})
    tolerance=(config or {}).get('mpc',{}).get('body_constraint_tolerance_m',.001)
    metrics, reasons = {}, []
    wheelbase,rear=bicycle_geometry(scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
    axle_ratio=rear/wheelbase
    def invalid(reason):
        return QualityReport(scene.frame_id,False,None,{},False,False,[reason],time=scene.time)
    if not plan.valid:
        return invalid('当前规划无有效解')
    if not baseline.valid:
        return invalid('缺少有效的基础规划进度参照')
    for item in (plan,baseline,predictions):
        if item.frame_id!=scene.frame_id or item.version!=scene.version or not np.isclose(item.time,scene.time,rtol=0,atol=1e-8):
            return invalid('评分输入的原帧、时间或版本不一致')
    for item in (plan,baseline):
        states_check=np.asarray(item.states);controls_check=np.asarray(item.controls)
        if (states_check.ndim!=2 or states_check.shape[1]!=4 or len(states_check)<3
                or controls_check.shape!=(len(states_check)-1,2)
                or not np.isfinite(states_check).all() or not np.isfinite(controls_check).all()):
            return invalid('规划状态或控制维度错误、数值非有限')
    if len(plan.states)!=len(baseline.states):
        return invalid('候选与参照的评分时域不一致')
    expected={actor.id for actor in scene.actors if actor.visible}
    if set(predictions.trajectories)!=expected or set(predictions.actors)!=expected:
        return invalid('本次明确规划范围与预测集合不一致')
    prediction_times=np.asarray(predictions.times)
    if prediction_times.ndim!=1 or len(prediction_times)<2 or not np.isfinite(prediction_times).all() or abs(prediction_times[0])>1e-8 or np.any(np.diff(prediction_times)<=0):
        return invalid('预测时刻序列无效')
    for trajectory in predictions.trajectories.values():
        values=np.asarray(trajectory)
        if values.shape!=(len(prediction_times),4) or not np.isfinite(values).all():
            return invalid('对象预测维度错误或数值非有限')
    states = plan.states
    dt = (config or {}).get('mpc', {}).get('step_s', .1)
    times = np.arange(len(states))*dt
    collision, onroad, direction_ok, rule_ok, ttc_ok = False, True, True, True, True
    required_horizon = times[-1]+max(cfg.get('ttc_offsets_s',[0,.3,.6,.9]))
    if predictions.trajectories and predictions.times[-1]+1e-7 < required_horizon:
        return QualityReport(scene.frame_id,False,None,{},False,False,['TTC 所需预测尾段缺失'],time=scene.time)
    for identity,diagnostic in predictions.diagnostics.items():
        if isinstance(diagnostic,dict) and diagnostic.get('valid') is False:
            reasons.append(f'对象 {identity} 的地图运动预测无效')
    accepted_road=None if scene.drivable is None else scene.drivable.buffer(tolerance)
    if accepted_road is not None:prepare(accepted_road)
    intersects=_collision_checker(scene.ego,predictions)
    ego_headings=np.unwrap(states[:,2])
    # 轨迹的实体审计采用 0.02s 插值采样，单独记录，不充当执行否决器。
    for t in np.arange(0,times[-1]+.001,.02):
        p = np.array([np.interp(t,times,states[:,j]) for j in (0,1)])
        h = np.interp(t,times,ego_headings)
        shape = actor_shape(scene.ego,p,h)
        if scene.drivable is None:
            reasons.append('缺少可行驶区域')
            break
        onroad &= bool(accepted_road.covers(shape))
        for actor_id in predictions.trajectories:
            if intersects(p,h,shape,actor_id,t):
                collision=True
    route_s,_,route_h = _route_projection(scene,states)
    angle=(states[:,2]-route_h+np.pi)%(2*np.pi)-np.pi
    direction_ok=bool(np.all((states[:,3] < rule_config.get('wrong_way_min_speed_mps',.5)) | (abs(angle)<=rule_config.get('wrong_way_heading_limit_rad',np.pi/2))))
    rules={**scene.rules,**plan.diagnostics.get('rules',{})}
    for key in ('stop_s','must_wait','wait_reason'):
        if key in plan.diagnostics:
            rules[key]=plan.diagnostics[key]
    stop_s=rules.get('stop_s')
    if stop_s is not None and rules.get('must_wait',False):
        front_positions=[project_polyline(corner,scene.route,previous_s=station,
                         heading=state[2],window=max(10.,scene.ego.length*2))[0]
                         for station,state in zip(route_s,states)
                         for corner in rectangle_corners(state[:2],state[2],scene.ego.length,scene.ego.width)]
        rule_ok=bool(max(front_positions)<=stop_s+tolerance)
    limits=lane_speed_limits(scene, (config or {}).get('mpc',{}).get('maximum_speed_mps',33.3333))(states[:,:2])
    rule_ok &= bool(np.all(states[:,3]<=limits+(config or {}).get('mpc',{}).get('speed_numerical_tolerance_mps',1e-4)))
    # TTC 对每个候选状态短时直推，区别于沿候选曲线相交检查。
    if predictions.times[-1]+1e-7>=required_horizon:
        for k,t in enumerate(times):
            if states[k,3] < cfg.get('stopped_speed_mps',.005):
                continue
            steering=plan.controls[min(k,len(plan.controls)-1),1]
            chi=states[k,2]+np.arctan(axle_ratio*np.tan(steering))
            for tau in cfg.get('ttc_offsets_s',[0,.3,.6,.9]):
                p=states[k,:2]+tau*states[k,3]*np.array([np.cos(chi),np.sin(chi)])
                ego=actor_shape(scene.ego,p,states[k,2])
                for actor_id in predictions.trajectories:
                    if intersects(p,states[k,2],ego,actor_id,t+tau):
                        ttc_ok=False
    steering=np.r_[plan.controls[:,1],plan.controls[-1,1]] if len(plan.controls)==len(states)-1 else np.zeros(len(states))
    beta=np.arctan(axle_ratio*np.tan(steering))
    velocity=states[:,3,None]*np.column_stack([np.cos(states[:,2]+beta),np.sin(states[:,2]+beta)])
    acceleration=np.gradient(velocity,dt,axis=0)
    acc=acceleration[:,0]*np.cos(states[:,2])+acceleration[:,1]*np.sin(states[:,2])
    yaw_rate=np.gradient(np.unwrap(states[:,2]),dt)
    lateral=-acceleration[:,0]*np.sin(states[:,2])+acceleration[:,1]*np.cos(states[:,2])
    jerk_long=np.gradient(acc,dt)
    jerk_mag=np.gradient(np.hypot(acc,lateral),dt)
    yaw_acc=np.gradient(yaw_rate,dt)
    c=cfg.get('comfort',{})
    comfort=bool(np.min(acc)>=c.get('long_accel_min_mps2',-4.05) and np.max(acc)<=c.get('long_accel_max_mps2',2.4)
        and np.max(abs(lateral))<=c.get('lateral_accel_abs_max_mps2',4.89)
        and np.max(abs(jerk_long))<=c.get('long_jerk_abs_max_mps3',4.13)
        and np.max(abs(jerk_mag))<=c.get('jerk_magnitude_derivative_abs_max_mps3',8.37)
        and np.max(abs(yaw_rate))<=c.get('yaw_rate_abs_max_radps',.95)
        and np.max(abs(yaw_acc))<=c.get('yaw_accel_abs_max_radps2',1.93))
    progress=float(max(0.,route_s[-1]-route_s[0]))
    # 参照仅提供同一时域的进度基准。与感知对象的重叠单独留证，不否决候选评分。
    reference=_progress(scene,baseline.states)
    reference_collisions=set()
    if predictions.trajectories:
        baseline_headings=np.unwrap(baseline.states[:,2])
        for t in np.arange(0,times[-1]+.001,.02):
            xy=np.array([np.interp(t,times,baseline.states[:,j]) for j in (0,1)])
            yaw=float(np.interp(t,times,baseline_headings))
            body=actor_shape(scene.ego,xy,yaw)
            for identity in predictions.trajectories:
                if intersects(xy,yaw,body,identity,t):
                    reference_collisions.add(identity)
    if rules.get('must_wait',False) and rules.get('wait_reason') and rule_ok:
        progress_score=1.
    else:
        progress_score=float(np.clip(progress/max(reference,cfg.get('progress_floor_m',.1)),0,1))
    gates={'collision_free':not collision,'on_road':onroad,'correct_direction':direction_ok,'rules':rule_ok}
    metrics.update(gates=gates,progress_m=progress,reference_progress_m=reference,progress=progress_score,ttc=float(ttc_ok),comfort=float(comfort),
        planning_scope=plan.diagnostics.get('planning_object_selection',scene.diagnostics.get('planning_scope')),
        perception_scope=scene.diagnostics.get('perception_scope'), evaluated_actor_ids=sorted(expected),
        reference_perception_collision_ids=sorted(reference_collisions),
        evaluation_scope='按全部当前感知预测对象计算质量指标，独立记录MPC优化对象')
    valid=not reasons
    weights=cfg.get('weights',dict(progress=5,ttc=5,comfort=2))
    score=(float(all(gates.values()))*sum(weights[k]*metrics[k] for k in weights)/sum(weights.values())) if valid else None
    return QualityReport(scene.frame_id,valid,score,metrics,not ttc_ok,collision,list(dict.fromkeys(reasons)),time=scene.time)


def admissible(answer,plan,quality,threshold=.7):
    """仅用于筛选可入库的经验，不改变本帧控制或反思结果。"""
    return bool(answer is not None and answer.frame_id==plan.frame_id==quality.frame_id
        and answer.version==plan.version==quality.version and quality.time is not None
        and np.isclose(answer.time,plan.time,rtol=0,atol=1e-8) and np.isclose(answer.time,quality.time,rtol=0,atol=1e-8)
        and plan.valid
        and quality.valid and quality.score is not None and np.isfinite(quality.score)
        and quality.score>=threshold and not quality.collision and not quality.precollision)


def reflection_reasons(quality,invalid_answer=False,threshold=.7):
    if not quality.valid or quality.score is None or not np.isfinite(quality.score) or quality.score>=threshold:
        return []
    reasons=['有效候选质量低于阈值']
    for key in ('progress','ttc','comfort'):
        if quality.metrics.get(key,1)<1:
            reasons.append(f'{key}={quality.metrics[key]:.4g}')
    reasons.extend('gate:'+name for name,ok in quality.metrics.get('gates',{}).items() if not ok)
    return reasons


def eligible_for_reflection(plan, quality, threshold):
    return bool(plan.frame_id==quality.frame_id and plan.valid and
                reflection_reasons(quality,threshold=threshold))


def accept_revision(plan, quality, original):
    """同帧非退化判据，独立于经验入库的分数门槛。"""
    return bool(plan.frame_id==quality.frame_id==original.frame_id and plan.valid and
                quality.valid and quality.score is not None and np.isfinite(quality.score) and
                original.valid and original.score is not None and np.isfinite(original.score) and
                quality.score>=original.score)
