"""参考走廊跟踪MPC；NAVSIM可显式采用不替换候选的规划后诊断策略。"""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, replace
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry import LineString
from .contracts import Actor, PlanResult
from .planning_objects import planning_view, road_rule_observations
from .local_reference import LocalReferenceManager, LocalReferenceResult
from .goals import GoalManager, goal_seed_path, first_arrival_residual
from .lane_potential import LanePotentialGeometry
from .potential_domain import build_lane_potential_domain,build_lane_execution_domain
from .following_channel import candidate_following_leads
from .borrowing_timing import maneuver_timing
from .interplan_contract_status import registered_contract_status
from .navigation_connections import confirmed_navigation_connections
from .realtime_solver import Dynamics, QuadraticSolver, rectangle_gap, circle_gap, bicycle_geometry
from .stop_control import brake_acceleration_limit, jerk_limited_speed_transition
from .geometry import (clean_polyline, ego_to_world, world_to_ego,
                       rectangle_corners, polyline_lengths, project_polyline, sample_polyline, wrap_angle)


def _registered_source_status(scene,config):
    formal=config.get('interplan',{})
    strict=(formal.get('require_execution_model') is True
        and formal.get('temporary_oncoming_borrowing',{}).get('enabled') is True
        or 'interplan_borrowing_observed_state' in scene.diagnostics)
    return registered_contract_status(scene,
        contract=scene.diagnostics.get('interplan_borrowing'),require_source_bound=bool(strict))


def _borrowing_attempt_candidate(value,origin,angle,source=None):
    """Freeze an optimizer candidate, separately from the later brake wrapper."""
    if value is None:return None
    states=np.asarray(value['states'],float).copy()
    states[:,:2]=ego_to_world(states[:,:2],origin,angle);states[:,2]+=angle
    return dict(source=source,candidate_source=value.get('candidate_source'),
        initialization_source=value.get('initialization_source'),
        states_world=states.tolist(),controls=np.asarray(value['controls'],float).tolist(),
        constraint_minima=deepcopy(value['minima']),valid=bool(value['valid']),
        safety_feasible=bool(value['safety_feasible']),
        maneuver_feasible=bool(value['maneuver_feasible']),is_brake=bool(value['is_brake']),
        objective=float(value['objective']))


def propagate(state, control, length=5., dt=.1, substeps=5,
              wheelbase_m=None,rear_axle_to_center_m=None):
    """几何中心自行车模型显式Euler；未提供轴距时保持highway原公式。"""
    state=np.asarray(state,float).copy();a,delta=np.asarray(control,float)
    wheelbase,rear=bicycle_geometry(length,wheelbase_m,rear_axle_to_center_m)
    beta=np.arctan(rear/wheelbase*np.tan(delta));step=dt/substeps
    for _ in range(substeps):
        x,y,psi,v=state
        state=np.array([x+v*np.cos(psi+beta)*step,y+v*np.sin(psi+beta)*step,
                        psi+v/rear*np.sin(beta)*step,v+a*step])
    return state


def body_vertices(states,length,width):
    states=np.asarray(states)
    offsets=np.array([[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2]])
    c,s=np.cos(states[:,2]),np.sin(states[:,2])
    rotated=np.stack((offsets[None,:,0]*c[:,None]-offsets[None,:,1]*s[:,None],
                      offsets[None,:,0]*s[:,None]+offsets[None,:,1]*c[:,None]),axis=-1)
    return states[:,:2,None].transpose(0,2,1)+rotated


def _path_projection(points,reference):
    """折线精确最近点及活动线段；夹在端点时弧长导数为零。"""
    segments=np.diff(reference,axis=0);lengths=np.linalg.norm(segments,axis=1)
    fractions=np.einsum('nsi,si->ns',np.asarray(points)[:,None]-reference[:-1],segments)/lengths**2
    clipped=np.clip(fractions,0.,1.)
    residual=np.asarray(points)[:,None]-reference[:-1]-clipped[:,:,None]*segments
    chosen=np.argmin(np.sum(residual**2,axis=2),axis=1);row=np.arange(len(points))
    tangent=segments[chosen]/lengths[chosen,None]
    arc=np.r_[0.,np.cumsum(lengths)]
    s=arc[chosen]+clipped[row,chosen]*lengths[chosen]
    interior=(fractions[row,chosen]>0.)&(fractions[row,chosen]<1.)
    # 内部共线采样点没有真实折角；选中段的端点不代表参考路径已截断。
    if len(segments)>1:
        units=segments/lengths[:,None]
        aligned=np.sum(units[:-1]*units[1:],axis=1)>1.-1e-12
        before=np.r_[False,aligned][chosen];after=np.r_[aligned,False][chosen]
        interior|=((fractions[row,chosen]==0.)&before)|((fractions[row,chosen]==1.)&after)
    return s,residual[row,chosen],tangent,interior


def _interpolate_with_slope(s,arc,values):
    """数值和导数使用同一分段线性插值，不能以插值后的中心差分代替。"""
    indices=np.clip(np.searchsorted(arc,s,side='right')-1,0,len(arc)-2)
    slopes=np.diff(values)/np.diff(arc)
    derivative=np.where((s>arc[0])&(s<arc[-1]),slopes[indices],0.)
    return np.interp(s,arc,values),derivative


def _stop_speed_with_slope(s,stop_local,length,braking):
    """停车参考的饱和值与同分支导数；零点采用已截断侧导数。"""
    speed=np.sqrt(np.maximum(0.,2*braking*(stop_local-s-length/2)))
    derivative=np.divide(-braking,speed,out=np.zeros_like(speed),where=speed>0.)
    return speed,derivative


def _following_speed_with_slope(net_gap, lead_speed, minimum_gap, headway, braking):
    """净车距的时距速度包络；同速平衡车距为minimum_gap+headway*v。"""
    gap=np.asarray(net_gap,float)-minimum_gap
    linear=np.maximum(0.,gap/headway)
    stopping=np.sqrt(np.maximum(0.,np.asarray(lead_speed,float)**2+2*braking*gap))
    use_linear=linear<=stopping
    desired=np.minimum(linear,stopping)
    # 对自车沿参考弧长s求导：净车距随s增加而缩短。
    derivative=np.where(use_linear,np.where(linear>0.,-1/headway,0.),
        np.divide(-braking,stopping,out=np.zeros_like(stopping),where=stopping>1e-6))
    return desired,np.where(np.isfinite(gap),derivative,0.)


def _project_executable_controls(controls,speed,dt,min_a,max_a,max_delta):
    """只投影执行必需的控制箱和非负速度，不混入舒适度或地图约束。"""
    result=np.asarray(controls,float).copy()
    if result.ndim!=2 or result.shape[1]!=2 or not np.isfinite(result).all():
        raise ValueError('MPC控制初值必须是有限的(N,2)数组')
    for index in range(len(result)):
        lower=max(min_a,-max(0.,speed)/dt)
        result[index,0]=np.clip(result[index,0],lower,max_a)
        result[index,1]=np.clip(result[index,1],-max_delta,max_delta)
        speed=max(0.,speed+result[index,0]*dt)
    return result


def _project_navsim_execution_controls(controls,speed,dt,min_a,max_a,max_delta,
                                      previous_control,max_jerk,max_rate,max_lat,wheelbase,rear):
    """Project control intent into reachable actuator bounds, never road/collision audits.

    Lateral acceleration uses the same centre bicycle equation as Dynamics,
    at both ends of each constant-acceleration segment. An already infeasible
    observed state cannot be repaired instantaneously: record the reachable
    recovery rather than silently jumping steering or acceleration.
    """
    result=np.asarray(controls,float).copy();last=np.asarray(previous_control,float).copy()
    if (result.ndim!=2 or result.shape[1]!=2 or not np.isfinite(result).all()
            or last.shape!=(2,) or not np.isfinite(last).all()):
        raise ValueError('NAVSIM执行控制及前次控制必须有限')
    ratio=rear/wheelbase;recovery=[]
    def lateral_steering_limit(peak_speed):
        if peak_speed<=1e-10:return max_delta
        sine=min(1.,max_lat*rear/peak_speed**2)
        return min(max_delta,float(np.arctan(np.tan(np.arcsin(sine))/ratio)))
    for index,wanted in enumerate(result.copy()):
        release=brake_acceleration_limit(max(0.,speed),dt,max_jerk)
        physical_lower=max(min_a,-release)
        low_a=max(physical_lower,last[0]-max_jerk*dt)
        high_a=min(max_a,last[0]+max_jerk*dt)
        issues=[]
        if low_a>high_a+1e-10:
            acceleration=float(np.clip(last[0],physical_lower,max_a))
            issues.append('observed_acceleration_outside_nonreverse_jerk_release_envelope')
            low_a=high_a=acceleration
        else:
            acceleration=float(np.clip(wanted[0],low_a,max(low_a,high_a)))
        low_d=max(-max_delta,last[1]-max_rate*dt)
        high_d=min(max_delta,last[1]+max_rate*dt)
        if low_d>high_d+1e-10:
            low_d=high_d=float(np.clip(last[1],-max_delta,max_delta))
            issues.append('observed_steering_outside_box_rate_reachability')
        straightest=float(np.clip(0.,low_d,high_d))
        peak=max(speed,speed+acceleration*dt)
        limit=lateral_steering_limit(peak)
        if max(low_d,-limit)>min(high_d,limit)+1e-10:
            # Positive acceleration must not create an avoidable lateral-limit
            # conflict. Initial speed, however, is a fixed observation.
            curvature=abs(np.sin(np.arctan(ratio*np.tan(straightest))))/rear
            reachable_speed=np.sqrt(max_lat/curvature) if curvature>1e-14 else np.inf
            acceleration=float(np.clip(min(acceleration,(reachable_speed-speed)/dt),low_a,high_a))
            peak=max(speed,speed+acceleration*dt);limit=lateral_steering_limit(peak)
        low_lat=max(low_d,-limit);high_lat=min(high_d,limit)
        if low_lat>high_lat+1e-10:
            steering=straightest
            issues.append('observed_speed_steering_requires_rate_limited_lateral_recovery')
        else:
            steering=float(np.clip(wanted[1],low_lat,max(low_lat,high_lat)))
        result[index]=[acceleration,steering]
        if issues:
            beta=np.arctan(ratio*np.tan(steering))
            recovery.append({'step':index,'reasons':issues,'source_speed_mps':float(speed),
                'previous_control':last.tolist(),'selected_control':result[index].tolist(),
                'jerk_mps3':float((acceleration-last[0])/dt),
                'steering_rate_radps':float((steering-last[1])/dt),
                'lateral_acceleration_peak_mps2':float(peak**2/rear*abs(np.sin(beta)))})
        speed=max(0.,speed+acceleration*dt);last=result[index].copy()
    return result,{'policy':'reachable_control_projection_v1','recovery_steps':recovery,
        'recovery_required':bool(recovery),'road_collision_rule_audits_used':False}


def _navsim_speed_recovery_envelope(n,speed,dt,speed_limit,min_a,max_a,max_delta,
                                    previous_control,max_jerk,max_rate,max_lat,wheelbase,rear):
    """Earliest reachable legal speed, without pretending the observation is legal.

    This changes only the hard QP bound during unavoidable initial overspeed.
    The actual speed-limit residual, objective and safety diagnostics stay true.
    """
    requested=np.tile([min_a,0.],(n,1))
    braking,projection=_project_navsim_execution_controls(requested,speed,dt,min_a,max_a,
        max_delta,previous_control,max_jerk,max_rate,max_lat,wheelbase,rear)
    minimum_speed=np.maximum(0.,speed+np.cumsum(braking[:,0])*dt)
    upper=np.maximum(speed_limit,minimum_speed)
    return upper,{'policy':'earliest_jerk_limited_speed_recovery_v1',
        'initial_speed_mps':float(speed),'true_speed_limit_mps':float(speed_limit),
        'hard_upper_speed_mps':upper.tolist(),'minimum_reachable_speed_mps':minimum_speed.tolist(),
        'braking_controls':braking.tolist(),'initial_overspeed_mps':max(0.,float(speed-speed_limit)),
        'first_legal_step':next((i+1 for i,v in enumerate(minimum_speed) if v<=speed_limit+1e-8),None),
        'actuator_recovery_required':projection['recovery_required'],
        'true_limit_diagnostics_and_cost_unchanged':True,'road_collision_constraints_unchanged':True}


def _validate_prediction_input(scene, predictions, horizon):
    """拒绝错帧、漏对象和不足时域；不得把接口错误当作空交通或静止尾段。"""
    if (predictions.frame_id != scene.frame_id or predictions.version != scene.version
            or predictions.coordinates != 'world_xy_m' or scene.coordinates != 'world_xy_m'
            or not np.isclose(predictions.time, scene.time, rtol=0., atol=1e-8)):
        raise ValueError('规划预测输入的原帧、时间、版本或世界坐标不一致')
    visible = [actor for actor in scene.actors if actor.visible]
    expected = {actor.id for actor in visible}
    if len(expected) != len(visible) or set(predictions.actors) != expected or set(predictions.trajectories) != expected:
        raise ValueError('规划预测对象集合必须完整对应当前可见对象，不能遗漏或引入不可见对象')
    times = np.asarray(predictions.times, float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or abs(times[0]) > 1e-8 or np.any(np.diff(times) <= 0)):
        raise ValueError('规划预测时刻必须从零开始、严格递增且数值有限')
    if expected and times[-1] < horizon-1e-8:
        raise ValueError('对象预测未覆盖MPC完整时域，不允许静默重复末端位置')
    for actor in visible:
        predicted = predictions.actors[actor.id]
        if (predicted.id != actor.id or not predicted.visible or predicted.kind != actor.kind
                or predicted.length != actor.length or predicted.width != actor.width
                or predicted.radius != actor.radius
                or not np.allclose(predicted.position, actor.position, rtol=0., atol=1e-8)
                or not np.allclose(predicted.velocity, actor.velocity, rtol=0., atol=1e-8)
                or abs(float(wrap_angle(predicted.heading-actor.heading))) > 1e-8):
            raise ValueError(f'对象 {actor.id} 的预测实体描述与当前观测不一致')
        trajectory = np.asarray(predictions.trajectories[actor.id], float)
        if (trajectory.shape != (len(times), 4) or not np.isfinite(trajectory).all()
                or np.any(trajectory[:, 3] < -1e-8)):
            raise ValueError(f'对象 {actor.id} 的预测维度或运动数值非法')


def _brake_controls(initial,previous_control,brake_reference,brake_arc,brake_tangents,brake_curvature,*,
        n,dt,length,wheelbase,rear,axle_ratio,min_a,max_a,max_delta,max_jerk,max_rate,substeps,
        deceleration,follow_lane,constant_service=False,execution_projection=None):
    trajectory=[];state=initial.copy();last=previous_control.copy();release_conflicts=[]
    for step_index in range(n):
        s,offset,_=project_polyline(state[:2],brake_reference,heading=state[2])
        # 弯中制动仍需曲率前馈和质心侧偏补偿；仅反馈航向误差会
        # 在已对齐切向时把转角拉回零，使制动轨迹驶向弯道外缘。
        kappa=float(np.interp(s,brake_arc,brake_curvature))
        feed=np.arctan(wheelbase*kappa/np.sqrt(max(.01,1-(rear*kappa)**2)))
        target_heading=float(np.interp(s,brake_arc,brake_tangents))-np.arctan(axle_ratio*np.tan(feed))
        desired_steer=(feed+1.2*float(wrap_angle(target_heading-state[2]))-.3*np.arctan(offset/max(state[3],2.))) if follow_lane else 0.
        acceleration=(-min(deceleration,-min_a) if constant_service
            else -min(deceleration,1.8*max(0.,state[3])))
        release_limit=brake_acceleration_limit(max(0.,state[3]),dt,max_jerk)
        lower=max(min_a,last[0]-max_jerk*dt,-release_limit)
        upper=min(max_a,last[0]+max_jerk*dt)
        conflict=lower>upper+1e-10
        # 从可行初态提前释放制动，不等到v/dt末步截断才破坏jerk。
        # 已无共同可行区间时优先非倒退和控制箱，明确记录初态冲突。
        if conflict:
            selected_acceleration=float(np.clip(upper,max(min_a,-release_limit),max_a))
            release_conflicts.append({'step':step_index,'speed_mps':float(state[3]),
                'previous_acceleration_mps2':float(last[0]),'release_lower_mps2':-release_limit,
                'jerk_upper_mps2':float(last[0]+max_jerk*dt),
                'selected_acceleration_mps2':selected_acceleration,
                'reason':'当前速度与前次加速度不能同时满足未来非倒退和jerk释放包络'})
        else:
            selected_acceleration=float(np.clip(acceleration,lower,max(lower,upper)))
        command=np.array([selected_acceleration,
            np.clip(desired_steer,last[1]-max_rate*dt,last[1]+max_rate*dt)])
        command=np.clip(command,[min_a,-max_delta],[max_a,max_delta])
        trajectory.append(command);state=propagate(state,command,length,dt,substeps,wheelbase,rear);last=command
    commands=np.asarray(trajectory)
    if execution_projection is not None:
        commands,execution_recovery=execution_projection(commands)
        release_conflicts.extend(execution_recovery['recovery_steps'])
    return commands,release_conflicts


@dataclass(frozen=True)
class _PreparedSourceRole:
    """Private single-call handoff; never serialized, stored, or shared."""
    owner: object
    source: object
    scene: object
    predictions: object
    selection: object
    brake_only: bool


class Planner:
    def __init__(self,config:dict):
        self.config=config
        self.p=config.get("mpc",{})
        self.n=int(self.p.get("horizon_steps",30));self.dt=float(self.p.get("step_s",.1))
        self.substeps=int(self.p.get("physics_substeps",5))
        self.previous=None
        self.previous_time=None
        self.last_diagnostics={}
        self.rule_evidence=[]
        self.references=LocalReferenceManager(config)
        self.goals=GoalManager(config)
        self.borrowing=None
        if (config.get('platform')=='interplan' and
                config.get('interplan',{}).get('temporary_oncoming_borrowing',{}).get('enabled') is True):
            from .borrowing_reference import BorrowingManager
            self.borrowing=BorrowingManager(config)
        self.previous_reference_revision=None

    def restore_reference_state(self,state):
        """后台仅恢复原帧选择前的几何意图，不共享前台求解器或控制。"""
        self.references.import_state(state['local_reference'])
        self.goals.import_state(state['goals'])
        if self.borrowing is not None and state.get('borrowing') is not None:
            self.borrowing.import_state(state['borrowing'])

    def export_reference_state(self):
        state={'local_reference':self.references.export_state(),'goals':self.goals.export_state()}
        if self.borrowing is not None:
            state['borrowing']=self.borrowing.export_state()
        return state

    def commit_borrowing(self,scene,plan):
        """Register only the final selected maneuver, after same-frame reflection."""
        if self.borrowing is not None:
            registration=self.borrowing.commit(scene,plan)
            if registration is not None:
                plan.diagnostics.setdefault('interplan_borrowing',{})['registration']=registration
            contract=plan.diagnostics.get('interplan_borrowing')
            if isinstance(contract,dict):
                witness=(self.borrowing.state or {}).get('motion_witness')
                if (isinstance(witness,dict) and witness.get('source_frame_id')==plan.frame_id
                        and abs(float(witness.get('source_time',float('inf')))-plan.time)<=1e-8):
                    contract['motion_witness']=deepcopy(witness)
                else:
                    # A braking fallback cannot publish an old selected plan
                    # as a newly admitted current motion witness.
                    contract.pop('motion_witness',None)

    def clear_semantic_guidance(self):
        """清除失效语义；interPlan公开必需导航独立接受当前观测复核。"""
        self.goals.clear()
        if self.borrowing is not None and self.borrowing.is_active:
            return
        state=self.references.state
        if self.config.get('platform')=='interplan' and (
                state.get('selected_source') in ('navigation_lane_change','navigation_speed_preparation')
                or state.get('navigation_budget') is not None):
            # A missing model answer clears that model's goal, not an ongoing
            # public task maneuver. The next solve rechecks current topology,
            # traffic and geometry before reusing any reference or controls.
            return
        self.references.reset_intent()
        self.previous=None

    def _rules(self,scene,predictions):
        """当前观测和公开道路优先级确定让行，不能用自身停车解释应该等待。"""
        stop_s=scene.rules.get("stop_s")
        ego_s=project_polyline(scene.ego.position,scene.route,scene.diagnostics.get("route_s"),scene.ego.heading)[0]
        lanes={lane.id:lane for lane in scene.lanes}
        ego_lane=lanes.get(scene.ego.lane_id)
        reason=scene.rules.get("wait_reason")
        rules=self.config.get("rules",{})
        stop_margin=float(rules.get("stop_margin_m",1.))
        self.rule_evidence=[]
        observations=road_rule_observations(scene)
        rule_actors=[] if observations is None else [Actor(
            id=row['id'],kind=row['kind'],position=np.asarray(row['position'],float),
            velocity=np.asarray(row['velocity'],float),acceleration=np.zeros(2),
            heading=row['heading'],length=row['length'],width=row['width'],lane_id=row['lane_id'])
            for row in observations['actors']]
        self.rule_observation_scope={'frame_id':scene.frame_id,'time':float(scene.time),
            'coordinates':scene.coordinates,'source':'current_visible_public_lane_observations_before_mpc_selection',
            'rule_actor_ids':[actor.id for actor in rule_actors],'rule_actor_count':len(rule_actors),
            'mpc_actor_ids':sorted(predictions.actors),'mpc_actor_count':len(predictions.actors),
            'extra_ekf_predictions':0,'public_path_range_m':55.,
            'path_selection_source':'observed_motion_public_successor_geometry'}
        if ego_lane and scene.rules.get("road_priority_available"):
            route=scene.route;route_shape=LineString(route)
            for actor in rule_actors:
                identity=actor.id
                other_lane=lanes.get(actor.lane_id)
                audit={"actor_id":identity,"source":"visible_public_lane_geometry","active":False,
                    "in_mpc_prediction_set":identity in predictions.actors,
                    "path_selection_source":"observed_motion_public_successor_geometry"}
                self.rule_evidence.append(audit)
                if not actor.visible or not other_lane:
                    audit["reason"]="对象不可见或缺少公开车道";continue
                # 已在自车同一公开路段的对象属于跟驰；不能仅凭当前朝向
                # 相似删除汇入冲突，也不能把对向车当作同向跟驰。
                if actor.lane_id in scene.route_lane_ids:
                    audit["reason"]="已在自车同一公开路段，按跟驰处理";continue
                line=other_lane.center.copy();lane=other_lane;visited={lane.id};path_ids=[lane.id]
                actor_s=project_polyline(actor.position,line,heading=actor.heading)[0]
                while polyline_lengths(line)[-1]-actor_s<55.:
                    options=[lanes[key] for key in lane.successors if key in lanes and key not in visited]
                    if not options:break
                    # 规则入口只依赖当前观测和公开几何，不继承EKF短时
                    # 后继假设；否则微小滤波变化会反复撤销/重建停车入口。
                    # EKF动态轨迹仍完整用于实体避碰；这里不另做运动预测。
                    low_speed=float(self.config.get("prediction",{}).get("low_speed_mps",.3))
                    motion=actor.heading if np.linalg.norm(actor.velocity)<low_speed else np.arctan2(actor.velocity[1],actor.velocity[0])
                    def alignment(candidate):
                        direction=candidate.center[-1]-candidate.center[0]
                        return abs(float(wrap_angle(np.arctan2(direction[1],direction[0])-motion))),candidate.id
                    lane=min(options,key=alignment)
                    visited.add(lane.id)
                    path_ids.append(lane.id)
                    line=clean_polyline(np.vstack((line,lane.center)))
                # 首次入口由完整公共通路的空间几何决定，不受短时预测
                # 刹停或更远处共同出口的最近点影响。
                width=other_lane.width
                corridor=LineString(line).buffer(width/2,cap_style="flat")
                intersection=route_shape.intersection(corridor)
                coordinates=shapely.get_coordinates(intersection)
                audit["public_lane_ids"]=path_ids
                if not len(coordinates):
                    audit["reason"]="公开通路与自车导航没有交汇";continue
                entry_s=float(np.min(project_polyline(coordinates,route)[0]))
                audit["entry_s"]=entry_s
                if entry_s>ego_s+55:
                    audit["reason"]="首次入口在自车局部规则范围之外";continue
                if entry_s<ego_s+scene.ego.length/2-.001:
                    audit["reason"]="自车已通过首次入口，不重新选择远端重合处";continue
                entry=sample_polyline(route,entry_s)
                # 只保留对象车尾至其前方55m通路。完整通路只用于固定
                # 首次入口，已经驶过的道路不会继续触发让行。
                arc=polyline_lengths(line)
                actor_s=project_polyline(actor.position,line,heading=actor.heading)[0]
                rear_s=float(np.min(project_polyline(rectangle_corners(actor.position,actor.heading,actor.length,actor.width),line)[0]))
                end_s=min(arc[-1],actor_s+55.)
                if end_s<=rear_s+1e-6:
                    audit["reason"]="对象前方公共通路不足";continue
                forward=clean_polyline(np.vstack((sample_polyline(line,rear_s),line[(arc>rear_s)&(arc<end_s)],sample_polyline(line,end_s))))
                if not LineString(forward).buffer(width/2,cap_style="flat").buffer(1e-8).covers(shapely.Point(entry)):
                    audit["reason"]="首次入口不在对象车尾及前方55m的当前通路中";continue
                priorities=[candidate.priority for candidate in scene.lanes if candidate.id in scene.route_lane_ids
                            and Polygon(candidate.polygon).buffer(1e-8).covers(shapely.Point(entry))]
                ego_priority=min(priorities,default=ego_lane.priority)
                audit.update(ego_priority=ego_priority,other_priority=other_lane.priority)
                if other_lane.priority<=ego_priority:
                    audit["reason"]="对象不具有更高的公开路权";continue
                proposed=entry_s-stop_margin
                audit.update(active=True,stop_s=proposed,reason="可见高优先级对象尚未清空首次冲突入口")
                if stop_s is None or proposed<stop_s:
                    stop_s=proposed;reason=f"向可见高优先级交通对象 {identity} 让行（公开通路首次入口）"
        return stop_s,reason

    def _source_context_result(self,result,context,source_context):
        """Return the actual role view used by this solve, before MPC filtering."""
        if set(context) != {'scene','predictions'}:
            raise RuntimeError('完整原帧规划没有返回其实际角色感知上下文')
        source_context.validate(context['scene'])
        _validate_prediction_input(context['scene'],context['predictions'],self.n*self.dt)
        return result,context['scene'],context['predictions']

    def solve_with_source(self,scene,predictions,answer=None,*,source_context):
        """Plan from an explicit complete observation and return its role context."""
        from .planning_context import prepare_planning_context
        started=time.perf_counter()
        # Scope/traffic preparation is the same upstream stage that the
        # pipeline previously ran before solve(). It must not consume or
        # enlarge the existing numerical optimizer wall budget.
        scene=source_context.rebind(scene,reset_borrowing=True)
        selection=None
        status=_registered_source_status(scene,self.config)
        if self.borrowing is not None and not status['normal_execution_forbidden']:
            proposal=self.borrowing.prepare(scene)
            if proposal is not None:
                scene.diagnostics['interplan_borrowing_proposal']=proposal
                scene.diagnostics['interplan_borrowing_observation']=proposal['observation']
                scene,predictions=prepare_planning_context(scene,self.config,answer,
                    existing=predictions,source_context=source_context)
            selection=self.borrowing.select(scene,predictions,
                proposal=scene.diagnostics.get('interplan_borrowing_proposal'))
            if selection is not None:
                scene.diagnostics['interplan_borrowing']=selection.diagnostics
        # The final role, rather than its proposal, owns the perception scope.
        scene,predictions=prepare_planning_context(scene,self.config,answer,
            existing=predictions,source_context=source_context)
        preparation=time.perf_counter()-started
        prepared=_PreparedSourceRole(self,source_context,scene,predictions,selection,False)
        context={}
        result=self.solve(scene,predictions,answer,source_context=source_context,
            _context_out=context,_source_prepared=prepared)
        resolved=self._source_context_result(result,context,source_context)
        result.diagnostics['source_role_preparation_seconds']=preparation
        result.diagnostics['planning_total_with_source_seconds']=time.perf_counter()-started
        return resolved

    def emergency_brake_with_source(self,scene,predictions,reason,answer=None,*,source_context):
        started=time.perf_counter()
        context={}
        result=self.emergency_brake(scene,predictions,reason,answer,
            source_context=source_context,_context_out=context)
        resolved=self._source_context_result(result,context,source_context)
        result.diagnostics['planning_total_with_source_seconds']=time.perf_counter()-started
        return resolved

    def emergency_brake(self,scene,predictions,reason,answer=None,*,source_context=None,_context_out=None):
        """执行前重审失败时，从当前物理状态单独生成制动，不借用旧控制。"""
        from dataclasses import replace
        if source_context is not None:
            scene=source_context.rebind(scene)
        source_status=_registered_source_status(scene,self.config)
        if source_status['normal_execution_forbidden'] and source_status['retain_registered_geometry']:
            # The immutable current SDK registration supplies only the original
            # physical recovery area. It cannot renew its expired permission.
            diagnostics=deepcopy(scene.diagnostics)
            diagnostics['interplan_borrowing']=deepcopy(
                diagnostics['interplan_borrowing_observed_state']['state'])
            scene=replace(scene,diagnostics=diagnostics)
        contract=scene.diagnostics.get('interplan_borrowing')
        if isinstance(contract,dict):
            # Braking never certifies a through/return schedule. A new proposal
            # also cannot grant an opposing lane to a braking fallback. Keep
            # its observed hazards, but use the original public corridor until
            # admitted; an existing borrower retains its bounded map area.
            diagnostics=deepcopy(scene.diagnostics)
            diagnostics['interplan_borrowing']=dict(contract,execution_admitted=False)
            # A prior selected motion witness binds a different control suffix.
            # Fresh braking retains the frozen registration, not that witness.
            diagnostics['interplan_borrowing'].pop('motion_witness',None)
            contract=diagnostics['interplan_borrowing']
            if not contract.get('already_committed',False):
                diagnostics['interplan_borrowing'].update(active=False,gap_accepted=False,
                    request_phase='proposal',phase='wait')
            for key in ('planning_scope','perception_scope','object_scope','road_rule_observations'):
                diagnostics.pop(key,None)
            scene=replace(scene,diagnostics=diagnostics)
        braking_planner=Planner(self.config)
        # 保留本帧关注带来的实体约束，但制动实例不激活模型目标。
        if source_context is None:
            scoped, scoped_predictions, _ = planning_view(scene,predictions,self.config,answer)
            prepared=None
        else:
            from .planning_context import prepare_planning_context
            scoped,scoped_predictions=prepare_planning_context(scene,self.config,answer,
                existing=predictions,source_context=source_context)
            prepared=_PreparedSourceRole(braking_planner,source_context,scoped,scoped_predictions,None,True)
        result=braking_planner.solve(scoped,scoped_predictions,None,_brake_only=True,
            source_context=source_context,_context_out=_context_out,_source_prepared=prepared,
            _attention_answer=answer if source_context is not None else None)
        result.diagnostics['emergency_request_reason']=str(reason)
        result.diagnostics['emergency_generation']='fresh_current_state_braking'
        if source_status['normal_execution_forbidden'] and isinstance(contract,dict):
            result.diagnostics['interplan_borrowing']=dict(contract,execution_admitted=False)
            result.diagnostics['maneuver_completion_feasible']=False
        return result

    def solve(self,scene,predictions,answer=None,*,_brake_only=False,source_context=None,
            _context_out=None,_source_prepared=None,_attention_answer=None):
        if source_context is not None and _source_prepared is None and not _brake_only:
            result,used_scene,used_predictions=self.solve_with_source(
                scene,predictions,answer,source_context=source_context)
            if _context_out is not None:
                _context_out.clear()
                _context_out.update(scene=used_scene,predictions=used_predictions)
            return result
        if _source_prepared is not None and (
                type(_source_prepared) is not _PreparedSourceRole
                or _source_prepared.owner is not self or _source_prepared.source is not source_context
                or _source_prepared.scene is not scene or _source_prepared.predictions is not predictions
                or _source_prepared.brake_only is not _brake_only):
            raise ValueError('完整原帧角色准备结果不属于本次规划调用')
        started=time.perf_counter();p=self.p;n=self.n;dt=self.dt
        if source_context is not None:
            # The immutable full observation is owned by the pipeline. Each
            # planner role has its own diagnostics and final borrowing choice.
            source_context.validate(scene)
            scene=replace(scene,diagnostics=deepcopy(scene.diagnostics))
        navsim=self.config.get('platform')=='navsim'
        execution_policy=self.config.get('navsim_execution',{}) if navsim else {}
        postsolve_policy=execution_policy.get('postsolve_safety_policy','enforce')
        if postsolve_policy not in ('enforce','audit_only'):
            raise ValueError('未知的规划后安全审核策略')
        audit_only=postsolve_policy=='audit_only'
        tracking_policy=p.get('tracking_corridor_policy','hard')
        if tracking_policy not in ('hard','soft'):
            raise ValueError('未知的中心线跟踪约束策略')
        soft_tracking=bool((navsim and audit_only) or tracking_policy=='soft')
        actor_tracking_reserve_m=execution_policy.get('actor_tracking_margin_m',0.)
        if (type(actor_tracking_reserve_m) not in (int,float)
                or not np.isfinite(actor_tracking_reserve_m) or actor_tracking_reserve_m<0.):
            raise ValueError('实体跟踪裕量必须是有限非负米数')
        road_tracking_reserve_m=execution_policy.get('road_tracking_margin_m',0.)
        if (type(road_tracking_reserve_m) not in (int,float)
                or not np.isfinite(road_tracking_reserve_m) or road_tracking_reserve_m<0.):
            raise ValueError('道路执行跟踪裕量必须是有限非负米数')
        original_scene,original_predictions=scene,predictions
        _validate_prediction_input(scene,predictions,n*dt)
        source_contract_status=_registered_source_status(scene,self.config)
        if self.config.get('platform')=='interplan':
            required=self.config.get('interplan',{}).get('require_execution_model',False)
            if type(required) is not bool:raise ValueError('require_execution_model must be boolean')
            model=scene.diagnostics.get('interplan_execution_model')
            if required and not isinstance(model,dict):
                raise ValueError('Official interPlan execution model is required for this source')
            if model is not None:
                from .interplan_execution import forecast_from_reference
                initial_world=np.r_[scene.ego.position,scene.ego.heading,np.linalg.norm(scene.ego.velocity)]
                forecast_from_reference(scene,np.repeat(initial_world[None,:],4,axis=0),self.config,dt)
        registered_execution_forbidden=source_contract_status['normal_execution_forbidden']
        if registered_execution_forbidden and not _brake_only:
            result=self.emergency_brake(scene,predictions,
                source_contract_status['reason'],answer,
                source_context=source_context,_context_out=_context_out)
            result.diagnostics['maneuver_completion_feasible']=False
            self.previous=None
            return result
        borrowing_selection=None
        if self.borrowing is not None and not _brake_only:
            borrowing_selection=(_source_prepared.selection if _source_prepared is not None else
                self.borrowing.select(scene,predictions,
                    proposal=scene.diagnostics.get('interplan_borrowing_proposal')))
            if borrowing_selection is not None:
                scene.diagnostics['interplan_borrowing']=borrowing_selection.diagnostics
                contract=borrowing_selection.diagnostics
                if (contract.get('already_committed') and contract.get('active')
                        and not contract.get('gap_accepted')):
                    # No admitted return schedule remains. Do not optimize a
                    # normal candidate toward an entry-only wait line that
                    # may already be behind the actual borrower. Generate and
                    # audit fresh braking on its existing bounded corridor.
                    result=self.emergency_brake(scene,predictions,
                        '借道中完整归回间隙失效且无可执行提前归回，重算当前状态制动',answer,
                        source_context=source_context,_context_out=_context_out)
                    result.diagnostics['interplan_borrowing']=dict(contract,execution_admitted=False)
                    result.diagnostics['maneuver_completion_feasible']=False
                    self.previous=None
                    return result
        if source_context is not None:
            from .planning_context import prepare_planning_context
            # select() can change the authority (including observed completion).
            # Rebind from the full same-frame source after that final decision;
            # the normal scope guard remains strict for every filtered input.
            if _source_prepared is None:
                scene,predictions=prepare_planning_context(scene,self.config,answer,
                    existing=predictions,source_context=source_context)
            _validate_prediction_input(scene,predictions,n*dt)
            if _context_out is not None:
                _context_out.clear()
                _context_out.update(scene=scene,predictions=predictions)
        # 完整输入必须先验明；局部MPC视图不污染模型、检索、反思和独立审计。
        scene,predictions,object_selection=planning_view(scene,predictions,self.config,
            _attention_answer if _brake_only and _attention_answer is not None else answer)
        approach=scene.diagnostics.get('interplan_borrowing_approach')
        departure_hold=(approach.get('departure_hold') if isinstance(approach,dict)
            and approach.get('frame_id')==scene.frame_id and approach.get('time')==scene.time else None)
        native_hold=scene.diagnostics.get('interplan_borrowing_observed_state',{})
        native_hold_bound=bool(isinstance(native_hold,dict) and native_hold.get('frame_id')==scene.frame_id
            and not isinstance(native_hold.get('time'),(bool,np.bool_)) and native_hold.get('time')==scene.time
            and isinstance(native_hold.get('state'),dict))
        native_hold=(native_hold.get('state',{}) if native_hold.get('frame_id')==scene.frame_id
            and native_hold.get('time')==scene.time else {})
        fixed_hold_chart=None
        fixed_hold_binding=(approach.get('departure_hold_binding') if isinstance(approach,dict)
            and approach.get('schema')=='interplan-source-approach-1'
            and approach.get('frame_id')==scene.frame_id and not isinstance(approach.get('time'),(bool,np.bool_))
            and approach.get('time')==scene.time and approach.get('permission')=='none' else None)
        if (self.config.get('platform')=='interplan' and self.borrowing is not None and self.borrowing.enabled
                and self.borrowing.state is None and native_hold_bound and not registered_execution_forbidden
                and all(native_hold.get(key) is None or native_hold.get(key) is False
                    for key in ('active','committed','already_committed','physical_borrow_started','observed_return_complete'))
                and isinstance(fixed_hold_binding,dict)
                and (self.borrowing.departure_hold is None or self.borrowing.departure_hold==fixed_hold_binding)
                and (_brake_only or borrowing_selection is None or not borrowing_selection.diagnostics.get('gap_accepted'))):
            from .departure_hold import qualified_hold_chart
            fixed_hold_chart=qualified_hold_chart(scene,fixed_hold_binding)
        if fixed_hold_chart is not None and not isinstance(departure_hold,dict):
            # Geometry for minimum-risk braking is independent of the
            # stronger current-stop witness required for normal approach.
            departure_hold=dict(schema='interplan-source-departure-hold-1',frame_id=scene.frame_id,time=float(scene.time),
                origin_frame_id=fixed_hold_binding['origin_frame_id'],origin_time=fixed_hold_binding['origin_time'],
                holding_front_world=fixed_hold_binding['holding_front_world'],
                holding_center_reference_world=fixed_hold_binding['holding_center_reference_world'],
                chart_binding={key:fixed_hold_binding['chart_binding'][key] for key in ('schema','geometry_digest')},
                geometry_binding_only=True)
        holding_applies=(self.borrowing is not None and self.borrowing.enabled
            and isinstance(departure_hold,dict) and departure_hold.get('schema')=='interplan-source-departure-hold-1'
            and departure_hold.get('frame_id')==scene.frame_id and departure_hold.get('time')==scene.time
            and native_hold.get('active') is not True
            and (_brake_only or borrowing_selection is None or not borrowing_selection.diagnostics.get('gap_accepted')))
        source_staging_unavailable=bool(isinstance(approach,dict)
            and approach.get('source_staging_unavailable') is True
            and approach.get('frame_id')==scene.frame_id and approach.get('time')==scene.time)
        source_staging=bool(self.config.get('platform')=='interplan' and isinstance(approach,dict)
            and (approach.get('source_only_staging') is True or source_staging_unavailable)
            and approach.get('frame_id')==scene.frame_id and approach.get('time')==scene.time)
        source_staging_chart=None
        staging_stop=(departure_hold.get('current_stopping_witness',{}) if isinstance(departure_hold,dict) else {})
        staging_stop_bound=bool(isinstance(staging_stop,dict) and staging_stop.get('available') is True
            and staging_stop.get('source_frame_id')==scene.frame_id
            and not isinstance(staging_stop.get('source_time'),bool) and staging_stop.get('source_time')==scene.time
            and staging_stop.get('execution_profile_sha256')==scene.diagnostics.get('interplan_execution_model',{}).get('profile_sha256'))
        if (source_staging and not source_staging_unavailable and holding_applies and not departure_hold.get('past_holding_gate')
                and departure_hold.get('usable_for_staging') is True
                and departure_hold.get('source_near_gate') is False and staging_stop_bound):
            source_staging_chart=fixed_hold_chart
        if source_staging and source_staging_chart is None and not _brake_only:
            result=self.emergency_brake(scene,predictions,'原车道等待点缺少当前路线次序的唯一局部绑定',answer, source_context=source_context,_context_out=_context_out)
            holding_evidence=dict(departure_hold or {});holding_evidence.update(result.diagnostics.get('source_departure_holding') or {})
            holding_evidence.setdefault('virtual_line_applied',False)
            holding_evidence.update(forward_recovery_available=False,qualification_rejection='unqualified_current_staging_chart')
            result.diagnostics.update(safety_feasible=False,execution_mode='emergency_unverified',emergency=True,
                source_departure_holding=holding_evidence)
            return result
        if holding_applies and departure_hold.get('past_holding_gate') and not _brake_only:
            result=self.emergency_brake(scene,predictions,'已失去完整出道等待空间，按当前实际状态最小风险制动',answer, source_context=source_context,_context_out=_context_out)
            holding_evidence=dict(departure_hold);holding_evidence.update(result.diagnostics.get('source_departure_holding') or {})
            holding_evidence.setdefault('virtual_line_applied',False);holding_evidence['forward_recovery_available']=False
            result.diagnostics['source_departure_holding']=holding_evidence
            result.diagnostics.update(safety_feasible=False,execution_mode='emergency_unverified',emergency=True)
            return result
        holding_chart=source_staging_chart if source_staging_chart is not None else fixed_hold_chart
        approach_road=None;approach_lane_ids=set()
        if (self.config.get('platform')=='interplan' and isinstance(approach,dict)
                and approach.get('schema')=='interplan-source-approach-1'
                and approach.get('frame_id')==scene.frame_id and approach.get('time')==scene.time
                and approach.get('phase')=='approach' and approach.get('permission')=='none'):
            from .object_scope import lane_role_geometry
            from .potential_domain import _clip_lane_domain
            traces,_,_=lane_role_geometry(scene,front_m=120.,rear_m=20.)
            parts=[]
            # Waiting for a traffic gap grants no lateral departure. This
            # qualified staging branch uses only the confirmed source chain.
            permitted_traces=([traces.get('center')] if source_staging else traces.values())
            for trace in permitted_traces:
                if trace is not None:
                    parts.append(trace['shape']);approach_lane_ids.update(trace['lane_ids'])
            if not parts:raise ValueError('接近阻挡阶段缺少正常合法车道物理域')
            # Whole bodies remain on confirmed native source/same-direction
            # chains and their confirmed connectors. A centre-only APF domain
            # or the entire drivable map cannot authorize an opposing lane.
            approach_road,_,_=_clip_lane_domain(parts,scene.drivable)
        else:
            approach=None
        wheelbase,rear=bicycle_geometry(scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
        axle_ratio=rear/wheelbase
        cold_start=not getattr(self,'_has_solved',False);self._has_solved=True
        tolerance=float(p.get("body_constraint_tolerance_m",.001))
        speed_tolerance=float(p.get('speed_numerical_tolerance_mps',1e-4))
        if not np.isfinite(speed_tolerance) or speed_tolerance<0.:
            raise ValueError('速度数值容差必须是有限非负m/s')
        braking=float(self.config.get("rules",{}).get("comfort_braking_mps2",3.))
        origin=scene.ego.position.copy();angle=scene.ego.heading
        speed=float(np.linalg.norm(scene.ego.velocity));initial=np.array([0.,0.,0.,speed])
        build_seconds=0.
        dynamics_key=(n,dt,self.substeps,wheelbase,rear)
        if not hasattr(self,'dynamics') or self.dynamics_key!=dynamics_key:
            self.dynamics=Dynamics(n,dt,self.substeps,scene.ego.length,wheelbase,rear);self.dynamics_key=dynamics_key
            self.qp=QuadraticSolver(2*n,int(p.get('qp_max_iterations',600)),float(p.get('qp_tolerance',1e-6)),
                require_feasible_iterate=bool(navsim and audit_only))
            build_seconds=self.dynamics.build_seconds
        ego_s=project_polyline(origin,scene.route,scene.diagnostics.get("route_s"),angle)[0]
        full_arc=polyline_lengths(scene.route)
        start_arc=max(0.,ego_s-20);end_arc=min(full_arc[-1],ego_s+max(120,speed*4))
        global_reference=clean_polyline(world_to_ego(sample_polyline(scene.route,np.linspace(start_arc,end_arc,max(2,int((end_arc-start_arc)/.5)+1))),origin,angle))
        source_staging_world_arc=None
        if holding_chart is not None:
            # The mission can visit the same native road twice. Use the
            # immutable, occurrence-qualified local chart, never a global
            # nearest projection to reattach a fixed WORLD waiting gate.
            source_staging_world=np.asarray(holding_chart['route_points'],float)
            source_staging_world_arc=polyline_lengths(source_staging_world)
            global_reference=clean_polyline(world_to_ego(source_staging_world,origin,angle))
            start_arc=float(holding_chart['global_begin_s'])
            end_arc=start_arc+float(source_staging_world_arc[-1])
        global_arc=polyline_lengths(global_reference)
        if holding_applies and (not LineString(global_reference).is_simple or LineString(global_reference).is_ring):
            if source_staging and not _brake_only:
                result=self.emergency_brake(scene,predictions,'原车道等待点的局部数值参考不唯一',answer, source_context=source_context,_context_out=_context_out)
                holding_evidence=dict(departure_hold or {});holding_evidence.update(result.diagnostics.get('source_departure_holding') or {})
                holding_evidence.setdefault('virtual_line_applied',False)
                holding_evidence.update(forward_recovery_available=False,qualification_rejection='ambiguous_staging_navigation_chart')
                result.diagnostics.update(safety_feasible=False,execution_mode='emergency_unverified',emergency=True,
                    source_departure_holding=holding_evidence)
                return result
            holding_applies=False
            scene.diagnostics['interplan_borrowing_approach']['departure_hold_qualification_rejection']='ambiguous_local_navigation_chart'
        reference_state_before=self.export_reference_state()
        goal_revision_before=self.goals.revision
        active_goal=self.goals.update(scene,answer)
        if approach is not None and active_goal is not None and active_goal.get('target_lane_id') not in approach_lane_ids:
            self.goals._end(active_goal,'invalid','尚未取得借道许可，局部目标不在当前合法正常车道内',scene)
            active_goal=None
        goal_changed=self.goals.revision!=goal_revision_before
        new_goal_active=goal_changed and active_goal is not None
        public_intent=scene.diagnostics.get('interplan_navigation',{})
        required_navigation=bool(self.config.get('platform')=='interplan' and isinstance(public_intent,dict)
            and public_intent.get('source_lane_id')==scene.ego.lane_id
            and type(public_intent.get('remaining_lane_changes')) is int
            and public_intent['remaining_lane_changes']>0 and public_intent.get('next_lane_id'))
        if goal_changed:
            # 旧目标的几何意图始终清除；新有效目标允许继承数值控制初值，
            # 后续必须按本帧状态、新目标及当前风险重新积分、计价与验算。
            if not required_navigation and borrowing_selection is None:
                self.references.reset_intent()
            if not new_goal_active:
                self.previous=None
        mandatory_selection=(self.references.select(scene,predictions)
            if required_navigation and not _brake_only and borrowing_selection is None else None)
        navigation_goal_arbitration=None
        if _brake_only:
            lane_table={lane.id:lane for lane in scene.lanes}
            # NAVSIM's route is the public navigation path. A geometrically
            # nearby lane label can belong to another junction branch.
            own_lane=None if navsim else self.references._lane(scene,lane_table)
            from .borrowing_contract import borrowing_geometry
            borrow_geometry=borrowing_geometry(scene)
            seed_world=(borrow_geometry['traversal_points'] if borrow_geometry is not None
                else scene.route if own_lane is None else self.references._continuation(scene,own_lane,lane_table))
            selection=LocalReferenceResult(seed_world,0,{'phase':'brake_only',
                'selected_source':'public_navigation' if navsim else 'navigation_consistent_current_lane','maneuver_active':False})
        elif borrowing_selection is not None:
            seed_world=borrowing_selection.world_path
            details=borrowing_selection.diagnostics
            if active_goal is not None:
                goal=np.asarray(active_goal['world_goal'],float)
                station=project_polyline(goal,seed_world,heading=angle)[0]
                distance=float(np.linalg.norm(goal-sample_polyline(seed_world,station)))
                if distance>max(.5,scene.ego.width/2):
                    navigation_goal_arbitration=dict(policy='bounded_obstacle_pass_and_return',
                        source_goal_id=active_goal['goal_id'],action='end_goal_conflicting_with_borrowing_return',
                        distance_to_selected_reference_m=distance)
                    self.goals._end(active_goal,'invalid','局部目标与已选清障及归回路径冲突',scene)
                    active_goal=None;new_goal_active=False
            selection=LocalReferenceResult(seed_world,int(borrowing_selection.revision)+self.goals.revision,
                dict(phase=details.get('phase'),selected_source='interplan_borrowing',
                    maneuver_active=bool(details.get('active')),interplan_borrowing=details))
        elif mandatory_selection is not None and mandatory_selection.diagnostics.get('maneuver_active'):
            # Public task alignment cannot be hidden by a new model goal on
            # the source lane each second. Use the verified, traffic-checked
            # maneuver and its dynamic spatial budget. A compatible semantic
            # goal keeps its attraction; a conflicting goal is explicitly ended.
            target=mandatory_selection.diagnostics.get('target_lane_id')
            if active_goal is not None and active_goal.get('target_lane_id')!=target:
                navigation_goal_arbitration=dict(policy='public_required_maneuver',
                    source_goal_id=active_goal['goal_id'],model_target_lane_id=active_goal.get('target_lane_id'),
                    required_target_lane_id=target,action='end_conflicting_local_goal')
                self.goals._end(active_goal,'invalid','局部目标与当前公开必需归道冲突',scene)
                active_goal=None;new_goal_active=False
            elif active_goal is not None:
                navigation_goal_arbitration=dict(policy='public_required_maneuver',
                    source_goal_id=active_goal['goal_id'],required_target_lane_id=target,
                    action='keep_attraction_on_verified_navigation_reference')
            selection=mandatory_selection
            selection.revision+=self.goals.revision
            seed_world=selection.world_path
        elif active_goal is not None:
            try:
                seed_world=goal_seed_path(scene,active_goal)
            except (ValueError,FloatingPointError) as error:
                self.goals._end(active_goal,'invalid','当前物理状态无法连接原目标：'+str(error),scene)
                if not required_navigation:
                    self.references.reset_intent()
                if audit_only or self.config.get('platform')=='interplan':
                    # A rejected model geometry is not a braking decision.
                    # Restart base planning from the original perception bundle,
                    # so model-attention filtering cannot leak into the fallback.
                    goal_evidence=self.goals.diagnostics()
                    self.clear_semantic_guidance()
                    self._has_solved=not cold_start
                    # No answer and no active goal make this retry terminal with
                    # respect to semantic fallback; numerical errors still fail.
                    result=self.solve(original_scene,original_predictions,None, source_context=source_context,_context_out=_context_out)
                    self.goals.events=goal_evidence['events']+self.goals.events
                    result.diagnostics.update(goal_state=self.goals.diagnostics(),goal_events=self.goals.events,
                        semantic_enabled=False,active_goal=False,
                        semantic_fallback={'reason':'local_goal_geometry_invalid','error_type':type(error).__name__,
                            'detail':str(error),'policy':'clear_entire_semantics_same_mpc_base',
                            'source_goal_id':active_goal['goal_id'],'model_semantics_applied':False,
                            'goal_state_before_base':goal_evidence,'input_scope':'original_perception_before_planning_view'})
                    result.diagnostics['planning_seconds']=time.perf_counter()-started
                    result.diagnostics['deadline_missed']=result.diagnostics['planning_seconds']>result.diagnostics['deadline_budget_seconds']
                    return result
                result=self.emergency_brake(scene,predictions,'目标几何连接失效：'+str(error), source_context=source_context,_context_out=_context_out)
                result.diagnostics['goal_state']=self.goals.diagnostics()
                result.diagnostics['goal_events']=self.goals.events
                return result
            selection=LocalReferenceResult(seed_world,
                int(self.references.state['revision'])+self.goals.revision,
                {'phase':'goal_active','selected_source':'local_goal','maneuver_active':False,
                 'selection_wall_s':0.,'goal_geometry_role':'quintic_reference_before_first_crossing'})
        else:
            selection=mandatory_selection if mandatory_selection is not None else self.references.select(scene,predictions)
            selection.revision+=self.goals.revision
            seed_world=selection.world_path
        if mandatory_selection is not None and selection is not mandatory_selection:
            selection.diagnostics['navigation_lane_change_budget']=mandatory_selection.diagnostics.get('navigation_lane_change_budget')
            selection.diagnostics['required_navigation_selection']=mandatory_selection.diagnostics
        local_arc=polyline_lengths(selection.world_path)
        selected_s=project_polyline(origin,selection.world_path,heading=angle)[0]
        local_begin=max(0.,selected_s-20.)
        local_end=min(local_arc[-1],selected_s+max(120.,speed*4))
        reference=clean_polyline(world_to_ego(sample_polyline(selection.world_path,np.linspace(local_begin,local_end,max(2,int((local_end-local_begin)/.5)+1))),origin,angle))
        local_s0=project_polyline([0.,0.],reference)[0];reference_arc=polyline_lengths(reference)
        tangents=np.unwrap(np.arctan2(np.gradient(reference[:,1]),np.gradient(reference[:,0])))
        signed_curvature=np.gradient(tangents,np.maximum.accumulate(reference_arc+np.arange(len(reference_arc))*1e-9))
        curve_acceleration=float(self.config.get('rules',{}).get('curve_reference_lateral_acceleration_mps2',3.5))
        speed_profile=np.minimum(float(scene.rules.get('desired_speed',25.)),np.sqrt(curve_acceleration/np.maximum(np.abs(signed_curvature),.001)))
        borrowing_contract=selection.diagnostics.get('interplan_borrowing')
        admitted_borrow_tracking=bool(self.config.get('platform')=='interplan'
            and borrowing_contract is not None and borrowing_contract.get('active')
            and borrowing_contract.get('gap_accepted') and not borrowing_contract.get('completed')
            and not _brake_only)
        if admitted_borrow_tracking:
            # Traffic admission concerns this complete out/pass/return route.
            # Bound its execution deviation using the existing tracking tube;
            # ordinary lane-centre preferences remain soft. A later brake is
            # explicitly excluded below and can use its full physical area.
            soft_tracking=False
        if borrowing_contract is not None:
            cap=borrowing_contract.get('speed_cap_mps')
            if type(cap) not in (int,float) or not np.isfinite(cap) or cap<0.:
                raise ValueError('借道参考的速度上限必须是有限非负m/s')
            speed_profile=np.minimum(speed_profile,float(cap))
        navigation_budget=selection.diagnostics.get('navigation_lane_change_budget')
        if self.config.get('platform')=='interplan' and navigation_budget is not None:
            cap=navigation_budget.get('speed_cap_mps')
            if type(cap) not in (int,float) or not np.isfinite(cap) or cap<0.:
                raise ValueError('公开连续变道速度预算必须是有限非负m/s')
            # This is a desired speed, not an impossible instantaneous speed
            # limit. Real acceleration/jerk bounds still govern deceleration.
            speed_profile=np.minimum(speed_profile,float(cap))
        for k in range(len(speed_profile)-2,-1,-1):
            speed_profile[k]=min(speed_profile[k],np.sqrt(speed_profile[k+1]**2+2*braking*(reference_arc[k+1]-reference_arc[k])))
        stop_s,wait_reason=self._rules(scene,predictions)
        rule_stop_s=stop_s
        if fixed_hold_chart is not None or (holding_applies and not departure_hold.get('past_holding_gate')):
            if holding_chart is not None:
                proposed=float(holding_chart['front_global_s'])
            else:
                point=np.asarray(departure_hold['holding_front_world'],float)
                proposed=float(project_polyline(point,scene.route,previous_s=ego_s,heading=angle)[0])
            if stop_s is None or proposed<stop_s:
                stop_s=proposed;wait_reason='等待当前可执行清障，保留已核验的出道几何空间'
        if borrowing_contract is not None and borrowing_contract.get('stop_world') is not None:
            stop_point=np.asarray(borrowing_contract['stop_world'],float)
            if stop_point.shape!=(2,) or not np.isfinite(stop_point).all():
                raise ValueError('借道等待位置必须是本帧世界坐标')
            proposed=project_polyline(stop_point,scene.route,previous_s=ego_s,heading=angle)[0]
            if stop_s is None or proposed<stop_s:
                stop_s=proposed;wait_reason=borrowing_contract.get('rejection') or '等待可完成清障并归回的交通间隙'
        # 规则的弧长始终属于全局导航；不能把换道路径的弧长当成停车线坐标。
        stop_local=None if stop_s is None else stop_s-start_arc
        if holding_chart is not None and stop_local is not None and 0.<=stop_local<=source_staging_world_arc[-1]:
            stop_local=float(np.interp(stop_local,source_staging_world_arc,global_arc))
        departure_center_local=None
        if fixed_hold_chart is not None or (holding_applies and not departure_hold.get('past_holding_gate')):
            if holding_chart is not None:
                departure_center_local=float(np.interp(holding_chart['center_local_s'],source_staging_world_arc,global_arc))
            else:
                centre_point=world_to_ego(np.asarray(departure_hold['holding_center_reference_world'],float),origin,angle)
                departure_center_local=float(project_polyline(centre_point,global_reference)[0])
        previous_control=np.asarray(scene.diagnostics.get('previous_control',[0.,0.]),float)
        horizon=n*dt;risk_cfg=self.config.get('risk',{})
        reach=speed*horizon+.5*max(0.,float(p.get('acceleration_max_mps2',3.)))*horizon**2+np.hypot(scene.ego.length,scene.ego.width)/2+.01
        from .borrowing_contract import borrowing_geometry
        authorized_borrowing=borrowing_geometry(scene)
        if authorized_borrowing is not None:
            execution_road=scene.drivable.intersection(authorized_borrowing['corridor'])
            execution_domain_evidence=dict(policy='reviewed_temporary_borrowing_corridor',
                lane_ids=authorized_borrowing['source_lane_ids']+authorized_borrowing['allowed_added_lane_ids'],
                maneuver_id=authorized_borrowing['registration']['maneuver_id'],
                temporary_borrowing_permission=True,
                sdk_installation='only_after_final_selected_safe_and_admitted_plan')
            if registered_execution_forbidden:
                execution_domain_evidence.update(policy='registered_geometry_for_minimum_risk_only',
                    temporary_borrowing_permission=False,geometry_for_minimum_risk_only=True,
                    sdk_installation='none;original_registration_not_extended')
        elif self.config.get('platform')=='interplan':
            execution_road,execution_domain_evidence=build_lane_execution_domain(
                scene,front_m=max(120.,reach),rear_m=20.)
        else:
            execution_road=scene.drivable
            execution_domain_evidence=dict(policy='platform_physical_drivable',temporary_borrowing_permission=False)
        if approach_road is not None:
            execution_road=execution_road.intersection(approach_road)
        if _brake_only:
            pending=scene.diagnostics.get('interplan_borrowing')
            if isinstance(pending,dict) and not pending.get('already_committed',False):
                ids=(pending.get('registration') or {}).get('source_lane_ids',[])
                source_faces=[shapely.Polygon(lane.polygon) for lane in scene.lanes if lane.id in ids]
                if source_faces:
                    execution_road=execution_road.intersection(shapely.union_all(source_faces))
        # Physical pavement and permission are distinct facts. An already
        # straddling source remains available for minimum-risk auditing, but
        # its actual body never expands the ordinary lane permission.
        initial_world_body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
        execution_domain_evidence.update(source_frame_id=scene.frame_id,source_time=float(scene.time),
            physical_drivable_covers_initial_body=bool(scene.drivable.covers(initial_world_body)),
            execution_permission_covers_initial_body=bool(execution_road.covers(initial_world_body)),
            initial_body_expands_permission=False)
        local_world=execution_road.intersection(shapely.box(origin[0]-reach,origin[1]-reach,origin[0]+reach,origin[1]+reach))
        if local_world.is_empty:
            # 已离开局部地图时仍向真实道路计算软距离，不能构造空边界后返回空轨迹。
            local_world=execution_road
        if local_world.is_empty:
            raise ValueError('MPC缺少可用道路几何，不能计算规划代价')
        road=shapely.transform(local_world,lambda xy:world_to_ego(xy,origin,angle));boundary=road.boundary
        # 精确地图用于最终完整矩形复核；不以简化多边形扩大道路。
        accepted_road=road.buffer(tolerance)
        # 只准备同一几何的查询索引；不改变坐标、边界或容差。
        shapely.prepare(road);shapely.prepare(accepted_road)
        physical_lines={}
        for lane in scene.lanes:
            for line in lane.boundaries:
                if line.get('crossable',True) or line.get('kind') in ('virtual_connection','virtual_lane_boundary'):continue
                geom=LineString(world_to_ego(line['points'],origin,angle)).intersection(shapely.box(-reach,-reach,reach,reach))
                if geom.is_empty:continue
                item=physical_lines.setdefault(geom.normalize().wkb_hex,{'geometry':geom,'ids':[]});item['ids'].append(line['id'])
        if active_goal is None:
            # 无目标时严格沿用原有裁剪、等弧采样的导航初值，不能从原始非均匀地图点重算曲率。
            seed_reference=reference;seed_arc=reference_arc
            seed_tangents=tangents;seed_curvature=signed_curvature
        else:
            seed_reference=clean_polyline(world_to_ego(seed_world,origin,angle))
            seed_arc=polyline_lengths(seed_reference)
            seed_tangents=np.unwrap(np.arctan2(np.gradient(seed_reference[:,1]),np.gradient(seed_reference[:,0])))
            seed_curvature=np.gradient(seed_tangents,np.maximum.accumulate(seed_arc+np.arange(len(seed_arc))*1e-9))
        goal_context=None
        if active_goal is not None:
            frozen=np.asarray(active_goal['goal_reference']['points'],float)
            goal_ref=world_to_ego(frozen,origin,angle)
            goal_position=world_to_ego(np.asarray(active_goal['world_goal']),origin,angle)
            sqrt_weight=np.diag([1/self.goals.p['longitudinal_scale_m'],1/self.goals.p['lateral_scale_m']])
            goal_context=(goal_ref,goal_position,sqrt_weight)
        domain_world,domain_evidence=build_lane_potential_domain(scene,front_m=max(120.,reach),rear_m=20.)
        # 换道五次参考是跟踪目标；势场坐标始终沿导航车道，不随避让轨迹摆动。
        potential_reference=goal_context[0] if goal_context is not None else clean_polyline(world_to_ego(scene.route,origin,angle))
        # 有效面在刚体旋转后仍可能因接触边浮点退化而自交。保留世界域，
        # 仅转换查询点和法向，避免修补/扩张/简化授权车道几何。
        potential_geometry=LanePotentialGeometry(potential_reference,domain_world,domain_pose=(origin,angle))
        potential_old_s=(active_goal['last_s'] if active_goal is not None else
            project_polyline(origin,scene.route,scene.diagnostics.get('route_s'),angle)[0])
        potential_s0=float(potential_geometry.chart_arc_from_polyline_s(potential_old_s))
        potential_geometry.anchor_s=potential_s0
        def prediction_tables(offset_s=0.):
            query_times=np.arange(n+1)*dt
            if offset_s:query_times=query_times+offset_s
            targets=[]
            for identity,trajectory in predictions.trajectories.items():
                actor=predictions.actors.get(identity)
                if actor is None or not actor.visible:continue
                trajectory=np.asarray(trajectory).copy();trajectory[:,2]=np.unwrap(trajectory[:,2])
                sample=np.stack([np.interp(query_times,predictions.times,trajectory[:,j]) for j in range(4)],axis=1)
                sample[:,:2]=world_to_ego(sample[:,:2],origin,angle);sample[:,2]-=angle
                targets.append((actor,sample,body_vertices(sample[1:],actor.length,actor.width)))
            source_projections={};source_anchors={}
            for actor,sample,_ in targets:
                matched=object_selection['selected_state'][actor.id].get('memberships',{})
                if matched:
                    membership=min(matched.values(),key=lambda row:abs(row['delta_s_m']))
                    offset=float(membership['delta_s_m'])
                    anchor=float(np.clip(potential_s0+offset,0.,potential_geometry.length))
                    source='lane_scope_membership'
                else:
                    # 外部关注对象不伪造八向角色，只投影到本次导航图表。
                    bev=scene.diagnostics.get('perception_scope',{}).get('settings',{}).get('bev',{})
                    window=max(20.,float(bev.get('front_m',70.))+float(bev.get('rear_m',30.)))
                    projected=potential_geometry.project(sample[0,:2],anchors=potential_s0,
                        require_domain=False,window_m=window)
                    anchor=float(projected['s'][0]);offset=anchor-potential_s0
                    source='bev_attention_current_center_on_navigation_chart'
                source_anchors[actor.id]=dict(source=source,anchor_s_m=anchor,
                    has_eight_region_membership=bool(matched))
                source_projections[actor.id]=potential_geometry.project_sequence(sample[:,:2],
                    anchor,require_domain=False,
                    initial_window_m=min(20.,max(10.,5.+.25*abs(offset))))
            source_coverage={key:int((~value['coordinate_valid']).sum()) for key,value in source_projections.items()
                             if not np.all(value['coordinate_valid'])}
            return targets,source_projections,source_anchors,source_coverage
        targets,source_projections,source_anchors,source_coverage=prediction_tables()
        attention_rows=answer.attention if answer is not None else object_selection.get('attention_signature',[])
        attention={str(a.get('id',a.get('entity_id',''))):1/max(1,int(a.get('rank',i+1))) for i,a in enumerate(attention_rows)}
        clearance=float(risk_cfg.get('body_clearance_margin_m',.05))
        # Reserve for execution tracking error applies to traffic entities only;
        # it must not silently expand lane markings or shrink the drivable map.
        actor_clearance=clearance+actor_tracking_reserve_m
        increment=float(risk_cfg.get('attention_increment',1.))
        max_a=float(p.get('acceleration_max_mps2',3));min_a=float(p.get('acceleration_min_mps2',-6))
        max_delta=float(p.get('steering_abs_max_rad',.6));max_jerk=float(p.get('jerk_abs_max_mps3',8));max_rate=float(p.get('steering_rate_abs_max_radps',.8));max_lat=float(p.get('lateral_acceleration_abs_max_mps2',4.89))
        max_speed=min(float(p.get('maximum_speed_mps',33.3333333)),float(scene.rules.get('speed_limit',33.3333333)))
        borrowing_timing=None;borrowing_seed_timing=None;borrowing_clock=None;borrowing_timing_points=None
        if (not _brake_only and borrowing_contract is not None and borrowing_contract.get('gap_accepted')
                and borrowing_contract.get('active') and not borrowing_contract.get('completed')):
            cap=float(borrowing_contract['speed_cap_mps'])
            bounded_return=bool(borrowing_contract.get('normal_through_allowed') is False
                and any(borrowing_contract.get(key) for key in ('early_return','recovery_only','aborted_before_obstacle')))
            return_wrapper=borrowing_contract.get('bounded_return_timing')
            seed_floor=(float(return_wrapper['profile']['configuration']['minimum_speed'])
                if bounded_return and isinstance(return_wrapper,dict)
                else min(cap,float(borrowing_contract.get('minimum_traversal_speed_mps',.8*cap))))
            borrowing_seed_timing=maneuver_timing(speed,float(previous_control[0]),cap,
                seed_floor,
                dt,max_a,-min_a,max_jerk,steps=n,
                progress_acceleration=float(borrowing_contract.get('traversal_acceleration_mps2',1.5)),
                progress_jerk=float(borrowing_contract.get('traversal_jerk_mps3',3.5)))
            if not borrowing_seed_timing['feasible']:
                result=self.emergency_brake(original_scene,original_predictions,
                    '通过时序与当前执行状态不可达：'+str(borrowing_seed_timing['reason']),answer, source_context=source_context,_context_out=_context_out)
                result.diagnostics['borrowing_timing']=borrowing_seed_timing
                return result
            from .borrowing_timing import (validate_timing_clock,sample_timing_clock,timing_source_status,
                timing_clock_geometry,TimingCoverageError,sample_bounded_return_timing,bounded_return_geometry)
            borrowing_clock=borrowing_contract.get('timing_clock')
            validated=validate_timing_clock(borrowing_clock,borrowing_contract['registration'],self.config)
            if bounded_return:
                borrowing_timing=sample_bounded_return_timing(return_wrapper,borrowing_clock,scene,self.config,np.arange(n+1)*dt)
                try:
                    chart=bounded_return_geometry(return_wrapper,borrowing_clock,borrowing_contract['registration'],scene,self.config,
                        borrowing_timing['station_anchor_s']+max(borrowing_timing['upper_s']))
                except TimingCoverageError as error:
                    result=self.emergency_brake(original_scene,original_predictions,'有界归回缺少合法源车道尾覆盖：'+str(error),answer, source_context=source_context,_context_out=_context_out)
                    self.previous=None
                    return result
                borrowing_timing_points=world_to_ego(chart['points'],origin,angle)
            else:
                clock_status=timing_source_status(borrowing_clock,scene,self.config,borrowing_contract['registration'])
                if not clock_status['valid']:
                    result=self.emergency_brake(original_scene,original_predictions,
                        '当前实际状态已超出首次准入时序：'+str(clock_status['reason']),answer, source_context=source_context,_context_out=_context_out)
                    result.diagnostics['borrowing_timing_source_status']=clock_status
                    self.previous=None
                    return result
                borrowing_timing=sample_timing_clock(borrowing_clock,scene.time,np.arange(n+1)*dt,
                    registration=borrowing_contract['registration'],config=self.config)
                try:
                    chart=timing_clock_geometry(borrowing_clock,borrowing_contract['registration'],scene,self.config,
                        borrowing_clock['station_anchor_s']+max(borrowing_timing['upper_s']))
                except TimingCoverageError as error:
                    result=self.emergency_brake(original_scene,original_predictions,'首次准入时序缺少合法源车道尾覆盖：'+str(error),answer, source_context=source_context,_context_out=_context_out)
                    self.previous=None
                    return result
                borrowing_timing_points=world_to_ego(chart['points'],origin,angle)
        preparation_profile=None;preparation_upper=None
        if (self.config.get('platform')=='interplan' and navigation_budget is not None
                and (navigation_budget.get('preparing') or not navigation_budget.get('reachable'))):
            initial_acceleration=max(float(previous_control[0]),
                float(scene.ego.acceleration@np.array([np.cos(angle),np.sin(angle)])))
            try:
                preparation_profile=jerk_limited_speed_transition(speed,float(navigation_budget['speed_cap_mps']),
                    initial_acceleration,dt,max_jerk,float(navigation_budget['braking_bound_mps2']),
                    max_acceleration=max_a,steps=n)
            except ValueError as error:
                # An already infeasible actuator state is not a reason to
                # terminate the official scenario or fabricate a speed jump.
                result=self.emergency_brake(original_scene,original_predictions,
                    '公开归道准备的制动释放不可达：'+str(error),answer, source_context=source_context,_context_out=_context_out)
                result.diagnostics['navigation_preparation']=dict(feasible=False,error=str(error),
                    policy='fresh_minimum_risk_braking_on_infeasible_observed_state',budget=navigation_budget)
                self.previous=None
                return result
            preparation_upper=np.maximum(float(navigation_budget['speed_cap_mps']),
                np.asarray(preparation_profile['speeds'],float)[1:])
        speed_hard_upper=np.full(n,max_speed);speed_recovery=None
        if navsim and speed>max_speed+speed_tolerance:
            speed_hard_upper,speed_recovery=_navsim_speed_recovery_envelope(n,speed,dt,max_speed,
                min_a,max_a,max_delta,previous_control,max_jerk,max_rate,max_lat,wheelbase,rear)
        weights=p.get('weights',{});norm=p.get('normalization',{})
        penalties={'actor_clearance':2000.,'road_clearance':500.,'noncrossable_line_clearance':100.,
                   'yield_stop_line':100.,'speed_limit':10.,'lateral_acceleration':5.,'following_headway':20.}
        penalties.update(p.get('safety_penalties',{}))
        scales={key:float(norm.get(key,default)) for key,default in [('position_m',3.5),('heading_rad',.5),('speed_mps',10),('acceleration_mps2',3),('steering_rad',.6),('jerk_mps3',8),('steering_rate_radps',.8),('progress_m',30)]}
        # 同一几何参考上的前方实体包络。只使用已纳入规划的当前/预测信息。
        headway=float(p.get('follow_time_headway_s',1.2));follow_gap=float(p.get('follow_min_gap_m',2.))
        terminal_braking=float(p.get('terminal_braking_mps2',4.))
        if headway<=0 or terminal_braking<=0 or follow_gap<0:
            raise ValueError('跟驰时距、制动减速度必须为正，停车间距不得为负')
        def following_tables(targets,initial,local_s0,source_facts=None):
            source_front={} if source_facts is None else {row['id']:row['current_front'] for row in source_facts['lead_classification']}
            source_soft={} if source_facts is None else {row['id']:row for row in source_facts['following_candidates']}
            source_hard={} if source_facts is None else {row['id']:row for row in source_facts['hard_following_candidates']}
            hard_s0=None
            lead_rear=np.full(n+1,np.inf);lead_speed=np.zeros(n+1);lead_ids=[None]*(n+1)
            lead_classification=[];following_candidates=[]
            candidate_following=self.config.get('platform')=='interplan'
            following_context=None;hard_follow_reference=None
            hard_follow_chart_evidence={'policy':'original_tracking_chart','native_source_verified':False}
            if candidate_following:
                from .interplan_execution_constraints import (verified_native_source_following_chart,
                    native_candidate_following_candidates,native_observed_moving_overlap)
                following_context=dict(frame_id=scene.frame_id,time=float(scene.time),source_lane_id=scene.ego.lane_id,
                    keeping_source_lane=bool(borrowing_selection is None and not required_navigation
                        and not selection.diagnostics.get('maneuver_active',False)),
                    active_goal_present=active_goal is not None,
                    goal_target_lane_id=None if active_goal is None else active_goal.get('target_lane_id'))
                hard_follow_world,hard_follow_chart_evidence=verified_native_source_following_chart(
                    scene,reference,origin,angle,following_context)
                if hard_follow_world is not None:
                    hard_follow_reference=world_to_ego(hard_follow_world,origin,angle)
            stationary_speed=float(self.config.get('prediction',{}).get('low_speed_mps',.3))
            follow_initial_d=0.
            follow_recovery_length=float(p.get('tracking_recovery_distance_m',15.))
            if navsim:
                # Match the existing gradual recentering reference. A vehicle that
                # starts off centre does not instantly drive along d=0: using that
                # imaginary path makes roadside objects false longitudinal leaders.
                _,follow_offset,follow_tangent,_=_path_projection(initial[None,:2],reference)
                follow_initial_d=float(follow_offset[0]@np.array([-follow_tangent[0,1],follow_tangent[0,0]]))
            for actor,sample,_ in targets:
                actor_s,offset,actor_tangent,_=_path_projection(sample[:,:2],reference)
                # 跟驰包络只用于当前位于自车前方的对象；后车驶过原帧原点，
                # 不等于驶到了未来自车前方。后车仍完整参与逐时实体碰撞约束。
                if ((source_facts is not None and not source_front.get(actor.id,False))
                        or (source_facts is None and actor_s[0]<=local_s0)):
                    lead_classification.append({'id':actor.id,'current_front':False,'eligible_steps':[],
                        'excluded_moving_conflict_steps':[]})
                    continue
                axis=np.arctan2(actor_tangent[:,1],actor_tangent[:,0])
                phi=sample[:,2]-axis
                along=(actor.radius or actor.width/2) if actor.kind=='pedestrian' else actor.length/2*np.abs(np.cos(phi))+actor.width/2*np.abs(np.sin(phi))
                across=(actor.radius or actor.width/2) if actor.kind=='pedestrian' else actor.length/2*np.abs(np.sin(phi))+actor.width/2*np.abs(np.cos(phi))
                rear_s=actor_s-along
                longitudinal_speed=sample[:,3]*np.cos(phi)
                lateral_speed=sample[:,3]*np.sin(phi)
                stationary=(sample[:,3]<=stationary_speed)|(actor.kind=='static_obstacle')
                if source_facts is not None and actor.id in source_soft:
                    stationary=stationary.copy();stationary[0]=bool(source_soft[actor.id]['stationary'][0])
                same_direction=longitudinal_speed>np.abs(lateral_speed)
                # 横穿/对向仍参与逐时实体避碰和路权，让行不等于同向跟驰。
                # 预测切入后同向的阶段、已停在通道内的实体才进入跟车包络。
                if navsim:
                    actor_d=np.einsum('ni,ni->n',offset,np.c_[-actor_tangent[:,1],actor_tangent[:,0]])
                    corridor_d=follow_initial_d*np.exp(-np.maximum(actor_s-local_s0,0.)/max(follow_recovery_length,1e-6))
                    spatial=(np.abs(actor_d-corridor_d)<=across+scene.ego.width/2+clearance)&(actor_s>local_s0)
                else:
                    spatial=(np.linalg.norm(offset,axis=1)<=across+scene.ego.width/2+clearance)&(actor_s>local_s0)
                eligible=spatial&(stationary|same_direction)
                if candidate_following:
                    actor_d=np.einsum('ni,ni->n',offset,np.c_[-actor_tangent[:,1],actor_tangent[:,0]])
                    following_candidates.append(dict(id=actor.id,actor_s=actor_s,actor_d=actor_d,
                        along=along,across=across,eligible=eligible,stationary=stationary,
                        speed=np.maximum(0.,sample[:,3]*np.cos(phi))))
                lead_classification.append({'id':actor.id,'current_front':True,
                    'eligible_steps':np.flatnonzero(eligible).tolist(),
                    'stationary_blocker_steps':np.flatnonzero(spatial&stationary).tolist(),
                    'excluded_moving_conflict_steps':np.flatnonzero(spatial&~(stationary|same_direction)).tolist()})
                mask=eligible&(rear_s<lead_rear)
                lead_rear[mask]=rear_s[mask]
                lead_speed[mask]=np.maximum(0.,sample[mask,3]*np.cos(phi[mask]))
                for index in np.flatnonzero(mask):lead_ids[index]=actor.id
            # The goal-derived channel above keeps all existing soft speed and
            # headway costs. Only verified ordinary source-lane hard following
            # uses the same native physical ruler as the execution forecast.
            hard_following_candidates=following_candidates
            if hard_follow_reference is not None:
                hard_following_candidates=[]
                hard_s0=float(_path_projection(initial[None,:2],hard_follow_reference)[0][0])
                hard_chart_length=float(polyline_lengths(hard_follow_reference)[-1])
                for actor,sample,_ in targets:
                    actor_s,offset,actor_tangent,_=_path_projection(sample[:,:2],hard_follow_reference)
                    if ((source_facts is None and actor_s[0]<=hard_s0)
                            or (source_facts is not None and actor.id not in source_hard)):continue
                    phi=sample[:,2]-np.arctan2(actor_tangent[:,1],actor_tangent[:,0])
                    along=(actor.radius or actor.width/2) if actor.kind=='pedestrian' else actor.length/2*np.abs(np.cos(phi))+actor.width/2*np.abs(np.sin(phi))
                    across=(actor.radius or actor.width/2) if actor.kind=='pedestrian' else actor.length/2*np.abs(np.sin(phi))+actor.width/2*np.abs(np.cos(phi))
                    longitudinal_speed=sample[:,3]*np.cos(phi);lateral_speed=sample[:,3]*np.sin(phi)
                    stationary=(sample[:,3]<=stationary_speed)|(actor.kind=='static_obstacle')
                    if source_facts is not None:
                        stationary=stationary.copy();stationary[0]=bool(source_hard[actor.id]['stationary'][0])
                    spatial=(np.linalg.norm(offset,axis=1)<=across+scene.ego.width/2+clearance)&(actor_s>hard_s0)
                    chart_covered=~((actor_s>=hard_chart_length-1e-7)&(np.einsum('ni,ni->n',offset,actor_tangent)>1e-7))
                    actor_d=np.einsum('ni,ni->n',offset,np.c_[-actor_tangent[:,1],actor_tangent[:,0]])
                    hard_following_candidates.append(dict(id=actor.id,actor_s=actor_s,actor_d=actor_d,
                        along=along,across=across,eligible=spatial&(stationary|(longitudinal_speed>np.abs(lateral_speed)))&chart_covered,
                        stationary=stationary,speed=np.maximum(0.,longitudinal_speed),
                        motion_eligible=stationary|(longitudinal_speed>np.abs(lateral_speed)),
                        observed_moving_overlap=(source_hard[actor.id]['observed_moving_overlap'] if source_facts is not None
                            else native_observed_moving_overlap(scene,actor,hard_follow_world,
                                clearance_m=actor_clearance,low_speed_mps=stationary_speed)),
                        current_front=True,chart_covered=chart_covered))
            def following_speed(ss, indices, candidate_rear=lead_rear, candidate_speed=lead_speed):
                net_gap=candidate_rear[indices]-np.asarray(ss)-scene.ego.length/2
                return _following_speed_with_slope(net_gap,candidate_speed[indices],follow_gap,headway,terminal_braking)
            return dict(lead_rear=lead_rear,lead_speed=lead_speed,lead_ids=lead_ids,lead_classification=lead_classification,following_candidates=following_candidates,candidate_following=candidate_following,following_context=following_context,hard_follow_reference=hard_follow_reference,hard_follow_chart_evidence=hard_follow_chart_evidence,stationary_speed=stationary_speed,follow_initial_d=follow_initial_d,follow_recovery_length=follow_recovery_length,hard_following_candidates=hard_following_candidates,hard_s0=hard_s0,following_speed=following_speed)
        following_data=following_tables(targets,initial,local_s0)
        lead_rear=following_data['lead_rear']
        lead_speed=following_data['lead_speed']
        lead_ids=following_data['lead_ids']
        lead_classification=following_data['lead_classification']
        following_candidates=following_data['following_candidates']
        candidate_following=following_data['candidate_following']
        following_context=following_data['following_context']
        hard_follow_reference=following_data['hard_follow_reference']
        hard_follow_chart_evidence=following_data['hard_follow_chart_evidence']
        stationary_speed=following_data['stationary_speed']
        follow_initial_d=following_data['follow_initial_d']
        follow_recovery_length=following_data['follow_recovery_length']
        hard_following_candidates=following_data['hard_following_candidates']
        hard_s0=following_data['hard_s0']
        following_speed=following_data['following_speed']
        if candidate_following:
            from .interplan_execution_constraints import native_candidate_following_candidates
        borrowing_feedforward=None
        if borrowing_contract is not None and self.borrowing is not None:
            path=np.asarray(selection.world_path,float)
            yaw,steering,_=self.borrowing._body_geometry(scene,path)
            borrowing_feedforward=dict(points=world_to_ego(path,origin,angle),arc=polyline_lengths(path),
                headings=np.unwrap(yaw-angle),steering=steering)
        borrowing_anchor=(None if borrowing_feedforward is None else
            float(project_polyline(initial[:2],borrowing_feedforward['points'],heading=initial[2])[0]))
        if borrowing_clock is not None:borrowing_anchor=float(borrowing_timing['station_anchor_s'])
        borrowing_completion=None
        if borrowing_timing is not None and borrowing_contract.get('aborted_before_obstacle'):
            point=world_to_ego(np.asarray(borrowing_contract['gap_review_end_world'],float),origin,angle)
            borrowing_completion=float(project_polyline(point,borrowing_timing_points)[0])
        # 目标纵向截面之后，仅由预测位置所在的同向合法车道确定基础引导。
        lane_references=[]
        for lane in scene.lanes:
            line=clean_polyline(world_to_ego(lane.center,origin,angle))
            if len(line)>=2:lane_references.append((lane.id,line))
        lane_widths={lane.id:lane.width for lane in scene.lanes}
        def tracking_geometry(current):
            ss,residual,tangent,interior=_path_projection(current[:,:2],reference)
            progress_tangent=tangent.copy();progress_interior=interior.copy()
            hd,hd_d=_interpolate_with_slope(ss,reference_arc,tangents)
            goal_mask=np.ones(len(current),bool)
            post_goal_corridor=np.zeros(len(current))
            if active_goal is not None and borrowing_contract is None:
                source_s=project_polyline(current[:,:2],goal_context[0],previous_s=active_goal['last_s'],window=120.)[0]
                goal_mask=source_s<active_goal['s_goal_m']
                for k in np.flatnonzero(~goal_mask):
                    options=[]
                    for identity,line in lane_references:
                        ls,lr,lt,li=_path_projection(current[k:k+1,:2],line)
                        direction=float(np.arctan2(lt[0,1],lt[0,0]))
                        if abs(float(wrap_angle(direction-current[k,2])))>np.pi/2:continue
                        options.append((float(lr[0]@lr[0]),identity,lr[0],lt[0],bool(li[0]),direction))
                    if options:
                        _,identity,residual[k],tangent[k],interior[k],hd[k]=min(options,key=lambda value:(value[0],value[1]))
                        post_goal_corridor[k]=max(0.,(lane_widths[identity]-scene.ego.width)/2)
                        hd_d[k]=0. # 分段直线投影内方向恒定，切段后重新线性化。
            return ss,residual,tangent,interior,hd,hd_d,goal_mask,progress_tangent,progress_interior,post_goal_corridor
        difference=np.eye(n)-np.eye(n,k=-1);accel_selector=np.eye(2*n)[::2];steer_selector=np.eye(2*n)[1::2]
        # 导航连接已按同一自行车模型积分并验收车体朝向。变曲率段不能
        # 再以稳态圆弧公式重造姿态，否则同一中心线也可能产生越线初值。
        # 只给完全相同的纯导航参考使用；模型目标/主动换道有自己的参考。
        seed_connections=[]
        if (active_goal is None and np.array_equal(seed_world,scene.route) and
                np.isclose(wheelbase,scene.ego.length,rtol=0.,atol=1e-9) and
                np.isclose(rear,scene.ego.length/2,rtol=0.,atol=1e-9)):
            for connection in confirmed_navigation_connections(scene).values():
                points=world_to_ego(connection['points'],origin,angle)
                derivatives=np.gradient(points,axis=0)
                seed_connections.append(dict(points=points,arc=polyline_lengths(points),
                    headings=np.unwrap(connection['headings']-angle),
                    tangents=np.unwrap(np.arctan2(derivatives[:,1],derivatives[:,0])),
                    width_m=connection['width_m']))
        def seed(scale=1.,acceleration_profile=None):
            controls=[];state=initial.copy();last=previous_control.copy()
            for step_index in range(n):
                s,d,_=project_polyline(state[:2],seed_reference);kappa=float(np.interp(s,seed_arc,seed_curvature))
                feed=np.arctan(wheelbase*kappa/np.sqrt(max(.01,1-(rear*kappa)**2)))
                heading=float(np.interp(s,seed_arc,seed_tangents))-np.arctan(axle_ratio*np.tan(feed))
                connection_matches=[]
                for connection in seed_connections:
                    cs,_,_=project_polyline(state[:2],connection['points'])
                    foot=sample_polyline(connection['points'],cs)
                    if (.05<cs<connection['arc'][-1]-.05 and
                            np.linalg.norm(state[:2]-foot)<=connection['width_m']/2):
                        ch=float(np.interp(cs,connection['arc'],connection['headings']))
                        theta=float(np.interp(cs,connection['arc'],connection['tangents']))
                        if abs(float(wrap_angle(theta-state[2])))<=.7:
                            connection_matches.append((ch,np.arctan(np.tan(theta-ch)/axle_ratio)))
                if len(connection_matches)==1:
                    heading,feed=connection_matches[0]
                if borrowing_feedforward is not None:
                    bs=project_polyline(state[:2],borrowing_feedforward['points'],heading=state[2])[0]
                    heading=float(np.interp(bs,borrowing_feedforward['arc'],borrowing_feedforward['headings']))
                    feed=float(np.interp(bs,borrowing_feedforward['arc'],borrowing_feedforward['steering']))
                steer=feed+1.2*float(wrap_angle(heading-state[2]))-.3*np.arctan(d/max(state[3],2.))
                navigation_s=s if active_goal is None else project_polyline(state[:2],reference)[0]
                desired=min(max_speed,float(scene.rules.get('desired_speed',25.))*scale,np.sqrt(max_lat*2*rear/max(2*abs(np.sin(np.arctan(axle_ratio*np.tan(steer)))),.001))*.9,float(np.interp(navigation_s,reference_arc,speed_profile)))
                follow_speed,_=following_speed(np.array([navigation_s]),np.array([step_index]))
                desired=min(desired,float(follow_speed[0]))
                if stop_local is not None:
                    global_s=project_polyline(state[:2],global_reference)[0]
                    desired=min(desired,np.sqrt(max(0.,2*braking*(stop_local-global_s-scene.ego.length/2))))
                wanted_acceleration=((desired-state[3])*1.2 if acceleration_profile is None
                    else float(acceleration_profile[step_index]))
                if preparation_profile is not None:
                    wanted_acceleration=min(wanted_acceleration,preparation_profile['accelerations'][step_index])
                control=np.clip([np.clip(wanted_acceleration,last[0]-max_jerk*dt,last[0]+max_jerk*dt),np.clip(steer,last[1]-max_rate*dt,last[1]+max_rate*dt)],[min_a,-max_delta],[max_a,max_delta])
                control[0]=max(control[0],-max(0.,state[3])/dt)
                controls.append(control);state=propagate(state,control,scene.ego.length,dt,self.substeps,wheelbase,rear);last=control
            return np.asarray(controls)
        age=None if self.previous_time is None else scene.time-self.previous_time
        reference_changed=self.previous_reference_revision is not None and self.previous_reference_revision!=selection.revision
        # 控制量不依赖目标参考坐标。仅有效新目标接管时放开revision检查，
        # 保留数值初值；其他几何切换、通过/失效仍沿用原清理约定。
        cached=None
        if self.previous is not None:
            try:
                value=np.asarray(self.previous,float)
                if value.shape==(n,2) and np.isfinite(value).all():cached=value
            except (TypeError,ValueError):
                pass
        if cached is None:
            warm_rejection='无有效有限控制缓存'
        elif age is None or not np.isfinite(age) or not -.000001<=age<n*dt:
            warm_rejection='控制缓存时间缺失、超前或已超过预测时域'
        elif reference_changed and not new_goal_active:
            warm_rejection='基础局部参考变化，重新生成初值'
        else:
            warm_rejection=None
        warm=warm_rejection is None
        shifted_steps=min(n-1,max(0,int(round(age/dt)))) if warm else 0
        controls=(np.vstack((cached[shifted_steps:],np.repeat(cached[-1:],shifted_steps,axis=0)))
                  if warm else seed())
        def execution_projection(value):
            return _project_navsim_execution_controls(value,speed,dt,min_a,max_a,max_delta,
                previous_control,max_jerk,max_rate,max_lat,wheelbase,rear)
        reachable_actuator_projection=navsim or self.config.get('platform')=='interplan'
        project=(lambda value:execution_projection(value)[0]) if reachable_actuator_projection else (
            lambda value:_project_executable_controls(value,speed,dt,min_a,max_a,max_delta))
        initial_actuator_projection=None
        if self.config.get('platform')=='interplan':
            raw_controls=controls.copy()
            controls,initial_actuator_projection=execution_projection(controls)
            initial_actuator_projection.update(
                source='actual_current_previous_control',
                maximum_control_change=float(np.max(np.abs(controls-raw_controls))),
                original_first_control=raw_controls[0].tolist(),projected_first_control=controls[0].tolist())
        else:
            controls=project(controls)
        road_hard_margin=None;actor_hard_margins={};reserve_recovery=None
        if navsim and audit_only:
            from .tracking_reserve import (build_tracking_reserve_recovery,signed_body_road_clearance,
                                          body_road_clearance_partial)
            reserve_deadline=started+float(p.get('cold_start_budget_s',.5) if cold_start else p.get('solver_wall_budget_s',.1))
            def witness_rules(dense,bodies):
                # A recovery witness cannot gain reserve by crossing a red
                # stop line, a solid line or the authorized lane domain.
                # These use the same source-frame rules as the MPC; they are
                # not a postsolve output veto or an extra braking planner.
                mask=potential_geometry.domain_contains(dense[:,:2])
                for item in physical_lines.values():
                    mask &= shapely.distance(bodies,item['geometry'])>=clearance-tolerance
                if stop_local is not None:
                    front_s=project_polyline(body_vertices(dense,scene.ego.length,scene.ego.width).reshape(-1,2),global_reference)[0]
                    mask &= front_s.reshape(len(dense),4).max(axis=1)<=stop_local+tolerance
                dense_times=np.arange(len(dense))*dt/self.substeps
                upper=np.interp(dense_times,np.arange(n+1)*dt,np.r_[max(speed,max_speed),speed_hard_upper])
                mask &= (dense[:,3]>=-speed_tolerance)&(dense[:,3]<=upper+speed_tolerance)
                return mask
            road_hard_margin,actor_hard_margins,reserve_recovery=build_tracking_reserve_recovery(
                initial=initial,controls=controls,
                seed_controls=lambda:[('navigation',seed()),('braking_navigation',seed(0.))],
                projection=execution_projection,dense_rollout=self.dynamics.dense_rollout,
                body_vertices=body_vertices,length=scene.ego.length,width=scene.ego.width,
                targets=targets,road=road,accepted_road=accepted_road,boundary=boundary,
                n=n,dt=dt,substeps=self.substeps,min_a=min_a,max_a=max_a,max_delta=max_delta,
                body_clearance=clearance,actor_reserve=actor_tracking_reserve_m,
                road_reserve=road_tracking_reserve_m,tolerance=tolerance,planning_deadline=reserve_deadline,
                witness_rule_mask=witness_rules)
        def initial_checks(initial,targets,speed):
            initial_body=shapely.polygons(body_vertices(initial[None,:],scene.ego.length,scene.ego.width))[0]
            initial_safety={'on_road':bool(shapely.covers(accepted_road,initial_body)),
                            'speed_limit':bool(speed<=max_speed+speed_tolerance)}
            initial_safety['potential_domain']=bool(potential_geometry.domain_contains(initial[:2])[0])
            for actor,sample,_ in targets:
                if actor.kind=='pedestrian':
                    gap,_=circle_gap(initial[None,:],sample[:1,:2],actor.radius or actor.width/2,scene.ego.length,scene.ego.width)
                else:
                    gap,_=rectangle_gap(initial[None,:],sample[:1],scene.ego.length,scene.ego.width,actor.length,actor.width)
                initial_safety['actor_clearance:'+actor.id]=bool(gap[0]>=actor_clearance-tolerance)
            initial_safety['noncrossable_line']=all(initial_body.distance(item['geometry'])>=clearance-tolerance for item in physical_lines.values())
            if stop_local is not None:
                initial_safety['yield_stop_line']=bool(np.max(project_polyline(np.asarray(initial_body.exterior.coords)[:4],global_reference)[0])<=stop_local+tolerance)
            if departure_center_local is not None:
                initial_safety['departure_entry_budget']=bool(project_polyline(initial[:2],global_reference)[0]<=departure_center_local)
            return initial_body,initial_safety
        initial_body,initial_safety=initial_checks(initial,targets,speed)
        labels=['road_clearance','nonnegative_speed','speed_limit','jerk','steering_rate','lateral_acceleration']
        labels.extend('actor_clearance:'+actor.id for actor,_,_ in targets)
        if physical_lines:labels.append('noncrossable_line_clearance')
        if stop_local is not None:labels.append('yield_stop_line')
        if departure_center_local is not None:labels.append('departure_entry_budget')
        evaluations={'values':0,'linearizations':0,'value_seconds':0.,'linearization_seconds':0.,'geometry_seconds':0.}
        execution_engine=None
        if self.config.get('platform')=='interplan':
            from .interplan_execution_constraints import ExecutionResponseConstraints
            execution_borrowing=None
            if borrowing_timing is not None:
                source_corridor=None
                if borrowing_completion is not None and borrowing_clock is None:
                    own_ids=set(authorized_borrowing['source_lane_ids'])
                    own=shapely.union_all([shapely.Polygon(lane.polygon) for lane in scene.lanes if lane.id in own_ids])
                    source_corridor=shapely.transform(own,lambda xy:world_to_ego(xy,origin,angle)).buffer(tolerance)
                execution_borrowing=dict(timing=borrowing_timing,points=borrowing_timing_points,
                    anchor_s=borrowing_anchor,completion_s=borrowing_completion,source_corridor=source_corridor,
                    contract=borrowing_contract,clock=borrowing_clock)
            execution_engine=ExecutionResponseConstraints(scene=scene,config=self.config,origin=origin,angle=angle,
                step_s=dt,substeps=self.substeps,road=road,boundary=boundary,potential_geometry=potential_geometry,
                reference=reference,global_reference=global_reference,guide_world=seed_world,
                following_candidates=hard_following_candidates,predictions=predictions,physical_lines=physical_lines,
                body_vertices=body_vertices,clearance=actor_clearance,follow_gap=follow_gap,
                stop_local=stop_local,max_speed=max_speed,borrowing=execution_borrowing,
                following_context=following_context,departure_center_local=departure_center_local)

        def dense_check(controls,dense,*,targets=targets):
            """按物理子步重积分；周车仅在原预测样本之间插值，不读取真实未来。"""
            sub_dt=dt/self.substeps
            times=np.arange(len(dense))*sub_dt
            bodies=shapely.polygons(body_vertices(dense,scene.ego.length,scene.ego.width))
            inside=shapely.covers(accepted_road,bodies)
            domain_inside=potential_geometry.domain_contains(dense[:,:2])
            line_ok=np.ones(len(dense),bool)
            line_clearance_minimum=np.inf
            for item in physical_lines.values():
                line_distance=shapely.distance(bodies,item['geometry'])
                line_clearance_minimum=min(line_clearance_minimum,float((line_distance-clearance).min()))
                line_ok &= line_distance>=clearance-tolerance
            actor_ok=np.ones(len(dense),bool);contacts=[];minimum=np.inf
            for actor,sample,_ in targets:
                other=np.stack([np.interp(times,np.arange(n+1)*dt,sample[:,j]) for j in range(4)],axis=1)
                if actor.kind=='pedestrian':
                    distance,_=circle_gap(dense,other[:,:2],actor.radius or actor.width/2,scene.ego.length,scene.ego.width)
                else:
                    distance,_=rectangle_gap(dense,other,scene.ego.length,scene.ego.width,actor.length,actor.width)
                minimum=min(minimum,float(np.min(distance-actor_clearance)))
                actor_ok &= distance>=actor_clearance-tolerance
                hit=np.flatnonzero(distance<0.)
                if len(hit):
                    index=int(hit[0]);normal=other[index,:2]-dense[index,:2]
                    normal=normal/max(float(np.linalg.norm(normal)),1e-9)
                    command_index=min(n-1,index//self.substeps)
                    slip=np.arctan(axle_ratio*np.tan(controls[command_index,1]))
                    own_velocity=dense[index,3]*np.array([np.cos(dense[index,2]+slip),np.sin(dense[index,2]+slip)])
                    other_velocity=other[index,3]*np.array([np.cos(other[index,2]),np.sin(other[index,2])])
                    contacts.append({'actor_id':actor.id,'time_s':float(times[index]),
                        'closing_speed_mps':max(0.,float((own_velocity-other_velocity)@normal)),
                        'ego_speed_mps':float(dense[index,3])})
            stop_ok=True
            if stop_local is not None:
                front_s=project_polyline(body_vertices(dense,scene.ego.length,scene.ego.width).reshape(-1,2),global_reference)[0]
                stop_ok=bool(np.max(front_s)<=stop_local+tolerance)
            departure_ok=(departure_center_local is None or bool(np.max(
                project_polyline(dense[:,:2],global_reference)[0])<=departure_center_local))
            return {'valid':bool(inside.all() and domain_inside.all() and line_ok.all() and actor_ok.all() and stop_ok and departure_ok),
                'substep_s':sub_dt,'samples':len(dense),'actor_clearance_min_m':None if not np.isfinite(minimum) else minimum,
                'offroad_samples':int((~inside).sum()),'line_violation_samples':int((~line_ok).sum()),
                'line_clearance_min_m':None if not np.isfinite(line_clearance_minimum) else line_clearance_minimum,
                'outside_potential_domain_samples':int((~domain_inside).sum()),
                'stop_line_passed':not stop_ok,'predicted_contacts':contacts,
                'source_departure_entry_passed':not departure_ok,
                'limitation':'物理子步离散复核，不是连续时间碰撞证明；周车未来来自预测'}

        actual_evaluation=dict(initial=initial,speed=speed,previous_control=previous_control,local_s0=local_s0,targets=targets,source_projections=source_projections,initial_safety=initial_safety,execution_engine=execution_engine,lead_rear=lead_rear,lead_speed=lead_speed,following_candidates=following_candidates,hard_following_candidates=hard_following_candidates,hard_s0=hard_s0)
        def terms(controls,is_brake=False,*,evaluation=None,zero_stop_reference=False):
            inputs=actual_evaluation if evaluation is None else evaluation
            initial=inputs['initial']
            speed=inputs['speed']
            previous_control=inputs['previous_control']
            local_s0=inputs['local_s0']
            targets=inputs['targets']
            source_projections=inputs['source_projections']
            initial_safety=inputs['initial_safety']
            execution_engine=inputs['execution_engine']
            lead_rear=inputs['lead_rear']
            lead_speed=inputs['lead_speed']
            following_candidates=inputs['following_candidates']
            hard_following_candidates=inputs['hard_following_candidates']
            hard_s0=inputs['hard_s0']
            value_started=time.perf_counter();evaluations['values']+=1
            # 线搜索只需真实原值；只有进入下一次QP的名义点才计算控制导数。
            dense_states=self.dynamics.dense_rollout(controls,initial)
            states=dense_states[::self.substeps];current=states[1:]
            field_projection=potential_geometry.project_sequence(states[:,:2],potential_s0)
            field_query={key:value[1:] for key,value in field_projection.items()}
            geometry_started=time.perf_counter()
            s,path_residual,tangent,path_interior,heading,heading_derivative,goal_tracking_mask,s_tangent,s_interior,post_goal_corridor=tracking_geometry(current)
            trajectory_leads=None
            current_lead_rear,current_lead_speed=lead_rear,lead_speed
            if candidate_following:
                follow_s,follow_residual,follow_tangent,_=_path_projection(states[:,:2],reference)
                follow_d=np.einsum('ni,ni->n',follow_residual,np.c_[-follow_tangent[:,1],follow_tangent[:,0]])
                trajectory_leads=candidate_following_leads(states,follow_s,follow_d,follow_tangent,
                    scene.ego.length,scene.ego.width,following_candidates,clearance_m=actor_clearance)
                current_lead_rear,current_lead_speed=trajectory_leads['lead_rear'],trajectory_leads['lead_speed']
            hard_trajectory_leads=trajectory_leads
            hard_current_s=s;hard_current_lead_rear=current_lead_rear;hard_current_lead_speed=current_lead_speed
            hard_follow_jac=lambda c:c['sj']
            if hard_follow_reference is not None:
                hard_s,hard_residual,hard_tangent,hard_interior=_path_projection(states[:,:2],hard_follow_reference)
                hard_d=np.einsum('ni,ni->n',hard_residual,np.c_[-hard_tangent[:,1],hard_tangent[:,0]])
                hard_candidates=native_candidate_following_candidates(states,hard_s,hard_d,hard_tangent,
                    scene.ego.length,scene.ego.width,hard_following_candidates,
                    source_s=hard_s0,clearance_m=actor_clearance)
                hard_trajectory_leads=candidate_following_leads(states,hard_s,hard_d,hard_tangent,
                    scene.ego.length,scene.ego.width,hard_candidates,clearance_m=actor_clearance)
                hard_current_lead_rear=hard_trajectory_leads['lead_rear']
                hard_current_lead_speed=hard_trajectory_leads['lead_speed'];hard_current_s=hard_s[1:]
                hard_follow_jac=lambda c:np.einsum('ni,nij->nj',hard_tangent[1:],c['sens'][:,:2])*hard_interior[1:,None]
            navigation_s,_,navigation_tangent,navigation_interior=_path_projection(current[:,:2],global_reference)
            vertices=body_vertices(current,scene.ego.length,scene.ego.width);polygons=shapely.polygons(vertices)
            fullbody_road_gap=(signed_body_road_clearance(polygons,road,boundary)
                               if navsim and audit_only else None)
            probes=np.concatenate((vertices,(vertices+np.roll(vertices,-1,axis=1))/2),axis=1)
            points=shapely.points(probes.reshape(-1,2));closest=shapely.get_coordinates(shapely.get_point(shapely.shortest_line(boundary,points),0))
            offsets=probes.reshape(-1,2)-closest;distances=np.linalg.norm(offsets,axis=1)
            signs=np.where(shapely.covers(road,points),1.,-1.);road_distance=(distances*signs).reshape(n,8)
            normals=(signs[:,None]*offsets/np.maximum(distances[:,None],1e-10)).reshape(n,8,2)
            arms=probes-current[:,:2,None].transpose(0,2,1)
            road_partial=np.zeros((n,8,4));road_partial[:,:,:2]=normals;road_partial[:,:,2]=-normals[:,:,0]*arms[:,:,1]+normals[:,:,1]*arms[:,:,0]
            # 正常模式的物理/道路/碰撞规则均进入当前线性化约束；最终仍做非线性复核。
            rows=[lambda c:c['sens'][:,3]]
            lower=[-current[:,3]];upper=[np.full(n,np.inf)]
            merit_units=[np.full(n,scales['speed_mps'])] if navsim and audit_only else None
            road_jac=lambda c:np.einsum('npi,nij->npj',road_partial,c['sens']).reshape(-1,2*n)
            # 凹角、孔洞和车道连接缺口可能完全落在八个探针之间。
            # 在当前名义矩形的真实越界部分加入内侧见证点，不能只在最终拒绝却不给QP修正方向。
            uncovered=np.flatnonzero(~shapely.covers(road,polygons))
            outside=shapely.difference(polygons[uncovered],road)
            areas=shapely.area(outside)
            extra_road_minimum=np.inf
            for local_index in np.flatnonzero(areas>1e-10):
                witness=shapely.get_coordinates(shapely.point_on_surface(outside[local_index]))[0]
                nearest=shapely.get_coordinates(shapely.get_point(shapely.shortest_line(boundary,shapely.Point(witness)),0))[0]
                vector=witness-nearest;depth=float(np.linalg.norm(vector))
                signed=-depth if depth>1e-10 else -np.sqrt(areas[local_index])
                extra_road_minimum=min(extra_road_minimum,signed)
            if fullbody_road_gap is not None:
                extra_road_minimum=min(extra_road_minimum,float(fullbody_road_gap.min()))
            delta=difference@controls;delta[0]-=previous_control
            beta=np.arctan(axle_ratio*np.tan(controls[:,1]));bp=axle_ratio/(np.cos(controls[:,1])**2*(1+axle_ratio**2*np.tan(controls[:,1])**2))
            # 恒定加速度段的速度单调；分别约束首尾，覆盖段内峰值，避免max速度切换的导数歧义。
            lateral_before=states[:-1,3]**2/rear*np.sin(beta)
            lateral_after=current[:,3]**2/rear*np.sin(beta)
            lateral=np.r_[lateral_before,lateral_after]
            lateral_jac=lambda c:np.vstack((
                states[:-1,3,None]*2/rear*np.sin(beta[:,None])*c['all'][:-1,3]
                +states[:-1,3,None]**2/rear*np.cos(beta[:,None])*bp[:,None]*steer_selector,
                current[:,3,None]*2/rear*np.sin(beta[:,None])*c['sens'][:,3]
                +current[:,3,None]**2/rear*np.cos(beta[:,None])*bp[:,None]*steer_selector))
            minima=[min(float(road_distance.min()),extra_road_minimum),float(current[:,3].min()),float((max_speed-current[:,3]).min()),float((max_jerk*dt-np.abs(delta[:,0])).min()),float((max_rate*dt-np.abs(delta[:,1])).min()),float((max_lat-np.abs(lateral)).min())]
            evaluations['geometry_seconds']+=time.perf_counter()-geometry_started
            residuals=[];jacobians=[];components={};hard_row_minima={}
            def residual(name,value,jac,weight,scale=1.):
                factor=np.sqrt(float(weight)/n)/scale
                residuals.append(np.asarray(value)*factor);jacobians.append((jac,factor))
                components[name]=components.get(name,0.)+float(weight)*float(np.sum(np.asarray(value)**2))/n/scale**2
            def penalty(name,margin,jac,scale=1.,constraint_margin=None,constraint_jac=None):
                # 正部平方在零点一阶连续；穿透时保留几何导数，不使用截断APF的零梯度。
                margin=np.asarray(margin);active=margin<0.
                derivative=lambda c:(jac(c) if callable(jac) else np.asarray(jac))*active[:,None]
                residual('penalty_'+name,np.minimum(margin,0.),derivative,penalties.get(name,100.),scale)
                hard_margin=margin if constraint_margin is None else np.asarray(constraint_margin)
                hard_row_minima[name]=min(hard_row_minima.get(name,float('inf')),float(np.min(hard_margin)))
                rows.append(jac if constraint_jac is None else constraint_jac);lower.append(-hard_margin);upper.append(np.full(len(margin),np.inf))
                if merit_units is not None:
                    unit=(scales['position_m']**2 if name=='tracking_corridor' else
                          scales['position_m'] if name in ('road_clearance','potential_domain','actor_clearance',
                            'noncrossable_line_clearance','yield_stop_line','terminal_stopping') else scale)
                    merit_units.append(np.full(len(margin),unit))
            # Keep a full future reserve, while an initially missing reserve
            # recovers smoothly at a witnessed actuator-bounded time. The real
            # body/road floor and original soft target remain unchanged.
            penalty('road_clearance',road_distance.ravel()-road_tracking_reserve_m+tolerance,road_jac,
                    constraint_margin=(road_distance-road_hard_margin[1:,None]).ravel() if navsim and audit_only else None)
            if fullbody_road_gap is not None:
                # A hole/concave edge can lie between all eight probes. Keep
                # their original cost, but independently constrain the COMPLETE
                # footprint gap using the same time-varying reserve schedule.
                # Finite-difference the very same signed geometry function;
                # selecting a changing closest witness as a fixed body point
                # would differentiate a different function.
                def fullbody_road_jac(c):
                    steps=p.get('geometry_difference_steps',{})
                    partial=body_road_clearance_partial(current,body_vertices,scene.ego.length,scene.ego.width,road,boundary,
                        steps.get('position_m',1e-5),steps.get('heading_rad',1e-5))
                    return np.einsum('ni,nij->nj',partial,c['sens'])
                rows.append(fullbody_road_jac)
                lower.append(road_hard_margin[1:]-fullbody_road_gap)
                upper.append(np.full(n,np.inf))
                merit_units.append(np.full(n,scales['position_m']))
            domain_inside=field_projection['domain_valid'][1:]
            domain_margin,domain_normal=potential_geometry.domain_clearance(current[:,:2])
            penalty('potential_domain',domain_margin,
                lambda c:np.einsum('ni,nij->nj',domain_normal,c['sens'][:,:2]))
            if len(uncovered):
                # 完整车体越界面积覆盖孔洞和凹角。不能把随形状重选的见证点
                # 当成固定车体点求导，否则软目标的数值和Jacobian不一致。
                def outside_area_jac(c):
                    partial=np.zeros((len(uncovered),4))
                    steps=p.get('geometry_difference_steps',{})
                    for axis,epsilon in enumerate((steps.get('position_m',1e-5),steps.get('position_m',1e-5),steps.get('heading_rad',1e-5))):
                        plus=current[uncovered].copy();minus=plus.copy()
                        plus[:,axis]+=epsilon;minus[:,axis]-=epsilon
                        positive=shapely.area(shapely.difference(shapely.polygons(body_vertices(plus,scene.ego.length,scene.ego.width)),road))
                        negative=shapely.area(shapely.difference(shapely.polygons(body_vertices(minus,scene.ego.length,scene.ego.width)),road))
                        partial[:,axis]=(positive-negative)/(2*epsilon*scene.ego.width)
                    return np.einsum('ni,nij->nj',partial,c['sens'][uncovered])
                residual('penalty_road_clearance',areas/scene.ego.width,outside_area_jac,penalties['road_clearance'])
            penalty('speed_limit',max_speed-current[:,3],lambda c:-c['sens'][:,3],scales['speed_mps'],
                    constraint_margin=speed_hard_upper-current[:,3])
            if preparation_upper is not None:
                penalty('navigation_preparation_speed',preparation_upper-current[:,3],
                    lambda c:-c['sens'][:,3],scales['speed_mps'])
            if borrowing_timing is not None and not is_brake:
                bs,_,bt,bi=_path_projection(current[:,:2],borrowing_timing_points)
                lower_v=np.asarray(borrowing_timing['lower_v'],float)[1:].copy()
                lower_s=np.asarray(borrowing_timing['lower_s'],float)[1:].copy()
                from .borrowing_timing import timing_return_geometry
                world_return=current.copy();world_return[:,:2]=ego_to_world(current[:,:2],origin,angle);world_return[:,2]+=angle
                returned_clock=timing_return_geometry(scene,world_return,np.arange(1,n+1)*dt,borrowing_contract,self.config)
                released=returned_clock['released'];lower_v[released]=0.
                if borrowing_completion is not None and borrowing_clock is None:
                    # An early return before an obstacle ends in an own-lane
                    # stop. End the passing floor only after the actual future
                    # footprint is back in the original native corridor.
                    own_ids=set(authorized_borrowing['source_lane_ids'])
                    own=shapely.union_all([shapely.Polygon(lane.polygon) for lane in scene.lanes if lane.id in own_ids])
                    own=shapely.transform(own,lambda xy:world_to_ego(xy,origin,angle)).buffer(tolerance)
                    returned=shapely.covers(own,polygons)&(bs>=borrowing_completion-.1)
                    lower_v[returned]=0.
                    lower_s=np.minimum(lower_s,max(0.,borrowing_completion-borrowing_anchor))
                bjac=lambda c:np.einsum('ni,nij->nj',bt,c['sens'][:,:2])*bi[:,None]
                penalty('borrowing_speed_lower',current[:,3]-lower_v,lambda c:c['sens'][:,3],scales['speed_mps'])
                penalty('borrowing_speed_upper',np.asarray(borrowing_timing['upper_v'])[1:]-current[:,3],lambda c:-c['sens'][:,3],scales['speed_mps'])
                if np.any(released):lower_s[released]=np.minimum(lower_s[released],returned_clock['completion_station_s']-borrowing_anchor)
                penalty('borrowing_progress_lower',bs-borrowing_anchor-lower_s,bjac,scales['position_m'])
                penalty('borrowing_progress_upper',borrowing_anchor+np.asarray(borrowing_timing['upper_s'])[1:]-bs,
                    lambda c:-bjac(c),scales['position_m'])
                deadline=returned_clock['deadline_margin']<1e5
                if np.any(deadline):
                    margins=returned_clock['deadline_margin'][deadline]
                    def return_deadline_jac(c):
                        partial=np.zeros((int(np.sum(deadline)),3))
                        for axis in range(3):
                            eps=1e-5;plus=world_return.copy();minus=world_return.copy();plus[:,axis]+=eps;minus[:,axis]-=eps
                            positive=timing_return_geometry(scene,plus,np.arange(1,n+1)*dt,borrowing_contract,self.config,
                                fixed_deadline_active=returned_clock['deadline_active'],fixed_deadline_brackets=returned_clock['deadline_brackets'])['deadline_margin']
                            negative=timing_return_geometry(scene,minus,np.arange(1,n+1)*dt,borrowing_contract,self.config,
                                fixed_deadline_active=returned_clock['deadline_active'],fixed_deadline_brackets=returned_clock['deadline_brackets'])['deadline_margin']
                            partial[:,axis]=(positive[deadline]-negative[deadline])/(2*eps)
                        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                        partial[:,:2]=partial[:,:2]@rotation
                        sensitivity=c['sens'][deadline,:3].copy()
                        for row_index,index in enumerate(np.flatnonzero(deadline)):
                            bracket=returned_clock['deadline_brackets'].get(int(index))
                            if bracket is not None and bracket[0]>=0:
                                left,right,fraction=bracket
                                sensitivity[row_index]=(1-fraction)*c['sens'][left,:3]+fraction*c['sens'][right,:3]
                        return np.einsum('ni,nij->nj',partial,sensitivity)
                    penalty('borrowing_source_return_deadline',margins,return_deadline_jac,scales['position_m'])
            penalty('lateral_acceleration',max_lat-np.abs(lateral),
                    lambda c:-np.sign(lateral)[:,None]*lateral_jac(c),max_lat)
            rows.extend([difference@accel_selector,difference@steer_selector])
            lower.extend([-max_jerk*dt-delta[:,0],-max_rate*dt-delta[:,1]])
            upper.extend([max_jerk*dt-delta[:,0],max_rate*dt-delta[:,1]])
            if merit_units is not None:
                merit_units.extend([np.full(n,max_jerk*dt),np.full(n,max_rate*dt)])
            target,target_derivative=_interpolate_with_slope(s,reference_arc,speed_profile)
            # 参考速度与法规硬限速相容；不能主动追求高于限速的速度。
            target_derivative=np.where(target>max_speed,0.,target_derivative)
            target=np.minimum(target,max_speed)
            target_direction=target_derivative[:,None]*s_tangent*s_interior[:,None]
            follow_target,follow_derivative=following_speed(s,np.arange(1,n+1),current_lead_rear,current_lead_speed)
            following=follow_target<target
            target=np.minimum(target,follow_target)
            target_direction=np.where(following[:,None],follow_derivative[:,None]*s_tangent*s_interior[:,None],target_direction)
            # 时距是舒适跟驰目标而非初态可行性门槛；近距/切入时允许连续减速恢复。
            # 单独惩罚欠距，避免导航进度收益长期抵消速度跟踪而再次贴近前车。
            headway_margin=current_lead_rear[1:]-s-scene.ego.length/2-follow_gap-headway*current[:,3]
            residual('penalty_following_headway',np.minimum(headway_margin,0.),
                lambda c:(-c['sj']-headway*c['sens'][:,3])*(headway_margin<0.)[:,None],
                penalties['following_headway'],scales['position_m'])
            if stop_local is not None:
                global_s,_,global_tangent,global_interior=_path_projection(current[:,:2],global_reference)
                stop_speed,stop_derivative=_stop_speed_with_slope(global_s,stop_local,scene.ego.length,braking)
                stopped=stop_speed<target;target=np.minimum(target,stop_speed)
                target_direction=np.where(stopped[:,None],stop_derivative[:,None]*global_tangent*global_interior[:,None],target_direction)
            # 线段内部等于原横向距离平方；折线端点保留完整位移，避免
            # 最近线段切换时仅取垂距造成目标跳变和错误的数值梯度。
            path_projectors=np.eye(2)[None,:,:]-tangent[:,:,None]*tangent[:,None,:]
            path_projectors[~path_interior]=np.eye(2)
            path_jac=lambda c:np.einsum('nij,njk->nik',path_projectors,c['sens'][:,:2]).reshape(2*n,2*n)
            residual('contour',path_residual.ravel(),path_jac,weights.get('contour',3),scales['position_m'])
            heading_error=wrap_angle(current[:,2]+beta-heading)
            heading_curvature=heading_derivative[:,None]
            heading_jac=lambda c:c['sens'][:,2]+bp[:,None]*steer_selector-heading_curvature*c['sj']
            residual('heading',heading_error,heading_jac,weights.get('heading',1),scales['heading_rad'])
            # 正常巡航不靠车道内蛇形寻找低代价；实际偏心时给出随行程收敛的恢复包络。
            initial_offset=float(np.linalg.norm(_path_projection(initial[None,:2],reference)[1]))
            recovery_length=float(p.get('tracking_recovery_distance_m',15.))
            base_error=float(p.get('tracking_max_error_m',.25))
            recovery=initial_offset*np.exp(-np.maximum(s-local_s0,0.)/max(recovery_length,1e-6))
            allowed=base_error+recovery
            recovery_slope=np.where(s>local_s0,-recovery/max(recovery_length,1e-6),0.)
            # 截面后的非中心目标不能强迫瞬时回中；此处只用实际车道可容纳范围，
            # 中心跟踪代价保留。真实通过后，下周期从实际状态重新生成基础归中参考。
            allowed=np.where(goal_tracking_mask,allowed,post_goal_corridor)
            recovery_slope=np.where(goal_tracking_mask,recovery_slope,0.)
            tracking_margin=allowed**2-np.sum(path_residual**2,axis=1)
            tracking_jac=lambda c:2*allowed[:,None]*recovery_slope[:,None]*c['sj']-2*np.einsum('ni,nij->nj',path_residual,c['sens'][:,:2])
            if soft_tracking or (is_brake and admitted_borrow_tracking):
                # A centreline is a tracking preference. It cannot rule out a
                # lawful in-lane avoidance move while physical road, vehicle,
                # line and control constraints still require that very move.
                # Keep contour/heading costs. An optional extra corridor cost
                # preserves older platform behavior; interPlan omits this
                # duplicate quartic wall rather than suppressing lawful nudging.
                residual('penalty_tracking_corridor',np.minimum(tracking_margin,0.),
                    lambda c:tracking_jac(c)*(tracking_margin<0.)[:,None],
                    float(p.get('tracking_corridor_soft_penalty',penalties.get('tracking_corridor',100.))))
            else:
                penalty('tracking_corridor',tracking_margin,tracking_jac)
            goal_evidence=None
            goal_constant=0.
            if goal_context is not None:
                goal_ref,goal_position,sqrt_weight=goal_context
                goal_residual,goal_jacobian,goal_evidence=first_arrival_residual(states[:,:2],goal_ref,
                    active_goal['s_goal_m'],goal_position,sqrt_weight,active_goal['last_s'],
                    frenet_geometry=potential_geometry)
                goal_jac=lambda c:np.einsum('rni,nij->rj',goal_jacobian,c['all'][:,:2])
                # 一次事件势能0.5*w*||D(F(p_hit)-F(g))||²-C，不随节点数稀释。
                residual('goal_attraction',goal_residual,goal_jac,.5*self.goals.p['attraction_weight']*n)
                goal_constant=float(self.goals.p['potential_shift'])
                components['goal_attraction']-=goal_constant
                goal_evidence['potential_shift']=goal_constant
            residual('speed',current[:,3]-target,lambda c:c['sens'][:,3]-np.einsum('ni,nij->nj',target_direction,c['sens'][:,:2]),weights.get('speed',1),scales['speed_mps'])
            for index,key,scale,selector in [(0,'acceleration','acceleration_mps2',accel_selector),(1,'steering','steering_rad',steer_selector)]:
                residual('control',controls[:,index],selector,weights.get(key,.1 if index==0 else .2),scales[scale])
            residual('control',delta[:,0]/dt,difference@accel_selector/dt,weights.get('jerk',.2),scales['jerk_mps3'])
            residual('control',delta[:,1]/dt,difference@steer_selector/dt,weights.get('steering_rate',.2),scales['steering_rate_radps'])
            field_invalid=int((~field_query['valid']).sum())
            geometry_started=time.perf_counter()
            for actor,sample,other_vertices in targets:
                class_risk=risk_cfg.get('classes',{}).get(actor.kind)
                if class_risk is None:
                    raise ValueError('缺少势场对象类别参数：'+actor.kind)
                if actor.kind=='pedestrian':
                    gap,partial=circle_gap(current,sample[1:,:2],actor.radius or actor.width/2,scene.ego.length,scene.ego.width)
                else:
                    gap,partial=rectangle_gap(current,sample[1:],scene.ego.length,scene.ego.width,actor.length,actor.width)
                penalty('actor_clearance',gap-actor_clearance+tolerance,
                        lambda c,partial=partial:np.einsum('ni,nij->nj',partial,c['sens']),
                        constraint_margin=gap-actor_hard_margins[actor.id][1:] if navsim and audit_only else None)
                minima.append(float((gap-actor_clearance).min()))
                source_projection={key:value[1:] for key,value in source_projections[actor.id].items()}
                field=potential_geometry.repulsion_from_projection(field_query,source_projection,class_risk,
                    attention_gain=1.+increment*attention.get(actor.id,0.))
                # 公共势场在域外为NaN，不存在“域外低势能”。SQP的不可行迭代
                # 仅屏蔽这些残差槽；独立车道域约束和子步验收始终拒绝它们。
                value=np.where(field['valid'],field['residual'],0.)
                derivative=np.where(field['valid'][:,None],field['residual_jacobian'],0.)
                residual('actor_risk',value,
                    lambda c,derivative=derivative:np.einsum('ni,nij->nj',derivative,c['sens'][:,:2]),
                    weights.get('risk',2))
            line_minimum=np.inf
            line_states=dense_states[1:]
            line_polygons=shapely.polygons(body_vertices(line_states,scene.ego.length,scene.ego.width)) if physical_lines else None
            line_count=len(line_states)
            node_indices=np.arange(self.substeps-1,line_count,self.substeps)
            intermediate_indices=np.flatnonzero((np.arange(line_count)+1)%self.substeps)
            for item in physical_lines.values():
                distance=shapely.distance(line_polygons,item['geometry'])
                contact=distance<=1e-8;signed=distance.copy()
                contact_partial=None
                if np.any(contact):
                    center_nearest=shapely.get_coordinates(shapely.get_point(shapely.shortest_line(item['geometry'],shapely.points(line_states[:,:2])),0))
                    offset=line_states[:,:2]-center_nearest;center_distance=np.linalg.norm(offset,axis=1);normal_line=offset/np.maximum(center_distance[:,None],1e-10)
                    c,si=np.cos(line_states[:,2]),np.sin(line_states[:,2]);along=normal_line[:,0]*c+normal_line[:,1]*si;across=-normal_line[:,0]*si+normal_line[:,1]*c
                    support=scene.ego.length/2*np.abs(along)+scene.ego.width/2*np.abs(across)
                    signed[contact]=np.minimum(center_distance[contact]-support[contact],0.)
                    contact_partial=np.zeros((line_count,4));contact_partial[contact,:2]=normal_line[contact]
                    contact_partial[contact,2]=(-scene.ego.length/2*np.sign(along)*across+scene.ego.width/2*np.sign(across)*along)[contact]
                # 候选验收只需真实值；见证点导数留到该候选真正进入下一次QP。
                cache={}
                def line_partial(geometry=item['geometry'],distance=distance,contact=contact,
                                 contact_partial=contact_partial,cache=cache):
                    if 'partial' not in cache:
                        witnesses=shapely.shortest_line(geometry,line_polygons)
                        remote=shapely.get_coordinates(shapely.get_point(witnesses,0));own=shapely.get_coordinates(shapely.get_point(witnesses,1))
                        normal_line=(own-remote)/np.maximum(distance[:,None],1e-10)
                        partial=np.zeros((line_count,4));partial[:,:2]=normal_line
                        arm=own-line_states[:,:2];partial[:,2]=-normal_line[:,0]*arm[:,1]+normal_line[:,1]*arm[:,0]
                        if contact_partial is not None:partial[contact]=contact_partial[contact]
                        cache['partial']=partial
                    return cache['partial']
                # 保留控制节点的原代价；段间物理子步也进入同一硬约束，
                # 不能只在最终拒绝它们，却让QP看不到修正方向。
                penalty('noncrossable_line_clearance',signed[node_indices]-clearance,
                        lambda c,partial=line_partial:np.einsum('ni,nij->nj',partial()[node_indices],c['sens']))
                if len(intermediate_indices):
                    rows.append(lambda c,partial=line_partial:np.einsum(
                        'ni,nij->nj',partial()[intermediate_indices],c['dense'][intermediate_indices]))
                    lower.append(clearance-signed[intermediate_indices])
                    upper.append(np.full(len(intermediate_indices),np.inf))
                    if merit_units is not None:
                        merit_units.append(np.full(len(intermediate_indices),scales['position_m']))
                line_minimum=min(line_minimum,float((signed-clearance).min()))
            if physical_lines:minima.append(line_minimum)
            if stop_local is not None:
                # 将完整矩形四角投影到同一导航参考线，转弯/偏航时不能用固定L/2代替车头。
                corner_s,_,corner_heading=project_polyline(vertices.reshape(-1,2),global_reference)
                corner_s=corner_s.reshape(n,4);corner_heading=corner_heading.reshape(n,4)
                front=np.argmax(corner_s,axis=1);row=np.arange(n)
                front_heading=corner_heading[row,front]
                front_tangent=np.stack((np.cos(front_heading),np.sin(front_heading)),axis=1)
                front_arm=vertices[row,front]-current[:,:2]
                front_partial=np.c_[front_tangent,-front_tangent[:,0]*front_arm[:,1]+front_tangent[:,1]*front_arm[:,0],np.zeros(n)]
                front_s=corner_s[row,front]
                front_partial[(front_s<=1e-9)|(front_s>=global_arc[-1]-1e-9)]=0.
                gap=stop_local-front_s
                penalty('yield_stop_line',gap+tolerance,lambda c:-np.einsum('ni,nij->nj',front_partial,c['sens']))
                minima.append(float(gap.min()))
            departure_raw=None
            if departure_center_local is not None:
                raw=departure_center_local-navigation_s
                margin=raw-tolerance
                departure_raw=float(np.min(raw))
                hard_row_minima['departure_entry_budget']=float(np.min(margin))
                rows.append(lambda c:-np.einsum('ni,nij->nj',navigation_tangent,c['sens'][:,:2])*navigation_interior[:,None])
                lower.append(-margin);upper.append(np.full(n,np.inf))
                if merit_units is not None:merit_units.append(np.full(n,scales['position_m']))
                minima.append(float(np.min(margin)))
            # 时域末端仍保留停车空间。车体前缘而非中心到障碍物的距离。
            terminal_margins=[]
            soft_follow_terminal=bool(np.isfinite(current_lead_rear[-1]))
            hard_follow_terminal=bool(np.isfinite(hard_current_lead_rear[-1]))
            if soft_follow_terminal or hard_follow_terminal:
                # Keep the original goal-derived penalty and its derivative.
                # Only the hard row/acceptance margin uses the verified ruler.
                soft_terminal_gap=(current_lead_rear[-1]-s[-1]-scene.ego.length/2-follow_gap
                    -max(0.,(current[-1,3]**2-current_lead_speed[-1]**2)/(2*terminal_braking))) if soft_follow_terminal else 0.
                terminal_gap=(hard_current_lead_rear[-1]-hard_current_s[-1]-scene.ego.length/2-follow_gap
                    -max(0.,(current[-1,3]**2-hard_current_lead_speed[-1]**2)/(2*terminal_braking))) if hard_follow_terminal else 1e6
                def terminal_follow_jac(c):
                    if not soft_follow_terminal:return np.zeros((1,2*n))
                    dv=current[-1,3]/terminal_braking if current[-1,3]>current_lead_speed[-1] else 0.
                    return (-c['sj'][-1]-dv*c['sens'][-1,3])[None,:]
                def hard_terminal_follow_jac(c):
                    if not hard_follow_terminal:return np.zeros((1,2*n))
                    dv=current[-1,3]/terminal_braking if current[-1,3]>hard_current_lead_speed[-1] else 0.
                    return (-hard_follow_jac(c)[-1]-dv*c['sens'][-1,3])[None,:]
                penalty('terminal_stopping',np.array([soft_terminal_gap]),terminal_follow_jac,
                    constraint_margin=np.array([terminal_gap]),constraint_jac=hard_terminal_follow_jac)
                terminal_margins.append(terminal_gap)
            if stop_local is not None:
                terminal_gap=float(gap[-1]-current[-1,3]**2/(2*terminal_braking))
                def terminal_line_jac(c):
                    return (-front_partial[-1]@c['sens'][-1]-current[-1,3]/terminal_braking*c['sens'][-1,3])[None,:]
                penalty('terminal_stopping',np.array([terminal_gap]),terminal_line_jac)
                terminal_margins.append(terminal_gap)
            if registered_execution_forbidden:
                # Source authority is independent of a particular rollout and
                # still fails when the official-response model is unavailable.
                hard_row_minima['registered_return_contract']=-1.
                rows.append(lambda c:np.zeros((1,n*2)))
                lower.append(np.array([1.]));upper.append(np.array([np.inf]))
            execution_response=(execution_engine.evaluate(states,is_brake=is_brake,
                stop_reference=fixed_hold_binding,controls=controls) if zero_stop_reference
                else execution_engine.evaluate(states,is_brake=is_brake)) if execution_engine is not None else None
            if execution_response is not None:
                # The reference still satisfies its original physical rows.
                # Add the actual official-controller response to this SAME QP;
                # no extra APF, changed weights or post-hoc brake selector.
                for index,name in enumerate(execution_response.names):
                    margin=float(execution_response.values[index])
                    key='interplan_execution_'+name
                    hard_row_minima[key]=margin
                    rows.append(lambda c,index=index,response=execution_response:
                        response.linearize(c['all'])[index:index+1])
                    lower.append(np.array([-margin]));upper.append(np.array([np.inf]))
            evaluations['geometry_seconds']+=time.perf_counter()-geometry_started
            # 进度属于导航，横向/航向跟踪属于局部参考，坐标用途不混用。
            progress=-float(weights.get('progress',1))*(navigation_s[-1]-(ego_s-start_arc))/scales['progress_m'];components['progress']=progress
            residual_vector=np.concatenate(residuals)
            objective=float(residual_vector@residual_vector+progress-goal_constant)
            for key in ('actor_risk','line_risk','goal_attraction','contour','heading'):components.setdefault(key,0.)
            metrics={name:value for name,value in zip(labels,minima)}
            # Keep legacy physical diagnostics, but every newly registered hard
            # row must also participate in nonlinear candidate acceptance.
            # Merely adding its QP row does not certify a warm/seed/line-search
            # rollout against that constraint.
            metrics.update({name:value for name,value in hard_row_minima.items() if name not in metrics})
            metrics['tracking_corridor']=float(tracking_margin.min())
            metrics['potential_domain']=float(domain_margin.min())
            if terminal_margins:metrics['terminal_stopping']=float(min(terminal_margins))
            control_margin=float(min(np.min(controls[:,0]-min_a),np.min(max_a-controls[:,0]),
                                     np.min(max_delta-np.abs(controls[:,1]))))
            metrics['control_box']=control_margin
            valid=(np.isfinite(states).all() and np.isfinite(controls).all() and minima[1]>=-1e-8
                   and control_margin>=-1e-8 and np.isfinite(objective))
            execution_constraints=None
            if navsim:
                projected_controls,execution_constraints=execution_projection(controls)
                execution_constraints.update(
                    control_projection_residual=float(np.max(np.abs(projected_controls-controls))),
                    jerk_limit_mps3=max_jerk,steering_rate_limit_radps=max_rate,
                    lateral_acceleration_limit_mps2=max_lat,
                    within_nominal_limits=all(metrics[key]>=-1e-8 for key in
                        ('nonnegative_speed','control_box','jerk','steering_rate','lateral_acceleration')),
                    minimum_by_group={key:metrics[key] for key in ('nonnegative_speed','control_box',
                        'jerk','steering_rate','lateral_acceleration')})
                valid=bool(valid and execution_constraints['control_projection_residual']<=1e-8)
            dense=dense_check(controls,dense_states,targets=targets)
            constrained_minima={key:value for key,value in metrics.items()
                if key!='tracking_corridor' or (not is_brake and not soft_tracking)}
            physical_minima={key:value for key,value in constrained_minima.items()
                if key not in ('registered_return_contract','interplan_execution_registered_return_contract')}
            physical_safety=(all(initial_safety.values()) and all(value>=-(0. if key=='borrowing_source_return_deadline' else speed_tolerance if key in ('speed_limit','navigation_preparation_speed','borrowing_speed_lower','borrowing_speed_upper') else tolerance) for key,value in physical_minima.items())
                             and dense['valid']
                             and bool(domain_inside.all()) and field_invalid==0
                             and (goal_evidence is None or goal_evidence['potential_valid'])
                             and bool(np.all(shapely.covers(accepted_road,polygons))))
            safety_feasible=bool(physical_safety and not registered_execution_forbidden)
            if execution_response is not None:safety_feasible=bool(safety_feasible and execution_response.feasible)
            lower_values=np.concatenate(lower);upper_values=np.concatenate(upper)
            hard_bounds_satisfied=bool(np.all(lower_values<=tolerance) and np.all(upper_values>=-tolerance))
            if navsim and audit_only:
                # Diagnostics must not call an initialization safe when it
                # misses an actual hard recovery margin. This flag never
                # changes the audit-only candidate ordering or control output.
                safety_feasible=bool(safety_feasible and hard_bounds_satisfied)
            maneuver_feasible=bool(not is_brake and all(value>=-(speed_tolerance if 'speed' in key else tolerance)
                for key,value in constrained_minima.items() if key.startswith('borrowing_')))
            result=dict(states=states,controls=controls.copy(),objective=objective,components=components,
                lower=lower_values,upper=upper_values,minima=metrics,valid=bool(valid),polygons=polygons,
                same_qp_hard_bounds_satisfied=hard_bounds_satisfied,
                complete_footprint_road_min_m=None if fullbody_road_gap is None else float(fullbody_road_gap.min()),
                complete_footprint_recovery_margin_min_m=None if fullbody_road_gap is None else float((fullbody_road_gap-road_hard_margin[1:]).min()),
                following_headway_minimum=(float(np.min(headway_margin)) if np.isfinite(headway_margin).any() else None),
                following_channel=(None if trajectory_leads is None else dict(
                    policy='candidate_body_stationary_release',lead_ids=trajectory_leads['lead_ids'],
                    released_stationary_ids_per_step=trajectory_leads['released_stationary_ids_per_step'])),
                hard_following_channel=(None if hard_trajectory_leads is None else dict(
                    policy=hard_follow_chart_evidence['policy'],lead_ids=hard_trajectory_leads['lead_ids'],
                    released_stationary_ids_per_step=hard_trajectory_leads['released_stationary_ids_per_step'])),
                safety_feasible=bool(safety_feasible),maneuver_feasible=maneuver_feasible,
                dense_validation=dense,is_brake=bool(is_brake),
                execution_constraints=execution_constraints,
                interplan_execution_candidate=execution_response,
                violation=max(0.,-min(constrained_minima.values()),-control_margin),goal_evidence=goal_evidence,
                potential_invalid_samples=field_invalid)
            if registered_execution_forbidden:
                response_physical=(execution_response.physical_feasible_without_registered_contract
                    if execution_response is not None else True)
                response_deficit=(execution_response.physical_violation_without_registered_contract
                    if execution_response is not None else 0.)
                result.update(physical_safety_for_minimum_risk=bool(physical_safety and response_physical),
                    minimum_risk_response_available=response_deficit is not None,
                    physical_violation_for_minimum_risk=max(0.,-min(physical_minima.values()),-control_margin,
                        *([] if response_deficit is None else [response_deficit])))
            def linearize():
                linearization_started=time.perf_counter();evaluations['linearizations']+=1
                sensitivity=self.dynamics.sensitivity(controls,initial)
                sens=sensitivity[1:]
                sj=np.einsum('ni,nij->nj',s_tangent,sens[:,:2])
                sj[~s_interior]=0.
                context={'all':sensitivity,'sens':sens,'sj':sj}
                if physical_lines and len(intermediate_indices):
                    context['dense']=self.dynamics.dense_sensitivity(controls,initial)[1:]
                jacobian=np.vstack([(jac(context) if callable(jac) else np.asarray(jac))*factor for jac,factor in jacobians])
                navigation_jac=navigation_tangent[-1]@sens[-1,:2] if navigation_interior[-1] else np.zeros(2*n)
                gradient_extra=-float(weights.get('progress',1))*navigation_jac/scales['progress_m']
                value=dict(hessian=2*jacobian.T@jacobian+np.eye(2*n)*float(p.get('sqp_regularization',1e-4)),
                           gradient=2*jacobian.T@residual_vector+gradient_extra,
                           matrix=np.vstack([row(context) if callable(row) else row for row in rows]))
                evaluations['linearization_seconds']+=time.perf_counter()-linearization_started
                return value
            result['linearize']=linearize
            result['departure_center_raw_margin_m']=departure_raw
            if merit_units is not None:
                units=np.concatenate(merit_units)
                if units.shape!=result['lower'].shape or not np.all(np.isfinite(units)&(units>0.)):
                    raise ValueError('MPC硬约束merit归一化与当前QP行不一致')
                result['merit_unit_scales']=units
                result['merit_violation']=float(np.sum((np.maximum(result['lower'],0.)+
                    np.maximum(-result['upper'],0.))/units))/n
            evaluations['value_seconds']+=time.perf_counter()-value_started
            return result

        solver_started=time.perf_counter();budget=float(p.get('cold_start_budget_s',.5) if cold_start else p.get('solver_wall_budget_s',.1));deadline=started+budget
        def braking_setup():
            brake_reference=global_reference
            lane_table={lane.id:lane for lane in scene.lanes}
            own=None if navsim else self.references._lane(scene,lane_table)
            if own is not None:
                # 交叉口几何最近标签可能是直行连接段。制动仍沿已知导航
                # 相容中心延伸，不能突然跟随错误分支，也不继承VLM目标。
                brake_reference=clean_polyline(world_to_ego(
                    self.references._continuation(scene,own,lane_table),origin,angle))
            brake_arc=polyline_lengths(brake_reference)
            brake_tangents=np.unwrap(np.arctan2(np.gradient(brake_reference[:,1]),np.gradient(brake_reference[:,0])))
            brake_curvature=np.gradient(brake_tangents,brake_arc+np.arange(len(brake_arc))*1e-9)
            return brake_reference,brake_arc,brake_tangents,brake_curvature

        first_control_scope=bool(fixed_hold_chart is not None and native_hold_bound
            and execution_engine is not None and execution_engine.enabled
            and execution_engine.borrowing is None and not registered_execution_forbidden)
        def zero_stop_supported(engine):
            if not first_control_scope or n!=30 or n*dt!=3.:return False
            from .interplan_execution import _current
            from .interplan_execution_constraints import zero_reference_stop_reserve
            rear_state,vehicle,*_=_current(getattr(engine,'modelled_start',engine.actual),engine.profile)
            return zero_reference_stop_reserve(rear_state,vehicle,engine.profile,dt,
                reference_zero_verified=True)['supported']
        def first_control_contingency(value):
            """One postsolve publishable C4 check; no new QP row or recursion."""
            if (not first_control_scope or not value['valid'] or not value['safety_feasible']
                    or 'first_control_contingency' in value):return value
            evidence=dict(schema='interplan-first-control-backup-1',source_frame_id=scene.frame_id,
                source_time=float(scene.time),modelled_start_offset_s=dt,available=False,
                published_steps=n,published_horizon_s=n*dt,terminal_follow_anchor_s=(n+1)*dt,
                policy='single_original_constant_service_core_reference;all_original_terms',
                postsolve_only=True,new_QP_constraints=False,infinite_recursive_claim=False)
            response=value.get('interplan_execution_candidate')
            if response is None or response.engine is not execution_engine:
                evidence['reason']='original_source_response_unavailable'
            elif borrowing_timing is not None or preparation_upper is not None:
                evidence['reason']='timed_maneuver_not_supported_by_source_holding_backup'
            else:
                modelled=execution_engine.after_first_control(response)
                if modelled is None:
                    evidence['reason']='original_prediction_does_not_cover_first_control_plus_horizon'
                else:
                    backup_engine,mapped=modelled
                    future_initial=np.r_[world_to_ego(mapped['position'][None,:],origin,angle)[0],
                        mapped['heading']-angle,np.linalg.norm(mapped['velocity'])]
                    future_targets,future_projections,_,_=prediction_tables(dt)
                    future_s0=float(_path_projection(future_initial[None,:2],reference)[0][0])
                    future_following=following_tables(future_targets,future_initial,future_s0,following_data)
                    _,future_safety=initial_checks(future_initial,future_targets,float(future_initial[3]))
                    # A prediction may not erase a source-frame rule violation.
                    future_safety={key:bool(future_safety.get(key,False) and initial_safety.get(key,False))
                        for key in set(future_safety)|set(initial_safety)}
                    inputs=dict(actual_evaluation,initial=future_initial,speed=float(future_initial[3]),
                        previous_control=mapped['previous_control'],local_s0=future_s0,
                        targets=future_targets,source_projections=future_projections,
                        initial_safety=future_safety,execution_engine=backup_engine)
                    for key in ('lead_rear','lead_speed','following_candidates','hard_following_candidates','hard_s0'):
                        inputs[key]=future_following[key]
                    guide,arc,hd,kappa=braking_setup()
                    commands,conflicts=_brake_controls(future_initial,mapped['previous_control'],guide,arc,hd,kappa,
                        n=n,dt=dt,length=scene.ego.length,wheelbase=wheelbase,rear=rear,axle_ratio=axle_ratio,
                        min_a=min_a,max_a=max_a,max_delta=max_delta,max_jerk=max_jerk,max_rate=max_rate,
                        substeps=self.substeps,deceleration=min(braking,-min_a),follow_lane=True,constant_service=True)
                    # Calling the value function does not call this postfilter.
                    backup=terms(commands,is_brake=True,evaluation=inputs,
                        zero_stop_reference=zero_stop_supported(backup_engine))
                    available=bool(not conflicts and backup['valid'] and backup['safety_feasible']
                        and backup['same_qp_hard_bounds_satisfied'] and backup['dense_validation']['valid'])
                    evidence.update(available=available,reason=None if available else 'first_control_backup_infeasible',
                        nominal_minimum_by_group=backup['minima'],
                        controlled_minimum_by_group=backup['interplan_execution_candidate'].minima,
                        backup_controller_reference_policy=('qualified_source_desired_zero_velocity_rear_pose'
                            if getattr(backup['interplan_execution_candidate'],'stop_reference',False)
                            else 'original_nominal_C4_reference'),
                        closed_zero_reference=getattr(backup['interplan_execution_candidate'],'stop_reference',False),
                        initial_source_obligations_retained=True,release_conflicts=conflicts,
                        original_prediction_horizon_s=float(predictions.times[-1]))
            checked=dict(value,first_control_contingency=evidence)
            # Preserve current physical risk ordering if this extra certificate
            # fails; the final safety/mode still includes the new condition.
            checked.setdefault('physical_safety_for_minimum_risk',value['safety_feasible'])
            checked['safety_feasible']=bool(value['safety_feasible'] and evidence['available'])
            return checked

        def preference(value):
            if audit_only:
                # Keep collision, road, rule and control terms/linearized
                # constraints in MPC. Independent nonlinear audits describe the
                # finite optimizer candidate without acting as another planner.
                return (not value['valid'],value['objective'])
            # 正常安全解永远优于低成本不安全解；不可行名义点只用于寻找可行改进。
            return (not value['safety_feasible'],0. if value['safety_feasible'] else value['violation'],value['objective'])
        merit_penalty=1.;merit_updates=[]
        def inner_merit(value):
            return value['objective']+merit_penalty*value['merit_violation']
        def inner_preference(value):
            # Globalize this same constrained MPC, rather than consulting an
            # independent safety audit. A hard-feasibility repair can increase
            # the raw tracking/progress cost and still be an improving step.
            return (not value['valid'],inner_merit(value)) if navsim and audit_only else preference(value)
        qp_before=(self.qp.cache_builds,self.qp.cache_hits,self.qp.setup_seconds)
        statuses=[];last=None;initial_diagnostics=[];qp_seconds=0.;iterations=0
        last_qp_nominal=None;last_qp_origin=None
        initial_borrowing_candidates=[]
        nominal=terms(controls)
        nominal_source='shifted_previous' if warm else 'navigation_seed'
        def record_initial(value,source):
            initial_diagnostics.append({'source':source,'minimum':min(value['minima'].values()),
                'minimum_by_group':value['minima'],'cost':value['objective'],'cost_terms':value['components']})
            if borrowing_contract is not None and not borrowing_contract.get('already_committed',False):
                initial_borrowing_candidates.append((source,value))
        record_initial(nominal,nominal_source)
        motion_seed_evidence=dict(eligible=False,evaluated=False,selected=False,
            policy='same_maneuver_selected_controls_fresh_current_frame_evaluation',
            old_safety_reused=False)
        if (borrowing_contract is not None and borrowing_contract.get('motion_witness')
                and borrowing_contract.get('active') and borrowing_contract.get('gap_accepted')
                and not _brake_only):
            # Numerical/semantic revision within the SAME physical maneuver
            # must not erase a useful causal control
            # initialization. This is only a new full-horizon candidate: even
            # the unchanged prefix is reintegrated and checked against ALL
            # current constraints; an appended tail has no old certificate.
            from .borrowing_motion import selected_motion_prefix
            motion_seed_evidence['eligible']=True
            motion=selected_motion_prefix(scene,borrowing_contract.get('motion_witness'),self.config)
            if motion is not None:
                suffix=np.asarray(motion['used_controls'],float)
                fresh_tail_steps=max(0,n-len(suffix))
                candidate_controls=np.vstack((suffix[:n],np.repeat(suffix[-1:],fresh_tail_steps,axis=0)))
                candidate=terms(project(candidate_controls))
                record_initial(candidate,'causal_selected_motion_seed')
                motion_seed_evidence.update(evaluated=True,
                    witness_source_frame_id=motion['witness_source_frame_id'],
                    witness_source_time=motion['witness_source_time'],
                    start_segment_index=motion['start_segment_index'],
                    witnessed_control_steps=min(n,len(suffix)),new_candidate_tail_steps=fresh_tail_steps,
                    source_bound=True,current_safety_feasible=bool(candidate['safety_feasible']),
                    current_maneuver_feasible=bool(candidate['maneuver_feasible']),
                    minimum_by_group=candidate['minima'],cost=candidate['objective'])
                if (candidate['valid'] and candidate['safety_feasible']
                        and preference(candidate)<preference(nominal)):
                    nominal,nominal_source=candidate,'causal_selected_motion_seed'
                    controls=nominal['controls']
                    motion_seed_evidence['selected']=True
        initial_warm_recovery={'enabled':bool(p.get('warm_start_initial_recovery',False)),
            'evaluated':False,'selected':False,'policy':'same_objective_feasible_forward_seed_before_QP'}
        if (initial_warm_recovery['enabled'] and warm and not _brake_only and stop_local is None
                and speed<float(p.get('warm_start_recovery_speed_mps',.3))
                and float(controls[0,0])<=.05
                and float(nominal['states'][-1,3])>speed+.5):
            # A receding near-stop warm start can postpone its acceleration to
            # the horizon tail indefinitely. Compare the same MPC's forward
            # seed before the QP consumes the budget, using all real constraints
            # and the unchanged objective. A blocked seed never overrides a
            # feasible warm candidate simply because it moves further.
            forward=terms(project(seed()));record_initial(forward,'low_speed_forward_seed')
            initial_warm_recovery.update(evaluated=True,forward_safety_feasible=forward['safety_feasible'],
                forward_cost=forward['objective'],warm_cost=nominal['objective'])
            if forward['valid'] and forward['safety_feasible'] and preference(forward)<preference(nominal):
                nominal,nominal_source=forward,'low_speed_forward_seed'
                controls=nominal['controls']
                initial_warm_recovery['selected']=True
        borrowing_initialization=dict(eligible=False,evaluated=False,selected=False,
            policy='existing_reachable_acceleration_envelope_midpoint_same_MPC_constraints')
        if (self.config.get('platform')=='interplan' and not _brake_only
                and borrowing_contract is not None and borrowing_contract.get('active')
                and borrowing_contract.get('gap_accepted')
                and not borrowing_contract.get('already_committed',False)
                and borrowing_timing is not None and borrowing_timing['feasible']
                and not nominal['safety_feasible']):
            # A speed-error seed can sit on the declared upper envelope while
            # the fixed official preview controller slightly overshoots it.
            # Compare one interior reachable profile, keeping the same lateral
            # construction, control projection, objective and hard constraints.
            midpoint=.5*(np.asarray(borrowing_seed_timing['lower_a'],float)
                +np.asarray(borrowing_seed_timing['upper_a'],float))
            candidate=terms(project(seed(acceleration_profile=midpoint)))
            record_initial(candidate,'borrowing_timing_midpoint_seed')
            borrowing_initialization.update(eligible=True,evaluated=True,
                source='borrowing_timing_midpoint_seed',
                current_safety_feasible=bool(candidate['safety_feasible']),
                current_maneuver_feasible=bool(candidate['maneuver_feasible']),
                minimum_by_group=candidate['minima'],cost=candidate['objective'])
            if candidate['valid'] and preference(candidate)<preference(nominal):
                nominal,nominal_source=candidate,'borrowing_timing_midpoint_seed'
                controls=nominal['controls'];borrowing_initialization['selected']=True
        observed_borrowing=scene.diagnostics.get('interplan_borrowing_observed_state')
        native_borrowing=(observed_borrowing.get('state',{})
            if isinstance(observed_borrowing,dict) else {})
        native_registration=(native_borrowing.get('registration',{})
            if isinstance(native_borrowing,dict) else {})
        registered_source=bool(isinstance(observed_borrowing,dict)
            and observed_borrowing.get('frame_id')==scene.frame_id
            and observed_borrowing.get('time')==scene.time
            and isinstance(native_borrowing,dict) and native_borrowing.get('committed') is True
            and native_borrowing.get('active') is True
            and not native_borrowing.get('observed_return_complete')
            and not native_borrowing.get('cancelled')
            and isinstance(native_registration,dict) and native_registration.get('maneuver_id')
            and borrowing_contract is not None
            and native_registration.get('maneuver_id')==borrowing_contract.get('registration',{}).get('maneuver_id'))
        registered_borrowing_initialization=dict(eligible=False,evaluated=False,selected=False,
            registered_source_verified=registered_source,
            policy='registered_reachable_acceleration_upper_envelope_same_MPC_constraints')
        registered_borrowing_failed_candidate=None
        if (self.config.get('platform')=='interplan' and not _brake_only
                and registered_source and borrowing_contract.get('already_committed') is True
                and borrowing_contract.get('active') and borrowing_contract.get('gap_accepted')
                and not any(borrowing_contract.get(key) for key in
                    ('early_return','recovery_only','cancelled','completed'))
                and borrowing_timing is not None and borrowing_timing['feasible']
                and not nominal['safety_feasible']):
            # A registered maneuver can have an admissible accelerating prefix
            # even when a speed-error seed and the old selected controls lag
            # its lower schedule. Recheck one existing upper-profile seed;
            # neither the native permit nor any execution bound is renewed.
            candidate=terms(project(seed(acceleration_profile=np.asarray(borrowing_seed_timing['upper_a'],float))))
            if not candidate['safety_feasible']:registered_borrowing_failed_candidate=candidate
            record_initial(candidate,'registered_borrowing_timing_upper_seed')
            registered_borrowing_initialization.update(eligible=True,evaluated=True,
                source='registered_borrowing_timing_upper_seed',
                current_safety_feasible=bool(candidate['safety_feasible']),
                current_maneuver_feasible=bool(candidate['maneuver_feasible']),
                minimum_by_group=candidate['minima'],cost=candidate['objective'])
            if candidate['valid'] and preference(candidate)<preference(nominal):
                nominal,nominal_source=candidate,'registered_borrowing_timing_upper_seed'
                controls=nominal['controls'];registered_borrowing_initialization['selected']=True
            if not nominal['safety_feasible']:
                # The fixed official preview can undershoot the slow ramp or
                # slightly overshoot a cap-following seed. Compare a finite
                # set inside the SAME current reachable acceleration envelope;
                # none of these numerical guesses changes the frozen clock,
                # registered map area, objective, or execution constraints.
                extra=[]
                for fraction,label in ((0.,'lower'),(.5,'midpoint'),(.75,'three_quarter')):
                    profile=((1.-fraction)*np.asarray(borrowing_seed_timing['lower_a'],float)
                        +fraction*np.asarray(borrowing_seed_timing['upper_a'],float))
                    candidate=terms(project(seed(acceleration_profile=profile)))
                    source='registered_borrowing_timing_'+label+'_seed'
                    record_initial(candidate,source)
                    extra.append(dict(source=source,upper_fraction=fraction,valid=bool(candidate['valid']),
                        safety_feasible=bool(candidate['safety_feasible']),maneuver_feasible=bool(candidate['maneuver_feasible']),
                        minimum_by_group=candidate['minima'],cost=candidate['objective']))
                    if candidate['valid'] and preference(candidate)<preference(nominal):
                        nominal,nominal_source=candidate,source
                        controls=nominal['controls'];registered_borrowing_initialization['selected']=True
                registered_borrowing_initialization.update(additional_candidates=extra,
                    selected_initialization_source=nominal_source,
                    additional_policy='finite_lower_midpoint_three_quarter_current_envelope;all_original_terms_and_budget')
        warm_navigation_recovery=None;warm_navigation_candidate=None
        if self.config.get('platform')=='interplan':
            bound_execution=bool(execution_engine is not None and execution_engine.enabled)
            staging_warm=bool(source_staging_chart is not None and holding_applies and source_staging
                and departure_center_local is not None and stop_local is not None
                and staging_stop_bound and departure_hold.get('usable_for_staging') is True
                and departure_hold.get('source_near_gate') is False and not departure_hold.get('past_holding_gate')
                and rule_stop_s is None
                and all(native_hold.get(key) is None or native_hold.get(key) is False
                    for key in ('active','committed','already_committed'))
                and native_hold.get('phase')!='expired')
            ordinary_warm=bool(bound_execution and warm and nominal_source=='shifted_previous' and not _brake_only
                and borrowing_contract is None and not source_contract_status['retain_registered_geometry']
                and mandatory_selection is None and not selection.diagnostics.get('maneuver_active')
                and ((stop_local is None and departure_center_local is None) or staging_warm)
                and not scene.rules.get('must_wait',False)
                and nominal['valid'] and nominal['safety_feasible'])
            terminal_speed=None;forward_target=None;eligible=False
            if ordinary_warm:
                terminal_speed=float(nominal['states'][-1,3])
                if terminal_speed<=speed:
                    current_follow_speed=float(following_speed(np.array([local_s0]),np.array([0]))[0][0])
                    forward_target=min(max_speed,float(np.interp(local_s0,reference_arc,speed_profile)),current_follow_speed)
                    eligible=bool(forward_target>speed)
            warm_navigation_recovery=dict(eligible=eligible,evaluated=False,selected=False,
                policy='single_fixed_quarter_navigation_control_seed_same_objective_and_all_constraints',
                mix_fraction=.25,shares_original_wall_budget=True,
                qualified_source_staging=staging_warm,
                official_execution_bound=bound_execution,reference_speed_mps=forward_target,
                observed_speed_mps=float(speed),warm_terminal_speed_mps=terminal_speed)
            if eligible:
                # A safe braking warm start must not be the sole numerical
                # guess when the unchanged reference still requests forward
                # travel. Raw navigation is only a control-seed direction;
                # this one conservative blend is freshly rolled out and
                # reviewed by the same nominal/official-response/stop-tail
                # constraints. No old safety certificate is reused.
                navigation_controls=project(seed())
                warm_navigation_candidate=terms(project(.75*nominal['controls']+.25*navigation_controls))
                candidate=warm_navigation_candidate
                record_initial(candidate,'interplan_forward_warm_mix_seed')
                warm_navigation_recovery.update(evaluated=True,warm_cost=nominal['objective'],
                    candidate_cost=candidate['objective'],candidate_valid=bool(candidate['valid']),
                    candidate_safety_feasible=bool(candidate['safety_feasible']))
                if (candidate['valid'] and candidate['safety_feasible']
                        and candidate['objective']<nominal['objective']):
                    nominal,nominal_source=candidate,'interplan_forward_warm_mix_seed'
                    controls=nominal['controls'];warm_navigation_recovery['selected']=True
        initial_reselection={'evaluated':False,'selected':False}
        if not nominal['valid'] or (not audit_only and not nominal['safety_feasible']):
            initial_reselection.update(evaluated=True,original_violation=nominal['violation'])
            alternatives=[(nominal_source,nominal)]
            if warm:
                navigation=terms(project(seed()));record_initial(navigation,'navigation_seed')
                alternatives.append(('navigation_seed',navigation))
            # 风险较高时比较同一MPC的减速初值；每条均在本帧重新积分、验收并计价。
            if not any(value['safety_feasible'] for _,value in alternatives):
                slower=terms(project(seed(0.)));record_initial(slower,'braking_navigation_seed')
                alternatives.append(('braking_navigation_seed',slower))
            feasible=[item for item in alternatives if item[1]['valid']]
            if not feasible:
                raise ValueError('MPC输入或初值包含非法数值，无法形成有界控制轨迹')
            chosen=min(feasible,key=lambda item:preference(item[1]))
            initial_reselection.update(selected=chosen[0]!=nominal_source,selected_source=chosen[0],
                selected_violation=chosen[1]['violation'],selected_executable=chosen[1]['valid'],
                selected_safety_feasible=chosen[1]['safety_feasible'])
            nominal_source,nominal=chosen;controls=nominal['controls']
        initial_guess_source=nominal_source
        if not nominal['valid']:
            raise ValueError('MPC当前帧初值未通过动力学与控制边界验收')
        # 优化未改进、未收敛或超时都不会丢掉当前帧已经重新验收的控制轨迹。
        nominal['initialization_source']=nominal_source
        nominal['candidate_source']='validated_current_initialization'
        accepted=nominal
        restoration={'eligible':False,'source':None}
        if (not _brake_only and active_goal is None and seed_connections and
                domain_evidence.get('current_lane_association') and initial_reselection['evaluated']):
            # 制动是可执行后备，不必同时成为SQP的线性化点。零速制动点
            # 的横纵耦合灵敏度会退化，难以修正连接上几厘米的跟踪偏差。
            # 仅用已验证导航连接的有限前进初值做原SQP可行性恢复；
            # accepted始终独立保留验收后的后备，未验收初值绝不执行。
            forward=[item for item in alternatives if item[0]=='navigation_seed' and
                     item[1]['valid'] and not item[1]['safety_feasible']]
            if forward and accepted['safety_feasible']:
                nominal_source,nominal=forward[0]
                controls=nominal['controls']
                nominal['initialization_source']=nominal_source
                nominal['candidate_source']='initialization_restoration_only'
                restoration.update(eligible=True,source=nominal_source)
        trust=np.tile([float(p.get('sqp_trust_acceleration_mps2',1.5)),float(p.get('sqp_trust_steering_rad',.15))],n)
        last_iteration_seconds=0.;iteration_history=[];termination='iteration_limit'
        failed_qp_reseed={'policy':'same_objective_once_after_first_qp_residual',
            'eligible':bool(audit_only and not _brake_only),'evaluated':False,'selected':False,
            'maximum_restarts':1,'restart_count':0,'safety_audits_used_for_selection':False,
            'shares_original_wall_budget':True,'candidates':[],
            'reduced_navigation_speed_scales':[.25,.5,.75] if navsim and audit_only else [],
            'duplicate_initializations_skipped':[]}
        qp_trust_recovery={'eligible':bool(navsim and audit_only and not _brake_only),
            'attempted':False,'accepted_linear_step':False,'maximum_retries':1,
            'policy':'retry_failed_linearization_with_original_physical_control_box',
            'physical_limits_unchanged':True,'residual_gate_unchanged':True,
            'shares_original_wall_budget':True}
        recovery_speed=float(p.get('warm_start_recovery_speed_mps',.3))
        recovery={'eligible':bool(warm and stop_local is None and speed<recovery_speed),
                  'speed_threshold_mps':recovery_speed,'evaluated':False,'selected':False}
        pending_recovery_qp=None
        for iteration in range(0 if _brake_only else int(p.get('solver_max_iterations',4))):
            # 至少尝试一次QP；随后预算到期即返回已验收的本帧最佳候选。
            if iteration and time.perf_counter()>=deadline:
                termination='wall_budget';break
            if accepted is not None and iteration and time.perf_counter()+last_iteration_seconds*1.3+.002>=deadline:
                termination='predicted_wall_budget';break
            iteration_started=time.perf_counter()
            if 'linearize' in nominal:nominal.update(nominal.pop('linearize')())
            low=np.maximum(np.tile([min_a,-max_delta],n)-controls.ravel(),-trust)
            high=np.minimum(np.tile([max_a,max_delta],n)-controls.ravel(),trust)
            try:
                if pending_recovery_qp is not None:
                    step,status,qp_diagnostics,duals=pending_recovery_qp
                    success=True;spent=0.;status='reseed_cached:'+status
                    self.qp.last_diagnostics=qp_diagnostics
                    self.qp.last_unscaled_duals=duals
                    pending_recovery_qp=None
                else:
                    last_qp_nominal=nominal
                    last_qp_origin=dict(iteration=iteration+1,call='main_linearization')
                    step,success,status,spent=self.qp.solve(nominal['hessian'],nominal['gradient'],nominal['matrix'],nominal['lower'],nominal['upper'],low,high)
            except (RuntimeError,np.linalg.LinAlgError) as exc:
                statuses.append(f'QP数值异常：{type(exc).__name__}: {exc}')
                termination='qp_failure';break
            statuses.append(status);qp_seconds+=spent;iterations+=1
            if (qp_trust_recovery['eligible'] and not qp_trust_recovery['attempted']
                    and (not success or not np.all(np.isfinite(step)))):
                remaining=deadline-time.perf_counter()
                qp_trust_recovery['remaining_budget_before_s']=max(0.,remaining)
                if remaining>max(.02,spent*1.3+.002):
                    # The trust box can make a geometrically feasible QP
                    # inconsistent. Retry that same linearization once inside
                    # the true control box; all original QP rows remain active.
                    # Candidate rollout/project/line-search remains unchanged.
                    wide_low=np.tile([min_a,-max_delta],n)-controls.ravel()
                    wide_high=np.tile([max_a,max_delta],n)-controls.ravel()
                    qp_trust_recovery.update(attempted=True,original_status=status,
                        original_residuals=dict(getattr(self.qp,'last_diagnostics',{})))
                    try:
                        last_qp_nominal=nominal
                        last_qp_origin=dict(iteration=iteration+1,call='physical_box_retry_same_linearization')
                        retry_step,retry_ok,retry_status,retry_spent=self.qp.solve(
                            nominal['hessian'],nominal['gradient'],nominal['matrix'],
                            nominal['lower'],nominal['upper'],wide_low,wide_high)
                        statuses.append('physical_box_retry:'+retry_status);qp_seconds+=retry_spent
                        qp_trust_recovery.update(retry_status=retry_status,retry_seconds=retry_spent,
                            retry_residuals=dict(getattr(self.qp,'last_diagnostics',{})))
                        if retry_ok and np.all(np.isfinite(retry_step)):
                            step,success,status=retry_step,True,retry_status
                            qp_trust_recovery['accepted_linear_step']=True
                    except (RuntimeError,np.linalg.LinAlgError) as exc:
                        qp_trust_recovery['error']=type(exc).__name__
                    qp_trust_recovery['remaining_budget_after_s']=max(0.,deadline-time.perf_counter())
                else:
                    qp_trust_recovery['reason']='insufficient_original_wall_budget'
            if not success or not np.all(np.isfinite(step)):
                if (audit_only and iteration==0 and not success
                        and getattr(self.qp,'last_diagnostics',{}).get('candidate_eligible') is False
                        and status in ('maximum iterations reached','solved inaccurate')):
                    failed_qp_reseed.update(trigger_status=status,
                        trigger_qp_residuals=dict(self.qp.last_diagnostics),
                        remaining_budget_before_s=max(0.,deadline-time.perf_counter()))
                    if time.perf_counter()<deadline:
                        # Reuse existing MPC initializations at the same source
                        # frame and objective. This is neither an audit veto nor
                        # a separate braking planner; a seed may still be unsafe.
                        failed_qp_reseed['evaluated']=True
                        alternatives=[(nominal_source,accepted)]
                        seeds=([('navigation_seed',1.)] if warm else [])
                        seeds.append(('braking_navigation_seed',0.))
                        if navsim:
                            # Front conflicts and a following vehicle can make
                            # both cruise and full stopping bad initializations.
                            # Compare a bounded set of intermediate speeds in
                            # this very MPC objective and original time budget.
                            seeds.extend(('reduced_speed_navigation_seed_'+str(int(scale*100)),scale)
                                         for scale in (.25,.5,.75))
                        for source,scale in seeds:
                            if time.perf_counter()>=deadline:break
                            candidate_controls=project(seed(scale))
                            if any(np.array_equal(candidate_controls,item['controls']) for _,item in alternatives):
                                failed_qp_reseed['duplicate_initializations_skipped'].append(source)
                                continue
                            value=terms(candidate_controls);record_initial(value,source+'_after_rejected_qp')
                            alternatives.append((source+'_after_rejected_qp',value))
                        failed_qp_reseed['candidates']=[dict(source=source,
                            objective=float(value['objective']),valid_control=bool(value['valid']))
                            for source,value in alternatives]
                        feasible=[item for item in alternatives if item[1]['valid']]
                        if feasible:
                            source,value=min(feasible,key=lambda item:preference(item[1]))
                            if preference(value)<preference(accepted):
                                failed_qp_reseed.update(selected=True,restart_count=1,selected_source=source,
                                    original_objective=float(accepted['objective']),
                                    selected_seed_objective=float(value['objective']),
                                    selection_reason='lower_same_mpc_objective_with_valid_controls')
                                nominal_source=source;controls=value['controls'];nominal=value;accepted=value
                                value['initialization_source']=source
                                value['candidate_source']='objective_reseed_initialization'
                                failed_qp_reseed['remaining_budget_after_s']=max(0.,deadline-time.perf_counter())
                                if iteration+1<int(p.get('solver_max_iterations',4)) and time.perf_counter()<deadline:
                                    failed_qp_reseed['continued_sqp']=True
                                    continue
                                failed_qp_reseed['continued_sqp']=False
                            else:
                                failed_qp_reseed['selection_reason']='no_lower_objective_valid_seed'
                                if navsim and iteration+1<int(p.get('solver_max_iterations',4)):
                                    # An initially more expensive seed can have
                                    # a feasible linearization. Probe at most
                                    # two existing seeds, leaving the accepted
                                    # trajectory untouched until optimization.
                                    probes=[]
                                    for probe_source,probe in sorted(feasible,key=lambda item:preference(item[1])):
                                        if probe is accepted or np.array_equal(probe['controls'],accepted['controls']):continue
                                        if len(probes)>=2:break
                                        average_linear=evaluations['linearization_seconds']/max(1,evaluations['linearizations'])
                                        if deadline-time.perf_counter()<=max(.02,average_linear*1.3+spent*1.3+.002):break
                                        if 'linearize' in probe:probe.update(probe.pop('linearize')())
                                        probe_low=np.tile([min_a,-max_delta],n)-probe['controls'].ravel()
                                        probe_high=np.tile([max_a,max_delta],n)-probe['controls'].ravel()
                                        try:
                                            last_qp_nominal=probe
                                            last_qp_origin=dict(iteration=iteration+1,call='alternative_initialization_probe',source=probe_source)
                                            ps,ok,why,seconds=self.qp.solve(probe['hessian'],probe['gradient'],
                                                probe['matrix'],probe['lower'],probe['upper'],probe_low,probe_high)
                                            qp_seconds+=seconds
                                            probes.append(dict(source=probe_source,raw_objective=float(probe['objective']),
                                                qp_status=why,eligible=bool(ok),qp_seconds=seconds,
                                                qp_residuals=dict(getattr(self.qp,'last_diagnostics',{}))))
                                            if ok and np.isfinite(ps).all():
                                                nominal_source=probe_source;nominal=probe;controls=probe['controls']
                                                probe['initialization_source']=probe_source
                                                probe['candidate_source']='linearization_restoration_initialization'
                                                pending_recovery_qp=(ps,why,dict(self.qp.last_diagnostics),
                                                    None if self.qp.last_unscaled_duals is None else self.qp.last_unscaled_duals.copy())
                                                failed_qp_reseed.update(restart_count=1,
                                                    selected_nominal_source=probe_source,accepted_candidate_unchanged=True,
                                                    selected_nominal_raw_objective=float(probe['objective']),
                                                    selection_reason='feasible_QP_linearization_from_existing_seed',continued_sqp=True)
                                                break
                                        except (RuntimeError,np.linalg.LinAlgError) as exc:
                                            probes.append(dict(source=probe_source,raw_objective=float(probe['objective']),
                                                eligible=False,error=type(exc).__name__))
                                    failed_qp_reseed['linearization_probes']=probes
                                    if pending_recovery_qp is not None:continue
                    else:
                        failed_qp_reseed['selection_reason']='original_wall_budget_exhausted'
                termination=('qp_iterate_primal_residual' if navsim and
                    getattr(self.qp,'last_diagnostics',{}).get('candidate_eligible') is False
                    and status in ('maximum iterations reached','solved inaccurate') else 'qp_failure')
                break
            if navsim and audit_only:
                multipliers=self.qp.last_unscaled_duals
                if multipliers is None or len(multipliers)!=len(nominal['merit_unit_scales']):
                    raise RuntimeError('已接受QP缺少原硬约束对偶量，不能伪造merit权重')
                # theta averages normalized L1 violations by n; the matching
                # exact-penalty coefficient exceeds the original QP multipliers.
                needed=1.1*n*float(np.max(np.abs(multipliers)*nominal['merit_unit_scales'],initial=0.))
                merit_penalty=max(merit_penalty,needed)
                merit_updates.append(dict(iteration=iteration+1,penalty=merit_penalty,
                    nominal_violation=nominal['merit_violation']))
            candidates=[]
            evaluation_seconds=0.
            for search in range(int(p.get('sqp_line_search_steps',3))):
                if search and time.perf_counter()+evaluation_seconds*1.2+.001>=deadline:break
                evaluation_started=time.perf_counter()
                proposed=controls+(step.reshape(n,2)*(.5**search))
                proposed=project(proposed)
                candidate=terms(proposed)
                candidate['initialization_source']=nominal_source
                candidate['candidate_source']='optimized_qp_line_search'
                exact=candidate['valid']
                if exact and inner_preference(candidate)<inner_preference(accepted):accepted=candidate
                candidates.append(candidate)
                evaluation_seconds=time.perf_counter()-evaluation_started
                if exact and inner_preference(candidate)<=inner_preference(nominal):break
            if not candidates:
                termination='control_projection_infeasible';break
            # 恢复阶段允许继续线性化仍有微小违约的改进点；可执行解
            # 单独放在accepted中。否则每步都会又被静止后备拉回零速。
            pool=([nominal] if restoration['eligible'] and not nominal['safety_feasible'] else [accepted])
            next_nominal=min([*pool,*[value for value in candidates if value['valid']]],key=inner_preference)
            improvement=abs(next_nominal['objective']-nominal['objective'])
            step_norm=float(np.linalg.norm(step,np.inf))
            iteration_history.append({'iteration':iteration+1,'nominal_cost':nominal['objective'],
                'candidate_cost':next_nominal['objective'],'absolute_cost_change':improvement,
                'qp_step_inf':step_norm,'gradient_inf':float(np.linalg.norm(nominal['gradient'],np.inf)),
                'candidate_valid':next_nominal['valid'],'candidate_violation':next_nominal['violation'],
                'candidate_safety_feasible':next_nominal['safety_feasible'],
                'candidate_dense_validation':next_nominal['dense_validation'],
                'qp_residuals':dict(getattr(self.qp,'last_diagnostics',{}))})
            controls=next_nominal['controls'];nominal=next_nominal;last=nominal
            last_iteration_seconds=time.perf_counter()-iteration_started
            # 低速暖解可能把加速持续推迟到时域尾部。先保留本帧已优化、
            # 已验收的候选，再比较同一目标下的导航初值，且共享原预算。
            if iteration==0 and recovery['eligible'] and accepted is not None:
                if iteration+1>=int(p.get('solver_max_iterations',4)):
                    recovery['reason']='iteration_limit'
                elif time.perf_counter()+last_iteration_seconds*1.3+.002>=deadline:
                    recovery['reason']='wall_budget'
                else:
                    alternative=terms(project(seed()));recovery['evaluated']=True
                    exact=alternative['valid']
                    recovery.update(navigation_seed_valid=bool(exact),navigation_seed_cost=alternative['objective'],
                                    warm_candidate_cost=accepted['objective'])
                    if exact and inner_preference(alternative)<inner_preference(accepted):
                        controls=alternative['controls'];nominal=alternative
                        nominal_source='navigation_seed_recovery';recovery['selected']=True
                        alternative['initialization_source']=nominal_source
                        alternative['candidate_source']='validated_current_initialization'
                        accepted=alternative
                        continue
                    recovery['reason']='not_a_better_feasible_initialization'
            # 目标变化很小也可能只是停在低速平台，不能据此宣布收敛。
            # 小优化步才允许提前结束；QP残差同时保存以便核查原因。
            if step_norm<1e-5:
                termination='small_qp_step';break
        normal_first_control_check=None
        if not _brake_only and not accepted.get('is_brake',False):
            accepted=first_control_contingency(accepted)
            normal_first_control_check=accepted.get('first_control_contingency')
        emergency_candidates=[]
        if _brake_only or not accepted['valid'] or (not audit_only and not accepted['safety_feasible']):
            # 与语义目标无关的本车道制动，重新积分本帧，不复用未经验收的旧控制。
            brake_reference,brake_arc,brake_tangents,brake_curvature=braking_setup()
            def brake_controls(deceleration,follow_lane,*,constant_service=False):
                return _brake_controls(initial,previous_control,brake_reference,brake_arc,brake_tangents,brake_curvature,
                    n=n,dt=dt,length=scene.ego.length,wheelbase=wheelbase,rear=rear,axle_ratio=axle_ratio,
                    min_a=min_a,max_a=max_a,max_delta=max_delta,max_jerk=max_jerk,max_rate=max_rate,
                    substeps=self.substeps,deceleration=deceleration,follow_lane=follow_lane,
                    constant_service=constant_service,execution_projection=execution_projection if navsim else None)
            brake_policies=[('lane_service_brake',min(braking,-min_a),True),
                ('lane_maximum_brake',-min_a,True),('heading_maximum_brake',-min_a,False)]
            if fixed_hold_chart is not None:
                brake_policies.append(('fixed_hold_constant_service_brake',min(braking,-min_a),True))
            for label,deceleration,follow_lane in brake_policies:
                braking_controls,release_conflicts=brake_controls(deceleration,follow_lane,
                    constant_service=label=='fixed_hold_constant_service_brake')
                value=terms(braking_controls,is_brake=True,zero_stop_reference=bool(
                    label=='fixed_hold_constant_service_brake' and zero_stop_supported(execution_engine)))
                value['braking_release_conflicts']=release_conflicts
                if release_conflicts:value['safety_feasible']=False
                if release_conflicts and registered_execution_forbidden:
                    value['physical_safety_for_minimum_risk']=False
                if not value['valid']:continue
                value=first_control_contingency(value)
                value['initialization_source']=label;value['candidate_source']='current_state_braking'
                evidence=value['dense_validation'];contacts=evidence['predicted_contacts']
                response=value.get('interplan_execution_candidate')
                if response is not None:
                    controlled=response.validation()
                    evidence=dict(evidence,offroad_samples=evidence['offroad_samples']+controlled['offroad_samples'],
                        line_violation_samples=evidence['line_violation_samples']+controlled['line_violation_samples'],
                        stop_line_passed=evidence['stop_line_passed'] or controlled['stop_line_passed'])
                    contacts=[*contacts,*controlled['predicted_contacts']]
                _,lateral,route_heading=project_polyline(value['states'][:,:2],brake_reference)
                # 用实际动力学的速度积分比较制动行程；不能用沿导航投影，
                # 否则拉直偏离弯道反而会因“少前进”获得更低的停止线亏量。
                travel=float(dt*np.sum(value['states'][:-1,3]+.5*(1.-1./self.substeps)*dt*braking_controls[:,0]))
                controlled_terminal=None
                if response is not None:
                    controlled_distance=response.braking_distance()
                    if controlled_distance is not None:travel,controlled_terminal=controlled_distance
                beta=np.r_[np.arctan(axle_ratio*np.tan(braking_controls[:,1])),np.arctan(axle_ratio*np.tan(braking_controls[-1,1]))]
                braking_metrics={'distance_m':travel,'terminal_speed_mps':float(value['states'][-1,3]),
                    'navigation_lateral_rms_m':float(np.sqrt(np.mean(lateral**2))),
                    'navigation_direction_rms_rad':float(np.sqrt(np.mean(wrap_angle(route_heading-value['states'][:,2]-beta)**2))),
                    'distance_comparison_resolution_m':.001,'speed_comparison_resolution_mps':.001}
                if controlled_terminal is not None:
                    braking_metrics.update(terminal_speed_mps=controlled_terminal,
                        distance_source='official_controller_prediction_plus_separate_stop_contingency')
                elif response is not None:
                    braking_metrics['distance_source']='nominal_minimum_risk_estimate;official_response_unavailable_not_validated'
                value['braking_risk_metrics']=braking_metrics
                # 仅有限制动集合内排序：物理危险优先，再比较停车能力，
                # 同级才保持导航；不让毫米以下积分噪声压过转向连续性。
                risk_safety=(value['physical_safety_for_minimum_risk'] if registered_execution_forbidden
                    else value['safety_feasible'])
                risk_violation=(value['physical_violation_for_minimum_risk'] if registered_execution_forbidden
                    else value['violation'])
                risk_order=(not risk_safety,len(contacts)>0,
                    max([row['closing_speed_mps'] for row in contacts],default=0.),
                    -min([row['time_s'] for row in contacts],default=n*dt),
                    evidence['offroad_samples']+evidence['line_violation_samples'],evidence['stop_line_passed'],
                    round(travel,3),round(braking_metrics['terminal_speed_mps'],3),
                    braking_metrics['navigation_lateral_rms_m'],braking_metrics['navigation_direction_rms_rad'],risk_violation)
                if first_control_scope:
                    # Full certificate first; if none passes, keep the original
                    # current-physical priority before the old risk sequence.
                    risk_order=(not value['safety_feasible'],
                        not value.get('physical_safety_for_minimum_risk',value['safety_feasible']),*risk_order[1:])
                emergency_candidates.append((risk_order,value))
            if not emergency_candidates:
                raise RuntimeError('当前状态不能形成有限有界制动控制，拒绝伪造有效轨迹')
            accepted=min(emergency_candidates,key=lambda item:item[0])[1]
            termination='validated_brake' if accepted['safety_feasible'] else 'emergency_braking_no_certified_solution'
        execution_mode=(('safe_brake' if accepted.get('is_brake') else 'normal') if accepted['safety_feasible']
                        else ('emergency_unverified' if accepted.get('is_brake') else 'diagnostic_unverified'))
        reported_soft_tracking=bool(soft_tracking or (admitted_borrow_tracking and accepted.get('is_brake')))
        elapsed=time.perf_counter()-started
        diagnostics={'solver_seconds':time.perf_counter()-solver_started,'planning_seconds':elapsed,'solver_status':statuses,
            'planning_object_selection':object_selection,'execution_mode':execution_mode,
            'postsolve_safety_policy':postsolve_policy,'postsolve_rejection_enabled':not audit_only,
            'diagnostic_only_safety_failure':bool(audit_only and not accepted['safety_feasible'] and not accepted.get('is_brake')),
            'braking_reference_source':'public_navigation' if navsim else 'navigation_consistent_current_lane',
            'execution_constraints':accepted.get('execution_constraints'),
            'interplan_actuator_projection':initial_actuator_projection,
            'execution_road_domain':execution_domain_evidence,
            'interplan_execution_response':(accepted['interplan_execution_candidate'].diagnostics()
                if accepted.get('interplan_execution_candidate') is not None
                else None if execution_engine is None else execution_engine.status),
            'initial_speed_recovery':speed_recovery,
            'tracking_corridor_policy':'soft' if reported_soft_tracking else 'hard',
            'admitted_maneuver_tracking':dict(enabled=admitted_borrow_tracking and not accepted.get('is_brake'),
                reference='reviewed_out_pass_return_path_not_lane_center',
                base_error_m=float(p.get('tracking_max_error_m',.25)),braking_excluded=True),
            'following_channel':accepted.get('following_channel'),
            'hard_following_channel':accepted.get('hard_following_channel'),
            'hard_following_chart':hard_follow_chart_evidence,
            'interplan_borrowing_approach':(None if approach is None else dict(deepcopy(approach),
                physical_lane_ids=sorted(approach_lane_ids),
                physical_domain='confirmed_normal_native_lane_faces_and_navigation_connections',
                temporary_borrowing_permission=False)),
            'borrowing_timing':borrowing_timing,
            'navigation_preparation':(None if preparation_profile is None else dict(
                policy='same_jerk_limited_profile_for_budget_seed_and_hard_speed_envelope',
                speed_cap_mps=float(navigation_budget['speed_cap_mps']),
                upper_speed_mps=preparation_upper.tolist(),profile=preparation_profile)),
            'initial_warm_start_recovery':initial_warm_recovery,
            'borrowing_motion_initialization':motion_seed_evidence,
            'borrowing_timing_initialization':borrowing_initialization,
            'registered_borrowing_timing_initialization':registered_borrowing_initialization,
            'failed_qp_reseed':failed_qp_reseed,
            'tracking_reserve_recovery':reserve_recovery,
            'linearized_qp_trust_recovery':qp_trust_recovery,
            'constraint_globalization':{
                'policy':'same_QP_normalized_L1_merit' if navsim and audit_only else 'original_platform_preference',
                'penalty':merit_penalty if navsim and audit_only else None,
                'updates':merit_updates,'raw_objective_preserved':True,
                'accepted_normalized_violation':accepted.get('merit_violation'),
                'safety_audits_used_for_selection':False,
                'postsolve_brake_veto':False if navsim and audit_only else None},
            'road_execution_tracking':{'reserved_margin_m':road_tracking_reserve_m,
                'actual_min_clearance_m':accepted['minima']['road_clearance'],
                'reserve_remaining_m':accepted['minima']['road_clearance']-road_tracking_reserve_m,
                'reserve_is_certified_bound':False,'real_drivable_polygon_unchanged':True,
                'complete_footprint_min_clearance_m':accepted.get('complete_footprint_road_min_m'),
                'complete_footprint_recovery_margin_min_m':accepted.get('complete_footprint_recovery_margin_min_m'),
                'same_qp_hard_bounds_satisfied':accepted.get('same_qp_hard_bounds_satisfied'),
                'actual_offroad_samples':accepted['dense_validation']['offroad_samples'],
                'scope':('NAVSIM_full_soft_target_and_recoverable_hard_tracking_reserve;no_postsolve_veto'
                         if navsim and audit_only else 'MPC_road_cost_and_linearized_constraints_only;not_independent_audit')},
            'actor_clearance':{'body_margin_m':clearance,'execution_tracking_reserve_m':actor_tracking_reserve_m,
                'total_margin_m':actor_clearance,'scope':'traffic_entities_only',
                'tracking_reserve_is_certified_bound':False},
            'potential_field':{'version':'lane-frenet-center-ellipse-1.0','coordinates':'lane_frenet',
                'kernel':'(1-rho)^3*(1+3*rho+6*rho^2) for rho<1; zero otherwise',
                'sampling_point':'ego_center','source_shape':'lane_aligned_center_ellipse',
                'physical_dimensions_used_for_potential':False,'physical_collision_constraints_retained':True,
                'line_treatment':'full_body_geometric_constraints; no_line_APF',
                'domain':domain_evidence,'invalid_samples':accepted['potential_invalid_samples'],
                'geometry':potential_geometry.diagnostics,'source_projection_uncovered_samples':source_coverage,
                'source_projection_policy':'outside_confirmed_reference_no_APF;physical_collision_constraints_retained',
                'classes':risk_cfg['classes'],'attention_increment':increment,
                'source_ids':sorted(actor.id for actor,_,_ in targets),
                'attention_gain_by_id':{actor.id:1.+increment*attention.get(actor.id,0.) for actor,_,_ in targets},
                'source_anchors':source_anchors,
                'collision_constraint_ids':sorted(actor.id for actor,_,_ in targets),
                'outer_risk_weight':float(weights.get('risk',2)),
                'goal_event':'legacy_frozen_polyline_first_crossing; energy_on_same_smooth_Frenet_projection'},
            'emergency':execution_mode=='emergency_unverified',
            'braking_release_conflicts':accepted.get('braking_release_conflicts',[]),
            'braking_risk_metrics':accepted.get('braking_risk_metrics'),
            'braking_risk_order_fields':['not_safety_feasible','predicted_contact','maximum_contact_closing_speed_mps',
                'negative_first_contact_time_s','offroad_plus_line_violation_samples','stop_line_passed',
                'speed_integral_distance_m_rounded_3','terminal_speed_mps_rounded_3',
                'navigation_lateral_rms_m','navigation_direction_rms_rad','maximum_constraint_deficit'],
            'dense_validation':accepted['dense_validation'],
            'following':{'lead_ids':lead_ids,'minimum_gap_m':follow_gap,'time_headway_s':headway,'terminal_braking_mps2':terminal_braking,
                'version':'bumper-gap-time-headway-1.0','headway_is_soft_target':True,
                'corridor_geometry':'existing_initial_offset_recovery' if navsim else 'reference_center',
                'initial_corridor_d_m':follow_initial_d if navsim else 0.,
                'corridor_recovery_distance_m':follow_recovery_length if navsim else None,
                'initial_net_gap_m':float(lead_rear[0]-local_s0-scene.ego.length/2) if np.isfinite(lead_rear[0]) else None,
                'desired_initial_net_gap_m':follow_gap+headway*speed if np.isfinite(lead_rear[0]) else None,
                'minimum_predicted_headway_margin_m':accepted['following_headway_minimum'],
                'eligibility_rule':'moving_longitudinal_velocity_gt_abs_lateral_velocity_or_stationary_corridor_blocker',
                'stationary_speed_threshold_mps':stationary_speed,'candidate_classification':lead_classification,
                'entity_collision_target_ids':[actor.id for actor,_,_ in targets]},
            'tracking_policy':{'before_goal_or_no_goal_max_error_m':float(p.get('tracking_max_error_m',.25)),
                'corridor_enforcement':'soft_preference' if reported_soft_tracking else 'hard_and_soft',
                'extra_soft_corridor_penalty':float(p.get('tracking_corridor_soft_penalty',penalties.get('tracking_corridor',100.))) if reported_soft_tracking else None,
                'initial_offset_recovery_distance_m':float(p.get('tracking_recovery_distance_m',15.)),
                'after_predicted_goal_crossing':'实际同向车道内车体可容纳范围，保留基础中心/方向代价，不保留目标吸引',
                'after_actual_goal_pass':'GoalManager释放；下一周期从实际状态生成基础参考'},
            'emergency_candidates':[{'source':value['initialization_source'],'safety_feasible':value['safety_feasible'],
                'risk_order':list(order),'dense_validation':value['dense_validation'],
                'braking_risk_metrics':value.get('braking_risk_metrics'),
                'braking_release_conflicts':value.get('braking_release_conflicts',[])} for order,value in emergency_candidates],
            'vehicle_dynamics':{'reference_point':'geometric_center','wheelbase_m':wheelbase,
                'rear_axle_to_center_m':rear,'geometry_source':'platform' if scene.ego.wheelbase_m is not None else 'highway_legacy'},
            'solver_backend':'casadi_osqp_realtime_sqp','symbolic_build_seconds':build_seconds,'qp_seconds':qp_seconds,'sqp_iterations':iterations,
            'last_qp_residuals':dict(getattr(self.qp,'last_diagnostics',{})),
            'optimizer_termination':termination,'iteration_history':iteration_history,
            'warm_start_recovery':recovery,
            'initial_guess_source':initial_guess_source,'infeasible_initial_reselection':initial_reselection,
            'navigation_initialization_restoration':restoration,
            'qp_cache_builds':self.qp.cache_builds-qp_before[0],'qp_cache_hits':self.qp.cache_hits-qp_before[1],
            'qp_setup_seconds':self.qp.setup_seconds-qp_before[2],
            'value_evaluations':evaluations['values'],'linearization_evaluations':evaluations['linearizations'],
            'value_evaluation_seconds':evaluations['value_seconds'],'linearization_seconds':evaluations['linearization_seconds'],
            'geometry_evaluation_seconds':evaluations['geometry_seconds'],
            'cold_start':cold_start,
            'local_reference':selection.diagnostics,'navigation_goal_arbitration':navigation_goal_arbitration,
            'source_departure_holding':(dict(departure_hold,virtual_line_applied=bool(fixed_hold_chart is not None or (holding_applies and not departure_hold.get('past_holding_gate'))),
                occurrence_chart_qualified=source_staging_chart is not None,
                fixed_braking_chart_qualified=fixed_hold_chart is not None,
                raw_center_margin_m=accepted.get('departure_center_raw_margin_m'),
                numerical_margin_policy='raw_entry_margin_minus_original_body_tolerance;QP_target_zero')
                if isinstance(departure_hold,dict) else None),
            'source_departure_holding_release':(scene.diagnostics['interplan_departure_hold_release']
                if isinstance(scene.diagnostics.get('interplan_departure_hold_release'),dict)
                and scene.diagnostics['interplan_departure_hold_release'].get('frame_id')==scene.frame_id
                and scene.diagnostics['interplan_departure_hold_release'].get('time')==scene.time else None),
            'interplan_borrowing':(borrowing_contract if borrowing_contract is not None
                else scene.diagnostics.get('interplan_borrowing')),
            'reference_state_before':reference_state_before,
            'goal_state':self.goals.diagnostics(),'goal_events':self.goals.events,
            'goal_state_before':reference_state_before['goals'],
            'local_reference_revision':selection.revision,'reference_changed':reference_changed,
            'warm_start':warm,'warm_shift_steps':shifted_steps,
            'warm_start_across_goal_update':bool(warm and new_goal_active),
            'warm_start_rejection_reason':warm_rejection,
            'deadline_missed':elapsed>budget,'deadline_budget_seconds':budget,'must_wait':stop_s is not None,'wait_reason':wait_reason,'stop_s':stop_s,
            'rule_evidence':self.rule_evidence,'rule_observation_scope':self.rule_observation_scope,
            'initial_constraints':initial_diagnostics,
            'map_rejections':[{'actor_id':identity,'reason':info.get('reason'),
                               'trajectory_source':info.get('trajectory_source'),'kinematic_valid':info.get('kinematic_valid')}
                              for identity,info in predictions.diagnostics.items()
                              if identity in predictions.actors and isinstance(info,dict) and info.get('valid') is False],
            'last_optimizer_constraints':None if last is None else {'minimum_by_group':last['minima'],'cost':last['objective']}}
        if first_control_scope:
            diagnostics['braking_risk_order_fields'].insert(1,'not_current_physical_safety_for_minimum_risk')
        if accepted.get('first_control_contingency') is not None:
            diagnostics['first_control_contingency']=accepted['first_control_contingency']
        if normal_first_control_check is not None and not normal_first_control_check['available']:
            diagnostics['postsolve_first_control_rejection']=normal_first_control_check
        if registered_borrowing_failed_candidate is not None:
            value=registered_borrowing_failed_candidate
            failed=_borrowing_attempt_candidate(value,origin,angle,'registered_borrowing_timing_upper_seed')
            failed.update(frame_id=original_scene.frame_id,time=float(original_scene.time),
                state_semantics='nominal_geometric_center_world_XY_heading_rad_speed_mps',
                control_semantics='nominal_acceleration_mps2_front_tire_angle_rad')
            response=value.get('interplan_execution_candidate')
            forecast=getattr(response,'forecast',None)
            if (isinstance(forecast,dict) and all(key in forecast for key in ('states_world','rear_states','times'))
                    and all(isinstance(getattr(response,section,None),dict) for section in ('geometry','actuators','timing'))):
                failed['controlled_prefix']=dict(actual_future_claim=False,
                    states_world=np.asarray(forecast['states_world']).tolist(),
                    rear_states_world=np.asarray(forecast['rear_states']).tolist(),
                    rear_columns=['x_m','y_m','heading_rad','speed_mps','acceleration_mps2','tire_angle_rad'],
                    times_s=np.asarray(forecast['times']).tolist(),
                    minima_by_section={section:{key:float(np.min(array)) for key,array in getattr(response,section).items()}
                        for section in ('geometry','actuators','timing')})
            elif response is not None:
                failed['controlled_prefix_unavailable']=response.diagnostics()
            registered_borrowing_initialization['failed_candidate']=failed
        if warm_navigation_recovery is not None:
            diagnostics['interplan_warm_navigation_recovery']=warm_navigation_recovery
        states=accepted['states'].copy();controls=accepted['controls'].copy()
        states[:,:2]=ego_to_world(states[:,:2],origin,angle);states[:,2]+=angle;self.previous=controls.copy();self.previous_time=scene.time
        self.previous_reference_revision=selection.revision
        diagnostics.update(objective=accepted['objective'],cost_terms=accepted['components'],candidate_source=accepted['candidate_source'],
            accepted_initialization_source=accepted['initialization_source'],
            minimum_constraint=min(accepted['minima'].values()),constraint_minima=accepted['minima'],semantic_enabled=answer is not None,
            active_goal=active_goal is not None,goal_evaluation=accepted.get('goal_evidence'),
            constraint_policy=('physical_constraints_recoverable_tracking_reserve_diagnostic_postsolve_v3' if audit_only
                else 'safety_first_physical_constraints_soft_tracking_v3' if soft_tracking else 'safety_first_tracking_v2'),trajectory_available=True,
            tracking_reserve_enforcement=dict(
                policy='recoverable_hard_tracking_reserve_with_physical_floor' if navsim and audit_only else 'original_hard_and_soft_constraints',
                road_hard_clearance_m=0. if navsim and audit_only else road_tracking_reserve_m-tolerance,
                actor_hard_clearance_m=clearance if navsim and audit_only else actor_clearance-tolerance,
                hard_clearance_fields_are_physical_floors=bool(navsim and audit_only),
                time_varying_hard_margins_source='tracking_reserve_recovery' if navsim and audit_only else None,
                road_complete_footprint_hard_row=bool(navsim and audit_only),
                road_complete_footprint_gap='distance_to_actual_boundary_inside;negative_sqrt_outside_area_outside' if navsim and audit_only else None,
                original_road_probe_soft_cost_preserved=True,
                road_tracking_reserve_m=road_tracking_reserve_m,actor_tracking_reserve_m=actor_tracking_reserve_m,
                original_soft_penalties_preserved=True,body_diagnostics_preserved=True,
                diagnostic_clearance_semantics={
                    'road_clearance':'actual_signed_body_road_clearance_without_tracking_reserve',
                    'actor_clearance:*':'actual_body_gap_minus_body_margin_and_tracking_reserve',
                    'road_execution_tracking.reserve_remaining_m':'actual_road_clearance_minus_tracking_reserve'},
                postsolve_veto_enabled=not audit_only),
            safety_feasible=accepted['safety_feasible'],initial_safety_checks=initial_safety,
            speed_numerical_tolerance_mps=speed_tolerance,
            hard_constraint_groups=['dynamics','acceleration','steering','nonnegative_speed','jerk','steering_rate',
                'road','potential_domain','noncrossable_line','actor_clearance','speed_limit','lateral_acceleration','stop_line','terminal_stopping']
                +([] if reported_soft_tracking else ['tracking_corridor'])
                +(['navigation_preparation_speed'] if preparation_upper is not None else [])
                +(['borrowing_speed_lower','borrowing_speed_upper','borrowing_progress_lower','borrowing_progress_upper']
                    if borrowing_timing is not None else []),
            soft_constraint_violations={key:max(0.,-value) for key,value in accepted['minima'].items()
                                        if key not in ('nonnegative_speed','control_box')},
            geometry_progress='closest_point_eliminated_free_progress')
        if source_contract_status['maneuver_id'] or registered_execution_forbidden:
            diagnostics['registered_source_contract']=deepcopy(source_contract_status)
        if registered_execution_forbidden:
            diagnostics['hard_constraint_groups'].append('registered_return_contract')
            diagnostics['minimum_risk_physical_feasibility']=dict(
                feasible=accepted['physical_safety_for_minimum_risk'],
                response_available=accepted['minimum_risk_response_available'],
                violation=(accepted['physical_violation_for_minimum_risk']
                    if accepted['minimum_risk_response_available'] else None),
                scope='original_physical_constraints_excluding_registration_status_only;not_execution_permission')
            diagnostics['braking_risk_order_fields'][0]='not_physical_safety_excluding_registration_status'
            diagnostics['braking_risk_order_fields'][-1]='physical_constraint_deficit_excluding_registration_status'
        if borrowing_contract is not None:
            contract=deepcopy(borrowing_contract)
            contract['execution_admitted']=bool(accepted['safety_feasible'] and not accepted['is_brake']
                and accepted['maneuver_feasible'] and contract.get('gap_accepted')
                and contract.get('active') and borrowing_timing is not None)
            diagnostics['interplan_borrowing']=contract
            diagnostics['maneuver_completion_feasible']=contract['execution_admitted']
            if not contract['execution_admitted'] and not contract.get('already_committed',False):
                outer_attempt=dict(schema='interplan-borrowing-attempt-1',
                    frame_id=original_scene.frame_id,time=float(original_scene.time),
                    coordinates='source_scene_world_xy_m;heading_rad;speed_mps',
                    control_semantics='nominal_acceleration_mps2_and_front_tire_angle_rad',
                    initial_candidates=[_borrowing_attempt_candidate(value,origin,angle,source)
                        for source,value in initial_borrowing_candidates],
                    last_qp_nominal=_borrowing_attempt_candidate(last_qp_nominal,origin,angle),
                    last_qp_origin=deepcopy(last_qp_origin),
                    final_nominal=_borrowing_attempt_candidate(nominal,origin,angle),
                    accepted_before_fallback=_borrowing_attempt_candidate(accepted,origin,angle),
                    reference_state_before=deepcopy(reference_state_before),
                    borrowing_timing=deepcopy(borrowing_timing),
                    solver={key:deepcopy(diagnostics[key]) for key in (
                        'solver_status','optimizer_termination','iteration_history','cold_start',
                        'warm_start','warm_shift_steps','initial_guess_source','deadline_budget_seconds',
                        'planning_seconds','solver_seconds','qp_seconds','sqp_iterations',
                        'last_qp_residuals','qp_cache_builds','qp_cache_hits')})
                braking_result=self.emergency_brake(original_scene,original_predictions,
                    '尚未接纳的清障时序不可执行，保持原车道制动',answer, source_context=source_context,_context_out=_context_out)
                braking_result.diagnostics['rejected_borrowing_candidate']=dict(
                    maneuver_id=contract.get('maneuver_id'),execution_admitted=False,
                    constraint_minima=accepted['minima'],gap=contract.get('gap'),
                    constraint_minima_semantics='accepted_before_fallback_candidate_may_be_braking',
                    outer_attempt=outer_attempt)
                self.previous=None
                return braking_result
        # 首控制差分锚定真实已执行控制；数值热启动不等于硬连续性保证。
        diagnostics['control_transition']={
            'previous_executed':previous_control.tolist(),
            'first_planned':controls[0].tolist(),
            'acceleration_change_mps2':float(controls[0,0]-previous_control[0]),
            'steering_change_rad':float(controls[0,1]-previous_control[1]),
        }
        result=PlanResult(scene.frame_id,scene.time,True,states,controls,diagnostics=diagnostics)
        response=accepted.get('interplan_execution_candidate')
        if getattr(response,'stop_reference',False):
            from .interplan_stop_reference import build_stop_reference
            payload=build_stop_reference(scene,states,controls,dt,fixed_hold_binding)
            if not np.array_equal(np.asarray(payload['rear_poses']),response.desired_rear_poses):
                raise ValueError('Published desired stop signal differs from the evaluated signal')
            diagnostics['interplan_stop_reference']=payload
        diagnostics['planning_seconds']=time.perf_counter()-started
        diagnostics['deadline_missed']=diagnostics['planning_seconds']>budget
        return result
