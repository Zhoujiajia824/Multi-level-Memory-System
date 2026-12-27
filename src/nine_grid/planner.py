"""车道时空风险场SQP-MPC：正常轨迹安全优先；无安全解时单列最小风险制动。"""
from __future__ import annotations

from copy import deepcopy
import time
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry import LineString
from .contracts import Actor, PlanResult
from .planning_objects import planning_view, road_rule_observations
from .local_reference import LocalReferenceManager
from .geometry import lane_speed_limits
from .goals import GoalManager, first_arrival_residual
from .strategy import profile, rejection, defaults
from .lane_potential import LanePotentialGeometry
from .potential_domain import build_lane_potential_domain
from .navigation_connections import confirmed_navigation_connections
from .realtime_solver import Dynamics, QuadraticSolver, rectangle_gap, circle_gap, bicycle_geometry
from .stop_control import brake_acceleration_limit
from .geometry import (clean_polyline, ego_to_world, world_to_ego,
                       rectangle_corners, polyline_lengths, project_polyline, sample_polyline, wrap_angle)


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


def body_support(phi, actor):
    if actor.kind=='pedestrian':
        radius=np.full_like(phi,actor.radius or actor.width/2)
        return radius,radius,np.zeros_like(phi)
    c,s=np.cos(phi),np.sin(phi)
    along=(actor.length*np.abs(c)+actor.width*np.abs(s))/2
    across=(actor.width*np.abs(c)+actor.length*np.abs(s))/2
    rotation=(-actor.length*np.sign(c)*s+actor.width*np.sign(s)*c)/2
    return along,across,rotation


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
        self.previous_reference_revision=None

        self.intent=None
        self.intent_since=None
        self.previous_pair=None
        self.rule_observation_scope={}
        self._has_solved=False

    def restore_reference_state(self,state):
        self.references.import_state(state['local_reference'])
        self.goals.import_state(state['goals'])
        for name,value in state['persistent'].items():
            setattr(self,name,deepcopy(value))

    def export_reference_state(self):
        # 动力学函数和稀疏结构缓存没有驾驶状态，QP每次传入新的原始/对偶初值。
        return {'local_reference':self.references.export_state(),'goals':self.goals.export_state(),
                'persistent':{key:deepcopy(getattr(self,key)) for key in
                ('previous','previous_time','previous_reference_revision','intent','intent_since',
                 'previous_pair','_has_solved','rule_evidence','rule_observation_scope')}}

    def clear_semantic_guidance(self):
        self.goals.clear()
        self.intent=None
        self.intent_since=None

    def annotate(self, scene, predictions):
        """请求前冻结动作阶段及与求解相同的公开让行依据。"""
        scene.diagnostics['maneuver_state']=self.references.export_state()
        scene.diagnostics['current_strategy']=self.previous_pair
        scene.diagnostics['derived_stop_s']=self._rules(scene,predictions)[0]

    def _resolve(self,scene,answer,stop):
        """低频答案只首次接纳，跨帧复用时重验权限，不重新前移目标。"""
        current=self.intent
        lanes={lane.id:lane for lane in scene.lanes}
        lane=self.references._lane(scene,lanes)
        if answer is None:
            self.clear_semantic_guidance()
            return None,None
        source=lane.id if lane else scene.ego.lane_id
        facts=self.references.permissions(scene,source,stop)
        fresh=(current is None or current.goal_id!=answer.goal_id or answer.source!=current.source
               or current.raw!=answer.raw)
        reason=None
        if fresh and (answer.frame_id!=scene.frame_id or answer.time!=scene.time):
            reason='过期或乱序回答'
        if not reason:
            reason=rejection(self.config.get("strategy",defaults()["strategy"])['compatibility_matrix'],
                             answer.longitudinal_strategy,answer.lateral_strategy,facts)
        if not reason and facts['targets'].get(answer.lateral_strategy)!=answer.target_lane_id:
            reason='当前车道许可与语义目标车道不一致'
        if not reason and any(item['id'] not in {a.id for a in scene.actors} for item in answer.attention):
            reason='关注对象离开当前候选集合'
        if reason:
            self.clear_semantic_guidance()
            return None,reason
        if fresh and current is not None and answer.source!='reflection':
            held=scene.time-self.intent_since < self.references.p['hold_s']-1e-8
            danger=bool(stop is not None or scene.rules.get('hazard_changed') or
                        answer.longitudinal_strategy in ('L4','L5') or answer.lateral_strategy=='T6')
            active=self.goals.active
            if active is not None:
                danger = danger or not scene.drivable.covers(shapely.Point(active['world_goal']))
            if (held and not danger and current.longitudinal_strategy!='L5' and
                facts['targets'].get(current.lateral_strategy)==current.target_lane_id and
                not rejection(self.config['strategy']['compatibility_matrix'],current.longitudinal_strategy,
                              current.lateral_strategy,facts) and
                all(item['id'] in {a.id for a in scene.actors} for item in current.attention)):
                return current,'保持已接纳动作'
        if fresh:
            self.intent_since=scene.time
            self.intent=answer
        return answer,None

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

    def emergency_brake(self,scene,predictions,reason,answer=None):
        """执行前重审失败时，从当前物理状态单独生成制动，不借用旧控制。"""
        braking_planner=Planner(self.config)
        # 保留本帧关注带来的实体约束，但制动实例不激活模型目标。
        scoped, scoped_predictions, _ = planning_view(scene,predictions,self.config,answer)
        result=braking_planner.solve(scoped,scoped_predictions,None,_brake_only=True)
        self.previous=result.controls.copy()
        self.previous_time=scene.time
        self.previous_reference_revision=None
        result.diagnostics['emergency_request_reason']=str(reason)
        result.diagnostics['emergency_generation']='fresh_current_state_braking'
        return result

    def solve(self,scene,predictions,answer=None,*,_brake_only=False):
        started=time.perf_counter();p=self.p;n=self.n;dt=self.dt
        _validate_prediction_input(scene,predictions,n*dt)
        reference_state_before=self.export_reference_state()
        stop_s,wait_reason=self._rules(scene,predictions)
        if scene.rules.get('stop_s') is not None and stop_s==scene.rules['stop_s']:
            stop_s-=self.config['rules']['stop_margin_m']
        answer,semantic_reason=self._resolve(scene,answer,stop_s)
        goal_revision_before=self.goals.revision
        active_goal=self.goals.update(scene,answer)
        if answer is not None and answer.longitudinal_strategy!='L5' and active_goal is None:
            self.clear_semantic_guidance()
            answer=None
            semantic_reason='目标已通过或失效'
        pair=(answer.longitudinal_strategy,answer.lateral_strategy) if answer else ('L0','T0')
        modules=self.config.get('semantic_modules',defaults()['semantic_modules'])
        applied_pair=pair if modules['strategy_modulation'] else ('L0','T0')
        strategy=profile(self.config,*applied_pair)
        if stop_s is not None or not profile(self.config,*pair)['lambda_s']:
            strategy['lambda_s']=0.
        switched=self.previous_pair is not None and self.previous_pair!=pair
        self.previous_pair=pair
        # 完整输入必须先验明；局部MPC视图不污染模型、检索、反思和独立审计。
        attention_answer=answer if modules['attention'] else None
        scene,predictions,object_selection=planning_view(scene,predictions,self.config,attention_answer)
        wheelbase,rear=bicycle_geometry(scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
        axle_ratio=rear/wheelbase
        cold_start=not getattr(self,'_has_solved',False);self._has_solved=True
        tolerance=float(p.get("body_constraint_tolerance_m",.001))
        speed_tolerance=float(p.get('speed_numerical_tolerance_mps',1e-4))
        if not np.isfinite(speed_tolerance) or speed_tolerance<0.:
            raise ValueError('速度数值容差必须是有限非负m/s')
        braking=strategy['b_pref']
        origin=scene.ego.position.copy();angle=scene.ego.heading
        speed=float(np.linalg.norm(scene.ego.velocity));initial=np.array([0.,0.,0.,speed])
        build_seconds=0.
        dynamics_key=(n,dt,self.substeps,wheelbase,rear)
        if not hasattr(self,'dynamics') or self.dynamics_key!=dynamics_key:
            self.dynamics=Dynamics(n,dt,self.substeps,scene.ego.length,wheelbase,rear);self.dynamics_key=dynamics_key
            self.qp=QuadraticSolver(2*n,int(p.get('qp_max_iterations',600)),float(p.get('qp_tolerance',1e-6)))
            build_seconds=self.dynamics.build_seconds
        ego_s=project_polyline(origin,scene.route,scene.diagnostics.get("route_s"),angle)[0]
        full_arc=polyline_lengths(scene.route)
        lookahead=self.references.p['lookahead_m']
        spacing=self.references.p['sample_m']
        start_arc=max(0.,ego_s-20);end_arc=min(full_arc[-1],ego_s+lookahead)
        global_reference=clean_polyline(world_to_ego(sample_polyline(scene.route,np.linspace(start_arc,end_arc,max(2,int(np.ceil((end_arc-start_arc)/spacing))+1))),origin,angle))
        global_arc=polyline_lengths(global_reference)
        new_goal_active=self.goals.revision!=goal_revision_before and active_goal is not None
        selection=self.references.select(scene,predictions,answer,hazard=bool(scene.rules.get('hazard_changed')))
        lane_table={lane.id:lane for lane in scene.lanes}
        target_lane=lane_table.get(selection.diagnostics['target_lane_id'])
        road_center=selection.road_center
        local_arc=polyline_lengths(road_center)
        selected_s=project_polyline(origin,road_center,heading=angle)[0]
        local_begin=max(0.,selected_s-20.)
        local_end=min(local_arc[-1],selected_s+lookahead)
        reference=clean_polyline(world_to_ego(sample_polyline(road_center,np.linspace(local_begin,local_end,max(2,int(np.ceil((local_end-local_begin)/spacing))+1))),origin,angle))
        local_s0=project_polyline([0.,0.],reference)[0];reference_arc=polyline_lengths(reference)
        tangents=np.unwrap(np.arctan2(np.gradient(reference[:,1]),np.gradient(reference[:,0])))
        signed_curvature=np.gradient(tangents,np.maximum.accumulate(reference_arc+np.arange(len(reference_arc))*1e-9))
        curve_acceleration=float(self.config.get('rules',{}).get('curve_reference_lateral_acceleration_mps2',3.8))
        desired_speed=float(scene.rules.get('desired_speed',25.))*strategy['r_v']
        speed_profile=np.sqrt(curve_acceleration/np.maximum(np.abs(signed_curvature),1e-9))
        for k in range(len(speed_profile)-2,-1,-1):
            speed_profile[k]=min(speed_profile[k],np.sqrt(speed_profile[k+1]**2+2*braking*(reference_arc[k+1]-reference_arc[k])))
        # 规则的弧长始终属于全局导航；不能把换道路径的弧长当成停车线坐标。
        stop_local=None if stop_s is None else stop_s-start_arc
        previous_control=np.asarray(scene.diagnostics.get('previous_control',[0.,0.]),float)
        horizon=n*dt;risk_cfg=self.config.get('risk',{})
        reach=speed*horizon+.5*max(0.,float(p.get('acceleration_max_mps2',3.)))*horizon**2+np.hypot(scene.ego.length,scene.ego.width)/2+.01
        local_world=scene.drivable.intersection(shapely.box(origin[0]-reach,origin[1]-reach,origin[0]+reach,origin[1]+reach))
        if local_world.is_empty:
            # 已离开局部地图时仍向真实道路计算软距离，不能构造空边界后返回空轨迹。
            local_world=scene.drivable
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
        seed_reference,seed_arc=reference,reference_arc
        seed_tangents,seed_curvature=tangents,signed_curvature
        goal_context=None
        if active_goal is not None and modules['goal_attraction']:
            frozen=np.asarray(active_goal['goal_reference']['points'],float)
            goal_ref=world_to_ego(frozen,origin,angle)
            goal_position=world_to_ego(np.asarray(active_goal['world_goal']),origin,angle)
            sqrt_weight=np.diag([1/self.goals.p['longitudinal_scale_m'],1/self.goals.p['lateral_scale_m']])
            goal_context=(goal_ref,goal_position,sqrt_weight)
        domain_world,domain_evidence=build_lane_potential_domain(scene,front_m=max(120.,reach),rear_m=20.)
        # 势场始终在冻结车道图表内求值。
        potential_reference=goal_context[0] if goal_context is not None else clean_polyline(world_to_ego(scene.route,origin,angle))
        # 有效面在刚体旋转后仍可能因接触边浮点退化而自交。保留世界域，
        # 仅转换查询点和法向，避免修补/扩张/简化授权车道几何。
        potential_geometry=LanePotentialGeometry(potential_reference,domain_world,domain_pose=(origin,angle))
        potential_old_s=(active_goal['last_s'] if active_goal is not None else
            project_polyline(origin,scene.route,scene.diagnostics.get('route_s'),angle)[0])
        potential_s0=float(potential_old_s if active_goal else potential_geometry.chart_arc_from_polyline_s(potential_old_s))
        potential_geometry.anchor_s=potential_s0
        targets=[]
        for identity,trajectory in predictions.trajectories.items():
            actor=predictions.actors.get(identity)
            if actor is None or not actor.visible:continue
            trajectory=np.asarray(trajectory).copy();trajectory[:,2]=np.unwrap(trajectory[:,2])
            sample=np.stack([np.interp(np.arange(n+1)*dt,predictions.times,trajectory[:,j]) for j in range(4)],axis=1)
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
        attention_rows=attention_answer.attention if attention_answer is not None else []
        attention={str(a.get('id',a.get('entity_id',''))):1/max(1,int(a.get('rank',i+1))) for i,a in enumerate(attention_rows)}
        clearance=float(risk_cfg.get('body_clearance_margin_m',.05))
        increment=float(risk_cfg.get('attention_increment',1.))
        max_a=float(p.get('acceleration_max_mps2',3));min_a=float(p.get('acceleration_min_mps2',-6))
        max_delta=float(p.get('steering_abs_max_rad',.6));max_jerk=float(p.get('jerk_abs_max_mps3',8));max_rate=float(p.get('steering_rate_abs_max_radps',.8));max_lat=float(p.get('lateral_acceleration_abs_max_mps2',4.89))
        max_speed=min(float(p.get('maximum_speed_mps',33.3333333)),float(scene.rules.get('speed_limit',33.3333333)))
        limits_at=lane_speed_limits(scene,p['maximum_speed_mps'])
        ahead_limits=limits_at(ego_to_world(reference,origin,angle))
        for k in range(len(ahead_limits)-2,-1,-1):
            ahead_limits[k]=min(ahead_limits[k],np.sqrt(ahead_limits[k+1]**2+2*braking*(reference_arc[k+1]-reference_arc[k])))
        weights={key[2:]:value for key,value in strategy.items() if key.startswith('w_')}
        weights.update(p['weights'])
        norm=p['normalization']
        penalties=p['safety_penalties']
        scales={key:float(norm.get(key,default)) for key,default in [('position_m',3.5),('heading_rad',.5),('speed_mps',10),('acceleration_mps2',3),('steering_rad',.6),('jerk_mps3',8),('steering_rate_radps',.8),('progress_m',30)]}
        # 同一几何参考上的前方实体包络。只使用已纳入规划的当前/预测信息。
        headway=strategy['headway'];follow_gap=float(p.get('follow_min_gap_m',2.))
        terminal_braking=float(p.get('terminal_braking_mps2',4.))
        if headway<=0 or terminal_braking<=0 or follow_gap<0:
            raise ValueError('跟驰时距、制动减速度必须为正，停车间距不得为负')
        stationary_speed=self.config['prediction']['low_speed_mps']
        projected_actors=[]
        for actor,sample,_ in targets:
            ss,offset,unit,_=_path_projection(sample[:,:2],reference)
            normal=np.column_stack((-unit[:,1],unit[:,0]))
            lateral=np.sum(offset*normal,axis=1)
            phi=sample[:,2]-np.arctan2(unit[:,1],unit[:,0])
            along,across,_=body_support(phi,actor)
            vs=sample[:,3]*np.cos(phi)
            eligible=((sample[:,3]<=stationary_speed)|(actor.kind=='static_obstacle')|
                      (vs>np.abs(sample[:,3]*np.sin(phi))))
            projected_actors.append((actor.id, ss, lateral, along, across, np.maximum(0.,vs),eligible))

        def leads(states,indices,projection):
            ss,offset,unit,interior=projection
            phi=states[:,2]-np.arctan2(unit[:,1],unit[:,0])
            along,across,rotation=body_support(phi,scene.ego)
            lateral=offset[:,1]*unit[:,0]-offset[:,0]*unit[:,1]
            rear_s=np.full(len(ss),np.inf)
            velocity=np.zeros(len(ss))
            ids=np.full(len(ss),None,object)
            for identity,other_s,other_d,length,width,vs,eligible in projected_actors:
                overlap=np.abs(other_d[indices]-lateral)<=width[indices]+across+clearance
                candidate=other_s[indices]-length[indices]
                mask=overlap & eligible[indices] & (other_s[indices]>ss) & (candidate<rear_s)
                rear_s[mask]=candidate[mask]
                velocity[mask]=vs[indices][mask]
                ids[mask]=identity
            # 活动道路分段内，车头投影由当前实体朝向决定。
            front_partial=np.column_stack((unit*interior[:,None],rotation,np.zeros(len(ss))))
            return rear_s-ss-along,velocity,ids.tolist(),front_partial

        first_gap,_,first_ids,_=leads(initial[None],np.array([0]),_path_projection(initial[None,:2],reference))
        difference=np.eye(n)-np.eye(n,k=-1);accel_selector=np.eye(2*n)[::2];steer_selector=np.eye(2*n)[1::2]
        # 导航连接已按同一自行车模型积分并验收车体朝向。变曲率段不能
        # 再以稳态圆弧公式重造姿态，否则同一中心线也可能产生越线初值。
        # 只给完全相同的纯导航参考使用；模型目标/主动换道有自己的参考。
        seed_connections=[]
        if (np.array_equal(road_center,scene.route) and
                np.isclose(wheelbase,scene.ego.length,rtol=0.,atol=1e-9) and
                np.isclose(rear,scene.ego.length/2,rtol=0.,atol=1e-9)):
            for connection in confirmed_navigation_connections(scene).values():
                points=world_to_ego(connection['points'],origin,angle)
                derivatives=np.gradient(points,axis=0)
                seed_connections.append(dict(points=points,arc=polyline_lengths(points),
                    headings=np.unwrap(connection['headings']-angle),
                    tangents=np.unwrap(np.arctan2(derivatives[:,1],derivatives[:,0])),
                    width_m=connection['width_m']))
        def seed():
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
                preview=max(scene.ego.length,state[3]*strategy['goal_preview_s'])
                bias=-d
                if goal_context is not None:
                    remaining=active_goal['s_goal_m']-active_goal['last_s']-max(0.,s-local_s0)
                    if remaining>0:
                        preview=max(scene.ego.length,min(remaining,preview))
                        bias+=project_polyline(goal_position,reference)[1]
                steer=feed+float(wrap_angle(heading-state[2]))+np.arctan2(bias,preview)
                desired=min(float(np.interp(s,reference_arc,ahead_limits)),desired_speed,speed+strategy['a_pref']*(step_index+1)*dt,
                    np.sqrt(max_lat*rear/max(abs(np.sin(np.arctan(axle_ratio*np.tan(steer)))),.001)),
                    float(np.interp(s,reference_arc,speed_profile)))
                gap,vs,_,_=leads(state[None],np.array([step_index]),_path_projection(state[None,:2],reference))
                follow_speed,_=_following_speed_with_slope(gap,vs,follow_gap,headway,braking)
                desired=min(desired,float(follow_speed[0]))
                if stop_local is not None:
                    global_s=project_polyline(state[:2],global_reference)[0]
                    desired=min(desired,np.sqrt(max(0.,2*braking*(stop_local-global_s-scene.ego.length/2))))
                # 对下一时刻标量速度做一步反演。停车初值使用剩余距离对应的匀减速。
                if stop_local is not None:
                    remaining=stop_local-global_s-scene.ego.length/2
                    if remaining>0.:
                        desired=min(desired,state[3]-dt*min(braking,state[3]**2/(2*remaining)))
                control=np.clip([np.clip((desired-state[3])/dt,last[0]-max_jerk*dt,last[0]+max_jerk*dt),np.clip(steer,last[1]-max_rate*dt,last[1]+max_rate*dt)],[min_a,-max_delta],[max_a,max_delta])
                control[0]=max(control[0],-brake_acceleration_limit(max(0.,state[3]),dt,max_jerk))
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
        else:
            warm_rejection=None
        warm=warm_rejection is None
        shifted_steps=min(n-1,max(0,int(round(age/dt)))) if warm else 0
        controls=(np.vstack((cached[shifted_steps:],np.repeat(cached[-1:],shifted_steps,axis=0)))
                  if warm else seed())
        if warm and (switched or reference_changed or new_goal_active):
            blend=p['switch_blend']
            controls=(1-blend)*controls+blend*seed()
        def project(value):
            result=_project_executable_controls(value,speed,dt,min_a,max_a,max_delta)
            # QP有限容差可能让变化率越界，将控制投影后再完整重积分及非线性复核。
            v=speed
            last=previous_control
            for row in result:
                low=max(min_a,last[0]-max_jerk*dt,-brake_acceleration_limit(max(0.,v),dt,max_jerk))
                high=min(max_a,last[0]+max_jerk*dt)
                row[0]=np.clip(row[0],low,max(low,high))
                row[1]=np.clip(row[1],last[1]-max_rate*dt,last[1]+max_rate*dt)
                v+=dt*row[0]
                last=row
            return result
        controls=project(controls)
        initial_body=shapely.polygons(body_vertices(initial[None,:],scene.ego.length,scene.ego.width))[0]
        initial_safety={'on_road':bool(shapely.covers(accepted_road,initial_body)),
                        'speed_limit':bool(speed<=max_speed+speed_tolerance)}
        initial_safety['potential_domain']=bool(potential_geometry.domain_contains(initial[:2])[0])
        for actor,sample,_ in targets:
            if actor.kind=='pedestrian':
                gap,_=circle_gap(initial[None,:],sample[:1,:2],actor.radius or actor.width/2,scene.ego.length,scene.ego.width)
            else:
                gap,_=rectangle_gap(initial[None,:],sample[:1],scene.ego.length,scene.ego.width,actor.length,actor.width)
            initial_safety['actor_clearance:'+actor.id]=bool(gap[0]>=clearance-1e-8)
        initial_safety['noncrossable_line']=all(initial_body.distance(item['geometry'])>=clearance-1e-8 for item in physical_lines.values())
        if stop_local is not None:
            initial_safety['yield_stop_line']=bool(np.max(project_polyline(np.asarray(initial_body.exterior.coords)[:4],global_reference)[0])<=stop_local+tolerance)
        labels=['road_clearance','nonnegative_speed','speed_limit','jerk','steering_rate','lateral_acceleration']
        labels.extend('actor_clearance:'+actor.id for actor,_,_ in targets)
        if physical_lines:labels.append('noncrossable_line_clearance')
        if stop_local is not None:labels.append('yield_stop_line')
        evaluations={'values':0,'linearizations':0,'value_seconds':0.,'linearization_seconds':0.,'geometry_seconds':0.}

        def dense_check(controls,dense):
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
                line_ok &= line_distance>=clearance-1e-8
            actor_ok=np.ones(len(dense),bool);contacts=[];minimum=np.inf
            for actor,sample,_ in targets:
                other=np.stack([np.interp(times,np.arange(n+1)*dt,sample[:,j]) for j in range(4)],axis=1)
                if actor.kind=='pedestrian':
                    distance,_=circle_gap(dense,other[:,:2],actor.radius or actor.width/2,scene.ego.length,scene.ego.width)
                else:
                    distance,_=rectangle_gap(dense,other,scene.ego.length,scene.ego.width,actor.length,actor.width)
                minimum=min(minimum,float(np.min(distance-clearance)))
                actor_ok &= distance>=clearance-1e-8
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
            return {'valid':bool(inside.all() and domain_inside.all() and line_ok.all() and actor_ok.all() and stop_ok),
                'substep_s':sub_dt,'samples':len(dense),'actor_clearance_min_m':None if not np.isfinite(minimum) else minimum,
                'offroad_samples':int((~inside).sum()),'line_violation_samples':int((~line_ok).sum()),
                'line_clearance_min_m':None if not np.isfinite(line_clearance_minimum) else line_clearance_minimum,
                'outside_potential_domain_samples':int((~domain_inside).sum()),
                'stop_line_passed':not stop_ok,'predicted_contacts':contacts,
                'limitation':'物理子步离散复核，不是连续时间碰撞证明；周车未来来自预测'}

        def terms(controls,is_brake=False):
            value_started=time.perf_counter();evaluations['values']+=1
            # 线搜索只需真实原值；只有进入下一次QP的名义点才计算控制导数。
            dense_states=self.dynamics.dense_rollout(controls,initial)
            states=dense_states[::self.substeps];current=states[1:]
            field_projection=potential_geometry.project_sequence(states[:,:2],potential_s0)
            field_query={key:value[1:] for key,value in field_projection.items()}
            geometry_started=time.perf_counter()
            road_projection=_path_projection(current[:,:2],reference)
            s,offset,s_tangent,s_interior=road_projection
            heading,heading_derivative=_interpolate_with_slope(s,reference_arc,tangents)
            net_gap,lead_speed,lead_ids,front_support=leads(current,np.arange(1,n+1),road_projection)
            navigation_s,_,navigation_tangent,navigation_interior=_path_projection(current[:,:2],global_reference)
            vertices=body_vertices(current,scene.ego.length,scene.ego.width);polygons=shapely.polygons(vertices)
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
            dense_limits=limits_at(ego_to_world(dense_states[1:,:2],origin,angle))
            speed_slack=dense_limits-dense_states[1:,3]
            node_limits=dense_limits[self.substeps-1::self.substeps]
            minima=[min(float(road_distance.min()),extra_road_minimum),float(current[:,3].min()),float(speed_slack.min()),float((max_jerk*dt-np.abs(delta[:,0])).min()),float((max_rate*dt-np.abs(delta[:,1])).min()),float((max_lat-np.abs(lateral)).min())]
            evaluations['geometry_seconds']+=time.perf_counter()-geometry_started
            residuals=[];jacobians=[];components={}
            def residual(name,value,jac,weight,scale=1.):
                factor=np.sqrt(float(weight)/n)/scale
                residuals.append(np.asarray(value)*factor);jacobians.append((jac,factor))
                components[name]=components.get(name,0.)+float(weight)*float(np.sum(np.asarray(value)**2))/n/scale**2
            def penalty(name,margin,jac,scale=1.):
                # 正部平方在零点一阶连续；穿透时保留几何导数，不使用截断APF的零梯度。
                margin=np.asarray(margin);active=margin<0.
                derivative=lambda c:(jac(c) if callable(jac) else np.asarray(jac))*active[:,None]
                residual('penalty_'+name,np.minimum(margin,0.),derivative,penalties.get(name,100.),scale)
                # 在线性化子问题预留迭代误差，不减小最终几何净距。
                guard=tolerance if name in ('noncrossable_line_clearance','actor_clearance','terminal_stopping','potential_domain') else 0.
                if name=='terminal_stopping':
                    # 终端停车距离按连续积分，位移由子步左端速度积分。
                    # 仅在QP中留半个物理步的行程抵消离散化/线性化误差，静止时为零。
                    guard=max(0.,current[-1,3])*dt/(2*self.substeps)
                if name=='lateral_acceleration':
                    guard=max_lat*p['qp_tolerance']
                rows.append(jac);lower.append(guard-margin);upper.append(np.full(len(margin),np.inf))
            penalty('road_clearance',road_distance.ravel()+tolerance,road_jac)
            domain_inside=field_projection['domain_valid'][1:]
            # 弯道连接处可能只有物理子步越出车道域。QP和验收覆盖相同的时刻。
            domain_margin,domain_normal=potential_geometry.domain_clearance(dense_states[1:,:2])
            nodes=slice(self.substeps-1,None,self.substeps)
            penalty('potential_domain',domain_margin[nodes],
                lambda c:np.einsum('ni,nij->nj',domain_normal[nodes],c['sens'][:,:2]))
            near_domain=np.flatnonzero(((np.arange(len(domain_margin))+1)%self.substeps!=0) &
                (domain_margin<=np.maximum(0.,dense_states[1:,3])*dt+tolerance))
            if len(near_domain):
                rows.append(lambda c:np.einsum('ni,nij->nj',domain_normal[near_domain],c['dense'][near_domain,:2]))
                lower.append(tolerance-domain_margin[near_domain])
                upper.append(np.full(len(near_domain),np.inf))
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
            penalty('speed_limit',node_limits-current[:,3],lambda c:-c['sens'][:,3],scales['speed_mps'])
            # 段内速度单调，限速变化的两侧需要额外的子步行。
            edges=np.flatnonzero(np.diff(dense_limits))
            if len(edges):
                edge_rows=np.unique(np.r_[edges,edges+1])
                rows.append(lambda c:c['dense'][edge_rows,3])
                lower.append(np.full(len(edge_rows),-np.inf))
                upper.append(speed_slack[edge_rows])
            penalty('lateral_acceleration',max_lat-np.abs(lateral),
                    lambda c:-np.sign(lateral)[:,None]*lateral_jac(c),max_lat)
            # 最后一个控制段后按最大jerk释放至零，所有中间速度必须非负。
            # 与时域内的jerk、非负速度行合起来，等价于逐段的制动释放包络。
            release=np.arange(1,int(np.ceil(-min_a/(max_jerk*dt))),dtype=float)
            release_speed=current[-1,3]+dt*release*(controls[-1,0]+max_jerk*dt*(release+1)/2)
            rows.append(lambda c:c['sens'][-1,3]+dt*release[:,None]*accel_selector[-1])
            lower.append(-release_speed)
            upper.append(np.full(len(release),np.inf))
            rows.extend([difference@accel_selector,difference@steer_selector])
            lower.extend([-max_jerk*dt-delta[:,0],-max_rate*dt-delta[:,1]])
            upper.extend([max_jerk*dt-delta[:,0],max_rate*dt-delta[:,1]])
            curve,curve_slope=_interpolate_with_slope(s,reference_arc,speed_profile)
            limit_envelope,limit_slope=_interpolate_with_slope(s,reference_arc,ahead_limits)
            bounds={'scene':np.full(n,desired_speed),'speed_limit':node_limits,'ahead_limit':limit_envelope,
                    'curve':curve,'acceleration':speed+strategy['a_pref']*dt*np.arange(1,n+1)}
            bounds['follow'],follow_slope=_following_speed_with_slope(net_gap,lead_speed,follow_gap,headway,braking)
            speed_direction=np.zeros((n,4))
            stop_key='yield' if any(item.get('active') for item in self.rule_evidence) else 'stop'
            if stop_local is not None:
                bounds[stop_key],stop_slope=_stop_speed_with_slope(navigation_s,stop_local,scene.ego.length,braking)
            stack=np.stack(list(bounds.values()))
            active=np.array(list(bounds))[np.argmin(stack,axis=0)]
            target=np.min(stack,axis=0)
            speed_direction[:,:2]=(active=='curve')[:,None]*curve_slope[:,None]*s_tangent*s_interior[:,None]
            speed_direction[:,:2]+=(active=='ahead_limit')[:,None]*limit_slope[:,None]*s_tangent*s_interior[:,None]
            speed_direction+=(active=='follow')[:,None]*follow_slope[:,None]*front_support
            if stop_local is not None:
                speed_direction[:,:2]+=(active==stop_key)[:,None]*stop_slope[:,None]*navigation_tangent*navigation_interior[:,None]
            headway_margin=net_gap-follow_gap-headway*current[:,3]
            front_jac=lambda c:np.einsum('ni,nij->nj',front_support,c['sens'])
            residual('penalty_following_headway',np.minimum(headway_margin,0.),
                lambda c:(-front_jac(c)-headway*c['sens'][:,3])*(headway_margin<0.)[:,None],
                penalties['following_headway'],scales['position_m'])
            heading_error=wrap_angle(current[:,2]+beta-heading)
            heading_curvature=heading_derivative[:,None]
            heading_jac=lambda c:c['sens'][:,2]+bp[:,None]*steer_selector-heading_curvature*c['sj']
            residual('heading',heading_error,heading_jac,weights.get('heading',1),scales['heading_rad'])
            # 终端偏好只惩罚实体越出目标车道横向区域的部分。
            normal=np.array([-s_tangent[-1,1],s_tangent[-1,0]])
            lateral_end=float(offset[-1]@normal)
            phi=current[-1,2]-np.arctan2(s_tangent[-1,1],s_tangent[-1,0])
            cs,sn=np.cos(phi),np.sin(phi)
            half_width=(scene.ego.width*abs(cs)+scene.ego.length*abs(sn))/2
            width_slope=(-scene.ego.width*np.sign(cs)*sn+scene.ego.length*np.sign(sn)*cs)/2
            width=target_lane.width if target_lane else scene.ego.width
            overflow=max(0.,abs(lateral_end)+half_width-width/2)
            band_partial=np.r_[np.sign(lateral_end)*normal,width_slope,0.]*(overflow>0)
            residual('terminal_band',np.array([overflow]),lambda c:(band_partial@c['sens'][-1])[None,:],
                     n*weights['terminal_band'],scales['position_m'])
            residual('terminal_heading',heading_error[-1:],lambda c:heading_jac(c)[-1:],
                     n*weights['terminal_heading'],scales['heading_rad'])
            goal_evidence=None
            goal_constant=0.
            if goal_context is not None:
                goal_ref,goal_position,sqrt_weight=goal_context
                goal_residual,goal_jacobian,goal_evidence=first_arrival_residual(states[:,:2],goal_ref,
                    active_goal['s_goal_m'],goal_position,sqrt_weight,active_goal['last_s'],
                    frenet_geometry=potential_geometry,projection=field_projection,
                    goal_d=active_goal['local_goal']['d_m'])
                factors=np.sqrt([strategy['lambda_s'],strategy['lambda_d']])
                goal_residual*=factors
                goal_jacobian*=factors[:,None,None]
                goal_jac=lambda c:np.einsum('rni,nij->rj',goal_jacobian,c['all'][:,:2])
                # 一次事件势能0.5*w*||D(F(p_hit)-F(g))||²-C，不随节点数稀释。
                residual('goal_attraction',goal_residual,goal_jac,.5*self.goals.p['attraction_weight']*n)
                goal_constant=float(self.goals.p['potential_shift'])
                components['goal_attraction']-=goal_constant
                goal_evidence['potential_shift']=goal_constant
            residual('speed',current[:,3]-target,lambda c:c['sens'][:,3]-np.einsum('ni,nij->nj',speed_direction,c['sens']),weights.get('speed',1),scales['speed_mps'])
            for index,key,scale,selector in [(0,'acceleration','acceleration_mps2',accel_selector),(1,'steering','steering_rad',steer_selector)]:
                residual(key,controls[:,index],selector,weights.get(key,.1 if index==0 else .2),scales[scale])
            residual('jerk',delta[:,0]/dt,difference@accel_selector/dt,weights.get('jerk',.2),scales['jerk_mps3'])
            residual('steering_rate',delta[:,1]/dt,difference@steer_selector/dt,weights.get('steering_rate',.2),scales['steering_rate_radps'])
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
                penalty('actor_clearance',gap-clearance,
                        lambda c,partial=partial:np.einsum('ni,nij->nj',partial,c['sens']))
                minima.append(float((gap-clearance).min()))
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
                    lower.append(clearance+tolerance-signed[intermediate_indices])
                    upper.append(np.full(len(intermediate_indices),np.inf))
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
            # 时域末端仍保留停车空间。车体前缘而非中心到障碍物的距离。
            terminal_margins=[]
            if np.isfinite(net_gap[-1]):
                gap_end=net_gap[-1]-follow_gap
                stopping_difference=max(0.,(current[-1,3]**2-lead_speed[-1]**2)/(2*terminal_braking))
                terminal_gap=gap_end-stopping_difference
                def terminal_follow_jac(c):
                    dv=current[-1,3]/terminal_braking if current[-1,3]>lead_speed[-1] else 0.
                    return (-front_jac(c)[-1]-dv*c['sens'][-1,3])[None,:]
                penalty('terminal_stopping',np.array([terminal_gap]),terminal_follow_jac)
                terminal_margins.append(terminal_gap)
            if stop_local is not None:
                # 两个前角同时到达时约束二者，避免QP交替牺牲另一角的停车空间。
                terminal_gaps=stop_local-corner_s[-1]-current[-1,3]**2/(2*terminal_braking)
                units=np.column_stack((np.cos(corner_heading[-1]),np.sin(corner_heading[-1])))
                arms_end=vertices[-1]-current[-1,:2]
                end_partial=np.c_[units,units[:,1]*arms_end[:,0]-units[:,0]*arms_end[:,1],np.zeros(4)]
                end_partial[(corner_s[-1]<=1e-9)|(corner_s[-1]>=global_arc[-1]-1e-9)]=0.
                def terminal_line_jac(c):
                    return -end_partial@c['sens'][-1]-current[-1,3]/terminal_braking*c['sens'][-1,3]
                penalty('terminal_stopping',terminal_gaps,terminal_line_jac)
                terminal_margins.append(float(terminal_gaps.min()))
            evaluations['geometry_seconds']+=time.perf_counter()-geometry_started
            # 进度始终沿公开导航计算。
            progress=-float(weights.get('progress',1))*(navigation_s[-1]-(ego_s-start_arc))/scales['progress_m'];components['progress']=progress
            residual_vector=np.concatenate(residuals)
            objective=float(residual_vector@residual_vector+progress-goal_constant)
            for key in ('actor_risk','goal_attraction','heading'):components.setdefault(key,0.)
            metrics={name:value for name,value in zip(labels,minima)}
            metrics['potential_domain']=float(domain_margin.min())
            metrics['brake_release']=float(release_speed.min())
            if terminal_margins:metrics['terminal_stopping']=float(min(terminal_margins))
            control_margin=float(min(np.min(controls[:,0]-min_a),np.min(max_a-controls[:,0]),
                                     np.min(max_delta-np.abs(controls[:,1]))))
            metrics['control_box']=control_margin
            valid=(np.isfinite(states).all() and np.isfinite(controls).all() and minima[1]>=-1e-8
                   and control_margin>=-1e-8 and np.isfinite(objective))
            dense=dense_check(controls,dense_states)
            safety_feasible=(all(initial_safety.values()) and all(value>=-(speed_tolerance if key=='speed_limit' else
                             tolerance if key in ('road_clearance','yield_stop_line') else 1e-7)
                             for key,value in metrics.items())
                             and dense['valid']
                             and bool(domain_inside.all()) and field_invalid==0
                             and (goal_evidence is None or goal_evidence['potential_valid'])
                             and bool(np.all(shapely.covers(accepted_road,polygons))))
            result=dict(states=states,controls=controls.copy(),objective=objective,components=components,
                lower=np.concatenate(lower),upper=np.concatenate(upper),minima=metrics,valid=bool(valid),polygons=polygons,
                lead_ids=first_ids+lead_ids, speed_target=dict(values=target.tolist(),active=active.tolist(),
                    bounds={key:[float(v) if np.isfinite(v) else None for v in values] for key,values in bounds.items()}),
                following_headway_minimum=(float(np.min(headway_margin)) if np.isfinite(headway_margin).any() else None),
                safety_feasible=bool(safety_feasible),dense_validation=dense,is_brake=bool(is_brake),
                violation=max(0.,-min(metrics.values()),-control_margin),goal_evidence=goal_evidence,
                potential_invalid_samples=field_invalid)
            def linearize():
                linearization_started=time.perf_counter();evaluations['linearizations']+=1
                sensitivity=self.dynamics.sensitivity(controls,initial)
                sens=sensitivity[1:]
                sj=np.einsum('ni,nij->nj',s_tangent,sens[:,:2])
                sj[~s_interior]=0.
                context={'all':sensitivity,'sens':sens,'sj':sj}
                if len(edges) or len(near_domain) or (physical_lines and len(intermediate_indices)):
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
            evaluations['value_seconds']+=time.perf_counter()-value_started
            return result

        solver_started=time.perf_counter();budget=float(p.get('cold_start_budget_s',.5) if cold_start else p.get('solver_wall_budget_s',.1));deadline=started+budget
        def preference(value):
            # 正常安全解永远优于低成本不安全解；不可行名义点只用于寻找可行改进。
            return (not value['safety_feasible'],0. if value['safety_feasible'] else value['violation'],value['objective'])
        qp_before=(self.qp.cache_builds,self.qp.cache_hits,self.qp.setup_seconds)
        statuses=[];last=None;initial_diagnostics=[];qp_seconds=0.;iterations=0
        nominal=terms(controls)
        nominal_source='shifted_previous' if warm else 'navigation_seed'
        def record_initial(value,source):
            initial_diagnostics.append({'source':source,'minimum':min(value['minima'].values()),
                'minimum_by_group':value['minima'],'cost':value['objective'],'cost_terms':value['components']})
        record_initial(nominal,nominal_source)
        initial_guess_source=nominal_source
        if not nominal['valid']:
            raise ValueError('MPC当前帧初值未通过动力学与控制边界验收')
        # 优化未改进、未收敛或超时都不会丢掉当前帧已经重新验收的控制轨迹。
        nominal['initialization_source']=nominal_source
        nominal['candidate_source']='validated_current_initialization'
        accepted=nominal
        trust=np.tile([float(p.get('sqp_trust_acceleration_mps2',1.5)),float(p.get('sqp_trust_steering_rad',.15))],n)
        last_iteration_seconds=0.;iteration_history=[];termination='iteration_limit'
        mode=self.config.get('memory',{}).get('mode','collect')
        max_iterations=p['formal_sqp_max_iterations' if mode=='formal' else 'development_sqp_max_iterations']
        for iteration in range(0 if _brake_only else max_iterations):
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
                step,success,status,spent=self.qp.solve(nominal['hessian'],nominal['gradient'],nominal['matrix'],nominal['lower'],nominal['upper'],low,high)
            except (RuntimeError,np.linalg.LinAlgError) as exc:
                statuses.append(f'QP数值异常：{type(exc).__name__}: {exc}')
                termination='qp_failure';break
            statuses.append(status);qp_seconds+=spent;iterations+=1
            if not success or not np.all(np.isfinite(step)):
                termination='qp_failure';break
            candidates=[]
            evaluation_seconds=0.
            for search,step_size in enumerate(p['line_search']):
                if search and time.perf_counter()+evaluation_seconds*1.2+.001>=deadline:break
                evaluation_started=time.perf_counter()
                proposed=controls+(step.reshape(n,2)*step_size)
                proposed=project(proposed)
                candidate=terms(proposed)
                candidate['initialization_source']=nominal_source
                candidate['candidate_source']='optimized_qp_line_search'
                exact=candidate['valid']
                if exact and preference(candidate)<preference(accepted):accepted=candidate
                candidates.append(candidate)
                evaluation_seconds=time.perf_counter()-evaluation_started
                if exact and preference(candidate)<=preference(nominal):break
            if not candidates:
                termination='control_projection_infeasible';break
            pool=[accepted]
            next_nominal=min([*pool,*[value for value in candidates if value['valid']]],key=preference)
            improvement=abs(next_nominal['objective']-nominal['objective'])
            step_norm=float(np.linalg.norm(step,np.inf))
            iteration_history.append({'iteration':iteration+1,'nominal_cost':nominal['objective'],
                'candidate_cost':next_nominal['objective'],'absolute_cost_change':improvement,
                'qp_step_inf':step_norm,'gradient_inf':float(np.linalg.norm(nominal['gradient'],np.inf)),
                'candidate_valid':next_nominal['valid'],'candidate_violation':next_nominal['violation'],
                'candidate_safety_feasible':next_nominal['safety_feasible'],
                'candidate_dense_validation':next_nominal['dense_validation'],
                'qp_residuals':dict(getattr(self.qp,'last_diagnostics',{}))})
            unchanged=next_nominal is nominal
            controls=next_nominal['controls'];nominal=next_nominal;last=nominal
            last_iteration_seconds=time.perf_counter()-iteration_started
            # 目标变化很小也可能只是停在低速平台，不能据此宣布收敛。
            # 小优化步才允许提前结束；QP残差同时保存以便核查原因。
            if step_norm<1e-5:
                termination='small_qp_step';break
            if unchanged:
                # 没有可接受步长，重复解完全相同的QP不会产生新候选。
                termination='no_improving_step';break
        if _brake_only or not accepted['safety_feasible']:
            # 与语义目标无关的本车道制动，重新积分本帧，不复用未经验收的旧控制。
            brake_reference=global_reference
            lane_table={lane.id:lane for lane in scene.lanes}
            own=self.references._lane(scene,lane_table)
            if own is not None:
                # 交叉口几何最近标签可能是直行连接段。制动仍沿已知导航
                # 相容中心延伸，不能突然跟随错误分支，也不继承VLM目标。
                brake_reference=clean_polyline(world_to_ego(
                    self.references._continuation(scene,own,lane_table),origin,angle))
            brake_arc=polyline_lengths(brake_reference)
            brake_tangents=np.unwrap(np.arctan2(np.gradient(brake_reference[:,1]),np.gradient(brake_reference[:,0])))
            brake_curvature=np.gradient(brake_tangents,brake_arc+np.arange(len(brake_arc))*1e-9)
            def brake_controls():
                trajectory=[];state=initial.copy();last=previous_control.copy();release_conflicts=[]
                for step_index in range(n):
                    s,_,_=project_polyline(state[:2],brake_reference,heading=state[2])
                    # 弯中制动仍需曲率前馈和质心侧偏补偿；仅反馈航向误差会
                    # 在已对齐切向时把转角拉回零，使制动轨迹驶向弯道外缘。
                    kappa=float(np.interp(s,brake_arc,brake_curvature))
                    feed=np.arctan(wheelbase*kappa/np.sqrt(max(.01,1-(rear*kappa)**2)))
                    target_heading=float(np.interp(s,brake_arc,brake_tangents))-np.arctan(axle_ratio*np.tan(feed))
                    desired_steer=feed+float(wrap_angle(target_heading-state[2]))
                    acceleration=min_a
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
                    trajectory.append(command);state=propagate(state,command,scene.ego.length,dt,self.substeps,wheelbase,rear);last=command
                return np.asarray(trajectory),release_conflicts
            # 不枚举停车模式。仅保留一组jerk受限的最大可释放制动，单列紧急状态。
            braking_controls,release_conflicts=brake_controls()
            accepted=terms(braking_controls,is_brake=True)
            if not accepted['valid']:
                raise RuntimeError('当前状态不能形成有限有界制动控制，拒绝伪造有效轨迹')
            accepted['braking_release_conflicts']=release_conflicts
            if release_conflicts:
                accepted['safety_feasible']=False
            accepted['initialization_source']='lane_maximum_brake'
            accepted['candidate_source']='current_state_braking'
            accepted['braking_risk_metrics']={
                'distance_m':float(dt*np.sum(accepted['states'][:-1,3]
                    +.5*(1.-1./self.substeps)*dt*braking_controls[:,0])),
                'terminal_speed_mps':float(accepted['states'][-1,3])}
            termination='validated_brake' if accepted['safety_feasible'] else 'emergency_braking_no_certified_solution'
        execution_mode='emergency_brake' if accepted.get('is_brake') else 'normal'
        elapsed=time.perf_counter()-started
        diagnostics={'solver_seconds':time.perf_counter()-solver_started,'planning_seconds':elapsed,'solver_status':statuses,
            'planning_object_selection':object_selection,'execution_mode':execution_mode,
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
                'goal_event':'first_crossing_in_frozen_lane_chart'},
            'emergency':execution_mode=='emergency_brake',
            'braking_release_conflicts':accepted.get('braking_release_conflicts',[]),
            'braking_risk_metrics':accepted.get('braking_risk_metrics'),
            'dense_validation':accepted['dense_validation'],
            'following':{'lead_ids':accepted['lead_ids'],'minimum_gap_m':follow_gap,'time_headway_s':headway,'terminal_braking_mps2':terminal_braking,
                'version':'bumper-gap-time-headway-1.0','headway_is_soft_target':True,
                'initial_net_gap_m':float(first_gap[0]) if np.isfinite(first_gap[0]) else None,
                'desired_initial_net_gap_m':follow_gap+headway*speed if np.isfinite(first_gap[0]) else None,
                'minimum_predicted_headway_margin_m':accepted['following_headway_minimum'],
                'eligibility_rule':'moving_longitudinal_velocity_gt_abs_lateral_velocity_or_stationary_corridor_blocker',
                'stationary_speed_threshold_mps':stationary_speed,
                'entity_collision_target_ids':[actor.id for actor,_,_ in targets]},
            'strategy':strategy,'semantic_rejection':semantic_reason,'semantic_modules':dict(modules),
            'requested_pair':list(pair) if answer else None,
            'strategy_since':self.intent_since,'model_source_frame':answer.frame_id if answer else None,
            'model_target_lane':answer.target_lane_id if answer else None,
            'speed_target':accepted['speed_target'],'max_sqp_iterations':max_iterations,
            'vehicle_dynamics':{'reference_point':'geometric_center','wheelbase_m':wheelbase,
                'rear_axle_to_center_m':rear,'geometry_source':'platform' if scene.ego.wheelbase_m is not None else 'highway_legacy'},
            'solver_backend':'casadi_osqp_realtime_sqp','symbolic_build_seconds':build_seconds,'qp_seconds':qp_seconds,'sqp_iterations':iterations,
            'optimizer_termination':termination,'iteration_history':iteration_history,
            'initial_guess_source':initial_guess_source,
            'qp_cache_builds':self.qp.cache_builds-qp_before[0],'qp_cache_hits':self.qp.cache_hits-qp_before[1],
            'qp_setup_seconds':self.qp.setup_seconds-qp_before[2],
            'value_evaluations':evaluations['values'],'linearization_evaluations':evaluations['linearizations'],
            'value_evaluation_seconds':evaluations['value_seconds'],'linearization_seconds':evaluations['linearization_seconds'],
            'geometry_evaluation_seconds':evaluations['geometry_seconds'],
            'cold_start':cold_start,
            'local_reference':selection.diagnostics,'maneuver_before':reference_state_before['local_reference'],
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
        states=accepted['states'].copy();controls=accepted['controls'].copy()
        states[:,:2]=ego_to_world(states[:,:2],origin,angle);states[:,2]+=angle;self.previous=controls.copy();self.previous_time=scene.time
        self.previous_reference_revision=selection.revision
        diagnostics.update(objective=accepted['objective'],cost_terms=accepted['components'],candidate_source=accepted['candidate_source'],
            accepted_initialization_source=accepted['initialization_source'],
            minimum_constraint=min(accepted['minima'].values()),constraint_minima=accepted['minima'],semantic_enabled=answer is not None,
            active_goal=active_goal is not None,goal_evaluation=accepted.get('goal_evidence'),
            constraint_policy='physical_lane_v3',trajectory_available=True,
            safety_feasible=accepted['safety_feasible'],initial_safety_checks=initial_safety,
            speed_numerical_tolerance_mps=speed_tolerance,
            hard_constraint_groups=['dynamics','acceleration','steering','nonnegative_speed','jerk','steering_rate',
                'road','potential_domain','noncrossable_line','actor_clearance','speed_limit','lateral_acceleration','stop_line','terminal_stopping','brake_release'],
            soft_constraint_violations={key:max(0.,-value) for key,value in accepted['minima'].items()
                                        if key not in ('nonnegative_speed','control_box')},
            geometry_progress='closest_point_eliminated_free_progress')
        # 首控制差分锚定真实已执行控制；数值热启动不等于硬连续性保证。
        diagnostics['control_transition']={
            'previous_executed':previous_control.tolist(),
            'first_planned':controls[0].tolist(),
            'acceleration_change_mps2':float(controls[0,0]-previous_control[0]),
            'steering_change_rad':float(controls[0,1]-previous_control[1]),
        }
        result=PlanResult(scene.frame_id,scene.time,True,states,controls,diagnostics=diagnostics)
        diagnostics['planning_seconds']=time.perf_counter()-started
        diagnostics['deadline_missed']=diagnostics['planning_seconds']>budget
        return result
