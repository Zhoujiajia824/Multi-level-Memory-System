"""原帧 Frenet 目标、一次纵向到达代价及不可逆的目标生命周期。"""
from __future__ import annotations
from ..navigation_initialization import initialization_lane
from ..goals import _native_forward_evidence

from copy import deepcopy
import hashlib
import json
import numpy as np
from shapely.geometry import Point, Polygon, LineString

from ..geometry import (clean_polyline, project_polyline,
                       sample_polyline, rectangle_corners, wrap_angle)
from .lane_potential import LanePotentialGeometry
from .strategy import defaults, allowed_pairs

DEFAULTS = defaults()["local_goal"]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def build_goal_reference(scene, config=None, request_version=0):
    """冻结已确认自车导航中心线。与九宫格参考分开命名，不改变检索语义。"""
    from .local_reference import LocalReferenceManager
    parameters = {**DEFAULTS, **(config or {}).get('local_goal', {})}
    reference = clean_polyline(scene.route).copy()
    if len(reference) < 2 or not np.isfinite(reference).all():
        raise ValueError('目标参考线缺失或无效')
    s, d, _ = project_polyline(scene.ego.position, reference,
        previous_s=scene.diagnostics.get('route_s'), heading=scene.ego.heading)
    source_lane = scene.diagnostics.get('stable_navigation_lane_id', scene.ego.lane_id)
    reported_lane=source_lane;confirmation='平台已确认车道'
    reference_valid=True;reference_rejection=None
    confirmed=next((lane for lane in scene.lanes if lane.id==source_lane),None)
    recovery = initialization_lane(scene, {lane.id: lane for lane in scene.lanes})
    if recovery is not None:
        confirmed, source_lane = recovery, recovery.id
        confirmation = "按已观测车体和公开导航使用初始化参考，保留原生占道证据"
    if confirmed is not None and source_lane not in scene.route_lane_ids:
        # 环道连接重叠区的原生lane_index可能短暂落入另一公开分支。
        # 仅在非平行邻道重叠时按自车已知导航确认；不能掩盖尚未更新的平行换道参考。
        parallel=any(lane.id in scene.route_lane_ids and
            (lane.id in (confirmed.left,confirmed.right) or confirmed.id in (lane.left,lane.right))
            for lane in scene.lanes)
        choices=[]
        if not parallel:
            for lane in scene.lanes:
                if lane.id not in scene.route_lane_ids or not Polygon(lane.polygon).covers(Point(scene.ego.position)):
                    continue
                _,offset,tangent=project_polyline(scene.ego.position,lane.center,heading=scene.ego.heading)
                angle=abs(float(wrap_angle(scene.ego.heading-tangent)))
                if angle<np.pi/3:
                    choices.append((angle+abs(offset)/lane.width,lane.id,lane))
        if choices:
            confirmed=min(choices,key=lambda value:value[:2])[2];source_lane=confirmed.id
            confirmation='连接重叠区按公开自车导航、实际位置及朝向确认；未读取周车路线'
    if confirmed is not None:
        if source_lane not in scene.route_lane_ids and any(
                lane.id in scene.route_lane_ids and
                (lane.id in (confirmed.left, confirmed.right) or confirmed.id in (lane.left, lane.right))
                for lane in scene.lanes):
            # 换道已确认后，模型坐标参考随实际行驶车道更新；全局出口导航不变。
            # 不能因全局路线保留原车道ID就继续把目标解释成原中心线的偏移。
            manager = LocalReferenceManager(config or {})
            reference = manager._continuation(scene, confirmed, {lane.id: lane for lane in scene.lanes})
            s, d, _ = project_polyline(scene.ego.position, reference, heading=scene.ego.heading)
            confirmation = '已确认邻道中心，沿原公开导航分支延伸'
        foot=sample_polyline(confirmed.center,project_polyline(scene.ego.position,confirmed.center,
            heading=scene.ego.heading)[0])
        # 导航包含道路内的平滑连接段，不能要求每个点与原始折线中心完全重合。
        # 此项只检查坐标参考身份；不修改道路、车体和实体碰撞验收容差。
        deviation_limit=max(.1,(confirmed.width-scene.ego.width)/2+.1)
        if LineString(reference).distance(Point(foot))>deviation_limit:
            reference_valid=False
            reference_rejection='平台已确认车道与导航中心参考不一致；仅保留导航诊断，不接纳本帧语义目标'
    else:
        reference_valid=False
        reference_rejection='当前已确认车道缺少公开几何；不接纳本帧语义目标'
    manager = LocalReferenceManager(config or {})
    if 'maneuver_state' in scene.diagnostics:
        manager.import_state(scene.diagnostics['maneuver_state'])
    facts = manager.permissions(scene, source_lane, scene.diagnostics.get('derived_stop_s'))
    matrix = (config or {}).get('strategy',defaults()['strategy'])['compatibility_matrix']
    chart = LanePotentialGeometry(reference, scene.drivable)
    pos = chart.project(scene.ego.position, anchors=chart.chart_arc_from_polyline_s(s), require_domain=False)
    s, d = pos['s'][0], pos['d'][0]
    if not pos['coordinate_valid'][0]:
        reference_valid=False
        reference_rejection='自车在本帧Frenet图表中没有有效投影'
    version = scene.diagnostics.get('reference_revision', 0)
    verified = {}
    for lane_id in set(facts["targets"].values()):
        evidence = _native_forward_evidence(scene, lane_id)
        if evidence is not None:
            verified[lane_id] = float(evidence['verified_forward_until_m'])
    identity = _digest({'points': reference.tolist(), 'lanes': scene.route_lane_ids,
                        'stable_lane': source_lane, 'revision': version, 'verified': verified})
    return {'frame_id': scene.frame_id, 'time': float(scene.time),
        'reference_id': identity, 'reference_version': version,
        'verified_forward_m': verified,
        'request_version': int(request_version), 'points': reference.tolist(),
        's_ego_m': float(s), 'd_ego_m': float(d), 'source_lane_id': source_lane,
        'reported_lane_id':reported_lane,'lane_confirmation':confirmation,
        'semantic_reference_valid':reference_valid,'reference_rejection':reference_rejection,
        'source_pose': [*scene.ego.position.tolist(), float(scene.ego.heading)],
        'vehicle_constraints': {'steering_abs_max_rad':float((config or {}).get('mpc',{}).get('steering_abs_max_rad',.6)),
            'length_m':float(scene.ego.length),'width_m':float(scene.ego.width),
            'wheelbase_m':scene.ego.wheelbase_m,'rear_axle_to_center_m':scene.ego.rear_axle_to_center_m},
        'limits': parameters, 'route_lane_ids': list(scene.route_lane_ids),
        'local_reference_parameters': deepcopy(manager.p), 'chart_length_m':float(chart.length),
        'permissions':facts, 'allowed_pairs':allowed_pairs(matrix, facts) if reference_valid else [],
        'definition': ('已确认行驶车道中心线，沿已知自车导航连续延伸；s沿道路向前，d左正右负，米'
                       if reference_valid else '仅供诊断的已知导航参考，当前车道身份核验未通过；不允许输出可执行目标')}


def _source_lane(scene, reference):
    lanes = {lane.id: lane for lane in scene.lanes}
    recovery = initialization_lane(scene, lanes)
    if recovery is not None and recovery.id == reference["source_lane_id"]:
        return recovery, lanes
    lane = lanes.get(reference['source_lane_id'])
    if lane is None:
        lane = lanes.get(scene.ego.lane_id)
    return lane, lanes


def _candidate_lanes(scene, reference):
    from .local_reference import LocalReferenceManager
    if reference.get('semantic_reference_valid',True) is not True:
        return []
    source, lanes = _source_lane(scene, reference)
    if source is None:
        return []
    if 'local_reference_parameters' not in reference:
        raise ValueError('原帧目标参考缺少局部参考参数，不能用当前默认值重解释历史目标')
    manager = LocalReferenceManager({'local_reference': reference['local_reference_parameters']})
    result = [(source, None)]
    for key in (source.left, source.right):
        if key in lanes:
            reason = manager._legal(scene, source, lanes[key], lanes)
            result.append((lanes[key], reason))
    return result


def goal_reference_context(scene, reference):
    """模型视图与完整冻结参考分离。只在展示时合并车道及策略，解析仍用原始许可。"""
    grouped = {}
    for longitudinal, lateral in reference["allowed_pairs"]:
        grouped.setdefault(longitudinal, []).append(lateral)
    facts = reference["permissions"]
    allowed_actions = {t for group in grouped.values() for t in group}
    targets = {k:v for k,v in facts["targets"].items() if k in allowed_actions}
    lanes = []
    for lane, reason in _candidate_lanes(scene, reference):
        along = project_polyline(scene.ego.position, lane.center, heading=scene.ego.heading)[0]
        point = sample_polyline(lane.center, along)
        _, lateral, _ = project_polyline(point, reference["points"], previous_s=reference["s_ego_m"])
        lanes.append(dict(id=lane.id, center_d_m=lateral, width_m=lane.width,
                          left=lane.left, right=lane.right, next=lane.successors,
                          limit_mps=lane.speed_limit, priority=lane.priority, rejection=reason))
        if lane.id in reference["verified_forward_m"]:
            lanes[-1]["verified_forward_until_m"] = reference["verified_forward_m"][lane.id]
    state = {key: facts.get(key) for key in ("phase", "source_lane_id", "target_lane_id",
             "return_lane_id", "action", "stationary_blocker", "stop_basis")}
    if "T5" in targets:
        state["T5"] = "允许右侧超越" if facts["right_overtake"] else "仅绕静止阻挡物"
    rules = {key:scene.rules.get(key) for key in ("desired_speed", "speed_limit",
             "wait_reason", "navigation_command", "road_priority_available")}
    # Preserve geometry for planning, but send only route-relevant light facts to the VLM.
    rules["traffic_lights"] = [{k: light[k] for k in ("state", "lane_ids", "stop_s") if k in light}
                              for light in scene.rules.get("traffic_lights", [])
                              if set(light.get("lane_ids", [])) & set(scene.route_lane_ids)]
    rules["crosswalks_in_map"] = len(scene.rules.get("crosswalks", []))
    if facts.get("stop_s") is not None:
        # 停止线在导航折线坐标系，不能减去换道后新目标参考的弧长。
        route_s = scene.diagnostics.get("route_s")
        if route_s is None:
            route_s = project_polyline(scene.ego.position, scene.route, heading=scene.ego.heading)[0]
        rules["stop_ahead_m"] = facts["stop_s"] - route_s
    if scene.rules.get("must_wait") or facts.get("stop_s") is not None:
        rules["must_wait"] = True
    limits = reference["limits"]
    # 展示精度为厘米，上界向内取整，避免把不允许的终点显示为可选目标。
    remaining = reference["chart_length_m"] - reference["s_ego_m"] - 1e-6
    maximum = min(limits["maximum_delta_s_m"], np.floor(remaining * 100) / 100)
    return dict(ego_d_m=reference["d_ego_m"],
                delta_s_range_m=[limits["minimum_delta_s_m"], maximum],
                lanes=lanes, allowed_pairs=grouped, targets=targets, maneuver=state,
                current_strategy=scene.diagnostics.get("current_strategy"),
                navigation=reference["route_lane_ids"], rules=rules,
                reference_rejection=reference.get("reference_rejection"))


def validate_local_goal(scene, reference, value, expected_lane=None):
    """严格原帧解释，不夹紧、不吸附、不按新帧重新加 delta_s。"""
    if not isinstance(reference, dict) or reference.get('frame_id') != scene.frame_id or reference.get('time') != scene.time:
        raise ValueError('目标参考与原模型输入帧不一致')
    if reference.get('semantic_reference_valid',True) is not True:
        raise ValueError(reference.get('reference_rejection') or '本帧语义目标参考无效')
    if value is None and expected_lane is not None:
        return dict(local_goal=None, goal_reference=deepcopy(reference), world_goal=None,
                    target_lane_id=expected_lane, goal_id=_digest([scene.frame_id, reference['request_version'], 'stop',expected_lane]))
    if not isinstance(value, dict) or set(value) != {'delta_s_m', 'd_m'}:
        raise ValueError('local_goal 必须且仅包含 delta_s_m 和 d_m')
    import math
    try:
        finite=all(type(v) in (int,float) and math.isfinite(v) for v in value.values())
    except OverflowError:
        finite=False
    if not finite:
        raise ValueError('局部目标必须是有限数值，不接受布尔值')
    limits = reference['limits']; delta = float(value['delta_s_m']); d = float(value['d_m'])
    if not limits['minimum_delta_s_m'] <= delta <= limits['maximum_delta_s_m']:
        raise ValueError('目标纵向距离超出配置范围')
    line = np.asarray(reference['points'], float)
    chart = LanePotentialGeometry(line,scene.drivable)
    sg = float(reference['s_ego_m']+delta)
    if sg > chart.length-1e-6 or sg < 0:
        raise ValueError('目标超出原帧参考线覆盖，不允许端点夹紧')
    world = chart.sample(sg,d)
    hit = chart.project(world, anchors=sg)
    if not hit["valid"][0] or abs(hit["s"][0]-sg)>1e-5:
        raise ValueError('目标超出有效Frenet图表')
    heading = hit['heading'][0]
    if scene.drivable is None or not scene.drivable.covers(Point(world)):
        raise ValueError('目标不在真实可行驶区域')
    candidates = _candidate_lanes(scene, reference)
    target = None;rejected_reasons=[]
    from .local_reference import LocalReferenceManager
    manager = LocalReferenceManager({'local_reference': reference['local_reference_parameters']})
    _, lanes = _source_lane(scene, reference)
    best = float('inf')
    for lane, reason in candidates:
        if expected_lane is not None and expected_lane != lane.id: continue
        if reason is not None:
            if Polygon(lane.polygon).covers(Point(world)):
                rejected_reasons.append(reason)
            continue
        # 当前车道的已核查导航含连接段；邻道只能沿相容公开后继。
        path = line if lane.id == reference['source_lane_id'] else manager._continuation(scene, lane, lanes)
        along, lateral, tangent = project_polyline(world, path, heading=heading)
        verified = reference["verified_forward_m"].get(lane.id)
        if verified is not None:
            traveled = along - project_polyline(scene.ego.position, path)[0]
            if traveled >= verified - 1e-6:
                rejected_reasons.append("目标跨过尚未验证的NAVSIM原生车道连接")
                continue
        if np.linalg.norm(world-sample_polyline(path,along)) > (lane.width-scene.ego.width)/2+1e-6:
            continue
        if abs(lateral) > lane.width/2-scene.ego.width/2+1e-6:
            continue
        corners = rectangle_corners(world, tangent, scene.ego.length, scene.ego.width)
        if not scene.drivable.covers(Polygon(corners)):
            continue
        if abs(lateral) < best:
            best = abs(lateral); target = lane
    if target is None:
        if rejected_reasons:
            raise ValueError('目标被拒绝：'+'；'.join(dict.fromkeys(rejected_reasons)))
        raise ValueError('目标车体不属于合法且导航相容的车道走廊')
    payload = {'local_goal': dict(value), 'goal_reference': deepcopy(reference),
        'world_goal': world, 'target_lane_id': target.id, 's_goal_m': sg}
    payload['goal_id'] = _digest({'frame_id': scene.frame_id, 'source_time': scene.time,
        'reference_id': reference['reference_id'], 'request_version': reference['request_version'], 'local_goal': value})
    return payload


def first_arrival_residual(positions, reference, goal_s, world_goal, sqrt_weight, initial_s=None,
                           *, frenet_geometry, projection=None, goal_d=None):
    """返回两项带权残差和对所有笛卡尔节点的解析导数。权重包含归一化。"""
    chart = frenet_geometry
    if projection is None:
        anchor = chart.project(positions[0])["s"][0] if initial_s is None else initial_s
        projection = chart.project_sequence(positions, anchor)
    if goal_d is None:
        goal_d = chart.project(world_goal,anchors=goal_s,require_domain=False)["d"][0]
    ss, ds, deriv = (projection[key] for key in ("s","d","jacobian"))
    jac = np.zeros((2,len(ss),2))
    hits = np.flatnonzero((ss[:-1] < goal_s) & (goal_s <= ss[1:]))
    alpha = None
    k = len(ss)-1
    if len(hits):
        k = int(hits[0])
        span = ss[k+1]-ss[k]
        alpha = float((goal_s-ss[k])/span)
        slope = (ds[k+1]-ds[k])/span
        es = 0.
        ed = (1-alpha)*ds[k]+alpha*ds[k+1]-goal_d
        # dα = -((1-α)dsk + α dsk+1)/span
        for j, fraction in ((k,1-alpha),(k+1,alpha)):
            jac[1,j] = fraction*(deriv[j,1]-slope*deriv[j,0])
    else:
        es, ed = max(0.,goal_s-ss[k]), ds[k]-goal_d
        if es>0:
            jac[0,k] = -deriv[k,0]
        jac[1,k] = deriv[k,1]
    scale = np.asarray(sqrt_weight,float)
    z = es*scale[0,0]
    residual = scale @ np.array([es,ed])
    jac = np.einsum('ij,jnk->ink',scale,jac)
    if z>1:
        residual[0] = np.sqrt(2*z-1)
        jac[0] /= residual[0]
    valid = bool(np.all(projection['valid']))
    if not valid:
        residual[:] = 0.
        jac[:] = 0.
    return residual,jac,dict(mode='first_crossing' if len(hits) else 'terminal_approach',
        interval_index=k if len(hits) else None, alpha=alpha, crossed=bool(len(hits)),
        es_m=float(es),ed_m=float(ed),goal_s_m=float(goal_s),goal_d_m=float(goal_d),
        s_samples=ss.tolist(),potential_valid=valid,potential_coordinates='lane_frenet')


class GoalManager:
    """同一时刻至多一个目标；已替换或已通过的目标永不重新激活。"""
    def __init__(self,config):
        self.p={**DEFAULTS,**config.get('local_goal',{})}
        self.active=None;self.records={};self.latest_order=None;self.revision=0;self.events=[];self.pending_events=[]

    def export_state(self):
        return deepcopy({'active':self.active,'records':self.records,'latest_order':self.latest_order,
                         'revision':self.revision,'pending_events':self.pending_events,'events':self.events})

    def import_state(self,state):
        self.active=deepcopy(state['active']);self.records=deepcopy(state['records'])
        self.latest_order=tuple(state['latest_order']) if state['latest_order'] is not None else None
        self.revision=int(state['revision']);self.events=deepcopy(state.get('events',[]));self.pending_events=deepcopy(state.get('pending_events',[]))

    def _end(self,record,status,reason,scene=None):
        was_active=self.active is record
        record.update(status=status,invalidation_reason=reason,ended_time=None if scene is None else float(scene.time))
        self.records[record['goal_id']]={'status':status,'source_frame_id':record['source_frame_id'],
            'source_time':record['source_time'],'reason':reason}
        self.events.append(deepcopy(record))
        if was_active:
            self.revision+=1;self.active=None

    def clear(self,reason='新答案无效或通信失败'):
        if self.active is not None:
            self.events=[]
            self._end(self.active,'invalid',reason)
            self.pending_events.extend(deepcopy(self.events))

    def update(self,scene,answer=None):
        self.events=self.pending_events;self.pending_events=[]
        if answer is not None and answer.longitudinal_strategy=='L5':
            self.clear('停车策略关闭目标吸引')
            answer=None
        if answer is not None and answer.goal_id not in self.records:
            reference=answer.goal_reference
            order=(float(answer.time),int(reference['request_version']))
            record={'goal_id':answer.goal_id,'source_frame_id':answer.frame_id,'source_time':float(answer.time),
                'goal_reference':deepcopy(reference),'world_goal':np.asarray(answer.world_goal,float).tolist(),
                'local_goal':deepcopy(answer.local_goal),'s_goal_m':float(reference['s_ego_m']+answer.local_goal['delta_s_m']),
                'explanation':deepcopy(answer.explanation),'received_time':float(scene.time),
                'status':'active','last_s':float(reference['s_ego_m']), 'replaced_before_pass':False,
                'target_lane_id':getattr(answer,'target_lane_id',None)}
            self.records[answer.goal_id]={'status':'active','source_frame_id':answer.frame_id,'source_time':float(answer.time)}
            if self.latest_order is not None and order<=self.latest_order:
                self._end(record,'invalid','乱序旧帧或旧请求版本不能覆盖已接纳的新目标',scene)
            else:
                self.latest_order=order
                if self.active is not None:
                    self.active['replaced_before_pass']=True
                    self._end(self.active,'replaced','接纳新的有效目标',scene)
                self.active=record;self.revision+=1
                self.events.append(deepcopy(record))
        if self.active is not None:
            record=self.active;ref=np.asarray(record['goal_reference']['points'],float)
            projection=LanePotentialGeometry(ref,scene.drivable).project(scene.ego.position,
                anchors=record['last_s'],window_m=self.p['projection_window_m'])
            if not projection['valid'][0] or not scene.drivable.covers(Point(record['world_goal'])):
                self._end(record,'invalid','原帧目标或自车投影失效',scene)
                return None
            s,d=projection['s'][0],projection['d'][0]
            record['last_s']=float(s)
            if s>=record['s_goal_m']-self.p['passed_tolerance_m']:
                error=float(d-record['local_goal']['d_m'])
                record.update(lateral_error_at_pass_m=error,
                    target_lateral_reached=abs(error)<=.35,actual_lane_at_pass=scene.ego.lane_id,
                    ego_center_s_at_pass_m=float(s))
                target=next((lane for lane in scene.lanes if lane.id==record['target_lane_id']),None)
                record['target_lane_reached']=(False if target is None else
                    Polygon(target.polygon).covers(Point(scene.ego.position)) and abs(error)<=.35)
                self._end(record,'passed','实际自车中心已纵向到达原参考线目标截面',scene)
        return self.active

    def diagnostics(self):
        return {'revision':self.revision,'active_goal':deepcopy(self.active),
                'events':deepcopy(self.events),'latest_source_order':self.latest_order}
