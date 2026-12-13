"""道路拓扑限定的八向区域范围；模型/EKF另有BEV动态候选扩展。

只接受当前车道与当前位置可跨越同向邻道的唯一前后链。量程沿各链弧长，
不是圆形距离。原始快照保留供审计及图像上下文，不被原地修改。
"""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .geometry import actor_shape
from .lane_roles import (ASSIGNMENT_PROTOCOL, trace_lane, lane_owner,
                         belongs_to_trace, project)
from .navigation_connections import active_navigation_connection

VERSION = 'lane-local-object-scope-1.0'
KINDS = ('vehicle', 'bicycle', 'pedestrian', 'static_obstacle')
ROLES = ('left_front', 'front', 'right_front', 'left_side', 'right_side',
         'left_rear', 'rear', 'right_rear')


def scope_settings(scene, config=None):
    previous = scene.diagnostics.get('object_scope', {})
    values = ((config or {}).get('planning_objects') or
              previous.get('settings', {}))
    result = {key: float(values.get(key, default))
              for key, default in (('front_m', 40.), ('rear_m', 20.))}
    for key, maximum in (('front_m', 200.), ('rear_m', 100.)):
        raw = values.get(key, result[key])
        if isinstance(raw, bool) or not np.isfinite(result[key]) or not 0 <= result[key] <= maximum:
            raise ValueError('对象范围 '+key+' 必须是有限合法米值')
    if result['front_m'] <= 0:
        raise ValueError('对象范围 front_m 必须大于零')
    return result


def adjacent_road_evidence(scene, current, lanes, side, tolerance=.3):
    """当前位置两侧共同边界必须有明确可跨越证据，不能用远处虚线授权。"""
    unknown = dict(known=False, exists=None, crossable=None, reason='map_unknown')
    if current is None or scene.diagnostics.get('lane_map_complete') is not True:
        return unknown
    identity = getattr(current, side)
    if identity is None:
        return dict(known=True, exists=False, crossable=False, reason='no_adjacent_lane')
    target = lanes.get(identity)
    if target is None:
        return dict(unknown, reason='adjacent_lane_geometry_missing')
    try:
        _, a, heading, _ = project(current.center, scene.ego.position)
        _, b, other_heading, _ = project(target.center, a)
        if math.cos(other_heading-heading) <= 0:
            return dict(known=True, exists=False, crossable=False, reason='no_same_direction_adjacent_lane')
        lateral = float(np.dot(b-a, [-math.sin(heading), math.cos(heading)]))
        if (side == 'left' and lateral <= 0) or (side == 'right' and lateral >= 0):
            return dict(unknown, reason='adjacent_lane_side_mismatch')
        middle = Point((a+b)/2)
        permissions = []
        for lane in (current, target):
            nearby = [edge for edge in lane.boundaries if len(edge.get('points', [])) >= 2
                      and LineString(edge['points']).distance(middle) <= tolerance]
            if not nearby or any(type(edge.get('crossable')) is not bool for edge in nearby):
                return dict(unknown, reason='current_boundary_permission_unknown')
            permissions.extend(edge['crossable'] for edge in nearby)
    except (ValueError, TypeError, IndexError):
        return dict(unknown, reason='current_boundary_geometry_invalid')
    crossable = bool(all(permissions))
    return dict(known=True, exists=True, crossable=crossable,
                reason='crossable_boundary' if crossable else 'noncrossable_boundary')


def lane_role_geometry(scene, current_lane_id=None, front_m=40., rear_m=20.):
    """返回角色链、邻道权限、地图归属缓存；不读取任何对象隐藏路线。"""
    lanes = {lane.id: lane for lane in scene.lanes}
    from .borrowing_contract import borrowing_geometry
    borrowing=borrowing_geometry(scene) if current_lane_id is None else None
    if borrowing is not None and borrowing['allowed_added_lane_ids']:
        registration=borrowing['registration']
        source_id=registration['source_anchor_lane_id']
        own=trace_lane(scene,source_id,back_m=rear_m,front_m=front_m,center_role=True)
        if own is None:
            raise ValueError('借道缺少可核验的原公共车道链')
        own['validated_corridor']=borrowing['source_field_corridor']
        route=borrowing['source_route_points']
        side=registration.get('side')
        if side not in ('left','right'):
            probe=borrowing['borrow_corridor'].representative_point()
            station,foot,heading,_=project(route,np.asarray(probe.coords[0]))
            offset=float(np.dot(np.asarray(probe.coords[0])-foot,[-math.sin(heading),math.cos(heading)]))
            side='left' if offset>=0 else 'right'
        borrowed=dict(points=route,lane_ids=borrowing['allowed_added_lane_ids'],
            shape=borrowing['borrow_corridor'],validated_corridor=borrowing['added_field_corridor'],
            ego_s=project(route,scene.ego.position)[0],navigation_connections=[],
            decisions=[dict(source='registered_temporary_borrowing',
                native_direction_unchanged=True,reference_direction='original_public_task_traversal')],
            current_lane_association=dict(source='bounded_temporary_native_lane_borrowing',
                physical_lane_id=scene.ego.lane_id,source_lane_id=source_id,
                maneuver_id=registration['maneuver_id']))
        traces=dict(center=own,left=None,right=None)
        if scene.ego.lane_id in borrowing['allowed_added_lane_ids']:
            traces['center']=borrowed
            traces['right' if side=='left' else 'left']=own
        else:
            traces[side]=borrowed
        reason=dict(known=True,exists=True,crossable=True,
            reason='registered_bounded_temporary_borrowing',
            permission_source='explicit_interplan_maneuver_policy_not_inferred_native_markings')
        roads={key:(reason.copy() if traces[key] is not None else
            dict(known=True,exists=False,crossable=False,reason='outside_registered_maneuver'))
            for key in ('left','right')}
        cache={key:(lane,Polygon(lane.polygon),LineString(lane.center)) for key,lane in lanes.items()
               if len(lane.polygon)>=3 and len(lane.center)>=2}
        return traces,roads,cache
    from .navigation_initialization import initialization_geometry
    recovery = initialization_geometry(scene) if current_lane_id is None else None
    if recovery is not None:
        cache = {key:(lane,Polygon(lane.polygon),LineString(lane.center))
                 for key,lane in lanes.items() if len(lane.polygon)>=3 and len(lane.center)>=2}
        for key,(polygon,center) in recovery['native_geometry'].items():
            cache[key] = lanes[key],polygon,center
        reason = dict(known=False,exists=None,crossable=None,
                      reason='initialization_recovery_no_current_shared_boundary_permission')
        # This legacy field names the exact registered area, including an
        # explicitly unverified reference; it does not certify vehicle motion.
        trace = dict(points=scene.route, lane_ids=recovery['lane_ids'],shape=recovery['corridor'],
            validated_corridor=recovery['corridor'],
            ego_s=project(scene.route,scene.ego.position)[0], decisions=[],
            current_lane_association=recovery['evidence'], navigation_connections=[dict(
                from_lane_id=scene.ego.lane_id,to_lane_id=recovery['navigation_lane_id'],
                shape=recovery['shape'],kind=('validated_initialization_recovery' if
                    scene.diagnostics['navigation_initialization']['status']=='active' else 'reference_only_unverified_initialization'),
                reference_quality=recovery['reference_quality']),*recovery['native_connections']],
            native_forward_valid=recovery['native_forward_valid'],
            verified_forward_until_m=recovery['verified_forward_until_m'],
            forward_geometry_verified=recovery['native_forward_valid'],
            native_connection_rejections=recovery['reference_quality']['native_connection_rejections'])
        scene.diagnostics.setdefault('native_navigation_validation',{})['center']=dict(
            forward_valid=recovery['native_forward_valid'],verified_forward_until_m=recovery['verified_forward_until_m'],
            required_forward_m=max(40.,float(scene.diagnostics['route_association']['required_forward_reference_m'])),
            rejected_connections=recovery['reference_quality']['native_connection_rejections'],
            reference_quality=recovery['reference_quality'])
        return dict(center=trace,left=None,right=None),dict(left=reason.copy(),right=reason.copy()),cache
    # 历史导航身份可保持坐标连续，但不能代替当前物理车道的观测证据。
    active = active_navigation_connection(scene) if current_lane_id is None else None
    identity = (active['connection']['from_lane_id'] if active is not None
                else current_lane_id if current_lane_id is not None else scene.ego.lane_id)
    current = lanes.get(identity)
    # 连接中途没有源车道在当前位置的共同边界证据，不能继承其旧邻道权限。
    roads = ({side: dict(known=False, exists=None, crossable=None,
                        reason='active_navigation_connection_no_current_shared_boundary')
              for side in ('left', 'right')} if active is not None else
             {side: adjacent_road_evidence(scene, current, lanes, side)
              for side in ('left', 'right')})
    traces = {}
    for side in ('center', 'left', 'right'):
        identity = current.id if side == 'center' and current else getattr(current, side, None)
        if side != 'center' and not (roads[side]['known'] and roads[side]['crossable']):
            traces[side] = None
        else:
            traces[side] = trace_lane(scene, identity, back_m=rear_m, front_m=front_m,
                                      center_role=side == 'center')
            if side == 'center' and active is not None and traces[side] is not None:
                traces[side]['current_lane_association'] = active['evidence']
            if scene.scenario=='navsim' and traces[side] is not None:
                from .navigation_initialization import native_navigation_connections
                links = native_navigation_connections(scene,traces[side],front_m=front_m,rear_m=rear_m,
                                                       require_forward=side=='center')
                traces[side]['navigation_connections'].extend(links)
                scene.diagnostics.setdefault('native_navigation_validation',{})[side] = dict(
                    forward_valid=traces[side]['native_forward_valid'],
                    verified_forward_until_m=traces[side]['verified_forward_until_m'],
                    required_forward_m=traces[side]['required_forward_connection_m'],
                    rejected_connections=traces[side]['native_connection_rejections'],
                    reference_quality=[link['reference_quality'] for link in links if 'reference_quality' in link])
                # Current crossability/objects remain observed facts even when
                # an adjacent lane's later continuation is not verified.
                traces[side]['forward_geometry_verified'] = traces[side]['native_forward_valid']
    cache = {key: (lane, Polygon(lane.polygon), LineString(lane.center))
             for key, lane in lanes.items() if len(lane.polygon) >= 3 and len(lane.center) >= 2}
    return traces, roads, cache


def _interval(body, points):
    return [project(points, xy)[0] for xy in body.exterior.coords]


def select_scope_objects(scene, config=None):
    """当前真值范围内全部有用对象；八向选一在此之后，不能越界补对象。"""
    settings = scope_settings(scene, config)
    traces, roads, cache = lane_role_geometry(scene, **settings)
    ego_body = actor_shape(scene.ego)
    ego_intervals = {side: _interval(ego_body, trace['points'])
                     for side, trace in traces.items() if trace is not None}
    objects, excluded, selected, seen = {}, {}, [], set()
    for actor in sorted(scene.actors, key=lambda a: a.id):
        if actor.id in seen:
            raise ValueError('对象范围输入ID重复：'+actor.id)
        seen.add(actor.id)
        if actor.id == scene.ego.id:
            excluded[actor.id] = 'self_is_not_object'; continue
        if not actor.visible:
            excluded[actor.id] = 'not_currently_visible'; continue
        if actor.kind not in KINDS:
            excluded[actor.id] = 'unsupported_entity_kind'; continue
        body = actor_shape(actor)
        owner = lane_owner(actor, cache)
        memberships = {}
        for side, trace in traces.items():
            belongs = belongs_to_trace(actor, body, owner, trace, cache, 1e-5)
            if not belongs:
                continue
            points = trace['points']
            s, foot, heading, _ = project(points, actor.position)
            end = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            beyond = float(np.dot(np.asarray(actor.position)-foot, [math.cos(heading), math.sin(heading)]))
            if (s <= 1e-7 and beyond < -1e-6) or (s >= end-1e-7 and beyond > 1e-6):
                continue
            ds = float(s-trace['ego_s'])
            if ds < -settings['rear_m']-1e-8 or ds > settings['front_m']+1e-8:
                continue
            intervals = _interval(body, points)
            ego_interval = ego_intervals[side]
            overlap = max(intervals) >= min(ego_interval) and min(intervals) <= max(ego_interval)
            role = ('front' if ds >= 0 else 'rear') if side == 'center' else side+('_side' if overlap else '_front' if ds >= 0 else '_rear')
            gap = max(0., min(intervals)-max(ego_interval) if ds >= 0 else min(ego_interval)-max(intervals))
            memberships[role] = dict(delta_s_m=ds, lane_heading_rad=float(heading), body_interval_m=[min(intervals), max(intervals)],
                longitudinal_gap_m=gap, side_gap_m=float(body.distance(ego_body)),
                body_longitudinal_overlap=bool(overlap), lane_chain=side)
        if not memberships:
            excluded[actor.id] = 'outside_permitted_lane_chain_or_longitudinal_range'
            continue
        selected.append(actor)
        objects[actor.id] = dict(owner_lane_id=owner, roles=sorted(memberships), memberships=memberships)
    diagnostic = dict(version=VERSION, assignment_protocol=ASSIGNMENT_PROTOCOL,
        frame_id=scene.frame_id, time=float(scene.time), settings=settings,
        range_rule='actor_center_arc_distance_on_each_permitted_lane_chain',
        selected_ids=[actor.id for actor in selected], selected_count=len(selected),
        current_lane_association=(traces.get('center') or {}).get('current_lane_association'),
        input_count=len(scene.actors), objects=objects, roads=roads,
        chains={side: None if trace is None else dict(lane_ids=trace['lane_ids'],
                    ego_s_m=float(trace['ego_s']), decisions=trace['decisions'],
                    current_lane_association=trace.get('current_lane_association'))
                for side, trace in traces.items()},
        excluded=[dict(id=key, reason=excluded[key]) for key in sorted(excluded)],
        adaptive_expansion=False,
        limitation='限定车道和固定弧长范围；不声称具备全场景感知或覆盖范围外危险')
    return selected, diagnostic


def scope_scene(scene, config=None):
    actors, diagnostic = select_scope_objects(scene, config)
    diagnostics = {**scene.diagnostics, 'object_scope': diagnostic}
    # 上游曾缓存完整场景路权观测时，必须重建为本次准入范围；规划子集保留
    # 本范围内的冻结路权输入，绝不恢复原始全场景对象。
    if 'planning_scope' not in diagnostics:
        diagnostics.pop('road_rule_observations', None)
    return replace(scene, actors=actors, diagnostics=diagnostics), diagnostic
