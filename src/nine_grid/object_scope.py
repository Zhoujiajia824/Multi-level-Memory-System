"""道路拓扑限定的八向区域范围；模型/EKF另有BEV动态候选扩展。

接受当前车道、可跨越同向邻道及有有限归道证据的临时对向车道链。量程沿各链弧长，
不是圆形距离。原始快照保留供审计及图像上下文，不被原地修改。
"""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .geometry import actor_shape
from .lane_roles import (ASSIGNMENT_PROTOCOL, trace_lane, lane_owner,
                         belongs_to_trace, project, shared_boundary_permission,
                         borrow_navigation_source)
from .navigation_connections import active_navigation_connection

VERSION = 'lane-local-object-scope-1.1'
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
        opposing=math.cos(other_heading-heading)<=-.5
        if math.cos(other_heading-heading)<=0 and not opposing:
            return dict(known=True,exists=True,crossable=False,reason='adjacent_direction_not_parallel')
        lateral = float(np.dot(b-a, [-math.sin(heading), math.cos(heading)]))
        if (side == 'left' and lateral <= 0) or (side == 'right' and lateral >= 0):
            return dict(unknown, reason='adjacent_lane_side_mismatch')
        if opposing:
            permission=shared_boundary_permission(current,target,scene.ego.position,require_broken=True)
            if not permission['known'] or not permission['crossable']:
                return dict(known=permission['known'],exists=True,crossable=False,
                    reason=permission['reason'],boundary_evidence=permission.get('boundary_evidence',[]))
            # A temporary opposing corridor requires a real return to the
            # original navigation, not an unconditional permanent assignment.
            if current.id not in scene.route_lane_ids:
                return dict(known=True,exists=True,crossable=False,reason='opposing_borrow_has_no_original_navigation')
            required=2.+20.+scene.ego.length/2
            traces=[trace_lane(scene,lane.id,front_m=120.,back_m=20.,center_role=lane is current,
                travel_direction=-1 if lane is target else 1) for lane in (current,target)]
            ahead=[float(np.linalg.norm(np.diff(trace['points'],axis=0),axis=1).sum())-trace['ego_s']
                   if trace is not None else 0. for trace in traces]
            target_strip=Polygon(target.polygon).intersection(
                LineString(target.center).buffer(target.width/2,cap_style=2))
            # Native centre ownership changes before the complete body has
            # cleared the shared boundary. Keep actual occupancy observable
            # through the final corner, without granting a new short borrow.
            returning=bool(actor_shape(scene.ego).intersection(target_strip).area>1e-10)
            if min(ahead)<required and not returning:
                return dict(known=True,exists=True,crossable=False,reason='opposing_borrow_lacks_finite_native_return',
                            native_forward_extent_m=ahead,minimum_return_extent_m=required)
            return dict(known=True,exists=True,crossable=True,reason=(
                'current_physical_opposing_return_corridor' if returning else 'finite_opposing_borrow_broken_boundary'),
                native_travel_direction=-1,borrow_mode='finite_opposing_borrow',
                new_entry_permitted=min(ahead)>=required,current_physical_occupancy=returning,
                boundary_evidence=permission['boundary_evidence'],native_forward_extent_m=ahead)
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
    # 历史导航身份可保持坐标连续，但不能代替当前物理车道的观测证据。
    active = active_navigation_connection(scene) if current_lane_id is None else None
    identity = (active['connection']['from_lane_id'] if active is not None
                else current_lane_id if current_lane_id is not None else scene.ego.lane_id)
    current = lanes.get(identity)
    borrowed=borrow_navigation_source(scene) if current_lane_id is None and active is None else None
    if borrowed is not None:
        current=lanes[borrowed['source_lane_id']]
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
                                      center_role=side == 'center',
                                      travel_direction=(roads[side].get('native_travel_direction',1) if side!='center' else 1))
            if traces[side] is not None and borrowed is not None:
                traces[side]['finite_opposing_borrow_navigation_chart']=borrowed
            if side == 'center' and active is not None and traces[side] is not None:
                traces[side]['current_lane_association'] = active['evidence']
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
