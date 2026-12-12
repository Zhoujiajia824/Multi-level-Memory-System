"""导航之外的局部几何参考；候选筛选不替代 MPC 的物理验收。"""
from __future__ import annotations

from dataclasses import dataclass
from copy import copy, deepcopy
from time import perf_counter
from hashlib import blake2b
import numpy as np
from shapely import covers, intersects, polygons, unary_union
from shapely.geometry import LineString, Point, Polygon

from .geometry import (actor_shape, clean_polyline, polyline_lengths,
                       project_polyline, sample_polyline, wrap_angle)
from .quintic_reference import quintic_offsets, initial_lateral_state, spatial_samples


DEFAULTS = {
    "lookahead_m": 140., "sample_m": .5, "blend_min_m": 30.,
    "blend_time_s": 3., "minimum_gain_mps": 2.,
    "front_gap_m": 8., "front_headway_s": 1.2,
    "rear_gap_m": 8., "rear_closing_time_s": 1.5,
    "prediction_check_s": 3., "prediction_min_gap_m": 4.,
    "complete_lateral_m": .35, "complete_heading_rad": .1,
    "complete_lateral_speed_mps": .25, "complete_hold_s": .3,
    "dwell_s": 3., "abort_lateral_m": .25,
    "candidate_period_s": .5,
    "geometry_margin_m": .001,
    "allow_right_overtake": False,
}


@dataclass
class LocalReferenceResult:
    world_path: np.ndarray
    revision: int
    diagnostics: dict


class LocalReferenceManager:
    """一个几何候选进入同一个 MPC；车道变换过程跨模型帧保持。"""

    def __init__(self, config):
        self.p = {**DEFAULTS, **config.get("local_reference", {})}
        mpc, rules = config.get('mpc', {}), config.get('rules', {})
        self.stop_margin_m = float(rules.get('stop_margin_m', 1.))
        self._crossable_windows = {}
        self._prepared_roads = {}
        self.motion_limits = dict(steering=float(mpc.get('steering_abs_max_rad', .6)),
            steering_rate=float(mpc.get('steering_rate_abs_max_radps', .8)),
            jerk=float(mpc.get('jerk_abs_max_mps3', 8.)),
            maximum_braking=-float(mpc.get('acceleration_min_mps2', -6.)),
            maximum_acceleration=float(mpc.get('acceleration_max_mps2', 3.)),
            braking=min(-float(mpc.get('acceleration_min_mps2', -6.)),
                        float(rules.get('comfort_braking_mps2', 3.))),
            lateral_acceleration=min(float(mpc.get('lateral_acceleration_abs_max_mps2', 4.89)),
                float(rules.get('curve_reference_lateral_acceleration_mps2', 3.5))))
        self.state = {"phase": "keep", "revision": 0, "source_lane_id": None,
                      "target_lane_id": None, "path": None, "selected_source": "navigation",
                      "started_at": None, "complete_since": None,
                      "last_completed_at": None, "last_cancelled_at": None,
                      "last_candidate_time": None,
                      "candidate_diagnostics": [], "keep_path": None,
                      "keep_lane_id": None, "navigation_budget": None,
                      "navigation_budget_time": None, "navigation_budget_signature": None}

    def export_state(self):
        """供原帧重放与求解失败回滚使用；不包含平台对象。"""
        return deepcopy(self.state)

    def import_state(self, state):
        self.state = deepcopy(state)

    def reset_intent(self):
        """语义目标切换/释放时移除旧参考、车道锁、滞回及初值偏好。"""
        revision = int(self.state["revision"])+1
        limits = self.motion_limits
        stop_margin = self.stop_margin_m
        self.__init__({"local_reference": self.p})
        self.motion_limits = limits
        self.stop_margin_m = stop_margin
        self.state["revision"] = revision

    @staticmethod
    def _segment(lane_id):
        parts = str(lane_id).rsplit("|", 1)
        return parts[0] if len(parts) == 2 else str(lane_id)

    def _group(self, scene, lane_id):
        # nuPlan IDs are opaque: adjacent lanes share a roadblock, not an ID
        # prefix. CARLA/highway keep their existing road/section grouping.
        groups = scene.diagnostics.get("navigation_lane_groups", {})
        return str(groups.get(str(lane_id), self._segment(lane_id)))

    def _lane(self, scene, lanes):
        from .navigation_initialization import initialization_lane
        recovery = initialization_lane(scene, lanes)
        if recovery is not None:
            return recovery
        # 已完成换道时优先使用实际几何所在车道，不等待平台稳定标签更新。
        def distance(lane):
            if lane is None:return None
            s, d, heading = project_polyline(scene.ego.position, lane.center,
                                             heading=scene.ego.heading)
            if abs(float(wrap_angle(heading-scene.ego.heading))) > .7:
                return None
            if Polygon(lane.polygon).buffer(.01).covers(Point(scene.ego.position)):
                return abs(d)
            return None
        # 与原优先级等价的快速路径：有效的公开关联已能决定身份时，
        # 不再为每0.1秒控制扫描全图所有重叠车道。
        known=(scene.ego.lane_id,scene.diagnostics.get('stable_navigation_lane_id'))
        for key in known:
            lane=lanes.get(key)
            if distance(lane) is not None:
                # 路口多条连接车道覆盖同一点时，平台最近lane标签可能落到
                # 直行分支。只有非平行邻道重叠才按公开已知导航消歧，不能把
                # 正常完成的平行换道拉回旧车道。
                if key not in scene.route_lane_ids:
                    parallel=any(candidate.id in scene.route_lane_ids and
                        (candidate.id in (lane.left,lane.right) or lane.id in (candidate.left,candidate.right))
                        for candidate in lanes.values())
                    if not parallel:
                        route_choices=[(distance(candidate),candidate) for candidate in lanes.values()
                                       if candidate.id in scene.route_lane_ids and distance(candidate) is not None]
                        if route_choices:return min(route_choices,key=lambda item:(item[0],item[1].id))[1]
                return lane
        candidates=[]
        for lane in lanes.values():
            if lane.id in known:continue
            value=distance(lane)
            if value is not None:candidates.append((value,lane))
        if candidates:
            # 路口的不同分支可能几何重叠；公开的当前车道关联优先于横距微差。
            # 已完成换道的车体不再被旧车道覆盖时，自然使用实际目标车道。
            on_route=[item for item in candidates if item[1].id in scene.route_lane_ids]
            if on_route:return min(on_route,key=lambda item:item[0])[1]
            return min(candidates, key=lambda item: item[0])[1]
        return lanes.get(scene.ego.lane_id)

    def _continuation(self, scene, lane, lanes):
        """只沿导航声明的有序道路分支，不能从 successors 任挑一个出口。"""
        if scene.scenario=='interplan':
            from .borrowing_contract import borrowing_geometry
            borrowing=borrowing_geometry(scene)
            if borrowing is not None and lane.id in borrowing.get('allowed_added_lane_ids',borrowing['borrowed_lane_ids']):
                # This traversal is explicitly temporary and includes its
                # return. Native opposing centerlines and successors retain
                # their original direction for all other traffic.
                return clean_polyline(borrowing['traversal_points']).copy()
        if lane.id in scene.route_lane_ids:
            # 平台导航已处理路口/环岛入口出口的几何连接。重新拼原始车道中心
            # 会丢掉连接曲线，甚至因端点间隙提前截断，使车停在入口或出口前。
            # 邻道不在导航序列时仍使用下方拓扑核验，不能强行拉回旧车道。
            return clean_polyline(scene.route).copy()
        chain = self._interplan_chain(scene, lane, lanes)
        if chain is not None:
            return clean_polyline(np.vstack([item.center for item in chain]))
        path = np.asarray(lane.center, float).copy()
        ordered = scene.route_lane_ids
        own_segment = self._group(scene, lane.id)
        index = next((i for i, key in enumerate(ordered)
                      if self._group(scene, key) == own_segment), None)
        if index is None:
            if scene.scenario == "navsim" and len(scene.route) >= 2:
                # A crossing connector can cover ego yet lead away from the
                # supplied navigation. It cannot silently become a turn intent.
                return clean_polyline(scene.route).copy()
            return path
        current = lane
        for key in ordered[index+1:]:
            intended = lanes.get(key)
            if intended is None:
                break
            segment = self._group(scene, key)
            allowed = [lanes[k] for k in current.successors if k in lanes
                       and self._group(scene, k) == segment]
            if not allowed:
                break
            end_heading = project_polyline(current.center[-1], current.center)[2]
            def cost(candidate):
                start_heading = project_polyline(candidate.center[0], candidate.center)[2]
                return (np.linalg.norm(current.center[-1]-candidate.center[0])
                        + 5*abs(float(wrap_angle(start_heading-end_heading))))
            chosen = min(allowed, key=cost)
            gap = float(np.linalg.norm(current.center[-1]-chosen.center[0]))
            if gap > max(3., .8*max(current.width, chosen.width)):
                break
            path = np.vstack((path, chosen.center))
            current = chosen
        return clean_polyline(path)

    def _interplan_chain(self, scene, lane, lanes):
        """Verify an explicit native longitudinal chain supplied by the adapter.

        A neighbouring lane can lead through a different connector from the
        current source. It must use its own public-route continuation, never a
        geometric jump onto the source reference or an arbitrary successor.
        """
        if scene.scenario != 'interplan':
            return None
        intent = scene.diagnostics.get('interplan_navigation', {})
        table = intent.get('lane_continuations') if isinstance(intent, dict) else None
        if not isinstance(table, dict):
            return None
        ids = table.get(lane.id)
        if ids is None:
            return [lane]
        order = intent.get('ordered_roadblock_ids')
        if (not isinstance(ids, list) or not ids or ids[0] != lane.id
                or any(not isinstance(key, str) or key not in lanes for key in ids)
                or not isinstance(order, list) or not order
                or self._group(scene, lane.id) != str(order[0])):
            raise ValueError('interPlan有序车道延伸证据无效')
        chain = [lanes[key] for key in ids]
        index = 0
        for source, target in zip(chain, chain[1:]):
            group = self._group(scene, target.id)
            if group != str(order[index]):
                index += 1
                if index >= len(order) or group != str(order[index]):
                    raise ValueError('interPlan车道延伸跳过有序道路分支')
            if (target.id not in source.successors
                    or np.linalg.norm(source.center[-1]-target.center[0]) > 2.):
                raise ValueError('interPlan车道延伸不是连续的原生有向连接')
        return chain

    def _interplan_crossable_distance(self, scene, source, target, lanes, required):
        """Distance over which both lanes retain a crossable shared boundary.

        Native segment ends can split an otherwise continuous lane pair. A
        junction or a diverging successor cannot contribute to the lateral
        change window even when the target's longitudinal route continues.
        This is a geometric prefilter; full-body/MPC checks still apply.
        """
        source_chain = self._interplan_chain(scene, source, lanes)
        target_chain = self._interplan_chain(scene, target, lanes)
        if source_chain is None or target_chain is None:
            return None
        import shapely
        reference = clean_polyline(np.vstack([lane.center for lane in source_chain]))
        other = clean_polyline(np.vstack([lane.center for lane in target_chain]))
        ego_s = project_polyline(scene.ego.position, reference, heading=scene.ego.heading)[0]
        other_s = project_polyline(scene.ego.position, other, heading=scene.ego.heading)[0]
        available = max(0., min(float(required), float(self.p['lookahead_m']),
            polyline_lengths(reference)[-1]-ego_s, polyline_lengths(other)[-1]-other_s))
        if available <= 1e-8:
            return 0.
        # Cache only a verified static-map interval, never the old distance to
        # it. Every observation reprojects its current position and subtracts
        # current progress. Any changed geometry/topology/permission invalidates
        # the key, and entering beyond the verified interval requires a rescan.
        signature = blake2b(digest_size=16)
        signature.update(str(([lane.id for lane in source_chain], [lane.id for lane in target_chain],
                              self.p['sample_m'], self.p['lookahead_m'])).encode('utf-8'))
        for lane in source_chain+target_chain:
            signature.update(str((lane.id, self._group(scene, lane.id), lane.left,
                                  lane.right, lane.successors)).encode('utf-8'))
            for values in (lane.center, lane.polygon):
                signature.update(np.asarray(values, dtype=np.float64).tobytes())
            for edge in lane.boundaries:
                signature.update(str(edge.get('crossable')).encode('ascii'))
                signature.update(np.asarray(edge.get('points', []), dtype=np.float64).tobytes())
        key = signature.digest()
        cached = self._crossable_windows.get(key)
        if (cached is not None and cached['begin']-1e-8 <= ego_s <= cached['end']+1e-8
                and (cached['complete'] or ego_s+available <= cached['end']+1e-8)):
            return float(max(0., min(available, cached['end']-ego_s)))
        anchors = [ego_s, ego_s+available]
        # Include segment boundaries so an uncovered connector/gap cannot hide
        # entirely between regular sampling points.
        for lane in source_chain+target_chain:
            anchors.extend(project_polyline(np.asarray(lane.center)[[0, -1]], reference,
                previous_s=ego_s, window=float(self.p['lookahead_m'])+20.)[0].tolist())
        ss = spatial_samples(ego_s, ego_s+available, min(.5, float(self.p['sample_m'])), anchors=anchors)
        base = sample_polyline(reference, ss)
        target_s, _, target_heading = project_polyline(base, other,
            previous_s=other_s, window=float(self.p['lookahead_m'])+20.)
        remote = sample_polyline(other, target_s)
        source_heading = project_polyline(base, reference, previous_s=ego_s,
            window=float(self.p['lookahead_m'])+20.)[2]
        middle = shapely.points((base+remote)/2.)
        base_points, remote_points = shapely.points(base), shapely.points(remote)
        verified = np.zeros(len(ss), dtype=bool)
        for a in source_chain:
            own = shapely.covers(Polygon(a.polygon).buffer(.01), base_points)
            if not own.any():
                continue
            own_lines = [LineString(edge['points']) for edge in a.boundaries
                         if edge.get('crossable') is True and len(edge.get('points', [])) >= 2]
            if not own_lines:
                continue
            own &= shapely.distance(unary_union(own_lines), middle) <= .3
            for b in target_chain:
                if b.id not in (a.left, a.right) or self._group(scene, a.id) != self._group(scene, b.id):
                    continue
                lines = [LineString(edge['points']) for edge in b.boundaries
                         if edge.get('crossable') is True and len(edge.get('points', [])) >= 2]
                if not lines:
                    continue
                valid = own & shapely.covers(Polygon(b.polygon).buffer(.01), remote_points)
                valid &= shapely.distance(unary_union(lines), middle) <= .3
                valid &= np.cos(source_heading-target_heading) > 0.
                verified |= valid
        failed = np.flatnonzero(~verified)
        if len(failed):
            index = int(failed[0])
            distance = 0. if index == 0 else float(ss[index-1]-ego_s)
            complete = True
        else:
            distance = float(available)
            complete = (ego_s+available >= polyline_lengths(reference)[-1]-1e-7
                        or other_s+available >= polyline_lengths(other)[-1]-1e-7)
        if len(self._crossable_windows) > 64:
            self._crossable_windows.clear()
        self._crossable_windows[key] = dict(begin=float(ego_s), end=float(ego_s+distance),
                                            complete=bool(complete))
        return distance

    def _navigation_compatible(self, scene, source, target, lanes):
        if self._group(scene, source.id) != self._group(scene, target.id):
            return False
        intent = scene.diagnostics.get('interplan_navigation', {})
        continuations = intent.get('lane_continuations') if isinstance(intent, dict) else None
        if scene.scenario == 'interplan' and isinstance(continuations, dict) and target.id not in continuations:
            return False
        ordered = scene.route_lane_ids
        index = next((i for i, key in enumerate(ordered)
                      if self._group(scene, key) == self._group(scene, source.id)), None)
        if index is None:
            return False
        if index == len(ordered)-1:
            return True
        required = self._group(scene, ordered[index+1])
        choices = [lanes[key] for key in target.successors
                   if key in lanes and self._group(scene, key) == required]
        if not choices:
            return False
        # 不跨接横向断开的车道，也不允许转到另一个导航道路分支。
        return any(np.linalg.norm(target.center[-1]-lane.center[0])
                   <= max(3., .8*max(target.width, lane.width)) for lane in choices)

    @staticmethod
    def _shared_crossable(source, target, position):
        """按实际共边几何找权限，不依赖边界数组顺序。"""
        source_s = project_polyline(position, source.center)[0]
        a = sample_polyline(source.center, source_s)
        b = sample_polyline(target.center, project_polyline(a, target.center)[0])
        middle = Point((a+b)/2)
        for lane in (source, target):
            nearby = [edge for edge in lane.boundaries
                      if len(edge.get("points", [])) >= 2
                      and LineString(edge["points"]).distance(middle) <= .3]
            if not nearby or not all(edge.get("crossable", False) for edge in nearby):
                return False
        return True

    def _legal(self, scene, source, target, lanes):
        if target.id not in (source.left, source.right):
            return "不是同向相邻车道"
        if not self._shared_crossable(source, target, scene.ego.position):
            return "共享边界不可跨越或权限缺失"
        if not self._navigation_compatible(scene, source, target, lanes):
            return "目标车道与有序导航分支不兼容"
        speed = np.linalg.norm(scene.ego.velocity)
        distance = polyline_lengths(target.center)[-1]-project_polyline(scene.ego.position, target.center)[0]
        required = max(self.p["blend_min_m"], speed*self.p["blend_time_s"])+8.
        budget = self._navigation_change_budget(scene, source, target, lanes)
        if budget is not None:
            if not budget['reachable']:
                return '导航分流前无可达连续变道窗口，保持车道制动'
            if budget['preparing']:
                return '导航连续变道前先沿当前车道降速'
            required = budget['blend_m']+budget['end_reserve_m']
        shared = self._interplan_crossable_distance(scene, source, target, lanes, required)
        if shared is not None:
            distance = shared
        if distance < required-1e-7:
            return "目标车道剩余长度不足"
        return None

    def _braking_distance(self, scene, target_speed, braking_bound=None):
        """Conservative jerk-limited preparation distance, not a control command."""
        from .stop_control import jerk_limited_speed_transition
        speed = float(np.linalg.norm(scene.ego.velocity))
        previous = np.asarray(scene.diagnostics.get('previous_control', [0., 0.]), float)
        tangent = np.array([np.cos(scene.ego.heading), np.sin(scene.ego.heading)])
        acceleration = max(float(scene.ego.acceleration @ tangent), float(previous[0]))
        bound = self.motion_limits['braking'] if braking_bound is None else float(braking_bound)
        try:
            profile = jerk_limited_speed_transition(speed, target_speed, acceleration, .1,
                self.motion_limits['jerk'], bound, max_acceleration=self.motion_limits['maximum_acceleration'])
        except ValueError:
            self._braking_profile_s = None
            return float('inf')
        self._braking_profile_s = profile['duration_s']
        return float(profile['distance_upper_m'])

    def _maneuver_speed_cap(self, scene, path):
        """Use the same center-reference bicycle geometry as the MPC."""
        from .realtime_solver import bicycle_geometry
        arc = polyline_lengths(path)
        ss = spatial_samples(0., arc[-1], .2)
        points = sample_polyline(path, ss)
        heading = np.unwrap(np.arctan2(np.gradient(points[:, 1], ss),
                                      np.gradient(points[:, 0], ss)))
        curvature = np.gradient(heading, ss)
        wheelbase, rear = bicycle_geometry(scene.ego.length, scene.ego.wheelbase_m,
                                            scene.ego.rear_axle_to_center_m)
        if np.max(np.abs(rear*curvature)) >= 1.:
            return None
        steering = np.arctan(wheelbase*curvature/np.sqrt(1.-(rear*curvature)**2))
        if np.max(np.abs(steering)) > self.motion_limits['steering']*.95:
            return None
        rate_per_m = float(np.max(np.abs(np.gradient(steering, ss))))
        return min(np.sqrt(self.motion_limits['lateral_acceleration']/
                           max(float(np.max(np.abs(curvature))), 1e-6)),
                   self.motion_limits['steering_rate']/max(rate_per_m, 1e-6))*.9

    def _navigation_change_budget(self, scene, source, target, lanes):
        """Allocate a finite pre-junction window among mandatory adjacent moves.

        Only verified interPlan routing can request a shorter spatial blend.
        The budget includes braking, each actual completion hold and a final
        reserve; steering/curvature and observed traffic are not relaxed.
        """
        intent = self._interplan_navigation(scene, source)
        if intent is None or target.id != intent.get('next_lane_id'):
            return None
        ids = intent.get('pre_branch_lane_ids')
        counts = intent.get('current_roadblock_remaining_lane_changes')
        if (not isinstance(ids, list) or len(ids) < 2 or ids[:2] != [source.id, target.id]
                or len(ids) != len(set(ids)) or not isinstance(counts, dict)
                or any(key not in lanes or type(counts.get(key)) is not int for key in ids)):
            return None
        count = len(ids)-1
        if intent.get('pre_branch_remaining_lane_changes') != count:
            raise ValueError('interPlan分流前连续变道数量与原生车道序列不符')
        pairs = list(zip([lanes[key] for key in ids], [lanes[key] for key in ids[1:]]))
        if any(b.id not in (a.left, a.right) or self._group(scene, a.id) != self._group(scene, b.id)
               or counts[b.id] != counts[a.id]-1
               or not self._shared_crossable(a, b, scene.ego.position) for a, b in pairs):
            raise ValueError('interPlan连续变道缺少逐步同向可跨共边证据')
        cached = self.state.get('navigation_budget')
        if not np.isfinite(list(self.motion_limits.values())).all() or min(self.motion_limits.values()) <= 0.:
            raise ValueError('连续导航变道需要有限正动力学限值')
        windows = [self._interplan_crossable_distance(scene, a, b, lanes, self.p['lookahead_m'])
                   for a, b in pairs]
        if any(value is None for value in windows):
            return None
        window = min(windows)
        evidence = blake2b(digest_size=16)
        evidence.update(str((ids, intent['goal_lane_id'], window, scene.ego.heading,
            scene.rules.get('desired_speed'), self.motion_limits, self.p)).encode('utf-8'))
        for values in (scene.ego.position, scene.ego.velocity, scene.ego.acceleration,
                       scene.diagnostics.get('previous_control', [0., 0.])):
            evidence.update(np.asarray(values, dtype=np.float64).tobytes())
        evidence.update(scene.drivable.wkb)
        for identity in ids:
            native = lanes[identity]
            evidence.update(np.asarray(native.center, dtype=np.float64).tobytes())
            evidence.update(np.asarray(native.polygon, dtype=np.float64).tobytes())
            evidence.update(str((native.width, native.speed_limit, native.boundaries)).encode('utf-8'))
        signature = evidence.hexdigest()
        if cached is not None and signature == self.state.get('navigation_budget_signature'):
            # Exact observed state/map reuse is safe even for a stopped car at
            # a later timestamp. Moving an extra metre always changes the key.
            self.state['navigation_budget_time'] = float(scene.time)
            return cached
        if not np.isfinite(self.stop_margin_m) or self.stop_margin_m < 0.:
            raise ValueError('导航分流停车余量必须有限且非负')
        reserve = scene.ego.length/2+self.stop_margin_m
        speed = float(np.linalg.norm(scene.ego.velocity))
        nominal = max(self.p['blend_min_m'], speed*self.p['blend_time_s'])
        if count == 1 and window >= nominal+8.:
            return None
        budget = dict(source_lane_id=source.id, target_lane_id=target.id, goal_lane_id=intent['goal_lane_id'],
            pre_branch_lane_ids=list(ids), remaining_changes=count, window_m=float(window),
            window_at_allocation_m=float(window),
            braking_distance_m=None, blend_m=None, speed_cap_mps=0., reachable=False,
            braking_profile_seconds=None,
            end_reserve_m=float(reserve), completion_hold_distance_m=None,
            braking_bound_mps2=self.motion_limits['maximum_braking'],
            preparing=False, rejection='insufficient_braking_hold_and_geometric_window')
        ceiling = min(float(scene.rules.get('desired_speed', speed)), source.speed_limit, target.speed_limit)
        if (cached is not None and cached['goal_lane_id'] == intent['goal_lane_id']
                and cached['speed_cap_mps'] > 0.
                and ids in (cached['pre_branch_lane_ids'], cached['pre_branch_lane_ids'][1:])):
            # Continue a verified sequence at its previous cap instead of
            # repeatedly accelerating and braking between neighbouring lanes.
            ceiling = min(ceiling, cached['speed_cap_mps'])
        for braking_bound in sorted({self.motion_limits['braking'], self.motion_limits['maximum_braking']}):
            for candidate_speed in np.arange(np.floor(ceiling/.25)*.25, .24, -.25):
                braking = self._braking_distance(scene, candidate_speed, braking_bound)
                hold_distance = count*candidate_speed*self.p['complete_hold_s']
                blend = min(nominal, (window-braking-hold_distance-reserve)/count)
                if blend < 3.:
                    continue
                caps = []
                for index, (a, b) in enumerate(pairs):
                    future = copy(scene); future.ego = copy(scene.ego)
                    reference = self._continuation(scene, a, lanes)
                    arc = project_polyline(scene.ego.position, reference)[0]
                    arc += braking+index*(blend+candidate_speed*self.p['complete_hold_s'])
                    position = sample_polyline(reference, arc)
                    heading = project_polyline(position, reference, previous_s=arc)[2]
                    future.ego.position = position
                    future.ego.heading = heading
                    future.ego.velocity = candidate_speed*np.array([np.cos(heading), np.sin(heading)])
                    future.ego.acceleration = np.zeros(2)
                    future.ego.lane_id = a.id
                    path = self._path(future, a, b, lanes, blend_m=blend, extent_m=blend+2.)
                    ego_arc = project_polyline(future.ego.position, path)[0]
                    ahead = sample_polyline(path, spatial_samples(ego_arc,
                        min(polyline_lengths(path)[-1], ego_arc+blend+2.), .2))
                    cap = self._maneuver_speed_cap(future, ahead)
                    if cap is None or candidate_speed > cap or not self._road_ok(future, path):
                        break
                    caps.append(cap)
                if len(caps) == count:
                    budget.update(braking_distance_m=float(braking), blend_m=float(blend),
                        braking_profile_seconds=self._braking_profile_s,
                        completion_hold_distance_m=float(hold_distance),
                        braking_bound_mps2=float(braking_bound), speed_cap_mps=float(candidate_speed),
                        reachable=True, preparing=bool(speed > candidate_speed+.1), rejection=None)
                    break
            if budget['reachable']:
                break
        self.state['navigation_budget'] = budget
        self.state['navigation_budget_time'] = float(scene.time)
        self.state['navigation_budget_signature'] = signature
        return budget

    def _refresh_active_budget(self, scene, lanes):
        budget = self.state.get('navigation_budget')
        if budget is None:
            return
        ids = budget['pre_branch_lane_ids']
        if (scene.scenario != 'interplan' or any(key not in lanes for key in ids)
                or budget['goal_lane_id'] != scene.diagnostics.get('mission_goal_lane_id')):
            self.state['navigation_budget'] = None
            return
        windows = [self._interplan_crossable_distance(scene, lanes[a], lanes[b], lanes, self.p['lookahead_m'])
                   for a, b in zip(ids, ids[1:])]
        if any(value is None for value in windows):
            self.state['navigation_budget'] = None
            return
        budget['window_m'] = float(min(windows))
        distance = self._braking_distance(scene, budget['speed_cap_mps'], budget['braking_bound_mps2'])
        budget['braking_distance_m'] = float(distance) if np.isfinite(distance) else None
        if not np.isfinite(distance):
            budget.update(speed_cap_mps=0., reachable=False,
                          rejection='observed_initial_acceleration_not_viable')
        elif distance+budget['end_reserve_m'] > budget['window_m']:
            budget.update(speed_cap_mps=0., reachable=False,
                          rejection='observed_window_no_longer_stoppable')
        self.state['navigation_budget_time'] = float(scene.time)

    def _navigation_change_needed(self, scene, source, target, lanes):
        """当前车道无法继续既定导航时，优先选择可接入的合法邻道。"""
        intent = self._interplan_navigation(scene, source)
        if intent is not None and target.id == intent['next_lane_id']:
            count = intent['candidate_remaining_lane_changes'].get(target.id)
            if (target.id in (source.left, source.right) and type(count) is int
                    and count == intent['remaining_lane_changes']-1):
                # This grants navigation priority only. _legal, observed gaps,
                # predicted occupancy and MPC constraints still have to pass.
                return True
        return (not self._navigation_compatible(scene,source,source,lanes)
                and self._navigation_compatible(scene,source,target,lanes))

    @staticmethod
    def _interplan_navigation(scene, source):
        if scene.scenario != 'interplan':
            return None
        intent = scene.diagnostics.get('interplan_navigation')
        if not isinstance(intent, dict):
            return None
        if (intent.get('source_lane_id') != source.id or source.id != scene.ego.lane_id
                or intent.get('goal_lane_id') != scene.diagnostics.get('mission_goal_lane_id')
                or type(intent.get('remaining_lane_changes')) is not int
                or intent['remaining_lane_changes'] < 0
                or not isinstance(intent.get('candidate_remaining_lane_changes'), dict)):
            return None
        return intent

    def _right_overtake_reason(self, scene, source, target, lanes, traffic=None):
        """限制绕过慢前车的右侧超车，不把普通右变道或归右一并禁止。"""
        if (target.id != source.right or self.p['allow_right_overtake']
                or self._navigation_change_needed(scene, source, target, lanes)):
            return None
        traffic = traffic if traffic is not None else self._traffic(scene, None, source, check_future=False)
        front = traffic['front']
        actor = next((obj for obj in scene.actors if front and obj.id == front['id']), None)
        desired = float(scene.rules.get('desired_speed', np.linalg.norm(scene.ego.velocity)))
        if (actor is not None and actor.kind in ('vehicle', 'bicycle')
                and front['speed_mps'] + self.p['minimum_gain_mps'] < desired
                and traffic['estimated_speed_mps'] < desired-1e-9):
            return '禁止为绕过本车道慢前车主动从右侧超车；此右换道非导航必需'
        return None

    def _traffic(self, scene, predictions, lane, check_future=True):
        """可见当前净距及 EKF 未来占道检查，仅决定候选是否值得求解。"""
        ego_s, _, heading = project_polyline(scene.ego.position, lane.center)
        tangent = np.array([np.cos(heading), np.sin(heading)])
        ego_speed = max(0., float(scene.ego.velocity @ tangent))
        desired = float(scene.rules.get("desired_speed", ego_speed))
        front = None; rear = None; rejection = None; predicted_gap = float("inf")
        lane_polygon = Polygon(lane.polygon)
        for actor in scene.actors:
            if not actor.visible:
                continue
            if not actor_shape(actor).intersects(lane_polygon):
                continue
            other_s = project_polyline(actor.position, lane.center, previous_s=ego_s,
                                      window=self.p["lookahead_m"]+self.p["rear_gap_m"])[0]
            projected_half = (abs(np.cos(actor.heading-heading))*actor.length
                              + abs(np.sin(actor.heading-heading))*actor.width)/2
            ego_half = (abs(np.cos(scene.ego.heading-heading))*scene.ego.length
                        + abs(np.sin(scene.ego.heading-heading))*scene.ego.width)/2
            gap = abs(other_s-ego_s)-projected_half-ego_half
            other_speed = max(0., float(actor.velocity @ tangent))
            item = {"id": actor.id, "gap_m": float(gap), "speed_mps": other_speed}
            if other_s >= ego_s:
                if front is None or gap < front["gap_m"]:
                    front = item
            else:
                item["closing_ttc_s"] = (gap/(other_speed-ego_speed)
                                         if other_speed > ego_speed+.01 else None)
                if rear is None or gap < rear["gap_m"]:
                    rear = item
        if front and front["gap_m"] < self.p["front_gap_m"]+self.p["front_headway_s"]*ego_speed:
            rejection = "目标车道前方净距不足"
        if rear and rear["gap_m"] < self.p["rear_gap_m"]+self.p["rear_closing_time_s"]*max(0., rear["speed_mps"]-ego_speed):
            rejection = "目标车道后方净距或追近时间不足"
        for actor in scene.actors:
            if not check_future or rejection is not None:
                break
            if not actor.visible or actor.id not in predictions.trajectories:
                continue
            trajectory = predictions.trajectories[actor.id]
            times = np.asarray(predictions.times[:len(trajectory)])
            mask = (times>.2) & (times<=self.p["prediction_check_s"])
            rows = np.asarray(trajectory)[mask]
            if not len(rows):
                continue
            other_s, lateral, tangent_heading = project_polyline(
                rows[:, :2], lane.center, previous_s=ego_s,
                window=self.p["lookahead_m"]+self.p["rear_gap_m"])
            angle = rows[:, 2]-tangent_heading
            if actor.kind == "pedestrian":
                half_long = np.full(len(rows), actor.radius or actor.width/2)
                half_lateral = half_long
            else:
                half_long = (abs(np.cos(angle))*actor.length+abs(np.sin(angle))*actor.width)/2
                half_lateral = (abs(np.cos(angle))*actor.width+abs(np.sin(angle))*actor.length)/2
            # 批量投影的包围投影只做保守筛选；真正车体交叠仍由同一MPC逐时验收。
            occupied = abs(lateral)<=lane.width/2+half_lateral
            signed_gap = other_s-(ego_s+ego_speed*times[mask])
            gaps = abs(signed_gap)-half_long-scene.ego.length/2
            if not occupied.any():
                continue
            predicted_gap = min(predicted_gap, float(np.min(gaps[occupied])))
            predicted_speed = np.maximum(0., rows[:, 3]*np.cos(angle))
            required = np.where(signed_gap>=0,
                                self.p["front_gap_m"]+self.p["front_headway_s"]*ego_speed,
                                self.p["rear_gap_m"]+self.p["rear_closing_time_s"]*np.maximum(0., predicted_speed-ego_speed))
            required = np.maximum(required, self.p["prediction_min_gap_m"])
            if np.any(occupied & (gaps<required)):
                rejection = rejection or "EKF预测目标车道间隙不足"
        if front:
            free_speed = min(desired, front["speed_mps"]+max(0., front["gap_m"]-self.p["front_gap_m"])/4.)
        else:
            free_speed = desired
        return {"front": front, "rear": rear, "estimated_speed_mps": float(free_speed),
                "predicted_min_gap_m": None if not np.isfinite(predicted_gap) else predicted_gap,
                "rejection": rejection}

    def _path(self, scene, source, target, lanes, *, blend_m=None, extent_m=None):
        """五次分段横向插值，终端沿目标中心线延伸，不指定到达时刻。"""
        reference = self._continuation(scene, source, lanes)
        if target is source:
            # 普通循道沿已连接的导航中心线。按瞬时转角再生成长距离五次
            # “归中”会把入弯时的曲率差放大成外鼓路径，甚至指向出口实线。
            # 实际初始偏差由 MPC 的恢复包络处理，jerk/转角速率保持控制连续。
            # 主动换道以及模型局部引导点仍使用各自的五次参考。
            return reference
        ego_s, d0, base_heading = project_polyline(scene.ego.position, reference,
                                                  heading=scene.ego.heading)
        total = polyline_lengths(reference)[-1]
        speed = float(np.linalg.norm(scene.ego.velocity))
        if blend_m is None:
            budget = self._navigation_change_budget(scene, source, target, lanes)
            blend = (budget['blend_m'] if budget is not None and budget['reachable'] else
                     max(self.p["blend_min_m"], speed*self.p["blend_time_s"]))
        else:
            blend = float(blend_m)
        end = min(total, ego_s+(self.p["lookahead_m"] if extent_m is None else extent_m))
        ss = spatial_samples(max(0.,ego_s-15.),end,self.p['sample_m'],
                             anchors=(ego_s,ego_s+blend))
        base = sample_polyline(reference, ss)
        headings = project_polyline(base, reference, previous_s=ego_s,
                                     heading=base_heading,
                                     window=self.p["lookahead_m"]+20.)[2]
        normals = np.c_[-np.sin(headings), np.cos(headings)]
        if target is source:
            target_d = np.zeros(len(base))
        else:
            target_reference = self._continuation(scene, target, lanes)
            target_ego_s = project_polyline(scene.ego.position, target_reference)[0]
            target_s = project_polyline(base, target_reference, previous_s=target_ego_s,
                                       window=self.p["lookahead_m"]+20.)[0]
            target_points = sample_polyline(target_reference, target_s)
            target_d = np.sum((target_points-base)*normals, axis=1)
        relative = ss-ego_s
        terminal = blend
        terminal_d = float(np.interp(terminal, relative, target_d))
        start=initial_lateral_state(scene,reference,ego_s,d0,base_heading)
        first=np.gradient(target_d,ss);second=np.gradient(first,ss)
        finish=(terminal_d,float(np.interp(ego_s+terminal,ss,first)),
                float(np.interp(ego_s+terminal,ss,second)))
        offsets=quintic_offsets(relative,terminal,start,finish)
        # 身后点只支持参考投影，不能影响未来的边界状态与车体检查。
        before=relative<0
        offsets[before]=start[0]+relative[before]*start[1]+.5*relative[before]**2*start[2]
        # 车道宽度或弯道半径变化时，终端继续精确目标车道，而非固定横向偏移。
        after = relative >= terminal
        offsets[after] = target_d[after]
        path = clean_polyline(base+normals*offsets[:, None])
        if (scene.scenario == 'interplan' and target is not source
                and extent_m is None
                and self._interplan_chain(scene, target, lanes) is not None
                and relative[-1] >= terminal-1e-7):
            # The lateral transition has finished. Follow the target's native
            # route through its connector instead of ending at the source's
            # junction boundary. This tail never extends the crossing window.
            tail_s, _, _ = project_polyline(path[-1], target_reference,
                previous_s=target_ego_s, window=float(self.p['lookahead_m'])+20.)
            residual = float(np.linalg.norm(path[-1]-sample_polyline(target_reference, tail_s)))
            tail_end = min(polyline_lengths(target_reference)[-1], target_ego_s+self.p['lookahead_m'])
            if residual <= .5 and tail_end > tail_s+1e-7:
                tail = sample_polyline(target_reference,
                    spatial_samples(tail_s, tail_end, self.p['sample_m']))
                path = clean_polyline(np.vstack((path, tail[1:])))
        return path

    def _road_ok(self, scene, path):
        if len(path)<2:
            return False
        headings = np.arctan2(np.gradient(path[:, 1]), np.gradient(path[:, 0]))
        # 批量使用完整矩形；只扫描局部包围盒内的实线，避免身体×全地图循环。
        indices = np.arange(0, len(path), max(1, int(2./self.p["sample_m"])))
        positions = path[indices]; angles = headings[indices]
        c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
        local = np.array([[scene.ego.length/2, scene.ego.width/2],
                          [scene.ego.length/2, -scene.ego.width/2],
                          [-scene.ego.length/2, -scene.ego.width/2],
                          [-scene.ego.length/2, scene.ego.width/2]])
        corners = np.stack((positions[:, 0, None]+c*local[:, 0]-s*local[:, 1],
                            positions[:, 1, None]+s*local[:, 0]+c*local[:, 1]), axis=-1)
        bodies = polygons(corners)
        road = None
        if scene.scenario == 'interplan':
            key = (blake2b(scene.drivable.wkb, digest_size=16).digest(), self.p['geometry_margin_m'])
            road = self._prepared_roads.get(key)
        if road is None:
            road = scene.drivable.buffer(self.p['geometry_margin_m'])
            if scene.scenario == 'interplan':
                import shapely
                shapely.prepare(road)
                if len(self._prepared_roads) > 4:
                    self._prepared_roads.clear()
                self._prepared_roads[key] = road
        if not np.all(covers(road, bodies)):
            return False
        lo = np.min(corners, axis=(0, 1)); hi = np.max(corners, axis=(0, 1))
        lines = []
        for lane in scene.lanes:
            for boundary in lane.boundaries:
                if boundary.get("crossable", False) or boundary.get('kind')=='virtual_lane_boundary':
                    continue
                points = np.asarray(boundary.get("points", []), float)
                if len(points)<2 or np.any(np.max(points, axis=0)<lo) or np.any(np.min(points, axis=0)>hi):
                    continue
                lines.append(LineString(points))
        if lines and np.any(intersects(unary_union(lines), bodies)):
            return False
        return True

    def select(self, scene, predictions):
        started = perf_counter()
        lanes = {lane.id: lane for lane in scene.lanes}
        current = self._lane(scene, lanes) if lanes else None
        candidates = []
        event = None
        if current is None:
            path = clean_polyline(scene.route).copy()
            return LocalReferenceResult(path, int(self.state["revision"]), {
                "phase": "keep", "maneuver_active": False, "source_lane_id": None,
                "target_lane_id": None, "selected_source": "navigation",
                "candidates": [],
                "selection_wall_s": perf_counter()-started})
        phase = self.state["phase"]
        if phase in ('initiate', 'hold'):
            self._refresh_active_budget(scene, lanes)
        if phase not in ('initiate', 'hold'):
            intent = self._interplan_navigation(scene, current)
            next_lane = lanes.get(intent.get('next_lane_id')) if intent is not None else None
            if next_lane is not None:
                budget = self._navigation_change_budget(scene, current, next_lane, lanes)
                if budget is None:
                    self.state['navigation_budget'] = None
            else:
                self.state['navigation_budget'] = None
        if phase in ("initiate", "hold"):
            target = lanes.get(self.state["target_lane_id"])
            source = lanes.get(self.state["source_lane_id"])
            if target is not None and source is not None:
                _, d, tangent = project_polyline(scene.ego.position, target.center)
                lateral_speed = abs(float(scene.ego.velocity @ np.array([-np.sin(tangent), np.cos(tangent)])))
                complete = (abs(d)<=self.p["complete_lateral_m"]
                            and abs(float(wrap_angle(scene.ego.heading-tangent)))<=self.p["complete_heading_rad"]
                            and lateral_speed<=self.p["complete_lateral_speed_mps"])
                if complete:
                    if self.state["complete_since"] is None:
                        self.state["complete_since"] = float(scene.time)
                    if scene.time-self.state["complete_since"]>=self.p["complete_hold_s"]-1e-8:
                        self.state["phase"] = "complete"
                        self.state["last_completed_at"] = float(scene.time)
                        event = "complete"
                else:
                    self.state["complete_since"] = None
                _, source_d, _ = project_polyline(scene.ego.position, source.center)
                traffic = self._traffic(scene, predictions, target)
                # 仅在尚未离开原车道中心附近时取消；已跨出的车体不能突然被拉回。
                if (not complete and abs(source_d)<=self.p["abort_lateral_m"]
                        and traffic["rejection"] is not None):
                    self.state["phase"] = "cancel"
                    self.state["target_lane_id"] = source.id
                    self.state["path"] = None
                    self.state["last_cancelled_at"] = float(scene.time)
                    self.state["revision"] = int(self.state["revision"])+1
                    event = "cancel"
                    candidates.append({"lane_id": target.id, **traffic})
                else:
                    if self.state["phase"] != "complete":
                        self.state["phase"] = "hold"
                    path = (np.asarray(self.state["path"], float)
                            if self.state["path"] is not None
                            else self._path(scene, source, target, lanes))
                    self.state["path"] = path.tolist()
                    if self.state["phase"] == "complete":
                        path = self._path(scene, target, target, lanes)
                        self.state["path"] = path.tolist()
                    return self._result(path, candidates, started, event)
            else:
                self.state["phase"] = "cancel"
                self.state["path"] = None
                self.state["last_cancelled_at"] = float(scene.time)
                self.state["revision"] = int(self.state["revision"])+1
                event = "cancel_map_changed"
        # 基础换道完成后采用实际目标车道，不固定返回原车道。
        cached_keep = self.state.get("keep_path")
        completed_target = (self.state["phase"] == "complete"
                            and self.state["target_lane_id"] == current.id)
        same_navigation_road=any(self._group(scene,current.id)==self._group(scene,key) for key in scene.route_lane_ids)
        if not same_navigation_road and not completed_target:
            # 路口车道关联可能暂指向重叠的另一分支。无主动换道承诺时，
            # 始终保留已知导航连接，不能把该关联自动变成局部转向意图。
            path = np.asarray(scene.route, float).copy()
        elif cached_keep is not None and self.state.get("keep_lane_id") == current.id:
            path = np.asarray(cached_keep, float)
            along = project_polyline(scene.ego.position, path, heading=scene.ego.heading)[0]
            if polyline_lengths(path)[-1]-along<60.:
                path = self._path(scene, current, current, lanes)
        else:
            path = self._path(scene, current, current, lanes)
        self.state["keep_path"] = path.tolist()
        self.state["keep_lane_id"] = current.id
        selected = current
        chosen_source = ("navigation_initialization_recovery" if
            scene.diagnostics.get('navigation_initialization',{}).get('status') in ('active','reference_only_unverified') else "navigation")
        budget = self.state.get('navigation_budget')
        if budget is not None and (budget['preparing'] or not budget['reachable']):
            chosen_source = 'navigation_speed_preparation'
        intent = self._interplan_navigation(scene, current)
        navigation_sequence = (intent is not None and intent.get('next_lane_id') in lanes
            and intent['remaining_lane_changes'] > 0)
        can_change = (self.state["last_completed_at"] is None
                      or scene.time-self.state["last_completed_at"]>=self.p["dwell_s"]
                      or navigation_sequence)
        can_change = can_change and (self.state.get("last_cancelled_at") is None
                                    or scene.time-self.state["last_cancelled_at"]>=self.p["dwell_s"])
        candidate_due = (self.state.get("last_candidate_time") is None
                         or scene.time-self.state["last_candidate_time"]>=self.p["candidate_period_s"]-1e-8)
        if can_change and candidate_due:
            self.state["last_candidate_time"] = float(scene.time)
            own_traffic = self._traffic(scene, predictions, current, check_future=False)
            candidates.append({"lane_id": current.id, "source": "keep", **own_traffic})
            best_gain = self.p["minimum_gain_mps"]
            selected_priority = 0
            for key in (current.left, current.right):
                if key not in lanes:
                    continue
                lane = lanes[key]
                reason = self._legal(scene, current, lane, lanes)
                navigation_required=self._navigation_change_needed(scene,current,lane,lanes)
                reason = reason or self._right_overtake_reason(scene, current, lane, lanes, own_traffic)
                traffic = (self._traffic(scene, predictions, lane) if reason is None else
                           {"front": None, "rear": None, "estimated_speed_mps": 0.,
                            "predicted_min_gap_m": None, "rejection": reason})
                gain = traffic["estimated_speed_mps"]-own_traffic["estimated_speed_mps"]
                # 无收益的返回不应被“超车收益”门槛卡住。安全等效时允许归右，
                # 无须先有左变道历史；但不能覆盖导航必需或更好的合法超车候选。
                keep_right = key == current.right and gain >= -1e-9
                intent = self._interplan_navigation(scene, current)
                if keep_right and intent is not None:
                    count = intent['candidate_remaining_lane_changes'].get(key)
                    if count is None or count > intent['remaining_lane_changes']:
                        # Do not abandon an explicitly required goal lane for
                        # a zero-benefit keep-right maneuver. Actual obstacle
                        # avoidance with a positive gain remains a candidate.
                        keep_right = False
                priority = (3 if navigation_required else 2 if gain > self.p['minimum_gain_mps']+1e-9
                            else 1 if keep_right else 0)
                item = {"lane_id": key, "source": "base", **traffic, "gain_mps": float(gain),
                        "navigation_required":navigation_required, "keep_right": keep_right}
                item["rejection"] = reason or traffic["rejection"]
                proposed = None
                preferred = priority > selected_priority or (priority == selected_priority == 2 and gain > best_gain+1e-9)
                if item["rejection"] is None and preferred:
                    proposed = self._path(scene, current, lane, lanes)
                    if not self._road_ok(scene, proposed):
                        item["rejection"] = "完整车体粗检超出合法走廊或跨越实线"
                if item["rejection"] is None and preferred and proposed is not None:
                    selected = lane; path = proposed; best_gain = gain
                    selected_priority = priority
                    chosen_source = ("navigation_lane_change" if navigation_required else
                                     "base_keep_right" if priority == 1 else "base_lane_change")
                elif item["rejection"] is None and priority == 0:
                    item["rejection"] = "换道收益不足"
                candidates.append(item)
            self.state["candidate_diagnostics"] = deepcopy(candidates)
        elif can_change:
            candidates = deepcopy(self.state.get("candidate_diagnostics", []))
        if selected is not current:
            self.state.update(phase="initiate", source_lane_id=current.id,
                              target_lane_id=selected.id, path=path.tolist(),
                              selected_source=chosen_source, started_at=float(scene.time),
                              complete_since=None, revision=int(self.state["revision"])+1)
            event = "initiate"
        else:
            if self.state["phase"] not in ("complete", "cancel"):
                self.state["phase"] = "keep"
            self.state.update(source_lane_id=current.id, target_lane_id=current.id,
                              selected_source=chosen_source)
            self.state["path"] = None
        return self._result(path, candidates, started, event)

    def _result(self, path, candidates, started, event):
        return LocalReferenceResult(np.asarray(path, float), int(self.state["revision"]), {
            "phase": self.state["phase"],
            "maneuver_active": self.state["phase"] in ("initiate", "hold"),
            "source_lane_id": self.state["source_lane_id"],
            "target_lane_id": self.state["target_lane_id"],
            "selected_source": self.state["selected_source"],
            "reference_geometry": ("quintic_lane_change" if self.state["phase"] in ("initiate", "hold")
                                   else "connected_lane_center_with_mpc_offset_recovery"),
            "candidates": candidates,
            "navigation_lane_change_budget": deepcopy(self.state.get('navigation_budget')),
            "candidate_evaluated_at": self.state.get("last_candidate_time"),
            "event": event, "selection_wall_s": perf_counter()-started})
