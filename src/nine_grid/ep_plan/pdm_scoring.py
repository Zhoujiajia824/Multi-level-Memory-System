"""EP-Plan 同帧质量评分。所有交通事实只从观测、冻结预测和规划前状态读取。"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import shapely

from .comfort import comfort_channels
from ..contracts import QualityReport
from ..geometry import (circle_rectangle_distance, clean_polyline, lane_speed_limits,
                       project_polyline, wrap_angle)
from .planner import _validate_prediction_input, body_vertices
from ..realtime_solver import bicycle_geometry


def _integrate(initial, controls, dt, substeps, ratio, rear):
    """逐物理帧展开显式 Euler，累积量用每一子步开始处的速度、航向。"""
    a, steer = np.repeat(controls, substeps, axis=1).transpose(2, 0, 1)
    h = dt / substeps
    beta = np.arctan(ratio * np.tan(steer))
    result = np.empty((len(a), a.shape[1]+1, 4))
    result[:, 0] = initial
    result[:, 1:, 3] = initial[3] + np.cumsum(a*h, axis=1)
    ds = result[:, :-1, 3] * h
    result[:, 1:, 2] = initial[2] + np.cumsum(ds*np.sin(beta)/rear, axis=1)
    course = result[:, :-1, 2] + beta
    result[:, 1:, 0] = initial[0] + np.cumsum(ds*np.cos(course), axis=1)
    result[:, 1:, 1] = initial[1] + np.cumsum(ds*np.sin(course), axis=1)
    return result


def _progress_fraction(distance, reference, floor, correct_wait):
    return 1. if correct_wait else min(1., max(0., distance) / max(reference, floor))


class _Route:
    """缓存折线段，沿同一导航弧长逐步投影，候选之间不共享投影进度。"""

    def __init__(self, scene):
        route = clean_polyline(scene.route)
        if not np.isfinite(route).all():
            raise ValueError("导航路线包含非有限坐标")
        self.starts = route[:-1]
        delta = np.diff(route, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        self.lengths = lengths
        self.tangent = np.arctan2(delta[:, 1], delta[:, 0])
        self.unit = delta / lengths[:, None]
        self.arc = np.r_[0., np.cumsum(lengths)]
        self.initial = project_polyline(scene.ego.position, route, scene.diagnostics.get("route_s"),
                                        scene.ego.heading, window=10.)[0]

    def project(self, points, heading, prior):
        # 限定每个查询点自己的弧长搜索窗口，允许在连续的长直线段内移动。
        if len(self.starts) == 1:
            s = np.clip((points-self.starts[0]) @ self.unit[0], 0., self.arc[-1])
            return s, np.full(s.shape, self.tangent[0])
        lo = np.maximum(0, np.searchsorted(self.arc[1:], prior - 10.))
        hi = np.minimum(len(self.starts), np.searchsorted(self.arc[:-1], prior + 10., side="right"))
        if np.any(hi <= lo):
            raise ValueError("导航投影没有有效的连续候选段")
        # 在同一局部弧段上批量投影。避免按角点和弧段展开重复的路线数组。
        start, end = lo.min(), hi.max()
        if (end-start)*len(points) > 262144 and len(points)>1:
            # 长路线的停车线检查会一次提交所有物理子步角点，限制临时矩阵内存。
            mid = len(points)//2
            left = self.project(points[:mid], heading[:mid], prior[:mid])
            right = self.project(points[mid:], heading[mid:], prior[mid:])
            return np.concatenate((left[0], right[0])), np.concatenate((left[1], right[1]))
        segment = np.arange(start, end)
        dx = points[:, :1] - self.starts[start:end, 0]
        dy = points[:, 1:] - self.starts[start:end, 1]
        ux, uy = self.unit[start:end].T
        u = np.clip(dx*ux + dy*uy, 0., self.lengths[start:end])
        cost = (dx-u*ux)**2 + (dy-u*uy)**2 + .25*wrap_angle(self.tangent[start:end]-heading[:, None])**2
        cost[(segment < lo[:, None]) | (segment >= hi[:, None])] = np.inf
        choice = np.argmin(cost, axis=1)
        chosen = choice + start
        return self.arc[chosen]+u[np.arange(len(points)), choice], self.tangent[chosen]

    def stations(self, states):
        shape = states.shape[:2]
        if len(self.starts) == 1:
            s = np.clip((states[:, :, :2]-self.starts[0]) @ self.unit[0], 0., self.arc[-1])
            return s, np.full(shape, self.tangent[0])
        arc, tangent = np.empty(shape), np.empty(shape)
        prior = np.full(len(states), self.initial)
        for k in range(shape[1]):
            prior, tangent[:, k] = self.project(states[:, k, :2], states[:, k, 2], prior)
            arc[:, k] = prior
        return arc, tangent

    def progress_error(self, world_states, reference, floor, correct_wait):
        """同帧评分的进度缺口及对终点世界坐标的偏导。初始状态固定。"""
        arc, tangent = self.stations(world_states[None])
        end = float(arc[0, -1])
        distance = float(end - arc[0, 0])
        deficit = 1. - _progress_fraction(distance, reference, floor, correct_wait)
        derivative = np.zeros(2)
        if deficit > 0 and distance >= 0 and end < self.arc[-1]:
            # 投影钳在折线拐角时弧长局部不变。共线分段点和静止起点取前向导数。
            j = int(np.searchsorted(self.arc, end))
            if j == 0 or end != self.arc[j] or np.allclose(self.unit[j-1], self.unit[j]):
                heading = tangent[0, -1]
                derivative = -np.array([np.cos(heading), np.sin(heading)]) / max(reference, floor)
        return max(0., distance), deficit, derivative


class _Traffic:
    """缓存每个物理采样时刻及 TTC 查询时刻的圆形或定向矩形占据。"""

    def __init__(self, predictions, query, *, clearance):
        self.ids = sorted(predictions.actors)
        self.boxes, self.circles = [], []
        for i, identity in enumerate(self.ids):
            actor = predictions.actors[identity]
            track = np.asarray(predictions.trajectories[identity], float)
            if (not np.isfinite((actor.length, actor.width, actor.heading)).all()
                    or min(actor.length, actor.width) <= 0.
                    or (actor.radius is not None and (not np.isfinite(actor.radius) or actor.radius <= 0.))):
                raise ValueError(f"对象 {identity} 的占据几何无效")
            # 地图约束匹配失败仍可能有完整的自由运动预测，只有物理预测本身失效才不可评分。
            if predictions.diagnostics.get(identity, {}).get("kinematic_valid") is False:
                raise ValueError(f"对象 {identity} 的物理运动预测无效")
            if (not np.allclose(track[0, :2], actor.position, atol=1e-8, rtol=0.)
                    or abs(wrap_angle(track[0, 2]-actor.heading)) > 1e-8
                    or abs(track[0, 3]-np.linalg.norm(actor.velocity)) > 1e-8):
                raise ValueError(f"预测首点未绑定到同一帧对象 {identity}")
            xyz = np.column_stack([np.interp(query, predictions.times, col) for col in
                                   (track[:, 0], track[:, 1], np.unwrap(track[:, 2]))])
            if actor.kind == "pedestrian":
                self.circles.append((i, xyz[:, :2], actor.radius or actor.width/2.))
            else:
                if clearance:
                    shape = shapely.polygons(body_vertices(xyz, actor.length, actor.width))
                else:
                    # TTC 只需要相交布尔值，缓存矩形方向与支撑半径，避免重复构造 GEOS 面。
                    shape = np.column_stack((np.cos(xyz[:, 2]), np.sin(xyz[:, 2]),
                                             np.full(len(query), actor.length/2.),
                                             np.full(len(query), actor.width/2.)))
                self.boxes.append((i, xyz[:, :2], np.hypot(actor.length, actor.width)/2.,
                                   shape))
        if self.boxes:
            self.boxes = tuple(map(np.asarray, zip(*self.boxes)))

    def contacts(self, states, polygons, length, width, *, clearance):
        """按外接圆下界剔除确定不相交或不可能更近的对象，余下计算真实轮廓净距。"""
        batch, samples = states.shape[:2]
        hit = np.zeros((batch, samples, len(self.ids)), bool)
        gap = np.full(batch, np.inf)
        for i, xy, radius in self.circles:
            d = circle_rectangle_distance(xy, radius, states[:, :, :2], states[:, :, 2], length, width)
            hit[:, :, i] = d <= 0.
            gap = np.minimum(gap, d.min(axis=1))
        if self.boxes:
            indices, xy, radius, shapes = self.boxes
            # 分离时最小实体净距不大于最小中心距。碰撞检测则只需检查外接圆重叠对。
            dx = states[:, :, None, 0] - xy[:, :, 0].T
            dy = states[:, :, None, 1] - xy[:, :, 1].T
            dist2 = dx*dx + dy*dy
            bound = np.zeros(batch)
            if clearance:
                bound = np.maximum(0., np.minimum(gap, np.sqrt(dist2.min(axis=(1, 2)))))
            threshold = radius + np.hypot(length, width)/2. + bound[:, None, None]
            b, t, a = np.nonzero(dist2 <= threshold*threshold)
            if len(b):
                other = shapes[a, t]
                if clearance:
                    distance = shapely.distance(polygons[b, t], other)
                    np.minimum.at(gap, b, distance)
                    hit[b, t, indices[a]] = distance <= 0.
                else:
                    # 精确矩形相交，四条分离轴分别来自两个车体。
                    ox, oy, l, w = other.T
                    angle = states[b, t, 2]
                    ex, ey = np.cos(angle), np.sin(angle)
                    c, s = abs(ox*ex + oy*ey), abs(ox*ey - oy*ex)
                    x, y = dx[b, t, a], dy[b, t, a]
                    hit[b, t, indices[a]] = ((abs(x*ex+y*ey) <= length/2.+c*l+s*w)
                                             & (abs(x*ey-y*ex) <= width/2.+s*l+c*w)
                                             & (abs(x*ox+y*oy) <= l+(c*length+s*width)/2.)
                                             & (abs(x*oy-y*ox) <= w+(s*length+c*width)/2.))
        return hit, np.maximum(gap, 0.)


def _comfortable(x, chi, dt, cfg):
    values, bounds, _ = comfort_channels(x, chi, dt, cfg)
    return (values.max(axis=-1) <= bounds[:, None]).all(axis=0)


def _right_pass_context(scene, predictions, state, config, stop, times, required, returning):
    """Freeze the original lane and its leading traffic for every scoring stage."""
    active = state.get("phase") in ("hold", "initiate")
    origin = state.get("source_lane_id") if active else scene.ego.lane_id
    lane = next((l for l in scene.lanes if l.id == origin), None)
    if lane is None or lane.right is None:
        return []
    exemption = ("navigation" if required == lane.right else
                 "return" if returning == lane.right else None)
    overtake = scene.rules.get("allow_right_overtake", config["local_reference"]["allow_right_overtake"])
    bypass = scene.rules.get("allow_right_bypass", True) and stop is None
    position = project_polyline(scene.ego.position, lane.center, heading=scene.ego.heading)[0]
    lane_area = shapely.Polygon(lane.polygon)
    shapely.prepare(lane_area)
    checks = []
    for key, actor in predictions.actors.items():
        if actor.kind not in ("vehicle", "bicycle", "static_obstacle"):
            continue
        s, d, heading = project_polyline(actor.position, lane.center, previous_s=position)
        if (s <= position or abs(d) >= lane.width/2 or
                not shapely.intersects_xy(lane_area, *actor.position)):
            continue
        stationary = (actor.kind == "static_obstacle" or
                      np.linalg.norm(actor.velocity) <= config["quality"]["stopped_speed_mps"])
        if not stationary and np.cos(actor.heading-heading) <= 0.:
            continue
        track = np.asarray(predictions.trajectories[key])
        xy = np.column_stack([np.interp(times, predictions.times, col) for col in track[:, :2].T])
        yaw = heading if stationary else np.interp(times, predictions.times, np.unwrap(track[:, 2]))
        in_lane = shapely.intersects_xy(lane_area, xy[:,0], xy[:,1])
        checks.append((key, xy, in_lane, np.cos(yaw), np.sin(yaw), (scene.ego.width+actor.width)/2,
                       exemption or ("bypass" if stationary else "overtake"),
                       bool(exemption or (bypass if stationary else overtake))))
    return checks


def _right_pass_events(dense, checks):
    # Only a crossing of the original leader's longitudinal station on the
    # right constitutes a pass. A nominal lane ID or speed advantage does not.
    events = [[] for _ in dense]
    for key, xy, in_lane, c, s, clearance, kind, permitted in checks:
        dx, dy = (dense[:, :, :2]-xy).transpose(2, 0, 1)
        along = c*dx + s*dy
        across = c*dy - s*dx
        crossing = ((along[:, :-1] < 0.) & (along[:, 1:] >= 0.) &
                    (across[:, 1:] <= -clearance) & in_lane[1:])
        for i in np.flatnonzero(crossing.any(axis=1)):
            events[i].append(dict(actor_id=key, kind=kind, permitted=permitted))
    return events


class ScoreContext:
    """每帧仅允许建立一次进度分母，缓存环境，不缓存试算的动作和轨迹。"""

    def __init__(self, scene, predictions, config, stop_s, previous_controls=None, previous_time=None):
        self.time, self.frame, self.version = scene.time, scene.frame_id, scene.version
        self.reference_m = self.reference_index = self.reference_source = None
        self._established = False
        self.m, self.cfg, self.rules = config["mpc"], config["quality"], config["rules"]
        self.dt, self.n = self.m["step_s"], self.m["horizon_steps"]
        self.sub = self.m["physics_substeps"]
        self.times = np.arange(self.n+1)*self.dt
        self.offsets = np.asarray(self.cfg["ttc_offsets_s"], float)
        self.ttc_times = self.times[:, None] + self.offsets
        self.sample_times = np.arange(self.n*self.sub+1)*(self.dt/self.sub)
        self.error = None
        try:
            _validate_prediction_input(scene, predictions, self.ttc_times.max())
            if predictions.times[-1] + 1e-8 < self.ttc_times.max():
                raise ValueError("TTC 所需预测尾段缺失")
            self.actors = _Traffic(predictions, self.sample_times, clearance=True)
            self.ttc_actors = _Traffic(predictions, self.ttc_times.ravel(), clearance=False)
            if scene.drivable is None or scene.drivable.is_empty:
                raise ValueError("缺少可行驶区域")
            self.route = _Route(scene)
            if scene.rules.get("speed_limit") is None:
                fallback = scene.rules.get("desired_speed", self.m["maximum_speed_mps"])
                scene = replace(scene, rules=dict(scene.rules, speed_limit=fallback))
            self.speed_limits = lane_speed_limits(scene, self.m["maximum_speed_mps"])
            self.road = scene.drivable.buffer(self.m["body_constraint_tolerance_m"])
            shapely.prepare(self.road)
            lines = [edge["points"] for lane in scene.lanes for edge in lane.boundaries
                     if not edge.get("crossable", True) and edge.get("kind") not in
                     ("virtual_connection", "virtual_lane_boundary")]
            self.lines = shapely.MultiLineString(lines) if lines else None
            if self.lines is not None:
                shapely.prepare(self.lines)
            ego = scene.ego
            self.length, self.width = ego.length, ego.width
            if not np.isfinite((self.length, self.width)).all() or min(self.length, self.width) <= 0.:
                raise ValueError("自车几何无效")
            wheelbase, self.rear = bicycle_geometry(ego.length, ego.wheelbase_m, ego.rear_axle_to_center_m)
            self.ratio = self.rear / wheelbase
            self.initial = np.array([*ego.position, ego.heading, np.linalg.norm(ego.velocity)])
            self.prev = np.asarray(scene.diagnostics.get("previous_control", [0., 0.]), float).copy()
            if not np.isfinite(self.initial).all() or self.prev.shape != (2,) or not np.isfinite(self.prev).all():
                raise ValueError("缺少有效自车初始状态或上一控制量")
            self.overlap = None
            if previous_controls is not None and previous_time is not None:
                shift = int(round((scene.time-previous_time)/self.dt))
                if 0 < shift < self.n:
                    history = np.asarray(previous_controls, float)
                    if history.shape == (self.n, 2) and np.isfinite(history).all():
                        self.overlap = history[shift:].copy()
            # 规划目标已扣停车余量，交通违规依据为实际受控线，不能由候选改变。
            line = scene.rules.get("stop_s")
            if stop_s is not None:
                actual = float(stop_s) + self.rules["stop_margin_m"]
                line = actual if line is None else min(actual, float(line))
            if line is not None and not np.isfinite(line):
                raise ValueError("停车依据位置无效")
            self.stop_line = line
            # Geometry checks can still reject a nominal route or a pending
            # return. Bind navigation and passing permissions only after them.
            self._navigation_input = (scene, predictions, config)
        except (ValueError, TypeError, IndexError, KeyError, shapely.errors.GEOSException) as exc:
            self.error = str(exc)

    def _invalid(self, message):
        return QualityReport(self.frame, False, None, {}, False, False, [message], time=self.time)

    def _freeze_navigation(self, options):
        scene, predictions, config = self._navigation_input
        self._navigation_input = None
        state = scene.diagnostics.get("maneuver_state", {})
        required = scene.rules.get("required_lane_id") or scene.diagnostics.get("required_lane_id")
        returning = state.get("return_lane_id") or scene.rules.get("return_lane_id")
        self.end_sections = None
        if options is not None:
            sections = [info["end_section"] for info in options.directions.values()
                        if info["available"] and "end_section" in info]
            if sections:
                self.end_sections = shapely.MultiLineString(sections)
                shapely.prepare(self.end_sections)
            available = {trial["target_lane_id"] for _, trial in options.choices.values()
                         if trial["phase"] in ("hold", "initiate")}
            if required not in available:
                required = options.required_lane
            if returning not in available:
                returning = None
            if state.get("target_lane_id") not in available:
                state = {}
        self.required_lane_id = required
        self.right_pass = _right_pass_context(scene, predictions, state, config, self.stop_line,
                                              self.sample_times, required, returning)
        target = required
        if not target and state.get("phase") in ("hold", "initiate"):
            target = state.get("target_lane_id")
        self.target = next((shapely.LineString(lane.center) for lane in scene.lanes if lane.id == target), None)

    def score_base(self, plans, *, options=None):
        if self._established:
            raise RuntimeError("同帧基础进度参照已冻结，不能用新候选重建")
        self._established = True
        if not self.error:
            try:
                self._freeze_navigation(options)
            except (ValueError, TypeError, IndexError, KeyError, shapely.errors.GEOSException) as exc:
                self.error = str(exc)
        return self._batch(plans, base=True)

    def score(self, plans):
        if not self._established:
            raise RuntimeError("须先建立同帧基础进度参照")
        return self._batch(plans, base=False)

    def _check(self, plan, states, controls):
        if not plan.valid:
            return "规划器未返回可执行轨迹"
        if (plan.frame_id != self.frame or plan.version != self.version
                or plan.coordinates != "states:world_xy_m;controls:acceleration_mps2_steering_rad"
                or not np.isclose(plan.time, self.time, atol=1e-8, rtol=0.)):
            return "规划轨迹与评分原帧、时间、版本或坐标不一致"
        if (states.shape != (self.n+1, 4) or controls.shape != (self.n, 2)
                or not np.isfinite(states).all() or not np.isfinite(controls).all()):
            return "轨迹数组维度或数值无效"
        if (np.min(states[:, 3]) < -1e-8
                or np.min(controls[:, 0]) < self.m["acceleration_min_mps2"]-1e-8
                or np.max(controls[:, 0]) > self.m["acceleration_max_mps2"]+1e-8
                or np.max(abs(controls[:, 1])) > self.m["steering_abs_max_rad"]+1e-8):
            return "控制量超出物理执行范围"

    def _batch(self, plans, base):
        if self.error:
            return [self._invalid(self.error) for _ in plans]
        reports = [None] * len(plans)
        indices, states, controls = [], [], []
        for i, plan in enumerate(plans):
            try:
                x, u = np.asarray(plan.states, float), np.asarray(plan.controls, float)
                error = self._check(plan, x, u)
            except (TypeError, ValueError, OverflowError) as exc:
                error = f"轨迹数据无效 {exc}"
            if error:
                reports[i] = self._invalid(error)
            else:
                indices.append(i)
                states.append(x)
                controls.append(u)
        if not indices:
            return reports
        controls = np.stack(controls)
        dense = _integrate(self.initial, controls, self.dt, self.sub, self.ratio, self.rear)
        diff = np.stack(states) - dense[:, ::self.sub]
        diff[:, :, 2] = wrap_angle(diff[:, :, 2])
        aligned = np.max(abs(diff), axis=(1, 2)) <= 1e-6
        for i in np.asarray(indices)[~aligned]:
            reports[i] = self._invalid("候选状态与原帧实控动力学不一致")
        if not aligned.any():
            return reports
        indices = np.asarray(indices)[aligned]
        try:
            metrics = self._metrics(dense[aligned], controls[aligned])
        except (ValueError, shapely.errors.GEOSException) as exc:
            for i in indices:
                reports[i] = self._invalid(str(exc))
            return reports
        if base:
            # 优先使用满足规则的基础轨迹。若全部有明确违规，仍有真实的物理进度与零分。
            eligible = [j for j, m in enumerate(metrics) if all(m["gates"].values())]
            self.reference_source = "base_compliant" if eligible else "base_all_zero"
            index = max(eligible or range(len(metrics)), key=lambda j: metrics[j]["progress_m"])
            self.reference_index = int(indices[index])
            self.reference_m = metrics[index]["progress_m"]
        for i, m in zip(indices, metrics):
            if self.reference_m is None:
                reports[i] = self._invalid("缺少可评分的基础进度参照")
                continue
            progress = _progress_fraction(m["progress_m"], self.reference_m,
                                          self.cfg["progress_floor_m"], m["correct_wait"])
            m.update(reference_progress_m=self.reference_m, reference_source=self.reference_source,
                     progress=progress)
            weights = self.cfg["weights"]
            score = sum(w*m[key] for key, w in weights.items()) / sum(weights.values())
            if not all(m["gates"].values()):
                score = 0.
            reports[i] = QualityReport(self.frame, True, float(score), m, not m["ttc"],
                                       not m["gates"]["collision_free"], time=self.time)
        return reports

    def _stop_margins(self, corners, dense, stations):
        if self.stop_line is None:
            return np.zeros(len(dense)), np.full(len(dense), np.inf)
        # 控制节点仅用于限制搜索范围，真正越线检查覆盖全部物理子步和四角。
        prior = np.repeat(stations, self.sub, axis=1)[:, :dense.shape[1]]
        arc, _ = self.route.project(corners.reshape(-1, 2), np.repeat(dense[:, :, 2], 4), np.repeat(prior, 4))
        front = arc.reshape(len(dense), -1, 4).max(axis=2)
        return np.maximum(front.max(axis=1)-self.stop_line, 0.), self.stop_line-front[:, -1]

    def _metrics(self, dense, controls):
        batch, samples = dense.shape[:2]
        x = dense[:, ::self.sub]
        stations, tangent = self.route.stations(x)
        progress = np.maximum(0., stations[:, -1]-stations[:, 0])
        wrong_way = ((x[:, :, 3] >= self.rules["wrong_way_min_speed_mps"]) &
                     (abs(wrap_angle(x[:, :, 2]-tangent)) > self.rules["wrong_way_heading_limit_rad"]))
        limits = self.speed_limits(dense[:, :, :2].reshape(-1, 2)).reshape(batch, samples)
        excess_speed = np.maximum(0., dense[:, :, 3]-limits)
        if not np.isfinite(excess_speed).all():
            raise ValueError("限速评价依据缺失")

        corners = body_vertices(dense.reshape(-1, 4), self.length, self.width).reshape(batch, samples, 4, 2)
        bodies = shapely.polygons(corners)
        offroad = ~shapely.covers(self.road, bodies)
        beyond_end = np.zeros_like(offroad)
        if self.end_sections is not None:
            near = shapely.intersects(self.end_sections, bodies)
            if np.any(near):
                beyond_end[near] = shapely.relate_pattern(bodies[near], self.end_sections, "T********")
                offroad |= beyond_end
        crossing = np.zeros_like(offroad)
        if self.lines is not None:
            # 只触碰边界与跨越边界分开，以真实矩形内部是否侵入实线为准。
            near = shapely.intersects(self.lines, bodies)
            if np.any(near):
                crossing[near] = shapely.relate_pattern(bodies[near], self.lines, "T********")
        excess_stop, stop_gap = self._stop_margins(corners, dense, stations)
        collision, gap = self.actors.contacts(dense, bodies, self.length, self.width, clearance=True)

        steer = np.concatenate((controls[:, :, 1], controls[:, -1:, 1]), axis=1)
        chi = x[:, :, 2] + np.arctan(self.ratio*np.tan(steer))
        comfort = _comfortable(x, chi, self.dt, self.cfg["comfort"])
        stopped = x[:, :, 3] < self.cfg["stopped_speed_mps"]
        threats = np.zeros((batch, self.ttc_times.size, len(self.actors.ids)), bool)
        if self.actors.ids:
            ttc = np.repeat(x, len(self.offsets), axis=1)
            velocity = x[:, :, 3, None] * np.stack([np.cos(chi), np.sin(chi)], axis=-1)
            ttc[:, :, :2] += (velocity[:, :, None, :]*self.offsets[:, None]).reshape(batch, -1, 2)
            threats, _ = self.ttc_actors.contacts(ttc, None, self.length, self.width, clearance=False)
            threats &= ~np.repeat(stopped, len(self.offsets), axis=1)[:, :, None]

        # 只对齐实际已执行后的重叠区间。没有上一轮计划时比较首控与当前执行器状态。
        scale = np.array([self.m["normalization"]["acceleration_mps2"], self.m["normalization"]["steering_rad"]])
        prev = np.broadcast_to(self.prev, (batch, 1, 2))
        if self.overlap is None:
            continuity = np.mean(((controls[:, :1]-prev)/scale)**2, axis=(1, 2))
        else:
            continuity = np.mean(((controls[:, :len(self.overlap)]-self.overlap)/scale)**2, axis=(1, 2))
        rate = np.diff(controls, axis=1, prepend=prev) / self.dt
        rate_cost = np.mean((rate / [self.m["jerk_abs_max_mps3"], self.m["steering_rate_abs_max_radps"]])**2,
                            axis=(1, 2))
        nav_error = np.zeros(batch)
        if self.target is not None:
            nav_error = shapely.distance(self.target, shapely.points(x[:, -1, :2]))

        right_pass = _right_pass_events(dense, self.right_pass)
        result = []
        for i in range(batch):
            contact = collision[i].any(axis=1)
            ttc_hit = threats[i].any(axis=1)
            speed_ok = excess_speed[i].max() <= self.m["speed_numerical_tolerance_mps"]
            stop_ok = excess_stop[i] <= self.m["body_constraint_tolerance_m"]
            pass_ok = all(event["permitted"] for event in right_pass[i])
            rule_ok = bool(stop_ok and speed_ok and pass_ok and not crossing[i].any())
            gates = dict(collision_free=not contact.any(), on_road=not offroad[i].any(),
                         correct_direction=not wrong_way[i].any(), rules=rule_ok)
            severity = (offroad[i].mean() + crossing[i].mean() + wrong_way[i].mean()
                        + excess_speed[i].mean()/self.m["normalization"]["speed_mps"]
                        + excess_stop[i]/self.length)
            # 停车点按统一停车余量及基础静止净距确定。远处有灯不能让原地停滞得到满分。
            wait_distance = (self.rules["stop_margin_m"] + self.m["follow_min_gap_m"]
                             + self.m["body_constraint_tolerance_m"])
            result.append(dict(
                gates=gates, right_pass=right_pass[i], progress_m=float(progress[i]), ttc=float(not ttc_hit.any()), comfort=float(comfort[i]),
                evaluated_actor_ids=list(self.actors.ids),
                collision_actor_ids=[self.actors.ids[j] for j in np.flatnonzero(collision[i].any(axis=0))],
                collision_samples=int(contact.sum()),
                first_collision_s=float(self.sample_times[contact][0]) if contact.any() else None,
                ttc_actor_ids=[self.actors.ids[j] for j in np.flatnonzero(threats[i].any(axis=0))],
                first_ttc_s=float(self.ttc_times.ravel()[ttc_hit].min()) if ttc_hit.any() else None,
                min_clearance_m=float(gap[i]) if np.isfinite(gap[i]) else None,
                correct_wait=bool(stop_gap[i] <= wait_distance and rule_ok and stopped[i, -1]),
                stop_line_s=self.stop_line, stop_excess_m=float(excess_stop[i]),
                maximum_overspeed_mps=float(excess_speed[i].max()),
                line_violation_samples=int(crossing[i].sum()), offroad_samples=int(offroad[i].sum()),
                unverified_end_samples=int(beyond_end[i].sum()),
                violation_severity=float(severity), navigation_error_m=float(nav_error[i]),
                continuity_cost=float(continuity[i]), control_rate_cost=float(rate_cost[i])))
        return result
