"""PDM几何提案。全程复用已核实的导航连接，只对当前候选做局部横移过渡。"""
from __future__ import annotations

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from .geometry import clean_polyline, polyline_lengths, project_polyline, sample_polyline, wrap_angle
from .pdm_lanes import LocalReferenceManager, crossable_marking
from .pdm_refinement import body_vertices
from .pdm_topology import KEEP, LEFT, RIGHT
from .pdm_parameters import offset_limit


def path_choices(scene, config, selection, answer):
    """一条几何路径供同组速度提案共用。基础候选不读取模型答案。"""
    if answer is None:
        for behavior, (choice, _) in selection.choices.items():
            info = choice.diagnostics
            label = {KEEP: "CURRENT", LEFT: "LEFT", RIGHT: "RIGHT"}[behavior]
            if info.get("action") == "T6":
                label = "RETURN"
            yield info["target_lane_id"], label, 0., choice
        return

    target = next((l for l in scene.lanes if l.id == selection.diagnostics["target_lane_id"]), None)
    if target is None or answer.target_lane_id != target.id:
        return
    params = answer.pdm_parameters
    center = params["lateral_offset_m"]
    spacing = config["pdm"]["sampling"]["reflection" if answer.source=="reflection" else "regular"][0]
    for offset in (center, round(center-spacing, 8), round(center+spacing, 8)):
        if abs(offset) <= offset_limit(scene, target)+1.e-8:
            yield target.id, params["centerline"], offset, selection


def transition_error(scene, config, choice, path):
    """Validate the swept reference on the union of both lanes, before traffic rollout."""
    info = choice.diagnostics
    length = info.get("transition_remaining_m")
    if not length or info["lateral_behavior"] == KEEP or info.get("borrow"):
        return None
    lanes = {l.id: l for l in scene.lanes}
    source, target = lanes[info["source_lane_id"]], lanes[info["target_lane_id"]]
    road = choice.road_center
    start = project_polyline(scene.ego.position, road, heading=scene.ego.heading)[0]
    if polyline_lengths(road)[-1] - start < length + scene.ego.length/2:
        return "target_centerline_ends_before_transition"
    step = config["local_reference"]["sample_m"]
    count = int(np.ceil((length+scene.ego.width)/step))+1
    poses = path[:count, [0, 1, 3]]
    if len(poses) != count or not np.isfinite(poses).all():
        return "invalid_transition_geometry"
    bodies = shapely.polygons(body_vertices(poses, scene.ego.length, scene.ego.width))
    manager = LocalReferenceManager(config)
    reach = length + scene.ego.width + scene.ego.length/2 + step
    corridor, lane_shapes = [], {}

    def trace(origin):
        chain = []
        remaining = polyline_lengths(origin.center)[-1] - project_polyline(scene.ego.position, origin.center)[0]
        if remaining >= reach:
            chain.append((origin, None))
        else:
            manager._continuation(scene, origin, lanes, trace=chain, distance=reach)
        for lane, bridge in chain:
            if bridge is not None:
                corridor.append(bridge["shape"])
            if lane.id not in lane_shapes:
                lane_shapes[lane.id] = shapely.Polygon(lane.polygon)
                corridor.append(lane_shapes[lane.id])
        return [lane for lane, _ in chain]

    sources, targets = trace(source), trace(target)
    # Check only the actual directed chains. A general drivable intersection
    # cannot substitute for a missing successor lane or authorize a solid line.
    for key in lane_shapes:
        forbidden = [e["points"] for e in lanes[key].boundaries if not crossable_marking(e)]
        if forbidden and shapely.relate_pattern(bodies, shapely.MultiLineString(forbidden), "T********").any():
            return "noncrossable_transition_boundary"
    side = "left" if source.left == target.id else "right"
    reverse = "right" if side == "left" else "left"
    for a in sources:
        for b in targets:
            if a.id == b.id or manager._segment(a.id) != manager._segment(b.id):
                continue
            straddling = (shapely.intersects(lane_shapes[a.id], bodies)
                          & shapely.intersects(lane_shapes[b.id], bodies))
            if not straddling.any():
                continue
            if getattr(a, side) != b.id or getattr(b, reverse) not in (None, a.id):
                return "inconsistent_transition_successors"
            for lane in (a, b):
                permitted = [e["points"] for e in lane.boundaries if crossable_marking(e)]
                if not permitted or not shapely.intersects(shapely.MultiLineString(permitted),
                                                            bodies[straddling]).all():
                    return "missing_transition_boundary_permission"
    tolerance = config["mpc"]["body_constraint_tolerance_m"]
    if not shapely.covers(shapely.union_all(corridor).buffer(tolerance), bodies).all():
        return "transition_outside_lane_corridor"
    return None


def _tangents(path):
    dx, dy = np.gradient(path, axis=0, edge_order=2).T
    return np.unwrap(np.arctan2(dy,dx))


def _center_sample(scene, road, spacing, count):
    road = clean_polyline(road)
    arc = polyline_lengths(road)
    anchor = scene.diagnostics.get("route_s") if np.array_equal(road, scene.route) else None
    start = project_polyline(scene.ego.position, road, anchor, scene.ego.heading)[0]
    stations = start+np.arange(count)*spacing
    xy = sample_polyline(road, stations)
    # 状态仿真需要有限前瞻，终点外仅延拓末切向，防止端点重复导致虚假掉头。
    xy += np.maximum(0., stations-arc[-1])[:,None]*(road[-1]-road[-2])/(arc[-1]-arc[-2])
    chi = _tangents(xy)
    # 弯道地图为折线，平滑几何切向以消除地图采样点上的曲率脉冲。
    chi = gaussian_filter1d(chi, .5*scene.ego.width/spacing, mode="nearest")
    return xy, chi


def build_path(scene, config, center_sample, offset, wheelbase, rear, limits_at, braking, transition_m=None):
    """从当前几何中心、车体朝向和已执行转角平滑过渡到目标车道。

    车道横偏相对所选中心线。模型冻结引导点的d坐标不叠加到横偏。
    五次Hermite权函数只生成此PDM提案，不是MPC跟踪走廊。
    """
    ego = scene.ego
    cfg = config["pdm"]
    spacing = config["local_reference"]["sample_m"]
    xy, chi = center_sample
    s = np.arange(len(xy))*spacing
    normal = np.column_stack((-np.sin(chi), np.cos(chi)))
    shift = ego.position-xy[0]
    d = float(shift@normal[0])
    v = np.linalg.norm(ego.velocity)
    length = transition_m or max(cfg["transition_min_m"], cfg["transition_time_s"]*v*min(1., np.sqrt(abs(d-offset)/3.5)))
    t = np.minimum(s / length, 1.)
    w = (1.-t)**3*(1.+3.*t+6.*t*t)
    derivative = t*(1.-t)**3*(1.+3.*t)
    previous = scene.diagnostics.get("previous_control", (0.,0.))
    beta0 = np.arctan(rear/wheelbase*np.tan(previous[1]))
    initial_tangent = ego.heading + beta0
    # 起点从实际车辆状态连接；使用向量斜率避免竖直切向的除零。
    path = xy + normal*(offset+w*(d-offset))[:,None] + w[:,None]*(shift-d*normal[0])
    desired = np.array([np.cos(initial_tangent), np.sin(initial_tangent)])
    slope = desired - np.gradient(path, spacing, axis=0, edge_order=2)[0]
    path += (length*derivative)[:,None]*slope
    # 每帧都从零曲率重建过渡，会把转向留在滚动时域的远端。
    # 用同起点斜率的三次Hermite的初曲率，终点横向一二阶导数仍归零。
    curvature = 6.*(offset-d) - 4.*length*(slope@normal[0])
    path += (.5*curvature*t*t*(1.-t)**3)[:,None]*normal
    extension = max(0., s[-1]-polyline_lengths(path)[-1])
    if extension > 1.e-7:
        tangent = path[-1]-path[-2]
        path = np.vstack((path,path[-1]+extension*tangent/np.linalg.norm(tangent)))
    path = sample_polyline(path, s)
    chi = _tangents(path)
    chi[0] += wrap_angle(initial_tangent-chi[0])
    curvature = gaussian_filter1d(np.gradient(chi,spacing), .5*ego.width/spacing, mode="nearest")
    # 后轴无侧滑关系 dpsi/ds≈(chi-psi)/rear 的中点离散，作LQR前馈。
    # 实际车辆始终以完整非线性自行车模型独立传播。
    alpha = np.exp(-spacing/rear)
    psi = np.empty_like(chi)
    psi[0] = chi[0]-beta0
    psi[1:], _ = lfilter([1.-alpha], [1.,-alpha], .5*(chi[1:]+chi[:-1]), zi=[alpha*psi[0]])
    feedforward = np.arctan((wheelbase/rear)*np.tan(chi-psi))
    curve_limit = np.sqrt(config["rules"]["curve_reference_lateral_acceleration_mps2"] /
                          np.maximum(np.abs(curvature),1.e-8))
    # 把道路曲率和限速变化沿弧长反向传播为可提前减速的速度上界。
    limits = limits_at(path)
    envelope = np.minimum(curve_limit, limits)**2 + 2.*braking*s
    ahead = np.sqrt(np.maximum(0., np.minimum.accumulate(envelope[::-1])[::-1]-2.*braking*s))
    return np.column_stack((path, chi, psi, feedforward, limits, ahead))


def samples(scene, config, road):
    p = config["local_reference"]
    return _center_sample(scene, road, p["sample_m"], int(np.ceil(p["lookahead_m"]/p["sample_m"])) + 2)
