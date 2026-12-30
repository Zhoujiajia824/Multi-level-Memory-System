"""PDM几何提案。全程复用已核实的导航连接，只对当前候选做局部横移过渡。"""
from __future__ import annotations

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from .geometry import clean_polyline, polyline_lengths, project_polyline, sample_polyline, wrap_angle
from .pdm_topology import KEEP, LEFT, RIGHT
from .pdm_parameters import offset_limit
from .planner import body_vertices


def path_choices(scene, config, selection, answer):
    """一条几何路径供同组速度提案共用。基础候选不读取模型答案。"""
    if answer is None:
        for behavior, (choice, _) in selection.choices.items():
            label = {KEEP: "CURRENT", LEFT: "LEFT", RIGHT: "RIGHT"}[behavior]
            yield choice.diagnostics["target_lane_id"], label, 0., choice
        return
    lanes = {lane.id:lane for lane in scene.lanes}
    info = selection.diagnostics
    target = lanes.get(info["target_lane_id"])
    settings = config["pdm"]
    if target is None or answer.target_lane_id != target.id:
        return
    params = answer.pdm_parameters
    center = params["lateral_offset_m"]
    spacing = settings["sampling"]["reflection" if answer.source=="reflection" else "regular"][0]
    for offset in (center, round(center-spacing, 8), round(center+spacing, 8)):
        if abs(offset) <= offset_limit(scene, target)+1.e-8:
            yield target.id, params["centerline"], offset, selection


def _tangents(path):
    dx, dy = np.gradient(path, axis=0, edge_order=2).T
    return np.unwrap(np.arctan2(dy,dx))


def _center_sample(scene, road, spacing, count, lane=None):
    road = clean_polyline(road)
    arc = polyline_lengths(road)
    anchor = scene.diagnostics.get("route_s") if np.array_equal(road, scene.route) else None
    # 邻道从本轮原生车道开始投影，避免在环道后续重复路段上取最近点。
    chart = lane.center if (anchor is None and lane is not None
                            and np.array_equal(road[0],lane.center[0])) else road
    start = project_polyline(scene.ego.position, chart, anchor, scene.ego.heading)[0]
    stations = start+np.arange(count)*spacing
    xy = sample_polyline(road, stations)
    # 状态仿真需要有限前瞻，终点外仅延拓末切向，防止端点重复导致虚假掉头。
    xy += np.maximum(0., stations-arc[-1])[:,None]*(road[-1]-road[-2])/(arc[-1]-arc[-2])
    chi = _tangents(xy)
    # 弯道地图为折线，平滑几何切向以消除地图采样点上的曲率脉冲。
    chi = gaussian_filter1d(chi, .5*scene.ego.width/spacing, mode="nearest")
    return xy, chi


def transition_length(scene, config, distance, lane_width):
    cfg = config["pdm"]
    scale = min(1., np.sqrt(abs(distance) / lane_width))
    return max(cfg["transition_min_m"], cfg["transition_time_s"]*np.linalg.norm(scene.ego.velocity)*scale)


def _transition_lanes(scene, lanes, lane, reach):
    """仅取本次车身扫掠范围内的有向纵向后继，禁止任意延长到其他可行驶分支。"""
    nav = scene.diagnostics.get("nuplan_navigation", {})
    chain = nav.get("lane_continuations", {}).get(lane.id, [lane.id])
    distance = -project_polyline(scene.ego.position, lane.center, heading=scene.ego.heading)[0]
    result = []
    for key in chain:
        current = lanes.get(key)
        if current is None or (result and (key not in result[-1].successors or
                np.linalg.norm(result[-1].center[-1]-current.center[0]) > 2.)):
            break
        result.append(current)
        distance += polyline_lengths(current.center)[-1]
        if distance >= reach:
            break
    return result


def transition_error(scene, config, source, target, road, path, offset, lanes):
    """发起、保持均重验实测姿态至落点间的道路与标线，不使用交通收益。"""
    ego = scene.ego
    anchor = scene.diagnostics.get("route_s") if np.array_equal(road, scene.route) else None
    start, d, _ = project_polyline(ego.position, road, anchor, ego.heading)
    length = transition_length(scene, config, d-offset, target.width)
    if polyline_lengths(road)[-1]-start < length:
        return "insufficient_native_centerline"
    count = int(np.ceil(length/config["local_reference"]["sample_m"]))+1
    if count > len(path) or not np.isfinite(path[:count]).all():
        return "invalid_transition_geometry"
    # 切向用于积分，车身角用后轴关系得到的psi，两者在转向时不同。
    bodies = shapely.polygons(body_vertices(path[:count, [0, 1, 3]], ego.length, ego.width))
    if not shapely.covers(scene.drivable, bodies).all():
        return "transition_outside_drivable_area"
    reach = length+ego.length
    src = _transition_lanes(scene, lanes, source, reach)
    dst = _transition_lanes(scene, lanes, target, reach)
    if not src or not dst:
        return "missing_transition_corridor"
    shapes = {lane.id: shapely.Polygon(lane.polygon) for lane in src+dst}
    corridor = shapely.union_all(list(shapes.values())).buffer(config["mpc"]["body_constraint_tolerance_m"])
    if not shapely.covers(corridor, bodies).all():
        return "transition_outside_confirmed_lane_pair"
    # 以实际落点横断面验收车宽，不能用整段车道宽度中位数代替局部可用宽度。
    section = sample_polyline(road, start+length)
    tangent = project_polyline(section, road, start+length)[2]
    normal = np.array([-np.sin(tangent),np.cos(tangent)])
    edges = section + (offset+np.array([-.5,.5])*ego.width)[:,None]*normal
    if not any(shapes[lane.id].covers(shapely.LineString(edges)) for lane in dst):
        return "insufficient_target_cross_section"
    # 边界可在分段处变化。路口连接段和后继实线不能继承起点的虚线许可。
    blocked = [edge["points"] for lane in src+dst for edge in lane.boundaries
               if (not edge.get("crossable") or "solid" in str(edge.get("marking","")).lower())
               and len(edge.get("points", ())) >= 2]
    if blocked and shapely.relate_pattern(bodies, shapely.MultiLineString(blocked), "T********").any():
        return "transition_crosses_solid_boundary"
    side = "left" if source.left == target.id else "right"
    connectors = scene.diagnostics.get("nuplan_connector_lane_ids", ())
    spans = np.zeros(len(bodies), bool)
    allowed = np.zeros_like(spans)
    dst_ids = {lane.id for lane in dst}
    occupied = {key: shapely.relate_pattern(bodies, shape, "T********") for key, shape in shapes.items()}
    for a in src:
        if a.id in dst_ids:
            continue  # 两条纵向链在完成横移后汇合
        for b in dst:
            overlap = occupied[a.id] & occupied[b.id]
            spans |= overlap
            if (not overlap.any() or a.id in connectors or b.id in connectors
                    or getattr(a, side) != b.id):
                continue
            for lane in (a,b):
                lines = [edge["points"] for edge in lane.boundaries
                         if edge.get("crossable") and len(edge.get("points", ())) >= 2]
                if not lines:
                    break
                overlap &= shapely.intersects(shapely.MultiLineString(lines), bodies)
            else:
                allowed |= overlap
    if (spans & ~allowed).any():
        return "missing_transition_boundary_permission"
    return None


def build_path(scene, config, center_sample, offset, wheelbase, rear, limits_at, braking, lane_width):
    """从当前几何中心、车体朝向和已执行转角平滑过渡到目标车道。

    车道横偏相对所选中心线。模型冻结引导点的d坐标不叠加到横偏。
    五次Hermite权函数只生成此PDM提案，不是MPC跟踪走廊。
    """
    ego = scene.ego
    spacing = config["local_reference"]["sample_m"]
    xy, chi = center_sample
    s = np.arange(len(xy))*spacing
    normal = np.column_stack((-np.sin(chi), np.cos(chi)))
    shift = ego.position-xy[0]
    d = float(shift@normal[0])
    length = transition_length(scene, config, d-offset, lane_width)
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


def samples(scene, config, road, lane=None):
    p = config["local_reference"]
    return _center_sample(scene, road, p["sample_m"], int(np.ceil(p["lookahead_m"]/p["sample_m"])) + 2, lane)
