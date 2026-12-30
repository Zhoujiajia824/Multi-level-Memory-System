"""PDM几何提案。全程复用已核实的导航连接，只对当前候选做局部横移过渡。"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from nine_grid.geometry import clean_polyline, polyline_lengths, project_polyline, sample_polyline, wrap_angle
from .pdm_topology import KEEP, LEFT, RIGHT
from .pdm_parameters import offset_limit


def path_choices(scene, config, selection, answer):
    """一条几何路径供同组速度提案共用。基础候选不读取模型答案。"""
    if answer is None:
        # When the actuators cannot move at all, an identical parked proposal
        # must not initiate an unexecuted lane change.
        for behavior in (KEEP, LEFT, RIGHT):
            if behavior not in selection.choices:
                continue
            choice, state = selection.choices[behavior]
            label = {LEFT:"LEFT", RIGHT:"RIGHT", KEEP:"CURRENT"}[behavior]
            if state["action"] == "T6":
                label = "RETURN"
            elif behavior == KEEP and (len(scene.route_lane_ids)>1 or
                                       state["selected_source"] == "registered_borrowing"):
                label = "ROUTE"
            yield state["target_lane_id"], label, 0., choice.road_center, behavior
        return
    lanes = {lane.id:lane for lane in scene.lanes}
    info = selection.diagnostics
    target = lanes.get(info["target_lane_id"])
    settings = config["pdm"]
    if info.get("reference_geometry") == "registered_borrowing":
        if (answer.target_lane_id == info["target_lane_id"]
                              and answer.pdm_parameters["lateral_offset_m"] == 0):
            yield info["target_lane_id"], "ROUTE", 0., selection.road_center, None
        return
    if target is None or answer.target_lane_id != target.id:
        return
    params = answer.pdm_parameters
    center = params["lateral_offset_m"]
    spacing = settings["sampling"]["reflection" if answer.source=="reflection" else "regular"][0]
    for offset in (center, round(center-spacing, 8), round(center+spacing, 8)):
        if abs(offset) <= offset_limit(scene, target)+1.e-8:
            yield target.id, params["centerline"], offset, selection.road_center, None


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


def transition_length(scene, config, distance, width):
    p = config["pdm"]
    scale = min(1., np.sqrt(abs(distance)/width))
    return max(p["transition_min_m"], p["transition_time_s"]*np.linalg.norm(scene.ego.velocity)*scale)


def build_path(scene, config, center_sample, offset, wheelbase, rear, limits_at, braking, transition=None, width=3.5):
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
    length = transition_length(scene,config,d-offset,width)
    if transition is not None:
        length = min(length, float(transition))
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
