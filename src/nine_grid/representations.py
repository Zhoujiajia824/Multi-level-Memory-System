"""可见真值到 BEV、面积占据及当前状态九宫格；不使用模型答案构造检索键。"""
from __future__ import annotations

import math
import colorsys
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from .paths import filesystem_path
from .lane_roles import (ASSIGNMENT_PROTOCOL, PARAMETERS as LANE_ROLE_PARAMETERS,
                         trace_lane, lane_owner, belongs_to_trace, forward_reachable,
                         borrow_navigation_source)
from shapely.geometry import Polygon, Point, LineString, box
from shapely.ops import unary_union

from .contracts import Actor, SceneSnapshot, Representations
from .grid_storage import save_grid
from .configuration import (grid_distance_config, grid_metric_signature,
                            grid_observation_config, grid_observation_signature,
                            occupancy_distance_config, bev_label_config)

# 有限对向借道及公开动物动态候选改变输入对象范围；DINO权重身份不变。
# 旧库原样保留，必须从原始数据重建表示才能与新范围混检。
FEATURE_VERSION = "bev-occ-grid-2.2"
GRID_REPRESENTATION_VERSION = "lane-eight-interaction-2.1"
OCC_REPRESENTATION_VERSION = "area-occupancy-evidence-2.0"
CHANNELS = ("crosswalk", "ego", "vehicle", "bicycle", "pedestrian", "static_obstacle")
# NAVSIM官方对象配色；保留本项目真实尺寸和行人圆形表示。
COLORS = {"ego": (222, 112, 97), "vehicle": (105, 156, 219), "bicycle": (227, 140, 71),
          "pedestrian": (176, 122, 161), "static_obstacle": (237, 201, 72)}
BACKGROUND_COLOR = (255, 255, 255)
ROAD_COLOR = (211, 211, 211)
CENTER_LINE_COLOR = (102, 102, 102)
CROSSWALK_COLOR = (176, 122, 161)
CROSSWALK_ALPHA = .3
BEV_LABEL_VERSION = "sparse-dynamic-labels-1.0"
SLOTS = (("left_front", "front", "right_front"), ("left_side", "ego", "right_side"),
         ("left_rear", "rear", "right_rear"))


def valid_dino_signature(value):
    """真实模型身份与显式测试身份分开命名，空身份不能作为检索证据。"""
    return isinstance(value,str) and bool(re.fullmatch(r"dinov2-base-sha256:[0-9a-f]{64}|test:[a-zA-Z0-9_.-]+",value))


def _canonical_dino_state(state):
    """统一DINOv2 Base的官方注意力参数名，保持所有张量原值不变。

    Transformers新版Dinov2Model将query/key/value和output.dense纯重命名为
    q_proj/k_proj/v_proj/o_proj。只规范这四组精确路径；其他参数不猜测。
    不能让重命名覆盖已有参数，即使两者内容相同也拒绝含糊的状态字典。
    """
    projections={'attention.query':'q_proj','attention.key':'k_proj',
                 'attention.value':'v_proj','output.dense':'o_proj'}
    result={}
    for name,value in state.items():
        if not isinstance(name,str) or not name:
            raise ValueError('DINO参数名必须为非空字符串')
        match=re.fullmatch(r'(encoder\.layer\.\d+\.attention\.)(attention\.(?:query|key|value)|output\.dense)\.(weight|bias)',name)
        target=(match[1]+projections[match[2]]+'.'+match[3]) if match else name
        if target in result:
            raise ValueError('DINO参数名规范化发生冲突：'+target)
        result[target]=value
    return result


def dino_state_signature(state,config):
    """规范官方参数命名后对完整配置、dtype、shape及每个权重字节哈希。"""
    # 来源路径与下载提交号不是前向运算定义；相同权重搬迁后须保持身份。
    metadata={'_name_or_path','name_or_path','_commit_hash','architectures','transformers_version'}
    semantic_config={key:value for key,value in config.items() if key not in metadata}
    digest=hashlib.sha256()
    digest.update(json.dumps(semantic_config,sort_keys=True,separators=(',',':'),default=str).encode('utf-8'))
    for name,value in sorted(_canonical_dino_state(state).items()):
        if hasattr(value,'detach'):
            import torch
            tensor=value.detach().cpu().contiguous()
            dtype=str(tensor.dtype).removeprefix('torch.')
            shape=list(tensor.shape)
            raw=tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        else:
            array=np.ascontiguousarray(value)
            dtype=str(array.dtype);shape=list(array.shape);raw=array.tobytes()
        header=json.dumps([name,dtype,shape],ensure_ascii=False,separators=(',',':')).encode('utf-8')
        digest.update(len(header).to_bytes(8,'little'));digest.update(header)
        digest.update(len(raw).to_bytes(8,'little'));digest.update(raw)
    return 'dinov2-base-sha256:'+digest.hexdigest()


def _shape(actor: Actor):
    if actor.kind == "pedestrian":
        return Point(actor.position).buffer(actor.radius or actor.width / 2, quad_segs=24)
    c, s = math.cos(actor.heading), math.sin(actor.heading)
    p = np.array([[actor.length/2, actor.width/2], [actor.length/2, -actor.width/2],
                  [-actor.length/2, -actor.width/2], [-actor.length/2, actor.width/2]])
    return Polygon(p @ np.array([[c, s], [-s, c]]) + actor.position)


def _local(points, ego):
    c, s = math.cos(ego.heading), math.sin(ego.heading)
    return (np.asarray(points, dtype=float) - ego.position) @ np.array([[c, -s], [s, c]])


def _pixel(points, ego):
    from .perception_scope import BEV_VIEWPORT
    p = _local(points, ego)
    scale = 1./BEV_VIEWPORT['meters_per_pixel']
    # 保持既有math三角函数及乘法顺序，无字DINO底图不因范围重构改变。
    return np.column_stack((BEV_VIEWPORT['ego_pixel'][0]-p[:,1]*scale,
                            BEV_VIEWPORT['ego_pixel'][1]-p[:,0]*scale))


def _reference_data(reference):
    points = np.asarray(reference, dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or not np.all(np.isfinite(points)) or len(points) < 2:
        raise ValueError("统一 Frenet 参考线至少需要两个点")
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    points = points[keep]
    if len(points)<2:
        raise ValueError('统一 Frenet 参考线必须包含非零长度路段')
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    yaw = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    mid = (arc[1:] + arc[:-1]) / 2
    kappa = np.gradient(yaw, mid) if len(yaw) > 1 else np.zeros(1)
    dkappa = np.gradient(kappa, mid) if len(yaw) > 1 else np.zeros(1)
    return points, delta, lengths, arc, yaw, mid, kappa, dkappa


def _project(points, data, anchor_s=None):
    """统一参考线投影；并列解以自车附近的连续弧长支路优先。"""
    ref, delta, lengths, arc, yaw, mid, kap, dkap = data
    values = []
    for point in np.atleast_2d(points):
        t = np.clip(np.sum((point - ref[:-1]) * delta, axis=1) / lengths**2, 0, 1)
        feet = ref[:-1] + t[:, None] * delta
        distances = np.linalg.norm(point - feet, axis=1)
        candidates = np.where(distances <= distances.min() + 1e-5)[0]
        j = candidates[np.argmin(np.abs(arc[candidates] + t[candidates]*lengths[candidates] - anchor_s))] if anchor_s is not None else candidates[0]
        tangent = delta[j] / lengths[j]
        normal = np.array([-tangent[1], tangent[0]])
        longitudinal = arc[j] + t[j] * lengths[j]
        values.append((longitudinal, np.dot(point - feet[j], normal), yaw[j],
                       np.interp(longitudinal, mid, kap), np.interp(longitudinal, mid, dkap)))
    return np.asarray(values)


def _frenet(actor, data, anchor_s=None):
    observed=getattr(actor,'kinematic_observation',None)
    acceleration_known=observed is None or observed.get('acceleration_known') is True
    if any(np.asarray(value).shape != (2,) or not np.all(np.isfinite(value))
           for value in (actor.position, actor.velocity)) or not np.isfinite(actor.heading):
        return None
    if acceleration_known and (np.asarray(actor.acceleration).shape!=(2,)
                               or not np.isfinite(actor.acceleration).all()):
        return None
    s, d, angle, k, kp = _project(actor.position, data, anchor_s)[0]
    t = np.array([math.cos(angle), math.sin(angle)])
    n = np.array([-t[1], t[0]])
    denominator = 1-k*d
    if abs(denominator) < .1:
        return None
    sd = float(np.dot(actor.velocity, t) / denominator)
    dd = float(np.dot(actor.velocity, n))
    # 真值世界加速度转换成 Frenet 坐标的二阶导数，包含曲率耦合项。
    acceleration=None
    if acceleration_known:
        sdd = float((np.dot(actor.acceleration, t) + kp*d*sd**2 + 2*k*sd*dd) / denominator)
        ddd = float(np.dot(actor.acceleration, n) - k*denominator*sd**2)
        acceleration=[sdd,ddd]
    yaw = float((actor.heading-angle+math.pi) % (2*math.pi)-math.pi)
    return {"position": [float(s), float(d)], "velocity": [sd, dd], "acceleration": acceleration,
            "heading": yaw, "reference_heading": float(angle)}


def _adjacent_road_evidence(scene, current, lanes, side, settings):
    """模型、检索与规划共用当前位置的同向邻道和边界权限证据。"""
    from .object_scope import adjacent_road_evidence
    return adjacent_road_evidence(scene, current, lanes, side,
                                  tolerance=settings['boundary_local_tolerance_m'])


def _visibility_geometry(scene):
    """保留相机可见域的孔洞和分离区域；新证据损坏时不退回旧的全覆盖多边形。"""
    try:
        if 'visibility_wkt' in scene.diagnostics:
            raw=scene.diagnostics['visibility_wkt']
            if not isinstance(raw,str):
                return None
            geometry=shapely.from_wkt(raw)
        else:
            raw=scene.diagnostics.get('visibility_polygon')
            if raw is None:
                return None
            geometry=Polygon(raw)
        if (geometry.geom_type not in ('Polygon','MultiPolygon') or geometry.is_empty
            or not geometry.is_valid or not np.all(np.isfinite(shapely.get_coordinates(geometry)))):
            return None
        return geometry
    except (ValueError,TypeError,shapely.errors.GEOSException):
        return None


def build_grid(scene: SceneSnapshot, reference=None, current_lane_id=None, reference_anchor_s=None,
               distance_config=None, observation_config=None, object_range=None, include_static=False):
    """每格只选当前可见对象；道路不适用、确认空与遮挡未知分别编码。"""
    observation_config = grid_observation_config(observation_config)
    front_m, rear_m = (70., 30.) if object_range is None else (float(object_range["front_m"]), float(object_range["rear_m"]))
    if not (math.isfinite(front_m) and math.isfinite(rear_m) and front_m > 0 and rear_m >= 0):
        raise ValueError("八向车道弧长范围无效")
    data = _reference_data(scene.route if reference is None else reference)
    anchor = scene.diagnostics.get("reference_anchor_s") if reference_anchor_s is None and reference is None else reference_anchor_s
    ego_f = _frenet(scene.ego, data, anchor)
    if ego_f is None:
        return {"version": FEATURE_VERSION, "representation_version": GRID_REPRESENTATION_VERSION,
                "valid": False, "reason": "自车 Frenet 投影奇异", "objects": []}
    ego_s = ego_f["position"][0]
    lane_by_id = {lane.id: lane for lane in scene.lanes}
    current = lane_by_id.get(current_lane_id or scene.ego.lane_id)
    borrowed_navigation=borrow_navigation_source(scene)
    if borrowed_navigation is not None:
        current=lane_by_id[borrowed_navigation['source_lane_id']]
    # 连续坐标参考可以暂存，但当前车道未被地图确认时不得把旧角色当成当前观测。
    if scene.ego.lane_id not in lane_by_id:
        current = None
    roads = {side: _adjacent_road_evidence(scene, current, lane_by_id, side, observation_config)
             for side in ("left", "right")}
    lane_ids = {"center": current.id if current else None, "left": current.left if current else None,
                "right": current.right if current else None}
    lane_shapes, traces, trace_data, trace_ego_interval = {}, {}, {}, {}
    for role, lane_id in lane_ids.items():
        if role != "center" and (not roads[role]["known"] or not roads[role]["crossable"]):
            lane_shapes[role] = None
            continue
        lane = lane_by_id.get(lane_id)
        if lane is None:
            lane_shapes[role] = None
            continue
        trace = trace_lane(scene, lane_id, back_m=rear_m, front_m=front_m, center_role=role == 'center',
                          travel_direction=roads[role].get('native_travel_direction',1) if role!='center' else 1)
        traces[role] = trace
        lane_shapes[role] = trace['shape'] if trace is not None else None
        if trace is not None:
            trace_data[role] = _reference_data(trace['points'])
            trace_ego_interval[role] = _project(np.asarray(_shape(scene.ego).exterior.coords),
                                                       trace_data[role], trace['ego_s'])[:, 0]
    lane_cache = {key: (lane, Polygon(lane.polygon), LineString(lane.center))
                  for key, lane in lane_by_id.items() if len(lane.polygon) >= 3 and len(lane.center) >= 2}
    ego_shape = _shape(scene.ego)
    ego_interval = _project(np.asarray(ego_shape.exterior.coords), data, ego_s)[:, 0]
    candidates = {name: [] for row in SLOTS for name in row if name != "ego"}
    object_data = {}
    invalid_state_ids = []
    ownership_diagnostics = []
    for actor in scene.actors:
        if not actor.visible or actor.kind not in (("vehicle", "bicycle", "pedestrian", "static_obstacle") if include_static else ("vehicle", "bicycle", "pedestrian")):
            continue
        # 先按当前几何判断范围、适用车道和最近角色；无关对象的未知运动不能污染整图。
        position = np.asarray(actor.position)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            invalid_state_ids.append(actor.id)
            continue
        projected = _project(position, data, ego_s)[0]
        ds = projected[0] - ego_s
        body = _shape(actor)
        interval = _project(np.asarray(body.exterior.coords), data, ego_s)[:, 0]
        overlaps = interval.max() >= ego_interval.min() and interval.min() <= ego_interval.max()
        owner_id = lane_owner(actor, lane_cache)
        roles = []
        for side, shape in lane_shapes.items():
            trace = traces.get(side)
            if not belongs_to_trace(actor, body, owner_id, trace, lane_cache,
                                    observation_config['body_lane_area_tolerance_m2']):
                continue
            local_data = trace_data[side]
            local_s = trace['ego_s']
            projection = _project(position, local_data, local_s)[0]
            # 有限地图参考之外不能把端点夹紧投影冒充范围内对象。
            arc, points = local_data[3], local_data[0]
            start_tangent = local_data[1][0]/local_data[2][0]
            end_tangent = local_data[1][-1]/local_data[2][-1]
            if ((projection[0] <= 1e-8 and np.dot(position-points[0], start_tangent) < -1e-5)
                or (projection[0] >= arc[-1]-1e-8 and np.dot(position-points[-1], end_tangent) > 1e-5)):
                continue
            local_ds = projection[0]-local_s
            if local_ds < -rear_m or local_ds > front_m:
                continue
            local_interval = _project(np.asarray(body.exterior.coords), local_data, local_s)[:, 0]
            ego_range = trace_ego_interval[side]
            local_overlap = local_interval.max() >= ego_range.min() and local_interval.min() <= ego_range.max()
            front = local_ds >= 0
            longitudinal_gap = max(0., float(local_interval.min()-ego_range.max()) if front
                                   else float(ego_range.min()-local_interval.max()))
            if side == "center":
                name = "front" if front else "rear"
            else:
                name = side + ("_side" if local_overlap else "_front" if front else "_rear")
            gap = body.distance(ego_shape) if name.endswith("side") else longitudinal_gap
            candidates[name].append((gap, abs(local_ds), actor.id))
            roles.append(name)
        if roles:
            ownership_diagnostics.append({'id': actor.id, 'owner_lane_id': owner_id, 'candidate_slots': roles})
        if roles:
            object_data[actor.id] = {"actor": actor, "position": [float(ds), float(projected[1]-ego_f["position"][1])],
                                     "longitudinal_overlap": bool(overlaps)}
    # 每格确定最近对象后才检查其运动；不能跳过未知近车而用更远的已知对象代替。
    nearest_ids = {min(values)[2] for values in candidates.values() if values}
    for actor_id in sorted(nearest_ids):
        geometry = object_data[actor_id]
        actor = geometry["actor"]
        f = _frenet(actor, data, ego_s)
        if f is None:
            invalid_state_ids.append(actor_id)
            object_data[actor_id] = None
            continue
        object_data[actor_id] = {"id": actor_id, "kind": actor.kind, "position": geometry["position"],
                                "velocity": (np.array(f["velocity"])-ego_f["velocity"]).tolist(),
                                "acceleration": f["acceleration"], "heading": f["heading"],
                                "length": actor.length, "width": actor.width, "slots": [],
                                "state_valid": True, "longitudinal_overlap": geometry["longitudinal_overlap"]}
    observed = _visibility_geometry(scene)
    known_geometry = None
    if observed is not None:
        known_geometry = unary_union([observed, ego_shape]+[_shape(a) for a in scene.actors if a.visible])
    lateral_widths = {}
    def slot_coverage(side, name):
        """空状态只依据可见几何与地图，不使用遮挡后的对象数量或状态。"""
        if known_geometry is None or lane_shapes[side] is None:
            return {"coverage": 0., "raw_coverage": 0., "unobserved_area_m2": None,
                    "observation_reason": "visibility_missing"}
        local_data = trace_data[side]
        local_s = traces[side]['ego_s']
        local_ego_interval = trace_ego_interval[side]
        if name == "front":
            start,end = local_s,local_s+front_m
        elif name == "rear":
            start,end = local_s-rear_m,local_s
        elif name.endswith("front"):
            start,end = local_ego_interval.max(),local_s+front_m
        elif name.endswith("rear"):
            start,end = local_s-rear_m,local_ego_interval.min()
        else:
            start,end = local_ego_interval.min(),local_ego_interval.max()
        ref,_,_,arc,_,_,_,_ = local_data
        if min(arc[-1], end) <= max(arc[0], start):
            return {"coverage": 0., "raw_coverage": 0., "unobserved_area_m2": None,
                    "observation_reason": "reference_region_missing"}
        start,end = max(arc[0],start),min(arc[-1],end)
        # 沿参考线已有顶点构造截面；不以额外稀疏固定采样漏掉弯道。
        ss = np.r_[start, arc[(arc>start)&(arc<end)], end]
        xy = np.column_stack([np.interp(ss,arc,ref[:,i]) for i in (0,1)])
        direction = np.gradient(xy,axis=0)
        direction /= np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-9)
        normal = np.column_stack((-direction[:,1],direction[:,0]))
        if side not in lateral_widths:
            boundaries = np.vstack([np.asarray(part.exterior.coords) for part in _iter_polygons(lane_shapes[side])])
            lateral_extent = float(np.max(np.abs(_project(boundaries,local_data,local_s)[:,1])))
            lateral_widths[side] = lateral_extent+lane_by_id[lane_ids[side]].width
        half_width = lateral_widths[side]
        band = Polygon(np.vstack((xy+normal*half_width,(xy-normal*half_width)[::-1]))).buffer(0)
        region = lane_shapes[side].intersection(band)
        area = region.area
        if area <= observation_config["geometry_area_epsilon_m2"]:
            return {"coverage": 0., "raw_coverage": 0., "unobserved_area_m2": None,
                    "observation_reason": "region_geometry_missing"}
        unknown_area = float(region.difference(known_geometry).area)
        known_area = max(0., area-unknown_area)
        return {"coverage": min(1., (known_area+observation_config["empty_unknown_area_tolerance_m2"])/area),
                "raw_coverage": known_area/area, "unobserved_area_m2": unknown_area,
                "region_area_m2": float(area), "known_area_m2": float(known_area),
                "observation_reason": "geometry_visibility"}
    matrices = {key: [[None for _ in range(3)] for _ in range(3)] for key in ("position", "velocity", "acceleration", "heading")}
    slots, selected = {}, {}
    for i, row in enumerate(SLOTS):
        for j, name in enumerate(row):
            if name == "ego":
                for key in matrices:
                    matrices[key][i][j] = [0., 0.] if key in ("position", "velocity") else ego_f[key]
                slots[name] = {"state": "occupied", "id": scene.ego.id, "kind": scene.ego.kind,
                               "applicable": True, "clear": True, "state_valid": True,
                               "coverage": 1., "raw_coverage": 1., "unobserved_area_m2": 0.}
                continue
            side = "left" if name.startswith("left") else "right" if name.startswith("right") else "center"
            road = roads.get(side)
            shared = {"id": None, "kind": None, "state_valid": False, "coverage": 0.,
                      "raw_coverage": 0., "unobserved_area_m2": None}
            if road is not None and not road["known"]:
                slots[name] = dict(shared, state="unknown", applicable=None, clear=False, reason=road["reason"])
            elif road is not None and not road["crossable"]:
                slots[name] = dict(shared, state="not_applicable", applicable=False, clear=True,
                                   reason="no_adjacent_lane" if not road["exists"] else "noncrossable_boundary")
            elif lane_shapes[side] is None:
                slots[name] = dict(shared, state="unknown", applicable=True, clear=False, reason="lane_geometry_missing")
            elif candidates[name]:
                gap, _, actor_id = min(candidates[name])
                if object_data[actor_id] is None:
                    slots[name] = dict(shared, **slot_coverage(side,name), state="unknown", applicable=True,
                                       clear=False, reason="selected_object_motion_unknown", selected_candidate_id=actor_id)
                    continue
                slots[name] = dict(slot_coverage(side,name), state="occupied", id=actor_id,
                                   kind=object_data[actor_id]["kind"], clearance=float(gap),
                                   applicable=True, clear=True, state_valid=True)
                selected.setdefault(actor_id, dict(object_data[actor_id], slots=[]))["slots"].append(name)
                for key in matrices:
                    matrices[key][i][j] = object_data[actor_id][key]
            else:
                evidence = slot_coverage(side,name)
                clear = evidence["coverage"] >= observation_config["empty_min_coverage"]
                slots[name] = dict(shared, **evidence, state="empty" if clear else "unknown",
                                   applicable=True, clear=bool(clear), reason="observed_empty" if clear else evidence["observation_reason"])
    distance_config=grid_distance_config(distance_config)
    unknown_acceleration_ids=sorted([identity for identity,row in selected.items() if row['acceleration'] is None]
                                    +([scene.ego.id] if ego_f['acceleration'] is None else []))
    grid={"version": FEATURE_VERSION, "representation_version": GRID_REPRESENTATION_VERSION,
            "valid": not invalid_state_ids and not unknown_acceleration_ids,
            "reason": ("可见对象状态无效" if invalid_state_ids else
                       "acceleration_unknown" if unknown_acceleration_ids else ""),
            "invalid_state_ids": sorted(invalid_state_ids), "coordinates": "common_route_frenet", "slots": slots, "roads": roads,
            "distance_config":distance_config,"metric_signature":grid_metric_signature(distance_config),
            "observation_config": observation_config,
            "observation_signature": grid_observation_signature(observation_config),
            "role_range_m": {"front_m": front_m, "rear_m": rear_m},
            "assignment_protocol": ASSIGNMENT_PROTOCOL, "assignment_parameters": dict(LANE_ROLE_PARAMETERS),
            "lane_roles": {key: {'lane_ids': value['lane_ids'], 'decisions': value['decisions'],
                'native_travel_direction':value['native_travel_direction']}
                           for key, value in traces.items() if value is not None},
            "finite_opposing_borrow_navigation_chart":borrowed_navigation,
            "object_lane_assignment": sorted(ownership_diagnostics, key=lambda row: row['id']),
            "matrices": matrices, "objects": [selected[key] for key in sorted(selected)],
            "ego": dict(ego_f, id=scene.ego.id, world_position=np.asarray(scene.ego.position).tolist(),
                        world_velocity=np.asarray(scene.ego.velocity).tolist(),
                        world_acceleration=(None if ego_f['acceleration'] is None else np.asarray(scene.ego.acceleration).tolist()),
                        world_heading=scene.ego.heading, length=scene.ego.length, width=scene.ego.width)}
    if unknown_acceleration_ids:grid['unknown_acceleration_ids']=unknown_acceleration_ids
    return grid


class NineGridBuilder:
    """10 Hz 维护统一参考及车道迟滞；1 Hz 检索只读取已经确认的九宫格。"""
    def __init__(self, config=None):
        settings = (config or {}).get("coordinates",{})
        self.distance_config=grid_distance_config((config or {}).get("grid_distance"))
        self.observation_config=grid_observation_config((config or {}).get("grid_observation"))
        self.occupancy_config=occupancy_distance_config((config or {}).get("occupancy_distance"))
        self.hold = float(settings.get("lane_switch_hold_s",.3))
        self.fraction = float(settings.get("lane_switch_overlap_fraction",.5))
        self.back = float(settings.get("reference_back_m",60))
        self.front = float(settings.get("reference_front_m",150))
        self.lane_id = None
        self.candidate = None
        self.candidate_since = None
        self.reference = None
        self.anchor = None
        self.reference_version = 0
        self.advanced_frame = None
        self.cached_frame = None
        self.cached_grid = None
        self.last_time = None
        self.navigation_revision = None

    def _reference(self,scene,lane_id):
        # 坐标参考与角色走廊使用同一套公开后继/导航判定，避免二次选岔路。
        trace = trace_lane(scene, lane_id, back_m=self.back, front_m=self.front)
        return np.asarray(scene.route).copy() if trace is None else trace['points'].copy()

    def update(self,scene: SceneSnapshot,build=True):
        """每帧推进参考；只有需要检索表示时才生成实体矩阵。"""
        if self.advanced_frame != scene.frame_id:
            self._advance(scene)
        if not build:
            return None
        if self.cached_frame == scene.frame_id:
            return self.cached_grid
        grid = build_grid(scene,self.reference,self.lane_id,self.anchor,self.distance_config,self.observation_config)
        grid["reference"] = {"lane_id":self.lane_id,"observed_lane_id":scene.ego.lane_id,"revision":self.reference_version,
                             "ego_arc_m":float(self.anchor),"pending_lane_id":self.candidate,
                             "pending_since_s":self.candidate_since}
        self.cached_frame,self.cached_grid = scene.frame_id,grid
        return grid

    def _advance(self,scene: SceneSnapshot):
        if self.last_time is not None and scene.time < self.last_time:
            raise ValueError("九宫格构建器不可跨轮复用，必须重置状态")
        lanes = {lane.id:lane for lane in scene.lanes}
        observed = scene.ego.lane_id
        borrowed_navigation=borrow_navigation_source(scene)
        if borrowed_navigation is not None:
            observed=borrowed_navigation['source_lane_id']
        switch = self.lane_id is None
        if switch:
            self.lane_id = observed
        elif observed != self.lane_id and observed in lanes:
            old = lanes.get(self.lane_id)
            # 纵向驶入公开合法后继不属于换道；横向换道必须持续满足面积及中心条件。
            if old is None or (observed not in (old.left,old.right)
                               and forward_reachable(lanes, old.id, observed)
                               and Polygon(lanes[observed].polygon).covers(Point(scene.ego.position))):
                self.lane_id = observed
                switch = True
            elif observed in (old.left,old.right):
                body = _shape(scene.ego)
                target = Polygon(lanes[observed].polygon)
                eligible = target.covers(Point(scene.ego.position)) and body.intersection(target).area/body.area > self.fraction
                if eligible:
                    if self.candidate != observed:
                        self.candidate,self.candidate_since = observed,scene.time
                    elif scene.time-self.candidate_since >= self.hold-1e-8:
                        self.lane_id = observed
                        switch = True
                else:
                    self.candidate,self.candidate_since = None,None
            else:
                # 地图重定位/断链时只重确认本帧实际覆盖的新车道；不继续输出旧前车。
                if (Polygon(lanes[observed].polygon).covers(Point(scene.ego.position))
                    and not Polygon(old.polygon).covers(Point(scene.ego.position))):
                    self.lane_id = observed
                    switch = True
                self.candidate,self.candidate_since = None,None
        else:
            self.candidate,self.candidate_since = None,None
        navigation_revision = scene.diagnostics.get("reference_revision")
        navigation_changed = navigation_revision is not None and navigation_revision != self.navigation_revision
        if switch or self.reference is None or navigation_changed:
            self.reference = self._reference(scene,self.lane_id)
            self.anchor = None
            self.reference_version += 1
            self.candidate,self.candidate_since = None,None
        self.navigation_revision = navigation_revision
        data = _reference_data(self.reference)
        self.anchor = _project(scene.ego.position,data,self.anchor)[0,0]
        self.advanced_frame,self.last_time = scene.frame_id,scene.time
        self.cached_frame,self.cached_grid = None,None


def _iter_polygons(geometry):
    if geometry.is_empty:
        return []
    return [geometry] if geometry.geom_type == "Polygon" else [g for g in geometry.geoms if g.geom_type == "Polygon"]


def _crosswalks(scene):
    return [Polygon(p) for p in scene.rules.get("crosswalks", []) if len(p) >= 3]


@lru_cache(maxsize=1)
def _occupancy_cells():
    rows,cols = np.meshgrid(np.arange(200),np.arange(100),indexing="ij")
    return shapely.box(70-(rows+1)*.5,25-(cols+1)*.5,70-rows*.5,25-cols*.5)


def _paint_shape(draw, shape, ego, fill, outline=None, holes_fill=None):
    for part in _iter_polygons(shape):
        draw.polygon([tuple(p) for p in _pixel(np.asarray(part.exterior.coords), ego)], fill=fill, outline=outline)
        if holes_fill is not None:
            for ring in part.interiors:
                draw.polygon([tuple(p) for p in _pixel(np.asarray(ring.coords),ego)],fill=holes_fill)


def _drawing_center(lane):
    # 边线可能已在合法连接口裁开，不能按片段下标求平均生成虚假中心线。
    return np.asarray(lane.center)


class _AntialiasedDraw:
    """以固定逻辑像素绘图，内部超采样，避免改变几何比例和最终画布大小。"""
    def __init__(self,image,scale):
        self.draw=ImageDraw.Draw(image)
        self.scale=scale
        self.font=ImageFont.load_default(size=11*scale)

    def _coordinates(self,points):
        values=np.asarray(points,dtype=float)*self.scale
        return tuple(values.tolist()) if values.ndim==1 else [tuple(point) for point in values]

    def line(self,points,fill,width=1):
        self.draw.line(self._coordinates(points),fill=fill,width=max(1,round(width*self.scale)),joint='curve')

    def polygon(self,points,fill,outline=None):
        self.draw.polygon(self._coordinates(points),fill=fill,outline=outline,width=self.scale)

    def ellipse(self,bounds,fill):
        self.draw.ellipse(self._coordinates(bounds),fill=fill)

    def rectangle(self,bounds,fill):
        self.draw.rectangle(self._coordinates(bounds),fill=fill)

    def textlength(self,text):
        return self.draw.textlength(text,font=self.font)/self.scale

    def text(self,position,text,fill):
        self.draw.text(self._coordinates(position),text,fill=fill,font=self.font)


def _draw_dashed(draw,points,fill,width=2,dash=6,gap=5):
    """虚线按像素弧长连续绘制，避免每段采样点重新开始虚线。"""
    total = 0.
    for first,second in zip(points[:-1],points[1:]):
        direction = second-first
        length = float(np.linalg.norm(direction))
        if length<1e-8:
            continue
        lower,upper = 0.,1.
        for axis,maximum in ((0,500),(1,1000)):
            if abs(direction[axis])<1e-10:
                if not -2<=first[axis]<=maximum+2:
                    upper=-1.
                    break
            else:
                limits=sorted(((-2-first[axis])/direction[axis],(maximum+2-first[axis])/direction[axis]))
                lower=max(lower,limits[0]);upper=min(upper,limits[1])
        position=max(0.,lower)*length
        end=min(1.,upper)*length
        phase=total+position
        while position < end-1e-8:
            cycle = phase%(dash+gap)
            if abs(cycle-dash)<1e-8:
                cycle=float(dash)
            elif abs(cycle-(dash+gap))<1e-8:
                cycle=0.
            step = min(end-position,(dash-cycle) if cycle<dash else (dash+gap-cycle))
            if cycle<dash:
                draw.line([tuple(first+direction*(position/length)),tuple(first+direction*((position+step)/length))],fill=fill,width=width)
            phase += step
            position += step
        total+=length


def _trajectory_color(color,speed):
    """固定0—120km/h速度标尺；类别色相不变，提高饱和度，不混白或压暗。"""
    ratio=float(np.clip(float(speed)*3.6/120,0.,1.))**.65
    hue=colorsys.rgb_to_hsv(*(value/255 for value in color))[0]
    rgb=colorsys.hsv_to_rgb(hue,.65+.35*ratio,1.)
    return tuple(round(value*255) for value in rgb)


def _observed_segments(samples):
    """2Hz真实历史缺失处断开，不能把遮挡前后位置画成已知连续轨迹。"""
    for first,second in zip(samples[:-1],samples[1:]):
        gap=float(second.get('time',math.nan))-float(first.get('time',math.nan))
        if 0.<gap<=.5+1e-6:yield first,second


def _draw_trajectory(draw,samples,ego,color):
    """在真实2Hz观测之间线性插值速度着色，不按时间伪造加减速。"""
    if len(samples)<2:return
    segments=list(_observed_segments(samples))
    for pair in segments:draw.line(_pixel([item['position'] for item in pair],ego),fill=BACKGROUND_COLOR,width=5)
    for pair in segments:
        first,second=_pixel([item['position'] for item in pair],ego)
        speeds=[float(item.get('speed',np.linalg.norm(item.get('velocity',[0.,0.])))) for item in pair]
        count=max(1,int(math.ceil(np.linalg.norm(second-first)/3)))
        for part in range(count):
            lower,upper=part/count,(part+1)/count
            speed=speeds[0]+(speeds[1]-speeds[0])*(lower+upper)/2
            draw.line([first+(second-first)*lower,first+(second-first)*upper],
                      fill=_trajectory_color(color,speed),width=3.5)


def _bev_label_actors(scene):
    """仅选择裁剪内最近的动态实体作显示标签，不改变任何感知或规划集合。

    机动车和弱势交通参与者分别保留名额，按真实车体净距选择；ID仅用于同分排序。
    """
    options=bev_label_config(scene.diagnostics.get('bev_label_options'))
    ego_shape=_shape(scene.ego)
    candidates=[]
    for actor in scene.actors:
        if not actor.visible or actor.id==scene.ego.id or actor.kind not in ('vehicle','bicycle','pedestrian'):
            continue
        point=_pixel([actor.position],scene.ego)[0]
        if np.all(np.isfinite(point)) and 0<=point[0]<500 and 0<=point[1]<1000:
            candidates.append(actor)
    def order(actor):
        return (float(ego_shape.distance(_shape(actor))),str(actor.id))
    vehicles=sorted((a for a in candidates if a.kind=='vehicle'),key=order)[:options['max_vehicle_labels']]
    vulnerable=sorted((a for a in candidates if a.kind in ('bicycle','pedestrian')),key=order)[:options['max_vulnerable_labels']]
    chosen=sorted(vehicles+vulnerable,key=order)[:options['max_dynamic_labels']]
    return [scene.ego]+chosen


def _draw_actor_labels(draw,scene,actors,reserved):
    """实体全部绘完再标注；文字框与任一可见车体/行人以及已有标签均不相交。"""
    bodies=[Polygon(_pixel(np.asarray(_shape(actor).exterior.coords),scene.ego)) for actor in actors]
    tree=shapely.STRtree(bodies)
    # 留出原有米制坐标刻度区域，不用大面积白底文字覆盖道路实体。
    boxes=list(reserved)+[box(0,0,54,1000),box(0,970,500,1000)]
    placed=[]
    for actor in _bev_label_actors(scene):
        shape=Polygon(_pixel(np.asarray(_shape(actor).exterior.coords),scene.ego))
        minimum_x,minimum_y,maximum_x,maximum_y=shape.bounds
        center=_pixel([actor.position],scene.ego)[0]
        label=str(actor.id)
        width=max(20,math.ceil(draw.textlength(label))+6)
        if width>180:
            # 原ID过长时不截成会误指实体的别名，直接省略该显示标签。
            continue
        candidates=((maximum_x+4,center[1]-7),(minimum_x-width-4,center[1]-7),
                    (center[0]-width/2,minimum_y-18),(center[0]-width/2,maximum_y+4),
                    (maximum_x+4,minimum_y-18),(minimum_x-width-4,minimum_y-18),
                    (maximum_x+4,maximum_y+4),(minimum_x-width-4,maximum_y+4))
        for x,y in candidates:
            if not (0<=x and x+width<=500 and 0<=y and y+14<=1000):
                continue
            rectangle=box(x,y,x+width,y+14)
            if len(tree.query(rectangle.buffer(2),predicate='intersects')) or any(rectangle.intersects(other) for other in boxes):
                continue
            boxes.append(rectangle)
            draw.rectangle((x,y,x+width,y+14),fill=(255,255,255))
            draw.text((x+2,y),label,fill=(20,20,20))
            placed.append({'id':label,'bounds':(x,y,x+width,y+14)})
            break
    return placed


def render_bev(scene, labels=True):
    """固定尺寸画布；标签层仅用于 VLM，DINO 使用同一底图的无字版本。"""
    scale=4
    image = Image.new("RGB", (500*scale, 1000*scale), BACKGROUND_COLOR)
    draw = _AntialiasedDraw(image,scale)
    reserved_labels=[]
    # 显示实际道路地表，规划 on_lane 的端部容差不应绘成突出或虚构的路口。
    surface=scene.assets.get('bev_drivable',scene.drivable)
    if surface is not None:
        _paint_shape(draw,surface,scene.ego,ROAD_COLOR,holes_fill=BACKGROUND_COLOR)
    crosswalks=_crosswalks(scene)
    if crosswalks:
        # NAVSIM人行横道为30%紫色覆盖；先合并再透明合成，交叠不重复加深。
        mask=Image.new('L',image.size,0)
        _paint_shape(_AntialiasedDraw(mask,scale),unary_union(crosswalks),scene.ego,
                     round(255*CROSSWALK_ALPHA),holes_fill=0)
        image.paste(CROSSWALK_COLOR,(0,0),mask)
    for lane in scene.lanes:
        # polygon 仅表示地表，闭环描边会把车道连接段的端面错误画成路障线。
        center = np.asarray(scene.assets.get("physical_lane_centers",{}).get(lane.id,_drawing_center(lane)))
        if len(center) >= 2:
            points = [tuple(p) for p in _pixel(center, scene.ego)]
            _draw_dashed(draw,np.asarray(points),CENTER_LINE_COLOR,width=.65,dash=3,gap=4)
        # 边界与分割线仅保留在地图数据中供规则、风险场和规划使用，不绘入BEV。
        # 连接段使用地图本身的中心线，不按 successor ID 在端点间虚构直线。
    if labels and isinstance(scene.diagnostics.get('goal_reference'),dict):
        # 只进入模型阅读层；无字DINO图及九宫格/占据检索键保持原样。
        from .geometry import sample_polyline, polyline_lengths
        frozen=scene.diagnostics['goal_reference']
        reference=np.asarray(frozen['points'],float);anchor=float(frozen['s_ego_m'])
        stop=min(polyline_lengths(reference)[-1],anchor+70.)
        arc=np.arange(max(0.,anchor-5.),stop+.001,.5)
        if len(arc)>1:
            _draw_dashed(draw,_pixel(sample_polyline(reference,arc),scene.ego),
                         (25,110,75),width=1.,dash=7,gap=4)
        for distance in range(0,71,20):
            if anchor+distance>stop:continue
            point=_pixel([sample_polyline(reference,anchor+distance)],scene.ego)[0]
            if 10<point[0]<440 and 15<point[1]<970:
                draw.ellipse((point[0]-1.5,point[1]-1.5,point[0]+1.5,point[1]+1.5),fill=(25,110,75))
                text=f"s+{distance}m"
                draw.text((point[0]+4,point[1]-11),text,fill=(25,110,75))
                reserved_labels.append(box(point[0]+4,point[1]-11,point[0]+8+draw.textlength(text),point[1]+3))
    # 已离开可见集合的对象只绘制真实旧观测，不外推车体、方向或位置。
    for actor_id, history in scene.diagnostics.get("historical_only_objects", {}).items():
        if actor_id == scene.ego.id or any(actor.id == actor_id and actor.visible for actor in scene.actors):
            continue
        observed = sorted((h for h in history if "position" in h and
                           scene.time-3-1e-6 <= float(h.get("time", -math.inf)) <= scene.time),
                          key=lambda h: h["time"])
        sampled = []
        for observation in observed:
            if not sampled or observation["time"]-sampled[-1]["time"] >= .5-1e-6:
                sampled.append(observation)
        # 最后一次真实观测必须保留，以便明确旧信息停止的时刻。
        if observed and (not sampled or sampled[-1] is not observed[-1]):
            sampled.append(observed[-1])
        for pair in _observed_segments(sampled):
            _draw_dashed(draw,_pixel([h['position'] for h in pair],scene.ego),
                         (130,130,130),width=2,dash=6,gap=5)
        for sample in sampled:
            point = _pixel([sample['position']],scene.ego)[0]
            draw.ellipse((point[0]-1,point[1]-1,point[0]+1,point[1]+1),fill=(130,130,130))
    actors = [a for a in scene.actors if a.visible] + [scene.ego]
    # 所有历史先画，车体后画，避免另一对象的轨迹衬线擦掉当前可见车体。
    for actor in actors:
        kind = "ego" if actor.id == scene.ego.id else actor.kind
        color = COLORS.get(kind, (80, 80, 80))
        history = [h for h in actor.history if scene.time-3-1e-6 <= float(h.get("time", scene.time)) <= scene.time and "position" in h]
        history = sorted(history, key=lambda h: h.get("time", 0))
        # 按时间抽样，不能通过固定数组下标把非均匀观测当作 2 Hz。
        sampled = []
        for h in history:
            if not sampled or float(h.get("time", 0))-float(sampled[-1].get("time", 0)) >= .5-1e-6:
                sampled.append(h)
        _draw_trajectory(draw,sampled,scene.ego,color)
    for actor in actors:
        kind = "ego" if actor.id == scene.ego.id else actor.kind
        color = COLORS.get(kind, (80, 80, 80))
        shape = _shape(actor)
        _paint_shape(draw, shape, scene.ego, color, (40, 40, 40))
        # 仅车辆（含自行车）、行人和自车显示朝向；静态障碍物保留真实形状。
        if kind not in ('ego','vehicle','bicycle','pedestrian'):
            continue
        # 箭头从车体前沿延伸一个车宽；行人使用运动朝向而非伪造意图。
        direction = math.atan2(actor.velocity[1],actor.velocity[0]) if np.linalg.norm(actor.velocity)>.1 else actor.heading
        start = actor.position + np.array([math.cos(direction), math.sin(direction)])*actor.length/2
        tip = start + np.array([math.cos(direction), math.sin(direction)])*actor.width
        p0, p1 = _pixel([start, tip], scene.ego)
        draw.line([tuple(p0), tuple(p1)], fill=color, width=2)
        vector = p1-p0
        norm = np.linalg.norm(vector)
        if norm > 1:
            normal = np.array([-vector[1], vector[0]]) / norm
            base = p1-vector/norm*min(5., norm/2)
            draw.polygon([tuple(p1), tuple(base+normal*3), tuple(base-normal*3)], fill=color)
    if labels:
        _draw_actor_labels(draw,scene,actors,reserved_labels)
        for x in range(-30, 71, 10):
            y = 700-x*10
            if 0 < y < 1000:
                draw.line((0,y,7,y), fill=(45,45,45))
                draw.text((8,y-6), f"x={x}m", fill=(35,35,35))
        for y in range(-20, 21, 10):
            x = 250-y*10
            draw.line((x,992,x,999), fill=(45,45,45))
            draw.text((max(0,x-15),975), f"{y}m", fill=(35,35,35))
    return image.resize((500,1000),Image.Resampling.LANCZOS)


def render_goal_overlay(scene,plan, *, stages=()):
    """独立回放图：不回写原模型输入，也不参与图像检索特征。"""
    image=render_bev(scene,labels=True)
    draw=ImageDraw.Draw(image)
    def trajectory(candidate, color, width):
        if candidate is None or len(candidate.states) < 2:
            return
        xy = np.asarray(candidate.states)[:, :2]
        if np.isfinite(xy).all():
            draw.line([tuple(point) for point in _pixel(xy, scene.ego)], fill=color, width=width)

    for index, stage in enumerate(stages):
        for candidate in stage.candidates:
            if candidate.diagnostics.get("source") == "base_pdm":
                if index == 0:
                    trajectory(candidate, (175, 181, 190), 1)
            else:
                trajectory(candidate, (204, 165, 230) if index else (123, 195, 242), 1)
    for index, stage in enumerate(stages):
        trajectory(stage.winner, (110, 42, 175) if index else (22, 82, 205), 2)
        trajectory(stage.optimized, (162, 65, 204) if index else (246, 129, 28), 2)
    trajectory(plan, (0, 154, 75) if stages else (0, 150, 220), 4 if stages else 2)
    state=plan.diagnostics.get('goal_state',{})
    goal=state.get('active_goal')
    if goal is None and state.get('events'):
        goal=state['events'][-1]
    if goal is not None:
        point=_pixel([goal['world_goal']],scene.ego)[0]
        color=((240,180,0) if stages else (0,130,60)) if goal['status']=='active' else (120,120,120)
        if 0<=point[0]<500 and 0<=point[1]<1000:
            x,y=point;draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
            draw.line((x-7,y,x+7,y),fill=color,width=1)
            draw.line((x,y-7,x,y+7),fill=color,width=1)
        draw.text((10,10),f"goal {goal['status']} ds={goal['local_goal']['delta_s_m']:.1f} d={goal['local_goal']['d_m']:.1f}",fill=color)
    return image


def _occupancy_coverage(cells,geometry):
    """完整覆盖/不相交格直接判定，仅边界格执行同一定义的精确面积求交。"""
    shapely.prepare(geometry)
    covered=shapely.covers(geometry,cells)
    partial=~covered & shapely.intersects(geometry,cells)
    values=covered.astype(float)
    values[partial]=shapely.area(shapely.intersection(cells[partial],geometry))/.25
    return values


def build_occupancy(scene):
    """几何相交面积占据，先并集再栅格化，避免同类对象相交造成大于一。"""
    shapes = {key: [] for key in CHANNELS}
    shapes["crosswalk"] = _crosswalks(scene)
    shapes["ego"] = [_shape(scene.ego)]
    for actor in scene.actors:
        if actor.visible and actor.kind in shapes:
            shapes[actor.kind].append(_shape(actor))
    def to_local_polygon(shape):
        return Polygon(_local(np.asarray(shape.exterior.coords), scene.ego),
                       [_local(np.asarray(r.coords), scene.ego) for r in shape.interiors])
    raw = np.zeros((6,200,100), dtype=np.float32)
    for channel, name in enumerate(CHANNELS):
        parts = [to_local_polygon(p) for shape in shapes[name] for p in _iter_polygons(shape)]
        if not parts:
            continue
        union = unary_union(parts).intersection(box(-30,-25,70,25))
        for part in _iter_polygons(union):
            xmin,ymin,xmax,ymax = part.bounds
            row0,row1 = max(0,int(math.floor((70-xmax)/.5))), min(200,int(math.ceil((70-xmin)/.5)))
            col0,col1 = max(0,int(math.floor((25-ymax)/.5))), min(100,int(math.ceil((25-ymin)/.5)))
            cells = _occupancy_cells()[row0:row1,col0:col1]
            raw[channel,row0:row1,col0:col1] += _occupancy_coverage(cells,part)
    raw = np.clip(raw,0,1)
    # 缺少可见几何不是全局可见证据；地图横道也须由平台明确确认可用。
    known = np.zeros_like(raw,dtype=np.float32)
    known[1] = 1
    visible_shape = _visibility_geometry(scene)
    if visible_shape is not None:
        # 完整状态授权意味着部分可见对象的完整实体占据已知。
        visible_shape = unary_union([visible_shape, _shape(scene.ego)] + [_shape(a) for a in scene.actors if a.visible])
        local_visible = unary_union([to_local_polygon(p) for p in _iter_polygons(visible_shape)])
        dynamic_known = _occupancy_coverage(_occupancy_cells(),local_visible).astype(np.float32)
        known[2:] = dynamic_known
    if scene.rules.get("map_available",{}).get("crosswalk") is True:
        known[0] = 1
    available = scene.diagnostics.get("occupancy_channels_available", {})
    for i,name in enumerate(CHANNELS):
        if available.get(name, True) is False:
            known[i] = 0
    # 检索分辨率 2m，已知比例保留为权重，不能把遮挡填成空车道。
    pooled = raw.reshape(6,50,4,25,4).mean(axis=(2,4))
    pooled_known = known.reshape(6,50,4,25,4).mean(axis=(2,4))
    return raw, known, pooled, pooled_known


class DINOExtractor:
    """真实 DINOv2 Base CLS；首次使用加载，显式拉伸到同纵横比 252×504。"""
    def __init__(self, model_name="facebook/dinov2-base", device=None, local_files_only=False):
        # 显式启用特征提取时先载入张量运行库，避免 Windows 图像 codec 抢先载入同名 DLL。
        # 权重仍在第一次 extract 时才读取；关闭记忆功能不创建本实例。
        import torch
        self.model_name = str(model_name)
        self.device = device
        self.local_files_only = local_files_only
        self._model = None
        self.signature = None

    @staticmethod
    def preprocess(image_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize((252,504),Image.Resampling.BICUBIC)
        array = np.asarray(image,dtype=np.float32)/255
        array = (array-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
        return array.transpose(2,0,1).copy()

    def __call__(self, image_path):
        import torch
        if self._model is None:
            from transformers import AutoModel
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = AutoModel.from_pretrained(self.model_name, local_files_only=self.local_files_only).to(self.device).eval()
            if model.config.hidden_size != 768 or model.config.model_type != "dinov2":
                raise ValueError("检索特征版本要求 DINOv2 Base 的 768 维 CLS")
            # 一次加载只计算一次身份；后续帧直接复用，不再次遍历权重。
            self.signature=dino_state_signature(model.state_dict(),model.config.to_dict())
            self._model=model
        tensor = torch.from_numpy(self.preprocess(image_path)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            result = self._model(pixel_values=tensor).last_hidden_state[:,0,:]
            result = torch.nn.functional.normalize(result,dim=-1)
        return result[0].cpu().numpy().astype(np.float32)

    extract = __call__


def build_representations(scene: SceneSnapshot, output_dir, extractor=None, grid_builder=None) -> Representations:
    root = filesystem_path(output_dir)
    root.mkdir(parents=True,exist_ok=True)
    # 文件名不直接使用外部 ID，避免斜杠和 Windows 保留字符。
    name = hashlib.sha256(scene.frame_id.encode("utf-8")).hexdigest()[:20]
    bev_path = root/f"{name}_bev.png"
    feature_path = root/f"{name}_feature.png"
    render_bev(scene,labels=False).save(feature_path)
    render_bev(scene,labels=True).save(bev_path)
    raw, raw_known, occ, known = build_occupancy(scene)
    np.savez_compressed(root/f"{name}_occupancy.npz",raw=raw,raw_known=raw_known,occ=occ,known=known)
    feature = np.asarray(extractor(feature_path),dtype=np.float32) if extractor is not None else None
    signature=getattr(extractor,'signature',None) if extractor is not None else None
    if feature is not None and not valid_dino_signature(signature):
        raise ValueError('图像特征提取器没有有效权重身份；测试替身也必须显式使用 test: 身份')
    grid = grid_builder.update(scene) if grid_builder is not None else build_grid(scene)
    grid_path = root/f"{name}_grid.npz"
    save_grid(grid_path, grid)
    return Representations(scene.frame_id,scene.time,str(bev_path.resolve()),str(feature_path.resolve()),occ,known,
                           grid,feature,
                           dino_signature=signature,
                           grid_path=str(grid_path.resolve()),
                           occupancy_config=(grid_builder.occupancy_config if grid_builder is not None else occupancy_distance_config()))
