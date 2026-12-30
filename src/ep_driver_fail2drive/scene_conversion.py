"""Convert frozen public CARLA values to the unchanged paper planner schema.

No simulator API, control write, trajectory override or hidden actor future is
used here.  CARLA's left-handed world is reflected once, at this boundary.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box as axis_box
from shapely.ops import unary_union

from nine_grid.contracts import Actor, Lane, SceneSnapshot, KINEMATIC_OBSERVATION_PROTOCOL
from nine_grid.geometry import polyline_lengths, sample_polyline
from nine_grid.perception_scope import select_perception_objects
from nine_grid.lane_roles import shared_boundary_permission

from .contracts import ContractError, FrameStamp, VehicleGeometry, finite, positive
from .execution_feedback import (CenterMotionInterval, ExecutionFeedback,
    ProjectedExecutionFeedback, PlanarStopExecutionFeedback, PlanarStopMotion, PlanarStopPose, METHOD, PROJECTED_METHOD)
from .observation import OBSERVATION_VERSION
from .actor_grounding import validate_actor_height
from .route_tracking import RouteTracker
from . import temporary_pass
from .spatial import rigid_matrix, transform_point, vector3

SCENE_VERSION = "fail2drive-scene-observation-2.0"
KINDS = ("vehicle", "bicycle", "pedestrian", "static_obstacle")


def _stamp(value):
    if isinstance(value, FrameStamp):
        return value
    if not isinstance(value, Mapping):
        raise ContractError("scene source must be a FrameStamp mapping")
    try:
        return FrameStamp(**value)
    except (TypeError, KeyError) as exc:
        raise ContractError("scene source fields are missing or malformed") from exc


def _points(value, name, minimum=2):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ContractError(name+" must contain finite CARLA XYZ points") from exc
    if (result.ndim != 2 or result.shape[1] != 3 or len(result) < minimum
            or not np.isfinite(result).all()):
        raise ContractError(name+" must contain finite CARLA XYZ points")
    return result[:, :2]*np.array([1., -1.])


def _key(value, name, nullable=False):
    if nullable and value is None:
        return None
    if not isinstance(value, (str, int)) or isinstance(value, bool) or not str(value).strip():
        raise ContractError(name+" requires an identity")
    return str(value)


def _feedback(value, *, expected_method=METHOD, planar_stop_acquisition=False):
    if type(planar_stop_acquisition) is not bool or (planar_stop_acquisition and expected_method!=PROJECTED_METHOD):
        raise ContractError('planar stop evidence requires its bound projected center method')
    if not isinstance(value, Mapping):
        raise ContractError("three consecutive measured poses are required before planning")
    data = dict(value)
    try:
        if data.get("method") != expected_method:
            raise ContractError("ego feedback motion method differs from the bound execution controller")
        data["stamp"] = _stamp(data["stamp"])
        interval = data.get("motion_interval")
        if interval is not None:
            interval = dict(interval)
            interval["start"], interval["end"] = _stamp(interval["start"]), _stamp(interval["end"])
            data["motion_interval"] = CenterMotionInterval(**interval)
        if expected_method == PROJECTED_METHOD:
            data["raw_velocity_source"] = _stamp(data["raw_velocity_source"])
            if planar_stop_acquisition:
                data['mechanical_stop_motion']=PlanarStopMotion.from_dict(data['mechanical_stop_motion'])
                return PlanarStopExecutionFeedback(**data)
            return ProjectedExecutionFeedback(**data)
        return ExecutionFeedback(**data)
    except (TypeError, KeyError) as exc:
        raise ContractError("ego causal feedback fields are missing or malformed") from exc


def _static_enclosure(raw,matrix,extent,box_rotation,center):
    """Conservatively project a frozen tilted cuboid; do not turn pitch into yaw.

    The eight SDK vertices are checked against the complete rigid cuboid.
    Their float32 registration uncertainty never shrinks the enclosure: both
    measured and reconstructed vertices are included. The returned heading
    is an enclosure axis, not an invented physical vehicle heading.
    """
    pitch,yaw,roll=map(math.radians,box_rotation)
    cp,sp,cy,sy,cr,sr=(math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw),math.cos(roll),math.sin(roll))
    local_rotation=np.array([[cp*cy,cy*sp*sr-sy*cr,-cy*sp*cr-sy*sr],
        [cp*sy,sy*sp*sr+cy*cr,-sy*sp*cr+cy*sr],[sp,-cp*sr,cp*cr]])
    signs=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
    local=np.asarray(raw['bounding_box']['center_actor_m'],float)+(signs*np.asarray(extent))@local_rotation.T
    expected=local@np.asarray(matrix)[:3,:3].T+np.asarray(matrix)[:3,3]
    classification=raw.get('classification_evidence',{})
    supplied=classification.get('vertices_world_m',raw['bounding_box'].get('vertices_world_m'))
    try:vertices=np.asarray(supplied,float)
    except (TypeError,ValueError) as exc:
        raise ContractError('tilted static obstacle requires eight frozen world box vertices') from exc
    if vertices.shape!=(8,3) or not np.isfinite(vertices).all():
        raise ContractError('tilted static obstacle requires eight frozen world box vertices')
    # SDK public locations are float32 at kilometre-scale map coordinates.
    # This is a comparison bound only, not a road/safety tolerance.
    ulp=max(float(np.spacing(np.float32(abs(value)))) for value in np.r_[vertices.ravel(),expected.ravel()])
    comparison_bound=min(.002,max(1e-6,2.*ulp))*math.sqrt(3.)
    distances=np.linalg.norm(expected[:,None,:]-vertices[None,:,:],axis=2)
    nearest=np.argmin(distances,axis=1)
    mismatch=float(np.max(distances[np.arange(8),nearest]))
    if len(set(nearest.tolist()))!=8 or mismatch>comparison_bound:
        raise ContractError('frozen static box vertices disagree with its rigid transform and dimensions')
    xy=np.vstack((vertices[:,:2],expected[:,:2]))*[1.,-1.]
    footprint=MultiPoint(xy).convex_hull
    if not isinstance(footprint,Polygon) or footprint.area<=1e-10:
        raise ContractError('tilted static box has no finite planar footprint')
    corners=np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)[:4]
    edges=np.roll(corners,-1,axis=0)-corners
    lengths=np.linalg.norm(edges,axis=1)
    axis=edges[int(np.argmax(lengths))]/float(np.max(lengths))
    if axis[0]<0 or (abs(axis[0])<1e-12 and axis[1]<0):axis=-axis
    normal=np.array([-axis[1],axis[0]])
    center_xy=np.asarray(center[:2])*[1.,-1.]
    offsets=xy-center_xy
    rounding=8.*float(np.spacing(max(1.,float(np.max(abs(center_xy))))))
    length=2.*(float(np.max(abs(offsets@axis)))+rounding)
    width=2.*(float(np.max(abs(offsets@normal)))+rounding)
    evidence={'method':'conservative_frozen_eight_corner_planar_oriented_enclosure',
        'actual_box_center_world_xyz_m':list(center),'enclosure_center_core_xy_m':center_xy.tolist(),
        'frozen_vertices_world_m':vertices.tolist(),'footprint_core_xy_m':list(map(list,footprint.exterior.coords)),
        'heading_semantics':'planar_enclosure_axis_not_actor_physical_yaw',
        'maximum_rigid_vertex_registration_error_m':mismatch,
        'rigid_vertex_comparison_bound_m':comparison_bound,
        'enclosure_machine_rounding_m':rounding,
        'height_projection_retained':True,'source_geometry_modified':False}
    return length,width,math.atan2(axis[1],axis[0]),evidence


def _body(raw, *, identity, kind, motion=None, geometry=None, footprint_diagnostics=None):
    matrix = rigid_matrix(raw["pose"]["matrix"])
    box = raw["bounding_box"]
    extent = vector3(box["extent_m"], "actor box extent")
    if min(extent) <= 0:
        raise ContractError("actor bounding box extents must be positive")
    box_rotation = box.get("rotation_deg", {"pitch": 0., "yaw": 0., "roll": 0.})
    pitch, yaw, roll = (finite(box_rotation.get(k, 0.), "box rotation") for k in ("pitch", "yaw", "roll"))
    # An Actor is a planar rectangle or pedestrian circle.  Do not silently
    # discard an independently tilted box that this core cannot represent.
    tilted_static=(kind=='static_obstacle' and (abs(pitch)>1e-5 or abs(roll)>1e-5
        or abs(matrix[2][0])>1e-7 or abs(matrix[2][1])>1e-7))
    if not tilted_static and (abs(pitch) > 1e-5 or abs(roll) > 1e-5):
        raise ContractError("tilted local actor bounding box is unsupported by the planar core")
    if not tilted_static and math.hypot(matrix[0][0], matrix[1][0]) < 1e-6:
        raise ContractError("actor forward direction has no planar projection")
    center = transform_point(matrix, box["center_actor_m"])
    position = np.array([center[0], -center[1]])
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    forward = np.asarray(matrix)[:3, :3] @ np.array([c, s, 0.])
    heading = -math.atan2(forward[1], forward[0])
    if motion is None:
        velocity = np.asarray(vector3(raw["velocity_world_mps"], "actor velocity"))[:2]*[1., -1.]
        acceleration = np.asarray(vector3(raw["acceleration_world_mps2"], "actor acceleration"))[:2]*[1., -1.]
    else:
        if np.linalg.norm(position-np.asarray(motion.position_xy_m)) > 1e-6:
            raise ContractError("causal ego center differs from its frozen rigid transform")
        angle = (heading-motion.heading_rad+math.pi) % (2*math.pi)-math.pi
        if abs(angle) > 1e-6:
            raise ContractError("causal ego heading differs from its frozen rigid transform")
        velocity = np.asarray(motion.velocity_xy_mps, float)
        acceleration = np.asarray(motion.acceleration_xy_mps2, float)
    length, width = 2*extent[0], 2*extent[1]
    if tilted_static:
        length,width,heading,enclosure=_static_enclosure(raw,matrix,extent,(pitch,yaw,roll),center)
        if footprint_diagnostics is not None:footprint_diagnostics[identity]=enclosure
    if geometry is not None:
        if abs(yaw) > 1e-5:
            raise ContractError("ego bicycle axes differ from its local bounding box axes")
        if max(abs(length-geometry.length_m), abs(width-geometry.width_m)) > .02:
            raise ContractError("validated vehicle dimensions differ from the frozen vehicle box")
        length, width = geometry.length_m, geometry.width_m
    actor = Actor(identity, kind, position, velocity, acceleration, heading, length, width,
                  lane_id=_key(raw.get("lane_id"), "actor lane", nullable=True),
                  visible=True, radius=width/2 if kind == "pedestrian" else None,
                  wheelbase_m=None if geometry is None else geometry.wheelbase_m,
                  rear_axle_to_center_m=None if geometry is None else geometry.rear_axle_to_center_m)
    # No hidden future or simulator actor route can enter the core history.
    actor.history = []
    return actor


def _lane(raw):
    identity = _key(raw["id"], "lane.id")
    center = _points(raw["center_world_m"], "lane.center")
    polygon = _points(raw["polygon_world_m"], "lane.polygon", 3)
    shape = Polygon(polygon)
    if not shape.is_valid or shape.area <= 1e-6:
        raise ContractError("invalid public lane polygon: "+identity)
    if np.linalg.norm(np.diff(center, axis=0), axis=1).sum() <= 1e-6:
        raise ContractError("public lane centerline has zero length: "+identity)
    boundaries = []
    for edge in raw.get("boundaries", []):
        if type(edge.get("crossable")) is not bool:
            raise ContractError("lane boundary crossability must be observed boolean")
        boundaries.append({"id": _key(edge["id"], "boundary.id"),
                           "points": _points(edge["points_world_m"], "boundary.points").tolist(),
                           "crossable": edge["crossable"], "kind": str(edge.get("kind", "unknown"))})
        for name in ("native_color", "native_lane_change"):
            if name in edge:
                boundaries[-1][name] = edge[name]
    priority = raw.get("priority")
    if priority is not None and (type(priority) is not int):
        raise ContractError("observed lane priority must be an integer or unknown")
    # The SDK exposes the current vehicle limit, not per-waypoint limits.
    # Zero is an explicit unknown metadata sentinel; the core enforces only
    # rules.speed_limit, which must be the actual current observed limit.
    lane_limit = raw.get("speed_limit_mps")
    return Lane(identity, center, polygon, positive(raw["width_m"], "lane.width"),
                0. if lane_limit is None else positive(lane_limit, "lane.speed_limit"),
                successors=[_key(x, "successor") for x in raw.get("successors", [])],
                left=_key(raw.get("left"), "lane.left", True),
                right=_key(raw.get("right"), "lane.right", True),
                priority=0 if priority is None else priority, boundaries=boundaries)


def _assets(raw, source):
    result = {}
    cameras = raw.get("camera_images", {})
    if not isinstance(cameras, Mapping):
        raise ContractError("raw camera_images must be a named camera mapping")
    converted = []
    for view, entry in cameras.items():
        if not isinstance(view, str) or not view.strip() or not isinstance(entry, Mapping):
            raise ContractError("camera names and entries must be explicit")
        if type(entry.get("source_frame")) is not int or entry["source_frame"] != source.world_frame:
            raise ContractError("camera frame differs from the frozen source: "+view)
        path = entry.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ContractError("current camera path is required: "+view)
        timestamp = entry.get("timestamp_s")
        if timestamp is None:
            if (entry.get("timestamp_source") != "not_exposed_by_official_sensor_interface"
                    or entry.get("binding") != "official_exact_frame"):
                raise ContractError("unknown camera timestamp requires explicit official frame-only provenance")
        else:
            source.require_sensor(view, entry["source_frame"], timestamp)
        converted.append({"view": view, "path": path, "frame_id": source.frame_id,
                          "time": source.episode_time_s, "source_frame": source.world_frame,
                          "sensor_timestamp_s": timestamp,
                          "timestamp_source": entry.get("timestamp_source", "sensor_image_timestamp"),
                          "time_semantics": "frozen_source_state_time_not_inferred_sensor_time"})
    result["camera_images"] = converted
    for key in ("current_state_json", "capture_root"):
        if key in raw:
            result[key] = raw[key]
    return result


def _native_extension(points, ids, lane_map, label):
    uncertainties = []
    for index, (a, b, key, next_key) in enumerate(zip(points[:-1], points[1:], ids[:-1], ids[1:])):
        lane, successor = lane_map.get(key), lane_map.get(next_key)
        if lane is None or successor is None:
            raise ContractError(f"{label} lacks public driving lane coverage")
        if key != next_key and next_key not in lane.successors:
            raise ContractError(f"{label} changes roads without a declared public successor")
        source_shape, target_shape = Polygon(lane.polygon), Polygon(successor.polygon)
        if (not source_shape.buffer(1e-6).covers(Point(a))
                or not target_shape.buffer(1e-6).covers(Point(b))):
            raise ContractError(f"{label} endpoints do not belong to their declared public lanes")
        covered = source_shape if key == next_key else source_shape.union(target_shape)
        segment = LineString([a, b])
        if not covered.buffer(1e-6).covers(segment):
            # Native SDK boundary points at kilometre-scale world
            # coordinates are float32 registrations.  A proven
            # successor seam may therefore have a sub-ULP mismatch.
            # This classifies one tiny interface uncertainty only;
            # it never buffers/expands the drivable map or authorizes
            # a genuine uncovered interval, even on the same lane.
            ulp = max(float(np.spacing(np.float32(abs(value)))) for value in np.r_[a,b])
            tolerance = min(.001, ulp)
            missing = segment.difference(covered)
            parts = list(missing.geoms) if hasattr(missing,"geoms") else [missing]
            line_parts = [part for part in parts if part.length > 1e-12]
            seam = (key != next_key and len(line_parts) == 1 and missing.length <= tolerance
                    and source_shape.distance(line_parts[0]) <= tolerance
                    and target_shape.distance(line_parts[0]) <= tolerance)
            if not seam:
                raise ContractError(f"{label} lacks public driving lane coverage")
            uncertainties.append({"segment_index":index,"from_lane_id":key,"to_lane_id":next_key,
                "classification":"native_successor_float32_registration_seam",
                "gap_length_m":float(missing.length),"maximum_world_float32_ulp_m":ulp,
                "accepted_uncertainty_bound_m":tolerance,"gap_bounds_core_xy_m":list(missing.bounds),
                "native_drivable_geometry_modified":False,
                "evidence":"declared_successor_and_both_endpoints_in_native_polygons_single_sub_ULP_interface"})
        for part, point in ((lane, a), (successor, b)):
            local = RouteTracker(part.center).project(point, update=False)
            forward = np.array([math.cos(local.heading_rad), math.sin(local.heading_rad)])
            if np.dot(b-a, forward) <= 0:
                raise ContractError(f"{label} contradicts the true public lane direction")
    return uncertainties


def resolve_route_lanes(points, raw_lane_ids, lanes):
    """Resolve overlapping junction labels by public route/topology evidence.

    No distance score or shortest path picks a branch. All feasible compressed
    native lane sequences are retained; only one unique sequence is accepted.
    The numeric reference may include a declared public prefix/tail, which is
    explicitly distinct from knowledge of other actors' future intentions.
    """
    from .route_tracking import route_points
    clean,keep=route_points(points)
    raw=[key for key,retain in zip(raw_lane_ids,keep) if retain]
    bank={lane.id:lane for lane in lanes}
    shapes={key:Polygon(lane.polygon).buffer(1e-6) for key,lane in bank.items()}
    trackers={key:RouteTracker(lane.center) for key,lane in bank.items()}
    candidates=[]
    for index,point in enumerate(clean):
        direction=clean[min(index+1,len(clean)-1)]-clean[max(index-1,0)]
        heading=math.atan2(direction[1],direction[0])
        options=[]
        for key,lane in bank.items():
            if not shapes[key].covers(Point(point)):continue
            projection=trackers[key].project(point,update=False)
            angle=abs((projection.heading_rad-heading+math.pi)%(2*math.pi)-math.pi)
            if angle<=1.2:options.append(key)
        if not options:
            return None,{"status":"unresolved","reason":"no_native_lane_covers_route_point_with_compatible_heading",
                         "clean_point_index":index,"raw_lane_id":raw[index]}
        candidates.append(options)
    # The explicitly sampled public prefix/start owns its first point. This
    # removes irrelevant aliases of predecessors ending at that same point;
    # it does not choose between forward junction branches.
    if raw[0] in candidates[0]:candidates[0]=[raw[0]]
    states={(key,(key,)):[key] for key in candidates[0]};timing_ambiguous=False
    for index in range(1,len(clean)):
        updated={}
        for (before,sequence),assignments in states.items():
            for after in candidates[index]:
                if before!=after and after not in bank[before].successors:continue
                try:
                    _native_extension(clean[index-1:index+1],[before,after],bank,"route topology association")
                except ContractError:continue
                compressed=sequence if before==after else (*sequence,after)
                state=(after,compressed);assignment=[*assignments,after]
                if state in updated and updated[state]!=assignment:timing_ambiguous=True
                updated.setdefault(state,assignment)
        if not updated:
            return None,{"status":"unresolved","reason":"no_continuous_native_successor_assignment",
                         "clean_point_index":index,"raw_lane_id":raw[index]}
        if len(updated)>128:
            return None,{"status":"ambiguous","reason":"too_many_supported_native_route_assignments"}
        states=updated
    sequences=sorted(set(sequence for _,sequence in states))
    if len(sequences)!=1:
        return None,{"status":"ambiguous","reason":"public_route_geometry_does_not_select_one_native_branch",
                     "supported_native_sequences":[list(value) for value in sequences]}
    # Multiple assignments of an exact shared boundary point may give the
    # same topology sequence. Keep that timing ambiguity as evidence.
    possible=[assignment for (_,seq),assignment in states.items() if seq==sequences[0]]
    chosen=possible[0]
    expanded=[];clean_index=-1
    for retained in keep:
        if retained:clean_index+=1
        expanded.append(chosen[clean_index])
    changed=[{"point_index":i,"raw_lane_id":old,"resolved_lane_id":new}
             for i,(old,new) in enumerate(zip(raw_lane_ids,expanded)) if old!=new]
    return expanded,{"status":"resolved","canonical_lane_sequence":list(sequences[0]),
        "raw_lane_ids":list(raw_lane_ids),"changed_point_assignments":changed,
        "evidence":"fixed_public_planning_reference_polygon_heading_and_native_successor_continuity",
        "nearest_distance_or_shortest_path_used":False,
        "boundary_assignment_timing_ambiguous":timing_ambiguous or len(possible)>1}


def _rules(raw, route, tracker, projection, ego, lane_ids, source, stop_sign_state, observed_ego_lane_id=None):
    speed_limit = positive(raw["speed_limit_mps"], "current map speed limit")
    desired = positive(raw.get("desired_speed_mps", speed_limit), "desired speed")
    result = {"speed_limit": speed_limit, "desired_speed": min(desired, speed_limit),
              "stop_s": None, "must_wait": False, "wait_reason": None,
              "traffic_lights": [], "stop_signs": [], "crosswalks": [],
              "road_priority_available": bool(raw.get("road_priority_available", False)),
              "map_available": {"traffic_light": True, "stop_line": True, "crosswalk": False}}
    speed_evidence=raw.get('speed_limit_evidence')
    if speed_evidence is not None:
        if (not isinstance(speed_evidence,Mapping)
                or speed_evidence.get('schema_version')!='fail2drive-public-speed-limit-1.0'
                or speed_evidence.get('observation_source')!=asdict(source)
                or type(speed_evidence.get('map_record_verified')) is not bool
                or not math.isclose(positive(speed_evidence.get('selected_speed_limit_mps'),
                    'selected public speed limit'),speed_limit,rel_tol=0,abs_tol=1e-10)):
            raise ContractError('public speed limit evidence differs from the current source/value')
        if speed_evidence['map_record_verified']:
            native=speed_evidence.get('native_waypoint') or {}
            identity='|'.join(str(native.get(k)) for k in ('road_id','section_id','lane_id'))
            record=speed_evidence.get('selected_record') or {}
            digest=speed_evidence.get('map_xml_sha256')
            if (speed_evidence.get('authority') not in ('opendrive_lane_speed','opendrive_road_type_speed')
                    or identity!=(observed_ego_lane_id or ego.lane_id)
                    or record.get('valid') is not True
                    or not isinstance(digest,str) or len(digest)!=64
                    or any(c not in '0123456789abcdef' for c in digest)
                    or not math.isclose(positive(record.get('speed_limit_mps'),'public speed record'),
                                        speed_limit,rel_tol=0,abs_tol=1e-10)):
                raise ContractError('public speed limit has no matching current native lane/map record')
        elif (speed_evidence.get('authority')!='sdk_vehicle_state_unconfirmed'
                or not math.isclose(positive(speed_evidence.get('raw_sdk_speed_limit_kmh'),
                    'unconfirmed SDK speed limit')/3.6,speed_limit,rel_tol=0,abs_tol=1e-10)):
            raise ContractError('unconfirmed speed limit must retain its actual SDK fallback value')
        record=speed_evidence.get('selected_record') or {}
        # Only the useful interpretation goes into the scene's rule context;
        # full XML hashes/source stamps remain in the archived diagnostics.
        result['speed_limit_source']={'authority':speed_evidence.get('authority'),
            'map_record_verified':speed_evidence['map_record_verified'],
            'maximum_raw':record.get('maximum_raw'),'unit_raw':record.get('unit_raw'),
            'raw_sdk_speed_limit_kmh':speed_evidence.get('raw_sdk_speed_limit_kmh')}
    evidence = []
    next_stop_state = dict(stop_sign_state)
    route_shape = LineString(route)
    forward_lane_ids = set(lane_ids[max(0, projection.segment_index-1):])
    for family in ("traffic_lights", "stop_signs"):
        for item in raw.get(family, []):
            identity = _key(item["id"], "traffic control id")
            state = str(item.get("state", "Stop" if family == "stop_signs" else "Unknown"))
            affected = [_key(x, "controlled lane") for x in item.get("affected_lane_ids", [])]
            current = item.get("current_ego_affected", False)
            if type(current) is not bool:
                raise ContractError("current traffic control association must be boolean")
            row_lane = item.get("lane_id")
            if row_lane is not None and str(row_lane) not in (ego.lane_id,observed_ego_lane_id):
                current = False
            entry = {"id": identity, "state": state, "affected_lane_ids": affected,
                     "current_ego_affected": current, "stop_s": None, "association_valid": False}
            for key in ("control_geometry_source", "official_trigger_world_xy_bounds_m",
                        "trigger_center_world_m", "official_stop_proximity_m", "official_criteria_reference",
                        "raw_trigger", "effective_trigger", "official_trigger", "painted_stop_line_observed"):
                if key in item:
                    entry[key] = item[key]
            points = item.get("stop_line_world_m")
            relevant = current or bool(set(affected) & forward_lane_ids)
            required = family == "stop_signs" or state.lower() in ("red", "yellow")
            if not points:
                entry["association_reason"] = item.get("projection_pending_reason", "stop_line_not_exposed")
                if current and required:
                    evidence.append({"id": identity, "reason": "current_required_control_has_no_stop_line"})
                result[family].append(entry)
                continue
            line_points = _points(points, "traffic stop line")
            entry["stop_line"] = line_points.tolist()
            stop_line = LineString(line_points)
            # A controlled lane line must physically meet this route.  A
            # remote stop line cannot be attached using a clamped endpoint.
            if not relevant or stop_line.distance(route_shape) > .75:
                entry["association_reason"] = "different_lane_or_no_route_intersection"
                if current and required:
                    evidence.append({"id": identity, "reason": "current_required_control_not_on_route"})
                result[family].append(entry)
                continue
            intersection = stop_line.intersection(route_shape)
            if intersection.is_empty:
                nearest = np.mean(line_points, axis=0)
            else:
                nearest = np.array(intersection.centroid.coords[0])
            stop_projection = RouteTracker(route, max_residual_m=.75).project(
                nearest, update=False, near_s=projection.s_m, window_m=120.)
            if not stop_projection.valid or stop_projection.residual_m > .75:
                entry["association_reason"] = "stop_line_route_projection_invalid"
                if current and required:
                    evidence.append({"id": identity, "reason": entry["association_reason"]})
                result[family].append(entry)
                continue
            stop_s = stop_projection.s_m
            entry.update(stop_s=stop_s, association_valid=True, association_reason="public_controlled_lane_stop_line")
            # Preserve observed violations; never create a permanent brake
            # latch for a line already behind the vehicle center.
            ahead = stop_s >= projection.s_m-1e-5
            if family == "stop_signs":
                served = bool(next_stop_state.get(identity, False))
                front_gap = stop_s-projection.s_m-ego.length/2
                stopping_evidence = -.05 <= front_gap <= 2.
                if item.get("control_geometry_source") == "official_stop_trigger_control_section":
                    bounds = np.asarray(item["official_trigger_world_xy_bounds_m"], float)
                    if bounds.shape != (2,2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
                        raise ContractError("official stop trigger bounds must be finite ordered world XY")
                    center_raw = vector3(item["trigger_center_world_m"], "official stop trigger center")
                    center = np.array([center_raw[0], -center_raw[1]])
                    trigger = axis_box(bounds[0,0], -bounds[1,1], bounds[1,0], -bounds[0,1])
                    proximity = positive(item["official_stop_proximity_m"], "official stop proximity")
                    if np.linalg.norm(ego.position-center) > proximity+1.:
                        served = False
                        next_stop_state[identity] = False
                    arc = polyline_lengths(route)
                    end_s = min(float(arc[-1]), projection.s_m+proximity)
                    vertices = route[(arc > projection.s_m+1e-6) & (arc < end_s-1e-6)]
                    forward_points = np.vstack((sample_polyline(route, projection.s_m), vertices,
                                                sample_polyline(route, end_s)))
                    stopping_evidence = (current and np.linalg.norm(ego.position-center) <= proximity
                                         and LineString(forward_points).intersects(trigger))
                    entry["observed_stop_criteria"] = {"center_distance_m":float(np.linalg.norm(ego.position-center)),
                        "proximity_m":proximity, "forward_route_intersects_official_trigger":bool(LineString(forward_points).intersects(trigger)),
                        "current_controlled_lane":current}
                if not served and stopping_evidence and np.linalg.norm(ego.velocity) <= .1:
                    served = True
                    next_stop_state[identity] = True
                entry["observed_stop_completed"] = served
                required = not served
            if required and ahead and (result["stop_s"] is None or stop_s < result["stop_s"]):
                result.update(stop_s=stop_s, must_wait=True,
                              wait_reason=("stop_sign:" if family == "stop_signs" else "traffic_light:")+identity+":"+state)
            result[family].append(entry)
    result["rule_evidence"] = {"source_frame": source.world_frame, "unresolved_current_controls": evidence,
                                "stop_s_reference": "absolute_arc_of_planning_reference_no_body_margin_subtracted"}
    if evidence:
        # An adapter association failure is not a certified brake-only plan.
        raise ContractError("current required traffic control cannot be associated: "+json.dumps(evidence))
    return result, next_stop_state


def _overlapping_branch_neighbor(tracker, projection, ego, lane_map, source):
    """Resolve a nearest-waypoint tie at the shared mouth of two exits.

    A turn and a through lane can cover the same point. Only the through
    lane next to the current route segment can supply a parallel chart.
    This does not grant a lane change or extend the drivable polygons.
    """
    raw = lane_map.get(ego.lane_id)
    point = Point(ego.position)
    if raw is None or tracker.lane_ids is None or not Polygon(raw.polygon).covers(point):
        return None
    parents = [lane for lane in lane_map.values() if raw.id in lane.successors]
    if not parents:
        return None
    i = projection.segment_index
    anchors = set(tracker.lane_ids[i:i+2])
    matches = {}
    for key in anchors:
        route_lane = lane_map.get(key)
        if route_lane is None:
            continue
        for side, opposite in (("left", "right"), ("right", "left")):
            branch = lane_map.get(getattr(route_lane, side))
            if (branch is None or branch.id == raw.id or getattr(branch, opposite) != key
                    or not Polygon(branch.polygon).covers(point)):
                continue
            common = [lane.id for lane in parents if branch.id in lane.successors]
            if not common or np.linalg.norm(raw.center[0]-branch.center[0]) > .01:
                continue
            local = RouteTracker(branch.center).project(ego.position, ego.heading, update=False)
            if not local.valid or math.cos(local.heading_rad-projection.heading_rad) <= 0:
                continue
            matches[branch.id] = (key, common)
    if len(matches) != 1:
        return None
    branch_id, (anchor, common) = next(iter(matches.items()))
    # Repeat all continuity, direction, residual and endpoint checks. Do not
    # let an alternative identity select another segment at a crossing.
    checked = tracker.project(ego.position, ego.heading, source=source,
                              compatible_lane_ids={anchor, branch_id}, update=False)
    if not checked.valid or checked.segment_index != i or not checked.lane_compatible:
        return None
    return checked, {"status": "overlap_resolved_by_parallel_navigation_branch",
                     "resolved_lane_id": branch_id, "navigation_lane_id": anchor,
                     "shared_predecessor_ids": sorted(common)}


class SceneConverter:
    """One numerical converter per episode; failed frames leave history intact."""

    def __init__(self, *, route_tracker=None, projection_options=None, motion_method=METHOD,
                 planar_stop_acquisition=False, pass_config=None):
        if motion_method not in (METHOD, PROJECTED_METHOD):
            raise ContractError("unknown bound ego motion method")
        self.motion_method = motion_method
        if type(planar_stop_acquisition) is not bool or (planar_stop_acquisition and motion_method!=PROJECTED_METHOD):
            raise ContractError('planar stop wire requires the bound projected center method')
        self.planar_stop_acquisition=planar_stop_acquisition
        self.route_tracker = route_tracker
        self.projection_options = dict(projection_options or {})
        self._route_signature = None
        self._stop_sign_state = {}
        self._history = {}
        self._last_history_time = None
        self._animal_motion = {}
        self._actor_motion = {}
        # One immutable public-geometry association, not an observation or
        # progress cache. Failed frames never publish a new cache entry.
        self._route_lane_cache = None
        self._pass_config = pass_config
        self._pass_window = None

    def convert(self, payload, *, expected_source=None):
        if not isinstance(payload, Mapping) or payload.get("schema_version") != SCENE_VERSION:
            raise ContractError("current frozen scene observation schema is required")
        try:
            return self._convert(payload, expected_source)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ContractError("frozen scene fields are missing or malformed: "+str(exc)) from exc

    def _convert(self, payload, expected_source):
        source = _stamp(payload["source"])
        if expected_source is not None and source != _stamp(expected_source):
            raise ContractError("numeric planning request and frozen scene have different source stamps")
        world = payload["world"]
        ego_observation = payload["ego"]
        if (ego_observation.get("schema_version") != OBSERVATION_VERSION
                or _stamp(ego_observation["source"]) != source
                or ego_observation["world"]["id"] != world["id"]
                or ego_observation["world"]["map"] != world["map"]):
            raise ContractError("ego observation differs from the frozen scene world or source")
        motion = _feedback(payload.get("ego_motion"), expected_method=self.motion_method,
                           **({'planar_stop_acquisition':True} if self.planar_stop_acquisition else {}))
        vehicle = ego_observation["vehicle"]
        if (motion.stamp != source or motion.world_id != world["id"] or motion.actor_id != vehicle["id"]
                or motion.vehicle_type_id != vehicle["type_id"]):
            raise ContractError("ego causal motion is bound to a different world, actor or source")
        if self.planar_stop_acquisition and motion.mechanical_stop_motion.poses[-1]!=PlanarStopPose.from_observation(ego_observation):
            raise ContractError('mechanical acquisition proof differs from the original current raw pose/geometry')
        geometry = VehicleGeometry(**payload["vehicle_geometry"])
        ego = _body(vehicle, identity=_key(vehicle["id"], "ego id"), kind="vehicle", motion=motion, geometry=geometry)
        ego.lane_id = _key(payload.get("ego_lane_id"), "ego_lane_id", True)
        observed_ego_lane_id=ego.lane_id
        lanes = [_lane(item) for item in payload["lanes"]]
        lane_map = {lane.id: lane for lane in lanes}
        if len(lane_map) != len(lanes) or not lanes:
            raise ContractError("public lanes must be nonempty with unique identities")
        drivable = unary_union([Polygon(lane.polygon) for lane in lanes])
        if drivable.is_empty or not drivable.is_valid:
            raise ContractError("public drivable polygon union is invalid")
        raw_route = payload["route"]
        official = _points(raw_route["points_world_m"], "official route")
        route_ids = [_key(key, "official route lane") for key in raw_route["lane_ids"]]
        if len(route_ids) != len(official):
            raise ContractError("official route requires one observed lane id per point")
        goal = np.asarray(vector3(raw_route["official_goal_world_m"], "official goal"))[:2]*[1., -1.]
        if np.linalg.norm(goal-official[-1]) > 1e-4:
            raise ContractError("official goal must preserve the original official route endpoint")
        route = official.copy()
        tail_uncertainties = []
        tail = raw_route.get("planning_tail_world_m", [])
        if tail and len(tail) == 1:
            singleton = _points(tail, "planning tail", 1)
            if np.linalg.norm(singleton[0]-official[-1]) > .01:
                raise ContractError("empty planning continuation must retain the official endpoint")
        if tail and len(tail) > 1:
            extension = _points(tail, "planning tail")
            extension_ids = [_key(key, "planning tail lane") for key in raw_route["planning_tail_lane_ids"]]
            if len(extension_ids) != len(extension) or np.linalg.norm(extension[0]-official[-1]) > .01:
                raise ContractError("planning tail must join the immutable official endpoint")
            tail_uncertainties.extend(_native_extension(extension, extension_ids, lane_map, "planning tail"))
            route = np.vstack((official, extension[1:]))
            route_ids.extend(extension_ids[1:])
        prefix_length = 0.
        prefix_uncertainties = []
        prefix = raw_route.get("planning_prefix_world_m", [])
        if prefix:
            prefix_points = _points(prefix, "planning prefix", 1)
            prefix_ids = [_key(key, "planning prefix lane") for key in raw_route["planning_prefix_lane_ids"]]
            if (len(prefix_ids) != len(prefix_points) or prefix_ids[-1] != raw_route["lane_ids"][0]
                    or np.linalg.norm(prefix_points[-1]-official[0]) > 1e-7):
                raise ContractError("planning prefix must end at the immutable original official start")
            if len(prefix_points) > 1:
                prefix_uncertainties = _native_extension(prefix_points, prefix_ids, lane_map, "planning prefix")
                prefix_length = float(polyline_lengths(prefix_points)[-1])
                route = np.vstack((prefix_points[:-1], route))
                route_ids = prefix_ids[:-1]+route_ids
        raw_planning_lane_ids=list(route_ids)
        association_key=hashlib.sha256(json.dumps({
            'world':{'id':world['id'],'map':world['map']},
            'episode':{'id':source.episode_id,'start_elapsed_s':source.episode_start_elapsed_s},
            'route_points':route.tolist(),'raw_point_lane_ids':route_ids,'official_goal':goal.tolist(),
            'lane_bank':[{'id':lane.id,'center':lane.center.tolist(),'polygon':lane.polygon.tolist(),
                'width':lane.width,'successors':lane.successors,'left':lane.left,'right':lane.right,
                'boundaries':lane.boundaries} for lane in lanes]},
            sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if self._route_lane_cache is not None and self._route_lane_cache[0]==association_key:
            canonical_ids,lane_resolution=deepcopy(self._route_lane_cache[1])
        else:
            canonical_ids,lane_resolution=resolve_route_lanes(route,route_ids,lanes)
        association_value=deepcopy((canonical_ids,lane_resolution))
        lane_resolution["includes_public_numerical_prefix"] = prefix_length>0
        lane_resolution["includes_public_numerical_tail"] = bool(tail and len(tail)>1)
        if canonical_ids is None:
            raise ContractError("navigation lane association "+lane_resolution["status"]+": "+json.dumps(lane_resolution))
        route_ids=canonical_ids
        canonical_sequence=lane_resolution["canonical_lane_sequence"]
        ego_lane_resolution={"raw_observed_lane_id":observed_ego_lane_id,"resolved_lane_id":ego.lane_id,
                             "status":"raw_observed_lane_is_navigation_compatible"}
        if ego.lane_id not in canonical_sequence:
            options=[]
            for key in canonical_sequence:
                lane=lane_map[key]
                if not Polygon(lane.polygon).buffer(1e-6).covers(Point(ego.position)):continue
                projection=RouteTracker(lane.center).project(ego.position,update=False)
                if abs((projection.heading_rad-ego.heading+math.pi)%(2*math.pi)-math.pi)<=1.2:options.append(key)
            actual=lane_map.get(observed_ego_lane_id)
            parallel=actual is not None and any(key in (actual.left,actual.right) or observed_ego_lane_id in (lane_map[key].left,lane_map[key].right)
                                               for key in options)
            if len(options)==1 and not parallel:
                ego.lane_id=options[0]
                ego_lane_resolution.update(resolved_lane_id=ego.lane_id,status="junction_overlap_resolved_by_public_navigation_branch")
            elif options and not parallel:
                ego_lane_resolution.update(resolved_lane_id=None,status="ambiguous_shared_native_boundary",supported_lane_ids=options)
        signature = hashlib.sha256(json.dumps({"route": route.tolist(), "lane_ids": route_ids,
                   "goal": goal.tolist(), "episode": source.episode_id, "world": world["id"]},
                   sort_keys=True, allow_nan=False).encode()).hexdigest()
        if self._route_signature is not None and signature != self._route_signature:
            raise ContractError("official route, goal or world changed without an explicit episode reset")
        tracker = self.route_tracker or RouteTracker(route, route_ids, **self.projection_options)
        if tracker.points.shape != route.shape or not np.allclose(tracker.points, route, rtol=0, atol=1e-7):
            # Consecutive duplicate dense points are harmless and removed in
            # the tracker, but their station identity cannot be mixed later.
            from .route_tracking import route_points
            cleaned, _ = route_points(route)
            if tracker.points.shape != cleaned.shape or not np.allclose(tracker.points, cleaned, rtol=0, atol=1e-7):
                raise ContractError("provided route tracker does not describe this frozen reference")
        compatible = {ego.lane_id} if ego.lane_id else set()
        borrow_navigation_association=None
        continuing = temporary_pass.continuing_pass(self._pass_window, lane_map, ego,
                                                    canonical_sequence, tracker)
        if continuing and ego.lane_id == continuing["temporary"]:
            compatible.add(continuing["source"])
            borrow_navigation_association = dict(actual_native_lane_id=ego.lane_id,
                source_navigation_lane_id=continuing["source"], permission=deepcopy(continuing),
                native_identity_and_direction_unchanged=True)
        if ego.lane_id in lane_map:
            current = lane_map[ego.lane_id]
            compatible.update(current.successors)
            compatible.update(lane.id for lane in lanes if ego.lane_id in lane.successors)
            own_direction = current.center[-1]-current.center[0]
            for key in (current.left, current.right):
                neighbor = lane_map.get(key)
                if neighbor is not None and np.dot(own_direction, neighbor.center[-1]-neighbor.center[0]) > 0:
                    compatible.add(neighbor.id)
            # During a publicly permitted temporary borrow, retain the
            # immutable navigation chart without relabelling the actual lane
            # or reversing native geometry. Ambiguous chart owners stay out.
            actual_heading=RouteTracker(current.center).project(ego.position,update=False).heading_rad
            borrow_options=[]
            if math.cos(actual_heading-ego.heading)<0:
                for key in (current.left,current.right):
                    neighbor=lane_map.get(key)
                    if neighbor is None or neighbor.id not in canonical_sequence:continue
                    heading=RouteTracker(neighbor.center).project(ego.position,update=False).heading_rad
                    if math.cos(heading-ego.heading)<=.5:continue
                    permission=shared_boundary_permission(neighbor,current,ego.position,require_broken=True)
                    if permission['known'] and permission['crossable']:
                        borrow_options.append((neighbor,permission))
            if len(borrow_options)==1:
                neighbor,permission=borrow_options[0]
                compatible.add(neighbor.id)
                borrow_navigation_association={'actual_native_lane_id':current.id,
                    'source_navigation_lane_id':neighbor.id,'permission':permission,
                    'native_identity_and_direction_unchanged':True}
        projection = tracker.project(ego.position, ego.heading, source=source,
                                     compatible_lane_ids=compatible, update=False)
        if (projection.reason == "route_lane_association_mismatch"
                and ego.lane_id == observed_ego_lane_id and ego.lane_id not in canonical_sequence):
            overlap = _overlapping_branch_neighbor(tracker, projection, ego, lane_map, source)
            if overlap is not None:
                projection, evidence = overlap
                ego.lane_id = evidence["resolved_lane_id"]
                ego_lane_resolution.update(evidence)
        if not projection.valid:
            raise ContractError("navigation projection invalid: "+json.dumps(projection.diagnostic()))
        actors = []
        actor_motion = {}
        animal_motion, mobile_obstacles, grounding_evidence = {}, {}, {}
        static_enclosures = {}
        identities = {ego.id}
        for raw in payload.get("actors", []):
            kind = raw.get("kind")
            if kind not in KINDS:
                raise ContractError("non-driving environment object cannot enter the actor candidate schema")
            identity = _key(raw["id"], "actor.id")
            if identity in identities:
                raise ContractError("duplicate ego/actor identity in frozen scene")
            identities.add(identity)
            if raw.get('observed_grounding') is not None:
                grounding=validate_actor_height(raw['observed_grounding'],raw['bounding_box']['vertices_world_m'],
                    source=asdict(source),world_id=world['id'],actor_id=identity,raw_actor=raw)
                grounding_evidence[identity]=grounding
                if grounding['clear_underworld_exclusion']:
                    continue
            actor = _body(raw, identity=identity, kind=kind,footprint_diagnostics=static_enclosures)
            native_type = str(raw.get('type_id',''))
            if native_type.startswith('walker.animal.'):
                if kind != 'static_obstacle':
                    raise ContractError('native animal must retain the observed obstacle semantic type')
                prior = self._animal_motion.get(identity,[])
                if prior:
                    stamp = _stamp(prior[-1]['source'])
                    if (prior[-1]['world_id'] != world['id'] or prior[-1]['native_type_id'] != native_type
                            or stamp.episode_id != source.episode_id
                            or stamp.episode_start_elapsed_s != source.episode_start_elapsed_s
                            or stamp.world_frame+1 != source.world_frame
                            or not math.isclose(source.world_elapsed_s-stamp.world_elapsed_s,.05,rel_tol=0,abs_tol=1e-6)):
                        prior = []
                observations = prior[-2:]+[{'source':asdict(source),'world_id':world['id'],
                    'native_type_id':native_type,'position_xy_m':actor.position.tolist()}]
                evidence = {'frame_id':source.frame_id,'time':source.episode_time_s,
                    'native_type_id':native_type,'source':'current_public_native_actor_type',
                    'motion_reference':'SDK_current_actor_snapshot','sdk_velocity_xy_mps':actor.velocity.tolist(),
                    'pose_sources':[item['source'] for item in observations]}
                if len(observations)==3 and not np.any(actor.velocity):
                    a,b,c=observations
                    h1=b['source']['world_elapsed_s']-a['source']['world_elapsed_s']
                    h0=c['source']['world_elapsed_s']-b['source']['world_elapsed_s']
                    v1=(np.asarray(b['position_xy_m'])-a['position_xy_m'])/h1
                    v0=(np.asarray(c['position_xy_m'])-b['position_xy_m'])/h0
                    actor.velocity=(2*h0+h1)/(h0+h1)*v0-h0/(h0+h1)*v1
                    actor.acceleration=2*(v0-v1)/(h0+h1)
                    evidence.update(motion_reference='three_point_backward_current_center_pose',
                        velocity_time_s=source.episode_time_s,
                        acceleration_time_s=source.episode_time_s-h0)
                elif len(observations)<3 and not np.any(actor.velocity):
                    evidence['motion_reference']='SDK_zero_with_insufficient_causal_center_history'
                animal_motion[identity]=observations
                mobile_obstacles[identity]=evidence
            if kind != 'static_obstacle' or native_type.startswith('walker.animal.'):
                # CARLA can report v/dt as acceleration on an actor's first
                # activation frame. A single source cannot establish an
                # acceleration interval. Keep the raw SDK value as evidence,
                # and use only consecutive public velocity observations.
                prior=self._actor_motion.get(identity)
                if prior is not None:
                    stamp=_stamp(prior['source'])
                    if (prior['world_id']!=world['id'] or prior['native_type_id']!=native_type
                            or stamp.episode_id!=source.episode_id
                            or stamp.episode_start_elapsed_s!=source.episode_start_elapsed_s
                            or stamp.world_frame+1!=source.world_frame
                            or not math.isclose(source.world_elapsed_s-stamp.world_elapsed_s,.05,rel_tol=0,abs_tol=1e-6)):
                        prior=None
                pose_motion=mobile_obstacles.get(identity,{})
                known=False;interval=None;at=None;velocity_sources=[]
                method='unknown_first_or_gap'
                if pose_motion.get('motion_reference')=='three_point_backward_current_center_pose':
                    known=True;method='three_point_backward_current_center_pose'
                    at=pose_motion['acceleration_time_s']
                    velocity_sources=pose_motion['pose_sources']
                elif (prior is not None and pose_motion.get('motion_reference')
                        !='SDK_zero_with_insufficient_causal_center_history'):
                    interval=source.world_elapsed_s-prior['source']['world_elapsed_s']
                    actor.acceleration=(actor.velocity-np.asarray(prior['velocity_xy_mps']))/interval
                    known=True;method='consecutive_public_velocity_difference'
                    at=source.episode_time_s-interval/2
                    velocity_sources=[prior['source'],asdict(source)]
                else:
                    actor.acceleration=np.zeros(2)
                actor.kinematic_observation={
                    'schema_version':KINEMATIC_OBSERVATION_PROTOCOL,
                    'frame_id':source.frame_id,'time':source.episode_time_s,
                    'source':asdict(source),'world_id':world['id'],'native_type_id':native_type,
                    'causal_sequence_start':deepcopy(prior['causal_sequence_start']) if prior is not None else asdict(source),
                    'acceleration_known':known,'acceleration_source':method,
                    'acceleration_filter_measurement':False,
                    'filter_update_semantics':'derive_acceleration_state_from_position_and_velocity_innovations;no_duplicate_difference_measurement',
                    'acceleration_time_s':at,'acceleration_interval_s':interval,
                    'acceleration_semantics':'observed_interval_mean;not_instantaneous_SDK_derivative' if known else 'unobserved;zero_mean_numerical_prior_only',
                    'initial_acceleration_prior_mps2':None if known else [0.,0.],
                    'raw_sdk_acceleration_world_mps2':list(raw['acceleration_world_mps2']),
                    'velocity_sources':velocity_sources}
                actor_motion[identity]={'source':asdict(source),'world_id':world['id'],
                    'native_type_id':native_type,'velocity_xy_mps':actor.velocity.tolist(),
                    'causal_sequence_start':deepcopy(actor.kinematic_observation['causal_sequence_start'])}
            actors.append(actor)
        assets = _assets(payload.get("assets", {}), source)
        # Lane identities are a transition sequence in the core, while the
        # raw official record retains a lane identity at every dense point.
        ordered_ids = [key for i, key in enumerate(route_ids) if i == 0 or key != route_ids[i-1]]
        raw_rules = dict(payload["rules"])
        for key in ("speed_limit_mps", "desired_speed_mps", "speed_limit_evidence"):
            if key not in raw_rules and key in payload:
                raw_rules[key] = payload[key]
        rules, stop_state = _rules(raw_rules, route, tracker, projection, ego, route_ids,
                                   source, self._stop_sign_state,observed_ego_lane_id)
        rules["goal_s"] = prefix_length+float(polyline_lengths(official)[-1])
        previous = payload.get("previous_control_ack")
        if previous is None:
            if tracker.last_stamp is not None:
                raise ContractError("acknowledged previous trajectory control is missing after initialization")
            # There is no previous trajectory at initialization.  Its command
            # history begins at zero; this is not the measured deceleration of
            # the explicit warmup brake.  In particular a stopping derivative
            # spike must never become a fictional prior trajectory command.
            previous_control = [0., 0.]
            previous_evidence = {"method": "initialization_zero_trajectory_command_history",
                                 "source": asdict(source), "not_measured_acceleration": True,
                                 "warmup_control_is_not_a_planner_trajectory": True}
        else:
            if (previous.get("applied_control_match") is not True
                    or _stamp(previous["receipt_source"]) != source):
                raise ContractError("previous control acknowledgement lacks current frozen pedal acknowledgement")
            before = _stamp(previous["source_before"])
            if (before.episode_id != source.episode_id or before.episode_start_elapsed_s != source.episode_start_elapsed_s
                    or before.world_frame != source.world_frame-1 or before.world_elapsed_s >= source.world_elapsed_s):
                raise ContractError("acknowledged control was not applied during the immediately preceding physical interval")
            if "planner_control" not in previous:
                if previous.get("provenance") != "initialization_not_planning" or tracker.last_stamp is not None:
                    raise ContractError("previous acknowledgement has no executed trajectory target")
                previous_control = [0., 0.]
            else:
                planned_source = _stamp(previous["planner_source"])
                if (planned_source.episode_id != source.episode_id
                        or planned_source.episode_start_elapsed_s != source.episode_start_elapsed_s
                        or planned_source.world_frame > before.world_frame
                        or planned_source.world_elapsed_s > before.world_elapsed_s):
                    raise ContractError("previous acknowledged trajectory target has an invalid planning source")
                values = previous["planner_control"]
                if len(values) != 2:
                    raise ContractError("acknowledged trajectory target must contain [a_target,achievable_delta]")
                previous_control = [finite(values[0], "acknowledged acceleration target"),
                                    finite(values[1], "acknowledged achievable steering")]
            previous_evidence = dict(previous)
            previous_evidence.update(method="previous_acknowledged_trajectory_target",
                                     not_measured_acceleration=True,
                                     acceleration_semantics="previous_trajectory_target_not_measured_body_acceleration",
                                     steering_semantics="previous_mapping_achievable_physical_wheel_angle")
        local_complete = payload.get("local_lane_map_complete", False)
        if type(local_complete) is not bool:
            raise ContractError("local lane map coverage must be an explicit boolean")
        unsupported = []
        if ego.lane_id in lane_map:
            own = lane_map[ego.lane_id]
            if ego.lane_id != observed_ego_lane_id:
                local_complete = local_complete and all(
                    key is None or key in lane_map for key in (own.left, own.right))
            own_heading = own.center[-1]-own.center[0]
            for side in ("left", "right"):
                other = lane_map.get(getattr(own, side))
                if other is not None and np.dot(own_heading, other.center[-1]-other.center[0]) <= 0:
                    unsupported.append({"side": side, "lane_id": other.id,
                                        "capability": "opposing_lane_borrow_requires_current_two_sided_broken_permission_and_finite_navigation_return"})
        diagnostics = {"route_s": projection.s_m, "navigation_progress_m": projection.s_m,
                       "reference_anchor_s": projection.s_m, "reference_revision": 0,
                       "stable_navigation_lane_id": ego.lane_id, "observed_lane_id": observed_ego_lane_id,
                       "navigation_lane_resolution":lane_resolution,"ego_lane_resolution":ego_lane_resolution,
                       "raw_planning_route_lane_ids":raw_planning_lane_ids,
                       "navigation_projection": projection.diagnostic(),
                       "borrow_navigation_association":borrow_navigation_association,
                       "official_goal_world_xy_m": goal.tolist(),
                       "official_route_length_m": float(polyline_lengths(official)[-1]),
                       "official_route_world_xy_m": official.tolist(),
                       "planning_prefix_length_m": prefix_length,
                       "official_navigation_progress_m": float(np.clip(projection.s_m-prefix_length,0.,polyline_lengths(official)[-1])),
                       "official_goal_s_on_planning_reference_m": rules["goal_s"],
                       "planning_reference_length_m": tracker.length_m,
                       "official_goal_distance_m": float(np.linalg.norm(ego.position-goal)),
                       "completion_authority": "official_evaluator_only",
                       "previous_control": previous_control, "previous_control_evidence": previous_evidence,
                       "ego_motion_evidence": asdict(motion), "vehicle_geometry": asdict(geometry),
                       "lane_map_complete": local_complete, "has_occlusion": False,
                       "visibility_wkt": drivable.wkt,
                       "observation_policy": "range_limited_ground_truth_no_occlusion-2.0",
                       "observation_evidence": {"known_geometry": "public_drivable_map_not_camera_visibility",
                           "actor_motion_reference": "ActorSnapshot_SDK_reference_unverified_except_ego",
                           "ego_motion_reference": motion.method},
                       "unsupported_capabilities": unsupported,
                       "static_obstacle_planar_enclosures":static_enclosures,
                       "mobile_obstacle_observations":mobile_obstacles,
                       "actor_kinematic_observation_protocol":KINEMATIC_OBSERVATION_PROTOCOL,
                       "actor_grounding_evidence":grounding_evidence,
                       "map_coverage": payload.get("map_coverage", {})}
        diagnostics["planning_tail_registration_uncertainties"] = tail_uncertainties
        diagnostics["planning_prefix_registration_uncertainties"] = prefix_uncertainties
        diagnostics["lane_speed_limit_unknown_ids"] = [lane.id for lane in lanes if lane.speed_limit == 0.]
        if raw_rules.get('speed_limit_evidence') is not None:
            diagnostics['speed_limit_evidence']=deepcopy(raw_rules['speed_limit_evidence'])
        assets["physical_lane_centers"] = {lane.id: lane.center.tolist() for lane in lanes}
        scene = SceneSnapshot(source.frame_id, source.episode_time_s, ego, actors, lanes, route,
                              ordered_ids, drivable, str(payload.get("scenario", "fail2drive")),
                              rules=rules, assets=assets, diagnostics=diagnostics)
        pass_window = temporary_pass.planning_view(scene, self._pass_config, continuing)
        # Apply the paper's exact lane40/rear20 + BEV dynamic candidate policy,
        # not a circular sensor radius and not all scene furniture.
        selected, selection = select_perception_objects(scene)
        scene.actors = selected
        diagnostics["raw_useful_actor_count"] = len(actors)
        diagnostics["current_candidate_actor_count"] = len(scene.actors)
        diagnostics["candidate_selection"] = selection
        # Representation/history use only actually observed candidate states.
        history = {key: [dict(item) for item in items if source.episode_time_s-item["time"] <= 3.+1e-8]
                   for key, items in self._history.items()}
        due = self._last_history_time is None or source.episode_time_s-self._last_history_time >= .5-1e-8
        for actor in [ego]+scene.actors:
            if due:
                item={"time": scene.time, "position": actor.position.tolist(),
                    "velocity": actor.velocity.tolist(), "acceleration": actor.acceleration.tolist(),
                    "heading": actor.heading, "observed": True}
                if actor.kinematic_observation is not None:
                    item['acceleration_known']=actor.kinematic_observation['acceleration_known']
                    item['kinematic_observation']=deepcopy(actor.kinematic_observation)
                    if not item['acceleration_known']:item['acceleration']=None
                history.setdefault(actor.id, []).append(item)
            actor.history = history.get(actor.id, [])
        diagnostics["historical_only_objects"] = {key: rows for key, rows in history.items()
                                                  if rows and key not in {a.id for a in [ego]+scene.actors}}
        # Commit after all schema, rule, image and candidate validation passes.
        tracker.accept(projection, ego.position, source)
        self.route_tracker, self._route_signature = tracker, signature
        self._route_lane_cache=(association_key,association_value)
        self._pass_window = pass_window
        self._stop_sign_state, self._history = stop_state, history
        current_ids={actor.id for actor in scene.actors}
        self._animal_motion={key:rows for key,rows in animal_motion.items() if key in current_ids}
        self._actor_motion={key:row for key,row in actor_motion.items() if key in current_ids}
        if due:
            self._last_history_time = source.episode_time_s
        return scene


def scene_from_payload(payload, *, expected_source=None, route_tracker=None):
    """Stateless convenience; live workers should retain one SceneConverter."""
    return SceneConverter(route_tracker=route_tracker).convert(payload, expected_source=expected_source)
