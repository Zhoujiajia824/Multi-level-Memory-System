"""Read-only audit of one straight, sufficiently wide calibration corridor.

This module selects no route at a fork and changes no actors or world settings.
It checks map geometry only; a suitable result does not prove a traffic-free
or collision-free site. The caller must separately own and inspect the world.
"""
from __future__ import annotations

import math

from .contracts import ContractError, finite, positive


def _wrapped_degrees(value):
    return (value + 180.) % 360. - 180.


def _point(location):
    return tuple(finite(getattr(location, key), "waypoint." + key) for key in ("x", "y", "z"))


def _waypoint(wp):
    pose = wp.transform
    point = _point(pose.location)
    yaw = _wrapped_degrees(finite(pose.rotation.yaw, "waypoint.yaw"))
    pitch = _wrapped_degrees(finite(pose.rotation.pitch, "waypoint.pitch"))
    width = finite(wp.lane_width, "lane_width")
    if width < 0:
        raise ContractError("lane_width cannot be negative")
    if type(wp.is_junction) is not bool:
        raise ContractError("waypoint.is_junction must be boolean")
    keys = (wp.road_id, wp.section_id, wp.lane_id)
    if any(type(value) is not int for value in keys):
        raise ContractError("road, section and lane IDs must be integers")
    return point, yaw, pitch, width, wp.is_junction, wp.lane_type, "|".join(map(str, keys))


def audit_calibration_site(map_obj, spawn_transform, *, driving_lane_type,
                           required_length_m=100., step_m=2., max_heading_change_deg=.5,
                           max_grade_deg=1., min_lane_width_m=3., max_lateral_deviation_m=.15):
    """Audit the unique forward continuation of the lane nearest this spawn.

    Route length uses observed 3-D waypoint distances. Only horizontal spawn
    proximity is checked: a spawn's intentional vertical clearance is allowed.
    Lane IDs are in traversal order with adjacent repetitions collapsed.
    A missing start waypoint leaves width and reference heading unknown (None).
    """
    length = positive(required_length_m, "required_length_m")
    step = positive(step_m, "step_m")
    heading_limit = positive(max_heading_change_deg, "max_heading_change_deg")
    grade_limit = positive(max_grade_deg, "max_grade_deg")
    width_limit = positive(min_lane_width_m, "min_lane_width_m")
    lateral_limit = positive(max_lateral_deviation_m, "max_lateral_deviation_m")
    if heading_limit >= 90 or grade_limit >= 90:
        raise ContractError("heading and grade limits must be less than 90 degrees")
    if driving_lane_type is None:
        raise ContractError("an explicit driving lane type is required")
    # Bound broken map implementations that return endless tiny advances.
    ratio = finite(length / step, "required_length_m / step_m")
    limit = min(100000, max(8, math.ceil(ratio)*4+8))
    result = {"suitable": False, "reasons": [], "route_world_m": [], "route_length_m": 0.,
              "minimum_lane_width_m": None, "reference_heading_deg": None, "lane_ids": []}
    try:
        spawn = _point(spawn_transform.location)
        spawn_yaw = _wrapped_degrees(finite(spawn_transform.rotation.yaw, "spawn.yaw"))
        wp = map_obj.get_waypoint(spawn_transform.location, project_to_road=True, lane_type=driving_lane_type)
        if wp is None:
            result["reasons"].append("spawn_has_no_driving_waypoint")
            return result
        first = _waypoint(wp)
        origin, reference = first[0], first[1]
        result["reference_heading_deg"] = reference
        direction = math.cos(math.radians(reference)), math.sin(math.radians(reference))
        visited = set()
        previous = None
        for _ in range(limit):
            point, yaw, pitch, width, junction, lane_type, lane_id = _waypoint(wp)
            key = (lane_id, *(round(value, 6) for value in point))
            if key in visited:
                result["reasons"].append("calibration_corridor_loops")
                return result
            visited.add(key)
            result["route_world_m"].append(list(point))
            if not result["lane_ids"] or lane_id != result["lane_ids"][-1]:
                result["lane_ids"].append(lane_id)
            result["minimum_lane_width_m"] = width if result["minimum_lane_width_m"] is None else min(
                result["minimum_lane_width_m"], width)
            segment = None if previous is None else tuple(point[i]-previous[i] for i in range(3))
            if segment is not None:
                result["route_length_m"] = finite(result["route_length_m"] + math.hypot(*segment), "route_length_m")
            reasons = result["reasons"]
            if lane_type != driving_lane_type:
                reasons.append("non_driving_lane_in_calibration_corridor")
            if junction:
                reasons.append("junction_in_calibration_corridor")
            if width < width_limit:
                reasons.append("calibration_lane_too_narrow")
            if abs(_wrapped_degrees(yaw-reference)) > heading_limit:
                reasons.append("calibration_road_heading_changed")
            if abs(pitch) > grade_limit:
                reasons.append("calibration_road_grade_too_large")
            lateral = (point[0]-origin[0]) * -direction[1] + (point[1]-origin[1]) * direction[0]
            if abs(finite(lateral, "lateral_deviation_m")) > lateral_limit:
                reasons.append("calibration_corridor_deviates_from_straight_line")
            if segment is None:
                if math.hypot(spawn[0]-point[0], spawn[1]-point[1]) > .5:
                    reasons.append("spawn_too_far_from_lane_center")
                if abs(_wrapped_degrees(spawn_yaw-reference)) > heading_limit:
                    reasons.append("spawn_heading_differs_from_road")
            else:
                horizontal = math.hypot(segment[0], segment[1])
                if horizontal <= 1e-6 or segment[0]*direction[0] + segment[1]*direction[1] <= 1e-6:
                    reasons.append("calibration_corridor_has_no_forward_progress")
                if math.degrees(math.atan2(abs(segment[2]), horizontal)) > grade_limit:
                    reasons.append("calibration_segment_grade_too_large")
            if reasons:
                return result
            if result["route_length_m"] >= length-1e-8:
                result["suitable"] = True
                return result
            distance = min(step, length-result["route_length_m"])
            following = wp.next(distance)
            if not isinstance(following, (list, tuple)):
                raise ContractError("waypoint.next must return a waypoint sequence")
            if len(following) != 1:
                reasons.append("calibration_corridor_has_fork" if following else "calibration_corridor_ends_early")
                return result
            previous, wp = point, following[0]
        result["reasons"].append("calibration_corridor_sampling_limit")
        return result
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise ContractError("map or spawn has missing or malformed geometry fields") from exc
