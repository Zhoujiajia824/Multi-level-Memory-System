"""Audit wheel-derived geometry without guessing wheel units or map origin.

CARLA 0.9.15 copies Unreal wheel locations without a unit conversion:
https://github.com/carla-simulator/carla/blob/0.9.15/LibCarla/source/carla/rpc/WheelPhysicsControl.h
The physics center_of_mass field is a COM nudge, not the measured velocity
reference point. Neither it nor the vehicle length supplies a missing axle.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import math

from .contracts import ContractError, FrameStamp, VehicleGeometry, finite, positive
from .spatial import rigid_matrix, inverse_transform_point, vector3

OBSERVATION_VERSION = "fail2drive-vehicle-observation-2.0"
AXLE_ALIGNMENT_TOLERANCE_M = 0.10
BODY_BOUNDS_TOLERANCE_M = 0.10
CENTERLINE_TOLERANCE_M = 0.05
BOX_ROTATION_TOLERANCE_DEG = 1e-5


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be a mapping")
    return value


def _field(value, key, name):
    try:
        return value[key]
    except (KeyError, TypeError) as exc:
        raise ContractError(f"{name}.{key} is missing") from exc


def _rotation(value, name):
    value = _mapping(value, name)
    return tuple(finite(_field(value, key, name), f"{name}.{key}") for key in ("pitch", "yaw", "roll"))


def _mean(points):
    return vector3(tuple(sum(p[k] / len(points) for p in points) for k in range(3)), "axle_center")


def inspect_vehicle_geometry(observation, *, wheel_position_scale_m, wheel_world_origin_m,
                             convention_evidence):
    """Return a JSON-friendly consistency audit for a frozen observation.

    wheel_position_scale_m is explicit metres per raw wheel-position unit.
    wheel_world_origin_m is the global position corresponding to Unreal's
    local world origin. None leaves absolute axle-to-center geometry pending;
    translation-invariant wheelbase and track measurements can still be made.
    Consistency is not a physical calibration or permission to drive.
    """
    scale = positive(wheel_position_scale_m, "wheel_position_scale_m")
    if not isinstance(convention_evidence, str) or not convention_evidence.strip():
        raise ContractError("wheel position convention requires recorded evidence")
    origin = None if wheel_world_origin_m is None else vector3(wheel_world_origin_m, "wheel_world_origin_m")
    obs = _mapping(observation, "observation")
    if obs.get("schema_version") != OBSERVATION_VERSION:
        raise ContractError("unexpected vehicle observation schema")
    source_data = _mapping(_field(obs, "source", "observation"), "source")
    try:
        source = FrameStamp(**source_data)
    except TypeError as exc:
        raise ContractError("invalid observation source fields") from exc
    vehicle = _mapping(_field(obs, "vehicle", "observation"), "vehicle")
    pose = _mapping(_field(vehicle, "pose", "vehicle"), "vehicle.pose")
    matrix = rigid_matrix(_field(pose, "matrix", "vehicle.pose"))
    _rotation(_field(pose, "rotation_deg", "vehicle.pose"), "vehicle.pose.rotation_deg")
    box = _mapping(_field(vehicle, "bounding_box", "vehicle"), "vehicle.bounding_box")
    center = vector3(_field(box, "center_actor_m", "vehicle.bounding_box"), "bounding_box.center_actor_m")
    extent = vector3(_field(box, "extent_m", "vehicle.bounding_box"), "bounding_box.extent_m")
    if any(value <= 0 for value in extent):
        raise ContractError("bounding box extents must be positive")
    body_length = positive(2 * extent[0], "body_length_m")
    body_width = positive(2 * extent[1], "body_width_m")
    box_rotation = _rotation(_field(box, "rotation_deg", "vehicle.bounding_box"), "bounding_box.rotation_deg")
    physics = _mapping(_field(vehicle, "physics", "vehicle"), "vehicle.physics")
    wheels_data = _field(physics, "wheels", "vehicle.physics")
    if not isinstance(wheels_data, (list, tuple)):
        raise ContractError("vehicle.physics.wheels must be a sequence")
    wheels = []
    steering = []
    radii = []
    for index, raw_wheel in enumerate(wheels_data):
        name = f"vehicle.physics.wheels[{index}]"
        wheel = _mapping(raw_wheel, name)
        position = vector3(_field(wheel, "position_raw", name), f"{name}.position_raw")
        scaled = tuple(value * scale for value in position)
        if not all(math.isfinite(value) for value in scaled):
            raise ContractError("scaled wheel positions are not finite")
        wheels.append(scaled)
        steering.append(finite(_field(wheel, "max_steer_angle_deg", name), f"{name}.max_steer_angle_deg"))
        radii.append(finite(_field(wheel, "radius_cm", name), f"{name}.radius_cm") / 100)

    result = {
        "source": asdict(source), "source_frame_id": source.frame_id,
        "wheel_position_scale_m": scale,
        "wheel_world_origin_m": None if origin is None else list(origin),
        "convention_evidence": convention_evidence,
        "geometry": None, "geometry_consistent": False, "planner_ready": False,
        "reasons": [], "measurements": {
            "wheel_count": len(wheels), "body_length_m": body_length,
            "body_width_m": body_width, "wheel_radius_m": radii,
            "box_center_actor_m": list(center), "box_rotation_deg": list(box_rotation),
            "max_steer_angle_deg": steering,
            "tolerances_m": {"axle_alignment": AXLE_ALIGNMENT_TOLERANCE_M,
                             "body_bounds": BODY_BOUNDS_TOLERANCE_M,
                             "centerline": CENTERLINE_TOLERANCE_M},
        },
        "pending_calibration": ["motion_measurement_reference", "steering_and_pedal_response"],
    }
    reasons = result["reasons"]
    measurements = result["measurements"]
    if len(wheels) != 4:
        reasons.append("four_wheel_bicycle_geometry_required")
        return result

    # Differences eliminate the unknown world-origin translation. Apply only
    # the actor's inverse rotation to obtain body-axis axle/track differences.
    relative = []
    for point in wheels:
        difference = tuple(point[k] - wheels[0][k] for k in range(3))
        relative.append(vector3(tuple(sum(matrix[k][j] * difference[k] for k in range(3)) for j in range(3)),
                                "relative_wheel_position"))
    front = _mean(relative[:2])
    rear = _mean(relative[2:])
    wheelbase = finite(front[0] - rear[0], "wheelbase_m")
    front_track = finite(relative[1][1] - relative[0][1], "front_track_m")
    rear_track = finite(relative[3][1] - relative[2][1], "rear_track_m")
    measurements.update(wheelbase_m=wheelbase, front_track_m=front_track, rear_track_m=rear_track,
                        axle_pair_longitudinal_mismatch_m=[abs(relative[0][0] - relative[1][0]),
                                                           abs(relative[2][0] - relative[3][0])],
                        front_steering_limit_rad=math.radians(min(steering[:2])))
    if wheelbase <= 0:
        reasons.append("front_axle_not_ahead_of_rear_axle")
    elif wheelbase > 2 * extent[0] + 2 * BODY_BOUNDS_TOLERANCE_M:
        reasons.append("wheelbase_exceeds_body_length")
    if front_track <= 0 or rear_track <= 0:
        reasons.append("wheel_left_right_order_invalid")
    if max(front_track, rear_track) > 2 * extent[1] + 2 * BODY_BOUNDS_TOLERANCE_M:
        reasons.append("track_exceeds_body_width")
    if max(abs(relative[0][0] - relative[1][0]), abs(relative[2][0] - relative[3][0])) > AXLE_ALIGNMENT_TOLERANCE_M:
        reasons.append("wheel_pairs_not_aligned_as_axles")
    if any(radius <= 0 for radius in radii):
        reasons.append("wheel_radius_not_positive")
    elif any(math.dist(relative[i], relative[j]) < radii[i] + radii[j] - 1e-5 for i, j in ((0, 2), (1, 3))):
        reasons.append("front_and_rear_wheel_geometry_overlaps")
    if any(not 0 < angle < 90 for angle in steering[:2]):
        reasons.append("front_steering_geometry_unsupported")
    if any(abs(angle) > BOX_ROTATION_TOLERANCE_DEG for angle in steering[2:]):
        reasons.append("rear_steering_not_supported_by_center_bicycle_model")
    if any(abs((angle + 180) % 360 - 180) > BOX_ROTATION_TOLERANCE_DEG for angle in box_rotation):
        reasons.append("bounding_box_not_aligned_with_actor_axes")

    if origin is None:
        reasons.append("wheel_world_origin_unknown")
        return result

    actor_wheels = []
    for point in wheels:
        global_point = tuple(point[k] + origin[k] for k in range(3))
        if not all(math.isfinite(value) for value in global_point):
            raise ContractError("wheel global positions are not finite")
        actor_wheels.append(inverse_transform_point(matrix, global_point))
    front_center = _mean(actor_wheels[:2])
    rear_center = _mean(actor_wheels[2:])
    rear_distance = finite(center[0] - rear_center[0], "rear_axle_to_center_m")
    lateral_offsets = [finite(center[1] - axle[1], "centerline_lateral_offset_m")
                       for axle in (front_center, rear_center)]
    measurements.update(wheel_positions_actor_m=[list(p) for p in actor_wheels],
                        front_axle_center_actor_m=list(front_center), rear_axle_center_actor_m=list(rear_center),
                        centerline_lateral_offset_m=lateral_offsets,
                        rear_axle_to_center_m=rear_distance)
    if not 0 < rear_distance < wheelbase:
        reasons.append("geometric_center_not_between_axles")
    if max(abs(value) for value in lateral_offsets) > CENTERLINE_TOLERANCE_M:
        reasons.append("geometric_center_not_on_axle_centerline")
    # Wheel centers must occupy the observed body footprint. Z is deliberately
    # excluded: suspension and ground contact can put centers below the box.
    if any(abs(p[k] - center[k]) > extent[k] + BODY_BOUNDS_TOLERANCE_M for p in actor_wheels for k in (0, 1)):
        reasons.append("wheel_positions_outside_body_footprint")
    if reasons:
        return result
    geometry = VehicleGeometry(body_length, body_width, wheelbase, rear_distance,
                               f"frozen_wheel_geometry:{convention_evidence}")
    result["geometry"] = asdict(geometry)
    result["geometry_consistent"] = True
    return result
