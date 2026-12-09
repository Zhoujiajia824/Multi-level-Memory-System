"""Read one explicit vehicle from a stable, frozen WorldSnapshot.

No tick, wait, spawn, settings write, or control write is performed. Dynamic
state comes exclusively from ActorSnapshot. Physics/control getters are read
between equal snapshot identities; this is not a transaction against other
clients writing physics without ticking.
"""
from __future__ import annotations

from dataclasses import asdict
from .contracts import ContractError, FrameStamp, finite, positive
from .spatial import rigid_matrix, transform_point, vector3

OBSERVATION_VERSION = "fail2drive-vehicle-observation-2.0"
SOURCE_REFERENCE = "https://github.com/carla-simulator/carla/tree/0.9.15"


def _vec(value, name):
    return list(vector3((value.x, value.y, value.z), name))


def _rotation(value):
    return {key: finite(getattr(value, key), "rotation." + key) for key in ("pitch", "yaw", "roll")}


def _boolean(value, name):
    if type(value) is not bool:
        raise ContractError(name + " must be boolean")
    return value


def _snapshot_key(snapshot):
    identity, frame = snapshot.id, snapshot.frame
    if type(identity) is not int or identity < 0 or type(frame) is not int or frame < 0:
        raise ContractError("snapshot epoch/frame must be nonnegative integers")
    if type(snapshot.timestamp.frame) is not int or snapshot.timestamp.frame != frame:
        raise ContractError("snapshot and timestamp frames disagree")
    delta = finite(snapshot.timestamp.delta_seconds, "snapshot.delta_seconds")
    if delta < 0:
        raise ContractError("snapshot delta_seconds cannot be negative")
    return identity, frame, finite(snapshot.timestamp.elapsed_seconds, "snapshot.elapsed_seconds"), delta


def _settings(world):
    settings = world.get_settings()
    delta = settings.fixed_delta_seconds
    if delta is not None:
        delta = positive(delta, "world.fixed_delta_seconds")
    if type(settings.max_substeps) is not int or settings.max_substeps <= 0:
        raise ContractError("max_substeps must be a positive integer")
    return {
        "synchronous_mode": _boolean(settings.synchronous_mode, "synchronous_mode"),
        "fixed_delta_seconds": delta,
        "no_rendering_mode": _boolean(settings.no_rendering_mode, "no_rendering_mode"),
        "substepping": _boolean(settings.substepping, "substepping"),
        "max_substep_delta_time": positive(settings.max_substep_delta_time, "max_substep_delta_time"),
        "max_substeps": settings.max_substeps,
    }


def _control(vehicle):
    value = vehicle.get_control()
    result = {key: finite(getattr(value, key), "control." + key) for key in ("throttle", "brake", "steer")}
    if not 0 <= result["throttle"] <= 1 or not 0 <= result["brake"] <= 1 or abs(result["steer"]) > 1:
        raise ContractError("reported VehicleControl is outside normalized pedal/steering limits")
    result.update({key: _boolean(getattr(value, key), key)
                   for key in ("hand_brake", "reverse", "manual_gear_shift")})
    if type(value.gear) is not int:
        raise ContractError("reported gear must be integer")
    result["gear"] = value.gear
    return result


def _physics(vehicle):
    value = vehicle.get_physics_control()
    wheels = []
    for wheel in value.wheels:
        angle = finite(wheel.max_steer_angle, "wheel.max_steer_angle")
        if angle < 0:
            raise ContractError("wheel maximum steer angle cannot be negative")
        wheels.append({"position_raw": _vec(wheel.position, "wheel.position"),
                       "max_steer_angle_deg": angle, "radius_cm": positive(wheel.radius, "wheel.radius")})
    return {"wheels": wheels, "mass_kg": positive(value.mass, "physics.mass"),
            # The reviewed engine returns COMNudge, not runtime COM position.
            "center_of_mass_nudge_m": _vec(value.center_of_mass, "physics.center_of_mass"),
            "steering_curve": [[finite(p.x, "steering_curve.speed"), finite(p.y, "steering_curve.scale")]
                               for p in value.steering_curve]}


def read_vehicle_observation(world, actor_id, *, episode_id, episode_start_elapsed_s,
                             client_version, server_version, wheel_locations=None):
    """Collect raw evidence, without asserting velocity/actuation calibration.

    The official evaluator will supply the episode origin. A standalone
    inspection can explicitly use the current elapsed time as its origin.
    Never select an arbitrary vehicle or enumerate traffic automatically.
    """
    if type(actor_id) is not int or actor_id <= 0:
        raise ContractError("an explicit positive vehicle actor_id is required")
    if any(not isinstance(v, str) or not v.strip() for v in (client_version, server_version)):
        raise ContractError("client/server build identities are required")
    if wheel_locations is not None and (
            not isinstance(wheel_locations, dict)
            or set(wheel_locations) != {"front_left", "front_right", "rear_left", "rear_right"}):
        raise ContractError("wheel locations must explicitly name the four SDK wheel enums")
    try:
        first = world.get_snapshot()
        key = _snapshot_key(first)
        if type(world.id) is not int or world.id != key[0]:
            raise ContractError("world and snapshot epochs disagree")
        stamp = FrameStamp(episode_id, key[1], key[2], episode_start_elapsed_s)
        settings = _settings(world)
        map_name = world.get_map().name
        if not isinstance(map_name, str) or not map_name.strip():
            raise ContractError("world map identity is missing")
        vehicle = world.get_actor(actor_id)
        frozen = first.find(actor_id)
        if vehicle is None or frozen is None:
            raise ContractError("requested vehicle is missing from the frozen snapshot")
        if vehicle.id != actor_id or frozen.id != actor_id or not vehicle.type_id.startswith("vehicle."):
            raise ContractError("requested actor is not the matching vehicle")
        if (not _boolean(vehicle.is_alive, "is_alive") or not _boolean(vehicle.is_active, "is_active")
                or _boolean(vehicle.is_dormant, "is_dormant")):
            raise ContractError("requested vehicle is dead, inactive or dormant")
        pose = frozen.get_transform()
        matrix = rigid_matrix(pose.get_matrix())
        location = _vec(pose.location, "pose.location")
        if any(abs(location[i] - matrix[i][3]) > 1e-6 for i in range(3)):
            raise ContractError("pose location and transform matrix disagree")
        box = vehicle.bounding_box
        center = _vec(box.location, "box.center")
        extent = _vec(box.extent, "box.extent")
        if any(x <= 0 for x in extent):
            raise ContractError("vehicle bounding box must have positive extents")
        vertices = [_vec(p, "box.world_vertex") for p in box.get_world_vertices(pose)]
        if len(vertices) != 8:
            raise ContractError("vehicle bounding box needs eight world vertices")
        center_world = list(transform_point(matrix, center))
        actor = {
            "id": actor_id, "type_id": vehicle.type_id, "role_name": vehicle.attributes.get("role_name", ""),
            "pose": {"matrix": [list(row) for row in matrix], "rotation_deg": _rotation(pose.rotation)},
            "bounding_box": {"center_actor_m": center, "extent_m": extent,
                             "rotation_deg": _rotation(box.rotation), "vertices_world_m": vertices},
            "geometric_center_world_m": center_world,
            "core_position_xy_m": [center_world[0], -center_world[1]],
            "velocity_world_mps": _vec(frozen.get_velocity(), "snapshot.velocity"),
            "acceleration_world_mps2": _vec(frozen.get_acceleration(), "snapshot.acceleration"),
            # Preserve raw values: docs and the 0.9.15 serializer disagree on units.
            "angular_velocity_raw": _vec(frozen.get_angular_velocity(), "snapshot.angular_velocity"),
            "physics": _physics(vehicle), "reported_control": _control(vehicle),
        }
        if wheel_locations is not None:
            actor["physical_wheel_steer_angle_deg"] = {
                name: finite(vehicle.get_wheel_steer_angle(location), "physical_wheel_angle."+name)
                for name, location in wheel_locations.items()}
        if _settings(world) != settings or _snapshot_key(world.get_snapshot()) != key or world.id != key[0]:
            raise ContractError("world changed while reading vehicle metadata; observation discarded")
        if not vehicle.is_alive:
            raise ContractError("vehicle was destroyed during capture")
    except (AttributeError, TypeError, KeyError) as exc:
        raise ContractError("SDK observation is missing or has malformed fields") from exc
    return {
        "schema_version": OBSERVATION_VERSION, "source": asdict(stamp),
        "world": {"id": key[0], "map": map_name, "settings": settings,
                  "snapshot_delta_seconds": key[3]}, "vehicle": actor,
        "provenance": {
            "capture_mode": "read_only_snapshot_bracket", "motion_reference": "unverified",
            "actuation_calibrated": False, "client_version": client_version, "server_version": server_version,
            "reviewed_source_reference": SOURCE_REFERENCE, "build_source_verified": False,
            "reviewed_source_units": {"angular_velocity": "deg/s", "wheel_position": "unreal_world_cm"},
            "unreal_world_origin_m": None,
            "limitation": "stable snapshot bracket; no transaction against unticked external physics/control writes",
        },
    }
