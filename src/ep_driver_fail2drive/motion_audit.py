"""Offline diagnostic comparisons of archived, measured vehicle snapshots.

Central differences use BOTH past and future measured samples. This is not an
online estimator, a future-traffic input, a reference-point calibration, or an
actuation test. No SDK method, control write or simulator tick is performed.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from .contracts import ContractError, FrameStamp, finite, positive
from .observation import OBSERVATION_VERSION
from .spatial import rigid_matrix, transform_point, vector3


def _summary(values):
    if not values:
        return {"rms": None, "max": None}
    return {"rms": finite(math.hypot(*values) / math.sqrt(len(values)), "residual.rms"),
            "max": max(values)}


def _sample(record):
    if not isinstance(record, Mapping) or record.get("schema_version") != OBSERVATION_VERSION:
        raise ContractError("motion audit requires the current vehicle-observation schema")
    source = record["source"]
    stamp = FrameStamp(**source)
    world, vehicle = record["world"], record["vehicle"]
    epoch, actor_id, kind, map_name = world["id"], vehicle["id"], vehicle["type_id"], world["map"]
    if type(epoch) is not int or epoch < 0 or type(actor_id) is not int or actor_id <= 0:
        raise ContractError("motion audit requires valid world and vehicle identities")
    if not isinstance(kind, str) or not kind.startswith("vehicle."):
        raise ContractError("motion audit supports an explicitly identified vehicle")
    if not isinstance(map_name, str) or not map_name.strip():
        raise ContractError("motion audit requires a recorded map identity")
    delta = positive(world["settings"]["fixed_delta_seconds"], "fixed_delta_seconds")
    matrix = rigid_matrix(vehicle["pose"]["matrix"])
    forward_xy = math.hypot(matrix[0][0], matrix[1][0])
    if forward_xy < 1e-6:
        raise ContractError("projected forward heading is undefined")
    box = vehicle["bounding_box"]
    center = vector3(box["center_actor_m"], "box.center")
    extent = vector3(box["extent_m"], "box.extent")
    if any(x <= 0 for x in extent):
        raise ContractError("bounding-box extent must be positive")
    rotation = tuple(finite(box["rotation_deg"][k], "box.rotation") for k in ("pitch", "yaw", "roll"))
    origin = tuple(matrix[i][3] for i in range(3))
    geometric = vector3(transform_point(matrix, center), "derived_geometric_center")
    velocity = vector3(vehicle["velocity_world_mps"], "snapshot.velocity")
    acceleration = vector3(vehicle["acceleration_world_mps2"], "snapshot.acceleration")
    angular = vector3(vehicle["angular_velocity_raw"], "snapshot.angular_velocity")
    planar = all(abs(matrix[2][i] - (1. if i == 2 else 0.)) <= 1e-6 for i in range(3))
    return {"stamp": stamp, "identity": (stamp.episode_id, stamp.episode_start_elapsed_s,
                                        epoch, map_name, actor_id, kind), "planar": planar,
            "delta": delta, "geometry": center + extent + rotation, "origin": origin, "center": geometric,
            "velocity": velocity, "acceleration": acceleration,
            "angular_z": angular[2], "yaw": math.atan2(matrix[1][0], matrix[0][0])}


def audit_motion_samples(observations, *, angular_velocity_scale_rad, minimum_turn_rate_radps=.05):
    """Compare SDK vectors with measured actor-origin and box-center motion.

    Scale is explicit: for reviewed CARLA 0.9.15 raw deg/s use pi/180. No unit
    or reference is inferred. Three planar turning CENTRAL samples are necessary for
    comparison_available; static/straight runs remain insufficient_excitation.
    Residuals cover all central samples and use the complete three-vector.
    """
    scale = positive(angular_velocity_scale_rad, "angular_velocity_scale_rad")
    minimum_turn = positive(minimum_turn_rate_radps, "minimum_turn_rate_radps")
    try:
        records = list(observations)
        samples = [_sample(record) for record in records]
        for previous, current in zip(samples, samples[1:]):
            if previous["identity"] != current["identity"]:
                raise ContractError("motion audit cannot mix episodes, vehicles or world origins")
            if any(abs(a - b) > 1e-8 for a, b in zip(previous["geometry"], current["geometry"])):
                raise ContractError("vehicle bounding-box geometry changed within the audit")
            if not math.isclose(previous["delta"], current["delta"], rel_tol=0, abs_tol=1e-12):
                raise ContractError("fixed world cadence changed within the audit")
            before, after = previous["stamp"], current["stamp"]
            if after.world_frame != before.world_frame + 1 or not math.isclose(
                    after.world_elapsed_s - before.world_elapsed_s, current["delta"], rel_tol=0, abs_tol=1e-6):
                raise ContractError("motion audit needs consecutive frames at the fixed world cadence")
    except (TypeError, KeyError, AttributeError) as exc:
        raise ContractError("motion audit observations have missing or malformed fields") from exc
    yaws = []
    for sample in samples:
        if not yaws:
            yaws.append(sample["yaw"])
        else:
            wrapped = (sample["yaw"] - yaws[-1] + math.pi) % (2 * math.pi) - math.pi
            yaws.append(finite(yaws[-1] + wrapped, "unwrapped_yaw"))
    residuals = {"actor_origin": [], "bounding_box_center": []}
    sdk_acceleration_residuals = []
    for before, current in zip(samples, samples[1:]):
        measured = tuple(finite((current["velocity"][j] - before["velocity"][j]) / current["delta"],
                                "sdk_velocity_derivative") for j in range(3))
        difference = tuple(finite(measured[j] - current["acceleration"][j], "sdk_acceleration_residual")
                           for j in range(3))
        sdk_acceleration_residuals.append(finite(math.hypot(*difference), "sdk_acceleration_residual_norm"))
    yaw_residuals, turning, nonplanar = [], 0, 0
    for i in range(1, len(samples) - 1):
        before, current, after = samples[i-1:i+2]
        dt = 2 * current["delta"]
        for field, label in (("origin", "actor_origin"), ("center", "bounding_box_center")):
            measured = tuple(finite((after[field][j] - before[field][j]) / dt, "position_derivative")
                             for j in range(3))
            residual = tuple(finite(measured[j] - current["velocity"][j], "velocity_residual")
                             for j in range(3))
            residuals[label].append(finite(math.hypot(*residual), "velocity_residual_norm"))
        if before["planar"] and current["planar"] and after["planar"]:
            yaw_rate = finite((yaws[i+1] - yaws[i-1]) / dt, "pose_yaw_rate")
            raw_rate = finite(current["angular_z"] * scale, "scaled_angular_velocity")
            yaw_residuals.append(finite(abs(yaw_rate - raw_rate), "yaw_rate_residual"))
            turning += abs(yaw_rate) >= minimum_turn
        else:
            nonplanar += 1
    return {
        "schema_version": "fail2drive-motion-audit-2.0", "offline_only": True,
        "status": "comparison_available" if turning >= 3 else "insufficient_excitation",
        "motion_reference_verified": False, "actuation_calibrated": False,
        "samples": len(samples), "central_samples": max(0, len(samples)-2), "turning_central_samples": turning,
        "planar_yaw_central_samples": len(yaw_residuals), "nonplanar_yaw_central_samples": nonplanar,
        "identity": dict(zip(("episode_id", "episode_start_elapsed_s", "world_id", "map", "actor_id", "type_id"),
                             samples[0]["identity"])) if samples else None,
        "fixed_delta_seconds": samples[0]["delta"] if samples else None,
        "angular_velocity_scale_rad": scale, "minimum_turn_rate_radps": minimum_turn,
        "velocity_residual_mps": {key: _summary(values) for key, values in residuals.items()},
        "sdk_acceleration_residual_mps2": {"samples": len(sdk_acceleration_residuals),
                                           **_summary(sdk_acceleration_residuals)},
        "sdk_acceleration_method": "backward difference of raw SDK world velocity; not geometric-center tangential acceleration",
        "yaw_rate_residual_radps": _summary(yaw_residuals),
        "yaw_rate_comparison_status": "available" if yaw_residuals else "unavailable",
        "method": "central differences of archived measured 3-D points; unwrapped projected pose yaw",
        "limitations": ["central differences use future archived measurements; never use this as an online predictor",
                        "finite-difference, timestamp and simulation errors remain; residual ranking does not identify a reference point",
                        "yaw-rate comparison excludes nonplanar samples because projected yaw rate is not world angular-z",
                        "no reference-point shift, COM assumption or actuation calibration is applied"],
    }
