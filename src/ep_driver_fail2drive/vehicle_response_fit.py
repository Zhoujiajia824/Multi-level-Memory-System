"""Offline moving wheel-geometry and steering-response identification.

Unreal wheel positions are world centimetres with an unknown world origin.
No zero-origin guess or SDK velocity reference is used.  Vertical suspension
motion is a nuisance coordinate; only identifiable horizontal axle geometry is
returned.  Results are bounded measurement candidates, not driving validation.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from .actuation_fit import actuation_source_fingerprint, _monitoring_coverage, _protocol_row
from .calibration_protocols import validate_probe_protocol
from .contracts import ContractError, VehicleGeometry, finite
from .execution_feedback import CausalFeedback
from .spatial import rigid_matrix, transform_point, vector3

POLICY_VERSION = "moving-rigid-wheel-center-steering-1.0"
MULTI_POLICY_VERSION = "moving-rigid-wheel-center-steering-multi-2.0"
PURPOSE = "actuator_calibration_not_evaluation"
MIN_YAW_SPAN_RAD = math.radians(2.)
MIN_STABLE_TICKS = 5
MIN_DIRECTION_SAMPLES = 10
MIN_MOVING_SPEED_MPS = .5
MAX_HORIZONTAL_GEOMETRY_RMSE_M = .015
MAX_HORIZONTAL_GEOMETRY_ERROR_M = .05
MAX_IDENTIFIABLE_CONDITION = 5000.
MAX_STEERING_RMSE_RAD = .015
MAX_STEERING_COMPARISON_RMSE_RAD = .02


def _wrap(value):
    return (value+math.pi) % (2*math.pi)-math.pi


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _records(records, diagnostic):
    """Validate all source/ACK evidence before any parameter fit."""
    rows, samples, previous, source, declaration, protocol_cursor = list(records), [], None, None, None, None
    if not rows:
        raise ContractError("empty steering journal")
    diagnostic["journal_sha256"] = _digest(rows)
    estimator, terminal = CausalFeedback(20), False
    observed_rows, executed = [], Counter()
    for row in rows:
        if not isinstance(row, Mapping) or row.get("purpose") != PURPOSE:
            raise ContractError("vehicle response fit requires a calibration journal")
        kind = row.get("kind")
        if kind == "terminal_command":
            if terminal:
                raise ContractError("duplicate terminal command")
            terminal = True
            continue
        if terminal or kind not in ("initial_measurement", "measurement"):
            raise ContractError("journal contains a failure, event or an unexpected record")
        observation = row["observation"]
        world, vehicle = observation["world"], observation["vehicle"]
        if world["settings"].get("synchronous_mode") is not True:
            raise ContractError("moving response identification requires a synchronous world")
        if previous is None:
            if kind != "initial_measurement":
                raise ContractError("first journal row must be its frozen initial observation")
            declaration = validate_probe_protocol(row["probe_protocol"], world_hz=20)
            if declaration["profile"] not in ("steering-identification-v1", "steering-identification-v2-multi"):
                raise ContractError("a declared moving steering identification probe is required")
            if declaration["profile"] == "steering-identification-v2-multi":
                diagnostic["fit_policy_version"] = MULTI_POLICY_VERSION
                diagnostic["declared_steering_amplitudes"] = sorted({abs(segment["steer"]) for segment in declaration["segments"]
                    if segment["fit_role"] == "steering_response"})
                diagnostic["declared_stable_steering_support_counts"] = {direction:{str(value):0
                    for value in diagnostic["declared_steering_amplitudes"]} for direction in ("left","right")}
        else:
            if (kind != "measurement" or row.get("frame_binding_valid") is not True
                    or row.get("applied_control_match") is not True or row["source_before"] != previous["source"]):
                raise ContractError("steering journal next-frame source or pedal acknowledgement is invalid")
            _, protocol_cursor = _protocol_row(row, declaration, protocol_cursor)
            executed[row["segment_index"]] += 1
            actual, requested = vehicle["reported_control"], row["requested"]
            for key in ("throttle", "brake", "steer"):
                if abs(finite(actual[key], "reported "+key)-finite(requested[key], "requested "+key)) > 1e-5:
                    raise ContractError("requested and physically reported steering/pedals differ")
            if any(actual[k] is not False or requested[k] is not False
                   for k in ("hand_brake", "reverse", "manual_gear_shift")):
                raise ContractError("response fit requires forward automatic operation without handbrake")
            if any((row.get("bounds") or {}).get(k) is True
                   for k in ("speed_exceeded", "distance_exceeded", "reverse_motion")):
                raise ContractError("steering probe exceeded its actual motion bounds")
        fingerprint = actuation_source_fingerprint(observation)
        if source is not None and source != fingerprint:
            raise ContractError("vehicle/build/physics/box/episode identity changed in the steering journal")
        source = fingerprint
        feedback = estimator.update(observation)
        if (diagnostic["fit_policy_version"] == MULTI_POLICY_VERSION
                and row.get("fit_role") == "steering_response" and row.get("segment_tick",-1) >= MIN_STABLE_TICKS
                and feedback is not None and feedback.speed_mps >= MIN_MOVING_SPEED_MPS):
            command = finite(row["requested"]["steer"], "declared actual steering")
            diagnostic["declared_stable_steering_support_counts"]["left" if command < 0 else "right"][str(abs(command))] += 1
        supplied = row.get("feedback")
        if feedback is not None and supplied is not None:
            if (supplied.get("stamp") != asdict(feedback.stamp)
                    or supplied.get("method") != feedback.method
                    or abs(finite(supplied["speed_mps"], "recorded feedback speed")-feedback.speed_mps) > 1e-8):
                raise ContractError("recorded causal feedback differs from recomputed center poses")
        matrix = np.asarray(rigid_matrix(vehicle["pose"]["matrix"]), float)
        center = np.asarray(transform_point(matrix, vehicle["bounding_box"]["center_actor_m"]))
        sample = {"row": row, "observation": observation, "matrix": matrix,
                  "center": center[:2]*[1., -1.], "heading": -math.atan2(matrix[1, 0], matrix[0, 0]),
                  "time": finite(observation["source"]["world_elapsed_s"], "world time"), "feedback": feedback}
        samples.append(sample)
        previous = observation
        observed_rows.append(row)
    if not terminal or not _monitoring_coverage(rows, observed_rows):
        raise ContractError("complete collision/offroad callback monitoring is required")
    if protocol_cursor is None or protocol_cursor[0] != len(declaration["segments"])-1:
        raise ContractError("moving steering protocol did not reach its final hold")
    for index, segment in enumerate(declaration["segments"]):
        if segment["until_speed_mps"] is None and executed[index] != segment["ticks"]:
            raise ContractError("fixed-duration steering/warmup/hold segment was not fully observed")
    if samples[-1]["feedback"] is None or samples[-1]["feedback"].speed_mps > .1:
        raise ContractError("steering session must be stationary at its final hold")
    diagnostic.update(source_fingerprint=source, monitoring_coverage=True,
                      probe_profile=declaration["profile"], observed_samples=len(samples))
    return samples


def _geometry(samples, diagnostic, calibration_id):
    # Use the declared moving steering blocks, avoiding startup suspension
    # settling. Selection is by protocol/time/speed, never fit residual.
    selected = [sample for sample in samples if sample["row"].get("fit_role") == "steering_response"
                and sample["feedback"] is not None and sample["feedback"].speed_mps >= MIN_MOVING_SPEED_MPS]
    if len(selected) < 20:
        raise ContractError("insufficient moving yaw-excited wheel measurements")
    yaws = np.unwrap([sample["heading"] for sample in selected])
    span = float(np.ptp(yaws))
    if span < MIN_YAW_SPAN_RAD:
        raise ContractError("horizontal wheel origin is unidentifiable: insufficient yaw excitation")
    design, target, front_indices, rear_indices = [], [], None, None
    for sample in selected:
        observation, matrix = sample["observation"], sample["matrix"]
        wheels = observation["vehicle"]["physics"]["wheels"]
        if len(wheels) != 4:
            raise ContractError("four explicitly measured vehicle wheels are required")
        front = tuple(i for i, wheel in enumerate(wheels) if finite(wheel["max_steer_angle_deg"], "wheel max angle") > 0.)
        rear = tuple(i for i in range(4) if i not in front)
        if len(front) != 2 or len(rear) != 2 or (front_indices is not None and (front, rear) != (front_indices, rear_indices)):
            raise ContractError("front/rear axle identity is not established by wheel steering capabilities")
        front_indices, rear_indices = front, rear
        inverse = matrix[:3, :3].T
        for index, wheel in enumerate(wheels):
            raw = np.asarray(vector3(wheel["position_raw"], "world wheel centimetres"))*.01
            # p_local_xy = (R.T @ (raw_cm*.01 - actor_translation + O_world))_xy.
            # Unknown local wheel Z is deliberately absent: suspension Z can
            # vary at every frame, while the horizontal rigid coordinates stay.
            block = np.zeros((2, 11))
            block[:, 2*index:2*index+2] = -np.eye(2)
            block[:, -3:] = inverse[:2, :]
            design.extend(block)
            target.extend(-(inverse @ (raw-matrix[:3, 3]))[:2])
    design, target = np.asarray(design), np.asarray(target)
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0]*1e-8))
    solution = vt[:rank].T @ ((u[:, :rank].T @ target)/singular[:rank])
    nullspace = vt[rank:]
    # Exact planar yaw leaves O_z in a nullspace. That is harmless only when
    # none of the eight local XY values depends on that unresolved direction.
    xy_null = float(np.linalg.norm(nullspace[:, :8], ord=2)) if len(nullspace) else 0.
    condition = float(singular[0]/singular[rank-1]) if rank else float("inf")
    if rank < 10 or xy_null > 1e-6 or condition > MAX_IDENTIFIABLE_CONDITION:
        raise ContractError("horizontal wheel geometry is not sufficiently identifiable")
    predicted = design @ solution
    residual = predicted-target
    rmse, maximum = float(np.sqrt(np.mean(residual**2))), float(np.max(np.abs(residual)))
    xy = solution[:8].reshape(4, 2)
    front_x, rear_x = float(np.mean(xy[list(front_indices), 0])), float(np.mean(xy[list(rear_indices), 0]))
    wheelbase = front_x-rear_x
    box = samples[0]["observation"]["vehicle"]["bounding_box"]
    center_x = vector3(box["center_actor_m"])[0]
    if any(abs(finite(box["rotation_deg"][k], "box rotation")) > 1e-5 for k in ("pitch", "yaw", "roll")):
        raise ContractError("vehicle bicycle axes require an aligned measured bounding box")
    for axle in (front_indices, rear_indices):
        if float(np.ptp(xy[list(axle), 0])) > .03:
            raise ContractError("left/right measured wheels do not share a consistent axle")
    extent = vector3(box["extent_m"])
    geometry = VehicleGeometry(2*extent[0], 2*extent[1], wheelbase, center_x-rear_x,
                               "moving_rigid_world_wheel_fit:"+calibration_id)
    if rmse > MAX_HORIZONTAL_GEOMETRY_RMSE_M or maximum > MAX_HORIZONTAL_GEOMETRY_ERROR_M:
        raise ContractError("horizontal moving wheel geometry residual exceeds fixed quality limits")
    diagnostic["geometry"] = {"method": "inverse_rigid_world_cm_unknown_origin_horizontal_SVD",
        "moving_samples": len(selected), "yaw_span_rad": span, "design_rank": rank,
        "design_columns": 11, "singular_values": singular.tolist(), "identifiable_condition": condition,
        "horizontal_nullspace_projection_norm": xy_null, "horizontal_rmse_m": rmse,
        "horizontal_max_error_m": maximum, "wheel_actor_xy_m": xy.tolist(),
        "front_wheel_indices": list(front_indices), "rear_wheel_indices": list(rear_indices),
        "world_origin_xy_m_candidate": solution[-3:-1].tolist(),
        "world_origin_z_m": None, "local_wheel_z_m": None,
        "vertical_semantics": "not_reported_or_required; per-frame_suspension_z_is_a_nuisance",
        "maximum_actual_pitch_roll_rad": max(max(abs(math.asin(float(np.clip(sample["matrix"][2,0],-1.,1.)))),
             abs(math.atan2(sample["matrix"][2,1],sample["matrix"][2,2]))) for sample in selected),
        "selection": "all_declared_steering_response_moving_frames_no_residual_trimming"}
    return geometry


def _steering(samples, geometry, diagnostic):
    multi = diagnostic["fit_policy_version"] == MULTI_POLICY_VERSION
    retained, excluded = [], Counter()
    for previous, current in zip(samples, samples[1:]):
        row = current["row"]
        if row.get("fit_role") != "steering_response":
            excluded["outside_declared_steering_role"] += 1
            continue
        if row.get("segment_tick", -1) < MIN_STABLE_TICKS:
            excluded["declared_steering_transition_settle"] += 1
            continue
        dt = current["time"]-previous["time"]
        displacement = current["center"]-previous["center"]
        speed = float(np.linalg.norm(displacement)/dt)
        if speed < MIN_MOVING_SPEED_MPS:
            excluded["not_moving"] += 1
            continue
        turn = float(_wrap(current["heading"]-previous["heading"]))
        midpoint_heading = previous["heading"]+.5*turn
        beta = float(_wrap(math.atan2(displacement[1], displacement[0])-midpoint_heading))
        yaw_rate = turn/dt
        if not multi and abs(beta) > .3:
            raise ContractError("moving center slip angle exceeds the identified low-slip bicycle domain")
        if multi and abs(beta) >= math.pi/2-1e-6:
            raise ContractError("center velocity direction is singular for a forward bicycle")
        delta = math.atan(geometry.wheelbase_m*yaw_rate/(speed*math.cos(beta)))
        beta_delta = math.atan(geometry.wheelbase_m/geometry.rear_axle_to_center_m*math.tan(beta))
        command = finite(row["requested"]["steer"], "normalized steering")
        if abs(command) < 1e-4 or abs(command) > 1.:
            raise ContractError("moving steering identification needs nonzero bounded steering commands")
        physical = current["observation"]["vehicle"].get("physical_wheel_steer_angle_deg")
        if not isinstance(physical, Mapping):
            raise ContractError("moving response requires measured physical front and rear wheel angles")
        angles = [-math.radians(finite(physical[key], "physical "+key))
                  for key in ("front_left", "front_right", "rear_left", "rear_right")]
        if max(abs(angles[2]), abs(angles[3])) > math.radians(.1):
            raise ContractError("rear steering is unsupported by the identified bicycle")
        if angles[0]*angles[1] <= 0:
            raise ContractError("moving front wheel steering direction is inconsistent")
        wheel_delta = math.atan(2/(1/math.tan(angles[0])+1/math.tan(angles[1])))
        if delta*(-command) <= 0 or beta*(-command) <= 0 or wheel_delta*(-command) <= 0:
            raise ContractError("steering command sign is inconsistent with observed center yaw/slip or physical wheels")
        retained.append({"direction": "left" if command < 0 else "right", "command": command,
            "speed_mps": speed, "delta_rad": delta, "beta_delta_rad": beta_delta,
            "wheel_delta_rad": wheel_delta, "yaw_rate_radps": yaw_rate, "beta_rad": beta,
            "world_frame": current["observation"]["source"]["world_frame"], "segment": row["segment"]})
        if multi:
            expected_beta = math.atan(geometry.rear_axle_to_center_m/geometry.wheelbase_m*math.tan(wheel_delta))
            retained[-1].update(geometric_beta_expected_rad=expected_beta,
                center_beta_residual_rad=float(_wrap(beta-expected_beta)),
                physical_wheel_expected_yaw_rate_radps=speed*math.cos(expected_beta)*math.tan(wheel_delta)/geometry.wheelbase_m)
    if multi:
        # Keep every direction/amplitude diagnostic even when the subsequent
        # linear model is rejected. A good fit at .5 cannot hide a bad .2 fit.
        per_amplitude = {}
        diagnostic["steering_multi"] = {"per_direction_per_amplitude":per_amplitude,
            "sample_evidence":retained, "excluded_samples":dict(excluded),
            "beta_semantics":"geometric_center_velocity_heading_offset_not_tire_slip",
            "linear_across_amplitudes_verified":False}
        for direction in ("left","right"):
            per_amplitude[direction] = {}
            for amplitude in diagnostic["declared_steering_amplitudes"]:
                rows = [row for row in retained if row["direction"] == direction and abs(abs(row["command"])-amplitude)<1e-8]
                metrics = {"sample_count":len(rows),"command_magnitude":amplitude}
                per_amplitude[direction][str(amplitude)] = metrics
                if not rows:
                    continue
                u = np.asarray([-row["command"] for row in rows]);d=np.asarray([row["delta_rad"] for row in rows])
                gain = float(np.dot(u,d)/np.dot(u,u))
                metrics.update(gain_rad_per_unit=gain,fit_rmse_rad=float(np.sqrt(np.mean((gain*u-d)**2))),
                    center_yaw_vs_physical_wheel_rmse_rad=float(np.sqrt(np.mean([(row["delta_rad"]-row["wheel_delta_rad"])**2 for row in rows]))),
                    center_yaw_vs_center_beta_delta_rmse_rad=float(np.sqrt(np.mean([(row["delta_rad"]-row["beta_delta_rad"])**2 for row in rows]))),
                    geometric_beta_residual_rmse_rad=float(np.sqrt(np.mean([row["center_beta_residual_rad"]**2 for row in rows]))),
                    maximum_abs_center_beta_rad=max(abs(row["beta_rad"]) for row in rows),
                    observed_blocks=sorted(set(row["segment"] for row in rows)),
                    speed_range_mps=[min(row["speed_mps"] for row in rows),max(row["speed_mps"] for row in rows)])
                metrics["observable_summaries"] = {}
                for key in ("delta_rad","wheel_delta_rad","beta_delta_rad","beta_rad",
                            "geometric_beta_expected_rad","center_beta_residual_rad","yaw_rate_radps",
                            "physical_wheel_expected_yaw_rate_radps"):
                    values=np.asarray([row[key] for row in rows])
                    metrics["observable_summaries"][key] = {"minimum":float(np.min(values)),
                        "median":float(np.median(values)),"mean":float(np.mean(values)),"maximum":float(np.max(values))}
                metrics["per_block_observables"] = {block:{"sample_count":sum(row["segment"]==block for row in rows),
                    **{key:float(np.mean([row[key] for row in rows if row["segment"]==block]))
                       for key in ("delta_rad","wheel_delta_rad","beta_delta_rad","beta_rad","speed_mps")}}
                    for block in metrics["observed_blocks"]}
        failures=[]
        for direction,amplitudes in per_amplitude.items():
            for amplitude,metrics in amplitudes.items():
                checks={"moving_sample_support":metrics["sample_count"] >= MIN_DIRECTION_SAMPLES}
                if checks["moving_sample_support"]:
                    checks.update({"directional_fit_error":metrics["fit_rmse_rad"] <= MAX_STEERING_RMSE_RAD,
                        "yaw_delta_vs_physical_wheel":metrics["center_yaw_vs_physical_wheel_rmse_rad"] <= MAX_STEERING_COMPARISON_RMSE_RAD,
                        "yaw_delta_vs_beta_inferred_delta":metrics["center_yaw_vs_center_beta_delta_rmse_rad"] <= MAX_STEERING_COMPARISON_RMSE_RAD,
                        "geometric_center_beta_residual":metrics["geometric_beta_residual_rmse_rad"] <= MAX_STEERING_COMPARISON_RMSE_RAD})
                metrics["qualification_checks"] = checks
                metrics["all_existing_amplitude_checks_passed"] = all(checks.values())
                if not checks["moving_sample_support"]:
                    failures.append("insufficient moving steering support for "+direction+" amplitude "+amplitude)
                elif not all(checks.values()):
                    failures.append("moving steering amplitude fails actual wheel/center consistency: "+direction+" "+amplitude)
        diagnostic["steering_multi"]["amplitude_failures"] = failures
        diagnostic["steering_multi"]["observable_semantics"] = {
            "delta_rad":"virtual_bicycle_delta_inferred_from_geometric_center_interval_yaw_rate",
            "wheel_delta_rad":"measured_front_wheel_Ackermann_equivalent_angle",
            "beta_delta_rad":"virtual_bicycle_delta_inferred_from_center_velocity_heading_offset",
            "units":"all three are radians, but distinct measured/inferred physical quantities; beta inversion amplifies center-angle error",
            "rejection":"no operating-range release or partial candidate is granted by these diagnostic subgroup results"}
        if failures:
            raise ContractError("; ".join(failures))
    results = {}
    coverage = {}
    for direction in ("left", "right"):
        rows = [row for row in retained if row["direction"] == direction]
        if len(rows) < MIN_DIRECTION_SAMPLES:
            raise ContractError("insufficient stabilized moving steering samples in "+direction+" direction")
        commands = np.asarray([-row["command"] for row in rows])
        deltas = np.asarray([row["delta_rad"] for row in rows])
        gain = float(np.dot(commands, deltas)/np.dot(commands, commands))
        rmse = float(np.sqrt(np.mean((gain*commands-deltas)**2)))
        wheel_rmse = float(np.sqrt(np.mean([(row["delta_rad"]-row["wheel_delta_rad"])**2 for row in rows])))
        beta_rmse = float(np.sqrt(np.mean([(row["delta_rad"]-row["beta_delta_rad"])**2 for row in rows])))
        if multi:
            for amplitude in diagnostic["declared_steering_amplitudes"]:
                indices=np.array([abs(abs(row["command"])-amplitude)<1e-8 for row in rows])
                group_error=float(np.sqrt(np.mean((gain*commands[indices]-deltas[indices])**2)))
                diagnostic["steering_multi"]["per_direction_per_amplitude"][direction][str(amplitude)]["shared_linear_gain_rmse_rad"] = group_error
                if group_error > MAX_STEERING_RMSE_RAD:
                    raise ContractError("linear steering map is not supported across amplitudes; retain per-amplitude evidence, require nonlinear candidate")
        if not 0 < gain < math.pi/2 or rmse > MAX_STEERING_RMSE_RAD:
            raise ContractError("moving steering directional gain or fit error is invalid")
        if max(wheel_rmse, beta_rmse) > MAX_STEERING_COMPARISON_RMSE_RAD:
            raise ContractError("observed center yaw response disagrees with slip or physical wheel measurements")
        results[direction] = gain
        coverage[direction] = {"sample_count": len(rows), "fit_rmse_rad": rmse,
            "center_yaw_vs_physical_wheel_rmse_rad": wheel_rmse,
            "center_yaw_vs_center_beta_rmse_rad": beta_rmse,
            "speed_range_mps": [min(row["speed_mps"] for row in rows), max(row["speed_mps"] for row in rows)],
            "normalized_command_magnitude_range": [float(np.min(np.abs(commands))),float(np.max(np.abs(commands)))],
            "physical_delta_abs_range_rad": [min(abs(row["wheel_delta_rad"]) for row in rows),max(abs(row["wheel_delta_rad"]) for row in rows)],
            "observed_blocks": sorted(set(row["segment"] for row in rows))}
    diagnostic["steering"] = {"method": "center_pose_interval_yaw_rate_with_center_beta",
        "settle_ticks": MIN_STABLE_TICKS, "excluded_samples": dict(excluded), "directions": coverage,
        "sample_evidence": retained,
        "scope": "measured_low_steer_speed_support_only; no_full_unit_or_speed_extrapolation_validation",
        "validation": "same_session_center_yaw/slip_and_physical_wheel_consistency_not_independent_closed_loop"}
    if multi:
        diagnostic["steering_multi"]["linear_across_amplitudes_verified"] = True
        diagnostic["steering"]["scope"] = "measured_multi_amplitude_speed_support_only; no_unmeasured_input_extrapolation_validation"
    return results


def fit_vehicle_response(records, *, calibration_id=None):
    """Return a strict low-steer candidate or a rejected/insufficient report.

    The caller seals/validates the raw files.  This routine also recomputes all
    frame binding, source fingerprints and actual-motion measurements instead
    of accepting a prewritten success label.  No runtime-ready flag is granted.
    """
    diagnostic = {"fit_policy_version": POLICY_VERSION, "reasons": [], "monitoring_coverage": False,
        "candidate_checks_passed": False, "journal_hash_method": "canonical parsed records; not raw file bytes",
        "quality_limits": {"minimum_yaw_span_rad": MIN_YAW_SPAN_RAD,
            "geometry_rmse_m": MAX_HORIZONTAL_GEOMETRY_RMSE_M,
            "geometry_max_error_m": MAX_HORIZONTAL_GEOMETRY_ERROR_M,
            "maximum_identifiable_condition": MAX_IDENTIFIABLE_CONDITION,
            "minimum_direction_samples": MIN_DIRECTION_SAMPLES,
            "steering_fit_rmse_rad": MAX_STEERING_RMSE_RAD,
            "steering_cross_measurement_rmse_rad": MAX_STEERING_COMPARISON_RMSE_RAD}}
    report = {"schema_version": "fail2drive-vehicle-response-fit-2.0", "status": "insufficient_data",
              "vehicle_geometry": None, "steering_left_rad_per_unit": None,
              "steering_right_rad_per_unit": None, "source_fingerprint": None,
              "diagnostics": diagnostic, "actuation_calibrated": False,
              "formal_evaluation_ready": False}
    try:
        samples = _records(records, diagnostic)
        identity = calibration_id or "steering_"+diagnostic["journal_sha256"][:16]
        if not isinstance(identity, str) or not identity.strip():
            raise ContractError("calibration_id must be nonempty")
        geometry = _geometry(samples, diagnostic, identity)
        if diagnostic["fit_policy_version"] == MULTI_POLICY_VERSION:
            diagnostic["geometry_candidate_before_steering_qualification"] = asdict(geometry)
        steering = _steering(samples, geometry, diagnostic)
        report.update(status="candidate_available", vehicle_geometry=asdict(geometry),
                      steering_left_rad_per_unit=steering["left"],
                      steering_right_rad_per_unit=steering["right"],
                      source_fingerprint=diagnostic["source_fingerprint"])
        diagnostic["candidate_checks_passed"] = True
    except (ContractError, KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        report["status"] = "rejected"
        diagnostic["reasons"].append(str(exc))
    return report
