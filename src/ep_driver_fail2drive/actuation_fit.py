"""Offline longitudinal candidate fit from actual, acknowledged center motion.

The SDK velocity reference and stationary wheel measurements are not assumed
to establish either center acceleration or moving steering response. NumPy is
loaded only when a sufficiently excited numerical fit can be attempted.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math

from .actuation_model import ActuationModel
from .contracts import ContractError, finite, positive
from .execution_feedback import CausalFeedback
from .spatial import rigid_matrix, transform_point, vector3

PURPOSE = "actuator_calibration_not_evaluation"
MIN_MOVING_SPEED_MPS, MIN_REGIME_SAMPLES, SETTLE_SAMPLES = .3, 8, 5
# Candidate identification limits, not a substitute for an independent vehicle
# response test. Freeze them in the report; do not tune them to admit a run.
FIT_POLICY_VERSION = "center-moving-linear-2.1"
MAX_FIT_RMSE_MPS2, MAX_GROUP_RMSE_MPS2 = .5, .75


def _control(value):
    if not isinstance(value, Mapping):
        raise ContractError("reported control is missing")
    t, b, s = (finite(value[k], "reported_control." + k) for k in ("throttle", "brake", "steer"))
    if not 0 <= t <= 1 or not 0 <= b <= 1 or abs(s) > 1:
        raise ContractError("reported control exceeds physical bounds")
    if any(value[k] is not False for k in ("hand_brake", "reverse", "manual_gear_shift")):
        raise ContractError("longitudinal fitting requires forward automatic operation without handbrake")
    gear = value["gear"]
    if type(gear) is not int or gear < 0:
        raise ContractError("invalid forward automatic gear")
    return t, b, s, gear


def actuation_source_fingerprint(observation):
    """Fingerprint static measured source, excluding world-space geometry.

    New sessions may have different episode/world/actor IDs. The session owner
    compares type/build/physics/box signatures before driving; complete identity
    equality remains necessary within one measured journal.
    """
    try:
        if not isinstance(observation, Mapping) or observation.get("schema_version") != "fail2drive-vehicle-observation-2.0":
            raise ContractError("source fingerprint requires the current observation schema")
        vehicle, world, provenance = observation["vehicle"], observation["world"], observation["provenance"]
        if provenance["capture_mode"] != "read_only_snapshot_bracket" or any(
                not isinstance(provenance[k], str) or not provenance[k].strip() for k in ("client_version", "server_version")):
            raise ContractError("recorded SDK builds and frozen capture provenance are required")
        physics = vehicle["physics"]
        static = {"mass_kg": positive(physics["mass_kg"], "mass_kg"),
                  "wheels": [{k: finite(w[k], "wheel." + k) for k in ("radius_cm", "max_steer_angle_deg")}
                             for w in physics["wheels"]], "steering_curve": physics["steering_curve"],
                  "center_of_mass_nudge_m": physics["center_of_mass_nudge_m"]}
        box = vehicle["bounding_box"]
        extent = vector3(box["extent_m"], "box.extent_m")
        if any(value <= 0 for value in extent):
            raise ContractError("box extents must be positive")
        static_box = {"center_actor_m": vector3(box["center_actor_m"], "box.center_actor_m"), "extent_m": extent,
                      "rotation_deg": {k: finite(box["rotation_deg"][k], "box.rotation." + k) for k in ("pitch", "yaw", "roll")}}
        digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return {"episode_id": observation["source"]["episode_id"],
                "episode_start_elapsed_s": observation["source"]["episode_start_elapsed_s"],
                "world_id": world["id"], "map": world["map"], "actor_id": vehicle["id"], "type_id": vehicle["type_id"],
                "client_version": provenance["client_version"], "server_version": provenance["server_version"],
                "physics_signature_sha256": digest(static), "bounding_box_signature_sha256": digest(static_box)}
    except (TypeError, KeyError, AttributeError, ValueError, OverflowError) as exc:
        raise ContractError("source fingerprint observation is missing or malformed") from exc


def _monitoring_coverage(records, observed_rows):
    if not observed_rows or any(not isinstance(row.get("monitoring"), Mapping)
            or row["monitoring"].get("collision_sensor_active") is not True
            or row["monitoring"].get("offroad_check_active") is not True
            or type(row["monitoring"].get("offroad_sample_count")) is not int
            or row["monitoring"]["offroad_sample_count"] < 1 for row in observed_rows):
        return False
    final = [row.get("monitoring") for row in records if row.get("kind") == "terminal_command"
             and row.get("stage") == "session_cleanup"]
    if len(final) != 1 or not isinstance(final[0], Mapping):
        return False
    coverage = final[0]
    try:
        return (coverage.get("collision_sensor_stopped") is True
                and finite(coverage["collision_callback_drain_s"], "collision_callback_drain_s") >= .5
                and type(coverage["offroad_frames_checked"]) is int
                and coverage["offroad_frames_checked"] == len(observed_rows)
                and coverage["coverage_start_frame"] == observed_rows[0]["observation"]["source"]["world_frame"]
                and coverage["coverage_end_frame"] == observed_rows[-1]["observation"]["source"]["world_frame"])
    except (ContractError, KeyError):
        return False


def fit_actuation_candidate(records, *, calibration_id):
    """Return a straight-only measurement candidate or explicit insufficiency.

    Source/ACK failures invalidate the entire journal; they are never silently
    removed to obtain a fit. Stationary holds, turning and transition samples
    are explicitly counted exclusions from the linear moving-speed model.
    """
    if not isinstance(calibration_id, str) or not calibration_id.strip():
        raise ContractError("calibration_id is required")
    diagnostics = {"reasons": [], "excluded_samples": {}, "monitoring_coverage": False,
                   "startup_pending": True, "moving_steering_pending": True,
                   "minimum_moving_speed_mps": MIN_MOVING_SPEED_MPS, "settle_samples": SETTLE_SAMPLES,
                   "fit_policy_version": FIT_POLICY_VERSION, "candidate_checks_passed": False,
                   "quality_limits": {"fit_rmse_mps2": MAX_FIT_RMSE_MPS2,
                                      "group_rmse_mps2": MAX_GROUP_RMSE_MPS2},
                   "moving_sample_domain": "both measured intervals of the three-pose derivative must be moving; no future-frame or residual-based removal",
                   "moving_window_exclusions": []}
    report = {"status": "insufficient_data", "actuation_model": None, "diagnostics": diagnostics,
              "actuation_calibrated": False, "formal_evaluation_ready": False}
    excluded, samples, positions, previous, controls, stable = Counter(), [], [], None, [], 0
    sample_sources, control_block = [], 0
    try:
        records = list(records)
        diagnostics["journal_sha256"] = hashlib.sha256(json.dumps(
            records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        diagnostics["journal_hash_method"] = "canonical parsed records; not raw file bytes"
        estimator, source, terminal_seen, observed_rows = None, None, False, []
        for row in records:
            if not isinstance(row, Mapping) or row.get("purpose") != PURPOSE:
                raise ContractError("records must be the actuator-calibration journal")
            kind = row.get("kind")
            if kind in ("failure", "event"):
                raise ContractError("journal contains a failure or collision/offroad event")
            if kind == "terminal_command":
                terminal_seen = True
                continue
            if kind not in ("initial_measurement", "measurement") or terminal_seen:
                raise ContractError("unexpected journal event or measurement after terminal command")
            observation = row["observation"]
            if observation["world"]["settings"].get("synchronous_mode") is not True:
                raise ContractError("actuator fitting requires an explicitly synchronous measured world")
            if previous is None:
                if kind != "initial_measurement":
                    raise ContractError("journal must start with its initial frozen observation")
                dt = positive(observation["world"]["settings"]["fixed_delta_seconds"], "fixed_delta_seconds")
                hz = round(1 / dt)
                if hz < 1 or not math.isclose(hz * dt, 1., rel_tol=0, abs_tol=1e-9):
                    raise ContractError("journal does not use an integer fixed world frequency")
                estimator = CausalFeedback(hz)
            elif (kind != "measurement" or row.get("frame_binding_valid") is not True
                  or row.get("applied_control_match") is not True or row["source_before"] != previous["source"]):
                raise ContractError("journal control acknowledgement or source binding is invalid")
            if any((row.get("bounds") or {}).get(k) is True for k in ("speed_exceeded", "distance_exceeded", "reverse_motion")):
                raise ContractError("journal contains an exceeded probe motion bound")
            feedback = estimator.update(observation)
            fingerprint = actuation_source_fingerprint(observation)
            if source is not None and fingerprint != source:
                raise ContractError("source builds, physical vehicle, world or episode changed within the journal")
            source = fingerprint
            actual = observation["vehicle"]["reported_control"]
            control = _control(actual)
            if previous is not None:
                requested = row["requested"]
                if any(abs(finite(requested[k], "requested." + k) - actual[k]) > 1e-5 for k in ("throttle", "brake", "steer")):
                    raise ContractError("requested and actually reported controls disagree")
                if any(requested[k] is not actual[k] for k in ("hand_brake", "reverse", "manual_gear_shift")):
                    raise ContractError("requested and actual transmission mode disagree")
                if control[0] > 0 and control[1] > 0:
                    raise ContractError("journal requests simultaneous throttle and brake")
            same = bool(controls) and control[3] == controls[-1][3] and all(
                abs(control[i] - controls[-1][i]) <= 1e-6 for i in range(3))
            stable = stable + 1 if same else 1
            if not same:
                control_block += 1
            controls = [*controls[-1:], control]
            vehicle = observation["vehicle"]
            point = transform_point(rigid_matrix(vehicle["pose"]["matrix"]), vehicle["bounding_box"]["center_actor_m"])
            positions = [*positions[-2:], (point[0], -point[1])]
            previous = observation
            observed_rows.append(row)
            if feedback is None:
                excluded["derivative_warmup"] += 1
                continue
            # A physical violation must invalidate the run before any fit-domain
            # exclusion. Use actual interval displacement, not the extrapolated
            # endpoint velocity that can change sign during a forward stop.
            if feedback.observed_interval_forward_speed_mps < -.1:
                raise ContractError("measured reverse motion contradicts the forward-only probe")
            mid_velocity = tuple(finite((positions[2][i] - positions[0][i]) / (2*dt), "midpoint_velocity") for i in range(2))
            speed = finite(math.hypot(*mid_velocity), "midpoint_speed")
            if mid_velocity[0]*math.cos(feedback.heading_rad) + mid_velocity[1]*math.sin(feedback.heading_rad) < -.1:
                raise ContractError("measured reverse motion contradicts the forward-only probe")
            if speed < MIN_MOVING_SPEED_MPS:
                excluded["stationary_or_low_speed"] += 1
                continue
            interval_speeds = [math.hypot(*(finite((positions[j+1][i]-positions[j][i])/dt,
                                                  "derivative_interval_velocity") for i in range(2))) for j in (0, 1)]
            if min(interval_speeds) < MIN_MOVING_SPEED_MPS:
                # A moving midpoint can straddle the stop/launch boundary. That
                # window is not entirely in this model's declared moving domain.
                # Its raw motion remains in the sealed journal and stop analysis.
                excluded["moving_window_below_minimum_speed"] += 1
                diagnostics["moving_window_exclusions"].append({
                    "source_frame": observation["source"]["world_frame"], "midpoint_speed_mps": speed,
                    "interval_speeds_mps": interval_speeds})
                continue
            if stable < SETTLE_SAMPLES:
                excluded["command_or_gear_transition"] += 1
                continue
            if abs(control[2]) > 1e-8:
                excluded["nonzero_steering"] += 1
                continue
            acceleration = finite(sum(mid_velocity[i] * feedback.acceleration_xy_mps2[i] for i in range(2)) / speed,
                                  "measured_center_tangential_acceleration")
            regime = "throttle" if control[0] > 1e-6 else "brake" if control[1] > 1e-6 else "coast"
            samples.append((speed, control[0], control[1], acceleration, regime))
            sample_sources.append((control_block, observation["source"]["world_frame"], control[3]))
        counts = Counter(sample[4] for sample in samples)
        diagnostics.update(excluded_samples=dict(excluded), retained_samples=len(samples), regime_samples=dict(counts),
                           source_fingerprint=source,
                           monitoring_coverage=_monitoring_coverage(records, observed_rows),
                           measurement_method="center position second difference and midpoint velocity; constant reported controls",
                           split="every fifth retained sample held out; adjacent finite differences overlap, not independent validation")
        if any(counts[k] < MIN_REGIME_SAMPLES for k in ("coast", "throttle", "brake")):
            raise ContractError("at least eight moving stable samples per coast/throttle/brake regime are required")
        speeds = [sample[0] for sample in samples]
        if len({round(v, 3) for v in speeds}) < 3 or max(speeds) - min(speeds) < .5:
            raise ContractError("insufficient distinct measured speeds or speed coverage")
        import numpy as np  # Offline fitter only; never imported in the SDK/control loop.
        x = np.asarray([(1., s[0], s[1], -s[2]) for s in samples], float)
        y = np.asarray([s[3] for s in samples], float)
        held = np.arange(len(samples)) % 5 == 0
        train = ~held
        condition = finite(float(np.linalg.cond(x[train])), "design_condition")
        coefficients, _, rank, _ = np.linalg.lstsq(x[train], y[train], rcond=None)
        if rank != 4 or condition > 1e6:
            raise ContractError("longitudinal design is rank-deficient or ill-conditioned")
        b0, b1, throttle_gain, brake_gain = (finite(float(v), "coefficient") for v in coefficients)
        residual = y - x @ coefficients
        def rmse(mask):
            return finite(math.hypot(*(float(v) for v in residual[mask])) / math.sqrt(int(mask.sum())), "fit_rmse")
        maximum = max(speeds)
        blocks = []
        for block in dict.fromkeys(s[0] for s in sample_sources):
            mask = np.asarray([s[0] == block for s in sample_sources])
            indices = np.flatnonzero(mask)
            first, last = int(indices[0]), int(indices[-1])
            blocks.append({"control_block": block, "regime": samples[first][4], "samples": int(mask.sum()),
                           "throttle": samples[first][1], "brake": samples[first][2], "gear": sample_sources[first][2],
                           "source_frame_first": sample_sources[first][1], "source_frame_last": sample_sources[last][1],
                           "sample_center_time_span_s": (sample_sources[last][1]-sample_sources[first][1])*dt,
                           "speed_range_mps": [min(speeds[i] for i in indices), max(speeds[i] for i in indices)],
                           "rmse_mps2": rmse(mask), "max_abs_residual_mps2": float(np.max(np.abs(residual[mask])))})
        diagnostics.update(coefficients={"b0": b0, "b1": b1, "throttle_gain": throttle_gain, "brake_gain": brake_gain},
                           design_rank=int(rank), design_condition=condition, fit_samples=int(train.sum()),
                           holdout_samples=int(held.sum()), train_rmse_mps2=rmse(train), holdout_rmse_mps2=rmse(held),
                           per_regime_rmse_mps2={k: rmse(np.asarray([s[4] == k for s in samples])) for k in counts},
                           control_blocks=blocks,
                           measured_speed_range_mps=[min(speeds), maximum], model_speed_range_mps=[0., maximum],
                           zero_to_minimum_measured_speed_is_extrapolation=True)
        # Preserve coefficients and errors even when identification fails. A
        # negative estimate says this dataset/model did not identify the gain;
        # it is not a claim that physical braking accelerates the vehicle.
        reasons = diagnostics["reasons"]
        if throttle_gain <= 0 or brake_gain <= 0:
            reasons.append("identified throttle/brake gain is not physically positive; moving model is not identified")
        for name in ("train_rmse_mps2", "holdout_rmse_mps2"):
            if diagnostics[name] > MAX_FIT_RMSE_MPS2:
                reasons.append(name + " exceeds candidate fit quality limit")
        if any(value > MAX_GROUP_RMSE_MPS2 for value in diagnostics["per_regime_rmse_mps2"].values()):
            reasons.append("per-regime acceleration error exceeds candidate fit quality limit")
        if any(block["rmse_mps2"] > MAX_GROUP_RMSE_MPS2 for block in blocks):
            reasons.append("per-control-block acceleration error exceeds candidate fit quality limit")
        if reasons:
            return report
        model = ActuationModel(calibration_id, source["type_id"], (0., maximum),
                               (b0, finite(b0+b1*maximum, "coast_at_max_speed")),
                               (throttle_gain, throttle_gain), (brake_gain, brake_gain), None, None,
                               "candidate_from_measurements", steering_scope="straight_only")
        diagnostics["candidate_checks_passed"] = True
        report.update(status="candidate_available", actuation_model=model.to_dict())
    except (ContractError, TypeError, KeyError, AttributeError, ValueError, OverflowError, ImportError, ArithmeticError) as exc:
        diagnostics["reasons"].append(str(exc))
        diagnostics["excluded_samples"] = dict(excluded)
    return report
