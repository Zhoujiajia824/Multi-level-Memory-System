"""Offline response checks for measured calibration journals, never a driving score.

Recompute geometric-center motion from raw frozen poses. A matching command
receipt, a terminal brake queued without a tick, or a completed input protocol
does not establish stationary response or a physically validated actuator map.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json
import math

from .contracts import ContractError, FrameStamp, finite, positive
from .execution_feedback import CausalFeedback
from .spatial import transform_point

STEERING_RESPONSE_POLICY = {"version":"physical_target_closed_loop_steering_response-1.0",
    "hold_settle_ticks":2,"minimum_moving_speed_mps":.5,"minimum_samples_per_level_direction":3,
    "wheel_target_rmse_max_rad":.03,"wheel_target_error_max_rad":.06,
    "center_yaw_wheel_rmse_max_rad":.02,"geometric_center_beta_residual_rmse_max_rad":.02,
    "beta_semantics":"observed_geometric_center_velocity_angle_minus_bicycle_beta;not_tire_slip",
    "acceptance_scope":"owned_actuator_response_calibration_not_paper_safety_constraints"}

LEGACY_RESPONSE_POLICY_VERSION = "legacy-moving-deceleration-count-2.0"
TERMINAL_RESPONSE_POLICY_V30 = "actual-zero-target-terminal-response-3.0"
_TERMINAL_POLICY_V30 = {"version": TERMINAL_RESPONSE_POLICY_V30,
    "normal_moving_acceleration_domain_min_speed_mps": 2.,
    "normal_moving_checks": "original_min_phase_samples_and_min_deceleration;positive_decelerations_only",
    "terminal_mode": "declared_nonlinear_terminal_stop;not_continuous_low_speed_inverse_identification",
    "first_near_stop": "actual_ACK_brake_positive_and_causal_endpoint_at_or_below_max_hold_speed",
    "terminal_confirmation": "endpoint_and_signed_center_interval_within_max_hold_speed;consecutive_min_phase_samples_and_min_hold_seconds",
    "zero_target_relaunch": "retain_first_near_stop_until_independent_positive_target;reject_positive_throttle_or_actual_forward_relaunch",
    "scope": "owned_response_calibration_only;no_runtime_braking_policy_or_paper_quality_gate"}
ACTUAL_TERMINAL_RESPONSE_POLICY_VERSION = "actual-zero-target-terminal-response-3.1"
ACTUAL_TERMINAL_RESPONSE_POLICY = {**_TERMINAL_POLICY_V30,
    "version": ACTUAL_TERMINAL_RESPONSE_POLICY_VERSION,
    "normal_moving_checks": "count_positive_decelerations;mean_all_signed_moving_decelerations;original_numeric_limits",
    "include_reacceleration_in_normal_mean": True}
_RESPONSE_POLICIES = {TERMINAL_RESPONSE_POLICY_V30: _TERMINAL_POLICY_V30,
    ACTUAL_TERMINAL_RESPONSE_POLICY_VERSION: ACTUAL_TERMINAL_RESPONSE_POLICY}


def response_policy_sha256(version=None):
    version = version or ACTUAL_TERMINAL_RESPONSE_POLICY_VERSION
    if version not in _RESPONSE_POLICIES:
        raise ContractError("unknown frozen actual terminal response policy")
    return hashlib.sha256(json.dumps(_RESPONSE_POLICIES[version], sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def response_policy_from_manifest(manifest):
    version = manifest.get("response_policy_version", LEGACY_RESPONSE_POLICY_VERSION)
    if version == LEGACY_RESPONSE_POLICY_VERSION:
        return version
    if version not in _RESPONSE_POLICIES or manifest.get("response_policy") != _RESPONSE_POLICIES[version]:
        raise ContractError("calibration response policy differs from its frozen version")
    return version


@dataclass(frozen=True)
class CalibrationCriteria:
    min_launch_speed_mps: float = .3
    min_launch_progress_m: float = .05
    max_tracking_rmse_mps: float = .5
    max_tracking_error_mps: float = 1.5
    max_terminal_target_error_mps: float = .25
    max_hold_speed_mps: float = .1
    min_hold_seconds: float = .5
    min_deceleration_mps2: float = .3
    min_phase_samples: int = 3

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if name != "min_phase_samples":
                object.__setattr__(self, name, positive(getattr(self, name), name))
        if type(self.min_phase_samples) is not int or self.min_phase_samples < 3:
            raise ContractError("min_phase_samples must be an integer of at least three")


def _controls(requested, actual):
    if not isinstance(requested, Mapping) or not isinstance(actual, Mapping):
        raise ContractError("requested/reported control must be mappings")
    values = [{key: finite(control[key], "control."+key) for key in ("throttle", "brake", "steer")}
              for control in (requested, actual)]
    for control in values:
        if not 0 <= control["throttle"] <= 1 or not 0 <= control["brake"] <= 1 or abs(control["steer"]) > 1:
            raise ContractError("control record is outside normalized actuator limits")
        if control["throttle"] > 0 and control["brake"] > 0:
            raise ContractError("calibration control cannot request both pedals together")
    modes = ("hand_brake", "reverse", "manual_gear_shift")
    if any(type(control[key]) is not bool for control in (requested, actual) for key in modes):
        raise ContractError("control mode records must be explicit booleans")
    return (all(abs(values[0][key]-values[1][key]) <= 1e-6 for key in values[0])
            and all(requested[key] is False and actual[key] is False for key in modes))


def _summary(values):
    return {"samples": len(values), "rms": finite(math.hypot(*values)/math.sqrt(len(values)), "rms")
            if values else None, "max": max(map(abs, values)) if values else None}


def _analysis_controller(descriptor=None,descriptor_sha256=None):
    if descriptor is None and descriptor_sha256 is None:return None
    if descriptor is None or descriptor_sha256 is None:
        raise ContractError('analysis requires both sealed execution controller descriptor and SHA')
    from .velocity_servo import VelocityPIConfig
    controller=VelocityPIConfig.from_dict(descriptor)
    if controller.sha256!=descriptor_sha256:
        raise ContractError('analysis execution controller differs from its sealed SHA')
    return controller


def _feedback_claim_equal(actual,expected):
    if isinstance(expected,Mapping):
        return isinstance(actual,Mapping) and set(actual)==set(expected) and all(
            _feedback_claim_equal(actual[key],value) for key,value in expected.items())
    if isinstance(expected,(list,tuple)):
        return isinstance(actual,(list,tuple)) and len(actual)==len(expected) and all(
            _feedback_claim_equal(a,b) for a,b in zip(actual,expected))
    if isinstance(expected,float):
        return type(actual) in (int,float) and math.isclose(finite(actual,'recorded feedback'),expected,rel_tol=0,abs_tol=1e-8)
    return type(actual) is type(expected) and actual==expected


def _collect(records, mode, criteria, *, allowed_tracking_phases=None,execution_controller=None):
    samples, errors, counts = [], [], {"failures": 0, "collision": 0, "offroad": 0,
                                     "terminal_commands": 0, "unclassified_events": 0}
    estimator, previous, origin, identity = None, None, None, None
    ack_ok, bounds_ok, ticks = True, True, 0
    observed_frames, event_frames, monitors, terminal_monitor = [], [], [], None
    cleanup_seen = False
    projected=execution_controller is not None and execution_controller.forward_velocity_projection
    for row in records:
        if not isinstance(row, Mapping):
            raise ContractError("calibration journal rows must be mappings")
        kind = row.get("kind")
        for key in ("collision", "offroad"):
            if key in row and type(row[key]) is not bool:
                raise ContractError("event flags must be booleans")
            counts[key] += kind == key or row.get(key) is True or (
                kind == "event" and row.get("event_type") == key)
        if kind in ("event", "collision", "offroad"):
            counts["unclassified_events"] += kind == "event" and row.get("event_type") not in ("collision", "offroad")
            if "frame" in row:
                if type(row["frame"]) is not int or row["frame"] < 0:
                    raise ContractError("event frame must be a nonnegative integer")
                event_frames.append(row["frame"])
            continue
        if kind == "failure":
            counts["failures"] += 1
            continue
        if kind == "terminal_command":
            if row.get("acknowledged") is not False or row.get("extra_ticks") != 0:
                raise ContractError("queued terminal command cannot assert an unobserved acknowledgement")
            counts["terminal_commands"] += 1
            if row.get("stage") == "session_cleanup":
                if cleanup_seen:
                    raise ContractError("journal contains repeated session cleanup")
                cleanup_seen = True
                terminal_monitor = row.get("monitoring")
            continue
        if kind not in ("initial_measurement", "measurement"):
            raise ContractError("unexpected calibration journal row kind")
        if cleanup_seen:
            raise ContractError("measurement was recorded after session cleanup")
        obs = row["observation"]
        if obs["world"]["settings"].get("synchronous_mode") is not True:
            raise ContractError("calibration measurements must retain synchronous world ownership")
        observed_frames.append(obs["source"]["world_frame"])
        monitor = row.get("monitoring")
        monitors.append(isinstance(monitor, Mapping) and monitor.get("collision_sensor_active") is True
                        and monitor.get("offroad_check_active") is True
                        and type(monitor.get("offroad_sample_count")) is int and monitor["offroad_sample_count"] >= 8)
        if estimator is None:
            if kind != "initial_measurement":
                raise ContractError("journal must start with an initial frozen measurement")
            if row.get("source_before") is not None or row.get("requested") is not None:
                raise ContractError("initial measurement cannot assert an earlier control source")
            dt = positive(obs["world"]["settings"]["fixed_delta_seconds"], "fixed_delta_seconds")
            hz = round(1/dt)
            if hz < 1 or not math.isclose(dt, 1/hz, rel_tol=0, abs_tol=1e-12):
                raise ContractError("world cadence must have an integral frequency")
            estimator = (CausalFeedback(hz,forward_only=True,planar_stop_acquisition=True)
                if getattr(execution_controller,'planar_stop_acquisition',False) else
                (CausalFeedback(hz,forward_only=True) if projected else CausalFeedback(hz)))
            center = transform_point(obs["vehicle"]["pose"]["matrix"], obs["vehicle"]["bounding_box"]["center_actor_m"])
            origin = center[0], -center[1]
            identity = {"episode_id": obs["source"]["episode_id"], "world_id": obs["world"]["id"],
                        "actor_id": obs["vehicle"]["id"], "type_id": obs["vehicle"]["type_id"],
                        "map": obs["world"]["map"]}
        elif kind == "initial_measurement":
            raise ContractError("journal contains a second initial measurement")
        if previous is not None:
            ticks += 1
            if row["source_before"] != previous["observation"]["source"]:
                raise ContractError("measurement source_before differs from the previous frozen frame")
            if type(row["physical_tick"]) is not int or row["physical_tick"] != ticks:
                raise ContractError("physical tick sequence is not continuous")
            matches = _controls(row["requested"], obs["vehicle"]["reported_control"])
            ack_ok &= matches and row.get("applied_control_match") is True and row.get("frame_binding_valid") is True
        feedback = estimator.update(obs)
        if kind == "initial_measurement":
            previous = {"observation": obs, "feedback": feedback, "phase": "warmup"}
            continue
        phase, planned_a, goal_error, independent_goal = row.get("segment", "warmup"), None, None, None
        if mode == "tracking" and row.get("stage") != "warmup":
            audit = row["proposal_audit"]
            from .velocity_servo import FORWARD_MOTION_REFERENCE
            if not projected and (audit.get('feedback') or {}).get('method')==FORWARD_MOTION_REFERENCE:
                raise ContractError('projected feedback requires its sealed1.3 controller declaration')
            if projected:
                if (audit.get('execution_controller')!=execution_controller.to_dict()
                        or audit.get('execution_controller_sha256')!=execution_controller.sha256
                        or previous['feedback'] is None or feedback is None
                        or not _feedback_claim_equal(audit.get('feedback'),asdict(previous['feedback']))
                        or not _feedback_claim_equal(row.get('feedback'),asdict(feedback))):
                    raise ContractError('projected feedback method/raw evidence does not reproduce from sealed poses and controller')
            phase = audit["calibration_phase"]
            allowed = (allowed_tracking_phases if allowed_tracking_phases is not None else
                       ("launch", "drive", "service_brake", "hold", "restart", "final_brake", "final_hold"))
            if phase not in allowed:
                raise ContractError("tracking measurement has an unknown calibration phase")
            if audit["control_frame"] != row["source_before"]:
                raise ContractError("tracking audit is not bound to its physical control frame")
            planned_a = finite(audit["planned_acceleration_mps2"], "planned_acceleration")
            target = finite(audit["next_tick_reference_speed_mps"], "next_tick_reference_speed")
            independent_goal = finite(audit["calibration_target_speed_mps"], "calibration_target_speed_mps")
            if target < -1e-8 or independent_goal < 0:
                raise ContractError("tracking reference speed cannot be negative")
            if feedback is not None:
                errors.append(finite(feedback.speed_mps-max(0., target), "tracking_speed_error"))
                goal_error = finite(feedback.speed_mps-independent_goal, "calibration_goal_speed_error")
        if not isinstance(phase, str) or not phase:
            raise ContractError("calibration measurement requires an explicit phase label")
        bounds = row["bounds"]
        if not isinstance(bounds, Mapping):
            raise ContractError("measurement bounds are missing")
        for key in ("speed_exceeded", "distance_exceeded", "reverse_motion"):
            if type(bounds[key]) is not bool:
                raise ContractError("measurement boundary flags must be booleans")
            bounds_ok &= not bounds[key]
        if feedback is not None:
            bounds_ok &= (feedback.speed_mps <= positive(bounds["speed_limit_mps"], "speed_limit")
                          and math.dist(feedback.position_xy_m, origin) <= positive(bounds["distance_limit_m"], "distance_limit")
                          and feedback.observed_interval_forward_speed_mps >= -.1)
        deceleration = None
        prior_feedback = previous["feedback"]
        if (feedback is not None and prior_feedback is not None and phase == previous["phase"]
                and planned_a is not None and previous.get("planned_a") is not None
                and planned_a <= -criteria.min_deceleration_mps2
                and previous["planned_a"] <= -criteria.min_deceleration_mps2
                and prior_feedback.speed_mps > criteria.max_hold_speed_mps):
            if not math.isclose(feedback.acceleration_time_s, prior_feedback.stamp.episode_time_s, rel_tol=0, abs_tol=1e-6):
                raise ContractError("causal acceleration timestamp differs from its prior-frame velocity")
            deceleration = finite(-sum(a*v for a, v in zip(feedback.acceleration_xy_mps2,
                                                          prior_feedback.velocity_xy_mps))/prior_feedback.speed_mps,
                                  "measured_deceleration")
        entry = {"observation": obs, "feedback": feedback, "phase": phase, "planned_a": planned_a,
                 "before_feedback": prior_feedback, "deceleration": deceleration, "goal_error": goal_error,
                 "record": row, "independent_goal_speed_mps": independent_goal}
        samples.append(entry)
        previous = entry
    monitoring = False
    if observed_frames and all(monitors) and isinstance(terminal_monitor, Mapping):
        try:
            monitoring = (terminal_monitor.get("collision_sensor_stopped") is True
                and finite(terminal_monitor["collision_callback_drain_s"], "collision_callback_drain_s") >= .5
                and type(terminal_monitor["coverage_start_frame"]) is int
                and terminal_monitor["coverage_start_frame"] <= observed_frames[0]
                and type(terminal_monitor["coverage_end_frame"]) is int
                and terminal_monitor["coverage_end_frame"] >= observed_frames[-1]
                and type(terminal_monitor["offroad_frames_checked"]) is int
                and terminal_monitor["offroad_frames_checked"] == len(observed_frames))
        except (KeyError, TypeError):
            monitoring = False
    event_coverage = not event_frames or bool(observed_frames and all(
        observed_frames[0] <= frame <= observed_frames[-1] for frame in event_frames))
    return samples, errors, counts, ack_ok, bounds_ok, identity, monitoring, event_coverage


def _tracking_declaration_evidence(rows, declaration):
    """Bind independent targets to actual control-frame ticks, never labels."""
    from .calibration_protocols import (validate_tracking_protocol, DEFAULT_TRACKING_PROFILE,
                                      STEERING_TRACKING_PROFILES, steering_target_at)
    expected = validate_tracking_protocol(declaration)
    digest = hashlib.sha256(json.dumps(expected, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    start, count = None, 0
    for row in rows:
        if row.get("kind") != "measurement" or row.get("stage") == "warmup":
            continue
        audit = row.get("proposal_audit")
        if not isinstance(audit, Mapping):
            raise ContractError("tracking declaration requires actual control-frame audit")
        try:
            source = FrameStamp(**audit["control_frame"])
        except (TypeError, KeyError) as exc:
            raise ContractError("tracking declaration source is missing or malformed") from exc
        start = start or source
        tick = source.world_frame-start.world_frame
        if (tick != count or source.episode_id != start.episode_id
                or source.episode_start_elapsed_s != start.episode_start_elapsed_s
                or not math.isclose(source.world_elapsed_s-start.world_elapsed_s,
                                    tick/expected["world_hz"], rel_tol=0, abs_tol=1e-6)):
            raise ContractError("tracking declaration does not match consecutive physical control frames")
        phase = next((p for p in expected["phases"] if p["begin_tick"] <= tick < p["end_tick"]), None)
        if phase is None:
            raise ContractError("tracking journal exceeds the frozen profile duration")
        if (audit.get("calibration_phase") != phase["name"]
                or not math.isclose(finite(audit.get("calibration_target_speed_mps"), "tracking independent target"),
                                    phase["target_speed_mps"], rel_tol=0, abs_tol=1e-12)
                or not math.isclose(finite(audit.get("calibration_phase_elapsed_s"), "tracking phase elapsed"),
                    (tick-phase["begin_tick"])/expected["world_hz"], rel_tol=0, abs_tol=1e-8)):
            raise ContractError("tracking target, phase or timing differs from the frozen profile")
        if expected["profile"] != DEFAULT_TRACKING_PROFILE and (
                audit.get("calibration_tracking_profile") != expected["profile"]
                or type(audit.get("calibration_tracking_tick")) is not int
                or audit["calibration_tracking_tick"] != tick
                or audit.get("calibration_tracking_protocol_sha256") != digest):
            raise ContractError("expanded tracking audit does not bind the frozen profile and tick")
        if expected["profile"] in STEERING_TRACKING_PROFILES:
            plan_source = FrameStamp(**audit["plan_source"])
            index = audit["segment_index"]
            if type(index) is not int or not 0<=index<expected["horizon_steps"]:
                raise ContractError("steering target segment binding is invalid")
            held_tick = plan_source.world_frame-start.world_frame+index*(expected["world_hz"]//expected["mpc_hz"])
            signal = steering_target_at(expected,held_tick)
            if (held_tick>tick or held_tick<tick-expected["world_hz"]//expected["mpc_hz"]+1
                    or not math.isclose(finite(audit.get("planned_steering_rad"),"planned physical steering"),
                        signal["target_steering_rad"],rel_tol=0,abs_tol=1e-10)
                    or not math.isclose(finite(audit.get("calibration_target_steering_rad"),"calibration physical steering"),
                        signal["target_steering_rad"],rel_tol=0,abs_tol=1e-10)
                    or audit.get("calibration_steering_signal") != signal):
                raise ContractError("steering target differs from the actual held source-bound control segment")
        count += 1
    return {"profile": expected["profile"], "expected_control_steps": expected["protocol_max_ticks"],
            "observed_control_steps": count, "complete": count == expected["protocol_max_ticks"]}


def _steering_response(rows, declaration):
    """Measure physical wheel target tracking and independent centre kinematics."""
    from .contracts import VehicleGeometry
    from .spatial import rigid_matrix
    geometry = VehicleGeometry(**declaration["vehicle_geometry"])
    policy = dict(STEERING_RESPONSE_POLICY)
    observations, samples, groups, errors, actual_rates = {}, [], {}, [], []
    last_wheel = None
    logical_targets = {}
    for row in rows:
        observation = row.get("observation")
        if observation is None:
            continue
        key = observation["source"]["world_frame"]
        observations[key] = observation
        if row.get("kind") != "measurement" or row.get("stage") != "tracking":
            continue
        audit = row["proposal_audit"]
        signal = audit["calibration_steering_signal"]
        physical = observation["vehicle"].get("physical_wheel_steer_angle_deg")
        if not isinstance(physical,Mapping) or set(physical)!={"front_left","front_right","rear_left","rear_right"}:
            raise ContractError("steering response requires all four actual next-frame physical wheel measurements")
        fl,fr,rl,rr = [-math.radians(finite(physical[name],"actual wheel angle"))
                      for name in ("front_left","front_right","rear_left","rear_right")]
        if max(abs(rl),abs(rr))>math.radians(.1) or max(abs(fl),abs(fr))>=math.pi/2:
            raise ContractError("physical wheel configuration is outside the measured front-steer bicycle")
        wheel = 0. if max(abs(fl),abs(fr))<1e-8 else math.atan(2/(1/math.tan(fl)+1/math.tan(fr))) if fl*fr>0 else None
        stamp = FrameStamp(**observation["source"])
        if wheel is not None and last_wheel is not None:
            actual_rates.append((wheel-last_wheel[1])/(stamp.world_elapsed_s-last_wheel[0]))
        if wheel is not None:
            last_wheel = (stamp.world_elapsed_s,wheel)
        target = audit["calibration_target_steering_rad"]
        logical_targets[signal["control_tick"]] = target
        error = None if wheel is None else wheel-target
        if error is not None:
            errors.append(error)
        evidence = {"source_frame":key,"target_steering_rad":target,"actual_wheel_delta_rad":wheel,
            "target_error_rad":error,"signal_kind":signal["kind"],"signal_name":signal["name"]}
        before = observations.get(audit["control_frame"]["world_frame"])
        steady = signal["kind"]=="steady_hold" and signal["elapsed_segment_ticks"]>=policy["hold_settle_ticks"]
        if steady and before is not None:
            a,b = before["vehicle"],observation["vehicle"]
            ma,mb = rigid_matrix(a["pose"]["matrix"]),rigid_matrix(b["pose"]["matrix"])
            pa,pb = transform_point(ma,a["bounding_box"]["center_actor_m"]),transform_point(mb,b["bounding_box"]["center_actor_m"])
            dt = stamp.world_elapsed_s-before["source"]["world_elapsed_s"]
            dx,dy = pb[0]-pa[0],pa[1]-pb[1]
            speed = math.hypot(dx,dy)/dt
            ha,hb = -math.atan2(ma[1][0],ma[0][0]),-math.atan2(mb[1][0],mb[0][0])
            wrap = lambda value:(value+math.pi)%(2*math.pi)-math.pi
            turn = wrap(hb-ha)
            beta = wrap(math.atan2(dy,dx)-(ha+.5*turn))
            evidence.update(interval_speed_mps=speed,geometric_center_beta_rad=beta,
                beta_semantics="geometric_center_velocity_angle_not_tire_slip")
            if speed>=policy["minimum_moving_speed_mps"]:
                if wheel is None or abs(math.cos(beta))<.1:
                    raise ContractError("stable moving steering lacks a valid physical wheel/centre measurement")
                yaw_delta = math.atan(geometry.wheelbase_m*(turn/dt)/(speed*math.cos(beta)))
                beta_delta = math.atan(geometry.wheelbase_m/geometry.rear_axle_to_center_m*math.tan(beta))
                expected_beta = math.atan(geometry.rear_axle_to_center_m/geometry.wheelbase_m*math.tan(wheel))
                level = signal["physical_delta_peak_rad"]
                group = (level,"left" if target>0 else "right")
                evidence.update(center_yaw_delta_rad=yaw_delta,center_beta_delta_rad=beta_delta,
                    center_yaw_wheel_error_rad=yaw_delta-wheel,center_beta_wheel_error_rad=beta_delta-wheel,
                    expected_geometric_center_beta_rad=expected_beta,geometric_center_beta_residual_rad=wrap(beta-expected_beta),
                    steady_group=str(group))
                groups.setdefault(group,[]).append(evidence)
        samples.append(evidence)
    coverage, good_coverage, good_tracking, good_motion = {}, True, True, True
    for level in declaration["steering_peak_levels_rad"]:
        for direction in ("left","right"):
            group = groups.get((level,direction),[])
            error = _summary([v["target_error_rad"] for v in group])
            yaw = _summary([v["center_yaw_wheel_error_rad"] for v in group])
            beta = _summary([v["geometric_center_beta_residual_rad"] for v in group])
            inverse_beta = _summary([v["center_beta_wheel_error_rad"] for v in group])
            coverage[str(level)+":"+direction] = {"samples":len(group),"wheel_target_error_rad":error,
                "center_yaw_wheel_error_rad":yaw,"geometric_center_beta_residual_rad":beta,
                "legacy_center_beta_inferred_delta_wheel_error_rad":inverse_beta}
            good_coverage &= len(group)>=policy["minimum_samples_per_level_direction"]
            good_tracking &= bool(error["rms"] is not None and error["rms"]<=policy["wheel_target_rmse_max_rad"]
                                  and error["max"]<=policy["wheel_target_error_max_rad"])
            good_motion &= bool(yaw["rms"] is not None and beta["rms"] is not None
                and yaw["rms"]<=policy["center_yaw_wheel_rmse_max_rad"]
                and beta["rms"]<=policy["geometric_center_beta_residual_rmse_max_rad"])
    ordered = sorted(logical_targets.items())
    target_rates = [(b[1]-a[1])/((b[0]-a[0])/declaration["world_hz"])
                    for a,b in zip(ordered,ordered[1:])]
    rate_valid = all(abs(rate)<=declaration["maximum_steering_rate_radps"]+1e-9 for rate in target_rates)
    return {"steering_level_direction_coverage":bool(good_coverage),
            "steering_actual_target_tracking":bool(good_tracking),
            "steering_center_wheel_consistency":bool(good_motion),"steering_target_program_rate":rate_valid}, {
        "policy":policy,"groups":coverage,"all_signal_wheel_target_error_rad":_summary(errors),
        "actual_wheel_rate_radps":_summary(actual_rates),"logical_target_rate_radps":_summary(target_rates),
        "target_rate_clock":"unique_held_MPC_control_ticks;actual_20Hz_wheel_response_reported_separately",
        "sample_evidence":samples,
        "limits":"actual response at captured speeds/targets only;not a paper trajectory or formal score"}


def _normal_moving_deceleration_summary(observations, version):
    policy = _RESPONSE_POLICIES[version]
    moving = [entry for entry in observations if entry["before_feedback"] is not None
        and entry["before_feedback"].speed_mps >= policy["normal_moving_acceleration_domain_min_speed_mps"]]
    signed = [entry["deceleration"] for entry in moving if entry["deceleration"] is not None]
    positive = [value for value in signed if value > 0.]
    mean_values = signed if policy.get("include_reacceleration_in_normal_mean", False) else positive
    return {"normal_moving_response_required": bool(moving),
        "normal_moving_deceleration_samples": len(positive),
        "normal_moving_mean_deceleration_mps2": sum(mean_values)/len(mean_values) if mean_values else None}


def _actual_terminal_stops(samples, criteria):
    """Inspect the whole zero-goal episode; later stability cannot erase bounce."""
    episodes, current = [], None
    for entry in samples:
        goal, feedback = entry["independent_goal_speed_mps"], entry["feedback"]
        if goal is None or goal > 0:
            if current is not None:
                episodes.append(current)
                current = None
            continue
        if current is None:
            current = {"phase": entry["phase"], "first_near_stop_frame": None,
                "positive_throttle_relaunch_frames": [], "observed_relaunch_frames": [],
                "maximum_stable_samples": 0, "maximum_stable_span_s": 0.,
                "min_endpoint_speed_mps": math.inf, "min_signed_interval_speed_mps": math.inf,
                "_stable_start": None, "_stable_count": 0}
        if feedback is None:
            continue
        actual = entry["observation"]["vehicle"]["reported_control"]
        frame, now = feedback.stamp.world_frame, feedback.stamp.episode_time_s
        interval = feedback.observed_interval_forward_speed_mps
        if (current["first_near_stop_frame"] is None and actual["brake"] > 0.
                and feedback.speed_mps <= criteria.max_hold_speed_mps):
            current["first_near_stop_frame"] = frame
        if current["first_near_stop_frame"] is not None:
            if actual["throttle"] > 0.:
                current["positive_throttle_relaunch_frames"].append(frame)
            if (feedback.speed_mps > criteria.max_hold_speed_mps and interval > criteria.max_hold_speed_mps
                    and feedback.speed_mps > current["min_endpoint_speed_mps"]
                    and interval > current["min_signed_interval_speed_mps"]):
                current["observed_relaunch_frames"].append(frame)
            current["min_endpoint_speed_mps"] = min(current["min_endpoint_speed_mps"], feedback.speed_mps)
            current["min_signed_interval_speed_mps"] = min(current["min_signed_interval_speed_mps"], interval)
            stable = (feedback.speed_mps <= criteria.max_hold_speed_mps
                and abs(interval) <= criteria.max_hold_speed_mps and actual["throttle"] == 0.)
            if stable:
                current["_stable_start"] = now if current["_stable_start"] is None else current["_stable_start"]
                current["_stable_count"] += 1
                current["maximum_stable_samples"] = max(current["maximum_stable_samples"], current["_stable_count"])
                current["maximum_stable_span_s"] = max(current["maximum_stable_span_s"], now-current["_stable_start"])
            else:
                current["_stable_start"], current["_stable_count"] = None, 0
    if current is not None:
        episodes.append(current)
    result = {}
    for episode in episodes:
        phase = episode["phase"]
        if phase not in ("service_brake", "final_brake"):
            continue
        if phase in result:
            raise ContractError("actual stop verification found repeated zero-target episodes for one braking phase")
        for key in ("_stable_start", "_stable_count"):
            episode.pop(key)
        for key in ("min_endpoint_speed_mps", "min_signed_interval_speed_mps"):
            if not math.isfinite(episode[key]):
                episode[key] = None
        episode["stable_terminal_stop"] = (episode["first_near_stop_frame"] is not None
            and episode["maximum_stable_samples"] >= criteria.min_phase_samples
            and episode["maximum_stable_span_s"]+1e-6 >= criteria.min_hold_seconds)
        episode["no_zero_target_relaunch"] = (episode["first_near_stop_frame"] is not None
            and not episode["positive_throttle_relaunch_frames"] and not episode["observed_relaunch_frames"])
        result[phase] = episode
    return result


def analyze_calibration_records(records, *, mode, completed, criteria=None, tracking_protocol=None,
                                response_policy_version=LEGACY_RESPONSE_POLICY_VERSION,
                                execution_controller=None,execution_controller_sha256=None):
    """Apply explicit development checks; never declare full physical validation."""
    if mode not in ("probe", "tracking") or type(completed) is not bool:
        raise ContractError("mode and completed must explicitly identify the calibration run")
    criteria = criteria if criteria is not None else CalibrationCriteria()
    if not isinstance(criteria, CalibrationCriteria):
        raise ContractError("invalid calibration criteria")
    if response_policy_version != LEGACY_RESPONSE_POLICY_VERSION and response_policy_version not in _RESPONSE_POLICIES:
        raise ContractError("unknown frozen calibration response policy")
    controller=_analysis_controller(execution_controller,execution_controller_sha256)
    from .calibration_protocols import LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE
    if isinstance(tracking_protocol, Mapping) and tracking_protocol.get("profile") == LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE:
        if mode != "tracking":
            raise ContractError("low-creep tracking diagnostic cannot label a different calibration mode")
        from .low_creep_analysis import analyze_low_creep_records
        return analyze_low_creep_records(records, completed=completed, criteria=criteria,
            declaration=tracking_protocol, response_policy_version=response_policy_version,
            execution_controller=execution_controller,execution_controller_sha256=execution_controller_sha256)
    current_policy = response_policy_version in _RESPONSE_POLICIES
    policy = _RESPONSE_POLICIES.get(response_policy_version)
    try:
        rows = list(records)
        samples, errors, counts, acknowledged, bounded, identity, monitoring, event_coverage = _collect(rows, mode, criteria,
            execution_controller=controller)
        declared = None
        from .calibration_protocols import STEERING_TRACKING_PROFILES
        if tracking_protocol is None and any(isinstance(row.get("proposal_audit"),Mapping)
                and row["proposal_audit"].get("calibration_tracking_profile") in STEERING_TRACKING_PROFILES for row in rows):
            raise ContractError("steering response cannot be accepted without its frozen tracking protocol")
        if tracking_protocol is not None:
            if mode != "tracking":
                raise ContractError("a tracking protocol cannot label a different calibration mode")
            declared = _tracking_declaration_evidence(rows, tracking_protocol)
        if current_policy:
            if mode != "tracking" or tracking_protocol is None:
                raise ContractError("actual terminal verification requires a frozen owned tracking protocol")
            for row in rows:
                audit = row.get("proposal_audit")
                if audit is not None and (audit.get("calibration_response_policy_version") != response_policy_version
                        or audit.get("calibration_response_policy_sha256") != response_policy_sha256(response_policy_version)):
                    raise ContractError("tracking source does not bind the frozen actual terminal response policy")
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ContractError("calibration journal has missing or malformed fields") from exc
    checks = {"measurements_present": bool(samples), "protocol_completed": completed and counts["failures"] == 0,
              "control_acknowledged": acknowledged, "within_recorded_bounds": bounded,
              "no_recorded_collision": counts["collision"] == 0, "no_recorded_offroad": counts["offroad"] == 0,
              "events_classified": counts["unclassified_events"] == 0,
              "monitoring_coverage": monitoring, "event_frame_coverage": event_coverage}
    if declared is not None:
        checks["frozen_tracking_protocol_completed"] = declared["complete"]
    phases, metrics = {}, {"journal_rows": len(rows), "measurements": len(samples), "events": counts,
                          "tracking_speed_error_mps": _summary(errors),
                          "calibration_goal_speed_error_mps": _summary(
                              [entry["goal_error"] for entry in samples if entry["goal_error"] is not None]), "phases": {}}
    for index, entry in enumerate(samples):
        if entry["feedback"] is not None:
            phases.setdefault(entry["phase"], []).append((index, entry))
    for phase, entries in phases.items():
        observations = [entry for _, entry in entries]
        first, last = observations[0], observations[-1]
        feedbacks = [entry["feedback"] for entry in observations]
        span = feedbacks[-1].stamp.episode_time_s-feedbacks[0].stamp.episode_time_s
        before = first["before_feedback"]
        progress = None if before is None else sum((b-a)*direction for a, b, direction in zip(
            before.position_xy_m, feedbacks[-1].position_xy_m, (math.cos(before.heading_rad), math.sin(before.heading_rad))))
        signed_decelerations = [entry["deceleration"] for entry in observations if entry["deceleration"] is not None]
        decelerations = ([value for value in signed_decelerations if value > 0.] if current_policy else signed_decelerations)
        terminal_errors = [abs(entry["goal_error"]) for entry in observations[-criteria.min_phase_samples:]
                           if entry["goal_error"] is not None]
        metrics["phases"][phase] = {"samples": len(entries), "measured_span_s": span,
            "contiguous": all(b[0] == a[0]+1 for a, b in zip(entries, entries[1:])),
            "maximum_speed_mps": max(f.speed_mps for f in feedbacks), "final_speed_mps": feedbacks[-1].speed_mps,
            "start_speed_mps": before.speed_mps if before else None, "forward_progress_m": progress,
            "deceleration_samples": len(decelerations),
            "terminal_target_error_samples": len(terminal_errors),
            "terminal_target_mean_abs_error_mps": finite(sum(terminal_errors)/len(terminal_errors), "terminal_error")
                if terminal_errors else None,
            "mean_deceleration_mps2": finite(sum(decelerations)/len(decelerations), "mean_deceleration") if decelerations else None}
        if current_policy:
            info = metrics["phases"][phase]
            info.update(_normal_moving_deceleration_summary(observations, response_policy_version))
            actual = [(entry["feedback"].acceleration_time_s, -sum(a*d for a,d in zip(
                entry["feedback"].acceleration_xy_mps2, (math.cos(entry["before_feedback"].heading_rad),
                math.sin(entry["before_feedback"].heading_rad))))) for entry in observations if entry["before_feedback"] is not None]
            jerks = [abs((b[1]-a[1])/(b[0]-a[0])) for a,b in zip(actual,actual[1:]) if b[0]>a[0]]
            info.update(signed_deceleration_samples=signed_decelerations,
                nonpositive_deceleration_samples_not_counted=sum(value <= 0. for value in signed_decelerations),
                maximum_actual_center_deceleration_mps2=max([0.]+[value for _,value in actual]),
                maximum_actual_center_jerk_mps3=max([0.]+jerks))
    if mode == "tracking":
        required = ("launch", "service_brake", "hold", "restart", "final_brake", "final_hold")
        checks["phase_order"] = (all(phase in phases for phase in required)
            and all(metrics["phases"][phase]["contiguous"] for phase in required)
            and all(phases[a][-1][0] < phases[b][0][0] for a, b in zip(required, required[1:])))
        for phase in ("launch", "restart"):
            info = metrics["phases"].get(phase, {})
            positive_samples = sum(entry["planned_a"] is not None and entry["planned_a"] > 0
                                   for _, entry in phases.get(phase, []))
            checks[phase+"_response"] = bool(info and info["samples"] >= criteria.min_phase_samples
                and info["start_speed_mps"] is not None and info["start_speed_mps"] <= criteria.max_hold_speed_mps
                and info["maximum_speed_mps"] >= criteria.min_launch_speed_mps
                and info["forward_progress_m"] is not None and info["forward_progress_m"] >= criteria.min_launch_progress_m
                and positive_samples >= criteria.min_phase_samples)
        for phase in ("launch", "restart", "drive"):
            if phase == "drive" and phase not in phases:
                continue
            info = metrics["phases"].get(phase, {})
            checks[phase+"_target_reached"] = bool(info
                and info["terminal_target_error_samples"] >= criteria.min_phase_samples
                and info["terminal_target_mean_abs_error_mps"] <= criteria.max_terminal_target_error_mps)
        for phase in ("hold", "final_hold"):
            info = metrics["phases"].get(phase, {})
            checks[phase+"_stationary"] = bool(info and info["samples"] >= criteria.min_phase_samples
                and info["contiguous"]
                and info["measured_span_s"]+1e-6 >= criteria.min_hold_seconds
                and info["maximum_speed_mps"] <= criteria.max_hold_speed_mps)
        for phase in ("service_brake", "final_brake"):
            info = metrics["phases"].get(phase, {})
            if current_policy:
                terminal = _actual_terminal_stops(samples, criteria).get(phase, {})
                moving = bool(info and (not info["normal_moving_response_required"] or (
                    info["normal_moving_deceleration_samples"] >= criteria.min_phase_samples
                    and info["normal_moving_mean_deceleration_mps2"] >= criteria.min_deceleration_mps2)))
                checks[phase+"_normal_moving_response"] = moving
                checks[phase+"_actual_terminal_stability"] = terminal.get("stable_terminal_stop", False)
                checks[phase+"_no_zero_target_relaunch"] = terminal.get("no_zero_target_relaunch", False)
                checks[phase+"_response"] = moving and checks[phase+"_actual_terminal_stability"] and checks[phase+"_no_zero_target_relaunch"]
                info["actual_terminal_stop"] = terminal
            else:
                checks[phase+"_response"] = bool(info and info["deceleration_samples"] >= criteria.min_phase_samples
                    and info["mean_deceleration_mps2"] >= criteria.min_deceleration_mps2)
        error = metrics["tracking_speed_error_mps"]
        checks["tracking_error"] = (error["rms"] is not None and error["rms"] <= criteria.max_tracking_rmse_mps
                                    and error["max"] <= criteria.max_tracking_error_mps)
        checks["final_measured_hold"] = bool(samples and samples[-1]["phase"] == "final_hold")
        if tracking_protocol is not None and tracking_protocol["profile"] in STEERING_TRACKING_PROFILES:
            steering_checks,steering_metrics = _steering_response(rows,tracking_protocol)
            checks.update(steering_checks)
            metrics["steering_response"] = steering_metrics
    available = bool(samples) and completed
    accepted = mode == "tracking" and available and all(checks.values())
    probe_quality = all(value for key, value in checks.items() if key != "monitoring_coverage")
    status = ("incomplete" if not available else "response_checks_passed" if accepted else
              "probe_data_available" if mode == "probe" and probe_quality else "response_checks_failed")
    result = {"schema_version": "fail2drive-calibration-analysis-2.0", "mode": mode, "status": status,
            "response_checks_passed": accepted, "actuation_calibrated": False, "formal_evaluation_ready": False,
            "criteria": asdict(criteria), "checks": checks, "metrics": metrics, "source_identity": identity,
            "reasons": [key for key, value in checks.items() if not value],
            "limitations": ["absence of recorded collision/offroad events is not proof of monitoring coverage",
                            "development response thresholds are not a validated actuator model or official score",
                            "terminal commands without a following measurement cannot prove stationary response"]}
    if current_policy:
        result.update(response_policy_version=response_policy_version, response_policy=dict(policy),
            terminal_response_model="nonlinear_termination_not_continuous_acceleration_claim",
            terminal_physics_nonlinearity_retained_not_calibrated=True,
            terminal_verification_scope="actual stable stop and no relaunch;not continuous low-speed acceleration matching")
    if declared is not None:
        result["frozen_tracking_protocol"] = declared
    if controller is not None and controller.forward_velocity_projection:
        result.update(motion_reference=controller.to_dict()['motion_reference'],
                      execution_controller_sha256=controller.sha256)
    return result
