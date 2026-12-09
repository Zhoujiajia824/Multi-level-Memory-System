"""Offline response checks for measured calibration journals, never a driving score.

Recompute geometric-center motion from raw frozen poses. A matching command
receipt, a terminal brake queued without a tick, or a completed input protocol
does not establish stationary response or a physically validated actuator map.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math

from .contracts import ContractError, finite, positive
from .execution_feedback import CausalFeedback
from .spatial import transform_point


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


def _collect(records, mode, criteria):
    samples, errors, counts = [], [], {"failures": 0, "collision": 0, "offroad": 0,
                                     "terminal_commands": 0, "unclassified_events": 0}
    estimator, previous, origin, identity = None, None, None, None
    ack_ok, bounds_ok, ticks = True, True, 0
    observed_frames, event_frames, monitors, terminal_monitor = [], [], [], None
    cleanup_seen = False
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
            estimator = CausalFeedback(hz)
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
        phase, planned_a, goal_error = row.get("segment", "warmup"), None, None
        if mode == "tracking" and row.get("stage") != "warmup":
            audit = row["proposal_audit"]
            phase = audit["calibration_phase"]
            if phase not in ("launch", "drive", "service_brake", "hold", "restart", "final_brake", "final_hold"):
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
                          and sum(v*d for v, d in zip(feedback.velocity_xy_mps,
                              (math.cos(feedback.heading_rad), math.sin(feedback.heading_rad)))) >= -.1)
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
                 "before_feedback": prior_feedback, "deceleration": deceleration, "goal_error": goal_error}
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


def analyze_calibration_records(records, *, mode, completed, criteria=None):
    """Apply explicit development checks; never declare full physical validation."""
    if mode not in ("probe", "tracking") or type(completed) is not bool:
        raise ContractError("mode and completed must explicitly identify the calibration run")
    criteria = criteria if criteria is not None else CalibrationCriteria()
    if not isinstance(criteria, CalibrationCriteria):
        raise ContractError("invalid calibration criteria")
    try:
        rows = list(records)
        samples, errors, counts, acknowledged, bounded, identity, monitoring, event_coverage = _collect(rows, mode, criteria)
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ContractError("calibration journal has missing or malformed fields") from exc
    checks = {"measurements_present": bool(samples), "protocol_completed": completed and counts["failures"] == 0,
              "control_acknowledged": acknowledged, "within_recorded_bounds": bounded,
              "no_recorded_collision": counts["collision"] == 0, "no_recorded_offroad": counts["offroad"] == 0,
              "events_classified": counts["unclassified_events"] == 0,
              "monitoring_coverage": monitoring, "event_frame_coverage": event_coverage}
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
        decelerations = [entry["deceleration"] for entry in observations if entry["deceleration"] is not None]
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
            checks[phase+"_response"] = bool(info and info["deceleration_samples"] >= criteria.min_phase_samples
                and info["mean_deceleration_mps2"] >= criteria.min_deceleration_mps2)
        error = metrics["tracking_speed_error_mps"]
        checks["tracking_error"] = (error["rms"] is not None and error["rms"] <= criteria.max_tracking_rmse_mps
                                    and error["max"] <= criteria.max_tracking_error_mps)
        checks["final_measured_hold"] = bool(samples and samples[-1]["phase"] == "final_hold")
    available = bool(samples) and completed
    accepted = mode == "tracking" and available and all(checks.values())
    probe_quality = all(value for key, value in checks.items() if key != "monitoring_coverage")
    status = ("incomplete" if not available else "response_checks_passed" if accepted else
              "probe_data_available" if mode == "probe" and probe_quality else "response_checks_failed")
    return {"schema_version": "fail2drive-calibration-analysis-2.0", "mode": mode, "status": status,
            "response_checks_passed": accepted, "actuation_calibrated": False, "formal_evaluation_ready": False,
            "criteria": asdict(criteria), "checks": checks, "metrics": metrics, "source_identity": identity,
            "reasons": [key for key, value in checks.items() if not value],
            "limitations": ["absence of recorded collision/offroad events is not proof of monitoring coverage",
                            "development response thresholds are not a validated actuator model or official score",
                            "terminal commands without a following measurement cannot prove stationary response"]}
