"""Finite, explicitly owned actuator probes; never an evaluation planner.

The caller owns an already configured dedicated world and the vehicle. This
module neither creates/destroys actors nor changes world settings. It applies
known probe inputs, advances exactly one tick per input, and verifies the next
snapshot's reported control. Completion is not a physical calibration result.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

from .contracts import ContractError, finite, positive
from .execution_feedback import CausalFeedback, INTERVAL_METHOD
from .execution import TrajectoryFollower
from .observation import read_vehicle_observation

PURPOSE = "actuator_calibration_not_evaluation"


@dataclass(frozen=True)
class ProbeSegment:
    label: str
    ticks: int
    throttle: float
    brake: float
    steer: float = 0.
    until_speed_mps: float | None = None
    fit_role: str = "legacy"
    entry_speed_range_mps: tuple[float, float] | None = None
    speed_ceiling_mps: float | None = None
    speed_floor_mps: float | None = None

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip():
            raise ContractError("probe segment needs a label")
        if type(self.ticks) is not int or not 1 <= self.ticks <= 600:
            raise ContractError("probe segment must contain 1..600 ticks")
        for name in ("throttle", "brake", "steer"):
            object.__setattr__(self, name, finite(getattr(self, name), name))
        steering_bound = .55 if self.fit_role == "steering_response" else .2
        if not 0 <= self.throttle <= .5 or not 0 <= self.brake <= 1 or abs(self.steer) > steering_bound:
            raise ContractError("probe pedal or steering exceeds the bounded calibration envelope")
        if self.throttle > 0 and self.brake > 0:
            raise ContractError("probe cannot request simultaneous throttle and brake")
        if self.fit_role not in ("legacy", "identification", "transition", "stop_response", "steering_response", "pedal_diagnostic"):
            raise ContractError("unknown probe fitting role")
        if self.entry_speed_range_mps is not None:
            try:
                interval = tuple(finite(v, "entry_speed_range_mps") for v in self.entry_speed_range_mps)
            except TypeError as exc:
                raise ContractError("entry speed range must contain two finite speeds") from exc
            if len(interval) != 2 or not 0 <= interval[0] < interval[1] or self.fit_role not in ("identification", "pedal_diagnostic"):
                raise ContractError("entry speed range requires a positive ordered identification or diagnostic domain")
            object.__setattr__(self, "entry_speed_range_mps", interval)
        if self.speed_ceiling_mps is not None:
            ceiling = positive(self.speed_ceiling_mps, "speed_ceiling_mps")
            if not self.throttle or self.steer or self.until_speed_mps is not None:
                raise ContractError("speed ceiling requires a straight fixed throttle pulse without a speed target")
            object.__setattr__(self, "speed_ceiling_mps", ceiling)
        if self.speed_floor_mps is not None:
            floor = positive(self.speed_floor_mps, "speed_floor_mps")
            if self.throttle or self.steer or self.until_speed_mps is not None or self.fit_role not in ("identification", "pedal_diagnostic"):
                raise ContractError("speed floor requires a straight fixed coast/brake identification or diagnostic pulse")
            object.__setattr__(self, "speed_floor_mps", floor)
        if self.until_speed_mps is not None:
            target = finite(self.until_speed_mps, "until_speed_mps")
            if target < 0 or self.steer or not (self.throttle > 0 or self.brake > 0):
                raise ContractError("speed-ended probes require nonnegative speed and one straight pedal input")
            if self.throttle > 0 and target == 0:
                raise ContractError("accelerating probe needs a positive target speed")
            object.__setattr__(self, "until_speed_mps", target)


def _probe_target_reached(segment, speed):
    if segment.until_speed_mps is None or speed is None:
        return False
    return speed >= segment.until_speed_mps if segment.throttle > 0 else speed <= segment.until_speed_mps


def _request(throttle, brake, steer):
    return {"throttle": throttle, "brake": brake, "steer": steer, "hand_brake": False,
            "reverse": False, "manual_gear_shift": False, "gear": 0}


def _matches(requested, actual):
    try:
        getter = actual.__getitem__ if isinstance(actual, Mapping) else lambda key: getattr(actual, key)
        return (all(abs(finite(getter(k), "reported_control." + k) - requested[k]) <= 1e-6
                    for k in ("throttle", "brake", "steer"))
                and all(type(getter(k)) is bool and getter(k) == requested[k]
                        for k in ("hand_brake", "reverse", "manual_gear_shift")))
    except (KeyError, AttributeError, TypeError):
        return False


def _submit(vehicle, command, submit_control):
    """Submit without ticking; only the later frozen state is physical ACK.

    None is the explicitly labelled legacy path for SDK-independent fixtures.
    The real session must inject its synchronous no-tick submission barrier.
    """
    if submit_control is None:
        vehicle.apply_control(command)
        return {"method": "legacy_async_vehicle_apply_control", "synchronous_submission": False,
                "physics_acknowledged": False}
    receipt = submit_control(command)
    if not isinstance(receipt, dict):
        raise ContractError("control submitter must return a submission receipt dictionary")
    return deepcopy(receipt)


def _submission_evidence(submit_control):
    """Preserve the failed attempt before a cleanup submission replaces it."""
    try:
        return deepcopy(getattr(submit_control, "last_submission", None))
    except BaseException as exc:
        return {"evidence_error_type": type(exc).__name__, "evidence_error": str(exc)}


def run_actuator_probe(world, vehicle, *, segments, control_factory, episode_id,
                       episode_start_elapsed_s, client_version, server_version, record_callback,
                       exclusive_world=False, world_hz=20, speed_limit_mps=5., distance_limit_m=80.,
                       wheel_locations=None, submit_control=None, probe_protocol=None):
    """Run a finite development probe and retain actual next-frame evidence.

    The overall protocol is capped at 600 physical ticks; only the explicitly
    frozen high-speed direct-pedal profile permits up to1200 ticks, and the
    repeated low-speed throttle/coast diagnostic permits up to900. Speed-ended inputs
    remain constant until three consecutive measured feedbacks meet the target
    or their finite tick cap expires; an already-reached target is skipped.
    An initial brake-only
    period warms the causal estimator; a final brake-only period is mandatory.
    Failure queues full brake without an extra tick, records that it remains
    UNACKNOWLEDGED, then re-raises. World settings and the actor are never
    restored/destroyed here; the caller still owns cleanup and the paused world.
    Real SDK sessions supply submit_control; None retains a labelled legacy
    asynchronous path solely for existing offline fixtures.
    """
    if exclusive_world is not True:
        raise ContractError("probe requires explicit ownership of a dedicated exclusive world")
    if type(world_hz) is not int or world_hz < 1:
        raise ContractError("world_hz must be a positive integer")
    step = 1 / positive(world_hz, "world_hz")
    positive(step, "physical_step_s")
    speed_limit, distance_limit = positive(speed_limit_mps, "speed_limit_mps"), positive(distance_limit_m, "distance_limit_m")
    if not callable(control_factory) or not callable(record_callback):
        raise ContractError("control_factory and record_callback are required")
    if submit_control is not None and not callable(submit_control):
        raise ContractError("submit_control must be callable when explicitly provided")
    try:
        protocol = tuple(segments)
    except TypeError as exc:
        raise ContractError("probe segments must be an explicit finite sequence") from exc
    if not protocol or any(not isinstance(s, ProbeSegment) for s in protocol):
        raise ContractError("probe segments must be nonempty validated ProbeSegment objects")
    maximum_ticks = 600
    if probe_protocol is not None:
        from .calibration_protocols import (HIGH_SPEED_PROBE_PROFILE,
            LOW_SPEED_THROTTLE_COAST_DIAGNOSTIC_PROFILE, validate_probe_protocol)
        probe_protocol = validate_probe_protocol(probe_protocol, protocol, world_hz=world_hz)
        if probe_protocol["profile"] == HIGH_SPEED_PROBE_PROFILE:
            maximum_ticks = 1200
            if speed_limit > 10. or distance_limit > 250.:
                raise ContractError("high-speed direct-pedal probe is bounded to10m/s and250m")
        elif probe_protocol["profile"] == LOW_SPEED_THROTTLE_COAST_DIAGNOSTIC_PROFILE:
            maximum_ticks = 900
            if speed_limit > 3. or distance_limit > 80.:
                raise ContractError("low-speed throttle/coast diagnostic is bounded to3m/s and80m")
    elif any(segment.fit_role != "legacy" for segment in protocol):
        raise ContractError("non-legacy fitting roles require a complete declared probe protocol")
    if sum(s.ticks for s in protocol) > maximum_ticks:
        raise ContractError(f"complete probe protocol cannot exceed {maximum_ticks} physical ticks")
    first, last = protocol[0], protocol[-1]
    if first.throttle or first.steer or first.brake < .3 or first.ticks < 3 or first.until_speed_mps is not None:
        raise ContractError("first segment must provide at least three straight brake-only warmup ticks")
    if last.throttle or last.steer or last.brake < .3 or last.until_speed_mps is not None:
        raise ContractError("last segment must provide straight brake-only hold")
    if type(vehicle.id) is not int or vehicle.id <= 0:
        raise ContractError("probe vehicle identity is invalid")
    if vehicle.get_world().id != world.id:
        raise ContractError("probe vehicle belongs to another world epoch")
    actors = tuple(world.get_actors())
    traffic = [a for a in actors if a.type_id.startswith("vehicle.")]
    if len(traffic) != 1 or traffic[0].id != vehicle.id or any(
            a.type_id.startswith("walker.pedestrian.") for a in actors):
        raise ContractError("dedicated probe world must contain only the requested vehicle and no pedestrians")
    settings = world.get_settings()
    if settings.synchronous_mode is not True or not math.isclose(
            positive(settings.fixed_delta_seconds, "fixed_delta_seconds"), step, rel_tol=0, abs_tol=1e-12):
        raise ContractError("probe world is not configured for the requested synchronous step")
    prepared = []
    for segment in protocol:
        if segment.until_speed_mps is not None and segment.until_speed_mps >= speed_limit:
            raise ContractError("probe speed target must stay below its hard speed bound")
        if segment.speed_ceiling_mps is not None and segment.speed_ceiling_mps >= speed_limit:
            raise ContractError("probe speed ceiling must stay below its hard speed bound")
        if segment.speed_floor_mps is not None and segment.speed_floor_mps >= speed_limit:
            raise ContractError("probe speed floor must stay below its hard speed bound")
        if segment.entry_speed_range_mps is not None and segment.entry_speed_range_mps[1] >= speed_limit:
            raise ContractError("probe entry domain must stay below its hard speed bound")
        requested = _request(segment.throttle, segment.brake, segment.steer)
        command = control_factory(**requested)
        if not _matches(requested, command):
            raise ContractError("control factory did not preserve requested physical probe fields")
        prepared.append((segment, requested, command))
    cleanup_request = _request(0., 1., 0.)
    cleanup_command = control_factory(**cleanup_request)
    if not _matches(cleanup_request, cleanup_command):
        raise ContractError("control factory cannot create the cleanup command")

    def read():
        keywords = dict(episode_id=episode_id, episode_start_elapsed_s=episode_start_elapsed_s,
                        client_version=client_version, server_version=server_version)
        if wheel_locations is not None:
            keywords["wheel_locations"] = wheel_locations
        return read_vehicle_observation(world, vehicle.id, **keywords)

    def emit(row):
        record_callback(deepcopy(row))

    current = read()
    if current["world"]["settings"]["synchronous_mode"] is not True:
        raise ContractError("probe world lost synchronous ownership before execution")
    estimator = CausalFeedback(world_hz)
    feedback = estimator.update(current)
    initial = current
    start_position = tuple(current["vehicle"]["core_position_xy_m"])
    attempted_motion, ticks, tick_calls, max_speed, max_distance = False, 0, 0, 0., 0.
    last_requested, after = None, None
    last_tick_return_frame = None
    segment_outcomes = []
    try:
        emit({"purpose": PURPOSE, "kind": "initial_measurement", "requested": None,
              "source_before": None, "observation": current, "feedback": None,
              "applied_control_match": None, "bounds": None,
              **({"probe_protocol": probe_protocol} if probe_protocol is not None else {})})
        for segment_index, (segment, requested, command) in enumerate(prepared):
            initial_speed = feedback.speed_mps if feedback is not None else None
            outcome = {"index": segment_index, "label": segment.label, "executed_ticks": 0,
                       "max_ticks": segment.ticks, "target_speed_mps": segment.until_speed_mps,
                       "initial_speed_mps": initial_speed, "final_speed_mps": initial_speed,
                       "fit_role": segment.fit_role,
                       "entry_speed_range_mps": segment.entry_speed_range_mps,
                       "speed_ceiling_mps": segment.speed_ceiling_mps,
                       "speed_floor_mps": segment.speed_floor_mps, "outcome": None}
            segment_outcomes.append(outcome)
            if segment.entry_speed_range_mps is not None and (initial_speed is None or not
                    segment.entry_speed_range_mps[0] <= initial_speed <= segment.entry_speed_range_mps[1]):
                outcome["outcome"] = "entry_speed_outside_domain"
                continue
            if segment.speed_ceiling_mps is not None and initial_speed is not None and initial_speed >= segment.speed_ceiling_mps:
                outcome["outcome"] = "already_at_speed_ceiling"
                continue
            if _probe_target_reached(segment, initial_speed):
                outcome["outcome"] = "already_at_target"
                continue
            confirmations = 0
            for segment_tick in range(segment.ticks):
                before = current
                last_requested, after = requested, None
                attempted_motion = True  # RPC failure can still leave a transmitted command queued.
                submission_receipt = _submit(vehicle, command, submit_control)
                tick_calls += 1
                last_tick_return_frame = None
                tick_frame = world.tick()
                last_tick_return_frame = tick_frame
                ticks += 1
                after = read()
                source_before, source_after = before["source"], after["source"]
                frame_ok = (type(tick_frame) is int and tick_frame == source_after["world_frame"]
                            == source_before["world_frame"] + 1
                            and after["world"]["id"] == before["world"]["id"]
                            and math.isclose(source_after["world_elapsed_s"] - source_before["world_elapsed_s"],
                                             step, rel_tol=0, abs_tol=1e-6))
                matched = _matches(requested, after["vehicle"]["reported_control"])
                feedback = estimator.update(after) if frame_ok else None
                position = after["vehicle"]["core_position_xy_m"]
                distance = finite(math.hypot(*(position[i] - start_position[i] for i in range(2))), "displacement_m")
                speed = feedback.speed_mps if feedback is not None else None
                forward_speed = (finite(sum(feedback.velocity_xy_mps[i] * value for i, value in enumerate(
                    (math.cos(feedback.heading_rad), math.sin(feedback.heading_rad)))), "forward_speed_mps")
                                 if feedback is not None else None)
                observed_forward = feedback.observed_interval_forward_speed_mps if feedback is not None else None
                bounds = {"speed_mps": speed, "speed_limit_mps": speed_limit,
                          "displacement_m": distance, "distance_limit_m": distance_limit,
                          "forward_speed_mps": forward_speed,
                          "observed_interval_forward_speed_mps": observed_forward,
                          "reverse_evidence_method": INTERVAL_METHOD,
                          "speed_exceeded": speed is not None and speed > speed_limit,
                          "distance_exceeded": distance > distance_limit,
                          "reverse_motion": observed_forward is not None and observed_forward < -.1}
                current = after
                max_speed, max_distance = max(max_speed, speed or 0.), max(max_distance, distance)
                confirmations = (confirmations + 1 if frame_ok and matched
                                 and _probe_target_reached(segment, speed) else 0)
                reached = confirmations >= 3
                ceiling_reached = segment.speed_ceiling_mps is not None and speed is not None and speed >= segment.speed_ceiling_mps
                floor_reached = segment.speed_floor_mps is not None and speed is not None and speed <= segment.speed_floor_mps
                segment_exit = None
                if reached:
                    segment_exit = "target_reached"
                elif ceiling_reached:
                    segment_exit = "speed_ceiling_reached"
                elif floor_reached:
                    segment_exit = "speed_floor_reached"
                elif segment_tick+1 == segment.ticks:
                    segment_exit = "fixed_input_completed" if segment.until_speed_mps is None else "finite_cap_reached"
                outcome.update(executed_ticks=segment_tick+1, final_speed_mps=speed, outcome=segment_exit)
                emit({"purpose": PURPOSE, "kind": "measurement", "segment": segment.label,
                      "segment_index": segment_index, "segment_tick": segment_tick,
                      **({"probe_profile": probe_protocol["profile"], "fit_role": segment.fit_role}
                         if probe_protocol is not None else {}),
                      "speed_target_mps": segment.until_speed_mps, "speed_target_reached": reached,
                      "speed_target_confirmations": confirmations, "segment_exit": outcome["outcome"],
                      "physical_tick": ticks, "requested": requested,
                      "submission_receipt": submission_receipt,
                      "source_before": source_before, "observation": after,
                      "feedback": asdict(feedback) if feedback is not None else None,
                      "frame_binding_valid": frame_ok, "applied_control_match": matched, "bounds": bounds})
                if not frame_ok or not matched or any(bounds[k] for k in ("speed_exceeded", "distance_exceeded", "reverse_motion")):
                    violations = (["frame_binding"] if not frame_ok else []) + (["applied_control_acknowledgement"] if not matched else [])
                    violations += [key for key in ("speed_exceeded", "distance_exceeded", "reverse_motion") if bounds[key]]
                    raise ContractError("probe next-frame binding, applied-control acknowledgement or motion bound failed: "
                                        + ", ".join(violations))
                if after["world"]["settings"]["synchronous_mode"] is not True:
                    raise ContractError("probe lost synchronous world ownership")
                if reached or ceiling_reached or floor_reached:
                    break
        return {"purpose": PURPOSE, "status": "probe_completed", "physical_ticks": ticks,
                "tick_calls": tick_calls,
                "source_start": initial["source"], "source_end": current["source"],
                "max_speed_mps": max_speed, "max_displacement_m": max_distance,
                "final_speed_mps": feedback.speed_mps if feedback is not None else None,
                "stationary_at_end": feedback is not None and feedback.speed_mps <= .05,
                "segment_outcomes": segment_outcomes,
                "protocol_max_ticks": sum(segment.ticks for segment in protocol),
                "excitation_targets_reached": all(s["outcome"] not in
                    ("finite_cap_reached", "entry_speed_outside_domain", "already_at_speed_ceiling")
                    and not (s["fit_role"] == "identification" and s["executed_ticks"] == 0)
                    for s in segment_outcomes),
                "probe_profile": probe_protocol["profile"] if probe_protocol is not None else "undeclared_legacy",
                "motion_reference_verified": False, "actuation_calibrated": False}
    except BaseException as exc:
        failed_submission = _submission_evidence(submit_control)
        cleanup = {"requested": cleanup_request, "queued": False, "acknowledged": False,
                   "extra_ticks": 0, "submission_receipt": None}
        if attempted_motion:
            try:
                cleanup["submission_receipt"] = _submit(vehicle, cleanup_command, submit_control)
                cleanup["queued"] = True
            except BaseException as cleanup_exc:
                cleanup["error_type"], cleanup["error"] = type(cleanup_exc).__name__, str(cleanup_exc)
                cleanup["failed_submission"] = _submission_evidence(submit_control)
        try:
            emit({"purpose": PURPOSE, "kind": "failure", "error_type": type(exc).__name__, "error": str(exc),
                  "physical_ticks": ticks, "requested": last_requested, "observation": after,
                  "tick_calls": tick_calls, "physical_advance_unknown": after is None and tick_calls > ticks,
                  "last_tick_return_frame": last_tick_return_frame, "world_state_after_unavailable": after is None,
                  "last_known_source": current["source"], "segment_outcomes": segment_outcomes,
                  "failed_submission": failed_submission, "cleanup_command": cleanup})
        except BaseException:
            pass  # Preserve the original failure if the artifact sink itself fails.
        raise


def run_tracking_probe(world, vehicle, *, plan_provider, follower, steps, control_factory,
                       episode_id, episode_start_elapsed_s, client_version, server_version,
                       record_callback, exclusive_world=False, world_hz=20, speed_limit_mps=5.,
                       distance_limit_m=80., wheel_locations=None, submit_control=None):
    """Run a finite, actual request/feedback/receipt tracking calibration loop.

    The supplied provider is a calibration fixture or the real planner, never
    an implicit replacement policy. Four brake-only warmup ticks precede the
    requested 1..600 tracking ticks. Only the frozen high-speed narrow S test
    permits its exact780 tracking ticks, within a dedicated800-tick cap.
    A fresh follower is required so warmup
    cannot silently skip frames within an existing PI session. Completion queues
    a terminal brake without ticking, leaving the dedicated world synchronous
    and paused. It does not prove that brake was applied or that a moving car
    stopped. Caller owns settings restoration and vehicle destruction.
    Real sessions inject a synchronous no-tick submit_control barrier; None
    remains an explicitly labelled legacy path for offline fixtures only.
    """
    maximum_steps = 600
    from .calibration_protocols import (HIGH_SPEED_STEERING_PROFILES, LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE,
        TrackingSchedule, validate_tracking_protocol)
    if isinstance(plan_provider, TrackingSchedule) and plan_provider.profile in HIGH_SPEED_STEERING_PROFILES:
        if not isinstance(follower, TrajectoryFollower):
            raise ContractError("high-speed steering calibration requires its actual fresh follower")
        declared = validate_tracking_protocol(plan_provider.protocol, model=follower.model,
                                              geometry=plan_provider.geometry)
        if world_hz != declared["world_hz"] or steps != declared["protocol_max_ticks"]:
            raise ContractError("high-speed steering calibration must execute its exact frozen clock")
        maximum_steps = 800
    if exclusive_world is not True or type(steps) is not int or not 1 <= steps <= maximum_steps:
        raise ContractError("tracking probe requires exclusive ownership and 1..600 steps")
    if not callable(plan_provider) or not callable(record_callback) or not callable(control_factory):
        raise ContractError("tracking plan provider, artifact callback and control factory are required")
    if submit_control is not None and not callable(submit_control):
        raise ContractError("submit_control must be callable when explicitly provided")
    if not isinstance(follower, TrajectoryFollower) or (follower.world_id, follower.actor_id, follower.world_hz) != (
            world.id, vehicle.id, world_hz) or follower.model.vehicle_type_id != vehicle.type_id:
        raise ContractError("tracking follower differs from the world, vehicle or clock")
    if follower.pending is not None or follower.state.generation != 0 or follower.state.last_stamp is not None:
        raise ContractError("tracking calibration requires a fresh follower before warmup")
    if type(world_hz) is not int or world_hz < 1:
        raise ContractError("world_hz must be a positive integer")
    step = 1 / positive(world_hz, "world_hz")
    speed_limit, distance_limit = positive(speed_limit_mps, "speed_limit_mps"), positive(distance_limit_m, "distance_limit_m")
    if isinstance(plan_provider, TrackingSchedule) and plan_provider.profile == LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE:
        declared = validate_tracking_protocol(plan_provider.protocol, model=follower.model)
        if world_hz != 20 or steps != declared["protocol_max_ticks"]:
            raise ContractError("low-creep diagnostic must execute its exact frozen600-step20Hz clock")
        if speed_limit > 3. or distance_limit > 80.:
            raise ContractError("low-creep tracking diagnostic is bounded to3m/s and80m")
    projected=follower.velocity_pi is not None and follower.velocity_pi.forward_velocity_projection
    estimator = (CausalFeedback(world_hz,forward_only=True,planar_stop_acquisition=True)
        if getattr(follower.velocity_pi,'planar_stop_acquisition',False) else
        (CausalFeedback(world_hz,forward_only=True) if projected else CausalFeedback(world_hz)))
    latest = {"observation": None, "feedback": None, "initial": None}

    def emit(row):
        record_callback(deepcopy(row))

    def warmup_sink(row):
        row["stage"] = "warmup"
        emit(row)
        if row["kind"] in ("initial_measurement", "measurement") and row.get("frame_binding_valid", True):
            latest["observation"] = row["observation"]
            if latest["initial"] is None:
                latest["initial"] = row["observation"]
            latest["feedback"] = estimator.update(row["observation"])

    cleanup_request = _request(0., 1., 0.)
    cleanup_command = control_factory(**cleanup_request)
    if not _matches(cleanup_request, cleanup_command):
        raise ContractError("control factory cannot create the tracking cleanup command")
    # The lower-level probe checks exclusive traffic, configuration, the SDK
    # factory, initial observation and motion bounds before/through warmup.
    warmup = run_actuator_probe(
        world, vehicle, segments=(ProbeSegment("tracking_warmup", 4, 0., .4),),
        control_factory=control_factory, episode_id=episode_id, episode_start_elapsed_s=episode_start_elapsed_s,
        client_version=client_version, server_version=server_version, record_callback=warmup_sink,
        exclusive_world=exclusive_world, world_hz=world_hz, speed_limit_mps=speed_limit,
        distance_limit_m=distance_limit, wheel_locations=wheel_locations, submit_control=submit_control)
    current, feedback = latest["observation"], latest["feedback"]
    start = tuple(latest["initial"]["vehicle"]["core_position_xy_m"])
    ticks, calls = warmup["physical_ticks"], warmup["tick_calls"]
    max_speed, max_distance = warmup["max_speed_mps"], warmup["max_displacement_m"]
    requested, after, proposal = None, None, None
    last_tick_return_frame = None
    try:
        if feedback is None:
            raise ContractError("tracking warmup did not produce causal center feedback")
        for tracking_step in range(steps):
            before = current
            after = None
            packet = plan_provider(feedback)
            proposal = follower.propose(packet, feedback)
            requested = proposal.command.to_dict()
            command = control_factory(**requested)
            if not _matches(requested, command):
                raise ContractError("control factory changed the tracking proposal")
            submission_receipt = _submit(vehicle, command, submit_control)
            calls += 1
            last_tick_return_frame = None
            tick_frame = world.tick()
            last_tick_return_frame = tick_frame
            ticks += 1
            keywords = dict(episode_id=episode_id, episode_start_elapsed_s=episode_start_elapsed_s,
                            client_version=client_version, server_version=server_version)
            if wheel_locations is not None:
                keywords["wheel_locations"] = wheel_locations
            after = read_vehicle_observation(world, vehicle.id, **keywords)
            previous, actual = before["source"], after["source"]
            frame_ok = (type(tick_frame) is int and tick_frame == actual["world_frame"] == previous["world_frame"] + 1
                        and after["world"]["id"] == before["world"]["id"]
                        and math.isclose(actual["world_elapsed_s"] - previous["world_elapsed_s"], step, rel_tol=0, abs_tol=1e-6))
            next_feedback = estimator.update(after) if frame_ok else None
            distance = finite(math.dist(after["vehicle"]["core_position_xy_m"], start), "displacement_m")
            speed = next_feedback.speed_mps if next_feedback else None
            forward = (sum(next_feedback.velocity_xy_mps[i] * axis for i, axis in enumerate(
                (math.cos(next_feedback.heading_rad), math.sin(next_feedback.heading_rad)))) if next_feedback else None)
            observed_forward = next_feedback.observed_interval_forward_speed_mps if next_feedback is not None else None
            bounds = {"speed_mps": speed, "speed_limit_mps": speed_limit, "displacement_m": distance,
                      "distance_limit_m": distance_limit, "forward_speed_mps": forward,
                      "speed_exceeded": speed is not None and speed > speed_limit,
                      "distance_exceeded": distance > distance_limit,
                      "observed_interval_forward_speed_mps": observed_forward,
                      "reverse_evidence_method": INTERVAL_METHOD,
                      "reverse_motion": observed_forward is not None and observed_forward < -.1}
            current = after
            max_speed, max_distance = max(max_speed, speed or 0.), max(max_distance, distance)
            row = {"purpose": PURPOSE, "kind": "measurement", "stage": "tracking", "tracking_step": tracking_step,
                   "physical_tick": ticks, "source_before": previous, "requested": requested,
                   "submission_receipt": submission_receipt,
                   "observation": after, "feedback": asdict(next_feedback) if next_feedback else None,
                   "frame_binding_valid": frame_ok, "applied_control_match": _matches(requested, after["vehicle"]["reported_control"]),
                   "bounds": bounds, "proposal_audit": proposal.audit, "receipt": None}
            try:
                if (not frame_ok or next_feedback is None or after["world"]["settings"]["synchronous_mode"] is not True
                        or any(bounds[k] for k in ("speed_exceeded", "distance_exceeded", "reverse_motion"))):
                    raise ContractError("tracking probe frame binding or motion bound failed")
                row["receipt"] = follower.acknowledge(proposal, after)
            except BaseException as exc:
                row["error_type"], row["error"] = type(exc).__name__, str(exc)
                emit(row)
                raise
            emit(row)
            feedback = next_feedback
        # End finite calibration with a queued hold, not the last throttle.
        # No next tick/receipt is fabricated, and stationary_at_end below keeps
        # describing the final MEASURED speed rather than this queued brake.
        terminal_submission = _submit(vehicle, cleanup_command, submit_control)
        if world.get_settings().synchronous_mode is not True:
            raise ContractError("tracking completion cannot confirm the world remains synchronous")
        final_snapshot = world.get_snapshot()
        if (final_snapshot.id != current["world"]["id"]
                or final_snapshot.frame != current["source"]["world_frame"]
                or not math.isclose(final_snapshot.timestamp.elapsed_seconds,
                                    current["source"]["world_elapsed_s"], rel_tol=0, abs_tol=1e-6)):
            raise ContractError("world advanced outside the owner while queuing terminal control")
        terminal_cleanup = {"requested": cleanup_request, "queued": True, "acknowledged": False,
                            "extra_ticks": 0, "submission_receipt": terminal_submission}
        emit({"purpose": PURPOSE, "kind": "terminal_command", "stage": "tracking", **terminal_cleanup,
              "world_left_synchronous": True, "observed_frame_unchanged": True})
        return {"purpose": PURPOSE, "status": "tracking_probe_completed", "tracking_steps": steps,
                "physical_ticks": ticks, "tick_calls": calls, "source_start": latest["initial"]["source"],
                "source_end": current["source"], "max_speed_mps": max_speed, "max_displacement_m": max_distance,
                "final_speed_mps": feedback.speed_mps, "stationary_at_end": feedback.speed_mps <= .05,
                "controller_generation": follower.state.generation,
                "terminal_cleanup": terminal_cleanup, "world_left_synchronous": True,
                "observed_frame_unchanged": True,
                "motion_reference_verified": False, "actuation_calibrated": False}
    except BaseException as exc:
        failed_submission = _submission_evidence(submit_control)
        cleanup = {"requested": cleanup_request, "queued": False, "acknowledged": False,
                   "extra_ticks": 0, "submission_receipt": None}
        try:
            cleanup["submission_receipt"] = _submit(vehicle, cleanup_command, submit_control)
            cleanup["queued"] = True
        except BaseException as cleanup_exc:
            cleanup["error_type"], cleanup["error"] = type(cleanup_exc).__name__, str(cleanup_exc)
            cleanup["failed_submission"] = _submission_evidence(submit_control)
        try:
            emit({"purpose": PURPOSE, "kind": "failure", "stage": "tracking", "error_type": type(exc).__name__,
                  "error": str(exc), "requested": requested, "observation": after,
                  "proposal_audit": proposal.audit if proposal else None, "physical_ticks": ticks, "tick_calls": calls,
                  "physical_advance_unknown": after is None and calls > ticks,
                  "last_tick_return_frame": last_tick_return_frame, "world_state_after_unavailable": after is None,
                  "failed_submission": failed_submission,
                  "cleanup_command": cleanup, "controller_generation": follower.state.generation})
        except BaseException:
            pass
        raise
