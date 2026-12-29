"""Known finite actuator-test signals, never a paper planner or scene policy.

Only the standalone calibration owner uses these protocols. The trajectory
contract explicitly labels their outputs calibration_signal, unscored and
uncertified; from_core_plan rejects that label for planner results.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from .actuation_model import ActuationModel
from .calibration import ProbeSegment
from .contracts import ContractError, TimeGrid, VehicleGeometry, positive
from .composite_actuation import is_actuation_model
from .execution_feedback import ExecutionFeedback
from .trajectory import TrajectoryPacket


DEFAULT_PROBE_PROFILE = "moving-identification-v2"
HIGH_SPEED_PROBE_PROFILE = "moving-identification-speed9-v3"
LOW_SPEED_PEDAL_DIAGNOSTIC_PROFILE = "low-speed-pedal-diagnostic-v4"
LOW_SPEED_THROTTLE_COAST_DIAGNOSTIC_PROFILE = "low-speed-throttle-coast-diagnostic-v5"
IDENTIFICATION_PROFILES = ("moving-identification-v2", "moving-identification-v1", HIGH_SPEED_PROBE_PROFILE)
PROBE_PROFILES = (*IDENTIFICATION_PROFILES, "steering-identification-v1", "steering-identification-v2-multi", "legacy-v1",
                  LOW_SPEED_PEDAL_DIAGNOSTIC_PROFILE, LOW_SPEED_THROTTLE_COAST_DIAGNOSTIC_PROFILE)
PROBE_PROTOCOL_VERSION = "fail2drive-probe-protocol-2.0"
DEFAULT_TRACKING_PROFILE = "tracking-low-speed-v1"
LEGACY_STEERING_TRACKING_PROFILES = ("tracking-steering2-v3", "tracking-steering3-v3", "tracking-steering3p5-v3")
MODERATE_STEERING_TRACKING_PROFILE = "tracking-steering3p5-moderate-v4"
HIGH_SPEED_STEERING_PROFILE = "tracking-steering8-narrow-v6"
HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE = "tracking-steering8-conservative-v7"
HIGH_SPEED_STEERING_PROFILES = (HIGH_SPEED_STEERING_PROFILE, HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE)
STEERING_TRACKING_PROFILES = (*LEGACY_STEERING_TRACKING_PROFILES, MODERATE_STEERING_TRACKING_PROFILE,
                              *HIGH_SPEED_STEERING_PROFILES)
HIGH_SPEED_TRACKING_PROFILE = "tracking-speed8-v5"
LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE = "tracking-low-creep-positive-endpoint-v8"
TRACKING_PROFILES = (DEFAULT_TRACKING_PROFILE, "tracking-speed3p5-v2", *STEERING_TRACKING_PROFILES,
                     HIGH_SPEED_TRACKING_PROFILE, LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE)
TRACKING_PROTOCOL_VERSION = "fail2drive-tracking-protocol-2.0"


def probe_segments(profile=DEFAULT_PROBE_PROFILE):
    """Return a frozen finite input protocol, not a road-driving policy.

    The new identification profile repeats each measured moving input level
    within one actor/session. Final stopping/hold/restart has a separate role.
    The historical29s signal remains explicitly available for audit only.
    """
    if profile == LOW_SPEED_THROTTLE_COAST_DIAGNOSTIC_PROFILE:
        # Direct inputs from a held stop, including the complete release and
        # coast transients. These samples do not certify a memoryless inverse.
        values = [ProbeSegment("low_throttle_warmup", 10, 0., .5, fit_role="transition")]
        for repetition in ("A", "B"):
            for index, level in enumerate((.05, .1, .2, .35)):
                label = f"low_throttle_{repetition}_{index}"
                values.extend((
                    ProbeSegment(label+"_release", 10, 0., 0., fit_role="pedal_diagnostic"),
                    ProbeSegment(label+"_pulse", 20, level, 0., speed_ceiling_mps=2.5,
                                 fit_role="pedal_diagnostic"),
                    ProbeSegment(label+"_coast", 40, 0., 0., fit_role="pedal_diagnostic"),
                    ProbeSegment(label+"_stop", 30, 0., .15, until_speed_mps=.05,
                                 fit_role="stop_response"),
                    ProbeSegment(label+"_hold", 10, 0., .5, fit_role="stop_response")))
        return tuple(values)
    if profile == LOW_SPEED_PEDAL_DIAGNOSTIC_PROFILE:
        # Direct measured coast/brake pulses around the observed low-speed
        # response transition; not a static identification or runtime model.
        values=[ProbeSegment("diagnostic_warmup",10,0.,.5,fit_role="transition"),
                ProbeSegment("diagnostic_launch",60,.5,0.,until_speed_mps=1.4,fit_role="transition")]
        for index,level in enumerate((0.,.00005,.0002,.001,.003,.01,.03)):
            if index:
                values.append(ProbeSegment(f"diagnostic_recharge_{index}",40,.5,0.,
                    until_speed_mps=1.4,fit_role="transition"))
            values.append(ProbeSegment(f"diagnostic_pulse_{index}",16,0.,level,
                fit_role="pedal_diagnostic",entry_speed_range_mps=(1.1,1.6),speed_floor_mps=.05))
        values.extend((ProbeSegment("diagnostic_terminal_stop",40,0.,.15,
                       until_speed_mps=.05,fit_role="stop_response"),
                       ProbeSegment("diagnostic_final_hold",20,0.,.5,fit_role="stop_response")))
        return tuple(values)
    if profile == HIGH_SPEED_PROBE_PROFILE:
        # Direct physical pedals, never an extrapolated inverse actuator model.
        # Preserve the v2 low-speed input levels and repeat them at high speed.
        # A finite cap/early floor is retained as insufficient data, not success.
        low = list(probe_segments("moving-identification-v2")[:-4])
        low = [replace(s, ticks=40) if s.label.startswith("recharge_") else s for s in low]
        values = [replace(s, label="low_"+s.label) for s in low]
        high_entry = dict(fit_role="identification", entry_speed_range_mps=(6., 9.5))
        recharge = dict(fit_role="identification", until_speed_mps=8.5)
        values.append(ProbeSegment("high_launch", 160, .5, 0., **recharge))
        for repetition in ("A", "B"):
            if repetition == "B":
                values.append(ProbeSegment("high_recharge_coast_B", 60, .5, 0., **recharge))
            values.extend((
                ProbeSegment("high_coast_"+repetition, 16, 0., 0., speed_floor_mps=6., **high_entry),
                ProbeSegment("high_recharge_throttle_low_"+repetition, 60, .5, 0., **recharge),
                ProbeSegment("high_throttle_low_"+repetition, 16, .35, 0., speed_ceiling_mps=9.5, **high_entry),
                ProbeSegment("high_brake_low_"+repetition, 16, 0., .005, speed_floor_mps=6., **high_entry),
                ProbeSegment("high_recharge_brake_high_"+repetition, 60, .5, 0., **recharge),
                ProbeSegment("high_brake_high_"+repetition, 16, 0., .15, speed_floor_mps=6., **high_entry)))
        values.extend((ProbeSegment("terminal_stop", 80, 0., .15, until_speed_mps=.05, fit_role="stop_response"),
                       ProbeSegment("final_hold", 20, 0., .5, fit_role="stop_response")))
        return tuple(values)
    if profile == "steering-identification-v2-multi":
        # Independent, bounded calibration excitation, on a verified broad
        # Driving surface. Recharges avoid identifying steering from a stopped
        # wheel; all true movement, collision and body-road checks remain on.
        values = [ProbeSegment("warmup",20,0.,.5,fit_role="transition"),
                  ProbeSegment("launch",60,.5,0.,until_speed_mps=2.,fit_role="transition"),
                  ProbeSegment("straight_settle",10,.35,0.,fit_role="transition")]
        for index, (amplitude, ticks, throttle) in enumerate(((.2,20,.35),(.2,20,.35),(.5,16,.4),(.5,16,.4))):
            if index:
                values.extend((ProbeSegment(f"recharge_{index}",40,.5,0.,until_speed_mps=2.,fit_role="transition"),
                               ProbeSegment(f"settle_{index}",5,.35,0.,fit_role="transition")))
            for suffix, count, sign in (("left_A",ticks,-1),("right",2*ticks,1),("left_B",ticks,-1)):
                values.append(ProbeSegment(f"amplitude_{amplitude}_{index}_{suffix}",count,throttle,0.,sign*amplitude,fit_role="steering_response"))
        values.extend((ProbeSegment("terminal_stop",60,0.,.15,until_speed_mps=.05,fit_role="stop_response"),
                       ProbeSegment("final_hold",20,0.,.5,fit_role="stop_response")))
        return tuple(values)
    if profile == "steering-identification-v1":
        # Small, symmetric moving S input on the already audited straight site.
        # This measures yaw/center/wheel response; it is never a driving policy.
        return (
            ProbeSegment("warmup", 20, 0., .5, fit_role="transition"),
            ProbeSegment("launch", 60, .5, 0., until_speed_mps=2., fit_role="transition"),
            ProbeSegment("straight_settle", 10, .35, 0., fit_role="transition"),
            ProbeSegment("left_A", 20, .35, 0., -.08, fit_role="steering_response"),
            ProbeSegment("right", 40, .35, 0., .08, fit_role="steering_response"),
            ProbeSegment("left_B", 20, .35, 0., -.08, fit_role="steering_response"),
            ProbeSegment("straight_recover", 10, .35, 0., fit_role="transition"),
            ProbeSegment("terminal_stop", 60, 0., .15, until_speed_mps=.05, fit_role="stop_response"),
            ProbeSegment("final_hold", 20, 0., .5, fit_role="stop_response"),
        )
    if profile == "moving-identification-v2":
        # v1's actual braking pulses reached their2.4m/s floor in11 ticks,
        # leaving only7 samples after the unchanged5-sample settling window.
        # Increase entry speed rather than lower either fitting requirement or
        # the stop-boundary floor. Redistribute the same600-tick maximum.
        adjusted = []
        for segment in probe_segments("moving-identification-v1"):
            if segment.label == "launch":
                segment = replace(segment, ticks=100, until_speed_mps=4.)
            elif segment.label.startswith("recharge_"):
                segment = replace(segment, ticks=50, until_speed_mps=4.)
            elif segment.label == "terminal_stop":
                segment = replace(segment, ticks=30)
            elif segment.label == "restart":
                segment = replace(segment, ticks=52)
            adjusted.append(segment)
        return tuple(adjusted)
    if profile == "moving-identification-v1":
        entry = (3.5, 4.5)
        pulse = dict(fit_role="identification", entry_speed_range_mps=entry)
        recharge = dict(until_speed_mps=3.6, fit_role="identification")
        return (
            ProbeSegment("warmup", 10, 0., .5, fit_role="transition"),
            ProbeSegment("launch", 110, .5, 0., until_speed_mps=3.6, fit_role="transition"),
            ProbeSegment("coast_A", 16, 0., 0., speed_floor_mps=2.4, **pulse),
            ProbeSegment("recharge_throttle_low_A", 40, .5, 0., **recharge),
            ProbeSegment("throttle_low_A", 16, .35, 0., speed_ceiling_mps=4.5, **pulse),
            ProbeSegment("brake_low_A", 16, 0., .005, speed_floor_mps=2.4, **pulse),
            ProbeSegment("recharge_brake_high_A", 40, .5, 0., **recharge),
            ProbeSegment("brake_high_A", 16, 0., .15, speed_floor_mps=2.4, **pulse),
            ProbeSegment("recharge_coast_B", 40, .5, 0., **recharge),
            ProbeSegment("coast_B", 16, 0., 0., speed_floor_mps=2.4, **pulse),
            ProbeSegment("recharge_throttle_low_B", 40, .5, 0., **recharge),
            ProbeSegment("throttle_low_B", 16, .35, 0., speed_ceiling_mps=4.5, **pulse),
            ProbeSegment("brake_low_B", 16, 0., .005, speed_floor_mps=2.4, **pulse),
            ProbeSegment("recharge_brake_high_B", 40, .5, 0., **recharge),
            ProbeSegment("brake_high_B", 16, 0., .15, speed_floor_mps=2.4, **pulse),
            ProbeSegment("terminal_stop", 40, 0., .15, until_speed_mps=.05, fit_role="stop_response"),
            ProbeSegment("hold", 10, 0., .5, fit_role="stop_response"),
            ProbeSegment("restart", 82, .5, 0., until_speed_mps=2., fit_role="stop_response"),
            ProbeSegment("final_hold", 20, 0., .5, fit_role="stop_response"),
        )
    if profile != "legacy-v1":
        raise ContractError("unknown calibration probe profile")
    return _legacy_probe_segments()


def _legacy_probe_segments():
    """At most29s at20Hz; retained for historical inspection only.

    The first real MKZ probe spent most of its weak, short launch below0.3m/s
    and reached both brakes too slowly to identify braking. Stronger bounded
    launches and a mild moving brake address that measured excitation deficit.
    """
    return (
        ProbeSegment("warmup", 20, 0., .5),
        ProbeSegment("stationary_left", 10, 0., .5, -.1),
        ProbeSegment("stationary_center", 10, 0., .5),
        ProbeSegment("stationary_right", 10, 0., .5, .1),
        ProbeSegment("stationary_center", 10, 0., .5),
        ProbeSegment("launch", 120, .5, 0., until_speed_mps=2.5),
        ProbeSegment("coast", 20, 0., 0.),
        ProbeSegment("drive", 60, .5, 0., until_speed_mps=2.5),
        ProbeSegment("service_brake", 100, 0., .005, until_speed_mps=.2),
        ProbeSegment("hold", 20, 0., .5),
        ProbeSegment("restart", 100, .5, 0., until_speed_mps=2.),
        ProbeSegment("final_brake", 80, 0., .15, until_speed_mps=.05),
        ProbeSegment("final_hold", 20, 0., .5),
    )


def probe_protocol(profile=DEFAULT_PROBE_PROFILE):
    """JSON-native immutable-profile declaration for capture and offline fit.

    A role restricts where identification may be attempted; real source,
    controls, gear, interval speeds and sample support must still be checked.
    """
    segments = probe_segments(profile)
    moving = profile in IDENTIFICATION_PROFILES
    result = {"schema_version": PROBE_PROTOCOL_VERSION, "profile": profile,
              "world_hz": 20, "protocol_max_ticks": sum(segment.ticks for segment in segments),
              "identification_speed_range_mps": ([2., 9.5] if profile == HIGH_SPEED_PROBE_PROFILE else [2., 4.5]) if moving else None,
              "required_control_levels": [{"throttle": throttle, "brake": brake, "steer": 0.}
                  for throttle, brake in ((.35, 0.), (.5, 0.), (0., 0.), (0., .005), (0., .15))] if moving else [],
              "segments": [asdict(segment) for segment in segments]}
    if profile == LOW_SPEED_PEDAL_DIAGNOSTIC_PROFILE:
        result["diagnostic"]={"kind":"bounded_low_speed_direct_pedal_response",
            "target_entry_speed_mps":1.4,"pulse_entry_speed_range_mps":[1.1,1.6],
            "pulse_brake_levels":[0.,.00005,.0002,.001,.003,.01,.03],
            "pulse_throttle":0.,"pulse_max_ticks":16,"pulse_speed_floor_mps":.05,
            "early_or_skipped_pulses":"retain_actual_segment_outcomes_and_source_bound_raw_measurements",
            "linear_identification_eligible":False,"physical_response_verified":False,
            "runtime_calibration_eligible":False,"formal_evaluation_ready":False}
    if profile == LOW_SPEED_THROTTLE_COAST_DIAGNOSTIC_PROFILE:
        result["diagnostic"] = {
            "kind": "bounded_low_speed_direct_throttle_coast_response",
            "repetitions": ["A", "B"], "pulse_throttle_levels": [.05, .1, .2, .35],
            "release_ticks": 10, "pulse_max_ticks": 20, "coast_ticks": 40,
            "pulse_speed_ceiling_mps": 2.5, "stop_max_ticks": 30, "stop_target_mps": .05,
            "hold_ticks": 10, "hard_speed_max_mps": 3., "hard_distance_max_m": 80.,
            "maximum_allowed_physical_ticks": 900,
            "sample_selection": "retain_every_source_bound_release_pulse_coast_stop_and_hold_measurement",
            "early_or_skipped_pulses": "retain_actual_segment_outcomes_and_source_bound_raw_measurements",
            "linear_identification_eligible": False, "physical_response_verified": False,
            "runtime_calibration_eligible": False, "formal_evaluation_ready": False}
    return json.loads(json.dumps(result, allow_nan=False))


def validate_probe_protocol(value, segments=None, *, world_hz=20):
    """Reject edited/partial declarations before any owned physical tick."""
    try:
        expected = probe_protocol(value["profile"])
        normalized = json.loads(json.dumps(value, allow_nan=False))
        canonical = lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if canonical(normalized) != canonical(expected) or type(world_hz) is not int or world_hz != expected["world_hz"]:
            raise ContractError("probe protocol differs from its frozen profile")
        if segments is not None and canonical([asdict(s) for s in segments]) != canonical(expected["segments"]):
            raise ContractError("executed probe segments differ from the declared profile")
    except (TypeError, KeyError, ValueError) as exc:
        raise ContractError("missing or malformed probe protocol declaration") from exc
    return normalized


def _curvature(delta, geometry):
    beta = math.atan(geometry.rear_axle_to_center_m/geometry.wheelbase_m*math.tan(delta))
    return math.sin(beta)/geometry.rear_axle_to_center_m


def _delta(curvature, geometry):
    product = geometry.rear_axle_to_center_m*curvature
    if abs(product)>=1.:
        raise ContractError("calibration curvature exceeds the measured bicycle geometry")
    return math.atan(geometry.wheelbase_m*curvature/math.sqrt(1-product*product))


def _steering_program(geometry,peak_levels=(.2,.5), *, start_tick=80):
    cursor, result = start_tick, []
    def part(ticks, name, kind, a, b, peak=0.):
        nonlocal cursor
        result.append(dict(begin_tick=cursor,end_tick=cursor+ticks,name=name,kind=kind,
            curvature_from_inv_m=a,curvature_to_inv_m=b,physical_delta_peak_rad=peak))
        cursor += ticks
    part(11,"drive_zero_before","zero",0.,0.)
    for peak in peak_levels:
        curvature = _curvature(peak,geometry)
        for label,sign,hold in (("positive_A",1.,6),("negative",-1.,27),("positive_B",1.,6)):
            name = str(peak)+":"+label
            part(15,name+":rise","ramp",0.,sign*curvature,peak)
            part(hold,name+":hold","steady_hold",sign*curvature,sign*curvature,peak)
            part(15,name+":fall","ramp",sign*curvature,0.,peak)
    part(11,"drive_zero_after","zero",0.,0.)
    if cursor != start_tick+280:
        raise ContractError("steering calibration signal must occupy exactly14s")
    return result


def steering_target_at(protocol, tick):
    """Physical steering target on the frozen clock; no actor or model call."""
    if protocol["profile"] not in STEERING_TRACKING_PROFILES:
        return {"target_steering_rad":0.,"name":"straight","kind":"zero","control_tick":tick}
    geometry = VehicleGeometry(**protocol["vehicle_geometry"])
    part = next((p for p in protocol["steering_program"] if p["begin_tick"] <= tick < p["end_tick"]), None)
    if part is None:
        return {"target_steering_rad":0.,"name":"outside_drive","kind":"zero","control_tick":tick}
    alpha = (tick-part["begin_tick"])/(part["end_tick"]-part["begin_tick"])
    curvature = (1-alpha)*part["curvature_from_inv_m"]+alpha*part["curvature_to_inv_m"]
    return {**part,"control_tick":tick,"target_steering_rad":_delta(curvature,geometry),
            "target_curvature_inv_m":curvature,"elapsed_segment_ticks":tick-part["begin_tick"]}


def _tracking_protocol(profile, support, replan_hz, geometry=None):
    if profile not in TRACKING_PROFILES:
        raise ContractError("unknown tracking calibration profile")
    support = positive(support, "tracking model speed support")
    if support < 1.:
        raise ContractError("straight tracking calibration requires a speed range of at least1m/s")
    grid = TimeGrid(replan_hz=replan_hz)
    if profile == LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE:
        if support < 1.5 or replan_hz != 10:
            raise ContractError("low-creep diagnostic requires support through1.5m/s and exact10Hz replanning")
        phases = ((0,80,"launch"),(80,140,"slowdown_mid"),(140,200,"creep_low"),
                  (200,260,"raise_mid"),(260,320,"slowdown_mid_repeat"),
                  (320,360,"service_brake"),(360,400,"hold"),(400,460,"restart_low"),
                  (460,520,"creep_low_repeat"),(520,560,"final_brake"),(560,600,"final_hold"))
        first, restart = 1.5, .3
    elif profile == DEFAULT_TRACKING_PROFILE:
        phases = ((0,60,"launch"),(60,100,"drive"),(100,140,"service_brake"),
                  (140,160,"hold"),(160,220,"restart"),(220,260,"final_brake"),(260,300,"final_hold"))
        first, restart = min(1.5,.7*support), min(1.,.5*support)
    elif profile == "tracking-speed3p5-v2":
        if support < 3.5:
            raise ContractError("tracking-speed3p5-v2 requires measured model support through3.5m/s")
        phases = ((0,140,"launch"),(140,200,"drive"),(200,260,"service_brake"),
                  (260,280,"hold"),(280,420,"restart"),(420,480,"final_brake"),(480,500,"final_hold"))
        first, restart = 3.5, 3.
    elif profile == HIGH_SPEED_TRACKING_PROFILE:
        if support < 8.5:
            raise ContractError("tracking-speed8-v5 requires measured model support through8.5m/s")
        phases = ((0,200,"launch"),(200,220,"drive"),(220,320,"service_brake"),
                  (320,340,"hold"),(340,420,"restart"),(420,480,"final_brake"),(480,520,"final_hold"))
        first, restart = 8., 3.
    elif profile in HIGH_SPEED_STEERING_PROFILES:
        if support < 8.5:
            raise ContractError(profile+" requires measured model support through8.5m/s")
        if not isinstance(geometry, VehicleGeometry):
            raise ContractError("steering tracking requires the independently measured physical vehicle geometry")
        phases = ((0,200,"launch"),(200,480,"drive"),(480,580,"service_brake"),
                  (580,600,"hold"),(600,680,"restart"),(680,740,"final_brake"),(740,780,"final_hold"))
        first, restart = 8., 3.
    else:
        first, restart = {"tracking-steering2-v3":2., "tracking-steering3-v3":3.,
                          "tracking-steering3p5-v3":3.5,MODERATE_STEERING_TRACKING_PROFILE:3.5}[profile], 1.
        if support < first:
            raise ContractError("steering tracking target exceeds the measured longitudinal support")
        if not isinstance(geometry,VehicleGeometry):
            raise ContractError("steering tracking requires the independently measured physical vehicle geometry")
        phases = ((0,80,"launch"),(80,360,"drive"),(360,400,"service_brake"),
                  (400,420,"hold"),(420,460,"restart"),(460,500,"final_brake"),(500,540,"final_hold"))
    result = {"schema_version": TRACKING_PROTOCOL_VERSION, "profile": profile,
        "world_hz": grid.world_hz, "mpc_hz": grid.mpc_hz, "replan_hz": replan_hz,
        "horizon_steps": grid.horizon_steps, "protocol_max_ticks": phases[-1][1],
        "model_speed_support_max_mps": support,
        "phases": [{"begin_tick": begin, "end_tick": end, "name": name,
                    "target_speed_mps": first if name in ("launch","drive") else restart if name == "restart" else 0.}
                   for begin,end,name in phases],
        "target_signal": {"positive_target_gain_per_s": 2., "acceleration_min_mps2": -2.,
                          "acceleration_max_mps2": 1., "zero_target": "stop_within_one_mpc_step_limited_to2mps2",
                          "steering_rad": 0., "integration": "constant_acceleration_trapezoidal_position"},
        "purpose": "actuator_calibration_not_evaluation", "planner_or_driving_score": False}
    if profile in STEERING_TRACKING_PROFILES:
        peaks = ((.035,.07) if profile == HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE
                 else (.04,.08) if profile == HIGH_SPEED_STEERING_PROFILE
                 else (.1,.2) if profile == MODERATE_STEERING_TRACKING_PROFILE else (.2,.5))
        result.update(vehicle_geometry=asdict(geometry),steering_program=_steering_program(geometry,peaks,
                      start_tick=200 if profile in HIGH_SPEED_STEERING_PROFILES else 80),
            maximum_steering_rate_radps=.8,steering_peak_levels_rad=list(peaks),
            steering_balance="signed_curvature_area1:-2:1_for_each_S_at_constant_speed;actual_yaw_is_measured")
        result["target_signal"].update(steering_rad="frozen_physical_steering_program",
            integration="exact_constant_curvature_geometric_center_bicycle_segment")
    if profile == LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE:
        targets = {"launch":1.5,"slowdown_mid":.3,"creep_low":.1,"raise_mid":.6,
                   "slowdown_mid_repeat":.3,"restart_low":.3,"creep_low_repeat":.1}
        for phase in result["phases"]:
            phase["target_speed_mps"] = targets.get(phase["name"], 0.)
        result["diagnostic"] = {
            "version":"positive-endpoint-low-creep-response-diagnostic-1.0",
            "hard_speed_max_mps":3.,"hard_distance_max_m":80.,
            "launch_settle_seconds":2.,"other_positive_settle_seconds":1.,
            "settled_target_error_rms_max_mps":.05,"last_seconds":1.,
            "last_target_error_mae_max_mps":.05,"settled_target_error_peak_max_mps":.15,
            "speed_channels":["sdk_actor_forward_velocity","raw_center_signed_interval_velocity"],
            "positive_target_stop_hold_allowed":False,
            "minimum_settled_progress":"(target-last_target_error_mae_max_mps)*settled_duration;raw_center_intervals",
            "slowdown_progress":"last_second_mean_toward_target_if_entry_above_target_plus_mae_limit",
            "all_samples_retained":True,"transient_window_is_not_sample_deletion":True,
            "wrong_intent_delta_v_descriptive_bands_mps":[.02,.05,.1,.2],
            "zero_target_response_policy":"actual-zero-target-terminal-response-3.1",
            "zero_target_max_hold_speed_mps":.1,"zero_target_min_hold_seconds":.5,
            "zero_target_min_phase_samples":3,
            "linear_identification_eligible":False,"runtime_calibration_eligible":False,
            "formal_evaluation_ready":False}
    return result


def tracking_protocol(profile=DEFAULT_TRACKING_PROFILE, model=None, replan_hz=10, *, geometry=None):
    """Freeze resolved targets and clock; no silent clipping of a higher target."""
    if not is_actuation_model(model):
        raise ContractError("tracking protocol requires a measured actuator candidate")
    return _tracking_protocol(profile, model.range_max_speed_mps, replan_hz, geometry)


def validate_tracking_protocol(value, model=None, *, geometry=None):
    """Reject changed targets/timing before capture or immutable-log analysis."""
    try:
        measured = geometry
        if measured is None and value["profile"] in STEERING_TRACKING_PROFILES:
            measured = VehicleGeometry(**value["vehicle_geometry"])
        expected = (_tracking_protocol(value["profile"], value["model_speed_support_max_mps"], value["replan_hz"], measured)
                    if model is None else tracking_protocol(value["profile"], model, value["replan_hz"], geometry=measured))
        canonical = lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if canonical(value) != canonical(expected):
            raise ContractError("tracking protocol differs from its frozen profile/model support")
    except (TypeError, KeyError, ValueError) as exc:
        raise ContractError("missing, malformed or edited tracking protocol declaration") from exc
    return json.loads(canonical(expected))


class TrackingSchedule:
    """Finite calibration targets with1/2/10Hz new packets.

    Each new packet begins at the measured pose/speed, and uses signed
    acceleration to approach the known test speed. This is a test-signal
    generator, not a road planner and not evidence of safe scene navigation.
    """
    tracking_steps = 300
    phases = ((0., 3., "launch"), (3., 5., "drive"), (5., 7., "service_brake"),
              (7., 8., "hold"), (8., 11., "restart"), (11., 13., "final_brake"),
              (13., 15., "final_hold"))

    def __init__(self, model, replan_hz=10, *, profile=DEFAULT_TRACKING_PROFILE, geometry=None):
        if not is_actuation_model(model) or model.range_max_speed_mps < 1.:
            raise ContractError("straight tracking calibration requires a speed range of at least1m/s")
        self.model, self.grid = model, TimeGrid(replan_hz=replan_hz)
        self.profile, self.protocol = profile, tracking_protocol(profile, model, replan_hz, geometry=geometry)
        self.geometry = geometry
        self.tracking_steps = self.protocol["protocol_max_ticks"]
        self.phases = tuple((row["begin_tick"]/self.grid.world_hz, row["end_tick"]/self.grid.world_hz, row["name"])
                            for row in self.protocol["phases"])
        self._targets = {row["name"]: row["target_speed_mps"] for row in self.protocol["phases"]}
        self._start = None
        self._packet = None
        self._last_tick = None
        self._last_identity = None
        self.phase = None
        self.target_speed_mps = None
        self.phase_elapsed_s = None
        self.elapsed_ticks = None
        self.target_steering_rad, self.steering_signal = 0., None

    def __call__(self, feedback):
        if not isinstance(feedback, ExecutionFeedback) or feedback.vehicle_type_id != self.model.vehicle_type_id:
            raise ContractError("calibration feedback does not match the actuator candidate")
        stamp = feedback.stamp
        identity = (stamp.episode_id, stamp.episode_start_elapsed_s, feedback.world_id, feedback.actor_id)
        if self._start is None:
            start = stamp.world_frame
        else:
            start = self._start
            if identity != self._last_identity or stamp.world_frame != self._last_tick+1:
                raise ContractError("tracking schedule needs consecutive feedback within one calibration session")
        elapsed_ticks = stamp.world_frame-start
        if not 0 <= elapsed_ticks < self.tracking_steps:
            raise ContractError("calibration tracking signal is exhausted")
        elapsed_s = elapsed_ticks/self.grid.world_hz
        phase = next(name for begin, end, name in self.phases if begin <= elapsed_s < end)
        phase_start = next(begin for begin, end, name in self.phases if name == phase)
        target = self._targets[phase]
        replan_ticks = self.grid.world_hz//self.grid.replan_hz
        packet = self._packet
        if packet is None or elapsed_ticks % replan_ticks == 0:
            x, y = feedback.position_xy_m
            speed, heading = feedback.speed_mps, feedback.heading_rad
            states, controls = [(x, y, heading, speed)], []
            for k in range(self.grid.horizon_steps):
                control_tick = elapsed_ticks+k*self.grid.world_ticks_per_control
                future_target = target
                if self.profile in STEERING_TRACKING_PROFILES:
                    future_phase = next((p for p in self.protocol["phases"] if p["begin_tick"] <= control_tick < p["end_tick"]),None)
                    future_target = future_phase["target_speed_mps"] if future_phase else 0.
                desired = min(1., max(-2., 2.*(future_target-speed))) if future_target else -min(2., speed/self.grid.step_s)
                acceleration = max(desired, -speed/self.grid.step_s)
                next_speed = max(0., speed+acceleration*self.grid.step_s)
                distance = .5*(speed+next_speed)*self.grid.step_s
                delta = steering_target_at(self.protocol,control_tick)["target_steering_rad"]
                curvature = _curvature(delta,self.geometry) if self.geometry is not None else 0.
                beta = (math.atan(self.geometry.rear_axle_to_center_m/self.geometry.wheelbase_m*math.tan(delta))
                        if self.geometry is not None else 0.)
                turn = curvature*distance
                if abs(curvature)>1e-12:
                    x += (math.sin(heading+beta+turn)-math.sin(heading+beta))/curvature
                    y += (math.cos(heading+beta)-math.cos(heading+beta+turn))/curvature
                else:
                    x, y = x+distance*math.cos(heading), y+distance*math.sin(heading)
                heading += turn
                controls.append((acceleration, delta))
                states.append((x, y, heading, next_speed))
                speed = next_speed
            packet = TrajectoryPacket(stamp, self.grid, states, controls, "calibration_signal")
        self._start, self._last_tick, self._last_identity = start, stamp.world_frame, identity
        self._packet, self.phase = packet, phase
        self.target_speed_mps, self.phase_elapsed_s = target, elapsed_s-phase_start
        self.elapsed_ticks = elapsed_ticks
        index = packet.grid.control_index(packet.source,stamp.world_frame,stamp.world_elapsed_s)
        held_tick = packet.source.world_frame-start+index*self.grid.world_ticks_per_control
        self.steering_signal = steering_target_at(self.protocol,held_tick)
        self.target_steering_rad = packet.controls[index][1]
        return packet
