"""Recompute the frozen low-creep diagnostic; never grant runtime permission.

Both the public SDK actor velocity and independent geometric-center position
intervals are retained. A settling window changes which precision statistics
are checked, not which samples are preserved or reported.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

from .contracts import ContractError, FrameStamp, finite
from .calibration_protocols import (LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE,
    validate_tracking_protocol)
from .spatial import vector3


def _mean(values):
    return sum(values)/len(values) if values else None


def _errors(values, target):
    errors = [value-target for value in values]
    return {"samples":len(values), "mean_speed_mps":_mean(values),
        "rms_target_error_mps":math.hypot(*errors)/math.sqrt(len(errors)) if errors else None,
        "mae_target_error_mps":_mean([abs(value) for value in errors]),
        "peak_target_error_mps":max(map(abs,errors)) if errors else None}


def _sdk_forward(observation):
    vehicle = observation["vehicle"]
    velocity = vector3(vehicle["velocity_world_mps"], "actual SDK velocity")
    matrix = vehicle["pose"]["matrix"]
    x,y = finite(matrix[0][0],"actor forward x"),finite(matrix[1][0],"actor forward y")
    scale = math.hypot(x,y)
    if scale < 1e-12:
        raise ContractError("low-creep diagnostic requires a measured horizontal actor forward axis")
    return finite((velocity[0]*x+velocity[1]*y)/scale,"actual SDK forward speed")


def _direction_statistics(samples, policy):
    selected = [s for s in samples if s["planned_acceleration_mps2"] < 0
                and s["segment_end_reference_speed_mps"] > 1e-8]
    result = {"samples":len(selected), "all_measurements_retained":True,
        "mean_planned_delta_v_mps":_mean([s["planned_delta_v_mps"] for s in selected]),
        "mean_sdk_delta_v_mps":_mean([s["sdk_delta_v_mps"] for s in selected]),
        "mean_center_interval_delta_v_mps":_mean([s["center_interval_delta_v_mps"] for s in selected]),
        "sdk_rise_samples":sum(s["sdk_delta_v_mps"]>0 for s in selected),
        "sdk_fall_samples":sum(s["sdk_delta_v_mps"]<0 for s in selected),
        "center_interval_rise_samples":sum(s["center_interval_delta_v_mps"]>0 for s in selected),
        "positive_throttle_samples":sum(s["reported_control"]["throttle"]>0 for s in selected),
        "positive_brake_samples":sum(s["reported_control"]["brake"]>0 for s in selected),
        "bands_are_descriptive_not_acceptance_constraints":True}
    for band in policy["wrong_intent_delta_v_descriptive_bands_mps"]:
        result[str(band)] = {"sdk_rise":sum(s["sdk_delta_v_mps"]>band for s in selected),
            "sdk_and_center_interval_rise":sum(s["sdk_delta_v_mps"]>band and
                s["center_interval_delta_v_mps"]>band for s in selected)}
    return result


def _positive_near_stop_runs(samples, criteria):
    """Report full positive-target near-stop/relaunch runs, including settling."""
    runs, current = [], None
    for sample in samples:
        near = (sample["target_speed_mps"]>0 and abs(sample["sdk_forward_speed_mps"])<=.05
                and abs(sample["center_interval_forward_speed_mps"])<=.05)
        if near:
            if current is None:
                current={"start_frame":sample["source_after"]["world_frame"],
                    "end_frame":sample["source_after"]["world_frame"],"samples":0,
                    "duration_s":0.,"settled_samples":0,"relaunch_frame":None}
            current["samples"]+=1
            current["end_frame"]=sample["source_after"]["world_frame"]
            current["duration_s"]+=sample["dt_s"]
            current["settled_samples"]+=sample["settled"]
        elif current is not None:
            if (sample["target_speed_mps"]>0 and sample["sdk_forward_speed_mps"]>criteria.max_hold_speed_mps
                    and sample["center_interval_forward_speed_mps"]>criteria.max_hold_speed_mps):
                current["relaunch_frame"]=sample["source_after"]["world_frame"]
            current["confirmed_stationary_window"]=current["duration_s"]+1e-8>=criteria.min_hold_seconds
            runs.append(current)
            current=None
    if current is not None:
        current["confirmed_stationary_window"]=current["duration_s"]+1e-8>=criteria.min_hold_seconds
        runs.append(current)
    # A relaunch may occur several intervals after leaving the near-stop
    # band. Follow the same positive-target episode until an explicit zero
    # target, rather than inspecting only the first intervening interval.
    for run in runs:
        for sample in samples:
            if sample["source_after"]["world_frame"]<=run["end_frame"]:
                continue
            if sample["target_speed_mps"]==0:
                break
            if (sample["sdk_forward_speed_mps"]>criteria.max_hold_speed_mps
                    and sample["center_interval_forward_speed_mps"]>criteria.max_hold_speed_mps):
                run["relaunch_frame"]=sample["source_after"]["world_frame"]
                break
    return runs


def _signal_evidence(samples, declaration):
    """Independently rebuild every held control/reference from the raw source."""
    hz,period = declaration["world_hz"], declaration["world_hz"]//declaration["mpc_hz"]
    first = next((e for e in samples if e["planned_a"] is not None),None)
    if first is None:
        return []
    start = FrameStamp(**first["record"]["source_before"])
    source_packets, output = {}, []
    for entry in samples:
        if entry["planned_a"] is None:
            continue
        row,audit = entry["record"],entry["record"]["proposal_audit"]
        source = FrameStamp(**row["source_before"])
        tick = source.world_frame-start.world_frame
        held_tick = tick-tick%period
        phase = next(p for p in declaration["phases"] if p["begin_tick"]<=tick<p["end_tick"])
        target = phase["target_speed_mps"]
        plan_source = FrameStamp(**audit["plan_source"])
        if plan_source.world_frame!=start.world_frame+held_tick or audit["segment_index"]!=0:
            raise ContractError("low-creep diagnostic plan source/control segment binding differs from frozen20/10Hz signal")
        if (plan_source.episode_id!=source.episode_id
                or plan_source.episode_start_elapsed_s!=source.episode_start_elapsed_s
                or not math.isclose(plan_source.world_elapsed_s-start.world_elapsed_s,held_tick/hz,rel_tol=0,abs_tol=1e-6)):
            raise ContractError("low-creep diagnostic plan source belongs to another physical epoch")
        if tick==held_tick:
            speed = entry["before_feedback"].speed_mps
            desired = min(1.,max(-2.,2*(target-speed))) if target else -min(2.,speed/.1)
            acceleration = max(desired,-speed/.1)
            source_packets[held_tick]=(speed,acceleration)
        if held_tick not in source_packets:
            raise ContractError("low-creep diagnostic is missing a raw packet source")
        initial,a = source_packets[held_tick]
        fraction = (tick-held_tick)/hz
        expected = {"reference_speed_mps":max(0.,initial+a*fraction),
            "next_tick_reference_speed_mps":max(0.,initial+a*(fraction+1/hz)),
            "segment_end_reference_speed_mps":max(0.,initial+a*.1),
            "planned_acceleration_mps2":a,"planned_steering_rad":0.}
        if any(not math.isclose(finite(audit[name],name),value,rel_tol=0,abs_tol=1e-8)
               for name,value in expected.items()):
            raise ContractError("low-creep diagnostic control/reference differs from its frozen source-bound target signal")
        if type(audit.get("stop_hold")) is not bool:
            raise ContractError("low-creep diagnostic must retain the actual mechanical-hold state")
        if max(abs(row["requested"]["steer"]),abs(entry["observation"]["vehicle"]["reported_control"]["steer"]))>1e-8:
            raise ContractError("straight low-creep diagnostic contains a nonzero actual steering command")
        settle = declaration["diagnostic"]["launch_settle_seconds" if phase["name"]=="launch" else "other_positive_settle_seconds"]
        output.append({"entry":entry,"tick":tick,"target":target,
            "phase":phase,"settled":target>0 and tick-phase["begin_tick"]>=round(settle*hz)})
    return output


def analyze_low_creep_records(records, *, completed, criteria, declaration, response_policy_version,
                             execution_controller=None,execution_controller_sha256=None):
    from .calibration_analysis import (_collect,_tracking_declaration_evidence,_actual_terminal_stops,
        ACTUAL_TERMINAL_RESPONSE_POLICY_VERSION,response_policy_sha256,_analysis_controller)
    declaration = validate_tracking_protocol(declaration)
    if declaration["profile"]!=LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE:
        raise ContractError("not the frozen low-creep diagnostic")
    if response_policy_version!=ACTUAL_TERMINAL_RESPONSE_POLICY_VERSION:
        raise ContractError("low-creep diagnostic requires frozen actual terminal response3.1")
    policy=declaration["diagnostic"]
    if (criteria.max_hold_speed_mps!=policy["zero_target_max_hold_speed_mps"]
            or criteria.min_hold_seconds!=policy["zero_target_min_hold_seconds"]
            or criteria.min_phase_samples!=policy["zero_target_min_phase_samples"]):
        raise ContractError("low-creep diagnostic terminal criteria differ from its frozen declaration")
    rows=list(records)
    controller=_analysis_controller(execution_controller,execution_controller_sha256)
    samples,_,counts,ack,bounded,identity,monitoring,event_coverage = _collect(rows,"tracking",criteria,
        allowed_tracking_phases=tuple(p["name"] for p in declaration["phases"]),execution_controller=controller)
    for row in rows:
        audit=row.get("proposal_audit")
        if audit is not None and (audit.get("calibration_response_policy_version")!=response_policy_version
                or audit.get("calibration_response_policy_sha256")!=response_policy_sha256(response_policy_version)):
            raise ContractError("low-creep diagnostic source does not bind frozen terminal response3.1")
    declared = _tracking_declaration_evidence(rows,declaration)
    evidence = _signal_evidence(samples,declaration)
    observations={row["observation"]["source"]["world_frame"]:row["observation"]
                  for row in rows if row.get("observation") is not None}
    measured=[]
    dt=1/declaration["world_hz"]
    for value in evidence:
        entry=value["entry"]
        row,audit=entry["record"],entry["record"]["proposal_audit"]
        before=observations[row["source_before"]["world_frame"]]
        sdk_before,sdk_after=_sdk_forward(before),_sdk_forward(entry["observation"])
        forward=entry["feedback"].observed_interval_forward_speed_mps
        prior_forward=entry["before_feedback"].observed_interval_forward_speed_mps
        measured.append({"source_before":row["source_before"],"source_after":entry["observation"]["source"],
            "phase":value["phase"]["name"],"tick":value["tick"],"dt_s":dt,
            "target_speed_mps":value["target"],"settled":value["settled"],
            "planned_acceleration_mps2":audit["planned_acceleration_mps2"],
            "planned_delta_v_mps":audit["planned_acceleration_mps2"]*dt,
            "reference_speed_mps":audit["reference_speed_mps"],
            "next_tick_reference_speed_mps":audit["next_tick_reference_speed_mps"],
            "segment_end_reference_speed_mps":audit["segment_end_reference_speed_mps"],
            "sdk_forward_speed_before_mps":sdk_before,"sdk_forward_speed_mps":sdk_after,
            "sdk_delta_v_mps":sdk_after-sdk_before,
            "center_interval_forward_speed_before_mps":prior_forward,"center_interval_forward_speed_mps":forward,
            "center_interval_delta_v_mps":forward-prior_forward,
            "center_interval_progress_m":forward*dt,
            "causal_endpoint_speed_mps":entry["feedback"].speed_mps,
            "causal_endpoint_speed_before_mps":entry["before_feedback"].speed_mps,
            "mechanical_stop_hold":audit["stop_hold"],
            "requested_control":row["requested"],"reported_control":entry["observation"]["vehicle"]["reported_control"],
            "observer":audit.get("acceleration_bias_observer"),"pedal_mapping":audit.get("pedal_mapping"),
            "requested_acceleration_mps2":audit.get("requested_acceleration_mps2"),
            "model_request_acceleration_mps2":audit.get("model_request_acceleration_mps2")})
    policy=declaration["diagnostic"]
    checks={"protocol_completed":bool(completed and declared["complete"] and counts["failures"]==0),
        "control_acknowledged":ack,"motion_bounds":bounded,"monitoring_coverage":monitoring,
        "event_frame_coverage":event_coverage,"events_classified":counts["unclassified_events"]==0,
        "no_recorded_collision":counts["collision"]==0,"no_recorded_offroad":counts["offroad"]==0,
        "sdk_motion_bounds":all(-.1<=s["sdk_forward_speed_mps"]<=policy["hard_speed_max_mps"] for s in measured),
        "positive_target_no_mechanical_hold":not any(s["mechanical_stop_hold"] for s in measured if s["target_speed_mps"]>0),
        "declared_diagnostic_bounds":all(entry["record"]["bounds"]["speed_limit_mps"]<=policy["hard_speed_max_mps"]
            and entry["record"]["bounds"]["distance_limit_m"]<=policy["hard_distance_max_m"] for entry in samples)}
    phase_metrics={}
    for phase in declaration["phases"]:
        name,target=phase["name"],phase["target_speed_mps"]
        group=[s for s in measured if s["phase"]==name]
        if not target:
            continue
        settled=[s for s in group if s["settled"]]
        last=[s for s in group if s["tick"]>=phase["end_tick"]-round(policy["last_seconds"]/dt)]
        channels={}
        for channel,key,beforekey in (("sdk","sdk_forward_speed_mps","sdk_forward_speed_before_mps"),
                 ("center_interval","center_interval_forward_speed_mps","center_interval_forward_speed_before_mps")):
            error=_errors([s[key] for s in settled],target)
            end=_errors([s[key] for s in last],target)
            channels[channel]={"settled":error,"last_second":end}
            checks[name+"_"+channel+"_precision"]=bool(error["samples"] and end["samples"] and
                error["rms_target_error_mps"]<=policy["settled_target_error_rms_max_mps"]+1e-8 and
                error["peak_target_error_mps"]<=policy["settled_target_error_peak_max_mps"]+1e-8 and
                end["mae_target_error_mps"]<=policy["last_target_error_mae_max_mps"]+1e-8)
            entry_speed=group[0][beforekey] if group else None
            progress=(entry_speed is None or entry_speed<=target+policy["last_target_error_mae_max_mps"] or
                (end["mean_speed_mps"] is not None and abs(end["mean_speed_mps"]-target)<abs(entry_speed-target)))
            checks[name+"_"+channel+"_toward_target"]=bool(group and progress)
        duration=len(settled)*dt
        actual_progress=sum(s["center_interval_progress_m"] for s in settled)
        minimum_progress=max(0.,target-policy["last_target_error_mae_max_mps"])*duration
        checks[name+"_actual_settled_progress"]=bool(settled and actual_progress+1e-8>=minimum_progress)
        phase_metrics[name]={"target_speed_mps":target,"all_samples":len(group),"settled_samples":len(settled),
            "settled_duration_s":duration,"actual_center_settled_progress_m":actual_progress,
            "minimum_settled_progress_m":minimum_progress,"speed_channels":channels,
            "all_direction_statistics":_direction_statistics(group,policy),
            "settled_direction_statistics":_direction_statistics(settled,policy)}
    terminal=_actual_terminal_stops(samples,criteria)
    for name in ("service_brake","final_brake"):
        checks[name+"_stable_zero_target"]=terminal.get(name,{}).get("stable_terminal_stop",False)
        checks[name+"_no_zero_target_relaunch"]=terminal.get(name,{}).get("no_zero_target_relaunch",False)
    passed=all(checks.values())
    return {"schema_version":"fail2drive-low-creep-diagnostic-analysis-1.0",
        **({"motion_reference":controller.to_dict()['motion_reference'],"execution_controller_sha256":controller.sha256}
           if controller is not None and controller.forward_velocity_projection else {}),
        "purpose":"actuator_calibration_not_evaluation","mode":"tracking",
        "status":"low_creep_diagnostic_passed" if passed else "low_creep_diagnostic_failed",
        "profile":declaration["profile"],"diagnostic_policy":policy,"diagnostic_checks_passed":passed,
        "checks":checks,"reasons":[key for key,value in checks.items() if not value],
        "source_identity":identity,"protocol_evidence":declared,
        "metrics":{"phases":phase_metrics,"actual_terminal_stops":terminal,
            "all_direction_statistics":_direction_statistics(measured,policy),
            "settled_direction_statistics":_direction_statistics([s for s in measured if s["settled"]],policy),
            "positive_target_near_stop_runs":_positive_near_stop_runs(measured,criteria),
            "events":counts,"all_source_bound_measurements":measured},
        "response_checks_passed":False,"runtime_calibration_eligible":False,"runtime_verified":False,
        "actuation_calibrated":False,"formal_evaluation_ready":False,
        "limitations":["independent low-speed response diagnostic only;not an inverse fit or new runtime certificate",
            "all transients and wrong-direction intervals retained;no requirement that every instantaneous acceleration share the planned sign",
            "SDK actor forward velocity and raw geometric-center intervals are reported separately"]}
