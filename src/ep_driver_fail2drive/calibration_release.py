"""Reproducible, bounded runtime evidence; original captures remain immutable.

A release is not an official score or a claim of calibration at every speed.
Loading it refits the sealed pedal/steering measurements and replays the actual
closed-loop pedal commands with the current follower before any SDK connection.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path

from .actuation_model import ActuationModel
from .calibration_artifacts import load_calibration_run, load_candidate_evidence, load_json, sha256_file, _equivalent_model
from .calibration_analysis import (CalibrationCriteria, STEERING_RESPONSE_POLICY, analyze_calibration_records,
    response_policy_from_manifest)
from .calibration_protocols import (TrackingSchedule, STEERING_TRACKING_PROFILES,
    LEGACY_STEERING_TRACKING_PROFILES, MODERATE_STEERING_TRACKING_PROFILE, validate_tracking_protocol)
from .contracts import ContractError, VehicleGeometry, finite
from .execution import FollowerConfig, TrajectoryFollower
from .execution_feedback import CausalFeedback

VERSION = "fail2drive-runtime-calibration-2.0"
COMPOSITE_VERSION = "fail2drive-runtime-calibration-3.0"
CONTROLLER_VERSION = "fail2drive-runtime-controller-4.0"
PREVIEW_CONTROLLER_VERSION = "fail2drive-runtime-controller-4.1"
ENGINEERING_CONTROLLER_VERSION = "fail2drive-runtime-controller-4.2"
STATIC_KEYS = ("type_id", "client_version", "server_version", "physics_signature_sha256", "bounding_box_signature_sha256")
BBOX_CENTER_REGISTRATION_TOLERANCE_M = 1e-4


def _large_world_registration_bound(observation):
    """Bound only native float32 world/local registration, never physical size.

    UE exposes both actor translation and the registered mesh world center as
    float32. Subtracting those two rounded world positions can lose one world
    ULP, projected into each actor-local axis. The original near-origin source
    retains its separate100-micrometre registration bound. Reject maps whose
    precision budget would reach the1mm physical-constraint tolerance.
    """
    try:
        matrix = observation["vehicle"]["pose"]["matrix"]
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ContractError("registration requires the actual four-by-four actor pose")
        def ulp(value):
            value = abs(finite(value,"registration world translation"))
            return math.ldexp(1.,math.frexp(value)[1]-24) if value else math.ldexp(1.,-149)
        spacing = [ulp(matrix[j][3]) for j in range(3)]
        bounds = [BBOX_CENTER_REGISTRATION_TOLERANCE_M+
                  sum(abs(finite(matrix[j][i],"registration rotation"))*spacing[j] for j in range(3))
                  for i in range(3)]
        if max(bounds) >= .001:
            raise ContractError("world precision is insufficient for the bounded vehicle-reference registration")
        return bounds, spacing
    except (KeyError,TypeError,IndexError) as exc:
        raise ContractError("large-world registration requires its actual observed pose") from exc


def verify_runtime_vehicle(release, observation):
    """Distinguish actual vehicle changes from measured micrometre registration.

    The actual official hero had identical physics, body extents and rotation,
    while its actor-local box center changed by7.44 micrometres after spawning
    on Town13. Preserve both hashes; compare these reference coordinates with
    a separate metadata bound. Large-world float32 registration is bounded
    explicitly from actual pose precision, below the1mm body constraint
    tolerance. Neither road/goal tolerance nor a physical dimension is widened.
    """
    from .actuation_fit import actuation_source_fingerprint
    actual = actuation_source_fingerprint(observation)
    recorded = release["source_fingerprint"]
    if any(actual.get(key) != recorded.get(key) for key in STATIC_KEYS if key != "bounding_box_signature_sha256"):
        raise ContractError("official hero type/build/physics differs from measured calibration")
    expected = release["source_bounding_box"]
    box = observation["vehicle"]["bounding_box"]
    if (box["extent_m"] != expected["extent_m"] or box["rotation_deg"] != expected["rotation_deg"]):
        raise ContractError("official hero physical bounding box dimensions or axes changed")
    current, original = box["center_actor_m"], expected["center_actor_m"]
    if len(current) != 3 or len(original) != 3:
        raise ContractError("bounding box reference center requires three components")
    delta = [finite(a,"current bbox center")-finite(b,"calibrated bbox center") for a,b in zip(current,original)]
    quantization = None
    if max(map(abs,delta)) > BBOX_CENTER_REGISTRATION_TOLERANCE_M:
        bounds, spacing = _large_world_registration_bound(observation)
        if any(abs(value)>bound for value,bound in zip(delta,bounds)):
            raise ContractError("official hero box center changed beyond measured registration tolerance")
        quantization = {"policy":"native_float32_world_difference_projected_to_actor_axes-1.0",
            "world_translation_float32_spacing_m":spacing,"component_tolerance_actor_m":bounds,
            "source_registration_bound_m":BBOX_CENTER_REGISTRATION_TOLERANCE_M,
            "physical_dimensions_unchanged":True}
    geometry = VehicleGeometry(**release["vehicle_geometry"])
    geometry = replace(geometry, rear_axle_to_center_m=geometry.rear_axle_to_center_m+delta[0],
                       source=geometry.source+";runtime_observed_bbox_center_registration")
    result = {"verified": True, "actual_fingerprint": actual, "recorded_fingerprint": recorded,
            "bounding_box_hash_equal": actual["bounding_box_signature_sha256"] == recorded["bounding_box_signature_sha256"],
            "center_registration_delta_actor_m": delta,
            "center_registration_tolerance_m": BBOX_CENTER_REGISTRATION_TOLERANCE_M,
            "physical_extent_and_rotation_unchanged": True, "vehicle_geometry": asdict(geometry)}
    if quantization is not None:
        result["large_world_reference_quantization"] = quantization
    return result


def _completed(path, mode):
    run = load_calibration_run(path)
    if (run["manifest"]["mode"] != mode or not run["manifest"]["completed"]
            or not run["manifest"]["cleanup_ok"]):
        raise ContractError("runtime calibration requires completed, safely cleaned source runs")
    return run


def _same_vehicle(left, right):
    if any(left.get(key) != right.get(key) for key in STATIC_KEYS):
        raise ContractError("runtime calibration measurements use different vehicle/build/physics/box")


def load_steering_candidate(path, *, longitudinal_candidate, allow_unverified_speed=False):
    """Recompute a nonlinear candidate before an explicitly owned response test.

    This grants no runtime domain. The returned opt-in is only for new
    calibration measurements; it cannot be loaded by the official agent as a
    completed response validation.
    """
    from .steering_mapping import fit_steering_lookup, SteeringLookup
    from .composite_actuation import CompositeActuationModel
    path = Path(path).resolve()
    report = load_json(path)
    source = _completed(path.parent/report["source_run_dir"], "probe")
    if report.get("source_journal_file_sha256") != source["journal_sha256"]:
        raise ContractError("nonlinear steering source hash differs from its sealed capture")
    derived = fit_steering_lookup(source["records"])
    if (derived["status"] != "candidate_available" or report.get("status") != "candidate_available"
            or not _equivalent_model(report.get("steering_lookup"), derived["steering_lookup"])
            or not _equivalent_model(report.get("vehicle_geometry"), derived["vehicle_geometry"])):
        raise ContractError("nonlinear steering candidate is not reproduced by its original measurements")
    longitudinal, fingerprint = load_candidate_evidence(longitudinal_candidate)
    longitudinal_path = Path(longitudinal_candidate).resolve()
    original_report = load_json(longitudinal_path.parent/"analysis.json")
    original = _completed(longitudinal_path.parent/original_report["source_run_dir"], "probe")
    box = original["records"][0]["observation"]["vehicle"]["bounding_box"]
    compatibility = verify_runtime_vehicle({"source_fingerprint":fingerprint,
        "source_bounding_box":{key:box[key] for key in ("center_actor_m","extent_m","rotation_deg")},
        "vehicle_geometry":derived["vehicle_geometry"]}, source["records"][0]["observation"])
    # This comparison checks two source identities. The fitted geometry is
    # already expressed at the steering capture's center, so the comparison's
    # hypothetical center-registered geometry must not be reused or reported.
    compatibility.pop("vehicle_geometry")
    compatibility["comparison_purpose"] = "source_identity_only; fitted_geometry_already_uses_steering_source_center"
    model = CompositeActuationModel(longitudinal, SteeringLookup.from_dict(derived["steering_lookup"]),
                                     allow_unverified_speed=allow_unverified_speed)
    evidence = {**derived["source_fingerprint"], "longitudinal_source_fingerprint":fingerprint,
                "longitudinal_steering_reference_compatibility":compatibility,
                "steering_candidate_path":str(path), "steering_source_journal_file_sha256":source["journal_sha256"],
                "steering_speed_testing_opt_in":allow_unverified_speed}
    return model, evidence, VehicleGeometry(**derived["vehicle_geometry"])


def execution_controller_from_manifest(manifest):
    """Resolve only an explicitly sealed optional controller; absent is legacy.

    Keeping the legacy configuration separate avoids inserting new default
    fields into immutable4.0 follower-config dictionaries or replay reports.
    """
    keys = ("execution_controller", "execution_controller_sha256")
    present = [key in manifest for key in keys]
    if not any(present):
        return None
    if not all(present):
        raise ContractError("execution controller descriptor and SHA must both be recorded")
    from .velocity_servo import VelocityPIConfig
    controller = VelocityPIConfig.from_dict(manifest[keys[0]])
    if manifest[keys[1]] != controller.sha256:
        raise ContractError("execution controller descriptor differs from its recorded SHA")
    return controller


def replay_tracking(run, model, config=None, *, nominal_evidence=None, velocity_pi=None):
    """Prove the current follower reproduces the measured commands, not a label."""
    config = config or FollowerConfig()
    controller = execution_controller_from_manifest(run["manifest"])
    if velocity_pi is not None and (controller is None or not hasattr(velocity_pi,"to_dict")
            or velocity_pi.to_dict() != controller.to_dict()):
        raise ContractError("requested replay controller differs from its sealed source")
    declaration = run["manifest"].get("tracking_protocol")
    geometry = None
    if declaration is not None:
        validate_tracking_protocol(declaration, model=model)
        if declaration["profile"] in STEERING_TRACKING_PROFILES:
            _steering_manifest(run["manifest"], declaration)
            if model.provenance == "measurement_nominal_unverified":
                from .nominal_actuation import verify_nominal_tracking_registration
                geometry = verify_nominal_tracking_registration(run, model, verified_evidence=nominal_evidence)
            else:
                geometry = VehicleGeometry(**declaration["vehicle_geometry"])
    schedule = TrackingSchedule(model, replan_hz=declaration["replan_hz"] if declaration is not None else 10,
        profile=declaration["profile"] if declaration is not None else "tracking-low-speed-v1",geometry=geometry)
    projected=controller is not None and controller.forward_velocity_projection
    estimator = (CausalFeedback(20,forward_only=True,planar_stop_acquisition=True)
        if getattr(controller,'planar_stop_acquisition',False) else
        (CausalFeedback(20,forward_only=True) if projected else CausalFeedback(20)))
    follower = None
    prior, count = None, 0
    for row in run["records"]:
        if row.get("kind") not in ("initial_measurement", "measurement"):
            continue
        observation = row["observation"]
        current = estimator.update(observation)
        if row.get("proposal_audit") is not None:
            if prior is None:
                raise ContractError("tracking replay has no causal source feedback")
            if follower is None:
                kwargs = {"velocity_pi":controller} if controller is not None else {}
                follower = TrajectoryFollower(model, world_id=prior.world_id, actor_id=prior.actor_id, config=config, **kwargs)
            packet = schedule(prior)
            proposal = follower.propose(packet, prior)
            actual_audit = row["proposal_audit"]
            if controller is not None:
                if (actual_audit.get("execution_controller") != controller.to_dict()
                        or actual_audit.get("execution_controller_sha256") != controller.sha256
                        or proposal.audit.get("execution_controller_sha256") != controller.sha256):
                    raise ContractError("tracking audit differs from its sealed execution controller")
            elif any(key in actual_audit for key in ("execution_controller","execution_controller_sha256")):
                raise ContractError("legacy tracking manifest cannot hide a new execution controller")
            if (proposal.audit["plan_source"] != actual_audit["plan_source"]
                    or proposal.audit["segment_index"] != actual_audit["segment_index"]
                    or actual_audit.get("calibration_id") != model.calibration_id):
                raise ContractError("tracking replay changed the measured trajectory or calibration identity")
            for key in ("throttle", "brake", "steer"):
                if not math.isclose(proposal.command.to_dict()[key], row["requested"][key], rel_tol=0, abs_tol=1e-6):
                    raise ContractError("current execution controller does not reproduce the measured response: "+key)
            follower.acknowledge(proposal, observation)
            count += 1
        prior = current
    if count != schedule.tracking_steps:
        raise ContractError("runtime calibration requires the complete closed-loop response schedule")
    result = {"replayed_control_steps": count, "current_follower_commands_reproduced": True,
              "follower_config": asdict(config)}
    if controller is not None:
        result.update(execution_controller=controller.to_dict(),execution_controller_sha256=controller.sha256)
    return result


def _steering_manifest(manifest, declaration):
    """Preserve the owned test's declared model, geometry and response policy."""
    if (manifest.get("steering_response_policy") != STEERING_RESPONSE_POLICY
            or manifest.get("steering_calibration_speed_opt_in") is not True
            or not _equivalent_model(manifest.get("steering_geometry"),declaration.get("vehicle_geometry"))):
        raise ContractError("steering response requires its unchanged frozen policy, geometry and explicit calibration opt-in")


def _composite_response_profiles(tracking_paths):
    """Legacy evidence prefixes or the independent low-wide/high-moderate pair."""
    if not isinstance(tracking_paths,Mapping) or not tracking_paths:
        raise ContractError("composite release requires independent named steering response runs")
    names=tuple(name for name in STEERING_TRACKING_PROFILES if name in tracking_paths)
    old_prefix=names==LEGACY_STEERING_TRACKING_PROFILES[:len(names)]
    moderate_pair=names==(LEGACY_STEERING_TRACKING_PROFILES[0],MODERATE_STEERING_TRACKING_PROFILE)
    if set(tracking_paths)!=set(names) or not (old_prefix or moderate_pair):
        raise ContractError("steering responses require a legacy2/3/3.5 prefix or the2-v3 plus3.5-moderate-v4 pair")
    return names


def _bounded_response_domain(measured,names,longitudinal_speed_max):
    """Aggregate only responses already independently checked and replayed."""
    selected=names[-1]
    maximum=min(measured[selected]['all_directions_levels_measured_speed_ceiling_mps'],longitudinal_speed_max)
    peak=min(max(float(label.split(':')[0]) for label in measured[name]['groups']) for name in names)
    if maximum<=0 or peak<=0:
        raise ContractError('composite response has no positive measured operating region')
    return maximum,peak


def derive_composite_runtime_calibration(longitudinal_candidate, steering_candidate, tracking_paths,
                                       *, longitudinal_tracking=None):
    """Recompute nonlinear runtime evidence from independent sealed responses.

    A contiguous legacy2/3/3.5 prefix or the2-wide/3.5-moderate pair is allowed. Every
    supplied experiment must pass; a failed high-speed run is never silently
    discarded. Its observed corner speeds further bound the released speed.
    The resulting bounded interpolation domain is not a claim that every
    interior speed/angle or arbitrary transient has been physically tested.
    """
    from .steering_mapping import fit_steering_lookup
    from .composite_actuation import CompositeActuationModel
    names=_composite_response_profiles(tracking_paths)
    candidate, fingerprint, geometry = load_steering_candidate(steering_candidate,
        longitudinal_candidate=longitudinal_candidate,allow_unverified_speed=True)
    longitudinal_report = load_json(Path(longitudinal_candidate).resolve().parent/"analysis.json")
    longitudinal_hash = longitudinal_report["source_journal_file_sha256"]
    report_path = Path(steering_candidate).resolve()
    report = load_json(report_path)
    steering = _completed(report_path.parent/report["source_run_dir"],"probe")
    fit = fit_steering_lookup(steering["records"])
    if fit["status"] != "candidate_available":
        raise ContractError("nonlinear steering source no longer reproduces a candidate")
    source_box = steering["records"][0]["observation"]["vehicle"]["bounding_box"]
    reference = {"source_fingerprint":{key:fingerprint[key] for key in STATIC_KEYS},
        "source_bounding_box":{key:source_box[key] for key in ("center_actor_m","extent_m","rotation_deg")},
        "vehicle_geometry":asdict(geometry)}
    straight_response, straight_hash = None, None
    if longitudinal_tracking is not None:
        straight = _completed(longitudinal_tracking,"tracking")
        straight_declaration = straight["manifest"].get("tracking_protocol")
        if (not isinstance(straight_declaration,Mapping)
                or straight_declaration.get("profile") in STEERING_TRACKING_PROFILES):
            raise ContractError("independent longitudinal response must use a frozen straight profile")
        _same_vehicle(fingerprint["longitudinal_source_fingerprint"],straight["manifest"].get("model_evidence") or {})
        if straight["manifest"].get("response_criteria") != asdict(CalibrationCriteria()):
            raise ContractError("independent longitudinal response changed its frozen response criteria")
        straight_result = analyze_calibration_records(straight["records"],mode="tracking",completed=True,
            criteria=CalibrationCriteria(**straight["manifest"]["response_criteria"]),tracking_protocol=straight_declaration,
            response_policy_version=response_policy_from_manifest(straight["manifest"]),
            execution_controller=straight['manifest'].get('execution_controller'),
            execution_controller_sha256=straight['manifest'].get('execution_controller_sha256'))
        if not straight_result["response_checks_passed"]:
            raise ContractError("independent longitudinal response failed: "+str(straight_result["reasons"]))
        straight_response = {"checks":straight_result["checks"],"metrics":straight_result["metrics"],
            "current_controller_replay":replay_tracking(straight,candidate.longitudinal)}
        straight_hash = straight["journal_sha256"]
    responses, hashes, measured, identities = {}, {}, {}, set()
    for name in names:
        run = _completed(tracking_paths[name],"tracking")
        manifest = run["manifest"]
        declaration = manifest.get("tracking_protocol")
        if not isinstance(declaration,Mapping) or declaration.get("profile") != name:
            raise ContractError("steering response path does not match its named frozen profile")
        frozen_geometry = VehicleGeometry(**declaration["vehicle_geometry"])
        if not _equivalent_model(asdict(geometry),asdict(frozen_geometry)):
            raise ContractError("steering response geometry differs from its independently refitted source")
        # Replay the actual frozen target geometry. Independent fitting is
        # compared above with the existing numerical-library roundoff bound;
        # refitting on another BLAS must not rewrite the captured targets.
        validate_tracking_protocol(declaration,model=candidate,geometry=frozen_geometry)
        _steering_manifest(manifest,declaration)
        if manifest.get("response_criteria") != asdict(CalibrationCriteria()):
            raise ContractError("composite release requires the original fixed response criteria")
        _same_vehicle(fingerprint,manifest.get("model_evidence") or {})
        first = next((r["observation"] for r in run["records"] if r.get("kind")=="initial_measurement"),None)
        if first is None:
            raise ContractError("steering response has no original observed vehicle")
        identity = first["source"]["episode_id"]
        if identity in identities or run["journal_sha256"] in hashes.values():
            raise ContractError("steering response experiments must be independent captures")
        identities.add(identity)
        compatibility = verify_runtime_vehicle(reference,first)
        response = analyze_calibration_records(run["records"],mode="tracking",completed=True,
            criteria=CalibrationCriteria(**manifest["response_criteria"]),tracking_protocol=declaration,
            response_policy_version=response_policy_from_manifest(manifest),
            execution_controller=manifest.get('execution_controller'),
            execution_controller_sha256=manifest.get('execution_controller_sha256'))
        if not response["response_checks_passed"]:
            raise ContractError("measured steering response failed for "+name+": "+str(response["reasons"]))
        replay = replay_tracking(run,candidate)
        metrics = response["metrics"]["steering_response"]
        groups = {}
        for label, info in metrics["groups"].items():
            samples = [sample for sample in metrics["sample_evidence"]
                if sample.get("steady_group") == str((float(label.split(":")[0]),label.split(":")[1]))]
            speeds = [finite(sample["interval_speed_mps"],"actual steady steering speed") for sample in samples]
            if not speeds:
                raise ContractError("accepted steering response has no measured corner speed evidence")
            groups[label] = {"samples":len(speeds),"actual_speed_range_mps":[min(speeds),max(speeds)],
                "wheel_target_error_rad":info["wheel_target_error_rad"],
                "center_yaw_wheel_error_rad":info["center_yaw_wheel_error_rad"],
                "geometric_center_beta_residual_rad":info["geometric_center_beta_residual_rad"]}
        nominal = max(part["target_speed_mps"] for part in declaration["phases"])
        corner_max = min(info["actual_speed_range_mps"][1] for info in groups.values())
        measured[name] = {"nominal_target_speed_mps":nominal,"groups":groups,
            "all_directions_levels_measured_speed_ceiling_mps":min(nominal,corner_max)}
        hashes[name] = run["journal_sha256"]
        responses[name] = {"checks":response["checks"],"metrics":response["metrics"],
            "current_controller_replay":replay,"actual_vehicle_compatibility":compatibility}
    maximum,peak=_bounded_response_domain(measured,names,candidate.range_max_speed_mps)
    binding = {"longitudinal_source_journal_sha256":longitudinal_hash,
               "longitudinal_tracking_journal_sha256":straight_hash,
               "steering_source_journal_sha256":steering["journal_sha256"],"tracking_journal_sha256":hashes,
               "response_policy":STEERING_RESPONSE_POLICY,"profiles":list(names)}
    digest = hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    domain = {"speed_max_mps":maximum,"steering_abs_max_rad":peak,"response_evidence_sha256":digest}
    runtime = CompositeActuationModel(candidate.longitudinal,candidate.steering,
        allow_unverified_speed=False,validated_steering_domain=domain)
    controller = asdict(FollowerConfig())
    replays = {name:response["current_controller_replay"] for name,response in responses.items()}
    if straight_response is not None:
        replays["independent_longitudinal"] = straight_response["current_controller_replay"]
    if any(replay["follower_config"] != controller for replay in replays.values()):
        raise ContractError("response experiments do not replay with one unchanged follower configuration")
    controller_evidence = {"follower_config":controller,"current_follower_commands_reproduced":True,
        "total_replayed_control_steps":sum(replay["replayed_control_steps"] for replay in replays.values()),
        "response_replays":{name:{key:replay[key] for key in ("replayed_control_steps","current_follower_commands_reproduced")}
                            for name,replay in replays.items()}}
    return {"schema_version":COMPOSITE_VERSION,"runtime_verified":True,
        "purpose":"bounded_development_runtime_not_official_score","formal_evaluation_ready":False,
        "actuation_model":runtime.to_dict(),**reference,
        "operating_speed_max_mps":maximum,"operating_steering_abs_max_rad":peak,
        "steering_response_policy":dict(STEERING_RESPONSE_POLICY),"observed_corner_coverage":measured,
        "source_journal_sha256":{"longitudinal":longitudinal_hash,"longitudinal_tracking":straight_hash,
            "steering":steering["journal_sha256"],"tracking":hashes},
        "response_evidence_sha256":digest,"tracking_responses":responses,"steering_fit":fit,
        "longitudinal_tracking_response":straight_response,
        "current_controller_replay":controller_evidence,
        "limitations":["runtime domain is bounded interpolation between observed response experiments;not exhaustive interior coverage",
            "zero-to-low-speed steering and arbitrary transients are not independently certified",
            "official route completion, rules and collision results require separate closed-loop validation"]}


def derive_runtime_calibration(candidate_path, tracking_path, steering_path):
    from .vehicle_response_fit import fit_vehicle_response
    model, fingerprint = load_candidate_evidence(candidate_path)
    candidate_report = load_json(Path(candidate_path).parent/"analysis.json")
    probe = _completed(Path(candidate_path).parent/candidate_report["source_run_dir"], "probe")
    source_box = probe["records"][0]["observation"]["vehicle"]["bounding_box"]
    tracking = _completed(tracking_path, "tracking")
    _same_vehicle(fingerprint, tracking["manifest"].get("model_evidence") or {})
    criteria = CalibrationCriteria(**tracking["manifest"]["response_criteria"])
    response = analyze_calibration_records(tracking["records"], mode="tracking", completed=True, criteria=criteria,
                                          tracking_protocol=tracking["manifest"].get("tracking_protocol"),
                                          response_policy_version=response_policy_from_manifest(tracking["manifest"]),
                                          execution_controller=tracking['manifest'].get('execution_controller'),
                                          execution_controller_sha256=tracking['manifest'].get('execution_controller_sha256'))
    if not response["response_checks_passed"]:
        raise ContractError("measured closed-loop response failed: "+str(response["reasons"]))
    steering = _completed(steering_path, "probe")
    fit = fit_vehicle_response(steering["records"])
    if fit.get("status") != "candidate_available":
        raise ContractError("moving steering/geometry evidence failed: "+str(fit.get("reasons")))
    _same_vehicle(fingerprint, fit["source_fingerprint"])
    geometry = VehicleGeometry(**fit["vehicle_geometry"])
    left, right = fit["steering_left_rad_per_unit"], fit["steering_right_rad_per_unit"]
    directions = fit["diagnostics"]["steering"]["directions"]
    # Restrict the development controller instead of declaring a fit at one
    # measured normalized amplitude valid all the way to unit steering.
    steer_bound = min(directions[name]["normalized_command_magnitude_range"][-1]*gain
                      for name, gain in (("left", left), ("right", right)))
    follower_config = replace(FollowerConfig(), steering_abs_max_rad=steer_bound)
    replay = replay_tracking(tracking, model, follower_config)
    full = model.to_dict()
    full.update(steering_scope="full_candidate",
                steering_left_rad_per_unit=[left]*len(model.speed_knots_mps),
                steering_right_rad_per_unit=[right]*len(model.speed_knots_mps))
    full = ActuationModel.from_dict(full)
    maximum = max(row.get("proposal_audit",{}).get("calibration_target_speed_mps",0.)
                  for row in tracking["records"])
    return {"schema_version": VERSION, "runtime_verified": True,
            "purpose": "bounded_development_runtime_not_official_score",
            "formal_evaluation_ready": False,
            "actuation_model": full.to_dict(), "vehicle_geometry": asdict(geometry),
            "source_fingerprint": {key: fingerprint[key] for key in STATIC_KEYS},
            "source_bounding_box": {key: source_box[key] for key in ("center_actor_m", "extent_m", "rotation_deg")},
            "operating_speed_max_mps": min(maximum, full.range_max_speed_mps),
            "operating_steering_abs_max_rad": steer_bound,
            "tracking_response": {"checks": response["checks"], "metrics": response["metrics"]},
            "current_controller_replay": replay, "steering_fit": fit,
            "source_journal_sha256": {"tracking": tracking["journal_sha256"], "steering": steering["journal_sha256"]},
            "limitations": ["bounded development speed; measured steering amplitudes only",
                            "official route completion, rules and collision results require separate closed-loop validation"]}


def load_runtime_calibration(path):
    path = Path(path).resolve()
    value = load_json(path)
    if isinstance(value, dict) and value.get("schema_version") in (CONTROLLER_VERSION,PREVIEW_CONTROLLER_VERSION,ENGINEERING_CONTROLLER_VERSION):
        from .nominal_controller_release import load_nominal_controller_release
        return load_nominal_controller_release(path)
    if value.get("schema_version") not in (VERSION,COMPOSITE_VERSION) or not isinstance(value.get("sources"), dict):
        raise ContractError("runtime calibration must bind all original measured sources")
    sources = value["sources"]
    if value["schema_version"] == COMPOSITE_VERSION:
        if (set(sources) not in ({"longitudinal_candidate","steering_candidate","tracking"},
                                {"longitudinal_candidate","steering_candidate","tracking","longitudinal_tracking"})
                or not isinstance(sources["tracking"],dict)):
            raise ContractError("composite runtime must bind its pedal, nonlinear steering and independent response sources")
        derived = derive_composite_runtime_calibration((path.parent/sources["longitudinal_candidate"]).resolve(),
            (path.parent/sources["steering_candidate"]).resolve(),
            {name:(path.parent/directory).resolve() for name,directory in sources["tracking"].items()},
            longitudinal_tracking=(path.parent/sources["longitudinal_tracking"]).resolve()
                if "longitudinal_tracking" in sources else None)
    else:
        derived = derive_runtime_calibration(*[(path.parent/sources[key]).resolve()
                            for key in ("longitudinal_candidate", "tracking", "steering")])
    recorded = {key: val for key, val in value.items() if key != "sources"}
    if not _equivalent_model(recorded, derived):
        raise ContractError("runtime calibration cannot be reproduced from its original sealed sources")
    if value["schema_version"] == COMPOSITE_VERSION:
        from .composite_actuation import CompositeActuationModel
        model = CompositeActuationModel.from_dict(derived["actuation_model"])
    else:
        model = ActuationModel.from_dict(derived["actuation_model"])
    return model, VehicleGeometry(**derived["vehicle_geometry"]), value


def _planned_acceleration_intersection(coverage):
    """Intersect actual target ranges, never the feedback-corrected requests."""
    if not coverage:
        raise ContractError("runtime input support requires independent tracking measurements")
    lower = max(item["planned_acceleration_range_mps2"][0] for item in coverage.values())
    upper = min(item["planned_acceleration_range_mps2"][1] for item in coverage.values())
    if not lower < 0 < upper:
        raise ContractError("independent tracking target ranges have no shared braking and acceleration support")
    return lower, upper


def _tracking_planned_acceleration_coverage(run, expected_hash, expected_steps):
    if run["journal_sha256"] != expected_hash:
        raise ContractError("runtime input support tracking hash differs from the reproduced release")
    targets, first, last = [], None, None
    for row in run["records"]:
        if row.get("kind") != "measurement" or row.get("stage") == "warmup":
            continue
        audit = row.get("proposal_audit")
        if (not isinstance(audit, Mapping) or audit.get("control_frame") != row.get("source_before")
                or row.get("frame_binding_valid") is not True or row.get("applied_control_match") is not True):
            raise ContractError("runtime input support requires every source-bound acknowledged tracking target")
        targets.append(finite(audit.get("planned_acceleration_mps2"), "measured planned acceleration"))
        first, last = first or audit["control_frame"], audit["control_frame"]
    if not targets or len(targets) != expected_steps:
        raise ContractError("runtime input support does not cover the complete independently replayed schedule")
    declaration = run["manifest"].get("tracking_protocol")
    return {"source_run_dir": run["root"], "journal_sha256": run["journal_sha256"],
        "profile": declaration["profile"] if declaration is not None else "tracking-low-speed-v1",
        "sample_count": len(targets), "planned_acceleration_range_mps2": [min(targets), max(targets)],
        "first_control_source": first, "last_control_source": last}


def load_runtime_calibration_with_input_domain(path):
    """Load the full sealed release, then derive its observed input support.

    The original2.0/3.0 release and frozen follower are unchanged. Support is
    separate evidence, obtained only after the existing source refits, fixed
    response checks and actual-control replay succeed. Each tracking journal
    is reloaded with all sealed file hashes and matched to the reproduced
    release before intersecting its actual planned acceleration targets.
    This does not certify arbitrary transients or clip controller corrections.
    """
    path = Path(path).resolve()
    try:
        initial_hash = sha256_file(path)
    except OSError as exc:
        raise ContractError("cannot read the runtime calibration input-support source") from exc
    model, geometry, release = load_runtime_calibration(path)
    sources, hashes = release["sources"], release["source_journal_sha256"]
    if release["schema_version"] in (CONTROLLER_VERSION,PREVIEW_CONTROLLER_VERSION,ENGINEERING_CONTROLLER_VERSION):
        from .nominal_controller_release import REGION_PROFILES
        entries = {name: (sources["tracking"][name], hashes["tracking"][name],
            release["current_controller_replay"]["response_replays"][name]["replayed_control_steps"])
            for name in REGION_PROFILES}
        entries["independent_longitudinal"] = (sources["longitudinal_tracking"], hashes["longitudinal_tracking"],
            release["current_controller_replay"]["response_replays"]["independent_longitudinal"]["replayed_control_steps"])
        if release["schema_version"] == PREVIEW_CONTROLLER_VERSION:
            entries["independent_low_creep"] = (sources["tracking_creep"],hashes["tracking_creep"],
                release["current_controller_replay"]["response_replays"]["independent_low_creep"]["replayed_control_steps"])
    elif release["schema_version"] == COMPOSITE_VERSION:
        entries = {name: (sources["tracking"][name], hashes["tracking"][name],
                    release["current_controller_replay"]["response_replays"][name]["replayed_control_steps"])
                   for name in _composite_response_profiles(sources["tracking"])}
        if "longitudinal_tracking" in sources:
            entries["independent_longitudinal"] = (sources["longitudinal_tracking"], hashes["longitudinal_tracking"],
                release["current_controller_replay"]["response_replays"]["independent_longitudinal"]["replayed_control_steps"])
    else:
        entries = {"tracking": (sources["tracking"], hashes["tracking"],
            release["current_controller_replay"]["replayed_control_steps"])}
    coverage = {name: _tracking_planned_acceleration_coverage(_completed(path.parent/directory, "tracking"), digest, steps)
                for name, (directory, digest, steps) in entries.items()}
    lower, upper = _planned_acceleration_intersection(coverage)
    if sha256_file(path) != initial_hash:
        raise ContractError("runtime calibration changed while deriving its input support")
    evidence = {"schema_version": "fail2drive-runtime-input-domain-1.0",
        "derivation": "intersection_of_independently_verified_tracking_planned_acceleration_ranges",
        "planned_acceleration_min_mps2": lower, "planned_acceleration_max_mps2": upper,
        "source_coverage": coverage, "total_verified_control_steps": sum(item["sample_count"] for item in coverage.values()),
        "release_file_sha256": initial_hash,
        "limitations": ["observed target range intersection;not exhaustive interior or arbitrary transient validation",
            "planned trajectory targets only;feedback-corrected requests and frozen follower are unchanged"]}
    return model, geometry, release, evidence


def verify_runtime_full_physics(release, diagnostic):
    """Optional4.0 setup identity proof, separate from old vehicle hashes."""
    from .physics_diagnostic import verify_runtime_full_physics as verify
    return verify(release, diagnostic)
