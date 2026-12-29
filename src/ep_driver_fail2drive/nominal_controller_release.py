"""Sealed behavioral controller proof; the static nominal fit remains failed."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib,json
from pathlib import Path
from nine_grid.control_envelope import NUMERICAL_TOLERANCE

from .calibration_analysis import CalibrationCriteria, analyze_calibration_records, response_policy_from_manifest
from .calibration_artifacts import load_json, sha256_file, _equivalent_model
from .calibration_protocols import (LEGACY_STEERING_TRACKING_PROFILES, MODERATE_STEERING_TRACKING_PROFILE,
    HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE, HIGH_SPEED_TRACKING_PROFILE)
from .calibration_release import (_completed, replay_tracking, verify_runtime_vehicle,
    _tracking_planned_acceleration_coverage, _planned_acceleration_intersection,
    execution_controller_from_manifest)
from .contracts import ContractError, VehicleGeometry, finite
from .controller_domain import DOMAIN_VERSION, ENVELOPE_POLICY, numeric_control_envelope, validate_domain
from .execution_feedback import CausalFeedback
from .nominal_actuation import load_nominal_steering_candidate
from .physics_diagnostic import canonical_physics_configuration
from .verified_controller import VerifiedNominalControllerModel
from .calibration_protocols import LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE

VERSION = "fail2drive-runtime-controller-4.0"
PREVIEW_VERSION = "fail2drive-runtime-controller-4.1"
ENGINEERING_VERSION = "fail2drive-runtime-controller-4.2"
REQUIRED_RESPONSE_POLICY_VERSION = "actual-zero-target-terminal-response-3.1"
REGION_PROFILES = (LEGACY_STEERING_TRACKING_PROFILES[0], MODERATE_STEERING_TRACKING_PROFILE,
                   HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE)


def _response(run):
    manifest = run["manifest"]
    if response_policy_from_manifest(manifest) != REQUIRED_RESPONSE_POLICY_VERSION:
        raise ContractError("controller4.0 requires fresh frozen3.1 no-relaunch response evidence")
    if manifest.get("response_criteria") != asdict(CalibrationCriteria()):
        raise ContractError("controller4.0 requires unchanged numerical response criteria")
    if manifest.get("unverified_nominal_calibration_opt_in") is not True:
        raise ContractError("response source did not declare the nominal controller calibration")
    report = analyze_calibration_records(run["records"], mode="tracking", completed=True,
        criteria=CalibrationCriteria(), tracking_protocol=manifest.get("tracking_protocol"),
        response_policy_version=REQUIRED_RESPONSE_POLICY_VERSION,
        execution_controller=manifest.get('execution_controller'),
        execution_controller_sha256=manifest.get('execution_controller_sha256'))
    if not report["response_checks_passed"]:
        raise ContractError("actual controller response failed: "+str(report["reasons"]))
    return report


def _summary(response):
    result = deepcopy(response)
    result.get("metrics", {}).get("steering_response", {}).pop("sample_evidence", None)
    result.get("metrics", {}).pop("all_source_bound_measurements",None)
    return result


def _creep_response(run):
    """An additional diagnostic is necessary but grants no authority alone."""
    manifest=run["manifest"]
    if (response_policy_from_manifest(manifest)!=REQUIRED_RESPONSE_POLICY_VERSION
            or manifest.get("response_criteria")!=asdict(CalibrationCriteria())
            or manifest.get("unverified_nominal_calibration_opt_in") is not True):
        raise ContractError("controller4.1 requires the unchanged fresh low-creep diagnostic policy")
    report=analyze_calibration_records(run["records"],mode="tracking",completed=True,
        criteria=CalibrationCriteria(),tracking_protocol=manifest.get("tracking_protocol"),
        response_policy_version=REQUIRED_RESPONSE_POLICY_VERSION,
        execution_controller=manifest.get('execution_controller'),
        execution_controller_sha256=manifest.get('execution_controller_sha256'))
    if (report.get("profile")!=LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE
            or report.get("diagnostic_checks_passed") is not True
            or report.get("runtime_verified") is not False
            or report.get("response_checks_passed") is not False):
        raise ContractError("actual low-creep diagnostic failed: "+str(report.get("reasons")))
    return report


def _corner_coverage(run, response):
    declaration = run["manifest"]["tracking_protocol"]
    metrics = response["metrics"]["steering_response"]
    groups = {}
    for label, info in metrics["groups"].items():
        level, direction = label.split(":")
        key = str((float(level), direction))
        speeds = [finite(sample["interval_speed_mps"], "actual corner speed")
            for sample in metrics["sample_evidence"] if sample.get("steady_group") == key]
        if not speeds:
            raise ContractError("accepted steering response has no actual steady corner speed evidence")
        groups[label] = {"samples": len(speeds), "actual_speed_range_mps": [min(speeds), max(speeds)],
            "wheel_target_error_rad": info["wheel_target_error_rad"],
            "center_yaw_wheel_error_rad": info["center_yaw_wheel_error_rad"],
            "geometric_center_beta_residual_rad": info["geometric_center_beta_residual_rad"]}
    target = max(part["target_speed_mps"] for part in declaration["phases"])
    ceiling = min(target, min(info["actual_speed_range_mps"][1] for info in groups.values()))
    return {"nominal_target_speed_mps": target, "groups": groups,
        "all_directions_levels_measured_speed_ceiling_mps": ceiling}


def _guard_equivalence(run, calibrated, runtime):
    """Compare the new guard only within its declared subset of calibration."""
    controller=execution_controller_from_manifest(run['manifest'])
    projected=controller is not None and controller.forward_velocity_projection
    estimator = (CausalFeedback(20,forward_only=True,planar_stop_acquisition=True)
        if getattr(controller,'planar_stop_acquisition',False) else
        (CausalFeedback(20,forward_only=True) if projected else CausalFeedback(20)))
    prior, inside, outside = None, 0, []
    for row in run["records"]:
        if row.get("kind") not in ("initial_measurement", "measurement"):
            continue
        current = estimator.update(row["observation"])
        audit = row.get("proposal_audit")
        if audit is not None:
            delta = finite(audit["planned_steering_rad"], "replayed steering target")
            if prior is None:
                raise ContractError("domain guard equivalence has no causal source motion")
            if runtime._envelope.union_supports(prior.speed_mps, delta, numerical_tolerance=NUMERICAL_TOLERANCE):
                expected = calibrated.steering_command(prior.speed_mps, delta)
                actual = runtime.steering_command(prior.speed_mps, delta)
                if abs(expected["steer"]-actual["steer"]) > 1e-10:
                    raise ContractError("runtime union wrapper changes measured steering commands inside its admitted domain")
                inside += 1
            else:
                outside.append({"source_frame": prior.stamp.world_frame, "speed_mps": prior.speed_mps,
                    "steering_rad": delta})
        prior = current
    return {"inside_union_command_equivalence_steps": inside,
        "calibration_samples_outside_admitted_runtime_subset": len(outside),
        "outside_subset_source_evidence": outside,
        "scope": "full follower replay is independent;calibration overshoot outside conservative runtime subset is not runtime admission"}


def derive_nominal_controller_release(nominal_feedforward, steering_candidate, tracking_paths, *, longitudinal_tracking,
                                     tracking_creep=None,qualification_freeze=None):
    engineering=qualification_freeze is not None
    if engineering:
        from .controller_qualification42 import (validate_freeze,require_current_implementation,
            require_prospective_mechanical_source,require_stress_source_implementation,
            stress_source_report,scope_declaration,observed_motion_characterization)
        qualification_freeze=validate_freeze(qualification_freeze)
        require_current_implementation(qualification_freeze,Path(__file__).resolve().parents[2])
        if tracking_creep is None:raise ContractError("controller4.2 requires the complete original v8 stress source")
    stress_qualification=None
    source_vehicle_compatibility={}
    preview=tracking_creep is not None
    if not isinstance(tracking_paths, dict) or set(tracking_paths) != set(REGION_PROFILES):
        raise ContractError("controller4.0 requires exactly independent low-wide, middle and conservative-high response profiles")
    calibrated, evidence, geometry = load_nominal_steering_candidate(steering_candidate,
        nominal_feedforward=nominal_feedforward, allow_unverified_speed=True)
    nominal_bundle = load_json(nominal_feedforward)
    reference = {"source_fingerprint": evidence["steering_source_fingerprint"],
        "source_bounding_box": evidence["steering_source_bounding_box"], "vehicle_geometry": asdict(geometry)}
    paths = {**tracking_paths, "independent_longitudinal": longitudinal_tracking}
    if preview:
        paths["independent_low_creep"]=tracking_creep
    runs, responses, replays, hashes, coverage, corners, full_physics, identities = {}, {}, {}, {}, {}, {}, {}, set()
    controller_descriptor=controller_sha=None
    for name in (*REGION_PROFILES, "independent_longitudinal",*(("independent_low_creep",) if preview else ())):
        run = _completed(paths[name], "tracking")
        manifest = run["manifest"]
        expected_profile = (HIGH_SPEED_TRACKING_PROFILE if name == "independent_longitudinal" else
            LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE if name == "independent_low_creep" else name)
        if (manifest.get("tracking_protocol") or {}).get("profile") != expected_profile:
            raise ContractError("response path does not match its declared frozen profile: "+name)
        if engineering and name!="independent_low_creep":
            require_prospective_mechanical_source(run,qualification_freeze,expected_profile)
        elif engineering:
            require_stress_source_implementation(run,qualification_freeze)
        execution_controller=execution_controller_from_manifest(manifest)
        if preview:
            if execution_controller is None:
                raise ContractError("controller4.1 requires all five fresh sources to declare the preview PI controller")
            if controller_descriptor is None:
                controller_descriptor,controller_sha=execution_controller.to_dict(),execution_controller.sha256
            elif execution_controller.to_dict()!=controller_descriptor or execution_controller.sha256!=controller_sha:
                raise ContractError("controller4.1 response sources use different execution controllers")
        elif execution_controller is not None:
            raise ContractError("controller4.0 cannot certify a new execution controller;fresh4.1 evidence is required")
        measured = manifest.get("model_evidence") or {}
        if (measured.get("nominal_feedforward_file_sha256") != evidence["nominal_feedforward_file_sha256"]
                or measured.get("source_journal_file_sha256") != evidence["source_journal_file_sha256"]):
            raise ContractError("response was measured with another nominal source")
        if name in REGION_PROFILES and measured.get("steering_candidate_file_sha256") != evidence["steering_candidate_file_sha256"]:
            raise ContractError("response was measured with another steering lookup")
        initial = next((row["observation"] for row in run["records"] if row.get("kind") == "initial_measurement"), None)
        if initial is None or initial["source"]["episode_id"] in identities or run["journal_sha256"] in hashes.values():
            raise ContractError("controller response sources must be distinct complete physical episodes")
        identities.add(initial["source"]["episode_id"])
        compatibility = verify_runtime_vehicle(reference, initial)
        if engineering and name=="independent_low_creep":
            response,stress_qualification=stress_source_report(run)
        else:
            response = _creep_response(run) if name=="independent_low_creep" else _response(run)
        replay_model = calibrated if name in REGION_PROFILES else calibrated.longitudinal
        replay = replay_tracking(run, replay_model, nominal_evidence=evidence if name in REGION_PROFILES else None)
        configuration = canonical_physics_configuration(manifest.get("full_physics_diagnostic"))
        full_physics[name] = configuration
        hashes[name] = run["journal_sha256"]
        runs[name], responses[name], replays[name] = run, response, replay
        coverage[name] = _tracking_planned_acceleration_coverage(run, hashes[name], replay["replayed_control_steps"])
        source_vehicle_compatibility[name]=compatibility
        if not (engineering and name=="independent_low_creep"):
            responses[name]["actual_vehicle_compatibility"] = compatibility
        if name in REGION_PROFILES:
            corners[name] = _corner_coverage(run, response)
    baseline = full_physics[REGION_PROFILES[0]]
    if any(item["known_values"] != baseline["known_values"] or item["unavailable_fields"] != baseline["unavailable_fields"]
           for item in full_physics.values()):
        raise ContractError("controller response sources have different known public physics configurations")
    controller = replays[REGION_PROFILES[0]]["follower_config"]
    if any(item["follower_config"] != controller for item in replays.values()):
        raise ContractError("response sources do not replay with the same current controller parameters")
    if preview and any(item.get("execution_controller")!=controller_descriptor
            or item.get("execution_controller_sha256")!=controller_sha for item in replays.values()):
        raise ContractError("controller4.1 command replay changed the sealed preview PI parameters")
    authority_coverage=({name:coverage[name] for name in (*REGION_PROFILES,"independent_longitudinal")}
                        if engineering else coverage)
    lower, upper = _planned_acceleration_intersection(authority_coverage)
    binding = {"nominal_file_sha256": evidence["nominal_feedforward_file_sha256"],
        "nominal_journal_sha256": evidence["source_journal_file_sha256"],
        "steering_file_sha256": evidence["steering_candidate_file_sha256"],
        "steering_journal_sha256": evidence["steering_source_journal_file_sha256"],
        "tracking_journal_sha256": hashes, "follower_config": controller,
        "response_policy_version": REQUIRED_RESPONSE_POLICY_VERSION,
        "physics_known_configuration_sha256": baseline["known_configuration_sha256"],
        "envelope_policy": ENVELOPE_POLICY}
    if preview:
        binding.update(execution_controller=controller_descriptor,execution_controller_sha256=controller_sha)
    if engineering:
        binding.update(qualification_freeze_sha256=qualification_freeze["qualification_freeze_sha256"],
            qualification_policy_sha256=qualification_freeze["policy_sha256"])
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    domain = {"schema_version": DOMAIN_VERSION, "response_evidence_sha256": digest,
        "envelope_policy": dict(ENVELOPE_POLICY), "regions": [{"profile": name,
            "speed_max_mps": corners[name]["all_directions_levels_measured_speed_ceiling_mps"],
            "steering_abs_max_rad": max(runs[name]["manifest"]["tracking_protocol"]["steering_peak_levels_rad"]),
            "planned_acceleration_min_mps2": coverage[name]["planned_acceleration_range_mps2"][0],
            "planned_acceleration_max_mps2": coverage[name]["planned_acceleration_range_mps2"][1],
            "journal_sha256": hashes[name]} for name in REGION_PROFILES]}
    validate_domain(domain)
    runtime = VerifiedNominalControllerModel(calibrated.longitudinal, calibrated.steering, domain)
    equivalence = {name: _guard_equivalence(runs[name], calibrated, runtime) for name in REGION_PROFILES}
    static = nominal_bundle["static_identification_report"]
    result={"schema_version": ENGINEERING_VERSION if engineering else PREVIEW_VERSION if preview else VERSION, "runtime_verified": True, "independent_closed_loop_passed": True,
        "nominal_static_fit_passed": False, "formal_evaluation_ready": False,
        "purpose": "bounded_controller_behavioral_response_not_official_score_or_exact_static_inverse",
        **reference, "actuation_model": runtime.to_dict(), "controller_response_domain": domain,
        "control_envelope": runtime.control_envelope, "requires_state_dependent_steering_domain": True,
        "operating_speed_max_mps": domain["regions"][-1]["speed_max_mps"],
        "operating_steering_abs_max_rad": domain["regions"][0]["steering_abs_max_rad"],
        "planned_acceleration_min_mps2": lower, "planned_acceleration_max_mps2": upper,
        "response_policy_version": REQUIRED_RESPONSE_POLICY_VERSION,
        "response_evidence_sha256": digest, "source_binding": binding,
        "source_journal_sha256": {"nominal": evidence["source_journal_file_sha256"],
            "steering": evidence["steering_source_journal_file_sha256"],
            "tracking": {name: hashes[name] for name in REGION_PROFILES},
            "longitudinal_tracking": hashes["independent_longitudinal"]},
        "full_physics_configuration": {**baseline, "source_known_configuration_sha256":
            {name: item["known_configuration_sha256"] for name,item in full_physics.items()}},
        "observed_corner_coverage": corners,
        "tracking_responses": {name: _summary(responses[name]) for name in REGION_PROFILES},
        "longitudinal_tracking_response": _summary(responses["independent_longitudinal"]),
        "current_controller_replay": {"follower_config": controller, "current_follower_commands_reproduced": True,
            "total_replayed_control_steps": sum(item["replayed_control_steps"] for item in replays.values()),
            "response_replays": replays, "runtime_union_wrapper_equivalence": equivalence},
        "nominal_static_identification": {"status": static["status"], "reasons": static["diagnostics"]["reasons"],
            "retained_samples": static["diagnostics"]["retained_samples"],
            "train_rmse_mps2": static["diagnostics"].get("train_rmse_mps2")},
        "limitations": ["static affine inverse remains an approximation rejected by its original strict fit",
            "low-speed terminal physics remains nonlinear;behavioral stable-stop evidence is not exact acceleration tracking",
            "planned C2 inner envelope shrinks the measured region union before its speed boundaries",
            "union rectangles interpolate finite observations;not exhaustive transient or zero-speed steering certification",
            "unknown public physics fields remain explicitly unauthenticated",
            "internal engine rpm, processed UE brake and tire solver state were not observed by the public configuration proof",
            "natural official route execution and scores require separate closed-loop evaluation"]}
    if preview:
        result.update(execution_controller=controller_descriptor,execution_controller_sha256=controller_sha,
            low_creep_diagnostic=deepcopy(responses["independent_low_creep"]) if engineering else _summary(responses["independent_low_creep"]))
        result["source_journal_sha256"]["tracking_creep"]=hashes["independent_low_creep"]
        result["current_controller_replay"].update(execution_controller=controller_descriptor,
            execution_controller_sha256=controller_sha)
        result["purpose"]="bounded_preview_velocity_PI_behavioral_response_not_static_inverse_or_official_score"
        result["limitations"].append("preview PI does not use the rejected nominal acceleration inverse;the nominal artifact remains source provenance only")
    if engineering:
        result.update(qualification_freeze=qualification_freeze,qualification_policy=qualification_freeze["policy"],
            low_creep_semantic_qualification=stress_qualification,source_vehicle_compatibility=source_vehicle_compatibility,
            observed_motion_characterization={name:observed_motion_characterization(run) for name,run in runs.items()},
            **scope_declaration())
        result["purpose"]="prospectively_qualified_bounded_research_tracking_not_precision_inverse_or_official_score"
        result["limitations"].extend([
            "original v8 precision FAIL and all source measurements are retained;not relabelled as PASS",
            "actual acceleration/jerk peaks and first-motion delay are disclosed, not certified comfort or acceleration limits",
            "planned acceleration input support is not an actual vehicle acceleration bound",
            "A/B natural official operational receipts are separately required before declaring the evaluation chain operational"])
    return result


def load_nominal_controller_release(path):
    path = Path(path).resolve()
    value = load_json(path)
    sources = value.get("sources") if isinstance(value, dict) else None
    engineering=isinstance(value,dict) and value.get("schema_version")==ENGINEERING_VERSION
    preview=isinstance(value,dict) and value.get("schema_version") in (PREVIEW_VERSION,ENGINEERING_VERSION)
    expected_sources={"nominal_feedforward", "steering_candidate", "tracking", "longitudinal_tracking"}
    if preview:
        expected_sources.add("tracking_creep")
    if engineering:expected_sources.add("qualification_freeze")
    if (not isinstance(value, dict) or value.get("schema_version") not in (VERSION,PREVIEW_VERSION,ENGINEERING_VERSION) or not isinstance(sources, dict)
            or set(sources) != expected_sources
            or not isinstance(sources["tracking"], dict)):
        raise ContractError("controller4.0 must bind all four sealed response sources and original nominal/steering artifacts")
    qualification_freeze=None
    if engineering:
        from .controller_qualification42 import load_freeze
        qualification_freeze=load_freeze(path.parent/sources["qualification_freeze"])
    derived = derive_nominal_controller_release(path.parent/sources["nominal_feedforward"],
        path.parent/sources["steering_candidate"], {name:path.parent/directory for name,directory in sources["tracking"].items()},
        longitudinal_tracking=path.parent/sources["longitudinal_tracking"],
        **({"tracking_creep":path.parent/sources["tracking_creep"]} if preview else {}),
        **({"qualification_freeze":qualification_freeze} if engineering else {}))
    if not _equivalent_model({key:item for key,item in value.items() if key != "sources"}, derived):
        raise ContractError("controller4.0 cannot be reproduced from its original source measurements")
    calibrated, _, _ = load_nominal_steering_candidate(path.parent/sources["steering_candidate"],
        nominal_feedforward=path.parent/sources["nominal_feedforward"], allow_unverified_speed=True)
    model = VerifiedNominalControllerModel(calibrated.longitudinal, calibrated.steering, derived["controller_response_domain"])
    return model, VehicleGeometry(**derived["vehicle_geometry"]), value
