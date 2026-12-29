"""Reproducible nominal feedforward for owned, unscored response tests only.

The strict static identification report remains failed. This separate artifact
does not certify its inverse, the feedback controller, or an official agent.
"""
from __future__ import annotations

import math
import os
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from .actuation_model import ActuationModel
from .actuation_fit import fit_actuation_candidate
from .calibration_artifacts import load_calibration_run, load_json, sha256_file, _equivalent_model
from .contracts import ContractError, finite

SCHEMA = "fail2drive-nominal-feedforward-1.0"
PROVENANCE = "measurement_nominal_unverified"


def derive_nominal_feedforward(input_dir, *, output_dir):
    """Use all original retained samples; never select by their residuals."""
    run = load_calibration_run(input_dir)
    manifest = run["manifest"]
    if manifest["mode"] != "probe" or not manifest["completed"] or not manifest["cleanup_ok"]:
        raise ContractError("nominal feedforward requires a completed safely cleaned raw probe")
    report = fit_actuation_candidate(run["records"], calibration_id="probe_"+run["journal_sha256"][:16])
    diagnostics = report["diagnostics"]
    if (report["status"] != "insufficient_data" or report["actuation_model"] is not None
            or not diagnostics.get("monitoring_coverage")
            or not diagnostics.get("rejection_categories")
            or not set(diagnostics["rejection_categories"]).issubset({"model_mismatch", "insufficient_input_support"})):
        raise ContractError("nominal path requires valid raw evidence rejected only for static fit/input support")
    coefficients = diagnostics.get("coefficients")
    if not isinstance(coefficients, dict) or set(coefficients) != {"b0", "b1", "throttle_gain", "brake_gain"}:
        raise ContractError("nominal source has no complete full-sample static estimate")
    values = {key: finite(value, "nominal coefficient") for key, value in coefficients.items()}
    minimum, maximum = (finite(v, "measured speed") for v in diagnostics.get("measured_speed_range_mps", ()))
    if (values["throttle_gain"] <= 0 or values["brake_gain"] <= 0 or not 0 < minimum < maximum
            or diagnostics.get("design_rank") != 4 or not 0 < diagnostics.get("design_condition", math.inf) <= 1e6):
        raise ContractError("nominal fit needs positive physical gains, full rank and actual moving support")
    levels = diagnostics.get("validation", {}).get("control_levels", [])
    if len(levels) != 5 or any(len(level.get("qualified_control_blocks", [])) < 2 for level in levels):
        raise ContractError("nominal source requires two measured physical blocks of every raw input level")
    source = diagnostics.get("source_fingerprint")
    required = ("type_id", "client_version", "server_version", "physics_signature_sha256", "bounding_box_signature_sha256")
    if not isinstance(source, dict) or any(not isinstance(source.get(key), str) or not source[key] for key in required):
        raise ContractError("nominal source lacks its actual vehicle/build fingerprint")
    model = ActuationModel("nominal_"+run["journal_sha256"][:16], source["type_id"], (0., maximum),
        (values["b0"], values["b0"]+values["b1"]*maximum),
        (values["throttle_gain"],)*2, (values["brake_gain"],)*2, None, None, PROVENANCE, "straight_only")
    return {"schema_version": SCHEMA, "purpose": "actuator_calibration_not_evaluation",
        "status": "nominal_available_for_owned_calibration", "nominal_model": model.to_dict(),
        "source_run_dir": Path(os.path.relpath(run["root"], Path(output_dir).resolve())).as_posix(),
        "source_journal_file_sha256": run["journal_sha256"], "source_fingerprint": source,
        "static_identification_report": report,
        "measured_speed_range_mps": [minimum, maximum],
        "zero_to_minimum_measured_speed_is_extrapolation": True,
        "permitted_use": "explicit_owned_straight_tracking_calibration_only",
        "nominal_static_fit_passed": False, "independent_closed_loop_passed": False,
        "runtime_verified": False, "actuation_calibrated": False, "formal_evaluation_ready": False,
        "limitations": ["memoryless affine feedforward is an approximation, not a verified powertrain inverse",
            "raw gear-transition and short input-block failures remain in the original strict fit report",
            "all real closed-loop response criteria and physical audits remain required",
            "no moving steering or official-agent runtime is authorized by this artifact"]}


def load_nominal_feedforward(path):
    """Refit the original sealed journal before returning an unverified map."""
    path = Path(path).resolve()
    value = load_json(path)
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA:
        raise ContractError("unexpected nominal feedforward artifact")
    relative = value.get("source_run_dir")
    if not isinstance(relative, str) or not relative:
        raise ContractError("nominal source run directory is missing")
    derived = derive_nominal_feedforward(path.parent/relative, output_dir=path.parent)
    comparable = dict(value, source_run_dir=Path(relative).as_posix())
    if not _equivalent_model(comparable, derived):
        raise ContractError("nominal feedforward differs from its full sealed-source recomputation")
    model = ActuationModel.from_dict(derived["nominal_model"])
    evidence = {**derived["source_fingerprint"], "nominal_feedforward_source": str(path),
        "nominal_feedforward_file_sha256": sha256_file(path),
        "source_journal_file_sha256": derived["source_journal_file_sha256"],
        "nominal_static_fit_passed": False, "independent_closed_loop_passed": False,
        "runtime_verified": False, "nominal_permitted_use": derived["permitted_use"]}
    return model, evidence


def require_owned_nominal(model, evidence):
    """A caller-supplied boolean/evidence dictionary alone cannot grant access."""
    if not isinstance(evidence, dict) or not isinstance(evidence.get("nominal_feedforward_source"), str):
        raise ContractError("owned nominal tracking requires its reproducible source artifact")
    if evidence.get("steering_candidate_path") is not None:
        rebuilt, expected, _ = load_nominal_steering_candidate(evidence["steering_candidate_path"],
            nominal_feedforward=evidence["nominal_feedforward_source"], allow_unverified_speed=True)
    else:
        rebuilt, expected = load_nominal_feedforward(evidence["nominal_feedforward_source"])
    if not _equivalent_model(model.to_dict(), rebuilt.to_dict()) or evidence != expected:
        raise ContractError("owned nominal model or evidence differs from its sealed source")


def load_nominal_steering_candidate(path, *, nominal_feedforward, allow_unverified_speed=False):
    """Compose actual lookup geometry solely for an explicit owned response test."""
    if allow_unverified_speed is not True:
        raise ContractError("nominal steering composition requires explicit owned-calibration permission")
    from .calibration_release import verify_runtime_vehicle
    from .composite_actuation import CompositeActuationModel
    from .contracts import VehicleGeometry
    from .steering_mapping import SteeringLookup, fit_steering_lookup
    path = Path(path).resolve()
    report = load_json(path)
    relative = report.get("source_run_dir") if isinstance(report, dict) else None
    if not isinstance(relative, str) or not relative:
        raise ContractError("steering lookup has no original sealed source")
    run = load_calibration_run(path.parent/relative)
    if (run["manifest"]["mode"] != "probe" or not run["manifest"]["completed"] or not run["manifest"]["cleanup_ok"]
            or run["journal_sha256"] != report.get("source_journal_file_sha256")):
        raise ContractError("steering lookup source is incomplete, changed or failed cleanup")
    derived = fit_steering_lookup(run["records"])
    if (report.get("status") != "candidate_available" or derived["status"] != "candidate_available"
            or not _equivalent_model(report.get("steering_lookup"), derived["steering_lookup"])
            or not _equivalent_model(report.get("vehicle_geometry"), derived["vehicle_geometry"])):
        raise ContractError("steering lookup or geometry differs from the original sealed measurements")
    longitudinal, evidence = load_nominal_feedforward(nominal_feedforward)
    nominal_path = Path(nominal_feedforward).resolve()
    nominal = load_json(nominal_path)
    original = load_calibration_run(nominal_path.parent/nominal["source_run_dir"])
    box = original["records"][0]["observation"]["vehicle"]["bounding_box"]
    compatibility = verify_runtime_vehicle({"source_fingerprint": evidence,
        "source_bounding_box": {key: box[key] for key in ("center_actor_m", "extent_m", "rotation_deg")},
        "vehicle_geometry": derived["vehicle_geometry"]}, run["records"][0]["observation"])
    compatibility.pop("vehicle_geometry")
    compatibility["comparison_purpose"] = "source_identity_only; fitted_geometry_already_uses_steering_source_center"
    model = CompositeActuationModel(longitudinal, SteeringLookup.from_dict(derived["steering_lookup"]),
                                     allow_unverified_speed=True)
    combined = {**derived["source_fingerprint"], **{key: value for key, value in evidence.items()
            if key not in ("type_id", "client_version", "server_version", "physics_signature_sha256", "bounding_box_signature_sha256")},
        "longitudinal_source_fingerprint": evidence,
        "longitudinal_steering_reference_compatibility": compatibility,
        "steering_candidate_path": str(path), "steering_candidate_file_sha256": sha256_file(path),
        "steering_source_journal_file_sha256": run["journal_sha256"],
        "steering_source_fingerprint": derived["source_fingerprint"],
        "steering_source_bounding_box": {key: run["records"][0]["observation"]["vehicle"]["bounding_box"][key]
                                         for key in ("center_actor_m", "extent_m", "rotation_deg")},
        "steering_source_vehicle_geometry": derived["vehicle_geometry"],
        "steering_speed_testing_opt_in": True,
        "composition_permitted_use": "explicit_owned_steering_tracking_calibration_only"}
    return model, combined, VehicleGeometry(**derived["vehicle_geometry"])


def nominal_steering_registration(evidence, reference_geometry, observation):
    """Apply the existing vehicle-reference proof, without changing its bounds."""
    from dataclasses import asdict
    from .calibration_release import verify_runtime_vehicle
    if not _equivalent_model(asdict(reference_geometry), evidence.get("steering_source_vehicle_geometry")):
        raise ContractError("calibration geometry differs from its sealed steering source reference")
    reference = {"source_fingerprint": evidence["steering_source_fingerprint"],
        "source_bounding_box": evidence["steering_source_bounding_box"],
        "vehicle_geometry": asdict(reference_geometry)}
    verification = verify_runtime_vehicle(reference, observation)
    return deepcopy({"schema_version": "fail2drive-tracking-reference-registration-1.0",
        "reference_geometry": asdict(reference_geometry), "registered_geometry": verification["vehicle_geometry"],
        "reference_source_fingerprint": reference["source_fingerprint"],
        "reference_bounding_box": reference["source_bounding_box"],
        "actual_setup_observation_source": observation["source"],
        "actual_setup_observation_sha256": hashlib.sha256(json.dumps(observation, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "verification": verification,
        "purpose": "actual_geometric_center_registration_before_first_tracking_frame; physical_dimensions_unchanged"})


def verify_nominal_tracking_registration(run, model, *, verified_evidence=None):
    """Recompute source registration and both declarations from sealed setup."""
    from .contracts import VehicleGeometry
    from .calibration_protocols import tracking_protocol
    manifest = run["manifest"]
    proof = manifest.get("tracking_geometry_registration")
    if not isinstance(proof, dict):
        raise ContractError("nominal steering tracking lacks its actual setup registration proof")
    evidence = verified_evidence if verified_evidence is not None else manifest.get("model_evidence")
    require_owned_nominal(model, evidence)
    descriptor = manifest.get("files", {}).get("setup")
    if not isinstance(descriptor, dict):
        raise ContractError("nominal steering registration requires its sealed setup observations")
    setup = Path(run["root"])/descriptor["path"]
    if sha256_file(setup) != descriptor["sha256"]:
        raise ContractError("tracking setup registration evidence changed after sealing")
    observations = [row["observation"] for line in setup.read_text(encoding="utf-8").splitlines()
        if isinstance(row := json.loads(line), dict) and isinstance(row.get("observation"), dict)
        and row["observation"].get("source") == proof.get("actual_setup_observation_source")]
    if len(observations) != 1:
        raise ContractError("actual tracking registration observation is not unique in the sealed setup")
    reference_geometry = VehicleGeometry(**evidence["steering_source_vehicle_geometry"])
    expected = nominal_steering_registration(evidence, reference_geometry, observations[0])
    if not _equivalent_model(proof, expected):
        raise ContractError("tracking registration differs from the original source and actual setup proof")
    geometry = VehicleGeometry(**expected["registered_geometry"])
    declaration = manifest.get("tracking_protocol") or {}
    requested = tracking_protocol(declaration.get("profile"), model, declaration.get("replan_hz"), geometry=reference_geometry)
    actual = tracking_protocol(declaration.get("profile"), model, declaration.get("replan_hz"), geometry=geometry)
    if (not _equivalent_model(manifest.get("requested_tracking_protocol"), requested)
            or not _equivalent_model(manifest.get("steering_geometry"), expected["registered_geometry"])
            or not _equivalent_model(declaration, actual)):
        raise ContractError("requested/registered tracking geometry or frozen protocol changed")
    return geometry
