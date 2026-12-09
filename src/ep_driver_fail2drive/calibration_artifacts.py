"""Load sealed calibration evidence without modifying the captured run."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .contracts import ContractError

RUN_VERSION = "fail2drive-calibration-run-2.0"
PURPOSE = "actuator_calibration_not_evaluation"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_constant(value):
    raise ContractError("nonfinite JSON constant: " + value)


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ContractError(f"cannot read valid JSON evidence: {path}") from exc


def load_calibration_run(path):
    root = Path(path).resolve()
    manifest = load_json(root / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != RUN_VERSION
            or manifest.get("purpose") != PURPOSE or manifest.get("mode") not in ("probe", "tracking")):
        raise ContractError("unexpected calibration manifest")
    if type(manifest.get("completed")) is not bool or type(manifest.get("cleanup_ok")) is not bool:
        raise ContractError("calibration completion and cleanup must be explicit booleans")
    files = manifest.get("files")
    if not isinstance(files, dict) or "journal" not in files:
        raise ContractError("calibration evidence has not been sealed")
    paths = {}
    for name, descriptor in files.items():
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get("path"), str):
            raise ContractError("invalid calibration file descriptor")
        relative = Path(descriptor["path"])
        file_path = (root / relative).resolve()
        if relative.is_absolute() or not file_path.is_relative_to(root) or not file_path.is_file():
            raise ContractError("calibration file points outside its run directory or is missing")
        expected = descriptor.get("sha256")
        if not isinstance(expected, str) or sha256_file(file_path) != expected:
            raise ContractError("calibration evidence changed after sealing: " + name)
        paths[name] = file_path
    journal = paths["journal"]
    if journal.name != "journal.jsonl":
        raise ContractError("unexpected calibration journal filename")
    records = []
    try:
        with journal.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, 1):
                if not line.strip():
                    raise ContractError(f"empty journal record at line{index}")
                value = json.loads(line, parse_constant=_reject_constant)
                if not isinstance(value, dict):
                    raise ContractError(f"journal line{index} is not an object")
                if value.get("purpose") != PURPOSE:
                    raise ContractError(f"journal line{index} is not calibration evidence")
                records.append(value)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ContractError("invalid calibration journal") from exc
    return {"root": str(root), "manifest": manifest, "records": records,
            "journal_sha256": files["journal"]["sha256"]}


def load_candidate_evidence(path):
    """Bind a candidate to its unchanged fitted journal, not a declared label."""
    from .actuation_model import ActuationModel
    from .actuation_fit import fit_actuation_candidate
    path = Path(path).resolve()
    model_data = load_json(path)
    model = ActuationModel.from_dict(model_data)
    report = load_json(path.parent / "analysis.json")
    if (not isinstance(report, dict) or report.get("status") != "candidate_available"
            or model.provenance != "candidate_from_measurements"
            or report.get("actuation_model") != model_data):
        raise ContractError("candidate model differs from its measured fitting evidence")
    source_dir = report.get("source_run_dir")
    if not isinstance(source_dir, str) or not source_dir.strip():
        raise ContractError("candidate has no source calibration run")
    run = load_calibration_run((path.parent / source_dir).resolve())
    if (run["manifest"]["mode"] != "probe" or not run["manifest"]["completed"]
            or not run["manifest"]["cleanup_ok"]
            or run["journal_sha256"] != report.get("source_journal_file_sha256")):
        raise ContractError("candidate source probe is incomplete, changed or failed cleanup")
    # Refit before any SDK connection. A matching hash alone does not prove
    # that copied analysis/model metadata was derived from that journal.
    derived = fit_actuation_candidate(run["records"],
        calibration_id="probe_" + run["journal_sha256"][:16])
    if derived["status"] != "candidate_available" or not _equivalent_model(
            model_data, derived["actuation_model"]):
        raise ContractError("candidate cannot be reproduced from its sealed source measurements")
    fingerprint = derived["diagnostics"].get("source_fingerprint")
    diagnostics = report.get("diagnostics")
    if not isinstance(diagnostics, dict) or diagnostics.get("source_fingerprint") != fingerprint:
        raise ContractError("candidate vehicle fingerprint differs from its source measurements")
    required = ("type_id", "client_version", "server_version", "physics_signature_sha256", "bounding_box_signature_sha256")
    if not isinstance(fingerprint, dict) or any(not isinstance(fingerprint.get(k), str) for k in required):
        raise ContractError("candidate is missing its vehicle/build fingerprint")
    return model, fingerprint


def _equivalent_model(left, right):
    """Permit only numerical-library rounding, never changed model metadata."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equivalent_model(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equivalent_model(a, b) for a, b in zip(left, right))
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isclose(left, right, rel_tol=1e-8, abs_tol=1e-9)
    return type(left) is type(right) and left == right
