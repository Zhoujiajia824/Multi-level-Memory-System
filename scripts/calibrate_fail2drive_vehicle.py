"""Permanent actuator-calibration entry; separate from official scene evaluation.

sites is read-only; probe/tracking default to a connection-free dry run.
Fitting and analysis read immutable evidence and write new result directories.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ep_driver_fail2drive.calibration_analysis import CalibrationCriteria, analyze_calibration_records
from ep_driver_fail2drive.calibration_artifacts import load_calibration_run, load_candidate_evidence
from ep_driver_fail2drive.calibration_site import audit_calibration_site
from ep_driver_fail2drive.calibration_protocols import DEFAULT_PROBE_PROFILE, PROBE_PROFILES, probe_protocol
from ep_driver_fail2drive.contracts import ContractError, positive


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    sites = commands.add_parser("sites", help="read-only list of suitable existing-map spawn indices")
    runtime = [sites]
    for name in ("probe", "tracking"):
        child = commands.add_parser(name)
        runtime.append(child)
        child.add_argument("--run", action="store_true")
        child.add_argument("--exclusive-world", action="store_true")
        child.add_argument("--spawn-index", type=int)
        child.add_argument("--blueprint", default="vehicle.lincoln.mkz_2020")
        child.add_argument("--max-speed", type=float, default=5.)
        child.add_argument("--max-distance", type=float, default=80.)
        child.add_argument("--output-dir", type=Path)
        if name == "probe":
            child.add_argument("--profile", choices=PROBE_PROFILES, default=DEFAULT_PROBE_PROFILE)
        if name == "tracking":
            child.add_argument("--model", type=Path, required=True)
    recovery = commands.add_parser("recover", help="restore an empty world after a failed calibration cleanup")
    recovery.add_argument("--input-dir", type=Path, required=True)
    recovery.add_argument("--output-dir", type=Path)
    recovery.add_argument("--run", action="store_true")
    recovery.add_argument("--exclusive-world", action="store_true")
    runtime.append(recovery)
    for child in runtime:
        child.add_argument("--host", default="127.0.0.1")
        child.add_argument("--port", type=int, default=39000)
        child.add_argument("--timeout", type=float, default=120.)
    for name in ("fit", "analyze"):
        child = commands.add_parser(name)
        child.add_argument("--input-dir", type=Path, required=True)
        child.add_argument("--output-dir", type=Path)
    return result


def _output(path, action):
    path = path or ROOT / "test" / "calibration" / f"{action}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    path = path.resolve()
    if not path.is_relative_to((ROOT / "test").resolve()):
        raise ContractError("development calibration artifacts must remain under this checkout's test/")
    if path.exists():
        raise ContractError("output directory already exists; old calibration evidence is retained")
    return path


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _code_provenance():
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=normal"], cwd=ROOT,
                               capture_output=True, text=True, timeout=10, check=True).stdout
        return {"code_revision": revision, "code_dirty": bool(dirty.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"code_revision": None, "code_dirty": None}


def run(args, *, client_factory=None, sdk=None):
    if args.action in ("fit", "analyze"):
        evidence = load_calibration_run(args.input_dir)
        manifest = evidence["manifest"]
        completed = manifest["completed"] and manifest["cleanup_ok"]
        output = _output(args.output_dir, args.action)
        if output.is_relative_to(Path(evidence["root"])):
            raise ContractError("analysis must use a new directory outside the sealed input run")
        if args.action == "fit":
            if manifest["mode"] != "probe" or not completed:
                raise ContractError("candidate fitting requires a completed, safely cleaned probe run")
            from ep_driver_fail2drive.actuation_fit import fit_actuation_candidate
            report = fit_actuation_candidate(evidence["records"], calibration_id="probe_"+evidence["journal_sha256"][:16])
            report["source_journal_file_sha256"] = evidence["journal_sha256"]
            report["source_run_dir"] = os.path.relpath(evidence["root"], output)
            code = 0 if report["status"] == "candidate_available" else 2
        else:
            if not isinstance(manifest.get("response_criteria"), dict):
                raise ContractError("capture manifest is missing its frozen response criteria")
            try:
                criteria = CalibrationCriteria(**manifest["response_criteria"])
            except TypeError as exc:
                raise ContractError("capture manifest has malformed frozen response criteria") from exc
            report = analyze_calibration_records(evidence["records"], mode=manifest["mode"],
                                                completed=completed, criteria=criteria)
            report["source_journal_file_sha256"] = evidence["journal_sha256"]
            code = 0 if report["status"] in ("response_checks_passed", "probe_data_available") else 2
        output.mkdir(parents=True)
        _write(output / "analysis.json", report)
        if args.action == "fit" and report["actuation_model"] is not None:
            _write(output / "candidate_model.json", report["actuation_model"])
        return {"status": report["status"], "output_dir": str(output), "exit_code": code,
                "actuation_calibrated": False, "formal_evaluation_ready": False}
    if not 1 <= args.port <= 65535:
        raise ContractError("invalid CARLA port")
    positive(args.timeout, "timeout")
    model, model_evidence = None, None
    if args.action == "recover":
        evidence = load_calibration_run(args.input_dir)
        manifest = evidence["manifest"]
        if manifest["completed"] or manifest["cleanup_ok"]:
            raise ContractError("recovery requires a failed calibration with failed cleanup")
        output = _output(args.output_dir, args.action)
        if output.is_relative_to(Path(evidence["root"])):
            raise ContractError("recovery receipt must remain outside the sealed failed capture")
        if not args.run:
            return {"dry_run": True, "purpose": "calibration_cleanup_recovery", "world_modified": False,
                    "source_run_dir": evidence["root"], "output_dir": str(output)}
        if not args.exclusive_world:
            raise ContractError("world restoration requires --exclusive-world")
    if args.action in ("probe", "tracking"):
        positive(args.max_speed, "max_speed")
        positive(args.max_distance, "max_distance")
        output = _output(args.output_dir, args.action)
        protocol = probe_protocol(args.profile) if args.action == "probe" else None
        if protocol is not None and any(value is not None and value >= args.max_speed
                for segment in protocol["segments"]
                for value in (segment["until_speed_mps"], segment["speed_ceiling_mps"],
                              segment["entry_speed_range_mps"][1] if segment["entry_speed_range_mps"] else None)):
            raise ContractError("selected probe profile requires its targets and domains below the speed bound")
        if args.action == "tracking":
            model, model_evidence = load_candidate_evidence(args.model)
            if model.provenance != "candidate_from_measurements" or model.vehicle_type_id != args.blueprint:
                raise ContractError("tracking requires a measured candidate for the requested vehicle")
        if not args.run:
            return {"dry_run": True, "purpose": "actuator_calibration_not_evaluation", "mode": args.action,
                    "host": args.host, "port": args.port, "spawn_index": args.spawn_index,
                    "blueprint": args.blueprint, "output_dir": str(output),
                    "speed_limit_mps": args.max_speed, "distance_limit_m": args.max_distance,
                    "probe_protocol": protocol,
                    "response_criteria": asdict(CalibrationCriteria()), "world_modified": False}
        if not args.exclusive_world or args.spawn_index is None or args.spawn_index < 0:
            raise ContractError("execution requires --exclusive-world and an explicit --spawn-index")
    if sdk is None:
        import carla as sdk
    if client_factory is None:
        client_factory = sdk.Client
    client = client_factory(args.host, args.port)
    client.set_timeout(args.timeout)
    if args.action == "recover":
        from ep_driver_fail2drive.calibration_recovery import recover_calibration_world
        output.mkdir(parents=True)
        try:
            report = recover_calibration_world(client, evidence=evidence, exclusive_world=True)
        except (ContractError, RuntimeError, OSError, ValueError) as exc:
            _write(output / "recovery.json", {"status": "recovery_failed", "error_type": type(exc).__name__,
                "error": str(exc), "source_run_dir": evidence["root"],
                "actuation_calibrated": False, "formal_evaluation_ready": False})
            raise
        report.update(source_run_dir=evidence["root"], source_journal_file_sha256=evidence["journal_sha256"])
        _write(output / "recovery.json", report)
        return {**report, "output_dir": str(output)}
    if args.action == "sites":
        world = client.get_world()
        road = world.get_map()
        sites = []
        for index, pose in enumerate(road.get_spawn_points()):
            audit = audit_calibration_site(road, pose, driving_lane_type=sdk.LaneType.Driving)
            if audit["suitable"]:
                sites.append({"spawn_index": index, "route_length_m": audit["route_length_m"],
                              "minimum_lane_width_m": audit["minimum_lane_width_m"]})
        return {"read_only": True, "map": road.name, "sites": sites, "exit_code": 0 if sites else 2}
    from ep_driver_fail2drive.calibration_session import run_owned_calibration
    return run_owned_calibration(client, sdk, mode=args.action, output_dir=output,
                                 spawn_index=args.spawn_index, blueprint_id=args.blueprint,
                                 exclusive_world=True, model=model, speed_limit_mps=args.max_speed,
                                 distance_limit_m=args.max_distance, model_evidence=model_evidence,
                                 probe_profile=args.profile if args.action == "probe" else DEFAULT_PROBE_PROFILE,
                                 **_code_provenance())


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return result.get("exit_code", 0)
    except (ContractError, RuntimeError, OSError, ValueError, ImportError) as exc:
        print(json.dumps({"error_type": type(exc).__name__, "error": str(exc),
                          "actuation_calibrated": False, "formal_evaluation_ready": False}, ensure_ascii=False),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
