"""Durable lifecycle owner for a finite, explicitly exclusive calibration.

The SDK is injected. Importing this module connects to nothing. It never
loads a map, touches other actors, or restores async mode while its own vehicle
remains. Snapshot/actor cleanup races remain observable failures, not success.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid

from .actuation_model import ActuationModel
from .calibration import PURPOSE, _matches, run_actuator_probe, run_tracking_probe
from .calibration_analysis import CalibrationCriteria
from .calibration_protocols import DEFAULT_PROBE_PROFILE, probe_protocol, probe_segments, TrackingSchedule
from .calibration_site import audit_calibration_site
from .contracts import ContractError, finite, positive
from .control_submission import SynchronousControlSubmitter
from .execution import TrajectoryFollower
from .observation import read_vehicle_observation
from .spatial import vector3


class _Journal:
    def __init__(self, path):
        self.lock = threading.RLock()
        self.stream = path.open("x", encoding="utf-8")

    def emit(self, row):
        encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
        with self.lock:
            self.stream.write(encoded + "\n")
            self.stream.flush()
            os.fsync(self.stream.fileno())

    def close(self):
        with self.lock:
            self.stream.flush()
            self.stream.close()


def _write_json(path, value, *, initial=False):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if initial:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(path)


def _settings_values(settings):
    result = {}
    for name in dir(settings):
        if name.startswith("_"):
            continue
        value = getattr(settings, name)
        if value is None or type(value) in (bool, int, str):
            result[name] = value
        elif type(value) is float:
            result[name] = finite(value, "world.settings." + name)
    return result


def _same_settings(actual, expected):
    if set(actual) != set(expected):
        return False
    return all(math.isclose(actual[k], v, rel_tol=0, abs_tol=1e-8)
               if type(v) is float and type(actual[k]) in (int, float) else actual[k] == v
               for k, v in expected.items())


def _foreign_actors(world, owned_ids=()):
    return [a.id for a in world.get_actors() if a.id not in owned_ids and
            a.type_id.startswith(("vehicle.", "walker.pedestrian.", "sensor."))]


def _cleanup_ownership(world, epoch, expected_settings, owned_ids):
    """Record individual guards; paused SDK actor lists may retain destroyed IDs."""
    actual = _settings_values(world.get_settings())
    differences = {key: {"expected": expected_settings.get(key), "actual": actual.get(key),
                         "expected_present": key in expected_settings, "actual_present": key in actual}
                   for key in sorted(set(actual) | set(expected_settings))
                   if not _same_settings({key: actual[key]} if key in actual else {},
                                         {key: expected_settings[key]} if key in expected_settings else {})}
    actors = [a for a in world.get_actors()
              if a.type_id.startswith(("vehicle.", "walker.pedestrian.", "sensor."))]
    foreign = [{"id": a.id, "type_id": a.type_id} for a in actors if a.id not in owned_ids]
    audit = {"expected_world_id": epoch, "observed_world_id": world.id, "epoch_matches": world.id == epoch,
             "excluded_owned_actor_ids": sorted(owned_ids),
             "reported_owned_actor_ids": sorted(a.id for a in actors if a.id in owned_ids),
             "foreign_actors": foreign, "settings_differences": differences}
    return audit, audit["epoch_matches"] and not foreign and not differences


def _sensor_active(sensor):
    if sensor is None:
        return False
    alive = sensor.is_alive
    if type(alive) is not bool:
        raise ContractError("collision sensor is_alive must be a boolean property")
    if not alive:
        return False
    # CARLA exposes is_listening as a method, unlike Actor.is_alive.
    query = sensor.is_listening
    if not callable(query):
        raise ContractError("collision sensor is_listening must be an SDK method")
    listening = query()
    if type(listening) is not bool:
        raise ContractError("collision sensor is_listening() must return a boolean")
    return listening


def _require_owner(client, epoch, expected_settings, owned_ids=()):
    current = client.get_world()
    if current.id != epoch or _foreign_actors(current, owned_ids) or not _same_settings(
            _settings_values(current.get_settings()), expected_settings):
        raise ContractError("world epoch, traffic or settings changed during calibration setup")


def run_owned_calibration(client, sdk, *, mode, output_dir, spawn_index, blueprint_id,
                          exclusive_world=False, model=None, speed_limit_mps=5.,
                          distance_limit_m=80., drain_seconds=.5, model_evidence=None,
                          code_revision=None, code_dirty=None, probe_profile=DEFAULT_PROBE_PROFILE):
    if exclusive_world is not True or mode not in ("probe", "tracking"):
        raise ContractError("calibration requires explicit exclusive ownership and probe/tracking mode")
    if type(spawn_index) is not int or spawn_index < 0 or not isinstance(blueprint_id, str) or not blueprint_id.startswith("vehicle."):
        raise ContractError("an explicit spawn index and vehicle blueprint are required")
    speed_limit = positive(speed_limit_mps, "speed_limit_mps")
    distance_limit = positive(distance_limit_m, "distance_limit_m")
    protocol = probe_protocol(probe_profile) if mode == "probe" else None
    if protocol is not None:
        for segment in probe_segments(probe_profile):
            upper = [v for v in (segment.until_speed_mps, segment.speed_ceiling_mps,
                                segment.entry_speed_range_mps[1] if segment.entry_speed_range_mps else None)
                     if v is not None]
            if upper and max(upper) >= speed_limit:
                raise ContractError("selected probe profile requires its targets and domains below the speed bound")
    drain = finite(drain_seconds, "drain_seconds")
    if not 0 <= drain <= 60:
        raise ContractError("callback drain must lie within 0..60 seconds")
    if mode == "tracking" and (not isinstance(model, ActuationModel)
            or model.provenance != "candidate_from_measurements" or model.vehicle_type_id != blueprint_id):
        raise ContractError("tracking requires a measurement-derived candidate for the selected blueprint")
    binding_keys = ("type_id", "client_version", "server_version", "physics_signature_sha256", "bounding_box_signature_sha256")
    if mode == "tracking" and (not isinstance(model_evidence, Mapping) or any(
            not isinstance(model_evidence.get(key), str) or not model_evidence[key].strip() for key in binding_keys)):
        raise ContractError("tracking requires recorded actuator source/build/geometry evidence")
    if code_dirty is not None and type(code_dirty) is not bool:
        raise ContractError("code_dirty must be boolean or unavailable")
    command_factory = getattr(getattr(sdk, "command", None), "ApplyVehicleControl", None)
    if not callable(command_factory) or not callable(getattr(client, "apply_batch_sync", None)):
        raise ContractError("calibration requires an SDK command builder and synchronous control submission")
    world = client.get_world()
    epoch = world.id
    saved_settings = world.get_settings()
    if saved_settings.synchronous_mode is not False or _foreign_actors(world):
        raise ContractError("calibration requires an idle dedicated asynchronous world")
    map_obj = world.get_map()
    spawns = map_obj.get_spawn_points()
    if spawn_index >= len(spawns):
        raise ContractError("spawn index is outside this map's spawn list")
    site = audit_calibration_site(map_obj, spawns[spawn_index], driving_lane_type=sdk.LaneType.Driving,
                                  required_length_m=distance_limit+20.)
    if not site["suitable"]:
        raise ContractError("selected spawn is unsuitable for calibration: " + ",".join(site["reasons"]))
    library = world.get_blueprint_library()
    blueprint, collision_blueprint = library.find(blueprint_id), library.find("sensor.other.collision")
    if blueprint.id != blueprint_id or collision_blueprint.id != "sensor.other.collision":
        raise ContractError("blueprint library returned a different actor")
    configured = world.get_settings()
    if configured is saved_settings:
        raise ContractError("world settings must be a detached copy before modification")
    configured.synchronous_mode, configured.fixed_delta_seconds, configured.no_rendering_mode = True, .05, False
    configured.substepping, configured.max_substep_delta_time, configured.max_substeps = True, .01, 5
    expected_settings = _settings_values(configured)
    versions = {"client_version": client.get_client_version(), "server_version": client.get_server_version()}
    wheel_locations = {name: getattr(sdk.VehicleWheelLocation, enum) for name, enum in (
        ("front_left", "FL_Wheel"), ("front_right", "FR_Wheel"), ("rear_left", "BL_Wheel"), ("rear_right", "BR_Wheel"))}
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": "fail2drive-calibration-run-2.0", "purpose": PURPOSE, "mode": mode,
                "world": {"id": epoch, "map": map_obj.name}, "vehicle_blueprint": blueprint_id,
                "spawn_index": spawn_index, "site": site, **versions, "completed": False, "cleanup_ok": False,
                "response_criteria": asdict(CalibrationCriteria()), "code_revision": code_revision, "code_dirty": code_dirty,
                "model_evidence": deepcopy(dict(model_evidence)) if mode == "tracking" else None,
                "probe_protocol": protocol,
                "setup_frames": [], "saved_world_settings": _settings_values(saved_settings),
                "configured_world_settings": expected_settings,
                "speed_limit_mps": speed_limit, "distance_limit_m": distance_limit,
                "files": {"journal": {"path": "journal.jsonl", "sha256": None},
                          "setup": {"path": "setup.jsonl", "sha256": None}}}
    _write_json(output / "manifest.json", manifest, initial=True)
    journal = _Journal(output / "journal.jsonl")
    try:
        setup_journal = _Journal(output / "setup.jsonl")
    except BaseException:
        journal.close()
        raise
    lock, state = threading.RLock(), {"stage": "setup", "collisions": 0, "callback_error": None,
                                     "frames": set(), "offroad": False}
    vehicle, sensor, failure, low_level, submitter = None, None, None, None, None
    settings_attempted, cleanup_errors, terminal = False, [], None
    episode_id = "calibration_" + uuid.uuid4().hex

    def collision(event):
        try:
            frame = event.frame
            if type(frame) is not int or frame < 0:
                raise ContractError("collision event frame is invalid")
            row = {"purpose": PURPOSE, "kind": "event", "event_type": "collision", "stage": state["stage"],
                   "frame": frame, "timestamp": finite(event.timestamp, "collision.timestamp"),
                   "other_actor_id": event.other_actor.id, "other_actor_type": event.other_actor.type_id}
            with lock:
                state["collisions"] += 1
                journal.emit(row)
        except BaseException as exc:
            with lock:
                state["callback_error"] = {"error_type": type(exc).__name__, "error": str(exc)}
                try:
                    journal.emit({"purpose": PURPOSE, "kind": "failure", "stage": "collision_callback",
                                  **state["callback_error"]})
                except BaseException:
                    pass

    def monitor(row, sink=journal):
        row = deepcopy(row)
        observation = row.get("observation")
        offroad = []
        if observation is not None:
            frame = observation["source"]["world_frame"]
            vertices = observation["vehicle"]["bounding_box"]["vertices_world_m"]
            if len(vertices) != 8:
                raise ContractError("offroad monitoring requires eight body vertices")
            for raw in vertices:
                point = vector3(raw, "body_vertex")
                if map_obj.get_waypoint(sdk.Location(x=point[0], y=point[1], z=point[2]),
                                       project_to_road=False, lane_type=sdk.LaneType.Driving) is None:
                    offroad.append(list(point))
            with lock:
                if sink is journal and row.get("kind") in ("initial_measurement", "measurement"):
                    state["frames"].add(frame)
                state["offroad"] |= bool(offroad)
            active = _sensor_active(sensor)
            row["monitoring"] = {"collision_sensor_active": active,
                                 "offroad_check_active": True, "offroad_sample_count": 8}
            if mode == "tracking" and isinstance(row.get("proposal_audit"), dict):
                row["proposal_audit"].update(calibration_phase=schedule.phase,
                    calibration_target_speed_mps=schedule.target_speed_mps,
                    calibration_phase_elapsed_s=schedule.phase_elapsed_s)
        sink.emit(row)
        if offroad:
            journal.emit({"purpose": PURPOSE, "kind": "event", "event_type": "offroad", "stage": state["stage"],
                          "frame": frame, "timestamp": observation["source"]["world_elapsed_s"], "points": offroad})
        if observation is not None and not active:
            raise ContractError("collision sensor is not actively listening")
        if state["offroad"] or state["collisions"] or state["callback_error"]:
            raise ContractError("calibration collision/offroad monitoring failed")

    try:
        if _foreign_actors(world) or client.get_world().id != epoch:
            raise ContractError("world ownership changed before calibration setup")
        blueprint.set_attribute("role_name", "ep_driver_calibration")
        settings_attempted = True
        world.apply_settings(configured)
        _require_owner(client, epoch, expected_settings)
        vehicle = world.spawn_actor(blueprint, spawns[spawn_index])
        if vehicle is None:
            raise ContractError("calibration vehicle spawn failed")
        sensor = world.spawn_actor(collision_blueprint, sdk.Transform(), attach_to=vehicle)
        if sensor is None:
            raise ContractError("calibration collision sensor spawn failed")
        sensor.listen(collision)
        submitter = SynchronousControlSubmitter(client, world, vehicle.id, command_factory)
        setup_origin = world.get_snapshot().timestamp.elapsed_seconds
        hold = sdk.VehicleControl(throttle=0., brake=1., steer=0., hand_brake=False, reverse=False,
                                  manual_gear_shift=False, gear=0)
        hold_request = {"throttle": 0., "brake": 1., "steer": 0., "hand_brake": False,
                        "reverse": False, "manual_gear_shift": False, "gear": 0}
        if not _matches(hold_request, hold):
            raise ContractError("SDK factory changed the setup brake command")
        for index in range(2):
            _require_owner(client, epoch, expected_settings, {vehicle.id, sensor.id})
            before = world.get_snapshot()
            submission = submitter(hold)
            _require_owner(client, epoch, expected_settings, {vehicle.id, sensor.id})
            tick = world.tick()
            observed = read_vehicle_observation(world, vehicle.id, episode_id=episode_id+":setup",
                episode_start_elapsed_s=setup_origin, wheel_locations=wheel_locations, **versions)
            manifest["setup_frames"].append(observed["source"]["world_frame"])
            source = observed["source"]
            bound = (type(tick) is int and tick == source["world_frame"] == before.frame+1
                     and observed["world"]["id"] == epoch and math.isclose(
                         source["world_elapsed_s"]-before.timestamp.elapsed_seconds, .05, rel_tol=0, abs_tol=1e-6))
            matched = _matches(hold_request, observed["vehicle"]["reported_control"])
            monitor({"purpose": PURPOSE, "kind": "setup_measurement", "stage": "setup",
                     "setup_tick": index, "observation": observed, "requested": hold_request,
                     "submission_receipt": submission,
                     "frame_binding_valid": bound, "applied_control_match": matched}, setup_journal)
            if not bound or not matched:
                raise ContractError("setup next-frame binding or brake receipt did not match")
        origin = observed["source"]["world_elapsed_s"]
        if mode == "tracking":
            from .actuation_fit import actuation_source_fingerprint
            captured = actuation_source_fingerprint(observed)
            if any(captured.get(key) != model_evidence[key] for key in binding_keys):
                raise ContractError("actuator candidate does not match the spawned vehicle/build/physics/box")
        state["stage"] = mode
        kwargs = dict(control_factory=sdk.VehicleControl, episode_id=episode_id, episode_start_elapsed_s=origin,
                      record_callback=monitor, exclusive_world=True, world_hz=20,
                      speed_limit_mps=speed_limit, distance_limit_m=distance_limit,
                      wheel_locations=wheel_locations, submit_control=submitter, **versions)
        if mode == "probe":
            low_level = run_actuator_probe(world, vehicle, segments=probe_segments(probe_profile),
                                           probe_protocol=protocol, **kwargs)
        else:
            schedule = TrackingSchedule(model, replan_hz=10)
            follower = TrajectoryFollower(model, world_id=epoch, actor_id=vehicle.id)
            low_level = run_tracking_probe(world, vehicle, plan_provider=schedule, follower=follower,
                                          steps=schedule.tracking_steps, **kwargs)
    except BaseException as exc:
        failure = exc
        try:
            journal.emit({"purpose": PURPOSE, "kind": "failure", "stage": state["stage"],
                          "error_type": type(exc).__name__, "error": str(exc),
                          "submission_receipt": deepcopy(submitter.last_submission) if submitter is not None else None})
        except BaseException:
            pass
    finally:
        state["stage"] = "session_cleanup"
        owned_ids = {a.id for a in (vehicle, sensor) if a is not None}
        ownership_checks = manifest["cleanup_ownership_checks"] = []
        ownership_ok, epoch_ok = False, False
        try:
            current_world = client.get_world()
            epoch_ok = current_world.id == epoch
            audit, ownership_ok = _cleanup_ownership(current_world, epoch,
                expected_settings if settings_attempted else manifest["saved_world_settings"], owned_ids)
            ownership_checks.append({"stage": "before_actor_cleanup", **audit})
        except BaseException as exc:
            cleanup_errors.append("ownership_check: " + str(exc))
        if not epoch_ok:
            cleanup_errors.append("world_epoch_changed_or_unavailable; old actors/settings were not mutated")
        elif not ownership_ok:
            cleanup_errors.append("exclusive_ownership_lost; saved settings will not be restored")
        queued, terminal_submission = False, None
        if epoch_ok and vehicle is not None:
            try:
                # Sensor creation may have failed before normal submitter setup.
                # Never mix batch submission with Vehicle's sticky local cache.
                if submitter is None:
                    submitter = SynchronousControlSubmitter(client, world, vehicle.id, command_factory)
                terminal_submission = submitter(sdk.VehicleControl(throttle=0., brake=1., steer=0., hand_brake=False,
                    reverse=False, manual_gear_shift=False, gear=0))
                queued = True
            except BaseException as exc:
                terminal_submission = deepcopy(submitter.last_submission) if submitter is not None else None
                cleanup_errors.append("terminal_brake: " + str(exc))
        drained = drain if ownership_ok and sensor is not None else 0.
        if drained:
            try:
                paused_frame = world.get_snapshot().frame
                time.sleep(drained)  # Wall-time callback drain; never a simulator tick.
                current_world = client.get_world()
                epoch_ok = current_world.id == epoch
                if not epoch_ok or current_world.get_snapshot().frame != paused_frame:
                    ownership_ok = False
                    cleanup_errors.append("world_changed_during_callback_drain")
            except BaseException as exc:
                ownership_ok = False
                cleanup_errors.append("callback_drain: " + str(exc))
        sensor_stopped, sensor_destroyed, vehicle_destroyed = sensor is None, sensor is None, vehicle is None
        if epoch_ok:
            if sensor is not None:
                try:
                    sensor.stop()
                    sensor_stopped = True
                except BaseException as exc:
                    cleanup_errors.append("sensor_stop: " + str(exc))
                try:
                    sensor_destroyed = sensor.destroy() is True
                except BaseException as exc:
                    cleanup_errors.append("sensor_destroy: " + str(exc))
            if vehicle is not None:
                try:
                    vehicle_destroyed = vehicle.destroy() is True
                except BaseException as exc:
                    cleanup_errors.append("vehicle_destroy: " + str(exc))
        restored = False
        if settings_attempted and ownership_ok and sensor_destroyed and vehicle_destroyed:
            try:
                current_world = client.get_world()
                # Successful destroy RPCs are mandatory above. Episode::GetActors
                # uses the last world snapshot, which can still list these known
                # IDs while synchronous physics is paused. They are never foreign.
                audit, matches = _cleanup_ownership(current_world, epoch, expected_settings, owned_ids)
                ownership_checks.append({"stage": "before_settings_restore", **audit})
                if not matches:
                    raise ContractError("world ownership changed during cleanup: " + json.dumps(audit, sort_keys=True))
                current_world.apply_settings(saved_settings)
                confirmed = client.get_world()
                audit, matches = _cleanup_ownership(confirmed, epoch, manifest["saved_world_settings"], owned_ids)
                ownership_checks.append({"stage": "after_settings_restore", **audit})
                if not matches:
                    raise ContractError("saved world settings restoration was not confirmed: " + json.dumps(audit, sort_keys=True))
                restored = True
            except BaseException as exc:
                cleanup_errors.append("settings_restore: " + str(exc))
        if not sensor_destroyed or not vehicle_destroyed:
            cleanup_errors.append("owned actor destruction not confirmed; settings were not restored")
        monitoring = {"collision_sensor_stopped": sensor_stopped, "collision_callback_drain_s": drained,
                      "coverage_start_frame": min(state["frames"]) if state["frames"] else None,
                      "coverage_end_frame": max(state["frames"]) if state["frames"] else None,
                      "offroad_frames_checked": len(state["frames"])}
        terminal = {"purpose": PURPOSE, "kind": "terminal_command", "stage": "session_cleanup",
                    "requested": {"throttle": 0., "brake": 1., "steer": 0., "hand_brake": False,
                                  "reverse": False, "manual_gear_shift": False, "gear": 0},
                    "queued": queued, "acknowledged": False, "extra_ticks": 0,
                    "submission_receipt": terminal_submission, "monitoring": monitoring}
        try:
            journal.emit(terminal)
        except BaseException as exc:
            cleanup_errors.append("terminal_journal: " + str(exc))
        if state["collisions"] or state["offroad"] or state["callback_error"]:
            failure = failure or ContractError("collision/offroad/callback failure during calibration or drain")
        for stream in (setup_journal, journal):
            try:
                stream.close()
            except BaseException as exc:
                cleanup_errors.append("journal_close: " + str(exc))
    for entry in manifest["files"].values():
        try:
            entry["sha256"] = hashlib.sha256((output / entry["path"]).read_bytes()).hexdigest()
        except BaseException as exc:
            cleanup_errors.append("artifact_hash: " + str(exc))
    cleanup_ok = not cleanup_errors and (restored or not settings_attempted)
    if not cleanup_ok:
        failure = failure or ContractError("calibration cleanup failed: " + "; ".join(cleanup_errors))
    manifest.update(completed=failure is None, cleanup_ok=cleanup_ok,
                    error=None if failure is None else {"error_type": type(failure).__name__, "error": str(failure)},
                    cleanup_errors=cleanup_errors, terminal_command=terminal,
                    sensor_collision_count=state["collisions"], callback_error=state["callback_error"])
    summary = {"schema_version": "fail2drive-calibration-session-summary-2.0", "purpose": PURPOSE,
               "mode": mode, "output_dir": str(output), "completed": failure is None, "cleanup_ok": cleanup_ok,
               "setup_frames": manifest["setup_frames"], "protocol_summary": low_level,
               "error": manifest["error"], "cleanup_errors": cleanup_errors,
               "cleanup_ownership_checks": ownership_checks, "files": deepcopy(manifest["files"]),
               "motion_reference_verified": False, "actuation_calibrated": False}
    try:
        _write_json(output / "run_summary.json", summary)
        manifest["files"]["summary"] = {"path": "run_summary.json", "sha256": hashlib.sha256(
            (output / "run_summary.json").read_bytes()).hexdigest()}
        _write_json(output / "manifest.json", manifest)
    except BaseException as artifact_error:
        if failure is not None:
            raise failure.with_traceback(failure.__traceback__) from artifact_error
        raise
    if failure is not None:
        raise failure.with_traceback(failure.__traceback__)
    return summary
