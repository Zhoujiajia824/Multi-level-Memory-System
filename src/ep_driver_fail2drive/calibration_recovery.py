"""Explicit recovery of settings after failed calibration cleanup.

The caller seals/loads the source evidence and owns a dedicated, empty world.
No actor methods, files or explicit simulation ticks are used here.
"""
from __future__ import annotations

from collections.abc import Mapping
from .calibration_artifacts import PURPOSE, RUN_VERSION
from .calibration_session import _foreign_actors, _same_settings, _settings_values
from .contracts import ContractError, finite


def _manifest(evidence):
    value = evidence.get("manifest") if isinstance(evidence, Mapping) else None
    if (not isinstance(value, Mapping) or value.get("schema_version") != RUN_VERSION
            or value.get("purpose") != PURPOSE or value.get("mode") not in ("probe", "tracking")
            or value.get("completed") is not False or value.get("cleanup_ok") is not False):
        raise ContractError("recovery requires sealed failed calibration/cleanup evidence")
    world, saved, configured = (value.get(k) for k in ("world", "saved_world_settings", "configured_world_settings"))
    if (not isinstance(world, Mapping) or type(world.get("id")) is not int or world["id"] < 0
            or not isinstance(world.get("map"), str) or not world["map"].strip()
            or not isinstance(saved, dict) or not isinstance(configured, dict)
            or not saved or set(saved) != set(configured)
            or saved.get("synchronous_mode") is not False or configured.get("synchronous_mode") is not True):
        raise ContractError("failed capture is missing its world or original/calibration settings")
    for settings in (saved, configured):
        for name, item in settings.items():
            if not isinstance(name, str) or name.startswith("_") or not (
                    item is None or type(item) in (bool, int, float, str)):
                raise ContractError("failed capture contains unsupported world settings")
            if type(item) is float:
                finite(item, "settings." + name)
    return value


def _read_empty_world(client, identity):
    world = client.get_world()
    if world.id != identity["id"] or world.get_map().name != identity["map"]:
        raise ContractError("recovery world epoch or map differs from the failed capture")
    foreign = _foreign_actors(world)
    if foreign:
        raise ContractError("recovery requires an empty world; actors remain: " + str(foreign))
    settings = _settings_values(world.get_settings())
    snapshot = world.get_snapshot()
    # A new SDK client can initially expose an uninitialized cached snapshot.
    # Do not claim a physical-frame count from a different/unavailable epoch.
    epoch_matches = getattr(snapshot, "id", None) == world.id
    frame = getattr(snapshot, "frame", None)
    # EpisodeState starts with the correct epoch but a default Timestamp(frame=0).
    # Public SDK fields cannot distinguish that cache from a genuine initial 0,
    # so conservatively omit counts until a positive frame has been observed.
    initialized = type(frame) is int and frame > 0
    current = epoch_matches and initialized
    state = {"world_id": world.id, "map": identity["map"], "settings": settings,
             "snapshot_epoch_matches": epoch_matches, "snapshot_initialized": initialized,
             "world_frame": frame if current else None,
             "world_elapsed_s": finite(snapshot.timestamp.elapsed_seconds, "snapshot time") if current else None}
    return world, state


def recover_calibration_world(client, *, evidence, exclusive_world=False):
    if exclusive_world is not True:
        raise ContractError("settings recovery requires explicit exclusive ownership")
    manifest = _manifest(evidence)
    saved, configured = manifest["saved_world_settings"], manifest["configured_world_settings"]
    world, before = _read_empty_world(client, manifest["world"])
    modified = False
    if _same_settings(before["settings"], saved):
        after, status = before, "world_already_restored"
    else:
        if not _same_settings(before["settings"], configured):
            raise ContractError("current settings differ from both original and failed calibration settings")
        requested = world.get_settings()
        if requested is world.get_settings():
            raise ContractError("settings recovery requires a detached SDK settings object")
        try:
            for name, item in saved.items():
                if not hasattr(requested, name):
                    raise ContractError("SDK is missing saved world setting: " + name)
                setattr(requested, name, item)
        except (AttributeError, TypeError) as exc:
            raise ContractError("SDK cannot restore the saved world settings") from exc
        if not _same_settings(_settings_values(requested), saved):
            raise ContractError("SDK changed requested original settings before restoration")
        current, ready = _read_empty_world(client, manifest["world"])
        if not _same_settings(ready["settings"], configured):
            raise ContractError("world settings changed before restoration; no settings applied")
        current.apply_settings(requested)
        modified = True
        _, after = _read_empty_world(client, manifest["world"])
        if not _same_settings(after["settings"], saved):
            raise ContractError("original world settings restoration was not confirmed")
        status = "world_settings_restored"
    frame_delta = (after["world_frame"] - before["world_frame"]
                   if after["world_frame"] is not None and before["world_frame"] is not None else None)
    return {"purpose": "calibration_cleanup_recovery", "status": status, "world_modified": modified,
            "settings_restored": True, "before": before, "after": after,
            "observed_world_frame_delta": frame_delta, "explicit_tick_calls": 0,
            "apply_settings_internal_tick_count": None, "sdk_apply_settings_may_advance_world": modified,
            "calibration_completed": False, "actuation_calibrated": False, "formal_evaluation_ready": False}
