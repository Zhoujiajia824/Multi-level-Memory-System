"""Frozen lane alternatives for one PDM frame. Never rank lanes by predicted traffic."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from shapely.geometry import Polygon

from . import pdm_borrow
from .geometry import actor_shape, project_polyline
from .pdm_lanes import LocalReferenceManager, _stationary_blocker

KEEP, LEFT, RIGHT = "KEEP_LANE", "CHANGE_LEFT", "CHANGE_RIGHT"


@dataclass
class LaneOptions:
    choices: dict = field(default_factory=dict)
    directions: dict = field(default_factory=dict)
    required_lane_id: str | None = None
    recovery: tuple | None = None

    def reject(self, behavior, lane_id, reason):
        self.directions[behavior] = dict(target_lane_id=lane_id, available=False, reason=reason)

    def add(self, behavior, choice, state, reason):
        choice.diagnostics["lateral_behavior"] = behavior
        self.directions[behavior] = dict(target_lane_id=choice.diagnostics["target_lane_id"],
                                         available=True, reason=reason)
        self.choices[behavior] = (choice, state)


def behavior_for(scene, choice):
    info = choice.diagnostics
    source = next((l for l in scene.lanes if l.id == info["source_lane_id"]), None)
    target = info["target_lane_id"]
    if source and target and target != source.id:
        if source.left == target:
            return LEFT
        if source.right == target:
            return RIGHT
    return KEEP


def remaining_transition(scene, config, choice, state):
    """A committed transition has a fixed end station on the immutable route."""
    info = choice.diagnostics
    if not info["maneuver_active"]:
        state.pop("transition_end_s", None)
        return
    anchor = scene.diagnostics.get("route_s")
    if anchor is None:
        anchor = project_polyline(scene.ego.position, scene.route, heading=scene.ego.heading)[0]
    cfg = config["pdm"]
    if info["phase"] == "initiate" or "transition_end_s" not in state:
        length = max(cfg["transition_min_m"], cfg["transition_time_s"] * np.linalg.norm(scene.ego.velocity))
        state["transition_end_s"] = float(anchor + length)
    # A lagging vehicle still needs a finite smooth connection from its measured pose.
    info["transition_remaining_m"] = max(cfg["transition_min_m"], float(state["transition_end_s"] - anchor))
    if state.get("borrow_return_end_s") is not None:
        # Replanning a finite return at a higher speed cannot extend the permit.
        end = min(state["transition_end_s"], state["borrow_return_end_s"])
        state["transition_end_s"] = float(end)
        info["transition_remaining_m"] = max(scene.ego.length, float(end-anchor))
    info["transition_end_s"] = state["transition_end_s"]


def _borrow(scene, config, manager, source, target, lanes, stop):
    if target.id == source.right and not scene.rules.get("allow_right_bypass", True):
        return None
    front = manager._traffic(scene, None, source, check_future=False)["front"]
    obstacle = next((a for a in scene.actors if front and a.id == front["id"]
                     and a.kind in ("static_obstacle", "vehicle", "bicycle")
                     and _stationary_blocker(scene, a, config["quality"]["stopped_speed_mps"])), None)
    if obstacle is None:
        return None
    option = pdm_borrow.proposal(scene, config, source, target, lanes, blocker=obstacle)
    if option and (stop is None or option[1]["return_end_s"] <= stop):
        return option
    return None


def base_options(scene, predictions, config, prior, stop):
    """Branch once per legal centerline. Only the winning branch can be installed."""
    started = perf_counter()
    manager = LocalReferenceManager(config)
    manager.import_state(prior)
    lanes = {l.id: l for l in scene.lanes}
    main = manager.select(scene, predictions, hazard=bool(scene.rules.get("hazard_changed")))
    state = manager.export_state()
    result = LaneOptions()
    info = main.diagnostics
    source = lanes.get(info["source_lane_id"])
    target = lanes.get(info["target_lane_id"])
    for behavior in (KEEP, LEFT, RIGHT):
        result.reject(behavior, None, "maneuver_in_progress" if info["maneuver_active"] else "no_adjacent_lane")
    if source is None or target is None:
        # With no native lane binding only the verified navigation chart remains.
        state.update(phase="keep", source_lane_id=None, target_lane_id=None, action=None,
                     return_lane_id=None, borrow=None, selected_source="navigation")
        result.add(KEEP, main, state, "navigation_only")
        return result

    def add(behavior, path, changes, event):
        branch = LocalReferenceManager(config)
        branch.import_state(state)
        branch.state.update(changes)
        choice = branch._result(path, [], started, event)
        remaining_transition(scene, config, choice, branch.state)
        result.add(behavior, choice, branch.export_state(), event)

    if info["maneuver_active"]:
        behavior = behavior_for(scene, main)
        borrow = state.get("borrow")
        # Do not recheck an already cleared line from the old source, or launch a
        # second change when the observed nearest lane switches to the target.
        cleared = Polygon(target.polygon).covers(actor_shape(scene.ego))
        invalid = (manager._legal(scene, source, target, lanes)
                   if behavior != KEEP and not borrow and not cleared else None)
        if invalid:
            result.reject(behavior, target.id, invalid)
        else:
            remaining_transition(scene, config, main, state)
            result.add(behavior, main, state, "continue_maneuver")
        if behavior != KEEP:
            # A geometric rejection can be discovered later by the swept-body check.
            # Keep this recovery branch dormant unless safety requires it.
            reenter = cleared and not borrow and not manager._legal(scene, target, source, lanes)
            if cleared and not borrow and not reenter:
                return result
            at_origin = manager._at_origin(scene, source, state)
            changes = dict(phase="keep" if at_origin else "initiate", action=None if at_origin else "T6",
                           source_lane_id=target.id if reenter else source.id, target_lane_id=source.id, borrow=None,
                           return_lane_id=None if at_origin else source.id, complete_since=None,
                           last_cancelled_at=float(scene.time), started_at=None if at_origin else float(scene.time),
                           revision=state["revision"]+1, selected_source="navigation_return")
            if borrow and not at_origin:
                changes["borrow_return_end_s"] = min(borrow["return_end_s"],borrow["official_limit_s"])
            recovery = (RIGHT if behavior == LEFT else LEFT) if reenter else KEEP
            add(recovery, manager._continuation(scene, source, lanes), changes, "abort_or_return")
            if not (invalid or info.get("source_alternative") or borrow):
                result.recovery = (recovery, result.choices.pop(recovery))
                result.reject(recovery, source.id, "maneuver_in_progress")
        return result

    if target.width >= scene.ego.width:
        if info["phase"] == "complete":
            info["source_lane_id"] = target.id
        result.add(KEEP, main, state, info.get("event") or "current_lane")
    else:
        result.reject(KEEP, target.id, "current_lane_too_narrow")
    if info["phase"] == "complete":
        for behavior in (LEFT, RIGHT):
            result.reject(behavior, None, "maneuver_completed_this_frame")
        return result

    for behavior, key in ((LEFT, source.left), (RIGHT, source.right)):
        if key is None:
            continue
        lane = lanes.get(key)
        if lane is None:
            result.reject(behavior, key, "adjacent_lane_geometry_missing")
            continue
        returning = key == (state.get("return_lane_id") or scene.rules.get("return_lane_id"))
        borrow = None
        required = False
        if pdm_borrow.opposing(scene, lane):
            option = _borrow(scene, config, manager, source, lane, lanes, stop)
            if not option:
                result.reject(behavior, key, "no_authorized_finite_borrow_and_return")
                continue
            path, borrow = option
            action = "T4" if behavior == LEFT else "T5"
            reason = "base_finite_opposing_borrow"
        else:
            invalid = manager._legal(scene, source, lane, lanes)
            if invalid:
                result.reject(behavior, key, invalid)
                continue
            required = manager._navigation_change_needed(scene, source, lane, lanes)
            path = manager._continuation(scene, lane, lanes)
            action = "T6" if returning else ("T1" if behavior == LEFT else "T2")
            reason = ("navigation_lane_change" if required else
                      "navigation_return" if returning else "base_lane_change")
        recent = (state.get("last_cancelled_at"), state.get("last_completed_at"))
        if (not required and not scene.rules.get("hazard_changed") and
                any(t is not None and scene.time-t < manager.p["dwell_s"] for t in recent)):
            result.reject(behavior, key, "maneuver_settling")
            continue
        changes = dict(phase="initiate", source_lane_id=source.id, target_lane_id=key,
                       return_lane_id=key if returning else source.id, action=action,
                       selected_source=reason, started_at=float(scene.time), complete_since=None,
                       revision=state["revision"]+1, borrow=borrow)
        add(behavior, path, changes, reason)
        if required:
            result.required_lane_id = key
    return result
