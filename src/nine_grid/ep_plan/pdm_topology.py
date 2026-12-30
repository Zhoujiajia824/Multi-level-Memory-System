"""Enumerate directed map corridors without rank, traffic or model preselection."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import shapely

from ..geometry import clean_polyline, polyline_lengths, project_polyline
from ..goals import _native_forward_evidence
from ..navigation_connections import active_navigation_connection
from .local_reference import LocalReferenceManager, LocalReferenceResult

KEEP, LEFT, RIGHT = "KEEP_LANE", "CHANGE_LEFT", "CHANGE_RIGHT"
SIDES = {LEFT: "left", RIGHT: "right"}


@dataclass
class LateralChoices:
    directions: dict = field(default_factory=dict)
    choices: dict[str, tuple[LocalReferenceResult, dict]] = field(default_factory=dict)

    def reject(self, behavior, reason):
        self.directions[behavior].update(available=False, rejection_reason=reason)
        self.choices.pop(behavior, None)

    @property
    def required_lane(self):
        necessary = [state["target_lane_id"] for _, state in self.choices.values()
                     if state["selected_source"] == "navigation_lane_change"]
        return necessary[0] if len(necessary) == 1 else None


def behavior_for(info, lanes):
    if info.get("lateral_behavior"):
        return info["lateral_behavior"]
    source = lanes.get(info["source_lane_id"])
    target = info["target_lane_id"]
    if source and target and source.id != target:
        if target == source.left:
            return LEFT
        if target == source.right:
            return RIGHT
    return KEEP


def transition_length(scene, config, distance):
    p = config["pdm"]
    width = next((lane.width for lane in scene.lanes if lane.id == scene.ego.lane_id
                  and lane.width > 0.), scene.ego.width)
    return max(p["transition_min_m"], p["transition_time_s"] * np.linalg.norm(scene.ego.velocity)
               * min(1., np.sqrt(abs(distance)/width)))


def check_transition(scene, config, road, path, source, target, road_surface=None):
    """The finite preview tail used by LQR cannot prove that a lane exists."""
    ego = scene.ego
    anchor = scene.diagnostics.get("route_s") if np.array_equal(road, scene.route) else None
    start, d, _ = project_polyline(ego.position, road, anchor, ego.heading)
    length = transition_length(scene, config, d)
    available = polyline_lengths(road)[-1] - start
    evidence = _native_forward_evidence(scene, target.id)
    if evidence:
        available = min(available, evidence["verified_forward_until_m"])
    if available + 1e-6 < length + ego.length/2:
        return "insufficient_verified_transition_length"
    # Check the nominal transition, not moving actors or a desired speed gain.
    # The scorer independently tests the actual rolled-out vehicle at 50 Hz.
    spacing = config["local_reference"]["sample_m"]
    end = int(np.ceil(length / spacing)) + 1
    if end > len(path):
        return "transition_exceeds_preview"
    if not np.isfinite(path).all():
        return "nonfinite_transition"
    if abs(path[:end, 4]).max() > config["mpc"]["steering_abs_max_rad"] + 1e-8:
        return "transition_steering_limit"
    xy, heading = path[:end, :2], path[:end, 3]
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    side = np.column_stack((-forward[:, 1], forward[:, 0]))
    a, b = forward * (ego.length / 2), side * (ego.width / 2)
    bodies = shapely.polygons(xy[:, None] + np.stack((a+b, a-b, -a-b, -a+b), axis=1))
    tolerance = config["mpc"]["body_constraint_tolerance_m"]
    target_end = polyline_lengths(target.center)[-1] - project_polyline(ego.position, target.center)[0]
    if target_end >= length + ego.length/2:
        if not shapely.Polygon(target.polygon).buffer(tolerance).covers(bodies[-1]):
            return "target_body_outside_lane"
    if road_surface is None:
        road_surface = scene.drivable.buffer(tolerance)
    if not shapely.covers(road_surface, bodies).all():
        return "transition_body_outside_road"
    for lane in (source, target):
        for edge in lane.boundaries:
            if edge.get("crossable") is True and "solid" not in str(edge.get("marking", "")).lower():
                continue
            if len(edge.get("points", [])) >= 2:
                line = shapely.LineString(edge["points"])
                if shapely.relate_pattern(bodies, line, "T********").any():
                    return "transition_crosses_forbidden_boundary"
    return None


def base_choices(scene, config, previous):
    """Fork the pre-frame maneuver state. Only the winner's fork is committed."""
    manager = LocalReferenceManager(config)
    manager.import_state(previous)
    state = manager.state
    lanes = {lane.id: lane for lane in scene.lanes}
    current = manager._lane(scene, lanes) if lanes else None
    connection = active_navigation_connection(scene)
    recovery = scene.diagnostics.get("navigation_initialization", {}).get("status") in (
        "active", "reference_only_unverified")
    navigation_only = current is None or recovery or connection is not None
    hazard = bool(scene.rules.get("hazard_changed"))
    active = state["phase"] in ("initiate", "hold")
    source, target = lanes.get(state["source_lane_id"]), lanes.get(state["target_lane_id"])
    if active and (navigation_only or source is None or target is None or current.id not in (source.id, target.id)):
        state.update(phase="cancel", last_cancelled_at=scene.time, revision=state["revision"]+1,
                     complete_since=None, return_lane_id=None, action=None)
        active = False
    if active:
        manager._update_completion(scene, target)
        active = state["phase"] != "complete"
        if active:
            state["phase"] = "hold"
        else:
            current = target
    source = source if active else current
    origin_id = source.id if source else scene.ego.lane_id
    goal = state["return_lane_id"] or scene.rules.get("return_lane_id")
    revision = scene.diagnostics.get("reference_revision")
    if revision is not None:
        if revision != state.get("navigation_revision", revision):
            state["revision"] += 1
        state["navigation_revision"] = revision
    choices = LateralChoices()
    before = manager.export_state()
    for behavior in config["pdm"]["base_lateral_behaviors"]:
        manager.import_state(before)
        trial = manager.state
        started = perf_counter()
        lane_id = origin_id if behavior == KEEP else getattr(source, SIDES[behavior], None)
        lane = lanes.get(lane_id)
        record = dict(available=False, source_lane_id=origin_id, target_lane_id=lane_id,
                      rejection_reason=None, permission_source=scene.diagnostics.get("lane_crossability_source"))
        choices.directions[behavior] = record
        if behavior == KEEP:
            # Before crossing, changed hazards can justify settling back into
            # the source lane even if ego has already left its center.
            if active and (current.id != source.id or
                           not (hazard or manager._at_origin(scene, source, trial))):
                choices.reject(behavior, "committed_lane_change")
                continue
            if active:
                trial.update(phase="cancel", last_cancelled_at=scene.time, revision=trial["revision"]+1,
                             return_lane_id=goal if trial["action"] == "T6" else None)
            else:
                since = max((t for t in (trial.get("last_completed_at"), trial.get("last_cancelled_at"))
                             if t is not None), default=-np.inf)
                if scene.time-since >= manager.p["dwell_s"]:
                    trial.update(phase="keep", completed_direction=None)
            trial.update(source_lane_id=origin_id, target_lane_id=origin_id, action=None,
                         selected_source="navigation", complete_since=None, started_at=None)
            event = trial["phase"]
            road = clean_polyline(scene.route) if navigation_only else manager._continuation(scene, source, lanes)
            label = "ROUTE" if (navigation_only or (origin_id in scene.route_lane_ids
                                and len(scene.route_lane_ids) > 1)) else "CURRENT"
        else:
            if navigation_only:
                choices.reject(behavior, "navigation_connection_only")
                continue
            # After crossing, going back is a new, explicitly permitted T6
            # return from the current lane. Keep the existing hold proposal.
            reverse = (active and hazard and current.id == target.id and
                       getattr(current, SIDES[behavior]) == source.id and lane_id != target.id)
            if reverse:
                lane, lane_id = source, source.id
                record.update(source_lane_id=current.id, target_lane_id=lane_id)
            elif active and lane_id != target.id:
                choices.reject(behavior, "other_maneuver_active")
                continue
            departure = current if reverse else source
            try:
                reason = manager.change_rejection(scene, departure, lane, lanes, SIDES[behavior])
                if reason:
                    choices.reject(behavior, reason)
                    continue
                road = manager._continuation(scene, lane, lanes)
            except (TypeError, ValueError, IndexError, shapely.errors.GEOSException):
                choices.reject(behavior, "invalid_lane_geometry")
                continue
            returning = reverse or lane_id == goal
            mandatory = (scene.rules.get("required_lane_id") == lane_id or
                         manager._navigation_change_needed(scene, departure, lane, lanes))
            if not active or reverse:
                if not (mandatory or reverse) and any(t is not None and scene.time-t < manager.p["dwell_s"]
                                         for t in (trial["last_completed_at"], trial["last_cancelled_at"])):
                    choices.reject(behavior, "maneuver_dwell")
                    continue
                action = "T6" if returning else ("T1" if behavior == LEFT else "T2")
                trial.update(phase="initiate", source_lane_id=departure.id, target_lane_id=lane_id,
                             return_lane_id=lane_id if returning else origin_id, action=action,
                             selected_source=("hazard_return" if reverse else
                                              "navigation_lane_change" if mandatory else "base_lane_change"),
                             started_at=float(scene.time), complete_since=None, revision=trial["revision"]+1)
            label = "RETURN" if trial["action"] == "T6" else SIDES[behavior].upper()
            event = trial["phase"]
        selected = manager._result(road, [], started, event)
        record.update(available=True, reference_centerline=label, phase=trial["phase"],
                      maneuver=trial["action"], selection_basis=trial["selected_source"])
        selected.diagnostics.update(lateral_behavior=behavior, reference_centerline=label)
        choices.choices[behavior] = selected, manager.export_state()
    return choices
