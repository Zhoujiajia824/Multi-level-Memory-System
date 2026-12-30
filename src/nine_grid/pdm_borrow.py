"""Temporary use of a broken-line opposing lane on the public CARLA map.

Never change native lane orientation. Keep the end of the pass in the
original navigation chart so that receding-horizon rollout cannot extend it.
"""
from __future__ import annotations

import numpy as np

from .geometry import clean_polyline, polyline_lengths, project_polyline, sample_polyline
from .lane_roles import shared_boundary_permission, trace_lane
from .object_scope import adjacent_road_evidence


def opposing(scene, lane):
    native = project_polyline(scene.ego.position, lane.center)[2]
    route = project_polyline(scene.ego.position, scene.route,
                             previous_s=scene.diagnostics.get("route_s"), heading=scene.ego.heading)[2]
    return bool(np.cos(native-route) <= -.5)


def permission(scene, source, target, lanes):
    if target is None or target.width < scene.ego.width or target.id not in (source.left, source.right):
        return None
    side = "left" if source.left == target.id else "right"
    facts = adjacent_road_evidence(scene, source, lanes, side)
    if facts.get("borrow_mode") != "finite_opposing_borrow" or not facts.get("crossable"):
        return None
    return facts


def forward_chart(scene, target, lookahead):
    trace = trace_lane(scene, target.id, back_m=20., front_m=lookahead,
                       center_role=False, travel_direction=-1)
    if trace is None:
        raise ValueError("No reverse traversal of the native opposing lane")
    return trace["points"].copy()


def proposal(scene, config, source, target, lanes, *, blocker=None, goal=None, active=None):
    """A geometric option only. The original lane remains available to the scorer."""
    evidence = permission(scene, source, target, lanes)
    if not evidence or (not active and not evidence["new_entry_permitted"]):
        return None
    route = scene.route
    ego = scene.ego
    anchor = project_polyline(ego.position, route, scene.diagnostics.get("route_s"), ego.heading)[0]
    p = config["pdm"]
    length = max(p["transition_min_m"], p["transition_time_s"] * np.linalg.norm(ego.velocity))
    if active:
        begin, end = active["return_start_s"], active["return_end_s"]
    else:
        begin = anchor + length
        if goal is not None:
            begin = max(begin, project_polyline(goal, route, anchor, ego.heading)[0])
        if blocker is not None:
            station = project_polyline(blocker.position, route, anchor, ego.heading)[0]
            begin = max(begin, station + (blocker.length + ego.length) / 2.)
        end = begin + length
    available = min(evidence["native_forward_extent_m"])
    cap = min(float(polyline_lengths(route)[-1]), float(scene.rules["goal_s"]) if scene.rules.get("goal_s") is not None else np.inf,
              anchor + available - ego.length/2)
    # Both semantic and base paths must clear the whole observed blockage.
    # These stations are absolute in the frozen navigation chart. Never
    # restart the transition from the new ego position on each control tick.
    corridor = scene.diagnostics.get("temporary_obstacle_pass")
    if corridor and (corridor["source"], corridor["temporary"]) == (source.id, target.id):
        clear, limit = corridor["clear_after_s"], corridor["limit_s"]
        if not np.isfinite([clear, limit]).all() or clear >= limit:
            return None
        if begin < clear:
            end += clear - begin
            begin = clear
        cap = min(cap, limit)
        if active:
            cap = min(cap, active["official_limit_s"])
    if active and anchor >= begin:
        return None
    if end > cap or scene.rules.get("stop_s") is not None and end > scene.rules["stop_s"]:
        return None
    # Validate the actual return marking too, including changes along one road.
    if not shared_boundary_permission(source, target, sample_polyline(route, .5*(begin+end)),
                                      require_broken=True)["crossable"]:
        return None
    step = config["local_reference"]["sample_m"]
    stations = np.linspace(max(0.,anchor-ego.length), end, int(np.ceil((end-anchor+ego.length)/step))+1)
    navigation = sample_polyline(route, stations)
    reverse = forward_chart(scene, target, max(config["local_reference"]["lookahead_m"], end-anchor))
    projected = sample_polyline(reverse, project_polyline(navigation, reverse)[0])
    t = np.clip((stations-begin)/(end-begin), 0., 1.)
    mix = (t**3*(10.-15.*t+6.*t*t))[:,None]
    road = clean_polyline(np.vstack((projected + mix*(navigation-projected),
                                     route[polyline_lengths(route)>end])))
    return road, dict(source=source.id, temporary=target.id, return_start_s=float(begin),
                      return_end_s=float(end), official_limit_s=float(cap))
