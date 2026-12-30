"""Frozen base alternatives. A behaviour owns its own lane state, never a metric offset."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from .local_reference import LocalReferenceManager
from nine_grid.geometry import project_polyline, polyline_lengths, sample_polyline


KEEP = "KEEP_LANE"
LEFT = "CHANGE_LEFT"
RIGHT = "CHANGE_RIGHT"


@dataclass
class BasePaths:
    choices: dict  # behaviour -> (LocalReferenceResult, exported state)
    unavailable: dict
    required_lane_id: str | None = None


def direction(source, target_id):
    if source is not None and target_id is not None:
        if source.left == target_id:
            return LEFT
        if source.right == target_id:
            return RIGHT
    return KEEP


def _unavailable(scene, manager, source, target, lanes, behavior):
    if target is None or target is source:
        return "no_adjacent_lane"
    if target.id in scene.diagnostics.get("nuplan_connector_lane_ids", ()):
        return "connector_not_adjacent_lane"
    if not np.isfinite(target.width) or target.width < scene.ego.width:
        return "insufficient_lane_width"
    if target.id in scene.diagnostics.get("restricted_lane_ids", ()):
        return "restricted_lane"
    side = "left" if behavior == LEFT else "right"
    if not all(scene.rules.get(key, True) for key in (
            "allow_lane_change", f"allow_{side}_change", f"allow_{side}_lane_change")):
        return "lane_change_forbidden"
    _, _, a = project_polyline(scene.ego.position, source.center)
    _, _, b = project_polyline(scene.ego.position, target.center)
    if np.cos(a-b) <= 0.:
        return "not_same_direction"
    return manager._legal(scene, source, target, lanes)


def base_paths(scene, config, state, *, registered=None):
    """Observe the previous winner once, then fork one state per mapped path."""
    manager = LocalReferenceManager(config)
    manager.import_state(state)
    lanes = {lane.id: lane for lane in scene.lanes}
    out = BasePaths({}, {})
    if registered is not None:
        out.choices[KEEP] = registered
        out.unavailable.update({LEFT: "registered_borrowing", RIGHT: "registered_borrowing"})
        return out
    try:
        observed = manager.select(scene, None, topology_only=True)
    except (KeyError, ValueError, IndexError):
        if state["phase"] not in ("initiate", "hold"):
            raise
        manager.state.update(phase="cancel", action=None, return_lane_id=None)
        observed = manager.select(scene, None, topology_only=True)
    prior = manager.export_state()
    current = lanes.get(prior["source_lane_id"])
    if observed.diagnostics["target_lane_id"] is None or current is None:
        # A validated route connector may have no parallel lane association.
        prior.update(phase="keep", action=None, source_lane_id=None, target_lane_id=None,
                     selected_source="navigation", return_lane_id=None)
        out.choices[KEEP] = (observed, prior)
        out.unavailable.update({LEFT: "route_connector", RIGHT: "route_connector"})
        return out

    active = prior["phase"] in ("initiate", "hold")
    if prior["phase"] == "complete":
        current = lanes[prior["target_lane_id"]]
        prior.update(source_lane_id=current.id, action=None, started_at=None)
    desired = prior["target_lane_id"] if active else None
    if active:
        target = lanes.get(desired)
        side = direction(current, desired)
        still_legal = (side != KEEP and not _unavailable(scene, manager, current, target, lanes, side))
        if still_legal and manager._lane(scene, lanes) is target and scene.rules.get("hazard_changed"):
            # A reversal after crossing requires permission in the opposite direction.
            reverse = direction(target, current.id)
            if reverse != KEEP and not _unavailable(scene, manager, target, current, lanes, reverse):
                manager.import_state(prior)
                manager.state.update(phase="initiate", action="T6", source_lane_id=target.id,
                                     target_lane_id=current.id, return_lane_id=current.id,
                                     complete_since=None, started_at=float(scene.time),
                                     revision=prior["revision"]+1, selected_source="base_lane_change")
                back = manager._result(manager._continuation(scene,current,lanes), [], perf_counter(), "abort")
                out.choices[reverse] = (back, manager.export_state())
            out.choices[side] = (observed, prior)
            out.unavailable[KEEP] = "finishing_maneuver"
            if reverse not in out.choices:
                out.unavailable[RIGHT if side == LEFT else LEFT] = "return_not_permitted"
            return out
        # Never turn a nearest-lane ID flip into a fresh lane change.
        if not still_legal:
            current = manager._lane(scene, lanes) or current
            prior.update(phase="cancel", action=None, source_lane_id=current.id,
                         target_lane_id=current.id, return_lane_id=None,
                         last_cancelled_at=scene.time, revision=prior["revision"]+1)
            active = False

    for behavior in config["pdm"]["base_lateral_behaviors"]:
        manager.import_state(prior)
        keep = behavior == KEEP
        target = current if keep else lanes.get(current.left if behavior == LEFT else current.right)
        if keep:
            if not np.isfinite(current.width) or current.width < scene.ego.width:
                out.unavailable[behavior] = "insufficient_lane_width"
                continue
            # The original lane remains a possible abort, never a second change.
            if active:
                if not (manager._at_origin(scene, current, prior) or scene.rules.get("hazard_changed")):
                    out.unavailable[behavior] = "finishing_maneuver"
                    continue
                if not manager._shared_crossable(current, lanes[desired], scene.ego.position):
                    out.unavailable[behavior] = "return_boundary_closed"
                    continue
                manager.state.update(phase="cancel", last_cancelled_at=scene.time,
                                     return_lane_id=None, revision=prior["revision"]+1)
            manager.state.update(source_lane_id=current.id, target_lane_id=current.id,
                                 action=None, selected_source="navigation", started_at=None,
                                 complete_since=None)
            event = "abort" if active else observed.diagnostics.get("event")
        else:
            reason = _unavailable(scene, manager, current, target, lanes, behavior)
            if not reason and active and target.id != desired:
                reason = "maneuver_in_progress"
            if reason:
                out.unavailable[behavior] = reason
                continue
            if active:
                out.choices[behavior] = (observed, prior)
                continue
            required = manager._navigation_change_needed(scene, current, target, lanes)
            returning = target.id == (prior.get("return_lane_id") or scene.rules.get("return_lane_id"))
            manager.state.update(phase="initiate", source_lane_id=current.id, target_lane_id=target.id,
                                 action="T6" if returning else ("T1" if behavior == LEFT else "T2"),
                                 return_lane_id=target.id if returning else current.id,
                                 selected_source="navigation_lane_change" if required else "base_lane_change",
                                 started_at=float(scene.time), complete_since=None,
                                 revision=prior["revision"]+1)
            event = "initiate"
        try:
            path = (observed.road_center if keep and not active and
                    observed.diagnostics["target_lane_id"] == target.id
                    else manager._continuation(scene, target, lanes))
            if len(path) < 2 or not np.isfinite(path).all():
                raise ValueError("invalid_centerline")
        except (ValueError, IndexError, KeyError) as exc:
            out.unavailable[behavior] = f"invalid_lane_chain: {exc}"
            continue
        if manager.state["selected_source"] == "navigation_lane_change":
            out.required_lane_id = target.id
        choice = manager._result(path, [], perf_counter(), event)
        out.choices[behavior] = (choice, manager.export_state())
    return out


def right_pass_tracks(scene, predictions, config, times):
    """Freeze the original-lane leaders. The rule is applied to motion, never a proposal label."""
    rules = scene.rules
    passing = rules.get("allow_right_overtake", config["local_reference"]["allow_right_overtake"])
    bypass = rules.get("allow_right_bypass", True)
    if passing and bypass:
        return ()
    state = scene.diagnostics.get("maneuver_state", {})
    lanes = {lane.id: lane for lane in scene.lanes}
    source = lanes.get(scene.diagnostics.get("pdm_source_lane_id", scene.ego.lane_id))
    if source is None or source.right not in lanes:
        return ()
    required = rules.get("required_lane_id") or scene.diagnostics.get("required_lane_id")
    origin = state.get("return_lane_id") or rules.get("return_lane_id")
    if source.right in (required, origin) or state.get("selected_source") == "registered_borrowing":
        return ()
    result = []
    ego_s = project_polyline(scene.ego.position, source.center)[0]
    for key, actor in predictions.actors.items():
        if actor.kind not in ("vehicle", "bicycle", "static_obstacle"):
            continue
        stationary = (actor.kind == "static_obstacle" or
                      np.linalg.norm(actor.velocity) <= config["quality"]["stopped_speed_mps"])
        allowed = bypass if stationary else passing
        if allowed:
            continue
        s, d, heading = project_polyline(actor.position, source.center)
        if s <= ego_s or abs(d) > source.width/2 or actor.lane_id not in (None, source.id):
            continue
        if not stationary and np.cos(actor.heading-heading) <= 0.:
            continue
        track = np.asarray(predictions.trajectories[key])
        centre = np.column_stack([np.interp(times, predictions.times, track[:, i]) for i in (0,1)])
        angles = (np.full(len(times), heading) if stationary else
                  np.interp(times, predictions.times, np.unwrap(track[:,2])))
        tangent = np.column_stack((np.cos(angles), np.sin(angles)))
        # Do not classify passing a vehicle that has already exited the through lane.
        _, lateral, lane_heading = project_polyline(centre, source.center)
        in_lane = (np.abs(lateral) <= source.width/2) & (np.cos(angles-lane_heading)>0.)
        result.append((key, centre, tangent, in_lane, (scene.ego.width+actor.width)/2,
                       "bypass" if stationary else "overtake"))
    return result


def right_pass_violations(tracks, states):
    """Detect passing abeam on the right while the original leader remains in its lane."""
    result = [None]*len(states)
    for key, centre, tangent, in_lane, clearance, kind in tracks:
        delta = states[:, :, :2]-centre
        along = np.sum(delta*tangent, axis=-1)
        right = delta[:,:,0]*tangent[:,1]-delta[:,:,1]*tangent[:,0]
        crossed = (along[:, :-1]<0.) & (along[:, 1:]>=0.) & (right[:, 1:]>=clearance) & in_lane[1:]
        for index in np.flatnonzero(crossed.any(axis=1)):
            result[index] = dict(actor_id=key, kind=kind)
    return result


def _segments(scene, manager, lane, lanes):
    """Follow the directed road sequence, never an arbitrary outgoing edge."""
    chain = scene.diagnostics.get("interplan_navigation", {}).get("lane_continuations", {}).get(lane.id)
    if chain:
        return [lanes[key] for key in chain if key in lanes]
    result = [lane]
    order = [manager._segment(key) for key in scene.route_lane_ids]
    segment = manager._segment(lane.id)
    if segment in order:
        for group in order[order.index(segment)+1:]:
            successor = manager._successor(result[-1], group, lanes)
            if successor is None:
                break
            result.append(successor)
    return result


def _check_crossing(scene, manager, source, target, lanes, road, length):
    """Check the shared markings through the transition, including downstream sections."""
    start = project_polyline(scene.ego.position, road, heading=scene.ego.heading)[0]
    if polyline_lengths(road)[-1] - start < length:
        return "missing_transition_continuation"
    end = sample_polyline(road, start+length)
    heading = project_polyline(end, road, start+length)[2]
    normal = np.array([-np.sin(heading), np.cos(heading)])
    extent = np.array([-.5, .5])[:,None]*scene.ego.width
    section = LineString(end+extent*normal)
    pair = [_segments(scene, manager, lane, lanes) for lane in (source,target)]
    tol = manager.config["mpc"]["body_constraint_tolerance_m"]
    if not any(Polygon(l.polygon).buffer(tol).covers(section) for l in pair[1]):
        return "insufficient_target_cross_section"
    blocked = []
    for chain in pair:
        for lane in chain:
            for edge in lane.boundaries:
                if not edge.get("crossable") or "solid" in str(edge.get("marking","")).lower():
                    if len(edge.get("points", ())) >= 2:
                        blocked.append(edge["points"])
    return blocked


def transition_issue(scene, config, selection, behavior, lanes, road, path, length):
    """A finite tangent extrapolation for the controller cannot authorize a new lane."""
    from .planner import body_vertices
    _, state = selection.choices[behavior]
    source, target = (lanes[state[k]] for k in ("source_lane_id", "target_lane_id"))
    manager = LocalReferenceManager(config)
    manager._groups = scene.diagnostics.get("navigation_lane_groups", {})
    check = _check_crossing(scene, manager, source, target, lanes, road, length)
    if isinstance(check, str):
        return check
    if check:
        count = int(np.ceil(length/config["local_reference"]["sample_m"]))+1
        bodies = shapely.polygons(body_vertices(path[:count,[0,1,3]], scene.ego.length, scene.ego.width))
        if shapely.relate_pattern(bodies, shapely.MultiLineString(check), "T********").any():
            return "transition_crosses_solid_boundary"
    return None


def branch_end(scene, config, lane, road):
    """Stop only this longitudinal chain before a confirmed incompatible route branch."""
    if lane is None:
        return None
    nav = scene.diagnostics.get("interplan_navigation", {})
    if scene.diagnostics.get("borrow_timing") or scene.diagnostics.get("borrow_recovery"):
        return None
    chain = nav.get("lane_continuations", {}).get(lane)
    groups = scene.diagnostics.get("navigation_lane_groups", {})
    order = nav.get("ordered_roadblock_ids", ())
    if not chain or len(order) < 2 or any(groups.get(key)==order[1] for key in chain):
        return None
    if groups.get(lane) != order[0] or not nav.get("pre_branch_remaining_lane_changes"):
        return None
    start = project_polyline(scene.ego.position, road, scene.diagnostics.get("route_s")
                             if np.array_equal(road, scene.route) else None, scene.ego.heading)[0]
    return float(polyline_lengths(road)[-1] - start - config["rules"]["stop_margin_m"])
