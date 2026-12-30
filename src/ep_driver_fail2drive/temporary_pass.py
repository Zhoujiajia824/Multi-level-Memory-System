"""Fail2Drive-only temporary passage around an observed blocked lane.

The SDK's lane-change flag describes normal changes, not a route ending on
the opposite carriageway. Keep native edges immutable. Provide a bounded
planning view only for an out-and-back manoeuvre on a shared yellow dash.
No route IDs, scenario triggers or evaluator state are available here.
"""
from dataclasses import replace
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from nine_grid.geometry import actor_shape, project_polyline, sample_polyline
from nine_grid.perception_scope import observed_mobile_obstacle, select_perception_objects


def _pair(home, other, ego):
    if (home is None or other is None or home.left != other.id or other.left != home.id
            or min(home.width, other.width) < ego.width):
        return None
    s, _, h = project_polyline(ego.position, home.center)
    a = sample_polyline(home.center, s)
    t, _, k = project_polyline(a, other.center)
    b = sample_polyline(other.center, t)
    if math.cos(h-k) > -.5 or math.cos(h-ego.heading) <= .5:
        return None
    if (b-a) @ np.array([-math.sin(h), math.cos(h)]) <= 0:
        return None
    middle = Point((a+b)/2)
    edges = []
    for lane in (home, other):
        close = [e for e in lane.boundaries if LineString(e["points"]).distance(middle) <= .3]
        if len(close) != 1:
            return None
        edge = close[0]
        if (edge["kind"] != "Broken" or edge.get("native_color") != "Yellow"
                or edge.get("native_lane_change") != "NONE" or edge["crossable"] is not False):
            return None
        edges.append(edge)
    return edges


def continuing_pass(prior, lanes, ego, route_ids, tracker):
    """Revalidate the same physical lane pair before associating an opposing pose."""
    if not prior or ego.lane_id not in (prior["source"], prior["temporary"]):
        return None
    home, other = lanes.get(prior["source"]), lanes.get(prior["temporary"])
    if (not _pair(home, other, ego) or home.id not in route_ids or other.id in route_ids
            or actor_shape(ego).intersection(Polygon(other.polygon)).area <= 1e-10):
        return None
    pos = tracker.project(ego.position, ego.heading, update=False)
    if (not pos.valid or not prior["start_s"] <= pos.s_m <= prior["limit_s"]
            or home.id not in tracker.lane_ids[pos.segment_index:pos.segment_index+2]):
        return None
    return prior


def _window(scene, home, edges, config):
    """Only a static footprint that cannot be passed in-lane permits entry."""
    selected, _ = select_perception_objects(scene)
    station = scene.diagnostics["route_s"]
    ego = scene.ego
    blocks = []
    for actor in selected:
        if (actor.kind != "static_obstacle" or observed_mobile_obstacle(scene, actor)
                or not actor.visible or actor.lane_id != home.id):
            continue
        corners = np.asarray(actor_shape(actor).exterior.coords)[:-1]
        _, lateral, _ = project_polyline(corners, home.center)
        free = max(home.width/2 + min(lateral), home.width/2 - max(lateral))
        if free >= ego.width:
            continue
        along = project_polyline(corners, scene.route)[0]
        if min(along) > station + ego.length/2:
            blocks.append((float(min(along)), float(max(along)), actor.id))
    if not blocks:
        return None
    # Split separate groups if the complete vehicle could fit in between.
    blocks.sort()
    end = blocks[0][1]
    ids = []
    for near, far, key in blocks:
        if near > end + ego.length:
            break
        ids.append(key)
        end = max(end, far)
    clear = end + ego.length/2
    minimum = config["transition_min_m"]
    length = max(minimum, config["transition_time_s"] * max(
        np.linalg.norm(ego.velocity), scene.rules.get("desired_speed") or 0.))
    limit = min(clear + length + ego.length, scene.rules["goal_s"] - ego.length/2)
    if scene.rules.get("stop_s") is not None:
        limit = min(limit, scene.rules["stop_s"] - ego.length/2)
    start = max(0., station - ego.length)
    for edge in edges:
        ends = project_polyline(np.asarray(edge["points"])[[0, -1]], scene.route)[0]
        start = max(start, min(ends))
        limit = min(limit, max(ends) - ego.length/2)
    if start > station-ego.length/2 or limit < max(clear, station+minimum)+minimum:
        return None
    return dict(source=home.id, temporary=home.left, blocker_ids=ids,
                start_s=float(start), clear_after_s=float(clear), limit_s=float(limit),
                basis="observed_static_blockage_two_way_yellow_broken_return_required",
                native_lane_change="NONE", native_crossable=False)


def _split(lane, edge, points):
    line = LineString(edge["points"])
    lo, hi = sorted(line.project(Point(pt)) for pt in points)
    if hi <= lo:
        return None
    boundaries = [e for e in lane.boundaries if e is not edge]
    for name, a, b in (("before", 0., lo), ("pass", lo, hi), ("after", hi, line.length)):
        if b-a > 1e-7:
            boundaries.append(dict(edge, id=edge["id"]+":"+name,
                points=np.asarray(substring(line, a, b).coords).tolist(),
                native_crossable=False, crossable=name=="pass", temporary_only=name=="pass"))
    return replace(lane, boundaries=boundaries)


def planning_view(scene, config, prior):
    if not config or not scene.diagnostics["lane_map_complete"]:
        return None
    lanes = {lane.id: lane for lane in scene.lanes}
    home = lanes.get(prior["source"] if prior else scene.ego.lane_id)
    if home is None or home.id not in scene.route_lane_ids or home.left in scene.route_lane_ids:
        return None
    other = lanes.get(home.left)
    edges = _pair(home, other, scene.ego)
    if not edges:
        return None
    window = prior or _window(scene, home, edges, config)
    if not window:
        return None
    points = sample_polyline(scene.route, np.array([window["start_s"], window["limit_s"] + scene.ego.length/2]))
    for lane, edge in zip((home, other), edges):
        lanes[lane.id] = _split(lane, edge, points)
        if lanes[lane.id] is None:
            return None
    scene.lanes = list(lanes.values())
    scene.diagnostics["temporary_obstacle_pass"] = dict(window)
    return window
