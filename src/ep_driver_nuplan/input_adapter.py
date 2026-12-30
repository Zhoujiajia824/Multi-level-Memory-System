"""Causal nuPlan observations -> world-coordinate planning snapshots.

Only PlannerInitialization and PlannerInput are consumed.  This module does not
receive a scenario object, original sensor blobs, scorer caches or future tracks.
It intentionally uses NumPy/Shapely APIs available in the official SDK runtime.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from copy import deepcopy

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union, substring

from nine_grid.contracts import Actor, Lane, SceneSnapshot


class RouteConnectivityError(ValueError):
    """A public route cannot be traversed on the directed native map."""


def covers_at_coordinate_precision(area, shape):
    """Native-face predicate with only a float64 coordinate-roundoff bound.

    UTM-scale overlays can leave an ULP-scale slit along a shared native seam.
    Rebase the predicate locally, then bound BOTH missing area and maximum
    distance. This never returns or replaces an expanded permission geometry.
    NumPy/Shapely 1.x suffice for use in the official SDK adapter.
    """
    if area.covers(shape):
        return True
    if area.is_empty or shape.is_empty or not area.is_valid or not shape.is_valid:
        return False
    from shapely.affinity import translate
    scale=max(1.,*(abs(float(value)) for value in (*area.bounds,*shape.bounds)))
    epsilon=16.*float(np.spacing(scale))
    origin=shape.centroid
    local_area=translate(area,xoff=-origin.x,yoff=-origin.y)
    local_shape=translate(shape,xoff=-origin.x,yoff=-origin.y)
    outside=local_shape.difference(local_area)
    if outside.is_empty:
        return True
    if float(outside.area)>epsilon*float(local_shape.length):
        return False
    # A round buffer with one segment per quadrant is inscribed: every tested
    # point remains within epsilon of the unchanged original native area.
    # The distance predicate also rejects zero-area, arbitrarily long slivers.
    return local_area.buffer(epsilon,1).covers(outside)



def _xy(value):
    result = np.asarray([value.x, value.y], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite current SDK vector")
    return result


def _rotate(value, heading):
    c, s = math.cos(heading), math.sin(heading)
    return np.asarray(value, float) @ np.asarray([[c, s], [-s, c]])


def _wrap(value):
    return (float(value) + math.pi) % (2 * math.pi) - math.pi


def _clean(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Map baseline must contain finite world XY points")
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-7]]
    if len(points) < 2:
        raise ValueError("Degenerate public map baseline")
    return points


def project(points, position):
    """Exact Euclidean residual, including displacement beyond either endpoint."""
    points = _clean(points)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    fraction = np.clip(np.sum((np.asarray(position) - points[:-1]) * delta, axis=1) / lengths ** 2, 0, 1)
    feet = points[:-1] + fraction[:, None] * delta
    distances = np.linalg.norm(feet - position, axis=1)
    index = int(np.argmin(distances))
    arc = np.r_[0., np.cumsum(lengths)]
    return (float(arc[index] + fraction[index] * lengths[index]),
            float(distances[index]), float(math.atan2(delta[index, 1], delta[index, 0])))


def ego_actor(state, time_s):
    """Convert body-frame rear-axle dynamics to world-frame centre dynamics."""
    vehicle = state.car_footprint.vehicle_parameters
    pose = state.rear_axle
    heading = float(pose.heading)
    rear = float(vehicle.rear_axle_to_center)
    omega = float(state.dynamic_car_state.angular_velocity)
    alpha = float(state.dynamic_car_state.angular_acceleration)
    velocity = _xy(state.dynamic_car_state.rear_axle_velocity_2d) + [0., rear * omega]
    acceleration = (_xy(state.dynamic_car_state.rear_axle_acceleration_2d)
                    + [-rear * omega ** 2, rear * alpha])
    position = _xy(pose) + rear * np.array([math.cos(heading), math.sin(heading)])
    if not all(math.isfinite(x) and x > 0 for x in (rear, vehicle.length, vehicle.width, vehicle.wheel_base)):
        raise ValueError("Invalid official ego vehicle dimensions")
    return Actor("ego", "vehicle", position, _rotate(velocity, heading),
                 _rotate(acceleration, heading), heading, float(vehicle.length), float(vehicle.width),
                 wheelbase_m=float(vehicle.wheel_base), rear_axle_to_center_m=rear,
                 history=[dict(time=time_s, position=position.tolist(),
                               velocity=_rotate(velocity, heading).tolist(), observed=True)])


class NuPlanInputAdapter:
    """Persistent directed-map adapter; observations always come from simulation."""

    def __init__(self, initialization, config, scenario_id, map_radius_m=120.):
        self.map_api = initialization.map_api
        self.public_order = []
        for key in map(str, initialization.route_roadblock_ids):
            if not self.public_order or key != self.public_order[-1]:
                self.public_order.append(key)
        if not self.public_order:
            raise ValueError("nuPlan planner requires the public roadblock route")
        self._supplied_order = tuple(self.public_order)
        self._local_prefix = None
        self._route_gap = None
        self.goal = initialization.mission_goal
        self.config = config
        self.desired_speed = float(config.get("environment", {}).get(
            "desired_speed_mps", config.get("desired_speed_mps", 10.)))
        if not math.isfinite(self.desired_speed) or self.desired_speed <= 0:
            raise ValueError("desired_speed_mps must be a finite positive planner setting")
        self.scenario_id = str(scenario_id)
        self.map_radius = float(map_radius_m)
        if not math.isfinite(self.map_radius) or self.map_radius < 60:
            raise ValueError("map_radius_m must cover at least the configured local lane range")
        self.t0_us = None
        self.previous_time_us = None
        self.previous_lane_id = None
        self.previous_physical_lane_id = None
        self.route_cursor = 0
        self._goal_binding = None
        self.objects = {}
        self._lane_cache = {}
        self._route_blocks = {}
        self._connector_blocks = set()
        self._route_bridge = None
        self._initial_join = None
        self._failure_context = {}
        self._navigation_observation = None
        self._history = {}
        self._bounds = {}
        self._map_anchor = self._map_patch = None
        self._intersections = ()

    def _block(self, key):
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        if str(key) not in self._route_blocks:
            obj = self.map_api.get_map_object(str(key), Layer.ROADBLOCK)
            if obj is None:
                obj = self.map_api.get_map_object(str(key), Layer.ROADBLOCK_CONNECTOR)
                if obj is not None:
                    self._connector_blocks.add(str(key))
            if obj is None:
                raise ValueError("Missing public roadblock: " + str(key))
            self._route_blocks[str(key)] = obj
        return self._route_blocks[str(key)]

    def _link_blocks(self):
        """Repair only directed gaps between ordered public roadblock waypoints."""
        result = [self.public_order[0]]
        for target in self.public_order[1:]:
            source = result[-1]
            if source == target:
                continue
            queue, visited, found = deque([(self._block(source), [source])]), {source}, None
            while queue:
                block, path = queue.popleft()
                if len(path) > 30:
                    continue
                for neighbor in block.outgoing_edges:
                    key = str(neighbor.id)
                    if key == target:
                        found = path + [key]
                        break
                    if key not in visited and key not in self.public_order:
                        visited.add(key)
                        queue.append((neighbor, path + [key]))
                if found:
                    break
            if found is None:
                raise RouteConnectivityError("Public roadblock order has no directed connection: %s -> %s" % (source, target))
            result.extend(found[1:])
        return result

    def _join_initial_route(self, ego, lanes):
        """Connect an off-route log start to the supplied mission using native edges.

        Only initial observations may establish a prefix. Once driving, the
        observed-motion and ordered-transition checks remain authoritative.
        A roadblock path must also pass the lane-level graph in _navigation.
        """
        if self.previous_time_us is not None or self.previous_lane_id is not None:
            return False
        groups = {key: str(self.objects[key].get_roadblock_id()) for key in lanes}
        source = groups[ego.lane_id]
        if source in self.public_order:
            return False
        goal = self._bind_mission_goal(lanes, groups)
        ordered = self.public_order[:goal['route_index'] + 1]
        queue = deque([(source, [source])])
        visited = {source}
        while queue:
            block, path = queue.popleft()
            if len(path) > 30:
                continue
            edges = sorted(self._block(block).outgoing_edges, key=lambda e: str(e.id))
            for edge in edges:
                key = str(edge.id)
                if key in visited:
                    continue
                if key in ordered:
                    join = ordered.index(key)
                    self._initial_join = dict(original_roadblocks=list(self.public_order),
                        approach=path, join_index=join, join_block=key,
                        policy="initial_observed_block_directed_successors_to_public_route")
                    self.public_order = path + self.public_order[join:]
                    self._goal_binding = None
                    self._map_anchor = self._map_patch = None
                    return True
                if key not in self.public_order:
                    visited.add(key)
                    queue.append((key, path + [key]))
        return False

    def _reachable_prefix(self, ego, lanes, reason):
        """Keep driving on connected map geometry when the log's mission is disconnected.

        This is a local guidance endpoint, never a replacement mission goal.
        It is selected once, before the first control. No mid-drive wrong
        turn, missing pose, bad projection or invalid map is recovered here.
        """
        groups = {key: str(self.objects[key].get_roadblock_id()) for key in lanes}
        goal_xy = np.array([self.goal.x, self.goal.y], float)
        if not np.isfinite([*goal_xy, self.goal.heading]).all():
            raise ValueError("Non-finite official mission goal")
        # Prefer the longest available ordered prefix. If the actual start
        # lies outside the log route, use only mapped longitudinal successors.
        order = self.public_order
        first = groups[ego.lane_id]
        start = order.index(first) if first in order else None
        paths = deque([([ego.lane_id], start)])
        visited = set()
        options = []
        while paths:
            path, index = paths.popleft()
            key = path[-1]
            if (key, index) in visited:
                continue
            visited.add((key, index))
            lane = lanes[key]
            successors = []
            for nxt in sorted(lane.successors):
                if nxt in path or not self._continuous_successor(lanes, key, nxt):
                    continue
                step = index
                if index is not None and groups[nxt] != groups[key]:
                    step += 1
                    if step >= len(order) or groups[nxt] != order[step]:
                        continue
                successors.append((path + [nxt], step))
            # A branch may merge into another explored branch. Keep all
            # reachable ends as candidates, preferring a real continuation.
            endpoint = lane.center[-1]
            options.append((bool(successors), -(index or 0),
                            float(np.linalg.norm(goal_xy - endpoint)), path))
            paths.extend(successors)
        chosen = min(options)[-1]
        prefix = []
        for key in chosen:
            if not prefix or prefix[-1] != groups[key]:
                prefix.append(groups[key])
        self._local_prefix = dict(reason=str(reason), native_lane_ids=chosen,
            policy='initial_native_successors_only_global_goal_unresolved')
        self.public_order = prefix
        self.route_cursor = 0
        self._goal_binding = None
        self._route_bridge = None

    def _lane(self, obj, fallback_speed):
        key = str(obj.id)
        cached = self._lane_cache.get(key)
        if cached is not None:
            return cached
        center = _clean([[point.x, point.y] for point in obj.baseline_path.discrete_path])
        polygon = obj.polygon
        if polygon.is_empty or not polygon.is_valid or polygon.geom_type != "Polygon":
            raise ValueError("Invalid public lane polygon: " + key)
        left, right = obj.adjacent_edges
        neighbors = lambda edge: str(edge.id) if edge is not None else None
        baseline = obj.baseline_path.linestring
        probes = [baseline.interpolate(fraction, normalized=True) for fraction in (.2, .4, .6, .8)]
        width = float(np.median([p.distance(obj.left_boundary.linestring) +
                                 p.distance(obj.right_boundary.linestring) for p in probes]))
        speed = obj.speed_limit_mps
        speed = float(speed) if speed is not None and math.isfinite(float(speed)) and speed > 0 else fallback_speed
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Invalid public lane width: " + key)
        boundaries = []
        for side, neighbor in (("left", left), ("right", right)):
            boundary = getattr(obj, side + "_boundary")
            label = getattr(boundary, "marking", None)
            marking = str(getattr(label, "name", label) or "unknown").lower()
            permitted = getattr(boundary, "crossable", None)
            forbidden = ("solid" in marking or marking in ("curb", "barrier", "continuous")
                         or (permitted is not None and not bool(permitted)))
            provenance = ("nuplan_explicit_boundary" if forbidden or permitted is not None
                          or marking in ("dashed", "broken") else
                          "nuplan_directed_lane_adjacency_assumption_no_paint_labels")
            boundaries.append(dict(id=key + ":" + side, kind="line" if forbidden else "virtual_lane_boundary",
                points=np.asarray(boundary.linestring.coords, float).tolist(),
                crossable=neighbor is not None and not forbidden, marking=marking,
                permission_source=provenance,
                geometry_source="nuplan_vector_lane_boundary_not_painted_line"))
        lane = Lane(key, center, np.asarray(polygon.exterior.coords, float), width, speed,
                    successors=[str(edge.id) for edge in obj.outgoing_edges],
                    left=neighbors(left), right=neighbors(right), boundaries=boundaries)
        self._lane_cache[key] = lane
        self._bounds[key] = polygon.bounds
        self.objects[key] = obj
        return lane

    def _map(self, ego):
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        layers = [Layer.LANE, Layer.LANE_CONNECTOR, Layer.CROSSWALK,
                  Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA]
        # A static patch with a margin always contains the full requested
        # radius. Only the map is reused. Tracks and signals change every tick.
        margin = self.map_radius / 10
        if self._map_anchor is not None and np.linalg.norm(ego.position-self._map_anchor) <= margin:
            return self._map_patch
        nearby = self.map_api.get_proximal_map_objects(Point2D(*ego.position), self.map_radius+margin, layers)
        fallback = self.desired_speed
        lane_objects = {str(obj.id): obj for layer in (Layer.LANE, Layer.LANE_CONNECTOR)
                        for obj in nearby[layer]}
        if not self._route_blocks:
            try:
                self.public_order = self._link_blocks()
            except RouteConnectivityError as error:
                # The break may precede the observed start. The lane graph
                # must still prove a path from the actual start to the goal.
                self._route_gap = str(error)
        # Public route geometry is known beforehand; keep it instead of losing
        # the goal or required turn at the edge of a moving spatial query.
        for block_id in self.public_order:
            for obj in self._block(block_id).interior_edges:
                lane_objects[str(obj.id)] = obj
        lanes = {key: self._lane(obj, fallback) for key, obj in lane_objects.items()}
        self._connector_blocks.update(str(obj.get_roadblock_id()) for obj in nearby[Layer.LANE_CONNECTOR])
        self._intersections = tuple(obj.polygon for obj in nearby[Layer.INTERSECTION]
                                    if not obj.polygon.is_empty and obj.polygon.is_valid)
        if not lanes:
            raise ValueError("No usable current map lanes")
        road_parts = [obj.polygon for layer in (Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA)
                      for obj in nearby[layer] if not obj.polygon.is_empty and obj.polygon.is_valid]
        road_parts.extend(self._block(key).polygon for key in self.public_order)
        road = unary_union(road_parts)
        if road.is_empty or not road.is_valid or road.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError("Official drivable map layers are empty or invalid")
        crosswalks = [np.asarray(obj.polygon.exterior.coords, float).tolist()
                      for obj in nearby[Layer.CROSSWALK] if obj.polygon.geom_type == "Polygon"]
        self._map_anchor = ego.position.copy()
        self._map_patch = lanes, road, crosswalks
        return self._map_patch

    def _intersection_reference(self, ego, lanes, previous):
        """Use a unique public turn direction in an unlabelled part of a junction.

        A connector baseline is a navigation chart, not a physical road edge.
        Require the full lateral projection inside one real intersection face.
        Never move the observed pose, expand the road, or use oncoming lanes.
        """
        point = Point(ego.position)
        faces = [area for area in self._intersections if area.covers(point)]
        if not faces:
            return None
        matches = []
        for key, lane in lanes.items():
            block = str(self.objects[key].get_roadblock_id())
            if block not in self._connector_blocks or block not in self.public_order[self.route_cursor:]:
                continue
            if previous is not None and previous.id != key and not self._continuous_successor(lanes, previous.id, key):
                continue
            arc, distance, tangent = project(lane.center, ego.position)
            line = LineString(lane.center)
            if not 0. < arc < line.length or abs(_wrap(tangent - ego.heading)) > .35:
                continue
            span = LineString([point, line.interpolate(arc)])
            if any(face.covers(span) for face in faces):
                matches.append((key, block, arc, distance))
        if not matches or len({row[1] for row in matches}) != 1:
            return None
        key, block, arc, distance = min(matches, key=lambda row: (row[3], row[0]))
        self._failure_context.update(selected_lane_id=key, selected_roadblock_id=block)
        return key, dict(projection_residual_m=distance, lane_s_m=arc, valid=True,
                         source='public_turn_inside_native_intersection', roadblock_id=block)

    def _associate(self, actor, lanes, *, strict=False):
        candidates = []
        evidence = []
        previous = lanes.get(self.previous_physical_lane_id or self.previous_lane_id) if strict else None
        active_order = self.public_order[self.route_cursor:self.route_cursor + 3]
        for key, lane in lanes.items():
            x, y = actor.position
            x0, y0, x1, y1 = self._bounds[key]
            margin = lane.width/2+2 if strict else 1.
            if x < x0-margin or x > x1+margin or y < y0-margin or y > y1+margin:
                continue
            arc, residual, heading = project(lane.center, actor.position)
            difference = abs(_wrap(heading - actor.heading))
            polygon = Polygon(lane.polygon)
            inside = polygon.covers(Point(actor.position))
            covers = inside or polygon.buffer(.05).covers(Point(actor.position))
            block = str(self.objects[key].get_roadblock_id())
            relation = ("previous_lane" if previous is not None and key == previous.id else
                        "direct_successor" if previous is not None and key in previous.successors else
                        "adjacent_lane" if previous is not None and key in (previous.left, previous.right) else
                        "unconnected_or_initial")
            rejection = None
            if difference > math.pi / 2:
                rejection = "opposite_heading"
            elif not covers and residual > lane.width / 2 + (2. if strict else .5):
                rejection = "outside_current_lane_geometry"
            if strict:
                evidence.append(dict(lane_id=key, roadblock_id=block, inside_polygon=bool(inside),
                    within_boundary_tolerance=bool(covers), projection_residual_m=residual,
                    heading_error_rad=difference, lane_s_m=arc, relation=relation, rejection=rejection))
            if rejection is not None:
                continue
            if strict:
                # Geometry is authoritative. Topology only disambiguates lanes
                # that actually cover the observed centre; never snap a real
                # wrong turn or a completed parallel lane change onto the route.
                containment = 0 if inside else (1 if covers else 2)
                continuity = {"previous_lane": 0, "direct_successor": 1, "adjacent_lane": 2}.get(relation, 3)
                order = active_order.index(block) if block in active_order else len(active_order)
                rank = (containment, continuity if containment < 2 else 3,
                        order if containment < 2 else len(active_order), residual + difference, key)
            else:
                rank = (not covers, residual + difference, key)
            candidates.append((rank, key, residual, arc))
        if strict:
            self._failure_context["association_candidates"] = sorted(evidence,
                key=lambda row: (row["rejection"] is not None, row["projection_residual_m"],
                                 row["heading_error_rad"], row["lane_id"]))[:32]
        if not candidates:
            if strict:
                turn = self._intersection_reference(actor, lanes, previous)
                if turn is not None:
                    return turn
                raise ValueError("Current ego cannot be associated with nearby directed map geometry")
            return None, None
        if strict:
            # Continuity is a tie-break within a small geometric ambiguity,
            # not a reason to retain an old lane whose tangent/centre is now
            # materially worse than the current observation's best match.
            geometric = min(candidates, key=lambda item: (item[0][0], item[0][3], item[1]))
            best_rank, best_key, best_residual, _ = geometric
            angles = {row["lane_id"]: row["heading_error_rad"] for row in evidence}
            plausible = [item for item in candidates
                if item[0][0] == best_rank[0] and item[0][3] <= best_rank[3] + .25
                and item[2] <= best_residual + .25 and angles[item[1]] <= angles[best_key] + .15]
            _, key, residual, arc = min(plausible or [geometric])
            # nuPlan intersection polygons can overlap or continue long
            # after their baseline ended. Only use a covering public lane
            # or an actual connected baseline under the observed position.
            selected = lanes[key]
            length = LineString(selected.center).length
            overhang = residual > selected.width / 2 + .3 and (
                arc <= 1e-6 or arc >= length - 1e-6)
            off_route_start = previous is None and str(self.objects[key].get_roadblock_id()) not in self.public_order
            if overhang or off_route_start:
                matches = []
                for rank, candidate, distance, along in candidates:
                    if (candidate == key or angles[candidate] > .35 or
                            distance > lanes[candidate].width / 2 + .3 or
                            str(self.objects[candidate].get_roadblock_id()) not in self.public_order):
                        continue
                    direct = overhang and (
                        (arc >= length - 1e-6 and self._continuous_successor(lanes, key, candidate)) or
                        (arc <= 1e-6 and self._continuous_successor(lanes, candidate, key)))
                    if direct or (off_route_start and rank[0] == 0):
                        matches.append((distance + angles[candidate], candidate, distance, along))
                if matches:
                    _, key, residual, arc = min(matches)
                    self._failure_context['native_reassociation'] = dict(
                        from_lane=selected.id, to_lane=key, overhang=bool(overhang))
            self._failure_context["association_policy"] = dict(
                geometry_first=True, topology_tie_score_tolerance=.25,
                topology_tie_heading_tolerance_rad=.15,
                geometric_best_lane_id=best_key, topological_tie_lane_ids=[item[1] for item in plausible])
        else:
            _, key, residual, arc = min(candidates)
        if strict:
            self._failure_context["selected_lane_id"] = key
            self._failure_context["selected_roadblock_id"] = str(self.objects[key].get_roadblock_id())
        return key, dict(projection_residual_m=residual, lane_s_m=arc,
                         valid=True, source="actual_current_pose_native_map")

    def _bind_mission_goal(self, lanes, groups):
        """Associate the supplied goal with its actual ordered public route.

        nuPlan can keep the original full-log roadblock list while supplying
        a shorter scenario's expert goal. The last roadblock is consequently
        not necessarily the roadblock containing PlannerInitialization's goal.
        """
        if self._goal_binding is not None:
            return self._goal_binding
        goal_position = np.array([float(self.goal.x), float(self.goal.y)])
        public = set(self.public_order)
        goal_lanes = [lane for lane in lanes.values() if groups[lane.id] in public]
        if not goal_lanes:
            raise ValueError("Mission-goal public route has no native lane geometry")
        def goal_rank(lane):
            _, residual, heading = project(lane.center, goal_position)
            difference = abs(_wrap(heading - self.goal.heading))
            return (difference > math.pi / 2, Polygon(lane.polygon).distance(Point(goal_position)),
                    residual, difference, lane.id)
        goal_lane = min(goal_lanes, key=goal_rank)
        rank = goal_rank(goal_lane)
        if rank[0] or rank[1] > 3.:
            raise RouteConnectivityError("Mission goal cannot be associated with its directed public roadblock")
        goal_block = groups[goal_lane.id]
        occurrences = [i for i, key in enumerate(self.public_order) if key == goal_block]
        # Keep explicitly ordered loops. A repeated goal block is not a reason
        # to skip the intervening route or rebind to a different lap each frame.
        self._goal_binding = dict(lane_id=goal_lane.id, roadblock_id=goal_block,
            route_index=occurrences[-1], matching_route_indices=occurrences,
            polygon_distance_m=rank[1], baseline_residual_m=rank[2], heading_error_rad=rank[3],
            policy="original_goal_geometry_direction_and_last_ordered_roadblock_occurrence")
        return self._goal_binding

    @staticmethod
    def _continuous_successor(lanes, source, target):
        return bool(source in lanes and target in lanes and target in lanes[source].successors
                    and np.linalg.norm(lanes[source].center[-1] - lanes[target].center[0]) <= 2.)

    def _connector_bridge(self, current, lanes, groups, end):
        """A native alternative connector may rejoin the next public road.

        No roadblock containing road lanes may be skipped. The observed entry
        must be a direct successor of the preceding actual lane; a route-wide
        nearest-lane search or an arbitrary detour is never used.
        """
        cached = self._route_bridge
        if cached is not None and cached["source_cursor"] == self.route_cursor:
            path = cached["lane_path"]
            if current.id in path[:-1]:
                index = path.index(current.id)
                if (self.previous_lane_id == current.id or
                        self._continuous_successor(lanes, self.previous_lane_id, current.id)):
                    return path[index:], cached["join_index"]
            return None
        previous = lanes.get(self.previous_lane_id)
        if (previous is None or groups.get(previous.id) != self.public_order[self.route_cursor]
                or groups[current.id] not in self._connector_blocks
                or not self._continuous_successor(lanes, previous.id, current.id)):
            return None
        for join in range(self.route_cursor + 1, min(end, self.route_cursor + 5)):
            skipped = self.public_order[self.route_cursor + 1:join]
            if any(key not in self._connector_blocks for key in skipped):
                break
            target_block = self.public_order[join]
            queue, found = deque([[current.id]]), None
            while queue:
                path = queue.popleft()
                if len(path) > 5:
                    continue
                for successor in lanes[path[-1]].successors:
                    if successor in path or not self._continuous_successor(lanes, path[-1], successor):
                        continue
                    block = groups[successor]
                    if block == target_block:
                        found = path + [successor]
                        break
                    if block in self._connector_blocks and block not in self.public_order:
                        queue.append(path + [successor])
                if found is not None:
                    break
            if found is not None:
                self._route_bridge = dict(source_cursor=self.route_cursor, join_index=join,
                    lane_path=found, skipped_connector_ids=list(skipped),
                    policy="observed_native_connector_entry_to_next_ordered_public_block")
                return found, join
        return None

    def _ordered_advance(self, ego, current, target_index, lanes, groups):
        """Verify an observed transition before advancing a public occurrence.

        Being located on a later public block is not proof that its earlier
        roads were traversed. Between consecutive observations, a short chain
        of native connector segments may be crossed, but an unobserved public
        road cannot be silently counted as completed. Alternative connectors
        can rejoin only the join occurrence retained by an existing bridge.
        """
        previous = lanes.get(self.previous_lane_id)
        evidence = dict(from_cursor=self.route_cursor, to_cursor=target_index,
            previous_lane_id=self.previous_lane_id, current_lane_id=current.id,
            policy="observed_native_successors;ordered_occurrences;no_unobserved_public_road_skip")
        self._failure_context["navigation"]["ordered_advance"] = evidence
        def observed_motion_allows(path):
            observed = self._navigation_observation
            if observed is None:
                evidence["motion_check"] = "no_previous_snapshot_anchor_for_direct_adapter_call"
                return True
            dt = float(self._failure_context["time"] - observed["time"])
            previous_s, previous_residual, _ = project(lanes[path[0]].center, np.asarray(observed["position"]))
            current_s, _, _ = project(lanes[path[-1]].center, ego.position)
            distance = float(LineString(lanes[path[0]].center).length) - previous_s + current_s
            distance += sum(float(LineString(lanes[key].center).length) for key in path[1:-1])
            distance += sum(float(np.linalg.norm(lanes[a].center[-1] - lanes[b].center[0]))
                            for a, b in zip(path, path[1:]))
            initial_speed = float(np.linalg.norm(observed["velocity"]))
            current_speed = float(np.linalg.norm(ego.velocity))
            acceleration = float(self.config.get("mpc", {}).get("acceleration_max_mps2", 3.))
            # One bounded allowance for the entire observed transition, not a
            # fresh tolerance on every native segment of a long return path.
            tolerance = 2.
            upper = max(initial_speed, current_speed) * dt + .5 * acceleration * dt ** 2 + tolerance
            endpoint_distance = distance
            prefix_bridge = None
            overlap_bridge = None
            if dt > 0 and distance > upper and len(path) == 2:
                # A successor's polygon may begin well before its baseline.
                # Changing native polygon membership there does not mean that
                # the untravelled predecessor baseline tail was just driven.
                # Reproject only these two observed poses onto this already
                # verified direct native edge; never search another road/lap.
                first, last = lanes[path[0]], lanes[path[-1]]
                before = np.asarray(observed["position"], dtype=float)
                prefix_s, prefix_residual, prefix_heading = project(last.center, ego.position)
                prefix_offset = float(np.dot(ego.position - last.center[0],
                    [math.cos(prefix_heading), math.sin(prefix_heading)]))
                native = unary_union([Polygon(first.polygon), Polygon(last.polygon)])
                prefix_case = (prefix_s <= 1e-7 and prefix_offset < -1e-7
                        and prefix_residual > last.width / 2 + .3
                        and Polygon(first.polygon).covers(Point(before))
                        and Polygon(last.polygon).covers(Point(ego.position))
                        and abs(_wrap(ego.heading - prefix_heading)) <= .35)
                # Native polygons may hand off AFTER their common baseline
                # endpoint. The previous pose then already has positive arc
                # on this direct successor although its polygon is still the
                # predecessor's. Charging that arc again invents travel.
                first_length=float(LineString(first.center).length)
                last_length=float(LineString(last.center).length)
                end_tangent=first.center[-1]-first.center[-2]
                end_tangent=end_tangent/float(np.linalg.norm(end_tangent))
                previous_end_offset=float(np.dot(before-first.center[-1],end_tangent))
                successor_before_s, _, _ = project(last.center,before)
                overlap_case=bool(previous_s >= first_length-1e-7 and previous_end_offset>1e-7
                    and 1e-7 < successor_before_s < prefix_s < last_length-1e-7
                    and Polygon(first.polygon).covers(Point(before))
                    and Polygon(last.polygon).covers(Point(ego.position))
                    and abs(_wrap(ego.heading-prefix_heading))<=.35)
                # The same early polygon handoff can occur close enough to
                # the successor baseline that the older far-prefix test is
                # false. Both observations must then remain on the verified
                # predecessor's local arc, not its still-untravelled tail.
                near_prefix_case=bool(target_index == self.route_cursor+1
                    and groups[first.id] == self.public_order[self.route_cursor]
                    and groups[last.id] == self.public_order[target_index]
                    and prefix_s <= 1e-7 and prefix_offset < -1e-7
                    and prefix_residual <= last.width/2+.3
                    and Polygon(first.polygon).covers(Point(before))
                    and Polygon(last.polygon).covers(Point(ego.position))
                    and abs(_wrap(ego.heading-prefix_heading))<=.35)
                if prefix_case or overlap_case or near_prefix_case:
                    chart = _clean(np.vstack([first.center, last.center]))
                    start, start_residual, _ = project(chart, before)
                    finish, finish_residual, tangent = project(chart, ego.position)
                    observed_distance = finish - start
                    displacement = float(np.linalg.norm(ego.position - before))
                    # This is a geometric bridge between the two actual
                    # observations, not an invented executed trajectory.
                    observed_bridge = LineString([before, ego.position])
                    strict_covered = bool(native.covers(observed_bridge))
                    covered = bool(strict_covered or covers_at_coordinate_precision(native, observed_bridge))
                    chart_line=LineString(chart)
                    native_chart_covered=True
                    if overlap_case:
                        native_chart_covered=bool(chart_line.is_simple and not chart_line.is_ring
                            and start>first_length and finish>start
                            and covers_at_coordinate_precision(native,substring(chart_line,start,finish)))
                    elif near_prefix_case:
                        native_chart_covered=bool(chart_line.is_simple and not chart_line.is_ring
                            and 0 < start < finish < first_length
                            and covers_at_coordinate_precision(native,substring(chart_line,start,finish)))
                    accepted = bool(covered and native_chart_covered and 0 < observed_distance <= upper and displacement <= upper
                        and start_residual <= first.width / 2 + .3
                        and finish_residual <= first.width / 2 + .3
                        and abs(_wrap(ego.heading - tangent)) <= .35)
                    review = dict(valid=accepted,
                        policy=("observed_direct_native_overlap_common_chart;unchanged_travel_bound" if overlap_case else
                            "observed_direct_native_near_prefix_common_chart;unchanged_travel_bound" if near_prefix_case else
                            "observed_direct_native_prefix_common_chart;unchanged_travel_bound"),
                        lane_path=list(path), previous_chart_s_m=start, current_chart_s_m=finish,
                        previous_residual_m=start_residual, current_residual_m=finish_residual,
                        current_baseline_residual_m=prefix_residual,
                        current_baseline_prefix_offset_m=prefix_offset,
                        projected_travel_m=observed_distance, actual_displacement_m=displacement,
                        observed_position_bridge_inside_native_union=covered,
                        observed_position_bridge_strict_native_covers=strict_covered,
                        observed_position_bridge_roundoff_qualified=bool(covered and not strict_covered),
                        native_union_coverage_policy='strict_covers_or_bounded_float64_coordinate_roundoff')
                    if overlap_case:
                        review.update(previous_baseline_s_m=previous_s,previous_baseline_residual_m=previous_residual,
                            previous_baseline_forward_endpoint_offset_m=previous_end_offset,
                            previous_successor_s_m=successor_before_s,native_common_chart_span_covered=native_chart_covered)
                        overlap_bridge=review
                    else:
                        if near_prefix_case:
                            review.update(previous_baseline_s_m=previous_s,
                                native_common_chart_span_covered=native_chart_covered,
                                predecessor_baseline_length_m=first_length)
                        prefix_bridge=review
                    if accepted:
                        distance = observed_distance
            evidence["observed_motion"] = dict(dt_s=dt, native_path_distance_m=distance,
                previous_speed_mps=initial_speed, current_speed_mps=current_speed,
                acceleration_max_mps2=acceleration, geometry_allowance_m=tolerance,
                maximum_distance_m=upper, valid=bool(dt > 0 and distance <= upper),
                allowance_policy="one_global_2m_allowance_not_per_segment")
            if prefix_bridge is not None:
                evidence["observed_motion"].update(baseline_endpoint_distance_m=endpoint_distance,
                    native_prefix_bridge=prefix_bridge)
            if overlap_bridge is not None:
                evidence["observed_motion"].update(baseline_endpoint_distance_m=endpoint_distance,
                    native_overlap_bridge=overlap_bridge)
            return dt > 0 and distance <= upper
        if self.previous_lane_id is None:
            evidence.update(valid=True, reason="initial_observed_pose_earliest_matching_occurrence")
            return True
        if previous is None:
            evidence.update(valid=False, reason="previous_observed_lane_geometry_missing")
            return False
        bridge = self._route_bridge
        if (bridge is not None and bridge["source_cursor"] == self.route_cursor
                and bridge["join_index"] == target_index and previous.id in bridge["lane_path"][:-1]):
            retained = bridge["lane_path"]
            start = retained.index(previous.id)
            path = retained[start:-1] + [current.id]
            if (all(self._continuous_successor(lanes, a, b) for a, b in zip(path, path[1:]))
                    and observed_motion_allows(path)):
                evidence.update(valid=True, reason="verified_connector_bridge_rejoin", lane_path=path)
                return True
        if groups[previous.id] != self.public_order[self.route_cursor]:
            evidence.update(valid=False, reason="previous_lane_not_on_expected_public_occurrence_or_bridge")
            return False
        queue = deque([(previous.id, self.route_cursor, [previous.id])])
        visited = {(previous.id, self.route_cursor)}
        while queue:
            identity, index, path = queue.popleft()
            if len(path) >= 12:
                continue
            for successor in lanes[identity].successors:
                if not self._continuous_successor(lanes, identity, successor):
                    continue
                block = groups[successor]
                next_index = (index if block == self.public_order[index] else
                              index + 1 if index < target_index and block == self.public_order[index + 1] else None)
                if next_index is None or next_index > target_index:
                    continue
                if successor == current.id and next_index == target_index:
                    if observed_motion_allows(path + [successor]):
                        evidence.update(valid=True, reason="ordered_native_transition", lane_path=path + [successor])
                        return True
                    continue
                # The previous road may have several native longitudinal
                # segments; any intermediate NEW public occurrence must be a
                # connector, not a road skipped by a route-wide graph search.
                if next_index > self.route_cursor and block not in self._connector_blocks:
                    continue
                node = (successor, next_index)
                if node not in visited:
                    visited.add(node)
                    queue.append((successor, next_index, path + [successor]))
        evidence.update(valid=False, reason=("native_path_exceeds_observed_travel_bound"
            if evidence.get("observed_motion", {}).get("valid") is False else
            "no_observed_ordered_native_transition_without_public_road_skip"))
        return False

    def _reference_prefix(self, ego, current, route, lanes, groups):
        """Complete a truncated source chart with verified native incoming tails.

        nuPlan lane polygons can begin before their own baseline. This prefix
        supplies map geometry for the already occupied approach and rear range;
        it never changes the current lane, public route cursor or mission.
        """
        arc, _, heading = project(current.center, ego.position)
        along = arc
        if arc < 1e-6:
            along = min(0., float(np.dot(ego.position - current.center[0],
                                        [math.cos(heading), math.sin(heading)])))
        rear = float(self.config.get("planning_objects", {}).get("rear_m", 20.))
        needed = max(0., rear - along)
        evidence = dict(lane_ids=[], length_m=0., required_rear_m=rear,
            source_lane_id=current.id, source_baseline_s_m=arc,
            policy="verified_native_incoming_geometry_only;chart_prefix_not_task_progress")
        if needed <= 1e-6:
            return route, current.center, evidence
        parts, visited, tail, occurrence = [], {current.id}, current, self.route_cursor
        history = [row for row in ego.history if row.get("observed") is True]
        history.append(dict(position=ego.position.tolist(), heading=ego.heading))
        while needed > 1e-6 and len(parts) < 8:
            candidates = []
            for identity, candidate in lanes.items():
                if identity in visited or not self._continuous_successor(lanes, identity, tail.id):
                    continue
                group = groups[identity]
                previous_index = (occurrence if group == groups[tail.id] else
                                  occurrence - 1 if occurrence > 0 and group == self.public_order[occurrence - 1] else None)
                observed = identity == self.previous_lane_id
                if previous_index is None and not observed:
                    continue
                matches = []
                length = float(LineString(candidate.center).length)
                for row in history:
                    s, residual, tangent = project(candidate.center, np.asarray(row["position"]))
                    angle = abs(_wrap(tangent - row.get("heading", ego.heading)))
                    if 1e-6 < s < length - 1e-6 and residual <= candidate.width / 2 + .3 and angle <= .35:
                        matches.append(residual + angle)
                candidates.append((not observed, not bool(matches), min(matches) if matches else float("inf"),
                                   identity, previous_index))
            supported = [candidate for candidate in candidates if not candidate[0] or not candidate[1]]
            # A unique directed public predecessor is also unambiguous map
            # evidence when the supplied history starts at the current lane.
            choices = supported or (candidates if len(candidates) == 1 else [])
            if not choices:
                evidence["stopped_reason"] = "no_unambiguous_observed_or_public_native_predecessor"
                break
            _, _, _, identity, previous_index = min(choices)
            predecessor = lanes[identity]
            points = predecessor.center
            lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            gap = float(np.linalg.norm(points[-1] - tail.center[0]))
            start = max(0., float(lengths[-1]) - max(1e-3, needed - gap))
            first = np.array([np.interp(start, lengths, points[:, axis]) for axis in (0, 1)])
            piece = _clean(np.vstack([first, points[lengths > start + 1e-7]]))
            parts.insert(0, piece)
            evidence["lane_ids"].insert(0, identity)
            added = float(LineString(piece).length) + gap
            evidence["length_m"] += added
            needed -= added
            visited.add(identity)
            tail = predecessor
            if previous_index is not None:
                occurrence = previous_index
        if not parts:
            return route, current.center, evidence
        return (_clean(np.vstack(parts + [route])),
                _clean(np.vstack(parts + [current.center])), evidence)

    def _navigation(self, ego, lanes):
        current = lanes[ego.lane_id]
        block = str(self.objects[current.id].get_roadblock_id())
        groups = {key: str(self.objects[key].get_roadblock_id()) for key in lanes}
        if self._local_prefix is None:
            binding = self._bind_mission_goal(lanes, groups)
        else:
            binding = dict(lane_id=self._local_prefix['native_lane_ids'][-1],
                           roadblock_id=self.public_order[-1], route_index=len(self.public_order)-1)
        self._failure_context["navigation"] = dict(current_lane_id=current.id,
            current_roadblock_id=block, current_lane_successors=list(current.successors),
            current_block_successors=[str(item.id) for item in self._block(block).outgoing_edges],
            route_cursor=self.route_cursor, expected_roadblock_id=self.public_order[self.route_cursor],
            goal_association=deepcopy(binding), connector_bridge=deepcopy(self._route_bridge))
        goal_lane = lanes[binding["lane_id"]]
        end = binding["route_index"] + 1
        indices = [i for i in range(self.route_cursor, end) if self.public_order[i] == block]
        if not indices:
            # Only a real immediate predecessor may join the retained route.
            # A discarded suffix or an earlier lap must not become a new route.
            if block in self.public_order:
                raise ValueError("Ego left the retained ordered route to the original mission goal")
            bridge = self._connector_bridge(current, lanes, groups, end)
            if bridge is not None:
                path, join = bridge
                connector_order = []
                for key in path[:-1]:
                    if not connector_order or groups[key] != connector_order[-1]:
                        connector_order.append(groups[key])
                order = connector_order + self.public_order[join:end]
                self._failure_context["navigation"]["connector_bridge"] = deepcopy(self._route_bridge)
            elif (self.previous_lane_id is None and self.route_cursor == 0
                    and self.public_order[0] in {str(item.id) for item in self._block(block).outgoing_edges}):
                order = [block] + self.public_order[:end]
            else:
                raise RouteConnectivityError("Ego left the ordered public route; no arbitrary global route projection")
        else:
            target_index = min(indices)
            if target_index > self.route_cursor and not self._ordered_advance(ego, current, target_index, lanes, groups):
                raise ValueError("Public route occurrence transition invalid: cannot skip unobserved public roads or exceed observed travel bound")
            self.route_cursor = target_index
            order = self.public_order[self.route_cursor:end]
            self._route_bridge = None
        # Separate mission routing from the *current* geometric reference.
        # A final goal three lanes away must not become today's Frenet source.
        nodes = {(index, key) for index, roadblock in enumerate(order)
                 for key in lanes if groups[key] == roadblock}
        reverse, forward = {}, {}
        for node in nodes:
            index, key = node
            lane = lanes[key]
            edges = []
            for successor in lane.successors:
                if successor not in lanes:
                    continue
                gap = float(np.linalg.norm(lane.center[-1] - lanes[successor].center[0]))
                if gap > 2.:
                    continue
                for next_index in (index, index + 1):
                    target = (next_index, successor)
                    if target in nodes:
                        edges.append((target, 0, float(LineString(lane.center).length + gap)))
            for adjacent in (lane.left, lane.right):
                target = (index, adjacent)
                if target in nodes and self._adjacent_valid(lane, lanes[adjacent]):
                    edges.append((target, 1, 0.))
            forward[node] = edges
            for target, changes, length in edges:
                reverse.setdefault(target, []).append((node, changes, length))
        goal_node = (len(order) - 1, goal_lane.id)
        remaining, queue = {}, [(0, 0., goal_node)]
        while queue:
            changes, length, node = heapq.heappop(queue)
            if (changes, length) >= remaining.get(node, (float("inf"), float("inf"))):
                continue
            remaining[node] = (changes, length)
            for predecessor, increment, distance in reverse.get(node, []):
                heapq.heappush(queue, (changes + increment, length + distance, predecessor))
        source_node = (0, current.id)
        if source_node not in remaining:
            raise RouteConnectivityError("Public route has no connected native lane path, including legal adjacent steps, to mission goal")
        source_changes = remaining[source_node][0]
        candidate_changes, preferred = {}, []
        for side in ("left", "right"):
            identity = getattr(current, side)
            node = (0, identity)
            if identity not in lanes or not self._adjacent_valid(current, lanes[identity], ego.position):
                continue
            count = remaining[node][0] if node in remaining else None
            candidate_changes[identity] = count
            if count is not None and count == source_changes - 1:
                preferred.append((remaining[node], side, identity))
        next_step = min(preferred) if preferred else None
        branch_chain_ends = {}
        def longitudinal_ids(start):
            ids, node, visited = [start[1]], start, {start}
            while len(ids) < 128:
                options = [(remaining[target], distance, target) for target, changes, distance in forward.get(node, [])
                           if changes == 0 and target in remaining and target not in visited]
                if not options:
                    # The graph proves this native lane needs a lateral step before
                    # reaching the next ordered roadblock. A clipped map or a
                    # traversal length limit alone is never a stopping reason.
                    if (node[0] < len(order)-1 and any(
                            changes == 1 and target in remaining
                            and remaining[target][0] < remaining[node][0]
                            for target, changes, _ in forward.get(node, []))):
                        branch_chain_ends[start[1]] = node[1]
                    break
                _, _, node = min(options)
                visited.add(node)
                ids.append(node[1])
            return ids
        continuation_ids = {key: longitudinal_ids((0, key)) for key in (current.id, current.left, current.right)
                            if key in lanes and (0, key) in remaining}
        # Distinguish the lateral moves needed BEFORE the next branch from
        # optional/required changes on a later roadblock near the mission goal.
        pre_branch_ids = [current.id]
        branch_node = source_node
        if len(order) > 1:
            while not any(changes == 0 and target[0] == 1 and target in remaining
                          for target, changes, _ in forward.get(branch_node, [])):
                moves = [(remaining[target], target) for target, changes, _ in forward.get(branch_node, [])
                         if changes == 1 and target in remaining and target[0] == 0
                         and remaining[target][0] == remaining[branch_node][0] - 1
                         and target[1] not in pre_branch_ids]
                if not moves:
                    break
                _, branch_node = min(moves)
                pre_branch_ids.append(branch_node[1])
        intent = dict(source="public_mission_goal_and_directed_crossable_same_direction_map",
            source_lane_id=current.id, goal_lane_id=goal_lane.id,
            remaining_lane_changes=int(source_changes),
            candidate_remaining_lane_changes=candidate_changes,
            next_lane_id=next_step[2] if next_step else None,
            next_direction=next_step[1] if next_step else None,
            lane_continuations=continuation_ids,
            branch_chain_ends=branch_chain_ends,
            pre_branch_lane_ids=pre_branch_ids,
            pre_branch_remaining_lane_changes=len(pre_branch_ids) - 1,
            current_roadblock_remaining_lane_changes={key: value[0] for (index, key), value in remaining.items()
                                                     if index == 0},
            ordered_roadblock_ids=list(order),
            continuation_policy="native_successors_only;ordered_occurrences;no_lateral_path_jumps",
            definition="one_adjacent_lane_at_a_time;current_traffic_and_MPC_constraints_still_apply")
        # Use only directed longitudinal edges in the source reference. Legal
        # lateral graph edges above describe intent, never jump the path across lanes.
        ids = continuation_ids[current.id]
        route = _clean(np.vstack([lanes[key].center for key in ids]))
        route, source_chart, prefix = self._reference_prefix(ego, current, route, lanes, groups)
        self._failure_context["navigation"]["reference_prefix"] = deepcopy(prefix)
        # The first native lane is the current navigation occurrence.  Do not
        # let a spatially close later lap minimize the projection residual.
        arc, residual, _ = project(source_chart, ego.position)
        # A nearby parallel lane is legitimate navigation for a required lane
        # change. A distant return branch is never accepted as valid progress.
        if residual > max(12., 3 * current.width):
            raise ValueError("Navigation projection invalid: Euclidean residual %.3fm" % residual)
        return route, ids, groups, dict(route_s=arc, projection_residual_m=residual,
            valid=True, route_cursor=self.route_cursor, public_roadblock_ids=self.public_order,
            initial_route_join=self._initial_join,
            selected_navigation_lane_ids=ids, source="directed_public_route_and_mission_goal",
            goal_world=[float(self.goal.x), float(self.goal.y), float(self.goal.heading)],
            connector_bridge=deepcopy(self._route_bridge),
            reference_prefix=prefix,
            goal_lane_id=goal_lane.id, goal_route_index=binding["route_index"],
            goal_roadblock_id=binding["roadblock_id"], goal_association=dict(binding),
            adjacent_navigation_intent=intent)

    @staticmethod
    def _adjacent_valid(source, target, position=None):
        """Native adjacency plus current shared boundary and same-direction evidence."""
        if target.id not in (source.left, source.right):
            return False
        line = LineString(source.center)
        anchor = (line.interpolate(.5, normalized=True) if position is None else
                  line.interpolate(line.project(Point(position))))
        _, _, source_heading = project(source.center, np.asarray(anchor.coords[0]))
        other_line = LineString(target.center)
        other = other_line.interpolate(other_line.project(anchor))
        _, _, target_heading = project(target.center, np.asarray(other.coords[0]))
        if math.cos(target_heading - source_heading) <= 0:
            return False
        middle = Point((np.asarray(anchor.coords[0]) + np.asarray(other.coords[0])) / 2)
        for lane in (source, target):
            nearby = [edge for edge in lane.boundaries if len(edge.get("points", [])) >= 2
                      and LineString(edge["points"]).distance(middle) <= .3]
            if not nearby or not all(edge.get("crossable") is True for edge in nearby):
                return False
        return True

    def _actors(self, observation, time_s, lanes):
        kinds = {"vehicle": "vehicle", "bicycle": "bicycle", "pedestrian": "pedestrian",
                 "traffic_cone": "static_obstacle", "czone_sign": "static_obstacle",
                 "barrier": "static_obstacle"}
        values = getattr(observation.tracked_objects, "tracked_objects", observation.tracked_objects)
        actors, ignored = [], {}
        for item in values:
            name = str(getattr(item.tracked_object_type, "fullname", item.tracked_object_type.name)).lower()
            if name not in kinds:
                ignored[name] = ignored.get(name, 0) + 1
                continue
            identity = str(item.track_token)
            center, box = item.center, item.box
            velocity = _xy(item.velocity) if hasattr(item, "velocity") else np.zeros(2)
            state = dict(time=time_s, position=_xy(center).tolist(), velocity=velocity.tolist(),
                         heading=float(center.heading), observed=True)
            previous = self._history.get(identity, [])
            dt = time_s - previous[-1]["time"] if previous else None
            acceleration = (velocity - previous[-1]["velocity"]) / dt if dt is not None and dt > 0 else np.zeros(2)
            history = [row for row in previous if row["time"] >= time_s - 2.]
            if not history or history[-1]["time"] < time_s:
                history.append(state)
            self._history[identity] = history
            actor = Actor(identity, kinds[name], _xy(center), velocity, acceleration, float(center.heading),
                          float(box.length), float(box.width), history=history,
                          radius=float(box.width) / 2 if kinds[name] == "pedestrian" else None)
            actor.lane_id = self._associate(actor, lanes)[0]
            actors.append(actor)
        current_ids = {actor.id for actor in actors}
        self._history = {key: rows for key, rows in self._history.items() if key in current_ids}
        return actors, ignored

    def _seed_observed_history(self, history, timestamp_us):
        """Bootstrap only past entries already supplied in the live history buffer."""
        ego_states = list(getattr(history, "ego_states", []) or [])
        observations = list(getattr(history, "observations", []) or [])
        if len(ego_states) != len(observations):
            raise ValueError("Live ego/object histories have different lengths")
        previous_us = None
        ego_rows = []
        for state, observation in zip(ego_states, observations):
            when = int(state.time_point.time_us)
            if previous_us is not None and when <= previous_us:
                raise ValueError("Live history timestamps must increase")
            previous_us = when
            if when > timestamp_us:
                raise ValueError("Future observation was included in the planner history")
            time_s = (when - self.t0_us) / 1e6
            historical_ego = ego_actor(state, time_s)
            ego_rows.append(dict(time=time_s, position=historical_ego.position.tolist(),
                velocity=historical_ego.velocity.tolist(), heading=historical_ego.heading, observed=True))
            if when == timestamp_us:
                continue
            values = getattr(observation.tracked_objects, "tracked_objects", observation.tracked_objects)
            for item in values:
                if not hasattr(item, "velocity"):
                    continue
                identity = str(item.track_token)
                known = self._history.get(identity, [])
                if known and known[-1]["time"] >= time_s:
                    continue
                row = dict(time=time_s, position=_xy(item.center).tolist(),
                           velocity=_xy(item.velocity).tolist(), heading=float(item.center.heading), observed=True)
                self._history.setdefault(identity, []).append(row)
        return ego_rows

    def _rules(self, data, lanes, route, ids, ego, crosswalks, timestamp_us, navigation_anchor_s):
        signals, stops = [], []
        _, navigation_offset, _ = project(lanes[ids[0]].center, ego.position)
        ego_s = float(navigation_anchor_s)
        current_lane = lanes[ego.lane_id]
        current_group = str(self.objects[current_lane.id].get_roadblock_id())
        next_group = next((str(self.objects[key].get_roadblock_id()) for key in ids
                           if str(self.objects[key].get_roadblock_id()) != current_group), None)
        for signal in data or []:
            key = str(signal.lane_connector_id)
            status = str(signal.status.name).lower()
            row = dict(id=key, state=status, is_red=status == "red", lane_ids=[key],
                       observed_at_us=int(timestamp_us), stop_s=None)
            obj = self.objects.get(key)
            current_approach = (obj is not None and key in current_lane.successors and
                                str(obj.get_roadblock_id()) == next_group)
            # Same controlled lane, current public route, and real Euclidean
            # residual are all required; an unrelated crossing light cannot stop ego.
            if obj is not None and key in lanes and (key in ids or current_approach or key == current_lane.id):
                native = list(getattr(obj, "stop_lines", []) or [])
                point = (min((line.polygon.centroid for line in native),
                             key=lambda p: p.distance(LineString(route))) if native else Point(lanes[key].center[0]))
                arc, residual, _ = project(route, np.asarray(point.coords[0]))
                row.update(stop_s=arc, projection_residual_m=residual,
                           relation="current_approach" if current_approach else "navigation_lane",
                           stop_source="nuplan_map_stop_line" if native else "controlled_lane_connector_entry")
                # When a public goal calls for a lane change, the actual source
                # lane's red light still applies until ego has changed lanes.
                # Only its directed successor in the SAME public next roadblock
                # group is considered; crossing/different-turn lights are not.
                allowed_residual = lanes[key].width + (navigation_offset if current_approach else 0.)
                if status == "red" and residual <= allowed_residual and arc >= ego_s - ego.length / 2:
                    stops.append(arc)
            signals.append(row)
        limit = lanes[ego.lane_id].speed_limit
        desired = min(self.desired_speed, limit)
        stop_s = min(stops) if stops else None
        return dict(desired_speed=desired, speed_limit=limit, traffic_lights=signals,
                    must_wait=stop_s is not None, stop_s=stop_s,
                    wait_reason="red_light" if stop_s is not None else None,
                    crosswalks=crosswalks, road_priority_available=False,
                    map_available=dict(crosswalk=True, traffic_light=True, stop_line=True))

    def snapshot(self, current_input):
        state, observation = current_input.history.current_state
        timestamp_us = int(state.time_point.time_us)
        if self.t0_us is None:
            self.t0_us = timestamp_us
        if timestamp_us != int(current_input.iteration.time_point.time_us):
            raise ValueError("Current ego and simulation iteration timestamps differ")
        if self.previous_time_us is not None and timestamp_us <= self.previous_time_us:
            raise ValueError("Simulation source timestamps must strictly increase")
        time_s = (timestamp_us - self.t0_us) / 1e6
        self._failure_context = dict(time=time_s, source_timestamp_us=timestamp_us)
        ego = ego_actor(state, time_s)
        ego.history = self._seed_observed_history(current_input.history, timestamp_us) or ego.history
        lanes, road, crosswalks = self._map(ego)
        ego.lane_id, association = self._associate(ego, lanes, strict=True)
        try:
            if self._join_initial_route(ego, lanes):
                lanes, road, crosswalks = self._map(ego)
            route, ids, groups, nav = self._navigation(ego, lanes)
        except RouteConnectivityError as error:
            if self.previous_time_us is not None or self._local_prefix is not None:
                raise
            self._reachable_prefix(ego, lanes, self._route_gap or error)
            route, ids, groups, nav = self._navigation(ego, lanes)
        nav.update(supplied_roadblock_ids=list(self._supplied_order),
                   global_route_connected=self._local_prefix is None,
                   public_route_gap=self._route_gap, local_prefix=self._local_prefix)
        if self._local_prefix is not None:
            nav.update(source='reachable_native_prefix', goal_lane_id=None,
                       goal_route_index=None, goal_roadblock_id=None, goal_association=None)
            nav['adjacent_navigation_intent'].update(source='reachable_native_prefix', goal_lane_id=None)
        actors, ignored = self._actors(observation, time_s, lanes)
        rules = self._rules(current_input.traffic_light_data, lanes, route, ids, ego, crosswalks,
                            timestamp_us, nav["route_s"])
        self.previous_time_us = timestamp_us
        self.previous_lane_id = self.previous_physical_lane_id = ego.lane_id
        self._navigation_observation = dict(time=time_s, position=ego.position.tolist(),
                                            velocity=ego.velocity.tolist())
        observed_acc = float(state.dynamic_car_state.rear_axle_acceleration_2d.x)
        diagnostics = dict(route_s=nav["route_s"], reference_anchor_s=nav["route_s"],
            nuplan_connector_lane_ids=[key for key, group in groups.items() if group in self._connector_blocks],
            route_association=nav, current_lane_association=association,
            navigation_lane_groups=groups, nuplan_navigation=nav["adjacent_navigation_intent"],
            lane_map_complete=True, reference_revision=0, has_occlusion=False,
            observation_policy="nuplan_current_detections_tracks_and_history",
            ignored_object_types=ignored, source_timestamp_us=timestamp_us,
            official_mission_goal=nav["goal_world"], mission_goal_lane_id=nav["goal_lane_id"],
            previous_control=[observed_acc, float(state.tire_steering_angle)],
            bev_label_options=self.config.get("bev", {}).get("labels", {}),
            planning_objects_config=self.config.get("planning_objects", {}))
        return SceneSnapshot(f"{self.scenario_id}:{timestamp_us}", time_s, ego, actors,
            list(lanes.values()), route, ids, road, "nuplan", rules=rules, diagnostics=diagnostics)


def trajectory_rows(plan, current_state, step_s, *, source_scene=None):
    """Convert centre states into exact-time rear-axle trajectory quantities.

    Row zero remains the actual observed nuPlan EgoState at the caller.  This
    helper emits rows one onward, using the planning bicycle's centre slip relation.
    """
    states, controls = np.asarray(plan.states, float), np.asarray(plan.controls, float)
    if (not plan.valid or states.ndim != 2 or states.shape[1] != 4 or
            controls.shape != (len(states) - 1, 2) or len(states) < 2 or
            not np.isfinite(states).all() or not np.isfinite(controls).all()):
        raise ValueError("No finite executable planned trajectory for the official controller")
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("Trajectory step must be positive")
    source = ego_actor(current_state, float(plan.time))
    if (np.linalg.norm(states[0, :2] - source.position) > 1e-3 or
            abs(_wrap(states[0, 2] - source.heading)) > 1e-3 or
            abs(states[0, 3] - np.linalg.norm(source.velocity)) > 1e-3):
        raise ValueError("planned trajectory is not anchored to the actual current ego state")
    if source_scene is not None and (plan.frame_id != source_scene.frame_id
            or plan.version != source_scene.version
            or not math.isclose(plan.time, source_scene.time, rel_tol=0., abs_tol=1e-8)):
        raise ValueError("planned trajectory belongs to a different source frame")
    vehicle = current_state.car_footprint.vehicle_parameters
    rear, wheelbase = float(vehicle.rear_axle_to_center), float(vehicle.wheel_base)
    # State k+1 is the endpoint of control segment k.  Binding its steering
    # to segment k+1 would shift the controller intention one time step early.
    delta = np.r_[float(current_state.tire_steering_angle), controls[:, 1]]
    beta = np.arctan(rear / wheelbase * np.tan(delta))
    rear_speed = states[:, 3] * np.cos(beta)
    omega = rear_speed * np.tan(delta) / wheelbase
    rear_speed[0] = float(current_state.dynamic_car_state.rear_axle_velocity_2d.x)
    omega[0] = float(current_state.dynamic_car_state.angular_velocity)
    rear_acceleration = np.diff(rear_speed) / step_s
    angular_acceleration = np.diff(omega) / step_s
    source_us = int(current_state.time_point.time_us)
    rows = []
    for index, value in enumerate(states[1:], start=1):
        x, y, heading, _ = value
        timestamp_us = source_us + int(round(index * step_s * 1e6))
        rows.append(dict(time_us=timestamp_us,
            rear_axle_pose=[x - rear * math.cos(heading), y - rear * math.sin(heading), heading],
            rear_axle_velocity=[float(rear_speed[index]), 0.],
            rear_axle_acceleration=[float(rear_acceleration[index - 1]), 0.],
            tire_steering_angle=float(delta[index]), angular_velocity=float(omega[index]),
            angular_acceleration=float(angular_acceleration[index - 1]),
            tire_steering_rate=float((delta[index] - delta[index - 1]) / step_s)))
    if any(b["time_us"] <= a["time_us"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Trajectory timestamps must strictly increase")
    return rows
