"""Causal nuPlan/interPlan observations -> world-coordinate planning snapshots.

Only PlannerInitialization and PlannerInput are consumed.  This module does not
receive a scenario object, original sensor blobs, scorer caches or future tracks.
It intentionally uses NumPy/Shapely APIs available in the official SDK runtime.
"""
from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from nine_grid.contracts import Actor, Lane, SceneSnapshot
from . import INPUT_CONDITION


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


class InterplanInputAdapter:
    """Persistent directed-map adapter; observations always come from simulation."""

    def __init__(self, initialization, config, scenario_id="interplan", map_radius_m=160.):
        self.map_api = initialization.map_api
        self.public_order = []
        for key in map(str, initialization.route_roadblock_ids):
            if not self.public_order or key != self.public_order[-1]:
                self.public_order.append(key)
        if not self.public_order:
            raise ValueError("interPlan planner requires the public roadblock route")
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
        self.route_cursor = 0
        self._goal_binding = None
        self.objects = {}
        self._lane_cache = {}
        self._route_blocks = {}
        self._history = {}

    def _block(self, key):
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        if str(key) not in self._route_blocks:
            obj = self.map_api.get_map_object(str(key), Layer.ROADBLOCK)
            if obj is None:
                obj = self.map_api.get_map_object(str(key), Layer.ROADBLOCK_CONNECTOR)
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
                raise ValueError("Public roadblock order has no directed connection: %s -> %s" % (source, target))
            result.extend(found[1:])
        return result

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
            boundaries.append(dict(id=key + ":" + side, kind="virtual_lane_boundary",
                points=np.asarray(getattr(obj, side + "_boundary").linestring.coords, float).tolist(),
                crossable=neighbor is not None, marking="unknown",
                permission_source="nuplan_directed_lane_adjacency_assumption_no_paint_labels",
                geometry_source="nuplan_vector_lane_boundary_not_painted_line"))
        lane = Lane(key, center, np.asarray(polygon.exterior.coords, float), width, speed,
                    successors=[str(edge.id) for edge in obj.outgoing_edges],
                    left=neighbors(left), right=neighbors(right), boundaries=boundaries)
        self._lane_cache[key] = lane
        self.objects[key] = obj
        return lane

    def _map(self, ego):
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
        layers = [Layer.LANE, Layer.LANE_CONNECTOR, Layer.CROSSWALK,
                  Layer.ROADBLOCK, Layer.INTERSECTION, Layer.CARPARK_AREA]
        nearby = self.map_api.get_proximal_map_objects(Point2D(*ego.position), self.map_radius, layers)
        fallback = self.desired_speed
        lane_objects = {str(obj.id): obj for layer in (Layer.LANE, Layer.LANE_CONNECTOR)
                        for obj in nearby[layer]}
        if not self._route_blocks:
            self.public_order = self._link_blocks()
        # Public route geometry is known beforehand; keep it instead of losing
        # the goal or required turn at the edge of a moving spatial query.
        for block_id in self.public_order:
            for obj in self._block(block_id).interior_edges:
                lane_objects[str(obj.id)] = obj
        lanes = {key: self._lane(obj, fallback) for key, obj in lane_objects.items()}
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
        return lanes, road, crosswalks

    def _associate(self, actor, lanes, *, strict=False):
        candidates = []
        for key, lane in lanes.items():
            arc, residual, heading = project(lane.center, actor.position)
            difference = abs(_wrap(heading - actor.heading))
            if difference > math.pi / 2:
                continue
            polygon = Polygon(lane.polygon)
            covers = polygon.buffer(.05).covers(Point(actor.position))
            if not covers and residual > lane.width / 2 + (2. if strict else .5):
                continue
            preferred = key == self.previous_lane_id or (self.previous_lane_id in lanes and
                key in lanes[self.previous_lane_id].successors)
            candidates.append(((not covers, residual + difference, not preferred, key), key, residual, arc))
        if not candidates:
            if strict:
                raise ValueError("Current ego cannot be associated with nearby directed map geometry")
            return None, None
        _, key, residual, arc = min(candidates)
        return key, dict(projection_residual_m=residual, lane_s_m=arc,
                         valid=True, source="actual_current_pose_native_map")

    def _bind_mission_goal(self, lanes, groups):
        """Associate the supplied goal with its actual ordered public route.

        interPlan can keep the original full-log roadblock list while supplying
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
            raise ValueError("Mission goal cannot be associated with its directed public roadblock")
        goal_block = groups[goal_lane.id]
        occurrences = [i for i, key in enumerate(self.public_order) if key == goal_block]
        # Keep explicitly ordered loops. A repeated goal block is not a reason
        # to skip the intervening route or rebind to a different lap each frame.
        self._goal_binding = dict(lane_id=goal_lane.id, roadblock_id=goal_block,
            route_index=occurrences[-1], matching_route_indices=occurrences,
            polygon_distance_m=rank[1], baseline_residual_m=rank[2], heading_error_rad=rank[3],
            policy="original_goal_geometry_direction_and_last_ordered_roadblock_occurrence")
        return self._goal_binding

    def _goal_exit_boundary(self, ego, lanes, goal_lane, groups, binding):
        """Handle the one observed step before the official goal-stop check.

        Official interPlan asks for a trajectory before propagate() checks the
        current state against its goal. This is a bounded directed transition,
        not permission to resume a route suffix or claim official completion.
        """
        current = lanes[ego.lane_id]
        distance = float(np.linalg.norm(ego.position - [self.goal.x, self.goal.y]))
        limit = max(ego.length, .2 * float(np.linalg.norm(ego.velocity)) + ego.length / 2)
        if (self.route_cursor != binding["route_index"] or self.previous_lane_id != goal_lane.id
                or current.id not in goal_lane.successors
                or groups[current.id] == binding["roadblock_id"]
                or np.linalg.norm(goal_lane.center[-1] - current.center[0]) > 2.
                or distance > limit):
            return None
        route = current.center.copy()
        arc, residual, _ = project(route, ego.position)
        if arc > limit:
            return None
        return route, [current.id], groups, dict(route_s=arc, projection_residual_m=residual,
            valid=True, route_cursor=self.route_cursor, public_roadblock_ids=self.public_order,
            selected_navigation_lane_ids=[current.id], source="observed_directed_goal_exit_boundary",
            goal_world=[float(self.goal.x), float(self.goal.y), float(self.goal.heading)],
            goal_lane_id=goal_lane.id, goal_route_index=binding["route_index"],
            goal_roadblock_id=binding["roadblock_id"], goal_association=dict(binding),
            goal_exit_pending_official_check=True,
            adjacent_navigation_intent=dict(source="public_mission_goal_boundary",
                source_lane_id=current.id, goal_lane_id=goal_lane.id, remaining_lane_changes=0,
                candidate_remaining_lane_changes={}, next_lane_id=None, next_direction=None))

    def _navigation(self, ego, lanes):
        current = lanes[ego.lane_id]
        block = str(self.objects[current.id].get_roadblock_id())
        groups = {key: str(self.objects[key].get_roadblock_id()) for key in lanes}
        binding = self._bind_mission_goal(lanes, groups)
        goal_lane = lanes[binding["lane_id"]]
        exit_boundary = self._goal_exit_boundary(ego, lanes, goal_lane, groups, binding)
        if exit_boundary is not None:
            return exit_boundary
        end = binding["route_index"] + 1
        indices = [i for i in range(self.route_cursor, end) if self.public_order[i] == block]
        if not indices:
            # Only a real immediate predecessor may join the retained route.
            # A discarded suffix or an earlier lap must not become a new route.
            if block in self.public_order:
                raise ValueError("Ego left the retained ordered route to the original mission goal")
            target = self.public_order[self.route_cursor]
            if target not in {str(item.id) for item in self._block(block).outgoing_edges}:
                raise ValueError("Ego left the ordered public route; no arbitrary global route projection")
            order = [block] + self.public_order[self.route_cursor:end]
        else:
            self.route_cursor = min(indices)
            order = self.public_order[self.route_cursor:end]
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
            raise ValueError("Public route has no connected native lane path, including legal adjacent steps, to mission goal")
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
        intent = dict(source="public_mission_goal_and_directed_crossable_same_direction_map",
            source_lane_id=current.id, goal_lane_id=goal_lane.id,
            remaining_lane_changes=int(source_changes),
            candidate_remaining_lane_changes=candidate_changes,
            next_lane_id=next_step[2] if next_step else None,
            next_direction=next_step[1] if next_step else None,
            definition="one_adjacent_lane_at_a_time;current_traffic_and_MPC_constraints_still_apply")
        # Use only directed longitudinal edges in the source reference. Legal
        # lateral graph edges above describe intent, never jump the path across lanes.
        ids, node, visited = [current.id], source_node, {source_node}
        while len(ids) < 128:
            options = [(remaining[target], distance, target) for target, changes, distance in forward.get(node, [])
                       if changes == 0 and target in remaining and target not in visited]
            if not options:
                break
            _, _, node = min(options)
            visited.add(node)
            ids.append(node[1])
        route = _clean(np.vstack([lanes[key].center for key in ids]))
        # The first native lane is the current navigation occurrence.  Do not
        # let a spatially close later lap minimize the projection residual.
        arc, residual, _ = project(lanes[ids[0]].center, ego.position)
        # A nearby parallel lane is legitimate navigation for a required lane
        # change. A distant return branch is never accepted as valid progress.
        if residual > max(12., 3 * current.width):
            raise ValueError("Navigation projection invalid: Euclidean residual %.3fm" % residual)
        return route, ids, groups, dict(route_s=arc, projection_residual_m=residual,
            valid=True, route_cursor=self.route_cursor, public_roadblock_ids=self.public_order,
            selected_navigation_lane_ids=ids, source="directed_public_route_and_mission_goal",
            goal_world=[float(self.goal.x), float(self.goal.y), float(self.goal.heading)],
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
                 "traffic_cone": "static_obstacle", "czone_sign": "static_obstacle"}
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
                row = dict(time=time_s, position=_xy(item.center).tolist(),
                           velocity=_xy(item.velocity).tolist(), heading=float(item.center.heading), observed=True)
                known = self._history.setdefault(identity, [])
                if not known or known[-1]["time"] < time_s:
                    known.append(row)
        return ego_rows

    def _rules(self, data, lanes, route, ids, ego, crosswalks, timestamp_us):
        signals, stops = [], []
        ego_s, navigation_offset, _ = project(lanes[ids[0]].center, ego.position)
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
        if timestamp_us != int(current_input.iteration.time_point.time_us):
            raise ValueError("Current ego and simulation iteration timestamps differ")
        if self.previous_time_us is not None and timestamp_us <= self.previous_time_us:
            raise ValueError("Simulation source timestamps must strictly increase")
        if self.t0_us is None:
            self.t0_us = timestamp_us
        time_s = (timestamp_us - self.t0_us) / 1e6
        ego = ego_actor(state, time_s)
        ego_history = self._seed_observed_history(current_input.history, timestamp_us)
        if ego_history:
            ego.history = ego_history
        lanes, road, crosswalks = self._map(ego)
        ego.lane_id, association = self._associate(ego, lanes, strict=True)
        route, ids, groups, navigation = self._navigation(ego, lanes)
        actors, ignored = self._actors(observation, time_s, lanes)
        rules = self._rules(current_input.traffic_light_data, lanes, route, ids, ego, crosswalks, timestamp_us)
        if navigation.get("goal_exit_pending_official_check"):
            rules["desired_speed"] = 0.
        self.previous_time_us = timestamp_us
        self.previous_lane_id = ego.lane_id
        acceleration = float(np.dot(ego.acceleration, [math.cos(ego.heading), math.sin(ego.heading)]))
        diagnostics = dict(route_s=navigation["route_s"], reference_anchor_s=navigation["route_s"],
            route_association=navigation, current_lane_association=association,
            stable_navigation_lane_id=ego.lane_id, navigation_lane_groups=groups,
            lane_map_complete=True, lane_map_complete_scope="proximal_map_plus_public_route",
            reference_revision=0, has_occlusion=False, observation_policy=INPUT_CONDITION,
            visibility_source="range_filtered_current_simulated_truth_no_occlusion",
            ignored_object_types=ignored, source_timestamp_us=timestamp_us,
            coordinate_contract="world_XY;ego_geometric_center;SDK_rear_velocity_body_to_world",
            official_mission_goal=navigation["goal_world"], mission_goal_lane_id=navigation["goal_lane_id"],
            interplan_navigation=navigation["adjacent_navigation_intent"],
            previous_control=[acceleration, float(state.tire_steering_angle)],
            bev_label_options=self.config.get("bev", {}).get("labels", {}),
            planning_objects_config=self.config.get("planning_objects", {}),
            camera_input_policy="no_logged_RGB_in_closed_loop",
            oncoming_corridor_support="no_direction_or_permission_fabrication")
        return SceneSnapshot("%s:%d" % (self.scenario_id, timestamp_us), time_s, ego, actors,
            list(lanes.values()), route, ids, road, "interplan", rules=rules,
            assets={"camera_images": []}, diagnostics=diagnostics)


def trajectory_rows(plan, current_state, step_s):
    """Convert centre states into exact-time rear-axle trajectory quantities.

    Row zero remains the actual observed nuPlan EgoState at the caller.  This
    helper emits rows one onward, using the MPC bicycle's centre slip relation.
    """
    states, controls = np.asarray(plan.states, float), np.asarray(plan.controls, float)
    if (not plan.valid or states.ndim != 2 or states.shape[1] != 4 or
            controls.shape != (len(states) - 1, 2) or len(states) < 2 or
            not np.isfinite(states).all() or not np.isfinite(controls).all()):
        raise ValueError("No finite executable MPC trajectory for the official controller")
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("Trajectory step must be positive")
    source = ego_actor(current_state, float(plan.time))
    if (np.linalg.norm(states[0, :2] - source.position) > 1e-3 or
            abs(_wrap(states[0, 2] - source.heading)) > 1e-3 or
            abs(states[0, 3] - np.linalg.norm(source.velocity)) > 1e-3):
        raise ValueError("MPC trajectory is not anchored to the actual current ego state")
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
