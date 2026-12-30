"""Frozen public-current CARLA observations for the official evaluator.

This collector never ticks, spawns, destroys, changes settings or controls.
Actor truth is privileged current simulator state, restricted to the declared
local view; it is not an occlusion-aware perception claim. Official RGB exposes
frame IDs and BGRA arrays, but drops the image timestamp before run_step.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from .contracts import ContractError, VehicleGeometry, finite
from .execution_feedback import CausalFeedback
from .observation import read_vehicle_observation, _snapshot_key, _vec, _rotation
from .actor_grounding import observe_actor_height
from .public_speed_limits import PublicSpeedLimits

SCENE_OBSERVATION_VERSION = "fail2drive-scene-observation-2.0"
CAMERA_IDS = ("front_rgb", "front_left_rgb", "front_right_rgb", "back_rgb", "back_left_rgb", "back_right_rgb")


def _cross2(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _hull2(points):
    values=sorted(set((float(point[0]),float(point[1])) for point in points))
    if len(values)<3: return values
    lower=[];upper=[]
    for sequence,target in ((values,lower),(reversed(values),upper)):
        for point in sequence:
            while len(target)>=2 and _cross2(target[-2],target[-1],point)<=0: target.pop()
            target.append(point)
    return lower[:-1]+upper[:-1]


def _area2(points):
    if len(points)<3: return 0.
    anchor=points[0]
    return abs(sum(_cross2(anchor,a,b) for a,b in zip(points[1:-1],points[2:])))/2


def _clip2(subject,triangle):
    values=list(subject)
    direction=1 if _cross2(*triangle)>=0 else -1
    for a,b in zip(triangle,triangle[1:]+triangle[:1]):
        before=values;values=[]
        if not before: break
        old=before[-1];old_side=direction*_cross2(a,b,old)
        for new in before:
            new_side=direction*_cross2(a,b,new)
            if (old_side>=0)!=(new_side>=0):
                fraction=old_side/(old_side-new_side)
                values.append((old[0]+fraction*(new[0]-old[0]),old[1]+fraction*(new[1]-old[1])))
            if new_side>=0: values.append(new)
            old,old_side=new,new_side
    return values


def driving_strip_index(lanes):
    """Static public geometry grid; only intersecting props trigger fine tests."""
    strips=[];cells={};cell_m=10.
    for lane in lanes:
        count=len(lane["center_world_m"]);polygon=lane["polygon_world_m"]
        if len(polygon)!=2*count:
            raise ContractError("native lane cross-section evidence has inconsistent boundary counts")
        left=polygon[:count];right=list(reversed(polygon[count:]))
        for i in range(count-1):
            quad=[left[i],left[i+1],right[i+1],right[i]]
            xy=[tuple(point[:2]) for point in quad]
            area=_area2(xy)
            if area<=1e-10: continue
            triangles=[(xy[0],xy[1],xy[2]),(xy[0],xy[2],xy[3])]
            if abs(sum(_area2(t) for t in triangles)-area)>1e-7:
                triangles=[(xy[0],xy[1],xy[3]),(xy[1],xy[2],xy[3])]
                if abs(sum(_area2(t) for t in triangles)-area)>1e-7:
                    raise ContractError("native driving strip cannot be triangulated without inventing road area")
            bounds=(min(p[0] for p in quad),min(p[1] for p in quad),max(p[0] for p in quad),max(p[1] for p in quad))
            index=len(strips)
            strips.append({"lane_id":lane["id"],"bounds":bounds,"triangles":triangles,
                           "z_range":(min(p[2] for p in quad),max(p[2] for p in quad))})
            for x in range(math.floor(bounds[0]/cell_m),math.floor(bounds[2]/cell_m)+1):
                for y in range(math.floor(bounds[1]/cell_m),math.floor(bounds[3]/cell_m)+1):
                    cells.setdefault((x,y),[]).append(index)
    return {"strips":strips,"cells":cells,"cell_m":cell_m}


def static_obstacle_evidence(actor, waypoint=None, *, vertices_world_m=None, driving_index=None,
                             vehicle_height_interval_m=None, native_lane_probe=None):
    """Anomalous furniture is decided by present physical Driving intrusion.

    A wall/table name cannot erase a genuine obstruction. Roadside furniture,
    boundary contact, overhead objects and approximate-quad slivers remain out.
    No scenario actor pool, scenario family, hidden identity or future is used.
    """
    if (not actor.type_id.startswith("static.prop.") or vertices_world_m is None or len(vertices_world_m)!=8
            or driving_index is None or vehicle_height_interval_m is None or native_lane_probe is None):
        return None
    points=[[finite(value,"static world vertex") for value in row] for row in vertices_world_m]
    if any(len(point)!=3 for point in points): raise ContractError("static physical box requires eight3D vertices")
    footprint=_hull2(points)
    if _area2(footprint)<=1e-8: return None
    bounds=(min(p[0] for p in footprint),min(p[1] for p in footprint),max(p[0] for p in footprint),max(p[1] for p in footprint))
    step=driving_index["cell_m"];cells=driving_index["cells"]
    low=(math.floor(bounds[0]/step),math.floor(bounds[1]/step));high=(math.floor(bounds[2]/step),math.floor(bounds[3]/step))
    if (high[0]-low[0]+1)*(high[1]-low[1]+1)>len(cells):
        keys=(key for key in cells if low[0]<=key[0]<=high[0] and low[1]<=key[1]<=high[1])
    else: keys=((x,y) for x in range(low[0],high[0]+1) for y in range(low[1],high[1]+1))
    indices={index for key in keys for index in cells.get(key,())}
    zmin,zmax=min(p[2] for p in points),max(p[2] for p in points)
    bottom,top=vehicle_height_interval_m
    overlap={};witnesses=[]
    for index in sorted(indices):
        strip=driving_index["strips"][index];a=strip["bounds"]
        if a[2]<=bounds[0] or a[0]>=bounds[2] or a[3]<=bounds[1] or a[1]>=bounds[3]: continue
        if zmax<=strip["z_range"][0]+bottom or zmin>=strip["z_range"][1]+top: continue
        for triangle in strip["triangles"]:
            intersection=_clip2(footprint,list(triangle));area=_area2(intersection)
            if area<=1e-5: continue
            x=sum(p[0] for p in intersection)/len(intersection);y=sum(p[1] for p in intersection)/len(intersection)
            probe=native_lane_probe(x,y,sum(strip["z_range"])/2,strip["lane_id"])
            if not probe or probe.get("verified") is not True: continue
            road_z=probe["road_height_m"]
            if zmax<=road_z+bottom or zmin>=road_z+top: continue
            identity=probe["lane_id"]
            overlap[identity]=overlap.get(identity,0.)+area
            if len(witnesses)<8: witnesses.append({"world_xy_m":[x,y],**probe})
    if not overlap: return None
    semantic=(actor.type_id+" "+str(actor.attributes.get("mesh_path",""))).lower()
    hints=[token for token in ("wall","fence","guardrail","pole","bench","table","streetlight","traffic_sign") if token in semantic]
    return {"source":"frozen_box_intrudes_public_driving_strip","geometry_profile":"projected_8_corner_footprint",
        "type_id":actor.type_id,"mesh_path":actor.attributes.get("mesh_path"),"background_semantic_hints":hints,
        "footprint_world_xy_m":[list(p) for p in footprint],"vertices_world_m":points,"z_interval_world_m":[zmin,zmax],
        "driving_lane_ids":sorted(overlap),"overlap_area_by_lane_m2":overlap,"native_interior_witnesses":witnesses,
        "candidate_strips_checked":len(indices),"static_strip_index_size":len(driving_index["strips"]),
        "physical_lane_occupation_verified":True,"sensor_occlusion_checked":False}


def local_native_height_surfaces(vertices,driving_index):
    """Existing native cross-sections touching the observed XY footprint."""
    footprint=_hull2(vertices)
    bounds=(min(p[0] for p in footprint),min(p[1] for p in footprint),max(p[0] for p in footprint),max(p[1] for p in footprint))
    cells=driving_index['cells'];step=driving_index['cell_m']
    indices={index for x in range(math.floor(bounds[0]/step),math.floor(bounds[2]/step)+1)
             for y in range(math.floor(bounds[1]/step),math.floor(bounds[3]/step)+1)
             for index in cells.get((x,y),())}
    result={}
    for index in sorted(indices):
        strip=driving_index['strips'][index]
        if not any(_area2(_clip2(footprint,list(triangle)))>1e-5 for triangle in strip['triangles']):continue
        row=result.setdefault(strip['lane_id'],{'lane_id':strip['lane_id'],
            'source':'public_native_driving_cross_sections','z_range_world_m':list(strip['z_range'])})
        row['z_range_world_m']=[min(row['z_range_world_m'][0],strip['z_range'][0]),
                                max(row['z_range_world_m'][1],strip['z_range'][1])]
    return list(result.values())


def lane_identity(waypoint):
    return "|".join(str(int(value)) for value in (waypoint.road_id, waypoint.section_id, waypoint.lane_id))


def _marking_segment(first, last, flag, change_names):
    """Keep native evidence only across a homogeneous physical marking."""
    marks = (first, last)
    changes = [getattr(mark, "lane_change", None) for mark in marks]
    crossable = all(value is not None and int(value) & int(flag) for value in changes)
    kinds = [str(mark.type) for mark in marks]
    if kinds[0] != kinds[1]:
        return crossable, "observed_marking_transition:" + "->".join(kinds), None, None
    colors = [getattr(mark, "color", None) for mark in marks]
    if (colors[0] is None or colors[0] != colors[1] or
            changes[0] is None or changes[0] != changes[1]):
        return crossable, kinds[0], None, None
    return crossable, kinds[0], str(colors[0]).rsplit(".", 1)[-1], change_names.get(int(changes[0]))


def waypoint_float32_tolerance(left,right):
    """Physical-coordinate precision, not a road or safety buffer.

    CARLA waypoint station is double precision while public XYZ uses float32.
    Two tiny native steps may therefore return the same physical coordinate.
    A hard2mm cap prevents a coarse coordinate scale from hiding real holes.
    """
    def ulp(value):
        value=abs(float(value))
        return math.ldexp(1.,math.frexp(value)[1]-24) if value else math.ldexp(1.,-149)
    a,b=left.transform.location,right.transform.location
    return max(1e-7,min(.002,2*math.sqrt(sum(max(ulp(getattr(a,key)),ulp(getattr(b,key)))**2
                                           for key in ("x","y","z")))))


def coincident_native_samples(left,right):
    tolerance=waypoint_float32_tolerance(left,right)
    return (abs(float(left.s)-float(right.s))<=2*tolerance
            and left.transform.location.distance(right.transform.location)<=tolerance)


def native_step_diagnostic(identity,current,target,step,new=None):
    def row(wp):
        return {"lane_id":lane_identity(wp),"s":float(wp.s),"xyz":_vec(wp.transform.location,"native_step")}
    result={"identity":identity,"current":row(current),"target":row(target),"native_step_m":step}
    if new is not None:
        result.update(new=row(new),physical_gap_m=new.transform.location.distance(current.transform.location),
                      float32_coordinate_tolerance_m=waypoint_float32_tolerance(current,new))
    return json.dumps(result,ensure_ascii=False,allow_nan=False)


def freeze_route(route, map_obj, sdk):
    """Copy every official dense point; never retain mutable SDK transforms."""
    points, lane_ids, options = [], [], []
    for transform, option in route:
        points.append(_vec(transform.location, "official_route"))
        wp = map_obj.get_waypoint(transform.location, project_to_road=True, lane_type=sdk.LaneType.Driving)
        lane_ids.append(lane_identity(wp) if wp else None)
        options.append(getattr(option, "name", str(option)))
    if len(points) < 2 or any(value is None for value in lane_ids):
        raise ContractError("official dense route needs at least two mapped driving points")
    return {"points_world_m": points, "lane_ids": lane_ids, "road_options": options,
            "official_goal_world_m": list(points[-1]), "official_goal_index": len(points)-1}


class SdkSceneCollector:
    def __init__(self, world, sdk, actor_id, *, route, geometry, episode_id,
                 client_version, server_version, output_dir, video=True, desired_speed_mps=None,
                 forward_velocity_projection=False, planar_stop_acquisition=False):
        if not isinstance(geometry, VehicleGeometry):
            raise ContractError("collector requires measured vehicle geometry")
        if type(forward_velocity_projection) is not bool:
            raise ContractError("forward velocity projection must be explicitly boolean")
        if type(planar_stop_acquisition) is not bool or (planar_stop_acquisition and not forward_velocity_projection):
            raise ContractError('planar stop acquisition requires explicit forward-only collection')
        self.world, self.sdk, self.actor_id = world, sdk, actor_id
        self.epoch, self.road = world.id, world.get_map()
        self.public_speed_limits=PublicSpeedLimits.from_carla_map(self.road)
        self.route = freeze_route(route, self.road, sdk)
        self.geometry, self.episode_id = geometry, episode_id
        self.desired_speed_mps = None if desired_speed_mps is None else finite(desired_speed_mps,"desired_speed_mps")
        if self.desired_speed_mps is not None and self.desired_speed_mps<=0:
            raise ContractError("configured desired speed must be positive")
        self.wheel_locations = {name:getattr(sdk.VehicleWheelLocation,enum) for name,enum in
            (("front_left","FL_Wheel"),("front_right","FR_Wheel"),("rear_left","BL_Wheel"),("rear_right","BR_Wheel"))}
        self.versions = dict(client_version=client_version, server_version=server_version)
        self.output = Path(output_dir).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        estimator = (CausalFeedback(20,forward_only=True,planar_stop_acquisition=True)
            if planar_stop_acquisition else (CausalFeedback(20, forward_only=True) if forward_velocity_projection
                                             else CausalFeedback(20)))
        self.estimator, self.origin, self.last_observation, self.last_feedback = estimator, None, None, None
        self.lanes = self._route_lanes(route)
        self._rule_geometry_cache = {}
        self._rule_scope_lane_ids = {lane["id"] for lane in self.lanes}
        cache_started = time.perf_counter()
        self._refresh_rule_geometry(list(self.world.get_actors()))
        self._rule_geometry_setup_s = time.perf_counter()-cache_started
        self.video_enabled, self.encoder, self.video_frames = bool(video), None, 0
        self._video_size = None

    def _driving(self, wp):
        return wp is not None and wp.lane_type == self.sdk.LaneType.Driving

    def _route_lanes(self, route):
        samples, first = [], None
        def include(wp):
            if not self._driving(wp):
                return
            samples.append(wp)
            for other in (wp.get_left_lane(), wp.get_right_lane()):
                if self._driving(other):
                    samples.append(other)
        for transform, _ in route:
            wp = self.road.get_waypoint(transform.location, project_to_road=True, lane_type=self.sdk.LaneType.Driving)
            if self._driving(wp):
                if first is None:
                    first = wp
                include(wp)
        # Numerical Frenet/APF charts need a real interval behind the official
        # start: the measured body center can be millimetres behind the route's
        # actor-reference first point. Preserve the official route verbatim.
        prefix = [list(self.route["points_world_m"][0])]
        prefix_ids = [self.route["lane_ids"][0]]
        prefix_length, current, prefix_reason = 0., first, "requested_coverage_reached"
        for _ in range(200):
            remaining = 20.-prefix_length
            if remaining<=1e-5 or current is None:
                break
            step = min(1.,remaining)
            predecessors = []
            while step>=.001:
                predecessors = [wp for wp in current.previous(step) if self._driving(wp)]
                if len(predecessors)==1:
                    break
                step/=2
            if step<.001 or len(predecessors)!=1:
                prefix_reason = "no_unique_public_driving_predecessor"
                break
            previous = predecessors[0]
            point = _vec(previous.transform.location,"planning_prefix")
            gap = math.dist(point[:2],prefix[-1][:2])
            if gap>remaining+1e-6:
                prefix_reason = "physical_arc_bound_reached"
                break
            if gap<=1e-7:
                if not coincident_native_samples(current,previous):
                    raise ContractError("planning prefix has an unexplained zero physical step")
                prefix_reason = "public_float32_coordinate_resolution_reached"
                break
            prefix_length+=gap
            prefix.append(point)
            prefix_ids.append(lane_identity(previous))
            include(previous)
            current=previous
        else:
            prefix_reason = "bounded_native_prefix_collection_limit"
        self.route.update(planning_prefix_world_m=list(reversed(prefix)),
            planning_prefix_lane_ids=list(reversed(prefix_ids)),planning_prefix_coverage_m=prefix_length,
            planning_prefix_termination=prefix_reason)
        # A route begins at the hero reference point, not behind its body.
        # Public road geometry must include the rear body and rear observation
        # range without extending/replacing the official navigation route.
        # At a predecessor junction all public branches are road geometry;
        # collecting them is not choosing a new navigation branch.
        frontier, seen, rear_count = [(first,0.)] if first else [], set(), 0
        while frontier:
            current, distance = frontier.pop()
            identity = (lane_identity(current),round(float(current.s),4))
            if identity in seen:
                continue
            seen.add(identity)
            if len(seen)>4096:
                raise ContractError("public rear road topology exceeded the explicit geometry collection bound")
            include(current)
            rear_count += 1
            remaining = 40.-distance
            if remaining<=1e-6:
                continue
            step = min(1.,remaining)
            for previous in current.previous(step):
                if not self._driving(previous):
                    continue
                gap = previous.transform.location.distance(current.transform.location)
                if not 1e-5 < gap <= step*1.5+.1:
                    raise ContractError("native predecessor geometry has an invalid physical step")
                frontier.append((previous,distance+step))
        self.map_coverage = {"source":"public_native_waypoint_topology",
            "official_start_rear_requested_m":40.,"rear_native_samples":rear_count,
            "official_route_modified":False,"rear_navigation_extension":False,
            "numerical_prefix_coverage_m":prefix_length,"numerical_prefix_termination":prefix_reason}
        # Only a unique public continuation supplies the numerical planning
        # tail. It does not move the official goal or declare route completion.
        last = self.road.get_waypoint(self.sdk.Location(*self.route["official_goal_world_m"]),
                                     project_to_road=True, lane_type=self.sdk.LaneType.Driving)
        tail, tail_ids, length = [list(self.route["official_goal_world_m"])], [self.route["lane_ids"][-1]], 0.
        for _ in range(15):
            successors = list(last.next(2.)) if last else []
            if len(successors) != 1 or not self._driving(successors[0]):
                break
            new = successors[0]
            distance = new.transform.location.distance(last.transform.location)
            if not .1 <= distance <= 5.:
                break
            length += distance
            last = new
            tail.append(_vec(last.transform.location, "planning_tail"))
            tail_ids.append(lane_identity(last))
            include(last)
        self.route.update(planning_tail_world_m=tail, planning_tail_lane_ids=tail_ids,
                          planning_tail_coverage_m=length)
        return self._lane_bank(samples)

    def _native_order(self, waypoints):
        """Order and connect one true OpenDRIVE lane, never collection order.

        Appending a backward expansion to a forward route folds a polygon.
        Road station orders the samples; native next() then proves/fills each
        connection. Disjoint pieces cannot acquire a straight bridge merely
        because they share a road/section/lane label.
        """
        unique = {}
        for wp in waypoints:
            station = finite(wp.s,"public_lane_station")
            old = unique.get(round(station,5))
            if old is not None:
                if old.transform.location.distance(wp.transform.location)>.1:
                    raise ContractError("one native lane station has conflicting physical positions")
                continue
            unique[round(station,5)] = wp
        values = []
        for wp in sorted(unique.values(),key=lambda wp:float(wp.s)):
            if values and coincident_native_samples(values[-1],wp):
                continue
            values.append(wp)
        if len(values)<2:
            return values
        first, second = values[:2]
        forward = first.transform.get_forward_vector()
        delta = second.transform.location-first.transform.location
        if delta.dot(forward)<0:
            values.reverse()
        identity, ordered = lane_identity(values[0]), [values[0]]
        for target in values[1:]:
            current = ordered[-1]
            if coincident_native_samples(current,target):
                continue
            remaining = abs(float(target.s)-float(current.s))
            if remaining<1e-5:
                continue
            steps = 0
            while remaining>1e-4:
                if coincident_native_samples(current,target):
                    break
                step = min(1.,remaining)
                candidates = [wp for wp in current.next(step)
                              if self._driving(wp) and lane_identity(wp)==identity
                              and abs(float(target.s)-float(wp.s))<remaining-1e-5]
                if len(candidates)!=1:
                    raise ContractError("disjoint or ambiguous public lane pieces cannot form a road polygon: "+
                                        native_step_diagnostic(identity,current,target,step))
                new = candidates[0]
                gap = new.transform.location.distance(current.transform.location)
                if not 1e-5 < gap <= 1.5*step+.1:
                    if not coincident_native_samples(current,new):
                        raise ContractError("native forward lane geometry has an invalid physical step: "+
                                            native_step_diagnostic(identity,current,target,step,new))
                remaining = abs(float(target.s)-float(new.s))
                if remaining<=1e-4:
                    if new.transform.location.distance(target.transform.location)>.1:
                        raise ContractError("native lane connection reaches a different physical position")
                    ordered.append(target)
                elif not coincident_native_samples(ordered[-1],new):
                    ordered.append(new)
                current = new
                steps+=1
                if steps>4096:
                    raise ContractError("public lane station gap exceeds bounded native continuity proof")
        return ordered

    def _continuous_width_seam(self, old, new):
        """A junction width step may move the centre while one edge stays fixed."""
        if not (old.is_junction or new.is_junction):
            return False
        tolerance = waypoint_float32_tolerance(old, new)
        w0, w1 = float(old.lane_width), float(new.lane_width)
        if not all(math.isfinite(w) and w > 0 for w in (w0, w1)) or abs(w1-w0) <= tolerance:
            return False
        a, b = old.transform, new.transform
        if not abs((b.rotation.yaw-a.rotation.yaw+180) % 360 - 180) < 1e-5:
            return False
        yaw = math.radians(a.rotation.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy, dz = (getattr(b.location, k)-getattr(a.location, k) for k in ("x", "y", "z"))
        lateral = dy*c-dx*s
        if not max(abs(dz), abs(dx*c+dy*s), abs(abs(lateral)-abs(w1-w0)/2)) <= tolerance:
            return False

        # Use the same 3D cross-sections as the lane polygons, including bank.
        def section(transform, width, offset):
            right = transform.get_right_vector()
            half = (width/2 * getattr(right, k) for k in ("x", "y", "z"))
            return tuple(zip(*((d-h, d+h) for d, h in zip(offset, half))))

        before = section(a, w0, (0., 0., 0.))
        after = section(b, w1, (dx, dy, dz))
        if not min(math.dist(p, q) for p, q in zip(before, after)) <= tolerance:
            return False
        left0, right0 = (y*c-x*s for x, y, _ in before)
        left1, right1 = (y*c-x*s for x, y, _ in after)
        if not min(right0, right1)-max(left0, left1) >= min(w0, w1)-tolerance:
            return False
        return (any(self._driving(wp) and lane_identity(wp) == lane_identity(new) for wp in old.next(.02))
                and any(self._driving(wp) and lane_identity(wp) == lane_identity(old) for wp in new.previous(.02)))

    def _transition_edges(self, waypoints):
        """Resolve road/section seams on the native station, respecting XYZ ULP.

        A fixed one-metre sample alone leaves a fictitious strip between two
        section polygons. Native topology determines the actual seam; no
        arbitrary polygon expansion or connection across missing roads is used.
        """
        result, seen = list(waypoints), set()
        for wp in waypoints:
            identity = (lane_identity(wp),round(float(wp.s),5))
            if identity in seen:
                continue
            seen.add(identity)
            for direction in ("next","previous"):
                getter = getattr(wp,direction)
                endpoints = list(getter(1.))
                targets = {lane_identity(value) for value in endpoints
                           if self._driving(value) and lane_identity(value)!=identity[0]}
                for target in targets:
                    low,high,last_old = 0.,1.,wp
                    first_new = next(value for value in endpoints if lane_identity(value)==target)
                    for _ in range(25):
                        middle = (low+high)/2
                        candidates = [value for value in getter(middle) if self._driving(value)]
                        new = [value for value in candidates if lane_identity(value)==target]
                        if new:
                            high,first_new = middle,new[0]
                        else:
                            same = [value for value in candidates if lane_identity(value)==identity[0]]
                            if not same:
                                raise ContractError("native lane transition has an unresolved topology gap")
                            low,last_old = middle,same[0]
                    if first_new is None:
                        raise ContractError("native lane transition endpoint could not be located")
                    gap = last_old.transform.location.distance(first_new.transform.location)
                    if gap > .01:
                        old, new = (last_old, first_new) if direction == "next" else (first_new, last_old)
                        if not self._continuous_width_seam(old, new):
                            raise ContractError("native lane transition has a physical geometry discontinuity: "
                                                f"{lane_identity(old)} -> {lane_identity(new)}, gap_m={gap}, "
                                                f"float32_coordinate_tolerance_m={waypoint_float32_tolerance(old, new)}")
                    result.extend((last_old,first_new))
        return result

    def _complete_native_lanes(self, waypoints):
        """Recover each sampled lane's true endpoints, including one-point IDs.

        A junction's21m native lane can receive only coincident endpoint samples
        from a different overlapping dense navigation curve. Sampling density
        is not evidence that this road does not exist. Follow only the exact
        road/section/lane identity; never select a different successor branch.
        """
        seeds={}
        for wp in waypoints:
            seeds.setdefault(lane_identity(wp),wp)
        result=list(waypoints)
        coverage=[]
        for identity,seed in seeds.items():
            samples=[seed]
            drive_sign=-1 if int(seed.lane_id)>0 else 1
            ends={}
            for name,direction in (("next",drive_sign),("previous",-drive_sign)):
                current=seed
                def same_lane(values,origin):
                    return [wp for wp in values if self._driving(wp) and lane_identity(wp)==identity
                            and 1e-8 < direction*(float(wp.s)-float(origin.s)) <=1.01]
                for _ in range(4096):
                    getter=getattr(current,name)
                    candidates=same_lane(getter(1.),current)
                    if len(candidates)>1:
                        raise ContractError("one native lane identity has ambiguous internal continuation: "+identity)
                    if candidates:
                        new=candidates[0]
                        samples.append(new)
                        current=new
                        continue
                    low,high,best=0.,1.,current
                    for _ in range(25):
                        middle=(low+high)/2
                        inside=same_lane(getter(middle),current)
                        if len(inside)>1:
                            raise ContractError("ambiguous native lane endpoint: "+identity)
                        if inside:
                            low,best=middle,inside[0]
                        else:
                            high=middle
                    samples.append(best)
                    ends[name]={"s":float(best.s),"world_m":_vec(best.transform.location,"native_lane_endpoint")}
                    break
                else:
                    raise ContractError("native lane exceeds the explicit4096m map completion bound: "+identity)
            result.extend(samples)
            coverage.append({"lane_id":identity,"source":"exact_native_identity_next_previous_endpoints",
                "sample_count":len(samples),"native_s_interval_m":[min(float(wp.s) for wp in samples),max(float(wp.s) for wp in samples)],
                "endpoints":ends,"complete_native_identity":True})
        if not hasattr(self,"map_coverage"):
            self.map_coverage={}
        self.map_coverage["native_lane_completion"]=coverage
        return result

    def _lane_bank(self, waypoints):
        completed = self._complete_native_lanes(waypoints)
        initial_ids = {lane_identity(wp) for wp in completed}
        samples = self._transition_edges(completed)
        new_seeds = {}
        for wp in samples:
            identity = lane_identity(wp)
            if self._driving(wp) and identity not in initial_ids:
                new_seeds.setdefault(identity, wp)
        if new_seeds:
            # A transition contributes the true seam's first point, not the
            # neighbouring lane's whole geometry. Complete only these newly
            # discovered native IDs before testing planar representability.
            # This is physical road coverage, not a navigation branch choice.
            initial_coverage = self.map_coverage["native_lane_completion"]
            added = self._complete_native_lanes(list(new_seeds.values()))
            added_coverage = self.map_coverage["native_lane_completion"]
            for row in added_coverage:
                row["discovery_source"] = "native_transition_endpoint_after_initial_completion"
            self.map_coverage["native_lane_completion"] = initial_coverage + added_coverage
            self.map_coverage["native_transition_completion"] = {
                "source": "public_native_transition_endpoints",
                "initial_native_lane_ids": sorted(initial_ids),
                "newly_completed_native_lane_ids": sorted(new_seeds),
                "navigation_branch_selected": False,
                "official_route_modified": False,
                "recursive_network_expansion": False,
            }
            samples.extend(added)
        bank = {}
        for wp in samples:
            identity = lane_identity(wp)
            bank.setdefault(identity,[]).append(wp)
        result = []
        for identity,raw_samples in bank.items():
            values, successors = [], set()
            planar=[_vec(wp.transform.location,"native_lane_support")[:2] for wp in raw_samples]
            if all(math.dist(point,planar[0])<=1e-8 for point in planar):
                evidence={"lane_id":identity,"source":"public_native_waypoint_endpoints",
                    "native_s_interval_m":[min(float(wp.s) for wp in raw_samples),max(float(wp.s) for wp in raw_samples)],
                    "endpoint_world_m":[_vec(raw_samples[index].transform.location,"native_endpoint")
                                        for index in (0,-1)],
                    "reason":"public_float32_planar_support_is_coincident",
                    "validated":False,"invented_connector_polygon":False}
                self.map_coverage.setdefault("unrepresentable_native_lanes",[]).append(evidence)
                if identity in set(self.route["lane_ids"]):
                    raise ContractError("official navigation lane has no representable public geometry: "+
                                        json.dumps(evidence,allow_nan=False))
                continue
            ordered = self._native_order(raw_samples)
            if len(ordered)<2:
                evidence={"lane_id":identity,"source":"public_native_waypoint_topology",
                    "native_samples":[{"s":float(wp.s),"world_m":_vec(wp.transform.location,"degenerate_native_lane")}
                                      for wp in raw_samples],
                    "reason":"public_float32_geometry_cannot_form_a_positive_area_lane",
                    "validated":False,"invented_connector_polygon":False}
                self.map_coverage.setdefault("unrepresentable_native_lanes",[]).append(evidence)
                if identity in set(self.route["lane_ids"]):
                    raise ContractError("official navigation lane has no representable public geometry: "+
                                        json.dumps(evidence,allow_nan=False))
                continue
            for wp in ordered:
                location, right = wp.transform.location, wp.transform.get_right_vector()
                center = _vec(location, "lane_center")
                half = finite(wp.lane_width, "lane_width")/2
                if half <= 0:
                    raise ContractError("driving lane has no positive physical width")
                left_point = [center[i]-half*getattr(right, ("x", "y", "z")[i]) for i in range(3)]
                right_point = [center[i]+half*getattr(right, ("x", "y", "z")[i]) for i in range(3)]
                values.append((center,left_point,right_point,wp))
                successors.update(lane_identity(n) for n in wp.next(2.) if self._driving(n) and lane_identity(n)!=identity)
            anchor = values[len(values)//2][3]
            boundaries = []
            left_flag, right_flag = int(self.sdk.LaneChange.Left), int(self.sdk.LaneChange.Right)
            change_names = {0: "NONE", left_flag: "LEFT", right_flag: "RIGHT", left_flag | right_flag: "BOTH"}
            for side, point_index, flag in (("left", 1, left_flag), ("right", 2, right_flag)):
                segments = []
                for before,after in zip(values[:-1],values[1:]):
                    marks = [getattr(value[3],side+"_lane_marking") for value in (before,after)]
                    key = _marking_segment(*marks, flag, change_names)
                    if segments and segments[-1][0]==key:
                        segments[-1][1].append(after[point_index])
                    else:
                        segments.append((key,[before[point_index],after[point_index]]))
                for index,((crossable,kind,color,change),points) in enumerate(segments):
                    boundaries.append({"id":identity+":"+side+":"+str(index),"points_world_m":points,
                                       "crossable":crossable,"kind":kind,
                                       "native_color":color,"native_lane_change":change})
            left, right = anchor.get_left_lane(), anchor.get_right_lane()
            result.append({"id": identity, "center_world_m": [v[0] for v in values],
                           "polygon_world_m": [v[1] for v in values]+[v[2] for v in reversed(values)],
                           "width_m": min(float(v[3].lane_width) for v in values), "speed_limit_mps": None,
                           "successors": sorted(successors),
                           "left": lane_identity(left) if self._driving(left) else None,
                           "right": lane_identity(right) if self._driving(right) else None,
                           "priority": None, "boundaries": boundaries})
        return result

    def _parse_rule_geometry(self, actors):
        """Public static geometry only; no lamp state is cached."""
        lights, signs = [], []
        for actor in actors:
            if actor.type_id.startswith("traffic.traffic_light"):
                affected = list(actor.get_affected_lane_waypoints())
                stops = list(actor.get_stop_waypoints())
                ids = sorted({lane_identity(wp) for wp in affected})
                for wp in stops:
                    point, right = wp.transform.location, wp.transform.get_right_vector()
                    half = wp.lane_width/2
                    line = [[getattr(point,k)+sign*half*getattr(right,k) for k in ("x","y","z")] for sign in (-1,1)]
                    lights.append({"id": str(actor.id),
                                   "affected_lane_ids": ids, "lane_id": lane_identity(wp), "stop_line_world_m": line,
                                   "projection_pending_reason": None})
                if not stops:
                    lights.append({"id":str(actor.id),"affected_lane_ids":ids,"lane_id":None,
                        "stop_line_world_m":None,"projection_pending_reason":"sdk_stop_waypoints_missing"})
            elif actor.type_id.startswith("traffic.stop"):
                location = actor.get_transform().transform(actor.trigger_volume.location)
                center = _vec(location,"stop_trigger")
                extent = actor.trigger_volume.extent
                effective = [1.2*max(.5,extent.x),1.2*max(.5,extent.y)]
                candidates = []
                primary = self.road.get_waypoint(location,project_to_road=True,lane_type=self.sdk.LaneType.Driving)
                if self._driving(primary):
                    candidates.extend((primary,primary.get_left_lane(),primary.get_right_lane()))
                # Use the same public lane occupancy region as pinned official
                # RunningStopTest. This is a trigger control cross-section,
                # explicitly not a painted or visually measured stop line.
                sections = {}
                for wp in candidates:
                    if not self._driving(wp):
                        continue
                    point = wp.transform.location
                    if not (abs(point.x-center[0]) < effective[0] and abs(point.y-center[1]) < effective[1]):
                        continue
                    sections[lane_identity(wp)] = wp
                for identity,wp in sections.items():
                    point,right = wp.transform.location,wp.transform.get_right_vector()
                    line = [[getattr(point,k)+sign*wp.lane_width/2*getattr(right,k) for k in ("x","y","z")]
                            for sign in (-1,1)]
                    signs.append({"id":str(actor.id),"lane_id":identity,"affected_lane_ids":[identity],
                        "stop_line_world_m":line,"location_world_m":center,
                        "control_geometry_source":"official_stop_trigger_control_section",
                        "trigger_center_world_m":center,"official_stop_proximity_m":4.,
                        "official_trigger_world_xy_bounds_m":[[center[0]-effective[0],center[1]-effective[1]],
                                                              [center[0]+effective[0],center[1]+effective[1]]],
                        "official_trigger":{"center_world_m":center,"effective_half_extent_xy_m":effective,
                                            "proximity_threshold_m":4.,"speed_threshold_mps":.1,"waypoint_step_m":.5,
                                            "bbox_rotation_semantics":"world_xy_axis_aligned_as_official_RunningStopTest"},
                        "painted_stop_line_observed":False,"projection_pending_reason":None})
                if not sections:
                    signs.append({"id":str(actor.id),"lane_id":None,"affected_lane_ids":[],
                        "stop_line_world_m":None,"location_world_m":center,
                        "projection_pending_reason":"public_stop_trigger_has_no_driving_lane_occupancy"})
        return {"traffic_lights": lights, "stop_signs": signs}

    def _refresh_rule_geometry(self, actors):
        if not hasattr(self,"_rule_geometry_cache"):
            self._rule_geometry_cache = {}
        controls = {str(actor.id):actor for actor in actors
                    if actor.type_id.startswith(("traffic.traffic_light","traffic.stop"))}
        removed = set(self._rule_geometry_cache)-set(controls)
        for identity in removed:
            del self._rule_geometry_cache[identity]
        new = [actor for identity,actor in controls.items() if identity not in self._rule_geometry_cache]
        if new:
            geometry = self._parse_rule_geometry(new)
            for actor in new:
                self._rule_geometry_cache[str(actor.id)] = {"traffic_lights":[],"stop_signs":[]}
            for family,rows in geometry.items():
                for row in rows:
                    self._rule_geometry_cache[row["id"]][family].append(row)
        return controls,len(new),len(removed)

    def _rules(self, actors, ego_lane_id, hero):
        """Local lane-associated sections with each lamp's real current state."""
        current = hero.get_traffic_light()
        current_id = str(current.id) if current is not None else None
        available = list(actors)
        if current is not None and all(actor.id!=current.id for actor in available):
            available.append(current)
        controls,built,removed = self._refresh_rule_geometry(available)
        scope = set(getattr(self,"_rule_scope_lane_ids",()))
        if ego_lane_id is not None:
            scope.add(ego_lane_id)
        result = {"traffic_lights":[],"stop_signs":[]}
        state_reads = 0
        position = [self.last_observation["vehicle"]["pose"]["matrix"][i][3] for i in range(3)]
        for identity,geometry in self._rule_geometry_cache.items():
            rows = [row for row in geometry["traffic_lights"]
                    if row["lane_id"] in scope or identity==current_id]
            if rows:
                # Snapshot state is deliberately read again on every callback.
                state = str(controls[identity].get_state()).split(".")[-1].lower()
                state_reads += 1
                for row in rows:
                    current_affected = identity==current_id and row["lane_id"] in (None,ego_lane_id)
                    result["traffic_lights"].append({**row,"state":state,
                        "lane_id":ego_lane_id if current_affected and row["lane_id"] is None else row["lane_id"],
                        "current_ego_affected":current_affected})
            for row in geometry["stop_signs"]:
                if row["lane_id"] not in scope:
                    continue
                result["stop_signs"].append({**row,"current_ego_affected":
                    row["lane_id"]==ego_lane_id and math.dist(row["location_world_m"],position)<=4.})
        self._rule_cache_diagnostic = {"scope":"public native lane bank including route,planning tail and rear prefix; actual current light always included",
            "static_geometry_cached":True,"dynamic_light_state_cached":False,
            "world_id":self.epoch if hasattr(self,"epoch") else None,"control_actors_in_world":len(controls),
            "geometry_cache_entries":len(self._rule_geometry_cache),"new_geometry_actors":built,"removed_geometry_actors":removed,
            "traffic_light_sections_returned":len(result["traffic_lights"]),"stop_sections_returned":len(result["stop_signs"]),
            "current_light_id":current_id,"live_light_state_reads":state_reads,
            "setup_geometry_seconds":getattr(self,"_rule_geometry_setup_s",None)}
        return result

    def _images(self, input_data, frame, output):
        import cv2
        images = {}
        for name in CAMERA_IDS:
            value = input_data.get(name)
            if not isinstance(value, tuple) or len(value) != 2 or type(value[0]) is not int or value[0] != frame:
                raise ContractError(name+": official RGB frame differs from current snapshot")
            array = value[1]
            if getattr(array,"ndim",None) != 3 or array.shape[2] != 4:
                raise ContractError(name+": official RGB must be a BGRA array")
            path = output/(name+".jpg")
            if not cv2.imwrite(str(path), array[:,:,:3], [int(cv2.IMWRITE_JPEG_QUALITY),95]):
                raise ContractError("failed to archive current RGB: "+name)
            images[name] = {"path":str(path),"source_frame":frame,"timestamp_s":None,
                            "timestamp_source":"not_exposed_by_official_sensor_interface","binding":"official_exact_frame"}
        view = input_data.get("viewer_rgb",input_data["front_rgb"])
        if view[0] != frame:
            raise ContractError("viewer RGB is not current")
        view_array = view[1][:,:,:3]
        ok, encoded = cv2.imencode(".jpg",view_array,[int(cv2.IMWRITE_JPEG_QUALITY),90])
        if not ok:
            raise ContractError("live image encoding failed")
        temporary = self.output/"live.jpg.tmp"
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(self.output/"live.jpg")
        if self.video_enabled:
            if self.encoder is None:
                self._video_size = (view_array.shape[1],view_array.shape[0])
                self.encoder = cv2.VideoWriter(str(self.output/"video.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),20.,self._video_size)
                if not self.encoder.isOpened():
                    raise ContractError("video encoder did not open")
            if (view_array.shape[1],view_array.shape[0]) != self._video_size:
                raise ContractError("video frame dimensions changed")
            self.encoder.write(view_array)
            self.video_frames += 1
        return {"camera_images":images,"viewer_frame":frame}

    def collect(self, input_data, timestamp, *, previous_control_ack=None):
        started = time.perf_counter()
        timing = {}
        snapshot = self.world.get_snapshot()
        key = _snapshot_key(snapshot)
        if key[0] != self.epoch:
            raise ContractError("official world epoch changed during a route")
        if self.origin is None:
            self.origin = key[2]-finite(timestamp,"official_timestamp")
        obs = read_vehicle_observation(self.world,self.actor_id,episode_id=self.episode_id,
                                       episode_start_elapsed_s=self.origin,wheel_locations=self.wheel_locations,**self.versions)
        if obs["source"]["world_frame"] != key[1]:
            raise ContractError("ego observation differs from official source frame")
        feedback = self.estimator.update(obs)
        self.last_observation,self.last_feedback = obs,feedback
        timing["vehicle_observation_s"] = time.perf_counter()-started
        actor_started = time.perf_counter()
        hero = self.world.get_actor(self.actor_id)
        ego_wp = self.road.get_waypoint(snapshot.find(self.actor_id).get_transform().location,
                                      project_to_road=True,lane_type=self.sdk.LaneType.Driving)
        ego_lane_id = lane_identity(ego_wp) if ego_wp else None
        actors = list(self.world.get_actors())
        visible, skipped = [], []
        pose = snapshot.find(self.actor_id).get_transform()
        origin = pose.location
        forward,right = pose.get_forward_vector(),pose.get_right_vector()
        if not hasattr(self,"_static_driving_index"):
            self._static_driving_index=driving_strip_index(self.lanes)
        ego_vertices=obs["vehicle"]["bounding_box"]["vertices_world_m"]
        height_interval=None if ego_wp is None else (
            min(p[2] for p in ego_vertices)-ego_wp.transform.location.z,
            max(p[2] for p in ego_vertices)-ego_wp.transform.location.z)
        def native_lane_probe(x,y,z,expected_lane_id):
            native=self.road.get_waypoint(self.sdk.Location(x,y,z),project_to_road=False,lane_type=self.sdk.LaneType.Driving)
            if not self._driving(native): return None
            point=native.transform.location;right_native=native.transform.get_right_vector()
            lateral=abs((x-point.x)*right_native.x+(y-point.y)*right_native.y)
            clearance=float(native.lane_width)/2-lateral
            uncertainty=waypoint_float32_tolerance(native,native)
            if clearance<=uncertainty: return None
            return {"verified":True,"lane_id":lane_identity(native),"road_height_m":float(point.z),
                    "clearance_inside_lane_m":clearance,"coordinate_precision_m":uncertainty,
                    "quad_lane_id":expected_lane_id,"source":"public_native_driving_interior_not_quad_only"}
        for actor in actors:
            if actor.id == self.actor_id or not actor.type_id.startswith(("vehicle.","walker.pedestrian.","walker.animal.","static.prop.")):
                continue
            frozen = snapshot.find(actor.id)
            if frozen is None:
                skipped.append({"id":actor.id,"reason":"not_in_frozen_snapshot"})
                continue
            transform = frozen.get_transform()
            box=actor.bounding_box
            if min(box.extent.x,box.extent.y,box.extent.z)<=0:
                skipped.append({"id":actor.id,"reason":"missing_positive_physical_extent"})
                continue
            vertices=[_vec(point,"actor_frozen_world_vertex") for point in box.get_world_vertices(transform)]
            if len(vertices)!=8: raise ContractError("actor physical box needs eight frozen world vertices")
            xs=[sum((point[i]-getattr(origin,key))*getattr(forward,key) for i,key in enumerate(("x","y","z"))) for point in vertices]
            ys=[sum((point[i]-getattr(origin,key))*getattr(right,key) for i,key in enumerate(("x","y","z"))) for point in vertices]
            if max(xs)<-35 or min(xs)>80 or max(ys)<-35 or min(ys)>35:
                continue
            center=[sum(point[i] for point in vertices)/8 for i in range(3)]
            surfaces=local_native_height_surfaces(vertices,self._static_driving_index)
            # Always probe the actor's actual XYZ, even when ego-local strips
            # overlap XY: a lower native road can disprove a bridge-only
            # underworld inference. This is height evidence, never ownership.
            nearest=self.road.get_waypoint(self.sdk.Location(*center),
                project_to_road=True,lane_type=self.sdk.LaneType.Driving)
            if self._driving(nearest):
                z=float(nearest.transform.location.z)
                surfaces.append({'lane_id':lane_identity(nearest),'source':'public_nearest_height_reference_only',
                    'z_range_world_m':[z,z],'query_location_world_m':list(center)})
            grounding=observe_actor_height(vertices,source=obs['source'],world_id=obs['world']['id'],actor_id=actor.id,
                ego_ground_relative_height_m=height_interval,public_ground_surfaces=surfaces)
            if grounding['clear_underworld_exclusion']:
                skipped.append({'id':actor.id,'reason':'clear_below_local_public_road_height',
                    'observed_grounding':grounding,'excluded_observation':{'id':str(actor.id),'type_id':actor.type_id,
                        'pose':{'matrix':transform.get_matrix()},
                        'bounding_box':{'center_actor_m':_vec(box.location,'excluded_box_center'),
                            'extent_m':_vec(box.extent,'excluded_box_extent'),'rotation_deg':_rotation(box.rotation),
                            'vertices_world_m':vertices},
                        'velocity_world_mps':_vec(frozen.get_velocity(),'excluded_velocity'),
                        'acceleration_world_mps2':_vec(frozen.get_acceleration(),'excluded_acceleration')}})
                continue
            wp = self.road.get_waypoint(self.sdk.Location(*center),project_to_road=False,lane_type=self.sdk.LaneType.Driving)
            kind = ("static_obstacle" if actor.type_id.startswith('walker.animal.') else
                    "pedestrian" if actor.type_id.startswith("walker.pedestrian.") else
                    "bicycle" if actor.attributes.get("number_of_wheels")=="2" else "vehicle")
            if actor.type_id.startswith("static.prop."):
                obstacle_evidence = static_obstacle_evidence(actor,wp,vertices_world_m=vertices,
                    driving_index=self._static_driving_index,vehicle_height_interval_m=height_interval,
                    native_lane_probe=native_lane_probe)
                if obstacle_evidence is None:
                    skipped.append({"id":actor.id,"reason":"static_prop_without_verified_positive_driving_intrusion_or_height_overlap"})
                    continue
                kind = "static_obstacle"
            visible.append({"id":str(actor.id),"type_id":actor.type_id,"kind":kind,
                "pose":{"matrix":transform.get_matrix()},
                "bounding_box":{"center_actor_m":_vec(box.location,"actor_box_center"),
                                "extent_m":_vec(box.extent,"actor_box_extent"),"rotation_deg":_rotation(box.rotation),
                                "vertices_world_m":vertices},
                "observed_grounding":grounding,
                "velocity_world_mps":_vec(frozen.get_velocity(),"actor_velocity"),
                "acceleration_world_mps2":_vec(frozen.get_acceleration(),"actor_acceleration"),
                "lane_id":lane_identity(wp) if wp else None})
            if actor.type_id.startswith("static.prop."):
                visible[-1]["classification_evidence"] = obstacle_evidence
        timing["actors_s"] = time.perf_counter()-actor_started
        rule_started = time.perf_counter()
        rules = self._rules(actors,ego_lane_id,hero)
        speed_limit_evidence=self.public_speed_limits.resolve(ego_wp,
            sdk_speed_limit_kmh=hero.get_speed_limit(),source=obs['source'],
            forward_world=(forward.x,forward.y,forward.z))
        speed_limit=speed_limit_evidence['selected_speed_limit_mps']
        rules.update(speed_limit_mps=speed_limit,speed_limit_evidence=speed_limit_evidence)
        timing["rules_s"] = time.perf_counter()-rule_started
        image_started = time.perf_counter()
        frame_dir = self.output/"camera_frames"/str(key[1])
        frame_dir.mkdir(parents=True,exist_ok=False)
        assets = self._images(input_data,key[1],frame_dir)
        timing["images_s"] = time.perf_counter()-image_started
        local_ids = {lane["id"] for lane in self.lanes}
        current_lane = next((lane for lane in self.lanes if lane["id"]==ego_lane_id),None)
        complete = current_lane is not None and all(value is None or value in local_ids
                                                   for value in (current_lane["left"],current_lane["right"]))
        payload = {"schema_version":SCENE_OBSERVATION_VERSION,"source":obs["source"],"world":obs["world"],
            "ego":obs,"ego_motion":asdict(feedback) if feedback else None,"vehicle_geometry":asdict(self.geometry),
            "ego_lane_id":ego_lane_id,"actors":visible,"lanes":self.lanes,"route":self.route,
            "rules":rules,"assets":assets,"speed_limit_mps":speed_limit,
            "speed_limit_evidence":speed_limit_evidence,
            "desired_speed_mps":min(speed_limit,self.desired_speed_mps) if self.desired_speed_mps is not None else speed_limit,
            "local_lane_map_complete":complete,"lane_map_complete":complete,"global_map_complete":False,
            "map_coverage":self.map_coverage,
            "previous_control_ack":previous_control_ack,
            "diagnostics":{"truth_scope":"local public-current actor truth; not occlusion-aware perception",
                           "collection_view":{"front_m":80,"rear_m":35,"left_m":35,"right_m":35},
                           "skipped_actors":skipped,"local_lane_map_complete":complete,
                           "map_coverage":self.map_coverage,"rule_geometry_cache":self._rule_cache_diagnostic,
                           "timing":timing}}
        timing["scene_observation_s"] = time.perf_counter()-started
        serialization_started = time.perf_counter()
        encoded = json.dumps(payload,ensure_ascii=False,allow_nan=False).encode("utf-8")
        timing.update(serialization_s=time.perf_counter()-serialization_started,serialization_bytes=len(encoded),
            serialization_scope="one in-memory JSON encoding; raw/archive file writes belong to SDK agent",
            observation_total_s=time.perf_counter()-started,timings_are_nested=True)
        if _snapshot_key(self.world.get_snapshot()) != key or self.world.id != self.epoch:
            raise ContractError("world advanced while collecting the official observation")
        return payload

    def close(self):
        if self.encoder is not None:
            self.encoder.release()
            self.encoder=None
        if self.video_enabled:
            import cv2
            reader=cv2.VideoCapture(str(self.output/"video.mp4"))
            decoded=0
            while reader.isOpened():
                valid,_=reader.read()
                if not valid:
                    break
                decoded+=1
            reader.release()
            (self.output/"video_recording.json").write_text(json.dumps({"frames":self.video_frames,"decoded_frames":decoded,
                "playback_verified":decoded==self.video_frames and decoded>0,"fps":20.,"source":"official_exact_frame_RGB"}),encoding="utf-8")
