"""Bounded interPlan maneuver geometry; native map directions stay unchanged.

This module is importable in the SDK runtime (NumPy and Shapely 1.x). A
registration describes geometry, never a collision or execution certificate.
Only the current accepted/gap-checked contract authorizes the planning domain.
"""
from __future__ import annotations

import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .geometry import clean_polyline, polyline_lengths, project_polyline, sample_polyline, actor_shape

BORROW_SCHEMA = 'interplan-temporary-borrowing-1'
OBSERVATION_SCHEMA = 'interplan-borrowing-observation-1'


def _polygonal(geometry):
    """Keep exact positive-area components; discard boundary-only overlays."""
    if geometry.is_empty:return Polygon()
    if geometry.geom_type=='Polygon':return geometry if geometry.area>0. else Polygon()
    parts=[]
    for item in getattr(geometry,'geoms',[]):
        part=_polygonal(item)
        if not part.is_empty:parts.append(part)
    return unary_union(parts) if parts else Polygon()


def _number(value, name, *, lower=0., upper=None):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)):
        raise ValueError('Borrowing '+name+' must be numeric')
    value=float(value)
    if not math.isfinite(value) or value<lower or (upper is not None and value>upper):
        raise ValueError('Borrowing '+name+' is outside its finite bounds')
    return value


def _ids(value, name, *, empty=False):
    if (not isinstance(value,list) or (not value and not empty)
            or any(not isinstance(key,str) or not key for key in value)
            or len(value)!=len(set(value))):
        raise ValueError('Borrowing '+name+' must contain unique native identities')
    return value


def _line(value):
    points=np.asarray(value,float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('Borrowing source reference is not a finite native route')
    points=clean_polyline(points)
    if len(points)<2:
        raise ValueError('Borrowing source reference has no longitudinal coverage')
    return points


def native_borrowing_corridor(lanes, drivable, registration):
    """Reconstruct allowed geometry from named native lanes, never supplied WKT.

    Own-lane continuation is retained; only the opposing/native added portion
    is clipped to the maneuver's frozen longitudinal return window.
    """
    if isinstance(lanes,list):
        lanes={lane.id:lane for lane in lanes}
    if not isinstance(registration,dict) or registration.get('schema')!=BORROW_SCHEMA:
        raise ValueError('Borrowing registration schema is invalid')
    source_ids=_ids(registration.get('source_lane_ids'),'source_lane_ids')
    borrowed_ids=_ids(registration.get('borrowed_lane_ids',[]),'borrowed_lane_ids',empty=True)
    additional_ids=_ids(registration.get('additional_same_direction_lane_ids',[]),
                        'additional_same_direction_lane_ids',empty=True)
    if (set(source_ids)&set(borrowed_ids+additional_ids) or set(borrowed_ids)&set(additional_ids)):
        raise ValueError('Borrowed native lanes cannot replace original route lane identities')
    if any(key not in lanes for key in source_ids+borrowed_ids+additional_ids):
        raise ValueError('Borrowing registration refers to unavailable native map geometry')
    anchor=registration.get('source_anchor_lane_id')
    if anchor not in source_ids:
        raise ValueError('Borrowing source anchor is not part of its public source lanes')
    route=_line(registration.get('source_route_points'))
    total=float(polyline_lengths(route)[-1])
    entry=_number(registration.get('entry_s'),'entry_s',upper=total)
    finish=_number(registration.get('return_s'),'return_s',upper=total)
    passing=_number(registration.get('pass_s',entry),'pass_s',upper=total)
    if not entry<=passing<finish or finish-entry>120.:
        raise ValueError('Borrowing must have an ordered bounded pass and return interval')
    lateral=_number(registration.get('max_lateral_m',12.),'max_lateral_m',lower=.01,upper=12.)
    margin=_number(registration.get('body_margin_m',0.),'body_margin_m',upper=10.)
    begin=max(0.,entry-margin);end=min(total,finish+margin)
    segment=sample_polyline(route,np.linspace(begin,end,max(2,int(math.ceil((end-begin)/.5))+1)))
    window=LineString(segment).buffer(lateral,cap_style=2)
    polygons={key:Polygon(lanes[key].polygon) for key in source_ids+borrowed_ids+additional_ids}
    if any(shape.is_empty or not shape.is_valid for shape in polygons.values()):
        raise ValueError('Borrowing native polygon is invalid')
    if drivable is None or drivable.is_empty or not drivable.is_valid:
        raise ValueError('Borrowing requires an unchanged valid drivable map')
    source=unary_union([polygons[key] for key in source_ids])
    parts=[]
    for key in borrowed_ids+additional_ids:
        lane=lanes[key];piece=polygons[key].intersection(window)
        if piece.is_empty:
            raise ValueError('Borrowed lane has no overlap with the bounded return window')
        # Only a parallel opposing branch beside the original public road can
        # be borrowed. Crossing connectors and separated parallel roads fail.
        line=LineString(lane.center)
        distances=np.linspace(0.,line.length,max(3,min(40,int(line.length/2.)+1)))
        evidence=[]
        for distance in distances:
            p=np.asarray(line.interpolate(float(distance)).coords[0])
            station,offset,heading=project_polyline(p,route)
            if begin-1e-6<=station<=end+1e-6 and abs(offset)<=lateral:
                _,_,native_heading=project_polyline(p,np.asarray(lane.center,float))
                if Point(p).distance(LineString(route))<=lateral:
                    evidence.append(math.cos(float(native_heading-heading)))
        if not evidence or (float(np.mean(evidence))>=-.5 if key in borrowed_ids else float(np.mean(evidence))<=.5):
            raise ValueError('Borrowed lane does not follow the opposing public-road branch')
        if key in additional_ids:
            adjacent=[lanes[source_key] for source_key in source_ids
                if key in (lanes[source_key].left,lanes[source_key].right)
                and source_key in (lane.left,lane.right)]
            granted=False
            for source_lane in adjacent:
                middle_point=piece.representative_point()
                station,_,_=project_polyline(np.asarray(middle_point.coords[0]),np.asarray(source_lane.center,float))
                a=sample_polyline(source_lane.center,station)
                station,_,_=project_polyline(a,np.asarray(lane.center,float));b=sample_polyline(lane.center,station)
                middle=Point((a+b)/2)
                permission=[]
                for native in (source_lane,lane):
                    nearby=[boundary for boundary in native.boundaries
                        if len(boundary.get('points',[]))>=2 and LineString(boundary['points']).distance(middle)<=.3]
                    permission.append(bool(nearby) and all(row.get('crossable') is True for row in nearby))
                if all(permission):granted=True;break
            if not granted:
                raise ValueError('Additional same-direction lane requires reciprocal crossable shared boundaries')
        if piece.distance(source)>.3:
            # A chain can be beside a later source segment; source includes all
            # named public lanes, so this cannot be justified by a remote lane.
            raise ValueError('Borrowed lane is separated from the public source road')
        parts.append(piece)
    borrow=(_polygonal(unary_union(parts).intersection(drivable))
            if parts else Polygon())
    if parts and (borrow.is_empty or not borrow.is_valid):
        raise ValueError('Borrowed native physical corridor has no valid area')
    for key in source_ids+borrowed_ids+additional_ids:
        for boundary in lanes[key].boundaries:
            marking=str(boundary.get('marking','unknown')).lower()
            virtual_unknown=(boundary.get('kind') in ('virtual_connection','virtual_lane_boundary')
                and marking in ('unknown','none','virtual',''))
            if (boundary.get('crossable') is not False
                    or virtual_unknown
                    or len(boundary.get('points',[]))<2):
                continue
            line=LineString(boundary['points']).intersection(window)
            if (not line.is_empty and not borrow.is_empty
                    and line.distance(source)<.05 and line.distance(borrow)<.05):
                raise ValueError('Borrowing cannot cross a known noncrossable native divider')
    corridor=_polygonal(source.union(borrow).intersection(drivable))
    if corridor.is_empty or not corridor.is_valid or corridor.geom_type not in ('Polygon','MultiPolygon'):
        raise ValueError('Borrowing native corridor is not valid polygonal geometry')
    return corridor,borrow


def borrowing_geometry(scene, *, require_active=True):
    """Return verified native geometry, or None for a nonauthorizing proposal."""
    if scene.scenario!='interplan':
        return None
    contract=scene.diagnostics.get('interplan_borrowing')
    if not isinstance(contract,dict):
        return None
    if require_active and (contract.get('active') is not True
            or not (contract.get('gap_accepted') is True or contract.get('already_committed') is True)
            or contract.get('request_phase')=='proposal'):
        return None
    registration=contract.get('registration')
    if registration is None:
        return None
    if contract.get('schema',BORROW_SCHEMA)!=BORROW_SCHEMA:
        raise ValueError('Borrowing current contract schema is invalid')
    source_time=_number(registration.get('source_time',scene.time),'source_time',lower=-1e12)
    if source_time>scene.time+1e-7:
        raise ValueError('Borrowing cannot use a future registration')
    corridor,borrow=native_borrowing_corridor(scene.lanes,scene.drivable,registration)
    lanes={lane.id:lane for lane in scene.lanes}
    source_ids=list(registration['source_lane_ids'])
    extra_ids=[*registration.get('borrowed_lane_ids',[]),
               *registration.get('additional_same_direction_lane_ids',[])]
    # Centre-sampled APF support and full physical vehicle permission have
    # different meanings. A median-width band must never cut legal shoulders
    # off a complete vehicle in a widening native lane.
    source_field=_polygonal(unary_union([Polygon(lanes[key].polygon) for key in source_ids]).intersection(
        unary_union([LineString(lanes[key].center).buffer(float(lanes[key].width)/2,cap_style=2)
                     for key in source_ids])).intersection(scene.drivable))
    added_field=(_polygonal(borrow.intersection(unary_union([
        LineString(lanes[key].center).buffer(float(lanes[key].width)/2,cap_style=2)
        for key in extra_ids]))) if extra_ids else Polygon())
    field=_polygonal(source_field.union(added_field).intersection(scene.drivable))
    route=_line(registration['source_route_points'])
    traversal=contract.get('traversal_points')
    traversal=route if traversal is None else _line(traversal)
    return dict(corridor=corridor,borrow_corridor=borrow,field_corridor=field,
        added_field_corridor=added_field,source_route_points=route,
        registration=registration,contract=contract,source_lane_ids=list(registration['source_lane_ids']),
        borrowed_lane_ids=list(registration.get('borrowed_lane_ids',[])),
        additional_same_direction_lane_ids=list(registration.get('additional_same_direction_lane_ids',[])),
        allowed_added_lane_ids=[*registration.get('borrowed_lane_ids',[]),
                               *registration.get('additional_same_direction_lane_ids',[])],
        traversal_points=traversal)


def borrowing_hazard_ids(scene, config=None):
    """Bounded current approach observations for internal prediction only."""
    empty=(set(),{})
    if scene.scenario!='interplan':
        return empty
    if config is not None and (config.get('interplan',{}).get('temporary_oncoming_borrowing',{}).get('enabled') is not True):
        return empty
    observation=scene.diagnostics.get('interplan_borrowing_observation')
    if not isinstance(observation,dict):
        return empty
    if (observation.get('schema')!=OBSERVATION_SCHEMA or observation.get('frame_id')!=scene.frame_id
            or not math.isclose(float(observation.get('time',float('nan'))),scene.time,rel_tol=0.,abs_tol=1e-8)):
        raise ValueError('Borrowing approach observations must belong to the current source frame')
    identities=_ids(observation.get('hazard_actor_ids',[]),'hazard_actor_ids',empty=True)
    if not identities:
        return empty
    source_ids=_ids(observation.get('source_lane_ids'),'hazard_source_lane_ids')
    borrow_ids=_ids(observation.get('borrowed_lane_ids',[]),'hazard_borrowed_lane_ids',empty=True)
    additional_ids=_ids(observation.get('additional_same_direction_lane_ids',[]),
                        'hazard_additional_same_direction_lane_ids',empty=True)
    hazard_lanes=_ids(observation.get('hazard_lane_ids'),'hazard_lane_ids')
    lanes={lane.id:lane for lane in scene.lanes}
    if any(key not in lanes for key in source_ids+borrow_ids+additional_ids+hazard_lanes):
        raise ValueError('Borrowing hazard observation lacks named current native lane geometry')
    goals=set(source_ids+borrow_ids+additional_ids)
    def reaches(key):
        pending=[key];seen=set()
        while pending and len(seen)<128:
            identity=pending.pop()
            if identity in goals:return True
            if identity in seen:continue
            seen.add(identity)
            lane=lanes[identity]
            pending.extend(target for target in lane.successors if target in lanes and target not in seen
                and np.linalg.norm(lane.center[-1]-lanes[target].center[0])<=2.)
        return False
    if any(not reaches(key) for key in hazard_lanes):
        raise ValueError('Borrowing approach lane is not connected to the bounded maneuver')
    route=_line(observation.get('hazard_reference_points',observation.get('source_route_points')))
    if 'hazard_reference_points' in observation:
        native_parts=[LineString(lanes[key].center) for key in hazard_lanes]
        for key in hazard_lanes:
            for target in lanes[key].successors:
                if target not in hazard_lanes:continue
                start,end=lanes[key].center[-1],lanes[target].center[0]
                if 1e-7<np.linalg.norm(start-end)<=2.:
                    native_parts.append(LineString([start,end]))
        native_lines=unary_union(native_parts)
        arc=polyline_lengths(route)
        samples=sample_polyline(route,np.linspace(0.,arc[-1],max(2,int(math.ceil(arc[-1]/.5))+1)))
        if any(Point(point).distance(native_lines)>1e-4 for point in samples):
            raise ValueError('Borrowing approach chart must follow the named native centreline chain')
        _,_,heading=project_polyline(scene.ego.position,route)
        if math.cos(float(heading-scene.ego.heading))<=0.:
            raise ValueError('Borrowing approach chart must use the ego traversal direction')
    front=_number(observation.get('max_front_m',120.),'hazard_front_m',lower=.01,upper=120.)
    rear=_number(observation.get('max_rear_m',20.),'hazard_rear_m',upper=20.)
    ego_s=project_polyline(scene.ego.position,route)[0]
    available={actor.id:actor for actor in scene.actors}
    region=unary_union([Polygon(lanes[key].polygon) for key in hazard_lanes]).intersection(
        unary_union([LineString(lanes[key].center).buffer(lanes[key].width/2,cap_style=2)
                     for key in hazard_lanes]))
    selected=set();coverage={}
    for identity in identities:
        actor=available.get(identity)
        if actor is None or actor.id==scene.ego.id or not actor.visible or actor.kind not in (
                'vehicle','bicycle','pedestrian','static_obstacle'):
            raise ValueError('Borrowing hazard is not an admissible currently observed actor')
        station,_,heading=project_polyline(actor.position,route)
        foot=sample_polyline(route,station)
        longitudinal_residual=float((actor.position-foot)@np.array([math.cos(heading),math.sin(heading)]))
        effective_station=station+longitudinal_residual
        if (abs(longitudinal_residual)>12.+1e-7
                or not -rear-1e-7<=effective_station-ego_s<=front+1e-7
                or not (Point(actor.position).buffer(actor.radius or actor.width/2,resolution=16)
                    if actor.kind=='pedestrian' else actor_shape(actor)).intersects(region)):
            raise ValueError('Borrowing hazard lies outside the bounded native approach corridor')
        # Explicit Euclidean bound rejects a remote endpoint with a misleading
        # small signed lateral projection beyond the end of the reference.
        if Point(actor.position).distance(LineString(route))>12.:
            raise ValueError('Borrowing hazard has no nearby public-road projection')
        selected.add(identity)
        if abs(longitudinal_residual)>1e-5:
            coverage[identity]=longitudinal_residual
    return selected,dict(schema=OBSERVATION_SCHEMA,frame_id=scene.frame_id,time=scene.time,
        hazard_actor_ids=sorted(selected),hazard_lane_ids=list(hazard_lanes),max_front_m=front,max_rear_m=rear,
        source='current_observed_native_approach_corridor',model_input_extension=False,
        uncovered_chart_endpoint_residuals_m=coverage,full_chart_coverage=not bool(coverage))
