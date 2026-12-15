"""Source-only staging space, never borrowing permission or a future state."""
from copy import copy
from dataclasses import replace
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
from shapely.geometry import LineString,Point,Polygon

from .geometry import (covers_at_coordinate_precision,polyline_lengths,
    project_polyline,rectangle_corners,sample_polyline)
from .quintic_reference import initial_lateral_state,spatial_samples


_CHART_SCHEMA='interplan-source-hold-chart-1'


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _policy_digest(manager):
    return _digest(dict(mpc=manager.config.get('mpc',{}),comfort_braking=manager.config.get('rules',{}).get('comfort_braking_mps2',3.)))


def _official_context(scene):
    """Only an actual, current SDK observation can qualify a loop occurrence."""
    from .interplan_execution import validate_execution_profile,_source_binding,ExecutionBindingError
    if scene.scenario!='interplan':return None
    bundle=scene.diagnostics.get('interplan_execution_model')
    association=scene.diagnostics.get('route_association')
    groups=scene.diagnostics.get('navigation_lane_groups')
    observed=scene.diagnostics.get('interplan_borrowing_observed_state')
    if not isinstance(bundle,dict) or not isinstance(association,dict) or not isinstance(groups,dict):return None
    if (not isinstance(observed,dict) or observed.get('frame_id')!=scene.frame_id or observed.get('time')!=scene.time
            or not isinstance(observed.get('state'),dict) or observed['state'].get('active') is True
            or observed['state'].get('physical_borrow_started') is True
            or observed['state'].get('requires_return_or_brake') is True):return None
    try:
        binding=_source_binding(scene,bundle,validate_execution_profile(bundle.get('profile')),
            {'interplan':{'require_execution_model':True}})
    except (ExecutionBindingError,TypeError,ValueError,KeyError):return None
    cursor=association.get('route_cursor');order=association.get('public_roadblock_ids');station=association.get('route_s')
    selected=association.get('selected_navigation_lane_ids')
    route=np.asarray(scene.route,float)
    if route.ndim!=2 or route.shape[1]!=2 or len(route)<2 or not np.isfinite(route).all():return None
    if (association.get('valid') is not True or association.get('source')!='directed_public_route_and_mission_goal'
            or isinstance(cursor,bool) or not isinstance(cursor,int) or not isinstance(order,list)
            or not order or not 0<=cursor<len(order) or any(not isinstance(x,str) or not x for x in order)
            or isinstance(station,bool) or not isinstance(station,(int,float)) or not math.isfinite(station)
            or not 0.<=station<=float(polyline_lengths(np.asarray(scene.route,float))[-1])
            or not isinstance(selected,list) or not selected or selected[0]!=scene.ego.lane_id
            or groups.get(scene.ego.lane_id)!=order[cursor]):return None
    return dict(cursor=cursor,order=list(order),station=float(station),selected=list(selected),
        groups=groups,profile_sha256=binding['profile_sha256'])


def _subline(points,begin,end):
    arc=polyline_lengths(points)
    return np.vstack((sample_polyline(points,begin),points[(arc>begin)&(arc<end)],sample_polyline(points,end)))


def _native_span(scene,context,stop_point=None):
    lanes={lane.id:lane for lane in scene.lanes};result=[];seen=set();index=context['cursor']
    for identity in context['selected']:
        if identity in seen:break
        if identity not in lanes:return None
        group=context['groups'].get(identity)
        if group!=context['order'][index]:
            if index+1>=len(context['order']) or group!=context['order'][index+1]:return None
            index+=1
        if result and identity not in lanes[result[-1]['lane_id']].successors:return None
        result.append(dict(lane_id=identity,roadblock_id=group,public_index=index));seen.add(identity)
        if stop_point is not None and covers_at_coordinate_precision(Polygon(lanes[identity].polygon),stop_point):break
    return result or None


def _make_chart_binding(manager,scene,route,station,front):
    context=_official_context(scene)
    if context is None or not np.array_equal(route,np.asarray(scene.route,float)):return None
    window=float(manager.p['lookahead_m'])
    actual=project_polyline(scene.ego.position,route,previous_s=context['station'],heading=scene.ego.heading,window=window)[0]
    begin=max(0.,float(actual)-10.)
    end=min(float(polyline_lengths(route)[-1]),max(float(station),float(front))+scene.ego.length/2+.5)
    if end<=actual or station<actual:return None
    chart=_subline(route,begin,end);line=LineString(chart)
    if not line.is_simple or line.is_ring:return None
    span=_native_span(scene,context,Point(chart[-1]))
    if span is None:return None
    from shapely.ops import unary_union
    lanes={lane.id:lane for lane in scene.lanes}
    tail=Point(chart[-1]);owners=[row for row in span if covers_at_coordinate_precision(Polygon(lanes[row['lane_id']].polygon),tail)]
    if not owners:return None
    gate_index=max(row['public_index'] for row in owners)
    span=[row for row in span if row['public_index']<=gate_index]
    source=unary_union([Polygon(lanes[row['lane_id']].polygon) for row in span]).intersection(scene.drivable)
    if not covers_at_coordinate_precision(source,line):return None
    native=[dict(lane_id=row['lane_id'],center=np.asarray(lanes[row['lane_id']].center).tolist(),
        polygon=np.asarray(lanes[row['lane_id']].polygon).tolist(),successors=list(lanes[row['lane_id']].successors)) for row in span]
    value=dict(schema=_CHART_SCHEMA,origin_frame_id=scene.frame_id,origin_time=float(scene.time),
        origin_cursor=context['cursor'],public_roadblock_ids=context['order'],native_occurrences=span,
        profile_sha256=context['profile_sha256'],policy_sha256=_policy_digest(manager),
        native_geometry_sha256=_digest(native),local_world_points=chart.tolist(),
        local_birth_begin_s=begin,local_birth_end_s=end,gate_max_public_index=gate_index,
        front_local_s=float(front-begin),center_local_s=float(station-begin),projection_window_m=window)
    value['geometry_digest']=_digest(value)
    return value


def qualified_hold_chart(scene,value):
    """Return a verified immutable local chart in the CURRENT route station.

    No nearest projection is allowed to rebind a gate to another public route
    occurrence. Missing/changed evidence makes the private budget unavailable.
    """
    if not isinstance(value,dict) or not isinstance(value.get('chart_binding'),dict):return None
    binding=value['chart_binding'];context=_official_context(scene)
    if context is None or binding.get('schema')!=_CHART_SCHEMA:return None
    expected=binding.get('geometry_digest')
    try:
        if expected!=_digest({k:v for k,v in binding.items() if k!='geometry_digest'}):return None
        if (binding['public_roadblock_ids']!=context['order'] or binding['profile_sha256']!=context['profile_sha256']
                or str(binding['origin_frame_id']).rsplit(':',1)[0]!=str(scene.frame_id).rsplit(':',1)[0]
                or binding['origin_time']>scene.time
                or not binding['origin_cursor']<=context['cursor']<=binding['gate_max_public_index']):return None
        chart=np.asarray(binding['local_world_points'],float);arc=polyline_lengths(chart)
        if chart.ndim!=2 or chart.shape[1]!=2 or not np.isfinite(chart).all() or not LineString(chart).is_simple:return None
        lanes={lane.id:lane for lane in scene.lanes};span=binding['native_occurrences']
        if scene.ego.lane_id not in [r['lane_id'] for r in span if r['public_index']==context['cursor']]:return None
        if not covers_at_coordinate_precision(Polygon(lanes[scene.ego.lane_id].polygon),Point(scene.ego.position)):return None
        native=[dict(lane_id=row['lane_id'],center=np.asarray(lanes[row['lane_id']].center).tolist(),
            polygon=np.asarray(lanes[row['lane_id']].polygon).tolist(),successors=list(lanes[row['lane_id']].successors)) for row in span]
        if _digest(native)!=binding['native_geometry_sha256']:return None
        from shapely.ops import unary_union
        source=unary_union([Polygon(lanes[row['lane_id']].polygon) for row in span]).intersection(scene.drivable)
        body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
        if not covers_at_coordinate_precision(source,body):return None
        es,d,h=project_polyline(scene.ego.position,chart,heading=scene.ego.heading)
        scale=max(1.,float(np.max(np.abs(chart))));precision=16.*float(np.spacing(scale))
        if math.cos(h-scene.ego.heading)<=0. or es<=0. or es>=arc[-1]:return None
        front=np.asarray(value['holding_front_world'],float);center=np.asarray(value['holding_center_reference_world'],float)
        if (np.linalg.norm(sample_polyline(chart,binding['front_local_s'])-front)>precision
                or np.linalg.norm(sample_polyline(chart,binding['center_local_s'])-center)>precision):return None
        first=max(0.,es-scene.ego.length/2-.5)
        retained=_subline(chart,first,float(arc[-1]));current=np.asarray(scene.route,float)
        current_arc=polyline_lengths(current);window=binding['projection_window_m']
        search=np.flatnonzero((current_arc[:-1]<=context['station']+window)&(current_arc[1:]>=context['station']-window))
        if not len(search):return None
        current_window=current[search[0]:search[-1]+2]
        if not LineString(current_window).is_simple or LineString(current_window).is_ring:return None
        if not covers_at_coordinate_precision(LineString(current),LineString(retained)):return None
        local=project_polyline(retained,chart)[0]
        global_s=project_polyline(retained,current,previous_s=context['station'],window=binding['projection_window_m'])[0]
        if np.any(np.diff(global_s)<=0.):return None
        offsets=global_s-local;offset=float(np.median(offsets))
        if np.max(np.abs(offsets-offset))>precision:return None
        current_ego=project_polyline(scene.ego.position,current,previous_s=context['station'],
            heading=scene.ego.heading,window=binding['projection_window_m'])[0]
        if abs(current_ego-es-offset)>precision:return None
        return dict(schema=_CHART_SCHEMA,route_points=chart.copy(),global_begin_s=offset,
            chart_end_s=offset+float(arc[-1]),local_chart_end_s=float(arc[-1]),
            ego_local_s=float(es),ego_global_s=float(current_ego),global_ego_s=float(current_ego),
            front_local_s=binding['front_local_s'],front_global_s=offset+binding['front_local_s'],
            center_local_s=binding['center_local_s'],center_global_s=offset+binding['center_local_s'],
            projection_residual_m=abs(float(d)),source_route_cursor=context['cursor'],gate_route_cursor=binding['gate_max_public_index'],
            qualification='current_original_occurrence',qualification_evidence=dict(
                binding_digest=expected,current_frame_id=scene.frame_id,current_time=float(scene.time),
                profile_sha256=context['profile_sha256'],station_mapping_error_m=float(np.max(np.abs(offsets-offset))),
                coordinate_precision_m=precision,retained_suffix_verified=True,native_forward_span_verified=True))
    except (KeyError,TypeError,ValueError,IndexError):return None


def _blockers(manager,scene,route,anchor):
    return manager._obstacles(scene,route,float(anchor))


def _signature(rows):
    return [dict(id=row['actor'].id,position=row['actor'].position.tolist(),
        heading=float(row['actor'].heading),length=float(row['actor'].length),
        width=float(row['actor'].width)) for row in rows]


def build_departure_hold(manager,scene,proposal):
    """Finite private staging probes reuse the unchanged full-curve checks.

    A successful modelled boundary is an opportunity budget, not evidence that
    the official controller will stop at its pose. Actual execution and every
    renewed departure retain their independent physical checks.
    """
    from .borrowing_contract import native_borrowing_corridor
    from .borrowing_reference import _offset_world,c2_source_tail_paths
    # Geometry probes never touch the actual manager's per-frame caches or
    # failure diagnostics, much less its candidate/clock/registration state.
    manager=copy(manager)
    manager._body_geometry_epoch=None;manager._body_geometry_cache={}
    control=np.asarray(scene.diagnostics.get('previous_control',[]),float)
    if control.shape!=(2,) or not np.isfinite(control).all():return None
    source=manager._source(scene)
    if source is None:return None
    source_road=source[3].intersection(scene.drivable)
    body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
    if not covers_at_coordinate_precision(source_road,body):return None
    route=np.asarray(proposal['source_route_points'],float)
    simple=LineString(route).is_simple and not LineString(route).is_ring
    context=_official_context(scene)
    formal=(manager.config.get('interplan',{}).get('require_execution_model') is True
        or 'interplan_execution_model' in scene.diagnostics)
    if (not simple or formal) and context is None:return None
    es,d,h=project_polyline(scene.ego.position,route,heading=scene.ego.heading,
        **(dict(previous_s=context['station'],window=manager.p['lookahead_m']) if context is not None else {}))
    rows=_blockers(manager,scene,route,es)
    group=[row for row in rows if row['actor'].id in proposal['obstacle_ids']]
    if len(group)!=len(proposal['obstacle_ids']):return None
    before=min(row['s']-row['along'] for row in group)-scene.ego.length/2-manager.p['body_clearance_m']
    remaining=before-float(es)-4.
    if remaining<0.:return None
    start=initial_lateral_state(scene,route,float(es),float(d),float(h))
    allowed,_=native_borrowing_corridor(scene.lanes,scene.drivable,proposal['registration'])
    attempts=[]
    for distance in dict.fromkeys((float(remaining),float(remaining/2),0.)):
        if 0.<distance<=1e-6:continue  # existing spatial_samples node resolution
        station=float(es)+distance
        if station>=proposal['out_end_s']:continue
        if distance==0.:
            modelled=scene
            path,support=manager._path(scene,route,proposal['out_end_s'],proposal['pass_s'],proposal['return_s'],
                proposal['offset_m'],with_source_stations=True)
        else:
            # Pure geometry clone. No official execution profile, predictor,
            # model, clock or registration is ever evaluated with this ego.
            ss=spatial_samples(float(es),station,.35)
            z=ss-float(es);dd=start[0]+start[1]*z+.5*start[2]*z*z
            prefix=_offset_world(route,ss,dd)
            yaw,_,_=manager._body_geometry(scene,prefix)
            if any(not covers_at_coordinate_precision(source_road,Polygon(rectangle_corners(
                    point,angle,scene.ego.length,scene.ego.width))) for point,angle in zip(prefix,yaw)):
                attempts.append(dict(advance_m=distance,accepted=False,reason='staging_prefix_leaves_source'))
                continue
            if context is not None and not manager._geometry_ok(scene,prefix,source_road,group):
                attempts.append(dict(advance_m=distance,accepted=False,reason='staging_prefix_physical_geometry'))
                continue
            modelled=replace(scene,ego=replace(scene.ego,position=prefix[-1].copy(),heading=float(yaw[-1]),
                velocity=np.zeros(2),acceleration=np.zeros(2)),
                diagnostics={'previous_control':[0.,float(control[1])]})
            boundary=(float(dd[-1]),start[1]+start[2]*distance,start[2])
            try:
                path,support=manager._path_from_boundary(route,station,boundary,proposal['out_end_s'],
                    proposal['pass_s'],proposal['return_s'],proposal['offset_m'],with_source_stations=True)
            except (ValueError,FloatingPointError):
                attempts.append(dict(advance_m=distance,accepted=False,reason='staging_curve_unavailable'))
                continue
        cap=manager._speed_cap(modelled,path)
        valid=cap is not None and manager._geometry_ok(modelled,path,allowed,group)
        signed=0.
        if not valid:
            amplitude=float(manager.config.get('risk',{}).get('body_clearance_margin_m',.05))
            for amount,candidate,_ in c2_source_tail_paths(route,path,support,proposal['return_s'],amplitude):
                candidate_cap=manager._speed_cap(modelled,candidate)
                if candidate_cap is None:continue
                try:narrowed,corridor,_=manager._narrow_registration(modelled,proposal['registration'],candidate,proposal['offset_m'])
                except ValueError:continue
                if (not set(narrowed['borrowed_lane_ids'])<=set(proposal['registration']['borrowed_lane_ids'])
                        or not set(narrowed.get('additional_same_direction_lane_ids',[]))<=set(proposal['registration'].get('additional_same_direction_lane_ids',[]))):continue
                if manager._geometry_ok(modelled,candidate,corridor,group):
                    path= candidate;cap=candidate_cap;valid=True;signed=amount;break
        attempts.append(dict(advance_m=distance,accepted=bool(valid),reason=None if valid else 'full_departure_curve_rejected',
            source_tail_amplitude_m=signed))
        if not valid:continue
        corners=rectangle_corners(modelled.ego.position,modelled.ego.heading,scene.ego.length,scene.ego.width)
        front=float(np.max(project_polyline(corners,route,previous_s=station,window=20.)[0]))
        arc=polyline_lengths(route)
        begin=max(0.,front-scene.ego.length);end=min(float(arc[-1]),front+scene.ego.length)
        segment=np.vstack((sample_polyline(route,begin),route[(arc>begin)&(arc<end)],sample_polyline(route,end)))
        value=dict(schema='interplan-source-departure-hold-1',
            origin_frame_id=scene.frame_id,origin_time=float(scene.time),source_lane_id=source[1],
            source_lane_ids=list(source[2]),route_lane_ids=list(scene.route_lane_ids),blockers=_signature(rows),
            holding_front_world=sample_polyline(route,front).tolist(),
            holding_center_reference_world=sample_polyline(route,station).tolist(),
            binding_segment=segment.tolist(),
            staging_center_world=modelled.ego.position.tolist(),staging_heading=float(modelled.ego.heading),
            modelled_staging_advance_m=distance,available_at_staging_m=before-station,
            full_curve_sha256=hashlib.sha256(path.astype('<f8').tobytes()).hexdigest(),
            geometry_speed_cap_mps=float(cap),geometry_attempts=attempts,
            geometry_only=True,execution_or_traffic_certificate=False,temporary_permission=False)
        binding=_make_chart_binding(manager,scene,route,station,front) if context is not None else None
        if (not simple or formal) and binding is None:continue
        if binding is not None:value['chart_binding']=binding
        return value
    return None


def current_departure_hold(manager,scene,value):
    """Validate a fixed WORLD cross-section after local route cropping."""
    if (not isinstance(value,dict) or value.get('schema')!='interplan-source-departure-hold-1'
            or any(key not in value for key in ('holding_front_world','holding_center_reference_world',
                'binding_segment','blockers','origin_frame_id','origin_time','modelled_staging_advance_m',
                'available_at_staging_m','full_curve_sha256'))):return None
    try:
        front_point=np.asarray(value['holding_front_world'],float)
        center_point=np.asarray(value['holding_center_reference_world'],float)
        segment=np.asarray(value['binding_segment'],float)
    except (TypeError,ValueError):return None
    if (front_point.shape!=(2,) or center_point.shape!=(2,) or segment.ndim!=2
            or segment.shape[1]!=2 or len(segment)<2
            or not np.isfinite(front_point).all() or not np.isfinite(center_point).all()
            or not np.isfinite(segment).all()):return None
    if isinstance(value.get('chart_binding'),dict):
        binding=value['chart_binding']
        if binding.get('policy_sha256')!=_policy_digest(manager):return None
        qualified=qualified_hold_chart(scene,value)
        if qualified is None:return None
        route=qualified['route_points'];es=qualified['ego_local_s']
        if _signature(_blockers(manager,scene,np.asarray(scene.route,float),qualified['ego_global_s']))!=value.get('blockers'):return None
        body=rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width)
        corner_s=project_polyline(body,route)[0]
        if np.min(corner_s)<=0. or np.max(corner_s)>=qualified['local_chart_end_s']:return None
        margin=float(qualified['front_local_s']-np.max(corner_s));center_margin=float(qualified['center_local_s']-es)
        precision=qualified['qualification_evidence']['coordinate_precision_m']
        past=min(margin,center_margin)<-precision;near=min(margin,center_margin)<=precision
        witness=stopping_budget_witness(manager,scene,value)
        source=manager._source(scene)
        if source is None:return None
        return dict(schema='interplan-source-departure-hold-1',frame_id=scene.frame_id,time=float(scene.time),
            origin_frame_id=value['origin_frame_id'],origin_time=value['origin_time'],
            holding_front_world=value['holding_front_world'],holding_center_reference_world=value['holding_center_reference_world'],
            front_margin_m=margin,center_margin_m=center_margin,past_holding_gate=bool(past),source_near_gate=bool(near),
            usable_for_staging=bool(not past and not near and witness['available']),current_stopping_witness=witness,
            source_lane_id=source[1],source_lane_ids=list(source[2]),obstacle_ids=[row['id'] for row in value['blockers']],
            modelled_staging_advance_m=value['modelled_staging_advance_m'],available_at_staging_m=value['available_at_staging_m'],
            full_curve_sha256=value['full_curve_sha256'],arming_stop_source_time=value.get('arming_stop_witness',{}).get('source_time'),
            arming_stop_policy=value.get('arming_stop_witness',{}).get('selected_policy'),
            chart_binding={'schema':_CHART_SCHEMA,'geometry_digest':binding['geometry_digest']},
            geometry_only=True,execution_or_traffic_certificate=False,temporary_permission=False)
    source=manager._source(scene)
    if (source is None or source[1]!=value.get('source_lane_id')
            or list(source[2])!=value.get('source_lane_ids')
            or list(scene.route_lane_ids)!=value.get('route_lane_ids')):return None
    route=np.asarray(scene.route,float);es=project_polyline(scene.ego.position,route,heading=scene.ego.heading)[0]
    if not LineString(route).is_simple or LineString(route).is_ring:return None
    if _signature(_blockers(manager,scene,route,es))!=value.get('blockers'):return None
    if not covers_at_coordinate_precision(LineString(route),LineString(segment)):return None
    gate=front_point
    station,_,heading=project_polyline(gate,route,previous_s=es,heading=scene.ego.heading,window=manager.p['lookahead_m'])
    delta=segment[-1]-segment[0]
    if math.cos(float(heading)-math.atan2(delta[1],delta[0]))<=0.:return None
    body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
    if not covers_at_coordinate_precision(source[3].intersection(scene.drivable),body):return None
    front=float(np.max(project_polyline(np.asarray(body.exterior.coords)[:4],route,previous_s=es,window=20.)[0]))
    scale=max(1.,float(np.max(np.abs(np.r_[gate,scene.ego.position]))))
    center_station=float(project_polyline(np.asarray(value['holding_center_reference_world']),route,
        previous_s=es,heading=scene.ego.heading,window=manager.p['lookahead_m'])[0])
    margin=float(station)-front;center_margin=center_station-float(es)
    past=min(margin,center_margin) < -16.*float(np.spacing(scale))
    return dict(schema='interplan-source-departure-hold-1',frame_id=scene.frame_id,time=float(scene.time),
        origin_frame_id=value['origin_frame_id'],origin_time=value['origin_time'],
        holding_front_world=value['holding_front_world'],front_margin_m=margin,past_holding_gate=bool(past),
        holding_center_reference_world=value['holding_center_reference_world'],center_margin_m=center_margin,
        source_lane_id=source[1],source_lane_ids=list(source[2]),
        obstacle_ids=[row['id'] for row in value['blockers']],modelled_staging_advance_m=value['modelled_staging_advance_m'],
        available_at_staging_m=value['available_at_staging_m'],full_curve_sha256=value['full_curve_sha256'],
        arming_stop_source_time=value.get('arming_stop_witness',{}).get('source_time'),
        arming_stop_policy=value.get('arming_stop_witness',{}).get('selected_policy'),
        geometry_only=True,execution_or_traffic_certificate=False,temporary_permission=False)


def stopping_budget_witness(manager,scene,value):
    """A causal original-controller stopping witness before pinning a gate.

    Only the real current scene reaches the execution kernel. Other actors'
    future motion is not certified here; the ordinary MPC still reviews it.
    """
    from .interplan_execution import forecast_from_reference,forecast_rear_reference,ExecutionCandidateError
    from .interplan_execution_constraints import braking_reference,zero_reference_stop_reserve
    model=scene.diagnostics.get('interplan_execution_model')
    if not isinstance(model,dict):return dict(available=False,reason='no_bound_official_execution_profile')
    dt=float(manager.config.get('mpc',{}).get('step_s',.1));mpc=manager.config.get('mpc',{})
    initial=np.r_[scene.ego.position,scene.ego.heading,np.linalg.norm(scene.ego.velocity)]
    # This wrapper checks the source/profile/hash identity before numerical
    # candidate failures can be treated as an unavailable stopping witness.
    forecast_from_reference(scene,np.repeat(initial[None,:],4,axis=0),manager.config,dt)
    actual=model['current_state'];profile=model['profile'];vehicle=actual['vehicle']
    rear=np.r_[actual['rear_axle_pose'],actual['rear_axle_velocity'][0],
        actual['rear_axle_acceleration'][0],actual['tire_steering_angle']]
    source=manager._source(scene)[3].intersection(scene.drivable)
    qualified=qualified_hold_chart(scene,value) if isinstance(value.get('chart_binding'),dict) else None
    if isinstance(value.get('chart_binding'),dict) and qualified is None:
        return dict(available=False,reason='current_occurrence_stopping_chart_unavailable')
    route=np.asarray(scene.route,float) if qualified is None else qualified['route_points']
    front_limit=(float(project_polyline(value['holding_front_world'],route,heading=scene.ego.heading)[0])
        if qualified is None else float(qualified['front_local_s']))
    center_limit=(float(project_polyline(value['holding_center_reference_world'],route,heading=scene.ego.heading)[0])
        if qualified is None else float(qualified['center_local_s']))
    tolerance=float(mpc.get('body_constraint_tolerance_m',.001));attempts=[]
    hold=max(3,int(mpc.get('horizon_steps',30)))+int(profile['tracker']['tracking_horizon'])
    maximum=-float(mpc.get('acceleration_min_mps2',-6.))
    service=min(maximum,float(manager.config.get('rules',{}).get('comfort_braking_mps2',3.)))
    for policy,braking,follow in (('service',service,True),('maximum',maximum,True),('heading',maximum,False)):
        reference=braking_reference(rear,route,vehicle,mpc,dt,braking,follow_lane=follow,hold_steps=hold)
        if not reference['reference_feasible']:
            attempts.append(dict(policy=policy,available=False,reason='reference_actuator_unreachable'));continue
        try:response=forecast_rear_reference(actual,reference['rear_poses'],profile,control_dt_s=dt)
        except ExecutionCandidateError:
            attempts.append(dict(policy=policy,available=False,reason='candidate_execution_numerically_unavailable'));continue
        states=np.asarray(response['states_world']);controlled=np.asarray(response['rear_states'])
        reserve=zero_reference_stop_reserve(controlled[-1],vehicle,profile,dt,reference_zero_verified=True)
        if not reserve['supported']:
            attempts.append(dict(policy=policy,available=False,reason='remaining_stop_not_certified'));continue
        extra=float(reserve['body_point_displacement_bound_m'])
        corners=np.asarray([rectangle_corners(row[:2],row[2],scene.ego.length,scene.ego.width) for row in states])
        corner_station=project_polyline(corners.reshape(-1,2),route)[0].reshape(len(states),4)
        front=corner_station.max(axis=1)
        center=project_polyline(states[:,:2],route)[0]
        front_margin=min(float(np.min(front_limit-front)),float(front_limit-front[-1]-extra))
        center_margin=min(float(np.min(center_limit-center)),float(center_limit-center[-1]-extra))
        final_body=Polygon(rectangle_corners(states[-1,:2],states[-1,2],scene.ego.length+2*extra,scene.ego.width+2*extra))
        if qualified is not None:
            residual_station=project_polyline(np.asarray(final_body.exterior.coords)[:4],route)[0]
            reference_rows=np.asarray(reference['rear_states'])
            reference_centers=reference_rows[:,:2]+float(vehicle['rear_axle_to_center_m'])*np.c_[np.cos(reference_rows[:,2]),np.sin(reference_rows[:,2])]
            reference_station=project_polyline(reference_centers,route)[0]
            all_station=np.r_[corner_station.ravel(),center,residual_station,reference_station]
            if np.min(all_station)<=0. or np.max(all_station)>=qualified['local_chart_end_s']:
                attempts.append(dict(policy=policy,available=False,reason='local_stopping_chart_coverage_exhausted'));continue
        road_ok=all(covers_at_coordinate_precision(source,Polygon(row)) for row in corners) and covers_at_coordinate_precision(source,final_body)
        beta=np.arctan(float(vehicle['rear_axle_to_center_m'])/float(vehicle['wheelbase_m'])*np.tan(controlled[:,5]))
        lateral=states[:,3]**2/float(vehicle['rear_axle_to_center_m'])*np.sin(beta)
        actuator=min(float(np.min(controlled[:,4]-float(mpc.get('acceleration_min_mps2',-6.)))),
            float(np.min(float(mpc.get('acceleration_max_mps2',3.))-controlled[:,4])),
            float(np.min(float(mpc.get('steering_abs_max_rad',.6))-np.abs(controlled[:,5]))),
            float(float(mpc.get('jerk_abs_max_mps3',8.))*dt-np.max(np.abs(np.diff(controlled[:,4])))),
            float(float(mpc.get('steering_rate_abs_max_radps',.8))*dt-np.max(np.abs(np.diff(controlled[:,5])))),
            float(float(mpc.get('lateral_acceleration_abs_max_mps2',4.89))-np.max(np.abs(lateral))))
        speed_ok=float(np.max(states[:,3]))<=float(scene.rules.get('speed_limit',33.3333333))+float(mpc.get('speed_numerical_tolerance_mps',1e-4))
        valid=bool(front_margin>=0. and center_margin>=0. and road_ok and actuator>=-tolerance and speed_ok
            and np.min(controlled[:,3])>=-1e-8)
        row=dict(policy=policy,available=valid,front_margin_m=front_margin,center_margin_m=center_margin,
            actuator_margin=actuator,source_body_covered=bool(road_ok),residual_body_displacement_m=extra,
            samples=len(states))
        attempts.append(row)
        if valid:return dict(available=True,reason=None,selected_policy=policy,attempts=attempts,
            source_frame_id=scene.frame_id,source_time=float(scene.time),
            execution_profile_sha256=model.get('profile_sha256'),
            scope='original_official_controller_conditional_source_stopping_witness;not_a_traffic_safety_certificate')
    return dict(available=False,reason='no_original_stop_policy_preserves_staging_budget',attempts=attempts)
