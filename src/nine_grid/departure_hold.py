"""Source-only staging space, never borrowing permission or a future state."""
from copy import copy
from dataclasses import replace
import hashlib
import math

import numpy as np
from shapely.geometry import LineString,Point,Polygon

from .geometry import (covers_at_coordinate_precision,polyline_lengths,
    project_polyline,rectangle_corners,sample_polyline)
from .quintic_reference import initial_lateral_state,spatial_samples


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
    from .borrowing_reference import _offset_world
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
    if not LineString(route).is_simple or LineString(route).is_ring:return None
    es,d,h=project_polyline(scene.ego.position,route,heading=scene.ego.heading)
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
            modelled=scene;path=np.asarray(proposal['traversal_points'],float)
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
            modelled=replace(scene,ego=replace(scene.ego,position=prefix[-1].copy(),heading=float(yaw[-1]),
                velocity=np.zeros(2),acceleration=np.zeros(2)),
                diagnostics={'previous_control':[0.,float(control[1])]})
            boundary=(float(dd[-1]),start[1]+start[2]*distance,start[2])
            try:
                path=manager._path_from_boundary(route,station,boundary,proposal['out_end_s'],
                    proposal['pass_s'],proposal['return_s'],proposal['offset_m'])
            except (ValueError,FloatingPointError):
                attempts.append(dict(advance_m=distance,accepted=False,reason='staging_curve_unavailable'))
                continue
        cap=manager._speed_cap(modelled,path)
        valid=cap is not None and manager._geometry_ok(modelled,path,allowed,group)
        attempts.append(dict(advance_m=distance,accepted=bool(valid),reason=None if valid else 'full_departure_curve_rejected'))
        if not valid:continue
        corners=rectangle_corners(modelled.ego.position,modelled.ego.heading,scene.ego.length,scene.ego.width)
        front=float(np.max(project_polyline(corners,route,previous_s=station,window=20.)[0]))
        arc=polyline_lengths(route)
        begin=max(0.,front-scene.ego.length);end=min(float(arc[-1]),front+scene.ego.length)
        segment=np.vstack((sample_polyline(route,begin),route[(arc>begin)&(arc<end)],sample_polyline(route,end)))
        return dict(schema='interplan-source-departure-hold-1',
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
    route=np.asarray(scene.route,float)
    front_limit=float(project_polyline(value['holding_front_world'],route,heading=scene.ego.heading)[0])
    center_limit=float(project_polyline(value['holding_center_reference_world'],route,heading=scene.ego.heading)[0])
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
        front=project_polyline(corners.reshape(-1,2),route)[0].reshape(len(states),4).max(axis=1)
        center=project_polyline(states[:,:2],route)[0]
        front_margin=min(float(np.min(front_limit-front)),float(front_limit-front[-1]-extra))
        center_margin=min(float(np.min(center_limit-center)),float(center_limit-center[-1]-extra))
        final_body=Polygon(rectangle_corners(states[-1,:2],states[-1,2],scene.ego.length+2*extra,scene.ego.width+2*extra))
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
