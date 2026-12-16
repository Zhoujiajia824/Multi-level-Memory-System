"""Current-source controller response constraints and terminal backup policy.

The published nominal trajectory is never replaced by its predicted response.
A terminal braking reference is a modelled contingency, not observed future.
"""
from __future__ import annotations

from copy import copy,deepcopy
from dataclasses import replace
import math
import numpy as np
import shapely
from shapely.geometry import Point,Polygon,LineString

from .geometry import (clean_polyline,polyline_lengths,project_polyline,wrap_angle,
                       world_to_ego,ego_to_world,covers_at_coordinate_precision,rectangle_corners)
from .stop_control import brake_acceleration_limit
from .following_channel import candidate_following_leads
from .realtime_solver import circle_gap,rectangle_gap
from .tracking_reserve import signed_body_road_clearance


def native_observed_moving_overlap(scene,actor,world_reference,*,clearance_m=0.,low_speed_mps=.3):
    """Current observed moving-lead obligation, never a future lane handoff."""
    from .geometry import sample_polyline
    route=np.asarray(world_reference,float)
    source_s,source_d,source_heading=project_polyline(scene.ego.position,route,heading=scene.ego.heading)
    station,offset,heading=project_polyline(actor.position,route,heading=actor.heading)
    speed=float(np.linalg.norm(actor.velocity));phi=float(actor.heading-heading)
    if (actor.kind=='static_obstacle' or speed<=low_speed_mps or station<=source_s
            or speed*math.cos(phi)<=abs(speed*math.sin(phi))):return False
    end=float(polyline_lengths(route)[-1]);residual=actor.position-sample_polyline(route,station)
    if station>=end-1e-7 and float(residual@np.array([math.cos(heading),math.sin(heading)]))>1e-7:return False
    own_phi=float(scene.ego.heading-source_heading)
    own_across=.5*(scene.ego.length*abs(math.sin(own_phi))+scene.ego.width*abs(math.cos(own_phi)))
    across=(actor.radius or actor.width/2) if actor.kind=='pedestrian' else .5*(actor.length*abs(math.sin(phi))+actor.width*abs(math.cos(phi)))
    return bool(abs(float(offset-source_d))<=across+own_across+float(clearance_m))


def native_candidate_following_candidates(states,ego_s,ego_d,reference_tangent,
        ego_length,ego_width,candidates,*,source_s,clearance_m=0.):
    """Admit candidate-body overlap without mutating source/cache evidence.

    This only supplements a verified native hard-following table. The source
    front and motion qualifications stay mandatory. Original eligible moving
    leads and actual-source moving-body overlaps stay eligible when a future
    candidate moves away; stationary release is still performed separately.
    Endpoint-uncovered actors cannot acquire a fabricated lead position: they
    enter only the separate conservative coverage obligation.
    """
    states=np.asarray(states,float);offset=np.asarray(ego_d,float)
    tangent=np.asarray(reference_tangent,float)
    own_axis=np.c_[np.cos(states[:,2]),np.sin(states[:,2])]
    cosine=np.einsum('ni,ni->n',own_axis,tangent)
    sine=own_axis[:,1]*tangent[:,0]-own_axis[:,0]*tangent[:,1]
    own_across=.5*(float(ego_length)*np.abs(sine)+float(ego_width)*np.abs(cosine))
    count=len(states);result=[]
    for candidate in candidates:
        def flags(name,default=False):
            value=np.asarray(candidate.get(name,np.full(count,default)))
            if value.shape!=(count,) or value.dtype.kind!='b':
                raise ValueError('Native following '+name+' must be explicit flags on the candidate grid')
            return value
        eligible=flags('eligible');motion=flags('motion_eligible');covered=flags('chart_covered')
        current_front=candidate.get('current_front',False)
        if not isinstance(current_front,(bool,np.bool_)):
            raise ValueError('Native following current_front must be source-bound boolean evidence')
        lateral_overlap=np.abs(np.asarray(candidate['actor_d'])-offset)<=np.asarray(candidate['across'])+own_across+float(clearance_m)
        extra=bool(current_front)&(np.asarray(candidate['actor_s'])>float(source_s))&motion&lateral_overlap
        observed_moving=candidate.get('observed_moving_overlap',False)
        if not isinstance(observed_moving,(bool,np.bool_)):
            raise ValueError('Native observed moving overlap must be source-bound boolean evidence')
        if observed_moving:extra|=bool(current_front)&(np.asarray(candidate['actor_s'])>float(source_s))&motion
        row=dict(candidate,eligible=eligible|(extra&covered))
        if 'coverage_eligible' in candidate:row['coverage_eligible']=flags('coverage_eligible')|extra
        result.append(row)
    return result


def verified_return_following_chart(scene):
    """Use only an observed, frozen native source chart for an early return.

    This is a following-coordinate choice, never new tracking geometry or a
    permission. A failed verification deliberately leaves the finite chart's
    coverage rows responsible for refusing an unsupported certificate.
    """
    contract=scene.diagnostics.get('interplan_borrowing',{})
    if not (isinstance(contract,dict) and contract.get('early_return') is True
            and contract.get('aborted_before_obstacle') is True and contract.get('already_committed') is True):
        return None,dict(policy='original_tracking_chart')
    evidence=dict(policy='registered_native_source_chart_for_early_return',verified=False)
    observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
    if (not isinstance(observed,dict) or observed.get('frame_id')!=scene.frame_id
            or observed.get('time')!=scene.time or not isinstance(observed.get('state'),dict)):
        return None,dict(evidence,reason='current_observed_registration_missing')
    registration=contract.get('registration');previous=observed['state'].get('registration')
    if (not isinstance(registration,dict) or not isinstance(previous,dict)
            or {key:value for key,value in registration.items() if key!='phase'}
                !={key:value for key,value in previous.items() if key!='phase'}):
        return None,dict(evidence,reason='frozen_registration_mismatch')
    from .borrowing_contract import borrowing_geometry
    try:geometry=borrowing_geometry(scene)
    except ValueError:return None,dict(evidence,reason='registered_native_geometry_invalid')
    if geometry is None:return None,dict(evidence,reason='registered_native_geometry_unavailable')
    ids=geometry['source_lane_ids'];lanes={lane.id:lane for lane in scene.lanes}
    if scene.ego.lane_id not in ids+geometry['allowed_added_lane_ids']:
        return None,dict(evidence,reason='actual_native_lane_not_in_registration')
    for first,second in zip(ids,ids[1:]):
        if (second not in lanes[first].successors
                or np.linalg.norm(lanes[first].center[-1]-lanes[second].center[0])>2.):
            return None,dict(evidence,reason='source_native_chain_not_directed_and_connected')
    route=geometry['source_route_points']
    if not covers_at_coordinate_precision(geometry['source_field_corridor'],LineString(route)):
        return None,dict(evidence,reason='source_chart_not_covered_by_named_native_source_faces')
    body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
    if not covers_at_coordinate_precision(geometry['corridor'],body):
        return None,dict(evidence,reason='actual_body_not_in_registered_native_corridor')
    station,_,heading=project_polyline(scene.ego.position,route,heading=scene.ego.heading)
    if math.cos(float(heading-scene.ego.heading))<=0.:
        return None,dict(evidence,reason='actual_body_heading_not_in_source_traversal_direction')
    return route,dict(evidence,verified=True,source_lane_ids=list(ids),
        maneuver_id=registration['maneuver_id'],source_route_unchanged=True,
        actual_source_station_m=float(station),tracking_or_permission_changed=False)


def verified_native_source_following_chart(scene,reference,origin,angle,context=None):
    """A source-bound physical following ruler, independent of future intent.

    Only the named public native chain is used. In particular an uncovered
    public-route tail is not extrapolated. A future semantic path or a partly
    straddling body cannot erase a currently overlapping native lead channel.
    This changes no soft cost, tracking reference, map domain, target or lane
    permission; stationary release still uses each candidate's whole body.
    """
    evidence=dict(policy='original_tracking_chart',native_source_verified=False)
    if scene.scenario!='interplan' or not isinstance(context,dict):
        return None,dict(evidence,reason='current_native_source_context_missing')
    if (context.get('frame_id')!=scene.frame_id or context.get('time')!=scene.time
            or context.get('source_lane_id')!=scene.ego.lane_id):
        return None,dict(evidence,reason='source_lane_follow_context_not_current')
    proposal=scene.diagnostics.get('interplan_borrowing_proposal')
    proposal_active=isinstance(proposal,dict) and (proposal.get('available') or proposal.get('active'))
    observed=scene.diagnostics.get('interplan_borrowing_observed_state')
    native=(observed.get('state') if isinstance(observed,dict)
        and observed.get('frame_id')==scene.frame_id
        and isinstance(observed.get('time'),(int,float)) and not isinstance(observed.get('time'),bool)
        and observed['time']==scene.time else None)
    def valid_time(value):
        return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    for key in ('interplan_borrowing','interplan_borrowing_proposal'):
        borrowing=scene.diagnostics.get(key)
        if isinstance(borrowing,dict) and (borrowing.get('registration') or borrowing.get('available') or borrowing.get('active')):
            registration=borrowing.get('registration')
            # The SDK retains terminal registrations for audit. A completed
            # return and an observed cancellation BEFORE physical borrowing
            # are distinct terminal proofs, never an active following chart.
            if (key=='interplan_borrowing' and not proposal_active
                    and borrowing.get('active') is False
                    and not borrowing.get('available')
                    and isinstance(native,dict) and native.get('active') is False
                    and native.get('phase')==borrowing.get('phase')
                    and ((borrowing.get('phase')=='completed'
                          and borrowing.get('observed_return_complete') is True
                          and native.get('observed_return_complete') is True)
                         or (borrowing.get('phase')=='cancelled'
                          and borrowing.get('cancelled_before_borrow') is True
                          and native.get('cancelled_before_borrow') is True
                          and borrowing.get('observed_return_complete') is False
                          and native.get('observed_return_complete') is False))
                    and isinstance(registration,dict)
                    and registration.get('schema')=='interplan-temporary-borrowing-1'
                    and isinstance(registration.get('maneuver_id'),str) and registration['maneuver_id']
                    and native.get('registration')==registration
                    and valid_time(borrowing.get('completion_time')) and valid_time(native.get('completion_time'))
                    and borrowing['completion_time']==native['completion_time']
                    and valid_time(registration.get('source_time'))
                    and registration['source_time']<=borrowing['completion_time']<=scene.time):
                continue
            return None,dict(evidence,reason='reviewed_borrowing_chart_kept')
    ids=scene.route_lane_ids;lanes={lane.id:lane for lane in scene.lanes}
    if (not isinstance(ids,list) or not ids or len(set(ids))!=len(ids)
            or scene.ego.lane_id not in ids or any(key not in lanes for key in ids)):
        return None,dict(evidence,reason='public_native_source_chain_unavailable')
    for first,second in zip(ids,ids[1:]):
        if (second not in lanes[first].successors
                or np.linalg.norm(lanes[first].center[-1]-lanes[second].center[0])>2.):
            return None,dict(evidence,reason='public_native_source_chain_not_connected')
    faces=[Polygon(lanes[key].polygon) for key in ids]
    if (scene.drivable is None or not scene.drivable.is_valid or scene.drivable.is_empty
            or any(not face.is_valid or face.is_empty for face in faces)):
        return None,dict(evidence,reason='public_native_source_geometry_invalid')
    try:source=shapely.union_all(faces).intersection(scene.drivable)
    except shapely.errors.GEOSException:
        return None,dict(evidence,reason='public_native_source_overlay_unverified')
    route=clean_polyline(np.vstack([lanes[key].center for key in ids]))
    native_line=LineString(route)
    if native_line.is_ring or not native_line.is_simple:
        return None,dict(evidence,reason='native_source_chart_repeats_or_intersects')
    if not covers_at_coordinate_precision(source,native_line):
        return None,dict(evidence,reason='native_source_chart_not_covered')
    if not covers_at_coordinate_precision(Polygon(lanes[scene.ego.lane_id].polygon),Point(scene.ego.position)):
        return None,dict(evidence,reason='actual_center_not_in_current_native_source_face')
    body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
    if not body.intersects(source) or body.intersection(source).area<=0.:
        return None,dict(evidence,reason='actual_body_not_overlapping_native_source_faces')
    _,_,heading=project_polyline(scene.ego.position,route,heading=scene.ego.heading)
    if math.cos(float(heading-scene.ego.heading))<=0.:
        return None,dict(evidence,reason='actual_heading_not_native_source_direction')
    return route,dict(policy='verified_current_native_source_lane_chart',native_source_verified=True,
        source_frame_id=scene.frame_id,source_time=float(scene.time),source_lane_id=scene.ego.lane_id,
        source_lane_ids=list(ids),goal_target_lane_id=context.get('goal_target_lane_id'),source='named_public_native_centrelines_only',
        current_body_wholly_in_source=covers_at_coordinate_precision(source,body),
        tracking_source_covered=covers_at_coordinate_precision(source,LineString(ego_to_world(reference,origin,angle))),
        authority='current_native_association_and_body_overlap;not_future_goal_or_tracking',
        actual_body_overlap_is_not_lane_change_or_opposing_permission=True,
        tracking_soft_cost_or_permission_changed=False,public_route_tail_not_extrapolated=True)


def braking_reference(terminal_rear,guide_world,vehicle,mpc,step_s,braking,*,
                      follow_lane=True,hold_steps=30,horizon_steps=None,anchor_s=None):
    """Build a jerk/rate bounded physical reference from a predicted rear state.

    This is the same service/max-braking policy family as the core fallback,
    starting at the controller's modelled terminal state. Stopping is reached
    with the existing nonnegative-speed/jerk release envelope, not a velocity
    jump to zero. Map/actor legality belongs to the caller's hard constraints.
    """
    state=np.asarray(terminal_rear,float).copy()
    if state.shape!=(6,) or not np.isfinite(state).all():
        raise ValueError('Terminal controller state must be finite rear [x,y,yaw,u,a,delta]')
    dt=float(step_s);wb=float(vehicle['wheelbase_m']);rear=float(vehicle['rear_axle_to_center_m'])
    if dt<=0. or wb<=0. or rear<=0. or braking<=0.:
        raise ValueError('Braking reference requires positive physical parameters')
    guide=clean_polyline(guide_world);arc=polyline_lengths(guide)
    tangent=np.unwrap(np.arctan2(np.gradient(guide[:,1]),np.gradient(guide[:,0])))
    curvature=np.gradient(tangent,np.maximum.accumulate(arc+np.arange(len(arc))*1e-9))
    min_a=float(mpc.get('acceleration_min_mps2',-6.));max_a=float(mpc.get('acceleration_max_mps2',3.))
    max_delta=float(mpc.get('steering_abs_max_rad',.6));jerk=float(mpc.get('jerk_abs_max_mps3',8.))
    rate=float(mpc.get('steering_rate_abs_max_radps',.8));substeps=int(mpc.get('physics_substeps',5))
    # A finite construction bound comes from the physical speed/deceleration
    # and actuator ramp, with a full controller/reference horizon held at stop.
    max_steps=(int(horizon_steps) if horizon_steps is not None else
        int(math.ceil((max(0.,state[3])/min(braking,-min_a)
             +(abs(state[4])+min(braking,-min_a))/jerk+2.*dt)/dt))+int(hold_steps)+2)
    if max_steps<1 or substeps<1 or hold_steps<1:
        raise ValueError('Braking reference time grid must be positive')
    rows=[state.copy()];violations=[];stopped_at=None
    previous_s=anchor_s
    for index in range(max_steps):
        x,y,yaw,u,last_a,last_delta=state
        if u< -1e-8:
            violations.append('negative_rear_speed')
        if u<=1e-10 and abs(last_a)<=jerk*dt+1e-9:
            acceleration=0.;desired_delta=last_delta
            if stopped_at is None:stopped_at=index
        else:
            release=brake_acceleration_limit(max(0.,u),dt,jerk)
            lower=max(min_a,last_a-jerk*dt,-release)
            upper=min(max_a,last_a+jerk*dt)
            if lower>upper+1e-9:
                violations.append('infeasible_observed_braking_release')
                acceleration=float(np.clip(upper,max(min_a,-release),max_a))
            else:
                acceleration=float(np.clip(-min(braking,-min_a),lower,upper))
            desired_delta=0.
            if follow_lane:
                center=np.array([x+rear*math.cos(yaw),y+rear*math.sin(yaw)])
                station,offset,_=project_polyline(center,guide,previous_s=previous_s,heading=yaw,
                    window=max(10.,3.*max(0.,u)*dt+5.))
                previous_s=station
                kappa=float(np.interp(station,arc,curvature))
                feed=math.atan(wb*kappa/math.sqrt(max(.01,1.-(rear*kappa)**2)))
                desired_heading=float(np.interp(station,arc,tangent))-math.atan(rear/wb*math.tan(feed))
                desired_delta=feed+1.2*float(wrap_angle(desired_heading-yaw))-.3*math.atan(offset/max(u,2.))
        delta=float(np.clip(desired_delta,max(-max_delta,last_delta-rate*dt),min(max_delta,last_delta+rate*dt)))
        if (abs(acceleration-last_a)>jerk*dt+1e-8 or abs(delta-last_delta)>rate*dt+1e-8
                or acceleration<min_a-1e-8 or acceleration>max_a+1e-8):
            violations.append('reference_actuator_transition')
        # Rear-axle kinematics with the same explicit physical substep policy.
        step=dt/substeps
        for _ in range(substeps):
            x+=u*math.cos(yaw)*step;y+=u*math.sin(yaw)*step
            yaw+=u*math.tan(delta)/wb*step;u+=acceleration*step
        if abs(u)<=1e-10:u=0.
        state=np.array([x,y,yaw,u,acceleration,delta]);rows.append(state)
        if horizon_steps is None and stopped_at is not None and index+1-stopped_at>=hold_steps:
            break
    rows=np.asarray(rows)
    if stopped_at is None:violations.append('reference_did_not_reach_stop')
    return dict(rear_states=rows,rear_poses=rows[:,:3],times=np.arange(len(rows))*dt,
        reference_feasible=not violations,reasons=list(dict.fromkeys(violations)),
        stop_step=stopped_at,policy='lane_braking' if follow_lane else 'heading_braking',
        braking_mps2=float(braking),hold_steps=int(hold_steps),
        state_origin='modelled_controlled_terminal_not_observed_future')


def zero_reference_stop_reserve(rear_state,vehicle,profile,step_s,*,reference_zero_verified):
    """Exact remaining rear travel for a proven stable zero-reference P stop.

    No capped v/gain approximation: acceleration lag is part of the state.
    A positive fitted reference, LQR branch, reversal or nonmonotone speed is
    unsupported here and must first be previewed by the complete controller.
    """
    if reference_zero_verified is not True:
        return dict(supported=False,reason='zero_fitted_reference_not_proven')
    state=np.asarray(rear_state,float)
    if state.shape!=(6,) or not np.isfinite(state).all():
        raise ValueError('Remaining stop state must be finite rear [x,y,yaw,u,a,delta]')
    tracker=profile['tracker'];motion=profile['motion_model']
    gain=float(tracker['stopping_proportional_gain']);threshold=float(tracker['stopping_velocity'])
    tau=float(motion['accel_time_constant']);dt=float(step_s)
    u,a,delta=map(float,state[3:])
    if gain<=0. or tau<0. or dt<=0. or u<0. or u>threshold:
        return dict(supported=False,reason='not_inside_nonnegative_P_stop_branch')
    alpha=dt/(dt+tau);r=1.-alpha
    matrix=np.array([[1.-dt*alpha*gain,dt*r],[-alpha*gain,r]])
    roots=np.linalg.eigvals(matrix)
    if np.max(np.abs(roots.imag))>1e-12:
        return dict(supported=False,reason='oscillating_stop_response')
    slow,fast=sorted(map(float,roots.real),reverse=True)
    if not 0.<=fast<slow<1.:
        return dict(supported=False,reason='nonpositive_or_unstable_stop_response')
    next_u=float((matrix@np.array([u,a]))[0])
    slow_coefficient=(next_u-fast*u)/(slow-fast)
    if slow_coefficient<0. or next_u<0. or next_u>u:
        return dict(supported=False,reason='stop_speed_not_proven_nonnegative_monotone')
    travel=(u+tau*a)/gain
    if travel<0. or not math.isfinite(travel):
        return dict(supported=False,reason='invalid_filtered_remaining_travel')
    curvature=math.tan(delta)/float(vehicle['wheelbase_m'])
    radius=math.hypot(float(vehicle['rear_axle_to_center_m'])+float(vehicle['length_m'])/2.,
                      float(vehicle['width_m'])/2.)
    displacement=travel+2.*radius*math.sin(min(math.pi,abs(curvature)*travel)/2.)
    acceleration_bound=max(abs(a),gain*u)
    return dict(supported=True,reason=None,rear_distance_bound_m=float(travel),
        body_point_displacement_bound_m=float(displacement),held_steering_rad=delta,
        yaw_change_bound_rad=float(abs(curvature)*travel),acceleration_abs_bound_mps2=acceleration_bound,
        jerk_abs_bound_mps3=2.*alpha*acceleration_bound/dt,
        proof='positive_stable_two_state_P_filter;nonnegative_monotone_speed;Euler_x+(u+tau*a)/gain_invariant',
        fixed_reference='explicit_new_constant_stop_pose_reference;not_original_reference_extension')


class ExecutionResponseConstraints:
    """Extra hard rows for the unchanged officially tracked reference.

    Constraint minima aggregate all sampled states, not a reduced trajectory.
    The active minimum supplies a piecewise derivative; every line-search
    candidate is recomputed against every sample before it can be accepted.
    """
    def __init__(self,*,scene,config,origin,angle,step_s,substeps,road,boundary,
                 potential_geometry,reference,global_reference,guide_world,
                 following_candidates,predictions,physical_lines,body_vertices,
                 clearance,follow_gap,stop_local,max_speed,borrowing=None,following_context=None,
                 departure_center_local=None):
        self.scene=scene;self.config=config;self.origin=origin;self.angle=angle
        self.dt=step_s;self.substeps=substeps;self.road=road;self.boundary=boundary
        self.potential=potential_geometry;self.reference=reference;self.navigation=global_reference
        self.guide=guide_world;self.following=following_candidates;self.predictions=predictions
        self.lines=physical_lines;self.vertices=body_vertices;self.clearance=clearance
        self.follow_gap=follow_gap;self.stop_local=stop_local;self.max_speed=max_speed
        self.borrowing=borrowing
        self.mpc=config.get('mpc',{});self.sample_cache={};self.follow_cache={}
        self.departure_center_local=departure_center_local
        if departure_center_local is not None:
            if (isinstance(departure_center_local,(bool,np.bool_))
                    or not isinstance(departure_center_local,(int,float,np.integer,np.floating))
                    or not math.isfinite(float(departure_center_local))):
                raise ValueError('Source departure centre budget must be a finite local station')
            chart=np.asarray(global_reference,float)
            if (chart.ndim!=2 or chart.shape[1]!=2 or len(chart)<2 or not np.isfinite(chart).all()
                    or polyline_lengths(chart)[-1]<=0.
                    or not 0.<=float(departure_center_local)<=float(polyline_lengths(chart)[-1])):
                raise ValueError('Source departure centre budget lacks a verified finite navigation chart')
            self.departure_center_local=float(departure_center_local)
            self.departure_center_chart_supported=bool(LineString(chart).is_simple)
        required=config.get('interplan',{}).get('require_execution_model',False)
        if type(required) is not bool:raise ValueError('require_execution_model must be boolean')
        from .interplan_contract_status import registered_contract_status
        contract=borrowing.get('contract') if isinstance(borrowing,dict) else None
        def registration_hint(value):
            return isinstance(value,dict) and (bool(value.get('registration')) or any(
                value.get(key) is True for key in ('active','committed','already_committed','available')))
        hinted=any(registration_hint(value) for value in (contract,
            scene.diagnostics.get('interplan_borrowing'),scene.diagnostics.get('interplan_borrowing_proposal')))
        strict=(required and config.get('interplan',{}).get('temporary_oncoming_borrowing',{}).get('enabled') is True
            or 'interplan_borrowing_observed_state' in scene.diagnostics or hinted)
        self.source_contract_status=registered_contract_status(scene,contract=contract,require_source_bound=bool(strict))
        self.registered_execution_forbidden=self.source_contract_status['normal_execution_forbidden']
        self._registered_contract_evidence=bool(self.source_contract_status['maneuver_id'] or self.registered_execution_forbidden)
        model=scene.diagnostics.get('interplan_execution_model')
        self.enabled=model is not None
        if not self.enabled:
            if required:raise ValueError('Official interPlan execution model is required for this source')
            self.status=dict(enabled=False,status='not_bound',official_execution_validated=False,
                reason='independent_core_input_not_bound_to_official_controller')
            if self._registered_contract_evidence:self.status['source_contract_status']=deepcopy(self.source_contract_status)
            return
        from .interplan_execution import forecast_from_reference,forecast_rear_reference,validate_execution_profile
        self.forecast=forecast_from_reference;self.preview=forecast_rear_reference
        if not isinstance(model,dict):raise ValueError('Official execution binding must be a mapping')
        self.profile=validate_execution_profile(model.get('profile'))
        self.actual=deepcopy(model.get('current_state'))
        if not isinstance(self.actual,dict) or not isinstance(self.actual.get('vehicle'),dict):
            raise ValueError('Official execution current rear state/vehicle are missing')
        self.vehicle=self.actual['vehicle']
        self.scene=replace(scene,diagnostics={**scene.diagnostics,
            'interplan_execution_model':deepcopy(model)})
        # Validate identity/parameters before treating later candidate failures
        # as ordinary infeasibility. This probe is a reference signal only.
        initial=np.r_[scene.ego.position,scene.ego.heading,np.linalg.norm(scene.ego.velocity)]
        self.forecast(scene,np.repeat(initial[None,:],4,axis=0),config,step_s)
        following_chart,self.following_chart_evidence=verified_return_following_chart(self.scene)
        if following_chart is None and self.following_chart_evidence.get('policy')=='original_tracking_chart':
            following_chart,self.following_chart_evidence=verified_native_source_following_chart(
                self.scene,reference,origin,angle,following_context)
        if following_chart is not None:self.reference=world_to_ego(following_chart,origin,angle)
        self.status=dict(enabled=True,status='source_bound',official_execution_validated=False,
            source_frame_id=scene.frame_id,source_time=float(scene.time),
            scope='conditional_controller_forecast_and_terminal_braking_contingency;not_observed_future')
        if self._registered_contract_evidence:self.status['source_contract_status']=deepcopy(self.source_contract_status)

    @staticmethod
    def _known_stationary(actor):
        if actor.kind=='static_obstacle':return True
        rows=[value for value in actor.history if 'time' in value and 'velocity' in value]
        return bool(actor.kind in ('vehicle','bicycle') and np.linalg.norm(actor.velocity)<=.3
            and len(rows)>=3 and rows[-1]['time']-rows[0]['time']>=.8
            and all(np.linalg.norm(value['velocity'])<=.3 for value in rows))

    def _local(self,world):
        result=np.asarray(world,float).copy();result[:,:2]=world_to_ego(result[:,:2],self.origin,self.angle)
        result[:,2]-=self.angle
        return result

    def _dense(self,forecast,offset=0.):
        rear=np.asarray(forecast['rear_states'],float);nodes=np.asarray(forecast['times'],float)
        times=np.arange((len(rear)-1)*self.substeps+1)*self.dt/self.substeps
        pose=np.column_stack([np.interp(times,nodes,rear[:,axis] if axis!=2 else np.unwrap(rear[:,2])) for axis in range(3)])
        center=pose.copy();radius=float(self.vehicle['rear_axle_to_center_m'])
        center[:,:2]+=radius*np.c_[np.cos(center[:,2]),np.sin(center[:,2])]
        speed=np.interp(times,nodes,np.asarray(forecast['states_world'])[:,3])
        return self._local(np.c_[center,speed]),times+offset

    def _samples(self,times):
        key=np.asarray(times,float).tobytes()
        if key in self.sample_cache:return self.sample_cache[key]
        result={};horizon=float(self.predictions.times[-1])
        for identity,trajectory in self.predictions.trajectories.items():
            values=np.asarray(trajectory,float);heading=np.unwrap(values[:,2])
            sample=np.column_stack([np.interp(times,self.predictions.times,
                heading if axis==2 else values[:,axis]) for axis in range(4)])
            beyond=times>horizon
            sample[beyond,:2]=values[-1,:2]+(times[beyond]-horizon)[:,None]*values[-1,3]*np.array(
                [math.cos(heading[-1]),math.sin(heading[-1])])
            sample[:,:2]=world_to_ego(sample[:,:2],self.origin,self.angle);sample[:,2]-=self.angle
            result[identity]=sample
        if len(self.sample_cache)>=8:self.sample_cache.pop(next(iter(self.sample_cache)))
        self.sample_cache[key]=result
        return result

    def _follow(self,states,samples,length,width,times):
        s,d,tangent=project_polyline(states[:,:2],self.reference)
        tangents=np.c_[np.cos(tangent),np.sin(tangent)]
        from .geometry import sample_polyline
        key=(np.asarray(times).tobytes(),float(width),self.nominal_horizon)
        candidates=self.follow_cache.get(key)
        if candidates is None:
            candidates=[]
            chart_end=float(polyline_lengths(self.reference)[-1])
            source_s=float(project_polyline(np.zeros(2),self.reference)[0])
            low_speed=float(self.config.get('prediction',{}).get('low_speed_mps',.3))
            for previous in self.following:
                actor=self.predictions.actors[previous['id']];sample=samples[actor.id]
                station,actor_d,heading=project_polyline(sample[:,:2],self.reference)
                actor_foot=sample_polyline(self.reference,station)
                sample_offset=np.linalg.norm(sample[:,:2]-actor_foot,axis=1)
                forward_residual=np.einsum('ni,ni->n',sample[:,:2]-actor_foot,
                    np.c_[np.cos(heading),np.sin(heading)])
                forward_uncovered=(station>=chart_end-1e-7)&(forward_residual>1e-7)
                phi=sample[:,2]-heading
                along=actor.length/2*np.abs(np.cos(phi))+actor.width/2*np.abs(np.sin(phi))
                across=actor.length/2*np.abs(np.sin(phi))+actor.width/2*np.abs(np.cos(phi))
                longitudinal=sample[:,3]*np.cos(phi);lateral=sample[:,3]*np.sin(phi)
                stationary=(sample[:,3]<=low_speed)|(actor.kind=='static_obstacle')
                stationary=stationary.copy();stationary[0]=bool(np.asarray(previous['stationary'])[0])
                # Terminal stopping retains the ORIGINAL lead-braking
                # assumption. It does not invent indefinite CV safety for a
                # moving front/rear/crossing entity beyond the P horizon.
                beyond=times>self.nominal_horizon+1e-8
                if np.any(beyond):
                    anchor_sample=self._samples(np.array([self.nominal_horizon]))[actor.id][0]
                    anchor_s,anchor_d,anchor_heading=project_polyline(anchor_sample[:2],self.reference)
                    # At a short return-path endpoint, signed lateral d alone
                    # loses an arbitrarily large longitudinal residual. Keep
                    # the SAME physical coverage check used inside the P
                    # horizon; a distant actor cannot teleport to the endpoint
                    # merely because the contingency time crossed 3 seconds.
                    anchor_offset=float(np.linalg.norm(anchor_sample[:2]-sample_polyline(self.reference,anchor_s)))
                    phi0=anchor_sample[2]-anchor_heading
                    initial_speed=max(0.,float(anchor_sample[3]*math.cos(phi0)))
                    brake=float(self.mpc.get('terminal_braking_mps2',4.))
                    elapsed=np.minimum(times[beyond]-self.nominal_horizon,initial_speed/brake)
                    station=station.copy();actor_d=actor_d.copy();along=along.copy();across=across.copy()
                    longitudinal=longitudinal.copy();lateral=lateral.copy()
                    station[beyond]=anchor_s+initial_speed*elapsed-.5*brake*elapsed**2
                    actor_d[beyond]=anchor_d
                    along[beyond]=actor.length/2*abs(math.cos(phi0))+actor.width/2*abs(math.sin(phi0))
                    across[beyond]=actor.length/2*abs(math.sin(phi0))+actor.width/2*abs(math.cos(phi0))
                    longitudinal[beyond]=np.maximum(0.,initial_speed-brake*(times[beyond]-self.nominal_horizon))
                    lateral[beyond]=0.
                    stationary[beyond]=longitudinal[beyond]<=low_speed
                    sample_offset[beyond]=anchor_offset
                    anchor_residual=float((anchor_sample[:2]-sample_polyline(self.reference,anchor_s))@
                        np.array([math.cos(anchor_heading),math.sin(anchor_heading)]))
                    forward_uncovered[beyond]=bool(anchor_s>=chart_end-1e-7 and anchor_residual>1e-7)|(station[beyond]>chart_end+1e-7)
                # This flag is source evidence, never a newly observed stop
                # obtained by extrapolating the modelled lead.
                stationary[0]=bool(np.asarray(previous['stationary'])[0])
                eligible=(sample_offset<=across+width/2+self.clearance)
                motion_eligible=stationary|(longitudinal>np.abs(lateral))
                eligible&=(station>source_s)&motion_eligible
                if self.following_chart_evidence.get('native_source_verified') is True:
                    eligible&=~forward_uncovered
                coverage_eligible=(np.abs(actor_d)<=across+width/2+self.clearance)
                coverage_eligible&=(station>source_s)&motion_eligible
                current_front=previous.get('current_front')
                if current_front is None:
                    observed_position=world_to_ego(np.asarray(actor.position)[None,:],self.origin,self.angle)[0]
                    current_front=bool(project_polyline(observed_position,self.reference)[0]>source_s)
                candidates.append(dict(id=actor.id,actor_s=station,actor_d=actor_d,along=along,across=across,
                    eligible=eligible,stationary=stationary,speed=np.maximum(0.,longitudinal),
                    current_front=bool(current_front),motion_eligible=motion_eligible,chart_covered=~forward_uncovered,
                    forward_uncovered=forward_uncovered,coverage_eligible=coverage_eligible,
                    coverage_rear_lower_bound=np.minimum(station-along,chart_end),
                    observed_moving_overlap=(native_observed_moving_overlap(self.scene,actor,
                        ego_to_world(self.reference,self.origin,self.angle),clearance_m=self.clearance,low_speed_mps=low_speed)
                        if self.following_chart_evidence.get('native_source_verified') is True else False)))
            if len(self.follow_cache)>=8:self.follow_cache.pop(next(iter(self.follow_cache)))
            self.follow_cache[key]=candidates
        if self.following_chart_evidence.get('native_source_verified') is True:
            source_s=float(project_polyline(np.zeros(2),self.reference)[0])
            candidates=native_candidate_following_candidates(states,s,d,tangents,length,width,candidates,
                source_s=source_s,clearance_m=self.clearance)
        leads=candidate_following_leads(states,s,d,tangents,length,width,candidates,clearance_m=self.clearance)
        vertices=self.vertices(states,length,width)
        corners=vertices.reshape(-1,2)
        corner_s,_,corner_heading=project_polyline(corners,self.reference)
        front=corner_s.reshape(len(states),4).max(axis=1)
        # Arc length clamps at an endpoint. Preserve the actual positive
        # longitudinal residual there: neither the centre nor any body corner
        # may be treated as covered after it left this finite front chart.
        end=float(polyline_lengths(self.reference)[-1])
        centre_residual=np.einsum('ni,ni->n',states[:,:2]-sample_polyline(self.reference,s),tangents)
        corner_tangent=np.c_[np.cos(corner_heading),np.sin(corner_heading)]
        corner_residual=np.einsum('ni,ni->n',corners-sample_polyline(self.reference,corner_s),corner_tangent)
        centre_coverage=end-s-np.maximum(0.,centre_residual)
        corner_coverage=(end-corner_s-np.maximum(0.,corner_residual)).reshape(len(states),4).min(axis=1)
        leads['reference_forward_coverage']=np.minimum(centre_coverage,corner_coverage)
        actor_coverage=np.full(len(states),1e6)
        phi=states[:,2]-tangent
        own_along=.5*(length*np.abs(np.cos(phi))+width*np.abs(np.sin(phi)))
        own_across=.5*(length*np.abs(np.sin(phi))+width*np.abs(np.cos(phi)))
        for candidate in candidates:
            lateral_clear=np.abs(candidate['actor_d']-d)>candidate['across']+own_across+self.clearance
            behind=candidate['actor_s']+candidate['along']<s-own_along-self.clearance
            released=bool(candidate['stationary'][0])&candidate['stationary']&(lateral_clear|behind)
            unsupported=candidate['coverage_eligible']&candidate['forward_uncovered']&~released
            # This is an explicit conservative coverage bound, not a phantom
            # actor at the endpoint. A partially covered long front vehicle
            # cannot evade 2m simply because its centre is beyond the chart.
            actor_coverage=np.minimum(actor_coverage,np.where(unsupported,
                candidate['coverage_rear_lower_bound']-front-self.follow_gap,1e6))
        leads['reference_actor_coverage']=actor_coverage
        gap=leads['lead_rear']-front-self.follow_gap
        return np.where(np.isfinite(gap),gap,1e6),leads

    def _departure_center_margins(self,states,body_extra=0.):
        from .geometry import sample_polyline
        station,_,heading=project_polyline(states[:,:2],self.navigation)
        tangent=np.c_[np.cos(heading),np.sin(heading)]
        residual=np.einsum('ni,ni->n',states[:,:2]-sample_polyline(self.navigation,station),tangent)
        end=float(polyline_lengths(self.navigation)[-1])
        coverage=np.minimum(station+np.minimum(residual,0.),end-station-np.maximum(residual,0.))-body_extra
        raw=self.departure_center_local-station-body_extra
        return raw,coverage

    def _geometry(self,states,times,*,follow_terminal_only=False,body_extra=0.,static_only=False,diagnostic=None):
        length=float(self.vehicle['length_m'])+2*body_extra;width=float(self.vehicle['width_m'])+2*body_extra
        polygons=shapely.polygons(self.vertices(states,length,width));samples=self._samples(times)
        groups=dict(road=signed_body_road_clearance(polygons,self.road,self.boundary),
            domain=self.potential.domain_clearance(states[:,:2])[0]-body_extra)
        if self.registered_execution_forbidden:
            # Expiry cannot certify execution, even when the physical response
            # is useful for minimum-risk braking inside the retained corridor.
            groups['registered_return_contract']=np.full(len(states),-1.)
        if self.departure_center_local is not None:
            raw,coverage=self._departure_center_margins(states,body_extra)
            tolerance=float(self.mpc.get('body_constraint_tolerance_m',.001))
            groups['departure_center']=raw-tolerance
            groups['departure_center_reference_coverage']=coverage-tolerance
            if diagnostic is not None:
                diagnostic['source_departure_center']=dict(raw_minimum_m=float(np.min(raw)),
                    reference_coverage_minimum_m=float(np.min(coverage)),tolerance_compensation_m=tolerance,
                    analytic_remaining_displacement_bound_m=float(body_extra),temporary_permission=False)
        for identity,sample in samples.items():
            actor=self.predictions.actors[identity]
            stationary=self._known_stationary(actor)
            if static_only and not stationary:continue
            gap=(circle_gap(states,sample[:,:2],actor.radius or actor.width/2,length,width)[0] if actor.kind=='pedestrian'
                else rectangle_gap(states,sample,length,width,actor.length,actor.width)[0])
            unsupported=(times>float(self.predictions.times[-1])+1e-8)&(not stationary)
            if diagnostic is not None and np.any(unsupported):
                diagnostic.setdefault('not_evaluated_beyond_prediction_horizon',[]).append(identity)
                hits=np.flatnonzero(unsupported&(gap<0.))
                if len(hits):diagnostic.setdefault('diagnostic_terminal_CV_contacts',[]).append(
                    dict(actor_id=identity,time_s=float(times[int(hits[0])]),
                         assumption='terminal_CV_diagnostic_only_not_a_new_hard_safety_standard'))
            groups['actor:'+identity]=np.where(unsupported,1e6,gap-self.clearance)
        for number,item in enumerate(self.lines.values()):
            distance=np.asarray(shapely.distance(polygons,item['geometry']),float)
            contact=distance<=1e-8;signed=distance.copy()
            if np.any(contact):
                nearest=shapely.get_coordinates(shapely.get_point(shapely.shortest_line(
                    item['geometry'],shapely.points(states[:,:2])),0))
                offset=states[:,:2]-nearest;depth=np.linalg.norm(offset,axis=1)
                normal=offset/np.maximum(depth[:,None],1e-10)
                c,s=np.cos(states[:,2]),np.sin(states[:,2])
                along=normal[:,0]*c+normal[:,1]*s;across=-normal[:,0]*s+normal[:,1]*c
                support=length/2*np.abs(along)+width/2*np.abs(across)
                signed[contact]=np.minimum(depth[contact]-support[contact],0.)
            # The same signed body support used by nominal constraints gives
            # a correction direction while a line passes through the body.
            groups['line:'+str(number)]=signed-self.clearance
        if self.stop_local is not None:
            corners=self.vertices(states,length,width)
            front=project_polyline(corners.reshape(-1,2),self.navigation)[0].reshape(len(states),4).max(axis=1)
            groups['stop_line']=self.stop_local-front
        if self.following:
            gap,leads=self._follow(states,samples,length,width,times)
            if follow_terminal_only:gap[:-1]=1e6
            groups['following_stop']=gap
            groups['following_reference_forward_coverage']=leads['reference_forward_coverage']
            groups['following_reference_actor_coverage']=leads['reference_actor_coverage']
        return groups

    def _actuators(self,forecast):
        rear=np.asarray(forecast['rear_states']);center=np.asarray(forecast['states_world'])
        acceleration=rear[1:,4];delta=rear[1:,5]
        max_a=float(self.mpc.get('acceleration_max_mps2',3.));min_a=float(self.mpc.get('acceleration_min_mps2',-6.))
        max_delta=float(self.mpc.get('steering_abs_max_rad',.6));jerk=float(self.mpc.get('jerk_abs_max_mps3',8.))
        rate=float(self.mpc.get('steering_rate_abs_max_radps',.8));lat=float(self.mpc.get('lateral_acceleration_abs_max_mps2',4.89))
        ratio=float(self.vehicle['rear_axle_to_center_m'])/float(self.vehicle['wheelbase_m'])
        beta=np.arctan(ratio*np.tan(delta))
        return dict(nonnegative=rear[1:,3],speed_limit=self.max_speed-center[1:,3],
            acceleration_min=acceleration-min_a,acceleration_max=max_a-acceleration,
            steering=max_delta-np.abs(delta),jerk=jerk*self.dt-np.abs(np.diff(rear[:,4])),
            steering_rate=rate*self.dt-np.abs(np.diff(rear[:,5])),
            lateral_acceleration=lat-np.abs(center[1:,3]**2/float(self.vehicle['rear_axle_to_center_m'])*np.sin(beta)))

    def _borrowing_timing(self,states):
        """Use the SAME already selected traversal envelope, never a new permit."""
        from .planner import _path_projection
        contract=self.borrowing;timing=contract['timing']
        station,_,tangent,interior=_path_projection(states[:,:2],contract['points'])
        lower_v=np.asarray(timing['lower_v'],float)[1:].copy()
        lower_s=np.asarray(timing['lower_s'],float)[1:].copy()
        released=np.zeros(len(states),dtype=bool)
        if contract.get('clock') is not None:
            from .borrowing_timing import timing_return_geometry
            world=states.copy();world[:,:2]=ego_to_world(states[:,:2],self.origin,self.angle);world[:,2]+=self.angle
            return_state=timing_return_geometry(self.scene,world,np.arange(1,len(states)+1)*self.dt,
                contract['contract'],self.config)
            released=return_state['released']
            lower_v[released]=0.
            lower_s[released]=np.minimum(lower_s[released],return_state['completion_station_s']-contract['anchor_s'])
        completion=contract.get('completion_s')
        if completion is not None and contract.get('clock') is None:
            bodies=shapely.polygons(self.vertices(states,self.vehicle['length_m'],self.vehicle['width_m']))
            returned=shapely.covers(contract['source_corridor'],bodies)&(station>=completion-.1)
            lower_v[returned]=0.
            lower_s=np.minimum(lower_s,max(0.,completion-contract['anchor_s']))
        groups=dict(borrowing_speed_lower=states[:,3]-lower_v,
            borrowing_speed_upper=np.asarray(timing['upper_v'],float)[1:]-states[:,3],
            borrowing_progress_lower=station-contract['anchor_s']-lower_s,
            borrowing_progress_upper=contract['anchor_s']+np.asarray(timing['upper_s'],float)[1:]-station)
        return groups,tangent,interior

    def _return_deadline_geometry(self,states,times,*,details=False,fixed_active=None,fixed_brackets=None):
        if self.borrowing is None or self.borrowing.get('clock') is None:return ({},{}) if details else {}
        from .borrowing_timing import timing_return_geometry
        world=states.copy();world[:,:2]=ego_to_world(states[:,:2],self.origin,self.angle);world[:,2]+=self.angle
        value=timing_return_geometry(self.scene,world,times,self.borrowing['contract'],self.config,
            fixed_deadline_active=fixed_active,fixed_deadline_brackets=fixed_brackets)
        groups={'borrowing_source_return_deadline':value['deadline_margin']}
        return (groups,value['deadline_brackets']) if details else groups

    def _modelled_state(self,rear,omega=None,alpha=0.):
        current=deepcopy(self.actual);current.update(rear_axle_pose=np.asarray(rear[:3]).tolist(),
            rear_axle_velocity=[float(rear[3]),0.],rear_axle_acceleration=[float(rear[4]),0.],
            tire_steering_angle=float(rear[5]),tire_steering_rate=0.,
            angular_velocity=float(rear[3]*math.tan(rear[5])/float(self.vehicle['wheelbase_m']) if omega is None else omega),
            angular_acceleration=float(alpha),state_origin='modelled_contingency_not_observed_future')
        return current

    def _tail(self,terminal,policy,offset,*,horizon_steps=None,omega=None,alpha=0.):
        tracker=self.profile['tracker'];hold=int(round((self.dt*max(3,int(self.config['mpc'].get('horizon_s',3.)/self.dt))
            +tracker['tracking_horizon']*tracker['discretization_time'])/self.dt))
        braking=min(float(self.config.get('rules',{}).get('comfort_braking_mps2',3.)),
            -float(self.mpc.get('acceleration_min_mps2',-6.))) if policy==0 else -float(self.mpc.get('acceleration_min_mps2',-6.))
        reference=braking_reference(terminal,self.guide,self.vehicle,self.mpc,self.dt,braking,
            follow_lane=policy!=2,hold_steps=hold,horizon_steps=horizon_steps)
        forecast=self.preview(self._modelled_state(terminal,omega,alpha),reference['rear_poses'],self.profile)
        states,times=self._dense(forecast,offset)
        diagnostic={}
        groups=self._geometry(states[1:],times[1:],diagnostic=diagnostic);groups.update(self._actuators(forecast))
        minima={key:float(np.min(value)) for key,value in groups.items()}
        minima['reference_feasibility']=0. if reference['reference_feasible'] else -1.
        reserve=zero_reference_stop_reserve(forecast['rear_states'][-1],self.vehicle,self.profile,self.dt,
            reference_zero_verified=True)
        # The new constant-pose reference has zero fitted velocity exactly.
        # Its P applicability and lag invariant are proven separately above.
        minima['stop_tail_certification']=0. if reserve['supported'] else -1.
        if reserve['supported']:
            last=np.repeat(states[-1:],2,axis=0);extra=float(reserve['body_point_displacement_bound_m'])
            remaining_diagnostic={} if self.departure_center_local is not None else None
            remaining=self._geometry(last,np.repeat(times[-1:],2),body_extra=extra,static_only=True,
                diagnostic=remaining_diagnostic)
            for key,value in remaining.items():minima[key]=min(minima.get(key,1e6),float(np.min(value)))
            if remaining_diagnostic is not None:
                for key in ('raw_minimum_m','reference_coverage_minimum_m'):
                    diagnostic['source_departure_center'][key]=min(diagnostic['source_departure_center'][key],
                        remaining_diagnostic['source_departure_center'][key])
                diagnostic['source_departure_center']['analytic_remaining_displacement_bound_m']=extra
            bound=float(reserve['acceleration_abs_bound_mps2'])
            minima['acceleration_min']=min(minima['acceleration_min'],-float(self.mpc.get('acceleration_min_mps2',-6.))-bound)
            minima['acceleration_max']=min(minima['acceleration_max'],float(self.mpc.get('acceleration_max_mps2',3.))-bound)
            minima['jerk']=min(minima['jerk'],self.dt*(float(self.mpc.get('jerk_abs_max_mps3',8.))-reserve['jerk_abs_bound_mps3']))
        return dict(minima=minima,forecast=forecast,reference=reference,reserve=reserve,policy=policy,
            horizon_steps=len(reference['rear_states'])-1,offset_s=offset,future_collision_evidence=diagnostic)

    def after_first_control(self,candidate):
        """Independent modelled evaluator; original observation/P stay bound."""
        if hasattr(self,'modelled_start') or getattr(self,'evaluation_time_offset_s',0.)!=0.:
            raise ValueError('First-control contingency is a single layer')
        if candidate.engine is not self or not candidate.valid:
            raise ValueError('First-control contingency requires this source candidate')
        forecast=candidate.forecast
        if (forecast.get('source_frame_id')!=self.scene.frame_id
                or forecast.get('source_time')!=self.scene.time or len(forecast['rear_states'])<2):
            raise ValueError('First-control contingency source mismatch')
        offset=float(forecast['times'][1])
        if offset!=self.dt or self.borrowing is not None or self.registered_execution_forbidden:
            raise ValueError('First-control contingency is limited to the bound ordinary source')
        if float(self.predictions.times[-1])<offset+self.nominal_horizon:
            return None
        rear=np.asarray(forecast['rear_states'][1],float)
        omega=float(forecast['angular_velocity'][1]);alpha=float(forecast['angular_acceleration'][1])
        vehicle=self.vehicle;radius=float(vehicle['rear_axle_to_center_m']);yaw=float(rear[2])
        c,s=math.cos(yaw),math.sin(yaw)
        rotation=np.asarray([[c,s],[-s,c]])
        velocity=(np.asarray([rear[3],0.])+[0.,radius*omega])@rotation
        acceleration=(np.asarray([rear[4],0.])+[-radius*omega**2,radius*alpha])@rotation
        center=rear[:2]+radius*np.array([c,s])
        previous=np.array([float(np.dot(acceleration,[c,s])),rear[5]])
        value=copy(self);value.sample_cache={};value.follow_cache={}
        value.modelled_start=self._modelled_state(rear,omega,alpha)
        value.evaluation_time_offset_s=offset
        value.status=dict(self.status,modelled_start_offset_s=offset,actual_future_claim=False,
            scope='single_first_control_publishable_braking_contingency;not_observed_future')
        return value,dict(position=center,velocity=velocity,acceleration=acceleration,heading=yaw,
            previous_control=previous,source_offset_s=offset,state_origin='modelled_controlled_node1')

    def evaluate(self,nominal_local,*,is_brake=False,stop_reference=None,controls=None):
        if not self.enabled:return None
        if self.departure_center_local is not None and not self.departure_center_chart_supported:
            return _UnavailableExecutionCandidate(self,'source_departure_navigation_chart_not_unambiguous',len(nominal_local))
        world=np.asarray(nominal_local).copy();world[:,:2]=ego_to_world(world[:,:2],self.origin,self.angle);world[:,2]+=self.angle
        offset=getattr(self,'evaluation_time_offset_s',0.)
        self.nominal_horizon=float((len(world)-1)*self.dt)+offset
        from .interplan_execution import ExecutionCandidateError
        try:
            if stop_reference is not None:
                from .interplan_stop_reference import build_stop_reference
                # A separate desired signal, never a replacement nominal rollout.
                # The modelled one-step context inherits source qualification;
                # it does not construct a future SDK observation or payload.
                if not is_brake or self.borrowing is not None or self.registered_execution_forbidden:
                    raise ValueError('Zero stop reference requires qualified ordinary braking')
                if not hasattr(self,'modelled_start'):
                    build_stop_reference(self.scene,world,controls,self.dt,stop_reference)
                else:
                    from .departure_hold import qualified_hold_chart
                    if qualified_hold_chart(self.scene,stop_reference) is None:
                        raise ValueError('Modelled stop reference lost its original fixed holding chart')
                current=getattr(self,'modelled_start',self.actual)
                from .interplan_execution import _current
                rear,vehicle,*_=_current(current,self.profile)
                reserve=zero_reference_stop_reserve(rear,vehicle,self.profile,self.dt,reference_zero_verified=True)
                if not reserve['supported']:
                    return _UnavailableExecutionCandidate(self,'modelled_zero_reference_stop_cone_not_supported',len(world))
                poses=np.repeat(rear[None,:3],len(world),axis=0)
                forecast=self.preview(current,poses,self.profile,control_dt_s=self.dt)
                forecast.update(source_frame_id=self.scene.frame_id,source_time=self.scene.time,
                    modelled_start_offset_s=offset,actual_future_claim=False,
                    reference_policy='qualified_source_desired_zero_velocity_rear_pose')
            elif not hasattr(self,'modelled_start'):
                forecast=self.forecast(self.scene,world,self.config,self.dt)
            else:
                poses=world[:,:3].copy();radius=float(self.vehicle['rear_axle_to_center_m'])
                poses[:,:2]-=radius*np.c_[np.cos(poses[:,2]),np.sin(poses[:,2])]
                forecast=self.preview(self.modelled_start,poses,self.profile,control_dt_s=self.dt)
                if np.max(np.abs(forecast['states_world'][0]-world[0]))>1e-6:
                    raise ExecutionCandidateError('Modelled braking reference starts at another state')
                forecast.update(source_frame_id=self.scene.frame_id,source_time=self.scene.time,
                    modelled_start_offset_s=offset,actual_future_claim=False)
        except ExecutionCandidateError as error:
            return _UnavailableExecutionCandidate(self,type(error).__name__+':'+str(error),len(world))
        states,times=self._dense(forecast,offset) if offset else self._dense(forecast)
        departure_diagnostic={} if self.departure_center_local is not None else None
        geometry=self._geometry(states[1:],times[1:],follow_terminal_only=True,diagnostic=departure_diagnostic)
        prefix_departure_evidence=(None if departure_diagnostic is None else
            deepcopy(departure_diagnostic['source_departure_center']))
        return_brackets={}
        if not is_brake:
            returning,return_brackets=self._return_deadline_geometry(states[1:],times[1:],details=True)
            geometry.update(returning)
        actuators=self._actuators(forecast)
        timing=(self._borrowing_timing(self._local(forecast['states_world'])[1:])[0]
            if self.borrowing is not None and not is_brake else {})
        minima={key:float(np.min(value)) for key,value in {**geometry,**actuators,**timing}.items()}
        terminal_follow=minima.get('following_stop',1e6)<1e5
        need_tail=self.stop_local is not None or terminal_follow or self.departure_center_local is not None
        tail=None
        if need_tail:
            candidates=[]
            for policy in range(3):
                try:candidates.append(self._tail(forecast['rear_states'][-1],policy,float(times[-1]),
                    omega=float(forecast['angular_velocity'][-1]),alpha=float(forecast['angular_acceleration'][-1])))
                except (FloatingPointError,np.linalg.LinAlgError) as exc:
                    candidates.append(dict(minima={'stop_tail_certification':-1.},forecast=None,reference=None,
                        reserve={'supported':False,'reason':'candidate_stop_reference_not_supported:'+type(exc).__name__},
                        policy=policy,horizon_steps=None,offset_s=float(times[-1]),future_collision_evidence={}))
            def tail_rank(value):
                physical=[margin for key,margin in value['minima'].items() if key!='registered_return_contract']
                return (min(physical)<-float(self.mpc.get('body_constraint_tolerance_m',.001)),
                    max(0.,-min(physical)),value['policy'])
            tail=min(candidates,key=tail_rank)
            for key,value in tail['minima'].items():minima[key]=min(minima.get(key,1e6),value)
        zero_reserve=None;zero_continuation=None;zero_geometry_evidence=None;zero_remaining_evidence=None
        if stop_reference is not None:
            # Use exactly the already selected terminal-contingency window,
            # now under the same zero-reference policy actually published.
            # No extra horizon or arbitrary stop distance is introduced.
            steps=None if tail is None else tail['horizon_steps']
            zero_reserve=dict(supported=False,reason='original_terminal_contingency_window_unavailable')
            if steps is not None:
                zero_poses=np.repeat(np.asarray(forecast['rear_states'][-1,:3])[None,:],steps+1,axis=0)
                zero_forecast=self.preview(self._modelled_state(forecast['rear_states'][-1],
                    float(forecast['angular_velocity'][-1]),float(forecast['angular_acceleration'][-1])),
                    zero_poses,self.profile,control_dt_s=self.dt)
                zero_states,zero_times=self._dense(zero_forecast,float(times[-1]))
                diagnostic={} if departure_diagnostic is not None else None
                zero_groups=self._geometry(zero_states[1:],zero_times[1:],diagnostic=diagnostic)
                if diagnostic is not None:zero_geometry_evidence=deepcopy(diagnostic['source_departure_center'])
                zero_groups.update(self._actuators(zero_forecast))
                zero_groups['zero_reference_potential_domain']=np.where(
                    self.potential.domain_contains(zero_states[1:,:2]),0.,-1.)
                zero_groups['zero_reference_forecast_valid']=np.asarray([
                    0. if np.min(zero_forecast['rear_states'][:,3])>=-1e-8 else -1.])
                for key,value in zero_groups.items():minima[key]=min(minima.get(key,1e6),float(np.min(value)))
                if diagnostic is not None:
                    for key in ('raw_minimum_m','reference_coverage_minimum_m'):
                        departure_diagnostic['source_departure_center'][key]=min(
                            departure_diagnostic['source_departure_center'][key],diagnostic['source_departure_center'][key])
                zero_reserve=zero_reference_stop_reserve(zero_forecast['rear_states'][-1],self.vehicle,self.profile,self.dt,
                    reference_zero_verified=True)
                zero_continuation=dict(forecast=zero_forecast,offset_s=float(times[-1]),horizon_steps=steps,
                    terminal_time_s=float(zero_times[-1]),reserve=zero_reserve)
            minima['zero_reference_stop_invariant']=0. if zero_reserve['supported'] else -1.
            if zero_reserve['supported']:
                extra=zero_reserve['body_point_displacement_bound_m']
                diagnostic={} if departure_diagnostic is not None else None
                remaining=self._geometry(np.repeat(zero_states[-1:],2,axis=0),np.repeat(zero_times[-1:],2),
                    body_extra=extra,static_only=True,diagnostic=diagnostic)
                if diagnostic is not None:zero_remaining_evidence=deepcopy(diagnostic['source_departure_center'])
                for key,value in remaining.items():minima[key]=min(minima.get(key,1e6),float(np.min(value)))
                if diagnostic is not None:
                    for key in ('raw_minimum_m','reference_coverage_minimum_m'):
                        departure_diagnostic['source_departure_center'][key]=min(
                            departure_diagnostic['source_departure_center'][key],diagnostic['source_departure_center'][key])
                    departure_diagnostic['source_departure_center']['analytic_remaining_displacement_bound_m']=extra
                bound=zero_reserve['acceleration_abs_bound_mps2']
                minima['acceleration_min']=min(minima['acceleration_min'],-float(self.mpc.get('acceleration_min_mps2',-6.))-bound)
                minima['acceleration_max']=min(minima['acceleration_max'],float(self.mpc.get('acceleration_max_mps2',3.))-bound)
                minima['jerk']=min(minima['jerk'],self.dt*(float(self.mpc.get('jerk_abs_max_mps3',8.))-zero_reserve['jerk_abs_bound_mps3']))
        candidate=_ExecutionCandidate(self,world,forecast,states,times,geometry,actuators,minima,tail,timing,return_brackets)
        if stop_reference is not None:
            candidate.stop_reference=True;candidate.zero_reference_stop_reserve=zero_reserve
            candidate.zero_reference_continuation=zero_continuation
            candidate.desired_rear_poses=poses.copy()
        if departure_diagnostic is not None:
            evidence=deepcopy(departure_diagnostic['source_departure_center'])
            evidence['prefix_raw_minimum_m']=prefix_departure_evidence['raw_minimum_m']
            if tail is not None and 'source_departure_center' in tail['future_collision_evidence']:
                tail_evidence=tail['future_collision_evidence']['source_departure_center']
                evidence['stop_tail_raw_minimum_m']=tail_evidence['raw_minimum_m']
                for key in ('raw_minimum_m','reference_coverage_minimum_m'):
                    evidence[key]=min(evidence[key],tail_evidence[key])
                evidence['analytic_remaining_displacement_bound_m']=tail_evidence['analytic_remaining_displacement_bound_m']
            if stop_reference is not None:
                evidence['stop_tail_reference_is_published_stop_policy']=False
                if tail is not None and 'source_departure_center' in tail['future_collision_evidence']:
                    evidence['original_terminal_contingency_analytic_remaining_displacement_bound_m']=(
                        tail['future_collision_evidence']['source_departure_center']['analytic_remaining_displacement_bound_m'])
                if zero_geometry_evidence is not None:
                    evidence['zero_reference_continuation_raw_minimum_m']=zero_geometry_evidence['raw_minimum_m']
                if zero_remaining_evidence is not None:
                    evidence['zero_reference_remaining_reserve_raw_minimum_m']=zero_remaining_evidence['raw_minimum_m']
                    evidence['analytic_remaining_displacement_bound_m']=zero_reserve['body_point_displacement_bound_m']
            candidate.departure_center_evidence=evidence
            candidate.feasible=bool(candidate.feasible and evidence['raw_minimum_m']>=0.
                and evidence['reference_coverage_minimum_m']>=0.)
            candidate.physical_feasible_without_registered_contract=bool(
                candidate.physical_feasible_without_registered_contract and evidence['raw_minimum_m']>=0.
                and evidence['reference_coverage_minimum_m']>=0.)
        return candidate


class _ExecutionCandidate:
    def __init__(self,engine,world,forecast,states,times,geometry,actuators,minima,tail,timing,return_brackets=None):
        self.engine=engine;self.world=world;self.forecast=forecast;self.states=states;self.times=times
        self.geometry=geometry;self.actuators=actuators;self.minima=minima;self.tail=tail;self._matrix=None
        self.timing=timing
        self.return_brackets=return_brackets or {}
        self.names=sorted(minima)
        self.values=np.asarray([minima[key] for key in self.names])
        self.valid=bool(np.isfinite(self.values).all() and np.min(forecast['rear_states'][:,3])>=-1e-8
            and (tail is None or tail['forecast'] is None or np.min(tail['forecast']['rear_states'][:,3])>=-1e-8))
        tolerances=np.asarray([self.constraint_tolerance(name) for name in self.names])
        domain_valid=bool(np.all(engine.potential.domain_contains(states[1:,:2])))
        self.feasible=bool(self.valid and np.all(self.values>=-tolerances) and domain_valid)
        physical=np.asarray([name!='registered_return_contract' for name in self.names])
        self.physical_feasible_without_registered_contract=bool(self.valid
            and np.all(self.values[physical]>=-tolerances[physical]) and domain_valid)
        self.physical_violation_without_registered_contract=float(max(0.,-float(np.min(self.values[physical]))))

    def constraint_tolerance(self,name):
        if name in ('borrowing_source_return_deadline','registered_return_contract'):return 0.
        key=('speed_numerical_tolerance_mps' if name in ('speed_limit','borrowing_speed_lower','borrowing_speed_upper')
             else 'body_constraint_tolerance_m')
        return float(self.engine.mpc.get(key,.0001 if key=='speed_numerical_tolerance_mps' else .001))

    def diagnostics(self):
        tail=self.tail
        result=dict(self.engine.status,status='feasible' if self.feasible else 'candidate_infeasible',
            official_execution_validated=self.feasible,
            reference_is_original_nominal=not getattr(self,'stop_reference',False),prefix_horizon_s=float(self.times[-1]),
            prefix_states_world=np.asarray(self.forecast['states_world']).tolist(),
            prefix_rear_states=np.asarray(self.forecast['rear_states']).tolist(),
            prefix_branch_names=self.forecast['branch_names'],
            controller_evidence=self.forecast['evidence'],
            minimum_by_group={key:float(value) for key,value in self.minima.items()},
            contingency=(None if tail is None else dict(policy_index=tail['policy'],
                reference_policy='separate_jerk_and_rate_bounded_braking_reference_then_verified_zero_reference_stop',
                reference_feasible=False if tail['reference'] is None else tail['reference']['reference_feasible'],
                horizon_s=None if tail['forecast'] is None else float(tail['forecast']['times'][-1]),
                minimum_by_group=tail['minima'],reserve=tail['reserve'],
                future_collision_scope=tail['future_collision_evidence'],
                states_world=None if tail['forecast'] is None else np.asarray(tail['forecast']['states_world']).tolist(),
                rear_reference=None if tail['reference'] is None else tail['reference']['rear_poses'].tolist())),
            actor_ids=sorted(self.engine.predictions.actors),
            forecast_actor_policy='original_current_planning_targets;prediction_then_terminal_constant_velocity',
            extrapolation_start_s=float(self.engine.predictions.times[-1]),
            dynamic_collision_scope='original_P_horizon_only;terminal_CV_beyond_is_diagnostic_not_certified',
            borrowing_timing=(None if not self.timing else dict(
                policy='same_registered_nominal_traversal_envelope_on_controlled_prefix',
                permit_changed=False,deadline_extended=False,
                minimum_by_group={key:float(np.min(value)) for key,value in self.timing.items()})),
            residual_scope='road_line_static_entities_and_front_stop_spatial_envelope_only',
            following_chart=self.engine.following_chart_evidence,
            following_coverage_supported=all(value>=-self.constraint_tolerance(name)
                for name,value in self.minima.items() if name.startswith('following_reference_')),
            following_coverage_minimum_by_group={name:value for name,value in self.minima.items()
                if name.startswith('following_reference_')},
            physical_sample_s=self.engine.dt/self.engine.substeps,
            interpolation='official_interval_rear_pose_interpolation;centre_from_rear_pose',
            actual_future_claim=False,official_controller_modified=False)
        if hasattr(self,'departure_center_evidence'):
            result['source_departure_center']=self.departure_center_evidence
        if getattr(self,'stop_reference',False):
            result['desired_reference_semantics']='zero_velocity_rear_pose_signal;nominal_physical_rollout_unchanged'
            if result['contingency'] is not None:result['contingency']['reference_is_published_stop_policy']=False
            result['zero_reference_stop_reserve']=self.zero_reference_stop_reserve
            continuation=self.zero_reference_continuation
            result['zero_reference_continuation']=(None if continuation is None else dict(
                policy='same_closed_zero_reference_signal',offset_s=continuation['offset_s'],
                horizon_steps=continuation['horizon_steps'],terminal_time_s=continuation['terminal_time_s'],
                horizon_source='unchanged_selected_original_terminal_contingency',
                states_world=np.asarray(continuation['forecast']['states_world']).tolist()))
        if self.engine._registered_contract_evidence:
            result.update(physical_feasible_without_registered_contract=self.physical_feasible_without_registered_contract,
                physical_violation_without_registered_contract=self.physical_violation_without_registered_contract,
                physical_scope='existing_controller_response_constraints_excluding_registration_status_only;not_borrowing_legality')
        return result

    def validation(self):
        contacts={};engine=self.engine
        forecasts=[(self.forecast,0.)]
        if self.tail is not None and self.tail['forecast'] is not None:
            forecasts.append((self.tail['forecast'],self.tail['offset_s']))
        continuation=getattr(self,'zero_reference_continuation',None)
        if continuation is not None:forecasts.append((continuation['forecast'],continuation['offset_s']))
        for forecast,offset in forecasts:
            states,times=engine._dense(forecast,offset);samples=engine._samples(times)
            velocities=np.column_stack([np.interp(times-offset,forecast['times'],
                forecast['center_velocity_world'][:,axis]) for axis in range(2)])
            c,s=math.cos(engine.angle),math.sin(engine.angle)
            own_velocity=velocities@np.array([[c,-s],[s,c]])
            for identity,sample in samples.items():
                actor=engine.predictions.actors[identity]
                gap=(circle_gap(states,sample[:,:2],actor.radius or actor.width/2,
                    engine.vehicle['length_m'],engine.vehicle['width_m'])[0] if actor.kind=='pedestrian'
                    else rectangle_gap(states,sample,engine.vehicle['length_m'],engine.vehicle['width_m'],actor.length,actor.width)[0])
                evaluated=(times<=float(engine.predictions.times[-1])+1e-8)|engine._known_stationary(actor)
                hit=np.flatnonzero((gap<0.)&evaluated)
                if not len(hit):continue
                index=int(hit[0]);normal=sample[index,:2]-states[index,:2]
                normal/=max(float(np.linalg.norm(normal)),1e-9)
                other_velocity=sample[index,3]*np.array([math.cos(sample[index,2]),math.sin(sample[index,2])])
                record=dict(actor_id=identity,time_s=float(times[index]),
                    closing_speed_mps=max(0.,float((own_velocity[index]-other_velocity)@normal)),
                    source='conditional_official_controller_forecast;not_observed_future')
                if identity not in contacts or record['time_s']<contacts[identity]['time_s']:contacts[identity]=record
        return dict(valid=self.feasible,offroad_samples=int(self.minima.get('road',0.)<0.),
            line_violation_samples=sum(value<0. for key,value in self.minima.items() if key.startswith('line:')),
            stop_line_passed=bool(self.minima.get('stop_line',0.)<0.),predicted_contacts=list(contacts.values()),
            dynamic_collision_scope='original_P_horizon_only;terminal_CV_beyond_is_diagnostic_not_certified',
            counts_are_constraint_group_alarms=True,actual_future_claim=False)

    def braking_distance(self):
        distance=float(np.linalg.norm(np.diff(self.forecast['states_world'][:,:2],axis=0),axis=1).sum())
        terminal=float(self.forecast['states_world'][-1,3])
        tail=getattr(self,'zero_reference_continuation',None) or self.tail
        if tail is not None and tail['forecast'] is not None:
            distance+=float(np.linalg.norm(np.diff(tail['forecast']['states_world'][:,:2],axis=0),axis=1).sum())
            terminal=float(tail['forecast']['states_world'][-1,3])
            if tail['reserve']['supported']:distance+=float(tail['reserve']['rear_distance_bound_m'])
        return distance,terminal

    def _dense_sensitivity(self,rear_sens,center_sens):
        engine=self.engine;rear=np.asarray(self.forecast['rear_states']);nodes=np.asarray(self.forecast['times'])
        times=self.times;count=rear_sens.shape[-1]
        pose_sens=np.empty((len(times),3,count))
        for axis in range(3):
            for control in range(count):pose_sens[:,axis,control]=np.interp(times,nodes,rear_sens[:,axis,control])
        heading=np.interp(times,nodes,np.unwrap(rear[:,2]));radius=float(engine.vehicle['rear_axle_to_center_m'])
        world_sens=np.zeros((len(times),4,count));world_sens[:,:3]=pose_sens
        world_sens[:,0]-=radius*np.sin(heading)[:,None]*pose_sens[:,2]
        world_sens[:,1]+=radius*np.cos(heading)[:,None]*pose_sens[:,2]
        for control in range(count):world_sens[:,3,control]=np.interp(times,nodes,center_sens[:,3,control])
        c,s=math.cos(engine.angle),math.sin(engine.angle)
        local=world_sens.copy();local[:,0]=c*world_sens[:,0]+s*world_sens[:,1]
        local[:,1]=-s*world_sens[:,0]+c*world_sens[:,1]
        return local

    def linearize(self,nominal_local_sensitivity):
        if self._matrix is not None:return self._matrix
        if getattr(self,'stop_reference',False):
            # The explicit desired signal is independent of nominal controls.
            return np.zeros((len(self.names),np.asarray(nominal_local_sensitivity).shape[-1]))
        engine=self.engine
        response=engine.forecast(engine.scene,self.world,engine.config,engine.dt,with_jacobian=True)
        if not np.allclose(response['rear_states'],self.forecast['rear_states'],rtol=0.,atol=1e-8):
            raise ValueError('Execution derivative does not describe the candidate response')
        world_sens=np.asarray(nominal_local_sensitivity)[:,:3].copy()
        c,s=math.cos(engine.angle),math.sin(engine.angle)
        x=world_sens[:,0].copy();y=world_sens[:,1].copy()
        world_sens[:,0]=c*x-s*y;world_sens[:,1]=s*x+c*y
        rear_sens=np.einsum('abij,ijc->abc',response['rear_jacobian'],world_sens)
        center_sens=np.einsum('abij,ijc->abc',response['states_jacobian'],world_sens)
        dense_sens=self._dense_sensitivity(rear_sens,center_sens)[1:]
        prefix={};states=self.states[1:];times=self.times[1:]
        # Geometry rows are minima over the COMPLETE dense set. Differentiate
        # their active samples, retaining exact fresh nonlinear checks of all.
        geometry_partials={key:np.zeros(4) for key in self.geometry}
        active={key:int(np.argmin(value)) for key,value in self.geometry.items()}
        for axis,epsilon in enumerate((1e-5,1e-5,1e-5)):
            plus=states.copy();minus=states.copy();plus[:,axis]+=epsilon;minus[:,axis]-=epsilon
            positive=engine._geometry(plus,times,follow_terminal_only=True)
            negative=engine._geometry(minus,times,follow_terminal_only=True)
            if 'borrowing_source_return_deadline' in self.geometry:
                deadline_active=self.geometry['borrowing_source_return_deadline']<1e5
                positive.update(engine._return_deadline_geometry(plus,times,
                    fixed_active=deadline_active,fixed_brackets=self.return_brackets))
                negative.update(engine._return_deadline_geometry(minus,times,
                    fixed_active=deadline_active,fixed_brackets=self.return_brackets))
            for key,index in active.items():geometry_partials[key][axis]=(positive[key][index]-negative[key][index])/(2*epsilon)
        for key,index in active.items():
            sensitivity=dense_sens[index]
            if key=='borrowing_source_return_deadline' and index in self.return_brackets:
                left,right,fraction=self.return_brackets[index]
                if left>=0:sensitivity=(1-fraction)*dense_sens[left]+fraction*dense_sens[right]
            prefix[key]=geometry_partials[key]@sensitivity
        rear=np.asarray(self.forecast['rear_states']);center=np.asarray(self.forecast['states_world'])
        for key,value in self.actuators.items():
            index=int(np.argmin(value));node=index+1
            if key=='nonnegative':gradient=rear_sens[node,3]
            elif key=='speed_limit':gradient=-center_sens[node,3]
            elif key=='acceleration_min':gradient=rear_sens[node,4]
            elif key=='acceleration_max':gradient=-rear_sens[node,4]
            elif key=='steering':gradient=-np.sign(rear[node,5])*rear_sens[node,5]
            elif key in ('jerk','steering_rate'):
                axis=4 if key=='jerk' else 5
                gradient=-np.sign(rear[node,axis]-rear[node-1,axis])*(rear_sens[node,axis]-rear_sens[node-1,axis])
            else:
                ratio=float(engine.vehicle['rear_axle_to_center_m'])/float(engine.vehicle['wheelbase_m'])
                delta=rear[node,5];beta=math.atan(ratio*math.tan(delta))
                derivative=ratio/(math.cos(delta)**2*(1.+ratio*ratio*math.tan(delta)**2))
                radius=float(engine.vehicle['rear_axle_to_center_m']);v=center[node,3]
                lateral=v*v/radius*math.sin(beta)
                gradient=-np.sign(lateral)*(2*v/radius*math.sin(beta)*center_sens[node,3]
                    +v*v/radius*math.cos(beta)*derivative*rear_sens[node,5])
            prefix[key]=gradient
        if self.timing:
            _,tangent,interior=engine._borrowing_timing(engine._local(self.forecast['states_world'])[1:])
            for key,value in self.timing.items():
                index=int(np.argmin(value));node=index+1
                if key.startswith('borrowing_speed_'):
                    gradient=center_sens[node,3]
                else:
                    # The registered path is in the MPC local chart, while
                    # kernel position sensitivities are in world coordinates.
                    local_xy=np.array([[c,s],[-s,c]])@center_sens[node,:2]
                    gradient=tangent[index]@local_xy*interior[index]
                prefix[key]=-gradient if key.endswith('_upper') else gradient
        tail_jac={}
        if self.tail is not None and self.tail['horizon_steps'] is not None:
            terminal=np.asarray(self.forecast['rear_states'][-1]);tail=self.tail
            partial={key:np.zeros(6) for key in tail['minima']}
            for axis,epsilon in enumerate((1e-4,1e-4,1e-5,1e-4,1e-4,1e-5)):
                plus=terminal.copy();minus=terminal.copy();plus[axis]+=epsilon;minus[axis]-=epsilon
                angular=dict(omega=float(self.forecast['angular_velocity'][-1]),
                    alpha=float(self.forecast['angular_acceleration'][-1]))
                positive=engine._tail(plus,tail['policy'],tail['offset_s'],horizon_steps=tail['horizon_steps'],**angular)
                negative=engine._tail(minus,tail['policy'],tail['offset_s'],horizon_steps=tail['horizon_steps'],**angular)
                for key in partial:partial[key][axis]=(positive['minima'].get(key,1e6)-negative['minima'].get(key,1e6))/(2*epsilon)
            tail_jac={key:value@rear_sens[-1] for key,value in partial.items()}
        rows=[];size=rear_sens.shape[-1]
        for key in self.names:
            pref=min(float(np.min(self.geometry.get(key,np.array([1e6])))),
                     float(np.min(self.actuators.get(key,np.array([1e6])))),
                     float(np.min(self.timing.get(key,np.array([1e6])))))
            tail_value=1e6 if self.tail is None else self.tail['minima'].get(key,1e6)
            rows.append(prefix.get(key,np.zeros(size)) if pref<=tail_value else tail_jac.get(key,np.zeros(size)))
        self._matrix=np.asarray(rows)
        return self._matrix


class _UnavailableExecutionCandidate:
    """An expected candidate numerical failure never becomes a safety claim.

    Binding/configuration failures are deliberately not handled here. There
    is no ideal-response substitute, artificial trajectory or clipped speed.
    """
    def __init__(self,engine,reason,count):
        self.engine=engine;self.reason=reason;self.count=count
        self.names=['forecast_supported'];self.values=np.array([-1.])
        self.minima={'forecast_supported':-1.};self.feasible=False;self.valid=False
        self.physical_feasible_without_registered_contract=False
        self.physical_violation_without_registered_contract=None

    def diagnostics(self):
        result=dict(self.engine.status,status='candidate_infeasible',official_execution_validated=False,
            reason=self.reason,minimum_by_group=self.minima,actual_future_claim=False)
        if self.engine._registered_contract_evidence:
            result.update(physical_feasible_without_registered_contract=False,
                physical_violation_without_registered_contract=None,
                physical_scope='controller_response_unavailable;no_physical_or_registration_certificate')
        return result

    def linearize(self,nominal_local_sensitivity):
        return np.zeros((1,np.asarray(nominal_local_sensitivity).shape[-1]))

    def constraint_tolerance(self,name):return float(self.engine.mpc.get('body_constraint_tolerance_m',.001))

    def validation(self):
        return dict(valid=False,offroad_samples=0,line_violation_samples=0,stop_line_passed=False,
            predicted_contacts=[],execution_forecast_available=False,actual_future_claim=False)

    def braking_distance(self):return None
