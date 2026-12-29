"""Optional current-public-lane NPC following mean; no ego response assumption."""
from copy import deepcopy
from dataclasses import replace
import math
import numpy as np

from .geometry import project_polyline, rectangle_corners, wrap_angle, clean_polyline, polyline_lengths
from .realtime_solver import rectangle_gap
from .contracts import KINEMATIC_OBSERVATION_PROTOCOL

VERSION = 'same-native-lane-delayed-idm-mean-1.0'
ESTABLISHED_EGO_VERSION = 'same-native-lane-established-ego-delayed-idm-mean-1.2'
_EPS = 1e-8


def settings():
    """One explicit prior, frozen independently of route or scenario identity."""
    return dict(reaction_s=.3, integration_s=.02, minimum_gap_m=2., headway_s=1.2,
        interaction_acceleration_mps2=3., comfortable_braking_mps2=3., braking_mps2=6.,
        correction_jerk_mps3=8.)


class _Unavailable(ValueError):
    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = evidence


def _native_stations(points, line, *, purpose, time_s):
    """Refuse endpoint clamping outside the supplied native center domain."""
    line = clean_polyline(line)
    points = np.atleast_2d(np.asarray(points, float))
    station = np.atleast_1d(project_polyline(points, line)[0])
    length = float(polyline_lengths(line)[-1])
    first = line[1]-line[0]
    last = line[-1]-line[-2]
    first /= np.linalg.norm(first)
    last /= np.linalg.norm(last)
    before = -(points-line[0])@first
    after = (points-line[-1])@last
    for endpoint, mask, excess, at in (
            ('start', (station <= _EPS)&(before > _EPS), before, line[0]),
            ('end', (station >= length-_EPS)&(after > _EPS), after, line[-1])):
        if np.any(mask):
            indices = np.flatnonzero(mask)
            raise _Unavailable('native_lane_projection_domain_exceeded', dict(
                purpose=purpose, source_relative_time_s=float(time_s), endpoint=endpoint,
                point_indices=indices.tolist(), points_world_m=points[indices].tolist(),
                endpoint_world_m=at.tolist(), longitudinal_excess_m=excess[indices].tolist(),
                available_native_arc_m=[0., length], numerical_precision_m=_EPS,
                no_implicit_native_chain_extension=True))
    return station


class _FreePath:
    """The original interpolated spatial pose, parameterized by center arc."""
    def __init__(self, curve):
        self.curve = np.asarray(curve, float)
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.curve[:, :2], axis=0), axis=1))]
        keep = np.r_[True, np.diff(self.arc)>1e-10]
        if keep.sum() < 2:
            raise _Unavailable('free_geometry_has_no_forward_arc')
        self.s = self.arc[keep]
        self.xy = self.curve[keep, :2]
        self.yaw = np.unwrap(self.curve[:, 2])[keep]

    def pose(self, distance):
        if not math.isfinite(distance) or distance < 0. or distance > self.s[-1]:
            raise _Unavailable('interaction_would_extrapolate_original_free_geometry')
        return np.array([np.interp(distance, self.s, self.xy[:, 0]),
            np.interp(distance, self.s, self.xy[:, 1]), np.interp(distance, self.s, self.yaw)])


def _known(actor, scene):
    evidence = getattr(actor, 'kinematic_observation', None)
    # A first registration, a gap, or absent causal evidence cannot acquire
    # another driver's behavioral response merely because this mode is on.
    return (isinstance(evidence, dict) and evidence.get('schema_version') == KINEMATIC_OBSERVATION_PROTOCOL
        and evidence.get('acceleration_known') is True
        and evidence.get('frame_id') == scene.frame_id and evidence.get('time') == scene.time)


def _integration_grid(times, step):
    # .3 and3*.1 can differ by one ULP. They are one numerical knot, not
    # a second almost-zero integration interval; prefer the declared output
    # time when coalescing only floating-point representations of that knot.
    merged = sorted([(float(t), False) for t in np.arange(0., times[-1], step)]
        + [(float(t), True) for t in times], key=lambda item: item[0])
    output = []
    for value, is_declared in merged:
        tolerance = 8*np.spacing(max(1., abs(value)))
        if output and value-output[-1] <= tolerance:
            if is_declared:
                output[-1] = value
        else:
            output.append(value)
    return np.asarray(output)


def _native_front_body_support(scene):
    """Frozen public polygons, without selecting a future center branch."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    bank={item.id:item for item in scene.lanes};lane=bank[scene.ego.lane_id]
    current=Polygon(lane.polygon);end=clean_polyline(lane.center)[-1]
    successors=[]
    for identity in lane.successors:
        item=bank.get(identity)
        if item is None or item.id==lane.id:continue
        residual=float(np.linalg.norm(clean_polyline(item.center)[0]-end))
        if residual<=_EPS:
            successors.append((item,Polygon(item.polygon),residual))
    return dict(leader_id=scene.ego.id,lane=lane,current_polygon=current,
        road=unary_union([current]+[item[1] for item in successors]),
        successors=successors,source_frame_id=scene.frame_id,source_time=scene.time)


def _front_body_overhang_rear_station(state,leader,support,*,time_s):
    """Use verified native rear corners, never clamped front coordinates."""
    import shapely
    from shapely.geometry import Point,Polygon
    lane=support['lane'];line=clean_polyline(lane.center)
    if leader.id!=support['leader_id']:
        raise _Unavailable('front_body_overhang_leader_binding_mismatch')
    center_station=float(_native_stations(state[:2],line,
        purpose='ego_leader_center_not_extended',time_s=time_s)[0])
    if not support['current_polygon'].covers(Point(state[:2])):
        raise _Unavailable('ego_leader_center_outside_current_native_polygon')
    corners=rectangle_corners(state[:2],state[2],leader.length,leader.width)
    body=Polygon(corners)
    if not support['road'].covers(body):
        raise _Unavailable('ego_leader_front_body_not_raw_covered_by_declared_native_union')
    outside=body.difference(support['current_polygon'])
    forward=np.array([math.cos(state[2]),math.sin(state[2])])
    cap=None
    if not outside.is_empty:
        if not support['successors']:
            raise _Unavailable('ego_leader_front_body_requires_registered_native_successor')
        points=np.asarray(lane.polygon,float);caps=[]
        for index,a in enumerate(points):
            b=points[(index+1)%len(points)];edge=b-a
            if np.linalg.norm(edge)>_EPS and np.linalg.norm((a+b)/2-line[-1])<=_EPS:
                caps.append((a,b,edge))
        if len(caps)!=1:raise _Unavailable('ego_leader_front_body_native_cap_not_registered')
        a,b,edge=caps[0];normal=np.array([-edge[1],edge[0]])/np.linalg.norm(edge)
        orientation=float((line[-2]-line[-1])@normal)
        if abs(orientation)<=_EPS:raise _Unavailable('ego_leader_front_body_cap_orientation_unknown')
        outward=normal if orientation<0. else -normal
        cap_points=shapely.get_coordinates(outside)
        parameters=(cap_points-a)@edge/(edge@edge)
        offsets=(cap_points-a)@outward
        arithmetic=min(_EPS,8*math.sqrt(2.)*max(abs(float(np.spacing(v)))
            for v in np.r_[cap_points.ravel(),a,b]))
        # The union remains raw: this arithmetic bound only registers the
        # native cap line of its already-covered front overhang, not a road.
        # A native cap can cut the body behind its center when their headings
        # differ. Its raw span/outward side, not the body's center half-plane,
        # identifies this overhang; individual excluded corners below must
        # still be forward and the rear minimum must remain strictly known.
        if np.any(parameters<0.) or np.any(parameters>1.) or np.any(offsets < -arithmetic):
            raise _Unavailable('ego_leader_body_departure_is_not_only_forward_native_cap')
        cap=dict(original_cap_endpoints_world_xy_m=[a.tolist(),b.tolist()],
            transverse_parameter_range=[float(parameters.min()),float(parameters.max())],
            minimum_actual_cap_forward_offset_m=float(offsets.min()),
            float64_cap_arithmetic_registration_bound_m=arithmetic)
    stations={};excluded=[]
    length=float(polyline_lengths(line)[-1])
    for index,point in enumerate(corners):
        try:stations[index]=float(_native_stations(point,line,
            purpose='ego_leader_native_rear_corner',time_s=time_s)[0])
        except _Unavailable as exc:
            evidence=exc.evidence or {}
            if evidence.get('endpoint')!='end' or (point-state[:2])@forward<=0.:
                raise
            excluded.append(dict(corner_index=index,point_world_xy_m=point.tolist(),
                native_end_forward_excess_m=evidence['longitudinal_excess_m'][0],
                projected_station_lower_bound_m=length-_EPS,
                point_station_not_assigned=True))
    rear_indices=[i for i,p in enumerate(corners) if (p-state[:2])@forward<0.]
    if len(rear_indices)!=2 or not all(i in stations for i in rear_indices):
        raise _Unavailable('ego_leader_overhang_rear_corners_not_in_current_native_domain')
    rear=min(stations[i] for i in rear_indices)
    if any(value<rear for value in stations.values()) or (excluded and rear>length-_EPS):
        raise _Unavailable('ego_leader_excluded_front_corners_could_change_rear_minimum')
    return rear,dict(time_s=float(time_s),center_station_m=center_station,
        current_center_in_original_native_polygon=True,full_body_raw_native_union_covers=True,
        rear_corner_indices=rear_indices,verified_corner_stations_m=stations,
        verified_native_rear_station_m=rear,excluded_forward_corners=excluded,
        excluded_front_corners_cannot_lower_rear_minimum=True,
        front_overhang_outside_current_native_area_m2=float(outside.area),native_cap=cap,
        coordinates_modified=False,excluded_front_corner_station_not_fabricated=True)


def _front_body_support_evidence(support,samples):
    return dict(source_frame_id=support['source_frame_id'],source_time=support['source_time'],
        leader_id=support['leader_id'],current_native_lane_id=support['lane'].id,
        registered_immediate_successors=[dict(id=item.id,
            start_to_current_native_end_residual_m=residual)
            for item,polygon,residual in support['successors']],
        center_reference_not_extended=True,successor_center_branch_not_selected=True,
        full_body_raw_polygon_union_covers_all_dense_samples=True,
        road_buffer_m=0.,samples=samples)


def _correct_pair(actor, leader, free, leader_curve, times, line, *, preserve_reaction_prefix=False,
                  leader_front_body_support=None):
    cfg = settings()
    path = _FreePath(free)
    dense_times = _integration_grid(times, cfg['integration_s'])
    if len(dense_times) < 2 or dense_times[0] != 0.:
        raise _Unavailable('interaction_requires_a_positive_source_relative_horizon')
    vf = np.interp(dense_times, times, free[:, 3])
    leader_crosses_wrap=bool(np.any(abs(np.diff(leader_curve[:,2]))>math.pi))
    leader_heading=np.unwrap(leader_curve[:,2]) if leader_crosses_wrap else leader_curve[:,2]
    lead = np.column_stack([np.interp(dense_times, times,
        leader_heading if k==2 else leader_curve[:, k]) for k in range(4)])
    # Only the one current leader is projected, not every actor pair at every
    # step. The final pair gap below retains exact rectangle geometry.
    overhang=[]
    if leader_front_body_support is None:
        lead_rear = np.array([np.min(_native_stations(rectangle_corners(
            state[:2], state[2], leader.length, leader.width), line,
            purpose='leader_body_corners', time_s=t)) for state, t in zip(lead, dense_times)])
    else:
        if not np.array_equal(line,leader_front_body_support['lane'].center):
            raise _Unavailable('leader_front_body_support_native_reference_mismatch')
        lead_rear=[]
        for state,t in zip(lead,dense_times):
            station,proof=_front_body_overhang_rear_station(state,leader,
                leader_front_body_support,time_s=t)
            lead_rear.append(station)
            if proof['excluded_forward_corners'] or proof['front_overhang_outside_current_native_area_m2']>0.:
                overhang.append(proof)
        lead_rear=np.asarray(lead_rear)
    output = [np.r_[free[0, :3], free[0, 3]]]
    speed = [float(free[0, 3])]
    progress = [0.]
    own_front = []
    corrections = [0.]
    interval_a = []
    held_a = []
    stopped = []
    release_conflicts = []
    for i, t in enumerate(dense_times[:-1]):
        h = float(dense_times[i+1]-t)
        current = output[-1]
        own_front.append(float(np.max(_native_stations(rectangle_corners(
            current[:2], current[2], actor.length, actor.width), line,
            purpose='follower_body_corners', time_s=t))))
        free_a = float((vf[i+1]-vf[i])/h)
        if preserve_reaction_prefix and t+1e-10 < cfg['reaction_s']:
            # This mode carries the actual free mean through the reaction
            # period instead of numerically re-integrating its geometry.
            # Declared knots are read exactly, not overwritten after solving.
            next_t=float(dense_times[i+1])
            declared=int(np.searchsorted(times,next_t))
            if declared<len(times) and times[declared]==next_t:
                state=np.asarray(free[declared],float).copy()
            else:
                state=np.array([np.interp(next_t,times,free[:,0]),
                    np.interp(next_t,times,free[:,1]),
                    float(wrap_angle(np.interp(next_t,times,np.unwrap(free[:,2])))),
                    float(vf[i+1])])
            output.append(state)
            speed.append(float(state[3]))
            progress.append(float(np.interp(next_t,times,path.arc)))
            corrections.append(0.)
            interval_a.append(free_a)
            held_a.append(free_a)
            continue
        if t+1e-10 < cfg['reaction_s']:
            requested = 0.
        else:
            delayed_time = max(0., float(t-cfg['reaction_s']))
            delayed_v = float(np.interp(delayed_time, dense_times[:i+1], speed))
            gap = float(np.interp(delayed_time, dense_times, lead_rear)
                - np.interp(delayed_time, dense_times[:i+1], own_front))
            leader_v = float(np.interp(delayed_time, dense_times, lead[:, 3]))
            desired_gap = cfg['minimum_gap_m']+max(0., cfg['headway_s']*delayed_v
                + delayed_v*(delayed_v-leader_v)/(2*math.sqrt(
                    cfg['interaction_acceleration_mps2']*cfg['comfortable_braking_mps2'])))
            requested = -cfg['interaction_acceleration_mps2']*(desired_gap/max(gap, .05))**2
        # r<=0 changes the free mean, not its source estimate. The rate bound
        # applies only to r; the existing free branch can have a larger jerk.
        lower_acceleration = min(-cfg['braking_mps2'], free_a)
        lower = max(lower_acceleration-free_a, corrections[-1]-cfg['correction_jerk_mps3']*h)
        upper = min(0., corrections[-1]+cfg['correction_jerk_mps3']*h)
        if lower > upper+1e-10:
            correction = float(np.clip(requested, lower_acceleration-free_a, 0.))
            release_conflicts.append(dict(time_s=float(t),
                reason='free_acceleration_change_conflicts_with_correction_rate'))
        else:
            correction = float(np.clip(requested, lower, upper))
        acceleration = free_a+correction
        v = speed[-1]
        if acceleration < 0. and v+acceleration*h < 0.:
            stop_time = v/-acceleration
            distance = v*stop_time+.5*acceleration*stop_time**2
            next_v = 0.
            stopped.append(dict(interval_start_s=float(t), stop_offset_s=float(stop_time)))
        else:
            distance = v*h+.5*acceleration*h*h
            next_v = v+acceleration*h
        if next_v < -1e-12 or distance < -1e-12:
            raise _Unavailable('interaction_integration_would_reverse')
        if abs(next_v) < 1e-12:
            next_v = 0.
        if abs(distance) < 1e-12:
            distance = 0.
        station = progress[-1]+distance
        pose = path.pose(station)  # no coordinate clipping or extrapolation
        if preserve_reaction_prefix:
            pose[2]=wrap_angle(pose[2])
        output.append(np.r_[pose, next_v])
        speed.append(next_v)
        progress.append(station)
        corrections.append(correction)
        interval_a.append((next_v-v)/h)
        held_a.append(acceleration)
    output = np.asarray(output)
    if not np.any(np.asarray(corrections) < -_EPS):
        raise _Unavailable('bounded_following_correction_has_no_effect')
    output_crosses_wrap=bool(np.any(abs(np.diff(output[:,2]))>math.pi))
    output_heading=np.unwrap(output[:,2]) if output_crosses_wrap else output[:,2]
    corrected = np.column_stack([np.interp(times, dense_times,
        output_heading if k==2 else output[:, k]) for k in range(4)])
    if not preserve_reaction_prefix:
        corrected[:, 2] = wrap_angle(corrected[:, 2])
        corrected[0] = free[0]  # exact source, including its existing yaw convention
    else:
        prefix=np.asarray(times)<=cfg['reaction_s']+_EPS
        if output_crosses_wrap:
            corrected[:,2]=wrap_angle(corrected[:,2])
            corrected[prefix,2]=np.asarray(free)[prefix,2]
        if not np.array_equal(corrected[prefix],np.asarray(free)[prefix]):
            raise _Unavailable('reaction_prefix_did_not_preserve_original_free_knots')
    if not np.isfinite(corrected).all() or np.any(corrected[:, 3] < 0.):
        raise _Unavailable('interaction_mean_is_not_finite_forward_motion')
    gap, _ = rectangle_gap(corrected, leader_curve,
        actor.length, actor.width, leader.length, leader.width)
    evidence=dict(corrected_pair_min_gap_m=float(gap.min()),
        corrected_pair_contact_samples=int(np.sum(gap < 0.)),
        correction_rate_release_conflicts=release_conflicts,
        original_geometry_available_arc_m=float(path.s[-1]),
        extrapolated_original_geometry=False,
        stop_events=stopped,
        integration_trace=dict(times_s=dense_times.tolist(), arc_m=progress,
            speed_mps=speed, interval_acceleration_mps2=interval_a,
            held_acceleration_before_stop_mps2=held_a, nonpositive_correction_mps2=corrections))
    if overhang:
        evidence['leader_front_body_overhang_support']=_front_body_support_evidence(
            leader_front_body_support,overhang)
    if leader_crosses_wrap or output_crosses_wrap:
        evidence['heading_interpolation']=dict(method='unwrap_before_linear_interpolation',
            leader_wrap_crossing=leader_crosses_wrap,output_wrap_crossing=output_crosses_wrap,
            original_reaction_heading_prefix_preserved=preserve_reaction_prefix)
    return corrected,evidence


def apply_npc_following_mean(scene, original, *, current_ego_leader=False, map_predictor=None,
                             ego_prior_provider=None,ego_response_ids=None):
    """Postprocess only physically conflicting, current known NPC lane pairs.

    The result is a behavioral mean, not a collision guarantee or a new EKF
    posterior. The ego is never a leader and no safety result is manufactured.
    """
    if type(current_ego_leader) is not bool:
        raise ValueError('current_ego_leader must be an explicit boolean')
    if ego_prior_provider is not None and not callable(ego_prior_provider):
        raise ValueError('ego_prior_provider must be callable')
    if not current_ego_leader and (ego_prior_provider is not None or ego_response_ids is not None):
        raise ValueError('private ego prior requires current ego leader mode')
    if current_ego_leader:
        return _apply_established_ego_leader_mean(scene,original,map_predictor,
            ego_prior_provider=ego_prior_provider,ego_response_ids=ego_response_ids)
    if original.frame_id != scene.frame_id or original.time != scene.time:
        raise ValueError('NPC interaction mean must bind the original current source')
    times = np.asarray(original.times, float)
    trajectories = dict(original.trajectories)
    diagnostics = dict(original.diagnostics)
    lanes = {lane.id: lane for lane in scene.lanes}
    groups = {}
    skipped = {}
    skipped_domain = {}
    for identity, actor in original.actors.items():
        if actor.kind != 'vehicle' or actor.id == scene.ego.id:
            continue
        if actor.lane_id not in lanes:
            skipped[identity] = 'unknown_current_native_lane'
            continue
        lane = lanes[actor.lane_id]
        try:
            _native_stations(actor.position, lane.center,
                purpose='current_actor_center', time_s=0.)
        except _Unavailable as exc:
            skipped[identity] = str(exc)
            skipped_domain[identity] = exc.evidence
            continue
        station, lateral, tangent = project_polyline(actor.position, lane.center)
        forward = np.array([math.cos(float(tangent)), math.sin(float(tangent))])
        if (abs(float(lateral)) > lane.width/2+_EPS
                or math.cos(actor.heading-float(tangent)) < math.cos(math.pi/4)
                or (np.linalg.norm(actor.velocity) > .05
                    and actor.velocity@forward < .7*np.linalg.norm(actor.velocity))):
            skipped[identity] = 'not_current_native_lane_forward_motion'
            continue
        groups.setdefault(actor.lane_id, []).append((float(station), identity, actor))
    records = []
    for lane_id, rows in groups.items():
        rows.sort(key=lambda value: (value[0], value[1]))
        stations = np.array([row[0] for row in rows])
        # An unknown-motion vehicle still occupies its ordered position: do
        # not silently select a farther known leader through it.
        for station, identity, actor in reversed(rows):
            ahead = int(np.searchsorted(stations, station+1e-6, side='right'))
            if ahead >= len(rows):
                continue
            if ahead+1 < len(rows) and rows[ahead+1][0]-rows[ahead][0] <= 1e-6:
                skipped[identity] = 'ambiguous_nearest_current_npc_leader'
                continue
            _, leader_id, leader = rows[ahead]
            if not _known(actor, scene) or not _known(leader, scene):
                skipped[identity] = 'current_causal_motion_unknown_for_follower_or_leader'
                continue
            free = np.asarray(original.trajectories[identity])
            leader_curve = np.asarray(trajectories[leader_id])
            gap, _ = rectangle_gap(free, leader_curve,
                actor.length, actor.width, leader.length, leader.width)
            contacts = np.flatnonzero(gap < 0.)
            if not len(contacts):
                continue
            record = dict(version=VERSION, follower_id=identity, leader_id=leader_id,
                source_frame_id=scene.frame_id, source_time=scene.time,
                native_lane_id=lane_id, settings=settings(),
                activation_prediction_horizon_s=float(times[-1]),
                free_first_pair_contact_s=float(times[contacts[0]]),
                free_pair_contact_within_MPC3s=bool(times[contacts[0]] <= 3.+_EPS),
                free_pair_min_gap_m=float(gap.min()),
                current_station_m=station, current_leader_station_m=rows[ahead][0],
                ego_is_not_a_leader=True, no_safety_label_inferred=True,
                total_NPC_jerk_not_claimed_bounded=True,
                mean_only_not_joint_Gaussian_posterior=True,
                free_EKF_posterior_and_covariance_not_changed=True)
            record['free_trajectory_source'] = original.diagnostics[identity].get('trajectory_source')
            if gap[0] < 0.:
                record.update(applied=False, reason='observed_pair_already_overlapping')
            else:
                try:
                    corrected, evidence = _correct_pair(actor, leader, free, leader_curve,
                        times, lanes[lane_id].center)
                except _Unavailable as exc:
                    record.update(applied=False, reason=str(exc))
                    if exc.evidence is not None:
                        record['abstention_evidence'] = exc.evidence
                else:
                    record.update(applied=True, **evidence)
                    record['free_trajectory'] = free.tolist()
                    trajectories[identity] = corrected
                    diagnostics[identity] = deepcopy(diagnostics[identity])
                    diagnostics[identity]['trajectory_source'] = 'free_map_kinematic_mean_with_same_native_lane_npc_following'
                    diagnostics[identity]['npc_following_mean'] = record
            records.append(record)
    # Keep full free means and integration traces only on the changed actor;
    # the global trace contains compact pair summaries, avoiding duplication.
    diagnostics['npc_following_mean'] = dict(version=VERSION, enabled=True,
        source_frame_id=scene.frame_id, source_time=scene.time, settings=settings(),
        pair_count=len(records), applied_pair_count=sum(row['applied'] for row in records),
        pairs=[{key:value for key,value in row.items() if key not in
            ('free_trajectory', 'integration_trace', 'settings')} for row in records],
        skipped_actor_reasons=skipped,
        skipped_native_domain_evidence=skipped_domain,
        uncertainty='free EKF retained; corrected interaction mean has no calibrated joint covariance')
    return replace(original, trajectories=trajectories, diagnostics=diagnostics)


def _native_forward_vehicle(actor,lane):
    if actor.kind!='vehicle' or actor.lane_id!=lane.id:
        return False
    _native_stations(actor.position,lane.center,purpose='current_actor_center',time_s=0.)
    _,lateral,tangent=project_polyline(actor.position,lane.center)
    forward=np.array([math.cos(tangent),math.sin(tangent)])
    return (abs(lateral)<=lane.width/2+_EPS
        and math.cos(actor.heading-tangent)>=math.cos(math.pi/4)
        and (np.linalg.norm(actor.velocity)<=.05
             or actor.velocity@forward>=.7*np.linalg.norm(actor.velocity)))


def _current_intersection_cap_station(point,lane,endpoint,corridor):
    """Register a current clipped point against an actual native polygon cap.

    This is not a new native projection domain. A public cap can be oblique
    to its sampled center chord. Only the caller's actual body/polygon
    intersection may use this finite cap station; future paths retain the
    original native-domain checks.
    """
    from shapely.geometry import Point
    line=clean_polyline(lane.center);points=np.asarray(lane.polygon,float)
    point=np.asarray(point,float)
    if endpoint not in ('start','end') or point.shape!=(2,) or not np.isfinite(point).all():return None
    at=line[0] if endpoint=='start' else line[-1]
    length=float(polyline_lengths(line)[-1])
    station=float(project_polyline(point,line)[0])
    if (endpoint=='start' and station>_EPS) or (endpoint=='end' and station<length-_EPS):return None
    caps=[]
    for index,a in enumerate(points):
        b=points[(index+1)%len(points)];edge=b-a
        edge_length=float(np.linalg.norm(edge))
        if edge_length<=_EPS:continue
        midpoint=(a+b)/2.;residual=float(np.linalg.norm(midpoint-at))
        if residual<=_EPS:caps.append((a,b,edge,edge_length,residual))
    if len(caps)!=1:return None
    a,b,edge,edge_length,registration=caps[0]
    parameter=float((point-a)@edge/(edge@edge))
    if not 0.<=parameter<=1.:return None
    projected=a+parameter*edge
    normal=np.array([-edge[1],edge[0]])/edge_length
    interior=line[1] if endpoint=='start' else line[-2]
    orientation=float((interior-at)@normal)
    if abs(orientation)<=_EPS:return None
    outward=normal if orientation<0. else -normal
    signed_outside=float((point-projected)@outward)
    # GEOS can return a mathematically on-edge intersection a few double
    # ULPs outside its own covers predicate. This source-coordinate arithmetic
    # registration is bounded more tightly than the unchanged EPS; it is not
    # the much larger SDK float32 uncertainty or a physical road buffer.
    ulp=max(abs(float(np.spacing(v))) for v in np.r_[point,a,b,at])
    arithmetic=min(_EPS,8*math.sqrt(2.)*ulp)
    if signed_outside>arithmetic:return None
    polygon_distance=float(corridor.distance(Point(point)))
    if polygon_distance>arithmetic:return None
    return dict(endpoint=endpoint,registered_station_m=0. if endpoint=='start' else length,
        point_world_xy_m=point.tolist(),original_cap_endpoints_world_xy_m=[a.tolist(),b.tolist()],
        cap_segment_parameter=parameter,cap_midpoint_to_native_endpoint_residual_m=registration,
        native_center_endpoint_world_xy_m=at.tolist(),signed_outside_actual_cap_m=signed_outside,
        cap_projection_reconstruction_distance_m=float(np.linalg.norm(point-projected)),
        original_polygon_covers_point=bool(corridor.covers(Point(point))),
        original_polygon_distance_m=polygon_distance,float64_arithmetic_registration_bound_m=arithmetic,
        existing_numerical_precision_m=_EPS,
        provenance='current_actual_body_intersection_original_native_polygon',
        scope='current_occupancy_station_only;not_future_path_or_body_domain',
        polygon_modified=False,point_coordinates_modified=False)


def _current_lane_occupants(lane,actors):
    """Current physical occupancy, including objects unable to be leaders.

    Native IDs do not overrule an observed body intruding from another lane.
    Pedestrians use their physical circle radius with a conservative enclosing
    polygon for station bounds, rather than their smaller display rectangle.
    """
    import shapely
    from shapely.geometry import Point,Polygon
    from .geometry import actor_shape
    corridor=Polygon(lane.polygon)
    result={}
    for actor in actors:
        primitive='physical_rectangle'
        if actor.kind=='pedestrian':
            radius=actor.radius or actor.width/2
            center=Point(actor.position)
            if center.distance(corridor)>radius:
                continue
            # Each edge is outside/on the actual circle. This enclosure is
            # used only to conservatively block an invalid leader selection.
            shape=center.buffer(radius/math.cos(math.pi/64),quad_segs=16)
            primitive='physical_circle_conservative_station_enclosure'
        else:
            shape=actor_shape(actor)
        occupied=shape.intersection(corridor)
        if occupied.is_empty or occupied.area<=0.:
            continue
        points=shapely.get_coordinates(occupied)
        registrations=[]
        try:
            stations=_native_stations(points,lane.center,
                purpose='current_physical_occupancy',time_s=0.)
        except _Unavailable:
            stations=np.empty(len(points))
            for index,point in enumerate(points):
                try:
                    stations[index]=_native_stations(point,lane.center,
                        purpose='current_physical_occupancy',time_s=0.)[0]
                except _Unavailable as exc:
                    proof=_current_intersection_cap_station(point,lane,
                        (exc.evidence or {}).get('endpoint'),corridor)
                    if proof is None:raise
                    stations[index]=proof['registered_station_m']
                    registrations.append(dict(intersection_point_index=index,**proof))
        result[actor.id]=dict(actor=actor,rear_s=float(np.min(stations)),
            front_s=float(np.max(stations)),primitive=primitive,
            observed_native_lane_id=actor.lane_id,
            current_geometry_overlaps_this_native_corridor=True)
        if registrations:result[actor.id]['native_cap_station_registrations']=registrations
    return result


def _established_ego_history(scene,follower,lane):
    """Only actual online history samples, not a no-cut-in guarantee."""
    from shapely.geometry import Polygon
    corridor=Polygon(lane.polygon)
    ego_history={row['time']:row for row in scene.ego.history
                 if row.get('observed') is True and math.isfinite(row.get('time',float('nan')))}
    other_history={row['time']:row for row in follower.history
                   if row.get('observed') is True and math.isfinite(row.get('time',float('nan')))}
    try:
        sequence=follower.kinematic_observation['causal_sequence_start']
        current=follower.kinematic_observation['source']
        start=float(sequence['world_elapsed_s']-sequence['episode_start_elapsed_s'])
        same_epoch=(sequence['episode_id']==current['episode_id'] and
            sequence['episode_start_elapsed_s']==current['episode_start_elapsed_s'])
    except (KeyError,TypeError):
        raise _Unavailable('ego_leader_follower_causal_sequence_unknown') from None
    if not same_epoch or not math.isfinite(start) or start>scene.time+_EPS:
        raise _Unavailable('ego_leader_follower_causal_sequence_invalid')
    common=sorted(time for time in ego_history.keys()&other_history.keys()
        if max(scene.time-3.,start)-_EPS<=time<scene.time-_EPS)
    anchors=[time for time in common if time<=scene.time-settings()['reaction_s']+_EPS]
    if not anchors:
        raise _Unavailable('ego_leader_lacks_observed_reaction_period_history')
    times=[time for time in common if time>=anchors[-1]]
    times.append(float(scene.time))
    gaps=np.diff(times)
    if np.any(gaps>.5+_EPS) or np.any(gaps<=0.):
        raise _Unavailable('ego_leader_observed_history_gap',dict(sample_times_s=times,
            sample_gaps_s=gaps.tolist(),maximum_observed_history_gap_s=.5))
    evidence=[]
    for time in times:
        observations=[]
        for actor,history in ((scene.ego,ego_history),(follower,other_history)):
            if time==scene.time:
                position,velocity,heading=actor.position,actor.velocity,actor.heading
            else:
                item=history[time]
                position=np.asarray(item['position'],float)
                velocity=np.asarray(item['velocity'],float)
                heading=float(item['heading'])
            if (position.shape!=(2,) or velocity.shape!=(2,) or not np.isfinite(position).all()
                    or not np.isfinite(velocity).all() or not math.isfinite(heading)):
                raise _Unavailable('ego_leader_history_motion_is_not_finite')
            corners=rectangle_corners(position,heading,actor.length,actor.width)
            _native_stations(corners,lane.center,purpose='observed_ego_leader_history_body',
                time_s=float(time-scene.time))
            station,_,tangent=project_polyline(position,lane.center)
            forward=np.array([math.cos(tangent),math.sin(tangent)])
            if (math.cos(heading-tangent)<math.cos(math.pi/4)
                    or (np.linalg.norm(velocity)>.05
                        and velocity@forward<.7*np.linalg.norm(velocity))):
                raise _Unavailable('ego_leader_history_not_native_forward_motion')
            if not corridor.buffer(_EPS).covers(Polygon(corners)):
                raise _Unavailable('ego_leader_history_body_outside_current_native_corridor')
            observations.append(float(station))
        if observations[0]<=observations[1]+_EPS:
            raise _Unavailable('ego_leader_observed_order_not_established')
        evidence.append(dict(time_s=float(time),ego_station_m=observations[0],
            follower_station_m=observations[1]))
    return dict(sample_times_s=times,sample_gaps_s=gaps.tolist(),
        observed_history_span_s=float(scene.time-times[0]),reaction_period_s=settings()['reaction_s'],
        follower_causal_sequence_start_time_s=start,
        maximum_observed_history_gap_s=.5,samples=evidence,
        historical_native_lane_id_not_assumed=True,
        membership_evidence='observed_full_bodies_in_current_public_native_polygon',
        limitation='discrete_observation_evidence;not_continuous_no_cut_in_proof')


def _native_parallel_pose_curve(state,times,lane):
    """Pure finite native geometry; ``state`` is not labelled an observation.

    Geometry/body/source validation belongs to the caller. No lane is chosen
    past the current native center domain,even if successors are available.
    """
    from .prediction import _curve,_projection,_curve_state
    source=np.asarray(state,float).copy();times=np.asarray(times,float)
    if (source.shape!=(4,) or not np.isfinite(source).all() or source[3]<0.
            or times.ndim!=1 or len(times)<2 or times[0]!=0. or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0.)):
        raise ValueError('native parallel geometry needs a finite initial pose/speed and forward time grid')
    speed=float(source[3])
    reference=_curve(lane.center)
    u0,d0,theta0=_projection(source[:2],reference)
    center0,_,_,_=_curve_state(reference,u0)
    normal0=np.array([-math.sin(theta0),math.cos(theta0)])
    offset0=center0+d0*normal0
    registration=source[:2]-offset0
    if np.linalg.norm(registration)>_EPS:
        raise _Unavailable('ego_leader_parallel_source_projection_not_registered',
            dict(residual_world_xy_m=registration.tolist(),existing_numerical_precision_m=_EPS))
    dense_times=_integration_grid(times,settings()['integration_s'])
    dense_prior=[source.copy()]
    parameter=float(u0)
    def metric(u):
        if not 0.<=u<=reference.arc[-1]:
            if u>reference.arc[-1] and len(lane.successors)>1:
                raise _Unavailable('ego_leader_prior_requires_ambiguous_native_successor')
            raise _Unavailable('ego_leader_parallel_native_reference_domain_exceeded')
        curvature,scale=reference.metric(u)
        value=(1-curvature*d0)*scale
        if not math.isfinite(value) or value<.1:
            raise _Unavailable('ego_leader_parallel_native_offset_singular')
        return value
    metric(parameter)
    for duration in np.diff(dense_times):
        if speed==0.:
            dense_prior.append(source.copy())
            continue
        first=speed/metric(parameter)
        predictor=parameter+duration*first
        second=speed/metric(predictor)
        parameter=parameter+duration*(first+second)/2.
        metric(parameter)
        center,theta,_,_=_curve_state(reference,parameter)
        position=source[:2]+(center+d0*np.array([-math.sin(theta),math.cos(theta)])-offset0)
        heading=float(wrap_angle(source[2]+wrap_angle(theta-theta0)))
        dense_prior.append(np.r_[position,heading,speed])
    dense_prior=np.asarray(dense_prior)
    indices=np.searchsorted(dense_times,times)
    if not np.array_equal(dense_times[indices],times):
        raise _Unavailable('ego_leader_parallel_output_knots_do_not_match_source_horizon')
    curve=dense_prior[indices]
    chord_speed=np.linalg.norm(np.diff(dense_prior[:,:2],axis=0),axis=1)/np.diff(dense_times)
    return curve,dict(native_offset_m=float(d0),native_heading_rad=float(theta0),
        normal_world_xy=normal0.tolist(),registration_world_xy_m=registration.tolist(),
        maximum_interval_chord_speed_difference_mps=float(np.max(abs(chord_speed-speed))),
        zero_speed_pose_exact=bool(np.array_equal(dense_prior,np.tile(source,(len(dense_times),1)))) if speed==0. else None)


def _current_ego_constant_speed_prior(scene,times,map_predictor):
    """Constant speed on the current native offset, without a recenter goal.

    Source velocity/acceleration remain observations. Holding future native d
    and body-heading offset is an explicit private prior, not a measurement
    that current lateral velocity or current acceleration equals zero.
    """
    from shapely.geometry import Polygon
    ego=scene.ego
    lane=next((item for item in scene.lanes if item.id==ego.lane_id),None)
    if lane is None or not _native_forward_vehicle(ego,lane):
        raise _Unavailable('ego_leader_not_a_current_native_forward_vehicle')
    speed=float(np.linalg.norm(ego.velocity))
    curve,facts=_native_parallel_pose_curve(np.r_[ego.position,ego.heading,speed],times,lane)
    dense_times=_integration_grid(times,settings()['integration_s'])
    geometry=dict(method='public_native_constant_lateral_offset_parallel_curve',
        formula='c(u)=r(u)+d0*n(u);du/dt=v0/((1-kappa*d0)*g);psi=psi0+theta(u)-theta(u0)',
        native_lane_id=lane.id,frozen_native_offset_m=facts['native_offset_m'],
        current_observed_lateral_velocity_mps=float(ego.velocity@np.asarray(facts['normal_world_xy'])),
        future_lateral_offset_constant_is_prior_not_observed_zero_velocity=True,
        future_body_heading_offset_rad=float(wrap_angle(ego.heading-facts['native_heading_rad'])),
        source_projection_registration_residual_world_xy_m=facts['registration_world_xy_m'],
        source_registration_is_chart_anchor_not_map_buffer=True,
        no_lateral_center_attraction=True,no_public_lane_extension=True,
        numerical_integration_s=settings()['integration_s'],
        maximum_interval_chord_speed_difference_mps=facts['maximum_interval_chord_speed_difference_mps'],
        zero_speed_pose_exact=facts['zero_speed_pose_exact'])
    road=Polygon(lane.polygon).buffer(_EPS)
    support=_native_front_body_support(scene);overhang=[];all_raw_union_covers=True
    for time in dense_times:
        state=np.array([np.interp(time,times,curve[:,0]),np.interp(time,times,curve[:,1]),
            np.interp(time,times,np.unwrap(curve[:,2]))])
        corners=rectangle_corners(state[:2],state[2],ego.length,ego.width)
        body=Polygon(corners)
        all_raw_union_covers=all_raw_union_covers and support['road'].covers(body)
        try:
            _native_stations(corners,lane.center,purpose='ego_leader_constant_speed_body',time_s=time)
            if not road.covers(body):
                raise _Unavailable('ego_leader_constant_speed_body_outside_native_corridor',
                    dict(first_outside_time_s=float(time),map_geometry=geometry))
        except _Unavailable:
            _,proof=_front_body_overhang_rear_station(state,ego,support,time_s=time)
            overhang.append(proof)
    if overhang and not all_raw_union_covers:
        raise _Unavailable('ego_leader_front_body_union_not_raw_covering_entire_dense_prior')
    if (not np.array_equal(curve[0],[*ego.position,ego.heading,speed])
            or not np.array_equal(curve[:,3],np.full(len(times),speed))):
        raise _Unavailable('ego_leader_prior_did_not_preserve_observed_source_or_constant_speed')
    evidence=dict(map_geometry=geometry,
        observed_current_velocity_world_xy_mps=ego.velocity.tolist(),
        observed_current_acceleration_world_xy_mps2=ego.acceleration.tolist(),
        future_longitudinal_acceleration_prior_mps2=0.,prior_is_not_a_measurement=True,
        prior_track_is_not_EKF_posterior=True,ego_plan_or_actual_future_used=False,
        all_dense_body_corners_within_current_native_polygon=not any(
            item['front_overhang_outside_current_native_area_m2']>0. for item in overhang),
        limitation='uncalibrated_constant_speed_lane_following_prior;not_guaranteed_ego_or_other_driver_behavior')
    if overhang:evidence['front_body_overhang_support']=_front_body_support_evidence(support,overhang)
    return curve,evidence


def _apply_established_ego_leader_mean(scene,original,map_predictor,*,
                                       ego_prior_provider=None,ego_response_ids=None):
    if original.frame_id!=scene.frame_id or original.time!=scene.time:
        raise ValueError('Current ego leader mean must bind its original source')
    if map_predictor is None or not callable(getattr(map_predictor,'_mapped',None)):
        raise ValueError('Current ego leader mean requires the current configured map predictor')
    if scene.ego.id in original.actors or scene.ego.id in original.trajectories:
        raise ValueError('Ego leader prior must never be an output prediction target')
    if ego_response_ids is not None:
        if not isinstance(ego_response_ids,(list,tuple,set,frozenset)) or any(
                not isinstance(value,str) for value in ego_response_ids):
            raise ValueError('ego_response_ids must contain explicit actor IDs')
        ego_response_ids=frozenset(ego_response_ids)
    times=np.asarray(original.times,float)
    trajectories=dict(original.trajectories);diagnostics=dict(original.diagnostics)
    lanes={lane.id:lane for lane in scene.lanes}
    groups={};skipped={};records=[];occupancy_errors={};occupancy_registrations={}
    for identity,actor in original.actors.items():
        if actor.kind!='vehicle':continue
        lane=lanes.get(actor.lane_id)
        if lane is None:
            skipped[identity]='unknown_current_native_lane';continue
        try:forward=_native_forward_vehicle(actor,lane)
        except _Unavailable as exc:
            skipped[identity]=str(exc);continue
        if not forward:
            skipped[identity]='not_current_native_lane_forward_motion';continue
        station=project_polyline(actor.position,lane.center)[0]
        groups.setdefault(lane.id,[]).append((station,identity,actor))
    ego_prior=None;ego_prior_evidence=None;ego_prior_error=None
    for lane_id,followers in groups.items():
        lane=lanes[lane_id]
        try:occupants=_current_lane_occupants(lane,list(original.actors.values())+[scene.ego])
        except _Unavailable as exc:
            occupancy_errors[lane_id]=dict(reason=str(exc),evidence=exc.evidence)
            for _,identity,_ in followers:skipped[identity]='current_physical_occupant_native_domain_unavailable'
            continue
        registered=[dict(actor_id=identity,registrations=item['native_cap_station_registrations'])
            for identity,item in occupants.items() if item.get('native_cap_station_registrations')]
        if registered:occupancy_registrations[lane_id]=registered
        for station,identity,actor in sorted(followers,reverse=True,key=lambda value:value[0]):
            own=occupants.get(identity)
            if own is None:
                skipped[identity]='current_follower_body_not_in_native_corridor';continue
            ahead=sorted((item for key,item in occupants.items()
                if key!=identity and item['front_s']>station+_EPS),
                key=lambda item:(item['rear_s'],item['actor'].id))
            if not ahead:continue
            nearest=ahead[0];leader=nearest['actor'];is_ego=leader.id==scene.ego.id
            record=dict(version=ESTABLISHED_EGO_VERSION,follower_id=identity,leader_id=leader.id,
                source_frame_id=scene.frame_id,source_time=scene.time,native_lane_id=lane_id,
                settings=settings(),ego_is_leader=is_ego,ego_is_not_an_output_target=True,
                nearest_current_physical_occupant=dict(id=leader.id,kind=leader.kind,
                    observed_native_lane_id=leader.lane_id,primitive=nearest['primitive'],
                    occupied_native_interval_m=[nearest['rear_s'],nearest['front_s']]),
                current_station_m=float(station),
                no_safety_label_inferred=True,mean_only_not_joint_Gaussian_posterior=True,
                free_EKF_posterior_and_covariance_not_changed=True,total_NPC_jerk_not_claimed_bounded=True)
            try:
                if nearest['rear_s']<=own['front_s']+_EPS:
                    raise _Unavailable('nearest_current_occupant_longitudinally_overlaps_follower')
                if len(ahead)>1 and abs(ahead[1]['rear_s']-nearest['rear_s'])<=1e-6:
                    raise _Unavailable('ambiguous_nearest_current_physical_occupant')
                if not _native_forward_vehicle(leader,lane):
                    raise _Unavailable('nearest_current_occupant_not_a_same_native_forward_vehicle')
                if not _known(actor,scene):
                    raise _Unavailable('current_causal_follower_motion_unknown')
                if is_ego:
                    if ego_response_ids is not None and identity not in ego_response_ids:
                        raise _Unavailable('ego_candidate_response_not_qualified')
                    record['established_ego_history']=_established_ego_history(scene,actor,lane)
                    if ego_prior_error is not None:raise ego_prior_error
                    if ego_prior is None:
                        try:
                            provider=(_current_ego_constant_speed_prior if ego_prior_provider is None
                                      else ego_prior_provider)
                            ego_prior,ego_prior_evidence=provider(scene,times,map_predictor)
                            if ego_prior_provider is not None:
                                ego_prior=np.asarray(ego_prior,float)
                                if (ego_prior.shape!=(len(times),4) or not np.isfinite(ego_prior).all()
                                        or np.any(ego_prior[:,3]<0.) or not isinstance(ego_prior_evidence,dict)
                                        or not np.array_equal(ego_prior[0],[*scene.ego.position,
                                            scene.ego.heading,np.linalg.norm(scene.ego.velocity)])):
                                    raise ValueError('private ego prior must preserve exact current source and full time grid')
                        except _Unavailable as exc:
                            ego_prior_error=exc;raise
                    leader_curve=ego_prior
                    record['ego_leader_prior']=ego_prior_evidence
                else:
                    if not _known(leader,scene):
                        raise _Unavailable('nearest_current_causal_leader_motion_unknown')
                    leader_curve=np.asarray(trajectories[leader.id])
                free=np.asarray(original.trajectories[identity])
                gap,_=rectangle_gap(free,leader_curve,actor.length,actor.width,leader.length,leader.width)
                contacts=np.flatnonzero(gap<0.)
                if not len(contacts):
                    raise _Unavailable('free_mean_does_not_contact_nearest_current_leader')
                record.update(activation_prediction_horizon_s=float(times[-1]),
                    free_first_pair_contact_s=float(times[contacts[0]]),
                    free_pair_contact_within_MPC3s=bool(times[contacts[0]]<=3.+_EPS),
                    free_pair_min_gap_m=float(gap.min()),
                    free_trajectory_source=original.diagnostics[identity].get('trajectory_source'))
                if gap[0]<=0.:
                    raise _Unavailable('observed_pair_already_touching_or_overlapping')
                corrected,evidence=_correct_pair(actor,leader,free,leader_curve,times,lane.center,
                    preserve_reaction_prefix=True,leader_front_body_support=(
                        _native_front_body_support(scene) if is_ego
                        and ego_prior_evidence.get('front_body_overhang_support') else None))
            except _Unavailable as exc:
                record.update(applied=False,reason=str(exc))
                if exc.evidence is not None:record['abstention_evidence']=exc.evidence
            else:
                record.update(applied=True,**evidence,free_trajectory=free.tolist(),
                    original_reaction_prefix_exact=True,
                    reaction_prefix_method='original_declared_free_states_carried_through_integration_knots;no_posthoc_override')
                if is_ego:record['ego_leader_prior_trajectory']=leader_curve.tolist()
                trajectories[identity]=corrected
                diagnostics[identity]=deepcopy(diagnostics[identity])
                diagnostics[identity]['trajectory_source']='free_map_kinematic_mean_with_nearest_current_physical_leader'
                diagnostics[identity]['npc_following_mean']=record
            records.append(record)
    diagnostics['npc_following_mean']=dict(version=ESTABLISHED_EGO_VERSION,enabled=True,
        current_ego_leader_enabled=True,source_frame_id=scene.frame_id,source_time=scene.time,
        settings=settings(),pair_count=len(records),applied_pair_count=sum(row['applied'] for row in records),
        pairs=[{key:value for key,value in row.items() if key not in
            ('free_trajectory','integration_trace','settings','ego_leader_prior_trajectory')} for row in records],
        skipped_actor_reasons=skipped,current_occupancy_domain_abstentions=occupancy_errors,
        ego_is_not_an_output_target=True,objects_added_or_omitted=False,
        uncertainty='free EKF retained; conditional following mean has no calibrated joint covariance or collision guarantee')
    if occupancy_registrations:
        diagnostics['npc_following_mean']['current_occupancy_native_cap_registrations']=occupancy_registrations
    return replace(original,trajectories=trajectories,diagnostics=diagnostics)
