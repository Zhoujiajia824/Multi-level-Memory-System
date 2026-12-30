"""Observed-blocker bypass with a bounded native lane permission and return.

This is a geometric/traffic proposal for the same MPC, never an executable
trajectory or a safety certificate. Native opposing lanes retain their heading.
No scenario label, scorer, hidden agent policy or future logged state is read.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .geometry import (actor_shape, clean_polyline, covers_at_coordinate_precision, polyline_lengths,
                       project_polyline, rectangle_corners, sample_polyline, wrap_angle)
from .quintic_reference import frame_geometry, initial_lateral_state, quintic_offsets, spatial_samples
from .borrowing_timing import (make_timing_clock,validate_timing_clock,sample_timing_clock,
    timing_source_status,timing_clock_completion,timing_return_geometry,timing_clock_geometry,
    sample_bounded_return_timing,bounded_return_geometry,TimingCoverageError,TimingActuatorError,
    _make_candidate_clock_view)
from .interplan_contract_status import registered_contract_status


SCHEMA = 'interplan-temporary-borrowing-1'
DEFAULTS = dict(blocker_speed_mps=.3, stationary_history_s=.8, lookahead_m=65.,
    pedestrian_stationary_speed_mps=.1,
    rear_m=20., hazard_front_m=120., body_clearance_m=.3, maximum_offset_m=5.5,
    maximum_speed_mps=5., minimum_candidate_speed_mps=1.5,
    traversal_speed_fraction=.8,progress_acceleration=1.5,progress_jerk=3.5,
    maximum_duration_s=18., return_blend_m=15., prediction_step_s=.2,
    oncoming_acceleration_bound_mps2=1., time_margin_s=1.,
    completion_lateral_m=.35, completion_heading_rad=.15, completion_hold_s=.3,
    unknown_arrival_gate=False)


def _clearance_at_coordinate_precision(first,second,threshold,raw_distance=None):
    """Preserve a physical clearance boundary up to coordinate roundoff only.

    No geometry is expanded. Both the original and locally translated GEOS
    distance must be within the existing float64 coordinate-ULP bound of the
    unchanged threshold. Real deficits outside that bound remain conflicts.
    """
    distance=float(first.distance(second)) if raw_distance is None else float(raw_distance)
    evidence=dict(raw_distance_m=distance,threshold_m=float(threshold),roundoff_qualified=False)
    if (not math.isfinite(distance) or not math.isfinite(float(threshold))
            or first.is_empty or second.is_empty or not first.is_valid or not second.is_valid):
        evidence['reason']='invalid_clearance_geometry_or_distance'
        return False,evidence
    if distance>=threshold:
        return True,evidence
    values=(*first.bounds,*second.bounds)
    if not np.isfinite(values).all():
        evidence['reason']='nonfinite_clearance_coordinates'
        return False,evidence
    scale=max(1.,*(abs(float(value)) for value in values))
    bound=16.*float(np.spacing(scale));deficit=float(threshold-distance)
    evidence.update(raw_deficit_m=deficit,coordinate_roundoff_bound_m=bound)
    if deficit>bound:
        return False,evidence
    from shapely.affinity import translate
    origin=first.centroid
    local_first=translate(first,xoff=-origin.x,yoff=-origin.y)
    local_second=translate(second,xoff=-origin.x,yoff=-origin.y)
    local_distance=float(local_first.distance(local_second))
    evidence['local_distance_m']=local_distance
    accepted=math.isfinite(local_distance) and threshold-local_distance<=bound
    evidence['roundoff_qualified']=bool(accepted)
    return bool(accepted),evidence


@dataclass
class BorrowingResult:
    world_path: np.ndarray
    diagnostics: dict
    revision: int = 0
    timing: dict | None = None
    timing_points: np.ndarray | None = None


@dataclass(frozen=True)
class _GeneratedPathStations:
    path_key: tuple
    stations: np.ndarray


def _polygon(lane):
    return Polygon(np.asarray(lane.polygon, float))


_OFFSET_BASIS_CACHE_SIZE=8
_OFFSET_BASIS_ENTRY_BYTES=256*1024


@lru_cache(maxsize=_OFFSET_BASIS_CACHE_SIZE)
def _cached_offset_basis(route_shape,route_dtype,route_bytes,ss_shape,ss_dtype,ss_bytes):
    """Only exact immutable coordinates; no scene, traffic or permission."""
    route=np.frombuffer(route_bytes,dtype=np.dtype(route_dtype)).reshape(route_shape)
    ss=np.frombuffer(ss_bytes,dtype=np.dtype(ss_dtype)).reshape(ss_shape)
    base=sample_polyline(route,ss)
    heading=project_polyline(base,route)[2]
    normal=np.c_[-np.sin(heading),np.cos(heading)]
    # Byte-backed arrays cannot be made writable by a caller. The small entry
    # limit below bounds key+base+normal payload to at most 2 MiB in the LRU.
    return tuple(np.frombuffer(value.tobytes(),dtype=value.dtype).reshape(value.shape)
                 for value in (base,normal))


def _offset_world(route, ss, dd):
    route_array=np.asarray(route);stations=np.asarray(ss)
    payload=route_array.nbytes+stations.nbytes+32*stations.size
    if (not route_array.dtype.hasobject and not stations.dtype.hasobject
            and payload<=_OFFSET_BASIS_ENTRY_BYTES):
        base,normal=_cached_offset_basis(route_array.shape,route_array.dtype.str,route_array.tobytes(),
            stations.shape,stations.dtype.str,stations.tobytes())
    else:
        base=sample_polyline(route,ss)
        heading=project_polyline(base,route)[2]
        normal=np.c_[-np.sin(heading),np.cos(heading)]
    return base+normal*np.asarray(dd)[:,None]


def c2_source_tail_paths(route,path,source_stations,return_s,amplitude):
    """Two pure reference hypotheses; no permission, traffic or clock state.

    Stations are the original generated samples, never a nearest projection
    onto a potentially repeated route. The unchanged endpoint and prefix are
    copied exactly; only the interior of the existing 25m tail is displaced.
    """
    path=np.asarray(path);route=np.asarray(route,float)
    if (not isinstance(source_stations,_GeneratedPathStations)
            or source_stations.path_key!=(path.shape,path.dtype.str,path.tobytes())):
        raise ValueError('Source tail needs matching generated path stations')
    stations=source_stations.stations
    if (stations.shape!=(len(path),) or not np.isfinite(stations).all()
            or np.any(np.diff(stations)<=0.)
            or isinstance(return_s,(bool,np.bool_)) or not isinstance(return_s,(int,float))
            or not math.isfinite(return_s) or not stations[0]<=return_s<stations[-1]
            or isinstance(amplitude,(bool,np.bool_)) or not isinstance(amplitude,(int,float))
            or not math.isfinite(amplitude) or amplitude<=0.):
        raise ValueError('Source tail requires finite generated coverage and positive amplitude')
    # A partial bump would change the terminal boundary rather than connect
    # the existing tail. Missing original source-route coverage is rejected.
    if stations[-1]<return_s+25.:
        return
    # The generated station selects its directed occurrence even when the
    # source route crosses or repeats a world position. Do not recover a
    # tangent by a global nearest-point projection of sampled coordinates.
    route=clean_polyline(route);arc=polyline_lengths(route)
    if not np.isfinite(route).all() or stations[0]<0. or stations[-1]>arc[-1]:
        raise ValueError('Source tail stations exceed the original route coverage')
    segment=np.clip(np.searchsorted(arc,stations,side='right')-1,0,len(route)-2)
    delta=np.diff(route,axis=0)[segment]
    heading=np.arctan2(delta[:,1],delta[:,0])
    normal=np.c_[-np.sin(heading),np.cos(heading)]
    u=np.clip((stations-return_s)/25.,0.,1.)
    weight=64.*u**3*(1.-u)**3
    interior=(stations>return_s)&(stations<return_s+25.)
    for signed in (float(amplitude),-float(amplitude)):
        candidate=path.copy()
        candidate[interior]+=signed*weight[interior,None]*normal[interior]
        support=_GeneratedPathStations((candidate.shape,candidate.dtype.str,candidate.tobytes()),stations)
        yield signed,candidate,support


class BorrowingManager:
    """Keep one causal out/pass/return intent across ordinary semantic requests."""

    def __init__(self, config):
        self.config = config
        options = config.get('interplan', {}).get('temporary_oncoming_borrowing', {})
        if not isinstance(options,dict):
            raise ValueError('interplan.temporary_oncoming_borrowing must be an options object')
        self.enabled = config.get('platform') == 'interplan' and options.get('enabled') is True
        self.p = {**DEFAULTS, **{key: value for key, value in options.items() if key in DEFAULTS}}
        for name,value in self.p.items():
            if name=='unknown_arrival_gate':
                if type(value) is not bool:raise ValueError('unknown_arrival_gate must be boolean')
            elif isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0.:
                raise ValueError('Borrowing '+name+' must be finite positive numeric')
        if (self.p['traversal_speed_fraction']>1. or self.p['hazard_front_m']>120.
                or self.p['rear_m']>20. or self.p['maximum_duration_s']>30.
                or self.p['maximum_offset_m']>8. or self.p['lookahead_m']>100.):
            raise ValueError('Borrowing options exceed the bounded implementation domain')
        self.state = None
        self.pending = None
        self.last_diagnostics = {}
        self._revision = 0
        self._prepared_key = None
        self._prepared = None
        self._selected_key = self._selected = None
        self._geometry_key=self._geometry_proposal=None
        self._last_selected_path_key=None
        self._alternative_key=self._alternative_geometry=None
        self._body_geometry_epoch=None
        self._body_geometry_cache={}
        self.departure_hold=None

    def export_state(self):
        return deepcopy(dict(state=self.state, pending=self.pending,
            last_diagnostics=self.last_diagnostics, revision=self._revision,
            last_selected_path_key=self._last_selected_path_key,departure_hold=self.departure_hold))

    def import_state(self, state):
        self.state = deepcopy(state.get('state'))
        self.pending = deepcopy(state.get('pending'))
        self.departure_hold=deepcopy(state.get('departure_hold'))
        self.last_diagnostics = deepcopy(state.get('last_diagnostics', {}))
        self._revision = int(state.get('revision', 0))
        self._prepared_key = self._prepared = None
        self._selected_key = self._selected = None
        self._geometry_key=self._geometry_proposal=None
        self._last_selected_path_key=state.get('last_selected_path_key')
        self._alternative_key=self._alternative_geometry=None
        self._body_geometry_epoch=None
        self._body_geometry_cache={}

    def diagnostics(self):
        return deepcopy(self.last_diagnostics)

    @property
    def is_active(self):
        return self.state is not None and not self.state.get('completed', False)

    def _release_moving_departure_hold(self,scene,value):
        """Release an obsolete budget only from current forward-motion facts."""
        if not self.enabled or self.state is not None or not isinstance(value,dict):return False
        observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
        if (not isinstance(observed,dict) or observed.get('frame_id')!=scene.frame_id
                or isinstance(observed.get('time'),(bool,np.bool_)) or observed.get('time')!=scene.time
                or not isinstance(observed.get('state'),dict)
                or any(observed['state'].get(name) is not None and observed['state'].get(name) is not False
                    for name in ('active','committed','already_committed'))):return False
        status=registered_contract_status(scene)
        if not status['source_bound'] or status['normal_execution_forbidden']:return False
        original=value.get('blockers')
        if not isinstance(original,list) or not original:return False
        identities=[row.get('id') for row in original if isinstance(row,dict)]
        if (len(identities)!=len(original)
                or any(not isinstance(identity,str) or not identity for identity in identities)
                or len(set(identities))!=len(identities)):return False
        actors={actor.id:actor for actor in scene.actors}
        # Absence, low speed, insufficient stationary history and static
        # construction objects cannot be interpreted as observed clearance.
        for identity in identities:
            actor=actors.get(identity)
            if (actor is None or actor.visible is not True or actor.kind not in ('vehicle','bicycle')
                    or np.asarray(actor.velocity).shape!=(2,) or not np.isfinite(actor.velocity).all()
                    or np.linalg.norm(actor.velocity)<=self.p['blocker_speed_mps']):return False
        from .departure_hold import qualified_hold_chart
        chart=qualified_hold_chart(scene,value)
        model=scene.diagnostics.get('interplan_execution_model',{})
        profile_hash=model.get('profile_sha256') if isinstance(model,dict) else None
        if (chart is None or not isinstance(profile_hash,str) or len(profile_hash)!=64
                or chart.get('qualification_evidence',{}).get('profile_sha256')!=profile_hash):return False
        source=self._source(scene)
        if source is None or source[2]!=value.get('source_lane_ids'):return False
        road=source[3].intersection(scene.drivable);route=clean_polyline(scene.route);arc=polyline_lengths(route)
        anchor=float(chart['ego_global_s']);window=float(self.p['lookahead_m'])+20.
        segments=np.diff(route,axis=0);lengths=np.diff(arc)
        used=np.flatnonzero((arc[:-1]<=anchor+window)&(arc[1:]>=anchor-window))
        if not len(used):return False
        evidence=[]
        for identity in identities:
            actor=actors[identity];lane=source[0].get(actor.lane_id)
            if lane is None or actor.lane_id not in source[2]:return False
            body=Polygon(rectangle_corners(actor.position,actor.heading,actor.length,actor.width))
            if not covers_at_coordinate_precision(road,body):return False
            # Use the current original route's bounded occurrence window at
            # the actor, never the short holding chart's clamped endpoint.
            delta=segments[used];size=lengths[used]
            fraction=np.clip(np.einsum('ij,ij->i',actor.position-route[used],delta)/size**2,0.,1.)
            feet=route[used]+fraction[:,None]*delta
            distance=np.linalg.norm(feet-actor.position,axis=1)
            best=int(np.argmin(distance));station=arc[used]+fraction*size
            precision=16.*float(np.spacing(max(1.,float(np.max(np.abs(np.r_[route.ravel(),actor.position]))))))
            tied=np.abs(distance-distance[best])<=precision
            if (np.ptp(station[tied])>precision or not anchor-window<station[best]<anchor+window
                    or not 0.<station[best]<arc[-1]):return False
            foot=feet[best];native=_polygon(lane)
            if not covers_at_coordinate_precision(native,Point(foot)):return False
            center=clean_polyline(lane.center)
            if not LineString(center).is_simple or LineString(center).is_ring:return False
            native_s,_,native_heading=project_polyline(actor.position,center)
            if not 0.<native_s<polyline_lengths(center)[-1]:return False
            tangent=delta[best]/size[best]
            if float(tangent@np.array([math.cos(native_heading),math.sin(native_heading)]))<=0.:return False
            forward=float(actor.velocity@tangent);lateral=float(actor.velocity@np.array([-tangent[1],tangent[0]]))
            if forward<=self.p['blocker_speed_mps'] or forward<=abs(lateral):return False
            evidence.append(dict(actor_id=identity,native_lane_id=actor.lane_id,source_station_s=float(station[best]),
                velocity_world_mps=actor.velocity.tolist(),forward_mps=forward,lateral_mps=lateral,
                source_heading_rad=float(math.atan2(tangent[1],tangent[0])),body_and_foot_on_original_source=True))
        if self._obstacles(scene,route,anchor):return False
        scene.diagnostics['interplan_departure_hold_release']=dict(frame_id=scene.frame_id,time=float(scene.time),
            clear_reason='all_original_blockers_observed_forward_moving_no_stationary_source_blocker',
            holding_front_world=deepcopy(value['holding_front_world']),
            holding_center_reference_world=deepcopy(value['holding_center_reference_world']),
            binding_sha256=hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest(),
            binding_digest=value.get('chart_binding',{}).get('geometry_digest'),
            obstacle_ids=identities,current_motion_evidence=evidence,temporary_permission=False)
        self.departure_hold=None
        return True

    def _departure_hold_summary(self,scene,proposal=None,*,arm=False,suspended=False):
        if not self.enabled or scene.scenario!='interplan':
            self.departure_hold=None;return None
        from .departure_hold import build_departure_hold,current_departure_hold,stopping_budget_witness
        observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
        native=(observed.get('state',{}) if observed.get('frame_id')==scene.frame_id
            and observed.get('time')==scene.time else {})
        if native.get('observed_return_complete') is True or (self.state or {}).get('physical_borrow_started'):
            self.departure_hold=None;return None
        shared=scene.diagnostics.get('interplan_borrowing_approach',{})
        if (self.departure_hold is None and isinstance(shared,dict)
                and shared.get('frame_id')==scene.frame_id and shared.get('time')==scene.time
                and isinstance(shared.get('departure_hold_binding'),dict)):
            candidate=shared['departure_hold_binding']
            # Carry the existence of the shared fixed budget even if its
            # renewed qualification fails. It must not become a new gate.
            self.departure_hold=deepcopy(candidate)
        status=current_departure_hold(self,scene,self.departure_hold)
        if status is None and self.departure_hold is not None:
            if self._release_moving_departure_hold(scene,self.departure_hold):return None
            # Losing a fixed opportunity budget is not permission to move
            # its world cross-section forward or pretend none was bound.
            self.last_diagnostics['departure_hold_unavailable']={'available':False,
                'reason':'previously_bound_departure_hold_no_longer_qualified'}
            return None
        if self.departure_hold is None and arm and proposal is not None:
            candidate=build_departure_hold(self,scene,proposal)
            if candidate is not None:
                witness=stopping_budget_witness(self,scene,candidate)
                if witness['available']:
                    candidate['arming_stop_witness']=witness;self.departure_hold=candidate
                else:
                    self.last_diagnostics['departure_hold_unavailable']=witness
            else:self.last_diagnostics['departure_hold_unavailable']={'available':False,
                'reason':'complete_staging_geometry_or_unique_source_chart_unavailable'}
            status=current_departure_hold(self,scene,self.departure_hold)
        if status is None:
            # A current SDK-confirmed unused cancellation proves there WAS a
            # complete admitted geometry. If even the old necessary 4m gate
            # is now lost, do not invent a new feasible line behind the body.
            reg=native.get('registration',{})
            source=self._source(scene)
            terminal_time=native.get('completion_time');registered_time=reg.get('source_time')
            terminal_bound=(isinstance(terminal_time,(int,float)) and not isinstance(terminal_time,bool)
                and isinstance(registered_time,(int,float)) and not isinstance(registered_time,bool)
                and math.isfinite(terminal_time) and math.isfinite(registered_time)
                and registered_time<=terminal_time<=scene.time)
            if (native.get('phase')=='cancelled' and native.get('active') is False
                    and native.get('cancelled_before_borrow') is True
                    and native.get('observed_return_complete') is False
                    and terminal_bound and reg.get('schema')==SCHEMA
                    and isinstance(reg.get('maneuver_id'),str) and reg['maneuver_id']
                    and reg.get('source_anchor_lane_id')==scene.ego.lane_id
                    and source is not None and reg.get('source_lane_ids')==source[2]
                    and covers_at_coordinate_precision(source[3].intersection(scene.drivable),Polygon(
                        rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width)))):
                route=np.asarray(scene.route,float);s=project_polyline(scene.ego.position,route,heading=scene.ego.heading)[0]
                rows=self._obstacles(scene,route,float(s))
                group=[row for row in rows if row['actor'].id in reg.get('obstacle_ids',[])]
                if group and len(group)==len(reg.get('obstacle_ids',[])):
                    before=min(row['s']-row['along'] for row in group)-scene.ego.length/2-self.p['body_clearance_m']
                    if before-s<4.:
                        status=dict(schema='interplan-source-departure-hold-1',frame_id=scene.frame_id,time=float(scene.time),
                            source_lane_id=scene.ego.lane_id,source_lane_ids=reg['source_lane_ids'],
                            obstacle_ids=reg['obstacle_ids'],past_holding_gate=True,
                            reason='cancelled_departure_has_lost_even_necessary_initial_space',
                            available_outgoing_m=float(before-s),temporary_permission=False)
        if status is None:return None
        suspended=bool(suspended or (native.get('active') is True and native.get('committed') is True))
        return dict(schema='interplan-source-approach-1',frame_id=scene.frame_id,time=float(scene.time),
            phase='staging_budget' if suspended else 'approach',available=False,active=False,
            gap_accepted=False,execution_admitted=False,permission='none',
            source_anchor_lane_id=status['source_lane_id'],source_lane_ids=status['source_lane_ids'],
            obstacle_ids=status['obstacle_ids'],departure_hold=status,holding_gate_suspended=suspended,
            departure_hold_binding=deepcopy(self.departure_hold),
            policy='preserve_verified_departure_geometry_space_on_source_only')

    def _traversal_floor(self,proposal,cap):
        """A numerical re-anchor cannot tighten the selected maneuver's floor."""
        if proposal.get('normal_through_allowed') is False:
            return float(self.p['traversal_speed_fraction'])*float(cap)
        if isinstance(proposal.get('timing_clock'),dict):
            bound=validate_timing_clock(proposal['timing_clock'],proposal['registration'],self.config)
            return float(bound['clock']['parameters']['minimum_speed'])
        value=float(self.p['traversal_speed_fraction'])*float(cap)
        if self.state is not None or proposal.get('already_committed'):
            previous=(self.state if self.state is not None else proposal).get('minimum_traversal_speed_mps')
            if previous is not None:
                if (isinstance(previous,(bool,np.bool_)) or not isinstance(previous,(int,float))
                        or not math.isfinite(previous) or previous<0.):
                    raise ValueError('Committed traversal speed floor must be finite nonnegative m/s')
                value=min(value,float(previous))
        return float(value)

    def _source(self, scene):
        lanes = {lane.id: lane for lane in scene.lanes}
        identity = scene.diagnostics.get('stable_navigation_lane_id', scene.ego.lane_id)
        if identity not in lanes:
            identity = scene.ego.lane_id
        prefix=scene.diagnostics.get('route_association',{}).get('reference_prefix',{}).get('lane_ids',[])
        ids = list(dict.fromkeys(key for key in [*prefix,*scene.route_lane_ids] if key in lanes))
        if identity not in ids:
            ids.insert(0, identity)
        if not ids or any(key not in lanes for key in ids):
            return None
        return lanes, identity, ids, unary_union([_polygon(lanes[key]) for key in ids])

    def _stationary(self, actor):
        if actor.kind == 'static_obstacle':
            return True
        if actor.kind not in ('vehicle', 'bicycle') or np.linalg.norm(actor.velocity) > self.p['blocker_speed_mps']:
            return False
        rows = [row for row in actor.history if 'time' in row and 'velocity' in row]
        if len(rows) < 3 or rows[-1]['time']-rows[0]['time'] < self.p['stationary_history_s']:
            return False
        return all(np.linalg.norm(row['velocity']) <= self.p['blocker_speed_mps'] for row in rows)

    def _obstacles(self, scene, route, ego_s):
        result = []
        for actor in scene.actors:
            if not actor.visible or not self._stationary(actor):
                continue
            s, d, heading = project_polyline(actor.position, route, previous_s=ego_s,
                window=self.p['lookahead_m']+20.)
            phi = float(actor.heading-heading)
            along = actor.length/2*abs(math.cos(phi))+actor.width/2*abs(math.sin(phi))
            across = actor.length/2*abs(math.sin(phi))+actor.width/2*abs(math.cos(phi))
            if (s+along < ego_s-scene.ego.length/2 or s-along > ego_s+self.p['lookahead_m']
                    or abs(d) > across+scene.ego.width/2+self.p['body_clearance_m']):
                continue
            result.append(dict(actor=actor, s=float(s), d=float(d), along=float(along), across=float(across)))
        return sorted(result, key=lambda row: row['s']-row['along'])

    def _path(self, scene, route, out_end, pass_end, return_end, offset, *, with_source_stations=False):
        ego_s, d0, heading = project_polyline(scene.ego.position, route, heading=scene.ego.heading)
        start = initial_lateral_state(scene, route, ego_s, d0, heading)
        if not with_source_stations:
            return self._path_from_boundary(route,ego_s,start,out_end,pass_end,return_end,offset)
        return self._path_from_boundary(route,ego_s,start,out_end,pass_end,return_end,offset,
            with_source_stations=True)

    def _path_from_boundary(self,route,ego_s,start,out_end,pass_end,return_end,offset, *, with_source_stations=False):
        """Pure geometry for an actual or explicitly modelled boundary."""
        total = polyline_lengths(route)[-1]
        ss = spatial_samples(max(0., ego_s-10.), min(total, return_end+25.), .35,
            anchors=(ego_s, out_end, pass_end, return_end))
        dd = np.zeros(len(ss))
        before = ss < ego_s
        dd[before] = start[0]+(ss[before]-ego_s)*start[1]+.5*(ss[before]-ego_s)**2*start[2]
        outgoing = (ss >= ego_s)&(ss <= out_end)
        dd[outgoing] = quintic_offsets(ss[outgoing]-ego_s, out_end-ego_s, start, (offset, 0., 0.))
        middle = (ss > out_end)&(ss < pass_end)
        dd[middle] = offset
        returning = (ss >= pass_end)&(ss <= return_end)
        dd[returning] = quintic_offsets(ss[returning]-pass_end, return_end-pass_end,
            (offset, 0., 0.), (0., 0., 0.))
        raw=_offset_world(route, ss, dd)
        path=clean_polyline(raw)
        if not with_source_stations:return path
        kept=np.r_[True,np.linalg.norm(np.diff(raw,axis=0),axis=1)>1e-7]
        stations=ss[kept].copy();stations.setflags(write=False)
        return path,_GeneratedPathStations((path.shape,path.dtype.str,path.tobytes()),stations)

    def _geometry_ok(self, scene, path, allowed, obstacles, *, source_stations=None, permission_end_s=None):
        headings,_,_=self._body_geometry(scene,path)
        es = project_polyline(scene.ego.position, path)[0]
        arc = polyline_lengths(path)
        indices = np.flatnonzero(arc >= es-1e-5)
        permission_indices=indices
        if source_stations is not None or permission_end_s is not None:
            if (not isinstance(source_stations,_GeneratedPathStations)
                    or source_stations.path_key!=(path.shape,path.dtype.str,path.tobytes())
                    or isinstance(permission_end_s,(bool,np.bool_))
                    or not isinstance(permission_end_s,(int,float)) or not math.isfinite(permission_end_s)):
                raise ValueError('Prepare permission cutoff needs matching generated path stations')
            stations=source_stations.stations
            if (stations.shape!=(len(path),) or not np.isfinite(stations).all()
                    or np.any(np.diff(stations)<=0.) or not stations[0]<=permission_end_s<=stations[-1]):
                raise ValueError('Prepare permission cutoff has no generated source coverage')
            # Include the first node beyond the exact cutoff: no unsampled
            # permission seam is admitted between two original path nodes.
            last=min(len(path)-1,int(np.searchsorted(stations,permission_end_s,side='left')))
            permission_indices=indices[indices<=last]
        native_road=allowed.intersection(scene.drivable)
        if any(not covers_at_coordinate_precision(native_road,Point(path[i])) for i in permission_indices):
            self._geometry_failure=dict(reason='reference_centre_outside_native_permission')
            return False
        road = native_road.buffer(.001)
        if source_stations is not None:
            if any(not covers_at_coordinate_precision(scene.drivable,Point(path[i])) for i in indices):
                self._geometry_failure=dict(reason='reference_centre_outside_physical_road')
                return False
            physical_road=scene.drivable.buffer(.001)
        permission_set=set(permission_indices)
        # An explicitly noncrossable physical marking cannot be overridden by
        # an interPlan virtual/unknown divider permission.
        lines = [LineString(edge['points']) for lane in scene.lanes for edge in lane.boundaries
            if not edge.get('crossable', True) and edge.get('kind') not in ('virtual_lane_boundary','virtual_connection')
            and len(edge.get('points', [])) >= 2]
        blockers = [actor_shape(row['actor']).buffer(self.p['body_clearance_m']) for row in obstacles]
        # Build footprints lazily: most alternative paths fail before their tail.
        for i in indices:
            body = Polygon(rectangle_corners(path[i], headings[i], scene.ego.length, scene.ego.width))
            if source_stations is not None and not physical_road.covers(body):
                self._geometry_failure=dict(reason='physical_road',outside_area=float(body.difference(physical_road).area),
                    body=list(body.exterior.coords))
                return False
            if i in permission_set and not road.covers(body):
                self._geometry_failure=dict(reason='road',outside_area=float(body.difference(road).area),
                    body=list(body.exterior.coords))
                return False
            if any(body.intersects(line) for line in lines) or any(body.intersects(obj) for obj in blockers):
                self._geometry_failure=dict(reason='line_or_blocker',body=list(body.exterior.coords))
                return False
        return True

    def _prepare_geometry_scope(self,source_stations,permission_end_s):
        stations=source_stations.stations
        return dict(permission_check_end_source_s=float(permission_end_s),
            last_permission_sample_source_s=float(stations[min(len(stations)-1,
                int(np.searchsorted(stations,permission_end_s,side='left')))]),
            full_path_physical_road_checked=True,full_path_noncrossable_lines_checked=True,
            full_path_blocker_clearance_m=float(self.p['body_clearance_m']),
            full_path_speed_cap_checked=True,post_return_tail='guidance_only',execution_certificate=False)

    def _body_geometry(self,scene,path,*,boundary_position=None,boundary_heading=None):
        """Integrate body yaw along a centre path; course is not body heading."""
        from .realtime_solver import bicycle_geometry
        epoch=(scene.frame_id,float(scene.time))
        if epoch!=self._body_geometry_epoch:
            self._body_geometry_epoch=epoch
            self._body_geometry_cache={}
        path=np.asarray(path)
        position=np.asarray(scene.ego.position if boundary_position is None else boundary_position,float)
        initial_heading=float(scene.ego.heading if boundary_heading is None else boundary_heading)
        if position.shape!=(2,) or not np.isfinite(position).all() or not math.isfinite(initial_heading):
            raise ValueError('Body reference boundary must be a finite mathematical pose')
        key=(path.shape,path.dtype.str,path.tobytes(),tuple(position),
            initial_heading,scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
        cached=self._body_geometry_cache.get(key)
        if cached is not None:
            return tuple(values.copy() for values in cached)
        wheelbase,rear=bicycle_geometry(scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
        arc=polyline_lengths(path)
        course=np.unwrap(np.arctan2(np.gradient(path[:,1],arc),np.gradient(path[:,0],arc)))
        start=float(project_polyline(position,path)[0])
        heading=np.empty(len(path));heading[:]=course
        current=initial_heading;previous=start
        for i in np.flatnonzero(arc>=start-1e-7):
            ds=max(0.,float(arc[i]-previous))
            if ds:
                # RK4 of d(yaw)/ds = sin(course-yaw)/rear for the exact
                # centre-reference bicycle, initialized by the observed yaw.
                def f(station,value):
                    return math.sin(float(np.interp(station,arc,course))-value)/rear
                a=f(previous,current);b=f(previous+ds/2,current+a*ds/2)
                c=f(previous+ds/2,current+b*ds/2);d=f(previous+ds,current+c*ds)
                current+=ds*(a+2*b+2*c+d)/6
            heading[i]=current;previous=float(arc[i])
        beta=wrap_angle(course-heading)
        steering=np.arctan(wheelbase/rear*np.tan(beta))
        if len(self._body_geometry_cache)>=128:
            self._body_geometry_cache.pop(next(iter(self._body_geometry_cache)))
        self._body_geometry_cache[key]=(heading.copy(),steering.copy(),beta.copy())
        return heading,steering,beta

    def _speed_cap(self, scene, path,*,boundary_position=None,boundary_heading=None):
        from .realtime_solver import bicycle_geometry
        arc = polyline_lengths(path)
        position=scene.ego.position if boundary_position is None else boundary_position
        start = project_polyline(position, path)[0]
        mask = arc >= max(0., start-.1)
        points, arc = path[mask], arc[mask]
        if len(points) < 4:
            return None
        _,all_steering,all_beta=self._body_geometry(scene,path,
            boundary_position=boundary_position,boundary_heading=boundary_heading)
        wheelbase, rear = bicycle_geometry(scene.ego.length, scene.ego.wheelbase_m, scene.ego.rear_axle_to_center_m)
        steering=all_steering[mask];beta=all_beta[mask]
        mpc = self.config.get('mpc', {})
        if np.max(np.abs(steering)) > float(mpc.get('steering_abs_max_rad', .6))+.001:
            return None
        rate = np.gradient(steering, arc)
        cap = min(float(self.p['maximum_speed_mps']), float(scene.rules.get('speed_limit', 12.)),
            math.sqrt(float(mpc.get('lateral_acceleration_abs_max_mps2', 4.89))*rear/max(.001, float(np.max(np.abs(np.sin(beta)))))),
            float(mpc.get('steering_rate_abs_max_radps', .8))/max(.001, float(np.max(np.abs(rate)))))
        return float(cap) if cap >= self.p['minimum_candidate_speed_mps'] else None

    def _opposing(self, scene, route, ego_s, own, return_s):
        span = spatial_samples(max(0., ego_s-5.), min(polyline_lengths(route)[-1], return_s+5.), 1.)
        zone = LineString(sample_polyline(route, span)).buffer(11., cap_style=2)
        candidates = []
        for lane in scene.lanes:
            poly = _polygon(lane)
            if lane.id in scene.route_lane_ids or poly.distance(own) > .3 or not poly.intersects(zone):
                continue
            center = np.asarray(lane.center, float)
            if len(center) < 3:
                continue
            native_line=LineString(center)
            distances=np.linspace(0.,native_line.length,max(3,min(100,int(native_line.length)+1)))
            points=np.asarray([native_line.interpolate(float(value)).coords[0] for value in distances])
            ss, _, hh = project_polyline(points, route, previous_s=ego_s, window=self.p['lookahead_m']+30.)
            feet = sample_polyline(route, ss)
            tangent = np.gradient(points, axis=0)
            lh = np.arctan2(tangent[:, 1], tangent[:, 0])
            near = (ss >= ego_s-5.)&(ss <= return_s+5.)&(np.linalg.norm(points-feet, axis=1) < 10.)
            if near.sum() >= 2 and np.mean(np.cos(lh[near]-hh[near])) < -.5:
                candidates.append(lane.id)
        return candidates

    def _same_direction(self,scene,lanes,anchor):
        from .local_reference import LocalReferenceManager
        source=lanes[anchor];result=[]
        for key in (source.left,source.right):
            target=lanes.get(key)
            if target is None or source.id not in (target.left,target.right):continue
            try:
                _,_,a=project_polyline(scene.ego.position,source.center)
                _,_,b=project_polyline(scene.ego.position,target.center)
                if math.cos(float(a-b))<=.5:continue
                if not LocalReferenceManager._shared_crossable(source,target,scene.ego.position):continue
            except (ValueError,IndexError):continue
            result.append(key)
        return result

    def _narrow_registration(self,scene,registration,path,offset):
        """Keep only native added faces actually needed on the chosen side."""
        from .borrowing_contract import native_borrowing_corridor
        lanes={lane.id:lane for lane in scene.lanes}
        result=deepcopy(registration)
        result.update(side='left' if offset>0. else 'right',
            lateral_extent_m=min(12.,abs(float(offset))+scene.ego.width/2+.5))
        source=unary_union([_polygon(lanes[key]) for key in registration['source_lane_ids']])
        yaw,_,_=self._body_geometry(scene,path)
        arc=polyline_lengths(path);begin=project_polyline(scene.ego.position,path)[0]
        swept=unary_union([Polygon(rectangle_corners(path[i],yaw[i],scene.ego.length,scene.ego.width))
            for i in np.flatnonzero(arc>=begin-1e-6)])
        route=np.asarray(registration['source_route_points'],float)
        vertices=np.vstack([rectangle_corners(path[i],yaw[i],scene.ego.length,scene.ego.width)
            for i in np.flatnonzero(arc>=begin-1e-6)])
        lateral=project_polyline(vertices,route,previous_s=registration['entry_s'],window=120.)[1]
        result['lateral_extent_m']=min(12.,float(np.max(np.abs(lateral)))+.1)
        # The existing 1mm body numerical tolerance is used only to identify
        # required lane identities; returned permissions are exact map faces.
        remaining=swept.difference(source.buffer(.001))
        candidates=list(registration['borrowed_lane_ids'])+list(registration.get('additional_same_direction_lane_ids',[]))
        selected=[]
        while not remaining.is_empty and remaining.area>1e-8 and candidates:
            identity=max(candidates,key=lambda key:remaining.intersection(_polygon(lanes[key]).buffer(.001)).area)
            covered=remaining.intersection(_polygon(lanes[identity]).buffer(.001))
            if covered.area<=1e-10:break
            selected.append(identity);candidates.remove(identity)
            remaining=remaining.difference(_polygon(lanes[identity]).buffer(.001))
        result['borrowed_lane_ids']=[key for key in registration['borrowed_lane_ids'] if key in selected]
        result['additional_same_direction_lane_ids']=[key for key in registration.get('additional_same_direction_lane_ids',[]) if key in selected]
        corridor,borrow=native_borrowing_corridor(lanes,scene.drivable,result)
        return result,corridor,borrow

    @staticmethod
    def _candidate_corridor(scene,registration):
        """Reject optional native faces without weakening the source contract."""
        from .borrowing_contract import native_borrowing_corridor
        fields=('borrowed_lane_ids','additional_same_direction_lane_ids')
        result=deepcopy(registration)
        # The source and registration bounds are mandatory. Their errors are
        # not optional-lane rejections and must remain visible to the caller.
        source=deepcopy(registration)
        for field in fields:source[field]=[]
        native_borrowing_corridor(scene.lanes,scene.drivable,source)
        rejected=[]
        for field in fields:
            identities=registration.get(field,[])
            if (not isinstance(identities,list) or any(not isinstance(key,str) or not key for key in identities)
                    or len(identities)!=len(set(identities))):
                raise ValueError('Borrowing candidate '+field+' must contain unique native identities')
            valid=[]
            for identity in identities:
                candidate=deepcopy(source);candidate[field]=[identity]
                try:
                    native_borrowing_corridor(scene.lanes,scene.drivable,candidate)
                except ValueError as exc:
                    rejected.append(dict(lane_id=identity,role=field,reason=str(exc)))
                else:
                    valid.append(identity)
            result[field]=valid
        corridor,borrow=native_borrowing_corridor(scene.lanes,scene.drivable,result)
        return result,corridor,borrow,rejected

    @staticmethod
    def _native_geometry_fingerprint(scene):
        digest=hashlib.sha256(scene.drivable.wkb)
        for lane in sorted(scene.lanes,key=lambda item:item.id):
            digest.update(str((lane.id,lane.left,lane.right,lane.successors,lane.width,lane.speed_limit)).encode())
            digest.update(np.asarray(lane.center,dtype=float).tobytes())
            digest.update(np.asarray(lane.polygon,dtype=float).tobytes())
            for boundary in lane.boundaries:
                digest.update(str((boundary.get('id'),boundary.get('kind'),boundary.get('crossable'),
                    boundary.get('marking'))).encode())
                digest.update(np.asarray(boundary.get('points',[]),dtype=float).tobytes())
        return digest.digest()

    def _observation(self, scene, proposal):
        from .borrowing_contract import hazard_observation_region
        route = np.asarray(proposal['source_route_points'], float)
        hazard_chart=self._hazard_reference(scene,proposal)
        hazard_reference=hazard_chart[0] if hazard_chart is not None else None
        if hazard_reference is not None:route=hazard_reference
        ego_s = project_polyline(scene.ego.position, route)[0]
        allowed_lanes = set(proposal['source_lane_ids']+proposal['borrowed_lane_ids']+
            proposal.get('additional_same_direction_lane_ids',[])+proposal.get('candidate_borrowed_lane_ids',[])+
            proposal.get('candidate_same_direction_lane_ids',[]))
        # Native incoming chains identify oncoming actors before they enter
        # the borrowing strip. Only currently supplied tracks are inspected.
        lane_map = {lane.id: lane for lane in scene.lanes}
        for _ in range(8):
            incoming = {lane.id for lane in scene.lanes if any(key in allowed_lanes and key in lane_map
                and np.linalg.norm(lane.center[-1]-lane_map[key].center[0])<=2. for key in lane.successors)}
            if incoming <= allowed_lanes:
                break
            allowed_lanes.update(incoming)
        hazard_ids=[]
        hazard_lanes=set(proposal['source_lane_ids']+proposal['borrowed_lane_ids']+
            proposal.get('additional_same_direction_lane_ids',[]))
        if hazard_chart is not None:hazard_lanes.update(hazard_chart[1])
        region,faces=hazard_observation_region(lane_map,allowed_lanes.intersection(lane_map))
        chart_line=LineString(route)
        for actor in scene.actors:
            if not actor.visible or actor.kind not in ('vehicle','bicycle','pedestrian','static_obstacle'):
                continue
            s, _, heading = project_polyline(actor.position, route)
            foot=sample_polyline(route,s)
            longitudinal=float((actor.position-foot)@np.array([math.cos(heading),math.sin(heading)]))
            effective=s+longitudinal
            if not (abs(longitudinal)<=12.+1e-7
                    and -self.p['rear_m']-1e-7<=effective-ego_s<=self.p['hazard_front_m']+1e-7
                    and Point(actor.position).distance(chart_line)<=12.):
                continue
            body=actor_shape(actor)
            if not body.intersects(region):
                continue
            hazard_ids.append(actor.id)
            if actor.lane_id in allowed_lanes:
                hazard_lanes.add(actor.lane_id)
            # At a junction the polygon and centreline band supporting this
            # contact can belong to different lanes. Preserve both witnesses
            # for reconstruction without changing the maneuver registration.
            contact=body.intersection(region)
            hazard_lanes.update(key for key,(polygon,band) in faces.items()
                if key not in hazard_lanes and (contact.intersects(polygon) or contact.intersects(band)))
        result=dict(schema='interplan-borrowing-observation-1', frame_id=scene.frame_id, time=float(scene.time),
            hazard_actor_ids=hazard_ids, hazard_lane_ids=sorted(hazard_lanes),
            source_route_points=proposal['source_route_points'], source_lane_ids=proposal['source_lane_ids'],
            borrowed_lane_ids=proposal.get('candidate_borrowed_lane_ids',proposal['borrowed_lane_ids']),
            additional_same_direction_lane_ids=proposal.get('candidate_same_direction_lane_ids',proposal.get('additional_same_direction_lane_ids',[])),
            max_front_m=float(self.p['hazard_front_m']),
            max_rear_m=float(self.p['rear_m']))
        if hazard_reference is not None:
            result['hazard_reference_points']=hazard_reference.tolist()
        return result

    def _hazard_reference(self,scene,proposal):
        """A coordinate chart following actual opposing native incoming edges.

        Reversing samples defines ego-forward coordinates only. Native lanes
        and all actors retain their physical direction and velocities.
        """
        lanes={lane.id:lane for lane in scene.lanes}
        borrowed=[lanes[key] for key in proposal['borrowed_lane_ids'] if key in lanes]
        if not borrowed:
            return None
        root=min(borrowed,key=lambda lane:Point(scene.ego.position).distance(LineString(lane.center)))
        path=clean_polyline(np.asarray(root.center,float)[::-1].copy())
        visited={root.id};current=root
        for _ in range(12):
            es=float(project_polyline(scene.ego.position,path)[0])
            if polyline_lengths(path)[-1]-es>=self.p['hazard_front_m']+5.:
                break
            options=[lane for lane in scene.lanes if current.id in lane.successors and lane.id not in visited
                and np.linalg.norm(np.asarray(lane.center)[-1]-np.asarray(current.center)[0])<=2.]
            if not options:break
            tangent=path[-1]-path[-2];heading=math.atan2(tangent[1],tangent[0])
            def score(lane):
                tangent=np.asarray(lane.center)[-2]-np.asarray(lane.center)[-1]
                return abs(float(wrap_angle(math.atan2(tangent[1],tangent[0])-heading))),lane.id
            current=min(options,key=score);visited.add(current.id)
            path=clean_polyline(np.vstack((path,np.asarray(current.center,float)[::-1])))
        return path,sorted(visited)

    def prepare(self, scene):
        if not self.enabled or scene.scenario != 'interplan':
            return None
        if self.config.get('interplan',{}).get('require_execution_model') is True:
            # A formal SDK observation must exist before the legacy standalone
            # fallback can label mutable numerical diagnostics as current.
            status=registered_contract_status(scene,require_source_bound=True)
            if status['normal_execution_forbidden']:
                # The native observation still owns the occupied corridor.
                # Do not expose an expired departure proposal to perception.
                return None
        observed=scene.diagnostics.get('interplan_borrowing_observed_state')
        same_source=(isinstance(observed,dict) and observed.get('frame_id')==scene.frame_id
            and isinstance(observed.get('time'),(int,float)) and not isinstance(observed.get('time'),bool)
            and math.isfinite(float(observed['time']))
            and math.isclose(float(observed['time']),float(scene.time),rel_tol=0.,abs_tol=1e-8)
            and isinstance(observed.get('state'),dict))
        if not same_source:
            raw=scene.diagnostics.get('interplan_borrowing',{})
            observed=dict(frame_id=scene.frame_id,time=float(scene.time),state=deepcopy(raw) if isinstance(raw,dict) else {})
            scene.diagnostics['interplan_borrowing_observed_state']=observed
        # Main/reference planners share this source-bound physical observation.
        # Numerical selection may overwrite the mutable candidate diagnostics,
        # but it cannot become evidence of an already selected/executed plan.
        native=deepcopy(observed['state'])
        holding=self._departure_hold_summary(scene)
        if holding is not None:scene.diagnostics['interplan_borrowing_approach']=holding
        current_id=(self.state or {}).get('registration',{}).get('maneuver_id')
        native_id=native.get('registration',{}).get('maneuver_id') if isinstance(native,dict) else None
        if current_id is not None and native_id==current_id:
            if native.get('observed_return_complete') is True:
                self.state=self.pending=None
                self._prepared_key=self._prepared=self._selected_key=self._selected=None
                self._revision+=1
                return None
            if native.get('committed') is True:
                native_clock=native.get('timing_clock')
                previous_clock=self.state.get('timing_clock')
                previous_missing=self.state.get('timing_clock_observation_missing',False)
                if native_clock is not None:
                    validate_timing_clock(native_clock,native.get('registration'),self.config)
                    if previous_clock is not None and previous_clock!=native_clock:
                        raise ValueError('Observed registered traversal clock changed')
                    self.state['timing_clock']=deepcopy(native_clock)
                    self.state['timing_clock_observation_missing']=False
                elif previous_clock is not None:
                    # Missing native confirmation is not a new source clock.
                    self.state['timing_clock_observation_missing']=True
                if ((previous_clock is None and native_clock is not None)
                        or previous_missing!=self.state.get('timing_clock_observation_missing',False)):
                    self._prepared_key=self._prepared=self._selected_key=self._selected=None
                self.state['observed_return_since']=native.get('observed_return_since')
                previous=self.state.get('motion_witness')
                witness=native.get('motion_witness')
                if previous!=witness:
                    if witness is None:self.state.pop('motion_witness',None)
                    else:self.state['motion_witness']=deepcopy(witness)
                    self._prepared_key=self._prepared=self._selected_key=self._selected=None
                if 'minimum_traversal_speed_mps' in native:
                    floor=native['minimum_traversal_speed_mps']
                    if (isinstance(floor,(bool,np.bool_)) or not isinstance(floor,(int,float))
                            or not math.isfinite(floor) or floor<0.):
                        raise ValueError('Observed selected traversal speed floor is invalid')
                    if self.state.get('minimum_traversal_speed_mps')!=float(floor):
                        self.state['minimum_traversal_speed_mps']=float(floor)
                        self._prepared_key=self._prepared=self._selected_key=self._selected=None
        key = (scene.frame_id, float(scene.time), tuple(np.asarray(scene.ego.position, float)))
        if key == self._prepared_key:
            return deepcopy(self._prepared)
        self.last_diagnostics = dict(enabled=True, available=False, rejection=None)
        if self.state is None:
            if native.get('active') and native.get('registration') and native.get('traversal_points'):
                self.state = deepcopy(native)
                reg=self.state['registration']
                for name in ('source_route_points','source_lane_ids','source_anchor_lane_id','borrowed_lane_ids',
                             'entry_s','pass_s','return_s','max_duration_s','maneuver_id'):
                    self.state.setdefault(name,deepcopy(reg[name]))
                self.state.setdefault('kind','temporary_oncoming_borrow' if reg['borrowed_lane_ids'] else 'inlane_nudge')
                self.state.setdefault('speed_cap_mps',float(reg.get('speed_cap_mps',self.p['maximum_speed_mps'])))
                self.state.setdefault('out_end_s',float(reg.get('out_end_s',(reg['entry_s']+reg['pass_s'])/2)))
                self.state.setdefault('obstacle_ids',list(reg.get('obstacle_ids',[])))
                self.state.setdefault('available',True)
                self.state['committed'] = True
        if self.state is not None:
            proposal = deepcopy(self.state)
            proposal['already_committed'] = True
            proposal['observation'] = self._observation(scene, proposal)
            proposal['hazard_actor_ids'] = proposal['observation']['hazard_actor_ids']
            self._prepared_key, self._prepared = key, proposal
            return deepcopy(proposal)
        source = self._source(scene)
        if source is None:
            self.last_diagnostics['rejection'] = 'public_source_geometry_unavailable'
            return None
        lanes, anchor, source_ids, own = source
        route = clean_polyline(scene.route).copy()
        ego_s = float(project_polyline(scene.ego.position, route, heading=scene.ego.heading)[0])
        obstacles = self._obstacles(scene, route, ego_s)
        if not obstacles:
            return None
        geometry_signature=hashlib.sha256()
        for values in (scene.ego.position,scene.ego.velocity,scene.ego.acceleration,route):
            geometry_signature.update(np.asarray(values,dtype=float).tobytes())
        geometry_signature.update(str((scene.ego.heading,scene.ego.length,scene.ego.width,
            scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m,scene.rules.get('stop_s'),
            scene.rules.get('speed_limit'),scene.rules.get('desired_speed'),self.config.get('mpc',{}))).encode())
        geometry_signature.update(scene.drivable.wkb)
        for lane in sorted(scene.lanes,key=lambda item:item.id):
            geometry_signature.update(str((lane.id,lane.left,lane.right,lane.successors,lane.width,lane.speed_limit)).encode())
            geometry_signature.update(np.asarray(lane.center,dtype=float).tobytes())
            geometry_signature.update(np.asarray(lane.polygon,dtype=float).tobytes())
            for boundary in lane.boundaries:
                geometry_signature.update(str((boundary.get('id'),boundary.get('kind'),boundary.get('crossable'))).encode())
                geometry_signature.update(np.asarray(boundary.get('points',[]),dtype=float).tobytes())
        for row in obstacles:
            actor=row['actor']
            geometry_signature.update(str((actor.id,actor.position.tolist(),actor.heading,actor.length,actor.width)).encode())
        signature=geometry_signature.hexdigest()
        if signature==self._geometry_key and self._geometry_proposal is None:
            self.last_diagnostics.update(rejection='no_full_body_native_out_pass_return_path',geometry_cache_hit=True)
            self._prepared_key,self._prepared=key,None
            return None
        if signature==self._geometry_key and self._geometry_proposal is not None:
            proposal=deepcopy(self._geometry_proposal)
            # A static proposal is not an executed registration. The first
            # actually admitted plan must still be bound to this new frame.
            proposal['registration'].update(source_frame_id=scene.frame_id,source_time=float(scene.time))
            identity='borrow_'+hashlib.sha256((signature+scene.frame_id).encode()).hexdigest()[:20]
            proposal['maneuver_id']=identity;proposal['registration']['maneuver_id']=identity
            proposal['observation']=self._observation(scene,proposal)
            proposal['hazard_actor_ids']=proposal['observation']['hazard_actor_ids']
            proposal['geometry_cache_hit']=True
            self._prepared_key,self._prepared=key,proposal
            self.last_diagnostics=deepcopy(proposal)
            return deepcopy(proposal)
        first = obstacles[0]
        # Do not bypass an ordinary stopped queue while its controlling public
        # red/yield stop request lies ahead of it. No parked/behavior label used.
        stop_s = scene.rules.get('stop_s')
        if stop_s is not None and float(stop_s) >= first['s']-first['along']:
            self.last_diagnostics['rejection'] = 'controlled_stop_or_queue_has_priority'
            return None
        group = [first]
        for row in obstacles[1:]:
            previous_end = max(item['s']+item['along'] for item in group)
            if row['s']-row['along']-previous_end <= scene.ego.length+2*self.p['return_blend_m']:
                group.append(row)
        before = min(row['s']-row['along'] for row in group)-scene.ego.length/2-self.p['body_clearance_m']
        pass_s = max(row['s']+row['along'] for row in group)+scene.ego.length/2+self.p['body_clearance_m']
        available = before-ego_s
        if available < 4.:
            self.last_diagnostics['rejection'] = 'insufficient_initial_outgoing_distance'
            return None
        return_s = pass_s+float(self.p['return_blend_m'])
        if return_s+scene.ego.length/2 > polyline_lengths(route)[-1]:
            self.last_diagnostics['rejection'] = 'public_route_has_no_return_space'
            return None
        opposing = self._opposing(scene, route, ego_s, own, return_s)
        same_direction=self._same_direction(scene,lanes,anchor)
        from .borrowing_contract import native_borrowing_corridor
        offsets = sorted(np.r_[np.arange(-.5, -self.p['maximum_offset_m']-.01, -.25),
                                np.arange(.5, self.p['maximum_offset_m']+.01, .25)], key=abs)
        original_outgoing=min(available,30.)
        # Finish every original mode/offset before trying a longer outgoing
        # curve. Full lateral displacement before longitudinal overlap is only
        # a search heuristic: a later completion may still clear the blocker
        # with the actual oriented body. Entry/pass/return permission stays
        # unchanged, and all the same geometry/control/gap checks still apply.
        outgoing_distances=tuple(dict.fromkeys((original_outgoing,
            min(30.,available+scene.ego.length/2),min(30.,available+scene.ego.length))))
        geometry_search=((distance,mode) for distance in outgoing_distances
            for mode in ('inlane_nudge','same_direction_bypass','temporary_oncoming_borrow'))
        for outgoing_distance,mode in geometry_search:
            out_end=ego_s+outgoing_distance
            if out_end>=pass_s:
                continue
            borrowing=mode=='temporary_oncoming_borrow'
            if (borrowing and not opposing) or (mode=='same_direction_bypass' and not same_direction):
                continue
            registration = dict(schema=SCHEMA, maneuver_id='', source_frame_id=scene.frame_id,
                source_time=float(scene.time), source_route_points=route.tolist(), source_lane_ids=source_ids,
                source_anchor_lane_id=anchor, borrowed_lane_ids=opposing if borrowing else [],
                additional_same_direction_lane_ids=same_direction if mode=='same_direction_bypass' else [],
                entry_s=ego_s, pass_s=float(pass_s), return_s=float(return_s),
                max_duration_s=float(self.p['maximum_duration_s']), phase='prepare',
                body_margin_m=float(scene.ego.length/2+.5), max_lateral_m=10.)
            candidate_rejections=[]
            try:
                corridor, borrow = native_borrowing_corridor(lanes, scene.drivable, registration)
            except ValueError:
                if mode=='inlane_nudge':
                    continue
                try:
                    registration,corridor,borrow,candidate_rejections=self._candidate_corridor(scene,registration)
                except ValueError:
                    continue
                if not registration['borrowed_lane_ids'] and not registration['additional_same_direction_lane_ids']:
                    continue
            permission_end_s=min(float(polyline_lengths(route)[-1]),return_s+registration['body_margin_m'])
            # Narrowing below selects only the faces needed by one path.
            # Alternative paths may use the validated pool, never the original
            # coarse opposing/same-direction search that contained rejections.
            candidate_borrowed=list(registration['borrowed_lane_ids'])
            candidate_same_direction=list(registration['additional_same_direction_lane_ids'])
            for offset in offsets:
                try:
                    path,source_stations = self._path(scene, route, out_end, pass_s, return_s, float(offset),
                        with_source_stations=True)
                    cap = self._speed_cap(scene, path)
                except (ValueError, FloatingPointError):
                    continue
                if cap is None or not self._geometry_ok(scene, path, corridor, group,
                        source_stations=source_stations,permission_end_s=permission_end_s):
                    continue
                # In-lane always wins. A borrowing path must actually occupy
                # the named opposite lane, not merely a broader map union.
                if mode!='inlane_nudge' and not any(not covers_at_coordinate_precision(own,Point(point)) for point in path):
                    continue
                try:
                    narrowed,chosen_corridor,chosen_borrow=self._narrow_registration(scene,registration,path,float(offset))
                    if not self._geometry_ok(scene,path,chosen_corridor,group,
                            source_stations=source_stations,permission_end_s=permission_end_s):continue
                except ValueError:continue
                identity = hashlib.sha256(json.dumps(dict(frame=scene.frame_id, anchor=anchor,
                    ids=[row['actor'].id for row in group], offset=float(offset)), sort_keys=True).encode()).hexdigest()[:20]
                registration=narrowed
                registration['maneuver_id'] = 'borrow_'+identity
                registration.update(out_end_s=float(out_end),speed_cap_mps=float(cap),
                    obstacle_ids=[row['actor'].id for row in group])
                proposal = dict(schema=SCHEMA, available=True, active=False, gap_accepted=False,
                    already_committed=False, request_phase='proposal', registration=registration,
                    **{key: registration[key] for key in ('source_route_points','source_lane_ids',
                        'source_anchor_lane_id','borrowed_lane_ids','additional_same_direction_lane_ids',
                        'entry_s','pass_s','return_s','max_duration_s')},
                    maneuver_id=registration['maneuver_id'], kind=mode,
                    phase='prepare', side='left' if offset > 0. else 'right', offset_m=float(offset),
                    out_end_s=float(out_end), obstacle_ids=[row['actor'].id for row in group],
                    outgoing_geometry_search=dict(policy='original' if outgoing_distance==original_outgoing
                        else 'finite_vehicle_length_extension_after_original_geometry_failure',
                        original_outgoing_distance_m=float(original_outgoing),
                        selected_outgoing_distance_m=float(outgoing_distance),
                        completion_extension_m=float(outgoing_distance-original_outgoing)),
                    prepare_geometry_scope=self._prepare_geometry_scope(source_stations,permission_end_s),
                    candidate_borrowed_lane_ids=candidate_borrowed,
                    candidate_same_direction_lane_ids=candidate_same_direction,
                    candidate_lane_rejections=candidate_rejections,
                    corridor_wkt=chosen_corridor.wkt, borrow_corridor_wkt=chosen_borrow.wkt,
                    traversal_points=path.tolist(), world_path=path.tolist(), speed_cap_mps=float(cap),
                    nominal_speed_cap_mps=float(cap),minimum_traversal_speed_mps=float(self.p['traversal_speed_fraction']*cap),
                    traversal_acceleration_mps2=float(self.p['progress_acceleration']),
                    traversal_jerk_mps3=float(self.p['progress_jerk']),
                    settings=deepcopy(self.p), rejection=None)
                proposal['observation'] = self._observation(scene, proposal)
                proposal['hazard_actor_ids'] = proposal['observation']['hazard_actor_ids']
                self.last_diagnostics = deepcopy(proposal)
                self._prepared_key, self._prepared = key, proposal
                self._geometry_key,self._geometry_proposal=signature,deepcopy(proposal)
                self._revision += 1
                return deepcopy(proposal)
        self.last_diagnostics['rejection'] = 'no_full_body_native_out_pass_return_path'
        self._prepared_key, self._prepared = key, None
        self._geometry_key,self._geometry_proposal=signature,None
        return None

    def _timed_ego(self, scene, proposal, *, slow=False,_clock_view=None):
        if proposal.get('normal_through_allowed') is False and isinstance(proposal.get('timing_clock'),dict):
            return self._bounded_timed_ego(scene,proposal,slow=slow)
        if isinstance(proposal.get('timing_clock'),dict):
            return (self._frozen_timed_ego(scene,proposal,slow=slow) if _clock_view is None else
                self._frozen_timed_ego(scene,proposal,slow=slow,_clock_view=_clock_view))
        if proposal.get('already_committed'):
            self._last_timed_ego_review=dict(frame_id=scene.frame_id,time=float(scene.time),
                failure='missing_registered_timing_clock',profile_feasible=False)
            return None
        from .borrowing_timing import maneuver_timing
        path=np.asarray(proposal['traversal_points'],float)
        arc=polyline_lengths(path)
        anchor=float(project_polyline(scene.ego.position,path,heading=scene.ego.heading)[0])
        route=np.asarray(proposal['source_route_points'],float)
        finish=np.asarray(proposal.get('gap_review_end_world',sample_polyline(route,proposal['return_s'])),float)
        end=min(float(arc[-1]),float(project_polyline(finish,path)[0])+(0. if proposal.get('early_return') else scene.ego.length/2))
        mpc=self.config.get('mpc',{});dt=float(mpc.get('step_s',.1))
        remaining=float(proposal.get('remaining_duration_s',self.p['maximum_duration_s']))
        review=dict(frame_id=scene.frame_id,time=float(scene.time),bound='slow' if slow else 'fast',
            remaining_s=remaining,required_distance_m=max(0.,float(end-anchor)),
            speed_cap_mps=float(proposal['speed_cap_mps']),
            minimum_speed_mps=float(proposal.get('minimum_traversal_speed_mps',.8*proposal['speed_cap_mps'])),
            profile_feasible=False,failure=None)
        self._last_timed_ego_review=review
        if remaining<0.:
            review['failure']='distance_not_reached_within_window'
            return None
        steps=max(1,int(math.ceil(remaining/dt)))
        profile=maneuver_timing(float(np.linalg.norm(scene.ego.velocity)),
            float(scene.diagnostics.get('previous_control',[0.,0.])[0]),
            float(proposal['speed_cap_mps']),float(proposal.get('minimum_traversal_speed_mps',.8*proposal['speed_cap_mps'])),
            dt,float(mpc.get('acceleration_max_mps2',3.)),-float(mpc.get('acceleration_min_mps2',-6.)),
            float(mpc.get('jerk_abs_max_mps3',8.)),steps=steps,
            progress_acceleration=float(proposal.get('traversal_acceleration_mps2',1.5)),
            progress_jerk=float(proposal.get('traversal_jerk_mps3',3.5)))
        if not profile['feasible']:
            review.update(failure='actuator_profile_infeasible',profile_reason=profile.get('reason'),
                failed_step=profile.get('failed_step'),failed_bound=profile.get('failed_bound'))
            return None
        review.update(profile_feasible=True,lower_distance_m=float(profile['lower_s'][-1]),
            upper_distance_m=float(profile['upper_s'][-1]))
        lower=np.asarray(profile['lower_s'],float)
        reached=np.flatnonzero(lower>=max(0.,end-anchor)-1e-7)
        if not len(reached):
            review['failure']='distance_not_reached_within_window'
            return None
        final=int(reached[0]);stride=max(1,int(round(float(self.p['prediction_step_s'])/dt)))
        review['rounded_traversal_time_s']=float(final*dt)
        if float(final)*dt>remaining+1e-7:
            # The first enclosing grid endpoint can lie outside the frozen
            # window although the same conservative endpoint-speed integral
            # reaches the return inside its last partial interval. Keep the
            # original accepted grid schedules untouched; certify this case
            # using the unchanged profile and the actual remaining duration.
            grid=np.arange(steps+1,dtype=float)*dt
            lower_v=np.asarray(profile['lower_v'],float)
            rates=np.minimum(lower_v[:-1],lower_v[1:])
            raw_lower=np.r_[0.,np.cumsum(rates*dt)]
            margin=float(profile['configuration']['progress_tolerance_m'])
            available=max(0.,float(np.interp(remaining,grid,raw_lower))-margin)
            required=max(0.,float(end-anchor))
            review['lower_distance_at_deadline_m']=available
            if available<required:
                review['failure']='distance_not_reached_within_window'
                return None
            hits=np.flatnonzero(raw_lower>=required+margin)
            if not len(hits) or hits[0]==0 or rates[int(hits[0])-1]<=0.:
                review['failure']='distance_not_reached_within_window'
                return None
            enclosing=int(hits[0])
            completion=(enclosing-1)*dt+(required+margin-raw_lower[enclosing-1])/rates[enclosing-1]
            # available already proves full distance at the exact deadline;
            # min only prevents arithmetic roundoff producing a later stamp.
            completion=min(float(completion),remaining)
            times=np.unique(np.r_[np.asarray(list(range(0,enclosing,stride)),float)*dt,completion])
            if slow:
                offsets=np.maximum(0.,np.interp(times,grid,raw_lower)-margin)
            else:
                upper_v=np.asarray(profile['upper_v'],float)
                raw_upper=np.r_[0.,np.cumsum(np.maximum(upper_v[:-1],upper_v[1:])*dt)]
                offsets=np.interp(times,grid,raw_upper)+margin
            offsets[times==0.]=0.
            review.update(partial_interval_s=float(completion-(enclosing-1)*dt),
                timing_policy='same_endpoint_speed_integral_within_frozen_partial_interval')
        else:
            indices=sorted(set([*range(0,final+1,stride),final]))
            times=np.asarray(indices,float)*dt
            offsets=np.asarray(profile['lower_s' if slow else 'upper_s'],float)[indices]
        review['traversal_time_s']=float(times[-1])
        stations=np.minimum(arc[-1],anchor+offsets)
        points=sample_polyline(path,stations)
        body_heading,_,_=self._body_geometry(scene,path)
        yaw=np.interp(stations,arc,np.unwrap(body_heading))
        return times,points,yaw,stations

    def _bounded_timed_ego(self,scene,proposal,*,slow=False):
        """Review a current abort primitive without renewing its old deadline."""
        value=proposal['bounded_return_timing'];clock=proposal['timing_clock']
        profile=value['profile'];remaining=float(value['remaining_s'])
        review=dict(frame_id=scene.frame_id,time=float(scene.time),bound='slow' if slow else 'fast',
            remaining_s=remaining,profile_feasible=bool(profile['feasible']),failure=None,
            normal_through_allowed=False,clock_source_time=clock['source_time'],
            clock_curve_sha256=clock['curve_sha256'],timing_policy='bounded_return_inside_original_absolute_deadline')
        self._last_timed_ego_review=review
        if not profile['feasible']:
            review['failure']='actuator_profile_infeasible';return None
        if remaining<=0.:
            review['failure']='distance_not_reached_within_window';return None
        path=np.asarray(value['path_points'],float);arc=polyline_lengths(path)
        finish=np.asarray(proposal['gap_review_end_world'],float)
        end=float(project_polyline(finish,path)[0]);anchor=float(value['station_anchor_s'])
        required=max(0.,end-anchor);review['required_distance_m']=required
        dt=float(profile['configuration']['dt']);lower=np.asarray(profile['lower_s'],float)
        reached=np.flatnonzero(lower>=required-1e-7)
        if not len(reached):
            review['failure']='distance_not_reached_within_window';return None
        final=int(reached[0]);duration=float(final*dt)
        if duration>remaining+1e-7:
            velocity=np.asarray(profile['lower_v']);rates=np.minimum(velocity[:-1],velocity[1:])
            raw=np.r_[0.,np.cumsum(rates*dt)];grid=np.arange(len(raw))*dt
            reserve=float(profile['configuration']['progress_tolerance_m'])
            available=max(0.,float(np.interp(remaining,grid,raw))-reserve)
            review['lower_distance_at_deadline_m']=available
            hits=np.flatnonzero(raw>=required+reserve)
            if available<required or not len(hits) or hits[0]==0 or rates[int(hits[0])-1]<=0.:
                review['failure']='distance_not_reached_within_window';return None
            index=int(hits[0]);duration=min(float((index-1)*dt+(required+reserve-raw[index-1])/rates[index-1]),remaining)
            review['partial_interval_s']=duration-(index-1)*dt
        step=dt*max(1,int(round(float(self.p['prediction_step_s'])/dt)))
        times=np.unique(np.r_[np.arange(0.,duration,step),duration])
        band=self._bounded_reference_samples(scene,proposal,times)
        if band is None:
            review['failure']=self._frozen_band_failure;return None
        stations=band['lower_stations'] if slow else band['upper_stations']
        headings,_,_=self._body_geometry(scene,band['path'])
        review['traversal_time_s']=duration
        return times,sample_polyline(band['path'],stations),np.interp(stations,band['arc'],np.unwrap(headings)),stations

    def _bounded_reference_samples(self,scene,proposal,times):
        value=proposal['bounded_return_timing'];clock=proposal['timing_clock']
        samples=sample_bounded_return_timing(value,clock,scene,self.config,times)
        low=value['station_anchor_s']+np.asarray(samples['lower_s'],float)
        high=value['station_anchor_s']+np.asarray(samples['upper_s'],float)
        # After the existing return completion point the local policy may
        # brake/hold on its original source. Do not pretend it must keep its
        # positive through-floor, or clamp a still-moving fast endpoint.
        original=np.asarray(value['path_points'],float)
        completion=float(project_polyline(proposal['gap_review_end_world'],original)[0])
        finish_row=np.r_[proposal['gap_review_end_world'],scene.ego.heading,0.][None,:]
        release=timing_return_geometry(scene,finish_row,np.zeros(1),proposal,self.config)['release_station_s']
        low=np.minimum(low,float(release))
        if proposal.get('aborted_before_obstacle') and proposal.get('stop_world') is not None:
            route=np.asarray(proposal['source_route_points'],float)
            stop_s=float(project_polyline(proposal['stop_world'],route)[0])-scene.ego.length/2
            stop_center=sample_polyline(route,stop_s)
            terminal=float(project_polyline(stop_center,original)[0])
            # The existing explicit stop constraint and released return floor
            # allow a stationary source terminal, not an extrapolated moving
            # vehicle through the blocker after an abort.
            high=np.minimum(high,terminal);low=np.minimum(low,terminal)
        try:
            geometry=bounded_return_geometry(value,clock,proposal['registration'],scene,self.config,float(np.max(high)))
        except TimingCoverageError as exc:
            self._frozen_band_failure='bounded_return_source_tail_coverage:'+str(exc);return None
        path=geometry['points'];arc=polyline_lengths(path)
        if geometry['source_only_extension']:
            headings,_,_=self._body_geometry(scene,path)
            used=spatial_samples(float(geometry['source_tail_start_s']),float(np.max(high)),.35)
            rows=np.c_[sample_polyline(path,used),np.interp(used,arc,np.unwrap(headings)),np.zeros(len(used))]
            returned=timing_return_geometry(scene,rows,np.zeros(len(rows)),proposal,self.config)
            if not np.all(returned['basic']):
                self._frozen_band_failure='bounded_return_tail_has_no_full_body_source_certificate';return None
        return dict(lower_stations=low,upper_stations=high,path=path,arc=arc,
            clock_geometry=path,samples=samples,source_only_extension=geometry['source_only_extension'],
            mapping='bounded_return_current_chart_inside_original_absolute_deadline')

    def _frozen_timed_ego(self,scene,proposal,*,slow=False,_clock_view=None):
        """Review this geometry on the one original time/station contract."""
        clock=proposal['timing_clock'];registration=proposal['registration']
        immutable=(validate_timing_clock(clock,registration,self.config)['points'] if _clock_view is None
            else _clock_view.original_points)
        status=(timing_source_status(clock,scene,self.config,registration) if _clock_view is None
            else _clock_view.source_status(scene))
        review=dict(frame_id=scene.frame_id,time=float(scene.time),bound='slow' if slow else 'fast',
            remaining_s=clock['max_duration_s']-(float(scene.time)-clock['source_time']),
            profile_feasible=True,failure=None,clock_source_time=clock['source_time'],
            clock_curve_sha256=clock['curve_sha256'],current_source_status=status)
        self._last_timed_ego_review=review
        if not status['valid']:
            review['failure']=status['reason'];return None
        floor=float(clock['parameters']['minimum_speed'])
        if float(proposal['speed_cap_mps'])<floor:
            review['failure']='current_reference_cap_below_frozen_traversal_minimum';return None
        path=np.asarray(proposal['traversal_points'],float);arc=polyline_lengths(path)
        same=np.array_equal(path,immutable)
        clock_station=(arc if same else np.asarray(project_polyline(path,immutable)[0],float))
        route=np.asarray(proposal['source_route_points'],float)
        finish=np.asarray(proposal.get('gap_review_end_world',sample_polyline(route,proposal['return_s'])),float)
        end=min(float(arc[-1]),float(project_polyline(finish,path)[0])+(0. if proposal.get('early_return') else scene.ego.length/2))
        target=float(end if same else np.interp(end,arc,clock_station))
        completion=(timing_clock_completion(clock,target,registration=registration,config=self.config)
            if _clock_view is None else _clock_view.completion(target))
        review.update(required_clock_station_s=target,completion=completion)
        if not completion['feasible']:
            review['failure']='distance_not_reached_within_window';return None
        age=float(scene.time)-clock['source_time']
        duration=max(0.,float(completion['absolute_elapsed_s'])-age)
        dt=float(self.config.get('mpc',{}).get('step_s',.1));stride=max(1,int(round(float(self.p['prediction_step_s'])/dt)))
        step=dt*stride
        times=np.unique(np.r_[np.arange(0.,duration,step),duration])
        band=(self._frozen_reference_samples(scene,proposal,times) if _clock_view is None
            else self._frozen_reference_samples(scene,proposal,times,_clock_view=_clock_view))
        if band is None:
            review['failure']=self._frozen_band_failure;return None
        stations=band['lower_stations'] if slow else band['upper_stations']
        points=sample_polyline(band['path'],stations)
        headings,_,_=self._body_geometry(scene,band['path']);yaw=np.interp(stations,band['arc'],np.unwrap(headings))
        review.update(traversal_time_s=float(times[-1]),station_chart='immutable_initial_traversal',
            current_reference_mapping=band['mapping'],earliest_absolute_completion_s=completion['absolute_elapsed_s'])
        return times,points,yaw,stations

    def _frozen_reference_samples(self,scene,proposal,times,*,_clock_view=None):
        """Map the original band to this reference without endpoint clamping."""
        clock=proposal['timing_clock'];registration=proposal['registration']
        immutable=(validate_timing_clock(clock,registration,self.config)['points'] if _clock_view is None
            else _clock_view.original_points)
        path=np.asarray(proposal['traversal_points'],float)
        samples=(sample_timing_clock(clock,scene.time,times,registration=registration,config=self.config)
            if _clock_view is None else _clock_view.sample(scene.time,times))
        low=clock['station_anchor_s']+np.asarray(samples['lower_s'],float)
        high=clock['station_anchor_s']+np.asarray(samples['upper_s'],float)
        needed_low=float(np.min(np.minimum(low,high)));needed_high=float(np.max(np.maximum(low,high)))
        try:
            geometry=(timing_clock_geometry(clock,registration,scene,self.config,needed_high)
                if _clock_view is None else _clock_view.geometry(scene,needed_high))
        except TimingCoverageError as exc:
            self._frozen_band_failure='registered_source_tail_coverage:'+str(exc);return None
        chart=geometry['points'];same=np.array_equal(path,immutable)
        if geometry['source_only_extension']:
            original_length=float(polyline_lengths(path)[-1])
            scale=max(1.,float(np.max(np.abs(path[-1]))));epsilon=16.*float(np.spacing(scale))
            if float(np.linalg.norm(path[-1]-immutable[-1]))>epsilon:
                self._frozen_band_failure='current_reference_has_no_verified_clock_source_tail_join';return None
            path=(chart if same else clean_polyline(np.vstack((path,chart[len(immutable):]))))
            headings,_,_=self._body_geometry(scene,path)
            lengths=polyline_lengths(path)
            # A native bracketing vertex supplies interpolation coverage; its
            # unvisited body beyond the reviewed band is not this candidate.
            needed_current=original_length+needed_high-float(geometry['source_tail_start_s'])
            used=spatial_samples(original_length,needed_current,.35)
            rows=np.c_[sample_polyline(path,used),np.interp(used,lengths,np.unwrap(headings)),
                np.full(len(used),clock['parameters']['minimum_speed'])]
            returned=timing_return_geometry(scene,rows,np.zeros(len(rows)),proposal,self.config)
            if not np.all(returned['basic']):
                self._frozen_band_failure='registered_source_tail_has_no_full_body_forward_source_certificate';return None
        arc=polyline_lengths(path)
        identical=np.array_equal(path,chart)
        clock_station=(arc if identical else np.asarray(project_polyline(path,chart)[0],float))
        # A new reference can change local arc length, but not the original
        # progress chart. Only a one-to-one forward part spanning the FULL
        # slow/fast band may be inverted; endpoints are never a fallback.
        if identical:
            left,right=0,len(clock_station)-1
        else:
            edges=np.flatnonzero((np.minimum(clock_station[:-1],clock_station[1:])<=needed_high)
                &(np.maximum(clock_station[:-1],clock_station[1:])>=needed_low))
            if not len(edges):
                self._frozen_band_failure='current_reference_does_not_cover_frozen_station_band';return None
            left,right=int(edges[0]),int(edges[-1])+1
            if np.any(np.diff(clock_station[left:right+1])<=0.):
                self._frozen_band_failure='current_reference_is_not_monotone_on_frozen_station_band';return None
        if needed_low<clock_station[left] or needed_high>clock_station[right]:
            self._frozen_band_failure='current_reference_does_not_cover_frozen_station_band';return None
        return dict(lower_stations=low if identical else np.interp(low,clock_station[left:right+1],arc[left:right+1]),
            upper_stations=high if identical else np.interp(high,clock_station[left:right+1],arc[left:right+1]),
            path=path,arc=arc,clock_geometry=chart,samples=samples,source_only_extension=geometry['source_only_extension'],
            clock_stations=clock_station,clock_chart_identical=identical,clock_high_station_s=needed_high,
            mapping='identical_path' if identical else 'verified_forward_clock_station_to_current_arc')

    def _source_stop_candidates(self,scene,proposal,band,headings):
        """Additional holding occupancy on this admitted guide, not a shortcut.

        These are geometrically legal source poses in the already reviewed
        fast interval. They are not observations, a new return trajectory, or
        a claim that an arbitrary braking controller can reach every pose.
        In particular, projecting them onto a source centreline would invent
        a lateral jump while the actual guide is still passing the blocker.
        """
        path,arc=band['path'],band['arc'];end=float(np.max(band['upper_stations']))
        actual=np.r_[scene.ego.position,scene.ego.heading,np.linalg.norm(scene.ego.velocity)][None,:]
        source=timing_return_geometry(scene,actual,np.zeros(1),proposal,self.config)
        bounded=proposal.get('normal_through_allowed') is False
        if bounded:
            begin=max(0.,float(source['release_station_s']))
        else:
            completion=float(source['completion_station_s']);high=float(band['clock_high_station_s'])
            if high<completion:return np.empty(0),[]
            mapping=np.asarray(band['clock_stations'])
            if band['clock_chart_identical']:
                begin=completion
            else:
                # Holding can lie behind the old slow bound after return.
                # Validate that ADDITIONAL span too; never independently
                # project poses onto a parallel/reversing chart or clamp a
                # missing original completion to the new guide's endpoint.
                edges=np.flatnonzero((np.minimum(mapping[:-1],mapping[1:])<=high)
                    &(np.maximum(mapping[:-1],mapping[1:])>=completion))
                if not len(edges):raise TimingCoverageError('Source-stop guide has no original completion coverage')
                left,right=int(edges[0]),int(edges[-1])+1
                if (np.any(np.diff(mapping[left:right+1])<=0.) or completion<mapping[left]
                        or high>mapping[right]):
                    raise TimingCoverageError('Source-stop guide lacks a forward one-to-one completion-to-fast mapping')
                begin=float(np.interp(completion,mapping[left:right+1],arc[left:right+1]))
        if end<begin:return np.empty(0),[]
        stations=(np.unique([begin,end]) if end-begin<=.5 else spatial_samples(begin,end,.5,
            anchors=arc[(arc>begin)&(arc<end)]))
        points=sample_polyline(path,stations)
        yaw=np.interp(stations,arc,np.unwrap(headings))
        rows=np.c_[points,yaw,np.zeros(len(stations))]
        geometry=timing_return_geometry(scene,rows,np.zeros(len(rows)),proposal,self.config)
        if bounded:
            # Bounded return retains its existing current-chart finish-.1
            # release. No normal .3s observation hold is imposed here.
            legal=np.asarray(geometry['released'])&(stations>=geometry['release_station_s'])
        else:
            legal=np.asarray(geometry['basic'])
        return stations[legal],[Polygon(rectangle_corners(point,heading,scene.ego.length,scene.ego.width))
            for point,heading in zip(points[legal],yaw[legal])]

    def _gap(self, scene, predictions, proposal):
        clock_view=None
        def reviewed(accepted,diagnostic):
            if clock_view is not None:
                clock_view.assert_inputs(scene,proposal['timing_clock'],proposal['registration'],self.config)
            return accepted,diagnostic
        if isinstance(proposal.get('registration'),dict):
            already=bool(self.state is not None or proposal.get('already_committed'))
            if already:
                clock=proposal.get('timing_clock')
                if not isinstance(clock,dict) or proposal.get('timing_clock_observation_missing'):
                    if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append('missing_registered_timing_clock')
                    return reviewed(False,dict(reason='missing_registered_timing_clock',timing_failure='missing_registered_timing_clock'))
                validate_timing_clock(clock,proposal['registration'],self.config)
                previous=(self.state or {}).get('timing_clock')
                if previous is not None and previous!=clock:
                    raise ValueError('A registered maneuver cannot replace its traversal clock')
                if self.config.get('interplan',{}).get('require_execution_model') is True:
                    observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
                    native=observed.get('state',{}) if isinstance(observed,dict) else {}
                    if (observed.get('frame_id')!=scene.frame_id or observed.get('time')!=scene.time
                            or native.get('active') is not True or native.get('committed') is not True
                            or native.get('timing_clock')!=clock):
                        return reviewed(False,dict(reason='missing_current_native_clock_confirmation',timing_failure='missing_current_native_clock_confirmation'))
            else:
                try:
                    observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
                    native=observed.get('state') if isinstance(observed,dict) else None
                    fresh_view=bool(proposal.get('normal_through_allowed') is not False
                        and not any(proposal.get(key) for key in ('committed','registration_confirmed_by_sdk',
                            'early_return','recovery_only','aborted_before_obstacle'))
                        and proposal.get('request_phase')!='registered_previous_plan'
                        and isinstance(native,dict) and observed.get('frame_id')==scene.frame_id
                        and not isinstance(observed.get('time'),(bool,np.bool_)) and observed.get('time')==scene.time
                        and not native.get('registration') and not native.get('timing_clock')
                        and all(native.get(key) is None or native.get(key) is False for key in
                            ('active','committed','already_committed','physical_borrow_started','requires_return_or_brake')))
                    constructor=_make_candidate_clock_view if fresh_view else make_timing_clock
                    created=constructor(scene,proposal['registration'],proposal['traversal_points'],self.config,
                        speed_cap=float(proposal['speed_cap_mps']),minimum_speed=float(proposal['minimum_traversal_speed_mps']),
                        progress_acceleration=float(proposal.get('traversal_acceleration_mps2',1.5)),
                        progress_jerk=float(proposal.get('traversal_jerk_mps3',3.5)))
                    if constructor is make_timing_clock:proposal['timing_clock']=created
                    else:proposal['timing_clock'],clock_view=created
                except TimingActuatorError as exc:
                    if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append('actuator_profile_infeasible')
                    return reviewed(False,dict(reason='full_return_exceeds_bounded_traversal_time',
                        timing_failure='actuator_profile_infeasible',profile_reason=str(exc)))
        bounded=proposal.get('normal_through_allowed') is False
        if bounded:
            if not already or not any(proposal.get(key) for key in ('early_return','recovery_only','aborted_before_obstacle')):
                raise ValueError('Bounded return requires an existing registered abort or recovery')
            from .borrowing_timing import maneuver_timing
            clock=proposal['timing_clock'];deadline=clock['source_time']+clock['max_duration_s']
            remaining=deadline-scene.time
            if remaining<=0.:
                return reviewed(False,dict(reason='bounded_return_original_deadline_elapsed',timing_failure='distance_not_reached_within_window'))
            # A new return geometry can be straighter than the registered
            # traversal. It does not acquire a higher original speed budget.
            # Derive cap AND floor from one final bounded policy so a motion
            # prefix/tail splice cannot supply inconsistent limits either.
            requested_cap=float(proposal['speed_cap_mps'])
            fraction=float(self.p['traversal_speed_fraction'])
            parameters=clock['parameters']
            cap=min(requested_cap,float(parameters['speed_cap']))
            floor=fraction*cap
            if floor>float(parameters['minimum_speed']):
                cap=min(cap,float(parameters['minimum_speed'])/fraction)
                floor=fraction*cap
                # Division followed by multiplication can round upward.
                # Lower only the candidate cap; never relax the validator.
                while floor>float(parameters['minimum_speed']):
                    cap=float(np.nextafter(cap,0.));floor=fraction*cap
            if cap<=0.:
                return reviewed(False,dict(reason='bounded_return_has_no_positive_original_speed_budget',
                    timing_failure='actuator_profile_infeasible'))
            proposal.update(speed_cap_mps=cap,nominal_speed_cap_mps=cap,minimum_traversal_speed_mps=floor,
                bounded_return_speed_policy=dict(requested_cap_mps=requested_cap,effective_cap_mps=cap,
                    effective_floor_mps=floor,original_clock_cap_mps=float(parameters['speed_cap']),
                    original_clock_floor_mps=float(parameters['minimum_speed'])))
            path=np.asarray(proposal['traversal_points'],float);mpc=self.config.get('mpc',{});dt=float(mpc.get('step_s',.1))
            profile=maneuver_timing(float(np.linalg.norm(scene.ego.velocity)),float(scene.diagnostics['previous_control'][0]),
                float(proposal['speed_cap_mps']),float(proposal['minimum_traversal_speed_mps']),dt,
                float(mpc.get('acceleration_max_mps2',3.)),-float(mpc.get('acceleration_min_mps2',-6.)),
                float(mpc.get('jerk_abs_max_mps3',8.)),steps=int(math.ceil(remaining/dt)),
                progress_acceleration=float(self.p['progress_acceleration']),progress_jerk=float(self.p['progress_jerk']))
            proposal['bounded_return_timing']=dict(schema='interplan-bounded-return-timing-1',
                source_frame_id=scene.frame_id,source_time=float(scene.time),deadline=deadline,remaining_s=remaining,
                path_points=path.tolist(),path_sha256=hashlib.sha256(path.astype('<f8').tobytes()).hexdigest(),
                station_anchor_s=float(project_polyline(scene.ego.position,path,heading=scene.ego.heading)[0]),profile=profile)
        self._last_timed_ego_review=None
        ego=(self._timed_ego(scene,proposal,slow=True) if clock_view is None
            else self._timed_ego(scene,proposal,slow=True,_clock_view=clock_view))
        slow_review=deepcopy(self._last_timed_ego_review)
        self._last_timed_ego_review=None
        fast=(self._timed_ego(scene,proposal) if clock_view is None
            else self._timed_ego(scene,proposal,_clock_view=clock_view))
        fast_review=deepcopy(self._last_timed_ego_review)
        if ego is None or fast is None:
            reviews=[slow_review,fast_review]
            clock_failures=[row.get('failure') for row in reviews if isinstance(row,dict) and row.get('failure') not in (None,'distance_not_reached_within_window')]
            if proposal.get('timing_clock') is not None and clock_failures:
                failure=clock_failures[0]
                if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append(failure)
                return reviewed(False,dict(reason='frozen_traversal_clock_unavailable_for_current_reference',timing_failure=failure,
                    timing_review=dict(slow=slow_review,fast=fast_review)))
            distance_only=all(isinstance(row,dict) and row.get('profile_feasible') is True
                and row.get('failure') in (None,'distance_not_reached_within_window') for row in reviews)
            failure=('distance_not_reached_within_window' if distance_only else 'actuator_profile_infeasible')
            if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append(failure)
            return reviewed(False,dict(reason='full_return_exceeds_bounded_traversal_time',
                timing_failure=failure,timing_review=dict(slow=slow_review,fast=fast_review)))
        times, positions, headings, slow_s = ego
        margin = float(self.p['time_margin_s'])
        extended = np.r_[times, times[-1]+margin]
        # Review the whole timing interval between the admitted slow schedule
        # and the faster cap schedule, along the curved path rather than its
        # convex chord (which could cut through a static obstacle).
        path=np.asarray(proposal['traversal_points'],float);path_arc=polyline_lengths(path)
        if isinstance(proposal.get('timing_clock'),dict):
            clock=proposal['timing_clock'];remaining=clock['source_time']+clock['max_duration_s']-scene.time
            if 0.<remaining<extended[-1]:extended=np.unique(np.r_[extended,remaining])
            band=(self._bounded_reference_samples(scene,proposal,extended) if bounded
                else self._frozen_reference_samples(scene,proposal,extended) if clock_view is None
                else self._frozen_reference_samples(scene,proposal,extended,_clock_view=clock_view))
            if band is None:
                return reviewed(False,dict(reason=self._frozen_band_failure,timing_failure=self._frozen_band_failure))
            lower_s=band['lower_stations'];faster_s=band['upper_stations']
            path=band['path'];path_arc=band['arc']
            positions=np.vstack((sample_polyline(path,lower_s),sample_polyline(path,faster_s)))
            post_deadline=extended>=remaining
        else:
            lower_s=np.r_[slow_s,slow_s[-1]]
            faster_s=np.interp(extended,fast[0],fast[3])
            post_deadline=np.zeros(len(extended),dtype=bool)
        body_yaw,_,_=self._body_geometry(scene,path)
        own=[];return_rows=[];return_times=[];source_stop_branch=False
        stop_stations=np.empty(0);stop_bodies=[]
        if isinstance(proposal.get('timing_clock'),dict):
            try:
                stop_stations,stop_bodies=self._source_stop_candidates(scene,proposal,band,body_yaw)
            except TimingCoverageError as exc:
                return reviewed(False,dict(reason='source_stop_guide_mapping_unavailable',
                    timing_failure='source_stop_guide_mapping_unavailable',detail=str(exc)))
        for index,(low,high) in enumerate(zip(lower_s,faster_s)):
            stations=np.linspace(min(low,high),max(low,high),max(2,int(abs(high-low)/.5)+2))
            swept_points=sample_polyline(path,stations)
            swept_yaw=np.interp(stations,path_arc,np.unwrap(body_yaw))
            own.append(unary_union([Polygon(rectangle_corners(point,heading,scene.ego.length,scene.ego.width))
                for point,heading in zip(swept_points,swept_yaw)]))
            covered=[body for station,body in zip(stop_stations,stop_bodies) if station<=float(high)]
            if covered:
                own[index]=unary_union([own[index],*covered]);source_stop_branch=True
            if post_deadline[index]:
                return_rows.append(np.c_[swept_points,swept_yaw,np.full(len(stations),band['samples']['lower_v'][index])])
                return_times.extend([float(extended[index])]*len(stations))
        if return_rows:
            returned=timing_return_geometry(scene,np.vstack(return_rows),np.asarray(return_times),proposal,self.config)
            if np.min(returned['deadline_margin'])<0.:
                return reviewed(False,dict(reason='post_deadline_band_not_wholly_on_original_source',
                    timing_failure='post_deadline_source_geometry',minimum_margin_m=float(np.min(returned['deadline_margin']))))
        conflicts = []
        clearance_roundoff=[]
        actor_continuations=[]
        minima = math.inf
        actors = {actor.id: actor for actor in scene.actors if actor.visible}
        actors.update({key:actor for key,actor in predictions.actors.items() if actor.visible})
        candidate_ids=sorted(set(proposal['hazard_actor_ids'])|set(predictions.actors))
        checked_ids=[]
        # Keep the original sweeps for frozen direct-MPC comparisons.
        hybrid=self.config.get('planner',{}).get('backend') in ('pdm','pdm_mpc')
        for identity in candidate_ids:
            actor = actors.get(identity)
            if actor is None:
                continue
            checked_ids.append(identity)
            # Static objects retain the original zero-uncertainty policy.
            stationary = actor.kind == 'static_obstacle' or (
                identity in proposal['obstacle_ids'] and self._stationary(actor))
            resting_pedestrian=False
            pedestrian_disk=hybrid and actor.kind=='pedestrian'
            residual_speed=0.
            if identity in predictions.trajectories:
                continuation=self._prediction_continuation(scene,actor,proposal,predictions,extended,
                    acceleration_bound=0. if stationary else self.p['oncoming_acceleration_bound_mps2'])
                actor_continuations.append(continuation['diagnostics'])
                if not continuation['available']:
                    if hasattr(self,'_gap_rejection_kinds'):
                        self._gap_rejection_kinds.append('current_traffic_or_observation_conflict')
                    return reviewed(False,dict(accepted=False,reason='unverifiable_prediction_terminal_motion',
                        actor_id=identity,actor_prediction_continuations=actor_continuations))
                predicted,yaw=continuation['positions'],continuation['headings']
                uncertain_time=continuation['uncertain_time']
                native_path=continuation['native_path'];native_stations=continuation['native_stations']
                direction=continuation['direction']
                residual_speed=continuation['residual_speed_mps']
                if pedestrian_disk:
                    resting_pedestrian=self._stationary_pedestrian(scene,actor,predictions)
                    continuation['diagnostics']['stationary_pedestrian']=resting_pedestrian
            else:
                # Registry-only objects keep their original current-state
                # prediction and native continuation policy.
                predicted = actor.position+extended[:,None]*actor.velocity
                yaw = np.full(len(extended), actor.heading)
                uncertain_time = extended
                native_path=self._native_actor_path(scene,actor,proposal)
                native_stations=None
                if native_path is not None:
                    native_s=float(project_polyline(actor.position,native_path,heading=actor.heading)[0])
                    native_stations=native_s+extended*np.linalg.norm(actor.velocity)
                    use_native=(extended>float(predictions.times[-1]))
                    predicted[use_native]=sample_polyline(native_path,native_stations[use_native])
                    yaw[use_native]=project_polyline(predicted[use_native],native_path)[2] if np.any(use_native) else yaw[use_native]
                direction = np.asarray(actor.velocity, float).copy()
                norm = np.linalg.norm(direction)
                if norm < .1:
                    direction = np.array([math.cos(actor.heading), math.sin(actor.heading)])
                else:
                    direction /= norm
            if resting_pedestrian:
                # A stationary pedestrian's filtered heading is not evidence
                # of an oncoming lane. Allow residual drift in every direction.
                drift=float(self.p['pedestrian_stationary_speed_mps'])
                uncertainty=drift*uncertain_time
                continuation['diagnostics'].update(uncertainty_model='observed_and_predicted_disks_with_radial_drift',
                    radial_drift_speed_mps=drift,maximum_radial_drift_m=float(np.max(uncertainty)))
            else:
                uncertainty = np.zeros(len(extended)) if stationary else .5*self.p['oncoming_acceleration_bound_mps2']*uncertain_time**2
            for index, (point, angle) in enumerate(zip(predicted, yaw)):
                # Distance to the centre segment minus the radius is exact for
                # a swept disk. Keep both the measured and predicted locations
                # occupied for a resting pedestrian, including inside P.
                radial_margin=residual_speed*uncertain_time[index]
                if pedestrian_disk:
                    radial_margin+=float(actor.radius or actor.width/2)
                    if resting_pedestrian:
                        lo,hi=actor.position,point
                        radial_margin+=uncertainty[index]
                    else:
                        offset=direction*uncertainty[index]
                        lo,hi=point-offset,point+offset
                    body=Point(point) if np.array_equal(lo,hi) else LineString((lo,hi))
                else:
                    body = actor_shape(actor, point, angle)
                if not pedestrian_disk and uncertainty[index] > 0.:
                    # Swept longitudinal uncertainty, not a radial inflated
                    # object or a fabricated known future trajectory.
                    native_after=(extended[index]>continuation['end_time_s']) if identity in predictions.trajectories else (extended[index]>float(predictions.times[-1]))
                    if native_path is not None and native_after:
                        low=float(native_stations[index]-uncertainty[index])
                        high=float(native_stations[index]+uncertainty[index])
                        if identity not in predictions.trajectories:low=max(0.,low)
                        stations=np.linspace(low,high,max(2,int((high-low)/1.)+2))
                        if identity in predictions.trajectories:
                            points,angles=self._anchored_native_samples(continuation,stations)
                        else:
                            points=sample_polyline(native_path,stations)
                            angles=project_polyline(points,native_path)[2]
                        body=unary_union([actor_shape(actor,p,h) for p,h in zip(points,angles)])
                    else:
                        lo = actor_shape(actor, point-direction*uncertainty[index], angle)
                        hi = actor_shape(actor, point+direction*uncertainty[index], angle)
                        body = unary_union((lo, body, hi)).convex_hull
                distance=float(own[index].distance(body))
                gap=float(max(distance-radial_margin,0.))
                minima = min(minima, gap)
                enough=math.isfinite(gap) and gap>=self.p['body_clearance_m']
                if not enough:
                    enough,evidence=_clearance_at_coordinate_precision(own[index],body,
                        self.p['body_clearance_m']+radial_margin,distance)
                    if evidence['roundoff_qualified']:
                        if radial_margin:evidence.update(radial_margin_m=float(radial_margin),body_clearance_m=float(gap))
                        clearance_roundoff.append(dict(actor_id=identity,time_s=float(extended[index]),**evidence))
                if not enough:
                    conflicts.append(dict(actor_id=identity, time_s=float(extended[index]), clearance_m=gap))
                    break
            # One witnessed conflict already rejects this candidate. Continue
            # with another geometric candidate rather than redundantly
            # enumerating further witnesses; admission still reviews all IDs.
            if conflicts:
                break
        diagnostic = dict(accepted=not conflicts, clearance_min_m=None if not math.isfinite(minima) else minima,
            conflicts=conflicts,actor_ids=checked_ids,candidate_actor_ids=candidate_ids,
            review_complete=not conflicts,early_exit=bool(conflicts),
            traversal_time_s=float(times[-1]), reviewed_horizon_s=float(extended[-1]),
            prediction_horizon_s=float(predictions.times[-1]), extension=(
                'causal_prediction_then_native_or_CV_with_longitudinal_acceleration_or_stationary_pedestrian_radial_drift'
                if hybrid else 'causal_prediction_then_native_inflow_chain_or_crossing_CV_with_bounded_longitudinal_acceleration'),
            acceleration_bound_mps2=float(self.p['oncoming_acceleration_bound_mps2']),
            ego_schedule='full_path_footprint_union_between_causal_slow_floor_and_fast_cap',
            verified_source_stop_branch=source_stop_branch,
            source_stop_occupancy_policy='current_admitted_guide_source_body_poses_after_original_completion_and_within_fast_interval;not_a_control_reachability_certificate',
            clearance_roundoff_qualifications=clearance_roundoff,
            actor_prediction_continuations=actor_continuations,
            minimum_traversal_speed_mps=float(proposal.get('minimum_traversal_speed_mps',.8*proposal['speed_cap_mps'])),
            observed_actor_radius_m=scene.diagnostics.get('observed_actor_radius_m'),
            unknown_arrival_gate=bool(self.p['unknown_arrival_gate']),
            limitation='current official radius-filtered tracks; unseen arrivals and changing intentions are not a continuous-time safety proof')
        if self.p['unknown_arrival_gate'] and proposal['borrowed_lane_ids'] and not proposal.get('already_committed'):
            radius=scene.diagnostics.get('observed_actor_radius_m')
            native={lane.id:lane for lane in scene.lanes}
            bound=max(float(native[key].speed_limit) for key in proposal['borrowed_lane_ids'])
            if radius is None or not math.isfinite(float(radius)):
                diagnostic.update(accepted=False,reason='unknown_observation_coverage_for_optional_arrival_gate')
                if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append('current_traffic_or_observation_conflict')
                return reviewed(False,diagnostic)
            distance=max(0.,float(radius)-float(np.max(np.linalg.norm(positions-scene.ego.position,axis=1))))
            earliest=distance/max(bound,.1)
            diagnostic['optional_unknown_arrival_assumed_time_s']=earliest
            diagnostic['optional_unknown_arrival_speed_bound_mps']=bound
            if extended[-1]>=earliest:
                diagnostic.update(accepted=False,reason='optional_unknown_arrival_gate_cannot_cover_full_return')
                if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append('current_traffic_or_observation_conflict')
                return reviewed(False,diagnostic)
        if conflicts and hasattr(self,'_gap_rejection_kinds'):
            self._gap_rejection_kinds.append('current_traffic_or_observation_conflict')
        return reviewed(not conflicts,diagnostic)

    # Absolute numerical floor relative to 1 m/s. Keep its displacement
    # in the clearance calculation whenever a terminal course is unresolved.
    _SPEED_ROUNDOFF_MPS=math.sqrt(np.finfo(float).eps)

    def _stationary_pedestrian(self,scene,actor,predictions):
        """Require sustained current observations and a complete quiet forecast."""
        if (actor.kind!='pedestrian' or predictions.frame_id!=scene.frame_id
                or predictions.time!=scene.time):
            return False
        history=actor.history
        if (len(history)<3 or any(row.get('observed') is not True or
                not all(key in row for key in ('time','velocity','position')) for row in history)):
            return False
        try:
            times=np.asarray([row['time'] for row in history],float)
            velocities=np.asarray([row['velocity'] for row in history],float)
            positions=np.asarray([row['position'] for row in history],float)
        except (TypeError,ValueError):
            return False
        duration=float(self.p['stationary_history_s'])
        if (times.shape!=(len(history),) or velocities.shape!=(len(history),2) or positions.shape!=velocities.shape
                or times[-1]!=scene.time or times[-1]-times[0]<duration or not np.isfinite(times).all()
                or np.any(np.diff(times)<=0.) or np.any(np.diff(times)>duration)):
            return False
        forecast=np.asarray(predictions.trajectories[actor.id],float)
        if (len(forecast)!=len(predictions.times) or predictions.times[0]!=0. or predictions.times[-1]<duration
                or not np.isfinite(predictions.times).all() or np.any(np.diff(predictions.times)<=0.)):
            return False
        limit=float(self.p['pedestrian_stationary_speed_mps'])
        radius=float(actor.radius or actor.width/2)
        # The drift allowance is for prediction noise. Even a slow measured
        # departure restores the dynamic policy on the current frame.
        stopped=self._SPEED_ROUNDOFF_MPS
        return bool(np.array_equal(positions[-1],actor.position) and np.array_equal(forecast[0,:2],actor.position) and
            np.linalg.norm(actor.velocity)<=stopped and
            np.all(np.linalg.norm(velocities,axis=1)<=stopped) and np.all(np.abs(forecast[:,3])<=limit) and
            np.all(np.linalg.norm(np.diff(positions,axis=0),axis=1)<=limit*np.diff(times)) and
            np.all(np.linalg.norm(positions-actor.position,axis=1)<=radius) and
            np.all(np.linalg.norm(forecast[:,:2]-actor.position,axis=1)<=radius))

    @staticmethod
    def _native_headings(path,stations):
        """Right-hand native tangent, including the terminal segment."""
        arc=polyline_lengths(path)
        indices=np.clip(np.searchsorted(arc,np.asarray(stations),side='right')-1,0,len(path)-2)
        differences=path[indices+1]-path[indices]
        return np.arctan2(differences[...,1],differences[...,0])

    @classmethod
    def _anchored_native_samples(cls,continuation,stations):
        path=continuation['native_path']
        points=continuation['anchor_position']+(sample_polyline(path,stations)-continuation['anchor_foot'])
        headings=continuation['anchor_heading']+wrap_angle(
            cls._native_headings(path,stations)-continuation['native_anchor_heading'])
        return points,headings

    def _prediction_continuation(self,scene,actor,proposal,predictions,times,*,acceleration_bound):
        """Continue the causal P endpoint, never restart its current-state model.

        P provides body yaw and scalar speed separately. Its last resolvable
        XY increment supplies a causal world-course estimate; yaw is not
        silently treated as world velocity. Native motion is only used if
        this course, endpoint face, translated path and finite coverage agree.
        """
        rows=np.asarray(predictions.trajectories[actor.id],float)
        sample_times=np.asarray(predictions.times[:len(rows)],float)
        end=float(sample_times[-1]);beyond=np.asarray(times)>end
        positions=np.column_stack([np.interp(times,sample_times,rows[:,axis]) for axis in (0,1)])
        headings=np.interp(times,sample_times,np.unwrap(rows[:,2]))
        tau=np.maximum(np.asarray(times)-end,0.)
        evidence=dict(actor_id=actor.id,prediction_end_time_s=end,terminal_speed_mps=float(rows[-1,3]),
            mode='terminal_prediction_constant_velocity',native_coverage_verified=False)
        result=dict(available=True,positions=positions,headings=headings,uncertain_time=tau,residual_speed_mps=0.,
            native_path=None,native_stations=None,end_time_s=end,diagnostics=evidence)
        displacements=np.diff(rows[:,:2],axis=0)
        scales=np.maximum(1.,np.maximum(np.max(np.abs(rows[:-1,:2]),axis=1),
            np.max(np.abs(rows[1:,:2]),axis=1)))
        resolutions=16.*np.spacing(scales)
        resolvable=np.flatnonzero(np.linalg.norm(displacements,axis=1)>resolutions)
        speed=float(rows[-1,3])
        if len(resolvable):
            k=int(resolvable[-1]);length=float(np.linalg.norm(displacements[k]))
            direction=displacements[k]/length
            direction_roundoff=float(np.spacing(max(1.,float(np.max(np.abs(rows[k:k+2,:2]))))))/length
            evidence.update(terminal_course_source='last_resolvable_prediction_xy_increment',
                course_increment_length_m=length,course_increment_resolution_m=float(resolutions[k]))
        elif 0.<=speed<=self._SPEED_ROUNDOFF_MPS:
            # No measurable course. Preserve the entire sub-resolution
            # speed as radial displacement uncertainty (m/s times seconds),
            # never as motion inferred from a box yaw or stale observation.
            result['residual_speed_mps']=speed
            evidence['terminal_residual_speed_mps']=speed
            speed=0.
            direction=np.array([math.cos(rows[-1,2]),math.sin(rows[-1,2])])
            direction_roundoff=np.finfo(float).eps
            evidence['terminal_course_source']='stationary_terminal_box_axis_for_uncertainty'
        elif end==0. and np.array_equal(rows[-1,:2],actor.position) and np.linalg.norm(actor.velocity)>0.:
            direction=np.asarray(actor.velocity,float)/np.linalg.norm(actor.velocity)
            direction_roundoff=np.finfo(float).eps
            evidence['terminal_course_source']='observed_current_velocity_at_zero_time_prediction_endpoint'
        else:
            result.update(available=not np.any(beyond),direction=np.zeros(2))
            evidence.update(mode='unavailable',reason='moving_terminal_speed_without_causal_world_course')
            return result
        result['direction']=direction
        positions[beyond]=rows[-1,:2]+tau[beyond,None]*speed*direction
        headings[beyond]=rows[-1,2]
        if not np.any(beyond):
            evidence['mode']='original_prediction_only'
            return result
        native=self._native_actor_path(scene,actor,proposal,with_lane_ids=True)
        if native is None:
            evidence['native_fallback_reason']='no_verified_current_native_chain'
            return result
        path,lane_ids=native;arc=polyline_lengths(path)
        anchor=float(project_polyline(rows[-1,:2],path,heading=rows[-1,2])[0])
        current=float(project_polyline(actor.position,path,heading=actor.heading)[0])
        lane_map={lane.id:lane for lane in scene.lanes}
        area=unary_union([_polygon(lane_map[key]) for key in lane_ids])
        if anchor<current or not covers_at_coordinate_precision(area,Point(rows[-1,:2])):
            evidence['native_fallback_reason']='terminal_not_forward_on_original_native_chain'
            return result
        segment=int(np.clip(np.searchsorted(arc,anchor,side='right')-1,0,len(path)-2))
        native_delta=path[segment+1]-path[segment]
        native_length=float(np.linalg.norm(native_delta));tangent=native_delta/native_length
        direction_error=float(np.linalg.norm(direction-tangent))
        numeric_bound=16.*(direction_roundoff+float(np.spacing(max(1.,float(np.max(np.abs(path[segment:segment+2]))))))/native_length+np.finfo(float).eps)
        evidence.update(native_terminal_course_error=direction_error,native_course_roundoff_bound=numeric_bound)
        if numeric_bound>=1. or float(direction@tangent)<=0. or direction_error>numeric_bound:
            evidence['native_fallback_reason']='terminal_world_course_differs_from_native_forward_tangent'
            return result
        stations=anchor+tau*speed
        uncertainty=.5*float(acceleration_bound)*tau**2
        low=float(np.min((stations-uncertainty)[beyond]));high=float(np.max((stations+uncertainty)[beyond]))
        evidence.update(native_anchor_station_m=anchor,native_chain_length_m=float(arc[-1]),
            native_required_lower_station_m=low,native_required_upper_station_m=high)
        if low<0. or high>float(arc[-1]):
            evidence['native_fallback_reason']='finite_native_chain_cannot_cover_terminal_mean_and_uncertainty'
            return result
        foot=sample_polyline(path,anchor)
        inspected=np.unique(np.r_[low,arc[(arc>low)&(arc<high)],anchor,high])
        translated=rows[-1,:2]+(sample_polyline(path,inspected)-foot)
        shape=LineString(translated) if len(translated)>1 else Point(translated[0])
        if not covers_at_coordinate_precision(area,shape):
            evidence['native_fallback_reason']='offset_preserving_native_continuation_leaves_verified_faces'
            return result
        result.update(native_path=path,native_stations=stations,anchor_position=rows[-1,:2].copy(),
            anchor_foot=foot,native_anchor_heading=float(math.atan2(tangent[1],tangent[0])),
            anchor_heading=float(rows[-1,2]))
        positions[beyond],headings[beyond]=self._anchored_native_samples(result,stations[beyond])
        evidence.update(mode='terminal_prediction_anchored_native_chain',native_coverage_verified=True)
        return result

    def _native_actor_path(self,scene,actor,proposal,*,with_lane_ids=False):
        """Conservative possible native continuation, never the hidden agent route."""
        if actor.kind not in ('vehicle','bicycle') or np.linalg.norm(actor.velocity)<.3:
            return None
        lanes={lane.id:lane for lane in scene.lanes}
        current=lanes.get(actor.lane_id)
        if current is None:return None
        _,_,heading=project_polyline(actor.position,current.center,heading=actor.heading)
        velocity_heading=math.atan2(actor.velocity[1],actor.velocity[0])
        if math.cos(float(velocity_heading-heading))<.5:return None
        target=set(proposal['source_lane_ids']+proposal['borrowed_lane_ids']+
            proposal.get('additional_same_direction_lane_ids',[]))
        reaches=set(target)
        for _ in range(12):
            previous=len(reaches)
            reaches.update(lane.id for lane in scene.lanes if any(key in reaches for key in lane.successors))
            if len(reaches)==previous:break
        path=clean_polyline(current.center).copy();seen={current.id};chain=[current.id]
        distance=float(np.linalg.norm(actor.velocity))*float(self.p['maximum_duration_s'])+120.
        for _ in range(20):
            s=project_polyline(actor.position,path)[0]
            if polyline_lengths(path)[-1]-s>=distance:break
            options=[lanes[key] for key in current.successors if key in lanes and key not in seen
                and np.linalg.norm(current.center[-1]-lanes[key].center[0])<=2.]
            if not options:break
            end=current.center[-1]-current.center[-2]
            def priority(lane):
                tangent=lane.center[1]-lane.center[0]
                return (lane.id not in reaches,
                    abs(float(wrap_angle(math.atan2(tangent[1],tangent[0])-math.atan2(end[1],end[0])))),lane.id)
            current=min(options,key=priority);seen.add(current.id)
            chain.append(current.id)
            path=clean_polyline(np.vstack((path,current.center)))
        return (path,tuple(chain)) if with_lane_ids else path

    def _early_return(self,scene,predictions,proposal):
        """Try a return path within the registered native map area."""
        from .borrowing_contract import native_borrowing_corridor
        route=np.asarray(proposal['source_route_points'],float)
        es,d,heading=project_polyline(scene.ego.position,route,previous_s=proposal['entry_s'],window=120.)
        if abs(d)<.3:
            return None
        lane_map={lane.id:lane for lane in scene.lanes}
        corridor,_=native_borrowing_corridor(lane_map,scene.drivable,proposal['registration'])
        obstacles=self._obstacles(scene,route,float(es))
        closest=min((row['s']-row['along'] for row in obstacles),default=math.inf)
        passed=float(es)>proposal['pass_s']
        latest=proposal['return_s'] if passed else min(proposal['out_end_s'],closest-scene.ego.length/2-self.p['body_clearance_m'])
        try:start=initial_lateral_state(scene,route,float(es),float(d),float(heading))
        except ValueError:return None
        for length in (5.,7.,9.,12.,15.):
            finish=float(es)+length
            if finish>latest+1e-7:continue
            tail=min(polyline_lengths(route)[-1],proposal['return_s']+25.) if passed else finish
            ss=spatial_samples(max(0.,float(es)-8.),tail,.35,anchors=(float(es),finish))
            dd=quintic_offsets(ss-float(es),length,start,(0.,0.,0.));dd[ss>finish]=0.
            # quintic_offsets clamps negative distances to the initial d.
            # Preserve the measured tangent/curvature behind the actual source
            # so numerical course differences do not invent a steering jump at
            # the splice. The entire future return quintic is unchanged.
            before=ss<float(es);past=ss[before]-float(es)
            dd[before]=start[0]+start[1]*past+.5*start[2]*past**2
            path=clean_polyline(_offset_world(route,ss,dd))
            cap=self._speed_cap(scene,path)
            if cap is None or not self._geometry_ok(scene,path,corridor,obstacles):continue
            trial=deepcopy(proposal)
            trial.update(early_return=True,phase='return',traversal_points=path.tolist(),world_path=path.tolist(),
                speed_cap_mps=min(cap,float(self.p['maximum_speed_mps'])),
                nominal_speed_cap_mps=min(cap,float(self.p['maximum_speed_mps'])),
                gap_review_end_world=sample_polyline(route,finish).tolist(),early_return_end_s=finish,
                aborted_before_obstacle=not passed)
            if isinstance(proposal.get('timing_clock'),dict):
                trial['normal_through_allowed']=False
            elif proposal.get('remaining_duration_s',self.p['maximum_duration_s'])<5.:
                # This never renews the registration or expands its geometry:
                # it is a bounded recovery lookahead for an already occupied
                # opposite lane after the original maneuver deadline was lost.
                trial.update(recovery_only=True,remaining_duration_s=5.)
            trial['minimum_traversal_speed_mps']=self._traversal_floor(trial,trial['speed_cap_mps'])
            if not passed:
                trial['stop_world']=sample_polyline(route,min(finish+scene.ego.length/2,closest-self.p['body_clearance_m'])).tolist()
                trial['stop_reference']='world_xy_m;project_into_current_public_route_before_use'
            accepted,gap=self._gap(scene,predictions,trial)
            if accepted:
                trial.update(gap_accepted=True,gap=gap,rejection=None,active=True,already_committed=True,
                    request_phase='accepted',escape_policy='earliest_full_body_native_return',
                    reference_reanchored=True,reference_anchor_frame_id=scene.frame_id,reference_anchor_time=float(scene.time))
                if proposal.get('reference_gap_rejection') is not None:
                    trial['reference_policy']='early_return_after_current_reference_gap_rejection'
                trial['registration']['phase']='return'
                return trial
        return None

    def _boundary_reference_options(self,route,es,start,proposal,finish,tail,*,modelled_added_hold=False):
        """Pure C2 continuation; endpoint boundaries are not observations."""
        d=float(start[0])
        returning=bool(proposal.get('early_return')) or float(es)>=float(proposal['pass_s'])
        options=[]
        if not returning and not modelled_added_hold and float(es)<float(proposal['out_end_s'])-1e-5:
            try:
                options.append((self._path_from_boundary(route,float(es),start,proposal['out_end_s'],
                    proposal['pass_s'],finish,proposal['offset_m']),proposal['offset_m'],0.))
            except (ValueError,FloatingPointError):pass
            # A long quintic can keep the observed outward curvature too long
            # even though the actual steering can release it locally. These
            # bounded C2 prefixes preserve the measured boundary and reconnect
            # to exactly the original out/pass/return stations and offset.
            for length in (1.,2.,3.,5.):
                join=float(es)+length
                if join>=float(proposal['out_end_s'])-1e-5:continue
                end=(float(d)+.5*start[1]*length,0.,0.)
                ss=spatial_samples(max(0.,float(es)-10.),tail,.35,
                    anchors=(float(es),join,proposal['out_end_s'],proposal['pass_s'],finish))
                dd=np.zeros(len(ss));before=ss<float(es);past=ss[before]-float(es)
                dd[before]=start[0]+start[1]*past+.5*start[2]*past**2
                prefix=(ss>=es)&(ss<=join)
                dd[prefix]=quintic_offsets(ss[prefix]-float(es),length,start,end)
                outgoing=(ss>join)&(ss<=proposal['out_end_s'])
                dd[outgoing]=quintic_offsets(ss[outgoing]-join,proposal['out_end_s']-join,
                    end,(proposal['offset_m'],0.,0.))
                dd[(ss>proposal['out_end_s'])&(ss<proposal['pass_s'])]=proposal['offset_m']
                returning_mask=(ss>=proposal['pass_s'])&(ss<=finish)
                dd[returning_mask]=quintic_offsets(ss[returning_mask]-proposal['pass_s'],
                    finish-proposal['pass_s'],(proposal['offset_m'],0.,0.),(0.,0.,0.))
                options.append((clean_polyline(_offset_world(route,ss,dd)),proposal['offset_m'],length))
        else:
            remaining_pass=max(0.,float(proposal['pass_s'])-float(es))
            blends=([None] if returning else list(dict.fromkeys(
                min(remaining_pass,value) for value in (3.,5.,remaining_pass) if min(remaining_pass,value)>1e-5)))
            for blend in blends:
                hold_end=float(es) if blend is None else float(es)+blend
                ss=spatial_samples(max(0.,float(es)-8.),tail,.35,
                    anchors=(float(es),hold_end,proposal['pass_s'],finish))
                dd=np.zeros(len(ss));before=ss<float(es);past=ss[before]-float(es)
                dd[before]=start[0]+start[1]*past+.5*start[2]*past**2
                if returning:
                    future=(ss>=es)&(ss<=finish)
                    dd[future]=quintic_offsets(ss[future]-float(es),finish-float(es),start,(0.,0.,0.))
                else:
                    joining=(ss>=es)&(ss<=hold_end)
                    dd[joining]=quintic_offsets(ss[joining]-float(es),hold_end-float(es),start,(float(d),0.,0.))
                    dd[(ss>hold_end)&(ss<proposal['pass_s'])]=float(d)
                    returning_mask=(ss>=proposal['pass_s'])&(ss<=finish)
                    dd[returning_mask]=quintic_offsets(ss[returning_mask]-proposal['pass_s'],
                        finish-proposal['pass_s'],(float(d),0.,0.),(0.,0.,0.))
                options.append((clean_polyline(_offset_world(route,ss,dd)),float(d),0.))
        return options

    def _motion_reference_options(self,scene,proposal,route,domains):
        """Use only short causal support; the frozen maneuver remains intent."""
        from .borrowing_motion import selected_motion_prefix
        from .realtime_solver import bicycle_geometry
        full=selected_motion_prefix(scene,proposal.get('motion_witness'),self.config)
        if full is None:return []
        dt=float(self.config.get('mpc',{}).get('step_s',.1))
        substeps=int(self.config.get('mpc',{}).get('physics_substeps',5))
        wheelbase,rear=bicycle_geometry(scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
        options=[];seen=set()
        for bound in (.3,.5,1.):
            count=min(len(full['used_controls']),int(math.floor(bound/dt+1e-9)))
            if count<1 or count in seen:continue
            seen.add(count)
            controls=np.asarray(full['used_controls'])[:count]
            states=np.asarray(full['states_world'])[:count+1]
            terminal=states[-1];delta=float(controls[-1,1])
            beta=math.atan(rear/wheelbase*math.tan(delta))
            velocity=terminal[3]*np.array([math.cos(terminal[2]+beta),math.sin(terminal[2]+beta)])
            if count>1:
                previous_beta=math.atan(rear/wheelbase*math.tan(float(controls[-2,1])))
                previous_velocity=states[-2,3]*np.array([math.cos(states[-2,2]+previous_beta),math.sin(states[-2,2]+previous_beta)])
            else:previous_velocity=np.asarray(scene.ego.velocity,float)
            motion=dict(full,states_world=states,used_controls=controls,times=np.asarray(full['times'])[:count+1],
                dense_states_world=np.asarray(full['dense_states_world'])[:count*substeps+1],
                dense_times=np.asarray(full['dense_times'])[:count*substeps+1],
                terminal_state_world=terminal,terminal_world_velocity=velocity,
                terminal_world_acceleration=(velocity-previous_velocity)/dt,
                terminal_speed_mps=float(terminal[3]),terminal_heading_rad=float(terminal[2]),
                terminal_acceleration_mps2=float(controls[-1,0]),terminal_steering_rad=delta,
                terminal_time_offset_s=count*dt,remaining_duration_s=count*dt,
                selected_suffix_duration_s=float(full['remaining_duration_s']))
            options.extend(self._motion_prefix_reference_options(scene,proposal,route,domains,motion))
        return options

    def _motion_prefix_reference_options(self,scene,proposal,route,domains,motion):
        """Splice a short modelled boundary, never a future observed scene."""
        from .realtime_solver import bicycle_geometry
        if motion['terminal_time_offset_s']>=float(proposal['remaining_duration_s']):return []
        terminal=np.asarray(motion['terminal_state_world'],float)
        velocity=np.asarray(motion['terminal_world_velocity'],float)
        es,d,heading=project_polyline(terminal[:2],route,previous_s=proposal['entry_s'],window=120.)
        k,kp=frame_geometry(route,float(es));denominator=1.-k*float(d)
        course=math.atan2(velocity[1],velocity[0]) if np.linalg.norm(velocity)>.3 else float(terminal[2])
        difference=float(wrap_angle(course-heading))
        if denominator<=.05 or abs(difference)>=1.2:return []
        slope=denominator*math.tan(difference)
        wheelbase,rear=bicycle_geometry(scene.ego.length,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m)
        dense=np.asarray(motion['dense_states_world'],float)
        prefix_max_speed=float(np.max(dense[:,3]))
        maximum_speed=min(float(self.p['maximum_speed_mps']),float(scene.rules.get('speed_limit',12.)),
            float(self.config.get('mpc',{}).get('maximum_speed_mps',33.3333333)))
        if prefix_max_speed>maximum_speed+1e-8:return []
        substeps=int(self.config.get('mpc',{}).get('physics_substeps',5))
        maximum_lateral=0.
        for index,control in enumerate(np.asarray(motion['used_controls'])):
            b=math.atan(rear/wheelbase*math.tan(float(control[1])))
            speeds=dense[index*substeps:(index+1)*substeps+1,3]
            maximum_lateral=max(maximum_lateral,float(np.max(speeds**2))*abs(math.sin(b))/rear)
        if maximum_lateral>float(self.config.get('mpc',{}).get('lateral_acceleration_abs_max_mps2',4.89))+1e-8:return []
        curvature=math.sin(math.atan(rear/wheelbase*math.tan(motion['terminal_steering_rad'])))/rear
        second=(curvature*(denominator**2+slope**2)**1.5-k*denominator**2-kp*d*slope-2*k*slope**2)/denominator
        start=(float(d),float(slope),float(second))
        finish=float(proposal.get('early_return_end_s',proposal['return_s']))
        if finish<=es+1e-5:
            source=unary_union([_polygon(lane) for lane in scene.lanes if lane.id in proposal['source_lane_ids']])
            endpoint_body=Polygon(rectangle_corners(terminal[:2],terminal[2],scene.ego.length,scene.ego.width))
            if not source.buffer(.001).covers(endpoint_body):return []
            finish=min(float(polyline_lengths(route)[-1]),float(es)+5.)
        tail=(finish if proposal.get('aborted_before_obstacle') else min(float(polyline_lengths(route)[-1]),finish+25.))
        tails=[(*item,False) for item in self._boundary_reference_options(route,float(es),start,proposal,finish,tail)]
        endpoint_body=Polygon(rectangle_corners(terminal[:2],terminal[2],scene.ego.length,scene.ego.width))
        if (not proposal.get('early_return') and float(es)<float(proposal['out_end_s'])-1e-5
                and domains['borrow_corridor'].buffer(.001).covers(endpoint_body)):
            tails.extend((*item,True) for item in self._boundary_reference_options(route,float(es),start,
                proposal,finish,tail,modelled_added_hold=True))
        actual_s,actual_d,actual_heading=project_polyline(scene.ego.position,route,
            previous_s=proposal['entry_s'],window=120.)
        actual_start=initial_lateral_state(scene,route,float(actual_s),float(actual_d),float(actual_heading))
        past_s=spatial_samples(max(0.,float(actual_s)-8.),float(actual_s),.35)
        z=past_s-float(actual_s)
        past_d=actual_start[0]+actual_start[1]*z+.5*actual_start[2]*z*z
        past=_offset_world(route,past_s,past_d)
        prefix=np.asarray(motion['dense_states_world'],float)[:,:2]
        evidence=dict(schema='interplan-selected-motion-handoff-1',
            witness_source_frame_id=motion['witness_source_frame_id'],witness_source_time=motion['witness_source_time'],
            age_s=motion['age_s'],start_segment_index=motion['start_segment_index'],
            prefix_duration_s=motion['terminal_time_offset_s'],used_control_count=len(motion['used_controls']),
            maximum_reference_prefix_s=1.,selected_suffix_duration_s=motion['selected_suffix_duration_s'],
            prefix_control_limits_rechecked=True,prefix_max_speed_mps=prefix_max_speed,
            prefix_max_lateral_acceleration_mps2=maximum_lateral,
            source_anchor_world=np.asarray(motion['source_anchor_world']).tolist(),
            modelled_endpoint_world=terminal.tolist(),endpoint_kind='modelled_not_observed',
            current_gap_review_required=True)
        options=[]
        for path,offset,recovery,modelled_hold in tails:
            tail_cap=self._speed_cap(scene,path,boundary_position=terminal[:2],boundary_heading=float(terminal[2]))
            if tail_cap is None:continue
            arc=polyline_lengths(path);anchor=float(project_polyline(terminal[:2],path)[0])
            future=path[arc>=anchor-1e-7]
            if not len(future) or np.linalg.norm(future[0]-terminal[:2])>1e-6:continue
            combined=clean_polyline(np.vstack((past[:-1],prefix,future[1:])))
            options.append((combined,offset,recovery,dict(evidence,tail_speed_cap_mps=float(tail_cap),
                modelled_endpoint_hold_in_added_corridor=modelled_hold)))
        return options

    def _active_reference(self,scene,predictions,proposal):
        """Keep the registered maneuver while its current gap remains valid."""
        accepted,gap=self._gap(scene,predictions,proposal)
        if accepted:
            trial=deepcopy(proposal)
            trial.pop('motion_handoff',None)
            trial.pop('reference_gap_rejection',None)
            trial.update(gap_accepted=True,gap=gap,reference_policy='persistent_registered_maneuver',
                reference_reanchored=False,execution_admitted=False)
            return trial
        proposal['reference_gap_rejection']=deepcopy(gap)
        proposal['execution_admitted']=False
        proposal['reference_policy']='current_reference_gap_rejected'
        recovered=self._reconnect_active_reference(scene,predictions,proposal)
        if recovered is not None:
            recovered['reference_policy']='repaired_after_current_reference_gap_rejection'
        return recovered

    def _reconnect_active_reference(self,scene,predictions,proposal):
        """Reconnect the remaining bounded maneuver to the observed pose.

        The registration remains frozen. A nominal reference is not a measured
        ego state, so neither its projected position nor its tangent may stand
        in for the current body during a renewed full-maneuver gap review.
        """
        from types import SimpleNamespace
        from .borrowing_contract import borrowing_geometry
        route=np.asarray(proposal['source_route_points'],float)
        es,d,heading=project_polyline(scene.ego.position,route,
            previous_s=proposal['entry_s'],window=120.)
        try:
            start=initial_lateral_state(scene,route,float(es),float(d),float(heading))
            proxy=SimpleNamespace(scenario=scene.scenario,time=scene.time,lanes=scene.lanes,
                drivable=scene.drivable,diagnostics={'interplan_borrowing':dict(proposal,
                    active=True,already_committed=True,request_phase='accepted')})
            domains=borrowing_geometry(proxy)
        except (ValueError,IndexError):
            return None
        if domains is None:return None
        finish=float(proposal.get('early_return_end_s',proposal['return_s']))
        passed=float(es)>=float(proposal['pass_s'])
        returning=bool(proposal.get('early_return')) or passed
        total=float(polyline_lengths(route)[-1])
        if finish<=es+1e-5:
            body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
            own=unary_union([_polygon(lane) for lane in scene.lanes if lane.id in proposal['source_lane_ids']])
            if not own.buffer(.001).covers(body):return None
            # The physical return has already happened; this is an ordinary
            # continuation wholly within the source lanes during the hold.
            finish=min(total,float(es)+5.);returning=True
        tail=(finish if proposal.get('aborted_before_obstacle') else min(total,finish+25.))
        options=self._motion_reference_options(scene,proposal,route,domains)
        options.extend(self._boundary_reference_options(route,float(es),start,proposal,finish,tail))
        obstacles=self._obstacles(scene,route,float(es))
        for option in options:
            path,pass_offset,recovery_length=option[:3]
            if len(option)>3:
                cap=max(float(option[3]['tail_speed_cap_mps']),float(option[3]['prefix_max_speed_mps']))
                floor_cap=float(option[3]['tail_speed_cap_mps'])
            else:
                cap=self._speed_cap(scene,path);floor_cap=cap
            if cap is None or not self._geometry_ok(scene,path,domains['corridor'],obstacles):continue
            arc=polyline_lengths(path);anchor=float(project_polyline(scene.ego.position,path)[0])
            future=path[arc>=anchor-1e-7]
            if any(not covers_at_coordinate_precision(domains['field_corridor'],Point(point)) for point in future):continue
            trial=deepcopy(proposal)
            trial.pop('motion_handoff',None)
            if len(option)>3:trial['motion_handoff']=deepcopy(option[3])
            trial.update(traversal_points=path.tolist(),world_path=path.tolist(),
                speed_cap_mps=float(cap),nominal_speed_cap_mps=float(cap),
                minimum_traversal_speed_mps=self._traversal_floor(proposal,float(floor_cap)),
                reference_reanchored=True,reference_anchor_frame_id=scene.frame_id,
                reference_anchor_time=float(scene.time),active_pass_offset_m=float(pass_offset),
                reference_curvature_recovery_m=float(recovery_length))
            accepted,gap=self._gap(scene,predictions,trial)
            if accepted:
                trial.update(gap_accepted=True,gap=gap)
                return trial
        return None

    def _source_tail_admission(self,scene,predictions,proposal,rejection,*,source_stations=None):
        """Recheck two fixed tails only after a fresh source-return rejection."""
        if not self.enabled or scene.scenario!='interplan':return None
        if rejection.get('timing_failure')!='post_deadline_source_geometry':return None
        if (getattr(predictions,'frame_id',None)!=scene.frame_id
                or isinstance(getattr(predictions,'time',None),(bool,np.bool_))
                or getattr(predictions,'time',None)!=scene.time):
            return None
        if (self.state is not None or any(proposal.get(name) for name in
                ('active','already_committed','committed','early_return','recovery_only','cancelled','completed'))
                or proposal.get('normal_through_allowed') is False
                or proposal.get('phase') in ('return','returning','early_return','recovery','complete','completed','cancelled')
                or proposal.get('registration_confirmed_by_sdk') is True
                or proposal.get('request_phase')=='registered_previous_plan'):
            return None
        observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
        if (not isinstance(observed,dict) or observed.get('frame_id')!=scene.frame_id
                or isinstance(observed.get('time'),(bool,np.bool_)) or observed.get('time')!=scene.time
                or not isinstance(observed.get('state'),dict)
                or any(observed['state'].get(name) is not None and observed['state'].get(name) is not False for name in
                    ('active','committed','already_committed'))):
            return None
        registration=proposal['registration']
        if (registration.get('source_frame_id')!=scene.frame_id
                or isinstance(registration.get('source_time'),(bool,np.bool_))
                or registration.get('source_time')!=scene.time
                or registration.get('maneuver_id')!=proposal['maneuver_id']
                or any(registration.get(name)!=proposal.get(name) for name in ('out_end_s','pass_s','return_s'))):
            return None
        diagnostic=dict(policy='two_fixed_C2_source_tail_hypotheses',
            original_rejection=rejection['timing_failure'],variant_limit=2,attempts=[],execution_certificate=False)
        proposal['source_tail_connection']=diagnostic
        route=np.asarray(registration['source_route_points'],float)
        path=np.asarray(proposal['traversal_points'],float)
        if source_stations is None:
            generated,source_stations=self._path(scene,route,proposal['out_end_s'],proposal['pass_s'],
                proposal['return_s'],proposal['offset_m'],with_source_stations=True)
            if (generated.shape!=path.shape or generated.dtype!=path.dtype or generated.tobytes()!=path.tobytes()):
                diagnostic['status']='original_generated_station_binding_unavailable'
                return None
        amplitude=self.config.get('risk',{}).get('body_clearance_margin_m',.05)
        obstacles=self._obstacles(scene,route,float(proposal['entry_s']))
        for signed,candidate,support in c2_source_tail_paths(route,path,source_stations,proposal['return_s'],amplitude):
            attempt=dict(amplitude_m=signed);diagnostic['attempts'].append(attempt)
            cap=self._speed_cap(scene,candidate)
            if cap is None or cap<float(proposal['speed_cap_mps']):
                attempt['rejection']='original_speed_cap_not_supported';continue
            try:
                narrowed,corridor,borrow=self._narrow_registration(scene,registration,candidate,proposal['offset_m'])
            except ValueError:
                attempt['rejection']='native_registration_unavailable';continue
            # This reference repair cannot acquire another face, lateral
            # extent, speed policy, or any new registered maneuver boundary.
            if narrowed!=registration:
                attempt['rejection']='tail_requires_different_registration';continue
            if not self._geometry_ok(scene,candidate,corridor,obstacles):
                attempt['rejection']=self._geometry_failure.get('reason','full_path_geometry');continue
            trial=deepcopy(proposal)
            for name in ('timing_clock','bounded_return_timing','motion_witness',
                    'gap','source_tail_connection','stop_world','stop_policy','stop_reference','complete_since',
                    'maneuver_completion'):
                trial.pop(name,None)
            digest=hashlib.sha256(candidate.astype('<f8').tobytes()).hexdigest()
            identity=dict(parent=proposal['maneuver_id'],frame_id=scene.frame_id,time=float(scene.time),
                out_end_s=proposal['out_end_s'],offset_m=proposal['offset_m'],path_sha256=digest)
            identity='borrow_'+hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()[:20]
            narrowed['maneuver_id']=identity
            trial.update(maneuver_id=identity,registration=narrowed,traversal_points=candidate.tolist(),
                world_path=candidate.tolist(),corridor_wkt=corridor.wkt,borrow_corridor_wkt=borrow.wkt,
                active=False,gap_accepted=False,execution_admitted=False,request_phase='proposal')
            permission_end=min(float(polyline_lengths(route)[-1]),
                float(proposal['return_s'])+float(registration.get('body_margin_m',0.)))
            trial['prepare_geometry_scope']=self._prepare_geometry_scope(support,permission_end)
            trial['observation']=self._observation(scene,trial)
            trial['hazard_actor_ids']=list(trial['observation']['hazard_actor_ids'])
            missing=sorted(set(trial['hazard_actor_ids'])-(set(predictions.actors)&set(predictions.trajectories)))
            if missing:
                attempt['rejection']='source_tail_prediction_scope_not_covered'
                if hasattr(self,'_gap_rejection_kinds'):self._gap_rejection_kinds.append(attempt['rejection'])
                continue
            accepted,gap=self._gap(scene,predictions,trial)
            attempt.update(gap_accepted=bool(accepted),rejection=None if accepted else gap.get('reason',
                'observed_traffic_blocks_full_return_window' if gap.get('conflicts') else 'traffic_gap_rejected'),
                timing_failure=gap.get('timing_failure'),conflict_count=len(gap.get('conflicts',[])),
                clearance_min_m=gap.get('clearance_min_m'))
            if accepted:
                diagnostic.update(status='selected',selected_amplitude_m=signed,path_sha256=digest,
                    prefix_XY_unchanged=True,full_path_geometry_checked=True,original_speed_policy_unchanged=True)
                trial.update(gap_accepted=True,gap=gap,source_tail_connection=deepcopy(diagnostic))
                return trial
        diagnostic['status']='no_admissible_source_tail_connection'
        return None

    def _fresh_staging_source(self,scene,predictions,proposal):
        """A source-only opportunity cannot revive any installed maneuver."""
        if (not self.enabled or scene.scenario!='interplan' or self.state is not None
                or getattr(predictions,'frame_id',None)!=scene.frame_id
                or isinstance(getattr(predictions,'time',None),(bool,np.bool_))
                or getattr(predictions,'time',None)!=scene.time
                or any(proposal.get(name) for name in ('active','already_committed','committed',
                    'early_return','recovery_only','cancelled','completed'))
                or proposal.get('registration_confirmed_by_sdk') is True
                or proposal.get('request_phase')=='registered_previous_plan'
                or proposal.get('normal_through_allowed') is False):return False
        observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
        registration=proposal.get('registration',{})
        return bool(isinstance(registration,dict) and registration.get('schema')==SCHEMA
            and isinstance(proposal.get('maneuver_id'),str) and bool(proposal['maneuver_id'])
            and isinstance(observed,dict) and observed.get('frame_id')==scene.frame_id
            and not isinstance(observed.get('time'),(bool,np.bool_)) and observed.get('time')==scene.time
            and isinstance(observed.get('state'),dict)
            and all(observed['state'].get(name) is None or observed['state'].get(name) is False
                for name in ('active','committed','already_committed'))
            and registration.get('source_frame_id')==scene.frame_id
            and not isinstance(registration.get('source_time'),(bool,np.bool_))
            and registration.get('source_time')==scene.time
            and registration.get('maneuver_id')==proposal.get('maneuver_id'))

    def _staging_approach_summary(self,scene,predictions,proposal,gap,holding):
        if not self._fresh_staging_source(scene,predictions,proposal):return None
        if (not isinstance(holding,dict) or holding.get('frame_id')!=scene.frame_id
                or isinstance(holding.get('time'),(bool,np.bool_))
                or holding.get('time')!=scene.time or holding.get('holding_gate_suspended')):return None
        status=holding.get('departure_hold',{})
        if not isinstance(status,dict):return None
        binding=holding.get('departure_hold_binding')
        witness=status.get('current_stopping_witness',{})
        model=scene.diagnostics.get('interplan_execution_model',{})
        profile_hash=model.get('profile_sha256') if isinstance(model,dict) else None
        if (not isinstance(binding,dict) or binding!=self.departure_hold or not isinstance(witness,dict)
                or status.get('frame_id')!=scene.frame_id or isinstance(status.get('time'),(bool,np.bool_))
                or status.get('time')!=scene.time
                or status.get('usable_for_staging') is not True or status.get('source_near_gate') is not False
                or status.get('past_holding_gate') is not False or witness.get('available') is not True
                or witness.get('source_frame_id')!=scene.frame_id
                or isinstance(witness.get('source_time'),(bool,np.bool_))
                or witness.get('source_time')!=scene.time
                or not isinstance(profile_hash,str) or len(profile_hash)!=64
                or witness.get('execution_profile_sha256')!=profile_hash):return None
        from .departure_hold import qualified_hold_chart
        if qualified_hold_chart(scene,binding) is None:return None
        source=self._source(scene)
        body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
        if (source is None or source[1]!=proposal['registration'].get('source_anchor_lane_id')
                or source[2]!=proposal['registration'].get('source_lane_ids')
                or not covers_at_coordinate_precision(source[3].intersection(scene.drivable),body)):return None
        return dict(holding,schema='interplan-source-approach-1',phase='approach',
            available=False,active=False,gap_accepted=False,execution_admitted=False,permission='none',
            source_only_staging=True,source_anchor_lane_id=source[1],source_lane_ids=list(source[2]),
            obstacle_ids=list(proposal['obstacle_ids']),hazard_actor_ids=list(proposal['hazard_actor_ids']),
            rejection=gap.get('reason','observed_traffic_blocks_full_return_window'),
            timing_failure=gap.get('timing_failure'),borrowing_gap_rejection=deepcopy(gap),
            prediction_frame_id=predictions.frame_id,prediction_time=float(predictions.time),
            alternative_admission=deepcopy(proposal.get('alternative_admission')),
            source_tail_connection=deepcopy(proposal.get('source_tail_connection')),
            policy='ordinary_source_progress_before_fixed_qualified_staging_gate;no_temporary_permission')

    def _alternative_admission(self,scene,predictions,proposal):
        """Review finite unregistered outgoing families before waiting."""
        from .borrowing_contract import native_borrowing_corridor
        if (self.state is not None or proposal.get('already_committed') or proposal.get('committed')
                or proposal.get('registration_confirmed_by_sdk') is True
                or proposal.get('request_phase')=='registered_previous_plan'):
            return None
        observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
        if (isinstance(observed,dict) and observed.get('frame_id')==scene.frame_id
                and observed.get('time')==scene.time and isinstance(observed.get('state'),dict)
                and any(observed['state'].get(name) is True for name in ('active','committed','already_committed'))):
            return None
        registration=proposal['registration']
        if (registration.get('source_frame_id')!=scene.frame_id
                or registration.get('source_time')!=scene.time):
            raise ValueError('Alternative entry geometry must use its current source observation')
        # The actual proposal remains strict. Only optional alternative faces
        # may be discarded; a corrupt selected/source contract is not hidden.
        native_borrowing_corridor(scene.lanes,scene.drivable,registration)
        candidate_registration=deepcopy(registration)
        candidate_registration['borrowed_lane_ids']=proposal.get('candidate_borrowed_lane_ids',registration['borrowed_lane_ids'])
        candidate_registration['additional_same_direction_lane_ids']=proposal.get('candidate_same_direction_lane_ids',registration.get('additional_same_direction_lane_ids',[]))
        candidate_registration,corridor,_,rejected=self._candidate_corridor(scene,candidate_registration)
        diagnostic=dict(status='searching',rejected_lanes=rejected,
            validated_borrowed_lane_ids=list(candidate_registration['borrowed_lane_ids']),
            validated_same_direction_lane_ids=list(candidate_registration['additional_same_direction_lane_ids']))
        proposal['alternative_admission']=diagnostic
        route=np.asarray(registration['source_route_points'],float)
        es=project_polyline(scene.ego.position,route)[0]
        obstacles=self._obstacles(scene,route,float(es))
        entry=float(proposal['entry_s']);current_out=float(proposal['out_end_s'])
        search=proposal.get('outgoing_geometry_search',{})
        original_distance=float(search.get('original_outgoing_distance_m',current_out-entry))
        # Preserve the original offset alternatives first. Only after their
        # traffic rejection visit the same two vehicle-length extensions that
        # prepare already reviews, without changing entry/pass/return bounds.
        outgoing=[current_out]
        for distance in (min(30.,original_distance+scene.ego.length/2),
                         min(30.,original_distance+scene.ego.length)):
            end=entry+distance
            if end>current_out+1e-7 and end<float(proposal['pass_s']) and end not in outgoing:
                outgoing.append(end)
        permission_end=min(float(polyline_lengths(route)[-1]),
            float(proposal['return_s'])+float(registration.get('body_margin_m',0.)))
        diagnostic.update(geometry_variant_limit_per_family=6,geometry_variant_limit_total=18,
            outgoing_family_order_s=list(outgoing),families=[],geometry_variants=0)
        geometry_registration={key:value for key,value in candidate_registration.items()
            if key not in ('maneuver_id','source_frame_id','source_time','phase')}
        key=hashlib.sha256(np.asarray(proposal['traversal_points'],float).tobytes()+
            str((scene.ego.position.tolist(),scene.ego.velocity.tolist(),scene.ego.acceleration.tolist(),scene.ego.heading,
                 scene.ego.length,scene.ego.width,scene.ego.wheelbase_m,scene.ego.rear_axle_to_center_m,
                 scene.diagnostics.get('previous_control'),scene.rules.get('speed_limit'),
                 [(row['actor'].id,row['actor'].position.tolist(),row['actor'].heading,
                   row['actor'].length,row['actor'].width) for row in obstacles])).encode()+
            str(('finite_outgoing_families_1',outgoing,self.p['maximum_offset_m'],permission_end)).encode()+
            json.dumps(geometry_registration,sort_keys=True).encode()+
            self._native_geometry_fingerprint(scene)).hexdigest()
        if key!=self._alternative_key:
            self._alternative_key,self._alternative_geometry=key,{}
        offsets=sorted(np.r_[np.arange(-.5,-self.p['maximum_offset_m']-.01,-.25),
            np.arange(.5,self.p['maximum_offset_m']+.01,.25)],key=abs)
        total_index=0
        for family_index,out_end in enumerate(outgoing):
            if out_end not in self._alternative_geometry:
                variants=[]
                for offset in offsets:
                    if family_index==0 and abs(offset-proposal['offset_m'])<1e-7:continue
                    try:
                        path,support=self._path(scene,route,out_end,proposal['pass_s'],proposal['return_s'],float(offset),
                            with_source_stations=True)
                        cap=self._speed_cap(scene,path)
                    except (ValueError,FloatingPointError):continue
                    if cap is None or not self._geometry_ok(scene,path,corridor,obstacles,
                            source_stations=support,permission_end_s=permission_end):continue
                    variants.append(dict(offset_m=float(offset),out_end_s=float(out_end),
                        traversal_points=path.tolist(),speed_cap_mps=float(cap),_source_stations=support))
                    if len(variants)>=6:break
                self._alternative_geometry[out_end]=variants
            variants=self._alternative_geometry[out_end]
            family=dict(out_end_s=float(out_end),geometry_variants=len(variants),traffic_reviews=0)
            diagnostic['families'].append(family)
            diagnostic['geometry_variants']+=len(variants)
            for variant in variants:
                index=total_index;total_index+=1
                trial=deepcopy(proposal)
                # Generated sampling evidence stays in the private geometry
                # cache. Only plain selected-reference fields enter the RPC.
                trial.update({name:deepcopy(variant[name]) for name in
                    ('offset_m','out_end_s','traversal_points','speed_cap_mps')})
                trial['world_path']=trial['traversal_points']
                trial['nominal_speed_cap_mps']=trial['speed_cap_mps']
                trial['minimum_traversal_speed_mps']=self.p['traversal_speed_fraction']*trial['speed_cap_mps']
                trial['side']='left' if trial['offset_m']>0. else 'right'
                support=variant['_source_stations']
                trial['prepare_geometry_scope']=self._prepare_geometry_scope(support,permission_end)
                trial['outgoing_geometry_search']=dict(search,
                    policy='finite_original_outgoing_family_after_traffic_rejection',
                    original_outgoing_distance_m=original_distance,
                    selected_outgoing_distance_m=float(out_end-entry),
                    completion_extension_m=float(out_end-entry-original_distance))
                try:
                    original=deepcopy(candidate_registration)
                    original.update(out_end_s=trial['out_end_s'],speed_cap_mps=trial['speed_cap_mps'])
                    narrowed,chosen_corridor,borrow=self._narrow_registration(scene,original,
                        np.asarray(trial['traversal_points']),trial['offset_m'])
                except ValueError:continue
                trial['registration']=narrowed
                trial['borrowed_lane_ids']=narrowed['borrowed_lane_ids']
                trial['additional_same_direction_lane_ids']=narrowed.get('additional_same_direction_lane_ids',[])
                trial['kind']=('temporary_oncoming_borrow' if trial['borrowed_lane_ids'] else
                    'same_direction_bypass' if trial['additional_same_direction_lane_ids'] else 'inlane_nudge')
                trial['corridor_wkt']=chosen_corridor.wkt;trial['borrow_corridor_wkt']=borrow.wkt
                if not self._geometry_ok(scene,np.asarray(trial['traversal_points']),chosen_corridor,obstacles,
                        source_stations=support,permission_end_s=permission_end):continue
                path_digest=hashlib.sha256(np.asarray(trial['traversal_points'],dtype='<f8').tobytes()).hexdigest()
                identity=dict(parent=proposal['maneuver_id'],frame_id=scene.frame_id,time=float(scene.time),
                    out_end_s=trial['out_end_s'],offset_m=trial['offset_m'],path_sha256=path_digest)
                identity='borrow_'+hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()[:20]
                trial['maneuver_id']=identity;trial['registration']['maneuver_id']=identity
                trial['observation']=self._observation(scene,trial)
                trial['hazard_actor_ids']=list(trial['observation']['hazard_actor_ids'])
                missing=sorted(set(trial['hazard_actor_ids'])-
                    (set(predictions.actors)&set(predictions.trajectories)))
                if missing:
                    family.setdefault('prediction_scope_rejections',[]).append(dict(index=index,missing_actor_ids=missing))
                    if hasattr(self,'_gap_rejection_kinds'):
                        self._gap_rejection_kinds.append('alternative_prediction_scope_not_covered')
                    continue
                family['traffic_reviews']+=1
                accepted,gap=self._gap(scene,predictions,trial)
                if not accepted:
                    connected=self._source_tail_admission(scene,predictions,trial,gap,source_stations=support)
                    if connected is not None:
                        trial=connected;accepted=True;gap=trial['gap']
                    if trial.get('source_tail_connection') is not None:
                        family.setdefault('source_tail_reviews',[]).append(dict(index=index,
                            review=deepcopy(trial['source_tail_connection'])))
                if accepted:
                    trial.update(gap_accepted=True,gap=gap,alternative_selected=True,alternative_index=index)
                    trial['alternative_admission']=deepcopy(diagnostic)
                    trial['alternative_admission'].update(status='selected',selected_index=index,
                        selected_family_index=family_index,selected_out_end_s=float(out_end))
                    return trial
        diagnostic['status']=('no_traffic_admissible_alternative' if diagnostic['geometry_variants']
            else 'no_valid_alternative_geometry')
        return None

    def select(self, scene, predictions, proposal=None):
        def ordinary_approach(summary):
            # No temporary domain, waiting line, or zero-speed request is
            # inherited by the ordinary source-lane planner. Keep the source
            # observation and hazard IDs for its current collision prediction.
            for key in ('interplan_borrowing','interplan_borrowing_proposal','planning_scope',
                    'object_scope','perception_scope','planning_hazard_scope','road_rule_observations'):
                scene.diagnostics.pop(key,None)
            scene.diagnostics['interplan_borrowing_approach']=deepcopy(summary)
            self.pending=None
            self.last_diagnostics=deepcopy(summary)
            return None
        proposal = self.prepare(scene) if proposal is None else deepcopy(proposal)
        if proposal is None:
            holding=self._departure_hold_summary(scene)
            if holding is not None:scene.diagnostics['interplan_borrowing_approach']=holding
            elif self.departure_hold is not None:
                # None means no reference candidate, not proof that an
                # existing fixed source opportunity budget disappeared.
                unavailable=dict(schema='interplan-source-approach-1',frame_id=scene.frame_id,time=float(scene.time),
                    phase='approach',permission='none',available=False,active=False,gap_accepted=False,
                    execution_admitted=False,source_staging_unavailable=True,
                    departure_hold_binding=deepcopy(self.departure_hold),
                    qualification_rejection='previously_bound_departure_hold_no_longer_qualified')
                scene.diagnostics['interplan_borrowing_approach']=unavailable
                self.last_diagnostics=deepcopy(unavailable)
            else:scene.diagnostics.pop('interplan_borrowing_approach',None)
            return None
        proposal['speed_cap_mps']=float(proposal.get('nominal_speed_cap_mps',proposal['registration'].get('speed_cap_mps',proposal['speed_cap_mps'])))
        proposal['minimum_traversal_speed_mps']=self._traversal_floor(proposal,proposal['speed_cap_mps'])
        fingerprint=hashlib.sha256()
        fingerprint.update(str((scene.frame_id,scene.time,proposal['maneuver_id'],
            np.asarray(scene.ego.position).tolist(),np.asarray(scene.ego.velocity).tolist(),scene.ego.heading)).encode())
        fingerprint.update(np.asarray(proposal['traversal_points'],dtype=float).tobytes())
        fingerprint.update(json.dumps(dict(registration=proposal['registration'],
            candidate_borrowed_lane_ids=proposal.get('candidate_borrowed_lane_ids'),
            candidate_same_direction_lane_ids=proposal.get('candidate_same_direction_lane_ids')),
            sort_keys=True).encode())
        fingerprint.update(self._native_geometry_fingerprint(scene))
        fingerprint.update(json.dumps(proposal.get('motion_witness'),sort_keys=True).encode())
        fingerprint.update(json.dumps(proposal.get('timing_clock'),sort_keys=True).encode())
        fingerprint.update(str(self.config.get('risk',{}).get('body_clearance_margin_m',.05)).encode())
        mpc=self.config.get('mpc',{})
        steps=int(mpc.get('horizon_steps',30));step_s=float(mpc.get('step_s',.1))
        fingerprint.update(str((steps,step_s)).encode())
        shared_approach=scene.diagnostics.get('interplan_borrowing_approach',{})
        shared_binding=(shared_approach.get('departure_hold_binding') if isinstance(shared_approach,dict)
            and shared_approach.get('frame_id')==scene.frame_id and shared_approach.get('time')==scene.time else None)
        fingerprint.update(json.dumps([self.departure_hold,shared_binding],sort_keys=True).encode())
        for identity in sorted(proposal['hazard_actor_ids']):
            actor=next((a for a in scene.actors if a.id==identity),None)
            if actor is not None:
                fingerprint.update(str((identity,actor.position.tolist(),actor.velocity.tolist(),actor.heading)).encode())
            if identity in predictions.trajectories:
                fingerprint.update(np.asarray(predictions.trajectories[identity],dtype=float).tobytes())
        for identity in sorted(predictions.actors):
            fingerprint.update(identity.encode())
            if identity in predictions.trajectories:
                fingerprint.update(np.asarray(predictions.trajectories[identity],dtype=float).tobytes())
        cache_key=fingerprint.hexdigest()
        if cache_key==self._selected_key:
            if self._selected is None and self.last_diagnostics.get('phase')=='approach':
                if (self.last_diagnostics.get('source_only_staging') or self.departure_hold is not None
                        or shared_binding is not None):
                    holding=self._departure_hold_summary(scene)
                    summary=self._staging_approach_summary(scene,predictions,proposal,
                        self.last_diagnostics.get('borrowing_gap_rejection',{}),holding)
                    if summary is not None:return ordinary_approach(summary)
                    # Recompute the original wait/brake result, retaining the
                    # fixed but unusable binding. Never use stale staging.
                else:return ordinary_approach(self.last_diagnostics)
            else:return deepcopy(self._selected)
        scene.diagnostics.pop('interplan_borrowing_approach',None)
        route = np.asarray(proposal['source_route_points'], float)
        s, d, heading = project_polyline(scene.ego.position, route,
            previous_s=proposal['entry_s'], window=120.)
        phase = ('return' if proposal.get('early_return') else
            'shift_out' if s < proposal['out_end_s'] else 'pass' if s < proposal['pass_s'] else 'return')
        already = bool(self.state is not None or proposal.get('already_committed'))
        elapsed=max(0.,float(scene.time)-float(proposal['registration']['source_time']))
        proposal['remaining_duration_s']=max(0.,float(proposal['max_duration_s'])-elapsed)
        proposal['deadline_missed']=bool(already and proposal['remaining_duration_s']<=1e-7)
        self._gap_rejection_kinds=[]
        if already:
            connected=self._active_reference(scene,predictions,proposal)
            if connected is not None:
                proposal=connected;accepted=True;gap=proposal['gap']
            else:
                accepted=False;gap=dict(accepted=False,reason='no_valid_actual_pose_connection_within_frozen_maneuver',
                    reference_gap_rejection=deepcopy(proposal.get('reference_gap_rejection')))
        else:
            accepted, gap = self._gap(scene, predictions, proposal)
            if not accepted:
                connected=self._source_tail_admission(scene,predictions,proposal,gap)
                if connected is not None:
                    proposal=connected;accepted=True;gap=proposal['gap']
        if not accepted and not already:
            alternative=self._alternative_admission(scene,predictions,proposal)
            if alternative is not None:
                proposal=alternative;accepted=True;gap=proposal['gap']
        timing=timing_points=None
        if accepted and not already:
            # The full-return review and the MPC can cover different station
            # ranges. Bind the current MPC chart before selecting a departure
            # path or arming its hold. The solver consumes these same samples.
            clock=proposal['timing_clock'];registration=proposal['registration']
            timing=sample_timing_clock(clock,scene.time,np.arange(steps+1)*step_s,
                registration=registration,config=self.config)
            try:
                timing_points=timing_clock_geometry(clock,registration,scene,self.config,
                    clock['station_anchor_s']+max(timing['upper_s']))['points']
            except TimingCoverageError as error:
                return ordinary_approach(dict(schema='interplan-source-approach-1',
                    frame_id=scene.frame_id,time=float(scene.time),phase='approach',permission='none',
                    available=False,active=False,gap_accepted=False,execution_admitted=False,
                    source_anchor_lane_id=registration['source_anchor_lane_id'],
                    source_lane_ids=list(registration['source_lane_ids']),
                    obstacle_ids=list(proposal['obstacle_ids']),hazard_actor_ids=list(proposal['hazard_actor_ids']),
                    rejection='mpc_timing_coverage_unavailable',timing_failure=str(error),
                    policy='ordinary_source_progress_rules_following_and_current_collision_constraints'))
        distance_approach=(not accepted and not already
                and gap.get('timing_failure')=='distance_not_reached_within_window'
                and self._gap_rejection_kinds
                and all(reason=='distance_not_reached_within_window' for reason in self._gap_rejection_kinds))
        fresh_staging=self._fresh_staging_source(scene,predictions,proposal)
        had_bound_hold=bool(self.departure_hold is not None or shared_binding is not None)
        holding=(self._departure_hold_summary(scene,proposal,
                arm=bool(accepted or fresh_staging),suspended=accepted)
            if not already else self._departure_hold_summary(scene,suspended=True))
        if holding is not None:scene.diagnostics['interplan_borrowing_approach']=holding
        if not accepted:
            summary=self._staging_approach_summary(scene,predictions,proposal,gap,holding)
            if summary is not None:
                self._selected_key,self._selected=cache_key,None
                return ordinary_approach(summary)
        if distance_approach and not (had_bound_hold or holding is not None or self.departure_hold is not None):
            source=self._source(scene)
            body=Polygon(rectangle_corners(scene.ego.position,scene.ego.heading,scene.ego.length,scene.ego.width))
            if source is not None and source[3].intersection(scene.drivable).buffer(.001).covers(body):
                summary=dict(schema='interplan-source-approach-1',frame_id=scene.frame_id,time=float(scene.time),
                    phase='approach',available=False,active=False,gap_accepted=False,execution_admitted=False,
                    permission='none',source_anchor_lane_id=source[1],source_lane_ids=list(source[2]),
                    obstacle_ids=list(proposal['obstacle_ids']),rejection=gap['reason'],
                    timing_failure=gap['timing_failure'],timing_review=deepcopy(gap['timing_review']),
                    policy='ordinary_source_progress_rules_following_and_current_collision_constraints',
                    alternative_admission=deepcopy(proposal.get('alternative_admission')))
                if holding is not None:summary.update(departure_hold=holding['departure_hold'],holding_gate_suspended=False)
                self._selected_key,self._selected=cache_key,None
                return ordinary_approach(summary)
        if not accepted and already:
            escape=self._early_return(scene,predictions,proposal)
            if escape is not None:
                proposal=escape;accepted=True;gap=proposal['gap'];phase='return'
        proposal.update(gap_accepted=bool(accepted), gap=gap, already_committed=already,
            phase=phase if accepted else 'wait', active=bool(accepted or already),
            request_phase='accepted' if accepted or already else 'proposal',
            rejection=None if accepted else gap.get('reason','observed_traffic_blocks_full_return_window'))
        proposal['registration']['phase'] = proposal['phase']
        if not accepted:
            proposal['speed_cap_mps'] = 0.
            proposal['minimum_traversal_speed_mps']=0.
            from .stop_control import jerk_limited_speed_transition
            mpc=self.config.get('mpc',{})
            initial_acceleration=float(scene.diagnostics.get('previous_control',[0.,0.])[0])
            try:
                braking=jerk_limited_speed_transition(float(np.linalg.norm(scene.ego.velocity)),0.,
                    initial_acceleration,float(mpc.get('step_s',.1)),float(mpc.get('jerk_abs_max_mps3',8.)),
                    -float(mpc.get('acceleration_min_mps2',-6.)))
                stop_s=float(s)+braking['distance_upper_m']+scene.ego.length/2+.2
            except ValueError:
                stop_s=float(s)+scene.ego.length/2+.2
            if already:
                # Entry-only holding positions may now be behind the body.
                # Existing borrowers brake from the current path station;
                # all physical actor, rule and map checks remain in the MPC.
                traversal=np.asarray(proposal['traversal_points'],float)
                station=float(project_polyline(scene.ego.position,traversal,heading=scene.ego.heading)[0])
                travel=max(0.,stop_s-float(s))
                proposal['stop_world']=sample_polyline(traversal,min(
                    float(polyline_lengths(traversal)[-1]),station+travel)).tolist()
                proposal['stop_policy']='reachable_braking_on_existing_traversal'
            else:
                proposal['stop_world'] = sample_polyline(route,min(stop_s,proposal['pass_s']-scene.ego.length)).tolist()
                proposal['stop_policy']='source_lane_wait_before_departure'
            proposal['stop_reference'] = 'world_xy_m;project_into_current_public_route_before_use'
        source = self._source(scene)
        if source is not None:
            body = Polygon(rectangle_corners(scene.ego.position, scene.ego.heading, scene.ego.length, scene.ego.width))
            in_source=source[3].buffer(.001).covers(body)
            if already:
                entered=bool((self.state or {}).get('physical_borrow_started')) or not in_source
                proposal['physical_borrow_started']=entered
                if not accepted and in_source and not entered:
                    proposal.update(phase='cancelled_before_borrow',cancelled=True,active=False,
                        gap_accepted=False,already_committed=False,request_phase='proposal')
                    proposal['registration']['phase']='cancelled_before_borrow'
            completion_s=proposal.get('early_return_end_s',proposal['pass_s'])
            back = (s > completion_s-1e-6 and abs(d) <= self.p['completion_lateral_m']
                and abs(float(wrap_angle(scene.ego.heading-heading))) <= self.p['completion_heading_rad']
                and in_source)
            since = self.state.get('complete_since') if self.state is not None else None
            if back:
                since = float(scene.time) if since is None else since
                proposal['complete_since'] = since
                if scene.time-since >= self.p['completion_hold_s']-1e-8:
                    proposal.update(phase='complete', active=False, gap_accepted=False, completed=True)
                    proposal['registration']['phase'] = 'complete'
            else:
                proposal['complete_since'] = None
        self.pending = deepcopy(proposal)
        self.last_diagnostics = deepcopy(proposal)
        selected_path = proposal['traversal_points'] if accepted or (already and not proposal.get('cancelled')) else proposal['source_route_points']
        proposal['world_path'] = deepcopy(selected_path)
        path_key=hashlib.sha256(np.asarray(selected_path,dtype=float).tobytes()).hexdigest()
        if path_key!=self._last_selected_path_key:
            self._revision+=1;self._last_selected_path_key=path_key
        result=BorrowingResult(np.asarray(selected_path, float), proposal, self._revision,timing,timing_points)
        self._selected_key,self._selected=cache_key,deepcopy(result)
        return result

    def commit(self, scene, plan):
        """Bind the selected borrowing intent to this frame and its controls."""
        contract = plan.diagnostics.get('interplan_borrowing')
        admitted=(plan.valid is True
            and isinstance(contract,dict) and contract.get('gap_accepted') is True
            and contract.get('execution_admitted') is True)
        if not admitted or (isinstance(contract,dict) and (contract.get('cancelled') or contract.get('completed'))):
            if self.state is not None:self.state.pop('motion_witness',None)
            if isinstance(contract,dict):contract.pop('motion_witness',None)
        if not contract or contract.get('maneuver_id') != (self.pending or {}).get('maneuver_id'):
            return None
        if contract.get('completed'):
            self.departure_hold=None
            self.state = self.pending = None
            self._prepared_key = self._prepared = None
            self._revision += 1
            return None
        if contract.get('cancelled'):
            registration=deepcopy(contract['registration'])
            self.state=self.pending=None
            self._prepared_key=self._prepared=None
            self._selected_key=self._selected=None
            self._revision+=1
            return registration
        if admitted:
            controls=np.asarray(plan.controls,float)
            if (plan.frame_id!=scene.frame_id or not math.isclose(float(plan.time),float(scene.time),rel_tol=0.,abs_tol=1e-8)
                    or controls.ndim!=2 or controls.shape[1]!=2 or not len(controls) or not np.isfinite(controls).all()):
                raise ValueError('Selected borrowing motion must bind finite controls to the current source frame')
            contract['motion_witness']=dict(schema='interplan-selected-motion-1',source_frame_id=scene.frame_id,
                source_time=float(scene.time),step_s=float(self.config.get('mpc',{}).get('step_s',.1)),
                controls=controls.tolist())
            self.state = deepcopy(contract)
            self.state['committed'] = True
        elif self.state is not None:
            # Preserve an existing physical permission for braking/return; a
            # newly rejected gap never starts a fresh borrowing maneuver.
            self.state.update(phase=contract.get('phase','wait'), complete_since=contract.get('complete_since'))
        return deepcopy(self.state.get('registration')) if self.state is not None else None
