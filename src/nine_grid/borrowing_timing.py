"""Reachable traversal-time bounds shared by borrowing admission and MPC.

These curves describe an admitted progress schedule, not road or collision
safety. Both consumers must use the same current state, limits and time grid.
Distances use conservative endpoint-speed bounds for every constant-control
segment, independently of the number of integration substeps.
"""
from __future__ import annotations

import math
import copy
import hashlib
import json
from functools import lru_cache
from numbers import Real

import numpy as np

from .stop_control import brake_acceleration_limit


VERSION = 'interplan-reachable-traversal-envelope-1'
CLOCK_SCHEMA = 'interplan-frozen-traversal-timing-1'


class TimingCoverageError(ValueError):
    """The unchanged native source route cannot support the queried tail."""


class TimingActuatorError(ValueError):
    """A candidate's observed actuator state has no reachable timing profile."""


def _number(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('Traversal '+name+' must be a finite number')
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0.) or (nonnegative and value < 0.):
        raise ValueError('Traversal '+name+' is outside its finite bounds')
    return value


def _profile(speed, initial_acceleration, target, dt, max_acceleration,
             max_braking, max_jerk, steps, *, slow, progress_acceleration, progress_jerk):
    velocities, accelerations = [float(speed)], []
    previous = float(initial_acceleration)
    recovery = False
    for index in range(steps):
        # Fastest physical deceleration bounds the slow schedule from above
        # the floor. Below it, the slow schedule deliberately uses the declared
        # progress acceleration/jerk; it never invents an instantaneous v jump.
        increasing = speed < target-1e-10
        jerk = min(max_jerk, progress_jerk) if slow and increasing else max_jerk
        limit = min(max_acceleration, progress_acceleration) if slow and increasing else max_acceleration
        if increasing and previous > limit:
            # Release an inherited positive acceleration above the slow bound
            # fast enough to keep the cap recovery envelope nested.
            jerk = max_jerk
            recovery = True

        def interval(bound):
            physical_release = brake_acceleration_limit(speed, dt, max_jerk)
            return (max(-max_braking, previous-bound*dt, -physical_release),
                    min(max_acceleration, previous+bound*dt))

        low, high = interval(jerk)
        if low > high+1e-10 and jerk < max_jerk:
            jerk = max_jerk
            low, high = interval(jerk)
            recovery = True
        if low > high+1e-10:
            return dict(feasible=False, reason='no_jerk_control_nonnegative_speed_intersection',
                        failed_step=index+1)
        if speed > target+1e-10:
            # S-shaped braking includes the release to zero acceleration. A
            # strong inherited brake may unavoidably undershoot the target.
            release = brake_acceleration_limit(speed-target, dt, max_jerk)
            desired = -min(max_braking, release)
        elif speed < target-1e-10:
            # The same discrete release formula applies to positive a: there
            # must be enough velocity headroom to release it at the target.
            release = brake_acceleration_limit(target-speed, dt, jerk)
            desired = min(limit, release)
        else:
            desired = 0.
        acceleration = min(high, max(low, desired))
        if abs(acceleration) < 1e-10:
            acceleration = 0.
        following = speed+acceleration*dt
        if following < -1e-9 or not math.isfinite(following):
            return dict(feasible=False, reason='nonnegative_speed_not_reachable', failed_step=index+1)
        following = max(0., following)
        if ((speed <= target and following > target+1e-8)
                or (speed >= target and following < target-1e-8)):
            recovery = True
        accelerations.append(float(acceleration))
        velocities.append(float(following))
        speed, previous = following, acceleration
    return dict(feasible=True, velocities=velocities, accelerations=accelerations, recovery=recovery)


def maneuver_timing(speed, initial_acceleration, speed_cap, minimum_speed, dt,
                    max_acceleration, max_braking, max_jerk, *, steps,
                    progress_acceleration=1.5, progress_jerk=3.5, progress_tolerance_m=.25):
    """Return one reachable slow/fast envelope on the caller's discrete grid.

    ``lower_v/upper_v`` and ``lower_s/upper_s`` contain the initial observation
    and ``steps`` future samples. Distances are relative to the current station
    on the SAME traversal path. The source distance bounds are exactly zero;
    subsequent lower/upper distance bounds subtract/add the declared tolerance.
    Acceleration arrays have ``steps`` samples and include no invented past a.

    A speed initially above the cap recovers through a physical S-curve; an
    unavoidable initial acceleration overshoot is explicit in the envelope.
    An impossible observed actuator state returns ``feasible=False`` and empty
    curves, so the caller can choose its existing minimum-risk braking policy.
    Invalid static configuration raises ValueError rather than fabricating it.
    """
    speed_cap = _number(speed_cap, 'speed_cap', nonnegative=True)
    minimum_speed = _number(minimum_speed, 'minimum_speed', nonnegative=True)
    dt = _number(dt, 'dt', positive=True)
    max_acceleration = _number(max_acceleration, 'max_acceleration', positive=True)
    max_braking = _number(max_braking, 'max_braking', positive=True)
    max_jerk = _number(max_jerk, 'max_jerk', positive=True)
    progress_acceleration = _number(progress_acceleration, 'progress_acceleration', positive=True)
    progress_jerk = _number(progress_jerk, 'progress_jerk', positive=True)
    progress_tolerance_m = _number(progress_tolerance_m, 'progress_tolerance_m', nonnegative=True)
    if type(steps) is not int or steps < 1:
        raise ValueError('Traversal steps must be a positive integer')
    if minimum_speed > speed_cap:
        raise ValueError('Traversal minimum_speed cannot exceed speed_cap')
    configuration = dict(speed_cap=speed_cap, minimum_speed=minimum_speed, dt=dt, steps=steps,
        max_acceleration=max_acceleration, max_braking=max_braking, max_jerk=max_jerk,
        progress_acceleration=progress_acceleration, progress_jerk=progress_jerk,
        progress_tolerance_m=progress_tolerance_m,
        integration='lower:sum(min_endpoint_v)*dt;upper:sum(max_endpoint_v)*dt',
        progress_frame='relative_station_on_current_traversal;source_zero')
    base = dict(version=VERSION, configuration=configuration, feasible=False, reason=None,
                lower_s=[], upper_s=[], lower_v=[], upper_v=[], lower_a=[], upper_a=[],
                safety_certificate=False)
    try:
        speed = _number(speed, 'initial_speed', nonnegative=True)
        initial_acceleration = _number(initial_acceleration, 'initial_acceleration')
    except ValueError:
        base['reason'] = 'invalid_observed_initial_state'
        return base
    base.update(initial_speed=speed, initial_acceleration=initial_acceleration)
    profiles = []
    for target, slow in ((minimum_speed, True), (speed_cap, False)):
        value = _profile(speed, initial_acceleration, target, dt, max_acceleration,
            max_braking, max_jerk, steps, slow=slow,
            progress_acceleration=progress_acceleration, progress_jerk=progress_jerk)
        if not value['feasible']:
            base.update(reason=value['reason'], failed_step=value.get('failed_step'),
                        failed_bound='lower' if slow else 'upper')
            return base
        profiles.append(value)
    lower, upper = profiles
    if any(low > high+1e-8 for low, high in zip(lower['velocities'], upper['velocities'])):
        base['reason'] = 'reachable_timing_envelopes_cross'
        return base
    lower_s, upper_s = [0.], [0.]
    lower_distance = upper_distance = 0.
    for index in range(steps):
        lower_distance += min(lower['velocities'][index:index+2])*dt
        upper_distance += max(upper['velocities'][index:index+2])*dt
        lower_s.append(max(0., lower_distance-progress_tolerance_m))
        upper_s.append(upper_distance+progress_tolerance_m)
    base.update(feasible=True, reason=None, lower_s=lower_s, upper_s=upper_s,
        lower_v=lower['velocities'], upper_v=upper['velocities'],
        lower_a=lower['accelerations'], upper_a=upper['accelerations'],
        lower_recovery=lower['recovery'], upper_recovery=upper['recovery'],
        source_speed_above_cap=bool(speed>speed_cap+1e-8))
    return base


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def _controller_band(nominal, execution, steps, idm):
    """Include longitudinal tracking transients in the traffic review.

    The jerk ramps bound *reference* speeds. interPlan's two-stage tracker
    reacts to a fitted preview velocity and filters acceleration. During a
    transition the two reference ramps can even coincide. Review the union
    with the tracker responses to the low/high speeds in the preview window,
    including zero preview (lag). This is a scheduling model, not an extra
    speed allowance or a substitute for scoring the actual SDK rollout.
    """
    cfg = nominal['configuration']
    dt = cfg['dt']
    tracker = execution['tracker']
    horizon = tracker['tracking_horizon']
    span = horizon * tracker['discretization_time']
    q, r = tracker['q_longitudinal'][0], tracker['r_longitudinal'][0]
    gain = span*q/(span*span*q+r)
    fraction = dt/(dt+execution['motion_model']['accel_time_constant'])
    cfg.update(steps=steps, response_model='two_stage_longitudinal_preview')
    for name, extreme, sign in (('lower', min, -1.), ('upper', max, 1.)):
        reference = nominal[name+'_v']
        speed, acceleration = reference[0], nominal['initial_acceleration']
        # Above the registered cap, free-road IDM approaches the cap
        # asymptotically. The fastest jerk-limited brake is not an upper
        # envelope of that reference. Only model inherited overspeed here.
        if name == 'upper' and idm and speed > cfg['speed_cap']:
            a, exponent = idm
            reference = reference.copy()
            for k in range(len(reference)-1):
                v = reference[k]
                if v <= cfg['speed_cap']:
                    break
                free = a*(1.-(v/cfg['speed_cap'])**exponent)
                reference[k+1] = max(reference[k+1], v+dt*free)
        speeds, distances, accelerations = [speed], [0.], []
        distance = 0.
        for k in range(steps):
            target = extreme(reference[k:k+horizon+1])
            stopping = max(speed, target) <= tracker['stopping_velocity']
            command = (tracker['stopping_proportional_gain'] if stopping else gain)*(target-speed)
            acceleration += fraction*(command-acceleration)
            speed = max(0., speed+dt*acceleration)
            bound = extreme(reference[k+1], speed)
            distance += dt*extreme(speeds[-1], bound)
            distances.append(max(0., distance+sign*cfg['progress_tolerance_m']))
            accelerations.append((bound-speeds[-1])/dt)
            speeds.append(bound)
        nominal[name+'_s'] = distances
        nominal[name+'_v'] = speeds
        nominal[name+'_a'] = accelerations
    return nominal


@lru_cache(maxsize=128)
def _clock_profile(encoded):
    values=json.loads(encoded)
    execution = values.get('execution_profile')
    steps = values['steps']
    # The extra lookahead keeps every prefix invariant when querying a tail.
    preview = execution['tracker']['tracking_horizon'] if execution else 0
    profile = maneuver_timing(values['initial_speed'],values['initial_acceleration'],
        values['speed_cap'],values['minimum_speed'],values['dt'],values['max_acceleration'],
        values['max_braking'],values['max_jerk'],steps=steps+preview,
        progress_acceleration=values['progress_acceleration'],progress_jerk=values['progress_jerk'],
        progress_tolerance_m=values['progress_tolerance_m'])
    if execution and profile['feasible']:
        return _controller_band(profile, execution, steps, values.get('idm_response'))
    return profile


def _bound_execution_profile(raw, expected_hash, dt):
    from .interplan_execution import validate_execution_profile
    profile = validate_execution_profile(raw)
    digest = hashlib.sha256(json.dumps(raw,sort_keys=True,allow_nan=False).encode('utf8')).hexdigest()
    if digest != expected_hash or abs(profile['control_step_s']-dt)>1e-8:
        raise ValueError('Traversal controller profile or control interval changed')
    return raw


def _base_idm(config):
    pdm = config.get('pdm')
    if not pdm:
        return None
    return [_number(pdm['dynamics_profiles']['D1'][0], 'IDM acceleration', positive=True),
            _number(pdm['idm_exponent'], 'IDM exponent', positive=True)]


def _make_timing_clock_bound(scene,registration,traversal_points,config,*,speed_cap,minimum_speed,
                      progress_acceleration=1.5,progress_jerk=3.5):
    """Bind the unchanged full maneuver curve to its first selected source.

    The SDK must independently recreate this object at first registration.
    Subsequent frames validate and sample it; they never call this constructor
    to replace an existing maneuver's time or station origin.
    """
    from .geometry import project_polyline
    if (not isinstance(registration,dict) or registration.get('source_frame_id')!=scene.frame_id
            or registration.get('source_time')!=scene.time):
        raise ValueError('Frozen traversal clock must start at the registration source')
    points=np.asarray(traversal_points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('Frozen traversal clock needs finite original world path points')
    mpc=config.get('mpc',{});dt=_number(mpc.get('step_s',.1),'clock dt',positive=True)
    duration=_number(registration.get('max_duration_s'),'clock duration',positive=True)
    values=dict(initial_speed=float(np.linalg.norm(scene.ego.velocity)),
        initial_acceleration=_number(scene.diagnostics.get('previous_control',[None])[0],'clock actual acceleration'),
        speed_cap=_number(speed_cap,'clock speed cap',positive=True),
        minimum_speed=_number(minimum_speed,'clock minimum speed',nonnegative=True),
        dt=dt,steps=int(math.ceil(duration/dt)),max_acceleration=_number(mpc.get('acceleration_max_mps2',3.),'clock acceleration',positive=True),
        max_braking=-_number(mpc.get('acceleration_min_mps2',-6.),'clock braking'),
        max_jerk=_number(mpc.get('jerk_abs_max_mps3',8.),'clock jerk',positive=True),
        progress_acceleration=_number(progress_acceleration,'clock progress acceleration',positive=True),
        progress_jerk=_number(progress_jerk,'clock progress jerk',positive=True),progress_tolerance_m=.25)
    if duration>float(config.get('interplan',{}).get('temporary_oncoming_borrowing',{}).get('maximum_duration_s',18.)) or values['steps']>10000:
        raise ValueError('Frozen clock duration exceeds the configured maneuver window')
    execution_hash=scene.diagnostics.get('interplan_execution_model',{}).get('profile_sha256')
    execution=scene.diagnostics.get('interplan_execution_model',{})
    if (config.get('planner',{}).get('backend') in ('pdm','pdm_mpc')
            and execution_hash is not None and 'profile' in execution):
        values['execution_profile']=copy.deepcopy(
            _bound_execution_profile(execution['profile'],execution_hash,dt))
        values['idm_response']=_base_idm(config)
    if config.get('interplan',{}).get('require_execution_model') is True and not (
            isinstance(execution_hash,str) and len(execution_hash)==64 and all(c in '0123456789abcdef' for c in execution_hash.lower())):
        raise ValueError('Formal frozen traversal clock requires the bound official execution profile hash')
    encoded=json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False)
    profile=_clock_profile(encoded)
    if not profile['feasible']:raise TimingActuatorError('Initial traversal clock is not actuator reachable: '+str(profile['reason']))
    position=np.asarray(scene.ego.position,float)
    header=dict(schema=CLOCK_SCHEMA,curve_version=VERSION,maneuver_id=registration.get('maneuver_id'),
        source_frame_id=scene.frame_id,source_time=float(scene.time),source_position=position.tolist(),
        source_heading=float(scene.ego.heading),path_points=points.tolist(),
        path_sha256=hashlib.sha256(points.astype('<f8').tobytes()).hexdigest(),
        station_anchor_s=float(project_polyline(position,points,heading=scene.ego.heading)[0]),
        max_duration_s=duration,parameters=values,parameters_sha256=_digest(values),curve_sha256=_digest(profile),
        execution_profile_sha256=execution_hash)
    bound=validate_timing_clock(header,registration=registration,config=config)
    return header,bound


def make_timing_clock(scene,registration,traversal_points,config,*,speed_cap,minimum_speed,
                      progress_acceleration=1.5,progress_jerk=3.5):
    """Strict public constructor; the serializable header remains unchanged."""
    return _make_timing_clock_bound(scene,registration,traversal_points,config,
        speed_cap=speed_cap,minimum_speed=minimum_speed,
        progress_acceleration=progress_acceleration,progress_jerk=progress_jerk)[0]


def validate_timing_clock(clock,registration=None,config=None):
    """Return private copies of the bound curve/path or reject tampering."""
    from .geometry import project_polyline
    required={'schema','curve_version','maneuver_id','source_frame_id','source_time','source_position','source_heading',
        'path_points','path_sha256','station_anchor_s','max_duration_s','parameters','parameters_sha256','curve_sha256',
        'execution_profile_sha256'}
    if not isinstance(clock,dict) or set(clock)!=required or clock.get('schema')!=CLOCK_SCHEMA or clock.get('curve_version')!=VERSION:
        raise ValueError('Missing or unsupported frozen traversal clock')
    if not all(isinstance(clock.get(key),str) and clock[key] for key in ('maneuver_id','source_frame_id')):
        raise ValueError('Frozen traversal clock source identity is missing')
    _number(clock['source_time'],'clock source time');duration=_number(clock['max_duration_s'],'clock duration',positive=True)
    points=np.asarray(clock['path_points'],float);position=np.asarray(clock['source_position'],float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all()
            or position.shape!=(2,) or not np.isfinite(position).all()):
        raise ValueError('Invalid immutable traversal clock geometry')
    if hashlib.sha256(points.astype('<f8').tobytes()).hexdigest()!=clock['path_sha256']:
        raise ValueError('Frozen traversal clock path changed')
    heading=_number(clock['source_heading'],'clock source heading')
    anchor=_number(clock['station_anchor_s'],'clock station anchor',nonnegative=True)
    if abs(float(project_polyline(position,points,heading=heading)[0])-anchor)>1e-8:
        raise ValueError('Frozen traversal clock station origin changed')
    values=clock['parameters']
    names={'initial_speed','initial_acceleration','speed_cap','minimum_speed','dt','steps','max_acceleration',
        'max_braking','max_jerk','progress_acceleration','progress_jerk','progress_tolerance_m'}
    if (not isinstance(values,dict) or set(values) not in (names,names|{'execution_profile','idm_response'})
            or values.get('progress_tolerance_m')!=.25):
        raise ValueError('Frozen traversal clock parameters changed')
    if type(values['steps']) is not int or values['steps']<1:raise ValueError('Invalid frozen clock sample count')
    for name in names-{'steps'}:_number(values[name],'clock '+name)
    for name in ('dt','max_acceleration','max_braking','max_jerk','progress_acceleration','progress_jerk'):
        _number(values[name],'clock '+name,positive=True)
    if values['steps']>10000:raise ValueError('Frozen clock sample count exceeds bounded maneuver storage')
    _number(values['initial_speed'],'clock initial speed',nonnegative=True)
    _number(values['speed_cap'],'clock speed cap',positive=True)
    _number(values['minimum_speed'],'clock minimum speed',nonnegative=True)
    if values['minimum_speed']>values['speed_cap']:raise ValueError('Frozen clock floor exceeds cap')
    if values['steps']!=int(math.ceil(duration/values['dt'])) or _digest(values)!=clock['parameters_sha256']:
        raise ValueError('Frozen traversal clock parameter digest changed')
    if 'execution_profile' in values:
        _bound_execution_profile(values['execution_profile'],clock['execution_profile_sha256'],values['dt'])
        idm=values['idm_response']
        if idm is not None:
            if not isinstance(idm,list) or len(idm)!=2:
                raise ValueError('Invalid frozen IDM response')
            for value in idm:_number(value,'IDM response',positive=True)
        if config is not None and idm!=_base_idm(config):
            raise ValueError('Frozen traversal IDM response changed')
    profile=_clock_profile(json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False))
    if not profile['feasible'] or _digest(profile)!=clock['curve_sha256']:
        raise ValueError('Frozen traversal curve changed')
    if registration is not None:
        for key in ('maneuver_id','source_frame_id','source_time','max_duration_s'):
            if registration.get(key)!=clock[key]:raise ValueError('Frozen traversal clock registration mismatch: '+key)
    if config is not None:
        mpc=config.get('mpc',{})
        expected=dict(dt=float(mpc.get('step_s',.1)),max_acceleration=float(mpc.get('acceleration_max_mps2',3.)),
            max_braking=-float(mpc.get('acceleration_min_mps2',-6.)),max_jerk=float(mpc.get('jerk_abs_max_mps3',8.)))
        if any(values[name]!=value for name,value in expected.items()):
            raise ValueError('Frozen traversal clock execution limits changed')
        policy=config.get('interplan',{}).get('temporary_oncoming_borrowing',{})
        maximum=float(policy.get('maximum_speed_mps',5.));fraction=float(policy.get('traversal_speed_fraction',.8))
        if (values['speed_cap']>maximum or abs(values['minimum_speed']-fraction*values['speed_cap'])>1e-10
                or values['progress_acceleration']!=float(policy.get('progress_acceleration',1.5))
                or values['progress_jerk']!=float(policy.get('progress_jerk',3.5))
                or duration>float(policy.get('maximum_duration_s',18.))):
            raise ValueError('Frozen traversal clock differs from configured maneuver policy')
        execution_hash=clock['execution_profile_sha256']
        if config.get('interplan',{}).get('require_execution_model') is True and not (
                isinstance(execution_hash,str) and len(execution_hash)==64 and all(c in '0123456789abcdef' for c in execution_hash.lower())):
            raise ValueError('Formal frozen clock has no verified execution profile hash')
    return dict(clock=copy.deepcopy(clock),profile=copy.deepcopy(profile),points=points.copy(),station_anchor_s=anchor)


class _CandidateClockView:
    """One fresh candidate's owned inputs; never a registration or cache.

    No mutable clock/profile/registration/config reference is exposed. The
    original path uses immutable bytes as its storage, including for callers.
    Current scene membership/geometry is recomputed by each method.
    """
    __slots__=('_clock','_profile','_registration','_config','_points','_identity','_profile_identity','_source')

    def __init__(self,clock,bound,registration,config,scene):
        self._clock=copy.deepcopy(bound['clock']);self._profile=copy.deepcopy(bound['profile'])
        self._registration=copy.deepcopy(registration);self._config=copy.deepcopy(config)
        points=np.asarray(bound['points'],dtype=float)
        self._points=np.frombuffer(points.tobytes(),dtype=points.dtype).reshape(points.shape)
        self._identity=tuple(_digest(value) for value in (self._clock,self._registration,self._config))
        self._profile_identity=_digest(self._profile)
        self._source=(scene.frame_id,float(scene.time))
        self.assert_inputs(scene,clock,registration,config)

    def _current_source(self,scene):
        if (isinstance(scene.time,(bool,np.bool_)) or (scene.frame_id,scene.time)!=self._source):
            raise ValueError('Private candidate clock view belongs to another source')

    def assert_inputs(self,scene,clock,registration,config):
        self._current_source(scene)
        if (tuple(_digest(value) for value in (self._clock,self._registration,self._config))!=self._identity
                or _digest(self._profile)!=self._profile_identity):
            raise ValueError('Private candidate clock owned data changed during its review')
        if tuple(_digest(value) for value in (clock,registration,config))!=self._identity:
            raise ValueError('Private candidate clock inputs changed during its review')

    @property
    def original_points(self):return self._points

    def sample(self,scene_time,offsets_s):
        return _sample_timing_clock(self._clock,self._profile,scene_time,offsets_s)

    def source_status(self,scene):
        self._current_source(scene)
        return _timing_source_status(self._clock,self._profile,self._points,scene,self._config)

    def completion(self,target_station_s):
        return _timing_clock_completion(self._clock,self._profile,target_station_s)

    def geometry(self,scene,target_station_s):
        self._current_source(scene)
        return _timing_clock_geometry(self._clock,self._points,self._registration,scene,target_station_s)


def _make_candidate_clock_view(scene,registration,traversal_points,config,*,speed_cap,minimum_speed,
                               progress_acceleration=1.5,progress_jerk=3.5):
    """Strictly construct one fresh header and a separate private review view."""
    header,bound=_make_timing_clock_bound(scene,registration,traversal_points,config,
        speed_cap=speed_cap,minimum_speed=minimum_speed,
        progress_acceleration=progress_acceleration,progress_jerk=progress_jerk)
    return header,_CandidateClockView(header,bound,registration,config,scene)


def sample_timing_clock(clock,scene_time,offsets_s,*,registration=None,config=None):
    """Query the original curve at real age; mark source-only deadline tail.

    A query after the opposite-lane deadline is not another permission. Its
    continuation is usable only after the caller verifies complete source-lane
    return and the existing confirmation hold, including all future bodies.
    """
    bound=validate_timing_clock(clock,registration,config)
    return _sample_timing_clock(clock,bound['profile'],scene_time,offsets_s)


def _sample_timing_clock(clock,profile,scene_time,offsets_s):
    values=clock['parameters']
    now=_number(scene_time,'clock current time');age=now-clock['source_time'];offsets=np.asarray(offsets_s,float)
    if offsets.ndim!=1 or not len(offsets) or not np.isfinite(offsets).all() or np.any(offsets<0.):
        raise ValueError('Frozen clock offsets must be finite nonnegative samples')
    absolute=age+offsets
    if not math.isfinite(age) or not np.isfinite(absolute).all() or age<0.:
        raise ValueError('Frozen clock cannot be queried outside finite causal source time')
    needed=max(values['steps'],int(math.ceil(float(np.max(absolute))/values['dt'])))
    if needed>10000:raise ValueError('Frozen clock source-tail query exceeds bounded storage')
    extended=profile
    if needed>values['steps']:
        params=dict(values,steps=needed)
        extended=_clock_profile(json.dumps(params,sort_keys=True,separators=(',',':'),allow_nan=False))
        if not extended['feasible']:raise ValueError('Frozen clock source-tail continuation is not reachable')
    grid=np.arange(len(extended['lower_v']))*values['dt']
    result={key:np.interp(absolute,grid,extended[key]).tolist() for key in ('lower_v','upper_v')}
    for side,extreme in (('lower',np.minimum),('upper',np.maximum)):
        velocity=np.asarray(extended[side+'_v']);rate=extreme(velocity[:-1],velocity[1:])
        raw=np.r_[0.,np.cumsum(rate*values['dt'])]
        distance=np.interp(absolute,grid,raw)
        sampled=np.maximum(0.,distance-values['progress_tolerance_m']) if side=='lower' else distance+values['progress_tolerance_m']
        sampled[absolute==0.]=0.
        indices=np.clip(np.rint(absolute/values['dt']).astype(int),0,len(grid)-1)
        exact=absolute==grid[indices]
        sampled[exact]=np.asarray(extended[side+'_s'])[indices[exact]]
        result[side+'_s']=sampled.tolist()
    indices=np.minimum(np.floor(absolute[:-1]/values['dt']).astype(int),len(extended['lower_a'])-1)
    for key in ('lower_a','upper_a'):result[key]=np.asarray(extended[key])[indices].tolist()
    result.update(version=VERSION,feasible=True,reason=None,configuration=dict(profile['configuration'],steps=max(0,len(offsets)-1)),
        initial_speed=values['initial_speed'],initial_acceleration=values['initial_acceleration'],
        frozen_clock_schema=CLOCK_SCHEMA,clock_source_frame_id=clock['source_frame_id'],clock_source_time=clock['source_time'],
        clock_parameters_sha256=clock['parameters_sha256'],clock_curve_sha256=clock['curve_sha256'],
        station_anchor_s=clock['station_anchor_s'],elapsed_s=age,remaining_s=clock['max_duration_s']-age,
        sample_times_s=offsets.tolist(),absolute_times_s=absolute.tolist(),
        post_deadline_mask=(absolute>clock['max_duration_s']).tolist(),
        source_tail_requires_verified_return=bool(np.any(absolute>clock['max_duration_s'])),safety_certificate=False)
    return result


def timing_source_status(clock,scene,config,registration=None):
    """Check the actual current point against the ORIGINAL time/station band."""
    bound=validate_timing_clock(clock,registration,config)
    return _timing_source_status(clock,bound['profile'],bound['points'],scene,config)


def _timing_source_status(clock,profile,points,scene,config):
    from .geometry import project_polyline
    if scene.frame_id.rsplit(':',1)[0]!=clock['source_frame_id'].rsplit(':',1)[0]:
        raise ValueError('Frozen traversal clock belongs to another episode')
    age=float(scene.time)-clock['source_time']
    if age<0. or age>clock['max_duration_s']:
        return dict(valid=False,reason='frozen_traversal_time_outside_registered_window',elapsed_s=age)
    actual_hash=scene.diagnostics.get('interplan_execution_model',{}).get('profile_sha256')
    if clock['execution_profile_sha256'] is not None and actual_hash!=clock['execution_profile_sha256']:
        raise ValueError('Frozen traversal clock official execution profile changed')
    sample=_sample_timing_clock(clock,profile,scene.time,[0.])
    station=float(project_polyline(scene.ego.position,points,heading=scene.ego.heading)[0])
    speed=float(np.linalg.norm(scene.ego.velocity));origin=clock['station_anchor_s']
    margins=dict(speed_lower=speed-sample['lower_v'][0],speed_upper=sample['upper_v'][0]-speed,
        progress_lower=station-origin-sample['lower_s'][0],progress_upper=origin+sample['upper_s'][0]-station)
    mpc=config.get('mpc',{});vtol=float(mpc.get('speed_numerical_tolerance_mps',.0001));stol=float(mpc.get('body_constraint_tolerance_m',.001))
    valid=all(value>=-(vtol if key.startswith('speed') else stol) for key,value in margins.items())
    return dict(valid=valid,reason=None if valid else 'actual_state_outside_frozen_traversal_band',
        elapsed_s=age,remaining_s=clock['max_duration_s']-age,current_station_s=station,
        station_anchor_s=origin,margins=margins)


def timing_clock_completion(clock,target_station_s,*,registration=None,config=None):
    """Original slow-bound arrival age, including only a final partial cell.

    An already accepted complete source-grid interval retains its original
    arrival time. No caller-dependent re-anchor, reserve or deadline is added.
    """
    bound=validate_timing_clock(clock,registration,config)
    return _timing_clock_completion(clock,bound['profile'],target_station_s)


def _timing_clock_completion(clock,profile,target_station_s):
    values=clock['parameters']
    required=max(0.,_number(target_station_s,'clock target station')-clock['station_anchor_s'])
    lower=np.asarray(profile['lower_s']);grid=np.arange(len(lower))*values['dt'];duration=clock['max_duration_s']
    reached=np.flatnonzero(lower>=required)
    if len(reached) and grid[int(reached[0])]<=duration:
        return dict(feasible=True,absolute_elapsed_s=float(grid[int(reached[0])]),required_distance_m=required,
            source_grid_arrival=True,remaining_to_deadline_s=float(duration-grid[int(reached[0])]))
    velocity=np.asarray(profile['lower_v']);rates=np.minimum(velocity[:-1],velocity[1:])
    raw=np.r_[0.,np.cumsum(rates*values['dt'])]
    index=min(int(np.floor(duration/values['dt'])),len(rates)-1);partial=duration-grid[index]
    available=max(0.,float(raw[index]+partial*rates[index]-values['progress_tolerance_m']))
    if required>available or rates[index]<=0.:
        return dict(feasible=False,absolute_elapsed_s=None,required_distance_m=required,
            lower_distance_at_deadline_m=available,reason='distance_not_reached_within_frozen_window')
    completion=float(grid[index]+(required+values['progress_tolerance_m']-raw[index])/rates[index])
    return dict(feasible=True,absolute_elapsed_s=min(completion,duration),required_distance_m=required,
        source_grid_arrival=False,remaining_to_deadline_s=max(0.,duration-completion))


def timing_clock_path(clock,registration,required_station_s,config=None):
    """Immutable original chart plus ONLY its registered native source tail.

    The stored path/hash/origin is unchanged. Appended geometry is needed only
    after the original path ends, where no opposing-lane continuation is added.
    """
    bound=validate_timing_clock(clock,registration,config)
    return _source_path_extension(bound['points'],registration['source_route_points'],required_station_s)


def _source_path_extension(points,source_route_points,required_station_s):
    from .geometry import project_polyline,polyline_lengths,sample_polyline
    points=np.asarray(points,float);length=float(polyline_lengths(points)[-1])
    required=_number(required_station_s,'required clock station')
    if required<=length:return points
    route=np.asarray(source_route_points,float)
    if route.ndim!=2 or route.shape[1]!=2 or len(route)<2 or not np.isfinite(route).all():
        raise ValueError('Registered native source route is malformed')
    arc=polyline_lengths(route);heading=math.atan2(*(points[-1]-points[-2])[::-1])
    station=float(project_polyline(points[-1],route,heading=heading)[0]);foot=sample_polyline(route,station)
    scale=max(1.,float(np.max(np.abs(points[-1]))));epsilon=16.*float(np.spacing(scale))
    if float(np.linalg.norm(points[-1]-foot))>epsilon:
        raise TimingCoverageError('Original traversal does not end on its registered source route')
    following=route[arc>station]
    if not len(following):raise TimingCoverageError('Registered source tail has no further coverage')
    extended=np.vstack((points,following))
    lengths=polyline_lengths(extended)
    if float(lengths[-1])<required:
        raise TimingCoverageError('Registered source tail does not cover the full frozen station band')
    # Keep the real native bracketing vertex, not unrelated remote route tails.
    finish=int(np.searchsorted(lengths,required,side='left'))
    return extended[:finish+1]


def timing_clock_geometry(clock,registration,scene,config,target_station_s):
    """One shared chart extension from already registered native source data.

    This returns geometry, NOT a vehicle-clearance certificate. Both callers
    retain their full-body native-road and source-return/heading checks.
    """
    bound=validate_timing_clock(clock,registration,config)
    return _timing_clock_geometry(clock,bound['points'],registration,scene,target_station_s)


def _timing_clock_geometry(clock,original,registration,scene,target_station_s):
    from shapely.geometry import Polygon,Point
    from shapely.ops import unary_union
    from .geometry import covers_at_coordinate_precision,polyline_lengths
    points=_source_path_extension(original,registration['source_route_points'],target_station_s)
    ids=set(registration['source_lane_ids'])
    source=unary_union([Polygon(lane.polygon) for lane in scene.lanes if lane.id in ids]).intersection(scene.drivable)
    if source.is_empty:raise TimingCoverageError('Registered source native faces are unavailable')
    extended=len(points)>len(original)
    if extended and not all(covers_at_coordinate_precision(source,Point(point)) for point in points[len(original)-1:]):
        raise TimingCoverageError('Clock geometry extension leaves registered native source faces')
    return dict(points=points,source_geometry=source,source_tail_start_s=float(polyline_lengths(original)[-1]),
        source_only_extension=extended,immutable_clock_path_sha256=clock['path_sha256'])


def bounded_return_geometry(value,clock,registration,scene,config,target_station_s):
    """Verified source-only geometry beyond an explicit, unchanged abort path."""
    from shapely.geometry import Polygon,Point
    from shapely.ops import unary_union
    from .geometry import covers_at_coordinate_precision,polyline_lengths
    sample_bounded_return_timing(value,clock,scene,config,[0.])
    original=np.asarray(value['path_points'],float)
    points=_source_path_extension(original,registration['source_route_points'],target_station_s)
    source=unary_union([Polygon(lane.polygon) for lane in scene.lanes
        if lane.id in set(registration['source_lane_ids'])]).intersection(scene.drivable)
    if source.is_empty:raise TimingCoverageError('Registered bounded-return source faces are unavailable')
    extended=len(points)>len(original)
    if extended and not all(covers_at_coordinate_precision(source,Point(point)) for point in points[len(original)-1:]):
        raise TimingCoverageError('Bounded-return continuation leaves registered native source faces')
    return dict(points=points,source_geometry=source,source_tail_start_s=float(polyline_lengths(original)[-1]),
        source_only_extension=extended,immutable_clock_path_sha256=clock['path_sha256'])


def sample_bounded_return_timing(value,clock,scene,config,offsets_s):
    """A local abort policy inside the OLD absolute deadline, not a new clock."""
    from .geometry import project_polyline
    validate_timing_clock(clock,config=config)
    if (not isinstance(value,dict) or value.get('schema')!='interplan-bounded-return-timing-1'
            or value.get('source_frame_id')!=scene.frame_id or value.get('source_time')!=scene.time):
        raise ValueError('Bounded return timing is not bound to the actual current source')
    deadline=clock['source_time']+clock['max_duration_s'];remaining=deadline-scene.time
    if value.get('deadline')!=deadline or value.get('remaining_s')!=remaining or remaining<=0.:
        raise ValueError('Bounded return cannot renew or outlive the original deadline')
    points=np.asarray(value.get('path_points'),float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all()
            or hashlib.sha256(points.astype('<f8').tobytes()).hexdigest()!=value.get('path_sha256')):
        raise ValueError('Bounded return path binding changed')
    anchor=float(project_polyline(scene.ego.position,points,heading=scene.ego.heading)[0])
    if abs(anchor-_number(value.get('station_anchor_s'),'return anchor'))>1e-8:
        raise ValueError('Bounded return source anchor changed')
    supplied=value.get('profile')
    if not isinstance(supplied,dict) or not supplied.get('feasible'):raise ValueError('Bounded return profile is unavailable')
    params=supplied['configuration'];mpc=config['mpc'];policy=config.get('interplan',{}).get('temporary_oncoming_borrowing',{})
    dt=float(mpc.get('step_s',.1));cap=_number(params['speed_cap'],'bounded return cap',positive=True)
    floor=_number(params['minimum_speed'],'bounded return floor',nonnegative=True)
    if (cap>clock['parameters']['speed_cap'] or floor>clock['parameters']['minimum_speed']
            or abs(floor-float(policy.get('traversal_speed_fraction',.8))*cap)>1e-10):
        raise ValueError('Bounded return speed policy exceeds its original configured limits')
    expected=maneuver_timing(float(np.linalg.norm(scene.ego.velocity)),float(scene.diagnostics['previous_control'][0]),cap,floor,dt,
        float(mpc.get('acceleration_max_mps2',3.)),-float(mpc.get('acceleration_min_mps2',-6.)),
        float(mpc.get('jerk_abs_max_mps3',8.)),steps=int(math.ceil(remaining/dt)),
        progress_acceleration=float(policy.get('progress_acceleration',1.5)),progress_jerk=float(policy.get('progress_jerk',3.5)))
    if _digest(expected)!=_digest(supplied):raise ValueError('Bounded return profile differs from its actual source and physical limits')
    offsets=np.asarray(offsets_s,float)
    if offsets.ndim!=1 or not len(offsets) or not np.isfinite(offsets).all() or np.any(offsets<0.):raise ValueError('Invalid bounded return sample times')
    needed=max(expected['configuration']['steps'],int(math.ceil(float(np.max(offsets))/dt)))
    if needed>10000:raise ValueError('Bounded return sample window is unbounded')
    extended=expected if needed==expected['configuration']['steps'] else maneuver_timing(expected['initial_speed'],expected['initial_acceleration'],cap,floor,
        dt,params['max_acceleration'],params['max_braking'],params['max_jerk'],steps=needed,
        progress_acceleration=params['progress_acceleration'],progress_jerk=params['progress_jerk'])
    grid=np.arange(len(extended['lower_v']))*dt
    result={key:np.interp(offsets,grid,extended[key]).tolist() for key in ('lower_v','upper_v')}
    for side,extreme in (('lower',np.minimum),('upper',np.maximum)):
        velocity=np.asarray(extended[side+'_v']);rate=extreme(velocity[:-1],velocity[1:])
        raw=np.r_[0.,np.cumsum(rate*dt)];distance=np.interp(offsets,grid,raw)
        tolerance=params['progress_tolerance_m']
        sampled=np.maximum(0.,distance-tolerance) if side=='lower' else distance+tolerance
        sampled[offsets==0.]=0.
        indices=np.clip(np.rint(offsets/dt).astype(int),0,len(grid)-1);exact=offsets==grid[indices]
        sampled[exact]=np.asarray(extended[side+'_s'])[indices[exact]]
        result[side+'_s']=sampled.tolist()
    for key in ('lower_a','upper_a'):result[key]=np.asarray(extended[key])[np.minimum(np.floor(offsets[:-1]/dt).astype(int),len(extended[key])-1)].tolist()
    result.update(version=VERSION,feasible=True,reason=None,configuration=dict(params,steps=len(offsets)-1),
        initial_speed=expected['initial_speed'],initial_acceleration=expected['initial_acceleration'],
        elapsed_s=scene.time-clock['source_time'],remaining_s=remaining,sample_times_s=offsets.tolist(),
        post_deadline_mask=(offsets>remaining).tolist(),bounded_return=True,normal_through_allowed=False,
        station_anchor_s=anchor,clock_source_time=clock['source_time'],safety_certificate=False)
    return result


def timing_return_geometry(scene,states_world,times_s,contract,config,*,
                           fixed_deadline_active=None,fixed_deadline_brackets=None):
    """Original source-body/heading completion, never a new lane permission.

    ``confirmed`` predicts the existing continuous source hold. Only actual
    SDK observations can subsequently confirm completion of the real run.
    Post-deadline samples must satisfy ``margin >= 0``; ordinary through
    samples retain the original registered time/station bounds. Fixed branch
    arguments are ONLY for a local linearization of its base physical rows;
    every nonlinear candidate must recompute the complete hybrid condition.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from .geometry import project_polyline,rectangle_corners,covers_at_coordinate_precision,polyline_lengths,sample_polyline
    rows=np.asarray(states_world,float);times=np.asarray(times_s,float)
    if rows.ndim!=2 or rows.shape[1]!=4 or times.shape!=(len(rows),):raise ValueError('Invalid return geometry samples')
    reg=contract['registration'];ids=set(reg['source_lane_ids'])
    source=unary_union([Polygon(lane.polygon) for lane in scene.lanes if lane.id in ids]).intersection(scene.drivable)
    if source.is_empty:raise ValueError('Registered source return geometry is missing')
    route=np.asarray(reg['source_route_points'],float);length=float(polyline_lengths(route)[-1])
    parameters=config.get('interplan',{}).get('temporary_oncoming_borrowing',{})
    hold=float(parameters.get('completion_hold_s',.3));finish=float(contract.get('early_return_end_s',contract.get('pass_s',reg['pass_s'])))
    returning=(str(contract.get('phase','')).lower() in ('return','returning','abort','aborting','complete','completed','cancel','cancelled')
        or any(contract.get(key) for key in ('early_return','recovery_only','aborted_before_obstacle')))
    bounded_return=bool(contract.get('normal_through_allowed') is False and isinstance(contract.get('bounded_return_timing'),dict))
    station,offset,heading=project_polyline(rows[:,:2],route)
    def measure(row,s,d,h):
        # Deadline/source-tail legality follows the SDK's physical return
        # criterion, not the manager's more restrictive centering objective.
        threshold=-math.inf if returning else float(reg['return_s'])-.35
        if s<threshold:return float(s-threshold),False
        body=Polygon(rectangle_corners(row[:2],row[2],scene.ego.length,scene.ego.width))
        covered=covers_at_coordinate_precision(source,body)
        body_margin=float(body.distance(source.boundary)) if covered else -max(float(body.distance(source)),math.sqrt(float(body.difference(source).area)))
        heading_margin=.35-abs(float((row[2]-h+math.pi)%(2*math.pi)-math.pi))
        value=min(body_margin,float(s-threshold),heading_margin)
        # A clamped endpoint is not continued native route coverage.
        if s>=length-1e-9:
            tangent=route[-1]-route[-2];tangent/=max(float(np.linalg.norm(tangent)),1e-12)
            forward=float((row[:2]-route[-1])@tangent)
            if forward>1e-8:value=min(value,-forward)
        return value,bool(covered and value>=0.)
    measured=[measure(row,station[index],offset[index],heading[index]) for index,row in enumerate(rows)]
    margins=np.asarray([item[0] for item in measured]);basic=np.asarray([item[1] for item in measured])
    observed=scene.diagnostics.get('interplan_borrowing_observed_state',{})
    native=observed.get('state',{}) if isinstance(observed,dict) else {}
    source_bound=bool(isinstance(observed,dict) and observed.get('frame_id')==scene.frame_id
        and observed.get('time')==scene.time and isinstance(native,dict)
        and native.get('registration',{}).get('maneuver_id')==reg['maneuver_id'])
    since=native.get('observed_return_since') if source_bound else None
    if (isinstance(since,bool) or not isinstance(since,Real) or not math.isfinite(float(since)) or since>scene.time):since=None
    actual=np.r_[scene.ego.position,scene.ego.heading,np.linalg.norm(scene.ego.velocity)]
    actual_s,actual_d,actual_h=project_polyline(actual[:2],route)
    if not measure(actual,actual_s,actual_d,actual_h)[1]:since=None
    confirmed=[];completed=False
    for valid,seconds in zip(basic,times):
        if valid:
            since=float(scene.time+seconds) if since is None else since
            completed=completed or bool(scene.time+seconds-since>=hold-1e-8)
        else:since=None
        confirmed.append(completed)
    released=np.asarray(confirmed)
    if bounded_return:
        chart=np.asarray(contract['bounded_return_timing']['path_points'],float)
        completion=float(project_polyline(sample_polyline(route,finish),chart)[0])
        candidate_station=project_polyline(rows[:,:2],chart)[0]
        released=np.asarray([candidate_station[index]>=completion-.1 and
            covers_at_coordinate_precision(source,Polygon(rectangle_corners(row[:2],row[2],scene.ego.length,scene.ego.width)))
            for index,row in enumerate(rows)])
    deadline_margin=np.full(len(rows),1e6);active=np.zeros(len(rows),bool);brackets={};clock=contract.get('timing_clock')
    if isinstance(clock,dict):
        remaining=clock['source_time']+clock['max_duration_s']-scene.time
        active=(times>=remaining)|np.asarray(confirmed)
        deadline_margin=np.where(active,margins,1e6)
        if fixed_deadline_active is not None:
            active=np.asarray(fixed_deadline_active,bool)
            if active.shape!=(len(rows),):raise ValueError('Fixed deadline activation has the wrong sample shape')
            deadline_margin=np.where(active,margins,1e6)
            all_rows=np.vstack((actual,rows))
            for target,(left,right,fraction) in (fixed_deadline_brackets or {}).items():
                point=(1.-fraction)*all_rows[left+1]+fraction*all_rows[right+1]
                point[2]=all_rows[left+1,2]+fraction*((all_rows[right+1,2]-all_rows[left+1,2]+math.pi)%(2*math.pi)-math.pi)
                bs,bd,bh=project_polyline(point[:2],route)
                deadline_margin[target]=measure(point,bs,bd,bh)[0]
                brackets[target]=(left,right,fraction)
        elif 0.<remaining<=float(times[-1]):
            all_times=np.r_[0.,times]
            all_rows=np.vstack((actual,rows));right=int(np.searchsorted(all_times,remaining,side='left'));left=right-1
            fraction=float((remaining-all_times[left])/(all_times[right]-all_times[left]))
            point=(1.-fraction)*all_rows[left]+fraction*all_rows[right]
            point[2]=all_rows[left,2]+fraction*((all_rows[right,2]-all_rows[left,2]+math.pi)%(2*math.pi)-math.pi)
            bs,bd,bh=project_polyline(point[:2],route);boundary,_=measure(point,bs,bd,bh)
            target=right-1
            if boundary<deadline_margin[target]:
                deadline_margin[target]=boundary;active[target]=True;brackets[target]=(left-1,right-1,fraction)
    completion_station=None
    if isinstance(clock,dict):
        original=(np.asarray(contract['bounded_return_timing']['path_points'],float)
            if contract.get('normal_through_allowed') is False and isinstance(contract.get('bounded_return_timing'),dict)
            else validate_timing_clock(clock,reg,config)['points'])
        completion_station=float(project_polyline(sample_polyline(route,finish),original)[0])
    return dict(margin=margins,basic=basic,confirmed=np.asarray(confirmed),released=released,hold_s=hold,
        completion_station_s=completion_station,
        release_station_s=(completion_station-.1 if bounded_return and completion_station is not None else completion_station),
        deadline_margin=deadline_margin,deadline_active=active,deadline_brackets=brackets)
