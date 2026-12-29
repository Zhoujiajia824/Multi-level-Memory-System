"""Explicit native-physics execution profile; source references are not certificates.

This profile changes no trajectory, traffic rule or simulator
configuration. Legacy response-qualified execution remains the default.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import asdict,replace
import math
from pathlib import Path

from .contracts import ContractError,VehicleGeometry,finite

VERSION='fail2drive-normal-runtime-profile-1.0'
MODE='normal_native_physics'


def normal_runtime_settings(config):
    if 'runtime_profile' not in config:return None
    value=config['runtime_profile']
    if (not isinstance(value,dict) or set(value)!={'schema_version','mode','reference_bundle'}
            or value.get('schema_version')!=VERSION or value.get('mode')!=MODE
            or not isinstance(value.get('reference_bundle'),str) or not value['reference_bundle'].strip()):
        raise ContractError('normal runtime profile requires its exact version, mode and reference bundle')
    if 'development_controller_test' in config:
        raise ContractError('normal native physics cannot mix a development-controller override')
    result=deepcopy(value);path=Path(result['reference_bundle'])
    if not path.is_absolute():path=Path(__file__).resolve().parents[2]/path
    result['reference_bundle']=str(path.resolve())
    return result


def load_normal_runtime_reference(config):
    """Recompute measured geometry/lookup, without loading a response certificate."""
    from .calibration_artifacts import load_json,load_calibration_run,sha256_file
    from .nominal_actuation import load_nominal_steering_candidate
    from .physics_diagnostic import canonical_physics_configuration
    settings=normal_runtime_settings(config)
    if settings is None:raise ContractError('normal native-physics profile was not selected')
    path=Path(settings['reference_bundle']).resolve();bundle=load_json(path)
    sources=bundle.get('sources',{})
    try:
        nominal=path.parent/sources['nominal_feedforward']
        steering=path.parent/sources['steering_candidate']
        _,evidence,geometry=load_nominal_steering_candidate(steering,
            nominal_feedforward=nominal,allow_unverified_speed=True)
        physical_paths=sources['tracking']
        source=load_calibration_run(path.parent/next(iter(physical_paths.values())))
        physics=canonical_physics_configuration(source['manifest']['full_physics_diagnostic'])
    except (KeyError,TypeError,StopIteration) as exc:
        raise ContractError('native profile lacks original geometry/lookup/physics source references') from exc
    reference={'source_fingerprint':evidence['steering_source_fingerprint'],
        'source_bounding_box':evidence['steering_source_bounding_box'],
        'vehicle_geometry':asdict(geometry),'full_physics_configuration':physics}
    proof={'schema_version':VERSION,'mode':MODE,'reference_bundle':str(path),
        'reference_bundle_file_sha256':sha256_file(path),
        'reference_role':'geometry_units_and_source_configuration_only;not_response_authority',
        'steering_lookup_file_sha256':evidence['steering_candidate_file_sha256'],
        'steering_source_journal_sha256':evidence['steering_source_journal_file_sha256'],
        'physics_reference_journal_sha256':source['journal_sha256'],
        'response_certificate_required':False,'empirical_control_union_enforced':False,
        'runtime_response_verified':False,'actuation_calibrated':False,'formal_evaluation_ready':False}
    return reference,geometry,proof


def register_normal_geometry(reference,observation):
    """Keep type/body/reference registration hard; expose other physics differences."""
    from .actuation_fit import actuation_source_fingerprint
    from .calibration_release import (BBOX_CENTER_REGISTRATION_TOLERANCE_M,
        _large_world_registration_bound)
    actual=actuation_source_fingerprint(observation);recorded=reference['source_fingerprint']
    if actual['type_id']!=recorded['type_id']:
        raise ContractError('native runtime vehicle type differs from the geometry source')
    box=observation['vehicle']['bounding_box'];expected=reference['source_bounding_box']
    if box['extent_m']!=expected['extent_m'] or box['rotation_deg']!=expected['rotation_deg']:
        raise ContractError('native runtime body dimensions or axes differ from the geometry source')
    delta=[finite(a,'actual center')-finite(b,'reference center')
           for a,b in zip(box['center_actor_m'],expected['center_actor_m'])]
    if len(delta)!=3:raise ContractError('native runtime needs all body reference coordinates')
    bounds=[BBOX_CENTER_REGISTRATION_TOLERANCE_M]*3
    if max(map(abs,delta))>BBOX_CENTER_REGISTRATION_TOLERANCE_M:
        bounds,_=_large_world_registration_bound(observation)
        if any(abs(value)>bound for value,bound in zip(delta,bounds)):
            raise ContractError('native runtime body reference registration is unsupported')
    geometry=VehicleGeometry(**reference['vehicle_geometry'])
    geometry=replace(geometry,rear_axle_to_center_m=geometry.rear_axle_to_center_m+delta[0],
        source=geometry.source+';native_runtime_body_registration')
    return {'verified':True,'verification_scope':'vehicle_type_body_dimensions_and_geometric_reference_only',
        'actual_fingerprint':actual,'recorded_fingerprint':recorded,
        'configuration_differences':{k:{'actual':actual.get(k),'reference':recorded.get(k)}
            for k in recorded if actual.get(k)!=recorded.get(k)},
        'center_registration_delta_actor_m':delta,'component_registration_bounds_m':bounds,
        'vehicle_geometry':asdict(geometry),'runtime_response_verified':False}


class NativePhysicsActuationModel:
    """Nominal Ackermann inner-wheel mapping from current public physics.

    Actual angle receipts remain measurements. This mapping grants no empirical
    speed domain or response-calibrated status and is only used with velocity PI.
    """
    def __init__(self,observation,geometry):
        if not isinstance(geometry,VehicleGeometry):raise ContractError('explicit geometric-center geometry is required')
        vehicle=observation['vehicle'];physics=vehicle['physics'];wheels=physics['wheels']
        if len(wheels)!=4:raise ContractError('native steering requires four public wheels')
        angles=[math.radians(finite(w['max_steer_angle_deg'],'native wheel maximum degrees')) for w in wheels]
        if not all(0<a<math.pi/2 for a in angles[:2]) or any(abs(a)>1e-8 for a in angles[2:]):
            raise ContractError('native mapping requires two front steering wheels and fixed rear wheels')
        positions=[[finite(x,'native raw wheel position')*.01 for x in w['position_raw']] for w in wheels]
        self.track=math.dist(positions[0],positions[1])
        if not 0<self.track<geometry.width_m:
            raise ContractError('native wheel position centimeter scale is inconsistent with body width')
        self.wheelbase=geometry.wheelbase_m;self.max_inner=angles[:2]
        points=[(finite(x,'steering curve km/h'),finite(y,'steering factor')) for x,y in physics['steering_curve']]
        if (not points or points[0][0]!=0 or any(x<0 or not 0<y<=1 for x,y in points)
                or any(b[0]<=a[0] for a,b in zip(points,points[1:]))):
            raise ContractError('native steering curve requires ordered km/h and positive normalized factors')
        self.curve=tuple(points);self.vehicle_type_id=vehicle['type_id']
        self.calibration_id='native_public_physics_no_response_certificate'
        self.provenance='native_physics_configuration_not_response_calibrated'

    def _factor(self,speed):
        speed=finite(speed,'native steering speed')
        if speed<0:raise ContractError('native steering requires forward speed')
        value=speed*3.6;index=bisect_right([p[0] for p in self.curve],value)
        if index==0:return self.curve[0][1]
        if index==len(self.curve):return self.curve[-1][1]
        a,b=self.curve[index-1:index+1];fraction=(value-a[0])/(b[0]-a[0])
        return a[1]+fraction*(b[1]-a[1])

    def physical_equivalent_limit(self,speed,direction=1):
        inner=self.max_inner[0 if direction>0 else 1]*self._factor(speed)
        return math.atan(1/(1/math.tan(inner)+self.track/(2*self.wheelbase)))

    def steering_command(self,speed,delta_core_left_rad):
        target=finite(delta_core_left_rad,'core geometric-center steering radians')
        if abs(target)>=math.pi/2:raise ContractError('native steering target must lie inside the bicycle domain')
        factor=self._factor(speed);maximum=self.max_inner[0 if target>=0 else 1]*factor
        denominator=(math.inf if target==0 else 1/math.tan(abs(target))-self.track/(2*self.wheelbase))
        inner=0. if target==0 else math.atan2(1.,denominator)
        magnitude=min(1.,inner/maximum);actual_inner=magnitude*maximum
        equivalent=0. if magnitude==0 else math.atan(1/(1/math.tan(actual_inner)+self.track/(2*self.wheelbase)))
        sign=1. if target>=0 else -1.
        return {'steer':-sign*magnitude,'achievable_steering_rad':sign*equivalent,
            'saturated':inner>maximum,'mapping_version':'native-physics-ackermann-inner-wheel-1.0',
            'mapping_output_semantics':'nominal_physical_equivalent;not_measured_wheel_response',
            'inner_wheel_target_rad':inner,'native_inner_wheel_limit_rad':maximum,
            'front_track_m':self.track,'wheelbase_m':self.wheelbase,
            'steering_curve_speed_kmh':speed*3.6,'steering_curve_factor':factor,
            'empirical_response_domain_checked':False,'actuation_calibrated':False}

    def acceleration(self,*args):
        raise ContractError('native profile uses velocity PI; no static acceleration inverse is claimed')

    def inverse_acceleration(self,*args):
        raise ContractError('native profile uses velocity PI; no static acceleration inverse is claimed')


def bind_normal_planning_parameters(config,model,proof):
    parameters=config['parameters'];mpc=parameters['mpc']
    # These are stale authorities from another profile, not user planning bounds.
    mpc.pop('control_envelope',None)
    parameters.setdefault('execution',{}).pop('control_envelope_binding',None)
    lower=finite(mpc['acceleration_min_mps2'],'planning acceleration minimum')
    upper=finite(mpc['acceleration_max_mps2'],'planning acceleration maximum')
    maximum=finite(mpc['maximum_speed_mps'],'planning speed maximum')
    steering=finite(mpc['steering_abs_max_rad'],'planning steering maximum')
    braking=finite(mpc['terminal_braking_mps2'],'planning terminal braking')
    if not lower<0<upper or maximum<=0 or not 0<steering<math.pi/2 or not 0<braking<=-lower:
        raise ContractError('normal runtime planning bounds must be finite physical inputs')
    samples=[0.,maximum]+[x/3.6 for x,y in model.curve if x/3.6<maximum]
    physical=min(model.physical_equivalent_limit(speed,sign) for speed in samples for sign in (-1,1))
    if steering>physical:
        raise ContractError('configured steering exceeds native physical support across its planning speed range')
    desired=config.get('desired_speed_mps')
    if desired is not None and finite(desired,'configured desired speed')<=0:
        raise ContractError('normal desired speed is null for map limits or a positive explicit cap')
    return {**proof,'planning_input_bounds':{'acceleration_min_mps2':lower,'acceleration_max_mps2':upper,
        'speed_max_mps':maximum,'steering_abs_max_rad':steering},
        'native_physical_steering_limit_over_configured_speeds_rad':physical,
        'desired_speed_source':'current_map_limit' if desired is None else 'min_current_map_limit_and_explicit_cap',
        'runtime_planned_input_domain_verified':False,'empirical_range_veto_enabled':False}
