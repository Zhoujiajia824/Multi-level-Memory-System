"""Optional numeric control-input support; no simulator or proof authority.

The caller authenticates its measurement/certificate sources. This shared
module accepts only a frozen JSON numeric view and evaluates a conservative
C2 inner steering envelope. It neither loads files nor certifies that the
declared regions were measured. Missing optional data preserves legacy MPC.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real

import numpy as np

VERSION='speed-steering-control-envelope-1.0'
NUMERICAL_TOLERANCE=1e-8  # Existing control-box arithmetic, not body metres.
_REGION_KEYS={'speed_max_mps','steering_abs_max_rad',
              'planned_acceleration_min_mps2','planned_acceleration_max_mps2'}


def _number(value,name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not math.isfinite(value):
        raise ValueError('control envelope '+name+' requires a finite number')
    return float(value)


@dataclass(frozen=True,init=False)
class ControlEnvelope:
    """Validated immutable numeric regions, with vectorized F(v) and F'(v)."""
    regions:tuple
    transition_intervals_mps:tuple
    acceleration_min_mps2:float
    acceleration_max_mps2:float
    speed_max_mps:float
    steering_abs_max_rad:float
    descriptor_sha256:str

    def __init__(self,spec):
        if (not isinstance(spec,dict) or set(spec)!={'schema_version','regions','transition_intervals_mps'}
                or spec['schema_version']!=VERSION):
            raise ValueError('unexpected shared numeric control-envelope schema')
        raw=spec['regions']
        if not isinstance(raw,(list,tuple)) or len(raw)<2:
            raise ValueError('control envelope requires at least two explicit regions')
        regions=[];previous_speed=0.;previous_delta=math.pi/2
        for item in raw:
            if not isinstance(item,dict) or set(item)!=_REGION_KEYS:
                raise ValueError('control envelope region has missing or extra numeric fields')
            speed,delta,lower,upper=(_number(item[key],key) for key in (
                'speed_max_mps','steering_abs_max_rad',
                'planned_acceleration_min_mps2','planned_acceleration_max_mps2'))
            if not previous_speed<speed or not 0<delta<previous_delta or not lower<0<upper:
                raise ValueError('control envelope speeds must increase, steering widths decrease, and a bounds straddle zero')
            regions.append((speed,delta,lower,upper));previous_speed,previous_delta=speed,delta
        raw_intervals=spec['transition_intervals_mps']
        if not isinstance(raw_intervals,(list,tuple)) or len(raw_intervals)!=len(regions)-1:
            raise ValueError('one C2 transition is required between each neighbouring region')
        intervals=[];previous_end=0.
        for index,pair in enumerate(raw_intervals):
            if not isinstance(pair,(list,tuple)) or len(pair)!=2:
                raise ValueError('control envelope transition needs [begin,end] in metres per second')
            begin,end=(_number(value,'transition speed') for value in pair)
            if not previous_end<=begin<end<=regions[index][0]:
                raise ValueError('C2 transitions must not overlap or extend past their supporting low-speed region')
            intervals.append((begin,end));previous_end=end
        lower=max(region[2] for region in regions);upper=min(region[3] for region in regions)
        if not lower<0<upper:
            raise ValueError('control envelope acceleration intersection is empty')
        values={'regions':tuple(regions),'transition_intervals_mps':tuple(intervals),
            'acceleration_min_mps2':lower,'acceleration_max_mps2':upper,
            'speed_max_mps':regions[-1][0],'steering_abs_max_rad':regions[0][1]}
        for key,value in values.items():object.__setattr__(self,key,value)
        digest=hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(',',':'),
                                        allow_nan=False).encode()).hexdigest()
        object.__setattr__(self,'descriptor_sha256',digest)

    def to_dict(self):
        return {'schema_version':VERSION,'regions':[dict(zip((
            'speed_max_mps','steering_abs_max_rad','planned_acceleration_min_mps2',
            'planned_acceleration_max_mps2'),region)) for region in self.regions],
            'transition_intervals_mps':[list(pair) for pair in self.transition_intervals_mps]}

    def evaluate(self,speed_mps):
        """Finite optimization trials are allowed outside the speed box.

        Nonnegative/maximum speed are separate hard constraints. Keeping F
        finite there lets an infeasible trial be repaired without inventing
        a physical support claim or throwing away its constraint derivative.
        """
        raw=np.asarray(speed_mps)
        if raw.dtype.kind not in 'iuf':raise ValueError('control envelope speeds must be numeric, not booleans/text')
        speed=np.asarray(raw,float)
        if not np.isfinite(speed).all():raise ValueError('control envelope speed trials must be finite')
        value=np.full(speed.shape,self.regions[0][1],dtype=float)
        derivative=np.zeros(speed.shape,dtype=float)
        for index,(begin,end) in enumerate(self.transition_intervals_mps):
            high,low=self.regions[index][1],self.regions[index+1][1]
            x=np.clip((speed-begin)/(end-begin),0.,1.)
            smooth=x*x*x*(10.+x*(-15.+6.*x))
            local=np.where(speed>=end,low,high+(low-high)*smooth)
            slope=np.where(speed>=end,0.,(low-high)*30.*x*x*(1.-x)*(1.-x)/(end-begin))
            value=np.where(speed>begin,local,value)
            derivative=np.where(speed>begin,slope,derivative)
        if speed.ndim==0:return float(value),float(derivative)
        return value,derivative

    def union_supports(self,speed_mps,steering_rad,planned_acceleration_mps2=None,*,numerical_tolerance=0.):
        """Membership in declared input regions, not the smaller planned F.

        The optional per-coordinate arithmetic allowance cannot exceed the
        MPC's existing 1e-8 control-box tolerance. It is never a road margin,
        a measurement allowance or a modification of the returned command.
        """
        tolerance=_number(numerical_tolerance,'numerical tolerance')
        if not 0.<=tolerance<=NUMERICAL_TOLERANCE:
            raise ValueError('declared control-union arithmetic tolerance must be between zero and 1e-8')
        values=[np.asarray(speed_mps),np.asarray(steering_rad)]
        if planned_acceleration_mps2 is not None:values.append(np.asarray(planned_acceleration_mps2))
        if any(value.dtype.kind not in 'iuf' for value in values):
            raise ValueError('declared control-union inputs must be numeric, not booleans/text')
        values=[np.asarray(value,float) for value in values]
        values=np.broadcast_arrays(*values)
        if any(not np.isfinite(value).all() for value in values):
            raise ValueError('declared control-union inputs must be finite')
        speed,delta=values[:2];accepted=np.zeros(speed.shape,dtype=bool)
        for maximum,width,lower,upper in self.regions:
            valid=(speed>=-tolerance)&(speed<=maximum+tolerance)&(np.abs(delta)<=width+tolerance)
            if len(values)==3:valid &= (values[2]>=lower-tolerance)&(values[2]<=upper+tolerance)
            accepted |= valid
        return bool(accepted) if accepted.ndim==0 else accepted

    def bound_held_feedback(self,speed_mps,desired_control,dt,*,acceleration_bounds,steering_bounds):
        """Generate one held feedback command inside its physical intersection.

        Constant acceleration makes speed monotone within this segment. Each
        supporting rectangle therefore bounds the source and next speed,
        acceleration and held steering before any state integration. Preserve
        the existing longitudinal feedback first, then its steering feedback;
        region enumeration is an input-bound calculation, not new trajectory
        candidates or permission to repair a previously integrated trajectory.
        An empty scalar/rate/support intersection returns no command.
        """
        speed=_number(speed_mps,'feedback source speed')
        step=_number(dt,'held feedback duration')
        if step<=0.:raise ValueError('held feedback duration must be positive')
        def pair(value,name):
            if not isinstance(value,(list,tuple,np.ndarray)) or len(value)!=2:
                raise ValueError(name+' must contain two finite numbers')
            return tuple(_number(item,name) for item in value)
        desired_a,desired_delta=pair(desired_control,'desired feedback control')
        a_lower,a_upper=pair(acceleration_bounds,'feedback acceleration bounds')
        d_lower,d_upper=pair(steering_bounds,'feedback steering bounds')
        evidence={'method':'existing_feedback_intersection_with_held_physical_union-1.0',
            'source_speed_mps':speed,'desired_control':[desired_a,desired_delta],
            'acceleration_bounds_mps2':[a_lower,a_upper],
            'steering_bounds_rad':[d_lower,d_upper],
            'support_regions_considered':len(self.regions),
            'qualification_tolerance':NUMERICAL_TOLERANCE,
            'bounds_expanded':False,'integrated_trajectory_repaired':False}
        def intersection(requested_lower,requested_upper,physical_lower,physical_upper,scale,name):
            lower=max(requested_lower,physical_lower);upper=min(requested_upper,physical_upper)
            if physical_lower>physical_upper:return None,None
            if lower<=upper:return (lower,upper),None
            # A previous five-substep integration followed by endpoint/rate
            # arithmetic can represent one exact touchpoint as two reversed
            # doubles (the real B05 gap was 4.16e-17 m/s²). Register only that
            # binary64 degeneracy. The selected point remains inside the
            # ORIGINAL physical rectangle and nonnegative/maximum-speed box.
            # No 1e-8 support margin is added to these physical bounds.
            budget=8.*math.ulp(scale)
            if not math.isfinite(budget) or budget>NUMERICAL_TOLERANCE:return None,None
            if lower-upper>budget:return None,None
            selected=min(physical_upper,max(physical_lower,lower))
            residual=max(0.,requested_lower-selected,selected-requested_upper)
            if residual>budget:return None,None
            return (selected,selected),{'coordinate':name,
                'policy':'binary64_degenerate_bound_touchpoint-1.0',
                'requested_bounds':[requested_lower,requested_upper],
                'physical_bounds':[physical_lower,physical_upper],
                'raw_intersection_bounds':[lower,upper],
                'raw_gap':lower-upper,'bound_construction_scale':scale,
                'roundoff_budget':budget,'registered_touchpoint':selected,
                'requested_bound_residual':residual,
                'physical_bound_residual':0.,'physical_bounds_widened':False}
        feasible=[]
        for index,(maximum,width,lower,upper) in enumerate(self.regions):
            if not -NUMERICAL_TOLERANCE<=speed<=maximum+NUMERICAL_TOLERANCE:
                continue
            next_speed_lower=-speed/step;next_speed_upper=(maximum-speed)/step
            physical_a_lower=max(lower,next_speed_lower)
            physical_a_upper=min(upper,next_speed_upper)
            a_scale=max(abs(v) for v in (a_lower,a_upper,desired_a,lower,upper,
                physical_a_lower,physical_a_upper))
            if next_speed_lower>=lower:a_scale=max(a_scale,abs(speed/step))
            if next_speed_upper<=upper:a_scale=max(a_scale,abs(speed/step),abs(maximum/step))
            d_scale=max(abs(v) for v in (d_lower,d_upper,desired_delta,width))
            a_interval,a_registration=intersection(a_lower,a_upper,physical_a_lower,physical_a_upper,a_scale,'acceleration_mps2')
            d_interval,d_registration=intersection(d_lower,d_upper,-width,width,d_scale,'steering_rad')
            if a_interval is None or d_interval is None:continue
            lo_a,hi_a=a_interval;lo_d,hi_d=d_interval
            acceleration=min(hi_a,max(lo_a,desired_a))
            steering=min(hi_d,max(lo_d,desired_delta))
            # Preserve the requested acceleration first, then choose
            # the nearest supported steering within that bound.
            order=(abs(acceleration-desired_a),abs(steering-desired_delta),index)
            feasible.append((order,[acceleration,steering],index,
                [lo_a,hi_a],[lo_d,hi_d],
                [value for value in (a_registration,d_registration) if value is not None]))
        evidence['feasible_support_region_count']=len(feasible)
        if not feasible:
            evidence.update(executable=False,reason='empty_scalar_rate_and_held_physical_union_intersection')
            return None,evidence
        _,command,index,a_bounds,d_bounds,registrations=min(feasible,key=lambda row:row[0])
        evidence.update(executable=True,selected_region_index=index,
            selected_region_speed_max_mps=self.regions[index][0],
            selected_region_steering_abs_max_rad=self.regions[index][1],
            intersected_acceleration_bounds_mps2=a_bounds,
            intersected_steering_bounds_rad=d_bounds,
            arithmetic_intersection_registrations=registrations,
            generated_control=command,next_speed_mps=speed+step*command[0])
        return np.asarray(command,float),evidence

    def held_margins(self,speed_before,speed_after,steering):
        """Four smooth inequalities per held control, including both ends."""
        before,after,delta=(np.asarray(value,float) for value in (speed_before,speed_after,steering))
        if before.ndim!=1 or not len(before) or before.shape!=after.shape or before.shape!=delta.shape:
            raise ValueError('held control bounds require matching nonempty speed/steering vectors')
        if not np.isfinite(delta).all():raise ValueError('held steering must be finite')
        limits,_=self.evaluate(np.r_[before,after]);held=np.tile(delta,2)
        return np.r_[limits+held,limits-held]

    def held_jacobian(self,speed_before,speed_after,velocity_jacobian_before,
                      velocity_jacobian_after,steering_jacobian):
        before,after=(np.asarray(value,float) for value in (speed_before,speed_after))
        jb,ja,jd=(np.asarray(value,float) for value in (
            velocity_jacobian_before,velocity_jacobian_after,steering_jacobian))
        if (before.ndim!=1 or not len(before) or before.shape!=after.shape or jb.ndim!=2
                or jb.shape!=ja.shape or jb.shape!=jd.shape or jb.shape[0]!=len(before)
                or not all(np.isfinite(value).all() for value in (jb,ja,jd))):
            raise ValueError('held control sensitivities have inconsistent dimensions or values')
        _,slope=self.evaluate(np.r_[before,after])
        common=slope[:,None]*np.vstack([jb,ja]);held=np.vstack([jd,jd])
        return np.vstack([common+held,common-held])
