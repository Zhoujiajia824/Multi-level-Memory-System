"""Explicit desired stop signal; the nominal physical rollout stays separate."""
from copy import deepcopy
import hashlib
import math

import numpy as np


SCHEMA='interplan-qualified-source-stop-reference-1'
SEMANTICS='desired_zero_velocity_rear_pose_reference_not_nominal_or_physical_rollout'


def _digest(value):
    return hashlib.sha256(np.ascontiguousarray(value,dtype=np.float64).tobytes()).hexdigest()


def _context(scene,states,controls,step_s,gate_binding):
    from .departure_hold import qualified_hold_chart
    from .interplan_execution import _current,_source_binding,validate_execution_profile
    from .interplan_execution_constraints import zero_reference_stop_reserve
    states=np.asarray(states,float);controls=np.asarray(controls,float)
    if (states.shape!=(31,4) or controls.shape!=(30,2) or not np.isfinite(states).all()
            or not np.isfinite(controls).all() or isinstance(step_s,(bool,np.bool_))
            or not isinstance(step_s,(int,float,np.integer,np.floating)) or not math.isfinite(step_s)):
        raise ValueError('Stop reference requires the original finite thirty-control physical rollout')
    bundle=scene.diagnostics.get('interplan_execution_model')
    if not isinstance(bundle,dict):raise ValueError('Stop reference requires the actual SDK source')
    profile=validate_execution_profile(bundle.get('profile'))
    binding=_source_binding(scene,bundle,profile,{'interplan':{'require_execution_model':True}})
    observed=scene.diagnostics.get('interplan_borrowing_observed_state')
    if (scene.scenario!='interplan' or not isinstance(observed,dict)
            or observed.get('frame_id')!=scene.frame_id or isinstance(observed.get('time'),(bool,np.bool_))
            or observed.get('time')!=scene.time or not isinstance(observed.get('state'),dict)
            or any(observed['state'].get(key) is not None and observed['state'].get(key) is not False for key in
                ('active','committed','already_committed','physical_borrow_started','observed_return_complete','requires_return_or_brake'))):
        raise ValueError('Stop reference is restricted to the current never-borrowed native source')
    if step_s!=profile['control_step_s'] or 30*step_s!=3.:
        raise ValueError('Stop reference cannot change the official three-second grid')
    if qualified_hold_chart(scene,gate_binding) is None:
        raise ValueError('Stop reference fixed source holding chart is unavailable')
    rear,vehicle,*_= _current(bundle['current_state'],profile)
    reserve=zero_reference_stop_reserve(rear,vehicle,profile,step_s,reference_zero_verified=True)
    if not reserve['supported']:
        raise ValueError('Stop reference is outside the original stable nonnegative P-stop cone')
    return states,controls,bundle,binding,rear,reserve


def build_stop_reference(scene,states,controls,step_s,gate_binding):
    states,controls,bundle,binding,rear,reserve=_context(scene,states,controls,step_s,gate_binding)
    return dict(schema=SCHEMA,source_frame_id=scene.frame_id,source_time=float(scene.time),
        source_time_us=binding['source_timestamp_us'],profile_sha256=binding['profile_sha256'],
        step_s=float(step_s),gate_binding=deepcopy(gate_binding),
        gate_binding_sha256=gate_binding['chart_binding']['geometry_digest'],
        nominal_states_sha256=_digest(states),nominal_controls_sha256=_digest(controls),
        rear_poses=np.repeat(rear[None,:3],31,axis=0).tolist(),reference_semantics=SEMANTICS,
        stopping_invariant=reserve['proof'],actual_future_claim=False,official_controller_modified=False)


def validated_stop_reference(scene,states,controls,payload,step_s):
    if payload is None:return None
    if not isinstance(payload,dict):raise ValueError('Stop reference marker must be a mapping')
    expected=build_stop_reference(scene,states,controls,step_s,payload.get('gate_binding'))
    if payload!=expected:raise ValueError('Stop reference source/profile/gate/nominal binding differs')
    return np.asarray(expected['rear_poses'],float)
