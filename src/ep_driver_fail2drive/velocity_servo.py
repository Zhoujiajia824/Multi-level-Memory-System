"""Opt-in normalized-pedal PI candidate, independent of the nominal inverse.

This module only follows speed already present in a source-bound trajectory.
Its defaults are a development candidate, not a response certificate or a
route decision. No simulator API, obstacle rule or new trajectory is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

from .contracts import ContractError, FrameStamp, finite
from .trajectory import TrajectoryPacket


VERSION = "fail2drive-velocity-preview-pi-1.0"
FEEDFORWARD_VERSION = "fail2drive-velocity-preview-pi-1.1"
OUTPUT_BIAS_VERSION = "fail2drive-velocity-preview-pi-1.2"
FORWARD_PROJECTION_VERSION = "fail2drive-velocity-preview-pi-1.3"
INTEGRAL_CONTINUITY_VERSION = "fail2drive-velocity-preview-pi-1.4"
HELD_PREVIEW_VERSION = "fail2drive-velocity-preview-pi-1.5"
STOP_COMPLETION_VERSION = "fail2drive-velocity-preview-pi-1.6"
ACCELERATION_TRIM_VERSION = "fail2drive-velocity-preview-pi-1.7"
TRACTION_ONLY_VERSION = "fail2drive-velocity-preview-pi-2.0"
PLANAR_STOP_VERSION = "fail2drive-velocity-preview-pi-2.1"
POSITIVE_LAUNCH_RELEASE = "low_speed_positive_acceleration_and_positive_preview_error_only"
FORWARD_MOTION_REFERENCE = "forward_halfspace_projected_three_point_center_pose"
_SEMANTICS = {"algorithm":"normalized_signed_pedal_velocity_pi", "world_hz":20,
    "preview":"existing_packet_speed_linear_interpolation_no_extrapolation",
    "antiwindup":"conditional_integration", "state_commit":"matching_next_frame_ack_only"}
_NUMERIC_FIELDS = ("preview_seconds","kp","ki","integral_limit","throttle_max","brake_max")
_FEEDFORWARD_SEMANTICS = {**_SEMANTICS,
    "algorithm":"normalized_signed_pedal_velocity_pi_with_planned_acceleration_feedforward",
    "feedforward":"normalized_gain_times_current_held_planned_acceleration"}
_OUTPUT_BIAS_SEMANTICS = {**_FEEDFORWARD_SEMANTICS,
    "algorithm":"normalized_signed_pedal_velocity_pi_with_planned_acceleration_feedforward_and_output_bias",
    "output_bias_semantics":"constant_normalized_pedal_working_point",
    "output_bias_units":"normalized_pedal"}
_FORWARD_PROJECTION_SEMANTICS = {**_OUTPUT_BIAS_SEMANTICS,
    "motion_reference":FORWARD_MOTION_REFERENCE}
_INTEGRAL_CONTINUITY_SEMANTICS = {**_FORWARD_PROJECTION_SEMANTICS,
    "launch_integral_release":POSITIVE_LAUNCH_RELEASE}
_HELD_PREVIEW_SEMANTICS = {**_INTEGRAL_CONTINUITY_SEMANTICS,
    "preview_limit":"current_held_control_endpoint"}
STOP_COMPLETION_SEMANTICS = "acknowledged_braking_near_stop_with_current_deceleration_and_nonincreasing_planned_zero"
_STOP_COMPLETION_SEMANTICS = {**_HELD_PREVIEW_SEMANTICS,"stop_completion":STOP_COMPLETION_SEMANTICS,
    "stop_completion_prefix":"strict_deceleration_without_positive_speed_cruise_or_acceleration_before_first_zero"}
_ACCELERATION_TRIM_FIELDS = ("acceleration_trim_gain_per_mps2_s",
    "acceleration_innovation_limit_mps2", "acceleration_trim_rate_limit_per_s")
_ACCELERATION_TRIM_SEMANTICS = {**_STOP_COMPLETION_SEMANTICS,
    "algorithm":"normalized_signed_pedal_speed_p_acceleration_feedforward_acknowledged_acceleration_trim",
    "antiwindup":"conditional_acceleration_trim_current_and_acknowledged_pedal_saturation",
    "integral_input":"two_acknowledged_planned_accelerations_mean_minus_aligned_measured_center_acceleration",
    "integral_input_units":"mps2", "integral_state_units":"normalized_pedal",
    "acceleration_trim_gain_units":"normalized_pedal_per_mps2_second",
    "acceleration_trim_rate_units":"normalized_pedal_per_second",
    "innovation_limit_semantics":"bounded_integrator_update_only_raw_residual_retained",
    "output_bias_semantics":"disabled_no_constant_positive_pedal_working_point",
    "velocity_integral_semantics":"disabled_current_speed_error_is_proportional_only",
    "launch_integral_release":"not_used_acknowledged_acceleration_trim",
    "preview_alignment":"next_physical_tick_of_current_packet"}
_TRACTION_ONLY_SEMANTICS = {**_ACCELERATION_TRIM_SEMANTICS,
    "algorithm":"normalized_signed_pedal_speed_p_traction_feedforward_acknowledged_acceleration_trim",
    "feedforward":"normalized_gain_times_positive_part_of_current_held_planned_acceleration",
    "negative_acceleration_control":"speed_p_and_acknowledged_acceleration_trim_feedback_only"}
_PLANAR_STOP_SEMANTICS = {**_TRACTION_ONLY_SEMANTICS,
    "stop_acquisition_motion":"three_pose_actor_translation_current_bbox_xy_offset_yaw_preserved",
    "stop_acquisition_policy":"original_center_capture_or_supplemental_planar_motion",
    "stop_acquisition_scope":"mechanical_hold_only;original_center_MPC_and_dynamic_PI_unchanged",
    "stop_acquisition_thresholds":"unchanged_follower_stop_and_acknowledged_brake_capture_speeds",
    "stop_acquisition_not_a_body_stillness_claim":True}


@dataclass(frozen=True)
class VelocityPIConfig:
    preview_seconds: float = .5
    kp: float = .8
    ki: float = .15
    integral_limit: float = .75
    throttle_max: float = .75
    brake_max: float = .5
    # Normalized pedal per(m/s²); zero preserves the complete1.0 descriptor
    # and computation. Positive values are unverified development seeds.
    acceleration_feedforward_gain: float = 0.
    output_bias: float = 0.
    forward_velocity_projection: bool = False
    continuous_deceleration_integral: bool = False
    held_control_preview: bool = False
    planned_stop_completion: bool = False
    acknowledged_acceleration_trim: bool = False
    acceleration_trim_gain_per_mps2_s: float = 0.
    acceleration_innovation_limit_mps2: float = 0.
    acceleration_trim_rate_limit_per_s: float = 0.
    traction_only_feedforward: bool = False

    @property
    def planar_stop_acquisition(self):
        # Keep the existing constructor, fields/asdict and positional API
        # exact. Only the explicit2.1 subtype owns the new selection flag.
        return False

    def __post_init__(self):
        if type(self.forward_velocity_projection) is not bool:
            raise ContractError('forward velocity projection must be an explicit boolean')
        if type(self.continuous_deceleration_integral) is not bool:
            raise ContractError('continuous deceleration integral must be an explicit boolean')
        if self.continuous_deceleration_integral and not self.forward_velocity_projection:
            raise ContractError('velocity PI1.4 requires explicit forward velocity projection')
        if type(self.held_control_preview) is not bool:
            raise ContractError('held control preview must be an explicit boolean')
        if self.held_control_preview and not (self.continuous_deceleration_integral and self.forward_velocity_projection):
            raise ContractError('velocity PI1.5 requires continuous deceleration integral and forward projection')
        if type(self.planned_stop_completion) is not bool:
            raise ContractError('planned stop completion must be an explicit boolean')
        if self.planned_stop_completion and not self.held_control_preview:
            raise ContractError('velocity PI1.6 requires explicit held control preview')
        if type(self.acknowledged_acceleration_trim) is not bool:
            raise ContractError('acknowledged acceleration trim must be an explicit boolean')
        if self.acknowledged_acceleration_trim and not self.planned_stop_completion:
            raise ContractError('velocity PI1.7 requires all explicit1.6 mechanical semantics')
        if type(self.traction_only_feedforward) is not bool:
            raise ContractError('traction only feedforward must be an explicit boolean')
        if self.traction_only_feedforward and not self.acknowledged_acceleration_trim:
            raise ContractError('velocity PI2.0 requires all explicit1.7 acknowledged acceleration trim semantics')
        if type(self.planar_stop_acquisition) is not bool:
            raise ContractError('planar stop acquisition must be an explicit boolean')
        if self.planar_stop_acquisition and not self.traction_only_feedforward:
            raise ContractError('velocity PI2.1 requires all explicit2.0 traction feedforward semantics')
        for name in (*_NUMERIC_FIELDS,"acceleration_feedforward_gain","output_bias",*_ACCELERATION_TRIM_FIELDS):
            value=getattr(self,name)
            if isinstance(value,bool):
                raise ContractError("velocity PI numeric configuration cannot be boolean")
            object.__setattr__(self,name,finite(value,"velocity_pi."+name))
        if not 0 < self.preview_seconds <= 3.:
            raise ContractError("velocity PI preview must lie in(0,3]seconds")
        if self.kp < 0 or self.ki < 0 or self.kp+self.ki <= 0:
            raise ContractError("velocity PI gains must be nonnegative with at least one positive gain")
        if not 0 < self.integral_limit <= 1.:
            raise ContractError("velocity PI normalized integral limit must lie in(0,1]")
        if not 0 < self.throttle_max <= 1. or not 0 < self.brake_max <= 1.:
            raise ContractError("velocity PI pedal limits must lie in(0,1]")
        if self.acceleration_feedforward_gain<0:
            raise ContractError("velocity PI acceleration feedforward gain cannot be negative")
        if not 0<=self.output_bias<=self.throttle_max:
            raise ContractError("velocity PI output bias must lie within[0,throttle_max]")
        if self.output_bias>0 and self.acceleration_feedforward_gain<=0:
            raise ContractError("velocity PI1.2 output bias requires a positive acceleration feedforward gain")
        if self.acknowledged_acceleration_trim:
            if self.ki != 0. or self.output_bias != 0.:
                raise ContractError('velocity PI1.7 disables velocity-error integration and constant output bias')
            if not math.isclose(self.preview_seconds,.05,rel_tol=0,abs_tol=1e-12):
                raise ContractError('velocity PI1.7 follows the next20Hz packet speed without farther preview')
            if any(getattr(self,name)<=0. for name in _ACCELERATION_TRIM_FIELDS):
                raise ContractError('velocity PI1.7 requires explicit positive dimensioned trim parameters')
        elif any(getattr(self,name)!=0. for name in _ACCELERATION_TRIM_FIELDS):
            raise ContractError('acceleration trim parameters require the explicit1.7 algorithm')
        digest=hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        object.__setattr__(self,"_cached_sha256",digest)

    def to_dict(self):
        if self.planar_stop_acquisition:
            return {"schema_version":PLANAR_STOP_VERSION, **_PLANAR_STOP_SEMANTICS,
                **{name:getattr(self,name) for name in (*_NUMERIC_FIELDS,*_ACCELERATION_TRIM_FIELDS)},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":0.,
                "forward_velocity_projection":True,"continuous_deceleration_integral":True,
                "held_control_preview":True,"planned_stop_completion":True,
                "acknowledged_acceleration_trim":True,"traction_only_feedforward":True,
                "planar_stop_acquisition":True}
        if self.traction_only_feedforward:
            return {"schema_version":TRACTION_ONLY_VERSION, **_TRACTION_ONLY_SEMANTICS,
                **{name:getattr(self,name) for name in (*_NUMERIC_FIELDS,*_ACCELERATION_TRIM_FIELDS)},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":0.,
                "forward_velocity_projection":True,"continuous_deceleration_integral":True,
                "held_control_preview":True,"planned_stop_completion":True,
                "acknowledged_acceleration_trim":True,"traction_only_feedforward":True}
        if self.acknowledged_acceleration_trim:
            return {"schema_version":ACCELERATION_TRIM_VERSION, **_ACCELERATION_TRIM_SEMANTICS,
                **{name:getattr(self,name) for name in (*_NUMERIC_FIELDS,*_ACCELERATION_TRIM_FIELDS)},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":0.,
                "forward_velocity_projection":True,"continuous_deceleration_integral":True,
                "held_control_preview":True,"planned_stop_completion":True,
                "acknowledged_acceleration_trim":True}
        if self.planned_stop_completion:
            return {"schema_version":STOP_COMPLETION_VERSION, **_STOP_COMPLETION_SEMANTICS,
                **{name:getattr(self,name) for name in _NUMERIC_FIELDS},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":self.output_bias,
                "forward_velocity_projection":True,"continuous_deceleration_integral":True,
                "held_control_preview":True,"planned_stop_completion":True}
        if self.held_control_preview:
            return {"schema_version":HELD_PREVIEW_VERSION, **_HELD_PREVIEW_SEMANTICS,
                **{name:getattr(self,name) for name in _NUMERIC_FIELDS},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":self.output_bias,
                "forward_velocity_projection":True,"continuous_deceleration_integral":True,"held_control_preview":True}
        if self.continuous_deceleration_integral:
            return {"schema_version":INTEGRAL_CONTINUITY_VERSION, **_INTEGRAL_CONTINUITY_SEMANTICS,
                **{name:getattr(self,name) for name in _NUMERIC_FIELDS},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":self.output_bias,
                "forward_velocity_projection":True,"continuous_deceleration_integral":True}
        if self.forward_velocity_projection:
            return {"schema_version":FORWARD_PROJECTION_VERSION, **_FORWARD_PROJECTION_SEMANTICS,
                **{name:getattr(self,name) for name in _NUMERIC_FIELDS},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":self.output_bias,
                "forward_velocity_projection":True}
        if self.output_bias>0:
            return {"schema_version":OUTPUT_BIAS_VERSION, **_OUTPUT_BIAS_SEMANTICS,
                **{name:getattr(self,name) for name in _NUMERIC_FIELDS},
                "acceleration_feedforward_gain":self.acceleration_feedforward_gain,"output_bias":self.output_bias}
        if self.acceleration_feedforward_gain==0:
            return {"schema_version":VERSION, **_SEMANTICS,
                    **{name:getattr(self,name) for name in _NUMERIC_FIELDS}}
        return {"schema_version":FEEDFORWARD_VERSION, **_FEEDFORWARD_SEMANTICS,
            **{name:getattr(self,name) for name in _NUMERIC_FIELDS},
            "acceleration_feedforward_gain":self.acceleration_feedforward_gain}

    @property
    def sha256(self):
        return self._cached_sha256

    @property
    def descriptor_sha256(self):
        return self._cached_sha256

    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,Mapping):
            raise ContractError("velocity PI requires its complete exact descriptor")
        version=value.get("schema_version")
        if version not in (VERSION,FEEDFORWARD_VERSION,OUTPUT_BIAS_VERSION,FORWARD_PROJECTION_VERSION,INTEGRAL_CONTINUITY_VERSION,HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):
            raise ContractError("velocity PI descriptor has an unknown algorithm version")
        semantics=(_SEMANTICS if version==VERSION else _FEEDFORWARD_SEMANTICS
                   if version==FEEDFORWARD_VERSION else _OUTPUT_BIAS_SEMANTICS
                   if version==OUTPUT_BIAS_VERSION else _FORWARD_PROJECTION_SEMANTICS
                   if version==FORWARD_PROJECTION_VERSION else _INTEGRAL_CONTINUITY_SEMANTICS
                   if version==INTEGRAL_CONTINUITY_VERSION else _HELD_PREVIEW_SEMANTICS
                   if version==HELD_PREVIEW_VERSION else _STOP_COMPLETION_SEMANTICS
                   if version==STOP_COMPLETION_VERSION else _ACCELERATION_TRIM_SEMANTICS
                   if version==ACCELERATION_TRIM_VERSION else _TRACTION_ONLY_SEMANTICS
                   if version==TRACTION_ONLY_VERSION else _PLANAR_STOP_SEMANTICS)
        numeric=(_NUMERIC_FIELDS if version==VERSION else (*_NUMERIC_FIELDS,"acceleration_feedforward_gain")
                 if version==FEEDFORWARD_VERSION else (*_NUMERIC_FIELDS,"acceleration_feedforward_gain","output_bias"))
        if version in (FORWARD_PROJECTION_VERSION,INTEGRAL_CONTINUITY_VERSION,HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):numeric=(*numeric,'forward_velocity_projection')
        if version in (INTEGRAL_CONTINUITY_VERSION,HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):numeric=(*numeric,'continuous_deceleration_integral')
        if version in (HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):numeric=(*numeric,'held_control_preview')
        if version in (STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):numeric=(*numeric,'planned_stop_completion')
        if version in (ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):numeric=(*numeric,'acknowledged_acceleration_trim',*_ACCELERATION_TRIM_FIELDS)
        if version in (TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION):numeric=(*numeric,'traction_only_feedforward')
        if version==PLANAR_STOP_VERSION:numeric=(*numeric,'planar_stop_acquisition')
        expected={"schema_version",*semantics,*numeric}
        if set(value)!=expected:
            raise ContractError("velocity PI requires its complete exact descriptor")
        if any(value[key]!=item for key,item in semantics.items()):
            raise ContractError("velocity PI descriptor version or algorithm semantics differ")
        # bool compares equal to integer1 in Python; reject type substitutions
        # in the fixed clock as well as in all numeric tuning fields.
        if type(value["world_hz"]) is not int:
            raise ContractError("velocity PI world_hz must be an integer20")
        if version==PLANAR_STOP_VERSION and value['stop_acquisition_not_a_body_stillness_claim'] is not True:
            raise ContractError('velocity PI2.1 mechanical acquisition is not a body-stillness claim')
        target_type=PlanarStopPIConfig if version==PLANAR_STOP_VERSION else VelocityPIConfig
        config=target_type(**{name:value[name] for name in numeric})
        if version in (FEEDFORWARD_VERSION,OUTPUT_BIAS_VERSION) and config.acceleration_feedforward_gain<=0:
            raise ContractError("velocity PI1.1 requires a strictly positive acceleration feedforward gain")
        if version==OUTPUT_BIAS_VERSION and config.output_bias<=0:
            raise ContractError("velocity PI1.2 requires a strictly positive output bias")
        if version in (FORWARD_PROJECTION_VERSION,INTEGRAL_CONTINUITY_VERSION,HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION) and not config.forward_velocity_projection:
            raise ContractError('velocity PI1.3 requires explicit forward velocity projection')
        if version in (INTEGRAL_CONTINUITY_VERSION,HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION) and not config.continuous_deceleration_integral:
            raise ContractError('velocity PI1.4 requires explicit continuous deceleration integral')
        if version in (HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION) and not config.held_control_preview:
            raise ContractError('velocity PI1.5 requires explicit held control preview')
        if version in (STOP_COMPLETION_VERSION,ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION) and not config.planned_stop_completion:
            raise ContractError('velocity PI1.6 requires explicit planned stop completion')
        if version in (ACCELERATION_TRIM_VERSION,TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION) and not config.acknowledged_acceleration_trim:
            raise ContractError('velocity PI1.7 requires explicit acknowledged acceleration trim')
        if version in (TRACTION_ONLY_VERSION,PLANAR_STOP_VERSION) and not config.traction_only_feedforward:
            raise ContractError('velocity PI2.0 requires explicit traction only feedforward')
        if version==PLANAR_STOP_VERSION and not config.planar_stop_acquisition:
            raise ContractError('velocity PI2.1 requires explicit planar mechanical stop acquisition')
        return config


@dataclass(frozen=True)
class PlanarStopPIConfig(VelocityPIConfig):
    """Explicit2.1 mechanical acquisition; legacy configuration stays exact."""
    planar_stop_acquisition: bool = True

    def __post_init__(self):
        if self.planar_stop_acquisition is not True:
            raise ContractError('planar stop configuration requires its explicit2.1 selection')
        super().__post_init__()


def load_velocity_pi_config(path):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result:
                raise ContractError("velocity PI descriptor contains a duplicate JSON key: "+key)
            result[key]=value
        return result
    def invalid_constant(value):
        raise ContractError("velocity PI descriptor contains a nonfinite JSON constant: "+value)
    try:
        value=json.loads(Path(path).read_text(encoding="utf-8"),object_pairs_hook=unique,parse_constant=invalid_constant)
    except (OSError,ValueError,TypeError) as exc:
        raise ContractError("cannot read a velocity PI descriptor") from exc
    return VelocityPIConfig.from_dict(value)


def preview_speed(packet,current,config):
    """Sample current+preview from this packet, capped at its last legal state."""
    if not isinstance(packet,TrajectoryPacket) or not isinstance(config,VelocityPIConfig):
        raise ContractError("velocity preview requires a validated packet and frozen config")
    # Reuse the packet's episode/frame/time validation before any interpolation.
    packet.control_at(current)
    elapsed=current.world_elapsed_s-packet.source.world_elapsed_s
    horizon=(len(packet.states)-1)*packet.grid.step_s
    requested=elapsed+config.preview_seconds
    sampled=min(horizon,requested)
    if config.held_control_preview:
        held_index=packet.grid.control_index(packet.source,current.world_frame,current.world_elapsed_s)
        control_end=(held_index+1)*packet.grid.step_s
        sampled=min(sampled,control_end)
    if sampled < 0:
        raise ContractError("velocity preview precedes the current source-bound packet")
    index=min(len(packet.states)-2,int(math.floor(sampled/packet.grid.step_s)))
    fraction=(1. if sampled==horizon else
              min(1.,max(0.,(sampled-index*packet.grid.step_s)/packet.grid.step_s)))
    raw=(packet.states[-1][3] if sampled==horizon else
         (1-fraction)*packet.states[index][3]+fraction*packet.states[index+1][3])
    target=max(0.,finite(raw,"preview speed"))
    offset=sampled-elapsed
    audit={"requested_preview_seconds":config.preview_seconds,
        "available_horizon_seconds":max(0.,horizon-elapsed),"actual_preview_seconds":offset,
        "requested_world_elapsed_s":current.world_elapsed_s+config.preview_seconds,
        "sampled_world_elapsed_s":packet.source.world_elapsed_s+sampled,
        "requested_episode_time_s":current.episode_time_s+config.preview_seconds,
        "sampled_episode_time_s":packet.source.episode_time_s+sampled,
        "source":packet.source.__dict__.copy(),"current":current.__dict__.copy(),
        "lower_state_index":index,"upper_state_index":index+1,"fraction":fraction,
        "horizon_limited":requested>horizon,"speed_numerical_floor_applied":raw<0,
        "target_speed_mps":target,"extrapolated":False}
    if config.held_control_preview:
        audit.update(held_index=held_index,control_end_seconds=control_end,
            control_end_world_elapsed_s=packet.source.world_elapsed_s+control_end,
            control_end_episode_time_s=packet.source.episode_time_s+control_end,
            held_limited=min(horizon,requested)>control_end)
    return target,audit


def _acceleration_trim_step(config,*,error,old,dt,planned_acceleration_mps2,
                            aligned_acceleration_error_mps2,previous_signed_pedal):
    """Speed P plus an ACK-aligned acceleration-response trim, not speed I.

    The caller owns the two physical intervals and their matching ACKs. This
    pure function never treats the new planned acceleration as an observation,
    never reconstructs a missing residual, and returns only a proposed trim.
    Strong physical impulses remain in the audit; bounding their contribution
    to a discrete integrator does not classify them as invalid measurements.
    """
    planned_a=finite(planned_acceleration_mps2,"velocity PI1.7 held planned acceleration")
    previous=None if previous_signed_pedal is None else finite(previous_signed_pedal,
        "velocity PI1.7 previous acknowledged signed pedal")
    lower,upper=-config.brake_max,config.throttle_max
    # This is the follower's existing next-frame ACK precision, not extra
    # physical authority or a wider output range. Proposed outputs stay exact.
    ack_tolerance=1e-6
    if previous is not None and not lower-ack_tolerance<=previous<=upper+ack_tolerance:
        raise ContractError('velocity PI1.7 acknowledged pedal exceeds the declared pedal limits')
    available=aligned_acceleration_error_mps2 is not None
    if available and previous is None:
        raise ContractError('velocity PI1.7 acceleration evidence requires the previous acknowledged pedal')
    raw_innovation=(finite(aligned_acceleration_error_mps2,"aligned acknowledged acceleration error")
                    if available else None)
    innovation=(min(config.acceleration_innovation_limit_mps2,
        max(-config.acceleration_innovation_limit_mps2,raw_innovation)) if available else None)
    raw_increment=(finite(config.acceleration_trim_gain_per_mps2_s*raw_innovation*dt,
        "unbounded acceleration trim correction") if available else 0.)
    innovation_increment=(finite(config.acceleration_trim_gain_per_mps2_s*innovation*dt,
        "innovation-bounded acceleration trim correction") if available else 0.)
    correction_limit=finite(config.acceleration_trim_rate_limit_per_s*dt,
        "per-tick acceleration trim correction limit")
    increment=min(correction_limit,max(-correction_limit,innovation_increment))
    trial=min(config.integral_limit,max(-config.integral_limit,old+increment))
    proportional=finite(config.kp*error,"velocity PI1.7 speed proportional correction")
    feedforward_a=max(planned_a,0.) if config.traction_only_feedforward else planned_a
    feedforward=finite(config.acceleration_feedforward_gain*feedforward_a,
        "velocity PI1.7 current acceleration feedforward")
    unbounded=finite(proportional+feedforward+trial,"velocity PI1.7 proposed pedal")
    previous_saturated=(previous is not None and
        ((previous>=upper-ack_tolerance and increment>0.)
         or (previous<=lower+ack_tolerance and increment<0.)))
    requested_saturated=(unbounded>upper and increment>0.) or (unbounded<lower and increment<0.)
    antiwindup=previous_saturated or requested_saturated
    integral=old if antiwindup else trial
    raw=finite(proportional+feedforward+integral,"velocity PI1.7 pedal before saturation")
    pedal=min(upper,max(lower,raw))
    reason=('no_aligned_acceleration_observation' if not available else
        'acknowledged_pedal_saturation_antiwindup' if previous_saturated else
        'current_request_saturation_antiwindup' if requested_saturated else
        'aligned_acceleration_residual_update')
    audit={"error_mps":error,"proportional_normalized":proportional,
        "integral_before_normalized":old,"integral_trial_normalized":trial,
        "integral_after_normalized":integral,"integral_increment_normalized":integral-old,
        "integral_limit_active":trial!=old+increment,"conditional_antiwindup_active":antiwindup,
        "unsaturated_pedal":raw,"signed_pedal":pedal,"pedal_saturated":pedal!=raw,
        "throttle_max":upper,"brake_max":config.brake_max,
        "acceleration_feedforward_gain":config.acceleration_feedforward_gain,
        "feedforward_gain_units":"normalized_pedal_per_mps2",
        "held_planned_acceleration_mps2":planned_a,
        "acceleration_feedforward_normalized":feedforward,
        "acceleration_feedforward_applied":config.acceleration_feedforward_gain>0.,
        "output_bias_normalized":0.,"output_bias_applied":False,
        "velocity_error_integrated":False,"acknowledged_acceleration_trim":True,
        "acceleration_trim_update_reason":reason,"acceleration_feedback_available":available,
        "aligned_acceleration_error_mps2":raw_innovation,
        "acceleration_error_sign":"mean_acknowledged_planned_minus_measured",
        "acceleration_innovation_mps2":innovation,
        "acceleration_innovation_limited":available and innovation!=raw_innovation,
        "acceleration_trim_raw_correction_normalized":raw_increment,
        "acceleration_trim_innovation_correction_normalized":innovation_increment,
        "acceleration_trim_rate_limited":increment!=innovation_increment,
        "acceleration_trim_bounded_correction_normalized":increment,
        "acceleration_trim_gain_per_mps2_s":config.acceleration_trim_gain_per_mps2_s,
        "acceleration_innovation_limit_mps2":config.acceleration_innovation_limit_mps2,
        "acceleration_trim_rate_limit_per_s":config.acceleration_trim_rate_limit_per_s,
        "previous_acknowledged_signed_pedal":previous,
        "acknowledged_pedal_saturation_antiwindup":previous_saturated,
        "current_request_saturation_antiwindup":requested_saturated}
    if config.traction_only_feedforward:
        audit.update(traction_only_feedforward=True,
            acceleration_feedforward_input_mps2=feedforward_a,
            acceleration_feedforward_applied=config.acceleration_feedforward_gain>0. and planned_a>0.,
            negative_acceleration_control=_TRACTION_ONLY_SEMANTICS['negative_acceleration_control'])
    return integral,pedal,audit


def pi_step(config,*,error_mps,integral_before,dt_s,planned_acceleration_mps2=None,
            aligned_acceleration_error_mps2=None,previous_signed_pedal=None):
    """Return a proposed normalized integral and mutually exclusive signed pedal."""
    if not isinstance(config,VelocityPIConfig):
        raise ContractError("velocity PI requires its frozen configuration")
    error=finite(error_mps,"velocity PI speed error")
    old=finite(integral_before,"velocity PI normalized integral")
    dt=finite(dt_s,"velocity PI step")
    if not math.isclose(dt,.05,rel_tol=0,abs_tol=1e-12) or abs(old)>config.integral_limit+1e-12:
        raise ContractError("velocity PI requires20Hz and a bounded committed integral")
    if config.acknowledged_acceleration_trim:
        return _acceleration_trim_step(config,error=error,old=old,dt=dt,
            planned_acceleration_mps2=planned_acceleration_mps2,
            aligned_acceleration_error_mps2=aligned_acceleration_error_mps2,
            previous_signed_pedal=previous_signed_pedal)
    if aligned_acceleration_error_mps2 is not None or previous_signed_pedal is not None:
        raise ContractError('acceleration feedback arguments require the explicit1.7 algorithm')
    increment=config.ki*error*dt
    trial=min(config.integral_limit,max(-config.integral_limit,old+increment))
    proportional=config.kp*error
    with_feedforward=config.acceleration_feedforward_gain>0
    with_bias=config.output_bias>0
    if with_feedforward:
        planned_a=finite(planned_acceleration_mps2,"velocity PI held planned acceleration")
        feedforward=finite(config.acceleration_feedforward_gain*planned_a,"velocity PI normalized acceleration feedforward")
    # Keep the zero-gain arithmetic and audit byte-for-byte on the1.0 path.
    unbounded=finite(config.output_bias+proportional+trial+feedforward if with_bias else
                     proportional+trial+feedforward if with_feedforward else proportional+trial,
                     "velocity PI proposed pedal")
    lower,upper=-config.brake_max,config.throttle_max
    antiwindup=(unbounded>upper and increment>0) or (unbounded<lower and increment<0)
    integral=old if antiwindup else trial
    raw=finite(config.output_bias+proportional+integral+feedforward if with_bias else
               proportional+integral+feedforward if with_feedforward else proportional+integral,
               "velocity PI pedal before saturation")
    pedal=min(upper,max(lower,raw))
    audit={"error_mps":error,"proportional_normalized":proportional,
        "integral_before_normalized":old,"integral_trial_normalized":trial,
        "integral_after_normalized":integral,"integral_increment_normalized":increment,
        "integral_limit_active":trial!=old+increment,"conditional_antiwindup_active":antiwindup,
        "unsaturated_pedal":raw,"signed_pedal":pedal,"pedal_saturated":pedal!=raw,
        "throttle_max":upper,"brake_max":config.brake_max}
    if with_feedforward:
        audit.update(acceleration_feedforward_gain=config.acceleration_feedforward_gain,
            feedforward_gain_units="normalized_pedal_per_mps2",held_planned_acceleration_mps2=planned_a,
            acceleration_feedforward_normalized=feedforward,acceleration_feedforward_applied=True)
    if with_bias:
        audit.update(output_bias_normalized=config.output_bias,output_bias_units="normalized_pedal",output_bias_applied=True)
    return integral,pedal,audit
