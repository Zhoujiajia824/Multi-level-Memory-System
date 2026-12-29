"""Track paper-planner controls with a candidate direct-pedal actuator map.

No route decision, obstacle policy or replacement trajectory is generated.
Commands are proposed without advancing the PI state, and committed only
after a matching next-world-frame VehicleControl observation. Calibration
candidates and synthetic maps are never reported as physically validated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

from .actuation_model import ActuationModel
from .composite_actuation import is_actuation_model
from .contracts import ContractError, FrameStamp, finite, positive
from .execution_feedback import ExecutionFeedback
from .observation import OBSERVATION_VERSION
from .trajectory import TrajectoryPacket

CONTROL_ACK_TOLERANCE = 1e-6


def _clip(value, lower, upper):
    return min(upper, max(lower, value))


@dataclass(frozen=True)
class FollowerConfig:
    speed_kp: float = .8
    speed_ki: float = .25
    integral_limit_mps2: float = 2.
    acceleration_min_mps2: float = -6.
    acceleration_max_mps2: float = 3.
    steering_abs_max_rad: float = .6
    stop_speed_mps: float = .05
    stop_hold_brake: float = .4
    stop_hold_release_speed_mps: float = .1
    acceleration_observer_tau_s: float = .25
    acceleration_bias_limit_mps2: float = 3.
    acceleration_observer_min_speed_mps: float = .02

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, finite(getattr(self, name), name))
        if self.speed_kp < 0 or self.speed_ki < 0:
            raise ContractError("tracking gains cannot be negative")
        positive(self.integral_limit_mps2, "integral_limit_mps2")
        if not self.acceleration_min_mps2 < 0 < self.acceleration_max_mps2:
            raise ContractError("physical acceleration limits must straddle zero")
        if not 0 < self.steering_abs_max_rad < math.pi/2 or self.stop_speed_mps < 0:
            raise ContractError("invalid steering or stationary-speed limit")
        if not 0 < self.stop_hold_brake <= 1:
            raise ContractError("stop_hold_brake must lie in (0,1]")
        if self.stop_hold_release_speed_mps < self.stop_speed_mps:
            raise ContractError("stop hold release speed must not be below its entry speed")
        positive(self.acceleration_observer_tau_s, "acceleration_observer_tau_s")
        positive(self.acceleration_bias_limit_mps2, "acceleration_bias_limit_mps2")
        positive(self.acceleration_observer_min_speed_mps, "acceleration_observer_min_speed_mps")


@dataclass(frozen=True)
class VehicleCommand:
    throttle: float
    brake: float
    steer: float
    hand_brake: bool = False
    reverse: bool = False
    manual_gear_shift: bool = False
    gear: int = 0

    def __post_init__(self):
        for name in ("throttle", "brake", "steer"):
            object.__setattr__(self, name, finite(getattr(self, name), name))
        if not 0 <= self.throttle <= 1 or not 0 <= self.brake <= 1 or abs(self.steer) > 1:
            raise ContractError("VehicleControl command exceeds normalized limits")
        if self.throttle > 0 and self.brake > 0:
            raise ContractError("simultaneous throttle and brake is not a supported command")
        if self.hand_brake is not False or self.reverse is not False or self.manual_gear_shift is not False:
            raise ContractError("this tracker uses forward automatic gears without handbrake")
        if type(self.gear) is not int or self.gear != 0:
            raise ContractError("gear is left to automatic transmission")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class _ControllerState:
    generation: int = 0
    integral_mps2: float = 0.
    last_stamp: FrameStamp | None = None
    last_plan_source: FrameStamp | None = None
    holding: bool = False
    acceleration_bias_mps2: float = 0.
    model_acceleration_history: tuple = ()
    previous_interval_velocity_xy_mps: tuple | None = None
    last_acknowledged_brake: float = 0.


@dataclass(frozen=True)
class _VelocityControllerState(_ControllerState):
    # A separate dataclass preserves the historical default state's exact
    # fields/asdict. Only the explicit normalized-pedal candidate owns this I.
    normalized_integral: float = 0.


@dataclass(frozen=True)
class _AccelerationTrimControllerState(_VelocityControllerState):
    # Only the explicit acceleration-feedback controller uses these fields.
    # Each target is committed with its source after actual next-frame ACK.
    planned_acceleration_history: tuple = ()
    last_signed_pedal: float = 0.


@dataclass(frozen=True)
class ControlProposal:
    command: VehicleCommand
    source: FrameStamp
    next_state: _ControllerState
    audit: dict


class TrajectoryFollower:
    """20Hz actuator loop; plan replacement does not reset the controller.

    FollowerConfig defaults are development tracking gains, not measured CARLA
    tuning. Formal deployment still requires independent physical validation.
    """

    def __init__(self, model, *, world_id, actor_id, world_hz=20, config=None, velocity_pi=None):
        if not is_actuation_model(model):
            raise ContractError("a declared actuator candidate is required")
        if type(world_id) is not int or world_id < 0 or type(actor_id) is not int or actor_id <= 0:
            raise ContractError("explicit world and vehicle identities are required")
        if type(world_hz) is not int or world_hz <= 0:
            raise ContractError("world_hz must be a positive integer")
        self.model, self.world_id, self.actor_id = model, world_id, actor_id
        self.world_hz, self.dt = world_hz, 1/world_hz
        self.config = config if config is not None else FollowerConfig()
        if not isinstance(self.config, FollowerConfig):
            raise ContractError("invalid follower configuration")
        if velocity_pi is not None:
            from .velocity_servo import VelocityPIConfig
            if not isinstance(velocity_pi,VelocityPIConfig) or world_hz!=20:
                raise ContractError("velocity PI requires its frozen configuration and20Hz physical updates")
            if self.config.stop_hold_brake>velocity_pi.brake_max:
                raise ContractError("velocity PI brake limit cannot be below the existing mechanical-hold command")
        self.velocity_pi = velocity_pi
        self._state = (_ControllerState() if velocity_pi is None else
            _AccelerationTrimControllerState() if getattr(velocity_pi,'acknowledged_acceleration_trim',False)
            else _VelocityControllerState())
        self._pending = None

    @property
    def state(self):
        return self._state

    @property
    def pending(self):
        return self._pending

    def _observe_acceleration_bias(self, feedback):
        """Observe model error without turning a planned stop into a policy.

        The center second difference is centred at the previous source. Its
        two intervals are paired with the two already acknowledged commands,
        never with the new command. Stop-floor impulses remain raw evidence
        but are outside this smooth-response observer's update domain.
        """
        state, cfg = self._state, self.config
        old = state.acceleration_bias_mps2
        audit = {"before_mps2": old, "after_mps2": old, "updated": False,
                 "method": "acknowledged_two_interval_center_acceleration_residual"}
        if (len(state.model_acceleration_history) != 2 or state.previous_interval_velocity_xy_mps is None
                or state.last_stamp is None):
            audit["reason"] = "acknowledged_history_warmup"
            return old, audit
        if not math.isclose(feedback.acceleration_time_s, state.last_stamp.episode_time_s,
                            rel_tol=0, abs_tol=1e-6):
            raise ContractError("acceleration observer is not bound to the previous acknowledged source")
        recent = feedback.motion_interval.velocity_xy_mps
        velocity = tuple(.5*(a+b) for a, b in zip(recent, state.previous_interval_velocity_xy_mps))
        speed = math.hypot(*velocity)
        if min(speed, feedback.observed_interval_forward_speed_mps) < cfg.acceleration_observer_min_speed_mps:
            audit["reason"] = "stationary_or_stop_boundary"
            return old, audit
        measured = finite(sum(a*v for a, v in zip(feedback.acceleration_xy_mps2, velocity))/speed,
                          "observer_measured_tangential_acceleration")
        predicted = .5*sum(state.model_acceleration_history)
        audit.update(measured_mps2=measured, predicted_mps2=predicted,
                     acceleration_time_s=feedback.acceleration_time_s)
        if not cfg.acceleration_min_mps2-2. <= measured <= cfg.acceleration_max_mps2+2.:
            audit["reason"] = "nonlinear_motion_impulse_outside_observer_domain"
            return old, audit
        residual = _clip(measured-predicted, -cfg.acceleration_bias_limit_mps2, cfg.acceleration_bias_limit_mps2)
        gain = 1.-math.exp(-self.dt/cfg.acceleration_observer_tau_s)
        bias = _clip(old+gain*(residual-old), -cfg.acceleration_bias_limit_mps2, cfg.acceleration_bias_limit_mps2)
        audit.update(after_mps2=bias, updated=True, residual_mps2=residual)
        return bias, audit

    def propose(self, packet, feedback):
        if self._pending is not None:
            raise ContractError("the previous command still needs a next-frame receipt")
        if not isinstance(packet, TrajectoryPacket) or not isinstance(feedback, ExecutionFeedback):
            raise ContractError("validated trajectory and center feedback are required")
        from .execution_feedback import METHOD
        from .velocity_servo import FORWARD_MOTION_REFERENCE
        projected=self.velocity_pi is not None and self.velocity_pi.forward_velocity_projection
        if feedback.method!=(FORWARD_MOTION_REFERENCE if projected else METHOD):
            raise ContractError('feedback method differs from the explicitly selected execution controller')
        if self.velocity_pi is not None and self.velocity_pi.planar_stop_acquisition:
            from .execution_feedback import PlanarStopExecutionFeedback
            if not isinstance(feedback,PlanarStopExecutionFeedback):
                raise ContractError('planar mechanical stop acquisition requires source-bound three-pose evidence')
        if (feedback.world_id != self.world_id or feedback.actor_id != self.actor_id
                or feedback.vehicle_type_id != self.model.vehicle_type_id):
            raise ContractError("feedback differs from the actuator model's vehicle/session")
        if packet.grid.world_hz != self.world_hz:
            raise ContractError("trajectory and actuator world clocks differ")
        stamp, previous = feedback.stamp, self._state.last_stamp
        if previous is not None and (
                stamp.episode_id != previous.episode_id
                or stamp.episode_start_elapsed_s != previous.episode_start_elapsed_s
                or stamp.world_frame != previous.world_frame+1
                or not math.isclose(stamp.world_elapsed_s-previous.world_elapsed_s, self.dt,
                                    rel_tol=0, abs_tol=1e-6)):
            raise ContractError("actuator updates must use consecutive frames of one episode")
        if (self._state.last_plan_source is not None
                and packet.source.world_frame < self._state.last_plan_source.world_frame):
            raise ContractError("an older planning source cannot replace a newer trajectory")
        if feedback.observed_interval_forward_speed_mps < -.1:
            raise ContractError("reverse motion is outside the forward-only execution contract")
        acceleration, delta = packet.control_at(stamp)
        cfg = self.config
        if (acceleration < cfg.acceleration_min_mps2-1e-8
                or acceleration > cfg.acceleration_max_mps2+1e-8
                or abs(delta) > cfg.steering_abs_max_rad+1e-8):
            raise ContractError("planned physical control exceeds the configured execution limits")
        index = packet.grid.control_index(packet.source, stamp.world_frame, stamp.world_elapsed_s)
        tick_offset = (stamp.world_frame-packet.source.world_frame) % packet.grid.world_ticks_per_control
        fraction = tick_offset/packet.grid.world_ticks_per_control
        next_fraction = (tick_offset+1)/packet.grid.world_ticks_per_control
        v0, v1 = packet.states[index][3], packet.states[index+1][3]
        raw_reference = (1-fraction)*v0+fraction*v1
        raw_next_reference = (1-next_fraction)*v0+next_fraction*v1
        reference, next_reference = max(0., raw_reference), max(0., raw_next_reference)
        error = finite(reference-feedback.speed_mps, "speed_error")
        # Replanning anchors the first state to measured creep. The current
        # segment can still explicitly end at zero; its half-tick reference
        # must not release an already established zero-speed hold.
        segment_stop_speed = max(0., packet.states[index+1][3])
        stop_intent = segment_stop_speed <= 1e-8 and acceleration <= 0
        hold_latched = self._state.holding and abs(feedback.observed_interval_forward_speed_mps) <= cfg.stop_hold_release_speed_mps
        acknowledged_brake_capture = (self._state.last_acknowledged_brake > 0.
            and feedback.speed_mps <= cfg.stop_hold_release_speed_mps)
        holding = stop_intent and (feedback.speed_mps <= cfg.stop_speed_mps or hold_latched or acknowledged_brake_capture)
        if self.velocity_pi is not None:
            return self._propose_velocity(packet,feedback,acceleration=acceleration,delta=delta,index=index,
                reference=reference,next_reference=next_reference,raw_reference=raw_reference,
                raw_next_reference=raw_next_reference,segment_stop_speed=segment_stop_speed,
                hold_latched=hold_latched,acknowledged_brake_capture=acknowledged_brake_capture,holding=holding)
        integral_before = self._state.integral_mps2
        launch_release = (not holding and feedback.speed_mps <= cfg.stop_speed_mps
                          and (acceleration > 0 or next_reference > 1e-8) and integral_before < 0)
        integral_base = 0. if launch_release else integral_before
        bias, bias_audit = self._observe_acceleration_bias(feedback)
        if holding or (feedback.speed_mps <= cfg.stop_speed_mps and (acceleration > 0 or next_reference > 1e-8)):
            bias = 0.
            bias_audit.update(after_mps2=0., reset_for_stationary_intent=True)
        if holding:
            integral, requested = 0., acceleration
            # A mechanical hold follows explicit zero-speed trajectory intent.
            self.model.acceleration(feedback.speed_mps, -cfg.stop_hold_brake)
            command = VehicleCommand(0., cfg.stop_hold_brake, 0.)
            pedal_info = {"pedal": -cfg.stop_hold_brake, "saturated": False,
                          "achievable_acceleration_mps2": None, "coast_acceleration_mps2": None}
            antiwindup = False
        else:
            integral = _clip(finite(integral_base+cfg.speed_ki*error*self.dt, "tracking_integral"),
                             -cfg.integral_limit_mps2, cfg.integral_limit_mps2)
            requested = finite(acceleration+cfg.speed_kp*error+integral, "requested_acceleration")
            bounded = _clip(requested, cfg.acceleration_min_mps2, cfg.acceleration_max_mps2)
            pedal_info = self.model.inverse_acceleration(feedback.speed_mps, bounded-bias)
            antiwindup = error*(requested-(pedal_info["achievable_acceleration_mps2"]+bias)) > 1e-10
            if antiwindup:
                integral = integral_base
                requested = finite(acceleration+cfg.speed_kp*error+integral, "requested_acceleration")
                bounded = _clip(requested, cfg.acceleration_min_mps2, cfg.acceleration_max_mps2)
                pedal_info = self.model.inverse_acceleration(feedback.speed_mps, bounded-bias)
            pedal = pedal_info["pedal"]
            command = VehicleCommand(max(0., pedal), max(0., -pedal), 0.)
        steer_info = self.model.steering_command(feedback.speed_mps, delta)
        command = VehicleCommand(command.throttle, command.brake, steer_info["steer"])
        audit = {
            "control_frame": asdict(stamp), "plan_source": asdict(packet.source), "segment_index": index,
            "planned_acceleration_mps2": acceleration, "planned_steering_rad": delta,
            "reference_speed_mps": reference, "next_tick_reference_speed_mps": next_reference,
            "speed_numerical_floor_applied": raw_reference < 0 or raw_next_reference < 0,
            "feedback": asdict(feedback), "speed_error_mps": error,
            "integral_before_mps2": integral_before, "integral_after_mps2": integral,
            "acceleration_bias_observer": bias_audit,
            "model_request_acceleration_mps2": None if holding else bounded-bias,
            "requested_acceleration_mps2": requested,
            "acceleration_limit_active": requested < cfg.acceleration_min_mps2 or requested > cfg.acceleration_max_mps2,
            "pedal_mapping": pedal_info, "steering_mapping": steer_info,
            "antiwindup_active": antiwindup, "stop_hold": holding,
            "segment_end_reference_speed_mps": segment_stop_speed,
            "stop_hold_latched": holding and hold_latched,
            "stop_hold_acknowledged_brake_capture": holding and acknowledged_brake_capture,
            "last_acknowledged_brake": self._state.last_acknowledged_brake,
            "integrator_released_for_launch": launch_release, "command": command.to_dict(),
            "execution_mode": packet.execution_mode,
            "calibration_id": self.model.calibration_id, "calibration_provenance": self.model.provenance,
            "actuation_calibrated": False, "physical_response_verified": False,
        }
        model_history = (() if holding else
                         (*self._state.model_acceleration_history[-1:], pedal_info["achievable_acceleration_mps2"]))
        proposal = ControlProposal(command, stamp, _ControllerState(
            self._state.generation+1, integral, stamp, packet.source, holding, bias,
            model_history, feedback.motion_interval.velocity_xy_mps), audit)
        self._pending = proposal
        return proposal

    def _planned_stop_completion_witness(self,packet,feedback,*,index,acceleration,holding):
        """Recognize a measured early completion of this packet's planned stop.

        A positive-speed plateau or any acceleration before zero is a distinct
        continuation task, so it cannot be captured as an already completed
        stop. No future command is applied and no packet is changed.
        """
        cfg=self.config
        witness={"activated":False,"plan_source":asdict(packet.source),"current":asdict(feedback.stamp),
            "held_index":index,"current_acceleration_mps2":acceleration,
            "last_acknowledged_brake":self._state.last_acknowledged_brake,
            "feedback_speed_mps":feedback.speed_mps,"stop_speed_mps":cfg.stop_speed_mps,
            "acknowledged_brake_capture_speed_mps":cfg.stop_hold_release_speed_mps,
            "planned_zero_speed_threshold_mps":1e-8,"prefix":[],
            "requires_strict_deceleration_before_zero":True}
        capture_speed=feedback.speed_mps
        if self.velocity_pi.planar_stop_acquisition:
            # A stop task can acquire traction hold while the sprung body is
            # still pitching. This separate, same-source geometric proof keeps
            # the current XY lever and its yaw motion; it never replaces the
            # center speed used by MPC or by the dynamic pedal feedback.
            motion=feedback.mechanical_stop_motion
            # This is an additional acquisition witness. A rocking-induced
            # derivative at the new anchor cannot veto an original legal
            # center capture, including on the frame after we apply hold.
            capture_speed=min(feedback.speed_mps,motion.speed_mps)
            witness.update(mechanical_stop_motion=asdict(motion),
                mechanical_capture_speed_mps=motion.speed_mps,
                mechanical_capture_method=motion.method,
                original_center_feedback_speed_mps=feedback.speed_mps,
                capture_motion_policy='original_center_capture_or_supplemental_planar_motion',
                effective_capture_speed_mps=capture_speed,
                effective_capture_motion=('original_center' if feedback.speed_mps<=motion.speed_mps
                    else 'supplemental_planar_anchor'),
                whole_body_stillness_claimed=False,
                dynamic_PI_and_MPC_motion_reference_unchanged=True)
        if holding:
            witness['reason']='existing_zero_endpoint_hold';return witness
        if acceleration>=0:
            witness['reason']='current_control_is_not_deceleration';return witness
        if self._state.last_acknowledged_brake<=0:
            witness['reason']='no_acknowledged_braking';return witness
        if capture_speed>cfg.stop_speed_mps and capture_speed>cfg.stop_hold_release_speed_mps:
            witness['reason']='not_near_stop';return witness
        witness['near_stop_threshold_applied_mps']=(cfg.stop_speed_mps if capture_speed<=cfg.stop_speed_mps
            else cfg.stop_hold_release_speed_mps)
        previous=packet.states[index][3]
        for control_index in range(index,len(packet.controls)):
            planned_a=packet.controls[control_index][0]
            speed=packet.states[control_index+1][3]
            witness['prefix'].append({"control_index":control_index,"acceleration_mps2":planned_a,
                "start_speed_mps":previous,"end_speed_mps":speed})
            if planned_a>=0 or speed>=previous:
                witness['reason']='positive_acceleration_or_positive_speed_plateau_before_stop';return witness
            if speed<=1e-8:
                zero_time=(control_index+1)*packet.grid.step_s
                witness.update(activated=True,reason='acknowledged_planned_stop_already_reached',
                    zero_state_index=control_index+1,zero_world_elapsed_s=packet.source.world_elapsed_s+zero_time,
                    zero_episode_time_s=packet.source.episode_time_s+zero_time,monotone_prefix=True,
                    strict_deceleration_prefix=True)
                if self.velocity_pi.planar_stop_acquisition and capture_speed<feedback.speed_mps:
                    witness['reason']='acknowledged_planned_stop_mechanical_capture'
                return witness
            previous=speed
        witness['reason']='no_planned_zero_on_decelerating_prefix'
        return witness

    def _acknowledged_acceleration_error(self,feedback):
        """Compare like-time center acceleration with already executed targets.

        A second pose difference is centred on the previous physical sample.
        It spans two motion intervals, so compare the mean of the two targets
        actually ACKed over those intervals, never the new planned target.
        The raw measured response is retained even during large over/undershoot.
        """
        history=self._state.planned_acceleration_history
        audit={'method':'two_acknowledged_targets_minus_same_center_two_interval_acceleration',
            'updated':False,'feedback_source':asdict(feedback.stamp),
            'measurement_time_s':feedback.acceleration_time_s,'target_evidence':[
                {'source':asdict(source),'planned_acceleration_mps2':value} for source,value in history]}
        if len(history)!=2 or self._state.previous_interval_velocity_xy_mps is None:
            audit['reason']='two_acknowledged_motion_intervals_required_after_start_or_hold'
            return None,audit
        first,second=history
        if (second[0]!=self._state.last_stamp or
                first[0].world_frame+1!=second[0].world_frame or
                second[0].world_frame+1!=feedback.stamp.world_frame or
                not math.isclose(feedback.acceleration_time_s,second[0].episode_time_s,rel_tol=0,abs_tol=1e-6)):
            raise ContractError('acceleration feedback is not aligned to both acknowledged control intervals')
        recent=feedback.motion_interval.velocity_xy_mps
        velocity=tuple(.5*(x+y) for x,y in zip(recent,self._state.previous_interval_velocity_xy_mps))
        speed=math.hypot(*velocity)
        # At a launch with no movement, zero observed acceleration is useful
        # evidence of insufficient pedal. Do not wait for motion to learn it.
        direction=(tuple(v/speed for v in velocity) if speed>1e-6 else
                   (math.cos(feedback.heading_rad),math.sin(feedback.heading_rad)))
        measured=finite(sum(a*d for a,d in zip(feedback.acceleration_xy_mps2,direction)),
                        'acknowledged measured center tangential acceleration')
        expected=.5*(first[1]+second[1])
        error=finite(expected-measured,'acknowledged acceleration tracking error')
        audit.update(updated=True,reason='time_aligned_actual_response',
            measured_acceleration_mps2=measured,mean_acknowledged_target_mps2=expected,
            raw_tracking_error_mps2=error,midpoint_speed_mps=speed,
            direction='midpoint_center_motion' if speed>1e-6 else 'stationary_body_forward',
            prior_acknowledged_signed_pedal=self._state.last_signed_pedal)
        return error,audit

    def _propose_velocity(self,packet,feedback,*,acceleration,delta,index,reference,next_reference,
                          raw_reference,raw_next_reference,segment_stop_speed,hold_latched,
                          acknowledged_brake_capture,holding):
        """Opt-in PI follows this packet's future speed, never the nominal inverse."""
        from .velocity_servo import preview_speed,pi_step
        if self.velocity_pi.planned_stop_completion:
            completion=self._planned_stop_completion_witness(packet,feedback,index=index,
                acceleration=acceleration,holding=holding)
            holding=holding or completion['activated']
        target,preview = preview_speed(packet,feedback.stamp,self.velocity_pi)
        before = self._state.normalized_integral
        acceleration_trim=getattr(self.velocity_pi,'acknowledged_acceleration_trim',False)
        if acceleration_trim:
            launch_release=False
        elif self.velocity_pi.continuous_deceleration_integral:
            launch_release=(not holding and feedback.speed_mps<=self.config.stop_speed_mps
                            and acceleration>0 and target>feedback.speed_mps and before<0)
        else:
            launch_release=(not holding and feedback.speed_mps<=self.config.stop_speed_mps
                            and (acceleration>0 or next_reference>1e-8) and before<0)
        base=0. if launch_release else before
        if holding:
            integral,pedal = 0.,-self.config.stop_hold_brake
            pi_audit={"error_mps":target-feedback.speed_mps,"proportional_normalized":None,
                "integral_before_normalized":before,"integral_after_normalized":integral,
                "signed_pedal":pedal,"pedal_saturated":False,"conditional_antiwindup_active":False,
                "mechanical_hold_preserves_existing_zero_endpoint_semantics":True}
        else:
            trim_arguments={}
            if acceleration_trim:
                aligned_error,aligned_evidence=self._acknowledged_acceleration_error(feedback)
                trim_arguments={'aligned_acceleration_error_mps2':aligned_error,
                                'previous_signed_pedal':self._state.last_signed_pedal}
            integral,pedal,pi_audit = pi_step(self.velocity_pi,error_mps=target-feedback.speed_mps,
                                            integral_before=base,dt_s=self.dt,planned_acceleration_mps2=acceleration,
                                            **trim_arguments)
            if acceleration_trim:pi_audit['acknowledged_acceleration_feedback']=aligned_evidence
        if holding and self.velocity_pi.acceleration_feedforward_gain>0:
            pi_audit.update(acceleration_feedforward_gain=self.velocity_pi.acceleration_feedforward_gain,
                feedforward_gain_units="normalized_pedal_per_mps2",held_planned_acceleration_mps2=acceleration,
                acceleration_feedforward_normalized=0.,acceleration_feedforward_applied=False)
        if holding and self.velocity_pi.output_bias>0:
            pi_audit.update(output_bias_normalized=0.,output_bias_units="normalized_pedal",output_bias_applied=False)
        pi_audit.update(integral_before_normalized=before,integral_base_normalized=base,
                        integrator_released_for_launch=launch_release)
        if self.velocity_pi.planned_stop_completion:
            pi_audit['planned_stop_completion']=completion
        if self.velocity_pi.continuous_deceleration_integral and not acceleration_trim:
            from .velocity_servo import POSITIVE_LAUNCH_RELEASE,INTEGRAL_CONTINUITY_VERSION
            reason=('existing_explicit_zero_endpoint_hold' if holding else 'no_negative_integral' if before>=0 else
                'not_low_speed' if feedback.speed_mps>self.config.stop_speed_mps else
                'preserve_nonpositive_held_acceleration' if acceleration<=0 else
                'preserve_without_positive_preview_error' if target<=feedback.speed_mps else
                'release_for_positive_acceleration_and_positive_preview_error')
            pi_audit.update(launch_integral_release_policy=POSITIVE_LAUNCH_RELEASE,
                integral_policy_version=INTEGRAL_CONTINUITY_VERSION,launch_integral_release_reason=reason)
        steer_info = self.model.steering_command(feedback.speed_mps,delta)
        command = VehicleCommand(max(0.,pedal),max(0.,-pedal),steer_info["steer"])
        audit={"control_frame":asdict(feedback.stamp),"plan_source":asdict(packet.source),"segment_index":index,
            "planned_acceleration_mps2":acceleration,"planned_steering_rad":delta,
            "reference_speed_mps":reference,"next_tick_reference_speed_mps":next_reference,
            "speed_numerical_floor_applied":raw_reference<0 or raw_next_reference<0,
            "feedback":asdict(feedback),"speed_error_mps":target-feedback.speed_mps,
            "integral_before_mps2":None,"integral_after_mps2":None,
            "acceleration_bias_observer":{"method":"not_used_by_velocity_preview_pi","updated":False,
                "before_mps2":None,"after_mps2":None},
            "model_request_acceleration_mps2":None,"requested_acceleration_mps2":None,
            "acceleration_limit_active":None,
            "pedal_mapping":{"pedal":pedal,"saturated":pi_audit["pedal_saturated"],
                "achievable_acceleration_mps2":None,"coast_acceleration_mps2":None,
                "method":"normalized_velocity_preview_pi;nominal_inverse_not_used"},
            "steering_mapping":steer_info,"antiwindup_active":pi_audit["conditional_antiwindup_active"],
            "stop_hold":holding,"segment_end_reference_speed_mps":segment_stop_speed,
            "stop_hold_latched":holding and hold_latched,
            "stop_hold_acknowledged_brake_capture":holding and acknowledged_brake_capture,
            "last_acknowledged_brake":self._state.last_acknowledged_brake,
            "integrator_released_for_launch":launch_release,"command":command.to_dict(),
            "execution_mode":packet.execution_mode,
            "calibration_id":self.model.calibration_id,"calibration_provenance":self.model.provenance,
            "actuation_calibrated":False,"physical_response_verified":False,
            "execution_controller":self.velocity_pi.to_dict(),"execution_controller_sha256":self.velocity_pi.sha256,
            "velocity_pi":{"preview":preview,**pi_audit}}
        state_arguments={}
        if acceleration_trim:
            state_arguments={'planned_acceleration_history':(() if holding else
                (*self._state.planned_acceleration_history[-1:],(feedback.stamp,acceleration))),
                'last_signed_pedal':pedal}
            audit['pedal_mapping']['method']='acknowledged_acceleration_trim_plus_source_bound_one_tick_velocity_feedback'
            if holding:
                audit['velocity_pi']['acknowledged_acceleration_feedback']={
                    'updated':False,'reason':'explicit_planned_stop_hold_clears_dynamic_target_history'}
        state_type=_AccelerationTrimControllerState if acceleration_trim else _VelocityControllerState
        next_state=state_type(generation=self._state.generation+1,last_stamp=feedback.stamp,
            last_plan_source=packet.source,holding=holding,
            previous_interval_velocity_xy_mps=feedback.motion_interval.velocity_xy_mps,normalized_integral=integral,
            **state_arguments)
        proposal=ControlProposal(command,feedback.stamp,next_state,audit)
        self._pending=proposal
        return proposal

    def acknowledge(self, proposal, observation):
        """Commit PI history only after a matching actual next-frame control."""
        if proposal is not self._pending or proposal is None:
            raise ContractError("command proposal is missing, obsolete or belongs to another follower")
        try:
            if observation["schema_version"] != OBSERVATION_VERSION:
                raise ContractError("unexpected control receipt schema")
            stamp = FrameStamp(**observation["source"])
            vehicle = observation["vehicle"]
            if (observation["world"]["id"] != self.world_id or vehicle["id"] != self.actor_id
                    or vehicle["type_id"] != self.model.vehicle_type_id):
                raise ContractError("control receipt belongs to another vehicle or world")
            before = proposal.source
            if (stamp.episode_id != before.episode_id
                    or stamp.episode_start_elapsed_s != before.episode_start_elapsed_s
                    or stamp.world_frame != before.world_frame+1
                    or not math.isclose(stamp.world_elapsed_s-before.world_elapsed_s, self.dt,
                                        rel_tol=0, abs_tol=1e-6)):
                raise ContractError("control receipt is not the expected next physical frame")
            actual = vehicle["reported_control"]
            expected = proposal.command.to_dict()
            for key in ("throttle", "brake", "steer"):
                if not math.isclose(finite(actual[key], "reported_control."+key), expected[key],
                                    rel_tol=0, abs_tol=CONTROL_ACK_TOLERANCE):
                    raise ContractError("actual applied control differs from the proposed command")
            for key in ("hand_brake", "reverse", "manual_gear_shift"):
                if actual[key] is not expected[key]:
                    raise ContractError("actual transmission/handbrake mode differs from the command")
            wheel_angles = vehicle.get("physical_wheel_steer_angle_deg")
            if wheel_angles is not None:
                if set(wheel_angles) != {"front_left", "front_right", "rear_left", "rear_right"}:
                    raise ContractError("physical wheel-angle receipt is incomplete")
                wheel_angles = {key: finite(value, "physical_wheel_angle."+key)
                                for key, value in wheel_angles.items()}
            receipt = {"applied_control_match": True, "receipt_source": asdict(stamp),
                       "reported_control": dict(actual), "physical_wheel_steer_angle_deg": wheel_angles,
                       "physical_response_verified": False}
        except (KeyError, TypeError, AttributeError) as exc:
            raise ContractError("control receipt has missing or malformed fields") from exc
        acknowledged_state={}
        if isinstance(proposal.next_state,_AccelerationTrimControllerState):
            acknowledged_state['last_signed_pedal']=finite(actual['throttle']-actual['brake'],
                'actual acknowledged signed pedal')
        self._state = replace(proposal.next_state, last_acknowledged_brake=finite(actual["brake"], "acknowledged brake"),
                              **acknowledged_state)
        self._pending = None
        return receipt
