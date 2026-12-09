"""Track paper-planner controls with a candidate direct-pedal actuator map.

No route decision, obstacle policy or replacement trajectory is generated.
Commands are proposed without advancing the PI state, and committed only
after a matching next-world-frame VehicleControl observation. Calibration
candidates and synthetic maps are never reported as physically validated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from .actuation_model import ActuationModel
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

    def __init__(self, model, *, world_id, actor_id, world_hz=20, config=None):
        if not isinstance(model, ActuationModel):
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
        self._state = _ControllerState()
        self._pending = None

    @property
    def state(self):
        return self._state

    @property
    def pending(self):
        return self._pending

    def propose(self, packet, feedback):
        if self._pending is not None:
            raise ContractError("the previous command still needs a next-frame receipt")
        if not isinstance(packet, TrajectoryPacket) or not isinstance(feedback, ExecutionFeedback):
            raise ContractError("validated trajectory and center feedback are required")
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
        if (feedback.velocity_xy_mps[0]*math.cos(feedback.heading_rad)
                + feedback.velocity_xy_mps[1]*math.sin(feedback.heading_rad)) < -.1:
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
        holding = next_reference <= 1e-8 and acceleration <= 0 and feedback.speed_mps <= cfg.stop_speed_mps
        integral_before = self._state.integral_mps2
        launch_release = (not holding and feedback.speed_mps <= cfg.stop_speed_mps
                          and (acceleration > 0 or next_reference > 1e-8) and integral_before < 0)
        integral_base = 0. if launch_release else integral_before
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
            pedal_info = self.model.inverse_acceleration(feedback.speed_mps, bounded)
            antiwindup = error*(requested-pedal_info["achievable_acceleration_mps2"]) > 1e-10
            if antiwindup:
                integral = integral_base
                requested = finite(acceleration+cfg.speed_kp*error+integral, "requested_acceleration")
                bounded = _clip(requested, cfg.acceleration_min_mps2, cfg.acceleration_max_mps2)
                pedal_info = self.model.inverse_acceleration(feedback.speed_mps, bounded)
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
            "requested_acceleration_mps2": requested,
            "acceleration_limit_active": requested < cfg.acceleration_min_mps2 or requested > cfg.acceleration_max_mps2,
            "pedal_mapping": pedal_info, "steering_mapping": steer_info,
            "antiwindup_active": antiwindup, "stop_hold": holding,
            "integrator_released_for_launch": launch_release, "command": command.to_dict(),
            "safety_feasible": packet.safety_feasible, "execution_mode": packet.execution_mode,
            "calibration_id": self.model.calibration_id, "calibration_provenance": self.model.provenance,
            "actuation_calibrated": False, "physical_response_verified": False,
        }
        proposal = ControlProposal(command, stamp, _ControllerState(
            self._state.generation+1, integral, stamp, packet.source, holding), audit)
        self._pending = proposal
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
        self._state, self._pending = proposal.next_state, None
        return receipt
