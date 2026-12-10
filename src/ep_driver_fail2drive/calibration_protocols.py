"""Known finite actuator-test signals, never a paper planner or scene policy.

Only the standalone calibration owner uses these protocols. The trajectory
contract explicitly labels their outputs calibration_signal, unscored and
uncertified; from_core_plan rejects that label for planner results.
"""
from __future__ import annotations

import math
from .actuation_model import ActuationModel
from .calibration import ProbeSegment
from .contracts import ContractError, TimeGrid
from .execution_feedback import ExecutionFeedback
from .trajectory import TrajectoryPacket


def probe_segments():
    """At most29s at20Hz; stop accelerating on observed low-speed targets.

    The first real MKZ probe spent most of its weak, short launch below0.3m/s
    and reached both brakes too slowly to identify braking. Stronger bounded
    launches and a mild moving brake address that measured excitation deficit.
    """
    return (
        ProbeSegment("warmup", 20, 0., .5),
        ProbeSegment("stationary_left", 10, 0., .5, -.1),
        ProbeSegment("stationary_center", 10, 0., .5),
        ProbeSegment("stationary_right", 10, 0., .5, .1),
        ProbeSegment("stationary_center", 10, 0., .5),
        ProbeSegment("launch", 120, .5, 0., until_speed_mps=2.5),
        ProbeSegment("coast", 20, 0., 0.),
        ProbeSegment("drive", 60, .5, 0., until_speed_mps=2.5),
        ProbeSegment("service_brake", 100, 0., .005, until_speed_mps=.2),
        ProbeSegment("hold", 20, 0., .5),
        ProbeSegment("restart", 100, .5, 0., until_speed_mps=2.),
        ProbeSegment("final_brake", 80, 0., .15, until_speed_mps=.05),
        ProbeSegment("final_hold", 20, 0., .5),
    )


class TrackingSchedule:
    """Finite straight-line calibration targets with1/2/10Hz new packets.

    Each new packet begins at the measured pose/speed, and uses signed
    acceleration to approach the known test speed. This is a test-signal
    generator, not a road planner and not evidence of safe scene navigation.
    """
    tracking_steps = 300
    phases = ((0., 3., "launch"), (3., 5., "drive"), (5., 7., "service_brake"),
              (7., 8., "hold"), (8., 11., "restart"), (11., 13., "final_brake"),
              (13., 15., "final_hold"))

    def __init__(self, model, replan_hz=10):
        if not isinstance(model, ActuationModel) or model.range_max_speed_mps < 1.:
            raise ContractError("straight tracking calibration requires a speed range of at least1m/s")
        self.model, self.grid = model, TimeGrid(replan_hz=replan_hz)
        self._start = None
        self._packet = None
        self._last_tick = None
        self._last_identity = None
        self.phase = None
        self.target_speed_mps = None
        self.phase_elapsed_s = None

    def __call__(self, feedback):
        if not isinstance(feedback, ExecutionFeedback) or feedback.vehicle_type_id != self.model.vehicle_type_id:
            raise ContractError("calibration feedback does not match the actuator candidate")
        stamp = feedback.stamp
        identity = (stamp.episode_id, stamp.episode_start_elapsed_s, feedback.world_id, feedback.actor_id)
        if self._start is None:
            start = stamp.world_frame
        else:
            start = self._start
            if identity != self._last_identity or stamp.world_frame != self._last_tick+1:
                raise ContractError("tracking schedule needs consecutive feedback within one calibration session")
        elapsed_ticks = stamp.world_frame-start
        if not 0 <= elapsed_ticks < self.tracking_steps:
            raise ContractError("calibration tracking signal is exhausted")
        elapsed_s = elapsed_ticks/self.grid.world_hz
        phase = next(name for begin, end, name in self.phases if begin <= elapsed_s < end)
        phase_start = next(begin for begin, end, name in self.phases if name == phase)
        target = (min(1.5, .7*self.model.range_max_speed_mps) if phase in ("launch", "drive")
                  else min(1., .5*self.model.range_max_speed_mps) if phase == "restart" else 0.)
        replan_ticks = self.grid.world_hz//self.grid.replan_hz
        packet = self._packet
        if packet is None or elapsed_ticks % replan_ticks == 0:
            x, y = feedback.position_xy_m
            speed, heading = feedback.speed_mps, feedback.heading_rad
            states, controls = [(x, y, heading, speed)], []
            for _ in range(self.grid.horizon_steps):
                desired = min(1., max(-2., 2.*(target-speed))) if target else -min(2., speed/self.grid.step_s)
                acceleration = max(desired, -speed/self.grid.step_s)
                next_speed = max(0., speed+acceleration*self.grid.step_s)
                distance = .5*(speed+next_speed)*self.grid.step_s
                x, y = x+distance*math.cos(heading), y+distance*math.sin(heading)
                controls.append((acceleration, 0.))
                states.append((x, y, heading, next_speed))
                speed = next_speed
            packet = TrajectoryPacket(stamp, self.grid, states, controls, False, "calibration_signal")
        self._start, self._last_tick, self._last_identity = start, stamp.world_frame, identity
        self._packet, self.phase = packet, phase
        self.target_speed_mps, self.phase_elapsed_s = target, elapsed_s-phase_start
        return packet
