"""SDK-independent contracts, compatible with Python 3.10 and 3.12.

Distances are metres, times seconds and core angles radians. No CARLA,
planner or numerical dependency is imported by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


WORKER_VERSION = "fail2drive-numeric-worker-3.0"


class ContractError(ValueError):
    """Invalid adapter input must be reported to the caller."""


def finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ContractError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ContractError(f"{name} must be a finite number")
    return result


def positive(value, name):
    value = finite(value, name)
    if value <= 0:
        raise ContractError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class FrameStamp:
    episode_id: str
    world_frame: int
    world_elapsed_s: float
    episode_start_elapsed_s: float

    def __post_init__(self):
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ContractError("episode_id is required")
        if type(self.world_frame) is not int or self.world_frame < 0:
            raise ContractError("world_frame must be a nonnegative integer")
        elapsed = finite(self.world_elapsed_s, "world_elapsed_s")
        start = finite(self.episode_start_elapsed_s, "episode_start_elapsed_s")
        if start < 0 or elapsed < start:
            raise ContractError("world time must not precede the episode origin")

    @property
    def frame_id(self):
        return f"{self.episode_id}:{self.world_frame}"

    @property
    def episode_time_s(self):
        return self.world_elapsed_s - self.episode_start_elapsed_s

    def require_sensor(self, name, world_frame, world_elapsed_s):
        """Require exact frame identity and matching timestamp, including RGB."""
        if type(world_frame) is not int or world_frame != self.world_frame:
            raise ContractError(f"{name}: sensor frame differs from the frozen world frame")
        timestamp = finite(world_elapsed_s, f"{name}.timestamp")
        if not math.isclose(timestamp, self.world_elapsed_s, rel_tol=0, abs_tol=1e-6):
            raise ContractError(f"{name}: sensor timestamp differs from the frozen world time")


@dataclass(frozen=True)
class VehicleGeometry:
    length_m: float
    width_m: float
    wheelbase_m: float
    rear_axle_to_center_m: float
    source: str

    def __post_init__(self):
        for name in ("length_m", "width_m", "wheelbase_m", "rear_axle_to_center_m"):
            positive(getattr(self, name), name)
        if not 0 < self.rear_axle_to_center_m < self.wheelbase_m:
            raise ContractError("geometric center must lie between the axles")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ContractError("actual vehicle geometry needs a recorded source")


@dataclass(frozen=True)
class TimeGrid:
    world_hz: int = 20
    replan_hz: int = 10
    mpc_hz: int = 10
    semantic_hz: int = 1
    horizon_steps: int = 30

    def __post_init__(self):
        for name in ("world_hz", "replan_hz", "mpc_hz", "semantic_hz", "horizon_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ContractError(f"{name} must be a positive integer")
        if self.replan_hz not in (1, 2, 10):
            raise ContractError("supported replanning rates are 1, 2 and 10 Hz")
        if (self.world_hz % self.mpc_hz or self.mpc_hz % self.replan_hz
                or self.replan_hz % self.semantic_hz):
            raise ContractError("world, MPC, replanning and semantic periods must align")
        if self.horizon_steps < max(2, self.controls_per_replan):
            raise ContractError("planning horizon is shorter than its execution prefix")

    @property
    def step_s(self):
        return 1 / self.mpc_hz

    @property
    def world_ticks_per_control(self):
        return self.world_hz // self.mpc_hz

    @property
    def controls_per_replan(self):
        return self.mpc_hz // self.replan_hz

    def control_index(self, source, world_frame, world_elapsed_s):
        """Index BEFORE next tick; segment k covers [k*dt,(k+1)*dt)."""
        if type(world_frame) is not int or world_frame < source.world_frame:
            raise ContractError("execution precedes its planning source")
        ticks = world_frame - source.world_frame
        expected = source.world_elapsed_s + ticks / self.world_hz
        actual = finite(world_elapsed_s, "execution.world_elapsed_s")
        if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6):
            raise ContractError("execution frame and simulation time disagree")
        index = ticks // self.world_ticks_per_control
        if index >= self.horizon_steps:
            raise ContractError("trajectory exhausted; repeating its last control is forbidden")
        return index
