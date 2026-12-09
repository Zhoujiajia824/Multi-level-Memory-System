"""Causal geometric-center feedback from measured frozen poses only.

SDK velocity/acceleration are deliberately not used: their measurement point
has not been established. Three-point backward velocity estimates the current
sample; its second-difference acceleration refers to the previous sample. The
derivatives are measurements with numerical error, not a physical calibration.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from .contracts import ContractError, FrameStamp, finite, positive
from .observation import OBSERVATION_VERSION
from .spatial import rigid_matrix, transform_point, vector3

METHOD = "three_point_backward_center_pose"


def _xy(value, name):
    try:
        result = tuple(finite(x, name) for x in value)
    except TypeError as exc:
        raise ContractError(f"{name} must contain two components") from exc
    if len(result) != 2:
        raise ContractError(f"{name} must contain two components")
    return result


@dataclass(frozen=True)
class ExecutionFeedback:
    stamp: FrameStamp
    world_id: int
    actor_id: int
    vehicle_type_id: str
    position_xy_m: tuple
    heading_rad: float
    speed_mps: float
    velocity_xy_mps: tuple
    acceleration_xy_mps2: tuple
    acceleration_time_s: float
    method: str = METHOD

    def __post_init__(self):
        if not isinstance(self.stamp, FrameStamp):
            raise ContractError("execution feedback requires a validated source stamp")
        if type(self.world_id) is not int or self.world_id < 0:
            raise ContractError("world_id must be a nonnegative integer")
        if type(self.actor_id) is not int or self.actor_id <= 0:
            raise ContractError("actor_id must be a positive integer")
        if not isinstance(self.vehicle_type_id, str) or not self.vehicle_type_id.startswith("vehicle."):
            raise ContractError("execution feedback requires a vehicle type identity")
        for name in ("position_xy_m", "velocity_xy_mps", "acceleration_xy_mps2"):
            object.__setattr__(self, name, _xy(getattr(self, name), name))
        for name in ("heading_rad", "speed_mps", "acceleration_time_s"):
            object.__setattr__(self, name, finite(getattr(self, name), name))
        if self.speed_mps < 0 or not math.isclose(
                self.speed_mps, math.hypot(*self.velocity_xy_mps), rel_tol=0, abs_tol=1e-8):
            raise ContractError("speed must equal the geometric-center velocity norm")
        if not 0 <= self.acceleration_time_s <= self.stamp.episode_time_s:
            raise ContractError("acceleration measurement time must lie within the current episode history")
        if self.method != METHOD:
            raise ContractError("unexpected execution feedback method")

    @property
    def velocity_time_s(self):
        return self.stamp.episode_time_s

    @property
    def acceleration_latency_s(self):
        return self.stamp.episode_time_s - self.acceleration_time_s


@dataclass(frozen=True)
class _PoseSample:
    stamp: FrameStamp
    identity: tuple
    geometry: tuple
    position: tuple
    heading: float


def _sample(observation, step_s):
    if not isinstance(observation, Mapping) or observation.get("schema_version") != OBSERVATION_VERSION:
        raise ContractError("execution feedback requires the current vehicle observation schema")
    try:
        stamp = FrameStamp(**observation["source"])
        world, vehicle = observation["world"], observation["vehicle"]
        world_id, actor_id, vehicle_type = world["id"], vehicle["id"], vehicle["type_id"]
        if type(world_id) is not int or world_id < 0 or type(actor_id) is not int or actor_id <= 0:
            raise ContractError("world/vehicle identity is invalid")
        if not isinstance(vehicle_type, str) or not vehicle_type.startswith("vehicle."):
            raise ContractError("feedback observations must identify a vehicle")
        map_name = world["map"]
        if not isinstance(map_name, str) or not map_name.strip():
            raise ContractError("map identity is required")
        delta = positive(world["settings"]["fixed_delta_seconds"], "fixed_delta_seconds")
        if not math.isclose(delta, step_s, rel_tol=0, abs_tol=1e-12):
            raise ContractError("feedback world step differs from the configured control step")
        if "snapshot_delta_seconds" in world and not math.isclose(
                finite(world["snapshot_delta_seconds"], "snapshot_delta_seconds"), step_s,
                rel_tol=0, abs_tol=1e-6):
            raise ContractError("snapshot step differs from the configured control step")
        matrix = rigid_matrix(vehicle["pose"]["matrix"])
        if math.hypot(matrix[0][0], matrix[1][0]) < 1e-6:
            raise ContractError("vehicle forward direction has no valid planar projection")
        box = vehicle["bounding_box"]
        center = vector3(box["center_actor_m"], "box.center_actor_m")
        extent = vector3(box["extent_m"], "box.extent_m")
        if any(x <= 0 for x in extent):
            raise ContractError("box extents must be positive")
        rotation = tuple(finite(box["rotation_deg"][key], "box.rotation")
                         for key in ("pitch", "yaw", "roll"))
        center_world = transform_point(matrix, center)
        identity = (stamp.episode_id, stamp.episode_start_elapsed_s,
                    world_id, map_name, actor_id, vehicle_type)
        return _PoseSample(stamp, identity, center + extent + rotation,
                           (center_world[0], -center_world[1]),
                           finite(-math.atan2(matrix[1][0], matrix[0][0]), "center.heading"))
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ContractError("feedback observation has missing or malformed fields") from exc


class CausalFeedback:
    """Retain at most three consecutive value snapshots; invalid updates are atomic."""

    def __init__(self, world_hz=20):
        if type(world_hz) is not int or world_hz <= 0:
            raise ContractError("world_hz must be a positive integer")
        self.world_hz = world_hz
        self.step_s = positive(1 / positive(world_hz, "world_hz"), "control_step_s")
        positive(self.step_s**2, "squared_control_step_s")
        self._history = ()

    @property
    def history_size(self):
        return len(self._history)

    @property
    def last_stamp(self):
        return self._history[-1].stamp if self._history else None

    def reset(self):
        """Explicit session reset; changing identities never resets implicitly."""
        self._history = ()

    def update(self, observation):
        current = _sample(observation, self.step_s)
        if self._history:
            previous = self._history[-1]
            if current.identity != previous.identity:
                raise ContractError("feedback cannot mix episodes, world epochs, maps or vehicles")
            if any(abs(a - b) > 1e-8 for a, b in zip(current.geometry, previous.geometry)):
                raise ContractError("vehicle geometry changed within the feedback session")
            if current.stamp.world_frame != previous.stamp.world_frame + 1 or not math.isclose(
                    current.stamp.world_elapsed_s - previous.stamp.world_elapsed_s,
                    self.step_s, rel_tol=0, abs_tol=min(1e-6, self.step_s*1e-4)):
                raise ContractError("feedback requires consecutive frames at the configured cadence")
        history = (*self._history[-2:], current)
        feedback = None
        if len(history) == 3:
            oldest, previous, current = history
            # Subtract nearby positions before differencing: avoid large-map
            # cancellation from forming 3*p_current - 4*p_previous + p_oldest.
            recent = _xy(tuple(current.position[i] - previous.position[i] for i in range(2)), "recent_displacement")
            older = _xy(tuple(previous.position[i] - oldest.position[i] for i in range(2)), "older_displacement")
            velocity = _xy(tuple((3*recent[i] - older[i]) / (2*self.step_s) for i in range(2)),
                           "estimated_center_velocity")
            acceleration = _xy(tuple((recent[i] - older[i]) / self.step_s**2 for i in range(2)),
                               "estimated_center_acceleration")
            feedback = ExecutionFeedback(
                current.stamp, current.identity[2], current.identity[4], current.identity[5],
                current.position, current.heading, finite(math.hypot(*velocity), "center_speed"),
                velocity, acceleration, current.stamp.episode_time_s-self.step_s)
        # Nothing above modifies history. Malformed input or derivative overflow
        # therefore cannot consume a frame or corrupt a later valid update.
        self._history = history
        return feedback
