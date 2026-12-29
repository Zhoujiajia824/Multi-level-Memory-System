"""Explicit candidate actuator maps; no simulator access or driving decisions.

Signed pedal u is throttle for u>=0 and brake for u<0. Acceleration includes
the measured coasting term, so a small negative acceleration need not imply
braking. Steering gains map physical left-positive radians to CARLA's
right-positive normalized command. These maps are not physical validation.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, fields
import math

from .contracts import ContractError, finite

ACTUATION_MODEL_VERSION = "fail2drive-actuation-model-2.0"
_CURVES = ("speed_knots_mps", "coast_acceleration_mps2", "throttle_gain_mps2", "brake_gain_mps2",
           "steering_left_rad_per_unit", "steering_right_rad_per_unit")


def _curve(values, name):
    try:
        return tuple(finite(value, name) for value in values)
    except TypeError as exc:
        raise ContractError(f"{name} must be a finite numeric sequence") from exc


@dataclass(frozen=True)
class ActuationModel:
    calibration_id: str
    vehicle_type_id: str
    speed_knots_mps: tuple
    coast_acceleration_mps2: tuple
    throttle_gain_mps2: tuple
    brake_gain_mps2: tuple
    steering_left_rad_per_unit: tuple | None
    steering_right_rad_per_unit: tuple | None
    provenance: str
    steering_scope: str = "full_candidate"

    def __post_init__(self):
        for name in ("calibration_id", "vehicle_type_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ContractError(f"{name} is required")
        if self.provenance not in ("synthetic_fixture", "candidate_from_measurements", "measurement_nominal_unverified"):
            raise ContractError("actuator maps must be identified as synthetic or measurement candidates")
        if self.steering_scope not in ("full_candidate", "straight_only"):
            raise ContractError("unexpected steering calibration scope")
        for name in _CURVES[:4]:
            object.__setattr__(self, name, _curve(getattr(self, name), name))
        if self.steering_scope == "straight_only":
            if any(getattr(self, name) is not None for name in _CURVES[4:]):
                raise ContractError("straight-only candidates cannot contain invented steering gains")
        else:
            for name in _CURVES[4:]:
                object.__setattr__(self, name, _curve(getattr(self, name), name))
        speeds = self.speed_knots_mps
        if len(speeds) < 2 or speeds[0] != 0 or any(b <= a for a, b in zip(speeds, speeds[1:])):
            raise ContractError("speed knots must start at zero and increase strictly, with at least two knots")
        if any(len(getattr(self, name)) != len(speeds) for name in _CURVES if getattr(self, name) is not None):
            raise ContractError("all actuator curves must have one value per speed knot")
        if any(value <= 0 for name in ("throttle_gain_mps2", "brake_gain_mps2") for value in getattr(self, name)):
            raise ContractError("throttle and brake acceleration gains must be positive")
        if any(not 0 < value < math.pi / 2 for name in _CURVES[4:]
               for value in (getattr(self, name) or ())):
            raise ContractError("steering gains must lie strictly between zero and pi/2 radians per command unit")
        for coast, throttle, brake in zip(self.coast_acceleration_mps2, self.throttle_gain_mps2,
                                          self.brake_gain_mps2):
            finite(coast + throttle, "maximum_model_acceleration")
            finite(coast - brake, "minimum_model_acceleration")

    @property
    def range_max_speed_mps(self):
        return self.speed_knots_mps[-1]

    def _parameters(self, speed):
        speed = finite(speed, "speed")
        if not 0 <= speed <= self.range_max_speed_mps:
            raise ContractError("speed is outside the actuator map; extrapolation is not allowed")
        index = min(bisect_right(self.speed_knots_mps, speed) - 1, len(self.speed_knots_mps) - 2)
        fraction = (speed - self.speed_knots_mps[index]) / (
            self.speed_knots_mps[index + 1] - self.speed_knots_mps[index])
        # Weighted endpoints avoid overflow in a+(b-a)*t for opposite-sign b,a.
        return tuple(None if getattr(self, name) is None else
                     finite((1 - fraction) * getattr(self, name)[index]
                            + fraction * getattr(self, name)[index + 1], name) for name in _CURVES[1:])

    def acceleration(self, speed, pedal):
        """Candidate net acceleration, including coasting, for signed pedal [-1,1]."""
        coast, throttle_gain, brake_gain, _, _ = self._parameters(speed)
        pedal = finite(pedal, "pedal")
        if not -1 <= pedal <= 1:
            raise ContractError("signed pedal must lie in [-1,1]")
        gain = throttle_gain if pedal >= 0 else brake_gain
        return finite(coast + gain * pedal, "model_acceleration")

    def inverse_acceleration(self, speed, acceleration):
        """Invert the candidate map; saturation is explicit, never hidden."""
        coast, throttle_gain, brake_gain, _, _ = self._parameters(speed)
        requested = finite(acceleration, "requested_acceleration")
        lower, upper = coast - brake_gain, coast + throttle_gain
        if requested >= upper:
            pedal, saturated = 1., requested > upper
        elif requested <= lower:
            pedal, saturated = -1., requested < lower
        else:
            pedal = finite((requested - coast) / (throttle_gain if requested >= coast else brake_gain),
                           "inverse_signed_pedal")
            saturated = False
        return {"pedal": pedal, "achievable_acceleration_mps2": self.acceleration(speed, pedal),
                "saturated": saturated, "coast_acceleration_mps2": coast}

    def steering_command(self, speed, delta_core_left_rad):
        """Invert speed/direction-specific gain, preserving physical/normalized units."""
        _, _, _, left_gain, right_gain = self._parameters(speed)
        requested = finite(delta_core_left_rad, "delta_core_left_rad")
        if self.steering_scope == "straight_only":
            if requested != 0:
                raise ContractError("moving steering has not been calibrated; only exact zero is supported")
            return {"steer": 0., "achievable_steering_rad": 0., "saturated": False}
        gain = left_gain if requested >= 0 else right_gain
        magnitude = min(abs(requested), gain)
        unit = magnitude / gain
        sign = 1. if requested >= 0 else -1.
        return {"steer": -sign * unit, "achievable_steering_rad": sign * magnitude,
                "saturated": abs(requested) > gain}

    def to_dict(self):
        result = {"schema_version": ACTUATION_MODEL_VERSION}
        result.update({field.name: getattr(self, field.name) for field in fields(self)})
        for name in _CURVES:
            result[name] = None if result[name] is None else list(result[name])
        return result

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or value.get("schema_version") != ACTUATION_MODEL_VERSION:
            raise ContractError("unexpected actuator model schema")
        names = {field.name for field in fields(cls)}
        if set(value) != names | {"schema_version"}:
            raise ContractError("actuator model has missing or unexpected fields")
        try:
            return cls(**{name: value[name] for name in names})
        except TypeError as exc:
            raise ContractError("actuator model fields are malformed") from exc
