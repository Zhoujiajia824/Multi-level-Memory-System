"""Compose independently measured pedal and nonlinear steering candidates.

This does not change the paper trajectory. Unobserved steering speeds are
available only to an explicitly owned calibration or a separately revalidated
response region; the lookup's extrapolation evidence is always retained.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from .actuation_model import ActuationModel
from .contracts import ContractError, finite
if TYPE_CHECKING:
    from .steering_mapping import SteeringLookup

VERSION = "fail2drive-composite-actuation-1.0"


@dataclass(frozen=True)
class CompositeActuationModel:
    longitudinal: ActuationModel
    steering: SteeringLookup
    allow_unverified_speed: bool = False
    validated_steering_domain: dict | None = None

    def __post_init__(self):
        from .steering_mapping import SteeringLookup
        if not isinstance(self.longitudinal, ActuationModel) or not isinstance(self.steering, SteeringLookup):
            raise ContractError("composition requires explicit measured pedal and steering maps")
        owned_nominal = (self.longitudinal.provenance == "measurement_nominal_unverified"
                         and self.allow_unverified_speed is True and self.validated_steering_domain is None)
        if self.longitudinal.provenance != "candidate_from_measurements" and not owned_nominal:
            raise ContractError("a measured longitudinal candidate is required")
        if self.steering.value["source_fingerprint"]["type_id"] != self.vehicle_type_id:
            raise ContractError("steering and pedal maps refer to different vehicle blueprints")
        if type(self.allow_unverified_speed) is not bool:
            raise ContractError("unverified steering speed testing requires an explicit boolean")
        domain = self.validated_steering_domain
        if domain is not None:
            if (set(domain) != {"speed_max_mps", "steering_abs_max_rad", "response_evidence_sha256"}
                    or not 0 < finite(domain["speed_max_mps"], "validated speed") <= self.range_max_speed_mps
                    or not 0 < finite(domain["steering_abs_max_rad"], "validated steering") < 1.5707963267948966
                    or not isinstance(domain["response_evidence_sha256"], str)
                    or len(domain["response_evidence_sha256"]) != 64):
                raise ContractError("a finite bounded response region and sealed evidence hash are required")

    @property
    def calibration_id(self):
        return self.longitudinal.calibration_id+"|"+self.steering.value["calibration_id"]

    @property
    def vehicle_type_id(self):
        return self.longitudinal.vehicle_type_id

    @property
    def provenance(self):
        return self.longitudinal.provenance

    @property
    def steering_scope(self):
        return "nonlinear_measured_candidate"

    @property
    def range_max_speed_mps(self):
        return self.longitudinal.range_max_speed_mps

    def acceleration(self, speed, pedal):
        return self.longitudinal.acceleration(speed, pedal)

    def inverse_acceleration(self, speed, acceleration):
        return self.longitudinal.inverse_acceleration(speed, acceleration)

    def steering_command(self, speed, delta_core_left_rad):
        speed = finite(speed, "steering speed")
        target = finite(delta_core_left_rad, "steering target")
        domain = self.validated_steering_domain
        response_supported = bool(domain is not None and 0 <= speed <= domain["speed_max_mps"]
                                  and abs(target) <= domain["steering_abs_max_rad"]+1e-10)
        result = self.steering.steering_command(speed, target,
                    allow_unverified_speed=self.allow_unverified_speed or response_supported)
        result.update(calibration_speed_test_opt_in=self.allow_unverified_speed,
                      independent_closed_loop_region_supported=response_supported)
        return result

    def to_dict(self):
        return {"schema_version": VERSION, "longitudinal": self.longitudinal.to_dict(),
                "steering": self.steering.to_dict(), "allow_unverified_speed": self.allow_unverified_speed,
                "validated_steering_domain": self.validated_steering_domain}

    @classmethod
    def from_dict(cls, value, *, calibration_owner=False):
        from .steering_mapping import SteeringLookup
        if (not isinstance(value, dict) or value.get("schema_version") != VERSION
                or set(value) != {"schema_version", "longitudinal", "steering", "allow_unverified_speed", "validated_steering_domain"}):
            raise ContractError("unexpected composite actuator schema")
        if value["allow_unverified_speed"] and not calibration_owner:
            raise ContractError("a calibration speed opt-in cannot be loaded as runtime verification")
        return cls(ActuationModel.from_dict(value["longitudinal"]), SteeringLookup.from_dict(value["steering"]),
                   value["allow_unverified_speed"], value["validated_steering_domain"])


def is_actuation_model(value):
    from .verified_controller import VerifiedNominalControllerModel
    from .runtime_profile import NativePhysicsActuationModel
    return isinstance(value, (ActuationModel, CompositeActuationModel, VerifiedNominalControllerModel,
                              NativePhysicsActuationModel))
