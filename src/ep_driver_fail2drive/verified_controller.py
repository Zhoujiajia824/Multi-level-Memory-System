"""A response-bounded controller wrapper; static nominal fit stays unverified.

Only the sealed-source release loader may authorize this object for an agent.
Construction or a numeric domain descriptor alone is not a certificate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json

from nine_grid.control_envelope import ControlEnvelope, NUMERICAL_TOLERANCE
from .actuation_model import ActuationModel
from .contracts import ContractError, finite
from .controller_domain import numeric_control_envelope, validate_domain
from .steering_mapping import SteeringLookup

VERSION = "fail2drive-verified-nominal-controller-model-1.0"


@dataclass(frozen=True, init=False)
class VerifiedNominalControllerModel:
    longitudinal: ActuationModel
    steering: SteeringLookup
    _domain_json: str = field(repr=False)
    _envelope: ControlEnvelope = field(repr=False, compare=False)

    def __init__(self, longitudinal, steering, response_domain):
        if (not isinstance(longitudinal, ActuationModel) or longitudinal.provenance != "measurement_nominal_unverified"
                or not isinstance(steering, SteeringLookup)
                or steering.value["source_fingerprint"]["type_id"] != longitudinal.vehicle_type_id):
            raise ContractError("verified controller requires the original nominal map and compatible measured steering lookup")
        validate_domain(response_domain)
        envelope = ControlEnvelope(numeric_control_envelope(response_domain))
        if envelope.speed_max_mps > longitudinal.range_max_speed_mps:
            raise ContractError("response region exceeds the nominal map's actual measured speed support")
        object.__setattr__(self, "longitudinal", longitudinal)
        object.__setattr__(self, "steering", steering)
        object.__setattr__(self, "_domain_json", json.dumps(response_domain, sort_keys=True, separators=(",", ":"), allow_nan=False))
        object.__setattr__(self, "_envelope", envelope)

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
        return "independent_response_union_with_unverified_static_nominal"

    @property
    def allow_unverified_speed(self):
        return False

    @property
    def response_domain(self):
        return json.loads(self._domain_json)

    @property
    def control_envelope(self):
        return self._envelope.to_dict()

    @property
    def range_max_speed_mps(self):
        return self.longitudinal.range_max_speed_mps

    def acceleration(self, speed, pedal):
        return self.longitudinal.acceleration(speed, pedal)

    def inverse_acceleration(self, speed, acceleration):
        return self.longitudinal.inverse_acceleration(speed, acceleration)

    def steering_command(self, speed, delta_core_left_rad):
        speed, delta = finite(speed, "controller actual speed"), finite(delta_core_left_rad, "controller physical steering")
        if not self._envelope.union_supports(speed, delta, numerical_tolerance=NUMERICAL_TOLERANCE):
            raise ContractError("actual speed/steering lies outside the independently checked controller response union")
        result = self.steering.steering_command(speed, delta, allow_unverified_speed=True)
        result.update(calibration_speed_test_opt_in=False, independent_closed_loop_region_supported=True,
            controller_response_evidence_sha256=self.response_domain["response_evidence_sha256"],
            planned_steering_envelope_rad=self._envelope.evaluate(speed)[0],
            actual_support_policy="measured_union;planned_inner_envelope_is_not_an_extra_actual_guard",
            numerical_control_qualification_tolerance=NUMERICAL_TOLERANCE,
            nominal_static_fit_passed=False)
        return result

    def to_dict(self):
        return {"schema_version": VERSION, "longitudinal": self.longitudinal.to_dict(),
            "steering": self.steering.to_dict(), "response_domain": self.response_domain,
            "allow_unverified_speed": False, "nominal_static_fit_passed": False,
            "numerical_control_qualification_tolerance": NUMERICAL_TOLERANCE}
