"""Pure physical input-domain math; a descriptor alone certifies no controller.

The planned C2 envelope is a conservative subset of measured response regions.
Actual execution uses their union, so a harmless tracking difference inside
the independently checked union is not rejected by the extra planned shrink.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

from .contracts import ContractError, finite

DOMAIN_VERSION = "fail2drive-controller-response-domain-1.0"
ENVELOPE_POLICY = {"name": "c2_quintic_inner_union-1.0", "start_fraction": .75, "end_fraction": .9}


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_domain(domain):
    """Validate structural/physical consistency; source proof belongs to loader."""
    if (not isinstance(domain, Mapping) or set(domain) != {"schema_version", "regions", "envelope_policy", "response_evidence_sha256"}
            or domain["schema_version"] != DOMAIN_VERSION or domain["envelope_policy"] != ENVELOPE_POLICY
            or not _digest(domain["response_evidence_sha256"])):
        raise ContractError("unexpected controller response-domain descriptor or envelope policy")
    regions = domain["regions"]
    if not isinstance(regions, (tuple, list)) or len(regions) != 3:
        raise ContractError("controller response domain requires three independent speed/steering regions")
    last_speed, last_delta, names, digests = 0., math.inf, set(), set()
    for region in regions:
        if (not isinstance(region, Mapping) or set(region) != {"profile", "speed_max_mps", "steering_abs_max_rad",
                "planned_acceleration_min_mps2", "planned_acceleration_max_mps2", "journal_sha256"}
                or not isinstance(region["profile"], str) or not region["profile"] or region["profile"] in names
                or not _digest(region["journal_sha256"]) or region["journal_sha256"] in digests):
            raise ContractError("response regions require distinct profiles and sealed source hashes")
        speed, delta = finite(region["speed_max_mps"], "region speed"), finite(region["steering_abs_max_rad"], "region steering")
        lower = finite(region["planned_acceleration_min_mps2"], "region planned acceleration minimum")
        upper = finite(region["planned_acceleration_max_mps2"], "region planned acceleration maximum")
        if not last_speed < speed or not 0 < delta < min(last_delta, math.pi/2) or not lower < 0 < upper:
            raise ContractError("response speeds must increase, steering widths decrease, and measured acceleration straddle zero")
        last_speed, last_delta = speed, delta
        names.add(region["profile"]); digests.add(region["journal_sha256"])
    if .9*regions[0]["speed_max_mps"] >= .75*regions[1]["speed_max_mps"]:
        raise ContractError("measured regions leave no disjoint conservative envelope transition intervals")
    return domain


def numeric_control_envelope(domain):
    """Project authenticated provenance into the shared, authority-free view."""
    from nine_grid.control_envelope import VERSION
    domain = validate_domain(domain)
    keys = ("speed_max_mps", "steering_abs_max_rad", "planned_acceleration_min_mps2", "planned_acceleration_max_mps2")
    return {"schema_version": VERSION, "regions": [{key: region[key] for key in keys} for region in domain["regions"]],
        "transition_intervals_mps": [[.75*region["speed_max_mps"], .9*region["speed_max_mps"]]
                                     for region in domain["regions"][:-1]]}


def _envelope(speed_mps, domain):
    from nine_grid.control_envelope import ControlEnvelope
    return ControlEnvelope(numeric_control_envelope(domain)).evaluate(finite(speed_mps, "envelope speed"))


def steering_envelope(speed_mps, domain):
    """Planned delta bound for finite optimizer trials; speed bounds are separate."""
    return _envelope(speed_mps, domain)[0]


def steering_envelope_derivative(speed_mps, domain):
    """Analytic derivative d(delta_max)/dv; both end derivatives are zero."""
    return _envelope(speed_mps, domain)[1]


def actual_union_supports(speed_mps, steering_rad, domain):
    """Actual physical input membership in measured union, not planned shrink."""
    from nine_grid.control_envelope import ControlEnvelope, NUMERICAL_TOLERANCE
    return ControlEnvelope(numeric_control_envelope(domain)).union_supports(
        finite(speed_mps, "actual speed"), finite(steering_rad, "actual steering"),
        numerical_tolerance=NUMERICAL_TOLERANCE)
