"""Read-only optional SDK physics configuration, separate from identity hashes."""
from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
import math
import hashlib
import json

from .contracts import ContractError


def _missing(reason, error=None):
    value = {"available": False, "reason": reason}
    if error is not None:
        value["error_type"] = type(error).__name__
    return value


def _attribute(value, name):
    try:
        item = getattr(value, name)
    except AttributeError:
        return None, _missing("attribute_not_exposed")
    except Exception as exc:
        return None, _missing("attribute_read_failed", exc)
    if callable(item):
        return None, _missing("callable_is_not_a_configuration_value")
    return item, None


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return _missing("value_is_not_a_number")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        return _missing("numeric_conversion_failed", exc)
    if not math.isfinite(number):
        return _missing("nonfinite_configuration_value")
    return {"available": True, "value": number}


def _scalar(value, name, *, boolean=False):
    item, unavailable = _attribute(value, name)
    if unavailable is not None:
        return unavailable
    if boolean:
        return {"available": True, "value": item} if type(item) is bool else _missing("value_is_not_a_boolean")
    return _number(item)


def _items(value, name, *, maximum=64):
    item, unavailable = _attribute(value, name)
    if unavailable is not None:
        return None, unavailable
    if isinstance(item, (str, bytes, dict)):
        return None, _missing("value_is_not_an_sdk_sequence")
    try:
        iterator = iter(item)
        rows = []
        for index, element in enumerate(iterator):
            if index >= maximum:
                return None, _missing("configuration_sequence_exceeds_diagnostic_bound")
            rows.append(element)
    except Exception as exc:
        return None, _missing("configuration_sequence_unavailable", exc)
    return rows, None


def _curve(value, name):
    points, unavailable = _items(value, name, maximum=256)
    if unavailable is not None:
        return unavailable
    rows = []
    for point in points:
        if isinstance(point, Sequence) and not isinstance(point, (str, bytes)) and len(point) == 2:
            rows.append({"x": _number(point[0]), "y": _number(point[1])})
        else:
            rows.append({"x": _scalar(point, "x"), "y": _scalar(point, "y")})
    return {"available": True, "points": rows}


def capture_vehicle_physics_diagnostic(vehicle):
    """Read exactly one public physics getter; never set/tick or assume fields."""
    result = {"schema_version": "fail2drive-optional-full-physics-diagnostic-1.0",
        "source": "CARLA.Vehicle.get_physics_control",
        "capture_stage": "after_owned_vehicle_spawn_before_setup_physical_ticks",
        "purpose": "diagnostic_configuration_only;not_vehicle_fingerprint_or_response_certificate",
        "values_policy": "public SDK primitive values retained without rescaling or writing physics",
        "available": False,
        "vehicle_id": None, "vehicle_type_id": None,
        "units": {"mass": "kg", "wheel.radius": "cm", "wheel.max_brake_torque": "N*m",
            "wheel.max_handbrake_torque": "N*m", "wheel.max_steer_angle": "deg",
            "max_rpm": "rpm", "torque_curve": "SDK raw x,y (engine rpm, torque N*m)",
            "steering_curve": "SDK raw x,y; speed axis not rescaled"}}
    identity, _ = _attribute(vehicle, "id")
    kind, _ = _attribute(vehicle, "type_id")
    if type(identity) is int:
        result["vehicle_id"] = identity
    if isinstance(kind, str):
        result["vehicle_type_id"] = kind
    try:
        getter = getattr(vehicle, "get_physics_control")
    except AttributeError:
        result["unavailable"] = _missing("public_physics_getter_not_exposed")
        return result
    except Exception as exc:
        result["unavailable"] = _missing("public_physics_getter_unavailable", exc)
        return result
    if not callable(getter):
        result["unavailable"] = _missing("public_physics_getter_is_not_callable")
        return result
    try:
        physics = getter()
    except Exception as exc:
        result["unavailable"] = _missing("public_physics_getter_failed", exc)
        return result
    if physics is None or callable(physics):
        result["unavailable"] = _missing("public_physics_getter_returned_no_configuration")
        return result
    result["available"] = True
    result["scalars"] = {name: _scalar(physics, name) for name in (
        "mass", "drag_coefficient", "moi", "max_rpm", "damping_rate_full_throttle",
        "damping_rate_zero_throttle_clutch_engaged", "damping_rate_zero_throttle_clutch_disengaged",
        "gear_switch_time", "clutch_strength", "final_ratio")}
    result["flags"] = {name: _scalar(physics, name, boolean=True)
                        for name in ("use_gear_autobox", "use_sweep_wheel_collision")}
    result["torque_curve"] = _curve(physics, "torque_curve")
    result["steering_curve"] = _curve(physics, "steering_curve")
    wheels, unavailable = _items(physics, "wheels")
    result["wheels"] = unavailable if unavailable is not None else {"available": True, "items": [
        {"index": index, "configuration": {name: _scalar(wheel, name) for name in (
            "radius", "max_brake_torque", "max_handbrake_torque", "max_steer_angle", "damping_rate",
            "tire_friction", "lat_stiff_max_load", "lat_stiff_value", "long_stiff_value")}}
        for index, wheel in enumerate(wheels)]}
    gears, unavailable = _items(physics, "forward_gears")
    result["forward_gears"] = unavailable if unavailable is not None else {"available": True, "items": [
        {"index": index, "configuration": {name: _scalar(gear, name) for name in ("ratio", "up_ratio", "down_ratio")}}
        for index, gear in enumerate(gears)]}
    return result


def canonical_physics_configuration(diagnostic):
    """Canonical observed values only; unknowns are listed, never guessed."""
    if (not isinstance(diagnostic, dict) or diagnostic.get("schema_version") != "fail2drive-optional-full-physics-diagnostic-1.0"
            or diagnostic.get("available") is not True):
        raise ContractError("runtime controller requires an available public physics configuration diagnostic")
    values, unavailable = {}, []
    def walk(node, path):
        if isinstance(node, dict):
            if node.get("available") is False:
                unavailable.append(path)
                return
            if node.get("available") is True and "value" in node:
                item = node["value"]
                if type(item) is not bool and (not isinstance(item, Real) or not math.isfinite(item)):
                    raise ContractError("public physics diagnostic contains a non-primitive/nonfinite value")
                values[path] = item if type(item) is bool else float(item)
                return
            for key, item in sorted(node.items()):
                if key not in ("available", "reason", "error_type"):
                    walk(item, path+"."+key)
        elif isinstance(node, list):
            values[path+".length"] = len(node)
            for index, item in enumerate(node):
                walk(item, path+"["+str(index)+"]")
        elif isinstance(node, Real) and not isinstance(node, bool) and math.isfinite(node):
            values[path] = float(node)
        else:
            raise ContractError("unexpected public physics configuration structure")
    for name in ("scalars", "flags", "torque_curve", "steering_curve", "wheels", "forward_gears"):
        if name not in diagnostic:
            unavailable.append(name)
        else:
            walk(diagnostic[name], name)
    if not values:
        raise ContractError("public physics configuration has no known primitive values")
    payload = {"schema_version": "fail2drive-known-physics-configuration-1.0", "known_values": values}
    return {**payload, "known_configuration_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "known_field_count": len(values), "unavailable_fields": sorted(set(unavailable)),
        "matching_scope": "observed_public_configuration_values_only;unknown_fields_not_claimed_matched"}


def verify_runtime_full_physics(release, diagnostic):
    expected = release.get("full_physics_configuration")
    actual = canonical_physics_configuration(diagnostic)
    if not isinstance(expected, dict) or not isinstance(expected.get("known_values"), dict):
        raise ContractError("controller release has no authenticated known physics configuration")
    changed = [key for key, value in expected["known_values"].items()
               if key not in actual["known_values"] or actual["known_values"][key] != value]
    if changed:
        raise ContractError("runtime public physics configuration differs from the measured controller: "+", ".join(changed[:8]))
    return {"verified": True, "expected_known_configuration_sha256": expected["known_configuration_sha256"],
        "actual_known_configuration_sha256": actual["known_configuration_sha256"],
        "matched_known_field_count": len(expected["known_values"]),
        "source_unavailable_fields_not_claimed_matched": expected.get("unavailable_fields", []),
        "actual_unavailable_fields": actual["unavailable_fields"],
        "newly_observed_fields_not_source_certified": sorted(set(actual["known_values"])-set(expected["known_values"])),
        "matching_scope": actual["matching_scope"]}
