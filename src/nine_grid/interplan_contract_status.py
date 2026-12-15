"""Current SDK registration facts, separate from candidate safety or permission.

Only the producer's source-bound observation can close a registration. Expiry
forbids a normal execution certificate without deleting the physical corridor
needed for minimum-risk braking/return. This module never grants a traffic gap,
changes a deadline, reconstructs geometry, or mutates its inputs.
"""
from __future__ import annotations

import math


_SCHEMA = 'interplan-temporary-borrowing-1'
# Keep the SDK's frozen registration fields; phase and numerical diagnostics
# are deliberately not part of this comparison.
_FROZEN_FIELDS = (
    'schema', 'maneuver_id', 'source_frame_id', 'source_time',
    'source_route_points', 'source_lane_ids', 'source_anchor_lane_id',
    'borrowed_lane_ids', 'entry_s', 'pass_s', 'return_s',
    'additional_same_direction_lane_ids', 'max_duration_s', 'body_margin_m',
    'max_lateral_m', 'side', 'lateral_extent_m',
)


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def registered_contract_status(scene, *, contract=None, require_source_bound=False):
    """Classify the immutable current SDK wrapper, never a mutable proposal.

    ``normal_execution_forbidden=False`` is not an execution or gap approval.
    Existing geometry, clock and candidate constraints remain mandatory. In
    strict mode an absent, stale or malformed observation raises ValueError;
    permissive callers receive an unverified, nonauthorizing status instead.
    A terminal old registration is checked before any proposed successor.
    """
    result = dict(source_frame_id=scene.frame_id, source_time=scene.time,
        kind='not_applicable', source_bound=False, maneuver_id=None,
        deadline_s=None, remaining_s=None, expired=False,
        terminal_confirmed=False, return_required=False,
        normal_execution_forbidden=False, retain_registered_geometry=False,
        reason='not_interplan')
    if scene.scenario != 'interplan':
        return result

    def invalid(reason):
        if require_source_bound:
            raise ValueError('Invalid current SDK borrowing observation: ' + reason)
        return dict(result, kind='unverified', normal_execution_forbidden=True,
            retain_registered_geometry=False, reason=reason)

    if not _finite_number(scene.time) or not isinstance(scene.frame_id, str) or not scene.frame_id:
        return invalid('invalid_scene_source')
    diagnostics = scene.diagnostics
    observed = diagnostics.get('interplan_borrowing_observed_state') if isinstance(diagnostics, dict) else None
    if observed is None and not require_source_bound:
        def borrowing_hint(value):
            return isinstance(value, dict) and (bool(value.get('registration'))
                or any(value.get(key) is True for key in
                       ('active', 'committed', 'already_committed', 'available')))
        values = [contract]
        if isinstance(diagnostics, dict):
            values.extend(diagnostics.get(key) for key in
                ('interplan_borrowing', 'interplan_borrowing_proposal'))
        if not any(borrowing_hint(value) for value in values):
            return dict(result, kind='unverified',
                reason='no_sdk_borrowing_observation_or_registration_hint')
    if (not isinstance(observed, dict) or observed.get('frame_id') != scene.frame_id
            or not _finite_number(observed.get('time'))
            or not math.isclose(observed['time'], scene.time, rel_tol=0., abs_tol=1e-8)
            or not isinstance(observed.get('state'), dict)):
        return invalid('current_source_bound_wrapper_missing_or_stale')
    result['source_bound'] = True
    state = observed['state']
    committed_contract = (isinstance(contract, dict)
        and (contract.get('already_committed') is True or contract.get('committed') is True))
    if not state:
        if committed_contract:
            return invalid('committed_contract_without_current_sdk_registration')
        return dict(result, kind='unregistered', reason='current_sdk_has_no_registration')

    registration = state.get('registration')
    if (not isinstance(registration, dict) or registration.get('schema') != _SCHEMA
            or not isinstance(registration.get('maneuver_id'), str) or not registration['maneuver_id']
            or not isinstance(registration.get('source_frame_id'), str) or not registration['source_frame_id']
            or registration['source_frame_id'].rsplit(':', 1)[0] != scene.frame_id.rsplit(':', 1)[0]
            or not _finite_number(registration.get('source_time'))
            or registration['source_time'] > scene.time
            or not _finite_number(registration.get('max_duration_s'))
            or not 0. < registration['max_duration_s'] <= 30.):
        return invalid('malformed_or_noncausal_sdk_registration')
    if 'maneuver_id' in state and state['maneuver_id'] != registration['maneuver_id']:
        return invalid('sdk_registration_identity_mismatch')
    deadline = registration['source_time'] + registration['max_duration_s']
    if not _finite_number(deadline):
        return invalid('nonfinite_registered_deadline')
    result.update(maneuver_id=registration['maneuver_id'], deadline_s=deadline,
        remaining_s=deadline-scene.time, expired=bool(scene.time > deadline))

    # These are the actual SDK's two terminal records. A candidate phase or
    # instantaneous body coverage cannot replace the observed completion hold.
    completed = (state.get('active') is False and state.get('phase') == 'completed'
        and state.get('observed_return_complete') is True
        and state.get('cancelled_before_borrow') is not True)
    cancelled = (state.get('active') is False and state.get('phase') == 'cancelled'
        and state.get('cancelled_before_borrow') is True
        and state.get('observed_return_complete') is False)
    if completed or cancelled:
        completion = state.get('completion_time')
        if not _finite_number(completion) or not registration['source_time'] <= completion <= scene.time:
            return invalid('invalid_sdk_terminal_time')
        return dict(result, kind='completed' if completed else 'cancelled_before_borrow',
            terminal_confirmed=True, reason='current_sdk_observed_terminal_registration')

    if (state.get('active') is not True or state.get('committed') is not True
            or state.get('registration_confirmed_by_sdk') is not True
            or state.get('observed_return_complete') is True
            or state.get('cancelled_before_borrow') is True
            or state.get('cancelled') is True or state.get('completed') is True
            or ('already_committed' in state and state['already_committed'] is not True)):
        return invalid('current_sdk_registration_not_active_and_confirmed')
    if (type(state.get('expired')) is not bool or state['expired'] != result['expired']
            or type(state.get('requires_return_or_brake')) is not bool
            or (result['expired'] and state['requires_return_or_brake'] is not True)):
        return invalid('inconsistent_sdk_expiry_or_return_flags')
    if committed_contract:
        current = contract.get('registration')
        if not isinstance(current, dict):
            return invalid('committed_contract_registration_missing')
        try:
            same = all(current.get(key) == registration.get(key) for key in _FROZEN_FIELDS)
        except (TypeError, ValueError):
            same = False
        if not same:
            return invalid('committed_contract_frozen_registration_mismatch')
    if result['expired']:
        return dict(result, kind='expired_return_required', return_required=True,
            normal_execution_forbidden=True, retain_registered_geometry=True,
            reason='registered_deadline_expired_without_observed_terminal_return')
    returning = state['requires_return_or_brake']
    return dict(result, kind='return_required' if returning else 'registered_current',
        return_required=returning, retain_registered_geometry=True,
        reason=('observed_return_required_before_original_deadline' if returning
                else 'unexpired_registration_is_not_an_execution_certificate'))
