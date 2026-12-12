"""Candidate-relative following eligibility; physical collision checks stay separate.

Only an observed stationary blocker can leave the longitudinal following
channel. A moving lead keeps its original eligibility even when a candidate
tries to move aside. Geometry is evaluated anew for each MPC trial; this
module holds no cross-plan or cross-trial state.
"""
from __future__ import annotations

import numpy as np


def candidate_following_leads(states, ego_s, ego_d, reference_tangent,
                             ego_length, ego_width, candidates, *, clearance_m=0.):
    """Select leads using actual candidate footprint projections in lane coordinates.

    Arrays include the source sample and every future candidate sample.
    Each candidate has ``id, actor_s, actor_d, along, across, eligible,
    stationary, speed``. ``along/across`` are the actor footprint's projected
    half extents; ``speed`` is its nonnegative longitudinal following speed.
    A stationary flag at the source is required, so a moving lead predicted
    to stop later cannot become an unconfirmed static bypass opportunity.

    This only changes a longitudinal following envelope. It does not certify
    the transition into a bypass, grant a lane permission, or replace any
    full-body road/collision/line/stop constraints.
    """
    states = np.asarray(states, dtype=float)
    if (states.ndim != 2 or states.shape[1] != 4 or len(states) < 2
            or not np.isfinite(states).all()):
        raise ValueError('Following candidate must have finite (N+1,4) states')
    count = len(states)

    def vector(value, name, *, nonnegative=False, flags=False, constant_extent=False):
        raw = np.asarray(value)
        if constant_extent and raw.ndim == 0:
            raw = np.full(count, raw.item())
        if raw.shape != (count,):
            raise ValueError('Following '+name+' does not match the candidate time grid')
        if flags:
            if raw.dtype.kind != 'b':
                raise ValueError('Following '+name+' must contain explicit boolean evidence')
            return raw
        result = np.asarray(raw, dtype=float)
        if not np.isfinite(result).all() or (nonnegative and np.any(result < 0.)):
            raise ValueError('Following '+name+' is not finite valid geometry')
        return result

    ego_s = vector(ego_s, 'ego_s')
    ego_d = vector(ego_d, 'ego_d')
    tangent = np.asarray(reference_tangent, dtype=float)
    if (tangent.shape != (count, 2) or not np.isfinite(tangent).all()
            or not np.allclose(np.linalg.norm(tangent, axis=1), 1., rtol=0., atol=1e-6)):
        raise ValueError('Following reference tangents must be finite unit vectors')
    dimensions = np.asarray([ego_length, ego_width, clearance_m], dtype=float)
    if (not np.isfinite(dimensions).all() or np.any(dimensions[:2] <= 0.)
            or dimensions[2] < 0.):
        raise ValueError('Following footprint dimensions/clearance are invalid')
    own_axis = np.column_stack((np.cos(states[:, 2]), np.sin(states[:, 2])))
    cosine = np.einsum('ni,ni->n', own_axis, tangent)
    sine = own_axis[:, 1]*tangent[:, 0]-own_axis[:, 0]*tangent[:, 1]
    own_along = .5*(ego_length*np.abs(cosine)+ego_width*np.abs(sine))
    own_across = .5*(ego_length*np.abs(sine)+ego_width*np.abs(cosine))

    lead_rear = np.full(count, np.inf)
    lead_speed = np.zeros(count)
    lead_ids = [None]*count
    released = [[] for _ in range(count)]
    seen = set()
    for candidate in candidates:
        identity = candidate['id']
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError('Following candidate identities must be unique nonempty strings')
        seen.add(identity)
        actor_s = vector(candidate['actor_s'], identity+'.actor_s')
        actor_d = vector(candidate['actor_d'], identity+'.actor_d')
        along = vector(candidate['along'], identity+'.along', nonnegative=True, constant_extent=True)
        across = vector(candidate['across'], identity+'.across', nonnegative=True, constant_extent=True)
        speed = vector(candidate['speed'], identity+'.speed', nonnegative=True)
        eligible = vector(candidate['eligible'], identity+'.eligible', flags=True)
        stationary = vector(candidate['stationary'], identity+'.stationary', flags=True)
        # Equality remains in the following channel. A whole footprint must
        # clear the common lateral section or lie fully behind the ego tail.
        lateral_clear = np.abs(actor_d-ego_d) > across+own_across+clearance_m
        behind = actor_s+along < ego_s-own_along-clearance_m
        release = eligible & bool(stationary[0]) & stationary & (lateral_clear | behind)
        for index in np.flatnonzero(release):
            released[index].append(identity)
        rear = actor_s-along
        nearest = eligible & ~release & (rear < lead_rear)
        lead_rear[nearest] = rear[nearest]
        lead_speed[nearest] = speed[nearest]
        for index in np.flatnonzero(nearest):
            lead_ids[index] = identity
    return dict(lead_rear=lead_rear, lead_speed=lead_speed, lead_ids=lead_ids,
                released_stationary_ids_per_step=released)
