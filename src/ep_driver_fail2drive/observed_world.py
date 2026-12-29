"""Read a published SDK world snapshot before trusting its actor inventory.

A newly connected CARLA client can initially expose a frame0/default cache.
Its empty actor list does not establish an empty world. Waiting here listens
for server updates only; it never calls tick, applies settings or changes an
actor. A paused synchronous world with no usable snapshot remains unknown.
"""
from __future__ import annotations

import math
import time

from .contracts import ContractError


def _published_snapshot(world,snapshot):
    """Strict public frame/epoch evidence; missing fields are not defaults."""
    try:
        epoch=world.id;identity=snapshot.id;frame=snapshot.frame;timestamp=snapshot.timestamp
        timestamp_frame=timestamp.frame;elapsed=timestamp.elapsed_seconds;delta=timestamp.delta_seconds
        valid=(type(epoch) is int and epoch>0 and type(identity) is int and identity==epoch
            and type(frame) is int and frame>0 and type(timestamp_frame) is int and timestamp_frame==frame
            and type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>0
            and type(delta) in (int,float) and math.isfinite(delta) and delta>0)
        return valid,{"world_id":epoch,"snapshot_world_id":identity,"frame":frame,
            "timestamp_frame":timestamp_frame,"elapsed_seconds":elapsed,"delta_seconds":delta}
    except (AttributeError,TypeError,ValueError,OverflowError):
        return False,{"reason":"missing_or_invalid_published_snapshot_fields"}


def observe_world(client,timeout_s=5.):
    """Return (world, snapshot, actors, evidence) from a published same epoch.

    Empty actors can be trusted only after this function succeeds. Timeout is
    bounded waiting between SDK calls; the caller still owns its RPC timeout.
    Even these brackets cannot transact against another client's unticked
    actor/settings writes, which callers must separately guard/own.
    """
    if type(timeout_s) not in (int,float) or not math.isfinite(timeout_s) or not 0<timeout_s<=30:
        raise ContractError("observed-world timeout must be finite and in(0,30] seconds")
    started=time.monotonic();deadline=started+timeout_s
    world=client.get_world();epoch=world.id
    waits=0;last=None;last_error=None
    while True:
        if world.id!=epoch:
            raise ContractError("world epoch changed while waiting for a published SDK snapshot")
        snapshot=world.get_snapshot()
        valid,last=_published_snapshot(world,snapshot)
        if valid:
            actors=list(world.get_actors())
            confirmed=world.get_snapshot()
            valid_after,after=_published_snapshot(world,confirmed)
            if (not valid_after or world.id!=epoch or confirmed.id!=snapshot.id
                    or confirmed.frame<snapshot.frame):
                raise ContractError("actor inventory is not bracketed by valid same-epoch published snapshots")
            ids=[actor.id for actor in actors]
            if any(type(identity) is not int or identity<=0 for identity in ids) or len(set(ids))!=len(ids):
                raise ContractError("published actor inventory has invalid or duplicate identities")
            return world,confirmed,actors,{"method":"published_same_epoch_snapshot_actor_inventory",
                "known":True,"before":last,"after":after,"observed_actor_count":len(actors),
                "natural_update_wait_calls":waits,"explicit_tick_calls":0,"world_modified":False,
                "elapsed_wall_s":time.monotonic()-started,
                "limitation":"snapshot brackets cannot transact against unticked external writes"}
        remaining=deadline-time.monotonic()
        if remaining<=0:
            detail={"last_snapshot":last,"natural_update_wait_calls":waits,
                    "last_wait_error":last_error,"explicit_tick_calls":0,"world_modified":False}
            raise ContractError("SDK world observation unknown: no published same-epoch positive frame/time; "+str(detail))
        try:
            world.wait_for_tick(min(.5,remaining))
        except RuntimeError as exc:
            # In synchronous pause there may be no natural update. This is
            # unknown, never an authorization to tick or assume actors=[] .
            last_error=str(exc)
        waits+=1
