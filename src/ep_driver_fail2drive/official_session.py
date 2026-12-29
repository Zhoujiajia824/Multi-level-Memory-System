"""Owned evaluator lifecycle checks; no import-time CARLA connection.

Only a finished, launcher-owned evaluator's proven world may be restored.
This module never ticks, destroys actors, restarts CARLA, changes a map or
edits official scores. apply_settings itself may advance the server internally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .contracts import ContractError
from .observed_world import observe_world

VERSION="fail2drive-owned-official-session-2.0"
_EXPERIMENT_PREFIXES=("vehicle.","walker.pedestrian.","sensor.")


def settings_values(settings):
    values={}
    for name in dir(settings):
        if name.startswith("_"):continue
        value=getattr(settings,name)
        if value is None or type(value) in (bool,int,str):values[name]=value
        elif type(value) is float:
            if not math.isfinite(value):raise ContractError("nonfinite public world setting: "+name)
            values[name]=value
    return values


def _equal(left,right):
    if type(left) is float and type(right) in (float,int):
        return math.isclose(left,right,rel_tol=0,abs_tol=1e-8)
    if type(right) is float and type(left) in (float,int):
        return math.isclose(left,right,rel_tol=0,abs_tol=1e-8)
    return type(left) is type(right) and left==right


def settings_differences(actual,expected):
    return {key:{"actual":actual.get(key),"expected":expected.get(key),
                 "actual_present":key in actual,"expected_present":key in expected}
            for key in sorted(set(actual)|set(expected))
            if key not in actual or key not in expected or not _equal(actual[key],expected[key])}


def _actors(actors,observed_static_ids=()):
    observed_static_ids=set(observed_static_ids)
    return [{"id":actor.id,"type_id":actor.type_id} for actor in actors
            if actor.type_id.startswith(_EXPERIMENT_PREFIXES) or actor.id in observed_static_ids]


def inspect_idle(client,sdk):
    """Read public settings and constructor defaults before official startup."""
    world,snapshot,actors,observation=observe_world(client)
    settings=settings_values(world.get_settings())
    busy=_actors(actors)
    if settings.get("synchronous_mode") is not False or busy:
        raise ContractError("Official evaluation requires an idle dedicated world: "+
            json.dumps({"synchronous":settings.get("synchronous_mode"),"actors":busy}))
    # Pinned evaluator _setup_simulation constructs these defaults, then
    # _load_and_wait_for_world changes precisely the two large-map settings.
    official=sdk.WorldSettings(synchronous_mode=True,fixed_delta_seconds=.05)
    official.tile_stream_distance=650.;official.actor_active_distance=650.
    expected=settings_values(official)
    if set(expected)!=set(settings):raise ContractError("SDK settings schema differs from the live server")
    confirmed,confirmed_snapshot,confirmed_actors,confirmed_observation=observe_world(client)
    if (confirmed.id!=world.id or settings_differences(settings_values(confirmed.get_settings()),settings)
            or _actors(confirmed_actors)):
        raise ContractError("world ownership/settings changed during read-only preflight")
    return {"schema_version":VERSION,"world_id":world.id,"map":world.get_map().name,
        "client":client.get_client_version(),"server":client.get_server_version(),
        "saved_world_settings":settings,"expected_official_runtime_settings":expected,
        "published_world_observation":observation,"confirmed_world_observation":confirmed_observation,
        "explicit_tick_calls":0,"world_modified":False,
        "expected_settings_source":"pinned evaluator WorldSettings constructor and large-map assignments"}


def _read(path):
    data=path.read_bytes()
    value=json.loads(data.decode("utf-8"),parse_constant=lambda item:(_ for _ in ()).throw(ValueError(item)))
    if not isinstance(value,dict):raise ContractError("session evidence must be a JSON object")
    return value,hashlib.sha256(data).hexdigest()


def epoch_evidence(route_output):
    """Only this fresh route's setup/edge observations establish ownership."""
    root=Path(route_output).resolve()
    paths=[]
    setup=root/"setup_observation.json"
    if setup.is_file():paths.append(setup)
    frames=root/"camera_frames"
    if frames.is_dir():
        folders=sorted((item for item in frames.iterdir() if item.is_dir() and item.name.isdecimal()),
                       key=lambda item:int(item.name))
        for folder in list(dict.fromkeys(folders[:1]+folders[-1:])):
            for name in ("raw_scene_observation.json","current_observed_state.json"):
                if (folder/name).is_file():paths.append(folder/name)
    if not paths:raise ContractError("no route-owned setup/source observation proves the official world epoch")
    records=[];epochs=set();maps=set();static_ids=set();settings=[]
    for path in paths:
        path=path.resolve()
        if not path.is_relative_to(root):raise ContractError("world ownership evidence escapes this route directory")
        row,digest=_read(path);world=row["world"];source=row["source"]
        if (type(world["id"]) is not int or type(source["world_frame"]) is not int
                or not isinstance(world["map"],str)):
            raise ContractError("invalid world/source ownership evidence")
        if not isinstance(world.get("settings"),dict):raise ContractError("source world settings are missing")
        epochs.add(world["id"]);maps.add(world["map"]);settings.append(world["settings"])
        for actor in row.get("actors",[]):
            if actor.get("kind")=="static_obstacle":static_ids.add(int(actor["id"]))
        records.append({"path":path.relative_to(root).as_posix(),"sha256":digest,
                        "world_id":world["id"],"source":source})
    if len(epochs)!=1 or len(maps)!=1:raise ContractError("route observations contain different world epochs or maps")
    return {"world_id":next(iter(epochs)),"map":next(iter(maps)),"records":records,
            "observed_world_settings":settings,"observed_static_obstacle_ids":sorted(static_ids)}


def restore_owned_idle(client,preflight,evidence,child):
    """Restore saved settings after exact ownership and unchanged-state guards.

    Unknown settings/epochs or remaining experiment actors are a refusal,
    never an invitation to clear a world. Unobserved background map furniture
    is left untouched; known observed static obstacles also block restoration.
    """
    receipt={"schema_version":VERSION,"purpose":"owned_post_evaluator_cleanup_not_scoring",
        "status":"refused","world_modified":False,"explicit_tick_calls":0,
        "sdk_apply_settings_may_advance_world":True,"scoring_modified":False,
        "traffic_manager_modified":False,"child":child,"ownership_evidence":evidence,
        "static_identity_scope":"setup/edge source observations; not an exhaustive all-session static actor inventory",
        "ownership_guard_limitation":"public snapshot/settings brackets cannot transact against external client writes"}
    try:
        if (child.get("ownership")!="launcher_spawned_child" or child.get("exited") is not True
                or type(child.get("pid")) is not int or child["pid"]<=0
                or type(child.get("returncode")) is not int):
            raise ContractError("owned evaluator has not been confirmed exited")
        if preflight.get("schema_version")!=VERSION:
            raise ContractError("preflight lacks sealed public settings/defaults for this session")
        saved=preflight["saved_world_settings"];expected=preflight["expected_official_runtime_settings"]
        if saved.get("synchronous_mode") is not False:raise ContractError("saved session was not idle asynchronous")
        if client.get_client_version()!=preflight["client"] or client.get_server_version()!=preflight["server"]:
            raise ContractError("CARLA build changed after preflight")
        for observed in evidence["observed_world_settings"]:
            missing={key for key in observed if key not in expected}
            if missing or any(not _equal(value,expected.get(key)) for key,value in observed.items()):
                raise ContractError("frozen source settings do not match this pinned official runtime")
        official_reset={**expected,"synchronous_mode":False,"fixed_delta_seconds":None,
                        "deterministic_ragdolls":False,"spectator_as_ego":True}
        def guard(stage):
            current,snapshot,actors,observation=observe_world(client)
            actual=settings_values(current.get_settings())
            busy=_actors(actors,evidence["observed_static_obstacle_ids"])
            check={"stage":stage,"world_id":current.id,"map":current.get_map().name,
                   "settings":actual,"remaining_experiment_actors":busy,"published_world_observation":observation}
            receipt.setdefault("ownership_checks",[]).append(check)
            if current.id!=evidence["world_id"] or check["map"]!=evidence["map"]:
                raise ContractError("official world epoch or map has changed")
            if busy:raise ContractError("experiment actors remain; world settings restoration is forbidden")
            return current,actual
        world,actual=guard("before_settings_restore")
        receipt["settings_before"]=actual;receipt["saved_settings_target"]=saved
        if not settings_differences(actual,saved):
            receipt.update(status="already_restored_verified",settings_restored=True)
            return receipt
        runtime_diff=settings_differences(actual,expected)
        reset_diff=settings_differences(actual,official_reset)
        if runtime_diff and reset_diff:
            receipt.update(unexpected_runtime_differences=runtime_diff,unexpected_reset_differences=reset_diff)
            raise ContractError("world settings no longer match this run's official runtime or official reset")
        current,before=guard("immediately_before_apply_settings")
        if settings_differences(before,actual):raise ContractError("world settings changed during cleanup ownership checks")
        desired=current.get_settings()
        changes=settings_differences(actual,saved)
        for name,change in changes.items():
            if not change["actual_present"] or not change["expected_present"]:
                raise ContractError("settings schema changed; restoration cannot invent a property")
            setattr(desired,name,saved[name])
        receipt["settings_changes"]={name:{"before":actual[name],"after":saved[name]} for name in changes}
        receipt.update(settings_restore_attempted=True,world_modified=None)
        receipt["apply_settings_returned_frame"]=current.apply_settings(desired)
        after,values=guard("after_settings_restore")
        receipt["settings_after"]=values
        receipt["world_modified"]=bool(settings_differences(values,actual))
        differences=settings_differences(values,saved)
        if differences:
            receipt["restore_differences"]=differences
            raise ContractError("world settings restoration did not match the saved preflight state")
        receipt.update(status="restored_verified",settings_restored=True)
    except (ContractError,KeyError,TypeError,ValueError,RuntimeError,OSError,AttributeError) as exc:
        receipt.update(status="restoration_failed" if receipt.get("settings_restore_attempted") else "refused",
                       settings_restored=False,error_type=type(exc).__name__,error=str(exc))
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["inspect","cleanup"])
    parser.add_argument("--host",choices=["127.0.0.1","localhost"],default="127.0.0.1")
    parser.add_argument("--port",type=int,choices=[39000],default=39000)
    parser.add_argument("--launch",type=Path)
    args=parser.parse_args(argv)
    import carla
    client=carla.Client(args.host,args.port)
    client.set_timeout(120. if args.action=="cleanup" else 15.)
    if args.action=="inspect":
        print(json.dumps(inspect_idle(client,carla),allow_nan=False));return 0
    if args.launch is None:parser.error("cleanup requires the launcher-owned launch.json")
    launch,_=_read(args.launch.resolve())
    root=args.launch.resolve().parent
    route=root/"agent_runs"/f"{launch['route_id']:04d}"
    result=restore_owned_idle(client,launch["preflight"],epoch_evidence(route),launch["child_process"])
    print(json.dumps(result,allow_nan=False))
    return 0 if result.get("settings_restored") is True else 2


if __name__=="__main__":raise SystemExit(main())
