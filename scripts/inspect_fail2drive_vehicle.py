"""Read-only, single-vehicle inspection. Never owns or advances the world."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ep_driver_fail2drive.contracts import ContractError, finite, positive
from ep_driver_fail2drive.observation import read_vehicle_observation
from ep_driver_fail2drive.spatial import vector3
from ep_driver_fail2drive.vehicle_geometry import inspect_vehicle_geometry


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--host", default="127.0.0.1")
    result.add_argument("--port", type=int, default=39000)
    result.add_argument("--timeout", type=float, default=30.)
    result.add_argument("--actor-id", required=True, type=int, help="explicit existing vehicle ID")
    result.add_argument("--episode-id", required=True, help="inspection or official episode identity")
    result.add_argument("--episode-start-elapsed-s", type=float,
                        help="official episode origin; omitted means a new inspection origin")
    result.add_argument("--output", type=Path, help="new JSON file under this checkout's test/ directory")
    result.add_argument("--wheel-position-scale-m", type=float,
                        help="explicit metres per raw wheel-position unit; no inferred default")
    result.add_argument("--wheel-world-origin-m", nargs=3, type=float,
                        help="explicit global XYZ of Unreal origin, only with independent evidence")
    result.add_argument("--convention-evidence", help="source of wheel units and origin information")
    return result


def run(args, client_factory=None):
    """The injected factory supports offline tests; SDK import is lazy."""
    if type(args.port) is not int or not 1 <= args.port <= 65535:
        raise ContractError("port or timeout is invalid")
    positive(args.timeout, "timeout")
    if type(args.actor_id) is not int or args.actor_id <= 0:
        raise ContractError("explicit positive actor_id is required")
    if not isinstance(args.episode_id, str) or not args.episode_id.strip():
        raise ContractError("episode_id is required")
    if args.episode_start_elapsed_s is not None and finite(
            args.episode_start_elapsed_s, "episode_start_elapsed_s") < 0:
        raise ContractError("episode_start_elapsed_s cannot be negative")
    geometry_requested = any(value is not None for value in (
        args.wheel_position_scale_m, args.wheel_world_origin_m, args.convention_evidence))
    if geometry_requested and (args.wheel_position_scale_m is None
            or not isinstance(args.convention_evidence, str) or not args.convention_evidence.strip()):
        raise ContractError("geometry inspection requires explicit wheel scale and convention evidence")
    if geometry_requested:
        positive(args.wheel_position_scale_m, "wheel_position_scale_m")
    if args.wheel_world_origin_m is not None:
        vector3(args.wheel_world_origin_m, "wheel_world_origin_m")
    output = args.output or ROOT / "test" / "vehicle_inspections" / (
        f"vehicle_{args.actor_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json")
    output = output.resolve()
    if not output.is_relative_to((ROOT / "test").resolve()):
        raise ContractError("development inspection output must stay under this checkout's test/")
    if output.exists():
        raise ContractError("inspection output already exists; choose a new path")
    if client_factory is None:
        import carla
        client_factory = carla.Client
    client = client_factory(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    origin = args.episode_start_elapsed_s
    if origin is None:
        origin = world.get_snapshot().timestamp.elapsed_seconds
    observation = read_vehicle_observation(
        world, args.actor_id, episode_id=args.episode_id, episode_start_elapsed_s=origin,
        client_version=client.get_client_version(), server_version=client.get_server_version())
    report = {"observation": observation, "geometry_audit": None, "planner_ready": False}
    if geometry_requested:
        report["geometry_audit"] = inspect_vehicle_geometry(
            observation, wheel_position_scale_m=args.wheel_position_scale_m,
            wheel_world_origin_m=args.wheel_world_origin_m, convention_evidence=args.convention_evidence)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return {"output": str(output), "frame_id": f"{args.episode_id}:{observation['source']['world_frame']}",
            "geometry_consistent": (report["geometry_audit"] or {}).get("geometry_consistent"),
            "planner_ready": False, "world_advanced_by_tool": False}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, allow_nan=False))
        return 0
    except (ContractError, RuntimeError, OSError, ImportError, ValueError) as exc:
        print(json.dumps({"error_type": type(exc).__name__, "error": str(exc), "planner_ready": False},
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
