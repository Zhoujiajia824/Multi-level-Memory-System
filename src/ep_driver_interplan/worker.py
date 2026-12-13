"""Persistent numerical process; no nuPlan/NAVSIM imports are permitted here."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import re
import sys
import traceback
from contextlib import redirect_stdout

from .rpc import MAX_LINE_BYTES, PROTOCOL


def scene_from_packet(value):
    """Reconstruct producer contracts without changing current-state values."""
    import numpy as np
    from shapely import wkt
    from nine_grid.contracts import Actor, Lane, SceneSnapshot
    from .rpc import scene_packet

    if not isinstance(value, dict):
        raise ValueError("Scene packet must be an object")
    def reconstruct(kind, row, arrays):
        if not isinstance(row, dict):
            raise ValueError("Malformed " + kind.__name__ + " packet")
        allowed = {field.name for field in fields(kind)}
        if set(row) - allowed:
            raise ValueError("Unexpected " + kind.__name__ + " fields")
        row = dict(row)
        for name in arrays:
            row[name] = np.asarray(row[name], dtype=float)
        return kind(**row)
    row = dict(value)
    if set(row) - {field.name for field in fields(SceneSnapshot)}:
        raise ValueError("Unexpected scene fields")
    row["ego"] = reconstruct(Actor, row["ego"], ("position", "velocity", "acceleration"))
    row["actors"] = [reconstruct(Actor, actor, ("position", "velocity", "acceleration")) for actor in row["actors"]]
    row["lanes"] = [reconstruct(Lane, lane, ("center", "polygon")) for lane in row["lanes"]]
    row["route"] = np.asarray(row["route"], dtype=float)
    if not isinstance(row.get("drivable"), str):
        raise ValueError("Current drivable geometry must be WKT")
    row["drivable"] = wkt.loads(row["drivable"])
    scene = SceneSnapshot(**row)
    scene_packet(scene)
    return scene


def _build_pipeline(settings, output_dir, store=None):
    from .configuration import load_model_settings, load_planning_config, sha256_file, source_fingerprint
    from .pipeline import InterplanPipeline

    if source_fingerprint() != settings.get("source_sha256"):
        raise ValueError("Source changed after the evaluation was frozen")
    if sha256_file(settings["parameters"]) != settings.get("frozen_parameters_sha256"):
        raise ValueError("Frozen planning parameters changed")
    paths = dict(parameters=settings["source_parameters"], models_config=settings["models_config"],
                 prompts_config=settings["prompts_config"])
    for key, path in paths.items():
        if sha256_file(path) != settings.get("config_file_sha256", {}).get(key):
            raise ValueError("Configuration changed after the evaluation was frozen: " + key)
    config = load_planning_config(settings["parameters"], dino_model=settings.get("dino_model"),
                                  dino_device=settings.get("dino_device", "cpu"))
    # Official seed_everything runs in the SDK process. Its Python/NumPy RNG
    # state does not cross the subprocess boundary into this numerical worker.
    import random
    import numpy as np
    random.seed(config["interplan"]["seed"])
    np.random.seed(config["interplan"]["seed"])
    model_settings = load_model_settings(settings["models_config"], settings["prompts_config"])
    if store is not None:
        from .memory_snapshot import FrozenMemoryStore
        if not isinstance(store, FrozenMemoryStore):
            raise ValueError("Shared evaluation memory must be a FrozenMemoryStore")
        protocol = config["interplan"]
        store.validate_binding(protocol.get("memory_source_snapshot_id"),
            protocol.get("memory_snapshot_id"), protocol.get("evaluation_logs", []),
            protocol.get("evaluation_tokens", []))
        if store.source_sha256 != settings["source_sha256"]:
            raise ValueError("Shared memory source differs from the frozen run")
        return InterplanPipeline(config, model_settings, settings["memory_read_dir"],
                                 output_dir, store=store)
    if "frozen_memory_cache" in settings:
        from .memory_snapshot import load_frozen_memory
        protocol = config["interplan"]
        store = load_frozen_memory(settings["frozen_memory_cache"],
            protocol.get("memory_source_snapshot_id"), protocol.get("memory_snapshot_id"),
            protocol.get("evaluation_logs", []), protocol.get("evaluation_tokens", []),
            settings["source_sha256"])
        return InterplanPipeline(config, model_settings, settings["memory_read_dir"],
                                 output_dir, store=store)
    return InterplanPipeline(config, model_settings, settings["memory_read_dir"], output_dir)


def _shared_episode_directory(settings, episode_id, output_dir):
    """Bind a scene archive to its unique official simulation identity."""
    if not isinstance(episode_id, str) or re.fullmatch(r"simulation_[0-9a-f]{32}", episode_id) is None:
        raise ValueError("Invalid shared-run episode identifier")
    root = Path(settings["output_dir"]).expanduser().resolve() / "ep_plan"
    expected = root / episode_id
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("An episode output directory is required")
    candidate = Path(output_dir).expanduser()
    if (not candidate.is_absolute() or candidate != expected
            or root.resolve() != root or candidate.resolve() != expected
            or candidate.is_symlink()):
        raise ValueError("Episode output directory differs from the frozen run")
    if candidate.exists() and not candidate.is_dir():
        raise ValueError("Episode output directory is not a directory")
    if (candidate / "pipeline_manifest.json").exists():
        raise FileExistsError("Episode pipeline output already exists")
    return candidate


def serve(input_stream, output_stream, settings, output_dir, pipeline_factory=None):
    """One failure ends this worker; no invented fallback plan is returned."""
    from nine_grid.contracts import plain

    pipeline = None
    previous_request = 0
    factory = _build_pipeline if pipeline_factory is None else pipeline_factory
    def reply(value):
        text = json.dumps(plain(value), ensure_ascii=False, allow_nan=False)
        if len(text.encode("utf-8")) > MAX_LINE_BYTES:
            raise ValueError("Numerical response exceeded the RPC packet limit")
        output_stream.write(text + "\n")
        output_stream.flush()
    reply(dict(protocol=PROTOCOL, operation="ready", ok=True))
    try:
        while True:
            line = input_stream.readline(MAX_LINE_BYTES + 1)
            if not line:
                return 0
            request = {}
            try:
                if len(line.encode("utf-8")) > MAX_LINE_BYTES or not line.endswith("\n"):
                    raise ValueError("RPC request exceeded the packet limit")
                decoded = json.loads(line)
                if not isinstance(decoded, dict) or decoded.get("protocol") != PROTOCOL:
                    raise ValueError("Unrecognized interPlan numerical RPC protocol")
                request = decoded
                request_id = request.get("request_id")
                if type(request_id) is not int or request_id <= previous_request:
                    raise ValueError("RPC request identifiers must increase")
                previous_request = request_id
                operation = request.get("operation")
                if operation == "close":
                    reply(dict(protocol=PROTOCOL, operation="closed", request_id=request_id, ok=True))
                    return 0
                if operation != "step":
                    raise ValueError("Unsupported numerical RPC operation")
                scene = scene_from_packet(request.get("scene"))
                if request.get("frame_id") != scene.frame_id or request.get("time") != scene.time:
                    raise ValueError("Envelope is not bound to the serialized scene")
                with redirect_stdout(sys.stderr):
                    if pipeline is None:
                        pipeline = factory(settings, output_dir)
                    plan = pipeline.step(scene)
                from .rpc import plan_from_packet
                plan_from_packet(plain(plan), scene)
                reply(dict(protocol=PROTOCOL, operation="step_result", request_id=request_id,
                    frame_id=scene.frame_id, time=float(scene.time), ok=True, plan=plan,
                    counts=getattr(pipeline, "counts", {}),
                    last_evidence=getattr(pipeline, "last_evidence", None)))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                reply(dict(protocol=PROTOCOL, operation="step_result", request_id=request.get("request_id"),
                    frame_id=request.get("frame_id"), time=request.get("time"), ok=False,
                    error=type(exc).__name__ + ": " + str(exc)))
                return 1
    finally:
        if pipeline is not None:
            with redirect_stdout(sys.stderr):
                pipeline.close()


def serve_shared(input_stream, output_stream, settings, output_dir, pipeline_factory=None):
    """One numerical worker per run; only immutable memory crosses episodes.

    Episode pipelines, including their planners, predictors and model decision
    state, are freshly constructed. The authenticated memory cache is opened
    only by the first actual step and retained until this worker exits.
    """
    from nine_grid.contracts import plain

    root = Path(settings["output_dir"]).expanduser().resolve() / "ep_plan"
    runtime = root / "_runtime"
    if (Path(output_dir).resolve() != runtime or root.resolve() != root
            or runtime.resolve() != runtime):
        raise ValueError("Shared worker output directory differs from the frozen run")
    pipeline = None
    shared_store = None
    memory_loads = 0
    previous_request = 0
    episode_id = None
    episode_dir = None
    seen_episodes = set()
    factory = _build_pipeline if pipeline_factory is None else pipeline_factory

    def reply(value):
        text = json.dumps(plain(value), ensure_ascii=False, allow_nan=False)
        if len(text.encode("utf-8")) > MAX_LINE_BYTES:
            raise ValueError("Numerical response exceeded the RPC packet limit")
        output_stream.write(text + "\n")
        output_stream.flush()

    def close_pipeline():
        nonlocal pipeline
        current, pipeline = pipeline, None
        if current is None:
            return {}, None
        with redirect_stdout(sys.stderr):
            current.close()
        return getattr(current, "counts", {}), getattr(current, "last_evidence", None)

    reply(dict(protocol=PROTOCOL, operation="ready", ok=True,
               shared_run=True, memory_loads=memory_loads))
    try:
        while True:
            line = input_stream.readline(MAX_LINE_BYTES + 1)
            if not line:
                return 0
            request = {}
            step_bound = False
            try:
                if len(line.encode("utf-8")) > MAX_LINE_BYTES or not line.endswith("\n"):
                    raise ValueError("RPC request exceeded the packet limit")
                decoded = json.loads(line)
                if not isinstance(decoded, dict) or decoded.get("protocol") != PROTOCOL:
                    raise ValueError("Unrecognized interPlan numerical RPC protocol")
                request = decoded
                request_id = request.get("request_id")
                if type(request_id) is not int or request_id <= previous_request:
                    raise ValueError("RPC request identifiers must increase across the run")
                previous_request = request_id
                operation = request.get("operation")
                if operation == "close":
                    close_pipeline()
                    reply(dict(protocol=PROTOCOL, operation="closed", request_id=request_id,
                               ok=True, memory_loads=memory_loads))
                    return 0
                if operation == "begin_episode":
                    if episode_id is not None:
                        raise ValueError("The previous episode must end before another begins")
                    identity = request.get("episode_id")
                    directory = _shared_episode_directory(settings, identity, request.get("output_dir"))
                    if identity in seen_episodes:
                        raise ValueError("An episode identifier cannot be reused")
                    seen_episodes.add(identity)
                    episode_id, episode_dir = identity, directory
                    reply(dict(protocol=PROTOCOL, operation="episode_ready", request_id=request_id,
                               episode_id=episode_id, ok=True, memory_loads=memory_loads))
                    continue
                if operation not in ("step", "end_episode"):
                    raise ValueError("Unsupported numerical RPC operation")
                if episode_id is None or request.get("episode_id") != episode_id:
                    raise ValueError("RPC request is not bound to the active episode")
                if operation == "end_episode":
                    counts, evidence = close_pipeline()
                    reply(dict(protocol=PROTOCOL, operation="episode_closed", request_id=request_id,
                        episode_id=episode_id, ok=True, counts=counts, last_evidence=evidence,
                        memory_loads=memory_loads))
                    episode_id, episode_dir = None, None
                    continue
                scene = scene_from_packet(request.get("scene"))
                if not scene.frame_id.startswith(episode_id + ":"):
                    raise ValueError("Scene frame is not bound to the active episode")
                if request.get("frame_id") != scene.frame_id or request.get("time") != scene.time:
                    raise ValueError("Envelope is not bound to the serialized scene")
                step_bound = True
                with redirect_stdout(sys.stderr):
                    if pipeline is None:
                        _shared_episode_directory(settings, episode_id, str(episode_dir))
                        if "frozen_memory_cache" not in settings:
                            raise ValueError("Shared runs require a frozen memory cache")
                        if shared_store is None:
                            pipeline = factory(settings, episode_dir)
                            shared_store = getattr(pipeline, "store", None)
                            if shared_store is None:
                                raise ValueError("The episode pipeline did not retain frozen memory")
                            memory_loads = 1
                        else:
                            pipeline = factory(settings, episode_dir, store=shared_store)
                            if getattr(pipeline, "store", None) is not shared_store:
                                raise ValueError("The episode pipeline replaced shared frozen memory")
                    plan = pipeline.step(scene)
                from .rpc import plan_from_packet
                plan_from_packet(plain(plan), scene)
                reply(dict(protocol=PROTOCOL, operation="step_result", request_id=request_id,
                    episode_id=episode_id, frame_id=scene.frame_id, time=float(scene.time),
                    ok=True, plan=plan, counts=getattr(pipeline, "counts", {}),
                    last_evidence=getattr(pipeline, "last_evidence", None), memory_loads=memory_loads))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                if step_bound:
                    # Planning can fail before low-frequency capture. Retain
                    # the original packet, not the subsequently mutated scene.
                    try:
                        with (episode_dir / "planning_failure_input.json").open(
                                "x", encoding="utf-8") as failure:
                            json.dump(dict(schema="interplan-planning-failure-input-1",
                                request=json.loads(line), error_type=type(exc).__name__,
                                error=str(exc)), failure, ensure_ascii=False, allow_nan=False)
                    except Exception:
                        print("Failed to archive the original planning input", file=sys.stderr)
                        traceback.print_exc(file=sys.stderr)
                reply(dict(protocol=PROTOCOL, operation="step_result", request_id=request.get("request_id"),
                    episode_id=request.get("episode_id"), frame_id=request.get("frame_id"),
                    time=request.get("time"), ok=False, memory_loads=memory_loads,
                    error=type(exc).__name__ + ": " + str(exc)))
                return 1
    finally:
        close_pipeline()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shared-run", action="store_true",
                        help="Retain one read-only memory store across sequential episodes")
    args = parser.parse_args(argv)
    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    server = serve_shared if args.shared_run else serve
    return server(sys.stdin, sys.stdout, settings, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
