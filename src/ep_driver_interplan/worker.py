"""Persistent numerical process; no nuPlan/NAVSIM imports are permitted here."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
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


def _build_pipeline(settings, output_dir):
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
    return InterplanPipeline(config, model_settings, settings["memory_read_dir"], output_dir)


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return serve(sys.stdin, sys.stdout, settings, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
