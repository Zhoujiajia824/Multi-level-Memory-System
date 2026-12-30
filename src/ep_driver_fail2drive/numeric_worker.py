"""JSONL numeric worker for the official SDK agent; never owns world ticks."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import logging
import os
from pathlib import Path
import sys

from .calibration_artifacts import load_json
from .contracts import ContractError, FrameStamp, WORKER_VERSION
from .pipeline import NumericPipeline


def _reject_constant(value):
    raise ContractError("nonfinite JSON constant: " + value)


def serve(config, *, input_stream=None, output_stream=None,
          pipeline_factory=NumericPipeline, converter_factory=None):
    """One route, one process, strict observations and explicit error replies.

    Python logging/diagnostic prints go to stderr. stdout contains only the
    framed request/response protocol, never fallback vehicle commands.
    """
    incoming = sys.stdin if input_stream is None else input_stream
    outgoing = sys.stdout if output_stream is None else output_stream
    if not isinstance(config, dict):
        raise ContractError("worker runtime config must be an object")
    for key in ("parameters", "models", "execution_mode", "output_dir"):
        if key not in config:
            raise ContractError("worker runtime config is missing " + key)
    with redirect_stdout(sys.stderr):
        if converter_factory is None:
            from .scene_conversion import SceneConverter
            from .execution_feedback import METHOD, PROJECTED_METHOD
            from .velocity_servo import VelocityPIConfig
            descriptor = config.get("execution_controller")
            active = VelocityPIConfig.from_dict(descriptor) if descriptor is not None else None
            method = PROJECTED_METHOD if active is not None and active.forward_velocity_projection else METHOD
            parameters = config["parameters"]
            pass_config = (parameters.get("pdm") if parameters.get("planner", {}).get("backend")
                           in ("pdm", "pdm_mpc") else None)
            converter = SceneConverter(motion_method=method,
                pass_config=pass_config,
                **({'planar_stop_acquisition':True} if active is not None and getattr(active,'planar_stop_acquisition',False) else {}))
        else:
            converter = converter_factory()
        pipeline = pipeline_factory(config["parameters"], config["models"],
            output_dir=config["output_dir"], execution_mode=config["execution_mode"],
            memory_read_dir=config.get("memory_read_dir"),
            worker_timeout_s=config.get("worker_timeout_s", 240.),
            non_model_reserve_s=config.get("non_model_reserve_s", 60.))
    try:
        for line in incoming:
            request_id, source = None, None
            close = False
            try:
                request = json.loads(line, parse_constant=_reject_constant)
                if not isinstance(request, dict):
                    raise ContractError("worker request must be a JSON object")
                request_id = request.get("request_id")
                if request_id is not None and (type(request_id) is not int or request_id < 0):
                    raise ContractError("request_id must be a nonnegative integer")
                method = request.get("method")
                with redirect_stdout(sys.stderr):
                    if method == "observe":
                        observation = request["observation"]
                        source = FrameStamp(**observation["source"])
                        scene = converter.convert(observation, expected_source=source)
                        result = pipeline.process(scene, source)
                        reply = {"ok": True, **result.to_wire()}
                    elif method == "close":
                        pipeline.close()
                        close = True
                        reply = {"ok": True, "closed": True}
                    else:
                        raise ContractError("unknown worker method")
            except Exception as exc:
                reply = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
                if source is not None:
                    from dataclasses import asdict
                    reply["source"] = asdict(source)
            reply.update(schema_version=WORKER_VERSION, request_id=request_id)
            outgoing.write(json.dumps(reply, ensure_ascii=False, allow_nan=False) + "\n")
            outgoing.flush()
            if close:
                return 0
    finally:
        with redirect_stdout(sys.stderr):
            pipeline.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Native numerical libraries may write directly to fd1, bypassing
    # redirect_stdout. Keep a private protocol descriptor and send *all*
    # ordinary Python/native diagnostics to stderr in this worker process.
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        try:
            return serve(load_json(args.config), output_stream=protocol)
        except Exception as exc:
            protocol.write(json.dumps({"schema_version": WORKER_VERSION, "ok": False,
                "error_type": type(exc).__name__, "error": str(exc)},
                ensure_ascii=False, allow_nan=False) + "\n")
            protocol.flush()
            return 2
    finally:
        sys.stdout.flush()
        os.dup2(protocol.fileno(), sys.stdout.fileno())
        protocol.close()


if __name__ == "__main__":
    raise SystemExit(main())
