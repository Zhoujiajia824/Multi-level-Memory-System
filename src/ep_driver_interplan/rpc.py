"""Persistent numerical worker for the Python 3.9 nuPlan/interPlan process.

Only current/history SceneSnapshot data crosses this boundary. No nuPlan
scenario, future labels or scoring cache is sent to the numerical process.
"""
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading

import numpy as np

from nine_grid.contracts import PlanResult, plain

PROTOCOL = "ep-interplan-scene-rpc-1.0"
MAX_LINE_BYTES = 32 * 1024 * 1024
_EOF = object()


def _finite_array(value, shape, label):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError("Invalid finite " + label + " shape: " + str(array.shape))
    return array


def scene_packet(scene):
    """Serialize the producer scene without repairing missing/invalid states."""
    if not isinstance(scene.frame_id, str) or not scene.frame_id:
        raise ValueError("interPlan scene needs a non-empty source frame id")
    if type(scene.time) not in (int, float) or not math.isfinite(scene.time):
        raise ValueError("interPlan scene time must be finite")
    if scene.coordinates != "world_xy_m":
        raise ValueError("interPlan RPC requires world-coordinate SceneSnapshot")
    identities = set()
    for actor in [scene.ego] + list(scene.actors):
        if not isinstance(actor.id, str) or not actor.id or actor.id in identities:
            raise ValueError("Duplicate or invalid current actor id")
        identities.add(actor.id)
        for name in ("position", "velocity", "acceleration"):
            _finite_array(getattr(actor, name), (2,), actor.id + "." + name)
        if not math.isfinite(float(actor.heading)):
            raise ValueError("Actor heading must be finite")
        if any(not math.isfinite(float(value)) or value <= 0 for value in (actor.length, actor.width)):
            raise ValueError("Actor dimensions must be finite positive metres")
    route = np.asarray(scene.route, float)
    if route.ndim != 2 or route.shape[1] != 2 or len(route) < 2 or not np.isfinite(route).all():
        raise ValueError("interPlan current navigation route is invalid")
    lane_ids = set()
    for lane in scene.lanes:
        if lane.id in lane_ids:
            raise ValueError("Duplicate mapped lane id")
        lane_ids.add(lane.id)
        for name, minimum in (("center", 2), ("polygon", 3)):
            points = np.asarray(getattr(lane, name), float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum
                    or not np.isfinite(points).all()):
                raise ValueError("Invalid current lane " + name)
    if (scene.drivable is None or scene.drivable.is_empty or not scene.drivable.is_valid
            or scene.drivable.geom_type not in ("Polygon", "MultiPolygon")):
        raise ValueError("interPlan current drivable polygon is missing or invalid")
    result = plain(scene)
    json.dumps(result, allow_nan=False)
    return result


def plan_from_packet(value, scene):
    """Validate source binding before passing a plan to the official planner."""
    if not isinstance(value, dict):
        raise ValueError("Numerical worker did not return a plan object")
    if (value.get("frame_id") != scene.frame_id or value.get("version") != scene.version
            or type(value.get("time")) not in (int, float)
            or not math.isclose(value["time"], scene.time, rel_tol=0.0, abs_tol=1e-8)):
        raise ValueError("Numerical plan is not bound to the current source frame/time/version")
    if type(value.get("valid")) is not bool:
        raise ValueError("Numerical plan validity must be boolean")
    states = np.asarray(value.get("states"), float)
    controls = np.asarray(value.get("controls"), float)
    if states.size == 0 and not value["valid"]:
        states = states.reshape(0, 4)
        controls = controls.reshape(0, 2)
    else:
        if (states.ndim != 2 or states.shape[1] != 4 or len(states) < 2
                or controls.shape != (len(states) - 1, 2)
                or not np.isfinite(states).all() or not np.isfinite(controls).all()):
            raise ValueError("Numerical plan state/control arrays are malformed")
        actual = np.r_[scene.ego.position, scene.ego.heading, np.linalg.norm(scene.ego.velocity)]
        residual = states[0] - actual
        residual[2] = (residual[2] + np.pi) % (2 * np.pi) - np.pi
        if np.max(np.abs(residual)) > 1e-5:
            raise ValueError("Numerical plan starts from a different current ego state")
    if not isinstance(value.get("diagnostics", {}), dict):
        raise ValueError("Numerical plan diagnostics must be an object")
    coordinates = value.get("coordinates", "states:world_xy_m;controls:acceleration_mps2_steering_rad")
    if coordinates != "states:world_xy_m;controls:acceleration_mps2_steering_rad":
        raise ValueError("Numerical plan coordinates differ from the scene contract")
    plan=PlanResult(frame_id=scene.frame_id, time=scene.time, valid=value["valid"],
                    states=states, controls=controls, reason=str(value.get("reason", "")),
                    diagnostics=value.get("diagnostics", {}), version=scene.version,
                    coordinates=coordinates)
    if 'interplan_stop_reference' in plan.diagnostics:
        from .input_adapter import _validated_plan_stop_reference
        bundle=scene.diagnostics.get('interplan_execution_model')
        if not isinstance(bundle,dict) or not isinstance(bundle.get('profile'),dict):
            raise ValueError('Explicit stop reference requires the actual official execution profile')
        _validated_plan_stop_reference(plan,scene,bundle['profile'].get('control_step_s'))
    return plan


class RpcPipelineClient:
    """One ordered numerical RPC stream, owned by an episode or evaluation."""
    def __init__(self, numerical_python, settings_path, output_dir, *, timeout_s=None, worker_command=None):
        self.settings_path = Path(settings_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
        self.timeout_s = float(timeout_s if timeout_s is not None else settings.get("rpc_timeout_s", 900.0))
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("Numerical RPC timeout must be finite and positive")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "worker.log"
        self._log = self.log_path.open("a", encoding="utf-8")
        self._queue = queue.Queue()
        self._request_id = 0
        self._exchange_lock = threading.RLock()
        self._closed = False
        self._failed = False
        self.counts = {}
        self.last_evidence = None
        source_root = str(Path(__file__).resolve().parents[1])
        env = os.environ.copy()
        env["PYTHONPATH"] = source_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = "1"
        command = list(worker_command) if worker_command is not None else [
            str(numerical_python), "-m", "ep_driver_interplan.worker",
            "--settings", str(self.settings_path), "--output-dir", str(self.output_dir)]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._log, text=True, encoding="utf-8", errors="strict", bufsize=1,
                env=env, cwd=str(Path(__file__).resolve().parents[2]))
        except BaseException:
            self._log.close()
            self._closed = True
            raise
        self._reader = threading.Thread(target=self._read_output, daemon=True,
                                        name="interplan-numerical-rpc")
        self._reader.start()
        try:
            ready = self._receive()
            if ready.get("protocol") != PROTOCOL or ready.get("operation") != "ready" or ready.get("ok") is not True:
                raise RuntimeError("Numerical worker returned an invalid startup handshake")
            self.ready = ready
        except BaseException:
            self._failed = True
            self.close()
            raise

    def _read_output(self):
        try:
            while True:
                line = self.process.stdout.readline(MAX_LINE_BYTES + 1)
                if not line:
                    break
                if len(line.encode("utf-8")) > MAX_LINE_BYTES or not line.endswith("\n"):
                    self._queue.put(ValueError("Numerical worker stdout exceeded the RPC line limit"))
                    break
                self._queue.put(line)
        except Exception as exc:
            self._queue.put(exc)
        finally:
            self._queue.put(_EOF)

    def _receive(self):
        try:
            line = self._queue.get(timeout=self.timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("interPlan numerical worker timed out; see " + str(self.log_path)) from exc
        if line is _EOF:
            raise RuntimeError("interPlan numerical worker exited; see " + str(self.log_path))
        if isinstance(line, Exception):
            raise RuntimeError("interPlan numerical RPC stream failed; see " + str(self.log_path)) from line
        try:
            value = json.loads(line)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Non-JSON output on numerical RPC stdout; see " + str(self.log_path)) from exc
        if not isinstance(value, dict):
            raise RuntimeError("Numerical RPC response must be a JSON object")
        return value

    def _send(self, value):
        line = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(line.encode("utf-8")) > MAX_LINE_BYTES:
            raise ValueError("interPlan current scene exceeds the RPC packet limit")
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def request(self, operation, **payload):
        """Bound lifecycle messages on the same ordered stream as plan steps."""
        expected = {"begin_episode": "episode_ready", "end_episode": "episode_closed"}
        if operation not in expected or {"protocol", "operation", "request_id"} & set(payload):
            raise ValueError("Unsupported numerical RPC lifecycle request")
        with self._exchange_lock:
            if self._closed or self._failed:
                raise RuntimeError("interPlan numerical worker is closed or failed")
            self._request_id += 1
            request_id = self._request_id
            try:
                self._send(dict(payload, protocol=PROTOCOL, operation=operation, request_id=request_id))
                response = self._receive()
                if (response.get("protocol") != PROTOCOL or response.get("request_id") != request_id
                        or not payload.get("episode_id")
                        or response.get("episode_id") != payload["episode_id"]):
                    raise RuntimeError("Numerical RPC response belongs to another request/episode")
                if response.get("ok") is not True:
                    raise RuntimeError("interPlan numerical lifecycle failed: " + str(response.get("error"))
                                       + "; see " + str(self.log_path))
                if response.get("operation") != expected[operation]:
                    raise RuntimeError("Numerical RPC response has an unexpected lifecycle operation")
                self.counts = response.get("counts", {})
                self.last_evidence = response.get("last_evidence")
                return response
            except Exception:
                self._failed = True
                self.close()
                raise

    def step(self, scene, *, episode_id=None):
        with self._exchange_lock:
            return self._step(scene, episode_id=episode_id)

    def _step(self, scene, *, episode_id=None):
        if self._closed or self._failed:
            raise RuntimeError("interPlan numerical worker is closed or failed")
        packet = scene_packet(scene)
        self._request_id += 1
        request_id = self._request_id
        try:
            request = dict(protocol=PROTOCOL, operation="step", request_id=request_id,
                           frame_id=scene.frame_id, time=float(scene.time), scene=packet)
            if episode_id is not None:
                request["episode_id"] = episode_id
            self._send(request)
            response = self._receive()
            if (response.get("protocol") != PROTOCOL or response.get("operation") != "step_result"
                    or response.get("request_id") != request_id or response.get("frame_id") != scene.frame_id
                    or response.get("time") != float(scene.time)
                    or (episode_id is not None and response.get("episode_id") != episode_id)):
                raise RuntimeError("Numerical RPC response belongs to another request/frame/time")
            if response.get("ok") is not True:
                raise RuntimeError("interPlan numerical planning failed: " + str(response.get("error"))
                                   + "; see " + str(self.log_path))
            plan = plan_from_packet(response.get("plan"), scene)
            self.counts = response.get("counts", {})
            self.last_evidence = response.get("last_evidence")
            return plan
        except Exception:
            self._failed = True
            self.close()
            raise

    def close(self):
        with self._exchange_lock:
            self._close()

    def _close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.process.poll() is None and not self._failed:
                try:
                    self._send(dict(protocol=PROTOCOL, operation="close", request_id=self._request_id + 1))
                except (OSError, ValueError):
                    pass
            try:
                self.process.wait(timeout=2.0 if not self._failed else 0.1)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2.0)
        finally:
            for stream in (self.process.stdin, self.process.stdout):
                if stream is not None:
                    stream.close()
            self._log.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
