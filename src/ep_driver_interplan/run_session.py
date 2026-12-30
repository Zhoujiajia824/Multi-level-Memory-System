"""Reuse a healthy numerical worker across isolated official episodes.

A failed episode always reports its original exception. Only a new episode
may start a fresh worker, with the same frozen run binding and episode ledger.
"""
import atexit
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading

from ep_driver_interplan.rpc import PROTOCOL, RpcPipelineClient
from .configuration import shared_memory_enabled


_EPISODE_ID = re.compile(r"simulation_[0-9a-f]{32}\Z")
_REGISTRY_LOCK = threading.RLock()
_REGISTRY_PID = os.getpid()
_RUNS = {}


def _path_key(path):
    return os.path.normcase(str(path))


def _interpreter_key(value):
    executable = shutil.which(str(value)) or str(value)
    return _path_key(Path(executable).expanduser().resolve())


class _RunSession:
    def __init__(self, key, numerical_python, settings_path, run_root, settings_digest):
        self.key = key
        self.numerical_python = str(numerical_python)
        self.settings_path = settings_path
        self.run_root = run_root
        self.settings_digest = settings_digest
        self.owner_pid = os.getpid()
        self.lock = threading.RLock()
        self.transport = None
        self.active_lease = None
        self.active_episode = None
        self.used_episodes = set()
        self.failure = None
        self.closed = False

    def ensure_usable(self):
        if self.owner_pid != os.getpid():
            raise RuntimeError("An interPlan run worker cannot be inherited by another SDK process")
        if self.closed:
            raise RuntimeError("interPlan run worker has already been closed")

    def poison(self, exc):
        if self.failure is None:
            self.failure = type(exc).__name__ + ": " + str(exc)
        self.active_lease = None
        self.active_episode = None
        if self.transport is not None:
            try:
                self.transport.close()
            except Exception:
                # Preserve the initiating error, including for an exited child.
                pass

    def start(self, episode_id):
        self.ensure_usable()
        # Called under the session lock, after rejecting active and reused
        # leases. Never retry an RPC or attach a new lease to a failed stream.
        if self.transport is not None:
            exit_code = self.transport.process.poll()
            if exit_code is None:
                if self.failure is not None:
                    raise RuntimeError("Previous failed interPlan worker is still running: " + self.failure)
                return
            self.transport.close()
            self.transport = None
            if self.failure is None:
                self.failure = "worker exited between episodes with code " + str(exit_code)
        if self.failure is not None:
            logging.getLogger(__name__).warning(
                "Starting a fresh interPlan worker for %s after previous failure: %s",
                episode_id, self.failure)
            self.failure = None
        runtime_dir = self.run_root / "ep_plan" / "_runtime"
        command = [self.numerical_python, "-m", "ep_driver_interplan.worker",
                   "--settings", str(self.settings_path), "--output-dir", str(runtime_dir),
                   "--shared-run"]
        try:
            self.transport = RpcPipelineClient(self.numerical_python, self.settings_path,
                                               runtime_dir, worker_command=command)
            ready = self.transport.ready
            if (ready.get("protocol") != PROTOCOL or ready.get("operation") != "ready"
                    or ready.get("ok") is not True or ready.get("shared_run") is not True
                    or type(ready.get("memory_loads")) is not int or ready["memory_loads"] != 0):
                raise RuntimeError("Numerical worker did not acknowledge a new shared run")
        except BaseException as exc:
            self.poison(exc)
            raise

    def shutdown(self):
        with self.lock:
            if self.owner_pid != os.getpid() or self.closed:
                return
            self.closed = True
            self.active_lease = None
            self.active_episode = None
            if self.transport is not None:
                self.transport.close()


def _session_for(numerical_python, settings_path, output_dir):
    settings_path = Path(settings_path).expanduser().resolve()
    raw = settings_path.read_bytes()
    settings = json.loads(raw.decode("utf-8"))
    if not isinstance(settings, dict) or not settings.get("output_dir"):
        raise ValueError("A shared interPlan run needs settings.output_dir")
    shared_memory_enabled(settings)
    run_root = Path(settings["output_dir"]).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    episode_id = output_dir.name
    if output_dir.parent != run_root / "ep_plan" or _EPISODE_ID.fullmatch(episode_id) is None:
        raise ValueError("Episode output must be run_root/ep_plan/simulation_<32 lowercase hex>")
    digest = hashlib.sha256(raw).hexdigest()
    binding = (_path_key(settings_path), _interpreter_key(numerical_python))
    key = binding + (_path_key(run_root),)
    with _REGISTRY_LOCK:
        if _REGISTRY_PID != os.getpid():
            raise RuntimeError("Start interPlan shared workers in the owning sequential SDK process")
        # An edited settings file must not evade the original run's binding by
        # changing its output root. Each official invocation writes a new file.
        for existing_key, session in _RUNS.items():
            if existing_key[:2] == binding and (existing_key != key or session.settings_digest != digest):
                raise RuntimeError("interPlan run settings changed after worker registration")
        session = _RUNS.get(key)
        if session is None:
            session = _RunSession(key, numerical_python, settings_path, run_root, digest)
            _RUNS[key] = session
        return session, output_dir, episode_id


def _validate_episode_reply(response, operation, episode_id):
    if (not isinstance(response, dict) or response.get("protocol") != PROTOCOL
            or response.get("operation") != operation or response.get("ok") is not True
            or response.get("episode_id") != episode_id):
        raise RuntimeError("Numerical RPC response belongs to another episode or operation")


class SharedRpcPipelineClient:
    """An exclusive episode lease on the current SDK process's run worker."""
    def __init__(self, numerical_python, settings_path, output_dir):
        self._closed = True
        self._lease = object()
        self.counts = {}
        self.last_evidence = None
        self._session, self.output_dir, self.episode_id = _session_for(
            numerical_python, settings_path, output_dir)
        self.settings_path = self._session.settings_path
        with self._session.lock:
            session = self._session
            session.ensure_usable()
            if session.active_lease is not None:
                raise RuntimeError("Another interPlan episode already owns this run worker: "
                                   + str(session.active_episode))
            if self.episode_id in session.used_episodes:
                raise RuntimeError("An interPlan episode identity cannot be reused")
            session.used_episodes.add(self.episode_id)
            session.start(self.episode_id)
            # A retired lease must never expose a replacement worker's process.
            self._transport = session.transport
            try:
                response = session.transport.request("begin_episode", episode_id=self.episode_id,
                                                     output_dir=str(self.output_dir))
                _validate_episode_reply(response, "episode_ready", self.episode_id)
            except BaseException as exc:
                session.poison(exc)
                raise
            session.active_lease = self._lease
            session.active_episode = self.episode_id
            self._closed = False

    @property
    def process(self):
        return self._transport.process

    @property
    def log_path(self):
        return self._transport.log_path

    def _ensure_active(self):
        self._session.ensure_usable()
        if self._closed or self._session.active_lease is not self._lease:
            raise RuntimeError("This interPlan episode lease is closed or no longer active")

    def step(self, scene):
        with self._session.lock:
            self._ensure_active()
            try:
                if not isinstance(scene.frame_id, str) or not scene.frame_id.startswith(self.episode_id + ":"):
                    raise ValueError("Current scene frame does not belong to the active interPlan episode")
                plan = self._session.transport.step(scene, episode_id=self.episode_id)
                self.counts = copy.deepcopy(self._session.transport.counts)
                self.last_evidence = copy.deepcopy(self._session.transport.last_evidence)
                return plan
            except BaseException as exc:
                self._session.poison(exc)
                self._closed = True
                raise

    def close(self):
        if self._closed:
            return
        with self._session.lock:
            if self._closed:
                return
            self._closed = True
            session = self._session
            if session.owner_pid != os.getpid() or session.closed or session.failure is not None:
                return
            if session.active_lease is not self._lease:
                raise RuntimeError("Cannot release another interPlan episode's lease")
            try:
                response = session.transport.request("end_episode", episode_id=self.episode_id)
                _validate_episode_reply(response, "episode_closed", self.episode_id)
                self.counts = copy.deepcopy(response.get("counts", self.counts))
                self.last_evidence = copy.deepcopy(response.get("last_evidence", self.last_evidence))
            except BaseException as exc:
                session.poison(exc)
                raise
            session.active_lease = None
            session.active_episode = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def close_run_sessions():
    """Release this process's workers once; never touch inherited workers."""
    with _REGISTRY_LOCK:
        sessions = list(_RUNS.values())
    for session in sessions:
        try:
            session.shutdown()
        except Exception:
            # Best-effort atexit cleanup must not prevent other workers closing.
            pass


atexit.register(close_run_sessions)
