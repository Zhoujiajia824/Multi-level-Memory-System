"""Release per-scene planning state while keeping the numerical worker resident."""
import json
from pathlib import Path
import threading

from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback


class EPPlanCleanupCallback(AbstractCallback):
    """Does not modify simulation states, traffic, metrics or official callbacks."""

    def __init__(self):
        self._active_planner = None
        self._owner_thread = None
        self._lifecycle_lock = threading.RLock()

    def on_initialization_start(self, setup, planner):
        if getattr(planner, "name", lambda: "")() != "EP-Plan-Qwen3-VL-32B":
            return
        with self._lifecycle_lock:
            thread_id = threading.get_ident()
            if self._active_planner is not None:
                if self._owner_thread != thread_id:
                    raise RuntimeError("Shared interPlan evaluation requires sequential scenario execution")
                # The official runner skips on_simulation_end after propagation
                # or callback errors. Its next initialization is the sequential
                # boundary where that failed scene's lease must be released.
                self._active_planner.close()
            self._active_planner = planner
            self._owner_thread = thread_id

    def on_initialization_end(self, setup, planner):
        if getattr(planner, "name", lambda: "")() != "EP-Plan-Qwen3-VL-32B":
            return
        # This is an archive join key only.  It is not assigned to the planner,
        # adapter, SceneSnapshot, RPC packet or language-model prompt.
        scenario = setup.scenario
        provenance = dict(schema="interplan-official-scenario-provenance-1",
            scenario_token=str(scenario.token), log_name=str(scenario.log_name),
            scenario_type=str(scenario.scenario_type), planner_name=planner.name(),
            use="offline_join_to_official_metrics_only", exposed_to_planner_or_model=False)
        path = Path(planner.run_dir) / "scenario_provenance.json"
        path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

    def on_step_start(self, setup, planner):
        pass

    def on_step_end(self, setup, planner, sample):
        pass

    def on_planner_start(self, setup, planner):
        pass

    def on_planner_end(self, setup, planner, trajectory):
        pass

    def on_simulation_start(self, setup):
        pass

    def on_simulation_end(self, setup, planner, history):
        if getattr(planner, "name", lambda: "")() == "EP-Plan-Qwen3-VL-32B":
            with self._lifecycle_lock:
                if self._active_planner is not None and self._owner_thread != threading.get_ident():
                    raise RuntimeError("Shared interPlan scenario ended on another thread")
                planner.close()
                if self._active_planner is planner:
                    self._active_planner = None
                    self._owner_thread = None
