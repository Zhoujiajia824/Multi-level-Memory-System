"""Frozen official benchmark conditions; EP-Plan settings are kept separate.

This module stays importable in the official SDK's Python environment. Heavy
numerical validation is imported only by the numerical worker.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "config" / "interplan" / "official.json"
HYBRID = ROOT / "config" / "interplan" / "hybrid.json"
HYBRID_PROMPTS = HYBRID.with_name("prompts.yaml")


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_profile(path=PROFILE):
    profile = read_json(path)
    expected = dict(protocol="interplan-official-80-ep-plan-1", seed=0,
                    scenario_filter="interplan10", scenario_count=80,
                    scenario_duration_s=30.0,
                    simulation="default_interplan_benchmark",
                    observation="idm_modified_agents_observation",
                    ego_controller="two_stage_controller",
                    metric_aggregator="benchmark_weighted_average")
    for name, value in expected.items():
        if type(profile.get(name)) is not type(value) or profile[name] != value:
            raise ValueError("Official interPlan condition changed: " + name)
    if len(profile.get("evaluation_logs", [])) != 7:
        raise ValueError("The official 80-scene log inventory must contain seven logs")
    return profile


METHOD = "full_ep_plan"
NO_MEMORY_METHOD = "ep_plan_no_memory"


def method_for(memory_retrieval):
    if type(memory_retrieval) is not bool:
        raise ValueError("memory_retrieval must be a JSON boolean")
    return METHOD if memory_retrieval else NO_MEMORY_METHOD


def shared_memory_enabled(settings):
    """Check the run binding before opening any library or cache."""
    enabled = settings.get("memory_retrieval", True)  # pre-switch frozen runs always used memory
    if settings.get("method", METHOD) != method_for(enabled):
        raise ValueError("Frozen method and memory_retrieval disagree")
    if settings.get("memory_runtime_mode", "run_shared") != ("run_shared" if enabled else "disabled"):
        raise ValueError("Frozen worker memory mode and memory_retrieval disagree")
    if enabled and not settings.get("frozen_memory_cache"):
        raise ValueError("A shared interPlan run needs an authenticated frozen_memory_cache")
    if not enabled and "frozen_memory_cache" in settings:
        raise ValueError("A no-memory run cannot bind a frozen_memory_cache")
    return enabled


def planning_parameters(parameters, profile=None, dino_model=None, dino_device="cpu", *,
                        debug_trajectories=False, memory_retrieval=False):
    """Prepare this planner, without replacing official simulation conditions."""
    profile = load_profile() if profile is None else profile
    config = copy.deepcopy(parameters)
    config.update(platform="interplan", scenario="interplan",
                  parameter_version="interplan-2.4.0-pdm-mpc")
    config.pop("navsim_execution", None)
    config.pop("navsim_execution_refinement", None)
    config["clock"].update(physics_hz=10, planner_hz=10, fast_hz=1, episode_seconds=30)
    config["prediction"].update(horizon_s=3.0, step_s=0.1, diagnostic_horizon_s=3.9)
    config["quality"]["weights"] = dict(progress=5, ttc=5, comfort=2)
    config["perception"]["fully_occluded_in_current_planning"] = True
    config["memory"].update(read_enabled=memory_retrieval, write_enabled=False, mode="formal")
    config["models"].update(fast_backend="server", reflection_backend="server")
    # Do not inherit execution switches from older shared parameter files.
    for old in ("no_feasible_plan", "independent_risk_alarm_with_feasible_plan"):
        config["execution"].pop(old, None)
    config["execution"].update(control_source="selected_trajectory",
        invalid_fast_answer="clear_entire_semantics_base_pdm", network_failure_without_answer="base_pdm",
        reflection_control_effect="same_frame_strict_improvement")
    if memory_retrieval:
        config["dino"]["model"] = str(Path(dino_model or config["dino"]["model"]).resolve())
        config["dino"].update(device=dino_device, local_files_only=True)
    else:
        config["dino"] = {"model": None, "device": "cpu", "local_files_only": True}
    config["diagnostics"].update(enabled=True, dino=memory_retrieval)
    config["interplan"] = dict(
        protocol=profile["protocol"], seed=0, model_identity="Qwen3-VL-32B",
        semantic_hz=1, method=method_for(memory_retrieval),
        reflection_trigger="valid_finite_candidate_score_below_threshold",
        reflection_budget="once_per_event_per_decision_window", memory_read_only=True,
        evaluation_logs=profile["evaluation_logs"],
        evaluation_tokens=profile.get("evaluation_base_tokens", []),
        image_condition="current_simulated_bev_only_no_logged_rgb",
        temporary_oncoming_borrowing=dict(enabled=True, allow_unknown_virtual_divider=True),
        unimplemented_maneuvers=[],
        numerical_integration_substep_s=0.02)
    # The SDK process freezes the same full method that numerical preflight validates.
    overlay = read_json(HYBRID)
    config["prediction"].update(overlay.pop("prediction"))
    config.update(overlay)
    config["planner"] = dict(backend="pdm_mpc")
    config["models"]["output_protocol"] = "driving-decision-4.0"
    pdm = config["pdm"]
    pdm["debug_trajectories"] = debug_trajectories
    config["quality"]["minimum_score"] = pdm["reflection_threshold"]
    config["interplan"]["reflection_threshold"] = pdm["reflection_threshold"]
    return config


def load_planning_config(parameters_path, dino_model=None, dino_device="cpu", *, memory_retrieval=None):
    from .hybrid.validation import validate
    source = read_json(parameters_path)
    if source.get("platform") == "interplan":
        config = source
        if memory_retrieval is not None and source["memory"]["read_enabled"] is not memory_retrieval:
            raise ValueError("Frozen planning parameters disagree with memory_retrieval")
        if dino_model is not None and source["memory"]["read_enabled"]:
            config["dino"]["model"] = str(Path(dino_model).resolve())
        config["dino"]["device"] = dino_device
    else:
        config = planning_parameters(source, dino_model=dino_model, dino_device=dino_device,
                                     memory_retrieval=False if memory_retrieval is None else memory_retrieval)
    return validate(config)


def load_model_settings(models_config, prompts_config, config=None):
    import yaml
    from .hybrid.models import load_system_prompts
    settings = yaml.safe_load(Path(models_config).read_text(encoding="utf-8-sig"))
    if not isinstance(settings, dict) or settings.get("model_identity") != "Qwen3-VL-32B":
        raise ValueError("Declare the actual deployed weights as model_identity: Qwen3-VL-32B")
    if config is None:
        config = load_planning_config(ROOT/"config/parameters.json")
    if Path(prompts_config).resolve() == ROOT/"config/prompts.yaml":
        prompts_config = HYBRID_PROMPTS
    prompts = load_system_prompts(prompts_config, config)
    roles = {}
    for role in ("fast", "reflection"):
        row = copy.deepcopy(settings.get(role, {}))
        if row.get("backend") != "server" or not row.get("model") or not row.get("base_url"):
            raise ValueError("Both roles must use the configured Qwen3-VL-32B server")
        if type(row.get("max_tokens")) is not int or row["max_tokens"] < 4096:
            raise ValueError("Provide an explicit output budget of at least 4096 tokens")
        timeout = row.get("timeout_s", 180)
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid model request timeout")
        row.update(system_prompt=prompts[role], model_identity="Qwen3-VL-32B",
                   model_request_policy=dict(request_timeout_s=timeout,
                       total_deadline_s=timeout, transport_retry_limit=0))
        roles[role] = row
    for key in ("model", "base_url"):
        if roles["fast"][key] != roles["reflection"][key]:
            raise ValueError("Decision and reflection must share the declared 32B service: " + key)
    return roles


def sha256_file(path, canonical_newlines=False):
    data = Path(path).read_bytes()
    if canonical_newlines:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def source_fingerprint(root=ROOT):
    """Freeze runnable source without Git state, timestamps or bytecode caches."""
    root = Path(root)
    digest = hashlib.sha256()
    paths = sorted((root / "src").rglob("*.py")) + [
        root / "scripts/run_interplan.py", root / "config/interplan/official.json",
        root / "config/interplan/planner/ep_plan_interplan.yaml",
        root / "config/interplan/hybrid.json", root / "config/interplan/prompts.yaml"]
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()
