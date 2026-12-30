"""Source-bound numeric planning; no simulator calls or driving-policy bypass.

The official agent owns physical stepping and actuator acknowledgement. This
module composes the inherited paper planner, representations and model protocol
without importing the historical runner or its background reflection queue.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .contracts import ContractError, FrameStamp, TimeGrid, finite
from .trajectory import TrajectoryPacket
from nine_grid.contracts import (SceneSnapshot, VERSION, ReflectionTask,
                                 RetrievalResult, plain, KINEMATIC_OBSERVATION_PROTOCOL)
from nine_grid.goals import build_goal_reference
from nine_grid.memory import MemoryStore
from nine_grid.models import (VisionClient, CommunicationFailure, build_prompt,
                              model_image_paths, parse_answer,image_caption_bindings,IMAGE_CAPTION_PROTOCOL)
from nine_grid.planner_factory import create_planner
from nine_grid.paths import filesystem_path
from nine_grid.planning_context import prepare_planning_context
from nine_grid.prediction import Predictor
from nine_grid.perception_scope import VERSION as PERCEPTION_SCOPE_VERSION, bev_viewport_settings
from nine_grid.object_scope import VERSION as LANE_SCOPE_VERSION
from nine_grid.lane_roles import ASSIGNMENT_PROTOCOL
from nine_grid.planning_objects import (VERSION as PLANNING_SCOPE_VERSION,
                                        validate_planning_object_config)
from nine_grid.quality import evaluate
from nine_grid.representations import (DINOExtractor, NineGridBuilder,
    build_representations, render_goal_overlay, valid_dino_signature,
    FEATURE_VERSION,GRID_REPRESENTATION_VERSION)
from nine_grid.retrieval import retrieve
from nine_grid.control_envelope import ControlEnvelope

PIPELINE_VERSION = "fail2drive-numeric-pipeline-3.0"
MODES = ("A_base", "B_model", "C0_reflection", "C_memory")


def _transport_control_envelope_binding(config):
    """Check unchanged Agent-injected metadata; this is not source certification."""
    value=config.get("execution",{}).get("control_envelope_binding")
    if value is None:return None
    if (not isinstance(value,Mapping)
            or value.get("schema_version")!="fail2drive-authenticated-control-envelope-binding-1.0"
            or value.get("release_schema_version") not in ("fail2drive-runtime-controller-4.0",
                "fail2drive-runtime-controller-4.1","fail2drive-runtime-controller-4.2")
            or value.get("verified_by")!="sealed_runtime_calibration_loader"
            or value.get("scalar_limits_are_outer_bounds_only") is not True):
        raise ContractError("malformed Agent-injected control-envelope transport binding")
    try:bound=ControlEnvelope(config.get("mpc",{}).get("control_envelope"))
    except ValueError as exc:raise ContractError("Agent-injected control envelope is missing or invalid") from exc
    for key in ("descriptor_sha256","release_file_sha256","response_evidence_sha256"):
        digest=value.get(key)
        if not isinstance(digest,str) or len(digest)!=64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ContractError("Agent-injected control envelope lacks "+key)
    if value["descriptor_sha256"]!=bound.descriptor_sha256:
        raise ContractError("numeric control envelope changed after Agent authentication")
    return deepcopy(dict(value))


class _Artifacts:
    def __init__(self, root):
        self.root = filesystem_path(root)
        self.root.mkdir(parents=True, exist_ok=False)

    def save(self, name, value):
        target = (self.root / name).resolve()
        if not target.is_relative_to(self.root):
            raise ContractError("planning artifact leaves its route directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(plain(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(target)
        return str(target)

    def append(self, name, value):
        with (self.root / (name + ".jsonl")).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(plain(value), ensure_ascii=False, allow_nan=False) + "\n")


@dataclass(frozen=True)
class PipelineResult:
    source: FrameStamp
    packet: TrajectoryPacket
    new_plan: bool
    artifact_root: str
    pipeline_status: str
    selection: dict | None = None

    def to_wire(self):
        return {"source": asdict(self.source), "packet": asdict(self.packet),
                "new_plan": self.new_plan, "artifact_root": self.artifact_root,
                "pipeline_status": self.pipeline_status,
                **({"selection": self.selection} if self.selection is not None else {})}


def _valid_score(quality):
    value = getattr(quality, "score", None)
    return (getattr(quality, "valid", None) is True and type(value) in (float, int)
            and math.isfinite(value) and 0 <= value <= 1)


def eligible_for_reflection(plan, quality, threshold):
    return (plan.valid is True and plan.frame_id == quality.frame_id
            and _valid_score(quality) and quality.score < threshold)


def _object_input_contract(config):
    """Archive actual current modules and separate candidate/optimizer scopes."""
    base = validate_planning_object_config(config.get("planning_objects"))
    shared = Path(__file__).resolve().parents[1]/"nine_grid"
    names = ("perception_scope.py","object_scope.py","lane_roles.py","prediction.py",
             "planning_objects.py","planning_context.py","models.py","goals.py")
    return {"perception_candidates":{"version":PERCEPTION_SCOPE_VERSION,
            "selection":"all_base_lane_scope_objects_union_current_BEV_dynamic_body_intersection",
            "bev_viewport":bev_viewport_settings(),"extra_BEV_kinds":["vehicle","bicycle","pedestrian"],
            "conditional_extra_BEV_obstacles":{"semantic_kind":"static_obstacle",
                "public_native_actor_type_prefix":"walker.animal.","current_source_evidence_required":True,
                "unmarked_static_obstacles":"base_lane_scope_only"}},
        "base_lane_scope":{"version":LANE_SCOPE_VERSION,"front_m":base["front_m"],"rear_m":base["rear_m"],
            "geometry":"along_unique_public_current_and_authorized_adjacent_ego_forward_lane_chains;not_circular_radius",
            "native_geometry_direction_and_identity_unchanged":True,
            "opposing_corridor":"only_if_scope_confirms_current_public_crossing_permission_and_finite_navigation_return",
            "kinds":["vehicle","bicycle","pedestrian","static_obstacle"]},
        "mpc_optimization":{"version":PLANNING_SCOPE_VERSION,"selection":"all_base_lane_scope_objects_union_model_attention",
            "attention_expansion_enabled":base["include_attention"],"maximum_attention_added":base["max_attention_objects"],
            "A_base":"base_lane_scope_only","direct_conflict_diagnostics":"inside_base_lane_scope_only;no_extra_candidate_expansion",
            "eight_direction_representatives":"retrieval_and_display_only;do_not_truncate_base_objects"},
        "prediction_and_quality":"all_perception_candidates;not_automatic_MPC_object_admission",
        "observed_mobile_obstacle_prediction":"existing_free_CTRA_EKF;no_motor_lane_intent;SDK_or_three_consecutive_current_center_observations",
        "non_ego_acceleration_observation":{"protocol":KINEMATIC_OBSERVATION_PROTOCOL,
            "source":"consecutive_public_candidate_velocity_interval;raw_SDK_derivative_retained_as_diagnostic",
            "first_or_gap":"unknown;zero_mean_filter_prior_not_measured_zero;model_and_grid_missing_mask",
            "unobserved_CTRA_initial_acceleration_prior_variance_m2ps4":config.get('prediction',{}).get('unobserved_acceleration_variance_m2ps4',1.),
            "unobserved_Singer_initial_acceleration_prior_variances_m2ps4":[
                config.get('prediction',{}).get('pedestrian_initial_variances',[.1]*6)[i] for i in (2,5)],
            "filter_measurements":"position_and_velocity_innovations;no_duplicate_derived_acceleration_measurement",
            "scope_and_legacy_features_unchanged":True},
        "physical_height_gate":"exclude_only_clearly_below_local_native_ground;unknown_height_keeps_original_policy;not_occlusion_perception",
        "memory_scope_compatibility":{"feature_version":FEATURE_VERSION,
            "grid_representation_version":GRID_REPRESENTATION_VERSION,"assignment_protocol":ASSIGNMENT_PROTOCOL,
            "policy":"scope_changes_require_current_feature_and_grid_protocols;DINO_weight_identity_alone_does_not_prove_input_scope_equivalence"},
        "source_modules":{name:{"relative_path":"src/nine_grid/"+name,
            "sha256":hashlib.sha256((shared/name).read_bytes()).hexdigest()} for name in names}}


class NumericPipeline:
    """20Hz observations, source-bound1/2/10Hz plans and1Hz semantic inputs.

    Every model/reflection call completes while the official world is paused.
    A reflection branches the *same* planner class from pre-first-solve logical
    state; replacing its entire instance prevents goal-order and warm-state
    contamination. No score is synthesized for missing or illegal evidence.
    """
    def __init__(self, config, model_settings, *, output_dir, execution_mode="A_base",
                 memory_read_dir=None, planner_factory=None, predictor=None,
                 extractor=None, grid_builder=None, fast_client=None,
                 reflection_client=None, representations_builder=None,
                 evaluator=None, retriever=None, memory_store=None,
                 worker_timeout_s=240., non_model_reserve_s=60.):
        if execution_mode not in MODES or not isinstance(config, Mapping):
            raise ContractError("unknown numeric execution mode or malformed parameters")
        self.config = deepcopy(dict(config))
        self.mode = execution_mode
        self.experiment_group = self.config.get("planner", {}).get("experiment_group")
        if self.experiment_group is not None:
            from nine_grid.pdm_config import check_experiment
            check_experiment(self.config, self.mode)
        self.is_pdm = self.config.get("planner", {}).get("backend") in ("pdm", "pdm_mpc")
        execution = self.config.setdefault("execution", {})
        if not isinstance(execution, dict):
            raise ContractError("execution parameters must be an object")
        unknown = set(execution) - {"control_source", "control_envelope_binding", "invalid_fast_answer",
                                    "network_failure_without_answer", "reflection_control_effect",
                                    "reflection_failed_admission"}
        supported = ("mpc_iterate", "selected_trajectory") if self.is_pdm else ("mpc_iterate",)
        if unknown or execution.get("control_source", "mpc_iterate") not in supported:
            raise ContractError(f"unsupported execution parameters or control source: {sorted(unknown)}")
        input_policy = {key: deepcopy(self.config.get(key, {})) for key in ("execution", "memory", "models")}
        if self.is_pdm:
            from nine_grid.pdm_config import configure_pdm
            from nine_grid.pdm_runtime import PDMRuntime
            from nine_grid.pdm_models import system_prompts
            from nine_grid.pdm_parameters import continuous_mode
            from nine_grid.pdm_protocol import decision_response_format
            self.config = configure_pdm(self.config)
            execution = self.config["execution"]
            self.pdm_runtime = PDMRuntime(self.config)
            self._window_raw = None
            self._pdm_timings = {}
            model_settings = deepcopy(model_settings or {})
            for role, prompt in system_prompts(self.config).items():
                settings = model_settings.setdefault(role, {})
                settings["system_prompt"] = prompt
                if settings.get("backend") == "server":
                    decoding = self.config["pdm"]["model_decoding"]
                    settings.setdefault("temperature", decoding["temperature"])
                    if decoding["structured_output"]:
                        settings["response_format"] = decision_response_format(continuous_mode(self.config, role))
        execution.update(
            control_source="selected_trajectory" if self.is_pdm else "mpc_iterate",
            reflection_control_effect=("one_same_planner_branch_quality_comparison"
                if self.mode in ("C0_reflection", "C_memory") else "disabled"),
            reflection_failed_admission="retain_first_candidate_no_second_reflection")
        self.config.setdefault("memory", {}).update(read_enabled=self.mode == "C_memory",
            write_enabled=False, mode="formal", snapshot_scope="episode")
        if self.config.get("diagnostics", {}).get("enabled", True) is not True or self.config.get("diagnostics", {}).get("dino", True) is not True:
            raise ContractError("Fail2Drive experiment planning retains representations, DINO and quality diagnostics")
        clock, mpc = self.config.get("clock", {}), self.config.get("mpc", {})
        self.grid = TimeGrid(world_hz=clock.get("physics_hz", 20),
                             replan_hz=clock.get("planner_hz", 10),
                             mpc_hz=10, semantic_hz=clock.get("fast_hz", 1),
                             horizon_steps=mpc.get("horizon_steps", 30))
        if (self.grid.world_hz != 20 or self.grid.semantic_hz != 1
                or not math.isclose(finite(mpc.get("step_s", .1), "mpc.step_s"), .1, rel_tol=0, abs_tol=1e-12)):
            raise ContractError("Fail2Drive planning requires20Hz world,10Hz controls and1Hz semantics")
        numerical_substeps = mpc.get("physics_substeps", 5)
        if type(numerical_substeps) is not int or numerical_substeps < 1:
            raise ContractError("MPC numerical integration substeps must be a positive integer")
        self.config.setdefault("mpc", {})["physics_substeps"] = numerical_substeps
        self.control_envelope_binding=_transport_control_envelope_binding(self.config)
        prediction=self.config.setdefault('prediction',{})
        prior=finite(prediction.setdefault('unobserved_acceleration_variance_m2ps4',1.),
                     'prediction.unobserved_acceleration_variance_m2ps4')
        if prior<=0:raise ContractError('unobserved actor acceleration prior variance must be positive')
        self.threshold = finite(self.config.get("quality", {}).get("minimum_score", .7), "quality.minimum_score")
        if not 0 <= self.threshold <= 1:
            raise ContractError("quality threshold must lie in[0,1]")
        self._factory = planner_factory or create_planner
        self.planner = self._factory(self.config)
        self._pending_pdm_state = None
        self.reference_planner = None if self.is_pdm else self._factory(self.config)
        if self.reference_planner is self.planner:
            raise ContractError("execution and unconditioned reference planners must be independent")
        self.predictor = predictor if predictor is not None else Predictor(self.config)
        self.grids = grid_builder if grid_builder is not None else NineGridBuilder(self.config)
        dino = self.config.get("dino", {})
        self.extractor = extractor if extractor is not None else DINOExtractor(
            dino.get("model", "models/dinov2-base"), device=dino.get("device", "cpu"),
            local_files_only=dino.get("local_files_only", True))
        self._representations = representations_builder or build_representations
        self._evaluate = evaluator or evaluate
        self._retrieve = retriever or retrieve
        self.fast = self._client("fast", model_settings, fast_client, self.mode != "A_base")
        self.reflection = self._client("reflection", model_settings, reflection_client,
                                       self.mode in ("C0_reflection", "C_memory"))
        self.call_budget = self._call_budget(worker_timeout_s, non_model_reserve_s)
        maximum_tokens = max((row["max_tokens"] for row in self.call_budget["roles"].values()), default=0)
        original_limit = self.config.get("models", {}).get("answer_max_characters", 6000)
        if type(original_limit) is not int or original_limit < 1:
            raise ContractError("answer_max_characters must be a positive integer")
        self.config.setdefault("models", {}).update(
            answer_max_characters=max(original_limit, 8*maximum_tokens),
            fast_backend=self.fast.settings.get("backend", "off"),
            reflection_backend=self.reflection.settings.get("backend", "off"),
            max_total_attempts=max((row["max_attempts"] for row in self.call_budget["roles"].values()), default=0))
        if self.mode == "C_memory" and memory_store is None:
            if memory_read_dir is None or not Path(memory_read_dir).is_dir():
                raise ContractError("C_memory requires an explicit, existing frozen memory library")
        self.store = memory_store if memory_store is not None else MemoryStore(
            memory_read_dir if self.mode == "C_memory" else None, None)
        if getattr(self.store, "write_dir", None) is not None:
            raise ContractError("evaluation planning does not write a memory library")
        self.records = self.store.snapshot() if self.mode == "C_memory" else []
        self.writer = _Artifacts(output_dir)
        self._first = self._last = self._packet = self._active_answer = None
        self._selection = None
        self._semantic_request = 0
        self._closed = False
        self.counts = dict(observations=0, plans=0, semantic_frames=0, fast_calls=0,
                           reflection_calls=0, retrieval_calls=0, reflection_selected=0,
                           invalid_answers=0, communication_failures=0)
        self.writer.save("configuration.json", {"schema_version": PIPELINE_VERSION,
            "parameters": self.config, "execution_mode": self.mode, "experiment_group": self.experiment_group,
            "input_parameter_policy": input_policy,
            "effective_policy_overrides": {key: self.config[key] for key in input_policy},
            "models": {"fast": self.fast.settings, "reflection": self.reflection.settings},
            "model_call_budget": self.call_budget,
            "control_envelope_binding":self.control_envelope_binding,
            "object_input_contract":_object_input_contract(self.config),
            "memory_read_dir": str(memory_read_dir) if self.mode == "C_memory" else None,
            "memory_snapshot_id": getattr(self.store, "snapshot_id", ""),
            "memory_records": [{"id": r["id"], "revision": r.get("revision")} for r in self.records],
            "memory_excluded": getattr(self.store, "audit", []),
            "protocol": {"normal_retrieval": False, "reflection_trigger": ("valid score below threshold, once per event" if self.is_pdm
                             else "valid parsed first answer and valid finite q below threshold"),
                         "reflection_requires_nonempty_first_semantics":not self.is_pdm,
                         "reflection_trigger_source":"pdm.reflection_threshold" if self.is_pdm else "current paper sections/03_framework.tex eq:reflection_gate and algorithm gate; y0 nonempty",
                         "maximum_reflections_per_source": 1,
                         "reflection_selection": "strict score improvement" if self.is_pdm else "executable and valid comparable q not worse than first; no repeated minimum-score gate",
                         "control_source": execution["control_source"],
                         "world_driver": "official evaluator only", "memory_write": False}})

    @staticmethod
    def _client(role, settings, supplied, enabled):
        selected = deepcopy(dict(settings.get(role, {}))) if isinstance(settings, Mapping) else {}
        if not enabled:
            return VisionClient(role, {"backend": "off"})
        for key, value in dict(max_attempts=1, timeout_s=80., wall_budget_s=80., max_tokens=16384).items():
            selected.setdefault(key, value)
        if supplied is not None:
            client = supplied
        else:
            client = VisionClient(role, selected)
        if not client.enabled:
            raise ContractError(role + " model is disabled for the selected execution mode")
        identity = str(client.settings.get("model", "")).lower()
        if "qwen3" not in identity or "vl" not in identity or "32b" not in identity:
            raise ContractError("both configured semantic roles must declare Qwen3-VL-32B")
        return client

    def _call_budget(self, worker_timeout_s, non_model_reserve_s):
        worker = finite(worker_timeout_s, "worker_timeout_s")
        reserve = finite(non_model_reserve_s, "non_model_reserve_s")
        if worker <= 0 or reserve <= 0:
            raise ContractError("worker timeout and non-model reserve must be positive")
        roles = {}
        for role, client in (("fast", self.fast), ("reflection", self.reflection)):
            if not client.enabled:
                continue
            settings = client.settings
            attempts = settings.get("max_attempts", 1)
            timeout = finite(settings.get("timeout_s", 80.), role+".timeout_s")
            tokens = settings.get("max_tokens", 16384)
            if type(attempts) is not int or not 1 <= attempts <= 6 or timeout <= 0:
                raise ContractError("invalid model timeout or attempts")
            if type(tokens) is not int or not 1 <= tokens <= 65536:
                raise ContractError("model max_tokens must be an integer in[1,65536]")
            wall = settings.get("wall_budget_s", 80.)
            uncapped = timeout*attempts+sum(2**attempt for attempt in range(attempts-1))
            capped = uncapped
            if wall is not None:
                wall = finite(wall, role+".wall_budget_s")
                if wall <= 0:
                    raise ContractError("model wall budget must be positive")
                capped = min(capped, wall)
            roles[role] = dict(max_attempts=attempts, timeout_s=timeout, max_tokens=tokens,
                wall_budget_s=wall, request_and_backoff_upper_bound_s=uncapped,
                effective_upper_bound_s=capped)
        total = sum(row["effective_upper_bound_s"] for row in roles.values())+reserve
        if total >= worker:
            raise ContractError("semantic calls plus numerical reserve can outlast the numeric worker timeout")
        return dict(worker_timeout_s=worker, non_model_reserve_s=reserve, roles=roles,
                    combined_upper_bound_s=total, source_policy="one frozen observation; no clock rebinding")

    def _validate(self, scene, source):
        if self._closed or not isinstance(scene, SceneSnapshot) or not isinstance(source, FrameStamp):
            raise ContractError("open pipeline, validated scene and source stamp are required")
        if (scene.frame_id != source.frame_id or scene.version != VERSION or scene.coordinates != "world_xy_m"
                or not math.isclose(finite(scene.time, "scene.time"), source.episode_time_s, rel_tol=0, abs_tol=1e-8)):
            raise ContractError("numeric scene identity/time/coordinates differ from its frozen source")
        if self._last is not None and (source.episode_id != self._last.episode_id
                or source.episode_start_elapsed_s != self._last.episode_start_elapsed_s
                or source.world_frame != self._last.world_frame + 1
                or not math.isclose(source.world_elapsed_s-self._last.world_elapsed_s, 1/self.grid.world_hz, rel_tol=0, abs_tol=1e-6)):
            raise ContractError("observations must be consecutive within one route episode")
        for name in ("position", "velocity", "acceleration"):
            values = np.asarray(getattr(scene.ego, name), float)
            if values.shape != (2,) or not np.isfinite(values).all():
                raise ContractError("ego center " + name + " is missing or invalid")
        if (scene.ego.wheelbase_m is None or scene.ego.rear_axle_to_center_m is None
                or scene.drivable is None or scene.drivable.is_empty):
            raise ContractError("measured vehicle geometry and drivable road are required")

    def _packet_for(self, plan, source, scene):
        p = self.config.get("mpc", {})
        return TrajectoryPacket.from_core_plan(plan, source, self.grid,
            source_state=[*scene.ego.position, scene.ego.heading, float(np.linalg.norm(scene.ego.velocity))],
            core_step_s=p.get("step_s", .1), core_physics_substeps=p.get("physics_substeps", 5),
            acceleration_bounds_mps2=(p.get("acceleration_min_mps2", -6.), p.get("acceleration_max_mps2", 3.)),
            steering_abs_max_rad=p.get("steering_abs_max_rad", .6))

    @staticmethod
    def _require_quality_source(quality, scene):
        if (getattr(quality, "frame_id", None) != scene.frame_id
                or getattr(quality, "version", None) != VERSION
                or not math.isclose(finite(getattr(quality, "time", None), "quality.time"),
                                    scene.time, rel_tol=0, abs_tol=1e-8)):
            raise ContractError("quality report does not belong to the frozen planning source")
        return quality

    def _model_call(self, client, scene, reps, *, task=None, retrieval=None, answer_validation=None):
        role = "reflection" if task is not None else "fast"
        # No retrieval argument is passed on the normal-decision path.
        if self.is_pdm:
            from nine_grid import pdm_models
            prompt = pdm_models.build_prompt(scene, reps, retrieval=retrieval, reflection=task, config=self.config)
            parse = pdm_models.parse_answer
        else:
            parse = parse_answer
            prompt = build_prompt(scene, reps, retrieval=retrieval, reflection=task,answer_validation=answer_validation) if task is not None else build_prompt(scene, reps)
        images = model_image_paths(scene, reps)
        event = {"frame_id": scene.frame_id, "time": scene.time, "role": role,
                 "prompt": prompt, "images": images,
                 "image_caption_protocol":IMAGE_CAPTION_PROTOCOL,"image_bindings":image_caption_bindings(images),
                 "image_sha256": [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in images]}
        self.writer.append("model_inputs", event)
        started, attempts = time.perf_counter(), getattr(client, "attempts", 0)
        raw, answer, error = None, None, None
        self.counts[role + "_calls"] += 1
        try:
            raw = client.call(prompt, images)
            answer = parse(raw, scene, role,
                self.config.get("models", {}).get("answer_max_characters", 6000),
                reference=scene.diagnostics["goal_reference"], config=self.config)
        except CommunicationFailure as exc:
            self.counts["communication_failures"] += 1
            raw = getattr(client, "last_response_text", None)  # Audit only; never parse partial output.
            error = {"kind": "communication_failure", "message": str(exc)}
        except ValueError as exc:
            self.counts["invalid_answers"] += 1
            error = {"kind": "invalid_answer", "message": str(exc)}
            if isinstance(getattr(exc,"diagnostic",None),dict):
                error["validation"]=deepcopy(exc.diagnostic)
        event.update(raw=raw, answer=plain(answer), error=error,
                     attempt_diagnostics=deepcopy(getattr(client, "last_call_diagnostics", [])),
                     attempts=getattr(client, "attempts", attempts)-attempts,
                     wall_seconds=time.perf_counter()-started)
        self.writer.append("model_outputs", event)
        return answer, raw, error

    def _reflection_memory(self, scene, reps, times):
        retrieval = RetrievalResult(scene.frame_id, time=scene.time,
            snapshot_id=getattr(self.store, "snapshot_id", ""))
        error = None
        if self.mode == "C_memory":
            checkpoint = time.perf_counter()
            self.counts["retrieval_calls"] += 1
            try:
                retrieval = self._retrieve(reps, self.records,
                    snapshot_id=getattr(self.store, "snapshot_id", ""), config=self.config)
                if (retrieval.frame_id != scene.frame_id
                        or not math.isclose(finite(retrieval.time, "retrieval.time"),
                                            scene.time, rel_tol=0, abs_tol=1e-8)):
                    raise ContractError("retrieval query does not belong to the frozen source")
            except (ValueError, RuntimeError, OSError) as exc:
                retrieval = None
                error = {"kind": "retrieval_unavailable", "message": str(exc)}
            times["retrieval_s"] = time.perf_counter()-checkpoint
        self.writer.append("retrieval", {"frame_id": scene.frame_id, "time": scene.time,
            "enabled": self.mode == "C_memory", "retrieval": retrieval, "error": error})
        return retrieval, error

    def _capture(self, scene, source, times, captures):
        directory = self.writer.root / "captures" / str(source.world_frame)
        checkpoint = time.perf_counter()
        reps = self._representations(scene, directory, self.extractor, grid_builder=self.grids)
        if reps.frame_id != scene.frame_id or not math.isclose(reps.time, scene.time, rel_tol=0, abs_tol=1e-8):
            raise ContractError("representations do not belong to this semantic source")
        model_image_paths(scene, reps)  # Validate the same RGB/BEV assets in all groups.
        feature = np.asarray(reps.bev_feature, dtype=np.float32)
        if (feature.shape != (768,) or not np.isfinite(feature).all()
                or np.linalg.norm(feature) < 1e-8 or not valid_dino_signature(reps.dino_signature)):
            raise ContractError("the retained DINO representation needs a finite768D feature and weight identity")
        dino_path = directory / "dino.npy"
        np.save(dino_path, feature, allow_pickle=False)
        times["representations_s"] = time.perf_counter()-checkpoint
        captures["scene_json"] = self.writer.save("captures/"+str(source.world_frame)+"/scene.json", scene)
        captures.update(bev=reps.bev_path, feature_image=reps.feature_image_path, grid=reps.grid_path,
            dino=str(dino_path), occupancy=[str(p) for p in directory.glob("*_occupancy.npz")])
        self.writer.save("captures/"+str(source.world_frame)+"/representations.json", {
            "frame_id": scene.frame_id, "time": scene.time, "assets": captures,
            "dino_signature": reps.dino_signature, "dino_shape": list(feature.shape),
            "occupancy_shape": list(np.shape(reps.occ)), "occupancy_config": reps.occupancy_config,
            "coordinates": reps.coordinates, "version": reps.version})
        return reps

    def _pdm_cycle(self, scene, source, due, times, captures, event, overlay_stages):
        """One world observation, one prediction and one immutable base batch."""
        from nine_grid.pdm_goals import build_goal_reference as pdm_reference

        start = time.perf_counter()
        frozen, predictions = prepare_planning_context(scene, self.config, predictor=self.predictor)
        self.planner.annotate(frozen, predictions)
        times["prediction_s"] = time.perf_counter() - start
        self.writer.append("predictions", predictions)

        def observe():
            self._semantic_request += 1
            frozen.diagnostics["goal_reference"] = pdm_reference(frozen, self.config, self._semantic_request)
            return self._capture(frozen, source, times, captures)

        raw = error = reps = None
        if due:
            self.pdm_runtime.new_window()
            self.counts["semantic_frames"] += 1
            reps = observe()
            if self.fast.enabled:
                start = time.perf_counter()
                self._active_answer, raw, error = self._model_call(self.fast, frozen, reps)
                self._window_raw = raw
                times["fast_model_s"] = time.perf_counter() - start

        regular_answer = self._active_answer
        start = time.perf_counter()
        first = self.planner.solve(frozen, predictions, regular_answer)
        times["planning_s"] = time.perf_counter() - start
        stages = [self.planner.stage]
        first_quality = self._require_quality_source(stages[0].quality, frozen)
        baseline = {key: first.diagnostics["pdm"][key] for key in
                    ("reference_m", "reference_source", "reference_valid")}
        if not first.valid or not _valid_score(first_quality):
            self.writer.append("quality", dict(frame_id=scene.frame_id, first=first_quality,
                                               reference=baseline, pdm=first.diagnostics["pdm"]))
            raise ContractError("PDM has no comparable trajectory: " + str(first_quality.reasons))
        packet = self._packet_for(first, source, frozen)
        selected, quality = first, first_quality
        q0 = first_quality.score
        low = eligible_for_reflection(first, first_quality, self.threshold)
        metrics = first_quality.metrics
        reasons = [k for k, v in metrics.get("gates", {}).items() if not v]
        reasons += [k for k in ("progress", "ttc", "comfort") if metrics.get(k, 1.) < 1.]
        decision = dict(q0=q0, q1=None, low=low, triggered=False, adopted=False, suppressed=False,
                        retrieved=False, reason="disabled" if low else "threshold_met")
        retrieval = None
        if self.reflection.enabled and low:
            decision["suppressed"] = self.pdm_runtime.repeated(first, first_quality, reasons, frozen)
            decision["reason"] = "same_event" if decision["suppressed"] else "valid_low_score"
            if not decision["suppressed"]:
                decision.update(triggered=True)
                event.update(triggered=True, first_score=q0, reasons=reasons)
                state = self.planner.export_reference_state()
                try:
                    if reps is None:
                        reps = observe()
                    decision["retrieved"] = self.mode == "C_memory"
                    retrieval, failure = self._reflection_memory(frozen, reps, times)
                    if failure:
                        raise ContractError(failure["message"])
                    task = ReflectionTask(frozen, reps, predictions, regular_answer,
                        self._window_raw or "", reasons, first, baseline, first_quality, retrieval)
                    start = time.perf_counter()
                    revised, reply, failure = self._model_call(self.reflection, frozen, reps,
                                                               task=task, retrieval=retrieval)
                    event.update(raw=reply, model_s=time.perf_counter()-start)
                    if revised is None:
                        raise ContractError(failure["message"])
                    event.update(answer=plain(revised))
                    start = time.perf_counter()
                    candidate = self.planner.solve(frozen, predictions, revised, reuse_base=True)
                    times["reflection_planning_s"] = time.perf_counter() - start
                    stages.append(self.planner.stage)
                    report = self._require_quality_source(stages[-1].quality, frozen)
                    if not candidate.valid or not _valid_score(report):
                        raise ContractError("invalid reflection trajectory or score")
                    alternative = self._packet_for(candidate, source, frozen)
                    decision["q1"] = report.score
                    if report.score > q0:
                        selected, quality, packet = candidate, report, alternative
                        decision["adopted"] = True
                        self._window_raw = reply
                        self.counts["reflection_selected"] += 1
                        event.update(selected=True, selection_reason="strict_improvement")
                    else:
                        event["selection_reason"] = "no_strict_improvement"
                except (ValueError, RuntimeError, OSError, ArithmeticError) as exc:
                    event.update(error=str(exc), selection_reason="reflection_unavailable")
                finally:
                    if not decision["adopted"]:
                        self.planner.restore_reference_state(state)
                        self.planner.stage = stages[0]
        self._active_answer = self.planner.intent
        event.update(decision)
        if captures and self.config['pdm']['debug_trajectories']:
            overlay_stages.extend(stages)
        self.pdm_runtime.record(self.writer, frozen, stages, selected, regular_answer, decision, event,
            retrieval or RetrievalResult(scene.frame_id, time=scene.time), times, {}, raw,
            [error["message"]] if error else [])
        return first, first_quality, baseline, selected, quality, packet, predictions

    def _accept_execution(self, scene):
        """Only the selected packet acknowledged by the next physical frame can become history."""
        if self._pending_pdm_state is None:
            return
        expected, state, raw = self._pending_pdm_state
        evidence = scene.diagnostics.get("previous_control_evidence", {})
        if (evidence.get("applied_control_match") is not True or
                evidence.get("planner_source") != asdict(expected)):
            raise ContractError("PDM history requires acknowledgement of the selected source packet")
        self.planner.restore_reference_state(state)
        self._active_answer, self._window_raw = self.planner.intent, raw
        self._pending_pdm_state = None

    def process(self, scene, source, *, semantic_due=None):
        self._validate(scene, source)
        if self.is_pdm:
            self._accept_execution(scene)
        first = self._first if self._first is not None else source
        offset = source.world_frame-first.world_frame
        replan_due = offset % (self.grid.world_hz//self.grid.replan_hz) == 0
        due = offset % (self.grid.world_hz//self.grid.semantic_hz) == 0
        if semantic_due is not None and (type(semantic_due) is not bool or semantic_due != due):
            raise ContractError("semantic scheduling must match the integer physical-frame grid")
        self._first, self._last = first, source
        self.counts["observations"] += 1
        # Lane-reference confirmation remains10Hz even when replanning is
        # deliberately1/2Hz. A slow planner must not stretch the .3s lane
        # hysteresis into multiple seconds or fabricate missing observations.
        scene = deepcopy(scene)
        scene.diagnostics["bev_label_options"] = deepcopy(self.config.get("bev", {}).get("labels", {}))
        if offset % self.grid.world_ticks_per_control == 0:
            self.grids.update(scene, build=False)
        if not replan_due:
            if self._packet is None:
                raise ContractError("no source-bound plan is installed")
            self._packet.control_at(source)  # Reject exhausted/mismatched cache.
            self.writer.append("frames", {"source": source, "new_plan": False,
                "plan_source": self._packet.source})
            return PipelineResult(source, self._packet, False, str(self.writer.root), "continue_source_plan", self._selection)
        self.counts["plans"] += 1
        started = time.perf_counter()
        times, captures = {}, {}
        overlay_stages = []
        previous_pdm = self.planner.export_reference_state() if self.is_pdm else None
        if self.is_pdm:
            previous_answer, previous_raw = self._active_answer, self._window_raw
        reflection_event = {"triggered": False, "selected": False}
        try:
            if self.is_pdm:
                (first_plan, first_quality, baseline, selected, quality, packet, predictions) = self._pdm_cycle(
                    scene, source, due, times, captures, reflection_event, overlay_stages)
            else:
                if due:
                    self.counts["semantic_frames"] += 1
                    self._semantic_request += 1
                    scene.diagnostics["goal_reference"] = build_goal_reference(scene, self.config, self._semantic_request)
                    reps = self._capture(scene, source, times, captures)
                    if self.fast.enabled:
                        checkpoint = time.perf_counter()
                        self._active_answer, raw, model_error = self._model_call(self.fast, scene, reps)
                        times["fast_model_s"] = time.perf_counter()-checkpoint
                        if self._active_answer is None:
                            self.planner.clear_semantic_guidance()
                    else:
                        raw, model_error = None, None
                checkpoint = time.perf_counter()
                planning_scene, predictions = prepare_planning_context(scene, self.config, predictor=self.predictor)
                times["prediction_s"] = time.perf_counter()-checkpoint
                self.writer.append("predictions", predictions)
                before_state = deepcopy(self.planner.export_reference_state())
                checkpoint = time.perf_counter()
                first_plan = self.planner.solve(planning_scene, predictions, self._active_answer)
                times["planning_s"] = time.perf_counter()-checkpoint
                first_packet = self._packet_for(first_plan, source, scene)
                selected, packet = first_plan, first_packet
                baseline = quality = first_quality = None
                if due:
                    checkpoint = time.perf_counter()
                    baseline = self.reference_planner.solve(planning_scene, predictions, None)
                    times["reference_s"] = time.perf_counter()-checkpoint
                    checkpoint = time.perf_counter()
                    first_quality = self._require_quality_source(
                        self._evaluate(planning_scene, first_plan, baseline, predictions, self.config), scene)
                    quality = first_quality
                    times["quality_s"] = time.perf_counter()-checkpoint
                    if (self.reflection.enabled and self._active_answer is not None
                            and _valid_score(first_quality) and first_quality.score < self.threshold):
                        reflection_event.update(triggered=True, trigger="valid_quality_below_threshold", first_score=first_quality.score)
                        retrieval, error = self._reflection_memory(scene, reps, times)
                        revised, reflected_raw = None, None
                        if error is None:
                            task = ReflectionTask(deepcopy(scene), reps, deepcopy(predictions), self._active_answer,
                                raw or "", ["首轮有效候选质量低于阈值"] + ([model_error["message"]] if model_error else []),
                                first_plan, baseline, first_quality, retrieval)
                            checkpoint = time.perf_counter()
                            revised, reflected_raw, error = self._model_call(self.reflection, scene, reps, task=task, retrieval=retrieval,
                                answer_validation=model_error.get("validation") if model_error else None)
                            times["reflection_model_s"] = time.perf_counter()-checkpoint
                        reflection_event.update(error=error, answer=plain(revised), raw=reflected_raw)
                        if revised is not None:
                            try:
                                branch = self._factory(self.config)
                                if branch is self.planner or branch is self.reference_planner:
                                    raise ContractError("reflection needs an independent planner branch")
                                branch.restore_reference_state(before_state)
                                checkpoint = time.perf_counter()
                                candidate = branch.solve(planning_scene, predictions, revised)
                                times["reflection_planning_s"] = time.perf_counter()-checkpoint
                                reflection_event.update(plan=plain(candidate),
                                    planner_initialization="pre-first-solve logical state; cold numeric instance")
                                candidate_packet = self._packet_for(candidate, source, scene)
                                candidate_quality = self._require_quality_source(
                                    self._evaluate(planning_scene, candidate, baseline, predictions, self.config), scene)
                                reflection_event["quality"] = plain(candidate_quality)
                                if _valid_score(candidate_quality) and candidate_quality.score >= first_quality.score:
                                    selected, packet, quality = candidate, candidate_packet, candidate_quality
                                    self.planner, self._active_answer = branch, revised
                                    reflection_event["selected"] = True
                                    self.counts["reflection_selected"] += 1
                                else:
                                    reflection_event["selection_reason"] = "reflection_quality_unscorable_or_worse"
                            except (ValueError, RuntimeError, ArithmeticError) as exc:
                                # The usable first candidate remains available. A
                                # failed optional branch cannot inject new control.
                                reflection_event.update(selection_reason="reflection_candidate_failed",
                                    candidate_error={"kind": type(exc).__name__, "message": str(exc)})
                        else:
                            reflection_event["selection_reason"] = ("reflection_retrieval_unavailable"
                                if error and error["kind"] == "retrieval_unavailable" else "reflection_answer_unavailable")
            if due or self.is_pdm:
                self.writer.append("quality", {"frame_id": scene.frame_id, "time": scene.time,
                    "first": first_quality, "selected": quality, "reference_plan": baseline})
                self.writer.append("reflection", {"frame_id": scene.frame_id, "time": scene.time, **reflection_event})
            if captures:
                captures["planning_evidence_json"] = self.writer.save("captures/"+str(source.world_frame)+"/planning_evidence.json",
                    {"source": source, "predictions": predictions, "first_plan": first_plan, "plan": selected,
                     "reference": baseline, "first_quality": first_quality, "quality": quality,
                     "selected_answer": self._active_answer, "reflection": reflection_event})
                # Drawing is diagnostic; a rendering error never invents a new
                # trajectory or cancels a numerically valid MPC result.
                try:
                    overlay = self.writer.root / "captures" / str(source.world_frame) / "goal_overlay.png"
                    render_goal_overlay(scene, selected, stages=overlay_stages).save(overlay)
                    captures["goal_overlay_png"] = str(overlay)
                except (OSError, ValueError) as exc:
                    self.writer.append("rendering", {"frame_id": scene.frame_id, "error": str(exc)})
            self.writer.append("plans", {"source": source, "frame_id": scene.frame_id, "time": scene.time,
                "plan": selected, "packet": packet, "semantic_source_frame_id": getattr(self._active_answer, "frame_id", None),
                "reflection_selected": reflection_event["selected"], "assets": captures})
            self.writer.append("frames", {"source": source, "new_plan": True,
                "plan_source": packet.source, "execution_mode": packet.execution_mode})
            times["decision_pipeline_s"] = time.perf_counter()-started
            self.writer.append("timing", {"frame_id": scene.frame_id, "time": scene.time, **times})
            self.writer.save("latest.json", {"schema_version": PIPELINE_VERSION, "source": source,
                "plan": selected, "quality": quality, "assets": captures, "reflection": reflection_event,
                "semantic_answer": self._active_answer, "timing": times})
            self._packet = packet
            if self.is_pdm:
                for key, elapsed in times.items():
                    if key.endswith("_s"):
                        self._pdm_timings.setdefault(key, []).append(elapsed)
                self._selection = {k: selected.diagnostics[k] for k in
                                   ("planner_backend", "candidate_id", "final_source", "final_score")}
                self._selection.update(experiment_group=self.experiment_group,
                                       apf_enabled=self.pdm_runtime.apf_enabled)
                self._pending_pdm_state = (packet.source, self.planner.export_reference_state(), self._window_raw)
            return PipelineResult(source, packet, True, str(self.writer.root), packet.execution_mode, self._selection)
        except Exception as exc:
            self.writer.append("failures", {"source": source, "error_type": type(exc).__name__, "error": str(exc)})
            raise
        finally:
            if previous_pdm is not None:
                self.planner.restore_reference_state(previous_pdm)
                self._active_answer, self._window_raw = previous_answer, previous_raw

    def close(self):
        if not self._closed:
            self.writer.save("summary.json", {"schema_version": PIPELINE_VERSION, "execution_mode": self.mode,
                "experiment_group": self.experiment_group,
                **({"pdm": self.pdm_runtime.summary(),
                    "latency_s": {name: dict(count=len(values), mean=float(np.mean(values)),
                                      p95=float(np.percentile(values, 95)))
                                  for name, values in self._pdm_timings.items()}} if self.is_pdm else {}),
                "counts": self.counts, "last_observation": self._last, "official_score_source": "official checkpoint; not internal quality"})
            self._closed = True
