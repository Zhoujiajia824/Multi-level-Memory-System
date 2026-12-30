"""One NAVSIM anchor, one frozen prediction and at most one EP-Plan revision."""
from __future__ import annotations

import math
from time import perf_counter
from types import SimpleNamespace

from nine_grid.contracts import plain
from nine_grid.ep_plan import models
from nine_grid.ep_plan.pdm_mpc_planner import PDMPlanner
from nine_grid.ep_plan.pdm_parameters import pdm_options
from nine_grid.ep_plan.prediction import Predictor
from nine_grid.planning_context import prepare_planning_context
from nine_grid.retrieval import retrieve

from .archive import write_json_gz
from .model import NoLegalGoalReference, _object
from .progress import record_sample_progress


def validate_runtime(settings, config, models):
    if ((settings["benchmark_profile"], settings["split"]) not in
            {("v2_navtest", "navtest"), ("v2_two_stage", "navhard_two_stage")}
            or settings["fast"] != "server" or not settings["structured_model_output"]
            or not settings["retrieve"] or settings["model_goal_retry_limit"] != 0
            or models.get("reflection") != models["fast"]
            or models["fast"].get("backend") != "server"
            or models["fast"].get("model") != config["models"]["model_id"]
            or config["memory"]["write_enabled"] or not config["memory"]["read_enabled"]
            or config["memory"]["mode"] != "formal"):
        raise ValueError("C1 requires NAVSIM v2 navtest/navhard, shared Qwen3-VL-32B, "
                         "read-only retrieval and one continuous reflection on valid low scores")


def prepare(scene, config):
    scoped, predictions = prepare_planning_context(scene, config, predictor=Predictor(config))
    planner = PDMPlanner(config)
    planner.annotate(scoped, predictions)
    return planner, scoped, predictions


def response_format(scene, config, ref, continuous=False):
    """The grammar constrains fields. The parser also checks cross-field geometry and permissions."""
    if ref["frame_id"] != scene.frame_id or ref["time"] != scene.time:
        raise ValueError("Stale NAVSIM goal reference")
    if not ref["allowed_pairs"] or not ref["semantic_reference_valid"]:
        raise NoLegalGoalReference("semantic_reference_invalid",
                                   ref.get("reference_rejection") or "No legal action")
    limits = ref["limits"]
    lower = limits["minimum_delta_s_m"]
    upper = min(limits["maximum_delta_s_m"], ref["chart_length_m"] - ref["s_ego_m"] - 1e-6)
    if upper < lower:
        raise NoLegalGoalReference("empty_longitudinal_goal_interval", "No legal longitudinal interval")
    options = pdm_options(scene, ref, config, continuous)
    def enum(values):
        return dict(type="string", enum=sorted(set(values)))
    def interval(bounds):
        return dict(type="number", minimum=bounds[0], maximum=bounds[1])
    lines = [v for row in options["centerline"].values() for v in row]
    lanes = list(options["by_lane"].values())
    if not lines or not lanes:
        raise NoLegalGoalReference("semantic_reference_invalid", "No connected centerline")
    params = dict(centerline=enum(lines), leading_agent=enum(
        options["leading_agent"] + options["leading_if_attended"]))
    offsets = sorted({v for lane in lanes for v in lane["lateral_offset_m"]})
    if continuous:
        params.update({key: interval(value) for key, value in options["ranges"].items()})
        params.update(lateral_offset_m=interval([offsets[0], offsets[-1]]),
                      speed_cap_mps=interval([0., max(lane["speed_cap_max_mps"] for lane in lanes)]))
    else:
        params.update(lateral_offset_m=dict(type="number", enum=offsets),
                      speed_fraction=dict(type="number", enum=options["speed_fraction"]))
        for key in ("speed_cap_profile", "following_profile", "dynamics_profile"):
            params[key] = enum(options[key])
    text = dict(type="string", minLength=1, maxLength=192)
    ids = models.attention_ids(scene, config)
    def action(axis):
        return _object(dict(action=enum(pair[axis] for pair in ref["allowed_pairs"]), reason=text))
    goal = _object(dict(delta_s_m=interval([lower, upper]), d_m=dict(type="number"), reason=text))
    if any(pair[0] == "L5" for pair in ref["allowed_pairs"]):
        goal = dict(anyOf=[goal, dict(type="null")])
    schema = _object(dict(scene=_object(dict(description=text, reason=text)),
        decision=_object(dict(longitudinal=action(0), lateral=action(1))),
        attention=dict(type="array", maxItems=min(3, len(ids)),
                       items=_object(dict(id=enum(ids) if ids else text, reason=text))),
        local_goal=goal, pdm_parameters=_object(params)))
    return dict(type="json_schema", json_schema=dict(
        name="navsim_ep_plan_4_" + ("continuous" if continuous else "discrete"),
        strict=True, schema=schema))


def comparable(stage):
    return (stage.plan.valid and stage.quality.valid and stage.quality.score is not None
            and math.isfinite(stage.quality.score))


def _stage_record(stage):
    def motion(plan):
        if plan is None:
            return None
        return dict(id=plan.diagnostics["candidate_id"], states=plain(plan.states),
                    controls=plain(plan.controls))
    diagnostic = stage.plan.diagnostics
    return dict(source=diagnostic["final_source"], quality=plain(stage.quality),
                pdm=plain(diagnostic["pdm"]), strategy=plain(diagnostic.get("strategy")),
                winner=motion(stage.winner), optimized=motion(stage.optimized))


def solve(pipeline, planner, scene, predictions, reps, images, reference, answer, raw,
          retrieved, root, state, timing, request_available):
    """Only the anchor is a decision window. Neither synthetic nor adjacent tokens inherit state."""
    config = pipeline.config
    record_sample_progress(root, state, "planning")
    start = perf_counter()
    planner.solve(scene, predictions, answer)
    timing["planner_s"] = perf_counter() - start
    regular = planner.stage
    if not comparable(regular) or planner.base.context.reference_index is None:
        raise RuntimeError("EP-Plan has no comparable executable proposal: " + regular.plan.reason)
    baseline = planner.base.plans[planner.base.context.reference_index]
    threshold = config["pdm"]["reflection_threshold"]
    low = regular.quality.score < threshold
    trace = dict(schema="navsim-ep-plan-1", frame_id=scene.frame_id, threshold=threshold,
                 protocol="driving-decision-4.0", reference_id=reference["reference_id"],
                 reference_candidate_id=baseline.diagnostics["candidate_id"],
                 regular=_stage_record(regular), low_score=low, retrieval_triggered=False,
                 reflection_triggered=False, reflection_adopted=False, reflection=None,
                 reflection_score_delta=None, reason="score_at_threshold_or_above")
    if low and not request_available:
        trace.update(reason="no_legal_goal_reference")
    elif low:
        previous = planner.export_reference_state()
        attempt = dict(frame_id=scene.frame_id, raw=None, parsed=None, transport=[])
        phase = "retrieval"
        try:
            record_sample_progress(root, state, phase)
            start = perf_counter()
            trace.update(retrieval_triggered=True)
            retrieved = retrieve(reps, pipeline.records, pipeline.memory_snapshot_id, config)
            timing["retrieval_s"] = perf_counter() - start
            phase = "reflection_preparation"
            task = SimpleNamespace(plan=regular.plan, quality=regular.quality,
                                   raw_answer=(raw or "")[:config["models"]["answer_max_characters"]],
                                   errors=regular.quality.reasons)
            prompt = models.build_prompt(scene, reps, retrieved, task, config)
            schema = response_format(scene, config, reference, continuous=True)
            attempt.update(prompt=prompt, response_format=schema)
            phase = "reflection_request"
            record_sample_progress(root, state, "model_request", model_phase="reflection")
            trace.update(reflection_triggered=True)
            start = perf_counter()
            try:
                attempt["raw"] = pipeline.reflection.call_structured(prompt, images, schema)
            finally:
                timing["reflection_model_s"] = perf_counter() - start
                attempt["transport"] = getattr(pipeline.reflection, "last_transport_attempts", [])
            phase = "reflection_validation"
            revised = models.parse_answer(attempt["raw"], scene, source="reflection",
                config=config, reference=reference, max_characters=config["models"]["answer_max_characters"])
            attempt["parsed"] = plain(revised)
            phase = "reflection_planning"
            record_sample_progress(root, state, "planning", model_phase="reflection")
            start = perf_counter()
            planner.solve(scene, predictions, revised, reuse_base=True)
            timing["reflection_planner_s"] = perf_counter() - start
            revised_stage = planner.stage
            trace["reflection"] = _stage_record(revised_stage)
            if not comparable(revised_stage) or not revised_stage.plan.diagnostics.get("semantic_enabled"):
                trace.update(reason="invalid_reflection_plan")
            else:
                delta = revised_stage.quality.score - regular.quality.score
                trace.update(reflection_score_delta=delta, reflection_adopted=delta > 0.,
                             reason="higher_score" if delta > 0. else "unchanged_or_lower_score")
        except Exception as exc:
            trace.update(reason=phase + "_failed")
            attempt.update(error=type(exc).__name__, detail=(str(exc) if phase == "reflection_validation"
                                                             else getattr(exc, "safe_detail", None)))
        finally:
            if not trace["reflection_adopted"]:
                planner.restore_reference_state(previous)
                planner.stage = regular
        trace["reflection_attempt"] = attempt
    trace["reflection_call_attempts"] = len(trace.get("reflection_attempt", {}).get("transport", []))
    selected = planner.stage
    timing["ep_plan_numerical_s"] = (timing["prediction_s"] + timing["planner_s"]
                                    + timing.get("reflection_planner_s", 0.))
    trace.update(final_source=selected.plan.diagnostics["final_source"], final_score=selected.quality.score,
                 retrieved_memory_ids=[row["id"] for row in retrieved.records])
    write_json_gz(root / "ep_plan.json.gz", trace)
    audit = {k: trace[k] for k in ("threshold", "low_score", "retrieval_triggered",
             "reflection_triggered", "reflection_call_attempts", "reflection_adopted", "reflection_score_delta", "reason",
             "final_source", "final_score")}
    for key in ("regular", "reflection"):
        record = trace[key]
        if record:
            audit[key] = dict(score=record["quality"]["score"], **{
                k: record["pdm"].get(k) for k in ("best_pdm_score", "mpc_score", "mpc_score_delta",
                    "mpc_triggered", "mpc_status", "base_candidate_count", "semantic_candidate_count",
                    "candidate_count", "valid_count", "base_directions", "base_candidate_count_before_dedup",
                    "base_candidate_count_after_dedup", "selected_lateral_behavior", "selected_target_lane_id",
                    "selected_speed_fraction", "mpc_adopted", "final_source")})
    return selected, baseline, regular.plan.diagnostics.get("semantic_rejection"), retrieved, audit
