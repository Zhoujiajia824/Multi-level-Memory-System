"""One interPlan observation, one PDM reference, at most one reflection."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

from nine_grid.contracts import ReflectionTask, RetrievalResult


def save_comparison(scene, stages, final, filename):
    """Render only after arbitration, never into model input or memory features."""
    from PIL import ImageDraw
    from nine_grid.representations import _pixel, render_bev

    image = render_bev(scene, labels=True)
    draw = ImageDraw.Draw(image)

    def trace(plan, color, width):
        if plan is not None and plan.valid and len(plan.states) > 1:
            points = _pixel(plan.states[:, :2], scene.ego)
            draw.line([tuple(x) for x in points], fill=color, width=width)

    for index, stage in enumerate(stages):
        for candidate in stage.candidates:
            base = candidate.diagnostics['source'] == 'base_pdm'
            if not index or not base:
                color = {'CHANGE_LEFT': '#2462dd', 'CHANGE_RIGHT': '#ff8d19'}.get(
                    candidate.diagnostics.get('lateral_behavior'), '#adb5bd')
                trace(candidate, color if base else '#923bcc', 1)
    trace(final, '#109344', 4)
    goal = final.diagnostics.get('goal_state', {}).get('active_goal')
    if goal and goal.get('world_goal') is not None:
        x, y = _pixel([goal['world_goal']], scene.ego)[0]
        draw.ellipse((x-5, y-5, x+5, y+5), fill='#ffcc00', outline='black')
    filename.parent.mkdir(exist_ok=True, parents=True)
    image.save(filename)


def _reasons(quality):
    m = quality.metrics
    failed = [key for key, value in m.get('gates', {}).items() if not value]
    return failed + [f'{key}={m[key]:.4g}' for key in ('progress', 'ttc', 'comfort')
                     if m.get(key) is not None and m[key] < 1.]


def decide(p, scene, scoped, predictions, model_scene, reps, capture, timings):
    from ..pipeline import _finite_score, _executable

    planner = p.planner
    start = perf_counter()
    first = planner.solve(scoped, predictions, p.active_answer)
    timings['regular_planning_s'] = perf_counter() - start
    first_stage = planner.stage
    stages = [first_stage]
    plan = first
    quality = initial_quality = first_stage.quality
    baseline = dict(source=planner.base.context.reference_source,
                    progress_m=planner.base.context.reference_m,
                    index=planner.base.context.reference_index)
    initial = planner.intent
    valid = _finite_score(quality, scene) and _executable(plan, scene)
    p.counts['quality_invalid'] += int(not valid)
    low = valid and quality.score < p.threshold
    reasons = _reasons(quality) if low else []
    suppressed = low and p.pdm_runtime.repeated(plan, quality, reasons, scene)
    triggered = low and not suppressed
    reason = ('invalid_score_or_trajectory' if not valid else 'above_or_at_threshold' if not low
              else 'repeated_event' if suppressed else 'low_score')
    p.counts['reflection_suppressed'] += int(suppressed)
    p.counts['low_score'] += int(low)
    reflection = dict(triggered=triggered, accepted=False, reason=reason, reasons=reasons)
    retry_predictions = None
    retrieval = RetrievalResult(scene.frame_id, time=scene.time, snapshot_id=p.memory_snapshot_id or "")
    event = {}
    q1 = None
    queried = False
    if triggered:
        p.counts['reflection_triggers'] += 1
        saved = planner.export_reference_state()
        phase = 'representation'
        try:
            if reps is None:
                tick = perf_counter()
                reps = p._representations(scene, capture)
                timings['representations_s'] = perf_counter() - tick
            if p.use_memory:
                phase = 'retrieval'
                tick = perf_counter()
                queried = True
                p.counts['retrieval_calls'] += 1
                result = p.retrieve(reps, list(p.records), p.memory_snapshot_id, p.config)
                if result.frame_id != scene.frame_id or result.time != scene.time:
                    raise ValueError('Retrieval belongs to another observation')
                retrieval = result
                p.counts['retrieval_hits'] += len(result.records)
                timings['retrieval_s'] = perf_counter() - tick
                p._append('retrieval', dict(frame_id=scene.frame_id, time=scene.time,
                    memory_snapshot_id=p.memory_snapshot_id, record_ids=[r['id'] for r in result.records],
                    scores=result.scores, diagnostics=result.diagnostics))
            phase = 'reflection_model'
            p.request_version += 1
            reference = deepcopy(scene.diagnostics['goal_reference'])
            reference['request_version'] = p.request_version
            model_scene.diagnostics['goal_reference'] = reference
            task = ReflectionTask(model_scene, reps, predictions, initial,
                initial.raw if initial else p.last_fast_raw or '', reasons, first, baseline, quality, retrieval)
            tick = perf_counter()
            corrected = p._request('reflection', model_scene, reps, retrieval if queried else None, task)
            timings['reflection_model_s'] = perf_counter() - tick
            event = p.last_request.copy()
            if corrected is None:
                reflection['reason'] = 'reflection_request_or_answer_failed'
            else:
                phase = 'reflection_replanning'
                tick = perf_counter()
                revised = planner.solve(scoped, predictions, corrected, reuse_base=True)
                retry_predictions = predictions
                timings['reflection_replanning_s'] = perf_counter() - tick
                stages.append(planner.stage)
                revised_quality = planner.stage.quality
                reflection.update(candidate=revised, quality=revised_quality)
                if _executable(revised, scene) and _finite_score(revised_quality, scene):
                    q1 = revised_quality.score
                    if q1 > quality.score:
                        plan, quality = revised, revised_quality
                        reflection.update(accepted=True, reason='strict_improvement')
                    else:
                        reflection['reason'] = 'tie_keep_regular' if q1 == quality.score else 'degraded'
                else:
                    reflection['reason'] = 'invalid_reflection_plan'
        except Exception as exc:
            reflection.update(reason=phase+'_failed', error_type=type(exc).__name__)
            event['error'] = phase+'_failed'
            p.counts['reflection_failures'] += 1
        if not reflection['accepted']:
            planner.restore_reference_state(saved)
            planner.stage = first_stage
            p.counts['reflection_rejected'] += 1
        else:
            p.counts['reflection_accepted'] += 1
        p._append('reflection', dict(frame_id=scene.frame_id, time=scene.time, **reflection))
    p.active_answer = planner.intent
    decision = dict(q0=initial_quality.score if valid else None, q1=q1, low=low, triggered=triggered,
                    suppressed=suppressed, adopted=reflection['accepted'], retrieved=queried,
                    reason=reflection['reason'])
    p.pdm_runtime.record(SimpleNamespace(append=p._append), scene, stages, plan, initial, decision,
                         event, retrieval, timings, {}, p.fast_this_frame.get('raw'),
                         [p.fast_this_frame['error']] if 'error' in p.fast_this_frame else [])
    for key in ('mpc_triggered', 'mpc_skipped'):
        p.counts[key] = p.pdm_runtime.counts[key]
    if p.config['pdm']['debug_trajectories']:
        start = perf_counter()
        try:
            save_comparison(scene, stages, plan, p.root/capture/'candidate_bev.png')
        except (ValueError, OSError, TypeError, IndexError, KeyError) as exc:
            p._append('rendering', dict(frame_id=scene.frame_id, error_type=type(exc).__name__))
        timings['comparison_render_s'] = perf_counter() - start
    return plan, quality, first, initial_quality, baseline, reflection, retry_predictions, reps
