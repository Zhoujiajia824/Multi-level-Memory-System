"""Synchronous EP-Plan cycle. nuPlan advances the world only after final arbitration."""
from __future__ import annotations

import math
from time import perf_counter
from pathlib import Path

from nine_grid.contracts import ReflectionTask, RetrievalResult
from nine_grid.goals import build_goal_reference
from nine_grid.memory import MemoryStore
from nine_grid.models import (VisionClient, CommunicationFailure, build_prompt, load_system_prompts,
                              model_image_paths, parse_answer)
from nine_grid.pdm_runtime import PDMRuntime
from nine_grid.planner_factory import create_planner
from nine_grid.planning_context import prepare_planning_context
from nine_grid.prediction import Predictor
from nine_grid.quality import eligible_for_reflection, reflection_reasons
from nine_grid.representations import build_representations, NineGridBuilder, DINOExtractor
from nine_grid.retrieval import retrieve
from nine_grid.runner import revise_once


class Services:
    """Shared across sequential scenarios. No dynamic planner state or mutable memory writer."""
    def __init__(self, config, settings, memory_dir=None, dino_dir=None):
        self.config = config
        self.fast = self.reflection = None
        self.store = self.extractor = None
        self.records = None
        if settings:
            prompts = load_system_prompts(config=config)
            for role in ('fast', 'reflection'):
                if config['models'][role+'_backend'] != 'off':
                    opts = dict(settings[role], model=config['models']['model_id'], system_prompt=prompts[role],
                                backend=config['models'][role+'_backend'])
                    setattr(self, role, VisionClient(role, opts, config=config))
        if config['memory']['read_enabled']:
            self.store = MemoryStore(memory_dir)
            self.records = self.store.snapshot()
            if not self.records:
                raise ValueError('No readable experiences for G6')
            self.extractor = DINOExtractor(str(dino_dir), device='cpu', local_files_only=True)
            signature = self.extractor.load()
            if not any(getattr(r.get('_representations'), 'dino_signature', None)==signature
                       for r in self.records if r.get('status','active')=='active'):
                raise ValueError('No active experience matches the local DINOv2 model signature')


class Episode:
    def __init__(self, services, writer):
        self.services, self.writer = services, writer
        self.cfg = services.config
        self.predictor = Predictor(self.cfg)
        self.planner = create_planner(self.cfg)
        self.runtime = PDMRuntime(self.cfg)
        self.grids = NineGridBuilder(self.cfg) if services.fast else None
        self.next_source = 0.
        self.steps = self.calls = 0
        self.samples = {}

    def step(self, observation):
        start = perf_counter()
        cfg, svc, planner = self.cfg, self.services, self.planner
        scene, predictions = prepare_planning_context(observation, cfg, predictor=self.predictor)
        timing = dict(prediction_s=perf_counter()-start)
        if self.grids is not None:
            self.grids.update(scene, build=False)
        source_due = scene.time + 1e-7 >= self.next_source
        reps = raw = None
        errors = []
        answer = planner.intent
        store = svc.store
        retrieval = RetrievalResult(scene.frame_id, time=scene.time, snapshot_id=store.snapshot_id if store else '')
        assets = self.writer.path/'observations'/f'{self.steps:05d}'

        def capture():
            planner.annotate(scene, predictions)
            scene.diagnostics['goal_reference'] = build_goal_reference(scene, cfg, request_version=self.steps+1)
            # Only a causal vector-map BEV. Logged camera views would drift away from the simulated ego.
            return build_representations(scene, assets, grid_builder=self.grids)

        if source_due:
            self.runtime.new_window()
            period = 1./cfg['clock']['fast_hz']
            self.next_source += (1+math.floor((scene.time-self.next_source+1e-7)/period))*period
            if svc.fast:
                reps = capture()
                prompt = build_prompt(scene, reps, config=cfg)
                self.calls += 1
                called = perf_counter()
                try:
                    raw = svc.fast.call(prompt, model_image_paths(scene, reps))
                    answer = parse_answer(raw, scene, reference=scene.diagnostics['goal_reference'],
                                          max_characters=cfg['models']['answer_max_characters'], config=cfg)
                except (CommunicationFailure, ValueError) as exc:
                    errors.append(str(exc))
                    planner.clear_semantic_guidance()
                    answer = None
                timing['model_s'] = perf_counter()-called
                self.writer.append('model_inputs', dict(frame_id=scene.frame_id, time=scene.time, role='fast',
                                   prompt=prompt, raw=raw, errors=errors))

        before = planner.export_reference_state()
        planning_start = perf_counter()
        plan = planner.solve(scene, predictions, answer)
        timing['planning_s'] = perf_counter()-planning_start
        stages = [planner.stage]
        quality, regular = planner.stage.quality, planner.intent
        threshold = cfg['quality']['minimum_score']
        low = eligible_for_reflection(plan, quality, threshold)
        reasons = reflection_reasons(quality, threshold=threshold) if quality.valid else quality.reasons
        decision = dict(q0=quality.score, q1=None, triggered=False, adopted=False, retrieved=False,
                        suppressed=False, low=low, reason='disabled' if not svc.reflection else 'not_eligible')
        event = {}
        if low and svc.reflection:
            if self.runtime.repeated(plan, quality, reasons, scene):
                decision.update(suppressed=True, reason='same_event')
            else:
                decision['triggered'] = True
                at = perf_counter()
                if reps is None:
                    first = planner.export_reference_state()
                    try:
                        planner.restore_reference_state(before)
                        reps = capture()
                    finally:
                        planner.restore_reference_state(first)
                if store is not None:
                    try:
                        # The first semantic decision has no access to the memory index.
                        reps.bev_feature = svc.extractor(Path(reps.feature_image_path))
                        reps.dino_signature = svc.extractor.signature
                        retrieval = retrieve(reps, svc.records, snapshot_id=store.snapshot_id, config=cfg)
                        decision['retrieved'] = True
                        self.writer.append('retrieval', dict(frame_id=scene.frame_id, snapshot=store.snapshot_id,
                            scores=retrieval.scores, ids=[r['id'] for r in retrieval.records]))
                    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                        event = dict(error=str(exc))
                        decision['reason'] = 'retrieval_failed'
                        self.writer.append('reflection', dict(frame_id=scene.frame_id, **event))
                if not event:
                    ctx = planner.base.context
                    task = ReflectionTask(scene, reps, predictions, regular,
                        regular.raw if regular else (raw or '基础规划'), reasons+errors, plan,
                        dict(source=ctx.reference_source, progress_m=ctx.reference_m), quality, retrieval)
                    plan, quality, _, event = revise_once(planner, before, task, svc.reflection, cfg, self.writer,
                                                          stages=stages)
                    decision.update({k:event[k] for k in ('q1','adopted','reason')})
                timing['reflection_s'] = perf_counter()-at

        self.runtime.record(self.writer, scene, stages, plan, regular, decision, event, retrieval,
                            timing, self.samples, raw, errors)
        info = plan.diagnostics
        self.writer.append('plans', dict(frame_id=scene.frame_id, time=scene.time, states=plan.states,
            controls=plan.controls, observed_control=scene.diagnostics['previous_control'],
            source=info.get('final_source'), quality=quality, reflection=decision,
            semantic_rejection=info.get('semantic_rejection'), strategy=info.get('strategy'),
            maneuver=info.get('executed_maneuver'), pdm=info.get('pdm'), rules=scene.rules,
            source_frame=source_due, timing=timing, total_s=perf_counter()-start))
        if not plan.valid or not quality.valid:
            raise RuntimeError(f'No executable scored trajectory: {quality.reasons}')
        if cfg['pdm']['debug_trajectories']:
            from .pdm_debug import draw_candidates
            draw_candidates(scene, stages, plan, self.writer.path/'debug_trajectories'/f'{self.steps:05d}.png')
        self.samples.setdefault('cycle', []).append(perf_counter()-start)
        self.steps += 1
        return plan
