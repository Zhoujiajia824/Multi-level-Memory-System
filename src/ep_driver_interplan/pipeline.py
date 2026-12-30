"""Stateful, synchronous EP-Plan for the official interPlan simulation.

The official simulator owns advancement and scoring. This module only consumes
the current snapshot. A valid low score can trigger one same-frame reflection.
Only an explicitly memory-enabled run can retrieve examples for that request.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time
from dataclasses import replace

import numpy as np

from nine_grid.contracts import ReflectionTask, plain
from nine_grid.goals import build_goal_reference
from nine_grid.memory import MemoryStore
from nine_grid.models import build_prompt, model_image_paths, parse_answer
from nine_grid.perception_scope import perception_scene
from nine_grid.planner_factory import create_planner
from nine_grid.planning_context import prepare_planning_context
from nine_grid.planning_source import FrozenPlanningSource
from nine_grid.prediction import Predictor
from nine_grid.quality import evaluate
from nine_grid.representations import DINOExtractor, NineGridBuilder, build_representations, render_goal_overlay
from nine_grid.retrieval import retrieve
from ep_driver_navsim.model import NoLegalGoalReference
from .memory_snapshot import FrozenMemoryStore


def _finite_score(quality, scene):
    score = quality.score
    return bool(quality.frame_id == scene.frame_id and quality.version == scene.version
                and quality.time is not None and math.isfinite(float(quality.time))
                and math.isclose(quality.time, scene.time, rel_tol=0., abs_tol=1e-8)
                and quality.valid and not isinstance(score, (bool, np.bool_))
                and isinstance(score, (int, float, np.integer, np.floating))
                and math.isfinite(float(score)) and 0. <= score <= 1.)


def _executable(plan, scene):
    """Check the numerical payload and its source without re-scoring the path."""
    states, controls = np.asarray(plan.states), np.asarray(plan.controls)
    dimensions = (states.ndim == 2 and states.shape[1:] == (4,) and len(states) >= 2
                  and controls.shape == (len(states)-1, 2))
    if not dimensions or not np.isfinite(states).all() or not np.isfinite(controls).all():
        return False
    heading_error = (float(states[0, 2])-float(scene.ego.heading)+np.pi)%(2*np.pi)-np.pi
    return bool(plan.valid and plan.frame_id == scene.frame_id and plan.version == scene.version
                and math.isclose(plan.time, scene.time, rel_tol=0., abs_tol=1e-8)
                and np.allclose(states[0, :2], scene.ego.position, rtol=0., atol=1e-6)
                and abs(heading_error) <= 1e-6
                and math.isclose(float(states[0, 3]), float(np.linalg.norm(scene.ego.velocity)),
                                 rel_tol=0., abs_tol=1e-6))


def _planner_state(planner):
    # Native CasADi/OSQP objects must not be deep-copied or shared between
    # counterfactual branches. Snapshot only semantic and numeric trajectory
    # caches; restore the same planner instance after a rejected reflection.
    native = {'dynamics', 'dynamics_key', 'qp', 'config', 'p'}
    return {key: copy.deepcopy(value) for key, value in vars(planner).items() if key not in native}


def _restore_planner(planner, state):
    native = {'dynamics', 'dynamics_key', 'qp', 'config', 'p'}
    for key in list(vars(planner)):
        if key not in native:
            delattr(planner, key)
    vars(planner).update(copy.deepcopy(state))
    # Discard numerical warm starts from the rejected counterfactual. The
    # accepted previous control trajectory and semantic state are restored.
    qp = getattr(planner, 'qp', None)
    if qp is not None and hasattr(qp, 'solvers'):
        qp.solvers.clear()


def _snapshot_signature(scene):
    """Permit an identical RPC retry, but reject a changed frozen frame."""
    payload = dict(frame_id=scene.frame_id, time=scene.time, version=scene.version,
                   coordinates=scene.coordinates, ego=scene.ego, actors=scene.actors,
                   lanes=scene.lanes, route=scene.route, route_lane_ids=scene.route_lane_ids,
                   drivable=scene.drivable, rules=scene.rules,
                   interplan_borrowing_observed_state=scene.diagnostics.get('interplan_borrowing_observed_state'),
                   interplan_execution_model=scene.diagnostics.get('interplan_execution_model'))
    return hashlib.sha256(json.dumps(plain(payload), sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def _numeric_prediction_record(predictions):
    """Replayable numeric evidence without repeated perception/map geometry."""
    return plain(dict(frame_id=predictions.frame_id,time=predictions.time,
        version=predictions.version,coordinates=predictions.coordinates,times=predictions.times,
        actors=predictions.actors,trajectories=predictions.trajectories,
        diagnostics={key:predictions.diagnostics[key] for key in predictions.actors
                     if key in predictions.diagnostics},
        source_frame_extension=predictions.diagnostics.get('source_frame_extension')))


def _prediction_context_audit(selected,roles):
    """Keep selected P compatible; store other numeric bundles only on change."""
    def digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
            separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
    base=digest(_numeric_prediction_record(selected))
    audit=dict(schema='same-source-role-predictions-1',base='predictions',
               selected_numeric_sha256=base,roles={},numeric_bundles={})
    for role,predictions in roles.items():
        if predictions is None:
            audit['roles'][role]=dict(available=False)
            continue
        if (predictions.frame_id!=selected.frame_id or predictions.time!=selected.time
                or predictions.version!=selected.version or predictions.coordinates!=selected.coordinates
                or predictions.diagnostics.get('planning_source_signature')!=
                   selected.diagnostics.get('planning_source_signature')):
            raise ValueError('规划角色的预测记录必须绑定同一完整原帧')
        scope=predictions.diagnostics.get('perception_scope',{})
        numeric=_numeric_prediction_record(predictions)
        identity=digest(numeric)
        audit['roles'][role]=dict(available=True,frame_id=predictions.frame_id,
            time=predictions.time,version=predictions.version,coordinates=predictions.coordinates,
            source_signature=predictions.diagnostics.get('planning_source_signature'),
            source_input_count=predictions.diagnostics.get('planning_source_input_count'),
            actor_ids=sorted(predictions.actors),numeric_sha256=identity,
            numeric_reference='selected' if identity==base else identity,
            perception_scope=dict(selected_input_signature=scope.get('selected_input_signature'),
                borrowing_scope_authority=scope.get('borrowing_scope_authority'),
                selected_ids=scope.get('selected_ids'),purpose=scope.get('purpose'),
                borrowing_hazard_ids=scope.get('borrowing_hazard_ids')))
        if identity!=base and identity not in audit['numeric_bundles']:
            audit['numeric_bundles'][identity]=numeric
    return audit


class InterplanPipeline:
    """One instance per scenario; external model calls pause simulator progress.

    Both model roles share 32B weights. The same planner generates the
    initial and reflected candidates, with or without an experience library.
    """

    def __init__(self, config, model_settings, memory_read_dir, output_dir, extractor=None, *,
                 clients=None, planner=None, reference_planner=None, predictor=None, store=None,
                 representation_builder=None, context_builder=None, evaluator=None, retriever=None,
                 prompt_builder=None, answer_parser=None, image_builder=None, grid_builder=None,
                 reference_builder=None):
        self.config = copy.deepcopy(config)
        self.model_settings = copy.deepcopy(model_settings)
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root/'pipeline_manifest.json').exists():
            raise FileExistsError('interPlan pipeline output already exists; choose a new run directory')
        self.threshold = float(self.config.get('quality', {}).get('minimum_score', .7))
        self.period = 1./float(self.config.get('clock', {}).get('fast_hz', 1.))
        if not math.isfinite(self.threshold) or not 0. < self.threshold < 1.:
            raise ValueError('Reflection quality threshold must be in (0,1)')
        if not math.isclose(self.period, 1., rel_tol=0., abs_tol=1e-8):
            raise ValueError('The frozen interPlan semantic decision frequency is 1Hz')
        if self.config.get('clock', {}).get('planner_hz', 10) != 10:
            raise ValueError('The frozen interPlan numerical planning frequency is 10Hz')
        self.hybrid = self.config.get('planner', {}).get('backend') == 'pdm_mpc'
        roles = ('fast', 'reflection')
        self.latencies = {}
        for role in roles:
            if not isinstance(model_settings.get(role), dict):
                raise ValueError('Both 32B model roles must be explicitly configured')
        for key in ('model', 'base_url'):
            values = [model_settings[role].get(key) for role in roles]
            if not values[0] or values[0] != values[1]:
                raise ValueError('Decision and reflection must share the configured 32B '+key)
        if clients is None:
            from .models import InterplanVisionClient
            self.clients = {role: InterplanVisionClient(role, model_settings[role]) for role in roles}
        else:
            self.clients = dict(clients)
        if any(role not in self.clients or not self.clients[role].enabled for role in roles):
            raise ValueError('Full EP-Plan requires both decision and reflection enabled')
        self.use_memory = self.config['memory']['read_enabled'] if self.hybrid else True
        self.store = None
        self.records = ()
        self.memory_source_snapshot_id = self.memory_snapshot_id = None
        memory_selection = self._load_memory(memory_read_dir, store) if self.use_memory else None
        self.planner = planner if planner is not None else create_planner(self.config)
        if self.hybrid:
            from functools import partial
            from .hybrid import models, goals, prediction
            from .hybrid.pdm_runtime import PDMRuntime
            self.pdm_runtime = PDMRuntime(self.config)
            self.last_fast_raw = None
            predictor = predictor or prediction.Predictor(self.config)
            prompt_builder = prompt_builder or partial(models.build_prompt, config=self.config)
            answer_parser = answer_parser or models.parse_answer
            image_builder = image_builder or models.model_image_paths
            reference_builder = reference_builder or goals.build_goal_reference
        self.reference_planner = None if self.hybrid else (reference_planner if reference_planner is not None
                                  else create_planner(self.config))
        self.predictor = predictor if predictor is not None else Predictor(self.config)
        self.grids = grid_builder if grid_builder is not None else NineGridBuilder(self.config)
        self.build_representations = representation_builder or build_representations
        if self.use_memory and extractor is None and representation_builder is None:
            dino = self.config.get('dino', {})
            extractor = DINOExtractor(dino.get('model', 'models/dinov2-base'),
                                     device=dino.get('device'), local_files_only=True)
        self.extractor = extractor if self.use_memory else None
        self.context_builder = context_builder or prepare_planning_context
        self.evaluate = evaluator or evaluate
        self.retrieve = (retriever or retrieve) if self.use_memory else None
        self.build_prompt = prompt_builder or build_prompt
        self.parse_answer = answer_parser or parse_answer
        self.image_paths = image_builder or model_image_paths
        self.reference_builder = reference_builder or build_goal_reference
        self.active_answer = None
        self.next_semantic_time = None
        self.previous_time = None
        self.last_frame_id = None
        self.last_signature = None
        self.last_plan = None
        self.last_evidence = {}
        self.request_version = 0
        self.closed = False
        self.counts = dict(planning_steps=0, semantic_decision_cycles=0, fast_calls=0,
                           fast_transport_attempts=0, fast_failures=0, fast_valid_answers=0,
                           reflection_valid_answers=0, reflection_triggers=0,
                           reflection_calls=0, reflection_transport_attempts=0,
                           reflection_accepted=0, reflection_rejected=0, reflection_failures=0,
                           retrieval_calls=0, retrieval_hits=0, quality_invalid=0,
                           semantic_periods_skipped=0)
        if self.hybrid:
            self.counts.update(mpc_triggered=0, mpc_skipped=0, reflection_suppressed=0, low_score=0)
        self._save('pipeline_manifest.json', dict(
            schema='interplan-ep-plan-pipeline-1', config=self.config,
            models={role: {key: model_settings[role].get(key) for key in
                           ('model', 'model_identity', 'backend', 'max_tokens', 'temperature', 'top_p')}
                    for role in roles},
            model_roles_share_weights=len(roles)==2, memory_read_only=True, memory_retrieval=self.use_memory,
            memory_source_snapshot_id=self.memory_source_snapshot_id,
            memory_snapshot_id=self.memory_snapshot_id, memory_selection=memory_selection,
            memory_loading=('disabled' if not self.use_memory else
                            'authenticated_runtime_snapshot' if isinstance(self.store, FrozenMemoryStore)
                            else 'original_library_authentication'),
            memory_reader_rejected=getattr(self.store, 'audit', []),
            memory_records=[dict(id=r['id'], revision=r.get('revision', 1)) for r in self.records],
            input_condition='current_simulated_state_and_public_map;BEV_only;no_replayed_RGB',
            reflection_trigger='finite_valid_quality_below_threshold', threshold=self.threshold,
            reflection_budget=self.config.get('interplan', {}).get('reflection_budget', 'once_per_source_frame'),
            official_score_source='official_interplan_aggregator;not_internal_quality'))

    def _load_memory(self, memory_read_dir, store):
        if store is None and memory_read_dir is None:
            raise ValueError('Full EP-Plan requires a read-only experience library')
        self.store = store if store is not None else MemoryStore(memory_read_dir, None)
        if getattr(self.store, 'write_dir', None) is not None:
            raise ValueError('Evaluation memory must be read-only')
        records = self.store.snapshot()
        self.memory_source_snapshot_id = self.store.snapshot_id
        self.memory_snapshot_id = self.memory_source_snapshot_id
        memory_selection = dict(source_records=len(records), selected_records=len(records))
        protocol = self.config.get('interplan', {})
        expected_source = protocol.get('memory_source_snapshot_id')
        if expected_source is not None and expected_source != self.memory_source_snapshot_id:
            raise ValueError('Experience source library changed after the official run was frozen')
        evaluation_logs = protocol.get('evaluation_logs', [])
        evaluation_tokens = protocol.get('evaluation_tokens', [])
        if isinstance(self.store, FrozenMemoryStore):
            self.store.validate_binding(expected_source, protocol.get('memory_snapshot_id'),
                                        evaluation_logs, evaluation_tokens)
            self.memory_snapshot_id = self.store.selected_snapshot_id
            memory_selection = copy.deepcopy(self.store.selection)
        elif evaluation_logs or evaluation_tokens:
            from ep_driver_navsim.memory import select_memory
            records, self.memory_snapshot_id, memory_selection = select_memory(
                records, self.memory_snapshot_id, evaluation_logs, evaluation_tokens)
        expected_selected = protocol.get('memory_snapshot_id')
        if expected_selected is not None and expected_selected != self.memory_snapshot_id:
            raise ValueError('Selected evaluation-disjoint experience snapshot differs from the frozen run')
        self.records = tuple(records)
        if not self.records:
            raise ValueError('Full EP-Plan has no compatible evaluation-disjoint memory records')
        return memory_selection

    def _save(self, name, payload):
        target = self.root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix+'.tmp')
        temporary.write_text(json.dumps(plain(payload), ensure_ascii=False, allow_nan=False,
                                        indent=2), encoding='utf-8')
        temporary.replace(target)
        return str(target.resolve())

    def _append(self, name, payload):
        with (self.root/(name+'.jsonl')).open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(plain(payload), ensure_ascii=False, allow_nan=False)+'\n')

    def _representations(self, scene, capture):
        from nine_grid.runner import capture_payload
        scene.assets['scene_json'] = self._save(str(capture/'scene.json'), capture_payload(scene))
        # Keep the original observation as audit evidence, but construct every
        # model/retrieval modality from the SAME standard perception view.
        # Internal long-approach borrowing hazards must not enter BEV, OCC or
        # the eight-direction tensor through this separate representation path.
        model_scene,_ = perception_scene(scene,self.config)
        if self.hybrid:
            from .hybrid.native import observation_coverage
            model_scene = observation_coverage(scene, model_scene)
        return self.build_representations(model_scene, self.root/capture/'representations',
                                          self.extractor, grid_builder=self.grids)

    def _request(self, role, scene, reps, retrieval=None, task=None):
        client = self.clients[role]
        try:
            images = self.image_paths(scene, reps)
            prompt = self.build_prompt(scene, reps, retrieval, reflection=task)
        except (KeyError, ValueError, TypeError, RuntimeError, OSError) as error:
            if not self.hybrid:
                raise
            self.counts[role+'_failures'] += 1
            self.last_request = dict(error=type(error).__name__, raw=None)
            if role == 'fast':
                self.last_fast_raw = None
                self.fast_this_frame = self.last_request.copy()
            self._append('model_requests', dict(frame_id=scene.frame_id, time=scene.time, role=role,
                request_version=self.request_version, status='request_preparation_failed',
                error_type=type(error).__name__))
            return None

        if task is not None and task.answer is not None:
            prompt += ('\n原始语义坐标来源：'+json.dumps(plain(dict(
                frame_id=task.answer.frame_id, time=task.answer.time,
                world_goal=task.answer.world_goal)), ensure_ascii=False)
                +'。原答案的局部坐标只属于其原参考；本次修正须使用当前帧提供的规划参考。')
        started = time.perf_counter()
        before = int(getattr(client, 'attempts', 0))
        self.counts[role+'_calls'] += 1
        event = dict(frame_id=scene.frame_id, time=scene.time, role=role, prompt=prompt,
                     images=images, includes_memory=bool(retrieval and retrieval.records),
                     request_version=self.request_version,
                     original_reference=copy.deepcopy(scene.diagnostics['goal_reference']))
        raw = None
        stage = 'request_preparation_or_transport'
        try:
            raw = (client.call_for_scene(prompt, images, scene, self.config)
                   if hasattr(client, 'call_for_scene') else client.call(prompt, images))
            stage = 'answer_validation'
            answer = self.parse_answer(raw, scene, source=role, reference=scene.diagnostics['goal_reference'],
                config=self.config, max_characters=self.config.get('models', {}).get('answer_max_characters', 6000))
        except Exception as exc:
            # Never log a remote exception message which may contain credentials.
            self.counts[role+'_failures'] += 1
            event.update(status='request_or_answer_failed', error_type=type(exc).__name__,
                         error_stage=stage, raw=raw)
            if stage == 'answer_validation' and isinstance(exc, ValueError):
                # This is our local parser's diagnostic, never the remote
                # transport exception (which can contain API credentials).
                event['validation_error'] = str(exc)[:600]
            elif isinstance(exc, NoLegalGoalReference):
                event.update(error_stage='local_goal_reference_preparation',
                             validation_error=str(exc)[:600],
                             reason_code=exc.reason_code)
            answer = None
        else:
            self.counts[role+'_valid_answers'] += 1
            event.update(status='accepted', raw=raw, answer=answer,
                         answer_normalizations=copy.deepcopy(getattr(answer,'answer_normalizations',[])))
        attempts = int(getattr(client, 'attempts', before)) - before
        self.counts[role+'_transport_attempts'] += max(0, attempts)
        event.update(wall_seconds=time.perf_counter()-started, transport_attempts=max(0, attempts),
                     transport=copy.deepcopy(getattr(client, 'last_transport_attempts', [])))
        self.last_request = dict(raw=raw)
        if answer is None:
            self.last_request['error'] = event.get('validation_error', event.get('error_type'))
        else:
            self.last_request['answer'] = answer
        if role == 'fast':
            self.last_fast_raw = raw
            self.fast_this_frame = self.last_request.copy()
        self._append('model_requests', event)
        return answer

    def _planning_context(self,source_context,scene,answer=None,**options):
        # Keep injected offline dependencies compatible with their original
        # interface. Formal evaluation uses the source-aware implementation.
        if self.context_builder is prepare_planning_context:
            options['source_context']=source_context
        return self.context_builder(scene,self.config,answer,**options)

    def _role_input(self,planner,source_context,scene,answer=None,*,existing=None,predictor=None):
        if hasattr(planner,'solve_with_source') and existing is not None:
            # The source-aware solver prepares its own final role before MPC.
            # Do not first build another role view merely to discard it there.
            return scene,existing
        return self._planning_context(source_context,scene,answer,
            existing=existing,predictor=predictor)

    @staticmethod
    def _solve_role(planner,source_context,scene,predictions,answer=None):
        if hasattr(planner,'solve_with_source'):
            return planner.solve_with_source(scene,predictions,answer,source_context=source_context)
        return planner.solve(scene,predictions,answer),scene,predictions

    def step(self, scene):
        if self.closed:
            raise RuntimeError('interPlan pipeline is closed')
        if scene.coordinates != 'world_xy_m' or scene.scenario != 'interplan':
            raise ValueError('interPlan pipeline requires current world-coordinate snapshots')
        if not math.isfinite(float(scene.time)):
            raise ValueError('Simulation time is not finite')
        if scene.assets.get('camera_images'):
            raise ValueError('interPlan must not use recorded RGB as simulated current observations')
        signature = _snapshot_signature(scene)
        if scene.frame_id == self.last_frame_id:
            if signature != self.last_signature:
                raise ValueError('Repeated interPlan source frame changed its current state')
            return self.last_plan
        if self.previous_time is not None and scene.time <= self.previous_time:
            raise ValueError('interPlan source observations must advance in simulation time')
        started = time.perf_counter()
        source_context=FrozenPlanningSource(scene)
        scene=replace(scene,diagnostics=copy.deepcopy(scene.diagnostics),assets=dict(scene.assets))
        timings = {'source_freeze_s':time.perf_counter()-started}
        current_index = self.counts['planning_steps']
        capture = Path('captures')/f'{current_index:06d}'
        self.fast_this_frame = {}
        prepared_predictions=None
        if self.hybrid:
            self.planner.borrow_selection = None
            scene.diagnostics.pop('registered_path_mode', None)
        borrowing=getattr(self.planner,'borrowing',None)
        if borrowing is not None:
            tick=time.perf_counter()
            proposal=borrowing.prepare(scene)
            if proposal is not None:
                scene.diagnostics['interplan_borrowing_proposal']=proposal
                scene.diagnostics['interplan_borrowing_observation']=proposal['observation']
                _,prepared_predictions=self._planning_context(source_context,scene,predictor=self.predictor)
                selection=borrowing.select(scene,prepared_predictions,proposal=proposal)
                if selection is not None:
                    scene.diagnostics['interplan_borrowing']=selection.diagnostics
                    if self.hybrid:
                        self.planner.borrow_selection = selection
                # Actor state/map remain frozen. Rebuild role membership after
                # the gap decision; internal-only hazards never enter the model
                # view. The same actor predictions are reused below.
                for key in ('perception_scope','object_scope','planning_scope','road_rule_observations'):
                    scene.diagnostics.pop(key,None)
            timings['borrowing_preparation_s']=time.perf_counter()-tick
        scene.diagnostics['bev_label_options'] = copy.deepcopy(self.config.get('bev', {}).get('labels', {}))
        if self.grids is not None:
            self.grids.update(scene, build=False)
        self.request_version += 1
        if self.hybrid:
            tick = time.perf_counter()
            scoped,predictions = self._planning_context(source_context,scene,predictor=self.predictor,
                                                        existing=prepared_predictions)
            from .hybrid.native import bind_road
            from .hybrid.pdm_parameters import registered_path_mode
            scoped = bind_road(scoped, self.planner)
            # Match _lane_choice without copying the planner's clock or extra hazard observations.
            scoped.diagnostics['registered_path_mode'] = (
                registered_path_mode(scoped) if self.planner.borrow_selection is not None else None)
            self.planner.annotate(scoped, predictions)
            for key in ('maneuver_state','current_strategy','derived_stop_s','derived_wait_reason',
                        'executed_maneuver','registered_path_mode'):
                scene.diagnostics[key] = copy.deepcopy(scoped.diagnostics.get(key))
            timings['prediction_s'] = time.perf_counter()-tick
        model_scene, scope = perception_scene(scene, self.config)
        if self.hybrid and scene.diagnostics['registered_path_mode'] == 'timed':
            # Resolve discrete speed profiles against the same capped speed as PDM.
            model_scene = replace(model_scene, rules=dict(model_scene.rules, desired_speed=scoped.rules['desired_speed']))
        scene.diagnostics['goal_reference'] = self.reference_builder(
            model_scene, self.config, request_version=self.request_version)
        model_scene.diagnostics['goal_reference'] = copy.deepcopy(scene.diagnostics['goal_reference'])
        scene.diagnostics['perception_scope'] = scope
        if self.next_semantic_time is None:
            self.next_semantic_time = float(scene.time)
        due = scene.time >= self.next_semantic_time-1e-7
        reps = None
        if self.hybrid:
            scoped.diagnostics['goal_reference'] = copy.deepcopy(scene.diagnostics['goal_reference'])
            if due:
                self.pdm_runtime.new_window()
        if due:
            missed = max(0, int(math.floor((scene.time-self.next_semantic_time)/self.period+1e-7)))
            self.next_semantic_time += (missed+1)*self.period
            self.counts['semantic_periods_skipped'] += missed
            self.counts['semantic_decision_cycles'] += 1
            tick = time.perf_counter()
            reps = self._representations(scene, capture)
            timings['representations_s'] = time.perf_counter()-tick
            tick = time.perf_counter()
            # Explicitly omit retrieval from the ordinary decision request.
            self.active_answer = self._request('fast', model_scene, reps)
            timings['fast_s'] = time.perf_counter()-tick
            if self.active_answer is None:
                self.planner.clear_semantic_guidance()
        if self.hybrid:
            from .hybrid.cycle import decide
            (plan,quality,initial_plan,initial_quality,baseline,reflection,reflection_predictions,reps) = decide(
                self,scene,scoped,predictions,model_scene,reps,capture,timings)
            initial_predictions = base_predictions = predictions
        else:
            tick = time.perf_counter()
            scoped,predictions=self._role_input(self.planner,source_context,scene,self.active_answer,
                predictor=self.predictor,existing=prepared_predictions)
            timings['prediction_s'] = time.perf_counter()-tick
            state_before = _planner_state(self.planner)
            tick = time.perf_counter()
            plan,scoped,predictions=self._solve_role(self.planner,source_context,scoped,predictions,self.active_answer)
            timings['planning_s'] = time.perf_counter()-tick
            if not _executable(plan, scene):
                raise RuntimeError('interPlan planner did not produce a valid trajectory for the current frame')
            state_after = _planner_state(self.planner)
            initial_predictions=predictions
            tick = time.perf_counter()
            base_scene,base_predictions=self._role_input(
                self.reference_planner,source_context,scene,existing=predictions)
            baseline,base_scene,base_predictions=self._solve_role(
                self.reference_planner,source_context,base_scene,base_predictions)
            timings['reference_s'] = time.perf_counter()-tick
            tick = time.perf_counter()
            quality = self.evaluate(scoped, plan, baseline, predictions, self.config)
            timings['quality_s'] = time.perf_counter()-tick
            initial_plan, initial_quality = plan, quality
            reflection = dict(triggered=False, accepted=False)
            reflection_predictions=None
            valid_score = _finite_score(quality, scene)
            self.counts['quality_invalid'] += int(not valid_score)
            if valid_score and quality.score < self.threshold:
                self.counts['reflection_triggers'] += 1
                reflection['triggered'] = True
                if reps is None:
                    tick = time.perf_counter()
                    reps = self._representations(scene, capture)
                    timings['representations_s'] = time.perf_counter()-tick
                tick = time.perf_counter()
                self.counts['retrieval_calls'] += 1
                retrieved = self.retrieve(reps, list(self.records), self.memory_snapshot_id, self.config)
                self.counts['retrieval_hits'] += len(retrieved.records)
                timings['retrieval_s'] = time.perf_counter()-tick
                self._append('retrieval', dict(frame_id=scene.frame_id, time=scene.time,
                    memory_snapshot_id=self.memory_snapshot_id,
                    record_ids=[record['id'] for record in retrieved.records], scores=retrieved.scores,
                    diagnostics=retrieved.diagnostics))
                # Same frozen spatial reference; only the request order changes so
                # GoalManager can accept a corrected goal on the very same frame.
                self.request_version += 1
                model_scene.diagnostics['goal_reference'] = copy.deepcopy(scene.diagnostics['goal_reference'])
                model_scene.diagnostics['goal_reference']['request_version'] = self.request_version
                task = ReflectionTask(model_scene, reps, predictions, self.active_answer,
                    self.active_answer.raw if self.active_answer is not None else '',
                    ['valid_candidate_quality_below_threshold'], plan, baseline, quality, retrieved)
                tick = time.perf_counter()
                corrected = self._request('reflection', model_scene, reps, retrieved, task)
                timings['reflection_model_s'] = time.perf_counter()-tick
                if corrected is None:
                    reflection['reason'] = 'reflection_request_or_answer_failed'
                    self.counts['reflection_rejected'] += 1
                else:
                    _restore_planner(self.planner, state_before)
                    tick = time.perf_counter()
                    try:
                        revised_scene,revised_predictions=self._role_input(
                            self.planner,source_context,scene,corrected,existing=predictions)
                        revised,revised_scene,revised_predictions=self._solve_role(
                            self.planner,source_context,revised_scene,revised_predictions,corrected)
                        reflection_predictions=revised_predictions
                        revised_quality = self.evaluate(revised_scene, revised, baseline, revised_predictions, self.config)
                        reflection.update(candidate=revised, quality=revised_quality)
                        accepted = (_executable(revised, scene) and _finite_score(revised_quality, scene)
                                    and revised_quality.score >= initial_quality.score)
                    except Exception as exc:
                        accepted = False
                        reflection.update(reason='reflection_numerical_failure', error_type=type(exc).__name__)
                        self.counts['reflection_failures'] += 1
                    timings['reflection_replanning_s'] = time.perf_counter()-tick
                    if accepted:
                        plan, quality = revised, revised_quality
                        scoped,predictions=revised_scene,revised_predictions
                        self.active_answer = corrected
                        reflection.update(accepted=True, reason='same_frame_non_degrading_replacement')
                        self.counts['reflection_accepted'] += 1
                    else:
                        _restore_planner(self.planner, state_after)
                        reflection.setdefault('reason', 'reflection_candidate_invalid_or_degraded')
                        self.counts['reflection_rejected'] += 1
                # No recursive quality-triggered reflection on the revised plan.
                self._append('reflection', dict(frame_id=scene.frame_id, time=scene.time, **reflection))
        if hasattr(self.planner,'commit_borrowing'):
            self.planner.commit_borrowing(scene,plan)
        plan.diagnostics['interplan_pipeline'] = dict(
            semantic_source_frame=self.active_answer.frame_id if self.active_answer else None,
            semantic_source_time=self.active_answer.time if self.active_answer else None,
            reflection_triggered=reflection['triggered'], reflection_accepted=reflection['accepted'],
            quality=quality.score if _finite_score(quality, scene) else None,
            internal_quality_is_official_score=False, memory_snapshot_id=self.memory_snapshot_id)
        self.counts['planning_steps'] += 1
        tick=time.perf_counter()
        prediction_contexts=_prediction_context_audit(predictions,dict(
            initial=initial_predictions,reference=base_predictions,
            reflection_candidate=reflection_predictions))
        timings['prediction_provenance_s']=time.perf_counter()-tick
        timings['total_wall_s'] = time.perf_counter()-started
        self._append('plans', dict(frame_id=scene.frame_id, time=scene.time,
            initial_plan=initial_plan, selected_plan=plan, initial_quality=initial_quality,
            selected_quality=quality, reference_plan=baseline, predictions=predictions,
            prediction_contexts=prediction_contexts,
            semantic_answer=self.active_answer, reflection_triggered=reflection['triggered'],
            reflection_accepted=reflection['accepted'], timing=timings))
        self._append('timing', dict(frame_id=scene.frame_id, time=scene.time, **timings))
        for name, elapsed in timings.items():
            if name.endswith('_s') and elapsed > 0:
                self.latencies.setdefault(name, []).append(float(elapsed))
        if reps is not None:
            try:
                overlay = self.root/capture/'trajectory_bev.png'
                render_goal_overlay(scene, plan).save(overlay)
            except (ValueError, OSError) as exc:
                self._append('rendering', dict(frame_id=scene.frame_id, error_type=type(exc).__name__))
        self.last_evidence = dict(frame_id=scene.frame_id, time=scene.time,
            quality=plain(quality), reflection={key: value for key, value in reflection.items()
                                               if key not in ('candidate', 'quality')},
            semantic_source_frame=self.active_answer.frame_id if self.active_answer else None,
            memory_snapshot_id=self.memory_snapshot_id, counts=copy.deepcopy(self.counts), timing=timings,
            bev_path=reps.bev_path if reps is not None else None)
        self.last_frame_id, self.last_signature = scene.frame_id, signature
        self.previous_time, self.last_plan = float(scene.time), plan
        return plan

    def close(self):
        if not self.closed:
            self._save('pipeline_summary.json', dict(schema='interplan-ep-plan-pipeline-1',
                counts=self.counts, last_evidence=self.last_evidence,
                latency_seconds={key:dict(samples=len(times), mean=float(np.mean(times)),
                                     p95=float(np.percentile(times,95))) for key,times in self.latencies.items()},
                pdm=self.pdm_runtime.summary() if self.hybrid else None,
                memory_retrieval=self.use_memory, memory_snapshot_id=self.memory_snapshot_id, memory_writes=0,
                official_score=None, note='Official scores are produced by the interPlan aggregator'))
            self.closed = True
