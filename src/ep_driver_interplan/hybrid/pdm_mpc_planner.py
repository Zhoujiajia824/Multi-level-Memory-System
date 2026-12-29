"""EP-Plan 串行后端。冻结基础候选和评分参照，每阶段只优化一个控制序列。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from shapely.errors import GEOSException

from nine_grid.contracts import PlanResult, QualityReport
from .local_reference import LocalReferenceManager
from .pdm_planner import generate
from .pdm_scoring import ScoreContext
from .planner import Planner, _validate_prediction_input
from nine_grid.planning_objects import planning_view
from .trajectory_selection import selection_details


@dataclass
class BaseFrame:
    scene: object
    predictions: object
    before: dict
    stop_s: float | None
    wait_reason: str | None
    selection: object
    lane_state: dict
    scope: dict
    view: tuple
    rules: tuple
    context: ScoreContext
    plans: list
    reports: list
    generated_s: float
    scored_s: float


@dataclass
class Stage:
    plan: PlanResult
    quality: QualityReport
    candidates: list
    winner: PlanResult | None
    optimized: PlanResult | None
    elapsed: dict


def _summary(plan, report):
    d = plan.diagnostics
    m = report.metrics
    return dict(id=d['candidate_id'], source=d['source'], lane=d.get('target_lane_id'),
                parameters=d.get('pdm_parameters'), score=report.score, valid=report.valid,
                reasons=report.reasons, **{k:m.get(k) for k in
                ('progress','ttc','comfort','gates','progress_m','collision_actor_ids',
                 'first_collision_s','ttc_actor_ids','first_ttc_s','min_clearance_m')},
                equivalent_parameters=d.get('equivalent_parameters', []))


def _representatives(rows):
    ranked=sorted(rows,key=lambda r: -(r['score'] if r['valid'] else -1.))
    selected=[]
    for key in ('source','lane','id'):
        for row in ranked:
            if len(selected)>=5:
                break
            if not any(x[key]==row[key] for x in selected):
                selected.append(row)
    return [{k:v for k,v in row.items() if k!='equivalent_parameters'} for row in selected]


def _mpc_trigger(settings, score):
    """Only the highest valid PDM score for this stage controls refinement."""
    threshold = 1. - settings['score_tolerance']
    run = score is not None and score < threshold
    reason = 'no_valid_score' if score is None else 'non_perfect' if run else 'perfect'
    return dict(mpc_trigger_mode='non_perfect', mpc_trigger_threshold=threshold,
                mpc_triggered=bool(run), mpc_trigger_reason=reason,
                mpc_status='skipped' if reason == 'perfect' else 'not_run')


class PDMPlanner(Planner):
    """试算只改变当前阶段状态。反思复用同一对象上的 BaseFrame，绝不跨帧缓存。"""
    def __init__(self, config):
        super().__init__(config)
        self.backend=config['planner']['backend']
        self.base=None
        self.stage=None
        self.last_motion=None
        from nine_grid.borrowing_reference import BorrowingManager
        self.borrowing = BorrowingManager(config)
        from .native import NativeNavigation
        self.navigation = NativeNavigation(config)
        self.borrow_selection = None

    def commit_borrowing(self, scene, plan):
        from .native import commit
        commit(self, scene, plan)

    def export_reference_state(self):
        state=super().export_reference_state()
        state['persistent']['last_motion']=deepcopy(self.last_motion)
        state['borrowing'] = self.borrowing.export_state()
        return state

    def restore_reference_state(self,state):
        super().restore_reference_state(state)
        if 'borrowing' in state:
            self.borrowing.import_state(state['borrowing'])
        # 反思回滚驾驶状态时，已构建的求解器仍留在同一规划器实例上。
        self._has_solved=hasattr(self,'qp')

    def annotate(self,scene,predictions):
        super().annotate(scene,predictions)
        scene.diagnostics['executed_maneuver']=deepcopy(self.last_motion)

    def _lane_choice(self, scene, predictions, answer=None):
        manager=LocalReferenceManager(self.config)
        manager.import_state(self.references.export_state())
        choice=manager.select(scene,predictions,answer,hazard=bool(scene.rules.get('hazard_changed')))
        if self.borrow_selection is not None and ('borrow_timing' in scene.diagnostics
                                                  or scene.diagnostics.get('borrow_recovery')):
            stable = scene.diagnostics.get('stable_navigation_lane_id', scene.ego.lane_id)
            manager.state.update(source_lane_id=stable, target_lane_id=stable, phase='keep',
                                 action=None, selected_source='registered_borrowing')
            choice=manager._result(self.borrow_selection.world_path, [], perf_counter(), 'borrow')
            choice.diagnostics['reference_geometry']='registered_borrowing'
        return choice,manager.export_state()

    def _freeze(self, scene, predictions, before):
        start=perf_counter()
        try:
            _validate_prediction_input(scene,predictions,
                                        self.n*self.dt+max(self.config['quality']['ttc_offsets_s']))
        except ValueError:
            # 不让不完整预测进入IDM或伪装成空路。由同一评分上下文记录不可评分原因。
            ctx=ScoreContext(scene,predictions,self.config,None,self.previous,self.previous_time)
            return BaseFrame(scene,predictions,before,None,None,None,before['local_reference'],
                             dict(selected_ids=[],selected_count=0),(),([],{}),ctx,[],ctx.score_base([]),
                             0.,perf_counter()-start)
        stop,reason=self._stop_target(scene,predictions)
        scoped, paths, scope=planning_view(scene,predictions,self.config)
        choice,state=self._lane_choice(scoped,paths)
        facts=dict(scene.diagnostics,maneuver_state=before['local_reference'])
        if state['selected_source']=='navigation_lane_change':
            facts['required_lane_id']=state['target_lane_id']
        at=perf_counter()
        ctx=ScoreContext(replace(scene,diagnostics=facts),predictions,self.config,stop,
                         self.previous,self.previous_time)
        context_seconds=perf_counter()-at
        plans=generate(scoped,paths,self.config,choice,stop) if not ctx.error else []
        at=perf_counter()
        reports=ctx.score_base(plans)
        return BaseFrame(scene,predictions,before,stop,reason,choice,state,scope,(scoped,paths,scope),
                         deepcopy((self.rule_evidence,self.rule_observation_scope)),
                         ctx,plans,reports,at-start-context_seconds,perf_counter()-at+context_seconds)

    def _choice_for(self, plan, semantic):
        base=self.base
        if plan.diagnostics['source']=='semantic_pdm':
            return semantic
        lane=plan.diagnostics['target_lane_id']
        if lane==base.lane_state['target_lane_id']:
            return base.selection,base.lane_state
        # 试探换道时，若留在源车道的候选获选，不把尚未执行的换道带入下一帧。
        state=deepcopy(base.before['local_reference'])
        state.update(phase='keep',source_lane_id=lane,target_lane_id=lane,action=None,
                     complete_since=None,selected_source='navigation',started_at=None)
        manager=LocalReferenceManager(self.config)
        manager.import_state(state)
        lanes={x.id:x for x in base.scene.lanes}
        path=manager._continuation(base.scene,lanes[lane],lanes)
        return manager._result(path,[],perf_counter(),'selected_keep'),state

    def solve(self, scene, predictions, answer=None, *, reuse_base=False):
        start=perf_counter()
        before=self.export_reference_state()
        if reuse_base:
            if (self.base is None or scene is not self.base.scene or predictions is not self.base.predictions
                    or answer is None or answer.source!='reflection'):
                raise ValueError('反思必须使用原规划帧及同一份冻结预测')
            self.restore_reference_state(self.base.before)
            self.rule_evidence,self.rule_observation_scope=deepcopy(self.base.rules)
        else:
            self.base=self._freeze(scene,predictions,before)
        try:
            self.stage=self._stage(scene,predictions,answer,reuse_base,start)
            return self.stage.plan
        except Exception:
            self.restore_reference_state(before)
            raise

    def _semantic_candidates(self,scene,predictions,answer,modules,reflection):
        view=self.base.view
        if answer.attention and modules['attention']:
            view=planning_view(scene,predictions,self.config,answer)
        scoped,forecasts,_=view
        semantic=self._lane_choice(scoped,forecasts,answer)
        new=generate(scoped,forecasts,self.config,semantic[0],self.base.stop_s,answer)
        if not new:
            raise ValueError('没有与本帧语义目标相容的PDM路径')
        # 已采纳的反思可延续到下个控制帧。ID按本次阶段分配，不能按回答来源分配。
        for item in new:
            index=item.diagnostics['candidate_id'].rsplit('_',1)[-1]
            item.diagnostics['candidate_id']=('reflection_' if reflection else 'semantic_')+index
        return view,semantic,new

    def _stage(self, scene, predictions, answer, reflection, start):
        b=self.base
        intent=self._consume_intent(scene,answer if not b.context.error else None,b.stop_s)
        answer,reason,_,_,pair,modules,strategy,_=intent
        if reflection and answer is None:
            raise ValueError(reason or '反思回答无效')
        timer=dict(base_generation_s=0. if reflection else b.generated_s,
                   base_scoring_s=0. if reflection else b.scored_s,
                   semantic_generation_s=0.,semantic_scoring_s=0.,refinement_s=0.,rescore_s=0.)
        semantic=None
        plans=list(b.plans)
        reports=list(b.reports)
        view=b.view
        selection_scope=b.scope
        aliases={}
        if answer is not None:
            at=perf_counter()
            try:
                view,semantic,new=self._semantic_candidates(scene,predictions,answer,modules,reflection)
                selection_scope=view[2]
            except (ValueError,RuntimeError,ArithmeticError,GEOSException,np.linalg.LinAlgError) as exc:
                if reflection:
                    raise ValueError(f'反思候选生成失败 {exc}') from exc
                elapsed=perf_counter()-at
                # 仅放弃语义提案，复用已评分的独立候选。此时尚未调用MPC。
                self.restore_reference_state(b.before)
                self.rule_evidence,self.rule_observation_scope=deepcopy(b.rules)
                fallback=self._stage(scene,predictions,None,False,start)
                fallback.elapsed['semantic_generation_s']=elapsed
                fallback.plan.diagnostics['semantic_rejection']=f'{type(exc).__name__}: {exc}'
                return fallback
            known={p.controls.round(10).tobytes():p.diagnostics['candidate_id'] for p in plans}
            extra=[]
            for item in new:
                key=item.controls.round(10).tobytes()
                if key in known:
                    aliases[item.diagnostics['candidate_id']]=dict(id=known[key],
                                                                  parameters=item.diagnostics['pdm_parameters'])
                else:
                    known[key]=item.diagnostics['candidate_id']
                    extra.append(item)
            timer['semantic_generation_s']=perf_counter()-at
            at=perf_counter()
            reports.extend(b.context.score(extra) if extra else [])
            plans.extend(extra)
            timer['semantic_scoring_s']=perf_counter()-at
        self.rule_observation_scope.update(mpc_actor_ids=selection_scope['selected_ids'],
                                           mpc_actor_count=selection_scope['selected_count'])
        for evidence in self.rule_evidence:
            evidence['in_mpc_prediction_set']=evidence['actor_id'] in selection_scope['selected_ids']
        summaries=[_summary(p,q) for p,q in zip(plans,reports)]
        choice=selection_details(plans,reports,self.config)
        i=choice['index']
        diag=dict(base_candidate_count=len(b.plans),semantic_candidate_count=len(plans)-len(b.plans),
                  reference_m=b.context.reference_m,reference_source=b.context.reference_source,
                  reference_valid=b.context.reference_m is not None,base_reused=reflection,
                  resolved_pdm_parameters=answer.pdm_parameters if answer else None,
                  pdm_selection=choice,score_timing=timer,aliases=aliases,candidates=summaries,
                  best_pdm_candidate_id=None,best_pdm_score=None,mpc_score=None,mpc_score_delta=None,
                  **_mpc_trigger(self.config['pdm'],None if i is None else reports[i].score))
        if i is None:
            errors=list(dict.fromkeys(msg for q in reports for msg in q.reasons))
            message=b.context.error or '；'.join(errors) or '无可执行PDM候选'
            self.restore_reference_state(b.before)
            plan=PlanResult(scene.frame_id,scene.time,False,np.empty((0,4)),np.empty((0,2)),message,
                            dict(pdm=diag,planner_backend=self.backend,final_source=None,final_score=None))
            quality=QualityReport(scene.frame_id,False,None,{},False,False,[message],time=scene.time)
            return Stage(plan,quality,plans,None,None,timer)
        pdm,qp=plans[i],reports[i]
        chosen,quality=pdm,qp
        selection,state=self._choice_for(pdm,semantic)
        diag.update(best_pdm_candidate_id=pdm.diagnostics['candidate_id'],best_pdm_score=qp.score,
                    selected_pdm_parameters=pdm.diagnostics['pdm_parameters'],
                    pdm_target_lane_id=pdm.diagnostics['target_lane_id'],
                    semantic_lane_disagreement=bool(answer and answer.target_lane_id!=state['target_lane_id']))
        optimized=None
        cold_start=diag['mpc_triggered'] and not self._has_solved
        if diag['mpc_triggered']:
            refinement_state=self.export_reference_state()
            at=perf_counter()
            try:
                trial=super().solve(scene,predictions,answer,pdm_seed=pdm,
                                    pdm_quality=qp.score,progress_reference=b.context.reference_m,
                                    progress_route=b.context.route,correct_wait=bool(qp.metrics.get('correct_wait')),
                                    reference_choice=semantic or (selection,state),
                                    prepared=(b.before,b.stop_s,b.wait_reason,intent,view))
                timer['refinement_s']=perf_counter()-at
                md=trial.diagnostics
                diag['mpc']={k:md.get(k) for k in ('optimizer_termination','solver_status','sqp_iterations',
                    'max_sqp_iterations','initial_guess_source','initial_constraints','cost_terms','objective',
                    'goal_evaluation','potential_field','constraint_minima','following','speed_target',
                    'deadline_missed','planning_seconds','iteration_history','local_reference','refinement',
                    'cold_start','deadline_budget_seconds')}
                if md['deadline_missed'] or md['optimizer_termination']=='wall_budget':
                    diag['mpc_status']='timeout'
                elif md['optimizer_termination']=='qp_failure':
                    diag['mpc_status']='qp_failure'
                else:
                    source='reflection_mpc' if reflection else 'regular_mpc'
                    md.update(candidate_id=source,source=source,target_lane_id=self.references.state['target_lane_id'])
                    rescore_start=perf_counter()
                    try:
                        qm=b.context.score([trial])[0]
                    finally:
                        timer['rescore_s']=perf_counter()-rescore_start
                    summaries.append(_summary(trial,qm))
                    if qm.valid:
                        optimized=trial
                        diag.update(mpc_status='scored',mpc_score=qm.score,mpc_score_delta=qm.score-qp.score)
                        comparison=selection_details([pdm,trial],[qp,qm],self.config)
                        diag['optimization_selection']=comparison
                        if comparison['index']==1:
                            chosen,quality=trial,qm
                    else:
                        diag.update(mpc_status='invalid',mpc_error=qm.reasons)
            except (ValueError,ArithmeticError,RuntimeError,GEOSException,np.linalg.LinAlgError) as exc:
                if not timer['refinement_s']:
                    timer['refinement_s']=perf_counter()-at
                diag.update(mpc_status='failed',mpc_error=f'{type(exc).__name__}: {exc}')
            if chosen is pdm:
                self.restore_reference_state(refinement_state)
        if chosen is pdm:
            self.references.import_state(state)
            self.previous=pdm.controls.copy()
            self.previous_time=scene.time
            self.previous_reference_revision=selection.revision
            if pdm.diagnostics['source']=='base_pdm':
                self.rule_observation_scope.update(mpc_actor_ids=b.scope['selected_ids'],
                                                   mpc_actor_count=b.scope['selected_count'])
                for evidence in self.rule_evidence:
                    evidence['in_mpc_prediction_set']=evidence['actor_id'] in b.scope['selected_ids']
            source='reflection_pdm' if reflection else pdm.diagnostics['source']
            final_diag=dict(pdm.diagnostics,local_reference=selection.diagnostics,
                            candidate_source=source,rule_evidence=self.rule_evidence,
                            rule_observation_scope=self.rule_observation_scope,
                            planning_object_selection=b.scope if pdm.diagnostics['source']=='base_pdm' else selection_scope)
        else:
            source=chosen.diagnostics['source']
            final_diag=dict(chosen.diagnostics)
        diag.update(representatives=_representatives(summaries),selected_id=final_diag['candidate_id'],
                    stage_score=quality.score,all_zero=quality.score==0,
                    candidate_count=len(summaries),valid_count=sum(q['valid'] for q in summaries))
        # 模型建议在下一帧可继续生成附加候选，实际动作由选中车道与控制确定。
        lane=self.references.state
        action=lane.get('action')
        motion='KEEP'
        lane.pop('executed_offset_m',None)
        if lane['phase'] in ('initiate','hold'):
            if lane['target_lane_id']==pdm.diagnostics['target_lane_id']:
                lane['executed_offset_m']=pdm.diagnostics['lateral_offset_m']
            final_diag['local_reference']=dict(final_diag['local_reference'],
                                               executed_offset_m=lane.get('executed_offset_m'))
            motion={'T1':'CHANGING_LEFT','T2':'CHANGING_RIGHT','T4':'PASSING','T5':'PASSING',
                    'T6':'RETURNING'}.get(action,'KEEP')
        speed=chosen.states[0,3]
        stopped=self.config['quality']['stopped_speed_mps']
        longitudinal=None
        if b.stop_s is not None and chosen.states[-1,3]<stopped:
            longitudinal='WAITING' if speed<stopped else 'STOPPING'
        elif speed<stopped and chosen.states[-1,3]>=stopped:
            longitudinal='RESUMING'
        self.last_motion=dict(lateral=motion,longitudinal=longitudinal,target=lane['target_lane_id'],
                              original=lane['source_lane_id'],return_to=lane['return_lane_id'],source=source)
        final_diag.update(planner_backend=self.backend,final_source=source,final_score=quality.score,
                          executed_maneuver=self.last_motion,
                          execution_mode='minimum_risk_zero_score' if quality.score==0 else 'selected_trajectory',
                          semantic_enabled=answer is not None,semantic_rejection=reason,strategy=strategy,
                          requested_pair=list(pair) if answer else None,goal_events=deepcopy(self.goals.events),
                          goal_state=self.goals.diagnostics(),stop_s=b.stop_s,wait_reason=b.wait_reason,
                          must_wait=b.stop_s is not None,cold_start=cold_start,
                          deadline_missed=diag['mpc_status']=='timeout',planning_seconds=perf_counter()-start,pdm=diag)
        for key in ('registered_source_contract','execution_road_domain','interplan_borrowing_approach','navigation_budget',
                    'interplan_navigation'):
            if key in scene.diagnostics:
                final_diag[key] = deepcopy(scene.diagnostics[key])
        final_diag['control_transition'] = dict(previous_executed=scene.diagnostics.get('previous_control'),
                                                first_planned=chosen.controls[0].tolist())
        plan=replace(chosen,diagnostics=final_diag)
        return Stage(plan,quality,plans,pdm,optimized,timer)
