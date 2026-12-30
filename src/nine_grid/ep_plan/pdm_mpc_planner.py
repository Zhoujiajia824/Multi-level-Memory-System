"""EP-Plan 串行后端。冻结基础候选和评分参照，每阶段只优化一个控制序列。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from shapely.errors import GEOSException

from ..contracts import PlanResult, QualityReport
from .local_reference import LocalReferenceManager
from .pdm_planner import generate, motion_key
from .pdm_topology import KEEP, LateralChoices, base_choices
from .pdm_scoring import ScoreContext
from .planner import Planner, _validate_prediction_input
from ..planning_objects import planning_view
from .trajectory_selection import selection_details


@dataclass
class BaseFrame:
    scene: object
    predictions: object
    before: dict
    stop_s: float | None
    wait_reason: str | None
    selection: LateralChoices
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
    gates = m.get("gates", {})
    fields = ("candidate_id", "candidate_source", "lateral_behavior", "source_lane_id", "target_lane_id",
              "reference_centerline", "speed_fraction", "desired_speed", "following_parameters",
              "dynamics_parameters")
    detail = {key:d.get(key) for key in fields}
    detail.update(generation_status="generated" if report.valid else "invalid",
                  rejection_reason=None if report.valid else "；".join(report.reasons),
                  duplicate_of=None, selected=False, collision_score=gates.get("collision_free"),
                  road_score=gates.get("on_road"), direction_score=gates.get("correct_direction"),
                  rule_score=gates.get("rules"), progress_score=m.get("progress"), ttc_score=m.get("ttc"),
                  comfort_score=m.get("comfort"), total_score=report.score)
    return dict(id=d['candidate_id'], source=d['source'], lane=d.get('target_lane_id'),
                parameters=d.get('pdm_parameters'), score=report.score, valid=report.valid,
                reasons=report.reasons, **{k:m.get(k) for k in
                ('progress','ttc','comfort','gates','progress_m','collision_actor_ids','right_pass',
                 'first_collision_s','ttc_actor_ids','first_ttc_s','min_clearance_m')},
                equivalent_parameters=d.get('equivalent_parameters', []), **detail)


def _base_audit(base, summaries):
    directions = deepcopy(base.selection.directions)
    rows = []
    for plan, summary in zip(base.plans, summaries):
        rows.append(summary)
        for parameters, alias in zip(summary["equivalent_parameters"], plan.diagnostics.get("duplicates", [])):
            rows.append(dict(summary, **alias, id=alias["candidate_id"], lane=alias["target_lane_id"],
                             parameters=parameters, equivalent_parameters=[], generation_status="duplicate"))
    for behavior, info in directions.items():
        group = [r for r in rows if r["lateral_behavior"] == behavior]
        info.update(count_before_dedup=len(group), count_after_dedup=sum(not r["duplicate_of"] for r in group))
    return dict(base_directions=directions, base_candidate_count_before_dedup=len(rows),
                base_candidate_count_after_dedup=len(base.plans), base_candidates=rows)


def _representatives(rows):
    ranked=sorted(rows,key=lambda r: -(r['score'] if r['valid'] else -1.))
    selected=[]
    for key in ('source','lane','id'):
        for row in ranked:
            if len(selected)>=5:
                break
            if not any(x[key]==row[key] for x in selected):
                selected.append(row)
    # Keep per-candidate audit fields out of the existing reflection prompt.
    keys = ("id","source","lane","parameters","score","valid","reasons","progress","ttc","comfort",
            "gates","progress_m","collision_actor_ids","first_collision_s","ttc_actor_ids",
            "first_ttc_s","min_clearance_m")
    return [{k:row[k] for k in keys} for row in selected]


def _mpc_trigger(backend, settings, score):
    """score 仅取本阶段有效胜者的原始分数，None 表示没有可评分的候选。"""
    trigger=settings['mpc_trigger']
    mode=trigger['mode'] if backend=='pdm_mpc' else 'off'
    threshold=None
    if mode=='non_perfect':
        threshold=1.-settings['score_tolerance']
    elif mode=='threshold':
        threshold=trigger['threshold']
    if score is None:
        run,reason=False,'no_valid_score'
    elif mode=='off':
        run,reason=False,'pdm_only' if backend=='pdm' else 'off'
    elif mode=='always':
        run,reason=True,'always'
    elif mode=='non_perfect':
        run=bool(score<threshold)
        reason='non_perfect' if run else 'perfect'
    elif mode=='threshold':
        run=bool(score<threshold)
        reason='below_threshold' if run else 'at_or_above_threshold'
    else:
        raise ValueError(f'未知MPC触发模式 {mode}')
    status='disabled' if mode=='off' else 'not_run'
    if score is not None and mode!='off' and not run:
        status='skipped'
    return dict(mpc_trigger_mode=mode,mpc_trigger_threshold=threshold,
                mpc_triggered=run,mpc_trigger_reason=reason,mpc_status=status)


class PDMPlanner(Planner):
    """试算只改变当前阶段状态。反思复用同一对象上的 BaseFrame，绝不跨帧缓存。"""
    def __init__(self, config):
        super().__init__(config)
        self.backend=config['planner']['backend']
        self.base=None
        self.stage=None
        self.last_motion=None

    def export_reference_state(self):
        state=super().export_reference_state()
        state['persistent']['last_motion']=deepcopy(self.last_motion)
        return state

    def restore_reference_state(self,state):
        super().restore_reference_state(state)
        # 反思回滚驾驶状态时，已构建的求解器仍留在同一规划器实例上。
        self._has_solved=hasattr(self,'qp')

    def annotate(self,scene,predictions):
        super().annotate(scene,predictions)
        scene.diagnostics['executed_maneuver']=deepcopy(self.last_motion)

    def _semantic_choice(self, scene, predictions, answer):
        manager=LocalReferenceManager(self.config)
        manager.import_state(self.references.export_state())
        choice=manager.select(scene,predictions,answer,hazard=bool(scene.rules.get('hazard_changed')))
        return choice,manager.export_state()

    def _freeze(self, scene, predictions, before):
        start=perf_counter()
        try:
            _validate_prediction_input(scene,predictions,
                                        self.n*self.dt+max(self.config['quality']['ttc_offsets_s']))
        except ValueError:
            # 不让不完整预测进入IDM或伪装成空路。由同一评分上下文记录不可评分原因。
            ctx=ScoreContext(scene,predictions,self.config,None,self.previous,self.previous_time)
            return BaseFrame(scene,predictions,before,None,None,LateralChoices(),
                             dict(selected_ids=[],selected_count=0),(),([],{}),ctx,[],ctx.score_base([]),
                             0.,perf_counter()-start)
        stop,reason=self._stop_target(scene,predictions)
        scoped, paths, scope=planning_view(scene,predictions,self.config)
        choice=base_choices(scoped,self.config,before["local_reference"])
        facts=dict(scene.diagnostics,maneuver_state=before['local_reference'])
        at=perf_counter()
        ctx=ScoreContext(replace(scene,diagnostics=facts),predictions,self.config,stop,
                         self.previous,self.previous_time)
        context_seconds=perf_counter()-at
        plans=generate(scoped,paths,self.config,choice,stop,road_surface=ctx.road) if not ctx.error else []
        if (not plans and not ctx.error and
                choice.directions[KEEP]["rejection_reason"] == "committed_lane_change"):
            # A disappearing/shortened target cannot authorize a second lane change.
            previous=before["local_reference"]
            cancel=dict(previous,phase="cancel",last_cancelled_at=scene.time,return_lane_id=None,
                        action=None,complete_since=None,revision=previous["revision"]+1)
            fallback=base_choices(scoped,self.config,cancel)
            if KEEP in fallback.choices:
                choice.choices={KEEP:fallback.choices[KEEP]}
                choice.directions[KEEP]=dict(fallback.directions[KEEP],selection_basis="cancel_invalid_target")
                plans=generate(scoped,paths,self.config,choice,stop,road_surface=ctx.road)
        at=perf_counter()
        reports=ctx.score_base(plans, options=choice)
        return BaseFrame(scene,predictions,before,stop,reason,choice,scope,(scoped,paths,scope),
                         deepcopy((self.rule_evidence,self.rule_observation_scope)),
                         ctx,plans,reports,at-start-context_seconds,perf_counter()-at+context_seconds)

    def _choice_for(self, plan, semantic):
        base=self.base
        if plan.diagnostics['source']=='semantic_pdm':
            return semantic
        return base.selection.choices[plan.diagnostics["lateral_behavior"]]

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
        semantic=self._semantic_choice(scoped,forecasts,answer)
        new=generate(scoped,forecasts,self.config,semantic[0],self.base.stop_s,answer)
        if not new:
            raise ValueError('没有与本帧语义目标相容的PDM路径')
        # 已采纳的反思可延续到下个控制帧。ID按本次阶段分配，不能按回答来源分配。
        for item in new:
            index=item.diagnostics['candidate_id'].rsplit('_',1)[-1]
            item.diagnostics['candidate_id']=('reflection_' if reflection else 'semantic_')+index
            item.diagnostics['candidate_source']='reflection_pdm' if reflection else 'semantic_pdm'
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
        semantic_proposed=0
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
            known={motion_key(p.states,p.controls):p.diagnostics['candidate_id'] for p in plans}
            extra=[]
            semantic_proposed=sum(1+len(item.diagnostics.get("duplicates", [])) for item in new)
            for item in new:
                key=motion_key(item.states,item.controls)
                if key in known:
                    aliases[item.diagnostics['candidate_id']]=dict(
                        id=known[key], parameters=item.diagnostics['pdm_parameters'],
                        candidate_source=item.diagnostics['candidate_source'],
                        lateral_behavior=item.diagnostics['lateral_behavior'],
                        target_lane_id=item.diagnostics['target_lane_id'],
                        duplicates=item.diagnostics.get("duplicates", []))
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
                  semantic_candidate_count_before_dedup=semantic_proposed,
                  semantic_candidate_count_after_dedup=len(plans)-len(b.plans),
                  reference_m=b.context.reference_m,reference_source=b.context.reference_source,
                  reference_valid=b.context.reference_m is not None,base_reused=reflection,
                  resolved_pdm_parameters=answer.pdm_parameters if answer else None,
                  pdm_selection=choice,score_timing=timer,aliases=aliases,candidates=summaries,
                  **_base_audit(b,summaries),
                  best_pdm_candidate_id=None,best_pdm_score=None,mpc_score=None,mpc_score_delta=None,
                  **_mpc_trigger(self.backend,self.config['pdm'],None if i is None else reports[i].score))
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
                    selected_lateral_behavior=pdm.diagnostics["lateral_behavior"],
                    selected_target_lane_id=pdm.diagnostics["target_lane_id"],
                    selected_speed_fraction=pdm.diagnostics["speed_fraction"],
                    selected_pdm_source=pdm.diagnostics["candidate_source"],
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
                                    reference_choice=(selection,state),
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
                    md.update(candidate_id=source,source=source,candidate_source=source,
                              target_lane_id=self.references.state['target_lane_id'],
                              source_lane_id=state['source_lane_id'],
                              lateral_behavior=pdm.diagnostics["lateral_behavior"],
                              reference_centerline=pdm.diagnostics["reference_centerline"],
                              seed_candidate_id=pdm.diagnostics["candidate_id"])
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
            source=('reflection_pdm' if reflection and pdm.diagnostics['source']=='semantic_pdm'
                    else pdm.diagnostics['source'])
            final_diag=dict(pdm.diagnostics,local_reference=selection.diagnostics,
                            candidate_source=source,rule_evidence=self.rule_evidence,
                            rule_observation_scope=self.rule_observation_scope,
                            planning_object_selection=b.scope if pdm.diagnostics['source']=='base_pdm' else selection_scope)
        else:
            source=chosen.diagnostics['source']
            final_diag=dict(chosen.diagnostics)
        for summary in summaries:
            summary["selected"] = summary["id"] == final_diag["candidate_id"]
        diag.update(final_source=source,mpc_adopted=chosen is not pdm,
                    representatives=_representatives(summaries),selected_id=final_diag['candidate_id'],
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
        if self.config['pdm']['debug_trajectories']:
            diag["debug_trajectories"] = [
                dict(id=p.diagnostics["candidate_id"], source=p.diagnostics["candidate_source"],
                     behavior=p.diagnostics["lateral_behavior"], xy=p.states[:,:2].tolist()) for p in plans]
        plan=replace(chosen,diagnostics=final_diag)
        return Stage(plan,quality,plans,pdm,optimized,timer)
