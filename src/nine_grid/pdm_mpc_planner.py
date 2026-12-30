"""EP-Plan 串行后端。冻结基础候选和评分参照，每阶段只优化一个控制序列。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from shapely.errors import GEOSException

from .contracts import PlanResult, QualityReport
from .local_reference import LocalReferenceManager
from .pdm_planner import generate, trajectory_key
from .pdm_scoring import ScoreContext
from .pdm_topology import KEEP, LEFT, RIGHT, LateralOptions, lateral_options
from .planner import Planner, _validate_prediction_input
from .planning_objects import planning_view
from .trajectory_selection import selection_details


@dataclass
class BaseFrame:
    scene: object
    predictions: object
    before: dict
    stop_s: float | None
    wait_reason: str | None
    options: LateralOptions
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
    gates = {k:float(v) for k,v in m.get('gates', {}).items()}
    fields = {k:d.get(k) for k in ('candidate_id','candidate_source','lateral_behavior',
              'source_lane_id','target_lane_id','reference_centerline','speed_fraction','desired_speed',
              'following_parameters','dynamics_parameters')}
    return dict(fields, id=d['candidate_id'], source=d['source'], lane=d.get('target_lane_id'),
                generation_status='generated', rejection_reason=None if report.valid else report.reasons,
                duplicate_of=None, selected=False, total_score=report.score,
                collision_score=gates.get('collision_free'), road_score=gates.get('on_road'),
                direction_score=gates.get('correct_direction'), rule_score=gates.get('rules'),
                progress_score=m.get('progress'), ttc_score=m.get('ttc'), comfort_score=m.get('comfort'),
                parameters=d.get('pdm_parameters'), score=report.score, valid=report.valid,
                reasons=report.reasons, **{k:m.get(k) for k in
                ('progress','ttc','comfort','gates','progress_m','collision_actor_ids',
                 'first_collision_s','ttc_actor_ids','first_ttc_s','min_clearance_m',
                 'right_pass_type','right_pass_actor_ids')},
                equivalent_parameters=d.get('equivalent_parameters', []))


def _base_audit(base, summaries):
    directions = deepcopy(base.options.directions)
    if base.context.error:
        for behavior in (KEEP, LEFT, RIGHT):
            info = directions.setdefault(behavior, dict(source_lane_id=base.scene.ego.lane_id,
                                                        target_lane_id=None))
            info.update(available=False, rejection_reason=info.get('rejection_reason') or base.context.error)
    duplicates = []
    for plan, row in zip(base.plans, summaries):
        for alias in plan.diagnostics.get('equivalent_candidates', ()):
            duplicates.append(dict(row, **alias, id=alias['candidate_id'], lane=alias['target_lane_id'],
                                   generation_status='duplicate', equivalent_parameters=[]))
    for behavior, info in directions.items():
        after = sum(r['lateral_behavior'] == behavior for r in summaries[:len(base.plans)])
        before = after + sum(r['lateral_behavior'] == behavior for r in duplicates)
        info.update(count_before_dedup=before, count_after_dedup=after)
    return dict(base_directions=directions, base_duplicates=duplicates,
                base_candidate_count_before_dedup=len(base.plans)+len(duplicates),
                base_candidate_count_after_dedup=len(base.plans))


def _representatives(rows):
    ranked=sorted(rows,key=lambda r: -(r['score'] if r['valid'] else -1.))
    selected=[]
    for key in ('source','lane','id'):
        for row in ranked:
            if len(selected)>=5:
                break
            if not any(x[key]==row[key] for x in selected):
                selected.append(row)
    # 新增审计字段只写日志。维持反思模型看到的原有对比摘要，避免重复参数和分项。
    keys=('id','source','lane','parameters','score','valid','reasons','progress','ttc','comfort',
          'gates','progress_m','collision_actor_ids','first_collision_s','ttc_actor_ids',
          'first_ttc_s','min_clearance_m')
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
            return BaseFrame(scene,predictions,before,None,None,LateralOptions(),
                             dict(selected_ids=[],selected_count=0),(),([],{}),ctx,[],ctx.score_base([]),
                             0.,perf_counter()-start)
        stop,reason=self._stop_target(scene,predictions)
        scoped, paths, scope=planning_view(scene,predictions,self.config)
        options=lateral_options(scoped,self.config,before['local_reference'])
        at=perf_counter()
        ctx=ScoreContext(scene,predictions,self.config,stop,self.previous,self.previous_time,
                         defer_navigation=True)
        context_seconds=perf_counter()-at
        plans=generate(scoped,paths,self.config,options,stop) if not ctx.error else []
        at=perf_counter()
        if not ctx.error:
            maneuver = before['local_reference']
            if (maneuver.get('phase') in ('initiate','hold') and KEEP in options.choices
                    and not any(s['phase']=='hold' for _,s in options.choices.values())):
                maneuver = options.choices[KEEP][1]
            facts=dict(scene.diagnostics,maneuver_state=maneuver)
            if options.required_lane_id:
                facts['required_lane_id']=options.required_lane_id
            ctx.bind_navigation(replace(scene,diagnostics=facts),predictions,self.config)
        reports=ctx.score_base(plans)
        return BaseFrame(scene,predictions,before,stop,reason,options,scope,(scoped,paths,scope),
                         deepcopy((self.rule_evidence,self.rule_observation_scope)),
                         ctx,plans,reports,at-start-context_seconds,perf_counter()-at+context_seconds)

    def _choice_for(self, plan, semantic):
        if plan.diagnostics['source']=='semantic_pdm':
            return semantic
        return self.base.options.choices[plan.diagnostics['lateral_behavior']]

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
        new=generate(scoped,forecasts,self.config,semantic[0],self.base.stop_s,answer,
                     prefix='reflection' if reflection else 'semantic')
        if not new:
            raise ValueError('没有与本帧语义目标相容的PDM路径')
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
            known={trajectory_key(p):p.diagnostics['candidate_id'] for p in plans}
            extra=[]
            for item in new:
                key=trajectory_key(item)
                for alias in item.diagnostics.get('equivalent_candidates', ()):
                    aliases[alias['candidate_id']]=dict(alias, id=known.get(key,alias['duplicate_of']))
                if key in known:
                    data=item.diagnostics
                    aliases[data['candidate_id']]=dict(id=known[key], duplicate_of=known[key],
                        parameters=data['pdm_parameters'], candidate_source=data['candidate_source'],
                        lateral_behavior=data['lateral_behavior'], source_lane_id=data['source_lane_id'],
                        target_lane_id=data['target_lane_id'])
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
        audit=_base_audit(b,summaries)
        reference_index=b.context.reference_index
        semantic_count=len(plans)-len(b.plans)
        diag=dict(base_candidate_count=len(b.plans),semantic_candidate_count=semantic_count,
                  semantic_candidate_count_before_dedup=semantic_count+len(aliases),
                  semantic_candidate_count_after_dedup=semantic_count,
                  pdm_candidate_count_before_dedup=(audit['base_candidate_count_before_dedup']+
                                                    semantic_count+len(aliases)),
                  pdm_candidate_count_after_dedup=len(plans),
                  mpc_mode='off' if self.backend=='pdm' else (
                      'apf' if self.config['pdm']['refinement']['apf_enabled'] else 'plain'),
                  **audit,
                  reference_candidate_id=(b.plans[reference_index].diagnostics['candidate_id']
                                          if reference_index is not None else None),
                  compliant_base_count=sum(q.valid and all(q.metrics['gates'].values()) for q in b.reports),
                  reference_m=b.context.reference_m,reference_source=b.context.reference_source,
                  reference_valid=b.context.reference_m is not None,base_reused=reflection,
                  resolved_pdm_parameters=answer.pdm_parameters if answer else None,
                  pdm_selection=choice,score_timing=timer,aliases=aliases,candidates=summaries,
                  best_pdm_candidate_id=None,best_pdm_score=None,mpc_score=None,mpc_score_delta=None,
                  selected_lateral_behavior=None,selected_target_lane_id=None,selected_speed_fraction=None,
                  selected_desired_speed=None,final_source=None,mpc_adopted=False,mpc_score_gain=None,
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
        stop_s,wait_reason=b.stop_s,b.wait_reason
        branch_distance=pdm.diagnostics.get('branch_stop_distance_m')
        if branch_distance is not None:
            # 只向该胜者的局部优化传递链尾约束，共享信号灯与评分上下文保持原值。
            branch_stop=b.context.route.initial+branch_distance
            if stop_s is None or branch_stop<stop_s:
                stop_s,wait_reason=branch_stop,'navigation_branch_end'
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
                                    reference_choice=(selection,state),
                                    prepared=(b.before,stop_s,wait_reason,intent,view))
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
                    md.update(candidate_id=source,source=source,optimizer_source=md.get('candidate_source'),
                              candidate_source=source,
                              target_lane_id=self.references.state['target_lane_id'],
                              source_lane_id=state['source_lane_id'],
                              lateral_behavior=pdm.diagnostics['lateral_behavior'])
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
        for row in summaries:
            row['selected']=row['candidate_id']==final_diag['candidate_id']
        diag.update(representatives=_representatives(summaries),selected_id=final_diag['candidate_id'],
                    selected_lateral_behavior=pdm.diagnostics['lateral_behavior'],
                    selected_target_lane_id=state['target_lane_id'],
                    selected_speed_fraction=pdm.diagnostics['speed_fraction'],
                    selected_desired_speed=pdm.diagnostics['desired_speed'],
                    final_source=source,mpc_adopted=chosen is not pdm,
                    mpc_score_gain=quality.score-qp.score if diag['mpc_score'] is not None else None,
                    stage_score=quality.score,all_zero=quality.score==0,
                    candidate_count=len(summaries),valid_count=sum(q['valid'] for q in summaries))
        # 模型建议在下一帧可继续生成附加候选，实际动作由选中车道与控制确定。
        lane=self.references.state
        # 最近车道已改变时继续跟踪原车道前车，直到超越、离开观测或动作取消。
        right=b.context.right_pass
        if right.front and (pdm.diagnostics['lateral_behavior']==RIGHT or
                            (lane.get('right_pass') and lane['phase'] in ('complete','keep'))):
            lane['right_pass']=dict(source=right.source, actors=list(right.front), kind=right.kind)
        else:
            lane.pop('right_pass',None)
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
        if stop_s is not None and chosen.states[-1,3]<stopped:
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
                          goal_state=self.goals.diagnostics(),stop_s=stop_s,wait_reason=wait_reason,
                          must_wait=stop_s is not None,cold_start=cold_start,
                          deadline_missed=diag['mpc_status']=='timeout',planning_seconds=perf_counter()-start,pdm=diag)
        plan=replace(chosen,diagnostics=final_diag)
        return Stage(plan,quality,plans,pdm,optimized,timer)
