"""同一快模型窗口的事件去重、代表轨迹及未择优的分数变化。"""
from collections import Counter


def _mpc_fields(stats, prefix=''):
    fields=('mpc_trigger_mode','mpc_trigger_threshold','mpc_triggered','mpc_trigger_reason',
            'mpc_status','mpc_score','mpc_score_delta')
    return {**{prefix+k:stats.get(k) for k in fields},
            **{prefix+k:stats.get('score_timing',{}).get(k) for k in ('refinement_s','rescore_s')}}


class PDMRuntime:
    def __init__(self, config):
        self.group = config['planner'].get('experiment_group')
        self.apf_enabled = (config['planner']['backend'] == 'pdm_mpc'
                            and config['pdm']['refinement']['apf_enabled'])
        self.suppress=config['pdm']['suppress_repeat_reflection']
        self.events=set()
        self.counts=Counter(stages=0,regular_stages=0,reflection_stages=0,
                            mpc_triggered=0,mpc_skipped=0,mpc_disabled=0,mpc_no_valid_score=0,
                            regular_mpc_triggered=0,reflection_mpc_triggered=0)
        self.sources=Counter()
        self.status=Counter()
        self.trigger_reasons=Counter()
        self.refinement_s=0.
        self.rescore_s=0.
        self.mpc_gains=[]
        self.reflection_gains=[]

    def new_window(self):
        self.events.clear()

    def repeated(self, plan, quality, reasons, scene):
        # 数值抖动不产生新事件。新冲突对象、规则或已失效的目标单独处理。
        m=quality.metrics
        d=plan.diagnostics
        event=(tuple(r.split('=')[0] for r in reasons),
               tuple(sorted(m.get('collision_actor_ids',()))),tuple(sorted(m.get('ttc_actor_ids',()))),
               d.get('wait_reason'),d.get('must_wait'),scene.rules.get('stop_s'),
               scene.rules.get('speed_limit'),d.get('semantic_rejection'),
               tuple((e.get('goal_id'),e.get('status')) for e in d.get('goal_events',())
                     if e.get('status') in ('passed','invalid','expired')))
        repeated=event in self.events
        self.events.add(event)
        return self.suppress and repeated

    def record(self, writer, scene, stages, final, answer, decision, event, retrieval,
               timing, samples, raw, errors):
        primary=stages[0].plan.diagnostics
        first=primary['pdm']
        redo=stages[1].plan.diagnostics['pdm'] if len(stages)>1 else {}
        alternatives={}
        final_id=final.diagnostics.get('candidate_id')
        for idx,stage in enumerate(stages):
            for plan in (stage.winner,stage.optimized):
                if plan is not None and plan.diagnostics['candidate_id']!=final_id:
                    alternatives[plan.diagnostics['candidate_id']]=dict(states=plan.states,controls=plan.controls)
            for key,value in stage.elapsed.items():
                if idx and key.startswith('base_'):
                    continue
                name=('reflection_' if idx else '')+key
                timing[name]=value
                if value:
                    samples.setdefault(name[:-2],[]).append(value)
            stats=stage.plan.diagnostics['pdm']
            self.status[stats['mpc_status']]+=1
            self.trigger_reasons[stats['mpc_trigger_reason']]+=1
            stage_name='reflection' if idx else 'regular'
            self.counts['stages']+=1
            self.counts[stage_name+'_stages']+=1
            self.counts['mpc_triggered']+=int(stats['mpc_triggered'])
            self.counts[stage_name+'_mpc_triggered']+=int(stats['mpc_triggered'])
            self.counts['mpc_skipped']+=int(stats['mpc_status']=='skipped')
            self.counts['mpc_disabled']+=int(stats['mpc_trigger_reason'] in ('off','pdm_only'))
            self.counts['mpc_no_valid_score']+=int(stats['mpc_trigger_reason']=='no_valid_score')
            self.refinement_s+=stage.elapsed['refinement_s']
            self.rescore_s+=stage.elapsed['rescore_s']
            if stats['mpc_score_delta'] is not None:
                self.mpc_gains.append(stats['mpc_score_delta'])
            rows=stats['candidates']
            if idx:
                rows=[r for r in rows if r['source']!='base_pdm']
            self.counts['scored']+=len(rows)
            self.counts['invalid_scores']+=sum(not r['valid'] for r in rows)
        if 'model_s' in event:
            timing['reflection_model_s']=event['model_s']
        for key in ('model_s','reflection_s','reflection_model_s'):
            if timing.get(key):
                samples.setdefault(key[:-2],[]).append(timing[key])
        gain=decision['q1']-decision['q0'] if decision['q1'] is not None else None
        if gain is not None:
            self.reflection_gains.append(gain)
        self.counts['frames']+=1
        for key in ('low','triggered','suppressed','adopted','retrieved'):
            self.counts[key]+=int(decision[key])
        self.counts['failed_reflections']+=int('error' in event)
        self.counts['answers']+=int(raw is not None)+int('raw' in event)
        self.counts['invalid_answers']+=int(raw is not None and bool(errors))+int('raw' in event and 'answer' not in event)
        self.counts['invalid_parameters']+=sum('pdm' in e.lower() for e in [*errors,event.get('error','')])
        adjusted=bool(redo and redo.get('resolved_pdm_parameters')!=first['resolved_pdm_parameters'])
        self.counts['parameter_adjustments']+=int(adjusted)
        self.counts['zero_score']+=int(final.diagnostics['final_score']==0.)
        self.sources[final.diagnostics.get('final_source') or 'failed']+=1
        # plans 已保存胜出阶段及其最终数组。只补存另一阶段和非最终代表轨迹。
        other=None
        if redo:
            other=dict(first if decision['adopted'] else redo)
            other['candidates']=[r for r in other['candidates'] if r['source']!='base_pdm']
            other.pop("base_directions", None)
            other.pop("base_candidates", None)
        writer.append('pdm_stages',dict(frame_id=scene.frame_id,sim_time=scene.time,
            experiment_group=self.group,apf_enabled=self.apf_enabled,
            planner_backend=primary['planner_backend'],regular_decision=answer.model_output if answer else None,
            strategy_profile=primary.get('strategy'),regular_best_score=decision['q0'],
            reflection_triggered=decision['triggered'],reflection_suppressed=decision['suppressed'],
            reflection_reason=decision['reason'],reflection_adopted=decision['adopted'],
            retrieved_memory_ids=[r['id'] for r in retrieval.records],
            reflection_parameters=redo.get('resolved_pdm_parameters'),parameters_adjusted=adjusted,
            reflection_best_pdm_score=redo.get('best_pdm_score'),reflection_best_score=decision['q1'],
            **_mpc_fields(first),**_mpc_fields(redo,'reflection_'),
            reflection_score_delta=gain,other_stage=other,alternative_trajectories=alternatives,
            final_source=final.diagnostics.get('final_source'),final_score=final.diagnostics.get('final_score'),
            **{k:final.diagnostics['pdm'].get(k) for k in ('base_candidate_count_before_dedup',
                'base_candidate_count_after_dedup','base_direction_counts','selected_lateral_behavior',
                'selected_target_lane_id','selected_speed_fraction','mpc_adopted')},
            final_id=final_id,**{k:first[k] for k in ('base_candidate_count','semantic_candidate_count',
                'resolved_pdm_parameters','best_pdm_candidate_id','best_pdm_score')}))

    def summary(self):
        n=self.counts['frames']
        triggered=self.counts['triggered']
        def rate(total,count=n):
            return total/count if count else None
        return dict(experiment_group=self.group,apf_enabled=self.apf_enabled,
            counts=dict(self.counts),sources=dict(self.sources),mpc_status=dict(self.status),
            mpc_trigger_reasons=dict(self.trigger_reasons),
            mpc_trigger_rate=rate(self.counts['mpc_triggered'],self.counts['stages']),
            regular_mpc_trigger_rate=rate(self.counts['regular_mpc_triggered'],self.counts['regular_stages']),
            reflection_mpc_trigger_rate=rate(self.counts['reflection_mpc_triggered'],self.counts['reflection_stages']),
            total_refinement_s=self.refinement_s,total_rescore_s=self.rescore_s,
            base_pdm_selection_rate=rate(self.sources['base_pdm']),
            semantic_pdm_selection_rate=rate(self.sources['semantic_pdm']),
            mpc_adoption_rate=rate(self.sources['regular_mpc']+self.sources['reflection_mpc']),
            mpc_improvement_rate=rate(sum(x>0 for x in self.mpc_gains),len(self.mpc_gains)),
            mean_mpc_gain=rate(sum(self.mpc_gains),len(self.mpc_gains)),
            reflection_trigger_rate=rate(triggered),
            reflection_adoption_rate=rate(self.counts['adopted'],triggered),
            mean_reflection_gain=rate(sum(self.reflection_gains),len(self.reflection_gains)),
            parameter_adjustment_rate=rate(self.counts['parameter_adjustments'],triggered),
            invalid_parameter_rate=rate(self.counts['invalid_parameters'],self.counts['answers']))
