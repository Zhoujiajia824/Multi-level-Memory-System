"""按真实仿真时间调度检索、重规划及同步/异步模型。"""
from __future__ import annotations
import copy
import hashlib
import json
import logging
import math
import os
import time
import numpy as np
from shapely.geometry import box, Polygon
from .contracts import ANSWER_PROTOCOL_VERSION, output_protocol, ReflectionTask, RetrievalResult, plain
from .pdm_runtime import PDMRuntime
from .goals import build_goal_reference
from .highway import HighwayAdapter
from .memory import MemoryStore
from .models import VisionClient, CommunicationFailure, parse_answer, build_prompt, local_line, model_image_paths
from .planner_factory import create_planner
from .planning_context import prepare_planning_context
from .perception_scope import perception_scene
from .prediction import Predictor
from .quality import (evaluate, admissible, reflection_reasons,
                      eligible_for_reflection, accept_revision)
from .representations import build_representations, DINOExtractor, NineGridBuilder, render_goal_overlay
from .retrieval import retrieve
from .runtime import EpisodeWriter, ReflectionWorker, make_record
from .async_inference import AsyncInferenceTask, AsyncFastModelWorker
from .async_admission import AsyncAdmissionTask, AsyncAdmissionWorker
from .carla_sensor_policy import sensor_policy
from .control_clock import execution_prefix_count

logger=logging.getLogger(__name__)


def _timing_summary(values):
    if not values:return {'count':0}
    return dict(count=len(values),p50_ms=float(np.percentile(values,50))*1000,
                p95_ms=float(np.percentile(values,95))*1000,max_ms=float(max(values))*1000)


def _actual_control_evidence(result):
    """只读取执行器报告的物理控制，不把规划首项冒充实际执行。"""
    runtime=result.get('runtime') or {}
    evidence=runtime.get('last_applied_control') or result.get('last_applied_control') or result.get('control_response')
    if isinstance(evidence,dict):
        control=evidence.get('control')
        if control is None and 'acceleration_mps2' in evidence and 'steering_rad_left' in evidence:
            control=[evidence['acceleration_mps2'],evidence['steering_rad_left']]
    else:
        control=evidence
    try:
        values=np.asarray(control,float)
    except (TypeError,ValueError,OverflowError):
        values=None
    if values is None or values.shape!=(2,) or not np.isfinite(values).all():
        return None,evidence
    return values.tolist(),evidence


def _bind_previous_control(scene,cached_control):
    """当前冻结观测的控制优先；异步执行后的新证据不能被上一轮缓存覆盖。"""
    if 'previous_control' in scene.diagnostics:
        value=scene.diagnostics['previous_control']
        source='current_snapshot'
    elif cached_control is not None:
        value=cached_control
        source='previous_execution_result_fallback'
    else:
        return None
    try:
        control=np.asarray(value,float)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('本帧前次执行控制必须是有限[a,delta]，不能以旧缓存替代非法证据') from exc
    if control.shape!=(2,) or not np.isfinite(control).all():
        raise ValueError('本帧前次执行控制必须是有限[a,delta]，不能以旧缓存替代非法证据')
    scene.diagnostics['previous_control']=control.tolist()
    scene.diagnostics['previous_control_source']=source
    scene.diagnostics['previous_control_frame_id']=scene.frame_id
    return control.tolist()


def capture_payload(scene):
    """冻结可达局部地图，完整地图在轮次资产中只保存一次。"""
    x,y=scene.ego.position
    region=box(x-150,y-150,x+150,y+150)
    lanes=[]
    for lane in scene.lanes:
        poly=Polygon(lane.polygon).intersection(region)
        if poly.is_empty:
            continue
        payload=plain(lane)
        payload['center']=plain(local_line(lane.center,scene.ego.position,150))
        payload['polygon_wkt']=poly.wkt
        payload.pop('polygon',None)
        payload['boundaries']=[{**plain(b),'points':plain(local_line(b['points'],scene.ego.position,150))} for b in lane.boundaries]
        lanes.append(payload)
    return dict(frame_id=scene.frame_id,time=scene.time,version=scene.version,coordinates=scene.coordinates,
        ego=plain(scene.ego),actors=plain(scene.actors),lanes=lanes,route=plain(scene.route),
        route_lane_ids=scene.route_lane_ids,drivable_wkt=scene.drivable.intersection(region).wkt,
        scenario=scene.scenario,rules=plain(scene.rules),diagnostics=plain(scene.diagnostics),
        sensor_assets=plain({key:value for key,value in scene.assets.items() if key in (
            'camera_images','camera_manifest_json','original_camera_images','depth_images','current_state_json')}),
        global_map_asset=scene.assets.get('global_map_json'),map_crop='局部显示为自车中心前后左右各150米；完整地图另存为不可变资产')


def revise_once(planner, before, task, client, config, writer, *, stages=None):
    """单次反思事务。拒绝、模型错误或重求解异常均恢复首轮实际后状态。"""
    first=planner.export_reference_state()
    chosen=False
    event=dict(frame_id=task.frame_id,time=task.time,q0=task.quality.score,q1=None,
               original_answer=task.raw_answer,first_plan=task.plan,retrieved=task.retrieval.scores,
               reasons=task.errors)
    pdm=stages is not None
    if pdm:
        first_stage=planner.stage
        event['first_plan']=task.plan.diagnostics['candidate_id']
    try:
        prompt=build_prompt(task.scene,task.representations,task.retrieval,task,config=config)
        images=model_image_paths(task.scene,task.representations)
        writer.append('model_inputs',dict(frame_id=task.frame_id,time=task.time,
                      role='reflection',prompt=prompt,images=images))
        call_start=time.perf_counter()
        try:
            raw=client.call(prompt,images)
        finally:
            event['model_s']=time.perf_counter()-call_start
        event['raw']=raw
        answer=parse_answer(raw,task.scene,source='reflection',
            max_characters=config['models']['answer_max_characters'],
            reference=task.scene.diagnostics['goal_reference'],config=config)
        event['answer']=answer
        planner.restore_reference_state(before)
        if pdm:
            revised=planner.solve(task.scene,task.predictions,answer,reuse_base=True)
            stages.append(planner.stage)
            revised_quality=planner.stage.quality
        else:
            revised=planner.solve(task.scene,task.predictions,answer)
            revised_quality=evaluate(task.scene,revised,task.baseline,task.predictions,config)
        event.update(q1=revised_quality.score,revision=revised.diagnostics.get('candidate_id') if pdm else revised,
                     quality=revised_quality)
        chosen=bool(revised.diagnostics.get('semantic_enabled') and
                    accept_revision(revised,revised_quality,task.quality))
        event['reason']='修正语义生效且同帧评分不下降' if chosen else '修正语义未生效、候选或评分无效、帧不一致或评分下降'
        if pdm and chosen:
            chosen=revised_quality.score>task.quality.score
            event['reason']='反思阶段评分提高' if chosen else '同分保留常规结果'
        if chosen:
            return revised,revised_quality,planner.intent if pdm else answer,event
    except (CommunicationFailure,ValueError,RuntimeError,OSError,ArithmeticError,TypeError,KeyError) as error:
        event.update(reason='反思失败，保留首轮',error=f'{type(error).__name__}: {error}')
    finally:
        if not chosen:
            planner.restore_reference_state(first)
            if pdm:
                planner.stage=first_stage
        event['adopted']=chosen
        writer.append('reflection',event)
    return task.plan,task.quality,task.answer,event


def run_episode(config,model_settings,episode_id,episodes_dir,memory_read_dir=None,memory_write_dir=None,
                retrieve_enabled=False,write_enabled=False,memory_mode='collect',seed=1,live=False,video=False,
                fast_client=None,reflection_client=None,extractor=None,adapter_factory=None):
    if config.get('platform') == 'nuplan':
        raise ValueError('nuPlan由官方模拟器驱动，请使用 scripts/run_nuplan.py')
    if memory_mode=='formal' and write_enabled:
        raise ValueError('正式评测记忆库只读')
    config={**config,'memory':{**config.get('memory',{}),'mode':memory_mode}}
    model_settings={key:{**value,'model':config['models']['model_id']}
                    for key,value in model_settings.items() if key in ('fast','reflection')}
    fast=fast_client if fast_client is not None else VisionClient('fast',model_settings['fast'],config=config)
    reflection=reflection_client if reflection_client is not None else VisionClient('reflection',model_settings['reflection'],config=config)
    # 基础模式仍保留低频表示与质量诊断；语义和记忆开关不由诊断启用。
    pure_base=not (fast.enabled or reflection.enabled or retrieve_enabled or write_enabled)
    execution_mode='pure_base' if pure_base else 'full_pipeline'
    planner_backend=config.get('planner',{}).get('backend','mpc')
    is_pdm=planner_backend in ('pdm','pdm_mpc')
    protocol=output_protocol(config)
    pdm_runtime=PDMRuntime(config) if is_pdm else None
    runtime_mode=config.get('carla',{}).get('runtime_mode','sync') if config.get('platform','highway')=='carla' else 'sync'
    if runtime_mode not in ('sync','async'):
        raise ValueError('CARLA运行模式只支持sync或async')
    asynchronous=runtime_mode=='async'
    planning_period=1./float(config['clock']['planner_hz'])
    source_period=1./float(config['clock']['fast_hz'])
    execution_count=execution_prefix_count(config)
    diagnostic_config=config.get('diagnostics',{})
    diagnostics_enabled=bool(diagnostic_config.get('enabled',True))
    representations_enabled=diagnostics_enabled or not pure_base
    quality_enabled=is_pdm or diagnostics_enabled or not pure_base or memory_mode=='formal'
    skipped_stages=[] if diagnostics_enabled else ['base_diagnostics_explicitly_disabled']
    # 本地模型导入/配置先于图像解码，且绝不以随机特征替代真实权重。
    if (retrieve_enabled or write_enabled or (diagnostics_enabled and diagnostic_config.get('dino',True))) and extractor is None:
        dino=config.get('dino',{})
        extractor=DINOExtractor(dino.get('model','models/dinov2-base'),device=dino.get('device'),
                                local_files_only=dino.get('local_files_only',True))
    store=MemoryStore(memory_read_dir if retrieve_enabled else None,memory_write_dir if write_enabled else None)
    records=store.snapshot()
    writer=EpisodeWriter(episodes_dir,episode_id)
    file_handler=logging.FileHandler(writer.path/'run.log',encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s'))
    logging.getLogger().addHandler(file_handler)
    try:
        writer.save('configuration.json',dict(parameters=config,
            models={role:getattr(client,'settings',model_settings[role])
                    for role,client in (('fast',fast),('reflection',reflection))},seed=seed,
            effective_parameters_sha256=hashlib.sha256(json.dumps(plain(config),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest(),
            numerical_threads={name:os.environ.get(name) for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
            answer_protocol_version=ANSWER_PROTOCOL_VERSION,model_output_protocol=protocol,
            execution_mode=execution_mode,runtime_mode=runtime_mode,skipped_stages=skipped_stages,
            retrieval_enabled=retrieve_enabled,write_enabled=write_enabled,memory_mode=memory_mode,
            memory_read_dir=str(memory_read_dir),memory_write_dir=str(memory_write_dir),snapshot_id=store.snapshot_id,
            snapshot_records=[{'id':r['id'],'revision':r.get('revision',1)} for r in records],excluded_records=store.audit))
    except BaseException:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()
        raise
    adapter=None
    worker=None
    async_fast=None
    admission_worker=None
    consume_async_results=None
    source_contexts={}
    video_recorder=None
    summary=dict(episode_id=episode_id,seed=seed,scenario=config.get('scenario','highway'),
        simulated_seconds=0.,steps=0,collision=False,arrival=False,planning_failures=0,
        quality_predicted_conflicts=0,quality_valid=0,quality_total=0,fast_calls=0,communication_failures=0,
        invalid_answers=0,retrieval_hits=0,written_fast=0,offroad_steps=0,
        initialization_candidate_steps=0,
        termination_reason='initialization_failure',progress_m=0.,execution_mode=execution_mode,runtime_mode=runtime_mode,
        planner_backend=planner_backend,reference_backend='base_pdm' if is_pdm else planner_backend,reflection_planning_backend=planner_backend,
        fast_requests=0,source_periods_skipped=0,planning_periods_skipped=0,
        async_stale_results=0,async_pending_replaced=0,async_submission_rejected=0,
        async_goal_passed_on_arrival=0,
        skipped_stages=skipped_stages,
        reflection=dict(accepted=0,queue_full=0,completed=0,rejected=0,failed=0,written=0))
    start_wall=time.monotonic()
    logger.info('开始 %s，场景=%s，seed=%s，检索=%s，写入=%s',episode_id,config.get('scenario'),seed,retrieve_enabled,write_enabled)
    logger.info('控制与同帧反思后端 %s，评分参照 %s',planner_backend,summary['reference_backend'])
    if pure_base:
        logger.info('纯基础规划：模型/检索/写入关闭；低频表示与参照评分=%s，规划频率=%sHz',diagnostics_enabled,config['clock']['planner_hz'])
    used=[]
    timing_samples={'planning_cold':[],'planning_warm':[],'mpc_cold':[],'mpc_warm':[],
                    'prediction':[],'decision_pipeline':[],
                    'retrieval':[],'snapshot':[],'snapshot_build':[],'observation_wait':[],
                    'physics_step':[],
                    'video_display':[],'control_cycle':[],'world_plan':[],
                    'representations':[],'reference':[],'quality':[],'goal_overlay':[],
                    'simulation_cycle':[],'wall_cycle_interval':[]}
    planning_overruns=0
    mpc_overruns=0
    optimizer_budget_overruns=0
    try:
        writer.append('memory_snapshot',dict(snapshot_id=store.snapshot_id,read_enabled=retrieve_enabled,
            accepted=[{'id':record['id'],'revision':record.get('revision',1)} for record in records],
            excluded=store.audit))
        if store.audit:
            reasons='；'.join(dict.fromkeys(str(item.get('reason','原因未提供')) for item in store.audit[:3]))
            logger.warning('轮初记忆快照接纳%d条、排除%d条；排除原因示例：%s',len(records),len(store.audit),reasons[:400])
        else:
            logger.info('轮初记忆快照接纳%d条、排除0条',len(records))
        if adapter_factory is None:
            if config.get('platform','highway') == 'carla':
                from .carla_adapter import CarlaAdapter
                adapter_factory=CarlaAdapter
            else:
                adapter_factory=HighwayAdapter
        adapter=adapter_factory(config,seed,episode_id,live)
        if hasattr(adapter,'set_output_directory'):
            adapter.set_output_directory(writer.path)
        if hasattr(adapter,'set_representation_capture_enabled'):
            adapter.set_representation_capture_enabled(representations_enabled)
        if hasattr(adapter,'set_sensor_policy'):
            policy=sensor_policy(bool(fast.enabled),bool(reflection.enabled),bool(video),bool(live))
            adapter.set_sensor_policy(policy)
            writer.append('sensor_policy',policy)
        if video:video_recorder=adapter.start_recording(writer.path/'video.mp4')
        planner=create_planner(config)
        reference_planner=create_planner(config) if quality_enabled and not is_pdm else None
        predictor=Predictor(config)
        grids=NineGridBuilder(config) if representations_enabled else None
        if asynchronous and not pure_base:
            worker=ReflectionWorker(reflection,lambda:create_planner(config),config,store,writer,write_enabled)
        if asynchronous and fast.enabled:
            async_fast=AsyncFastModelWorker(fast,config=config,writer=writer)
            admission_worker=AsyncAdmissionWorker(config,store,writer,worker,write_enabled,memory_mode)
        active_answer=None
        active_retrieval=RetrievalResult('',snapshot_id=store.snapshot_id)
        active_answer_retrieval=active_retrieval
        latest_semantic_order=None
        newly_received_goal=None
        def consume_async_results(drain_only=False):
            nonlocal active_answer,active_answer_retrieval,latest_semantic_order,newly_received_goal
            if async_fast is None:
                return
            for completed in async_fast.poll():
                context=source_contexts.pop(completed.task.request_version,None)
                event=completed.event()
                event.update(phase='drain_only' if drain_only else 'planning_cycle',
                             runtime_stopped=bool(drain_only))
                if completed.status=='pending_replaced':
                    summary['async_pending_replaced']+=1
                    event['current_control_action']='待处理帧替换，未调用模型且不验收入库'
                    writer.append('model_outputs',event)
                    continue
                summary['fast_calls']+=1
                if completed.status=='invalid_answer':summary['invalid_answers']+=1
                if completed.status in ('communication_error','failed'):summary['communication_failures']+=1
                newer=latest_semantic_order is None or completed.source_order>latest_semantic_order
                event['accepted_for_next_planning']=bool(not drain_only and newer and completed.status=='ok')
                if newer and not drain_only:
                    latest_semantic_order=completed.source_order
                    if completed.status=='ok':
                        active_answer=completed.answer
                        newly_received_goal=completed.answer.goal_id
                        active_answer_retrieval=completed.task.retrieval
                    else:
                        active_answer=None
                        planner.clear_semantic_guidance()
                elif not newer:
                    summary['async_stale_results']+=1
                    event['current_control_action']='过期结果不覆盖较新语义状态'
                if drain_only:
                    event['current_control_action']='本轮世界已停止，仅做原帧验收，不再进入当前控制'
                writer.append('model_outputs',event)
                if completed.raw is not None and completed.status in ('ok','invalid_answer'):
                    if context is None:
                        writer.append('async_admission',dict(frame_id=completed.task.frame_id,
                            time=completed.task.time,status='原帧预测上下文缺失，拒收且不伪造验收'))
                    else:
                        admission_worker.submit(AsyncAdmissionTask(completed,context[0],context[1]))
        first_s=None
        first_time=None
        previous_scene_time=None
        previous_control=None
        previous_cycle_wall=None
        next_source_time=None
        duration=float(config.get('duration',config['clock']['episode_seconds']))
        step=0
        def record_bridge_observation(result,phase,frame_id):
            bridge_timing=result.get('bridge_timing') or {}
            runtime=result.get('runtime') or {}
            if bridge_timing or runtime:
                control,evidence=_actual_control_evidence(result)
                writer.append('bridge_timing',dict(frame_id=frame_id,time=result['time'],phase=phase,
                    bridge_timing=bridge_timing,runtime=runtime,
                    applied_control=control,actual_control=evidence))
                summary['bridge_timing']=copy.deepcopy(bridge_timing)
                summary['carla_runtime']=copy.deepcopy(runtime)
        while True:
            cycle_started=time.perf_counter()
            if previous_cycle_wall is not None:
                timing_samples['wall_cycle_interval'].append(cycle_started-previous_cycle_wall)
            previous_cycle_wall=cycle_started
            timing=dict(representations_s=0.,model_s=0.,reference_s=0.,quality_s=0.,retrieval_s=0.,
                        goal_overlay_s=0.,physics_step_s=0.,video_display_s=0.)
            scene=adapter.begin_cycle() if hasattr(adapter,'begin_cycle') else None
            if scene is None:
                scene=adapter.snapshot()
            timing['snapshot_s']=time.perf_counter()-cycle_started
            timing_samples['snapshot'].append(timing['snapshot_s'])
            adapter_timing=scene.diagnostics.get('adapter_timing',{})
            timing['observation_wait_s']=float(adapter_timing.get('observation_wait_s',0.))
            timing['snapshot_build_s']=float(adapter_timing.get('snapshot_build_s',timing['snapshot_s']))
            timing_samples['observation_wait'].append(timing['observation_wait_s'])
            timing_samples['snapshot_build'].append(timing['snapshot_build_s'])
            # 同一冻结帧绑定全部感知预测候选，八向车道范围和优化目标分别留证。
            model_scene, perception_scope = perception_scene(scene, config)
            scene.diagnostics['object_scope'] = perception_scope['lane_scope']
            scene.diagnostics['perception_scope'] = perception_scope
            # 标签只影响模型阅读图；不删减对象或改变DINO使用的无字底图。
            scene.diagnostics['bev_label_options']=copy.deepcopy(config.get('bev',{}).get('labels',{}))
            previous_control=_bind_previous_control(scene,previous_control)
            if first_time is None:
                first_time=float(scene.time)
                next_source_time=first_time
            cycle_result=scene.diagnostics.get('cycle_result')
            cycle_terminal=bool(cycle_result is not None and cycle_result.get('terminated'))
            if not math.isfinite(float(scene.time)) or (previous_scene_time is not None and
                    (scene.time<previous_scene_time or (scene.time==previous_scene_time and not cycle_terminal))):
                raise RuntimeError('仿真快照时间未严格推进；不能按循环次数伪造仿真时钟')
            if previous_scene_time is not None and scene.time>previous_scene_time:
                elapsed=float(scene.time-previous_scene_time)
                timing_samples['simulation_cycle'].append(elapsed)
                summary['planning_periods_skipped']+=max(0,int(math.floor(elapsed/planning_period+1e-7))-1)
            previous_scene_time=float(scene.time)
            # 异步执行器在两次规划之间继续推进；终态来自本次真实世界观测，
            # 不能等到提交下一条规划后才发现上一条轨迹已经碰撞或到达。
            if cycle_result is not None:
                record_bridge_observation(cycle_result,'begin_cycle',scene.frame_id)
            if cycle_result is not None and cycle_result.get('terminated'):
                summary.update(simulated_seconds=cycle_result['time'],collision=cycle_result['collision'],
                    arrival=cycle_result['arrival'],termination_reason=cycle_result['reason'],
                    progress_m=(cycle_result['progress']-first_s) if first_s is not None else 0.)
                if cycle_result.get('collision'):
                    writer.save('accident_review.json',dict(status='待人工复查，不自动停用经验',
                        actual=cycle_result,associated=used))
                # 异步终帧在begin_cycle才出现；保存/显示该真实终帧后再暂停排空。
                display_started=time.perf_counter()
                if video_recorder is not None:
                    video_recorder._capture_frame()
                elif live:
                    adapter.render()
                display_seconds=time.perf_counter()-display_started
                if video_recorder is not None or live:
                    timing_samples['video_display'].append(display_seconds)
                writer.append('terminal_observation',dict(frame_id=scene.frame_id,time=scene.time,
                    actual=cycle_result,video_display_s=display_seconds))
                break
            if scene.time-first_time>=duration-1e-8:
                summary.update(simulated_seconds=scene.time,termination_reason='timeout')
                break
            # 按实际规划帧推进投影；完整实体归格仅由检索源帧消费。
            if grids is not None:
                grids.update(scene,build=False)
            if first_s is None:
                first_s=scene.diagnostics.get('navigation_progress_m',scene.diagnostics['route_s'])
                writer.save('map.json',dict(lanes=scene.lanes,route=scene.route,route_lane_ids=scene.route_lane_ids,drivable=scene.drivable,
                    bev_drivable=scene.assets.get('bev_drivable'),physical_lane_centers=scene.assets.get('physical_lane_centers'),
                    ))
            scene.assets['global_map_json']=str((writer.path/'map.json').resolve())
            scene.assets['configuration_json']=str((writer.path/'configuration.json').resolve())
            source_due=scene.time>=next_source_time-1e-7
            previous_retrieval=active_answer_retrieval
            if source_due:
                if is_pdm:
                    pdm_runtime.new_window()
                missed=max(0,int(math.floor((scene.time-next_source_time)/source_period+1e-7)))
                summary['source_periods_skipped']+=missed
                next_source_time+=(missed+1)*source_period
            stage_started=time.perf_counter()
            if is_pdm:
                # 沿用刚筛选的全部感知对象，保留当前帧稍后绑定的实际控制证据。
                model_scene.diagnostics.update(scene.diagnostics)
            planning_input,predictions=prepare_planning_context(model_scene if is_pdm else scene,config,predictor=predictor)
            timing['prediction_s']=time.perf_counter()-stage_started
            timing['prediction_preparation_s']=getattr(predictor,'preparation_seconds',0.)
            writer.append('predictions',predictions)
            source_frame=representations_enabled and source_due
            raw,answer_errors=None,[]
            reps=None
            pending_task=None
            capture_dir=writer.path/'captures'/f'{step:06d}'
            active_retrieval=RetrievalResult(scene.frame_id,time=scene.time,snapshot_id=store.snapshot_id)
            def capture_current():
                planner.annotate(planning_input,predictions)
                scene.diagnostics.update({k:planning_input.diagnostics[k] for k in
                    ('maneuver_state','current_strategy','derived_stop_s')})
                if is_pdm:
                    scene.diagnostics['executed_maneuver']=planning_input.diagnostics['executed_maneuver']
                scene.diagnostics['goal_reference']=build_goal_reference(
                    planning_input,config,request_version=step+1)
                planning_input.diagnostics['goal_reference']=scene.diagnostics['goal_reference']
                stage_started=time.perf_counter()
                if hasattr(adapter,'capture_model_camera'):
                    adapter.capture_model_camera(scene,capture_dir)
                result=build_representations(scene,capture_dir,extractor,grid_builder=grids)
                timing['representations_s']=time.perf_counter()-stage_started
                timing_samples['representations'].append(timing['representations_s'])
                scene.assets['scene_json']=writer.save(f'captures/{step:06d}/scene.json',capture_payload(scene))
                planning_input.assets.update(scene.assets)
                return result
            if source_frame:
                reps=capture_current()
                if not asynchronous:
                    active_answer=None
                if fast.enabled:
                    prompt=build_prompt(scene,reps,config=config)
                    images=model_image_paths(scene,reps)
                    writer.append('model_inputs',dict(frame_id=scene.frame_id,time=scene.time,prompt=prompt,images=images,
                        object_input_count=perception_scope['selected_count'],
                        object_input_ids=perception_scope['selected_ids'],
                        object_scope_version=perception_scope['version'],
                        lane_scope_ids=perception_scope['lane_scope_ids'],
                        bev_dynamic_ids=perception_scope['bev_dynamic_ids'],
                        outside_lane_ids=perception_scope['outside_lane_ids'],
                        answer_protocol_version=ANSWER_PROTOCOL_VERSION,model_output_protocol=protocol,
                        goal_reference_id=scene.diagnostics['goal_reference']['reference_id']))
                    summary['fast_requests']+=1
                    if asynchronous:
                        pending_task=AsyncInferenceTask(scene,reps,prompt,images,active_retrieval,
                            request_version=step+1,reference=scene.diagnostics['goal_reference'])
                    else:
                        summary['fast_calls']+=1
                    if not asynchronous:
                        call_start=time.monotonic()
                        try:
                            raw=fast.call(prompt,images)
                            try:
                                active_answer=parse_answer(raw,scene,max_characters=config['models']['answer_max_characters'],
                                    reference=scene.diagnostics['goal_reference'],config=config)
                                active_answer_retrieval=active_retrieval
                            except ValueError as exc:
                                planner.clear_semantic_guidance()
                                answer_errors.append(str(exc))
                                summary['invalid_answers']+=1
                                logger.warning('仿真 %.1fs，回答无效，使用基础规划。%s',scene.time,str(exc))
                            writer.append('model_outputs',dict(frame_id=scene.frame_id,time=scene.time,raw=raw,answer=active_answer,errors=answer_errors,wall_seconds=time.monotonic()-call_start))
                        except CommunicationFailure as exc:
                            planner.clear_semantic_guidance()
                            answer_errors.append(str(exc))
                            summary['communication_failures']+=1
                            writer.append('model_outputs',dict(frame_id=scene.frame_id,time=scene.time,error=str(exc),wall_seconds=time.monotonic()-call_start))
                        timing['model_s']=time.monotonic()-call_start
            if asynchronous:
                consume_async_results()
            if pending_task is not None:
                source_contexts[pending_task.request_version]=(copy.deepcopy(predictions),planner.export_reference_state())
                if not async_fast.submit(pending_task):
                    source_contexts.pop(pending_task.request_version,None)
                    summary['async_submission_rejected']+=1
                    writer.append('async_fast_admission',dict(frame_id=scene.frame_id,time=scene.time,status='后台快模型未接纳请求'))
            stage_started=time.perf_counter()
            before=planner.export_reference_state()
            requested=active_answer
            plan=planner.solve(planning_input,predictions,requested)
            active_answer=planner.intent
            if active_answer is not None and active_answer is not requested:
                active_answer_retrieval=previous_retrieval
            # 固定常规阶段的计时与诊断，反思即使获选也不能覆盖本次求解信息。
            timing['planning_s']=time.perf_counter()-stage_started
            timing['mpc_s']=planner.stage.elapsed['refinement_s'] if is_pdm else timing['planning_s']
            timing['mpc_triggered']=plan.diagnostics['pdm']['mpc_triggered'] if is_pdm else True
            timing['mpc_cold_start']=bool(plan.diagnostics.get('cold_start',False))
            timing['planning_cold_start']=step==0 if is_pdm else timing['mpc_cold_start']
            timing_samples['planning_cold' if timing['planning_cold_start'] else 'planning_warm'].append(timing['planning_s'])
            planning_overruns+=int(timing['planning_s']>planning_period)
            if timing['mpc_triggered']:
                timing_samples['mpc_cold' if timing['mpc_cold_start'] else 'mpc_warm'].append(timing['mpc_s'])
                mpc_overruns+=int(timing['mpc_s']>planning_period)
                optimizer_budget_overruns+=int(plan.diagnostics.get('deadline_missed',False))
            if quality_enabled and not asynchronous:
                event={}
                regular_answer=active_answer
                stages=None
                if is_pdm:
                    stages=[planner.stage]
                    quality=planner.stage.quality
                    ctx=planner.base.context
                    reference=dict(source=ctx.reference_source,progress_m=ctx.reference_m,
                        candidate_id=None if ctx.reference_index is None else
                        planner.base.plans[ctx.reference_index].diagnostics['candidate_id'])
                    timing['reference_s']=0.
                    timing['quality_s']=sum(v for k,v in planner.stage.elapsed.items()
                                            if k.endswith(('scoring_s','rescore_s')))
                else:
                    stage_started=time.perf_counter()
                    reference=reference_planner.solve(planning_input,predictions,None)
                    timing['reference_s']=time.perf_counter()-stage_started
                    timing_samples['reference'].append(timing['reference_s'])
                    stage_started=time.perf_counter()
                    quality=evaluate(planning_input,plan,reference,predictions,config)
                    timing['quality_s']=time.perf_counter()-stage_started
                timing_samples['quality'].append(timing['quality_s'])
                threshold=config['quality']['minimum_score']
                triggers=reflection_reasons(quality,threshold=threshold)
                if not quality.valid:
                    triggers=list(quality.reasons)
                decision=dict(q0=quality.score,q1=None,reasons=triggers,triggered=False,
                              retrieved=False,adopted=False,reason='有效候选未低于阈值或候选不可评分')
                low=eligible_for_reflection(plan,quality,threshold)
                decision.update(low=low,suppressed=False)
                if low and reflection.enabled and is_pdm and pdm_runtime.repeated(plan,quality,triggers,scene):
                    decision.update(suppressed=True,reason='本决策窗口已反思同一低分事件')
                elif low and reflection.enabled:
                    decision.update(triggered=True)
                    if reps is None:
                        # 非常规模型帧也使用本帧图像、预测和求解前动作上下文。
                        first_state=planner.export_reference_state()
                        try:
                            planner.restore_reference_state(before)
                            reps=capture_current()
                        finally:
                            planner.restore_reference_state(first_state)
                    if retrieve_enabled:
                        stage_started=time.perf_counter()
                        try:
                            active_retrieval=retrieve(reps,records,snapshot_id=store.snapshot_id,config=config)
                        except (ValueError,RuntimeError,OSError,ArithmeticError,TypeError,KeyError) as error:
                            if not is_pdm:
                                raise
                            event=dict(frame_id=scene.frame_id,time=scene.time,q0=quality.score,q1=None,
                                       adopted=False,reason='检索失败，保留常规结果',
                                       error=f'{type(error).__name__}: {error}')
                            active_retrieval.diagnostics['error']=event['error']
                            writer.append('reflection',event)
                        timing['retrieval_s']=time.perf_counter()-stage_started
                        timing_samples['retrieval'].append(timing['retrieval_s'])
                        summary['retrieval_hits']+=len(active_retrieval.records)
                        decision.update(retrieved=not event,sources=active_retrieval.scores)
                        writer.append('retrieval',dict(frame_id=scene.frame_id,time=scene.time,
                            snapshot_id=store.snapshot_id,scores=active_retrieval.scores,
                            records=[{'id':r['id'],'revision':r.get('revision',1)} for r in active_retrieval.records],
                            enabled=True,diagnostics=active_retrieval.diagnostics,wall_seconds=timing['retrieval_s']))
                    original=active_answer.raw if active_answer else (raw or '本帧无语义，基础规划')
                    task=ReflectionTask(planning_input,reps,predictions,active_answer,original,
                        triggers+answer_errors,plan,reference,quality,active_retrieval)
                    stage_started=time.perf_counter()
                    if not event:
                        plan,quality,active_answer,event=revise_once(planner,before,task,reflection,config,writer,stages=stages)
                    timing['reflection_s']=time.perf_counter()-stage_started
                    summary['reflection']['completed']+=1
                    status='accepted' if event['adopted'] else ('failed' if 'error' in event else 'rejected')
                    summary['reflection'][status]+=1
                    decision.update({key:event[key] for key in ('q1','reason','adopted')})
                    if event['adopted']:
                        active_answer_retrieval=active_retrieval
                elif not reflection.enabled:
                    decision['reason']='反思关闭'
                plan.diagnostics['reflection']=decision
                plan.diagnostics['model_errors']=answer_errors
                plan.diagnostics['raw_model_output']=active_answer.raw if active_answer else raw
                summary['quality_total']+=1
                summary['quality_valid']+=int(quality.valid)
                summary['quality_predicted_conflicts']+=int(quality.precollision or quality.collision)
                writer.append('quality',dict(frame_id=scene.frame_id,time=scene.time,quality=quality,
                              reference_plan=reference,reflection=decision))
            if newly_received_goal is not None:
                summary['async_goal_passed_on_arrival']+=int(any(
                    event.get('goal_id')==newly_received_goal and event.get('status')=='passed'
                    for event in plan.diagnostics.get('goal_events',[])))
                newly_received_goal=None
            summary['initialization_candidate_steps']+=int(plan.diagnostics.get('candidate_source')=='mpc_initialization')
            if is_pdm:
                pdm_runtime.record(writer,scene,stages,plan,regular_answer,decision,event,active_retrieval,
                                   timing,timing_samples,raw,answer_errors)
            timing_samples['prediction'].append(timing['prediction_s'])
            stage_started=time.perf_counter()
            adapter.set_planned_trajectory(plan.states if plan.valid else None)
            if is_pdm and (live or video) and hasattr(adapter,'set_plan_layers'):
                adapter.set_plan_layers(stages,plan,scene,active_answer)
            timing['world_plan_s']=time.perf_counter()-stage_started
            timing_samples['world_plan'].append(timing['world_plan_s'])
            goal_overlay_path=None
            if reps is not None and async_fast is None:
                stage_started=time.perf_counter()
                try:
                    overlay_path=capture_dir/'goal_overlay.png'
                    render_goal_overlay(scene,plan).save(overlay_path)
                except (OSError,ValueError) as exc:
                    # 绘制或文件错误只记录诊断，不取消有效规划。
                    logger.warning('仿真 %.1fs：目标诊断图生成失败：%s',scene.time,str(exc))
                    writer.append('rendering',dict(frame_id=scene.frame_id,time=scene.time,
                        status='目标诊断图生成失败，规划照常执行',error=f'{type(exc).__name__}: {exc}'))
                else:
                    goal_overlay_path=overlay_path
                    scene.assets['goal_overlay_png']=str(goal_overlay_path.resolve())
                timing['goal_overlay_s']=time.perf_counter()-stage_started
                timing_samples['goal_overlay'].append(timing['goal_overlay_s'])
            writer.append('plans',dict(frame_id=scene.frame_id,time=scene.time,answer_source=active_answer.frame_id if active_answer else None,
                plan=plan,goal_overlay_path=str(goal_overlay_path.resolve()) if goal_overlay_path is not None else None))
            if 'goal_state' in plan.diagnostics or 'goal_events' in plan.diagnostics:
                writer.append('goals',dict(frame_id=scene.frame_id,time=scene.time,
                    answer_protocol_version=ANSWER_PROTOCOL_VERSION,model_output_protocol=protocol,
                    goal_state=plan.diagnostics.get('goal_state'),goal_events=plan.diagnostics.get('goal_events',[])))
            if reps is not None and not asynchronous:
                # 保存实际使用的预测和参照，不能仅凭低频历史重新估计 EKF 后冒充原帧回放。
                scene.assets['planning_evidence_json']=writer.save(f'captures/{step:06d}/planning_evidence.json',
                    dict(frame_id=scene.frame_id,time=scene.time,version=scene.version,
                         predictions=predictions,plan=plan,reference=reference,quality=quality,
                         selected_answer=active_answer,raw_fast_answer=raw,retrieval=active_retrieval.scores,
                         answer_protocol_version=ANSWER_PROTOCOL_VERSION,model_output_protocol=protocol,goal_reference=scene.diagnostics['goal_reference']))
                if write_enabled and memory_mode=='collect' and admissible(active_answer,plan,quality,config['quality']['minimum_score']):
                    try:
                        record=make_record(scene,reps,active_answer,quality,scene.assets['scene_json'],plan=plan)
                        store.write(record,reps)
                        if active_answer.source=='reflection':
                            summary['reflection']['written']+=1
                        else:
                            summary['written_fast']+=1
                        writer.append('memory_admission',dict(frame_id=scene.frame_id,status='经验写入完成',record_id=record.id))
                    except (ValueError,OSError) as exc:
                        writer.append('memory_admission',dict(frame_id=scene.frame_id,status='拒收',reason=str(exc)))
            timing['decision_pipeline_s']=time.perf_counter()-cycle_started
            timing_samples['decision_pipeline'].append(timing['decision_pipeline_s'])
            def record_cycle_timing(executed):
                # 终点在本条timing记录写入前，避免把写入自身递归计入；其他本周期落盘均包含。
                timing['control_cycle_s']=time.perf_counter()-cycle_started
                timing_samples['control_cycle'].append(timing['control_cycle_s'])
                writer.append('timing',dict(frame_id=scene.frame_id,time=scene.time,**timing,
                    planner_backend=planner_backend,
                    execution_mode=execution_mode,runtime_mode=runtime_mode,source_frame=bool(source_frame),executed=executed,
                    planning_period_s=planning_period,control_period_s=float(config.get('mpc',{}).get('step_s',.1)),
                    planned_execution_controls=execution_count,source_period_s=source_period,
                    simulation_cycle_s=timing_samples['simulation_cycle'][-1] if timing_samples['simulation_cycle'] else None,
                    wall_cycle_interval_s=timing_samples['wall_cycle_interval'][-1] if timing_samples['wall_cycle_interval'] else None,
                    definition='planning_s为常规规划总耗时，mpc_s为其中的MPC求解耗时，跳过计零。反思阶段另计。'
                               'snapshot_s包含观测等待与状态构建，observation_wait_s为刻意等待下一真实源帧，snapshot_build_s为实际状态构建。decision_pipeline_s不含物理步进和显示录像。control_cycle_s包含这些阶段及此前落盘，不含本条timing写入、轮次初始化与收尾'))
            if not plan.valid:
                summary['planning_failures']+=1
                summary['termination_reason']='planning_failure'
                last_constraints=plan.diagnostics.get('last_optimizer_constraints') or {}
                logger.error('仿真 %.1fs：规划器未生成有效控制序列，状态=%s，超预算=%s，末候选约束余量=%s',
                    scene.time,plan.diagnostics.get('solver_status'),plan.diagnostics.get('deadline_missed'),
                    last_constraints.get('minimum_by_group'))
                writer.save('failure_scene.json',scene)
                record_cycle_timing(False)
                break
            used.append(dict(time=scene.time,frame_id=scene.frame_id,answer_source=active_answer.frame_id if active_answer else None,
                             retrieved=[r['id'] for r in active_answer_retrieval.records] if active_answer is not None else []))
            # 直接执行本帧最终选中的控制序列。
            stage_started=time.perf_counter()
            result=adapter.step_plan(plan) if hasattr(adapter,'step_plan') else adapter.step(plan.controls[0])
            timing['physics_step_s']=time.perf_counter()-stage_started
            timing_samples['physics_step'].append(timing['physics_step_s'])
            record_bridge_observation(result,'step_plan',scene.frame_id)
            used=[u for u in used if result['time']-u['time']<=config.get('memory',{}).get('post_accident_association_s',3)+1e-8]
            summary.update(simulated_seconds=result['time'],steps=step+1,collision=result['collision'],arrival=result['arrival'],
                           progress_m=result['progress']-first_s,termination_reason=result['reason'])
            summary['offroad_steps']+=int(result['offroad'])
            applied_control,actual_control=_actual_control_evidence(result)
            if config.get('platform','highway')!='carla' and not hasattr(adapter,'step_plan'):
                # highway旧同步接口明确执行当前唯一控制，其返回值不附桥证据。
                applied_control=plan.controls[0]
                actual_control={'control':applied_control,'source':'synchronous_step_argument'}
            if applied_control is not None:
                previous_control=np.asarray(applied_control,float).tolist()
            writer.append('frames',dict(frame_id=scene.frame_id,time=scene.time,ego=scene.ego,actors=scene.actors,
                planner_backend=planner_backend,final_source=plan.diagnostics.get('final_source',planner_backend),
                final_score=plan.diagnostics.get('final_score'),candidate_id=plan.diagnostics.get('candidate_id'),
                planned_first_control=plan.controls[0],applied_control=applied_control,actual_control=actual_control,
                applied_control_semantics='最后一次真实执行控制；完整前缀非恒定控制，无执行证据时为空',
                planned_control_prefix=plan.controls[:execution_count],actual=result,
                answer_source=active_answer.frame_id if active_answer else None))
            stage_started=time.perf_counter()
            if video_recorder is not None:
                video_recorder._capture_frame()
            elif live:
                adapter.render()
            timing['video_display_s']=time.perf_counter()-stage_started
            if video_recorder is not None or live:
                timing_samples['video_display'].append(timing['video_display_s'])
            if pure_base and source_due:
                logger.info('仿真 %.1fs，纯基础规划，控制来源=%s，求解终止=%s，规划=%.1fms，预测=%.1fms，场景构建=%.1fms，等待观测=%.1fms，步进=%.1fms，显示录像=%.1fms',
                    scene.time,plan.diagnostics.get('candidate_source'),plan.diagnostics.get('optimizer_termination'),
                    timing['planning_s']*1000,timing['prediction_s']*1000,
                    timing['snapshot_build_s']*1000,timing['observation_wait_s']*1000,
                    timing['physics_step_s']*1000,timing['video_display_s']*1000)
            if result['collision']:
                writer.save('accident_review.json',dict(status='待人工复查，不自动停用经验',actual=result,associated=used))
            record_cycle_timing(True)
            step+=1
            if result['terminated']:
                break
    except Exception as exc:
        summary.update(termination_reason='runtime_error',error=f'{type(exc).__name__}: {exc}')
        logger.exception('本轮运行失败，保留现场')
    finally:
        cleanup_errors=[]
        def close_resource(name,callback):
            try:
                callback()
            except Exception as exc:
                cleanup_errors.append({'resource':name,'error':type(exc).__name__})
                logger.error('收尾失败：%s（%s）；继续释放其他资源',name,type(exc).__name__)
        if adapter is not None and hasattr(adapter,'pause_runtime'):
            close_resource('停止本轮世界推进',adapter.pause_runtime)
        if async_fast is not None:
            close_resource('后台快模型',async_fast.close)
            close_resource('后台快模型最终结果接纳',lambda:consume_async_results(drain_only=True))
            summary['async_fast']=async_fast.counts
        if admission_worker is not None:
            close_resource('异步原帧验收',admission_worker.close)
            summary['async_admission']=admission_worker.counts
            for key in ('quality_total','quality_valid','quality_predicted_conflicts','written_fast'):
                summary[key]+=admission_worker.counts[key]
            for key,values in admission_worker.timings.items():
                timing_samples['async_source_'+key]=values
        if worker is not None:
            close_resource('反思队列',worker.close)
            summary['reflection']=worker.counts
        if video_recorder is not None:
            close_resource('录像',video_recorder.close)
            close_resource('录像统计',lambda: summary.update(video=video_recorder.metadata()))
        if adapter is not None:
            close_resource('仿真适配器',adapter.close)
        if cleanup_errors:
            summary['cleanup_errors']=cleanup_errors
            summary['termination_reason_before_cleanup']=summary['termination_reason']
            summary['termination_reason']='runtime_error'
        summary['wall_seconds']=time.monotonic()-start_wall
        if is_pdm:
            summary['pdm']=pdm_runtime.summary()
        summary['timing']={name:_timing_summary(values) for name,values in timing_samples.items()}
        summary['timing']['planner_backend']=planner_backend
        summary['timing']['legacy_mpc_keys_note']=('planning_* 包含完整常规规划。mpc_* 仅统计常规阶段实际调用的MPC，'
                                                   '跳过时不计入冷暖样本。反思阶段单独统计。')
        summary['timing']['planning_deadline_misses']=planning_overruns
        summary['timing']['planning_deadline_s']=planning_period
        summary['timing']['mpc_deadline_misses']=mpc_overruns
        summary['timing']['mpc_deadline_s']=planning_period
        summary['timing']['mpc_optimizer_budget_misses']=optimizer_budget_overruns
        summary['timing']['control_cycle_deadline_s']=planning_period
        summary['timing']['control_cycle_deadline_misses']=sum(value>planning_period for value in timing_samples['control_cycle'])
        summary['timing']['control_cycle_deadline_miss_fraction']=(
            sum(value>planning_period for value in timing_samples['control_cycle'])/len(timing_samples['control_cycle'])
            if timing_samples['control_cycle'] else None)
        summary['timing']['legacy_100ms_note']='以下100ms统计仅供旧实验对比，当前重规划截止时间见control_cycle_deadline_s'
        summary['timing']['control_cycle_over_100ms']=sum(value>.1 for value in timing_samples['control_cycle'])
        summary['timing']['control_cycle_over_100ms_fraction']=(
            sum(value>.1 for value in timing_samples['control_cycle'])/len(timing_samples['control_cycle'])
            if timing_samples['control_cycle'] else None)
        try:
            writer.save('summary.json',summary)
        finally:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()
    logger.info('本轮结束：%s',json.dumps(summary,ensure_ascii=False))
    return summary
