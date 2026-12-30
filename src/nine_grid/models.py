"""两个独立视觉模型的协议、显式重试与校验。"""
from __future__ import annotations
import base64
import hashlib
import json
import logging
import math
import os
import re
import time
from pathlib import Path
import numpy as np
import yaml
from shapely.geometry import LineString,box
from .contracts import ModelAnswer, plain
from .decision_protocol import normalize_model_output
from .object_scope import ROLES, scope_scene
from .perception_scope import perception_scene

logger=logging.getLogger(__name__)

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[2]/'config/prompts.yaml'
IMAGE_CAPTION_PROTOCOL = 'per-image-observed-view-caption-1.0'
LANE_OBSERVATION_PROTOCOL = 'observed-native-and-public-chain-1.0'
_VIEW_CAPTIONS = {
    'front_rgb':'正前方相机，视线朝向自车前方',
    'front_left_rgb':'左前方相机，视线朝向自车左前方',
    'front_right_rgb':'右前方相机，视线朝向自车右前方',
    'back_rgb':'正后方相机，视线朝向自车后方',
    'back_left_rgb':'左后方相机，视线朝向自车左后方',
    'back_right_rgb':'右后方相机，视线朝向自车右后方',
    'bev':'BEV俯视图，自车朝上；图像上方为自车前方、左侧为自车左侧，刻度为米',
    'highway_env_topdown':'highway-env原生俯视图，世界x向右、y向下，自车不固定朝上',
    'multi_camera_mosaic':'六相机拼图：上排左前、正前、右前；下排左后、正后、右后'}
_VIEW_ALIASES = {**{view:view for view in _VIEW_CAPTIONS},
    'front':'front_rgb','front_left':'front_left_rgb','front_right':'front_right_rgb',
    'back':'back_rgb','back_left':'back_left_rgb','back_right':'back_right_rgb'}


def image_caption_bindings(image_paths,image_views=None):
    """Bind each caption to its following image; unknown names never imply front."""
    paths=list(image_paths)
    if image_views is not None and (not isinstance(image_views,(list,tuple)) or len(image_views)!=len(paths)):
        raise ValueError('逐图视角元数据必须与图像数量一一对应')
    result=[]
    for index,path in enumerate(paths,1):
        stem=Path(path).stem.lower()
        declared=image_views[index-1] if image_views is not None else None
        if declared is not None and (not isinstance(declared,str) or not declared.strip()):
            raise ValueError('逐图声明视角必须是非空字符串')
        key=declared.lower() if declared is not None else stem
        view=_VIEW_ALIASES.get(key)
        source='explicit_view_metadata' if declared is not None else 'controlled_basename'
        if view is None and declared is None and re.fullmatch(r'[0-9a-f]{20}_bev',stem):
            view='bev'
        if view is None:
            view='unknown'
            source='unrecognized_view_metadata' if declared is not None else 'unrecognized_basename'
            caption=f'图像{index}：未知视角，未提供可靠的拍摄方向标识。'
        else:
            caption=f'图像{index}：{_VIEW_CAPTIONS[view]}（{view}）。'
        result.append(dict(index=index,path=str(path),view=view,caption=caption,binding_source=source,
                           caption_protocol=IMAGE_CAPTION_PROTOCOL))
    return result


class _PromptLoader(yaml.SafeLoader):
    """提示词重复字段直接报错，避免修改了被后一个同名字段覆盖的内容。"""


def _unique_prompt_mapping(loader,node):
    mapping={}
    for key_node,value_node in node.value:
        key=loader.construct_object(key_node)
        if not isinstance(key,str) or key in mapping:
            raise ValueError('提示词YAML字段必须为不重复的字符串')
        mapping[key]=loader.construct_object(value_node)
    return mapping


_PromptLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_unique_prompt_mapping)


def load_system_prompts(path=DEFAULT_PROMPTS_PATH):
    """从UTF-8 YAML加载两份独立系统提示词，保留原文及换行，不做格式插值。"""
    path=Path(path).resolve()
    try:
        data=yaml.load(path.read_text(encoding='utf-8-sig'),Loader=_PromptLoader)
    except (OSError,UnicodeError,yaml.YAMLError) as exc:
        raise ValueError(f'无法读取提示词YAML：{path}（{type(exc).__name__}）') from None
    if not isinstance(data,dict) or set(data)!={'fast','reflection'}:
        raise ValueError('提示词YAML必须且仅包含 fast、reflection')
    for role in ('fast','reflection'):
        entry=data[role]
        if not isinstance(entry,dict) or set(entry)!={'system'}:
            raise ValueError(f'提示词 {role} 必须且仅包含 system')
        if not isinstance(entry['system'],str) or not entry['system'].strip():
            raise ValueError(f'提示词 {role}.system 必须为非空文本')
    return {role:data[role]['system'] for role in ('fast','reflection')}


class CommunicationFailure(RuntimeError):
    pass


class VisionClient:
    def __init__(self,role,settings,transport=None,sleeper=time.sleep,clock=time.monotonic):
        if role not in ('fast','reflection'):
            raise ValueError('模型角色必须为 fast 或 reflection')
        self.role=role
        self.settings=dict(settings)
        self.backend=settings.get('backend','off')
        self.sleeper=sleeper
        self.clock=clock
        self.client=None
        self.attempts=0
        self.system_prompt=None
        self.last_response_text=None
        self.last_call_diagnostics=[]
        self.last_image_bindings=[]
        self.settings['image_caption_protocol']=IMAGE_CAPTION_PROTOCOL
        if self.backend not in ('off','api','server'):
            raise ValueError('模型 backend 必须为 off、api 或 server')
        if self.backend=='off':
            return
        self.decoding = {}
        if 'temperature' in settings:
            temperature = settings['temperature']
            if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
                raise ValueError('模型temperature必须在[0,2]内')
            self.decoding['temperature'] = temperature
        if 'response_format' in settings:
            self.decoding['response_format'] = settings['response_format']
        self.max_attempts=settings.get('max_attempts',6)
        if type(self.max_attempts) is not int or not 1<=self.max_attempts<=6:
            raise ValueError('模型max_attempts必须是1至6的整数')
        timeout=settings.get('timeout_s',120 if role=='fast' else 300)
        budget=settings.get('wall_budget_s')
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout<=0:
            raise ValueError('模型timeout_s必须为有限正秒数')
        if budget is not None and (type(budget) not in (int,float) or not math.isfinite(budget) or budget<=0):
            raise ValueError('模型wall_budget_s必须为空或有限正秒数')
        self.timeout_s=float(timeout)
        self.wall_budget_s=None if budget is None else float(budget)
        self.settings.update(max_attempts=self.max_attempts,timeout_s=self.timeout_s,wall_budget_s=self.wall_budget_s)
        system=settings.get('system_prompt')
        if system is None:
            system=load_system_prompts()[role]
            self.settings['prompts_config']=str(DEFAULT_PROMPTS_PATH)
        if not isinstance(system,str) or not system.strip():
            raise ValueError(f'{role} 系统提示词必须为非空文本')
        self.system_prompt=system
        self.settings['system_prompt']=system
        self.settings['system_prompt_sha256']=hashlib.sha256(system.encode('utf-8')).hexdigest()
        if not settings.get('model') or not settings.get('base_url'):
            raise ValueError(f'{role} 模型必须配置 model 与 base_url')
        if transport is not None:
            self.client=transport
            return
        key=os.environ.get(settings.get('api_key_env',''), '')
        if self.backend=='api' and not key:
            raise ValueError(f'{role} 模型 API 密钥环境变量未设置')
        from openai import OpenAI
        self.client=OpenAI(api_key=key or 'local-server',base_url=settings['base_url'],
                           timeout=self.timeout_s,max_retries=0)

    @property
    def enabled(self):
        return self.backend!='off'

    def call(self,prompt,image_paths,image_views=None):
        if not self.enabled:
            return None
        image_paths=list(image_paths)
        self.last_response_text=None
        self.last_call_diagnostics=[]
        self.last_image_bindings=[]
        self.last_image_bindings=image_caption_bindings(image_paths,image_views)
        call_started=self.clock()
        deadline=None if self.wall_budget_s is None else call_started+self.wall_budget_s
        content=[{'type':'text','text':prompt}]
        for binding in self.last_image_bindings:
            path=Path(binding['path'])
            raw=base64.b64encode(path.read_bytes()).decode('ascii')
            mime='image/jpeg' if path.suffix.lower() in ('.jpg','.jpeg') else 'image/png'
            content.append({'type':'text','text':binding['caption']})
            content.append({'type':'image_url','image_url':{'url':f'data:{mime};base64,{raw}'}})
        system=self.system_prompt
        logger.info('%s 模型输入\n系统：%s\n场景：%s\n图像：%s',self.role,system,prompt,[str(x) for x in image_paths])
        for attempt in range(self.max_attempts):
            remaining=None if deadline is None else deadline-self.clock()
            if remaining is not None and remaining<=0:
                raise CommunicationFailure(f'{self.role} 调用总时限已到，禁止追加请求')
            self.attempts+=1
            started=self.clock()
            diagnostic={'attempt':attempt+1,'maximum_attempts':self.max_attempts,
                        'timeout_s':self.timeout_s if remaining is None else min(self.timeout_s,remaining),
                        'remaining_wall_budget_s':remaining,
                        'image_caption_protocol':IMAGE_CAPTION_PROTOCOL,
                        'image_bindings':[dict(binding) for binding in self.last_image_bindings]}
            self.last_call_diagnostics.append(diagnostic)
            logger.info('%s 开始调用：尝试%d/%d，单次时限%.2f秒，总预算剩余%s',self.role,
                        attempt+1,self.max_attempts,diagnostic['timeout_s'],remaining)
            try:
                kwargs=dict(model=self.settings['model'],
                    messages=[{'role':'system','content':system},{'role':'user','content':content}],
                    max_tokens=self.settings.get('max_tokens',4096), **self.decoding)
                if deadline is not None:
                    kwargs['timeout']=diagnostic['timeout_s']
                result=self.client.chat.completions.create(**kwargs)
                choice=result.choices[0]
                raw=choice.message.content or ''
                self.last_response_text=raw
                diagnostic.update(finish_reason=choice.finish_reason,output_characters=len(raw))
                if deadline is not None and self.clock()>deadline:
                    raise CommunicationFailure('模型响应超过本次总时限')
                if choice.finish_reason=='length':
                    raise CommunicationFailure('输出被截断')
                diagnostic.update(status='completed',wall_seconds=self.clock()-started)
                logger.info('%s 模型输出（第%d/%d次，%.2f秒）\n%s',self.role,attempt+1,self.max_attempts,self.clock()-started,raw)
                return raw
            except Exception as exc:
                diagnostic.update(status='failed',error_type=type(exc).__name__,wall_seconds=self.clock()-started)
                from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
                retryable=isinstance(exc,(CommunicationFailure,TimeoutError,ConnectionError,APIConnectionError,APITimeoutError,InternalServerError,RateLimitError))
                # 不输出远端异常文本：其中可能含 URL 认证信息或请求头。
                logger.warning('%s 调用失败：%s，尝试 %d/%d',self.role,type(exc).__name__,attempt+1,self.max_attempts)
                if not retryable or attempt==self.max_attempts-1:
                    raise CommunicationFailure(f'{self.role} 调用失败，类型 {type(exc).__name__}，尝试 {attempt+1} 次') from None
                delay=2**attempt
                if deadline is not None and deadline-self.clock()<=delay:
                    raise CommunicationFailure(f'{self.role} 退避后将超过本次总时限，禁止追加请求') from None
                self.sleeper(delay)
        raise AssertionError('不可达分支')


def attention_ids(scene,config=None):
    # 候选是车道范围对象与本帧BEV内动态对象的并集，不限八向代表。
    scoped, _ = perception_scene(scene,config)
    return {a.id for a in scoped.actors}


def _camera_entries(scene):
    """平台只提供与当前冻结帧对齐的图像；不在核心层猜测最近相机帧。"""
    entries=scene.assets.get('camera_images',[])
    if not isinstance(entries,list):
        raise ValueError('camera_images 必须为当前帧图像列表')
    seen=set()
    for item in entries:
        if (not isinstance(item,dict) or not {'view','path','frame_id','time'}.issubset(item)
            or not isinstance(item['view'],str) or not item['view'].strip()
            or item['view'] in seen or not isinstance(item['path'],str) or not item['path'].strip()):
            raise ValueError('相机图像视角、路径或对齐字段缺失/重复')
        stamp=item['time']
        if (item['frame_id']!=scene.frame_id or type(stamp) not in (int,float)
            or not math.isfinite(stamp) or not math.isclose(stamp,scene.time,rel_tol=0.,abs_tol=1e-6)):
            raise ValueError('相机图像不属于当前冻结帧，禁止使用错帧或过期图像')
        seen.add(item['view'])
    return entries


def model_image_paths(scene,reps):
    """快模型与原帧反思共用同一顺序：已命名相机视图在前，当前BEV在后。"""
    if reps.frame_id!=scene.frame_id or reps.time!=scene.time:
        raise ValueError('BEV表示与模型原帧身份或时间不一致')
    paths=[item['path'] for item in _camera_entries(scene)]+[reps.bev_path]
    for path in paths:
        if not isinstance(path,str) or not Path(path).is_file():
            raise ValueError('模型当前帧图像缺失；不能静默丢弃相机或BEV')
    return paths


def _unique_answer_object(pairs):
    """重复JSON键会产生多个目标解释，整份回答拒收，不采用最后一个值。"""
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError('模型回答含重复JSON字段')
        result[key]=value
    return result


def _validation_value(value):
    """Diagnostics retain invalid submitted values without nonfinite JSON."""
    if isinstance(value,float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value,dict):
        return {str(key):_validation_value(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [_validation_value(item) for item in value]
    return value


class ModelOutputValidationError(ValueError):
    """A rejected answer's input-contract evidence, never a driving command."""
    def __init__(self,message,*,phase,field,value=None,limit=None):
        super().__init__(message)
        self.diagnostic=_validation_value(dict(phase=phase,field=field,value=value,limit=limit,reason=message))


def _goal_input_constraints(reference):
    """Expose existing parser limits; this function changes no acceptance rule."""
    if (not isinstance(reference,dict) or not isinstance(reference.get('limits'),dict)
            or not {'points','s_ego_m','d_ego_m'}.issubset(reference)):
        return {'reference_available':False}
    limits=reference['limits']
    points=np.asarray(reference['points'],float)
    coverage=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()-reference['s_ego_m'])
    result={'delta_s_m':{'minimum':limits['minimum_delta_s_m'],'maximum_configured':limits['maximum_delta_s_m'],
                'reference_forward_coverage_m':coverage,'reference_endpoint_exclusive_margin_m':1e-6},
            'maximum_lateral_slope':limits['maximum_lateral_slope'],
            'source_d_ego_m':reference['d_ego_m'],
            'lateral_reachability':'abs(d_m-source_d_ego_m)<=delta_s_m*maximum_lateral_slope',
            'body_admission':'goal center and complete ego body must fit true drivable geometry and a legal navigation-compatible candidate lane',
            'vehicle_constraints':reference.get('vehicle_constraints',{})}
    if reference.get('guidance_admission_policy')=='soft_guidance':
        result['body_admission']='goal center must belong to a legally reachable native lane;goal body and fixed seed geometry are diagnostic;MPC optimizes the actual full-body trajectory'
        result['lateral_reachability']='maximum_lateral_slope is advice for the numerical seed;the MPC may approach a legal soft goal partially under its actual dynamics and full-body constraints'
        result['lateral_slope_admission']='diagnostic_only'
        result['guidance_admission_policy']='soft_guidance'
    return result


def _goal_rejection(message,goal,reference):
    field,value,limit='local_goal',goal,_goal_input_constraints(reference)
    if '纵向距离' in message or '参考线覆盖' in message:
        field,value='local_goal.delta_s_m',goal.get('delta_s_m')
        limit=limit.get('delta_s_m',limit)
    elif '横向位移' in message:
        field,value='local_goal.d_m',goal.get('d_m')
        limit={key:limit[key] for key in ('maximum_lateral_slope','source_d_ego_m','lateral_reachability')}
        limit['submitted_delta_s_m']=goal.get('delta_s_m')
    return ModelOutputValidationError(message,phase='local_goal_validation',field=field,value=value,limit=limit)


def _goal_reference(scene,config=None):
    """一个原帧只建立一份目标参考，提示词、解析和反思共同使用。"""
    reference=scene.diagnostics.get('goal_reference')
    if reference is None:
        from .goals import build_goal_reference
        scoped, _ = scope_scene(scene, config)
        reference=build_goal_reference(scoped,config)
        scene.diagnostics['goal_reference']=reference
    return reference


def parse_answer(raw,scene,source='fast',max_characters=6000,reference=None,config=None):
    if not isinstance(raw,str) or len(raw)>max_characters:
        raise ModelOutputValidationError('回答缺失或超出完整模板长度',phase='answer_envelope',field='answer',
            value=None if not isinstance(raw,str) else len(raw),limit={'maximum_characters':max_characters})
    serialized=raw.strip()
    if serialized.startswith('```'):
        # 仅容忍包住完整JSON的单一外壳，不从杂文或多个代码块中猜测答案。
        wrapped=re.fullmatch(r'```(?:json)?[ \t]*\r?\n((?:(?!```).)*?)\r?\n```',serialized,re.DOTALL|re.IGNORECASE)
        if wrapped is None:
            raise ModelOutputValidationError('回答不是单个有效 JSON',phase='json_parse',field='answer',limit='one JSON object')
        serialized=wrapped.group(1)
    try:
        data=json.loads(serialized,object_pairs_hook=_unique_answer_object)
    except (ValueError,TypeError):
        raise ModelOutputValidationError('回答不是单个有效 JSON',phase='json_parse',field='answer',limit='one JSON object') from None
    try:
        attention,goal,explanation,output_protocol=normalize_model_output(data)
    except ValueError as exc:
        message=str(exc)
        field=next((key for key in ('local_goal','attention','decision','scene') if key in message),'answer')
        raise ModelOutputValidationError(message,phase='output_schema',field=field,
            value=data.get(field) if isinstance(data,dict) and field!='answer' else None,
            limit='driving-decision-2.0 schema; finite coordinates; attention0..3') from exc
    scene, _ = perception_scene(scene, config)
    ids={actor.id for actor in scene.actors}
    seen=set()
    for item in attention:
        if item['id'] not in ids or item['id'] in seen:
            raise ModelOutputValidationError('关注 ID 不存在、不可用、自车或重复',phase='attention_validation',
                field='attention.id',value=item['id'],limit={'allowed_current_ids':sorted(ids),'unique':True})
        seen.add(item['id'])
    from .goals import validate_local_goal
    frozen=reference
    try:
        frozen=_goal_reference(scene,config) if frozen is None else frozen
        selected=validate_local_goal(scene,frozen,goal,
            admission_policy=frozen.get('guidance_admission_policy','strict'))
    except ValueError as exc:
        raise _goal_rejection(str(exc),goal,frozen) from exc
    return ModelAnswer(scene.frame_id,scene.time,attention,selected['local_goal'],explanation,
                       selected['world_goal'],selected['goal_reference'],selected['goal_id'],raw,source,
                       target_lane_id=selected['target_lane_id'],
                       output_protocol_version=output_protocol,model_output=data)


def local_line(points,origin,radius=120.):
    points=np.asarray(points)
    if len(points)<2:
        return points
    x,y=origin
    clipped=LineString(points).intersection(box(x-radius,y-radius,x+radius,y+radius))
    if clipped.is_empty:
        return np.empty((0,2))
    if hasattr(clipped,'geoms'):
        sections=[np.asarray(g.coords) for g in clipped.geoms if g.geom_type=='LineString']
        return np.vstack(sections) if sections else np.empty((0,2))
    return np.asarray(clipped.coords)


def _current_actor(actor):
    """Current physical state; lane evidence is added separately, never history."""
    result={key:getattr(actor,key) for key in
            ('id','kind','position','velocity','acceleration','heading','length','width','radius')}
    observed=getattr(actor,'kinematic_observation',None)
    if observed is not None:
        known=observed.get('acceleration_known') is True
        result['acceleration_known']=known
        result['acceleration_observation']={key:observed.get(key) for key in
            ('schema_version','acceleration_source','acceleration_time_s','acceleration_interval_s')}
        if not known:result['acceleration']=None
    return result


def _relative_actor(actor,ego):
    """Rigidly express observed current differences in the frozen ego frame."""
    result=_current_actor(actor)
    c,s=math.cos(ego.heading),math.sin(ego.heading)
    rotate=np.array([[c,s],[-s,c]])
    result.update(velocity_ego_mps=(rotate@actor.velocity).tolist(),
        acceleration_ego_mps2=(None if result.get('acceleration_known') is False
                               else (rotate@actor.acceleration).tolist()),
        relative_position_ego_m=(rotate@(actor.position-ego.position)).tolist(),
        relative_velocity_ego_mps=(rotate@(actor.velocity-ego.velocity)).tolist(),
        heading_difference_from_ego_rad=float((actor.heading-ego.heading+math.pi)%(2*math.pi)-math.pi))
    # A negative world-X derivative is not evidence of braking. This is a
    # projection of the supplied observation, not a newly measured current
    # speed derivative or an instruction to accelerate/decelerate.
    result['observed_acceleration_on_current_body_forward_mps2']=(
        None if result.get('acceleration_known') is False else
        float(np.asarray(actor.acceleration)@np.array([math.cos(actor.heading),math.sin(actor.heading)])))
    return result


def _ego_acceleration_observation(scene,ego):
    """Expose an existing bound causal measurement's age; never invent it."""
    motion=scene.diagnostics.get('ego_motion_evidence')
    if not isinstance(motion,dict) or ego.get('acceleration_known') is False:
        return
    try:
        source=motion['stamp']
        frame_id=f"{source['episode_id']}:{source['world_frame']}"
        current=float(source['world_elapsed_s'])-float(source['episode_start_elapsed_s'])
        measured=float(motion['acceleration_time_s'])
        interval=motion.get('motion_interval')
        duration=None
        interval_valid=interval is None
        if isinstance(interval,dict):
            start,end=interval['start'],interval['end']
            duration=float(end['world_elapsed_s'])-float(start['world_elapsed_s'])
            interval_valid=(end==source and start['episode_id']==source['episode_id']
                and start['episode_start_elapsed_s']==source['episode_start_elapsed_s']
                and start['world_frame']+1==source['world_frame']
                and math.isfinite(duration) and duration>0.
                and abs(measured-(float(start['world_elapsed_s'])-float(source['episode_start_elapsed_s'])))<=1e-6)
        valid=(frame_id==scene.frame_id and str(motion['actor_id'])==str(scene.ego.id)
            and math.isfinite(current) and math.isfinite(measured)
            and 0.<=measured<=current and interval_valid
            and abs(current-scene.time)<=1e-6
            and motion['method'] in ('three_point_backward_center_pose',
                'forward_halfspace_projected_three_point_center_pose')
            and np.array_equal(np.asarray(motion['acceleration_xy_mps2']),scene.ego.acceleration)
            and np.array_equal(np.asarray(motion['position_xy_m']),scene.ego.position)
            and float(motion['heading_rad'])==scene.ego.heading)
    except (KeyError,TypeError,ValueError,OverflowError):
        return
    if not valid:
        return
    ego['acceleration_known']=True
    ego['acceleration_observation']={
        'acceleration_source':motion['method'],
        'acceleration_time_s':measured,'acceleration_interval_s':duration,
        'current_state_time_s':current,'measurement_latency_s':current-measured,
        'projection_basis':'current_observed_body_heading;not_measurement_midpoint_heading',
        'semantics':'observed_interval_acceleration;not_instantaneous_current_acceleration',
        'source_frame_id':frame_id}


def _actor_lane_observation(actor,scene):
    """Summarize existing frozen lane evidence without reassigning any actor."""
    row=scene.diagnostics.get('perception_scope',{}).get('objects',{}).get(actor.id,{})
    memberships=[]
    for role,entry in sorted(row.get('memberships',{}).items()):
        if role not in ROLES or entry.get('lane_chain') not in ('center','left','right'):
            continue
        memberships.append({'role':role,'lane_chain':entry['lane_chain'],
            'delta_s_on_lane_chain_m':entry['delta_s_m'],
            'body_longitudinal_overlap':entry['body_longitudinal_overlap'],
            'longitudinal_gap_m':entry['longitudinal_gap_m']})
    return {'observed_native_lane_id':actor.lane_id,
        'native_lane_status':'observed_current_center_association' if actor.lane_id is not None else 'unknown',
        'lane_chain_status':'observed_body_memberships' if memberships else 'unknown',
        'lane_chain_unknown_reason':None if memberships else 'no_membership_in_fixed_lane_scope',
        'lane_chain_memberships':memberships}


def _ego_lane_observation(scene,reference):
    """Keep native observation, core association and frozen goal chart distinct."""
    diagnostic=scene.diagnostics
    return {'observed_native_lane_id':diagnostic.get('observed_lane_id'),
        'native_lane_status':'observed_current_center_association'
            if diagnostic.get('observed_lane_id') is not None else 'unknown',
        'core_lane_id':scene.ego.lane_id,
        'canonical_navigation_lane_id':diagnostic.get('stable_navigation_lane_id'),
        'association_status':diagnostic.get('ego_lane_resolution',{}).get('status','unknown'),
        'goal_reference_source_lane_id':reference.get('source_lane_id'),
        'goal_reference_lane_confirmation':reference.get('lane_confirmation')}


def scene_text(scene,representations):
    """模型只接收统一候选列表、必要图像说明与合法目标参考。"""
    scene, _ = perception_scene(scene)
    from .goals import goal_reference_context
    reference=_goal_reference(scene)
    context=goal_reference_context(scene,reference)
    context['goal_input_constraints']=_goal_input_constraints(reference)
    ego=_relative_actor(scene.ego,scene.ego)
    _ego_acceleration_observation(scene,ego)
    for key in ('relative_position_ego_m','relative_velocity_ego_mps','heading_difference_from_ego_rad'):
        ego.pop(key)
    ego['lane_observation']=_ego_lane_observation(scene,reference)
    candidates=[]
    for actor in scene.actors:
        current=_relative_actor(actor,scene.ego)
        current['lane_observation']=_actor_lane_observation(actor,scene)
        candidates.append(current)
    data={'自车':ego,
        '候选对象':candidates,
        '规划参考':context,
        '观测说明':'候选对象均为本帧提供的当前状态；只从列表ID选择关注对象，观察到对象不代表其所在空间允许自车驶入。',
        '图像说明':'BEV自车朝上，x前y左，刻度为米；红为自车、蓝为车辆、橙为自行车、紫为行人、黄为道路障碍。细灰虚线是虚拟车道中心参考，不是真实标线；绿色虚线是固定目标参考，s+表示道路弧长。历史轨迹只表示已观测运动。',
        '派生相对坐标说明':{'axes':'冻结源帧自车坐标：x向前、y向左；位置m、速度m/s、加速度m/s²',
            'velocity_ego_mps/acceleration_ego_mps2':'对象当前世界速度/加速度仅旋转到冻结自车方向，不减自车运动，不是转动坐标系导数；加速度x正/负表示朝自车前/后方的分量，对象自身速率增减还须结合其速度方向',
            'relative_position_ego_m':'当前对象世界位置减自车世界位置，再旋转至冻结自车方向',
            'relative_velocity_ego_mps':'当前对象世界速度减自车世界速度，再旋转至冻结自车方向；不是未来速度或转动坐标导数',
            'observed_acceleration_on_current_body_forward_mps2':'已有加速度观测投影到该对象当前车头前向，不是世界x分量，也不是即时速率导数；对应时间见acceleration_observation，未知仍为null。不能仅凭世界坐标正负判断加速或减速。',
            'world_fields_unchanged':'position、velocity、acceleration仍为原世界坐标观测'},
        '车道观测说明':{'protocol':LANE_OBSERVATION_PROTOCOL,
            'observed_native_lane_id':'本帧当前中心点的原生地图车道关联，可未知；不是对象未来路线，不与自车导航消歧车道自动等价',
            'ego_lane_identities':'自车原生观测、core关联、canonical导航身份与冻结目标参考来源分别列出；不能仅凭ID相同或不同推断同车道',
            'lane_chain_memberships':'复用本帧公开车道链与车体实际侵入证据；center为自车链，left/right为该范围已有邻道链，一个对象可占多链；不授予自车驶入权限',
            'delta_s_on_lane_chain_m':'对应lane_chain自身弧长，以该链上的自车投影为零，正前负后；不是local_goal或规划参考的delta_s_m',
            'unknown':'没有现成车道链匹配时保持unknown；BEV候选仍是有效当前对象，不代表无关、离路或可忽略'}}
    if ego.get('acceleration_known') is True or any(getattr(actor,'kinematic_observation',None) is not None for actor in [scene.ego,*scene.actors]):
        data['加速度观测说明']='acceleration_known=false时世界及自车方向加速度均为null；首次出现或观测断档的数值初始化先验不是实测加速度。位置、当前速度与对象身份仍保留；已知加速度的来源与对应时间区间单列。'
        data['派生相对坐标说明']['world_fields_unchanged']='position、velocity保持世界坐标观测；acceleration仅在acceleration_known=true时提供，null不表示零加速度。'
    if scene.diagnostics.get('observation_policy') in ('range_limited_ground_truth_no_occlusion-1.0',
                                                     'range_limited_ground_truth_no_occlusion-2.0'):
        data['观测说明']+='本帧候选真值不判断遮挡，不因RGB遮挡删除给定状态。'
    cameras=_camera_entries(scene)
    if any(item['view']=='highway_env_topdown' for item in cameras):
        data['图像说明']+=' highway_env_topdown为原生俯视图：世界x右y下，自车不固定朝上；不套用BEV坐标和配色。'
    if any(item['view']=='multi_camera_mosaic' for item in cameras):
        data['图像说明']+=' multi_camera_mosaic六相机拼图：上排左前、正前、右前，下排左后、正后、右后；不同视角可包含同一对象，透视图不按BEV刻度读距。'
    if cameras:
        data['图像说明']+='当前图像顺序：'+'、'.join(item['view'] for item in cameras)+'、BEV；均绑定本帧状态。'
    return json.dumps(plain(data),ensure_ascii=False,allow_nan=False)


def _historical_situation(situation):
    """历史经验保留情境与当前态示例，不附带帧标识、时间或坐标元数据。"""
    result={key:situation[key] for key in ('scenario','情境','自车速度','可见对象','观测来源') if key in situation}
    if '可见对象' in result:
        fields=('id','类型','世界位置','速度','尺寸')
        result['可见对象']=[{key:obj[key] for key in fields if key in obj} for obj in result['可见对象']]
    return result


def _reflection_diagnostics(value):
    """原帧身份留在任务与日志中，不通过诊断嵌套字段重新进入模型请求。"""
    value=plain(value)
    excluded={'visible','history','observed','object_scope','perception_scope','prediction_scope','planning_object_selection',
              'planning_scope','road_rule_observations','excluded','actor_classification',
              'potential_field','rule_observation_scope',
              '仿真时间秒','坐标','导航路线世界坐标','导航路线当前自车坐标','规则','地图边界',
              'historical_only_objects','只供历史回顾且不可选为当前关注对象',
              'rules','rule_evidence','desired_speed','must_wait','wait_reason','stop_s','speed_limit','speed_limit_evidence',
              'crosswalks','traffic_lights','map_available','road_priority_available','goal_s',
              'route','route_lane_ids','reference','observed_lane_id','stable_navigation_lane_id',
              'reference_state_before','local_reference','goal_reference',
              'goal_state','goal_state_before','goal_events'}
    if isinstance(value,dict):
        result={}
        for key,item in value.items():
            if key in excluded:
                continue
            if key=='goal_evaluation':
                result[key]=({name:scalar for name,scalar in item.items()
                              if scalar is None or isinstance(scalar,(str,int,float,bool))}
                             if isinstance(item,dict) else None)
            elif key=='active_goal':
                result[key]=item if item is None or isinstance(item,(str,int,float,bool)) else None
            else:
                result[key]=_reflection_diagnostics(item)
        return result
    if isinstance(value,list):
        return [_reflection_diagnostics(item) for item in value]
    return value


def build_prompt(scene,reps,retrieval=None,reflection=None,*,answer_validation=None):
    prompt='当前帧\n'+scene_text(scene,reps)
    if retrieval is not None and retrieval.records:
        examples=[]
        origins={score['id']:score.get('matched_channels',[]) for score in retrieval.scores}
        channel_labels={'bev':'BEV视觉布局','occupancy':'OCC面积占据','grid':'交通交互相似'}
        for record in retrieval.records:
            if record.get('record_origin')=='offline_retrospective':
                example={'经验来源':'离线回顾经验，已人工审核；模型整理内容不是因果或最优驾驶真值',
                         '完整历史经验':record['offline_text'],
                         '使用边界':'其中后续过程是历史片段实际记录，不是当前已知事实或当前未来。不得将历史对象描述作为当前ID，也不得复制历史坐标；须依据当前场景独立生成关注列表和单个合法局部目标。'}
            else:
                example={'历史情境':_historical_situation(record.get('situation',{})),'历史参考答案':record.get('answer',{}),
                         '坐标警告':'历史local_goal仅是历史参考中的示例；须依据当前规划参考独立生成单个目标，不可复制历史坐标'}
            channels=origins.get(record.get('id'),[])
            if channels:
                example['检索来源通道']=[channel_labels[c] for c in channels if c in channel_labels]
            examples.append(example)
        prompt+='\n历史经验（不包含历史图像，不代表当前坐标）\n'+json.dumps(plain(examples),ensure_ascii=False)
    if reflection is not None:
        prompt+='\n原始快答案\n'+reflection.raw_answer
        diagnostics={'errors':reflection.errors,'plan':reflection.plan,'quality':reflection.quality}
        if answer_validation is not None:
            diagnostics['answer_validation']=answer_validation
        prompt+='\n原帧诊断\n'+json.dumps(_reflection_diagnostics(diagnostics),ensure_ascii=False,allow_nan=False)
    return prompt
