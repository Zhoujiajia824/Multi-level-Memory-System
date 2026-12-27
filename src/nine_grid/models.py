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
from .geometry import world_to_ego, wrap_angle
from .decision_protocol import normalize_model_output
from .object_scope import scope_scene
from .perception_scope import perception_scene

logger=logging.getLogger(__name__)

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[2]/'config/prompts.yaml'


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
    def __init__(self,role,settings,transport=None,sleeper=time.sleep):
        if role not in ('fast','reflection'):
            raise ValueError('模型角色必须为 fast 或 reflection')
        self.role=role
        self.settings=dict(settings)
        self.backend=settings.get('backend','off')
        self.sleeper=sleeper
        self.client=None
        self.attempts=0
        self.system_prompt=None
        if self.backend not in ('off','api','server'):
            raise ValueError('模型 backend 必须为 off、api 或 server')
        if self.backend=='off':
            return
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
                           timeout=settings.get('timeout_s',120 if role=='fast' else 300),max_retries=0)

    @property
    def enabled(self):
        return self.backend!='off'

    def call(self,prompt,image_paths):
        if not self.enabled:
            return None
        content=[{'type':'text','text':prompt}]
        for path in image_paths:
            path=Path(path)
            raw=base64.b64encode(path.read_bytes()).decode('ascii')
            mime='image/jpeg' if path.suffix.lower() in ('.jpg','.jpeg') else 'image/png'
            content.append({'type':'image_url','image_url':{'url':f'data:{mime};base64,{raw}'}})
        system=self.system_prompt
        logger.info('%s 模型输入\n系统：%s\n场景：%s\n图像：%s',self.role,system,prompt,[str(x) for x in image_paths])
        for attempt in range(6):
            self.attempts+=1
            started=time.monotonic()
            try:
                result=self.client.chat.completions.create(model=self.settings['model'],
                    messages=[{'role':'system','content':system},{'role':'user','content':content}],
                    max_tokens=self.settings.get('max_tokens',4096))
                choice=result.choices[0]
                if choice.finish_reason=='length':
                    raise CommunicationFailure('输出被截断')
                raw=choice.message.content or ''
                logger.info('%s 模型输出（第%d次，%.2f秒）\n%s',self.role,attempt+1,time.monotonic()-started,raw)
                return raw
            except Exception as exc:
                from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
                retryable=isinstance(exc,(CommunicationFailure,TimeoutError,ConnectionError,APIConnectionError,APITimeoutError,InternalServerError,RateLimitError))
                # 不输出远端异常文本：其中可能含 URL 认证信息或请求头。
                logger.warning('%s 调用失败：%s，尝试 %d/6',self.role,type(exc).__name__,attempt+1)
                if not retryable or attempt==5:
                    raise CommunicationFailure(f'{self.role} 调用失败，类型 {type(exc).__name__}，尝试 {attempt+1} 次') from None
                self.sleeper(2**attempt)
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
        raise ValueError('回答缺失或超出完整模板长度')
    serialized=raw.strip()
    if serialized.startswith('```'):
        # 仅容忍包住完整JSON的单一外壳，不从杂文或多个代码块中猜测答案。
        wrapped=re.fullmatch(r'```(?:json)?[ \t]*\r?\n((?:(?!```).)*?)\r?\n```',serialized,re.DOTALL|re.IGNORECASE)
        if wrapped is None:
            raise ValueError('回答不是单个有效 JSON')
        serialized=wrapped.group(1)
    try:
        data=json.loads(serialized,object_pairs_hook=_unique_answer_object)
    except (ValueError,TypeError):
        raise ValueError('回答不是单个有效 JSON') from None
    attention,goal,explanation,output_protocol=normalize_model_output(data)
    scene, _ = perception_scene(scene, config)
    ids={actor.id for actor in scene.actors}
    seen=set()
    for item in attention:
        if item['id'] not in ids or item['id'] in seen:
            raise ValueError('关注 ID 不存在、不可用、自车或重复')
        seen.add(item['id'])
    from .goals import validate_local_goal
    from .strategy import defaults, rejection
    from .local_reference import LocalReferenceManager
    reference = _goal_reference(scene,config) if reference is None else reference
    if reference['frame_id'] != scene.frame_id or reference['time'] != scene.time:
        raise ValueError("过期模型回答或目标参考错帧")
    cfg = config or defaults()
    longitudinal = data['decision']['longitudinal']['action']
    lateral = data['decision']['lateral']['action']
    manager = LocalReferenceManager(cfg)
    if 'maneuver_state' in scene.diagnostics:
        manager.import_state(scene.diagnostics['maneuver_state'])
    facts = manager.permissions(scene, reference['source_lane_id'], scene.diagnostics.get('derived_stop_s'))
    reason = rejection(cfg['strategy']['compatibility_matrix'], longitudinal, lateral, facts)
    if reason or [longitudinal,lateral] not in reference['allowed_pairs']:
        raise ValueError(f"{longitudinal}/{lateral}拒绝：{reason or '不在本次允许组合内'}")
    selected=validate_local_goal(scene,reference,goal,facts['targets'][lateral])
    explanation["适用条件"] = (
        f"动作阶段{facts['phase']}，目标车道{facts['targets'][lateral]}，"
        f"停车依据{facts['stop_basis'] or '无'}，右侧超越或绕行许可{facts['right_pass']}")
    return ModelAnswer(scene.frame_id,scene.time,attention,selected['local_goal'],explanation,
                       selected['world_goal'],selected['goal_reference'],selected['goal_id'],raw,source,
                       target_lane_id=selected['target_lane_id'],
                       output_protocol_version=output_protocol,model_output=data,
                       longitudinal_strategy=longitudinal,lateral_strategy=lateral)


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


def _compact_json(value, digits=2):
    """只压缩展示文本，日志、校验、求解与检索一律保留原数值。"""
    def compact(item):
        if isinstance(item, dict):
            result = {}
            for key, value in item.items():
                v = compact(value)
                if key in ("候选对象", "allowed_pairs", "targets") or v not in (None, [], {}):
                    result[key] = v
            return result
        if isinstance(item, list):
            return [compact(v) for v in item]
        if isinstance(item, float):
            v = round(item, digits)
            return int(v) if v.is_integer() else v
        return item
    return json.dumps(compact(plain(value)), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _current_actor(actor, ego):
    """位置相对自车，速度与加速度仅旋转到自车轴，保留对向车及横穿者的真实运动方向。"""
    velocity, acceleration = world_to_ego([actor.velocity, actor.acceleration], (0., 0.), ego.heading)
    row = dict(v=velocity, a=acceleration, size=[actor.length, actor.width])
    if actor.radius is not None:
        row["radius"] = actor.radius
    if actor is ego:
        return row
    return dict(id=actor.id, kind=actor.kind, xy=world_to_ego(actor.position, ego),
                yaw_deg=np.degrees(wrap_angle(actor.heading - ego.heading)), **row)


def scene_text(scene, representations):
    """感知范围和关注ID与解析端一致，不外发全局姿态、内部标识和历史状态。"""
    scene, _ = perception_scene(scene)
    from .goals import goal_reference_context
    cameras = _camera_entries(scene)
    data = {"场景": scene.scenario, "自车": _current_actor(scene.ego, scene.ego),
            "候选对象": [_current_actor(actor, scene.ego) for actor in scene.actors],
            "规划参考": goal_reference_context(scene, _goal_reference(scene)),
            "图序": [item["view"] for item in cameras] + ["BEV"]}
    if scene.diagnostics.get("observation_policy") == "range_limited_ground_truth_no_occlusion-1.0":
        data["观测"] = "范围真值，未判遮挡"
    return _compact_json(data)


def _memory_example(record):
    """仅生成供本次反思使用的摘要；无历史策略时不推断编号。"""
    if record.get("record_origin") == "offline_retrospective":
        text = record["offline_text"]
        # 兼容两版人工审核正文。按标题选整段，保留适用边界及不确定项。
        parts = re.split(r"(?m)^【([^】\n]+)】\n", text)
        if len(parts) > 1 and not parts[0]:
            keep = {"当前情境", "驾驶行为及依据", "驾驶经验", "适用条件与边界", "不确定项",
                    "驾驶场景", "关键交互", "驾驶判断", "实际行为与结果"}
            sections = {k:v.strip() for k,v in zip(parts[1::2], parts[2::2]) if k in keep}
            if "驾驶经验" in sections and ("当前情境" in sections or "驾驶场景" in sections):
                return sections
        return {"离线经验": text}
    situation = record.get("situation", {})
    answer = record.get("answer", {})
    experience = dict(answer.get("explanation", {}))
    if "情境" not in experience:
        experience["情境"] = situation.get("情境")
    experience["自车速度"] = situation.get("自车速度")
    experience["策略"] = answer.get("strategy")
    experience["关注依据"] = [item["reason"] for item in answer.get("attention", [])]
    return experience


def _reflection_diagnostics(value):
    """原帧身份留在任务与日志中，不通过诊断嵌套字段重新进入模型请求。"""
    value=plain(value)
    excluded={'visible','history','observed','object_scope','perception_scope','prediction_scope','planning_object_selection',
              'planning_scope','road_rule_observations','excluded','actor_classification',
              'potential_field','rule_observation_scope',
              '仿真时间秒','坐标','导航路线世界坐标','导航路线当前自车坐标','规则','地图边界',
              'historical_only_objects','只供历史回顾且不可选为当前关注对象',
              'rules','rule_evidence','desired_speed','must_wait','wait_reason','stop_s','speed_limit',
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


def _revision_summary(task):
    diagnostic = task.plan.diagnostics
    strategy = diagnostic.get("strategy") or {}
    goal = diagnostic.get("goal_evaluation") or {}
    metrics = task.quality.metrics
    margins = diagnostic.get("constraint_minima", {})
    # 只突出影响决策的安全裕量与所有越界项。不同单位的裕量不能直接排序。
    actor_margins = {k:v for k,v in margins.items() if k.startswith("actor_clearance:") and v is not None}
    important = {"road_clearance", "noncrossable_line_clearance",
                 "yield_stop_line", "terminal_stopping", "speed_limit", "lateral_acceleration"}
    if actor_margins:
        important.add(min(actor_margins, key=actor_margins.get))
    return {
        "原因": task.errors, "q": task.quality.score,
        "分项": {k:metrics.get(k) for k in ("progress", "ttc", "comfort")},
        "未通过": [k for k,v in metrics.get("gates", {}).items() if not v],
        "实际策略": {k:strategy.get(k) for k in ("longitudinal", "lateral")},
        "语义拒绝": diagnostic.get("semantic_rejection"),
        "目标": {k:goal.get(k) for k in ("crossed", "es_m", "ed_m")},
        "非零代价": {k:v for k,v in diagnostic.get("cost_terms", {}).items() if v and round(v, 4)},
        "约束裕量": {k:v for k,v in margins.items() if v is not None and (k in important or v <= 0)},
        "跟车欠距裕量": (diagnostic.get("following") or {}).get("minimum_predicted_headway_margin_m"),
        "求解": diagnostic.get("optimizer_termination"), "等待": diagnostic.get("wait_reason")}


def build_prompt(scene, reps, retrieval=None, reflection=None):
    prompt = "当前帧\n" + scene_text(scene, reps)
    if reflection is None:
        return prompt
    # 保留首轮原文，尤其是无效回答。诊断不重复控制序列或求解器参数。
    prompt += "\n原始快答案\n" + reflection.raw_answer
    prompt += "\n原帧诊断\n" + _compact_json(_revision_summary(reflection), digits=4)
    if retrieval is not None and retrieval.records:
        origins = {s["id"]:s.get("matched_channels", []) for s in retrieval.scores}
        examples = [dict(通道=origins.get(r.get("id")), **_memory_example(r)) for r in retrieval.records]
        prompt += "\n历史经验（仅供反思）\n" + _compact_json(examples)
    return prompt
