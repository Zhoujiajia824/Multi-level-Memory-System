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
from .contracts import ModelAnswer, PDM_OUTPUT_PROTOCOL_VERSION, output_protocol, plain
from .geometry import world_to_ego, wrap_angle
from .decision_protocol import normalize_model_output
from .pdm_parameters import continuous_mode, pdm_options, resolve_parameters, validate_live_pdm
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


def load_system_prompts(path=DEFAULT_PROMPTS_PATH, config=None):
    """按运行协议选择模板。旧的双模板配置仍可用于 MPC。"""
    path=Path(path).resolve()
    try:
        data=yaml.load(path.read_text(encoding='utf-8-sig'),Loader=_PromptLoader)
    except (OSError,UnicodeError,yaml.YAMLError) as exc:
        raise ValueError(f'无法读取提示词YAML：{path}（{type(exc).__name__}）') from None
    if not isinstance(data,dict) or set(data)!={'fast','reflection'}:
        raise ValueError('提示词YAML必须且仅包含 fast、reflection')
    pdm = output_protocol(config) == PDM_OUTPUT_PROTOCOL_VERSION
    for role,parts in (("fast", {"pdm_shared","pdm_discrete"}), ("reflection", {"pdm_revision","pdm_continuous"})):
        entry=data[role]
        if not isinstance(entry,dict) or set(entry) not in ({"system"}, {"system"} | parts):
            raise ValueError(f"提示词 {role} 缺少 system 或存在未识别的模板字段")
        if not all(isinstance(part, str) and part.strip() for part in entry.values()):
            raise ValueError(f"提示词 {role} 各模板必须为非空文本")
        if pdm and not parts.issubset(entry):
            raise ValueError("PDM 后端需要完整的 driving-decision-4.0 提示词")
    if pdm:
        common, discrete = data["fast"]["pdm_shared"], data["fast"]["pdm_discrete"]
        if config.get("platform") == "nuplan":
            common = common.replace("原生图向右+x向下+y。", "图像仅为当前闭环BEV。")
        revision = data["reflection"]["pdm_revision"]
        response = data["reflection"]["pdm_continuous"] if continuous_mode(config, "reflection") else discrete
        return {"fast": common + discrete, "reflection": common + revision + response}
    return {role:data[role]['system'] for role in ('fast','reflection')}


class CommunicationFailure(RuntimeError):
    pass


class VisionClient:
    def __init__(self,role,settings,transport=None,sleeper=time.sleep,config=None):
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
            system=load_system_prompts(config=config)[role]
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
    protocol = output_protocol(config)
    is_pdm = protocol == PDM_OUTPUT_PROTOCOL_VERSION
    continuous = is_pdm and continuous_mode(config, source)
    attention,goal,explanation,_=normalize_model_output(data, protocol=protocol, continuous=continuous)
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
    answer = ModelAnswer(scene.frame_id,scene.time,attention,selected['local_goal'],explanation,
                       selected['world_goal'],selected['goal_reference'],selected['goal_id'],raw,source,
                       target_lane_id=selected['target_lane_id'],
                       output_protocol_version=protocol,model_output=data,
                       longitudinal_strategy=longitudinal,lateral_strategy=lateral)
    if is_pdm:
        answer.pdm_parameters = resolve_parameters(scene, config, data["pdm_parameters"], continuous)
        validate_live_pdm(scene, config, answer, facts)
    return answer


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


def _pdm_actor(actor, scene, scope):
    """只对当前候选补充相对运动及车道方向净距，不发送完整历史。"""
    row = _current_actor(actor, scene.ego)
    if actor is scene.ego:
        row.update(lane=actor.lane_id, applied=scene.diagnostics.get("previous_control"))
    else:
        row.update(lane=actor.lane_id, rel_v=world_to_ego(actor.velocity-scene.ego.velocity, (0.,0.), scene.ego.heading))
        memberships = scope["objects"][actor.id].get("memberships", {})
        if memberships:
            match = min(memberships.values(), key=lambda item:abs(item["delta_s_m"]))
            row.update(ds_m=match["delta_s_m"], gap_m=match["longitudinal_gap_m"])
    previous = next((h for h in reversed(actor.history)
                     if h.get("observed") and h.get("time", scene.time) < scene.time and "velocity" in h), None)
    if previous:
        row["dv_recent"] = [scene.time-previous["time"], np.linalg.norm(actor.velocity)-np.linalg.norm(previous["velocity"])]
    return row


def scene_text(scene, representations, config=None, source="fast"):
    """感知范围和关注ID与解析端一致，只展示必要的本帧观测及短时变化。"""
    scene, scope = perception_scene(scene, config)
    from .goals import goal_reference_context
    cameras = _camera_entries(scene)
    reference = _goal_reference(scene, config)
    pdm = output_protocol(config) == PDM_OUTPUT_PROTOCOL_VERSION
    def describe(actor):
        return _pdm_actor(actor, scene, scope) if pdm else _current_actor(actor, scene.ego)
    data = {"场景": scene.scenario, "自车": describe(scene.ego),
            "候选对象": [describe(actor) for actor in scene.actors],
            "规划参考": goal_reference_context(scene, reference),
            "图序": [item["view"] for item in cameras] + ["BEV"]}
    if pdm:
        data["PDM"] = pdm_options(scene, reference, config, continuous_mode(config, source))
        if scene.diagnostics.get("executed_maneuver"):
            info=data["规划参考"]
            info["requested_strategy"]=info.pop("current_strategy")
            info["executed"]=scene.diagnostics["executed_maneuver"]
        end, s = scene.rules.get("goal_s"), scene.diagnostics.get("route_s")
        if end is not None and s is not None and math.isfinite(end):
            data["规划参考"]["remaining_m"] = end - s
        data["规划参考"]["destination"] = scene.diagnostics.get("navigation", {}).get("destination")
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
    if answer.get("pdm_parameters"):
        experience["PDM"] = {k:v for k,v in answer["pdm_parameters"].items() if k != "leading_agent"}
        experience.update({k:answer[k] for k in ("selected_source", "quality_before_mpc",
                                                "quality_after_mpc", "reflection_adopted") if k in answer})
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
    pdm = diagnostic.get("pdm") or {}
    optimization = pdm.get("mpc") or diagnostic
    strategy = diagnostic.get("strategy") or {}
    goal = optimization.get("goal_evaluation") or {}
    metrics = task.quality.metrics
    margins = optimization.get("constraint_minima") or {}
    # 只突出影响决策的安全裕量与所有越界项。不同单位的裕量不能直接排序。
    actor_margins = {k:v for k,v in margins.items() if k.startswith("actor_clearance:") and v is not None}
    important = {"road_clearance", "noncrossable_line_clearance",
                 "yield_stop_line", "terminal_stopping", "speed_limit", "lateral_acceleration"}
    if actor_margins:
        important.add(min(actor_margins, key=actor_margins.get))
    result = {
        "原因": task.errors, "q": task.quality.score,
        "分项": {k:metrics.get(k) for k in ("progress", "ttc", "comfort")},
        "未通过": [k for k,v in metrics.get("gates", {}).items() if not v],
        "实际策略": {k:strategy.get(k) for k in ("longitudinal", "lateral")},
        "语义拒绝": diagnostic.get("semantic_rejection"),
        "目标": {k:goal.get(k) for k in ("crossed", "es_m", "ed_m")},
        "非零代价": {k:v for k,v in (optimization.get("cost_terms") or {}).items() if v and round(v, 4)},
        "约束裕量": {k:v for k,v in margins.items() if v is not None and (k in important or v <= 0)},
        "跟车欠距裕量": (optimization.get("following") or {}).get("minimum_predicted_headway_margin_m"),
        "求解": optimization.get("optimizer_termination"), "等待": diagnostic.get("wait_reason")}
    if pdm:
        result["PDM"] = {k:pdm.get(k) for k in (
            "resolved_pdm_parameters", "best_pdm_candidate_id", "best_pdm_score", "semantic_lane_disagreement",
            "mpc_triggered", "mpc_trigger_reason", "mpc_status", "mpc_score", "mpc_score_delta", "selected_id")}
        result["PDM"].update(regular_best_score=pdm.get("stage_score", task.quality.score),
                             final_source=diagnostic.get("final_source"))
        result["对比"] = pdm.get("representatives", [])[:5]
        result["冲突"] = {k:metrics.get(k) for k in (
            "collision_actor_ids", "first_collision_s", "ttc_actor_ids", "first_ttc_s",
            "min_clearance_m", "progress_m", "reference_progress_m", "maximum_overspeed_mps",
            "stop_excess_m", "offroad_samples", "line_violation_samples")}
    return result


def build_prompt(scene, reps, retrieval=None, reflection=None, config=None):
    prompt = "当前帧\n" + scene_text(scene, reps, config, "fast" if reflection is None else "reflection")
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
