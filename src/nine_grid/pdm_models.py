"""Fail2Drive camera bindings, driving-decision-4.0 and same-frame reflection."""
from __future__ import annotations
import json
import re
import math
from pathlib import Path
import numpy as np
import yaml
from .models import _camera_entries, _PromptLoader, _unique_answer_object
from .contracts import ModelAnswer, PDM_OUTPUT_PROTOCOL_VERSION, output_protocol, plain
from .geometry import world_to_ego, wrap_angle
from .pdm_protocol import normalize_model_output
from .pdm_parameters import continuous_mode, pdm_options, resolve_parameters, validate_live_pdm
from .perception_scope import perception_scene
from .object_scope import scope_scene

PROMPTS = Path(__file__).resolve().parents[2]/"config"/"pdm_prompts.yaml"


def system_prompts(config):
    data=yaml.load(PROMPTS.read_text(encoding="utf8"),Loader=_PromptLoader)
    response=data["pdm_continuous"] if continuous_mode(config,"reflection") else data["pdm_discrete"]
    return {"fast":data["pdm_shared"]+data["pdm_discrete"],
            "reflection":data["pdm_shared"]+data["pdm_revision"]+response}


def _goal_reference(scene,config=None):
    """一个原帧只建立一份目标参考，提示词、解析和反思共同使用。"""
    reference=scene.diagnostics.get('goal_reference')
    if reference is None:
        from .pdm_goals import build_goal_reference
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
    from .pdm_goals import validate_local_goal
    from .strategy import defaults, rejection
    from .pdm_lanes import LocalReferenceManager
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
    if (actor.kinematic_observation or {}).get('acceleration_known') is False:
        row["a"] = None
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


def _scene_context(scene, config, source):
    """感知范围和关注ID与解析端一致，只展示必要的本帧观测及短时变化。"""
    scene, scope = perception_scene(scene, config)
    from .pdm_goals import goal_reference_context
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
        # 仅标注车道归属明确的对象，避免把后视相机的左右或隔道来车当成邻道。
        home = next((l for l in scene.lanes if l.id == reference["source_lane_id"]), None)
        if home is not None:
            sides = {home.id:"本道", home.left:"左邻道", home.right:"右邻道"}
            for row in data["候选对象"]:
                if row["lane"] is not None and row["lane"] in sides:
                    row["方位"] = sides[row["lane"]] + ("前" if row["xy"][0] >= 0 else "后")
        if scene.diagnostics.get("executed_maneuver"):
            info=data["规划参考"]
            info["requested_strategy"]=info.pop("current_strategy")
            info["executed"]=scene.diagnostics["executed_maneuver"]
        end, s = scene.rules.get("goal_s"), scene.diagnostics.get("route_s")
        window = scene.diagnostics.get("temporary_obstacle_pass")
        if window and s is not None and reference["permissions"]["targets"].get("T4") == window["temporary"]:
            data["规划参考"]["临时左绕"] = dict(
                清障后距_m=round(window["clear_after_s"] - s, 2),
                最迟归道距_m=round(window["limit_s"] - s, 2))
        if end is not None and s is not None and math.isfinite(end):
            data["规划参考"]["remaining_m"] = end - s
        data["规划参考"]["destination"] = scene.diagnostics.get("navigation", {}).get("destination")
    if str(scene.diagnostics.get("observation_policy")).startswith("range_limited_ground_truth_no_occlusion-"):
        data["观测"] = "范围真值，未判遮挡"
    return data


def scene_text(scene, representations, config=None, source="fast"):
    return _compact_json(_scene_context(scene, config, source))


def _bypass_note(data, config):
    ref = data["规划参考"]
    if (ref["maneuver"].get("stop_basis") != "blocker" or ref["rules"].get("must_wait")
            or "PDM" not in data):
        return ""
    lanes = {lane["id"]:lane for lane in ref["lanes"]}
    options = []
    if "临时左绕" in ref and "T4" in ref["targets"]:
        lane = lanes.get(ref["targets"]["T4"])
        if lane and lane["direction"] == "对向" and "LEFT" in data["PDM"]["centerline"].get("T4", []):
            return ("\n仅可临时左绕静态路障，禁止永久逆行。对向车冲突时在本道留出起步绕行空间，"
                    "间隙足够时提议T4 LEFT，停车后用L2+T4，"
                    f'd_m={lane["center_d_m"]:.2f}，lateral_offset_m=0，越过整组障碍后T6归道。'
                    "选择L5时local_goal整个填null。")
    for action in ("T4", "T5"):
        lane = lanes.get(ref["targets"].get(action))
        centers = data["PDM"]["centerline"].get(action)
        if lane and centers and lane["direction"] == "同向":
            options.append(f'{action} {centers[0]} d_m={lane["center_d_m"]:.2f} lateral_offset_m=0')
    if not options:
        return ""
    policy = config["pdm"]
    following = policy["following_profiles"]["F1"]
    dynamics = policy["dynamics_profiles"]["D1"]
    start = (f"headway_s={following[0]} min_gap_m={following[1]} "
             f"acceleration_mps2={dynamics[0]} deceleration_mps2={dynamics[1]}"
             if "ranges" in data["PDM"] else "F1、D1")
    return ("\n当前道路许可的同向绕行候选有 " + " 或 ".join(options)
            + "。请判断静止车是否占道。若为持续占道且可安全过渡，优先补充绕行候选给PDM与已有T0比较。"
            + f"绕行参数以 {start} 为起点，按目标道车流调整，兼顾前后车，避免过度减速引发追尾。"
              "禁止抢行。L5时local_goal整个填null，速度比例和加减速能力仍须为正。")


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
    data = _scene_context(scene, config, "fast" if reflection is None else "reflection")
    prompt = "当前帧\n" + _compact_json(data)
    note = _bypass_note(data, config)
    if reflection is None:
        return prompt + note
    # 无效原文保留在 model_outputs 日志中，避免反思照抄错误方位和损坏的 JSON。
    if getattr(reflection, "answer", reflection.raw_answer) is None:
        prompt += "\n首轮无有效模型决策，请依据当前帧重新判断。"
    else:
        prompt += "\n原始快答案\n" + reflection.raw_answer
    prompt += "\n原帧诊断\n" + _compact_json(_revision_summary(reflection), digits=4)
    if retrieval is not None and retrieval.records:
        origins = {s["id"]:s.get("matched_channels", []) for s in retrieval.scores}
        examples = [dict(通道=origins.get(r.get("id")), **_memory_example(r)) for r in retrieval.records]
        prompt += "\n历史经验（仅供反思）\n" + _compact_json(examples)
    return prompt + note
