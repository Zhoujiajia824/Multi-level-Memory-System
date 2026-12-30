"""MPC 3.0 和 PDM 4.0 模型回答的结构校验及旧经验兼容层。"""
from __future__ import annotations

import math

from .contracts import MODEL_OUTPUT_PROTOCOL_VERSION, PDM_OUTPUT_PROTOCOL_VERSION
from .pdm_parameters import CONTINUOUS, DISCRETE, _TEXT_FIELDS, validate_fields
from .strategy import LATERAL as LATERAL_ACTIONS, LONGITUDINAL as LONGITUDINAL_ACTIONS


def decision_response_format(continuous):
    """仅约束服务端输出结构。车道、目标和数值许可仍用原帧校验。"""
    def obj(**fields):
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)

    text = dict(type="string", minLength=1, maxLength=24)
    number = dict(type="number")
    goal = obj(delta_s_m=number, d_m=number, reason=text)
    params = {key: dict(type="string") if key in _TEXT_FIELDS else number
              for key in (CONTINUOUS if continuous else DISCRETE)}
    schema = obj(
        scene=obj(description=text, reason=text),
        decision=obj(longitudinal=obj(action=dict(type="string", enum=list(LONGITUDINAL_ACTIONS)), reason=text),
                     lateral=obj(action=dict(type="string", enum=list(LATERAL_ACTIONS)), reason=text)),
        attention=dict(type="array", maxItems=3, items=obj(id=dict(type="string"), reason=text)),
        local_goal={"anyOf": [goal, {"type": "null"}]},
        pdm_parameters=obj(**params))
    return {"type":"json_schema", "json_schema":{"name":"driving_decision_4", "strict":True, "schema":schema}}


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label}必须且仅包含 " + "、".join(keys))


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}必须为非空字符串")


def normalize_model_output(data, *, protocol=MODEL_OUTPUT_PROTOCOL_VERSION, continuous=False):
    """协议由运行后端指定，模型不能通过修改回答字段自行切换到连续调参。"""
    if not isinstance(data, dict):
        raise ValueError("回答必须为JSON对象")
    fields = ("scene", "decision", "attention", "local_goal")
    if protocol == PDM_OUTPUT_PROTOCOL_VERSION:
        _object(data, (*fields, "pdm_parameters"), protocol)
        validate_fields(data["pdm_parameters"], continuous)
    elif protocol == MODEL_OUTPUT_PROTOCOL_VERSION:
        _object(data, fields, protocol)
    else:
        raise ValueError("未知的模型回答协议")
    scene = data["scene"]
    _object(scene, ("description", "reason"), "scene")
    for key in ("description", "reason"):
        _text(scene[key], f"scene.{key}")
    decision = data["decision"]
    _object(decision, ("lateral", "longitudinal"), "decision")
    for axis, actions in (("lateral", LATERAL_ACTIONS), ("longitudinal", LONGITUDINAL_ACTIONS)):
        item = decision[axis]
        _object(item, ("action", "reason"), f"decision.{axis}")
        _text(item["action"], f"decision.{axis}.action")
        _text(item["reason"], f"decision.{axis}.reason")
        if item["action"] not in actions:
            raise ValueError(f"decision.{axis}.action不在允许的行动集合中")

    items = data["attention"]
    if not isinstance(items, list) or len(items) > 3:
        raise ValueError("关注列表应包含0至3项")
    attention = []
    for rank, item in enumerate(items, 1):
        _object(item, ("id","reason"), "attention关注项")
        _text(item["id"], "attention.id")
        _text(item["reason"], "attention.reason")
        attention.append({"id": item["id"], "rank": rank, "reason": item["reason"]})

    supplied_goal = data["local_goal"]
    goal = None
    if supplied_goal is not None or decision["longitudinal"]["action"] != "L5":
        _object(supplied_goal, ("delta_s_m","d_m","reason"), "local_goal")
        _text(supplied_goal["reason"], "local_goal.reason")
        goal = {key:supplied_goal[key] for key in ("delta_s_m","d_m")}
        try:
            finite = all(type(v) in (int,float) and math.isfinite(v) for v in goal.values())
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("local_goal坐标必须为有限数值，不接受布尔值")
    lateral, longitudinal = decision["lateral"], decision["longitudinal"]
    # 仅供旧经验契约及GoalManager使用的投影。完整回答另存ModelAnswer.model_output。
    # “适用条件”是程序兼容说明，不冒充模型生成的额外结论。
    explanation = {
        "情境": scene["description"],
        "依据": scene["reason"],
        "参考答案": (
            f"横向依据：{lateral['reason']}。"
            f"纵向依据：{longitudinal['reason']}。"
            f"局部引导点依据：{supplied_goal['reason'] if supplied_goal else '停车无引导点'}"
        ),
        "适用条件": scene["reason"],
    }
    return attention, goal, explanation, protocol
