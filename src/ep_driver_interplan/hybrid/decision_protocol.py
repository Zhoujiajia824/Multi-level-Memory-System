"""interPlan PDM protocol. The legacy backend keeps its own v2 parser."""
from __future__ import annotations

import math

from dataclasses import dataclass
from nine_grid.contracts import ModelAnswer as BaseAnswer, MODEL_OUTPUT_PROTOCOL_VERSION

PDM_OUTPUT_PROTOCOL_VERSION = "driving-decision-4.0"

def output_protocol(config):
    if config and config.get('planner', {}).get('backend') == 'mpc':
        return MODEL_OUTPUT_PROTOCOL_VERSION
    return PDM_OUTPUT_PROTOCOL_VERSION


@dataclass
class ModelAnswer(BaseAnswer):
    longitudinal_strategy: str = "L0"
    lateral_strategy: str = "T0"
    pdm_parameters: dict | None = None

from .pdm_parameters import validate_fields
from .strategy import LATERAL as LATERAL_ACTIONS, LONGITUDINAL as LONGITUDINAL_ACTIONS


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label}必须且仅包含 " + "、".join(keys))


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}必须为非空字符串")


def normalize_model_output(data, *, protocol=PDM_OUTPUT_PROTOCOL_VERSION, continuous=False):
    """协议由运行后端指定，模型不能通过修改回答字段自行切换到连续调参。"""
    if not isinstance(data, dict):
        raise ValueError("回答必须为JSON对象")
    fields = ("scene", "decision", "attention", "local_goal")
    if protocol == PDM_OUTPUT_PROTOCOL_VERSION:
        _object(data, (*fields, "pdm_parameters"), protocol)
        validate_fields(data["pdm_parameters"], continuous)
    elif protocol == MODEL_OUTPUT_PROTOCOL_VERSION:
        from nine_grid.decision_protocol import normalize_model_output as legacy
        return legacy(data)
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
    if decision["longitudinal"]["action"] == "L5":
        if supplied_goal is not None:
            raise ValueError("L5停车时local_goal必须为null")
    else:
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
