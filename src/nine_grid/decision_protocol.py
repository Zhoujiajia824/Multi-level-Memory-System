"""模型四部分回答与旧经验存储之间的显式兼容层；不改变控制或目标语义。"""
from __future__ import annotations

import math

from .contracts import MODEL_OUTPUT_PROTOCOL_VERSION

from .strategy import LATERAL as LATERAL_ACTIONS, LONGITUDINAL as LONGITUDINAL_ACTIONS


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label}必须且仅包含 " + "、".join(keys))


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}必须为非空字符串")


def normalize_model_output(data):
    """在线只接受3.0，已有经验独立按存储协议读取。"""
    if not isinstance(data, dict):
        raise ValueError("回答必须为JSON对象")
    modern = set(data) == {"scene", "decision", "attention", "local_goal"}
    if not modern:
        raise ValueError("driving-decision-3.0要求四个顶层字段")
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
    # 仅供旧经验契约及GoalManager使用的投影。完整四部分另存ModelAnswer.model_output。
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
    return attention, goal, explanation, MODEL_OUTPUT_PROTOCOL_VERSION
