"""EP-Plan语义动作。只选择经过配置验证的参数，不接受模型数值覆盖。"""
import json
import math
from functools import lru_cache
from pathlib import Path

LONGITUDINAL = tuple(f"L{i}" for i in range(7))
LATERAL = tuple(f"T{i}" for i in range(7))
LONG_FIELDS = ("r_v", "a_pref", "b_pref", "headway", "w_speed", "w_acceleration",
               "w_jerk", "w_progress", "lambda_s")
LAT_FIELDS = ("w_heading", "w_steering", "w_steering_rate", "w_terminal_heading",
              "w_terminal_band", "lambda_d", "goal_preview_s")


@lru_cache(maxsize=1)
def defaults():
    # 对独立的几何/离线接口也只用同一份参数源。
    return json.loads((Path(__file__).resolve().parents[2]/"config/parameters.json").read_text("utf8"))


def validate_strategy(settings):
    for name, codes, fields in (("longitudinal", LONGITUDINAL, LONG_FIELDS),
                                ("lateral", LATERAL, LAT_FIELDS)):
        section = settings.get(name)
        if not isinstance(section, dict) or set(section) != set(codes):
            raise ValueError("策略编号缺失或非法 "+name)
        for code, row in section.items():
            if (not isinstance(row, list) or len(row) != len(fields) or
                    any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in row)):
                raise ValueError("策略参数维度或数值错误 "+code)
            for key, value in zip(fields, row):
                if key in ("headway", "b_pref", "goal_preview_s") and not value:
                    raise ValueError("策略参数必须为正 "+key)
    m = settings.get("compatibility_matrix")
    if (not isinstance(m, list) or len(m) != len(LONGITUDINAL) or
            any(not isinstance(row, list) or len(row) != len(LATERAL) or
                any(type(x) is not int or x not in (0, 1, 2) for x in row) for row in m)):
        raise ValueError("策略兼容矩阵必须是7×7且值为0、1、2")


def profile(config, longitudinal, lateral):
    settings = config.get("strategy") or defaults()["strategy"]
    if (len(settings["longitudinal"][longitudinal])!=len(LONG_FIELDS)
            or len(settings["lateral"][lateral])!=len(LAT_FIELDS)):
        raise ValueError("策略参数维度不匹配")
    return dict(longitudinal=longitudinal, lateral=lateral,
                **dict(zip(LONG_FIELDS, settings["longitudinal"][longitudinal])),
                **dict(zip(LAT_FIELDS, settings["lateral"][lateral])))


def rejection(matrix, longitudinal, lateral, facts):
    if longitudinal not in LONGITUDINAL or lateral not in LATERAL:
        return "未知驾驶策略编号"
    cell = matrix[LONGITUDINAL.index(longitudinal)][LATERAL.index(lateral)]
    if not cell:
        return "矩阵禁止主动发起该组合"
    if lateral not in facts["targets"]:
        return "目标车道不存在、不可跨越、与导航不相容或无合法归道目标"
    if longitudinal == "L5" and not facts["stop_basis"]:
        return "缺少当前有效停车依据"
    if cell == 2:
        if lateral == "T5" and not facts["right_pass"]:
            return "未获右侧超越许可且没有合法静止障碍绕行条件"
        if longitudinal == "L5" and not facts["return_in_motion"]:
            return "停车时只允许完成已经开始且尚在运动的归道"
        # L2的起步及L4/L6的减速不需要先满足速度、间隙或等待时长。
        # T6的原车道和跨线许可由targets验证，冲突空间交给同帧MPC。
    return None


def allowed_pairs(matrix, facts):
    return [[l, t] for l in LONGITUDINAL for t in LATERAL if not rejection(matrix, l, t, facts)]
