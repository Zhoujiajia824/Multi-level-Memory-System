"""把 PDM 离散决策或连续反思绑定到原帧的车道、对象和物理参数。"""
from __future__ import annotations

from copy import deepcopy
import math

from .strategy import defaults, rejection


_SHARED = ("centerline", "lateral_offset_m", "speed_fraction", "leading_agent")
DISCRETE = _SHARED + ("following_profile", "speed_cap_profile", "dynamics_profile")
CONTINUOUS = _SHARED + ("headway_s", "min_gap_m", "speed_cap_mps",
                        "acceleration_mps2", "deceleration_mps2")
_BOUND_FIELDS = ("speed_fraction", "headway_s", "min_gap_m", "acceleration_mps2", "deceleration_mps2")
_TEXT_FIELDS = {"centerline", "leading_agent", "following_profile", "speed_cap_profile", "dynamics_profile"}


def default_pdm_parameters():
    return deepcopy(defaults()["pdm"])


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _within(value, bounds):
    return _finite(value) and bounds[0] <= value <= bounds[1]


def validate_pdm_parameters(config):
    """检查协议的档位、连续范围和默认候选，不改变物理约束配置。"""
    p = config.get("pdm")
    if not isinstance(p, dict) or p.get("reflection_parameter_mode") not in ("discrete", "continuous"):
        raise ValueError("pdm.reflection_parameter_mode 必须为 discrete 或 continuous")
    bounds = p.get("continuous_bounds")
    if not isinstance(bounds, dict) or set(bounds) != set(_BOUND_FIELDS):
        raise ValueError("PDM 连续参数边界字段不完整或未知")
    for field, limits in bounds.items():
        if (not isinstance(limits, list) or len(limits) != 2 or not all(map(_finite, limits))
                or not 0 < limits[0] < limits[1] or (field == "speed_fraction" and limits[1] > 1)):
            raise ValueError("PDM 连续参数范围错误 " + field)
    for key, required in (("offsets_m", 0.), ("speed_fractions", 1.)):
        values = p.get(key)
        if (not isinstance(values, list) or len(values) > 5 or not all(map(_finite, values))
                or sorted(set(values)) != values or required not in values):
            raise ValueError("PDM 档位最多五项，须递增、唯一且包含默认值 " + key)
    if any(abs(round(value, 2) - value) > 1e-9 for value in p["offsets_m"]):
        raise ValueError("PDM 离散偏移量精度应为厘米")
    if not all(_within(v, bounds["speed_fraction"]) for v in p["speed_fractions"]):
        raise ValueError("PDM 速度比例档位超出范围")
    for name, prefix, fields in (("following_profiles", "F", ("headway_s", "min_gap_m")),
                                 ("dynamics_profiles", "D", ("acceleration_mps2", "deceleration_mps2"))):
        table = p.get(name)
        if not isinstance(table, dict) or set(table) != {prefix+str(i) for i in range(5)}:
            raise ValueError("PDM 档位缺失或编号错误 " + name)
        for code, row in table.items():
            if (not isinstance(row, list) or len(row) != 2 or
                    any(not _within(value, bounds[key]) for key, value in zip(fields, row))):
                raise ValueError("PDM 档位未提供合法参数对 " + code)
    caps = p.get("speed_cap_profiles")
    if (not isinstance(caps, dict) or set(caps) != {"V0", "V1", "V2", "V3"}
            or any(not _finite(v) or not 0 < v <= 1 for v in caps.values())):
        raise ValueError("PDM 速度上限档位缺失或非法")


def continuous_mode(config, source):
    return source == "reflection" and config["pdm"]["reflection_parameter_mode"] == "continuous"


def validate_fields(params, continuous):
    fields = CONTINUOUS if continuous else DISCRETE
    if not isinstance(params, dict) or set(params) != set(fields):
        raise ValueError("pdm_parameters 必须且仅包含 " + "、".join(fields))
    for field in fields:
        value = params[field]
        if field in _TEXT_FIELDS:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"pdm_parameters.{field} 应为非空字符串")
        elif not _finite(value):
            raise ValueError(f"pdm_parameters.{field} 必须为有限数值")


def offset_limit(scene, lane):
    """车道法向上的车身中心偏移上界。曲线和实体越界另按实际推出状态评价。"""
    return max(0., float(lane.width - scene.ego.width) / 2.)


def registered_path_mode(scene):
    """规划视图持有时序，模型视图只接收本帧实际选路模式。"""
    diagnostic = scene.diagnostics
    if "registered_path_mode" in diagnostic:
        return diagnostic["registered_path_mode"]
    if "borrow_timing" in diagnostic:
        return "timed"
    return "recovery" if diagnostic.get("borrow_recovery") else None


def through_allowed(scene):
    borrow = scene.diagnostics.get("interplan_borrowing") or {}
    return bool(registered_path_mode(scene) == "timed" and borrow.get("gap_accepted")
                and borrow.get("normal_through_allowed") is not False
                and not any(borrow.get(key) for key in ("early_return", "recovery_only", "aborted_before_obstacle")))


def effective_permissions(scene, facts):
    """注册路径已包含借出和归道，不能再叠加一次横向动作。"""
    if not registered_path_mode(scene):
        return facts
    stable = scene.diagnostics.get("stable_navigation_lane_id", scene.ego.lane_id)
    targets = {"T0": stable} if stable is not None and facts["targets"].get("T0") == stable else {}
    facts = dict(facts, targets=targets)
    # 已获准绕行的同一障碍不能单独维持停车。保留规则停车、新障碍和恢复阶段的依据。
    borrow = scene.diagnostics.get("interplan_borrowing") or {}
    if (through_allowed(scene) and facts["stop_basis"] == "blocker" and not scene.rules.get("must_wait")
            and facts["stationary_blocker"] in borrow.get("obstacle_ids", ())):
        facts["stop_basis"] = None
    return facts


def _desired_speed(scene, config):
    desired = scene.rules.get("desired_speed")
    if desired == 0 and scene.diagnostics.get('route_association', {}).get('goal_exit_pending_official_check'):
        return 0.
    if desired is None:
        desired = config.get("scenarios", {}).get(scene.scenario, {}).get("desired_speed_mps")
    if desired is None or not math.isfinite(desired) or desired <= 0:
        raise ValueError("PDM 缺少有效的场景目标速度")
    return float(desired)


def default_parameters(scene, config, centerline="CURRENT"):
    p = config["pdm"]
    headway, gap = p["following_profiles"]["F1"]
    accel, decel = p["dynamics_profiles"]["D1"]
    return dict(centerline=centerline, lateral_offset_m=0., speed_fraction=1.,
                headway_s=headway, min_gap_m=gap, leading_agent="AUTO",
                speed_cap_mps=_desired_speed(scene, config),
                acceleration_mps2=accel, deceleration_mps2=decel)


def _legal_speed(scene, config, lane):
    limits = [value for value in (scene.rules.get("speed_limit"), lane.speed_limit)
              if value is not None and math.isfinite(value) and value > 0]
    if registered_path_mode(scene) == "timed":
        # bind_road已将借道限速合入本帧目标速度。
        limits.append(_desired_speed(scene, config))
    return float(min(config["mpc"]["maximum_speed_mps"], min(limits) if limits else _desired_speed(scene, config)))


def _centerlines(scene, facts, lateral):
    """编号绑定本次已许可的实际目标车道，不由生成器再执行一次向左/右查找。"""
    target = facts["targets"][lateral]
    if registered_path_mode(scene):
        return ["ROUTE"]
    if lateral == "T6":
        return ["RETURN"]
    if lateral in ("T1", "T4"):
        return ["LEFT"]
    if lateral in ("T2", "T5"):
        return ["RIGHT"]
    if target != facts["source_lane_id"]:
        # 已经开始的变道可由 T0 继续，不能用 CURRENT 强行回到旧车道。
        source = next((lane for lane in scene.lanes if lane.id == facts["source_lane_id"]), None)
        if source is not None and target in (source.left, source.right):
            return ["LEFT" if target == source.left else "RIGHT"]
        return []
    return ["CURRENT", "ROUTE"] if target in scene.route_lane_ids else ["CURRENT"]


def _lead_options(scene, config):
    """基础车道对象总是可选，范围外对象只有经有序关注扩展才能进入规划。"""
    from nine_grid.perception_scope import perception_scene
    _, scope = perception_scene(scene, config)
    policy = config["planning_objects"]
    expandable = (policy["include_attention"] and config["semantic_modules"]["attention"]
                  and policy["max_attention_objects"] > 0)
    return scope["lane_scope_ids"], scope["outside_lane_ids"] if expandable else []


def pdm_options(scene, reference, config, continuous=False):
    """提示词与实际解析共同使用冻结车道权限和配置。"""
    p = config["pdm"]
    facts = effective_permissions(scene, reference["permissions"])
    lanes = {lane.id: lane for lane in scene.lanes}
    actions = sorted({t for _, t in reference["allowed_pairs"] if t in facts["targets"]})
    centers, by_lane = {}, {}
    for action in actions:
        target = facts["targets"][action]
        if target not in lanes:
            continue
        lane = lanes[target]
        centers[action] = _centerlines(scene, facts, action)
        limit = 0. if registered_path_mode(scene) else offset_limit(scene, lane)
        if continuous:
            bound = math.floor(limit * 100 + 1e-9) / 100
            by_lane[target] = dict(lateral_offset_m=[-bound, bound],
                                   speed_cap_max_mps=math.floor(_legal_speed(scene, config, lane) * 100) / 100)
        else:
            by_lane[target] = dict(lateral_offset_m=[v for v in p["offsets_m"] if abs(v) <= limit + 1e-9])
    direct, extra = _lead_options(scene, config)
    options = dict(centerline=centers, by_lane=by_lane, leading_agent=["AUTO", *direct],
                   leading_if_attended=extra)
    if continuous:
        options.update(ranges=p["continuous_bounds"], zero_cap_allowed=bool(facts["stop_basis"]))
    else:
        desired = _desired_speed(scene, config)
        options.update(speed_fraction=p["speed_fractions"], following_profile=p["following_profiles"],
                       dynamics_profile=p["dynamics_profiles"],
                       speed_cap_profile={"AUTO": desired, **{k: desired * v for k, v in p["speed_cap_profiles"].items()}})
    return options


def resolve_parameters(scene, config, params, continuous):
    validate_fields(params, continuous)
    p = config["pdm"]
    if continuous:
        return dict(params)
    for key, table in (("following_profile", "following_profiles"), ("dynamics_profile", "dynamics_profiles"),
                       ("speed_cap_profile", "speed_cap_profiles")):
        code = params[key]
        if code not in p[table] and not (key == "speed_cap_profile" and code == "AUTO"):
            raise ValueError(f"pdm_parameters.{key} 非法档位 {code}")
    if params["lateral_offset_m"] not in p["offsets_m"] or params["speed_fraction"] not in p["speed_fractions"]:
        raise ValueError("pdm_parameters 横向偏移或速度比例不在离散档位中")
    headway, gap = p["following_profiles"][params["following_profile"]]
    accel, decel = p["dynamics_profiles"][params["dynamics_profile"]]
    cap = _desired_speed(scene, config) * p["speed_cap_profiles"].get(params["speed_cap_profile"], 1.)
    return dict(**{key: params[key] for key in _SHARED}, headway_s=headway, min_gap_m=gap, speed_cap_mps=cap,
                acceleration_mps2=accel, deceleration_mps2=decel)


def validate_live_pdm(scene, config, answer, facts=None):
    """首次解析和后续周期均重验权限，复用绑定的目标与参数，不平移原帧引导点。"""
    p = config["pdm"]
    params = answer.pdm_parameters
    validate_fields(params, True)
    if facts is None:
        from .local_reference import LocalReferenceManager
        manager = LocalReferenceManager(config)
        if "maneuver_state" in scene.diagnostics:
            manager.import_state(scene.diagnostics["maneuver_state"])
        lane = manager._lane(scene, {lane.id: lane for lane in scene.lanes})
        facts = manager.permissions(scene, lane.id if lane else scene.ego.lane_id,
                                    scene.diagnostics.get("derived_stop_s"))
    facts = effective_permissions(scene, facts)
    lateral = answer.lateral_strategy
    reason = rejection(config["strategy"]["compatibility_matrix"], answer.longitudinal_strategy, lateral, facts)
    if reason:
        raise ValueError(reason)
    target = facts["targets"][lateral]
    lane = next((lane for lane in scene.lanes if lane.id == target), None)
    if not lane or target != answer.target_lane_id or params["centerline"] not in _centerlines(scene, facts, lateral):
        raise ValueError("pdm_parameters.centerline 与动作、当前道路许可或目标车道不符")
    offset = params["lateral_offset_m"]
    if registered_path_mode(scene) and offset != 0:
        raise ValueError("注册路径的pdm_parameters.lateral_offset_m必须为0")
    if abs(offset) > offset_limit(scene, lane) + 1e-9 or abs(round(offset, 2) - offset) > 1e-9:
        raise ValueError("pdm_parameters.lateral_offset_m 超出车身可用横向范围或厘米精度")
    for field, limits in p["continuous_bounds"].items():
        if not _within(params[field], limits):
            raise ValueError(f"pdm_parameters.{field} 超出约定范围 {limits}")
    cap = params["speed_cap_mps"]
    if cap < 0 or (cap == 0 and not (facts["stop_basis"] and answer.longitudinal_strategy == "L5")):
        raise ValueError("pdm_parameters.speed_cap_mps 不得为负，零上限须有停车依据并选择L5")
    if continuous_mode(config, answer.source):
        if cap > _legal_speed(scene, config, lane) + 1e-9:
            raise ValueError("pdm_parameters.speed_cap_mps 超出当前合法限速")
    elif offset not in p["offsets_m"] or params["speed_fraction"] not in p["speed_fractions"]:
        raise ValueError("pdm_parameters 横向偏移或速度比例不在离散档位中")
    lead = params["leading_agent"]
    if lead != "AUTO":
        direct, extra = _lead_options(scene, config)
        ranked = sorted(answer.attention, key=lambda item: item["rank"])
        expanded = [item["id"] for item in ranked if item["id"] in extra]
        if lead not in direct and lead not in expanded[:config["planning_objects"]["max_attention_objects"]]:
            raise ValueError("pdm_parameters.leading_agent 不属于当前有效规划对象")
