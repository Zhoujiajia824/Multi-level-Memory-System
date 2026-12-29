"""单次规划阶段择优。跨反思阶段的同分保留首轮，由运行器处理。"""
from __future__ import annotations

import math


def _criteria(report):
    m = report.metrics
    first_contact = m.get("first_collision_s")
    gap = m.get("min_clearance_m")
    # 全零时先避碰，无法避碰时推迟首次接触并减少冲突。连续性只在风险相同时比较。
    return {
        "collision": bool(report.collision),
        "later_contact": -first_contact if first_contact is not None else 0.,
        "collision_samples": m.get("collision_samples", 0),
        "violations": sum(not val for val in m.get("gates", {}).values()),
        "violation_severity": m.get("violation_severity", 0.),
        "ttc_risk": bool(report.precollision),
        "borrowing_clock": m.get("borrowing_clock_excess", 0.),
        "navigation": m.get("navigation_error_m", 0.),
        "continuity": m.get("continuity_cost", 0.),
        "clearance": -gap if gap is not None else -math.inf,
        "progress": -m.get("progress_m", 0.),
        "control_rate": m.get("control_rate_cost", 0.),
    }


def selection_details(plans, reports, config):
    """先确定最高分，再从容差内择优，防止逐项比较累积误差。"""
    if len(plans) != len(reports):
        raise ValueError("轨迹与评分数量不一致")
    valid = [i for i, (p, r) in enumerate(zip(plans, reports))
             if p.valid and r.valid and p.frame_id == r.frame_id and p.version == r.version
             and r.time is not None and abs(p.time-r.time) <= 1e-8
             and r.score is not None and math.isfinite(r.score) and 0. <= r.score <= 1.]
    if not valid:
        return dict(index=None, reason="no_valid_score", all_zero=False, valid_count=0)
    top = max(reports[i].score for i in valid)
    tol = config["pdm"]["score_tolerance"]
    # 实际违规产生的零分不能用同分容差覆盖严格正分。
    pool = [i for i in valid if top-reports[i].score <= tol and (not top or reports[i].score > 0.)]
    result = dict(all_zero=top == 0., valid_count=len(valid), tied_count=len(pool), top_score=top)
    reason = "score"
    if len(pool) > 1:
        keys = {i: _criteria(reports[i]) for i in pool}
        for reason in keys[pool[0]]:
            minimum = min(keys[i][reason] for i in pool)
            pool = [i for i in pool if keys[i][reason] <= minimum + 1e-9]
            if len(pool) == 1:
                break
        else:
            # 调用方按基础、语义、优化及各自候选编号的稳定顺序传入。
            reason = "stable_order"
    return dict(result, index=pool[0], reason=reason)


def best(plans, reports, config):
    return selection_details(plans, reports, config)["index"]
