"""按公开车道拓扑枚举独立基础提案。每条参考线携带自己的待提交动作状态。"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .local_reference import LocalReferenceManager
from .geometry import clean_polyline

KEEP, LEFT, RIGHT = "KEEP_LANE", "CHANGE_LEFT", "CHANGE_RIGHT"


@dataclass
class LateralOptions:
    choices: dict = field(default_factory=dict)
    directions: dict = field(default_factory=dict)
    recovery: tuple | None = None

    @property
    def required_lane_id(self):
        return next((state["target_lane_id"] for _, state in self.choices.values()
                     if state["selected_source"] == "navigation_lane_change"), None)

    def reject(self, behavior, reason):
        self.directions[behavior].update(available=False, rejection_reason=reason, navigation_required=False)
        self.choices.pop(behavior, None)

    def recover(self):
        """正在执行的目标失效后，只恢复当前已确认车道，不以旧方向再查一次邻道。"""
        choice, state = self.recovery
        self.recovery = None
        self.choices[KEEP] = choice, state
        self.directions[KEEP] = dict(available=True, rejection_reason=None,
            source_lane_id=state["source_lane_id"], target_lane_id=state["target_lane_id"],
            phase="cancel", action=None, navigation_required=False, recovery="target_invalid")


def _continuation(scene, manager, target, lanes):
    """有向车道序列只允许原生纵向后继，绝不把横向图边拼成折线。"""
    nav = scene.diagnostics.get("nuplan_navigation", {})
    chain = nav.get("lane_continuations", {}).get(target.id)
    if chain:
        if chain[0] != target.id:
            raise ValueError("continuation_origin_mismatch")
        for a, b in zip(chain, chain[1:]):
            if (b not in lanes or b not in lanes[a].successors
                    or np.linalg.norm(lanes[a].center[-1]-lanes[b].center[0]) > 2.):
                raise ValueError("disconnected_native_successor")
    elif nav.get("lane_continuations") and target.id not in scene.route_lane_ids:
        raise ValueError("missing_native_continuation")
    # 同一车道ID可能出现在以后的一圈。相邻目标只沿它在本轮的纵向链延续。
    if chain and target.id != nav.get("source_lane_id"):
        road = clean_polyline(np.vstack([lanes[key].center for key in chain]))
    else:
        road = manager._continuation(scene, target, lanes)
    if not np.isfinite(road).all():
        raise ValueError("invalid_lane_center")
    return road


def lateral_options(scene, config, before):
    """只检查道路、导航和已执行动作。速度收益、交通间距和预测风险不决定横向权限。"""
    started = perf_counter()
    manager = LocalReferenceManager(config)
    manager.import_state(before)
    lanes = {lane.id: lane for lane in scene.lanes}
    current = manager._lane(scene, lanes)
    state = manager.state
    transition = manager._lane_transition(scene, current, lanes)
    state.update(transition)
    revision = scene.diagnostics.get("reference_revision")
    if revision is not None:
        if state.get("navigation_revision", revision) != revision and "revision" not in transition:
            state["revision"] += 1
        state["navigation_revision"] = revision
    completed = state.get("last_completed_at")
    if completed is not None and scene.time-completed >= manager.p["dwell_s"]:
        state["completed_direction"] = None

    result = LateralOptions()
    active = state["phase"] in ("initiate", "hold")
    source = lanes.get(state["source_lane_id"]) if active else current
    target = lanes.get(state["target_lane_id"]) if active else None
    event = None
    if active:
        if (target is None or source is None or current is None
                or current.id not in (source.id, target.id)):
            event = "cancel_map_changed"
        else:
            manager._observe_completion(scene, target)
            if state["phase"] == "complete":
                event = "complete"
                if state["action"] == "T6":
                    state["return_lane_id"] = None
                source = target
            elif (target.id not in (source.left, source.right)
                  or (current.id == source.id and manager._legal(scene, source, target, lanes))):
                event = "cancel_permission_changed"
            else:
                state["phase"] = "hold"
        if event and event.startswith("cancel"):
            source = current
            state.update(phase="cancel", last_cancelled_at=float(scene.time), return_lane_id=None,
                         complete_since=None, action=None, revision=state["revision"]+1)
        active = state["phase"] == "hold"

    identity = source.id if source is not None else None
    origin = state["return_lane_id"] or scene.rules.get("return_lane_id")
    if active:
        try:
            road = _continuation(scene, manager, current, lanes)
        except (ValueError, KeyError):
            # A stale neighbor chain must not replace the verified source chart.
            road = clean_polyline(scene.route if current.id in scene.route_lane_ids else current.center)
        recovery = LocalReferenceManager(config)
        recovery.import_state(state)
        recovery.state.update(phase="cancel", source_lane_id=current.id, target_lane_id=current.id,
            revision=state["revision"]+1, last_cancelled_at=float(scene.time), action=None,
            return_lane_id=None, selected_source="navigation", started_at=None, complete_since=None)
        choice = recovery._result(road, [], started, "cancel_invalid_target")
        choice.diagnostics["lateral_behavior"] = KEEP
        result.recovery = choice, recovery.export_state()
    for behavior, key in ((KEEP, identity), (LEFT, source.left if source else None),
                          (RIGHT, source.right if source else None)):
        info = dict(available=True, source_lane_id=identity, target_lane_id=key, rejection_reason=None)
        result.directions[behavior] = info
        lane = lanes.get(key)
        candidate = manager.export_state()
        action_event = event
        if source is None or lane is None:
            result.reject(behavior, "no_current_lane" if source is None else "no_adjacent_lane")
            continue
        # A narrow connector's median width can understate its usable junction
        # area. Keep the sole navigation chart and score its actual body sweep.
        if ((not np.isfinite(lane.width) or lane.width < scene.ego.width)
                and not (behavior == KEEP and lane.id in scene.route_lane_ids)):
            result.reject(behavior, "insufficient_lane_width")
            continue
        if behavior == KEEP:
            if active:
                # 未离开源车道时允许安全中止。经过中线后不因最近车道切换而反向重启。
                if current.id != source.id or not (manager._at_origin(scene, source, state)
                                                    or scene.rules.get("hazard_changed")):
                    result.reject(behavior, "maneuver_in_progress")
                    continue
                candidate.update(phase="cancel", last_cancelled_at=float(scene.time),
                                 return_lane_id=origin if state["action"] == "T6" else None,
                                 revision=state["revision"]+1)
                action_event = "cancel"
            elif not event:
                candidate["phase"] = "keep"
            candidate.update(source_lane_id=identity, target_lane_id=identity,
                             selected_source="navigation", action=None, started_at=None, complete_since=None)
        elif active:
            if key != target.id:
                result.reject(behavior, "maneuver_in_progress")
                continue
            action_event = "hold"
        else:
            if event:
                result.reject(behavior, event)
                continue
            reason = manager._legal(scene, source, lane, lanes)
            if reason:
                result.reject(behavior, reason)
                continue
            required = manager._navigation_change_needed(scene, source, lane, lanes)
            returning = key == origin
            same_direction = ("T1", "T4") if behavior == LEFT else ("T2", "T5")
            if state.get("completed_direction") in same_direction and not (returning or required):
                result.reject(behavior, "completed_direction_dwell")
                continue
            action = "T6" if returning else ("T1" if behavior == LEFT else "T2")
            candidate.update(phase="initiate", source_lane_id=identity, target_lane_id=key,
                             selected_source="navigation_lane_change" if required else "base_lane_change",
                             action=action, started_at=float(scene.time), complete_since=None,
                             return_lane_id=key if returning else identity, revision=state["revision"]+1)
            action_event = "initiate"
        try:
            road = _continuation(scene, manager, lane, lanes)
        except (ValueError, KeyError) as exc:
            result.reject(behavior, str(exc))
            continue
        # _result只打包当前候选的状态。试算不得改变公共规划器的状态。
        manager.state = candidate
        selection = manager._result(road, [], started, action_event)
        manager.state = state
        selection.diagnostics["lateral_behavior"] = behavior
        info.update(action=candidate["action"], phase=candidate["phase"],
                    navigation_required=candidate["selected_source"] == "navigation_lane_change")
        chain = scene.diagnostics.get("nuplan_navigation", {}).get("lane_continuations", {}).get(key)
        info["reference_lane_ids"] = list(chain or (scene.route_lane_ids if key in scene.route_lane_ids else [key]))
        if behavior != KEEP:
            info["permission_source"] = sorted({e.get("permission_source", "map")
                                                for e in source.boundaries if e.get("crossable")})
        result.choices[behavior] = selection, candidate
    return result
