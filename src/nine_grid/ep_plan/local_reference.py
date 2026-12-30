"""车道拓扑和动作状态。输出实际道路中心线与终端区域，不生成换道路径。"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from ..geometry import (actor_shape, clean_polyline, project_polyline, sample_polyline, wrap_angle)
from .strategy import defaults

DEFAULTS = defaults()["local_reference"]


@dataclass
class LocalReferenceResult:
    road_center: np.ndarray
    revision: int
    diagnostics: dict


class LocalReferenceManager:
    """一个几何候选进入同一个 MPC；车道变换过程跨模型帧保持。"""

    def __init__(self, config):
        self.config = config
        self.p = {**DEFAULTS, **config.get("local_reference", {})}
        self.state = dict(phase="keep", revision=0, source_lane_id=None, target_lane_id=None,
                          return_lane_id=None, selected_source="navigation", started_at=None,
                          complete_since=None, last_completed_at=None, last_cancelled_at=None,
                          last_candidate_time=None, candidate_diagnostics=[], action=None)

    def export_state(self):
        """供原帧重放与求解失败回滚使用；不包含平台对象。"""
        return deepcopy(self.state)

    def import_state(self, state):
        self.state = deepcopy(state)

    # NAVSIM 的车道 ID 不编码 roadblock。复用平台对恢复段、邻道及导航后继的判定。
    from ..local_reference import LocalReferenceManager as _Native
    _segment = staticmethod(_Native._segment)
    _group = _Native._group
    _lane = _Native._lane
    _continuation = _Native._continuation
    _navigation_compatible = _Native._navigation_compatible

    def _lane_transition(self, scene, current, lanes):
        # 每个官方 anchor 独立启动，不延续相邻样本的变道状态。
        return {}

    @staticmethod
    def _shared_crossable(source, target, position):
        """按实际共边几何找权限，不依赖边界数组顺序。"""
        source_s = project_polyline(position, source.center)[0]
        a = sample_polyline(source.center, source_s)
        b = sample_polyline(target.center, project_polyline(a, target.center)[0])
        middle = Point((a+b)/2)
        for lane in (source, target):
            nearby = [edge for edge in lane.boundaries
                      if len(edge.get("points", [])) >= 2
                      and LineString(edge["points"]).distance(middle) <= .3]
            if not nearby or not all(edge.get("crossable") is True and
                                     "solid" not in str(edge.get("marking", "")).lower()
                                     for edge in nearby):
                return False
        return True

    def change_rejection(self, scene, source, target, lanes, side):
        """Map-only permission, shared by topology proposals and semantic validation."""
        if target is None:
            return "no_adjacent_lane"
        if not np.isfinite(target.width) or target.width < scene.ego.width:
            return "insufficient_lane_width"
        if target.id == source.id or target.id != getattr(source, side):
            return "not_adjacent"
        if scene.diagnostics.get("lane_map_complete") is False:
            return "unverified_lane_map"
        if side == "right" and not scene.rules.get("allow_right_lane_change", True):
            return "right_lane_change_not_permitted"
        ss, _, heading = project_polyline(scene.ego.position, source.center, heading=scene.ego.heading)
        origin = sample_polyline(source.center, ss)
        ts, _, tangent = project_polyline(origin, target.center)
        delta = sample_polyline(target.center, ts)-origin
        lateral = delta @ [-np.sin(heading), np.cos(heading)]
        if np.cos(tangent-heading) <= 0. or (lateral if side == "left" else -lateral) <= 0.:
            return "wrong_direction_or_side"
        if not self._shared_crossable(source, target, scene.ego.position):
            return "shared_boundary_not_crossable"
        if not self._navigation_compatible(scene, source, target, lanes):
            return "incompatible_navigation_branch"
        return None

    def _legal(self, scene, source, target, lanes):
        return self.change_rejection(scene, source, target, lanes, "left" if target.id == source.left else "right")

    def _navigation_change_needed(self, scene, source, target, lanes):
        """当前车道无法继续既定导航时，优先选择可接入的合法邻道。"""
        return (not self._navigation_compatible(scene,source,source,lanes)
                and self._navigation_compatible(scene,source,target,lanes))

    def _right_overtake_reason(self, scene, source, target, lanes, traffic=None):
        """限制绕过慢前车的右侧超车，不把普通右变道或归右一并禁止。"""
        if (target.id != source.right or scene.rules.get('allow_right_overtake', self.p['allow_right_overtake'])
                or self.state['return_lane_id']==target.id
                or self._navigation_change_needed(scene, source, target, lanes)):
            return None
        traffic = traffic if traffic is not None else self._traffic(scene, None, source, check_future=False)
        front = traffic['front']
        actor = next((obj for obj in scene.actors if front and obj.id == front['id']), None)
        desired = float(scene.rules.get('desired_speed', np.linalg.norm(scene.ego.velocity)))
        if (actor is not None and actor.kind in ('vehicle', 'bicycle')
                and front['speed_mps'] + self.p['minimum_gain_mps'] < desired
                and traffic['estimated_speed_mps'] < desired-1e-9):
            return '禁止为绕过本车道慢前车主动从右侧超车；此右换道非导航必需'
        return None

    def _traffic(self, scene, predictions, lane, check_future=True):
        """可见当前净距及 EKF 未来占道检查，仅决定候选是否值得求解。"""
        ego_s, _, heading = project_polyline(scene.ego.position, lane.center)
        tangent = np.array([np.cos(heading), np.sin(heading)])
        ego_speed = max(0., float(scene.ego.velocity @ tangent))
        desired = float(scene.rules.get("desired_speed", ego_speed))
        front = None; rear = None; rejection = None; predicted_gap = float("inf")
        lane_polygon = Polygon(lane.polygon)
        for actor in scene.actors:
            if not actor.visible:
                continue
            if not actor_shape(actor).intersects(lane_polygon):
                continue
            other_s = project_polyline(actor.position, lane.center, previous_s=ego_s,
                                      window=self.p["lookahead_m"]+self.p["rear_gap_m"])[0]
            projected_half = (abs(np.cos(actor.heading-heading))*actor.length
                              + abs(np.sin(actor.heading-heading))*actor.width)/2
            ego_half = (abs(np.cos(scene.ego.heading-heading))*scene.ego.length
                        + abs(np.sin(scene.ego.heading-heading))*scene.ego.width)/2
            gap = abs(other_s-ego_s)-projected_half-ego_half
            other_speed = max(0., float(actor.velocity @ tangent))
            item = {"id": actor.id, "gap_m": float(gap), "speed_mps": other_speed}
            if other_s >= ego_s:
                if front is None or gap < front["gap_m"]:
                    front = item
            else:
                item["closing_ttc_s"] = (gap/(other_speed-ego_speed)
                                         if other_speed > ego_speed+.01 else None)
                if rear is None or gap < rear["gap_m"]:
                    rear = item
        if front and front["gap_m"] < self.p["front_gap_m"]+self.p["front_headway_s"]*ego_speed:
            rejection = "目标车道前方净距不足"
        if rear and rear["gap_m"] < self.p["rear_gap_m"]+self.p["rear_closing_time_s"]*max(0., rear["speed_mps"]-ego_speed):
            rejection = "目标车道后方净距或追近时间不足"
        for actor in scene.actors:
            if not check_future or rejection is not None:
                break
            if not actor.visible or actor.id not in predictions.trajectories:
                continue
            trajectory = predictions.trajectories[actor.id]
            times = np.asarray(predictions.times[:len(trajectory)])
            mask = (times>.2) & (times<=self.p["prediction_check_s"])
            rows = np.asarray(trajectory)[mask]
            if not len(rows):
                continue
            other_s, lateral, tangent_heading = project_polyline(
                rows[:, :2], lane.center, previous_s=ego_s,
                window=self.p["lookahead_m"]+self.p["rear_gap_m"])
            angle = rows[:, 2]-tangent_heading
            if actor.kind == "pedestrian":
                half_long = np.full(len(rows), actor.radius or actor.width/2)
                half_lateral = half_long
            else:
                half_long = (abs(np.cos(angle))*actor.length+abs(np.sin(angle))*actor.width)/2
                half_lateral = (abs(np.cos(angle))*actor.width+abs(np.sin(angle))*actor.length)/2
            # 批量投影的包围投影只做保守筛选；真正车体交叠仍由同一MPC逐时验收。
            occupied = abs(lateral)<=lane.width/2+half_lateral
            signed_gap = other_s-(ego_s+ego_speed*times[mask])
            gaps = abs(signed_gap)-half_long-scene.ego.length/2
            if not occupied.any():
                continue
            predicted_gap = min(predicted_gap, float(np.min(gaps[occupied])))
            predicted_speed = np.maximum(0., rows[:, 3]*np.cos(angle))
            required = np.where(signed_gap>=0,
                                self.p["front_gap_m"]+self.p["front_headway_s"]*ego_speed,
                                self.p["rear_gap_m"]+self.p["rear_closing_time_s"]*np.maximum(0., predicted_speed-ego_speed))
            required = np.maximum(required, self.p["prediction_min_gap_m"])
            if np.any(occupied & (gaps<required)):
                rejection = rejection or "EKF预测目标车道间隙不足"
        if front:
            free_speed = min(desired, front["speed_mps"]+max(0., front["gap_m"]-self.p["front_gap_m"])/4.)
        else:
            free_speed = desired
        return {"front": front, "rear": rear, "estimated_speed_mps": float(free_speed),
                "predicted_min_gap_m": None if not np.isfinite(predicted_gap) else predicted_gap,
                "rejection": rejection}

    def _at_origin(self, scene, source, state):
        _, d, heading = project_polyline(scene.ego.position,source.center,heading=scene.ego.heading)
        lateral = float(scene.ego.velocity @ np.array([-np.sin(heading),np.cos(heading)]))
        return (source.id==state["source_lane_id"] and abs(d)<=self.p["abort_lateral_m"]
                and abs(lateral)<=self.p["complete_lateral_speed_mps"]
                and abs(float(wrap_angle(scene.ego.heading-heading)))<=self.p["complete_heading_rad"])

    def permissions(self, scene, source_id, rule_stop=None):
        """静态语义许可，动态间隙的可行性由逐时碰撞与让行约束判定。"""
        lanes = {lane.id:lane for lane in scene.lanes}
        source = lanes.get(source_id)
        state = {**self.state, **self._lane_transition(scene, source, lanes)}
        targets = {}
        active = state["phase"] in ("initiate", "hold")
        returning = active and state["action"] == "T6"
        origin = state["return_lane_id"] or scene.rules.get("return_lane_id")
        stopped = np.linalg.norm(scene.ego.velocity) <= self.config.get("quality", defaults()["quality"])["stopped_speed_mps"]
        front = None
        if source is not None:
            if source.width >= scene.ego.width:
                targets.update(T0=source.id, T3=source.id)
                if (active and state["target_lane_id"] != source.id and
                        not self._at_origin(scene,source,state)):
                    # 横向正在执行时不允许借T0或T3把目标瞬间改回原车道。
                    # 停车/保持仍可选择T0，沿用已经开始的合法通行车道。
                    targets.pop("T3")
                    if state["target_lane_id"] in lanes and not self._legal(
                            scene,source,lanes[state["target_lane_id"]],lanes):
                        targets["T0"]=state["target_lane_id"]
            front = self._traffic(scene,None,source,False)["front"]
            for key, codes in ((source.left, ("T1","T4")), (source.right, ("T2","T5"))):
                if key not in lanes or self._legal(scene,source,lanes[key],lanes):
                    continue
                if key == origin:
                    targets["T6"] = key
                repeat = (state.get("completed_direction") in codes and
                          state["target_lane_id"] == source.id and key != origin and
                          not self._navigation_change_needed(scene,source,lanes[key],lanes))
                if not repeat and (not active or key == state["target_lane_id"]):
                    targets.update(dict.fromkeys(codes,key))
            if active and state["target_lane_id"] == source.id and state["action"]:
                targets[state["action"]] = source.id
            if active and origin == source.id and (returning or not stopped):
                targets["T6"] = source.id
        blocker = next((a for a in scene.actors if front and a.id == front["id"] and
                        (a.kind == "static_obstacle" or np.linalg.norm(a.velocity) <=
                         self.config.get("quality", defaults()["quality"])["stopped_speed_mps"])), None)
        stop = rule_stop if rule_stop is not None else scene.rules.get("stop_s")
        right = scene.rules.get("allow_right_overtake", self.p["allow_right_overtake"])
        bypass = (scene.rules.get("allow_right_bypass", True) and blocker is not None and
                  blocker.kind in ("static_obstacle","vehicle","bicycle") and stop is None)
        facts = dict(targets=targets, phase=state["phase"], source_lane_id=source_id,
                     target_lane_id=state["target_lane_id"], return_lane_id=origin,
                     action=state["action"], return_in_motion=bool(returning and not stopped),
                     right_pass=bool(right or bypass), right_overtake=bool(right),
                     stationary_blocker=blocker.id if blocker else None,
                     stop_basis="rule" if stop is not None else ("blocker" if blocker else None),
                     stop_s=stop)
        return facts

    def _update_completion(self, scene, target):
        """同一套车身、朝向、横向速度及稳定时间检查，调用者在独立候选状态中推进。"""
        _, d, tangent = project_polyline(scene.ego.position, target.center)
        lateral_speed = abs(float(scene.ego.velocity @ np.array([-np.sin(tangent), np.cos(tangent)])))
        heading_error = abs(float(wrap_angle(scene.ego.heading-tangent)))
        # PDM可能选中目标车道内的偏移路径。仅对已执行候选使用它的横向落点，
        # 且必须确认整个车体已越过分界线。旧MPC仍按车道中心判断。
        lateral_error = abs(d)
        offset = self.state.get("executed_offset_m")
        if offset is not None:
            half_width = .5*(scene.ego.width*abs(np.cos(heading_error))
                             + scene.ego.length*abs(np.sin(heading_error)))
            if abs(d)+half_width <= target.width*.5+1.e-8:
                lateral_error = min(lateral_error,abs(d-offset))
            else:
                lateral_error = np.inf
        complete = (lateral_error<=self.p["complete_lateral_m"]
                    and heading_error<=self.p["complete_heading_rad"]
                    and lateral_speed<=self.p["complete_lateral_speed_mps"])
        if complete:
            if self.state["complete_since"] is None:
                self.state["complete_since"] = float(scene.time)
            if scene.time-self.state["complete_since"]>=self.p["complete_hold_s"]-1e-8:
                self.state["phase"] = "complete"
                self.state["last_completed_at"] = float(scene.time)
                self.state["completed_direction"] = self.state["action"]
                if self.state["action"] == "T6":
                    self.state["return_lane_id"] = None
        else:
            self.state["complete_since"] = None
        return complete

    def select(self, scene, predictions, answer=None, *, hazard=False):
        started = perf_counter()
        lanes = {lane.id: lane for lane in scene.lanes}
        current = self._lane(scene, lanes) if lanes else None
        candidates = []
        event = None
        if current is None:
            path = clean_polyline(scene.route).copy()
            return LocalReferenceResult(path, int(self.state["revision"]), {
                "phase": "keep", "maneuver_active": False, "source_lane_id": None,
                "target_lane_id": None, "selected_source": "navigation",
                "candidates": [],
                "selection_wall_s": perf_counter()-started})
        transition = self._lane_transition(scene, current, lanes)
        if transition:
            self.state.update(transition)
            event = "resume_navigation" if "phase" in transition else "lane_successor"
        # 并行换道经平台确认后，导航可能重建并加入新的出口连接。
        # 让同一 MPC 在该帧用新道路前馈融合移位初值，不沿用旧弯道控制。
        navigation_revision = scene.diagnostics.get("reference_revision")
        if navigation_revision is not None:
            if (self.state.get("navigation_revision", navigation_revision) != navigation_revision
                    and "revision" not in transition):
                self.state["revision"] += 1
            self.state["navigation_revision"] = navigation_revision
        phase = self.state["phase"]
        if phase in ("initiate", "hold"):
            target = lanes.get(self.state["target_lane_id"])
            source = lanes.get(self.state["source_lane_id"])
            if target is not None and source is not None:
                complete = self._update_completion(scene, target)
                if self.state["phase"] == "complete":
                    event = "complete"
                _, source_d, _ = project_polyline(scene.ego.position, source.center)
                traffic = self._traffic(scene, predictions, target)
                # 仅在尚未离开原车道中心附近时取消；已跨出的车体不能突然被拉回。
                keep_origin = (answer is not None and answer.target_lane_id==source.id
                               and answer.lateral_strategy in ("T0","T3") and self._at_origin(scene,source,self.state))
                if (not complete and abs(source_d)<=self.p["abort_lateral_m"] and
                        (keep_origin or hazard or (self.state["selected_source"] != "semantic"
                                                   and traffic["rejection"] is not None))):
                    self.state["phase"] = "cancel"
                    if self.state["action"]!="T6":
                        self.state["return_lane_id"]=None
                    self.state["target_lane_id"] = source.id
                    self.state["last_cancelled_at"] = float(scene.time)
                    self.state["revision"] = int(self.state["revision"])+1
                    event = "cancel"
                    candidates.append({"lane_id": target.id, **traffic})
                else:
                    if self.state["phase"] != "complete":
                        self.state["phase"] = "hold"
                    if self.state["phase"] == "complete":
                        if self.state["action"] == "T6":
                            self.state["return_lane_id"] = None
                    returning = (answer is not None and answer.lateral_strategy == "T6"
                                 and answer.target_lane_id != target.id)
                    if not returning:
                        return self._result(self._continuation(scene,target,lanes), candidates, started, event)
            else:
                self.state["phase"] = "cancel"
                self.state["last_cancelled_at"] = float(scene.time)
                self.state["revision"] = int(self.state["revision"])+1
                event = "cancel_map_changed"
        if answer is not None:
            target = lanes.get(answer.target_lane_id, current)
            if target.id != current.id or answer.lateral_strategy=="T6":
                self.state.update(phase="initiate",source_lane_id=current.id,target_lane_id=target.id,
                    return_lane_id=current.id if answer.lateral_strategy != "T6" else target.id,
                    selected_source="semantic", action=answer.lateral_strategy, started_at=float(scene.time),
                    complete_since=None,revision=self.state["revision"]+1)
                event = "initiate"
            elif event!="complete":
                if answer.lateral_strategy in ("T0","T3"):
                    self.state["completed_direction"]=None
                self.state.update(source_lane_id=current.id,target_lane_id=current.id,phase="keep",
                                  selected_source="semantic",action=answer.lateral_strategy)
            return self._result(self._continuation(scene,target,lanes), candidates, started, event)
        same_road=any(self._group(scene,current.id)==self._group(scene,key) for key in scene.route_lane_ids)
        path=self._continuation(scene,current,lanes) if same_road else scene.route
        selected = current
        chosen_source = "navigation"
        can_change = (self.state["last_completed_at"] is None
                      or scene.time-self.state["last_completed_at"]>=self.p["dwell_s"])
        can_change = can_change and (self.state.get("last_cancelled_at") is None
                                    or scene.time-self.state["last_cancelled_at"]>=self.p["dwell_s"])
        candidate_due = (self.state.get("last_candidate_time") is None
                         or scene.time-self.state["last_candidate_time"]>=self.p["candidate_period_s"]-1e-8)
        if can_change and candidate_due:
            self.state["last_candidate_time"] = float(scene.time)
            own_traffic = self._traffic(scene, predictions, current, check_future=False)
            candidates.append({"lane_id": current.id, "source": "keep", **own_traffic})
            best_gain = self.p["minimum_gain_mps"]
            selected_priority = 0
            for key in (current.left, current.right):
                if key not in lanes:
                    continue
                lane = lanes[key]
                reason = self._legal(scene, current, lane, lanes)
                navigation_required=self._navigation_change_needed(scene,current,lane,lanes)
                reason = reason or self._right_overtake_reason(scene, current, lane, lanes, own_traffic)
                traffic = (self._traffic(scene, predictions, lane) if reason is None else
                           {"front": None, "rear": None, "estimated_speed_mps": 0.,
                            "predicted_min_gap_m": None, "rejection": reason})
                gain = traffic["estimated_speed_mps"]-own_traffic["estimated_speed_mps"]
                # 无收益的返回不应被“超车收益”门槛卡住。安全等效时允许归右，
                # 无须先有左变道历史；但不能覆盖导航必需或更好的合法超车候选。
                keep_right = key == current.right and gain >= -1e-9
                priority = (3 if navigation_required else 2 if gain > self.p['minimum_gain_mps']+1e-9
                            else 1 if keep_right else 0)
                item = {"lane_id": key, "source": "base", **traffic, "gain_mps": float(gain),
                        "navigation_required":navigation_required, "keep_right": keep_right}
                item["rejection"] = reason or traffic["rejection"]
                preferred = priority > selected_priority or (priority == selected_priority == 2 and gain > best_gain+1e-9)
                if item["rejection"] is None and preferred:
                    selected = lane; path = self._continuation(scene,lane,lanes); best_gain = gain
                    selected_priority = priority
                    chosen_source = ("navigation_lane_change" if navigation_required else
                                     "base_keep_right" if priority == 1 else "base_lane_change")
                elif item["rejection"] is None and priority == 0:
                    item["rejection"] = "换道收益不足"
                candidates.append(item)
            self.state["candidate_diagnostics"] = deepcopy(candidates)
        elif can_change:
            candidates = deepcopy(self.state.get("candidate_diagnostics", []))
        if selected is not current:
            returning = (self.config.get('planner',{}).get('backend') in ('pdm','pdm_mpc')
                         and selected.id == self.state['return_lane_id'])
            action = "T6" if returning else ("T1" if selected.id==current.left else "T2")
            self.state.update(phase="initiate", source_lane_id=current.id,
                              target_lane_id=selected.id, return_lane_id=selected.id if returning else current.id,
                              action=action,
                              selected_source=chosen_source, started_at=float(scene.time),
                              complete_since=None, revision=int(self.state["revision"])+1)
            event = "initiate"
        else:
            if self.state["phase"] not in ("complete", "cancel"):
                self.state["phase"] = "keep"
            self.state.update(source_lane_id=current.id, target_lane_id=current.id,
                              selected_source=chosen_source)
            self.state["action"] = None
        return self._result(path, candidates, started, event)

    def _result(self, path, candidates, started, event):
        return LocalReferenceResult(np.asarray(path, float), int(self.state["revision"]), {
            "phase": self.state["phase"],
            "maneuver_active": self.state["phase"] in ("initiate", "hold"),
            "source_lane_id": self.state["source_lane_id"],
            "target_lane_id": self.state["target_lane_id"],
            "selected_source": self.state["selected_source"],
            "reference_geometry": "public_lane_center",
            "return_lane_id": self.state["return_lane_id"], "action": self.state["action"],
            "candidates": candidates,
            "candidate_evaluated_at": self.state.get("last_candidate_time"),
            "event": event, "selection_wall_s": perf_counter()-started})
