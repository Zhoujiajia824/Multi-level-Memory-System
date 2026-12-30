"""车道拓扑和动作状态。输出实际道路中心线与终端区域，不生成换道路径。"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter
import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .geometry import (actor_shape, clean_polyline, polyline_lengths,
                       project_polyline, sample_polyline, wrap_angle)
from .navigation_connections import confirmed_navigation_connections
from .perception_scope import observed_mobile_obstacle
from .strategy import defaults
from .lane_roles import borrow_navigation_source, _connection, _join, _join_navigation_connection
from . import pdm_borrow

DEFAULTS = defaults()["local_reference"]


def crossable_marking(edge):
    return (edge.get("crossable") is True and
            not any(tag in str(edge.get("kind", "")).lower()
                    for tag in ("solid", "virtual", "curb", "grass", "transition")))


def _stationary_blocker(scene, actor, stopped_speed):
    # Match the predictor: an ordinary prop keeps its footprint even when
    # the physics engine reports settling motion. Animals stay dynamic.
    if actor.kind == "static_obstacle":
        return not observed_mobile_obstacle(scene, actor)
    return np.linalg.norm(actor.velocity) <= stopped_speed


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

    @staticmethod
    def _segment(lane_id):
        parts = str(lane_id).rsplit("|", 1)
        return parts[0] if len(parts) == 2 else str(lane_id)

    def _lane(self, scene, lanes):
        home = borrow_navigation_source(scene)
        if home:
            return lanes[home["source_lane_id"]]
        # 已完成换道时优先使用实际几何所在车道，不等待平台稳定标签更新。
        def distance(lane):
            if lane is None:return None
            s, d, heading = project_polyline(scene.ego.position, lane.center,
                                             heading=scene.ego.heading)
            if abs(float(wrap_angle(heading-scene.ego.heading))) > .7:
                return None
            if Polygon(lane.polygon).buffer(.01).covers(Point(scene.ego.position)):
                return abs(d)
            return None
        # 与原优先级等价的快速路径：有效的公开关联已能决定身份时，
        # 不再为每0.1秒控制扫描全图所有重叠车道。
        known=(scene.ego.lane_id,scene.diagnostics.get('stable_navigation_lane_id'))
        for key in known:
            lane=lanes.get(key)
            if distance(lane) is not None:
                # 路口多条连接车道覆盖同一点时，平台最近lane标签可能落到
                # 直行分支。只有非平行邻道重叠才按公开已知导航消歧，不能把
                # 正常完成的平行换道拉回旧车道。
                if key not in scene.route_lane_ids:
                    parallel=any(candidate.id in scene.route_lane_ids and
                        (candidate.id in (lane.left,lane.right) or lane.id in (candidate.left,candidate.right))
                        for candidate in lanes.values())
                    if not parallel:
                        route_choices=[(distance(candidate),candidate) for candidate in lanes.values()
                                       if candidate.id in scene.route_lane_ids and distance(candidate) is not None]
                        if route_choices:return min(route_choices,key=lambda item:(item[0],item[1].id))[1]
                return lane
        candidates=[]
        for lane in lanes.values():
            if lane.id in known:continue
            value=distance(lane)
            if value is not None:candidates.append((value,lane))
        if candidates:
            # 路口的不同分支可能几何重叠；公开的当前车道关联优先于横距微差。
            # 已完成换道的车体不再被旧车道覆盖时，自然使用实际目标车道。
            on_route=[item for item in candidates if item[1].id in scene.route_lane_ids]
            if on_route:return min(on_route,key=lambda item:item[0])[1]
            return min(candidates, key=lambda item: item[0])[1]
        return lanes.get(scene.ego.lane_id)

    def _successor(self, lane, segment, lanes):
        """在导航指定的下一道路内，按端点和切向匹配相接的原生车道。"""
        if lane is None:
            return None
        choices = [lanes[key] for key in lane.successors
                   if key in lanes and self._segment(key) == segment
                   and _connection(lane.center, lanes[key].center) is not None]
        if not choices:
            return None
        end_heading = project_polyline(lane.center[-1], lane.center)[2]
        def cost(candidate):
            start_heading = project_polyline(candidate.center[0], candidate.center)[2]
            return (np.linalg.norm(lane.center[-1]-candidate.center[0])
                    + 5*abs(float(wrap_angle(start_heading-end_heading))))
        return min(choices, key=cost)

    def _lane_transition(self, scene, current, lanes):
        """跨路段平移正在执行的动作和归道身份。只读预览，选定规划时再提交。"""
        state = self.state
        active = state["phase"] in ("initiate", "hold")
        if current is None or not (active or state["return_lane_id"]):
            return {}
        target = lanes.get(state["target_lane_id"])
        segment = self._segment(current.id)
        if target is None or self._segment(target.id) == segment:
            return {}
        # 最近车道在出口重叠区可能短暂跳到继续绕行的支路。只接受有序
        # 导航的下一段，或导航刚随变道重建且首段就是原车道的真实后继。
        route = [self._segment(key) for key in scene.route_lane_ids]
        if segment not in route:
            return {}
        index = route.index(segment)
        previous = self._segment(target.id)
        if (index and route[index-1] != previous) or (not index and previous in route):
            return {}

        def follow(key):
            lane = lanes.get(key)
            if lane is None:
                return None
            # 非相接端点只能沿核验过的导航连接更新身份，不能直接拼直线。
            if (key, current.id) in confirmed_navigation_connections(scene):
                return current
            return self._successor(lane, segment, lanes)

        dest = follow(target.id)
        start = follow(state["source_lane_id"])
        if current is not start and current is not dest:
            return {}
        origin = follow(state["return_lane_id"])
        if not active:
            return dict(source_lane_id=current.id, target_lane_id=current.id,
                        return_lane_id=origin.id if origin and origin is not current else None)
        if dest is None or start is None or start is dest:
            # 已进入唯一实际后继，旧横向目标已不存在。交回导航，不记为
            # 持续对中完成，也不允许在出口重新向旧环道归道。
            return dict(phase="keep", source_lane_id=current.id, target_lane_id=current.id,
                        return_lane_id=None, action=None, selected_source="navigation",
                        started_at=None, complete_since=None, completed_direction=None,
                        revision=state["revision"]+1)
        return dict(source_lane_id=start.id, target_lane_id=dest.id,
                    return_lane_id=origin.id if origin is not None else None,
                    revision=state["revision"]+1)

    def _continuation(self, scene, lane, lanes, *, trace=None, distance=None):
        """只沿有序导航分支。过渡验收通过trace复用同一后继选择及已核实连接。"""
        if trace is not None:
            trace.append((lane, None))
        if lane.id not in scene.route_lane_ids and pdm_borrow.opposing(scene, lane):
            return pdm_borrow.forward_chart(scene, lane, self.p["lookahead_m"])
        # Use native centers even when the navigation polyline is off-center.
        # Only an explicitly verified connector may span a discontinuous seam.
        path = clean_polyline(lane.center).copy()
        ordered = scene.route_lane_ids
        own_segment = self._segment(lane.id)
        index = (ordered.index(lane.id) if lane.id in ordered else
                 next((i for i,key in enumerate(ordered) if self._segment(key)==own_segment), None))
        if index is None or index == len(ordered)-1:
            return path
        # Fail2Drive's converter resolves ordered native successors. Other
        # adapters may additionally carry explicit validated connecting curves.
        bridges = confirmed_navigation_connections(scene) if scene.diagnostics.get("navigation") else {}
        current = lane
        horizon = self.p["lookahead_m"] if distance is None else min(distance, self.p["lookahead_m"])
        for key in ordered[index+1:]:
            if key not in lanes:
                break
            bridge = bridges.get((current.id, key))
            if bridge is not None:
                current = lanes[key]
                path = _join_navigation_connection(path, current.center, bridge)
            else:
                if key in current.successors and _connection(current.center, lanes[key].center) is not None:
                    chosen = lanes[key]
                else:
                    chosen = self._successor(current, self._segment(key), lanes)
                if chosen is None or chosen.width < scene.ego.width:
                    break
                path = _join(path, chosen.center)
                current = chosen
            if trace is not None:
                trace.append((current, bridge))
            if polyline_lengths(path)[-1] - project_polyline(scene.ego.position, path)[0] > horizon:
                break
        return clean_polyline(path)

    def _navigation_compatible(self, scene, source, target, lanes):
        if self._segment(source.id) != self._segment(target.id):
            return False
        ordered = scene.route_lane_ids
        index = next((i for i, key in enumerate(ordered)
                      if self._segment(key) == self._segment(source.id)), None)
        if index is None:
            return False
        if index == len(ordered)-1:
            return True
        required = self._segment(ordered[index+1])
        if (scene.diagnostics.get("navigation")
                and (target.id, ordered[index+1]) in confirmed_navigation_connections(scene)):
            return True
        successor = self._successor(target, required, lanes)
        return successor is not None and successor.width >= scene.ego.width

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
            if not nearby or not all(crossable_marking(edge) for edge in nearby):
                return False
        return True

    def _legal(self, scene, source, target, lanes):
        if pdm_borrow.opposing(scene, target):
            return "opposing_lane_requires_finite_borrow"
        if scene.diagnostics.get("lane_map_complete") is False:
            return "incomplete_lane_map"
        if target.width < scene.ego.width:
            return "目标车道无法容纳车身"
        if target.id not in (source.left, source.right):
            return "不是同向相邻车道"
        reverse = target.right if target.id == source.left else target.left
        if reverse is not None and reverse != source.id:
            return "inconsistent_adjacent_lane_link"
        s, _, h = project_polyline(scene.ego.position, source.center, heading=scene.ego.heading)
        a = sample_polyline(source.center, s)
        t, _, k = project_polyline(a, target.center)
        shift = sample_polyline(target.center, t) - a
        side = 1. if target.id == source.left else -1.
        if np.cos(h-k) <= .5 or side * (shift @ [-np.sin(h), np.cos(h)]) <= 0.:
            return "inconsistent_direction_or_side"
        if not self._shared_crossable(source, target, scene.ego.position):
            return "共享边界不可跨越或权限缺失"
        if not self._navigation_compatible(scene, source, target, lanes):
            return "目标车道与有序导航分支不兼容"
        return None

    def _navigation_change_needed(self, scene, source, target, lanes):
        """当前车道无法继续既定导航时，优先选择可接入的合法邻道。"""
        return (not self._navigation_compatible(scene,source,source,lanes)
                and self._navigation_compatible(scene,source,target,lanes))

    def _traffic(self, scene, predictions, lane, check_future=True):
        """可见当前净距及 EKF 未来占道检查，只为语义权限及在途动作的安全中止提供证据。"""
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

    @staticmethod
    def occupies_lane(ego, lane):
        """车身与车道内部存在面积交叠。只接触边界不算驶入。"""
        return Polygon(lane.polygon).relate_pattern(actor_shape(ego), "T********")

    def _keep_source_option(self, scene, source, target, lanes, traffic):
        """换道刚开始时，目标道的动态冲突只增加候选，不强制取消绕行。"""
        if (self.state["phase"] != "hold" or not traffic["rejection"]
                or self.state["action"] not in ("T1", "T2", "T4", "T5")
                or self.state["selected_source"] == "navigation_lane_change"
                or target.id not in (source.left, source.right)
                or pdm_borrow.opposing(scene, target)
                or not self._navigation_compatible(scene, source, source, lanes)):
            return False
        # 车头可能先于质心跨线。车体已进入目标道时，不再为等待生成反向连接。
        return (Polygon(source.polygon).covers(actor_shape(scene.ego))
                and not self.occupies_lane(scene.ego, target))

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
                if key in lanes and pdm_borrow.opposing(scene, lanes[key]):
                    permit = pdm_borrow.permission(scene, source, lanes[key], lanes)
                    if permit and permit["new_entry_permitted"] and (not active or key == state["target_lane_id"]):
                        targets[codes[1]] = key
                    if permit and permit["current_physical_occupancy"]:
                        targets["T6"] = source.id
                        origin = source.id
                    continue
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
        stopped_speed = self.config.get("quality", defaults()["quality"])["stopped_speed_mps"]
        blocker = next((a for a in scene.actors if front and a.id == front["id"] and
                        _stationary_blocker(scene, a, stopped_speed)), None)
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
        # A borrowed opposing lane never becomes a permanent route lane.
        active = self.state.get("borrow")
        if active:
            # Revoked entry permission must not relabel the opposing lane as home.
            home = lanes.get(active["source"])
            if home is None:
                raise ValueError("finite pass lost the original navigation lane")
            target = lanes.get(active["temporary"])
            abandon = hazard or (answer is not None and answer.target_lane_id != active["temporary"])
            option = None if abandon else pdm_borrow.proposal(
                scene, self.config, home, target, lanes, active=active)
            if option:
                self.state.update(phase="hold", borrow=option[1])
                return self._result(option[0], candidates, started, "finite_pass")
            self.state.update(phase="initiate", action="T6", borrow=None, complete_since=None,
                              source_lane_id=home.id, target_lane_id=home.id, return_lane_id=home.id,
                              borrow_return_end_s=min(active["return_end_s"],active["official_limit_s"]),
                              selected_source="navigation_return", started_at=float(scene.time),
                              revision=self.state["revision"]+1)
            return self._result(self._continuation(scene,home,lanes), candidates, started, "return_from_pass")
        if answer is not None and answer.target_lane_id in lanes and pdm_borrow.opposing(scene, lanes[answer.target_lane_id]):
            target = lanes[answer.target_lane_id]
            option = pdm_borrow.proposal(scene, self.config, current, target, lanes, goal=answer.world_goal)
            if option is None or answer.lateral_strategy not in ("T4", "T5"):
                raise ValueError("No legal finite pass and return")
            self.state.update(phase="initiate", action=answer.lateral_strategy, borrow=option[1],
                              source_lane_id=current.id, target_lane_id=target.id, return_lane_id=current.id,
                              selected_source="semantic", started_at=float(scene.time), complete_since=None,
                              revision=self.state["revision"]+1)
            return self._result(option[0], candidates, started, "finite_pass")
        phase = self.state["phase"]
        if phase in ("initiate", "hold"):
            target = lanes.get(self.state["target_lane_id"])
            source = lanes.get(self.state["source_lane_id"])
            if target is not None and source is not None:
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
                        event = "complete"
                else:
                    self.state["complete_since"] = None
                _, source_d, _ = project_polyline(scene.ego.position, source.center)
                traffic = self._traffic(scene, predictions, target)
                # 仅在尚未离开原车道中心附近时取消；已跨出的车体不能突然被拉回。
                keep_origin = (answer is not None and answer.target_lane_id==source.id
                               and answer.lateral_strategy in ("T0","T3") and self._at_origin(scene,source,self.state))
                if not complete and abs(source_d)<=self.p["abort_lateral_m"] and keep_origin:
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
                            self.state.pop("borrow_return_end_s", None)
                    returning = (answer is not None and answer.lateral_strategy == "T6"
                                 and answer.target_lane_id != target.id)
                    if not returning:
                        result = self._result(self._continuation(scene,target,lanes), candidates, started, event)
                        if (self._keep_source_option(scene, source, target, lanes, traffic)
                                or ((hazard or traffic["rejection"]) and source.id != target.id
                                    and self.state["action"] != "T6"
                                    and (self.occupies_lane(scene.ego, source)
                                         or self._legal(scene, target, source, lanes) is None))):
                            result.diagnostics["source_alternative"] = dict(
                                lane_id=source.id, conflict_lane_id=target.id, **traffic)
                        return result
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
        # 此处仅同步已执行的动作和当前归属。换道提案逐一从同一份状态分叉。
        path = self._continuation(scene, current, lanes)
        self.state.update(phase="keep", source_lane_id=current.id, target_lane_id=current.id,
                          selected_source="navigation", action=None, started_at=None, complete_since=None)
        self.state.pop("transition_end_s", None)
        return self._result(path, candidates, started, event)

    def _result(self, path, candidates, started, event):
        return LocalReferenceResult(np.asarray(path, float), int(self.state["revision"]), {
            "phase": self.state["phase"],
            "maneuver_active": self.state["phase"] in ("initiate", "hold"),
            "source_lane_id": self.state["source_lane_id"],
            "target_lane_id": self.state["target_lane_id"],
            "selected_source": self.state["selected_source"],
            "reference_geometry": "finite_pass" if self.state.get("borrow") else "public_lane_center",
            "borrow": deepcopy(self.state.get("borrow")),
            "return_lane_id": self.state["return_lane_id"], "action": self.state["action"],
            "candidates": candidates,
            "candidate_evaluated_at": self.state.get("last_candidate_time"),
            "event": event, "selection_wall_s": perf_counter()-started})
