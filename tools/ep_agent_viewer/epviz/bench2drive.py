"""只读关联 Bench2Drive 官方成绩、真实录像与项目展示视角。

关联只使用授权目录内的归档，不导入 CARLA、模型、规划器或评分器。
官方最终成绩与逐帧内部审核分别保存，不以 Finished 冒充路线完成。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path, PurePosixPath

from .episodes import _disk, _finite, _inside, _path, _same_time, _stat


SCHEMA = "ep-driver-bench2drive-runtime-v1"
PREFIX = "@bench2drive/display/"
OFFICIAL_COMMIT = "2645714eb1f3a100217928dd113093cae0779f36"
INPUT_PROTOCOL = "privileged_current_state_and_rgb;not_sensor_leaderboard_equivalent"


def is_configuration(configuration):
    return (isinstance(configuration, dict) and isinstance(configuration.get("runtime"), dict)
            and configuration["runtime"].get("schema") == SCHEMA)


def planning_child(path):
    """避免上层通用 configuration/summary 将已知 planning 子目录遮住。"""
    candidate = path / "planning" / "configuration.json"
    try:
        if not _inside(candidate, path) or _stat(candidate) is None:
            return False
        with open(_disk(candidate), encoding="utf-8-sig") as stream:
            return is_configuration(json.load(stream))
    except (OSError, ValueError, UnicodeError):
        return False


class Bench2DriveArtifacts:
    def __init__(self, episode, authorized_root):
        self.episode, self.root = episode, Path(authorized_root).resolve()
        self.route = episode.path.parent
        self.assets, self.display_cache, self.execution_cache = {}, None, None

    def _read(self, path):
        if not _inside(path, self.root):
            return None
        info = _stat(path)
        if info is None or info.st_size > 32 * 1024 * 1024:
            return None
        try:
            with open(_disk(path), encoding="utf-8-sig") as stream:
                return json.load(stream)
        except (OSError, ValueError, UnicodeError):
            return None

    def _context(self):
        configuration = self.episode.json(self.episode.path / "configuration.json") or {}
        configuration = configuration if isinstance(configuration, dict) else {}
        runtime = configuration.get("runtime")
        runtime = runtime if isinstance(runtime, dict) else {}
        association = runtime.get("archive_association")
        association = association if isinstance(association, dict) else {}
        return configuration, runtime, association

    def _layout(self, association):
        if self.episode.path.name != "planning" or self.route.parent.name != "agent":
            return None
        run = self.route.parent.parent
        if not _inside(run, self.root) or not isinstance(self._read(run / "launch.json"), dict):
            return None
        return run, run

    def _relocate(self, stored, association, method_root):
        """Relocate only a declared path inside this exact archived run root."""
        _, runtime, _ = self._context()
        original = runtime.get("output_dir")
        if not isinstance(stored, str) or not isinstance(original, str):
            return None
        source = PurePosixPath(stored.replace("\\", "/"))
        base = PurePosixPath(original.replace("\\", "/"))
        try:
            relative = source.relative_to(base)
        except ValueError:
            return None
        if ".." in relative.parts or not relative.parts:
            return None
        result = method_root.joinpath(*relative.parts)
        return result if _inside(result, self.root) else None

    def describe(self, result):
        _, runtime, _ = self._context()
        navigation = self._read(self.route / "navigation.json") or {}
        name = navigation.get("official_save_name") or self.route.name
        return dict(result, dataset="bench2drive", platform="bench2drive", name=name,
            scenario="Bench2Drive legacy220 · " + name,
            execution_mode=runtime.get("execution_mode", result.get("execution_mode")))

    def official(self):
        _, runtime, association = self._context()
        unavailable = dict(available=False, official_result_valid=False, route_completed=False,
            reason="授权目录内的官方路线结果或关联证据尚未齐全")
        layout = self._layout(association)
        if layout is None:
            return dict(unavailable, reason="Bench2Drive归档结构或launch.json缺失")
        _, run = layout
        launch = self._read(run / "launch.json")
        parent = self._read(self.route / "configuration.json")
        navigation = self._read(self.route / "navigation.json")
        category = self._read(self.route / "category.json")
        parent = parent if isinstance(parent, dict) else {}
        navigation = navigation if isinstance(navigation, dict) else {}
        category = category if isinstance(category, dict) else {}
        plan_config = launch.get("config") or {}
        if (runtime.get("schema") != SCHEMA or parent.get("schema") != SCHEMA
                or parent.get("archive_association") != association
                or navigation.get("checkpoint_association") != association
                or any(value != OFFICIAL_COMMIT for value in
                    (runtime.get("official_commit"), parent.get("official_commit"),
                     plan_config.get("official_commit"), (launch.get("source") or {}).get("official_commit")))
                or runtime.get("output_dir") != parent.get("output_dir")
                or parent.get("output_dir") != plan_config.get("output_dir")
                or runtime.get("execution_mode") != parent.get("execution_mode")
                or parent.get("execution_mode") != plan_config.get("execution_mode")
                or any(value != INPUT_PROTOCOL for value in
                    (runtime.get("input_protocol"), parent.get("input_protocol"),
                     plan_config.get("input_protocol"), association.get("input_protocol")))
                or category.get("input_category") != "privileged_current_state"
                or category.get("track") != "MAP"):
            return dict(unavailable, reason="官方版本、输入类别或本次运行关联不一致，拒绝借用成绩")
        routes = launch.get("routes") or {}
        selected = routes.get("selected_ids")
        if (not isinstance(selected, list) or not selected
                or association.get("official_route_ids") != selected
                or association.get("official_routes_path") != routes.get("path")
                or routes.get("selected_count") != len(selected)):
            return dict(unavailable, reason="官方路线选择与launch绑定不一致")
        checkpoint = self._relocate(association.get("official_checkpoint"), association, run)
        expected = run / "official" / "checkpoint.json"
        if checkpoint is None or checkpoint.resolve() != expected.resolve():
            return dict(unavailable, reason="官方成绩必须来自本次run的固定checkpoint.json")
        save_name = navigation.get("official_save_name")
        if not isinstance(save_name, str) or not save_name or Path(save_name).name != save_name:
            return dict(unavailable, reason="缺少官方save_name精确关联")
        # A resumed run can leave earlier Agent archives. Never map the same
        # official record to two source trajectories, and do not rely on mtimes
        # that change when the authorized archive is copied to another machine.
        matches = []
        try:
            for item in os.scandir(_disk(self.route.parent)):
                candidate = _path(item.path)
                nav = self._read(candidate / "navigation.json")
                if isinstance(nav, dict) and nav.get("official_save_name") == save_name:
                    matches.append(candidate.resolve())
        except OSError:
            return dict(unavailable, reason="无法核验同run的Agent身份唯一性")
        if matches != [self.route.resolve()]:
            return dict(unavailable, reason="同一官方save_name对应多个Agent，拒绝歧义关联")
        document = self._read(checkpoint)
        if not isinstance(document, dict):
            return dict(unavailable, reason="官方结果尚未写入")
        data = document.get("_checkpoint") or {}
        records = data.get("records")
        if not isinstance(records, list):
            return dict(unavailable, reason="官方记录结构尚未完整")
        matching = [row for row in records if isinstance(row, dict) and row.get("save_name") == save_name]
        if len(matching) != 1:
            return dict(unavailable, reason="官方记录没有唯一匹配当前Agent的save_name")
        record = matching[0]
        match = re.fullmatch(r"RouteScenario_(\d+)_rep(\d+)", str(record.get("route_id", "")))
        if (match is None or match.group(1) not in [str(v) for v in selected]
                or type(parent.get("repetitions")) is not int
                or not 0 <= int(match.group(2)) < parent["repetitions"]
                or not save_name.startswith(record["route_id"] + "_")):
            return dict(unavailable, reason="官方记录路线或重复编号超出本次选择")
        scores = record.get("scores") or {}
        if not isinstance(scores, dict) or not all(type(scores.get(k)) in (int, float)
                and math.isfinite(scores[k]) for k in ("score_route", "score_composed", "score_penalty")):
            return dict(unavailable, reason="官方记录缺少有限数值评分")
        status = str(record.get("status", ""))
        final = status in ("Perfect", "Completed") or status.startswith(("Failed", "Crashed", "Rejected"))
        valid = final and document.get("eligible") is True
        expected_count = len(selected) * parent["repetitions"]
        finalized = (document.get("entry_status") == "Finished"
            and data.get("progress") == [expected_count, expected_count])
        return dict(available=True, official_result_valid=valid,
            route_completed=bool(valid and status in ("Perfect", "Completed") and scores["score_route"] >= 100.),
            route_id=record["route_id"], official_save_name=save_name,
            repetition=int(match.group(2)), traffic_manager_seed=parent.get("traffic_manager_seed"),
            entry_status=document.get("entry_status"), eligible=document.get("eligible"),
            official_status=status, global_status=(data.get("global_record") or {}).get("status"),
            scores=copy.deepcopy(scores), infractions=copy.deepcopy(record.get("infractions") or {}),
            meta=copy.deepcopy(record.get("meta") or {}), progress=data.get("progress"),
            whole_run_finalized=finalized, reason=None if valid else "本路线官方记录尚未最终结算",
            source=checkpoint.relative_to(self.root).as_posix(),
            scope="与save_name精确关联的单路线官方结果；不替代整套220路线成绩")

    def _execution(self):
        path = self.route / "execution.jsonl"
        info = _stat(path) if _inside(path, self.root) else None
        signature = (info.st_size, info.st_mtime_ns) if info else None
        if self.execution_cache and self.execution_cache[0] == signature:
            return self.execution_cache[1]
        rows = []
        if info and info.st_size <= 64 * 1024 * 1024:
            try:
                with open(_disk(path), encoding="utf-8-sig") as stream:
                    for line in stream:
                        if not line.endswith("\n"):
                            break
                        row = json.loads(line)
                        if (not isinstance(row, dict) or type(row.get("frame")) is not int
                                or type(row.get("time")) not in (int, float) or _finite(row.get("time")) is None):
                            raise ValueError("invalid physical identity")
                        rows.append((row["frame"], float(row["time"])))
            except (OSError, ValueError, UnicodeError):
                rows = []
        self.execution_cache = signature, rows
        return rows

    def video(self, original):
        official_view = original.get("video_view") == "official_display" and original.get("camera_id") == "rgb"
        result = dict(original,
                      visualization_label="项目展示相机真实录像" if official_view else "CARLA六相机真实录像（旧版缩小拼图）",
                      video_view="official_display" if official_view else "legacy_camera_mosaic",
                      official_visualization=False, sync_available=False)
        rows = self._execution()
        count, fps = original.get("frames"), original.get("fps")
        if (not result.get("available") or original.get("status") != "complete"
                or original.get("playback_verified") is not True or original.get("interpolated_frames") != 0
                or type(count) is not int or count < 1 or original.get("decoded_frames") != count
                or type(fps) not in (int, float) or _finite(fps) is None or float(fps) <= 0 or len(rows) != count):
            result["sync_note"] = "缺少完整、已核验的逐物理帧时间证据，录像独立播放"
            return result
        first, last = original.get("first_source_frame"), original.get("last_source_frame")
        if (type(first) is not int or type(last) is not int or last - first + 1 != count
                or rows[0][0] != first or rows[-1][0] != last
                or any(frame != first + i or (i and not _same_time(time - rows[i-1][1], 1 / float(fps)))
                       for i, (frame, time) in enumerate(rows))):
            result["sync_note"] = "录像帧身份/连续性/物理时间不一致，拒绝强行同步"
            return result
        result.update(sync_available=True, simulation_start_time=rows[0][1], media_start_time=0.,
                      sync_note="已核对连续物理帧、逐帧仿真时间及解码帧数；视频0秒绑定首物理帧",
                      sync_source="execution.jsonl + video_recording.json")
        return result

    def display(self):
        empty = dict(available=False, frames=[], label="项目展示视角",
            note="采用项目展示相机设置的 CARLA 原始画面；本项目只读查看器并非官方独立查看器")
        def unavailable(reason):
            self.assets = {}
            self.display_cache = None
            return dict(empty, reason=reason)
        _, _, association = self._context()
        layout = self._layout(association)
        declaration = self._read(self.route / "official_visualization.json")
        if layout is None or not isinstance(declaration, dict) or declaration.get("source") != "CARLA_rendered_display_camera":
            return unavailable("授权范围内缺少项目展示相机归档声明")
        _, method_root = layout
        folder = self._relocate(declaration.get("path"), association, method_root)
        if folder is None or folder.name != self.route.name:
            return unavailable("展示相机目录越出授权根或运行身份不一致")
        info = _stat(folder)
        if info is None:
            return unavailable("展示画面尚未归档")
        execution = dict(self._execution())
        signature = (str(folder), info.st_mtime_ns, self.execution_cache[0])
        if self.display_cache and self.display_cache[0] == signature:
            return self.display_cache[1]
        assets, frames = {}, []
        try:
            paths = sorted(_path(item.path) for item in os.scandir(_disk(folder)) if item.name.endswith(".json"))
        except OSError:
            return unavailable("展示画面目录尚不可读取")
        for path in paths:
            metadata = self._read(path)
            if not isinstance(metadata, dict):
                continue
            frame, time = metadata.get("carla_frame"), metadata.get("carla_timestamp")
            jpeg = metadata.get("jpeg")
            if (metadata.get("schema") != "ep-driver-b2d-display-frame-v1"
                    or metadata.get("source") != "CARLA_rendered_display_camera"
                    or metadata.get("route_run") != self.route.name or type(frame) is not int
                    or type(time) not in (int, float) or _finite(time) is None
                    or frame not in execution or not _same_time(time, execution[frame])
                    or not isinstance(jpeg, str) or Path(jpeg).name != jpeg
                    or jpeg != path.with_suffix(".jpg").name):
                continue
            image = folder / jpeg
            try:
                if not _inside(image, self.root):
                    continue
                with open(_disk(image), "rb") as stream:
                    digest = hashlib.sha256(stream.read()).hexdigest()
                if digest != metadata.get("jpeg_sha256"):
                    continue
            except OSError:
                continue
            virtual = PREFIX + str(frame) + ".jpg"
            assets[virtual] = image, metadata["jpeg_sha256"]
            frames.append(dict(carla_frame=frame, time=float(time), relative_tick=metadata.get("relative_tick"),
                               path=virtual, sha256=metadata["jpeg_sha256"]))
        frames.sort(key=lambda row: (row["time"], row["carla_frame"]))
        self.assets = assets
        value = dict(empty, available=bool(frames), frames=frames,
                     reason=None if frames else "展示图像与其身份/哈希清单尚未齐全")
        self.display_cache = signature, value
        return value

    def resolve_asset(self, relative):
        self.display()
        entry = self.assets.get(relative)
        if entry is None:
            raise FileNotFoundError("未注册的 Bench2Drive 展示图像")
        path, expected = entry
        if not _inside(path, self.root):
            raise ValueError("展示图像越出授权根")
        with open(_disk(path), "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        if digest != expected:
            raise ValueError("展示图像越出授权根或已与归档哈希不符")
        return path

    def metadata(self, timestamp=None):
        configuration, _, association = self._context()
        category = self._read(self.route / "category.json")
        category = category if isinstance(category, dict) else None
        display = copy.deepcopy(self.display())
        if timestamp is not None:
            frames = display.pop("frames", [])
            selected = next((row for row in reversed(frames) if row["time"] <= timestamp + 1e-6), None)
            display["selected"] = (dict(selected, lag_s=max(0., timestamp - selected["time"]),
                                        exact_time=_same_time(timestamp, selected["time"])) if selected else None)
        return dict(official=self.official(), worker_summary=self.episode.json(self.episode.path / "summary.json") or {},
                    association=copy.deepcopy(association), input_category=category or {
                        "privileged_input": configuration.get("privileged_input"),
                        "note": "输入类别只取归档声明；缺少 category.json 时不补造传感器条件"}, display=display)
