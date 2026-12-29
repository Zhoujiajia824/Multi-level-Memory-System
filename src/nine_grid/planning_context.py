"""模型候选全部做EKF；优化集合在planning_view中独立筛选。"""
from __future__ import annotations

import copy
from dataclasses import replace
import numpy as np

from .perception_scope import perception_scene, _selected_signature
from .prediction import Predictor


def prepare_planning_context(scene, config, answer=None, predictor=None, existing=None, source_context=None):
    if source_context is not None:
        scene = source_context.rebind(scene)
    scoped, selection = perception_scene(scene, config, for_planning=True)
    if existing is None:
        predictions = (predictor or Predictor(config)).predict(scoped)
    else:
        if existing.frame_id != scene.frame_id or not np.isclose(existing.time, scene.time, rtol=0, atol=1e-8):
            raise ValueError('补算预测必须绑定同一原帧，禁止用当前帧替代历史状态')
        if source_context is not None and (existing.version != scene.version
                or existing.coordinates != scene.coordinates or scene.coordinates != 'world_xy_m'):
            raise ValueError('复用预测的原帧版本或世界坐标协议不一致')
        frozen = existing.diagnostics.get('perception_scope', {})
        if source_context is not None:
            binding = existing.diagnostics.get('planning_source_signature')
            if (binding != source_context.source_signature
                    or type(existing.diagnostics.get('planning_source_input_count')) is not int
                    or existing.diagnostics['planning_source_input_count'] != source_context.input_count):
                raise ValueError('复用预测的完整冻结源身份或原对象总数不一致')
            old_ids = frozen.get('selected_ids')
            if (not isinstance(old_ids, list) or len(set(old_ids)) != len(old_ids)
                    or set(old_ids) != set(existing.actors)
                    or not set(existing.trajectories) <= set(old_ids)
                    or frozen.get('version') != selection['version']
                    or frozen.get('frame_id') != scene.frame_id or frozen.get('time') != float(scene.time)
                    or type(frozen.get('input_count')) is not int
                    or frozen['input_count'] != source_context.input_count):
                raise ValueError('复用预测缺少完整原帧感知集合绑定')
            source_context.validate(replace(scene, actors=list(existing.actors.values())))
            current = {actor.id: actor for actor in scene.actors}
            if (any(identity not in current for identity in old_ids)
                    or frozen.get('selected_input_signature') != _selected_signature(
                        scene, [current[identity] for identity in old_ids])):
                raise ValueError('复用预测的旧感知状态或地图与完整原帧不一致')
        elif (frozen.get('version') == selection['version']
                and frozen.get('selected_input_signature') != selection['selected_input_signature']):
            raise ValueError('复用预测的原帧感知状态或地图签名发生变化')
        ids = {actor.id for actor in scoped.actors}
        for actor in scoped.actors:
            if actor.id not in existing.trajectories:
                continue
            old = existing.actors.get(actor.id)
            trajectory = np.asarray(existing.trajectories[actor.id], float)
            if (old is None or old.kind != actor.kind or old.length != actor.length
                    or old.width != actor.width or old.radius != actor.radius
                    or not np.allclose(old.position, actor.position, rtol=0, atol=1e-8)
                    or not np.allclose(old.velocity, actor.velocity, rtol=0, atol=1e-8)
                    or not np.allclose(old.acceleration, actor.acceleration, rtol=0, atol=1e-8)
                    or trajectory.shape != (len(existing.times), 4)
                    or not np.isfinite(trajectory).all()
                    or not np.allclose(trajectory[0,:2], actor.position, rtol=0, atol=1e-8)
                    or abs((trajectory[0,2]-actor.heading+np.pi)%(2*np.pi)-np.pi) > 1e-8
                    or not np.isclose(trajectory[0,3], np.linalg.norm(actor.velocity), rtol=0, atol=1e-8)):
                raise ValueError('复用预测的对象状态或预测首点与原帧不一致：'+actor.id)
        missing = [actor for actor in scoped.actors if actor.id not in existing.trajectories]
        trajectories = {key: value.copy() for key, value in existing.trajectories.items() if key in ids}
        diagnostics = {key: copy.deepcopy(value) for key, value in existing.diagnostics.items() if key in ids}
        extension_ids = set()
        if source_context is not None and 'source_frame_extension' in existing.diagnostics:
            previous_extension = existing.diagnostics['source_frame_extension']
            previous_ids = previous_extension.get('actor_ids') if isinstance(previous_extension,dict) else None
            if (not isinstance(previous_ids,list) or any(not isinstance(key,str) for key in previous_ids)
                    or len(set(previous_ids)) != len(previous_ids)
                    or not set(previous_ids) <= set(existing.actors) & set(existing.trajectories)
                    or previous_extension.get('source') != '原帧已观测当前状态重新初始化，不冒充当时EKF后验'):
                raise ValueError('原帧补算预测缺少有效来源记录')
            extension_ids.update(set(previous_ids) & ids)
        if missing:
            # 兼容缺少候选预测的历史原帧证据；不能读取未来或后台当前世界。
            extension_predictor = Predictor
            if (config.get('platform') == 'interplan'
                    and config.get('planner', {}).get('backend') == 'pdm_mpc'):
                from ep_driver_interplan.hybrid.prediction import Predictor as extension_predictor
            extension = extension_predictor(config).predict(replace(scoped, actors=missing))
            if not np.allclose(extension.times, existing.times):
                raise ValueError('原帧补算预测时域与既有证据不一致')
            trajectories.update(extension.trajectories)
            diagnostics.update(extension.diagnostics)
            diagnostics['source_frame_extension'] = dict(
                actor_ids=sorted(actor.id for actor in missing),
                source='原帧已观测当前状态重新初始化，不冒充当时EKF后验')
        if source_context is not None:
            extension_ids.update(actor.id for actor in missing)
            if extension_ids:
                diagnostics['source_frame_extension'] = dict(actor_ids=sorted(extension_ids),
                    source='原帧已观测当前状态重新初始化，不冒充当时EKF后验')
        predictions = replace(existing, trajectories=trajectories,
            actors={actor.id: actor for actor in scoped.actors}, diagnostics=diagnostics)
    predictions.diagnostics.pop('planning_scope', None)
    predictions.diagnostics['perception_scope'] = copy.deepcopy(selection)
    predictions.diagnostics['prediction_actor_ids'] = sorted(predictions.trajectories)
    if source_context is not None:
        predictions.diagnostics['planning_source_signature'] = source_context.source_signature
        predictions.diagnostics['planning_source_input_count'] = source_context.input_count
    return scoped, predictions
