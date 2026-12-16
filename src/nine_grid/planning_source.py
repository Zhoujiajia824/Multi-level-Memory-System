"""Private complete observed source for same-frame role/scope reconstruction.

A role selection is mutable numerical intent. It cannot relabel an already
filtered actor list as a complete observation, change an SDK registration, or
import actors from another frame. This owner copies the raw source once;
views share its physical data under a read-only contract, checked at birth
and on every use. It is never a model input or a new permission certificate.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
import hashlib
import json
import math

import numpy as np


DERIVED_SCOPES = ('perception_scope', 'object_scope', 'planning_scope',
                  'road_rule_observations', 'planning_hazard_scope')
_RESET_BORROWING = ('interplan_borrowing_proposal', 'interplan_borrowing_observation',
                    'interplan_borrowing_approach', 'interplan_departure_hold_release')
_MUTABLE_DIAGNOSTICS = (*DERIVED_SCOPES, *_RESET_BORROWING,
                        'interplan_borrowing', 'goal_reference', 'bev_label_options')
_PRODUCER_FIELDS = ('interplan_borrowing_observed_state', 'interplan_execution_model',
                    'source_timestamp_us', 'previous_control', 'stable_navigation_lane_id',
                    'physical_lane_id', 'lane_map_complete', 'navigation_lane_groups',
                    'route_s', 'reference_anchor_s', 'route_association', 'interplan_navigation',
                    'official_mission_goal', 'mission_goal_lane_id')


def _json_default(value):
    """Let the C encoder walk ordinary containers, without a Python pre-copy."""
    if is_dataclass(value):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError('完整冻结源含不支持的值：' + type(value).__name__)


def _digest(value):
    raw = json.dumps(value, default=_json_default, sort_keys=True, separators=(',', ':'),
                     ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _physical(scene, producer_fields):
    # Every Actor/Lane dataclass field participates, including geometry,
    # visibility/history, wheelbase/rear distance, speed/priority/topology.
    return dict(frame_id=scene.frame_id, time=scene.time, version=scene.version,
                coordinates=scene.coordinates, scenario=scene.scenario, ego=scene.ego,
                lanes=scene.lanes, route=scene.route, route_lane_ids=scene.route_lane_ids,
                drivable_wkb=scene.drivable.wkb_hex if scene.drivable is not None else None,
                rules=scene.rules,
                producer={key: dict(present=key in scene.diagnostics, value=scene.diagnostics.get(key))
                          for key in producer_fields})


def _actors(scene):
    result = {}
    for actor in scene.actors:
        if not isinstance(actor.id, str) or not actor.id or actor.id == scene.ego.id or actor.id in result:
            raise ValueError('完整冻结源的当前对象ID无效或重复')
        result[actor.id] = _digest(actor)
    return result


class FrozenPlanningSource:
    """One owned raw observation; no world/model access or actor recovery guess."""

    def __init__(self, scene):
        if (not isinstance(scene.frame_id, str) or not scene.frame_id
                or isinstance(scene.time, (bool, np.bool_)) or not math.isfinite(float(scene.time))):
            raise ValueError('完整冻结源需要有效原帧身份和时间')
        if not isinstance(scene.diagnostics, dict) or any(key in scene.diagnostics for key in DERIVED_SCOPES):
            raise ValueError('已筛选场景不能作为完整冻结源')
        self._source = deepcopy(scene)
        self._producer_fields = tuple(sorted((set(scene.diagnostics) - set(_MUTABLE_DIAGNOSTICS))
                                             | set(_PRODUCER_FIELDS)))
        self._physical_signature = _digest(_physical(self._source, self._producer_fields))
        self._actor_signatures = _actors(self._source)
        self._source_signature = _digest(dict(physical=self._physical_signature,
            actors=self._actor_signatures, input_count=len(self._actor_signatures)))

    @property
    def source_signature(self):
        return self._source_signature

    @property
    def input_count(self):
        return len(self._actor_signatures)

    def validate(self, scene):
        """Allow an observed subset; reject changed fields and unobserved IDs."""
        if (_digest(_physical(self._source, self._producer_fields)) != self._physical_signature
                or _actors(self._source) != self._actor_signatures):
            raise ValueError('完整冻结源的私有物理数据发生共享修改')
        if _digest(_physical(scene, self._producer_fields)) != self._physical_signature:
            raise ValueError('规划视图不属于同一完整冻结物理源')
        incoming = _actors(scene)
        if any(self._actor_signatures.get(identity) != value for identity, value in incoming.items()):
            raise ValueError('规划视图含新增或已改变的原帧对象')
        return True

    def rebind(self, scene, *, reset_borrowing=False):
        """Restore the owned observed set, then discard only derived scopes.

        SDK observations/profile are validated, never rewritten to match a
        numerical role. reset_borrowing restores the original raw contract;
        ordinary use retains this branch's current selected role metadata.
        """
        if type(reset_borrowing) is not bool:
            raise ValueError('reset_borrowing必须是明确布尔值')
        self.validate(scene)
        diagnostics = deepcopy(scene.diagnostics)
        for key in DERIVED_SCOPES:
            diagnostics.pop(key, None)
        if reset_borrowing:
            for key in _RESET_BORROWING:
                diagnostics.pop(key, None)
            if 'interplan_borrowing' in self._source.diagnostics:
                diagnostics['interplan_borrowing'] = deepcopy(self._source.diagnostics['interplan_borrowing'])
            else:
                diagnostics.pop('interplan_borrowing', None)
        return replace(self._source, actors=list(self._source.actors), lanes=list(self._source.lanes),
                       diagnostics=diagnostics, assets=dict(scene.assets))
