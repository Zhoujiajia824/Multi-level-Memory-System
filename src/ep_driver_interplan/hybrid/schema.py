"""Use the same frozen options for constrained decoding and post-validation."""
from ep_driver_navsim.model import NoLegalGoalReference
from .goals import goal_delta_range
from .models import attention_ids
from .pdm_parameters import pdm_options, continuous_mode


def _object(**fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


def _choice(items, kind='string'):
    choices = sorted(set(items))
    if not choices:
        raise ValueError('No choices in current interPlan decision context')
    return dict(type=kind, enum=choices)


def decision_format(scene, config, role):
    reference = scene.diagnostics['goal_reference']
    if not reference.get('semantic_reference_valid', True) or not reference['allowed_pairs']:
        raise NoLegalGoalReference('semantic_reference_invalid',
                                   reference.get('reference_rejection') or '本帧无合法策略组合')
    interval = goal_delta_range(reference)
    continuous = continuous_mode(config, role)
    options = pdm_options(scene, reference, config, continuous)
    centers = options['centerline']
    pairs = [(l, t) for l, t in reference['allowed_pairs'] if centers.get(t)]
    if not interval:
        # Do not invent a stop to compensate for a short navigation chart.
        pairs = [(l, t) for l, t in pairs if l == 'L5']
        if not pairs:
            raise NoLegalGoalReference('empty_longitudinal_goal_interval',
                                       '原帧参考线剩余距离不足，且当前无合法停车依据')
    actions = {t for _, t in pairs}
    lanes = [options['by_lane'][reference['permissions']['targets'][t]] for t in actions]
    params = dict(centerline=_choice(c for t in actions for c in centers[t]),
                  leading_agent=_choice([*options['leading_agent'], *options['leading_if_attended']]))
    offsets = [o for lane in lanes for o in lane['lateral_offset_m']]
    if continuous:
        ranges = dict(options['ranges'], lateral_offset_m=[min(offsets), max(offsets)],
                      speed_cap_mps=[0, max(lane['speed_cap_max_mps'] for lane in lanes)])
        for field, (lo, hi) in ranges.items():
            params[field] = (_choice([hi], 'number') if lo == hi
                             else dict(type='number', minimum=lo, maximum=hi))
    else:
        for field in ('following_profile', 'speed_cap_profile', 'dynamics_profile'):
            params[field] = _choice(options[field])
        params.update(lateral_offset_m=_choice(offsets, 'number'),
                      speed_fraction=_choice(options['speed_fraction'], 'number'))
    text = dict(type='string', minLength=1)
    ids = attention_ids(scene, config)
    attention = dict(type='array', maxItems=min(3, len(ids)),
                     items=_object(id=_choice(ids) if ids else text, reason=text))
    goal = dict(type='null')
    if any(l != 'L5' for l, _ in pairs):
        moving = _object(delta_s_m=dict(type='number', minimum=interval[0], maximum=interval[1]),
                         d_m=dict(type='number'), reason=text)
        goal = dict(anyOf=[goal, moving]) if any(l == 'L5' for l, _ in pairs) else moving
    schema = _object(scene=_object(description=text, reason=text),
                     decision=_object(longitudinal=_object(action=_choice(l for l, _ in pairs), reason=text),
                                      lateral=_object(action=_choice(t for _, t in pairs), reason=text)),
                     attention=attention, local_goal=goal, pdm_parameters=_object(**params))
    return dict(type='json_schema', json_schema=dict(name='interplan_driving_decision',
                                                     strict=True, schema=schema))
