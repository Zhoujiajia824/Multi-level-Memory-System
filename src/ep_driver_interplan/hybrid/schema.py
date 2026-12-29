"""Use the same frozen options for constrained decoding and post-validation."""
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
    continuous = continuous_mode(config, role)
    options = pdm_options(scene, reference, config, continuous)
    centers = options['centerline']
    pairs = [(l, t) for l, t in reference['allowed_pairs'] if t in centers]
    lanes = list(options['by_lane'].values())
    params = dict(centerline=_choice(c for values in centers.values() for c in values),
                  leading_agent=_choice([*options['leading_agent'], *options['leading_if_attended']]))
    offsets = [o for lane in lanes for o in lane['lateral_offset_m']]
    if continuous:
        ranges = dict(options['ranges'], lateral_offset_m=[min(offsets), max(offsets)],
                      speed_cap_mps=[0, max(lane['speed_cap_max_mps'] for lane in lanes)])
        for field, (lo, hi) in ranges.items():
            params[field] = dict(type='number', minimum=lo, maximum=hi)
    else:
        for field in ('following_profile', 'speed_cap_profile', 'dynamics_profile'):
            params[field] = _choice(options[field])
        params.update(lateral_offset_m=_choice(offsets, 'number'),
                      speed_fraction=_choice(options['speed_fraction'], 'number'))
    text = dict(type='string', minLength=1)
    ids = attention_ids(scene, config)
    attention = dict(type='array', maxItems=min(3, len(ids)),
                     items=_object(id=_choice(ids) if ids else text, reason=text))
    goal = _object(delta_s_m=dict(type='number'), d_m=dict(type='number'), reason=text)
    if any(l == 'L5' for l, _ in pairs):
        goal = dict(anyOf=[goal, dict(type='null')])
    schema = _object(scene=_object(description=text, reason=text),
                     decision=_object(longitudinal=_object(action=_choice(l for l, _ in pairs), reason=text),
                                      lateral=_object(action=_choice(t for _, t in pairs), reason=text)),
                     attention=attention, local_goal=goal, pdm_parameters=_object(**params))
    return dict(type='json_schema', json_schema=dict(name='interplan_driving_decision',
                                                     strict=True, schema=schema))
