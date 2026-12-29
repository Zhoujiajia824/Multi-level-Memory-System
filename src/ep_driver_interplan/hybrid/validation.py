"""Validate the frozen numerical contract without importing the official SDK."""
import json
from nine_grid.configuration import _positive, _unit_interval, _nonnegative
from nine_grid.planning_objects import validate_planning_object_config
from .pdm_parameters import validate_pdm_parameters
from .strategy import defaults, validate_strategy
from .vehicle_motion import motion_parameters


def validate(result):
    from ..configuration import method_for
    protocol = result["interplan"]
    enabled = result["memory"]["read_enabled"]
    if (protocol.get("method") != method_for(enabled) or "experiment" in protocol
            or result["planner"]["backend"] != "pdm_mpc"
            or protocol["model_identity"] != "Qwen3-VL-32B"
            or protocol["memory_read_only"] is not True
            or result["models"]["fast_backend"] != "server"
            or result["models"]["reflection_backend"] != "server"
            or result["diagnostics"].get("dino") is not enabled
            or (not enabled and any(k in protocol for k in ("memory_source_snapshot_id", "memory_snapshot_id")))
            or result["memory"]["write_enabled"] is not False
            or not all(result["semantic_modules"].get(key) is True for key in
                       ("attention", "goal_attraction", "strategy_modulation"))):
        raise ValueError("interPlan requires both model roles and consistent, non-writing memory settings")
    json.dumps(result,allow_nan=False)
    pdm=result['pdm']
    validate_pdm_parameters(result)
    quality = result.get('quality', {})
    comfort = quality.get('comfort')
    if not isinstance(comfort,dict) or set(comfort) != set(defaults()['quality']['comfort']):
        raise ValueError('quality.comfort 必须完整提供评分和优化共用的七项阈值')
    _positive(quality.get('progress_floor_m'), 'quality.progress_floor_m')
    for key in ('score_tolerance', 'idm_exponent', 'q_longitudinal', 'r_longitudinal',
                'r_lateral', 'lqr_min_speed_mps', 'transition_time_s', 'transition_min_m'):
        _positive(pdm[key], 'pdm.' + key)
    _unit_interval(pdm['reflection_threshold'], 'pdm.reflection_threshold')
    if pdm['score_tolerance'] >= 1:
        raise ValueError('pdm.score_tolerance 必须小于 1')
    if (pdm["mpc_trigger"] != {"mode": "non_perfect"}
            or pdm["score_tolerance"] != 1e-6
            or pdm["reflection_threshold"] != 0.85
            or pdm["reflection_parameter_mode"] != "continuous"
            or pdm["suppress_repeat_reflection"] is not True
            or protocol["reflection_budget"] != "once_per_event_per_decision_window"):
        raise ValueError("interPlan requires non-perfect MPC refinement and continuous low-score reflection")
    _unit_interval(pdm['lqr_first_preview_ratio'], 'pdm.lqr_first_preview_ratio')
    for key in ('debug_trajectories','suppress_repeat_reflection'):
        if type(pdm[key]) is not bool:
            raise ValueError('pdm.'+key+' 必须为布尔值')
    if type(pdm['lqr_horizon_steps']) is not int or pdm['lqr_horizon_steps'] < 1:
        raise ValueError('pdm.lqr_horizon_steps 必须为正整数')
    for key, values, count in [('q_lateral', pdm['q_lateral'], 3),
                               ('regular', pdm['sampling']['regular'], 2),
                               ('reflection', pdm['sampling']['reflection'], 2)]:
        if not isinstance(values, list) or len(values) != count:
            raise ValueError('pdm.'+key+' 维度错误')
        for value in values:
            _positive(value,'pdm.'+key)
    offsets = pdm['base_offsets_m']
    if (not isinstance(offsets, list) or not 1 <= len(offsets) <= 3 or 0 not in offsets
            or any(type(v) not in (int,float) or v not in pdm['offsets_m'] for v in offsets)
            or len(set(offsets)) != len(offsets)):
        raise ValueError('基础偏移必须含中心线且最多三种合法偏移')
    r = pdm['refinement']
    if not isinstance(r,dict):
        raise ValueError('pdm.refinement 必须为对象')
    for key in ('formal_sqp_max_iterations', 'development_sqp_max_iterations'):
        if type(r[key]) is not int or r[key] < 1:
            raise ValueError('pdm.refinement.'+key+' 必须为正整数')
    for key in ('min_cost_improvement', 'speed_weight', 'lateral_weight',
                'acceleration_weight', 'steering_weight', 'reference_min_scale',
                'reference_max_scale', 'comfort_mean_weight', 'comfort_peak_weight'):
        _nonnegative(r[key], 'pdm.refinement.'+key)
    if r['reference_min_scale'] > r['reference_max_scale']:
        raise ValueError('pdm.refinement.reference_min_scale 不能超过 reference_max_scale')
    _positive(r['reference_exponent'], 'pdm.refinement.reference_exponent')
    if r['reference_cost'] is not True:
        raise ValueError('Full EP-Plan requires the PDM reference cost')
    validate_strategy(result['strategy'])
    motion_parameters(result['prediction'])
    result['planning_objects']=validate_planning_object_config(result.get('planning_objects'))
    clock,mpc,quality=result['clock'],result['mpc'],result['quality']
    if (result['platform']!='interplan' or
            (clock['physics_hz'],clock['planner_hz'],clock['fast_hz'],clock['history_hz'])!=(10,10,1,2)
            or (mpc['horizon_steps'],mpc['step_s'],mpc['physics_substeps'])!=(30,.1,5)
            or result['interplan']['numerical_integration_substep_s']!=.02
            or result['prediction']['step_s']!=.1 or result['prediction']['diagnostic_horizon_s']<3.9
            or quality['ttc_offsets_s']!=[0,.3,.6,.9]):
        raise ValueError("interPlan requires 10 Hz official control, 50 Hz internal integration and a complete TTC horizon")
    if (not 0<pdm['reflection_threshold']<1
            or quality['minimum_score']!=pdm['reflection_threshold']
            or result['interplan']['reflection_threshold']!=quality['minimum_score']
            or quality['weights']!=dict(progress=5,ttc=5,comfort=2)
            or result['models']['output_protocol']!='driving-decision-4.0'
            or result['execution']['control_source']!='selected_trajectory'
            or result['execution']['reflection_control_effect']!='same_frame_strict_improvement'
            or result['memory']['write_enabled']):
        raise ValueError("Invalid frozen interPlan quality, protocol or read-only memory settings")
    for name,limit in quality['comfort'].items():
        _positive(-limit if name=='long_accel_min_mps2' else limit, name)
    return result
