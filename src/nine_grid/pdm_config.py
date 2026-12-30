"""Numerical worker configuration for the Fail2Drive PDM backends."""
import json
from pathlib import Path
from typing import NamedTuple

from .configuration import _merge, _positive, _nonnegative, _unit_interval
from .contracts import PDM_OUTPUT_PROTOCOL_VERSION
from .strategy import defaults, validate_strategy
from .pdm_parameters import validate_pdm_parameters


class Experiment(NamedTuple):
    backend: str
    execution_mode: str
    apf_enabled: bool


# Consecutive comparisons isolate semantic PDM, ordinary MPC, the two APF
# terms together, and finally memory-assisted reflection.
EXPERIMENT_GROUPS = {
    1: Experiment("pdm",     "A_base",   False),
    2: Experiment("pdm",     "B_model",  False),
    3: Experiment("pdm_mpc", "B_model",  False),
    4: Experiment("pdm_mpc", "B_model",  True),
    5: Experiment("pdm_mpc", "C_memory", True),
}


def experiment(group):
    if type(group) is not int or group not in EXPERIMENT_GROUPS:
        raise ValueError("Fail2Drive experiment_group must be an integer from 1 to 5")
    return EXPERIMENT_GROUPS[group]


def bind_experiment(parameters, group):
    """Apply the same algorithm settings to all five groups, retaining native limits."""
    spec = experiment(group)
    parameters.setdefault("planner", {}).update(experiment_group=group, backend=spec.backend)
    policy = parameters.setdefault("pdm", {})
    fixed = defaults()["pdm"]
    policy.setdefault("refinement", {})["apf_enabled"] = spec.apf_enabled
    policy["mpc_trigger"] = dict(fixed["mpc_trigger"])
    if spec.backend == "pdm":
        policy["mpc_trigger"]["mode"] = "off"
    for key in ("score_tolerance", "reflection_threshold", "reflection_parameter_mode",
                "suppress_repeat_reflection"):
        policy[key] = fixed[key]
    # Keep the same object set, goal validation and L/T matrix in groups 2-5.
    # Only the MPC objective consumes the APF toggle.
    parameters["semantic_modules"] = dict(defaults()["semantic_modules"],
                                          goal_attraction=spec.apf_enabled)
    return spec


def check_experiment(parameters, execution_mode=None):
    planner = parameters.get("planner", {})
    group = planner.get("experiment_group")
    if group is None:
        return
    spec = experiment(group)
    if planner.get("backend") != spec.backend or (
            execution_mode is not None and execution_mode != spec.execution_mode):
        raise ValueError("Planner backend or execution mode differs from experiment group")
    policy = parameters["pdm"]
    expected_trigger = "off" if spec.backend == "pdm" else "non_perfect"
    if (policy["refinement"]["apf_enabled"] is not spec.apf_enabled
            or policy["mpc_trigger"]["mode"] != expected_trigger
            or parameters["semantic_modules"]["goal_attraction"] is not spec.apf_enabled
            or any(parameters["semantic_modules"].get(key) is not True
                   for key in ("attention", "strategy_modulation"))
            or any(policy[k] != defaults()["pdm"][k] for k in
                   ("score_tolerance", "reflection_threshold", "reflection_parameter_mode",
                    "suppress_repeat_reflection"))):
        raise ValueError("PDM/MPC or reflection policy differs from experiment group")


def configure_pdm(config):
    native = json.loads((Path(__file__).resolve().parents[2]/'config/parameters.json').read_text('utf8'))
    # Existing server snapshots contain the old MPC algorithm settings. Keep
    # their vehicle, sensor and controller limits while migrating that algorithm.
    result = _merge(_merge(native, defaults()), config)
    if result['mpc'].get('constraint_policy') == 'mpc_tracking_v3':
        for section in ('mpc', 'local_goal', 'local_reference', 'rules'):
            result[section] = _merge(result[section], defaults()[section])
    mpc = result['mpc']
    # These seven preference weights are owned by the selected strategy.
    # In particular old server snapshots set progress to 5 for every strategy.
    mpc['weights'] = dict(defaults()['mpc']['weights'])
    for key in ('tracking_max_error_m', 'tracking_recovery_distance_m'):
        mpc.pop(key, None)
    result['local_goal'].pop('maximum_lateral_slope', None)
    clock = result['clock']
    pred = result['prediction']
    if (clock['physics_hz'] != 20 or clock['fast_hz'] != 1 or clock['planner_hz'] not in (1,2,10)
            or mpc['horizon_steps'] != 30 or mpc['physics_substeps'] != 5 or mpc['step_s'] != .1
            or pred['step_s'] != .1 or pred['diagnostic_horizon_s'] < 3.9):
        raise ValueError('Fail2Drive requires 20Hz world, 1Hz decisions, 30 x 100ms controls and 3.9s predictions')
    validate_strategy(result['strategy'])
    pdm = result['pdm']
    validate_pdm_parameters(result)
    decoding = pdm["model_decoding"]
    if not isinstance(decoding, dict) or type(decoding.get("structured_output")) is not bool:
        raise ValueError("pdm.model_decoding.structured_output 必须为布尔值")
    if type(decoding.get("temperature")) not in (int, float) or not 0 <= decoding["temperature"] <= 2:
        raise ValueError("pdm.model_decoding.temperature 必须在[0,2]内")
    quality = result.get('quality', {})
    comfort = quality.get('comfort')
    if not isinstance(comfort,dict) or set(comfort) != set(native['quality']['comfort']):
        raise ValueError('quality.comfort 必须完整提供评分和优化共用的七项阈值')
    supplied = config.get('quality', {})
    if 'comfort' in supplied and (set(supplied['comfort']) != set(comfort) or 'progress_floor_m' not in supplied):
        raise ValueError('Incomplete quality settings')
    for name, threshold in comfort.items():
        if name == 'long_accel_min_mps2':
            if type(threshold) not in (float, int) or threshold >= 0:
                raise ValueError('Invalid negative comfort threshold')
            threshold = -threshold
        _positive(threshold, name)
    _positive(quality.get('progress_floor_m'), 'quality.progress_floor_m')
    for key in ('score_tolerance', 'idm_exponent', 'q_longitudinal', 'r_longitudinal',
                'r_lateral', 'lqr_min_speed_mps', 'transition_time_s', 'transition_min_m'):
        _positive(pdm[key], 'pdm.' + key)
    _unit_interval(pdm['reflection_threshold'], 'pdm.reflection_threshold')
    if pdm['score_tolerance'] >= 1:
        raise ValueError('pdm.score_tolerance 必须小于 1')
    trigger = pdm['mpc_trigger']
    if (not isinstance(trigger, dict) or set(trigger) != {'mode', 'threshold'}
            or trigger['mode'] not in ('non_perfect', 'always', 'threshold', 'off')):
        raise ValueError('pdm.mpc_trigger 仅支持 non_perfect、always、threshold 或 off')
    _positive(trigger['threshold'], 'pdm.mpc_trigger.threshold')
    _unit_interval(trigger['threshold'], 'pdm.mpc_trigger.threshold')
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
                'acceleration_weight', 'steering_weight', 'pass_crossed_steering_rate_weight',
                'reference_min_scale',
                'reference_max_scale', 'comfort_mean_weight', 'comfort_peak_weight'):
        _nonnegative(r[key], 'pdm.refinement.'+key)
    if r['reference_min_scale'] > r['reference_max_scale']:
        raise ValueError('pdm.refinement.reference_min_scale 不能超过 reference_max_scale')
    _positive(r['reference_exponent'], 'pdm.refinement.reference_exponent')
    for key in ('reference_cost', 'apf_enabled'):
        if type(r[key]) is not bool:
            raise ValueError('pdm.refinement.'+key+' 必须为布尔值')
    check_experiment(result)

    if (quality['weights'] != dict(progress=5, ttc=5, comfort=2)
            or quality['ttc_offsets_s'] != [0., .3, .6, .9]):
        raise ValueError('PDM requires fixed 5:5:2 weights and TTC offsets 0/.3/.6/.9 seconds')
    quality['minimum_score'] = pdm['reflection_threshold']
    result['parameter_version'] = 'development-2.3.0-fail2drive-pdm-mpc'
    result['models']['output_protocol_version'] = PDM_OUTPUT_PROTOCOL_VERSION
    result['execution'].update(control_source='selected_trajectory',
        invalid_fast_answer='base_pdm', network_failure_without_answer='base_pdm',
        reflection_control_effect='same_frame_strict_improvement')
    return result
