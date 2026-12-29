"""Prospectively frozen controller4.2 mechanical qualification.

Prospective bounded mechanical qualification keeps the original four-response
numbers. The separate v8 precision diagnostic keeps its original failed status.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from ep_driver_fail2drive.calibration_analysis import (CalibrationCriteria,analyze_calibration_records,
    response_policy_from_manifest)
from ep_driver_fail2drive.calibration_protocols import (LEGACY_STEERING_TRACKING_PROFILES,
    MODERATE_STEERING_TRACKING_PROFILE,HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE,HIGH_SPEED_TRACKING_PROFILE,
    LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE)
from ep_driver_fail2drive.contracts import ContractError
from ep_driver_fail2drive.velocity_servo import (VelocityPIConfig, INTEGRAL_CONTINUITY_VERSION,
    HELD_PREVIEW_VERSION, STOP_COMPLETION_VERSION)
from ep_driver_fail2drive.execution_feedback import CausalFeedback

RELEASE_VERSION='fail2drive-runtime-controller-4.2'
POLICY_VERSION='bounded-research-tracking-qualification-1.0'
FREEZE_VERSION='prospective-controller-qualification-freeze-1.0'
MECHANICAL_PROFILES=(LEGACY_STEERING_TRACKING_PROFILES[0],MODERATE_STEERING_TRACKING_PROFILE,
    HIGH_SPEED_CONSERVATIVE_STEERING_PROFILE,HIGH_SPEED_TRACKING_PROFILE)
RUNTIME_FILES=('src/ep_driver_fail2drive/execution.py','src/ep_driver_fail2drive/velocity_servo.py',
    'src/ep_driver_fail2drive/execution_feedback.py','src/ep_driver_fail2drive/steering_mapping.py',
    'src/ep_driver_fail2drive/trajectory.py','src/ep_driver_fail2drive/contracts.py')
POSITIVE_PHASES=('launch','slowdown_mid','creep_low','raise_mid','slowdown_mid_repeat','restart_low','creep_low_repeat')
CRITICAL_STRESS_CHECKS=(
    'protocol_completed','control_acknowledged','motion_bounds','monitoring_coverage',
    'event_frame_coverage','events_classified','no_recorded_collision','no_recorded_offroad',
    'sdk_motion_bounds','positive_target_no_mechanical_hold','declared_diagnostic_bounds',
    *(phase+'_'+channel+'_toward_target' for phase in POSITIVE_PHASES for channel in ('sdk','center_interval')),
    'service_brake_stable_zero_target','service_brake_no_zero_target_relaunch',
    'final_brake_stable_zero_target','final_brake_no_zero_target_relaunch')
POLICY={
    'schema_version':POLICY_VERSION,
    'qualification_scope':'bounded_research_trajectory_tracking_not_exact_acceleration_inverse',
    'four_prospective_mechanical_profiles':list(MECHANICAL_PROFILES),
    'mechanical_response_criteria':asdict(CalibrationCriteria()),
    'mechanical_response_policy_version':'actual-zero-target-terminal-response-3.1',
    'every_original_mechanical_check_required':True,
    'distinct_complete_physical_episodes_required':True,
    'same_controller_descriptor_implementation_physics_geometry_required':True,
    'stress_profile':LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE,
    'critical_stress_checks':list(CRITICAL_STRESS_CHECKS),
    'positive_stress_phase_progress':{
        'phases':list(POSITIVE_PHASES),'measurement':'sum_of_original_signed_center_interval_progress_m_over_entire_phase',
        'minimum_progress_m':CalibrationCriteria().min_launch_progress_m,
        'threshold_source':'unchanged_CalibrationCriteria.min_launch_progress_m',
        'original_stress_report_modified':False},
    'execution_controller_schema_version':INTEGRAL_CONTINUITY_VERSION,
    'all_five_sources_require_same_six_runtime_implementation_sha256':True,
    'implementation_hash_method':'utf8_source_canonical_lf',
    'stress_precision_policy':'retain_original_v8_verdict_and_all_statistics;do_not_change_any_numeric_threshold',
    'stress_source_is_not_one_of_four_prospective_mechanical_sources':True,
    'retrospective_stress_source_must_be_labelled':True,
    'actual_acceleration_or_jerk_limits_certified':False,
    'acceleration_domain_semantics':'planned_input_only;not_a_bound_on_actual_vehicle_acceleration',
    'four_source_domain_derivation':'unchanged_actual_corner_coverage_and_planned_input_intersection',
    'official_operational_evidence':'separate_natural_A_base_and_B_model_termination_without_adapter_error',
    'official_route_success_required_for_operational_receipt':False,
    'A_B_fairness':'identical_controller_code_parameters_motion_method_and_domain;only_predeclared_model_decision_difference',
    'residual_limitation':'cold_start_delay;automatic_gear_acceleration_impulse;nonlinear_terminal_braking;v8_precision_failure',
}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def make_freeze(controller_descriptor,implementation_sha256,*,freeze_id):
    """To be called and sealed BEFORE the next four owned mechanical runs."""
    controller=VelocityPIConfig.from_dict(controller_descriptor)
    if controller.to_dict()['schema_version'] not in (INTEGRAL_CONTINUITY_VERSION,HELD_PREVIEW_VERSION,STOP_COMPLETION_VERSION):
        raise ContractError('controller4.2 requires integral-continuity1.4, held-preview1.5 or planned-stop1.6')
    if not isinstance(freeze_id,str) or not freeze_id.strip():raise ContractError('explicit prospective freeze ID is required')
    if set(implementation_sha256)!=set(RUNTIME_FILES):raise ContractError('freeze must bind every declared actuator runtime source')
    if any(not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value)
           for value in implementation_sha256.values()):raise ContractError('runtime source SHA is malformed')
    result={'schema_version':FREEZE_VERSION,'freeze_id':freeze_id,'policy':deepcopy(POLICY),
        'policy_sha256':digest(POLICY),'execution_controller':controller.to_dict(),
        'execution_controller_sha256':controller.sha256,'source_implementation_sha256':dict(implementation_sha256)}
    result['qualification_freeze_sha256']=digest(result)
    return result


def validate_freeze(value):
    if not isinstance(value,dict):raise ContractError('qualification freeze must be an object')
    expected=make_freeze(value.get('execution_controller'),value.get('source_implementation_sha256') or {},
                         freeze_id=value.get('freeze_id'))
    if value!=expected or digest(value)!=digest(expected):
        raise ContractError('qualification freeze or its exact policy has changed')
    return expected


def load_freeze(path):
    def unique(pairs):
        value={}
        for key,item in pairs:
            if key in value:raise ContractError('duplicate qualification JSON key')
            value[key]=item
        return value
    def invalid(value):raise ContractError('nonfinite qualification JSON constant')
    try:
        return validate_freeze(json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique,parse_constant=invalid))
    except (OSError,UnicodeError,ValueError) as exc:
        raise ContractError('cannot read valid qualification freeze') from exc


def current_implementation_sha256(root):
    try:
        def canonical_source(name):
            text=(Path(root)/name).read_bytes().decode('utf-8')
            return text.replace('\r\n','\n').replace('\r','\n').encode('utf-8')
        return {name:hashlib.sha256(canonical_source(name)).hexdigest() for name in RUNTIME_FILES}
    except (OSError,UnicodeError) as exc:
        raise ContractError('cannot read every declared actuator runtime source') from exc


def require_current_implementation(freeze,root):
    freeze=validate_freeze(freeze)
    actual=current_implementation_sha256(root)
    if actual!=freeze['source_implementation_sha256']:
        raise ContractError('current actuator implementation differs from the prospective freeze')
    return actual


def require_stress_source_implementation(run,freeze):
    """The adjunct grants no domain, but must use the identical frozen plant follower."""
    freeze=validate_freeze(freeze)
    manifest=run['manifest']
    if (manifest.get('execution_controller')!=freeze['execution_controller']
            or manifest.get('execution_controller_sha256')!=freeze['execution_controller_sha256']
            or manifest.get('source_implementation_sha256')!=freeze['source_implementation_sha256']):
        raise ContractError('stress source controller or six runtime implementation hashes differ from the freeze')
    first=(run.get('records') or [{}])[0]
    declared=manifest.get('qualification_freeze')
    if any(key in manifest for key in ('qualification_freeze','qualification_freeze_sha256',
                                       'qualification_frozen_before_owned_setup')):
        if (declared!=freeze or manifest.get('qualification_freeze_sha256')!=freeze['qualification_freeze_sha256']
                or manifest.get('qualification_frozen_before_owned_setup') is not True
                or first.get('qualification_freeze_sha256')!=freeze['qualification_freeze_sha256']):
            raise ContractError('stress source prospective binding differs from its sealed initial journal')
        return True
    if first.get('source_implementation_sha256')!=freeze['source_implementation_sha256']:
        raise ContractError('retrospective stress source lacks sealed initial implementation evidence')
    return False


def require_prospective_mechanical_source(run,freeze,expected_profile):
    """Old captures lack these BEFORE-SETUP declarations and cannot be relabelled."""
    freeze=validate_freeze(freeze)
    manifest=run['manifest']
    if manifest.get('mode')!='tracking' or manifest.get('completed') is not True or manifest.get('cleanup_ok') is not True:
        raise ContractError('mechanical source is incomplete or cleanup was not confirmed')
    if expected_profile not in MECHANICAL_PROFILES:raise ContractError('not one of the four mechanical protocols')
    if (manifest.get('tracking_protocol') or {}).get('profile')!=expected_profile:raise ContractError('mechanical profile mismatch')
    if manifest.get('response_criteria')!=POLICY['mechanical_response_criteria']:raise ContractError('original numerical criteria changed')
    if (manifest.get('qualification_freeze')!=freeze
            or manifest.get('qualification_freeze_sha256')!=freeze['qualification_freeze_sha256']
            or manifest.get('qualification_frozen_before_owned_setup') is not True
            or manifest.get('source_implementation_sha256')!=freeze['source_implementation_sha256']):
        raise ContractError('four mechanical sources must be newly captured under this prospective freeze')
    if (manifest.get('execution_controller')!=freeze['execution_controller']
            or manifest.get('execution_controller_sha256')!=freeze['execution_controller_sha256']):
        raise ContractError('fresh mechanical source uses another execution controller')
    if not run.get('records') or run['records'][0].get('qualification_freeze_sha256')!=freeze['qualification_freeze_sha256']:
        raise ContractError('sealed initial journal row does not bind the predeclared qualification')
    return {'prospective_policy_bound':True,'profile':expected_profile,
        'qualification_freeze_sha256':freeze['qualification_freeze_sha256'],'journal_sha256':run['journal_sha256']}


def qualify_stress_semantics(original_report,*,prospectively_bound=False,source_identity=None):
    """No altered v8 report, .06/.08 replacement precision, or fake PASS."""
    if (original_report.get('profile')!=LOW_CREEP_DIAGNOSTIC_TRACKING_PROFILE
            or original_report.get('status') not in ('low_creep_diagnostic_passed','low_creep_diagnostic_failed')
            or original_report.get('response_checks_passed') is not False
            or original_report.get('runtime_verified') is not False
            or type(original_report.get('diagnostic_checks_passed')) is not bool):
        raise ContractError('stress source must retain the original non-authoritative v8 diagnostic')
    checks=original_report.get('checks')
    if (not isinstance(checks,dict) or any(type(value) is not bool for value in checks.values())
            or any(key not in checks for key in CRITICAL_STRESS_CHECKS)):
        raise ContractError('a required stress semantic check is missing or malformed')
    expected_status='low_creep_diagnostic_passed' if original_report['diagnostic_checks_passed'] else 'low_creep_diagnostic_failed'
    if original_report['diagnostic_checks_passed']!=all(checks.values()) or original_report['status']!=expected_status:
        raise ContractError('original stress verdict was relabelled')
    critical={key:checks[key] for key in CRITICAL_STRESS_CHECKS}
    measured=(original_report.get('metrics') or {}).get('all_source_bound_measurements')
    if not isinstance(measured,list) or not measured:
        raise ContractError('stress qualification needs all original signed physical phase measurements')
    progress={}
    for phase in POSITIVE_PHASES:
        group=[sample for sample in measured if sample.get('phase')==phase]
        if not group or any(type(sample.get('center_interval_progress_m')) not in (int,float)
                or not math.isfinite(sample['center_interval_progress_m'])
                or type(sample.get('target_speed_mps')) not in (int,float)
                or not math.isfinite(sample['target_speed_mps']) or sample['target_speed_mps']<=0 for sample in group):
            raise ContractError('stress positive phase lacks valid signed physical progress: '+phase)
        actual=math.fsum(sample['center_interval_progress_m'] for sample in group)
        minimum=CalibrationCriteria().min_launch_progress_m
        progress[phase]={'samples':len(group),'actual_signed_center_progress_m':actual,
            'minimum_progress_m':minimum,'passed':actual>=minimum,
            'measurement':'full_phase_signed_center_intervals;no_absolute_value_or_settling_filter'}
    result={'critical_semantics_passed':all(critical.values()) and all(p['passed'] for p in progress.values()),
        'critical_checks':critical,'positive_phase_progress':progress,
        'original_stress_status':original_report['status'],
        'original_precision_diagnostic_passed':original_report['diagnostic_checks_passed'],
        'stress_source_timing':'prospectively_policy_bound' if prospectively_bound else 'retrospective_diagnostic_not_mechanical_qualification',
        'original_failed_checks':deepcopy(original_report.get('reasons')),
        'precision_thresholds_modified':False,'original_report_modified':False,
        'scope':'semantic adjunct_only;original_v8_full_report_and_raw_source_remain_required'}
    if source_identity is None:
        # Preserve the standalone diagnostic API. This digest of calculated
        # floating-point statistics must not become a cross-runtime authority.
        result['original_report_sha256']=digest(original_report)
    else:
        result['original_report_source_binding']=deepcopy(source_identity)
        result['original_report_source_binding_sha256']=digest(source_identity)
        result['original_report_numeric_verification']='full_recomputation_with_unchanged_numerical_comparison'
    return result


def _stress_source_identity(run):
    """Hash sealed source bytes and declarations, never derived float statistics."""
    from .calibration_analysis import response_policy_sha256
    manifest=run['manifest']
    journal=run.get('journal_sha256')
    if (not isinstance(journal,str) or len(journal)!=64
            or any(char not in '0123456789abcdef' for char in journal)):
        raise ContractError('stress analysis needs its sealed raw journal SHA')
    controller=VelocityPIConfig.from_dict(manifest.get('execution_controller'))
    if manifest.get('execution_controller_sha256')!=controller.sha256:
        raise ContractError('stress source controller descriptor and SHA differ')
    version=response_policy_from_manifest(manifest)
    return {'schema_version':'fail2drive-stress-analysis-source-binding-1.0',
        'source_journal_file_sha256':journal,
        'tracking_protocol_sha256':digest(manifest.get('tracking_protocol')),
        'response_criteria_sha256':digest(manifest.get('response_criteria')),
        'response_policy_version':version,'response_policy_sha256':response_policy_sha256(version),
        'qualification_policy_sha256':digest(POLICY),
        'execution_controller_sha256':controller.sha256,
        'qualification_freeze_sha256':manifest.get('qualification_freeze_sha256'),
        'source_implementation_sha256':deepcopy(manifest.get('source_implementation_sha256'))}


def stress_source_report(run):
    """Recompute the UNCHANGED v8 analysis, including its precision failure."""
    manifest=run['manifest']
    if manifest.get('mode')!='tracking' or manifest.get('completed') is not True or manifest.get('cleanup_ok') is not True:
        raise ContractError('stress source is incomplete or cleanup was not confirmed')
    if (manifest.get('response_criteria')!=POLICY['mechanical_response_criteria']
            or response_policy_from_manifest(manifest)!=POLICY['mechanical_response_policy_version']
            or manifest.get('unverified_nominal_calibration_opt_in') is not True):
        raise ContractError('original stress criteria/policy/source role changed')
    report=analyze_calibration_records(run['records'],mode='tracking',completed=True,
        criteria=CalibrationCriteria(),tracking_protocol=manifest.get('tracking_protocol'),
        response_policy_version=response_policy_from_manifest(manifest),
        execution_controller=manifest.get('execution_controller'),
        execution_controller_sha256=manifest.get('execution_controller_sha256'))
    semantic=qualify_stress_semantics(report,prospectively_bound=bool(manifest.get('qualification_freeze_sha256')),
        source_identity=_stress_source_identity(run))
    if not semantic['critical_semantics_passed']:
        failed=[k for k,v in semantic['critical_checks'].items() if not v]
        failed.extend(k+'_signed_progress' for k,v in semantic['positive_phase_progress'].items() if not v['passed'])
        raise ContractError('stress critical semantics failed: '+str(failed))
    return report,semantic


def observed_motion_characterization(run):
    """Disclosure only. Actual peaks are neither clipped nor qualifying limits."""
    controller=VelocityPIConfig.from_dict(run['manifest']['execution_controller'])
    estimator=(CausalFeedback(20,forward_only=True,planar_stop_acquisition=True)
        if getattr(controller,'planar_stop_acquisition',False) else
        (CausalFeedback(20,forward_only=True) if controller.forward_velocity_projection else CausalFeedback(20)))
    sdk_peak=center_peak=jerk_peak=0.
    previous_acceleration=previous_acceleration_time=None
    launch_start=motion_time=None
    sdk_unavailable=[]
    for row in run['records']:
        if row.get('kind') not in ('initial_measurement','measurement'):continue
        obs=row['observation'];feedback=estimator.update(obs)
        a=obs['vehicle'].get('acceleration_world_mps2')
        if isinstance(a,(list,tuple)) and len(a)==3 and all(type(v) in (int,float) and math.isfinite(v) for v in a):
            sdk_peak=max(sdk_peak,math.hypot(*a[:2]))
        else:sdk_unavailable.append(obs['source']['world_frame'])
        if feedback is not None:
            center_peak=max(center_peak,math.hypot(*feedback.acceleration_xy_mps2))
            if previous_acceleration is not None:
                dt=feedback.acceleration_time_s-previous_acceleration_time
                if dt<=0:raise ContractError('center acceleration timestamps do not increase')
                jerk_peak=max(jerk_peak,math.hypot(*(b-a for a,b in zip(previous_acceleration,feedback.acceleration_xy_mps2)))/dt)
            previous_acceleration=feedback.acceleration_xy_mps2;previous_acceleration_time=feedback.acceleration_time_s
        audit=row.get('proposal_audit')
        if audit is not None and audit['calibration_target_speed_mps']>0:
            if launch_start is None:launch_start=audit['control_frame']['world_elapsed_s']
            v=obs['vehicle'].get('velocity_world_mps')
            if motion_time is None and isinstance(v,(list,tuple)) and math.hypot(*v[:2])>=CalibrationCriteria().min_launch_speed_mps:
                motion_time=obs['source']['world_elapsed_s']
    return {'scope':'descriptive_real_measurements_not_limits_or_a_precise_inverse_claim',
        'sdk_actor_acceleration_xy_norm_peak_mps2':sdk_peak if not sdk_unavailable else None,
        'sdk_acceleration_unavailable_frames':sdk_unavailable,
        'raw_center_second_difference_acceleration_norm_peak_mps2':center_peak,
        'raw_center_second_difference_jerk_norm_peak_mps3':jerk_peak,
        'first_positive_target_to_sdk_min_launch_speed_seconds':None if motion_time is None or launch_start is None else motion_time-launch_start,
        'motion_delay_speed_reference_mps':CalibrationCriteria().min_launch_speed_mps,
        'channels_have_distinct_measurement_points_and_finite_difference_errors':True}


def scope_declaration():
    return {'mechanical_runtime_qualified':True,'exact_static_inverse_calibrated':False,
        'actual_acceleration_limits_certified':False,'precise_0p05mps_creep_tracking_certified':False,
        'qualification_scope':POLICY['qualification_scope'],
        'official_operational_chain_verified_by_this_release':False,
        'official_route_success_or_benchmark_score_certified':False,
        'formal_evaluation_ready':False,
        'required_separate_operational_modes':['A_base','B_model'],
        'record_actual_sdk_and_center_acceleration_jerk_peaks_and_initial_motion_delay':True}
