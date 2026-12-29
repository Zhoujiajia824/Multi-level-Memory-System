"""Bind an execution algorithm to an already independently verified release.

This module grants no calibration authority. The caller must first load and
recompute the release from its sealed physical sources.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from pathlib import Path

from .contracts import ContractError


def bind_normal_execution_controller(config):
    """Explicit PI selection without borrowing a response certificate's authority."""
    from .runtime_profile import normal_runtime_settings
    from .velocity_servo import VelocityPIConfig
    if normal_runtime_settings(config) is None:
        raise ContractError('normal execution binding requires the explicit native-physics profile')
    controller=VelocityPIConfig.from_dict(config.get('execution_controller'))
    config['execution_controller']=deepcopy(controller.to_dict())
    return controller,{'schema_version':'fail2drive-native-execution-controller-binding-1.0',
        'verification_status':'explicit_configuration_not_response_certificate',
        'execution_controller':deepcopy(controller.to_dict()),'execution_controller_sha256':controller.sha256,
        'runtime_response_verified':False,'actuation_calibrated':False,
        'changes_planner_trajectory':False,'counted_as_planning':False}


def bind_verified_execution_controller(config, release):
    """Reject a controller override; record the authenticated active algorithm."""
    if "development_controller_test" in config:
        raise ContractError("development controller tests cannot use the verified execution binding")
    requested = config.get("execution_controller")
    if release.get("schema_version") not in ("fail2drive-runtime-controller-4.1", "fail2drive-runtime-controller-4.2"):
        if requested is not None:
            raise ContractError("this calibration release does not verify the requested execution algorithm")
        return None, None

    from .velocity_servo import VelocityPIConfig

    if release.get("runtime_verified") is not True:
        raise ContractError("execution algorithm binding requires an independently verified runtime release")
    descriptor = release.get("execution_controller")
    controller = VelocityPIConfig.from_dict(descriptor)
    digest = controller.sha256
    replay = release.get("current_controller_replay") or {}
    if (release.get("execution_controller_sha256") != digest
            or replay.get("execution_controller") != controller.to_dict()
            or replay.get("execution_controller_sha256") != digest):
        raise ContractError("runtime execution algorithm differs from its independently replayed controller")
    if requested is not None:
        override = VelocityPIConfig.from_dict(requested)
        if override.to_dict() != controller.to_dict():
            raise ContractError("runtime execution algorithm parameters differ from the verified release")
    # The explicitly selected release supplies the active implementation when
    # no redundant override was entered. Persist it in the effective worker
    # configuration and execution audit rather than silently using defaults.
    config["execution_controller"] = deepcopy(controller.to_dict())
    binding = {"schema_version": "fail2drive-execution-controller-binding-1.0",
        "verification_status": "verified_release_algorithm_binding",
        "release_schema_version": release["schema_version"],
        "execution_controller": deepcopy(controller.to_dict()),
        "execution_controller_sha256": digest,
        "source": "independently_recomputed_release",
        "explicit_configuration_override_present": requested is not None,
        "changes_planner_trajectory": False,
        "counted_as_planning": False}
    return controller, binding


def validate_development_controller_test(config, *, project_root=None):
    """Validate a test-only request; this grants no physical response authority.

    Launcher and SDK Agent apply the same policy independently. Resolve the
    output against the real project root, not a potentially escaping test/
    symlink. An absent flag retains the original path; null/disabled/partial
    flags are not implicit permission to test an unverified controller.
    """
    if not isinstance(config,Mapping):
        raise ContractError("development controller configuration must be an object")
    if "development_controller_test" not in config:
        return None,None
    flag=config["development_controller_test"]
    required={"enabled","unverified_controller_acknowledged","execution_controller_sha256"}
    if (not isinstance(flag,Mapping) or set(flag)!=required or flag["enabled"] is not True
            or flag["unverified_controller_acknowledged"] is not True):
        raise ContractError("development controller test requires its exact explicit acknowledgement fields")
    if config.get("purpose")!="development":
        raise ContractError("unverified execution controllers are restricted to development purpose")
    raw_output=config.get("output_dir")
    if not isinstance(raw_output,str) or not raw_output.strip():
        raise ContractError("development controller test requires an explicit absolute output directory")
    output=Path(raw_output)
    if not output.is_absolute():
        raise ContractError("development controller test output must be absolute")
    root=(Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]).resolve()
    allowed=root/"test"
    output=output.resolve()
    if output==allowed or not output.is_relative_to(allowed):
        raise ContractError("development controller test output must resolve strictly below this repository's test directory")
    from .velocity_servo import VelocityPIConfig
    controller=VelocityPIConfig.from_dict(config.get("execution_controller"))
    digest=flag["execution_controller_sha256"]
    if (not isinstance(digest,str) or len(digest)!=64
            or any(c not in "0123456789abcdef" for c in digest) or digest!=controller.sha256):
        raise ContractError("development execution controller differs from its explicitly acknowledged SHA")
    return controller,{"schema_version":"fail2drive-development-controller-test-1.0",
        "verification_status":"explicit_unverified_development_test",
        "execution_controller":deepcopy(controller.to_dict()),"execution_controller_sha256":digest,
        "purpose":"development","output_dir":str(output),
        "runtime_verified":False,"current_controller_response_verified":False,
        "formal_evaluation_ready":False,"formal_measurement_complete":False,
        "reference_role":"steering_and_measured_domain_reference_only",
        "changes_planner_trajectory":False,"counted_as_planning":False,
        "note":"Descriptor integrity and test-only scope are checked; no new controller response or release is certified"}


def bind_development_execution_controller(config, release):
    """Bind a candidate only after the caller recomputed its4.0 reference.

    The source release remains unchanged and verified for its original
    controller. Its role here is explicitly a steering/domain reference;
    neither its passing label nor its replay verifies this new controller.
    """
    controller,binding=validate_development_controller_test(config)
    if controller is None:
        return None,None
    if (not isinstance(release,Mapping) or release.get("schema_version")!="fail2drive-runtime-controller-4.0"
            or release.get("runtime_verified") is not True
            or release.get("independent_closed_loop_passed") is not True):
        raise ContractError("development controller test requires an independently recomputed legacy4.0 reference")
    replay=release.get("current_controller_replay")
    if (not isinstance(replay,Mapping) or replay.get("current_follower_commands_reproduced") is not True
            or any(key in release or key in replay for key in ("execution_controller","execution_controller_sha256"))):
        raise ContractError("development controller reference must retain the verified legacy execution algorithm")
    binding.update(reference_release_schema_version=release["schema_version"],
        reference_release_runtime_verified=True,
        reference_response_evidence_sha256=release.get("response_evidence_sha256"),
        reference_source_verification="caller_recomputed_sealed_reference_not_current_controller_response")
    # Keep effective descriptor values canonical; never rewrite the source
    # reference release or insert a fake current runtime_verified=true label.
    config["execution_controller"]=deepcopy(controller.to_dict())
    return controller,binding
