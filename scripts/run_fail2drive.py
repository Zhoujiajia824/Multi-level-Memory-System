"""Launch one unchanged official route; preview by default, never start CARLA.

Development artifacts stay under test/; explicit evaluation runs use output/.
The official evaluator retains scenario, signal, timeout and scoring ownership.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_COMMIT = "bceb18afb7d62e06e990739e013e750d92ad7a88"
OFFICIAL_ARCHIVE_SHA256 = "a3bf593ee74fbef56069a27aba28640bcc0c0c2134d2b6c4c39444399650f970"
INTERFACE_FILES = (
    "leaderboard/leaderboard/leaderboard_evaluator.py",
    "leaderboard/leaderboard/autoagents/autonomous_agent.py",
    "leaderboard/leaderboard/autoagents/agent_wrapper.py",
    "leaderboard/leaderboard/envs/sensor_interface.py",
    "leaderboard/leaderboard/scenarios/scenario_manager.py",
    "leaderboard/leaderboard/scenarios/route_scenario.py",
    "leaderboard/leaderboard/utils/route_manipulation.py",
    "scenario_runner/srunner/scenariomanager/scenarioatomics/atomic_criteria.py",
    "scenario_runner/srunner/scenariomanager/carla_data_provider.py",
)
# These are the terminal strings produced by the pinned statistics_manager.py,
# not a new score threshold. A blocked, timed-out or incomplete drive is still
# a measurement; an agent/setup/simulator failure is not a completed test.
OFFICIAL_SCORED_STATUSES = frozenset(("Perfect","Completed","Failed",
    "Failed - Agent timed out","Failed - Agent deviated from the route",
    "Failed - Agent got blocked"))
OFFICIAL_ERROR_STATUSES = frozenset(("Failed - Agent crashed",
    "Failed - Agent couldn't be set up","Failed - Agent's sensors were invalid",
    "Failed - Simulation crashed"))


def read_json(path):
    def reject(value):
        raise ValueError("nonfinite JSON constant: "+value)
    return json.loads(Path(path).read_text(encoding="utf-8"),parse_constant=reject)


def verify_official(source, route):
    source, route = Path(source).resolve(), Path(route).resolve()
    relative = route.relative_to(source).as_posix()
    manifest_path = source.parent/(source.name+".source.json")
    manifest = read_json(manifest_path)
    if manifest.get("commit") != OFFICIAL_COMMIT or manifest.get("archive_sha256") != OFFICIAL_ARCHIVE_SHA256:
        raise ValueError("official devkit identity differs from the pinned release")
    verified = {}
    # Verify every source module, not just the entry points. The official
    # behavior tree imports scene modules dynamically at runtime.
    selected = sorted({key for key in manifest["files"] if key.endswith(".py")} | set(INTERFACE_FILES) | {relative})
    for name in selected:
        path = (source/name).resolve()
        path.relative_to(source)
        expected = manifest["files"].get(name)
        if expected is None or not path.is_file():
            raise ValueError("official source is missing: "+name)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("official source hash differs: "+name)
        verified[name] = actual
    nodes = ET.parse(route).getroot().findall("route")
    if len(nodes) != 1:
        raise ValueError("select an exact official single-route XML")
    route_id = int(nodes[0].attrib["id"])
    return route_id, {"commit":OFFICIAL_COMMIT,"archive_sha256":OFFICIAL_ARCHIVE_SHA256,
                      "verification":"all_official_python_and_selected_route_sha256",
                      "manifest":str(manifest_path),"verified_file_count":len(verified),
                      "route_sha256":verified[relative]}


def development_controller_test_context(runtime):
    """Test-only opt-in, not a shortcut to a verified execution release."""
    if "development_controller_test" not in runtime:
        return None
    # The ordinary stdlib-only preview path remains unchanged. Only this
    # explicit development request needs the pure local descriptor validator.
    source=str(ROOT/"src")
    if source not in sys.path:
        sys.path.insert(0,source)
    from ep_driver_fail2drive.controller_binding import validate_development_controller_test
    _,context=validate_development_controller_test(runtime,project_root=ROOT)
    return context


def normal_runtime_context(runtime):
    if 'runtime_profile' not in runtime:return None
    source=str(ROOT/'src')
    if source not in sys.path:sys.path.insert(0,source)
    from ep_driver_fail2drive.runtime_profile import normal_runtime_settings
    settings=normal_runtime_settings(runtime)
    return {**settings,'response_certificate_required':False,'runtime_response_verified':False,
        'empirical_control_union_enforced':False,'actuation_calibrated':False,
        'configuration_role':'explicit_normal_execution;source_geometry_and_native_physics_checked_at_setup'}


def build_runtime(config, args, route_output):
    runtime = deepcopy(config)
    if not isinstance(runtime.get("parameters"), dict) or not isinstance(runtime.get("models"), dict):
        raise ValueError("runtime config requires explicit parameters and models objects")
    normal=normal_runtime_context(runtime)
    if normal is None and not runtime.get("calibration_release"):
        raise ValueError("runtime config requires an independent calibration_release bundle")
    parameters = runtime["parameters"]
    mode = getattr(args, "execution_mode", None)
    group = getattr(args, "experiment_group", None)
    if group is not None:
        manual = ("execution_mode", "planner_backend", "mpc_trigger", "mpc_threshold",
                  "reflection_threshold", "reflection_parameter_mode")
        conflicts = ["--"+name.replace("_", "-") for name in manual if getattr(args, name, None) is not None]
        if conflicts:
            raise ValueError("--experiment-group sets the planning policy. Remove " + ", ".join(conflicts))
        if str(ROOT/"src") not in sys.path:
            sys.path.insert(0, str(ROOT/"src"))
        from nine_grid.pdm_config import bind_experiment
        mode = bind_experiment(parameters, group).execution_mode
    elif parameters.get("planner", {}).get("experiment_group") is not None:
        raise ValueError("For a saved group configuration specify --experiment-group explicitly")
    mode = mode or "A_base"
    runtime.update(execution_mode=mode, worker_python=str(args.worker_python.resolve()),
                   output_dir=str(route_output), video=args.video,purpose=getattr(args,"purpose","development"))
    runtime["parameters"].setdefault("clock",{}).update(physics_hz=20,planner_hz=args.planner_hz,fast_hz=1)
    backend = getattr(args, "planner_backend", None) or parameters.get("planner", {}).get("backend", "mpc")
    if backend not in ("mpc", "pdm", "pdm_mpc"):
        raise ValueError("unsupported Fail2Drive planner backend")
    parameters.setdefault("planner", {})["backend"] = backend
    for option, section, key in (("reflection_threshold", None, "reflection_threshold"),
                                 ("reflection_parameter_mode", None, "reflection_parameter_mode"),
                                 ("mpc_trigger", "mpc_trigger", "mode"),
                                 ("mpc_threshold", "mpc_trigger", "threshold")):
        value = getattr(args, option, None)
        if value is None:
            continue
        if backend == "mpc" or (section and backend != "pdm_mpc"):
            raise ValueError(f"{option} does not apply to {backend}")
        if option.endswith("threshold") and not (0 <= value <= 1 and (not section or value > 0)):
            raise ValueError(f"invalid {option}")
        pdm = parameters.setdefault("pdm", {})
        (pdm.setdefault(section, {}) if section else pdm)[key] = value
    if getattr(args, "debug_trajectories", False):
        if backend == "mpc":
            raise ValueError("--debug-trajectories requires pdm or pdm_mpc")
        parameters.setdefault("pdm", {})["debug_trajectories"] = True
    mpc = parameters.setdefault("mpc",{})
    mpc["step_s"] = .1
    # Numerical rollout resolution is independent of the two real20Hz frames
    # in each0.1s control segment. Preserve explicit evidence/configuration.
    numerical_substeps = mpc.setdefault("physics_substeps",5)
    if type(numerical_substeps) is not int or numerical_substeps < 1:
        raise ValueError("MPC numerical integration substeps must be a positive integer")
    if mode != "C_memory":
        runtime["memory_read_dir"] = None
    elif not runtime.get("memory_read_dir"):
        raise ValueError("C_memory requires an explicitly selected memory_read_dir")
    if mode != "A_base":
        roles = ("fast", "reflection") if group is None or mode=="C_memory" else ("fast",)
        for name in roles:
            settings = runtime["models"].get(name,{})
            if group is not None and (not isinstance(settings, dict)
                    or settings.get("backend") not in ("api", "server")
                    or not settings.get("model") or not settings.get("base_url")):
                raise ValueError(f"Experiment group {group} needs models.{name} with backend, model and base_url")
            model = settings.get("model",settings.get("model_name"))
            if model is not None and str(model).lower() not in ("qwen3-vl-32b","qwen3-vl-32b-instruct"):
                raise ValueError("both model roles must use the user-selected Qwen3-VL-32B")
    if backend in ("pdm", "pdm_mpc"):
        # Resolve the same snapshot for preview and execution. The SDK later
        # supplies measured geometry and controller support, never new weights.
        if str(ROOT/"src") not in sys.path:
            sys.path.insert(0, str(ROOT/"src"))
        from nine_grid.pdm_config import configure_pdm
        parameters["planner"]["mode"] = "formal" if runtime["purpose"] == "evaluation" else "development"
        runtime["parameters"] = configure_pdm(parameters)
        trigger = runtime["parameters"]["pdm"]["mpc_trigger"]
        if getattr(args, "mpc_threshold", None) is not None and trigger["mode"] != "threshold":
            raise ValueError("--mpc-threshold requires --mpc-trigger threshold")
        if getattr(args, "mpc_trigger", None) == "threshold" and getattr(args, "mpc_threshold", None) is None:
            raise ValueError("specify --mpc-threshold with --mpc-trigger threshold")
    development_controller_test_context(runtime)
    return runtime


def environment(args, route_output):
    env = dict(os.environ)
    source = args.fail2drive_root.resolve()
    simulator = args.simulator_root.resolve()
    libraries = [ROOT/"src",source,source/"leaderboard",source/"scenario_runner",simulator/"PythonAPI"/"carla"]
    env["PYTHONPATH"] = os.pathsep.join(map(str,libraries))+os.pathsep+env.get("PYTHONPATH","")
    env.update(SCENARIO_RUNNER_ROOT=str(source/"scenario_runner"),LEADERBOARD_ROOT=str(source/"leaderboard"),
               CARLA_ROOT=str(simulator),DATAGEN="0",PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1",CUDA_VISIBLE_DEVICES="",
               VIZ_PATH=str(route_output/"official_visualization"))
    return env


def code_provenance(runtime_config_path, runtime):
    """Archive actual development code, not just the last committed revision."""
    files = sorted((ROOT/"src").rglob("*.py"))
    files += [ROOT/"config"/"parameters.json",ROOT/"config"/"prompts.yaml",ROOT/"config"/"pdm.json",
              ROOT/"config"/"pdm_prompts.yaml",Path(__file__).resolve()]
    hashes = {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
              for path in files}
    def git(*args):
        result = subprocess.run(["git","--no-optional-locks","-C",str(ROOT),*args],text=True,capture_output=True,timeout=10)
        return result.stdout.strip() if result.returncode==0 else None
    revision = git("rev-parse","HEAD")
    status = git("status","--porcelain=v1","--untracked-files=all")
    encoded = json.dumps(runtime,ensure_ascii=False,allow_nan=False,indent=2).encode("utf-8")
    return {"git_revision":revision,"git_dirty":None if status is None else bool(status),
        "git_status_porcelain":status,"source_file_sha256":hashes,
        "selected_runtime_config":{"path":str(Path(runtime_config_path).resolve()),
            "sha256":hashlib.sha256(Path(runtime_config_path).read_bytes()).hexdigest()},
        "effective_runtime_config_sha256":hashlib.sha256(encoded).hexdigest(),
        "note":"Actual file hashes include uncommitted development changes; no Git mutation performed"}


def idle_preflight(args, env):
    """Read-only: official teardown destroys all sensors, so reject a shared world."""
    result = subprocess.run([str(args.evaluator_python),"-m","ep_driver_fail2drive.official_session",
                            "inspect","--host",args.host,"--port",str(args.port)],env=env,
                            text=True,capture_output=True,timeout=25)
    if result.returncode:
        raise RuntimeError("dedicated-world read-only preflight failed: "+result.stderr.strip())
    return json.loads(result.stdout)


def sdk_release_preflight(args, env, runtime, output):
    """Recompute the release in the actual evaluator Python before world access.

    The numeric environment passing the same loader does not establish that
    the SDK environment reproduces its floating-point artifact. This child
    reads local calibration sources only; it does not import CARLA or connect.
    """
    release_path=Path(runtime["calibration_release"]).resolve()
    receipt={"schema_version":"fail2drive-sdk-release-preflight-1.0","status":"failed",
        "evaluator_python":str(args.evaluator_python.resolve()),"release_path":str(release_path),
        "world_connected":False,"world_modified":False,"explicit_tick_calls":0}
    script="""import contextlib,json,sys
try:
    with contextlib.redirect_stdout(sys.stderr):
        from ep_driver_fail2drive.calibration_release import load_runtime_calibration_with_input_domain
        model,geometry,release,domain=load_runtime_calibration_with_input_domain(sys.argv[1])
    if 'carla' in sys.modules:
        raise RuntimeError('pure release preflight unexpectedly imported CARLA')
    if release.get('runtime_verified') is not True:
        raise RuntimeError('release did not authorize its bounded runtime controller')
    print(json.dumps({'status':'passed','python_version':sys.version.split()[0],
        'release_schema_version':release['schema_version'],
        'release_file_sha256':domain['release_file_sha256'],
        'execution_controller_sha256':release.get('execution_controller_sha256'),
        'runtime_verified':True,'formal_evaluation_ready':release.get('formal_evaluation_ready',False),
        'carla_imported':False},allow_nan=False))
except Exception as exc:
    print(json.dumps({'status':'failed','error_type':type(exc).__name__,'error':str(exc)},allow_nan=False))
    sys.exit(2)
"""
    started=time.monotonic()
    failure=None
    try:
        expected_hash=hashlib.sha256(release_path.read_bytes()).hexdigest()
        result=subprocess.run([str(args.evaluator_python.resolve()),"-c",script,str(release_path)],
            env=env,text=True,capture_output=True,timeout=240,cwd=str(ROOT))
        receipt.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        try:details=json.loads(result.stdout)
        except (TypeError,ValueError) as exc:
            raise RuntimeError("SDK release preflight emitted no valid JSON receipt") from exc
        receipt["result"]=details
        if (result.returncode!=0 or not isinstance(details,dict) or details.get("status")!="passed"
                or details.get("runtime_verified") is not True or details.get("carla_imported") is not False
                or details.get("release_file_sha256")!=expected_hash):
            message=(str(details.get("error_type","rejected"))+": "+str(details.get("error","receipt/hash mismatch"))
                     if isinstance(details,dict) else "invalid receipt")
            raise RuntimeError("SDK runtime release preflight failed: "+message)
        receipt["status"]="passed"
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        failure=exc
        receipt.update(error_type=type(exc).__name__,error=str(exc))
        if isinstance(exc,subprocess.TimeoutExpired):
            def decoded(value):
                return value.decode("utf-8",errors="replace") if isinstance(value,bytes) else value
            receipt.update(stdout=decoded(exc.stdout),stderr=decoded(exc.stderr),timeout_seconds=240)
    receipt["elapsed_wall_s"]=time.monotonic()-started
    _write_launch(Path(output)/"sdk_release_preflight.json",receipt)
    if failure is not None:
        raise RuntimeError(str(failure)+"; see "+str(Path(output)/"sdk_release_preflight.json")) from failure
    return receipt


def sdk_normal_reference_preflight(args,env,runtime,output):
    """Read geometry/unit references in the SDK interpreter, without response authority."""
    settings=normal_runtime_context(runtime)
    if settings is None:raise ValueError('native reference preflight requires its explicit profile')
    path=Path(settings['reference_bundle']).resolve()
    receipt={'schema_version':'fail2drive-sdk-native-reference-preflight-1.0','status':'failed',
        'world_connected':False,'world_modified':False,'explicit_tick_calls':0,
        'evaluator_python':str(args.evaluator_python.resolve()),'reference_bundle':str(path),
        'runtime_response_verified':False,'response_certificate_required':False}
    script="""import contextlib,json,sys
try:
    config=json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        from ep_driver_fail2drive.runtime_profile import load_normal_runtime_reference
        from ep_driver_fail2drive.controller_binding import bind_normal_execution_controller
        reference,geometry,proof=load_normal_runtime_reference(config)
        controller,binding=bind_normal_execution_controller(config)
    if 'carla' in sys.modules:raise RuntimeError('pure native reference preflight imported CARLA')
    print(json.dumps({'status':'passed','carla_imported':False,'python_version':sys.version.split()[0],
        'reference_bundle_file_sha256':proof['reference_bundle_file_sha256'],
        'execution_controller_sha256':controller.sha256,'runtime_response_verified':False,
        'geometry_reference_loaded':True},allow_nan=False))
except Exception as exc:
    print(json.dumps({'status':'failed','error_type':type(exc).__name__,'error':str(exc)},allow_nan=False));sys.exit(2)
"""
    started=time.monotonic();failure=None
    try:
        expected_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        payload={'runtime_profile':runtime['runtime_profile'],'execution_controller':runtime.get('execution_controller')}
        result=subprocess.run([str(args.evaluator_python.resolve()),'-c',script],
            input=json.dumps(payload,allow_nan=False),env=env,text=True,capture_output=True,timeout=240,cwd=str(ROOT))
        receipt.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        details=json.loads(result.stdout);receipt['result']=details
        if (result.returncode or not isinstance(details,dict) or details.get('status')!='passed' or details.get('carla_imported') is not False
                or details.get('reference_bundle_file_sha256')!=expected_hash
                or details.get('geometry_reference_loaded') is not True
                or details.get('runtime_response_verified') is not False):
            raise RuntimeError('SDK native geometry/reference preflight failed')
        receipt['status']='passed'
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        failure=exc;receipt.update(error_type=type(exc).__name__,error=str(exc))
    receipt['elapsed_wall_s']=time.monotonic()-started
    _write_launch(Path(output)/'sdk_normal_reference_preflight.json',receipt)
    if failure is not None:raise RuntimeError(str(failure)) from failure
    return receipt


def _write_launch(path,value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    temporary.replace(path)


def wait_owned_evaluator(process, *, grace_s):
    """SIGINT requests official teardown; only this spawned child can be killed."""
    try:
        return process.wait(),False,{"forced_kill":False}
    except KeyboardInterrupt:
        pass
    started=time.monotonic();deadline=started+grace_s
    lifecycle={"interrupt_requested":True,"interrupt_grace_s":grace_s,"forced_kill":False,
               "repeated_interrupts":0}
    if process.poll() is None:
        try:process.send_signal(signal.SIGINT)
        except ProcessLookupError:pass
    while process.poll() is None and time.monotonic()<deadline:
        try:process.wait(timeout=min(30.,max(.01,deadline-time.monotonic())))
        except subprocess.TimeoutExpired:continue
        except KeyboardInterrupt:
            lifecycle["repeated_interrupts"]+=1
    if process.poll() is None:
        process.kill();process.wait(timeout=10.)
        lifecycle["forced_kill"]=True
    lifecycle["interrupt_cleanup_wall_s"]=time.monotonic()-started
    return process.returncode,True,lifecycle


def post_run_cleanup(args,env,launch_path):
    """The SDK helper restores only a proven, empty, finished official world."""
    try:
        result=subprocess.run([str(args.evaluator_python),"-m","ep_driver_fail2drive.official_session",
            "cleanup","--host",args.host,"--port",str(args.port),"--launch",str(launch_path)],
            env=env,text=True,capture_output=True,timeout=180.)
        if result.stdout.strip():
            receipt=json.loads(result.stdout)
            if not isinstance(receipt,dict):raise ValueError("cleanup receipt is not a JSON object")
            receipt["sdk_cleanup_returncode"]=result.returncode
        else:raise RuntimeError(result.stderr.strip() or "SDK cleanup returned no receipt")
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        receipt={"status":"cleanup_helper_failed","settings_restored":False,"world_modified":None,
                 "error_type":type(exc).__name__,"error":str(exc),"scoring_modified":False}
    _write_launch(launch_path.parent/"post_run_cleanup.json",receipt)
    return receipt


def recording_receipt(output,tag,requested):
    """Verify only this run's owned recorder files, never infer API success."""
    directory=output/"recorder"/tag
    receipt={"requested":bool(requested),"directory":str(directory),"scoring_modified":False,
        "official_api_return":None,"official_api_return_source":"not_exposed_by_unchanged_official_evaluator"}
    if not requested:return {**receipt,"status":"not_requested","files":[]}
    files=[]
    for path in sorted(directory.glob("*_rep0.log")):
        resolved=path.resolve()
        if not resolved.is_relative_to(directory.resolve()):
            raise ValueError("recorder artifact escaped this owned run directory")
        if resolved.is_file():
            files.append({"path":resolved.relative_to(output).as_posix(),"bytes":resolved.stat().st_size})
    nonempty=bool(files) and all(item["bytes"]>0 for item in files)
    return {**receipt,"status":"nonempty_owned_files_present" if nonempty else "missing_or_empty_recorder_files",
            "files":files,"nonempty_files_verified":nonempty,
            "format_and_replay_verified":False,
            "note":"File existence/size is verified; this does not claim recorder format or replay validity"}


def official_checkpoint_receipt(path,route_id):
    """Read the exact single official result without changing its scores/status."""
    path=Path(path)
    receipt={"path":str(path),"official_commit":OFFICIAL_COMMIT,
        "status_contract":"pinned_statistics_manager_and_route_parser",
        "expected_record_id":f"RouteScenario_{route_id}_rep0",
        "classification":"invalid_checkpoint","valid_measurement":False,
        "scoring_modified":False}
    def unique_pairs(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError("duplicate JSON key: "+key)
            result[key]=value
        return result
    def reject_constant(value):raise ValueError("nonfinite JSON constant: "+value)
    try:
        raw=path.read_bytes()
        receipt.update(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        data=json.loads(raw.decode("utf-8"),parse_constant=reject_constant,object_pairs_hook=unique_pairs)
        if not isinstance(data,dict):raise ValueError("checkpoint is not a JSON object")
        checkpoint=data.get("_checkpoint")
        if not isinstance(checkpoint,dict):raise ValueError("missing official _checkpoint object")
        records=checkpoint.get("records")
        receipt.update(entry_status=data.get("entry_status"),progress=checkpoint.get("progress"),
                       record_count=len(records) if isinstance(records,list) else None)
        if not isinstance(records,list) or len(records)!=1 or not isinstance(records[0],dict):
            raise ValueError("checkpoint must contain the selected single route record")
        record=records[0]
        receipt.update(record_id=record.get("route_id"),route_status=record.get("status"))
        if record.get("route_id")!=receipt["expected_record_id"] or type(record.get("index")) is not int or record["index"]!=0:
            raise ValueError("checkpoint route identity/index does not match this single repetition")
        status=record.get("status")
        # Finished/eligible alone is insufficient: the official evaluator can
        # produce both of them after an AgentError while exiting with code0.
        if isinstance(status,str) and status in OFFICIAL_ERROR_STATUSES:
            return {**receipt,"classification":"official_execution_failure"}
        if not isinstance(status,str) or status not in OFFICIAL_SCORED_STATUSES:
            raise ValueError("official route status is unknown or not terminal")
        if data.get("entry_status")!="Finished" or data.get("eligible") is not True:
            raise ValueError("official entry is not a finished eligible result")
        progress=checkpoint.get("progress")
        if not isinstance(progress,list) or len(progress)!=2 or any(type(v) is not int for v in progress) or progress!=[1,1]:
            raise ValueError("official single-route checkpoint processing is incomplete")
        global_record=checkpoint.get("global_record")
        if not isinstance(global_record,dict) or global_record.get("status") not in ("Perfect","Completed","Failed"):
            raise ValueError("missing or invalid official global record")
        for owner,key in ((record,"scores"),(global_record,"scores_mean")):
            scores=owner.get(key)
            if not isinstance(scores,dict) or any(type(scores.get(name)) not in (int,float)
                    or not math.isfinite(scores[name]) for name in ("score_route","score_penalty","score_composed")):
                raise ValueError("missing or nonfinite official "+key)
        return {**receipt,"classification":"valid_scored_result","valid_measurement":True}
    except FileNotFoundError as exc:
        return {**receipt,"classification":"missing_checkpoint","error":str(exc)}
    except (OSError,UnicodeError,ValueError,TypeError,OverflowError) as exc:
        return {**receipt,"error_type":type(exc).__name__,"error":str(exc)}


def finalize_owned_run(args,env,launch_path,*,route_id,returncode,interrupted,lifecycle,
                       development_controller_status=None,normal_runtime_status=None):
    """Collect owned teardown evidence before interpreting the official score."""
    output=launch_path.parent;tag=f"{route_id:04d}";artifact_errors=[]
    try:
        recorder=recording_receipt(output,tag,args.record)
    except (OSError,ValueError,RuntimeError) as exc:
        recorder={"requested":bool(args.record),"status":"recording_verification_failed",
                  "nonempty_files_verified":False,"scoring_modified":False,"error":str(exc)}
    try:_write_launch(output/"recording_receipt.json",recorder)
    except OSError as exc:artifact_errors.append({"receipt":"recording_receipt.json","error":str(exc)})
    try:
        cleanup=post_run_cleanup(args,env,launch_path)
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        cleanup={"status":"cleanup_unconfirmed","settings_restored":None,
                 "scoring_modified":False,"error":str(exc)}
        try:_write_launch(output/"post_run_cleanup.json",cleanup)
        except OSError as write_error:artifact_errors.append({"receipt":"post_run_cleanup.json","error":str(write_error)})
    # The official result is deliberately read after teardown, including when
    # it is missing/corrupt. No failure here may skip owned-world cleanup.
    official=official_checkpoint_receipt(output/"res"/(tag+"_res.json"),route_id)
    recording_ok=not args.record or recorder.get("nonempty_files_verified") is True
    measurement_complete=not interrupted and returncode==0 and official["valid_measurement"]
    operational_ok=measurement_complete and recording_ok and cleanup.get("settings_restored") is True and not artifact_errors
    code=130 if interrupted else (returncode if returncode!=0 else (0 if operational_ok else 2))
    receipt={"schema_version":"fail2drive-operational-receipt-1.0","purpose":args.purpose,
        "experiment_group":getattr(args, "experiment_group", None),
        "classification":"interrupted" if interrupted else ("completed" if operational_ok else "operational_failure"),
        "operational_ok":bool(operational_ok),"measurement_complete":bool(measurement_complete),
        "interrupted":bool(interrupted),"launcher_returncode":code,"child_returncode":returncode,
        "child_lifecycle":lifecycle,"official_result":official,
        "recording_ok":recording_ok,"settings_restored":cleanup.get("settings_restored"),
        "artifact_errors":artifact_errors,"classified_after_cleanup":True,"scoring_modified":False,
        "note":"Operational completion is independent of route success and score magnitude; official result bytes are unchanged"}
    if development_controller_status is not None:
        receipt.update(development_controller_test_status=deepcopy(development_controller_status),
            runtime_verified=False,current_controller_response_verified=False,
            formal_evaluation_ready=False,formal_measurement_complete=False,
            score_use="development_unverified_controller_diagnostic_only")
    if normal_runtime_status is not None:
        receipt.update(normal_runtime_profile=deepcopy(normal_runtime_status),runtime_response_verified=False,
            actuation_calibrated=False)
    _write_launch(output/"operational_receipt.json",receipt)
    if not operational_ok:
        print(json.dumps({"operational_status":receipt["classification"],"official_result":official["classification"],
            "route_status":official.get("route_status"),"recording_status":recorder["status"],
            "cleanup_status":cleanup.get("status"),"receipt":str(output/"operational_receipt.json"),
            "official_score_modified":False}),file=sys.stderr,flush=True)
    return code


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--fail2drive-root",type=Path,required=True)
    value.add_argument("--simulator-root",type=Path,required=True)
    value.add_argument("--evaluator-python",type=Path,required=True)
    value.add_argument("--worker-python",type=Path,required=True)
    value.add_argument("--config",type=Path,required=True)
    value.add_argument("--routes",type=Path,required=True)
    value.add_argument("--output-dir",type=Path,required=True)
    value.add_argument("--purpose",choices=["development","evaluation"],default="development",
                       help="development writes under test/; evaluation writes under output/")
    value.add_argument("--host",default="127.0.0.1")
    value.add_argument("--port",type=int,default=39000,choices=[39000])
    value.add_argument("--traffic-manager-port",type=int,default=39003,choices=[39003])
    value.add_argument("--seed",type=int,default=1)
    value.add_argument("--experiment-group", type=int, choices=range(1, 6),
                       help="1 fixed PDM, 2 model PDM, 3 + ordinary MPC, 4 + APF, 5 + memory reflection")
    value.add_argument("--planner-backend", choices=("mpc","pdm","pdm_mpc"),
                       help="Override runtime backend. Existing configurations default to mpc.")
    value.add_argument("--debug-trajectories", action="store_true",
                       help="draw candidates on capture overlays only, never on model input or retrieval keys")
    value.add_argument("--mpc-trigger", choices=("non_perfect","always","threshold","off"))
    value.add_argument("--mpc-threshold", type=float)
    value.add_argument("--reflection-threshold", type=float)
    value.add_argument("--reflection-parameter-mode", choices=("discrete","continuous"))
    value.add_argument("--planner-hz",type=int,choices=[1,2,10],default=10)
    value.add_argument("--execution-mode",choices=["A_base","B_model","C0_reflection","C_memory"],
                       help="Manual mode only, defaults to A_base")
    value.add_argument("--video",action=argparse.BooleanOptionalAction,default=True)
    value.add_argument("--record",action="store_true")
    value.add_argument("--run",action="store_true",help="otherwise preview only; no simulator connection or file writes")
    return value


def run(args):
    if args.seed < 0 or args.host not in ("127.0.0.1","localhost"):
        raise ValueError("use a nonnegative seed and the user's local dedicated simulator")
    output = args.output_dir.resolve()
    purpose=getattr(args,"purpose","development")
    if purpose not in ("development","evaluation"):
        raise ValueError("purpose must be development or evaluation")
    allowed=(ROOT/("test" if purpose=="development" else "output")).resolve()
    if output==allowed or not output.is_relative_to(allowed):
        raise ValueError(purpose+" requires a fresh single-run directory below "+str(allowed))
    if output.exists():
        raise ValueError("use a fresh output directory; experiment evidence is never overwritten")
    route = args.routes if args.routes.is_absolute() else args.fail2drive_root/args.routes
    route_id, official = verify_official(args.fail2drive_root,route)
    tag = f"{route_id:04d}"
    route_output = output/"agent_runs"/tag
    runtime = build_runtime(read_json(args.config),args,route_output)
    development_status=development_controller_test_context(runtime)
    normal_status=normal_runtime_context(runtime)
    runtime_path = output/"run"/(tag+"_agent_runtime.json")
    tm_seed = route_id%1000+10000*args.seed
    evaluator = args.fail2drive_root.resolve()/"leaderboard"/"leaderboard"/"leaderboard_evaluator.py"
    command = [str(args.evaluator_python.resolve()),str(evaluator),"--host",args.host,"--port",str(args.port),
        "--traffic-manager-port",str(args.traffic_manager_port),"--traffic-manager-seed",str(tm_seed),
        "--timeout","300","--track","MAP","--routes",str(route.resolve()),"--repetitions","1",
        "--agent",str(ROOT/"src"/"ep_driver_fail2drive"/"agent.py"),"--agent-config",str(runtime_path),
        "--checkpoint",str(output/"res"/(tag+"_res.json")),"--debug-checkpoint",str(output/"out"/(tag+"_live.txt")),"--debug","0"]
    if args.record:
        command += ["--record",str(output/"recorder"/tag)]
    provenance = code_provenance(args.config,runtime)
    mode = runtime["execution_mode"]
    preview = {"command":command,"experiment_group":runtime["parameters"]["planner"].get("experiment_group"),"official":official,"code_provenance":provenance,
               "route_id":route_id,"traffic_manager_seed":tm_seed,
               "output_dir":str(output),"purpose":purpose,"execution_mode":mode,"dry_run":not args.run,
               "custom_episode_limit":None,"simulator_started_by_launcher":False,
               "truth_input_scope":"privileged local current actor state; research evaluation, not sensor-only leaderboard submission"}
    parameters = runtime["parameters"]
    backend = parameters["planner"]["backend"]
    preview["planner_backend"] = backend
    preview["planner_hz"] = parameters["clock"]["planner_hz"]
    if backend in ("pdm", "pdm_mpc"):
        policy = parameters["pdm"]
        preview["planning_policy"] = dict(
            parameter_version=parameters["parameter_version"], model_protocol=parameters["models"]["output_protocol_version"],
            mpc_trigger=policy["mpc_trigger"] if backend == "pdm_mpc" else {"mode":"off"},
            model_enabled=mode!="A_base",
            apf_enabled=backend=="pdm_mpc" and policy["refinement"]["apf_enabled"],
            debug_trajectories=policy["debug_trajectories"],
            reflection_enabled=mode in ("C0_reflection", "C_memory"),
            reflection_threshold=policy["reflection_threshold"],
            reflection_parameter_mode=policy["reflection_parameter_mode"],
            memory_read_only=mode=="C_memory")
    if development_status is not None:
        preview.update(development_controller_test_status=development_status,
            runtime_verified=False,current_controller_response_verified=False,
            formal_evaluation_ready=False,formal_measurement_complete=False,
            score_use="development_unverified_controller_diagnostic_only")
    if normal_status is not None:
        preview.update(normal_runtime_profile=normal_status,runtime_response_verified=False,actuation_calibrated=False)
    print(json.dumps(preview,ensure_ascii=False,indent=2),flush=True)
    if not args.run:
        return 0
    env = environment(args,route_output)
    # Reserve only this fresh run's artifact directory. A failed SDK-only
    # recomputation leaves an honest diagnostic before any CARLA read/write.
    output.mkdir(parents=True,exist_ok=False)
    sdk_preflight=(sdk_normal_reference_preflight(args,env,runtime,output) if normal_status is not None
                   else sdk_release_preflight(args,env,runtime,output))
    preflight = idle_preflight(args,env)
    for folder in ("run","res","out","recorder"):
        (output/folder).mkdir(parents=True,exist_ok=False)
    if args.record:
        # Official start_recorder appends /<route.name>_rep0.log to args.record.
        # Creating only the parent silently leaves the requested target absent.
        (output/"recorder"/tag).mkdir(exist_ok=False)
    runtime_path.write_text(json.dumps(runtime,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    if os.name != "nt":
        runtime_path.chmod(0o600)
    launch_path=output/"launch.json"
    launch={**preview,"sdk_release_preflight":sdk_preflight,"preflight":preflight}
    _write_launch(launch_path,launch)
    # Own only this subprocess. No process-name kills or simulator restarts.
    process = subprocess.Popen(command,env=env,cwd=str(args.fail2drive_root.resolve()),start_new_session=os.name!="nt")
    launch["child_process"]={"pid":process.pid,"ownership":"launcher_spawned_child","exited":False}
    _write_launch(launch_path,launch)
    # A pending source-bound worker call can take240s and official RPCs300s.
    # Leave another120s for owned worker/video/scenario teardown, still bounded.
    grace=420.
    returncode,interrupted,lifecycle=wait_owned_evaluator(process,grace_s=grace)
    launch["child_process"].update(exited=True,returncode=returncode,**lifecycle)
    _write_launch(launch_path,launch)
    finalization=dict(route_id=route_id,returncode=returncode,interrupted=interrupted,lifecycle=lifecycle)
    if development_status is not None:
        finalization["development_controller_status"]=development_status
    if normal_status is not None:
        finalization['normal_runtime_status']=normal_status
    return finalize_owned_run(args,env,launch_path,**finalization)


def main(argv=None):
    try:
        return run(parser().parse_args(argv))
    except (ValueError,KeyError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print(json.dumps({"error_type":type(exc).__name__,"error":str(exc),"formal_evaluation_ready":False}),file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
