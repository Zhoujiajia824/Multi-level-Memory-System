"""Python 3.12 launch preparation; never advances or scores a CARLA world."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from .official_source import OFFICIAL_COMMIT, PROTOCOL, select_routes, verify_source

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'ep-driver-bench2drive-runtime-v1'
INPUT_PROTOCOL = 'privileged_current_state_and_rgb;not_sensor_leaderboard_equivalent'


def absolute(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            result.update(part)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+value)))


def build_plan(config_path, **overrides):
    config = read_json(absolute(config_path))
    if config.get('schema') != SCHEMA or config.get('official_commit') != OFFICIAL_COMMIT:
        raise ValueError('Use the pinned legacy220 Bench2Drive runtime configuration')
    config.update({key: value for key, value in overrides.items() if value is not None})
    if config.get('execution_mode') not in ('A_base', 'B_model'):
        raise ValueError('execution_mode must be A_base or B_model')
    if config.get('planner_hz') not in (1, 2, 10) or type(config.get('planner_hz')) is not int:
        raise ValueError('planner_hz must be 1, 2 or 10')
    if config.get('reflection_memory_dir') or any(config.get(key) for key in ('retrieve', 'write_memory')):
        raise ValueError('This A/B integration does not read or write a memory library')
    if any(key in config for key in ('duration', 'episode_seconds', 'simulation_seconds_limit')):
        raise ValueError('Official task termination cannot have a project duration limit')
    if type(config.get('repetitions')) is not int or config['repetitions'] < 1:
        raise ValueError('repetitions must be a positive integer, not an independent seed claim')
    if type(config.get('traffic_manager_seed')) is not int or config['traffic_manager_seed'] < 0:
        raise ValueError('traffic_manager_seed must be a nonnegative integer')
    ports = [config.get('rpc_port', 41000)+i for i in range(3)]+[config.get('tm_port', 41003)]
    if any(type(p) is not int or not 1024 <= p <= 65535 for p in ports) or len(set(ports)) != 4:
        raise ValueError('RPC, streaming, secondary and TM ports must be distinct valid ports')
    timeout, worker_timeout = config.get('agent_timeout_s', 600), config.get('worker_timeout_s', 480)
    if (type(timeout) not in (int, float) or type(worker_timeout) not in (int, float)
            or not math.isfinite(timeout) or not math.isfinite(worker_timeout)
            or not 0 < worker_timeout < timeout):
        raise ValueError('The bounded worker timeout must be below the official agent watchdog')
    for key in ('official_root', 'carla_root', 'parameters_path', 'models_path', 'prompts_path'):
        if config.get(key):
            config[key] = str(absolute(config[key]))
    source = verify_source(config['official_root'])
    routes = select_routes(config['official_root'], config.get('route_set', 'legacy220'), config.get('route_subset'))
    config['route_subset'] = routes['selected_ids'] if routes['subset'] else []
    config['input_protocol'] = INPUT_PROTOCOL
    config['official_timeout_s'] = timeout
    config['reflection_enabled'] = config['execution_mode'] == 'B_model' and config.get('reflection_enabled', True)
    if config['execution_mode'] == 'A_base':
        config['models_path'] = config['prompts_path'] = None
    required = ('parameters_path', 'models_path', 'prompts_path') if config['execution_mode'] == 'B_model' else ('parameters_path',)
    for key in required:
        if not config.get(key) or not Path(config[key]).is_file():
            raise ValueError('Missing input file: '+key)
    parameters = read_json(config['parameters_path'])
    dino_model = absolute(config.get('dino_model', parameters['dino']['model']))
    config['dino_model'] = str(dino_model)
    default_output = absolute(config.get('output_dir', 'output/bench2drive'))
    if overrides.get('output_dir') is None:
        default_output = default_output/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+config['execution_mode'])
    if not default_output.is_relative_to(ROOT/'output'):
        raise ValueError('Run artifacts must be under this branch output/ directory')
    config['output_dir'] = str(default_output)
    files = {key: digest(config[key]) for key in required}
    dino_files = {name: digest(dino_model/name) for name in
                  ('config.json', 'preprocessor_config.json', 'model.safetensors') if (dino_model/name).is_file()}
    code_files = [*sorted((ROOT/'src/nine_grid').glob('*.py')),
                  *sorted((ROOT/'src/ep_driver_bench2drive').glob('*.py')), ROOT/'scripts/run_bench2drive.py']
    code_hashes = {str(path.relative_to(ROOT)): digest(path) for path in code_files if path.is_file()}
    identity = dict(runtime=config, protocol=PROTOCOL, routes_sha256=routes['sha256'],
        source_commit=source['official_commit'], input_sha256=files, dino_sha256=dino_files, adapter_sha256=code_hashes)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(config=config, source=source, routes=routes, fingerprint=fingerprint,
        fingerprint_inputs=identity, connected_to_carla=False, executed=False)


def _executable(value):
    result = shutil.which(value) or str(absolute(value))
    if not Path(result).is_file():
        raise ValueError('Python executable does not exist: '+result)
    return result


def runtime_environment(plan):
    config = plan['config']
    root = Path(config['official_root'])
    env = dict(os.environ)
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT/'src'), str(root), str(root/'leaderboard'),
        str(root/'scenario_runner'), str(Path(config['carla_root'])/'PythonAPI/carla')]),
        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='',
        CARLA_ROOT=config['carla_root'], SCENARIO_RUNNER_ROOT=str(root/'scenario_runner'),
        LEADERBOARD_ROOT=str(root/'leaderboard'), IS_BENCH2DRIVE='True',
        SAVE_PATH=str(Path(config['output_dir'])/'official_visualization'),
        VIZ_PATH=str(Path(config['output_dir'])/'official_visualization'), PYGAME_HIDE_SUPPORT_PROMPT='1')
    env['PATH'] = str(Path(_executable(config['sdk_python'])).parent)+os.pathsep+env.get('PATH', '')
    return env


def preflight(plan):
    """Read-only imports and weight checks, with no CARLA Client or inference."""
    config = plan['config']
    simulator = Path(config['carla_root'])
    if (simulator/'VERSION').read_text().strip() != '0.9.15':
        raise ValueError('Use standard CARLA 0.9.15, not the Fail2Drive custom build')
    for relative in ('CarlaUE4.sh', 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'):
        if not (simulator/relative).is_file():
            raise ValueError('Missing standard simulator artifact: '+relative)
    env = runtime_environment(plan)
    sdk = _executable(config['sdk_python'])
    worker = _executable(config['worker_python'])
    code = ("import sys,json,carla,importlib,pkg_resources,shutil;"
        "import numpy,networkx,shapely,cv2,py_trees,dictor,transforms3d,psutil,xmlschema,ephem;"
        "m=importlib.import_module('carla.libcarla');"
        "print(json.dumps(dict(python=list(sys.version_info[:2]),version=pkg_resources.get_distribution('carla').version,"
        "extension=m.__file__,ffmpeg=shutil.which('ffmpeg'),packages={k:pkg_resources.get_distribution(k).version "
        "for k in ('numpy','networkx','Shapely','py-trees','opencv-python','pygame','scipy','xmlschema')})))")
    result = subprocess.run([sdk, '-B', '-c', code], env=env, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise ValueError('SDK preflight failed: '+result.stderr.strip())
    identity = json.loads(result.stdout.strip().splitlines()[-1])
    if identity.get('python') != [3, 7] or identity.get('version') != '0.9.15':
        raise ValueError('The frozen legacy bridge requires Python3.7 standard CARLA0.9.15')
    if config.get('video', True) and not identity.get('ffmpeg'):
        raise ValueError('Install ffmpeg in the SDK environment before recording')
    extension = Path(identity['extension'])
    wheel_matches = list((simulator/'PythonAPI/carla/dist').glob('carla-0.9.15-cp37-*.whl'))
    if len(wheel_matches) != 1:
        raise ValueError('Standard CARLA0.9.15 Python3.7 wheel is absent or ambiguous')
    with zipfile.ZipFile(wheel_matches[0]) as archive:
        names = [name for name in archive.namelist() if Path(name).name == extension.name]
        if len(names) != 1:
            raise ValueError('Installed SDK extension is not in the simulator wheel')
        wheel_hash = hashlib.sha256(archive.read(names[0])).hexdigest()
    if digest(extension) != wheel_hash:
        raise ValueError('Installed SDK differs from the standard simulator wheel')
    identity['extension_sha256'] = wheel_hash
    code = ("import sys,json,importlib.metadata as metadata; import ep_driver_bench2drive.worker;"
        "from safetensors import safe_open;from pathlib import Path;"
        "p=Path(sys.argv[1]);assert (p/'config.json').is_file();"
        "assert (p/'preprocessor_config.json').is_file();"
        "a=safe_open(str(p/'model.safetensors'),framework='np');assert len(a.keys())>0;"
        "print(json.dumps(dict(python=list(sys.version_info[:2]),worker_imported=True,dino_weights_valid=True,"
        "packages={k:metadata.version(k) for k in ('numpy','scipy','shapely','casadi','torch','transformers','openai','safetensors')})))")
    result = subprocess.run([worker, '-B', '-c', code, config['dino_model']], env=env,
        capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError('Numerical worker/DINO preflight failed: '+result.stderr.strip())
    numerical = json.loads(result.stdout.strip().splitlines()[-1])
    if numerical['python'] < [3, 12]:
        raise ValueError('Numerical worker requires Python3.12 or later')
    return dict(sdk=identity, worker=numerical, simulator_version='0.9.15',
        connected_to_carla=False, model_inference_performed=False)


def prepare_run(plan, *, resume=False):
    """Freeze a concrete run; restarting requires identical inputs and code."""
    plan = deepcopy(plan)
    if 'preflight' in plan:
        plan['fingerprint_inputs']['environment'] = plan['preflight']
        plan['fingerprint'] = hashlib.sha256(json.dumps(plan['fingerprint_inputs'],
            sort_keys=True, allow_nan=False).encode()).hexdigest()
    config = deepcopy(plan['config'])
    output = Path(config['output_dir'])
    launch_file = output/'launch.json'
    if resume:
        if not launch_file.is_file() or read_json(launch_file).get('fingerprint') != plan['fingerprint']:
            raise ValueError('Resume requires unchanged source, route, code and configuration')
        if not (output/'official/checkpoint.json').is_file():
            raise ValueError('Resume requires its existing official checkpoint')
    elif output.exists():
        raise ValueError('Use a new output directory; existing results are preserved')
    else:
        output.mkdir(parents=True)
    for relative in ('official', 'official_visualization', 'metrics'):
        (output/relative).mkdir(exist_ok=True)
    config.update(metric_output_dir=str(output/'metrics'), archive_association=dict(
        official_route_ids=plan['routes']['selected_ids'], official_routes_path=plan['routes']['path'],
        official_checkpoint=str(output/'official/checkpoint.json'), input_protocol=INPUT_PROTOCOL,
        model_input=False))
    agent_path = output/'agent_settings.json'
    sdk_path = output/'sdk_settings.json'
    if resume and (not agent_path.is_file() or read_json(agent_path) != config):
        raise ValueError('Resume Agent settings differ from the frozen configuration')
    settings = {key: config[key] for key in ('official_root', 'carla_root', 'gpu_uuid', 'gpu_pci',
        'rpc_port', 'tm_port', 'repetitions', 'traffic_manager_seed', 'output_dir', 'agent_timeout_s',
        'simulator_startup_timeout_s', 'host')}
    settings.update(routes=plan['routes']['path'], route_subset=config['route_subset'],
        agent_settings=str(agent_path), agent_path=str(ROOT/'src/ep_driver_bench2drive/agent.py'),
        resume=bool(resume), official_checkpoint=str(output/'official/checkpoint.json'),
        debug_checkpoint=str(output/'official/live_results.txt'))
    if not resume:
        for path, value in ((launch_file, plan), (agent_path, config)):
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    sdk_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return [_executable(config['sdk_python']), '-B', '-u', '-m',
        'ep_driver_bench2drive.sdk_bootstrap', '--settings', str(sdk_path)]


def summarize(output):
    """Expose official per-route verdicts; missing records never become successes."""
    root = absolute(output)
    plan = read_json(root/'launch.json')
    data = read_json(root/'official/checkpoint.json')
    records = data['_checkpoint']['records']
    expected = plan['routes']['selected_count']*plan['config']['repetitions']
    seen = [row['route_id'] for row in records]
    if len(set(seen)) != len(seen) or len(records) > expected:
        raise ValueError('Official records contain repeated or unexpected route identities')
    expected_ids = {'RouteScenario_%s_rep%d' % (route, repetition)
        for route in plan['routes']['selected_ids'] for repetition in range(plan['config']['repetitions'])}
    if set(seen)-expected_ids:
        raise ValueError('Official record route is outside the frozen selection')
    for row in records:
        score = row['scores']['score_composed']
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError('Nonfinite official score')
    success = sum(row['status'] in ('Completed', 'Perfect') and all(
        not values for key, values in row['infractions'].items() if key != 'min_speed_infractions') for row in records)
    progress = data['_checkpoint'].get('progress', [])
    final_records = all(row.get('status') in ('Completed', 'Perfect') or
                        str(row.get('status', '')).startswith(('Failed', 'Crashed', 'Rejected')) for row in records)
    progress_complete = progress == [expected, expected]
    return dict(protocol=PROTOCOL, input_protocol=INPUT_PROTOCOL, expected_records=expected,
        actual_records=len(records), complete=(len(records) == expected and final_records and
            progress_complete and data.get('entry_status') == 'Finished'),
        official_progress=progress, entry_status=data.get('entry_status'), successful_routes=success,
        route_records_final=len(records) == expected and final_records,
        official_finalized=data.get('entry_status') == 'Finished',
        mean_driving_score=sum(row['scores']['score_composed'] for row in records)/expected,
        success_rate=success/expected, full_legacy220=plan['routes']['full_benchmark'],
        unrecorded_routes_scored_zero=expected-len(records), official_results_modified=False,
        route_verdicts=[dict(route_id=row['route_id'], status=row['status'], scores=row['scores'],
                            infractions=row['infractions']) for row in records])
