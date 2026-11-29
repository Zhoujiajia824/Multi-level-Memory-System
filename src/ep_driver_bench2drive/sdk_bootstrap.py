"""Run the frozen official evaluator with private simulator ownership (Python 3.7).

Only the two official process-launch/cleanup blocks are replaced in memory.
Scenario code, route termination, watchdogs, 4000-tick limit and scoring remain
the pinned official implementation. The original checkout is never written.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import types

# Also support a fresh, isolated readiness subprocess invoking this file.
SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ep_driver_bench2drive.official_source import (
    OFFICIAL_COMMIT, FILE_SHA256, select_routes, sha256, verify_source)
from ep_driver_bench2drive.simulator import OwnedSimulator


EVALUATOR = 'leaderboard/leaderboard/leaderboard_evaluator.py'
START_OLD = '''        self.carla_path = os.environ["CARLA_ROOT"]
        args.port = find_free_port(args.port)
        cmd1 = f"{os.path.join(self.carla_path, 'CarlaUE4.sh')} -RenderOffScreen -nosound -carla-rpc-port={args.port} -graphicsadapter={args.gpu_rank}"
        self.server = subprocess.Popen(cmd1, shell=True, preexec_fn=os.setsid)
        print(cmd1, self.server.returncode, flush=True)
        atexit.register(os.killpg, self.server.pid, signal.SIGKILL)
        time.sleep(30)'''
START_NEW = '''        self.carla_path = os.environ["CARLA_ROOT"]
        _ep_owned.evaluator = self
        _ep_owned.start()
        self.server = _ep_owned.process
        print(_ep_owned.command, self.server.returncode, flush=True)'''
CLEANUP_OLD = '''            cmd2 = "ps -ef | grep '-graphicsadapter="+ str(args.gpu_rank) + "' | grep -v grep | awk '{print $2}' | xargs -r kill -9"
            server = subprocess.Popen(cmd2, shell=True, preexec_fn=os.setsid)
            atexit.register(os.killpg, server.pid, signal.SIGKILL)'''
CLEANUP_NEW = '''            _ep_owned.stop()'''


def _digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def patch_evaluator(source):
    """Exact allowlist with round-trip proof; never adapt unknown upstream code."""
    if _digest(source) != FILE_SHA256[EVALUATOR]:
        raise ValueError('Cannot patch an evaluator other than frozen commit ' + OFFICIAL_COMMIT)
    changes = []
    patched = source
    for name, before, after in (
            ('start_only_owned_gpu_and_ports', START_OLD, START_NEW),
            ('stop_only_owned_process_group', CLEANUP_OLD, CLEANUP_NEW)):
        if patched.count(before) != 1 or after in patched:
            raise ValueError('Frozen process-control block does not match: ' + name)
        patched = patched.replace(before, after, 1)
        changes.append(dict(name=name, original=before, replacement=after,
            original_sha256=_digest(before), replacement_sha256=_digest(after)))
    restored = patched.replace(CLEANUP_NEW, CLEANUP_OLD, 1).replace(START_NEW, START_OLD, 1)
    if restored != source:
        raise ValueError('Evaluator patch changed code outside the process-control allowlist')
    compile(patched, EVALUATOR, 'exec')
    return patched, dict(schema='bench2drive-owned-process-patch-1.0',
        official_commit=OFFICIAL_COMMIT, original_sha256=_digest(source),
        patched_sha256=_digest(patched), changes=changes,
        round_trip_matches_original=True, official_checkout_written=False,
        scenario_code_changed=False, termination_changed=False,
        scoring_changed=False, tick_runtime_limit_changed=False,
        sdk_resource_cleanup='close_this_evaluator_agent_worker_and_timers_on_exit;no_scores_or_criteria_written')


def _read_settings(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        result = json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError('Nonfinite launch setting: ' + value)))
    if not isinstance(result, dict):
        raise ValueError('SDK settings must be one JSON object')
    return result


def _contained(parent, path):
    parent, path = Path(parent).resolve(), Path(path).resolve()
    return path == parent or parent in path.parents


def prepare_launch(settings):
    """Read-only validation: safe to call before constructing any CARLA client."""
    official = Path(settings['official_root']).resolve()
    source_proof = verify_source(official)
    routes = select_routes(official, settings.get('routes', 'legacy220'), settings.get('route_subset'))
    agent = Path(settings.get('agent_path', Path(__file__).with_name('agent.py'))).resolve()
    agent_settings = Path(settings['agent_settings']).resolve()
    output = Path(settings['output_dir']).resolve()
    if _contained(official, output):
        raise ValueError('Run output must be outside the frozen official checkout')
    if not agent.is_file() or not agent_settings.is_file() or '+' in str(agent_settings):
        raise ValueError('Agent source/config must exist; configuration path must not contain +')
    timeout = float(settings.get('agent_timeout_s', 600.))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Official agent timeout must be positive and finite')
    repetitions = settings.get('repetitions', 1)
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('Official repetitions must be a positive integer')
    checkpoint = Path(settings.get('official_checkpoint', output / 'official/checkpoint.json')).resolve()
    debug_checkpoint = Path(settings.get('debug_checkpoint', output / 'official/live_results.txt')).resolve()
    record = settings.get('record') or ''
    if record:
        record = str(Path(record).resolve())
    if any(not _contained(output, path) for path in (checkpoint, debug_checkpoint)) or (record and not _contained(output, record)):
        raise ValueError('Official checkpoint/record paths must be inside this run output')
    resume = settings.get('resume', False)
    if type(resume) is not bool:
        raise ValueError('resume must be a JSON boolean')
    subset = ','.join(routes['selected_ids']) if routes['subset'] else ''
    arguments = [str(official / EVALUATOR), '--host', settings.get('host', '127.0.0.1'),
        '--port', str(settings.get('rpc_port', 41000)),
        '--traffic-manager-port', str(settings.get('tm_port', 41003)),
        '--traffic-manager-seed', str(settings.get('traffic_manager_seed', 0)),
        '--timeout', str(timeout), '--routes', routes['path'],
        '--repetitions', str(repetitions), '--track', 'MAP',
        '--checkpoint', str(checkpoint), '--debug-checkpoint', str(debug_checkpoint),
        '--agent', str(agent), '--agent-config', str(agent_settings),
        '--debug', str(settings.get('debug', 0)), '--record', record, '--gpu-rank', '0']
    if subset:
        arguments += ['--routes-subset', subset]
    # The official argparse uses type=bool: passing the string "False" means
    # True. Omit the option for a fresh run; add it only for an explicit resume.
    if resume:
        arguments += ['--resume', 'True']
    evaluator_source = (official / EVALUATOR).read_text(encoding='utf-8')
    patched, patch_proof = patch_evaluator(evaluator_source)
    return dict(official_root=official, output=output, source=source_proof,
        routes=routes, arguments=arguments, patched=patched, patch_proof=patch_proof,
        checkpoint=checkpoint, debug_checkpoint=debug_checkpoint, record=record,
        agent_settings=agent_settings)


def _read_rpc_health(host, port, timeout):
    """Read-only RPC readiness; no world changes and no simulation ticks."""
    result = dict(ready=False, world_mutated=False, simulator_driven=False)
    try:
        import carla
        client = carla.Client(host, int(port))
        client.set_timeout(float(timeout))
        client_version, server_version = client.get_client_version(), client.get_server_version()
        result.update(client_version=client_version, server_version=server_version)
        if client_version != server_version or server_version != '0.9.15':
            result.update(failure_code='simulator_version_mismatch', error='Bench2Drive needs matching standard CARLA 0.9.15 SDK/server')
            return result
        snapshot = client.get_world().get_snapshot()
        result.update(ready=True, frame=snapshot.frame, time=snapshot.timestamp.elapsed_seconds)
    except Exception as error:
        result.update(failure_code='simulator_unavailable', error=type(error).__name__ + ': ' + str(error))
    return result


def _isolated_health(host, port, timeout):
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--probe-simulator',
            host, str(port), str(timeout)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True, timeout=timeout + 5.)
        if result.returncode in (0, 2):
            report = json.loads(result.stdout.strip().splitlines()[-1])
            if isinstance(report, dict) and type(report.get('ready')) is bool:
                return report
        return dict(ready=False, failure_code='simulator_unavailable', error='Isolated SDK probe exited ' + str(result.returncode),
            probe_stderr=result.stderr[-1000:])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        return dict(ready=False, failure_code='simulator_unavailable', error=str(error))


def _write_once(path, content):
    if path.exists():
        if _read_settings(path) != content:
            raise ValueError('Existing run has different protocol/process-control provenance')
        return
    with path.open('x', encoding='utf-8') as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def _close_sdk_resources(owner):
    """Close only this evaluator's SDK resources, including interrupted setup.

    Upstream's KeyboardInterrupt path can bypass Agent.destroy. A stopped
    evaluator must not leave its numeric worker or background timer running.
    This does not invoke a route criterion, register statistics, change an
    official verdict, or mutate the CARLA world. Its private engine is stopped
    by the surrounding owner context immediately afterwards.
    """
    evaluator = getattr(owner, 'evaluator', None)
    if evaluator is None:
        return
    errors = []
    manager = getattr(evaluator, 'manager', None)
    if manager is not None:
        manager._running = False  # Only the owned evaluator's background loop.
    timers = [getattr(evaluator, '_agent_watchdog', None)]
    if manager is not None:
        timers += [getattr(manager, name, None) for name in ('_watchdog', '_agent_watchdog')]
    for timer in timers:
        if timer is not None:
            try:
                timer.stop()
            except Exception as error:
                errors.append('owned watchdog: ' + type(error).__name__ + ': ' + str(error))
    agent = getattr(evaluator, 'agent_instance', None)
    evaluator.agent_instance = None
    if agent is not None:
        try:
            agent.destroy()
        except Exception as error:
            errors.append('owned Agent.destroy: ' + type(error).__name__ + ': ' + str(error))
    thread = getattr(manager, '_scenario_thread', None) if manager is not None else None
    if thread is not None and thread is not threading.current_thread():
        try:
            thread.join(timeout=2.)
        except RuntimeError as error:
            errors.append('owned scenario thread: ' + str(error))
        if thread.is_alive():
            errors.append('owned scenario thread is still returning from RPC; private engine cleanup follows')
    owner.event('sdk_resources_closed', errors=errors, official_verdict_modified=False,
        agent_destroyed=agent is not None, numeric_worker_owned_by_agent=True)


def run_settings(settings):
    prepared = prepare_launch(settings)
    official, output = prepared['official_root'], prepared['output']
    output.mkdir(parents=True, exist_ok=True)
    for path in (prepared['checkpoint'], prepared['debug_checkpoint']):
        path.parent.mkdir(parents=True, exist_ok=True)
    if prepared['record']:
        Path(prepared['record']).mkdir(parents=True, exist_ok=True)
    _write_once(output / 'official_source.json', prepared['source'])
    _write_once(output / 'official_process_patch.json', prepared['patch_proof'])
    prefix = [str(SRC_ROOT), str(official / 'leaderboard'), str(official / 'leaderboard/team_code'),
        str(official / 'scenario_runner'), str(Path(settings['carla_root']) / 'PythonAPI'),
        str(Path(settings['carla_root']) / 'PythonAPI/carla')]
    sys.path[:0] = prefix
    os.environ['PYTHONPATH'] = os.pathsep.join(prefix)
    os.environ['CARLA_ROOT'] = str(Path(settings['carla_root']).resolve())
    os.environ['SCENARIO_RUNNER_ROOT'] = str(official / 'scenario_runner')
    os.environ['LEADERBOARD_ROOT'] = str(official / 'leaderboard')
    os.environ['IS_BENCH2DRIVE'] = 'True'
    os.environ['SAVE_PATH'] = str(output / 'official_agent_artifacts')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    previous_directory, previous_arguments = Path.cwd(), sys.argv
    previous_term = signal.getsignal(signal.SIGTERM)
    def terminate_owned_run(signum, frame):
        raise KeyboardInterrupt('Bench2Drive run terminated; releasing only its owned CARLA')
    signal.signal(signal.SIGTERM, terminate_owned_run)
    os.chdir(str(official))  # Official weather.xml and scenario imports are relative.
    try:
        with OwnedSimulator(settings['carla_root'], output / 'simulator', _isolated_health,
                host=settings.get('host', '127.0.0.1'), port=settings.get('rpc_port', 41000),
                tm_port=settings.get('tm_port', 41003), gpu_uuid=settings['gpu_uuid'],
                gpu_pci=settings['gpu_pci'], startup_timeout=float(settings.get('simulator_startup_timeout_s', 300.))) as owner:
            name = 'ep_driver_bench2drive._frozen_official_evaluator'
            evaluator = types.ModuleType(name)
            evaluator.__file__ = str(official / EVALUATOR)
            evaluator.__dict__['_ep_owned'] = owner
            sys.modules[name] = evaluator
            exec(compile(prepared['patched'], evaluator.__file__, 'exec'), evaluator.__dict__)
            sys.argv = prepared['arguments']
            try:
                evaluator.main()
            finally:
                _close_sdk_resources(owner)
    finally:
        sys.argv = previous_arguments
        os.chdir(str(previous_directory))
        signal.signal(signal.SIGTERM, previous_term)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--probe-simulator', nargs=3, metavar=('HOST', 'PORT', 'TIMEOUT'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.probe_simulator:
        host, port, timeout = args.probe_simulator
        result = _read_rpc_health(host, int(port), float(timeout))
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result['ready'] else 2
    if not args.settings:
        parser.error('--settings is required')
    settings = _read_settings(args.settings)
    if args.validate_only:
        prepared = prepare_launch(settings)
        print(json.dumps(dict(valid=True, server_connected=False, simulator_started=False,
            source=prepared['source'], routes=prepared['routes'], patch=prepared['patch_proof']), ensure_ascii=False))
        return 0
    run_settings(settings)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps(dict(valid=False, error=type(error).__name__ + ': ' + str(error)), ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
