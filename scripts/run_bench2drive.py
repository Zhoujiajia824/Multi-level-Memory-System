"""Prepare or run the frozen legacy220 evaluator; --run is explicit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def run_evaluator(command, *, env, log):
    """Forward termination to this exact SDK child so its finally can clean up."""
    child = subprocess.Popen(command, env=env, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    previous = {}
    def forward(signum, frame):
        if child.poll() is None:
            child.send_signal(signum)
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, forward)
        return child.wait()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main(argv=None):
    if sys.version_info < (3, 12):
        raise ValueError('启动入口请使用数值环境Python3.12；Python3.7官方SDK由启动器内部调用')
    from ep_driver_bench2drive.launch import build_plan, preflight, prepare_run, runtime_environment, summarize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'check', 'evaluate', 'summarize'))
    parser.add_argument('--config', default='config/bench2drive.example.json')
    parser.add_argument('--execution-mode', choices=('A_base', 'B_model'))
    parser.add_argument('--route-ids', nargs='+')
    parser.add_argument('--route-set', choices=('legacy220', 'dev10'))
    parser.add_argument('--planner-hz', type=int, choices=(1, 2, 10))
    parser.add_argument('--official-root')
    parser.add_argument('--carla-root')
    parser.add_argument('--sdk-python')
    parser.add_argument('--worker-python')
    parser.add_argument('--dino-model')
    parser.add_argument('--models-path')
    parser.add_argument('--output-dir')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--verbose', action='store_true', help='Print the complete source/configuration fingerprint')
    args = parser.parse_args(argv)
    if args.command == 'summarize':
        if not args.output_dir:
            parser.error('summarize requires --output-dir')
        print(json.dumps(summarize(args.output_dir), ensure_ascii=False, indent=2))
        return 0
    overrides = {key: getattr(args, key) for key in ('execution_mode', 'route_set', 'planner_hz',
        'official_root', 'carla_root', 'sdk_python', 'worker_python', 'dino_model', 'models_path', 'output_dir')}
    overrides['route_subset'] = args.route_ids
    plan = build_plan(args.config, **overrides)
    if args.command in ('check', 'evaluate'):
        plan['preflight'] = preflight(plan)
    if args.command != 'evaluate' or not args.run:
        visible = plan if args.verbose else dict(protocol=plan['source']['protocol'],
            official_commit=plan['source']['official_commit'], execution_mode=plan['config']['execution_mode'],
            route_set=plan['routes']['route_set'], selected_count=plan['routes']['selected_count'],
            selected_ids=plan['routes']['selected_ids'] if plan['routes']['selected_count'] <= 10 else
                dict(first_ten=plan['routes']['selected_ids'][:10], total=plan['routes']['selected_count']),
            planner_hz=plan['config']['planner_hz'], output_dir=plan['config']['output_dir'],
            input_protocol=plan['config']['input_protocol'], preflight=plan.get('preflight'),
            executed=False, connected_to_carla=False)
        print(json.dumps(visible, ensure_ascii=False, indent=2))
        return 0
    command = prepare_run(plan, resume=args.resume)
    output = Path(plan['config']['output_dir'])
    print(json.dumps(dict(output_dir=str(output), command=command,
        protocol=plan['source']['protocol'], routes=plan['routes']['selected_ids']), ensure_ascii=False), flush=True)
    with (output/'evaluator.log').open('a' if args.resume else 'x', encoding='utf-8') as log:
        result = run_evaluator(command, env=runtime_environment(plan), log=log)
    print(json.dumps(dict(evaluator_exit_code=result, output_dir=str(output),
        official_checkpoint=str(output/'official/checkpoint.json'),
        driving_success_requires_official_verdict=True), ensure_ascii=False))
    return result


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(json.dumps(dict(valid=False, error=str(error), executed=False), ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
