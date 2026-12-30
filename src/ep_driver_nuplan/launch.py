"""Pinned public scenario sets and nuPlan v1.2 closed-loop simulation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
from inspect import signature
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {
    'val14': (1118, 'e898725176ccc451a6e19cf045366f44d8371ff452ac6d0d67facd977218cb56'),
    'test14-hard': (272, '7379aed686f3c0b4dc5d9f45237c1d94f79229199b1e416ea513298b76e9da0b'),
}


class Experiment(NamedTuple):
    model: bool
    mpc: str
    reflection: bool = False
    memory: bool = False


# Each successive group adds one component. Both splits use the same definitions.
GROUPS = {
    'G1': Experiment(False, 'off'),
    'G2': Experiment(True, 'off'),
    'G3': Experiment(True, 'plain'),
    'G4': Experiment(True, 'apf'),
    'G5': Experiment(True, 'apf', reflection=True),
    'G6': Experiment(True, 'apf', reflection=True, memory=True),
}


def group_name(value):
    return 'G' + value if value.isdigit() else value.upper()


def split_name(value):
    aliases = {'val-14': 'val14', 'test-hard14': 'test14-hard',
               'test-14-hard': 'test14-hard', 'test14hard': 'test14-hard'}
    return aliases.get(value.lower(), value.lower())


def split_data(name):
    data = json.loads((ROOT/'config/nuplan'/f'{name}.json').read_text(encoding='utf8'))
    tokens = data['scenario_tokens']
    count, digest = SPLITS[name]
    if (len(set(data['scenario_types'])) != 14 or len(tokens) != count or len(set(tokens)) != count
            or sha256('\n'.join(sorted(tokens)).encode('ascii')).hexdigest() != digest):
        raise ValueError('Unexpected scenario selection: ' + name)
    return data


def database_files(folder, tokens, map_root=None):
    """Only open local SQLite logs read-only. Reject missing or duplicate tokens before building simulations."""
    expected = {bytes.fromhex(t) for t in tokens}
    found, used, locations = set(), [], set()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for db in sorted(folder.rglob('*.db')):
        conn = sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True)
        try:
            selected = set()
            for i in range(0,len(tokens),500):
                chunk = tokens[i:i+500]
                sql = 'SELECT token FROM lidar_pc WHERE token IN (' + ','.join('?' for _ in chunk) + ')'
                selected.update(row[0] for row in conn.execute(sql, list(map(bytes.fromhex,chunk))))
            if selected and map_root is not None:
                location = conn.execute('SELECT DISTINCT map_version FROM log').fetchall()
                if not location:
                    raise ValueError(f'No map locations in {db}')
                locations.update(str(row[0]).removesuffix('.gpkg') for row in location)
        finally:
            conn.close()
        if selected & found:
            raise ValueError(f'Duplicate nuPlan scenario token in {db}')
        if selected:
            used.append(str(db.resolve()))
            found.update(selected)
    if expected != found:
        missing = sorted(t.hex() for t in expected - found)
        raise ValueError(f'Missing {len(missing)}/{len(tokens)} lidar_pc tokens under {folder}: {missing[:8]}')
    if map_root is not None:
        index = json.loads((map_root/'nuplan-maps-v1.0.json').read_text(encoding='utf8'))
        for city in sorted(locations):
            if city not in index:
                raise ValueError(f'No map version for {city}')
            path = map_root/city/str(index[city]['version'])/'map.gpkg'
            with path.open('rb') as map_file:
                if map_file.read(16) != b'SQLite format 3\x00':
                    raise ValueError(f'Not a GeoPackage: {path}')
    return used


def planner_config(args):
    from nine_grid.configuration import validate_config
    c = json.loads((ROOT/'config/parameters.json').read_text(encoding='utf8'))
    group = GROUPS[args.group]
    c.update(platform='nuplan',scenario='nuplan',desired_speed_mps=c['nuplan']['desired_speed_mps'])
    c['planner']['backend'] = 'pdm' if group.mpc == 'off' else 'pdm_mpc'
    c['pdm']['mpc_trigger']['mode'] = 'off' if group.mpc == 'off' else args.mpc_trigger
    c['pdm']['refinement']['apf_enabled'] = group.mpc == 'apf'
    c['pdm']['reflection_parameter_mode'] = args.reflection_parameter_mode
    c['pdm']['debug_trajectories'] = getattr(args, 'debug_trajectories', False)
    c['models'].update(fast_backend='server' if group.model else 'off',
                       reflection_backend='server' if group.reflection else 'off')
    c['memory'].update(mode='formal',read_enabled=group.memory,write_enabled=False)
    return validate_config(c)


def compose_simulation(args, split, db_files, output):
    from hydra import compose, initialize_config_module
    from omegaconf import open_dict
    # Only the SDK's own simulation/metric/controller trees are composed.
    # Older v1.2 installations pin Hydra 1.1, before version_base was introduced.
    options = {'version_base':'1.1'} if 'version_base' in signature(initialize_config_module).parameters else {}
    with initialize_config_module(config_module='nuplan.planning.script.config.simulation', **options):
        cfg = compose(config_name='default_simulation', overrides=[
            '+simulation=closed_loop_'+args.challenge+'_agents','scenario_builder=nuplan',
            'worker=sequential','scenario_filter=one_continuous_log'])
    with open_dict(cfg):
        cfg.output_dir = str(output)
        # The devkit's MetricAggregatorCallback filters parquet paths by the
        # full challenge string, even when the caller supplies a custom run ID.
        cfg.metric_dir = f'closed_loop_{args.challenge}_agents_metrics'
        cfg.group = str(output.parent)
        cfg.scenario_builder.data_root = str(args.db_dir.resolve())
        cfg.scenario_builder.map_root = str(args.map_root.resolve())
        cfg.scenario_builder.sensor_root = str(args.db_dir.resolve().parent/'sensor_blobs')
        cfg.scenario_builder.db_files = db_files
        cfg.scenario_builder.max_workers = 1
        cfg.gpu = False
        cfg.exit_on_failure = False
        cfg.disable_callback_parallelization = True
        cfg.scenario_filter.update(dict(
            scenario_types=split['scenario_types'], scenario_tokens=split['scenario_tokens'],
            log_names='${splitter.log_splits.val}' if args.split=='val14' else None,
            num_scenarios_per_type=100 if args.split=='val14' else None,
            timestamp_threshold_s=15, expand_scenarios=False, remove_invalid_goals=True, shuffle=False))
        del cfg['planner']   # a pre-built EPPlan instance is passed to the SDK
    return cfg


def summarize(output, expected, required_metrics=()):
    """Official runner and aggregator evidence must both cover the chosen set."""
    import pandas as pd
    report = pd.read_parquet(output/'runner_report.parquet')
    counts = Counter(report.scenario_name)
    failed = report[~report.succeeded.astype(bool)]
    missing = sorted(set(expected)-set(counts))
    result = dict(expected=len(expected),runner_count=len(report),failed=list(failed.scenario_name),
                  missing=missing,complete=False,official_score=None)
    if counts != Counter(expected) or not failed.empty:
        return result
    files = list((output/'aggregator_metric').glob('*.parquet'))
    if len(files)!=1:
        raise ValueError('Expected exactly one official metric aggregator parquet')
    aggregate = pd.read_parquet(files[0])
    scenario_rows = aggregate[aggregate.scenario.isin(expected)]
    if Counter(scenario_rows.scenario) != Counter(expected) or not all(map(math.isfinite, scenario_rows.score)):
        raise ValueError('Official per-scenario scores are incomplete or invalid')
    for metric in required_metrics:
        if metric not in scenario_rows or not all(map(math.isfinite, scenario_rows[metric])):
            raise ValueError(f'Missing or non-finite challenge metric: {metric}')
    final = aggregate[aggregate.scenario_type=='final_score']
    if len(final)!=1 or int(final.iloc[0].num_scenarios)!=len(expected):
        raise ValueError('Official metric aggregation has incomplete coverage')
    score = float(final.iloc[0].score)
    if not math.isfinite(score):
        raise ValueError('Non-finite official score')
    result.update(complete=True, official_score=score, aggregator=files[0].name,
                  metrics_checked=sorted(required_metrics))
    return result


def check_selection(scenarios, split):
    tokens = [scenario.token for scenario in scenarios]
    expected = split['scenario_tokens']
    if Counter(tokens) != Counter(expected):
        missing = sorted(set(expected)-set(tokens))
        extra = sorted(set(tokens)-set(expected))
        raise ValueError(f'SDK selected {len(tokens)}/{len(expected)}. Missing={missing[:8]}, extra={extra[:8]}')
    return tokens


def execute(args, split, output, cfg, services):
    import pytorch_lightning as pl
    from nuplan.planning.script.builders.simulation_builder import build_simulations
    from nuplan.planning.script.builders.simulation_callback_builder import build_simulation_callbacks
    from nuplan.planning.script.utils import run_runners, set_up_common_builder
    from .planner import EPPlan, ScenarioLog
    pl.seed_everything(cfg.seed, workers=True)
    common = set_up_common_builder(cfg=cfg, profiler_name='building_simulation')
    callbacks = build_simulation_callbacks(cfg=cfg, output_dir=common.output_dir, worker=None)
    callbacks.append(ScenarioLog())
    planner = EPPlan(services, output/'ep_plan', args.group)
    runners = build_simulations(cfg=cfg, callbacks=callbacks, worker=common.worker,
                                pre_built_planners=[planner], callbacks_worker=None)
    tokens = check_selection((runner.scenario for runner in runners), split)
    run_runners(runners=runners, common_builder=common, cfg=cfg, profiler_name='running_simulation')
    aggregator, = cfg.metric_aggregator.values()
    metrics = set(aggregator.multiple_metrics) | (set(aggregator.metric_weights) - {'default'})
    return summarize(output, tokens, metrics)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=split_name,choices=list(SPLITS),required=True)
    p.add_argument('--challenge',choices=['nonreactive','reactive'],default='nonreactive')
    p.add_argument('--group', type=group_name, choices=GROUPS, default='G1',
                   help='G1 fixed PDM, G2 add VLM, G3 add MPC, G4 add APF, G5 add reflection, G6 add memory')
    p.add_argument('--db-dir',type=Path,help='Exact val/trainval or test SQLite split directory')
    p.add_argument('--map-root',type=Path,help='nuPlan maps directory')
    p.add_argument('--output-dir',type=Path,help='Fresh, non-existing run directory')
    p.add_argument('--models-config',type=Path)
    p.add_argument('--memory-read-dir',type=Path)
    p.add_argument('--dino-dir',type=Path,default=ROOT/'models/dinov2-base')
    p.add_argument('--mpc-trigger',choices=['non_perfect','always','off'],default='non_perfect')
    p.add_argument('--reflection-parameter-mode',choices=['continuous','discrete'],default='continuous')
    p.add_argument('--debug-trajectories',action='store_true',
                   help='Save per-frame PDM candidate overlays after arbitration')
    p.add_argument('--token',help='One member of this split for a separately labelled smoke run')
    p.add_argument('--run',action='store_true',help='Start SDK simulations after all checks')
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    data = split_data(a.split)
    if a.token:
        if a.token not in data['scenario_tokens']:
            p.error('Token is outside requested split')
        data['scenario_tokens'] = [a.token]
    group = GROUPS[a.group]
    if group.mpc == 'off' and a.mpc_trigger == 'always':
        p.error('G1/G2 do not use MPC')
    if group.mpc != 'off' and a.mpc_trigger == 'off':
        p.error('G3–G6 require MPC. Use G2 for model-adjusted PDM alone.')
    if not group.memory and a.memory_read_dir:
        p.error('Only G6 uses --memory-read-dir')
    c = planner_config(a)
    manifest = dict(split=a.split, source=data['source'], token_count=len(data['scenario_tokens']),
        tokens=data['scenario_tokens'], challenge=a.challenge, group=a.group, subset=bool(a.token),
        run=a.run, backend=c['planner']['backend'], model=c['models']['model_id'] if group.model else None,
        mpc_mode=group.mpc, mpc_trigger=c['pdm']['mpc_trigger']['mode'],
        reflection=group.reflection, memory_retrieval=group.memory,
        reflection_parameter_mode=a.reflection_parameter_mode if group.reflection else None,
        parameter_version=c['parameter_version'])
    print(json.dumps({k:v for k,v in manifest.items() if k!='tokens'}),flush=True)
    if not (a.run or a.db_dir or a.map_root):
        print('Manifest only. SDK, databases and maps not checked.')
        return 0
    if not a.db_dir or not a.map_root:
        p.error('Provide both --db-dir and --map-root')
    if not (a.map_root/'nuplan-maps-v1.0.json').is_file():
        p.error('Missing nuplan-maps-v1.0.json in --map-root')
    output = (a.output_dir or ROOT/'outputs/nuplan'/(
        datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{a.split}_{a.challenge}_{a.group}')).resolve()
    if output.exists():
        p.error('Output directory must be new')
    files = database_files(a.db_dir,data['scenario_tokens'],a.map_root)
    os.environ.update(NUPLAN_DATA_ROOT=str(a.db_dir.resolve().parent),NUPLAN_MAPS_ROOT=str(a.map_root.resolve()),
                      NUPLAN_EXP_ROOT=str(output.parent))
    cfg = compose_simulation(a,data,files,output)
    settings = {}
    if group.model:
        import yaml
        if not a.models_config:
            p.error('This group needs --models-config')
        settings = yaml.safe_load(a.models_config.read_text(encoding='utf8'))
        for role in ('fast','reflection'):
            if c['models'][role+'_backend']!='off' and not settings.get(role,{}).get('base_url'):
                p.error(f'Missing {role}.base_url')
    if group.memory:
        weights = a.dino_dir/'model.safetensors'
        if not a.memory_read_dir or not a.memory_read_dir.is_dir() or not weights.is_file() or weights.stat().st_size<1024:
            p.error('G6 requires --memory-read-dir and actual local DINOv2 weights')
    from .pipeline import Services
    from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
    from nuplan.planning.script.builders.worker_pool_builder import build_worker
    from nuplan.planning.script.builders.scenario_filter_builder import build_scenario_filter
    scenario_filter = build_scenario_filter(cfg.scenario_filter)
    services = Services(c,settings,a.memory_read_dir,a.dino_dir)
    if not a.run:
        scenarios = build_scenario_builder(cfg).get_scenarios(scenario_filter,build_worker(cfg))
        tokens = check_selection(scenarios,data)
        print(f'SDK preflight passed: {len(files)} logs and {len(tokens)} scenarios. No simulations started.',flush=True)
        return 0
    from omegaconf import OmegaConf
    output.mkdir(parents=True,exist_ok=False)
    manifest.update(db_files=files, map_root=str(a.map_root.resolve()), planner_config=c,
                    memory_snapshot=services.store.snapshot_id if services.store else None,
                    dino_signature=services.extractor.signature if services.extractor else None)
    (output/'selection.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    OmegaConf.save(cfg,output/'nuplan.yaml',resolve=True)
    print(f'Output: {output}', flush=True)
    try:
        report = execute(a,data,output,cfg,services)
    except Exception as exc:
        report = dict(complete=False,official_score=None,split=a.split,challenge=a.challenge,group=a.group,
                      expected=len(data['scenario_tokens']),subset=bool(a.token),error=repr(exc))
        (output/'coverage.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        raise
    report.update(subset=bool(a.token), split=a.split, challenge=a.challenge, group=a.group)
    (output/'coverage.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report),flush=True)
    return 0 if report['complete'] else 2
