"""Frozen Bench2Drive v0.0.3-compatible 220-route protocol (stdlib, Python 3.7).

The protocol checkout is input data. This module never updates it, changes a
route, imports CARLA, or decides whether a driving episode passed.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


OFFICIAL_COMMIT = '2645714eb1f3a100217928dd113093cae0779f36'
PROTOCOL = 'bench2drive-v0.0.3-legacy220'
LEGACY220_PATH = 'leaderboard/data/bench2drive220.xml'
DEV10_PATH = 'leaderboard/data/drivetransformer_bench2drive_dev10.xml'
FILE_SHA256 = {
    LEGACY220_PATH: 'ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88',
    DEV10_PATH: '6dc398c3835578f026d6268c9a8db4bcabf2113a2f9a141611b66fe48bc68327',
    'leaderboard/leaderboard/leaderboard_evaluator.py': '40f7404b97cd2570e1d4cee733a232787f366fb7763510286d04c114dceb8bbd',
    'leaderboard/leaderboard/scenarios/scenario_manager.py': '885548929eb3658c494f284705c1831c986713c0fdfced662f9f0f8d9d881b94',
    'leaderboard/leaderboard/scenarios/route_scenario.py': '6040c2abe83a738bd434c87751f92505bc481deafff68f7fb1826acf11fc4240',
    'leaderboard/leaderboard/utils/statistics_manager.py': '7230cf3d612002402d1a31814402f22417f51ea6b83c7e94cadbf7b2f428a046',
    'leaderboard/leaderboard/utils/route_indexer.py': '031db4c0a67b05db85046fea589972373003460d7516459c2c97bd47bdfaf7e0',
    'leaderboard/leaderboard/utils/route_parser.py': 'bfc68bc4c50a1724da19949c38ee27d049515fb08d051920d4c628a0ae643a93',
    'scenario_runner/srunner/scenariomanager/scenarioatomics/atomic_criteria.py': 'fc31bd5aef6f4e6eaa3691d221b8ac5dfaa3611ab7716689fd00c0d0002b481f',
    'scenario_runner/srunner/scenariomanager/timer.py': '3d073265729bf0c5c1203193a069dae34dcab16ba22d881d3ae15447783c4cf1',
    'tools/ability_benchmark.py': '281c4d3041bf513d4f7ddc59ec405e38e94e8bd47fccefc029ee1538fea85f42',
    'tools/merge_route_json.py': '8ffc1a8dd9239dd1db9dc66ff0183c57fccd8ab2f1120a7125c7e0d827590442',
    'tools/efficiency_smoothness_benchmark.py': 'd5742725312a461c9877519ed79319f06e076ac6590e77312b740d3e0bb12b7f',
}
LEGACY220_SHA256 = FILE_SHA256[LEGACY220_PATH]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root, *arguments):
    result = subprocess.run(['git', '-C', str(root)] + list(arguments),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
        timeout=30.)
    if result.returncode:
        raise ValueError('Cannot verify frozen official Git checkout: ' + result.stderr.strip())
    return result.stdout.strip()


def verify_source(directory):
    """Require the complete pinned tracked checkout and byte-exact key files."""
    root = Path(directory).resolve()
    if _git(root, 'rev-parse', 'HEAD') != OFFICIAL_COMMIT:
        raise ValueError('Bench2Drive requires official commit ' + OFFICIAL_COMMIT)
    changed = _git(root, 'diff', '--name-only', 'HEAD', '--')
    if changed:
        raise ValueError('Frozen Bench2Drive checkout has tracked modifications: ' + changed)
    actual = {}
    for relative, expected in FILE_SHA256.items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing ordinary official source file: ' + relative)
        value = sha256(path)
        if value != expected:
            raise ValueError('Frozen official file SHA256 mismatch: ' + relative)
        actual[relative] = value
    return dict(protocol=PROTOCOL, official_commit=OFFICIAL_COMMIT,
        source_root=str(root), key_file_sha256=actual,
        leaderboard_tree=_git(root, 'rev-parse', 'HEAD:leaderboard'),
        scenario_runner_tree=_git(root, 'rev-parse', 'HEAD:scenario_runner'),
        tools_tree=_git(root, 'rev-parse', 'HEAD:tools'),
        tracked_source_unchanged=True, official_scenarios_unchanged=True,
        official_termination_unchanged=True, official_scoring_unchanged=True)


def select_routes(directory, route_set='legacy220', subset=None):
    """Select original XML IDs without copying, truncating, or changing a route."""
    root = Path(directory).resolve()
    choices = {'legacy220': (LEGACY220_PATH, 220), 'dev10': (DEV10_PATH, 10)}
    if route_set not in choices:
        # Permit the launcher's absolute routes path, but only for a frozen XML.
        wanted = Path(route_set).resolve()
        matches = [key for key, item in choices.items() if (root / item[0]).resolve() == wanted]
        if len(matches) != 1:
            raise ValueError('Routes must be frozen legacy220 or official Dev10')
        route_set = matches[0]
    relative, expected_count = choices[route_set]
    path = root / relative
    if sha256(path) != FILE_SHA256[relative]:
        raise ValueError('Frozen route XML SHA256 mismatch: ' + relative)
    routes = ET.parse(str(path)).getroot().findall('route')
    ids = [row.get('id') for row in routes]
    if len(routes) != expected_count or None in ids or len(set(ids)) != len(ids):
        raise ValueError('Frozen route identifiers/count are inconsistent')
    if subset is None or subset == []:
        selected = ids
    else:
        if not isinstance(subset, (list, tuple)) or any(isinstance(value, bool) for value in subset):
            raise ValueError('route_subset must be a list of exact official IDs')
        requested = [str(value) for value in subset]
        if len(requested) != len(set(requested)) or set(requested) - set(ids):
            raise ValueError('Repeated or unknown official route ID in subset')
        selected = [value for value in ids if value in set(requested)]
    selected_rows = [row for row in routes if row.get('id') in set(selected)]
    return dict(protocol=PROTOCOL, route_set=route_set, path=str(path),
        sha256=FILE_SHA256[relative], route_ids=ids, selected_ids=selected,
        total_routes=len(ids), selected_count=len(selected), subset=selected != ids,
        towns=sorted({row.get('town') for row in selected_rows}),
        scenario_types=sorted({scenario.get('type') for row in selected_rows
            for scenario in row.find('scenarios')}),
        routes_modified=False, full_benchmark=len(selected) == 220)
