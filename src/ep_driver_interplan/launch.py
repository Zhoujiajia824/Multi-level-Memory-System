"""Manual entry point for the official 80-scene interPlan protocol.

No server, model service, simulator or viewer is started by ``check``. Evaluation
is launched only by the explicit ``evaluate`` subcommand, after preflight.
"""
import argparse
from collections import deque
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import threading
import urllib.request

import yaml

from .configuration import ROOT, load_profile, planning_parameters, read_json, sha256_file, source_fingerprint
from .configuration import HYBRID_PROMPTS, method_for


PATH_KEYS = ("sdk_python", "numerical_python", "interplan_root", "nuplan_root",
             "nuplan_data_root", "nuplan_maps_root", "parameters", "models_config",
             "prompts_config", "output_dir")
MEMORY_PATHS = ("memory_read_dir", "dino_model")


def load_settings(path):
    settings = read_json(path)
    allowed = set(PATH_KEYS + MEMORY_PATHS) | {"dino_device", "desired_speed_mps", "rpc_timeout_s",
                                              "memory_retrieval", "memory_workers", "memory_timeout_s"}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise ValueError("Unknown interPlan runtime keys; benchmark overrides are not accepted")
    enabled = settings.setdefault("memory_retrieval", False)
    method_for(enabled)
    required = PATH_KEYS + MEMORY_PATHS if enabled else PATH_KEYS
    if set(required) - set(settings):
        raise ValueError("Missing runtime paths: " + ", ".join(sorted(set(required) - set(settings))))
    for key in required:
        if not isinstance(settings[key], str) or not settings[key].strip():
            raise ValueError("Invalid runtime path: " + key)
        candidate = Path(settings[key]).expanduser()
        settings[key] = str((candidate if candidate.is_absolute() else ROOT / candidate).resolve())
    # Older generated personal files point to the shared prompt template.
    if Path(settings["prompts_config"]) == ROOT / "config/prompts.yaml":
        settings["prompts_config"] = str(HYBRID_PROMPTS)
    speed = settings.get("desired_speed_mps", 12.)
    if type(speed) not in (int, float) or not 0 < speed <= 40:
        raise ValueError("desired_speed_mps must be finite and in (0,40]")
    timeout = settings.get("rpc_timeout_s", 900)
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError("rpc_timeout_s must be in (0,3600]")
    settings.setdefault("rpc_timeout_s", 900)
    settings.setdefault("desired_speed_mps", 12.)
    if not enabled:
        # Even a legacy personal JSON may point at an unmounted external library.
        for key in (*MEMORY_PATHS, "memory_workers", "memory_timeout_s", "dino_device"):
            settings.pop(key, None)
        return settings
    workers = settings.setdefault("memory_workers", 4)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("memory_workers must be an integer in [1,8]")
    memory_timeout = settings.setdefault("memory_timeout_s", 1800)
    if type(memory_timeout) not in (int, float) or not 0 < memory_timeout <= 7200:
        raise ValueError("memory_timeout_s must be in (0,7200]")
    settings.setdefault("dino_device", "cpu")
    return settings


def official_inventory(interplan_root, profile=None):
    profile = load_profile() if profile is None else profile
    source = Path(interplan_root)
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    if revision != profile["revision"]:
        raise ValueError("Pin the official interPlan checkout to " + profile["revision"])
    modified = subprocess.run(["git", "-C", str(source), "diff", "HEAD", "--name-only"],
                              capture_output=True, text=True, check=True).stdout.strip()
    if modified:
        raise ValueError("Official SDK tracked files were modified; use an unchanged checkout")
    for name, expected in profile["official_file_sha256_lf"].items():
        if sha256_file(source / name, canonical_newlines=True) != expected:
            raise ValueError("Official configuration differs: " + name)
    filter_path = source / "interplan/planning/script/config/common/scenario_filter/interplan10.yaml"
    selected = yaml.safe_load(filter_path.read_text(encoding="utf-8"))
    tokens = selected["scenario_tokens"]
    logs = selected["log_names"]
    if len(tokens) != 80 or len(set(tokens)) != 80 or set(logs) != set(profile["evaluation_logs"]):
        raise ValueError("Official scenario inventory is incomplete or duplicated")
    return dict(revision=revision, scenario_tokens=tokens, evaluation_logs=logs,
                evaluation_base_tokens=sorted({token.split("-", 1)[0] for token in tokens}))


def database_inventory(data_root, inventory):
    root = Path(data_root)
    directories = [root / "nuplan-v1.1/trainval", root / "nuplan-v1.1/splits/trainval",
                   root / "nuplan-v1.1/test", root / "nuplan-v1.1/splits/test",
                   root / "trainval", root / "splits/trainval",
                   root / "test", root / "splits/test", root]
    found, missing, present = [], [], set()
    for log in inventory["evaluation_logs"]:
        matches = {str((folder / (log + ".db")).resolve()) for folder in directories
                   if (folder / (log + ".db")).is_file()}
        if len(matches) > 1:
            raise ValueError("Ambiguous duplicate nuPlan DB: " + log)
        if not matches:
            missing.append(log + ".db")
            continue
        path = Path(matches.pop())
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            wanted = inventory["evaluation_base_tokens"]
            placeholders = ",".join("?" for _ in wanted)
            query = "SELECT lower(hex(token)) FROM lidar_pc WHERE token IN (" + placeholders + ")"
            present.update(row[0] for row in connection.execute(query, [bytes.fromhex(t) for t in wanted]))
        found.append(str(path))
    return dict(db_files=found, missing_db_files=missing,
                missing_base_tokens=sorted(set(inventory["evaluation_base_tokens"]) - present))


def runtime_environment(settings):
    env = os.environ.copy()
    if not settings.get("memory_retrieval", False):
        env.pop("EP_INTERPLAN_MEMORY", None)
    paths = [str(ROOT / "src"), settings["interplan_root"], settings["nuplan_root"]]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(PYTHONPATH=os.pathsep.join(paths),
               PYTHONDONTWRITEBYTECODE="1",
               NUPLAN_DATA_ROOT=settings["nuplan_data_root"],
               NUPLAN_MAPS_ROOT=settings["nuplan_maps_root"])
    return env


def model_service_inventory(models_config):
    """Read server metadata only; no generation, GPU allocation or service changes."""
    models = yaml.safe_load(Path(models_config).read_text(encoding="utf-8-sig"))
    regular, reflection = models.get("fast", {}), models.get("reflection", {})
    if any(regular.get(key) != reflection.get(key) for key in ("model", "base_url")):
        raise ValueError("Decision and reflection must use the same declared 32B service")
    base, model = regular.get("base_url"), regular.get("model")
    if not isinstance(base, str) or not isinstance(model, str) or not base or not model:
        raise ValueError("Model endpoint or served model ID is missing")
    headers = {}
    key = os.environ.get(regular.get("api_key_env", ""), "")
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(base.rstrip("/") + "/models", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.load(response)
    except Exception as exc:
        # Do not expose HTTP response bodies, credentials or authenticated URLs.
        raise ValueError("32B model service metadata check failed: " + type(exc).__name__) from None
    ids = [row.get("id") for row in body.get("data", []) if isinstance(row, dict)]
    if model not in ids:
        raise ValueError("Configured served model ID is absent from /v1/models")
    return dict(served_model_id=model, declared_weights=models.get("model_identity"),
                metadata_read_only=True, generation_requests=0)


def preflight(settings, check_imports=True, *, check_memory=True):
    profile = load_profile()
    errors = []
    enabled = settings.get("memory_retrieval", False)
    method = method_for(enabled)
    for key in (PATH_KEYS + MEMORY_PATHS if enabled else PATH_KEYS):
        if key != "output_dir" and not Path(settings[key]).exists():
            errors.append("Missing " + key + ": " + settings[key])
    inventory = databases = None
    if Path(settings["interplan_root"]).is_dir():
        try:
            inventory = official_inventory(settings["interplan_root"], profile)
            databases = database_inventory(settings["nuplan_data_root"], inventory)
            errors.extend("Missing DB: " + item for item in databases["missing_db_files"])
            if databases["missing_base_tokens"]:
                errors.append("Missing official base tokens: " + ", ".join(databases["missing_base_tokens"]))
        except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
    maps = Path(settings["nuplan_maps_root"])
    if not (maps / (profile["map_version"] + ".json")).is_file():
        errors.append("Missing map manifest: " + str(maps / (profile["map_version"] + ".json")))
    if enabled:
        weights = Path(settings["dino_model"]) / "model.safetensors"
        if not weights.is_file():
            errors.append("Missing DINO model.safetensors: " + str(weights))
        else:
            with weights.open("rb") as handle:
                header = handle.read(128)
            if header.startswith(b"version https://git-lfs.github.com/spec/") or weights.stat().st_size < 1048576:
                errors.append("DINO weights are a Git LFS pointer or incomplete file: " + str(weights))
    service = memory = None
    if check_imports:
        env = runtime_environment(settings)
        probes = (
            ("sdk_python", "import interplan; from nuplan.planning.script.run_simulation import run_simulation; "
             "from ep_driver_interplan.planner import EPPlanInterplanPlanner; print('SDK imports OK')"),
            ("numerical_python", "import sys; assert sys.version_info >= (3,12); import numpy,shapely,casadi; "
             "from ep_driver_interplan.configuration import load_model_settings,load_planning_config; "
             "from ep_driver_interplan.pipeline import InterplanPipeline; "
             "from nine_grid.planner_factory import create_planner; "
             "c=load_planning_config(sys.argv[3],memory_retrieval=sys.argv[4]=='1'); "
             "create_planner(c); "
             "load_model_settings(sys.argv[1],sys.argv[2],c); "
             "print('Core imports and selected planning roles OK')"))
        for key, code in probes:
            if not Path(settings[key]).is_file():
                continue
            try:
                result = subprocess.run([settings[key], "-c", code, settings["models_config"],
                                         settings["prompts_config"],settings["parameters"],str(int(enabled))], env=env, cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                if result.returncode:
                    # Only import/config diagnostics are printed, no API requests are made.
                    errors.append(key + " import check failed: " + result.stderr[-2000:])
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(key + " import check failed: " + type(exc).__name__)
        if Path(settings["models_config"]).is_file():
            try:
                service = model_service_inventory(settings["models_config"])
            except (ValueError, OSError, TypeError, AttributeError, yaml.YAMLError) as exc:
                errors.append(str(exc))
        if enabled and check_memory and not errors and inventory is not None:
            try:
                memory = freeze_memory(settings, inventory)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                errors.append(str(exc))
    return dict(ready=not errors, errors=errors, official_profile=profile,
                inventory=inventory, databases=databases,
                model_service=service, frozen_memory=memory,
                runtime=settings,
                method=method, memory_retrieval=enabled,
                input_condition="simulated current tracks + map + BEV; no replay RGB",
                limitations=["temporary borrowing is bounded by native-map geometry, observed traffic and predicted return timing",
                             "offline validation does not certify closed-loop driving"])


def build_command(settings, databases, output_dir):
    output = Path(output_dir).resolve()
    # Hydra's file-source strips ``file://`` literally, unlike a URI parser;
    # ``Path.as_uri()`` produces /C:/ on Windows and hides the planner config.
    searches = ["file://" + (ROOT / "config/interplan").as_posix(),
                "pkg://interplan.planning.script.config.common",
                "pkg://interplan.planning.script.config.simulation",
                "pkg://interplan.planning.script.experiments",
                "pkg://nuplan.planning.script.config.common",
                "pkg://nuplan.planning.script.config.simulation",
                "pkg://nuplan.planning.script.experiments"]
    command = [settings["sdk_python"], str(Path(settings["interplan_root"]) /
               "interplan/planning/script/run_simulation.py"),
               "+simulation=default_interplan_benchmark", "scenario_filter=interplan10",
               "planner=ep_plan_interplan", "seed=0", "worker=sequential",
               ("experiment_name=ep_plan_full_qwen3_vl_32b" if settings.get("memory_retrieval", False)
                else "experiment_name=ep_plan_no_memory_qwen3_vl_32b"), "output_dir=" + output.as_posix(),
               "hydra.searchpath=" + json.dumps(searches),
               "scenario_builder.db_files=" + json.dumps([Path(p).as_posix() for p in databases]),
               "+callback.ep_plan_cleanup={_target_:ep_driver_interplan.callback.EPPlanCleanupCallback}"]
    return command


def freeze_memory(settings, inventory, cache_dir=None):
    """Read and authenticate the library once; no online writes or model calls."""
    code = """
import json,sys,time
from contextlib import redirect_stdout
started=time.monotonic()
last_report=[0.0]
def progress(done,total,accepted,rejected):
 now=time.monotonic()
 if done in (0,total) or done % 20 == 0 or now-last_report[0]>=30:
  print(f'Memory validation: {done}/{total}; accepted={accepted}; rejected={rejected}; elapsed={now-started:.1f}s',file=sys.stderr,flush=True)
  last_report[0]=now
with redirect_stdout(sys.stderr):
 from nine_grid.memory import MemoryStore
 from ep_driver_navsim.memory import select_memory
 logs,tokens=json.loads(sys.argv[2]),json.loads(sys.argv[3])
 store=MemoryStore(sys.argv[1],None)
 records=store.snapshot(workers=int(sys.argv[4]),progress=progress)
 print('Memory provenance: checking evaluation-source disjointness',file=sys.stderr,flush=True)
 selected,snapshot,selection=select_memory(records,store.snapshot_id,logs,tokens)
 if not selected:
  raise ValueError('No compatible evaluation-disjoint memory remains; loaded='+str(len(records))
                   +'; reader_rejected='+str(len(store.audit))+'; examples='+str(store.audit[:3]))
 cache=None
 if sys.argv[5]:
  from ep_driver_interplan.memory_snapshot import save_frozen_memory
  print('Memory snapshot: writing authenticated runtime features and text',file=sys.stderr,flush=True)
  cache=save_frozen_memory(selected,store.snapshot_id,snapshot,selection,store.audit,sys.argv[5],logs,tokens,sys.argv[6])
print(json.dumps(dict(memory_source_snapshot_id=store.snapshot_id,memory_snapshot_id=snapshot,
                     selected_records=len(selected),selection=selection,
                     reader_rejected_records=store.audit,validation_seconds=time.monotonic()-started,
                     source_sha256=sys.argv[6],cache=cache)))
"""
    command = [settings["numerical_python"], "-u", "-c", code, settings["memory_read_dir"],
               json.dumps(inventory["evaluation_logs"]), json.dumps(inventory["evaluation_base_tokens"]),
               str(settings.get("memory_workers", 4)), str(cache_dir) if cache_dir is not None else "",
               source_fingerprint()]
    env = runtime_environment(settings)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    timeout = settings.get("memory_timeout_s", 1800)
    print(f"Validating complete read-only memory library; workers={command[-3]}, deadline={timeout}s",
          file=sys.stderr, flush=True)
    process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    output, errors = [], deque(maxlen=30)

    def drain_stdout():
        for line in process.stdout:
            output.append(line)

    def drain_stderr():
        for line in process.stderr:
            errors.append(line.rstrip())
            print(line, end="", file=sys.stderr, flush=True)

    readers = [threading.Thread(target=drain_stdout, daemon=True),
               threading.Thread(target=drain_stderr, daemon=True)]
    for thread in readers:
        thread.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()  # Only this invocation's validation child, never a service.
        process.wait()
        raise ValueError(f"Memory validation exceeded {timeout}s; no simulation was started. "
                         + "Last progress: " + " | ".join(errors)[-1500:]) from None
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.wait()
        raise
    finally:
        for thread in readers:
            thread.join()
        process.stdout.close()
        process.stderr.close()
    if process.returncode:
        raise ValueError("Cannot authenticate the read-only memory library: "
                         + " | ".join(errors)[-2000:])
    return json.loads("".join(output))


def inspect_model_participation(output_dir):
    """Report failed model participation separately from official driving scores."""
    runtime = Path(output_dir) / "runtime_settings.json"
    enabled = read_json(runtime).get("memory_retrieval", True) if runtime.is_file() else True
    no_memory_scenes = 0
    keys = ("planning_steps", "fast_calls", "fast_valid_answers", "fast_failures",
            "reflection_triggers", "reflection_calls", "reflection_valid_answers",
            "reflection_failures", "reflection_accepted", "reflection_rejected",
            "retrieval_calls", "retrieval_hits")
    totals = {key: 0 for key in keys}
    archives = sorted((Path(output_dir) / "ep_plan").glob("simulation_*"))
    scenes, degraded = [], []
    for archive in archives:
        if not archive.is_dir():
            continue
        item = dict(archive=str(archive.relative_to(output_dir)), reasons=[])
        summary = archive / "pipeline_summary.json"
        if not summary.is_file():
            item["reasons"].append("pipeline_summary_missing")
            degraded.append(item)
            scenes.append(item)
            continue
        try:
            payload = read_json(summary)
            counts = payload["counts"]
            for key in keys:
                if type(counts.get(key)) is not int or counts[key] < 0:
                    raise ValueError("Invalid or missing count: " + key)
            if (counts["fast_valid_answers"] > counts["fast_calls"]
                    or counts["reflection_valid_answers"] > counts["reflection_calls"]):
                raise ValueError("Valid answers exceed model calls")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            item["reasons"].append("pipeline_summary_invalid: " + type(exc).__name__)
            degraded.append(item)
            scenes.append(item)
            continue
        item["counts"] = {key: counts[key] for key in keys}
        if not enabled:
            if (payload.get("memory_retrieval") is False and payload.get("memory_snapshot_id") is None
                    and payload.get("memory_writes") == 0 and counts["retrieval_calls"] == counts["retrieval_hits"] == 0
                    and not (archive / "retrieval.jsonl").exists()):
                no_memory_scenes += 1
            else:
                item["reasons"].append("no_memory_evidence_mismatch")
        for key in keys:
            totals[key] += counts[key]
        if counts["fast_valid_answers"] == 0:
            item["reasons"].append("no_valid_regular_model_answer")
        if counts["fast_failures"]:
            item["reasons"].append("regular_model_requests_or_answers_failed")
        if counts["reflection_failures"]:
            item["reasons"].append("reflection_request_answer_or_replanning_failed")
        if counts["reflection_triggers"] and not counts["reflection_calls"]:
            item["reasons"].append("reflection_triggered_without_model_request")
        if counts["reflection_calls"] and not counts["reflection_valid_answers"]:
            item["reasons"].append("no_valid_reflection_answer")
        if item["reasons"]:
            degraded.append(item)
        scenes.append(item)
    valid_decision_scenes = sum(item.get("counts", {}).get("fast_valid_answers", 0) > 0 for item in scenes)
    all_decisions = len(scenes) == valid_decision_scenes == 80
    no_memory_verified = (not enabled and len(scenes) == no_memory_scenes == 80
                          and not (Path(output_dir) / "memory_snapshot").exists())
    return dict(scenario_archives=len(scenes), scenarios_with_valid_regular_answers=valid_decision_scenes,
                method=method_for(enabled), memory_retrieval=enabled,
                no_memory_verified=no_memory_verified if not enabled else None,
                full_method_activated=enabled and all_decisions,
                configured_method_activated=all_decisions and (enabled or no_memory_verified),
                any_regular_model_answer_valid=totals["fast_valid_answers"] > 0,
                reflection_was_triggered=totals["reflection_triggers"] > 0,
                totals=totals, degraded_scenarios=degraded,
                interpretation="Official simulation success does not certify model participation; "
                    "no model-failure rate threshold is used and official failed scores are retained")


def inspect_result_files(output_dir, expected_tokens):
    """Inspect only this new run; failed/missing official scenarios never disappear.

    ModifiedNuPlanScenario.scenario_name is the base token plus its serialized
    modifications. These are exactly the tokens listed in interplan10.yaml.
    """
    import pandas as pd

    expected = set(expected_tokens)
    if len(expected_tokens) != 80 or len(expected) != 80:
        raise ValueError("Result validation requires the frozen official 80-scene inventory")
    root = Path(output_dir)
    report = root / "runner_report.parquet"
    if not report.is_file():
        return dict(complete=False, error="runner_report_missing")
    rows = pd.read_parquet(report)
    required = {"scenario_name", "planner_name", "succeeded"}
    if not required <= set(rows.columns):
        return dict(complete=False, error="runner_report_columns_missing")
    names = rows["scenario_name"].astype(str)
    success = rows["succeeded"].fillna(False).eq(True)
    planner = "EP-Plan-Qwen3-VL-32B"
    errors = []
    if len(rows) != 80 or names.nunique() != 80 or set(names) != expected:
        errors.append("runner_scenario_inventory_mismatch")
    if not success.all():
        errors.append("official_runner_failures")
    if not rows["planner_name"].eq(planner).all():
        errors.append("unexpected_or_mixed_planner")
    files = sorted((root / "aggregator_metric").glob("*.parquet"))
    final, scored = [], []
    for file in files:
        table = pd.read_parquet(file)
        needed = {"scenario", "planner_name", "num_scenarios", "score"}
        if not needed <= set(table.columns):
            errors.append("aggregator_columns_missing")
            continue
        final.extend(table.loc[table["scenario"] == "final_score",
                               ["planner_name", "num_scenarios", "score"]].to_dict("records"))
        scored.extend(table.loc[table["scenario"].isin(expected),
                                ["scenario", "planner_name", "score"]].to_dict("records"))
    if (len(final) != 1 or final[0]["num_scenarios"] != 80
            or final[0]["planner_name"] != planner):
        errors.append("official_final_missing_or_duplicated")
    elif not isinstance(final[0]["score"], (int, float)) or not math.isfinite(final[0]["score"]) or not 0 <= final[0]["score"] <= 1:
        errors.append("official_final_score_invalid")
    scored_names = [row["scenario"] for row in scored]
    if (len(scored_names) != 80 or len(set(scored_names)) != 80 or set(scored_names) != expected
            or any(row["planner_name"] != planner for row in scored)):
        errors.append("scored_scenario_inventory_mismatch")
    if any(not isinstance(row["score"], (int, float)) or not math.isfinite(row["score"])
           or not 0 <= row["score"] <= 1 for row in scored):
        errors.append("scenario_score_invalid")
    # JSON uses null rather than NaN for failed score artifacts, without treating
    # the missing values as zeros or claiming the run was complete.
    for row in final:
        if not isinstance(row["score"], (int, float)) or not math.isfinite(row["score"]):
            row["score"] = None
    participation = inspect_model_participation(root)
    return dict(complete=not errors, episodes=len(rows), succeeded=int(success.sum()),
                missing_scenarios=sorted(expected - set(names)),
                unexpected_scenarios=sorted(set(names) - expected),
                official_final=final, errors=errors, model_participation=participation,
                configured_method_activated=participation["configured_method_activated"],
                no_memory_verified=participation["no_memory_verified"],
                full_method_activated=participation["full_method_activated"])


def result_status(settings, output_dir, env, inventory):
    code = """
import json,sys
from ep_driver_interplan.launch import inspect_result_files
try:
 result=inspect_result_files(sys.argv[1],json.loads(sys.argv[2]))
except Exception as exc:
 result=dict(complete=False,error='official_result_read_failed',detail=type(exc).__name__+': '+str(exc))
print(json.dumps(result,allow_nan=False))
raise SystemExit(0 if result['complete'] else 2)
"""
    result = subprocess.run([settings["sdk_python"], "-c", code, str(output_dir),
                             json.dumps(inventory["scenario_tokens"])], env=env,
                            capture_output=True, text=True, timeout=60)
    if result.returncode not in (0, 2):
        raise RuntimeError("Official result inspection failed: " + result.stderr[-2000:])
    return json.loads(result.stdout)


def _freeze_run_memory(settings, audit, output):
    try:
        memory = freeze_memory(settings, audit["inventory"], output / "memory_snapshot")
        if not memory.get("cache"):
            raise ValueError("Authenticated runtime memory snapshot was not created")
        if memory.get("source_sha256") != source_fingerprint():
            raise ValueError("Source changed during memory authentication; no simulation was started")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        (output / "evaluation_status.json").write_text(json.dumps(dict(
            complete=False, official_simulation_complete=False, stage="memory_validation",
            errors=[str(exc)], simulation_started=False), ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    return memory


def evaluate(settings, audit):
    enabled = settings["memory_retrieval"]
    method = method_for(enabled)
    if not audit["ready"] or audit.get("method", method) != method:
        raise ValueError("Preflight did not pass for the requested method; no simulation was started")
    output = Path(settings["output_dir"])
    # An interrupted run is evidence. Never overwrite it or silently mix repetitions.
    output.mkdir(parents=True, exist_ok=False)
    memory = _freeze_run_memory(settings, audit, output) if enabled else None
    audit = dict(audit, frozen_memory=memory, memory_retrieval=enabled)
    profile = dict(audit["official_profile"])
    profile["evaluation_base_tokens"] = audit["inventory"]["evaluation_base_tokens"]
    parameters = planning_parameters(read_json(settings["parameters"]), profile,
                                     settings.get("dino_model"), settings.get("dino_device", "cpu"),
                                     memory_retrieval=enabled,
                                     debug_trajectories=settings.get("debug_trajectories", False))
    parameters["environment"] = dict(desired_speed_mps=settings["desired_speed_mps"])
    # Official execution must bind the actual tracker/motion model; never
    # silently fall back to the ideal numerical plant if metadata is lost.
    parameters["interplan"]["require_execution_model"] = True
    if enabled:
        parameters["interplan"].update({key: memory[key] for key in
                                       ("memory_source_snapshot_id", "memory_snapshot_id")})
    parameter_path = output / "planning_parameters.json"
    parameter_path.write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")
    inputs = ("parameters", "models_config", "prompts_config")
    frozen = dict(settings, method=method, parameters=str(parameter_path), source_parameters=settings["parameters"],
                  source_sha256=memory["source_sha256"] if enabled else source_fingerprint(),
                  config_file_sha256={key: sha256_file(settings[key]) for key in inputs})
    frozen["frozen_parameters_sha256"] = sha256_file(parameter_path)
    if enabled:
        frozen["frozen_memory_cache"] = memory["cache"]
    frozen["memory_runtime_mode"] = "run_shared" if enabled else "disabled"
    settings_path = output / "runtime_settings.json"
    settings_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    command = build_command(settings, audit["databases"]["db_files"], output)
    manifest = dict(audit, command=command, started_wall_time=time.time(), memory=memory,
                    source_sha256=frozen["source_sha256"],
                    official_metrics_modified=False, memory_write_enabled=False,
                    memory_runtime_policy=frozen["memory_runtime_mode"],
                    method=method, semantic_hz=1, internal_quality_is_official_score=False)
    (output / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    env = runtime_environment(settings)
    env.update(EP_INTERPLAN_PARAMETERS=str(parameter_path), EP_INTERPLAN_SETTINGS=str(settings_path),
               EP_INTERPLAN_NUMERICAL_PYTHON=settings["numerical_python"],
               EP_INTERPLAN_MODELS=settings["models_config"])
    if enabled:
        env["EP_INTERPLAN_MEMORY"] = settings["memory_read_dir"]
    print(f"Running official 80 scenarios with seed=0, method={method}; output:", output, flush=True)
    completed = subprocess.run(command, cwd=ROOT, env=env)
    status = result_status(settings, output, env, audit["inventory"])
    status.update(method=method, memory_retrieval=enabled)
    status["sdk_exit_code"] = completed.returncode
    if completed.returncode != 0:
        status["complete"] = False
        status.setdefault("errors", []).append("official_sdk_exit_nonzero")
    status["official_simulation_complete"] = bool(status["complete"])
    (output / "evaluation_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if completed.returncode == 0 and status["complete"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "evaluate"))
    parser.add_argument("--config", required=True, help="Personal runtime JSON; official conditions remain frozen")
    parser.add_argument("--debug-trajectories", action="store_true", help="Save per-frame PDM/MPC comparison BEV")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config)
        settings["debug_trajectories"] = args.debug_trajectories
        # Evaluate freezes a library only if this run explicitly enables retrieval.
        audit = preflight(settings, check_memory=args.command == "check")
        if args.command == "check":
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return 0 if audit["ready"] else 2
        return evaluate(settings, audit)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
