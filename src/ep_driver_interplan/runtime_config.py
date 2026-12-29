"""Generate personal interPlan paths and model roles without touching services."""
import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import yaml

from .configuration import ROOT


PATH_OPTIONS = {
    "sdk_python": "sdk_python",
    "numerical_python": "numerical_python",
    "interplan_root": "interplan_root",
    "nuplan_root": "nuplan_root",
    "data_root": "nuplan_data_root",
    "maps_root": "nuplan_maps_root",
    "dino_model": "dino_model",
    "memory_read_dir": "memory_read_dir",
}


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or any(char in value for char in "\x00\r\n"):
        raise ValueError(name + " must be non-empty single-line text")
    return value.strip()


def prepare_runtime(run_name, *, root=None, overwrite=False, base_url=None,
                    model_id=None, dino_device=None, **paths):
    """Only write two ignored local configuration files; never probe paths/API.

    Server paths remain literal POSIX strings when generated on Windows.
    Missing data and an offline service are reported later by the read-only
    benchmark preflight, not guessed or repaired by this configuration helper.
    """
    root = Path(root if root is not None else ROOT).resolve()
    if (not isinstance(run_name, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_name) is None):
        raise ValueError("run-name must contain 1-80 ASCII letters, digits, dots, underscores or hyphens")
    if set(paths) - set(PATH_OPTIONS):
        raise ValueError("Unknown path option: " + ", ".join(sorted(set(paths) - set(PATH_OPTIONS))))
    config_dir = root / "config"
    runtime = json.loads((config_dir / "interplan/example.json").read_text(encoding="utf-8-sig"))
    models = yaml.safe_load((config_dir / "models.interplan.example.yaml").read_text(encoding="utf-8-sig"))
    for option, field in PATH_OPTIONS.items():
        if paths.get(option) is not None:
            runtime[field] = _text(paths[option], option)
    if dino_device is not None:
        device = _text(dino_device, "dino-device")
        if re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
            raise ValueError("dino-device must be cpu, cuda or cuda:<index>")
        runtime["dino_device"] = device
    runtime["output_dir"] = "outputs/interplan/" + run_name
    if base_url is not None:
        value = _text(base_url, "base-url").rstrip("/")
        address = urlsplit(value)
        if (address.scheme not in ("http", "https") or not address.hostname
                or address.username is not None or address.password is not None
                or address.query or address.fragment):
            raise ValueError("base-url must be HTTP(S) without embedded credentials, query or fragment")
        for role in ("fast", "reflection"):
            models[role]["base_url"] = value
    if model_id is not None:
        value = _text(model_id, "model-id")
        for role in ("fast", "reflection"):
            models[role]["model"] = value
    # Runtime never stores a secret. Both prompts can read the same optional
    # credential from the caller's environment through this declared name.
    for role in ("fast", "reflection"):
        models[role]["api_key_env"] = "INTERPLAN_MODEL_API_KEY"
    runtime_path = config_dir / "interplan.local.json"
    models_path = config_dir / "models.interplan.local.yaml"
    existing = [path for path in (runtime_path, models_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Personal configuration already exists; preserved: "
                              + ", ".join(str(path) for path in existing)
                              + ". Use --overwrite only when you intend to replace it.")
    payloads = [(runtime_path, json.dumps(runtime, ensure_ascii=False, indent=2) + "\n"),
                (models_path, yaml.safe_dump(models, allow_unicode=True, sort_keys=False))]
    created = []
    try:
        for path, payload in payloads:
            with path.open("w" if overwrite else "x", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
            created.append(path)
    except Exception:
        # In default exclusive-create mode these files belong only to this
        # failed invocation. Never remove or roll back another user's files.
        if not overwrite:
            for path in created:
                path.unlink()
        raise
    return dict(runtime_config=str(runtime_path), models_config=str(models_path),
                output_dir=runtime["output_dir"], model=models["fast"]["model"],
                base_url=models["fast"]["base_url"], secrets_written=False,
                memory_retrieval=runtime.get("memory_retrieval", False),
                paths_checked=False, service_started=False, evaluation_started=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True, help="Unique name for outputs/interplan/<name>")
    parser.add_argument("--base-url", help="OpenAI-compatible service, e.g. http://127.0.0.1:8003/v1")
    parser.add_argument("--model-id", help="Actual served model ID for the declared Qwen3-VL-32B weights")
    for key in PATH_OPTIONS:
        parser.add_argument("--" + key.replace("_", "-"), help="Override the literal server path")
    parser.add_argument("--dino-device", help="cpu (default) or an explicitly chosen cuda:<index>")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing personal configurations")
    args = parser.parse_args(argv)
    try:
        result = prepare_runtime(args.run_name, overwrite=args.overwrite,
            base_url=args.base_url, model_id=args.model_id, dino_device=args.dino_device,
            **{name: getattr(args, name) for name in PATH_OPTIONS})
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, type(exc).__name__ + ": " + str(exc) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Configuration created only. Next run scripts/run_interplan.py check --config config/interplan.local.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
