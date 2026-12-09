"""Authenticated, run-owned memory snapshots shared by scenario workers.

The original library is fully checked before this module is called.  Only the
already selected runtime records and arrays are copied; the complete historical
teacher evidence stays in the original read-only library.  No pickle is used.
"""
from dataclasses import fields
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from nine_grid.contracts import Representations


SCHEMA = "interplan-authenticated-memory-snapshot-1"


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate frozen memory JSON field")
        result[key] = value
    return result


def _read_json(raw):
    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("Non-finite snapshot JSON")
        return value
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
        parse_float=finite_float,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Non-finite snapshot JSON")))


def _identities(values, name):
    if (not isinstance(values, (list, tuple))
            or any(not isinstance(value, str) or not value for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("Invalid frozen memory " + name)
    return sorted(values)


def _text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError("Missing frozen memory " + name)
    return value


def _encode(value, arrays):
    if isinstance(value, Representations):
        return {"$representations": {field.name: _encode(getattr(value, field.name), arrays)
                                     for field in fields(Representations)}}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("Frozen memory forbids object arrays")
        name = "a" + str(len(arrays))
        arrays[name] = value
        return {"$array": name}
    if isinstance(value, np.generic):
        return _encode(value.item(), arrays)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Frozen memory metadata keys must be strings")
        # Tag all mappings, including user mappings that happen to contain a
        # reserved-looking key.  The codec never guesses metadata types.
        return {"$mapping": {key: _encode(child, arrays) for key, child in value.items()}}
    if isinstance(value, tuple):
        return {"$tuple": [_encode(child, arrays) for child in value]}
    if isinstance(value, list):
        return [_encode(child, arrays) for child in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("Unsupported frozen memory metadata value: " + type(value).__name__)


def _decode(value, arrays, used):
    if isinstance(value, list):
        return [_decode(child, arrays, used) for child in value]
    if not isinstance(value, dict):
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        raise ValueError("Invalid frozen memory JSON value")
    if len(value) != 1:
        raise ValueError("Invalid frozen memory typed value")
    if "$array" in value:
        name = value["$array"]
        if not isinstance(name, str) or name not in arrays:
            raise ValueError("Unknown frozen memory array")
        used.add(name)
        return arrays[name]
    if "$mapping" in value and isinstance(value["$mapping"], dict):
        return {key: _decode(child, arrays, used) for key, child in value["$mapping"].items()}
    if "$tuple" in value and isinstance(value["$tuple"], list):
        return tuple(_decode(child, arrays, used) for child in value["$tuple"])
    if "$representations" in value:
        body = value["$representations"]
        expected = {field.name for field in fields(Representations)}
        if not isinstance(body, dict) or set(body) != expected:
            raise ValueError("Frozen memory representation contract differs")
        return Representations(**{key: _decode(child, arrays, used) for key, child in body.items()})
    raise ValueError("Unknown frozen memory typed value")


def _validate_selection(records, source_id, selected_id, selection):
    _text(source_id, "source snapshot ID")
    _text(selected_id, "selected snapshot ID")
    if not isinstance(selection, dict) or selection.get("source_snapshot_id") != source_id:
        raise ValueError("Frozen memory source selection differs")
    if selection.get("policy") != "exclude_evaluation_logs_and_tokens_v1":
        raise ValueError("Frozen memory selection policy differs")
    if (type(selection.get("selected_records")) is not int
            or selection["selected_records"] != len(records)
            or type(selection.get("source_records")) is not int
            or selection["source_records"] < len(records)
            or not isinstance(selection.get("excluded_records"), list)
            or selection["source_records"] != len(records) + len(selection["excluded_records"])):
        raise ValueError("Frozen memory selection counts differ")
    ids = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Frozen memory record must be a mapping")
        ids.append(_text(record.get("id"), "record ID"))
        if not isinstance(record.get("_representations"), Representations):
            raise ValueError("Frozen memory record has no loaded representations")
    actual = _digest(dict(selection=selection, selected_ids=sorted(ids)))
    if actual != selected_id:
        raise ValueError("Frozen memory selected snapshot ID differs")


def save_frozen_memory(records, source_id, selected_id, selection, audit, path,
                       evaluation_logs, evaluation_tokens, source_sha256):
    """Write a new run-owned directory after complete original authentication.

    ``path`` must not exist.  Returned hashes are bound into the frozen runtime
    settings; scenario workers never trust an unbound local cache file.
    """
    from ep_driver_navsim.memory import memory_provenance

    records = list(records)
    if not records:
        raise ValueError("Frozen memory cannot be empty")
    _validate_selection(records, source_id, selected_id, selection)
    logs = _identities(evaluation_logs, "evaluation logs")
    tokens = _identities(evaluation_tokens, "evaluation tokens")
    _text(source_sha256, "source fingerprint")
    if not isinstance(audit, list):
        raise ValueError("Frozen memory audit must be a list")
    provenance = []
    for record in records:
        record_logs, record_tokens = memory_provenance(record)
        if set(logs) & record_logs or set(tokens) & record_tokens:
            raise ValueError("Frozen memory overlaps evaluation sources")
        provenance.append(dict(id=record["id"], revision=record.get("revision", 1),
                               logs=sorted(record_logs), tokens=sorted(record_tokens)))
    arrays = {}
    encoded = _encode(records, arrays)
    # Keep even unknown-state NaNs exactly as binary array evidence. Object
    # arrays and non-finite JSON metadata remain forbidden.
    array_index = {name: dict(dtype=value.dtype.str, shape=list(value.shape))
                   for name, value in arrays.items()}
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    raw_arrays = buffer.getvalue()
    arrays_sha = hashlib.sha256(raw_arrays).hexdigest()
    manifest = dict(schema=SCHEMA, source_snapshot_id=source_id,
        selected_snapshot_id=selected_id, selected_records=len(records),
        selection=selection, audit=audit, evaluation_logs=logs,
        evaluation_tokens=tokens, source_sha256=source_sha256,
        provenance=provenance, records=encoded, arrays_file="arrays.npz",
        arrays_sha256=arrays_sha, arrays=array_index)
    raw_manifest = _json_bytes(manifest)
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    created = []
    try:
        array_path = path / "arrays.npz"
        with array_path.open("xb") as stream:
            created.append(array_path)
            stream.write(raw_arrays)
        manifest_path = path / "manifest.json"
        with manifest_path.open("xb") as stream:
            created.append(manifest_path)
            stream.write(raw_manifest)
    except Exception:
        for created_path in reversed(created):
            created_path.unlink(missing_ok=True)
        path.rmdir()
        raise
    return dict(schema=SCHEMA, path=str(manifest_path),
        sha256=hashlib.sha256(raw_manifest).hexdigest(), arrays_sha256=arrays_sha,
        source_snapshot_id=source_id, selected_snapshot_id=selected_id,
        selected_records=len(records))


def _copy_metadata(value):
    """Fresh metadata per consumer, sharing only immutable numeric arrays."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, Representations):
        return Representations(**{field.name: _copy_metadata(getattr(value, field.name))
                                  for field in fields(Representations)})
    if isinstance(value, dict):
        return {key: _copy_metadata(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_copy_metadata(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_copy_metadata(child) for child in value)
    return value


class FrozenMemoryStore:
    """Selected records whose complete source authentication predates this run."""
    write_dir = None

    def __init__(self, records, manifest):
        self._records = tuple(records)
        self.snapshot_id = manifest["source_snapshot_id"]
        self.selected_snapshot_id = manifest["selected_snapshot_id"]
        self.selection = manifest["selection"]
        self.audit = manifest["audit"]
        self.evaluation_logs = manifest["evaluation_logs"]
        self.evaluation_tokens = manifest["evaluation_tokens"]
        self.source_sha256 = manifest["source_sha256"]

    def snapshot(self):
        return _copy_metadata(list(self._records))

    def validate_binding(self, source_id, selected_id, logs, tokens):
        if source_id != self.snapshot_id or selected_id != self.selected_snapshot_id:
            raise ValueError("Frozen memory differs from the frozen run")
        if (_identities(logs, "evaluation logs") != self.evaluation_logs
                or _identities(tokens, "evaluation tokens") != self.evaluation_tokens):
            raise ValueError("Frozen memory evaluation scope differs from the frozen run")


def load_frozen_memory(descriptor, expected_source, expected_selected, logs, tokens,
                       source_sha):
    """Verify the run-bound JSON and binary bytes before exposing records."""
    if not isinstance(descriptor, dict) or descriptor.get("schema") != SCHEMA:
        raise ValueError("Unrecognized frozen memory descriptor")
    path = Path(_text(descriptor.get("path"), "manifest path")).expanduser().resolve()
    raw_manifest = path.read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != descriptor.get("sha256"):
        raise ValueError("Frozen memory manifest changed")
    manifest = _read_json(raw_manifest)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("Unrecognized frozen memory manifest")
    for key, expected in (("source_snapshot_id", expected_source),
                           ("selected_snapshot_id", expected_selected),
                           ("source_sha256", source_sha)):
        if manifest.get(key) != _text(expected, key):
            raise ValueError("Frozen memory binding changed: " + key)
    for key in ("source_snapshot_id", "selected_snapshot_id", "selected_records", "arrays_sha256"):
        if manifest.get(key) != descriptor.get(key):
            raise ValueError("Frozen memory descriptor differs: " + key)
    if (manifest.get("evaluation_logs") != _identities(logs, "evaluation logs")
            or manifest.get("evaluation_tokens") != _identities(tokens, "evaluation tokens")):
        raise ValueError("Frozen memory evaluation scope changed")
    if manifest.get("arrays_file") != "arrays.npz":
        raise ValueError("Invalid frozen memory arrays path")
    raw_arrays = (path.parent / "arrays.npz").read_bytes()
    if hashlib.sha256(raw_arrays).hexdigest() != manifest.get("arrays_sha256"):
        raise ValueError("Frozen memory arrays changed")
    index = manifest.get("arrays")
    if not isinstance(index, dict):
        raise ValueError("Frozen memory array index missing")
    arrays = {}
    with np.load(BytesIO(raw_arrays), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)) or set(archive.files) != set(index):
            raise ValueError("Frozen memory array inventory differs")
        for name in archive.files:
            value = archive[name]
            if (value.dtype.hasobject or index[name] != dict(dtype=value.dtype.str, shape=list(value.shape))):
                raise ValueError("Frozen memory array contract differs")
            value.setflags(write=False)
            arrays[name] = value
    used = set()
    records = _decode(manifest.get("records"), arrays, used)
    if not isinstance(records, list) or not records or used != set(arrays):
        raise ValueError("Frozen memory records or used array inventory differ")
    _validate_selection(records, expected_source, expected_selected, manifest.get("selection"))
    if len(records) != manifest.get("selected_records") or not isinstance(manifest.get("audit"), list):
        raise ValueError("Frozen memory record counts or audit differ")
    provenance = manifest.get("provenance")
    if not isinstance(provenance, list) or len(provenance) != len(records):
        raise ValueError("Frozen memory provenance inventory differs")
    for record, evidence in zip(records, provenance):
        if (not isinstance(evidence, dict) or evidence.get("id") != record["id"]
                or evidence.get("revision") != record.get("revision", 1)):
            raise ValueError("Frozen memory provenance binding differs")
        known_logs = _identities(evidence.get("logs"), "source logs")
        known_tokens = _identities(evidence.get("tokens"), "source tokens")
        if set(logs) & set(known_logs) or set(tokens) & set(known_tokens):
            raise ValueError("Frozen memory overlaps evaluation sources")
    return FrozenMemoryStore(records, manifest)
