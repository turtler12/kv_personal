#!/usr/bin/env python3
"""Build the final benchmark specification from validated frozen-parity evidence.

The builder consumes ``evidence.json`` and ``items.jsonl`` produced by the real
KVT RowLog extractor. It verifies every referenced result, score, map, task-pin,
pipeline, manifest, and item-lock artifact before emitting deterministic YAML.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

SCHEMA_VERSION = 1
EVIDENCE_FORMAT = "qwen38-frozen-parity-evidence-v1"
MAP_ARMS = (
    "map:sup1k_s2_tok",
    "map:task_deveval_qwen38_frozen",
    "map:task_bcb_t1024_qwen38_frozen",
)
EXTERNAL_INVENTORY_SCHEMA = "kvt-campaign-external-objects-v1"
EXTERNAL_MARKER = "preverified"
NATIVE_ARM = "native:receiver"
ARMS = (*MAP_ARMS, NATIVE_ARM)
PENDING_TEXT = {"", "pending", "unknown", "tbd", "todo", "n/a", "null", "none"}


class ValidationError(ValueError):
    """Raised when campaign artifacts cannot support the final benchmark claim."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path, *, display: str | None = None) -> dict[str, Any]:
    return {"path": display or path.as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"{path}: expected a JSON object")
    return value


def _required(mapping: Mapping[str, Any], fields: Sequence[str], where: str) -> None:
    missing = [field for field in fields if field not in mapping]
    if missing:
        raise ValidationError(f"{where}: missing required fields: {', '.join(missing)}")
    unresolved = [
        field
        for field in fields
        if mapping[field] is None
        or (isinstance(mapping[field], str) and mapping[field].strip().lower() in PENDING_TEXT)
    ]
    if unresolved:
        raise ValidationError(f"{where}: unresolved required fields: {', '.join(unresolved)}")


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValidationError(f"{where}: expected a finite numeric score")
    return float(value)


def _safe_path(root: Path, relative: Any, where: str) -> Path:
    if not isinstance(relative, str):
        raise ValidationError(f"{where}: path must be a string")
    pure = PurePosixPath(relative)
    if not relative or relative.startswith("/") or pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValidationError(f"{where}: unsafe relative path: {relative!r}")
    path = root.joinpath(*pure.parts)
    if not path.is_file():
        raise ValidationError(f"{where}: missing artifact: {path}")
    return path


def _verify_declared_artifact(root: Path, item: Mapping[str, Any], where: str) -> dict[str, Any]:
    _required(item, ("path", "bytes", "sha256"), where)
    path = _safe_path(root, item["path"], where)
    size = item["bytes"]
    digest = item["sha256"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValidationError(f"{where}: bytes must be a non-negative integer")
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValidationError(f"{where}: invalid SHA-256")
    actual_size, actual_digest = path.stat().st_size, sha256(path)
    if actual_size != size:
        raise ValidationError(f"{where}: byte-size mismatch for {item['path']}: expected {size}, got {actual_size}")
    if actual_digest != digest:
        raise ValidationError(f"{where}: SHA-256 mismatch for {item['path']}")
    return {"path": item["path"], "bytes": size, "sha256": digest}


def load_external_inventory(path: Path) -> tuple[str, dict[str, dict[str, Any]], str]:
    """Load the publication inventory without accessing any external object bytes."""
    try:
        raw = path.read_bytes()
        inventory = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"external inventory is not readable valid JSON: {path}") from exc
    if not isinstance(inventory, dict) or set(inventory) != {"schema", "source", "files"}:
        raise ValidationError("external inventory must contain exactly schema, source, and files")
    if inventory["schema"] != EXTERNAL_INVENTORY_SCHEMA or not isinstance(inventory["source"], str) or not inventory["source"]:
        raise ValidationError(f"external inventory must use schema {EXTERNAL_INVENTORY_SCHEMA} and a non-empty string source")
    if not isinstance(inventory["files"], list) or not inventory["files"]:
        raise ValidationError("external inventory must contain at least one file")
    files: dict[str, dict[str, Any]] = {}
    for item in inventory["files"]:
        if not isinstance(item, dict) or set(item) != {"path", "sha256", "size"}:
            raise ValidationError("external inventory file entries require exactly path, sha256, and size")
        relative = item.get("path")
        pure = PurePosixPath(relative) if isinstance(relative, str) else PurePosixPath()
        if (not isinstance(relative, str) or not relative or relative.startswith("/") or pure.is_absolute()
                or any(part in {"", ".", ".."} for part in pure.parts)):
            raise ValidationError(f"external inventory has unsafe path: {relative!r}")
        digest, size = item.get("sha256"), item.get("size")
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValidationError(f"external inventory has invalid SHA-256 for {relative}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValidationError(f"external inventory has invalid size for {relative}")
        if relative in files:
            raise ValidationError(f"external inventory has duplicate path: {relative}")
        files[relative] = {"path": relative, "bytes": size, "sha256": digest}
    return inventory["source"], files, hashlib.sha256(raw).hexdigest()


def _verify_external_artifact(item: Mapping[str, Any], inventory: Mapping[str, Mapping[str, Any]],
                              inventory_sha256: str, where: str) -> dict[str, Any]:
    if set(item) != {"path", "bytes", "sha256", "external", "external_inventory_sha256"}:
        raise ValidationError(
            f"{where}: external artifact requires exactly path, bytes, sha256, external, and external_inventory_sha256"
        )
    _required(item, ("path", "bytes", "sha256", "external", "external_inventory_sha256"), where)
    if item["external"] != EXTERNAL_MARKER:
        raise ValidationError(f"{where}: external marker must be {EXTERNAL_MARKER}")
    if item["external_inventory_sha256"] != inventory_sha256:
        raise ValidationError(f"{where}: external inventory SHA-256 mismatch")
    expected = inventory.get(str(item["path"]))
    declared = {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
    if expected != declared:
        raise ValidationError(f"{where}: path/bytes/SHA-256 do not exactly match external inventory")
    return {**declared, "external": EXTERNAL_MARKER, "external_inventory_sha256": inventory_sha256}


def _read_items(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"{path}: cannot read item evidence: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValidationError(f"{path}:{line_number}: expected an object")
        rows.append(row)
    if not rows:
        raise ValidationError(f"{path}: no item evidence")
    return rows


def _validate_items(rows: Sequence[Mapping[str, Any]], item_lock: Mapping[str, Any]) -> None:
    locked = item_lock.get("evals")
    if not isinstance(locked, Mapping) or not locked:
        raise ValidationError("item lock: evals must be a non-empty object")
    expected = [
        (eval_id, item["id"], item["prompt_sha256"])
        for eval_id in sorted(locked)
        for item in locked[eval_id]["items"]
    ]
    if len(rows) != len(expected):
        raise ValidationError(f"items.jsonl: expected {len(expected)} locked rows, got {len(rows)}")
    for index, (row, (eval_id, item_id, prompt_digest)) in enumerate(zip(rows, expected, strict=True), 1):
        where = f"items.jsonl:{index}"
        _required(row, ("eval_id", "item_id", "prompt_sha256", "arms", "scores"), where)
        if (row["eval_id"], row["item_id"], row["prompt_sha256"]) != (eval_id, item_id, prompt_digest):
            raise ValidationError(f"{where}: row order or item-lock digest differs")
        if not isinstance(prompt_digest, str) or len(prompt_digest) != 64:
            raise ValidationError(f"{where}: invalid prompt SHA-256")
        arms, scores = row["arms"], row["scores"]
        if not isinstance(arms, Mapping) or set(arms) != set(ARMS):
            raise ValidationError(f"{where}: arms must be exactly {', '.join(ARMS)}")
        if not isinstance(scores, Mapping) or set(scores) != set(ARMS):
            raise ValidationError(f"{where}: scores must be exactly {', '.join(ARMS)}")
        for arm in ARMS:
            arm_row = arms[arm]
            if not isinstance(arm_row, Mapping):
                raise ValidationError(f"{where}: missing completed row for {arm}")
            _required(arm_row, ("score", "scored", "retry_pending"), f"{where} {arm}")
            if arm_row["scored"] is not True:
                raise ValidationError(f"{where}: unscored row for {arm}")
            if arm_row["retry_pending"] is not False:
                raise ValidationError(f"{where}: retry remains pending for {arm}")
            score = _finite(arm_row["score"], f"{where} {arm}")
            if _finite(scores[arm], f"{where} score {arm}") != score:
                raise ValidationError(f"{where}: score aliases disagree for {arm}")


def _validate_evidence(evidence_dir: Path, item_lock_path: Path, kvt_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    evidence_path, items_path = evidence_dir / "evidence.json", evidence_dir / "items.jsonl"
    evidence, item_lock = _load_object(evidence_path), _load_object(item_lock_path)
    if evidence.get("format") != EVIDENCE_FORMAT:
        raise ValidationError(f"{evidence_path}: expected format {EVIDENCE_FORMAT}")
    if evidence.get("arms") != list(ARMS):
        raise ValidationError(f"{evidence_path}: unexpected arm order or membership")
    lock_digest = sha256(item_lock_path)
    if not isinstance(evidence.get("item_lock"), Mapping) or evidence["item_lock"].get("sha256") != lock_digest:
        raise ValidationError(f"{evidence_path}: item-lock SHA-256 mismatch")
    rows = _read_items(items_path)
    _validate_items(rows, item_lock)

    locked = item_lock["evals"]
    expected_sources = {(eval_id, arm) for eval_id in locked for arm in ARMS}
    sources = evidence.get("sources")
    if not isinstance(sources, list):
        raise ValidationError(f"{evidence_path}: sources must be a list")
    seen_sources: set[tuple[str, str]] = set()
    verified_source_artifacts: dict[tuple[str, int], dict[str, Any]] = {}
    for index, source in enumerate(sources):
        where = f"{evidence_path}:sources[{index}]"
        if not isinstance(source, Mapping):
            raise ValidationError(f"{where}: expected an object")
        _required(source, ("eval_id", "source_eval_id", "arm", "result_key", "result_files", "scored_items"), where)
        key = (source["eval_id"], source["arm"])
        if key in seen_sources:
            raise ValidationError(f"{where}: duplicate source {key}")
        seen_sources.add(key)
        if key not in expected_sources:
            raise ValidationError(f"{where}: source is outside the frozen contract: {key}")
        locked_n = len(locked[source["eval_id"]]["items"])
        if source["scored_items"] != locked_n:
            raise ValidationError(f"{where}: expected {locked_n} scored items, got {source['scored_items']}")
        result_files = source["result_files"]
        if not isinstance(result_files, list) or not result_files:
            raise ValidationError(f"{where}: result_files must be a non-empty list")
        for artifact_index, artifact in enumerate(result_files):
            if not isinstance(artifact, Mapping):
                raise ValidationError(f"{where}: invalid result artifact")
            verified = _verify_declared_artifact(kvt_root, artifact, f"{where}.result_files[{artifact_index}]")
            verified_source_artifacts[(str(verified["path"]), verified["bytes"])] = verified
        score_path = source.get("score_path")
        if score_path is not None:
            score_artifact = {"path": score_path, "bytes": source.get("score_bytes"), "sha256": source.get("score_sha256")}
            verified = _verify_declared_artifact(kvt_root, score_artifact, f"{where}.score")
            verified_source_artifacts[(str(verified["path"]), verified["bytes"])] = verified
    if seen_sources != expected_sources:
        missing = sorted(expected_sources - seen_sources)
        raise ValidationError(f"{evidence_path}: missing source coverage: {missing}")

    comparisons = evidence.get("comparisons")
    expected_comparisons = {(eval_id, arm) for eval_id in locked for arm in MAP_ARMS}
    if not isinstance(comparisons, list):
        raise ValidationError(f"{evidence_path}: comparisons must be a list")
    seen_comparisons: set[tuple[str, str]] = set()
    for index, comparison in enumerate(comparisons):
        where = f"{evidence_path}:comparisons[{index}]"
        if not isinstance(comparison, Mapping):
            raise ValidationError(f"{where}: expected an object")
        _required(comparison, ("eval_id", "map_arm", "base_arm", "locked_n", "mapped_scored_n", "native_scored_n", "mapped_mean", "native_mean", "paired"), where)
        key = (comparison["eval_id"], comparison["map_arm"])
        if key in seen_comparisons or key not in expected_comparisons:
            raise ValidationError(f"{where}: duplicate or unexpected comparison {key}")
        seen_comparisons.add(key)
        locked_n = len(locked[comparison["eval_id"]]["items"])
        if comparison["base_arm"] != NATIVE_ARM or any(comparison[field] != locked_n for field in ("locked_n", "mapped_scored_n", "native_scored_n")):
            raise ValidationError(f"{where}: incomplete paired coverage")
        _finite(comparison["mapped_mean"], f"{where}.mapped_mean")
        _finite(comparison["native_mean"], f"{where}.native_mean")
        paired = comparison["paired"]
        if not isinstance(paired, Mapping) or paired.get("n") != locked_n:
            raise ValidationError(f"{where}: incomplete paired estimate")
        _finite(paired.get("mean_delta"), f"{where}.paired.mean_delta")
        interval = paired.get("percentile95")
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValidationError(f"{where}: invalid percentile95 interval")
        _finite(interval[0], f"{where}.paired.percentile95[0]")
        _finite(interval[1], f"{where}.paired.percentile95[1]")
    if seen_comparisons != expected_comparisons:
        raise ValidationError(f"{evidence_path}: missing comparison coverage")

    artifacts = {
        "evidence": _artifact(evidence_path, display="evidence/evidence.json"),
        "items": _artifact(items_path, display="evidence/items.jsonl"),
        "item_lock": _artifact(item_lock_path, display="frozen/item-lock.json"),
        "source_artifacts": sorted(verified_source_artifacts.values(), key=lambda item: item["path"]),
    }
    return evidence, artifacts


def _parse_time(value: Any, where: str) -> datetime:
    if not isinstance(value, str):
        raise ValidationError(f"{where}: expected an RFC3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(f"{where}: invalid timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{where}: timestamp must include a timezone")
    return parsed


def _validate_metadata(metadata: Mapping[str, Any], *, repo_root: Path, kvt_root: Path,
                       external_inventory: Path | None = None) -> dict[str, Any]:
    _required(metadata, ("campaign", "status", "started_utc", "completed_utc", "public_base", "commits", "hardware", "pipeline", "maps", "task_pins"), "campaign metadata")
    if metadata["status"] != "completed":
        raise ValidationError("campaign metadata: status must be completed")
    started = _parse_time(metadata["started_utc"], "campaign metadata.started_utc")
    completed = _parse_time(metadata["completed_utc"], "campaign metadata.completed_utc")
    if completed < started:
        raise ValidationError("campaign metadata: completed_utc precedes started_utc")
    public = urlsplit(str(metadata["public_base"]))
    if public.scheme != "https" or not public.netloc or public.username or public.password or public.query or public.fragment:
        raise ValidationError("campaign metadata.public_base must be a credential-free HTTPS prefix")

    commits = metadata["commits"]
    if not isinstance(commits, Mapping):
        raise ValidationError("campaign metadata.commits must be an object")
    _required(commits, ("campaign", "base", "ultra"), "campaign metadata.commits")

    hardware = metadata["hardware"]
    if not isinstance(hardware, Mapping):
        raise ValidationError("campaign metadata.hardware must be an object")
    _required(hardware, ("provider", "pod_id", "gpus", "gpu_model", "gpu_memory_gib"), "campaign metadata.hardware")
    if isinstance(hardware["gpus"], bool) or not isinstance(hardware["gpus"], int) or hardware["gpus"] < 1:
        raise ValidationError("campaign metadata.hardware.gpus must be positive")

    pipeline = metadata["pipeline"]
    if not isinstance(pipeline, Mapping):
        raise ValidationError("campaign metadata.pipeline must be an object")
    verified_pipeline = _verify_declared_artifact(repo_root, pipeline, "campaign metadata.pipeline")
    verified_pipeline["name"] = pipeline.get("name") or Path(str(pipeline["path"])).stem

    maps = metadata["maps"]
    if not isinstance(maps, Mapping) or set(maps) != set(MAP_ARMS):
        raise ValidationError(f"campaign metadata.maps must be exactly {', '.join(MAP_ARMS)}")
    external_files: dict[str, dict[str, Any]] = {}
    external_inventory_sha256 = ""
    if external_inventory is not None:
        _source, external_files, external_inventory_sha256 = load_external_inventory(external_inventory)
    verified_maps: dict[str, Any] = {}
    external_paths: set[str] = set()
    map_ids: set[str] = set()
    for arm in MAP_ARMS:
        entry = maps[arm]
        if not isinstance(entry, Mapping):
            raise ValidationError(f"campaign metadata.maps.{arm}: expected an object")
        _required(entry, ("map_id", "artifact", "record"), f"campaign metadata.maps.{arm}")
        artifact = entry["artifact"]
        record = entry["record"]
        if not isinstance(artifact, Mapping) or not isinstance(record, Mapping):
            raise ValidationError(f"campaign metadata.maps.{arm}: artifact and record must be objects")
        map_id = entry["map_id"]
        if not isinstance(map_id, str) or not map_id or map_id in map_ids:
            raise ValidationError(f"campaign metadata.maps.{arm}: map_id must be a unique non-empty string")
        map_ids.add(map_id)
        is_external = artifact.get("external") is not None
        if is_external and external_inventory is None:
            raise ValidationError(f"campaign metadata.maps.{arm}.artifact: external inventory is required")
        if not is_external and external_inventory is not None:
            raise ValidationError(f"campaign metadata.maps.{arm}.artifact: all three map artifacts must be external")
        verified_artifact = (
            _verify_external_artifact(artifact, external_files, external_inventory_sha256,
                                      f"campaign metadata.maps.{arm}.artifact")
            if is_external else
            _verify_declared_artifact(kvt_root, artifact, f"campaign metadata.maps.{arm}.artifact")
        )
        if is_external:
            external_paths.add(str(artifact["path"]))
        verified_maps[arm] = {
            "map_id": map_id,
            "artifact": verified_artifact,
            "record": _verify_declared_artifact(kvt_root, record, f"campaign metadata.maps.{arm}.record"),
        }
    if external_inventory is not None and (len(external_paths) != 3 or set(external_files) != external_paths):
        raise ValidationError("external inventory must contain exactly the three declared map artifacts")

    task_pins = metadata["task_pins"]
    if not isinstance(task_pins, Mapping) or not task_pins:
        raise ValidationError("campaign metadata.task_pins must be a non-empty object")
    verified_pins = {}
    for name, entry in sorted(task_pins.items()):
        if not isinstance(entry, Mapping):
            raise ValidationError(f"campaign metadata.task_pins.{name}: expected an object")
        verified_pins[name] = _verify_declared_artifact(kvt_root, entry, f"campaign metadata.task_pins.{name}")

    return {
        **metadata,
        "pipeline": verified_pipeline,
        "maps": verified_maps,
        "task_pins": verified_pins,
    }


def _per_eval(evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for comparison in evidence["comparisons"]:
        grouped[str(comparison["eval_id"])].append(comparison)
    output = []
    for eval_id in sorted(grouped):
        comparisons = sorted(grouped[eval_id], key=lambda row: MAP_ARMS.index(str(row["map_arm"])))
        first = comparisons[0]
        arms: dict[str, Any] = {
            NATIVE_ARM: {"n": first["native_scored_n"], "mean": first["native_mean"]},
        }
        for comparison in comparisons:
            arms[str(comparison["map_arm"])] = {
                "n": comparison["mapped_scored_n"],
                "mean": comparison["mapped_mean"],
                "native_retention": comparison.get("native_retention"),
                "paired_vs_native": comparison["paired"],
                "length_buckets": comparison.get("length_buckets", []),
            }
        output.append({"eval_id": eval_id, "locked_n": first["locked_n"], "arms": arms})
    return output


def build_spec(*, evidence_dir: Path, metadata_path: Path, manifest_path: Path, item_lock_path: Path,
               repo_root: Path, kvt_root: Path, external_inventory: Path | None = None) -> dict[str, Any]:
    metadata = _validate_metadata(_load_object(metadata_path), repo_root=repo_root, kvt_root=kvt_root,
                                  external_inventory=external_inventory)
    manifest = _load_object(manifest_path)
    evidence, artifacts = _validate_evidence(evidence_dir, item_lock_path, kvt_root)
    if manifest.get("campaign_base_commit") != metadata["commits"]["base"]:
        raise ValidationError("manifest campaign_base_commit differs from campaign metadata")
    if manifest.get("ultra_commit") != metadata["commits"]["ultra"]:
        raise ValidationError("manifest ultra_commit differs from campaign metadata")
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign": metadata["campaign"],
        "status": metadata["status"],
        "run": {
            "started_utc": metadata["started_utc"],
            "completed_utc": metadata["completed_utc"],
            "hardware": metadata["hardware"],
        },
        "code": metadata["commits"],
        "pipeline": metadata["pipeline"],
        "pair": manifest.get("pair"),
        "maps": metadata["maps"],
        "task_pins": metadata["task_pins"],
        "frozen_contract": {
            "manifest": manifest,
            "manifest_artifact": _artifact(manifest_path, display="frozen/manifest.json"),
            "item_lock": artifacts["item_lock"],
            "arms": evidence["arms"],
            "eval_views": evidence.get("eval_views", {}),
        },
        "results": {
            "per_eval": _per_eval(evidence),
            "sources": evidence["sources"],
            "evidence_artifact": artifacts["evidence"],
            "items_artifact": artifacts["items"],
            "source_artifacts": artifacts["source_artifacts"],
        },
        "publication": {"public_base": metadata["public_base"]},
    }


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return json.dumps(value, allow_nan=False)
    return json.dumps(str(value), ensure_ascii=False)


def yaml_dump(value: Any, indent: int = 0) -> str:
    """Serialize JSON-compatible data to a deterministic conservative YAML subset."""
    prefix = " " * indent
    if isinstance(value, Mapping):
        if not value:
            return prefix + "{}\n"
        output = ""
        for key, item in value.items():
            rendered_key = str(key) if str(key).replace("_", "a").isalnum() else json.dumps(str(key))
            if isinstance(item, (Mapping, list)):
                output += f"{prefix}{rendered_key}:\n{yaml_dump(item, indent + 2)}"
            else:
                output += f"{prefix}{rendered_key}: {_yaml_scalar(item)}\n"
        return output
    if isinstance(value, list):
        if not value:
            return prefix + "[]\n"
        output = ""
        for item in value:
            if isinstance(item, Mapping):
                entries = list(item.items())
                if not entries:
                    output += prefix + "- {}\n"
                    continue
                first_key, first_value = entries[0]
                rendered_key = str(first_key) if str(first_key).replace("_", "a").isalnum() else json.dumps(str(first_key))
                if isinstance(first_value, (Mapping, list)):
                    output += f"{prefix}- {rendered_key}:\n{yaml_dump(first_value, indent + 4)}"
                else:
                    output += f"{prefix}- {rendered_key}: {_yaml_scalar(first_value)}\n"
                for key, child in entries[1:]:
                    rendered_key = str(key) if str(key).replace("_", "a").isalnum() else json.dumps(str(key))
                    if isinstance(child, (Mapping, list)):
                        output += f"{' ' * (indent + 2)}{rendered_key}:\n{yaml_dump(child, indent + 4)}"
                    else:
                        output += f"{' ' * (indent + 2)}{rendered_key}: {_yaml_scalar(child)}\n"
            elif isinstance(item, list):
                output += prefix + "-\n" + yaml_dump(item, indent + 2)
            else:
                output += f"{prefix}- {_yaml_scalar(item)}\n"
        return output
    return prefix + _yaml_scalar(value) + "\n"


def write_spec(spec: Mapping[str, Any], output: Path) -> str:
    payload = yaml_dump(spec).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    output.with_name(output.name + ".sha256").write_text(f"{digest}  {output.name}\n")
    return digest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    campaign_dir = Path(__file__).resolve().parent
    frozen_dir = campaign_dir.parent / "frozen_scoring_parity_20261122"
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=frozen_dir / "manifest.json")
    parser.add_argument("--item-lock", type=Path, default=frozen_dir / "item-lock.json")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--kvt-root", type=Path, required=True)
    parser.add_argument("--external-inventory", type=Path)
    parser.add_argument("--output", type=Path, default=campaign_dir / "benchmark_spec.yaml")
    args = parser.parse_args(argv)
    try:
        spec = build_spec(evidence_dir=args.evidence_dir, metadata_path=args.metadata, manifest_path=args.manifest,
                          item_lock_path=args.item_lock, repo_root=args.repo_root, kvt_root=args.kvt_root,
                          external_inventory=args.external_inventory)
        write_spec(spec, args.output)
    except ValidationError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
