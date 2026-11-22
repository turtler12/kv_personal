#!/usr/bin/env python3
"""Build a deterministic benchmark specification from completed run artifacts.

Each immediate child of ``--runs-root`` is a run directory. A run is consumed only
when it contains ``metadata.json`` whose ``status`` is ``completed``. Completed
runs must declare one or more relative ``result_files`` containing JSONL result
objects. Incomplete runs are inventoried, but contribute no guessed results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
METADATA_REQUIRED = ("run_id", "benchmark", "arm", "model", "status", "result_files")
RESULT_REQUIRED = (
    "item_id",
    "eval_id",
    "arm",
    "model",
    "prompt_digest",
    "completion",
    "stop_reason",
    "seed",
    "score",
    "scorer",
    "result_key",
)
PENDING_TEXT = {"", "pending", "unknown", "tbd", "todo", "n/a", "null", "none"}


class ValidationError(ValueError):
    """Raised when completed artifacts cannot support a benchmark claim."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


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


def _load_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"{path}: expected a JSON object")
    return value


def _load_results(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"{path}: cannot read results: {exc}") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValidationError(f"{path}:{line_number}: expected a JSON object")
        _required(row, RESULT_REQUIRED, f"{path}:{line_number}")
        score = row["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            raise ValidationError(f"{path}:{line_number}: score must be a finite number")
        rows.append(row)
    if not rows:
        raise ValidationError(f"{path}: completed result file has no result rows")
    return rows


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    return {"path": _relative(path, root), "bytes": path.stat().st_size, "sha256": sha256(path)}


def inventory_runs(runs_root: Path) -> list[dict[str, Any]]:
    """Inventory run directories without interpreting absent artifacts as results."""
    if not runs_root.is_dir():
        raise ValidationError(f"runs root does not exist or is not a directory: {runs_root}")
    inventory: list[dict[str, Any]] = []
    for run_dir in sorted((path for path in runs_root.iterdir() if path.is_dir()), key=lambda p: p.name):
        files = sorted((path for path in run_dir.rglob("*") if path.is_file()), key=lambda p: p.relative_to(runs_root).as_posix())
        metadata_path = run_dir / "metadata.json"
        entry: dict[str, Any] = {
            "directory": _relative(run_dir, runs_root),
            "artifacts": [_artifact(path, runs_root) for path in files],
        }
        if metadata_path.is_file():
            metadata = _load_object(metadata_path)
            entry["status"] = metadata.get("status")
            if metadata.get("run_id") is not None:
                entry["run_id"] = metadata["run_id"]
        else:
            entry["status"] = "unreported"
        inventory.append(entry)
    return inventory


def _validated_run(run_dir: Path, runs_root: Path) -> dict[str, Any] | None:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = _load_object(metadata_path)
    if metadata.get("status") != "completed":
        return None
    _required(metadata, METADATA_REQUIRED, str(metadata_path))
    result_files = metadata["result_files"]
    if not isinstance(result_files, list) or not result_files or not all(isinstance(item, str) and item for item in result_files):
        raise ValidationError(f"{metadata_path}: result_files must be a non-empty list of relative paths")

    artifacts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for relative_name in sorted(result_files):
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValidationError(f"{metadata_path}: result file must stay inside its run directory: {relative_name}")
        result_path = run_dir / relative_path
        if not result_path.is_file():
            raise ValidationError(f"{metadata_path}: missing declared result file: {relative_name}")
        file_rows = _load_results(result_path)
        for row in file_rows:
            if row["arm"] != metadata["arm"] or row["model"] != metadata["model"]:
                raise ValidationError(f"{result_path}: result arm/model does not match metadata")
            key = str(row["result_key"])
            if key in seen_keys:
                raise ValidationError(f"{result_path}: duplicate result_key: {key}")
            seen_keys.add(key)
        rows.extend(file_rows)
        artifacts.append(_artifact(result_path, runs_root))

    scores = [float(row["score"]) for row in rows]
    return {
        "run_id": metadata["run_id"],
        "benchmark": metadata["benchmark"],
        "arm": metadata["arm"],
        "model": metadata["model"],
        "n": len(scores),
        "mean_score": sum(scores) / len(scores),
        "result_artifacts": artifacts,
        **({"metadata": metadata["benchmark_metadata"]} if "benchmark_metadata" in metadata else {}),
    }


def build_spec(runs_root: Path, campaign: str) -> dict[str, Any]:
    if not runs_root.is_dir():
        raise ValidationError(f"runs root does not exist or is not a directory: {runs_root}")
    runs: list[dict[str, Any]] = []
    run_ids: set[str] = set()
    for run_dir in sorted((path for path in runs_root.iterdir() if path.is_dir()), key=lambda p: p.name):
        run = _validated_run(run_dir, runs_root)
        if run is None:
            continue
        run_id = str(run["run_id"])
        if run_id in run_ids:
            raise ValidationError(f"duplicate completed run_id: {run_id}")
        run_ids.add(run_id)
        runs.append(run)
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign": campaign,
        "completed_runs": runs,
        "inventory": inventory_runs(runs_root),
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
    """Serialize the JSON-compatible spec to a stable, conservative YAML subset."""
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
                items = list(item.items())
                if not items:
                    output += prefix + "- {}\n"
                    continue
                first_key, first_value = items[0]
                rendered_key = str(first_key) if str(first_key).replace("_", "a").isalnum() else json.dumps(str(first_key))
                if isinstance(first_value, (Mapping, list)):
                    output += f"{prefix}- {rendered_key}:\n{yaml_dump(first_value, indent + 4)}"
                else:
                    output += f"{prefix}- {rendered_key}: {_yaml_scalar(first_value)}\n"
                for key, child in items[1:]:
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
    checksum_path = output.with_name(output.name + ".sha256")
    checksum_path.write_text(f"{digest}  {output.name}\n")
    return digest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--campaign", default="qwen38_flagship_hillclimb_20261122")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("benchmark_spec.yaml"))
    args = parser.parse_args(argv)
    try:
        spec = build_spec(args.runs_root, args.campaign)
        write_spec(spec, args.output)
    except ValidationError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
