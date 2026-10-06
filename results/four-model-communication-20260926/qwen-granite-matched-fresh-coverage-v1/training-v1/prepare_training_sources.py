"""Freeze the TRAIN-only view of an accepted matched-fresh-coverage capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "qwen-granite-matched-fresh-coverage-training-source-manifest/v1"
DATA_SCHEMA = "qwen-granite-matched-fresh-coverage-cases/v1"
SOURCE_SCHEMA = "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1"
ACCEPTANCE_SCHEMA = (
    "qwen-granite-matched-fresh-coverage-source-capture-independent-acceptance/v1"
)
ACCEPTANCE_VERDICT = "ACCEPT_VALID_MATCHED_FRESH_SOURCE_CAPTURE_PHASE"
PHYSICAL_SCHEMA = (
    "qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1"
)
PHYSICAL_VERDICT = "PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
DATA_SHA256 = "9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class TrainingSourceError(RuntimeError):
    pass


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if path.suffix != ".json":
        raise TrainingSourceError("metadata JSON only")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise TrainingSourceError("regular metadata required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(row: os.stat_result) -> tuple[int, int, int, int]:
            return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise TrainingSourceError("metadata changed during read")
    finally:
        os.close(descriptor)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TrainingSourceError("metadata object required")
    return value, {
        "path": str(path.absolute()),
        "bytes": len(raw),
        "sha256": sha256_bytes(raw),
    }


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and left.get("sha256") == right.get("sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise TrainingSourceError(f"{label} flags changed")


def _file_binding(value: Any, label: str) -> Mapping[str, Any]:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value.get("path"), str)
        or type(value.get("bytes")) is not int
        or value["bytes"] <= 0
        or not isinstance(value.get("sha256"), str)
        or len(value["sha256"]) != 64
    ):
        raise TrainingSourceError(f"{label} binding changed")
    return value


def prepare(
    data_path: Path,
    source_manifest_path: Path,
    acceptance_path: Path,
    physical_path: Path,
) -> dict[str, Any]:
    data, data_binding = read_json(data_path)
    source, source_binding = read_json(source_manifest_path)
    acceptance, acceptance_binding = read_json(acceptance_path)
    physical, physical_binding = read_json(physical_path)
    if data_binding["sha256"] != DATA_SHA256 or data.get("schema") != DATA_SCHEMA:
        raise TrainingSourceError("frozen matched-fresh-coverage data changed")
    training = data.get("training_cases")
    validation = data.get("validation_cases")
    order = data.get("training_order")
    if (
        not isinstance(training, list)
        or len(training) != 960
        or not isinstance(validation, list)
        or len(validation) != 64
        or not isinstance(order, list)
        or len(order) != 960
        or canonical(order) != data.get("training_order_sha256")
    ):
        raise TrainingSourceError("frozen TRAIN/DEV inventory changed")
    training_ids = [str(row.get("case_id")) for row in order]
    dev_ids = [str(row.get("id")) for row in validation]
    all_ids = dev_ids + training_ids
    indexed = {str(row.get("id")): row for row in [*training, *validation]}
    if (
        len(set(training_ids)) != 960
        or len(set(dev_ids)) != 64
        or set(training_ids).intersection(dev_ids)
        or len(indexed) != 1024
        or set(all_ids) != set(indexed)
        or data.get("operative_training_ids") != training_ids
        or data.get("validation_ids") != dev_ids
    ):
        raise TrainingSourceError("TRAIN/DEV identity separation changed")
    records = source.get("records")
    if (
        source.get("schema") != SOURCE_SCHEMA
        or source.get("total_cases") != 1024
        or source.get("training_cases") != 960
        or source.get("dev_cases") != 64
        or source.get("reused_cases") != 0
        or source.get("new_cases") != 1024
        or source.get("case_ids_sha256") != canonical(all_ids)
        or source.get("source_only") is not True
        or source.get("dev_continuation_or_target_forward_performed") is not False
        or source.get("recipient_forward_performed") is not False
        or not isinstance(records, list)
        or [row.get("case_id") for row in records] != all_ids
    ):
        raise TrainingSourceError("accepted source manifest changed")
    false_flags(source, "source manifest")
    for index, row in enumerate(records):
        file_record = _file_binding(row.get("file"), "source tensor")
        if (
            row.get("order_index") != index
            or row.get("provenance") != "matched_fresh_new_source_capture"
            or row.get("study_split") != indexed[all_ids[index]].get("study_split")
            or row.get("article_sha256")
            != indexed[all_ids[index]].get("article_sha256")
            or row.get("content_hash_computed_once_at_finalization") is not True
            or not str(file_record["path"]).endswith(f"/source/new/{index:04d}.pt")
        ):
            raise TrainingSourceError("source record provenance changed")
        false_flags(row, "source record")
    if (
        physical.get("schema") != PHYSICAL_SCHEMA
        or physical.get("verdict") != PHYSICAL_VERDICT
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("new_tensor_files_rehashed") != 1024
        or physical.get("historical_tensor_files_statted") != 0
        or physical.get("historical_tensor_files_rehashed") != 0
        or physical.get("historical_tensor_files_transported") != 0
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("contains_tensors") is not False
    ):
        raise TrainingSourceError("capture physical closure changed")
    false_flags(physical, "physical closure")
    physical_files = physical.get("new_tensor_bindings")
    if not isinstance(physical_files, list) or len(physical_files) != 1024:
        raise TrainingSourceError("physical source inventory changed")
    for row, observed in zip(records, physical_files):
        if dict(_file_binding(observed, "physical source tensor")) != dict(row["file"]):
            raise TrainingSourceError("physical source binding changed")
    if (
        set(acceptance)
        != {
            "schema",
            "verdict",
            "approved",
            "config_sha256",
            "data",
            "source_manifest",
            "physical_closure",
            "result",
            *FLAGS,
        }
        or acceptance.get("schema") != ACCEPTANCE_SCHEMA
        or acceptance.get("verdict") != ACCEPTANCE_VERDICT
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != physical.get("config", {}).get("sha256")
        or not same_content(acceptance.get("data"), data_binding)
        or not same_content(acceptance.get("source_manifest"), source_binding)
        or not same_content(acceptance.get("physical_closure"), physical_binding)
        or not same_content(acceptance.get("result"), physical.get("result", {}))
    ):
        raise TrainingSourceError("independent capture acceptance changed")
    false_flags(acceptance, "capture acceptance")
    by_id = {row["case_id"]: row for row in records}
    train_records = [by_id[case_id] for case_id in training_ids]
    dev_records = [by_id[case_id] for case_id in dev_ids]
    dev_paths = [
        str(_file_binding(row["file"], "DEV source tensor")["path"])
        for row in dev_records
    ]
    train_paths = {row["file"]["path"] for row in train_records}
    if (
        len(train_paths) != 960
        or len(set(dev_paths)) != 64
        or train_paths & set(dev_paths)
    ):
        raise TrainingSourceError("DEV source path entered TRAIN view")
    result = {
        "schema": SCHEMA,
        "source_manifest": source_binding,
        "records": train_records,
        "case_ids": training_ids,
        "cases": 960,
        "dev_case_ids_excluded": dev_ids,
        "dev_paths_excluded": dev_paths,
        "source_only": True,
        **FLAGS,
    }
    if set(result) != {
        "schema",
        "source_manifest",
        "records",
        "case_ids",
        "cases",
        "dev_case_ids_excluded",
        "dev_paths_excluded",
        "source_only",
        *FLAGS,
    }:
        raise AssertionError("training source result fields changed")
    return result


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()
            )
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--capture-acceptance", type=Path, required=True)
    parser.add_argument("--physical-closure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_new(
        args.output,
        prepare(
            args.data,
            args.source_manifest,
            args.capture_acceptance,
            args.physical_closure,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
