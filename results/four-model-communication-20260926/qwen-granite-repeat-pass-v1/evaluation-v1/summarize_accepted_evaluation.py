"""Apply the frozen repeat-pass comparator to independently accepted evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
COMPARATOR_SHA256 = "b3c1cd26e2627176034657a7dd9d6c186c749a83b782693031bd91ce8396c5d9"
LABELS = ("accepted_endpoint_01536", "repeat_pass_endpoint_02496")
SCOPES = ("dev", "train")
FLAGS = {
    key: False
    for key in (
        "quality_certified", "qualification_allowed", "route_qualified",
        "promotion_allowed", "winner_selected",
    )
}


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError(f"missing regular evidence: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"missing regular evidence: {path}")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        after = os.fstat(descriptor)
    except OSError as error:
        raise ValueError(f"missing regular evidence: {path}") from error
    finally:
        os.close(descriptor)
    try:
        current = path.lstat()
    except OSError as error:
        raise ValueError(f"evidence changed while reading: {path}") from error
    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
    raw = b"".join(chunks)
    if identity(before) != identity(after) or identity(after) != identity(current) or len(raw) != after.st_size:
        raise ValueError(f"evidence changed while reading: {path}")
    return raw, {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def same(left: Any, right: Any) -> bool:
    return isinstance(left, Mapping) and isinstance(right, Mapping) and left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get("sha256")


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(f"{label} qualification flags changed")


def summarize(root: Path = ROOT) -> dict[str, Any]:
    output = root / "comparison-v1.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def document(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        raw, binding = snapshot(path)
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"expected metadata object: {path}")
        return value, binding

    retrieved = root / "retrieved-evaluation-v1"
    config, config_binding = document(root / "protocol-gh200-v1.json")
    acceptance, acceptance_binding = document(root / "evaluation-independent-acceptance-v1.json")
    physical, physical_binding = document(root / "evaluation-physical-closure-v1.json")
    result, result_binding = document(retrieved / "run-v1/result.json")
    dev_data, dev_binding = document(root / "upload-v1/fresh_dev_cases.json")
    train_data, train_binding = document(root / "upload-v1/train_fit_selection.json")
    _, self_binding = snapshot(Path(__file__).resolve())
    for label, value in (("config", config.get("flags", {})), ("acceptance", acceptance), ("physical", physical), ("result", result)):
        false_flags(value, label)
    if (
        config.get("schema") != "qwen-granite-repeat-pass-evaluation-config/v1"
        or acceptance.get("schema") != "qwen-granite-repeat-pass-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_REPEAT_PASS_EVALUATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config_binding["sha256"]
        or not same(acceptance.get("result"), result_binding)
        or not same(acceptance.get("physical_closure"), physical_binding)
    ):
        raise ValueError("repeat-pass evaluation is not independently accepted")
    if (
        physical.get("schema") != "qwen-granite-repeat-pass-evaluation-physical-closure/v1"
        or physical.get("verdict") != "PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE"
        or not same(physical.get("config"), config_binding)
        or not same(physical.get("result"), result_binding)
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("source_files_statted") != 128
        or len(physical.get("source_stat_identities", [])) != 128
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("historical_native_files_statted") != 64
        or len(physical.get("historical_native_stat_identities", [])) != 64
        or physical.get("historical_native_files_rehashed") != 0
        or physical.get("checkpoint_files_statted") != 3
        or len(physical.get("checkpoint_stat_identities", [])) != 3
        or physical.get("historical_checkpoint_files_rehashed") != 0
        or physical.get("new_native_reference_files_rehashed") != 64
        or len(physical.get("native_reference_bindings", [])) != 64
        or len(physical.get("native_reference_stat_identities", [])) != 64
        or physical.get("contains_tensors") is not False
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("repeat-pass physical closure changed")
    files = physical.get("files")
    required = {
        "run-v1/result.json",
        *{
            f"run-v1/evaluation/{scope}-{label}-measurements.jsonl"
            for scope in SCOPES for label in LABELS
        },
    }
    if not isinstance(files, Mapping) or not required <= set(files):
        raise ValueError("metadata inventory omits required evidence")
    for name, expected in files.items():
        path = retrieved / name
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or Path(name).suffix not in {".json", ".jsonl", ".log"}:
            raise ValueError("metadata inventory contains unsafe or nonmetadata path")
        if any(parent.is_symlink() for parent in (path, *path.parents)):
            raise ValueError("metadata inventory contains symlink")
        _, observed = snapshot(path)
        if not same(expected, observed):
            raise ValueError(f"retrieved metadata changed: {name}")
    if (
        result.get("schema") != "qwen-granite-repeat-pass-evaluation-result/v1"
        or result.get("config_sha256") != config_binding["sha256"]
        or result.get("evaluation_rows") != 256
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not True
        or result.get("train_evaluation_performed") is not True
        or result.get("strict_zero") is not True
        or set(result.get("rows_by_scope", {})) != set(SCOPES)
        or set(result.get("frozen_cases", {})) != set(SCOPES)
    ):
        raise ValueError("accepted evaluation result changed")
    dev_cases, train_cases = dev_data.get("cases"), train_data.get("cases")
    if (
        dev_data.get("schema") != "qwen-granite-repeat-pass-fresh-dev-preparation/v1"
        or train_data.get("schema") != "qwen-granite-1536-train-fit-selection/v1"
        or not same(config.get("fresh_dev_cases"), dev_binding)
        or not same(config.get("train_fit_selection"), train_binding)
        or not isinstance(dev_cases, list) or len(dev_cases) != 64
        or not isinstance(train_cases, list) or len(train_cases) != 64
        or dev_data.get("case_ids") != [case.get("id") for case in dev_cases]
        or train_data.get("selected_ids") != [case.get("id") for case in train_cases]
        or result["frozen_cases"] != {"dev": dev_cases, "train": train_cases}
    ):
        raise ValueError("frozen DEV/TRAIN cohorts changed")
    rows_by_scope: dict[str, dict[str, list[dict[str, Any]]]] = {scope: {} for scope in SCOPES}
    measurement_bindings: dict[str, dict[str, Any]] = {scope: {} for scope in SCOPES}
    for scope, cases in (("dev", dev_cases), ("train", train_cases)):
        for label in LABELS:
            path = retrieved / f"run-v1/evaluation/{scope}-{label}-measurements.jsonl"
            raw, measurement_bindings[scope][label] = snapshot(path)
            rows = [json.loads(line) for line in raw.splitlines() if line]
            evidence = result["rows_by_scope"][scope][label]
            if (
                evidence.get("scope") != scope or evidence.get("label") != label
                or evidence.get("rows") != 64 or evidence.get("case_ids") != [case.get("id") for case in cases]
                or evidence.get("adapter_frozen") is not True
                or not same(evidence.get("measurements"), measurement_bindings[scope][label])
                or len(rows) != 64 or any(not isinstance(row, dict) for row in rows)
                or [row.get("case_id") for row in rows] != [case.get("id") for case in cases]
            ):
                raise ValueError(f"{scope} {label} measurement binding changed")
            for row in rows:
                false_flags(row, f"{scope} {label} row")
            rows_by_scope[scope][label] = rows
    comparator_path = root / "compare_repeat_pass.py"
    raw, comparator_binding = snapshot(comparator_path)
    if comparator_binding["sha256"] != COMPARATOR_SHA256 or not same(config.get("comparator"), comparator_binding):
        raise ValueError("frozen repeat-pass comparator changed")
    module = types.ModuleType("accepted_repeat_pass_comparator")
    module.__file__ = str(comparator_path)
    exec(compile(raw, str(comparator_path), "exec"), module.__dict__)
    summary = module.summarize(rows_by_scope, {"dev": dev_cases, "train": train_cases})
    false_flags(summary, "summary")
    payload = {
        **summary,
        "inputs": {
            "acceptance": acceptance_binding, "config": config_binding,
            "result": result_binding, "physical_closure": physical_binding,
            "fresh_dev_cases": dev_binding, "train_fit_selection": train_binding,
            "comparator": comparator_binding, "postprocessor": self_binding,
            "measurements": measurement_bindings,
        },
    }
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True))
