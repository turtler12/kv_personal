"""Summarize only independently accepted matched-fresh evaluation evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
COMPARATOR_SHA256 = "7f865dc6cd0c7e0513f524c2798c5349d768c95a4dc243660dc5dedaead85b15"
LABELS = ("repeat_pass_endpoint_02496", "fresh_coverage_endpoint_02496")
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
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
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        current = path.lstat()
    except OSError as error:
        raise ValueError(f"evidence changed while reading: {path}") from error

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise ValueError(f"evidence changed while reading: {path}")
    return raw, {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " qualification flags changed")


def expected_files() -> set[str]:
    names = {
        "dispatch.json",
        "monitor-launch.json",
        "monitor.log",
        "launch.json",
        "run.log",
        "exit.json",
        "run-v1/RUN.json",
        "run-v1/admission.json",
        "run-v1/runtime-controls.json",
        "run-v1/resources.jsonl",
        "run-v1/model-before.json",
        "run-v1/model-after.json",
        "run-v1/cleanup.json",
        "run-v1/result.json",
        "run-v1/WORK-COMPLETE.json",
        "run-v1/checkpoint-identities.json",
        "run-v1/tensor-inventory.json",
        "run-v1/native/references.json",
        "run-v1/native/NATIVE-REFERENCES-FROZEN.json",
        "run-v1/evaluation/seeded-untrained-before.json",
        "run-v1/evaluation/seeded-untrained-after.json",
    }
    names.update(
        f"run-v1/evaluation/{label}-{name}.{suffix}"
        for label in LABELS
        for name, suffix in (
            ("adapter-before", "json"),
            ("adapter-after", "json"),
            ("measurements", "jsonl"),
        )
    )
    return names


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
    acceptance, acceptance_binding = document(
        root / "evaluation-independent-acceptance-v1.json"
    )
    physical, physical_binding = document(root / "evaluation-physical-closure-v1.json")
    result, result_binding = document(retrieved / "run-v1/result.json")
    data, data_binding = document(root / "upload-v1/data.json")
    _, self_binding = snapshot(Path(__file__).resolve())
    for label, value in (
        ("config", config.get("flags", {})),
        ("acceptance", acceptance),
        ("physical", physical),
        ("result", result),
        ("data", data),
    ):
        if not isinstance(value, Mapping):
            raise ValueError(label + " evidence changed")
        false_flags(value, label)
    acceptance_keys = {
        "schema",
        "verdict",
        "approved",
        "config_sha256",
        "result",
        "physical_closure",
        *FLAGS,
    }
    if (
        config.get("schema")
        != "qwen-granite-matched-fresh-coverage-evaluation-config/v1"
        or set(acceptance) != acceptance_keys
        or acceptance.get("schema")
        != "qwen-granite-matched-fresh-coverage-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_MATCHED_FRESH_COVERAGE_EVALUATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config_binding["sha256"]
        or not same(acceptance.get("result"), result_binding)
        or not same(acceptance.get("physical_closure"), physical_binding)
    ):
        raise ValueError("matched-fresh evaluation is not independently accepted")
    files = physical.get("files")
    physical_keys = {
        "schema",
        "verdict",
        "unix",
        "config",
        "result",
        "work",
        "exit",
        "installed",
        "prehash_metadata_validated",
        "source_files_statted",
        "source_stat_identities",
        "historical_source_files_rehashed",
        "checkpoint_files_statted",
        "checkpoint_stat_identities",
        "historical_checkpoint_files_rehashed",
        "new_native_reference_files_rehashed",
        "new_native_reference_bytes_rehashed",
        "native_reference_bindings",
        "native_reference_stat_identities",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline_preserved",
        "strict_zero_cleanup",
        "contains_tensors",
        "files",
        *FLAGS,
    }
    native_bindings = physical.get("native_reference_bindings")
    task_pids = physical.get("task_pids_absent")
    if (
        set(physical) != physical_keys
        or physical.get("schema")
        != "qwen-granite-matched-fresh-coverage-evaluation-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_MATCHED_FRESH_COVERAGE_EVALUATION_PHYSICAL_CLOSURE"
        or not same(physical.get("config"), config_binding)
        or not same(physical.get("result"), result_binding)
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("source_files_statted") != 64
        or len(physical.get("source_stat_identities", [])) != 64
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("checkpoint_files_statted") != 3
        or len(physical.get("checkpoint_stat_identities", [])) != 3
        or physical.get("historical_checkpoint_files_rehashed") != 0
        or physical.get("new_native_reference_files_rehashed") != 64
        or not isinstance(native_bindings, list)
        or len(native_bindings) != 64
        or any(
            not isinstance(item, Mapping)
            or set(item) != {"path", "bytes", "sha256"}
            or type(item["bytes"]) is not int
            or item["bytes"] <= 0
            for item in native_bindings
        )
        or physical.get("new_native_reference_bytes_rehashed")
        != sum(item["bytes"] for item in native_bindings)
        or len(physical.get("native_reference_stat_identities", [])) != 64
        or not isinstance(task_pids, list)
        or len(task_pids) != 2
        or any(type(pid) is not int or pid <= 0 for pid in task_pids)
        or len(set(task_pids)) != 2
        or physical.get("contains_tensors") is not False
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or not isinstance(files, Mapping)
        or set(files) != expected_files()
    ):
        raise ValueError("matched-fresh physical closure changed")
    for name, expected in files.items():
        relative = Path(name)
        if (
            not isinstance(name, str)
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix not in {".json", ".jsonl", ".log"}
        ):
            raise ValueError("metadata inventory contains unsafe path")
        _, observed = snapshot(retrieved / relative)
        if not same(expected, observed):
            raise ValueError("retrieved metadata changed: " + name)
    result_keys = {
        "schema",
        "config_sha256",
        "native_references",
        "native_references_frozen",
        "tensor_inventory",
        "checkpoint_identities",
        "seeded_untrained_before",
        "seeded_untrained_after",
        "seeded_untrained_frozen",
        "candidate_order",
        "native_references_frozen_before_candidates",
        "evaluations",
        "resources",
        "model_before",
        "model_after",
        "cleanup",
        "strict_zero",
        "evaluation_rows",
        "training_performed",
        "dev_evaluation_performed",
        *FLAGS,
    }
    if (
        set(result) != result_keys
        or result.get("schema")
        != "qwen-granite-matched-fresh-coverage-evaluation-result/v1"
        or result.get("config_sha256") != config_binding["sha256"]
        or result.get("candidate_order") != list(LABELS)
        or result.get("evaluation_rows") != 128
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not True
        or result.get("native_references_frozen_before_candidates") is not True
        or result.get("seeded_untrained_frozen") is not True
        or result.get("strict_zero") is not True
    ):
        raise ValueError("accepted evaluation result changed")
    dev_cases, training_cases = data.get("validation_cases"), data.get("training_cases")
    if (
        data.get("schema") != "qwen-granite-matched-fresh-coverage-cases/v1"
        or not same(config.get("data"), data_binding)
        or not isinstance(dev_cases, list)
        or len(dev_cases) != 64
        or data.get("validation_ids") != [case.get("id") for case in dev_cases]
        or not isinstance(training_cases, list)
        or len(training_cases) != 960
        or data.get("training_ids") != [case.get("id") for case in training_cases]
    ):
        raise ValueError("frozen evaluation cohort changed")
    evaluations = result.get("evaluations")
    if not isinstance(evaluations, Mapping) or set(evaluations) != set(LABELS):
        raise ValueError("candidate result inventory changed")
    rows: dict[str, list[dict[str, Any]]] = {}
    measurement_bindings: dict[str, Any] = {}
    for label in LABELS:
        path = retrieved / f"run-v1/evaluation/{label}-measurements.jsonl"
        raw, binding = snapshot(path)
        measurement_bindings[label] = binding
        measured = [json.loads(line) for line in raw.splitlines() if line]
        evidence = evaluations[label]
        expected_evaluation_keys = {
            "label",
            "rows",
            "measurements",
            "adapter_before",
            "adapter_after",
            "adapter_frozen",
            "evaluation_seconds",
            "case_ids",
            *FLAGS,
        }
        before_name = f"run-v1/evaluation/{label}-adapter-before.json"
        after_name = f"run-v1/evaluation/{label}-adapter-after.json"
        if (
            not isinstance(evidence, Mapping)
            or set(evidence) != expected_evaluation_keys
            or evidence.get("label") != label
            or evidence.get("rows") != 64
            or evidence.get("case_ids") != [case.get("id") for case in dev_cases]
            or evidence.get("adapter_frozen") is not True
            or not same(evidence.get("measurements"), binding)
            or not same(evidence.get("adapter_before"), files[before_name])
            or not same(evidence.get("adapter_after"), files[after_name])
            or snapshot(retrieved / before_name)[0]
            != snapshot(retrieved / after_name)[0]
            or isinstance(evidence.get("evaluation_seconds"), bool)
            or not isinstance(evidence.get("evaluation_seconds"), (int, float))
            or evidence.get("evaluation_seconds", 0) <= 0
            or len(measured) != 64
            or any(not isinstance(row, dict) for row in measured)
            or [row.get("case_id") for row in measured]
            != [case.get("id") for case in dev_cases]
        ):
            raise ValueError(label + " measurement binding changed")
        false_flags(evidence, label + " result")
        for row in measured:
            false_flags(row, label + " row")
        rows[label] = measured
    comparator_path = root / "compare_matched_fresh.py"
    raw, comparator_binding = snapshot(comparator_path)
    if comparator_binding["sha256"] != COMPARATOR_SHA256 or not same(
        config.get("comparator"), comparator_binding
    ):
        raise ValueError("frozen matched-fresh comparator changed")
    module = types.ModuleType("accepted_matched_fresh_comparator")
    module.__file__ = str(comparator_path)
    exec(compile(raw, str(comparator_path), "exec"), module.__dict__)
    summary = module.summarize(rows, dev_cases, training_cases)
    false_flags(summary, "summary")
    payload = {
        **summary,
        "inputs": {
            "acceptance": acceptance_binding,
            "config": config_binding,
            "result": result_binding,
            "physical_closure": physical_binding,
            "data": data_binding,
            "comparator": comparator_binding,
            "postprocessor": self_binding,
            "measurements": measurement_bindings,
        },
    }
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return payload


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True))
