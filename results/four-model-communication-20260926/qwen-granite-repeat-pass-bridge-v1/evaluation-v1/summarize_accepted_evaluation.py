"""Summarize only independently accepted repeat-pass bridge evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
COMPARATOR_SHA256 = "18ed4c311780c25c13294fdf0453bb30e36977f410d9ab1f97a34028fd1b5c5d"
LABELS = (
    "current_endpoint_00576",
    "accepted_endpoint_01536",
    "repeat_pass_endpoint_02496",
)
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
RUN_FILES = {
    "run-v1/RUN.json",
    "run-v1/admission.json",
    "run-v1/runtime-controls.json",
    "run-v1/resources.jsonl",
    "run-v1/model-before.json",
    "run-v1/model-after.json",
    "run-v1/cleanup.json",
    "run-v1/checkpoint-identities.json",
    "run-v1/tensor-inventory.json",
    "run-v1/result.json",
    "run-v1/WORK-COMPLETE.json",
    "run-v1/evaluation/seeded-untrained-before.json",
    "run-v1/evaluation/seeded-untrained-after.json",
    "run-v1/evaluation/dev-current_endpoint_00576-adapter-before.json",
    "run-v1/evaluation/dev-current_endpoint_00576-adapter-after.json",
    "run-v1/evaluation/dev-current_endpoint_00576-measurements.jsonl",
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

    study = root.parent
    retrieved = root / "retrieved-evaluation-v1"
    plan_raw, plan_binding = snapshot(study / "PLAN.md")
    if not plan_raw:
        raise ValueError("bridge plan is empty")
    prospective, prospective_binding = document(study / "prospective-inputs-v1.json")
    review, review_binding = document(study / "prospective-plan-review-v1.json")
    config, config_binding = document(root / "protocol-gh200-v1.json")
    acceptance, acceptance_binding = document(
        root / "evaluation-independent-acceptance-v1.json"
    )
    physical, physical_binding = document(root / "evaluation-physical-closure-v1.json")
    result, result_binding = document(retrieved / "run-v1/result.json")
    _, self_binding = snapshot(Path(__file__).resolve())

    for label, value in (
        ("prospective inputs", prospective),
        ("plan review", review),
        ("config", config.get("flags", {})),
        ("acceptance", acceptance),
        ("physical closure", physical),
        ("result", result),
    ):
        false_flags(value, label)
    if (
        prospective.get("schema")
        != "qwen-granite-repeat-pass-bridge-prospective-inputs/v1"
        or review.get("schema")
        != "qwen-granite-repeat-pass-bridge-prospective-plan-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_REPEAT_PASS_BRIDGE_PLAN"
        or review.get("approved") is not True
        or not same(review.get("plan"), plan_binding)
        or not same(review.get("prospective_inputs"), prospective_binding)
    ):
        raise ValueError("approved bridge plan bindings changed")

    accepted = prospective.get("accepted_evidence_bindings")
    if not isinstance(accepted, Mapping) or len(accepted) != 37:
        raise ValueError("prospective accepted evidence inventory changed")
    accepted_snapshots: dict[str, dict[str, Any]] = {}
    allowed_suffixes = {".json", ".jsonl", ".md", ".py"}
    for name, expected in accepted.items():
        if not isinstance(name, str) or not isinstance(expected, Mapping):
            raise ValueError("prospective evidence binding changed")
        raw_path = expected.get("path")
        if not isinstance(raw_path, str):
            raise ValueError("prospective evidence path changed")
        relative = Path(raw_path)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix not in allowed_suffixes
        ):
            raise ValueError("prospective evidence contains unsafe or nonmetadata path")
        path = REPO / relative
        if any(
            parent.is_symlink()
            for parent in (path, *path.parents)
            if parent != REPO.parent
        ):
            raise ValueError("prospective evidence contains symlink")
        _, observed = snapshot(path)
        if not same(expected, observed):
            raise ValueError(f"prospective evidence changed: {name}")
        accepted_snapshots[name] = observed

    if (
        config.get("schema") != "qwen-granite-repeat-pass-bridge-evaluation-config/v1"
        or not same(config.get("plan"), plan_binding)
        or not same(config.get("plan_approval"), review_binding)
        or not same(config.get("prospective_inputs"), prospective_binding)
        or acceptance.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_REPEAT_PASS_BRIDGE_EVALUATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config_binding["sha256"]
        or not same(acceptance.get("result"), result_binding)
        or not same(acceptance.get("physical_closure"), physical_binding)
    ):
        raise ValueError("bridge evaluation is not independently accepted")
    if (
        physical.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE"
        or not same(physical.get("config"), config_binding)
        or not same(physical.get("result"), result_binding)
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("source_files_statted") != 64
        or len(physical.get("source_stat_identities", [])) != 64
        or physical.get("source_files_metadata_only") != 64
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("historical_native_files_statted") != 64
        or len(physical.get("historical_native_stat_identities", [])) != 64
        or physical.get("historical_native_files_rehashed") != 0
        or physical.get("checkpoint_files_statted") != 2
        or len(physical.get("checkpoint_stat_identities", [])) != 2
        or physical.get("historical_checkpoint_files_rehashed") != 0
        or physical.get("new_tensor_files") != 0
        or physical.get("contains_tensors") is not False
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("bridge physical closure changed")
    files = physical.get("files")
    if not isinstance(files, Mapping) or set(files) != RUN_FILES:
        raise ValueError("bridge metadata inventory changed")
    for name, expected in files.items():
        relative = Path(name)
        path = retrieved / relative
        if (
            not isinstance(name, str)
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix not in {".json", ".jsonl"}
        ):
            raise ValueError("bridge inventory contains unsafe or nonmetadata path")
        if any(
            parent.is_symlink()
            for parent in (path, *path.parents)
            if parent != retrieved.parent
        ):
            raise ValueError("bridge inventory contains symlink")
        _, observed = snapshot(path)
        if not same(expected, observed):
            raise ValueError(f"retrieved bridge metadata changed: {name}")

    if (
        result.get("schema") != "qwen-granite-repeat-pass-bridge-evaluation-result/v1"
        or result.get("config_sha256") != config_binding["sha256"]
        or result.get("cases") != 64
        or result.get("evaluation_rows") != 64
        or result.get("training_performed") is not False
        or result.get("data_selection_performed") is not False
        or result.get("source_capture_performed") is not False
        or result.get("native_reference_creation_performed") is not False
        or result.get("dev_evaluation_performed") is not True
        or result.get("strict_zero") is not True
        or set(result.get("evaluation", {})) != {LABELS[0]}
        or set(result.get("frozen_cases", {})) != {"dev"}
    ):
        raise ValueError("accepted bridge result changed")
    cases = result["frozen_cases"]["dev"]
    fresh_dev, fresh_binding = document(
        REPO / Path(accepted["fresh_dev_cases"]["path"])
    )
    if (
        not isinstance(cases, list)
        or len(cases) != 64
        or cases != fresh_dev.get("cases")
        or [case.get("id") for case in cases] != fresh_dev.get("case_ids")
        or not same(config.get("fresh_dev_cases"), fresh_binding)
    ):
        raise ValueError("frozen bridge DEV cohort changed")

    new_path = retrieved / f"run-v1/evaluation/dev-{LABELS[0]}-measurements.jsonl"
    raw, new_binding = snapshot(new_path)
    new_rows = [json.loads(line) for line in raw.splitlines() if line]
    evidence = result["evaluation"][LABELS[0]]
    if (
        evidence.get("scope") != "dev"
        or evidence.get("label") != LABELS[0]
        or evidence.get("rows") != 64
        or evidence.get("case_ids") != [case.get("id") for case in cases]
        or evidence.get("adapter_frozen") is not True
        or not same(evidence.get("measurements"), new_binding)
        or len(new_rows) != 64
        or [row.get("case_id") for row in new_rows]
        != [case.get("id") for case in cases]
    ):
        raise ValueError("bridge measurement binding changed")
    for row in new_rows:
        false_flags(row, "bridge row")

    old_rows: dict[str, list[dict[str, Any]]] = {}
    old_bindings: dict[str, dict[str, Any]] = {}
    for label, key in (
        (LABELS[1], "accepted_01536_dev_rows"),
        (LABELS[2], "repeat_02496_dev_rows"),
    ):
        raw, old_bindings[label] = snapshot(REPO / Path(accepted[key]["path"]))
        rows = [json.loads(line) for line in raw.splitlines() if line]
        if len(rows) != 64 or [row.get("case_id") for row in rows] != [
            case.get("id") for case in cases
        ]:
            raise ValueError(f"accepted {label} row order changed")
        for row in rows:
            false_flags(row, f"accepted {label} row")
        old_rows[label] = rows

    old_comparison, old_comparison_binding = document(
        REPO / Path(accepted["repeat_comparison"]["path"])
    )
    old_acceptance, old_acceptance_binding = document(
        REPO / Path(accepted["repeat_evaluation_acceptance"]["path"])
    )
    old_config, old_config_binding = document(
        REPO / Path(accepted["repeat_evaluation_config"]["path"])
    )
    old_result, old_result_binding = document(
        REPO / Path(accepted["repeat_evaluation_result"]["path"])
    )
    old_physical, old_physical_binding = document(
        REPO / Path(accepted["repeat_evaluation_physical_closure"]["path"])
    )
    false_flags(old_comparison, "accepted repeat comparison")
    false_flags(old_acceptance, "accepted repeat acceptance")
    if (
        old_acceptance.get("schema")
        != "qwen-granite-repeat-pass-evaluation-independent-acceptance/v1"
        or old_acceptance.get("verdict") != "ACCEPT_VALID_REPEAT_PASS_EVALUATION_PHASE"
        or old_acceptance.get("approved") is not True
        or old_acceptance.get("config_sha256") != old_config_binding["sha256"]
        or not same(old_acceptance.get("result"), old_result_binding)
        or not same(old_acceptance.get("physical_closure"), old_physical_binding)
        or old_config.get("schema") != "qwen-granite-repeat-pass-evaluation-config/v1"
        or old_result.get("schema") != "qwen-granite-repeat-pass-evaluation-result/v1"
        or old_physical.get("schema")
        != "qwen-granite-repeat-pass-evaluation-physical-closure/v1"
        or old_comparison.get("schema") != "qwen-granite-repeat-pass-comparison/v1"
        or not isinstance(old_comparison.get("scopes", {}).get("dev"), Mapping)
        or not same(
            old_comparison.get("inputs", {}).get("acceptance"), old_acceptance_binding
        )
        or not same(old_comparison.get("inputs", {}).get("config"), old_config_binding)
        or not same(old_comparison.get("inputs", {}).get("result"), old_result_binding)
        or not same(
            old_comparison.get("inputs", {}).get("physical_closure"),
            old_physical_binding,
        )
        or not same(
            old_comparison.get("inputs", {})
            .get("measurements", {})
            .get("dev", {})
            .get(LABELS[1]),
            old_bindings[LABELS[1]],
        )
        or not same(
            old_comparison.get("inputs", {})
            .get("measurements", {})
            .get("dev", {})
            .get(LABELS[2]),
            old_bindings[LABELS[2]],
        )
    ):
        raise ValueError("accepted repeat comparison lineage changed")

    comparator_path = root / "compare_bridge.py"
    comparator_raw, comparator_binding = snapshot(comparator_path)
    if comparator_binding["sha256"] != COMPARATOR_SHA256:
        raise ValueError("frozen bridge comparator changed")
    module = types.ModuleType("accepted_bridge_comparator")
    module.__file__ = str(comparator_path)
    exec(compile(comparator_raw, str(comparator_path), "exec"), module.__dict__)
    summary = module.summarize(
        {LABELS[0]: new_rows, **old_rows}, cases, old_comparison["scopes"]["dev"]
    )
    false_flags(summary, "bridge summary")
    payload = {
        **summary,
        "inputs": {
            "acceptance": acceptance_binding,
            "config": config_binding,
            "result": result_binding,
            "physical_closure": physical_binding,
            "plan": plan_binding,
            "plan_review": review_binding,
            "prospective_inputs": prospective_binding,
            "prospective_accepted_evidence": accepted_snapshots,
            "fresh_dev_cases": fresh_binding,
            "accepted_repeat_comparison": old_comparison_binding,
            "accepted_repeat_acceptance": old_acceptance_binding,
            "accepted_repeat_config": old_config_binding,
            "accepted_repeat_result": old_result_binding,
            "accepted_repeat_physical_closure": old_physical_binding,
            "measurements": {LABELS[0]: new_binding, **old_bindings},
            "comparator": comparator_binding,
            "postprocessor": self_binding,
        },
    }
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(summarize(), sort_keys=True))
