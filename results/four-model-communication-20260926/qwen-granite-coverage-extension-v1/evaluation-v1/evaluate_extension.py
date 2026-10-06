"""Classify only independently accepted coverage-extension evaluation evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
COMPARATOR = ROOT / "compare_extension.py"
POSTPROCESSOR = Path(__file__)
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
LABELS = ("current_endpoint", "extended_endpoint")


def binding(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("evidence must be a regular nonsymlink file")
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def same_content(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get(
        "sha256"
    )


def read(path: Path) -> Any:
    binding(path)
    return json.loads(path.read_bytes())


def frozen_comparator(expected_sha256: str) -> Any:
    if binding(COMPARATOR)["sha256"] != expected_sha256:
        raise ValueError("frozen coverage-extension comparator changed")
    spec = importlib.util.spec_from_file_location("coverage_extension_gates", COMPARATOR)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load frozen coverage-extension comparator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_false_flags(record: dict[str, Any]) -> None:
    if any(record.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("nonqualifying evaluation flags changed")


def evaluate() -> dict[str, Any]:
    acceptance_path = ROOT / "evaluation-independent-acceptance-v1.json"
    config_path = ROOT / "protocol-gh200-v1.json"
    result_path = ROOT / "retrieved-evaluation-v1/run-v1/result.json"
    physical_path = ROOT / "evaluation-physical-closure-v1.json"
    acceptance = read(acceptance_path)
    config = read(config_path)
    config_binding = binding(config_path)
    if not same_content(config.get("postprocessor", {}), binding(POSTPROCESSOR)):
        raise ValueError("frozen postprocessor binding changed")
    result = read(result_path)
    physical = read(physical_path)
    result_binding = binding(result_path)
    physical_binding = binding(physical_path)
    if (
        acceptance.get("schema")
        != "qwen-granite-coverage-extension-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config_binding["sha256"]
        or not same_content(acceptance.get("result", {}), result_binding)
        or not same_content(acceptance.get("physical_closure", {}), physical_binding)
        or result.get("schema")
        != "qwen-granite-coverage-extension-evaluation-result/v1"
        or result.get("config_sha256") != config_binding["sha256"]
        or result.get("evaluation_rows") != 128
        or result.get("training_performed") is not False
        or result.get("dev_evaluation_performed") is not True
        or set(result.get("evaluations", {})) != set(LABELS)
        or physical.get("schema")
        != "qwen-granite-coverage-extension-evaluation-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE"
        or not same_content(physical.get("result", {}), result_binding)
        or physical.get("config", {}).get("sha256") != config_binding["sha256"]
        or physical.get("prehash_metadata_validated") is not True
        or physical.get("new_native_reference_files_rehashed") != 64
        or physical.get("source_files_statted") != 64
        or physical.get("checkpoint_files_statted") != 3
        or physical.get("historical_source_files_rehashed") != 0
        or physical.get("historical_checkpoint_files_rehashed") != 0
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise ValueError("evaluation execution/provenance has not been independently accepted")
    for record in (acceptance, result, physical):
        _require_false_flags(record)

    data_path = STUDY / "data-v1/cases-v1.json"
    if not same_content(config["data"], binding(data_path)):
        raise ValueError("frozen DEV inventory changed")
    data = read(data_path)
    cases = data.get("validation_cases")
    ids = data.get("validation_ids")
    if (
        not isinstance(cases, list)
        or not isinstance(ids, list)
        or len(cases) != 64
        or ids != [case.get("id") for case in cases]
        or len(set(ids)) != 64
    ):
        raise ValueError("expected exact frozen 64-case DEV order")

    comparator_binding = config.get("comparator")
    if not isinstance(comparator_binding, dict) or not same_content(
        comparator_binding, binding(COMPARATOR)
    ):
        raise ValueError("frozen comparator binding changed")
    rows: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    for label in LABELS:
        relative = f"run-v1/evaluation/{label}-measurements.jsonl"
        path = ROOT / "retrieved-evaluation-v1" / relative
        actual = binding(path)
        if (
            not same_content(physical.get("files", {}).get(relative, {}), actual)
            or not same_content(result["evaluations"][label]["measurements"], actual)
        ):
            raise ValueError("accepted measurements changed: " + label)
        values = [json.loads(line) for line in path.read_text().splitlines() if line]
        if len(values) != 64:
            raise ValueError("evaluation row inventory changed")
        for row, case in zip(values, cases, strict=True):
            if (
                row.get("case_id") != case["id"]
                or row.get("article_sha256") != case["article_sha256"]
                or row.get("bucket") != case["prefix_bucket"]
                or row.get("parity", {}).get("passed") is not True
            ):
                raise ValueError("frozen case identity or native parity changed")
            _require_false_flags(row)
        rows[label] = values
        evidence[label] = actual

    summary = frozen_comparator(comparator_binding["sha256"]).summarize(rows)
    return {
        "schema": "qwen-granite-coverage-extension-comparison/v1",
        **summary,
        "comparator": binding(COMPARATOR),
        "postprocessor": binding(POSTPROCESSOR),
        "config": config_binding,
        "data": binding(data_path),
        "execution_acceptance": binding(acceptance_path),
        "physical_closure": physical_binding,
        "result": result_binding,
        "measurements": evidence,
        "scope": (
            "Fixed optimizer-reset coverage extension on 64 fresh frozen DEV cases; "
            "not four-model route qualification."
        ),
        **FLAGS,
    }


if __name__ == "__main__":
    destination = ROOT / "comparison-v1.json"
    if destination.exists():
        raise FileExistsError("comparison already exists; preserve the original result")
    output = evaluate()
    with destination.open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"classification": output["classification"], "file": str(destination), **FLAGS},
            sort_keys=True,
        )
    )
