"""Bind the TRAIN-only rank-four mechanism to completed coverage evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
COVERAGE = HERE.parent / "paired-source-coverage-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/paired-source-ranking-strength-v1")
OLD_REMOTE = REMOTE.parent / "paired-source-coverage-v1"


def record(local: Path, remote: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with local.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": digest.hexdigest()}


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def build() -> None:
    previous = json.loads((COVERAGE / "training-protocol-broad-v1.json").read_text())
    comparison_path = COVERAGE / "development-comparison-v1.json"
    comparison = json.loads(comparison_path.read_text())
    if (
        comparison.get("schema") != "paired-source-coverage-development-comparison/v1"
        or comparison.get("advance_larger_development") is not False
        or comparison.get("quality_certified") is not False
    ):
        raise ValueError("expected the completed failed coverage comparison")
    payload: list[dict[str, Any]] = []

    def add(local: Path, remote: Path) -> dict[str, Any]:
        binding = record(local, remote)
        payload.append({"local": str(local.resolve()), **binding})
        return binding

    code = {key: previous["code"][key] for key in (
        "capture_driver", "pair_prepare", "pair_capture", "pilot_runtime", "launch"
    )}
    for key, old_key in (
        ("coverage_study_driver", "study_driver"),
        ("coverage_training_stage", "pair_training_stage"),
        ("coverage_pair_train", "pair_train"),
    ):
        code[key] = previous["code"][old_key]
    for key in (
        "mechanism_driver", "endpoint_stage", "pair_train_rank4",
        "rank4_training_stage", "endpoint_diagnostic",
    ):
        code[key] = add(HERE / f"{key}.py", REMOTE / "code-v1" / f"{key}.py")
    code["study_driver"] = code["mechanism_driver"]
    inputs = {key: value for key, value in previous["inputs"].items()
              if key not in ("study_plan", "decision_contract")}
    for key, filename in (
        ("study_plan", "PLAN.md"),
        ("decision_contract", "mechanism-decision-contract-v1.json"),
    ):
        inputs[key] = add(HERE / filename, REMOTE / "inputs-v1" / filename)
    inputs["coverage_completion_comparator"] = add(
        comparison_path, REMOTE / "inputs-v1" / comparison_path.name
    )
    inputs["coverage_comparison_acceptance"] = add(
        COVERAGE / "comparison-independent-acceptance-v1.json",
        REMOTE / "inputs-v1/comparison-independent-acceptance-v1.json",
    )
    inputs["coverage_global_release"] = add(
        COVERAGE / "evaluation-queue-release-v1.json",
        REMOTE / "inputs-v1/evaluation-queue-release-v1.json",
    )
    inputs["coverage_queue_done"] = record(
        COVERAGE / "retrieved-study-v1/queue-v1/DONE.json", OLD_REMOTE / "queue-v1/DONE.json"
    )
    for key, filename in (
        ("rank1_stage_result", "result.json"),
        ("rank1_margin_rows", "train-margins.jsonl"),
        ("rank1_training_rows", "training.jsonl"),
    ):
        inputs[key] = record(
            COVERAGE / "retrieved-study-v1/train-broad-v1" / filename,
            OLD_REMOTE / "train-broad-v1" / filename,
        )
    inputs["rank1_endpoint"] = record(
        COVERAGE / "broad-endpoint-v1.pt", OLD_REMOTE / "train-broad-v1/endpoint.pt"
    )
    protocol = {
        "schema": "paired-source-ranking-strength-mechanism-protocol/v1",
        "output": str(REMOTE / "run-v1"), "arm": "rank4", "updates": 116,
        "total_forwards": 1160, "timeout_seconds": 1800, "seed": 20260929,
        "no_dev_evaluation": True, "quality_certified": False, "promotion_allowed": False,
        "code": code, "inputs": inputs, "base": previous["base"],
    }
    local = HERE / "mechanism-protocol-v1.json"
    write(local, protocol)
    add(local, REMOTE / "plan-v1/protocol.json")
    write(HERE / "upload-manifest-v1.json", {
        "host": "ubuntu@192.222.58.253", "files": payload,
        "private_derived_tensors": False, "new_gpu_jobs": 1,
    })


if __name__ == "__main__":
    build()
