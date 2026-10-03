"""Build the additive retry-v3 evaluation-only continuation bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parent
RETRY = ROOT.parent
STUDY = RETRY.parent
SOURCE_RUN_LOCAL = RETRY / "retrieved-v1/h100/run-v1"
SOURCE_RUN_REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v3/h100/run-v1"
)
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/"
    "retry-v3/evaluation-retry-v2"
)
REMOTE_CODE = REMOTE / "code-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind(local: Path, remote: Path) -> dict[str, Any]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": sha(local)}


def source_binding(relative: str) -> dict[str, Any]:
    return bind(SOURCE_RUN_LOCAL / relative, SOURCE_RUN_REMOTE / relative)


def main() -> None:
    failure_path = RETRY / "failure-completion-observations-v1.json"
    failure = json.loads(failure_path.read_text())
    if (
        sha(failure_path) != "5c881825c813afd46cee23378b9f1557a625a8bc5e6cadfc449fe0f05488a5ee"
        or failure.get("training_complete") is not True
        or failure.get("updates_preserved") != 128
        or failure.get("parent_evaluation_rows") != 21
        or failure.get("endpoint_evaluation_rows") != 0
        or failure.get("cohort_exposed") is not True
    ):
        raise ValueError("physical failed-run closure changed")
    acceptance_path = RETRY / "training-completion-independent-acceptance-v1.json"
    acceptance = json.loads(acceptance_path.read_text())
    if (
        sha(acceptance_path)
        != "d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50"
        or acceptance.get("verdict")
        != "PASS_TRAINING_ARTIFACTS_WITH_EVALUATION_RESOURCE_FAILURE"
        or acceptance.get("training_complete") is not True
        or acceptance.get("evaluation_recovery", {}).get("eligible") is not True
        or acceptance.get("scope", {}).get("training_artifacts_validated") is not True
        or acceptance.get("scope", {}).get("evaluation_artifacts_validated") is not False
    ):
        raise ValueError("independent training acceptance changed")
    source_protocol = RETRY / "protocol-h100-v3.json"
    source_driver = RETRY / "upload-v1/pilot_driver.py"
    original = json.loads(source_protocol.read_text())
    if sha(source_protocol) != "947255dac3ad5fbb9eed0d5b20a54a962b4a4143b247da20143535ade9a02817":
        raise ValueError("source protocol changed")
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name in ("evaluation_driver.py", "compare_evaluation.py"):
        shutil.copyfile(ROOT / name, stage / name)
    shutil.copyfile(failure_path, stage / "failure-completion-observations-v1.json")
    shutil.copyfile(
        acceptance_path, stage / "training-completion-independent-acceptance-v1.json"
    )
    v1 = RETRY / "evaluation-retry-v1"
    v1_protocol = v1 / "evaluation-protocol-v1.json"
    v1_archive = v1 / "uploaded-frozen-6cf65.tar.gz"
    v1_rejection = v1 / "launch-rejection-v1.json"
    if (
        sha(v1_protocol)
        != "7926fc51a663c410c4488d2eaa9d3c2f943d399603bbdd25acb6215e9c6bf21e"
        or sha(v1_archive)
        != "6cf65dc547886f129edcd8dca3cb5e3041eb6c7c8bb9b71300a6ed52c372b557"
    ):
        raise ValueError("superseded evaluation-v1 identity changed")
    if sha(v1_rejection) != "bac5d781f23e3becda9df2b6d726e00cbb3beb4814fe934fb12e035105e081cd":
        raise ValueError("independent evaluation-v1 rejection changed")
    shutil.copyfile(v1_rejection, stage / "superseded-evaluation-v1-launch-rejection.json")
    source_failure_remote = REMOTE_CODE / "failure-completion-observations-v1.json"
    bindings = {
        "captures": source_binding("source/captures.json"),
        "initialization_report": source_binding(
            "initialization_scratch/initialization-report.json"
        ),
        "solver_validation": source_binding(
            "recipient/training/cuda-ridge-validation.json"
        ),
        "training_summary": source_binding("recipient/training/training-summary.json"),
        "endpoint_frozen": source_binding("recipient/training/ENDPOINT-FROZEN.json"),
        "failed": source_binding("FAILED.json"),
        "partial_parent_measurements": source_binding(
            "recipient/parent/measurements.jsonl"
        ),
        "recipient_cleanup": source_binding("recipient/cleanup.json"),
    }
    checkpoints = failure["checkpoints"]
    if acceptance.get("checkpoints") != {
        step: {"bytes": record["bytes"], "sha256": record["sha256"]}
        for step, record in checkpoints.items()
    }:
        raise ValueError("independently accepted checkpoints changed")
    protocol = {
        "schema": "phi-granite-natural-evaluation-retry-protocol/v2",
        "seed": 2026100103,
        "timeout_seconds": 600,
        "worker_id": "h100",
        "source_alias": "phi3",
        "target_alias": "granite",
        "case_count": 160,
        "validation_cases": 32,
        "scored_tokens": 64,
        "evaluation_labels": ["parent", "endpoint"],
        "parity": original["parity"],
        "post_case_lifetime_barrier": {
            "sequence": [
                "gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"
            ],
            "every_cases": 1,
            "memory_evidence": True,
        },
        "cuda": original["cuda"],
        "lock": original["lock"],
        "runtime_versions": original["runtime_versions"],
        "output_root": str(REMOTE / "attempt-v1/h100"),
        "code": {"driver": bind(stage / "evaluation_driver.py", REMOTE_CODE / "evaluation_driver.py")},
        "comparator": bind(stage / "compare_evaluation.py", REMOTE_CODE / "compare_evaluation.py"),
        "source_protocol": bind(source_protocol, Path(original["code"]["driver"]["path"]).parent / "protocol-h100-v3.json"),
        "source_driver": bind(source_driver, Path(original["code"]["driver"]["path"])),
        "source_failure_receipt": bind(stage / "failure-completion-observations-v1.json", source_failure_remote),
        "source_training_acceptance": bind(
            stage / "training-completion-independent-acceptance-v1.json",
            REMOTE_CODE / "training-completion-independent-acceptance-v1.json",
        ),
        "superseded_evaluation_v1": {
            "protocol_sha256": sha(v1_protocol),
            "archive_sha256": sha(v1_archive),
            "launch_rejection": bind(
                stage / "superseded-evaluation-v1-launch-rejection.json",
                REMOTE_CODE / "superseded-evaluation-v1-launch-rejection.json",
            ),
            "reason": "MISSING_REQUIRED_ORIGINAL_PARITY_MAPPING",
        },
        "source_run_artifacts": {"bindings": bindings, "checkpoints": checkpoints},
        "manifest": original["manifest"],
        "data": original["data"],
        "training_authorized": False,
        "capture_authorized": False,
        "initialization_authorized": False,
        "cohort_exposed": True,
        "decision_authorized": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    protocol_path = stage / "evaluation-protocol-v1.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)
    files = [bind(path, REMOTE_CODE / path.name) for path in sorted(stage.iterdir())]
    manifest = {
        "schema": "phi-granite-natural-evaluation-retry-bundle/v2",
        "files": files,
        "physical_checkpoints_uploaded": False,
        "source_tensors_uploaded": False,
        "training_authorized": False,
        "decision_authorized": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    (ROOT / "upload-manifest-v1.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    archive = ROOT / "code-config-evaluation-v1.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(stage.iterdir()):
            stream.add(path, arcname=path.name, recursive=False)
    print(json.dumps({"files": len(files), "archive": bind(archive, REMOTE / archive.name)}, indent=2))


if __name__ == "__main__":
    main()
