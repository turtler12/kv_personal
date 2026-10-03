"""Build the isolated Phi-to-Granite selected-layer evaluation recovery bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "phi-granite-selected-layer-comparison-v1"
SOURCE = STUDY / "admission-retry-v1"
SOURCE_STAGE = SOURCE / "upload-v1"
SOURCE_RUN_LOCAL = SOURCE / "retrieved-v1/h100/run-v1"
SOURCE_ROOT_REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "phi-granite-selected-layer-comparison-v1-admission-retry-v1"
)
SOURCE_CODE_REMOTE = SOURCE_ROOT_REMOTE / "code-v1"
SOURCE_RUN_REMOTE = SOURCE_ROOT_REMOTE / "attempt-v1/h100/run-v1"
REMOTE = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-selected-layer-eval-recovery-v1"
)
REMOTE_CODE = REMOTE / "code-v1"
SOURCE_PROTOCOL_SHA256 = (
    "897c966857d85f10e0a8ac278258f700593d177dc953f3e81134fb577ee4b432"
)
SOURCE_ARCHIVE_SHA256 = (
    "64254a8f9a629ff50d70a6963097516e41cd89dee5bbde6f856f7126cf838280"
)
SOURCE_MANIFEST_SHA256 = (
    "6ed187ddb104bd95e64e9647a325efe7322b9e7bac3cafd197bee1bbe714a9d0"
)
SUPPORT = {
    "base_driver": "base_driver.py",
    "controls": "transfer_controls.py",
    "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py",
    "resource_guard": "resource_guard.py",
    "roster_runtime": "roster_runtime.py",
    "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "selected_layer_training": "selected_layer_training.py",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bind(local: Path, remote: Path) -> dict[str, Any]:
    return {"path": str(remote), "bytes": local.stat().st_size, "sha256": sha(local)}


def source_binding(relative: str) -> dict[str, Any]:
    return bind(SOURCE_RUN_LOCAL / relative, SOURCE_RUN_REMOTE / relative)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _original_evidence() -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = SOURCE / "protocol-h100-v1.json"
    if sha(protocol_path) != SOURCE_PROTOCOL_SHA256:
        raise ValueError("frozen source protocol changed")
    original = _json(protocol_path)
    run = _json(SOURCE_RUN_LOCAL / "RUN.json")
    failed = _json(SOURCE_RUN_LOCAL / "FAILED.json")
    exit_record = _json(SOURCE / "retrieved-v1/h100/exit.json")
    frozen = _json(SOURCE_RUN_LOCAL / "recipient/ENDPOINTS-FROZEN.json")
    if (
        run.get("protocol_sha256") != SOURCE_PROTOCOL_SHA256
        or failed.get("error") != "parent must be an instance of adapter_class"
        or exit_record.get("returncode") != 1
        or exit_record.get("pid") != run.get("pid")
        or frozen.get("dev_evaluation_observed") is not False
        or frozen.get("endpoints") != frozen.get("candidates")
        or (SOURCE_RUN_LOCAL / "WORK-COMPLETE.json").exists()
        or (SOURCE_RUN_LOCAL / "result.json").exists()
        or (SOURCE_RUN_LOCAL / "recipient/result.json").exists()
        or (SOURCE_RUN_LOCAL / "recipient/evaluation").exists()
    ):
        raise ValueError("source failure is not the exact pre-DEV failure")
    for path in (
        SOURCE_RUN_LOCAL / "source/cleanup.json",
        SOURCE_RUN_LOCAL / "recipient/cleanup.json",
    ):
        if _json(path) != {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": True,
        }:
            raise ValueError("source cleanup is not strict zero")
    endpoints = frozen["endpoints"]
    if set(endpoints) != {"normalized_depth", "primary_monotone"}:
        raise ValueError("source endpoints changed")
    return original, endpoints


def main() -> None:
    original, endpoints = _original_evidence()
    physical_path = ROOT / "original-physical-closure-v1.json"
    physical = _json(physical_path)
    if (
        physical.get("schema")
        != "phi-granite-selected-layer-failed-run-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE"
        or physical.get("original_protocol_sha256") != SOURCE_PROTOCOL_SHA256
        or physical.get("source_entries_verified") != 2112
        or physical.get("source_files_rehashed") != 64
        or physical.get("reused_train_files_statted") != 2048
        or physical.get("endpoint_files_rehashed") != 2
    ):
        raise ValueError("independent failed-run physical closure changed")
    for label in endpoints:
        observed = physical.get("endpoints", {}).get(label, {})
        expected = endpoints[label]["checkpoint"]
        if {
            key: observed.get(key) for key in ("path", "bytes", "sha256")
        } != expected or observed.get("rehashed") is not True:
            raise ValueError("physically closed endpoint changed")
    comparator = ROOT / "compare_recovery.py"
    original_comparator = SOURCE_STAGE / "compare_results.py"
    frozen_comparator = STUDY / "postprocess-v2/compare_results_v2.py"
    if not comparator.is_file() or not frozen_comparator.is_file():
        raise ValueError("recovery or frozen postprocessor is absent")
    source_manifest_path = SOURCE / "upload-manifest-v1.json"
    source_manifest_value = _json(source_manifest_path)
    original_consumer = source_manifest_value.get("files", {}).get(
        "compare_results.py"
    )
    if (
        sha(source_manifest_path) != SOURCE_MANIFEST_SHA256
        or not isinstance(original_consumer, dict)
        or bind(
            original_comparator,
            Path(original_consumer.get("path", "")),
        )
        != original_consumer
    ):
        raise ValueError("frozen selected-layer postprocessor changed")
    if sha(frozen_comparator) != "0df723e6eb511ae72eee8973600fef386f8a2b26576c359a7db8f5239ec563de":
        raise ValueError("accepted additive H postprocessor changed")
    stage = ROOT / "upload-v1"
    if stage.exists():
        raise FileExistsError("recovery stage already exists")
    stage.mkdir()
    shutil.copyfile(ROOT / "recovery_driver.py", stage / "recovery_driver.py")
    shutil.copyfile(ROOT / "PLAN.md", stage / "PLAN.md")
    shutil.copyfile(ROOT / "queue_job.py", stage / "queue_job.py")
    shutil.copyfile(comparator, stage / "compare_recovery.py")
    shutil.copyfile(frozen_comparator, stage / "frozen_compare_results.py")
    shutil.copyfile(original_comparator, stage / "original_compare_results.py")
    shutil.copyfile(
        STUDY / "postprocess-v2/frozen_measurement_validator.py",
        stage / "frozen_measurement_validator.py",
    )
    shutil.copyfile(SOURCE_STAGE / "pilot_driver.py", stage / "frozen_pilot_driver.py")
    shutil.copyfile(physical_path, stage / physical_path.name)
    for name in SUPPORT.values():
        shutil.copyfile(SOURCE_STAGE / name, stage / name)
    code = {
        "driver": bind(
            stage / "recovery_driver.py", REMOTE_CODE / "recovery_driver.py"
        ),
        "frozen_driver": bind(
            stage / "frozen_pilot_driver.py", REMOTE_CODE / "frozen_pilot_driver.py"
        ),
        **{
            key: bind(stage / name, REMOTE_CODE / name) for key, name in SUPPORT.items()
        },
    }
    original_endpoints = {
        label: {
            "metadata": source_binding(
                f"recipient/training/{label}/endpoint-02048.json"
            ),
            "checkpoint": endpoints[label]["checkpoint"],
        }
        for label in endpoints
    }
    source_archive = SOURCE / "code-config-data-v1.tar.gz"
    source_manifest = SOURCE / "upload-manifest-v1.json"
    if (
        sha(source_archive) != SOURCE_ARCHIVE_SHA256
        or sha(source_manifest) != SOURCE_MANIFEST_SHA256
    ):
        raise ValueError("source bundle changed")
    original_execution = {
        "protocol_sha256": SOURCE_PROTOCOL_SHA256,
        "status": "FAILED_AFTER_TRAINING_BEFORE_DEV",
        "protocol": bind(
            SOURCE / "protocol-h100-v1.json",
            SOURCE_CODE_REMOTE / "protocol-h100-v1.json",
        ),
        "driver": bind(
            SOURCE_STAGE / "pilot_driver.py", Path(original["code"]["driver"]["path"])
        ),
        "run": source_binding("RUN.json"),
        "failed": source_binding("FAILED.json"),
        "exit": bind(
            SOURCE / "retrieved-v1/h100/exit.json",
            SOURCE_ROOT_REMOTE / "attempt-v1/h100/exit.json",
        ),
        "endpoints_frozen": source_binding("recipient/ENDPOINTS-FROZEN.json"),
        "captures": source_binding("source/captures.json"),
        "source_cleanup": source_binding("source/cleanup.json"),
        "recipient_cleanup": source_binding("recipient/cleanup.json"),
        "archive": bind(source_archive, SOURCE_ROOT_REMOTE / source_archive.name),
        "manifest": bind(source_manifest, SOURCE_ROOT_REMOTE / source_manifest.name),
        "physical_closure": bind(
            stage / physical_path.name, REMOTE_CODE / physical_path.name
        ),
        "endpoints": original_endpoints,
    }
    protocol = {
        "schema": "phi-granite-selected-layer-eval-recovery-protocol/v1",
        "seed": 2026100111,
        "timeout_seconds": 1800,
        "worker_id": "h100",
        "source_alias": "phi3",
        "target_alias": "granite",
        "case_count": 2112,
        "validation_cases": 64,
        "scored_tokens": 64,
        "evaluation_labels": ["normalized_depth", "primary_monotone"],
        "evaluation_candidates": ["normalized_depth", "primary_monotone"],
        "evaluation_rows": 128,
        "parity": original["parity"],
        "post_case_lifetime_barrier": {
            "sequence": [
                "gc.collect",
                "cuda.synchronize",
                "cuda.empty_cache",
                "cuda.synchronize",
            ],
            "every_cases": 1,
            "memory_evidence": True,
        },
        "cuda": original["cuda"],
        "lock": original["lock"],
        "runtime_versions": original["runtime_versions"],
        "output_root": str(REMOTE / "attempt-v1/h100"),
        "code": code,
        "postprocessor": bind(
            stage / "compare_recovery.py", REMOTE_CODE / "compare_recovery.py"
        ),
        "frozen_postprocessor": bind(
            stage / "frozen_compare_results.py",
            REMOTE_CODE / "frozen_compare_results.py",
        ),
        "plan": bind(stage / "PLAN.md", REMOTE_CODE / "PLAN.md"),
        "original_protocol_sha256": SOURCE_PROTOCOL_SHA256,
        "original_run_status": "FAILED_AFTER_TRAINING_BEFORE_DEV",
        "original_protocol": original_execution["protocol"],
        "physical_closure": original_execution["physical_closure"],
        "original_execution": original_execution,
        "manifest": original["manifest"],
        "data": original["data"],
        "native_domain_reference": original["native_domain_reference"],
        "training_capture_index": original["training_capture_index"],
        "original_execution_failed": True,
        "original_success_synthesized": False,
        "source_training_reused": True,
        "training_performed": False,
        "capture_performed": False,
        "initialization_performed": False,
        "training_authorized": False,
        "capture_authorized": False,
        "initialization_authorized": False,
        "cohort_exposed": True,
        "decision_authorized": False,
        "decision_certified": False,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    protocol_path = stage / "protocol-h100-v1.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, ROOT / protocol_path.name)
    files = {
        path.name: bind(path, REMOTE_CODE / path.name)
        for path in sorted(stage.iterdir())
    }
    manifest = {
        "schema": "selected-layer-upload/v1",
        "files": files,
        "remote_directory": str(REMOTE_CODE),
        "contains_tensors": False,
        "physical_checkpoints_uploaded": False,
        "source_tensors_uploaded": False,
        "training_authorized": False,
        "capture_authorized": False,
        "initialization_authorized": False,
        "decision_authorized": False,
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    archive = ROOT / "code-config-data-v1.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for path in sorted(stage.iterdir()):
            stream.add(path, arcname=path.name, recursive=False)
    print(
        json.dumps(
            {
                "files": len(files),
                "protocol": bind(protocol_path, REMOTE_CODE / protocol_path.name),
                "manifest": binding(manifest_path),
                "archive": bind(archive, REMOTE / archive.name),
            },
            indent=2,
            sort_keys=True,
        )
    )


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


if __name__ == "__main__":
    main()
