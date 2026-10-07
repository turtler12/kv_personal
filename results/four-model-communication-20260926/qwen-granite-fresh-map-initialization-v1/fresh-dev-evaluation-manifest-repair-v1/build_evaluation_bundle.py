"""Prepare the metadata-only fresh-map DEV64 evaluation payload in memory."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
TRAINING = STUDY / "matched-training-v1"
CAPTURE = STUDY / "fresh-dev-capture-v1"
COHORT = STUDY / "cohort-v1"
HISTORICAL_EVALUATION = CAMPAIGN / "qwen-granite-cache-supervision-v1/evaluation-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/fresh-dev-evaluation-manifest-repair-v1"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"
CONTROL = "fresh_normalized_depth"
TREATMENT = "fresh_evaluated_direct_primary_monotone_2ff7d727"
LABELS = (f"{CONTROL}_endpoint_00960", f"{TREATMENT}_endpoint_00960")
CODE = {
    "driver": "evaluate_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
}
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
EXTERNAL = {
    "historical_evaluation_config.json",
    "data.json",
    "data-acceptance.json",
    "capture-acceptance.json",
    "capture-result.json",
    "capture-physical-closure.json",
    "source-manifest.json",
    "training-acceptance.json",
    "training-result.json",
    "training-physical-closure.json",
    "fresh-normalized-depth-metadata.json",
    "fresh-direct-map-metadata.json",
    "accepted-target-model-manifest.json",
    "proposal.md",
    "proposal-review.json",
    "comparator.py",
    "exact_map_initializer.py",
    *CODE.values(),
}
NATIVE_REFERENCE_CPU_BYTES = 805_421_056


class EvaluationBundleError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and left.get("sha256") == right.get("sha256")
    )


def read_bound(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise EvaluationBundleError("regular source required")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise EvaluationBundleError("source changed during snapshot")
    return raw


def file_sources() -> dict[str, Path]:
    metadata = TRAINING / "training-metadata-v1"
    return {
        "historical_evaluation_config.json": HISTORICAL_EVALUATION
        / "protocol-gh200-v1.json",
        "data.json": COHORT / "data-v1/cases-v1.json",
        "data-acceptance.json": COHORT / "cohort-independent-acceptance-v1.json",
        "capture-acceptance.json": CAPTURE / "capture-independent-acceptance-v1.json",
        "capture-result.json": CAPTURE / "retrieved-capture-v1/run-v1/result.json",
        "capture-physical-closure.json": CAPTURE / "capture-physical-closure-v1.json",
        "source-manifest.json": CAPTURE
        / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "training-acceptance.json": TRAINING
        / "training-independent-acceptance-v1.json",
        "training-result.json": TRAINING / "training-result-v1.json",
        "training-physical-closure.json": TRAINING
        / "training-physical-closure-v1.json",
        "fresh-normalized-depth-metadata.json": metadata
        / f"adapter-endpoint-{CONTROL}-00960.json",
        "fresh-direct-map-metadata.json": metadata
        / f"adapter-endpoint-{TREATMENT}-00960.json",
        "accepted-target-model-manifest.json": metadata
        / "accepted-target-model-manifest.json",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "comparator.py": ROOT / "compare_fresh_map.py",
        "exact_map_initializer.py": STUDY / "exact_map_initializer.py",
        "evaluate_phase.py": ROOT / "evaluate_phase.py",
        "launch_evaluation.py": ROOT / "bounded_launcher.py",
        "collect_evaluation.py": ROOT / "collect_evaluation.py",
    }


def snapshot_sources() -> dict[str, bytes]:
    sources = file_sources()
    missing = sorted(name for name, path in sources.items() if not path.is_file())
    if missing:
        raise EvaluationBundleError(
            "accepted capture/evaluation inputs required: " + ", ".join(missing)
        )
    return {name: read_bound(path) for name, path in sources.items()}


def _json(files: Mapping[str, bytes], name: str) -> dict[str, Any]:
    try:
        value = json.loads(files[name])
    except (KeyError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EvaluationBundleError(name + " is not valid JSON") from error
    if not isinstance(value, dict):
        raise EvaluationBundleError(name + " must be an object")
    return value


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise EvaluationBundleError(label + " flags changed")


def _staged(payloads: Mapping[str, bytes], name: str) -> dict[str, Any]:
    return binding(payloads[name], REMOTE_CODE / name)


def build_config(files: Mapping[str, bytes]) -> tuple[dict[str, Any], dict[str, bytes]]:
    if set(files) != EXTERNAL:
        raise EvaluationBundleError("evaluation input inventory changed")
    values = {name: _json(files, name) for name in files if name.endswith(".json")}
    historical = values["historical_evaluation_config.json"]
    data, cohort = values["data.json"], values["data-acceptance.json"]
    capture = values["capture-acceptance.json"]
    capture_result = values["capture-result.json"]
    capture_physical = values["capture-physical-closure.json"]
    source_manifest = values["source-manifest.json"]
    training = values["training-acceptance.json"]
    training_result = values["training-result.json"]
    training_physical = values["training-physical-closure.json"]
    proposal_review = values["proposal-review.json"]
    for name, value in values.items():
        if name == "proposal-review.json":
            continue
        if any(key in value for key in FLAGS):
            _false(value, name)
    ids = data.get("validation_ids")
    records = source_manifest.get("records")
    if (
        data.get("schema") != "qwen-granite-fresh-map-initialization-cases/v1"
        or not isinstance(ids, list)
        or len(ids) != 64
        or len(set(ids)) != 64
        or data.get("validation_order_sha256") != canonical(ids)
        or cohort.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or cohort.get("approved") is not True
        or cohort.get("cases") != 64
        or not same(
            cohort.get("cohort"), binding(files["data.json"], Path("data.json"))
        )
        or source_manifest.get("schema")
        != "qwen-granite-fresh-map-initialization-source-combined-manifest/v1"
        or not isinstance(records, list)
        or [row.get("case_id") for row in records] != ids
        or source_manifest.get("total_cases") != 64
        or source_manifest.get("source_only") is not True
        or source_manifest.get("historical_files_rehashed") != 0
        or source_manifest.get("new_file_hashes_computed_once") != 64
    ):
        raise EvaluationBundleError("frozen DEV64 inputs changed")
    if (
        capture.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-source-capture-independent-acceptance/v1"
        or capture.get("verdict") != "ACCEPT_VALID_FRESH_DEV_SOURCE_CAPTURE"
        or capture.get("approved") is not True
        or not same(
            capture.get("result"),
            binding(files["capture-result.json"], Path("capture-result.json")),
        )
        or not same(
            capture.get("physical_closure"),
            binding(
                files["capture-physical-closure.json"],
                Path("capture-physical-closure.json"),
            ),
        )
        or capture_result.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-result/v1"
        or capture_result.get("total_cases") != 64
        or capture_result.get("dev_cases") != 64
        or capture_result.get("new_cases") != 64
        or capture_result.get("reused_cases") != 0
        or capture_result.get("source_only") is not True
        or capture_result.get("recipient_forward_performed") is not False
        or capture_result.get("target_model_loaded") is not False
        or capture_result.get("dev_continuation_or_target_forward_performed")
        is not False
        or not same(
            capture_result.get("combined_manifest"),
            binding(files["source-manifest.json"], Path("source-manifest.json")),
        )
        or capture_physical.get("schema")
        != "qwen-granite-fresh-map-initialization-source-capture-physical-closure/v1"
        or capture_physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("historical_files_rehashed") != 0
        or len(capture_physical.get("new_tensor_stat_identities", [])) != 64
    ):
        raise EvaluationBundleError("accepted source capture changed")
    producer_stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    physical_stat_keys = producer_stat_keys | {"mode"}
    physical_source_stats = capture_physical["new_tensor_stat_identities"]
    if any(
        not isinstance(record, Mapping)
        or not isinstance(observed, Mapping)
        or set(observed) != physical_stat_keys
        or not stat.S_ISREG(observed["mode"])
        or record.get("stat_identity")
        != {key: observed[key] for key in producer_stat_keys}
        for record, observed in zip(records, physical_source_stats, strict=True)
    ):
        raise EvaluationBundleError("source capture stat identities changed")
    if (
        training.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
        or training.get("verdict")
        != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
        or training.get("approved") is not True
        or not same(
            training.get("result"),
            binding(files["training-result.json"], Path("training-result.json")),
        )
        or not same(
            training.get("physical_closure"),
            binding(
                files["training-physical-closure.json"],
                Path("training-physical-closure.json"),
            ),
        )
        or training_result.get("arms") != [CONTROL, TREATMENT]
        or training_result.get("updates_per_arm") != 960
        or training_result.get("total_updates") != 1920
        or training_result.get("endpoints_written") != 2
        or training_physical.get("new_endpoint_files_statted") != 2
        or training_physical.get("new_endpoint_files_hashed_by_collector") != 0
    ):
        raise EvaluationBundleError("accepted paired training changed")
    metadata_names = (
        "fresh-normalized-depth-metadata.json",
        "fresh-direct-map-metadata.json",
    )
    metadata = [values[name] for name in metadata_names]
    endpoint_stats = training_physical.get("endpoint_stat_identities")
    if not isinstance(endpoint_stats, list) or len(endpoint_stats) != 2:
        raise EvaluationBundleError("endpoint stat identities changed")
    checkpoints: list[dict[str, Any]] = []
    target_model = values["accepted-target-model-manifest.json"]
    for index, (label, arm, row) in enumerate(
        zip(LABELS, (CONTROL, TREATMENT), metadata, strict=True)
    ):
        endpoint = training_result["arm_results"][arm]["endpoint"]
        if (
            row.get("schema")
            != "qwen-granite-fresh-map-initialization-training-endpoint/v1"
            or row.get("label") != label
            or row.get("arm") != arm
            or row.get("step") != 960
            or row.get("checkpoint") != endpoint.get("checkpoint")
            or endpoint.get("checkpoint_stat_identity") != endpoint_stats[index]
            or not same(
                endpoint.get("metadata"),
                binding(files[metadata_names[index]], Path(metadata_names[index])),
            )
            or training_result["arm_results"][arm].get("model_before") != target_model
        ):
            raise EvaluationBundleError("accepted endpoint metadata changed")
        checkpoints.append(dict(endpoint["checkpoint"]))
    if (
        proposal_review.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or proposal_review.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or proposal_review.get("approved") is not True
        or not same(
            proposal_review.get("proposal"),
            binding(files["proposal.md"], Path("proposal.md")),
        )
        or proposal_review.get("payload_created") is not False
        or proposal_review.get("gpu_launched") is not False
        or proposal_review.get("quality_certified") is not False
    ):
        raise EvaluationBundleError("proposal review changed")
    anchors = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-checkpoint-stat-anchors/v1",
        "training_physical_closure_sha256": hashlib.sha256(
            files["training-physical-closure.json"]
        ).hexdigest(),
        "historical_files_hashed": 0,
        "files": endpoint_stats,
        **FLAGS,
    }
    payloads = dict(files)
    payloads["checkpoint-stat-identities.json"] = (
        json.dumps(anchors, indent=2, sort_keys=True) + "\n"
    ).encode()
    helpers = dict(historical["helpers"])
    helpers["exact_map_initializer"] = _staged(payloads, "exact_map_initializer.py")
    config: dict[str, Any] = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helpers,
        "data": _staged(payloads, "data.json"),
        "data_acceptance": _staged(payloads, "data-acceptance.json"),
        "capture_acceptance": _staged(payloads, "capture-acceptance.json"),
        "capture_result": _staged(payloads, "capture-result.json"),
        "capture_physical_closure": _staged(payloads, "capture-physical-closure.json"),
        "source_manifest": _staged(payloads, "source-manifest.json"),
        "training_acceptance": _staged(payloads, "training-acceptance.json"),
        "training_result": _staged(payloads, "training-result.json"),
        "training_physical_closure": _staged(
            payloads, "training-physical-closure.json"
        ),
        f"{LABELS[0]}_checkpoint": checkpoints[0],
        f"{LABELS[0]}_metadata": _staged(payloads, metadata_names[0]),
        f"{LABELS[1]}_checkpoint": checkpoints[1],
        f"{LABELS[1]}_metadata": _staged(payloads, metadata_names[1]),
        "accepted_target_model_manifest": _staged(
            payloads, "accepted-target-model-manifest.json"
        ),
        "checkpoint_stat_identities": _staged(
            payloads, "checkpoint-stat-identities.json"
        ),
        "comparator": _staged(payloads, "comparator.py"),
        "manifest": historical["manifest"],
        "proposal": _staged(payloads, "proposal.md"),
        "proposal_review": _staged(payloads, "proposal-review.json"),
        "code": {role: _staged(payloads, name) for role, name in CODE.items()},
        "cuda": historical["cuda"],
        "lock": historical["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "models": historical["models"],
        "dimensions": historical["dimensions"],
        "parity": historical["parity"],
        "tensor_budget": {
            "native_reference_cpu_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    if (
        NATIVE_REFERENCE_CPU_BYTES
        > config["tensor_budget"]["native_reference_cpu_bytes_maximum"]
    ):
        raise EvaluationBundleError("native reference RAM projection exceeds cap")
    return config, payloads


def build_payload(files: Mapping[str, bytes]) -> dict[str, Any]:
    config, payloads = build_config(files)
    config_raw = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    payloads = {**payloads, "protocol-gh200-v1.json": config_raw}
    manifest = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-payload/v1",
        "remote_directory": str(REMOTE_CODE),
        "config": binding(config_raw, REMOTE_CODE / "protocol-gh200-v1.json"),
        "files": {
            name: binding(raw, REMOTE_CODE / name)
            for name, raw in sorted(payloads.items())
        },
        "contains_tensors": False,
        "training_acceptance_required": True,
        "capture_acceptance_required": True,
        **FLAGS,
    }
    return {"config": config, "files": payloads, "manifest": manifest}
