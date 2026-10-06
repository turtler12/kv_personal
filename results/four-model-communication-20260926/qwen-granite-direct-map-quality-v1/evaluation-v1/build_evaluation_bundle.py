"""Build the prospective metadata-only direct-map evaluation bundle in memory."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping, cast

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
HISTORICAL = CAMPAIGN / "qwen-granite-cache-supervision-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/evaluation-v1"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"
CONTROL = "pure_kl_control"
TREATMENT = "direct_primary_monotone"
MAP_SHA256 = "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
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
CODE = {
    "driver": "evaluate_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_evaluation.py",
}
EXTERNAL = {
    "historical_evaluation_config.json",
    "data.json",
    "data-acceptance.json",
    "capture-acceptance.json",
    "capture-result.json",
    "capture-physical-closure.json",
    "source-manifest.json",
    "historical-training-acceptance.json",
    "historical-training-result.json",
    "historical-training-physical-closure.json",
    "training-acceptance.json",
    "training-result.json",
    "training-physical-closure.json",
    "pure-kl-control-metadata.json",
    "direct-map-metadata.json",
    "seeded-untrained-metadata.json",
    "accepted-target-model-manifest.json",
    "proposal.md",
    "proposal-review.json",
    "comparator.py",
    *CODE.values(),
}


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


def false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise EvaluationBundleError(label + " flags changed")


def read_bound(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise EvaluationBundleError("regular file required")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(row: os.stat_result) -> tuple[int, int, int, int]:
        return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise EvaluationBundleError("file changed during snapshot")
    return raw


def file_sources() -> dict[str, Path]:
    training = STUDY / "training-v1"
    capture = STUDY / "capture-v1"
    cohort = STUDY / "cohort-v1"
    historical_training = HISTORICAL / "training-v1"
    historical_evaluation = HISTORICAL / "evaluation-v1"
    return {
        "historical_evaluation_config.json": historical_evaluation
        / "protocol-gh200-v1.json",
        "data.json": cohort / "data-v1/cases-v1.json",
        "data-acceptance.json": cohort / "cohort-independent-acceptance-v1.json",
        "capture-acceptance.json": capture / "capture-independent-acceptance-v1.json",
        "capture-result.json": capture / "retrieved-capture-v1/run-v1/result.json",
        "capture-physical-closure.json": capture / "capture-physical-closure-v1.json",
        "source-manifest.json": capture
        / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "historical-training-acceptance.json": historical_training
        / "training-independent-acceptance-v1.json",
        "historical-training-result.json": historical_training
        / "retrieved-paired-training-v1/run-v1/result.json",
        "historical-training-physical-closure.json": historical_training
        / "paired-training-physical-closure-v1.json",
        "training-acceptance.json": training
        / "training-independent-acceptance-v1.json",
        "training-result.json": training / "collection-v1/metadata/run-v1/result.json",
        "training-physical-closure.json": training
        / "collection-v1/physical-closure.json",
        "pure-kl-control-metadata.json": historical_training
        / "retrieved-paired-training-v1/run-v1/pure_kl_control/adapter-endpoint-pure_kl_control-03456.json",
        "direct-map-metadata.json": training
        / "collection-v1/metadata/run-v1/direct_primary_monotone/adapter-endpoint-direct_primary_monotone-03456.json",
        "seeded-untrained-metadata.json": CAMPAIGN
        / "qwen-granite-coverage-960-v1/training-v1/upload-v1/seeded-control-metadata.json",
        "accepted-target-model-manifest.json": training
        / "collection-v1/metadata/run-v1/direct_primary_monotone/model-before.json",
        "proposal.md": STUDY / "PROPOSAL.md",
        "proposal-review.json": STUDY / "proposal-independent-review-v1.json",
        "comparator.py": ROOT / "compare_direct_map.py",
        **{name: ROOT / name for name in CODE.values()},
    }


def snapshot_sources() -> dict[str, bytes]:
    sources = file_sources()
    missing = sorted(name for name, path in sources.items() if not path.is_file())
    if missing:
        raise EvaluationBundleError(
            "actual accepted training artifacts are required: " + ", ".join(missing)
        )
    return {name: read_bound(path) for name, path in sources.items()}


def _json(files: Mapping[str, bytes], name: str) -> dict[str, Any]:
    raw = files.get(name)
    if raw is None:
        raise EvaluationBundleError("required payload absent: " + name)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise EvaluationBundleError(name + " must be an object")
    return value


def _staged(files: Mapping[str, bytes], name: str) -> dict[str, Any]:
    return binding(files[name], REMOTE_CODE / name)


def _validate_acceptance(
    files: Mapping[str, bytes],
    acceptance: Mapping[str, Any],
    *,
    schema: str,
    verdict: str,
    result_name: str,
    closure_name: str,
) -> None:
    if (
        acceptance.get("schema") != schema
        or acceptance.get("verdict") != verdict
        or acceptance.get("approved") is not True
        or not isinstance(
            acceptance.get("reviewer", acceptance.get("reviewed_by")), str
        )
        or not same(
            acceptance.get("result"), binding(files[result_name], Path(result_name))
        )
        or not same(
            acceptance.get("physical_closure"),
            binding(files[closure_name], Path(closure_name)),
        )
    ):
        raise EvaluationBundleError("independent acceptance changed: " + schema)
    false_flags(acceptance, "independent acceptance")


def build_config(files: Mapping[str, bytes]) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Validate accepted metadata and return a prospective config plus payloads."""

    if set(files) != EXTERNAL:
        missing = sorted(EXTERNAL - set(files))
        extra = sorted(set(files) - EXTERNAL)
        raise EvaluationBundleError(
            f"evaluation payload inventory changed; missing={missing}, extra={extra}"
        )
    values = {name: _json(files, name) for name in files if name.endswith(".json")}
    historical = values["historical_evaluation_config.json"]
    data = values["data.json"]
    cohort = values["data-acceptance.json"]
    capture = values["capture-acceptance.json"]
    capture_result = values["capture-result.json"]
    capture_closure = values["capture-physical-closure.json"]
    source_manifest = values["source-manifest.json"]
    historical_acceptance = values["historical-training-acceptance.json"]
    historical_closure = values["historical-training-physical-closure.json"]
    acceptance = values["training-acceptance.json"]
    result = values["training-result.json"]
    closure = values["training-physical-closure.json"]
    control_metadata = values["pure-kl-control-metadata.json"]
    direct_metadata = values["direct-map-metadata.json"]
    seeded_metadata = values["seeded-untrained-metadata.json"]
    proposal_review = values["proposal-review.json"]
    for name, value in values.items():
        if any(key in value for key in FLAGS):
            false_flags(value, name)
    if (
        data.get("schema") != "qwen-granite-direct-map-quality-cases/v1"
        or len(data.get("validation_cases", [])) != 64
        or cohort.get("schema")
        != "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1"
        or cohort.get("verdict") != "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT"
        or cohort.get("approved") is not True
        or cohort.get("validation_case_count") != 64
        or cohort.get("validation_article_count") != 64
        or not same(cohort.get("data"), binding(files["data.json"], Path("data.json")))
    ):
        raise EvaluationBundleError("accepted DEV64 changed")
    _validate_acceptance(
        files,
        capture,
        schema="qwen-granite-direct-map-quality-source-capture-independent-acceptance/v1",
        verdict="ACCEPT_VALID_DIRECT_MAP_QUALITY_SOURCE_CAPTURE",
        result_name="capture-result.json",
        closure_name="capture-physical-closure.json",
    )
    if (
        capture_result.get("schema")
        != "qwen-granite-direct-map-quality-source-capture-result/v1"
        or capture_result.get("total_cases") != 64
        or capture_result.get("new_cases") != 64
        or capture_result.get("reused_cases") != 0
        or capture_result.get("source_only") is not True
        or capture_result.get("recipient_forward_performed") is not False
        or capture_result.get("dev_continuation_or_target_forward_performed")
        is not False
        or capture_closure.get("schema")
        != "qwen-granite-direct-map-quality-source-capture-physical-closure/v1"
        or capture_closure.get("verdict")
        != "PASS_DIRECT_MAP_QUALITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_closure.get("new_tensor_files_rehashed") != 64
        or capture_closure.get("historical_files_rehashed") != 0
        or source_manifest.get("schema")
        != "qwen-granite-direct-map-quality-source-combined-manifest/v1"
        or source_manifest.get("total_cases") != 64
        or source_manifest.get("dev_cases") != 64
        or source_manifest.get("training_cases") != 0
        or not isinstance(source_manifest.get("records"), list)
        or len(source_manifest["records"]) != 64
    ):
        raise EvaluationBundleError("accepted P64 capture changed")
    _validate_acceptance(
        files,
        acceptance,
        schema="qwen-granite-direct-map-quality-training-independent-acceptance/v1",
        verdict="ACCEPT_VALID_DIRECT_MAP_ONE_ARM_TRAINING",
        result_name="training-result.json",
        closure_name="training-physical-closure.json",
    )
    if (
        historical_acceptance.get("verdict")
        != "ACCEPT_VALID_CACHE_SUPERVISION_PAIRED_TRAINING_PHASE"
        or historical_acceptance.get("approved") is not True
        or not same(
            historical_acceptance.get("result"),
            binding(
                files["historical-training-result.json"],
                Path("historical-training-result.json"),
            ),
        )
        or not same(
            historical_acceptance.get("physical_closure"),
            binding(
                files["historical-training-physical-closure.json"],
                Path("historical-training-physical-closure.json"),
            ),
        )
    ):
        raise EvaluationBundleError("historical control acceptance changed")
    if (
        result.get("schema") != "qwen-granite-direct-map-quality-training-result/v1"
        or result.get("arm") != TREATMENT
        or result.get("updates") != 960
        or result.get("prior_updates") != 2496
        or result.get("cumulative_updates") != 3456
        or result.get("optimizer_steps") != 960
        or result.get("fresh_optimizer") is not True
        or result.get("optimizer_state_resumed") is not False
        or result.get("strict_zero_cleanups") != 1
        or result.get("training_performed") is not True
        or result.get("dev_source_values_loaded") is not False
        or result.get("dev_evaluation_performed") is not False
        or result.get("new_endpoint_files_hashed") != 1
        or result.get("historical_tensor_files_hashed") != 0
        or closure.get("verdict") != "PASS_DIRECT_MAP_ONE_ARM_TRAINING_PHYSICAL_CLOSURE"
        or closure.get("new_endpoint_files_rehashed") != 1
        or closure.get("historical_checkpoint_files_rehashed") != 0
        or closure.get("historical_source_files_rehashed") != 0
        or closure.get("strict_zero_cleanups") != 1
        or direct_metadata.get("schema")
        != "qwen-granite-direct-map-quality-training-checkpoint/v1"
        or direct_metadata.get("label") != "direct_map_endpoint_03456"
        or direct_metadata.get("mapping") != TREATMENT
        or direct_metadata.get("mapping_sha256") != MAP_SHA256
        or direct_metadata.get("seed") != 2026100222
        or not same(
            result.get("endpoint"),
            binding(
                files["direct-map-metadata.json"], Path("direct-map-metadata.json")
            ),
        )
        or closure.get("endpoint") != direct_metadata.get("checkpoint")
    ):
        raise EvaluationBundleError("accepted direct-map endpoint changed")
    control_checkpoint = control_metadata.get("checkpoint")
    direct_checkpoint = direct_metadata.get("checkpoint")
    seeded_checkpoint = historical.get("seeded_untrained_checkpoint")
    if not all(
        isinstance(row, Mapping)
        for row in (control_checkpoint, direct_checkpoint, seeded_checkpoint)
    ):
        raise EvaluationBundleError("checkpoint binding absent")
    control_checkpoint = cast(Mapping[str, Any], control_checkpoint)
    direct_checkpoint = cast(Mapping[str, Any], direct_checkpoint)
    seeded_checkpoint = cast(Mapping[str, Any], seeded_checkpoint)
    historical_control_metadata = historical.get(
        "pure_kl_control_endpoint_03456_metadata"
    )
    if (
        not same(
            historical_control_metadata,
            binding(
                files["pure-kl-control-metadata.json"],
                Path("pure-kl-control-metadata.json"),
            ),
        )
        or historical.get("pure_kl_control_endpoint_03456_checkpoint")
        != control_checkpoint
        or not same(
            historical.get("seeded_untrained_metadata"),
            binding(
                files["seeded-untrained-metadata.json"],
                Path("seeded-untrained-metadata.json"),
            ),
        )
        or seeded_metadata.get("checkpoint") != seeded_checkpoint
    ):
        raise EvaluationBundleError("immutable historical control changed")
    if (
        proposal_review.get("verdict") != "APPROVE_PROSPECTIVE_CPU_PREFLIGHT"
        or proposal_review.get("gpu_authorized_by_this_receipt") is not False
        or not same(
            proposal_review.get("proposal"),
            binding(files["proposal.md"], Path("proposal.md")),
        )
    ):
        raise EvaluationBundleError("proposal review changed")
    physical_files = closure.get("files")
    model_row = (
        physical_files.get(f"run-v1/{TREATMENT}/model-before.json")
        if isinstance(physical_files, Mapping)
        else None
    )
    if not same(
        model_row,
        binding(
            files["accepted-target-model-manifest.json"],
            Path("accepted-target-model-manifest.json"),
        ),
    ):
        raise EvaluationBundleError("accepted target model changed")
    endpoint_stats = [
        historical_closure.get("endpoint_stats", {}).get(CONTROL),
        closure.get("endpoint_stat"),
        historical_closure.get("seeded_control_checkpoint_stat"),
    ]
    checkpoints = [control_checkpoint, direct_checkpoint, seeded_checkpoint]
    if any(
        not isinstance(row, Mapping)
        or row.get("path") != checkpoint.get("path")
        or row.get("bytes") != checkpoint.get("bytes")
        for row, checkpoint in zip(endpoint_stats, checkpoints, strict=True)
    ):
        raise EvaluationBundleError("stat-only checkpoint anchors changed")
    anchors = {
        "schema": "qwen-granite-direct-map-quality-evaluation-checkpoint-stat-anchors/v1",
        "historical_training_physical_closure_sha256": hashlib.sha256(
            files["historical-training-physical-closure.json"]
        ).hexdigest(),
        "training_physical_closure_sha256": hashlib.sha256(
            files["training-physical-closure.json"]
        ).hexdigest(),
        "historical_files_hashed": 0,
        "files": endpoint_stats,
        **FLAGS,
    }
    payloads = dict(files)
    payloads["checkpoint-stat-identities.json"] = (
        json.dumps(anchors, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    config = {
        "schema": "qwen-granite-direct-map-quality-evaluation-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": historical["helpers"],
        "data": _staged(payloads, "data.json"),
        "data_acceptance": _staged(payloads, "data-acceptance.json"),
        "capture_acceptance": _staged(payloads, "capture-acceptance.json"),
        "capture_result": _staged(payloads, "capture-result.json"),
        "capture_physical_closure": _staged(payloads, "capture-physical-closure.json"),
        "source_manifest": _staged(payloads, "source-manifest.json"),
        "historical_training_acceptance": _staged(
            payloads, "historical-training-acceptance.json"
        ),
        "historical_training_result": _staged(
            payloads, "historical-training-result.json"
        ),
        "historical_training_physical_closure": _staged(
            payloads, "historical-training-physical-closure.json"
        ),
        "training_acceptance": _staged(payloads, "training-acceptance.json"),
        "training_result": _staged(payloads, "training-result.json"),
        "training_physical_closure": _staged(
            payloads, "training-physical-closure.json"
        ),
        "pure_kl_control_endpoint_03456_checkpoint": dict(control_checkpoint),
        "pure_kl_control_endpoint_03456_metadata": _staged(
            payloads, "pure-kl-control-metadata.json"
        ),
        "direct_map_endpoint_03456_checkpoint": dict(direct_checkpoint),
        "direct_map_endpoint_03456_metadata": _staged(
            payloads, "direct-map-metadata.json"
        ),
        "seeded_untrained_checkpoint": dict(seeded_checkpoint),
        "seeded_untrained_metadata": _staged(
            payloads, "seeded-untrained-metadata.json"
        ),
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
        "tensor_budget": historical["tensor_budget"],
        "flags": dict(FLAGS),
    }
    return config, payloads


def build_payload(files: Mapping[str, bytes]) -> dict[str, Any]:
    config, payloads = build_config(files)
    config_raw = (
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    payloads = {**payloads, "protocol-gh200-v1.json": config_raw}
    manifest = {
        "schema": "qwen-granite-direct-map-quality-evaluation-payload/v1",
        "remote_directory": str(REMOTE_CODE),
        "config": binding(config_raw, REMOTE_CODE / "protocol-gh200-v1.json"),
        "files": {
            name: binding(raw, REMOTE_CODE / name)
            for name, raw in sorted(payloads.items())
        },
        "contains_tensors": False,
        "training_acceptance_required": True,
        **FLAGS,
    }
    return {"config": config, "files": payloads, "manifest": manifest}
