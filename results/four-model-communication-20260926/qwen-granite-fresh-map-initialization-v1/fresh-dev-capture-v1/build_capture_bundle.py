"""Prepare the metadata-only fresh DEV64 source-capture producer payload."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
from types import ModuleType
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
TRAINING = STUDY / "matched-training-v1"
GENERALIZATION = CAMPAIGN / "qwen-granite-generalization-v1"
HELPER_ROOT = GENERALIZATION / "upload-v1"
FIT_CONFIG = GENERALIZATION / "protocol-gh200-v1.json"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/fresh-dev-capture-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
RUNTIME_SHA256 = "8a36b6761dea7eb3a3586ce9c22191f1f2caf554e5a19ad3300156449d9c1a7d"
FIT_CONFIG_SHA256 = "b4fdc2dbc898dd73f3b434c4d4c35764ef68ca442cb6d7229008b9bfe7e5418e"
HELPERS = (
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
TRAINING_FILES = {
    "training-config.json": TRAINING / "protocol-gh200-v1.json",
    "training-independent-acceptance-v1.json": TRAINING
    / "training-independent-acceptance-v1.json",
    "training-result-v1.json": TRAINING / "training-result-v1.json",
    "training-physical-closure-v1.json": TRAINING / "training-physical-closure-v1.json",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class BuildError(RuntimeError):
    pass


def _identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_mode,
    )


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class Snapshots:
    def __init__(self) -> None:
        self._values: dict[Path, tuple[bytes, tuple[int, int, int, int, int]]] = {}

    def get(self, path: Path, expected: str | None = None) -> bytes:
        if path not in self._values:
            try:
                descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            except OSError as error:
                raise BuildError(f"missing regular prerequisite: {path}") from error
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode):
                    raise BuildError("regular prerequisite required")
                chunks: list[bytes] = []
                while chunk := os.read(descriptor, 1 << 20):
                    chunks.append(chunk)
                after = os.fstat(descriptor)
            finally:
                os.close(descriptor)
            current = path.lstat()
            raw = b"".join(chunks)
            if (
                _identity(before) != _identity(after)
                or _identity(after) != _identity(current)
                or len(raw) != after.st_size
            ):
                raise BuildError("prerequisite changed during read")
            self._values[path] = raw, _identity(after)
        raw = self._values[path][0]
        if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
            raise BuildError(f"pinned prerequisite changed: {path.name}")
        return raw

    def revalidate(self) -> None:
        for path, (_, expected) in self._values.items():
            if _identity(path.lstat()) != expected:
                raise BuildError(f"prerequisite changed after validation: {path}")


def _object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise BuildError(label + " must be an object")
    return value


def _same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and set(left) == {"path", "bytes", "sha256"}
        and set(right) == {"path", "bytes", "sha256"}
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise BuildError(label + " flags changed")


def _module(path: Path, raw: bytes, name: str) -> ModuleType:
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    if spec is None:
        raise BuildError("module specification failed")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _validate_cohort(
    cases: Mapping[str, Any],
    accepted: Mapping[str, Any],
    cases_binding: Mapping[str, Any],
) -> tuple[int, int, int, str]:
    _false_flags(cases, "cohort")
    _false_flags(accepted, "cohort acceptance")
    rows, ordered = cases.get("validation_cases"), cases.get("validation_ids")
    if (
        cases.get("schema") != "qwen-granite-fresh-map-initialization-cases/v1"
        or not isinstance(rows, list)
        or not isinstance(ordered, list)
        or len(rows) != 64
        or len(ordered) != 64
        or len(set(ordered)) != 64
        or {str(row.get("id")) for row in rows} != set(ordered)
        or len({row.get("article_sha256") for row in rows}) != 64
        or accepted.get("schema")
        != "qwen-granite-fresh-map-initialization-cohort-independent-acceptance/v1"
        or accepted.get("verdict") != "ACCEPT_FROZEN_OUTCOME_BLIND_DEV64"
        or accepted.get("approved") is not True
        or accepted.get("reviewed_by") != "/root/local_probe_review"
        or accepted.get("cases") != 64
        or accepted.get("fresh_dev") is not True
        or accepted.get("frozen_before_screen_results") is not True
        or not _same(accepted.get("cohort"), cases_binding)
    ):
        raise BuildError("frozen fresh-map cohort changed")
    for bucket in ("approximately-256", "approximately-512"):
        for quartile in ("q1", "q2", "q3", "q4"):
            if (
                sum(
                    row.get("prefix_bucket") == bucket
                    and row.get("granite_prefix_quantile_stratum") == quartile
                    for row in rows
                )
                != 8
            ):
                raise BuildError("frozen fresh-map cohort balance changed")
    tokens = sum(int(row["render_checks"]["qwen3"]["prefix_tokens"]) for row in rows)
    raw_bytes = tokens * 36 * 2048 * 4
    serialized = math.ceil(raw_bytes * 1.10) + 64 * (2 << 20)
    order = cases.get("validation_order_sha256")
    if (
        cases.get("source_prefix_tokens_total") != tokens
        or cases.get("projected_source_capture_raw_bytes") != raw_bytes
        or cases.get("storage_projection", {}).get("source_serialized_bytes_maximum")
        != serialized
        or not isinstance(order, str)
        or len(order) != 64
        or cases.get("tensor_values_read") is not False
        or cases.get("model_forward_performed") is not False
        or cases.get("gpu_used") is not False
    ):
        raise BuildError("frozen fresh-map cohort capacity changed")
    return tokens, raw_bytes, serialized, order


def _validate_proposal(
    proposal: bytes, review: Mapping[str, Any], proposal_binding: Mapping[str, Any]
) -> None:
    if (
        hashlib.sha256(proposal).hexdigest()
        != "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759"
        or review.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or review.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/direct_map_init"
        or review.get("payload_created") is not False
        or review.get("gpu_launched") is not False
        or not _same(review.get("proposal"), proposal_binding)
    ):
        raise BuildError("prospective fresh-map proposal review changed")


def _validate_training(
    config_binding: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    result: Mapping[str, Any],
    result_binding: Mapping[str, Any],
    physical: Mapping[str, Any],
    physical_binding: Mapping[str, Any],
) -> None:
    for label, value in (
        ("training acceptance", acceptance),
        ("training result", result),
        ("training physical closure", physical),
    ):
        _false_flags(value, label)
    arms = [
        "fresh_normalized_depth",
        "fresh_evaluated_direct_primary_monotone_2ff7d727",
    ]
    arm_results = result.get("arm_results")
    endpoint_stats = physical.get("endpoint_stat_identities")
    if (
        acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
        or acceptance.get("approved") is not True
        or acceptance.get("reviewed_by") != "/root/local_probe_review"
        or not _same(acceptance.get("config"), config_binding)
        or not _same(acceptance.get("result"), result_binding)
        or not _same(acceptance.get("physical_closure"), physical_binding)
        or acceptance.get("metadata_files") != 39
        or acceptance.get("historical_tensor_files_statted") != 992
        or acceptance.get("historical_tensor_files_hashed") != 0
        or acceptance.get("endpoints_written") != 2
        or acceptance.get("total_updates") != 1920
        or acceptance.get("strict_zero_cleanup") is not True
        or set(acceptance.get("raw_response", {})) != {"path", "bytes", "sha256"}
        or set(acceptance.get("collector", {})) != {"path", "bytes", "sha256"}
        or result.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-result/v1"
        or result.get("arms") != arms
        or result.get("updates_per_arm") != 960
        or result.get("total_updates") != 1920
        or result.get("endpoints_written") != 2
        or result.get("new_endpoint_hashes") != 2
        or result.get("historical_tensor_files_hashed") != 0
        or result.get("teacher_use_cache") is not False
        or result.get("native_prefix_content_used") is not False
        or result.get("cache_mse_computed") is not False
        or result.get("strict_zero_initialization_cleanup") is not True
        or result.get("strict_zero_arm_cleanups") != 2
        or not isinstance(arm_results, Mapping)
        or set(arm_results) != set(arms)
        or physical.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE"
        or not _same(physical.get("config"), config_binding)
        or not isinstance(endpoint_stats, list)
        or len(endpoint_stats) != 2
        or physical.get("historical_tensor_files_statted") != 992
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("new_endpoint_files_statted") != 2
        or physical.get("new_endpoint_files_hashed_by_collector") != 0
        or physical.get("producer_endpoint_hash_receipts") != 2
        or physical.get("tensor_files_transported") != 0
        or physical.get("contains_tensors") is not False
    ):
        raise BuildError("paired training is not independently accepted")
    expected_stats = []
    for arm in arms:
        value = arm_results[arm]
        endpoint = value.get("endpoint", {})
        checkpoint = endpoint.get("checkpoint", {})
        if (
            value.get("updates") != 960
            or value.get("optimizer_steps") != 960
            or value.get("strict_zero_cleanup") is not True
            or not str(checkpoint.get("path", "")).endswith(
                f"/{arm}/adapter-endpoint-{arm}-00960.pt"
            )
        ):
            raise BuildError("paired training endpoint changed")
        expected_stats.append(endpoint.get("checkpoint_stat_identity"))
    if expected_stats != endpoint_stats:
        raise BuildError("paired training endpoint identity changed")


def prepare_payload() -> tuple[dict[str, Any], dict[str, bytes], Snapshots]:
    """Return reviewed in-memory config/payloads; never write or archive files."""
    snapshots = Snapshots()
    proposal_path = STUDY / "PROPOSAL.md"
    proposal_review_path = STUDY / "proposal-independent-review-v1.json"
    cases_path = STUDY / "cohort-v1/data-v1/cases-v1.json"
    cohort_acceptance_path = STUDY / "cohort-v1/cohort-independent-acceptance-v1.json"
    proposal = snapshots.get(proposal_path)
    proposal_review_raw = snapshots.get(proposal_review_path)
    cases_raw = snapshots.get(cases_path)
    cohort_acceptance_raw = snapshots.get(cohort_acceptance_path)
    proposal_review = _object(proposal_review_raw, "proposal review")
    cases = _object(cases_raw, "cohort")
    cohort_acceptance = _object(cohort_acceptance_raw, "cohort acceptance")
    proposal_binding = binding(proposal, proposal_path.resolve())
    cases_binding = binding(cases_raw, cases_path.resolve())
    _validate_proposal(proposal, proposal_review, proposal_binding)
    tokens, raw_bytes, serialized, _ = _validate_cohort(
        cases, cohort_acceptance, cases_binding
    )

    training_raw = {name: snapshots.get(path) for name, path in TRAINING_FILES.items()}
    _object(training_raw["training-config.json"], "training config")
    training_acceptance = _object(
        training_raw["training-independent-acceptance-v1.json"],
        "training acceptance",
    )
    training_result = _object(
        training_raw["training-result-v1.json"], "training result"
    )
    training_physical = _object(
        training_raw["training-physical-closure-v1.json"],
        "training physical closure",
    )

    runtime_module = _module(
        ROOT / "build_capture_runtime.py",
        snapshots.get(ROOT / "build_capture_runtime.py", RUNTIME_SHA256),
        "reviewed_fresh_map_capture_runtime_builder",
    )
    runtime = runtime_module.build_capture_runtime(
        training_config_sha256=hashlib.sha256(
            training_raw["training-config.json"]
        ).hexdigest(),
        training_acceptance_sha256=hashlib.sha256(
            training_raw["training-independent-acceptance-v1.json"]
        ).hexdigest(),
        training_result_sha256=hashlib.sha256(
            training_raw["training-result-v1.json"]
        ).hexdigest(),
        training_physical_sha256=hashlib.sha256(
            training_raw["training-physical-closure-v1.json"]
        ).hexdigest(),
    )

    payloads: dict[str, bytes] = {
        **runtime,
        "PROPOSAL.md": proposal,
        "proposal-independent-review-v1.json": proposal_review_raw,
        "fresh-dev-cases-v1.json": cases_raw,
        "fresh-dev-independent-acceptance-v1.json": cohort_acceptance_raw,
        **training_raw,
    }
    fit_raw = snapshots.get(FIT_CONFIG, FIT_CONFIG_SHA256)
    fit = _object(fit_raw, "accepted generalization config")
    helper_bindings: dict[str, dict[str, Any]] = {}
    for name in HELPERS:
        raw = snapshots.get(HELPER_ROOT / f"{name}.py")
        expected = fit.get("helpers", {}).get(name)
        if not isinstance(expected, Mapping) or not _same(
            expected, binding(raw, Path(str(expected.get("path", ""))))
        ):
            raise BuildError("accepted helper changed: " + name)
        staged_name = f"{name}.py"
        payloads[staged_name] = raw
        helper_bindings[name] = binding(raw, REMOTE / staged_name)
    manifest_raw = snapshots.get(HELPER_ROOT / "roster-manifest-v1.json")
    if not _same(
        fit.get("manifest"),
        binding(manifest_raw, Path(str(fit.get("manifest", {}).get("path", "")))),
    ):
        raise BuildError("accepted model manifest changed")

    def staged(name: str) -> dict[str, Any]:
        return binding(payloads[name], REMOTE / name)

    config = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helper_bindings,
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "training_acceptance": staged("training-independent-acceptance-v1.json"),
        "training_result": staged("training-result-v1.json"),
        "training_physical_closure": staged("training-physical-closure-v1.json"),
        "manifest": fit["manifest"],
        "proposal": staged("PROPOSAL.md"),
        "proposal_review": staged("proposal-independent-review-v1.json"),
        "training_config": staged("training-config.json"),
        "code": {
            "driver": staged("capture_phase.py"),
            "launcher": staged("launch_capture.py"),
        },
        "cuda": fit["cuda"],
        "lock": fit["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "model": fit["models"]["source"],
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": tokens,
            "total_raw_bytes": raw_bytes,
            "new_source_tokens": tokens,
            "new_raw_bytes": raw_bytes,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": serialized,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    phase = _module(
        Path("capture_phase.py"),
        payloads["capture_phase.py"],
        "fresh_map_source_capture_phase_preflight",
    )
    staged_by_path = {
        str(REMOTE / name): (REMOTE / name, raw) for name, raw in payloads.items()
    }
    staged_by_path[str(Path(fit["manifest"]["path"]))] = (
        Path(str(fit["manifest"]["path"])),
        manifest_raw,
    )
    setattr(
        phase, "snapshot_metadata", lambda record: staged_by_path[str(record["path"])]
    )
    try:
        phase.validate_config(config)
        loaded = phase.load_inputs(config)
    except BaseException as error:
        raise BuildError("derived producer rejected reviewed metadata") from error
    if loaded["ordered_ids"] != cases["validation_ids"]:
        raise BuildError("producer fresh DEV order changed")
    _validate_training(
        staged("training-config.json"),
        training_acceptance,
        training_result,
        staged("training-result-v1.json"),
        training_physical,
        staged("training-physical-closure-v1.json"),
    )
    expected = {
        "capture_phase.py",
        "launch_capture.py",
        "PROPOSAL.md",
        "proposal-independent-review-v1.json",
        "fresh-dev-cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json",
        *TRAINING_FILES,
        *(f"{name}.py" for name in HELPERS),
    }
    if set(payloads) != expected or len(payloads) != 16:
        raise BuildError("exact pre-protocol producer payload inventory changed")
    snapshots.revalidate()
    return config, payloads, snapshots
