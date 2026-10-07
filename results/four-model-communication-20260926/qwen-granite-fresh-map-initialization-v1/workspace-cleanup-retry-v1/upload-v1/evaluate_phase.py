"""Fresh map-compatible initialization screen for Qwen3 -> Granite.

This stage initializes two fresh adapters from the same accepted TRAIN-only
source/target captures and measures them on the frozen TRAIN32 screen.  It never
writes tensors and never hashes historical tensor files.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import signal
import stat
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

CONFIG_SCHEMA = "qwen-granite-fresh-map-initialization-screen-config/v1"
RESULT_SCHEMA = "qwen-granite-fresh-map-initialization-screen-result/v1"
CPU_SCHEMA = "qwen-granite-fresh-map-initialization-screen-cpu-validation/v1"
WORKER = "gh200"
SEED = 2026100222
TIMEOUT = 600
INNER_TIMEOUT = 480
OUTPUT_ROOT = (
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/"
    "screen-workspace-cleanup-retry-v1/attempt-v1"
)
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
SOURCE_ARTIFACT = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
SOURCE_METADATA_KEYS = {
    "file",
    "shape",
    "dtype",
    "article_sha256",
    "source_model_identity",
    "source_artifact_manifest_sha256",
    "source_geometry",
    "prefix_ids_sha256",
    "source_only_trace",
    "prefill_proof",
    "source_prefill_seconds",
}
TARGET_METADATA_KEYS = {
    "file",
    "shape",
    "dtype",
    "article_sha256",
    "target_geometry",
    "prefix_ids_sha256",
    "source_trace",
    "prefill_proof",
}
SOURCE_PAYLOAD_KEYS = {
    "source",
    "case_id",
    "article_sha256",
    "source_geometry",
    "prefix_ids",
    "prefix_sha256",
    "source_only_trace",
    "prefill_proof",
}
TARGET_PAYLOAD_KEYS = {
    "schema",
    "case_id",
    "article_sha256",
    "target",
    "target_geometry",
    "prefix_ids",
    "source_trace",
    "prefill_proof",
    "target_model_identity",
    "target_artifact_manifest_sha256",
}
ARMS = (
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
LIMITS = {
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}
PARITY = {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64}
BINDING_KEYS = {"path", "bytes", "sha256"}
CODE_KEYS = {"driver", "launcher", "collector"}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "reference_normalization_driver",
    "reference_normalization_config",
    "normalization_acceptance",
    "proposal",
    "proposal_review",
    "measurement_selection",
    "initialization_capture_candidate",
    "initialization_capture_stats",
    "source_capture_metadata",
    "target_capture_metadata",
    "exact_map_initializer",
    "exact_map_initializer_review",
    "cache_error_metrics",
    "cache_error_metrics_review",
    "normalization_summary",
    "normalization_summary_review",
    "screen_summary",
    "screen_summary_review",
    "resource_projection",
    "resource_projection_review",
    "code",
    "cuda",
    "lock",
    "limits",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}
PROPOSAL_SHA256 = "5890b84c99221e567396f51ac9f245aecf51a075f6391cce77e914c041102759"
PROPOSAL_REVIEW_SHA256 = (
    "80ae41985e98ed4b5fcdafc55354ddabf5fbefc153029c568a66f750936ec01e"
)
NORMALIZATION_ACCEPTANCE_SHA256 = (
    "cc64eafa741c44b57577fc8cb32443ba417b1e8a2440cce80f9d4e5413ecbf5f"
)
CAPTURE_CANDIDATE_SHA256 = (
    "323401ec0a5d2776401915371210a86b019949317ff3f075cba76957234121bb"
)
CAPTURE_STATS_SHA256 = (
    "1b29bb96e466894327cf8cf7cbc708067a24715115ad750af8919da046a867c0"
)
SELECTION_SHA256 = "eaba567368f9e483433f78741a4dedbf922afd04afc607e45620b61612dd4eed"
METRICS_SHA256 = "927114cdba9d407e70b21de80f9a76252570519f69a229be4533f68a862d48b1"
METRICS_REVIEW_SHA256 = (
    "04811df5e519f881c2513ed5f771148d83b6165d0f96dc669a505e0cd37b7d28"
)
NORMALIZATION_SUMMARY_SHA256 = (
    "175baa462769897cde7ad48972350c10ff9fde63dc7d17dca4f33f71548d7f62"
)
NORMALIZATION_SUMMARY_REVIEW_SHA256 = (
    "0579eeb56a41b0ddede0476854f7a324c0970d1e2fa050bc7393d60aadb31461"
)
RESOURCE_PROJECTION_SHA256 = (
    "73b6c34cbf953e081dd15ff2e8afea7e2ded5899ad9a1c85eb0be59a4d28c1e2"
)
RESOURCE_PROJECTION_GENERATOR_SHA256 = (
    "7a4767e2f437a61784098f13dcc07057224eecd474a6644c8a727f02299e8ee8"
)
RESOURCE_PROJECTION_REVIEW_SHA256 = (
    "6497b7888259a58a1fa09d04fddb9e1122f2d151b8e61b416ba3216a6ec59fe5"
)
INITIALIZER_SHA256 = "777a0c7a30d859b2ae2ae11e221a417bc1edd8cee1a2d505ad4564e521cff562"
INITIALIZER_REVIEW_SHA256 = (
    "4186f1200e6c98772c99dd67d0cd714cebfa51472015fcdd6a94360d3fa5ecd3"
)
SCREEN_SUMMARY_SHA256 = (
    "1382eb68eebdd1b8e33269c767e776fd0f2188ff9e43dbfd95185e3713e9784c"
)
SCREEN_SUMMARY_REVIEW_SHA256 = (
    "259e5a810f6a26c2ded892bd15fa0b1dd9c5702b3d18ba7feb3d43b5e90855af"
)


class InitializationScreenError(RuntimeError):
    """The fixed initialization-screen contract was not satisfied."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise InitializationScreenError(f"not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ) or len(raw) != before.st_size:
        raise InitializationScreenError(f"file changed while reading: {path}")
    return raw


def stat_identity(path: Path) -> dict[str, Any]:
    row = path.lstat()
    if not stat.S_ISREG(row.st_mode):
        raise InitializationScreenError(f"not a regular file: {path}")
    return {
        "path": str(path),
        "bytes": row.st_size,
        "device": row.st_dev,
        "inode": row.st_ino,
        "mtime_ns": row.st_mtime_ns,
        "mode": row.st_mode,
    }


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def bound_bytes(record: Mapping[str, Any], label: str) -> tuple[Path, bytes]:
    if set(record) != BINDING_KEYS:
        raise InitializationScreenError(f"{label} binding changed")
    path = Path(str(record["path"]))
    raw = read_regular(path)
    if binding(raw, path) != dict(record):
        raise InitializationScreenError(f"{label} bytes changed")
    return path, raw


def load_module(name: str, path: Path, raw: bytes) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def false_flags(record: Mapping[str, Any], label: str) -> None:
    if any(record.get(key) is not False for key in FLAGS):
        raise InitializationScreenError(f"{label} flags changed")


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def write_json(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise InitializationScreenError("short metadata write")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return binding(raw, path)


def append_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise InitializationScreenError("short metadata append")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _run_cleanup_steps(
    primary: BaseException | None,
    steps: Sequence[tuple[str, Callable[[], Any]]],
) -> list[str]:
    failures: list[str] = []
    current = primary
    for label, action in steps:
        try:
            action()
        except BaseException as error:
            detail = f"{label}: {type(error).__name__}: {error}"
            failures.append(detail)
            if current is None:
                current = error
            elif hasattr(current, "add_note"):
                current.add_note(f"secondary cleanup failure: {detail}")
            else:
                notes = list(getattr(current, "cleanup_notes", []))
                notes.append(detail)
                setattr(current, "cleanup_notes", notes)
    if primary is None and current is not None:
        raise current
    return failures


def validate_config(config: Mapping[str, Any], raw: bytes, claimed: str) -> None:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise InitializationScreenError("config schema or keys changed")
    if hashlib.sha256(raw).hexdigest() != claimed:
        raise InitializationScreenError("config SHA changed")
    if (
        config.get("worker_id") != WORKER
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("output_root") != OUTPUT_ROOT
        or config.get("flags") != FLAGS
        or config.get("limits") != LIMITS
        or set(config.get("code", {})) != CODE_KEYS
    ):
        raise InitializationScreenError("fixed config envelope changed")
    bound = TOP_KEYS - {
        "schema",
        "worker_id",
        "seed",
        "code",
        "cuda",
        "lock",
        "limits",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }
    for label in bound:
        if (
            not isinstance(config.get(label), Mapping)
            or set(config[label]) != BINDING_KEYS
        ):
            raise InitializationScreenError(f"{label} binding changed")
    for label, record in config["code"].items():
        if not isinstance(record, Mapping) or set(record) != BINDING_KEYS:
            raise InitializationScreenError(f"code.{label} binding changed")
    if set(config.get("cuda", {})) != {
        "gpu_uuid",
        "device",
        "external_owner_baseline",
        *LIMITS,
    } or (
        config["cuda"].get("device") != "cuda:0"
        or config["cuda"].get("external_owner_baseline") != []
        or any(config["cuda"].get(key) != value for key, value in LIMITS.items())
    ):
        raise InitializationScreenError("CUDA contract changed")


def _validate_capture_contract(
    candidate: Mapping[str, Any],
    stats: Mapping[str, Any],
    source: Mapping[str, Any],
    target: Mapping[str, Any],
) -> dict[str, Any]:
    if (
        candidate.get("schema")
        != "qwen-granite-fresh-map-initialization-capture-prerequisite-candidate/v1"
        or candidate.get("status") != "REQUIRES_CURRENT_REMOTE_STAT_VERIFICATION"
        or candidate.get("current_remote_availability_verified") is not False
        or candidate.get("tensor_values_read") != 0
        or candidate.get("tensor_files_hashed") != 0
        or candidate.get("tensor_files_copied") != 0
        or candidate.get("totals")
        != {
            "source_files": 16,
            "source_bytes": 1900924752,
            "target_files": 16,
            "target_bytes": 2528305488,
            "files": 32,
            "bytes": 4429230240,
        }
    ):
        raise InitializationScreenError("capture prerequisite candidate changed")
    false_flags(candidate, "capture prerequisite candidate")
    contract = candidate.get("initializer_contract")
    pairs = candidate.get("pairs")
    if (
        not isinstance(contract, Mapping)
        or contract.get("case_count") != 16
        or contract.get("ridge") != 0.01
        or contract.get("maximum_tokens") != 16384
        or contract.get("per_document_maximum_tokens") != 1024
        or not isinstance(pairs, list)
        or len(pairs) != 16
    ):
        raise InitializationScreenError("initializer capture contract changed")
    historical = candidate.get("accepted_historical_evidence")
    if (
        not isinstance(historical, Mapping)
        or historical.get("source_capture_metadata", {}).get("sha256")
        != "77876b76c75ebc8ba0667323b539c20ed89263383135c65d54699d2e5c9d26ac"
        or historical.get("target_capture_metadata", {}).get("sha256")
        != "b4d679a79e44fd5cc3308b1f9acc491a77824e2050532f56c6fbb4f75064636f"
    ):
        raise InitializationScreenError("accepted capture ancestry changed")
    if (
        stats.get("schema") != "fresh-map-initialization-capture-stat-inventory/v1"
        or stats.get("candidate_sha256") != CAPTURE_CANDIDATE_SHA256
        or stats.get("count") != 32
        or stats.get("stable_two_brackets") is not True
        or stats.get("current_stat_baseline_only") is not True
        or stats.get("content_reverified_since_historical_acceptance") is not False
        or stats.get("tensor_values_read") != 0
        or stats.get("tensor_files_hashed") != 0
        or stats.get("tensor_files_copied") != 0
    ):
        raise InitializationScreenError("capture stat inventory changed")
    rows = stats.get("files")
    if not isinstance(rows, list) or len(rows) != 32:
        raise InitializationScreenError("capture stat rows changed")
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "path",
            "bytes",
            "device",
            "inode",
            "mtime_ns",
            "mode",
            "case_id",
            "kind",
        }:
            raise InitializationScreenError("capture stat row changed")
        key = (str(row["case_id"]), str(row["kind"]))
        if key in by_key or row["kind"] not in {"source", "target"}:
            raise InitializationScreenError("capture stat identity duplicated")
        by_key[key] = row
    if len({(row["device"], row["inode"]) for row in rows}) != 32:
        raise InitializationScreenError("capture inode inventory changed")
    ordered: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs):
        case_id = pair.get("case_id")
        if pair.get("index") != index or contract["ordered_case_ids"][index] != case_id:
            raise InitializationScreenError("capture order changed")
        source_meta = source.get(case_id)
        target_meta = target.get(case_id)
        if (
            not isinstance(source_meta, Mapping)
            or set(source_meta) != SOURCE_METADATA_KEYS
            or not isinstance(target_meta, Mapping)
            or set(target_meta) != TARGET_METADATA_KEYS
            or source_meta.get("source_model_identity") != SOURCE_IDENTITY
            or source_meta.get("source_artifact_manifest_sha256") != SOURCE_ARTIFACT
        ):
            raise InitializationScreenError("capture metadata join changed")
        for kind, metadata in (("source", source_meta), ("target", target_meta)):
            recorded = pair.get(kind)
            current = by_key.get((case_id, kind))
            if (
                not isinstance(recorded, Mapping)
                or not isinstance(current, Mapping)
                or metadata.get("file", {}).get("path") != recorded.get("path")
                or metadata.get("file", {}).get("bytes") != recorded.get("bytes")
                or metadata.get("file", {}).get("sha256")
                != recorded.get("recorded_sha256")
                or metadata.get("shape") != recorded.get("shape")
                or metadata.get("dtype") != recorded.get("dtype")
                or canonical(
                    metadata.get(
                        "source_geometry" if kind == "source" else "target_geometry"
                    )
                )
                != recorded.get("geometry_sha256")
                or current.get("path") != recorded.get("path")
                or current.get("bytes") != recorded.get("bytes")
                or {
                    **stat_identity(Path(str(current["path"]))),
                    "case_id": current["case_id"],
                    "kind": current["kind"],
                }
                != dict(current)
            ):
                raise InitializationScreenError("capture binding or identity changed")
        if source_meta.get("article_sha256") != target_meta.get(
            "article_sha256"
        ) or source_meta.get("article_sha256") != pair.get("article_sha256"):
            raise InitializationScreenError("capture article join changed")
        ordered.append(
            {
                "case_id": case_id,
                "source_metadata": source_meta,
                "target_metadata": target_meta,
                "source_stat": by_key[(case_id, "source")],
                "target_stat": by_key[(case_id, "target")],
            }
        )
    return {"ordered_pairs": ordered, "stat_rows": rows}


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    snapshots: dict[str, tuple[Path, bytes]] = {}
    bound = TOP_KEYS - {
        "schema",
        "worker_id",
        "seed",
        "code",
        "cuda",
        "lock",
        "limits",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
    }
    for label in bound:
        snapshots[label] = bound_bytes(config[label], label)
    for label, record in config["code"].items():
        snapshots[f"code.{label}"] = bound_bytes(record, f"code.{label}")
    normalization_reference = load_module(
        "fresh_map_screen_reference", *snapshots["reference_normalization_driver"]
    )
    initializer = load_module(
        "fresh_map_exact_initializer", *snapshots["exact_map_initializer"]
    )
    metrics = load_module("fresh_map_screen_metrics", *snapshots["cache_error_metrics"])
    normalization_summary = load_module(
        "fresh_map_normalization_summary", *snapshots["normalization_summary"]
    )
    summary = load_module("fresh_map_screen_summary", *snapshots["screen_summary"])
    reference_config = json.loads(snapshots["reference_normalization_config"][1])
    selection = json.loads(snapshots["measurement_selection"][1])
    candidate = json.loads(snapshots["initialization_capture_candidate"][1])
    stats = json.loads(snapshots["initialization_capture_stats"][1])
    source = json.loads(snapshots["source_capture_metadata"][1])
    target = json.loads(snapshots["target_capture_metadata"][1])
    proposal_review = json.loads(snapshots["proposal_review"][1])
    acceptance = json.loads(snapshots["normalization_acceptance"][1])
    projection = json.loads(snapshots["resource_projection"][1])
    projection_review = json.loads(snapshots["resource_projection_review"][1])
    if (
        config["proposal"]["sha256"] != PROPOSAL_SHA256
        or config["proposal_review"]["sha256"] != PROPOSAL_REVIEW_SHA256
        or proposal_review.get("schema")
        != "fresh-map-initialization-proposal-independent-review/v1"
        or proposal_review.get("verdict") != "APPROVE_BOUNDED_PROSPECTIVE_PROPOSAL"
        or proposal_review.get("approved") is not True
        or proposal_review.get("reviewed_by") != "/root/direct_map_init"
        or not same_content(proposal_review.get("proposal"), config["proposal"])
    ):
        raise InitializationScreenError("proposal review changed")
    if (
        config["normalization_acceptance"]["sha256"] != NORMALIZATION_ACCEPTANCE_SHA256
        or acceptance.get("schema")
        != "qwen-granite-input-normalization-diagnostic-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_FIXED_WEIGHT_TRAIN_DIAGNOSTIC_EVIDENCE_NOT_QUALITY"
        or acceptance.get("accepted") is not True
        or acceptance.get("actual_saved_response_independently_replayed") is not True
        or acceptance.get("counts", {}).get("historical_tensor_files_hashed") != 0
    ):
        raise InitializationScreenError("normalization acceptance changed")
    false_flags(acceptance, "normalization acceptance")
    if config["measurement_selection"]["sha256"] != SELECTION_SHA256:
        raise InitializationScreenError("measurement selection changed")
    normalization_validated = normalization_reference.validate_prerequisites(
        reference_config
    )
    runtime_reference = normalization_validated.get("reference")
    runtime_config = normalization_validated.get("reference_config")
    if not isinstance(runtime_config, Mapping) or runtime_reference is None:
        raise InitializationScreenError("normalization runtime chain changed")
    selected = normalization_reference._validate_selection(selection)
    if (
        config["initialization_capture_candidate"]["sha256"] != CAPTURE_CANDIDATE_SHA256
        or config["initialization_capture_stats"]["sha256"] != CAPTURE_STATS_SHA256
    ):
        raise InitializationScreenError("capture evidence binding changed")
    capture = _validate_capture_contract(candidate, stats, source, target)
    init_review = json.loads(snapshots["exact_map_initializer_review"][1])
    if (
        config["exact_map_initializer"]["sha256"] != INITIALIZER_SHA256
        or config["exact_map_initializer_review"]["sha256"] != INITIALIZER_REVIEW_SHA256
        or init_review.get("schema")
        != "qwen-granite-fresh-map-initialization-exact-map-initializer-independent-review/v1"
        or init_review.get("verdict") != "APPROVE_EXACT_MAP_INITIALIZER"
        or init_review.get("approved") is not True
        or init_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(
            init_review.get("initializer"), config["exact_map_initializer"]
        )
        or not isinstance(init_review.get("test"), Mapping)
        or not isinstance(init_review.get("accepted_solver"), Mapping)
        or not isinstance(init_review.get("evaluated_map_binding"), Mapping)
    ):
        raise InitializationScreenError("exact initializer review changed")
    false_flags(init_review, "exact initializer review")
    metrics_review = json.loads(snapshots["cache_error_metrics_review"][1])
    if (
        config["cache_error_metrics"]["sha256"] != METRICS_SHA256
        or config["cache_error_metrics_review"]["sha256"] != METRICS_REVIEW_SHA256
        or metrics_review.get("schema")
        != "qwen-granite-cache-error-decomposition-code-review/v1"
        or metrics_review.get("verdict")
        != "APPROVE_FIXED_E64_CACHE_ERROR_DIAGNOSTIC_CODE"
        or metrics_review.get("approved") is not True
        or not same_content(
            metrics_review.get("files", {}).get("cache_error_metrics.py"),
            config["cache_error_metrics"],
        )
    ):
        raise InitializationScreenError("cache-error metrics review changed")
    false_flags(metrics_review, "cache-error metrics review")
    normalization_summary_review = json.loads(
        snapshots["normalization_summary_review"][1]
    )
    if (
        config["normalization_summary"]["sha256"] != NORMALIZATION_SUMMARY_SHA256
        or config["normalization_summary_review"]["sha256"]
        != NORMALIZATION_SUMMARY_REVIEW_SHA256
        or normalization_summary_review.get("schema")
        != "qwen-granite-input-normalization-summary-review/v1"
        or normalization_summary_review.get("verdict")
        != "APPROVE_FIXED_NORMALIZATION_SUMMARY"
        or normalization_summary_review.get("approved") is not True
        or normalization_summary_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(
            normalization_summary_review.get("summary"),
            config["normalization_summary"],
        )
    ):
        raise InitializationScreenError("normalization summary review changed")
    false_flags(normalization_summary_review, "normalization summary review")
    if (
        config["resource_projection"]["sha256"] != RESOURCE_PROJECTION_SHA256
        or projection.get("schema")
        != "qwen-granite-fresh-initialization-screen-resource-projection/v1"
        or projection.get("initialization_pairs") != 16
        or projection.get("sampled_rows_per_layer") != 7715
        or projection.get("raw_initialization_capture_bytes") != 4429230240
        or projection.get("aligned_source_capture_bytes") != 2275246080
        or projection.get("initialization_gpu_envelope_bytes") != 2735169536
        or projection.get("outer_timeout_seconds") != TIMEOUT
        or projection.get("inner_timeout_seconds") != INNER_TIMEOUT
        or projection.get("allocator_limit_bytes") != LIMITS["allocator_limit_bytes"]
        or projection.get("process_gpu_limit_bytes") != LIMITS["process_ceiling_bytes"]
        or projection.get("host_available_floor_bytes")
        != LIMITS["minimum_host_available_bytes"]
        or projection.get("process_rss_limit_bytes")
        != LIMITS["process_rss_ceiling_bytes"]
        or projection.get("disk_reserve_bytes") != LIMITS["disk_reserve_bytes"]
        or projection.get("projected_process_gpu_bytes")
        > LIMITS["process_ceiling_bytes"]
        or projection.get("projected_process_rss_bytes")
        > LIMITS["process_rss_ceiling_bytes"]
        or projection.get("tensor_values_read") is not False
        or projection.get("historical_tensor_files_hashed") != 0
        or projection.get("new_tensor_files_written") != 0
        or projection.get("gpu_used") is not False
        or projection.get("planning_estimate_only_runtime_caps_enforced") is not True
        or projection.get("phase_order_required")
        != [
            "CPU captures and adapters; CUDA FP64 ridge solve only",
            "Release all initialization captures and temporary tensors; strict-zero CUDA barrier",
            "Load frozen Granite; score two initialized arms",
        ]
    ):
        raise InitializationScreenError("resource projection changed")
    false_flags(projection, "resource projection")
    if (
        config["resource_projection_review"]["sha256"]
        != RESOURCE_PROJECTION_REVIEW_SHA256
        or projection_review.get("schema")
        != "fresh-map-initialization-resource-review/v1"
        or projection_review.get("verdict")
        != "APPROVE_PLANNING_PROJECTION_WITH_ENFORCED_PHASE_BARRIER"
        or projection_review.get("approved") is not True
        or projection_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(
            projection_review.get("projection"), config["resource_projection"]
        )
        or projection_review.get("generator", {}).get("sha256")
        != RESOURCE_PROJECTION_GENERATOR_SHA256
    ):
        raise InitializationScreenError("resource projection review changed")
    false_flags(projection_review, "resource projection review")
    summary_review = json.loads(snapshots["screen_summary_review"][1])
    if (
        config["screen_summary"]["sha256"] != SCREEN_SUMMARY_SHA256
        or config["screen_summary_review"]["sha256"] != SCREEN_SUMMARY_REVIEW_SHA256
        or summary_review.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-summary-review/v1"
        or summary_review.get("verdict") != "APPROVE_FIXED_FRESH_MAP_SCREEN_SUMMARY"
        or summary_review.get("approved") is not True
        or summary_review.get("reviewed_by") != "/root/local_probe_review"
        or not same_content(summary_review.get("summary"), config["screen_summary"])
    ):
        raise InitializationScreenError("screen summary review changed")
    false_flags(summary_review, "screen summary review")
    if (
        runtime_config.get("cuda") != config["cuda"]
        or runtime_config.get("lock") != config["lock"]
        or runtime_config.get("parity") != PARITY
    ):
        raise InitializationScreenError("accepted runtime controls changed")
    return {
        "reference": runtime_reference,
        "reference_config": runtime_config,
        "normalization_reference": normalization_reference,
        "normalization_config": reference_config,
        "initializer": initializer,
        "metrics": metrics,
        "summary_reference": normalization_summary,
        "summary": summary,
        "selection": selection,
        "measurement": selected["measurement"],
        "source_by_id": selected["source_by_id"],
        "capture": capture,
        "snapshots": snapshots,
    }


def cpu_validate(config_path: Path, claimed: str) -> dict[str, Any]:
    raw = read_regular(config_path)
    config = json.loads(raw)
    validate_config(config, raw, claimed)
    validated = validate_prerequisites(config)
    modules = validated["reference"].load_helpers(validated["reference_config"])
    import torch

    if torch.cuda.is_initialized():
        raise InitializationScreenError("CPU validation initialized CUDA")
    _require_empty_cleanup_api(torch, modules["roster_runtime"])
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "initialization_cases_verified": 16,
        "measurement_cases_verified": 32,
        "historical_tensor_files_statted": 97,
        "historical_tensor_files_hashed": 0,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(modules),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def _require_empty_cleanup_api(torch: Any, roster: Any) -> tuple[Any, Any, Any]:
    cleanup = getattr(roster, "_final_cleanup", None)
    clear = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
    synchronize = getattr(getattr(torch, "cuda", None), "synchronize", None)
    if not callable(cleanup) or not callable(clear) or not callable(synchronize):
        raise InitializationScreenError("accepted CUDA cleanup API changed")
    return cleanup, clear, synchronize


def _canonical_empty_cleanup(torch: Any, roster: Any, *, schema: str) -> dict[str, Any]:
    cleanup, _clear, synchronize = _require_empty_cleanup_api(torch, roster)
    synchronize()
    receipt = cleanup(torch, None)
    if (
        not isinstance(receipt, Mapping)
        or set(receipt) != {"allocated_bytes", "reserved_bytes", "strict_zero"}
        or type(receipt.get("allocated_bytes")) is not int
        or receipt["allocated_bytes"] < 0
        or type(receipt.get("reserved_bytes")) is not int
        or receipt["reserved_bytes"] < 0
        or type(receipt.get("strict_zero")) is not bool
        or receipt["strict_zero"]
        != (receipt["allocated_bytes"] == 0 and receipt["reserved_bytes"] == 0)
    ):
        raise InitializationScreenError("accepted CUDA cleanup receipt changed")
    return {"schema": schema, **receipt, **FLAGS}


def _write_empty_cleanup(output: Path, torch: Any, roster: Any) -> None:
    receipt = _canonical_empty_cleanup(
        torch,
        roster,
        schema="qwen-granite-fresh-map-initialization-screen-empty-cleanup/v1",
    )
    write_json(output / "cleanup.json", receipt)
    if receipt["strict_zero"] is not True:
        raise InitializationScreenError("strict-zero cleanup failed")


def _load_statted(path_record: Mapping[str, Any], torch: Any) -> Any:
    physical_keys = {"path", "bytes", "device", "inode", "mtime_ns", "mode"}
    if (
        set(path_record) != {*physical_keys, "case_id", "kind"}
        or not isinstance(path_record.get("case_id"), str)
        or not path_record["case_id"]
        or path_record.get("kind") not in {"source", "target"}
    ):
        raise InitializationScreenError("historical capture stat record changed")
    path = Path(str(path_record["path"]))
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        observed = {
            "path": str(path),
            "bytes": before.st_size,
            "device": before.st_dev,
            "inode": before.st_ino,
            "mtime_ns": before.st_mtime_ns,
            "mode": before.st_mode,
        }
        expected = {key: path_record[key] for key in physical_keys}
        if observed != expected or not stat.S_ISREG(before.st_mode):
            raise InitializationScreenError(
                "historical capture identity changed before load"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ) or stat_identity(path) != observed:
        raise InitializationScreenError(
            "historical capture identity changed during load"
        )
    return payload


def load_initialization_pairs(
    ordered: Sequence[Mapping[str, Any]], rendering: Any, torch: Any
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for row in ordered:
        if (
            row["source_stat"].get("case_id") != row.get("case_id")
            or row["source_stat"].get("kind") != "source"
            or row["target_stat"].get("case_id") != row.get("case_id")
            or row["target_stat"].get("kind") != "target"
        ):
            raise InitializationScreenError("historical capture stat tags changed")
        source_payload = _load_statted(row["source_stat"], torch)
        target_payload = _load_statted(row["target_stat"], torch)
        if not isinstance(source_payload, Mapping) or not isinstance(
            target_payload, Mapping
        ):
            raise InitializationScreenError("historical capture payload changed")
        source: Any = source_payload.get("source")
        target: Any = target_payload.get("target")
        source_meta, target_meta = row["source_metadata"], row["target_metadata"]
        if (
            set(source_payload) != SOURCE_PAYLOAD_KEYS
            or set(target_payload) != TARGET_PAYLOAD_KEYS
            or target_payload.get("schema")
            != "qwen-granite-adapter-fit-target-capture/v1"
            or source_payload.get("case_id") != row["case_id"]
            or target_payload.get("case_id") != row["case_id"]
            or source_payload.get("article_sha256")
            != target_payload.get("article_sha256")
            or source_payload.get("article_sha256") != source_meta.get("article_sha256")
            or target_payload.get("article_sha256") != target_meta.get("article_sha256")
            or source_payload.get("source_geometry")
            != source_meta.get("source_geometry")
            or canonical(source_payload.get("prefix_ids"))
            != source_meta.get("prefix_ids_sha256")
            or source_payload.get("source_only_trace")
            != source_meta.get("source_only_trace")
            or source_payload.get("prefill_proof") != source_meta.get("prefill_proof")
            or not isinstance(source_payload.get("prefix_sha256"), str)
            or len(source_payload["prefix_sha256"]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in source_payload["prefix_sha256"]
            )
            or target_payload.get("target_geometry")
            != target_meta.get("target_geometry")
            or canonical(target_payload.get("prefix_ids"))
            != target_meta.get("prefix_ids_sha256")
            or target_payload.get("source_trace") != target_meta.get("source_trace")
            or target_payload.get("prefill_proof") != target_meta.get("prefill_proof")
            or target_payload.get("target_model_identity") != TARGET_IDENTITY
            or target_payload.get("target_artifact_manifest_sha256") != TARGET_ARTIFACT
            or list(getattr(source, "shape", ())) != source_meta.get("shape")
            or list(getattr(target, "shape", ())) != target_meta.get("shape")
            or list(getattr(source, "shape", ()))[:1] != [36]
            or list(getattr(source, "shape", ()))[-1:] != [2048]
            or list(getattr(target, "shape", ()))[:1] != [40]
            or list(getattr(target, "shape", ()))[-1:] != [2048]
            or str(getattr(source, "dtype", "")) != "torch.float32"
            or str(getattr(target, "dtype", "")) != "torch.float32"
            or bool(source.requires_grad)
            or bool(target.requires_grad)
            or not bool(torch.isfinite(source).all())
            or not bool(torch.isfinite(target).all())
        ):
            raise InitializationScreenError("historical initialization capture changed")
        plan = rendering.alignment_plan(
            source_payload["source_geometry"],
            target_payload["target_geometry"],
            device="cpu",
        )
        dense = plan.to_dense()
        if (
            tuple(getattr(dense, "shape", ()))
            != (int(target.shape[1]), int(source.shape[1]))
            or not bool(getattr(dense, "is_floating_point", lambda: False)())
            or not bool(torch.isfinite(dense).all())
        ):
            raise InitializationScreenError("initialization alignment plan changed")
        aligned = (dense.to(dtype=source.dtype) @ source).detach().float()
        if (
            tuple(aligned.shape) != (36, int(target.shape[1]), 2048)
            or aligned.requires_grad
            or not bool(torch.isfinite(aligned).all())
        ):
            raise InitializationScreenError("initialization alignment changed")
        pairs.append(
            {
                "source": aligned,
                "target": target.detach().float(),
                "case_id": row["case_id"],
            }
        )
    return pairs


def _tensor_digest(value: Any, torch: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + tensor.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def state_manifest(adapter: Any, torch: Any) -> dict[str, Any]:
    rows = []
    for name, value in adapter.state_dict().items():
        rows.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": _tensor_digest(value, torch),
            }
        )
    return {"rows": rows, "sha256": canonical(rows)}


def construct_and_initialize_arms(
    base_class: Any,
    dimensions: Mapping[str, Any],
    initializer: Any,
    pairs: Sequence[Mapping[str, Any]],
    torch: Any,
    evidence: Mapping[str, Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    arms: dict[str, Any] = {}
    pre_route: dict[str, Any] = {}
    post_route: dict[str, Any] = {}
    post_init: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    routes = {
        initializer.NORMALIZED_ARM: initializer.NORMALIZED_DEPTH,
        initializer.DIRECT_ARM: initializer.EVALUATED_DIRECT,
    }
    for arm in ARMS:
        torch.manual_seed(SEED)
        base = base_class(**dimensions).to("cpu", dtype=torch.float32)
        pre_route[arm] = state_manifest(base, torch)
        del base
        torch.manual_seed(SEED)
        sink: dict[str, Any] = {}
        rows_path = evidence[arm]
        mapped_class = initializer.exact_mapped_ridge_adapter_class(
            base_class,
            arm=arm,
            route=routes[arm],
            torch=torch,
            diagnostics_sink=sink,
            evidence_sink=lambda row, path=rows_path: append_json(path, row),
        )
        adapter = mapped_class(**dimensions).to("cpu", dtype=torch.float32)
        post_route[arm] = state_manifest(adapter, torch)
        adapter.initialize(pairs, ridge=0.01, maximum_tokens=16384)
        adapter.eval().requires_grad_(False)
        post_init[arm] = state_manifest(adapter, torch)
        diagnostics[arm] = sink
        arms[arm] = adapter
    if pre_route[ARMS[0]] != pre_route[ARMS[1]]:
        raise InitializationScreenError("fresh pre-route states differ")
    before = {row["name"]: row["sha256"] for row in post_route[ARMS[0]]["rows"]}
    direct = {row["name"]: row["sha256"] for row in post_route[ARMS[1]]["rows"]}
    if {name for name in before if before[name] != direct[name]} != {"selected"}:
        raise InitializationScreenError("route installation changed more than selected")
    allowed = {"decoder", "x_mean", "x_scale", "y_mean", "y_scale"}
    for arm in ARMS:
        routed = {row["name"]: row["sha256"] for row in post_route[arm]["rows"]}
        initialized = {row["name"]: row["sha256"] for row in post_init[arm]["rows"]}
        changed = {name for name in routed if routed[name] != initialized[name]}
        if (
            not changed
            or not changed <= allowed
            or not {"decoder", "x_mean", "x_scale", "y_mean", "y_scale"} <= changed
        ):
            raise InitializationScreenError("initializer state-change domain changed")
    common_names = (
        {row["name"] for row in post_init[ARMS[0]]["rows"]} - allowed - {"selected"}
    )
    left = {row["name"]: row["sha256"] for row in post_init[ARMS[0]]["rows"]}
    right = {row["name"]: row["sha256"] for row in post_init[ARMS[1]]["rows"]}
    if any(left[name] != right[name] for name in common_names):
        raise InitializationScreenError("common fresh state diverged across arms")
    proof = {
        "schema": "qwen-granite-fresh-map-initialization-screen-initialization-proof/v1",
        "arms": list(ARMS),
        "seed": SEED,
        "pre_route": pre_route,
        "post_route": post_route,
        "post_initialization": post_init,
        "diagnostics": diagnostics,
        "pre_route_byte_identical": True,
        "only_selected_changed_at_route": True,
        "common_unfitted_state_identical": True,
        "new_tensor_files_written": 0,
        **FLAGS,
    }
    return arms, proof


def _arm_case(
    *,
    arm: str,
    adapter: Any,
    source: Any,
    plan: Any,
    native: Any,
    native_logits: Any,
    runtime: Any,
    rendered: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    mesh, architectures = modules["mesh_adapter"], modules["mesh_architectures"]
    scoring, runtime_api, controls = (
        modules["continuation_scoring"],
        modules["transfer_runtime"],
        modules["transfer_controls"],
    )
    mapped = mapped_cache = mapped_logits = zero_source = zero_mapped = zero_cache = (
        zero_logits
    ) = None
    try:
        modules["reference"].require_frozen(runtime.model, "target model")
        modules["reference"].require_frozen(adapter, arm)
        with torch.no_grad():
            mapped = mesh.map_content(adapter, source, plan).detach().float()
            if tuple(mapped.shape) != tuple(native.shape) or not bool(
                torch.isfinite(mapped).all()
            ):
                raise InitializationScreenError("mapped content changed")
            metric_rows = modules["cache_error_metrics"].compute_case_metrics(
                mapped, native
            )
            mapped_cache = architectures.content_to_cache(mapped, runtime.model)
            mapped_logits = runtime_api.continuation_logits(
                runtime, rendered, mapped_cache, f"{arm}_mapped"
            )
            mapped_trace = list(runtime.trace)
            mapped_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose=f"{arm}_mapped",
            )
            if not modules["reference"]._trace_cached(
                mapped_trace, f"{arm}_mapped", len(rendered["prefix_ids"])
            ):
                raise InitializationScreenError("mapped path executed a prefix")
            mapped_scores = scoring.score_logits(
                native_logits, mapped_logits, rendered["target_ids"], torch
            )
            zero_source, zero_proof = controls.physical_zero(source, torch)
            zero_mapped = mesh.map_content(adapter, zero_source, plan).detach().float()
            zero_cache = architectures.content_to_cache(zero_mapped, runtime.model)
            zero_logits = runtime_api.continuation_logits(
                runtime, rendered, zero_cache, f"{arm}_physical_zero"
            )
            zero_trace = list(runtime.trace)
            zero_suffix_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose=f"{arm}_physical_zero",
            )
            if not modules["reference"]._trace_cached(
                zero_trace, f"{arm}_physical_zero", len(rendered["prefix_ids"])
            ):
                raise InitializationScreenError("zero path executed a prefix")
            zero_scores = scoring.score_logits(
                native_logits, zero_logits, rendered["target_ids"], torch
            )
        return {
            "arm": arm,
            "metric_rows": metric_rows,
            "mapped": {
                "metrics": mapped_scores,
                "suffix_trace": mapped_trace,
                "suffix_proof": mapped_proof,
            },
            "physical_source_zero": {
                "metrics": zero_scores,
                "control_proof": zero_proof,
                "suffix_trace": zero_trace,
                "suffix_proof": zero_suffix_proof,
            },
            "wrong_source_rerun": False,
            "seeded_control_rerun": False,
            **FLAGS,
        }
    finally:
        mapped = mapped_cache = mapped_logits = zero_source = zero_mapped = (
            zero_cache
        ) = zero_logits = None
        _run_cleanup_steps(sys.exc_info()[1], [("arm gc", gc.collect)])


def measure_case(
    *,
    case: Mapping[str, Any],
    source_record: Mapping[str, Any],
    arms: Mapping[str, Any],
    runtime: Any,
    modules: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    reference, fit, rendering = (
        modules["reference"],
        modules["fit_probe"],
        modules["mesh_rendering"],
    )
    architectures, scoring, runtime_api = (
        modules["mesh_architectures"],
        modules["continuation_scoring"],
        modules["transfer_runtime"],
    )
    rendered = fit._render(runtime, case, rendering)
    native_logits = native_cache = native = cached_logits = source = plan = None
    try:
        with torch.no_grad():
            native_logits = runtime_api.continuation_logits(
                runtime, rendered, purpose="frozen_native_full"
            )
            native_full_trace = list(runtime.trace)
            native_full_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_full",
            )
            native_cache = runtime_api.prefix_cache(
                runtime, rendered, "frozen_native_prefix"
            )
            native_prefix_trace = list(runtime.trace)
            native_prefix_proof = scoring.validate_prefill(
                runtime.trace,
                rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_prefix",
            )
            native = (
                architectures.cache_to_content(native_cache, runtime.model)
                .detach()
                .float()
            )
            cached_logits = runtime_api.continuation_logits(
                runtime, rendered, native_cache, "frozen_native_cached"
            )
            native_cached_trace = list(runtime.trace)
            native_cached_proof = scoring.validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose="frozen_native_cached",
            )
            parity_scores = scoring.score_logits(
                native_logits, cached_logits, rendered["target_ids"], torch
            )
            argmax = int(
                (native_logits.argmax(-1) == cached_logits.argmax(-1)).sum().item()
            )
            parity = {
                "kl": parity_scores["kl_native_to_arm"],
                "nll_delta": parity_scores["nll_delta"],
                "argmax_matches": argmax,
            }
            parity["passed"] = (
                abs(parity["kl"]) <= PARITY["kl_maximum"]
                and abs(parity["nll_delta"]) <= PARITY["nll_delta_maximum"]
                and argmax == 64
            )
            if not parity["passed"]:
                raise InitializationScreenError("native cached parity failed")
            source = source_record["source"].to("cuda:0")
            if bool(source.requires_grad) or not bool(torch.isfinite(source).all()):
                raise InitializationScreenError("measurement source is not frozen")
            plan = rendering.alignment_plan(
                source_record["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            rows = []
            for arm in ARMS:
                adapter = arms[arm].to("cuda:0", dtype=torch.float32)
                try:
                    reference.require_frozen(adapter, arm)
                    rows.append(
                        _arm_case(
                            arm=arm,
                            adapter=adapter,
                            source=source,
                            plan=plan,
                            native=native,
                            native_logits=native_logits,
                            runtime=runtime,
                            rendered=rendered,
                            modules=modules,
                            torch=torch,
                        )
                    )
                finally:
                    _run_cleanup_steps(
                        sys.exc_info()[1],
                        [
                            ("adapter to cpu", lambda: adapter.to("cpu")),
                            ("CUDA synchronize", torch.cuda.synchronize),
                            ("CUDA empty cache", torch.cuda.empty_cache),
                        ],
                    )
        return {
            "case_id": case["id"],
            "article_sha256": case["article_sha256"],
            "bucket": case["prefix_bucket"],
            "native": {
                "full_trace": native_full_trace,
                "full_proof": native_full_proof,
                "prefix_trace": native_prefix_trace,
                "prefix_proof": native_prefix_proof,
                "cached_trace": native_cached_trace,
                "cached_proof": native_cached_proof,
                "parity": parity,
            },
            "arms": rows,
            **FLAGS,
        }
    finally:
        native_logits = native_cache = native = cached_logits = source = plan = None
        gc.collect()


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    raw = read_regular(config_path)
    config = json.loads(raw)
    validate_config(config, raw, claimed)
    validated = validate_prerequisites(config)
    runtime_reference = validated["reference"]
    normalization_reference = validated["normalization_reference"]
    reference_config = validated["reference_config"]
    output.mkdir(parents=False, exist_ok=False)
    started = time.time()
    write_json(
        output / "RUN.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-screen-run/v1",
            "pid": os.getpid(),
            "started_unix": started,
            "config_sha256": claimed,
            "worker_id": WORKER,
        },
    )
    resource_config = dict(reference_config)
    resource_config["output_root"] = config["output_root"]
    resource_config["cuda"] = config["cuda"]
    admission = runtime_reference.resource_snapshot(resource_config, admission=True)
    write_json(
        output / "admission.json",
        {
            "schema": "qwen-granite-fresh-map-initialization-screen-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise InitializationScreenError("CUDA environment changed")
    import torch
    import transformers  # type: ignore[import-not-found]

    modules = runtime_reference.load_helpers(reference_config)
    modules.update(
        {
            "cache_error_metrics": validated["metrics"],
            "reference": normalization_reference,
        }
    )
    resources = output / "resources.jsonl"
    runtime = None
    arms: dict[str, Any] = {}
    roster = modules["roster_runtime"]
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            config["limits"]["allocator_limit_bytes"] / total, 0
        )
        write_json(
            output / "runtime-controls.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-screen-runtime-controls/v1",
                "seed": SEED,
                "deterministic_algorithms": True,
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                **FLAGS,
            },
        )
        append_json(
            resources,
            runtime_reference.resource_row(
                resource_config, torch, "initialization-capture-load-start"
            ),
        )
        pairs = load_initialization_pairs(
            validated["capture"]["ordered_pairs"], modules["mesh_rendering"], torch
        )
        evidence = {
            ARMS[0]: output / "initialization-normalized.jsonl",
            ARMS[1]: output / "initialization-direct.jsonl",
        }
        base_class = modules["mesh_adapter"].PositionAwareAdapter
        arms, init_proof = construct_and_initialize_arms(
            base_class,
            reference_config["dimensions"],
            validated["initializer"],
            pairs,
            torch,
            evidence,
        )
        init_binding = write_json(output / "initialization-proof.json", init_proof)
        pairs = []
        gc.collect()
        initialization_cleanup = _canonical_empty_cleanup(
            torch,
            roster,
            schema="qwen-granite-fresh-map-initialization-screen-initialization-cleanup/v1",
        )
        if initialization_cleanup["strict_zero"] is not True:
            raise InitializationScreenError(
                "initialization CUDA barrier did not reach strict zero"
            )
        initialization_cleanup_binding = write_json(
            output / "initialization-cleanup.json", initialization_cleanup
        )
        append_json(
            resources,
            runtime_reference.resource_row(
                resource_config, torch, "initialization-complete"
            ),
        )
        manifest = runtime_reference.read_bound(reference_config, "manifest")
        target_spec = manifest["models"]["granite"]
        runtime = modules["selected_layer_training"].build_bf16_runtime(
            target_spec,
            torch=torch,
            transformers=transformers,
            rendering=modules["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        model_before = normalization_reference._adapter_manifest(
            runtime.model, modules, torch, roster
        )
        write_json(output / "model-before.json", model_before)
        append_json(
            resources,
            runtime_reference.resource_row(
                resource_config, torch, "target-model-loaded"
            ),
        )
        before = {
            arm: normalization_reference._adapter_manifest(
                adapter, modules, torch, roster
            )
            for arm, adapter in arms.items()
        }
        rows = []
        for index, case in enumerate(validated["measurement"], 1):
            payload = normalization_reference._load_training_source(
                validated["source_by_id"][case["id"]], torch
            )
            row = measure_case(
                case=case,
                source_record=payload,
                arms=arms,
                runtime=runtime,
                modules=modules,
                torch=torch,
            )
            rows.append(row)
            append_json(output / "measurements.jsonl", row)
            payload = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            append_json(
                resources,
                runtime_reference.resource_row(
                    resource_config, torch, f"measurement-{index:02d}"
                ),
            )
        after = {
            arm: normalization_reference._adapter_manifest(
                adapter, modules, torch, roster
            )
            for arm, adapter in arms.items()
        }
        if before != after:
            raise InitializationScreenError("adapter state changed during measurement")
        frozen_binding = write_json(
            output / "adapter-frozen.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-screen-adapters-frozen/v1",
                "before": before,
                "after": after,
                "unchanged": True,
                **FLAGS,
            },
        )
        summary_binding = write_json(
            output / "summary.json",
            validated["summary"].summarize(
                rows, reference=validated["summary_reference"]
            ),
        )
        current_stats = [
            {
                **stat_identity(Path(str(row["path"]))),
                "case_id": row["case_id"],
                "kind": row["kind"],
            }
            for row in validated["capture"]["stat_rows"]
        ]
        if current_stats != validated["capture"]["stat_rows"]:
            raise InitializationScreenError("initialization capture identities changed")
        init_identities = write_json(
            output / "initialization-capture-identities.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-screen-capture-identities/v1",
                "before": validated["capture"]["stat_rows"],
                "after": current_stats,
                "unchanged": True,
                **FLAGS,
            },
        )
        measurement_before = [
            validated["source_by_id"][case["id"]]["stat_identity"]
            for case in validated["measurement"]
        ]
        measurement_after = [
            runtime_reference.stat_identity(Path(str(row["path"])))
            for row in measurement_before
        ]
        if measurement_before != measurement_after:
            raise InitializationScreenError("measurement source identities changed")
        measurement_identities = write_json(
            output / "measurement-source-identities.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-screen-source-identities/v1",
                "before": measurement_before,
                "after": measurement_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        for adapter in arms.values():
            adapter.to("cpu")
        arms = {}
        model_after = normalization_reference._adapter_manifest(
            runtime.model, modules, torch, roster
        )
        if model_before != model_after:
            raise InitializationScreenError("target model changed")
        write_json(output / "model-after.json", model_after)
        append_json(
            resources,
            runtime_reference.resource_row(resource_config, torch, "completed"),
        )
        cleanup = normalization_reference._cleanup(
            torch, roster, runtime, output, modules
        )
        runtime = None
        if cleanup.get("strict_zero") is not True:
            raise InitializationScreenError("strict-zero cleanup failed")
        validate_prerequisites(config)
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "arms": list(ARMS),
            "initialization_cases": 16,
            "measurement_cases": 32,
            "arm_case_executions": 64,
            "measurement_resident_cases_maximum": 1,
            "historical_tensor_files_statted": 97,
            "experiment_tensor_files_statted": 64,
            "historical_tensor_files_hashed": 0,
            "new_tensor_files_written": 0,
            "initialization_proof": init_binding,
            "initialization_cleanup": initialization_cleanup_binding,
            "adapter_frozen": frozen_binding,
            "measurements": binding(
                read_regular(output / "measurements.jsonl"),
                output / "measurements.jsonl",
            ),
            "summary": summary_binding,
            "initialization_capture_identities": init_identities,
            "measurement_source_identities": measurement_identities,
            "resources": binding(read_regular(resources), resources),
            "cleanup": binding(
                read_regular(output / "cleanup.json"), output / "cleanup.json"
            ),
            "wrong_source_rerun": False,
            "seeded_control_rerun": False,
            "quality_comparison_performed": False,
            "strict_zero": True,
            "elapsed_seconds": time.time() - started,
            **FLAGS,
        }
        result_binding = write_json(output / "result.json", result)
        write_json(
            output / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-fresh-map-initialization-screen-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": result_binding,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        cleanup_failures: list[str] = []
        if runtime is not None:
            cleanup_failures.extend(
                _run_cleanup_steps(
                    error,
                    [
                        (
                            "runtime cleanup",
                            lambda: normalization_reference._cleanup(
                                torch, roster, runtime, output, modules
                            ),
                        )
                    ],
                )
            )
            runtime = None
        elif not (output / "cleanup.json").exists():

            def empty_cleanup() -> None:
                _write_empty_cleanup(output, torch, roster)

            cleanup_failures.extend(
                _run_cleanup_steps(error, [("empty CUDA cleanup", empty_cleanup)])
            )
        try:
            write_json(
                output / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    "cleanup_failures": cleanup_failures,
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.validate_only:
        print(
            json.dumps(
                cpu_validate(args.config, args.config_sha256),
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    if str(args.output) != OUTPUT_ROOT + "/run-v1":
        raise InitializationScreenError("output path changed")
    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(
        signal.SIGALRM,
        lambda *_: (_ for _ in ()).throw(TimeoutError("inner deadline exceeded")),
    )
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
