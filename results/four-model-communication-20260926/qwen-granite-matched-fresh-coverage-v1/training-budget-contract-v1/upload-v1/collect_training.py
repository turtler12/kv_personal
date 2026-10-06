"""Collect training metadata and physically close the single new endpoint."""

from __future__ import annotations

import base64
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_training as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = Path(operate.ROOT)

METADATA_NAMES = {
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
    "run-v1/tensor-inventory.json",
    "run-v1/result.json",
    "run-v1/WORK-COMPLETE.json",
    "run-v1/training/optimizer-state-after-first-update.json",
    "run-v1/training/optimizer-state-final.json",
    "run-v1/training/endpoint-change-proof.json",
    "run-v1/training/starting-checkpoint-identity.json",
    "run-v1/training/seeded-control-identity.json",
    "run-v1/training/updates.jsonl",
    "run-v1/training/summary.json",
    "run-v1/training/adapter-endpoint-02496.json",
    "run-v1/training/ENDPOINT-FROZEN.json",
}
EXPECTED_INSTALL_NAMES = {
    "PLAN.md",
    "accepted-target-model-manifest.json",
    "capture-independent-acceptance-v1.json",
    "capture-physical-closure-v1.json",
    "capture-result.json",
    "cases-v1.json",
    "data-independent-acceptance-v1.json",
    "collect_training.py",
    "launch_training.py",
    "prior-training-acceptance-v1.json",
    "prior-training-physical-closure-v1.json",
    "prior-training-result.json",
    "prospective-inputs-v1.json",
    "prospective-plan-review-v1.json",
    "protocol-gh200-v1.json",
    "seeded-control-manifest.json",
    "seeded-control-metadata.json",
    "source-combined-manifest.json",
    "starting-adapter-manifest.json",
    "starting-checkpoint-metadata.json",
    "training-code-review-v1.json",
    "training-source-manifest-v1.json",
    "training_phase.py",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
CLOSURE_KEYS = {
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
    "dev_source_files_statted",
    "source_stat_identities",
    "source_files_rehashed",
    "starting_checkpoint_statted",
    "starting_checkpoint_stat",
    "starting_checkpoint_rehashed",
    "seeded_control_statted",
    "seeded_control_stat",
    "seeded_control_rehashed",
    "historical_checkpoint_files_rehashed",
    "new_endpoint_files_rehashed",
    "endpoint",
    "endpoint_stat",
    "task_pids_absent",
    "original_lock_released",
    "external_owner_baseline",
    "strict_zero_cleanup",
    "contains_tensors",
    "files",
    *FLAGS,
}
OBJECTIVE = {
    "label": "pure_kl",
    "ce_weight": 0.0,
    "kl_weight": 1.0,
    "normalized_prefix_cache_mse_weight": 0.0,
    "weight_sweep": False,
}
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "external_owner_baseline": [],
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        chunks: list[bytes] = []
        remaining = before.st_size + 1
        while remaining:
            chunk = os.read(descriptor, min(8 << 20, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if (
            not stat.S_ISREG(before.st_mode)
            or identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != before.st_size
        ):
            raise ValueError(f"file changed during read: {path}")
        return raw
    finally:
        os.close(descriptor)


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive(path: Path, raw: bytes) -> None:
    temporary: Path | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        linked = True
        fsync_directory(path.parent)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
            fsync_directory(path.parent)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def decode_remote_payload(
    raw_response: bytes, installed: Mapping[str, str], remote_root: Path
) -> tuple[dict[str, bytes], dict[str, Any]]:
    payload = json.loads(raw_response)
    files = payload.get("files")
    closure = payload.get("closure")
    if (
        not isinstance(files, dict)
        or not isinstance(closure, dict)
        or set(closure) != CLOSURE_KEYS
        or set(files) != METADATA_NAMES
        or set(closure.get("files", {})) != METADATA_NAMES
        or closure.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_MATCHED_FRESH_COVERAGE_TRAINING_PHYSICAL_CLOSURE"
        or closure.get("installed") != dict(installed)
        or closure.get("contains_tensors") is not False
        or closure.get("prehash_metadata_validated") is not True
        or closure.get("source_files_statted") != 960
        or closure.get("dev_source_files_statted") != 0
        or closure.get("source_files_rehashed") != 0
        or closure.get("starting_checkpoint_statted") is not True
        or closure.get("starting_checkpoint_rehashed") is not False
        or closure.get("seeded_control_statted") is not True
        or closure.get("seeded_control_rehashed") is not False
        or closure.get("historical_checkpoint_files_rehashed") != 0
        or closure.get("new_endpoint_files_rehashed") != 1
        or closure.get("strict_zero_cleanup") is not True
        or any(closure.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("metadata transport inventory changed")
    if (
        not isinstance(closure.get("source_stat_identities"), list)
        or len(closure["source_stat_identities"]) != 960
        or closure.get("external_owner_baseline") != []
        or closure.get("original_lock_released") is not True
        or not isinstance(closure.get("task_pids_absent"), list)
        or len(closure["task_pids_absent"]) != 2
        or any(type(pid) is not int or pid <= 0 for pid in closure["task_pids_absent"])
        or len(set(closure["task_pids_absent"])) != 2
    ):
        raise ValueError("physical closure evidence changed")
    remote_attempt = remote_root / "attempt-v1"
    for key, expected_path in {
        "config": remote_root / "code-v1/protocol-gh200-v1.json",
        "result": remote_attempt / "run-v1/result.json",
        "work": remote_attempt / "run-v1/WORK-COMPLETE.json",
        "exit": remote_attempt / "exit.json",
        "endpoint": remote_attempt / "run-v1/training/adapter-endpoint-02496.pt",
    }.items():
        value = closure.get(key)
        if (
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or value.get("path") != str(expected_path)
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
        ):
            raise ValueError("closure binding changed")
    if closure["config"]["sha256"] != installed.get("protocol-gh200-v1.json"):
        raise ValueError("closure config binding changed")
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    source_stats = closure["source_stat_identities"]
    if (
        any(
            not isinstance(value, Mapping)
            or set(value) != stat_keys
            or not isinstance(value.get("path"), str)
            or not value["path"]
            or any(
                type(value.get(key)) is not int or value[key] < 0
                for key in stat_keys - {"path"}
            )
            for value in source_stats
        )
        or len({value["path"] for value in source_stats}) != 960
    ):
        raise ValueError("source stat identities changed")
    for key in ("starting_checkpoint_stat", "seeded_control_stat", "endpoint_stat"):
        value = closure.get(key)
        if (
            not isinstance(value, Mapping)
            or set(value) != stat_keys
            or not isinstance(value.get("path"), str)
            or not value["path"]
            or any(
                type(value.get(field)) is not int or value[field] < 0
                for field in stat_keys - {"path"}
            )
        ):
            raise ValueError("closure stat identity changed")
    if (
        closure["endpoint_stat"]["path"] != closure["endpoint"]["path"]
        or closure["endpoint_stat"]["bytes"] != closure["endpoint"]["bytes"]
    ):
        raise ValueError("endpoint stat binding changed")
    decoded: dict[str, bytes] = {}
    for name, encoded in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or str(relative) != name:
            raise ValueError("metadata path escaped")
        if not isinstance(encoded, str):
            raise ValueError("metadata transport encoding changed")
        raw = base64.b64decode(encoded, validate=True)
        expected = closure["files"].get(name)
        if (
            not isinstance(expected, Mapping)
            or expected.get("path") != str(remote_root / "attempt-v1" / relative)
            or expected.get("bytes") != len(raw)
            or expected.get("sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("metadata transport changed")
        decoded[name] = raw
    for key, name in {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }.items():
        if closure[key] != closure["files"][name]:
            raise ValueError("closure metadata binding changed")
    try:
        endpoint_metadata = json.loads(
            decoded["run-v1/training/adapter-endpoint-02496.json"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("endpoint metadata changed") from error
    if not isinstance(endpoint_metadata, Mapping) or closure[
        "endpoint"
    ] != endpoint_metadata.get("checkpoint"):
        raise ValueError("endpoint closure binding changed")
    return decoded, closure


def rename_directory_exclusive(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    encoded_source = os.fsencode(source)
    encoded_destination = os.fsencode(destination)
    if sys.platform == "darwin":
        result = libc.renamex_np(
            ctypes.c_char_p(encoded_source), ctypes.c_char_p(encoded_destination), 4
        )
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(
            -100,
            ctypes.c_char_p(encoded_source),
            -100,
            ctypes.c_char_p(encoded_destination),
            1,
        )
    else:
        raise RuntimeError("exclusive directory publication is unsupported")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def publish_metadata_tree(
    destination: Path, decoded: Mapping[str, bytes]
) -> tuple[int, int]:
    if destination.exists():
        raise FileExistsError(f"training metadata destination exists: {destination}")
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".training-metadata-")
    )
    published = False
    try:
        for name, raw in decoded.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        for directory in sorted(
            (item for item in staging.rglob("*") if item.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            fsync_directory(directory)
        fsync_directory(staging)
        staged = staging.lstat()
        identity = (staged.st_dev, staged.st_ino)
        rename_directory_exclusive(staging, destination)
        published = True
        fsync_directory(destination.parent)
        observed = destination.lstat()
        if (
            not stat.S_ISDIR(observed.st_mode)
            or (
                observed.st_dev,
                observed.st_ino,
            )
            != identity
        ):
            raise RuntimeError("published training metadata tree was replaced")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def rollback_published_tree(destination: Path, identity: tuple[int, int]) -> None:
    """Remove only the exact directory inode published by this invocation."""
    if not destination.exists():
        return
    marker = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    quarantine = Path(marker.name)
    marker.close()
    quarantine.unlink()
    rename_directory_exclusive(destination, quarantine)
    observed = quarantine.lstat()
    if (observed.st_dev, observed.st_ino) != identity:
        try:
            rename_directory_exclusive(quarantine, destination)
        finally:
            fsync_directory(destination.parent)
        raise RuntimeError("refusing to remove unowned training metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


def same_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and len(left["sha256"]) == 64
        and left.get("sha256") == right.get("sha256")
    )


def validate_endpoint_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    declared: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the one endpoint hash to an unchanged regular-file identity."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or before != after
        or not same_content(declared, observed)
        or before.get("path") != observed.get("path")
        or before.get("bytes") != observed.get("bytes")
    ):
        raise ValueError("endpoint identity changed during closure")
    return dict(after)


def validate_historical_stat_closure(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    accepted: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a historical tensor by stat identity without hashing its bytes."""
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}
    if (
        set(before) != stat_keys
        or set(after) != stat_keys
        or set(accepted) != stat_keys
        or before != accepted
        or after != accepted
    ):
        raise ValueError("historical tensor identity changed")
    return dict(after)


def validate_token_proof(
    row: Mapping[str, Any],
    event: Mapping[str, Any],
    proof: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    cached: bool,
) -> None:
    """Replay the helper's batched digests while binding flat frozen render IDs."""
    consumed = proof.get("consumed_input_ids")
    targets = proof.get("target_ids")
    prefix_count = target.get("prefix_ids", {}).get("count")
    if (
        not isinstance(consumed, list)
        or not isinstance(targets, list)
        or len(targets) != 64
        or any(type(value) is not int or value < 0 for value in [*consumed, *targets])
        or proof.get("target_ids_sha256") != canonical([targets])
        or canonical(targets) != target.get("target_ids", {}).get("sha256")
        or row.get("target_ids_sha256") != canonical(targets)
        or proof.get("input_ids_sha256") != canonical([consumed])
        or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
    ):
        raise ValueError("training token digest changed")
    if cached:
        suffix = consumed
    else:
        if type(prefix_count) is not int or prefix_count <= 0:
            raise ValueError("training prefix contract changed")
        prefix = consumed[:prefix_count]
        suffix = consumed[prefix_count:]
        if (
            canonical(prefix) != target.get("prefix_ids", {}).get("sha256")
            or len(prefix) != prefix_count
        ):
            raise ValueError("training prefix IDs changed")
    if (
        len(suffix) != 64
        or suffix[1:] != targets[:-1]
        or canonical([*suffix, targets[-1]])
        != target.get("continuation_ids", {}).get("sha256")
    ):
        raise ValueError("training continuation IDs changed")


def validate_training_update(
    row: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    required = {
        "objective",
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "loss",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_applied",
        "clip_scale",
        "input_cache_gradient_norm",
        "input_cache_gradient_tensors",
        "scored_tokens",
        "target_ids_sha256",
        "teacher_forward_trace",
        "teacher_full_prefix_proof",
        "mapped_forward_trace",
        "mapped_suffix_only_proof",
        "teacher_forward_calls",
        "mapped_forward_calls",
        "source_mappings",
        "optimizer_updates",
        "source_frozen",
        "recipient_frozen",
    }
    if set(row) != {
        "step",
        "epoch",
        "case_id",
        "phase_update",
        "prior_updates",
        "cumulative_update",
        *required,
        *FLAGS,
    }:
        raise ValueError("training row fields changed")
    if any(row.get(key) is not value for key, value in FLAGS.items()):
        raise ValueError("training row flags changed")
    if (row.get("step"), row.get("epoch"), row.get("case_id")) != (
        expected["step"],
        expected["epoch"],
        expected["case_id"],
    ):
        raise ValueError("training schedule changed")
    if (
        row.get("objective") != OBJECTIVE
        or row.get("phase_update") != expected["step"]
        or row.get("prior_updates") != 1536
        or row.get("cumulative_update") != 1536 + expected["step"]
        or row.get("teacher_forward_calls") != 1
        or row.get("mapped_forward_calls") != 1
        or row.get("source_mappings") != 1
        or row.get("optimizer_updates") != 1
        or row.get("source_frozen") is not True
        or row.get("recipient_frozen") is not True
        or row.get("scored_tokens") != 64
    ):
        raise ValueError("training counters changed")
    numeric = (
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "loss",
        "pre_clip_grad_norm",
        "clip_norm",
        "clip_scale",
        "input_cache_gradient_norm",
    )
    if any(
        isinstance(row.get(key), bool)
        or not isinstance(row.get(key), (int, float))
        or not __import__("math").isfinite(row[key])
        for key in numeric
    ):
        raise ValueError("training numeric evidence changed")
    if row["pre_clip_grad_norm"] <= 0 or row["input_cache_gradient_norm"] <= 0:
        raise ValueError("training gradients changed")
    expected_applied = row["pre_clip_grad_norm"] > 1.0
    expected_scale = min(1.0, 1.0 / row["pre_clip_grad_norm"])
    if (
        row["clip_norm"] != 1.0
        or type(row.get("clip_applied")) is not bool
        or row["clip_applied"] is not expected_applied
        or not __import__("math").isclose(
            row["clip_scale"], expected_scale, rel_tol=1e-7, abs_tol=1e-8
        )
    ):
        raise ValueError("training clip evidence changed")
    if (
        type(row.get("input_cache_gradient_tensors")) is not int
        or row["input_cache_gradient_tensors"] <= 0
    ):
        raise ValueError("training gradient tensor count changed")
    for trace_key, proof_key, cached in (
        ("teacher_forward_trace", "teacher_full_prefix_proof", False),
        ("mapped_forward_trace", "mapped_suffix_only_proof", True),
    ):
        trace = row.get(trace_key)
        proof = row.get(proof_key)
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or not isinstance(proof, Mapping)
        ):
            raise ValueError("training execution evidence changed")
        event = trace[0]
        target = expected.get("render_checks", {}).get("granite")
        if not isinstance(target, Mapping):
            raise ValueError("training frozen render evidence missing")
        trace_keys = {
            "cache_present",
            "cache_seq_length",
            "generated_native_prefix",
            "input_ids_sha256",
            "input_tokens",
            "model_artifacts_sha256",
            "model_id",
            "prefix_tokens_forwarded",
            "process_id",
            "purpose",
            "used_native_prefix",
        }
        proof_keys = {
            "cache_tokens_consumed",
            "consumed_input_ids",
            "execution_kind",
            "input_ids_sha256",
            "input_tokens",
            "prefix_tokens",
            "scored_tokens",
            "target_ids",
            "target_ids_sha256",
        }
        prefix_count = target.get("prefix_ids", {}).get("count")
        if set(event) != trace_keys or set(proof) != proof_keys:
            raise ValueError("training execution evidence fields changed")
        validate_token_proof(row, event, proof, target, cached=cached)
        if (
            event.get("model_id") != "granite"
            or event.get("model_artifacts_sha256")
            != "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
            or event.get("cache_present") is not cached
            or event.get("input_ids_sha256") != proof.get("input_ids_sha256")
            or type(event.get("process_id")) is not int
            or event["process_id"] <= 0
            or proof.get("input_tokens") != len(proof["consumed_input_ids"])
            or event.get("input_tokens") != proof.get("input_tokens")
            or proof.get("prefix_tokens") != prefix_count
            or proof.get("scored_tokens") != 64
        ):
            raise ValueError("training trace changed")
        if cached:
            if (
                proof.get("execution_kind") != "cached_suffix"
                or proof.get("cache_tokens_consumed") != proof.get("prefix_tokens")
                or event.get("cache_seq_length") != prefix_count
                or event.get("generated_native_prefix") is not False
                or event.get("prefix_tokens_forwarded") != 0
                or event.get("purpose") != "pure_kl_coverage_pure_kl_mapped"
                or event.get("used_native_prefix") is not False
            ):
                raise ValueError("mapped suffix proof changed")
        elif (
            proof.get("execution_kind") != "native_full"
            or proof.get("cache_tokens_consumed") != 0
            or event.get("cache_seq_length") != 0
            or event.get("generated_native_prefix") is not True
            or event.get("prefix_tokens_forwarded") != prefix_count
            or event.get("purpose") != "pure_kl_coverage_pure_kl_teacher"
            or event.get("used_native_prefix") is not True
        ):
            raise ValueError("teacher full-prefix proof changed")


def validate_resource_row(row: Mapping[str, Any], child_pid: int) -> None:
    expected = {
        "stage",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    if set(row) != expected:
        raise ValueError("resource row fields changed")
    processes = row.get("processes")
    if not isinstance(processes, list) or any(
        not isinstance(item, Mapping)
        or set(item) != {"pid", "used_bytes"}
        or type(item["pid"]) is not int
        or item["pid"] <= 0
        or type(item["used_bytes"]) is not int
        or item["used_bytes"] < 0
        for item in processes
    ):
        raise ValueError("resource process rows changed")
    if len(processes) != 1 or {item["pid"] for item in processes} != {child_pid}:
        raise ValueError("resource owners changed")
    own = sum(item["used_bytes"] for item in processes if item["pid"] == child_pid)
    if row.get("own_bytes") != own:
        raise ValueError("resource own-bytes changed")
    gpu = row.get("gpu")
    host = row.get("host_memory")
    numeric = (
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "free_disk_bytes",
    )
    if (
        not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or any(type(gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] < CUDA["minimum_free_bytes"]
        or gpu["free_bytes"] > gpu["total_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int for key in host)
        or host["available_bytes"] < 0
        or host["process_rss_bytes"] < 0
        or any(type(row.get(key)) is not int for key in numeric)
        or any(row[key] < 0 for key in numeric)
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or row["free_disk_bytes"] < CUDA["disk_reserve_bytes"]
        or any(row[key] > CUDA["allocator_limit_bytes"] for key in numeric[:-1])
        or own > CUDA["process_ceiling_bytes"]
        or row["allocated_bytes"] > row["reserved_bytes"]
        or row["allocated_bytes"] > row["peak_allocated_bytes"]
        or row["reserved_bytes"] > row["peak_reserved_bytes"]
        or row["peak_allocated_bytes"] > row["peak_reserved_bytes"]
        or not isinstance(row.get("unix"), (int, float))
        or isinstance(row.get("unix"), bool)
        or not __import__("math").isfinite(row["unix"])
        or row["unix"] <= 0
    ):
        raise ValueError("resource process ceiling exceeded")


def validate_admission(row: Mapping[str, Any], minimum_disk_bytes: int) -> None:
    """Validate the empty-owner admission snapshot before any GPU work."""
    if set(row) != {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }:
        raise ValueError("admission fields changed")
    gpu = row.get("gpu")
    host = row.get("host_memory")
    if (
        row.get("schema") != "qwen-granite-matched-fresh-coverage-training-admission/v1"
        or not isinstance(gpu, Mapping)
        or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
        or gpu.get("uuid") != CUDA["gpu_uuid"]
        or any(type(gpu.get(key)) is not int for key in ("free_bytes", "total_bytes"))
        or gpu["total_bytes"] <= 0
        or gpu["free_bytes"] < CUDA["minimum_free_bytes"]
        or gpu["free_bytes"] > gpu["total_bytes"]
        or not isinstance(host, Mapping)
        or set(host) != {"available_bytes", "process_rss_bytes"}
        or any(type(host.get(key)) is not int for key in host)
        or host["available_bytes"] < CUDA["minimum_host_available_bytes"]
        or host["process_rss_bytes"] < 0
        or host["process_rss_bytes"] > CUDA["process_rss_ceiling_bytes"]
        or row.get("processes") != []
        or row.get("own_bytes") != 0
        or type(row.get("free_disk_bytes")) is not int
        or row["free_disk_bytes"] < minimum_disk_bytes
        or not isinstance(row.get("unix"), (int, float))
        or isinstance(row.get("unix"), bool)
        or not __import__("math").isfinite(row["unix"])
        or row["unix"] <= 0
    ):
        raise ValueError("admission capacity changed")


def validate_resource_sequence(
    rows: list[Mapping[str, Any]],
    child_pid: int,
    admission: Mapping[str, Any],
    started_unix: float,
    completed_unix: float,
) -> None:
    """Validate every resource row and its chronology against the run."""
    if not rows:
        raise ValueError("resource rows missing")
    total = admission["gpu"]["total_bytes"]  # type: ignore[index]
    previous = float(admission["unix"])
    if previous < started_unix:
        raise ValueError("admission chronology changed")
    for row in rows:
        validate_resource_row(row, child_pid)
        if row["gpu"]["total_bytes"] != total:  # type: ignore[index]
            raise ValueError("GPU total memory changed")
        current = float(row["unix"])
        if current < previous or current > completed_unix:
            raise ValueError("resource chronology changed")
        previous = current


def validate_training_source_view(
    operative: Mapping[str, Any],
    full_records: list[Mapping[str, Any]],
    train_ids: list[str],
    dev_ids: list[str],
    source_manifest_binding: Mapping[str, Any],
) -> None:
    """Validate the metadata-only TRAIN view without touching any tensor path."""
    by_id = {str(row.get("case_id")): row for row in full_records}
    if len(by_id) != 1024 or len(train_ids) != 960 or len(dev_ids) != 64:
        raise ValueError("source case inventory changed")
    expected = [by_id[case_id] for case_id in train_ids]
    dev = [by_id[case_id] for case_id in dev_ids]
    keys = {
        "schema",
        "source_manifest",
        "records",
        "case_ids",
        "cases",
        "dev_case_ids_excluded",
        "dev_paths_excluded",
        "source_only",
        *FLAGS,
    }
    if (
        set(operative) != keys
        or operative.get("schema")
        != "qwen-granite-matched-fresh-coverage-training-source-manifest/v1"
        or not same_content(
            operative.get("source_manifest", {}), source_manifest_binding
        )
        or operative.get("records") != expected
        or operative.get("case_ids") != train_ids
        or operative.get("cases") != 960
        or operative.get("dev_case_ids_excluded") != dev_ids
        or operative.get("dev_paths_excluded") != [row["file"]["path"] for row in dev]
        or operative.get("source_only") is not True
        or any(row.get("study_split") != "training" for row in expected)
        or any(operative.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("operative TRAIN source manifest changed")
    train_paths = {row["file"]["path"] for row in expected}
    if train_paths & set(operative["dev_paths_excluded"]):
        raise ValueError("DEV source path entered the TRAIN view")


REMOTE_CHECK = r"""
import base64,fcntl,hashlib,json,math,os,pathlib,signal,stat as statmod,subprocess,sys,time
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'; config_path=code/'protocol-gh200-v1.json'
FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
CUDA={'device':'cuda:0','gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}
DIM={'source_layers':36,'source_width':2048,'target_layers':40,'target_width':2048,'rank':256,'residual_rank':64}
def deadline(_s,_f): raise TimeoutError('training physical closure exceeded 600 seconds')
signal.signal(signal.SIGALRM,deadline);signal.alarm(600)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8<<20),b''): h.update(block)
 return h.hexdigest()
def bind(path):
 raw=snapshot(path)
 return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def observe_new(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd);h=hashlib.sha256()
  with os.fdopen(os.dup(fd),'rb') as stream:
   for block in iter(lambda:stream.read(8<<20),b''): h.update(block)
  after=os.fstat(fd);current=path.lstat();identity=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
  if not statmod.S_ISREG(before.st_mode) or identity(before)!=identity(after) or identity(after)!=identity(current): raise RuntimeError('endpoint changed during hash')
  binding={'path':str(path),'bytes':before.st_size,'sha256':h.hexdigest()};physical={'path':str(path),'bytes':before.st_size,'device':before.st_dev,'inode':before.st_ino,'mtime_ns':before.st_mtime_ns}
  return binding,physical
 finally: os.close(fd)
def stat(path):
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd);after=os.fstat(fd);current=path.lstat();identity=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
  if not statmod.S_ISREG(before.st_mode) or identity(before)!=identity(after) or identity(after)!=identity(current): raise RuntimeError('nonregular or changed path: '+str(path))
  return {'path':str(path),'bytes':before.st_size,'device':before.st_dev,'inode':before.st_ino,'mtime_ns':before.st_mtime_ns}
 finally: os.close(fd)
snapshot_cache={}
def snapshot(path):
 key=str(path)
 if key in snapshot_cache:return snapshot_cache[key]
 fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(fd);chunks=[];remaining=before.st_size+1
  while remaining:
   chunk=os.read(fd,min(8<<20,remaining))
   if not chunk: break
   chunks.append(chunk);remaining-=len(chunk)
  raw=b''.join(chunks);after=os.fstat(fd);current=path.lstat();identity=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns)
  if not statmod.S_ISREG(before.st_mode) or identity(before)!=identity(after) or identity(after)!=identity(current) or len(raw)!=before.st_size: raise RuntimeError('file changed during snapshot: '+str(path))
  snapshot_cache[key]=raw;return raw
 finally: os.close(fd)
def read(path):
 value=json.loads(snapshot(path).decode('utf8'))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path): return [json.loads(line) for line in snapshot(path).decode('utf8').splitlines() if line]
def exact(value,keys,label):
 if set(value)!=set(keys): raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(k) is not v for k,v in FLAGS.items()): raise RuntimeError(label+' flags changed')
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def admissionproof(row,minimum_disk):
 exact(row,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
 gpu=row.get('gpu');host=row.get('host_memory')
 if row.get('schema')!='qwen-granite-matched-fresh-coverage-training-admission/v1' or not isinstance(gpu,dict) or set(gpu)!={'uuid','free_bytes','total_bytes'} or gpu.get('uuid')!=CUDA['gpu_uuid'] or any(type(gpu.get(k)) is not int for k in ('free_bytes','total_bytes')) or gpu['total_bytes']<=0 or gpu['free_bytes']<CUDA['minimum_free_bytes'] or gpu['free_bytes']>gpu['total_bytes'] or not isinstance(host,dict) or set(host)!={'available_bytes','process_rss_bytes'} or any(type(host.get(k)) is not int for k in host) or host['available_bytes']<CUDA['minimum_host_available_bytes'] or host['process_rss_bytes']<0 or host['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or row.get('processes')!=[] or row.get('own_bytes')!=0 or type(row.get('free_disk_bytes')) is not int or row['free_disk_bytes']<minimum_disk or not finite(row.get('unix')) or row['unix']<=0: raise RuntimeError('admission changed')
def resourceproof(row,pid,total):
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 gpu=row.get('gpu');host=row.get('host_memory');processes=row.get('processes');memory=('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')
 if type(pid) is not int or pid<=0 or not isinstance(processes,list) or len(processes)!=1 or any(not isinstance(v,dict) or set(v)!={'pid','used_bytes'} or type(v.get('pid')) is not int or v['pid']<=0 or type(v.get('used_bytes')) is not int or v['used_bytes']<0 for v in processes) or processes[0]['pid']!=pid or row.get('own_bytes')!=processes[0]['used_bytes'] or type(row.get('own_bytes')) is not int or row['own_bytes']>CUDA['process_ceiling_bytes']: raise RuntimeError('resource owners changed')
 if not isinstance(gpu,dict) or set(gpu)!={'uuid','free_bytes','total_bytes'} or gpu.get('uuid')!=CUDA['gpu_uuid'] or any(type(gpu.get(k)) is not int for k in ('free_bytes','total_bytes')) or gpu['total_bytes']!=total or total<=0 or gpu['free_bytes']<CUDA['minimum_free_bytes'] or gpu['free_bytes']>total or not isinstance(host,dict) or set(host)!={'available_bytes','process_rss_bytes'} or any(type(host.get(k)) is not int for k in host) or host['available_bytes']<CUDA['minimum_host_available_bytes'] or host['process_rss_bytes']<0 or host['process_rss_bytes']>CUDA['process_rss_ceiling_bytes'] or type(row.get('free_disk_bytes')) is not int or row['free_disk_bytes']<CUDA['disk_reserve_bytes'] or any(type(row.get(k)) is not int or row[k]<0 or row[k]>CUDA['allocator_limit_bytes'] for k in memory) or row['allocated_bytes']>row['reserved_bytes'] or row['allocated_bytes']>row['peak_allocated_bytes'] or row['reserved_bytes']>row['peak_reserved_bytes'] or row['peak_allocated_bytes']>row['peak_reserved_bytes'] or not finite(row.get('unix')) or row['unix']<=0: raise RuntimeError('resource capacity changed')
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def tokenproof(row,event,proof,target,cached):
 consumed=proof.get('consumed_input_ids');targets=proof.get('target_ids');prefix_count=target.get('prefix_ids',{}).get('count')
 if not isinstance(consumed,list) or not isinstance(targets,list) or len(targets)!=64 or any(type(v) is not int or v<0 for v in consumed+targets) or proof.get('target_ids_sha256')!=canonical([targets]) or canonical(targets)!=target.get('target_ids',{}).get('sha256') or row.get('target_ids_sha256')!=canonical(targets) or proof.get('input_ids_sha256')!=canonical([consumed]) or event.get('input_ids_sha256')!=proof.get('input_ids_sha256'): raise RuntimeError('training token digest changed')
 if cached:suffix=consumed
 else:
  if type(prefix_count) is not int or prefix_count<=0: raise RuntimeError('training prefix contract changed')
  prefix_ids=consumed[:prefix_count];suffix=consumed[prefix_count:]
  if len(prefix_ids)!=prefix_count or canonical(prefix_ids)!=target.get('prefix_ids',{}).get('sha256'): raise RuntimeError('training prefix IDs changed')
 if len(suffix)!=64 or suffix[1:]!=targets[:-1] or canonical(suffix+[targets[-1]])!=target.get('continuation_ids',{}).get('sha256'): raise RuntimeError('training continuation IDs changed')
def same(left,right): return isinstance(left,dict) and isinstance(right,dict) and left.get('bytes')==right.get('bytes') and left.get('sha256')==right.get('sha256') and type(left.get('bytes')) is int and isinstance(left.get('sha256'),str) and len(left['sha256'])==64
def check(value,path):
 if value!=bind(path): raise RuntimeError('binding changed: '+str(path))
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label); body={k:value[k] for k in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body): raise RuntimeError(label+' digest changed')
 for row in value['tensors']:
  if set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True or len(row['native_sha256'])!=64: raise RuntimeError(label+' tensor row changed')
installed_raw={}
for name,want in installed.items():
 path=code/name;raw=snapshot(path)
 if hashlib.sha256(raw).hexdigest()!=want: raise RuntimeError('installed file changed: '+name)
 installed_raw[name]=raw
compile(installed_raw['training_phase.py'],str(code/'training_phase.py'),'exec')
config=json.loads(installed_raw['protocol-gh200-v1.json']);config_sha=hashlib.sha256(installed_raw['protocol-gh200-v1.json']).hexdigest()
top={'schema','worker_id','seed','helpers','data','data_acceptance','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_source_manifest','prior_training_acceptance','prior_training_result','prior_training_physical_closure','starting_checkpoint','starting_checkpoint_metadata','starting_adapter_manifest','seeded_control_checkpoint','seeded_control_metadata','seeded_control_manifest','prospective_inputs','accepted_target_model_manifest','manifest','plan','plan_approval','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','models','dimensions','training','tensor_budget','flags'}
if set(config)!=top or config['schema']!='qwen-granite-matched-fresh-coverage-training-config/v1' or config['worker_id']!='gh200' or config['seed']!=2026100222 or config['timeout_seconds']!=3600 or config['inner_timeout_seconds']!=3480 or config['flags']!=FLAGS: raise RuntimeError('config contract changed')
if set(config['helpers'])!={'resource_guard','roster_runtime','mesh_adapter','mesh_architectures','mesh_rendering','continuation_scoring','transfer_runtime','selected_layer_training','objective_switch','train_core','fit_probe'} or set(config['code'])!={'driver','launcher','collector'}: raise RuntimeError('helper/code inventory changed')
if config['cuda']!=CUDA or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451} or config['output_root']!=str(parent): raise RuntimeError('resource contract changed')
training_contract={'updates':960,'epochs':1,'cases':960,'objective':'pure_kl','scored_tokens':64,'prior_updates':1536,'added_updates':960,'cumulative_updates':2496,'optimizer_steps':960,'fresh_optimizer':True,'optimizer_state_resumed':False,'endpoint_label':'fresh_coverage_endpoint_02496'}
if config['models']!={'source':{'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'},'target':{'alias':'granite','identity':'ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b','artifact_manifest_sha256':'696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a','load_dtype':'bfloat16','execution_dtype':'float32'}} or config['dimensions']!=DIM or config['training']!=training_contract or config['tensor_budget']!={'endpoint_bytes_maximum':1<<30,'endpoint_serialized_bytes_maximum':308207968,'source_serialized_bytes_maximum':140397055533,'study_serialized_bytes_maximum':172609310253,'minimum_free_bytes':172609310253,'disk_reserve_bytes':30<<30}: raise RuntimeError('training contract changed')
for key in ('data','data_acceptance','capture_acceptance','capture_result','capture_physical_closure','source_manifest','training_source_manifest','prior_training_acceptance','prior_training_result','prior_training_physical_closure','starting_checkpoint_metadata','starting_adapter_manifest','seeded_control_metadata','seeded_control_manifest','prospective_inputs','accepted_target_model_manifest','manifest','plan','plan_approval',):
 check(config[key],pathlib.Path(config[key]['path']))
for group in ('helpers','code'):
 for value in config[group].values(): check(value,pathlib.Path(value['path']))
dispatch=read(parent/'dispatch.json');monitor=read(parent/'monitor-launch.json');launch=read(parent/'launch.json');end=read(parent/'exit.json');runrow=read(run/'RUN.json');work=read(run/'WORK-COMPLETE.json');result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch');exact(monitor,{*dispatch,'arguments'},'monitor');exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch');exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256','worker_id'},'RUN');exact(work,{'schema','pid','completed_unix','config_sha256','result','flags'},'WORK')
if dispatch['schema']!='qwen-granite-matched-fresh-coverage-training-dispatch/v1' or monitor['schema']!='qwen-granite-matched-fresh-coverage-training-monitor-launch/v1' or work['flags']!=FLAGS or runrow['worker_id']!='gh200' or runrow['schema']!='qwen-granite-matched-fresh-coverage-training-run/v1' or work['schema']!='qwen-granite-matched-fresh-coverage-training-work-complete/v1': raise RuntimeError('terminal schema changed')
if type(launch.get('pid')) is not int or launch['pid']<=0 or type(launch.get('monitor_pid')) is not int or launch['monitor_pid']<=0 or launch['pid']==launch['monitor_pid']: raise RuntimeError('lifecycle PID changed')
if dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=3600 or launch['cublas_workspace_config']!=':4096:8' or any(end.get(k)!=launch.get(k) for k in launch) or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json'): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(v) or v<=0 for v in times) or dispatch['unix']!=monitor['unix'] or dispatch['unix']>launch['started_unix'] or launch['started_unix']>runrow['started_unix'] or runrow['started_unix']>work['completed_unix'] or work['completed_unix']>end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json','cleanup-error-state.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
result_keys={'schema','config_sha256','training_summary','endpoint','endpoint_frozen','optimizer_state_after_first_update','optimizer_state_final','endpoint_change_proof','starting_checkpoint_identity','seeded_control_identity','prior_training_acceptance','prior_training_result','prior_training_physical_closure','prospective_inputs','data','data_acceptance','capture_acceptance','capture_physical_closure','source_manifest','training_source_manifest','tensor_inventory','admission','runtime_controls','resources','model_before','model_after','cleanup','strict_zero','updates','prior_updates','added_updates','cumulative_updates','optimizer_steps','training_performed','evaluation_performed','dev_evaluation_performed','dev_source_values_loaded','operative_source_cases','accepted_source_capture_consumed','fresh_optimizer','optimizer_state_resumed',*FLAGS}
exact(result,result_keys,'result');flags(result,'result')
if result['schema']!='qwen-granite-matched-fresh-coverage-training-result/v1' or result['config_sha256']!=config_sha or result['strict_zero'] is not True or [result[k] for k in ('updates','prior_updates','added_updates','cumulative_updates','optimizer_steps','operative_source_cases')]!=[960,1536,960,2496,960,960] or result['training_performed'] is not True or result['evaluation_performed'] is not False or result['dev_evaluation_performed'] is not False or result['dev_source_values_loaded'] is not False or result['accepted_source_capture_consumed'] is not True or result['fresh_optimizer'] is not True or result['optimizer_state_resumed'] is not False: raise RuntimeError('result changed')
for key in ('prior_training_acceptance','prior_training_result','prior_training_physical_closure','prospective_inputs','data','data_acceptance','capture_acceptance','capture_physical_closure','source_manifest','training_source_manifest'):
 if result[key]!=config[key]: raise RuntimeError(key+' result lineage changed')
bound={'training_summary':'training/summary.json','endpoint':'training/adapter-endpoint-02496.json','endpoint_frozen':'training/ENDPOINT-FROZEN.json','optimizer_state_after_first_update':'training/optimizer-state-after-first-update.json','optimizer_state_final':'training/optimizer-state-final.json','endpoint_change_proof':'training/endpoint-change-proof.json','starting_checkpoint_identity':'training/starting-checkpoint-identity.json','seeded_control_identity':'training/seeded-control-identity.json','tensor_inventory':'tensor-inventory.json','admission':'admission.json','runtime_controls':'runtime-controls.json','resources':'resources.jsonl','model_before':'model-before.json','model_after':'model-after.json','cleanup':'cleanup.json'}
for key,name in bound.items(): check(result[key],run/name)
data=read(pathlib.Path(config['data']['path']));cases=data['training_cases'];dev_cases=data['validation_cases'];order=data['training_order'];indexed={str(row['id']):row for row in cases};dev_ids=[str(row['id']) for row in dev_cases];schedule=[{'step':i,'epoch':1,'case_id':str(row['case_id'])} for i,row in enumerate(order,1)]
if data.get('schema')!='qwen-granite-matched-fresh-coverage-cases/v1' or len(cases)!=960 or len(dev_cases)!=64 or len(order)!=960 or len(indexed)!=960 or len({r['case_id'] for r in schedule})!=960 or set(indexed)!={r['case_id'] for r in schedule} or set(indexed)&set(dev_ids) or any(r.get('study_split')!='training' for r in cases) or any(r.get('study_split')!='candidate_validation' for r in dev_cases) or data.get('training_order_sha256')!='c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32' or canonical(schedule)!='c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32': raise RuntimeError('TRAIN schedule changed')
data_accept=read(pathlib.Path(config['data_acceptance']['path']));approval=read(pathlib.Path(config['plan_approval']['path']));prospective=read(pathlib.Path(config['prospective_inputs']['path']))
if data_accept.get('schema')!='qwen-granite-matched-fresh-coverage-data-independent-acceptance/v1' or data_accept.get('verdict')!='ACCEPT_FROZEN_MATCHED_FRESH_COHORT' or data_accept.get('approved') is not True or not same(data_accept.get('cases'),config['data']) or data_accept.get('cases_count')!=1024 or data_accept.get('training_cases')!=960 or data_accept.get('validation_cases')!=64 or data_accept.get('final_cohort_frozen') is not True or data_accept.get('ordered_case_ids_sha256')!=canonical(dev_ids+[r['case_id'] for r in schedule]): raise RuntimeError('data acceptance changed')
if approval.get('schema')!='qwen-granite-matched-fresh-coverage-prospective-plan-review/v1' or approval.get('verdict')!='APPROVE_FIXED_MATCHED_FRESH_COVERAGE_PLAN' or approval.get('approved') is not True or not same(approval.get('plan'),config['plan']) or not same(approval.get('prospective_inputs'),config['prospective_inputs']): raise RuntimeError('plan approval changed')
fixed=prospective.get('fixed_training',{})
if prospective.get('schema')!='qwen-granite-matched-fresh-coverage-prospective-inputs/v1' or prospective.get('state')!='PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED' or fixed.get('updates')!=960 or fixed.get('cases')!=960 or fixed.get('epochs')!=1 or fixed.get('runtime_seed')!=2026100222 or fixed.get('mapping')!='normalized_depth' or fixed.get('objective')!='pure_kl' or fixed.get('scored_tokens')!=64 or fixed.get('fresh_optimizer') is not True or fixed.get('optimizer_state_resumed') is not False or fixed.get('save_only_final_endpoint') is not True or fixed.get('optimizer')!={'name':'AdamW','lr':1e-5,'betas':[0.9,0.999],'eps':1e-6,'weight_decay':0.01,'clip_norm':1.0,'foreach':False} or any(prospective.get(k) is not False for k in ('data_selected','tensor_values_read','model_forward_performed','gpu_used','network_used')): raise RuntimeError('prospective training contract changed')
for label,value in (('data acceptance',data_accept),('plan approval',approval),('prospective inputs',prospective)): flags(value,label)
capture=read(pathlib.Path(config['capture_result']['path']));capture_accept=read(pathlib.Path(config['capture_acceptance']['path']));capture_physical=read(pathlib.Path(config['capture_physical_closure']['path']));source_manifest=read(pathlib.Path(config['source_manifest']['path']))
if capture.get('schema')!='qwen-granite-matched-fresh-coverage-source-capture-result/v1' or capture.get('training_cases')!=960 or capture.get('dev_cases')!=64 or capture.get('combined_manifest',{}).get('sha256')!=config['source_manifest']['sha256'] or capture.get('dev_continuation_or_target_forward_performed') is not False or capture.get('recipient_forward_performed') is not False or capture_accept.get('schema')!='qwen-granite-matched-fresh-coverage-source-capture-independent-acceptance/v1' or capture_accept.get('verdict')!='ACCEPT_VALID_MATCHED_FRESH_SOURCE_CAPTURE_PHASE' or capture_accept.get('approved') is not True or capture_accept.get('config_sha256')!=capture.get('config_sha256') or capture_accept.get('result',{}).get('sha256')!=config['capture_result']['sha256'] or capture_accept.get('physical_closure',{}).get('sha256')!=config['capture_physical_closure']['sha256'] or capture_physical.get('schema')!='qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1' or capture_physical.get('verdict')!='PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE' or capture_physical.get('config',{}).get('sha256')!=capture.get('config_sha256') or capture_physical.get('result',{}).get('sha256')!=config['capture_result']['sha256'] or capture_physical.get('new_tensor_files_rehashed')!=1024 or capture_physical.get('historical_tensor_files_rehashed')!=0 or capture_physical.get('strict_zero_cleanup') is not True or source_manifest.get('schema')!='qwen-granite-matched-fresh-coverage-source-combined-manifest/v1' or source_manifest.get('total_cases')!=1024 or source_manifest.get('training_cases')!=960 or source_manifest.get('dev_cases')!=64 or len(source_manifest.get('records',[]))!=1024 or capture_physical.get('new_tensor_bindings')!=[r.get('file') for r in source_manifest['records']]: raise RuntimeError('accepted source lineage changed')
for label,value in (('capture result',capture),('capture acceptance',capture_accept),('capture physical closure',capture_physical)): flags(value,label)
operative=read(pathlib.Path(config['training_source_manifest']['path']));full_by_id={str(r.get('case_id')):r for r in source_manifest['records']};expected_records=[full_by_id[r['case_id']] for r in schedule];dev_records=[full_by_id[c] for c in dev_ids]
if [r.get('case_id') for r in source_manifest['records']]!=dev_ids+[r['case_id'] for r in schedule]: raise RuntimeError('full capture order changed')
operative_keys={'schema','source_manifest','records','case_ids','cases','dev_case_ids_excluded','dev_paths_excluded','source_only',*FLAGS}
if set(operative)!=operative_keys or operative.get('schema')!='qwen-granite-matched-fresh-coverage-training-source-manifest/v1' or not same(operative.get('source_manifest'),config['source_manifest']) or operative.get('records')!=expected_records or operative.get('case_ids')!=[r['case_id'] for r in schedule] or operative.get('cases')!=960 or operative.get('dev_case_ids_excluded')!=dev_ids or operative.get('dev_paths_excluded')!=[r['file']['path'] for r in dev_records] or operative.get('source_only') is not True or any(r.get('study_split')!='training' or r.get('provenance')!='matched_fresh_new_source_capture' for r in expected_records): raise RuntimeError('operative TRAIN source manifest changed')
flags(operative,'operative source manifest');source_rows={str(r['case_id']):r for r in operative['records']};dev_paths=set(operative['dev_paths_excluded'])
if set(source_rows)!=set(indexed) or {r['file']['path'] for r in operative['records']}&dev_paths: raise RuntimeError('TRAIN capture inventory changed')
prior_accept=read(pathlib.Path(config['prior_training_acceptance']['path']));prior_result=read(pathlib.Path(config['prior_training_result']['path']));prior_physical=read(pathlib.Path(config['prior_training_physical_closure']['path']));start_meta=read(pathlib.Path(config['starting_checkpoint_metadata']['path']));start_manifest=read(pathlib.Path(config['starting_adapter_manifest']['path']));seed_meta=read(pathlib.Path(config['seeded_control_metadata']['path']));seed_manifest=read(pathlib.Path(config['seeded_control_manifest']['path']));accepted_target=read(pathlib.Path(config['accepted_target_model_manifest']['path']))
if prior_accept.get('schema')!='qwen-granite-coverage-960-training-independent-acceptance/v1' or prior_accept.get('verdict')!='ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE' or prior_accept.get('approved') is not True or prior_accept.get('config_sha256')!=prior_result.get('config_sha256') or not same(prior_accept.get('result'),config['prior_training_result']) or not same(prior_accept.get('physical_closure'),config['prior_training_physical_closure']) or prior_result.get('schema')!='qwen-granite-coverage-960-training-result/v1' or prior_result.get('training_performed') is not True or prior_result.get('dev_evaluation_performed') is not False or prior_result.get('cumulative_updates')!=1536 or prior_physical.get('schema')!='qwen-granite-coverage-960-training-physical-closure/v1' or prior_physical.get('verdict')!='PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE' or prior_physical.get('result',{}).get('sha256')!=config['prior_training_result']['sha256'] or prior_physical.get('config',{}).get('sha256')!=prior_result.get('config_sha256') or prior_physical.get('strict_zero_cleanup') is not True or prior_physical.get('new_endpoint_files_rehashed')!=1 or prior_physical.get('historical_checkpoint_files_rehashed')!=0 or prior_physical.get('endpoint')!=config['starting_checkpoint']: raise RuntimeError('accepted prior coverage endpoint lineage changed')
for label,value in (('prior training acceptance',prior_accept),('prior training result',prior_result),('prior training physical closure',prior_physical)): flags(value,label)
accepted_start_stat=prior_physical.get('endpoint_stat');accepted_seed_stat=prior_physical.get('seeded_control_stat')
stat_keys={'path','bytes','device','inode','mtime_ns'}
if not isinstance(accepted_start_stat,dict) or set(accepted_start_stat)!=stat_keys or accepted_start_stat.get('path')!=config['starting_checkpoint']['path'] or accepted_start_stat.get('bytes')!=config['starting_checkpoint']['bytes'] or not isinstance(accepted_seed_stat,dict) or set(accepted_seed_stat)!=stat_keys or accepted_seed_stat.get('path')!=config['seeded_control_checkpoint']['path'] or accepted_seed_stat.get('bytes')!=config['seeded_control_checkpoint']['bytes']: raise RuntimeError('accepted checkpoint stat identity changed')
if start_meta.get('schema')!='qwen-granite-coverage-960-training-checkpoint/v1' or start_meta.get('label')!='endpoint-01536' or start_meta.get('step')!=1536 or [start_meta.get(k) for k in ('prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[576,960,1536,960] or start_meta.get('fresh_optimizer') is not True or start_meta.get('optimizer_state_resumed') is not False or start_meta.get('objective')!='pure_kl' or start_meta.get('seed')!=2026100222 or start_meta.get('checkpoint')!=config['starting_checkpoint'] or start_meta.get('adapter_manifest')!=start_manifest or seed_meta.get('schema')!='qwen-granite-adapter-fit-checkpoint/v1' or seed_meta.get('label')!='seeded-untrained' or seed_meta.get('step')!=0 or seed_meta.get('checkpoint')!=config['seeded_control_checkpoint'] or seed_meta.get('adapter_manifest')!=seed_manifest or start_meta.get('dimensions')!=DIM or seed_meta.get('dimensions')!=DIM or start_meta.get('mapping')!='normalized_depth' or seed_meta.get('mapping')!='normalized_depth' or config['starting_checkpoint'].get('sha256')!='c93b2718ce7fe98ff2cfaaccff768fb31ab316e6dd058bd376b1e128f6c4e27f': raise RuntimeError('starting checkpoint lineage changed')
manifest(start_manifest,'starting adapter manifest');manifest(seed_manifest,'seeded adapter manifest');manifest(accepted_target,'accepted target model')
if not same(prior_result.get('model_before'),config['accepted_target_model_manifest']): raise RuntimeError('accepted target model binding changed')
updates=lines(run/'training/updates.jsonl');summary=read(run/'training/summary.json');optimizer=read(run/'training/optimizer-state-after-first-update.json');optimizer_final=read(run/'training/optimizer-state-final.json');endpoint=read(run/'training/adapter-endpoint-02496.json');change=read(run/'training/endpoint-change-proof.json');identity=read(run/'training/starting-checkpoint-identity.json');seed_identity=read(run/'training/seeded-control-identity.json');tensor_inventory=read(run/'tensor-inventory.json');frozen=read(run/'training/ENDPOINT-FROZEN.json')
if len(updates)!=960 or [(r.get('step'),r.get('epoch'),r.get('case_id')) for r in updates]!=[(r['step'],r['epoch'],r['case_id']) for r in schedule]: raise RuntimeError('training schedule evidence changed')
required={'objective','ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_applied','clip_scale','input_cache_gradient_norm','input_cache_gradient_tensors','scored_tokens','target_ids_sha256','teacher_forward_trace','teacher_full_prefix_proof','mapped_forward_trace','mapped_suffix_only_proof','teacher_forward_calls','mapped_forward_calls','source_mappings','optimizer_updates','source_frozen','recipient_frozen'}
for expected,row in zip(schedule,updates):
 flags(row,'training row')
 if set(row)!={'step','epoch','case_id','phase_update','prior_updates','cumulative_update',*required,*FLAGS} or row['phase_update']!=expected['step'] or row['prior_updates']!=1536 or row['cumulative_update']!=1536+expected['step'] or row['objective']!={'label':'pure_kl','ce_weight':0.0,'kl_weight':1.0,'normalized_prefix_cache_mse_weight':0.0,'weight_sweep':False} or row['teacher_forward_calls']!=1 or row['mapped_forward_calls']!=1 or row['source_mappings']!=1 or row['optimizer_updates']!=1 or row['source_frozen'] is not True or row['recipient_frozen'] is not True or row['scored_tokens']!=64: raise RuntimeError('training evidence changed')
 if any(not finite(row[k]) for k in ('ce','kl_native_to_mapped','normalized_prefix_cache_mse','loss','pre_clip_grad_norm','clip_norm','clip_scale','input_cache_gradient_norm')) or row['pre_clip_grad_norm']<=0 or row['input_cache_gradient_norm']<=0 or type(row['input_cache_gradient_tensors']) is not int or row['input_cache_gradient_tensors']<=0: raise RuntimeError('training numerical evidence changed')
 applied=row.get('clip_applied');expected_scale=min(1.0,1.0/row['pre_clip_grad_norm'])
 if row.get('clip_norm')!=1.0 or type(applied) is not bool or applied is not (row['pre_clip_grad_norm']>1.0) or not math.isclose(row.get('clip_scale'),expected_scale,rel_tol=1e-7,abs_tol=1e-8): raise RuntimeError('training clip evidence changed')
 case=indexed[row['case_id']];target=case['render_checks']['granite'];prefix=target['prefix_ids']['count']
 for tkey,pkey,cached in (('teacher_forward_trace','teacher_full_prefix_proof',False),('mapped_forward_trace','mapped_suffix_only_proof',True)):
  trace=row[tkey];proof=row[pkey]
  if not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict): raise RuntimeError('training trace missing')
  event=trace[0]
  exact(event,{'cache_present','cache_seq_length','generated_native_prefix','input_ids_sha256','input_tokens','model_artifacts_sha256','model_id','prefix_tokens_forwarded','process_id','purpose','used_native_prefix'},'training trace')
  exact(proof,{'cache_tokens_consumed','consumed_input_ids','execution_kind','input_ids_sha256','input_tokens','prefix_tokens','scored_tokens','target_ids','target_ids_sha256'},'training proof')
  tokenproof(row,event,proof,target,cached)
  if row.get('target_ids_sha256')!=target['target_ids']['sha256'] or event.get('model_id')!='granite' or event.get('model_artifacts_sha256')!='696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a' or event.get('process_id')!=launch['pid'] or event.get('purpose')!=('pure_kl_coverage_pure_kl_mapped' if cached else 'pure_kl_coverage_pure_kl_teacher') or event.get('cache_present') is not cached or event.get('input_ids_sha256')!=proof.get('input_ids_sha256') or proof.get('input_tokens')!=len(proof.get('consumed_input_ids')) or event.get('input_tokens')!=proof.get('input_tokens') or proof.get('prefix_tokens')!=prefix or proof.get('scored_tokens')!=64 or canonical(proof.get('target_ids'))!=target['target_ids']['sha256'] or proof.get('target_ids_sha256')!=canonical([proof.get('target_ids')]): raise RuntimeError('training trace changed')
  if cached:
   if proof.get('execution_kind')!='cached_suffix' or proof.get('cache_tokens_consumed')!=prefix or event.get('cache_seq_length')!=prefix or event.get('generated_native_prefix') is not False or event.get('prefix_tokens_forwarded')!=0 or event.get('used_native_prefix') is not False: raise RuntimeError('mapped suffix proof changed')
  elif proof.get('execution_kind')!='native_full' or proof.get('cache_tokens_consumed')!=0 or event.get('cache_seq_length')!=0 or event.get('generated_native_prefix') is not True or event.get('prefix_tokens_forwarded')!=prefix or event.get('used_native_prefix') is not True: raise RuntimeError('teacher full proof changed')
for label,value,step in (('optimizer step1',optimizer,1),('optimizer final',optimizer_final,960)):
 exact(value,{'schema','parameters','expected_step','rows','group',*FLAGS},label);flags(value,label)
 expected_optimizer=[(r['name'],r['shape']) for r in start_manifest['tensors']]
 if value['schema']!='qwen-granite-matched-fresh-coverage-optimizer-state/v1' or value['expected_step']!=step or value['parameters']!=len(value['rows']) or value['parameters']<=0 or len({r.get('name') for r in value['rows']})!=value['parameters'] or any(set(r)!={'name','shape','step'} or r['step']!=float(step) or not isinstance(r['shape'],list) or not r['shape'] or any(type(d) is not int or d<=0 for d in r['shape']) for r in value['rows']) or [(r['name'],r['shape']) for r in value['rows']]!=expected_optimizer or value['group']!={'lr':1e-5,'eps':1e-6,'weight_decay':0.01,'foreach':False,'betas':[0.9,0.999]}: raise RuntimeError(label+' changed')
if [(r['name'],r['shape']) for r in optimizer['rows']]!=[(r['name'],r['shape']) for r in optimizer_final['rows']]: raise RuntimeError('optimizer parameter inventory changed')
exact(summary,{'schema','updates','epochs','cases','objective','schedule_sha256','updates_file','training_seconds','fresh_optimizer','optimizer_state_resumed','prior_updates','added_updates','cumulative_updates','optimizer_steps','starting_checkpoint',*FLAGS},'summary');flags(summary,'summary')
if summary['schema']!='qwen-granite-matched-fresh-coverage-training-summary/v1' or [summary[k] for k in ('updates','epochs','cases','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[960,1,960,1536,960,2496,960] or summary['objective']!='pure_kl' or summary['schedule_sha256']!=canonical(schedule) or summary['updates_file']!=bind(run/'training/updates.jsonl') or not finite(summary['training_seconds']) or summary['training_seconds']<=0 or summary['fresh_optimizer'] is not True or summary['optimizer_state_resumed'] is not False or summary['starting_checkpoint']!=config['starting_checkpoint']: raise RuntimeError('training summary changed')
exact(endpoint,{'schema','label','step','prior_updates','added_updates','cumulative_updates','optimizer_steps','fresh_optimizer','optimizer_state_resumed','dimensions','mapping','seed','objective','checkpoint','adapter_manifest',*FLAGS},'endpoint');flags(endpoint,'endpoint')
if endpoint['schema']!='qwen-granite-matched-fresh-coverage-training-checkpoint/v1' or endpoint['label']!='fresh_coverage_endpoint_02496' or [endpoint[k] for k in ('step','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[2496,1536,960,2496,960] or endpoint['fresh_optimizer'] is not True or endpoint['optimizer_state_resumed'] is not False or endpoint['dimensions']!=DIM or endpoint['mapping']!='normalized_depth' or endpoint['seed']!=2026100222 or endpoint['objective']!='pure_kl': raise RuntimeError('endpoint metadata changed')
manifest(endpoint['adapter_manifest'],'endpoint adapter manifest')
if [(r['name'],r['shape'],r['count'],r['dtype']) for r in endpoint['adapter_manifest']['tensors']]!=[(r['name'],r['shape'],r['count'],r['dtype']) for r in start_manifest['tensors']]: raise RuntimeError('endpoint adapter inventory changed')
exact(change,{'schema','starting_manifest_sha256','endpoint_manifest_sha256','tensor_count','changed_tensors',*FLAGS},'endpoint change');flags(change,'endpoint change')
if change['schema']!='qwen-granite-matched-fresh-coverage-training-endpoint-change-proof/v1' or change['starting_manifest_sha256']!=start_manifest['manifest_sha256'] or change['endpoint_manifest_sha256']!=endpoint['adapter_manifest']['manifest_sha256'] or change['tensor_count']!=endpoint['adapter_manifest']['tensor_count'] or type(change['changed_tensors']) is not int or change['changed_tensors']<=0 or change['changed_tensors']>change['tensor_count']: raise RuntimeError('endpoint change proof changed')
expected_changed=sum(a['native_sha256']!=b['native_sha256'] for a,b in zip(start_manifest['tensors'],endpoint['adapter_manifest']['tensors']))
if change['changed_tensors']!=expected_changed: raise RuntimeError('endpoint change arithmetic changed')
exact(identity,{'schema','binding','accepted','before','after','unchanged',*FLAGS},'starting identity');flags(identity,'starting identity')
if identity['schema']!='qwen-granite-matched-fresh-coverage-starting-checkpoint-identity/v1' or identity['binding']!=config['starting_checkpoint'] or identity['accepted']!=accepted_start_stat or identity['before']!=accepted_start_stat or identity['after']!=accepted_start_stat or identity['unchanged'] is not True: raise RuntimeError('starting checkpoint identity changed')
exact(seed_identity,{'schema','binding','accepted','before','after','adapter_manifest','unchanged',*FLAGS},'seeded identity');flags(seed_identity,'seeded identity')
if seed_identity['schema']!='qwen-granite-matched-fresh-coverage-seeded-control-identity/v1' or seed_identity['binding']!=config['seeded_control_checkpoint'] or seed_identity['accepted']!=accepted_seed_stat or seed_identity['before']!=accepted_seed_stat or seed_identity['after']!=accepted_seed_stat or seed_identity['adapter_manifest']!=seed_manifest or seed_identity['unchanged'] is not True: raise RuntimeError('seeded control identity changed')
exact(tensor_inventory,{'schema','records','new_tensor_files','historical_tensor_files_hashed',*FLAGS},'tensor inventory');flags(tensor_inventory,'tensor inventory')
if tensor_inventory['schema']!='qwen-granite-matched-fresh-coverage-training-tensor-inventory/v1' or tensor_inventory['records']!=[endpoint['checkpoint']] or tensor_inventory['new_tensor_files']!=1 or tensor_inventory['historical_tensor_files_hashed']!=0: raise RuntimeError('tensor inventory changed')
exact(frozen,{'schema','endpoint','training_summary','endpoint_change_proof','final_optimizer_state','starting_checkpoint_identity','seeded_control_identity','updates','prior_updates','added_updates','cumulative_updates','optimizer_steps','fresh_optimizer','optimizer_state_resumed','evaluation_observed',*FLAGS},'freeze');flags(frozen,'freeze')
if frozen['schema']!='qwen-granite-matched-fresh-coverage-training-endpoint-frozen/v1' or frozen['endpoint']!=bind(run/'training/adapter-endpoint-02496.json') or frozen['training_summary']!=bind(run/'training/summary.json') or frozen['endpoint_change_proof']!=bind(run/'training/endpoint-change-proof.json') or frozen['final_optimizer_state']!=bind(run/'training/optimizer-state-final.json') or frozen['starting_checkpoint_identity']!=bind(run/'training/starting-checkpoint-identity.json') or frozen['seeded_control_identity']!=bind(run/'training/seeded-control-identity.json') or [frozen[k] for k in ('updates','prior_updates','added_updates','cumulative_updates','optimizer_steps')]!=[960,1536,960,2496,960] or frozen['fresh_optimizer'] is not True or frozen['optimizer_state_resumed'] is not False or frozen['evaluation_observed'] is not False: raise RuntimeError('endpoint freeze changed')
before=read(run/'model-before.json');after=read(run/'model-after.json');manifest(before,'model before');manifest(after,'model after')
if before!=after or before!=accepted_target: raise RuntimeError('Granite model changed')
cleanup=read(run/'cleanup.json');exact(cleanup,{'allocated_bytes','reserved_bytes','strict_zero'},'cleanup')
if cleanup!={'allocated_bytes':0,'reserved_bytes':0,'strict_zero':True}: raise RuntimeError('cleanup changed')
controls=read(run/'runtime-controls.json');flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_visible_devices','cublas_workspace_config','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes',*FLAGS},'runtime controls')
if controls['schema']!='qwen-granite-matched-fresh-coverage-training-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_visible_devices']!=CUDA['gpu_uuid'] or controls['cublas_workspace_config']!=':4096:8' or controls['deterministic_algorithms'] is not True or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=CUDA['allocator_limit_bytes']: raise RuntimeError('runtime controls changed')
admission=read(run/'admission.json')
admissionproof(admission,config['tensor_budget']['minimum_free_bytes'])
resources=lines(run/'resources.jsonl');stages=['target-model-loaded',*[f'update-{i}-before-barrier' for i in range(1,961)],'completed']
if [r.get('stage') for r in resources]!=stages: raise RuntimeError('resource stages changed')
previous=admission['unix'];total=admission['gpu']['total_bytes']
if previous<runrow['started_unix']: raise RuntimeError('admission chronology changed')
for row in resources:
 resourceproof(row,launch['pid'],total)
 if row['unix']<previous or row['unix']>work['completed_unix']: raise RuntimeError('resource chronology changed')
 previous=row['unix']
pids={launch['pid'],launch['monitor_pid']}
if any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 lock_identity=os.fstat(lock.fileno())
 if (lock_identity.st_dev,lock_identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock identity changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==CUDA['gpu_uuid']}
if gpu_owners!=set(CUDA['external_owner_baseline']): raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
tensor_paths=[]
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix=='.pt': tensor_paths.append(path)
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent));raw=snapshot(path);metadata[name]=base64.b64encode(raw).decode('ascii');metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/model-before.json','run-v1/model-after.json','run-v1/cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/training/optimizer-state-after-first-update.json','run-v1/training/optimizer-state-final.json','run-v1/training/endpoint-change-proof.json','run-v1/training/starting-checkpoint-identity.json','run-v1/training/seeded-control-identity.json','run-v1/training/updates.jsonl','run-v1/training/summary.json','run-v1/training/adapter-endpoint-02496.json','run-v1/training/ENDPOINT-FROZEN.json'}
if tensor_paths!=[run/'training/adapter-endpoint-02496.pt'] or set(metadata)!=expected or sum(v['bytes'] for v in metadata_bindings.values())>256*1024*1024: raise RuntimeError('output inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
source_stats=[]
for case_id in [r['case_id'] for r in schedule]:
 row=source_rows[case_id];path=pathlib.Path(row['file']['path']);observed=stat(path)
 if str(path) in dev_paths or observed!=row['stat_identity']: raise RuntimeError('source capture stat changed')
 source_stats.append(observed)
init_path=pathlib.Path(config['starting_checkpoint']['path']);init_stat=stat(init_path)
if init_stat!=accepted_start_stat or identity['accepted']!=init_stat or identity['before']!=init_stat or identity['after']!=init_stat: raise RuntimeError('starting checkpoint stat changed')
seed_path=pathlib.Path(config['seeded_control_checkpoint']['path']);seed_stat=stat(seed_path)
if seed_stat!=accepted_seed_stat or seed_identity['accepted']!=seed_stat or seed_identity['before']!=seed_stat or seed_identity['after']!=seed_stat: raise RuntimeError('seeded control stat changed')
endpoint_path=run/'training/adapter-endpoint-02496.pt'
if endpoint_path.is_symlink() or not endpoint_path.is_file() or endpoint_path.parent!=run/'training': raise RuntimeError('endpoint path changed')
endpoint_stat_before=stat(endpoint_path)
endpoint_binding,endpoint_stat_after=observe_new(endpoint_path)
if endpoint_stat_before!=endpoint_stat_after or endpoint_binding!=endpoint['checkpoint'] or endpoint_binding['bytes']>config['tensor_budget']['endpoint_bytes_maximum'] or endpoint_binding['bytes']>config['tensor_budget']['endpoint_serialized_bytes_maximum'] or endpoint_stat_after['path']!=endpoint_binding['path'] or endpoint_stat_after['bytes']!=endpoint_binding['bytes']: raise RuntimeError('endpoint tensor changed')
print(json.dumps({'phase':'endpoint-hash-complete','files':1}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-matched-fresh-coverage-training-physical-closure/v1','verdict':'PASS_MATCHED_FRESH_COVERAGE_TRAINING_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'prehash_metadata_validated':True,'source_files_statted':960,'dev_source_files_statted':0,'source_stat_identities':source_stats,'source_files_rehashed':0,'starting_checkpoint_statted':True,'starting_checkpoint_stat':init_stat,'starting_checkpoint_rehashed':False,'seeded_control_statted':True,'seeded_control_stat':seed_stat,'seeded_control_rehashed':False,'historical_checkpoint_files_rehashed':0,'new_endpoint_files_rehashed':1,'endpoint':endpoint_binding,'endpoint_stat':endpoint_stat_after,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline':CUDA['external_owner_baseline'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0);print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def record_failure(
    error_path: Path, failure: BaseException, collector_sha256: str
) -> None:
    def bounded(name: str) -> str | None:
        value = getattr(failure, name, None)
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode("utf8", errors="replace")
        return str(value)[-65536:]

    with error_path.open("x") as stream:
        json.dump(
            {
                "schema": "qwen-granite-matched-fresh-coverage-training-collector-error/v1",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": bounded("stdout"),
                "stderr_tail": bounded("stderr"),
                "collector_sha256": collector_sha256,
                **FLAGS,
            },
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")


def _collect() -> None:
    destination = ROOT / "retrieved-training-v1"
    receipt_path = ROOT / "training-physical-closure-v1.json"
    error_path = ROOT / "training-collector-error-v1.json"
    recovery_path = ROOT / "training-collector-response-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("training collection output already exists")
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest = json.loads(read_regular(manifest_path))
    files = manifest.get("files")
    if (
        set(manifest) != {"schema", "remote_directory", "contains_tensors", "files"}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory")
        != str(Path(str(operate.REMOTE)) / "code-v1")
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or set(files) != EXPECTED_INSTALL_NAMES
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    collector_raw = read_regular(Path(__file__))
    collector_sha256 = hashlib.sha256(collector_raw).hexdigest()
    for name, value in files.items():
        if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
            raise ValueError("upload manifest binding changed")
        staged = Path(str(value["path"]))
        raw = read_regular(staged)
        if (
            len(raw) != value["bytes"]
            or hashlib.sha256(raw).hexdigest() != value["sha256"]
        ):
            raise ValueError("upload member changed")
        installed[name] = value["sha256"]
    if installed["collect_training.py"] != collector_sha256:
        raise ValueError("installed collector differs from executing collector")
    if recovery_path.exists():
        raw_response = read_regular(recovery_path)
    else:
        try:
            response = operate.transport()._remote_python(
                "gh200",
                REMOTE_CHECK,
                [str(operate.REMOTE), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            record_failure(error_path, failure, collector_sha256)
            raise RuntimeError(f"training closure failed; see {error_path}") from None
        raw_response = response.stdout.encode()
        publish_exclusive(recovery_path, raw_response)
    decoded, receipt = decode_remote_payload(
        raw_response, installed, Path(str(operate.REMOTE))
    )
    receipt["collector_sha256"] = collector_sha256
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    destination_identity: tuple[int, int] | None = None
    try:
        destination_identity = publish_metadata_tree(destination, decoded)
        publish_exclusive(receipt_path, receipt_raw)
    except BaseException:
        if destination_identity is not None:
            rollback_published_tree(destination, destination_identity)
        raise
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


def main() -> None:
    descriptor = os.open(ROOT, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("training collection is already active") from error
        _collect()
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


if __name__ == "__main__":
    main()
