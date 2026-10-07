"""Metadata-only collector for the input-fresh initialization screen."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
from types import ModuleType
from typing import Any, Mapping, Sequence, cast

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
ARMS = (
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
)
BUCKETS = ("approximately-256", "approximately-512")
TARGET_MODEL_ARTIFACTS_SHA256 = (
    "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
)
SELECTION_SHA256 = "eaba567368f9e483433f78741a4dedbf922afd04afc607e45620b61612dd4eed"
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/screen-workspace-cleanup-retry-v1"
)
REMOTE_LAUNCHER = REMOTE_ROOT + "/code-v1/launch_evaluation.py"
RUNTIME_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
METADATA_BYTES_MAXIMUM = 256 << 20
PRODUCER_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    "initialization-normalized.jsonl",
    "initialization-direct.jsonl",
    "initialization-proof.json",
    "initialization-cleanup.json",
    "model-before.json",
    "measurements.jsonl",
    "adapter-frozen.json",
    "summary.json",
    "initialization-capture-identities.json",
    "measurement-source-identities.json",
    "model-after.json",
    "cleanup.json",
    "result.json",
    "WORK-COMPLETE.json",
)
TRANSPORT_FILES = (
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
)
JSONL_FILES = {
    "run-v1/resources.jsonl",
    "run-v1/measurements.jsonl",
    "run-v1/initialization-normalized.jsonl",
    "run-v1/initialization-direct.jsonl",
}
CPU_STAGES: tuple[str, ...] = ()
GPU_STAGES = (
    "initialization-capture-load-start",
    "initialization-complete",
    "target-model-loaded",
    *(f"measurement-{index:02d}" for index in range(1, 33)),
    "completed",
)


class ScreenCollectionError(ValueError):
    """The diagnostic evidence or physical closure changed."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScreenCollectionError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ScreenCollectionError(f"{label} is not finite")
    return result


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ScreenCollectionError(f"{label} flags changed")


def _binding(raw: bytes, path: str) -> dict[str, Any]:
    return {"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ScreenCollectionError(f"not a regular file: {path}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(row: os.stat_result) -> tuple[int, int, int, int]:
            return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ScreenCollectionError(f"file identity changed: {path}")
        return raw
    finally:
        os.close(descriptor)


def _decode_json(raw: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ScreenCollectionError(f"{label} is not JSON") from error
    if not isinstance(value, Mapping):
        raise ScreenCollectionError(f"{label} is not an object")
    return value


def _decode_jsonl(raw: bytes, label: str) -> list[Mapping[str, Any]]:
    rows = [
        _decode_json(line, f"{label}[{index}]")
        for index, line in enumerate(raw.splitlines())
    ]
    if not rows:
        raise ScreenCollectionError(f"{label} is empty")
    return rows


def _snapshot(name: str, raw: bytes) -> dict[str, Any]:
    return {
        "name": name,
        "binding": _binding(raw, name),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
    }


def _context_snapshot(
    name: str, raw: bytes, binding: Mapping[str, Any]
) -> dict[str, Any]:
    if dict(binding) != _binding(raw, str(binding.get("path", ""))):
        raise ScreenCollectionError(f"{name} binding changed")
    return {
        "name": name,
        "binding": dict(binding),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
    }


def _unpack_records(
    records: Any,
    label: str,
    expected_bindings: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, bytes]:
    if not isinstance(records, list):
        raise ScreenCollectionError(f"{label} records changed")
    result: dict[str, bytes] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "name",
            "binding",
            "raw_base64",
        }:
            raise ScreenCollectionError(f"{label} record changed")
        name = record.get("name")
        if not isinstance(name, str) or name in result:
            raise ScreenCollectionError(f"{label} name changed")
        encoded = record.get("raw_base64")
        if not isinstance(encoded, str):
            raise ScreenCollectionError(f"{label} base64 changed")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (TypeError, ValueError) as error:
            raise ScreenCollectionError(f"{label} base64 changed") from error
        binding = record.get("binding")
        if not isinstance(binding, Mapping) or dict(binding) != _binding(
            raw, str(binding.get("path", ""))
        ):
            raise ScreenCollectionError(f"{label} binding changed")
        if expected_bindings is not None and (
            name not in expected_bindings
            or dict(binding) != dict(expected_bindings[name])
        ):
            raise ScreenCollectionError(f"{label} config binding changed")
        result[name] = raw
    return result


def _id_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _token_ids(value: Any, count: int, label: str) -> list[int]:
    if (
        not isinstance(value, list)
        or len(value) != count
        or any(type(item) is not int or item < 0 for item in value)
    ):
        raise ScreenCollectionError(f"{label} token IDs changed")
    return value


def _validate_binding(value: Any, label: str) -> None:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value.get("path"), str)
        or not value["path"]
        or type(value.get("bytes")) is not int
        or value["bytes"] <= 0
        or not isinstance(value.get("sha256"), str)
        or len(value["sha256"]) != 64
    ):
        raise ScreenCollectionError(f"{label} binding changed")


def _validate_config(config: Mapping[str, Any], root: Path) -> None:
    expected = {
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
    if (
        set(config) != expected
        or config.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-config/v1"
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("timeout_seconds") != 600
        or config.get("inner_timeout_seconds") != 480
        or config.get("flags") != FLAGS
        or config.get("limits") != LIMITS
        or Path(str(config.get("output_root"))) != root
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
        or config["code"]["launcher"].get("path") != REMOTE_LAUNCHER
        or config.get("measurement_selection", {}).get("sha256") != SELECTION_SHA256
        or set(config.get("cuda", {}))
        != {"gpu_uuid", "device", "external_owner_baseline", *LIMITS}
        or config["cuda"].get("device") != "cuda:0"
        or config["cuda"].get("external_owner_baseline") != []
        or any(config["cuda"].get(key) != value for key, value in LIMITS.items())
    ):
        raise ScreenCollectionError("config collection contract changed")
    for key in expected - {
        "schema",
        "worker_id",
        "seed",
        "cuda",
        "lock",
        "limits",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "flags",
        "code",
    }:
        _validate_binding(config[key], key)
    for key, value in config["code"].items():
        _validate_binding(value, f"code {key}")


def _selection_context(
    raw: bytes,
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if hashlib.sha256(raw).hexdigest() != SELECTION_SHA256:
        raise ScreenCollectionError("selection bytes changed")
    selection = _decode_json(raw, "selection")
    if selection.get("schema") != "qwen-granite-input-normalization-selection/v1":
        raise ScreenCollectionError("selection schema changed")
    _false(selection, "selection")
    groups = []
    for name in ("calibration", "measurement"):
        group = selection.get(name)
        if not isinstance(group, Mapping):
            raise ScreenCollectionError("selection group changed")
        cases, records = group.get("cases"), group.get("records")
        if (
            not isinstance(cases, list)
            or not isinstance(records, list)
            or len(cases) != 32
            or len(records) != 32
        ):
            raise ScreenCollectionError("selection group count changed")
        if [case.get("id") for case in cases] != group.get("case_ids") or [
            record.get("case_id") for record in records
        ] != group.get("case_ids"):
            raise ScreenCollectionError("selection order changed")
        if group.get("bucket_counts") != {BUCKETS[0]: 16, BUCKETS[1]: 16}:
            raise ScreenCollectionError("selection balance changed")
        groups.append((cases, records))
    all_ids = [case["id"] for pair in groups for case in pair[0]]
    if len(set(all_ids)) != 64:
        raise ScreenCollectionError("selection cases overlap")
    return selection, groups[0][1] + groups[1][1], groups[1][0]


def _validate_trace(
    value: Any, purpose: str, prefix: int, digest: str, pid: int, kind: str
) -> None:
    keys = {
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
    if (
        not isinstance(value, list)
        or len(value) != 1
        or not isinstance(value[0], Mapping)
    ):
        raise ScreenCollectionError("trace inventory changed")
    row = value[0]
    native = kind in {"full", "prefix"}
    input_tokens = prefix + 64 if kind == "full" else prefix if kind == "prefix" else 64
    if (
        set(row) != keys
        or row.get("purpose") != purpose
        or row.get("model_id") != "granite"
        or row.get("process_id") != pid
        or row.get("input_ids_sha256") != digest
        or row.get("model_artifacts_sha256") != TARGET_MODEL_ARTIFACTS_SHA256
        or row.get("input_tokens") != input_tokens
        or row.get("cache_present") is not (kind == "cached")
        or row.get("cache_seq_length") != (prefix if kind == "cached" else 0)
        or row.get("prefix_tokens_forwarded") != (prefix if native else 0)
        or row.get("used_native_prefix") is not native
        or row.get("generated_native_prefix") is not native
    ):
        raise ScreenCollectionError("trace changed")


def _validate_execution_proof(
    proof: Any, render: Mapping[str, Any], kind: str
) -> tuple[str, str]:
    if not isinstance(proof, Mapping):
        raise ScreenCollectionError("execution proof changed")
    prefix = render["prefix_tokens"]
    if kind == "full":
        expected = {
            "execution_kind",
            "prefix_tokens",
            "cache_tokens_consumed",
            "input_tokens",
            "consumed_input_ids",
            "input_ids_sha256",
            "target_ids",
            "target_ids_sha256",
            "scored_tokens",
        }
        count = prefix + 64
    else:
        expected = {
            "execution_kind",
            "prefix_tokens",
            "cache_tokens_consumed",
            "input_tokens",
            "consumed_input_ids",
            "input_ids_sha256",
            "target_ids",
            "target_ids_sha256",
            "scored_tokens",
        }
        count = 64
    if (
        set(proof) != expected
        or proof.get("execution_kind")
        != ("native_full" if kind == "full" else "cached_suffix")
        or proof.get("prefix_tokens") != prefix
        or proof.get("input_tokens") != count
        or proof.get("scored_tokens") != 64
    ):
        raise ScreenCollectionError("execution proof shape changed")
    if proof.get("cache_tokens_consumed") != (0 if kind == "full" else prefix):
        raise ScreenCollectionError("execution proof cache geometry changed")
    consumed = _token_ids(proof["consumed_input_ids"], count, "execution input")
    targets = _token_ids(proof["target_ids"], 64, "target")
    continuation = [consumed[-64], *targets]
    if (
        consumed[-63:] != targets[:-1]
        or proof.get("input_ids_sha256") != _id_digest([consumed])
        or proof.get("target_ids_sha256") != _id_digest([targets])
        or render["continuation_ids"]
        != {"count": 65, "sha256": _id_digest(continuation)}
        or render["target_ids"] != {"count": 64, "sha256": _id_digest(targets)}
    ):
        raise ScreenCollectionError("execution token proof changed")
    return proof["input_ids_sha256"], proof["target_ids_sha256"]


def _validate_measurements(
    rows: list[Mapping[str, Any]],
    cases: list[Mapping[str, Any]],
    records: list[Mapping[str, Any]],
    pid: int,
) -> None:
    if len(rows) != 32:
        raise ScreenCollectionError("measurement count changed")
    record_by_id = {record["case_id"]: record for record in records}
    for row, case in zip(rows, cases, strict=True):
        if set(row) != {
            "case_id",
            "article_sha256",
            "bucket",
            "native",
            "arms",
            *FLAGS,
        }:
            raise ScreenCollectionError("measurement row changed")
        _false(row, "measurement")
        if (row.get("case_id"), row.get("article_sha256"), row.get("bucket")) != (
            case.get("id"),
            case.get("article_sha256"),
            case.get("prefix_bucket"),
        ):
            raise ScreenCollectionError("measurement case identity changed")
        render = cast(Mapping[str, Any], case["render_checks"]["granite"])
        prefix = cast(int, render["prefix_tokens"])
        native = row.get("native")
        if not isinstance(native, Mapping) or set(native) != {
            "full_trace",
            "full_proof",
            "prefix_trace",
            "prefix_proof",
            "cached_trace",
            "cached_proof",
            "parity",
        }:
            raise ScreenCollectionError("native evidence changed")
        prefix_proof = native["prefix_proof"]
        if not isinstance(prefix_proof, Mapping) or set(prefix_proof) != {
            "input_tokens",
            "consumed_input_ids",
            "input_ids_sha256",
            "resulting_cache_tokens",
        }:
            raise ScreenCollectionError("prefix proof changed")
        prefix_ids = _token_ids(prefix_proof["consumed_input_ids"], prefix, "prefix")
        prefix_digest = _id_digest([prefix_ids])
        if (
            prefix_proof.get("input_tokens") != prefix
            or prefix_proof.get("resulting_cache_tokens") != prefix
            or prefix_proof.get("input_ids_sha256") != prefix_digest
            or render["prefix_ids"]
            != {"count": prefix, "sha256": _id_digest(prefix_ids)}
        ):
            raise ScreenCollectionError("prefix proof changed")
        full_digest, target_digest = _validate_execution_proof(
            native["full_proof"], render, "full"
        )
        cached_digest, cached_target = _validate_execution_proof(
            native["cached_proof"], render, "cached"
        )
        if target_digest != cached_target:
            raise ScreenCollectionError("native target domains changed")
        _validate_trace(
            native["full_trace"], "frozen_native_full", prefix, full_digest, pid, "full"
        )
        _validate_trace(
            native["prefix_trace"],
            "frozen_native_prefix",
            prefix,
            prefix_digest,
            pid,
            "prefix",
        )
        _validate_trace(
            native["cached_trace"],
            "frozen_native_cached",
            prefix,
            cached_digest,
            pid,
            "cached",
        )
        parity = native["parity"]
        if (
            not isinstance(parity, Mapping)
            or set(parity) != {"kl", "nll_delta", "argmax_matches", "passed"}
            or parity.get("passed") is not True
            or abs(_finite(parity.get("kl"), "parity KL")) > 1e-5
            or abs(_finite(parity.get("nll_delta"), "parity NLL")) > 1e-4
            or parity.get("argmax_matches") != 64
        ):
            raise ScreenCollectionError("native parity changed")
        arms = row.get("arms")
        if not isinstance(arms, list) or [
            arm.get("arm") for arm in arms if isinstance(arm, Mapping)
        ] != list(ARMS):
            raise ScreenCollectionError("arm order changed")
        source_record = record_by_id[cast(str, case["id"])]
        for arm in arms:
            if not isinstance(arm, Mapping) or set(arm) != {
                "arm",
                "metric_rows",
                "mapped",
                "physical_source_zero",
                "wrong_source_rerun",
                "seeded_control_rerun",
                *FLAGS,
            }:
                raise ScreenCollectionError("arm evidence changed")
            _false(arm, "arm")
            if (
                arm.get("wrong_source_rerun") is not False
                or arm.get("seeded_control_rerun") is not False
            ):
                raise ScreenCollectionError("control rerun changed")
            metrics = arm["metric_rows"]
            if (
                not isinstance(metrics, list)
                or len(metrics) != 80
                or [
                    (item.get("layer"), item.get("component"))
                    for item in metrics
                    if isinstance(item, Mapping)
                ]
                != [
                    (layer, component)
                    for layer in range(40)
                    for component in ("key", "value")
                ]
            ):
                raise ScreenCollectionError("metric inventory changed")
            for metric in metrics:
                if not isinstance(metric, Mapping) or set(metric) != {
                    "layer",
                    "component",
                    "sse",
                    "sst",
                    "normalized_error",
                }:
                    raise ScreenCollectionError("metric row changed")
                sse, sst, error = (
                    _finite(metric[key], f"metric {key}")
                    for key in ("sse", "sst", "normalized_error")
                )
                if sse < 0 or sst <= 0 or error != sse / sst:
                    raise ScreenCollectionError("metric arithmetic changed")
            for field, purpose in (
                ("mapped", f"{arm['arm']}_mapped"),
                ("physical_source_zero", f"{arm['arm']}_physical_zero"),
            ):
                evidence = arm[field]
                expected = {"metrics", "suffix_trace", "suffix_proof"} | (
                    {"control_proof"} if field == "physical_source_zero" else set()
                )
                if not isinstance(evidence, Mapping) or set(evidence) != expected:
                    raise ScreenCollectionError("arm path evidence changed")
                digest, target = _validate_execution_proof(
                    evidence["suffix_proof"], render, "cached"
                )
                if digest != cached_digest or target != target_digest:
                    raise ScreenCollectionError("arm score domain changed")
                _validate_trace(
                    evidence["suffix_trace"], purpose, prefix, digest, pid, "cached"
                )
            proof = arm["physical_source_zero"]["control_proof"]
            if not isinstance(proof, Mapping) or proof != {
                "control": "physical_pre_adapter_source_zero",
                "method": "zeros_like_float32",
                "shape": source_record["shape"],
                "dtype": "float32",
                "nonzero_values": 0,
                "applied_before_adapter": True,
                "input_mutated": False,
            }:
                raise ScreenCollectionError("physical zero proof changed")


def _validate_identities(
    payload: Mapping[str, Any], kind: str, expected: Any
) -> list[Mapping[str, Any]]:
    before, after = payload.get("before"), payload.get("after")
    if (
        payload.get("schema")
        != f"qwen-granite-fresh-map-initialization-screen-{kind}-identities/v1"
        or payload.get("unchanged") is not True
        or before != expected
        or after != before
    ):
        raise ScreenCollectionError(f"{kind} identities changed")
    _false(payload, f"{kind} identities")
    values = before if isinstance(before, list) else [before]
    required = {"path", "bytes", "device", "inode", "mtime_ns"}
    if any(
        not isinstance(row, Mapping)
        or set(row) != required
        or not isinstance(row.get("path"), str)
        or not row["path"]
        or any(
            type(row.get(key)) is not int or row[key] < 0
            for key in ("bytes", "device", "inode", "mtime_ns")
        )
        for row in values
    ):
        raise ScreenCollectionError(f"{kind} stat row changed")
    return cast(list[Mapping[str, Any]], values)


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


STATE_NAMES = (
    "encoder",
    "decoder",
    "bias",
    "residual_down",
    "residual_up",
    "film_scale_weight",
    "film_scale_bias",
    "film_shift_weight",
    "film_shift_bias",
    "selected",
    "x_mean",
    "x_scale",
    "y_mean",
    "y_scale",
)
PARAMETER_NAMES = STATE_NAMES[:9]
INITIALIZED_NAMES = {"decoder", "x_mean", "x_scale", "y_mean", "y_scale"}
STATE_SHAPES = {
    "encoder": [40, 4096, 256],
    "decoder": [40, 256, 2048],
    "bias": [40, 1, 2048],
    "residual_down": [40, 256, 64],
    "residual_up": [40, 64, 2048],
    "film_scale_weight": [40, 8, 256],
    "film_scale_bias": [40, 1, 256],
    "film_shift_weight": [40, 8, 256],
    "film_shift_bias": [40, 1, 256],
    "selected": [40],
    "x_mean": [40, 1, 4096],
    "x_scale": [40, 1, 4096],
    "y_mean": [40, 1, 2048],
    "y_scale": [40, 1, 2048],
}

SELECTED_STATE_SHA256 = {
    ARMS[0]: "8a43a13b2e958282055ef4da29bf1a1c919dc3f5005486516348c01627d30d48",
    ARMS[1]: "7a07844950888e58ffc75999e692d6a51c893133db4c1c42a23dc76351eddcbc",
}


def _validate_state_manifest(value: Any, label: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != {"rows", "sha256"}:
        raise ScreenCollectionError(f"{label} manifest changed")
    rows = value.get("rows")
    if not isinstance(rows, list) or [
        row.get("name") for row in rows if isinstance(row, Mapping)
    ] != list(STATE_NAMES):
        raise ScreenCollectionError(f"{label} state order changed")
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if (
            not isinstance(row, Mapping)
            or set(row) != {"name", "shape", "dtype", "sha256"}
            or row.get("name") not in STATE_SHAPES
            or not isinstance(row.get("shape"), list)
            or row.get("shape") != STATE_SHAPES[row["name"]]
            or any(type(item) is not int or item <= 0 for item in row["shape"])
            or row.get("dtype") not in {"torch.float32", "torch.int64"}
            or not isinstance(row.get("sha256"), str)
            or len(row["sha256"]) != 64
        ):
            raise ScreenCollectionError(f"{label} state row changed")
        indexed[cast(str, row["name"])] = row
    if (
        indexed["selected"].get("shape") != [40]
        or indexed["selected"].get("dtype") != "torch.int64"
        or any(
            indexed[name].get("dtype") != "torch.float32"
            for name in STATE_NAMES
            if name != "selected"
        )
        or value.get("sha256") != _canonical(rows)
    ):
        raise ScreenCollectionError(f"{label} manifest digest changed")
    return indexed


def _validate_parameter_manifest(
    value: Any, label: str
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, list) or [
        row.get("name") for row in value if isinstance(row, Mapping)
    ] != list(PARAMETER_NAMES):
        raise ScreenCollectionError(f"{label} parameter order changed")
    result: dict[str, Mapping[str, Any]] = {}
    for row in value:
        if (
            not isinstance(row, Mapping)
            or set(row) != {"name", "shape", "dtype", "requires_grad", "sha256"}
            or row.get("name") not in PARAMETER_NAMES
            or row.get("requires_grad") is not True
            or row.get("dtype") != "torch.float32"
            or not isinstance(row.get("shape"), list)
            or row.get("shape") != STATE_SHAPES[row["name"]]
            or any(type(item) is not int or item <= 0 for item in row["shape"])
            or not isinstance(row.get("sha256"), str)
            or len(row["sha256"]) != 64
        ):
            raise ScreenCollectionError(f"{label} parameter row changed")
        result[cast(str, row["name"])] = row
    return result


def _compile_module(raw: bytes, name: str, required: str) -> ModuleType:
    module = ModuleType(name)
    exec(compile(raw, f"<verified-{name}>", "exec"), module.__dict__)
    if not callable(getattr(module, required, None)):
        raise ScreenCollectionError(f"{name} helper changed")
    return module


def _validate_initialization(
    proof: Mapping[str, Any],
    normalized: list[Mapping[str, Any]],
    direct: list[Mapping[str, Any]],
    initializer_raw: bytes,
) -> None:
    expected = {
        "schema",
        "arms",
        "seed",
        "pre_route",
        "post_route",
        "post_initialization",
        "diagnostics",
        "pre_route_byte_identical",
        "only_selected_changed_at_route",
        "common_unfitted_state_identical",
        "new_tensor_files_written",
        *FLAGS,
    }
    if (
        set(proof) != expected
        or proof.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-initialization-proof/v1"
        or proof.get("arms") != list(ARMS)
        or proof.get("seed") != 2026100222
        or proof.get("pre_route_byte_identical") is not True
        or proof.get("only_selected_changed_at_route") is not True
        or proof.get("common_unfitted_state_identical") is not True
        or proof.get("new_tensor_files_written") != 0
    ):
        raise ScreenCollectionError("initialization proof changed")
    _false(proof, "initialization proof")
    groups: dict[str, dict[str, dict[str, Mapping[str, Any]]]] = {}
    for phase in ("pre_route", "post_route", "post_initialization"):
        value = proof.get(phase)
        if not isinstance(value, Mapping) or set(value) != set(ARMS):
            raise ScreenCollectionError("initialization manifest inventory changed")
        groups[phase] = {
            arm: _validate_state_manifest(value[arm], f"{phase} {arm}") for arm in ARMS
        }
    if proof["pre_route"][ARMS[0]] != proof["pre_route"][ARMS[1]]:
        raise ScreenCollectionError("fresh construction states differ")
    if any(
        groups["pre_route"][arm]["selected"].get("sha256")
        != SELECTED_STATE_SHA256[ARMS[0]]
        for arm in ARMS
    ):
        raise ScreenCollectionError("fresh selected route changed")
    for phase in ("post_route", "post_initialization"):
        if any(
            groups[phase][arm]["selected"].get("sha256") != SELECTED_STATE_SHA256[arm]
            for arm in ARMS
        ):
            raise ScreenCollectionError("selected route bytes changed")
    route_changes = {
        name
        for name in STATE_NAMES
        if groups["post_route"][ARMS[0]][name] != groups["post_route"][ARMS[1]][name]
    }
    if route_changes != {"selected"}:
        raise ScreenCollectionError("route installation changed extra state")
    for arm in ARMS:
        changed = {
            name
            for name in STATE_NAMES
            if groups["post_route"][arm][name]
            != groups["post_initialization"][arm][name]
        }
        if changed != INITIALIZED_NAMES:
            raise ScreenCollectionError("initializer state-change domain changed")
    common = {
        name
        for name in STATE_NAMES
        if name not in INITIALIZED_NAMES and name != "selected"
    }
    if any(
        groups["post_initialization"][ARMS[0]][name]
        != groups["post_initialization"][ARMS[1]][name]
        for name in common
    ):
        raise ScreenCollectionError("common unfitted state diverged")
    diagnostics = proof.get("diagnostics")
    if not isinstance(diagnostics, Mapping) or set(diagnostics) != set(ARMS):
        raise ScreenCollectionError("initializer diagnostics changed")
    module = _compile_module(
        initializer_raw,
        "exact_map_initializer",
        "validate_exact_initialization_evidence",
    )
    evidence_by_arm = {ARMS[0]: normalized, ARMS[1]: direct}
    routes = {ARMS[0]: module.NORMALIZED_DEPTH, ARMS[1]: module.EVALUATED_DIRECT}
    evidence_keys = {
        "arm",
        "mapping_sha256",
        "layer",
        "source_layer",
        "rows",
        "ridge",
        "ridge_diagonal",
        "gram_float32_sha256",
        "rhs_float32_sha256",
        "coefficient_float32_sha256",
        "backward_error",
        "backward_error_maximum",
        "postcast_normalized_mse",
        "regularized_training_objective",
        "zero_coefficient_training_objective",
        "objective_no_worse_than_zero_with_1e_10_tolerance",
        "finite",
    }
    for arm in ARMS:
        diagnostic = diagnostics[arm]
        if not isinstance(diagnostic, Mapping) or set(diagnostic) != {
            "pre_initialize_parameters",
            "post_initialize_parameters",
            "reports",
            "layers",
            "arm",
            "mapping_sha256",
        }:
            raise ScreenCollectionError("initializer diagnostic changed")
        if diagnostic.get("arm") != arm or diagnostic.get(
            "mapping_sha256"
        ) != _canonical(list(routes[arm])):
            raise ScreenCollectionError("initializer route changed")
        if diagnostic.get("layers") != evidence_by_arm[arm]:
            raise ScreenCollectionError("initializer JSONL detached")
        if any(
            set(row) != evidence_keys
            or type(row.get("rows")) is not int
            or row["rows"] <= 0
            or any(
                not isinstance(row.get(key), str) or len(row[key]) != 64
                for key in (
                    "gram_float32_sha256",
                    "rhs_float32_sha256",
                    "coefficient_float32_sha256",
                )
            )
            for row in evidence_by_arm[arm]
        ):
            raise ScreenCollectionError("initializer evidence row changed")
        module.validate_exact_initialization_evidence(
            evidence_by_arm[arm], arm=arm, route=routes[arm]
        )
        before = _validate_parameter_manifest(
            diagnostic["pre_initialize_parameters"], f"{arm} pre parameters"
        )
        after = _validate_parameter_manifest(
            diagnostic["post_initialize_parameters"], f"{arm} post parameters"
        )
        if {name for name in PARAMETER_NAMES if before[name] != after[name]} != {
            "decoder"
        }:
            raise ScreenCollectionError("initializer parameter changes changed")
        reports = diagnostic.get("reports")
        if (
            not isinstance(reports, list)
            or len(reports) != 40
            or [row.get("layer") for row in reports if isinstance(row, Mapping)]
            != list(range(40))
            or any(
                not isinstance(row, Mapping)
                or set(row) != {"layer", "rows", "normalized_mse"}
                or type(row.get("rows")) is not int
                or row["rows"] <= 0
                or _finite(row.get("normalized_mse"), "initializer MSE") < 0
                for row in reports
            )
        ):
            raise ScreenCollectionError("initializer reports changed")


def _validate_runtime_manifest(
    value: Any, expected_state: Mapping[str, Any], label: str
) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "finite",
        "manifest_sha256",
        "tensor_count",
        "tensors",
    }:
        raise ScreenCollectionError(f"{label} runtime manifest changed")
    tensors = value.get("tensors")
    if (
        not isinstance(tensors, list)
        or value.get("finite") is not True
        or value.get("tensor_count") != 13
    ):
        raise ScreenCollectionError(f"{label} runtime manifest changed")
    expected_names = sorted(name for name in STATE_NAMES if name != "selected")
    if [
        row.get("name") for row in tensors if isinstance(row, Mapping)
    ] != expected_names:
        raise ScreenCollectionError(f"{label} runtime tensor order changed")
    for row in tensors:
        if (
            not isinstance(row, Mapping)
            or set(row)
            != {"name", "shape", "dtype", "device", "count", "finite", "native_sha256"}
            or row.get("device") != "cpu"
            or row.get("finite") is not True
            or row.get("shape") != expected_state[row["name"]]["shape"]
            or row.get("dtype") != expected_state[row["name"]]["dtype"]
            or row.get("count") != math.prod(row["shape"])
            or not isinstance(row.get("native_sha256"), str)
            or len(row["native_sha256"]) != 64
        ):
            raise ScreenCollectionError(f"{label} runtime tensor changed")
    body = {"tensor_count": 13, "finite": True, "tensors": tensors}
    if value.get("manifest_sha256") != _canonical(body):
        raise ScreenCollectionError(f"{label} runtime manifest digest changed")


def _compile_summaries(
    screen_raw: bytes, reference_raw: bytes
) -> tuple[Any, ModuleType]:
    screen = _compile_module(screen_raw, "screen_summary", "summarize")
    reference = _compile_module(reference_raw, "normalization_summary", "summarize")
    return screen.summarize, reference


def _validate_resources(
    rows: list[Mapping[str, Any]],
    admission: Mapping[str, Any],
    config: Mapping[str, Any],
    pid: int,
    started: float,
    completed: float,
) -> None:
    if len(rows) != 36 or [row.get("stage") for row in rows] != list(GPU_STAGES):
        raise ScreenCollectionError("resource stages changed")
    gpu0, host0 = admission.get("gpu"), admission.get("host_memory")
    if (
        set(admission)
        != {
            "schema",
            "gpu",
            "host_memory",
            "processes",
            "own_bytes",
            "free_disk_bytes",
            "unix",
        }
        or admission.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-admission/v1"
        or not isinstance(gpu0, Mapping)
        or set(gpu0) != {"uuid", "free_bytes", "total_bytes"}
        or gpu0.get("uuid") != config["cuda"]["gpu_uuid"]
        or not isinstance(host0, Mapping)
        or set(host0) != {"available_bytes", "process_rss_bytes"}
        or admission.get("processes") != config["cuda"]["external_owner_baseline"]
        or admission.get("own_bytes") != 0
        or host0.get("available_bytes", -1)
        < config["limits"]["minimum_host_available_bytes"]
        or host0.get("process_rss_bytes", -1)
        > config["limits"]["process_rss_ceiling_bytes"]
        or gpu0.get("free_bytes", -1) < config["limits"]["minimum_free_bytes"]
        or admission.get("free_disk_bytes", -1) < config["limits"]["disk_reserve_bytes"]
    ):
        raise ScreenCollectionError("admission changed")
    previous = started
    for row in rows:
        gpu, host, processes = (
            row.get("gpu"),
            row.get("host_memory"),
            row.get("processes"),
        )
        now = _finite(row.get("unix"), "resource time")
        if (
            set(row)
            != {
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
            or not isinstance(gpu, Mapping)
            or set(gpu) != {"uuid", "free_bytes", "total_bytes"}
            or gpu.get("uuid") != config["cuda"]["gpu_uuid"]
            or gpu.get("total_bytes") != gpu0.get("total_bytes")
            or type(gpu.get("free_bytes")) is not int
            or not 0 <= gpu["free_bytes"] <= gpu["total_bytes"]
            or not isinstance(host, Mapping)
            or set(host) != {"available_bytes", "process_rss_bytes"}
            or type(host.get("available_bytes")) is not int
            or host["available_bytes"]
            < config["limits"]["minimum_host_available_bytes"]
            or type(host.get("process_rss_bytes")) is not int
            or not 0
            <= host["process_rss_bytes"]
            <= config["limits"]["process_rss_ceiling_bytes"]
            or not isinstance(processes, list)
            or len(processes) != 1
            or not isinstance(processes[0], Mapping)
            or set(processes[0]) != {"pid", "used_bytes"}
            or processes[0].get("pid") != pid
            or type(processes[0].get("used_bytes")) is not int
            or processes[0]["used_bytes"] < 0
            or row.get("own_bytes") != processes[0]["used_bytes"]
            or type(row.get("free_disk_bytes")) is not int
            or row["free_disk_bytes"] < config["limits"]["disk_reserve_bytes"]
            or not previous <= now <= completed
        ):
            raise ScreenCollectionError("resource row changed")
        values = [
            row.get(key)
            for key in (
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "own_bytes",
            )
        ]
        if (
            any(type(value) is not int or value < 0 for value in values)
            or row["allocated_bytes"] > row["reserved_bytes"]
            or row["allocated_bytes"] > row["peak_allocated_bytes"]
            or row["reserved_bytes"] > row["peak_reserved_bytes"]
            or any(
                row[key] > config["limits"]["allocator_limit_bytes"]
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
            or row["own_bytes"] > config["limits"]["process_ceiling_bytes"]
        ):
            raise ScreenCollectionError("resource bounds changed")
        if row["stage"] == "initialization-complete" and (
            row["allocated_bytes"] != 0 or row["reserved_bytes"] != 0
        ):
            raise ScreenCollectionError("initialization barrier was not strict zero")
        previous = now


def _validate_payloads(
    payloads: Mapping[str, bytes],
    config: Mapping[str, Any],
    physical: Mapping[str, Any],
    selection: Mapping[str, Any],
    contexts: Mapping[str, bytes],
) -> None:
    expected = {*TRANSPORT_FILES, *(f"run-v1/{name}" for name in PRODUCER_FILES)}
    if set(payloads) != expected:
        raise ScreenCollectionError("metadata inventory changed")
    objects = {
        name: _decode_json(raw, name)
        for name, raw in payloads.items()
        if name.endswith(".json") and name not in JSONL_FILES
    }
    resources = _decode_jsonl(payloads["run-v1/resources.jsonl"], "resources")
    measurements = _decode_jsonl(payloads["run-v1/measurements.jsonl"], "measurements")
    normalized = _decode_jsonl(
        payloads["run-v1/initialization-normalized.jsonl"], "normalized initialization"
    )
    direct = _decode_jsonl(
        payloads["run-v1/initialization-direct.jsonl"], "direct initialization"
    )
    run, work, result = (
        objects["run-v1/RUN.json"],
        objects["run-v1/WORK-COMPLETE.json"],
        objects["run-v1/result.json"],
    )
    dispatch, monitor, launch, exit_row = (
        objects[name]
        for name in ("dispatch.json", "monitor-launch.json", "launch.json", "exit.json")
    )
    config_sha = physical["config"]["sha256"]
    if (
        set(run) != {"schema", "pid", "started_unix", "config_sha256", "worker_id"}
        or run.get("schema") != "qwen-granite-fresh-map-initialization-screen-run/v1"
        or run.get("worker_id") != "gh200"
    ):
        raise ScreenCollectionError("run receipt changed")
    pid, monitor_pid = run.get("pid"), dispatch.get("monitor_pid")
    if (
        type(pid) is not int
        or type(monitor_pid) is not int
        or pid <= 0
        or monitor_pid <= 0
        or pid == monitor_pid
    ):
        raise ScreenCollectionError("lifecycle PID changed")
    expected_args = [
        RUNTIME_PYTHON,
        REMOTE_LAUNCHER,
        "--config",
        REMOTE_ROOT + "/code-v1/protocol-gh200-v1.json",
        "--config-sha256",
        config_sha,
        "--monitor",
    ]
    if (
        set(dispatch)
        != {"schema", "monitor_pid", "unix", "config_sha256", "output", *FLAGS}
        or set(monitor)
        != {
            "schema",
            "monitor_pid",
            "unix",
            "config_sha256",
            "output",
            "arguments",
            *FLAGS,
        }
        or set(launch)
        != {
            "pid",
            "monitor_pid",
            "started_unix",
            "timeout_seconds",
            "config_sha256",
            "cublas_workspace_config",
            *FLAGS,
        }
        or set(exit_row)
        != {
            *launch,
            "finished_unix",
            "returncode",
            "timed_out",
            "signals_received",
            "signals_sent",
            "child_reaped",
        }
        or dispatch.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-monitor-launch/v1"
        or monitor.get("arguments") != expected_args
        or launch.get("pid") != pid
        or exit_row.get("pid") != pid
        or launch.get("monitor_pid") != monitor_pid
        or exit_row.get("monitor_pid") != monitor_pid
        or exit_row.get("returncode") != 0
        or exit_row.get("timed_out") is not False
        or exit_row.get("signals_received") != []
        or exit_row.get("signals_sent") != []
        or exit_row.get("child_reaped") is not True
        or launch.get("timeout_seconds") != 600
        or launch.get("cublas_workspace_config") != ":4096:8"
        or any(exit_row.get(key) != value for key, value in launch.items())
        or dispatch.get("output") != str(Path(config["output_root"]) / "run-v1")
        or monitor.get("output") != dispatch.get("output")
    ):
        raise ScreenCollectionError("lifecycle changed")
    for value, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (exit_row, "exit"),
    ):
        _false(value, label)
    if (
        any(
            row.get("config_sha256") != config_sha
            for row in (run, work, dispatch, monitor, launch, exit_row)
        )
        or set(work)
        != {"schema", "pid", "completed_unix", "config_sha256", "result", "flags"}
        or work.get("pid") != pid
        or work.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-work-complete/v1"
        or work.get("flags") != FLAGS
        or work.get("result")
        != _binding(
            payloads["run-v1/result.json"],
            str(Path(config["output_root"]) / "run-v1/result.json"),
        )
    ):
        raise ScreenCollectionError("lifecycle binding changed")
    started, completed = (
        _finite(run["started_unix"], "started time"),
        _finite(work["completed_unix"], "completed time"),
    )
    if not (
        _finite(dispatch.get("unix"), "dispatch time")
        <= _finite(launch.get("started_unix"), "launch time")
        <= started
        <= completed
        <= _finite(exit_row.get("finished_unix"), "exit time")
    ):
        raise ScreenCollectionError("lifecycle chronology changed")
    _validate_resources(
        resources, objects["run-v1/admission.json"], config, pid, started, completed
    )

    measurement_cases = selection["measurement"]["cases"]
    selection_records = (
        selection["calibration"]["records"] + selection["measurement"]["records"]
    )
    _validate_measurements(measurements, measurement_cases, selection_records, pid)
    summarize, reference = _compile_summaries(
        contexts["screen_summary"], contexts["normalization_summary"]
    )
    if summarize(measurements, reference=reference) != objects["run-v1/summary.json"]:
        raise ScreenCollectionError("summary does not recompute")

    init_inventory = _decode_json(
        contexts["initialization_capture_stats"], "initialization capture stats"
    )
    init_expected = init_inventory.get("files")
    if (
        init_inventory.get("schema")
        != "fresh-map-initialization-capture-stat-inventory/v1"
        or init_inventory.get("count") != 32
        or init_inventory.get("stable_two_brackets") is not True
        or init_inventory.get("tensor_files_hashed") != 0
        or init_inventory.get("tensor_files_copied") != 0
        or init_inventory.get("tensor_values_read") is not False
        or not isinstance(init_expected, list)
        or len(init_expected) != 32
    ):
        raise ScreenCollectionError("initialization stat inventory changed")
    init_identities = objects["run-v1/initialization-capture-identities.json"]
    if (
        init_identities.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-capture-identities/v1"
        or init_identities.get("before") != init_expected
        or init_identities.get("after") != init_expected
        or init_identities.get("unchanged") is not True
    ):
        raise ScreenCollectionError("initialization capture identities changed")
    _false(init_identities, "initialization identities")
    init_keys = {
        "path",
        "bytes",
        "device",
        "inode",
        "mtime_ns",
        "mode",
        "case_id",
        "kind",
    }
    for row in init_expected:
        if (
            not isinstance(row, Mapping)
            or set(row) != init_keys
            or row.get("kind") not in {"source", "target"}
            or not isinstance(row.get("case_id"), str)
            or not row["case_id"]
            or not isinstance(row.get("path"), str)
            or not row["path"]
            or any(
                type(row.get(key)) is not int or row[key] < 0
                for key in ("bytes", "device", "inode", "mtime_ns", "mode")
            )
        ):
            raise ScreenCollectionError("initialization stat row changed")
    measurement_expected = [
        record["stat_identity"] for record in selection["measurement"]["records"]
    ]
    measurement_stats = _validate_identities(
        objects["run-v1/measurement-source-identities.json"],
        "source",
        measurement_expected,
    )
    if (
        physical.get("initialization_capture_stat_identities") != init_expected
        or physical.get("measurement_source_stat_identities") != measurement_stats
    ):
        raise ScreenCollectionError("physical stat closure changed")

    proof = objects["run-v1/initialization-proof.json"]
    _validate_initialization(
        proof, normalized, direct, contexts["exact_map_initializer"]
    )
    frozen = objects["run-v1/adapter-frozen.json"]
    if (
        frozen.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-adapters-frozen/v1"
        or frozen.get("unchanged") is not True
        or frozen.get("before") != frozen.get("after")
        or not isinstance(frozen.get("before"), Mapping)
        or set(frozen["before"]) != set(ARMS)
    ):
        raise ScreenCollectionError("adapter freeze changed")
    _false(frozen, "adapter freeze")
    for arm in ARMS:
        state = _validate_state_manifest(
            proof["post_initialization"][arm], f"{arm} final state"
        )
        _validate_runtime_manifest(frozen["before"][arm], state, arm)
    if objects["run-v1/model-before.json"] != objects["run-v1/model-after.json"]:
        raise ScreenCollectionError("target model changed")
    runtime = objects["run-v1/runtime-controls.json"]
    if runtime != {
        "schema": "qwen-granite-fresh-map-initialization-screen-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **FLAGS,
    }:
        raise ScreenCollectionError("runtime controls changed")
    init_cleanup = objects["run-v1/initialization-cleanup.json"]
    if init_cleanup != {
        "schema": "qwen-granite-fresh-map-initialization-screen-initialization-cleanup/v1",
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "strict_zero": True,
        **FLAGS,
    }:
        raise ScreenCollectionError("initialization cleanup changed")
    cleanup = objects["run-v1/cleanup.json"]
    if cleanup != {
        "strict_zero": True,
        "allocated_bytes": 0,
        "reserved_bytes": 0,
    }:
        raise ScreenCollectionError("cleanup changed")

    if "task_pids_absent" in physical and physical["task_pids_absent"] != sorted(
        [pid, monitor_pid]
    ):
        raise ScreenCollectionError("physical task PID closure changed")

    expected_result = {
        "schema",
        "config_sha256",
        "arms",
        "initialization_cases",
        "measurement_cases",
        "arm_case_executions",
        "measurement_resident_cases_maximum",
        "historical_tensor_files_statted",
        "experiment_tensor_files_statted",
        "historical_tensor_files_hashed",
        "new_tensor_files_written",
        "initialization_proof",
        "initialization_cleanup",
        "adapter_frozen",
        "measurements",
        "summary",
        "initialization_capture_identities",
        "measurement_source_identities",
        "resources",
        "cleanup",
        "wrong_source_rerun",
        "seeded_control_rerun",
        "quality_comparison_performed",
        "strict_zero",
        "elapsed_seconds",
        *FLAGS,
    }
    if (
        set(result) != expected_result
        or result.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-result/v1"
        or result.get("config_sha256") != config_sha
        or result.get("arms") != list(ARMS)
        or (
            result.get("initialization_cases"),
            result.get("measurement_cases"),
            result.get("arm_case_executions"),
            result.get("measurement_resident_cases_maximum"),
            result.get("historical_tensor_files_statted"),
            result.get("experiment_tensor_files_statted"),
            result.get("historical_tensor_files_hashed"),
            result.get("new_tensor_files_written"),
        )
        != (16, 32, 64, 1, 97, 64, 0, 0)
        or result.get("wrong_source_rerun") is not False
        or result.get("seeded_control_rerun") is not False
        or result.get("quality_comparison_performed") is not False
        or result.get("strict_zero") is not True
        or _finite(result.get("elapsed_seconds"), "elapsed seconds") < 0
    ):
        raise ScreenCollectionError("result claims changed")
    _false(result, "result")
    for key, filename in (
        ("initialization_proof", "initialization-proof.json"),
        ("initialization_cleanup", "initialization-cleanup.json"),
        ("adapter_frozen", "adapter-frozen.json"),
        ("measurements", "measurements.jsonl"),
        ("summary", "summary.json"),
        ("initialization_capture_identities", "initialization-capture-identities.json"),
        ("measurement_source_identities", "measurement-source-identities.json"),
        ("resources", "resources.jsonl"),
        ("cleanup", "cleanup.json"),
    ):
        if result[key] != _binding(
            payloads[f"run-v1/{filename}"],
            str(Path(config["output_root"]) / "run-v1" / filename),
        ):
            raise ScreenCollectionError("result binding changed")


def _current_stat(row: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(row.get("path", "")))
    current = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(current.st_mode):
        raise ScreenCollectionError("historical stat path changed")
    result = {
        "path": str(path),
        "bytes": current.st_size,
        "device": current.st_dev,
        "inode": current.st_ino,
        "mtime_ns": current.st_mtime_ns,
    }
    if "mode" in row:
        result.update(
            {
                "mode": current.st_mode,
                "case_id": row["case_id"],
                "kind": row["kind"],
            }
        )
    return result


def _remote_closure(
    config: Mapping[str, Any], payloads: Mapping[str, bytes]
) -> dict[str, Any]:
    pids = {
        _decode_json(payloads["dispatch.json"], "dispatch")["monitor_pid"],
        _decode_json(payloads["launch.json"], "launch")["pid"],
    }
    if len(pids) != 2:
        raise ScreenCollectionError("task PID inventory changed")
    if any(Path(f"/proc/{pid}").exists() for pid in pids):
        raise ScreenCollectionError("task process remains")
    lock = config["lock"]
    with Path(lock["path"]).open("a+b") as stream:
        identity = os.fstat(stream.fileno())
        if (identity.st_dev, identity.st_ino) != (lock["device"], lock["inode"]):
            raise ScreenCollectionError("original lock changed")
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    owners = {
        int(parts[1].strip())
        for line in raw.splitlines()
        if line.strip()
        for parts in [line.split(",")]
        if parts[0].strip() == config["cuda"]["gpu_uuid"]
    }
    if owners != set(config["cuda"]["external_owner_baseline"]):
        raise ScreenCollectionError("GPU owners changed")
    return {
        "task_pids_absent": sorted(pids),
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
    }


def collect(
    root: Path, context: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect one completed run without reading or hashing tensor contents."""
    config = context["config"]
    _validate_config(config, root)
    config_binding = _binding(context["config_raw"], str(context["config_path"]))
    if config_binding != context["config_binding"]:
        raise ScreenCollectionError("config binding changed")
    context_keys = {
        "measurement_selection": "measurement_selection",
        "screen_summary": "screen_summary",
        "normalization_summary": "normalization_summary",
        "exact_map_initializer": "exact_map_initializer",
        "initialization_capture_stats": "initialization_capture_stats",
    }
    accepted_context = []
    raw_context: dict[str, bytes] = {}
    for name, config_key in context_keys.items():
        raw = context[f"{name}_raw"]
        raw_context[name] = raw
        accepted_context.append(_context_snapshot(name, raw, config[config_key]))
    selection, selection_records, _ = _selection_context(
        raw_context["measurement_selection"]
    )
    expected = {
        *(root / name for name in TRANSPORT_FILES),
        *(root / "run-v1" / name for name in PRODUCER_FILES),
    }
    actual = {path for path in root.rglob("*") if path.is_file()}
    if actual != expected:
        raise ScreenCollectionError("attempt metadata inventory changed")
    payloads = {name: _read_regular(root / name) for name in TRANSPORT_FILES}
    payloads.update(
        {
            f"run-v1/{name}": _read_regular(root / "run-v1" / name)
            for name in PRODUCER_FILES
        }
    )
    if sum(map(len, payloads.values())) > METADATA_BYTES_MAXIMUM:
        raise ScreenCollectionError("attempt metadata exceeds collector bound")
    init_inventory = _decode_json(
        raw_context["initialization_capture_stats"], "initialization capture stats"
    )
    init_stats = init_inventory.get("files")
    if not isinstance(init_stats, list):
        raise ScreenCollectionError("initialization stats changed")
    measurement_stats = [
        record["stat_identity"] for record in selection["measurement"]["records"]
    ]
    physical = {
        "schema": "qwen-granite-fresh-map-initialization-screen-physical-closure/v1",
        "verdict": "PASS_FRESH_MAP_INITIALIZATION_SCREEN_PHYSICAL_CLOSURE",
        "config": config_binding,
        "measurement_selection": config["measurement_selection"],
        "screen_summary": config["screen_summary"],
        "normalization_summary": config["normalization_summary"],
        "exact_map_initializer": config["exact_map_initializer"],
        "initialization_capture_stats": config["initialization_capture_stats"],
        "initialization_capture_stat_identities": init_stats,
        "measurement_source_stat_identities": measurement_stats,
        "historical_tensor_files_statted": 97,
        "experiment_tensor_files_statted": 64,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "contains_tensors": False,
        **FLAGS,
    }
    _validate_payloads(payloads, config, physical, selection, raw_context)
    closure = _remote_closure(config, payloads)
    if any(_current_stat(row) != row for row in [*init_stats, *measurement_stats]):
        raise ScreenCollectionError("historical stat identity changed")
    if _remote_closure(config, payloads) != closure:
        raise ScreenCollectionError("physical closure changed")
    physical.update(closure)
    metadata = {
        "schema": "qwen-granite-fresh-map-initialization-screen-collected-metadata/v1",
        "config": config_binding,
        "accepted_context": accepted_context,
        "files": [_snapshot(name, payloads[name]) for name in sorted(payloads)],
        "metadata_files": 24,
        "tensor_files": 0,
        **FLAGS,
    }
    validate_collected(metadata, physical, config=config)
    return metadata, physical


def validate_collected(
    metadata: Mapping[str, Any],
    physical: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
) -> None:
    """Replay a cached response without filesystem, GPU, network, or tensor access."""
    _validate_config(config, Path(str(config.get("output_root", ""))))
    if (
        set(metadata)
        != {
            "schema",
            "config",
            "accepted_context",
            "files",
            "metadata_files",
            "tensor_files",
            *FLAGS,
        }
        or metadata.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-collected-metadata/v1"
        or metadata.get("metadata_files") != 24
        or metadata.get("tensor_files") != 0
    ):
        raise ScreenCollectionError("collected metadata changed")
    physical_keys = {
        "schema",
        "verdict",
        "config",
        "measurement_selection",
        "screen_summary",
        "normalization_summary",
        "exact_map_initializer",
        "initialization_capture_stats",
        "initialization_capture_stat_identities",
        "measurement_source_stat_identities",
        "historical_tensor_files_statted",
        "experiment_tensor_files_statted",
        "historical_tensor_files_hashed",
        "new_tensor_files_written",
        "contains_tensors",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline_preserved",
        *FLAGS,
    }
    if (
        set(physical) != physical_keys
        or physical.get("schema")
        != "qwen-granite-fresh-map-initialization-screen-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_FRESH_MAP_INITIALIZATION_SCREEN_PHYSICAL_CLOSURE"
        or physical.get("config") != metadata.get("config")
        or physical.get("historical_tensor_files_statted") != 97
        or physical.get("experiment_tensor_files_statted") != 64
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("new_tensor_files_written") != 0
        or physical.get("contains_tensors") is not False
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or not isinstance(physical.get("task_pids_absent"), list)
        or len(physical["task_pids_absent"]) != 2
    ):
        raise ScreenCollectionError("physical closure changed")
    _false(metadata, "collected metadata")
    _false(physical, "physical closure")
    expected_context = {
        "measurement_selection",
        "screen_summary",
        "normalization_summary",
        "exact_map_initializer",
        "initialization_capture_stats",
    }
    contexts = _unpack_records(
        metadata["accepted_context"],
        "accepted context",
        {name: config[name] for name in expected_context},
    )
    if set(contexts) != expected_context:
        raise ScreenCollectionError("accepted context inventory changed")
    payloads = _unpack_records(metadata["files"], "collected files")
    selection, _, _ = _selection_context(contexts["measurement_selection"])
    init_inventory = _decode_json(
        contexts["initialization_capture_stats"], "initialization capture stats"
    )
    if (
        physical.get("measurement_selection") != config["measurement_selection"]
        or physical.get("screen_summary") != config["screen_summary"]
        or physical.get("normalization_summary") != config["normalization_summary"]
        or physical.get("exact_map_initializer") != config["exact_map_initializer"]
        or physical.get("initialization_capture_stats")
        != config["initialization_capture_stats"]
        or physical.get("initialization_capture_stat_identities")
        != init_inventory.get("files")
        or physical.get("measurement_source_stat_identities")
        != [record["stat_identity"] for record in selection["measurement"]["records"]]
    ):
        raise ScreenCollectionError("accepted context closure changed")
    _validate_payloads(payloads, config, physical, selection, contexts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    config_raw = _read_regular(args.config)
    if hashlib.sha256(config_raw).hexdigest() != args.config_sha256:
        raise ScreenCollectionError("config SHA changed")
    config = _decode_json(config_raw, "config")
    context: dict[str, Any] = {
        "config": config,
        "config_raw": config_raw,
        "config_path": args.config,
        "config_binding": _binding(config_raw, str(args.config)),
    }
    for name, key in (
        ("measurement_selection", "measurement_selection"),
        ("screen_summary", "screen_summary"),
        ("normalization_summary", "normalization_summary"),
        ("exact_map_initializer", "exact_map_initializer"),
        ("initialization_capture_stats", "initialization_capture_stats"),
    ):
        context[f"{name}_raw"] = _read_regular(Path(config[key]["path"]))
    metadata, physical = collect(args.root, context)
    print(
        json.dumps(
            {"metadata": metadata, "physical": physical},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
