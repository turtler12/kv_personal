"""Metadata-only collector for the input-normalization diagnostic."""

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
ARMS = (
    "original_map_original_stats",
    "direct_map_original_stats",
    "direct_map_recalibrated_x_stats",
)
BUCKETS = ("approximately-256", "approximately-512")
TARGET_MODEL_ARTIFACTS_SHA256 = (
    "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
)
SELECTION_SHA256 = "eaba567368f9e483433f78741a4dedbf922afd04afc607e45620b61612dd4eed"
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-input-normalization-diagnostic-v1-python310-retry-v1"
)
REMOTE_LAUNCHER = REMOTE_ROOT + "/code-v1/launch_evaluation.py"
RUNTIME_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
PRODUCER_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    "intervention-proof.json",
    "model-before.json",
    "measurements.jsonl",
    "adapter-frozen.json",
    "summary.json",
    "source-identities.json",
    "checkpoint-identities.json",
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
JSONL_FILES = {"run-v1/resources.jsonl", "run-v1/measurements.jsonl"}
CPU_STAGES = (
    "calibration-start",
    "calibration-04",
    "calibration-08",
    "calibration-12",
    "calibration-16",
    "calibration-20",
    "calibration-24",
    "calibration-28",
    "calibration-32",
    "calibration-complete",
)
GPU_STAGES = (
    "target-model-loaded",
    *(f"measurement-{index:02d}" for index in range(1, 33)),
    "completed",
)


class NormalizationCollectionError(ValueError):
    """The diagnostic evidence or physical closure changed."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NormalizationCollectionError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise NormalizationCollectionError(f"{label} is not finite")
    return result


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise NormalizationCollectionError(f"{label} flags changed")


def _binding(raw: bytes, path: str) -> dict[str, Any]:
    return {"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise NormalizationCollectionError(f"not a regular file: {path}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(row: os.stat_result) -> tuple[int, int, int, int]:
            return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise NormalizationCollectionError(f"file identity changed: {path}")
        return raw
    finally:
        os.close(descriptor)


def _decode_json(raw: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise NormalizationCollectionError(f"{label} is not JSON") from error
    if not isinstance(value, Mapping):
        raise NormalizationCollectionError(f"{label} is not an object")
    return value


def _decode_jsonl(raw: bytes, label: str) -> list[Mapping[str, Any]]:
    rows = [
        _decode_json(line, f"{label}[{index}]")
        for index, line in enumerate(raw.splitlines())
    ]
    if not rows:
        raise NormalizationCollectionError(f"{label} is empty")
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
        raise NormalizationCollectionError(f"{name} binding changed")
    return {
        "name": name,
        "binding": dict(binding),
        "raw_base64": base64.b64encode(raw).decode("ascii"),
    }


def _unpack_records(records: Any, label: str) -> dict[str, bytes]:
    if not isinstance(records, list):
        raise NormalizationCollectionError(f"{label} records changed")
    result: dict[str, bytes] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "name",
            "binding",
            "raw_base64",
        }:
            raise NormalizationCollectionError(f"{label} record changed")
        name = record.get("name")
        if not isinstance(name, str) or name in result:
            raise NormalizationCollectionError(f"{label} name changed")
        encoded = record.get("raw_base64")
        if not isinstance(encoded, str):
            raise NormalizationCollectionError(f"{label} base64 changed")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (TypeError, ValueError) as error:
            raise NormalizationCollectionError(f"{label} base64 changed") from error
        binding = record.get("binding")
        if not isinstance(binding, Mapping) or dict(binding) != _binding(
            raw, str(binding.get("path", ""))
        ):
            raise NormalizationCollectionError(f"{label} binding changed")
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
        raise NormalizationCollectionError(f"{label} token IDs changed")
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
        raise NormalizationCollectionError(f"{label} binding changed")


def _validate_config(config: Mapping[str, Any], root: Path) -> None:
    expected = {
        "schema",
        "worker_id",
        "seed",
        "reference_evaluation_driver",
        "reference_evaluation_config",
        "selection",
        "selection_review",
        "proposal",
        "proposal_review",
        "normalization_intervention",
        "normalization_intervention_review",
        "normalization_summary",
        "normalization_summary_review",
        "resource_projection",
        "resource_projection_review",
        "cache_error_metrics",
        "cache_error_metrics_review",
        "common_checkpoint",
        "common_checkpoint_stat",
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
        != "qwen-granite-input-normalization-diagnostic-config/v1"
        or config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("timeout_seconds") != 600
        or config.get("inner_timeout_seconds") != 480
        or config.get("flags") != FLAGS
        or Path(str(config.get("output_root"))) != root
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
        or config["code"]["launcher"].get("path") != REMOTE_LAUNCHER
        or config.get("selection", {}).get("sha256") != SELECTION_SHA256
    ):
        raise NormalizationCollectionError("config collection contract changed")
    for key in expected - {
        "schema",
        "worker_id",
        "seed",
        "common_checkpoint_stat",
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
    _validate_binding(config["common_checkpoint"], "common checkpoint")
    for key, value in config["code"].items():
        _validate_binding(value, f"code {key}")


def _selection_context(
    raw: bytes,
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if hashlib.sha256(raw).hexdigest() != SELECTION_SHA256:
        raise NormalizationCollectionError("selection bytes changed")
    selection = _decode_json(raw, "selection")
    if selection.get("schema") != "qwen-granite-input-normalization-selection/v1":
        raise NormalizationCollectionError("selection schema changed")
    _false(selection, "selection")
    groups = []
    for name in ("calibration", "measurement"):
        group = selection.get(name)
        if not isinstance(group, Mapping):
            raise NormalizationCollectionError("selection group changed")
        cases, records = group.get("cases"), group.get("records")
        if (
            not isinstance(cases, list)
            or not isinstance(records, list)
            or len(cases) != 32
            or len(records) != 32
        ):
            raise NormalizationCollectionError("selection group count changed")
        if [case.get("id") for case in cases] != group.get("case_ids") or [
            record.get("case_id") for record in records
        ] != group.get("case_ids"):
            raise NormalizationCollectionError("selection order changed")
        if group.get("bucket_counts") != {BUCKETS[0]: 16, BUCKETS[1]: 16}:
            raise NormalizationCollectionError("selection balance changed")
        groups.append((cases, records))
    all_ids = [case["id"] for pair in groups for case in pair[0]]
    if len(set(all_ids)) != 64:
        raise NormalizationCollectionError("selection cases overlap")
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
        raise NormalizationCollectionError("trace inventory changed")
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
        raise NormalizationCollectionError("trace changed")


def _validate_execution_proof(
    proof: Any, render: Mapping[str, Any], kind: str
) -> tuple[str, str]:
    if not isinstance(proof, Mapping):
        raise NormalizationCollectionError("execution proof changed")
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
        raise NormalizationCollectionError("execution proof shape changed")
    if proof.get("cache_tokens_consumed") != (0 if kind == "full" else prefix):
        raise NormalizationCollectionError("execution proof cache geometry changed")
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
        raise NormalizationCollectionError("execution token proof changed")
    return proof["input_ids_sha256"], proof["target_ids_sha256"]


def _validate_measurements(
    rows: list[Mapping[str, Any]],
    cases: list[Mapping[str, Any]],
    records: list[Mapping[str, Any]],
    pid: int,
) -> None:
    if len(rows) != 32:
        raise NormalizationCollectionError("measurement count changed")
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
            raise NormalizationCollectionError("measurement row changed")
        _false(row, "measurement")
        if (row.get("case_id"), row.get("article_sha256"), row.get("bucket")) != (
            case.get("id"),
            case.get("article_sha256"),
            case.get("prefix_bucket"),
        ):
            raise NormalizationCollectionError("measurement case identity changed")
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
            raise NormalizationCollectionError("native evidence changed")
        prefix_proof = native["prefix_proof"]
        if not isinstance(prefix_proof, Mapping) or set(prefix_proof) != {
            "input_tokens",
            "consumed_input_ids",
            "input_ids_sha256",
            "resulting_cache_tokens",
        }:
            raise NormalizationCollectionError("prefix proof changed")
        prefix_ids = _token_ids(prefix_proof["consumed_input_ids"], prefix, "prefix")
        prefix_digest = _id_digest([prefix_ids])
        if (
            prefix_proof.get("input_tokens") != prefix
            or prefix_proof.get("resulting_cache_tokens") != prefix
            or prefix_proof.get("input_ids_sha256") != prefix_digest
            or render["prefix_ids"]
            != {"count": prefix, "sha256": _id_digest(prefix_ids)}
        ):
            raise NormalizationCollectionError("prefix proof changed")
        full_digest, target_digest = _validate_execution_proof(
            native["full_proof"], render, "full"
        )
        cached_digest, cached_target = _validate_execution_proof(
            native["cached_proof"], render, "cached"
        )
        if target_digest != cached_target:
            raise NormalizationCollectionError("native target domains changed")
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
            raise NormalizationCollectionError("native parity changed")
        arms = row.get("arms")
        if not isinstance(arms, list) or [
            arm.get("arm") for arm in arms if isinstance(arm, Mapping)
        ] != list(ARMS):
            raise NormalizationCollectionError("arm order changed")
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
                raise NormalizationCollectionError("arm evidence changed")
            _false(arm, "arm")
            if (
                arm.get("wrong_source_rerun") is not False
                or arm.get("seeded_control_rerun") is not False
            ):
                raise NormalizationCollectionError("control rerun changed")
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
                raise NormalizationCollectionError("metric inventory changed")
            for metric in metrics:
                if not isinstance(metric, Mapping) or set(metric) != {
                    "layer",
                    "component",
                    "sse",
                    "sst",
                    "normalized_error",
                }:
                    raise NormalizationCollectionError("metric row changed")
                sse, sst, error = (
                    _finite(metric[key], f"metric {key}")
                    for key in ("sse", "sst", "normalized_error")
                )
                if sse < 0 or sst <= 0 or error != sse / sst:
                    raise NormalizationCollectionError("metric arithmetic changed")
            for field, purpose in (
                ("mapped", f"{arm['arm']}_mapped"),
                ("physical_source_zero", f"{arm['arm']}_physical_zero"),
            ):
                evidence = arm[field]
                expected = {"metrics", "suffix_trace", "suffix_proof"} | (
                    {"control_proof"} if field == "physical_source_zero" else set()
                )
                if not isinstance(evidence, Mapping) or set(evidence) != expected:
                    raise NormalizationCollectionError("arm path evidence changed")
                digest, target = _validate_execution_proof(
                    evidence["suffix_proof"], render, "cached"
                )
                if digest != cached_digest or target != target_digest:
                    raise NormalizationCollectionError("arm score domain changed")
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
                raise NormalizationCollectionError("physical zero proof changed")


def _validate_identities(
    payload: Mapping[str, Any], kind: str, expected: Any
) -> list[Mapping[str, Any]]:
    before, after = payload.get("before"), payload.get("after")
    if (
        payload.get("schema")
        != f"qwen-granite-input-normalization-diagnostic-{kind}-identities/v1"
        or payload.get("unchanged") is not True
        or before != expected
        or after != before
    ):
        raise NormalizationCollectionError(f"{kind} identities changed")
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
        raise NormalizationCollectionError(f"{kind} stat row changed")
    return cast(list[Mapping[str, Any]], values)


def _validate_intervention(
    proof: Mapping[str, Any], selection: Mapping[str, Any]
) -> None:
    expected = {
        "schema",
        "strict_common_state_loaded_independently",
        "common_state_unchanged",
        "optimizer_constructed",
        "statistics_device",
        "arms_evaluation_mode",
        "all_parameters_frozen",
        "arm_order",
        "changed_state_entries",
        "allowed_changed_state_entries",
        "all_parameter_weights_unchanged",
        "direct_map_shared_by_arms_b_and_c",
        "selected_entry_unchanged_layers",
        "selected_entry_changed_layers",
        "recalibrated_x_mean_changed_layers",
        "recalibrated_x_scale_changed_layers",
        "normalization_changes_extend_beyond_map_changed_layers",
        "arm_a_to_c_jointly_changes_map_and_input_statistics",
        "calibration",
        "arm_state_manifests",
        "rng_reset_before_each_arm_construction",
        "rng_seed",
    }
    allowed = {
        ARMS[0]: [],
        ARMS[1]: ["selected"],
        ARMS[2]: ["selected", "x_mean", "x_scale"],
    }
    changes = {
        **allowed,
        "direct_map_to_recalibrated": ["x_mean", "x_scale"],
    }
    calibration = proof.get("calibration")
    cases = selection["calibration"]["cases"]
    sampled = [
        min(512, case["render_checks"]["granite"]["prefix_tokens"]) for case in cases
    ]
    input_digests = [
        case["render_checks"]["granite"]["prefix_ids"]["sha256"] for case in cases
    ]
    unchanged = proof.get("selected_entry_unchanged_layers")
    changed = proof.get("selected_entry_changed_layers")
    mean_changed = proof.get("recalibrated_x_mean_changed_layers")
    scale_changed = proof.get("recalibrated_x_scale_changed_layers")
    if (
        set(proof) != expected
        or proof.get("schema")
        != "qwen-granite-input-normalization-intervention-proof/v1"
        or proof.get("strict_common_state_loaded_independently") is not True
        or proof.get("common_state_unchanged") is not True
        or proof.get("optimizer_constructed") is not False
        or proof.get("statistics_device") != "cpu"
        or proof.get("arms_evaluation_mode") is not True
        or proof.get("all_parameters_frozen") is not True
        or proof.get("arm_order") != list(ARMS)
        or proof.get("allowed_changed_state_entries") != allowed
        or proof.get("changed_state_entries") != changes
        or proof.get("all_parameter_weights_unchanged") is not True
        or proof.get("direct_map_shared_by_arms_b_and_c") is not True
        or proof.get("arm_a_to_c_jointly_changes_map_and_input_statistics") is not True
        or proof.get("normalization_changes_extend_beyond_map_changed_layers")
        is not True
        or proof.get("rng_reset_before_each_arm_construction") is not True
        or proof.get("rng_seed") != 2026100222
        or not isinstance(proof.get("arm_state_manifests"), Mapping)
        or set(proof["arm_state_manifests"]) != set(ARMS)
        or not isinstance(calibration, Mapping)
        or calibration.get("schema")
        != "qwen-granite-input-normalization-calibration-proof/v1"
        or calibration.get("outcome_blind_source_only") is not True
        or calibration.get("target_values_consumed") is not False
        or calibration.get("case_count") != 32
        or calibration.get("case_ids_in_order") != [case["id"] for case in cases]
        or calibration.get("input_ids_sha256_in_order") != input_digests
        or calibration.get("sampled_rows_per_case") != sampled
        or calibration.get("sampled_rows") != sum(sampled)
        or calibration.get("maximum_tokens") != 16_384
        or calibration.get("per_document") != 512
        or calibration.get("sampling") != "torch.linspace-inclusive-fixed-order"
        or calibration.get("features") != "cat(selected_source_layer,source_layer_0)"
        or calibration.get("selected_map_sha256")
        != "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
        or calibration.get("source_geometry") != [36, "tokens", 2048]
        or calibration.get("source_width") != 2048
        or calibration.get("feature_width") != 4096
        or calibration.get("statistics_shape") != [40, 1, 4096]
        or calibration.get("statistics_device") != "cpu"
        or calibration.get("statistics_dtype") != "torch.float32"
        or calibration.get("std_correction") != 1
        or calibration.get("scale_floor") != 0.01
        or not isinstance(unchanged, list)
        or not isinstance(changed, list)
        or sorted(unchanged + changed) != list(range(40))
        or set(unchanged) & set(changed)
        or not isinstance(mean_changed, list)
        or not isinstance(scale_changed, list)
        or any(
            type(layer) is not int or not 0 <= layer < 40
            for layer in mean_changed + scale_changed
        )
        or not (set(mean_changed + scale_changed) & set(unchanged))
    ):
        raise NormalizationCollectionError("intervention proof changed")


def _compile_summary(raw: bytes) -> Any:
    module = ModuleType("verified_normalization_summary")
    exec(compile(raw, "<verified-normalization-summary>", "exec"), module.__dict__)
    if not callable(getattr(module, "summarize", None)):
        raise NormalizationCollectionError("summary helper changed")
    return module.summarize


def _validate_adapter_provenance(
    frozen: Mapping[str, Any], proof: Mapping[str, Any]
) -> None:
    """Crosslink helper state proofs with runtime floating-state manifests."""
    states = proof.get("arm_state_manifests")
    before = frozen.get("before")
    if (
        not isinstance(states, Mapping)
        or not isinstance(before, Mapping)
        or set(states) != set(ARMS)
        or set(before) != set(ARMS)
    ):
        raise NormalizationCollectionError("adapter manifest inventory changed")
    state_names: set[str] | None = None
    runtime_by_arm: dict[str, dict[str, Mapping[str, Any]]] = {}
    for arm in ARMS:
        state = states[arm]
        manifest = before[arm]
        if not isinstance(state, Mapping) or not isinstance(manifest, Mapping):
            raise NormalizationCollectionError("adapter manifest changed")
        if state_names is None:
            state_names = set(state)
        if set(state) != state_names or "selected" not in state:
            raise NormalizationCollectionError("adapter state inventory changed")
        for name, row in state.items():
            if (
                not isinstance(row, Mapping)
                or set(row) != {"kind", "shape", "dtype", "sha256"}
                or row.get("kind") not in {"parameter", "buffer"}
                or not isinstance(row.get("shape"), list)
                or any(type(item) is not int or item <= 0 for item in row["shape"])
                or not isinstance(row.get("dtype"), str)
                or not isinstance(row.get("sha256"), str)
                or len(row["sha256"]) != 64
            ):
                raise NormalizationCollectionError("adapter state proof changed")
        selected = state["selected"]
        if (
            selected.get("kind") != "buffer"
            or selected.get("shape") != [40]
            or selected.get("dtype") != "torch.int64"
        ):
            raise NormalizationCollectionError("selected state proof changed")
        tensors = manifest.get("tensors")
        manifest_body = {
            "tensor_count": manifest.get("tensor_count"),
            "finite": manifest.get("finite"),
            "tensors": tensors,
        }
        if (
            set(manifest) != {"finite", "manifest_sha256", "tensor_count", "tensors"}
            or manifest.get("finite") is not True
            or manifest.get("tensor_count") != len(state) - 1
            or not isinstance(manifest.get("manifest_sha256"), str)
            or len(manifest["manifest_sha256"]) != 64
            or not isinstance(tensors, list)
            or len(tensors) != len(state) - 1
            or manifest["manifest_sha256"]
            != hashlib.sha256(
                json.dumps(
                    manifest_body, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
        ):
            raise NormalizationCollectionError("runtime adapter manifest changed")
        indexed: dict[str, Mapping[str, Any]] = {}
        ordered_names: list[str] = []
        for row in tensors:
            if (
                not isinstance(row, Mapping)
                or set(row)
                != {
                    "name",
                    "shape",
                    "dtype",
                    "device",
                    "count",
                    "finite",
                    "native_sha256",
                }
                or not isinstance(row.get("name"), str)
                or row["name"] in indexed
                or row.get("device") != "cpu"
                or row.get("finite") is not True
                or type(row.get("count")) is not int
                or row["count"] <= 0
                or not isinstance(row.get("native_sha256"), str)
                or len(row["native_sha256"]) != 64
            ):
                raise NormalizationCollectionError("runtime adapter tensor changed")
            ordered_names.append(row["name"])
            indexed[row["name"]] = row
        if ordered_names != sorted(ordered_names):
            raise NormalizationCollectionError("runtime adapter tensor order changed")
        if set(indexed) != set(state) - {"selected"}:
            raise NormalizationCollectionError("runtime adapter tensors changed")
        for name, row in indexed.items():
            if (
                row.get("shape") != state[name]["shape"]
                or row.get("dtype") != state[name]["dtype"]
                or row.get("count") != math.prod(state[name]["shape"])
            ):
                raise NormalizationCollectionError("adapter proof geometry changed")
        runtime_by_arm[arm] = indexed
    assert state_names is not None
    reference = states[ARMS[0]]
    expected_changes = {
        ARMS[1]: {"selected"},
        ARMS[2]: {"selected", "x_mean", "x_scale"},
    }
    for arm, expected in expected_changes.items():
        observed = {
            name for name in state_names if states[arm][name] != reference[name]
        }
        if observed != expected:
            raise NormalizationCollectionError("adapter state changes detached")
    if before[ARMS[0]] != before[ARMS[1]]:
        raise NormalizationCollectionError("direct map changed floating state")
    floating_changes = {
        name
        for name in runtime_by_arm[ARMS[0]]
        if runtime_by_arm[ARMS[2]][name] != runtime_by_arm[ARMS[0]][name]
    }
    if floating_changes != {"x_mean", "x_scale"}:
        raise NormalizationCollectionError("recalibrated floating state changed")


def _validate_resources(
    rows: list[Mapping[str, Any]],
    admission: Mapping[str, Any],
    config: Mapping[str, Any],
    pid: int,
    started: float,
    completed: float,
) -> None:
    if len(rows) != 44 or [row.get("stage") for row in rows] != [
        *CPU_STAGES,
        *GPU_STAGES,
    ]:
        raise NormalizationCollectionError("resource stages changed")
    previous = started
    for row in rows[:10]:
        if (
            set(row)
            != {
                "schema",
                "stage",
                "recorded_unix",
                "process_rss_bytes",
                "host_available_bytes",
                "gpu_initialized",
                *FLAGS,
            }
            or row.get("schema")
            != "qwen-granite-input-normalization-diagnostic-cpu-resource/v1"
            or row.get("gpu_initialized") is not False
        ):
            raise NormalizationCollectionError("CPU resource row changed")
        _false(row, "CPU resource")
        now = _finite(row["recorded_unix"], "CPU resource time")
        if (
            type(row.get("process_rss_bytes")) is not int
            or not 0
            <= row["process_rss_bytes"]
            <= config["limits"]["process_rss_ceiling_bytes"]
            or type(row.get("host_available_bytes")) is not int
            or row["host_available_bytes"]
            < config["limits"]["minimum_host_available_bytes"]
            or not previous <= now <= completed
        ):
            raise NormalizationCollectionError("CPU resource bounds changed")
        previous = now
    admission_gpu = admission.get("gpu")
    admission_host = admission.get("host_memory")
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
        != "qwen-granite-input-normalization-diagnostic-admission/v1"
        or not isinstance(admission_gpu, Mapping)
        or set(admission_gpu) != {"uuid", "free_bytes", "total_bytes"}
        or admission_gpu.get("uuid") != config["cuda"]["gpu_uuid"]
        or not isinstance(admission_host, Mapping)
        or set(admission_host) != {"available_bytes", "process_rss_bytes"}
        or admission.get("processes") != config["cuda"]["external_owner_baseline"]
        or admission.get("own_bytes") != 0
        or admission_host.get("available_bytes", -1)
        < config["cuda"]["minimum_host_available_bytes"]
        or admission_host.get("process_rss_bytes", -1)
        > config["cuda"]["process_rss_ceiling_bytes"]
        or admission_gpu.get("free_bytes", -1) < config["cuda"]["minimum_free_bytes"]
        or admission.get("free_disk_bytes", -1) < config["cuda"]["disk_reserve_bytes"]
    ):
        raise NormalizationCollectionError("admission changed")
    for row in rows[10:]:
        gpu, host, processes = (
            row.get("gpu"),
            row.get("host_memory"),
            row.get("processes"),
        )
        now = _finite(row.get("unix"), "GPU resource time")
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
            or gpu.get("total_bytes") != admission_gpu.get("total_bytes")
            or type(gpu.get("free_bytes")) is not int
            or type(gpu.get("total_bytes")) is not int
            or not 0 <= gpu["free_bytes"] <= gpu["total_bytes"]
            or not isinstance(host, Mapping)
            or set(host) != {"available_bytes", "process_rss_bytes"}
            or host.get("available_bytes", -1)
            < config["cuda"]["minimum_host_available_bytes"]
            or type(host.get("available_bytes")) is not int
            or type(host.get("process_rss_bytes")) is not int
            or not 0
            <= host["process_rss_bytes"]
            <= config["cuda"]["process_rss_ceiling_bytes"]
            or not isinstance(processes, list)
            or len(processes) != 1
            or not isinstance(processes[0], Mapping)
            or set(processes[0]) != {"pid", "used_bytes"}
            or processes[0].get("pid") != pid
            or type(processes[0].get("used_bytes")) is not int
            or processes[0]["used_bytes"] < 0
            or row.get("own_bytes") != processes[0].get("used_bytes")
            or type(row.get("free_disk_bytes")) is not int
            or row["free_disk_bytes"] < config["cuda"]["disk_reserve_bytes"]
            or not previous <= now <= completed
        ):
            raise NormalizationCollectionError("GPU resource row changed")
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
                row[key] > config["cuda"]["allocator_limit_bytes"]
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            )
            or row["own_bytes"] > config["cuda"]["process_ceiling_bytes"]
        ):
            raise NormalizationCollectionError("GPU resource bounds changed")
        previous = now


def _validate_payloads(
    payloads: Mapping[str, bytes],
    config: Mapping[str, Any],
    physical: Mapping[str, Any],
    selection: Mapping[str, Any],
    summary_raw: bytes,
) -> None:
    expected = {*TRANSPORT_FILES, *(f"run-v1/{name}" for name in PRODUCER_FILES)}
    if set(payloads) != expected:
        raise NormalizationCollectionError("metadata inventory changed")
    objects = {
        name: _decode_json(raw, name)
        for name, raw in payloads.items()
        if name.endswith(".json") and name not in JSONL_FILES
    }
    resources = _decode_jsonl(payloads["run-v1/resources.jsonl"], "resources")
    measurements = _decode_jsonl(payloads["run-v1/measurements.jsonl"], "measurements")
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
        or run.get("schema") != "qwen-granite-input-normalization-diagnostic-run/v1"
        or run.get("worker_id") != "gh200"
    ):
        raise NormalizationCollectionError("run receipt changed")
    pid, monitor_pid = run.get("pid"), dispatch.get("monitor_pid")
    if (
        type(pid) is not int
        or type(monitor_pid) is not int
        or pid <= 0
        or monitor_pid <= 0
    ):
        raise NormalizationCollectionError("lifecycle PID changed")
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
        != "qwen-granite-input-normalization-diagnostic-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-input-normalization-diagnostic-monitor-launch/v1"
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
        raise NormalizationCollectionError("lifecycle changed")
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
        or work.get("pid") != pid
        or work.get("schema")
        != "qwen-granite-input-normalization-diagnostic-work-complete/v1"
        or work.get("flags") != FLAGS
        or work.get("result")
        != _binding(
            payloads["run-v1/result.json"],
            str(Path(config["output_root"]) / "run-v1/result.json"),
        )
    ):
        raise NormalizationCollectionError("lifecycle binding changed")
    started, completed = (
        _finite(run["started_unix"], "started time"),
        _finite(work["completed_unix"], "completed time"),
    )
    if completed < started:
        raise NormalizationCollectionError("lifecycle chronology changed")
    if not (
        _finite(dispatch.get("unix"), "dispatch time")
        <= _finite(launch.get("started_unix"), "launch time")
        <= started
        <= completed
        <= _finite(exit_row.get("finished_unix"), "exit time")
    ):
        raise NormalizationCollectionError("lifecycle chronology changed")
    _validate_resources(
        resources, objects["run-v1/admission.json"], config, pid, started, completed
    )
    source_records = (
        selection["calibration"]["records"] + selection["measurement"]["records"]
    )
    measurement_cases = selection["measurement"]["cases"]
    _validate_measurements(measurements, measurement_cases, source_records, pid)
    persisted_summary = objects["run-v1/summary.json"]
    if _compile_summary(summary_raw)(measurements) != persisted_summary:
        raise NormalizationCollectionError(
            "summary does not recompute from measurements"
        )
    source_expected = [record["stat_identity"] for record in source_records]
    source_stats = _validate_identities(
        objects["run-v1/source-identities.json"], "source", source_expected
    )
    checkpoint_stats = _validate_identities(
        objects["run-v1/checkpoint-identities.json"],
        "checkpoint",
        config["common_checkpoint_stat"],
    )
    if (
        physical.get("source_stat_identities") != source_stats
        or physical.get("checkpoint_stat_identities") != checkpoint_stats
    ):
        raise NormalizationCollectionError("physical stat closure changed")
    if objects["run-v1/model-before.json"] != objects["run-v1/model-after.json"]:
        raise NormalizationCollectionError("target model changed")
    frozen = objects["run-v1/adapter-frozen.json"]
    if (
        frozen.get("schema")
        != "qwen-granite-input-normalization-diagnostic-adapters-frozen/v1"
        or frozen.get("unchanged") is not True
        or frozen.get("before") != frozen.get("after")
        or set(frozen.get("before", {})) != set(ARMS)
    ):
        raise NormalizationCollectionError("adapter freeze changed")
    _false(frozen, "adapter freeze")
    runtime = objects["run-v1/runtime-controls.json"]
    if runtime != {
        "schema": "qwen-granite-input-normalization-diagnostic-runtime-controls/v1",
        "seed": 2026100222,
        "calibration_device": "cpu",
        "calibration_target_forward_performed": False,
        "deterministic_algorithms": True,
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **FLAGS,
    }:
        raise NormalizationCollectionError("runtime controls changed")
    proof = objects["run-v1/intervention-proof.json"]
    _validate_intervention(proof, selection)
    _validate_adapter_provenance(frozen, proof)
    cleanup = objects["run-v1/cleanup.json"]
    if cleanup != {"strict_zero": True, "allocated_bytes": 0, "reserved_bytes": 0}:
        raise NormalizationCollectionError("cleanup changed")
    result_expected = {
        "schema",
        "config_sha256",
        "arms",
        "calibration_cases",
        "measurement_cases",
        "measurement_resident_cases_maximum",
        "arm_case_executions",
        "source_files_statted",
        "checkpoint_files_statted",
        "historical_tensor_files_hashed",
        "new_tensor_files_written",
        "intervention_proof",
        "adapter_frozen",
        "measurements",
        "summary",
        "source_identities",
        "checkpoint_identities",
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
        set(result) != result_expected
        or result.get("schema")
        != "qwen-granite-input-normalization-diagnostic-result/v1"
        or result.get("config_sha256") != config_sha
        or result.get("arms") != list(ARMS)
        or (
            result.get("calibration_cases"),
            result.get("measurement_cases"),
            result.get("measurement_resident_cases_maximum"),
            result.get("arm_case_executions"),
            result.get("source_files_statted"),
            result.get("checkpoint_files_statted"),
            result.get("historical_tensor_files_hashed"),
            result.get("new_tensor_files_written"),
        )
        != (32, 32, 1, 96, 64, 1, 0, 0)
        or result.get("wrong_source_rerun") is not False
        or result.get("seeded_control_rerun") is not False
        or result.get("quality_comparison_performed") is not False
        or result.get("strict_zero") is not True
    ):
        raise NormalizationCollectionError("result claims changed")
    _false(result, "result")
    for key, filename in (
        ("intervention_proof", "intervention-proof.json"),
        ("adapter_frozen", "adapter-frozen.json"),
        ("measurements", "measurements.jsonl"),
        ("summary", "summary.json"),
        ("source_identities", "source-identities.json"),
        ("checkpoint_identities", "checkpoint-identities.json"),
        ("resources", "resources.jsonl"),
        ("cleanup", "cleanup.json"),
    ):
        if result[key] != _binding(
            payloads[f"run-v1/{filename}"],
            str(Path(config["output_root"]) / "run-v1" / filename),
        ):
            raise NormalizationCollectionError("result binding changed")


def _current_stat(row: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(row.get("path", "")))
    current = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(current.st_mode):
        raise NormalizationCollectionError("historical stat path changed")
    return {
        "path": str(path),
        "bytes": current.st_size,
        "device": current.st_dev,
        "inode": current.st_ino,
        "mtime_ns": current.st_mtime_ns,
    }


def _remote_closure(
    config: Mapping[str, Any], payloads: Mapping[str, bytes]
) -> dict[str, Any]:
    pids = {
        _decode_json(payloads["dispatch.json"], "dispatch")["monitor_pid"],
        _decode_json(payloads["launch.json"], "launch")["pid"],
    }
    if any(Path(f"/proc/{pid}").exists() for pid in pids):
        raise NormalizationCollectionError("task process remains")
    lock = config["lock"]
    with Path(lock["path"]).open("a+b") as stream:
        identity = os.fstat(stream.fileno())
        if (identity.st_dev, identity.st_ino) != (lock["device"], lock["inode"]):
            raise NormalizationCollectionError("original lock changed")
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
        raise NormalizationCollectionError("GPU owners changed")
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
        raise NormalizationCollectionError("config binding changed")
    accepted_context = [
        _context_snapshot("selection", context["selection_raw"], config["selection"]),
        _context_snapshot(
            "normalization_summary",
            context["summary_raw"],
            config["normalization_summary"],
        ),
    ]
    selection, source_records, _ = _selection_context(context["selection_raw"])
    expected = {
        *(root / name for name in TRANSPORT_FILES),
        *(root / "run-v1" / name for name in PRODUCER_FILES),
    }
    actual = {path for path in root.rglob("*") if path.is_file()}
    if actual != expected:
        raise NormalizationCollectionError("attempt metadata inventory changed")
    payloads = {name: _read_regular(root / name) for name in TRANSPORT_FILES}
    payloads.update(
        {
            f"run-v1/{name}": _read_regular(root / "run-v1" / name)
            for name in PRODUCER_FILES
        }
    )
    source_stats = [record["stat_identity"] for record in source_records]
    physical = {
        "schema": "qwen-granite-input-normalization-diagnostic-physical-closure/v1",
        "verdict": "PASS_INPUT_NORMALIZATION_DIAGNOSTIC_PHYSICAL_CLOSURE",
        "config": config_binding,
        "selection": config["selection"],
        "normalization_summary": config["normalization_summary"],
        "source_stat_identities": source_stats,
        "checkpoint_stat_identities": [config["common_checkpoint_stat"]],
        "historical_tensor_files_statted": 65,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "contains_tensors": False,
        **FLAGS,
    }
    _validate_payloads(payloads, config, physical, selection, context["summary_raw"])
    closure = _remote_closure(config, payloads)
    if any(
        _current_stat(row) != row
        for row in [*source_stats, config["common_checkpoint_stat"]]
    ):
        raise NormalizationCollectionError("historical stat identity changed")
    if _remote_closure(config, payloads) != closure:
        raise NormalizationCollectionError("physical closure changed")
    physical.update(closure)
    metadata = {
        "schema": "qwen-granite-input-normalization-diagnostic-collected-metadata/v1",
        "config": config_binding,
        "accepted_context": accepted_context,
        "files": [_snapshot(name, payloads[name]) for name in sorted(payloads)],
        "metadata_files": 21,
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
        != "qwen-granite-input-normalization-diagnostic-collected-metadata/v1"
        or metadata.get("metadata_files") != 21
        or metadata.get("tensor_files") != 0
    ):
        raise NormalizationCollectionError("collected metadata changed")
    physical_keys = {
        "schema",
        "verdict",
        "config",
        "selection",
        "normalization_summary",
        "source_stat_identities",
        "checkpoint_stat_identities",
        "historical_tensor_files_statted",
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
        != "qwen-granite-input-normalization-diagnostic-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_INPUT_NORMALIZATION_DIAGNOSTIC_PHYSICAL_CLOSURE"
        or physical.get("config") != metadata.get("config")
        or physical.get("historical_tensor_files_statted") != 65
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("new_tensor_files_written") != 0
        or physical.get("contains_tensors") is not False
        or physical.get("original_lock_released") is not True
        or physical.get("external_owner_baseline_preserved") is not True
        or len(physical.get("task_pids_absent", [])) != 2
    ):
        raise NormalizationCollectionError("physical closure changed")
    _false(metadata, "collected metadata")
    _false(physical, "physical closure")
    contexts = _unpack_records(metadata["accepted_context"], "accepted context")
    payloads = _unpack_records(metadata["files"], "collected files")
    selection_raw, summary_raw = (
        contexts.get("selection"),
        contexts.get("normalization_summary"),
    )
    if selection_raw is None or summary_raw is None:
        raise NormalizationCollectionError("accepted context inventory changed")
    selection, source_records, _ = _selection_context(selection_raw)
    if (
        physical.get("selection") != config["selection"]
        or physical.get("normalization_summary") != config["normalization_summary"]
        or physical.get("source_stat_identities")
        != [record["stat_identity"] for record in source_records]
        or physical.get("checkpoint_stat_identities")
        != [config["common_checkpoint_stat"]]
    ):
        raise NormalizationCollectionError("accepted context closure changed")
    _validate_payloads(payloads, config, physical, selection, summary_raw)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    config_raw = _read_regular(args.config)
    if hashlib.sha256(config_raw).hexdigest() != args.config_sha256:
        raise NormalizationCollectionError("config SHA changed")
    config = _decode_json(config_raw, "config")
    selection_path = Path(config["selection"]["path"])
    selection_raw = _read_regular(selection_path)
    summary_path = Path(config["normalization_summary"]["path"])
    summary_raw = _read_regular(summary_path)
    metadata, physical = collect(
        args.root,
        {
            "config": config,
            "config_raw": config_raw,
            "config_path": args.config,
            "config_binding": _binding(config_raw, str(args.config)),
            "selection_raw": selection_raw,
            "summary_raw": summary_raw,
        },
    )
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
