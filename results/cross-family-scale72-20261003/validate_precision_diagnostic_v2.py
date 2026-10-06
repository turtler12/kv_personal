#!/usr/bin/env python3
"""Independently validate the frozen V7 precision diagnostic product.

The audit is deliberately development-only. It validates provenance, the raw
1,280-row matrix, recomputed summaries, and diagnostic quality indicators; it
does not treat the diagnostic as a fair speed benchmark or final acceptance.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast, NoReturn


HERE = Path(__file__).resolve().parent
DIAGNOSTIC_SCRIPT = HERE / "diagnose_v7_precision_v1.py"
SUPERVISOR_SCRIPT = HERE / "supervise_v7_precision_diagnostic_v1.py"
DIAGNOSTICS_MANIFEST = HERE / "diagnostics-v2-manifest.json"
SOURCE_MANIFEST = HERE / "deployment-manifest-v6.json"

SCHEMA = "cross-family-scale72-v7-precision-diagnostic/v1"
VALIDATION_SCHEMA = "independent-scale72-v7-precision-diagnostic-validation/v2"
EVAL_SCHEMA = "cross-family-scale-eval/v1"
REMOTE_ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
CAMPAIGN = "campaign-v7"
CHECKPOINT_NAME = "v7_step384"
CHECKPOINT_FILE = "step-00384.pt"
CHECKPOINT_STEP = 384
CHECKPOINT_SHA256 = "4d19a9c67ff1c055a02c0f2e6a67dfce9c0606f5f26ee430eb9ed588a783e3b2"
PAIRED_CASES_SHA256 = "1f3d307234328bbae1c896b86d05c44cd1a1a0bc590e2d1a74e61a9c794c80e1"
REJECTION_SHA256 = "93b84a561e3625bdeb67e025c2086e806837de1bd59bd02cad9714f992dfbc10"
DIAGNOSTIC_SCRIPT_SHA256 = "752dcf920abe1b57b1faffb332812ee641a1b22134fbd9d4654bf1572194a82d"
SUPERVISOR_SCRIPT_SHA256 = "cf1486483df4c6f93be049204ec6ada47072cfa572c3291275c65a8e52dcb52c"
SOURCE_MANIFEST_SHA256 = "56d292f005b91eee1df18e64633368fe6caf26e199726a87d8ff13d33cbcda33"
PARENT_AUDIT_SHA256 = "be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9"
BUCKETS = (1024, 8192)
ARMS = ("mapped", "wrong_source")
QUESTIONS_PER_BUCKET = 64
MAX_NEW_TOKENS = 8

VARIANTS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "reference_fp32",
        "reference_fp32",
        {
            "precision": "fp32",
            "metadata_overlap": False,
            "cache_builder": "reference",
            "compile_mapper": False,
            "alignment_mode": "dense",
            "layer_chunk_size": 0,
        },
    ),
    (
        "optimized_tf32_dense_unfolded",
        "optimized_tf32",
        {
            "precision": "tf32",
            "metadata_overlap": True,
            "cache_builder": "batched",
            "compile_mapper": False,
            "alignment_mode": "dense",
            "layer_chunk_size": 0,
        },
    ),
    (
        "optimized_bf16_dense_chunk8",
        "optimized_bf16_chunk8",
        {
            "precision": "bf16_folded",
            "metadata_overlap": True,
            "cache_builder": "batched",
            "compile_mapper": False,
            "alignment_mode": "dense",
            "layer_chunk_size": 8,
        },
    ),
    (
        "optimized_tf32_sparse_unfolded",
        "optimized_sparse_tf32",
        {
            "precision": "tf32",
            "metadata_overlap": True,
            "cache_builder": "batched",
            "compile_mapper": False,
            "alignment_mode": "sparse",
            "layer_chunk_size": 0,
        },
    ),
    (
        "optimized_bf16_sparse_chunk8",
        "optimized_sparse_bf16_chunk8",
        {
            "precision": "bf16_folded",
            "metadata_overlap": True,
            "cache_builder": "batched",
            "compile_mapper": False,
            "alignment_mode": "sparse",
            "layer_chunk_size": 8,
        },
    ),
)
VARIANT_BY_LABEL = {label: (runtime, config) for label, runtime, config in VARIANTS}
EXPECTED_REQUESTS = len(BUCKETS) * QUESTIONS_PER_BUCKET * len(VARIANTS) * len(ARMS)
ROW_KEYS = {
    "answer", "arm", "bucket", "campaign_config_sha256", "case", "checkpoint",
    "checkpoint_sha256", "correct", "counterfactual_answer_changed",
    "counterfactual_correct", "counterfactual_gold", "decode_ms",
    "diagnostic_schema_version", "diagnostic_variant", "final_cache_tokens",
    "finite_logits", "first_result_cache_tokens", "generated_ids",
    "generated_tokens", "gold", "gold_first_token_nll", "kl_native", "measurement",
    "prefix_cache_tokens", "runtime_variant", "schema_version", "source_tokens",
    "stage_ms", "suffix_tokens", "target_context_prefilled", "target_forward_lengths",
    "target_input_tokens", "target_prefix_tokens", "terminated", "timing_mode",
    "total_first_logit_ms", "unchanged_counterfactual_allowed", "variant_config",
}
RESULT_KEYS = {
    "schema_version", "time", "purpose", "final_data_read", "timing_warning",
    "request_count", "expected_request_count", "buckets", "questions_per_bucket",
    "arms", "allow_unchanged_counterfactual", "selected_case_ids",
    "paired_case_sha256", "source_provenance", "runtime_placement",
    "float32_matmul_precision", "cuda_matmul_allow_tf32",
    "diagnostic_script_sha256", "public_model_manifest_sha256",
    "parent_rejection_sha256", "checkpoints", "variants", "numerical_diagnostics",
    "summary", "rows_sha256",
}


class AuditError(ValueError):
    """Raised when immutable evidence or a raw diagnostic row differs."""


def fail(message: str) -> NoReturn:
    raise AuditError(message)


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            require(bool(line.strip()), f"blank JSONL line {line_number}")
            row = json.loads(line)
            require(isinstance(row, dict), f"row {line_number} is not an object")
            rows.append(row)
    return rows


def normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def finite_nonnegative(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def require_finite_tree(value: Any, label: str) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            require_finite_tree(nested, f"{label}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            require_finite_tree(nested, f"{label}[{index}]")
    elif isinstance(value, float):
        require(math.isfinite(value), f"nonfinite numerical diagnostic at {label}")


def require_exact_keys(value: dict[str, Any], keys: Iterable[str], label: str) -> None:
    expected = set(keys)
    require(set(value) == expected, f"{label} keys differ")


def selected_cases(all_cases: Any) -> list[dict[str, Any]]:
    require(isinstance(all_cases, list) and len(all_cases) == 256, "paired case count differs")
    selected: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        group = [case for case in all_cases if int(case.get("bucket", -1)) == bucket]
        require(len(group) == QUESTIONS_PER_BUCKET, f"bucket {bucket} case count differs")
        require(len({case.get("base_id") for case in group}) == 8, "base count differs")
        for base_id in dict.fromkeys(case["base_id"] for case in group):
            base = [case for case in group if case["base_id"] == base_id]
            require(len(base) == 8, "base question count differs")
            require(len({case["prefix"] for case in base}) == 1, "base prefix differs")
            suffixes = [case["id"].rsplit("-q", 1)[-1] for case in base]
            require(suffixes == [str(index) for index in range(8)], "question order differs")
        selected.extend(group)
    require(len({case["id"] for case in selected}) == 128, "selected case IDs duplicate")
    return selected


def expected_variant_records() -> list[dict[str, Any]]:
    return [
        {"label": label, "runtime_variant": runtime, "config": config}
        for label, runtime, config in VARIANTS
    ]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for label, _, _ in VARIANTS:
        summaries[label] = {}
        for bucket in BUCKETS:
            summaries[label][str(bucket)] = {}
            for arm in ARMS:
                subset = [
                    row
                    for row in rows
                    if row["diagnostic_variant"] == label
                    and row["bucket"] == bucket
                    and row["arm"] == arm
                ]
                require(len(subset) == QUESTIONS_PER_BUCKET, "summary matrix incomplete")
                changed = [row for row in subset if row["gold"] != row["counterfactual_gold"]]
                unchanged = [row for row in subset if row["gold"] == row["counterfactual_gold"]]
                require(len(changed) == 16 and len(unchanged) == 48, "subgroup geometry differs")
                correct_field = "correct" if arm == "mapped" else "counterfactual_correct"
                correct = sum(bool(row[correct_field]) for row in subset)
                summaries[label][str(bucket)][arm] = {
                    "correct": correct,
                    "questions": len(subset),
                    "accuracy": correct / len(subset),
                    "changed_correct": sum(bool(row[correct_field]) for row in changed),
                    "changed_count": len(changed),
                    "unchanged_correct": sum(bool(row[correct_field]) for row in unchanged),
                    "unchanged_count": len(unchanged),
                    "terminated": sum(bool(row["terminated"]) for row in subset),
                    "finite_logits": all(bool(row["finite_logits"]) for row in subset),
                }
    return summaries


def diagnostic_gates(
    summary: dict[str, Any], indexed: dict[tuple[str, str, str], dict[str, Any]]
) -> dict[str, Any]:
    candidates: dict[str, Any] = {}
    for label, _, _ in VARIANTS:
        candidates[label] = {}
        for bucket in BUCKETS:
            mapped = summary[label][str(bucket)]["mapped"]
            wrong = summary[label][str(bucket)]["wrong_source"]
            candidates[label][str(bucket)] = {
                "primary_accuracy_at_least_95pct": mapped["accuracy"] >= 0.95,
                "wrong_source_overall_at_least_90pct": wrong["accuracy"] >= 0.90,
                "wrong_source_changed_at_least_90pct": (
                    wrong["changed_correct"] / wrong["changed_count"] >= 0.90
                ),
                "wrong_source_unchanged_at_least_90pct": (
                    wrong["unchanged_correct"] / wrong["unchanged_count"] >= 0.90
                ),
                "all_logits_finite": mapped["finite_logits"] and wrong["finite_logits"],
            }
    exact: dict[str, bool] = {}
    for precision, dense, sparse in (
        ("tf32", "optimized_tf32_dense_unfolded", "optimized_tf32_sparse_unfolded"),
        ("bf16", "optimized_bf16_dense_chunk8", "optimized_bf16_sparse_chunk8"),
    ):
        for bucket in BUCKETS:
            exact[f"{precision}_{bucket}_dense_sparse_exact_tokens_and_eos"] = all(
                (
                    indexed[(dense, case_id, arm)]["generated_tokens"],
                    indexed[(dense, case_id, arm)]["terminated"],
                )
                == (
                    indexed[(sparse, case_id, arm)]["generated_tokens"],
                    indexed[(sparse, case_id, arm)]["terminated"],
                )
                for label, case_id, arm in indexed
                if label == dense and indexed[(label, case_id, arm)]["bucket"] == bucket
            )
    return {"precision_candidates": candidates, "dense_sparse_exact": exact}


def validate_rows(
    rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    config_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    require(len(rows) == EXPECTED_REQUESTS, f"expected {EXPECTED_REQUESTS} rows, got {len(rows)}")
    case_by_id = {case["id"]: case for case in cases}
    expected_order = [
        (label, case["id"], arm)
        for label, _, _ in VARIANTS
        for case in cases
        for arm in ARMS
    ]
    observed_order: list[tuple[str, str, str]] = []
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    stable_geometry: dict[tuple[str, str], tuple[Any, ...]] = {}
    for index, row in enumerate(rows, 1):
        require_exact_keys(row, ROW_KEYS, f"row {index}")
        label = row.get("diagnostic_variant")
        case_id = row.get("case")
        arm = row.get("arm")
        require(isinstance(label, str) and label in VARIANT_BY_LABEL, f"row {index} variant differs")
        require(isinstance(case_id, str) and case_id in case_by_id, f"row {index} case differs")
        require(arm in ARMS, f"row {index} arm differs")
        label = cast(str, label)
        case_id = cast(str, case_id)
        arm = cast(str, arm)
        key = (label, case_id, arm)
        require(key not in indexed, f"duplicate diagnostic row {key}")
        indexed[key] = row
        observed_order.append(key)

        case = case_by_id[case_id]
        runtime_variant, variant_config = VARIANT_BY_LABEL[label]
        require(row.get("schema_version") == EVAL_SCHEMA, f"row {index} eval schema differs")
        require(row.get("diagnostic_schema_version") == SCHEMA, f"row {index} schema differs")
        require(row.get("checkpoint") == CHECKPOINT_NAME, f"row {index} checkpoint differs")
        require(row.get("checkpoint_sha256") == CHECKPOINT_SHA256, f"row {index} hash differs")
        require(row.get("campaign_config_sha256") == config_sha256, f"row {index} config differs")
        require(row.get("runtime_variant") == runtime_variant, f"row {index} runtime differs")
        require(row.get("variant_config") == variant_config, f"row {index} variant config differs")
        require(
            row.get("measurement") == "synchronized_development_diagnostic_not_fair_benchmark",
            f"row {index} measurement differs",
        )
        require(row.get("bucket") == case["bucket"], f"row {index} bucket differs")
        require(row.get("gold") == case["answer"], f"row {index} gold differs")
        require(row.get("counterfactual_gold") == case["wrong_answer"], f"row {index} counterfactual differs")
        changed = normalized(case["answer"]) != normalized(case["wrong_answer"])
        require(row.get("counterfactual_answer_changed") is changed, f"row {index} changed label differs")
        require(row.get("unchanged_counterfactual_allowed") is True, f"row {index} opt-in differs")
        require(isinstance(row.get("answer"), str), f"row {index} answer is invalid")
        require(type(row.get("terminated")) is bool, f"row {index} termination is invalid")
        require(row.get("finite_logits") is True, f"row {index} logits are nonfinite")
        expected_correct = bool(row["terminated"]) and normalized(row["answer"]) == normalized(case["answer"])
        expected_counterfactual = bool(row["terminated"]) and normalized(row["answer"]) == normalized(case["wrong_answer"])
        require(row.get("correct") is expected_correct, f"row {index} correctness differs")
        require(row.get("counterfactual_correct") is expected_counterfactual, f"row {index} counterfactual correctness differs")

        generated = row.get("generated_ids")
        require(
            isinstance(generated, list)
            and len(generated) <= MAX_NEW_TOKENS
            and all(type(token) is int and token >= 0 for token in generated),
            f"row {index} generated IDs are invalid",
        )
        generated = cast(list[int], generated)
        require(row.get("generated_tokens") == generated, f"row {index} emitted tokens differ")
        if not row["terminated"]:
            require(len(generated) == MAX_NEW_TOKENS, f"row {index} lacks EOS or max-length output")
        for field in (
            "source_tokens",
            "target_prefix_tokens",
            "suffix_tokens",
            "prefix_cache_tokens",
            "first_result_cache_tokens",
            "final_cache_tokens",
            "target_input_tokens",
        ):
            require(type(row.get(field)) is int and row[field] >= 0, f"row {index} {field} invalid")
        require(row["target_prefix_tokens"] == case["target_prefix_tokens"], f"row {index} target prefix differs")
        require(row["prefix_cache_tokens"] == row["target_prefix_tokens"], f"row {index} cache prefix differs")
        require(row.get("target_context_prefilled") is False, f"row {index} target prefill differs")
        require(row["target_input_tokens"] == row["suffix_tokens"], f"row {index} target input differs")
        require(
            row["first_result_cache_tokens"] == row["prefix_cache_tokens"] + row["target_input_tokens"],
            f"row {index} first cache length differs",
        )
        decode_forwards = len(generated) if row["terminated"] else max(0, len(generated) - 1)
        require(
            row["final_cache_tokens"] == row["first_result_cache_tokens"] + decode_forwards,
            f"row {index} EOS/cache geometry differs",
        )
        lengths = row.get("target_forward_lengths")
        require(
            isinstance(lengths, list)
            and lengths == [row["suffix_tokens"]] + [1] * decode_forwards,
            f"row {index} target forward lengths differ",
        )
        for field in ("gold_first_token_nll", "total_first_logit_ms", "decode_ms"):
            require(finite_nonnegative(row.get(field)), f"row {index} {field} invalid")
        require(row.get("kl_native") is None, f"row {index} KL should be null")
        require(row.get("timing_mode") == "instrumented_breakdown", f"row {index} timing mode differs")
        stage_ms = row.get("stage_ms")
        require(isinstance(stage_ms, dict) and bool(stage_ms), f"row {index} stage timing missing")
        stage_ms = cast(dict[str, Any], stage_ms)
        require(all(finite_nonnegative(value) for value in stage_ms.values()), f"row {index} stage timing invalid")
        geometry = (
            row["source_tokens"],
            row["target_prefix_tokens"],
            row["suffix_tokens"],
            row["prefix_cache_tokens"],
            row["target_input_tokens"],
        )
        geometry_key = (case_id, arm)
        if geometry_key in stable_geometry:
            require(stable_geometry[geometry_key] == geometry, f"row {index} variant geometry differs")
        else:
            stable_geometry[geometry_key] = geometry

    require(observed_order == expected_order, "raw row order differs from frozen matrix")
    summary = summarize(rows)
    return summary, diagnostic_gates(summary, indexed)


def validate_placement(
    placement: Any, config: dict[str, Any], smoke_placement: dict[str, Any]
) -> None:
    require(isinstance(placement, dict), "runtime placement missing")
    expected_layers = ["cuda:1"] * 27 + ["cuda:2"] * 27 + ["cuda:3"] * 26
    require(placement.get("source_input_device") == "cuda:0", "source placement differs")
    require(placement.get("mapper_devices") == ["cuda:0"], "mapper placement differs")
    require(placement.get("participating_cuda_devices") == [f"cuda:{i}" for i in range(4)], "GPU set differs")
    require(placement.get("target_input_device") == "cuda:1", "target input placement differs")
    require(placement.get("target_embedding_device") == "cuda:1", "embedding placement differs")
    require(placement.get("target_norm_device") == "cuda:3", "target norm placement differs")
    require(placement.get("target_lm_head_device") == "cuda:3", "LM head placement differs")
    require(placement.get("target_rotary_devices") == ["cuda:1"], "rotary placement differs")
    require(placement.get("target_layer_devices") == expected_layers, "layer placement differs")
    require(placement.get("hf_device_map") == config["target_device_map"], "HF device map differs")
    devices = placement.get("cuda_devices")
    require(isinstance(devices, list) and len(devices) == 4, "CUDA inventory differs")
    devices = cast(list[dict[str, Any]], devices)
    require([device.get("index") for device in devices] == list(range(4)), "CUDA indices differ")
    require(all(device.get("name") == "NVIDIA H100 80GB HBM3" for device in devices), "GPU model differs")
    smoke_devices = smoke_placement.get("cuda_devices")
    require(isinstance(smoke_devices, list) and len(smoke_devices) == 4, "smoke CUDA inventory differs")
    smoke_devices = cast(list[dict[str, Any]], smoke_devices)
    expected_identity = [
        (device.get("index"), device.get("uuid"), device.get("name"), device.get("total_bytes"))
        for device in smoke_devices
    ]
    observed_identity = [
        (device.get("index"), device.get("uuid"), device.get("name"), device.get("total_bytes"))
        for device in devices
    ]
    require(observed_identity == expected_identity, "CUDA device identity differs from campaign")


def validate_execution_receipts(
    launch: dict[str, Any],
    supervisor: dict[str, Any],
    exit_record: dict[str, Any],
) -> None:
    expected_launch_command = [
        "python3",
        "-u",
        str(REMOTE_ROOT / "diagnostics-v2" / "supervise_v7_precision_diagnostic_v1.py"),
        "--script-sha256",
        DIAGNOSTIC_SCRIPT_SHA256,
    ]
    expected_child_command = [
        str(REMOTE_ROOT / "runtime-v2" / "bin" / "python"),
        "-u",
        str(REMOTE_ROOT / "diagnostics-v2" / "diagnose_v7_precision_v1.py"),
        "--root",
        str(REMOTE_ROOT),
        "--output",
        str(REMOTE_ROOT / "precision-diagnostic-v2"),
    ]
    require(launch.get("command") == expected_launch_command, "launch command differs")
    require(launch.get("pid") == supervisor.get("pid"), "launch/supervisor PID differs")
    require(supervisor.get("command") == expected_child_command, "diagnostic child command differs")
    require(supervisor.get("status") == "complete", "diagnostic supervisor incomplete")
    require(supervisor.get("exit_code") == 0, "diagnostic supervisor failed")
    require(exit_record.get("exit_code") == 0, "diagnostic exit differs")
    require(exit_record.get("worker_pid") == supervisor.get("worker_pid"), "worker PID binding differs")


def validate_provenance(evidence: Path, result_dir: Path, result: dict[str, Any]) -> dict[str, str]:
    require(sha256(DIAGNOSTIC_SCRIPT) == DIAGNOSTIC_SCRIPT_SHA256, "local diagnostic source differs")
    require(sha256(SUPERVISOR_SCRIPT) == SUPERVISOR_SCRIPT_SHA256, "local supervisor source differs")
    require(sha256(SOURCE_MANIFEST) == SOURCE_MANIFEST_SHA256, "local src-v6 manifest differs")
    diagnostics_manifest = read_json(DIAGNOSTICS_MANIFEST)
    require(
        diagnostics_manifest
        == {
            "version": "diagnostics-v2",
            "parent_campaign": CAMPAIGN,
            "parent_independent_audit_sha256": PARENT_AUDIT_SHA256,
            "parent_rejection_sha256": REJECTION_SHA256,
            "production_source_version": "src-v6",
            "files": {
                "diagnose_v7_precision_v1.py": DIAGNOSTIC_SCRIPT_SHA256,
                "mapper-drift-diagnostic-v1.py": "114848497c9d8341222b261b600ec8cc06b519f0525866dac42fb8971eb5b014",
                "supervise_v7_precision_diagnostic_v1.py": SUPERVISOR_SCRIPT_SHA256,
            },
        },
        "diagnostics manifest differs",
    )
    deployment = read_json(evidence / "diagnostics-v2-deployment.json")
    require(deployment.get("version") == "diagnostics-v2", "diagnostic deployment version differs")
    require(deployment.get("production_source_unchanged") == "src-v6", "production source changed")
    require(deployment.get("verified_files") == diagnostics_manifest["files"], "deployed diagnostic files differ")

    config_path = evidence / CAMPAIGN / "config.json"
    config = read_json(config_path)
    config_sha = sha256(config_path)
    rejection_path = evidence / CAMPAIGN / "development" / "REJECTED.json"
    cases_path = evidence / CAMPAIGN / "development" / "paired-cases.json"
    require(sha256(rejection_path) == REJECTION_SHA256, "parent rejection differs")
    require(sha256(cases_path) == PAIRED_CASES_SHA256, "frozen paired cases differ")
    require(not (evidence / CAMPAIGN / "final").exists(), "final artifacts exist")
    parent_audit_path = evidence / "independent-development-validation-v7.json"
    require(sha256(parent_audit_path) == PARENT_AUDIT_SHA256, "parent independent audit hash differs")
    parent_audit = read_json(parent_audit_path)
    require(parent_audit.get("protocol_valid") is True, "parent development protocol was invalid")
    require(parent_audit.get("scientific_acceptance_passed") is False, "parent development was accepted")
    require(parent_audit.get("verdict") == "REJECTED.json", "parent audit verdict differs")
    require(parent_audit.get("campaign") == CAMPAIGN, "parent audit campaign differs")
    require(parent_audit.get("checkpoint_sha256") == CHECKPOINT_SHA256, "parent audit checkpoint differs")
    supervisor = read_json(evidence / f"{CAMPAIGN}-supervisor.json")
    require(supervisor.get("status") == "development_rejected", "parent status differs")
    require(supervisor.get("source_version") == "src-v6", "parent source differs")
    require(supervisor.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256, "parent source binding differs")

    source_manifest = read_json(SOURCE_MANIFEST)
    source_provenance = result.get("source_provenance")
    require(
        source_provenance
        == {
            "source_version": "src-v6",
            "manifest_sha256": SOURCE_MANIFEST_SHA256,
            "files": source_manifest["files"],
        },
        "result source provenance differs",
    )
    public_path = evidence / "public-model-manifest.json"
    public = read_json(public_path)
    require(result.get("public_model_manifest_sha256") == sha256(public_path), "public model binding differs")
    for name in ("source", "target"):
        model = public[name]
        require(config[name] == model["path"], f"{name} model path differs")
        require(config[name].endswith("/" + model["revision"]), f"{name} revision differs")
        files = {entry["file"]: entry["sha256"] for entry in model["files"]}
        require(config["model_config_sha256"][name] == files["config.json"], f"{name} config differs")
    models = read_json(evidence / CAMPAIGN / "train" / "models.json")
    require(
        models["source"]["model_type"] == "llama"
        and models["source"]["num_hidden_layers"] == 32
        and models["target"]["model_type"] == "qwen2"
        and models["target"]["num_hidden_layers"] == 80,
        "frozen model geometry differs",
    )
    require(models.get("source_frozen") is True and models.get("target_frozen") is True, "language model freezing differs")
    require(models.get("target_device_map") == config["target_device_map"], "recorded model device map differs")

    train_done = read_json(evidence / CAMPAIGN / "train" / "DONE.json")
    selection = read_json(evidence / CAMPAIGN / "development" / "selection.json")
    require(train_done["checkpoint_sha256"][CHECKPOINT_FILE] == CHECKPOINT_SHA256, "train checkpoint binding differs")
    require(selection["checkpoint_sha256"] == CHECKPOINT_SHA256 and selection["step"] == CHECKPOINT_STEP, "selected checkpoint differs")
    expected_checkpoint = {
        "name": CHECKPOINT_NAME,
        "campaign": CAMPAIGN,
        "step": CHECKPOINT_STEP,
        "file": CHECKPOINT_FILE,
        "sha256": CHECKPOINT_SHA256,
        "checkpoint_path": str(REMOTE_ROOT / CAMPAIGN / "train" / "checkpoints" / CHECKPOINT_FILE),
        "config_path": str(REMOTE_ROOT / CAMPAIGN / "config.json"),
        "config_sha256": config_sha,
    }
    require(result.get("checkpoints") == [expected_checkpoint], "result checkpoint provenance differs")
    require(result.get("parent_rejection_sha256") == REJECTION_SHA256, "result rejection binding differs")
    require(result.get("diagnostic_script_sha256") == DIAGNOSTIC_SCRIPT_SHA256, "result source binding differs")

    launch = read_json(evidence / "precision-diagnostic-v2-launch.json")
    require(launch.get("script_sha256") == DIAGNOSTIC_SCRIPT_SHA256, "launch script binding differs")
    require(launch.get("supervisor_sha256") == SUPERVISOR_SCRIPT_SHA256, "launch supervisor binding differs")
    require(launch.get("source") == "diagnostics-v2" and launch.get("output") == "precision-diagnostic-v2", "launch target differs")
    diagnostic_supervisor = read_json(evidence / "precision-diagnostic-v2-supervisor.json")
    require(diagnostic_supervisor.get("script_sha256") == DIAGNOSTIC_SCRIPT_SHA256, "supervisor script differs")
    require(diagnostic_supervisor.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256, "supervisor source differs")
    require(
        diagnostic_supervisor.get("purpose") == "development-only diagnosis; no final or fair timing claim",
        "supervisor scope differs",
    )
    exit_record = read_json(evidence / "precision-diagnostic-v2-exit.json")
    validate_execution_receipts(launch, diagnostic_supervisor, exit_record)
    require(not (result_dir / "ERROR.json").exists(), "diagnostic error artifact exists")
    return {
        "config": config_sha,
        "paired_cases": sha256(cases_path),
        "parent_rejection": sha256(rejection_path),
        "parent_independent_audit": sha256(parent_audit_path),
        "public_model_manifest": sha256(public_path),
        "diagnostic_script": sha256(DIAGNOSTIC_SCRIPT),
        "diagnostic_supervisor": sha256(evidence / "precision-diagnostic-v2-supervisor.json"),
        "diagnostic_exit": sha256(evidence / "precision-diagnostic-v2-exit.json"),
        "diagnostic_launch": sha256(evidence / "precision-diagnostic-v2-launch.json"),
        "diagnostic_deployment": sha256(evidence / "diagnostics-v2-deployment.json"),
    }


def audit(evidence: Path, result_dir: Path) -> dict[str, Any]:
    result_path = result_dir / "result.json"
    rows_path = result_dir / "rows.jsonl"
    done_path = result_dir / "DONE.json"
    require(result_path.is_file() and rows_path.is_file() and done_path.is_file(), "completed artifacts missing")
    result = read_json(result_path)
    done = read_json(done_path)
    require(isinstance(result, dict) and isinstance(done, dict), "result or DONE is not an object")
    require_exact_keys(result, RESULT_KEYS, "result")
    artifact_hashes = validate_provenance(evidence, result_dir, result)
    require(
        done
        == {
            "schema_version": SCHEMA,
            "result_sha256": sha256(result_path),
            "rows_sha256": sha256(rows_path),
            "request_count": EXPECTED_REQUESTS,
            "final_data_read": False,
        },
        "DONE binding differs",
    )
    require(result.get("schema_version") == SCHEMA, "result schema differs")
    require(finite_nonnegative(result.get("time")), "result time is invalid")
    require(result.get("request_count") == EXPECTED_REQUESTS, "result request count differs")
    require(result.get("expected_request_count") == EXPECTED_REQUESTS, "expected request count differs")
    require(result.get("buckets") == list(BUCKETS), "result buckets differ")
    require(result.get("questions_per_bucket") == QUESTIONS_PER_BUCKET, "questions per bucket differ")
    require(result.get("arms") == list(ARMS), "result arms differ")
    require(result.get("allow_unchanged_counterfactual") is True, "counterfactual scope differs")
    require(result.get("final_data_read") is False, "result read final data")
    require(result.get("float32_matmul_precision") == "highest", "FP32 policy differs")
    require(result.get("cuda_matmul_allow_tf32") is False, "global TF32 policy differs")
    require(
        result.get("purpose") == "diagnose checkpoint-specific FP32/TF32/BF16 and dense/sparse development behavior",
        "diagnostic purpose differs",
    )
    require(
        result.get("timing_warning") == "All timing is synchronized diagnostic output, not a fair serving benchmark.",
        "timing warning differs",
    )
    require(result.get("variants") == expected_variant_records(), "variant declaration differs")
    config = read_json(evidence / CAMPAIGN / "config.json")
    smoke_placement = read_json(evidence / CAMPAIGN / "smoke" / "placement.json")
    require(isinstance(smoke_placement, dict), "smoke placement is invalid")
    validate_placement(result.get("runtime_placement"), config, smoke_placement)
    all_cases = read_json(evidence / CAMPAIGN / "development" / "paired-cases.json")
    cases = selected_cases(all_cases)
    require(result.get("selected_case_ids") == [case["id"] for case in cases], "selected case IDs differ")
    require(result.get("paired_case_sha256") == {CAMPAIGN: PAIRED_CASES_SHA256}, "paired case binding differs")
    rows = read_jsonl(rows_path)
    summary, gates = validate_rows(rows, cases, config_sha256=sha256(evidence / CAMPAIGN / "config.json"))
    require(result.get("summary") == summary, "producer summary differs from raw rows")
    require(result.get("rows_sha256") == sha256(rows_path), "result row hash differs")
    numerical = result.get("numerical_diagnostics")
    require(isinstance(numerical, dict) and set(numerical) == {CHECKPOINT_NAME}, "numerical diagnostics differ")
    numerical = cast(dict[str, Any], numerical)
    require_finite_tree(numerical, "numerical_diagnostics")
    checkpoint_numerical = numerical[CHECKPOINT_NAME]
    require(isinstance(checkpoint_numerical, dict), "checkpoint numerical diagnostics differ")
    checkpoint_numerical = cast(dict[str, Any], checkpoint_numerical)
    require(set(checkpoint_numerical.get("predictions", {})) == {"1024", "8192"}, "prediction diagnostics differ")
    artifact_hashes.update({"result": sha256(result_path), "rows": sha256(rows_path), "done": sha256(done_path)})
    return {
        "schema_version": VALIDATION_SCHEMA,
        "validation_passed": True,
        "scope": {
            "development_only_precision_diagnostic": True,
            "fair_speed_benchmark": False,
            "final_acceptance": False,
            "general_language_capability": False,
            "synthetic_recall_only": True,
        },
        "request_count": len(rows),
        "frozen_cases": len(cases),
        "recomputed_summary": summary,
        "diagnostic_gates": gates,
        "checks": {
            "complete_unique_ordered_matrix": True,
            "exact_case_labels_and_correctness_recomputed": True,
            "emitted_token_and_eos_geometry_valid": True,
            "dense_sparse_outputs_compared_per_precision": True,
            "all_logits_and_numerical_metrics_finite": True,
            "provenance_models_and_placement_bound": True,
            "diagnostic_only_scope_retained": True,
        },
        "artifact_sha256": artifact_hashes,
        "limitations": [
            "This is a frozen development-only synthetic eight-record recall diagnostic at 1K and 8K; it is not final or a general-language evaluation.",
            "Synchronized row timings are validated only as finite diagnostic metadata and are not interpreted as fair serving latency.",
            "Generated token IDs and EOS termination are checked for internal geometry and dense/sparse equality; model payloads are bound through the public manifest rather than reloaded or retokenized locally.",
        ],
        "validator_sha256": sha256(Path(__file__).resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.evidence_root.resolve(), args.result_dir.resolve())
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
