#!/usr/bin/env python3
"""Fail-closed, one-step numerical qualification for the tiny streamed mapper.

The runner does not alter the historical smoke/diagnostic code.  It records
their strict elementwise results, but qualifies only the predeclared global
norm contract after binding raw converter-isolation checks from an independent
crossing report.  It never claims bitwise parity, trajectory equivalence,
capacity, model quality, or a specific cause for numerical differences.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterator

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gpu_parity_diagnostic as diagnostic  # noqa: E402 - campaign-local import requires HERE on sys.path
import gpu_parity_smoke as original  # noqa: E402 - campaign-local import requires HERE on sys.path
import run_training as training  # noqa: E402 - campaign-local import requires HERE on sys.path
import torch  # noqa: E402 - keep all campaign imports after the path bootstrap


SCHEMA = "long-context-numerical-qualification/v1"
POLICY_PATH = HERE / "numerical_qualification_policy.json"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
FLAGS = {
    "diagnostic_only": True,
    "numerical_qualification_only": True,
    "bitwise_equivalence_claimed": False,
    "trajectory_equivalence_claimed": False,
    "capacity_verified": False,
    "scientific_quality_result": False,
    "no_public_checkpoint_loaded": True,
    "no_private_input_read": True,
}
EXPECTED_CONTEXTS = (0, 1, 2, 3)
EXPECTED_CACHE_LAYERS = ("0", "1")
EXPECTED_CACHE_KINDS = ("key", "value")
EXPECTED_GRADIENTS = ("down", "up")
EXPECTED_CROSSING_METRICS = ("ce", "hinge", "loss", "gradient_norm")
EXPECTED_OBJECTIVE_METRICS = ("ce", "mse", "hinge", "loss", "gradient_norm")
EXPECTED_CROSSING_SUMMARY = {"contexts": 4, "questions_per_variant": 32, "supervised_tokens_per_variant": 64}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if value.get("schema_version") != "long-context-numerical-qualification-policy/v1":
        raise ValueError("unexpected numerical-qualification policy schema")
    seeds = value.get("predeclared_seeds")
    prefixes = value.get("predeclared_prefix_token_sets")
    chunks = value.get("predeclared_chunk_sizes")
    if seeds != [2026101001, 2026101002, 2026101003] or prefixes != [[7, 9, 6, 8], [17, 19, 14, 16]] or chunks != [3, 8]:
        raise ValueError("predeclared numerical-qualification matrix differs")
    if value.get("configuration_count") != len(seeds) * len(prefixes) * len(chunks):
        raise ValueError("policy configuration count differs from matrix")
    qualification = value.get("qualification", {})
    if qualification.get("gradient_relative_l2_max") != original.TOLERANCES["gradient"]["relative_l2"]:
        raise ValueError("gradient global norm bound differs from original policy")
    if qualification.get("adamw_update_relative_l2_max") != original.TOLERANCES["update"]["relative_l2"]:
        raise ValueError("AdamW global norm bound differs from original policy")
    if value.get("crossing_evidence_contract", {}).get("required_raw_pairs") != [
        "B_full_new__versus__A_full_old", "D_streamed__versus__C_chunked_old"
    ]:
        raise ValueError("crossing raw-pair contract is empty or differs from the predeclared policy")
    return value


def matrix(policy: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"seed": seed, "prefix_tokens": prefix, "chunk_tokens": chunk}
        for seed in policy["predeclared_seeds"]
        for prefix in policy["predeclared_prefix_token_sets"]
        for chunk in policy["predeclared_chunk_sizes"]
    ]


def _crossing_pair_passes(result: dict[str, Any], pair: str) -> bool:
    """Check the raw, predeclared converter-isolation pair without naming a cause."""

    forward = result.get("forward_crossing")
    gradients = result.get("gradient_crossing")
    if not isinstance(forward, list) or len(forward) != len(EXPECTED_CONTEXTS) or not isinstance(gradients, dict):
        return False
    for expected_context, context in zip(EXPECTED_CONTEXTS, forward, strict=True):
        if not isinstance(context, dict) or context.get("context") != expected_context:
            return False
        cache_pairs = context.get("bf16_cache")
        if not isinstance(cache_pairs, dict):
            return False
        cache_layers = cache_pairs.get(pair)
        if not isinstance(cache_layers, dict) or set(cache_layers) != set(EXPECTED_CACHE_LAYERS):
            return False
        for layer in EXPECTED_CACHE_LAYERS:
            values = cache_layers[layer]
            if not isinstance(values, dict) or set(values) != set(EXPECTED_CACHE_KINDS):
                return False
            if not all(strict_crossing_leaf_passes(values[kind], "cache") for kind in EXPECTED_CACHE_KINDS):
                return False
    comparison = gradients.get(pair)
    if not isinstance(comparison, dict):
        return False
    gradients_by_name = comparison.get("clipped_gradients")
    metrics = comparison.get("metrics")
    return (
        isinstance(gradients_by_name, dict)
        and set(gradients_by_name) == set(EXPECTED_GRADIENTS)
        and all(strict_crossing_leaf_passes(gradients_by_name[name], "gradient") for name in EXPECTED_GRADIENTS)
        and strict_crossing_leaf_passes(comparison.get("logits"), "logits")
        and isinstance(metrics, dict)
        and set(metrics) == set(EXPECTED_CROSSING_METRICS)
        and all(strict_crossing_leaf_passes(metrics[name], "metrics") for name in EXPECTED_CROSSING_METRICS)
    )


def numerical_leaf_passes(value: Any, kind: str) -> bool:
    """Check actual finite norm errors against the unchanged kind-specific limit."""

    if not isinstance(value, dict) or value.get("finite") is not True:
        return False
    tolerance = original.TOLERANCES[kind]
    if value.get("tolerance") != tolerance:
        return False
    for field in ("relative_l2_error", "max_abs_error", "error_l2_norm", "left_l2_norm", "reference_l2_norm"):
        numeric = value.get(field)
        if isinstance(numeric, bool) or not isinstance(numeric, (float, int)) or not math.isfinite(numeric) or numeric < 0:
            return False
    recomputed = value["error_l2_norm"] / max(value["reference_l2_norm"], 1e-30)
    return (
        math.isfinite(recomputed)
        and recomputed <= tolerance["relative_l2"]
        and value["relative_l2_error"] <= tolerance["relative_l2"]
        and math.isclose(value["relative_l2_error"], recomputed, rel_tol=1e-12, abs_tol=1e-15)
    )


def strict_crossing_leaf_passes(value: Any, kind: str) -> bool:
    """Strict crossing/metric leaves also require their elementwise checks."""

    return numerical_leaf_passes(value, kind) and all(
        value.get(field) is True
        for field in ("elementwise_passed", "relative_l2_passed", "original_thresholds_passed")
    )


def crossing_source_index() -> dict[str, dict[str, str]]:
    """Current helpers that the crossing evidence must pin by filename and hash."""

    sources = original.source_index()
    for filename in (Path(__file__).with_name("gpu_mapper_crossing.py"), Path(diagnostic.__file__).resolve(), Path(training.__file__).resolve()):
        sources[filename.name] = {"path": str(filename), "sha256": sha(filename)}
    return sources


def load_crossing_evidence(path: Path, expected_sha256: str, policy: dict[str, Any]) -> dict[str, Any]:
    """Bind an immutable crossing DONE file and verify its declared raw observations."""

    if not path.is_file() or path.is_symlink():
        raise ValueError("crossing DONE evidence must be a regular JSON file")
    if not HEX64.fullmatch(expected_sha256):
        raise ValueError("crossing DONE SHA-256 must be 64 lowercase hexadecimal characters")
    actual_sha256 = sha(path)
    if actual_sha256 != expected_sha256:
        raise ValueError("crossing DONE SHA-256 does not match --crossing-done-sha256")
    value = json.loads(path.read_text())
    contract = policy["crossing_evidence_contract"]
    if value.get("schema_version") != contract["done_schema_version"] or value.get("status") != contract["done_status"]:
        raise ValueError("crossing DONE schema or completion status is invalid")
    if value.get(contract["done_required_boolean_field"]) is not True:
        raise ValueError("crossing DONE lacks diagnostics_completed=true")
    for field in contract["done_required_hash_fields"]:
        if not isinstance(value.get(field), str) or not HEX64.fullmatch(value[field]):
            raise ValueError(f"crossing DONE has invalid {field}")
    source_hashes = value.get(contract["done_required_source_field"])
    if not isinstance(source_hashes, dict) or not source_hashes or any(
        not isinstance(item, dict) or not isinstance(item.get("sha256"), str) or not HEX64.fullmatch(item["sha256"])
        for item in source_hashes.values()
    ):
        raise ValueError("crossing DONE has invalid source_sha256 index")
    result_path = path.parent / "RESULT.json"
    reservation_path = path.parent / "RESERVED.json"
    if not result_path.is_file() or not reservation_path.is_file() or result_path.is_symlink() or reservation_path.is_symlink():
        raise ValueError("crossing DONE must be alongside regular RESULT.json and RESERVED.json files")
    if (path.parent / "FAILED.json").exists():
        raise ValueError("crossing evidence directory contains FAILED.json")
    if sha(result_path) != value["result_sha256"] or sha(reservation_path) != value["reservation_sha256"]:
        raise ValueError("crossing DONE artifact hashes do not bind RESULT.json and RESERVED.json")
    result = json.loads(result_path.read_text())
    if result.get("schema_version") != contract["done_schema_version"] or result.get("status") != contract["result_status"]:
        raise ValueError("crossing RESULT schema or completion status is invalid")
    if result.get("source_sha256") != source_hashes or result.get("reservation_sha256") != value["reservation_sha256"]:
        raise ValueError("crossing RESULT does not match the DONE source or reservation binding")
    if result.get("no_public_checkpoint_loaded") is not True or result.get("no_private_input_read") is not True:
        raise ValueError("crossing RESULT lacks public-tiny input provenance flags")
    if any(result.get(key) != expected for key, expected in EXPECTED_CROSSING_SUMMARY.items()) or result.get("cuda_sharding_verified") is not True:
        raise ValueError("crossing RESULT does not prove the required CUDA 4-context/32-question geometry")
    if not isinstance(result.get("finished"), (float, int)) or not math.isfinite(float(result["finished"])):
        raise ValueError("crossing RESULT has no finite completion timestamp")
    reservation = json.loads(reservation_path.read_text())
    if (
        reservation.get("schema_version") != contract["done_schema_version"]
        or reservation.get("status") != "reserved"
        or reservation.get("machine_sha256") != original.MACHINE_SHA256
        or reservation.get("source_sha256") != source_hashes
        or not isinstance(reservation.get("started"), (float, int))
        or not math.isfinite(float(reservation["started"]))
        or float(reservation["started"]) > float(result["finished"])
    ):
        raise ValueError("crossing RESERVED host, source, or chronology binding is invalid")
    current_sources = crossing_source_index()
    if any(source_hashes.get(name, {}).get("sha256") != item["sha256"] for name, item in current_sources.items()):
        raise ValueError("crossing evidence does not pin the current shared helpers and run_training.py")
    required_pairs = contract["required_raw_pairs"]
    pair_results = {pair: _crossing_pair_passes(result, pair) for pair in required_pairs}
    if not all(pair_results.values()):
        raise ValueError("crossing raw converter-isolation checks did not pass original strict thresholds")
    return {
        "done_path": str(path.resolve()),
        "done_sha256": actual_sha256,
        "result_path": str(result_path.resolve()),
        "result_sha256": value["result_sha256"],
        "reservation_sha256": value["reservation_sha256"],
        "source_sha256": source_hashes,
        "crossing_finished": float(result["finished"]),
        "raw_pair_checks": pair_results,
    }


@contextmanager
def configured_original(seed: int, prefix_tokens: list[int], chunk_tokens: int) -> Iterator[None]:
    old = original.SEED, original.CONTEXT_TOKENS, original.CHUNK_TOKENS
    original.SEED, original.CONTEXT_TOKENS, original.CHUNK_TOKENS = seed, tuple(prefix_tokens), chunk_tokens
    try:
        yield
    finally:
        original.SEED, original.CONTEXT_TOKENS, original.CHUNK_TOKENS = old


def fresh_models(seed: int, *, fp32: bool) -> tuple[Any, Any]:
    """Construct the same seeded tiny frame, in BF16 or GPU FP32."""

    with configured_original(seed, [7, 9, 6, 8], 3):
        if not fp32:
            return original.tiny_models(cuda=True)
        source, target = original.tiny_models(cuda=False)
    source.to("cuda:0")
    target = original.dispatch_model(
        target,
        device_map=dict(original.RECEIVER_MAP),
        skip_keys=["past_key_values"],
        force_hooks=True,
    )
    return source, target


def frozen_hashes(source: Any, target: Any) -> dict[str, str]:
    return {"source": original.state_hash(source), "target": original.state_hash(target)}


def state_dtype_summary(module: Any) -> dict[str, list[str]]:
    """Report actual tensor dtypes without labelling this mixed frame end-to-end FP32."""

    return {
        "parameter_dtypes": sorted({str(value.dtype) for value in module.parameters()}),
        "buffer_dtypes": sorted({str(value.dtype) for value in module.buffers()}),
    }


def capture_checks_pass(checks: Any) -> bool:
    """Validate the compact schema that compare_captures emits after its own strict checks."""

    if not isinstance(checks, list) or len(checks) != len(EXPECTED_CONTEXTS):
        return False
    tolerance = original.TOLERANCES["capture"]
    for expected_context, report in zip(EXPECTED_CONTEXTS, checks, strict=True):
        if not isinstance(report, dict) or report.get("context") != expected_context:
            return False
        if report.get("source_sparse_no_dense_verified") is not True:
            return False
        for kind in ("source", "target"):
            comparison = report.get(kind)
            if not isinstance(comparison, dict) or comparison.get("tolerance") != tolerance:
                return False
            relative = comparison.get("relative_l2_error")
            maximum = comparison.get("max_abs_error")
            shape = comparison.get("shape")
            if not isinstance(relative, (float, int)) or not math.isfinite(relative) or relative > tolerance["relative_l2"]:
                return False
            if not isinstance(maximum, (float, int)) or not math.isfinite(maximum) or maximum < 0:
                return False
            if not isinstance(shape, list) or not shape or any(not isinstance(item, int) or item <= 0 for item in shape):
                return False
    return True


def precision_report(source: Any, target: Any, mapper: Any, captures: Any, cache: Any) -> dict[str, Any]:
    pairs = list(original.mapper_module.pairs(cache))
    if not pairs:
        raise AssertionError("cache dtype probe produced no layers")
    return {
        "frozen_source": state_dtype_summary(source),
        "frozen_receiver": state_dtype_summary(target),
        "mapper": state_dtype_summary(mapper),
        "capture": {
            "source_dtypes": sorted({str(capture["source"].dtype) for capture in captures}),
            "target_dtypes": sorted({str(capture["target"].dtype) for capture in captures}),
            "devices": sorted({str(value.device) for capture in captures for value in capture.values()}),
        },
        "cache_probe": {
            "layers": len(pairs),
            "key_dtypes": sorted({str(key.dtype) for key, _ in pairs}),
            "value_dtypes": sorted({str(value.dtype) for _, value in pairs}),
            "key_devices": sorted({str(key.device) for key, _ in pairs}),
            "value_devices": sorted({str(value.device) for _, value in pairs}),
            "uses_actual_chunked_cache_builder": True,
            "use_checkpoint": False,
        },
        "not_end_to_end_fp32": True,
    }


def update_variant(mapper: Any, target: Any, captures: Any, groups: Any, *, streamed: bool, chunk_tokens: int) -> dict[str, Any]:
    initial = {name: value.detach().cpu().clone() for name, value in mapper.state_dict().items()}
    optimizer = original.RecordingAdamW([mapper.down, mapper.up], **original.OPTIMIZER)
    if streamed:
        result = original.runtime.streamed_four_context_update(
            mapper, target, captures, groups, optimizer, token_chunk_size=chunk_tokens, use_checkpoint=True
        )
        metrics = {key: value for key, value in asdict(result).items() if key in {"ce", "mse", "hinge", "loss", "gradient_norm"}}
    else:
        metrics = diagnostic.full_update(mapper, target, captures, groups, optimizer, batched=False, use_cache=False)
    if any(not math.isfinite(value) for value in metrics.values()):
        raise AssertionError("variant produced a nonfinite metric")
    frozen_before = {
        name: original.tensor_hash(value)
        for name, value in initial.items()
        if name not in {"down", "up"}
    }
    frozen_after = {
        name: original.tensor_hash(value)
        for name, value in mapper.state_dict().items()
        if name not in {"down", "up"}
    }
    frozen_before_sha256 = hashlib.sha256(json.dumps(frozen_before, sort_keys=True).encode()).hexdigest()
    frozen_after_sha256 = hashlib.sha256(json.dumps(frozen_after, sort_keys=True).encode()).hexdigest()
    if frozen_after != frozen_before or any(parameter.grad is not None for parameter in mapper.parameters() if not parameter.requires_grad):
        raise AssertionError("frozen mapper state changed")
    gradients = dict(zip(("down", "up"), optimizer.recorded_gradients, strict=True))
    deltas = {name: getattr(mapper, name).detach().cpu() - initial[name] for name in ("down", "up")}
    initial_index = {name: original.tensor_hash(value) for name, value in initial.items()}
    initial_sha256 = hashlib.sha256(json.dumps(initial_index, sort_keys=True).encode()).hexdigest()
    return {
        "metrics": metrics,
        "gradients": gradients,
        "deltas": deltas,
        "initial_sha256": initial_sha256,
        "frozen_mapper_state_sha256_before": frozen_before_sha256,
        "frozen_mapper_state_sha256_after": frozen_after_sha256,
        "frozen_mapper_state_unchanged": True,
    }


def strict_original_pass(record: dict[str, Any]) -> bool:
    return diagnostic.all_thresholds_passed({key: record[key] for key in ("metrics", "clipped_gradients", "adamw_deltas")})


def global_norm_pass(record: dict[str, Any], policy: dict[str, Any]) -> bool:
    limits = policy["qualification"]
    metrics = record.get("metrics")
    gradients = record.get("clipped_gradients")
    updates = record.get("adamw_deltas")
    if not isinstance(metrics, dict) or set(metrics) != set(EXPECTED_OBJECTIVE_METRICS):
        return False
    if not isinstance(gradients, dict) or set(gradients) != set(EXPECTED_GRADIENTS):
        return False
    if not isinstance(updates, dict) or set(updates) != set(EXPECTED_GRADIENTS):
        return False
    if not all(strict_crossing_leaf_passes(item, "metrics") for item in metrics.values()):
        return False
    return all(numerical_leaf_passes(item, "gradient") and item["relative_l2_error"] <= limits["gradient_relative_l2_max"] for item in gradients.values()) and all(
        numerical_leaf_passes(item, "update") and item["relative_l2_error"] <= limits["adamw_update_relative_l2_max"] for item in updates.values()
    )


def elementwise_failures(value: Any, path: str = "") -> list[str]:
    if isinstance(value, dict):
        if "elementwise_passed" in value:
            return [] if value["elementwise_passed"] else [path or "root"]
        return [failure for key, child in value.items() for failure in elementwise_failures(child, f"{path}.{key}" if path else key)]
    if isinstance(value, list):
        return [failure for index, child in enumerate(value) for failure in elementwise_failures(child, f"{path}[{index}]")]
    return []


def evaluate_configuration(config: dict[str, Any], policy: dict[str, Any], *, fp32: bool) -> dict[str, Any]:
    """Evaluate one fresh, seeded frame.  Tests can exercise this only on admitted GPUs."""

    seed, prefixes, chunk = config["seed"], config["prefix_tokens"], config["chunk_tokens"]
    with configured_original(seed, prefixes, chunk):
        source, target = fresh_models(seed, fp32=fp32)
        before = frozen_hashes(source, target)
        placement = original.placement(target, require_cuda=True)
        captures, capture_checks = original.compare_captures(source, target)
        if not capture_checks_pass(capture_checks):
            raise AssertionError("capture report did not satisfy the original capture schema and tolerance")
        groups = original.question_groups()
        device = torch.device("cuda:0")
        full_a = original.fresh_mapper(device)
        full_b = original.fresh_mapper(device)
        streamed = original.fresh_mapper(device)
        if original.state_hash(full_a) != original.state_hash(full_b) or original.state_hash(full_a) != original.state_hash(streamed):
            raise AssertionError("fresh mapper initial states differ")
        with torch.no_grad():
            cache_probe = original.runtime.build_mapped_cache_chunked(
                full_a, captures[0]["source"], target, token_chunk_size=chunk, use_checkpoint=False
            )
            dtypes = precision_report(source, target, full_a, captures, cache_probe)
        del cache_probe
        reference = update_variant(full_a, target, captures, groups, streamed=False, chunk_tokens=chunk)
        control = update_variant(full_b, target, captures, groups, streamed=False, chunk_tokens=chunk)
        actual = update_variant(streamed, target, captures, groups, streamed=True, chunk_tokens=chunk)
        control_comparison = diagnostic.compare_variants(control, reference)
        execution_comparison = diagnostic.compare_variants(actual, reference)
        after = frozen_hashes(source, target)
        if before != after or any(parameter.grad is not None for model in (source, target) for parameter in model.parameters()):
            raise AssertionError("frozen source/target state or gradients changed")
        if original.placement(target, require_cuda=True) != placement:
            raise AssertionError("target placement changed")
        return {
            "config": config,
            "precision": "fp32" if fp32 else "bf16",
            "capture_checks": capture_checks,
            "capture_checks_passed": True,
            "dtype_evidence": dtypes,
            "fresh_full_control": control_comparison,
            "streamed_vs_fresh_full": execution_comparison,
            "fresh_full_control_original_strict_passed": strict_original_pass(control_comparison),
            "streamed_vs_fresh_full_global_norm_passed": global_norm_pass(execution_comparison, policy),
            "streamed_vs_fresh_full_original_strict_passed": strict_original_pass(execution_comparison),
            "fresh_full_control_elementwise_failures": elementwise_failures(control_comparison),
            "streamed_vs_fresh_full_elementwise_failures": elementwise_failures(execution_comparison),
            "frozen_models_sha256_before": before,
            "frozen_models_sha256_after": after,
            "frozen_model_gradients_absent": True,
            "frozen_mapper_state_unchanged": all(
                value["frozen_mapper_state_unchanged"] for value in (reference, control, actual)
            ),
            "frozen_mapper_state_sha256": {
                name: {
                    "before": value["frozen_mapper_state_sha256_before"],
                    "after": value["frozen_mapper_state_sha256_after"],
                }
                for name, value in (("fresh_full_reference", reference), ("fresh_full_control", control), ("streamed", actual))
            },
            "receiver_modules": placement,
        }


def evaluate_matrix(policy: dict[str, Any], emit: Any, progress: dict[str, Any]) -> dict[str, Any]:
    records = []
    for index, config in enumerate(matrix(policy)):
        progress.update(stage="configuration", current_configuration=index, current_config=config)
        fp32 = evaluate_configuration(config, policy, fp32=True)
        bf16 = evaluate_configuration(config, policy, fp32=False)
        record = {
            "config": config,
            "gpu_fp32_mathematical_parity_passed": fp32["fresh_full_control_original_strict_passed"] and fp32["streamed_vs_fresh_full_original_strict_passed"],
            "bf16_fresh_full_control_passed": bf16["fresh_full_control_original_strict_passed"],
            "bf16_numerical_qualification_passed": bf16["streamed_vs_fresh_full_global_norm_passed"],
            "fp32": fp32,
            "bf16": bf16,
        }
        record["passed"] = all(record[key] for key in ("gpu_fp32_mathematical_parity_passed", "bf16_fresh_full_control_passed", "bf16_numerical_qualification_passed"))
        records.append(record)
        emit(f"configuration-{index:02d}", record)
        progress["completed_configurations"] = [
            {"config": item["config"], "passed": item["passed"]} for item in records
        ]
        gc.collect()
        torch.cuda.empty_cache()
    return {"records": records, "all_predeclared_configurations_passed": all(record["passed"] for record in records)}


def source_index() -> dict[str, dict[str, str]]:
    sources = original.source_index()
    for path in (Path(__file__).resolve(), Path(diagnostic.__file__).resolve(), Path(training.__file__).resolve(), POLICY_PATH):
        sources[path.name] = {"path": str(path), "sha256": sha(path)}
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crossing-done", type=Path, required=True)
    parser.add_argument("--crossing-done-sha256", required=True)
    args = parser.parse_args()
    policy = load_policy()
    crossing = load_crossing_evidence(args.crossing_done, args.crossing_done_sha256, policy)
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != original.MACHINE_SHA256:
        raise ValueError("original A100 host pre-CUDA admission required")
    leases = original.verify_leases(os.environ)
    output = original.validate_output(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA numbering must be preserved")
    sources = source_index()
    if any(not Path(item["path"]).is_relative_to(original.ROOT) for item in sources.values()):
        raise ValueError("qualification source must originate in campaign root")
    versions = training.verify_runtime_versions()
    training.configure_numerical_policy()
    output.mkdir()
    started = time.time()
    if crossing["crossing_finished"] > started:
        raise ValueError("qualification reservation cannot predate the bound crossing completion")
    original.write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "status": "reserved", "started": started, "machine_sha256": original.MACHINE_SHA256, "policy": policy, "crossing_evidence": crossing, "leases": leases, "source_sha256": sources, "runtime": versions, **FLAGS})
    reports = output / "reports"
    reports.mkdir()
    progress: dict[str, Any] = {"stage": "device_admission", "completed_configurations": []}
    try:
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(index) for index in range(8)):
            raise ValueError("eight admitted A100 devices required")
        for index in range(8):
            torch.cuda.reset_peak_memory_stats(index)
        def emit(name: str, record: dict[str, Any]) -> None:
            original.write_new(reports / f"{name}.json", {"schema_version": SCHEMA, "report": record, **FLAGS})
        outcome = evaluate_matrix(policy, emit, progress)
        if not outcome["all_predeclared_configurations_passed"]:
            raise AssertionError("one or more predeclared numerical qualification configurations failed")
        if source_index() != sources or original.verify_leases(os.environ) != leases:
            raise AssertionError("source or lease state changed during qualification")
        result = {"schema_version": SCHEMA, "status": "qualified_one_step_numerically", "finished": time.time(), "policy": policy, "crossing_evidence": crossing, "runtime": versions, "source_sha256": sources, "matrix": outcome, **FLAGS}
        original.write_new(output / "RESULT.json", result)
        original.write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": "qualified_one_step_numerically",
            "all_predeclared_configurations_passed": True, "result_sha256": sha(output / "RESULT.json"),
            "reservation_sha256": sha(output / "RESERVED.json"), "finished": time.time(), **FLAGS})
    except BaseException as exc:
        original.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "status": "partial", "progress": progress,
            "policy": policy, "crossing_evidence": crossing, **FLAGS})
        original.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished": time.time(),
            "error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "partial_sha256": sha(output / "PARTIAL.json"), "reservation_sha256": sha(output / "RESERVED.json"), **FLAGS})
        raise


if __name__ == "__main__":
    main()
