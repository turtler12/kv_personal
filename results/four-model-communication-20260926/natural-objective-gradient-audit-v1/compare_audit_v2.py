"""Fail-closed replay and prospective classification for the gradient audit."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "natural-objective-gradient-audit-comparison/v2"
BUCKETS = ("approximately-256", "approximately-512")
COMPONENTS = ("ce", "kl", "mse")
GROUPS = {"encoder": ["encoder"], "decoder_bias": ["decoder", "bias"],
          "residual": ["residual_down", "residual_up"],
          "film": ["film_scale_weight", "film_scale_bias",
                   "film_shift_weight", "film_shift_bias"]}
OLD_COMPARATOR_SHA256 = "bb550fab1897a202dea593e8a6179830c37aa1d01b4a872761626fb38c0c2a88"
HERE = Path(__file__).resolve().parent


class ComparisonError(ValueError):
    """Completed audit evidence is incomplete or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}


def _json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSON file: {path}")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON: {path}") from error


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ComparisonError(f"missing regular JSONL file: {path}")
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSONL: {path}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ComparisonError("measurement rows must be objects")
    return rows


def _finite(value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ComparisonError("numeric evidence is nonfinite")
    result = float(value)
    if positive and result <= 0:
        raise ComparisonError("numeric evidence must be positive")
    return result


def _manifest_value(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("finite") is not True:
        raise ComparisonError(f"{label} manifest is nonfinite")
    body = dict(value)
    observed = body.pop("manifest_sha256", None)
    tensors = value.get("tensors")
    if (observed != canonical(body) or not isinstance(tensors, list) or not tensors
            or value.get("tensor_count") != len(tensors)
            or any(not isinstance(row, dict) or row.get("finite") is not True for row in tensors)):
        raise ComparisonError(f"{label} manifest changed")
    return value


def _manifest(path: Path, *, label: str) -> dict[str, Any]:
    return _manifest_value(_json(path), label=label)


def _cleanup(path: Path, *, label: str) -> None:
    if _json(path) != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ComparisonError(f"{label} cleanup is not strict zero")


def _bound(record: Any, *, label: str) -> dict[str, Any]:
    if (not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}
            or not isinstance(record["path"], str) or not record["path"]
            or isinstance(record["bytes"], bool) or not isinstance(record["bytes"], int)
            or record["bytes"] <= 0 or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64):
        raise ComparisonError(f"{label} binding changed")
    return record


def _validate_control(root: Path) -> None:
    control = _json(root / "default-weight-control.json")
    if (control.get("control") != "frozen_untrained_mapper"
            or control.get("adapter_class") != "PositionAwareAdapter"
            or control.get("dimensions") != {
                "source_layers": 36, "source_width": 2048, "target_layers": 32,
                "target_width": 6144, "rank": 256, "residual_rank": 64}
            or control.get("seed") != 2026093004 or control.get("dtype") != "float32"
            or control.get("copied_buffers")
            != ["selected", "x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("normalization_buffers")
            != ["x_mean", "x_scale", "y_mean", "y_scale"]
            or control.get("parameter_initialization") != "adapter_class_default_initialization"
            or control.get("endpoint_parameters_copied") is not False
            or control.get("buffer_values_equal") is not True
            or control.get("buffer_storage_aliased") is not False
            or control.get("parameter_storage_aliased") is not False
            or control.get("training") is not False
            or control.get("all_parameters_frozen") is not True):
        raise ComparisonError("default mapper control changed")


def _validate_progress(rows: Sequence[Mapping[str, Any]]) -> None:
    expected = [
        *(("source_capture", index, 32) for index in range(1, 33)),
        *(("parent", index, 32) for index in range(1, 33)),
        *(("endpoint", index, 32) for index in range(1, 33)),
    ]
    observed = [(row.get("progress", {}).get("stage"),
                 row.get("progress", {}).get("completed"),
                 row.get("progress", {}).get("total")) for row in rows
                if row.get("progress", {}).get("stage") in {"source_capture", "parent", "endpoint"}]
    if observed != expected:
        raise ComparisonError("audit progress order changed")


def _load_old_validator() -> Any:
    path = HERE.parent / "native-relative-transfer-v1/compare_results.py"
    if sha(path) != OLD_COMPARATOR_SHA256:
        raise ComparisonError("frozen preservation validator changed")
    name = "gradient_audit_frozen_row_validator"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ComparisonError("cannot load frozen preservation validator")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def _inputs() -> tuple[dict[str, Any], dict[str, Any], Path]:
    protocol_path = HERE / "protocol-gh200-v1.json"
    protocol = _json(protocol_path)
    payload = _json(HERE / "cases-v1.json")
    if (protocol.get("schema") != "natural-objective-gradient-audit-protocol/v1"
            or protocol.get("data", {}).get("sha256") != sha(HERE / "cases-v1.json")
            or protocol.get("plan", {}).get("sha256") != sha(HERE / "PLAN.md")
            or protocol.get("design_review", {}).get("sha256") != sha(
                HERE.parent / "natural-scale-pilot-v1/GRADIENT-AUDIT-DESIGN-REVIEW.md")
            or protocol.get("case_count") != 32 or protocol.get("train_cases") != 32
            or protocol.get("dev_cases") != 0 or protocol.get("updates") != 0
            or protocol.get("training_authorized") is not False
            or protocol.get("optimizer_authorized") is not False
            or protocol.get("checkpoint_labels") != ["parent", "endpoint"]
            or protocol.get("gradient_groups") != GROUPS
            or protocol.get("objective") != {"ce": 1.0, "kl_native_to_mapped": 1.0,
                                               "normalized_prefix_cache_mse": 0.02}
            or protocol.get("decision_rules") != {
                "analytic_equal_ce_kl_optimum_mean_kl_gate": 0.02,
                "required_buckets": ["approximately-256", "approximately-512"],
                "classification_if_both_bucket_means_strictly_above_gate":
                    "EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH",
                "classification_otherwise":
                    "OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT"}):
        raise ComparisonError("frozen protocol decision contract changed")
    scale = _json(HERE / "upload-v1/scale-comparison-v1.json")
    if (scale.get("decision", {}).get("classification")
            != "2048_UNIQUE_SCHEDULE_NOT_SUPPORTED"):
        raise ComparisonError("scale prerequisite changed")
    import prepare_data
    prepare_data.validate_payload(payload)
    return protocol, payload, protocol_path


def _validate_norm(record: Any, *, positive: bool) -> tuple[float, float]:
    if not isinstance(record, dict) or set(record) != {"norm", "norm_squared"}:
        raise ComparisonError("gradient norm record changed")
    norm = _finite(record["norm"], positive=positive)
    square = _finite(record["norm_squared"], positive=positive)
    if abs(norm * norm - square) > max(1e-10, 1e-8 * square):
        raise ComparisonError("gradient norm arithmetic changed")
    return norm, square


def _validate_pair(record: Any, *, required_defined: bool) -> None:
    if not isinstance(record, dict) or set(record) != {
            "dot_product", "left_norm_squared", "right_norm_squared", "cosine_defined",
            "cosine"}:
        raise ComparisonError("gradient pair record changed")
    dot = _finite(record["dot_product"])
    left = _finite(record["left_norm_squared"])
    right = _finite(record["right_norm_squared"])
    defined = left > 0 and right > 0
    if (left < 0 or right < 0 or record["cosine_defined"] is not defined
            or (required_defined and not defined)):
        raise ComparisonError("gradient cosine arithmetic changed")
    if defined:
        cosine = _finite(record["cosine"])
        if (cosine < -1 or cosine > 1
                or abs(cosine - dot / math.sqrt(left * right)) > 1e-7):
            raise ComparisonError("gradient cosine arithmetic changed")
    elif record["cosine"] is not None or abs(dot) > 1e-12:
        raise ComparisonError("undefined zero-norm cosine representation changed")


def _validate_audit(record: Any, target_sha256: str, case_id: str, bucket: str) -> None:
    if (not isinstance(record, dict) or record.get("parameter_groups") != GROUPS
            or record.get("case_identity") != {"case_id": case_id, "prefix_bucket": bucket}
            or record.get("scored_tokens") != 64
            or record.get("target_ids_sha256") != target_sha256
            or record.get("teacher_forward_calls") != 3
            or record.get("mapped_forward_calls") != 3
            or record.get("source_mappings") != 3 or record.get("optimizer_updates") != 0
            or record.get("source_frozen") is not True
            or record.get("recipient_frozen") is not True
            or record.get("adapter_unchanged") is not True):
        raise ComparisonError("gradient audit envelope changed")
    values = record.get("values")
    if not isinstance(values, dict) or set(values) != {
            "ce", "kl_native_to_mapped", "normalized_prefix_cache_mse"}:
        raise ComparisonError("objective component inventory changed")
    for value in values.values():
        if _finite(value) < 0:
            raise ComparisonError("objective component value is negative")
    gradients = record.get("gradients")
    if not isinstance(gradients, dict) or set(gradients) != set(COMPONENTS):
        raise ComparisonError("component gradient inventory changed")
    for component in COMPONENTS:
        row = gradients[component]
        if not isinstance(row, dict) or set(row) != {
                "parameter", "groups", "mapped_content", "mapped_content_layers"}:
            raise ComparisonError("component gradient fields changed")
        _validate_norm(row["parameter"], positive=False)
        _validate_norm(row["mapped_content"],
                       positive=component == "mse"
                       and values["normalized_prefix_cache_mse"] > 0)
        if not isinstance(row["groups"], dict) or set(row["groups"]) != set(GROUPS):
            raise ComparisonError("parameter gradient group inventory changed")
        for group in GROUPS:
            _validate_norm(row["groups"][group], positive=False)
        layers = row["mapped_content_layers"]
        if not isinstance(layers, list) or len(layers) != 32:
            raise ComparisonError("mapped-content layer inventory changed")
        for layer in layers:
            _validate_norm(layer, positive=False)
    pairwise = record.get("pairwise")
    if not isinstance(pairwise, dict) or set(pairwise) != {"ce_kl", "ce_mse", "kl_mse"}:
        raise ComparisonError("pairwise gradient inventory changed")
    for pair in pairwise.values():
        if not isinstance(pair, dict) or set(pair) != {"total", "groups", "mapped_content"}:
            raise ComparisonError("pairwise gradient fields changed")
        _validate_pair(pair["total"], required_defined=False)
        _validate_pair(pair["mapped_content"], required_defined=False)
        if not isinstance(pair["groups"], dict) or set(pair["groups"]) != set(GROUPS):
            raise ComparisonError("pairwise group inventory changed")
        for group in GROUPS:
            _validate_pair(pair["groups"][group], required_defined=False)
    weighted = record.get("weighted")
    expected_weighted = {"interpretation", "mse_coefficient", "combined_objective_value",
        "weighted_mse_parameter_norm",
        "weighted_mse_parameter_norm_squared", "ce_plus_kl_parameter_norm",
        "ce_plus_kl_parameter_norm_squared", "weighted_mse_to_ce_plus_kl_ratio_defined",
        "weighted_mse_to_ce_plus_kl_ratio",
        "combined_parameter_norm", "combined_parameter_norm_squared",
        "combined_pre_clip_norm", "clip_norm", "clip_scale", "group_norm_squared",
        "group_squared_norm_fractions_defined", "group_squared_norm_fractions"}
    if not isinstance(weighted, dict) or set(weighted) != expected_weighted:
        raise ComparisonError("weighted gradient fields changed")
    if (weighted["interpretation"] != "pre_optimizer_objective_gradient_only"
            or weighted["mse_coefficient"] != 0.02 or weighted["clip_norm"] != 1.0):
        raise ComparisonError("objective weight or clip norm changed")
    combined_value = _finite(weighted["combined_objective_value"], positive=True)
    expected_value = values["ce"] + values["kl_native_to_mapped"] + 0.02 * values[
        "normalized_prefix_cache_mse"]
    mse_norm = _finite(weighted["weighted_mse_parameter_norm"])
    mse_square = _finite(weighted["weighted_mse_parameter_norm_squared"])
    ce_kl_norm = _finite(weighted["ce_plus_kl_parameter_norm"])
    ce_kl_square = _finite(weighted["ce_plus_kl_parameter_norm_squared"])
    combined = _finite(weighted["combined_parameter_norm"])
    combined_square = _finite(weighted["combined_parameter_norm_squared"])
    ratio_defined = ce_kl_square > 0
    ratio = weighted["weighted_mse_to_ce_plus_kl_ratio"]
    if (not math.isclose(combined_value, expected_value, rel_tol=1e-8)
            or not math.isclose(mse_norm * mse_norm, mse_square, rel_tol=1e-8)
            or not math.isclose(ce_kl_norm * ce_kl_norm, ce_kl_square, rel_tol=1e-8)
            or not math.isclose(combined * combined, combined_square, rel_tol=1e-8)
            or weighted["weighted_mse_to_ce_plus_kl_ratio_defined"] is not ratio_defined
            or (ratio_defined and not math.isclose(_finite(ratio), mse_norm / ce_kl_norm,
                                                   rel_tol=1e-8))
            or (not ratio_defined and ratio is not None)
            or weighted["combined_pre_clip_norm"] != combined
            or not math.isclose(_finite(weighted["clip_scale"]),
                                min(1.0, 1.0 / combined) if combined > 0 else 1.0,
                                rel_tol=1e-8)
            or not isinstance(weighted["group_norm_squared"], dict)
            or set(weighted["group_norm_squared"]) != set(GROUPS)
            or not isinstance(weighted["group_squared_norm_fractions"], dict)
            or set(weighted["group_squared_norm_fractions"]) != set(GROUPS)):
        raise ComparisonError("weighted gradient arithmetic changed")
    group_squares = {group: _finite(weighted["group_norm_squared"][group]) for group in GROUPS}
    fractions_defined = combined_square > 0
    fractions = weighted["group_squared_norm_fractions"]
    if (not math.isclose(sum(group_squares.values()), combined_square, rel_tol=1e-8)
            or weighted["group_squared_norm_fractions_defined"] is not fractions_defined
            or (fractions_defined and any(not math.isclose(_finite(fractions[group]),
                    group_squares[group] / combined_square, rel_tol=1e-8) for group in GROUPS))
            or (fractions_defined and not math.isclose(
                    sum(_finite(value) for value in fractions.values()), 1.0, rel_tol=1e-8))
            or (not fractions_defined and any(value is not None for value in fractions.values()))):
        raise ComparisonError("weighted gradient group closure changed")
    logit = record.get("output_logit_gradients")
    if (not isinstance(logit, dict) or set(logit) != {"normalization_tokens", "ce_definition",
            "kl_definition", "ce_norm_squared", "kl_norm_squared", "dot_product",
            "cosine_defined", "cosine", "per_token"}
            or logit["normalization_tokens"] != 64
            or logit["ce_definition"] != "(Q-onehot(gold))/64"
            or logit["kl_definition"] != "(Q-P_native)/64"
            or not isinstance(logit["per_token"], list) or len(logit["per_token"]) != 64):
        raise ComparisonError("output-logit gradient evidence changed")
    logit_rows = logit["per_token"]
    for index, row in enumerate(logit_rows):
        if (not isinstance(row, dict) or set(row) != {"token_index", "gold_id",
                "ce_norm_squared", "kl_norm_squared", "dot_product", "cosine_defined", "cosine"}
                or row["token_index"] != index or not isinstance(row["gold_id"], int)):
            raise ComparisonError("output-logit per-token evidence changed")
        _validate_pair({"dot_product": row["dot_product"],
            "left_norm_squared": row["ce_norm_squared"],
            "right_norm_squared": row["kl_norm_squared"],
            "cosine_defined": row["cosine_defined"], "cosine": row["cosine"]},
            required_defined=False)
    _validate_pair({"dot_product": logit["dot_product"],
        "left_norm_squared": logit["ce_norm_squared"],
        "right_norm_squared": logit["kl_norm_squared"],
        "cosine_defined": logit["cosine_defined"], "cosine": logit["cosine"]},
        required_defined=False)
    if any(not math.isclose(_finite(logit[key]), sum(_finite(row[row_key]) for row in logit_rows),
                                rel_tol=1e-10, abs_tol=1e-12)
           for key, row_key in (("ce_norm_squared", "ce_norm_squared"),
                                ("kl_norm_squared", "kl_norm_squared"),
                                ("dot_product", "dot_product"))):
        raise ComparisonError("output-logit gradient reduction changed")
    target = record.get("objective_target_analysis")
    mean_fields = {"case_mean_native_gold_probability": "native_gold_probability",
        "case_mean_analytic_kl_native_to_equal_weight_mixture":
            "analytic_kl_native_to_equal_weight_mixture",
        "case_mean_ce_at_equal_weight_mixture": "ce_at_equal_weight_mixture",
        "case_mean_ce_plus_kl_at_equal_weight_mixture":
            "ce_plus_kl_at_equal_weight_mixture"}
    if (not isinstance(target, dict) or set(target) != {"equal_weight_optimum", "per_token",
            *mean_fields, "case_mean_analytic_kl_above_0_02"}
            or target["equal_weight_optimum"] != "(P_native+onehot(gold))/2"
            or not isinstance(target["per_token"], list) or len(target["per_token"]) != 64):
        raise ComparisonError("analytic target evidence changed")
    target_rows = target["per_token"]
    for index, row in enumerate(target_rows):
        if (not isinstance(row, dict) or set(row) != {"token_index", "gold_id",
                "native_gold_probability", "native_gold_log_probability",
                "analytic_kl_native_to_equal_weight_mixture", "ce_at_equal_weight_mixture",
                "ce_plus_kl_at_equal_weight_mixture", "analytic_kl_above_0_02"}
                or row["token_index"] != index or row["gold_id"] != logit_rows[index]["gold_id"]):
            raise ComparisonError("analytic target per-token evidence changed")
        probability = _finite(row["native_gold_probability"])
        log_probability = _finite(row["native_gold_log_probability"])
        if (probability < 0 or probability > 1 or log_probability > 0
                or not math.isclose(probability, math.exp(log_probability),
                                    rel_tol=1e-10, abs_tol=1e-300)):
            raise ComparisonError("native target probability changed")
        analytic_kl = ((1 - probability) * math.log(2)
            + (0 if probability == 0 else probability * math.log(2 * probability / (1 + probability))))
        analytic_ce = -math.log((1 + probability) / 2)
        if (not math.isclose(_finite(row["analytic_kl_native_to_equal_weight_mixture"]),
                             analytic_kl, rel_tol=1e-10, abs_tol=1e-12)
                or not math.isclose(_finite(row["ce_at_equal_weight_mixture"]), analytic_ce,
                                    rel_tol=1e-10, abs_tol=1e-12)
                or not math.isclose(_finite(row["ce_plus_kl_at_equal_weight_mixture"]),
                                    analytic_kl + analytic_ce, rel_tol=1e-10, abs_tol=1e-12)
                or row["analytic_kl_above_0_02"] is not (analytic_kl > 0.02)):
            raise ComparisonError("analytic target arithmetic changed")
    for mean_key, row_key in mean_fields.items():
        if not math.isclose(_finite(target[mean_key]),
                fmean(_finite(row[row_key]) for row in target_rows), rel_tol=1e-10, abs_tol=1e-12):
            raise ComparisonError("analytic target reduction changed")
    if target["case_mean_analytic_kl_above_0_02"] is not (
            target["case_mean_analytic_kl_native_to_equal_weight_mixture"] > 0.02):
        raise ComparisonError("analytic target threshold flag changed")
    executions = record.get("executions")
    if (not isinstance(executions, list)
            or [row.get("component") for row in executions] != list(COMPONENTS)):
        raise ComparisonError("component execution inventory changed")
    teacher_reference: dict[str, Any] | None = None
    for component, execution in zip(COMPONENTS, executions, strict=True):
        teacher, mapped = execution.get("teacher_full_prefix_proof"), execution.get(
            "mapped_suffix_only_proof")
        observed_reference = execution.get("teacher_reference")
        if (not isinstance(teacher, dict) or not isinstance(mapped, dict)
                or not isinstance(observed_reference, dict)
                or set(observed_reference) != {"logits_sha256", "logits_shape", "logits_dtype",
                    "prefix_content_sha256", "prefix_content_shape", "prefix_content_dtype"}
                or not isinstance(observed_reference.get("logits_shape"), list)
                or observed_reference["logits_shape"][:2] != [1, 64]
                or len(observed_reference["logits_shape"]) != 3
                or not isinstance(observed_reference["logits_shape"][2], int)
                or observed_reference["logits_shape"][2] <= 0
                or observed_reference.get("logits_dtype") != "torch.float32"
                or observed_reference.get("prefix_content_shape", [None, None, None])[0] != 32
                or observed_reference.get("prefix_content_dtype") != "torch.float32"
                or any(not isinstance(observed_reference.get(key), str)
                       or len(observed_reference[key]) != 64
                       for key in ("logits_sha256", "prefix_content_sha256"))
                or teacher.get("execution_kind") != "native_full"
                or mapped.get("execution_kind") != "cached_suffix"
                or teacher.get("target_ids") != mapped.get("target_ids")
                or canonical(teacher.get("target_ids")) != target_sha256
                or teacher.get("target_ids_sha256")
                != canonical([teacher.get("target_ids")])
                or mapped.get("target_ids_sha256")
                != canonical([mapped.get("target_ids")])
                or not isinstance(execution.get("teacher_forward_trace"), list)
                or len(execution["teacher_forward_trace"]) != 1
                or execution["teacher_forward_trace"][0].get("purpose")
                != f"objective_gradient_audit_{component}_teacher"
                or not isinstance(execution.get("mapped_forward_trace"), list)
                or len(execution["mapped_forward_trace"]) != 1
                or execution["mapped_forward_trace"][0].get("purpose")
                != f"objective_gradient_audit_{component}_mapped"):
            raise ComparisonError("component execution trace or proof changed")
        if teacher_reference is None:
            teacher_reference = observed_reference
        elif observed_reference != teacher_reference:
            raise ComparisonError("repeated teacher reference changed between components")


def classify(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) != 32 or Counter(row.get("prefix_bucket") for row in rows) != {
            bucket: 16 for bucket in BUCKETS}:
        raise ComparisonError("classification requires 32 balanced endpoint rows")
    values = [_finite(row["gradient_audit"]["objective_target_analysis"]
                      ["case_mean_analytic_kl_native_to_equal_weight_mixture"])
              for row in rows]
    bucket_means = {bucket: fmean(value for value, row in zip(values, rows, strict=True)
                                  if row["prefix_bucket"] == bucket) for bucket in BUCKETS}
    classification = ("EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH"
        if all(value > 0.02 for value in bucket_means.values())
        else "OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT")
    descriptive_cosines = [row["gradient_audit"]["pairwise"]["ce_kl"]["total"]["cosine"]
                           for row in rows]
    finite_cosines = [_finite(value) for value in descriptive_cosines if value is not None]
    return {"classification": classification,
            "analytic_equal_ce_kl_optimum_mean_kl_gate": 0.02,
            "case_mean_analytic_kl_native_to_equal_weight_mixture": values,
            "bucket_mean_analytic_kl_native_to_equal_weight_mixture": bucket_means,
            "both_bucket_means_strictly_above_gate": all(
                value > 0.02 for value in bucket_means.values()),
            "descriptive_parameter_ce_kl_cosine_defined_cases": len(finite_cosines),
            "descriptive_parameter_ce_kl_median_cosine": (
                median(finite_cosines) if finite_cosines else None),
            "quality_certified": False, "route_qualified": False, "promotion_allowed": False}


def compare(run: Path) -> dict[str, Any]:
    protocol, payload, protocol_path = _inputs()
    if not run.is_dir() or (run / "FAILED.json").exists():
        raise ComparisonError("run is absent or failed")
    protocol_sha = sha(protocol_path)
    result = _json(run / "result.json")
    if result != {"schema": "natural-objective-gradient-audit-result/v1",
            "source_captures": 32, "audit_cases_per_checkpoint": 32, "checkpoints": 2,
            "updates": 0, "protocol_sha256": protocol_sha,
            "quality_certified": False, "promotion_allowed": False}:
        raise ComparisonError("run result changed")
    result_sha = sha(run / "result.json")
    work = _json(run / "WORK-COMPLETE.json")
    done = _json(run / "DONE.json")
    exit_record = _json(run.with_suffix(".exit.json"))
    if (set(work) != {"unix", "pid", "result_sha256", "protocol_sha256",
                      "quality_certified", "promotion_allowed"}
            or work.get("result_sha256") != result_sha
            or work.get("protocol_sha256") != protocol_sha
            or work.get("quality_certified") is not False
            or work.get("promotion_allowed") is not False
            or done != {"result_sha256": result_sha, "protocol_sha256": protocol_sha,
                        "driver_pid": done.get("driver_pid"), "exit_code": 0,
                        "lock_released": True, "quality_certified": False}
            or not isinstance(done.get("driver_pid"), int) or work.get("pid") != done["driver_pid"]
            or exit_record.get("pid") != done["driver_pid"]
            or exit_record.get("returncode") != 0 or exit_record.get("error") is not None
            or exit_record.get("driver_running") is not False
            or exit_record.get("protocol_sha256") != protocol_sha
            or exit_record.get("quality_certified") is not False):
        raise ComparisonError("terminal lifecycle evidence changed")
    _validate_progress(_jsonl(run / "resource-observations.jsonl"))
    _cleanup(run / "source/cleanup.json", label="source")
    _cleanup(run / "recipient/cleanup.json", label="recipient")
    source_before = _manifest(run / "source/parameter-before.json", label="Qwen before")
    source_after = _manifest(run / "source/parameter-after.json", label="Qwen after")
    recipient_before = _manifest(run / "recipient/parameter-before.json", label="Phi before")
    recipient_after = _manifest(run / "recipient/parameter-after.json", label="Phi after")
    if source_before != source_after or recipient_before != recipient_after:
        raise ComparisonError("frozen native model changed")
    captures = _json(run / "source/captures.json")
    if not isinstance(captures, dict) or set(captures) != set(payload["case_ids"]):
        raise ComparisonError("source capture inventory changed")
    for case in payload["cases"]:
        capture = captures[case["id"]]
        prefix = case["render_checks"]["qwen3"]["prefix_ids"]
        proof = capture.get("prefill_proof", {})
        trace = capture.get("source_only_trace")
        _bound(capture.get("file"), label="source capture")
        if (capture.get("article_sha256") != case["article_sha256"]
                or capture.get("shape") != [36, prefix["count"], 2048]
                or not isinstance(trace, list) or len(trace) != 1
                or trace[0].get("model_id") != "qwen3"
                or trace[0].get("purpose") != "source-prefix-capture"
                or trace[0].get("input_ids_sha256") != proof.get("input_ids_sha256")
                or trace[0].get("cache_present") is not False
                or trace[0].get("prefix_tokens_forwarded") != prefix["count"]
                or proof.get("input_tokens") != prefix["count"]
                or proof.get("resulting_cache_tokens") != prefix["count"]
                or proof.get("input_ids_sha256") != canonical([proof.get("consumed_input_ids")])
                or _finite(capture.get("source_prefill_seconds"), positive=True) <= 0):
            raise ComparisonError("source capture trace or identity changed")
    validator = _load_old_validator()
    wrong = {row["case_id"]: row for row in payload["wrong_source_evidence"]}
    parsed: dict[str, list[dict[str, Any]]] = {}
    evidence: dict[str, Any] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for label in ("parent", "endpoint"):
        root = run / f"recipient/{label}"
        before, after = _json(root / "adapter-before.json"), _json(root / "adapter-after.json")
        if before != after or not isinstance(before, list) or len(before) != 2:
            raise ComparisonError(f"{label} adapter manifest inventory changed")
        manifests[label] = _manifest_value(before[0], label=f"{label} candidate")
        _manifest_value(before[1], label=f"{label} default control")
        _validate_control(root)
        rows = _jsonl(root / "measurements.jsonl")
        if (len(rows) != 32 or [row.get("case_id") for row in rows] != payload["case_ids"]
                or any(row.get("checkpoint_label") != label
                       or row.get("checkpoint_sha256") != protocol["checkpoints"][label]["sha256"]
                       or row.get("optimizer_constructed") is not False
                       or row.get("optimizer_updates") != 0 for row in rows)):
            raise ComparisonError(f"{label} audit row inventory changed")
        parsed[label] = []
        for row, case in zip(rows, payload["cases"], strict=True):
            _validate_audit(row.get("gradient_audit"),
                            case["render_checks"]["phi3"]["target_ids"]["sha256"],
                            case["id"], case["prefix_bucket"])
            preservation = validator._validate_row(
                row.get("preservation"), case, "phi3", "gh200", captures, wrong)
            if preservation["case_id"] != row["case_id"]:
                raise ComparisonError("preservation/audit case identity changed")
            if any(execution["teacher_reference"]["logits_sha256"]
                   != preservation["native_logits_sha256"]
                   for execution in row["gradient_audit"]["executions"]):
                raise ComparisonError("gradient teacher differs from native preservation logits")
            parsed[label].append({**row, "preservation": preservation})
        evidence[label] = {"measurements": binding(root / "measurements.jsonl"),
                           "adapter_before": binding(root / "adapter-before.json"),
                           "adapter_after": binding(root / "adapter-after.json")}
    recipient_result = _json(run / "recipient/result.json")
    results = recipient_result.get("results")
    source_receipt_path = run / "recipient/source-files-after.json"
    source_receipt = _json(source_receipt_path)
    if (source_receipt != {"case_ids": payload["case_ids"],
            "files": {case_id: captures[case_id]["file"] for case_id in payload["case_ids"]},
            "source_files_unchanged": True}):
        raise ComparisonError("final source-file rehash receipt changed")
    if (recipient_result.get("models_frozen") is not True
            or recipient_result.get("adapters_frozen") is not True
            or recipient_result.get("source_files_unchanged") is not True
            or recipient_result.get("source_files_after", {}).get("rows") != 32
            or recipient_result.get("source_files_after", {}).get("receipt", {}).get("bytes")
            != source_receipt_path.stat().st_size
            or recipient_result.get("source_files_after", {}).get("receipt", {}).get("sha256")
            != sha(source_receipt_path)
            or recipient_result.get("updates") != 0
            or recipient_result.get("quality_certified") is not False
            or recipient_result.get("promotion_allowed") is not False
            or not isinstance(results, dict) or set(results) != {"parent", "endpoint"}):
        raise ComparisonError("recipient result envelope changed")
    for label in ("parent", "endpoint"):
        local = run / f"recipient/{label}/measurements.jsonl"
        record = results[label]
        if (record.get("rows") != 32
                or record.get("checkpoint") != protocol["checkpoints"][label]
                or record.get("measurements", {}).get("bytes") != local.stat().st_size
                or record.get("measurements", {}).get("sha256") != sha(local)
                or record.get("candidate_manifest_sha256")
                != manifests[label]["manifest_sha256"]):
            raise ComparisonError(f"{label} recipient binding changed")
    if manifests["parent"]["manifest_sha256"] == manifests["endpoint"]["manifest_sha256"]:
        raise ComparisonError("parent and endpoint candidates unexpectedly match")
    for parent, endpoint in zip(parsed["parent"], parsed["endpoint"], strict=True):
        p, e = parent["preservation"], endpoint["preservation"]
        if (p["target_ids"] != e["target_ids"] or p["native_logits_sha256"] != e["native_logits_sha256"]
                or p["native_argmax"] != e["native_argmax"]
                or parent["gradient_audit"]["objective_target_analysis"]
                != endpoint["gradient_audit"]["objective_target_analysis"]):
            raise ComparisonError("native Phi replay changed across checkpoints")
    decision = classify(parsed["endpoint"])
    return {"schema": SCHEMA, "protocol": binding(protocol_path),
            "data": binding(HERE / "cases-v1.json"), "run": str(run.resolve()),
            "source": {"captures": binding(run / "source/captures.json"),
                       "manifest_sha256": source_before["manifest_sha256"]},
            "recipient_manifest_sha256": recipient_before["manifest_sha256"],
            "lifecycle": {"result": binding(run / "result.json"),
                          "work_complete": binding(run / "WORK-COMPLETE.json"),
                          "done": binding(run / "DONE.json"),
                          "outer_exit": binding(run.with_suffix(".exit.json"))},
            "validation": {**evidence, "recipient_result": binding(run / "recipient/result.json")},
            "decision": decision,
            "quality_certified": False, "route_qualified": False, "promotion_allowed": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ComparisonError("comparison output must be exclusive")
    value = compare(args.run)
    with args.output.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
