"""Bounded evaluation and timing for scaled cross-family KV translation.

The evaluator deliberately keeps correctness evaluation and latency benchmarking
separate.  Instrumented rows expose synchronized stage measurements, while the
paired benchmark synchronizes only around complete native or mapped first-logit
paths.  This prevents stage instrumentation from being reported as serving
latency.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


ARMS = (
    "native",
    "split_native",
    "mapped",
    "wrong_source",
    "wrong_native",
    "source_zero",
    "target_zero",
    "no_context",
)
TRANSFER_ARMS = {"mapped", "wrong_source", "source_zero", "target_zero"}
NATIVE_PREFIX_ARMS = {"native", "split_native", "wrong_native"}
ZERO_OR_EMPTY_ARMS = ("source_zero", "target_zero", "no_context")
SCHEMA_VERSION = "cross-family-scale-eval/v1"


def _token_count(tokenizer: Any, text: str) -> int:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return len(encoded)


def _cache_length(cache: Any) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    if hasattr(cache, "to_legacy_cache"):
        layers = tuple(cache.to_legacy_cache())
    elif hasattr(cache, "layers"):
        layers = tuple((layer.keys, layer.values) for layer in cache.layers)
    else:
        layers = tuple(cache)
    if not layers:
        raise ValueError("cache contains no layers")
    return int(layers[0][0].shape[-2])


def _eos_ids(model: Any) -> set[int]:
    eos = model.generation_config.eos_token_id
    return {eos} if isinstance(eos, int) else set(eos or ())


def _normalized_answer(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def _exact_correct(row: dict[str, Any], *, counterfactual: bool = False) -> bool:
    gold = row["counterfactual_gold"] if counterfactual else row["gold"]
    return bool(row["terminated"]) and _normalized_answer(
        row["answer"]
    ) == _normalized_answer(gold)


def _build_cache_from_content(runtime: Any, content: torch.Tensor) -> Any:
    builder = getattr(runtime, "build_cache_from_content", None)
    if builder is not None:
        return builder(content, batch_size=1)
    from .cross_family_multigpu import build_cache_from_content

    return build_cache_from_content(
        content,
        runtime.target,
        normalize_keys=bool(getattr(runtime, "normalize_target_keys", False)),
        batch_size=1,
    )


def _forward(runtime: Any, ids: torch.Tensor, cache: Any = None) -> Any:
    return runtime.target(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )


def _timed(runtime: Any, enabled: bool, function: Any) -> tuple[Any, float | None]:
    if not enabled:
        return function(), None
    runtime.sync()
    started = time.perf_counter()
    result = function()
    runtime.sync()
    return result, (time.perf_counter() - started) * 1000.0


def _validate_case(case: dict[str, Any]) -> None:
    required = {
        "id",
        "prefix",
        "suffix",
        "empty",
        "answer",
        "wrong_prefix",
        "wrong_answer",
    }
    missing = sorted(required - case.keys())
    if missing:
        raise ValueError(f"case missing required fields: {', '.join(missing)}")
    if not isinstance(case["id"], str) or not case["id"]:
        raise ValueError("case id must be a non-empty string")
    for field in required - {"id"}:
        if not isinstance(case[field], str):
            raise ValueError(f"case {case['id']!r} field {field!r} must be a string")
    if not case["answer"].strip() or not case["wrong_answer"].strip():
        raise ValueError("case answers must be non-empty")
    bucket = case.get("bucket")
    if bucket is not None and (
        isinstance(bucket, bool) or not isinstance(bucket, (int, str))
    ):
        raise ValueError("case bucket must be an integer or string")


@torch.no_grad()
def evaluate_one(
    runtime: Any,
    case: dict[str, Any],
    arm: str,
    max_new_tokens: int = 8,
    instrument: bool = True,
    native_reference: torch.Tensor | None = None,
    allow_unchanged_counterfactual: bool = False,
) -> dict[str, Any]:
    """Evaluate one fresh-cache arm and return its auditable result row."""

    _validate_case(case)
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    counterfactual_answer_changed = (
        _normalized_answer(case["answer"]) != _normalized_answer(case["wrong_answer"])
    )
    if not isinstance(allow_unchanged_counterfactual, bool):
        raise ValueError("allow_unchanged_counterfactual must be a boolean")
    if (
        arm in {"wrong_source", "wrong_native"}
        and not counterfactual_answer_changed
        and not allow_unchanged_counterfactual
    ):
        raise ValueError(
            "original and counterfactual answers must differ for wrong-prefix arms"
        )
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")

    target_forward_lengths: list[int] = []

    def record(
        _module: Any, call_args: tuple[Any, ...], call_kwargs: dict[str, Any]
    ) -> None:
        ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
        if ids is not None:
            target_forward_lengths.append(int(ids.shape[-1]))

    stage_ms: dict[str, float] = {}
    cache = None
    source_tokens = 0
    prefix_tokens = _token_count(runtime.target_tokenizer, case["prefix"])
    suffix_tokens = _token_count(runtime.target_tokenizer, case["suffix"])
    wrong_prefix_tokens = _token_count(runtime.target_tokenizer, case["wrong_prefix"])
    if arm in {"wrong_source", "wrong_native"} and wrong_prefix_tokens != prefix_tokens:
        raise ValueError("counterfactual changed target token length")
    original_source_tokens = (
        _token_count(runtime.source_tokenizer, case["prefix"])
        if arm in TRANSFER_ARMS
        else 0
    )
    handle = runtime.target.register_forward_pre_hook(record, with_kwargs=True)
    runtime.sync()
    wall_started = time.perf_counter()
    prefix_cache_tokens = 0
    target_context_prefilled = arm in NATIVE_PREFIX_ARMS
    first: torch.Tensor | None = None
    result: Any = None
    try:
        if arm in {"native", "wrong_native"}:
            prefix = case["wrong_prefix"] if arm == "wrong_native" else case["prefix"]
            ids = runtime.target_ids(prefix + case["suffix"])
            result, qwen_ms = _timed(
                runtime, instrument, lambda: _forward(runtime, ids)
            )
            if qwen_ms is not None:
                stage_ms["qwen_prefix_and_suffix"] = qwen_ms
        elif arm == "split_native":
            prefix_ids = runtime.target_ids(case["prefix"])
            native, prefill_ms = _timed(
                runtime, instrument, lambda: _forward(runtime, prefix_ids)
            )
            cache = native.past_key_values
            prefix_cache_tokens = _cache_length(cache)
            ids = runtime.target_ids(case["suffix"])
            result, suffix_ms = _timed(
                runtime, instrument, lambda: _forward(runtime, ids, cache)
            )
            if prefill_ms is not None and suffix_ms is not None:
                stage_ms["qwen_prefix_prefill"] = prefill_ms
                stage_ms["qwen_suffix"] = suffix_ms
        elif arm == "no_context":
            ids = runtime.target_ids(case["empty"])
            result, qwen_ms = _timed(
                runtime, instrument, lambda: _forward(runtime, ids)
            )
            if qwen_ms is not None:
                stage_ms["qwen_no_context"] = qwen_ms
        else:
            prefix = case["wrong_prefix"] if arm == "wrong_source" else case["prefix"]
            capture, capture_ms = _timed(
                runtime,
                False,
                lambda: runtime.capture_source(prefix, instrument=instrument),
            )
            del capture_ms
            source_tokens = int(capture.source_tokens)
            translated_tokens = int(capture.target_tokens)
            if source_tokens != original_source_tokens:
                raise ValueError("counterfactual changed source token length")
            if translated_tokens != prefix_tokens:
                raise ValueError("counterfactual changed target token length")
            if capture.stage_ms is not None:
                for name, value in capture.stage_ms.items():
                    if (
                        not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0
                    ):
                        raise ValueError(f"invalid source stage timing {name!r}")
                    stage_ms[str(name)] = float(value)

            source_zero = arm == "source_zero"
            content, translate_ms = _timed(
                runtime,
                instrument,
                lambda: runtime.predict_content(
                    capture.features, source_zero=source_zero
                ),
            )
            if arm == "target_zero":
                content = torch.zeros_like(content)
            cache, cache_ms = _timed(
                runtime, instrument, lambda: _build_cache_from_content(runtime, content)
            )
            prefix_cache_tokens = _cache_length(cache)
            if prefix_cache_tokens != prefix_tokens:
                raise AssertionError(
                    "translated cache length differs from target prefix length"
                )
            if translate_ms is not None and cache_ms is not None:
                stage_ms["learned_translation"] = translate_ms
                stage_ms["target_cache_construction"] = cache_ms
                stage_ms["learned_translation_and_target_cache"] = (
                    translate_ms + cache_ms
                )
            ids = runtime.target_ids(case["suffix"])
            result, suffix_ms = _timed(
                runtime, instrument, lambda: _forward(runtime, ids, cache)
            )
            if suffix_ms is not None:
                stage_ms["qwen_suffix"] = suffix_ms

        if result is None:
            raise AssertionError("target forward did not produce a result")
        assert result is not None
        runtime.sync()
        first_logit_ms = (time.perf_counter() - wall_started) * 1000.0
        current_first: torch.Tensor = result.logits[:, -1].float()
        if not bool(torch.isfinite(current_first).all()):
            raise FloatingPointError("first-token logits are nonfinite")
        first = current_first
        first_result_cache_tokens = _cache_length(result.past_key_values)

        generated: list[int] = []
        terminated = False
        eos_ids = _eos_ids(runtime.target)
        decode_started = time.perf_counter()
        for token_index in range(max_new_tokens):
            token = result.logits[:, -1].argmax(-1)
            token_id = int(token)
            if token_id in eos_ids:
                terminated = True
                break
            generated.append(token_id)
            if token_index + 1 == max_new_tokens:
                break
            result = _forward(runtime, token[:, None], result.past_key_values)
            if not bool(torch.isfinite(result.logits).all()):
                raise FloatingPointError("decode logits are nonfinite")
        runtime.sync()
        decode_ms = (time.perf_counter() - decode_started) * 1000.0
        final_cache_tokens = _cache_length(result.past_key_values)
    finally:
        handle.remove()

    if first is None:
        raise AssertionError("first-token logits were not recorded")
    target_input_tokens = int(ids.shape[-1])
    if arm in TRANSFER_ARMS:
        if not target_forward_lengths or target_forward_lengths[0] != suffix_tokens:
            raise AssertionError(
                "mapped path first target forward must contain suffix tokens only"
            )
        if any(length != 1 for length in target_forward_lengths[1:]):
            raise AssertionError(
                "mapped path decode forwards must contain exactly one token"
            )
    gold_ids = runtime.target_tokenizer.encode(case["answer"], add_special_tokens=False)
    if not gold_ids:
        raise ValueError("gold answer tokenized to an empty sequence")
    gold_nll = float(-first.log_softmax(-1)[0, gold_ids[0]].item())
    kl_native = None
    if native_reference is not None:
        kl_native = float(
            F.kl_div(
                first.log_softmax(-1),
                native_reference.float().softmax(-1),
                reduction="batchmean",
            ).item()
        )
    answer = runtime.target_tokenizer.decode(
        generated, skip_special_tokens=True
    ).strip()
    row = {
        "schema_version": SCHEMA_VERSION,
        "case": case["id"],
        "bucket": case.get("bucket"),
        "arm": arm,
        "answer": answer,
        "gold": case["answer"],
        "counterfactual_gold": case["wrong_answer"],
        "counterfactual_answer_changed": counterfactual_answer_changed,
        "unchanged_counterfactual_allowed": allow_unchanged_counterfactual,
        "correct": terminated
        and _normalized_answer(answer) == _normalized_answer(case["answer"]),
        "counterfactual_correct": terminated
        and _normalized_answer(answer) == _normalized_answer(case["wrong_answer"]),
        "terminated": terminated,
        "generated_ids": generated,
        "generated_tokens": generated,
        "gold_first_token_nll": gold_nll,
        "finite_logits": True,
        "kl_native": kl_native,
        "source_tokens": source_tokens,
        "target_prefix_tokens": prefix_tokens,
        "suffix_tokens": suffix_tokens,
        "prefix_cache_tokens": prefix_cache_tokens,
        "first_result_cache_tokens": first_result_cache_tokens,
        "final_cache_tokens": final_cache_tokens,
        "target_input_tokens": target_input_tokens,
        "target_context_prefilled": target_context_prefilled,
        "target_forward_lengths": target_forward_lengths,
        "stage_ms": stage_ms if instrument else None,
        "total_first_logit_ms": first_logit_ms,
        "decode_ms": decode_ms,
        "timing_mode": "instrumented_breakdown"
        if instrument
        else "end_to_end_noninstrumented",
    }
    return row


def _row_errors(row: dict[str, Any], index: int) -> list[str]:
    required = {
        "case",
        "arm",
        "answer",
        "gold",
        "counterfactual_gold",
        "terminated",
        "generated_ids",
        "gold_first_token_nll",
        "finite_logits",
        "source_tokens",
        "target_prefix_tokens",
        "suffix_tokens",
        "prefix_cache_tokens",
        "first_result_cache_tokens",
        "final_cache_tokens",
        "target_input_tokens",
        "target_context_prefilled",
        "target_forward_lengths",
        "total_first_logit_ms",
        "decode_ms",
        "timing_mode",
    }
    missing = sorted(required - row.keys())
    if missing:
        return [f"row {index} missing required fields: {', '.join(missing)}"]
    errors: list[str] = []
    if not isinstance(row["case"], str) or not row["case"]:
        errors.append(f"row {index} case must be a non-empty string")
    if row["arm"] not in ARMS:
        errors.append(f"row {index} has unknown arm {row['arm']!r}")
    for field in ("answer", "gold", "counterfactual_gold"):
        if not isinstance(row[field], str):
            errors.append(f"row {index} {field} must be a string")
    for field in ("terminated", "finite_logits", "target_context_prefilled"):
        if not isinstance(row[field], bool):
            errors.append(f"row {index} {field} must be boolean")
    if row["finite_logits"] is not True:
        errors.append(f"row {index} finite_logits must be true")
    for field in (
        "source_tokens",
        "target_prefix_tokens",
        "suffix_tokens",
        "prefix_cache_tokens",
        "first_result_cache_tokens",
        "final_cache_tokens",
        "target_input_tokens",
    ):
        value = row[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"row {index} {field} must be a non-negative integer")
    for field in ("gold_first_token_nll", "total_first_logit_ms", "decode_ms"):
        value = row[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            errors.append(f"row {index} {field} must be finite and non-negative")
    ids = row["generated_ids"]
    if not isinstance(ids, list) or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in ids
    ):
        errors.append(f"row {index} generated_ids must contain non-negative integers")
    lengths = row["target_forward_lengths"]
    if (
        not isinstance(lengths, list)
        or not lengths
        or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in lengths)
    ):
        errors.append(
            f"row {index} target_forward_lengths must contain positive integers"
        )
    if row.get("stage_ms") is not None:
        if not isinstance(row["stage_ms"], dict):
            errors.append(f"row {index} stage_ms must be an object or null")
        elif any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
            for value in row["stage_ms"].values()
        ):
            errors.append(
                f"row {index} stage_ms values must be finite and non-negative"
            )
    if row["timing_mode"] not in {
        "instrumented_breakdown",
        "end_to_end_noninstrumented",
    }:
        errors.append(f"row {index} has unknown timing_mode {row['timing_mode']!r}")
    return errors


def summarize_rows(
    rows: Sequence[dict[str, Any]],
    expected_arms: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate rows and independently recompute scores and acceptance gates."""

    errors: list[str] = []
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            errors.append(f"row {index} must be an object")
            continue
        current = _row_errors(row, index)
        errors.extend(current)
        if current:
            continue
        case_id, arm = row["case"], row["arm"]
        if arm in grouped[case_id]:
            errors.append(f"duplicate row for case {case_id!r}, arm {arm!r}")
        grouped[case_id][arm] = row

    if expected_arms is None:
        observed_arms: set[str] = set()
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("arm"), str):
                observed_arms.add(row["arm"])
        expected = tuple(sorted(observed_arms))
    else:
        expected = tuple(expected_arms)
    if (
        not expected
        or any(arm not in ARMS for arm in expected)
        or len(set(expected)) != len(expected)
    ):
        errors.append("expected arms must be unique known arm names")
    if not grouped:
        errors.append("no valid rows")
    expected_set = set(expected)
    for case_id, arm_rows in grouped.items():
        actual = set(arm_rows)
        if actual != expected_set:
            errors.append(
                f"case {case_id!r} arm set differs: missing={sorted(expected_set - actual)}, "
                f"extra={sorted(actual - expected_set)}"
            )
        golds = {row["gold"] for row in arm_rows.values()}
        counterfactual = {row["counterfactual_gold"] for row in arm_rows.values()}
        buckets = {str(row.get("bucket")) for row in arm_rows.values()}
        if len(golds) != 1 or len(counterfactual) != 1:
            errors.append(f"case {case_id!r} has inconsistent gold values")
        elif (
            expected_set & {"wrong_source", "wrong_native"} and golds == counterfactual
        ):
            errors.append(
                f"case {case_id!r} original and counterfactual gold must differ for wrong-prefix arms"
            )
        if len(buckets) != 1:
            errors.append(f"case {case_id!r} has inconsistent bucket values")

    if errors:
        return {
            "schema_version": SCHEMA_VERSION,
            "outcome": "invalid_experiment",
            "passed": False,
            "case_count": len(grouped),
            "validation_errors": errors,
            "acceptance": {"applicable": False, "gates": []},
            "by_arm": {},
        }

    by_arm: dict[str, dict[str, Any]] = {}
    for arm in expected:
        subset = [grouped[case_id][arm] for case_id in sorted(grouped)]
        by_arm[arm] = {
            "count": len(subset),
            "correct": sum(_exact_correct(row) for row in subset),
            "accuracy": statistics.mean(_exact_correct(row) for row in subset),
            "counterfactual_accuracy": statistics.mean(
                _exact_correct(row, counterfactual=True) for row in subset
            ),
            "termination_rate": statistics.mean(
                bool(row["terminated"]) for row in subset
            ),
            "mean_gold_first_token_nll": statistics.mean(
                row["gold_first_token_nll"] for row in subset
            ),
            "median_total_first_logit_ms": statistics.median(
                row["total_first_logit_ms"] for row in subset
            ),
        }

    by_bucket: dict[str, dict[str, Any]] = {}
    bucket_names = sorted(
        {str(row.get("bucket")) for row in rows if isinstance(row, dict)}
    )
    for bucket in bucket_names:
        bucket_rows = [row for row in rows if str(row.get("bucket")) == bucket]
        bucket_metrics: dict[str, Any] = {}
        for arm in expected:
            subset = [row for row in bucket_rows if row["arm"] == arm]
            bucket_metrics[arm] = {
                "count": len(subset),
                "accuracy": statistics.mean(_exact_correct(row) for row in subset),
                "counterfactual_accuracy": statistics.mean(
                    _exact_correct(row, counterfactual=True) for row in subset
                ),
            }
        primary_gate = None
        bucket_gates: list[dict[str, Any]] = []
        if {"native", "mapped"}.issubset(expected_set):
            native_accuracy = bucket_metrics["native"]["accuracy"]
            mapped_accuracy = bucket_metrics["mapped"]["accuracy"]
            primary_gate = {
                "native_accuracy": native_accuracy,
                "mapped_accuracy": mapped_accuracy,
                "native_minus_mapped": native_accuracy - mapped_accuracy,
                "passed": native_accuracy >= 0.95
                and native_accuracy - mapped_accuracy <= 0.05 + 1e-12,
                "requirement": "native >= 0.95 and native - mapped <= 0.05",
            }
        if expected_set == set(ARMS):
            bucket_gates = [
                {
                    "name": "native_accuracy",
                    "passed": bucket_metrics["native"]["accuracy"] >= 0.95,
                    "observed": bucket_metrics["native"]["accuracy"],
                    "requirement": ">= 0.95",
                },
                {
                    "name": "mapped_native_gap",
                    "passed": bucket_metrics["native"]["accuracy"]
                    - bucket_metrics["mapped"]["accuracy"]
                    <= 0.05 + 1e-12,
                    "observed": bucket_metrics["native"]["accuracy"]
                    - bucket_metrics["mapped"]["accuracy"],
                    "requirement": "<= 0.05",
                },
                {
                    "name": "wrong_source_counterfactual_accuracy",
                    "passed": bucket_metrics["wrong_source"]["counterfactual_accuracy"]
                    >= 0.90,
                    "observed": bucket_metrics["wrong_source"][
                        "counterfactual_accuracy"
                    ],
                    "requirement": ">= 0.90",
                },
                {
                    "name": "wrong_native_counterfactual_accuracy",
                    "passed": bucket_metrics["wrong_native"]["counterfactual_accuracy"]
                    >= 0.95,
                    "observed": bucket_metrics["wrong_native"][
                        "counterfactual_accuracy"
                    ],
                    "requirement": ">= 0.95",
                },
            ]
            bucket_gates.extend(
                {
                    "name": f"{arm}_accuracy_ceiling",
                    "passed": bucket_metrics[arm]["accuracy"] <= 0.40,
                    "observed": bucket_metrics[arm]["accuracy"],
                    "requirement": "<= 0.40",
                }
                for arm in ZERO_OR_EMPTY_ARMS
            )
        by_bucket[bucket] = {
            "arms": bucket_metrics,
            "primary_gate": primary_gate,
            "gates": bucket_gates,
            "passed": all(gate["passed"] for gate in bucket_gates)
            if bucket_gates
            else None,
        }

    acceptance_applicable = expected_set == set(ARMS)
    gates: list[dict[str, Any]] = []
    if acceptance_applicable:
        native = by_arm["native"]["accuracy"]
        mapped = by_arm["mapped"]["accuracy"]
        native_split_equal = all(
            grouped[case_id]["native"]["generated_ids"]
            == grouped[case_id]["split_native"]["generated_ids"]
            and grouped[case_id]["native"]["terminated"]
            == grouped[case_id]["split_native"]["terminated"]
            for case_id in grouped
        )
        geometry_equal = all(
            grouped[case_id]["mapped"][field] == grouped[case_id]["wrong_source"][field]
            for case_id in grouped
            for field in (
                "source_tokens",
                "target_prefix_tokens",
                "suffix_tokens",
                "prefix_cache_tokens",
                "target_input_tokens",
            )
        )
        mapped_trace_valid = all(
            not grouped[case_id][arm]["target_context_prefilled"]
            and grouped[case_id][arm]["target_forward_lengths"][0]
            == grouped[case_id][arm]["suffix_tokens"]
            and grouped[case_id][arm]["target_input_tokens"]
            == grouped[case_id][arm]["suffix_tokens"]
            and all(
                length == 1
                for length in grouped[case_id][arm]["target_forward_lengths"][1:]
            )
            for case_id in grouped
            for arm in TRANSFER_ARMS
        )

        def gate(
            name: str, passed: bool, observed: Any, requirement: str
        ) -> dict[str, Any]:
            return {
                "name": name,
                "passed": bool(passed),
                "observed": observed,
                "requirement": requirement,
            }

        gates = [
            gate(
                "native_split_exact_equality",
                native_split_equal,
                native_split_equal,
                "all rows equal",
            ),
            gate("native_accuracy", native >= 0.95, native, ">= 0.95"),
            gate(
                "mapped_native_gap",
                native - mapped <= 0.05 + 1e-12,
                native - mapped,
                "<= 0.05",
            ),
            gate(
                "wrong_source_counterfactual_accuracy",
                by_arm["wrong_source"]["counterfactual_accuracy"] >= 0.90,
                by_arm["wrong_source"]["counterfactual_accuracy"],
                ">= 0.90",
            ),
            gate(
                "counterfactual_geometry",
                geometry_equal,
                geometry_equal,
                "mapped equals wrong_source",
            ),
            gate(
                "mapped_forward_trace",
                mapped_trace_valid,
                mapped_trace_valid,
                "suffix then one-token decode",
            ),
        ]
        gates.extend(
            gate(
                f"{arm}_accuracy_ceiling",
                by_arm[arm]["accuracy"] <= 0.40,
                by_arm[arm]["accuracy"],
                "<= 0.40",
            )
            for arm in ZERO_OR_EMPTY_ARMS
        )
        for bucket, metrics in by_bucket.items():
            gates.extend(
                {
                    **gate,
                    "name": f"bucket_{bucket}_{gate['name']}",
                }
                for gate in metrics["gates"]
            )
    passed = acceptance_applicable and all(gate["passed"] for gate in gates)
    return {
        "schema_version": SCHEMA_VERSION,
        "outcome": "pass"
        if passed
        else ("fail" if acceptance_applicable else "summary_only"),
        "passed": passed if acceptance_applicable else None,
        "case_count": len(grouped),
        "validation_errors": [],
        "acceptance": {
            "applicable": acceptance_applicable,
            "reason": None
            if acceptance_applicable
            else "acceptance requires the complete frozen arm set",
            "gates": gates,
        },
        "by_arm": by_arm,
        "arms": by_arm,
        "by_bucket": by_bucket,
    }


def _paths(output_path: str | Path) -> tuple[Path, Path]:
    path = Path(output_path)
    if path.suffix == ".jsonl":
        rows_path = path
        summary_path = path.with_suffix(".summary.json")
    else:
        rows_path = path / "rows.jsonl"
        summary_path = path / "summary.json"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    return rows_path, summary_path


def _runtime_metadata(runtime: Any) -> dict[str, Any]:
    target_config = getattr(runtime.target, "config", None)
    source_config = getattr(runtime.source, "config", None)
    return {
        "source": getattr(
            source_config, "_name_or_path", type(runtime.source).__name__
        ),
        "target": getattr(
            target_config, "_name_or_path", type(runtime.target).__name__
        ),
        "mapper": type(runtime.mapper).__name__,
        "target_input_device": str(runtime.target_input_device),
        "mapper_device": str(runtime.mapper_device),
        "normalize_target_keys": bool(getattr(runtime, "normalize_target_keys", False)),
        "gpu_other_job_utilization": getattr(
            runtime, "gpu_other_job_utilization", None
        ),
        "timing_limitation": (
            "Concurrent GPU jobs can perturb latency. Treat timings as controlled only when "
            "gpu_other_job_utilization documents an idle or isolated host."
        ),
    }


def evaluate(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: str | Path,
    arms: Sequence[str] = ARMS,
    max_new_tokens: int = 8,
    instrument: bool = True,
) -> dict[str, Any]:
    """Run deterministic balanced arms, flush JSONL rows, and score independently."""

    if not cases:
        raise ValueError("evaluation requires at least one case")
    if not arms or any(arm not in ARMS for arm in arms) or len(set(arms)) != len(arms):
        raise ValueError("arms must be unique known arm names")
    rows_path, summary_path = _paths(output_path)
    rows: list[dict[str, Any]] = []
    with rows_path.open("x") as handle:
        for case_index, case in enumerate(cases):
            offset = case_index % len(arms)
            ordered = tuple(arms[offset:]) + tuple(arms[:offset])
            for arm in ordered:
                row = evaluate_one(runtime, case, arm, max_new_tokens, instrument)
                rows.append(row)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
    summary = summarize_rows(rows, expected_arms=arms)
    summary["runtime"] = _runtime_metadata(runtime)
    summary["rows_path"] = str(rows_path)
    summary["instrumented"] = instrument
    with summary_path.open("x") as handle:
        handle.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def benchmark_native_mapped(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    warmup: int = 1,
    repeats: int = 3,
    count_per_bucket: int = 16,
) -> dict[str, Any]:
    """Paired native/mapped first-logit benchmark without intermediate syncs."""

    if warmup < 0 or repeats <= 0 or not 1 <= count_per_bucket <= 16:
        raise ValueError(
            "warmup must be non-negative, repeats positive, count_per_bucket in [1,16]"
        )
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    for case in cases:
        _validate_case(case)
        if case["id"] in seen_ids:
            raise ValueError(f"duplicate benchmark case id {case['id']!r}")
        seen_ids.add(case["id"])
        by_bucket[str(case.get("bucket", "unbucketed"))].append(case)
    selected = [
        case
        for bucket in sorted(by_bucket)
        for case in by_bucket[bucket][:count_per_bucket]
    ]
    if not selected:
        raise ValueError("benchmark requires at least one case")

    rows_path, summary_path = _paths(output_path)
    if rows_path.exists() or summary_path.exists():
        raise FileExistsError("benchmark output path already contains evidence")

    for warmup_index in range(warmup):
        case = selected[warmup_index % len(selected)]
        for arm in (
            ("native", "mapped") if warmup_index % 2 == 0 else ("mapped", "native")
        ):
            evaluate_one(runtime, case, arm, max_new_tokens=1, instrument=False)

    rows: list[dict[str, Any]] = []
    with rows_path.open("x") as handle:
        for repeat in range(repeats):
            for case_index, case in enumerate(selected):
                order = (
                    ("native", "mapped")
                    if (repeat + case_index) % 2 == 0
                    else ("mapped", "native")
                )
                for arm in order:
                    row = evaluate_one(
                        runtime, case, arm, max_new_tokens=1, instrument=False
                    )
                    timing = {
                        "case": row["case"],
                        "bucket": row["bucket"],
                        "repeat": repeat,
                        "arm": arm,
                        "total_first_logit_ms": row["total_first_logit_ms"],
                        "timing_mode": "end_to_end_noninstrumented",
                    }
                    rows.append(timing)
                    handle.write(json.dumps(timing, sort_keys=True) + "\n")
                    handle.flush()

    paired: list[dict[str, Any]] = []
    indexed = {(row["case"], row["repeat"], row["arm"]): row for row in rows}
    for repeat in range(repeats):
        for case in selected:
            native = indexed[(case["id"], repeat, "native")]["total_first_logit_ms"]
            mapped = indexed[(case["id"], repeat, "mapped")]["total_first_logit_ms"]
            paired.append(
                {
                    "case": case["id"],
                    "bucket": case.get("bucket"),
                    "repeat": repeat,
                    "native_ms": native,
                    "mapped_ms": mapped,
                    "native_over_mapped": native / mapped,
                    "percent_saved": 100.0 * (1.0 - mapped / native),
                }
            )
    summary = {
        "schema_version": "cross-family-scale-benchmark/v1",
        "timing_mode": "end_to_end_noninstrumented",
        "warmup_excluded": warmup,
        "warmup_pairs_excluded": warmup,
        "repeats": repeats,
        "count_per_bucket": count_per_bucket,
        "case_count": len(selected),
        "pair_count": len(paired),
        "median_native_over_mapped": statistics.median(
            row["native_over_mapped"] for row in paired
        ),
        "median_percent_saved": statistics.median(
            row["percent_saved"] for row in paired
        ),
        "by_bucket": {},
        "runtime": _runtime_metadata(runtime),
        "rows_path": str(rows_path),
        "instrumented_breakdown_included": False,
    }
    for bucket in sorted({str(row["bucket"]) for row in paired}):
        subset = [row for row in paired if str(row["bucket"]) == bucket]
        summary["by_bucket"][bucket] = {
            "pairs": len(subset),
            "median_native_ms": statistics.median(row["native_ms"] for row in subset),
            "median_mapped_ms": statistics.median(row["mapped_ms"] for row in subset),
            "median_native_over_mapped": statistics.median(
                row["native_over_mapped"] for row in subset
            ),
            "median_percent_saved": statistics.median(
                row["percent_saved"] for row in subset
            ),
        }
    with summary_path.open("x") as handle:
        handle.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def benchmark(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: str | Path,
    *,
    warmup: int = 1,
    repeats: int = 3,
    count_per_bucket: int = 16,
) -> dict[str, Any]:
    """Stable campaign-runner name for the paired native/mapped benchmark."""

    return benchmark_native_mapped(
        runtime,
        cases,
        output_path,
        warmup=warmup,
        repeats=repeats,
        count_per_bucket=count_per_bucket,
    )


__all__ = [
    "ARMS",
    "benchmark",
    "benchmark_native_mapped",
    "evaluate",
    "evaluate_one",
    "summarize_rows",
]
