#!/usr/bin/env python3
"""Validate, plot, and report completed frozen MuSiQue probe artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import musique_data  # noqa: E402
import musique_no_context  # noqa: E402


NATIVE_ARMS = ("source_native", "target_native")
CONTROL_ARM = musique_no_context.CONTROL_ARM
ALL_ARMS = (*NATIVE_ARMS, "mapped", CONTROL_ARM)
ARM_LABELS = {
    "source_native": "Native 8B",
    "target_native": "Native 32B",
    "mapped": "V4 8B → 32B",
    CONTROL_ARM: "Native 32B · no passages",
}
ARM_COLORS = {
    "source_native": "#6f6f6f",
    "target_native": "#176b43",
    "mapped": "#111111",
    CONTROL_ARM: "#b56a27",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _same_float(left: Any, right: Any, *, label: str) -> None:
    try:
        valid = math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        valid = False
    _require(valid, f"stored {label} differs from independently recomputed value")


def _finite_nonnegative(value: Any, label: str) -> float:
    _require(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0,
        f"invalid {label}",
    )
    return float(value)


def _validate_frozen_files(
    selection_path: Path, receipt_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    _require(
        not musique_data.EXPECTED_SELECTION_FILE_SHA256.startswith("PENDING")
        and not musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256.startswith("PENDING")
        and not musique_data.EXPECTED_RECEIPT_SHA256.startswith("PENDING"),
        "MuSiQue source pins are not finalized",
    )
    receipt = musique_data.validate_receipt(selection_path, receipt_path)
    selection = json.loads(selection_path.read_text())
    musique_data.validate_selection(
        selection,
        expected_semantic_sha256=musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256,
    )
    _require(
        receipt.get("schema") == "onetriangle.musique-selection-receipt.v1"
        and receipt.get("status") == "frozen-before-inference",
        "MuSiQue receipt is not the frozen pre-inference receipt",
    )
    _require(
        receipt.get("selection_file_sha256") == _sha256(selection_path)
        and receipt.get("selection_semantic_sha256")
        == selection["selection_semantic_sha256"],
        "MuSiQue receipt and selection differ",
    )
    _require(
        receipt.get("model_outcomes_accessed") is False
        and receipt.get("sealed_test_members_opened") is False,
        "MuSiQue receipt violates the outcome-blind development boundary",
    )
    return selection, receipt


def _validate_registry(
    registry: Mapping[str, Any], selection: Mapping[str, Any]
) -> None:
    models = {item.get("id"): item for item in registry.get("models", [])}
    pins = selection["provenance"]
    expected = {
        "qwen3-8b": (pins["source_model_id"], pins["source_model_revision"]),
        "qwen3-32b": (pins["target_model_id"], pins["target_model_revision"]),
    }
    _require(set(expected) <= set(models), "MuSiQue registry lacks a required model")
    for alias, (model_id, revision) in expected.items():
        model = models[alias]
        _require(
            model.get("model_id") == model_id
            and model.get("revision") == revision
            and model.get("loaded") is True,
            f"MuSiQue registry pin differs for {alias}",
        )


def _expected_sampling(case: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "mode": "sample",
        "temperature": musique_data.TEMPERATURE,
        "top_p": musique_data.TOP_P,
        "top_k": musique_data.TOP_K,
        "seed": case["generation_seed"],
    }


def _validate_prefill(
    value: Mapping[str, Any], case: Mapping[str, Any], model: str
) -> None:
    _require(value.get("model") == model, f"{model} preparation model changed")
    _require(
        value.get("context_sha256") == case["context_sha256"]
        and value.get("context_tokens") == case["prefix_tokens"]
        and value.get("token_sha256") == case["prefix_token_sha256"],
        f"{model} preparation prefix evidence changed",
    )
    _require(
        value.get("forward_lengths") == [case["prefix_tokens"]]
        and value.get("forward_audit") == "model_forward_pre_hook",
        f"{model} preparation forward audit changed",
    )
    _finite_nonnegative(value.get("prefill_ms"), f"{model} prefill_ms")


def _validate_preparations(
    artifact: Mapping[str, Any],
    cases: Mapping[str, Mapping[str, Any]],
    phase: str,
) -> None:
    preparations = artifact.get("preparations")
    _require(isinstance(preparations, list), "MuSiQue preparations must be a list")
    ids = [item.get("id") for item in preparations]
    _require(
        len(ids) == len(cases) and set(ids) == set(cases) and len(ids) == len(set(ids)),
        "MuSiQue preparation coverage differs from the frozen cases",
    )
    for preparation in preparations:
        case = cases[preparation["id"]]
        source = preparation.get("source_prefill") or {}
        _validate_prefill(source, case, "qwen3-8b")
        if phase == "native":
            _validate_prefill(
                preparation.get("target_prefill") or {}, case, "qwen3-32b"
            )
            continue
        mapped = preparation.get("mapped_transfer") or {}
        _require(
            mapped.get("source_id") == source.get("id")
            and mapped.get("source_model") == "qwen3-8b"
            and mapped.get("model") == "qwen3-32b"
            and mapped.get("mode") == "mapped",
            "mapped preparation identity changed",
        )
        _require(
            mapped.get("context_tokens") == case["prefix_tokens"]
            and mapped.get("saved_prefill_tokens") == case["prefix_tokens"]
            and mapped.get("token_sha256") == case["prefix_token_sha256"],
            "mapped preparation prefix evidence changed",
        )
        _require(
            mapped.get("target_prefill_tokens") == 0
            and mapped.get("target_forward_lengths") == []
            and mapped.get("forward_audit") == "model_forward_pre_hook",
            "mapped preparation lacks zero-target-prefix evidence",
        )
        _require(
            (mapped.get("mapper") or {}).get("sha256")
            == selection_mapper_sha256(cases),
            "mapped preparation uses a different mapper",
        )
        _finite_nonnegative(mapped.get("transfer_ms"), "mapped transfer_ms")


def selection_mapper_sha256(cases: Mapping[str, Mapping[str, Any]]) -> str:
    # All cases belong to one validated frozen selection; the constant is pinned there.
    del cases
    return musique_data.MAPPER_SHA256


def _validate_decode(
    row: Mapping[str, Any],
    case: Mapping[str, Any],
    expected_model: str,
    close_think_id: int,
    *,
    control: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _require(row.get("hop_count") == case["hop_count"], "row hop count changed")
    _require(row.get("seed") == case["generation_seed"], "row seed changed")
    _require(row.get("question") == case["question"], "row question changed")
    references = [case["answer"], *case["answer_aliases"]]
    _require(row.get("references") == references, "row references changed")
    decode = row.get("decode") or {}
    _require(decode.get("model") == expected_model, "decode model changed")
    _require(
        decode.get("query_tokens") == case["query_tokens"]
        and decode.get("suffix_token_ids") == case["suffix_token_ids"]
        and decode.get("suffix_token_sha256") == case["suffix_token_sha256"],
        "decode suffix evidence changed",
    )
    lengths = decode.get("target_forward_lengths")
    _require(
        isinstance(lengths, list)
        and lengths
        and lengths[0] == case["suffix_tokens"]
        and all(value == 1 for value in lengths[1:]),
        "decode target forward positions changed",
    )
    _require(
        decode.get("sampling_policy") == _expected_sampling(case),
        "decode sampling policy changed",
    )
    generated_ids = row.get("generation_token_ids")
    expected_generated_count = (
        len(generated_ids) - (1 if decode.get("finish_reason") == "eos" else 0)
        if isinstance(generated_ids, list)
        else -1
    )
    _require(
        isinstance(generated_ids, list)
        and generated_ids == decode.get("generation_token_ids")
        and decode.get("generated_tokens") == expected_generated_count,
        "generated token evidence changed",
    )
    parsed = row.get("parse") or {}
    _require(isinstance(parsed.get("parse_ok"), bool), "row parse status is invalid")
    if parsed.get("parse_ok"):
        expected_partition = (
            generated_ids[:-1] if generated_ids and row.get("eos") else generated_ids
        )
        _require(
            parsed.get("reasoning_token_ids", [])
            + [close_think_id]
            + parsed.get("final_token_ids", [])
            == expected_partition,
            "parsed token partition differs from raw generation",
        )
    else:
        _require(
            parsed.get("parse_failure")
            in {"missing_closing_think", "duplicate_closing_think"}
            and parsed.get("final_text", "") == "",
            "parse failure evidence changed",
        )
    prediction = parsed.get("final_text", "") if parsed.get("parse_ok") else ""
    _require(isinstance(prediction, str), "parsed final answer is not text")
    score = (
        musique_data.answer_score(prediction, references)
        if parsed.get("parse_ok")
        else {"f1": 0.0, "em": 0.0, "reference_scores": []}
    )
    stored = row.get("score") or {}
    _same_float(stored.get("f1"), score["f1"], label="MuSiQue F1")
    _same_float(stored.get("em"), score["em"], label="MuSiQue EM")
    finish_reason = decode.get("finish_reason")
    _require(
        row.get("finish_reason") == finish_reason
        and row.get("eos") is (finish_reason == "eos")
        and row.get("truncated") is (finish_reason == "length"),
        "stored completion fields differ from raw decode",
    )
    timing_fields = (
        "prefill_ms" if control else "arm_prefill_ms",
        "receiver_first_token_ms",
        "full_first_token_ms",
        "full_answer_ms",
    )
    if not control:
        timing_fields += ("transfer_ms",)
    for field in timing_fields:
        _finite_nonnegative(row.get(field), field)
    prefill_ms = row["prefill_ms"] if control else row["arm_prefill_ms"]
    transfer_ms = 0.0 if control else row["transfer_ms"]
    _same_float(
        row["full_first_token_ms"],
        prefill_ms + transfer_ms + row["receiver_first_token_ms"],
        label="full first-token timing",
    )
    _same_float(
        row["full_answer_ms"],
        prefill_ms + transfer_ms + decode["decode_ms"],
        label="full answer timing",
    )
    return score, decode


def _validate_artifact(
    artifact: Mapping[str, Any],
    selection: Mapping[str, Any],
    receipt: Mapping[str, Any],
    phase: str,
) -> list[dict[str, Any]]:
    close_think_id = selection["policy"]["close_think_token_id"]
    _require(
        artifact.get("status") == "complete" and artifact.get("evaluable") is True,
        f"MuSiQue {phase} artifact is not complete and evaluable",
    )
    provenance = artifact.get("provenance") or {}
    _require(
        provenance.get("schema") == "onetriangle.musique-probe.v1"
        and provenance.get("phase") == phase,
        f"MuSiQue {phase} artifact provenance changed",
    )
    _require(
        provenance.get("selection_receipt") == receipt
        and provenance.get("selection_file_sha256") == receipt["selection_file_sha256"]
        and provenance.get("selection_semantic_sha256")
        == selection["selection_semantic_sha256"],
        f"MuSiQue {phase} artifact uses another frozen selection",
    )
    sampling = provenance.get("sampling") or {}
    _require(
        sampling
        == {
            "temperature": musique_data.TEMPERATURE,
            "top_p": musique_data.TOP_P,
            "top_k": musique_data.TOP_K,
            "max_new_tokens": musique_data.RESPONSE_BUDGET,
        },
        f"MuSiQue {phase} artifact policy changed",
    )
    _validate_registry(provenance.get("model_registry") or {}, selection)
    cases = {case["id"]: case for case in selection["cases"]}
    _validate_preparations(artifact, cases, phase)
    arms = NATIVE_ARMS if phase == "native" else ("mapped",)
    expected = {(case_id, arm) for case_id in cases for arm in arms}
    rows = artifact.get("rows")
    _require(isinstance(rows, list), f"MuSiQue {phase} rows must be a list")
    keys = [(row.get("id"), row.get("arm")) for row in rows]
    observed = set(keys)
    _require(len(keys) == len(observed), f"MuSiQue {phase} has duplicate rows")
    _require(
        observed == expected,
        f"MuSiQue {phase} coverage mismatch: missing={sorted(expected - observed)!r}, "
        f"extra={sorted(observed - expected)!r}",
    )
    coverage = artifact.get("coverage") or {}
    _require(
        coverage.get("complete") is True
        and coverage.get("expected") == len(expected)
        and coverage.get("observed") == len(expected)
        and coverage.get("unique_observed") == len(expected)
        and coverage.get("missing") == []
        and coverage.get("extra") == []
        and coverage.get("duplicates") == 0,
        f"stored MuSiQue {phase} coverage is inconsistent",
    )
    validated = []
    for row in rows:
        case = cases[row["id"]]
        arm = row["arm"]
        expected_model = "qwen3-8b" if arm == "source_native" else "qwen3-32b"
        score, decode = _validate_decode(row, case, expected_model, close_think_id)
        validated.append(
            {
                **row,
                "recomputed_score": score,
                "generated_tokens": len(decode["generation_token_ids"]),
            }
        )
    return validated


def _validate_control_artifact(
    artifact: Mapping[str, Any],
    manifest: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> list[dict[str, Any]]:
    _require(
        artifact.get("status") == "complete" and artifact.get("evaluable") is True,
        "MuSiQue no-context artifact is not complete and evaluable",
    )
    provenance = artifact.get("provenance") or {}
    _require(
        provenance.get("schema") == "onetriangle.musique-no-context-run.v1",
        "no-context artifact schema changed",
    )
    _require(
        provenance.get("manifest", {}).get("sha256")
        == musique_no_context.EXPECTED_MANIFEST_FILE_SHA256
        and provenance.get("receipt", {}).get("sha256")
        == musique_no_context.EXPECTED_RECEIPT_FILE_SHA256
        and provenance.get("receipt_contents") == receipt,
        "no-context artifact uses another frozen manifest or receipt",
    )
    _require(
        provenance.get("sampling")
        == {
            "temperature": musique_data.TEMPERATURE,
            "top_p": musique_data.TOP_P,
            "top_k": musique_data.TOP_K,
            "max_new_tokens": musique_data.RESPONSE_BUDGET,
        },
        "no-context sampling policy changed",
    )
    _validate_registry(
        provenance.get("registry") or {},
        {
            "provenance": {
                "source_model_id": musique_data.SOURCE_MODEL_ID,
                "source_model_revision": musique_data.SOURCE_MODEL_REVISION,
                "target_model_id": musique_data.TARGET_MODEL_ID,
                "target_model_revision": musique_data.TARGET_MODEL_REVISION,
            }
        },
    )
    _require(
        (provenance.get("tokenizer") or {}).get("vocab_sha256")
        == musique_data.TOKENIZER_VOCAB_SHA256,
        "no-context tokenizer pin changed",
    )
    source_delta = provenance.get("source_telemetry_delta")
    _require(
        isinstance(source_delta, dict)
        and source_delta
        and all(value == 0 for value in source_delta.values()),
        "no-context source model telemetry is not identically zero",
    )
    cases = {case["id"]: case for case in manifest["cases"]}
    preparations = artifact.get("preparations")
    _require(isinstance(preparations, list), "no-context preparations must be a list")
    preparation_ids = [item.get("id") for item in preparations]
    _require(
        len(preparation_ids) == 64
        and set(preparation_ids) == set(cases)
        and len(preparation_ids) == len(set(preparation_ids)),
        "no-context preparation coverage differs",
    )
    for preparation in preparations:
        _validate_prefill(
            preparation.get("target_prefill") or {},
            cases[preparation["id"]],
            "qwen3-32b",
        )
    rows = artifact.get("rows")
    _require(isinstance(rows, list), "no-context rows must be a list")
    keys = [row.get("id") for row in rows]
    _require(
        len(keys) == 64 and set(keys) == set(cases) and len(keys) == len(set(keys)),
        "no-context row coverage differs",
    )
    coverage = artifact.get("coverage") or {}
    _require(
        coverage.get("complete") is True
        and coverage.get("expected") == 64
        and coverage.get("observed") == 64
        and coverage.get("unique_observed") == 64
        and coverage.get("missing") == []
        and coverage.get("extra") == []
        and coverage.get("duplicates") == 0,
        "stored no-context coverage is inconsistent",
    )
    validated = []
    for row in rows:
        _require(row.get("arm") == CONTROL_ARM, "no-context arm changed")
        case = cases[row["id"]]
        score, decode = _validate_decode(
            row,
            case,
            "qwen3-32b",
            manifest["policy"]["close_think_token_id"],
            control=True,
        )
        validated.append(
            {
                **row,
                "recomputed_score": score,
                "generated_tokens": len(decode["generation_token_ids"]),
            }
        )
    summary = artifact.get("summary") or {}
    metrics = _metrics(validated)[CONTROL_ARM]
    _require(summary.get("rows") == 64, "no-context summary row count differs")
    _same_float(summary.get("mean_f1"), metrics["f1"], label="no-context F1")
    _same_float(summary.get("mean_em"), metrics["em"], label="no-context EM")
    _require(
        summary.get("parse_failures") == metrics["parse_failures"],
        "no-context summary parse failures differ",
    )
    for hop in (2, 3, 4):
        observed = summary["by_hop"][str(hop)]
        expected = metrics["by_hop"][str(hop)]
        _require(observed.get("rows") == expected["rows"], "no-context hop rows differ")
        _same_float(observed.get("mean_f1"), expected["f1"], label="no-context hop F1")
        _same_float(observed.get("mean_em"), expected["em"], label="no-context hop EM")
    return validated


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    result = {}
    for arm, items in grouped.items():
        by_hop = {}
        for hop in (2, 3, 4):
            subset = [item for item in items if item["hop_count"] == hop]
            _require(subset, f"{arm} has no {hop}-hop rows")
            by_hop[str(hop)] = {
                "rows": len(subset),
                "f1": statistics.fmean(x["recomputed_score"]["f1"] for x in subset),
                "em": statistics.fmean(x["recomputed_score"]["em"] for x in subset),
            }
        result[arm] = {
            "rows": len(items),
            "f1": statistics.fmean(x["recomputed_score"]["f1"] for x in items),
            "em": statistics.fmean(x["recomputed_score"]["em"] for x in items),
            "by_hop": by_hop,
            "eos": sum(bool(x["eos"]) for x in items),
            "length": sum(bool(x["truncated"]) for x in items),
            "parse_failures": sum(not x["parse"]["parse_ok"] for x in items),
            "generated_tokens": {
                "mean": statistics.fmean(x["generated_tokens"] for x in items),
                "median": statistics.median(x["generated_tokens"] for x in items),
                "max": max(x["generated_tokens"] for x in items),
            },
            "normalized_answer_tokens": {
                "mean": statistics.fmean(
                    len(
                        musique_data.normalize_answer(
                            x["parse"].get("final_text", "")
                        ).split()
                    )
                    for x in items
                ),
                "median": statistics.median(
                    len(
                        musique_data.normalize_answer(
                            x["parse"].get("final_text", "")
                        ).split()
                    )
                    for x in items
                ),
                "max": max(
                    len(
                        musique_data.normalize_answer(
                            x["parse"].get("final_text", "")
                        ).split()
                    )
                    for x in items
                ),
            },
            "median_full_first_token_ms": statistics.median(
                x["full_first_token_ms"] for x in items
            ),
            "median_full_answer_ms": statistics.median(
                x["full_answer_ms"] for x in items
            ),
        }
    return result


def _validate_native_summary(
    artifact: Mapping[str, Any], metrics: Mapping[str, Mapping[str, Any]]
) -> None:
    stored = (artifact.get("summary") or {}).get("arms") or {}
    _require(
        set(stored) == set(NATIVE_ARMS), "stored native summary arm coverage differs"
    )
    for arm in NATIVE_ARMS:
        _require(
            stored[arm].get("rows") == metrics[arm]["rows"], "summary row count differs"
        )
        _same_float(stored[arm].get("mean_f1"), metrics[arm]["f1"], label=f"{arm} F1")
        _same_float(stored[arm].get("mean_em"), metrics[arm]["em"], label=f"{arm} EM")
        _require(
            stored[arm].get("parse_failures") == metrics[arm]["parse_failures"],
            f"stored {arm} parse failures differ",
        )
        for hop in (2, 3, 4):
            observed = stored[arm]["by_hop"][str(hop)]
            expected = metrics[arm]["by_hop"][str(hop)]
            _require(
                observed.get("rows") == expected["rows"], "summary hop rows differ"
            )
            _same_float(observed.get("mean_f1"), expected["f1"], label="hop F1")
            _same_float(observed.get("mean_em"), expected["em"], label="hop EM")
    delta = metrics["target_native"]["f1"] - metrics["source_native"]["f1"]
    summary = artifact.get("summary") or {}
    _same_float(summary.get("target_minus_source_f1"), delta, label="native headroom")
    _require(
        summary.get("native_headroom_gate") is (delta >= 0.05),
        "stored native gate differs from independently recomputed gate",
    )


def _validate_mapped_summary(
    artifact: Mapping[str, Any], metrics: Mapping[str, Mapping[str, Any]]
) -> None:
    summary = artifact.get("summary") or {}
    mapped = summary.get("mapped") or {}
    _require(
        mapped.get("rows") == metrics["mapped"]["rows"], "mapped summary rows differ"
    )
    _same_float(mapped.get("mean_f1"), metrics["mapped"]["f1"], label="mapped F1")
    _same_float(mapped.get("mean_em"), metrics["mapped"]["em"], label="mapped EM")
    _require(
        mapped.get("parse_failures") == metrics["mapped"]["parse_failures"],
        "mapped summary parse failures differ",
    )
    source = metrics["source_native"]["f1"]
    target = metrics["target_native"]["f1"]
    mapped_f1 = metrics["mapped"]["f1"]
    _same_float(
        summary.get("mapped_minus_source_f1"),
        mapped_f1 - source,
        label="mapped minus source F1",
    )
    _same_float(
        summary.get("target_minus_mapped_f1"),
        target - mapped_f1,
        label="target minus mapped F1",
    )
    _same_float(
        summary.get("recovered_native_headroom"),
        (mapped_f1 - source) / (target - source),
        label="recovered native headroom",
    )


def validate(
    native_path: Path,
    selection_path: Path,
    receipt_path: Path,
    mapped_path: Path | None = None,
    control_path: Path | None = None,
    control_manifest_path: Path | None = None,
    control_receipt_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    selection, receipt = _validate_frozen_files(selection_path, receipt_path)
    native = json.loads(native_path.read_text())
    native_rows = _validate_artifact(native, selection, receipt, "native")
    metrics = _metrics(native_rows)
    _validate_native_summary(native, metrics)
    headroom = metrics["target_native"]["f1"] - metrics["source_native"]["f1"]
    gate_passed = headroom >= 0.05
    if not gate_passed:
        _require(
            mapped_path is None, "mapped artifact supplied after native gate failure"
        )
    elif mapped_path is not None:
        mapped = json.loads(mapped_path.read_text())
        _require(
            (
                ((mapped.get("provenance") or {}).get("native_artifact") or {}).get(
                    "sha256"
                )
            )
            == _sha256(native_path),
            "mapped artifact references another native baseline",
        )
        mapped_rows = _validate_artifact(mapped, selection, receipt, "mapped")
        native_rows.extend(mapped_rows)
        metrics = _metrics(native_rows)
        _validate_mapped_summary(mapped, metrics)
    control_args = (control_path, control_manifest_path, control_receipt_path)
    _require(
        all(value is None for value in control_args)
        or all(value is not None for value in control_args),
        "no-context artifact, manifest, and receipt must be supplied together",
    )
    if control_path is not None:
        manifest, control_receipt = musique_no_context.validate_frozen_files(
            control_manifest_path, control_receipt_path
        )
        control = json.loads(control_path.read_text())
        native_rows.extend(
            _validate_control_artifact(control, manifest, control_receipt)
        )
        metrics = _metrics(native_rows)
    return selection, native_rows, metrics


def _paired(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[row["id"]][row["arm"]] = row
    output = []
    for case_id, arms in sorted(grouped.items()):
        _require(set(NATIVE_ARMS) <= set(arms), f"native pairing differs for {case_id}")
        output.append(
            {
                "id": case_id,
                "hop_count": arms["source_native"]["hop_count"],
                "question": arms["source_native"]["question"],
                "references": arms["source_native"]["references"],
                "source_f1": arms["source_native"]["recomputed_score"]["f1"],
                "target_f1": arms["target_native"]["recomputed_score"]["f1"],
                "mapped_f1": (
                    arms["mapped"]["recomputed_score"]["f1"]
                    if "mapped" in arms
                    else None
                ),
                "no_context_f1": (
                    arms[CONTROL_ARM]["recomputed_score"]["f1"]
                    if CONTROL_ARM in arms
                    else None
                ),
                "answers": {
                    arm: {
                        "final_text": row["parse"].get("final_text", ""),
                        "f1": row["recomputed_score"]["f1"],
                        "em": row["recomputed_score"]["em"],
                        "eos": row["eos"],
                        "truncated": row["truncated"],
                        "parse_failure": row["parse"].get("parse_failure"),
                        "generated_tokens": row["generated_tokens"],
                        "normalized_answer_tokens": len(
                            musique_data.normalize_answer(
                                row["parse"].get("final_text", "")
                            ).split()
                        ),
                    }
                    for arm, row in sorted(arms.items())
                },
            }
        )
    return output


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _paired_bootstrap(
    cases: Sequence[Mapping[str, Any]], left: str, right: str
) -> list[float]:
    by_hop = {
        hop: [case for case in cases if case["hop_count"] == hop] for hop in (2, 3, 4)
    }
    rng = random.Random(20261004)
    replicates = []
    for _ in range(10_000):
        sampled = [rng.choice(by_hop[hop]) for hop in (2, 3, 4) for _ in by_hop[hop]]
        replicates.append(
            statistics.fmean(case[left] - case[right] for case in sampled)
        )
    return [_percentile(replicates, 0.025), _percentile(replicates, 0.975)]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: Any, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_quality(metrics: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    arms = [arm for arm in ALL_ARMS if arm in metrics]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for axis, metric, label in (
        (axes[0], "f1", "Answer F1"),
        (axes[1], "em", "Exact match"),
    ):
        x = list(range(4))
        width = 0.8 / len(arms)
        for index, arm in enumerate(arms):
            values = [100 * metrics[arm][metric]] + [
                100 * metrics[arm]["by_hop"][str(hop)][metric] for hop in (2, 3, 4)
            ]
            positions = [value - 0.4 + width / 2 + index * width for value in x]
            axis.bar(
                positions, values, width, label=ARM_LABELS[arm], color=ARM_COLORS[arm]
            )
        axis.set_xticks(x, ["Overall", "2 hop", "3 hop", "4 hop"])
        axis.set_ylabel(f"{label} (%)")
        axis.set_ylim(0, 100)
        axis.set_title(f"Frozen MuSiQue · {label} by reasoning hops")
    axes[1].legend(frameon=False)
    fig.text(
        0.5,
        -0.02,
        "Full final-text score; 32B produced longer answers. No mapped arm: native headroom gate failed.",
        ha="center",
        color="#555555",
        fontsize=9,
    )
    _save(fig, output_dir, "musique-answer-quality")


def plot_paired(cases: Sequence[Mapping[str, Any]], output_dir: Path) -> None:
    mapped = cases[0]["mapped_f1"] is not None
    control = cases[0]["no_context_f1"] is not None
    fig, ax = plt.subplots(figsize=(8, 4.6))
    offsets = {2: -0.18, 3: 0.0, 4: 0.18}
    for hop in (2, 3, 4):
        subset = [case for case in cases if case["hop_count"] == hop]
        native_delta = [
            100 * (case["target_f1"] - case["source_f1"]) for case in subset
        ]
        ax.scatter(
            [hop + offsets[hop]] * len(subset),
            native_delta,
            s=26,
            alpha=0.65,
            label=f"{hop}-hop native" if hop == 2 else None,
            color="#176b43",
        )
        if mapped:
            mapped_delta = [
                100 * (case["mapped_f1"] - case["source_f1"]) for case in subset
            ]
            ax.scatter(
                [hop + offsets[hop] + 0.08] * len(subset),
                mapped_delta,
                s=26,
                alpha=0.65,
                label="Mapped − 8B" if hop == 2 else None,
                color="#111111",
                marker="x",
            )
        if control:
            context_gain = [
                100 * (case["target_f1"] - case["no_context_f1"]) for case in subset
            ]
            ax.scatter(
                [hop + offsets[hop] + 0.16] * len(subset),
                context_gain,
                s=28,
                alpha=0.7,
                color=ARM_COLORS[CONTROL_ARM],
                marker="^",
            )
    ax.axhline(0, color="#777777", linestyle="--", linewidth=1)
    ax.set(
        xticks=[2, 3, 4],
        xlabel="Question hops",
        ylabel="Paired Answer F1 difference (points)",
    )
    ax.set_title("Per-question larger-receiver gain or loss")
    labels = ["Native 32B − 8B"]
    if mapped:
        labels.append("Mapped − 8B")
    if control:
        labels.append("Native 32B passages − no passages")
    ax.legend(labels, frameon=False)
    _save(fig, output_dir, "musique-paired-quality")


def plot_completion(metrics: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    arms = [arm for arm in ALL_ARMS if arm in metrics]
    labels = [ARM_LABELS[arm] for arm in arms]
    colors = [ARM_COLORS[arm] for arm in arms]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = list(range(len(arms)))
    width = 0.24
    for offset, field, label in (
        (-width, "eos", "EOS"),
        (0, "length", "Length"),
        (width, "parse_failures", "Parse failure"),
    ):
        axes[0].bar(
            [value + offset for value in x],
            [metrics[arm][field] for arm in arms],
            width,
            label=label,
        )
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Rows")
    axes[0].set_title("Generation outcomes")
    axes[0].legend(frameon=False)
    values = [metrics[arm]["generated_tokens"]["median"] for arm in arms]
    bars = axes[1].bar(labels, values, color=colors, width=0.62)
    axes[1].bar_label(bars, labels=[f"{value:.0f}" for value in values], padding=3)
    axes[1].set_ylabel("Generated tokens")
    axes[1].set_title("Actual median generation length")
    _save(fig, output_dir, "musique-completion")


def plot_timing(metrics: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    arms = [arm for arm in ALL_ARMS if arm in metrics]
    labels = [ARM_LABELS[arm] for arm in arms]
    values = [metrics[arm]["median_full_first_token_ms"] for arm in arms]
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    bars = ax.bar(labels, values, color=[ARM_COLORS[arm] for arm in arms], width=0.62)
    ax.bar_label(bars, labels=[f"{value:.0f} ms" for value in values], padding=4)
    ax.set_ylabel("Median additive first-token time (ms)")
    ax.set_title("Descriptive timings · no cross-arm speed claim")
    _save(fig, output_dir, "musique-first-token-timing")


def write_report(
    native_path: Path,
    mapped_path: Path | None,
    control_path: Path | None,
    control_manifest_path: Path | None,
    control_receipt_path: Path | None,
    selection_path: Path,
    receipt_path: Path,
    selection: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    source = metrics["source_native"]["f1"]
    target = metrics["target_native"]["f1"]
    headroom = target - source
    gate_passed = headroom >= 0.05
    mapped = metrics.get("mapped")
    comparisons: dict[str, Any] = {
        "native_32b_minus_native_8b_f1_points": 100 * headroom,
        "native_paired_stratified_bootstrap_95_f1_points": [
            100 * value for value in _paired_bootstrap(cases, "target_f1", "source_f1")
        ],
        "native_headroom_gate_passed": gate_passed,
    }
    if mapped:
        mapped_gain = mapped["f1"] - source
        target_gap = target - mapped["f1"]
        comparisons.update(
            {
                "mapped_minus_native_8b_f1_points": 100 * mapped_gain,
                "native_32b_minus_mapped_f1_points": 100 * target_gap,
                "native_headroom_recovery_ratio": mapped_gain / headroom,
                "mapped_minus_native_8b_paired_stratified_bootstrap_95_f1_points": [
                    100 * value
                    for value in _paired_bootstrap(cases, "mapped_f1", "source_f1")
                ],
                "native_32b_minus_mapped_paired_stratified_bootstrap_95_f1_points": [
                    100 * value
                    for value in _paired_bootstrap(cases, "target_f1", "mapped_f1")
                ],
            }
        )
    control = metrics.get(CONTROL_ARM)
    if control:
        document_gain = target - control["f1"]
        comparisons.update(
            {
                "native_32b_with_passages_minus_no_passages_f1_points": 100
                * document_gain,
                "native_32b_with_passages_minus_no_passages_paired_stratified_bootstrap_95_f1_points": [
                    100 * value
                    for value in _paired_bootstrap(cases, "target_f1", "no_context_f1")
                ],
            }
        )
    decision = (
        "native-gate-failed-no-mapped"
        if not gate_passed
        else (
            "native-gate-passed-mapped-reported"
            if mapped
            else "native-gate-passed-awaiting-mapped"
        )
    )
    report = {
        "schema": "onetriangle.musique-report.v1",
        "decision": decision,
        "metrics": metrics,
        "comparisons": comparisons,
        "interpretation_caveat": {
            "text": "The frozen concise-answer metric penalizes verbose answers. Native 32B produced much longer parsed final answers than native 8B, so this preflight does not establish blanket reasoning inferiority.",
            "native_8b_median_normalized_answer_tokens": metrics["source_native"][
                "normalized_answer_tokens"
            ]["median"],
            "native_32b_median_normalized_answer_tokens": metrics["target_native"][
                "normalized_answer_tokens"
            ]["median"],
        },
        "cases": [
            {
                **case,
                "native_32b_minus_native_8b_f1_points": 100
                * (case["target_f1"] - case["source_f1"]),
                "mapped_minus_native_8b_f1_points": (
                    100 * (case["mapped_f1"] - case["source_f1"])
                    if case["mapped_f1"] is not None
                    else None
                ),
                "native_32b_with_passages_minus_no_passages_f1_points": (
                    100 * (case["target_f1"] - case["no_context_f1"])
                    if case["no_context_f1"] is not None
                    else None
                ),
            }
            for case in cases
        ],
        "input_hashes": {
            "native_sha256": _sha256(native_path),
            "mapped_sha256": _sha256(mapped_path) if mapped_path else None,
            "selection_sha256": _sha256(selection_path),
            "receipt_sha256": _sha256(receipt_path),
            "no_context_sha256": _sha256(control_path) if control_path else None,
            "no_context_manifest_sha256": (
                _sha256(control_manifest_path) if control_manifest_path else None
            ),
            "no_context_receipt_sha256": (
                _sha256(control_receipt_path) if control_receipt_path else None
            ),
        },
    }
    (output_dir / "musique-report.json").write_text(json.dumps(report, indent=2) + "\n")
    arms = [arm for arm in ALL_ARMS if arm in metrics]
    lines = [
        "# Frozen MuSiQue multi-hop result",
        "",
        f"**Decision: `{decision}`.** Native 32B minus native 8B is **{100 * headroom:+.1f} Answer F1 points**. "
        + (
            "This passes the preregistered 5-point native headroom gate."
            if gate_passed
            else "This fails the preregistered 5-point native headroom gate, so no mapped arm is reported or authorized."
        ),
        "",
        f"**Interpretation caveat:** the frozen concise-answer metric penalizes verbosity. Native 8B's median parsed final answer was {metrics['source_native']['normalized_answer_tokens']['median']:.0f} normalized tokens, versus {metrics['target_native']['normalized_answer_tokens']['median']:.0f} for native 32B. This native preflight does not establish blanket reasoning inferiority; it shows that 32B under this fixed sampled prompt and answer format scored worse on this concise-answer metric.",
        "",
        "## Answer quality",
        "",
        "| Arm | F1 | EM | EOS | Length stops | Parse failures | Median generated tokens | Rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        item = metrics[arm]
        lines.append(
            f"| {ARM_LABELS[arm]} | {100 * item['f1']:.1f} | {100 * item['em']:.1f} | "
            f"{item['eos']} | {item['length']} | {item['parse_failures']} | "
            f"{item['generated_tokens']['median']:.0f} | {item['rows']} |"
        )
    lines.extend(
        [
            "",
            "### Quality by hop count",
            "",
            "| Arm | Hops | F1 | EM | Rows |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm in arms:
        for hop in (2, 3, 4):
            item = metrics[arm]["by_hop"][str(hop)]
            lines.append(
                f"| {ARM_LABELS[arm]} | {hop} | {100 * item['f1']:.1f} | "
                f"{100 * item['em']:.1f} | {item['rows']} |"
            )
    if mapped:
        lines.extend(
            [
                "",
                f"Mapped minus native 8B is **{comparisons['mapped_minus_native_8b_f1_points']:+.1f} points**; native 32B minus mapped is **{comparisons['native_32b_minus_mapped_f1_points']:+.1f} points**. The mapped path recovers **{100 * comparisons['native_headroom_recovery_ratio']:.1f}%** of the observed native headroom. No mapped-quality acceptance threshold was preregistered.",
            ]
        )
    if control:
        lines.extend(
            [
                "",
                f"Native 32B with the frozen passages exceeds the same model without passages by **{comparisons['native_32b_with_passages_minus_no_passages_f1_points']:+.1f} F1 points**. This paired control describes document gain beyond model prior knowledge; it has no acceptance threshold.",
            ]
        )
    lines.extend(
        [
            "",
            "![Answer quality](musique-answer-quality.png)",
            "",
            "![Paired quality](musique-paired-quality.png)",
            "",
            "![Completion](musique-completion.png)",
            "",
            "![First-token timing](musique-first-token-timing.png)",
            "",
            "First-token values are descriptive measurements only. The no-passage control ran on a separate single GPU while the with-passage 32B receiver was sharded, so these values support no cross-arm speed, throughput, cost, or isolated-latency claim.",
            "",
            "## Integrity and scope",
            "",
            f"- Exact frozen coverage: 64 development cases × {len(arms)} arm(s), with 22 two-hop, 21 three-hop, and 21 four-hop cases.",
            f"- Frozen selection semantic SHA-256: `{selection['selection_semantic_sha256']}`.",
            f"- Native artifact SHA-256: `{_sha256(native_path)}`.",
            f"- Mapped artifact SHA-256: `{_sha256(mapped_path) if mapped_path else 'not run'}`.",
            f"- No-passage control SHA-256: `{_sha256(control_path) if control_path else 'not supplied'}`.",
            "- Every stored answer was independently rescored from the parsed final answer and frozen references. Prefix, suffix, sampling, model, mapper, forward-position, and preparation evidence was checked before plotting.",
            "- This is a small frozen MuSiQue development diagnostic. It does not access sealed test data, establish broad usefulness, or support a product-quality claim.",
        ]
    )
    (output_dir / "MUSIQUE-RESULTS.md").write_text("\n".join(lines) + "\n")
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    native_path = Path(args.native)
    mapped_path = Path(args.mapped) if args.mapped else None
    control_path = Path(args.no_context) if args.no_context else None
    control_manifest_path = (
        Path(args.no_context_manifest) if args.no_context_manifest else None
    )
    control_receipt_path = (
        Path(args.no_context_receipt) if args.no_context_receipt else None
    )
    selection_path = Path(args.selection)
    receipt_path = Path(args.selection_receipt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stems = (
        "musique-answer-quality",
        "musique-paired-quality",
        "musique-completion",
        "musique-first-token-timing",
    )
    outputs = [
        output_dir / f"{stem}.{suffix}" for stem in stems for suffix in ("png", "svg")
    ]
    outputs += [output_dir / "musique-report.json", output_dir / "MUSIQUE-RESULTS.md"]
    existing = [path.name for path in outputs if path.exists()]
    if existing:
        raise ValueError(f"refusing to overwrite existing MuSiQue reports: {existing}")
    selection, rows, metrics = validate(
        native_path,
        selection_path,
        receipt_path,
        mapped_path,
        control_path,
        control_manifest_path,
        control_receipt_path,
    )
    _style()
    cases = _paired(rows)
    plot_quality(metrics, output_dir)
    plot_paired(cases, output_dir)
    plot_completion(metrics, output_dir)
    plot_timing(metrics, output_dir)
    report = write_report(
        native_path,
        mapped_path,
        control_path,
        control_manifest_path,
        control_receipt_path,
        selection_path,
        receipt_path,
        selection,
        metrics,
        cases,
        output_dir,
    )
    print(
        json.dumps(
            {"status": "complete", "decision": report["decision"]}, sort_keys=True
        )
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", required=True, help="Completed 128-row native artifact"
    )
    parser.add_argument(
        "--mapped", help="Optional completed 64-row conditional V4 artifact"
    )
    parser.add_argument(
        "--no-context", help="Optional completed 64-row no-passage control"
    )
    parser.add_argument("--no-context-manifest", help="Frozen no-passage manifest")
    parser.add_argument("--no-context-receipt", help="Frozen no-passage receipt")
    parser.add_argument(
        "--selection", required=True, help="Frozen MuSiQue selection JSON"
    )
    parser.add_argument(
        "--selection-receipt", required=True, help="Pinned selection receipt JSON"
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
