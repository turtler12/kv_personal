#!/usr/bin/env python3
"""Independently verify the frozen benchmark from raw JSONL outputs.

Usage:
    research/kv-transfer/.venv/bin/python \
      demos/onetriangle-transfer/verify_results.py \
      results/onetriangle-qwen-studio-20261003 \
      --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
      --frozen-manifest results/onetriangle-qwen-studio-20261003/frozen-evaluation-v4.json \
      --checkpoint results/onetriangle-qwen-studio-20261003/training-v4/best.pt \
      --output results/onetriangle-qwen-studio-20261003/independent-verification-v4.json

The benchmark summary is used only for a consistency comparison. All reported
scores, coverage, timing arithmetic, and acceptance decisions are recomputed
from ``benchmark-rows.jsonl`` and the sealed dataset. The command always writes
``independent-verification.json`` and exits nonzero when frozen acceptance fails.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
from typing import Any, Iterable, Mapping, Sequence


SOURCE_IDENTITY = (
    "Qwen/Qwen3-8B",
    "b968826d9c46dd6066d109eabc6255188de91218",
)
TARGET_IDENTITY = (
    "Qwen/Qwen3-32B",
    "9216db5781bf21249d130ec9da846c4624c16137",
)
EXPECTED_CATEGORIES = {
    "exact_identifier_copy",
    "service_owner_lookup",
    "two_hop_route_to_runbook",
    "grounded_capacity_arithmetic",
}
EXPECTED_ARMS = {"source_native", "target_native", "mapped"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not a JSON object")
        rows.append(value)
    return rows


def _check(checks: list[dict[str, Any]], name: str, passed: bool, **details: Any) -> bool:
    checks.append({"name": name, "passed": bool(passed), **details})
    return bool(passed)


def _correct(decode: Mapping[str, Any], answer: str) -> bool:
    return decode.get("finish_reason") == "eos" and str(decode.get("text", "")).strip() == answer.strip()


def _strict_correct(decode: Mapping[str, Any], answer: str) -> bool:
    return decode.get("finish_reason") == "eos" and decode.get("text") == answer


def _document_cluster_interval(
    rows: Sequence[Mapping[str, Any]],
    *,
    samples: int = 2_000,
    seed: int = 20261003,
) -> tuple[float, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["document_id"])].append(
            float(_correct(row["decode"], str(row["answer"])))
        )
    documents = sorted(grouped)
    if not documents:
        return 0.0, 0.0
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        values = []
        for _document in documents:
            values.extend(grouped[rng.choice(documents)])
        estimates.append(statistics.mean(values))
    estimates.sort()
    last = samples - 1
    return estimates[int(0.025 * last)], estimates[int(0.975 * last)]


def _question_target(query: str, category: str) -> str:
    patterns = {
        "exact_identifier_copy": r"^For (.*?), copy only",
        "service_owner_lookup": r"owner of (.*?)\? Return",
        "two_hop_route_to_runbook": r"^Follow incident route (\S+) and",
        "grounded_capacity_arithmetic": r"^For (.*?), add primary",
    }
    match = re.search(patterns[category], query)
    if not match:
        raise ValueError(f"cannot parse {category} query: {query}")
    return match.group(1)


def _answer_from_context(context: str, question: Mapping[str, Any]) -> str:
    category = str(question["category"])
    target = _question_target(str(question["query"]), category)
    if category == "two_hop_route_to_runbook":
        match = re.search(
            rf"Incident route {re.escape(target)} resolves to runbook (RB-[\d-]+)\.",
            context,
        )
        if not match:
            raise ValueError(f"route {target} is absent from context")
        return match.group(1)

    blocks = [
        block
        for block in context.split("\n\n")
        if target in block and "Rollback configuration" in block
    ]
    if len(blocks) != 1:
        raise ValueError(f"expected one fact block for {target}, found {len(blocks)}")
    block = blocks[0]
    if category == "exact_identifier_copy":
        pattern = r"Rollback configuration is pinned to (rev-\d{4}\.\d{3})\."
    elif category == "service_owner_lookup":
        pattern = r"Accountability: (.*?) owns this service"
    else:
        match = re.search(r"primary=(\d+) units; standby=(\d+) units", block)
        if not match:
            raise ValueError(f"capacity facts for {target} are absent")
        return str(int(match.group(1)) + int(match.group(2)))
    match = re.search(pattern, block)
    if not match:
        raise ValueError(f"answer fact for {target} is absent")
    return match.group(1)


def _audit_dataset(data: Mapping[str, Any], checks: list[dict[str, Any]]) -> dict[str, Any]:
    splits = data["splits"]
    metadata = data["metadata"]
    counts = {name: len(documents) for name, documents in splits.items()}
    expected_counts = metadata["split_document_counts"]
    _check(checks, "dataset_split_counts", counts == expected_counts, observed=counts, expected=expected_counts)

    all_documents = [document for documents in splits.values() for document in documents]
    ids = [document["id"] for document in all_documents]
    signatures = [document["fact_signature"] for document in all_documents]
    _check(
        checks,
        "dataset_split_isolation",
        len(ids) == len(set(ids)) and len(signatures) == len(set(signatures)),
        documents=len(all_documents),
        unique_ids=len(set(ids)),
        unique_fact_signatures=len(set(signatures)),
    )

    label_errors = []
    for document in all_documents:
        questions = document["questions"]
        if len(questions) != 4 or {question["category"] for question in questions} != EXPECTED_CATEGORIES:
            label_errors.append({"document_id": document["id"], "error": "question coverage"})
            continue
        for question in questions:
            observed = _answer_from_context(document["context"], question)
            if observed != question["answer"]:
                label_errors.append(
                    {
                        "document_id": document["id"],
                        "category": question["category"],
                        "declared": question["answer"],
                        "parsed": observed,
                    }
                )
        changed = _answer_from_context(document["control"]["wrong_context"], questions[0])
        if changed != document["control"]["wrong_context_question0_answer"]:
            label_errors.append(
                {"document_id": document["id"], "error": "counterfactual label mismatch"}
            )
        for question in questions[1:]:
            if _answer_from_context(document["control"]["wrong_context"], question) != question["answer"]:
                label_errors.append(
                    {"document_id": document["id"], "error": "counterfactual changed non-Q0 fact"}
                )
    _check(
        checks,
        "dataset_compositional_labels",
        not label_errors,
        documents=len(all_documents),
        parsed_answers=len(all_documents) * 8,
        errors=label_errors[:20],
    )
    return {"split_counts": counts, "label_errors": label_errors}


def _audit_decode(decode: Mapping[str, Any]) -> bool:
    lengths = decode.get("target_forward_lengths")
    generated = decode.get("generation_token_ids")
    if not isinstance(lengths, list) or not isinstance(generated, list) or not lengths:
        return False
    visible = len(generated) - int(decode.get("finish_reason") == "eos")
    return bool(
        decode.get("forward_audit") == "model_forward_pre_hook"
        and len(lengths) == len(generated)
        and all(length == 1 for length in lengths[1:])
        and decode.get("target_forward_tokens") == sum(lengths)
        and decode.get("generated_tokens") == visible
        and decode.get("target_prefill_tokens") == 0
    )


def _all_decodes(rows: Sequence[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    for row in rows:
        if isinstance(row.get("decode"), dict):
            yield row["decode"]
        if row.get("experiment") == "fanout":
            for items in row["decodes"].values():
                for item in items:
                    yield item["decode"]


def _counterfactual_kind(original: str, expected: str, observed: str) -> str:
    pattern = re.compile(r"^rev-(\d{4})\.(\d{3})$")
    old_match = pattern.fullmatch(original)
    expected_match = pattern.fullmatch(expected)
    observed_match = pattern.fullmatch(observed)
    if not (old_match and expected_match and observed_match):
        return "malformed"
    if observed_match.group(1) == old_match.group(1) and observed_match.group(2) == expected_match.group(2):
        return "original_prefix_changed_suffix"
    if observed_match.group(2) == expected_match.group(2):
        return "changed_suffix_other_prefix"
    return "other_well_formed_revision"


def _recompute(
    root: Path,
    *,
    dataset_path: Path,
    frozen_path: Path,
    mapper_path: Path,
) -> dict[str, Any]:
    rows_path = root / "benchmark-rows.jsonl"
    benchmark_path = root / "benchmark.json"
    data = json.loads(dataset_path.read_text())
    rows = _load_jsonl(rows_path)
    benchmark = json.loads(benchmark_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    checks: list[dict[str, Any]] = []
    required_documents = int(frozen["test_documents"])
    required_questions = int(frozen["test_questions"])
    required_arms = tuple(frozen["arms"])
    required_lengths = tuple(int(value) for value in frozen["length_probe_nominal_tokens"])
    required_latency_documents = int(frozen["length_probe_docs"])
    required_repetitions = int(frozen["repetitions"])

    dataset_digest = _sha256(dataset_path)
    test_digest = _canonical_sha256(data["splits"]["test"])
    mapper_digest = _sha256(mapper_path)
    _check(
        checks,
        "frozen_input_hashes",
        dataset_digest == frozen["dataset_sha256"] == benchmark["provenance"]["dataset_sha256"]
        and test_digest == frozen["test_split_sha256"] == data["metadata"]["test_split_sha256"]
        and mapper_digest == frozen["mapper_sha256"] == benchmark["provenance"]["mapper_sha256"],
        dataset_sha256=dataset_digest,
        test_split_sha256=test_digest,
        mapper_sha256=mapper_digest,
    )
    dataset_audit = _audit_dataset(data, checks)
    test_documents = data["splits"]["test"][:required_documents]
    documents_by_id = {document["id"]: document for document in test_documents}
    provenance = benchmark["provenance"]
    frozen_contract_valid = bool(
        len(data["splits"]["test"]) == required_documents
        and required_questions
        == required_documents * int(data["metadata"]["questions_per_document"])
        and set(required_arms) == EXPECTED_ARMS
        and int(provenance["documents"]) == required_documents
        and tuple(provenance["lengths"]) == required_lengths
        and int(provenance["latency_documents"]) == required_latency_documents
        and int(provenance["repetitions"]) == required_repetitions
    )
    _check(
        checks,
        "frozen_manifest_coverage_contract",
        frozen_contract_valid,
        test_documents=len(data["splits"]["test"]),
        test_questions=required_questions,
        arms=list(required_arms),
        lengths=list(required_lengths),
        latency_documents=required_latency_documents,
        repetitions=required_repetitions,
    )
    _check(
        checks,
        "completed_frozen_evaluation_contract",
        bool(
            benchmark.get("status") == "complete"
            and provenance.get("completed")
            and frozen.get("mapper_frozen") is True
            and frozen.get("test_used_for_selection") is False
            and data["metadata"].get("test_split_sealed_before_training") is True
            and data["metadata"].get("test_outcomes_included") is False
        ),
        benchmark_status=benchmark.get("status"),
        mapper_frozen=frozen.get("mapper_frozen"),
        test_used_for_selection=frozen.get("test_used_for_selection"),
        test_split_sealed_before_training=data["metadata"].get(
            "test_split_sealed_before_training"
        ),
        test_outcomes_included=data["metadata"].get("test_outcomes_included"),
    )

    counts = Counter(row.get("experiment") for row in rows)
    same_model_cases = min(8, required_documents)
    expected_counts = {
        "quality": required_questions * len(required_arms),
        "control": required_documents * 2 + same_model_cases * 2,
        "latency": len(required_lengths)
        * required_latency_documents
        * required_repetitions
        * len(required_arms),
        "fanout": len(required_lengths) * 3,
    }
    _check(checks, "raw_experiment_coverage", dict(counts) == expected_counts, observed=dict(counts), expected=expected_counts)
    quality = [row for row in rows if row.get("experiment") == "quality"]
    controls = [row for row in rows if row.get("experiment") == "control"]
    latency = [row for row in rows if row.get("experiment") == "latency"]
    fanout = [row for row in rows if row.get("experiment") == "fanout"]

    expected_quality_keys = {
        (document["id"], question_index, arm)
        for document in test_documents
        for question_index in range(4)
        for arm in required_arms
    }
    quality_keys = {(row["document_id"], row["question_index"], row["arm"]) for row in quality}
    _check(
        checks,
        "quality_case_coverage",
        quality_keys == expected_quality_keys and len(quality_keys) == len(quality),
        unique_cases=len(quality_keys),
        expected_cases=len(expected_quality_keys),
    )

    quality_flag_errors = []
    quality_by_key = {}
    timing_errors = []
    transfer_errors = []
    identity_errors = []
    mapper_metadata_by_hash: dict[str, Mapping[str, Any]] = {}
    for row in quality:
        document = documents_by_id[row["document_id"]]
        question = document["questions"][row["question_index"]]
        quality_by_key[(row["document_id"], row["question_index"], row["arm"])] = row
        recomputed = _correct(row["decode"], question["answer"])
        strict = _strict_correct(row["decode"], question["answer"])
        if (
            row["answer"] != question["answer"]
            or row["query"] != question["query"]
            or row["category"] != question["category"]
            or row["correct"] != recomputed
            or row["strict_correct"] != strict
        ):
            quality_flag_errors.append([row["document_id"], row["question_index"], row["arm"]])
        prefill = row["prefill"]
        transfer = row["transfer"]
        expected_full = prefill["prefill_ms"] + row["decode"]["first_token_ms"]
        if row["arm"] == "mapped":
            expected_full += transfer["transfer_ms"]
            metadata = transfer.get("mapper", {}).get("metadata", {})
            mapper_metadata_by_hash[_canonical_sha256(metadata)] = metadata
            if (
                transfer.get("mode") != "mapped"
                or transfer.get("target_prefill_tokens") != 0
                or transfer.get("target_forward_lengths") != []
                or transfer.get("forward_audit") != "model_forward_pre_hook"
                or transfer.get("token_sha256") != prefill.get("token_sha256")
                or transfer.get("context_tokens") != prefill.get("context_tokens")
                or transfer.get("mapper", {}).get("sha256") != mapper_digest
                or row["decode"].get("cache_tokens")
                != transfer.get("context_tokens")
            ):
                transfer_errors.append([row["document_id"], row["question_index"]])
            observed_identity = (
                metadata.get("source_model_id"), metadata.get("source_revision"),
                metadata.get("target_model_id"), metadata.get("target_revision"),
            )
            if observed_identity != (*SOURCE_IDENTITY, *TARGET_IDENTITY):
                identity_errors.append(observed_identity)
        if abs(row["full_first_token_ms"] - expected_full) > 1e-6:
            timing_errors.append(["quality", row["document_id"], row["arm"]])
        if prefill.get("forward_lengths") != [prefill.get("context_tokens")] or prefill.get("forward_audit") != "model_forward_pre_hook":
            transfer_errors.append(["prefill", row["document_id"], row["arm"]])

    _check(checks, "raw_quality_scores_recomputed", not quality_flag_errors, errors=quality_flag_errors[:20])
    _check(
        checks,
        "mapped_zero_target_prefix_and_token_hash",
        not transfer_errors,
        mapped_rows=sum(row["arm"] == "mapped" for row in quality),
        errors=transfer_errors[:20],
    )
    registry = {
        item["alias"]: (item["model_id"], item["revision"])
        for item in benchmark["provenance"]["model_registry"]["models"]
    }
    registry_valid = registry == {"qwen3-8b": SOURCE_IDENTITY, "qwen3-32b": TARGET_IDENTITY}
    _check(checks, "pinned_model_and_mapper_identity", registry_valid and not identity_errors, registry=registry, errors=identity_errors[:10])
    mapper_metadata = next(iter(mapper_metadata_by_hash.values()), {})
    dev_metrics = mapper_metadata.get("dev_metrics", {})
    checkpoint_provenance_valid = bool(
        len(mapper_metadata_by_hash) == 1
        and mapper_metadata.get("step") == frozen.get("selected_step")
        and dev_metrics.get("correct") == frozen.get("dev_correct")
        and dev_metrics.get("questions") == frozen.get("dev_questions")
        and mapper_metadata.get("dataset", {}).get("test_accessed") is False
    )
    _check(
        checks,
        "checkpoint_selection_provenance",
        checkpoint_provenance_valid,
        unique_mapper_metadata_records=len(mapper_metadata_by_hash),
        checkpoint_step=mapper_metadata.get("step"),
        frozen_selected_step=frozen.get("selected_step"),
        checkpoint_dev_correct=dev_metrics.get("correct"),
        frozen_dev_correct=frozen.get("dev_correct"),
        checkpoint_dev_questions=dev_metrics.get("questions"),
        frozen_dev_questions=frozen.get("dev_questions"),
        checkpoint_test_accessed=mapper_metadata.get("dataset", {}).get(
            "test_accessed"
        ),
    )

    token_hash_errors = []
    for document in test_documents:
        document_rows = [
            row for row in quality if row["document_id"] == document["id"]
        ]
        token_hashes = {row["prefill"].get("token_sha256") for row in document_rows}
        context_hashes = {
            row["prefill"].get("context_sha256") for row in document_rows
        }
        context_lengths = {
            row["prefill"].get("context_tokens") for row in document_rows
        }
        if (
            len(token_hashes) != 1
            or None in token_hashes
            or len(context_hashes) != 1
            or None in context_hashes
            or len(context_lengths) != 1
            or any(
                row["decode"].get("cache_tokens")
                != row["prefill"].get("context_tokens")
                for row in document_rows
            )
        ):
            token_hash_errors.append(document["id"])
    _check(
        checks,
        "canonical_token_hash_and_cache_length_consistency",
        not token_hash_errors,
        documents=len(test_documents),
        errors=token_hash_errors[:20],
    )

    all_decodes = list(_all_decodes(rows))
    _check(
        checks,
        "decode_forward_audit",
        all(_audit_decode(decode) for decode in all_decodes),
        audited_decodes=len(all_decodes),
    )

    quality_metrics = []
    category_metrics = []
    for arm in required_arms:
        arm_rows = [row for row in quality if row["arm"] == arm]
        passed = sum(_correct(row["decode"], row["answer"]) for row in arm_rows)
        strict_passed = sum(
            _strict_correct(row["decode"], row["answer"]) for row in arm_rows
        )
        confidence_low, confidence_high = _document_cluster_interval(arm_rows)
        quality_metrics.append(
            {
                "arm": arm,
                "passed": passed,
                "total": len(arm_rows),
                "accuracy": passed / len(arm_rows),
                "strict_passed": strict_passed,
                "strict_accuracy": strict_passed / len(arm_rows),
                "confidence_low": confidence_low,
                "confidence_high": confidence_high,
                "confidence_method": "2,000-sample deterministic document-cluster bootstrap",
                "truncated": sum(
                    row["decode"].get("finish_reason") == "length"
                    for row in arm_rows
                ),
            }
        )
        for category in sorted(EXPECTED_CATEGORIES):
            selected = [row for row in arm_rows if row["category"] == category]
            category_metrics.append(
                {
                    "arm": arm,
                    "category": category,
                    "passed": sum(_correct(row["decode"], row["answer"]) for row in selected),
                    "total": len(selected),
                    "truncated": sum(
                        row["decode"].get("finish_reason") == "length"
                        for row in selected
                    ),
                }
            )
    quality_map = {item["arm"]: item for item in quality_metrics}

    control_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in controls:
        control_groups[row["arm"]].append(row)
    expected_control_counts = {
        "same_model_reinjection": same_model_cases,
        "immutable_fanout": same_model_cases,
        "wrong_source_counterfactual": required_documents,
        "no_context_answer": required_documents,
    }
    _check(
        checks,
        "control_case_coverage",
        {arm: len(items) for arm, items in control_groups.items()} == expected_control_counts,
        observed={arm: len(items) for arm, items in control_groups.items()},
        expected=expected_control_counts,
    )

    same_model_errors = []
    for row in control_groups["same_model_reinjection"]:
        tokens = row["decode"]["generation_token_ids"]
        native_tokens = quality_by_key[
            (row["document_id"], 0, "target_native")
        ]["decode"]["generation_token_ids"]
        if (
            tokens != row["expected_generation_token_ids"]
            or row["expected_generation_token_ids"] != native_tokens
            or row["correct"] != (tokens == row["expected_generation_token_ids"])
        ):
            same_model_errors.append(row["document_id"])
    immutable_errors = []
    for row in control_groups["immutable_fanout"]:
        expected_tokens = quality_by_key[(row["document_id"], 0, "mapped")]["decode"]["generation_token_ids"]
        if row["decode"]["generation_token_ids"] != expected_tokens or not row["correct"]:
            immutable_errors.append(row["document_id"])
    _check(checks, "same_model_generation_token_identity", not same_model_errors, errors=same_model_errors)
    _check(checks, "immutable_cache_generation_token_identity", not immutable_errors, errors=immutable_errors)

    counterfactual_failures = []
    target_block_counts = Counter()
    target_block_failures = Counter()
    for row in control_groups["wrong_source_counterfactual"]:
        document = documents_by_id[row["document_id"]]
        original = document["questions"][0]["answer"]
        expected = document["control"]["wrong_context_question0_answer"]
        observed = str(row["decode"]["text"]).strip()
        passed = _correct(row["decode"], expected)
        target = _question_target(document["questions"][0]["query"], "exact_identifier_copy")
        blocks = [block for block in document["control"]["wrong_context"].split("\n\n") if "Rollback configuration" in block]
        block_index = next(index for index, block in enumerate(blocks) if target in block)
        target_block_counts[block_index] += 1
        target_block_failures[block_index] += int(not passed)
        if row["expected"] != expected or row["correct"] != passed:
            quality_flag_errors.append(["counterfactual", row["document_id"]])
        if not passed:
            counterfactual_failures.append(
                {
                    "document_id": row["document_id"],
                    "original": original,
                    "expected_changed": expected,
                    "observed": observed,
                    "finish_reason": row["decode"]["finish_reason"],
                    "target_fact_block_index": block_index,
                    "failure_kind": _counterfactual_kind(original, expected, observed),
                }
            )
    counterfactual_passed = len(control_groups["wrong_source_counterfactual"]) - len(counterfactual_failures)
    counterfactual_rate = counterfactual_passed / len(control_groups["wrong_source_counterfactual"])
    no_context_answered_gold = 0
    no_context_flag_errors = []
    for row in control_groups["no_context_answer"]:
        answer = documents_by_id[row["document_id"]]["questions"][0]["answer"]
        answered_gold = _correct(row["decode"], answer)
        no_context_answered_gold += int(answered_gold)
        if row["answered_gold"] != answered_gold or row["correct"] != (not answered_gold):
            no_context_flag_errors.append(row["document_id"])
    _check(checks, "control_flags_recomputed", not no_context_flag_errors and not quality_flag_errors, errors=no_context_flag_errors + quality_flag_errors[:20])

    latency_keys = {
        (row["nominal_length"], row["document_id"], row["repetition"], row["arm"])
        for row in latency
    }
    expected_latency_keys = {
        (length, document["id"], repetition, arm)
        for length in required_lengths
        for document in test_documents[:required_latency_documents]
        for repetition in range(1, required_repetitions + 1)
        for arm in required_arms
    }
    _check(checks, "latency_case_coverage", latency_keys == expected_latency_keys and len(latency_keys) == len(latency), unique_cases=len(latency_keys), expected_cases=len(expected_latency_keys))
    for row in latency:
        expected_full = row["source_prefill_ms"] + row["transfer_ms"] + row["receiver_first_token_ms"]
        if (
            abs(row["full_first_token_ms"] - expected_full) > 1e-6
            or abs(row["receiver_first_token_ms"] - row["decode"]["first_token_ms"]) > 1e-6
            or abs(row["decode_ms"] - row["decode"]["decode_ms"]) > 1e-6
        ):
            timing_errors.append(["latency", row["nominal_length"], row["document_id"], row["arm"]])

    latency_metrics = []
    speed_quality_checks = []
    for length in required_lengths:
        arms = {}
        for arm in required_arms:
            selected = [row for row in latency if row["nominal_length"] == length and row["arm"] == arm]
            arms[arm] = {
                "samples": len(selected),
                "correct": sum(_correct(row["decode"], documents_by_id[row["document_id"]]["questions"][0]["answer"]) for row in selected),
                "median_full_first_token_ms": statistics.median(row["full_first_token_ms"] for row in selected),
            }
        paired = defaultdict(dict)
        for row in latency:
            if row["nominal_length"] == length:
                paired[(row["document_id"], row["repetition"])][row["arm"]] = row
        preserves_native_answers = all(
            not values["target_native"]["correct"] or values["mapped"]["correct"]
            for values in paired.values()
        )
        speed_quality_checks.append(
            {
                "nominal_length": length,
                "passed": arms["mapped"]["median_full_first_token_ms"] < arms["target_native"]["median_full_first_token_ms"] and preserves_native_answers,
                "mapped_beats_native_ttft": arms["mapped"]["median_full_first_token_ms"] < arms["target_native"]["median_full_first_token_ms"],
                "mapped_preserves_every_native_answer": preserves_native_answers,
            }
        )
        latency_metrics.append({"nominal_length": length, "arms": arms})

    expected_fanout_keys = {
        (length, queries) for length in required_lengths for queries in (1, 4, 16)
    }
    fanout_keys = {(row["nominal_length"], row["queries"]) for row in fanout}
    fanout_errors = []
    fanout_metrics = []
    fanout_token_baselines: dict[tuple[int, str, int], tuple[int, ...]] = {}
    first_document = test_documents[0]["id"]
    for row in fanout:
        length = row["nominal_length"]
        latency_setup = {
            arm: next(
                item["source_prefill_ms"] + item["transfer_ms"]
                for item in latency
                if item["nominal_length"] == length
                and item["document_id"] == first_document
                and item["repetition"] == 1
                and item["arm"] == arm
            )
            for arm in ("mapped", "target_native")
        }
        recomputed = {}
        token_stable = True
        for arm, total_field in (("mapped", "reuse_ms"), ("target_native", "native_ms")):
            items = row["decodes"][arm]
            correct = sum(_correct(item["decode"], item["answer"]) for item in items)
            total = latency_setup[arm] + sum(item["decode"]["decode_ms"] for item in items)
            recomputed[arm] = {"correct": correct, "total": len(items), "accuracy": correct / len(items), "total_ms": total}
            by_query: dict[int, tuple[int, ...]] = {}
            for item in items:
                tokens = tuple(item["decode"]["generation_token_ids"])
                prior = by_query.setdefault(item["query_index"], tokens)
                token_stable &= prior == tokens
                across_counts = fanout_token_baselines.setdefault(
                    (length, arm, item["query_index"]), tokens
                )
                token_stable &= across_counts == tokens
            if abs(total - row[total_field]) > 1e-6:
                fanout_errors.append([length, row["queries"], arm, "total arithmetic"])
        if abs(row["speedup"] - row["native_ms"] / row["reuse_ms"]) > 1e-12 or not token_stable:
            fanout_errors.append([length, row["queries"], "speedup or token stability"])
        fanout_metrics.append(
            {
                "nominal_length": length,
                "queries": row["queries"],
                "mapped": recomputed["mapped"],
                "target_native": recomputed["target_native"],
                "mapped_vs_native_speedup": row["native_ms"] / row["reuse_ms"],
                "generation_tokens_stable_across_repeated_queries": token_stable,
            }
        )
    _check(checks, "fanout_case_coverage", fanout_keys == expected_fanout_keys and len(fanout_keys) == len(fanout), unique_cases=len(fanout_keys), expected_cases=len(expected_fanout_keys))
    _check(checks, "timing_arithmetic", not timing_errors and not fanout_errors, errors=(timing_errors + fanout_errors)[:30])

    benchmark_rows_equal = benchmark.get("rows") == rows
    _check(checks, "benchmark_embedded_rows_match_raw_jsonl", benchmark_rows_equal, raw_rows=len(rows), embedded_rows=len(benchmark.get("rows", [])))
    reported_quality = {
        item["arm"]: (item["passed"], item["total"])
        for item in benchmark["summary"]["quality"]
    }
    recomputed_quality = {
        item["arm"]: (item["passed"], item["total"]) for item in quality_metrics
    }
    reported_controls = {
        item["arm"]: (item["passed"], item["total"])
        for item in benchmark["summary"]["controls"]
    }
    recomputed_controls = {
        "same_model_reinjection": (same_model_cases - len(same_model_errors), same_model_cases),
        "immutable_fanout": (same_model_cases - len(immutable_errors), same_model_cases),
        "wrong_source_counterfactual": (counterfactual_passed, required_documents),
        "no_context_answer": (required_documents - no_context_answered_gold, required_documents),
    }
    _check(
        checks,
        "reported_summary_matches_raw_recomputation",
        reported_quality == recomputed_quality and reported_controls == recomputed_controls,
        reported_quality=reported_quality,
        recomputed_quality=recomputed_quality,
        reported_controls=reported_controls,
        recomputed_controls=recomputed_controls,
    )

    native_quality_pass = quality_map["target_native"]["accuracy"] >= 0.95
    mapped_quality_pass = quality_map["mapped"]["accuracy"] >= 0.95 and abs(quality_map["mapped"]["accuracy"] - quality_map["target_native"]["accuracy"]) <= 0.05
    context_changed_pass = counterfactual_rate >= 0.90
    no_context_rate = no_context_answered_gold / len(control_groups["no_context_answer"])
    no_context_pass = no_context_rate <= 0.10
    integrity_check_names = {
        "frozen_input_hashes", "dataset_split_counts", "dataset_split_isolation",
        "dataset_compositional_labels", "frozen_manifest_coverage_contract",
        "completed_frozen_evaluation_contract",
        "raw_experiment_coverage", "quality_case_coverage",
        "raw_quality_scores_recomputed", "mapped_zero_target_prefix_and_token_hash",
        "pinned_model_and_mapper_identity", "checkpoint_selection_provenance",
        "canonical_token_hash_and_cache_length_consistency", "decode_forward_audit",
        "control_case_coverage",
        "same_model_generation_token_identity", "immutable_cache_generation_token_identity",
        "control_flags_recomputed", "latency_case_coverage", "fanout_case_coverage",
        "timing_arithmetic", "benchmark_embedded_rows_match_raw_jsonl",
        "reported_summary_matches_raw_recomputation",
    }
    integrity_pass = all(check["passed"] for check in checks if check["name"] in integrity_check_names)
    performance_pass = all(item["passed"] for item in speed_quality_checks)
    acceptance_checks = [
        {"name": "integrity", "passed": integrity_pass},
        {"name": "native_32b_quality_at_least_95_percent", "passed": native_quality_pass, "observed": quality_map["target_native"]},
        {"name": "mapped_quality_at_least_95_percent_and_within_5pp", "passed": mapped_quality_pass, "observed": quality_map["mapped"], "native_accuracy": quality_map["target_native"]["accuracy"]},
        {"name": "changed_fact_counterfactual_at_least_90_percent", "passed": context_changed_pass, "passed_cases": counterfactual_passed, "total": len(control_groups["wrong_source_counterfactual"]), "accuracy": counterfactual_rate, "threshold": 0.90},
        {"name": "no_context_gold_at_most_10_percent", "passed": no_context_pass, "answered_gold": no_context_answered_gold, "total": len(control_groups["no_context_answer"]), "rate": no_context_rate, "threshold": 0.10},
        {"name": "exploratory_length_speed_and_quality", "passed": performance_pass, "buckets": speed_quality_checks},
    ]
    overall_pass = all(check["passed"] for check in acceptance_checks)
    failure_kinds = Counter(item["failure_kind"] for item in counterfactual_failures)
    late_blocks_total = sum(count for index, count in target_block_counts.items() if index > 0)
    late_blocks_failed = sum(count for index, count in target_block_failures.items() if index > 0)

    copied_prefix_failures = failure_kinds["original_prefix_changed_suffix"]
    malformed_failures = failure_kinds["malformed"]
    interpretation = (
        f"This control tests changed rollback identifiers only. Of {len(counterfactual_failures)} failures, "
        f"{copied_prefix_failures} splice the original revision prefix with the changed suffix and "
        f"{malformed_failures} are malformed; {late_blocks_failed}/{late_blocks_total} later-block cases fail "
        f"versus {target_block_failures[0]}/{target_block_counts[0]} first-block cases."
    )
    if overall_pass:
        recommendation = (
            "Preserve this frozen accepted run and its artifacts. Any optimization or broader-quality claim "
            "requires a separately named experiment with its own predeclared evaluation."
        )
    elif not context_changed_pass:
        recommendation = (
            "Keep this frozen run marked failed. A new named intervention should target the observed changed-fact "
            f"failure mix ({copied_prefix_failures} prefix/suffix splices, {malformed_failures} malformed outputs, "
            f"{late_blocks_failed} later-block failures), use development-only selection, and evaluate once on a fresh sealed held-out set."
        )
    else:
        failed_names = [check["name"] for check in acceptance_checks if not check["passed"]]
        recommendation = (
            "Keep this frozen run marked failed. Address only the observed failed gates in a new named run "
            f"({', '.join(failed_names)}), select on development data, and use a fresh sealed held-out set."
        )

    return {
        "schema": "onetriangle.independent-verification.v1",
        "status": "accepted" if overall_pass else "failed_acceptance",
        "overall_acceptance_passed": overall_pass,
        "source_of_truth": "benchmark-rows.jsonl; benchmark.json summary was not used to score acceptance",
        "evidence_limits": [
            f"Zero-target-prefix transfer is directly audited on all {sum(row['arm'] == 'mapped' for row in quality)} mapped quality rows; control rows retain decode evidence but omit their transfer objects.",
            "Same-model reinjection and immutable fanout retain generation-token evidence, but their transfer/cache tensors are not serialized.",
            "Fanout setup time is reconstructed from the matching first-document, first-repetition latency rows; decode times are retained directly in each fanout row.",
        ],
        "input_hashes": {
            "dataset_path": str(dataset_path),
            "frozen_manifest_path": str(frozen_path),
            "checkpoint_path": str(mapper_path),
            "dataset_sha256": dataset_digest,
            "test_split_sha256": test_digest,
            "mapper_sha256": mapper_digest,
            "benchmark_rows_sha256": _sha256(rows_path),
            "benchmark_json_sha256": _sha256(benchmark_path),
        },
        "model_identities": {
            "source": {"model_id": SOURCE_IDENTITY[0], "revision": SOURCE_IDENTITY[1]},
            "target": {"model_id": TARGET_IDENTITY[0], "revision": TARGET_IDENTITY[1]},
        },
        "coverage": {"raw_rows": len(rows), "experiments": dict(counts)},
        "dataset_audit": dataset_audit,
        "integrity_checks": checks,
        "acceptance": {"passed": overall_pass, "checks": acceptance_checks},
        "quality": {"overall": quality_metrics, "categories": category_metrics},
        "controls": {
            "same_model_reinjection": {"passed": same_model_cases - len(same_model_errors), "total": same_model_cases},
            "immutable_fanout": {"passed": same_model_cases - len(immutable_errors), "total": same_model_cases},
            "wrong_source_counterfactual": {"passed": counterfactual_passed, "total": required_documents, "accuracy": counterfactual_rate, "threshold": 0.90, "passed_threshold": context_changed_pass},
            "no_context_answer": {"answered_gold": no_context_answered_gold, "total": required_documents, "rate": no_context_rate, "maximum": 0.10, "passed_threshold": no_context_pass},
        },
        "counterfactual_failure_analysis": {
            "failures": len(counterfactual_failures),
            "failure_kinds": dict(failure_kinds),
            "target_fact_block_position": {
                "all": {str(index): {"failures": target_block_failures[index], "total": total} for index, total in sorted(target_block_counts.items())},
                "first_block": {"failures": target_block_failures[0], "total": target_block_counts[0]},
                "later_blocks": {"failures": late_blocks_failed, "total": late_blocks_total},
            },
            "interpretation": interpretation,
            "examples": counterfactual_failures,
        },
        "latency": {"buckets": latency_metrics, "acceptance_checks": speed_quality_checks},
        "fanout": fanout_metrics,
        "recommendation": recommendation,
    }


def _resolve_input(root: Path, supplied: Path | None, default: Path) -> Path:
    path = root / default if supplied is None else supplied
    return path.expanduser().resolve()


def run(
    root: Path,
    *,
    dataset: Path | None = None,
    frozen_manifest: Path | None = None,
    checkpoint: Path | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    dataset_path = _resolve_input(root, dataset, Path("datasets-v3.json"))
    frozen_path = _resolve_input(root, frozen_manifest, Path("frozen-evaluation-v3.json"))
    mapper_path = _resolve_input(root, checkpoint, Path("training-v3/best.pt"))
    output_path = _resolve_input(root, output, Path("independent-verification.json"))
    result = _recompute(
        root,
        dataset_path=dataset_path,
        frozen_path=frozen_path,
        mapper_path=mapper_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = output_path
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--frozen-manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    result = run(
        args.results,
        dataset=args.dataset,
        frozen_manifest=args.frozen_manifest,
        checkpoint=args.checkpoint,
        output=args.output,
    )
    output = _resolve_input(
        args.results.resolve(), args.output, Path("independent-verification.json")
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "overall_acceptance_passed": result["overall_acceptance_passed"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    raise SystemExit(0 if result["overall_acceptance_passed"] else 1)


if __name__ == "__main__":
    main()
