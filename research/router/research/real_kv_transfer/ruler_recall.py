"""CPU-only public data workflow for pinned RULER NIAH recall rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

CASE_SCHEMA = "kv-transfer-ruler-recall-case/v1"
RESULT_SCHEMA = "kv-transfer-ruler-recall-result/v1"
EVAL_SCHEMA = "kv-transfer-ruler-recall-evaluation/v1"
EXPECTED_ATOM_COUNTS = {
    "niah_single_2": 1,
    "niah_multikey_1": 1,
    "niah_multivalue": 4,
    "niah_multiquery": 4,
}
ALLOWED_TASKS = set(EXPECTED_ATOM_COUNTS)
REQUIRED_VARIANTS = (
    "target_native",
    "direct",
    "mapped",
    "no_context",
    "shuffled_cache",
)
ANSWER_RE = re.compile(r"(?<!\d)\d{7}(?!\d)")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
SPLIT_MARKER = "\nWhat "
UPSTREAM_REVISION = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"


def read_jsonl(path: Path, *, include_source_lines: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected JSON object")
        if include_source_lines:
            row["_source_line"] = line_number
        rows.append(row)
    return rows


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )


def _atomic_write_text(path: Path, data: str) -> None:
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            temp = Path(handle.name)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _answers_from_outputs(outputs: Any) -> list[str]:
    if isinstance(outputs, str):
        texts = [outputs]
    elif isinstance(outputs, list) and all(isinstance(item, str) for item in outputs):
        texts = list(outputs)
    else:
        raise ValueError("outputs must be a string or list of strings")
    atoms = list(dict.fromkeys(atom for text in texts for atom in ANSWER_RE.findall(text)))
    if not atoms:
        raise ValueError("outputs must contain at least one 7-digit numeric answer atom")
    return atoms


def split_official_input(input_text: str, answer_prefix: str) -> tuple[str, str]:
    split_at = input_text.rfind(SPLIT_MARKER)
    if split_at < 0:
        raise ValueError("input must contain final '\\nWhat ' query marker")
    prefix = input_text[:split_at]
    probe = input_text[split_at:] + answer_prefix
    if prefix + probe != input_text + answer_prefix:
        raise ValueError("prefix + probe does not reconstruct input + answer_prefix")
    return prefix, probe


def import_ruler_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    task: str,
    context_length: int,
    source: str,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    if task not in ALLOWED_TASKS:
        raise ValueError(f"unsupported task {task!r}")
    if not _positive_int(context_length):
        raise ValueError("context_length must be a positive integer")
    if not isinstance(random_seed, int) or isinstance(random_seed, bool):
        raise ValueError("random_seed must be an integer")

    cases: list[dict[str, Any]] = []
    for sample_index, row in enumerate(rows):
        for field in ("input", "outputs", "answer_prefix", "length", "token_position_answer"):
            if field not in row:
                raise ValueError(f"row {sample_index}: missing {field}")
        input_text = row["input"]
        answer_prefix = row["answer_prefix"]
        if not isinstance(input_text, str) or not isinstance(answer_prefix, str):
            raise ValueError(f"row {sample_index}: input and answer_prefix must be strings")
        prefix, probe = split_official_input(input_text, answer_prefix)
        atoms = _answers_from_outputs(row["outputs"])
        if len(atoms) != EXPECTED_ATOM_COUNTS[task]:
            raise ValueError(
                f"row {sample_index}: {task} requires {EXPECTED_ATOM_COUNTS[task]} "
                f"distinct answer atoms, got {len(atoms)}"
            )
        offsets = []
        for atom in atoms:
            start = input_text.find(atom)
            if start < 0:
                raise ValueError(f"row {sample_index}: answer atom {atom} not found in input")
            offsets.append({"atom": atom, "start": start, "end": start + len(atom)})
        length = row["length"]
        token_position = row["token_position_answer"]
        if not _positive_int(length):
            raise ValueError(f"row {sample_index}: length must be a positive integer")
        if not isinstance(token_position, int) or isinstance(token_position, bool):
            raise ValueError(f"row {sample_index}: token_position_answer must be an integer")
        if token_position < 0 or token_position >= length:
            raise ValueError(f"row {sample_index}: token_position_answer is out of range")
        case_id = f"{task}-{context_length}-{sample_index:05d}"
        cases.append(
            {
                "schema_version": CASE_SCHEMA,
                "id": case_id,
                "task": task,
                "context_length": context_length,
                "prefix": prefix,
                "probe": probe,
                "input": input_text,
                "answer_prefix": answer_prefix,
                "expected_answer_atoms": atoms,
                "atom_character_offsets": offsets,
                "source_line": row.get("_source_line", sample_index + 1),
                "sample_index": sample_index,
                "token_position_answer": token_position,
                "provenance": {
                    "source": source,
                    "upstream_revision": UPSTREAM_REVISION,
                    "task": task,
                    "context_length": context_length,
                    "random_seed": random_seed,
                    "sample_index": sample_index,
                },
                "ruler_length": length,
            }
        )
    return cases


def validate_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if not cases:
        raise ValueError("case artifact must contain at least one row")
    seen: set[str] = set()
    for index, case in enumerate(cases, 1):
        cid = case.get("id")
        if case.get("schema_version") != CASE_SCHEMA or not isinstance(cid, str) or not cid:
            raise ValueError(f"case {index}: invalid schema_version or id")
        if cid in seen:
            raise ValueError(f"duplicate case id: {cid}")
        seen.add(cid)
        task = case.get("task")
        if task not in ALLOWED_TASKS:
            raise ValueError(f"{cid}: unsupported task")
        if not _positive_int(case.get("context_length")):
            raise ValueError(f"{cid}: context_length must be positive int")
        for field in ("prefix", "probe", "input", "answer_prefix"):
            if not isinstance(case.get(field), str):
                raise ValueError(f"{cid}: {field} must be string")
        if case["prefix"] + case["probe"] != case["input"] + case["answer_prefix"]:
            raise ValueError(f"{cid}: prefix + probe reconstruction failed")
        atoms = case.get("expected_answer_atoms")
        valid_atoms = (
            isinstance(atoms, list)
            and len(atoms) == EXPECTED_ATOM_COUNTS[str(task)]
            and len(atoms) == len(set(atoms))
            and all(isinstance(atom, str) and ANSWER_RE.fullmatch(atom) for atom in atoms)
        )
        if not valid_atoms:
            raise ValueError(f"{cid}: invalid expected_answer_atoms for task")
        assert isinstance(atoms, list)
        offsets = case.get("atom_character_offsets")
        if not isinstance(offsets, list) or len(offsets) != len(atoms):
            raise ValueError(f"{cid}: atom_character_offsets mismatch")
        for item, atom in zip(offsets, atoms, strict=True):
            if not isinstance(item, Mapping) or item.get("atom") != atom:
                raise ValueError(f"{cid}: invalid atom offset")
            start, end = item.get("start"), item.get("end")
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
                or case["input"][start:end] != atom
            ):
                raise ValueError(f"{cid}: offset does not identify atom")
        if not _positive_int(case.get("ruler_length")):
            raise ValueError(f"{cid}: ruler_length must be positive int")
        token_position = case.get("token_position_answer")
        if (
            not isinstance(token_position, int)
            or isinstance(token_position, bool)
            or token_position < 0
            or token_position >= int(case["ruler_length"])
        ):
            raise ValueError(f"{cid}: invalid token_position_answer")
        provenance = case.get("provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError(f"{cid}: missing provenance")
        required = {
            "upstream_revision": UPSTREAM_REVISION,
            "task": task,
            "context_length": case["context_length"],
            "sample_index": case.get("sample_index"),
        }
        if any(provenance.get(key) != value for key, value in required.items()):
            raise ValueError(f"{cid}: inconsistent provenance")
        if not isinstance(provenance.get("random_seed"), int) or isinstance(
            provenance.get("random_seed"), bool
        ):
            raise ValueError(f"{cid}: invalid provenance random_seed")


def validate_results(
    results: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]]
) -> None:
    case_by_id = {str(case["id"]): case for case in cases}
    seen: set[tuple[str, str]] = set()
    canonical: dict[str, tuple[str, str, tuple[float, ...]]] = {}
    for index, result in enumerate(results, 1):
        if result.get("schema_version") != RESULT_SCHEMA:
            raise ValueError(f"result {index}: unsupported schema_version")
        cid, variant = result.get("case_id"), result.get("variant")
        if cid not in case_by_id or not isinstance(variant, str) or not variant:
            raise ValueError(f"result {index}: invalid case_id or variant")
        key = (str(cid), variant)
        if key in seen:
            raise ValueError(f"duplicate result for {cid}/{variant}")
        seen.add(key)
        if not isinstance(result.get("response"), str):
            raise ValueError(f"result {index}: response must be string")
        if not isinstance(result.get("generation_truncated"), bool):
            raise ValueError(f"result {index}: generation_truncated must be boolean")
        for optional in ("kl32", "first_token_kl"):
            value = result.get(optional)
            if value is not None and (not _finite_number(value) or float(value) < 0):
                raise ValueError(f"result {index}: {optional} must be finite and nonnegative")
        for optional in ("first_token_top1_agreement", "continuation_token_agreement"):
            value = result.get(optional)
            if value is not None and (
                not _finite_number(value) or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"result {index}: {optional} must be in [0, 1]")
        prefix_hash = result.get("prefix_token_sha256")
        probe_hash = result.get("probe_token_sha256")
        if not isinstance(prefix_hash, str) or not SHA256_RE.fullmatch(prefix_hash):
            raise ValueError(f"result {index}: invalid prefix_token_sha256")
        if not isinstance(probe_hash, str) or not SHA256_RE.fullmatch(probe_hash):
            raise ValueError(f"result {index}: invalid probe_token_sha256")
        positions = result.get("needle_normalized_positions")
        expected_count = len(case_by_id[str(cid)]["expected_answer_atoms"])
        if (
            not isinstance(positions, list)
            or len(positions) != expected_count
            or any(not _finite_number(value) or not 0 <= float(value) <= 1 for value in positions)
        ):
            raise ValueError(
                f"result {index}: needle_normalized_positions must contain "
                f"{expected_count} values in [0, 1]"
            )
        signature = (prefix_hash, probe_hash, tuple(float(value) for value in positions))
        previous = canonical.setdefault(str(cid), signature)
        if signature != previous:
            raise ValueError(f"result {index}: token hash or needle position mismatch for {cid}")
    missing = sorted(
        f"{cid}/{variant}"
        for cid in case_by_id
        for variant in REQUIRED_VARIANTS
        if (cid, variant) not in seen
    )
    if missing:
        suffix = "..." if len(missing) > 5 else ""
        raise ValueError(f"missing required result rows: {missing[:5]}{suffix}")


def extract_answer_atoms(response: str) -> list[str]:
    return list(dict.fromkeys(ANSWER_RE.findall(response)))


def _score(expected: Sequence[str], response: str) -> dict[str, Any]:
    predicted = extract_answer_atoms(response)
    exp, pred = set(expected), set(predicted)
    true_positive = len(exp & pred)
    precision = true_positive / len(pred) if pred else 0.0
    recall = true_positive / len(exp) if exp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    containment = sum(atom.casefold() in response.casefold() for atom in expected) / len(expected)
    return {
        "predicted_answer_atoms": predicted,
        "exact_set_match": pred == exp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hallucinated_count": len(pred - exp),
        "missing_count": len(exp - pred),
        "official_ruler_containment_score": containment * 100.0,
    }


def _mean(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if _finite_number(row.get(field))]
    return sum(values) / len(values) if values else None


def _aggregate(
    rows: Sequence[Mapping[str, Any]], group_fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    output = []
    for key, items in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        aggregate = dict(zip(group_fields, key, strict=True))
        aggregate.update(
            {
                "count": len(items),
                "exact_set_match": sum(bool(row["exact_set_match"]) for row in items)
                / len(items),
                "precision": sum(float(row["precision"]) for row in items) / len(items),
                "recall": sum(float(row["recall"]) for row in items) / len(items),
                "f1": sum(float(row["f1"]) for row in items) / len(items),
                "official_ruler_containment_score": sum(
                    float(row["official_ruler_containment_score"]) for row in items
                )
                / len(items),
                "hallucinated_count": sum(int(row["hallucinated_count"]) for row in items),
                "hallucination_rate": sum(
                    int(row["hallucinated_count"]) > 0 for row in items
                )
                / len(items),
                "mean_hallucinated_count": sum(
                    int(row["hallucinated_count"]) for row in items
                )
                / len(items),
                "missing_count": sum(int(row["missing_count"]) for row in items),
                "generation_truncation_rate": sum(
                    bool(row["generation_truncated"]) for row in items
                )
                / len(items),
                "mean_kl32": _mean(items, "kl32"),
                "mean_first_token_kl": _mean(items, "first_token_kl"),
                "mean_first_token_top1_agreement": _mean(
                    items, "first_token_top1_agreement"
                ),
                "mean_continuation_token_agreement": _mean(
                    items, "continuation_token_agreement"
                ),
            }
        )
        output.append(aggregate)
    return output


def _rank(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        average = (cursor + end - 1) / 2 + 1
        for index in order[cursor:end]:
            ranks[index] = average
        cursor = end
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    left_mean, right_mean = sum(left) / len(left), sum(right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_ss = sum((x - left_mean) ** 2 for x in left)
    right_ss = sum((y - right_mean) ** 2 for y in right)
    if left_ss == 0 or right_ss == 0:
        return None
    return numerator / math.sqrt(left_ss * right_ss)


def _spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    return _pearson(_rank(left), _rank(right))


def _auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = _rank(scores)
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _average_precision(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    positives = sum(labels)
    if positives == 0:
        return None
    ordered = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, index in enumerate(ordered, 1):
        if labels[index]:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positives


def _bootstrap_delta(
    candidate: Sequence[float], native: Sequence[float], *, samples: int = 1000
) -> list[float] | None:
    if not candidate or len(candidate) != len(native):
        return None
    differences = [left - right for left, right in zip(candidate, native, strict=True)]
    rng = random.Random(42)
    draws = sorted(
        sum(rng.choice(differences) for _ in differences) / len(differences)
        for _ in range(samples)
    )
    return [draws[int(0.025 * (samples - 1))], draws[int(0.975 * (samples - 1))]]


def _position_bin(position: float) -> str:
    if position < 1 / 3:
        return "early"
    if position < 2 / 3:
        return "middle"
    return "late"


def _selection_position(case: Mapping[str, Any]) -> float:
    """Return an outcome-blind representative position for case balancing.

    Official RULER's ``token_position_answer`` is the final inserted needle for
    multi-value and multi-query tasks, so it is systematically late and cannot
    represent all hidden details. For those tasks, use the mean of the already
    frozen answer-atom character offsets. The final report still uses exact
    tokenized per-atom positions from the runner.
    """

    offsets = case.get("atom_character_offsets")
    if isinstance(offsets, list) and len(offsets) > 1:
        prefix_length = max(1, len(str(case.get("prefix", ""))))
        return sum(float(offset["start"]) / prefix_length for offset in offsets) / len(offsets)
    return int(case["token_position_answer"]) / int(case["ruler_length"])


def select_balanced_cases(
    cases: Sequence[Mapping[str, Any]], *, samples_per_cell: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Freeze outcome-blind position-balanced samples in stable upstream order."""

    validate_cases(cases)
    if not _positive_int(samples_per_cell):
        raise ValueError("samples_per_cell must be a positive integer")
    base, remainder = divmod(samples_per_cell, 3)
    quotas = {"early": base, "middle": base, "late": base}
    if remainder >= 1:
        quotas["early"] += 1
    if remainder >= 2:
        quotas["late"] += 1

    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[(str(case["task"]), int(case["context_length"]))].append(case)
    selected: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    for (task, context_length), pool in sorted(grouped.items()):
        by_bin: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for case in sorted(
            pool, key=lambda row: (int(row["sample_index"]), str(row["id"]))
        ):
            position = _selection_position(case)
            by_bin[_position_bin(position)].append(case)
        shortages = {
            name: quotas[name] - len(by_bin[name])
            for name in quotas
            if len(by_bin[name]) < quotas[name]
        }
        if shortages:
            raise ValueError(
                f"{task}/{context_length}: insufficient position-balanced pool: {shortages}"
            )
        cell_selected = [
            dict(case)
            for name in ("early", "middle", "late")
            for case in by_bin[name][: quotas[name]]
        ]
        cell_selected.sort(key=lambda row: int(row["sample_index"]))
        selected.extend(cell_selected)
        cells.append(
            {
                "task": task,
                "context_length": context_length,
                "pool_count": len(pool),
                "pool_position_counts": {
                    name: len(by_bin[name]) for name in ("early", "middle", "late")
                },
                "selected_position_counts": dict(quotas),
                "selected_case_ids": [str(case["id"]) for case in cell_selected],
            }
        )
    validate_cases(selected)
    return selected, {
        "schema_version": "kv-transfer-ruler-balanced-selection/v1",
        "outcome_blind": True,
        "position_source": (
            "official token_position_answer / ruler_length for single-atom tasks; "
            "mean frozen answer-atom character offset / prefix length for multi-atom tasks"
        ),
        "position_bin_rule": "early < 1/3; middle < 2/3; otherwise late",
        "stable_order": "sample_index then case id",
        "samples_per_cell": samples_per_cell,
        "position_quotas_per_cell": quotas,
        "cell_count": len(cells),
        "selected_case_count": len(selected),
        "cells": cells,
    }


def evaluate(
    cases: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    validate_cases(cases)
    validate_results(results, cases)
    case_by_id = {str(case["id"]): case for case in cases}
    scored: list[dict[str, Any]] = []
    for result in results:
        case = case_by_id[str(result["case_id"])]
        metrics = _score(case["expected_answer_atoms"], str(result["response"]))
        scored.append(
            {
                "case_id": case["id"],
                "task": case["task"],
                "context_length": case["context_length"],
                "variant": result["variant"],
                "position_bins": sorted(
                    {_position_bin(float(value)) for value in result["needle_normalized_positions"]}
                ),
                **metrics,
                "generation_truncated": result["generation_truncated"],
                "kl32": result.get("kl32"),
                "first_token_kl": result.get("first_token_kl"),
                "first_token_top1_agreement": result.get("first_token_top1_agreement"),
                "continuation_token_agreement": result.get("continuation_token_agreement"),
            }
        )

    expanded_positions = [
        {**row, "position_bin": position_bin}
        for row in scored
        for position_bin in row["position_bins"]
    ]
    by_variant = {row["variant"]: row for row in _aggregate(scored, ("variant",))}
    native_f1 = float(by_variant["target_native"]["f1"])
    floor_f1 = float(by_variant["no_context"]["f1"])
    retention_interpretable = native_f1 >= 0.80 and floor_f1 <= 0.10
    native_by_case = {
        str(row["case_id"]): row for row in scored if row["variant"] == "target_native"
    }
    native_relative = []
    fidelity_link = []
    for variant, aggregate in sorted(by_variant.items()):
        f1 = float(aggregate["f1"])
        denominator = native_f1 - floor_f1
        candidate_rows = [row for row in scored if row["variant"] == variant]
        candidate_rows.sort(key=lambda row: str(row["case_id"]))
        native_values = [float(native_by_case[str(row["case_id"])]["f1"]) for row in candidate_rows]
        candidate_values = [float(row["f1"]) for row in candidate_rows]
        native_relative.append(
            {
                "variant": variant,
                "native_ratio": f1 / native_f1 if native_f1 else None,
                "native_delta": f1 - native_f1,
                "paired_f1_delta_bootstrap_95ci": _bootstrap_delta(
                    candidate_values, native_values
                ),
                "floor_normalized_retention": (
                    (f1 - floor_f1) / denominator
                    if retention_interpretable and abs(denominator) > 1e-12
                    else None
                ),
            }
        )
        if variant == "target_native":
            continue
        linked = [
            row
            for row in candidate_rows
            if _finite_number(row.get("kl32"))
            and bool(native_by_case[str(row["case_id"])]["exact_set_match"])
        ]
        kl_values = [float(row["kl32"]) for row in linked]
        f1_values = [float(row["f1"]) for row in linked]
        failures = [not bool(row["exact_set_match"]) for row in linked]
        fidelity_link.append(
            {
                "variant": variant,
                "target_native_correct_count": len(linked),
                "spearman_kl32_vs_f1": _spearman(kl_values, f1_values),
                "kl32_failure_auroc": _auroc(kl_values, failures),
                "kl32_failure_auprc": _average_precision(kl_values, failures),
            }
        )

    truncation_rate = sum(bool(row["generation_truncated"]) for row in scored) / len(
        scored
    )
    return {
        "schema_version": EVAL_SCHEMA,
        "per_example": scored,
        "aggregates": {
            "variant": list(by_variant.values()),
            "variant_task": _aggregate(scored, ("variant", "task")),
            "variant_context": _aggregate(scored, ("variant", "context_length")),
            "variant_task_context": _aggregate(
                scored, ("variant", "task", "context_length")
            ),
            "variant_position": _aggregate(
                expanded_positions, ("variant", "position_bin")
            ),
            "variant_task_position": _aggregate(
                expanded_positions, ("variant", "task", "position_bin")
            ),
        },
        "validity": {
            "missing_required_rows": [],
            "token_hash_mismatches": 0,
            "generation_truncation_rate": truncation_rate,
            "generation_truncation_rate_max": 0.01,
            "generation_truncation_gate_passed": truncation_rate <= 0.01,
            "retention_interpretable": retention_interpretable,
        },
        "native_relative": native_relative,
        "fidelity_link": fidelity_link,
    }


def _cmd_import(args: argparse.Namespace) -> int:
    cases = import_ruler_rows(
        read_jsonl(args.input, include_source_lines=True),
        task=args.task,
        context_length=args.context_length,
        source=str(args.input),
        random_seed=args.random_seed,
    )
    validate_cases(cases)
    atomic_write_jsonl(args.output, cases)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    cases = read_jsonl(args.cases)
    validate_cases(cases)
    if args.results is not None:
        validate_results(read_jsonl(args.results), cases)
    return 0


def _cmd_select_balanced(args: argparse.Namespace) -> int:
    cases = [row for path in args.cases for row in read_jsonl(path)]
    selected, manifest = select_balanced_cases(
        cases, samples_per_cell=args.samples_per_cell
    )
    atomic_write_jsonl(args.output, selected)
    manifest["cases_path"] = str(args.output)
    manifest["cases_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    atomic_write_json(args.manifest, manifest)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    payload = evaluate(read_jsonl(args.cases), read_jsonl(args.results))
    atomic_write_json(args.output, payload)
    if args.per_example_output is not None:
        atomic_write_jsonl(args.per_example_output, payload["per_example"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    importer = subcommands.add_parser("import-ruler")
    importer.add_argument("--input", type=Path, required=True)
    importer.add_argument("--output", type=Path, required=True)
    importer.add_argument("--task", choices=sorted(ALLOWED_TASKS), required=True)
    importer.add_argument("--context-length", type=int, required=True)
    importer.add_argument("--random-seed", type=int, default=42)
    importer.set_defaults(func=_cmd_import)
    selector = subcommands.add_parser("select-balanced")
    selector.add_argument("--cases", type=Path, nargs="+", required=True)
    selector.add_argument("--output", type=Path, required=True)
    selector.add_argument("--manifest", type=Path, required=True)
    selector.add_argument("--samples-per-cell", type=int, default=20)
    selector.set_defaults(func=_cmd_select_balanced)
    validator = subcommands.add_parser("validate")
    validator.add_argument("--cases", type=Path, required=True)
    validator.add_argument("--results", type=Path)
    validator.set_defaults(func=_cmd_validate)
    evaluator = subcommands.add_parser("evaluate")
    evaluator.add_argument("--cases", type=Path, required=True)
    evaluator.add_argument("--results", type=Path, required=True)
    evaluator.add_argument("--output", type=Path, required=True)
    evaluator.add_argument("--per-example-output", type=Path)
    evaluator.set_defaults(func=_cmd_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
