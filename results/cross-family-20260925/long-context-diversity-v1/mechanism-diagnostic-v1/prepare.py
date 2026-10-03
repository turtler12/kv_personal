#!/usr/bin/env python3
"""CPU-only preparation helpers for the mechanism diagnostic."""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch

BUCKETS = (90, 256, 512, 1024)
PLACEMENTS = ("before", "after", "between")
COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
EXPECTED_IDS_SHA256 = "b319475aba0c9d6bf2423c6c73d41fda0b244f724f1b5f03867cccb4025ead6f"
TRAIN_CASES_SHA256 = "cd6149c1ae5e7a49d255a60edb81f431de88b1523686ccf3ab6f819304c9fe7c"
DATA_MANIFEST_SHA256 = "6d7613c896e72b45fdf982dadcdece9839b67953969baf8281fb9be7c44c624e"
CAPTURE_MANIFEST_SHA256 = "057480920e2a0c5d83172c5974b9920be5165167e569c15366c7aa50acf9689c"
ORDERED_TRAIN_IDS_SHA256 = "e6e199a5f2d7eaccbe074c316b3ad00beed8b3c948ab5465bb306ded1524c157"
CAPTURE_IDENTITY = {
    "alignment": "overlap",
    "checkpoint_sha256": "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad",
    "ordered_case_ids_sha256": ORDERED_TRAIN_IDS_SHA256,
    "source": ("/private/tmp/cross-family-kv-models/"
               "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/"
               "snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6"),
    "source_attention": "sdpa",
    "target": ("/Users/medha/.cache/huggingface/hub/"
               "models--Qwen--Qwen3-4B-Instruct-2507/"
               "snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"),
    "train_cases_sha256": TRAIN_CASES_SHA256,
}


@dataclass(frozen=True)
class VerifiedInputs:
    cases: list[dict[str, Any]]
    data_manifest: dict[str, Any]
    capture_manifest: dict[str, Any]
    bindings: dict[str, dict[str, Any]]


def compact_ids_sha256(ids: Sequence[str]) -> str:
    payload = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _read_bound_json(path: Path, expected_sha256: str) -> tuple[Any, dict[str, Any]]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"raw input binding changed before parse: {path}")
    return json.loads(raw), {"path": str(path.resolve()), "bytes": len(raw), "sha256": digest}


def load_verified_inputs(
    train_cases_path: Path, data_manifest_path: Path, capture_manifest_path: Path,
) -> VerifiedInputs:
    cases, cases_binding = _read_bound_json(train_cases_path, TRAIN_CASES_SHA256)
    data, data_binding = _read_bound_json(data_manifest_path, DATA_MANIFEST_SHA256)
    captures, capture_binding = _read_bound_json(capture_manifest_path, CAPTURE_MANIFEST_SHA256)
    if not isinstance(cases, list) or not isinstance(data, dict) or not isinstance(captures, dict):
        raise ValueError("verified input JSON types changed")
    if (data.get("schema") != "cross-family-long-context-diversity-curriculum/v1"
            or data.get("cases", {}).get("train-cases.json") != TRAIN_CASES_SHA256):
        raise ValueError("data manifest no longer binds the frozen training cases")
    validate_capture_manifest(cases, captures)
    return VerifiedInputs(cases, data, captures, {
        "train_cases": cases_binding,
        "data_manifest": data_binding,
        "capture_manifest": capture_binding,
    })


def verify_inputs(inputs: VerifiedInputs) -> None:
    expected = {
        "train_cases": TRAIN_CASES_SHA256,
        "data_manifest": DATA_MANIFEST_SHA256,
        "capture_manifest": CAPTURE_MANIFEST_SHA256,
    }
    if set(inputs.bindings) != set(expected):
        raise ValueError("verified input binding set changed")
    parsed_values = {
        "train_cases": inputs.cases,
        "data_manifest": inputs.data_manifest,
        "capture_manifest": inputs.capture_manifest,
    }
    for name, digest in expected.items():
        binding = inputs.bindings[name]
        path = Path(binding["path"])
        raw = path.read_bytes()
        if (binding != {"path": str(path.resolve()), "bytes": len(raw), "sha256": digest}
                or hashlib.sha256(raw).hexdigest() != digest
                or json.loads(raw) != parsed_values[name]):
            raise ValueError(f"verified input changed after parse: {name}")


def _rank_case(case: dict[str, Any]) -> tuple[str, str]:
    case_id = str(case["id"])
    rank = hashlib.sha256(("diagnostic-v1:" + case_id).encode()).hexdigest()
    return rank, case_id


def _rank_pair(pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[str, str, str]:
    first, second = pair
    rank = hashlib.sha256(
        ("diagnostic-v1-pair:" + first["id"] + "|" + second["id"]).encode()
    ).hexdigest()
    return rank, first["id"], second["id"]


def select_balanced_cases(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    cells = [(bucket, placement) for bucket in BUCKETS for placement in PLACEMENTS]
    pairs: dict[tuple[int, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for cell in cells:
        candidates = sorted(
            (case for case in cases if (case.get("bucket"), case.get("placement")) == cell),
            key=_rank_case,
        )
        cell_pairs = [pair for pair in itertools.combinations(candidates, 2)
                      if pair[0]["base_id"] != pair[1]["base_id"]]
        pairs[cell] = sorted(cell_pairs, key=_rank_pair)

    def search(index: int, chosen: list[dict[str, Any]], bases: set[str],
               queries: Counter[int], colors: Counter[str]) -> list[dict[str, Any]] | None:
        if index == len(cells):
            if (queries == Counter({value: 3 for value in range(8)})
                    and colors == Counter({value: 3 for value in COLORS})):
                return list(chosen)
            return None
        for first, second in pairs[cells[index]]:
            additions = (first, second)
            new_bases = {str(case["base_id"]) for case in additions}
            if bases & new_bases or len(new_bases) != 2:
                continue
            query_add = Counter(int(case["query_record_index"]) for case in additions)
            color_add = Counter(str(case["answer"]) for case in additions)
            if any(queries[key] + value > 3 for key, value in query_add.items()):
                continue
            if any(colors[key] + value > 3 for key, value in color_add.items()):
                continue
            result = search(index + 1, chosen + list(additions), bases | new_bases,
                            queries + query_add, colors + color_add)
            if result is not None:
                return result
        return None

    selected = search(0, [], set(), Counter(), Counter())
    if selected is None:
        raise ValueError("no balanced diagnostic sample exists")
    ids = [str(case["id"]) for case in selected]
    if compact_ids_sha256(ids) != EXPECTED_IDS_SHA256:
        raise ValueError("balanced diagnostic case IDs differ from the frozen selection")
    return selected


def validate_capture_manifest(cases: Sequence[dict[str, Any]], manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != "cross-family-compressed-captures/v1":
        raise ValueError("capture manifest schema changed")
    if manifest.get("identity") != CAPTURE_IDENTITY:
        raise ValueError("capture model, alignment, attention, cases, or original checkpoint changed")
    if compact_ids_sha256([str(case["id"]) for case in cases]) != ORDERED_TRAIN_IDS_SHA256:
        raise ValueError("ordered training case identity changed")
    captures = manifest.get("captures")
    if not isinstance(captures, list) or len(captures) != len(cases):
        raise ValueError("capture manifest coverage changed")
    for index, (case, capture) in enumerate(zip(cases, captures, strict=True)):
        target_tokens = int(case["target_prefix_tokens"])
        if (
            capture.get("index") != index
            or capture.get("case_id") != case.get("id")
            or capture.get("source_tokens") != case.get("source_prefix_tokens")
            or capture.get("target_tokens") != target_tokens
            or capture.get("source") != {
                "shape": [22, target_tokens, 512], "dtype": "torch.bfloat16",
            }
            or capture.get("target") != {
                "shape": [36, target_tokens, 2048], "dtype": "torch.bfloat16",
            }
        ):
            raise ValueError(f"capture manifest order or geometry changed at index {index}")


def _ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def _runs(rows: Sequence[int]) -> list[list[int]]:
    if not rows:
        return []
    result: list[list[int]] = []
    start = previous = rows[0]
    for row in rows[1:]:
        if row != previous + 1:
            result.append([start, previous + 1])
            start = row
        previous = row
    result.append([start, previous + 1])
    return result


def _validated_special_ids(values: Sequence[object]) -> frozenset[int]:
    if not values or any(type(value) is not int for value in values):
        raise ValueError("tokenizer all_special_ids must be a nonempty exact-integer sequence")
    return frozenset(cast(int, value) for value in values)


def derive_token_rows(
    case: dict[str, Any], input_ids: Sequence[int], offsets: Sequence[Sequence[object]],
    *, special_token_ids: Sequence[object],
) -> dict[str, Any]:
    special_ids = _validated_special_ids(special_token_ids)
    if (len(input_ids) != case["target_prefix_tokens"] or len(offsets) != len(input_ids)
            or _ids_sha256(input_ids) != case["target_prefix_ids_sha256"]):
        raise ValueError("target token identity or geometry changed")
    facts = case["facts"]
    query_index = int(case["query_record_index"])
    queried = facts[query_index]
    if case["answer"] != queried["color"]:
        raise ValueError("query answer differs from queried fact")
    prefix = str(case["prefix"])
    intervals: list[tuple[int, int]] = []
    for fact in facts:
        line = f"The {fact['name']} box is {fact['color']}."
        if prefix.count(line) != 1:
            raise ValueError("fact line is not unique in target prefix")
        start = prefix.index(line)
        intervals.append((start, start + len(line)))
    fact_start, fact_end = intervals[query_index]
    normalized: list[tuple[int, int]] = []
    for pair in offsets:
        if (len(pair) != 2 or type(pair[0]) is not int or type(pair[1]) is not int):
            raise ValueError("token offsets must be pairs of exact integers")
        start, end = cast(int, pair[0]), cast(int, pair[1])
        if start < 0 or end < start or end > len(prefix):
            raise ValueError("token offset is outside the target prefix")
        normalized.append((start, end))
    query_rows = [index for index, (start, end) in enumerate(normalized)
                  if (end > start and input_ids[index] not in special_ids
                      and start < fact_end and end > fact_start)]
    if not query_rows:
        raise ValueError("queried fact has no target token rows")
    eligible: list[tuple[int, int]] = []
    fact_center_twice = fact_start + fact_end
    for index, (start, end) in enumerate(normalized):
        if end <= start or input_ids[index] in special_ids:
            continue
        if any(start < stop and end > begin for begin, stop in intervals):
            continue
        eligible.append((abs((start + end) - fact_center_twice), index))
    eligible.sort()
    if len(eligible) < len(query_rows):
        raise ValueError("insufficient fact-disjoint nonfact control token rows")
    ranked = eligible[:len(query_rows)]
    control_rows = sorted(index for _, index in ranked)
    if set(query_rows) & set(control_rows):
        raise AssertionError("nonfact control and queried rows overlap")
    return {
        "fact_char_span": [fact_start, fact_end],
        "queried_fact": {"index": query_index, **queried},
        "queried_rows": query_rows,
        "queried_runs": _runs(query_rows),
        "control_kind": "matched-nonfact-token-rows",
        "control_can_include_headers_and_instructions": True,
        "nonfact_control_rows": control_rows,
        "nonfact_control_rank_order": [index for _, index in ranked],
        "nonfact_control_twice_center_distances": [distance for distance, _ in ranked],
        "nonfact_control_runs": _runs(control_rows),
        "row_count": len(query_rows),
        "queried_contiguous": len(_runs(query_rows)) == 1,
        "nonfact_control_contiguous": len(_runs(control_rows)) == 1,
    }


def prepare_metadata(
    inputs: VerifiedInputs,
    tokenize: Callable[[str], dict[str, Any]], *, special_token_ids: Sequence[object],
) -> dict[str, Any]:
    verify_inputs(inputs)
    cases, manifest = inputs.cases, inputs.capture_manifest
    special_ids = _validated_special_ids(special_token_ids)
    validate_capture_manifest(cases, manifest)
    selected = select_balanced_cases(cases)
    capture_index = {row["case_id"]: row for row in manifest["captures"]}
    rows = []
    for case in selected:
        encoded = tokenize(case["prefix"])
        mapping = derive_token_rows(
            case, encoded["input_ids"], encoded["offset_mapping"],
            special_token_ids=sorted(special_ids),
        )
        capture = capture_index[case["id"]]
        rows.append({
            "id": case["id"], "base_id": case["base_id"], "bucket": case["bucket"],
            "placement": case["placement"], "query_record_index": case["query_record_index"],
            "answer": case["answer"], "target_prefix_tokens": case["target_prefix_tokens"],
            "base_facts_sha256": case["base_facts_sha256"],
            "wrong_facts_sha256": case["wrong_facts_sha256"],
            "filler_count": case["filler_count"],
            "placement_effective": int(case["filler_count"]) > 0,
            "capture_index": capture["index"], "capture_path": capture["path"], **mapping,
        })
    return {
        "schema": "cross-family-mechanism-diagnostic-preparation/v1",
        "case_ids_sha256": compact_ids_sha256([row["id"] for row in rows]),
        "cases": rows,
        "training_performed": False,
        "outcome_filtering_performed": False,
        "preferred_donor": "live-native-post-RoPE-target-cache",
        "excluded_target_special_token_ids": sorted(special_ids),
        "input_bindings": inputs.bindings,
    }


def transplant_kv(
    predicted: Sequence[tuple[torch.Tensor, torch.Tensor]],
    donor: Sequence[tuple[torch.Tensor, torch.Tensor]], rows: Sequence[object],
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if len(predicted) != len(donor) or not predicted:
        raise ValueError("cache layer count changed")
    if any(type(row) is not int for row in rows):
        raise ValueError("cache row indices must be exact integers")
    unique_rows = sorted({cast(int, row) for row in rows})
    if len(unique_rows) != len(rows):
        raise ValueError("cache row indices must be unique")
    output: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer, ((predicted_k, predicted_v), (donor_k, donor_v)) in enumerate(
        zip(predicted, donor, strict=True)
    ):
        if (predicted_k.shape != donor_k.shape or predicted_v.shape != donor_v.shape
                or predicted_k.shape != predicted_v.shape or predicted_k.ndim != 4):
            raise ValueError(f"cache geometry changed at layer {layer}")
        if (len({predicted_k.dtype, predicted_v.dtype, donor_k.dtype, donor_v.dtype}) != 1
                or len({predicted_k.device, predicted_v.device,
                        donor_k.device, donor_v.device}) != 1):
            raise ValueError(f"cache dtype or device changed at layer {layer}")
        length = predicted_k.shape[-2]
        if any(row < 0 or row >= length for row in unique_rows):
            raise IndexError("cache row index out of range")
        key = predicted_k.clone()
        value = predicted_v.clone()
        if unique_rows:
            key[..., unique_rows, :] = donor_k[..., unique_rows, :]
            value[..., unique_rows, :] = donor_v[..., unique_rows, :]
        output.append((key, value))
    return tuple(output)


__all__ = [
    "EXPECTED_IDS_SHA256", "VerifiedInputs", "compact_ids_sha256", "derive_token_rows",
    "load_verified_inputs", "prepare_metadata", "select_balanced_cases", "transplant_kv",
    "validate_capture_manifest", "verify_inputs",
]
