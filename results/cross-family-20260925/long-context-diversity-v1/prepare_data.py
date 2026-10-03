#!/usr/bin/env python3
"""Prepare a fact-disjoint, diversity-expanded long-context curriculum."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast


HERE = Path(__file__).resolve().parent
CROSS_FAMILY = HERE.parent
CURRICULUM = CROSS_FAMILY / "long-context-curriculum-v1"
FROZEN_PREPARE = CURRICULUM / "prepare.py"
FROZEN_HELDOUT_PREPARE = CURRICULUM / "heldout-v1/prepare_heldout.py"
FROZEN_CURRICULUM_DATA = CURRICULUM / "training-v1/curriculum_data.py"
FROZEN_ENUMERATOR = CROSS_FAMILY / "mps-train-v8-lower-lr/execution-training.py"

TRAIN_SEED = 20261005
DEV_SEED = 20261006
TRAIN_BASES = 64
DEV_BASES = 32
TARGET_LENGTHS = (90, 256, 512, 1024)
PLACEMENTS = ("before", "after", "between")
COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
TRAIN_CASES = TRAIN_BASES * len(TARGET_LENGTHS)
DEV_DOCUMENTS = DEV_BASES * len(TARGET_LENGTHS)
DEV_QUESTIONS = DEV_DOCUMENTS * 8

# Frozen capture geometry: both tensors use the recipient-prefix token dimension.
SOURCE_LAYERS = 22
SOURCE_WIDTH = 512
TARGET_LAYERS = 36
TARGET_WIDTH = 2048
DTYPE_BYTES = 2
CAPTURE_BYTES_PER_TARGET_TOKEN = (
    SOURCE_LAYERS * SOURCE_WIDTH + TARGET_LAYERS * TARGET_WIDTH
) * DTYPE_BYTES

TOKEN_HASH_TEXT_FIELDS = {
    "source_prefix_ids_sha256": ("source", "prefix"),
    "source_wrong_prefix_ids_sha256": ("source", "wrong_prefix"),
    "target_prefix_ids_sha256": ("target", "prefix"),
    "target_wrong_prefix_ids_sha256": ("target", "wrong_prefix"),
    "target_suffix_ids_sha256": ("target", "suffix"),
    "target_empty_ids_sha256": ("target", "empty"),
}


def _load_module(path: Path, name: str) -> ModuleType:
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PREPARE = _load_module(FROZEN_PREPARE, "_diversity_frozen_prepare")
HELDOUT_PREPARE = _load_module(
    FROZEN_HELDOUT_PREPARE, "_diversity_frozen_heldout_prepare"
)
CURRICULUM_DATA = _load_module(
    FROZEN_CURRICULUM_DATA, "_diversity_frozen_curriculum_data"
)


def file_binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"bound input is not a file: {path}")
    return {
        "path": str(resolved),
        "sha256": PREPARE.file_sha(resolved),
        "bytes": resolved.stat().st_size,
    }


def load_enumerator(path: Path = FROZEN_ENUMERATOR) -> Callable[[Mapping[str, Any]], list[dict[str, Any]]]:
    module = _load_module(path, "_diversity_frozen_enumerator")
    function = getattr(module, "enumerate_training_questions", None)
    if not callable(function):
        raise ValueError("frozen training module lacks enumerate_training_questions")
    return cast(Callable[[Mapping[str, Any]], list[dict[str, Any]]], function)


def token_ids_sha256(ids: Sequence[int]) -> str:
    payload = json.dumps(list(ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _encode(tokenizer: Any, text: str) -> list[int]:
    if not callable(getattr(tokenizer, "encode", None)):
        raise ValueError("tokenizer requires an encode method")
    return list(tokenizer.encode(text, add_special_tokens=False))


def capture_tensor_payload_bytes(case: Mapping[str, Any]) -> int:
    tokens = case.get("target_prefix_tokens")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError("target_prefix_tokens must be a positive integer")
    return tokens * CAPTURE_BYTES_PER_TARGET_TOKEN


def add_token_metadata(
    case: dict[str, Any], source_tokenizer: Any, target_tokenizer: Any
) -> dict[str, Any]:
    source_prefix = _encode(source_tokenizer, case["prefix"])
    source_wrong = _encode(source_tokenizer, case["wrong_prefix"])
    target_prefix = _encode(target_tokenizer, case["prefix"])
    target_wrong = _encode(target_tokenizer, case["wrong_prefix"])
    target_suffix = _encode(target_tokenizer, case["suffix"])
    target_empty = _encode(target_tokenizer, case["empty"])
    target_full = _encode(target_tokenizer, case["prefix"] + case["suffix"])
    target_wrong_full = _encode(
        target_tokenizer, case["wrong_prefix"] + case["suffix"]
    )
    if target_prefix + target_suffix != target_full:
        raise ValueError("target tokenization crosses original prefix/suffix boundary")
    if target_wrong + target_suffix != target_wrong_full:
        raise ValueError("target tokenization crosses counterfactual prefix/suffix boundary")
    if len(source_prefix) != len(source_wrong) or len(target_prefix) != len(target_wrong):
        raise ValueError("counterfactual changes cache geometry")
    if len(source_prefix) > 2048:
        raise ValueError("source prefix exceeds TinyLlama context limit")
    ids = {
        "source_prefix_ids_sha256": source_prefix,
        "source_wrong_prefix_ids_sha256": source_wrong,
        "target_prefix_ids_sha256": target_prefix,
        "target_wrong_prefix_ids_sha256": target_wrong,
        "target_suffix_ids_sha256": target_suffix,
        "target_full_ids_sha256": target_full,
        "target_wrong_full_ids_sha256": target_wrong_full,
        "target_empty_ids_sha256": target_empty,
    }
    case.update(
        source_prefix_tokens=len(source_prefix),
        target_prefix_tokens=len(target_prefix),
        target_suffix_tokens=len(target_suffix),
        target_empty_tokens=len(target_empty),
        **{key: token_ids_sha256(value) for key, value in ids.items()},
    )
    return case


def _balanced_color_rows(seed: int, count: int, split: str) -> tuple[tuple[str, ...], ...]:
    """Balance all factual colors while retaining random within-document multiplicity."""
    queried = [
        COLORS[(index // 8) % 8]
        if split == "train"
        else COLORS[(index // 8 + index % 8) % 8]
        for index in range(count)
    ]
    remaining = Counter({color: count for color in COLORS})
    remaining.subtract(queried)
    if any(value < 0 for value in remaining.values()):
        raise AssertionError("queried color schedule exceeds balanced factual inventory")
    pool = [color for color in COLORS for _ in range(remaining[color])]
    rng = random.Random(seed ^ 0xC010A)
    for _ in range(1000):
        rng.shuffle(pool)
        cursor = 0
        rows: list[tuple[str, ...]] = []
        valid = True
        for index in range(count):
            query = index % 8
            row = [""] * 8
            row[query] = queried[index]
            for position in range(8):
                if position != query:
                    row[position] = pool[cursor]
                    cursor += 1
            if len(set(row)) == 1:
                valid = False
                break
            rows.append(tuple(row))
        if valid:
            flattened = Counter(color for row in rows for color in row)
            if flattened != Counter({color: count for color in COLORS}):
                raise AssertionError("balanced color construction drifted")
            return tuple(rows)
    raise ValueError(f"could not construct balanced {split} color rows")


def make_base(
    rng: random.Random, index: int, split: str, seed: int,
    color_rows: Sequence[Sequence[str]],
) -> dict[str, Any]:
    query_index = index % 8
    names = rng.sample(PREPARE.NAMES, 8)
    colors = list(color_rows[index])
    facts = list(zip(names, colors, strict=True))
    return {
        "base_id": f"{split}-{seed}-{index:03d}",
        "query_index": query_index,
        "facts": facts,
        "facts_sha256": PREPARE.factual_identity(facts),
    }


def _facts(case: Mapping[str, Any], field: str) -> list[tuple[str, str]]:
    raw = case.get(field)
    if not isinstance(raw, list) or len(raw) != 8:
        raise ValueError(f"case requires exactly eight {field}")
    facts: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"name", "color"}:
            raise ValueError(f"{field} entries must contain exactly name and color")
        name, color = item["name"], item["color"]
        if not isinstance(name, str) or not isinstance(color, str):
            raise ValueError(f"{field} values must be strings")
        facts.append((name, color))
    return facts


def _identity_set(cases: Iterable[Mapping[str, Any]]) -> set[str]:
    identities: set[str] = set()
    for case in cases:
        identities.add(PREPARE.factual_identity(_facts(case, "facts")))
        identities.add(PREPARE.factual_identity(_facts(case, "wrong_facts")))
    return identities


def _claim_identities(
    identities: Iterable[str], *, base_id: str, excluded: set[str],
    claimed: dict[str, str],
) -> bool:
    values = set(identities)
    if values & excluded:
        return False
    if any(value in claimed and claimed[value] != base_id for value in values):
        return False
    for value in values:
        claimed[value] = base_id
    return True


def _render_base(
    base: dict[str, Any], split: str, helper: ModuleType,
    source_tokenizer: Any, target_tokenizer: Any,
) -> list[dict[str, Any]]:
    rendered = PREPARE.render_base(
        base, split, helper, source_tokenizer, target_tokenizer
    )
    for case in rendered:
        add_token_metadata(case, source_tokenizer, target_tokenizer)
        case["wrong_facts_sha256"] = PREPARE.factual_identity(
            _facts(case, "wrong_facts")
        )
        case["capture_tensor_payload_bytes"] = capture_tensor_payload_bytes(case)
    return rendered


def build_split(
    *, split: str, seed: int, base_count: int, excluded: set[str],
    claimed: dict[str, str], helper: ModuleType, source_tokenizer: Any,
    target_tokenizer: Any,
    enumerate_questions: Callable[[Mapping[str, Any]], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    color_rows = _balanced_color_rows(seed, base_count, split)
    documents: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    accepted = 0
    attempts = 0
    while accepted < base_count:
        attempts += 1
        if attempts > base_count * 1000:
            raise ValueError(f"could not generate {base_count} fact-disjoint {split} bases")
        base = make_base(rng, accepted, split, seed, color_rows)
        try:
            rendered = _render_base(
                base, split, helper, source_tokenizer, target_tokenizer
            )
            expanded = (
                CURRICULUM_DATA.expand_dev_questions(
                    rendered,
                    enumerate_questions,
                    source_tokenizer=source_tokenizer,
                    target_tokenizer=target_tokenizer,
                )
                if split == "dev"
                else []
            )
            for case in expanded:
                add_token_metadata(case, source_tokenizer, target_tokenizer)
                case["wrong_facts_sha256"] = PREPARE.factual_identity(
                    _facts(case, "wrong_facts")
                )
                case.pop("capture_tensor_payload_bytes", None)
        except ValueError as error:
            if "counterfactual" in str(error):
                continue
            raise
        candidate_identities = _identity_set(expanded if expanded else rendered)
        if not _claim_identities(
            candidate_identities, base_id=base["base_id"], excluded=excluded,
            claimed=claimed,
        ):
            continue
        documents.extend(rendered)
        questions.extend(expanded)
        accepted += 1
    return documents, questions


def prepare_dataset(
    source_tokenizer: Any, target_tokenizer: Any, *, helper: ModuleType,
    enumerate_questions: Callable[[Mapping[str, Any]], list[dict[str, Any]]],
    excluded: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    blocked = set(excluded or ())
    claimed: dict[str, str] = {}
    train, unused = build_split(
        split="train", seed=TRAIN_SEED, base_count=TRAIN_BASES,
        excluded=blocked, claimed=claimed, helper=helper,
        source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer,
        enumerate_questions=enumerate_questions,
    )
    if unused:
        raise AssertionError("training split unexpectedly expanded evaluation questions")
    dev_documents, dev_questions = build_split(
        split="dev", seed=DEV_SEED, base_count=DEV_BASES,
        excluded=blocked, claimed=claimed, helper=helper,
        source_tokenizer=source_tokenizer, target_tokenizer=target_tokenizer,
        enumerate_questions=enumerate_questions,
    )
    return train, dev_documents, dev_questions


def exclusion_paths(explicit: Iterable[Path] = ()) -> list[Path]:
    paths = set(HELDOUT_PREPARE.exclusion_paths(explicit))
    required = {
        CURRICULUM / f"heldout-v1/data-v{version}/heldout-cases.json"
        for version in (1, 2)
    }
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.add(path.resolve())
    return sorted(paths)


def read_exclusions(paths: Iterable[Path]) -> tuple[set[str], list[dict[str, Any]]]:
    identities, inventory = PREPARE.read_exclusion_inputs(paths)
    return identities, inventory


def _length_summary(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        str(bucket): {
            "count": len(rows := [case for case in cases if case["bucket"] == bucket]),
            "target_prefix_tokens_min": min(case["target_prefix_tokens"] for case in rows),
            "target_prefix_tokens_max": max(case["target_prefix_tokens"] for case in rows),
            "source_prefix_tokens_min": min(case["source_prefix_tokens"] for case in rows),
            "source_prefix_tokens_max": max(case["source_prefix_tokens"] for case in rows),
        }
        for bucket in TARGET_LENGTHS
    }


def _capture_summary(train: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_bucket = {
        str(bucket): sum(
            capture_tensor_payload_bytes(case)
            for case in train if case["bucket"] == bucket
        )
        for bucket in TARGET_LENGTHS
    }
    return {
        "geometry": {
            "source_layers": SOURCE_LAYERS,
            "source_width": SOURCE_WIDTH,
            "target_layers": TARGET_LAYERS,
            "target_width": TARGET_WIDTH,
            "dtype": "bfloat16",
            "dtype_bytes": DTYPE_BYTES,
        },
        "bytes_per_target_prefix_token": CAPTURE_BYTES_PER_TARGET_TOKEN,
        "tensor_payload_bytes_by_bucket": by_bucket,
        "tensor_payload_bytes_total": sum(by_bucket.values()),
        "scope": "exact tensor payload only; serialization and compression overhead excluded",
    }


def _metadata_hashes(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = {str(case["id"]): PREPARE.canonical_sha(case) for case in cases}
    return {"cases": rows, "aggregate": PREPARE.canonical_sha(rows)}


def factual_identity_summary(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    originals = sorted({PREPARE.factual_identity(_facts(case, "facts")) for case in cases})
    counterfactuals = sorted({
        PREPARE.factual_identity(_facts(case, "wrong_facts")) for case in cases
    })
    combined = sorted(set(originals) | set(counterfactuals))
    return {
        "original_count": len(originals),
        "original_sorted_sha256": PREPARE.canonical_sha(originals),
        "counterfactual_count": len(counterfactuals),
        "counterfactual_sorted_sha256": PREPARE.canonical_sha(counterfactuals),
        "combined_count": len(combined),
        "combined_sorted_sha256": PREPARE.canonical_sha(combined),
    }


def build_manifest(
    train: list[dict[str, Any]], dev_documents: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]], *, source_path: Path, target_path: Path,
    helper_path: Path, enumerator_path: Path, exclusion_inventory: list[dict[str, Any]],
    excluded: set[str], heldout_completion_audit: Path,
) -> dict[str, Any]:
    return {
        "schema": "cross-family-long-context-diversity-curriculum/v1",
        "quality_certified": False,
        "generator": file_binding(Path(__file__)),
        "frozen_prepare": file_binding(FROZEN_PREPARE),
        "frozen_heldout_prepare": file_binding(FROZEN_HELDOUT_PREPARE),
        "frozen_curriculum_data": file_binding(FROZEN_CURRICULUM_DATA),
        "frozen_length_helper": file_binding(helper_path),
        "frozen_training_enumerator": file_binding(enumerator_path),
        "heldout_completion_audit": file_binding(heldout_completion_audit),
        "tokenizers": {
            "source": {
                "path": str(source_path.resolve()),
                "artifacts": PREPARE.tokenizer_artifacts(source_path),
            },
            "target": {
                "path": str(target_path.resolve()),
                "artifacts": PREPARE.tokenizer_artifacts(target_path),
            },
        },
        "seeds": {"train": TRAIN_SEED, "dev": DEV_SEED},
        "requested": {
            "train_independent_fact_sets": TRAIN_BASES,
            "dev_independent_fact_sets": DEV_BASES,
            "target_prefix_tokens": list(TARGET_LENGTHS),
            "optimizer_updates": 512,
            "training_epochs": 2,
            "questions_per_update": 8,
        },
        "actual": {
            "train_independent_fact_sets": len({case["base_id"] for case in train}),
            "dev_independent_fact_sets": len(
                {case["base_id"] for case in dev_documents}
            ),
            "train_cases": len(train),
            "dev_documents": len(dev_documents),
            "dev_questions": len(dev_questions),
            "train_lengths": _length_summary(train),
            "dev_document_lengths": _length_summary(dev_documents),
        },
        "capture_tensor_storage": _capture_summary(train),
        "balance": {
            "all_factual_colors_per_split": "exact aggregate balance",
            "train_stored_query_color_pairs": "one of each pair",
            "dev_stored_query_positions": 4,
            "dev_stored_answer_colors": 4,
            "dev_expanded_query_positions_per_bucket": DEV_BASES,
            "dev_expanded_answer_colors_per_bucket": DEV_BASES,
            "placements": "maximum minus minimum is at most one per document bucket",
        },
        "correlations_across_lengths": {
            "train_variants_per_base": 4,
            "dev_variants_per_base": 4,
            "same_original_facts": True,
            "same_base_document_hash": True,
        },
        "exclusions": {
            "inputs": exclusion_inventory,
            "factual_identities": len(excluded),
            "sorted_factual_identities_sha256": PREPARE.canonical_sha(sorted(excluded)),
        },
        "all_metadata_hashes": {
            "train": _metadata_hashes(train),
            "dev_documents": _metadata_hashes(dev_documents),
            "dev_questions": _metadata_hashes(dev_questions),
        },
        "factual_identities": {
            "train": factual_identity_summary(train),
            "dev_all_queries": factual_identity_summary(dev_questions),
        },
        "cases": {
            "train-cases.json": hashlib.sha256(PREPARE.json_bytes(train)).hexdigest(),
            "dev-documents.json": hashlib.sha256(
                PREPARE.json_bytes(dev_documents)
            ).hexdigest(),
            "dev-cases.json": hashlib.sha256(
                PREPARE.json_bytes(dev_questions)
            ).hexdigest(),
        },
    }


def _validate_token_metadata(
    case: Mapping[str, Any], source_tokenizer: Any, target_tokenizer: Any
) -> None:
    copy = dict(case)
    add_token_metadata(copy, source_tokenizer, target_tokenizer)
    keys = {
        "source_prefix_tokens", "target_prefix_tokens", "target_suffix_tokens",
        "target_empty_tokens", *TOKEN_HASH_TEXT_FIELDS,
        "target_full_ids_sha256", "target_wrong_full_ids_sha256",
    }
    if any(copy.get(key) != case.get(key) for key in keys):
        raise ValueError("recorded tokenizer metadata differs from actual IDs")


def validate_data(
    train: Sequence[dict[str, Any]], dev_documents: Sequence[dict[str, Any]],
    dev_questions: Sequence[dict[str, Any]], manifest: Mapping[str, Any], *,
    excluded_identities: set[str], source_tokenizer: Any | None = None,
    target_tokenizer: Any | None = None,
) -> None:
    if manifest.get("schema") != "cross-family-long-context-diversity-curriculum/v1":
        raise ValueError("diversity curriculum schema is invalid")
    if (len(train), len(dev_documents), len(dev_questions)) != (
        TRAIN_CASES, DEV_DOCUMENTS, DEV_QUESTIONS
    ):
        raise ValueError("curriculum case counts are invalid")
    if (source_tokenizer is None) != (target_tokenizer is None):
        raise ValueError("source and target tokenizers must be supplied together")
    claimed: dict[str, str] = {}
    renders: set[str] = set()
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for split, cases in (
        ("train", train), ("dev", dev_documents), ("dev", dev_questions)
    ):
        for case in cases:
            base_id = case.get("base_id")
            if not isinstance(base_id, str) or not base_id.startswith(f"{split}-"):
                raise ValueError("case base identity is invalid")
            facts, wrong = _facts(case, "facts"), _facts(case, "wrong_facts")
            if len({name for name, _ in facts}) != 8:
                raise ValueError("facts require eight unique names")
            original = PREPARE.factual_identity(facts)
            counterfactual = PREPARE.factual_identity(wrong)
            if (
                original != case.get("base_facts_sha256")
                or counterfactual != case.get("wrong_facts_sha256")
                or {original, counterfactual} & excluded_identities
            ):
                raise ValueError("factual identity overlaps exclusions or metadata")
            for identity in (original, counterfactual):
                owner = claimed.setdefault(identity, base_id)
                if owner != base_id:
                    raise ValueError("factual identity is shared across distinct bases")
            query = case.get("query_record_index")
            if isinstance(query, bool) or not isinstance(query, int) or not 0 <= query < 8:
                raise ValueError("query record index is invalid")
            if case.get("answer") != facts[query][1] or case.get("wrong_answer") != wrong[query][1]:
                raise ValueError("answer metadata differs from queried facts")
            changed = [
                index for index, pair in enumerate(zip(facts, wrong, strict=True))
                if pair[0] != pair[1]
            ]
            if len(changed) != 2 or query not in changed or case["answer"] == case["wrong_answer"]:
                raise ValueError("counterfactual is not a queried two-fact swap")
            bucket = case.get("bucket")
            if bucket not in TARGET_LENGTHS or abs(case["target_prefix_tokens"] - bucket) > 8:
                raise ValueError("target prefix bucket is invalid")
            if case.get("placement") not in PLACEMENTS:
                raise ValueError("filler placement is invalid")
            if source_tokenizer is not None:
                _validate_token_metadata(case, source_tokenizer, target_tokenizer)
            if cases is not dev_questions:
                groups.setdefault(base_id, []).append(case)
                render = PREPARE.canonical_sha(
                    (case["prefix"], case["suffix"], case["answer"])
                )
                if render in renders:
                    raise ValueError("document rendering is duplicated")
                renders.add(render)
    if len({case["base_id"] for case in train}) != TRAIN_BASES:
        raise ValueError("training factual independence count is invalid")
    if len({case["base_id"] for case in dev_documents}) != DEV_BASES:
        raise ValueError("development factual independence count is invalid")
    for base_id, variants in groups.items():
        if sorted(case["bucket"] for case in variants) != list(TARGET_LENGTHS):
            raise ValueError("each base requires one document per length")
        first = variants[0]
        if any(
            case["facts"] != first["facts"]
            or case["base_facts_sha256"] != first["base_facts_sha256"]
            or case["base_document_sha256"] != first["base_document_sha256"]
            for case in variants
        ):
            raise ValueError("base facts changed across length variants")
    train_base = [case for case in train if case["bucket"] == 90]
    train_joint = Counter(
        (case["query_record_index"], case["answer"]) for case in train_base
    )
    if train_joint != Counter({(query, color): 1 for query in range(8) for color in COLORS}):
        raise ValueError("training stored query/color pairs are not jointly balanced")
    dev_base = [case for case in dev_documents if case["bucket"] == 90]
    if Counter(case["query_record_index"] for case in dev_base) != Counter({i: 4 for i in range(8)}):
        raise ValueError("development stored query positions are not balanced")
    if Counter(case["answer"] for case in dev_base) != Counter({color: 4 for color in COLORS}):
        raise ValueError("development stored answer colors are not balanced")
    for split_cases, expected in ((train, TRAIN_BASES), (dev_documents, DEV_BASES)):
        factual_colors = Counter(
            color for case in split_cases if case["bucket"] == 90
            for _, color in _facts(case, "facts")
        )
        if factual_colors != Counter({color: expected for color in COLORS}):
            raise ValueError("aggregate factual colors are not balanced")
        for bucket in TARGET_LENGTHS:
            placement = Counter(
                case["placement"] for case in split_cases if case["bucket"] == bucket
            )
            if max(placement.values()) - min(placement.values()) > 1:
                raise ValueError("filler placements are not balanced")
    for bucket in TARGET_LENGTHS:
        rows = [case for case in dev_questions if case["bucket"] == bucket]
        if Counter(case["query_record_index"] for case in rows) != Counter({i: DEV_BASES for i in range(8)}):
            raise ValueError("expanded development query positions are not balanced")
        if Counter(case["answer"] for case in rows) != Counter({color: DEV_BASES for color in COLORS}):
            raise ValueError("expanded development answers are not balanced")
    by_document = Counter(case["evaluation_base_id"] for case in dev_questions)
    if set(by_document.values()) != {8} or set(by_document) != {case["id"] for case in dev_documents}:
        raise ValueError("development expansion does not contain eight questions per document")
    if any(
        case.get("capture_tensor_payload_bytes") != capture_tensor_payload_bytes(case)
        for case in train
    ):
        raise ValueError("training capture tensor byte metadata changed")
    expected_hashes = {
        "train": _metadata_hashes(train),
        "dev_documents": _metadata_hashes(dev_documents),
        "dev_questions": _metadata_hashes(dev_questions),
    }
    if manifest.get("all_metadata_hashes") != expected_hashes:
        raise ValueError("case metadata hashes differ from manifest")
    expected_identities = {
        "train": factual_identity_summary(train),
        "dev_all_queries": factual_identity_summary(dev_questions),
    }
    if manifest.get("factual_identities") != expected_identities:
        raise ValueError("factual identity summary differs from cases")
    expected_cases = {
        "train-cases.json": hashlib.sha256(PREPARE.json_bytes(list(train))).hexdigest(),
        "dev-documents.json": hashlib.sha256(
            PREPARE.json_bytes(list(dev_documents))
        ).hexdigest(),
        "dev-cases.json": hashlib.sha256(PREPARE.json_bytes(list(dev_questions))).hexdigest(),
    }
    if manifest.get("cases") != expected_cases:
        raise ValueError("case byte hashes differ from manifest")
    if manifest.get("capture_tensor_storage") != _capture_summary(train):
        raise ValueError("capture tensor storage bound differs from case metadata")


def publish_dataset(
    output: Path, train: Sequence[Mapping[str, Any]],
    dev_documents: Sequence[Mapping[str, Any]],
    dev_questions: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any],
) -> None:
    destinations = [
        output / "train-cases.json",
        output / "dev-documents.json",
        output / "dev-cases.json",
        output / "manifest.json",
    ]
    if existing := [path for path in destinations if path.exists()]:
        raise FileExistsError(
            "refusing to overwrite diversity curriculum artifacts: "
            + ", ".join(path.name for path in existing)
        )
    PREPARE.publish_json(
        destinations,
        [list(train), list(dev_documents), list(dev_questions), dict(manifest)],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tokenizer", required=True, type=Path)
    parser.add_argument("--target-tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--helper", type=Path, default=PREPARE.DEFAULT_HELPER)
    parser.add_argument("--enumerator", type=Path, default=FROZEN_ENUMERATOR)
    parser.add_argument("--heldout-completion-audit", required=True, type=Path)
    parser.add_argument("--exclude-cases", action="append", default=[], type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    expected_outputs = (
        "train-cases.json", "dev-documents.json", "dev-cases.json", "manifest.json"
    )
    if existing := [args.output / name for name in expected_outputs if (args.output / name).exists()]:
        raise FileExistsError(
            "refusing to overwrite diversity curriculum artifacts: "
            + ", ".join(path.name for path in existing)
        )
    from transformers import AutoTokenizer

    paths = exclusion_paths(args.exclude_cases)
    excluded, inventory = read_exclusions(paths)
    source = AutoTokenizer.from_pretrained(
        str(args.source_tokenizer), local_files_only=True, trust_remote_code=False
    )
    target = AutoTokenizer.from_pretrained(
        str(args.target_tokenizer), local_files_only=True, trust_remote_code=False
    )
    helper = PREPARE.load_frozen_helper(args.helper)
    enumerator = load_enumerator(args.enumerator)
    train, dev_documents, dev_questions = prepare_dataset(
        source, target, helper=helper, enumerate_questions=enumerator,
        excluded=excluded,
    )
    result = build_manifest(
        train, dev_documents, dev_questions,
        source_path=args.source_tokenizer, target_path=args.target_tokenizer,
        helper_path=args.helper, enumerator_path=args.enumerator,
        exclusion_inventory=inventory, excluded=excluded,
        heldout_completion_audit=args.heldout_completion_audit,
    )
    validate_data(
        train, dev_documents, dev_questions, result,
        excluded_identities=excluded, source_tokenizer=source,
        target_tokenizer=target,
    )
    publish_dataset(args.output, train, dev_documents, dev_questions, result)
    print(json.dumps(result["actual"], sort_keys=True))


if __name__ == "__main__":
    main()
