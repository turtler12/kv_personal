#!/usr/bin/env python3
"""Prepare and validate fresh native-only cases for the four-model roster."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
CORPUS_HELPER = RESULTS / "learned-source-layer-routing-v1/corpus.py"
ROUTING_CORPUS = RESULTS / "learned-source-layer-routing-v1/corpus-v4.json"
CALIBRATION_CASES = RESULTS / "native-comparison-calibration-v1/calibration-v1.json"
OUTPUT = HERE / "cases-v1.json"
SEED = 2_026_093_003
SCHEMA = "four-model-native-roster-preflight-data/v1"
ROSTER = ("granite", "olmo2", "phi3", "qwen3")
RECIPIENT_PRIORITY = ("granite", "olmo2", "qwen3", "phi3")
SPLITS = ("optimization", "one_use_internal_validation")
CATEGORIES = ("comparison", "lookup", "prose", "relation")
COLORS = ("amber", "azure", "coral", "ivory", "lilac", "olive", "peach", "umber")
COUNT_PLAN = (8, 8, 8, 16, 16, 16, 32, 32)
VARIANTS = ("original", "counterfactual")
CASE_FIELDS = {
    "id", "split", "category", "record_count", "template_family", "instruction",
    "document", "question", "answer", "counterfactual_document", "counterfactual_answer",
    "records", "counterfactual_records", "generation",
}
WRAPPER_FIELDS = {"case_id", "split", "category", "record_count", "case"}


def _scope_contract() -> dict[str, Any]:
    return {
        "native_only": True,
        "same_canonical_case_text_for_all_recipients": True,
        "model_specific_native_chat_wrappers": True,
        "optimization_or_training_data": False,
        "heldout_data": False,
        "both_main_splits_are_selection_exposed_development": True,
        "internal_validation_must_never_enter_later_training": True,
        "parity_is_host_consistency_only": True,
        "outcomes_observed_during_construction": False,
        "posthoc_case_removal_allowed": False,
    }


def _design_contract() -> dict[str, Any]:
    return {
        "splits": list(SPLITS),
        "categories": list(CATEGORIES),
        "semantic_pairs": 64,
        "variants": list(VARIANTS),
        "record_count_plan_per_category_split": list(COUNT_PLAN),
        "comparison_order": "deterministically_shuffled_unsorted",
        "parity_semantic_pairs": 4,
        "parity_variants": list(VARIANTS),
    }


def _gate_contract() -> dict[str, Any]:
    return {
        "minimum_exact_eos_per_split": 60,
        "directions_per_split": 64,
        "minimum_exact_eos_per_split_category": 14,
        "directions_per_split_category": 16,
        "minimum_exact_eos_per_split_variant": 28,
        "directions_per_split_variant": 32,
        "each_recipient_scored_independently": True,
        "at_least_one_fully_eligible_recipient_required": True,
        "selection_rule": "first_fully_eligible_recipient_in_frozen_priority",
        "complete_inventory_required": True,
        "if_no_recipient_passes": "stop_without_bridge_training",
    }


class DataError(ValueError):
    """The frozen native-roster data contract changed."""


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.is_symlink():
        raise DataError(f"bound file missing: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": digest.hexdigest()}


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DataError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _token(*parts: Any, width: int = 8) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:width].upper()


def _keys(split: str, category: str, slot: int, count: int) -> list[str]:
    return [f"K{_token(SEED, split, category, slot, index)}{index:02d}" for index in range(count)]


def _colors(split: str, category: str, slot: int, count: int) -> list[str]:
    rng = random.Random(f"native-roster-colors:{SEED}:{split}:{category}:{slot}")
    values: list[str] = []
    for _ in range(count // len(COLORS)):
        block = list(COLORS)
        rng.shuffle(block)
        values.extend(block)
    for index, desired in ((slot, COLORS[slot]), ((slot + 1) % 8, COLORS[(slot + 1) % 8])):
        location = values[:8].index(desired)
        values[index], values[location] = values[location], values[index]
    return values


def _family(split: str, category: str) -> str:
    return f"native-roster-{split.replace('_', '-')}-{category}-v1"


def _render_documents(
    split: str, category: str, records: Sequence[Mapping[str, Any]]
) -> tuple[str, str, str]:
    query = str(records[0]["query_key"])
    if category == "lookup":
        if split == "optimization":
            document = "\n".join(f"Archive card {r['key']} records swatch {r['value']}." for r in records)
            instruction = "Read the archive cards and return one lowercase color value."
            question = f"What swatch is written on archive card {query}?"
        elif split == "one_use_internal_validation":
            document = "\n".join(f"Specimen tag {r['key']} carries color {r['value']}." for r in records)
            instruction = "Read the specimen tags and return one lowercase color value."
            question = f"Which color is carried by specimen tag {query}?"
        else:
            document = "\n".join(f"Registry slip {r['key']} names tint {r['value']}." for r in records)
            instruction = "Read the registry slips and return one lowercase color value."
            question = f"What tint is named by registry slip {query}?"
    elif category == "prose":
        if split == "optimization":
            document = " ".join(f"Field memo {r['key']} says its ribbon is {r['value']}." for r in records)
            instruction = "Use the field memos and return one lowercase color value."
            question = f"What ribbon color does field memo {query} state?"
        elif split == "one_use_internal_validation":
            document = " ".join(f"Museum note {r['key']} describes a seal colored {r['value']}." for r in records)
            instruction = "Use the museum notes and return one lowercase color value."
            question = f"Which seal color is described by museum note {query}?"
        else:
            document = " ".join(f"Survey brief {r['key']} reports a pennant colored {r['value']}." for r in records)
            instruction = "Use the survey briefs and return one lowercase color value."
            question = f"What pennant color is reported by survey brief {query}?"
    elif category == "relation":
        if split == "optimization":
            document = "\n".join(
                f"Beacon {r['key']} points at plate {r['link']}; plate {r['link']} glows {r['value']}."
                for r in records
            )
            instruction = "Follow the beacon pointer and return one lowercase color value."
            question = f"Following beacon {query}, what color does its plate glow?"
        elif split == "one_use_internal_validation":
            document = "\n".join(
                f"Drawer {r['key']} references tile {r['link']}; tile {r['link']} is painted {r['value']}."
                for r in records
            )
            instruction = "Follow the drawer reference and return one lowercase color value."
            question = f"Following drawer {query}, what color is its tile painted?"
        else:
            document = "\n".join(
                f"Signal {r['key']} maps to lamp {r['link']}; lamp {r['link']} shines {r['value']}."
                for r in records
            )
            instruction = "Follow the signal mapping and return one lowercase color value."
            question = f"Following signal {query}, what color does its lamp shine?"
    elif category == "comparison":
        if split == "optimization":
            document = "\n".join(
                f"Score sheet item {r['key']}: color={r['value']}; value={r['score']:03d}; "
                f"group={'ranked' if r['candidate'] else 'background'}."
                for r in records
            )
            instruction = "Compare only ranked score-sheet items and return one lowercase color value."
            question = "Which color belongs to the ranked item with the largest value?"
        elif split == "one_use_internal_validation":
            document = "\n".join(
                f"Trial line {r['key']} has pigment {r['value']}, measure {r['score']:03d}, and "
                f"scope {'included' if r['candidate'] else 'excluded'}."
                for r in records
            )
            instruction = "Compare only included trial lines and return one lowercase color value."
            question = "Which pigment belongs to the included line with the greatest measure?"
        else:
            document = "\n".join(
                f"Audit entry {r['key']}: tint {r['value']}; index {r['score']:03d}; "
                f"set {'active' if r['candidate'] else 'archive'}."
                for r in records
            )
            instruction = "Compare only active audit entries and return one lowercase color value."
            question = "Which tint belongs to the active entry with the highest index?"
    else:
        raise DataError(f"unknown category: {category}")
    return instruction, document, question + " Reply with only the single lowercase value, without explanation."


def recompute_gold(category: str, records: Sequence[Mapping[str, Any]]) -> str:
    if not records or not isinstance(records[0].get("query_key"), str):
        raise DataError("records do not bind a query key")
    if category == "comparison":
        eligible = [record for record in records if record.get("candidate") is True]
        scores = [record.get("score") for record in eligible]
        if (
            len(eligible) != 8
            or any(isinstance(score, bool) or not isinstance(score, int) for score in scores)
            or len(set(scores)) != 8
        ):
            raise DataError("comparison candidate scores changed")
        return str(max(eligible, key=lambda record: int(record["score"]))["value"])
    query = records[0]["query_key"]
    selected = [record for record in records if record.get("key") == query]
    if len(selected) != 1:
        raise DataError("query key is not unique")
    if category == "relation":
        link = selected[0].get("link")
        if not isinstance(link, str) or sum(record.get("link") == link for record in records) != 1:
            raise DataError("relation link is not unique")
    return str(selected[0]["value"])


def _make_case(split: str, category: str, slot: int) -> dict[str, Any]:
    count = COUNT_PLAN[slot]
    keys = _keys(split, category, slot, count)
    values = _colors(split, category, slot, count)
    query_slot = slot
    rng = random.Random(f"native-roster-case:{SEED}:{split}:{category}:{slot}")
    if category == "comparison":
        scores = list(range(113, 113 + 9 * count, 9))
        rng.shuffle(scores)
        winner = max(range(8), key=scores.__getitem__)
        scores[query_slot], scores[winner] = scores[winner], scores[query_slot]
        if scores[:8] in (sorted(scores[:8]), sorted(scores[:8], reverse=True)):
            raise DataError("comparison order accidentally sorted")
        records = [
            {"key": key, "value": value, "score": score, "candidate": index < 8}
            for index, (key, value, score) in enumerate(zip(keys, values, scores, strict=True))
        ]
        counter_scores = scores[:]
        counter_scores[:8] = scores[7:8] + scores[:7]
        counter_records = [{**record, "score": counter_scores[index]} for index, record in enumerate(records)]
    else:
        links = [f"N{_token(SEED, split, category, slot, 'link', index)}{index:02d}" for index in range(count)]
        records = []
        for key, link, value in zip(keys, links, values, strict=True):
            record: dict[str, Any] = {"key": key, "value": value}
            if category == "relation":
                record["link"] = link
            records.append(record)
        counter_values = values[:]
        counter_values[:8] = values[1:8] + values[:1]
        counter_records = [{**record, "value": counter_values[index]} for index, record in enumerate(records)]
    records[0]["query_key"] = keys[query_slot]
    counter_records[0]["query_key"] = keys[query_slot]
    instruction, document, question = _render_documents(split, category, records)
    _, counter_document, counter_question = _render_documents(split, category, counter_records)
    if counter_question != question:
        raise DataError("counterfactual changed the question")
    answer = recompute_gold(category, records)
    counter_answer = recompute_gold(category, counter_records)
    if answer == counter_answer:
        raise DataError("counterfactual answer did not change")
    identity = _token(SEED, split, category, slot, document, question, width=24).lower()
    return {
        "id": f"native-roster-{split.replace('_', '-')}-{category}-{count}-{identity}",
        "split": split,
        "category": category,
        "record_count": count,
        "template_family": _family(split, category),
        "instruction": instruction,
        "document": document,
        "question": question,
        "answer": answer,
        "counterfactual_document": counter_document,
        "counterfactual_answer": counter_answer,
        "records": records,
        "counterfactual_records": counter_records,
        "generation": {"seed": SEED, "slot": slot, "outcome_observed": False},
    }


def _validate_case(case: Mapping[str, Any]) -> None:
    if (
        set(case) != CASE_FIELDS
        or case.get("split") not in (*SPLITS, "parity")
        or case.get("category") not in CATEGORIES
        or case.get("record_count") not in (8, 16, 32)
        or case.get("template_family") != _family(str(case.get("split")), str(case.get("category")))
        or not isinstance(case.get("records"), list)
        or not isinstance(case.get("counterfactual_records"), list)
        or len(case["records"]) != case["record_count"]
        or len(case["counterfactual_records"]) != case["record_count"]
        or recompute_gold(str(case["category"]), case["records"]) != case.get("answer")
        or recompute_gold(str(case["category"]), case["counterfactual_records"]) != case.get("counterfactual_answer")
        or case.get("answer") == case.get("counterfactual_answer")
    ):
        raise DataError("native roster case changed")
    instruction, document, question = _render_documents(str(case["split"]), str(case["category"]), case["records"])
    _, counter_document, counter_question = _render_documents(
        str(case["split"]), str(case["category"]), case["counterfactual_records"]
    )
    if (
        (instruction, document, question) != (case["instruction"], case["document"], case["question"])
        or counter_document != case["counterfactual_document"]
        or counter_question != case["question"]
    ):
        raise DataError("canonical native text changed")
    if case["category"] == "comparison":
        scores = [record["score"] for record in case["records"][:8]]
        if scores in (sorted(scores), sorted(scores, reverse=True)):
            raise DataError("comparison rows became sorted")


def _wrapper(case: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["id"],
        "split": case["split"],
        "category": case["category"],
        "record_count": case["record_count"],
        "case": copy.deepcopy(dict(case)),
    }


def _validate_wrapper(wrapper: Mapping[str, Any], *, expected_split: str | None = None) -> None:
    case = wrapper.get("case")
    if (
        set(wrapper) != WRAPPER_FIELDS
        or not isinstance(case, Mapping)
        or wrapper.get("case_id") != case.get("id")
        or wrapper.get("split") != case.get("split")
        or wrapper.get("category") != case.get("category")
        or wrapper.get("record_count") != case.get("record_count")
        or (expected_split is not None and wrapper.get("split") != expected_split)
    ):
        raise DataError("native roster case wrapper changed")
    _validate_case(case)


def validate_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the frozen data using only the payload and standard library."""
    if not isinstance(payload, Mapping):
        raise DataError("payload must be an object")
    body = dict(payload)
    claimed = body.pop("payload_sha256", None)
    cases = payload.get("cases")
    parity_cases = payload.get("parity_cases")
    expected_keys = {
        "schema", "seed", "scope", "recipient_roster", "recipient_priority", "design",
        "native_gate", "validation", "novelty_audit", "cases", "parity_cases", "bindings",
        "quality_certified", "training_authorized", "payload_sha256",
    }
    if (
        set(payload) != expected_keys
        or payload.get("schema") != SCHEMA
        or payload.get("seed") != SEED
        or payload.get("recipient_roster") != list(ROSTER)
        or payload.get("recipient_priority") != list(RECIPIENT_PRIORITY)
        or payload.get("scope") != _scope_contract()
        or payload.get("design") != _design_contract()
        or payload.get("native_gate") != _gate_contract()
        or claimed != canonical_sha256(body)
        or not isinstance(cases, list)
        or len(cases) != 64
        or not isinstance(parity_cases, list)
        or len(parity_cases) != 4
        or payload.get("quality_certified") is not False
        or payload.get("training_authorized") is not False
    ):
        raise DataError("native roster payload envelope changed")
    for wrapper in cases:
        if not isinstance(wrapper, Mapping):
            raise DataError("case wrapper is not an object")
        _validate_wrapper(wrapper)
        if wrapper["split"] not in SPLITS:
            raise DataError("main case has invalid split")
    for wrapper in parity_cases:
        if not isinstance(wrapper, Mapping):
            raise DataError("parity wrapper is not an object")
        _validate_wrapper(wrapper, expected_split="parity")
    ids = [wrapper["case_id"] for wrapper in [*cases, *parity_cases]]
    if len(set(ids)) != 68:
        raise DataError("case IDs are not unique")
    expected_cells = Counter({(split, category): 8 for split in SPLITS for category in CATEGORIES})
    if Counter((wrapper["split"], wrapper["category"]) for wrapper in cases) != expected_cells:
        raise DataError("split/category balance changed")
    if Counter(wrapper["category"] for wrapper in parity_cases) != Counter(CATEGORIES):
        raise DataError("parity category balance changed")
    for split in SPLITS:
        for category in CATEGORIES:
            cell = [wrapper["case"] for wrapper in cases if wrapper["split"] == split and wrapper["category"] == category]
            if Counter(case["record_count"] for case in cell) != Counter({8: 3, 16: 3, 32: 2}):
                raise DataError("record-count balance changed")
            if Counter(case["answer"] for case in cell) != Counter(COLORS):
                raise DataError("original answer balance changed")
            if Counter(case["counterfactual_answer"] for case in cell) != Counter(COLORS):
                raise DataError("counterfactual answer balance changed")
    expected_validation = {
        "semantic_pairs": 64,
        "directions": 128,
        "split_case_counts": {split: 32 for split in SPLITS},
        "category_cases_per_split": {category: 8 for category in CATEGORIES},
        "record_counts_per_split_category": {"8": 3, "16": 3, "32": 2},
        "recipients": 4,
        "recipient_directions": 512,
        "parity_semantic_pairs": 4,
        "parity_directions": 8,
        "parity_recipient_directions": 32,
    }
    if payload.get("validation") != expected_validation:
        raise DataError("validation summary changed")
    novelty = payload.get("novelty_audit")
    if (
        not isinstance(novelty, Mapping)
        or novelty.get("prior_case_occurrences") != 6386
        or novelty.get("overlap_counts") != {
            "ids": 0, "documents": 0, "keys_and_links": 0,
            "questions": 0, "template_structures": 0,
        }
    ):
        raise DataError("novelty summary changed")
    return expected_validation


def _novelty(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    helper = _load("native_roster_prior_inventory", CORPUS_HELPER)
    prior, exposure = helper.prior_inventory()
    bound_files = list(exposure["files"])
    total_occurrences = int(exposure["prior_case_occurrences"])
    for path in (ROUTING_CORPUS, CALIBRATION_CASES):
        value = json.loads(path.read_text())
        occurrences = helper._walk_cases(value)
        inventory, counts = helper._inventory_from_occurrences(occurrences)
        for name in prior:
            prior[name].update(inventory[name])
        total_occurrences += counts["case_occurrences"]
        bound_files.append({**file_binding(path), "semantic_case_occurrences": counts["case_occurrences"]})
    ids = {str(case["id"]) for case in cases}
    questions = {str(case["question"]) for case in cases}
    documents = {str(case[field]) for case in cases for field in ("document", "counterfactual_document")}
    keys = {
        str(record[field])
        for case in cases
        for records_name in ("records", "counterfactual_records")
        for record in case[records_name]
        for field in ("key", "link")
        if field in record
    }
    templates = set()
    for case in cases:
        for document_name in ("document", "counterfactual_document"):
            alternate = dict(case)
            alternate["document"] = case[document_name]
            templates.add(helper.template_signature(alternate))
    overlaps = {
        "ids": len(ids & prior["ids"]),
        "documents": len(documents & prior["documents"]),
        "keys_and_links": len(keys & prior["keys"]),
        "questions": len(questions & prior["questions"]),
        "template_structures": len(templates & prior["templates"]),
    }
    if any(overlaps.values()) or total_occurrences != 6386:
        raise DataError(f"novelty inventory changed: occurrences={total_occurrences}, overlaps={overlaps}")
    return {
        "prior_case_occurrences": total_occurrences,
        "unique_prior_case_ids": len(prior["ids"]),
        "overlap_counts": overlaps,
        "bound_files": bound_files,
    }


def build_payload() -> dict[str, Any]:
    raw_cases = [_make_case(split, category, slot) for split in SPLITS for category in CATEGORIES for slot in range(8)]
    raw_parity = [_make_case("parity", category, index) for index, category in enumerate(CATEGORIES)]
    cases = [_wrapper(case) for case in raw_cases]
    parity_cases = [_wrapper(case) for case in raw_parity]
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seed": SEED,
        "scope": _scope_contract(),
        "recipient_roster": list(ROSTER),
        "recipient_priority": list(RECIPIENT_PRIORITY),
        "design": _design_contract(),
        "native_gate": _gate_contract(),
        "validation": {
            "semantic_pairs": 64,
            "directions": 128,
            "split_case_counts": {split: 32 for split in SPLITS},
            "category_cases_per_split": {category: 8 for category in CATEGORIES},
            "record_counts_per_split_category": {"8": 3, "16": 3, "32": 2},
            "recipients": 4,
            "recipient_directions": 512,
            "parity_semantic_pairs": 4,
            "parity_directions": 8,
            "parity_recipient_directions": 32,
        },
        "novelty_audit": _novelty([*raw_cases, *raw_parity]),
        "cases": cases,
        "parity_cases": parity_cases,
        "bindings": {
            "preparer": file_binding(Path(__file__)),
            "generator_helper": file_binding(CORPUS_HELPER),
            "routing_corpus": file_binding(ROUTING_CORPUS),
            "previous_native_calibration": file_binding(CALIBRATION_CASES),
        },
        "quality_certified": False,
        "training_authorized": False,
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    validate_payload(payload)
    return payload


def summarize_rows(payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the frozen per-recipient native gate to one complete 512-row inventory."""
    validate_payload(payload)
    expected_counts = {
        (recipient, wrapper["case_id"], wrapper["split"], wrapper["category"], variant):
            wrapper["record_count"]
        for recipient in ROSTER for wrapper in payload["cases"] for variant in VARIANTS
    }
    if len(rows) != len(expected_counts):
        raise DataError("native roster row count changed")
    observed: set[tuple[str, str, str, str, str]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise DataError("native roster row is not an object")
        identity = (
            str(row.get("model_id")), str(row.get("case_id")), str(row.get("split")),
            str(row.get("category")), str(row.get("variant")),
        )
        if (
            identity in observed
            or identity not in expected_counts
            or row.get("record_count") != expected_counts.get(identity)
            or not all(isinstance(row.get(field), bool) for field in (
                "teacher_exact_eos", "greedy_exact_answer", "terminated",
                "greedy_primary_eos", "exact_eos",
            ))
            or row.get("exact_eos") is not (
                row.get("teacher_exact_eos")
                and row.get("greedy_exact_answer")
                and row.get("terminated")
                and row.get("greedy_primary_eos")
            )
        ):
            raise DataError("native roster row identity or gate changed")
        observed.add(identity)
    if observed != set(expected_counts):
        raise DataError("native roster row uniqueness or inventory changed")
    reports: dict[str, Any] = {}
    for recipient in ROSTER:
        selected = [row for row in rows if row["model_id"] == recipient]
        split_counts = {
            split: sum(row["exact_eos"] for row in selected if row["split"] == split)
            for split in SPLITS
        }
        category_counts = {
            split: {
                category: sum(
                    row["exact_eos"] for row in selected
                    if row["split"] == split and row["category"] == category
                )
                for category in CATEGORIES
            }
            for split in SPLITS
        }
        variant_counts = {
            split: {
                variant: sum(
                    row["exact_eos"] for row in selected
                    if row["split"] == split and row["variant"] == variant
                )
                for variant in VARIANTS
            }
            for split in SPLITS
        }
        passed = (
            all(value >= 60 for value in split_counts.values())
            and all(value >= 14 for record in category_counts.values() for value in record.values())
            and all(value >= 28 for record in variant_counts.values() for value in record.values())
        )
        reports[recipient] = {
            "exact_eos_by_split": split_counts,
            "exact_eos_by_split_category": category_counts,
            "exact_eos_by_split_variant": variant_counts,
            "native_gate_passed": passed,
        }
    all_passed = all(report["native_gate_passed"] for report in reports.values())
    selected_recipient = next(
        (recipient for recipient in RECIPIENT_PRIORITY if reports[recipient]["native_gate_passed"]),
        None,
    )
    return {
        "schema": "four-model-native-roster-preflight-summary/v1",
        "payload_sha256": payload["payload_sha256"],
        "rows": 512,
        "complete_inventory": True,
        "recipient_reports": reports,
        "all_four_recipients_passed": all_passed,
        "selected_recipient": selected_recipient,
        "bridge_training_eligible": selected_recipient is not None,
        "if_ineligible": None if selected_recipient is not None else "stop_without_bridge_training",
        "quality_certified": False,
        "training_authorized": False,
        "posthoc_rows_dropped": 0,
    }


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        print(json.dumps(validate_payload(json.loads(args.output.read_text())), sort_keys=True))
        return
    payload = build_payload()
    write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "payload_sha256": payload["payload_sha256"], **payload["validation"]}, sort_keys=True))


if __name__ == "__main__":
    main()
