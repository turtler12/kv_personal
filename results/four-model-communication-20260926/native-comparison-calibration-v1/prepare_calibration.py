#!/usr/bin/env python3
"""Prepare and validate a fresh native-comparison calibration corpus."""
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
ROUTING = RESULTS / "learned-source-layer-routing-v1"
CORPUS_HELPER = ROUTING / "corpus.py"
RETIRED_CORPUS = ROUTING / "corpus-v4.json"
OUTPUT = HERE / "calibration-v1.json"
SEED = 2_026_093_002
COLORS = ("amber", "azure", "coral", "ivory", "lilac", "olive", "peach", "umber")
LAYOUTS = ("reference", "sections", "table")
ROW_COUNTS = (8, 16, 32)
VARIANTS = ("original", "counterfactual")
SCHEMA = "native-comparison-calibration/v1"
CASE_FIELDS = {
    "id", "split", "category", "record_count", "template_family", "layout",
    "semantic_pair_id", "instruction", "document", "question", "answer",
    "counterfactual_document", "counterfactual_answer", "records",
    "counterfactual_records", "generation",
}
WRAPPER_FIELDS = {
    "layout_id", "semantic_pair_id", "case_id", "record_count", "semantic_sha256", "case",
}


class CalibrationError(ValueError):
    """The calibration construction or validation contract changed."""


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.is_symlink():
        raise CalibrationError(f"bound regular file missing: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": digest.hexdigest()}


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CalibrationError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _token(*parts: Any, width: int = 12) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:width].upper()


def _scores(winner: int, *, salt: str) -> list[int]:
    scores = list(range(111, 161, 7))
    random.Random(f"native-calibration:{SEED}:{salt}").shuffle(scores)
    maximum = scores.index(max(scores))
    scores[winner], scores[maximum] = scores[maximum], scores[winner]
    return scores


def recompute_gold(records: Sequence[Mapping[str, Any]]) -> str:
    eligible = [record for record in records if record.get("candidate") is True]
    if len(eligible) != 8:
        raise CalibrationError("comparison requires exactly eight eligible records")
    scores: list[int] = []
    for record in eligible:
        score = record.get("score")
        if isinstance(score, bool) or not isinstance(score, int):
            raise CalibrationError("eligible scores must be unique integers")
        scores.append(score)
    if len(set(scores)) != len(scores):
        raise CalibrationError("eligible scores must be unique integers")
    maximum = max(scores)
    winners = [record for record in eligible if record.get("score") == maximum]
    if len(winners) != 1 or winners[0].get("value") not in COLORS:
        raise CalibrationError("eligible maximum is not a unique color")
    return str(winners[0]["value"])


def _semantic_pair(row_count: int, slot: int) -> dict[str, Any]:
    semantic_pair_id = f"native-calibration-semantic-{row_count:02d}-{slot:02d}"
    keys = [f"Z{_token(SEED, row_count, slot, index)}{index:02d}" for index in range(row_count)]
    colors = [COLORS[index % len(COLORS)] for index in range(row_count)]
    context_scores = list(range(181, 181 + 7 * (row_count - 8), 7))
    original_scores = _scores(slot, salt=f"{row_count}:{slot}:original") + context_scores
    counter_scores = _scores((slot + 1) % 8, salt=f"{row_count}:{slot}:counterfactual") + context_scores
    records = [
        {"key": key, "value": color, "score": score, "candidate": index < 8}
        for index, (key, color, score) in enumerate(zip(keys, colors, original_scores, strict=True))
    ]
    counter_records = [
        {**record, "score": counter_scores[index]} for index, record in enumerate(records)
    ]
    records[0]["query_key"] = keys[slot]
    counter_records[0]["query_key"] = keys[(slot + 1) % 8]
    pair = {
        "semantic_pair_id": semantic_pair_id,
        "record_count": row_count,
        "records": records,
        "counterfactual_records": counter_records,
        "answer": recompute_gold(records),
        "counterfactual_answer": recompute_gold(counter_records),
    }
    if pair["answer"] != COLORS[slot] or pair["counterfactual_answer"] != COLORS[(slot + 1) % 8]:
        raise CalibrationError("answer-color balance changed")
    return pair


def _document(layout: str, records: Sequence[Mapping[str, Any]]) -> str:
    if layout == "reference":
        return "\n".join(
            f"Record {row['key']}: eligibility={'eligible' if row['candidate'] else 'context'}; "
            f"score={row['score']:03d}; color={row['value']}."
            for row in records
        )
    if layout == "sections":
        eligible = [row for row in records if row["candidate"]]
        context = [row for row in records if not row["candidate"]]
        return "\n".join([
            "ELIGIBLE RECORDS",
            *(f"{row['key']} | score {row['score']:03d} | color {row['value']}" for row in eligible),
            "CONTEXT RECORDS (DO NOT COMPARE)",
            *(f"{row['key']} | score {row['score']:03d} | color {row['value']}" for row in context),
        ])
    if layout == "table":
        return "\n".join([
            "eligibility | key | score | color",
            *(f"{'eligible' if row['candidate'] else 'context'} | {row['key']} | "
              f"{row['score']:03d} | {row['value']}" for row in records),
        ])
    raise CalibrationError(f"unknown layout: {layout}")


def _wrapper(pair: Mapping[str, Any], layout: str) -> dict[str, Any]:
    semantic_pair_id = str(pair["semantic_pair_id"])
    case_id = f"native-calibration-{layout}-{pair['record_count']:02d}-{semantic_pair_id.rsplit('-', 1)[1]}"
    case = {
        "id": case_id,
        "split": "calibration_only",
        "category": "comparison",
        "record_count": pair["record_count"],
        "template_family": f"native-comparison-calibration-{layout}-v1",
        "layout": layout,
        "semantic_pair_id": semantic_pair_id,
        "instruction": (
            "Use only records marked eligible. Compare their integer scores and return one "
            "lowercase color value."
        ),
        "document": _document(layout, pair["records"]),
        "question": (
            "Which eligible record has the maximum score? Reply with only its single "
            "lowercase color value, without explanation."
        ),
        "answer": pair["answer"],
        "counterfactual_document": _document(layout, pair["counterfactual_records"]),
        "counterfactual_answer": pair["counterfactual_answer"],
        "records": copy.deepcopy(pair["records"]),
        "counterfactual_records": copy.deepcopy(pair["counterfactual_records"]),
        "generation": {"seed": SEED, "semantic_pair_id": semantic_pair_id, "layout": layout},
    }
    semantic = {
        key: case[key] for key in (
            "record_count", "instruction", "question", "answer", "counterfactual_answer",
            "records", "counterfactual_records",
        )
    }
    return {
        "layout_id": layout,
        "semantic_pair_id": semantic_pair_id,
        "case_id": case_id,
        "record_count": pair["record_count"],
        "semantic_sha256": canonical_sha256(semantic),
        "case": case,
    }


def _validate_case_wrapper(wrapper: Mapping[str, Any]) -> None:
    case = wrapper.get("case")
    if (
        set(wrapper) != WRAPPER_FIELDS
        or not isinstance(case, Mapping)
        or set(case) != CASE_FIELDS
        or wrapper.get("layout_id") not in LAYOUTS
        or wrapper.get("case_id") != case.get("id")
        or wrapper.get("semantic_pair_id") != case.get("semantic_pair_id")
        or wrapper.get("record_count") != case.get("record_count")
        or case.get("split") != "calibration_only"
        or case.get("category") != "comparison"
        or case.get("layout") != wrapper.get("layout_id")
        or case.get("template_family") != f"native-comparison-calibration-{wrapper.get('layout_id')}-v1"
        or case.get("record_count") not in ROW_COUNTS
        or not isinstance(case.get("records"), list)
        or not isinstance(case.get("counterfactual_records"), list)
        or len(case["records"]) != case["record_count"]
        or len(case["counterfactual_records"]) != case["record_count"]
        or recompute_gold(case["records"]) != case.get("answer")
        or recompute_gold(case["counterfactual_records"]) != case.get("counterfactual_answer")
        or case.get("answer") == case.get("counterfactual_answer")
    ):
        raise CalibrationError("calibration case wrapper changed")
    semantic = {
        key: case[key] for key in (
            "record_count", "instruction", "question", "answer", "counterfactual_answer",
            "records", "counterfactual_records",
        )
    }
    if wrapper.get("semantic_sha256") != canonical_sha256(semantic):
        raise CalibrationError("semantic pair hash changed")


def validate_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Pure validation used by local preparation and the remote CPU preflight."""

    if not isinstance(payload, Mapping):
        raise CalibrationError("calibration payload must be an object")
    claimed = payload.get("calibration_sha256")
    body = dict(payload)
    body.pop("calibration_sha256", None)
    cases = payload.get("cases")
    if (
        set(payload) != {
            "schema", "seed", "scope", "design", "native_qualification", "validation",
            "novelty_audit", "cases", "bindings", "quality_certified",
            "execution_authorized", "calibration_sha256",
        }
        or payload.get("schema") != SCHEMA
        or payload.get("seed") != SEED
        or claimed != canonical_sha256(body)
        or not isinstance(cases, list)
        or len(cases) != 72
        or payload.get("quality_certified") is not False
        or payload.get("execution_authorized") is not False
    ):
        raise CalibrationError("calibration payload envelope changed")
    for wrapper in cases:
        if not isinstance(wrapper, Mapping):
            raise CalibrationError("calibration case wrapper is not an object")
        _validate_case_wrapper(wrapper)
    case_ids = [wrapper["case_id"] for wrapper in cases]
    if len(set(case_ids)) != 72:
        raise CalibrationError("calibration case IDs are not unique")
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for wrapper in cases:
        grouped.setdefault(str(wrapper["semantic_pair_id"]), []).append(wrapper)
    if len(grouped) != 24 or any(len(group) != 3 for group in grouped.values()):
        raise CalibrationError("semantic pair/layout inventory changed")
    for group in grouped.values():
        if {row["layout_id"] for row in group} != set(LAYOUTS):
            raise CalibrationError("semantic pair lacks an exact layout")
        if len({row["semantic_sha256"] for row in group}) != 1:
            raise CalibrationError("layout changed semantic information")
    cells = Counter((row["layout_id"], row["record_count"]) for row in cases)
    if cells != Counter({(layout, count): 8 for layout in LAYOUTS for count in ROW_COUNTS}):
        raise CalibrationError("layout/record-count balance changed")
    for layout in LAYOUTS:
        selected = [row["case"] for row in cases if row["layout_id"] == layout]
        for field in ("answer", "counterfactual_answer"):
            if Counter(case[field] for case in selected) != Counter({color: 3 for color in COLORS}):
                raise CalibrationError("answer-color balance changed")
    expected_validation = {
        "case_count": 72,
        "direction_count": 144,
        "semantic_pair_count": 24,
        "layout_case_counts": {layout: 24 for layout in LAYOUTS},
        "row_count_cases_per_layout": {str(count): 8 for count in ROW_COUNTS},
        "answer_count_per_color_per_layout_variant": 3,
    }
    if payload.get("validation") != expected_validation:
        raise CalibrationError("calibration validation summary changed")
    return expected_validation


def validate_rendered_case(case: Mapping[str, Any], renderer: Any, tokenizer: Any) -> dict[str, Any]:
    """Check the actual render API, paired prompt geometry, and answer seams."""

    summaries: dict[str, Any] = {}
    renders: dict[str, Mapping[str, Any]] = {}
    for variant, counterfactual, answer_key in (
        ("original", False, "answer"), ("counterfactual", True, "counterfactual_answer")
    ):
        rendered = renderer.render_case(tokenizer, case, counterfactual=counterfactual)
        for field in ("prefix", "suffix", "empty", "prefix_ids", "suffix_ids", "empty_ids"):
            if field not in rendered:
                raise CalibrationError("runtime render output changed")
        prompt_ids = [int(value) for value in (*rendered["prefix_ids"], *rendered["suffix_ids"])]
        full_ids = [
            int(value) for value in tokenizer.encode(
                str(rendered["prefix"]) + str(rendered["suffix"]) + str(case[answer_key]),
                add_special_tokens=False,
            )
        ]
        if full_ids[: len(prompt_ids)] != prompt_ids or len(full_ids) <= len(prompt_ids):
            raise CalibrationError("answer changes the rendered prompt boundary")
        answer_ids = full_ids[len(prompt_ids):]
        renders[variant] = rendered
        summaries[variant] = {
            "prefix_count": len(rendered["prefix_ids"]),
            "suffix_count": len(rendered["suffix_ids"]),
            "empty_count": len(rendered["empty_ids"]),
            "answer_count": len(answer_ids),
            "answer_ids_sha256": canonical_sha256(answer_ids),
        }
    if (
        len(renders["original"]["prefix_ids"]) != len(renders["counterfactual"]["prefix_ids"])
        or list(renders["original"]["suffix_ids"]) != list(renders["counterfactual"]["suffix_ids"])
        or list(renders["original"]["empty_ids"]) != list(renders["counterfactual"]["empty_ids"])
    ):
        raise CalibrationError("paired runtime render geometry changed")
    return summaries


def _novelty_audit(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    helper = _load("native_calibration_prior_inventory", CORPUS_HELPER)
    prior, exposure = helper.prior_inventory()
    retired_value = json.loads(RETIRED_CORPUS.read_text())
    retired_cases = helper._walk_cases(retired_value)
    retired, retired_counts = helper._inventory_from_occurrences(retired_cases)
    for key in prior:
        prior[key].update(retired[key])
    ids = {str(row["case_id"]) for row in cases}
    keys = {
        str(record["key"]) for row in cases
        for field in ("records", "counterfactual_records")
        for record in row["case"][field]
    }
    documents = {
        str(row["case"][field]) for row in cases
        for field in ("document", "counterfactual_document")
    }
    questions = {str(row["case"]["question"]) for row in cases}
    templates = set()
    for row in cases:
        case = row["case"]
        for field in ("document", "counterfactual_document"):
            templates.add(helper.template_signature({**case, "document": case[field]}))
    overlaps = {
        "ids": len(ids & prior["ids"]),
        "keys": len(keys & prior["keys"]),
        "documents": len(documents & prior["documents"]),
        "questions": len(questions & prior["questions"]),
        "templates": len(templates & prior["templates"]),
    }
    if any(overlaps.values()):
        raise CalibrationError(f"prior exposure reused: {overlaps}")
    return {
        "overlap_counts": overlaps,
        "prior_case_occurrences": exposure["prior_case_occurrences"] + retired_counts["case_occurrences"],
        "unique_prior_case_ids": len(prior["ids"]),
        "prior_inventory_counts": {key: len(value) for key, value in prior.items()},
        "bound_files": [*exposure["files"], file_binding(RETIRED_CORPUS)],
    }


def build_payload() -> dict[str, Any]:
    pairs = [_semantic_pair(count, slot) for count in ROW_COUNTS for slot in range(8)]
    cases = [_wrapper(pair, layout) for layout in LAYOUTS for pair in pairs]
    validation = {
        "case_count": 72,
        "direction_count": 144,
        "semantic_pair_count": 24,
        "layout_case_counts": {layout: 24 for layout in LAYOUTS},
        "row_count_cases_per_layout": {str(count): 8 for count in ROW_COUNTS},
        "answer_count_per_color_per_layout_variant": 3,
    }
    payload = {
        "schema": SCHEMA,
        "seed": SEED,
        "scope": {
            "calibration_only": True,
            "optimization_data": False,
            "heldout_data": False,
            "routing_quality_certified": False,
            "routing_mechanism_tested": False,
            "posthoc_pruning_allowed": False,
        },
        "design": {
            "layouts": list(LAYOUTS), "semantic_pairs": 24,
            "cases_per_layout": 24, "directions_per_layout": 48,
            "record_counts": list(ROW_COUNTS), "eligible_records_per_case": 8,
            "variants": list(VARIANTS), "same_semantics_across_layouts": True,
        },
        "native_qualification": {
            "complete_inventory_required": True,
            "minimum_exact_eos_per_layout": 44,
            "directions_per_layout": 48,
            "minimum_exact_eos_per_layout_row_count": 14,
            "directions_per_layout_row_count": 16,
            "selection_rule": [
                "highest_exact_eos_count",
                "highest_worst_record_count_exact_eos_count",
                "fixed_layout_order:reference,sections,table",
            ],
            "if_no_layout_qualifies": "stop_without_training",
            "fresh_full_cohort_native_preflight_required_before_training": True,
            "calibration_cases_must_not_enter_later_training_or_evaluation": True,
        },
        "validation": validation,
        "novelty_audit": _novelty_audit(cases),
        "cases": cases,
        "bindings": {
            "preparer": file_binding(Path(__file__)),
            "corpus_helper": file_binding(CORPUS_HELPER),
            "retired_current_corpus": file_binding(RETIRED_CORPUS),
        },
        "quality_certified": False,
        "execution_authorized": False,
    }
    payload["calibration_sha256"] = canonical_sha256(payload)
    validate_payload(payload)
    return payload


def summarize_rows(payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the frozen calibration floor without dropping any hard cases."""

    validate_payload(payload)
    expected_counts = {
        (case["case_id"], case["layout_id"], case["semantic_pair_id"], variant):
            case["record_count"]
        for case in payload["cases"] for variant in VARIANTS
    }
    expected = list(expected_counts)
    if len(rows) != 144:
        raise CalibrationError("native calibration row count changed")
    indexed: dict[tuple[str, str, str, str], Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise CalibrationError("native calibration row is not an object")
        key = (
            str(row.get("case_id")), str(row.get("layout_id")),
            str(row.get("semantic_pair_id")), str(row.get("variant")),
        )
        if (
            key in indexed
            or key not in expected
            or row.get("record_count") != expected_counts.get(key)
            or not all(isinstance(row.get(field), bool) for field in (
                "exact_eos", "teacher_exact_eos", "greedy_exact_answer", "terminated"
            ))
            or row.get("exact_eos") is not (
                row.get("teacher_exact_eos")
                and row.get("greedy_exact_answer")
                and row.get("terminated")
            )
        ):
            raise CalibrationError("native calibration row identity or gate changed")
        indexed[key] = row
    if list(indexed) != expected:
        raise CalibrationError("native calibration row order or inventory changed")
    counts: dict[str, int] = {}
    strata: dict[str, dict[str, int]] = {}
    qualifying = []
    for layout in LAYOUTS:
        selected = [row for key, row in indexed.items() if key[1] == layout]
        counts[layout] = sum(row["exact_eos"] for row in selected)
        strata[layout] = {
            str(count): sum(row["exact_eos"] for row in selected if row["record_count"] == count)
            for count in ROW_COUNTS
        }
        if (
            counts[layout] >= 44
            and all(value >= 14 for value in strata[layout].values())
        ):
            qualifying.append(layout)
    order = {layout: index for index, layout in enumerate(LAYOUTS)}
    chosen = None
    if qualifying:
        chosen = sorted(
            qualifying,
            key=lambda layout: (-counts[layout], -min(strata[layout].values()), order[layout]),
        )[0]
    return {
        "schema": "native-comparison-calibration-summary/v1",
        "calibration_sha256": payload["calibration_sha256"],
        "rows": 144,
        "complete_inventory": True,
        "exact_eos_by_layout": counts,
        "exact_eos_by_layout_record_count": strata,
        "qualifying_layouts": qualifying,
        "selected_layout": chosen,
        "calibration_eligible": chosen is not None,
        "if_ineligible": None if chosen is not None else "stop_without_training",
        "fresh_full_cohort_native_preflight_required_before_training": True,
        "retired_cases_reused": False,
        "posthoc_rows_dropped": 0,
        "quality_certified": False,
        "execution_authorized": False,
        "routing_mechanism_tested": False,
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
        payload = json.loads(args.output.read_text())
        print(json.dumps(validate_payload(payload), sort_keys=True))
        return
    payload = build_payload()
    write_new(args.output, payload)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "calibration_sha256": payload["calibration_sha256"],
        **payload["validation"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
