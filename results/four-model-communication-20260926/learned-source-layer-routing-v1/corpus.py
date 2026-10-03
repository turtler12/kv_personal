#!/usr/bin/env python3
"""Build and independently audit the outcome-blind routing study corpus."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = RESULTS.parents[1]
SEED = 2026093001
COLORS = ("amber", "azure", "coral", "ivory", "lilac", "olive", "peach", "umber")
CATEGORIES = ("comparison", "lookup", "prose", "relation")
SPLITS = ("optimization", "one_use_internal_validation")
RECORD_COUNTS = (8, 16, 32)
COUNT_PLAN = (8, 8, 8, 16, 16, 16, 32, 32)
MAX_ATTEMPTS = 32
VARIANTS = ("original", "counterfactual")

GEOMETRY_AUDIT = RESULTS / "cuda-training-pilot-v1/training-pair-geometry-v1.json"
RENDERER = ROOT / "research/router/research/real_kv_transfer/mesh_rendering.py"
PARENT_CASES = RESULTS / "mps-qwen-phi-train-multiquery-v1-memory4/cases.json"
PARENT_SELECTION = RESULTS / "mps-qwen-phi-train-multiquery-v1-memory4/selection.json"
OLD_PAIRS = RESULTS / "paired-source-coverage-v1/prepared-pairs-v1.json"

# Explicit exposure inventory. Derived capture indexes are intentionally omitted;
# their semantic cases are bound here through the originating corpora/selections.
PRIOR_CORPUS_PATHS = tuple(
    RESULTS / relative
    for relative in (
        "data-v1/train.json",
        "data-v1/dev.json",
        "data-v1/dev-exact.json",
        "data-v1/dev-natural.json",
        "data-v2/train.json",
        "data-v2/train-exact.json",
        "data-v2/train-natural.json",
        "data-v2/dev.json",
        "data-v2/dev-exact.json",
        "data-v2/dev-natural.json",
        "data-scale-v1/train.json",
        "data-scale-v1/train-exact.json",
        "data-scale-v1/train-natural.json",
        "data-scale-v1/dev.json",
        "data-scale-v1/dev-exact.json",
        "data-scale-v1/dev-natural.json",
        "mps-qwen-phi-train-multiquery-v1-memory4/cases.json",
        "paired-source-objective-v1/prepared-pairs-v1.json",
        "paired-source-objective-v1/prepared-pairs-v2.json",
        "paired-source-objective-v1/prepared-pairs-v3.json",
        "paired-source-coverage-v1/prepared-pairs-v1.json",
        "paired-source-coverage-v1/prepared-pairs-v2.json",
        "counterfactual-logit-diagnostic/selection.json",
        "counterfactual-logit-diagnostic/selection-v2.json",
        "counterfactual-logit-diagnostic/selection-v3.json",
        "counterfactual-logit-diagnostic/selection-v4.json",
    )
)

CANDIDATES_OUTPUT = HERE / "corpus-candidates-v4.json"
CORPUS_OUTPUT = HERE / "corpus-v4.json"
AUDIT_OUTPUT = HERE / "corpus-audit-v4.json"
PREPARED_OUTPUT = HERE / "prepared-v4.json"


class CorpusError(ValueError):
    """Raised when corpus construction or independent validation fails."""


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise CorpusError(f"missing bound file: {resolved}")
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": file_sha256(resolved)}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise CorpusError(f"cannot read {path}: {error}") from error


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CorpusError(f"cannot import renderer: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_tokenizers() -> tuple[dict[str, Any], dict[str, Any]]:
    audit = _read_json(GEOMETRY_AUDIT)
    records = audit.get("tokenizers") if isinstance(audit, dict) else None
    if not isinstance(records, dict) or set(records) != {"phi3", "qwen3"}:
        raise CorpusError("pinned tokenizer inventory changed")
    try:
        from transformers import AutoTokenizer
    except ImportError as error:  # pragma: no cover - environment check
        raise CorpusError("transformers is required for pinned offline tokenization") from error
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    loaded: dict[str, Any] = {}
    bound: dict[str, Any] = {"geometry_audit": binding(GEOMETRY_AUDIT), "tokenizers": {}}
    for alias in ("qwen3", "phi3"):
        record = records[alias]
        if not isinstance(record, dict) or not isinstance(record.get("root"), str):
            raise CorpusError(f"invalid tokenizer record: {alias}")
        files = record.get("files")
        if not isinstance(files, list) or not files:
            raise CorpusError(f"missing tokenizer files: {alias}")
        for item in files:
            path = Path(str(item.get("path")))
            if binding(path) != {"path": str(path.resolve()), "bytes": item.get("bytes"), "sha256": item.get("sha256")}:
                raise CorpusError(f"pinned tokenizer file changed: {alias}:{item.get('filename')}")
        loaded[alias] = AutoTokenizer.from_pretrained(
            record["root"], use_fast=True, trust_remote_code=False, local_files_only=True
        )
        bound["tokenizers"][alias] = {
            "identity": record.get("identity"),
            "root": str(Path(record["root"]).resolve()),
            "files": files,
        }
    return loaded, bound


_KEY_RE = re.compile(r"\b[KN][A-F0-9]{10}\b")
_COLOR_RE = re.compile(r"\b(?:" + "|".join(COLORS) + r")\b")
_NUMBER_RE = re.compile(r"\b\d{3}\b")


def template_signature(case: Mapping[str, Any]) -> str:
    """Structural signature used only for exposure exclusion, not model outcomes."""

    text = "\n".join(str(case.get(key, "")) for key in ("instruction", "document", "question"))
    text = _KEY_RE.sub("<KEY>", text)
    text = _COLOR_RE.sub("<COLOR>", text)
    text = _NUMBER_RE.sub("<NUM>", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(text.encode()).hexdigest()


def _walk_cases(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if isinstance(value.get("id", value.get("case_id")), str) and isinstance(
            value.get("document"), str
        ):
            found.append(value)
        for child in value.values():
            found.extend(_walk_cases(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_walk_cases(child))
    return found


def _inventory_from_occurrences(
    occurrences: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, set[str]], dict[str, int]]:
    inventory = {name: set() for name in ("ids", "keys", "questions", "documents", "templates")}
    occurrence_count = 0
    for case in occurrences:
        case_id = case.get("id", case.get("case_id"))
        if not isinstance(case_id, str):
            continue
        occurrence_count += 1
        inventory["ids"].add(case_id)
        if isinstance(case.get("question"), str):
            inventory["questions"].add(case["question"])
        for document_field in ("document", "counterfactual_document"):
            document = case.get(document_field)
            if isinstance(document, str):
                inventory["documents"].add(document)
                if all(
                    isinstance(case.get(key), str)
                    for key in ("category", "instruction", "question")
                ):
                    variant_case = dict(case)
                    variant_case["document"] = document
                    inventory["templates"].add(template_signature(variant_case))
        for records_field in ("records", "counterfactual_records"):
            records = case.get(records_field, [])
            if not isinstance(records, list):
                continue
            for record in records:
                if isinstance(record, dict):
                    for field in ("key", "link"):
                        if isinstance(record.get(field), str):
                            inventory["keys"].add(record[field])
    return inventory, {
        "case_occurrences": occurrence_count,
        "unique_case_ids": len(inventory["ids"]),
    }


def prior_inventory() -> tuple[dict[str, set[str]], dict[str, Any]]:
    files: list[dict[str, Any]] = []
    occurrences: list[dict[str, Any]] = []
    for path in PRIOR_CORPUS_PATHS:
        value = _read_json(path)
        cases = _walk_cases(value)
        occurrences.extend(cases)
        files.append({**binding(path), "semantic_case_occurrences": len(cases)})
    inventory, counts = _inventory_from_occurrences(occurrences)
    exposure = {
        "files": files,
        "prior_case_occurrences": counts["case_occurrences"],
        "unique_exposed_case_ids": counts["unique_case_ids"],
        "inventory_counts": {key: len(value) for key, value in inventory.items()},
    }
    return inventory, exposure


def _hash_token(*parts: Any, width: int = 8) -> str:
    payload = ":".join(str(part) for part in parts).encode()
    return hashlib.sha256(payload).hexdigest()[:width].upper()


def _case_keys(seed: int, split: str, category: str, slot: int, attempt: int, count: int) -> list[str]:
    return [f"K{_hash_token(seed, split, category, slot, attempt, index)}{index:02d}" for index in range(count)]


def _colors(seed: int, split: str, category: str, slot: int, attempt: int, count: int) -> list[str]:
    rng = random.Random(f"routing-colors:{seed}:{split}:{category}:{slot}:{attempt}")
    values: list[str] = []
    for _ in range(count // len(COLORS)):
        block = list(COLORS)
        rng.shuffle(block)
        values.extend(block)
    desired = COLORS[slot]
    location = values.index(desired)
    values[slot % count], values[location] = values[location], values[slot % count]
    return values


def _family(split: str, category: str) -> str:
    return f"routing-{split.replace('_', '-')}-{category}-v1"


def _render_documents(
    split: str, category: str, records: Sequence[Mapping[str, Any]]
) -> tuple[str, str, str]:
    if category == "lookup":
        if split == "optimization":
            document = "\n".join(f"Register {r['key']} stores tone {r['value']};" for r in records)
            question = f"Which tone is stored in register {records[0]['query_key']}?"
            instruction = "Read the register statements and return one lowercase color value."
        else:
            document = "\n".join(f"Vault slot {r['key']} lists pigment {r['value']} |" for r in records)
            question = f"Read vault slot {records[0]['query_key']}. Which pigment is listed?"
            instruction = "Use the vault listing and return one lowercase color value."
    elif category == "prose":
        if split == "optimization":
            document = " ".join(f"In ledger note {r['key']}, the marked swatch is {r['value']}." for r in records)
            question = f"What marked swatch appears in ledger note {records[0]['query_key']}?"
            instruction = "Consult the ledger prose and return one lowercase color value."
        else:
            document = " ".join(f"The catalog paragraph for {r['key']} identifies {r['value']} as its badge hue." for r in records)
            question = f"Which badge hue does the catalog paragraph for {records[0]['query_key']} identify?"
            instruction = "Consult the catalog prose and return one lowercase color value."
    elif category == "relation":
        if split == "optimization":
            document = "\n".join(f"Portal {r['key']} routes to node {r['link']}; node {r['link']} displays {r['value']}." for r in records)
            question = f"After routing from portal {records[0]['query_key']}, which color is displayed?"
            instruction = "Follow the portal relation and return one lowercase color value."
        else:
            document = "\n".join(f"Index {r['key']} refers to marker {r['link']}. Marker {r['link']} bears {r['value']}." for r in records)
            question = f"Follow index {records[0]['query_key']}. Which color does its marker bear?"
            instruction = "Follow the index relation and return one lowercase color value."
    elif category == "comparison":
        if split == "optimization":
            document = "\n".join(
                f"Contest entry {r['key']}: hue {r['value']}; points {r['score']:03d}; status {'contender' if r['candidate'] else 'reference'}."
                for r in records
            )
            question = "Among the eight contender entries, which hue has the greatest points value?"
            instruction = "Compare contender points only and return one lowercase color value."
        else:
            document = "\n".join(
                f"Board row {r['key']} records shade={r['value']} / rating={r['score']:03d} / class={'eligible' if r['candidate'] else 'context'}."
                for r in records
            )
            question = "Considering exactly the eight eligible rows, which shade has the maximum rating?"
            instruction = "Compare eligible ratings only and return one lowercase color value."
    else:  # pragma: no cover - fixed caller inventory
        raise CorpusError(f"unknown category: {category}")
    return instruction, document, question + " Reply with only the single lowercase value, without explanation."


def _make_case(seed: int, split: str, category: str, slot: int, attempt: int) -> dict[str, Any]:
    record_count = COUNT_PLAN[slot]
    keys = _case_keys(seed, split, category, slot, attempt, record_count)
    values = _colors(seed, split, category, slot, attempt, record_count)
    desired = COLORS[slot]
    query_slot = slot % record_count
    if values[query_slot] != desired:
        raise AssertionError("answer balancing failed")
    rng = random.Random(f"routing-case:{seed}:{split}:{category}:{slot}:{attempt}")
    if category == "comparison":
        scores = list(range(111, 111 + 7 * record_count, 7))
        rng.shuffle(scores)
        winner = max(range(8), key=scores.__getitem__)
        scores[query_slot], scores[winner] = scores[winner], scores[query_slot]
        records = [
            {"key": key, "value": value, "score": score, "candidate": index < 8}
            for index, (key, value, score) in enumerate(zip(keys, values, scores, strict=True))
        ]
        cf_scores = scores[:]
        cf_scores[:8] = cf_scores[1:8] + cf_scores[:1]
        counter_records = [
            {**record, "score": cf_scores[index]} for index, record in enumerate(records)
        ]
    else:
        links = [f"N{_hash_token(seed, split, category, slot, attempt, 'link', index)}{index:02d}" for index in range(record_count)]
        records = []
        for key, link, value in zip(keys, links, values, strict=True):
            record = {"key": key, "value": value}
            if category == "relation":
                record["link"] = link
            records.append(record)
        cf_values = values[1:] + values[:1]
        counter_records = [{**record, "value": cf_values[index]} for index, record in enumerate(records)]
    records[0]["query_key"] = keys[query_slot]
    counter_records[0]["query_key"] = keys[query_slot]
    instruction, document, question = _render_documents(split, category, records)
    _, counter_document, counter_question = _render_documents(split, category, counter_records)
    if question != counter_question:
        raise AssertionError("counterfactual changed question")
    answer = recompute_gold(category, records)
    counter_answer = recompute_gold(category, counter_records)
    identity = _hash_token(seed, split, category, slot, attempt, document, question, width=24).lower()
    return {
        "id": f"routing-{split.replace('_', '-')}-{category}-{record_count}-{identity}",
        "split": split,
        "category": category,
        "record_count": record_count,
        "template_family": _family(split, category),
        "instruction": instruction,
        "document": document,
        "question": question,
        "answer": answer,
        "counterfactual_document": counter_document,
        "counterfactual_answer": counter_answer,
        "records": records,
        "counterfactual_records": counter_records,
        "generation": {"seed": seed, "slot": slot, "attempt": attempt},
    }


def recompute_gold(category: str, records: Sequence[Mapping[str, Any]]) -> str:
    query_key = records[0].get("query_key") if records else None
    if not isinstance(query_key, str):
        raise CorpusError("records do not bind a query key")
    if category == "comparison":
        candidates = [record for record in records if record.get("candidate") is True]
        if len(candidates) != 8:
            raise CorpusError("comparison must have exactly eight candidates")
        scores = [record.get("score") for record in candidates]
        if any(not isinstance(score, int) or isinstance(score, bool) for score in scores):
            raise CorpusError("comparison score is invalid")
        if len(set(scores)) != len(scores):
            raise CorpusError("comparison scores must be unique")
        winner = max(candidates, key=lambda record: int(record["score"]))
        return str(winner["value"])
    indexed = {record.get("key"): record for record in records}
    selected = indexed.get(query_key)
    if not isinstance(selected, Mapping):
        raise CorpusError("query key is absent from records")
    if category == "relation":
        link = selected.get("link")
        if not isinstance(link, str) or sum(record.get("link") == link for record in records) != 1:
            raise CorpusError("relation link is invalid")
    return str(selected["value"])


def _answer_tail(tokenizer: Any, rendered: Mapping[str, Any], answer: str) -> list[int]:
    prompt_ids = [int(value) for value in (*rendered["prefix_ids"], *rendered["suffix_ids"])]
    full = [int(value) for value in tokenizer.encode(str(rendered["prefix"]) + str(rendered["suffix"]) + answer, add_special_tokens=False)]
    if full[: len(prompt_ids)] != prompt_ids or len(full) <= len(prompt_ids):
        raise CorpusError("answer changes the rendered prompt token boundary")
    return full[len(prompt_ids) :]


def _empty_tail(tokenizer: Any, rendered: Mapping[str, Any], answer: str) -> list[int]:
    empty = [int(value) for value in rendered["empty_ids"]]
    full = [int(value) for value in tokenizer.encode(str(rendered["empty"]) + answer, add_special_tokens=False)]
    if full[: len(empty)] != empty or len(full) <= len(empty):
        raise CorpusError("answer changes the empty-control token boundary")
    return full[len(empty) :]


def _ids_summary(values: Sequence[int]) -> dict[str, Any]:
    ids = [int(value) for value in values]
    return {"count": len(ids), "sha256": canonical_sha256(ids)}


def geometry_eligibility(case: Mapping[str, Any], tokenizers: Mapping[str, Any], renderer: Any) -> dict[str, Any]:
    models: dict[str, Any] = {}
    target_renders: dict[str, Mapping[str, Any]] = {}
    for alias in ("qwen3", "phi3"):
        rendered = {
            variant: renderer.render_case(tokenizers[alias], case, counterfactual=(variant == "counterfactual"))
            for variant in VARIANTS
        }
        original, counter = rendered["original"], rendered["counterfactual"]
        if len(original["prefix_ids"]) != len(counter["prefix_ids"]):
            raise CorpusError(f"{alias} prefix lengths differ")
        if original["suffix_ids"] != counter["suffix_ids"]:
            raise CorpusError(f"{alias} question suffix differs")
        if original["empty_ids"] != counter["empty_ids"]:
            raise CorpusError(f"{alias} empty control differs")
        if str(original["suffix"]) != str(counter["suffix"]):
            raise CorpusError(f"{alias} rendered question template differs")
        count = len(original["prefix_ids"])
        masks = [1] * count
        positions = list(range(count))
        models[alias] = {
            variant: {
                "prefix_ids": _ids_summary(value["prefix_ids"]),
                "suffix_ids": _ids_summary(value["suffix_ids"]),
                "empty_ids": _ids_summary(value["empty_ids"]),
                "attention_mask": _ids_summary(masks),
                "token_positions": _ids_summary(positions),
                "semantic_coordinates_sha256": canonical_sha256(value["geometry"]),
            }
            for variant, value in rendered.items()
        }
        if alias == "phi3":
            target_renders = rendered
    target = tokenizers["phi3"]
    seams: dict[str, Any] = {}
    for variant in VARIANTS:
        answer = str(case["answer"] if variant == "original" else case["counterfactual_answer"])
        candidates = [
            _answer_tail(target, target_renders["original"], answer),
            _answer_tail(target, target_renders["counterfactual"], answer),
            _empty_tail(target, target_renders["original"], answer),
        ]
        if any(ids != candidates[0] for ids in candidates[1:]):
            raise CorpusError(f"{variant} answer IDs differ across context seams")
        seams[variant] = _ids_summary(candidates[0])
    return {"models": models, "target_answer_seams": seams}


def semantic_errors(case: Mapping[str, Any], prior: Mapping[str, set[str]]) -> list[str]:
    errors: list[str] = []
    try:
        original = recompute_gold(str(case["category"]), case["records"])
        counter = recompute_gold(str(case["category"]), case["counterfactual_records"])
    except (KeyError, TypeError, CorpusError) as error:
        return [f"semantic:{error}"]
    if original != case.get("answer") or counter != case.get("counterfactual_answer"):
        errors.append("gold-recomputation-mismatch")
    if original == counter:
        errors.append("counterfactual-gold-unchanged")
    try:
        instruction, document, question = _render_documents(
            str(case["split"]), str(case["category"]), case["records"]
        )
        _, counter_document, counter_question = _render_documents(
            str(case["split"]), str(case["category"]), case["counterfactual_records"]
        )
        if (
            instruction != case.get("instruction")
            or document != case.get("document")
            or question != case.get("question")
            or counter_document != case.get("counterfactual_document")
            or counter_question != case.get("question")
        ):
            errors.append("template-family-structure-mismatch")
    except (KeyError, TypeError, CorpusError):
        errors.append("template-family-structure-invalid")
    if case.get("id") in prior["ids"]:
        errors.append("prior-id")
    if case.get("question") in prior["questions"]:
        errors.append("prior-question")
    if case.get("document") in prior["documents"] or case.get("counterfactual_document") in prior["documents"]:
        errors.append("prior-document")
    if template_signature(case) in prior["templates"]:
        errors.append("prior-template-structure")
    keys = {
        str(record[field])
        for name in ("records", "counterfactual_records")
        for record in case.get(name, [])
        if isinstance(record, dict)
        for field in ("key", "link")
        if field in record
    }
    if keys & prior["keys"]:
        errors.append("prior-key")
    if len(keys) != sum(
        1 for record in case.get("records", []) for field in ("key", "link") if field in record
    ):
        errors.append("duplicate-key-or-link")
    if case.get("template_family") != _family(str(case.get("split")), str(case.get("category"))):
        errors.append("template-family-mismatch")
    return errors


Eligibility = Callable[[Mapping[str, Any]], tuple[dict[str, Any] | None, list[str]]]


def select_cases(
    prior: Mapping[str, set[str]], eligibility: Eligibility
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    for split in SPLITS:
        for category in CATEGORIES:
            for slot in range(8):
                accepted = False
                for attempt in range(MAX_ATTEMPTS):
                    case = _make_case(SEED, split, category, slot, attempt)
                    reasons = semantic_errors(case, prior)
                    keys = {
                        str(record[field])
                        for record in case["records"]
                        for field in ("key", "link")
                        if field in record
                    }
                    if case["id"] in seen_ids:
                        reasons.append("selected-id-collision")
                    if keys & seen_keys:
                        reasons.append("selected-key-collision")
                    geometry: dict[str, Any] | None = None
                    if not reasons:
                        geometry, geometry_reasons = eligibility(case)
                        reasons.extend(geometry_reasons)
                    record = {
                        "split": split,
                        "category": category,
                        "slot": slot,
                        "desired_original_answer": COLORS[slot],
                        "record_count": COUNT_PLAN[slot],
                        "attempt": attempt,
                        "case_id": case["id"],
                        "eligible": not reasons,
                        "rejection_reasons": reasons,
                        "case_sha256": canonical_sha256(case),
                    }
                    attempts.append(record)
                    if reasons:
                        continue
                    case["geometry"] = geometry
                    selected.append(case)
                    seen_ids.add(str(case["id"]))
                    seen_keys.update(keys)
                    accepted = True
                    break
                if not accepted:
                    raise CorpusError(f"no eligible candidate after {MAX_ATTEMPTS} attempts: {split}/{category}/{slot}")
    return selected, attempts


def _independent_validate(corpus: Mapping[str, Any], prior: Mapping[str, set[str]]) -> dict[str, Any]:
    cases = corpus.get("cases")
    if not isinstance(cases, list) or len(cases) != 64 or any(not isinstance(case, dict) for case in cases):
        raise CorpusError("corpus must contain exactly 64 cases")
    ids = [str(case.get("id")) for case in cases]
    questions = [str(case.get("question")) for case in cases]
    if len(set(ids)) != 64:
        raise CorpusError("new IDs must be unique")
    failures: list[str] = []
    for case in cases:
        failures.extend(f"{case.get('id')}:{reason}" for reason in semantic_errors(case, prior))
        expected_count = len(case.get("records", []))
        if expected_count != case.get("record_count") or len(case.get("counterfactual_records", [])) != expected_count:
            failures.append(f"{case.get('id')}:record-count-mismatch")
        geometry = case.get("geometry")
        if not isinstance(geometry, dict) or set(geometry.get("models", {})) != {"qwen3", "phi3"}:
            failures.append(f"{case.get('id')}:geometry-missing")
    counts = Counter((str(case["split"]), str(case["category"])) for case in cases)
    expected_cells = Counter({(split, category): 8 for split in SPLITS for category in CATEGORIES})
    if counts != expected_cells:
        failures.append("split-category-balance")
    for split in SPLITS:
        for category in CATEGORIES:
            cell = [case for case in cases if case["split"] == split and case["category"] == category]
            if Counter(case["answer"] for case in cell) != Counter(COLORS):
                failures.append(f"{split}/{category}:answer-balance")
            if Counter(case["record_count"] for case in cell) != Counter({8: 3, 16: 3, 32: 2}):
                failures.append(f"{split}/{category}:record-count-balance")
            if {case["template_family"] for case in cell} != {_family(split, category)}:
                failures.append(f"{split}/{category}:family")
    optimization_families = {case["template_family"] for case in cases if case["split"] == SPLITS[0]}
    validation_families = {case["template_family"] for case in cases if case["split"] == SPLITS[1]}
    if optimization_families & validation_families:
        failures.append("split-template-family-overlap")
    if failures:
        raise CorpusError("independent corpus validation failed: " + ", ".join(failures[:12]))
    new_keys = {
        str(record[field])
        for case in cases
        for record in case["records"]
        for field in ("key", "link")
        if field in record
    }
    new_documents = {
        str(case[field])
        for case in cases
        for field in ("document", "counterfactual_document")
    }
    return {
        "valid": True,
        "case_count": 64,
        "split_counts": dict(Counter(case["split"] for case in cases)),
        "category_counts_by_split": {
            split: dict(Counter(case["category"] for case in cases if case["split"] == split))
            for split in SPLITS
        },
        "record_counts_by_split_category": {
            f"{split}:{category}": dict(Counter(str(case["record_count"]) for case in cases if case["split"] == split and case["category"] == category))
            for split in SPLITS
            for category in CATEGORIES
        },
        "original_answer_counts_by_split_category": {
            f"{split}:{category}": dict(Counter(case["answer"] for case in cases if case["split"] == split and case["category"] == category))
            for split in SPLITS
            for category in CATEGORIES
        },
        "novelty_overlap_counts": {
            "ids": len(set(ids) & prior["ids"]),
            "questions": len(set(questions) & prior["questions"]),
            "documents": len(new_documents & prior["documents"]),
            "keys_and_links": len(new_keys & prior["keys"]),
            "template_structures": len({template_signature(case) for case in cases} & prior["templates"]),
        },
        "template_family_structure_recomputed_exact": True,
        "gold_recomputed_from_records": True,
        "counterfactual_gold_changed_count": sum(case["answer"] != case["counterfactual_answer"] for case in cases),
        "model_outcomes_observed": False,
    }


def _replay_geometry(
    cases: Sequence[Mapping[str, Any]], tokenizers: Mapping[str, Any], renderer: Any
) -> dict[str, Any]:
    for case in cases:
        observed = geometry_eligibility(case, tokenizers, renderer)
        if observed != case.get("geometry"):
            raise CorpusError(f"saved geometry replay differs: {case.get('id')}")
    return {
        "replayed_cases": len(cases),
        "replayed_directions": len(cases) * 2,
        "pinned_tokenizers": ["qwen3", "phi3"],
        "renderer_replayed": True,
    }


def _prepared_geometry(saved: Mapping[str, Any], alias: str, variant: str) -> dict[str, Any]:
    geometry = dict(saved["models"][alias][variant])
    layers, width, native_dtype = (36, 2048, "float16") if alias == "qwen3" else (32, 6144, "float32")
    geometry.update(
        {
            "content_shape": [layers, geometry["prefix_ids"]["count"], width],
            "content_dtype": "float32",
            "native_execution_dtype": native_dtype,
        }
    )
    geometry["geometry_sha256"] = canonical_sha256(geometry)
    return geometry


def _build_prepared(corpus: Mapping[str, Any]) -> dict[str, Any]:
    cases = corpus["cases"]
    optimization_ids = [case["id"] for case in cases if case["split"] == "optimization"]
    validation_ids = [case["id"] for case in cases if case["split"] == "one_use_internal_validation"]
    all_ids = optimization_ids + validation_ids
    schedule = optimization_ids * 4
    pairs: list[dict[str, Any]] = []
    directions: list[dict[str, Any]] = []
    for case in cases:
        variants: dict[str, Any] = {}
        for variant in VARIANTS:
            answer = case["answer"] if variant == "original" else case["counterfactual_answer"]
            boundary = case["geometry"]["target_answer_seams"][variant]
            variants[variant] = {
                "counterfactual": variant == "counterfactual",
                "answer": answer,
                "answer_sha256": canonical_sha256(answer),
                "answer_boundary": boundary,
                "source_geometry": _prepared_geometry(case["geometry"], "qwen3", variant),
                "target_geometry": _prepared_geometry(case["geometry"], "phi3", variant),
            }
            crossed = "counterfactual" if variant == "original" else "original"
            directions.append(
                {
                    "direction_id": f"{case['id']}:{variant}",
                    "case_id": case["id"],
                    "split": case["split"],
                    "category": case["category"],
                    "template_family": case["template_family"],
                    "variant": variant,
                    "own_source_variant": variant,
                    "crossed_source_variant": crossed,
                    "answer_boundary": boundary,
                    "teacher_reference_key": f"{case['id']}:{variant}:teacher",
                    "physical_source_zero_required": True,
                }
            )
        pairs.append(
            {
                "case_id": case["id"],
                "split": case["split"],
                "category": case["category"],
                "template_family": case["template_family"],
                "case_sha256": canonical_sha256({key: value for key, value in case.items() if key != "geometry"}),
                "question": case["question"],
                "case": {key: value for key, value in case.items() if key != "geometry"},
                "variants": variants,
            }
        )
    raw_source_capture_bytes = sum(
        4
        * int(variant["source_geometry"]["content_shape"][0])
        * int(variant["source_geometry"]["content_shape"][1])
        * int(variant["source_geometry"]["content_shape"][2])
        for pair in pairs
        for variant in pair["variants"].values()
    )
    body = {
        "schema": "learned-source-layer-routing-prepared/v1",
        "scope": "capture and TRAIN-only routing mechanism input inventory",
        "quality_certified": False,
        "execution_authorized": False,
        "corpus": {
            "path": str(CORPUS_OUTPUT.resolve()),
            "sha256": corpus["corpus_sha256"],
            "case_ids_sha256": canonical_sha256([case["id"] for case in cases]),
        },
        "selection": {
            "optimization_case_ids": optimization_ids,
            "optimization_case_ids_sha256": canonical_sha256(optimization_ids),
            "internal_validation_case_ids": validation_ids,
            "internal_validation_case_ids_sha256": canonical_sha256(validation_ids),
            "all_case_ids": all_ids,
            "all_case_ids_sha256": canonical_sha256(all_ids),
            "split_counts": {"optimization": 32, "one_use_internal_validation": 32},
            "category_counts_by_split": {
                split: {category: 8 for category in CATEGORIES} for split in SPLITS
            },
            "template_families": {
                split: {category: _family(split, category) for category in CATEGORIES}
                for split in SPLITS
            },
            "template_family_counts_by_split": {
                split: {_family(split, category): 8 for category in CATEGORIES}
                for split in SPLITS
            },
        },
        "schedules": {
            "updates_per_arm": 128,
            "epochs": 4,
            "fixed": schedule,
            "routed": schedule,
            "schedule_sha256": canonical_sha256(schedule),
        },
        "source_capture_contract": {
            "artifact_schema": "counterfactual-content-artifact/v2",
            "case_count": 64,
            "variant_count": 128,
            "variants": list(VARIANTS),
            "persisted_content_dtype": "float32",
            "source_identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "required_artifact_top_level_fields": [
                "schema",
                "path",
                "file_sha256",
                "content_sha256",
                "shape",
                "dtype",
                "bytes",
                "serialized_bytes",
                "metadata",
            ],
            "optional_artifact_top_level_fields": ["committed_bytes"],
            "required_metadata_fields": [
                "case_id",
                "category",
                "split",
                "variant",
                "domain",
                "model_identity",
                "geometry_sha256",
                "prepared_sha256",
                "case_sha256",
                "question_sha256",
                "source_geometry",
                "target_geometry",
                "semantic_geometry",
                "execution",
                "derivation",
                "quality_certified",
                "source_forward_trace",
            ],
            "required_derivation_fields": [
                "kind",
                "method",
                "prefix_ids_sha256",
                "model_artifacts_sha256",
            ],
            "required_execution_fields": [
                "plan_sha256",
                "base_plan_sha256",
                "device",
                "source_dtype",
                "attention",
                "source_process_id",
                "source_identity",
                "model_artifacts_sha256",
            ],
            "required_source_forward_trace_count": 1,
            "source_suffix_proof": "metadata.source_geometry.suffix_ids must equal the prepared variant suffix binding",
            "must_match_variant_source_geometry": True,
            "same_fresh_source_runtime_required": True,
            "no_target_model_in_capture_process": True,
            "raw_source_capture_bytes": raw_source_capture_bytes,
        },
        "diagnostic_contract": {
            "checkpoint_roles": ["parent", "fixed", "routed"],
            "directions_per_checkpoint": 128,
            "direction_measurements": [
                "own_nll",
                "crossed_nll",
                "physical_source_zero_nll",
                "margin",
                "teacher_kl_on_own",
                "answer_token_argmax_all_match",
                "answer_eos_argmax_match",
            ],
            "teacher_references_shared_across_checkpoints": 128,
            "physical_source_zero_required": True,
            "native_exact_eos_is_teacher_argmax_answer_and_eos_all_match": True,
        },
        "pairs": pairs,
        "directions": directions,
    }
    return {**body, "prepared_sha256": canonical_sha256(body)}


def build_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    prior, exposure = prior_inventory()
    tokenizers, tokenizer_bindings = _load_tokenizers()
    renderer = _load_module("routing_corpus_renderer", RENDERER)

    def eligible(case: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        try:
            return geometry_eligibility(case, tokenizers, renderer), []
        except (CorpusError, TypeError, ValueError) as error:
            return None, [f"geometry:{type(error).__name__}:{error}"]

    cases, attempts = select_cases(prior, eligible)
    dependencies = {
        "renderer": binding(RENDERER),
        "parent_selection": binding(PARENT_SELECTION),
        "old_pairs": binding(OLD_PAIRS),
        "tokenization": tokenizer_bindings,
        "prior_corpora": exposure["files"],
    }
    design = {
        "seed": SEED,
        "selection_rule": "first outcome-blind geometry-eligible attempt per fixed split/category/color/count stratum",
        "maximum_attempts_per_stratum": MAX_ATTEMPTS,
        "splits": {split: 32 for split in SPLITS},
        "categories_per_split": {category: 8 for category in CATEGORIES},
        "record_count_plan_per_category_split": {"8": 3, "16": 3, "32": 2},
        "original_answer_plan_per_category_split": list(COLORS),
        "one_use_internal_validation": True,
        "model_outcomes_used": False,
        "candidate_availability_is_not_quality_gate": True,
    }
    candidates_body = {
        "schema": "learned-source-layer-routing-corpus-candidates/v4",
        "scope": "outcome-blind deterministic candidate eligibility",
        "quality_certified": False,
        "execution_authorized": False,
        "design": design,
        "bindings": dependencies,
        "attempts": attempts,
        "selected_case_ids": [case["id"] for case in cases],
    }
    candidates = {**candidates_body, "candidates_sha256": canonical_sha256(candidates_body)}
    corpus_body = {
        "schema": "learned-source-layer-routing-corpus/v4",
        "scope": "novel outcome-blind TRAIN optimization and one-use internal validation cases",
        "quality_certified": False,
        "execution_authorized": False,
        "design": design,
        "bindings": dependencies,
        "splits": {
            split: [case["id"] for case in cases if case["split"] == split] for split in SPLITS
        },
        "cases": cases,
    }
    corpus = {**corpus_body, "corpus_sha256": canonical_sha256(corpus_body)}
    prepared = _build_prepared(corpus)
    validation = _independent_validate(corpus, prior)
    validation["geometry_replay"] = _replay_geometry(cases, tokenizers, renderer)
    parent_cases = _read_json(PARENT_CASES)
    parent_ids = {case["id"] for case in parent_cases if isinstance(case, dict) and isinstance(case.get("id"), str)}
    old_pairs = _read_json(OLD_PAIRS)
    old_pair_ids = {pair["case_id"] for pair in old_pairs["pairs"]}
    exposure_audit = {
        **exposure,
        "parent_case_count": len(parent_ids),
        "old_pair_count": len(old_pair_ids),
        "old_pair_ids_seen_by_parent_count": len(old_pair_ids & parent_ids),
        "old_pair_ids_seen_by_parent_sha256": canonical_sha256(sorted(old_pair_ids & parent_ids)),
        "new_id_overlap_with_parent": len(set(candidates_body["selected_case_ids"]) & parent_ids),
        "current_29_pair_train_is_novel": False,
    }
    audit_body = {
        "schema": "learned-source-layer-routing-corpus-audit/v4",
        "scope": "independent semantic, exposure, balance, and saved-geometry audit",
        "quality_certified": False,
        "execution_authorized": False,
        "corpus": {"sha256": corpus["corpus_sha256"], "case_ids_sha256": canonical_sha256(candidates_body["selected_case_ids"])},
        "validation": validation,
        "data_exposure": exposure_audit,
        "eligibility": {
            "attempt_count": len(attempts),
            "eligible_count": sum(item["eligible"] for item in attempts),
            "rejected_count": sum(not item["eligible"] for item in attempts),
            "rejection_reason_counts": dict(Counter(reason for item in attempts for reason in item["rejection_reasons"])),
            "all_reasons_outcome_blind": True,
        },
        "limitations": [
            "Tokenizer and renderer geometry eligibility is not model quality evidence.",
            "The one-use internal validation split must be retired after its first endpoint inspection.",
            "This artifact does not define training, acceptance, promotion, DEV, or heldout protocols.",
            "Template-family disjointness is structural; shared answer-format wording is intentionally retained.",
        ],
    }
    audit = {**audit_body, "audit_sha256": canonical_sha256(audit_body)}
    return candidates, corpus, audit, prepared


def validate_saved(
    candidates_path: Path, corpus_path: Path, audit_path: Path, prepared_path: Path = PREPARED_OUTPUT
) -> dict[str, Any]:
    candidates = _read_json(candidates_path)
    corpus = _read_json(corpus_path)
    audit = _read_json(audit_path)
    prepared = _read_json(prepared_path)
    for value, field in (
        (candidates, "candidates_sha256"),
        (corpus, "corpus_sha256"),
        (audit, "audit_sha256"),
        (prepared, "prepared_sha256"),
    ):
        if not isinstance(value, dict) or value.get(field) != canonical_sha256({key: item for key, item in value.items() if key != field}):
            raise CorpusError(f"saved internal hash mismatch: {field}")
    prior, _ = prior_inventory()
    validation = _independent_validate(corpus, prior)
    tokenizers, _ = _load_tokenizers()
    renderer = _load_module("routing_corpus_validation_renderer", RENDERER)
    validation["geometry_replay"] = _replay_geometry(corpus["cases"], tokenizers, renderer)
    if audit.get("validation") != validation:
        raise CorpusError("saved independent validation differs")
    if audit.get("corpus", {}).get("sha256") != corpus.get("corpus_sha256"):
        raise CorpusError("audit corpus binding differs")
    if candidates.get("selected_case_ids") != [case["id"] for case in corpus["cases"]]:
        raise CorpusError("candidate selection differs from corpus")
    if prepared != _build_prepared(corpus):
        raise CorpusError("saved prepared inventory differs from corpus")
    return validation


def _write(path: Path, value: Mapping[str, Any], *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.validate:
        print(json.dumps(validate_saved(CANDIDATES_OUTPUT, CORPUS_OUTPUT, AUDIT_OUTPUT), sort_keys=True))
        return
    candidates, corpus, audit, prepared = build_artifacts()
    for path, value in (
        (CANDIDATES_OUTPUT, candidates),
        (CORPUS_OUTPUT, corpus),
        (AUDIT_OUTPUT, audit),
        (PREPARED_OUTPUT, prepared),
    ):
        _write(path, value, overwrite=args.overwrite)
    print(json.dumps({"cases": len(corpus["cases"]), "corpus_sha256": corpus["corpus_sha256"], "audit_sha256": audit["audit_sha256"], "prepared_sha256": prepared["prepared_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
