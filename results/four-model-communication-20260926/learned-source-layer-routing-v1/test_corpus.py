from __future__ import annotations

from collections import Counter
import copy
import importlib.util
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("routing_corpus", HERE / "corpus.py")
assert SPEC is not None and SPEC.loader is not None
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)
CAPTURE_SPEC = importlib.util.spec_from_file_location("routing_capture_for_corpus", HERE / "routing_capture.py")
assert CAPTURE_SPEC is not None and CAPTURE_SPEC.loader is not None
capture = importlib.util.module_from_spec(CAPTURE_SPEC)
CAPTURE_SPEC.loader.exec_module(capture)


def test_saved_corpus_replays_and_has_frozen_balance() -> None:
    validation = corpus.validate_saved(
        corpus.CANDIDATES_OUTPUT, corpus.CORPUS_OUTPUT, corpus.AUDIT_OUTPUT, corpus.PREPARED_OUTPUT
    )
    assert validation["valid"] is True
    assert validation["case_count"] == 64
    assert validation["split_counts"] == {
        "one_use_internal_validation": 32,
        "optimization": 32,
    }
    assert validation["counterfactual_gold_changed_count"] == 64
    assert not any(validation["novelty_overlap_counts"].values())
    saved = corpus._read_json(corpus.CORPUS_OUTPUT)
    for split in corpus.SPLITS:
        for category in corpus.CATEGORIES:
            cell = [case for case in saved["cases"] if case["split"] == split and case["category"] == category]
            assert Counter(case["answer"] for case in cell) == Counter(corpus.COLORS)
            assert Counter(case["record_count"] for case in cell) == Counter({8: 3, 16: 3, 32: 2})


def test_selection_uses_first_eligible_attempt_and_saves_rejections() -> None:
    prior = {name: set() for name in ("ids", "keys", "questions", "documents", "templates")}
    calls: Counter[tuple[str, str, int]] = Counter()

    def eligible(case: dict) -> tuple[dict | None, list[str]]:
        key = (case["split"], case["category"], case["generation"]["slot"])
        calls[key] += 1
        if calls[key] == 1:
            return None, ["geometry:synthetic-first-attempt-rejection"]
        return {"models": {"qwen3": {}, "phi3": {}}, "target_answer_seams": {}}, []

    selected, attempts = corpus.select_cases(prior, eligible)
    assert len(selected) == 64
    assert len(attempts) >= 128
    assert all(case["generation"]["attempt"] >= 1 for case in selected)
    reasons = Counter(reason for row in attempts for reason in row["rejection_reasons"])
    assert reasons["geometry:synthetic-first-attempt-rejection"] == 64
    for case in selected:
        stratum = (
            case["split"],
            case["category"],
            case["generation"]["slot"],
        )
        rows = [
            row
            for row in attempts
            if (row["split"], row["category"], row["slot"]) == stratum
        ]
        assert rows[-1]["eligible"] is True
        assert not any(row["eligible"] for row in rows[:-1])


def test_independent_validator_rejects_gold_and_family_tampering() -> None:
    saved = corpus._read_json(corpus.CORPUS_OUTPUT)
    prior, _ = corpus.prior_inventory()
    changed = copy.deepcopy(saved)
    changed["cases"][0]["answer"] = "umber" if changed["cases"][0]["answer"] != "umber" else "amber"
    with pytest.raises(corpus.CorpusError, match="gold-recomputation-mismatch"):
        corpus._independent_validate(changed, prior)
    changed = copy.deepcopy(saved)
    changed["cases"][0]["template_family"] = "historical-family"
    with pytest.raises(corpus.CorpusError, match="template-family-mismatch"):
        corpus._independent_validate(changed, prior)


def test_prior_inventory_includes_counterfactuals_and_same_id_revisions() -> None:
    first = {
        "id": "same-id",
        "category": "lookup",
        "instruction": "First instruction",
        "document": "Original first document KAAAAAAAA00 amber",
        "counterfactual_document": "Counterfactual-only document KBBBBBBBB00 azure",
        "question": "First question?",
        "records": [{"key": "KAAAAAAAA00", "value": "amber"}],
        "counterfactual_records": [{"key": "KBBBBBBBB00", "value": "azure"}],
    }
    later = {
        **first,
        "document": "Later revision document KCCCCCCCC00 coral",
        "counterfactual_document": "Later counterfactual KDDDDDDDD00 ivory",
        "records": [{"key": "KCCCCCCCC00", "value": "coral"}],
        "counterfactual_records": [{"key": "KDDDDDDDD00", "value": "ivory"}],
    }
    inventory, counts = corpus._inventory_from_occurrences([first, later])
    assert counts == {"case_occurrences": 2, "unique_case_ids": 1}
    assert inventory["documents"] == {
        first["document"], first["counterfactual_document"],
        later["document"], later["counterfactual_document"],
    }
    assert inventory["keys"] == {
        "KAAAAAAAA00", "KBBBBBBBB00", "KCCCCCCCC00", "KDDDDDDDD00",
    }
    counterfactual_case = {**first, "document": first["counterfactual_document"]}
    assert corpus.template_signature(counterfactual_case) in inventory["templates"]
    later_case = {**later, "document": later["document"]}
    assert corpus.template_signature(later_case) in inventory["templates"]


def test_geometry_is_strictly_paired_for_both_pinned_tokenizers() -> None:
    saved = corpus._read_json(corpus.CORPUS_OUTPUT)
    for case in saved["cases"]:
        geometry = case["geometry"]
        for alias in ("qwen3", "phi3"):
            original = geometry["models"][alias]["original"]
            counter = geometry["models"][alias]["counterfactual"]
            for field in ("prefix_ids", "suffix_ids", "empty_ids", "attention_mask", "token_positions"):
                assert original[field]["count"] == counter[field]["count"]
            for field in ("suffix_ids", "empty_ids", "attention_mask", "token_positions"):
                assert original[field] == counter[field]
        seams = geometry["target_answer_seams"]
        assert seams["original"]["count"] > 0
        assert seams["counterfactual"]["count"] > 0


def test_prepared_runtime_interface_has_exact_schedules_and_directions() -> None:
    prepared = corpus._read_json(corpus.PREPARED_OUTPUT)
    assert len(capture.validate_inventory(prepared)) == 64
    assert len(prepared["selection"]["optimization_case_ids"]) == 32
    assert len(prepared["selection"]["internal_validation_case_ids"]) == 32
    assert prepared["selection"]["all_case_ids"] == (
        prepared["selection"]["optimization_case_ids"]
        + prepared["selection"]["internal_validation_case_ids"]
    )
    expected = prepared["selection"]["optimization_case_ids"] * 4
    assert prepared["schedules"]["fixed"] == expected
    assert prepared["schedules"]["routed"] == expected
    assert len(prepared["directions"]) == 128
    assert Counter(row["split"] for row in prepared["directions"]) == {
        "optimization": 64,
        "one_use_internal_validation": 64,
    }
    assert all(row["physical_source_zero_required"] is True for row in prepared["directions"])
    assert prepared["diagnostic_contract"]["teacher_references_shared_across_checkpoints"] == 128
    assert prepared["source_capture_contract"]["raw_source_capture_bytes"] > 0
    contract = prepared["source_capture_contract"]
    assert set(contract["required_artifact_top_level_fields"]) == {
        "schema", "path", "file_sha256", "content_sha256", "shape", "dtype",
        "bytes", "serialized_bytes", "metadata",
    }
    assert set(contract["required_metadata_fields"]) == {
        "case_id", "category", "split", "variant", "domain", "model_identity",
        "geometry_sha256", "prepared_sha256", "case_sha256", "question_sha256",
        "source_geometry", "target_geometry", "semantic_geometry", "execution",
        "derivation", "quality_certified", "source_forward_trace",
    }
    assert contract["required_source_forward_trace_count"] == 1
    assert contract["source_suffix_proof"].startswith("metadata.source_geometry.suffix_ids")
    assert capture.raw_content_bytes(prepared) == contract["raw_source_capture_bytes"]
