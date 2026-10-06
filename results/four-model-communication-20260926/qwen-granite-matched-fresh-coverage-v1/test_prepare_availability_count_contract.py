from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "matched_fresh_count_contract", HERE / "prepare_availability_count_contract.py"
)
assert SPEC is not None and SPEC.loader is not None
count_contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(count_contract)


PROVENANCE = (
    (
        "learned-source-layer-routing-v1/corpus-audit-v4.json",
        "learned-source-layer-routing-corpus-audit/v4",
        "unique_exposed_case_ids",
        2260,
    ),
    (
        "native-comparison-calibration-v1/calibration-v1.json",
        "native-comparison-calibration/v1",
        "unique_prior_case_ids",
        2324,
    ),
    (
        "native-roster-preflight-v1/cases-v1.json",
        "four-model-native-roster-preflight-data/v1",
        "unique_prior_case_ids",
        2396,
    ),
    (
        "learned-source-layer-routing-v1/data-capture-independent-review-v1.json",
        "learned-source-layer-routing-data-capture-review/v1",
        "prior_unique_case_ids",
        2260,
    ),
    (
        "multiquery-memory4-step1536-review.json",
        "mesh-interim-development-review/v1",
        "identical_case_ids",
        384,
    ),
    (
        "natural-distillation-pilot-v1/launch-readiness-v1.json",
        "natural-distillation-pilot-independent-launch-readiness/v1",
        "training_ids",
        128,
    ),
    (
        "natural-distillation-pilot-v1/launch-readiness-v1.json",
        "natural-distillation-pilot-independent-launch-readiness/v1",
        "validation_ids",
        32,
    ),
)


def nested_value(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = nested_value(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = nested_value(child, key)
            if found is not None:
                return found
    return None


@pytest.mark.parametrize("relative,schema,key,expected", PROVENANCE)
def test_only_documented_historical_nonnegative_counts_are_ignored(
    relative: str, schema: str, key: str, expected: int
) -> None:
    path = count_contract.BASE.RESULTS / relative
    value = json.loads(path.read_text())
    assert value["schema"] == schema
    assert nested_value(value, key) == expected
    articles, cases = count_contract.identities(value)
    assert isinstance(articles, set)
    assert isinstance(cases, set)
    assert str(expected) not in cases


@pytest.mark.parametrize("bad", [-1, True, "2260", None, {}])
def test_documented_count_requires_exact_nonnegative_integer(bad: Any) -> None:
    value = {
        "schema": "learned-source-layer-routing-corpus-audit/v4",
        "exposure": {"unique_exposed_case_ids": bad},
    }
    with pytest.raises(count_contract.AuditError, match="ambiguous case identity list"):
        count_contract.identities(value)


def test_unknown_schema_or_unknown_count_name_remains_ambiguous() -> None:
    with pytest.raises(count_contract.AuditError, match="unique_exposed_case_ids"):
        count_contract.identities(
            {"schema": "unknown/v1", "unique_exposed_case_ids": 1}
        )


@pytest.mark.parametrize("schema", sorted({item[0] for item in count_contract.NONNEGATIVE_ARTICLE_COUNT_FIELDS}))
def test_exact_registry_article_identity_counts_are_not_identities(schema: str) -> None:
    assert count_contract.identities({"schema": schema, "article_identities": 64}) == (
        set(),
        set(),
    )
    with pytest.raises(count_contract.AuditError, match="article identity list"):
        count_contract.identities({"schema": schema, "article_identities": -1})
    with pytest.raises(count_contract.AuditError, match="another_case_ids"):
        count_contract.identities(
            {
                "schema": "learned-source-layer-routing-corpus-audit/v4",
                "another_case_ids": 1,
            }
        )


def test_real_ids_are_still_collected_while_count_is_ignored() -> None:
    value = {
        "schema": "learned-source-layer-routing-corpus-audit/v4",
        "unique_exposed_case_ids": 2,
        "case_ids": ["case-a", "case-b"],
        "article_sha256s": ["a" * 64, "b" * 64],
    }
    articles, cases = count_contract.identities(value)
    assert articles == {"a" * 64, "b" * 64}
    assert cases == {"case-a", "case-b"}


def test_exact_grouped_case_map_unions_every_id_and_binds_provenance() -> None:
    expected = {"wikitext-train-ca15696364a5ca41a975a63b"}
    for path in count_contract.GROUPED_ID_PROVENANCE:
        value = json.loads(path.read_text())
        _articles, cases = count_contract.identities(value)
        assert expected <= cases


@pytest.mark.parametrize(
    "bad",
    [None, {}, [], {"": ["case-a"]}, {"arm": []}, {"arm": [""]}, {"arm": [1]}],
)
def test_grouped_case_map_rejects_missing_empty_or_nonstring_values(bad: Any) -> None:
    value = {
        "schema": "natural-objective-ablation-descriptive-comparison/v1",
        "original_strict_parity_failure_case_ids": bad,
    }
    with pytest.raises(count_contract.AuditError, match="grouped case identity map"):
        count_contract.identities(value)


def test_original_failure_and_reviewed_lineage_are_exactly_bound() -> None:
    observed = count_contract.validate_retry_lineage()
    assert set(observed) == {
        "prepare_availability.py",
        "test_prepare_availability.py",
        "availability-code-review-v1.json",
        "PLAN.md",
        "IDENTITY-EXTRACTION-CLARIFICATION.md",
        "availability-audit-failure-v1.json",
        "grouped-case-id-provenance-1.json",
        "grouped-case-id-provenance-2.json",
    }
    assert observed["availability-audit-failure-v1.json"]["sha256"] == (
        count_contract.ORIGINAL_FAILURE_SHA256
    )


def test_lineage_semantics_use_same_bytes_as_hash_during_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_raw = count_contract.ORIGINAL_FAILURE.read_bytes()
    replacement_raw = original_raw.replace(b'"AuditError"', b'"BaditError"')
    assert len(replacement_raw) == len(original_raw)
    target = tmp_path / "availability-audit-failure-v1.json"
    target.write_bytes(original_raw)
    monkeypatch.setattr(count_contract, "ORIGINAL_FAILURE", target)
    real_read = count_contract.read_exact
    reads = 0

    def replace_after_snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        nonlocal reads
        snapshot = real_read(path)
        if path == target:
            reads += 1
            replacement = tmp_path / "replacement.json"
            replacement.write_bytes(replacement_raw)
            os.replace(replacement, target)
        return snapshot

    monkeypatch.setattr(count_contract, "read_exact", replace_after_snapshot)
    observed = count_contract.validate_retry_lineage()
    assert reads == 1
    assert observed["availability-audit-failure-v1.json"]["sha256"] == (
        count_contract.ORIGINAL_FAILURE_SHA256
    )
    assert b'"BaditError"' in target.read_bytes()


def test_full_current_exposure_parser_preflight_stops_before_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        count_contract.BASE,
        "enumerate_candidates",
        lambda _validated: pytest.fail("candidate enumeration must not run in preflight"),
    )
    articles, cases, inputs, audit_only = count_contract.exposure_inventory()
    assert articles
    assert cases
    assert inputs
    assert isinstance(audit_only, list)


def test_jsonl_uses_same_strict_count_contract(tmp_path: Path) -> None:
    path = tmp_path / "counts.jsonl"
    raw = b'{' + (
        b'"schema":"unknown/v1","unique_exposed_case_ids":1'
    ) + b'}\n'
    with pytest.raises(count_contract.AuditError, match="unique_exposed_case_ids"):
        count_contract.identities_from_raw(path, raw)
