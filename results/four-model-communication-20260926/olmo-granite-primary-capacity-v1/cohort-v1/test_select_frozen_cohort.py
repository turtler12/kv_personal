from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "primary_capacity_selector", HERE / "select_frozen_cohort.py"
)
assert SPEC is not None and SPEC.loader is not None
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


def candidate(
    bucket: str,
    stratum: str,
    index: int,
    *,
    article: str | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    article_id = article or selector.canonical([bucket, stratum, index])
    return {
        "id": case_id or f"wikitext-dev-{article_id[:24]}",
        "article_sha256": article_id,
        "corpus_revision": "0123456789abcdef",
        "source_file_sha256": {"train.parquet": "f" * 64},
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {"granite": {"prefix_tokens": 64 + index}},
        "document": f"prefix geometry {bucket} {index}",
        "document_sha256": selector.canonical([bucket, article_id, index]),
        "continuation": " continuation",
        "continuation_sha256": selector.canonical(["continuation", article_id]),
        "audit_only_eligible_candidate": True,
    }


def inventory(per_group: int = 10) -> dict[str, Any]:
    rows = [
        candidate(bucket, stratum, index)
        for bucket in selector.BUCKETS
        for stratum in selector.STRATA
        for index in range(per_group)
    ]
    return rehash(rows)


def rehash(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "split": "dev",
        "study_split": "candidate_validation",
        "eligible_candidates": rows,
        "eligible_case_ids_sha256": selector.canonical([row["id"] for row in rows]),
        "eligible_inventory_sha256": selector.canonical(rows),
        "selection_performed": False,
    }


def run(value: dict[str, Any]) -> dict[str, Any]:
    return selector.select(value, exposed_articles=set(), exposed_cases=set())


def test_exact_quotas_order_and_different_article_donors() -> None:
    result = run(inventory())
    assert result["schema"] == "olmo-granite-primary-capacity-selected-cohort/v1"
    assert result["selection_seed"] == 2026100501
    assert result["runtime_seed"] == 2026100222
    assert len(result["validation_cases"]) == len(result["validation_ids"]) == 64
    assert len(set(result["validation_ids"])) == 64
    assert len({row["article_sha256"] for row in result["validation_cases"]}) == 64
    assert result["validation_order_sha256"] == selector.canonical(
        result["validation_ids"]
    )
    for bucket in selector.BUCKETS:
        bucket_rows = [
            row for row in result["validation_cases"] if row["prefix_bucket"] == bucket
        ]
        assert len(bucket_rows) == 32
        for stratum in selector.STRATA:
            group = [
                row
                for row in bucket_rows
                if row["granite_prefix_quantile_stratum"] == stratum
            ]
            assert len(group) == 8
            assert group == sorted(
                group, key=lambda row: (selector.order_hash(row["id"]), row["id"])
            )
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % 32]
            assert result["wrong_source_ids"][row["id"]] == donor["id"]
            assert row["article_sha256"] != donor["article_sha256"]
    assert len(result["wrong_source_evidence"]) == 64
    assert all(result[key] is False for key in selector.FLAGS)
    assert all(
        "audit_only_eligible_candidate" not in row for row in result["validation_cases"]
    )


def test_permuted_inventory_is_deterministic_and_input_is_not_mutated() -> None:
    value = inventory()
    before = deepcopy(value)
    expected = run(value)
    assert value == before
    reversed_value = rehash(list(reversed(value["eligible_candidates"])))
    assert run(reversed_value) == expected


def test_coherent_cross_bucket_alias_is_allowed_but_selected_once() -> None:
    value = inventory()
    rows = value["eligible_candidates"]
    left = next(row for row in rows if row["prefix_bucket"] == selector.BUCKETS[0])
    right = next(row for row in rows if row["prefix_bucket"] == selector.BUCKETS[1])
    for field in (
        "id",
        "article_sha256",
        "corpus_revision",
        "source_file_sha256",
        "split",
        "study_split",
    ):
        right[field] = left[field]
    assert right["document_sha256"] != left["document_sha256"]
    result = run(rehash(rows))
    assert result["validation_ids"].count(left["id"]) <= 1
    assert (
        sum(
            row["article_sha256"] == left["article_sha256"]
            for row in result["validation_cases"]
        )
        <= 1
    )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("article_sha256", "e" * 64),
        ("corpus_revision", "different-revision"),
        ("source_file_sha256", {"train.parquet": "e" * 64}),
        ("split", "train"),
        ("study_split", "training"),
    ],
)
def test_incoherent_cross_bucket_alias_is_fatal(field: str, replacement: Any) -> None:
    value = inventory()
    rows = value["eligible_candidates"]
    left = next(row for row in rows if row["prefix_bucket"] == selector.BUCKETS[0])
    right = next(row for row in rows if row["prefix_bucket"] == selector.BUCKETS[1])
    for identity_field in (
        "id",
        "article_sha256",
        "corpus_revision",
        "source_file_sha256",
        "split",
        "study_split",
    ):
        right[identity_field] = left[identity_field]
    right[field] = replacement
    with pytest.raises(selector.SelectionError):
        run(rehash(rows))


def test_same_article_under_different_ids_is_fatal() -> None:
    value = inventory()
    rows = value["eligible_candidates"]
    left = next(row for row in rows if row["prefix_bucket"] == selector.BUCKETS[0])
    right = next(row for row in rows if row["prefix_bucket"] == selector.BUCKETS[1])
    right["article_sha256"] = left["article_sha256"]
    assert right["id"] != left["id"]
    with pytest.raises(selector.SelectionError, match="different case IDs"):
        run(rehash(rows))


def test_same_bucket_duplicate_is_fatal() -> None:
    value = inventory()
    rows = value["eligible_candidates"]
    rows[1]["id"] = rows[0]["id"]
    with pytest.raises(selector.SelectionError, match="within DEV bucket"):
        run(rehash(rows))


def test_any_recorded_exposure_in_accepted_inventory_is_fatal() -> None:
    value = inventory()
    row = value["eligible_candidates"][-1]
    with pytest.raises(selector.SelectionError, match="recorded exposure"):
        selector.select(
            value,
            exposed_articles={row["article_sha256"]},
            exposed_cases=set(),
        )
    with pytest.raises(selector.SelectionError, match="recorded exposure"):
        selector.select(value, exposed_articles=set(), exposed_cases={row["id"]})


@pytest.mark.parametrize(
    "field", ["loss", "kl", "logits", "correctness", "tensor_path"]
)
def test_outcome_or_tensor_field_is_fatal(field: str) -> None:
    value = inventory()
    value["eligible_candidates"][0][field] = 0.0
    with pytest.raises(selector.SelectionError, match="outcome-blind"):
        run(rehash(value["eligible_candidates"]))


def test_inventory_digest_tamper_is_fatal() -> None:
    value = inventory()
    value["eligible_inventory_sha256"] = "0" * 64
    with pytest.raises(selector.SelectionError, match="inventory contract"):
        run(value)


def test_insufficient_stratum_fails_without_fallback() -> None:
    value = inventory(per_group=8)
    rows = value["eligible_candidates"]
    rows.pop(0)
    with pytest.raises(selector.SelectionError, match="insufficient globally"):
        run(rehash(rows))


def test_augmenting_matching_solves_a_deterministic_greedy_trap() -> None:
    bucket_a, bucket_b = selector.BUCKETS
    stratum = selector.STRATA[0]
    pool = [candidate(bucket_a, stratum, index) for index in range(16)]
    ordered = sorted(pool, key=lambda row: (selector.order_hash(row["id"]), row["id"]))
    shared, alternatives = ordered[:8], ordered[8:]
    rows = [*shared, *alternatives]
    for index, source in enumerate(shared):
        alias = candidate(
            bucket_b,
            stratum,
            index,
            article=source["article_sha256"],
            case_id=source["id"],
        )
        rows.append(alias)
    for bucket in selector.BUCKETS:
        for other_stratum in selector.STRATA:
            if (bucket, other_stratum) in {(bucket_a, stratum), (bucket_b, stratum)}:
                continue
            rows.extend(candidate(bucket, other_stratum, index) for index in range(8))

    naive_used: set[str] = set()
    naive_a = [row for row in ordered if row["article_sha256"] not in naive_used][:8]
    naive_used.update(row["article_sha256"] for row in naive_a)
    naive_b = [
        row
        for row in rows
        if row["prefix_bucket"] == bucket_b
        and row["granite_prefix_quantile_stratum"] == stratum
        and row["article_sha256"] not in naive_used
    ]
    assert len(naive_a) == 8 and naive_b == []

    result = run(rehash(rows))
    selected_a = [
        row
        for row in result["validation_cases"]
        if row["prefix_bucket"] == bucket_a
        and row["granite_prefix_quantile_stratum"] == stratum
    ]
    selected_b = [
        row
        for row in result["validation_cases"]
        if row["prefix_bucket"] == bucket_b
        and row["granite_prefix_quantile_stratum"] == stratum
    ]
    assert {row["article_sha256"] for row in selected_a} == {
        row["article_sha256"] for row in alternatives
    }
    assert {row["article_sha256"] for row in selected_b} == {
        row["article_sha256"] for row in shared
    }
