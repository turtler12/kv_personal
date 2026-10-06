from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selector = load(HERE / "select_frozen_cohort.py", "cache_supervision_selector_test")
kernel = selector._KERNEL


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
        "document_sha256": selector.canonical([bucket, article_id, index]),
        "continuation_sha256": selector.canonical(["continuation", article_id]),
        "audit_only_eligible_candidate": True,
    }


def rehash(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "split": "dev",
        "study_split": "candidate_validation",
        "eligible_candidates": rows,
        "eligible_case_ids_sha256": selector.canonical([row["id"] for row in rows]),
        "eligible_inventory_sha256": selector.canonical(rows),
        "selection_performed": False,
    }


def inventory(per_group: int = 10) -> dict[str, Any]:
    return rehash(
        [
            candidate(bucket, stratum, index)
            for bucket in selector.BUCKETS
            for stratum in selector.STRATA
            for index in range(per_group)
        ]
    )


def run(value: dict[str, Any]) -> dict[str, Any]:
    return selector.select(value, exposed_articles=set(), exposed_cases=set())


def test_exact_kernel_equivalence_except_declared_schema() -> None:
    value = inventory()
    expected = kernel.select(value, exposed_articles=set(), exposed_cases=set())
    actual = run(value)
    assert actual.pop("schema") == selector.OUTPUT_SCHEMA
    assert expected.pop("schema") == "qwen-granite-latent-capacity-selected-cohort/v1"
    assert actual == expected
    assert len(actual["validation_ids"]) == 64
    assert len(set(actual["wrong_source_ids"].values())) == 64


def test_permuted_inventory_is_deterministic_and_input_unchanged() -> None:
    value = inventory()
    before = deepcopy(value)
    expected = run(value)
    assert value == before
    assert run(rehash(list(reversed(value["eligible_candidates"])))) == expected


def test_exposure_and_outcome_fields_remain_fatal() -> None:
    value = inventory()
    row = value["eligible_candidates"][0]
    with pytest.raises(selector.SelectionError, match="recorded exposure"):
        selector.select(
            value, exposed_articles={row["article_sha256"]}, exposed_cases=set()
        )
    value["eligible_candidates"][0]["loss"] = 0.0
    with pytest.raises(selector.SelectionError, match="outcome-blind"):
        run(rehash(value["eligible_candidates"]))


def test_insufficient_stratum_has_no_fallback() -> None:
    value = inventory(per_group=8)
    value["eligible_candidates"].pop(0)
    with pytest.raises(selector.SelectionError, match="insufficient globally"):
        run(rehash(value["eligible_candidates"]))


def test_augmenting_path_solves_greedy_trap() -> None:
    bucket_a, bucket_b = selector.BUCKETS
    stratum = selector.STRATA[0]
    pool = [candidate(bucket_a, stratum, index) for index in range(16)]
    ordered = sorted(pool, key=lambda row: (selector.order_hash(row["id"]), row["id"]))
    shared, alternatives = ordered[:8], ordered[8:]
    rows = [*shared, *alternatives]
    rows.extend(
        candidate(
            bucket_b,
            stratum,
            index,
            article=source["article_sha256"],
            case_id=source["id"],
        )
        for index, source in enumerate(shared)
    )
    for bucket in selector.BUCKETS:
        for other in selector.STRATA:
            if (bucket, other) not in {(bucket_a, stratum), (bucket_b, stratum)}:
                rows.extend(candidate(bucket, other, index) for index in range(8))
    result = run(rehash(rows))
    selected_a = {
        row["article_sha256"]
        for row in result["validation_cases"]
        if row["prefix_bucket"] == bucket_a
        and row["granite_prefix_quantile_stratum"] == stratum
    }
    assert selected_a == {row["article_sha256"] for row in alternatives}


def test_lineage_drift_rejected_before_unreviewed_execution(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    changed = tmp_path / "kernel.py"
    changed.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('bad')\n"
    )
    _raw, binding, _identity = selector._read_regular(changed)
    assert binding["sha256"] != selector.EXPECTED["kernel"][2]
    with pytest.raises(selector.SelectionError, match="lineage changed"):
        expected = selector.EXPECTED["kernel"]
        selector.EXPECTED["kernel"] = (changed, binding["bytes"], expected[2])
        try:
            selector._snapshot()
        finally:
            selector.EXPECTED["kernel"] = expected
    assert not marker.exists()
