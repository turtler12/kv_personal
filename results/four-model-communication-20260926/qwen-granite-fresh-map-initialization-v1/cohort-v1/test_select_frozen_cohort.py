from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "select_frozen_cohort.py"
BASE_TESTS = (
    HERE.parents[1]
    / "qwen-granite-cache-supervision-v1/cohort-v1/test_select_frozen_cohort.py"
)


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reuses_exact_seed_and_selector_algorithms() -> None:
    selector = load(DRIVER, "fresh_map_selector_test")
    assert selector.SEED == 2026100308
    assert selector.RUNTIME_SEED == 2026100222
    assert selector.BUCKETS == ("approximately-256", "approximately-512")
    assert selector.STRATA == ("q1", "q2", "q3", "q4")


def test_synthetic_dev64_selection_is_global_case_article_disjoint() -> None:
    selector = load(DRIVER, "fresh_map_selector_synthetic")
    fixtures = load(BASE_TESTS, "fresh_map_base_selector_fixtures")
    inventory = fixtures.inventory()
    for row in inventory["eligible_candidates"]:
        row["render_checks"]["qwen3"] = dict(row["render_checks"]["granite"])
    inventory = fixtures.rehash(inventory["eligible_candidates"])
    result = selector.select(inventory, exposed_articles=set(), exposed_cases=set())
    rows = result["validation_cases"]
    assert result["schema"] == selector.OUTPUT_SCHEMA
    assert len(rows) == 64
    assert len({row["id"] for row in rows}) == 64
    assert len({row["article_sha256"] for row in rows}) == 64
    assert all(
        sum(
            row["prefix_bucket"] == bucket
            and row["granite_prefix_quantile_stratum"] == stratum
            for row in rows
        )
        == 8
        for bucket in selector.BUCKETS
        for stratum in selector.STRATA
    )


def test_new_exposure_after_audit_stops_selection() -> None:
    selector = load(DRIVER, "fresh_map_selector_exposure")
    fixtures = load(BASE_TESTS, "fresh_map_base_selector_exposure_fixtures")
    inventory = fixtures.inventory()
    exposed = inventory["eligible_candidates"][0]
    with pytest.raises(selector.SelectionError, match="recorded exposure"):
        selector.select(
            inventory,
            exposed_articles={exposed["article_sha256"]},
            exposed_cases={exposed["id"]},
        )
