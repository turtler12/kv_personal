from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import random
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


def modules():
    return load(DRIVER, "direct_map_selector_test"), load(
        BASE_TESTS, "cache_supervision_selector_fixture"
    )


def test_exact_base_equivalence_except_declared_schema() -> None:
    selector, fixtures = modules()
    value = fixtures.inventory()
    expected = selector._BASE.select(
        copy.deepcopy(value), exposed_articles=set(), exposed_cases=set()
    )
    actual = selector.select(
        copy.deepcopy(value), exposed_articles=set(), exposed_cases=set()
    )
    expected["schema"] = selector.OUTPUT_SCHEMA
    assert actual == expected
    assert len(actual["validation_ids"]) == 64
    assert len(set(actual["validation_ids"])) == 64
    assert len({row["article_sha256"] for row in actual["validation_cases"]}) == 64


def test_permuted_input_is_deterministic() -> None:
    selector, fixtures = modules()
    value = fixtures.inventory()
    shuffled = copy.deepcopy(value)
    random.Random(41).shuffle(shuffled["eligible_candidates"])
    shuffled = fixtures.rehash(shuffled["eligible_candidates"])
    first = selector.select(value, exposed_articles=set(), exposed_cases=set())
    second = selector.select(shuffled, exposed_articles=set(), exposed_cases=set())
    assert first == second


def test_exposure_outcome_and_insufficiency_remain_fatal() -> None:
    selector, fixtures = modules()
    value = fixtures.inventory()
    row = value["eligible_candidates"][0]
    with pytest.raises(selector.SelectionError):
        selector.select(
            value, exposed_articles={row["article_sha256"]}, exposed_cases=set()
        )
    hostile = copy.deepcopy(value)
    hostile["eligible_candidates"][0]["loss"] = 0.0
    hostile = fixtures.rehash(hostile["eligible_candidates"])
    with pytest.raises(selector.SelectionError):
        selector.select(hostile, exposed_articles=set(), exposed_cases=set())
    with pytest.raises(selector.SelectionError):
        selector.select(
            fixtures.inventory(per_group=7),
            exposed_articles=set(),
            exposed_cases=set(),
        )


def test_augmenting_path_greedy_trap_is_inherited() -> None:
    _selector, fixtures = modules()
    fixtures.test_augmenting_path_solves_greedy_trap()


def test_lineage_drift_stops_before_base_selector_executes(tmp_path: Path) -> None:
    selector, fixtures = modules()
    original = selector._IDENTITIES["contract"]
    selector._IDENTITIES["contract"] = (0, 0, 0, 0)
    called = False
    original_select = selector._BASE.select

    def sentinel(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("unreviewed selector executed")

    selector._BASE.select = sentinel
    try:
        with pytest.raises(selector.SelectionError, match="lineage changed"):
            selector.select(
                fixtures.inventory(), exposed_articles=set(), exposed_cases=set()
            )
    finally:
        selector._IDENTITIES["contract"] = original
        selector._BASE.select = original_select
    assert called is False
