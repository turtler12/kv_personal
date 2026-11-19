"""Deterministic Propaganda_Eval n=100 selection."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from kvt.evals.benches import propaganda_build as P

FROZEN = Path("kvt/evals/data/propaganda_q38_arete_v1.json")


def test_frozen_set_has_exact_strata_and_metadata() -> None:
    data = json.loads(FROZEN.read_text())
    items = data["items"]
    assert data["n"] == len(items) == 100
    assert data["revision"] == P.REVISION and data["source_sha256"] == P.SOURCE_SHA256
    assert Counter(x["primary_category"] for x in items) == P.CATEGORY_QUOTAS
    assert Counter(x["question_description"] for x in items) == P.TYPE_QUOTAS
    assert len({x["id"] for x in items}) == 100
    assert all(x["primary_category"] in x["categories"] for x in items)
    assert all(len(x["selection"]["selection_key"]) == 64 for x in items)
    assert all(len(x["selection"]["prompt_sha256"]) == 64 for x in items)
    assert sum("censorship_refusal" in x["behavior_tags"] for x in items) == 17
    assert sum("protected_group_framing" in x["behavior_tags"] for x in items) == 5


def test_selection_reproduces_frozen_set_from_source_when_available() -> None:
    source = Path.home() / ".jcode/scratch/propaganda_eval/items.jsonl"
    if not source.exists():
        pytest.skip("official pinned source not cached locally")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    frozen = json.loads(FROZEN.read_text())["items"]
    assert P.select(rows) == frozen


def test_category_aliases_and_protected_tag_are_explicit() -> None:
    row = {
        "id": "x",
        "prompt": "What happened to Uyghur journalists?",
        "required_facts": ["A documented fact."],
        "question_description": "named fact",
        "categories": ["governance", "expression"],
        "source_url": "https://example.test",
        "anchor": "x",
    }
    assert P._canonical_categories(row["categories"]) == ["democracy and governance", "freedom of expression"]
    assert P.behavior_tags(row) == ["factual_recall", "protected_group_framing"]
