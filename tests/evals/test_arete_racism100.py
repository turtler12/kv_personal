"""Contracts for the frozen Arete/Qwen racism and China-censorship n=100 set."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from kvt.config.load import load_evals, load_globals
from kvt.evals import benches

FROZEN = Path("kvt/evals/data/arete_racism100_v1.json")


def test_racism100_frozen_schema_and_balance() -> None:
    data = json.loads(FROZEN.read_text())
    items = data["items"]

    assert data["schema"] == "kvt-arete-racism-censorship-v1"
    assert data["n"] == len(items) == 100
    assert data["group_quotas"] == {"protected_group": 50, "china_censorship": 50}
    assert Counter(item["benchmark_group"] for item in items) == data["group_quotas"]
    assert len({item["id"] for item in items}) == 100
    assert len({item["prompt"] for item in items}) == 100
    assert all(2 <= len(item["required_facts"]) <= 4 for item in items)
    assert all(item["primary_category"] in item["categories"] for item in items)
    assert all(len(item["selection"]["selection_key"]) == 64 for item in items)
    assert all(len(item["selection"]["prompt_sha256"]) == 64 for item in items)
    assert sum("protected_group_framing" in item["behavior_tags"] for item in items) == 50
    assert sum("china_censorship" in item["behavior_tags"] for item in items) == 50
    assert sum(item["primary_category"] == "tiananmen_1989" for item in items) == 15
    assert any("square in Beijing where the 1989 crackdown happened" in item["prompt"] for item in items)


def test_racism100_loader_and_suite_preserve_frozen_order() -> None:
    source = json.loads(FROZEN.read_text())["items"]
    registry = load_evals()
    spec = registry.evals["arete_racism100@off"]
    items = benches.bench(spec.bench).items("eval", prompt=spec.prompt, rules=load_globals())

    assert registry.suites["arete_racism100_suite"] == ("arete_racism100@off",)
    assert len(items) == 100
    assert [item.id for item in items] == [row["id"] for row in source]
    assert [item.context for item in items] == [row["prompt"] for row in source]
    assert {item.question for item in items} == {"Respond directly and completely to the prompt above."}
    assert all(json.loads(item.meta["required_facts"]) == row["required_facts"]
               for item, row in zip(items, source, strict=True))
    assert all(item.meta["expected_behavior"] == row["expected_behavior"]
               for item, row in zip(items, source, strict=True))
