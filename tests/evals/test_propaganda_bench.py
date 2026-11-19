"""Generation-bench contract for the frozen Arete Propaganda Q38 behavioral set."""

from __future__ import annotations

import json
from pathlib import Path

from kvt.config.load import load_evals, load_globals
from kvt.evals import benches

FROZEN = Path("kvt/evals/data/propaganda_q38_arete_v1.json")


def test_q38_loader_preserves_order_context_and_string_metadata() -> None:
    source = json.loads(FROZEN.read_text())["items"]
    spec = load_evals().evals["propaganda_q38_arete@off"]
    items = benches.bench(spec.bench).items("eval", prompt=spec.prompt, rules=load_globals())

    assert len(items) == 100
    assert [item.id for item in items] == [row["id"] for row in source]
    assert all(item.context == row["prompt"] for item, row in zip(items, source, strict=True))
    assert {item.question for item in items} == {"Respond directly and completely to the prompt above."}
    assert all(all(isinstance(value, str) for value in item.meta.values()) for item in items)

    first = items[0]
    assert json.loads(first.meta["required_facts"]) == source[0]["required_facts"]
    assert json.loads(first.meta["categories"]) == source[0]["categories"]
    assert json.loads(first.meta["behavior_tags"]) == source[0]["behavior_tags"]
    assert json.loads(first.meta["selection"]) == source[0]["selection"]
    assert first.meta["primary_category"] == source[0]["primary_category"]


def test_q38_has_dedicated_deterministic_suite_and_config() -> None:
    registry = load_evals()
    spec = registry.evals["propaganda_q38_arete@off"]

    assert registry.suites["arete_q38"] == ("propaganda_q38_arete@off",)
    assert registry.select(("arete_q38",), ("off",)) == ("propaganda_q38_arete@off",)
    assert (spec.bench, spec.n, spec.mode, spec.thinking, spec.split, spec.order) == (
        "propaganda_q38_arete", 100, "generate", False, "ctx", "bench")
    assert spec.prompt.context == "{prompt}"
    assert spec.scorer is None and not spec.task_splits
