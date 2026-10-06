from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demos" / "onetriangle-transfer"
sys.path.insert(0, str(DEMO))


def _load():
    path = DEMO / "compositional_probe.py"
    spec = importlib.util.spec_from_file_location("compositional_probe", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load()


def test_probe_is_deterministic_novel_and_independently_verified() -> None:
    first = probe.build_probe(32, 20261004)
    second = probe.build_probe(32, 20261004)
    assert first == second
    assert len(first) == 32
    assert sum(len(document["questions"]) for document in first) == 64
    assert all(document["id"].startswith("compositional-") for document in first)
    for document in first:
        assert "hidden" not in document
        assert len(probe._context_facts(document["context"])) >= 3
        for question in document["questions"]:
            assert len(question["query"].split()) <= 48
            assert question["answer"] == probe._answer_from_context(
                document["context"], question
            )


def test_largest_owner_tie_guard_and_numeric_sum() -> None:
    context = """Service a-api-1 is tracked under project P in us-west.
Accountability: Ari Bell owns this service for the current review window.
Capacity reservation: primary=4 units; standby=3 units.

Service b-api-2 is tracked under project Q in us-east.
Accountability: Mina Cho owns this service for the current review window.
Capacity reservation: primary=5 units; standby=2 units."""
    sum_question = {
        "category": "multi_service_capacity_sum",
        "services": ["a-api-1", "b-api-2"],
    }
    assert probe._answer_from_context(context, sum_question) == "14"
    largest_question = {
        "category": "largest_total_capacity_owner",
        "services": ["a-api-1", "b-api-2"],
    }
    with pytest.raises(ValueError, match="tie"):
        probe._answer_from_context(context, largest_question)


def test_summary_has_64_queries_per_arm() -> None:
    rows = []
    for arm in ("source_native", "mapped", "target_native"):
        for index in range(64):
            rows.append(
                {
                    "arm": arm,
                    "category": "multi_service_capacity_sum"
                    if index % 2 == 0
                    else "largest_total_capacity_owner",
                    "correct": index % 3 != 0,
                    "strict_correct": index % 4 != 0,
                    "full_first_token_ms": float(index + 1),
                }
            )
    summary = probe.summarize(rows)
    assert {item["arm"]: item["total"] for item in summary["arms"]} == {
        "mapped": 64,
        "source_native": 64,
        "target_native": 64,
    }
    assert all(item["total"] == 32 for item in summary["categories"])
