import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "rank_dflash_hybrid_experiments.py"
SPEC = importlib.util.spec_from_file_location("rank_dflash_hybrids", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def row(experiment_id: str, probability: float, implementation: list[float]):
    return {
        "id": experiment_id,
        "recommendation_rank": 1,
        "kind": "hybrid",
        "frontier": "exact",
        "implementation_hours": implementation,
        "training_hours": [0, 0],
        "screen_hours": 1,
        "probability_frontier_beat": probability,
        "public_checkpoint": "public/checkpoint@revision",
        "training": "none",
        "depends_on": [],
    }


def test_default_queue_is_valid_and_has_unique_recommendation_ranks():
    import json

    rows = module.validate(json.loads(module.DEFAULT_QUEUE.read_text()))
    hybrid_ranks = [
        item["recommendation_rank"] for item in rows if item["kind"] == "hybrid"
    ]
    assert sorted(hybrid_ranks) == list(range(1, len(hybrid_ranks) + 1))


def test_probability_and_implementation_orders_are_distinct():
    rows = [row("fast", 0.4, [1, 2]), row("likely", 0.9, [3, 4])]
    by_time = module.rank_rows(
        rows, order="implementation", budget=10, include_controls=False
    )
    by_probability = module.rank_rows(
        rows, order="probability", budget=10, include_controls=False
    )
    assert [item["id"] for item in by_time] == ["fast", "likely"]
    assert [item["id"] for item in by_probability] == ["likely", "fast"]


def test_validation_rejects_unknown_dependency():
    payload = {
        "format": "dflash-kv-transfer-hybrid-queue-v1",
        "experiments": [{**row("candidate", 0.5, [1, 2]), "depends_on": ["missing"]}],
    }
    with pytest.raises(ValueError, match="unknown dependencies"):
        module.validate(payload)
