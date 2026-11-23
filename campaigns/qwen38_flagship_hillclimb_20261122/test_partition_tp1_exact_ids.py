from __future__ import annotations

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.partition_tp1_exact_ids import PartitionError, partition


def _lock() -> dict:
    return {"schema_version": 2, "selection": {"kind": "pair_items_of"}, "evals": {
        "eval": {"items": [{"id": "b"}, {"id": "a"}, {"id": "c"}]},
    }}


def _plan(ids: list[tuple[str, int]], *, key: str = "key") -> dict:
    return {"eval_id": "eval", "arm_label": "map:arm", "result_key": key, "step": "step",
            "pipeline": "pipeline", "chunks": [
                {"index": i, "ids": [item_id], "count": 1, "max_tokens": tokens}
                for i, (item_id, tokens) in enumerate(ids)
            ]}


def test_partition_is_lock_ordered_and_preserves_identity() -> None:
    high = {"cells": [{"eval_id": "eval", "arm": "map:arm", "provider": "runpod",
                       "result": "/x/key.jsonl", "result_key": "key", "missing_ids": ["a", "b", "c"]}]}
    feasible, blocked = partition(high, {"cells": []}, _lock(), [_plan([("a", 9), ("b", 3), ("c", 11)])], 10)
    assert feasible["id_count"] == 2
    assert feasible["cells"][0]["items"] == [{"id": "b", "tokens": 3}, {"id": "a", "tokens": 9}]
    assert blocked["cells"][0]["items"] == [{"id": "c", "tokens": 11}]
    assert feasible["cells"][0]["provider"] == "runpod"
    assert feasible["cells"][0]["result_key"] == "key"


def test_partition_selects_all_mrcr_retries() -> None:
    retry = {"cells": [
        {"eval_id": "parity_mrcr200@off", "arm": "map:arm", "provider": "runpod", "base": "/x/key.jsonl",
         "result_key": "key", "pipeline": "pipeline", "step_key": "step", "retry_pending_ids": ["a"]},
        {"eval_id": "parity_mrcr200@off", "arm": "native:receiver", "provider": "runpod",
         "base": "/x/other.jsonl", "result_key": "other", "pipeline": "pipeline",
         "step_key": "native-step", "retry_pending_ids": ["b"]},
    ]}
    lock = {"schema_version": 2, "selection": {"kind": "pair_items_of"}, "evals": {
        "parity_mrcr200@off": {"items": [{"id": "a"}, {"id": "b"}]},
    }}
    feasible, _ = partition(
        {"cells": []}, retry, lock,
        [
            _plan([("a", 5)]) | {"eval_id": "parity_mrcr200@off", "retry_ids": ["a"]},
            _plan([("b", 7)], key="other")
            | {"eval_id": "parity_mrcr200@off", "step": "native-step", "retry_ids": ["b"]},
        ],
        10,
    )
    assert feasible["cell_count"] == 2
    assert [cell["arm"] for cell in feasible["cells"]] == ["map:arm", "native:receiver"]


def test_partition_rejects_non_singleton_or_changed_identity() -> None:
    high = {"cells": [{"eval_id": "eval", "arm": "map:arm", "result_key": "key", "missing_ids": ["a", "b"]}]}
    bad = _plan([("a", 1), ("b", 2)], key="changed")
    with pytest.raises(PartitionError):
        partition(high, {"cells": []}, _lock(), [bad], 10)
