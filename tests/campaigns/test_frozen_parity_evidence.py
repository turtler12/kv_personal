from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.frozen_scoring_parity_20261122.extract_evidence import (
    ARMS,
    EVAL_VIEWS,
    NATIVE_ARM,
    NATIVE_RESULT_ARM,
    RECEIVER_HF_ID,
    _bucket,
    _require_complete,
    artifact_eval_id,
    discover,
    paired_bootstrap,
)


def _result(path: Path, *, eval_id: str, arm: str, key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "format": "kvt-results-v3",
        "result_key": key,
        "eval_id": eval_id,
        "bench": "fake",
        "bench_version": "v1",
        "items": "eval",
        "protocol": {},
        "arm": ({"kind": "native", "model": {"hf_id": RECEIVER_HF_ID}}
                if arm == NATIVE_RESULT_ARM else {}),
        "arm_label": arm,
        "shard": None,
        "n_shards": 1,
        "code_commit": "deadbeef",
        "env": {},
        "served_pin": None,
        "created": "2026-11-22T00:00:00Z",
        "globals": {},
        "notes": [],
    }
    path.write_text(json.dumps({"header": header}) + "\n")


def test_discovery_is_header_validated_and_rejects_ambiguity(tmp_path: Path) -> None:
    eval_id = "parity_ruler200@off"
    for index, arm in enumerate(ARMS):
        key = f"{index:016x}"
        result_arm = NATIVE_RESULT_ARM if arm == NATIVE_ARM else arm
        _result(tmp_path / "results" / str(index) / f"{key}.jsonl",
                eval_id=eval_id, arm=result_arm, key=key)
    found = discover(tmp_path, [eval_id])
    assert list(found) == [(eval_id, arm) for arm in ARMS]

    duplicate = "f" * 16
    _result(tmp_path / "results" / "duplicate" / f"{duplicate}.jsonl",
            eval_id=eval_id, arm=ARMS[0], key=duplicate)
    with pytest.raises(ValueError, match="ambiguous artifacts"):
        discover(tmp_path, [eval_id])


def test_paired_bootstrap_is_deterministic_clustered_and_ignores_unpaired() -> None:
    rows = [
        {"item_id": "a", "doc": "doc-1", "mapped_score": 1.0, "native_score": 0.0},
        {"item_id": "b", "doc": "doc-1", "mapped_score": 0.0, "native_score": 0.0},
        {"item_id": "c", "doc": "doc-2", "mapped_score": 0.0, "native_score": 1.0},
        {"item_id": "pending", "doc": "doc-3", "mapped_score": None, "native_score": 1.0},
    ]
    first = paired_bootstrap(rows, replicates=500)
    second = paired_bootstrap(rows, replicates=500)
    assert first == second
    assert first["n"] == 3
    assert first["clusters"] == 2
    assert first["mean_delta"] == 0.0
    assert first["percentile95"][0] <= 0.0 <= first["percentile95"][1]
    task_rows = [{**row, "task_score": row["mapped_score"]} for row in rows]
    custom = paired_bootstrap(task_rows, mapped_key="task_score", replicates=500)
    assert custom == paired_bootstrap(task_rows, mapped_key="task_score", replicates=500)
    assert custom["n"] == first["n"] and custom["mean_delta"] == first["mean_delta"]
    choice_rows = [{**row, "cluster": row["item_id"]} for row in rows]
    assert paired_bootstrap(choice_rows, replicates=500)["clusters"] == 3


def test_math200_uses_the_executable_math500_population() -> None:
    assert EVAL_VIEWS == {"parity_math200@off": "parity_math500@off"}
    assert artifact_eval_id("parity_math200@off") == "parity_math500@off"
    assert artifact_eval_id("parity_math500@off") == "parity_math500@off"
    physical = sorted({artifact_eval_id(name) for name in {*EVAL_VIEWS, "parity_math500@off"}})
    assert physical == ["parity_math500@off"]


def test_ruler_and_mrcr_length_buckets_are_stable() -> None:
    assert _bucket("parity_ruler200@off", {"length": "16384"}) == "16384"
    assert _bucket("parity_mrcr200@off", {"bin": "0"}) == "4k-8k"
    assert _bucket("parity_mrcr200@off", {"bin": "3"}) == "32k-64k"
    assert _bucket("parity_math500@off", {}) is None


def test_incomplete_locked_rows_are_rejected_before_summary() -> None:
    complete = {"score": 1.0, "scored": True, "retry_pending": False}
    row = {
        "eval_id": "parity_fake@off",
        "item_id": "item-1",
        "arms": {arm: dict(complete) for arm in ARMS},
    }
    _require_complete([row])

    row["arms"][ARMS[0]]["scored"] = False
    with pytest.raises(ValueError, match=r"incomplete frozen-parity rows:.*item-1.*map:sup1k_s2_tok"):
        _require_complete([row])

    row["arms"][ARMS[0]] = None
    with pytest.raises(ValueError, match="incomplete frozen-parity rows"):
        _require_complete([row])
