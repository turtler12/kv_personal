from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.long_context_campaign import (
    SCHEMA,
    atomic_write_json,
    flatten_pool,
    load_or_initialize,
    new_campaign,
    pool_slice,
    required_pool_tokens,
)


def test_atomic_write_replaces_complete_json_and_leaves_no_temp(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "campaign.json"
    atomic_write_json(path, {"generation": 1, "rows": [1]})
    atomic_write_json(path, {"generation": 2, "rows": [1, 2]})

    assert json.loads(path.read_text()) == {"generation": 2, "rows": [1, 2]}
    assert list(path.parent.glob(f".{path.name}.*.tmp")) == []


def test_resume_preserves_completed_lengths_and_marks_running(tmp_path: Path) -> None:
    path = tmp_path / "campaign.json"
    identity = {"mapper_sha256": "abc", "lengths": [1024, 2048]}
    payload = new_campaign(identity, {"host": "test"})
    payload["status"] = "failed"
    payload["lengths"]["1024"] = {"quality": {"summary": {"kl_mean": 0.2}}}
    atomic_write_json(path, payload)

    resumed = load_or_initialize(path, identity, {"host": "ignored-on-resume"})

    assert resumed["schema"] == SCHEMA
    assert resumed["status"] == "running"
    assert resumed["lengths"]["1024"]["quality"]["summary"]["kl_mean"] == 0.2
    assert "resumed_at" in resumed


def test_resume_rejects_identity_or_schema_drift(tmp_path: Path) -> None:
    path = tmp_path / "campaign.json"
    atomic_write_json(path, new_campaign({"mapper": "one"}, {}))
    with pytest.raises(ValueError, match="identity differs"):
        load_or_initialize(path, {"mapper": "two"}, {})

    malformed = json.loads(path.read_text())
    malformed["schema"] = "other/v1"
    atomic_write_json(path, malformed)
    with pytest.raises(ValueError, match="cannot resume schema"):
        load_or_initialize(path, {"mapper": "one"}, {})


def test_pool_sizing_covers_disjoint_max_length_slices() -> None:
    needed = required_pool_tokens(1_000_000, 128, 3)
    assert needed == 3 * (1_000_000 + 128 + 1)
    pool = list(range(needed))

    slices = [pool_slice(pool, length=1_000_000, continuation=128, document_index=index) for index in range(3)]
    assert all(len(item) == 1_000_128 for item in slices)
    assert slices[0][-1] < slices[1][0] < slices[2][0]


def test_flatten_pool_fails_loudly_when_short() -> None:
    assert flatten_pool([[1, 2], [3, 4]], 4) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="need at least 5"):
        flatten_pool([[1, 2], [3, 4]], 5)


@pytest.mark.parametrize("values", [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_pool_sizing_rejects_nonpositive_inputs(values: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        required_pool_tokens(*values)
