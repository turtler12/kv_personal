from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery import (
    RecoveryError,
    load_locked_ids,
    partition_needs,
    prompt_digest,
)


def _lock(path: Path, *, schema: int = 2, kind: str = "pair_items_of") -> Path:
    path.write_text(json.dumps({
        "schema_version": schema,
        "selection": {"kind": kind, "pair": "pair"},
        "evals": {"eval@off": {"n": 2, "items": [
            {"id": "b", "prompt_sha256": "b" * 64},
            {"id": "a", "prompt_sha256": "a" * 64},
        ]}},
    }))
    return path


def test_lock_preserves_canonical_order(tmp_path: Path) -> None:
    ids, digests = load_locked_ids(_lock(tmp_path / "lock.json"), "eval@off")
    assert ids == ("b", "a")
    assert digests == {"b": "b" * 64, "a": "a" * 64}


@pytest.mark.parametrize("schema,kind", [(1, "pair_items_of"), (2, "first_n")])
def test_lock_must_be_executable_schema_v2(tmp_path: Path, schema: int, kind: str) -> None:
    with pytest.raises(RecoveryError):
        load_locked_ids(_lock(tmp_path / "lock.json", schema=schema, kind=kind), "eval@off")


def test_partition_is_deterministic_and_uses_actual_maxima() -> None:
    chunks = partition_needs(("z", "a", "m", "b"), {"z": 9, "a": 3, "m": 9, "b": 5}, 2)
    assert [(chunk.ids, chunk.max_tokens) for chunk in chunks] == [(("a", "b"), 5), (("z", "m"), 9)]


def test_partition_rejects_nonpositive_width() -> None:
    with pytest.raises(RecoveryError):
        partition_needs(("a",), {"a": 1}, 0)


def test_prompt_digest_matches_materializer_shape() -> None:
    item = SimpleNamespace(
        context="ctx",
        question="q",
        options=("x", "y"),
        history=(SimpleNamespace(role="user", content="hello"),),
    )
    expected = __import__("hashlib").sha256(json.dumps({
        "context": "ctx", "question": "q", "options": ["x", "y"],
        "history": [{"role": "user", "content": "hello"}],
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert prompt_digest(item) == expected
