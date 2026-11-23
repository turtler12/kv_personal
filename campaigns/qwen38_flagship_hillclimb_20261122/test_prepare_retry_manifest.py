from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import prepare_retry_manifest as tool


def _lock(path: Path) -> Path:
    path.write_text(json.dumps({
        "schema_version": 2,
        "selection": {"kind": "pair_items_of"},
        "evals": {"eval@off": {"n": 3, "items": [{"id": "b"}, {"id": "a"}, {"id": "c"}]}},
    }))
    return path


def _manifest() -> dict[str, object]:
    cells = []
    for index in range(tool.EXPECTED_CELLS):
        cells.append({
            "eval_id": "eval@off",
            "arm": f"map:arm-{index}",
            "step_key": f"eval-pair/map:arm-{index}/eval@off/full",
            "retry_max_new": tool.RETRY_MAX_NEW,
            "retry_ids": ["b", "c"],
            "retry_count": 2,
        })
    return {
        "format": tool.FORMAT,
        "retry_max_new": tool.RETRY_MAX_NEW,
        "cell_count": tool.EXPECTED_CELLS,
        "retry_id_count": tool.EXPECTED_CELLS * 2,
        "cells": cells,
    }


def test_validate_requires_exact_cells_budget_and_lock_order(tmp_path: Path) -> None:
    lock = _lock(tmp_path / "lock.json")
    manifest = _manifest()
    tool.validate_manifest(manifest, lock)

    manifest["cells"][0]["retry_ids"] = ["c", "b"]  # type: ignore[index]
    with pytest.raises(tool.ManifestError, match="schema-v2 lock order"):
        tool.validate_manifest(manifest, lock)


def test_step_keys_are_exact_for_mapped_and_native() -> None:
    assert tool._step_key("eval@off", "map:test", {"kind": "mapped"}) == (
        "eval-qwen3.5-4b__qwen3.8-27b/map:test/eval@off/full"
    )
    assert tool._step_key("eval@off", "native:qwen3.8-27b", {"kind": "native"}) == (
        "native-qwen3.8-27b/hf/native/eval@off/eval/full"
    )
