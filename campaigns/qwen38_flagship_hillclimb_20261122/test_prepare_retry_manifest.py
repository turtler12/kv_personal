from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import prepare_retry_manifest as tool
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import requested_cells


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    selected = list(requested_cells())[: tool.EXPECTED_CELLS]
    ids_by_eval: dict[str, list[str]] = {}
    cells: list[dict[str, object]] = []
    remaining = tool.EXPECTED_RETRY_IDS
    for index, selected_cell in enumerate(selected):
        count = remaining // (len(selected) - index)
        remaining -= count
        retry_ids = [f"{selected_cell.arm}:{item}" for item in range(count)]
        ids_by_eval.setdefault(selected_cell.eval_id, []).extend(retry_ids)
        cells.append({
            "provider": selected_cell.provider,
            "eval_id": selected_cell.eval_id,
            "arm": selected_cell.arm,
            "pipeline": tool.PIPELINE,
            "step_key": tool._step_key(selected_cell.eval_id, selected_cell.arm),
            "root": f"/provider/{selected_cell.provider}",
            "base": f"/provider/{selected_cell.provider}/results/{index:016x}.jsonl",
            "result_key": f"{index:016x}",
            "retry_max_new": tool.RETRY_MAX_NEW,
            "retry_pending_ids": retry_ids,
            "retry_count": count,
        })
    lock = {
        "schema_version": 2,
        "selection": {"kind": "pair_items_of"},
        "evals": {
            eval_id: {"n": len(ids), "items": [{"id": item_id} for item_id in ids]}
            for eval_id, ids in ids_by_eval.items()
        },
    }
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    manifest: dict[str, object] = {
        "format": tool.FORMAT,
        "pipeline": tool.PIPELINE,
        "retry_max_new": tool.RETRY_MAX_NEW,
        "cell_count": tool.EXPECTED_CELLS,
        "retry_id_count": tool.EXPECTED_RETRY_IDS,
        "cells": cells,
    }
    return lock_path, manifest


def test_validate_requires_exact_cells_budget_and_lock_order(tmp_path: Path) -> None:
    lock, manifest = _fixture(tmp_path)
    tool.validate_manifest(manifest, lock)

    wrong_order = copy.deepcopy(manifest)
    wrong_order["cells"][0]["retry_pending_ids"] = list(  # type: ignore[index]
        reversed(wrong_order["cells"][0]["retry_pending_ids"])  # type: ignore[index]
    )
    with pytest.raises(tool.ManifestError, match="schema-v2 lock order"):
        tool.validate_manifest(wrong_order, lock)


def test_rejects_overlapping_and_wrong_provider_candidates(tmp_path: Path) -> None:
    lock, manifest = _fixture(tmp_path)

    overlapping = copy.deepcopy(manifest)
    overlapping["cells"][-1] = copy.deepcopy(overlapping["cells"][0])  # type: ignore[index]
    with pytest.raises(tool.ManifestError, match="overlapping retry candidates"):
        tool.validate_manifest(overlapping, lock)

    wrong_provider = copy.deepcopy(manifest)
    wrong_provider["cells"][0]["provider"] = "runpod"  # type: ignore[index]
    with pytest.raises(tool.ManifestError, match="not provider-owned"):
        tool.validate_manifest(wrong_provider, lock)


def test_step_keys_are_exact_for_mapped_and_native() -> None:
    assert tool._step_key("eval@off", "map:test") == (
        "eval-qwen3.5-4b__qwen3.8-27b/map:test/eval@off/full"
    )
    assert tool._step_key("eval@off", "native:receiver") == (
        "native-qwen3.8-27b/hf/native/eval@off/eval/full"
    )
