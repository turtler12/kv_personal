import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.prepare_missing_recovery_manifest import (
    TARGETS,
    ManifestError,
    PipelineCell,
    build,
)


def _fixture(tmp_path: Path):
    evals = {}
    cells = []
    pipeline = {}
    for target_index, (eval_id, arm, count) in enumerate(TARGETS):
        ids = [f"{eval_id}:{i}" for i in range(200)]
        evals.setdefault(eval_id, {"n": 200, "items": [{"id": item_id} for item_id in ids]})
        missing = list(reversed(ids[:count]))
        base = f"/root/results/{eval_id}/{arm.replace(':', '-')}/key-{target_index}.jsonl"
        cell = {
            "eval_id": eval_id,
            "arm": arm,
            "provider": "runpod",
            "root": "/root",
            "base": base,
            "missing_ids": missing,
        }
        if target_index == 2:
            cell["root"] = None
            cell["base"] = None
        cells.append(cell)
        item_tokens = {item_id: 10_000 + index for index, item_id in enumerate(ids)}
        pipeline[(eval_id, arm)] = PipelineCell(
            root="/pipeline-root",
            base=(
                f"/pipeline-root/results/{eval_id}/{arm.replace(':', '-')}/"
                f"key-{target_index}.jsonl"
                if target_index == 2
                else base
            ),
            result_key=f"key-{target_index}",
            planned_tokens=10_500,
            item_tokens=item_tokens,
            placement={"gpus": 1, "tensor_parallel": 1, "source_tensor_parallel": False},
        )
    lock = {"schema_version": 2, "selection": {"kind": "pair_items_of"}, "evals": evals}
    gaps = {"cells": cells}
    paths = []
    for name, value in (("lock.json", lock), ("gaps.json", gaps)):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        paths.append(path)
    return *paths, pipeline


def test_builds_exact_four_cells_in_lock_order(tmp_path):
    lock, gaps, pipeline = _fixture(tmp_path)
    manifest = build(gaps, lock, pipeline)
    assert manifest["cell_count"] == 4
    assert manifest["missing_id_count"] == 431
    for cell, (_, _, count) in zip(manifest["cells"], TARGETS, strict=True):
        assert cell["missing_count"] == count
        assert cell["missing_ids"] == sorted(
            cell["missing_ids"], key=lambda item_id: int(item_id.rsplit(":", 1)[1])
        )
        assert cell["chunks"][0]["max_tokens"] == 10_000 + count - 1
        assert cell["planned_token_ceiling"] == 10_500
        assert cell["split_placement_feasible"] is True


def test_absent_cell_uses_only_pipeline_body_identity(tmp_path):
    lock, gaps, pipeline = _fixture(tmp_path)
    manifest = build(gaps, lock, pipeline)
    cell = manifest["cells"][2]
    assert cell["root"] == "/pipeline-root"
    assert cell["result"].endswith("key-2.jsonl")
    assert cell["result_key"] == "key-2"

    without_identity = dict(pipeline)
    without_identity.pop((TARGETS[2][0], TARGETS[2][1]))
    with pytest.raises(ManifestError, match="pipeline-derived root/base/result_key"):
        build(gaps, lock, without_identity)


def test_feasibility_is_false_when_real_need_exceeds_plan(tmp_path):
    lock, gaps, pipeline = _fixture(tmp_path)
    key = (TARGETS[0][0], TARGETS[0][1])
    original = pipeline[key]
    pipeline[key] = PipelineCell(
        root=original.root,
        base=original.base,
        result_key=original.result_key,
        planned_tokens=10_010,
        item_tokens=original.item_tokens,
        placement=original.placement,
    )
    manifest = build(gaps, lock, pipeline)
    assert manifest["cells"][0]["chunks"][0]["max_tokens"] == 10_031
    assert manifest["cells"][0]["split_placement_feasible"] is False


def test_fails_closed_on_wrong_gap_count(tmp_path):
    lock, gaps, pipeline = _fixture(tmp_path)
    value = json.loads(gaps.read_text())
    value["cells"][0]["missing_ids"].pop()
    gaps.write_text(json.dumps(value))
    with pytest.raises(ManifestError, match="expected 32"):
        build(gaps, lock, pipeline)
