import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.prepare_missing_recovery_manifest import (
    ManifestError, TARGETS, build,
)


def _fixture(tmp_path: Path):
    evals = {}
    cells = []
    steps = []
    for eval_id, arm, count in TARGETS:
        ids = [f"{eval_id}:{i}" for i in range(200)]
        evals.setdefault(eval_id, {"n": 200, "items": [{"id": x} for x in ids]})
        missing = list(reversed(ids[:count]))
        cells.append({"eval_id": eval_id, "arm": arm, "provider": "runpod", "root": "/root",
                      "base": f"/root/results/{eval_id}/{arm.replace(':','-')}/key.jsonl", "missing_ids": missing})
        steps.append({"kind": "eval", "extent": {"phase": "full"},
                      "args": {"eval": eval_id, "arm": arm, "tokens": 1000 + count}})
    lock = {"schema_version": 2, "selection": {"kind": "pair_items_of"}, "evals": evals}
    gaps = {"cells": cells}; plan = {"format": "kvt-plan-v2", "steps": steps}
    paths=[]
    for name,value in (("lock.json",lock),("gaps.json",gaps),("plan.json",plan)):
        path=tmp_path/name; path.write_text(json.dumps(value)); paths.append(path)
    return paths


def test_builds_exact_four_cells_in_lock_order(tmp_path):
    lock, gaps, plan = _fixture(tmp_path)
    manifest = build(gaps, lock, [plan], {})
    assert manifest["cell_count"] == 4
    assert manifest["missing_id_count"] == 431
    for cell, (_, _, count) in zip(manifest["cells"], TARGETS, strict=True):
        assert cell["missing_count"] == count
        assert cell["missing_ids"] == sorted(cell["missing_ids"], key=lambda x: int(x.rsplit(":", 1)[1]))
        assert cell["chunks"][0]["max_tokens"] == 1000 + count


def test_fails_closed_on_wrong_gap_count(tmp_path):
    lock, gaps, plan = _fixture(tmp_path)
    value=json.loads(gaps.read_text()); value["cells"][0]["missing_ids"].pop(); gaps.write_text(json.dumps(value))
    with pytest.raises(ManifestError, match="expected 32"):
        build(gaps, lock, [plan], {})
