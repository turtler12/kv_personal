from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.prepare_tp2_blocked_plan import (
    Tp2PlanError,
    build_plan,
)

ROOT = Path(__file__).parent


def _manifests() -> tuple[dict, dict]:
    blocked = json.loads((ROOT / "tp1-blocked-exact-ids-20261123.json").read_text())
    retry = json.loads((ROOT / "retry-manifest-20261123.json").read_text())
    return blocked, retry


def test_shipped_tp2_plan_covers_exactly_all_391_blocked_ids() -> None:
    blocked, retry = _manifests()
    plan = build_plan(blocked, retry, source_commit="1c17bc7")
    expected = {
        (cell["source_kind"], cell["eval_id"], cell["arm"], item["id"])
        for cell in blocked["cells"] for item in cell["items"]
    }
    observed = {
        (cell["source_kind"], cell["eval_id"], cell["arm"], unit["id"])
        for cell in plan["cells"] for unit in cell["units"]
    }
    assert observed == expected
    assert len(observed) == plan["id_count"] == blocked["id_count"] == 391
    assert plan["cell_count"] == blocked["cell_count"] == 8


def test_shipped_tp2_plan_has_canonical_paths_placement_budgets_and_shards() -> None:
    blocked, retry = _manifests()
    plan = build_plan(blocked, retry, source_commit="1c17bc7")
    for source, cell in zip(blocked["cells"], plan["cells"], strict=True):
        assert cell["canonical_result_relative"].startswith("results/")
        assert Path(cell["canonical_result_relative"]).stem == source["result_key"] == cell["result_key"]
        if cell["id_count"] == 0:
            assert cell["status"] == "no-op-empty-manifest-cell"
            assert cell["plan_argv"] is None and cell["execute_suffix"] is None
            continue
        assert cell["status"] == "ready"
        assert cell["plan_argv"][cell["plan_argv"].index("--gpus") + 1] == "2x80"
        assert cell["plan_argv"][cell["plan_argv"].index("--result") + 1] == "${KVT_ROOT}/" + cell["canonical_result_relative"]
        assert cell["execute_suffix"] == ["--execute", "--chunk", "${CHUNK}", "--shard", "0", "--n-shards", "1"]
        assert all(unit["shard"] == 0 and unit["n_shards"] == 1 for unit in cell["units"])
        assert [unit["tokens"] for unit in cell["units"]] == sorted(unit["tokens"] for unit in cell["units"])
        if cell["arm"].startswith("map:"):
            assert cell["placement"] == {"source_devices": ["cpu"], "receiver_devices": ["cuda:0", "cuda:1"]}
            assert "cuda:0,cuda:1" in cell["plan_argv"]
        else:
            assert cell["placement"] == {"pipeline": "normal", "tensor_parallel": 2}
            assert "--receiver-devices" not in cell["plan_argv"]
        if cell["source_kind"] == "retry":
            assert cell["retry_max_new"] == 8192
            assert cell["plan_argv"][cell["plan_argv"].index("--retry-max-new") + 1] == "8192"
        else:
            assert cell["retry_max_new"] is None
            assert "--retry-max-new" not in cell["plan_argv"]


def test_tp2_plan_fails_closed_on_changed_coverage_path_or_retry_budget() -> None:
    blocked, retry = _manifests()
    bad_count = deepcopy(blocked)
    bad_count["id_count"] = 390
    with pytest.raises(Tp2PlanError, match="expected 391"):
        build_plan(bad_count, retry, source_commit="x")

    bad_path = deepcopy(blocked)
    bad_path["cells"][0]["result"] = "/wrong/location.jsonl"
    with pytest.raises(Tp2PlanError, match="canonical result path"):
        build_plan(bad_path, retry, source_commit="x")

    bad_retry = deepcopy(retry)
    bad_retry["cells"] = [cell for cell in bad_retry["cells"] if cell["result_key"] != "69043c6c6be037fd"]
    with pytest.raises(Tp2PlanError, match="no retry budget"):
        build_plan(blocked, bad_retry, source_commit="x")
