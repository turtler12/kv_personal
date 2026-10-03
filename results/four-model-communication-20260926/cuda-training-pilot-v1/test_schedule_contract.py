"""CPU-only checks for the fixed CUDA training-pilot schedule."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MEMORY4 = ROOT / "mps-qwen-phi-train-multiquery-v1-memory4"
CASES = ROOT / "mps-capture-qwen3-train-scale-v1/cases.json"
DEV_CASES = ROOT / "mps-capture-qwen3-dev-scale-v1/cases.json"
FROZEN_CAMPAIGN = MEMORY4 / "execution-mesh_campaign.py"


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("pilot_schedule_tested", HERE / "schedule_contract.py")
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


schedule_contract = load_module()


def frozen_training_queries() -> Any:
    tree = ast.parse(FROZEN_CAMPAIGN.read_text())
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "training_queries"
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), function],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {}
    exec(compile(module, str(FROZEN_CAMPAIGN), "exec"), namespace)
    return namespace["training_queries"]


def test_contract_matches_frozen_campaign_selector_and_original_schedule() -> None:
    contract = schedule_contract.build_contract(CASES, DEV_CASES)
    frozen = schedule_contract.build_contract(
        CASES, DEV_CASES, selector=frozen_training_queries()
    )
    assert contract == frozen
    assert contract["steps"] == len(contract["schedule"]) == 64
    assert len({row["case_id"] for row in contract["schedule"]}) == 64
    assert contract["query_objectives"] == 218
    assert contract["schedule_sha256"] == schedule_contract.EXPECTED_SCHEDULE_SHA256
    assert contract["evaluation_inventory_sha256"] == schedule_contract.EXPECTED_EVALUATION_SHA256
    assert sum(row["category"] != "natural" for row in contract["schedule"]) == 29
    assert sum(row["category"] == "natural" for row in contract["schedule"]) == 35
    assert [row["category"] for row in contract["evaluation_inventory"]] == [
        "comparison", "lookup", "prose", "relation", *(["natural"] * 4)
    ]

    original = []
    with (MEMORY4 / "training.jsonl").open() as stream:
        for _ in range(64):
            row = json.loads(next(stream))
            original.append(
                (row["step"], row["case_id"], row["query_count"], row["training_query_keys"])
            )
    expected = [
        (row["step"], row["case_id"], row["actual_query_count"], row["query_keys"])
        for row in contract["schedule"]
    ]
    assert expected == original


def test_contract_is_fixed_and_self_bound() -> None:
    contract = schedule_contract.build_contract(CASES, DEV_CASES)
    assert contract["seed"] == 20260926
    assert contract["queries_per_prefix"] == 8
    assert contract["quality_certified"] is False
    assert contract["promotion_allowed"] is False
    assert contract["training_outcome_claimed"] is False
    body = {key: value for key, value in contract.items() if key != "contract_sha256"}
    assert contract["contract_sha256"] == schedule_contract.digest(body)
    assert contract["schedule_sha256"] == schedule_contract.digest(contract["schedule"])


@pytest.mark.parametrize(
    ("field", "value"),
    [("seed", 7), ("steps", 63), ("queries_per_prefix", 1)],
)
def test_build_rejects_schedule_changes(field: str, value: int) -> None:
    arguments = {"seed": 20260926, "steps": 64, "queries_per_prefix": 8, field: value}
    with pytest.raises(schedule_contract.ScheduleError, match="fixed"):
        schedule_contract.build_contract(CASES, DEV_CASES, **arguments)


def test_observed_schedule_requires_exact_order_queries_and_digests() -> None:
    contract = schedule_contract.build_contract(CASES, DEV_CASES)
    schedule_contract.validate_observed(contract, contract["schedule"])
    for mutation in ("case", "query", "digest", "missing"):
        observed = copy.deepcopy(contract["schedule"])
        if mutation == "case":
            observed[0]["case_id"] = observed[1]["case_id"]
        elif mutation == "query":
            observed[0]["query_keys"].reverse()
        elif mutation == "digest":
            observed[0]["views"][0]["question_sha256"] = "0" * 64
        else:
            observed.pop()
        with pytest.raises(schedule_contract.ScheduleError, match="differs"):
            schedule_contract.validate_observed(contract, observed)

    changed = copy.deepcopy(contract)
    changed["query_objectives"] += 1
    with pytest.raises(schedule_contract.ScheduleError, match="commitment"):
        schedule_contract.validate_observed(changed, changed["schedule"])


def test_cli_writes_valid_contract(tmp_path: Path) -> None:
    output = tmp_path / "contract.json"
    original = __import__("sys").argv
    try:
        __import__("sys").argv = [
            "schedule_contract.py", "--cases", str(CASES),
            "--dev-cases", str(DEV_CASES), "--output", str(output),
        ]
        schedule_contract.main()
    finally:
        __import__("sys").argv = original
    written = json.loads(output.read_text())
    schedule_contract.validate_observed(written, written["schedule"])
