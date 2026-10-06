from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent
ROUTE = ROOT.parent / "olmo-granite-route-v1"


def load_driver():
    path = ROOT / "replay_phase.py"
    spec = importlib.util.spec_from_file_location("train_replay_phase_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def actual_inputs():
    cases_path = (
        ROUTE / "uploaded-preflight-failure-v1" / "upload-v1" / "cases-v1.json"
    )
    source_path = ROUTE / "retrieved-capture-v1" / "run-v1" / "source" / "combined-manifest.json"
    updates_path = (
        ROUTE / "training-admission-retry-v1" / "retrieved-training-v1" / "run-v1"
        / "training" / "updates.jsonl"
    )
    data = json.loads(cases_path.read_text())
    source = json.loads(source_path.read_text())
    selection = json.loads((ROOT / "data-freeze-v1" / "selection-v1.json").read_text())
    return data, selection, updates_path, {
        "source_by_id": {row["case_id"]: row for row in source["records"]},
        "data": data,
        "accepted_model_manifest": {},
    }


def test_actual_selection_and_all_historical_rows_replay() -> None:
    driver = load_driver()
    data, selection, updates, base_inputs = actual_inputs()
    observed = driver._selected_inputs(data, selection, updates, base_inputs)
    assert len(observed["dev"]) == 64
    assert all(case["split"] == "train" for case in observed["dev"])
    assert set(observed["encounters"]) == set(selection["selected_ids"])
    assert observed["dev"][0]["id"] == selection["selected_ids"][0]
    assert observed["selection_records"][selection["selected_ids"][0]][
        "quartile_offset"
    ] == 0


def test_selection_is_independent_of_validation_inventory() -> None:
    driver = load_driver()
    data, selection, updates, base_inputs = actual_inputs()
    poisoned = dict(data)
    poisoned["validation_cases"] = [{"outcome": "must not be read"}]
    poisoned["validation_ids"] = ["must-not-be-read"]
    observed = driver._selected_inputs(poisoned, selection, updates, base_inputs)
    assert len(observed["dev"]) == 64
    assert all(case["study_split"] == "training" for case in observed["dev"])


def test_historical_proof_rejects_flat_digest_in_batch_field(tmp_path: Path) -> None:
    driver = load_driver()
    data, selection, updates, base_inputs = actual_inputs()
    rows = [json.loads(line) for line in updates.read_text().splitlines()]
    selected = selection["records"][0]
    row = rows[selected["original_step"] - 1]
    row["mapped_suffix_only_proof"]["input_ids_sha256"] = driver.canonical(
        row["mapped_suffix_only_proof"]["consumed_input_ids"]
    )
    changed = tmp_path / "updates.jsonl"
    changed.write_text("\n".join(json.dumps(item) for item in rows) + "\n")
    with pytest.raises(driver.ReplayPhaseError, match="proof"):
        driver._selected_inputs(data, selection, changed, base_inputs)


def test_selection_rejects_noncyclic_donor() -> None:
    driver = load_driver()
    data, selection, updates, base_inputs = actual_inputs()
    changed = json.loads(json.dumps(selection))
    changed["records"][0]["wrong_source_case_id"] = changed["records"][2]["case_id"]
    changed["records_sha256"] = driver.canonical(changed["records"])
    changed["wrong_source_plan_sha256"] = driver.canonical(
        [
            {"case_id": row["case_id"], "wrong_source_case_id": row["wrong_source_case_id"]}
            for row in changed["records"]
        ]
    )
    with pytest.raises(driver.ReplayPhaseError, match="algorithm"):
        driver._selected_inputs(data, changed, updates, base_inputs)


def test_result_contract_is_train_replay_only() -> None:
    source = (ROOT / "replay_phase.py").read_text()
    assert '"train_replay_performed": True' in source
    assert '"dev_evaluation_performed": False' in source
    assert '"classification": "TRAIN_REPLAY_COMPLETE_UNQUALIFIED"' in source
    assert "torch.optim" not in source
    assert "optimizer.step" not in source
