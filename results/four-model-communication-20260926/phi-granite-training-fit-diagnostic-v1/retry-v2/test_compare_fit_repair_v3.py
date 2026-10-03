from __future__ import annotations

import copy
import json
from pathlib import Path

import compare_fit_repair_v3 as repair
import pytest


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol-h100-v1.json"


def test_actual_frozen_protocol_roundtrips_only_through_exact_repair() -> None:
    expected = repair.original.sha(PROTOCOL)
    value = repair.validate_protocol(PROTOCOL, expected)
    actual = json.loads(PROTOCOL.read_text())
    assert value["objectives"] == actual["objectives"]
    with pytest.raises(repair.original.ComparisonError, match="prospective TRAIN fitting contract"):
        repair._frozen_protocol(json.loads(PROTOCOL.read_text()), PROTOCOL,
                                json.loads((HERE / "cases-v1.json").read_text()))


@pytest.mark.parametrize("mutation", [True, None, "missing", "extra"])
def test_repair_rejects_any_weight_sweep_schema_other_than_exact_false(mutation: object) -> None:
    protocol = json.loads(PROTOCOL.read_text())
    if mutation == "missing":
        del protocol["objectives"]["pure_kl"]["weight_sweep"]
    elif mutation == "extra":
        protocol["objectives"]["pure_kl"]["foreign"] = False
    else:
        protocol["objectives"]["pure_kl"]["weight_sweep"] = mutation
    payload = json.loads((HERE / "cases-v1.json").read_text())
    with pytest.raises(repair.original.ComparisonError, match="weight_sweep repair boundary"):
        repair.repaired_protocol(copy.deepcopy(protocol), PROTOCOL, payload)


def test_repair_is_additive_and_binds_frozen_uploaded_comparator() -> None:
    protocol = json.loads(PROTOCOL.read_text())
    record = protocol["code"]["comparator"]
    assert record["sha256"] == repair.original.sha(repair.ORIGINAL_PATH)
    assert repair.ORIGINAL_PATH == HERE / "upload-v1/compare_fit.py"
    assert repair.original.sha(HERE / "compare_fit.py") == record["sha256"]


def test_actual_production_output_replays_through_downstream_comparator(
        monkeypatch: pytest.MonkeyPatch) -> None:
    run = HERE / "retrieved-v1/h100/run-v1"
    monkeypatch.setattr(repair.original, "_protocol", repair.repaired_protocol)
    monkeypatch.setattr(repair.original, "_load_validator", repair.repaired_load_validator)
    monkeypatch.setattr(repair.original, "_evaluation", repair.repaired_evaluation)
    value = repair.original.compare(run, PROTOCOL, repair.original.sha(PROTOCOL))
    assert value["decision"]["fit_threshold"] == 0.02
    assert set(value["training"]) == {*repair.original.ARMS, "barrier_unix"}
    assert value["training_only"] is True
    assert value["quality_certified"] is False
