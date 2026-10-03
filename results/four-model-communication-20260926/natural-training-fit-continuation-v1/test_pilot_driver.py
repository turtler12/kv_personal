from __future__ import annotations
import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

HERE = Path(__file__).parent
for n in ("objective_switch", "prepare_data"):
    s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py")
    assert s is not None and s.loader is not None
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    sys.modules[n] = m
s = importlib.util.spec_from_file_location(
    "continuation_driver", HERE / "pilot_driver.py"
)
assert s is not None and s.loader is not None
driver = importlib.util.module_from_spec(s)
s.loader.exec_module(driver)


def test_schedule_is_exact_additive_continuation():
    payload = json.loads((HERE / "cases-v1.json").read_text())
    rows = driver.training_schedule(payload)
    assert len(rows) == 1536 and rows[0] == {
        "continuation_step": 1,
        "cumulative_step": 513,
        "epoch": 33,
        "case_id": payload["case_ids"][0],
    }
    assert rows[-1] == {
        "continuation_step": 1536,
        "cumulative_step": 2048,
        "epoch": 128,
        "case_id": payload["case_ids"][-1],
    }
    assert [r["case_id"] for r in rows[:16]] * 96 == [r["case_id"] for r in rows]


def endpoint():
    return {
        "schema": "natural-training-fit-adapter/v1",
        "step": 2048,
        "pilot_update": 2048,
        "continuation_updates": 1536,
        "arm": "pure_kl",
        "objective": sys.modules["objective_switch"].specification("pure_kl"),
        "dimensions": copy.deepcopy(driver.DIMENSIONS),
        "state_dict": {"x": object()},
        "starting_checkpoint_sha256": driver.START_SHA,
        "optimizer_state_resumed": False,
        "training_data_sha256": "data",
        "seed": 2026100108,
        "provenance": {"source_identity": "q", "target_identity": "p"},
        "quality_certified": False,
        "promotion_allowed": False,
    }


@pytest.mark.parametrize("mutation", ["optimizer", "step", "source", "extra"])
def test_endpoint_lineage_is_closed(mutation):
    value = endpoint()
    if mutation == "optimizer":
        value["optimizer_state_resumed"] = True
    elif mutation == "step":
        value["step"] = 1536
    elif mutation == "source":
        value["provenance"]["source_identity"] = "x"
    else:
        value["extra"] = 1
    with pytest.raises(ValueError, match="lineage"):
        driver.validate_endpoint_payload(
            value,
            "pure_kl",
            {"seed": 2026100108, "data": {"sha256": "data"}},
            {"models": {"qwen3": {"identity": "q"}, "phi3": {"identity": "p"}}},
        )


def test_source_verification_rejects_physical_change(tmp_path):
    p = tmp_path / "x.pt"
    p.write_bytes(b"abc")
    payload = {"case_ids": ["a"]}
    captures = {"a": {"file": {"path": str(p), "bytes": 3, "sha256": driver.sha(p)}}}
    driver.verify_sources(captures, payload, tmp_path / "receipt.json")
    p.write_bytes(b"abd")
    with pytest.raises(ValueError, match="binding"):
        driver.verify_sources(captures, payload, tmp_path / "receipt2.json")


def test_actual_protocol_cpu_validation_boundary(monkeypatch):
    protocol_path = HERE / "protocol-gh200-v1.json"
    protocol = json.loads(protocol_path.read_text())
    staged = HERE / "upload-v1"

    def local_check(record):
        remote = Path(record["path"])
        if remote.name in set(driver.CODE_FILES.values()):
            return HERE / remote.name
        if remote.name == "captures.json":
            return staged / "source-captures.json"
        candidate = staged / remote.name
        if candidate.exists():
            return candidate
        if record == protocol["starting_checkpoint"]:
            return staged / "original-comparator-failure-v1.json"
        raise AssertionError(remote)

    guard = SimpleNamespace(
        LIMITS={
            key: protocol["cuda"][key]
            for key in protocol["cuda"]
            if key not in {"device", "gpu_uuid", "protected_pid"}
        },
        VERSIONS=protocol["runtime_versions"],
    )
    monkeypatch.setitem(sys.modules, "resource_guard", guard)
    monkeypatch.setattr(driver, "check", local_check)
    monkeypatch.setattr(
        driver.importlib.metadata,
        "version",
        lambda key: protocol["runtime_versions"][key],
    )
    parsed, payload = driver.validate(protocol_path, driver.sha(protocol_path))
    assert parsed["objectives"]["pure_kl"]["weight_sweep"] is False
    assert len(driver.training_schedule(payload)) == 1536
