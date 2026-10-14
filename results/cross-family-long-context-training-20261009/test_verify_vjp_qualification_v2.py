from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import verify_vjp_qualification_v2 as verifier


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _leases() -> dict[str, Any]:
    def receipt(name: str, fd: int) -> dict[str, Any]:
        return {"path": f"/locks/{name}", "fd": fd, "device": 7, "inode": 100 + fd}

    return {
        "campaign": receipt("campaign.lock", 20),
        "gpus": {str(index): receipt(f"gpu-{index}.lock", 30 + index) for index in range(8)},
    }


@pytest.fixture
def qualification_contract(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    q = verifier.qualification
    sources = {"runner.py": {"path": "/bundle/runner.py", "sha256": "a" * 64}}
    policy = {"schema": "fixture", "configurations": 16}
    execution = {"environment": "allocator", "value": "expandable"}
    admission = {
        "canonical_qualification": {
            "current_runtime_source_sha256": copy.deepcopy(sources),
            "all_other_receipts": {"path": "/must/remain/exact"},
        },
        "capacity_v7_finished": 0.5,
        "proof": "fixed",
    }
    calls: list[Any] = []

    monkeypatch.setattr(q, "source_index", lambda: sources)
    monkeypatch.setattr(q, "load_policy", lambda: policy)
    monkeypatch.setattr(q, "admission", lambda *_args: admission)
    monkeypatch.setattr(q.capacity, "verify_execution_policy", lambda: execution)

    def validate(records: Any, actual_policy: Any) -> None:
        calls.append((records, actual_policy))
        if (
            actual_policy != policy
            or not isinstance(records, list)
            or len(records) != 16
            or any(set(record) != {"config", "fp32", "bf16", "passed"} for record in records)
            or any(record["passed"] is not True for record in records)
        ):
            raise ValueError("fixture matrix differs")

    monkeypatch.setattr(q, "validate_matrix_records", validate)
    return {
        "sources": sources,
        "policy": policy,
        "execution": execution,
        "admission": admission,
        "calls": calls,
    }


def _fixture(
    tmp_path: Path,
    contract: dict[str, Any],
    *,
    relocated_sources: bool = False,
    relocated_nested_admission: bool = False,
    nested_source_sha256: str | None = None,
) -> tuple[Path, str]:
    q = verifier.qualification
    numerical = verifier._expected_numerical_policy(q)
    recorded_sources = {
        name: {
            **value,
            "path": f"/historical/{name}" if relocated_sources else value["path"],
        }
        for name, value in contract["sources"].items()
    }
    recorded_admission = copy.deepcopy(contract["admission"])
    nested_sources = recorded_admission["canonical_qualification"][
        "current_runtime_source_sha256"
    ]
    if relocated_nested_admission:
        for name, value in nested_sources.items():
            value["path"] = f"/vjp-qualification-src-v1/{name}"
    if nested_source_sha256 is not None:
        nested_sources["runner.py"]["sha256"] = nested_source_sha256
    reserved = {
        "schema_version": q.SCHEMA,
        "status": "reserved",
        "started": 1.0,
        "machine_sha256": q.original.MACHINE_SHA256,
        "policy": contract["policy"],
        "policy_sha256": q.hash_json(contract["policy"]),
        "source_sha256": recorded_sources,
        "runtime": {
            "python": "3.10.19",
            "packages": q.training.RUNTIME_VERSIONS,
            "cuda_initialized": False,
        },
        "numerical_policy": numerical,
        "execution_policy": contract["execution"],
        "admission": recorded_admission,
        "leases": _leases(),
        **q.FLAGS,
    }
    _write(tmp_path / "RESERVED.json", reserved)
    records = [
        {"config": {"index": index}, "fp32": {}, "bf16": {}, "passed": True}
        for index in range(16)
    ]
    hashes = {}
    for index, record in enumerate(records):
        path = tmp_path / "reports" / f"configuration-{index:02d}.json"
        _write(path, {"schema_version": q.SCHEMA, "report": record, **q.FLAGS})
        hashes[path.name] = q.sha(path)
    result = {
        **reserved,
        "status": q.STATUS,
        "finished": 2.0,
        "matrix": {"records": records, "all_predeclared_configurations_passed": True},
        "reports_sha256": hashes,
        "reservation_sha256": q.sha(tmp_path / "RESERVED.json"),
    }
    _write(tmp_path / "RESULT.json", result)
    done = {
        "schema_version": q.SCHEMA,
        "status": q.STATUS,
        "all_predeclared_configurations_passed": True,
        "result_sha256": q.sha(tmp_path / "RESULT.json"),
        "reservation_sha256": q.sha(tmp_path / "RESERVED.json"),
        "reports_sha256": hashes,
        "policy_sha256": q.hash_json(contract["policy"]),
        "source_sha256": recorded_sources,
        "finished": 3.0,
        **q.FLAGS,
    }
    _write(tmp_path / "DONE.json", done)
    return tmp_path / "DONE.json", q.sha(tmp_path / "DONE.json")


def test_complete_sixteen_configuration_thirty_two_precision_replay(
    tmp_path: Path, qualification_contract: dict[str, Any]
) -> None:
    done, digest = _fixture(tmp_path, qualification_contract)
    proof = verifier.verify_vjp_qualification(done, digest)
    assert proof["done_sha256"] == digest
    assert proof["configurations"] == 16
    assert proof["precisions"] == ["fp32", "bf16"]
    assert len(proof["reports_sha256"]) == 16
    assert len(qualification_contract["calls"]) == 1
    records = qualification_contract["calls"][0][0]
    assert sum(precision in record for record in records for precision in ("fp32", "bf16")) == 32


def test_replay_accepts_relocated_historical_sources_with_identical_bytes(
    tmp_path: Path, qualification_contract: dict[str, Any]
) -> None:
    done, digest = _fixture(
        tmp_path, qualification_contract, relocated_sources=True
    )
    proof = verifier.verify_vjp_qualification(done, digest)
    assert proof["source_sha256"] == {"runner.py": "a" * 64}


def test_replay_accepts_only_nested_canonical_source_path_relocation(
    tmp_path: Path, qualification_contract: dict[str, Any]
) -> None:
    done, digest = _fixture(
        tmp_path,
        qualification_contract,
        relocated_nested_admission=True,
    )
    verifier.verify_vjp_qualification(done, digest)


def test_replay_rejects_nested_canonical_source_digest_change(
    tmp_path: Path, qualification_contract: dict[str, Any]
) -> None:
    done, digest = _fixture(
        tmp_path,
        qualification_contract,
        relocated_nested_admission=True,
        nested_source_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="prerequisite proof changed"):
        verifier.verify_vjp_qualification(done, digest)


def test_replay_does_not_normalize_other_nested_paths(
    tmp_path: Path, qualification_contract: dict[str, Any]
) -> None:
    qualification_contract["admission"]["canonical_qualification"][
        "all_other_receipts"
    ]["path"] = "/current/must-remain-exact"
    done, digest = _fixture(
        tmp_path,
        qualification_contract,
        relocated_nested_admission=True,
    )
    recorded = json.loads((tmp_path / "RESERVED.json").read_text())
    recorded["admission"]["canonical_qualification"]["all_other_receipts"][
        "path"
    ] = "/recorded/different"
    # Rebuild the immutable chain around the coherent but unauthorized change.
    _write(tmp_path / "RESERVED.json", recorded)
    result = json.loads((tmp_path / "RESULT.json").read_text())
    result["admission"] = copy.deepcopy(recorded["admission"])
    result["reservation_sha256"] = verifier.qualification.sha(
        tmp_path / "RESERVED.json"
    )
    _write(tmp_path / "RESULT.json", result)
    terminal = json.loads(done.read_text())
    terminal["reservation_sha256"] = result["reservation_sha256"]
    terminal["result_sha256"] = verifier.qualification.sha(tmp_path / "RESULT.json")
    _write(done, terminal)
    digest = verifier.qualification.sha(done)
    with pytest.raises(ValueError, match="prerequisite proof changed"):
        verifier.verify_vjp_qualification(done, digest)


@pytest.mark.parametrize(
    "mutation", ["extra", "report", "source_chain", "numerical", "lease", "terminal"]
)
def test_replay_rejects_inventory_raw_chain_and_policy_tampering(
    tmp_path: Path, qualification_contract: dict[str, Any], mutation: str
) -> None:
    done, digest = _fixture(tmp_path, qualification_contract)
    q = verifier.qualification
    if mutation == "extra":
        _write(tmp_path / "reports" / "extra.json", {})
    elif mutation == "report":
        value = json.loads((tmp_path / "reports/configuration-04.json").read_text())
        value["report"]["passed"] = False
        _write(tmp_path / "reports/configuration-04.json", value)
    elif mutation == "source_chain":
        value = json.loads(done.read_text())
        value["source_sha256"]["runner.py"]["sha256"] = "b" * 64
        _write(done, value)
        digest = q.sha(done)
    elif mutation == "numerical":
        value = json.loads((tmp_path / "RESERVED.json").read_text())
        value["numerical_policy"]["torch_seed"] += 1
        _write(tmp_path / "RESERVED.json", value)
    elif mutation == "lease":
        value = json.loads((tmp_path / "RESERVED.json").read_text())
        del value["leases"]["gpus"]["7"]
        _write(tmp_path / "RESERVED.json", value)
    else:
        _write(tmp_path / "PARTIAL.json", {})
    with pytest.raises(ValueError):
        verifier.verify_vjp_qualification(done, digest)


def test_wrong_external_done_pin_rejected_before_artifact_parse(
    tmp_path: Path, qualification_contract: dict[str, Any]
) -> None:
    done, _digest = _fixture(tmp_path, qualification_contract)
    with pytest.raises(ValueError, match="actual external completed DONE digest"):
        verifier.verify_vjp_qualification(done, "f" * 64)
