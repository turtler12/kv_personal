"""CPU tests for the independent tiny-MLP qualification replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import verify_qwen_mlp_qualification_v1 as verifier


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _fixture(tmp_path: Path, *, relocated: bool = False) -> tuple[Path, str]:
    sources = verifier.qualification.source_index()
    if relocated:
        sources = {
            group: {
                name: {**item, "path": f"/historical/{group}/{Path(item['path']).name}"}
                for name, item in entries.items()
            }
            for group, entries in sources.items()
        }
    reservation = {
        "schema_version": verifier.QUALIFICATION_SCHEMA,
        "status": "reserved",
        "started": 1.0,
        "sources": sources,
        "policy": verifier.qualification.POLICY,
        "policy_sha256": verifier.POLICY_SHA256,
        **verifier.qualification.FLAGS,
    }
    _write(tmp_path / "RESERVED.json", reservation)
    records = [
        {"config": config, "comparisons_passed": True}
        for config in verifier.qualification.configurations()
    ]
    report_hashes = {}
    for index, record in enumerate(records):
        path = tmp_path / "reports" / f"configuration-{index:02d}.json"
        _write(path, {"schema_version": verifier.QUALIFICATION_SCHEMA, **record})
        report_hashes[path.name] = verifier.qualification.sha(path)
    result = {
        **reservation,
        "status": "comparisons_passed",
        "finished": 2.0,
        "comparisons_passed": True,
        "records": records,
        "reports_sha256": report_hashes,
        "reservation_sha256": verifier.qualification.sha(tmp_path / "RESERVED.json"),
    }
    _write(tmp_path / "RESULT.json", result)
    done = {
        "schema_version": verifier.QUALIFICATION_SCHEMA,
        "status": "tiny_mlp_operation_qualified",
        "comparisons_passed": True,
        "configurations": 8,
        "result_sha256": verifier.qualification.sha(tmp_path / "RESULT.json"),
        "reports_sha256": report_hashes,
        "reservation_sha256": verifier.qualification.sha(tmp_path / "RESERVED.json"),
        "policy_sha256": verifier.POLICY_SHA256,
        "finished": 3.0,
        **verifier.qualification.FLAGS,
    }
    _write(tmp_path / "DONE.json", done)
    return tmp_path / "DONE.json", verifier.qualification.sha(tmp_path / "DONE.json")


def test_complete_raw_eight_replay_accepts_relocated_historical_sources(
    tmp_path: Path,
) -> None:
    done, digest = _fixture(tmp_path, relocated=True)
    proof = verifier.verify_mlp_qualification(
        done, digest, frozen_done_sha256=digest
    )
    assert proof["done_sha256"] == digest
    assert proof["configurations"] == 8
    assert proof["source_sha256"] != proof["current_runtime_source_sha256"]
    assert {
        group: {name: item["sha256"] for name, item in entries.items()}
        for group, entries in proof["source_sha256"].items()
    } == {
        group: {name: item["sha256"] for name, item in entries.items()}
        for group, entries in proof["current_runtime_source_sha256"].items()
    }


def test_default_production_pin_is_closed_until_real_done_exists(tmp_path: Path) -> None:
    done, digest = _fixture(tmp_path)
    assert verifier.QUALIFICATION_DONE_SHA256 is None
    with pytest.raises(ValueError, match="pin is unresolved"):
        verifier.verify_mlp_qualification(done, digest)


@pytest.mark.parametrize("mutation", ["report", "source", "terminal", "policy"])
def test_replay_rejects_tampering(tmp_path: Path, mutation: str) -> None:
    done, digest = _fixture(tmp_path)
    if mutation == "report":
        path = tmp_path / "reports/configuration-03.json"
        value = json.loads(path.read_text())
        value["comparisons_passed"] = False
        path.write_text(json.dumps(value))
    elif mutation == "source":
        result = json.loads((tmp_path / "RESULT.json").read_text())
        result["sources"]["campaign"][next(iter(result["sources"]["campaign"]))][
            "sha256"
        ] = "0" * 64
        _write(tmp_path / "RESULT.json", result)
    elif mutation == "terminal":
        (tmp_path / "PARTIAL.json").write_text("{}")
    else:
        result = json.loads((tmp_path / "RESULT.json").read_text())
        result["policy"]["chunk_tokens"] = 2048
        _write(tmp_path / "RESULT.json", result)
    with pytest.raises(ValueError):
        verifier.verify_mlp_qualification(done, digest, frozen_done_sha256=digest)

