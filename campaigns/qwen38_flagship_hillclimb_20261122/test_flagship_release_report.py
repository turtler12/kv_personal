from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import flagship_release_report as tool


def test_builds_complete_checksum_pinned_fail_closed_report() -> None:
    report = tool.build_report()
    tool.validate_report(report)

    assert report["release_status"] == "blocked_fail_closed"
    assert report["claim"]["claim_13_of_13"] is False
    assert "Refuse to claim 13/13" in report["claim"]["explicit_refusal"]
    assert len(report["target_outcomes"]) == 13
    assert sum(row["comparable"] for row in report["target_outcomes"]) == 12
    assert all(row["status"] == "pass" for row in report["target_outcomes"] if row["comparable"])
    assert report["math_route"]["strict_score"] == "484/500"
    assert report["math_route"]["score"] == "0.968"
    assert report["evidence"]["verified_math_route"] == {
        "path": str(tool.MATH_ROUTE_PATH),
        "sha256": tool.MATH_ROUTE_SHA256,
    }
    assert report["final_preserved_state"] == {
        "gpu0": {"state": "idle", "work_preserved": True},
        "gpu1": {"protected_compute_pid": 20268, "pid_preserved": True},
    }
    assert report["evidence"]["mrcr_no_go"]["sha256"] == tool.file_sha256(tool.MRCR_NO_GO_PATH)
    assert report["evidence"]["mrcr_comparability_audit"]["sha256"] == tool.file_sha256(
        tool.MRCR_COMPARABILITY_PATH
    )


def test_validator_rejects_load_bearing_claim_or_checksum_drift() -> None:
    report = tool.build_report()
    mutations = []

    claim = copy.deepcopy(report)
    claim["claim"]["claim_13_of_13"] = True
    mutations.append(claim)

    mrcr = copy.deepcopy(report)
    next(row for row in mrcr["target_outcomes"] if row["eval_id"] == "parity_mrcr200@off")[
        "comparable"
    ] = True
    mutations.append(mrcr)

    checksum = copy.deepcopy(report)
    checksum["evidence"]["mrcr_no_go"]["sha256"] = "0" * 64
    mutations.append(checksum)

    math_checksum = copy.deepcopy(report)
    math_checksum["evidence"]["verified_math_route"]["sha256"] = "0" * 64
    mutations.append(math_checksum)

    gpu = copy.deepcopy(report)
    gpu["final_preserved_state"]["gpu1"]["protected_compute_pid"] = 1
    mutations.append(gpu)

    math = copy.deepcopy(report)
    math["math_route"]["strict_score"] = "483/500"
    mutations.append(math)

    for mutated in mutations:
        with pytest.raises(tool.ReportError):
            tool.validate_report(mutated)


def test_write_once_is_deterministic_and_refuses_clobber(tmp_path: Path) -> None:
    report = tool.build_report()
    output = tmp_path / "release.json"
    tool.write_once(output, report)
    first = output.read_bytes()
    tool.write_once(output, report)
    assert output.read_bytes() == first
    assert json.loads(first) == report

    output.chmod(0o644)
    output.write_text("{}\n")
    with pytest.raises(tool.ReportError, match="refusing to clobber"):
        tool.write_once(output, report)
