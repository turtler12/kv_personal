from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.competitor_gap_gate import (
    DEFAULT_TARGETS,
    DEFAULT_TARGETS_SHA256,
    GateError,
    compare,
    main,
    render,
    report,
)
from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import ALL_EVALS


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def _targets(tmp_path: Path) -> Path:
    return _write(tmp_path / "targets.json", {
        "format": "qwen38-competitor-targets-v1",
        "strictly_beat": True,
        "targets": {
            "eval-a": {"benchmark": "A", "score": "0.500"},
            "eval-b": {"benchmark": "B", "score": "0.75"},
        },
    })


def _scorecard(tmp_path: Path, scores: dict[str, object]) -> Path:
    return _write(tmp_path / "scorecard.json", {
        "format": "qwen38-source-scorecard-v1",
        "scores": scores,
    })


def test_frozen_targets_cover_exact_canonical_suite() -> None:
    payload = json.loads(DEFAULT_TARGETS.read_text())
    assert hashlib.sha256(DEFAULT_TARGETS.read_bytes()).hexdigest() == DEFAULT_TARGETS_SHA256
    assert tuple(payload["targets"]) == ALL_EVALS
    assert len(payload["targets"]) == 13
    assert all(entry["provenance"] for entry in payload["targets"].values())


def test_exact_deficits_missing_and_equality_fail(tmp_path: Path) -> None:
    gaps = compare(_scorecard(tmp_path, {"eval-a": {"score": "0.500"}}), _targets(tmp_path))
    assert gaps[0].passed is False
    assert gaps[0].delta == Decimal("0.000")
    assert gaps[0].deficit == Decimal("0.000")
    assert gaps[1].source is None
    assert gaps[1].passed is False
    text = render(gaps)
    assert "FAIL\teval-a\tA\t0.500\t0.500\t0.000\t0.000" in text
    assert "FAIL\teval-b\tB\tMISSING\t0.75\tMISSING\tMISSING" in text
    assert text.endswith("SUMMARY\t0/2 targets strictly beaten\tstatus=FAIL\n")


def test_all_targets_must_be_strictly_beaten(tmp_path: Path) -> None:
    gaps = compare(_scorecard(tmp_path, {"eval-a": "0.5001", "eval-b": 0.751}), _targets(tmp_path))
    assert all(gap.passed for gap in gaps)
    assert [gap.delta for gap in gaps] == [Decimal("0.0001"), Decimal("0.001")]
    payload = report(gaps)
    assert payload["status"] == "pass"
    assert payload["passed"] == payload["required"] == 2
    assert payload["gaps"][0]["delta"] == "0.0001"


def test_rejects_unknown_scores_bad_numbers_and_symlinks(tmp_path: Path) -> None:
    targets = _targets(tmp_path)
    with pytest.raises(GateError, match="unknown benchmark ids: extra"):
        compare(_scorecard(tmp_path, {"eval-a": 1, "extra": 1}), targets)

    _scorecard(tmp_path, {"eval-a": "NaN"})
    with pytest.raises(GateError, match="must be finite"):
        compare(tmp_path / "scorecard.json", targets)

    real = _write(tmp_path / "real.json", {"format": "qwen38-source-scorecard-v1", "scores": {}})
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(GateError, match="regular non-symlink"):
        compare(link, targets)


def test_cli_exit_codes_and_no_clobber_json_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    targets = _targets(tmp_path)
    failing = _scorecard(tmp_path, {"eval-a": "0.4", "eval-b": "0.8"})
    output = tmp_path / "gap.json"
    assert main([str(failing), "--json-output", str(output)], targets_path=targets) == 1
    assert json.loads(output.read_text())["status"] == "fail"
    assert "1/2 targets strictly beaten" in capsys.readouterr().out

    assert main([str(failing), "--json-output", str(output)], targets_path=targets) == 2
    assert "refusing to replace JSON report" in capsys.readouterr().err

    passing = _write(tmp_path / "passing.json", {
        "format": "qwen38-source-scorecard-v1",
        "scores": {"eval-a": "0.6", "eval-b": "0.8"},
    })
    assert main([str(passing)], targets_path=targets) == 0
