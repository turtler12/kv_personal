from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import freeze_data as subject


def _write(path: Path, value: object) -> str:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    verdict: str = subject.FIT_ACCEPTANCE_VERDICT,
):
    config = {"schema": "olmo-granite-adapter-fit-config/v1", "seed": 7}
    config_path = tmp_path / "fit-config.json"
    config_sha = _write(config_path, config)
    result_path = tmp_path / "result.json"
    _write(
        result_path,
        {
            "schema": "olmo-granite-adapter-fit-result/v1",
            "config_sha256": config_sha,
            "fit_gate": {"passed": True, "classification": "FIT_IMPROVED"},
            **subject.FLAGS,
        },
    )
    physical_path = tmp_path / "physical.json"
    _write(
        physical_path,
        {
            "schema": "olmo-granite-adapter-fit-physical-closure/v1",
            "verdict": "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE",
            "classification": "FIT_IMPROVED",
            "config": _binding(config_path),
            "result": _binding(result_path),
            **subject.FLAGS,
        },
    )
    acceptance = {
        "schema": subject.FIT_ACCEPTANCE_SCHEMA,
        "verdict": verdict,
        "classification": "FIT_IMPROVED",
        "approved": True,
        "config_sha256": config_sha,
        "result": _binding(result_path),
        "physical_closure": _binding(physical_path),
        **subject.FLAGS,
    }
    acceptance_path = tmp_path / "fit-acceptance.json"
    acceptance_sha = _write(acceptance_path, acceptance)
    monkeypatch.setattr(subject, "FIT_ACCEPTANCE_SHA256", acceptance_sha)
    return acceptance_path, acceptance_sha, config_path, config_sha


def test_positive_gate_requires_exact_config_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acceptance, acceptance_sha, config, config_sha = _gate(tmp_path, monkeypatch)
    observed = subject.validate_fit_gate(acceptance, acceptance_sha, config, config_sha)
    assert observed[0]["classification"] == "FIT_IMPROVED"
    bad = json.loads(acceptance.read_text())
    bad["config_sha256"] = "0" * 64
    acceptance_sha = _write(acceptance, bad)
    monkeypatch.setattr(subject, "FIT_ACCEPTANCE_SHA256", acceptance_sha)
    with pytest.raises(subject.FreezeError, match="bind the exact"):
        subject.validate_fit_gate(acceptance, acceptance_sha, config, config_sha)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"verdict": "PASS_EXECUTION_VALID_NEGATIVE_FIT_RESULT"}, "not independently"),
        ({"classification": "FIT_NOT_DEMONSTRATED"}, "not prospectively positive"),
        ({"quality_certified": True}, "quality_certified changed"),
    ],
)
def test_nonpositive_or_claiming_acceptance_is_rejected_before_output(
    tmp_path: Path,
    mutation: dict[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acceptance, _, config, config_sha = _gate(tmp_path, monkeypatch)
    value = json.loads(acceptance.read_text())
    value.update(mutation)
    acceptance_sha = _write(acceptance, value)
    monkeypatch.setattr(subject, "FIT_ACCEPTANCE_SHA256", acceptance_sha)
    output = tmp_path / "frozen"
    with pytest.raises(subject.FreezeError, match=message):
        subject.freeze(
            fit_acceptance=acceptance,
            fit_acceptance_sha256=acceptance_sha,
            fit_config=config,
            fit_config_sha256=config_sha,
            output=output,
            render_validator=lambda *_: None,
        )
    assert not output.exists()


@pytest.mark.parametrize("failure", ("missing", "wrong_hash", "wrong_schema"))
def test_fit_evidence_must_be_real_and_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    acceptance, _, config, config_sha = _gate(tmp_path, monkeypatch)
    value = json.loads(acceptance.read_text())
    if failure == "missing":
        Path(value["result"]["path"]).unlink()
        message = "evidence is missing"
    elif failure == "wrong_hash":
        value["physical_closure"]["sha256"] = "f" * 64
        message = "evidence binding changed"
    else:
        result_path = Path(value["result"]["path"])
        result = json.loads(result_path.read_text())
        result["schema"] = "wrong/v1"
        _write(result_path, result)
        value["result"] = _binding(result_path)
        physical_path = Path(value["physical_closure"]["path"])
        physical = json.loads(physical_path.read_text())
        physical["result"] = _binding(result_path)
        _write(physical_path, physical)
        value["physical_closure"] = _binding(physical_path)
        message = "result schema changed"
    acceptance_sha = _write(acceptance, value)
    monkeypatch.setattr(subject, "FIT_ACCEPTANCE_SHA256", acceptance_sha)
    with pytest.raises(subject.FreezeError, match=message):
        subject.validate_fit_gate(acceptance, acceptance_sha, config, config_sha)


def test_caller_cannot_self_pin_an_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acceptance, acceptance_sha, config, config_sha = _gate(tmp_path, monkeypatch)
    monkeypatch.setattr(subject, "FIT_ACCEPTANCE_SHA256", "e" * 64)
    with pytest.raises(subject.FreezeError, match="pin changed"):
        subject.validate_fit_gate(acceptance, acceptance_sha, config, config_sha)


def test_exact_frozen_inputs_preserve_training_and_candidate_order() -> None:
    train = subject.read_json(subject.TRAIN_DATA)
    audit = subject.read_json(subject.AUDIT)
    exposure = subject.read_json(subject.EXPOSURE)
    review = subject.read_json(subject.EXPOSURE_REVIEW)
    ordered, candidates, schedule = subject.validate_fixed_inputs(
        train, audit, exposure, review
    )
    assert len(ordered) == 2048
    assert len(candidates) == 64
    assert [row["id"] for row in ordered] == [row["case_id"] for row in schedule]
    assert [row["id"] for row in candidates] == exposure["candidate_case_ids"]
    assert subject.canonical(schedule) == train["training_order_sha256"]
    assert train["initialization_ids"] != [row["case_id"] for row in schedule[:16]]


def test_fixed_input_validation_rejects_candidate_reorder() -> None:
    train = subject.read_json(subject.TRAIN_DATA)
    audit = subject.read_json(subject.AUDIT)
    exposure = subject.read_json(subject.EXPOSURE)
    review = subject.read_json(subject.EXPOSURE_REVIEW)
    audit["candidate_cases"][0], audit["candidate_cases"][1] = (
        audit["candidate_cases"][1],
        audit["candidate_cases"][0],
    )
    with pytest.raises(subject.FreezeError, match="candidate order changed"):
        subject.validate_fixed_inputs(train, audit, exposure, review)


@pytest.mark.parametrize("failure", ("duplicate", "digest"))
def test_fixed_input_validation_rejects_bad_initialization_cohort(
    failure: str,
) -> None:
    train = subject.read_json(subject.TRAIN_DATA)
    audit = subject.read_json(subject.AUDIT)
    exposure = subject.read_json(subject.EXPOSURE)
    review = subject.read_json(subject.EXPOSURE_REVIEW)
    if failure == "duplicate":
        train["initialization_ids"][1] = train["initialization_ids"][0]
        message = "unique TRAIN subset"
    else:
        train["initialization_ids_sha256"] = "0" * 64
        message = "digest changed"
    with pytest.raises(subject.FreezeError, match=message):
        subject.validate_fixed_inputs(train, audit, exposure, review)


def test_successful_internal_freeze_writes_only_four_metadata_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acceptance, acceptance_sha, config, config_sha = _gate(tmp_path, monkeypatch)
    output = tmp_path / "frozen"
    payloads = subject.freeze(
        fit_acceptance=acceptance,
        fit_acceptance_sha256=acceptance_sha,
        fit_config=config,
        fit_config_sha256=config_sha,
        output=output,
        render_validator=lambda rows, _: (
            None if len(rows) == 2112 else (_ for _ in ()).throw(AssertionError())
        ),
    )
    assert sorted(path.name for path in output.iterdir()) == sorted(payloads)
    assert set(payloads) == {
        "cases-v1.json",
        "exclusions-v1.json",
        "data-construction-v1.json",
        "data-readiness-v1.json",
    }
    readiness = json.loads((output / "data-readiness-v1.json").read_text())
    cases = json.loads((output / "cases-v1.json").read_text())
    assert readiness["launch_approved"] is False
    assert readiness["cases_sha256"] == subject.canonical(cases)
    assert len(cases["training_cases"]) == 2048
    assert len(cases["validation_cases"]) == 64
    assert cases["initialization_ids_sha256"] == subject.canonical(
        cases["initialization_ids"]
    )
    assert cases["selection_reperformed"] is False


def test_atomic_writer_removes_partial_staging_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = json.dump
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected write failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(json, "dump", fail_second)
    output = tmp_path / "frozen"
    with pytest.raises(OSError, match="injected"):
        subject.write_atomic(output, {"a.json": {}, "b.json": {}})
    assert not output.exists()
    assert not list(tmp_path.glob(".frozen.*"))
