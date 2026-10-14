"""Artifact lifecycle tests; actual named-split validation has its own CPU suite."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import admit_evaluation_cases_v1 as admission
import materialize_admitted_evaluation_v3 as materializer
from test_audit_evaluation_v1 import cases


def arguments(tmp_path: Path, split: str = "smoke") -> dict:
    return dict(output=tmp_path / "materialized", split=split, preparation=tmp_path / "prepared",
                audit=tmp_path / "audit", expected_auditor_sha256="a" * 64,
                public_manifest=tmp_path / "public.json", preparer_path=tmp_path / "preparer.py",
                source_manifest=tmp_path / "source.json", selection_path=tmp_path / "selection.json",
                selection_done=tmp_path / "selection-DONE.json",
                selection_reservation=tmp_path / "selection-RESERVED.json",
                selector_source=tmp_path / "selector.py", tokenizer_loader=lambda _config: (None, None))


def supplied_cases(tmp_path: Path) -> admission.AdmittedEvaluationCases:
    selected = {budget: values[:2] for budget, values in cases().items()}
    for values in selected.values():
        for case in values:
            case.update(prefix="PRIVATE_PAYLOAD_SENTINEL", original_identity_sha256="a" * 64,
                        wrong_identity_sha256="b" * 64)
    proof = admission.PreparationEvidence(
        config={}, config_sha256="a" * 64, projection_sha256="b" * 64,
        preparation_done_sha256="c" * 64, freshness_attestation_sha256="d" * 64,
        freshness_done_sha256="e" * 64, named_private_cases_path=tmp_path / "private-smoke.jsonl",
        named_private_cases_sha256="f" * 64, split="smoke", preparer_path=tmp_path / "preparer.py")
    geometry = {(budget, index): {"source_tokens": budget - 20, "wrong_source_tokens": budget - 20,
                                 "target_prefix_tokens": budget - 20, "wrong_target_prefix_tokens": budget - 20,
                                 "suffix_tokens": 7, "empty_tokens": 1}
                for budget in materializer.rows.BUDGETS for index in range(2)}
    return admission.AdmittedEvaluationCases(
        "smoke", selected, materializer.selection.hash_projection(split="smoke", materialized=selected),
        geometry, proof)


def test_real_selected_artifacts_are_hash_bound_and_safe_allowlist_excludes_private(monkeypatch, tmp_path) -> None:
    supplied = supplied_cases(tmp_path)
    events = []
    args = arguments(tmp_path)

    def admit(**_kwargs):
        assert not args["output"].exists()
        events.append("metadata")
        return supplied.evidence

    def load(evidence, **_kwargs):
        assert evidence is supplied.evidence and events == ["metadata"]
        receipt = json.loads((args["output"] / "ADMISSION.json").read_text())
        assert receipt["named_split_metadata_admitted_before_private_read"] is True
        events.append("private")
        return supplied

    monkeypatch.setattr(admission, "admit_named_split", admit)
    monkeypatch.setattr(admission, "load_admitted_split", load)
    result = materializer.materialize(**args)
    assert events == ["metadata", "private"]
    done = json.loads((result.output / "DONE.json").read_text())
    private = result.output / "private/selected-cases.jsonl"
    assert "PRIVATE_PAYLOAD_SENTINEL" in private.read_text()
    assert len(private.read_text().splitlines()) == 10
    assert private.stat().st_mode & 0o777 == 0o400
    assert result.selected_private_cases_sha256 == materializer.rows.sha(private)
    assert done["selected_private_cases_sha256"] == result.selected_private_cases_sha256
    assert result.materialization_done_sha256 == materializer.rows.sha(result.output / "DONE.json")
    for name in materializer.SAFE_ARTIFACTS:
        assert "PRIVATE_PAYLOAD_SENTINEL" not in (result.output / name).read_text()
        if name != "DONE.json":
            assert done["safe_artifacts_sha256"][name] == materializer.rows.sha(result.output / name)
    with pytest.raises(ValueError, match="new canonical output"):
        materializer.materialize(**args)
    assert events == ["metadata", "private"]


def test_final_refuses_before_admission_output_or_any_file_access(monkeypatch, tmp_path) -> None:
    def forbidden(**_kwargs):
        raise AssertionError("metadata/private admission must not run")
    monkeypatch.setattr(admission, "admit_named_split", forbidden)
    monkeypatch.setattr(admission, "load_admitted_split", forbidden)
    with pytest.raises(admission.AdmissionError, match="final"):
        materializer.materialize(**arguments(tmp_path, "final"))
    assert list(tmp_path.iterdir()) == []


def test_failed_private_validation_preserves_attempt_without_error_payload(monkeypatch, tmp_path) -> None:
    supplied = supplied_cases(tmp_path)
    monkeypatch.setattr(admission, "admit_named_split", lambda **_kwargs: supplied.evidence)
    def failed(*_args, **_kwargs):
        raise ValueError("PRIVATE_PAYLOAD_SENTINEL")
    monkeypatch.setattr(admission, "load_admitted_split", failed)
    args = arguments(tmp_path)
    with pytest.raises(ValueError, match="PRIVATE_PAYLOAD_SENTINEL"):
        materializer.materialize(**args)
    failed_path = args["output"] / "FAILED.json"
    assert failed_path.is_file() and not (args["output"] / "DONE.json").exists()
    assert "PRIVATE_PAYLOAD_SENTINEL" not in failed_path.read_text()
    assert (args["output"] / "ADMISSION.json").is_file()
    with pytest.raises(ValueError, match="new canonical output"):
        materializer.materialize(**args)


def test_failed_metadata_admission_never_opens_private_or_creates_output(monkeypatch, tmp_path) -> None:
    def failed(**_kwargs):
        raise admission.AdmissionError("bad freshness chain")
    def forbidden(*_args, **_kwargs):
        raise AssertionError("private file touched")
    monkeypatch.setattr(admission, "admit_named_split", failed)
    monkeypatch.setattr(admission, "load_admitted_split", forbidden)
    with pytest.raises(admission.AdmissionError, match="freshness"):
        materializer.materialize(**arguments(tmp_path))
    assert list(tmp_path.iterdir()) == []
