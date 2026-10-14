"""Artifact lifecycle tests; actual named-split validation has its own CPU suite."""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

import pytest

import admit_evaluation_cases_v2 as admission
import materialize_admitted_evaluation_v4 as materializer
from test_audit_evaluation_v1 import cases
from test_admit_evaluation_cases_v2 import final_fixture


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


def test_final_materializes_all_320_cases_once_and_exports_only_safe_attempt_receipts(monkeypatch, tmp_path):
    admit_args, _evidence, calls = final_fixture(monkeypatch, tmp_path)
    request = admit_args["final_request"]
    args = arguments(tmp_path, "final")
    for field in ("preparation", "audit", "expected_auditor_sha256", "public_manifest", "preparer_path",
                  "source_manifest", "selection_done", "selection_reservation", "selector_source"):
        args[field] = admit_args[field]
    args.update(output=admission.ROOT / "final-materialized", final_request=request,
                selection_path=admit_args["selection"])
    selected = cases()
    for values in selected.values():
        for case in values:
            case.update(prefix="PRIVATE_PAYLOAD_SENTINEL", original_identity_sha256="a" * 64,
                        wrong_identity_sha256="b" * 64)
    def load(evidence, **_kwargs):
        assert evidence.final_attempt is not None
        assert (evidence.final_attempt.directory / "MEASUREMENT-READ-RESERVED.json").is_file()
        assert (args["output"] / "ADMISSION.json").is_file()
        calls.append("private-measurement")
        return admission.AdmittedEvaluationCases(
            "final", selected, materializer.selection.hash_projection(split="final", materialized=selected),
            {}, evidence)
    monkeypatch.setattr(admission, "_load_admitted_content", load)
    result = materializer.materialize(**args)
    assert result.final_gate_sha256 and result.final_reservation_sha256
    done = json.loads((result.output / "DONE.json").read_text())
    assert done["selected_cases"] == 320
    assert len((result.output / "private/selected-cases.jsonl").read_text().splitlines()) == 320
    assert done["final_gate_sha256"] == result.final_gate_sha256
    assert len(done["safe_artifacts_sha256"]) == 11
    for name in materializer.safe_artifacts_for_split("final"):
        path = result.output / name
        assert "PRIVATE_PAYLOAD_SENTINEL" not in path.read_text()
        if name != "DONE.json":
            assert done["safe_artifacts_sha256"][name] == materializer.rows.sha(path)
        if name.startswith("final-attempt/"):
            assert path.read_bytes() == (admission.ROOT / admission.FINAL_ATTEMPT_NAME / path.name).read_bytes()
    # A different output name cannot create another campaign-wide final attempt.
    args["output"] = admission.ROOT / "another-materialization"
    with pytest.raises(FileExistsError):
        materializer.materialize(**args)
    assert calls.count("private-measurement") == 1
    assert not args["output"].exists()


def test_final_output_is_not_inspected_until_gate_and_lease_admission(monkeypatch, tmp_path):
    args = arguments(tmp_path, "final")
    admit_args, _evidence, _calls = final_fixture(monkeypatch, tmp_path)
    args.update(final_request=admit_args["final_request"])
    def reject_gate(**_kwargs):
        raise admission.final_gate.FinalAdmissionError("development evidence missing")
    monkeypatch.setattr(admission.final_gate, "verify_final_admission", reject_gate)
    original_resolve = Path.resolve
    def checked_resolve(path, *values, **kwargs):
        assert path != args["output"], "final output inspected before gate"
        return original_resolve(path, *values, **kwargs)
    monkeypatch.setattr(Path, "resolve", checked_resolve)
    with pytest.raises(admission.final_gate.FinalAdmissionError, match="development evidence"):
        materializer.materialize(**args)
    assert not args["output"].exists()


def test_final_live_guard_runs_again_before_private_measurement(monkeypatch, tmp_path):
    args, _evidence, _calls = final_fixture(monkeypatch, tmp_path)
    guarded = []
    def guard(_receipt):
        guarded.append(True)
        if len(guarded) == 2:
            raise ValueError("lease no longer held")
    request = replace(args["final_request"], verify_live_wrapper=guard)
    args["final_request"] = request
    evidence = admission.admit_named_split(**args)
    monkeypatch.setattr(admission, "_load_admitted_content", lambda *_args, **_kwargs: pytest.fail("private read"))
    with pytest.raises(ValueError, match="lease no longer held"):
        admission.load_admitted_split(evidence, tokenizer_loader=lambda _: (None, None), final_request=request)
    assert guarded == [True, True]
    assert evidence.final_attempt is not None
    assert not (evidence.final_attempt.directory / "MEASUREMENT-READ-RESERVED.json").exists()
