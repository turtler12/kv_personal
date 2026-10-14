"""Lifecycle tests for the admitted smoke/development GPU wrapper; CPU only."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any, cast

import pytest

import evaluation_rows_v3 as rows
import final_evaluation_gate_v1 as gate
import run_evaluation_campaign_v2 as campaign_runner
import test_audit_evaluation_v1 as legacy
from test_audit_evaluation_v4 import GENERATION_BYTES, geometry_for


def _digest(value: str) -> str:
    return rows.hash_json({"value": value})


class FakeCampaign:
    def public_proof(self) -> dict[str, Any]:
        return {"schema_version": "fixture-training", "complete": True}


def _materialized(split: str) -> Any:
    count = rows.MODE_BASES[split]
    selected = {budget: values[:count] for budget, values in legacy.cases().items()}
    return SimpleNamespace(
        admitted=SimpleNamespace(split=split, cases_by_budget=selected, geometry=geometry_for(selected)))


def _fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    output = (tmp_path / "evaluation-campaign-v2").resolve()
    monkeypatch.setattr(campaign_runner, "OUTPUT", output)
    bundle = tmp_path / "evaluation-source"
    bundle.mkdir()
    producer = bundle / "audit_evaluation_stage_v2.py"
    producer.write_text("# independently reviewed CPU producer\n")
    runner = bundle / "run_evaluation_campaign_v2.py"
    assert campaign_runner.__file__ is not None
    shutil.copyfile(campaign_runner.__file__, runner)
    monkeypatch.setattr(campaign_runner, "__file__", str(runner))
    target = tmp_path / "target-model"
    source = tmp_path / "source-model"
    target.mkdir()
    source.mkdir()
    (target / "generation_config.json").write_bytes(GENERATION_BYTES)
    tokenizer_files = {
        name: rows.sha(target / "generation_config.json") if name == "generation_config.json"
        else _digest(f"tokenizer:{name}")
        for name in gate.TOKENIZER_FILES
    }
    config = {"source": str(source), "target": str(target), "target_runtime_config": {"yarn": 2}}
    public_inventory = {"target": {"files_sha256": tokenizer_files}, "source": {"files_sha256": {}}}
    host = SimpleNamespace(
        source_manifest=bundle / "source-manifest.json",
        source_files={producer.name: rows.sha(producer), runner.name: rows.sha(runner)},
        public_inventory=public_inventory,
        preparation_evidence={"config": config}, preparation_kwargs={"public_manifest": tmp_path / "public.json"},
        campaign=FakeCampaign(),
        public_proof=lambda: {"schema_version": "host-proof", "source": _digest("source")},
        tokenizer_loader=lambda supplied: ("source-tokenizer", legacy.LocalTokenizer()),
        materialization_kwargs=lambda: {},
    )
    expected_proofs = {name: {"reset": {"configuration": name}, "mapper_state_sha256": _digest(name)}
                       for name in rows.CHECKPOINT_CONFIGURATIONS}
    fixed = {name: {key: _digest(f"{name}:{key}") for key in gate.FIXED_PROVENANCE_FIELDS}
             for name in rows.CHECKPOINT_CONFIGURATIONS}
    events: list[Any] = []
    monkeypatch.setattr(campaign_runner.host_admission, "admit_host", lambda **kwargs: events.append(
        ("admit", kwargs)) or host)
    monkeypatch.setattr(campaign_runner.host_admission, "expected_configuration_proofs",
                        lambda supplied: events.append(("expected-proofs",)) or expected_proofs)
    monkeypatch.setattr(campaign_runner.host_admission, "fixed_provenance",
                        lambda supplied, proofs: events.append(("fixed", proofs)) or fixed)

    def materialize(**kwargs):
        events.append(("materialize", kwargs["split"]))
        return _materialized(kwargs["split"])

    monkeypatch.setattr(campaign_runner.materializer, "materialize", materialize)
    runtime = SimpleNamespace(mapper=object())

    def load_runtime(*args, **kwargs):
        events.append(("load-runtime", args, kwargs))
        assert (output / "frozen-protocol.json").is_file()
        assert not (output / "smoke").exists() and not (output / "development").exists()
        return runtime

    monkeypatch.setattr(campaign_runner.runtime_module.LongContextRuntime, "from_pretrained", load_runtime)
    monkeypatch.setattr(campaign_runner.execution, "prepare_configuration_proofs",
                        lambda supplied, admitted: events.append(("actual-proofs",)) or expected_proofs)
    monkeypatch.setattr(campaign_runner.torch.cuda, "is_initialized", lambda: False)

    def guard(supplied_host, supplied_runtime):
        assert supplied_host is host and supplied_runtime is runtime
        events.append(("guard",))
        return {"runtime": "verified"}

    monkeypatch.setattr(campaign_runner.host_admission, "runtime_guard", guard)

    def execute_stage(**kwargs):
        split = kwargs["split"]
        events.append(("stage", split))
        assert rows.sha(kwargs["protocol_path"]) == kwargs["expected_protocol_sha256"]
        kwargs["runtime_guard"]()
        stage = kwargs["output"]
        stage.mkdir()
        (stage / "DONE.json").write_text(json.dumps({"split": split, "rows": rows.planned_rows(split)}) + "\n")
        return {"split": split, "raw_rows": rows.planned_rows(split), "quality_threshold_applied": False}

    monkeypatch.setattr(campaign_runner.execution, "execute_stage", execute_stage)
    monkeypatch.setattr(campaign_runner.host_admission.training, "verify_public_model_inventory",
                        lambda path, supplied: events.append(("public-inventory",)) or public_inventory)
    return output, host, expected_proofs, events


def _run(tmp_path: Path, fixture):
    output, host, _proofs, _events = fixture
    return campaign_runner.run_development(
        root=tmp_path.resolve(), source_manifest=host.source_manifest,
        expected_source_manifest_sha256=_digest("source-manifest"),
        expected_training_terminal_sha256={key: _digest(key)
                                           for key in campaign_runner.host_admission.checkpoints.TERMINAL_KEYS},
        output=output)


def test_smoke_precedes_development_and_protocol_freezes_before_runtime_outcomes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fixture = _fixture(monkeypatch, tmp_path)
    output, _host, proofs, events = fixture
    result = _run(tmp_path, fixture)
    assert result["status"] == "development_complete_audit_pending"
    assert result["quality_threshold_applied"] is False and result["final_data_accessed"] is False
    assert [event[:2] for event in events if event[0] in {"materialize", "stage"}] == [
        ("materialize", "smoke"), ("materialize", "development"),
        ("stage", "smoke"), ("stage", "development"),
    ]
    assert events.index(("actual-proofs",)) < events.index(("stage", "smoke"))
    assert json.loads((output / "EXPECTED-CONFIGURATIONS.json").read_bytes()) == proofs
    assert json.loads((output / "ACTUAL-CONFIGURATIONS.json").read_bytes()) == proofs
    protocol = json.loads((output / "frozen-protocol.json").read_bytes())
    assert set(protocol) == campaign_runner.execution.PROTOCOL_FIELDS
    assert protocol["cpu_audit_producer_sha256"] == rows.sha(
        fixture[1].source_manifest.parent / "audit_evaluation_stage_v2.py")
    assert not (output / "final").exists() and not (output / "materialized-final").exists()
    assert json.loads((output / "DONE.json").read_bytes())["independent_cpu_audit_complete"] is False


def test_protocol_rejects_cpu_producer_outside_reviewed_source_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fixture = _fixture(monkeypatch, tmp_path)
    _output, host, proofs, _events = fixture
    foreign = tmp_path / "audit_evaluation_stage_v2.py"
    foreign.write_text("# foreign\n")
    with pytest.raises(ValueError, match="CPU producer is outside"):
        campaign_runner.protocol_payload(
            host=cast(campaign_runner.host_admission.HostAdmission, host),
            fixed={name: {} for name in proofs}, development=_materialized("development"),
            target_tokenizer=legacy.LocalTokenizer(), cpu_producer_path=foreign)


@pytest.mark.parametrize("mutation", ["relocated", "missing-digest"])
def test_campaign_runner_must_be_present_at_verified_bundle_origin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str,
) -> None:
    fixture = _fixture(monkeypatch, tmp_path)
    output, host, _proofs, events = fixture
    if mutation == "relocated":
        foreign = tmp_path / "run_evaluation_campaign_v2.py"
        foreign.write_text("# relocated\n")
        monkeypatch.setattr(campaign_runner, "__file__", str(foreign))
    else:
        host.source_files.pop("run_evaluation_campaign_v2.py")
    with pytest.raises(ValueError, match="runner is outside"):
        _run(tmp_path, fixture)
    assert [event[0] for event in events] == ["admit"]
    assert not output.exists()


def test_cpu_expected_and_gpu_actual_configuration_mismatch_fails_before_smoke(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fixture = _fixture(monkeypatch, tmp_path)
    output, _host, expected, events = fixture
    changed = json.loads(json.dumps(expected))
    changed["train-8192"]["mapper_state_sha256"] = "f" * 64
    monkeypatch.setattr(campaign_runner.execution, "prepare_configuration_proofs",
                        lambda runtime, campaign: changed)
    with pytest.raises(ValueError, match="actual mapper resets differ"):
        _run(tmp_path, fixture)
    assert not any(event[0] == "stage" for event in events)
    failed = json.loads((output / "FAILED.json").read_bytes())
    assert failed["partial_artifacts_preserved"] is True
    assert not (output / "final").exists()


def test_stage_failure_is_preserved_and_fixed_namespace_refuses_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fixture = _fixture(monkeypatch, tmp_path)
    output, _host, _proofs, events = fixture

    def fail_smoke(**kwargs):
        events.append(("stage", kwargs["split"]))
        raise RuntimeError("injected smoke failure")

    monkeypatch.setattr(campaign_runner.execution, "execute_stage", fail_smoke)
    with pytest.raises(RuntimeError, match="injected smoke failure"):
        _run(tmp_path, fixture)
    failed = json.loads((output / "FAILED.json").read_bytes())
    assert failed["status"] == "failed" and failed["partial_artifacts_preserved"] is True
    assert [event for event in events if event[0] == "stage"] == [("stage", "smoke")]
    assert not (output / "development").exists() and not (output / "final").exists()
    before = (output / "FAILED.json").read_bytes()
    with pytest.raises(ValueError, match="new fixed evaluation campaign namespace"):
        _run(tmp_path, fixture)
    assert (output / "FAILED.json").read_bytes() == before
