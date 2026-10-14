"""Synthetic CPU final replay; no campaign private data or GPU work."""
from __future__ import annotations

import copy
from dataclasses import fields, replace
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest

import audit_final_evaluation_stage_v1 as producer
import test_audit_evaluation_stage_v1 as previous
import test_admit_evaluation_cases_v1 as questions_fixture

common, gate, rows = producer.common, producer.gate, producer.rows


def write(path: Path, value: Any) -> None:
    if path.exists():
        path.chmod(0o600)  # Deliberate adversarial mutations of synthetic receipts.
    path.write_bytes(common.encoded(value))


@pytest.fixture(scope="module")
def scientific():
    return cast(Any, previous.scientific).__wrapped__()


def fixture(tmp_path, monkeypatch, scientific, *, real_rows=False, early_wrapper=False):
    f = previous.fixture(tmp_path, monkeypatch, scientific, rows_needed=True if real_rows else "structural")
    if not real_rows:
        monkeypatch.setattr(producer.audit, "audit_rows", lambda *_args, **_kwargs: f.report)
    common.run(**f.kwargs)
    pins = gate.FinalGatePins(f.kwargs["expected_protocol_sha256"], f.kwargs["expected_development_done_sha256"],
                             rows.sha(f.kwargs["output"] / "DONE.json"))
    gate_result = gate.verify_final_admission(artifacts=previous.bundle(f), pins=pins, replay_inputs=f.replay)
    f.host.source_files["run_final_evaluation_v1.py"] = "3" * 64
    monkeypatch.setattr(producer, "_sources", lambda *_args: None)
    final_private = tmp_path / "original-final.jsonl"
    final_private.write_bytes(b"synthetic original final fixture, never an actual private campaign file\n")
    final_evidence = replace(f.evidence, split="final", named_private_cases_path=final_private,
                             named_private_cases_sha256=rows.sha(final_private))
    final_loaded = replace(f.loaded, split="final", evidence=final_evidence,
                           safe_projection=producer.materializer.selection.hash_projection(
                               split="final", materialized=f.loaded.cases_by_budget))
    attempt = tmp_path / producer.measurement.FINAL_ATTEMPT_NAME
    attempt.mkdir()
    write(attempt / "FINAL-ADMITTED.json", gate_result)
    write(attempt / "WRAPPER-ADMISSION.json", {
        "schema_version": producer.measurement.FINAL_WRAPPER_SCHEMA, "campaign_root": str(tmp_path),
        "preparation_directory": str(f.host.preparation_kwargs["preparation"]), "protocol_sha256": pins.protocol_sha256,
        "machine_id_sha256": gate.MACHINE_SHA256, "host_admission_sha256": "a" * 64,
        "lease_admission_sha256": "b" * 64, "source_manifest_sha256": f.host.source_manifest_sha256,
        "source_sha256": {"gate": rows.sha(Path(cast(str, gate.__file__))), "admitter": rows.sha(Path(producer.measurement.__file__)),
            "materializer": rows.sha(Path(producer.materializer.__file__)), "executor": "2" * 64, "wrapper": "3" * 64},
        "created_at": 20 if early_wrapper else time.time()})
    write(attempt / "RESERVED.json", {"schema_version": producer.measurement.SCHEMA, "status": "reserved",
        "purpose": "final-measurement", "created_at": time.time(), "protocol_sha256": pins.protocol_sha256,
        "final_gate_sha256": rows.sha(attempt / "FINAL-ADMITTED.json"),
        "wrapper_admission_sha256": rows.sha(attempt / "WRAPPER-ADMISSION.json"),
        "admitter_sha256": rows.sha(Path(producer.measurement.__file__)), "private_measurement_read_started": False})
    binding = {"final_gate_sha256": rows.sha(attempt / "FINAL-ADMITTED.json"),
               "final_reservation_sha256": rows.sha(attempt / "RESERVED.json")}
    write(attempt / "METADATA-ADMITTED.json", {"schema_version": producer.measurement.SCHEMA, "split": "final",
        "preparation_config_sha256": final_evidence.config_sha256,
        "preparation_projection_sha256": final_evidence.projection_sha256,
        "preparation_done_sha256": final_evidence.preparation_done_sha256,
        "freshness_attestation_sha256": final_evidence.freshness_attestation_sha256,
        "freshness_done_sha256": final_evidence.freshness_done_sha256,
        "input_private_cases_sha256": final_evidence.named_private_cases_sha256, **binding})
    measured_evidence = producer.measurement.PreparationEvidence(
        **{field.name: getattr(final_evidence, field.name) for field in fields(producer.original.PreparationEvidence)},
        final_attempt=producer.measurement.FinalAttemptEvidence(attempt, f.host.preparation_kwargs["preparation"],
            binding["final_reservation_sha256"], binding["final_gate_sha256"], rows.sha(attempt / "WRAPPER-ADMISSION.json")))
    smoke_evidence = common._named_evidence(f.host, "smoke")
    smoke_loaded = producer.original.load_admitted_split(smoke_evidence, tokenizer_loader=f.host.tokenizer_loader)
    measured_smoke = producer.measurement.PreparationEvidence(
        **{field.name: getattr(smoke_evidence, field.name) for field in fields(producer.original.PreparationEvidence)})
    # Exercise the real v4 serialization/copy contract while stubbing only the
    # remote metadata admission and measurement reader with synthetic cases.
    with monkeypatch.context() as m:
        m.setattr(producer.measurement, "ROOT", tmp_path)
        m.setattr(producer.measurement, "admit_named_split", lambda **kw: measured_evidence if kw["split"] == "final" else measured_smoke)
        def measuring_load(evidence, **_kwargs):
            if evidence.split == "smoke":
                return smoke_loaded
            write(attempt / "MEASUREMENT-READ-RESERVED.json", {"schema_version": producer.measurement.SCHEMA,
                "purpose": "final-measurement", "status": "reserved", "started_at": time.time(),
                "metadata_admission_sha256": rows.sha(attempt / "METADATA-ADMITTED.json"),
                "final_gate_sha256": binding["final_gate_sha256"],
                "input_private_cases_sha256": final_evidence.named_private_cases_sha256})
            write(attempt / "MEASUREMENT-READ-DONE.json", {"schema_version": producer.measurement.SCHEMA,
                "purpose": "final-measurement", "status": "complete", "finished_at": time.time(),
                "read_reservation_sha256": rows.sha(attempt / "MEASUREMENT-READ-RESERVED.json"),
                "input_private_cases_sha256": final_evidence.named_private_cases_sha256, "selected_cases": 320,
                "safe_projection_sha256": rows.hash_json(final_loaded.safe_projection),
                "independent_final_cpu_audit_still_required": True})
            return final_loaded
        m.setattr(producer.measurement, "load_admitted_split", measuring_load)
        final_materialized = producer.materializer.materialize(output=tmp_path / "materialized-final", split="final",
            tokenizer_loader=f.host.tokenizer_loader, final_request=cast(Any, object()), **f.host.preparation_kwargs)
        smoke_materialized = producer.materializer.materialize(output=tmp_path / "final-smoke", split="smoke",
            tokenizer_loader=f.host.tokenizer_loader, **f.host.preparation_kwargs)
    (final_materialized.output / "private/selected-cases.jsonl").unlink()
    (smoke_materialized.output / "private/selected-cases.jsonl").unlink()
    _binding, attempt_snapshots = producer._attempt(f.host, final_materialized.output, gate_result, final_evidence)
    specific, _ = producer._materialization(final_materialized.output, final_loaded, _binding, attempt_snapshots)
    full = {name: {**proof, **specific} for name, proof in f.fixed.items()}
    final_stage = tmp_path / "final"
    shutil.copytree(f.kwargs["development"], final_stage)
    identity = {"schema_version": common.EXECUTION_SCHEMA, "split": "final", "protocol_sha256": pins.protocol_sha256,
        "attempt": rows.hash_json({"protocol": pins.protocol_sha256, "split": "final"}),
        "machine_id_sha256": gate.MACHINE_SHA256, "executor_sha256": "2" * 64}
    write(final_stage / "RESERVED.json", {**identity, "status": "reserved", "started_at": time.time()})
    write(final_stage / "configuration-provenance.json", {"schema_version": common.EXECUTION_SCHEMA,
        "split": "final", "protocol_sha256": pins.protocol_sha256, "configuration_provenance": full})
    report = f.report
    if real_rows:
        values = [{**value, "split": "final", "provenance": full[value["checkpoint_configuration"]]} for value in scientific[0]]
        (final_stage / "rows.jsonl").write_bytes(b"".join(common.encoded(value) for value in values))
        report = producer.audit.audit_rows(values, final_loaded.cases_by_budget, f.replay.tokenizer, split="final",
            generation_config_bytes=previous.GENERATION_BYTES,
            expected_generation_config_sha256=f.replay.target_tokenizer_files_sha256["generation_config.json"],
            case_geometry=final_loaded.geometry, expected_configuration_provenance=full,
            expected_receiver_placement=producer.audit.EXPECTED_RECEIVER_PLACEMENT)
    write(final_stage / "summary.json", {"schema_version": common.EXECUTION_SCHEMA, "split": "final",
                                        **{key: report[key] for key in gate.SUMMARY_FIELDS}})
    write(final_stage / "local-row-audit.json", report)
    execution = json.loads((final_stage / "EXECUTION.json").read_bytes())
    execution.update(split="final", warmup_materialization={"done_sha256": smoke_materialized.materialization_done_sha256,
        "case_lock_sha256": rows.sha(smoke_materialized.output / "case-lock.json"),
        "admission_sha256": smoke_materialized.admission_sha256})
    execution["artifacts_sha256"] = {name: rows.sha(final_stage / name) for name in common.EXECUTION_FILES}
    write(final_stage / "EXECUTION.json", execution)
    write(final_stage / "DONE.json", {**identity, "status": "complete", "finished_at": time.time(), "exit_code": 0,
        "raw_rows": 28800, "artifact_sha256": {name: rows.sha(final_stage / filename)
                            for name, filename in common.STAGE_FILES.items() if name != "development_done"}})
    def metadata(_host):
        f.events.append("final-metadata")
        return final_evidence
    def load(evidence, *, tokenizer_loader):
        assert evidence == final_evidence
        f.events.append("final-private-read")
        tokenizer_loader(evidence.config)
        return final_loaded
    monkeypatch.setattr(producer, "_final_metadata", metadata)
    monkeypatch.setattr(producer, "_load_final_content", load)
    monkeypatch.setattr(producer.measurement, "load_admitted_split", lambda *_args, **_kw: pytest.fail("measurement loader called"))
    monkeypatch.setattr(producer.measurement, "admit_named_split", lambda **_kw: pytest.fail("measurement admission called"))
    kwargs = {key: f.kwargs[key] for key in ("root", "source_manifest", "expected_source_manifest_sha256",
        "expected_training_terminal_sha256", "protocol_path", "development")}
    kwargs.update(output=tmp_path / "final-cpu", development_cpu=f.kwargs["output"], development_pins=pins,
        final_stage=final_stage, expected_final_done_sha256=rows.sha(final_stage / "DONE.json"),
        final_materialization=final_materialized.output, smoke_materialization=smoke_materialized.output)
    f.events.clear()
    return SimpleNamespace(kwargs=kwargs, base=f, attempt=attempt, evidence=final_evidence, loaded=final_loaded,
        gate_result=gate_result, report=report, full=full)


def rehash_stage(f):
    stage = f.kwargs["final_stage"]
    execution = json.loads((stage / "EXECUTION.json").read_bytes())
    execution["artifacts_sha256"] = {name: rows.sha(stage / name) for name in common.EXECUTION_FILES}
    write(stage / "EXECUTION.json", execution)
    done = json.loads((stage / "DONE.json").read_bytes())
    done["artifact_sha256"] = {name: rows.sha(stage / filename) for name, filename in common.STAGE_FILES.items()
                                if name != "development_done"}
    write(stage / "DONE.json", done)
    f.kwargs["expected_final_done_sha256"] = rows.sha(stage / "DONE.json")


def test_complete_final_replay_keeps_negative_quality_and_never_reuses_measurement_markers(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific, real_rows=True)
    before = {path: path.read_bytes() for path in f.attempt.iterdir()}
    done = producer.run(**f.kwargs)
    assert done["status"] == "complete" and done["raw_rows"] == 28800 and done["shared_bases"] == 64
    assert done["final_data_read_for_verification_only"] and not done["measurement_markers_modified"]
    assert done["quality_threshold_applied"] is False
    assert {path: path.read_bytes() for path in f.attempt.iterdir()} == before
    assert f.base.events.index("host") < f.base.events.index("final-metadata") < f.base.events.index("final-private-read")
    assert json.loads((f.kwargs["output"] / "report.json").read_bytes()) == f.report
    for path in f.kwargs["output"].iterdir():
        assert b"PRIVATE_PREFIX_SENTINEL" not in path.read_bytes() and b"PRIVATE_SUFFIX_SENTINEL" not in path.read_bytes()
    with pytest.raises(ValueError, match="immutable"):
        producer.run(**f.kwargs)


@pytest.mark.parametrize("key", ["expected_final_done_sha256", "expected_source_manifest_sha256",
    "protocol_sha256", "development_done_sha256", "cpu_audit_done_sha256", "controller_done"])
def test_external_roots_required_before_any_host_or_final_access(tmp_path, monkeypatch, scientific, key):
    f = fixture(tmp_path, monkeypatch, scientific)
    if key in vars(f.kwargs["development_pins"]):
        f.kwargs["development_pins"] = replace(f.kwargs["development_pins"], **{key: None})
    elif key == "controller_done":
        f.kwargs["expected_training_terminal_sha256"][key] = None
    else:
        f.kwargs[key] = None
    with pytest.raises(ValueError, match="external"):
        producer.run(**f.kwargs)
    assert not f.base.events and not f.kwargs["output"].exists()


@pytest.mark.parametrize("mutation", ["missing-done", "wrong-digest", "failed", "exit-bool", "count-bool", "future", "wrong-split"])
def test_incomplete_or_contradictory_final_never_derives_final_path(tmp_path, monkeypatch, scientific, mutation):
    f = fixture(tmp_path, monkeypatch, scientific)
    stage = f.kwargs["final_stage"]
    if mutation == "missing-done":
        (stage / "DONE.json").unlink()
    elif mutation == "wrong-digest":
        f.kwargs["expected_final_done_sha256"] = "0" * 64
    elif mutation == "failed":
        write(stage / "FAILED.json", {})
    else:
        done = json.loads((stage / "DONE.json").read_bytes())
        key, value = {"exit-bool": ("exit_code", False), "count-bool": ("raw_rows", True),
                      "future": ("finished_at", time.time() + 3600), "wrong-split": ("split", "development")}[mutation]
        done[key] = value
        write(stage / "DONE.json", done)
        f.kwargs["expected_final_done_sha256"] = rows.sha(stage / "DONE.json")
    with pytest.raises(ValueError):
        producer.run(**f.kwargs)
    assert "final-metadata" not in f.base.events and not f.kwargs["output"].exists()


@pytest.mark.parametrize("mutation", ["attempt-failure", "missing-read-done", "copied-gate", "wrapper-source", "read-count"])
def test_measurement_chain_is_required_without_changing_or_consuming_it(tmp_path, monkeypatch, scientific, mutation):
    f = fixture(tmp_path, monkeypatch, scientific)
    if mutation == "attempt-failure":
        write(f.attempt / "FAILED.json", {})
    elif mutation == "missing-read-done":
        (f.attempt / "MEASUREMENT-READ-DONE.json").unlink()
    elif mutation == "copied-gate":
        write(f.kwargs["final_materialization"] / "final-attempt/FINAL-ADMITTED.json", {})
    else:
        name = "WRAPPER-ADMISSION.json" if mutation == "wrapper-source" else "MEASUREMENT-READ-DONE.json"
        value = json.loads((f.attempt / name).read_bytes())
        if mutation == "wrapper-source":
            value["source_sha256"]["wrapper"] = "0" * 64
        else:
            value["selected_cases"] = True
        write(f.attempt / name, value)
        write(f.kwargs["final_materialization"] / "final-attempt" / name, value)
    before = {path: path.read_bytes() for path in f.attempt.iterdir()}
    with pytest.raises(ValueError):
        producer.run(**f.kwargs)
    assert "final-private-read" not in f.base.events
    assert {path: path.read_bytes() for path in f.attempt.iterdir()} == before
    failed = json.loads((f.kwargs["output"] / "FAILED.json").read_bytes())
    assert failed["all_partial_artifacts_preserved"] and "error" not in failed


@pytest.mark.parametrize("mutation", ["missing-row", "full-provenance", "runtime-mlp", "warmup-case", "transition-state", "smoke-v3"])
def test_final_geometry_runtime_and_exact_products_fail_closed(tmp_path, monkeypatch, scientific, mutation):
    f = fixture(tmp_path, monkeypatch, scientific)
    stage = f.kwargs["final_stage"]
    if mutation == "missing-row":
        (stage / "rows.jsonl").write_bytes(b'{}\n' * 28799)
    elif mutation == "full-provenance":
        path = stage / "configuration-provenance.json"
        value = json.loads(path.read_bytes())
        value["configuration_provenance"]["untouched-parent"]["selected_private_cases_sha256"] = "0" * 64
        write(path, value)
    elif mutation in {"runtime-mlp", "transition-state"}:
        path = stage / "configuration-transitions.jsonl"
        values = [json.loads(line) for line in path.read_bytes().splitlines()]
        if mutation == "runtime-mlp":
            values[0]["runtime"]["native_qwen_mlp"] = False
        else:
            values[1]["mapper_state_sha256"] = "0" * 64
        path.write_bytes(b"".join(common.encoded(v) for v in values))
    elif mutation == "warmup-case":
        path = stage / "warmup.jsonl"
        values = [json.loads(line) for line in path.read_bytes().splitlines()]
        values[0]["case_id_sha256"] = "0" * 64
        path.write_bytes(b"".join(common.encoded(v) for v in values))
    else:
        path = f.kwargs["smoke_materialization"] / "geometry.json"
        value = json.loads(path.read_bytes())
        value["schema_version"] = common.materializer.SCHEMA
        write(path, value)
    rehash_stage(f)
    with pytest.raises(ValueError):
        producer.run(**f.kwargs)
    assert not (f.kwargs["output"] / "DONE.json").exists()


def test_mid_audit_private_drift_is_preserved_as_failure(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific)
    def changed(*_args, **kwargs):
        if kwargs["split"] == "final":
            f.evidence.named_private_cases_path.write_bytes(b"changed")
        return f.report
    monkeypatch.setattr(producer.audit, "audit_rows", changed)
    with pytest.raises(ValueError, match="preparation changed"):
        producer.run(**f.kwargs)
    assert (f.kwargs["output"] / "FAILED.json").exists() and not (f.kwargs["output"] / "DONE.json").exists()


def test_coherently_bound_measurement_must_follow_completed_development_audit(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific, early_wrapper=True)
    with pytest.raises(ValueError, match="preceded completed development"):
        producer.run(**f.kwargs)
    assert "final-private-read" not in f.base.events


def test_failure_receipt_appearing_during_final_replay_prevents_success(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific)
    def changed(*_args, **kwargs):
        if kwargs["split"] == "final":
            write(f.attempt / "FAILED.json", {"new": "failure"})
        return f.report
    monkeypatch.setattr(producer.audit, "audit_rows", changed)
    with pytest.raises(ValueError, match="conflicting failure"):
        producer.run(**f.kwargs)
    assert (f.kwargs["output"] / "FAILED.json").exists() and not (f.kwargs["output"] / "DONE.json").exists()


def final_private_fixture(tmp_path, monkeypatch):
    values = []
    source = questions_fixture._rows()
    for budget in rows.BUDGETS:
        template = [v for v in source if v["total_token_budget"] == budget and v["base_index"] == 0]
        for index in range(64):
            for value in template:
                values.append({**copy.deepcopy(value), "base_id": f"final-{index}", "base_index": index,
                    "id": f"final-{index}-t{budget}", "original_identity": rows.hash_json([index, "original"]),
                    "wrong_identity": rows.hash_json([index, "wrong"])})
    path = tmp_path / "private-final.jsonl"
    path.write_bytes(b"".join(common.encoded(value) for value in values))
    evidence = producer.original.PreparationEvidence({}, "a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64,
                                                    path, rows.sha(path), "final",
                                                    tmp_path / "prepare_campaign_v4.py")
    monkeypatch.setattr(producer.original, "_question_module", lambda _e: SimpleNamespace(
        questions_for_case=lambda _case: [questions_fixture._question(i) for i in range(8)]))
    return evidence, values


def test_verification_only_reader_reconstructs_320_cases_and_all_questions(tmp_path, monkeypatch):
    evidence, _ = final_private_fixture(tmp_path, monkeypatch)
    loaded = producer._load_final_content(evidence, tokenizer_loader=lambda _c: (questions_fixture.Tokenizer(), questions_fixture.Tokenizer()))
    assert loaded.split == "final" and len(loaded.geometry) == 320
    assert sum(map(len, loaded.cases_by_budget.values())) == 320
    assert not (tmp_path / producer.measurement.FINAL_ATTEMPT_NAME).exists()
    assert b"prefix" not in common.encoded(loaded.safe_projection)


@pytest.mark.parametrize("mutation", ["question", "geometry", "missing-context", "duplicate", "missing-base", "bool-index"])
def test_independent_final_reader_refuses_changed_geometry_or_question_product(tmp_path, monkeypatch, mutation):
    evidence, values = final_private_fixture(tmp_path, monkeypatch)
    original = next(v for v in values if v["context_name"] == "original")
    if mutation == "question":
        original["questions"][7]["answer"] = "blue"
    elif mutation == "geometry":
        original["source_tokens"] += 1
    elif mutation == "missing-context":
        values.pop(0)
    elif mutation == "duplicate":
        values.append(copy.deepcopy(values[0]))
    elif mutation == "missing-base":
        values = [v for v in values if v["base_index"] != 63]
    else:
        original["base_index"] = False
    evidence.named_private_cases_path.write_bytes(b"".join(common.encoded(value) for value in values))
    evidence = replace(evidence, named_private_cases_sha256=rows.sha(evidence.named_private_cases_path))
    with pytest.raises(ValueError):
        producer._load_final_content(evidence, tokenizer_loader=lambda _c: (questions_fixture.Tokenizer(), questions_fixture.Tokenizer()))


@pytest.mark.parametrize("mutation", [None, "origin", "source-bytes", "helper-pin"])
def test_final_audit_sources_have_real_bundle_origins_and_exact_measurement_dependencies(tmp_path, monkeypatch, mutation):
    manifest = tmp_path / "source-manifest.json"
    manifest.write_bytes(b"synthetic manifest")
    inventory = {}
    for module in (producer, producer.measurement, producer.materializer):
        assert isinstance(module.__file__, str)
        path = Path(module.__file__)
        target = tmp_path / path.name
        shutil.copyfile(path, target)
        monkeypatch.setattr(module, "__file__", str(target))
        inventory[path.name] = rows.sha(target)
    host = SimpleNamespace(source_manifest=manifest, source_files=inventory)
    checked = []
    monkeypatch.setattr(common, "_source_origins", lambda *_args: checked.append("common-source-closure"))
    if mutation == "origin":
        outside = tmp_path / "outside"
        outside.mkdir()
        source = Path(producer.measurement.__file__)
        shutil.copyfile(source, outside / source.name)
        monkeypatch.setattr(producer.measurement, "__file__", str(outside / source.name))
    elif mutation == "source-bytes":
        Path(producer.__file__).write_bytes(b"tampered source")
    elif mutation == "helper-pin":
        monkeypatch.setattr(producer.materializer, "ADMITTER_SHA256", "0" * 64)
    if mutation is None:
        producer._sources(host, object())
    else:
        with pytest.raises(ValueError):
            producer._sources(host, object())
    assert checked == ["common-source-closure"]


@pytest.mark.parametrize("mutation", ["visible", "initialized"])
def test_cpu_environment_refuses_before_host_or_case_access(tmp_path, monkeypatch, mutation):
    import torch
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0" if mutation == "visible" else "")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: mutation == "initialized")
    pins = gate.FinalGatePins(*("a" * 64 for _ in range(3)))
    with pytest.raises(ValueError, match="CPU"):
        producer.run(root=tmp_path, output=tmp_path / "unused", source_manifest=tmp_path / "absent-manifest",
            expected_source_manifest_sha256="a" * 64,
            expected_training_terminal_sha256={key: "a" * 64 for key in common.TRAINING_TERMINAL_KEYS},
            protocol_path=tmp_path / "absent-protocol", development=tmp_path / "absent-development",
            development_cpu=tmp_path / "absent-cpu", development_pins=pins, final_stage=tmp_path / "absent-final",
            expected_final_done_sha256="a" * 64, final_materialization=tmp_path / "absent-materialization",
            smoke_materialization=tmp_path / "absent-smoke")
    assert not (tmp_path / "unused").exists()
