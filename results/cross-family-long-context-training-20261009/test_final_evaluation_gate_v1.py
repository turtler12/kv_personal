"""Synthetic complete development chains; no final/private files or GPU access."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest

import final_evaluation_gate_v1 as gate
from test_audit_evaluation_v4 import (
    GENERATION_BYTES, GENERATION_SHA, EXPECTED_PLACEMENT, legacy_fixture, make_evidence,
)


def encoded(value: Any) -> bytes:
    return gate.canonical_bytes(value) + b"\n"


def pins_for(artifacts: dict[str, bytes]) -> gate.FinalGatePins:
    return gate.FinalGatePins(*(gate.sha_bytes(artifacts[name]) for name in (
        "protocol", "development_done", "cpu_audit_done")))


def rebind_chain(artifacts: dict[str, bytes]) -> dict[str, bytes]:
    """Update links after a mutation, so semantic refusals cannot hide behind SHA checks."""
    result = dict(artifacts)
    protocol = json.loads(result["protocol"])
    for key in ("development_reserved", "development_done", "development_provenance", "cpu_audit_reserved", "cpu_audit_done"):
        value = json.loads(result[key])
        value["protocol_sha256"] = gate.sha_bytes(result["protocol"])
        result[key] = encoded(value)
    execution = json.loads(result["development_execution"])
    for name, key in {"RESERVED.json": "development_reserved", "configuration-provenance.json": "development_provenance",
                      "rows.jsonl": "development_rows", "summary.json": "development_summary"}.items():
        execution["artifacts_sha256"][name] = gate.sha_bytes(result[key])
    result["development_execution"] = encoded(execution)
    done = json.loads(result["development_done"])
    done["artifact_sha256"] = {name: gate.sha_bytes(result[name]) for name in (
        "development_reserved", "development_provenance", "development_rows", "development_summary", "development_execution")}
    result["development_done"] = encoded(done)
    for key in ("cpu_audit_reserved", "cpu_audit_done"):
        value = json.loads(result[key])
        value["development_done_sha256"] = gate.sha_bytes(result["development_done"])
        # Producers remain fixed by the protocol, not inferred from this helper.
        assert protocol["cpu_audit_producer_sha256"]
        result[key] = encoded(value)
    cpu_done = json.loads(result["cpu_audit_done"])
    cpu_done["artifact_sha256"] = {name: gate.sha_bytes(result[name]) for name in (
        "cpu_audit_reserved", "cpu_audit_report", "generation_config", "development_done",
        "development_rows", "development_provenance")}
    result["cpu_audit_done"] = encoded(cpu_done)
    return result


@pytest.fixture(scope="module")
def evidence():
    rows, cases, geometry, configurations = make_evidence()
    tokenizer_files = {name: gate.hash_json(name) for name in gate.TOKENIZER_FILES}
    tokenizer_files["generation_config.json"] = GENERATION_SHA
    replay = gate.DevelopmentReplayInputs(cases, geometry, legacy_fixture.LocalTokenizer(), tokenizer_files)
    reconstruction = gate.reconstruction_binding(replay)
    shared = configurations["untouched-parent"]
    for proof in configurations.values():
        for field in gate.SHARED_PROVENANCE_FIELDS:
            proof[field] = shared[field]
        proof["case_lock_sha256"] = reconstruction["case_lock_sha256"]
    # Deliberately zero transfer accuracy. The two required parity checks still
    # hold, so poor quality must not turn this into checkpoint selection.
    for row in rows:
        row["provenance"] = dict(configurations[row["checkpoint_configuration"]])
        if row["arm"] in {"dense", "sparse"}:
            row["adapter_output"].update(answer="red", correct=False, counterfactual_correct=True,
                generated_ids=[8], generated_ids_with_terminal=[8, 2])
    report = gate.audit.audit_rows(
        rows, cases, replay.tokenizer, split="development",
        generation_config_bytes=GENERATION_BYTES, expected_generation_config_sha256=GENERATION_SHA,
        case_geometry=geometry, expected_configuration_provenance=configurations,
        expected_receiver_placement=EXPECTED_PLACEMENT)
    artifacts = {
        "generation_config": GENERATION_BYTES,
        "development_rows": b"".join(encoded(row) for row in rows),
        "development_summary": encoded(gate.development_summary(report)),
        "cpu_audit_report": encoded(report),
    }
    protocol = {
        "schema_version": gate.PROTOCOL_SCHEMA, "frozen_at": 10,
        "matrix": copy.deepcopy(gate.MATRIX), "rules": copy.deepcopy(gate.FINAL_RULES),
        "evaluation_policy_sha256": gate.audit.POLICY_SHA256,
        "source_sha256": gate.source_index(), "receiver_placement": dict(EXPECTED_PLACEMENT),
        "fixed_configuration_provenance": gate.fixed_configuration_provenance(configurations),
        "target_tokenizer_files_sha256": tokenizer_files, "development_reconstruction": reconstruction,
        "development_attempt": "1" * 64, "development_executor_sha256": "2" * 64,
        "cpu_audit_producer_sha256": "3" * 64,
    }
    artifacts["protocol"] = encoded(protocol)
    protocol_sha = gate.sha_bytes(artifacts["protocol"])
    artifacts["development_provenance"] = encoded({
        "schema_version": gate.PROVENANCE_SCHEMA, "split": "development", "protocol_sha256": protocol_sha,
        "configuration_provenance": configurations,
    })
    common = {
        "schema_version": gate.DEVELOPMENT_SCHEMA, "split": "development", "protocol_sha256": protocol_sha,
        "attempt": protocol["development_attempt"], "machine_id_sha256": gate.MACHINE_SHA256,
        "executor_sha256": protocol["development_executor_sha256"],
    }
    artifacts["development_reserved"] = encoded({**common, "status": "reserved", "started_at": 20})
    artifacts["development_execution"] = encoded({
        "schema_version": gate.EXECUTION_SCHEMA, "split": "development", "measured_rows": 28800,
        "warmup_rows": 18, "warmup_plan": copy.deepcopy(gate.WARMUP_PLAN), "quality_threshold_applied": False,
        "warmup_materialization": {field: gate.hash_json(field) for field in (
            "done_sha256", "case_lock_sha256", "admission_sha256")},
        "independent_cpu_audit_pending": True,
        "artifacts_sha256": {name: gate.hash_json(name) for name in gate.EXECUTION_ARTIFACTS},
    })
    artifacts["development_done"] = encoded({**common, "status": "complete", "finished_at": 30,
                                             "exit_code": 0, "raw_rows": 28800, "artifact_sha256": {}})
    cpu_common = {
        "schema_version": gate.CPU_SCHEMA, "split": "development", "protocol_sha256": protocol_sha,
        "development_done_sha256": "0" * 64, "machine_id_sha256": gate.MACHINE_SHA256,
        "producer_sha256": protocol["cpu_audit_producer_sha256"],
        "auditor_sha256": gate.source_index()["audit_evaluation_v4.py"],
        "development_reconstruction": reconstruction, "cpu_only": True, "cuda_initialized": False,
    }
    artifacts["cpu_audit_reserved"] = encoded({**cpu_common, "status": "reserved", "started_at": 40})
    artifacts["cpu_audit_done"] = encoded({**cpu_common, "status": "complete", "finished_at": 50,
                                          "exit_code": 0, "artifact_sha256": {}})
    return rebind_chain(artifacts), replay


def verify(evidence, artifacts=None, replay=None):
    original, inputs = evidence
    supplied = original if artifacts is None else artifacts
    return gate.verify_final_admission(artifacts=supplied, pins=pins_for(supplied),
                                       replay_inputs=inputs if replay is None else replay)


def test_full_28800_replay_admits_low_quality_without_reading_any_final_input(evidence, monkeypatch, tmp_path):
    artifacts, replay = evidence
    private_final = tmp_path / "private-final-cases.jsonl"
    private_final.write_text("PRIVATE FINAL SENTINEL")
    allowed = {gate.HERE / name for name in gate.SOURCE_FILES} | {Path(gate.__file__).resolve()}
    original_open = Path.open
    seen: set[Path] = set()

    def source_only(path, *args, **kwargs):
        assert path.resolve() in allowed, f"unexpected input read: {path}"
        seen.add(path.resolve())
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", source_only)
    result = verify(evidence)
    assert result["status"] == "FINAL-ADMITTED"
    assert result["matrix"]["raw_rows_per_split"] == 28800
    assert len(result["fixed_configuration_provenance"]) == 6
    assert all(len(proof) == 15 for proof in result["fixed_configuration_provenance"].values())
    assert len({proof["training_lineage_sha256"]
                for proof in result["fixed_configuration_provenance"].values()}) == 6
    assert result["final_private_data_accessed"] is False
    assert result["production_executor_admission_verified"] is False
    assert result["rules"]["quality_threshold_applied"] is False
    report = json.loads(artifacts["cpu_audit_report"])
    assert all(item["accuracy"] == 0 for item in report["quality"] if item["arm"] in {"dense", "sparse"})
    assert private_final.resolve() not in seen
    assert replay.cases_by_budget.keys() == set(gate.audit.BUDGETS)
    exported = json.dumps(result)
    for private in ("PRIVATE FINAL SENTINEL", '"blue"', '"red"', '"base-0"'):
        assert private not in exported


@pytest.mark.parametrize("field", ["protocol_sha256", "development_done_sha256", "cpu_audit_done_sha256"])
def test_all_three_external_pins_are_mandatory_before_bundle_access(evidence, field):
    class Unreadable(dict):
        def __iter__(self):
            raise AssertionError("unresolved pin touched the artifact bundle")
    artifacts, inputs = evidence
    pins = replace(pins_for(artifacts), **{field: None})
    with pytest.raises(gate.FinalAdmissionError, match="unresolved external"):
        gate.verify_final_admission(artifacts=Unreadable(), pins=pins, replay_inputs=inputs)


@pytest.mark.parametrize("key", ["protocol", "development_done", "cpu_audit_done"])
def test_external_terminal_hashes_are_not_inferred_from_supplied_bytes(evidence, key):
    artifacts, inputs = evidence
    changed = {**artifacts, key: artifacts[key] + b" "}
    with pytest.raises(gate.FinalAdmissionError, match="external admission hash"):
        gate.verify_final_admission(artifacts=changed, pins=pins_for(artifacts), replay_inputs=inputs)


@pytest.mark.parametrize("key", ["cpu_audit_report", "cpu_audit_done", "cpu_audit_reserved"])
def test_missing_audit_cannot_be_replaced_by_a_success_boolean(evidence, key):
    artifacts = dict(evidence[0])
    artifacts.pop(key)
    with pytest.raises(gate.FinalAdmissionError, match="bundle inventory"):
        gate.verify_final_admission(artifacts=artifacts, pins=pins_for(evidence[0]), replay_inputs=evidence[1])


@pytest.mark.parametrize("artifact,field,value,message", [
    ("development_done", "raw_rows", 28799, "completion"),
    ("development_done", "exit_code", False, "completion"),
    ("development_done", "status", "quality_passed", "completion"),
    ("development_reserved", "started_at", 5, "chronology"),
    ("cpu_audit_reserved", "started_at", 29, "chronology"),
    ("cpu_audit_done", "cuda_initialized", True, "CPU terminal"),
    ("cpu_audit_done", "machine_id_sha256", "f" * 64, "CPU terminal"),
    ("cpu_audit_done", "producer_sha256", "f" * 64, "CPU terminal"),
])
def test_rehashed_terminal_contradictions_still_refuse(evidence, artifact, field, value, message):
    artifacts = dict(evidence[0])
    item = json.loads(artifacts[artifact])
    item[field] = value
    artifacts[artifact] = encoded(item)
    with pytest.raises(gate.FinalAdmissionError, match=message):
        verify(evidence, rebind_chain(artifacts))


@pytest.mark.parametrize("mutation", ["drop-config", "retry", "quality-threshold", "new-map", "new-source"])
def test_rehashed_protocol_cannot_weaken_frozen_semantics(evidence, mutation):
    artifacts = dict(evidence[0])
    protocol = json.loads(artifacts["protocol"])
    if mutation == "drop-config":
        protocol["matrix"]["checkpoint_configurations"].pop()
    elif mutation == "retry":
        protocol["rules"]["retries_allowed"] = True
    elif mutation == "quality-threshold":
        protocol["rules"]["minimum_accuracy"] = .9
    elif mutation == "new-map":
        protocol["receiver_placement"]["model.layers.10"] = "cuda:1"
    else:
        protocol["source_sha256"]["audit_evaluation_v4.py"] = "e" * 64
    artifacts["protocol"] = encoded(protocol)
    with pytest.raises(ValueError, match="policy|placement|source"):
        verify(evidence, rebind_chain(artifacts))


@pytest.mark.parametrize("field", ["checkpoint_sha256", "mapper_state_sha256", "configuration_proof_sha256",
                                   "runtime_source_sha256", "evaluation_policy_sha256"])
def test_development_cannot_change_fixed_configuration_after_protocol(evidence, field):
    artifacts = dict(evidence[0])
    provenance = json.loads(artifacts["development_provenance"])
    provenance["configuration_provenance"]["train-8192"][field] = "e" * 64
    artifacts["development_provenance"] = encoded(provenance)
    with pytest.raises(ValueError, match="protocol|runtime|policy"):
        verify(evidence, rebind_chain(artifacts))


def test_tokenizer_or_reconstructed_development_inputs_cannot_be_self_declared(evidence):
    original, inputs = evidence
    changed = replace(inputs, target_tokenizer_files_sha256={**inputs.target_tokenizer_files_sha256,
                                                            "tokenizer.json": "f" * 64})
    with pytest.raises(gate.FinalAdmissionError, match="tokenizer"):
        verify(evidence, replay=changed)
    cases = copy.deepcopy(inputs.cases_by_budget)
    cases[8192][0]["answer"] = "changed development gold"
    with pytest.raises(gate.FinalAdmissionError, match="regeneration"):
        verify(evidence, replay=replace(inputs, cases_by_budget=cases))
    assert original["generation_config"] == GENERATION_BYTES


@pytest.mark.parametrize("field", ["model_inventory_sha256", "target_runtime_config_sha256"])
def test_protocol_cannot_assign_different_model_or_runtime_to_one_configuration(evidence, field):
    artifacts = dict(evidence[0])
    protocol = json.loads(artifacts["protocol"])
    provenance = json.loads(artifacts["development_provenance"])
    protocol["fixed_configuration_provenance"]["train-8192"][field] = "e" * 64
    provenance["configuration_provenance"]["train-8192"][field] = "e" * 64
    artifacts["protocol"] = encoded(protocol)
    artifacts["development_provenance"] = encoded(provenance)
    with pytest.raises(gate.FinalAdmissionError, match="shared development provenance"):
        verify(evidence, rebind_chain(artifacts))


def test_full_replay_detects_self_consistent_but_forged_cpu_report(evidence):
    artifacts = dict(evidence[0])
    report = json.loads(artifacts["cpu_audit_report"])
    report["quality"][0]["accuracy"] = .123
    artifacts["cpu_audit_report"] = encoded(report)
    artifacts["development_summary"] = encoded(gate.development_summary(report))
    with pytest.raises(gate.FinalAdmissionError, match="full development audit replay"):
        verify(evidence, rebind_chain(artifacts))


def test_terminal_claim_of_28800_does_not_hide_missing_rows(evidence):
    artifacts = dict(evidence[0])
    artifacts["development_rows"] = artifacts["development_rows"].split(b"\n", 1)[1]
    with pytest.raises(gate.FinalAdmissionError, match="complete development JSONL"):
        verify(evidence, rebind_chain(artifacts))


def test_emission_is_exclusive_and_does_not_write_on_invalid_proof(evidence, tmp_path, monkeypatch):
    artifacts, inputs = evidence
    with pytest.raises(gate.FinalAdmissionError, match="unresolved external"):
        gate.admit_final(output=tmp_path, artifacts=artifacts,
                         pins=gate.FinalGatePins(None, None, None), replay_inputs=inputs)
    assert list(tmp_path.iterdir()) == []
    # Full replay is exercised above; this isolates the immutable commit boundary.
    monkeypatch.setattr(gate, "verify_final_admission", lambda **_kwargs: {"status": "fixture-verified"})
    gate.admit_final(output=tmp_path, artifacts=artifacts, pins=pins_for(artifacts), replay_inputs=inputs)
    before = (tmp_path / "FINAL-ADMITTED.json").read_bytes()
    with pytest.raises(gate.FinalAdmissionError, match="already exists"):
        gate.admit_final(output=tmp_path, artifacts=artifacts, pins=pins_for(artifacts), replay_inputs=inputs)
    assert (tmp_path / "FINAL-ADMITTED.json").read_bytes() == before


@pytest.mark.parametrize("field,value", [
    ("measured_rows", 28799), ("warmup_rows", 17), ("quality_threshold_applied", True),
    ("independent_cpu_audit_pending", False), ("warmup_plan", {"split": "development"}),
])
def test_rehashed_execution_contract_cannot_drop_or_select_warmup(evidence, field, value):
    artifacts = dict(evidence[0])
    execution = json.loads(artifacts["development_execution"])
    execution[field] = value
    artifacts["development_execution"] = encoded(execution)
    with pytest.raises(gate.FinalAdmissionError, match="execution/warmup"):
        verify(evidence, rebind_chain(artifacts))


def test_execution_is_required_hash_bound_and_has_exact_safe_inventory(evidence):
    artifacts = dict(evidence[0])
    artifacts.pop("development_execution")
    with pytest.raises(gate.FinalAdmissionError, match="bundle inventory"):
        gate.verify_final_admission(artifacts=artifacts, pins=pins_for(evidence[0]), replay_inputs=evidence[1])
    artifacts = dict(evidence[0])
    execution = json.loads(artifacts["development_execution"])
    execution["artifacts_sha256"]["private/cases.jsonl"] = "a" * 64
    artifacts["development_execution"] = encoded(execution)
    with pytest.raises(gate.FinalAdmissionError, match="safe inventory"):
        verify(evidence, rebind_chain(artifacts))
    artifacts = dict(evidence[0])
    execution = json.loads(artifacts["development_execution"])
    execution["artifacts_sha256"]["rows.jsonl"] = "a" * 64
    artifacts["development_execution"] = encoded(execution)
    done = json.loads(artifacts["development_done"])
    done["artifact_sha256"]["development_execution"] = gate.sha_bytes(artifacts["development_execution"])
    artifacts["development_done"] = encoded(done)
    with pytest.raises(gate.FinalAdmissionError, match="direct artifact hashes"):
        verify(evidence, artifacts)


def test_execution_constants_match_actual_executor_source():
    import ast
    tree = ast.parse((gate.HERE / "execute_evaluation_stage_v1.py").read_text())
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in {"SCHEMA", "WARMUP_PLAN", "SAFE_ARTIFACTS"}}
    assert constants["SCHEMA"] == gate.EXECUTION_SCHEMA
    assert constants["WARMUP_PLAN"] == gate.WARMUP_PLAN
    assert set(constants["SAFE_ARTIFACTS"]) - {"EXECUTION.json", "DONE.json"} == gate.EXECUTION_ARTIFACTS


def test_execution_requires_smoke_materialization_digests(evidence):
    artifacts = dict(evidence[0])
    execution = json.loads(artifacts["development_execution"])
    execution["warmup_materialization"]["done_sha256"] = True
    artifacts["development_execution"] = encoded(execution)
    with pytest.raises(gate.FinalAdmissionError, match="warmup materialization"):
        verify(evidence, rebind_chain(artifacts))
