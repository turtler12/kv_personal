"""Final wrapper lifecycle/source tests; no private campaign data or GPU execution."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import pytest

import run_final_evaluation_v1 as runner
from test_audit_evaluation_v4 import GENERATION_BYTES, geometry_for, legacy_fixture


def digest(value: str) -> str:
    return runner.rows.hash_json(value)


def write(path: Path, value: Any) -> None:
    path.write_bytes(runner.gate.canonical_bytes(value) + b"\n")


def fixture(monkeypatch, tmp_path) -> tuple[dict[str, Any], Any, list[Any]]:
    root = tmp_path.resolve()
    output = root / "evaluation-final-campaign-v1"
    monkeypatch.setattr(runner, "OUTPUT", output)
    bundle = root / "evaluation-source"
    bundle.mkdir()
    modules = (runner, runner.host_admission, runner.admission, runner.materializer,
               runner.materializer.selection, runner.rows, runner.gate, runner.execution, runner.runtime_module)
    files = {}
    for module in modules:
        assert isinstance(module.__file__, str)
        path = Path(module.__file__)
        destination = bundle / path.name
        shutil.copyfile(path, destination)
        monkeypatch.setattr(module, "__file__", str(destination))
        files[path.name] = runner.rows.sha(destination)
    producer = bundle / "audit_evaluation_stage_v1.py"
    producer.write_text("# source-bound independent CPU producer\n")
    files[producer.name] = runner.rows.sha(producer)
    manifest = bundle / "source-manifest.json"
    write(manifest, {"files": files})
    source_sha = runner.rows.sha(manifest)
    target = root / "public-target"
    target.mkdir()
    (target / "generation_config.json").write_bytes(GENERATION_BYTES)
    tokenizer_files = {name: digest(name) for name in runner.gate.TOKENIZER_FILES}
    tokenizer_files["generation_config.json"] = runner.rows.sha(target / "generation_config.json")
    config = {"source": str(root / "public-source"), "target": str(target)}
    public_inventory = {"source": {"files_sha256": {}}, "target": {"files_sha256": tokenizer_files}}
    leases = {"campaign_lock": {"fd": 3, "device": 1, "inode": 20},
              "gpu_leases": {str(i): {"fd": i + 4, "device": 1, "inode": 30 + i} for i in range(8)}}
    host = SimpleNamespace(root=root, source_manifest=manifest, source_manifest_sha256=source_sha,
        source_files=files, public_inventory=public_inventory, preparation_evidence={"config": config},
        preparation_kwargs={"preparation": root / "preparation-v4", "public_manifest": root / "public.json"},
        host_proof={"leases": leases}, campaign=object(),
        public_proof=lambda: {"schema_version": "fixture-host", "leases": leases, "source_manifest_sha256": source_sha},
        tokenizer_loader=lambda _config: ("source-tokenizer", legacy_fixture.LocalTokenizer()),
        materialization_kwargs=lambda: {})
    proofs = {name: {"mapper_state_sha256": digest(name), "reset": {"name": name}}
              for name in runner.rows.CHECKPOINT_CONFIGURATIONS}
    fixed = {name: {field: digest(f"{name}:{field}") for field in runner.gate.FIXED_PROVENANCE_FIELDS}
             for name in runner.rows.CHECKPOINT_CONFIGURATIONS}
    for proof in fixed.values():
        proof["source_inventory_sha256"] = source_sha
    campaign = root / "evaluation-campaign-v1"
    development = campaign / "development"
    development.mkdir(parents=True)
    audit = root / "evaluation-development-cpu-audit-v1"
    audit.mkdir()
    protocol: dict[str, Any] = {key: None for key in runner.execution.PROTOCOL_FIELDS}
    protocol.update(schema_version=runner.gate.PROTOCOL_SCHEMA, fixed_configuration_provenance=fixed,
        development_executor_sha256=files["execute_evaluation_stage_v1.py"],
        cpu_audit_producer_sha256=files[producer.name], target_tokenizer_files_sha256=tokenizer_files)
    protocol_path = campaign / "frozen-protocol.json"
    write(protocol_path, protocol)
    for name in runner.DEVELOPMENT_FILES.values():
        write(development / name, {"schema": "upstream fixture", "name": name})
    for name in runner.CPU_FILES.values():
        write(audit / name, {"schema": "upstream CPU fixture", "name": name})
    pins = runner.gate.FinalGatePins(runner.rows.sha(protocol_path), runner.rows.sha(development / "DONE.json"),
                                    runner.rows.sha(audit / "DONE.json"))
    args = dict(root=root, source_manifest=manifest, expected_source_manifest_sha256=source_sha,
        expected_training_terminal_sha256={key: digest(key) for key in runner.host_admission.checkpoints.TERMINAL_KEYS},
        protocol_path=protocol_path, development=development, cpu_audit=audit, gate_pins=pins, output=output)
    events: list[Any] = []
    monkeypatch.setattr(runner.host_admission, "admit_host", lambda **_kwargs: events.append("admit") or host)
    monkeypatch.setattr(runner.host_admission, "expected_configuration_proofs", lambda _host: proofs)
    monkeypatch.setattr(runner.host_admission, "fixed_provenance", lambda _host, _proofs: fixed)
    def gate_replay(**kwargs):
        assert kwargs["pins"] == pins and kwargs["replay_inputs"].cases_by_budget
        events.append("gate")
        return {"status": "FINAL-ADMITTED", "protocol_sha256": pins.protocol_sha256,
                "fixed_configuration_provenance": fixed}
    monkeypatch.setattr(runner.gate, "verify_final_admission", gate_replay)
    def resources(_host):
        events.append("live")
        return {"machine_id_sha256": runner.gate.MACHINE_SHA256, "leases": leases,
                "gpu_memory": {"0": {"allocated_bytes": len(events)}}}
    monkeypatch.setattr(runner.host_admission, "live_resource_guard", resources)
    def materialize(**kwargs):
        split = kwargs["split"]
        assert "load-runtime" not in events
        if split == "final":
            assert "gate" in events and "live" in events
            request = kwargs["final_request"]
            assert request.expected_wrapper_source_sha256 == files["run_final_evaluation_v1.py"]
            assert request.verify_live_wrapper is not None
            wrapper = json.loads(request.wrapper_admission)
            request.verify_live_wrapper(wrapper)
            request.verify_live_wrapper(wrapper)  # Dynamic memory is deliberately irrelevant.
        events.append(f"materialize:{split}")
        count = runner.rows.MODE_BASES[split]
        cases = {budget: values[:count] for budget, values in legacy_fixture.cases().items()}
        path = kwargs["output"]
        path.mkdir()
        write(path / "DONE.json", {"split": split, "status": "fixture-materialized"})
        return SimpleNamespace(output=path, admitted=SimpleNamespace(split=split, cases_by_budget=cases,
            geometry=geometry_for(cases)), materialization_done_sha256=runner.rows.sha(path / "DONE.json"),
            final_gate_sha256=digest("final-gate") if split == "final" else None,
            final_reservation_sha256=digest("final-reservation") if split == "final" else None)
    monkeypatch.setattr(runner.materializer, "materialize", materialize)
    runtime = SimpleNamespace(mapper=object())
    def load(*_args, **_kwargs):
        assert events.index("gate") < events.index("materialize:final")
        events.append("load-runtime")
        return runtime
    monkeypatch.setattr(runner.runtime_module.LongContextRuntime, "from_pretrained", load)
    monkeypatch.setattr(runner.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(runner.host_admission, "runtime_guard", lambda *_args: {"runtime": "verified"})
    monkeypatch.setattr(runner.execution, "prepare_configuration_proofs", lambda *_args: proofs)
    def execute(**kwargs):
        events.append("execute:final")
        assert kwargs["split"] == "final" and kwargs["final_gate_pins"] == pins
        assert kwargs["materialized"].admitted.split == "final"
        assert set(kwargs["configuration_proofs"]) == set(runner.rows.CHECKPOINT_CONFIGURATIONS)
        assert kwargs["final_replay_inputs"].cases_by_budget
        return completed_stage(kwargs["output"], protocol_sha=str(pins.protocol_sha256))
    monkeypatch.setattr(runner.execution, "execute_stage", execute)
    monkeypatch.setattr(runner.host_admission.training, "verify_public_model_inventory", lambda *_args: public_inventory)
    return args, host, events


def completed_stage(folder: Path, *, protocol_sha: str) -> dict[str, Any]:
    folder.mkdir()
    for name in runner.execution.SAFE_ARTIFACTS:
        if name not in {"DONE.json", "EXECUTION.json"}:
            write(folder / name, {"name": name, "quality": 0})
    receipt = {"schema_version": runner.execution.SCHEMA, "split": "final", "measured_rows": 28800,
        "warmup_rows": 18, "warmup_plan": runner.execution.WARMUP_PLAN, "quality_threshold_applied": False,
        "independent_cpu_audit_pending": True, "artifacts_sha256": {
            name: runner.rows.sha(folder / name) for name in runner.execution.SAFE_ARTIFACTS
            if name not in {"DONE.json", "EXECUTION.json"}}}
    write(folder / "EXECUTION.json", receipt)
    done = {"schema_version": runner.execution.SCHEMA, "split": "final", "status": "complete", "exit_code": 0,
        "raw_rows": 28800, "protocol_sha256": protocol_sha, "executor_sha256": runner.rows.sha(Path(runner.execution.__file__)),
        "machine_id_sha256": runner.gate.MACHINE_SHA256,
        "attempt": runner.rows.hash_json({"protocol": protocol_sha, "split": "final"}),
        "artifact_sha256": {key: runner.rows.sha(folder / name) for key, name in runner.DEVELOPMENT_FILES.items()
                            if key != "development_done"}}
    write(folder / "DONE.json", done)
    return {"raw_rows": 28800, "done_sha256": runner.rows.sha(folder / "DONE.json"),
            "execution_sha256": runner.rows.sha(folder / "EXECUTION.json")}


def test_all_final_inputs_follow_gate_and_live_guard_before_any_model_load(monkeypatch, tmp_path):
    args, _host, events = fixture(monkeypatch, tmp_path)
    done = runner.run_final(**args)
    assert [event for event in events if event.startswith("materialize:")] == [
        "materialize:smoke", "materialize:development", "materialize:final"]
    assert events.index("materialize:development") < events.index("gate") < events.index("live")
    assert events.index("materialize:final") < events.index("load-runtime") < events.index("execute:final")
    assert done["status"] == "final_complete_audit_pending" and done["quality_threshold_applied"] is False
    assert done["raw_rows"] == 28800 and done["warmup_rows"] == 18
    assert done["independent_final_cpu_audit_complete"] is False
    assert set(done["upstream"]) == {"protocol_sha256", "development_done_sha256", "cpu_audit_done_sha256"}
    assert set(done["final_stage_artifact_sha256"]) == set(runner.execution.SAFE_ARTIFACTS)
    assert set(done["materialization_done_sha256"]) == {"smoke", "development", "final"}
    # Quality zero in the actual fixture summary does not prevent completion.
    assert json.loads((args["output"] / "final/summary.json").read_text())["quality"] == 0
    with pytest.raises(ValueError, match="new fixed final campaign"):
        runner.run_final(**args)
    assert events.count("execute:final") == 1


@pytest.mark.parametrize("key", ["protocol_sha256", "development_done_sha256", "cpu_audit_done_sha256"])
def test_unresolved_gate_roots_fail_before_host_or_file_access(monkeypatch, tmp_path, key):
    args, _host, events = fixture(monkeypatch, tmp_path)
    args["gate_pins"] = replace(args["gate_pins"], **{key: None})
    monkeypatch.setattr(runner, "_read", lambda *_args: pytest.fail("metadata was read"))
    with pytest.raises(ValueError, match="external final-gate roots"):
        runner.run_final(**args)
    assert not events and not args["output"].exists()


@pytest.mark.parametrize("key", ["controller_done", "supervisor_done", "training_launch_receipt"])
def test_all_actual_training_terminal_roots_required(monkeypatch, tmp_path, key):
    args, _host, events = fixture(monkeypatch, tmp_path)
    args["expected_training_terminal_sha256"][key] = None
    with pytest.raises(ValueError, match="training terminals"):
        runner.run_final(**args)
    assert not events


def test_missing_cpu_terminal_never_loads_final_or_model(monkeypatch, tmp_path):
    args, _host, events = fixture(monkeypatch, tmp_path)
    (args["cpu_audit"] / "DONE.json").unlink()
    with pytest.raises(ValueError, match="metadata file"):
        runner.run_final(**args)
    assert not any(event.startswith("materialize") for event in events) and "load-runtime" not in events


@pytest.mark.parametrize("mutation", ["checkpoint", "source-manifest", "runner-origin"])
def test_final_requires_identical_frozen_configurations_and_real_bundle_origin(monkeypatch, tmp_path, mutation):
    args, host, events = fixture(monkeypatch, tmp_path)
    if mutation == "runner-origin":
        host.source_files["run_final_evaluation_v1.py"] = "f" * 64
    else:
        value = json.loads(args["protocol_path"].read_bytes())
        field = "checkpoint_sha256" if mutation == "checkpoint" else "source_inventory_sha256"
        value["fixed_configuration_provenance"]["train-8192"][field] = "f" * 64
        write(args["protocol_path"], value)
        args["gate_pins"] = replace(args["gate_pins"], protocol_sha256=runner.rows.sha(args["protocol_path"]))
    with pytest.raises(ValueError, match="source bundle|fixed fifteen"):
        runner.run_final(**args)
    assert not any(event.startswith("materialize") for event in events)


@pytest.mark.parametrize("failure", ["gate", "live", "actual-reset", "executor"])
def test_admission_or_execution_failure_is_preserved_and_never_retried(monkeypatch, tmp_path, failure):
    args, _host, events = fixture(monkeypatch, tmp_path)
    def fail(*_args, **_kwargs):
        raise ValueError("PRIVATE_ERROR_SENTINEL")
    target, name = {
        "gate": (runner.gate, "verify_final_admission"),
        "live": (runner.host_admission, "live_resource_guard"),
        "actual-reset": (runner.execution, "prepare_configuration_proofs"),
        "executor": (runner.execution, "execute_stage"),
    }[failure]
    monkeypatch.setattr(target, name, fail)
    with pytest.raises(ValueError, match="PRIVATE_ERROR_SENTINEL"):
        runner.run_final(**args)
    failed = args["output"] / "FAILED.json"
    assert failed.is_file() and not (args["output"] / "DONE.json").exists()
    assert "PRIVATE_ERROR_SENTINEL" not in failed.read_text()
    if failure in {"gate", "live"}:
        assert "materialize:final" not in events and "load-runtime" not in events
    with pytest.raises(ValueError, match="new fixed final campaign"):
        runner.run_final(**args)


def test_live_memory_change_is_allowed_but_lease_change_is_not(monkeypatch, tmp_path):
    args, host, _events = fixture(monkeypatch, tmp_path)
    original = runner.host_admission.live_resource_guard
    calls = []
    def changed(supplied):
        value = dict(original(supplied))
        calls.append(True)
        if len(calls) == 2:
            value["leases"] = {**host.host_proof["leases"], "campaign_lock": {"fd": 999}}
        return value
    monkeypatch.setattr(runner.host_admission, "live_resource_guard", changed)
    with pytest.raises(ValueError, match="lease proof changed"):
        runner.run_final(**args)
    assert not (args["output"] / "ACTUAL-CONFIGURATIONS.json").exists()


@pytest.mark.parametrize("field,value", [("raw_rows", 28799), ("exit_code", False), ("split", "development"),
                                        ("protocol_sha256", "0" * 64)])
def test_final_stage_return_cannot_hide_contradictory_terminal(tmp_path, field, value):
    stage = tmp_path / "final"
    result = completed_stage(stage, protocol_sha="a" * 64)
    done = json.loads((stage / "DONE.json").read_bytes())
    done[field] = value
    write(stage / "DONE.json", done)
    result["done_sha256"] = runner.rows.sha(stage / "DONE.json")
    with pytest.raises(ValueError, match="complete final stage"):
        runner._verify_completed_stage(stage, result, protocol_sha256="a" * 64)


def test_actual_raw_artifact_tamper_refuses_before_campaign_completion(tmp_path):
    stage = tmp_path / "final"
    result = completed_stage(stage, protocol_sha="a" * 64)
    (stage / "rows.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="artifact chain"):
        runner._verify_completed_stage(stage, result, protocol_sha256="a" * 64)
