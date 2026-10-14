"""CPU-only original-host producer replay using public synthetic cases/receipts."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import admit_evaluation_cases_v1 as admission
import audit_evaluation_stage_v1 as producer
import evaluation_host_admission_v1 as host_module
import final_evaluation_gate_v1 as gate
import materialize_admitted_evaluation_v3 as materializer
from test_audit_evaluation_v4 import GENERATION_BYTES, make_evidence, legacy_fixture


@pytest.fixture(scope="module")
def scientific():
    raw, cases, geometry, configurations = make_evidence()
    for values in cases.values():
        for case in values:
            case.update(prefix="PRIVATE_PREFIX_SENTINEL", suffix="PRIVATE_SUFFIX_SENTINEL",
                        original_identity_sha256=gate.hash_json([case["base_id"], "original"]),
                        wrong_identity_sha256=gate.hash_json([case["base_id"], "wrong"]))
    shared = configurations["untouched-parent"]
    for proof in configurations.values():
        for key in gate.SHARED_PROVENANCE_FIELDS:
            proof[key] = shared[key]
    # A poor-quality result is deliberately preserved; parity and the declared
    # protocol still hold. The audit cannot become outcome-based selection.
    for row in raw:
        if row["arm"] in {"dense", "sparse"}:
            row["adapter_output"].update(answer="red", correct=False, counterfactual_correct=True,
                                          generated_ids=[8], generated_ids_with_terminal=[8, 2])
    return raw, cases, geometry, configurations


def runtime_receipt(calls: int = 0) -> dict[str, Any]:
    module = host_module.runtime_module
    native = module.predecessor
    placement = module.contiguous_rebalanced_qwen_device_map(80)
    return {
        "schema_version": "scale72-long-context-evaluation-runtime/v4",
        "adapter_sha256": producer.rows.ADAPTER_SHA256, "method_source_sha256": host_module.adapter.METHOD_SOURCE_SHA256,
        "source_attention": "sdpa", "target_attention": "sdpa_recompute_kv",
        "attention_registration": {**host_module.adapter.attention.attention_recompute_policy(), "registered": True,
                                    "attention_callable": "sdpa_recompute_kv_forward", "mask_is_sdpa_mask": True},
        "attention_counters": {"wrapper_calls": calls, "masked_calls": calls, "delegated_calls": calls,
                               "checkpointed_calls": 0, "kernel_forward_calls": 0, "kernel_recompute_calls": 0},
        "detached_cache_vjp_counters": {key: 0 for key in module.vjp_counters()},
        "configuration_sha256": "a" * 64, "target_max_position_embeddings": 65536,
        "target_rope_scaling": copy.deepcopy(native.EXPECTED_TARGET_RUNTIME["rope_scaling"]),
        "target_eos_token_ids": [2, 3], "receiver_placement": producer.audit.EXPECTED_RECEIVER_PLACEMENT,
        "receiver_placement_sha256": producer.rows.hash_json(producer.audit.EXPECTED_RECEIVER_PLACEMENT),
        "runtime_binding": {
            "source_device_map": {"": 0}, "source_parameter_devices": ["cuda:0"],
            "expected_target_device_map": placement, "actual_target_device_map": placement,
            "prepared_target_runtime_config": native.EXPECTED_TARGET_RUNTIME,
            "actual_target_runtime_config": native.EXPECTED_TARGET_RUNTIME,
            "qwen_mlp": {"layers": 80, "core_forward_sha256": native.QWEN_CORE_FORWARD_SHA256,
                "class_source_sha256": native.QWEN_CLASS_SOURCE_SHA256, "chunk_wrapper_installed": False,
                "hooked_original_forward_layers": [{"layer": index, "device": placement[f"model.layers.{index}"],
                                                      "hook": "AlignDevicesHook", "original_forward": "Qwen2MLP.forward"}
                                                     for index in range(80)]},
            "bf16_reduced_precision_reduction": True, "placement_change_only": True,
            "detached_cache_vjp_policy": module.vjp_policy()},
        "receiver_layer_counts": list(native.QWEN_LAYER_COUNTS), "bf16_reduced_precision_reduction": True,
        "native_qwen_mlp": True, "placement_change_only": True, "evaluation_uses_no_grad": True,
        "production_admission_verified": False}


def host_runtime_receipt(runtime: dict[str, Any]) -> dict[str, Any]:
    return {"machine_id_sha256": gate.MACHINE_SHA256, "runtime_binding": {
        **runtime["runtime_binding"], "detached_cache_vjp_counters": runtime["detached_cache_vjp_counters"]},
        "leases": {"machine_id_sha256": gate.MACHINE_SHA256, "cuda_initialized": False,
            "campaign_lock": {"fd": 3, "device": 1, "inode": 100},
            "gpu_leases": {str(i): {"fd": i + 4, "device": 1, "inode": i + 101} for i in range(8)}},
        "physical_gpu_inventory": [[str(i), uuid, "NVIDIA A100-SXM4-40GB"] for i, uuid in enumerate(host_module.supervisor.GPU_UUIDS)],
        "gpu_memory": {str(i): {"allocated_bytes": 10, "reserved_bytes": 15, "peak_allocated_bytes": 11, "peak_reserved_bytes": 16}
                       for i in range(8)}}


def test_current_adapter_serializer_matches_cpu_runtime_contract(monkeypatch):
    """Exercise the real serializer without constructing models or touching CUDA."""
    expected = runtime_receipt(17)
    native = host_module.runtime_module.predecessor
    target = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65536,
        rope_scaling=copy.deepcopy(native.EXPECTED_TARGET_RUNTIME["rope_scaling"])),
        generation_config=SimpleNamespace(eos_token_id=[2, 3]))
    instance: Any = SimpleNamespace(
        _assert_runtime=lambda: None, runtime=SimpleNamespace(target=target),
        _method_source_sha256=host_module.adapter.METHOD_SOURCE_SHA256,
        _registration=expected["attention_registration"], _configuration={"public": True},
        _placement=expected["receiver_placement"], _placement_sha256=expected["receiver_placement_sha256"],
        _runtime_binding=expected["runtime_binding"])
    monkeypatch.setattr(host_module.adapter.attention, "attention_recompute_counters",
                        lambda: expected["attention_counters"])
    monkeypatch.setattr(host_module.runtime_module, "vjp_counters",
                        lambda: expected["detached_cache_vjp_counters"])
    actual = host_module.adapter.LongContextEvaluationAdapterV4.runtime_provenance(instance)
    host = SimpleNamespace(preparation_evidence={"config": {"target_runtime_config": native.EXPECTED_TARGET_RUNTIME}})
    producer._runtime(actual, host, host_module, [2, 3])
    producer._host_runtime(host_runtime_receipt(actual), actual, host_module)
    assert set(actual) == set(expected)
    assert "detached_cache_vjp_counters" not in actual["runtime_binding"]


@pytest.mark.parametrize("mutation", ["missing-policy", "changed-policy", "missing-counter", "extra-counter",
    "bool-counter", "negative-counter", "live-graph", "unbounded-graph", "nested-counter", "host-counter"])
def test_runtime7_vjp_receipt_mutations_refuse(mutation):
    runtime = runtime_receipt()
    host = SimpleNamespace(preparation_evidence={"config": {
        "target_runtime_config": host_module.runtime_module.predecessor.EXPECTED_TARGET_RUNTIME}})
    counters = runtime["detached_cache_vjp_counters"]
    if mutation == "missing-policy":
        del runtime["runtime_binding"]["detached_cache_vjp_policy"]
    elif mutation == "changed-policy":
        runtime["runtime_binding"]["detached_cache_vjp_policy"]["token_chunk_size"] = 512
    elif mutation == "missing-counter":
        del counters["receiver_backward_calls"]
    elif mutation == "extra-counter":
        counters["private_payload"] = "not-an-observation"
    elif mutation == "bool-counter":
        counters["receiver_backward_calls"] = False
    elif mutation == "negative-counter":
        counters["receiver_backward_calls"] = -1
    elif mutation == "live-graph":
        counters["live_mapper_chunks"] = 1
    elif mutation == "unbounded-graph":
        counters["max_live_mapper_chunks"] = 2
    elif mutation == "nested-counter":
        runtime["runtime_binding"]["detached_cache_vjp_counters"] = counters
    host_runtime = copy.deepcopy(host_runtime_receipt(runtime))
    if mutation == "host-counter":
        host_runtime["runtime_binding"]["detached_cache_vjp_counters"]["receiver_backward_calls"] = 1
    with pytest.raises(ValueError):
        producer._runtime(runtime, host, host_module, [2, 3])
        producer._host_runtime(host_runtime, runtime, host_module)


def fixture(tmp_path: Path, monkeypatch, scientific, *, rows_needed: bool | str = False) -> Any:
    raw, cases, geometry, original_configurations = scientific
    target = tmp_path / "target"
    target.mkdir()
    for name in gate.TOKENIZER_FILES:
        (target / name).write_bytes(GENERATION_BYTES if name == "generation_config.json" else producer.encoded({name: True}))
    tokenizer_files = {name: producer.rows.sha(target / name) for name in gate.TOKENIZER_FILES}
    config = {"target": str(target), "tokenizer_bindings": {"target": {"files_sha256": tokenizer_files}},
              "target_runtime_config": host_module.runtime_module.predecessor.EXPECTED_TARGET_RUNTIME}
    prepared_private = tmp_path / "original-development.jsonl"
    prepared_private.write_bytes(b"independently admitted ORIGINAL development synthetic fixture\n")
    evidence = admission.PreparationEvidence(
        config, gate.hash_json(config), "b" * 64, "c" * 64, "d" * 64, "e" * 64,
        prepared_private, producer.rows.sha(prepared_private), "development", tmp_path / "prepare_campaign_v4.py")
    loaded = admission.AdmittedEvaluationCases(
        "development", cases, materializer.selection.hash_projection(split="development", materialized=cases),
        geometry, evidence)
    smoke_private = tmp_path / "original-smoke.jsonl"
    smoke_private.write_bytes(b"smoke fixture\n")
    smoke_evidence = replace(evidence, split="smoke", named_private_cases_path=smoke_private,
                             named_private_cases_sha256=producer.rows.sha(smoke_private))
    smoke_cases = {budget: copy.deepcopy(values[:2]) for budget, values in cases.items()}
    for values in smoke_cases.values():
        for case in values:
            case["id"] = f"smoke-{case['id']}"
            case["prepared_case_id_sha256"] = gate.sha_bytes(case["id"].encode())
    smoke_loaded = admission.AdmittedEvaluationCases("smoke", smoke_cases,
        materializer.selection.hash_projection(split="smoke", materialized=smoke_cases),
        {key: value for key, value in geometry.items() if key[1] < 2}, smoke_evidence)
    events: list[str] = []
    def admit(**kwargs):
        assert kwargs["split"] in {"development", "smoke"}
        assert "selection" in kwargs
        events.append(f"named-{kwargs['split']}-metadata")
        return evidence if kwargs["split"] == "development" else smoke_evidence
    def load(found, *, tokenizer_loader):
        assert found in (evidence, smoke_evidence)
        tokenizer_loader(config)
        events.append("independent-private-load")
        return loaded if found.split == "development" else smoke_loaded
    monkeypatch.setattr(admission, "admit_named_split", admit)
    monkeypatch.setattr(admission, "load_admitted_split", load)
    def tokenizers(_config):
        assert _config == config
        return object(), legacy_fixture.LocalTokenizer()
    preparation_kwargs: dict[str, Any] = dict(preparation=tmp_path / "preparation", audit=tmp_path / "freshness",
        expected_auditor_sha256="f" * 64, public_manifest=tmp_path / "public.json",
        preparer_path=evidence.preparer_path, source_manifest=tmp_path / "prep-source.json",
        selection_path=tmp_path / "selection.json", selection_done=tmp_path / "selection-DONE.json",
        selection_reservation=tmp_path / "selection-RESERVED.json", selector_source=tmp_path / "selector.py")
    materialized = materializer.materialize(output=tmp_path / "materialization", split="development",
                                            tokenizer_loader=tokenizers, **preparation_kwargs)
    smoke_materialized = materializer.materialize(output=tmp_path / "materialized-smoke", split="smoke",
                                                  tokenizer_loader=tokenizers, **preparation_kwargs)
    # The producer must never read this file, even when it is deliberately
    # absent; the independent original split determines its expected digest.
    (materialized.output / "private/selected-cases.jsonl").unlink()
    (smoke_materialized.output / "private/selected-cases.jsonl").unlink()
    specific, _ = producer._materialization(materialized.output, loaded)
    fixed = {name: {key: proof[key] for key in gate.FIXED_PROVENANCE_FIELDS}
             for name, proof in original_configurations.items()}
    full = {name: {**proof, **specific} for name, proof in fixed.items()}
    source_manifest = tmp_path / "source-manifest.json"
    source_manifest.write_bytes(b'{"synthetic":"source inventory"}\n')
    host = SimpleNamespace(root=tmp_path, source_manifest=source_manifest,
        source_manifest_sha256=producer.rows.sha(source_manifest),
        source_files={"execute_evaluation_stage_v1.py": "2" * 64},
        preparation_kwargs=preparation_kwargs, preparation_evidence={"config": config},
        public_inventory={"target": {"files_sha256": tokenizer_files}}, tokenizer_loader=tokenizers)
    expected_proofs = {name: {"prospective": gate.hash_json(name), "mapper_state_sha256": full[name]["mapper_state_sha256"]} for name in full}
    def host_admission(**kwargs):
        assert kwargs["require_gpu_leases"] is False
        assert kwargs["expected_training_terminal_sha256"] == {key: "a" * 64 for key in producer.TRAINING_TERMINAL_KEYS}
        events.append("host")
        return host
    monkeypatch.setattr(host_module, "admit_host", host_admission)
    monkeypatch.setattr(host_module, "expected_configuration_proofs", lambda _host: expected_proofs)
    monkeypatch.setattr(host_module, "fixed_provenance", lambda _host, _proofs: fixed)
    monkeypatch.setattr(host_module, "verify_source_bundle", lambda *_args: {})
    monkeypatch.setattr(producer, "_source_origins", lambda *_args: None)
    original_sha = host_module.training.sha
    monkeypatch.setattr(host_module.training, "sha", lambda path: gate.MACHINE_SHA256 if path == Path("/etc/machine-id") else original_sha(path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    replay = gate.DevelopmentReplayInputs(cases, geometry, legacy_fixture.LocalTokenizer(), tokenizer_files)
    protocol = {
        "schema_version": gate.PROTOCOL_SCHEMA, "frozen_at": 10,
        "matrix": gate.MATRIX, "rules": gate.FINAL_RULES, "evaluation_policy_sha256": producer.rows.POLICY_SHA256,
        "source_sha256": gate.source_index(), "receiver_placement": gate.audit.EXPECTED_RECEIVER_PLACEMENT,
        "fixed_configuration_provenance": fixed, "target_tokenizer_files_sha256": tokenizer_files,
        "development_reconstruction": gate.reconstruction_binding(replay), "development_attempt": "1" * 64,
        "development_executor_sha256": "2" * 64, "cpu_audit_producer_sha256": producer.rows.sha(Path(producer.__file__)),
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_bytes(producer.encoded(protocol))
    protocol_sha = producer.rows.sha(protocol_path)
    development = tmp_path / "development"
    development.mkdir()
    common = {"schema_version": gate.DEVELOPMENT_SCHEMA, "split": "development", "protocol_sha256": protocol_sha,
              "attempt": protocol["development_attempt"], "machine_id_sha256": gate.MACHINE_SHA256,
              "executor_sha256": protocol["development_executor_sha256"]}
    (development / "RESERVED.json").write_bytes(producer.encoded({**common, "status": "reserved", "started_at": 20}))
    (development / "configuration-provenance.json").write_bytes(producer.encoded({
        "schema_version": gate.PROVENANCE_SCHEMA, "split": "development", "protocol_sha256": protocol_sha,
        "configuration_provenance": full}))
    report: dict[str, Any] = {key: {} for key in gate.SUMMARY_FIELDS}
    if rows_needed is True:
        values = []
        with (development / "rows.jsonl").open("wb") as stream:
            for original in raw:
                value = {**original, "provenance": full[original["checkpoint_configuration"]]}
                stream.write(producer.encoded(value))
                values.append(value)
        report = gate.audit.audit_rows(values, cases, replay.tokenizer, split="development",
            generation_config_bytes=GENERATION_BYTES, expected_generation_config_sha256=tokenizer_files["generation_config.json"],
            case_geometry=geometry, expected_configuration_provenance=full,
            expected_receiver_placement=protocol["receiver_placement"])
        (development / "summary.json").write_bytes(producer.encoded(gate.development_summary(report)))
    elif rows_needed == "structural":
        (development / "rows.jsonl").write_bytes(b'{}\n' * 28800)
        (development / "summary.json").write_bytes(producer.encoded(gate.development_summary(report)))
    else:
        (development / "rows.jsonl").write_bytes(b'{}\n')
        (development / "summary.json").write_bytes(b'{}\n')
    (development / "local-row-audit.json").write_bytes(producer.encoded(report))
    transitions = []
    warmups = []
    for index, name in enumerate(producer.rows.CHECKPOINT_CONFIGURATIONS):
        for phase in ("before", "after"):
            runtime = runtime_receipt(index * 1000 + (500 if phase == "after" else 0))
            transitions.append({"configuration": name, "phase": phase,
                **({"proof": expected_proofs[name]} if phase == "before" else {"mapper_state_sha256": expected_proofs[name]["mapper_state_sha256"]}),
                "runtime": runtime, "host_runtime_proof": host_runtime_receipt(runtime)})
        for arm in producer.WARMUP_PLAN["arms"]:
            warm_case = smoke_cases[8192][0]
            value = legacy_fixture.adapter_output(arm=arm, case=warm_case, budget=8192, base=0, repeat=0)
            value.update(schema_version=producer.rows.ADAPTER_SCHEMA, eos_token_ids=[2, 3],
                         receiver_placement=producer.audit.EXPECTED_RECEIVER_PLACEMENT,
                         receiver_placement_sha256=producer.rows.hash_json(producer.audit.EXPECTED_RECEIVER_PLACEMENT))
            warmups.append({"schema_version": producer.EXECUTION_SCHEMA, "configuration": name,
                "plan": producer.WARMUP_PLAN, "case_id_sha256": gate.sha_bytes(warm_case["id"].encode()), "adapter_output": value})
    for name, values in (("configuration-transitions.jsonl", transitions), ("warmup.jsonl", warmups)):
        (development / name).write_bytes(b"".join(producer.encoded(value) for value in values))
    execution = {"schema_version": producer.EXECUTION_SCHEMA, "split": "development", "measured_rows": 28800,
        "warmup_rows": 18, "warmup_plan": producer.WARMUP_PLAN, "quality_threshold_applied": False,
        "independent_cpu_audit_pending": True, "warmup_materialization": {
            "done_sha256": smoke_materialized.materialization_done_sha256,
            "case_lock_sha256": producer.rows.sha(smoke_materialized.output / "case-lock.json"),
            "admission_sha256": smoke_materialized.admission_sha256},
        "artifacts_sha256": {name: producer.rows.sha(development / name) for name in producer.EXECUTION_FILES}}
    (development / "EXECUTION.json").write_bytes(producer.encoded(execution))
    done = {**common, "status": "complete", "finished_at": 30, "exit_code": 0, "raw_rows": 28800,
        "artifact_sha256": {name: producer.rows.sha(development / filename)
                            for name, filename in producer.STAGE_FILES.items() if name != "development_done"}}
    (development / "DONE.json").write_bytes(producer.encoded(done))
    kwargs = dict(root=tmp_path, output=tmp_path / "cpu", source_manifest=source_manifest,
        expected_source_manifest_sha256=producer.rows.sha(source_manifest),
        expected_training_terminal_sha256={key: "a" * 64 for key in producer.TRAINING_TERMINAL_KEYS},
        protocol_path=protocol_path, expected_protocol_sha256=protocol_sha, development=development,
        expected_development_done_sha256=producer.rows.sha(development / "DONE.json"),
        materialization=materialized.output, smoke_materialization=smoke_materialized.output)
    events.clear()
    return SimpleNamespace(kwargs=kwargs, host=host, loaded=loaded, fixed=fixed, full=full, protocol=protocol,
                           evidence=evidence, replay=replay, events=events, proofs=expected_proofs, report=report)


def bundle(fixture) -> dict[str, bytes]:
    kwargs = fixture.kwargs
    return {"protocol": kwargs["protocol_path"].read_bytes(),
            **{key: (kwargs["development"] / name).read_bytes() for key, name in producer.STAGE_FILES.items()},
            "cpu_audit_reserved": (kwargs["output"] / "RESERVED.json").read_bytes(),
            "cpu_audit_report": (kwargs["output"] / "report.json").read_bytes(),
            "cpu_audit_done": (kwargs["output"] / "DONE.json").read_bytes(), "generation_config": GENERATION_BYTES}


def test_full_28800_original_host_replay_matches_external_final_gate_without_private_copy(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific, rows_needed=True)
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        assert "selected-cases.jsonl" not in str(path) and "final-cases" not in str(path)
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    done = producer.run(**f.kwargs)
    assert f.events == ["host", "named-development-metadata", "independent-private-load", "named-smoke-metadata", "named-development-metadata"]
    assert done["cpu_only"] is True and done["cuda_initialized"] is False
    data = bundle(f)
    result = gate.verify_final_admission(artifacts=data, replay_inputs=f.replay,
        pins=gate.FinalGatePins(f.kwargs["expected_protocol_sha256"], f.kwargs["expected_development_done_sha256"],
                                gate.sha_bytes(data["cpu_audit_done"])))
    assert result["status"] == "FINAL-ADMITTED"
    assert not (f.kwargs["output"] / "FINAL-ADMITTED.json").exists()
    report = json.loads(data["cpu_audit_report"])
    assert report["raw_rows"] == 28800 and report["logical_cases"] == 1920
    assert all(value["accuracy"] == 0 for value in report["quality"] if value["arm"] in {"dense", "sparse"})
    assert set(path.name for path in f.kwargs["output"].iterdir()) == {"RESERVED.json", "DONE.json", "report.json"}
    for path in f.kwargs["output"].iterdir():
        assert path.stat().st_mode & 0o777 == 0o400
        assert all(sentinel not in path.read_text() for sentinel in ("PRIVATE_PREFIX_SENTINEL", "PRIVATE_SUFFIX_SENTINEL", '"blue"', '"base-0"'))
    with pytest.raises(ValueError, match="new immutable"):
        producer.run(**f.kwargs)


@pytest.mark.parametrize("field", ["expected_source_manifest_sha256", "expected_protocol_sha256", "expected_development_done_sha256", "expected_training_terminal_sha256"])
def test_missing_external_pin_refuses_before_host_or_artifact_access(tmp_path, monkeypatch, scientific, field):
    f = fixture(tmp_path, monkeypatch, scientific)
    f.kwargs[field] = {} if field == "expected_training_terminal_sha256" else None
    with pytest.raises(ValueError, match="external"):
        producer.run(**f.kwargs)
    assert f.events == [] and not f.kwargs["output"].exists()


@pytest.mark.parametrize("cuda", ["visible", "initialized"])
def test_cpu_gate_precedes_host_admission(tmp_path, monkeypatch, scientific, cuda):
    f = fixture(tmp_path, monkeypatch, scientific)
    if cuda == "visible":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    else:
        monkeypatch.setattr(producer.torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="CPU audit"):
        producer.run(**f.kwargs)
    assert f.events == []


@pytest.mark.parametrize("change", ["producer", "executor", "fixed-model", "fixed-checkpoint", "rules", "training-source", "bool-exit", "raw-hash", "failed", "tokenizer"])
def test_pinned_but_contradictory_admission_refuses_before_private_load(tmp_path, monkeypatch, scientific, change):
    f = fixture(tmp_path, monkeypatch, scientific)
    protocol = copy.deepcopy(f.protocol)
    if change in {"producer", "executor"}:
        protocol[f"{'cpu_audit_producer' if change == 'producer' else 'development_executor'}_sha256"] = "f" * 64
    elif change.startswith("fixed-"):
        key = "model_inventory_sha256" if change == "fixed-model" else "checkpoint_sha256"
        protocol["fixed_configuration_provenance"]["untouched-parent"][key] = "f" * 64
    elif change == "rules":
        protocol["rules"]["quality_threshold_applied"] = True
    elif change == "training-source":
        protocol["source_sha256"]["audit_evaluation_v4.py"] = "f" * 64
    elif change == "bool-exit":
        path = f.kwargs["development"] / "DONE.json"
        value = json.loads(path.read_bytes())
        value["exit_code"] = False
        path.write_bytes(producer.encoded(value))
        f.kwargs["expected_development_done_sha256"] = producer.rows.sha(path)
    elif change == "raw-hash":
        (f.kwargs["development"] / "rows.jsonl").write_bytes(b'{"changed":true}\n')
    elif change == "failed":
        (f.kwargs["development"] / "FAILED.json").write_bytes(b'{}')
    else:
        (Path(f.host.preparation_evidence["config"]["target"]) / "tokenizer.json").write_bytes(b'{}')
    if change in {"producer", "executor", "fixed-model", "fixed-checkpoint", "rules", "training-source"}:
        f.kwargs["protocol_path"].write_bytes(producer.encoded(protocol))
        f.kwargs["expected_protocol_sha256"] = producer.rows.sha(f.kwargs["protocol_path"])
    with pytest.raises(ValueError):
        producer.run(**f.kwargs)
    assert "independent-private-load" not in f.events
    assert not f.kwargs["output"].exists()


@pytest.mark.parametrize("change", ["projection", "geometry", "admission", "lock", "selected-sha", "partial-rows", "private-failure", "full-provenance"])
def test_after_reservation_failures_preserve_receipts_without_private_errors(tmp_path, monkeypatch, scientific, change):
    f = fixture(tmp_path, monkeypatch, scientific)
    if change in {"projection", "geometry", "admission", "lock", "selected-sha"}:
        name = {"projection": "projection.json", "geometry": "geometry.json", "admission": "ADMISSION.json",
                "lock": "case-lock.json", "selected-sha": "DONE.json"}[change]
        path = f.kwargs["materialization"] / name
        value = json.loads(path.read_bytes())
        if change == "selected-sha":
            value["selected_private_cases_sha256"] = "f" * 64
        else:
            value["private_payload"] = "PRIVATE_PREFIX_SENTINEL"
        path.chmod(0o600)
        path.write_bytes(producer.encoded(value))
    elif change == "private-failure":
        def fail(*_args, **_kwargs):
            raise ValueError("PRIVATE_PREFIX_SENTINEL")
        monkeypatch.setattr(admission, "load_admitted_split", fail)
    elif change == "full-provenance":
        path = f.kwargs["development"] / "configuration-provenance.json"
        value = json.loads(path.read_bytes())
        value["configuration_provenance"]["train-8192"]["evaluation_admission_sha256"] = "f" * 64
        path.write_bytes(producer.encoded(value))
        done_path = f.kwargs["development"] / "DONE.json"
        done = json.loads(done_path.read_bytes())
        done["artifact_sha256"]["development_provenance"] = producer.rows.sha(path)
        done_path.write_bytes(producer.encoded(done))
        f.kwargs["expected_development_done_sha256"] = producer.rows.sha(done_path)
    with pytest.raises(ValueError):
        producer.run(**f.kwargs)
    assert (f.kwargs["output"] / "RESERVED.json").exists()
    failed = (f.kwargs["output"] / "FAILED.json").read_text()
    assert "PRIVATE_PREFIX_SENTINEL" not in failed
    assert not (f.kwargs["output"] / "DONE.json").exists()
    with pytest.raises(ValueError, match="new immutable"):
        producer.run(**f.kwargs)


@pytest.mark.parametrize("change", ["original-private", "protocol", "checkpoint", "public-tokenizer", "cuda", "source"])
def test_terminal_drift_during_audit_cannot_emit_success(tmp_path, monkeypatch, scientific, change):
    f = fixture(tmp_path, monkeypatch, scientific, rows_needed="structural")
    def mutate(*args, **kwargs):
        result = f.report
        if change == "original-private":
            f.evidence.named_private_cases_path.write_bytes(b"changed")
        elif change == "protocol":
            f.kwargs["protocol_path"].write_bytes(b"{}")
        elif change == "checkpoint":
            monkeypatch.setattr(host_module, "expected_configuration_proofs", lambda _host: {})
        elif change == "public-tokenizer":
            (Path(f.host.preparation_evidence["config"]["target"]) / "vocab.json").write_bytes(b"{}")
        elif change == "cuda":
            monkeypatch.setattr(producer.torch.cuda, "is_initialized", lambda: True)
        else:
            def fail(*_args):
                raise ValueError("source changed")
            monkeypatch.setattr(host_module, "verify_source_bundle", fail)
        return result
    monkeypatch.setattr(producer.audit, "audit_rows", mutate)
    with pytest.raises(ValueError):
        producer.run(**f.kwargs)
    assert (f.kwargs["output"] / "FAILED.json").exists()
    assert not (f.kwargs["output"] / "DONE.json").exists()


def test_source_origin_verifier_checks_actual_modules_and_self(monkeypatch, tmp_path):
    folder = Path(producer.__file__).resolve().parent
    modules = (host_module, admission, producer.audit, producer.rows, gate, materializer, materializer.selection)
    paths = [Path(producer.__file__), *(Path(str(module.__file__)) for module in modules)]
    files = {path.name: producer.rows.sha(path) for path in paths}
    manifest = folder / "test-only-source-manifest.json"
    host = SimpleNamespace(source_manifest=manifest, source_manifest_sha256="a" * 64, source_files=files)
    original = producer.rows.sha
    monkeypatch.setattr(producer.rows, "sha", lambda path: "a" * 64 if path == manifest else original(path))
    producer._source_origins(host, host_module)
    monkeypatch.setattr(admission, "__file__", str(tmp_path / "admit_evaluation_cases_v1.py"))
    with pytest.raises(ValueError, match="source bundle"):
        producer._source_origins(host, host_module)


def test_named_loader_requires_host_config_and_does_not_accept_final(monkeypatch, tmp_path, scientific):
    f = fixture(tmp_path, monkeypatch, scientific)
    monkeypatch.setattr(admission, "admit_named_split", lambda **_kwargs: replace(f.evidence, config={}))
    with pytest.raises(ValueError, match="preparation differs"):
        producer.run(**f.kwargs)
    assert not f.kwargs["output"].exists()


@pytest.mark.parametrize("change", ["warmup-missing", "warmup-order", "warmup-case", "warmup-payload",
    "transition-missing", "reset", "mapper-state", "mlp-chunk", "runtime-map", "mask", "grad-attention",
    "counter-rewind", "counter-no-forward", "gpu-uuid", "lease-alias", "memory-bool", "runtime-drift"])
def test_coherently_rehashed_execution_mutations_refuse(tmp_path, monkeypatch, scientific, change):
    f = fixture(tmp_path, monkeypatch, scientific)
    development = f.kwargs["development"]
    filename = "warmup.jsonl" if change.startswith("warmup") else "configuration-transitions.jsonl"
    path = development / filename
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    if change.endswith("missing"):
        records.pop()
    elif change == "warmup-order":
        records[0], records[1] = records[1], records[0]
    elif change == "warmup-case":
        records[0]["case_id_sha256"] = "f" * 64
    elif change == "warmup-payload":
        records[0]["adapter_output"]["private_case"] = "PRIVATE_PREFIX_SENTINEL"
    elif change == "reset":
        records[0]["proof"]["prospective"] = "f" * 64
    elif change == "mapper-state":
        records[1]["mapper_state_sha256"] = "f" * 64
    elif change == "mlp-chunk":
        records[0]["runtime"]["runtime_binding"]["qwen_mlp"]["chunk_wrapper_installed"] = True
    elif change == "runtime-map":
        records[0]["runtime"]["runtime_binding"]["actual_target_device_map"]["model.layers.0"] = 2
    elif change == "mask":
        records[0]["runtime"]["attention_registration"]["mask_is_sdpa_mask"] = False
    elif change == "grad-attention":
        records[0]["runtime"]["attention_counters"]["checkpointed_calls"] = 1
    elif change == "counter-rewind":
        records[2]["runtime"]["attention_counters"] = records[0]["runtime"]["attention_counters"]
    elif change == "counter-no-forward":
        records[1]["runtime"]["attention_counters"] = records[0]["runtime"]["attention_counters"]
    elif change == "gpu-uuid":
        records[0]["host_runtime_proof"]["physical_gpu_inventory"][0][1] = "other-gpu"
    elif change == "lease-alias":
        records[0]["host_runtime_proof"]["leases"]["gpu_leases"]["0"]["fd"] = 3
    elif change == "memory-bool":
        records[0]["host_runtime_proof"]["gpu_memory"]["0"]["allocated_bytes"] = False
    else:
        records[1]["runtime"]["configuration_sha256"] = "f" * 64
    path.write_bytes(b"".join(producer.encoded(record) for record in records))
    execution = json.loads((development / "EXECUTION.json").read_bytes())
    execution["artifacts_sha256"][filename] = producer.rows.sha(path)
    (development / "EXECUTION.json").write_bytes(producer.encoded(execution))
    artifacts = {name: (development / filename).read_bytes() for name, filename in producer.STAGE_FILES.items()}
    with pytest.raises(ValueError):
        producer._execution(development, artifacts, host=f.host, host_module=host_module, proofs=f.proofs,
                            smoke_materialization=f.kwargs["smoke_materialization"], eos_ids=[2, 3])


def test_vjp_observations_are_not_static_identity_or_training_thresholds(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific)
    development = f.kwargs["development"]
    path = development / "configuration-transitions.jsonl"
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    for index, record in enumerate(records):
        counters = record["runtime"]["detached_cache_vjp_counters"]
        counters.update(receiver_backward_calls=7 + index, receiver_leaf_groups=14 + 2 * index,
                        receiver_leaf_tensors=28 + 4 * index, cotangent_tensors_cpu=28 + 4 * index,
                        mapper_replay_chunks=56 + 8 * index, mapper_vjp_calls=56 + 8 * index,
                        max_live_mapper_chunks=1)
        record["host_runtime_proof"]["runtime_binding"]["detached_cache_vjp_counters"] = copy.deepcopy(counters)
    path.write_bytes(b"".join(producer.encoded(record) for record in records))
    execution = json.loads((development / "EXECUTION.json").read_bytes())
    execution["artifacts_sha256"][path.name] = producer.rows.sha(path)
    (development / "EXECUTION.json").write_bytes(producer.encoded(execution))
    artifacts = {name: (development / filename).read_bytes() for name, filename in producer.STAGE_FILES.items()}
    producer._execution(development, artifacts, host=f.host, host_module=host_module, proofs=f.proofs,
                        smoke_materialization=f.kwargs["smoke_materialization"], eos_ids=[2, 3])


def test_warmup_smoke_identity_is_bound_to_admitted_preparation_without_private_read(tmp_path, monkeypatch, scientific):
    f = fixture(tmp_path, monkeypatch, scientific)
    folder = f.kwargs["smoke_materialization"]
    assert not (folder / "private/selected-cases.jsonl").exists()
    execution = json.loads((f.kwargs["development"] / "EXECUTION.json").read_bytes())
    expected = execution["warmup_materialization"]
    digest, snapshots = producer._smoke_lock(folder, f.host, expected)
    assert digest == json.loads(snapshots[folder / "case-lock.json"])["rows"][0]["case_id_sha256"]
    monkeypatch.setattr(admission, "admit_named_split", lambda **_kwargs: replace(f.evidence, split="smoke"))
    with pytest.raises(ValueError, match="smoke materialization completion"):
        producer._smoke_lock(folder, f.host, expected)
