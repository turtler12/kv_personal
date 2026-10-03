from __future__ import annotations

import json
import gc
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
import weakref

import pytest

import pilot_driver as subject


HERE = Path(__file__).resolve().parent


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": subject.sha(path)}


def _payload() -> dict[str, Any]:
    training = [
        {"id": f"train-{index:04d}", "study_split": "training"}
        for index in range(2048)
    ]
    validation = [
        {"id": f"dev-{index:02d}", "study_split": "validation"}
        for index in range(64)
    ]
    order = [case["id"] for case in training]
    return {
        "cases": training + validation,
        "training_ids": order,
        "training_order": [
            {"step": index, "epoch": 1, "case_id": case_id}
            for index, case_id in enumerate(order, 1)
        ],
        "training_schedule": [
            {"step": index, "epoch": 1, "case_id": case_id}
            for index, case_id in enumerate(order, 1)
        ],
        "initialization_ids": order[:16],
        **subject.FLAGS,
    }


def test_schedule_is_exact_one_pass_and_study_local_steps() -> None:
    rows = subject.training_schedule(_payload())
    assert len(rows) == 2048
    assert rows[0] == {
        "continuation_step": 1, "cumulative_step": 1,
        "epoch": 1, "case_id": "train-0000",
    }
    assert rows[-1]["cumulative_step"] == 2048
    payload = _payload()
    payload["training_schedule"][-1]["case_id"] = "train-0000"
    with pytest.raises(ValueError, match="exact 2,048-case permutation"):
        subject.training_schedule(payload)


def test_capture_partition_reuses_all_train_and_captures_only_fresh_dev() -> None:
    payload = _payload()
    reused = {case_id: {"file": case_id} for case_id in payload["training_ids"]}
    dev_ids = [case["id"] for case in payload["cases"] if case["study_split"] == "validation"]
    fresh = {case_id: {"file": case_id} for case_id in dev_ids}
    merged = subject.merge_capture_inventory(payload, reused, fresh)
    assert list(merged) == payload["training_ids"] + dev_ids
    assert len(merged) == 2112
    with pytest.raises(ValueError, match="partition changed"):
        subject.merge_capture_inventory(payload, reused, dict(list(fresh.items())[:-1]))


def test_load_endpoint_rejects_cross_arm_mapping_before_tensor_load() -> None:
    record = {
        "schema": "phi-granite-selected-layer-adapter/v1",
        "arm": "primary_monotone",
        "step": 2048,
        "mapping": list(subject.selected_training.NORMALIZED_DEPTH),
        "mapping_sha256": subject.canonical(list(subject.selected_training.NORMALIZED_DEPTH)),
        "dimensions": subject.DIMENSIONS,
        "seed": 7,
        "objective": "pure_kl",
        "optimizer_updates": 2048,
        "checkpoint": {"path": "/does/not/exist", "bytes": 1, "sha256": "0" * 64},
        **subject.FLAGS,
    }
    with pytest.raises(ValueError, match="lineage changed"):
        subject.load_endpoint(record, "primary_monotone", {"seed": 7}, object())


def test_recipient_freezes_both_endpoints_before_any_dev(tmp_path: Path, monkeypatch: Any) -> None:
    events: list[str] = []
    payload = _payload()
    protocol = {
        "seed": 7,
        "stage_timeout_seconds": {"training": 10, "evaluation": 10},
    }
    expected_model = {"finite": True, "manifest_sha256": "m"}
    monkeypatch.setattr(subject, "native_model_manifest", lambda _protocol: expected_model)
    fake_runtime = SimpleNamespace(model=object(), load_precision_evidence={})
    load_count = 0

    def build_runtime(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal load_count
        if load_count < 2:
            assert (tmp_path / "recipient/training" / subject.ARMS[load_count]).is_dir()
        load_count += 1
        return fake_runtime

    monkeypatch.setattr(subject.selected_training, "build_bf16_runtime", build_runtime)
    monkeypatch.setattr(
        subject,
        "capture_inventory",
        lambda _captures, ordered: {
            "case_ids": ordered,
            "files": [],
            "source_files_unchanged": True,
            **subject.FLAGS,
        },
    )
    monkeypatch.setattr(subject, "_initialization_pairs", lambda *_a, **_k: ([], []))
    monkeypatch.setattr(
        subject,
        "initialize_arm",
        lambda *_a, **_k: (
            object(),
            {"seed": 7, "initialization_case_ids_sha256": "same", "arm": _a[4],
             "pre_initialize_parameters": []},
        ),
    )

    def fake_train(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        label = kwargs.get("label") or _args[6]
        events.append("train:" + label)
        return {"checkpoint": {"sha256": label}, "arm": label}

    monkeypatch.setattr(subject, "train_arm", fake_train)

    def fake_evaluate(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        assert (tmp_path / "recipient" / "ENDPOINTS-FROZEN.json").is_file()
        label = _args[5]
        events.append("eval:" + label)
        return {"rows": 64, **subject.FLAGS}

    monkeypatch.setattr(subject, "evaluate", fake_evaluate)
    base = ModuleType("base_driver")
    base.cleanup = lambda *_a, **_k: None  # type: ignore[attr-defined]
    base.frozen_after = lambda *_a, **_k: None  # type: ignore[attr-defined]
    roster = ModuleType("roster_runtime")
    roster.parameter_manifest = lambda *_a: expected_model  # type: ignore[attr-defined]
    sys.modules["base_driver"] = base
    sys.modules["mesh_rendering"] = ModuleType("mesh_rendering")
    sys.modules["resource_guard"] = ModuleType("resource_guard")
    sys.modules["roster_runtime"] = roster
    try:
        subject.run_recipient(
            protocol, payload, {"models": {"granite": {}}}, {}, tmp_path,
            SimpleNamespace(), SimpleNamespace(), lambda _row: None,
        )
    finally:
        for name in ("base_driver", "mesh_rendering", "resource_guard", "roster_runtime"):
            sys.modules.pop(name, None)
    assert events == [
        "train:normalized_depth", "train:primary_monotone",
        "eval:normalized_depth", "eval:primary_monotone",
    ]
    frozen = json.loads((tmp_path / "recipient" / "ENDPOINTS-FROZEN.json").read_text())
    assert frozen["dev_evaluation_observed"] is False
    assert all(frozen[key] is False for key in subject.FLAGS)


def test_every_terminal_publication_flag_is_false() -> None:
    assert subject.FLAGS == {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "winner_selected": False,
        "promotion_allowed": False,
    }


def test_validate_protocol_against_actual_frozen_data_and_evidence(
    tmp_path: Path, monkeypatch: Any
) -> None:
    results = HERE.parent
    data_path = HERE / "cases-v1.json"
    payload = json.loads(data_path.read_text())
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n")
    actual_code = {
        "driver": "pilot_driver.py",
        "selected_layer_training": "selected_layer_training.py",
        "training": "train_core.py",
        "objective_switch": "objective_switch.py",
        "prepare": "prepare_data.py",
    }
    monkeypatch.setattr(subject, "CODE_FILES", actual_code)
    protocol = {
        "schema": subject.SCHEMA,
        "worker_id": "h100",
        "seed": 2026100111,
        "manifest": _binding(manifest_path),
        "data": _binding(data_path),
        "data_readiness": _binding(HERE / "data-readiness-v1.json"),
        "plan": _binding(HERE / "PLAN.md"),
        "code": {key: _binding(HERE / name) for key, name in actual_code.items()},
        "output_root": subject.OUTPUT_ROOT,
        "lock": subject.LOCK,
        "cuda": subject.CUDA,
        "runtime_versions": subject.RUNTIME_VERSIONS,
        "source_alias": "phi3",
        "target_alias": "granite",
        "source_load_dtype": "float16",
        "target_load_dtype": "bfloat16",
        "target_execution_dtype": "float32",
        "attention": "eager",
        "dimensions": subject.DIMENSIONS,
        "scored_tokens": 64,
        "case_count": 2112,
        "train_cases": 2048,
        "dev_cases": 64,
        "initialization_cases": 16,
        "initialization_case_ids_sha256": subject.canonical(payload["initialization_ids"]),
        "training_schedule_sha256": subject.canonical(subject.training_schedule(payload)),
        "evaluation_case_ids_sha256": subject.canonical(payload["validation_ids"]),
        "training_capture_index": _binding(HERE / "training-captures-v1.json"),
        "training_arms": list(subject.ARMS),
        "evaluation_candidates": list(subject.CANDIDATES),
        "measurement_arms": list(subject.MEASUREMENT_ARMS),
        "mappings": {
            label: list(subject.selected_training.mapping_for(label))
            for label in subject.ARMS
        },
        "initialization": {"seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16384},
        "optimizer": {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                      "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0},
        "objective": "pure_kl",
        "updates_per_arm": 2048,
        "checkpoint_steps": [2048],
        "endpoint_step": 2048,
        "stage_timeout_seconds": subject.STAGE_TIMEOUTS,
        "timeout_seconds": 14400,
        "operator_timeout_seconds": 14460,
        "parity": subject.PARITY,
        "layer_audit_result": _binding(
            results / "layer-correspondence-audit-v2/retrieved-v1/h100/run-v1/result.json"
        ),
        "frozen_mappings": _binding(
            results / "layer-correspondence-audit-v2/retrieved-v1/h100/run-v1/FROZEN-MAPPINGS.json"
        ),
        "layer_audit_acceptance": _binding(
            results / "layer-correspondence-audit-v2/completion-independent-acceptance-v1.json"
        ),
        "precision_result": _binding(
            results / "granite-native-precision-diagnostic-v1/retrieved-v1/h100/run-v1/result.json"
        ),
        "precision_acceptance": _binding(
            results / "granite-native-precision-diagnostic-v1/completion-independent-acceptance-v1.json"
        ),
        "target_domain_choice": _binding(HERE / "target-domain-choice-v1.json"),
        "data_independent_readiness": _binding(
            HERE / "data-independent-readiness-v1.json"
        ),
        "native_domain_reference": _binding(HERE / "native-domain-reference-v1.json"),
        "selected_target_execution_domain": "bf16_load_fp32_execution",
        "evaluation_before_endpoints_frozen": False,
        "training_authorized": True,
        "comparison_gates": subject.COMPARISON_GATES,
        "absolute_references": subject.ABSOLUTE_REFERENCES,
        **subject.FLAGS,
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, sort_keys=True))
    observed, actual_payload = subject.validate_protocol(
        protocol_path, subject.sha(protocol_path)
    )
    assert observed["selected_target_execution_domain"] == "bf16_load_fp32_execution"
    assert actual_payload["initialization_ids"] == payload["initialization_ids"]

    mutations = {
        "output": lambda row: row.__setitem__("output_root", row["output_root"] + "-other"),
        "lock": lambda row: row["lock"].__setitem__("inode", 1),
        "cuda": lambda row: row["cuda"].__setitem__("protected_pid", 1),
        "runtime": lambda row: row["runtime_versions"].__setitem__("torch", "other"),
        "stage": lambda row: row["stage_timeout_seconds"].__setitem__("source", 1),
        "inner": lambda row: row.__setitem__("timeout_seconds", 1),
        "outer": lambda row: row.__setitem__("operator_timeout_seconds", 1),
        "parity": lambda row: row["parity"].__setitem__("kl_tolerance", 1.0),
        "gates": lambda row: row["comparison_gates"].__setitem__(
            "minimum_mean_kl_gain", 0.0
        ),
        "absolute": lambda row: row["absolute_references"].__setitem__(
            "maximum_mean_native_kl", 1.0
        ),
    }
    for label, mutate in mutations.items():
        hostile = json.loads(json.dumps(protocol))
        mutate(hostile)
        candidate = tmp_path / f"hostile-{label}.json"
        candidate.write_text(json.dumps(hostile, sort_keys=True))
        with pytest.raises(ValueError, match="prospective selected-layer contract"):
            subject.validate_protocol(candidate, subject.sha(candidate))

    hostile_choice = json.loads((HERE / "target-domain-choice-v1.json").read_text())
    hostile_choice["validity_criteria"]["unreviewed_true_key"] = True
    hostile_choice_path = tmp_path / "hostile-choice.json"
    hostile_choice_path.write_text(json.dumps(hostile_choice))
    hostile_independent = json.loads(
        (HERE / "data-independent-readiness-v1.json").read_text()
    )
    hostile_independent["bindings"]["target_domain_choice"] = _binding(
        hostile_choice_path
    )
    hostile_independent_path = tmp_path / "hostile-independent.json"
    hostile_independent_path.write_text(json.dumps(hostile_independent))
    protocol["target_domain_choice"] = _binding(hostile_choice_path)
    protocol["data_independent_readiness"] = _binding(hostile_independent_path)
    hostile_protocol_path = tmp_path / "hostile-protocol.json"
    hostile_protocol_path.write_text(json.dumps(protocol, sort_keys=True))
    with pytest.raises(ValueError, match="bound audit"):
        subject.validate_protocol(
            hostile_protocol_path, subject.sha(hostile_protocol_path)
        )


def test_cleanup_runs_when_primary_receipt_write_fails(
    tmp_path: Path, monkeypatch: Any
) -> None:
    primary = RuntimeError("primary")
    events: list[str] = []
    base = SimpleNamespace(cleanup=lambda *_args: events.append("cleanup"))
    monkeypatch.setattr(subject, "write", lambda *_args: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(RuntimeError, match="primary"):
        subject._cleanup_runtime(
            base, object(), object(), tmp_path, primary, "traceback"
        )
    assert events == ["cleanup"]


def test_training_failure_releases_arm_objects_before_strict_cleanup(
    tmp_path: Path, monkeypatch: Any
) -> None:
    payload = _payload()
    protocol = {"stage_timeout_seconds": {"training": 10, "evaluation": 10}}
    expected_model = {"finite": True, "manifest_sha256": "m"}
    fake_runtime = SimpleNamespace(model=object(), load_precision_evidence={})
    monkeypatch.setattr(subject, "native_model_manifest", lambda _p: expected_model)
    monkeypatch.setattr(
        subject.selected_training, "build_bf16_runtime", lambda *_a, **_k: fake_runtime
    )
    monkeypatch.setattr(subject, "capture_inventory", lambda *_a: {
        "case_ids": [], "files": [], "source_files_unchanged": True, **subject.FLAGS,
    })
    monkeypatch.setattr(subject, "_initialization_pairs", lambda *_a: ([object()], []))
    holder: dict[str, Any] = {}

    class Adapter:
        pass

    def initialize(*_args: Any) -> tuple[Any, dict[str, Any]]:
        adapter = Adapter()
        holder["reference"] = weakref.ref(adapter)
        return adapter, {}

    monkeypatch.setattr(subject, "initialize_arm", initialize)
    monkeypatch.setattr(
        subject, "train_arm", lambda *_a: (_ for _ in ()).throw(RuntimeError("train boom"))
    )
    base = ModuleType("base_driver")

    def cleanup(*_args: Any) -> None:
        gc.collect()
        assert holder["reference"]() is None

    base.cleanup = cleanup  # type: ignore[attr-defined]
    roster = ModuleType("roster_runtime")
    roster.parameter_manifest = lambda *_a: expected_model  # type: ignore[attr-defined]
    sys.modules["base_driver"] = base
    sys.modules["mesh_rendering"] = ModuleType("mesh_rendering")
    sys.modules["roster_runtime"] = roster
    try:
        with pytest.raises(RuntimeError, match="train boom"):
            subject.run_recipient(
                protocol, payload, {"models": {"granite": {}}}, {}, tmp_path,
                SimpleNamespace(), SimpleNamespace(), lambda _row: None,
            )
    finally:
        for name in ("base_driver", "mesh_rendering", "roster_runtime"):
            sys.modules.pop(name, None)
