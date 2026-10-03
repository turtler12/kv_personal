from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("route_eval_phase", ROOT / "eval_phase.py")
compare = load("route_compare", ROOT / "compare_route.py")


def raw_row(case_id: str = "case", article: str = "a" * 64) -> dict[str, Any]:
    metrics = {"kl_native_to_arm": 0.2, "nll_delta": 0.01}
    return {
        "case_id": case_id,
        "article_sha256": article,
        "arms": {
            "native_cached": {
                "metrics": metrics,
                "parity": {
                    "kl": 0.0,
                    "nll_delta": 0.0,
                    "argmax_matches": 64,
                    "passed": True,
                },
            },
            "mapped_correct_source": {
                "metrics": metrics,
                "suffix_proof": {"execution_kind": "cached_suffix"},
            },
            "physical_source_zero": {
                "metrics": metrics,
                "control_proof": {"physical_zero": True},
            },
            "within_bucket_wrong_source": {
                "metrics": metrics,
                "control_proof": {"wrong_source_case_id": "donor"},
            },
            "seeded_untrained": {
                "metrics": metrics,
                "control_proof": {"control": "correct_source"},
            },
        },
    }


def test_normalized_rows_are_compare_route_compatible() -> None:
    rows: dict[str, list[dict[str, Any]]] = {label: [] for label in subject.LABELS}
    for label in subject.LABELS:
        for bucket, count in (("approximately-256", 32), ("approximately-512", 32)):
            for index in range(count):
                row = subject.normalized_row(raw_row(f"{bucket}-{index}"), bucket)
                rows[label].append(row)
                assert (
                    row["arms"]["mapped_correct_source"]["evidence"]["suffix_proof"][
                        "execution_kind"
                    ]
                    == "cached_suffix"
                )
    result = compare.summarize(rows)
    assert result["classification"] == "OLMO_GRANITE_ROUTE_GENERALIZATION_NOT_SUPPORTED"
    assert result["quality_certified"] is False


def test_load_source_uses_stat_identity_without_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = torch.zeros((32, 7, 8192), dtype=torch.float32)
    payload = {
        "schema": "olmo-granite-route-source-capture/v1",
        "case_id": "dev",
        "article_sha256": "b" * 64,
        "prefix_ids": [1, 2, 3],
        "source_geometry": {"layers": 32, "width": 8192},
        "source": source,
    }
    path = tmp_path / "source.pt"
    torch.save(payload, path)
    file = {"path": str(path), "bytes": path.stat().st_size, "sha256": "c" * 64}
    record = {
        "file": file,
        "stat_identity": subject.stat_identity(path),
        "provenance": "new_source_capture",
        "case_id": "dev",
        "article_sha256": "b" * 64,
        "prefix_ids_sha256": subject.canonical([1, 2, 3]),
        "source_geometry": {"layers": 32, "width": 8192},
        "shape": [32, 7, 8192],
        "dtype": "torch.float32",
    }
    monkeypatch.setattr(
        subject, "sha256", lambda _path: pytest.fail("source tensor was rehashed")
    )
    loaded = subject.load_source(record, torch)
    assert loaded["source"].shape == source.shape


def test_load_source_rejects_payload_identity_drift(tmp_path: Path) -> None:
    path = tmp_path / "source.pt"
    torch.save(
        {
            "schema": None,
            "case_id": "wrong",
            "source_geometry": {},
            "source": torch.zeros(1),
        },
        path,
    )
    record = {
        "file": {"path": str(path), "bytes": path.stat().st_size, "sha256": "d" * 64},
        "stat_identity": subject.stat_identity(path),
        "provenance": "accepted_fit_reuse",
        "case_id": "expected",
        "article_sha256": "e" * 64,
        "prefix_ids_sha256": subject.canonical([]),
        "source_geometry": {},
        "shape": [1],
        "dtype": "torch.float32",
    }
    with pytest.raises(subject.EvaluationPhaseError, match="source payload changed"):
        subject.load_source(record, torch)


@pytest.mark.parametrize(
    ("label", "checkpoint_key", "metadata_key", "checkpoint_label", "step"),
    [
        (
            "initialized_start",
            "initialized_checkpoint",
            "initialized_checkpoint_metadata",
            "initialized-start",
            0,
        ),
        (
            "endpoint",
            "endpoint_checkpoint",
            "endpoint_checkpoint_metadata",
            "endpoint-02048",
            2048,
        ),
        (
            "seeded_untrained",
            "seeded_untrained_checkpoint",
            "seeded_untrained_metadata",
            "seeded-untrained",
            0,
        ),
    ],
)
def test_load_adapter_uses_explicit_metadata_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    checkpoint_key: str,
    metadata_key: str,
    checkpoint_label: str,
    step: int,
) -> None:
    checkpoint = tmp_path / f"{label}.pt"
    checkpoint.write_bytes(b"checkpoint")
    metadata = tmp_path / f"{label}.json"
    expected_manifest = {"manifest_sha256": label}
    metadata.write_text(json.dumps({"adapter_manifest": expected_manifest}))

    class Adapter:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def to(self, *_args: Any, **_kwargs: Any) -> "Adapter":
            return self

        def eval(self) -> "Adapter":
            return self

        def requires_grad_(self, _value: bool) -> "Adapter":
            return self

        def load_state_dict(self, state: dict[str, Any], strict: bool) -> None:
            assert state == {} and strict

    fake_torch = SimpleNamespace(
        float32="float32",
        load=lambda *_args, **_kwargs: {
            "label": checkpoint_label,
            "step": step,
            "dimensions": subject.DIMENSIONS,
            "mapping": "normalized_depth",
            "seed": subject.SEED,
            "state_dict": {},
        },
    )
    mods = {
        "selected_layer_training": SimpleNamespace(
            mapped_adapter_class=lambda *_args: Adapter
        ),
        "mesh_adapter": SimpleNamespace(PositionAwareAdapter=object),
        "fit_probe": SimpleNamespace(_manifest=lambda *_args: expected_manifest),
    }
    config = {
        checkpoint_key: {
            "path": str(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "sha256": "f" * 64,
        },
        metadata_key: {
            "path": str(metadata),
            "bytes": metadata.stat().st_size,
            "sha256": subject.sha256(metadata),
        },
    }
    monkeypatch.setattr(subject, "stat_check", lambda value: Path(value["path"]))
    adapter = subject.load_adapter(config, label, mods, fake_torch, object())
    assert isinstance(adapter, Adapter)


def test_prepare_output_refuses_existing_directory(tmp_path: Path) -> None:
    output = tmp_path / "run-v1"
    subject.prepare_output(output)
    with pytest.raises(FileExistsError):
        subject.prepare_output(output)


def test_wrong_source_plan_is_frozen_bijection() -> None:
    data = json.loads((ROOT / "data-v1/cases-v1.json").read_text())
    wrong = json.loads((ROOT / "wrong-source-plan-v1.json").read_text())
    validation = data["validation_cases"]
    rows = wrong["permutation"]
    assert [row["case_id"] for row in rows] == [row["id"] for row in validation]
    assert len({row["donor_id"] for row in rows}) == 64
    assert all(row["case_id"] != row["donor_id"] for row in rows)
    assert all(
        row["case_article_sha256"] != row["donor_article_sha256"] for row in rows
    )


def test_actual_accepted_initializer_evidence_matches_consumer_keysets() -> None:
    accepted = (
        ROOT.parent / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/initialization"
    )
    report = json.loads((accepted / "report.json").read_text())
    proof = json.loads((accepted / "seeded-control-proof.json").read_text())
    assert set(report) == subject.INITIALIZATION_REPORT_KEYS
    assert set(proof) == subject.SEEDED_CONTROL_PROOF_KEYS
    assert report["seeded_control_proof"]["sha256"] == subject.sha256(
        accepted / "seeded-control-proof.json"
    )


def _write_bound(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return subject.binding(path)


def _flags() -> dict[str, bool]:
    return dict(subject.FLAGS)


def production_config(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    data_path = ROOT / "data-v1/cases-v1.json"
    data = json.loads(data_path.read_text())
    wrong_path = ROOT / "wrong-source-plan-v1.json"
    wrong = json.loads(wrong_path.read_text())
    token_counts: dict[str, int] = {}
    for row in wrong["permutation"]:
        token_counts[row["case_id"]] = row["correct_source_prefix_tokens"]
        token_counts[row["donor_id"]] = row["donor_source_prefix_tokens"]
    ids = list(data["training_ids"]) + list(data["validation_ids"])
    records = []
    for index, case_id in enumerate(ids):
        provenance = "accepted_fit_reuse" if index < 20 else "new_source_capture"
        case = next(
            (row for row in data["validation_cases"] if row["id"] == case_id), None
        )
        records.append(
            {
                "case_id": case_id,
                "article_sha256": case["article_sha256"] if case else f"{index:064x}",
                "study_split": "validation" if case else "training",
                "provenance": provenance,
                "shape": [32, token_counts.get(case_id, 3), 8192],
                "dtype": "torch.float32",
                "source_geometry": {"layers": 32, "width": 8192},
                "prefix_ids_sha256": "1" * 64,
                "file": {
                    "path": f"/captures/{case_id}.pt",
                    "bytes": 1,
                    "sha256": f"{index:064x}",
                },
                "stat_identity": {
                    "path": f"/captures/{case_id}.pt",
                    "bytes": 1,
                    "device": 1,
                    "inode": index + 1,
                    "mtime_ns": 1,
                },
            }
        )
    source = _write_bound(tmp_path / "source.json", {"records": records})
    capture_result_value = {
        "config_sha256": "a" * 64,
        "combined_manifest": source,
        **_flags(),
    }
    capture_result = _write_bound(
        tmp_path / "capture-result.json", capture_result_value
    )
    capture_physical_value = {
        "schema": "olmo-granite-route-source-capture-physical-closure/v1",
        "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "config": {"path": "/capture/config.json", "bytes": 1, "sha256": "a" * 64},
        "result": capture_result,
        "new_tensor_bindings": [row["file"] for row in records[20:]],
        "reused_stat_identities": [row["stat_identity"] for row in records[:20]],
        "new_tensor_files_rehashed": 2092,
        "reused_files_statted": 20,
        "historical_files_rehashed": 0,
        "strict_zero_cleanup": True,
        "original_lock_released": True,
        "protected_pid_present": 68068,
        **_flags(),
    }
    capture_physical = _write_bound(
        tmp_path / "capture-physical.json", capture_physical_value
    )
    capture_accept = _write_bound(
        tmp_path / "capture-acceptance.json",
        {
            "schema": "olmo-granite-route-source-capture-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_SOURCE_CAPTURE_PHASE",
            "approved": True,
            "config_sha256": "a" * 64,
            "result": capture_result,
            "physical_closure": capture_physical,
            **_flags(),
        },
    )
    checkpoints: dict[str, dict[str, Any]] = {}
    for name in ("initialized", "endpoint", "seeded"):
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        checkpoints[name] = subject.binding(path)
    manifest = {
        "manifest_sha256": "2" * 64,
        "tensor_count": 1,
        "finite": True,
        "tensors": [],
    }
    initialized_manifest = _write_bound(
        tmp_path / "initialized-manifest.json", manifest
    )
    metadata_values = {
        "initialized": {
            "schema": "olmo-granite-adapter-fit-checkpoint/v1",
            "label": "initialized-start",
            "step": 0,
            "checkpoint": checkpoints["initialized"],
        },
        "endpoint": {
            "schema": "olmo-granite-route-training-checkpoint/v1",
            "label": "endpoint-02048",
            "step": 2048,
            "checkpoint": checkpoints["endpoint"],
        },
        "seeded": {
            "schema": "olmo-granite-adapter-fit-checkpoint/v1",
            "label": "seeded-untrained",
            "step": 0,
            "checkpoint": checkpoints["seeded"],
        },
    }
    metadata = {}
    for name, value in metadata_values.items():
        value.update(
            {
                "dimensions": subject.DIMENSIONS,
                "mapping": "normalized_depth",
                "seed": subject.SEED,
                "objective": "pure_kl",
                "adapter_manifest": manifest,
                **_flags(),
            }
        )
        metadata[name] = _write_bound(tmp_path / f"{name}-metadata.json", value)
    seeded_proof = _write_bound(
        tmp_path / "seeded-proof.json",
        {
            "schema": "olmo-granite-adapter-fit-seeded-control-proof/v1",
            "adapter_class": "PositionAwareAdapter",
            "dimensions": subject.DIMENSIONS,
            "mapping": "normalized_depth",
            "seed": subject.SEED,
            "state_rows": [],
            "pre_initialization_state_equal": True,
            "storage_aliased": False,
            "original_normalization_preserved": True,
            **_flags(),
        },
    )
    initialization = _write_bound(
        tmp_path / "initialization.json",
        {
            "schema": "olmo-granite-adapter-fit-initialization/v1",
            "case_ids": data["initialization_ids"],
            "declarations": [],
            "layers": [],
            "load_precision_evidence": {},
            "mapping": list(range(40)),
            "pre_initialization_adapter": {},
            "reports": [],
            "seeded_control_proof": seeded_proof,
            "timings": {},
            "adapter_manifest": manifest,
            **_flags(),
        },
    )
    fit_result_value = {
        "config_sha256": "b" * 64,
        "initialization": initialization,
        **_flags(),
    }
    fit_result = _write_bound(tmp_path / "fit-result.json", fit_result_value)
    fit_physical = _write_bound(
        tmp_path / "fit-physical.json",
        {
            "schema": "olmo-granite-adapter-fit-physical-closure/v1",
            "verdict": "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE",
            "config": {"sha256": "b" * 64},
            "result": fit_result,
            "tensor_bindings": {
                checkpoints["initialized"]["path"]: checkpoints["initialized"],
                checkpoints["seeded"]["path"]: checkpoints["seeded"],
            },
            **_flags(),
        },
    )
    fit_accept = _write_bound(
        tmp_path / "fit-accept.json",
        {
            "schema": "olmo-granite-adapter-fit-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_BOUNDED_TRAIN_FIT",
            "approved": True,
            "classification": "FIT_IMPROVED",
            "result": fit_result,
            "physical_closure": fit_physical,
            **_flags(),
        },
    )
    model_before = _write_bound(
        tmp_path / "training-model-before.json", {"manifest_sha256": "3" * 64}
    )
    training_evidence = {
        "training_summary": {
            "path": "/training/summary.json",
            "bytes": 1,
            "sha256": "4" * 64,
        },
        "endpoint_change_proof": {
            "path": "/training/change.json",
            "bytes": 1,
            "sha256": "5" * 64,
        },
        "optimizer_state_final": {
            "path": "/training/optimizer.json",
            "bytes": 1,
            "sha256": "6" * 64,
        },
        "initialized_checkpoint_identity": {
            "path": "/training/identity.json",
            "bytes": 1,
            "sha256": "7" * 64,
        },
    }
    endpoint_frozen = _write_bound(
        tmp_path / "endpoint-frozen.json",
        {
            "schema": "olmo-granite-route-training-endpoint-frozen/v1",
            "endpoint": metadata["endpoint"],
            "training_summary": training_evidence["training_summary"],
            "endpoint_change_proof": training_evidence["endpoint_change_proof"],
            "final_optimizer_state": training_evidence["optimizer_state_final"],
            "initialized_checkpoint_identity": training_evidence[
                "initialized_checkpoint_identity"
            ],
            "updates": 2048,
            "evaluation_observed": False,
            **_flags(),
        },
    )
    training_result_value = {
        "config_sha256": "c" * 64,
        "endpoint": metadata["endpoint"],
        "endpoint_frozen": endpoint_frozen,
        "model_before": model_before,
        **training_evidence,
        **_flags(),
    }
    training_result = _write_bound(
        tmp_path / "training-result.json", training_result_value
    )
    training_physical = _write_bound(
        tmp_path / "training-physical.json",
        {
            "schema": "olmo-granite-route-training-physical-closure/v1",
            "verdict": "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE",
            "config": {"sha256": "c" * 64},
            "result": training_result,
            "endpoint": checkpoints["endpoint"],
            **_flags(),
        },
    )
    training_accept = _write_bound(
        tmp_path / "training-accept.json",
        {
            "schema": "olmo-granite-route-training-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_ROUTE_TRAINING_PHASE",
            "approved": True,
            "config_sha256": "c" * 64,
            "result": training_result,
            "physical_closure": training_physical,
            **_flags(),
        },
    )
    plan = tmp_path / "PLAN.md"
    plan.write_text("plan\n")
    plan_binding = subject.binding(plan)
    plan_approval = _write_bound(
        tmp_path / "plan-approval.json",
        {
            "schema": "olmo-granite-route-prospective-plan-data-approval/v1",
            "verdict": "APPROVE_PROSPECTIVE_PLAN_AND_FROZEN_DATA",
            "approved": True,
            "launch_approved": False,
            "plan": plan_binding,
            **_flags(),
        },
    )
    readiness = _write_bound(
        tmp_path / "readiness.json",
        {
            "schema": "olmo-granite-route-data-readiness/v1",
            "verdict": "PASS_POSITIVE_FIT_GATED_DATA_FREEZE",
            "positive_fit_classification": "FIT_IMPROVED",
            "cases_sha256": subject.sha256(data_path),
            **_flags(),
        },
    )
    generic = _write_bound(tmp_path / "generic.json", {"models": {"granite": {}}})
    driver = subject.binding(ROOT / "eval_phase.py")
    config: dict[str, Any] = {
        "schema": subject.CONFIG_SCHEMA,
        "worker_id": "h100",
        "seed": subject.SEED,
        "helpers": {name: driver for name in subject.HELPER_IMPORT_ORDER},
        "code": {"driver": driver, "launcher": driver},
        "data": subject.binding(data_path),
        "data_readiness": readiness,
        "capture_acceptance": capture_accept,
        "capture_result": capture_result,
        "capture_physical_closure": capture_physical,
        "source_manifest": source,
        "training_acceptance": training_accept,
        "training_result": training_result,
        "training_physical_closure": training_physical,
        "fit_acceptance": fit_accept,
        "fit_result": fit_result,
        "fit_physical_closure": fit_physical,
        "initialized_checkpoint": checkpoints["initialized"],
        "initialized_checkpoint_metadata": metadata["initialized"],
        "initialized_adapter_manifest": initialized_manifest,
        "initialization_report": initialization,
        "endpoint_checkpoint": checkpoints["endpoint"],
        "endpoint_checkpoint_metadata": metadata["endpoint"],
        "seeded_untrained_checkpoint": checkpoints["seeded"],
        "seeded_untrained_metadata": metadata["seeded"],
        "seeded_control_proof": seeded_proof,
        "wrong_source_plan": subject.binding(wrong_path),
        "manifest": generic,
        "plan": plan_binding,
        "plan_approval": plan_approval,
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 30718008,
        },
        "output_root": "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/evaluation-v1/attempt-v1",
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "models": {
            "source": {
                "identity": subject.SOURCE_IDENTITY,
                "load_dtype": "float16",
                "execution_dtype": "float32",
            },
            "target": {
                "identity": subject.TARGET_IDENTITY,
                "artifact_manifest_sha256": subject.TARGET_ARTIFACT,
                "load_dtype": "bfloat16",
                "execution_dtype": "float32",
            },
        },
        "dimensions": subject.DIMENSIONS,
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": subject.FLAGS,
    }
    config_path = tmp_path / "protocol.json"
    config_path.write_text(json.dumps(config, sort_keys=True))
    return config, config_path


def test_validate_config_accepts_production_shaped_contract(tmp_path: Path) -> None:
    config, path = production_config(tmp_path)
    validated = subject.validate_config(config, path, subject.sha256(path))
    assert [row["id"] for row in validated["dev"]] == config_ids(config)


def config_ids(config: dict[str, Any]) -> list[str]:
    return json.loads(Path(config["data"]["path"]).read_text())["validation_ids"]


def test_validate_config_rejects_wrong_source_semantic_drift(tmp_path: Path) -> None:
    config, path = production_config(tmp_path)
    wrong = json.loads(Path(config["wrong_source_plan"]["path"]).read_text())
    wrong["permutation"][0]["donor_article_sha256"] = wrong["permutation"][0][
        "case_article_sha256"
    ]
    mutated = _write_bound(tmp_path / "wrong-mutated.json", wrong)
    config["wrong_source_plan"] = mutated
    path.write_text(json.dumps(config, sort_keys=True))
    with pytest.raises(subject.EvaluationPhaseError, match="permutation semantics"):
        subject.validate_config(config, path, subject.sha256(path))


def test_validate_config_rejects_checkpoint_metadata_schema_drift(
    tmp_path: Path,
) -> None:
    config, path = production_config(tmp_path)
    metadata = json.loads(
        Path(config["initialized_checkpoint_metadata"]["path"]).read_text()
    )
    metadata["unfrozen_extra"] = True
    config["initialized_checkpoint_metadata"] = _write_bound(
        tmp_path / "initialized-mutated.json", metadata
    )
    path.write_text(json.dumps(config, sort_keys=True))
    with pytest.raises(
        subject.EvaluationPhaseError, match="initialized_checkpoint lineage"
    ):
        subject.validate_config(config, path, subject.sha256(path))
