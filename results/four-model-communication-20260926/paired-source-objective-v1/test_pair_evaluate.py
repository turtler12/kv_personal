from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
DIAGNOSTIC = RESULTS / "counterfactual-logit-diagnostic"
SPEC = importlib.util.spec_from_file_location("paired_pair_evaluate", HERE / "pair_evaluate.py")
assert SPEC is not None and SPEC.loader is not None
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frozen_modules():
    sys.path.insert(0, str(DIAGNOSTIC))
    try:
        cache = importlib.import_module("runtime_cache")
        stages = importlib.import_module("runtime_stages")
    finally:
        sys.path.pop(0)
    return cache, stages


def _source_record(cache, path: Path, token_case: dict, variant: str, plan_sha: str) -> dict:
    source_geometry = token_case["geometry"][variant]["source"]
    semantic = {
        side: {"schema": "tiny", "side": side, "variant": variant}
        for side in ("source", "target")
    }
    for side in semantic:
        token_case["geometry"][variant][side]["semantic_coordinates_sha256"] = evaluate.hashlib.sha256(
            json.dumps(semantic[side], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    metadata = {
        "case_id": token_case["case_id"],
        "variant": variant,
        "domain": "source",
        "model_identity": evaluate.SOURCE_IDENTITY,
        "geometry_sha256": source_geometry["geometry_sha256"],
        "geometry": token_case["geometry"][variant],
        "semantic_geometry": semantic,
        "plan_sha256": plan_sha,
        "derivation": {
            "kind": "source_prefill",
            "method": "source-prefill-content",
            "prefix_ids_sha256": source_geometry["prefix_ids_sha256"],
            "model_artifacts_sha256": "3" * 64,
        },
    }
    tensor = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
    if variant == "counterfactual":
        tensor = tensor + 1
    return cache.save_content(path, tensor, metadata)


def test_map_reused_source_case_preserves_dual_plan_lineage_and_physical_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache, stages = _frozen_modules()
    assert sys.modules["runtime_cache"] is cache
    assert sys.modules["runtime_stages"] is stages
    capture_sha, evaluation_sha = "1" * 64, "2" * 64
    geometry = {}
    for variant in ("original", "counterfactual"):
        geometry[variant] = {
            "source": {
                "geometry_sha256": ("4" if variant == "original" else "5") * 64,
                "prefix_ids_sha256": ("6" if variant == "original" else "7") * 64,
                "content_shape": [1, 2, 2],
            },
            "target": {
                "geometry_sha256": ("8" if variant == "original" else "9") * 64,
                "content_shape": [1, 2, 2],
            },
        }
    token_case = {"case_id": "tiny-case", "geometry": geometry}
    tokenization = tmp_path / "tokenization.json"
    tokenization.write_text(json.dumps({"runtime": {"source_identity": evaluate.SOURCE_IDENTITY}}))
    capture_plan = {"plan_sha256": capture_sha, "tokenization_path": str(tokenization)}
    checkpoint = tmp_path / "endpoint.pt"
    checkpoint.write_bytes(b"endpoint")
    evaluation_plan = {
        "plan_sha256": evaluation_sha,
        "bindings": {
            "checkpoint": {
                "path": str(checkpoint),
                "sha256": _sha(checkpoint),
                "bytes": checkpoint.stat().st_size,
            }
        },
    }
    sources = {
        variant: _source_record(
            cache, tmp_path / f"source-{variant}.pt", token_case, variant, capture_sha
        )
        for variant in ("original", "counterfactual")
    }
    spool_checks = []
    resident_checks = []
    original_spool = cache.check_spool_budget
    original_resident = cache.check_resident_budget
    monkeypatch.setattr(cache, "check_spool_budget", lambda *values, **kwargs: (
        spool_checks.append(values), original_spool(*values, **kwargs))[1])
    monkeypatch.setattr(cache, "check_resident_budget", lambda *values, **kwargs: (
        resident_checks.append(values), original_resident(*values, **kwargs))[1])

    class AdapterOps:
        @staticmethod
        def map_content(_adapter, source, _alignment):
            return source * 2

    class Rendering:
        @staticmethod
        def alignment_plan(source, target, *, device):
            assert device == "cpu" and source["variant"] == target["variant"]
            return {"variant": source["variant"]}

    cleaned = []
    runtime = SimpleNamespace(
        device=torch.device("cpu"),
        identity=evaluate.TARGET_IDENTITY,
        cleanup_callback=lambda: cleaned.append(True),
    )
    output = tmp_path / "mapped"
    output.mkdir()
    records = evaluate.map_reused_source_case(
        output,
        sources,
        token_case,
        runtime,
        object(),
        {"mesh_rendering": Rendering, "mesh_adapter": AdapterOps},
        capture_plan,
        evaluation_plan,
    )

    assert list(records) == [
        "original:mapped",
        "original:source_zero",
        "counterfactual:mapped",
        "counterfactual:source_zero",
    ]
    assert len(cleaned) == 4
    for key, record in records.items():
        metadata = record["metadata"]
        assert metadata["capture_plan_sha256"] == capture_sha
        assert metadata["plan_sha256"] == evaluation_sha
        assert metadata["checkpoint_sha256"] == _sha(checkpoint)
        loaded = cache.load_content(record["path"], record, mmap=False)
        if key.endswith("source_zero"):
            assert torch.count_nonzero(loaded).item() == 0
            assert metadata["intervention"]["nonzero_count"] == 0
    assert sources["original"]["metadata"]["plan_sha256"] == capture_sha
    assert (64,) in spool_checks
    assert resident_checks.count((32, 48)) == 2


def test_mutating_mapper_fails_post_evaluation_adapter_proof() -> None:
    adapter = torch.nn.Linear(2, 2, bias=False).float()

    class ManifestDevice:
        @staticmethod
        def parameter_manifest(_torch, model):
            digest = hashlib.sha256()
            for value in model.state_dict().values():
                digest.update(value.detach().cpu().numpy().tobytes())
            return {"state_sha256": digest.hexdigest()}

    before = ManifestDevice.parameter_manifest(torch, adapter)

    class MutatingMapper:
        @staticmethod
        def map_content(model, source, _alignment):
            model.weight.data.add_(1)
            return source

    MutatingMapper.map_content(adapter, torch.ones(1, 1, 2), {})
    with pytest.raises(ValueError, match="changed frozen adapter"):
        evaluate.frozen_adapter_evidence(torch, ManifestDevice, adapter, before)

    stable = ManifestDevice.parameter_manifest(torch, adapter)
    proof = evaluate.frozen_adapter_evidence(torch, ManifestDevice, adapter, stable)
    assert proof == {"before_state_manifest": stable, "after_state_manifest": stable,
                     "identical": True}


def test_real_frozen_protocol_has_exact_six_arm_order() -> None:
    protocol = json.loads((DIAGNOSTIC / "protocol-v4.json").read_text())
    case_id = protocol["inventory"]["primary"][0]["case_id"]
    rows = evaluate.case_inventory(protocol, case_id)
    assert tuple(
        (row["inventory"], row["arm"], row["variant"]) for row in rows
    ) == evaluate.CASE_INVENTORY

    changed = json.loads(json.dumps(protocol))
    first = next(
        index
        for index, row in enumerate(changed["inventory"]["primary"])
        if row["case_id"] == case_id
    )
    changed["inventory"]["primary"][first], changed["inventory"]["primary"][first + 1] = (
        changed["inventory"]["primary"][first + 1],
        changed["inventory"]["primary"][first],
    )
    with pytest.raises(ValueError, match="inventory or order"):
        evaluate.case_inventory(changed, case_id)


class Device:
    @staticmethod
    def parameter_manifest(_torch, _adapter):
        return {"manifest_sha256": "a" * 64, "tensor_count": 2}


def _endpoint_fixture(tmp_path: Path) -> tuple[dict, Path, dict, torch.nn.Module, dict]:
    checkpoint = tmp_path / "endpoint.pt"
    checkpoint.write_bytes(b"paired endpoint")
    parent_sha = evaluate.PARENT_SHA256
    protocol_sha = "c" * 64
    plan_sha = "d" * 64
    prepared_sha = "e" * 64
    capture_sha = "f" * 64
    manifest = Device.parameter_manifest(torch, None)
    result = {
        "schema": evaluate.ENDPOINT_SCHEMA,
        "arm": "control",
        "training_protocol_sha256": protocol_sha,
        "plan_sha256": plan_sha,
        "parent_checkpoint_sha256": parent_sha,
        "source_identity": evaluate.SOURCE_IDENTITY,
        "target_identity": evaluate.TARGET_IDENTITY,
        "prepared_sha256": prepared_sha,
        "capture_manifest_sha256": capture_sha,
        "updates": 64,
        "epochs": 4,
        "case_count": 16,
        "optimizer_resumed": False,
        "target_parameters_unchanged": True,
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "sha256": _sha(checkpoint),
            "bytes": checkpoint.stat().st_size,
            "step": 64,
            "source_identity": evaluate.SOURCE_IDENTITY,
            "target_identity": evaluate.TARGET_IDENTITY,
            "state_manifest": manifest,
        },
        "adapter": {
            "dtype": "torch.float32",
            "device": "cuda:0",
            "finite": True,
            "state_manifest": manifest,
            "changed_tensors": 2,
        },
        "adapter_changed_tensors": 2,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    result_path = tmp_path / "endpoint-result.json"
    result_path.write_text(json.dumps(result))
    plan = {
        "bindings": {
            "checkpoint": {
                "path": str(checkpoint.resolve()),
                "sha256": _sha(checkpoint),
                "bytes": checkpoint.stat().st_size,
            },
            "endpoint_stage_result": {
                "path": str(result_path.resolve()),
                "sha256": _sha(result_path),
                "bytes": result_path.stat().st_size,
            },
        },
        "checkpoint_expectation": {
            "arm": "control",
            "step": 64,
            "source_identity": evaluate.SOURCE_IDENTITY,
            "target_identity": evaluate.TARGET_IDENTITY,
            "parent_checkpoint_sha256": parent_sha,
            "training_protocol_sha256": protocol_sha,
            "training_plan_sha256": plan_sha,
            "prepared_sha256": prepared_sha,
            "capture_manifest_sha256": capture_sha,
        },
    }
    saved = {
        "schema": "mesh-directed-adapter/v2",
        "step": 64,
        "quality_certified": False,
        "provenance": {
            "source_identity": evaluate.SOURCE_IDENTITY,
            "target_identity": evaluate.TARGET_IDENTITY,
            "paired_source_objective": {
                "arm": "control",
                "relative_step": 64,
                "parent_checkpoint_sha256": parent_sha,
                "training_protocol_sha256": protocol_sha,
                "training_plan_sha256": plan_sha,
                "prepared_sha256": prepared_sha,
                "capture_manifest_sha256": capture_sha,
                "source_identity": evaluate.SOURCE_IDENTITY,
                "target_identity": evaluate.TARGET_IDENTITY,
                "fresh_optimizer": True,
                "optimizer_resumed": False,
            },
        },
    }
    adapter = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)).float()
    return plan, checkpoint, saved, adapter, result


def test_endpoint_checkpoint_validation_binds_file_provenance_and_state(tmp_path: Path) -> None:
    plan, checkpoint, saved, adapter, _result = _endpoint_fixture(tmp_path)
    evidence = evaluate.validate_checkpoint(
        torch=torch,
        device=Device,
        evaluation_plan=plan,
        checkpoint_path=checkpoint,
        saved=saved,
        adapter=adapter,
        expected_step=64,
        expected_arm="control",
        expected_device_type="cpu",
    )
    assert evidence["state_manifest"] == Device.parameter_manifest(torch, adapter)
    assert evidence["endpoint_stage_result_sha256"] == plan["bindings"]["endpoint_stage_result"]["sha256"]

    checkpoint.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="checkpoint file differs"):
        evaluate.validate_checkpoint(
            torch=torch,
            device=Device,
            evaluation_plan=plan,
            checkpoint_path=checkpoint,
            saved=saved,
            adapter=adapter,
            expected_step=64,
            expected_arm="control",
            expected_device_type="cpu",
        )


def test_parent_metadata_allowed_but_endpoint_arm_protocol_and_finiteness_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"historical parent")
    monkeypatch.setattr(evaluate, "PARENT_SHA256", _sha(parent))
    plan = {
        "bindings": {
            "checkpoint": {
                "path": str(parent.resolve()),
                "sha256": _sha(parent),
                "bytes": parent.stat().st_size,
            }
        },
        "checkpoint_expectation": {
            "arm": "parent",
            "step": 4608,
            "source_identity": evaluate.SOURCE_IDENTITY,
            "target_identity": evaluate.TARGET_IDENTITY,
        },
    }
    saved = {
        "schema": "mesh-directed-adapter/v2",
        "step": 4608,
        "quality_certified": False,
        "provenance": {
            "source_identity": evaluate.SOURCE_IDENTITY,
            "target_identity": evaluate.TARGET_IDENTITY,
            "historical_campaign": True,
        },
    }
    adapter = torch.nn.Linear(2, 2).float()
    assert evaluate.validate_checkpoint(
        torch=torch,
        device=Device,
        evaluation_plan=plan,
        checkpoint_path=parent,
        saved=saved,
        adapter=adapter,
        expected_step=4608,
        expected_arm="parent",
        expected_device_type="cpu",
    )["arm"] == "parent"

    endpoint_plan, checkpoint, endpoint_saved, endpoint_adapter, result = _endpoint_fixture(tmp_path)
    result["arm"] = "sensitivity"
    result_path = Path(endpoint_plan["bindings"]["endpoint_stage_result"]["path"])
    result_path.write_text(json.dumps(result))
    endpoint_plan["bindings"]["endpoint_stage_result"].update(
        sha256=_sha(result_path), bytes=result_path.stat().st_size
    )
    with pytest.raises(ValueError, match="training-stage result"):
        evaluate.validate_checkpoint(
            torch=torch,
            device=Device,
            evaluation_plan=endpoint_plan,
            checkpoint_path=checkpoint,
            saved=endpoint_saved,
            adapter=endpoint_adapter,
            expected_step=64,
            expected_arm="control",
            expected_device_type="cpu",
        )

    next(endpoint_adapter.parameters()).data.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite FP32"):
        evaluate.validate_checkpoint(
            torch=torch,
            device=Device,
            evaluation_plan={
                **endpoint_plan,
                "bindings": {
                    **endpoint_plan["bindings"],
                    "endpoint_stage_result": {
                        **endpoint_plan["bindings"]["endpoint_stage_result"],
                    },
                },
            },
            checkpoint_path=checkpoint,
            saved=endpoint_saved,
            adapter=endpoint_adapter,
            expected_step=64,
            expected_arm="control",
            expected_device_type="cpu",
        )
