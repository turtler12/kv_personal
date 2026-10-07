from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "build_capture_bundle.py"


def load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fresh_map_capture_bundle_test", DRIVER
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def false_flags() -> dict[str, bool]:
    return {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }


def binding(data: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def future_training_files(builder: Any, root: Path) -> dict[str, Path]:
    root.mkdir()
    config_path = root / "protocol-gh200-v1.json"
    config_raw = builder.TRAINING_FILES["training-config.json"].read_bytes()
    config_path.write_bytes(config_raw)
    config_binding = binding(config_raw, config_path)
    arms = [
        "fresh_normalized_depth",
        "fresh_evaluated_direct_primary_monotone_2ff7d727",
    ]
    endpoint_stats = []
    arm_results = {}
    for index, arm in enumerate(arms):
        endpoint_stat = {
            "path": f"/attempt/{arm}/adapter-endpoint-{arm}-00960.pt",
            "bytes": 100,
            "device": 1,
            "inode": index + 100,
            "mtime_ns": 1,
            "mode": 33188,
        }
        endpoint_stats.append(endpoint_stat)
        arm_results[arm] = {
            "updates": 960,
            "optimizer_steps": 960,
            "strict_zero_cleanup": True,
            "endpoint": {
                "checkpoint": {
                    "path": endpoint_stat["path"],
                    "bytes": 100,
                    "sha256": str(index + 1) * 64,
                },
                "checkpoint_stat_identity": endpoint_stat,
            },
        }
    result = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-result/v1",
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "arms": arms,
        "updates_per_arm": 960,
        "total_updates": 1920,
        "endpoints_written": 2,
        "new_endpoint_hashes": 2,
        "historical_tensor_files_hashed": 0,
        "teacher_use_cache": False,
        "native_prefix_content_used": False,
        "cache_mse_computed": False,
        "arm_results": arm_results,
        "strict_zero_initialization_cleanup": True,
        "strict_zero_arm_cleanups": 2,
        **false_flags(),
    }
    result_path = root / "training-result-v1.json"
    result_raw = raw(result)
    result_path.write_bytes(result_raw)
    physical = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-physical-closure/v1",
        "verdict": "PASS_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING_PHYSICAL_CLOSURE",
        "config": config_binding,
        "endpoint_stat_identities": endpoint_stats,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_statted": 2,
        "new_endpoint_files_hashed_by_collector": 0,
        "producer_endpoint_hash_receipts": 2,
        "tensor_files_transported": 0,
        "contains_tensors": False,
        **false_flags(),
    }
    physical_path = root / "training-physical-closure-v1.json"
    physical_raw = raw(physical)
    physical_path.write_bytes(physical_raw)
    acceptance = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING",
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "config": config_binding,
        "result": binding(result_raw, result_path),
        "physical_closure": binding(physical_raw, physical_path),
        "raw_response": {
            "path": str(root / "raw.json"),
            "bytes": 1,
            "sha256": "a" * 64,
        },
        "collector": {
            "path": str(root / "collect_training.py"),
            "bytes": 1,
            "sha256": "b" * 64,
        },
        "metadata_files": 39,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "endpoints_written": 2,
        "total_updates": 1920,
        "strict_zero_cleanup": True,
        **false_flags(),
    }
    acceptance_path = root / "training-independent-acceptance-v1.json"
    acceptance_path.write_bytes(raw(acceptance))
    return {
        "training-config.json": config_path,
        "training-independent-acceptance-v1.json": acceptance_path,
        "training-result-v1.json": result_path,
        "training-physical-closure-v1.json": physical_path,
    }


def test_missing_future_acceptance_stops_before_runtime_derivation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load()
    missing = tmp_path / "missing"
    monkeypatch.setattr(
        builder,
        "TRAINING_FILES",
        {name: missing / name for name in builder.TRAINING_FILES},
    )
    called = False
    original = builder._module

    def sentinel(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        return original(*args, **kwargs)

    monkeypatch.setattr(builder, "_module", sentinel)
    with pytest.raises(builder.BuildError, match="missing regular prerequisite"):
        builder.prepare_payload()
    assert called is False
    assert not list(tmp_path.glob("**/upload-v1"))


def test_actual_metadata_shaped_payload_replays_producer_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load()
    files = future_training_files(builder, tmp_path / "accepted-training")
    monkeypatch.setattr(builder, "TRAINING_FILES", files)
    config, payloads, snapshots = builder.prepare_payload()
    assert (
        config["schema"]
        == "qwen-granite-fresh-map-initialization-source-capture-config/v1"
    )
    assert config["capture"] == {
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "content_dtype": "float32",
        "source_only": True,
        "scored_tokens": 64,
        "total_source_tokens": 26117,
        "total_raw_bytes": 7702216704,
        "new_source_tokens": 26117,
        "new_raw_bytes": 7702216704,
        "dev_prefix_preprocessing_allowed": True,
        "dev_continuation_or_target_forward_allowed": False,
        "recipient_forward_allowed": False,
    }
    assert len(payloads) == 16
    assert set(config["helpers"]) == set(builder.HELPERS)
    assert set(config["code"]) == {"driver", "launcher"}
    assert not any(name.endswith((".pt", ".bin", ".safetensors")) for name in payloads)
    assert config["tensor_budget"]["new_files"] == 64
    assert config["tensor_budget"]["serialized_bytes_maximum"] == 8606656103
    snapshots.revalidate()


def test_training_endpoint_stat_rebind_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load()
    files = future_training_files(builder, tmp_path / "accepted-training")
    result_path = files["training-result-v1.json"]
    result = json.loads(result_path.read_bytes())
    arm = result["arms"][0]
    result["arm_results"][arm]["endpoint"]["checkpoint_stat_identity"]["inode"] = 999
    changed_result_raw = raw(result)
    result_path.write_bytes(changed_result_raw)
    acceptance_path = files["training-independent-acceptance-v1.json"]
    acceptance = json.loads(acceptance_path.read_bytes())
    acceptance["result"] = binding(changed_result_raw, result_path)
    acceptance_path.write_bytes(raw(acceptance))
    monkeypatch.setattr(builder, "TRAINING_FILES", files)
    with pytest.raises(builder.BuildError, match="producer rejected"):
        builder.prepare_payload()


def test_snapshot_rejects_symlink_and_final_replacement(tmp_path: Path) -> None:
    builder = load()
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    snapshots = builder.Snapshots()
    with pytest.raises(builder.BuildError, match="missing regular prerequisite"):
        snapshots.get(link)
    snapshots.get(target)
    replacement = tmp_path / "replacement.json"
    replacement.write_text("[]\n")
    os.replace(replacement, target)
    with pytest.raises(builder.BuildError, match="changed after validation"):
        snapshots.revalidate()


def test_no_output_or_archive_api_is_exposed() -> None:
    builder = load()
    assert not hasattr(builder, "build")
    assert not hasattr(builder, "_archive")
    assert not hasattr(builder, "_publish_file")
