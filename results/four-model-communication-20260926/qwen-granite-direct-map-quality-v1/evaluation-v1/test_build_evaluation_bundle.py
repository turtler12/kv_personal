from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def dump(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def fixture(subject: Any) -> dict[str, bytes]:
    files = {
        name: (dump({}) if name.endswith(".json") else f"# {name}\n".encode())
        for name in subject.EXTERNAL
    }
    control_checkpoint = {
        "path": "/historical/control.pt",
        "bytes": 100,
        "sha256": "1" * 64,
    }
    direct_checkpoint = {
        "path": "/accepted/direct.pt",
        "bytes": 101,
        "sha256": "2" * 64,
    }
    seeded_checkpoint = {
        "path": "/historical/seed.pt",
        "bytes": 99,
        "sha256": "3" * 64,
    }
    control_metadata = {"checkpoint": control_checkpoint, **subject.FLAGS}
    direct_metadata = {
        "schema": "qwen-granite-direct-map-quality-training-checkpoint/v1",
        "label": "direct_map_endpoint_03456",
        "checkpoint": direct_checkpoint,
        "mapping": subject.TREATMENT,
        "mapping_sha256": subject.MAP_SHA256,
        "seed": 2026100222,
        **subject.FLAGS,
    }
    seeded_metadata = {"checkpoint": seeded_checkpoint, **subject.FLAGS}
    files["pure-kl-control-metadata.json"] = dump(control_metadata)
    files["direct-map-metadata.json"] = dump(direct_metadata)
    files["seeded-untrained-metadata.json"] = dump(seeded_metadata)
    historical = {
        "helpers": {
            "helper": {"path": "/accepted/helper.py", "bytes": 1, "sha256": "a" * 64}
        },
        "pure_kl_control_endpoint_03456_checkpoint": control_checkpoint,
        "pure_kl_control_endpoint_03456_metadata": subject.binding(
            files["pure-kl-control-metadata.json"], Path("control.json")
        ),
        "seeded_untrained_checkpoint": seeded_checkpoint,
        "seeded_untrained_metadata": subject.binding(
            files["seeded-untrained-metadata.json"], Path("seed.json")
        ),
        "manifest": {"path": "/accepted/manifest.json", "bytes": 1, "sha256": "b" * 64},
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "external_owner_baseline": [],
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "lock": {"path": "/accepted/lock", "device": 1, "inode": 2},
        "models": {"source": {"identity": "qwen"}, "target": {"identity": "granite"}},
        "dimensions": {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 40,
            "target_width": 2048,
            "rank": 256,
            "residual_rank": 64,
        },
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {
            "native_reference_bytes_maximum": 1 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
    }
    files["historical_evaluation_config.json"] = dump(historical)
    cases = [{"id": f"case-{index:02d}"} for index in range(64)]
    files["data.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-cases/v1",
            "validation_cases": cases,
        }
    )
    files["data-acceptance.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-cohort-independent-acceptance/v1",
            "verdict": "ACCEPT_FROZEN_DIRECT_MAP_QUALITY_COHORT",
            "approved": True,
            "validation_case_count": 64,
            "validation_article_count": 64,
            "data": subject.binding(files["data.json"], Path("data.json")),
            **subject.FLAGS,
        }
    )
    model = dump({"manifest": "accepted"})
    files["accepted-target-model-manifest.json"] = model
    files["capture-result.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-source-capture-result/v1",
            "total_cases": 64,
            "new_cases": 64,
            "reused_cases": 0,
            "source_only": True,
            "recipient_forward_performed": False,
            "dev_continuation_or_target_forward_performed": False,
            **subject.FLAGS,
        }
    )
    files["capture-physical-closure.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-source-capture-physical-closure/v1",
            "verdict": "PASS_DIRECT_MAP_QUALITY_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
            "new_tensor_files_rehashed": 64,
            "historical_files_rehashed": 0,
            **subject.FLAGS,
        }
    )
    files["source-manifest.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-source-combined-manifest/v1",
            "total_cases": 64,
            "dev_cases": 64,
            "training_cases": 0,
            "records": [{"case_id": row["id"]} for row in cases],
            **subject.FLAGS,
        }
    )
    files["capture-acceptance.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-source-capture-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_DIRECT_MAP_QUALITY_SOURCE_CAPTURE",
            "approved": True,
            "reviewed_by": "/root/reviewer",
            "result": subject.binding(
                files["capture-result.json"], Path("capture-result.json")
            ),
            "physical_closure": subject.binding(
                files["capture-physical-closure.json"], Path("capture-closure.json")
            ),
            **subject.FLAGS,
        }
    )
    historical_result = dump({"schema": "historical-result", **subject.FLAGS})
    historical_closure = {
        "endpoint_stats": {
            subject.CONTROL: {
                "path": control_checkpoint["path"],
                "bytes": 100,
                "device": 1,
                "inode": 2,
                "mtime_ns": 3,
            }
        },
        "seeded_control_checkpoint_stat": {
            "path": seeded_checkpoint["path"],
            "bytes": 99,
            "device": 1,
            "inode": 3,
            "mtime_ns": 4,
        },
        **subject.FLAGS,
    }
    files["historical-training-result.json"] = historical_result
    files["historical-training-physical-closure.json"] = dump(historical_closure)
    files["historical-training-acceptance.json"] = dump(
        {
            "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_PAIRED_TRAINING_PHASE",
            "approved": True,
            "result": subject.binding(
                historical_result, Path("historical-result.json")
            ),
            "physical_closure": subject.binding(
                files["historical-training-physical-closure.json"],
                Path("historical-closure.json"),
            ),
            **subject.FLAGS,
        }
    )
    direct_metadata_binding = subject.binding(
        files["direct-map-metadata.json"], Path("direct-map.json")
    )
    result = {
        "schema": "qwen-granite-direct-map-quality-training-result/v1",
        "arm": subject.TREATMENT,
        "updates": 960,
        "prior_updates": 2496,
        "cumulative_updates": 3456,
        "optimizer_steps": 960,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        "strict_zero_cleanups": 1,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "new_endpoint_files_hashed": 1,
        "historical_tensor_files_hashed": 0,
        "endpoint": direct_metadata_binding,
        **subject.FLAGS,
    }
    closure = {
        "verdict": "PASS_DIRECT_MAP_ONE_ARM_TRAINING_PHYSICAL_CLOSURE",
        "new_endpoint_files_rehashed": 1,
        "historical_checkpoint_files_rehashed": 0,
        "historical_source_files_rehashed": 0,
        "strict_zero_cleanups": 1,
        "endpoint": direct_checkpoint,
        "endpoint_stat": {
            "path": direct_checkpoint["path"],
            "bytes": 101,
            "device": 1,
            "inode": 4,
            "mtime_ns": 5,
        },
        "files": {
            f"run-v1/{subject.TREATMENT}/model-before.json": subject.binding(
                model, Path("model-before.json")
            )
        },
        **subject.FLAGS,
    }
    files["training-result.json"] = dump(result)
    files["training-physical-closure.json"] = dump(closure)
    files["training-acceptance.json"] = dump(
        {
            "schema": "qwen-granite-direct-map-quality-training-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_DIRECT_MAP_ONE_ARM_TRAINING",
            "approved": True,
            "reviewer": "/root/reviewer",
            "result": subject.binding(
                files["training-result.json"], Path("result.json")
            ),
            "physical_closure": subject.binding(
                files["training-physical-closure.json"], Path("closure.json")
            ),
            **subject.FLAGS,
        }
    )
    files["proposal-review.json"] = dump(
        {
            "verdict": "APPROVE_PROSPECTIVE_CPU_PREFLIGHT",
            "gpu_authorized_by_this_receipt": False,
            "proposal": subject.binding(files["proposal.md"], Path("proposal.md")),
            **subject.FLAGS,
        }
    )
    return files


def test_config_matches_final_producer_contract_and_is_tensor_free() -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "evaluation_builder")
    producer = load(HERE / "evaluate_phase.py", "evaluation_producer")
    files = fixture(subject)
    config, payloads = subject.build_config(files)
    assert set(config) == producer.TOP_KEYS
    assert config["timeout_seconds"] == 600
    assert config["inner_timeout_seconds"] == 480
    assert config["pure_kl_control_endpoint_03456_checkpoint"]["sha256"] == "1" * 64
    assert config["direct_map_endpoint_03456_checkpoint"]["sha256"] == "2" * 64
    assert config["seeded_untrained_checkpoint"]["sha256"] == "3" * 64
    anchors = json.loads(payloads["checkpoint-stat-identities.json"])
    assert anchors["historical_files_hashed"] == 0
    assert len(anchors["files"]) == 3
    built = subject.build_payload(files)
    assert built["manifest"]["contains_tensors"] is False
    assert built["manifest"]["training_acceptance_required"] is True
    assert not any(name.endswith(".pt") for name in built["files"])


def test_missing_or_unaccepted_actual_training_fails_closed() -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "evaluation_builder_missing")
    files = fixture(subject)
    files.pop("training-acceptance.json")
    with pytest.raises(subject.EvaluationBundleError, match="missing"):
        subject.build_config(files)
    files = fixture(subject)
    acceptance = json.loads(files["training-acceptance.json"])
    acceptance["approved"] = False
    files["training-acceptance.json"] = dump(acceptance)
    with pytest.raises(subject.EvaluationBundleError, match="acceptance"):
        subject.build_config(files)


def test_map_or_raw_acceptance_binding_change_is_rejected() -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "evaluation_builder_hostile")
    files = fixture(subject)
    metadata = json.loads(files["direct-map-metadata.json"])
    metadata["mapping_sha256"] = "f" * 64
    files["direct-map-metadata.json"] = dump(metadata)
    with pytest.raises(subject.EvaluationBundleError, match="endpoint"):
        subject.build_config(files)
    files = fixture(subject)
    acceptance = json.loads(files["training-acceptance.json"])
    acceptance["result"]["sha256"] = "f" * 64
    files["training-acceptance.json"] = dump(acceptance)
    with pytest.raises(subject.EvaluationBundleError, match="acceptance"):
        subject.build_config(files)
    files = fixture(subject)
    proposal_review = json.loads(files["proposal-review.json"])
    proposal_review["proposal"]["sha256"] = "f" * 64
    files["proposal-review.json"] = dump(proposal_review)
    with pytest.raises(subject.EvaluationBundleError, match="proposal review"):
        subject.build_config(files)


def test_snapshot_sources_blocks_future_absence_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "evaluation_builder_snapshot")
    monkeypatch.setattr(
        subject,
        "file_sources",
        lambda: {"training-acceptance.json": tmp_path / "not-yet-accepted.json"},
    )
    with pytest.raises(subject.EvaluationBundleError, match="actual accepted training"):
        subject.snapshot_sources()
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        subject.read_bound(link)


def test_future_training_sources_use_collector_publication_layout() -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "evaluation_builder_paths")
    sources = subject.file_sources()
    training = HERE.parent / "training-v1/collection-v1"
    assert sources["training-result.json"] == training / "metadata/run-v1/result.json"
    assert (
        sources["training-physical-closure.json"] == training / "physical-closure.json"
    )
    assert sources["direct-map-metadata.json"] == training / (
        "metadata/run-v1/direct_primary_monotone/"
        "adapter-endpoint-direct_primary_monotone-03456.json"
    )
    assert sources["accepted-target-model-manifest.json"] == training / (
        "metadata/run-v1/direct_primary_monotone/model-before.json"
    )
