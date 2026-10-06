from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import pytest
import torch


HERE = Path(__file__).parent


def load_subject():
    path = HERE / "eval_phase.py"
    spec = importlib.util.spec_from_file_location("coverage_extension_eval_phase", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(subject, path: Path, value: dict) -> dict:
    path.write_text(json.dumps(value, sort_keys=True))
    return subject.binding(path)


def flags(subject) -> dict:
    return dict(subject.FLAGS)


def test_fixed_contract_is_qwen_dev_only() -> None:
    subject = load_subject()
    assert subject.CONFIG_SCHEMA == "qwen-granite-coverage-extension-evaluation-config/v1"
    assert subject.RESULT_SCHEMA == "qwen-granite-coverage-extension-evaluation-result/v1"
    assert subject.LABELS == ("current_endpoint", "extended_endpoint")
    assert subject.DIMENSIONS == {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 40,
        "target_width": 2048,
        "rank": 256,
        "residual_rank": 64,
    }
    assert {"training_acceptance", "training_result", "training_physical_closure"} <= subject.TOP_KEYS
    assert "source_manifest" in subject.TOP_KEYS
    assert {"comparator", "postprocessor"} <= subject.TOP_KEYS
    assert "training_source_manifest" not in subject.TOP_KEYS


def test_extended_checkpoint_metadata_requires_fresh_512_update_lineage(tmp_path: Path) -> None:
    subject = load_subject()
    checkpoint = {"path": "/remote/endpoint.pt", "bytes": 1, "sha256": "a" * 64}
    value = {
        "schema": "qwen-granite-coverage-extension-training-checkpoint/v1",
        "label": "endpoint-00576",
        "step": 576,
        "dimensions": subject.DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": subject.SEED,
        "objective": "pure_kl",
        "checkpoint": checkpoint,
        "adapter_manifest": {"manifest_sha256": "b" * 64},
        "prior_updates": 64,
        "added_updates": 512,
        "cumulative_updates": 576,
        "optimizer_steps": 512,
        "fresh_optimizer": True,
        "optimizer_state_resumed": False,
        **flags(subject),
    }
    config = {
        "extended_endpoint_checkpoint": checkpoint,
        "extended_endpoint_metadata": write_json(subject, tmp_path / "endpoint.json", value),
    }
    assert subject.validate_checkpoint_metadata(
        config,
        "extended_endpoint_checkpoint",
        "extended_endpoint_metadata",
        value["schema"],
        "endpoint-00576",
        576,
    )["cumulative_updates"] == 576
    value["optimizer_state_resumed"] = True
    config["extended_endpoint_metadata"] = write_json(subject, tmp_path / "bad.json", value)
    with pytest.raises(subject.EvaluationPhaseError, match="optimizer lineage"):
        subject.validate_checkpoint_metadata(
            config,
            "extended_endpoint_checkpoint",
            "extended_endpoint_metadata",
            value["schema"],
            "endpoint-00576",
            576,
        )


def test_load_source_accepts_only_bound_fp32_qwen_capture(tmp_path: Path) -> None:
    subject = load_subject()
    source = torch.zeros((36, 3, 2048), dtype=torch.float32)
    payload = {
        "schema": "qwen-granite-coverage-extension-source-capture/v1",
        "case_id": "dev-1",
        "article_sha256": "c" * 64,
        "source_geometry": {"tokens": 3},
        "prefix_ids": [1, 2, 3],
        "source": source,
    }
    path = tmp_path / "source.pt"
    torch.save(payload, path)
    record = {
        "case_id": "dev-1",
        "article_sha256": "c" * 64,
        "source_geometry": {"tokens": 3},
        "prefix_ids_sha256": subject.canonical([1, 2, 3]),
        "shape": [36, 3, 2048],
        "dtype": "torch.float32",
        "file": subject.binding(path),
        "stat_identity": subject.stat_identity(path),
    }
    assert subject.load_source(record, torch)["case_id"] == "dev-1"
    record["shape"] = [36, 4, 2048]
    with pytest.raises(subject.EvaluationPhaseError, match="source payload"):
        subject.load_source(record, torch)


def raw_row(subject, *, parity_passed: bool = True, mapped_kl: float = 0.2) -> dict:
    arms = {}
    for name in (
        "native_cached",
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        arms[name] = {
            "metrics": {"kl_native_to_arm": mapped_kl if name == "mapped_correct_source" else 0.3,
                        "nll_delta": 0.01},
            "proof": {"suffix_only": True},
        }
    arms["native_cached"]["parity"] = {
        "passed": parity_passed,
        "kl": 0.0,
        "nll_delta": 0.0,
        "argmax_matches": 64,
    }
    return {"case_id": "dev-1", "article_sha256": "d" * 64, "arms": arms}


def test_normalized_row_preserves_five_arms_and_rejects_invalid_metrics() -> None:
    subject = load_subject()
    row = subject.normalized_row(raw_row(subject), "approximately-256")
    assert set(row["arms"]) == {
        "native_cached",
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    }
    with pytest.raises(subject.EvaluationPhaseError, match="native parity"):
        subject.normalized_row(raw_row(subject, parity_passed=False), "approximately-256")
    with pytest.raises(subject.EvaluationPhaseError, match="evaluation metric"):
        subject.normalized_row(raw_row(subject, mapped_kl=-1e-4), "approximately-256")


def test_cpu_to_cuda_manifest_comparison_ignores_only_device() -> None:
    subject = load_subject()
    def manifest(device: str, digest: str = "e" * 64) -> dict:
        row = {"name": "encoder", "shape": [2, 2], "count": 4,
               "dtype": "torch.float32", "device": device,
               "native_sha256": digest, "finite": True}
        core = {"tensor_count": 1, "finite": True, "tensors": [row]}
        return {**core, "manifest_sha256": subject.canonical(core)}
    assert subject.same_manifest_after_cpu_to_cuda(manifest("cpu"), manifest("cuda"))
    assert not subject.same_manifest_after_cpu_to_cuda(manifest("cpu"), manifest("cuda", "f" * 64))
