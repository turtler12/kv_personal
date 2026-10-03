from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parent


def load_module(filename: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


consumer = load_module("evaluate_outcome.py", "rms_outcome_consumer")
stats = load_module("rms_statistics.py", "rms_outcome_test_stats")
FLAGS = consumer.FLAGS


def score(documents: int, value: float) -> dict[str, Any]:
    return {
        "documents": documents,
        "samples_per_document": 8,
        "sse": 1.0,
        "total": 2.0,
        "pooled_r2": 0.5,
        "document_r2": [value] * documents,
        "article_macro_r2": value,
    }


def ridge(fit_samples: int, documents: int, value: float, blocks: int) -> dict[str, Any]:
    return {
        "fit_samples": fit_samples,
        "eval_samples": documents * 8,
        "target_width": 3072,
        "target_fit_mean_finite": True,
        "kernel": {
            "samples": fit_samples,
            "ridge_fraction": 0.01,
            "eigenvalues": [1.0] * fit_samples,
        },
        "fit": {"k": score(fit_samples // 8, value), "v": score(fit_samples // 8, value)},
        "eval": {"k": score(documents, value), "v": score(documents, value)},
        "features": {
            "blocks": blocks,
            "block_widths": [2048] * blocks,
            "combined_width": 2048 * blocks,
            "projected_width": None,
            "scale_floor": 1e-6,
            "fit_only_normalization": True,
            "minimum_scales": [1.0] * blocks,
            "maximum_scales": [1.0] * blocks,
        },
    }


def layer(fit_samples: int, documents: int, gain: float) -> dict[str, Any]:
    zero = {
        "document_r2": [0.0] * documents,
        "article_macro_r2": 0.0,
        "pooled_r2": 0.0,
        "sse": 1.0,
        "total": 1.0,
    }
    return {
        "baseline": ridge(fit_samples, documents, 0.1, 2),
        "treatment": ridge(fit_samples, documents, 0.1 + gain, 2),
        "rotated_rms": ridge(fit_samples, documents, 0.0, 2),
        "fit_mean_rms": ridge(fit_samples, documents, 0.0, 2),
        "anchor": ridge(fit_samples, documents, 0.0, 1),
        "fit_target_mean": {"k": zero, "v": zero},
    }


def replay_fixture(gain: float = 0.03) -> dict[str, Any]:
    selection = [layer(256, 32, gain) for _ in range(32)]
    outer = [layer(512, 64, gain) for _ in range(32)]
    selection_summary = stats.summarize_split(
        [row["baseline"] for row in selection],
        [row["treatment"] for row in selection],
        [row["rotated_rms"] for row in selection],
        [row["fit_mean_rms"] for row in selection],
        torch,
        split="selection",
    )
    outer_summary = stats.summarize_split(
        [row["baseline"] for row in outer],
        [row["treatment"] for row in outer],
        [row["rotated_rms"] for row in outer],
        [row["fit_mean_rms"] for row in outer],
        torch,
        split="outer",
    )
    return {
        "selection_layers": selection,
        "outer_layers": outer,
        "selection": selection_summary,
        "outer": outer_summary,
        "classification": stats.classify_signal(selection_summary, outer_summary),
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value))


def test_actual_protocol_closes_exact_frozen_inventory() -> None:
    path = ROOT / "protocol-gh200-v1.json"
    value = consumer.protocol(path, consumer.digest(path))
    assert set(value["inputs"]) == set(consumer.INPUT_ALIASES)
    assert value["source_runtime"]["execution_dtype"] == "float16"


def test_raw_scores_and_all_frozen_gates_independently_replay() -> None:
    value = replay_fixture()
    replay = consumer._replay(value, stats, torch)
    assert replay["classification"] == "SOURCE_RMS_METADATA_LINEAR_SIGNAL"
    value["outer_layers"][0]["treatment"]["eval"]["k"]["pooled_r2"] = 0.4
    with pytest.raises(ValueError, match="pooled score arithmetic"):
        consumer._replay(value, stats, torch)


def test_fit_mean_equivalence_allows_symmetric_clipping_but_rejects_error() -> None:
    receipt = {
        "schema": "qwen-source-rms-fit-normalization-equivalence/v1",
        "maximum_fit_standardized_absolute_error": 0.0,
        "maximum_eval_standardized_absolute_error": 0.0,
        "maximum_absolute_error_limit": 1e-4,
        "scale_floor": 1e-6,
        "baseline_scale_floor_clipping_counts": [3, 0],
        "fit_mean_scale_floor_clipping_counts": [3, 0],
        "positive_scaling_cancels_under_fit_normalization": True,
        "no_scale_floor_clipping": False,
        "passed": True,
    }
    value = {"fit_mean_equivalence": {"selection": [receipt] * 32, "outer": [receipt] * 32}}
    consumer._fit_mean_equivalence(value)
    receipt = dict(receipt, maximum_eval_standardized_absolute_error=2e-4)
    value["fit_mean_equivalence"]["outer"] = [receipt] * 32
    with pytest.raises(ValueError, match="equivalence changed"):
        consumer._fit_mean_equivalence(value)


def test_model_manifest_allows_native_fp32_buffers_and_rejects_mutation(tmp_path: Path) -> None:
    rows = [
        {"name": "buffer", "shape": [2], "count": 2, "dtype": "torch.float32", "device": "cuda", "native_sha256": "1" * 64, "finite": True},
        {"name": "weight", "shape": [2, 2], "count": 4, "dtype": "torch.float16", "device": "cuda", "native_sha256": "2" * 64, "finite": True},
    ]
    body = {"tensor_count": 2, "finite": True, "tensors": rows}
    manifest = {**body, "manifest_sha256": consumer._canonical(body)}
    for name in ("model-before.json", "model-after.json"):
        write_json(tmp_path / name, manifest)
    write_json(tmp_path / "source-cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
    result = {
        "model_before": consumer.binding(tmp_path / "model-before.json"),
        "model_after": consumer.binding(tmp_path / "model-after.json"),
        "source_cleanup": consumer.binding(tmp_path / "source-cleanup.json"),
    }
    consumer._model_and_cleanup(result, tmp_path)
    rows[1]["native_sha256"] = "3" * 64
    write_json(tmp_path / "model-after.json", {**body, "manifest_sha256": consumer._canonical(body)})
    result["model_after"] = consumer.binding(tmp_path / "model-after.json")
    with pytest.raises(ValueError, match="frozen source model changed"):
        consumer._model_and_cleanup(result, tmp_path)


def test_admission_requires_schema_protected_owner_and_floors(tmp_path: Path) -> None:
    protocol = consumer.protocol(ROOT / "protocol-gh200-v1.json", consumer.digest(ROOT / "protocol-gh200-v1.json"))
    value = {
        "schema": "qwen-source-rms-admission/v1",
        "owners": [{"gpu_uuid": protocol["cuda"]["gpu_uuid"], "pid": 25085, "memory_mib": 1}],
        "free_bytes": protocol["cuda"]["minimum_free_bytes"],
        "host_available_bytes": protocol["cuda"]["host_rss_ceiling_bytes"],
        **FLAGS,
    }
    write_json(tmp_path / "admission.json", value)
    result = {"admission": consumer.binding(tmp_path / "admission.json")}
    consumer._admission(result, tmp_path, protocol)
    value["owners"].append({"gpu_uuid": protocol["cuda"]["gpu_uuid"], "pid": 9, "memory_mib": 1})
    write_json(tmp_path / "admission.json", value)
    result["admission"] = consumer.binding(tmp_path / "admission.json")
    with pytest.raises(ValueError, match="admission evidence changed"):
        consumer._admission(result, tmp_path, protocol)
