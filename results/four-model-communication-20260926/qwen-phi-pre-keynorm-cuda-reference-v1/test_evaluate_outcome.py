from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parent


def module(filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(filename[:-3], ROOT / filename)
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


consumer = module("evaluate_outcome.py")
stats = module("pre_keynorm_statistics.py")
torch.set_num_threads(2)


def score(n: int, value: float) -> dict[str, Any]:
    return {
        "documents": n,
        "samples_per_document": 8,
        "sse": (1 - value) * n,
        "total": float(n),
        "pooled_r2": value,
        "document_r2": [value] * n,
        "article_macro_r2": value,
    }


def ridge(n: int, documents: int, value: float, blocks: int) -> dict[str, Any]:
    return {
        "fit_samples": n,
        "eval_samples": documents * 8,
        "target_width": 3072,
        "target_fit_mean_finite": True,
        "kernel": {
            "samples": n,
            "ridge_fraction": 0.01,
            "eigenvalues": [1.0] * n,
            "trace": float(n),
            "mean_diagonal": 1.0,
            "ridge_lambda": 0.01,
            "effective_rank": float(n),
            "numerical_rank": n,
            "ridge_effective_degrees_of_freedom": n / 1.01,
            "regularized_condition_number": 1.0,
        },
        "fit": {"k": score(n // 8, value), "v": score(n // 8, value)},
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


def fixture() -> dict[str, Any]:
    result = {}
    for split, n, documents in (("selection", 256, 32), ("outer", 512, 64)):
        row = {
            arm: ridge(n, documents, v, 1 if arm == "anchor" else 2)
            for arm, v in (
                ("A", 0.2),
                ("C", 0.205),
                ("T", 0.25),
                ("R", 0.2),
                ("anchor", 0.1),
            )
        }
        row["fit_target_mean"] = {
            "k": score(documents, 0.0),
            "v": score(documents, 0.0),
        }
        result[split + "_layers"] = [copy.deepcopy(row) for _ in range(32)]
        result[split] = stats.summarize(result[split + "_layers"], torch, split=split)
    result["classification"] = stats.classify_signal(
        result["selection"], result["outer"]
    )
    return result


def test_scores_and_gates_replay():
    result = fixture()
    assert (
        consumer._replay(result, stats, torch)["classification"]
        == "NATIVE_PRE_KEYNORM_INFORMATION_LINEAR_SIGNAL"
    )


@pytest.mark.parametrize(
    "mutation", ["mean", "lambda", "dof", "rank", "arm", "flag", "bootstrap", "score"]
)
def test_tampered_evidence_rejected(mutation):
    result = fixture()
    r = result["outer_layers"][0]["T"]
    if mutation == "mean":
        r["eval"]["k"]["article_macro_r2"] += 0.1
    elif mutation == "lambda":
        r["kernel"]["ridge_lambda"] *= 2
    elif mutation == "dof":
        r["kernel"]["ridge_effective_degrees_of_freedom"] += 1
    elif mutation == "rank":
        r["kernel"]["numerical_rank"] -= 1
    elif mutation == "arm":
        result["outer_layers"][0]["legacy"] = r
    elif mutation == "flag":
        result["classification"]["quality_certified"] = True
    elif mutation == "bootstrap":
        result["outer"]["bootstrap"]["indices_sha256"] = "0" * 64
    elif mutation == "score":
        r["eval"]["k"]["pooled_r2"] += 0.1
    with pytest.raises(ValueError):
        consumer._replay(result, stats, torch)


def test_parity_guard_replayed_without_old_restoration():
    metric = {
        "layers": [
            {
                "layer": i,
                "normalized_rms_error": 0.0,
                "maximum_absolute_error_over_reference_rms": 0.0,
                "passed": True,
            }
            for i in range(36)
        ],
        "maximum_normalized_rms_error": 0.0,
        "maximum_absolute_error_over_reference_rms": 0.0,
        "normalized_rms_error_limit": 0.002,
        "maximum_absolute_error_over_reference_rms_limit": 0.01,
        "reference_rms_floor": 1e-8,
        "passed": True,
        "admission_gate": True,
    }
    value: dict[str, Any] = {
        key: copy.deepcopy(metric)
        for key in (
            "fresh_historical_key",
            "fresh_historical_value",
            "native_keynorm_cuda_formula",
        )
    }
    value["native_keynorm_cuda_formula"]["reference_device"] = "cuda:0"
    value["native_keynorm_cpu_formula_descriptive"] = {
        **copy.deepcopy(metric),
        "reference_device": "cpu",
        "descriptive_only": True,
        "admission_gate": False,
    }
    value["restoration_identity_checked"] = False
    consumer._parity(value)
    value["native_keynorm_cpu_formula_descriptive"]["layers"][0].update(
        maximum_absolute_error_over_reference_rms=0.02,
        passed=False,
    )
    value["native_keynorm_cpu_formula_descriptive"].update(
        maximum_absolute_error_over_reference_rms=0.02,
        passed=False,
    )
    consumer._parity(value)
    value["fresh_historical_key"]["layers"][0]["normalized_rms_error"] = 0.003
    with pytest.raises(ValueError):
        consumer._parity(value)


def test_actual_frozen_protocol():
    path = ROOT / "protocol-gh200-v1.json"
    assert consumer.protocol(path, consumer.digest(path))["feature_freeze"][
        "arm_order"
    ] == ["A", "C", "T", "R"]
