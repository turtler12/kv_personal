#!/usr/bin/env python3
"""CPU-only analytical drift audit for the frozen V6 and V7 mapper states.

This diagnostic reads only mapper checkpoints and their training metadata. It
does not load models, captures, evaluation rows, or final data, and it makes no
answer-quality claim.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


CAMPAIGNS = {
    "v6": {"directory": "campaign-v6", "source": "src-v5"},
    "v7": {"directory": "campaign-v7", "source": "src-v6"},
}
STEPS = (0, 384, 512)
PARAMETERS = ("weight", "bias", "down", "up")
STATIC_STATE = ("selected", "x_mean", "x_scale", "y_mean", "y_scale")
FOLDED_FIELDS = (
    "linear_weight",
    "linear_bias",
    "down_weight",
    "down_bias",
    "up_weight",
)
EXPECTED_STATE: set[str] = set(PARAMETERS) | set(STATIC_STATE)
FOLD_SOURCE = Path(
    "research/router/research/real_kv_transfer/cross_family_optimized.py"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def require_cpu_only() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be explicitly empty")
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized in a CPU-only diagnostic")


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("quantiles require at least one value")
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = fraction * (len(ordered) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "min": ordered[0],
        "p25": percentile(0.25),
        "median": percentile(0.5),
        "p75": percentile(0.75),
        "max": ordered[-1],
    }


@dataclass
class TensorMoments:
    numel: int = 0
    sum_squares: float = 0.0
    max_abs: float = 0.0

    def add(self, tensor: torch.Tensor) -> None:
        value = tensor.detach().to(dtype=torch.float64, device="cpu")
        self.numel += value.numel()
        self.sum_squares += float(torch.sum(value * value))
        if value.numel():
            self.max_abs = max(self.max_abs, float(torch.max(torch.abs(value))))

    def result(self) -> dict[str, float | int]:
        l2 = math.sqrt(self.sum_squares)
        return {
            "numel": self.numel,
            "l2": l2,
            "rms": math.sqrt(self.sum_squares / self.numel),
            "max_abs": self.max_abs,
        }


def validate_state(state: dict[str, torch.Tensor], checkpoint: Path) -> None:
    if set(state) != EXPECTED_STATE:
        raise ValueError(
            f"unexpected state keys in {checkpoint}: "
            f"missing={sorted(EXPECTED_STATE - set(state))}, "
            f"extra={sorted(set(state) - EXPECTED_STATE)}"
        )
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise TypeError(f"{checkpoint}:{name} is not a CPU tensor")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{checkpoint}:{name} contains a nonfinite value")
    layers = int(state["weight"].shape[0])
    if layers <= 0 or any(int(state[name].shape[0]) != layers for name in EXPECTED_STATE):
        raise ValueError(f"inconsistent target-layer dimensions in {checkpoint}")
    if state["selected"].dtype != torch.long:
        raise TypeError(f"{checkpoint}:selected must be torch.long")
    if bool((state["x_scale"] <= 0).any()) or bool((state["y_scale"] <= 0).any()):
        raise ValueError(f"{checkpoint} contains a nonpositive normalization scale")


def load_checkpoint(
    path: Path,
    *,
    expected_hash: str,
    expected_step: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise ValueError(f"checkpoint SHA-256 mismatch: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise TypeError(f"invalid checkpoint payload: {path}")
    if payload.get("step") != expected_step:
        raise ValueError(f"checkpoint step mismatch: {path}")
    for field in ("source", "target", "rank"):
        if payload.get(field) != config.get(field):
            raise ValueError(f"checkpoint {field} differs from config: {path}")
    if payload.get("alignment") != "overlap":
        raise ValueError(f"checkpoint alignment differs from overlap: {path}")
    if payload.get("config") != config:
        raise ValueError(f"embedded checkpoint config differs from config.json: {path}")
    state = payload["state_dict"]
    validate_state(state, path)
    require_cpu_only()
    return payload


def folded_layer(
    state: dict[str, torch.Tensor], layer: int
) -> dict[str, torch.Tensor]:
    """Apply FoldedCacheTranslator's exact FP32 operation order to one layer."""
    x_scale = state["x_scale"][layer : layer + 1].float()
    inverse_scale = x_scale.reciprocal()
    normalized_mean = state["x_mean"][layer : layer + 1].float() * inverse_scale
    output_scale = state["y_scale"][layer : layer + 1].float()
    weight = state["weight"][layer : layer + 1].float()
    bias = state["bias"][layer : layer + 1].float()
    down = state["down"][layer : layer + 1].float()
    up = state["up"][layer : layer + 1].float()

    linear_weight = weight * inverse_scale.transpose(1, 2)
    linear_bias = bias - torch.bmm(normalized_mean, weight)
    linear_weight = linear_weight * output_scale
    linear_bias = linear_bias * output_scale + state["y_mean"][layer : layer + 1].float()
    down_weight = down * inverse_scale.transpose(1, 2)
    down_bias = -torch.bmm(normalized_mean, down)
    up_weight = up * output_scale
    return {
        "linear_weight": linear_weight,
        "linear_bias": linear_bias,
        "down_weight": down_weight,
        "down_bias": down_bias,
        "up_weight": up_weight,
    }


def folding_quantization(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    reference = {name: TensorMoments() for name in FOLDED_FIELDS}
    errors = {name: TensorMoments() for name in FOLDED_FIELDS}
    layers = int(state["weight"].shape[0])
    for layer in range(layers):
        folded = folded_layer(state, layer)
        for name, tensor in folded.items():
            reference[name].add(tensor)
            quantized = tensor.to(torch.bfloat16).to(torch.float32)
            errors[name].add(quantized - tensor)
        del folded
    result: dict[str, Any] = {}
    for name in FOLDED_FIELDS:
        baseline = reference[name].result()
        error = errors[name].result()
        if baseline["numel"] != error["numel"]:
            raise AssertionError("folded reference/error numel mismatch")
        result[name] = {
            "numel": baseline["numel"],
            "fp32_l2": baseline["l2"],
            "quantization_error_l2": error["l2"],
            "quantization_error_rms": error["rms"],
            "quantization_error_max_abs": error["max_abs"],
            "quantization_error_relative_l2": (
                error["l2"] / baseline["l2"] if baseline["l2"] else 0.0
            ),
        }
    return result


def parameter_summary(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in PARAMETERS:
        moments = TensorMoments()
        for layer in range(int(state[name].shape[0])):
            moments.add(state[name][layer])
        result[name] = moments.result()
    return result


def compare_parameters(
    baseline: dict[str, torch.Tensor], current: dict[str, torch.Tensor]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in PARAMETERS:
        if baseline[name].shape != current[name].shape:
            raise ValueError(f"parameter shape changed: {name}")
        base = TensorMoments()
        candidate = TensorMoments()
        delta = TensorMoments()
        layer_l2: list[float] = []
        for layer in range(int(baseline[name].shape[0])):
            base_layer = baseline[name][layer]
            current_layer = current[name][layer]
            difference = current_layer.to(torch.float64) - base_layer.to(torch.float64)
            base.add(base_layer)
            candidate.add(current_layer)
            delta.add(difference)
            layer_l2.append(float(torch.linalg.vector_norm(difference)))
            del difference
        base_result = base.result()
        current_result = candidate.result()
        delta_result = delta.result()
        if base_result["l2"]:
            relative_l2: float | None = delta_result["l2"] / base_result["l2"]
        elif delta_result["l2"] == 0:
            relative_l2 = 0.0
        else:
            relative_l2 = None
        result[name] = {
            "numel": base_result["numel"],
            "baseline_l2": base_result["l2"],
            "baseline_rms": base_result["rms"],
            "baseline_max_abs": base_result["max_abs"],
            "current_l2": current_result["l2"],
            "current_rms": current_result["rms"],
            "current_max_abs": current_result["max_abs"],
            "delta_l2": delta_result["l2"],
            "delta_over_baseline_l2": relative_l2,
            "baseline_l2_is_zero": base_result["l2"] == 0,
            "delta_rms": delta_result["rms"],
            "delta_max_abs": delta_result["max_abs"],
            "per_layer_delta_l2_quantiles": quantiles(layer_l2),
        }
    return result


def require_static_equal(
    baseline: dict[str, torch.Tensor], current: dict[str, torch.Tensor], label: str
) -> None:
    for name in STATIC_STATE:
        if not torch.equal(baseline[name], current[name]):
            raise ValueError(f"{label}: static tensor changed: {name}")


def require_state_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor], label: str
) -> None:
    if set(left) != set(right):
        raise ValueError(f"{label}: state keys differ")
    for name in sorted(left):
        if not torch.equal(left[name], right[name]):
            raise ValueError(f"{label}: state differs at {name}")


def campaign_metadata(root: Path, name: str) -> dict[str, Any]:
    specification = CAMPAIGNS[name]
    campaign = root / specification["directory"]
    config_path = campaign / "config.json"
    done_path = campaign / "train" / "DONE.json"
    config = read_json(config_path)
    done = read_json(done_path)
    source_path = root / specification["source"] / FOLD_SOURCE
    source_hash = sha256(source_path)
    recorded_source_hash = config.get("source_code_sha256", {}).get(FOLD_SOURCE.name)
    if source_hash != recorded_source_hash:
        raise ValueError(f"{name}: folded mapper source hash mismatch")
    if not isinstance(done.get("checkpoint_sha256"), dict):
        raise TypeError(f"{name}: missing checkpoint hash manifest")
    return {
        "campaign": campaign,
        "config": config,
        "config_path": config_path,
        "config_sha256": sha256(config_path),
        "config_canonical_sha256": canonical_sha256(config),
        "done_path": done_path,
        "done_sha256": sha256(done_path),
        "done": done,
        "fold_source_path": source_path,
        "fold_source_sha256": source_hash,
    }


def analyze_campaign(root: Path, name: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    metadata = campaign_metadata(root, name)
    config = metadata["config"]
    done = metadata["done"]
    campaign = metadata["campaign"]
    checkpoints_directory = campaign / "train" / "checkpoints"
    checkpoint_manifest = done["checkpoint_sha256"]

    step0_name = "step-00000.pt"
    baseline_payload = load_checkpoint(
        checkpoints_directory / step0_name,
        expected_hash=checkpoint_manifest[step0_name],
        expected_step=0,
        config=config,
    )
    baseline = baseline_payload["state_dict"]
    checkpoints: dict[str, Any] = {
        "0": {
            "sha256": checkpoint_manifest[step0_name],
            "parameters": parameter_summary(baseline),
            "folded_bf16_quantization": folding_quantization(baseline),
        }
    }
    comparisons: dict[str, Any] = {}
    for step in STEPS[1:]:
        filename = f"step-{step:05}.pt"
        payload = load_checkpoint(
            checkpoints_directory / filename,
            expected_hash=checkpoint_manifest[filename],
            expected_step=step,
            config=config,
        )
        current = payload["state_dict"]
        require_static_equal(baseline, current, f"{name} step0/step{step}")
        checkpoints[str(step)] = {
            "sha256": checkpoint_manifest[filename],
            "parameters": parameter_summary(current),
            "folded_bf16_quantization": folding_quantization(current),
        }
        comparisons[f"0_to_{step}"] = compare_parameters(baseline, current)
        del payload, current
        gc.collect()
        require_cpu_only()

    result = {
        "provenance": {
            "campaign": str(campaign),
            "config": str(metadata["config_path"]),
            "config_sha256": metadata["config_sha256"],
            "config_canonical_sha256": metadata["config_canonical_sha256"],
            "train_done": str(metadata["done_path"]),
            "train_done_sha256": metadata["done_sha256"],
            "source": config["source"],
            "target": config["target"],
            "rank": config["rank"],
            "alignment": "overlap",
            "learning_rate": config["lr"],
            "fold_source": str(metadata["fold_source_path"]),
            "fold_source_sha256": metadata["fold_source_sha256"],
        },
        "static_state_bit_identical_across_steps": True,
        "checkpoints": checkpoints,
        "drift_from_step0": comparisons,
    }
    return result, baseline


def run(root: Path) -> dict[str, Any]:
    require_cpu_only()
    root = root.resolve()
    script_path = Path(__file__).resolve()
    campaigns: dict[str, Any] = {}
    step0_states: dict[str, dict[str, torch.Tensor]] = {}
    for name in CAMPAIGNS:
        campaigns[name], step0_states[name] = analyze_campaign(root, name)
    require_state_equal(step0_states["v6"], step0_states["v7"], "V6/V7 step0")
    require_cpu_only()
    return {
        "schema_version": "scale72-mapper-drift-diagnostic/v1",
        "scope": {
            "analytical_parameters_only": True,
            "quality_claims": False,
            "models_loaded": False,
            "captures_accessed": False,
            "evaluation_or_final_data_accessed": False,
            "checkpoint_payloads_remain_in_place": True,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cuda_initialized": torch.cuda.is_initialized(),
        },
        "method": {
            "steps": list(STEPS),
            "parameter_fields": list(PARAMETERS),
            "static_fields": list(STATIC_STATE),
            "folded_fields": list(FOLDED_FIELDS),
            "folding": "exact FoldedCacheTranslator FP32 operation order, one layer at a time",
            "quantization": "FP32 folded tensor -> BF16 -> FP32, one layer at a time",
            "script": str(script_path),
            "script_sha256": sha256(script_path),
        },
        "v6_v7_step0_state_bit_identical": True,
        "campaigns": campaigns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.root)
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        with args.output.open("x") as handle:
            handle.write(rendered)


if __name__ == "__main__":
    main()
