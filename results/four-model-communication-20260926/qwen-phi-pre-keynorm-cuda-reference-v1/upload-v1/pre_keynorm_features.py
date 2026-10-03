"""Target-blind native pre-key-normalization features for Qwen-to-Phi probes."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence


SOURCE_LAYERS = 36
TARGET_LAYERS = 32
KV_HEADS = 8
HEAD_DIM = 128
KEY_WIDTH = KV_HEADS * HEAD_DIM
SOURCE_WIDTH = 2 * KEY_WIDTH
NRMSE_LIMIT = 0.002
MAXIMUM_ERROR_OVER_REFERENCE_RMS_LIMIT = 0.01
REFERENCE_RMS_FLOOR = 1e-8
ARM_ORDER = ("A", "C", "T", "R")
BLOCK_ORDER = ("primary", "anchor")


class PreKeyNormFeatureError(RuntimeError):
    """The frozen native feature or alignment contract changed."""


def _tensor_hash(value: Any, torch: Any) -> str:
    tensor = value.detach().cpu().contiguous()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    digest = hashlib.sha256(header + b"\0")
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _validate_geometry(geometry: Mapping[str, Any], tokens: int) -> None:
    if set(geometry) != {
        "schema_version", "token_count", "character_count", "region_count", "regions"
    }:
        raise PreKeyNormFeatureError("source geometry keys changed")
    regions = geometry["regions"]
    if (
        geometry["schema_version"] != "mesh-render-geometry/v1"
        or geometry["token_count"] != tokens
        or type(geometry["character_count"]) is not int
        or geometry["character_count"] <= 0
        or geometry["region_count"] != 1
        or not isinstance(regions, list)
        or len(regions) != 1
    ):
        raise PreKeyNormFeatureError("source must contain one semantic document region")
    region = regions[0]
    if (
        not isinstance(region, Mapping)
        or set(region)
        != {"name", "kind", "char_start", "char_end", "added_points", "token_pieces"}
        or region["name"] != "document"
        or region["kind"] != "semantic"
        or region["char_start"] != 0
        or region["char_end"] != geometry["character_count"]
        or region["added_points"] != []
        or not isinstance(region["token_pieces"], list)
        or len(region["token_pieces"]) != tokens
    ):
        raise PreKeyNormFeatureError("source must contain one semantic document region")
    previous_start = -1
    previous_end = -1
    for index, piece in enumerate(region["token_pieces"]):
        if (
            not isinstance(piece, Mapping)
            or set(piece) != {"token", "start", "end"}
            or piece["token"] != index
            or type(piece["start"]) is not int
            or type(piece["end"]) is not int
            or piece["start"] < 0
            or piece["start"] < previous_start
            or piece["end"] < previous_end
            or piece["end"] <= piece["start"]
            or piece["end"] > geometry["character_count"]
        ):
            raise PreKeyNormFeatureError("source document token geometry changed")
        previous_start, previous_end = piece["start"], piece["end"]


def _parity(
    observed: Any,
    reference: Any,
    name: str,
    torch: Any,
    *,
    enforce: bool = True,
) -> dict[str, Any]:
    if observed.shape != reference.shape or observed.ndim < 2 or observed.shape[0] != 36:
        raise PreKeyNormFeatureError(f"{name} parity geometry changed")
    rows: list[dict[str, Any]] = []
    for layer in range(SOURCE_LAYERS):
        actual = observed[layer].float()
        expected = reference[layer].float()
        difference = actual - expected
        reference_rms = max(
            float(expected.square().mean().sqrt().item()), REFERENCE_RMS_FLOOR
        )
        nrmse = float(difference.square().mean().sqrt().item()) / reference_rms
        maximum = float(difference.abs().max().item()) / reference_rms
        if not math.isfinite(nrmse) or not math.isfinite(maximum):
            raise PreKeyNormFeatureError(f"{name} parity is nonfinite")
        rows.append(
            {
                "layer": layer,
                "normalized_rms_error": nrmse,
                "maximum_absolute_error_over_reference_rms": maximum,
                "passed": nrmse <= NRMSE_LIMIT
                and maximum <= MAXIMUM_ERROR_OVER_REFERENCE_RMS_LIMIT,
            }
        )
    passed = all(row["passed"] for row in rows)
    if enforce and not passed:
        raise PreKeyNormFeatureError(f"{name} exceeds frozen parity tolerances")
    return {
        "layers": rows,
        "maximum_normalized_rms_error": max(row["normalized_rms_error"] for row in rows),
        "maximum_absolute_error_over_reference_rms": max(
            row["maximum_absolute_error_over_reference_rms"] for row in rows
        ),
        "normalized_rms_error_limit": NRMSE_LIMIT,
        "maximum_absolute_error_over_reference_rms_limit": (
            MAXIMUM_ERROR_OVER_REFERENCE_RMS_LIMIT
        ),
        "reference_rms_floor": REFERENCE_RMS_FLOOR,
        "passed": passed,
        "admission_gate": enforce,
    }


def _native_keynorm_reference(
    pre_key: Any,
    gamma: Any,
    epsilon: float,
    device: str,
    torch: Any,
) -> Any:
    """Replay Qwen key normalization on the requested execution device."""

    with torch.no_grad():
        pre_device = pre_key.to(device=device)
        gamma_device = gamma.to(device=device)
        inverse = torch.rsqrt(pre_device.float().square().mean(dim=-1) + epsilon)
        reference = (pre_device.float() * inverse[..., None]).to(torch.float16)
        reference = reference * gamma_device[:, None, None, :]
        result = reference.detach().cpu().contiguous()
        del reference, inverse, gamma_device, pre_device
    return result


def _summaries(d: Any, torch: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    probabilities = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64)
    for layer in range(SOURCE_LAYERS):
        for head in range(KV_HEADS):
            values = d[layer, :, head].to(dtype=torch.float64)
            quantiles = torch.quantile(values, probabilities)
            result.append(
                {
                    "layer": layer,
                    "head": head,
                    "tokens": int(values.numel()),
                    "minimum": float(values.min().item()),
                    "maximum": float(values.max().item()),
                    "mean": float(values.mean().item()),
                    "quantiles": {
                        "q05": float(quantiles[0].item()),
                        "q25": float(quantiles[1].item()),
                        "q50": float(quantiles[2].item()),
                        "q75": float(quantiles[3].item()),
                        "q95": float(quantiles[4].item()),
                    },
                    "reference_floor_count": int((values <= REFERENCE_RMS_FLOOR).sum().item()),
                }
            )
    return result


def extract_features(
    saved: Any,
    fresh: Any,
    captured: Any,
    selected_layers: Sequence[int],
    overlap_plan: Any,
    source_geometry: Mapping[str, Any],
    target_positions: Sequence[int],
    *,
    native_device: str,
    torch: Any,
) -> dict[str, Any]:
    """Build A/C/T/R primary+anchor features without target-dependent choices."""

    if (
        not isinstance(saved, torch.Tensor)
        or not isinstance(fresh, torch.Tensor)
        or saved.shape != fresh.shape
        or saved.ndim != 3
        or tuple(saved.shape[:1]) != (SOURCE_LAYERS,)
        or int(saved.shape[2]) != SOURCE_WIDTH
        or saved.dtype != torch.float32
        or fresh.dtype != torch.float32
        or not bool(torch.isfinite(saved).all())
        or not bool(torch.isfinite(fresh).all())
    ):
        raise PreKeyNormFeatureError("saved and fresh must be finite FP32 [36,S,2048]")
    tokens = int(saved.shape[1])
    _validate_geometry(source_geometry, tokens)
    try:
        pre_key = captured.pre_key
        post_key = captured.post_key
        gamma = captured.gamma
        epsilon = float(captured.epsilon)
    except (AttributeError, TypeError, ValueError) as error:
        raise PreKeyNormFeatureError("native key-normalization capture changed") from error
    if (
        not isinstance(pre_key, torch.Tensor)
        or not isinstance(post_key, torch.Tensor)
        or not isinstance(gamma, torch.Tensor)
        or tuple(pre_key.shape) != (SOURCE_LAYERS, tokens, KV_HEADS, HEAD_DIM)
        or post_key.shape != pre_key.shape
        or tuple(gamma.shape) != (SOURCE_LAYERS, HEAD_DIM)
        or pre_key.dtype != torch.float16
        or post_key.dtype != torch.float16
        or gamma.dtype != torch.float16
        or not bool(torch.isfinite(pre_key).all())
        or not bool(torch.isfinite(post_key).all())
        or not bool(torch.isfinite(gamma).all())
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise PreKeyNormFeatureError("native key-normalization FP16 boundary changed")
    if not isinstance(native_device, str) or not native_device.startswith("cuda:"):
        raise PreKeyNormFeatureError("native key-normalization reference must use CUDA")
    layers = tuple(selected_layers)
    if len(layers) != TARGET_LAYERS or any(
        type(layer) is not int or not 0 <= layer < SOURCE_LAYERS for layer in layers
    ):
        raise PreKeyNormFeatureError("selected layer map changed")
    positions = tuple(target_positions)
    target_tokens = getattr(overlap_plan, "target_tokens", None)
    if (
        getattr(overlap_plan, "source_tokens", None) != tokens
        or type(target_tokens) is not int
        or len(positions) != 8
        or len(set(positions)) != 8
        or any(type(position) is not int or not 0 <= position < target_tokens for position in positions)
    ):
        raise PreKeyNormFeatureError("alignment or target-position geometry changed")
    dense = overlap_plan.to_dense().to(saved.device, dtype=torch.float32)
    if (
        tuple(dense.shape) != (target_tokens, tokens)
        or not bool(torch.isfinite(dense).all())
        or bool((dense < 0).any())
        or not bool(
            torch.allclose(
                dense.sum(dim=1),
                torch.ones(target_tokens, device=dense.device),
                rtol=1e-6,
                atol=1e-7,
            )
        )
    ):
        raise PreKeyNormFeatureError("overlap matrix must be finite, nonnegative, and row stochastic")

    with torch.no_grad():
        d = torch.sqrt(pre_key.float().square().mean(dim=-1) + epsilon)
        inverse = torch.rsqrt(pre_key.float().square().mean(dim=-1) + epsilon)
        cpu_expected_post = (pre_key.float() * inverse[..., None]).to(torch.float16)
        cpu_expected_post = cpu_expected_post * gamma[:, None, None, :]
        saved32, fresh32 = saved.float(), fresh.float()
        historical = saved32
        native_normalized = torch.cat(
            (post_key.float().reshape(SOURCE_LAYERS, tokens, KEY_WIDTH), saved32[..., KEY_WIDTH:]),
            dim=-1,
        )
        treatment_key = pre_key.float() * gamma.float()[:, None, None, :]
        treatment = torch.cat(
            (treatment_key.reshape(SOURCE_LAYERS, tokens, KEY_WIDTH), saved32[..., KEY_WIDTH:]),
            dim=-1,
        )
        rotated_d = d.roll(1, dims=1)
        rotated_key = (treatment_key / d[..., None]) * rotated_d[..., None]
        rotated = torch.cat(
            (rotated_key.reshape(SOURCE_LAYERS, tokens, KEY_WIDTH), saved32[..., KEY_WIDTH:]),
            dim=-1,
        )
        arms = (historical, native_normalized, treatment, rotated)
        rows = dense[list(positions)]
        aligned: list[Any] = []
        for content in arms:
            primary = torch.einsum("ps,lsd->lpd", rows, content[list(layers)])
            anchor = torch.einsum(
                "ps,lsd->lpd", rows, content[0].expand(TARGET_LAYERS, -1, -1)
            )
            aligned.append(torch.stack((primary, anchor)))
        aligned_features = torch.stack(aligned).cpu().contiguous()
        d_cpu = d.cpu().contiguous()
    cuda_expected_post = _native_keynorm_reference(
        pre_key, gamma, epsilon, native_device, torch
    )

    if tuple(aligned_features.shape) != (4, 2, 32, 8, 2048):
        raise PreKeyNormFeatureError("aligned feature geometry changed")
    if not bool(torch.isfinite(aligned_features).all()) or not bool(torch.isfinite(d_cpu).all()):
        raise PreKeyNormFeatureError("aligned feature evidence is nonfinite")
    baseline_v = aligned_features[0, ..., KEY_WIDTH:]
    if any(
        not torch.equal(aligned_features[index, ..., KEY_WIDTH:], baseline_v)
        for index in range(1, 4)
    ):
        raise PreKeyNormFeatureError("source V changed across feature arms")
    if not torch.equal(torch.sort(d_cpu, dim=1).values, torch.sort(rotated_d.cpu(), dim=1).values):
        raise PreKeyNormFeatureError("rotated norm did not preserve the token multiset")

    parity = {
        "fresh_historical_key": _parity(fresh32[..., :KEY_WIDTH], saved32[..., :KEY_WIDTH], "fresh K", torch),
        "fresh_historical_value": _parity(fresh32[..., KEY_WIDTH:], saved32[..., KEY_WIDTH:], "fresh V", torch),
        "native_keynorm_cuda_formula": {
            **_parity(post_key, cuda_expected_post, "native CUDA keynorm", torch),
            "reference_device": native_device,
        },
        "native_keynorm_cpu_formula_descriptive": {
            **_parity(
                post_key,
                cpu_expected_post,
                "descriptive CPU keynorm",
                torch,
                enforce=False,
            ),
            "reference_device": "cpu",
            "descriptive_only": True,
        },
        "restoration_identity_checked": False,
    }
    pre_hashes = {name: _tensor_hash(value, torch) for name, value in zip(ARM_ORDER, arms, strict=True)}
    post_hashes = {
        name: _tensor_hash(aligned_features[index], torch)
        for index, name in enumerate(ARM_ORDER)
    }
    gamma_hash = _tensor_hash(gamma, torch)
    gamma_epsilon_hash = hashlib.sha256(
        json.dumps(
            {"gamma_sha256": gamma_hash, "epsilon": epsilon},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    evidence = {
        "schema": "qwen-phi-pre-keynorm-cuda-reference-feature-evidence/v1",
        "arm_order": list(ARM_ORDER),
        "block_order": list(BLOCK_ORDER),
        "pre_overlap_sha256": pre_hashes,
        "post_overlap_sha256": post_hashes,
        "historical_value_sha256": _tensor_hash(saved32[..., KEY_WIDTH:], torch),
        "aligned_value_sha256": _tensor_hash(baseline_v, torch),
        "values_bit_identical_across_arms": True,
        "rotated_d_multiset_preserved": True,
        "d_summaries": _summaries(d_cpu, torch),
        "d_reference_floor_count": int((d_cpu <= REFERENCE_RMS_FLOOR).sum().item()),
        "gamma_sha256": gamma_hash,
        "epsilon": epsilon,
        "gamma_epsilon_sha256": gamma_epsilon_hash,
    }
    return {
        "aligned_features": aligned_features,
        "d": d_cpu,
        "parity": parity,
        "evidence": evidence,
    }


__all__ = [
    "ARM_ORDER",
    "BLOCK_ORDER",
    "PreKeyNormFeatureError",
    "extract_features",
]
