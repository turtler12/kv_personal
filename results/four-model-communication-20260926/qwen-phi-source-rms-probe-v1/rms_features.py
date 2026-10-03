"""Target-blind source-key RMS restoration features for Qwen-to-Phi probes."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


SOURCE_LAYERS = 36
TARGET_LAYERS = 32
SOURCE_WIDTH = 2048
KV_HEADS = 8
HEAD_DIM = 128
KEY_WIDTH = KV_HEADS * HEAD_DIM
PARITY_NRMSE_LIMIT = 0.002
PARITY_MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS_LIMIT = 0.01
REFERENCE_RMS_FLOOR = 1e-8
NORMALIZATION_EQUIVALENCE_LIMIT = 1e-4


class RMSFeatureError(RuntimeError):
    """The frozen source-key or alignment geometry changed."""


def _floating(value: Any, name: str, shape: tuple[int, ...], torch: Any) -> Any:
    if (
        not isinstance(value, torch.Tensor)
        or tuple(value.shape) != shape
        or not value.is_floating_point()
        or not bool(torch.isfinite(value).all())
    ):
        raise RMSFeatureError(f"{name} must be finite floating point with shape {shape}")
    return value


def key_rms(pre_key: Any, epsilon: float, torch: Any) -> Any:
    """Compute the Qwen key-normalization divisor from pre-normalization keys."""

    if (
        not isinstance(pre_key, torch.Tensor)
        or pre_key.ndim != 4
        or tuple(pre_key.shape[:1]) != (SOURCE_LAYERS,)
        or tuple(pre_key.shape[2:]) != (KV_HEADS, HEAD_DIM)
        or not pre_key.is_floating_point()
        or not bool(torch.isfinite(pre_key).all())
    ):
        raise RMSFeatureError("pre_key must be finite [36,tokens,8,128] floating point")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise RMSFeatureError("epsilon must be a finite positive scalar")
    epsilon_value = float(epsilon)
    if not math.isfinite(epsilon_value) or epsilon_value <= 0:
        raise RMSFeatureError("epsilon must be a finite positive scalar")
    value = torch.sqrt(pre_key.float().square().mean(dim=-1) + epsilon_value)
    if not bool(torch.isfinite(value).all()) or bool((value <= 0).any()):
        raise RMSFeatureError("computed key RMS is nonfinite or nonpositive")
    return value


def _parity_metrics(observed: Any, reference: Any, name: str, torch: Any) -> dict[str, Any]:
    if observed.shape != reference.shape or observed.shape[0] != SOURCE_LAYERS:
        raise RMSFeatureError(f"{name} parity geometry changed")
    rows: list[dict[str, Any]] = []
    for layer in range(SOURCE_LAYERS):
        actual = observed[layer].float()
        expected = reference[layer].float()
        difference = actual - expected
        reference_rms = max(
            float(torch.sqrt(expected.square().mean()).item()), REFERENCE_RMS_FLOOR
        )
        nrmse = float(torch.sqrt(difference.square().mean()).item()) / reference_rms
        maximum = float(difference.abs().max().item()) / reference_rms
        if not math.isfinite(nrmse) or not math.isfinite(maximum):
            raise RMSFeatureError(f"{name} parity metric is nonfinite")
        rows.append(
            {
                "layer": layer,
                "reference_rms": reference_rms,
                "normalized_rms_error": nrmse,
                "maximum_absolute_error_over_reference_rms": maximum,
                "passed": (
                    nrmse <= PARITY_NRMSE_LIMIT
                    and maximum
                    <= PARITY_MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS_LIMIT
                ),
            }
        )
    if not all(row["passed"] is True for row in rows):
        raise RMSFeatureError(f"{name} exceeds the frozen FP16 parity tolerance")
    return {
        "layers": rows,
        "maximum_normalized_rms_error": max(
            row["normalized_rms_error"] for row in rows
        ),
        "maximum_absolute_error_over_reference_rms": max(
            row["maximum_absolute_error_over_reference_rms"] for row in rows
        ),
        "normalized_rms_error_limit": PARITY_NRMSE_LIMIT,
        "maximum_absolute_error_over_reference_rms_limit": (
            PARITY_MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS_LIMIT
        ),
        "reference_rms_floor": REFERENCE_RMS_FLOOR,
        "passed": True,
    }


def validate_post_key(
    pre_key: Any,
    post_key: Any,
    gamma: Any,
    rms: Any,
    epsilon: float,
    torch: Any,
) -> dict[str, Any]:
    """Validate model-order FP16 RMSNorm and approximate RMS restoration."""

    computed = key_rms(pre_key, epsilon, torch)
    tokens = int(pre_key.shape[1])
    post = _floating(
        post_key, "post_key", (SOURCE_LAYERS, tokens, KV_HEADS, HEAD_DIM), torch
    )
    weight = _floating(gamma, "gamma", (SOURCE_LAYERS, HEAD_DIM), torch)
    supplied = _floating(rms, "rms", (SOURCE_LAYERS, tokens, KV_HEADS), torch).float()
    if pre_key.dtype != torch.float16 or post.dtype != torch.float16 or weight.dtype != torch.float16:
        raise RMSFeatureError("native key normalization must use frozen FP16 execution")
    if not bool(torch.allclose(supplied, computed, rtol=1e-6, atol=1e-7)):
        raise RMSFeatureError("supplied RMS differs from the pre-key reconstruction")

    inverse = torch.rsqrt(pre_key.float().square().mean(dim=-1) + float(epsilon))
    normalized_fp16 = (pre_key.float() * inverse[..., None]).to(dtype=torch.float16)
    expected_post = normalized_fp16 * weight[:, None, None, :]
    restored = post.float() * computed[..., None]
    expected_restored = pre_key.float() * weight.float()[:, None, None, :]
    native = _parity_metrics(post, expected_post, "native_post_key", torch)
    restoration = _parity_metrics(
        restored, expected_restored, "restored_key_against_raw_gamma", torch
    )
    return {
        "schema": "qwen-source-key-rms-validation/v1",
        "layers": SOURCE_LAYERS,
        "tokens": tokens,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "epsilon": float(epsilon),
        "execution_dtype": "float16",
        "variance_accumulation_dtype": "float32",
        "normalized_cast_before_gamma": True,
        "native_post_key_parity": native,
        "restored_key_raw_gamma_parity": restoration,
        "rms_minimum": float(computed.min().item()),
        "rms_maximum": float(computed.max().item()),
        "finite": True,
        "raw_gamma_is_approximate_reference": True,
    }


def _validate_source_geometry(geometry: Mapping[str, Any], tokens: int) -> None:
    if set(geometry) != {
        "schema_version",
        "token_count",
        "character_count",
        "region_count",
        "regions",
    }:
        raise RMSFeatureError("source geometry keys changed")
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
        raise RMSFeatureError("source must contain one semantic document region")
    region = regions[0]
    if (
        not isinstance(region, Mapping)
        or set(region)
        != {
            "name",
            "kind",
            "char_start",
            "char_end",
            "added_points",
            "token_pieces",
        }
        or region.get("name") != "document"
        or region.get("kind") != "semantic"
        or region.get("char_start") != 0
        or region.get("char_end") != geometry["character_count"]
        or region.get("added_points") != []
        or not isinstance(region.get("token_pieces"), list)
        or len(region["token_pieces"]) != tokens
    ):
        raise RMSFeatureError("source must contain one semantic document region")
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
            raise RMSFeatureError("source document token geometry changed")
        previous_start, previous_end = piece["start"], piece["end"]


def _restored_content(source: Any, rms: Any, torch: Any) -> Any:
    key = source[..., :KEY_WIDTH].reshape(
        SOURCE_LAYERS, source.shape[1], KV_HEADS, HEAD_DIM
    )
    restored_key = (key.float() * rms[..., None]).reshape(
        SOURCE_LAYERS, source.shape[1], KEY_WIDTH
    )
    return torch.cat((restored_key, source[..., KEY_WIDTH:].float()), dim=-1)


def _aligned_blocks(
    content: Any, layers: tuple[int, ...], dense_rows: Any, torch: Any
) -> tuple[Any, Any]:
    primary = content[list(layers)]
    anchor = content[0].expand(TARGET_LAYERS, -1, -1)
    return (
        torch.einsum("ps,lsd->lpd", dense_rows, primary),
        torch.einsum("ps,lsd->lpd", dense_rows, anchor),
    )


def extract_rms_features(
    source: Any,
    selected_layers: Sequence[int],
    overlap_plan: Any,
    source_geometry: Mapping[str, Any],
    target_positions: Sequence[int],
    rms: Any,
    *,
    torch: Any,
) -> dict[str, Any]:
    """Return baseline, restored-key treatment, and rotated-RMS null blocks."""

    if (
        not isinstance(source, torch.Tensor)
        or source.ndim != 3
        or tuple(source.shape[:1]) != (SOURCE_LAYERS,)
        or source.shape[2] != SOURCE_WIDTH
        or not source.is_floating_point()
        or not bool(torch.isfinite(source).all())
    ):
        raise RMSFeatureError("source must be finite [36,tokens,2048] floating point")
    tokens = int(source.shape[1])
    _validate_source_geometry(source_geometry, tokens)
    rms_value = _floating(rms, "rms", (SOURCE_LAYERS, tokens, KV_HEADS), torch).float()
    if bool((rms_value <= 0).any()):
        raise RMSFeatureError("rms must be positive")
    layers = tuple(selected_layers)
    if len(layers) != TARGET_LAYERS or any(
        type(layer) is not int or not 0 <= layer < SOURCE_LAYERS for layer in layers
    ):
        raise RMSFeatureError("selected layer map changed")
    positions = tuple(target_positions)
    target_tokens = getattr(overlap_plan, "target_tokens", None)
    if (
        getattr(overlap_plan, "source_tokens", None) != tokens
        or type(target_tokens) is not int
        or len(positions) != 8
        or len(set(positions)) != 8
        or any(type(value) is not int or not 0 <= value < target_tokens for value in positions)
    ):
        raise RMSFeatureError("alignment or target-position geometry changed")
    dense = overlap_plan.to_dense().to(source.device, dtype=torch.float32)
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
        raise RMSFeatureError("overlap matrix must be finite, nonnegative, and row stochastic")
    rows = dense[list(positions)]

    with torch.no_grad():
        source32 = source.float()
        baseline = _aligned_blocks(source32, layers, rows, torch)
        treatment = _aligned_blocks(
            _restored_content(source32, rms_value, torch), layers, rows, torch
        )
        rotated = _aligned_blocks(
            _restored_content(source32, rms_value.roll(1, dims=1), torch),
            layers,
            rows,
            torch,
        )

    for name, blocks in {
        "baseline": baseline,
        "treatment": treatment,
        "rotated_rms": rotated,
    }.items():
        assert blocks is not None
        for block in blocks:
            if tuple(block.shape) != (TARGET_LAYERS, 8, SOURCE_WIDTH) or not bool(
                torch.isfinite(block).all()
            ):
                raise RMSFeatureError(f"{name} feature geometry changed")
        if not torch.equal(blocks[0][..., KEY_WIDTH:], baseline[0][..., KEY_WIDTH:]) or not torch.equal(
            blocks[1][..., KEY_WIDTH:], baseline[1][..., KEY_WIDTH:]
        ):
            raise RMSFeatureError(f"{name} changed source V features")

    return {
        "baseline": baseline,
        "treatment": treatment,
        "rotated_rms": rotated,
        "rotation": {"axis": "source_token", "offset": 1, "cyclic": True},
        "key_width": KEY_WIDTH,
        "value_width": SOURCE_WIDTH - KEY_WIDTH,
    }


def fit_article_mean_rms(rms_articles: Sequence[Any], torch: Any) -> Any:
    """Average per-token RMS within articles, then weight FIT articles equally."""

    if not isinstance(rms_articles, Sequence) or len(rms_articles) not in {32, 64}:
        raise RMSFeatureError("FIT RMS inventory must contain exactly 32 or 64 articles")
    article_means: list[Any] = []
    for index, value in enumerate(rms_articles):
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 3
            or value.shape[0] != SOURCE_LAYERS
            or value.shape[2] != KV_HEADS
            or value.shape[1] <= 0
            or not value.is_floating_point()
            or not bool(torch.isfinite(value).all())
            or bool((value <= 0).any())
        ):
            raise RMSFeatureError(f"FIT RMS article {index} geometry changed")
        article_means.append(value.float().mean(dim=1))
    result = torch.stack(article_means).mean(dim=0)
    if tuple(result.shape) != (SOURCE_LAYERS, KV_HEADS) or not bool(
        torch.isfinite(result).all()
    ):
        raise RMSFeatureError("FIT article-macro RMS is invalid")
    return result


def apply_fit_mean_rms(
    baseline_blocks: Sequence[Any],
    selected_layers: Sequence[int],
    fit_mean_rms: Any,
    torch: Any,
) -> tuple[Any, Any]:
    """Apply token-constant FIT RMS after overlap; this must commute exactly."""

    if not isinstance(baseline_blocks, Sequence) or len(baseline_blocks) != 2:
        raise RMSFeatureError("baseline blocks changed")
    primary = _floating(
        baseline_blocks[0], "baseline_primary", (TARGET_LAYERS, 8, SOURCE_WIDTH), torch
    ).float()
    anchor = _floating(
        baseline_blocks[1], "baseline_anchor", (TARGET_LAYERS, 8, SOURCE_WIDTH), torch
    ).float()
    layers = tuple(selected_layers)
    if len(layers) != TARGET_LAYERS or any(
        type(layer) is not int or not 0 <= layer < SOURCE_LAYERS for layer in layers
    ):
        raise RMSFeatureError("selected layer map changed")
    mean_value = _floating(
        fit_mean_rms, "fit_mean_rms", (SOURCE_LAYERS, KV_HEADS), torch
    ).float()
    if bool((mean_value <= 0).any()):
        raise RMSFeatureError("fit_mean_rms must be positive")

    def apply(block: Any, scale: Any) -> Any:
        key = block[..., :KEY_WIDTH].reshape(TARGET_LAYERS, 8, KV_HEADS, HEAD_DIM)
        restored = (key * scale[:, None, :, None]).reshape(TARGET_LAYERS, 8, KEY_WIDTH)
        return torch.cat((restored, block[..., KEY_WIDTH:]), dim=-1)

    result = (
        apply(primary, mean_value[list(layers)]),
        apply(anchor, mean_value[0].expand(TARGET_LAYERS, -1)),
    )
    if not torch.equal(result[0][..., KEY_WIDTH:], primary[..., KEY_WIDTH:]) or not torch.equal(
        result[1][..., KEY_WIDTH:], anchor[..., KEY_WIDTH:]
    ):
        raise RMSFeatureError("FIT-mean RMS changed source V features")
    return result


def mean_normalization_equivalence(
    baseline_fit_blocks: Sequence[Any],
    baseline_eval_blocks: Sequence[Any],
    fit_mean_fit_blocks: Sequence[Any],
    fit_mean_eval_blocks: Sequence[Any],
    probe_math: Any,
    torch: Any,
) -> dict[str, Any]:
    """Replay accepted FIT normalization and verify positive-scale cancellation."""

    if not all(
        hasattr(probe_math, name)
        for name in ("fit_block_normalization", "apply_block_normalization", "SCALE_FLOOR")
    ):
        raise RMSFeatureError("accepted probe_math normalization API changed")
    if len(baseline_fit_blocks) != len(fit_mean_fit_blocks) or len(
        baseline_eval_blocks
    ) != len(fit_mean_eval_blocks):
        raise RMSFeatureError("normalization-equivalence block inventory changed")
    baseline_fit, baseline_normalization = probe_math.fit_block_normalization(
        baseline_fit_blocks, torch
    )
    mean_fit, mean_normalization = probe_math.fit_block_normalization(
        fit_mean_fit_blocks, torch
    )
    baseline_eval = probe_math.apply_block_normalization(
        baseline_eval_blocks, baseline_normalization, torch
    )
    mean_eval = probe_math.apply_block_normalization(
        fit_mean_eval_blocks, mean_normalization, torch
    )
    if baseline_fit.shape != mean_fit.shape or baseline_eval.shape != mean_eval.shape:
        raise RMSFeatureError("normalization-equivalence output geometry changed")

    floor = float(probe_math.SCALE_FLOOR)

    def clipping_counts(blocks: Sequence[Any]) -> list[int]:
        counts: list[int] = []
        for index, block in enumerate(blocks):
            if not isinstance(block, torch.Tensor) or block.ndim != 2:
                raise RMSFeatureError(
                    f"normalization-equivalence FIT block {index} must be rank two"
                )
            value = block.to(dtype=torch.float64)
            scale = torch.sqrt((value - value.mean(dim=0, keepdim=True)).square().mean(dim=0))
            counts.append(int((scale < floor).sum().item()))
        return counts

    baseline_clipping = clipping_counts(baseline_fit_blocks)
    mean_clipping = clipping_counts(fit_mean_fit_blocks)
    fit_error = float((baseline_fit.float() - mean_fit.float()).abs().max().item())
    eval_error = float((baseline_eval.float() - mean_eval.float()).abs().max().item())
    if not math.isfinite(fit_error) or not math.isfinite(eval_error):
        raise RMSFeatureError("normalization-equivalence error is nonfinite")
    return {
        "schema": "qwen-source-rms-fit-normalization-equivalence/v1",
        "maximum_fit_standardized_absolute_error": fit_error,
        "maximum_eval_standardized_absolute_error": eval_error,
        "maximum_absolute_error_limit": NORMALIZATION_EQUIVALENCE_LIMIT,
        "scale_floor": floor,
        "baseline_scale_floor_clipping_counts": baseline_clipping,
        "fit_mean_scale_floor_clipping_counts": mean_clipping,
        "positive_scaling_cancels_under_fit_normalization": (
            fit_error <= NORMALIZATION_EQUIVALENCE_LIMIT
            and eval_error <= NORMALIZATION_EQUIVALENCE_LIMIT
        ),
        "no_scale_floor_clipping": (
            sum(baseline_clipping) == 0 and sum(mean_clipping) == 0
        ),
        "passed": (
            fit_error <= NORMALIZATION_EQUIVALENCE_LIMIT
            and eval_error <= NORMALIZATION_EQUIVALENCE_LIMIT
        ),
    }


__all__ = [
    "RMSFeatureError",
    "apply_fit_mean_rms",
    "extract_rms_features",
    "fit_article_mean_rms",
    "key_rms",
    "mean_normalization_equivalence",
    "validate_post_key",
]
