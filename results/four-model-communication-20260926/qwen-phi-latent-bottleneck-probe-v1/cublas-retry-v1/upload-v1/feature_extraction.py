"""Exact, model-free feature extraction for the latent bottleneck probe."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


class FeatureExtractionError(RuntimeError):
    """The frozen extraction contract changed."""


def _finite_tensor(value: Any, name: str, ndim: int, torch: Any) -> Any:
    if not isinstance(value, torch.Tensor) or value.ndim != ndim:
        raise FeatureExtractionError(f"{name} must be a rank-{ndim} tensor")
    if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise FeatureExtractionError(f"{name} must be finite floating point")
    return value


def _positions(values: Sequence[int], target_tokens: int) -> tuple[int, ...]:
    result = tuple(values)
    if len(result) != 8 or len(set(result)) != 8:
        raise FeatureExtractionError("probe_positions must contain eight unique values")
    if any(type(value) is not int or value < 0 or value >= target_tokens for value in result):
        raise FeatureExtractionError("probe_positions are outside the target geometry")
    return result


def _aligned_block(block: Any, plan: Any, positions: tuple[int, ...], torch: Any) -> Any:
    dense = plan.to_dense().to(block.device, dtype=block.dtype)
    return torch.einsum("ps,lsd->lpd", dense[list(positions)], block)


def _geometry_moment(
    block: Any, plan: Any, positions: tuple[int, ...], torch: Any
) -> Any:
    """Return weighted raw and raw-times-geometry first moments."""

    target_lookup = {target: slot for slot, target in enumerate(positions)}
    result = torch.zeros(
        (block.shape[0], len(positions), 9, block.shape[-1]),
        dtype=block.dtype,
        device=block.device,
    )
    geometry = torch.cat(
        (
            torch.ones((plan.edge_geometry.shape[0], 1), device=block.device),
            plan.edge_geometry.to(block.device, dtype=block.dtype) / math.sqrt(8.0),
        ),
        dim=1,
    )
    source_index = plan.source_index.to(block.device)
    weight = plan.weight.to(block.device, dtype=block.dtype)
    for edge, target in enumerate(plan.target_index.tolist()):
        slot = target_lookup.get(target)
        if slot is None:
            continue
        contribution = (
            block[:, source_index[edge], :, None]
            * geometry[edge][None, None, :]
            * weight[edge]
        )
        result[:, slot].add_(contribution.transpose(1, 2))
    return result.flatten(2)


def extract_case(
    adapter: Any,
    source: Any,
    plan: Any,
    probe_positions: Sequence[int],
    target_sample: Any,
    *,
    torch: Any,
) -> dict[str, Any]:
    """Extract exact latent and aligned raw blocks without loading either model."""

    source = _finite_tensor(source, "source", 3, torch)
    target_sample = _finite_tensor(target_sample, "target_sample", 3, torch)
    dimensions = getattr(adapter, "dimensions", None)
    expected = {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 32,
        "target_width": 6144,
        "rank": 256,
        "residual_rank": 64,
    }
    if dimensions != expected or tuple(source.shape[:1]) != (36,) or source.shape[2] != 2048:
        raise FeatureExtractionError("adapter/source dimensions changed")
    if target_sample.shape != (32, 8, 6144):
        raise FeatureExtractionError("target sample shape changed")
    if int(source.shape[1]) != int(plan.source_tokens):
        raise FeatureExtractionError("source capture and alignment plan differ")
    positions = _positions(probe_positions, int(plan.target_tokens))

    with torch.no_grad():
        latent = adapter.align_latent(adapter.encode(source), plan)[:, list(positions)]
        selected = adapter.selected.to(source.device)
        primary = source[selected].float()
        anchor = source[0].float().expand(32, -1, -1)
        base = torch.cat((primary, anchor), dim=-1)
        base = (base - adapter.x_mean) / adapter.x_scale
        primary, anchor = base[..., :2048], base[..., 2048:]
        primary_aligned = _aligned_block(primary, plan, positions, torch)
        anchor_aligned = _aligned_block(anchor, plan, positions, torch)
        primary_moment = _geometry_moment(primary, plan, positions, torch)
        anchor_moment = _geometry_moment(anchor, plan, positions, torch)

        companion = torch.empty((0, 8, 2048), dtype=source.dtype, device=source.device)
        companion_moment = torch.empty((0, 8, 18_432), dtype=source.dtype, device=source.device)
        targets = tuple(int(value) for value in adapter.companion_targets.tolist())
        if targets:
            raw = source[adapter.companion_selected.to(source.device)].float()
            raw = (raw - adapter.companion_mean) / adapter.companion_scale
            companion = _aligned_block(raw, plan, positions, torch)
            companion_moment = _geometry_moment(raw, plan, positions, torch)

    values = {
        "latent": latent,
        "primary": primary_aligned,
        "anchor": anchor_aligned,
        "companion": companion,
        "companion_targets": targets,
        "geometry_primary": primary_moment,
        "geometry_anchor": anchor_moment,
        "geometry_companion": companion_moment,
        "target": target_sample,
        "probe_positions": positions,
    }
    for name, value in values.items():
        if isinstance(value, torch.Tensor):
            if not bool(torch.isfinite(value).all()):
                raise FeatureExtractionError(f"{name} is nonfinite")
            values[name] = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return values


def layer_blocks(extracted: Mapping[str, Any], layer: int) -> tuple[Any, ...]:
    """Return primary/anchor/(optional companion) blocks for one target layer."""

    if type(layer) is not int or not 0 <= layer < 32:
        raise FeatureExtractionError("target layer changed")
    blocks = [extracted["primary"][layer], extracted["anchor"][layer]]
    targets = tuple(extracted["companion_targets"])
    if layer in targets:
        blocks.append(extracted["companion"][targets.index(layer)])
    return tuple(blocks)
