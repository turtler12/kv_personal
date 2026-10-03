"""Target-blind token-alignment features for the Qwen-to-Phi probe."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence


class AlignmentFeatureError(RuntimeError):
    """The frozen geometry or feature contract changed."""


def _token_ends(geometry: Mapping[str, Any], name: str) -> tuple[int, ...]:
    if set(geometry) != {
        "schema_version",
        "token_count",
        "character_count",
        "region_count",
        "regions",
    }:
        raise AlignmentFeatureError(f"{name} geometry keys changed")
    token_count = geometry["token_count"]
    character_count = geometry["character_count"]
    regions = geometry["regions"]
    if (
        geometry["schema_version"] != "mesh-render-geometry/v1"
        or type(token_count) is not int
        or token_count <= 0
        or type(character_count) is not int
        or character_count <= 0
        or geometry["region_count"] != 1
        or not isinstance(regions, list)
        or len(regions) != 1
    ):
        raise AlignmentFeatureError(f"{name} must be one nonempty document region")
    region = regions[0]
    if set(region) != {
        "name",
        "kind",
        "char_start",
        "char_end",
        "added_points",
        "token_pieces",
    }:
        raise AlignmentFeatureError(f"{name} region keys changed")
    pieces = region["token_pieces"]
    if (
        region["name"] != "document"
        or region["kind"] != "semantic"
        or region["char_start"] != 0
        or region["char_end"] != character_count
        or region["added_points"] != []
        or not isinstance(pieces, list)
        or len(pieces) != token_count
    ):
        raise AlignmentFeatureError(f"{name} document geometry changed")

    ends: list[int] = []
    previous_start = -1
    previous_end = -1
    for index, piece in enumerate(pieces):
        if (
            not isinstance(piece, dict)
            or set(piece) != {"token", "start", "end"}
            or piece["token"] != index
            or type(piece["start"]) is not int
            or type(piece["end"]) is not int
            or piece["start"] < 0
            or piece["start"] < previous_start
            or piece["end"] < previous_end
            or piece["end"] <= piece["start"]
            or piece["end"] > character_count
        ):
            raise AlignmentFeatureError(f"{name} token pieces changed")
        previous_start = piece["start"]
        previous_end = piece["end"]
        ends.append(previous_end)
    return tuple(ends)


def shared_endpoint_indices(
    source_geometry: Mapping[str, Any],
    target_geometry: Mapping[str, Any],
    target_positions: Sequence[int],
) -> dict[str, Any]:
    """Choose the rightmost source token at the latest preceding shared end."""

    source_ends = _token_ends(source_geometry, "source")
    target_ends = _token_ends(target_geometry, "target")
    if source_geometry["character_count"] != target_geometry["character_count"]:
        raise AlignmentFeatureError("source and target character counts differ")
    positions = tuple(target_positions)
    if (
        len(positions) != 8
        or len(set(positions)) != 8
        or any(type(value) is not int or not 0 <= value < len(target_ends) for value in positions)
    ):
        raise AlignmentFeatureError("target positions must be eight unique valid indices")

    # The last index wins if a future valid geometry represents the same end more
    # than once. Current strict nonempty pieces make ends unique.
    source_by_end = {end: index for index, end in enumerate(source_ends)}
    shared = sorted(set(source_by_end).intersection(target_ends))
    selected: list[int] = []
    selected_ends: list[int | None] = []
    fallback: list[bool] = []
    for position in positions:
        target_end = target_ends[position]
        preceding = [end for end in shared if end <= target_end]
        if preceding:
            end = preceding[-1]
            selected.append(source_by_end[end])
            selected_ends.append(end)
            fallback.append(False)
        else:
            selected.append(0)
            selected_ends.append(None)
            fallback.append(True)

    payload = {
        "target_positions": list(positions),
        "target_ends": [target_ends[index] for index in positions],
        "source_indices": selected,
        "selected_shared_ends": selected_ends,
        "fallback": fallback,
        "duplicate_selections": len(selected) - len(set(selected)),
        "unique_source_count": len(set(selected)),
    }
    payload["selection_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return payload


def extract_alignment_features(
    source: Any,
    selected_layers: Sequence[int],
    overlap_plan: Any,
    source_geometry: Mapping[str, Any],
    target_geometry: Mapping[str, Any],
    target_positions: Sequence[int],
    *,
    torch: Any,
) -> dict[str, Any]:
    """Return matched raw baseline/treatment blocks and the rotated treatment null."""

    if (
        not isinstance(source, torch.Tensor)
        or source.ndim != 3
        or tuple(source.shape[:1]) != (36,)
        or source.shape[2] != 2048
        or not source.is_floating_point()
        or not bool(torch.isfinite(source).all())
    ):
        raise AlignmentFeatureError("source must be finite [36,tokens,2048] floating point")
    layers = tuple(selected_layers)
    if (
        len(layers) != 32
        or any(type(layer) is not int or not 0 <= layer < 36 for layer in layers)
    ):
        raise AlignmentFeatureError("selected layer map changed")
    positions = tuple(target_positions)
    selection = shared_endpoint_indices(source_geometry, target_geometry, positions)
    if int(source.shape[1]) != source_geometry["token_count"]:
        raise AlignmentFeatureError("source tensor and geometry token counts differ")
    if (
        getattr(overlap_plan, "source_tokens", None) != source_geometry["token_count"]
        or getattr(overlap_plan, "target_tokens", None) != target_geometry["token_count"]
    ):
        raise AlignmentFeatureError("overlap plan geometry changed")
    dense = overlap_plan.to_dense().to(source.device, dtype=torch.float32)
    expected_shape = (target_geometry["token_count"], source_geometry["token_count"])
    if (
        tuple(dense.shape) != expected_shape
        or not bool(torch.isfinite(dense).all())
        or bool((dense < 0).any())
    ):
        raise AlignmentFeatureError("overlap matrix changed")
    if not bool(torch.allclose(dense.sum(dim=1), torch.ones(dense.shape[0], device=dense.device))):
        raise AlignmentFeatureError("overlap rows are not normalized")

    with torch.no_grad():
        primary = source[list(layers)].to(dtype=torch.float32)
        anchor = source[0].to(dtype=torch.float32).expand(32, -1, -1)
        row = dense[list(positions)]
        baseline_primary = torch.einsum("ps,lsd->lpd", row, primary)
        baseline_anchor = torch.einsum("ps,lsd->lpd", row, anchor)
        endpoint = torch.tensor(selection["source_indices"], device=source.device)
        treatment_primary = primary[:, endpoint]
        treatment_anchor = anchor[:, endpoint]
        rotated_primary = treatment_primary.roll(-1, dims=1)
        rotated_anchor = treatment_anchor.roll(-1, dims=1)

        unchanged: list[bool] = []
        overlap_indices: list[int | None] = []
        for slot, endpoint_index in enumerate(selection["source_indices"]):
            nonzero = torch.nonzero(row[slot] != 0, as_tuple=False).flatten()
            exact = (
                nonzero.numel() == 1
                and int(nonzero[0]) == endpoint_index
                and float(row[slot, endpoint_index]) == 1.0
            )
            overlap_indices.append(int(nonzero[0]) if nonzero.numel() == 1 else None)
            unchanged.append(bool(exact))
            if exact and (
                not torch.equal(baseline_primary[:, slot], treatment_primary[:, slot])
                or not torch.equal(baseline_anchor[:, slot], treatment_anchor[:, slot])
            ):
                raise AlignmentFeatureError("unchanged raw rows differ")

    selection.update(
        {
            "overlap_single_source_indices": overlap_indices,
            "unchanged_rows": unchanged,
            "changed_rows": len(unchanged) - sum(unchanged),
        }
    )
    values = {
        "baseline": (baseline_primary, baseline_anchor),
        "treatment": (treatment_primary, treatment_anchor),
        "rotated_treatment": (rotated_primary, rotated_anchor),
        "selection": selection,
    }
    for blocks in (values["baseline"], values["treatment"], values["rotated_treatment"]):
        for block in blocks:
            if block.shape != (32, 8, 2048) or not bool(torch.isfinite(block).all()):
                raise AlignmentFeatureError("extracted feature geometry changed")
    return values


__all__ = [
    "AlignmentFeatureError",
    "extract_alignment_features",
    "shared_endpoint_indices",
]
