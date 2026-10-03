from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("alignment_features", ROOT / "alignment_features.py")
assert SPEC and SPEC.loader
features = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = features
SPEC.loader.exec_module(features)


def geometry(ends: list[int]) -> dict[str, object]:
    pieces = []
    start = 0
    for token, end in enumerate(ends):
        pieces.append({"token": token, "start": start, "end": end})
        start = end
    return {
        "schema_version": "mesh-render-geometry/v1",
        "token_count": len(ends),
        "character_count": ends[-1],
        "region_count": 1,
        "regions": [
            {
                "name": "document",
                "kind": "semantic",
                "char_start": 0,
                "char_end": ends[-1],
                "added_points": [],
                "token_pieces": pieces,
            }
        ],
    }


class Plan:
    def __init__(self, dense: torch.Tensor) -> None:
        self.dense = dense
        self.target_tokens, self.source_tokens = dense.shape

    def to_dense(self) -> torch.Tensor:
        return self.dense


def test_latest_preceding_shared_endpoint_and_many_to_one_are_deterministic() -> None:
    source = geometry([2, 4, 7, 10, 12, 16, 20, 24])
    target = geometry([1, 4, 6, 8, 10, 14, 18, 24])
    result = features.shared_endpoint_indices(source, target, range(8))
    assert result["source_indices"] == [0, 1, 1, 1, 3, 3, 3, 7]
    assert result["selected_shared_ends"] == [None, 4, 4, 4, 10, 10, 10, 24]
    assert result["fallback"] == [True, False, False, False, False, False, False, False]
    assert result["duplicate_selections"] == 4
    assert result["unique_source_count"] == 4
    assert len(result["selection_sha256"]) == 64


def test_repeated_source_end_uses_rightmost_token() -> None:
    source = geometry([2, 4, 6, 8, 10, 12, 14, 16])
    source["regions"][0]["token_pieces"][2] = {"token": 2, "start": 3, "end": 4}  # type: ignore[index]
    target = geometry([1, 4, 5, 7, 9, 11, 13, 16])
    result = features.shared_endpoint_indices(source, target, range(8))
    assert result["source_indices"][1:3] == [2, 2]


def test_raw_blocks_match_on_identical_unit_rows_and_rotation_moves_both() -> None:
    source_geometry = geometry([2, 4, 7, 10, 12, 16, 20, 24])
    target_geometry = geometry([1, 4, 6, 8, 10, 14, 18, 24])
    dense = torch.zeros(8, 8)
    endpoint = [0, 1, 1, 1, 3, 3, 3, 7]
    for row, column in enumerate(endpoint):
        dense[row, column] = 1
    # One genuine convex row differs from the endpoint treatment.
    dense[3].zero_()
    dense[3, 1] = 0.25
    dense[3, 2] = 0.75
    source = torch.arange(36 * 8 * 2048, dtype=torch.float32).reshape(36, 8, 2048)
    result = features.extract_alignment_features(
        source,
        list(range(32)),
        Plan(dense),
        source_geometry,
        target_geometry,
        range(8),
        torch=torch,
    )
    baseline_primary, baseline_anchor = result["baseline"]
    treatment_primary, treatment_anchor = result["treatment"]
    rotated_primary, rotated_anchor = result["rotated_treatment"]
    assert result["selection"]["changed_rows"] == 1
    assert result["selection"]["unchanged_rows"] == [True, True, True, False, True, True, True, True]
    assert torch.equal(baseline_primary[:, 2], treatment_primary[:, 2])
    assert torch.equal(baseline_anchor[:, 2], treatment_anchor[:, 2])
    assert not torch.equal(baseline_primary[:, 3], treatment_primary[:, 3])
    assert torch.equal(rotated_primary, treatment_primary.roll(-1, dims=1))
    assert torch.equal(rotated_anchor, treatment_anchor.roll(-1, dims=1))
    assert baseline_primary.shape == (32, 8, 2048)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda value: value["regions"][0].update(name="wrapper"), "document geometry"),
        (lambda value: value["regions"][0].update(added_points=[0]), "document geometry"),
        (lambda value: value["regions"][0]["token_pieces"][1].update(start=-1), "token pieces"),
    ],
)
def test_unsupported_geometry_fails_closed(mutate: object, match: str) -> None:
    source = geometry([1, 2, 3, 4, 5, 6, 7, 8])
    mutate(source)  # type: ignore[operator]
    with pytest.raises(features.AlignmentFeatureError, match=match):
        features.shared_endpoint_indices(source, geometry([1, 2, 3, 4, 5, 6, 7, 8]), range(8))


def test_mismatched_character_count_positions_and_feature_contract_fail_closed() -> None:
    source_geometry = geometry([1, 2, 3, 4, 5, 6, 7, 8])
    with pytest.raises(features.AlignmentFeatureError, match="character counts"):
        features.shared_endpoint_indices(source_geometry, geometry([1, 2, 3, 4, 5, 6, 7, 9]), range(8))
    with pytest.raises(features.AlignmentFeatureError, match="eight unique"):
        features.shared_endpoint_indices(source_geometry, source_geometry, [0] * 8)
    dense = torch.eye(8)
    with pytest.raises(features.AlignmentFeatureError, match="selected layer"):
        features.extract_alignment_features(
            torch.zeros(36, 8, 2048),
            [0] * 31,
            Plan(dense),
            source_geometry,
            source_geometry,
            range(8),
            torch=torch,
        )


def test_overlap_plan_must_match_geometry_and_normalize_rows() -> None:
    geom = geometry([1, 2, 3, 4, 5, 6, 7, 8])
    source = torch.zeros(36, 8, 2048)
    selected = list(range(32))
    with pytest.raises(features.AlignmentFeatureError, match="geometry changed"):
        features.extract_alignment_features(
            source, selected, SimpleNamespace(source_tokens=7, target_tokens=8), geom, geom, range(8), torch=torch
        )
    dense = torch.eye(8)
    dense[0, 0] = 0.5
    with pytest.raises(features.AlignmentFeatureError, match="not normalized"):
        features.extract_alignment_features(source, selected, Plan(dense), geom, geom, range(8), torch=torch)
    dense = torch.eye(8)
    dense[0, 0], dense[0, 1] = -0.5, 1.5
    with pytest.raises(features.AlignmentFeatureError, match="overlap matrix"):
        features.extract_alignment_features(source, selected, Plan(dense), geom, geom, range(8), torch=torch)
