from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("latent_feature_extraction", HERE / "feature_extraction.py")
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class Plan:
    source_tokens = 3
    target_tokens = 8
    target_index = torch.arange(8).repeat_interleave(1)
    source_index = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    weight = torch.ones(8)
    edge_geometry = torch.zeros(8, 8)

    def to_dense(self):
        result = torch.zeros(8, 3)
        result[self.target_index, self.source_index] = self.weight
        return result


class Adapter:
    dimensions = {"source_layers": 36, "source_width": 2048, "target_layers": 32,
                  "target_width": 6144, "rank": 256, "residual_rank": 64}
    selected = torch.arange(32) % 36
    x_mean = torch.zeros(32, 1, 4096)
    x_scale = torch.ones(32, 1, 4096)
    companion_targets = torch.tensor([3])
    companion_selected = torch.tensor([35])
    companion_mean = torch.zeros(1, 1, 2048)
    companion_scale = torch.ones(1, 1, 2048)

    def encode(self, source):
        return torch.zeros(32, source.shape[1], 256)

    def align_latent(self, latent, plan):
        return torch.zeros(32, plan.target_tokens, 256)


def test_extracts_exact_aligned_raw_and_moments():
    source = torch.arange(36 * 3 * 2048, dtype=torch.float32).reshape(36, 3, 2048)
    result = module.extract_case(Adapter(), source, Plan(), tuple(range(8)),
                                 torch.zeros(32, 8, 6144), torch=torch)
    assert result["latent"].shape == (32, 8, 256)
    assert result["primary"].shape == (32, 8, 2048)
    assert result["geometry_primary"].shape == (32, 8, 18_432)
    assert torch.equal(result["primary"][0, 0], source[0, 0])
    assert torch.equal(result["geometry_primary"][0, 0, :2048], source[0, 0])
    assert torch.count_nonzero(result["geometry_primary"][0, 0, 2048:]) == 0
    assert len(module.layer_blocks(result, 3)) == 3
    assert len(module.layer_blocks(result, 2)) == 2


@pytest.mark.parametrize("mutation", ["nan", "positions", "target"])
def test_rejects_hostile_inputs(mutation):
    source = torch.zeros(36, 3, 2048)
    positions = tuple(range(8))
    target = torch.zeros(32, 8, 6144)
    if mutation == "nan":
        source[0, 0, 0] = float("nan")
    elif mutation == "positions":
        positions = (0,) * 8
    else:
        target = torch.zeros(32, 7, 6144)
    with pytest.raises(module.FeatureExtractionError):
        module.extract_case(Adapter(), source, Plan(), positions, target, torch=torch)
