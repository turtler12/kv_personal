import pytest
import torch

from kvt_vllm.inkling_grid_feature_pool import feature_pool, load_pool, save_pool
from kvt_vllm.inkling_grid_memory import group_indices, token_features


def test_exact_pool_and_bound_roundtrip(tmp_path):
    torch.manual_seed(9)
    projected = torch.randn(151, 64).bfloat16()
    anchors = torch.tensor([*range(12), *range(68, 76), *range(132, 140)])
    expected = token_features(projected, anchors, group_indices(151, 12, anchors))
    assert torch.equal(feature_pool(projected, anchors, 12), expected)
    identity = dict(nonce="request-1", prefix_sha256="prefix", weights_index_sha256="checkpoint")
    path = tmp_path / "phi.pt"
    receipt = save_pool(path, projected, anchors, 12, **identity)
    actual, meta = load_pool(path, receipt, **identity)
    assert torch.equal(actual, expected)
    assert meta["compact_tokens"] == len(anchors)
    for key in identity:
        with pytest.raises(ValueError):
            load_pool(path, receipt, **{**identity, key: "different"})
    with pytest.raises(ValueError):
        save_pool(path, projected, anchors, 12, **identity)


def test_pool_rejects_nonfinite_inputs():
    with pytest.raises(ValueError):
        feature_pool(torch.full((65, 64), float("nan")), torch.tensor([0, *range(57, 65)]), 1)
