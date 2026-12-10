import torch

from kvt_vllm.inkling_interaction_map import corrected, interactions
from scripts.inkling_fold_readout_calibration import moments
from scripts.inkling_interaction_fit import project
from scripts.inkling_interaction_readout import select, weighted_features


def test_pointwise_features_preserve_chunk_and_token_independence():
    g = torch.Generator().manual_seed(12)
    x = torch.randn(11, 9, generator=g).bfloat16()
    s = project([[({}, x, None)]], 4, 6, 122)
    assert torch.equal(interactions(x, s), torch.cat([interactions(x[:4], s), interactions(x[4:], s)]))
    s.update(out=torch.zeros(12, 5, dtype=torch.bfloat16), out_bias=torch.zeros(5, dtype=torch.bfloat16))
    prior = torch.randn(11, 5, generator=g).bfloat16()
    assert torch.equal(corrected(x, prior, s), prior)


def test_value_changes_follow_only_mapped_probability_mass():
    p = torch.tensor([[[0.15, 0.4], [0.20, 0.02]]])
    phi = torch.tensor([[2.0, -0.5], [0.4, 1.0]])
    w = torch.tensor([[0.7], [0.8]])
    b = torch.tensor([0.3])
    z = weighted_features(p, phi)
    assert torch.allclose(z @ torch.cat([w, b[None]]), p @ (phi @ w + b))


def test_readout_selection_can_reject_a_domain_regression():
    z = torch.eye(3)
    y = torch.ones(3, 2)
    g, c, e = moments(z, y, y)

    def domain(sign):
        return dict(
            gram=g.repeat(2, 1, 1, 1, 1), cross=torch.stack([c, c * sign])[:, None, None], error=e.repeat(2, 1, 1)
        )

    (_, delta, winner), _ = select([domain(1), domain(-1)], [0.1])
    assert winner["strength"] == 0 and delta.abs().max() == 0
