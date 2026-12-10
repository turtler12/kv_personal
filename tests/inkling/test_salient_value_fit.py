import torch

from scripts.inkling_salient_value_fit import statistics, summarize, training_weights


def test_bounded_train_weights_normalize_without_low_energy_nan():
    s = dict(
        error=torch.tensor([[0.0, 1e30, 2.0]]),
        mass=torch.tensor([[0.0, 1.0, 0.5]]),
        concentration=torch.tensor([[0.0, 1.0, 1.0]]),
    )
    w = training_weights(s)
    assert torch.isfinite(w).all()
    assert torch.allclose(w.mean(-1), torch.ones(1))
    assert w[0, 1] > w[0, 2] > w[0, 0]
    assert w.max() / w.min() <= 5


def test_readout_residual_and_energy_floor_do_not_mutate_input():
    row = dict(
        h=1,
        m=3,
        x=torch.ones(2, 2, 4),
        q=torch.zeros(2, 3, 128),
        base=torch.zeros(2, 3, 5),
        p=torch.ones(2, 3, 5) / 5,
        truth=torch.zeros(2, 3, 128),
        v=torch.zeros(2, 4, 128),
    )
    key, value = torch.zeros(2, 4, 128), torch.ones(2, 4, 128)
    s = statistics(row, key, value, round_cache=True)
    assert torch.isfinite(s["error"]).all() and s["low_energy"].all()
    assert torch.allclose(s["residual"], torch.full((2, 3, 128), -160.0))
    assert row["v"].count_nonzero() == 0 and row["base"].count_nonzero() == 0
    assert torch.allclose(s["mass"], torch.full((2, 3), 0.4))
    assert torch.allclose(s["concentration"], torch.ones(2, 3))


def test_tail_statistics_include_high_errors():
    summary = summarize([torch.arange(1, 21)])
    assert summary["n"] == 20
    assert summary["mean"] == 10.5
    assert summary["worst_decile_mean"] == 19.5
