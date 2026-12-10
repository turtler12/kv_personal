import torch

from kvt_vllm.inkling_sparse_calibration import cells, estimate, propagate, rows, subset, update


def test_head_layout_and_transport():
    source = torch.arange(3 * 16384).reshape(3, -1).float()
    assert torch.equal(rows(cells(source)), source)
    compact = source + 17
    weights = torch.zeros(64, 513, 256)
    weights[:, :256] = torch.eye(256)
    assert torch.equal(estimate(compact, source, weights), compact - source)
    for bank, rank in ((0, 0), (3, 5), (7, 7)):
        for kv in (0, 1):
            assert torch.equal(
                cells(source)[8 * bank + rank, :, kv * 128 : (kv + 1) * 128],
                source.view(3, 16, 8, 128)[:, 2 * bank + kv, rank],
            )


def test_mask_key_value_and_fixed_propagation():
    zero = torch.zeros(5, 16384)
    y = update(zero, torch.ones_like(zero), torch.tensor([1.0, 0.0])).view(5, 8, 2, 1024)
    assert y[:, :, 0].eq(1).all() and not y[:, :, 1].any()
    ids = torch.tensor([4, 2, 2, 4, 9])
    z = torch.zeros(5, 4)
    pos = torch.tensor([0, 2])
    t = torch.tensor([1, 3, 4])
    a = propagate(ids, z, pos, torch.tensor([[2.0], [-2.0]]), t, torch.ones(4), 0.3)
    torch.testing.assert_close(a[:, 0], torch.tensor([-2 / 3, 2 / 3, 0.0]))
    assert subset(17, 5).tolist() == [0, 4, 8, 12, 16]


def test_gap_estimator_observes_only_fixed_native_blocks():
    from scripts.inkling_fixed_block_gap_fit import error, mask_positions

    native, gaps = mask_positions(2212, 12, "half")
    assert native.tolist() == [*range(12, 164), *range(1188, 2212)]
    assert gaps.tolist() == list(range(164, 1188))
    reference = torch.ones(2, 16384)
    assert torch.tensor(error(reference, torch.zeros_like(reference))).eq(1).all()
