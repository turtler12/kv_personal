import torch

from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, pool
from kvt_vllm.inkling_periodic_aux import positions


def test_every_original_token_in_one_compressed_slot():
    for n in [12, 13, 67, 68, 69, 75, 76, 77, 128, 131, 140, 317]:
        a = torch.tensor(positions(n, 12))
        g = group_indices(n, 12, a)
        assert len(g) == n and g.max().item() == len(a) - 1
        assert g[:12].tolist() == list(range(12))
        assert len(g.unique()) == len(a) and g.tolist() == sorted(g.tolist())
        pts = torch.arange(n).float().view(-1, 1)
        result = pool(pts, g, len(a))
        assert torch.allclose(result.flatten(), torch.tensor([pts[g == j].mean() for j in range(len(a))]))


def test_zero_correction_and_unchanged_native_opening():
    g = torch.Generator().manual_seed(11)
    x = torch.randn(23, 8, generator=g)
    kv = torch.randn(23, 2, 6, generator=g).bfloat16()
    weights = torch.randn(21, 6, generator=g)
    assert torch.equal(apply_weights(x, kv, 12, weights, weights)[:12], kv[:12])
    assert torch.equal(apply_weights(x, kv, 12, weights * 0, weights * 0), kv)


def test_decode_validates_compressed_and_source_ids():
    import copy
    import pytest
    from kvt_vllm.inkling_pilot import freeze_plan
    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_dev_decoder_queue import matched_evaluation
    from scripts.inkling_dev_grid_memory import compact_plan
    from types import SimpleNamespace

    ids = list(range(96))
    orig = freeze_plan(
        dict(
            items=[
                dict(
                    uid="test",
                    prefix_length=82,
                    generation=dict(max_tokens=4),
                    boundary=dict(
                        native_head_tokens=12, input_ids=ids, input_ids_sha256=digest(ids), prompt_sha256=digest(ids)
                    ),
                )
            ],
            quality=dict(manifest=dict(tasks=["test"]), ledger=dict(items=[])),
        )
    )
    short = compact_plan(orig, SimpleNamespace(decode=lambda ids, skip_special_tokens: repr(ids)))
    matched_evaluation(orig, orig)
    matched_evaluation(orig, short)
    bad = copy.deepcopy(short)
    bad["items"][0]["boundary"]["input_ids"][-1] = 33
    with pytest.raises(AssertionError):
        matched_evaluation(orig, bad)
