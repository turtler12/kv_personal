import pytest
import torch

from kvt_vllm.inkling_coarse_backbone import ABLATION, WIDTH, features, predict, previous_slots
from kvt_vllm.inkling_periodic_aux import positions
from scripts.inkling_coarse_backbone_fit import design


def test_every_original_position_uses_only_previous_fixed_anchor():
    pos = torch.tensor(positions(151, 12))
    slots = previous_slots(151, pos)
    assert slots.shape == (151,)
    assert (pos[slots] <= torch.arange(151)).all()
    assert pos[slots[67]] == 11 and pos[slots[68]] == 68
    with pytest.raises(AssertionError):
        previous_slots(151, torch.tensor([0, 2, 1]))


def test_future_compact_memory_and_independent_head_cannot_change_causal_features():
    torch.manual_seed(72)
    n, h = 151, 12
    pos = torch.tensor(positions(n, h))
    slots = previous_slots(n, pos)
    early = torch.randn(n, 2, 128)
    coarse = torch.randn(len(pos), 2, 128)
    late = torch.randn_like(coarse)
    lex = torch.randn(n, 32)
    rows = torch.arange(h, 75)
    original = features(early, coarse, late, pos, slots, lex, rows, h)
    assert original.shape == (len(rows), WIDTH)
    coarse2, late2 = coarse.clone(), late.clone()
    coarse2[pos > 74] = 999
    late2[pos > 74] = 888
    changed = early.clone()
    changed[:h] = 777
    actual = features(changed, coarse2, late2, pos, slots, lex, rows, h)
    assert torch.equal(original, actual)
    # The matched ablation removes every compact bank and drift coordinate.
    assert set(ABLATION).isdisjoint(range(256, 768))


def test_zero_residual_and_opening_are_exact_parent():
    rows = torch.arange(40)
    h = 12
    parent = torch.randn(40, 2, 128).bfloat16()
    design = torch.randn(40, WIDTH)
    weights = torch.randn(WIDTH, 256)
    assert torch.equal(predict(parent, design, weights, 0, h, rows), parent)
    actual = predict(parent, design, weights, 0.5, h, rows)
    assert torch.equal(actual[:h], parent[:h])
    assert not torch.equal(actual[h:], parent[h:])
    expected = parent.float().clone()
    expected[h:] += 0.5 * (design @ weights).reshape(-1, 2, 128)[h:]
    assert torch.equal(actual, expected.bfloat16())


def test_full_depth_original_teacher_labels_never_enter_residual_features():
    n, head = 151, 12
    pos = torch.tensor(positions(n, head))
    dense = dict(prefix_length=n, head_length=head, y=torch.randn(n, 16, 1024).bfloat16())
    coarse = dict(positions=pos, y=torch.randn(len(pos), 16, 1024).bfloat16())
    ctx = (dense, coarse, previous_slots(n, pos), torch.randn(n, 32), None)
    rows = torch.arange(head, n)
    before = design(ctx, 5, 3, 4, rows)
    dense["y"][:, 2:] = 999
    assert torch.equal(design(ctx, 5, 3, 4, rows), before)
    coarse["y"][:, 6:8] += 10
    changed = design(ctx, 5, 3, 4, rows)
    assert not torch.equal(changed, before)
    assert torch.equal(changed[:, list(ABLATION)], before[:, list(ABLATION)])


def test_compact_free_ablation_has_exact_same_predictions():
    from kvt_vllm.inkling_coarse_backbone import ablated_features

    torch.manual_seed(88)
    n, h = 151, 12
    pos = torch.tensor(positions(n, h))
    early = torch.randn(n, 2, 128)
    lex = torch.randn(n, 32)
    full = features(
        early,
        torch.randn(len(pos), 2, 128),
        torch.randn(len(pos), 2, 128),
        pos,
        previous_slots(n, pos),
        lex,
        torch.arange(n),
        h,
    )
    compact_free = ablated_features(early, lex)
    w = torch.randn(WIDTH, 256)
    w[256:768] = 0
    assert torch.equal(full[:, list(ABLATION)], compact_free[:, list(ABLATION)])
    assert torch.equal(full @ w, compact_free @ w)
    parent = torch.randn(n, 2, 128).bfloat16()
    assert torch.equal(
        predict(parent, full, w, 0.5, h, torch.arange(n)), predict(parent, compact_free, w, 0.5, h, torch.arange(n))
    )
