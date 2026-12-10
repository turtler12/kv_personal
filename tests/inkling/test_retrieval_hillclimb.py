import pytest
import torch

from kvt_vllm.inkling_retrieval_probe import select_positions, swap_kind
from kvt_vllm.inkling_shared_global_mapper import predict
from scripts.inkling_overnight_evaluate import evaluate, receipts
from scripts.inkling_retrieval_panel import correct
from scripts.inkling_shared_global_fit import ORDER, SharedCorrection


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("native_all", 288),
        ("mapped", 0),
        ("native_gk", 8),
        ("native_gv", 8),
        ("native_gkv", 16),
        ("native_local", 80),
        ("native_conv", 192),
        ("native_local_conv", 272),
    ],
)
def test_state_swaps_change_only_intended_groups(arm, expected):
    groups = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
    assert sum(swap_kind(v, g, arm) for v in range(48) for g in groups) == expected


def test_training_sampling_handles_answer_in_native_suffix():
    positions = select_positions(128, [140, 145], 8)
    assert positions.tolist() == sorted(set(positions.tolist()))
    assert positions[0] == 0 and positions[-1] == 127
    assert not correct("135790 or 864209", "135790")
    assert correct("The final answer is 135790.", "135790")


def test_zero_residual_keeps_ridge_and_kv_share_the_input():
    g, r, d = len(ORDER), 3, 9
    model = SharedCorrection(5, 7, g, r)
    x = torch.randn(4, 5)
    loc, inv = torch.zeros(5), torch.ones(5)
    basis = torch.randn(g, d, r)
    scale = torch.ones(1, g, 1)
    assert torch.equal(predict(x, model, loc, inv, basis, scale), torch.zeros(4, g, d))
    with torch.no_grad():
        model.readout.weight.fill_(0.2)
    pred = predict(x, model, loc, inv, basis, scale)
    assert pred.shape == (4, g, d) and (pred[:, ::2] != 0).any() and (pred[:, 1::2] != 0).any()


def test_evaluator_rejects_partial_work_and_duplicate_rank(tmp_path):
    assert not evaluate(tmp_path)["passed"]
    rank = dict(rank=0, prefill_complete=True, native_tokens_observed=4, native_tokens_expected=4, prefix_length=16)
    with pytest.raises(ValueError, match="incomplete TP8"):
        receipts([rank] * 8)


def test_temporal_encoder_uses_exact_bounded_causal_history():
    from scripts.inkling_temporal_global import TemporalGlobal

    torch.manual_seed(112)
    m = TemporalGlobal(8, 5, torch.zeros(8), torch.ones(8), torch.ones(8, 8, 2))
    x = torch.randn(73, 8)
    full = m.encode(x)
    torch.testing.assert_close(full[40:60], m.encode(x[19:60])[21:])
    changed = x.clone()
    changed[60:] += 500
    torch.testing.assert_close(full[:60], m.encode(changed)[:60])


def test_postcorrection_publication_is_atomic_for_consumers():
    from types import SimpleNamespace

    from kvt_vllm.inkling_shared_global_mapper import delay_publication

    seen = []
    arena = SimpleNamespace(config={"target": {"identity": {"world": 2}}}, publish=lambda *args: seen.append(args))
    with pytest.raises(ValueError, match="failure"), delay_publication(arena, "r"):
        arena.publish("target", 0, "r")
        raise ValueError("failure")
    assert not seen
    with delay_publication(arena, "r"):
        for rank in range(2):
            arena.publish("target", rank, "r")
        assert not seen
    assert seen == [("target", 0, "r"), ("target", 1, "r")]


def test_measured_suffix_remains_exact_under_prefix_perturbation():
    import math

    from scripts.inkling_query_grounded_fit import attention
    from scripts.inkling_student_readout import combined

    torch.manual_seed(121)
    n, lo, end, d = 35, 3, 28, 8
    q = torch.randn(4, 3, d)
    y = torch.randn(n, 2, d)
    b = torch.randn(4, 3, n)
    sink = torch.randn(4, 3)
    _, expected = attention(q, y[:, 0], y[:, 1], b, sink)
    lse = (torch.einsum("qhd,td->qht", q, y[:, 0]) / math.sqrt(d) + b).logsumexp(-1)
    student = dict(lse=lse, sinks=sink, target=expected)
    delta = y[:end].clone()
    delta[lo:end] += torch.randn_like(delta[lo:end]) * 0.15
    _, combined_out = combined(student, slice(None), y[:end], delta, b, q, lo, end)
    perturbed = torch.cat([y[:lo], delta[lo:end], y[end:]])
    _, fresh = attention(q, perturbed[:, 0], perturbed[:, 1], b, sink)
    torch.testing.assert_close(combined_out, fresh, atol=1e-6, rtol=1e-5)


def test_associative_prefix_matches_scalar_recurrence_across_arbitrary_splits():
    from scripts.inkling_associative_global import attend

    torch.manual_seed(441)
    n, d, h = 187, 4, 3
    q, k = [torch.randn(n, h, d, dtype=torch.double) for _ in range(2)]
    v = torch.randn(n, h, 5, dtype=torch.double)
    decay = torch.tensor([1.0, 0.999, 0.94], dtype=torch.double)
    initial = torch.randn(h, d, 5, dtype=torch.double)
    state = initial.clone()
    expected = []
    for qi, ki, vi in zip(q, k, v, strict=True):
        state = decay[:, None, None] * state + ki[:, :, None] * vi[:, None, :]
        expected.append(torch.einsum("hd,hdv->hv", qi, state))
    first, half = attend(q[:83], k[:83], v[:83], initial, decay)
    second, final = attend(q[83:], k[83:], v[83:], half, decay)
    torch.testing.assert_close(torch.cat([first, second]), torch.stack(expected), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(final, state, rtol=1e-10, atol=1e-10)


def test_streamed_associative_encoder_matches_full_and_preserves_temporal_initialization():
    from scripts.inkling_associative_global import AssociativeGlobal
    from scripts.inkling_temporal_global import TemporalGlobal

    torch.manual_seed(1242)
    args = (11, 8, torch.zeros(11), torch.ones(11), torch.ones(8, 8, 2))
    initial = TemporalGlobal(*args)
    model = AssociativeGlobal(*args)
    model.load_initial(initial.state_dict())
    x = torch.randn(303, 11)
    with torch.no_grad():
        torch.testing.assert_close(model.encode(x), initial.encode(x))
        model.assoc_out.weight.normal_(std=0.25)
        whole = model.encode(x)
        state, chunks = None, []
        for lo, hi in ((0, 3), (3, 67), (67, 174), (174, 303)):
            start = max(0, lo - 21)
            h, state = model.stream(x[start:hi], lo - start, state)
            chunks.append(h)
        torch.testing.assert_close(torch.cat(chunks), whole, rtol=2e-5, atol=2e-6)


def test_sparse_generic_training_treats_each_row_as_an_isolated_position():
    from scripts.inkling_anchor_associative_fit import AnchorMemory

    torch.manual_seed(16)
    model = AnchorMemory(7, 9, torch.zeros(7), torch.ones(7), torch.ones(8, 8, 2))
    with torch.no_grad():
        model.assoc_out.weight.normal_()
        rows = torch.randn(13, 7)
        torch.testing.assert_close(
            model.isolated(rows), torch.cat([model.encode(x[None]) for x in rows]), rtol=1e-5, atol=3e-6
        )


def test_lexical_neighborhood_keeps_original_positions_and_zeroes_absent_history():
    from scripts.inkling_lexical_global_fit import lexical_features

    table = torch.arange(18).reshape(6, 3).float()
    ids = torch.tensor([1, 4, 3, 0, 5])
    pos = torch.tensor([0, 3])
    result = lexical_features(table, ids, pos, [0, 1, 3]).reshape(2, 3, 3)
    assert torch.equal(result[0, 0], table[1]) and torch.count_nonzero(result[0, 1:]) == 0
    assert torch.equal(result[1], table[torch.tensor([0, 3, 1])])


def test_readout_moments_recover_weighted_residual_after_sink_and_prefix_mask():
    import torch

    from scripts.inkling_fold_readout_calibration import error_at, fit_residual, moments

    g = torch.Generator().manual_seed(53)
    p = torch.rand(16, 4, 11, generator=g).softmax(-1)
    value = torch.randn(11, 5, generator=g)
    transformed = torch.randn(5, 5, generator=g)
    bias = torch.randn(5, generator=g)
    prefix = p[..., 2:7]
    design = torch.cat([prefix @ value[2:7], prefix.sum(-1, keepdim=True)], -1)
    target = p @ value + design @ torch.cat([transformed, bias[None]], 0)
    residual = target - p @ value
    stats = moments(design, residual, target)
    delta = fit_residual(*stats[:2], 1e-9)
    assert abs(error_at(stats, delta)) < 1e-8
    assert torch.allclose(design.double() @ delta, residual.double(), atol=2e-5)
