import torch

from kvt_vllm.inkling_grid_expand import expand_envelope, grouped_position_bias
from kvt_vllm.inkling_transfer import digest


def test_slot_bias_matches_exact_repeated_keys_and_values_with_sink():
    rng = torch.Generator().manual_seed(31)
    group = torch.tensor([0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3])
    slots = 4
    suffix = 3
    heads = 2
    base = torch.randn(heads, slots + suffix, generator=rng)
    vals = torch.randn(slots + suffix, 9, generator=rng)
    ex = torch.cat([group, torch.arange(slots, slots + suffix)])
    bias = torch.randn(heads, len(ex), generator=rng)
    bias[0, -1] = -torch.inf
    sinks = torch.randn(heads, 1, generator=rng)
    large = torch.cat([base[:, ex] + bias, sinks], 1).softmax(-1)[:, :-1] @ vals[ex]
    small = torch.cat([base + grouped_position_bias(bias, group, slots), sinks], 1).softmax(-1)[:, :-1] @ vals
    assert torch.allclose(large, small, atol=3e-6)


def test_expanded_local_and_global_state_lengths_without_expanding_native_convolution():
    orig = list(range(16))
    short = [0, 4, 12, 15]
    ix = torch.arange(16) // 4
    specs = [{"window": None, "kernel_size": 3}, {"window": 3, "kernel_size": 3}]

    def state(start):
        k = torch.arange(start, 4)
        return dict(kv_start=start, conv_start=2, groups=dict(cached_k=k, cached_v=k + 10, conv_k=k[:2]))

    states = [state(0), state(2)]
    env = dict(identity={}, prefix_sha256=digest(short), snapshot=dict(prefix_length=4, signature=specs, states=states))
    out = expand_envelope(env, orig, short, ix, "lift")
    s = out["snapshot"]["states"]
    assert out["prefix_sha256"] == digest(orig) and out["snapshot"]["prefix_length"] == 16
    assert s[0]["groups"]["cached_k"].tolist() == ix.tolist()
    assert s[1]["kv_start"] == 14 and s[1]["groups"]["cached_k"].tolist() == [3, 3]
    assert s[1]["conv_start"] == 14 and s[1]["groups"]["conv_k"] is states[1]["groups"]["conv_k"]


def test_subslots_preserve_original_order_and_handle_short_terminal_group():
    from kvt_vllm.inkling_grid_expand import subslots

    g = torch.tensor([0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3])
    v, own, ends = subslots(g, 2, 4)
    assert v.tolist() == [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8]
    assert torch.equal(own[v], g)
    assert ends.tolist() == [0, 1, 3, 5, 7, 9, 10, 11, 12]
