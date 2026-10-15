import importlib.util
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent

def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

D = load('reconstruction_diagnostic', HERE / 'diagnostic.py')
M = load('reconstruction_frozen_modeling', HERE.parent / 'fact-supervision-candidate-v007/modeling.py')


def model():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                     num_hidden_layers=2, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=16, max_position_embeddings=128)
    return M.FrozenLM(Qwen3ForCausalLM(cfg))


def test_same_call_reinjection_and_independent_cache_ownership():
    lm = model()
    raw, native = D.native_prefix_with_raw(lm, [3, 7, 12, 19])
    rebuilt = lm.cache(raw)
    evidence = D.cache_difference(native, rebuilt)
    assert evidence['all_equal']
    clone = D.independent_cache(native, lm.config)
    for (a, b), (c, d) in zip(D.cache_pairs(native), D.cache_pairs(clone), strict=True):
        assert a.data_ptr() != c.data_ptr() and b.data_ptr() != d.data_ptr()
    lm.forward([5, 11], clone)
    assert native.get_seq_length() == 4 and clone.get_seq_length() == 6
    assert D.cache_difference(native, rebuilt)['all_equal']


def test_four_legs_use_same_forced_history_and_keep_lm_frozen():
    lm = model()
    result, vectors = D.run_comparison(lm, [3, 7, 12, 19], [5, 11], [20, 21])
    assert result['free_generation'] is False and result['scientific_success'] is False
    assert result['forced_history'] == [20, 21]
    assert result['cache_comparisons']['B_C']['all_equal']
    assert result['cache_comparisons']['C_D']['all_equal']
    assert result['forward_lengths']['A_full'] == [6, 1, 1]
    assert result['forward_lengths']['B_prefix'] == [4]
    assert result['forward_lengths']['D_prefix_capture'] == [4]
    for leg in 'BCD':
        assert result['forward_lengths'][leg + '_suffix_and_forced_history'] == [2, 1, 1]
    for leg in 'ABCD':
        assert len(vectors[leg]) == 3
        assert all(v.device.type == 'cpu' and v.ndim == 1 for v in vectors[leg])
        for a, b in zip(vectors['A'], vectors[leg], strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    assert not lm.wrapper.training and not any(p.requires_grad for p in lm.wrapper.parameters())
    repeated, again = D.run_comparison(lm, [3, 7, 12, 19], [5, 11], [20, 21])
    assert repeated['forward_lengths'] == result['forward_lengths']
    for leg in 'ABCD':
        assert all(torch.equal(a, b) for a, b in zip(vectors[leg], again[leg], strict=True))


def test_raw_capture_removes_hooks_when_forward_fails():
    lm = model()
    def fail(*args, **kwargs):
        raise RuntimeError('injected prefix failure')
    lm.forward = fail
    with pytest.raises(RuntimeError, match='injected'):
        D.native_prefix_with_raw(lm, [3, 7])
    assert all(not getattr(layer.self_attn, kind + '_proj')._forward_hooks
               for layer in lm.layers for kind in ['k', 'v'])


def test_cache_geometry_error_is_not_silently_broadcast():
    with pytest.raises(ValueError, match='geometries'):
        D.tensor_difference(torch.ones(3, 2), torch.ones(1, 2))
