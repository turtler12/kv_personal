"""Real upstream CPU backend tests; no weights, network, GPU, or mock cache.

Reference run: Transformers 5.28.0.dev0, commit
4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0, torch 2.7.0, float32/eager.
These tiny randomly initialized text backbones verify native cache handoff,
not released-checkpoint logits, packed weights, vLLM, TP8, or transfer quality.
"""

import copy
import importlib

import pytest
import torch

from scripts.inkling_state_bridge import (
    STATE_NAMES,
    export_state,
    finish_recording,
    logical_visits,
    recorded_states,
    restore_state,
    start_recording,
)


@pytest.fixture(params=["inkling2", "inkling2_loop"])
def model(request):
    family = request.param
    try:
        module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        config_module = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    except ImportError as exc:
        pytest.skip(f"real Inkling runtime unavailable: {exc}")
    prefix = "Inkling2Loop" if family.endswith("loop") else "Inkling2"
    kwargs = dict(vocab_size=32, unpadded_vocab_size=32, hidden_size=16, num_hidden_layers=4,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                  swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=8,
                  sliding_window_size=4, d_rel=2, rel_extent=4, conv_kernel_size=3,
                  n_layers_per_attn_res_block=1, moe_intermediate_size=16,
                  n_routed_experts=2, num_experts_per_tok=1, eos_token_id=2,
                  layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"])
    if family.endswith("loop"):
        kwargs.update(loop_layer_index_start=1, loop_layer_index_end=3, loop_num_passes=3, loop_gate_rank=4)
    config = getattr(config_module, f"{prefix}TextConfig")(**kwargs)
    config._attn_implementation = "eager"
    torch.manual_seed(14)
    return getattr(module, f"{prefix}TextModel")(config).eval()


def run(model, tokens, cache=None, mask=None):
    with torch.no_grad():
        return model(tokens, cache=cache, attention_mask=mask, use_cache=True)


@pytest.mark.parametrize("length", [2, 3, 4, 5, 9])
@pytest.mark.parametrize("tail_length", [1, 2])
def test_native_serialized_handoff_and_uninterrupted_continuation(model, length, tail_length, tmp_path):
    ids = torch.arange(1, length + tail_length + 1).unsqueeze(0)
    # Chunk boundaries also exercise existing convolution history.
    first = run(model, ids[:, :1]).cache
    cache = run(model, ids[:, 1:length], first).cache if length > 1 else first
    snapshot = export_state(cache, model.config)
    path = tmp_path / "state.pt"
    torch.save(snapshot, path)
    restored = restore_state(torch.load(path, weights_only=True), model.config)
    for slot in range(len(cache.layers)):
        assert cache.get_mask_sizes(tail_length, slot) == restored.get_mask_sizes(tail_length, slot)
        assert cache.get_query_offset(slot) == restored.get_query_offset(slot)
        assert restored.layers[slot].keys.data_ptr() != cache.layers[slot].keys.data_ptr()
    expected = run(model, ids[:, length:], cache).last_hidden_state
    actual = run(model, ids[:, length:], restored).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    uninterrupted = run(model, ids).last_hidden_state[:, length:]
    torch.testing.assert_close(actual, uninterrupted, rtol=2e-5, atol=2e-6)
    assert snapshot["prefix_length"] == length
    assert snapshot["layers"][0]["attributes"]["keys"].shape[-2] == min(length, 3)


def test_visit_order_uses_appended_slots(model):
    visits = logical_visits(model.config)
    if model.config.model_type == "inkling2_loop_text":
        assert visits == [(0, 0), (1, 1), (2, 2), (1, 4), (2, 5), (1, 6), (2, 7), (3, 3)]
    else:
        assert visits == [(0, 0), (1, 1), (2, 2), (3, 3)]


@pytest.mark.parametrize("length", [1, 2, 9])
def test_recording_all_six_groups_and_finish_preserves_decode(model, length):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    start_recording(cache)
    ids = torch.arange(1, length + 1).unsqueeze(0)
    run(model, ids[:, :5], cache)
    if length > 5:
        run(model, ids[:, 5:], cache)
    rows = list(recorded_states(cache, model.config))
    assert len(rows) == len(logical_visits(model.config)) * 6
    assert {row[2] for row in rows} == set(STATE_NAMES)
    assert all(row[3].shape[:2] == (1, length) for row in rows)
    snapshot = export_state(cache, model.config)
    restored = restore_state(snapshot, model.config)
    finish_recording(cache)
    finish_recording(restored)
    assert cache.layers[0].keys.shape[-2] == min(length, 3)
    assert cache.layers[0].conv_states[0].shape[-1] == 3
    export_state(restored, model.config)  # cleanup returns a complete native working state
    result = run(model, torch.tensor([[length + 1]]), restored).last_hidden_state
    expected = run(model, torch.tensor([[length + 1]]), cache).last_hidden_state
    native = run(model, torch.arange(1, length + 2).unsqueeze(0)).last_hidden_state[:, -1:]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(result, native, rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="before the first"):
        start_recording(cache)
    with pytest.raises(ValueError, match="not enabled"):
        list(recorded_states(cache, model.config))


def test_padding_mask_survives_handoff(model):
    ids = torch.tensor([[0, 0, 1, 2, 3], [1, 2, 3, 4, 5]])
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    cache = run(model, ids, mask=mask).cache
    snapshot = export_state(cache, model.config, attention_mask=mask)
    restored = restore_state(snapshot, model.config)
    full_mask = torch.cat((snapshot["attention_mask"], torch.ones(2, 1, dtype=torch.long)), dim=1)
    expected = run(model, torch.tensor([[6], [6]]), cache, full_mask).last_hidden_state
    actual = run(model, torch.tensor([[6], [6]]), restored, full_mask).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_incompatible_or_incomplete_snapshots_are_rejected(model):
    snapshot = export_state(run(model, torch.tensor([[1, 2, 3]])).cache, model.config)
    for field, value, message in [("source", {}, "source mismatch"),
                                  ("config_sha256", "wrong", "config mismatch"),
                                  ("visits", [], "visit mapping"),
                                  ("prefix_length", 9, "prefix length")]:
        damaged = dict(snapshot, **{field: value})
        with pytest.raises(ValueError, match=message):
            restore_state(damaged, model.config)
    damaged = copy.deepcopy(snapshot)
    damaged["layers"][0]["attributes"]["cumulative_length_linear"] += 1
    with pytest.raises(ValueError, match="position counters"):
        restore_state(damaged, model.config)


@pytest.mark.parametrize("group", STATE_NAMES)
def test_decode_consumes_every_state_group(model, group):
    cache = run(model, torch.tensor([[1, 2, 3, 4, 5]])).cache
    snapshot = export_state(cache, model.config)
    baseline = run(model, torch.tensor([[6]]), restore_state(snapshot, model.config)).last_hidden_state
    changed = copy.deepcopy(snapshot)
    # All visits are perturbed to avoid a zero initialization hiding an individual path.
    for saved in changed["layers"]:
        fields = saved["attributes"]
        if group in ("cached_k", "cached_v"):
            fields["keys" if group == "cached_k" else "values"].add_(10)
        else:
            fields["conv_states"][STATE_NAMES.index(group) - 2].add_(10)
    result = run(model, torch.tensor([[6]]), restore_state(changed, model.config)).last_hidden_state
    assert not torch.allclose(result, baseline, rtol=1e-5, atol=1e-7)
