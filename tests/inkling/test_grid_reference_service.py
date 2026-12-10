from types import SimpleNamespace

import pytest

from kvt_vllm.inkling_grid_reference_service import Worker


def worker(reference=False):
    steps = [
        dict(
            original_start=0,
            tokens=8192,
            visits=6,
            cache_only_final_attention=not reference,
            native_final_attention_queries=8192 if reference else 0,
        ),
        dict(
            original_start=8192,
            tokens=1,
            visits=6,
            cache_only_final_attention=not reference,
            native_final_attention_queries=1 if reference else 0,
        ),
    ]
    return SimpleNamespace(depth_steps=steps, terminal_length=8193, local_tail_active=True)


@pytest.mark.parametrize("reference", [False, True])
def test_raw_contract_covers_final_single_token_and_declares_unavailable_states(reference):
    w = worker(reference)
    result = Worker.inkling_grid_raw_end(w, reference)
    assert result["prefix_tokens"] == 8193
    assert result["post_attention_convolutions_available"] == reference
    assert result["retained_groups"] == ["5.cached_k", "5.cached_v", "paired_normalized_embeddings"]
    assert not w.local_tail_active


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("original_start", 8191),
        ("visits", 48),
        ("cache_only_final_attention", False),
        ("native_final_attention_queries", 1),
        ("tokens", 2),
    ],
)
def test_raw_contract_rejects_missing_positions_or_unplanned_attention(field, wrong):
    w = worker()
    w.depth_steps[-1][field] = wrong
    with pytest.raises(ValueError):
        Worker.inkling_grid_raw_end(w, False)


def test_raw_begin_starts_at_original_zero_instead_of_a_bounded_tail():
    w = SimpleNamespace(inkling_local_tail_begin=lambda n, c: None)
    Worker.inkling_grid_raw_begin(w, 65535, 8192, False)
    assert w.terminal_seen == 0 and w.terminal_full_start == 65535
    assert w.terminal_enabled and w.local_tail_active
