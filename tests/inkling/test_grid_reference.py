import torch

from kvt_vllm.inkling_grid_projection_student import entries, from_entries
from kvt_vllm.inkling_grid_reference import compact_ids, distilled_features, project_columns, vocabulary_entries


def test_compact_preserves_suffix_and_original_anchor_order():
    ids = list(range(180))
    result, pos = compact_ids(ids, 150, 12)
    assert pos.tolist() == list(range(12)) + list(range(68, 76)) + list(range(132, 140))
    assert result == pos.tolist() + ids[150:]


def test_projection_uses_reference_chunk_boundaries():
    torch.manual_seed(1)
    cols = [torch.randn(1025, 3).bfloat16(), torch.randn(1025, 5).bfloat16()]
    projection = torch.randn(8, 64).bfloat16()
    expected = torch.cat([torch.cat([x[i : i + 512] for x in cols], 1) @ projection for i in range(0, 1025, 512)])
    assert torch.equal(project_columns(cols, projection), expected)


def test_vocabulary_lookup_preserves_all_causal_features():
    torch.manual_seed(2)
    table = torch.randn(513, 8).bfloat16()
    w = {k: torch.randn(8, 64).bfloat16() for k in ("current", "previous", "probe")}
    w.update(history=torch.randn(256, 64).bfloat16(), bias=torch.randn(64).bfloat16())
    ids = [2, 8, 512, 2, 18] * 31
    precomputed = vocabulary_entries(table, w)
    assert torch.equal(precomputed[ids], entries(table[ids], w))
    assert torch.equal(distilled_features(precomputed, ids, w), from_entries(entries(table[ids], w), w))
