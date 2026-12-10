import pytest

from scripts.inkling_grid_inplace_timing import candidate_recipe, projection_kind


def test_provenance_distinguishes_donor_projection_and_receiver_math():
    recipes = {candidate_recipe("same-weights", "mini6", math, projection, "same-code")
               for math in ("cpu", "gpu") for projection in ("gpu", "cpu-streamed")}
    assert len(recipes) == 4
    assert candidate_recipe("same-weights", "distilled", "cpu", "gpu", "same-code") not in recipes
    assert candidate_recipe("new-weights", "mini6", "cpu", "cpu-streamed", "same-code") not in recipes
    assert candidate_recipe("same-weights", "mini6", "cpu", "cpu-streamed", "new-code") not in recipes


def test_cpu_streamed_requires_true_mini_and_distilled_label_is_explicit():
    assert projection_kind("distilled", "gpu") == "distilled-vocabulary"
    assert projection_kind("mini6", "cpu-streamed") == "cpu-streamed"
    with pytest.raises(ValueError, match="actual Mini"):
        projection_kind("distilled", "cpu-streamed")


def test_static_table_paired_features_preserve_projection_input_and_chunk_boundaries():
    import torch

    from kvt_vllm.inkling_embedding_table import BoundEmbeddingFeatures
    from kvt_vllm.inkling_transfer import digest
    torch.manual_seed(8)
    ids = [0, 31, 1, 30] * 257
    table = torch.randn(32, 2304).bfloat16()
    bound = BoundEmbeddingFeatures(table, torch.tensor(ids), digest(ids), "model")
    captured = torch.zeros(len(ids), 2, 2304, dtype=torch.bfloat16)
    captured[:, 0] = table[ids]
    captured[1:, 1] = table[ids[:-1]]
    kv = torch.randn(len(ids), 2048).bfloat16()
    projection = torch.randn(6656, 64).bfloat16()
    for start in range(0, len(ids), 512):
        end = min(start + 512, len(ids))
        actual = torch.cat([kv[start:end], bound.rows(start, end).flatten(1)], 1)
        expected = torch.cat([kv[start:end], captured[start:end].flatten(1)], 1)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.equal((actual @ projection).view(torch.int16), (expected @ projection).view(torch.int16))
