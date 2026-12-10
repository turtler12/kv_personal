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


def test_correction_preserves_native_opening_and_every_unmodified_group(monkeypatch):
    from kvt_vllm.inkling_grid_reference import copy_and_correct

    class Arena:
        def __init__(self):
            self.buffers = {}
            self.claims = []
            for rank in range(8):
                self.buffers[f"source/{rank}"] = torch.randn(8 * 2 * 9 * 128 + 17).bfloat16()
                self.buffers[f"target/{rank}"] = torch.full_like(self.buffers[f"source/{rank}"], float("nan"))

        def ready(self, role, rank):
            assert role == "source"

        def claim(self, role, rank):
            assert role == "target" and rank not in self.claims
            self.claims.append(rank)

        def local_buffer(self, key):
            return self.buffers[key]

        def tensor(self, key):
            role, rank, visit, state = key.split("/")
            bank = (int(visit) - 5) // 6
            offset = (bank * 2 + (state == "cached_v")) * 9 * 128
            return self.buffers[f"{role}/{rank}"][offset : offset + 9 * 128].reshape(9, 128)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: None)
    arena = Arena()
    w = {name: torch.zeros(64, 385, 128) for name in ("key", "value")}
    w["value"][0, -1] = 1
    pos = torch.tensor([0, *range(57, 65)])
    result = copy_and_correct(arena, torch.randn(65, 64).bfloat16(), pos, 1, w)
    assert result["native_state_tensors"] == 2304 and arena.claims == list(range(8))
    for rank in range(8):
        expected = arena.buffers[f"source/{rank}"].clone()
        if rank == 0:
            values = expected[9 * 128 : 2 * 9 * 128].view(9, 128)
            values[1:] = (values[1:].float() + 1).bfloat16()
        assert torch.equal(arena.buffers[f"target/{rank}"], expected)
