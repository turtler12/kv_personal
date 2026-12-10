import torch

from kvt_vllm.inkling_grid_projection_student import WINDOWS, entries, from_entries, history


def test_lookup_matches_direct_embedding_and_never_reads_future():
    g = torch.Generator().manual_seed(4)
    vocab = torch.randn(32, 8, generator=g).bfloat16()
    ids = torch.randint(0, 32, (283,), generator=g)
    w = {k: torch.randn(8, 64, generator=g).bfloat16() for k in ("current", "previous", "probe")}
    w["history"] = torch.randn(256, 64, generator=g).bfloat16()
    w["bias"] = torch.randn(64, generator=g).bfloat16()
    direct = from_entries(entries(vocab[ids], w), w)
    table = entries(vocab, w)
    assert torch.equal(direct, from_entries(table[ids], w))
    assert torch.equal(direct[:37], from_entries(table[ids[:37]], w))
    probe = table[ids, -64:]
    h = history(probe)
    assert torch.equal(h[0], torch.zeros_like(h[0]))
    for i, window in enumerate(WINDOWS):
        assert torch.allclose(h[-1, 64 * i : 64 * (i + 1)], probe[-1 - window : -1].float().mean(0), atol=1e-5)
