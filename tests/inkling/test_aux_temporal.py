import torch

from scripts.inkling_temporal_global import TemporalGlobal


def test_aux_temporal_is_causal_and_chunk_context_is_sufficient():
    torch.manual_seed(8)
    model = TemporalGlobal(8, 12, torch.zeros(8), torch.ones(8), torch.ones(8, 8, 2))
    x = torch.randn(80, 8)
    full = model.encode(x)
    changed = x.clone()
    changed[50:] += 50
    assert torch.equal(full[:50], model.encode(changed)[:50])
    start, stop = 41, 73
    chunked = model.encode(x[start - 21 : stop])[21:]
    torch.testing.assert_close(chunked, full[start:stop], atol=1e-6, rtol=1e-6)
