"""The query-chunked DSA indexer selects the same top-k tokens as the HF indexer, with and without indexer keys
already in the cache."""

from __future__ import annotations

import pytest
import torch

from kvt.models import mla_dsa
from tests.rope_audit.test_rope_audit import make_model


class _Keys:
    """A cache that holds ``prefix`` indexer keys ahead of the new ones."""

    def __init__(self, prefix: torch.Tensor) -> None:
        self.prefix = prefix

    def update_indexer(self, k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return torch.cat([self.prefix, k], dim=1)


@pytest.mark.parametrize("prefix", [0, 7])
@pytest.mark.parametrize("chunk_bytes", [1, 3 * 4 * 4 * 23])   # one query per chunk; a few queries per chunk
def test_chunked_indexer_selects_the_hf_top_k(monkeypatch: pytest.MonkeyPatch, prefix: int, chunk_bytes: int) -> None:
    model = make_model("glm_moe_dsa", layers=3)
    ix = model.model.layers[0].self_attn.indexer
    ix.index_topk = 5
    s, t = 16, 16 + prefix
    g = torch.Generator().manual_seed(prefix)
    hidden = torch.randn(1, s, model.config.hidden_size, generator=g)
    q_resid = torch.randn(1, s, model.config.q_lora_rank, generator=g)
    pos = torch.arange(prefix, t)[None]
    rope = model.model.rotary_emb(hidden, pos)
    mask = torch.arange(t)[None, None, :] <= pos[:, :, None]                       # [1, S, T] causal
    cache = _Keys(torch.randn(1, prefix, ix.head_dim, generator=g)) if prefix else None
    want = type(ix).forward(ix, hidden, q_resid, rope, mask, pos, past_key_values=cache)
    monkeypatch.setattr(mla_dsa, "INDEXER_CHUNK_BYTES", chunk_bytes)
    got = mla_dsa._chunked_indexer(ix)(hidden, q_resid, rope, mask, pos, past_key_values=cache)
    assert got.dtype == want.dtype and got.shape == want.shape == (1, s, 5)
    assert torch.equal(got.sort(-1).values, want.sort(-1).values)
