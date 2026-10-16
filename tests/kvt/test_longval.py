"""tools/why_round3.py longval core (CPU, tiny Qwen3): the chunked backbone path equals the full-logits forward, the
student path on a cache of the prompt equals the native model (KL 0) -- the fit's positions [split, len)."""

import importlib
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools"))


def test_longval_hidden_and_metrics_match_full_forward():
    pytest.importorskip("transformers")
    W = importlib.import_module("why_round3")
    h = importlib.import_module("test_distill_memory")
    model = h._model(3, seed=1, hidden=48)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, h.VOCAB, (40,), generator=g).tolist()
    split = 25
    th = W._hidden(model, ids, None, split)
    nxt = torch.tensor(ids[split + 1:] + [-1])
    with torch.no_grad():
        ref = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, split:].float(), -1)
        pre = model(input_ids=torch.tensor([ids[:split]]), use_cache=True).past_key_values
    legacy = [(l.keys, l.values) for l in pre.layers] if hasattr(pre, "layers") else list(pre.to_legacy_cache())
    sh = W._hidden(model, ids, legacy, split)
    kl, ns, nt = W._kl_nll(model, th, sh, nxt, chunk=6)
    want = -ref[:-1].gather(-1, torch.tensor(ids[split + 1:])[:, None])[:, 0]
    assert kl.shape == (len(ids) - split,) and abs(kl).max() < 1e-4  # same cache -> same distribution
    assert torch.allclose(torch.tensor(nt[:-1]), want, atol=1e-4) and torch.isnan(torch.tensor(nt[-1]))
    assert torch.allclose(torch.tensor(ns[:-1]), want, atol=1e-4)
