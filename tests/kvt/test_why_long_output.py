"""tools/why_long_output.py: copy flags, onset, and the attention recomputation (CPU exactness on a tiny Qwen3)."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import why_long_output as W  # noqa: E402


def test_copy_flags():
    #        context (split=6)   | question+output
    ids = [1, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4, 7, 1, 2, 3, 4]
    fl = W.copy_flags(ids, 6, 6, alt=[0] * 10)
    # positions 6..15; full windows start at t = 9
    assert fl["ctx"] == [False, False, False, False, True, False, False, False, False, False]
    # 1 2 3 4 at t=15 was already produced (t=10) -> self copy, not context copy
    assert fl["self"][15 - 6] and not fl["ctx"][15 - 6]
    assert fl["lookup"][10 - 6]  # preceding 3-gram (1 2 3) occurs in the context
    assert not any(fl["alt_ctx"])
    fl2 = W.copy_flags(ids, 6, 9, alt=[4] * 7)
    assert fl2["alt_ctx"][10 - 9]  # token 4 after (1 2 3) would be a context copy
    assert len(fl2["ctx"]) == len(ids) - 9


def test_onset():
    assert W.onset([0.5, 0.2, 0.004, 0.001], 0.01) == 2
    assert W.onset([0.5, 0.2], 0.01) == -1


def _model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    cfg._attn_implementation = "eager"
    return Qwen3ForCausalLM(cfg).eval()


def test_recomputed_attention_matches_model():
    model = _model()
    ids = list(torch.randint(0, 97, (40,)).tolist())
    split = 25
    qpos = torch.arange(30, 40)
    with torch.no_grad():
        logits, cache, cap = W.run_full(model, ids, 15, cap=((0, 2), qpos, 0))
        for l in (0, 2):
            q = W.queries(model.model.layers[l].self_attn, cap[l]["h"], cap[l]["cos"], cap[l]["sin"])
            p, o = W.attend(q, cache[l][0][0], cache[l][1][0], qpos)
            assert torch.allclose(o, cap[l]["o"], atol=1e-5)
            assert torch.allclose(p.sum(-1), torch.ones(10, 4), atol=1e-5)
            assert float(p[0, :, 31:].abs().max()) == 0.0  # causal
        # the split path (prefix cache + tail decode) captures the same rows
        pre = [(k[:, :, :split], v[:, :, :split]) for k, v in cache]
        _, cache2, cap2 = W.run_tail(model, ids[split:], pre, cap=((0, 2), qpos, split))
        for l in (0, 2):
            assert torch.allclose(cap2[l]["o"], cap[l]["o"], atol=1e-5)
            assert torch.allclose(cache2[l][0], cache[l][0], atol=1e-5)
        # compare_attn of identical attention: JS 0, top-8 overlap 1, error 0; logit error 0 for dK = 0
        q = W.queries(model.model.layers[0].self_attn, cap[0]["h"], cap[0]["cos"], cap[0]["sin"])
        p, o = W.attend(q, cache[0][0][0], cache[0][1][0], qpos)
        r = W.compare_attn(p, o, p, o, split)
        assert float(r["js"].abs().max()) < 1e-6 and float(r["top8"].min()) == 1.0 and float(r["out_err"].max()) == 0
        e = W.logit_error(q, torch.zeros_like(cache[0][0][0][:, :split]), p, split)
        assert float(e["dlogit_wrms"].max()) == 0.0
        # a perturbed context key changes the logits by exactly q.dk / sqrt(d)
        dK = 0.1 * torch.randn_like(cache[0][0][0][:, :split])
        K2 = torch.cat([cache[0][0][0][:, :split] + dK, cache[0][0][0][:, split:]], dim=1)
        e = W.logit_error(q, dK, p, split)
        s1 = torch.einsum("nkgd,ktd->nkgt", q.view(10, 2, 2, 16), cache[0][0][0][:, :split]) / 4
        s2 = torch.einsum("nkgd,ktd->nkgt", q.view(10, 2, 2, 16), K2[:, :split]) / 4
        ref = (s2 - s1).reshape(10, 4, split).square().mean(-1).sqrt().mean(-1)
        assert torch.allclose(e["dlogit_rms"], ref, atol=1e-5)


def test_token_metrics_zero_for_identical():
    t = torch.randn(5, 11)
    tl = torch.log_softmax(t, -1)
    r = W.token_metrics(tl, t, torch.tensor([0, 1, 2, 3, 4]))
    assert float(r["kl"].abs().max()) < 1e-6 and bool(r["top1"].all())


def test_kv_metrics_floors():
    N = torch.randn(2, 50, 8) + 3.0  # a large common direction: raw cosine is high even for the mean predictor
    r = W.kv_metrics(N.clone(), N)
    assert torch.allclose(r["r2"], torch.ones(2)) and torch.allclose(r["ccos"], torch.ones(2))
    assert float(r["rel"].abs().max()) == 0.0
    mean = N.mean(1, keepdim=True).expand_as(N)
    r = W.kv_metrics(mean, N)
    assert torch.allclose(r["r2"], torch.zeros(2), atol=1e-5)
    assert float(r["cos"].min()) > 0.8  # high raw cosine of a trivial predictor
    shuf = N[:, torch.randperm(50)]
    assert float(W.kv_metrics(shuf, N)["r2"].max()) < 0.0
