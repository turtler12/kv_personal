"""kvt_vllm/decode.py helpers (CPU, no vllm needed): sampling kwargs from a request line (no top-k cut at the vocab,
kvt's stop ids only, the tokenizer EOS ignored), connector params and the injected + cached == n_ctx check."""

from __future__ import annotations

import json

from kvt_vllm.decode import check_injections, sampling_kw, transfer_params


def _q(**kw):  # noqa: ANN003, ANN202
    q = {"row_id": "it1|first", "digest": "d", "prompt_ids": [1, 2, 3], "n_ctx": 2, "kv": "kv/a.safetensors",
         "max_new": 4096, "seed": 123, "stop_ids": [5, 9],
         "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 154880, "min_p": 0.0, "presence_penalty": 0.0}}
    q.update(kw)
    return q


def test_sampling_kw() -> None:
    kw = sampling_kw(_q(), 154880)
    assert kw["top_k"] == 0 and kw["top_p"] == 0.95 and kw["temperature"] == 1.0 and kw["seed"] == 123
    assert kw["stop_token_ids"] == [5, 9] and kw["ignore_eos"] and kw["max_tokens"] == 4096
    assert not kw["skip_special_tokens"]
    q = _q()
    q["sampling"]["top_k"] = 20
    assert sampling_kw(q, 154880)["top_k"] == 20
    assert sampling_kw(_q(sampling=None), 10)["temperature"] == 0.0


def test_transfer_params_and_injection_check(tmp_path) -> None:  # noqa: ANN001
    p = transfer_params(_q(), tmp_path)
    assert p == {"kvt_kv": str((tmp_path / "kv/a.safetensors").resolve()), "kvt_n_ctx": 2, "kvt_row": "it1|first"}
    assert transfer_params(_q(kv=None), tmp_path) is None
    log = tmp_path / "c.jsonl"
    reqs = [_q(), _q(row_id="it2|first"), _q(row_id="it3|first", kv=None)]
    log.write_text(json.dumps({"row": "it1|first", "local": 0, "injected": 2, "n_ctx": 2}) + "\n"
                   + json.dumps({"row": "it2|first", "local": 0, "injected": 1, "n_ctx": 2}) + "\n")
    assert check_injections(reqs, log) == ["it2|first"]
    assert check_injections(reqs[:1], tmp_path / "none.jsonl") == ["it1|first"]


def test_coarse_kl_is_a_lower_bound() -> None:
    import torch

    from kvt_vllm.gates.vllm_gates import coarse_kl

    g = torch.Generator().manual_seed(0)
    p = torch.log_softmax(torch.randn(6, 50, generator=g) * 2, -1)
    q = torch.log_softmax(torch.randn(6, 50, generator=g) * 2, -1)
    top = p.topk(5, -1)
    full = (p.exp() * (p - q)).sum(-1)
    est = coarse_kl(top.indices, top.values, q)
    assert torch.all(est <= full + 1e-6) and torch.all(est >= -1e-6)
    assert torch.allclose(coarse_kl(top.indices, top.values, p), torch.zeros(6), atol=1e-6)
