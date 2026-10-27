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
    tag = f"{tmp_path.name}/it1|first"
    assert p == {"kvt_kv": str((tmp_path / "kv/a.safetensors").resolve()), "kvt_n_ctx": 2, "kvt_row": tag}
    assert transfer_params(_q(kv=None), tmp_path) is None
    log = tmp_path / "c.jsonl"
    reqs = [_q(), _q(row_id="it2|first"), _q(row_id="it3|first", kv=None)]
    log.write_text(json.dumps({"row": tag, "local": 0, "injected": 2, "n_ctx": 2}) + "\n"
                   + json.dumps({"row": f"{tmp_path.name}/it2|first", "local": 0, "injected": 1, "n_ctx": 2}) + "\n"
                   + json.dumps({"row": "other/it2|first", "local": 0, "injected": 2, "n_ctx": 2}) + "\n")
    assert check_injections(reqs, log, tmp_path) == ["it2|first"]   # another dir's record does not count
    assert check_injections(reqs[:1], tmp_path / "none.jsonl", tmp_path) == ["it1|first"]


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


def test_gate_compare_on_synthetic_arms(tmp_path) -> None:  # noqa: ANN001
    import torch

    from kvt_vllm import layout as L
    from kvt_vllm.gates.vllm_gates import compare, compare_files

    K, V = 8, 30
    g = torch.Generator().manual_seed(1)
    full = torch.log_softmax(torch.randn(K, V, generator=g), -1)
    forced = full.argmax(1)
    top = full.topk(20, -1)
    arm = {"r": {"forced": full.gather(1, forced[:, None])[:, 0], "top_ids": top.indices, "top_logp": top.values}}
    for name in ("vllm_native", "vllm_inj_native", "vllm_inj_map"):
        torch.save(arm, tmp_path / f"{name}.pt")
    for name in ("map", "native"):
        torch.save({"r": full.half()}, tmp_path / f"kvt_{name}.pt")
    (tmp_path / "forced.json").write_text(json.dumps({"r": forced.tolist()}))
    out = compare(tmp_path)
    m = out["mean"]
    assert m["b_top1_agree"] == 1.0 and m["b_mean_abs_dlogp"] == 0.0 and m["c_top1_vllm_map_vs_kvt_map"] == 1.0
    assert abs(m["c_kl_vllm_map_vs_kvt_map"]) < 1e-2 and all(out["verdicts"].values())
    lat, kpe, ix = torch.randn(2, 5, 4).bfloat16(), torch.randn(2, 5, 2).bfloat16(), torch.randn(1, 5, 128).bfloat16()
    L.save_kv(tmp_path / "a.safetensors", lat, kpe, ix, index_layers=(1,))
    f = L.KvFile(tmp_path / "a.safetensors")
    r = compare_files(f, f, 5)
    assert r["latent_worst"] == r["k_pe_worst"] == r["index_worst"] == 0.0
