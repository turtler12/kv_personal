from types import SimpleNamespace

from kvt_vllm.inkling_content_logit import QUOTAS, content_terminals, select_rows


def test_selection_is_fixed_by_split_family_and_uid_not_output_or_order():
    rows = [
        dict(uid=f"{split}/{family}/{i}", split=split, family=family)
        for split, quotas in QUOTAS.items()
        for family, n in quotas.items()
        for i in range(n + 5)
    ]
    a = select_rows(rows)
    b = select_rows([dict(r, fake_quality=999) for r in reversed(rows)])
    assert [r["uid"] for r in a] == [r["uid"] for r in b]
    assert len(a) == 48
    assert sum(r["split"] == "fit" for r in a) == 32


def test_content_positions_exclude_chat_headers_and_whitespace_and_preserve_histories():
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: " " if ids[0] == 0 else str(ids[0]))
    prompt = [7, 8, 200010]
    output = [200001, 200004, 0, 11, 12, 0, 13, 14, 15, 16, 17, 18, 200006]
    result = content_terminals(prompt, output, tokenizer, {200001, 200004, 200006, 200008})
    assert result["eligible"]
    assert [t["next_gold_id"] for t in result["terminals"]] == [11, 14, 18]
    for term in result["terminals"]:
        assert (prompt + output)[term["length"]] == term["next_gold_id"]
        assert (prompt + output)[: term["length"]] == prompt + output[: term["generated_offset"]]


def test_short_and_thinking_native_answers_are_not_silently_padded():
    tok = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]))
    short = content_terminals([200010], [200001, 200004, 9, 200006], tok, {200006})
    assert len(short["terminals"]) == 1 and short["missing_ordinals"] == [4, 8]
    thought = content_terminals([200010], [200001, 200008, 9, 200004, 7], tok, {200008, 200004})
    assert not thought["eligible"] and not thought["terminals"]


def test_native_content_capture_uses_fixed_budget_and_exact_original_ids(monkeypatch):
    import sys

    from kvt_vllm.inkling_content_logit_service import Service

    parameters = []
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: parameters.append(kw) or kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    ids = [7, 8, 200010]
    result = SimpleNamespace(
        finished=True,
        prompt_token_ids=ids,
        request_id="native",
        outputs=[SimpleNamespace(token_ids=[200001, 200004, 91], finish_reason="stop")],
    )
    service = Service.__new__(Service)
    service.role = "small"
    service.maximum = 100
    service.metadata = dict(deployment_sha256="pin")
    service.implementation_digest = lambda: "source"
    service.llm = SimpleNamespace(generate=lambda *a, **kw: [result])
    out = service.request(
        "/training-continuation", dict(uid="fit/doc", purpose="train", input_ids=ids, deployment_sha256="pin"), None
    )
    assert parameters == [dict(max_tokens=64, temperature=0.0, seed=42, detokenize=False)]
    assert out["generated_ids"] == [200001, 200004, 91] and out["cache_injection"] is False
