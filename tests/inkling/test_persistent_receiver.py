import json
import sys
from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_chart100_choice as choice
from kvt_vllm import inkling_replay_batch as replay
from kvt_vllm.inkling_pilot import freeze_plan
from kvt_vllm.inkling_transfer import digest

POLICY = {"format": "uncapped-final-document-tail-v1", "document_tail": 1024}


def fixture():
    originals, jobs = [], []
    for uid, length in [("native", 10), ("mapped", 1500)]:
        ids = list(range(length + 5))
        original = dict(uid=uid, input_ids_sha256=digest(ids), native_head_tokens=2,
                        mapped_context_tokens=length, native_suffix_tokens=3,
                        prompt_sha256="prompt", rendered_prompt_sha256="rendered")
        boundary = dict(original, input_ids=ids)
        if uid == "mapped":
            boundary.update(mapped_context_tokens=length - 1024, native_suffix_tokens=1027)
        jobs.append(dict(uid=uid, boundary=boundary,
                         prefix_length=boundary["native_head_tokens"] + boundary["mapped_context_tokens"],
                         generation={"temperature": 0, "seed": 42, "max_tokens": 2048}))
        originals.append(original)
    plan = freeze_plan(dict(kind="quality", items=jobs, quality={"ledger": {"items": originals}}))
    mapping = dict(plan_sha256=plan["plan_sha256"], mapper_digest="frozen-mapper", items={
        "native": {"route": "native_small", "original_input_ids_sha256": originals[0]["input_ids_sha256"]},
        "mapped": {"artifact": "mapped-long", "translation": {"source_identity": {"model_revision": "mini-r"}}},
    })
    return plan, mapping


def test_route_policy_requires_real_native_bypass_and_exact_long_prefix():
    plan, mapping = fixture()
    assert replay.validate_route_policy(plan, mapping, POLICY) == {"native"}
    mapping["items"]["native"]["artifact"] = "secret-injection"
    with pytest.raises(ValueError, match="prohibit cache injection"):
        replay.validate_route_policy(plan, mapping, POLICY)
    mapping["items"]["native"].pop("artifact")
    plan["items"][1]["boundary"]["mapped_context_tokens"] += 1
    with pytest.raises(ValueError, match="uncapped fixed tail"):
        replay.validate_route_policy(plan, mapping, POLICY)


def test_mixed_native_and_translated_batch_uses_full_original_inputs(monkeypatch, tmp_path):
    plan, mapping = fixture()
    source = tmp_path / "plan.json"
    source.write_text(json.dumps(plan))
    root = tmp_path / "run"
    root.mkdir()
    (root / "mapping.json").write_text(json.dumps(mapping))
    seen = []

    class Engine:
        def generate(self, prompts, params, **kwargs):
            seen.append((prompts, params))
            return [SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], finished=True, request_id=str(i),
                                    outputs=[SimpleNamespace(token_ids=[9], text="A", finish_reason="stop", stop_reason=None)])
                    for i, p in enumerate(prompts)]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    monkeypatch.setattr(replay.pilot, "parsed_quality", lambda *args: {"answer": "A"})
    monkeypatch.setattr(replay.pilot, "loaded_request_id", lambda *args: "mapped-request")
    monkeypatch.setattr(replay.pilot, "verify_loaded", lambda *args: [{"rank": i} for i in range(8)])
    monkeypatch.setattr(replay.pilot, "recomputed_context_tokens", lambda *args, **kwargs: 1024)
    monkeypatch.setattr(replay, "verify_ranks", lambda *args: [{"rank": i} for i in range(8)])
    args = SimpleNamespace(plan=source, directory=root, arms=["mapped"], tp=8, revision="small-r",
                           quality_batch=2, preserve_batches=True)
    engine = (Engine(), {"identity": {"model_revision": "small-r", "world": 8}})
    replay.run(args, engine=engine, route_policy=POLICY)
    prompts, params = seen[0]
    assert [p["prompt_token_ids"] for p in prompts] == [j["boundary"]["input_ids"] for j in plan["items"]]
    assert params[0]["extra_args"] is None
    assert params[1]["extra_args"]["kv_transfer_params"]["inkling_action"] == "load"
    rows = {j["uid"]: json.loads((root / "responses/mapped" / (digest(j["uid"]) + ".json")).read_text())
            for j in plan["items"]}
    assert rows["native"]["execution_route"] == "native_small"
    assert rows["native"]["actual_translated_document_tokens"] == 0
    assert not rows["native"]["cache_injection_requested"] and "load_receipts" not in rows["native"]
    assert rows["mapped"]["execution_route"] == "translated" and len(rows["mapped"]["load_receipts"]) == 8
    assert rows["mapped"]["native_batch_uids"] == ["native", "mapped"]
    replay.run(args, engine=engine, route_policy=POLICY)
    assert len(seen) == 1
    prior = root / "responses/mapped" / (digest("native") + ".json")
    value = json.loads(prior.read_text())
    value.pop("route_policy")
    prior.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="another route policy"):
        replay.run(args, engine=engine, route_policy=POLICY)


def test_choice_shared_engine_does_not_boot_another_model(monkeypatch, tmp_path):
    ids = [1, 2]
    plan = dict(items=[dict(uid="q", boundary={"input_ids": ids}, generation={"max_tokens": 1})], plan_sha256="p")
    options = {"q": {"format": "option_nll", "option_ids": [[3], [4]], "gold_index": 0}}
    for name, value in [("plan", plan), ("options", options)]:
        (tmp_path / (name + ".json")).write_text(json.dumps(value))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    monkeypatch.setattr(choice.pilot, "open_engine", lambda *args: pytest.fail("unexpected second model boot"))

    class Engine:
        def generate(self, prompts, params, **kwargs):
            return [SimpleNamespace(finished=True, prompt_token_ids=p["prompt_token_ids"], request_id="r",
                                    prompt_logprobs=[None, None, {p["prompt_token_ids"][-1]: SimpleNamespace(logprob=-1.)}])
                    for p in prompts]

    args = SimpleNamespace(plan=tmp_path / "plan.json", options=tmp_path / "options.json", mapping=None,
                           output=tmp_path / "out", max_model_len=4, quality_batch=1, direct_letters=False,
                           engine_root=tmp_path, revision="small-r")
    choice.run(args, engine=(Engine(), {"identity": {}}))
    assert json.loads((args.output / (digest("q") + ".json")).read_text())["score"] == 1
    args.max_model_len = 2
    with pytest.raises(ValueError, match="truncate"):
        choice.run(args, engine=(Engine(), {"identity": {}}))
