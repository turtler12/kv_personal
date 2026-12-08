import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_native_batch as batch
from scripts.inkling_quality import digest


def setup(monkeypatch, tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    cache = weights / ".cache/huggingface/download"
    cache.mkdir(parents=True)
    for name in ("config.json", "model.safetensors"):
        (weights / name).write_text("test")
        (cache / (name + ".metadata")).write_text("revision\n")
    jobs = [
        dict(uid=str(i), boundary={"input_ids": [i, 2]}, generation={"temperature": 0, "seed": 42, "max_tokens": 2})
        for i in range(3)
    ]
    plan = {"kind": "quality", "items": jobs, "quality": {"config": {"arms": {"small": {"revision": "revision"}}}}}
    plan = batch.pilot.freeze_plan(plan)
    source = tmp_path / "plan.json"
    source.write_text(json.dumps(plan))
    args = SimpleNamespace(
        plan=source,
        directory=tmp_path / "run",
        model=str(weights),
        arm="small",
        revision="revision",
        tp=1,
        batch_size=2,
    )
    seen = []

    class LLM:
        def __init__(self, **settings):
            assert settings["max_num_seqs"] == 2

        def collective_rpc(self, *a, **k):
            return [{"rank": 0, "identity": {"model_revision": "revision"}, "signature": {}}]

        def generate(self, prompts, params, **kw):
            seen.extend(p["prompt_token_ids"] for p in prompts)
            return [
                SimpleNamespace(
                    prompt_token_ids=p["prompt_token_ids"],
                    finished=True,
                    request_id=str(i),
                    outputs=[SimpleNamespace(token_ids=[9], text="answer", finish_reason="stop", stop_reason=None)],
                )
                for i, p in enumerate(prompts)
            ]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    monkeypatch.setattr(batch.importlib.metadata, "version", lambda _: batch.pilot.VERSION)
    monkeypatch.setattr(batch.pilot, "engine_kwargs", lambda *a: {})
    monkeypatch.setattr(batch.pilot, "parsed_quality", lambda *a: {"text": "answer"})
    return args, seen


def test_each_exact_input_generated_once_and_saved(monkeypatch, tmp_path):
    args, seen = setup(monkeypatch, tmp_path)
    batch.run(args)
    assert seen == [[0, 2], [1, 2], [2, 2]]
    for i in range(3):
        p = args.directory / "responses/small" / f"{digest(str(i))}.json"
        assert json.loads(p.read_text())["status"] == "ok"
        assert p.with_suffix(".raw.json").exists()
    assert json.loads((args.directory / "native-complete.json").read_text())["n"] == 3
    batch.run(args)
    assert len(seen) == 3


def test_prior_uncertain_intent_never_regenerates(monkeypatch, tmp_path):
    args, seen = setup(monkeypatch, tmp_path)
    intents = args.directory / "batch-intents"
    intents.mkdir(parents=True)
    (intents / "small-000.json").write_text("{}")
    with pytest.raises(FileExistsError):
        batch.run(args)
    assert not seen


def test_wrong_weights_fail_before_inference(monkeypatch, tmp_path):
    args, seen = setup(monkeypatch, tmp_path)
    (Path(args.model) / ".cache/huggingface/download/config.json.metadata").write_text("wrong\n")
    with pytest.raises(AssertionError):
        batch.run(args)
    assert not seen
