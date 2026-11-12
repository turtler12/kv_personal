from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

from kvt.evals.base import BenchItem

from campaigns.expanded_api_bench_20261112 import run_api_bench as runner


def _spec(*, mode="generate", budget=17, pattern=r"Answer:\s*([A-D])"):
    prompt = SimpleNamespace(answer_pattern=pattern, option_line="\n{letter}. {option}", letters="ABCD")
    return SimpleNamespace(mode=mode, prompt=prompt, budget_first=budget)


def _item(i: int, gold: str = "A") -> BenchItem:
    return BenchItem(id=f"id-{i}", doc=f"doc-{i}", context="context\n", question="question?", options=("x", "y"),
                     gold=gold, meta={})


def _args(path, **overrides):
    values = dict(tasks="contractnli", task_set="requested", stage="P0", budget=[], eval_n=[], api_key_env="", base_url="http://fake/v1",
                  endpoint="chat/completions", model="model-x", variant="mapped", timeout=1.0, retries=0,
                  checkpoint=str(path), resume=True, n=4, pilot_n=2, default_budget=99, temperature=0.0,
                  early_stop_threshold=None, max_completion_tokens=1024, max_context_tokens=32768,
                  chars_per_token=4.0)
    values.update(overrides)
    return argparse.Namespace(**values)


def test_selection_is_config_order_and_choice_prompt_uses_frozen_options():
    assert runner.selected_tasks("docmath,piqa,hellaswag") == ["hellaswag", "piqa", "docmath"]
    messages = runner.messages_for(_spec(mode="choice"), _item(0))
    assert messages == [{"role": "user", "content":
                         'context\nquestion?\nA. x\nB. y\n\nAnswer with only the letter of the correct option, in the form "Answer: X".'}]


def test_scoring_reuses_letter_gsminf_and_docmath_extractors():
    spec = _spec()
    assert runner.score_text("hellaswag", spec, _item(0, "B"), "Answer: B")["correct"] is True
    assert runner.score_text("gsminf", spec, _item(0, "42"), "answer: 42.")["correct"] is True
    assert runner.score_text("docmath", spec, _item(0, "12.5"),
                             "Therefore, the answer is 12.5")["correct"] is True
    pending = runner.score_text("qmsum", spec, _item(0), "summary")
    assert pending["score"] is None and pending["status"] == "pending_external:qmsum_judge"


def test_run_checkpoints_resumes_and_honors_budget(monkeypatch, tmp_path):
    checkpoint = tmp_path / "rows.jsonl"
    monkeypatch.setattr(runner, "load_task", lambda task: (_spec(mode="choice"), [_item(i) for i in range(3)]))
    calls = []

    def fake(config, messages, *, max_tokens, temperature):
        calls.append((config.url, config.model, max_tokens, messages))
        return {"text": "Answer: A", "finish_reason": "stop", "usage": {"completion_tokens": 2}}

    args = _args(checkpoint, n=3, budget=["contractnli=23"])
    first = runner.run(args, caller=fake)
    assert first[0]["completed"] == 3 and first[0]["accuracy"] == 1.0
    assert len(calls) == 3 and {c[2] for c in calls} == {23}

    second = runner.run(args, caller=fake)
    assert second[0]["completed"] == 3
    assert len(calls) == 3, "resume must not call completed item IDs again"
    rows = [json.loads(line) for line in checkpoint.read_text().splitlines()]
    assert len([r for r in rows if r["type"] == "result"]) == 3
    assert rows[0]["variant"] == "mapped" and rows[0]["model"] == "model-x"


def test_adaptive_stop_after_pilot(monkeypatch, tmp_path):
    checkpoint = tmp_path / "rows.jsonl"
    monkeypatch.setattr(runner, "load_task", lambda task: (_spec(mode="choice"), [_item(i, "B") for i in range(8)]))
    calls = 0

    def wrong(config, messages, *, max_tokens, temperature):
        nonlocal calls
        calls += 1
        return {"text": "Answer: A", "finish_reason": "stop", "usage": {}}

    summary = runner.run(_args(checkpoint, n=8, pilot_n=4, early_stop_threshold=0.8), caller=wrong)[0]
    assert calls == 4
    assert summary["completed"] == 4 and summary["early_stopped"] is True
    assert "Wilson upper" in summary["early_stop_reason"]


def test_endpoint_caps_budget_and_blocks_oversized_context(monkeypatch, tmp_path):
    checkpoint = tmp_path / "rows.jsonl"
    huge = _item(0)
    huge = BenchItem(id=huge.id, doc=huge.doc, context="x" * 200, question=huge.question,
                     options=huge.options, gold=huge.gold, meta=huge.meta)
    monkeypatch.setattr(runner, "load_task", lambda task: (_spec(mode="choice", budget=4096), [huge]))
    calls = 0

    def fake(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {"text": "Answer: A"}

    summary = runner.run(_args(checkpoint, n=1, max_completion_tokens=32, max_context_tokens=40,
                               chars_per_token=4.0), caller=fake)[0]
    assert calls == 0 and summary["blocked_context"] == 1
    row = json.loads(checkpoint.read_text().splitlines()[0])
    assert row["budget_constrained"] is True and row["max_tokens"] == 32


def test_api_request_shape_and_auth(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({"id": "r1", "choices": [{"message": {"content": "ok"},
                                                           "finish_reason": "stop"}], "usage": {}}).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)
    cfg = runner.ApiConfig("https://host/v1/", "/chat/completions", "m", "secret", timeout=7, retries=0)
    result = runner.call_chat(cfg, [{"role": "user", "content": "hi"}], max_tokens=9)
    assert result["text"] == "ok"
    assert captured["url"] == "https://host/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["body"]["model"] == "m" and captured["body"]["max_tokens"] == 9
