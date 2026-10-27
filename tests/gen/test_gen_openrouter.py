"""OpenRouter generation (``kvt/gen/openrouter.py``) and answer sets (``kvt/gen/answers.py``) against a mocked
OpenRouter (``httpx.MockTransport``; no network, no key):

* requests pin provider + quantization with ``allow_fallbacks = false``; the endpoint probe refuses a missing pin;
  a foreign endpoint never generates;
* the thinking body (effort, off = ``{"enabled": false}``), modes the endpoint does not honour refused before paying;
* served-slug / provider / reasoning-mode drift raises ``ServedDrift`` (within a run and across a resume); a few
  thinking-on replies without reasoning are kept;
* retries, 429 backoff through the shared limiter, fatal errors;
* answer sets: per-row resume (incl. raw replies of rows that never reached rows.jsonl), extension keeps the key and
  numbers new rows max + 1, budget-cut re-asks (globals ``[reask]``); local answer sets follow the per-row thinking
  rule;
* the fcntl rate limiter spaces request starts across two processes.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from kvt.config import keys
from kvt.config.load import load_globals
from kvt.config.schema import BackendId, OpenRouterEndpoint, SpeedConfig
from kvt.data.base import PromptRow
from kvt.engine.base import item_seed
from kvt.gen.answers import (
    REUSED,
    answers_dir,
    ensure_answers,
    extend_seed_index,
    header_from_json,
    plan_header,
    prompt_ids,
    read_answers,
    read_header,
    read_index_map,
    read_refused,
)
from kvt.gen.base import GenRequest, GenResult
from kvt.gen.openrouter import EndpointPinError, OpenRouterGenerator, ServedDrift, request_seed
from kvt.gen.ratelimit import RateLimiter
from kvt.models import chat
from kvt.models.thinking import ThinkingUnsupported
from tests.fakes.fake_adapter import QWEN3_SAMPLING
from tests.fixtures.tiny_models import TinyModel, build

RULES = load_globals()
THINK, NOTHINK = QWEN3_SAMPLING.think, QWEN3_SAMPLING.nothink   # the tiny specs' profiles
SLUG = "z-ai/glm-5.3"
DATED = "z-ai/glm-5.3-20260816"


# ------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


@pytest.fixture(scope="module")
def glm(tiny_root: Path) -> TinyModel:
    return build("glm_moe_dsa", tiny_root)


@pytest.fixture(scope="module")
def qwen(tiny_root: Path) -> TinyModel:
    return build("qwen3", tiny_root)


@pytest.fixture(autouse=True)
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return tmp_path


def endpoint(model: str, **kw: object) -> OpenRouterEndpoint:
    base = dict(name="glm-zai-fp8", model=model, slug=SLUG, provider="z-ai", quantization="fp8", reasoning={},
                effort="high", thinking_modes=("on",), reasoning_returned="full", rpm=60000, workers=3)
    return OpenRouterEndpoint(**{**base, **kw})   # type: ignore[arg-type]


class FakeOpenRouter:
    """A scripted OpenRouter: ``/endpoints`` lists ``offered``; a chat request gets ``reply(body)`` (default: a
    deterministic thinking turn of plain tokens), unless ``fail(body)`` returns an HTTP status."""

    def __init__(self, *, served: str = DATED, provider: str = "Z.AI",
                 offered: tuple[tuple[str, str], ...] = (("z-ai/fp8", "fp8"), ("sail-research/fp8", "fp8")),
                 reply: Callable[[dict], dict] | None = None, fail: Callable[[dict], int | None] | None = None) -> None:
        self.served, self.provider, self.offered = served, provider, offered
        self.reply = reply or self.default_reply
        self.fail = fail or (lambda body: None)
        self.calls: list[dict] = []
        self.gets = 0

    @staticmethod
    def default_reply(body: dict) -> dict:
        s = body["seed"] % 50
        return {"reasoning": f"t{20 + s % 7} t{30 + s % 5}", "content": f"t{40 + s % 9} t50", "finish": "stop"}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            self.gets += 1
            eps = [{"tag": t, "provider_name": t.split("/")[0].upper(), "quantization": q, "status": 0,
                    "context_length": 200000} for t, q in self.offered]
            return httpx.Response(200, json={"data": {"id": SLUG, "endpoints": eps}})
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test-key"
        self.calls.append(body)
        status = self.fail(body)
        if status is not None:
            return httpx.Response(status, json={"error": {"message": f"scripted {status}"}},
                                  headers={"retry-after": "0"})
        r = self.reply(body)
        msg = {"role": "assistant", "content": r["content"], "reasoning": r.get("reasoning") or None}
        return httpx.Response(200, json={
            "id": "gen-1", "model": r.get("served", self.served), "provider": r.get("provider", self.provider),
            "choices": [{"message": msg, "finish_reason": r["finish"]}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "cost": 0.0}})


def generator(spec, fake: FakeOpenRouter, tmp: Path, ep: OpenRouterEndpoint | None = None,  # noqa: ANN001
              **kw: object) -> OpenRouterGenerator:
    tok = chat_tok(spec)
    return OpenRouterGenerator(spec, ep or endpoint(spec.name), speed=SpeedConfig(), reask=RULES.reask,
                               client=httpx.Client(transport=httpx.MockTransport(fake)), api_key="test-key",
                               tok=tok, lock_dir=tmp / "rl", sleep=lambda s: None, **kw)   # type: ignore[arg-type]


_TOKS: dict[str, object] = {}


def chat_tok(spec):  # noqa: ANN001, ANN201
    if spec.name not in _TOKS:
        from transformers import AutoTokenizer

        _TOKS[spec.name] = AutoTokenizer.from_pretrained(spec.tokenizer_id)
    return _TOKS[spec.name]


def req(spec, rid: str, content: str, *, thinking: bool = True, max_new: int = 50, seed: int = 7,  # noqa: ANN001
        strict: bool = False) -> GenRequest:
    tok, fmt = chat_tok(spec), chat.for_spec(spec)
    ids = tuple(chat.user_ids(fmt, tok, content, thinking=thinking) + chat.tail_ids(fmt, tok, thinking))
    return GenRequest(row_id=rid, prompt_ids=ids, messages=({"role": "user", "content": content},),
                      thinking=thinking, max_new=max_new, sampling=THINK, seed=seed,
                      stop_ids=chat.stop_ids(fmt, tok), strict_prompt_ids=strict)


def run(gen: OpenRouterGenerator, reqs: list[GenRequest], done: frozenset[str] = frozenset()) -> dict[str, GenResult]:
    out: dict[str, GenResult] = {}
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, r), done=done)
    return out


# ------------------------------------------------------------------------------------------------- requests
def test_request_pins_provider_and_turn_ids(glm: TinyModel, tmp_path: Path) -> None:
    fake = FakeOpenRouter()
    gen = generator(glm.spec, fake, tmp_path)
    res = run(gen, [req(glm.spec, "a", "t17 t18", seed=2**40 + 5, strict=True)])["a"]
    body = fake.calls[0]
    assert body["provider"] == {"order": ["z-ai/fp8"], "allow_fallbacks": False, "quantizations": ["fp8"]}
    assert body["model"] == SLUG and body["max_tokens"] == 50 and body["reasoning"] == {"effort": "high"}
    assert body["seed"] == request_seed(2**40 + 5) == (2**40 + 5) % (2**31 - 1)
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.6, 0.95, 20)
    assert "min_p" not in body and "presence_penalty" not in body          # no-op values are not sent
    pen = replace(THINK, temperature=1.0, presence_penalty=1.5)
    b2 = gen.client.body(body["messages"], max_tokens=5, sampling=pen, seed=1, thinking=True)
    assert (b2["temperature"], b2["presence_penalty"], "min_p" in b2) == (1.0, 1.5, False)
    assert body["messages"] == [{"role": "user", "content": "t17 t18"}]
    assert fake.gets == 1
    tok, fmt = chat_tok(glm.spec), chat.for_spec(glm.spec)
    text = FakeOpenRouter.default_reply(body)
    want = chat.encode(tok, text["reasoning"] + "</think>" + text["content"]) + [tok.convert_tokens_to_ids("<|user|>")]
    assert res.finish == "stop" and list(res.ids) == want and res.text == text["reasoning"] + "</think>" + text["content"]
    assert res.prompt_tokens == 11 and res.prompt_tokens_local == len(req(glm.spec, "a", "t17 t18").prompt_ids)
    assert res.served == {"slug": DATED, "provider": "Z.AI", "quantization": "fp8", "reasoning": "field"}
    assert gen.served_pin == {"slug": DATED, "provider": "Z.AI", "quantization": "fp8"}
    assert fmt.stop[0] == "<|user|>"


def test_thinking_body_and_unsupported_modes(qwen: TinyModel, glm: TinyModel, tmp_path: Path) -> None:
    both = endpoint(qwen.spec.name, thinking_modes=("on", "off"), effort=None, reasoning={"max_tokens": 9})
    fake = FakeOpenRouter(reply=lambda b: {"content": "t41", "finish": "stop"})
    res = run(generator(qwen.spec, fake, tmp_path, ep=both), [req(qwen.spec, "off", "t17", thinking=False)])["off"]
    assert fake.calls[0]["reasoning"] == {"enabled": False} and res.text == "t41" and res.served["reasoning"] == "none"
    fake = FakeOpenRouter()
    run(generator(qwen.spec, fake, tmp_path, ep=both), [req(qwen.spec, "on", "t17")])
    assert fake.calls[0]["reasoning"] == {"max_tokens": 9}                    # effort None: not sent
    fake = FakeOpenRouter()
    with pytest.raises(ThinkingUnsupported, match="honours only"):        # endpoint without an off mode
        run(generator(qwen.spec, fake, tmp_path, ep=endpoint(qwen.spec.name)), [req(qwen.spec, "a", "t17",
                                                                                     thinking=False)])
    with pytest.raises(ThinkingUnsupported, match="always"):              # GLM has no off mode
        run(generator(glm.spec, fake, tmp_path), [req(glm.spec, "a", "t17", thinking=False)])
    assert fake.calls == [] and fake.gets == 0


def test_cut_at_budget_and_stop(glm: TinyModel, tmp_path: Path) -> None:
    long = {"reasoning": " ".join(f"t{20 + i}" for i in range(30)), "content": "t60 <|observation|> t61", "finish": "stop"}
    gen = generator(glm.spec, FakeOpenRouter(reply=lambda b: long), tmp_path)
    tok = chat_tok(glm.spec)
    obs = tok.convert_tokens_to_ids("<|observation|>")
    r = run(gen, [req(glm.spec, "a", "t17", max_new=10)])["a"]   # the provider stopped: its turn is kept whole
    assert r.finish == "stop" and len(r.ids) > 10 and r.ids[-1] == obs
    assert r.text == tok.decode(list(r.ids), skip_special_tokens=False)   # text = the ids, cut at the stop id
    cut = {**long, "finish": "length"}
    gen = generator(glm.spec, FakeOpenRouter(reply=lambda b: cut), tmp_path)
    r = run(gen, [req(glm.spec, "c", "t17", max_new=10)])["c"]
    assert r.finish == "length" and len(r.ids) == 10 and r.text == tok.decode(list(r.ids), skip_special_tokens=False)
    short = {"reasoning": "t20", "content": "t60 <|observation|> t61", "finish": "stop"}
    gen = generator(glm.spec, FakeOpenRouter(reply=lambda b: short), tmp_path)
    r = run(gen, [req(glm.spec, "b", "t17", max_new=10)])["b"]
    assert r.finish == "stop" and r.ids[-1] == obs   # first stop id, kept


def test_probe_refuses_missing_pin(glm: TinyModel, tmp_path: Path) -> None:
    fake = FakeOpenRouter(offered=(("z-ai/bf16", "bf16"), ("sail-research/fp8", "fp8")))
    gen = generator(glm.spec, fake, tmp_path)
    with pytest.raises(EndpointPinError, match="z-ai"):
        run(gen, [req(glm.spec, "a", "t17")])
    assert fake.calls == []                     # nothing paid before the pin check


def test_foreign_endpoint_refused(glm: TinyModel, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="serves"):
        generator(glm.spec, FakeOpenRouter(), tmp_path, ep=endpoint("other-model"))


def test_strict_prompt_ids_checked_before_paying(glm: TinyModel, tmp_path: Path) -> None:
    fake = FakeOpenRouter()
    gen = generator(glm.spec, fake, tmp_path)
    bad = req(glm.spec, "a", "t17 t18", strict=True)
    bad = GenRequest(**{**bad.__dict__, "prompt_ids": bad.prompt_ids[:-1]})
    with pytest.raises(ValueError, match="re-encode"):
        run(gen, [bad])
    assert fake.calls == [] and fake.gets == 0


# ------------------------------------------------------------------------------------------------- drift
def test_served_drift_within_run(glm: TinyModel, tmp_path: Path) -> None:
    def reply(body: dict) -> dict:
        r = FakeOpenRouter.default_reply(body)
        return {**r, "served": DATED if body["seed"] == 1 else "z-ai/glm-5.3-20261001"}

    gen = generator(glm.spec, FakeOpenRouter(reply=reply), tmp_path, served_pin={"slug": DATED, "provider": "Z.AI",
                                                                                 "quantization": "fp8"})
    got: dict[str, GenResult] = {}
    with pytest.raises(ServedDrift, match="slug"):
        gen.run([req(glm.spec, "a", "t17", seed=1), req(glm.spec, "b", "t18", seed=2)],
                lambda r: got.__setitem__(r.row_id, r), done=frozenset())
    assert "b" not in got


def test_provider_and_reasoning_mode_drift(glm: TinyModel, qwen: TinyModel, tmp_path: Path) -> None:
    gen = generator(glm.spec, FakeOpenRouter(provider="SAIL-RESEARCH"), tmp_path)
    with pytest.raises(ServedDrift, match="SAIL"):
        run(gen, [req(glm.spec, "a", "t17")])
    both = endpoint(qwen.spec.name, thinking_modes=("on", "off"))
    with pytest.raises(ServedDrift, match="thinking-off request served with reasoning 'field'"):
        run(generator(qwen.spec, FakeOpenRouter(), tmp_path, ep=both), [req(qwen.spec, "a", "t17", thinking=False)])
    inline = FakeOpenRouter(reply=lambda b: {"content": "t20</think>t41", "finish": "stop"})
    with pytest.raises(ServedDrift, match="'inline', expected 'none'"):
        run(generator(qwen.spec, inline, tmp_path, ep=both), [req(qwen.spec, "a", "t17", thinking=False)])
    bare = FakeOpenRouter(reply=lambda b: {"content": "t41", "finish": "stop"})
    kept = run(generator(glm.spec, bare, tmp_path), [req(glm.spec, "a", "t17")])["a"]   # one reply without reasoning:
    assert kept.served["reasoning"] == "field" and kept.text.endswith("</think>t41")      # kept, empty reasoning block
    six = [req(glm.spec, f"r{i}", "t17", seed=i) for i in range(6)]
    with pytest.raises(ServedDrift, match="6 of 6 thinking-on replies returned no reasoning"):   # > 5 and > 5%: drift
        run(generator(glm.spec, bare, tmp_path), six)
    hidden = endpoint(glm.spec.name, reasoning={"exclude": True}, reasoning_returned="none")
    res = run(generator(glm.spec, bare, tmp_path, ep=hidden), [req(glm.spec, "a", "t17")])["a"]
    assert res.served["reasoning"] == "none" and res.text == "</think>t41"


# ------------------------------------------------------------------------------------------------- retries
def test_retries_backoff_and_errors(glm: TinyModel, tmp_path: Path) -> None:
    seen: dict[int, int] = {}

    def fail(body: dict) -> int | None:
        n = seen[body["seed"]] = seen.get(body["seed"], 0) + 1
        if body["seed"] == 1:
            return 429 if n == 1 else (500 if n == 2 else None)
        if body["seed"] == 2:
            return 401
        if body["seed"] == 3:
            return 503
        return None

    fake = FakeOpenRouter(fail=fail)
    gen = generator(glm.spec, fake, tmp_path)
    res = run(gen, [req(glm.spec, "ok", "t17", seed=1), req(glm.spec, "auth", "t18", seed=2),
                    req(glm.spec, "down", "t19", seed=3)])
    assert res["ok"].finish == "stop" and seen[1] == 3
    assert res["auth"].finish == "error" and seen[2] == 1 and "401" in (res["auth"].error or "")
    assert res["down"].finish == "error" and seen[3] == 8


def test_empty_answer_reasked(glm: TinyModel, tmp_path: Path) -> None:
    n = [0]

    def reply(body: dict) -> dict:
        n[0] += 1
        return {"reasoning": "t20", "content": "" if n[0] == 1 else "t41", "finish": "stop"}

    res = run(generator(glm.spec, FakeOpenRouter(reply=reply), tmp_path), [req(glm.spec, "a", "t17")])["a"]
    assert n[0] == 2 and res.text.endswith("t41")


# ------------------------------------------------------------------------------------------------- answer sets
def rows(n: int, start: int = 0) -> list[PromptRow]:
    return [PromptRow(id=f"code-{i}", context=f"t{20 + i} t{21 + i}", instruction="\n\nt60", thinking=bool(i % 2),
                      family="code") for i in range(start, start + n)]


def or_header(glm: TinyModel, cap: int = 40):  # noqa: ANN201
    return plan_header(glm.spec, BackendId(kind="openrouter", endpoint=endpoint(glm.spec.name)),
                       prompt_set="generic-selfstudy-v1", prompt_sha="abc", cap=cap, index_rule="prompt_order",
                       rules=RULES, tok=chat_tok(glm.spec))


def ensure(h, prompts, index, gen, tok, spec) -> None:  # noqa: ANN001
    ensure_answers(h, prompts, index, receiver=spec, generator=gen, tok=tok, reask=RULES.reask)


def _rows200() -> list[PromptRow]:
    return [PromptRow(id=f"code-{i}", context=f"t{20 + i % 50} t{30 + i // 50}", instruction="\n\nt60",
                      thinking=bool(i % 2), family="code") for i in range(200)]


def test_refused_rows_within_the_share_are_recorded(glm: TinyModel, tmp_path: Path) -> None:
    """1 of 200 rows refused by the endpoint (MAX_REFUSED_SHARE 0.5%): recorded in refused.json, no error."""
    h, tok, prompts = or_header(glm), chat_tok(glm.spec), _rows200()
    index = extend_seed_index({}, [p.id for p in prompts])
    bad = prompts[7].context
    fake = FakeOpenRouter(fail=lambda b: 503 if b["messages"][0]["content"].startswith(bad) else None)
    ensure(h, prompts, index, generator(glm.spec, fake, tmp_path), tok, glm.spec)
    have, refused = read_answers(h), read_refused(h)
    assert list(refused) == ["code-7"] and len(have) == 199 and "code-7" not in have


def test_refused_rows_over_the_share_fail(glm: TinyModel, tmp_path: Path) -> None:
    h, tok, prompts = or_header(glm), chat_tok(glm.spec), _rows200()
    index = extend_seed_index({}, [p.id for p in prompts])
    bad = (prompts[7].context, prompts[8].context)
    fake = FakeOpenRouter(fail=lambda b: 503 if b["messages"][0]["content"].startswith(bad) else None)
    with pytest.raises(RuntimeError, match="2 answer rows failed"):
        ensure(h, prompts, index, generator(glm.spec, fake, tmp_path), tok, glm.spec)
    assert read_refused(h) == {}


def test_header_key_and_roundtrip(glm: TinyModel) -> None:
    h = or_header(glm)
    tok = chat_tok(glm.spec)
    assert h.thinking_rule == "always" and h.tail_ids["think"] == tuple(tok.encode("<|assistant|><think>"))
    assert h.seed_rule == {"fn": "provider", "request_seed": "item_seed(0, str(seed_index)) % (2**31 - 1)"}
    assert h.sampling == {"think": THINK, "nothink": NOTHINK}
    assert h.answers_key == keys.answers_key(
        receiver=glm.spec, prompt_sha="abc", cap=40, thinking_rule="always", stop_ids=h.stop_ids,
        seed_rule=h.seed_rule, index_rule="prompt_order", backend=h.backend, rules=RULES)
    assert header_from_json(json.loads(json.dumps(keys.plain(h)))) == h
    assert or_header(glm, cap=41).answers_key != h.answers_key
    assert or_header(glm).answers_key == h.answers_key


def test_openrouter_answer_set_resume_extend(glm: TinyModel, tmp_path: Path) -> None:
    h = or_header(glm)
    tok = chat_tok(glm.spec)
    prompts = rows(4)
    index = extend_seed_index({}, [p.id for p in prompts])
    broken = FakeOpenRouter(fail=lambda b: 503 if b["messages"][0]["content"].startswith("t22") else None)
    with pytest.raises(RuntimeError, match="1 answer rows failed"):
        ensure(h, prompts, index, generator(glm.spec, broken, tmp_path), tok, glm.spec)
    have = read_answers(h)
    assert sorted(have) == ["code-0", "code-1", "code-3"]
    # every row thinking-on under GLM's "always" rule, seeded from its index; no per-row raw files
    assert all(r.thinking for r in have.values())
    assert {b["seed"] for b in broken.calls} >= {request_seed(item_seed(0, str(i))) for i in (0, 1, 3)}
    assert not (answers_dir(h) / "_raw").exists()
    r0 = have["code-0"]
    assert r0.prompt_sha == keys.h16(list(prompt_ids(h, prompts[0], tok, thinking=True))) and r0.seed_index == 0
    assert r0.text == tok.decode(list(r0.ids), skip_special_tokens=False) and r0.finish == "stop"
    sent = FakeOpenRouter.default_reply({"seed": request_seed(item_seed(0, "0"))})
    assert (r0.reasoning, r0.content) == (sent["reasoning"], sent["content"])   # the two reply texts kept
    # resume: only the failed row is asked again
    fake = FakeOpenRouter()
    ensure(h, prompts, index, generator(glm.spec, fake, tmp_path), tok, glm.spec)
    assert [b["messages"][0]["content"] for b in fake.calls] == ["t22 t23\n\nt60"]
    assert sorted(read_answers(h)) == [p.id for p in prompts]
    # extend: two more rows, numbered max + 1, same key and directory
    more = rows(6)
    index2 = extend_seed_index(read_index_map(h), [p.id for p in more])
    assert index2 == {**index, "code-4": 4, "code-5": 5}
    fake2 = FakeOpenRouter()
    ensure(or_header(glm), more, index2, generator(glm.spec, fake2, tmp_path), tok, glm.spec)
    assert len(fake2.calls) == 2 and len(read_answers(h)) == 6
    assert read_index_map(h) == index2
    with pytest.raises(ValueError, match="never change"):
        ensure(h, more, {**index2, "code-0": 9}, generator(glm.spec, fake2, tmp_path), tok, glm.spec)
    with pytest.raises(ValueError, match="not the set's receiver"):
        ensure(h, more, index2, generator(glm.spec, fake2, tmp_path), tok, replace(glm.spec, name="other"))


def test_paid_rows_reach_disk_before_a_crash(glm: TinyModel, tmp_path: Path) -> None:
    h = or_header(glm)
    tok = chat_tok(glm.spec)
    prompts = rows(3)
    index = extend_seed_index({}, [p.id for p in prompts])
    seen: list[int] = []

    def die(body: dict) -> int | None:
        seen.append(1)
        if len(seen) == 2:
            raise SystemExit("pod killed")                       # not an HTTP error: the process dies here
        return None

    with pytest.raises(SystemExit):
        ensure(h, prompts, index, generator(glm.spec, FakeOpenRouter(fail=die), tmp_path), tok, glm.spec)
    rows_path = answers_dir(h) / "rows.jsonl"
    assert len(rows_path.read_text().splitlines()) == 2          # header + the one paid row
    fake = FakeOpenRouter()
    ensure(h, prompts, index, generator(glm.spec, fake, tmp_path), tok, glm.spec)
    assert len(fake.calls) == 2 and len(read_answers(h)) == 3    # nothing paid twice


def test_drift_across_resume(glm: TinyModel, tmp_path: Path) -> None:
    h = or_header(glm)
    tok = chat_tok(glm.spec)
    prompts = rows(3)
    index = extend_seed_index({}, [p.id for p in prompts])
    ensure(h, prompts[:2], index, generator(glm.spec, FakeOpenRouter(), tmp_path), tok, glm.spec)
    with pytest.raises(ServedDrift):
        ensure(h, prompts, index, generator(glm.spec, FakeOpenRouter(served="z-ai/glm-5.3-20261101"), tmp_path), tok,
               glm.spec)
    assert len(read_answers(h)) == 2


def test_budget_cut_turn_reasked(glm: TinyModel, tmp_path: Path) -> None:
    h = or_header(glm, cap=12)                                  # tail <|assistant|><think> = 2 -> budget 10
    tok = chat_tok(glm.spec)

    def reply(body: dict) -> dict:
        if body["max_tokens"] == 10:                            # provider tokens ran out early in OUR tokens
            return {"reasoning": "t20 t21 t22", "content": "", "finish": "length"}
        return {"reasoning": " ".join(f"t{20 + i}" for i in range(15)), "content": "", "finish": "length"}

    fake = FakeOpenRouter(reply=reply)
    ensure(h, rows(1), {"code-0": 0}, generator(glm.spec, fake, tmp_path), tok, glm.spec)
    assert [b["max_tokens"] for b in fake.calls] == [10, 10 + RULES.reask.cut_extra]
    r = read_answers(h)["code-0"]
    assert r.finish == "length" and len(r.ids) == 10


def test_local_answer_set_thinking_rule(qwen: TinyModel, tmp_path: Path) -> None:
    """A Qwen3 toggle set keeps per-row flags: each row = the engine's sample of prompt + its flag's tail, with its
    flag's sampling and the stream item_seed(0, str(index))."""
    from kvt.gen.local import LocalGenerator
    from kvt.models import registry
    from kvt.models.base import Placement

    adapter = registry.adapter_class("gqa").load(qwen.spec, Placement(("cpu",)))
    tok = adapter.tok
    h = plan_header(qwen.spec, BackendId(kind="hf"), prompt_set="p", prompt_sha="s", cap=12,
                    index_rule="prompt_order", rules=RULES, tok=tok)
    assert h.thinking_rule == "toggle" and h.seed_rule["fn"] == "item_seed"
    assert h.tail_ids["nothink"] == h.tail_ids["think"] + tuple(tok.encode("<think>\n\n</think>\n\n"))
    prompts = rows(4)
    index = {p.id: 10 + i for i, p in enumerate(prompts)}
    calls: list[list[str]] = []

    class Spy(LocalGenerator):
        def run(self, reqs, sink, *, done):  # noqa: ANN001, ANN202
            reqs = list(reqs)
            calls.append([r.row_id for r in reqs])
            super().run(reqs, sink, done=done)

    gen = Spy.from_adapter(adapter, speed=SpeedConfig(ring_slots=2, cuda_graphs=False), loop=RULES.loop)
    ensure(h, prompts, index, gen, tok, qwen.spec)
    got = read_answers(h)
    for i, p in enumerate(prompts):
        flag = bool(i % 2)
        tail = h.tail_ids["think" if flag else "nothink"]
        one: dict[str, GenResult] = {}
        keep = one.__setitem__
        LocalGenerator.from_adapter(adapter, speed=SpeedConfig(ring_slots=1, cuda_graphs=False), loop=RULES.loop).run(
            [GenRequest(row_id="x", prompt_ids=tuple(chat.user_ids(chat.for_spec(qwen.spec), tok, p.context + "\n\nt60",
                                                                       thinking=flag))
                        + tail, messages=None, thinking=flag, max_new=12 - len(tail),
                        sampling=THINK if flag else NOTHINK, seed=item_seed(0, str(10 + i)),
                        stop_ids=frozenset(h.stop_ids))],
            lambda r, keep=keep: keep("x", r), done=frozenset())
        assert got[p.id].thinking == flag and got[p.id].ids == one["x"].ids and got[p.id].seed_index == 10 + i
        assert got[p.id].served["revision"] == qwen.spec.revision
    ensure(h, prompts, index, gen, tok, qwen.spec)
    assert calls == [[p.id for p in prompts]]                     # a complete set generates nothing


# ------------------------------------------------------------------------------------------------- rate limiter
_LIMITER_CHILD = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    from kvt.gen.ratelimit import RateLimiter
    lim = RateLimiter("ep", int(sys.argv[2]), Path(sys.argv[1]))
    out = []
    for _ in range(int(sys.argv[3])):
        lim.wait()
        out.append(time.time())
    print(json.dumps(out))
""")


def test_rate_limiter_spaces_two_processes(tmp_path: Path) -> None:
    rpm, n = 1200, 6                                            # 0.05 s between starts
    repo = Path(__file__).resolve().parents[2]
    procs = [subprocess.Popen([sys.executable, "-c", _LIMITER_CHILD, str(tmp_path), str(rpm), str(n)],
                              stdout=subprocess.PIPE, text=True, cwd=repo) for _ in range(2)]
    starts = sorted(t for p in procs for t in json.loads(p.communicate(timeout=60)[0]))
    assert all(p.returncode == 0 for p in procs) and len(starts) == 2 * n
    # The span, not each gap: a loaded host wakes a sleeper late (two starts land close), but reserved slots are
    # 0.05 s apart, so 2n starts span >= (2n - 1) * 0.05 s; per-process spacing would span only (n - 1) * 0.05 s.
    assert starts[-1] - starts[0] >= 0.8 * (2 * n - 1) * 0.05, starts


def test_rate_limiter_backoff(tmp_path: Path) -> None:
    now = [100.0]
    slept: list[float] = []
    lim = RateLimiter("ep", 60, tmp_path, clock=lambda: now[0], sleep=slept.append)
    lim.wait()
    lim.wait()
    assert slept == [1.0]                                       # 60 rpm: the second start waits 1 s
    lim.backoff(30.0)
    lim.wait()
    assert slept[-1] == pytest.approx(30.0)


def test_strict_check_with_prior_turns(qwen: TinyModel, tmp_path: Path) -> None:
    """A chat row's request (lily-merge decision 6b): prior turns + a new user turn, sent as messages and checked to
    re-encode (``chat.conversation_ids``) to the prompt ids."""
    tok, fmt = chat_tok(qwen.spec), chat.for_spec(qwen.spec)
    hist = [chat.Message("user", "t17 t18"), chat.Message("assistant", "t19", reasoning="t21")]
    ids, _split = chat.conversation_ids(fmt, tok, hist, "t20", thinking=True)
    msgs = (*(m.as_api() for m in hist), {"role": "user", "content": "t20"})
    r = GenRequest(row_id="h", prompt_ids=tuple(ids), messages=msgs, thinking=True, max_new=50, sampling=THINK, seed=7,
                   stop_ids=chat.stop_ids(fmt, tok), strict_prompt_ids=True)
    fake = FakeOpenRouter()
    assert run(generator(qwen.spec, fake, tmp_path), [r])["h"].finish == "stop"
    assert fake.calls[0]["messages"] == [dict(m) for m in msgs]
    with pytest.raises(ValueError, match="re-encode"):
        run(generator(qwen.spec, FakeOpenRouter(), tmp_path), [replace(r, prompt_ids=tuple(ids[:-1]))])
    with pytest.raises(ValueError, match="final user"):
        run(generator(qwen.spec, FakeOpenRouter(), tmp_path), [replace(r, messages=msgs[:2])])


def test_rows_reused_from_stored_sets(glm: TinyModel, tmp_path: Path) -> None:
    """Restore as much as possible, generate the rest (``reuse_rows``): a re-keyed set takes every stored row (hot or
    durable) of the same receiver / chat format / sampling whose generation-prompt sha and flag match, generates only
    the others, and records the reuse in its header notes and each row's ``served``; a longer stored turn is cut to the
    new budget; a changed prompt is never reused."""
    import shutil

    tok = chat_tok(glm.spec)
    ep = BackendId(kind="openrouter", endpoint=endpoint(glm.spec.name))

    def header(sha: str, cap: int = 40):  # noqa: ANN202
        return plan_header(glm.spec, ep, prompt_set="p", prompt_sha=sha, cap=cap, index_rule="prompt_order",
                           rules=RULES, tok=tok)

    def fill(h, prompts) -> list[str]:  # noqa: ANN001
        fake = FakeOpenRouter()
        ensure(h, prompts, extend_seed_index(read_index_map(h), [p.id for p in prompts]),
               generator(glm.spec, fake, tmp_path), tok, glm.spec)
        return [b["messages"][0]["content"] for b in fake.calls]

    a = header("abc")
    assert len(fill(a, rows(4))) == 4
    got_a = read_answers(a)
    b = header("def")                                            # another prompt-set sha: another key
    assert b.answers_key != a.answers_key
    assert fill(b, rows(6)) == ["t24 t25\n\nt60", "t25 t26\n\nt60"]   # only the two new prompts generated
    got_b = read_answers(b)
    for rid, r in got_a.items():
        q = got_b[rid]
        assert (q.ids, q.finish, q.seed_index, q.prompt_sha) == (r.ids, r.finish, r.seed_index, r.prompt_sha)
        assert q.served[REUSED] == a.answers_key and q.served["reused_rid"] == rid
    assert REUSED not in got_b["code-4"].served
    assert any(f"reused 4 rows of answer set {a.answers_key}" in n for n in read_header(glm.spec.name,
                                                                                         b.answers_key).notes)
    # durable sets count too; a smaller cap cuts longer turns to its budget (finish "length")
    hot, durable = tmp_path / "hot" / "policy", tmp_path / "durable" / "policy"
    durable.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(hot), str(durable))
    c = header("ghi", cap=5)
    budget = 5 - len(c.tail_ids["think"])
    assert fill(c, rows(6)) == []
    for rid, r in read_answers(c).items():
        full = got_b[rid].ids
        assert r.ids == full[:budget] and r.finish == ("length" if len(full) > budget else got_b[rid].finish)
    # a changed prompt (same ids, other instruction) is generated, never reused
    changed = [replace(p, instruction="\n\nt61") for p in rows(2)]
    assert len(fill(header("jkl"), changed)) == 2
