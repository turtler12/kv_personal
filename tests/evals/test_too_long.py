"""Items too long for their backend: one terminal ``too_long`` row and no request (hf, OpenRouter, vLLM; decided
before sending, or from the backend's refusal), stored rows reused under the same key, an export skips them and its
decode completes, scoring leaves them unscored and nothing pending."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
from h_evals_util import ChatTok, FakeBench, Scripted, item, make_spec, rules_with
from test_vllm_backend_e2e import ARM as VARM
from test_vllm_backend_e2e import FULL, MODELS, RECV, SMAP, SRV, SpyGenerator, served  # noqa: F401
from test_vllm_server import FakeServer

from kvt.config.schema import BackendId, OpenRouterEndpoint, SpeedConfig
from kvt.evals import benches
from kvt.evals import run as R
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.generate import TOO_LONG, too_long_error
from kvt.evals.lengths import item_length, request_limit
from kvt.evals.protocol import build_prompt, head_ids
from kvt.gen import vllm as V
from kvt.gen.base import GenResult
from kvt.maps import bridge
from kvt.scoring.score import score_result
from kvt.store.rowlog import read_rowlog, read_with_shards
from tests.fakes.fake_adapter import FakeConfig, FakeMlaAdapter, fake_spec

MODEL = fake_spec(FakeConfig())
TOK = ChatTok(61)
RULES = rules_with(context_cap=200)
SPEC = make_spec(budget_retry=None)
LONG = "it5"
OPENROUTER_REFUSAL = ("This endpoint's maximum context length is 1048576 tokens. However, you requested about "
                      "1162124 tokens (1160076 of text input, 2048 in the output).")
VLLM_REFUSAL = ("HTTP 400: {\"object\":\"error\",\"message\":\"This model's maximum context length is 10000 tokens. "
                "However, you requested 10450 tokens\"}")


def answer(req):  # noqa: ANN001, ANN201
    return [11, 12, 2], "Answer: B<|im_end|>", "stop"


@pytest.fixture
def bench(monkeypatch):  # noqa: ANN001, ANN201
    items = [item(i, doc=f"d{i % 2}") for i in range(5)] + [item(5, doc="long", context="long text. " * 60)]
    b = FakeBench(name="fakebench", task="fake", eval_items=items, tasks={"task_train": [], "task_val": []})
    monkeypatch.setitem(benches.BENCHES, "fakebench", b)
    return b


def needs(bench, model=MODEL, spec=SPEC) -> dict[str, int]:  # noqa: ANN001
    return {it.id: item_length(spec, build_prompt(spec, it, model, TOK, qonly=False)).need for it in bench.eval_items}


def limit_between(bench, model=MODEL, spec=SPEC) -> int:  # noqa: ANN001
    """A context every item but LONG fits."""
    n = needs(bench, model, spec)
    short = max(v for k, v in n.items() if k != LONG)
    assert short < n[LONG]
    return short


def run(arm: ArmId, gen, models, spec=SPEC, ids=None):  # noqa: ANN001, ANN201
    """The pipeline path: the node's own item set (``ids``), no window cut."""
    model = models[arm.model]
    loaded = R.Loaded(model=model, tok=TOK, generator=gen)
    work = R.EvalWork(spec, "eval", 6, ids=tuple(f"it{i}" for i in range(6)) if ids is None else ids)
    return R.run_works([work], arm, loaded, models=models, speed=SpeedConfig(), rules=RULES, code_commit="abc")[0]


def rows_of(path):  # noqa: ANN001, ANN201
    return {rid: ResultRow.from_json(r) for rid, r in read_with_shards(path)[1].items()}


def check_too_long(rows, spec=SPEC) -> None:  # noqa: ANN001
    r = rows[f"{LONG}|first"]
    assert (r.finish, r.text, r.score, r.correct, r.gen_tokens, r.max_new) == (TOO_LONG, None, None, None, 0,
                                                                              spec.budget_first)
    assert f"{LONG}|retry" not in rows and all(x.finish != TOO_LONG for k, x in rows.items() if not k.startswith(LONG))


def test_hf_over_context_max_writes_one_row_and_sends_nothing(roots, bench) -> None:  # noqa: ANN001
    model = replace(MODEL, context_max=limit_between(bench))
    arm = ArmId(kind="native", label="native:receiver", model=model.name, backend=BackendId(kind="hf"))
    gen = Scripted(answer)
    path = run(arm, gen, {model.name: model})
    rows = rows_of(path)
    assert len(rows) == 6 and LONG not in {c.row_id.split("|")[0] for c in gen.calls}
    check_too_long(rows)
    again = Scripted(answer)                                   # terminal: a rerun asks nothing
    assert run(arm, again, {model.name: model}) == path and again.calls == []
    s = score_result(SPEC, path, items={it.id: it for it in bench.eval_items}, rules=RULES)
    assert (s.rows, s.pending) == (5, 0)                        # unscored, never pending


def endpoint(**kw) -> OpenRouterEndpoint:  # noqa: ANN003
    return OpenRouterEndpoint(name="ep", model=MODEL.name, slug="x/y", provider="p", quantization="fp8", reasoning={},
                              effort="high", thinking_modes=("on", "off"), reasoning_returned="full", rpm=10,
                              workers=1, **kw)


class Refusing(Scripted):
    """Scripted, but ``refuse`` row ids fail with the backend's ``error`` message."""

    def __init__(self, script, refuse: set[str], error: str, **kw) -> None:  # noqa: ANN001, ANN003
        super().__init__(script, **kw)
        self.refuse, self.error = refuse, error

    def run(self, reqs, sink, *, done):  # noqa: ANN001, ANN201
        rest = []
        for r in reqs:
            if r.row_id.split("|")[0] in self.refuse:
                self.calls.append(r)
                sink(GenResult(row_id=r.row_id, ids=(), text="", finish="error", prompt_tokens=0,
                               prompt_tokens_local=len(r.prompt_ids), gen_tokens=0, served={}, error=self.error))
            else:
                rest.append(r)
        super().run(rest, sink, done=done)


def test_openrouter_refusal_adds_too_long_rows_beside_the_stored_ones(roots, bench) -> None:  # noqa: ANN001
    """The DSv4 natives: kvt's own count fits, OpenRouter's estimate does not. A failed run leaves 5 rows; the next
    run keeps them byte for byte under the same key, asks only the long item once and records it too_long."""
    arm = ArmId(kind="native", label="native:receiver", model=MODEL.name,
                backend=BackendId(kind="openrouter", endpoint=endpoint()))
    models = {MODEL.name: MODEL}
    assert max(needs(bench).values()) <= request_limit(arm, models)          # nothing decided before sending
    pin = {"slug": "x/y-2026", "provider": "p", "quantization": "fp8"}
    first = run(arm, Refusing(answer, {LONG}, "HTTP 502: upstream", served=pin), models)
    _, before = read_rowlog(first)
    assert sorted(before) == [f"it{i}|first" for i in range(5)]               # the long item stays pending
    gen = Refusing(answer, {LONG}, OPENROUTER_REFUSAL, served=pin)
    path = run(arm, gen, models)
    assert path == first and [c.row_id for c in gen.calls] == [f"{LONG}|first"]
    header, after = read_rowlog(path)
    assert all(after[k] == v for k, v in before.items()) and header["served_pin"] == pin
    check_too_long(rows_of(path))
    again = Refusing(answer, set(), "", served=pin)
    run(arm, again, models)
    assert again.calls == []


def test_openrouter_endpoint_context_decides_before_sending(roots, bench) -> None:  # noqa: ANN001
    ep = endpoint(context=limit_between(bench), chars_per_token=3.8)
    arm = ArmId(kind="native", label="native:receiver", model=MODEL.name,
                backend=BackendId(kind="openrouter", endpoint=ep))
    gen = Scripted(answer, served={"slug": "x/y-2026", "provider": "p", "quantization": "fp8"})
    path = run(arm, gen, {MODEL.name: MODEL})
    assert LONG not in {c.row_id.split("|")[0] for c in gen.calls}
    check_too_long(rows_of(path))
    assert read_rowlog(path)[0]["served_pin"]["slug"] == "x/y-2026"          # the pin comes from a served row


def test_refusal_messages() -> None:
    assert too_long_error(OPENROUTER_REFUSAL) and too_long_error(VLLM_REFUSAL)
    assert not too_long_error("HTTP 500: boom") and not too_long_error(None)


# -- vLLM (fake server)
def _vllm(served, bench, *, spec=SPEC):  # noqa: ANN001, ANN202, F811
    """The e2e server with ``max_model_len`` between the short items and LONG (its served record to match)."""
    mml = limit_between(bench, RECV, spec)
    srv = replace(SRV, max_model_len=mml)
    rec = V.run_dir(SRV) / V.SERVED
    rec.write_text(json.dumps({**json.loads(rec.read_text()), "max_model_len": str(mml)}))
    return srv, replace(VARM, backend=BackendId(kind="vllm", server=srv))


def test_vllm_over_max_model_len_writes_one_row_and_sends_nothing(roots, bench, served) -> None:  # noqa: ANN001, F811
    bridge.save_head_slots(FULL, head_ids(SPEC, RECV, TOK, True))
    srv, arm = _vllm(served, bench)
    assert request_limit(arm, MODELS) == srv.max_model_len
    fake = FakeServer()
    g = SpyGenerator(srv, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(RECV),
                     client=httpx.Client(transport=httpx.MockTransport(fake)))
    loaded = R.Loaded(model=RECV, tok=TOK, source=FULL, slot_map=SMAP, generator=g)
    work = R.EvalWork(SPEC, "eval", 6, ids=tuple(f"it{i}" for i in range(6)))
    path = R.run_works([work], arm, loaded, models=MODELS, speed=SpeedConfig(), rules=RULES, code_commit="abc")[0]
    sent = {b["user"].split("/", 1)[1].split("|")[0] for b in fake.bodies}
    assert sent == {f"it{i}" for i in range(5)} and LONG not in {r.row_id.split("|")[0] for r in g.seen}
    check_too_long(rows_of(path))


def test_export_skips_a_too_long_document_and_its_decode_completes(roots, bench, served, tmp_path) -> None:  # noqa: ANN001, F811
    """The export builds files for the items that fit (ExportBody passes those ids); the decode of every item writes
    LONG's too_long row with no file and no request."""
    bridge.save_head_slots(FULL, head_ids(SPEC, RECV, TOK, True))
    srv, arm = _vllm(served, bench)
    out = tmp_path / "export"
    exp = V.PrefixExporter(out, FakeMlaAdapter.layout_only(RECV), chunk=srv.build_chunk, index=out / "items-screen.json")
    loaded = R.Loaded(model=RECV, tok=TOK, decoder=exp.receiver, source=FULL, slot_map=SMAP, generator=exp)
    fits = tuple(f"it{i}" for i in range(5))
    R.run_works([R.EvalWork(SPEC, "eval", 6, ids=fits)], arm, loaded, models=MODELS, speed=SpeedConfig(),
                rules=RULES, code_commit="abc")
    idx = json.loads((out / "items-screen.json").read_text())
    assert sorted(idx["files"]) == list(fits) and idx["deferred"] == 0 and len(exp.built) == 2
    fake = FakeServer()
    g = SpyGenerator(srv, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(RECV),
                     client=httpx.Client(transport=httpx.MockTransport(fake)), files=out)
    dec = R.Loaded(model=RECV, tok=TOK, source=R._Unbuilt("map:scaled"), slot_map=R._Unbuilt("map:scaled"),  # type: ignore[arg-type]
                   generator=g)
    work = R.EvalWork(SPEC, "eval", 6, ids=(*fits, LONG))
    path = R.run_works([work], arm, dec, models=MODELS, speed=SpeedConfig(), rules=RULES, code_commit="abc")[0]
    rows = rows_of(path)
    assert len(rows) == 6 and len(fake.bodies) == 5 and not list(out.glob("*.safetensors"))
    check_too_long(rows)


def test_vllm_refusal_is_a_too_long_row(roots, bench, served) -> None:  # noqa: ANN001, F811
    """The safety net: a server that refuses the length (another limit than kvt's count) gives the same row."""

    class Refuses(FakeServer):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/completions" and f"{LONG}|" in json.loads(request.content)["user"]:
                return httpx.Response(400, json={"object": "error", "message": "This model's maximum context length "
                                                 "is 10000 tokens. However, you requested 10450 tokens"})
            return super().__call__(request)

    bridge.save_head_slots(FULL, head_ids(SPEC, RECV, TOK, True))
    g = SpyGenerator(SRV, tok=TOK, loop=RULES.loop, receiver=FakeMlaAdapter.layout_only(RECV),
                     client=httpx.Client(transport=httpx.MockTransport(Refuses())))
    loaded = R.Loaded(model=RECV, tok=TOK, source=FULL, slot_map=SMAP, generator=g)
    work = R.EvalWork(SPEC, "eval", 6, ids=tuple(f"it{i}" for i in range(6)))
    path = R.run_works([work], VARM, loaded, models=MODELS, speed=SpeedConfig(), rules=RULES, code_commit="abc")[0]
    check_too_long(rows_of(path))
