"""Engines (``kvt/engine/{padded,ring}.py``) through ``LocalGenerator.from_adapter``:

* greedy decoding equals HF ``generate`` on the tiny checkpoints (GQA ring, MLA padded), with near-tie divergence
  allowed exactly as in the adapter contract;
* sampled tokens depend only on (seed, logits): identical for every slot count and request order;
* stop ids, out-of-budget ends, ``done`` skipping, prefix reuse across consecutive same-document requests;
* the bucket planner sizes decode states from THIS pass's requests.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import torch

from kvt.config.load import load_globals
from kvt.config.schema import Sampling, SpeedConfig
from kvt.engine.base import item_seed
from kvt.engine.padded import LOOKAHEAD, PaddedEngine, _Row, is_looping, plan_buckets
from kvt.evals.arms import NativePrefix
from kvt.gen.base import GenRequest, GenResult
from kvt.gen.local import LocalGenerator
from kvt.models import registry
from kvt.models.base import ModelAdapter, NativeCache, Placement
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig, FakeMlaAdapter
from tests.fixtures.tiny_models import REL_TOL, build

CPU = Placement(devices=("cpu",))
LOOP = load_globals().loop
THINK = Sampling(temperature=0.6, top_p=0.95, top_k=20)
NOTHINK = Sampling(temperature=0.7, top_p=0.8, top_k=20)


@pytest.fixture(scope="module")
def roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


def _req(rid: str, prompt: list[int], max_new: int, *, sampling: Sampling | None = None, seed: int = 0,
         stop: frozenset[int] = frozenset(), prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                      sampling=sampling, seed=seed, stop_ids=stop, prefix=prefix)   # type: ignore[arg-type]


def _run(adapter: ModelAdapter, reqs: list[GenRequest], *, slots: int | str = "auto",
         done: frozenset[str] = frozenset()) -> dict[str, GenResult]:
    gen = LocalGenerator.from_adapter(adapter, speed=SpeedConfig(ring_slots=slots, cuda_graphs=False), loop=LOOP)
    out: dict[str, GenResult] = {}
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, r), done=done)
    gen.close()
    return out


def _prompts(n: int, seed: int, lens: tuple[int, ...], vocab: int, low: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(low, vocab, (lens[i % len(lens)],), generator=g).tolist() for i in range(n)]


# ------------------------------------------------------------------------------------------------- greedy == HF
def _near_tie_equal(got: list[int], ref: list[int], ref_logits: torch.Tensor, tol: float, what: str) -> int:
    """Equal tokens until a near-tie of the reference (then stop comparing); returns the steps compared equal."""
    assert len(got) == len(ref), what
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        if g != r:
            row = ref_logits[i]
            assert float(row[r] - row[g]) <= tol * float(row.abs().max()), f"{what}: step {i}: {got} vs {ref}"
            return i
    return len(ref)


@pytest.mark.parametrize("name", ["qwen3", "mistral3", "glm4_moe_lite", "glm_moe_dsa"])
def test_greedy_equals_hf_generate(name: str, roots: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    from transformers import GenerationConfig

    fx = build(name, tmp_path_factory.mktemp("tiny"))
    adapter = registry.adapter_class(fx.spec.adapter).load(fx.spec, CPU)
    dtype = next(adapter.model.parameters()).dtype
    prompts = [fx.ids(n, s).tolist() for n, s in ((17, 1), (9, 2), (23, 3), (12, 4))]
    n_new = 8
    res = _run(adapter, [_req(f"r{i}", p, n_new) for i, p in enumerate(prompts)], slots=2)
    ref = fx.reference(dtype)
    gc = GenerationConfig(do_sample=False, max_new_tokens=n_new, min_new_tokens=0, output_logits=True,
                          return_dict_in_generate=True, pad_token_id=fx.pad_id, eos_token_id=None)
    ref.generation_config = GenerationConfig(eos_token_id=None, pad_token_id=fx.pad_id)
    agreed = 0
    for i, p in enumerate(prompts):
        with torch.no_grad():
            out = ref.generate(torch.tensor([p]), generation_config=gc)
        want = out.sequences[0, len(p):].tolist()
        r = res[f"r{i}"]
        assert r.finish == "length" and r.gen_tokens == n_new and r.prompt_tokens_local == len(p)
        agreed += _near_tie_equal(list(r.ids), want, torch.cat(out.logits).float(), REL_TOL[dtype], f"{name} r{i}")
        assert r.served["revision"] == fx.spec.revision and r.served["gpu"] == "cpu"
    assert agreed >= len(prompts) * n_new // 2, f"{name}: only {agreed} steps compared before near-ties"


# ------------------------------------------------------------------------------------------------- streams
@pytest.mark.parametrize("cls", [FakeAdapter, FakeMlaAdapter])
def test_streams_independent_of_slots_and_order(cls: type[FakeAdapter]) -> None:
    a = cls.build(FakeConfig(family=cls.kind, seed=5))
    prompts = _prompts(6, 0, (5, 11, 3, 8), a.cfg.vocab, 4)
    reqs = [_req(f"r{i}", p, 12, sampling=THINK if i % 2 else NOTHINK, seed=item_seed(0, str(i)))
            for i, p in enumerate(prompts)]
    base = _run(a, reqs, slots=1)
    for slots in (2, 6):
        got = _run(a, reqs, slots=slots)
        assert {k: v.ids for k, v in got.items()} == {k: v.ids for k, v in base.items()}, f"slots {slots}"
    rev = _run(a, list(reversed(reqs)), slots=3)
    assert {k: v.ids for k, v in rev.items()} == {k: v.ids for k, v in base.items()}
    # the stream decides the draw: another seed gives other tokens
    other = _run(a, [_req("r0", prompts[0], 12, sampling=NOTHINK, seed=item_seed(1, "0"))], slots=1)
    assert other["r0"].ids != base["r0"].ids


def test_sampling_matches_manual_stream_loop() -> None:
    """One row through the engine == a plain loop: full forward, ``sample`` with u[i] of the item stream."""
    from kvt.engine.base import sample, uniforms

    a = FakeAdapter.build(FakeConfig(family="gqa", seed=9))
    prompt = _prompts(1, 3, (7,), a.cfg.vocab, 4)[0]
    seed = item_seed(0, "q7")
    got = _run(a, [_req("q", prompt, 10, sampling=THINK, seed=seed)], slots=1)["q"].ids
    stream, seq, want = uniforms(seed, 10), list(prompt), []
    p = [torch.tensor([v]) for v in (THINK.temperature, THINK.top_p, THINK.top_k)]
    for i in range(10):
        with torch.no_grad():
            out = a.forward(torch.tensor([seq]), a.new_cache(), position_ids=torch.arange(len(seq))[None])
        t = int(sample(out.logits[:, -1].float(), stream[i:i + 1], *p, THINK.top_k)[0])
        want.append(t)
        seq.append(t)
    assert list(got) == want


PEN = Sampling(temperature=1.0, top_p=0.95, top_k=20, min_p=0.05, presence_penalty=2.0)   # Qwen3.5-like + min_p


def _ref_draw(logits: torch.Tensor, generated: list[int], u: float, s: Sampling) -> int:
    """vLLM order, written independently of ``kvt.engine.base``: presence penalty on the generated ids (not the
    prompt), temperature, min-p on the full softmax, top-k, top-p, inverse CDF (old ``reason._pick`` rule)."""
    x = logits.float().clone()
    for t in set(generated):
        x[t] -= s.presence_penalty
    x = x / s.temperature
    p = torch.softmax(x, -1)
    x = x.masked_fill(p < s.min_p * p.max(), float("-inf"))
    vals, idx = torch.topk(x, s.top_k)
    probs = torch.softmax(vals, -1)
    probs = probs * (torch.cumsum(probs, -1) - probs < s.top_p)
    cdf = torch.cumsum(probs, -1) / probs.sum()
    return int(idx[min(int((cdf < torch.tensor(u, dtype=cdf.dtype)).sum()), s.top_k - 1)])


def test_presence_penalty_and_min_p_match_reference_loop() -> None:
    """A penalised row through the engine == a plain loop with :func:`_ref_draw` (u[i] of the item stream); the
    penalty changes the draw; rows of other profiles in the same stream (any slot count / order, a penalised
    follow-up joining an unpenalised stream) draw exactly as alone."""
    from kvt.engine.base import uniforms

    a = FakeAdapter.build(FakeConfig(family="gqa", seed=9))
    prompt = _prompts(1, 3, (7,), a.cfg.vocab, 4)[0]
    seed, n = item_seed(0, "q7"), 24
    got = _run(a, [_req("q", prompt, n, sampling=PEN, seed=seed)], slots=1)["q"].ids
    stream, seq, want = uniforms(seed, n), list(prompt), []
    for i in range(n):
        with torch.no_grad():
            out = a.forward(torch.tensor([seq]), a.new_cache(), position_ids=torch.arange(len(seq))[None])
        t = _ref_draw(out.logits[0, -1], want, float(stream[i]), PEN)
        want.append(t)
        seq.append(t)
    assert list(got) == want
    plain = replace(PEN, presence_penalty=0.0)
    assert _run(a, [_req("q", prompt, n, sampling=plain, seed=seed)], slots=1)["q"].ids != got   # it acts

    prompts = _prompts(6, 0, (5, 11, 3, 8), a.cfg.vocab, 4)
    profiles = [PEN, THINK, None, replace(PEN, presence_penalty=1.0, min_p=0.0), NOTHINK, PEN]
    reqs = [_req(f"r{i}", p, 16, sampling=profiles[i], seed=item_seed(0, str(i))) for i, p in enumerate(prompts)]
    alone = {r.row_id: _run(a, [r], slots=1)[r.row_id].ids for r in reqs}
    for slots, order in ((1, reqs), (2, reqs), (6, list(reversed(reqs))), ("auto", reqs)):
        got_all = _run(a, order, slots=slots)
        assert {k: v.ids for k, v in got_all.items()} == alone, f"slots {slots}"
    follow = reqs[0]
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(ring_slots=2, cuda_graphs=False), loop=LOOP)
    out: dict[str, GenResult] = {}

    def sink(r: GenResult) -> list[GenRequest]:
        out[r.row_id] = r
        return [follow] if r.row_id == "r1" else []

    gen.run([reqs[1], reqs[2]], sink, done=frozenset())   # THINK + greedy rows, then the penalised follow-up
    gen.close()
    assert {k: v.ids for k, v in out.items()} == {k: alone[k] for k in ("r0", "r1", "r2")}


# ------------------------------------------------------------------------------------------------- ends
def test_stop_ids_budget_and_done() -> None:
    a = FakeAdapter.build(FakeConfig(family="gqa", seed=2))
    prompts = _prompts(3, 1, (6, 9, 4), a.cfg.vocab, 4)
    free = _run(a, [_req(f"r{i}", p, 10) for i, p in enumerate(prompts)])
    stop_tok = free["r1"].ids[3]
    first = free["r1"].ids.index(stop_tok)
    res = _run(a, [_req(f"r{i}", p, 10, stop=frozenset({stop_tok})) for i, p in enumerate(prompts)], slots=2)
    r1 = res["r1"]
    assert r1.finish == "stop" and r1.ids == free["r1"].ids[: first + 1] and r1.ids[-1] == stop_tok
    for k in ("r0", "r2"):
        if stop_tok not in free[k].ids:
            assert res[k].finish == "length" and len(res[k].ids) == 10 and res[k].ids == free[k].ids
    skipped = _run(a, [_req(f"r{i}", p, 10) for i, p in enumerate(prompts)], done=frozenset({"r0", "r2"}))
    assert set(skipped) == {"r1"}


def test_loop_rule() -> None:
    assert (LOOP.min_period, LOOP.max_period, LOOP.repeats, LOOP.check_every) == (4, 256, 3, 256)   # old reason
    assert is_looping([1, 2, 3, 4] * 3, LOOP)
    assert not is_looping([1, 2, 3, 4] * 2 + [1, 2, 3], LOOP)
    assert not is_looping(list(range(40)), LOOP)
    assert not is_looping([1, 2, 3] * 5, LOOP) and is_looping([1, 2, 3] * 5, replace(LOOP, min_period=3))
    toks = [5, 6, 7, 8] * (LOOP.check_every // 4)
    row = _Row(_req("x", [1, 2], 10 * LOOP.check_every), None)
    assert not any(row.push(t) for t in toks)       # answer sets / rollouts keep loops
    row = _Row(_req("x", [1, 2], 10 * LOOP.check_every), LOOP)
    ends = [row.push(t) for t in toks]              # eval rows stop at a loop
    assert ends[-1] and not any(ends[:-1]) and row.finish == "length"
    a = FakeAdapter.build(FakeConfig(family="gqa", seed=2))
    stops = replace(_req("s", [5, 6], 2 * LOOP.check_every), stop_loops=True)
    with pytest.MonkeyPatch.context() as mp:        # every check finds a loop: the row ends at check_every tokens
        mp.setattr("kvt.engine.padded.is_looping", lambda toks, loop: True)
        got = _run(a, [stops, replace(stops, row_id="k", stop_loops=False)])
    assert len(got["s"].ids) == LOOP.check_every and len(got["k"].ids) == 2 * LOOP.check_every


def test_validation() -> None:
    a = FakeAdapter.build()
    with pytest.raises(ValueError, match="max_new"):
        _run(a, [_req("a", [5, 6], 0)])
    with pytest.raises(ValueError, match="duplicate"):
        _run(a, [_req("a", [5, 6], 2), _req("a", [5, 7], 2)])


# ------------------------------------------------------------------------------------------------- prefixes
@dataclass
class _NativePrefix(NativePrefix):
    """A native document prefix that counts its builds (whole or in pieces)."""

    builds: list[str] = field(default_factory=list)

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        self.builds.append(self.key)
        return super().build(receiver, chunk)

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[torch.Tensor]:
        self.builds.append(self.key)
        return super().pieces(receiver, chunk)


@pytest.mark.parametrize("cls", [FakeAdapter, FakeMlaAdapter])
def test_prefix_reuse_equals_plain_prompt(cls: type[FakeAdapter]) -> None:
    a = cls.build(FakeConfig(family=cls.kind, seed=4))
    docs = _prompts(2, 7, (9, 13), a.cfg.vocab, 4)
    questions = _prompts(5, 8, (3, 5, 2), a.cfg.vocab, 4)
    builds: list[str] = []
    prefixes = {d: _NativePrefix(f"doc{d}", tuple(docs[d]), builds) for d in range(2)}
    plan = [(0, 0), (0, 1), (0, 2), (1, 3), (1, 4)]
    with_prefix = [_req(f"q{q}", docs[d] + questions[q], 6, sampling=THINK, seed=item_seed(0, f"q{q}"),
                        prefix=prefixes[d]) for d, q in plan]
    plain = [_req(f"q{q}", docs[d] + questions[q], 6, sampling=THINK, seed=item_seed(0, f"q{q}")) for d, q in plan]
    got = _run(a, with_prefix, slots=2)
    want = _run(a, plain, slots=2)
    assert builds == ["doc0", "doc1"]           # one build per consecutive run of a document
    assert {k: v.ids for k, v in got.items()} == {k: v.ids for k, v in want.items()}
    full = _req("bad", docs[0], 3, prefix=prefixes[0])
    with pytest.raises(ValueError, match="shorter than the prompt"):
        _run(a, [full])


@pytest.mark.parametrize("cls", [FakeAdapter, FakeMlaAdapter])
def test_fixed_state_groups_interleaved_documents(cls: type[FakeAdapter]) -> None:
    """Fixed-capacity states run a bucket's requests by document (first-appearance order): interleaved documents
    build each prefix once, and the rows equal the plain prompts'."""
    a = cls.build(FakeConfig(family=cls.kind, seed=4))
    docs = _prompts(2, 7, (9, 13), a.cfg.vocab, 4)
    questions = _prompts(5, 8, (3, 5, 2), a.cfg.vocab, 4)
    builds: list[str] = []
    prefixes = {d: _NativePrefix(f"doc{d}", tuple(docs[d]), builds) for d in range(2)}
    plan = [(0, 0), (1, 3), (0, 1), (1, 4), (0, 2)]
    with_prefix = [_req(f"q{q}", docs[d] + questions[q], 6, sampling=THINK, seed=item_seed(0, f"q{q}"),
                        prefix=prefixes[d]) for d, q in plan]
    plain = [_req(f"q{q}", docs[d] + questions[q], 6, sampling=THINK, seed=item_seed(0, f"q{q}")) for d, q in plan]
    got = _run(a, with_prefix, slots=2)
    assert builds == ["doc0", "doc1"]
    assert {k: v.ids for k, v in got.items()} == {k: v.ids for k, v in _run(a, plain, slots=2).items()}


# ------------------------------------------------------------------------------------------------- planning
def test_plan_buckets() -> None:
    """Capacities = the bucket's longest need rounded up to 1024; slots = the room at that capacity, or the request
    count rounded up to a power of two when fewer; a class joins the longer bucket when that costs it no slots."""
    reqs = [_req(f"r{i}", [1] * n, m) for i, (n, m) in enumerate([(100, 50), (3000, 1000), (900, 100), (5000, 4096)])]
    fixed = plan_buckets(reqs, bytes_per_token=1, budget_bytes=None, slots=8)   # a fixed slot count: one bucket
    assert [(b.capacity, b.slots, [r.row_id for r in b.reqs]) for b in fixed] == [(9216, 4, ["r0", "r1", "r2", "r3"])]
    # 1 slot at 9216 or 4096 tokens: r1 joins r3's bucket; the short class runs 2 rows at once alone, so it stays apart
    auto = plan_buckets(reqs, bytes_per_token=10, budget_bytes=10 * 2500, slots=None)
    assert [(b.capacity, b.slots, [r.row_id for r in b.reqs]) for b in auto] == [
        (9216, 1, ["r1", "r3"]), (1024, 2, ["r0", "r2"])]
    roomy = plan_buckets(reqs, bytes_per_token=10, budget_bytes=10 * 9216 * 4, slots=None)
    assert [(b.capacity, b.slots) for b in roomy] == [(9216, 4)]
    many = [_req(f"s{i}", [1] * 10, 20) for i in range(100)]
    assert plan_buckets(many, bytes_per_token=1, budget_bytes=10**9, slots=None)[0].slots == 128
    assert plan_buckets(many, bytes_per_token=1, budget_bytes=10 * 1024, slots=None)[0].slots == 10
    assert plan_buckets(many[:5], bytes_per_token=1, budget_bytes=10**9, slots=None)[0].slots == 8
    assert plan_buckets(many[:5], bytes_per_token=1, budget_bytes=6 * 1024, slots=None)[0].slots == 6


def test_plan_buckets_budget_per_group() -> None:
    """A callable budget is asked per candidate bucket: one request whose document prefix leaves no room (a 256k MRCR
    item in a batched stream) gets its own 1-slot bucket, and the other evals' requests keep their wide bucket. The
    whole-queue budget (the old call) made every class 1 slot wide, so all of them merged into ONE 1-slot bucket."""
    long = _req("long", [1] * 8000, 1000)
    short = [_req(f"s{i}", [1] * 10, 20) for i in range(100)]
    reqs = [long, *short]
    whole = plan_buckets(reqs, bytes_per_token=1, budget_bytes=0, slots=None)
    assert [(b.capacity, b.slots, len(b.reqs)) for b in whole] == [(9216, 1, 101)]

    def per_group(group: Sequence[GenRequest]) -> int:
        return 0 if any(r is long for r in group) else 10**9

    split = plan_buckets(reqs, bytes_per_token=1, budget_bytes=per_group, slots=None)
    assert [(b.capacity, b.slots, [r.row_id for r in b.reqs][:2]) for b in split] == [
        (9216, 1, ["long"]), (1024, 128, ["s0", "s1"])]


def test_decode_states_sized_from_this_pass() -> None:
    a = FakeAdapter.build()
    made: list[tuple[int, int]] = []
    orig = a.new_decode_state

    def spy(n_slots: int, capacity: int):  # noqa: ANN202
        made.append((n_slots, capacity))
        return orig(n_slots, capacity)

    a.new_decode_state = spy   # type: ignore[method-assign]
    long_done = _req("long", [5] * 2000, 30)
    short = [_req(f"s{i}", [5 + i] * (4 + i), 6) for i in range(3)]
    eng = PaddedEngine(a, loop=LOOP, slots=4)
    eng.generate([long_done, *short], lambda r: None, done=frozenset({"long"}))
    assert made == [(4, 1024 + LOOKAHEAD)]      # capacity from the 3 pending requests (not 2030), 3 -> 4 slots


def test_fixed_buckets_budget_their_own_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batched stream (several evals in one call): a request whose prefix leaves no pool room runs in its own
    1-slot bucket; the others get the width their own budget allows (before: the whole queue's budget, 0, put every
    request into one 1-slot bucket). Rows are unchanged."""
    from kvt.engine import padded

    a = FakeAdapter.build()
    made: list[tuple[int, int]] = []
    orig = a.new_decode_state

    def spy(n_slots: int, capacity: int):  # noqa: ANN202
        made.append((n_slots, capacity))
        return orig(n_slots, capacity)

    a.new_decode_state = spy   # type: ignore[method-assign]
    long = _req("long", [5] * 2000, 4, sampling=THINK, seed=item_seed(0, "long"))
    short = [_req(f"s{i}", [5 + i] * (4 + i), 6, sampling=THINK, seed=item_seed(0, f"s{i}")) for i in range(3)]
    monkeypatch.setattr(padded, "kv_budget_bytes",
                        lambda adapter, reqs, slots: 0 if any(r.row_id == "long" for r in reqs) else 1 << 40)
    got = _run(a, [long, *short], slots="auto")
    assert made == [(4, 1024 + LOOKAHEAD), (1, 2048 + LOOKAHEAD)]   # the shortest bucket first
    made.clear()
    want = {**_run(a, [long], slots=1), **_run(a, short, slots=4)}
    assert {k: v.ids for k, v in got.items()} == {k: v.ids for k, v in want.items()}


# ------------------------------------------------------------------------------------------------- old engine golden
GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "F-gen" / "old_generate.json"


def test_matches_old_reason_generate(roots: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The old ``kvt.reason.generate`` (tf 4.57, fp32, ``tests/golden/F-gen/capture_old_generate.py``) on the tiny
    Qwen3: identical sampled tokens (per-item streams, 2 slots), greedy tokens (3 slots) and stop handling."""
    import json

    from kvt.models.gqa import GqaAdapter, load_text_model

    gd = json.loads(GOLDEN.read_text())
    fx = build("qwen3", tmp_path_factory.mktemp("tiny"))
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, CPU)
    samp = Sampling(**gd["sampling"])

    def reqs(sampling: Sampling | None, stop: frozenset[int]) -> list[GenRequest]:
        return [_req(str(i), p, gd["budget"], sampling=sampling, seed=item_seed(0, s), stop=stop)
                for i, (p, s) in enumerate(zip(gd["prompts"], gd["seeds"], strict=True))]

    for name, sampling, stop, slots in (("sampled", samp, frozenset(), 2), ("greedy", None, frozenset(), 3),
                                        ("sampled_stop", samp, frozenset({gd["stop_tok"]}), 2)):
        got = _run(a, reqs(sampling, stop), slots=slots)
        for k, want in gd[name].items():
            assert list(got[k].ids) == want["ids"], f"{name} row {k}"
            assert (got[k].finish == "stop") == want["finished"], f"{name} row {k}"
