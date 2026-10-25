"""Choice mode on the toy adapter: boundary-forward option scoring equals a full forward and leaves the prefix
cache unchanged, option batching is exact, the letter option mass, a mapped prefix through an identity map equals the native prefix, and run_choice rows."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from h_evals_util import RULES, TEMPLATES, ChatTok, FakeBench, identity_map, item, make_spec
from torch.nn import functional as F

from kvt.config.schema import BackendId, SpeedConfig
from kvt.evals import benches
from kvt.evals.arms import MappedPrefix, NativePrefix
from kvt.evals.base import ArmId, ResultRow
from kvt.evals.choice import option_scores
from kvt.evals.protocol import build_prompt
from kvt.evals.run import Loaded, run_loaded
from kvt.store.rowlog import read_with_shards
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig

CFG = FakeConfig(layers=2, hidden=24, heads=2, kv_heads=1, head_dim=8, vocab=61, seed=3)
TOK = ChatTok(61)
LETTERS = replace(TEMPLATES, continuation="{option}")   # the char-level toy tokenizer: " A" would be 2 tokens


@pytest.fixture(scope="module")
def adapter():
    return FakeAdapter.build(CFG)


def spec(**kw):  # noqa: ANN003
    base = dict(mode="choice", format="option_nll", thinking=False, budget_first=None, budget_retry=None,
                sampling=None, scorer=None, prompt=TEMPLATES)
    return make_spec(**{**base, **kw})


def reference_nll(adapter, ids, option):  # noqa: ANN001, ANN201
    """Mean NLL of ``option`` after ``ids`` from one full forward."""
    seq = torch.tensor([list(ids) + list(option)])
    out = adapter.forward(seq, adapter.new_cache(), position_ids=torch.arange(seq.shape[1])[None],
                          logits_to_keep=len(option) + 1)
    logits = out.logits[0, :-1].float()
    return float(F.cross_entropy(logits, torch.tensor(option), reduction="mean"))


def test_option_scores_equal_full_forward(adapter):
    it = item(1, n_opts=4)
    p = build_prompt(spec(), it, adapter.spec, TOK, qonly=False)
    cache = NativePrefix("k", p.ids[:p.context_len]).build(adapter)
    nll, mass = option_scores(adapter, cache, p, option_batch=None)
    assert cache.get_seq_length() == p.context_len                       # the shared prefix is not extended
    ref = [reference_nll(adapter, p.ids, o) for o in p.options]
    assert nll == pytest.approx(ref, abs=1e-4) and mass is None
    one_by_one, _ = option_scores(adapter, cache, p, option_batch=1)
    assert one_by_one == pytest.approx(nll, abs=1e-6)


def test_letters_mass(adapter):
    p = build_prompt(spec(format="letters", prompt=LETTERS), item(2), adapter.spec, TOK, qonly=False)
    assert all(len(o) == 1 for o in p.options)
    cache = NativePrefix("k", p.ids[:p.context_len]).build(adapter)
    nll, mass = option_scores(adapter, cache, p, option_batch=None)
    seq = torch.tensor([list(p.ids)])
    logits = adapter.forward(seq, adapter.new_cache(), position_ids=torch.arange(seq.shape[1])[None]).logits[0, -1]
    probs = logits.float().softmax(-1)
    assert mass == pytest.approx(float(sum(probs[o[0]] for o in p.options)), abs=1e-5)
    assert nll == pytest.approx([-float(torch.log(probs[o[0]])) for o in p.options], abs=1e-4)


def test_mapped_identity_prefix_equals_native(adapter):
    p = build_prompt(spec(format="letters", prompt=LETTERS), item(3), adapter.spec, TOK, qonly=False)
    ids = p.ids[:p.context_len]
    native, _ = option_scores(adapter, NativePrefix("n", ids).build(adapter), p, option_batch=None)
    mapped_cache = MappedPrefix("m", ids, source=adapter, slot_map=identity_map(adapter), map_dtype="fp32").build(adapter)
    mapped, _ = option_scores(adapter, mapped_cache, p, option_batch=None)
    assert mapped == pytest.approx(native, abs=1e-4)


def test_run_choice_rows_and_resume(roots, adapter, monkeypatch):
    items = [item(i, doc=f"d{i // 2}", gold="ABC"[i % 3]) for i in range(4)]
    monkeypatch.setitem(benches.BENCHES, "fakebench",
                        FakeBench(name="fakebench", eval_items=items))
    arm = ArmId(kind="native", label="native:receiver", model=adapter.spec.name, backend=BackendId(kind="hf"))
    loaded = Loaded(model=adapter.spec, tok=TOK, decoder=adapter, served={"revision": "r"})
    s = spec(format="letters", task_splits=False, prompt=LETTERS)

    def go(n):  # noqa: ANN001, ANN202
        return run_loaded(s, arm, loaded, models={adapter.spec.name: adapter.spec}, n=n, items="eval", shard=None,
                          n_shards=1, speed=SpeedConfig(), rules=RULES)

    path = go(3)
    _, rows = read_with_shards(path)
    assert sorted(rows) == ["it0|first", "it1|first", "it2|first"]
    r = ResultRow.from_json(rows["it0|first"])
    assert r.pred in "ABC" and r.correct == (r.pred == "A") and r.option_mass is not None and r.option_nll is None
    assert r.finish is None and r.sampler is None and r.context_tokens > 0 and r.served == {"revision": "r"}
    path = go(4)
    _, rows = read_with_shards(path)
    assert len(rows) == 4 and rows["it0|first"] == r.to_json()


def test_option_scores_halve_width_on_oom(adapter, monkeypatch):
    """An OOM in a multi-option forward caps the width at half of it and retries the group: the same NLLs; at one
    option per forward the OOM is raised."""
    from kvt.evals.choice import OptionWidth

    it = item(1, n_opts=4)
    p = build_prompt(spec(), it, adapter.spec, TOK, qonly=False)
    cache = NativePrefix("k", p.ids[:p.context_len]).build(adapter)
    want, _ = option_scores(adapter, cache, p, option_batch=None)
    real, widths = adapter.prefill, []

    def prefill(ids, **kw):  # noqa: ANN001, ANN003, ANN202
        widths.append(ids.shape[0])
        if ids.shape[0] > 1:
            raise torch.OutOfMemoryError("CUDA out of memory (fake)")
        return real(ids, **kw)

    monkeypatch.setattr(adapter, "prefill", prefill)
    width = OptionWidth(4)
    got, _ = option_scores(adapter, cache, p, option_batch=width)
    assert got == pytest.approx(want, abs=1e-6)
    assert widths[:3] == [4, 2, 1] and width.cap == 1
    monkeypatch.setattr(adapter, "prefill", lambda ids, **kw: (_ for _ in ()).throw(
        torch.OutOfMemoryError("CUDA out of memory (fake)")))
    with pytest.raises(torch.OutOfMemoryError):
        option_scores(adapter, cache, p, option_batch=OptionWidth(1))
