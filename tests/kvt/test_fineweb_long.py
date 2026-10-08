"""CPU tests for the opt-in long-doc extra pool (kvt/fineweb_long.py, CalibrationSpec.extra_pool)."""

import itertools
import json
import sys
import types
from dataclasses import replace

import pytest

POOL = "rows250k-251k"  # rows [250,000, 251,000)
N_PRIMARY = 400


class _WordTok:
    def __init__(self):
        self.vocab = {}
        self.inv = {}

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
                self.inv[self.vocab[w]] = w
            out.append(self.vocab[w])
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}


def _primary_rows(every=4):
    # every `every`-th row reaches 1024 words (100 eligible docs in 400 rows at every=4); the rest are short
    return [{"id": f"p{i}", "text": f"p{i} " + "w " * (1500 if i % every == 0 else 50)} for i in range(N_PRIMARY)]


def _pool_rows():
    rows = []
    for i in range(1000):
        if i % 10 == 0:
            text = f"x{i} " + "w " * 1500             # long + eligible
        elif i % 10 == 5:
            text = f"y{i} " + "wwwwwwwwww " * 300     # >= min_chars but only ~300 tokens -> ineligible
        else:
            text = f"z{i} short"
        rows.append({"id": f"x{i}", "text": text})
    rows[20] = dict(_primary_rows()[0])  # a duplicate of an eligible primary doc -> skipped in the 2nd tier
    return rows


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    primary = _primary_rows()
    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=lambda *a, **k: iter(primary)))
    from kvt import fineweb_long

    def stream():
        return itertools.chain(({"id": None, "text": ""} for _ in range(250_000)), _pool_rows())

    fineweb_long.build(POOL, min_chars=2048, stream=stream(), log=lambda m: None)
    return fineweb_long, stream


def _spec(n, sel=2, pool=""):
    from kvt.calibration import CalibrationSpec

    return CalibrationSpec(train_sequences=n, selection_prompts=sel, sequence_length=1024, capture_stride=4,
                           scan_limit=N_PRIMARY, extra_pool=pool)


def _names(tok, docs):
    return [tok.inv[d[0]] for d in docs]


def test_existing_preset_keys_unchanged():
    from kvt.calibration import CALIBRATIONS

    expected = {"fineweb-1k": "dcd8e69dec64", "fineweb-16k": "4a1b6e9ae820", "fineweb-16k-s16": "a8a207ad3331",
                "fineweb-16k-s16-n200": "22bdb777d035", "fineweb-16k-s16-n400": "9ad93951a049",
                "fineweb-16k-s16-t4-sel6": "eb52b1620d50"}
    assert {n: CALIBRATIONS[n].key() for n in expected} == expected
    assert all(not s.extra_pool for n, s in CALIBRATIONS.items() if not n.endswith("-x"))


def test_extra_pool_tier_nests_primary_docs(env):
    fineweb_long, _ = env
    from kvt.calibration import select_calibration_tokens

    tok = _WordTok()
    small = select_calibration_tokens(_spec(16), tok)                 # overscan window: 144 of 400 rows
    # same docs when the primary suffices (pool never read), but a different store key
    assert select_calibration_tokens(_spec(16, pool=POOL), tok) == small
    assert _spec(16, pool=POOL).key() != _spec(16).key()
    plain_tr, plain_sel = select_calibration_tokens(_spec(98), tok)   # all 100 primary eligible docs
    with pytest.raises(ValueError, match="raise scan_limit"):
        select_calibration_tokens(_spec(120), tok)                    # primary alone: only 100 eligible
    tr, sel = select_calibration_tokens(_spec(120, pool=POOL), tok)
    docs = tr + sel
    assert len(tr) == 120 and len(sel) == 2
    assert docs[:100] == plain_tr + plain_sel                         # nesting: first docs = the plain spec's
    assert docs[:18] == small[0] + small[1]
    names = _names(tok, docs)
    assert all(n.startswith("p") for n in names[:100])                # whole primary window first
    assert all(n.startswith("x") for n in names[100:])                # then ONLY eligible pool docs
    assert "p0" not in names[100:] and len(set(names)) == len(names)  # pool duplicate of a primary doc skipped
    # the 2nd tier follows the pool's selection-key order, restricted to eligible, non-duplicate docs
    ranked = [e.text.split()[0] for e in fineweb_long.examples(POOL, namespace=_spec(1).namespace, min_tokens=1024)]
    assert names[100:] == [n for n in ranked if n.startswith("x")][:22]
    # selection docs: train first, then selection -> for the bigger spec they come from the pool
    assert all(n.startswith("x") for n in _names(tok, sel))
    # an n-larger spec nests the smaller one too
    tr2, sel2 = select_calibration_tokens(_spec(140, pool=POOL), tok)
    assert (tr2 + sel2)[:122] == docs


def test_short_overscan_reranks_whole_primary_window_first(env, monkeypatch):
    # scarce primary (20 eligible in 400 rows): the 144-row overscan holds < 18 eligible docs, so the
    # extra-pool spec first ranks ALL 400 primary rows (exactly the plain full-window order), then the pool.
    from kvt.calibration import select_calibration_tokens
    from kvt.data import select_deterministic_samples

    rows = _primary_rows(every=20)
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: iter(rows)))
    tok = _WordTok()
    tr, sel = select_calibration_tokens(_spec(30, pool=POOL), tok)
    names = _names(tok, tr + sel)
    spec = _spec(1)
    full = select_deterministic_samples(rows, dataset_name=f"{spec.dataset.dataset_id}/{spec.dataset.name}",
                                        split=spec.dataset.split, count=N_PRIMARY, id_key="id",
                                        namespace=spec.namespace)
    expect = [x.text.split()[0] for x in full.samples if len(x.text.split()) >= 1024]
    assert len(expect) == 20 and names[:20] == expect and all(n.startswith("x") for n in names[20:])


def test_pool_completeness_guard_and_dataset_check(env):
    from kvt.calibration import select_calibration_tokens

    tok = _WordTok()
    short = replace(_spec(130, pool=POOL), sequence_length=512)       # pool only complete for >= 1024 tokens
    select_calibration_tokens(replace(short, train_sequences=10), tok)  # pool not needed -> fine
    with pytest.raises(ValueError, match="complete for"):
        select_calibration_tokens(short, tok)
    with pytest.raises(FileNotFoundError):
        select_calibration_tokens(_spec(130, pool="rows300k-400k"), tok)


def test_disjoint_docs_with_extra_pool(env):
    from kvt.calibration import disjoint_docs, select_calibration_tokens

    tok = _WordTok()
    spec = _spec(90, pool=POOL)                                       # 92 base docs; +13 -> past the primary
    base_tr, base_sel = select_calibration_tokens(spec, tok)
    tr, ho = disjoint_docs(spec, tok, length=1024, n_train=10, n_heldout=3)
    base = {tuple(d[:256]) for d in base_tr + base_sel}
    assert len(tr) == 10 and len(ho) == 3 and not base & {tuple(d[:256]) for d in tr + ho}
    assert any(n.startswith("x") for n in _names(tok, tr + ho))       # drew past the primary window


def test_build_is_resumable_and_idempotent(tmp_path, monkeypatch, env):
    fineweb_long, stream = env
    first = fineweb_long.pool_path(POOL).read_bytes()
    meta = json.loads(fineweb_long.meta_path(POOL).read_text())
    assert meta["rows"] == [250_000, 251_000] and meta["complete"] and meta["min_chars"] == 2048
    assert meta["docs"] == sum(len(r["text"].strip()) >= 2048 for r in _pool_rows())
    assert all(json.loads(line)["row"] >= 250_000 for line in first.splitlines())
    assert fineweb_long.build(POOL, min_chars=2048, stream=None, log=lambda m: None) == meta  # idempotent

    monkeypatch.setenv("HF_HOME", str(tmp_path / "again"))
    monkeypatch.setattr(fineweb_long, "CHECKPOINT_ROWS", 100)

    def crashing():
        for i, r in enumerate(stream()):
            if i == 250_550:
                raise RuntimeError("network")
            yield r

    with pytest.raises(RuntimeError, match="network"):
        fineweb_long.build(POOL, min_chars=2048, stream=crashing(), log=lambda m: None)
    state = json.loads(fineweb_long.pool_path(POOL).with_name(f"{POOL}.progress.json").read_text())
    assert state["next_row"] == 250_500
    fineweb_long.build(POOL, min_chars=2048, stream=stream(), log=lambda m: None)
    assert fineweb_long.pool_path(POOL).read_bytes() == first


def test_resolver_x_token():
    from kvt.calibration import CALIBRATIONS
    from kvt.fineweb_long import DEFAULT_POOL

    assert DEFAULT_POOL == "rows250k-2250k"
    s = CALIBRATIONS["fineweb-16k-s16-n400-x"]
    assert s == replace(CALIBRATIONS["fineweb-16k-s16-n400"], extra_pool=DEFAULT_POOL)
    assert s.key() != CALIBRATIONS["fineweb-16k-s16-n400"].key() and not s.tag
    assert CALIBRATIONS["fineweb-16k-s16-x-foo"].tag == "foo"
    s32 = CALIBRATIONS["fineweb-32k-s16-x"]
    assert (s32.sequence_length, s32.capture_stride, s32.train_sequences, s32.selection_prompts,
            s32.scan_limit, s32.extra_pool, s32.tag) == (32768, 16, 50, 6, 160_000, DEFAULT_POOL, "")


def test_needle_rows_are_protected():
    from kvt.benchmarks.needle2 import SKIP_ROWS
    from kvt.calibration import CALIBRATIONS
    from kvt.fineweb_long import DEFAULT_POOL, pool_rows
    from kvt.registry import FINEWEB, NEEDLE_PROTECTED_ROWS

    lo, hi = NEEDLE_PROTECTED_ROWS
    assert lo <= SKIP_ROWS < hi
    assert pool_rows(DEFAULT_POOL)[0] >= hi
    # every FineWeb preset's primary scan window stays below the needle rows
    assert all(s.scan_limit <= lo for s in CALIBRATIONS.values() if s.dataset == FINEWEB)
    with pytest.raises(ValueError, match="needle"):
        pool_rows("rows150k-210k")
