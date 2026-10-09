"""CPU tests for the domain-matched calibration pools (kvt/domain.py) and their `domain-<pool>-<L>k-s16` presets.

The experiment compares a FineWeb-trained mapper with the SAME recipe on a domain corpus, so the domain preset must
equal its FineWeb sibling in every field except the corpus, and every learned stage must draw from the domain pool.
"""

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SIBLING = {16: "fineweb-16k-s16", 32: "fineweb-32k-s16-x"}
POOLS = ("gutenberg-fiction", "atticus-contracts", "gutenberg-scifi", "gutenberg-sff", "contracts")
CORPUS_FIELDS = {"dataset", "extra_pool"}  # the ONLY fields a domain preset may change


class _Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def _restore_presets():
    """The resolver caches every name it resolves in CALIBRATIONS; drop ours so other tests see the stock table."""
    from kvt.calibration import CALIBRATIONS

    before = set(CALIBRATIONS)
    yield
    for name in set(CALIBRATIONS) - before:
        del CALIBRATIONS[name]


class _WordTok:
    def __init__(self):
        self.vocab, self.inv = {}, {}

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


def _sweep():
    sys.path.insert(0, str(ROOT / "tools"))
    pytest.importorskip("matplotlib")
    import sweep1006

    return sweep1006


def _shape_fields(spec):
    return {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.name not in CORPUS_FIELDS}


@pytest.mark.parametrize("pool", POOLS)
@pytest.mark.parametrize("L", (16, 32))
def test_domain_preset_equals_fineweb_sibling_except_corpus(pool, L):
    from kvt import domain
    from kvt.calibration import CALIBRATIONS
    from kvt.fineweb_long import DEFAULT_POOL
    from kvt.registry import FINEWEB

    d, f = CALIBRATIONS[f"domain-{pool}-{L}k-s16"], CALIBRATIONS[SIBLING[L]]
    assert _shape_fields(d) == _shape_fields(f)  # every non-corpus field, incl. namespace/scan_limit/draw_length/tag
    # fineweb-16k-s16-x (same base docs + FineWeb's long-doc tier, needed for 581 FineWeb docs >= 16k) is a sibling too
    assert _shape_fields(d) == _shape_fields(CALIBRATIONS[f"fineweb-{L}k-s16-x"])
    assert (d.train_sequences, d.selection_prompts, d.sequence_length, d.capture_stride, d.draw_length, d.tag) == \
        (50, 6, L * 1024, 16, 0, "")
    assert f.dataset == FINEWEB and f.extra_pool == (DEFAULT_POOL if L == 32 else "")
    assert domain.is_domain(d.dataset) and domain.pool_name(d.dataset) == pool and d.extra_pool == ""
    assert d.key() != f.key()


def test_existing_preset_keys_unchanged_by_domain_presets():
    from kvt.calibration import CALIBRATIONS

    expected = {"fineweb-1k": "dcd8e69dec64", "fineweb-16k": "4a1b6e9ae820", "fineweb-16k-s16": "a8a207ad3331",
                "fineweb-16k-s16-n200": "22bdb777d035", "fineweb-16k-s16-n400": "9ad93951a049",
                "fineweb-16k-s16-t4-sel6": "eb52b1620d50"}
    assert {n: CALIBRATIONS[n].key() for n in expected} == expected


@pytest.mark.parametrize("inner", ["hf_d50_nocal", "hf_d50_cs32k", "hf_d50_cs16k", "kv_r16_d500_L32k_D32k_v2",
                                   "kv_r16_d500_L16k_D16k_v2", "hf_d200_cs1k_v2"])
@pytest.mark.parametrize("L", (16, 32))
def test_sweep_ids_resolve_like_fineweb_sibling(inner, L):
    sw = _sweep()
    from kvt.calibration import CALIBRATIONS

    for pool in POOLS:
        cd, cf = sw.parse(f"{inner}@domain-{pool}-{L}k-s16"), sw.parse(f"{inner}@{SIBLING[L]}")
        assert cd["learn"] == cf["learn"] and cd["method"] == cf["method"]
        sd, sf = CALIBRATIONS[cd["calib"]], CALIBRATIONS[cf["calib"]]
        assert sd.tag == sf.tag == inner.replace("_", "-")
        assert _shape_fields(sd) == _shape_fields(sf)
        assert sd.dataset == CALIBRATIONS[f"domain-{pool}-{L}k-s16"].dataset and sd.extra_pool == ""


def _learn_kwargs(cfg, monkeypatch):
    """Run `kvt learn` exactly as tools/sweep1006 would for ``cfg`` and capture what reaches kvt.learn.learn."""
    import importlib

    sw = _sweep()
    from kvt import cli

    learn_mod = importlib.import_module("kvt.learn")  # (the package re-exports a `learn` function of that name)

    c = sw.parse(cfg)
    seen = {}

    def fake_learn(*a, **k):
        seen.update(k)
        raise _Stop

    monkeypatch.setattr(learn_mod, "learn", fake_learn)
    with pytest.raises(_Stop):
        cli.main(["learn", "--prefill", "1.7B", "--decode", "8B", "--map-method", c["method"],
                  "--calibration", c["calib"], *c["learn"]])
    return seen


def _distill_doc_call(kw, monkeypatch):
    """distill_artifact up to its doc draw: the exact disjoint_docs call KVLingo makes."""
    import types

    import kvt.calibration
    import kvt.registry
    from kvt.distill import distill_artifact

    seen = {}

    def fake_disjoint(spec, tok, **k):
        seen.update(k, spec=spec)
        raise _Stop

    monkeypatch.setattr(kvt.registry, "load_model", lambda *a, **k: types.SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(kvt.calibration, "disjoint_docs", fake_disjoint)
    with pytest.raises(_Stop):
        distill_artifact("1.7B", "8B", None, k=1, calibration=kw["calibration"], device="cpu",
                         config=kw["distill_config"])
    return seen


@pytest.mark.parametrize("L", (16, 32))
def test_kvlingo_distill_docs_come_from_domain_pool(L, monkeypatch):
    pytest.importorskip("torch")
    from kvt.registry import FINEWEB

    inner = f"kv_r16_d500_L{L}k_D{L}k_v2"
    for pool in POOLS:
        kd = _learn_kwargs(f"{inner}@domain-{pool}-{L}k-s16", monkeypatch)
        kf = _learn_kwargs(f"{inner}@{SIBLING[L]}", monkeypatch)
        assert kd["map_method"] == kf["map_method"] == "ridge_distill"
        assert kd["distill_config"] == kf["distill_config"]  # docs, held-out, length, draw length, steps, rank
        cfg = kd["distill_config"]
        assert (cfg.distill_docs, cfg.heldout_docs, cfg.distill_seq_len, cfg.distill_draw_len) == (500, 25, L * 1024, L * 1024)
        dd, df = _distill_doc_call(kd, monkeypatch), _distill_doc_call(kf, monkeypatch)
        assert df["dataset"] == FINEWEB  # FineWeb sibling distills on FineWeb (+ its extra pool via the spec)
        assert dd["dataset"] == kd["calibration"].dataset != FINEWEB  # domain preset distills on the domain pool
        assert {k: v for k, v in dd.items() if k not in ("dataset", "spec")} == \
            {k: v for k, v in df.items() if k not in ("dataset", "spec")}
        assert _shape_fields(dd["spec"]) == _shape_fields(df["spec"])


def test_heterofold_calibration_docs_come_from_domain_pool(monkeypatch):
    pytest.importorskip("torch")
    import types

    import kvt.calibration
    import kvt.registry
    from kvt.attn_calib import calibrate_artifact

    kw = _learn_kwargs("hf_d50_cs32k@domain-atticus-contracts-32k-s16", monkeypatch)
    seen = {}

    def fake_disjoint(spec, tok, **k):
        seen.update(k, spec=spec)
        raise _Stop

    monkeypatch.setattr(kvt.registry, "load_model", lambda *a, **k: types.SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(kvt.calibration, "disjoint_docs", fake_disjoint)
    with pytest.raises(_Stop):
        calibrate_artifact("1.7B", "8B", None, k=1, calibration=kw["calibration"], device="cpu",
                           config=kw["attn_calib_config"])
    assert seen.get("dataset") in (None, seen["spec"].dataset)  # default = the base corpus = the domain pool
    assert seen["spec"].dataset.dataset_id.startswith("kvt-domain/") and seen["length"] == 32768
    assert (seen["n_train"], seen["n_heldout"]) == (50, 25)


# ---- selection on a small synthetic pool (no network) ----

def _write_pool(tmp_path, monkeypatch, name="contracts", n=150, n_tokens=True):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    from kvt import domain

    rows = [{"row": i, "id": f"r{i}", "text": f"dom{i} " + "w " * (60 if i % 5 == 0 else 400)} for i in range(n)]
    rows[1]["text"] += " line\u2028sep\x85nel"  # unicode line breaks json.dumps keeps raw: must not split a row
    if n_tokens:
        for r in rows:
            r["n_tokens"] = len(r["text"].split())  # what _WordTok counts
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    domain.pool_dir().mkdir(parents=True, exist_ok=True)
    domain.pool_path(name).write_bytes(payload)
    domain.meta_path(name).write_text(json.dumps({"docs": n, "sha256": hashlib.sha256(payload).hexdigest()}))
    return domain


def test_selection_and_disjoint_docs_stay_in_domain_pool(tmp_path, monkeypatch):
    domain = _write_pool(tmp_path, monkeypatch)
    from kvt.calibration import CALIBRATIONS, disjoint_docs, select_calibration_tokens
    from kvt.evalmatched import is_evalmatched
    from kvt.registry import FINEWEB

    p = domain.pin("contracts")
    assert p.revision != "unbuilt" and is_evalmatched(p) and not domain.is_domain(FINEWEB)
    # the 16k preset's shape scaled down to 256 tokens (only the length changes; 120 of 150 docs eligible)
    spec = dataclasses.replace(CALIBRATIONS["domain-contracts-16k-s16"], dataset=p, sequence_length=256)
    tok = _WordTok()
    tr, sel = select_calibration_tokens(spec, tok)
    assert len(tr) == 50 and len(sel) == 6 and all(len(d) == 256 for d in tr + sel)
    base = {tok.inv[d[0]] for d in tr + sel}
    assert len(base) == 56 and all(w.startswith("dom") for w in base)
    assert select_calibration_tokens(spec, tok) == (tr, sel)  # deterministic
    dtr, dhe = disjoint_docs(spec, tok, length=256, n_train=50, n_heldout=10, dataset=p, draw_length=256,
                             heldout_first=True)
    ids = [tok.inv[d[0]] for d in dtr + dhe]
    assert len(dtr) == 50 and len(dhe) == 10 and all(len(d) == 256 for d in dtr + dhe)
    assert all(w.startswith("dom") for w in ids) and len(set(ids)) == 60 and not set(ids) & base
    with pytest.raises(ValueError, match="only"):  # 120 eligible: 56 base + 64 left < 50 + 25
        disjoint_docs(spec, tok, length=256, n_train=50, n_heldout=25, dataset=p)
    # a stale pin (pool rebuilt since) and a FineWeb second tier are both refused
    with pytest.raises(ValueError, match="revision"):
        select_calibration_tokens(dataclasses.replace(spec, dataset=dataclasses.replace(p, revision="x")), tok)
    with pytest.raises(ValueError, match="extra_pool"):
        select_calibration_tokens(dataclasses.replace(spec, extra_pool="rows250k-2250k"), tok)


def test_disjoint_docs_keeps_drawing_past_identity_collisions(tmp_path, monkeypatch):
    """Docs sharing their first IDENTITY_TOKENS tokens with a base doc count as that doc (boilerplate openings, e.g.
    filings). When that leaves fewer than `need` docs in the first n_base + need, disjoint_docs extends the draw
    instead of failing. Oracle: the first `need` non-colliding docs of the learned stage's full key order."""
    import kvt.calibration as cal

    monkeypatch.setenv("HF_HOME", str(tmp_path))
    from kvt import domain

    # docs 2j and 2j+1 share a 256-token opening -> a base doc hides its partner
    rows = [{"row": i, "id": f"r{i}", "text": f"g{i // 2} " * cal.IDENTITY_TOKENS + f"dom{i} " + "w " * 300}
            for i in range(150)]
    for r in rows:
        r["n_tokens"] = len(r["text"].split())
    payload = "".join(json.dumps(r) + "\n" for r in rows).encode()
    domain.pool_dir().mkdir(parents=True, exist_ok=True)
    domain.pool_path("contracts").write_bytes(payload)
    domain.meta_path("contracts").write_text(json.dumps({"docs": 150, "sha256": hashlib.sha256(payload).hexdigest()}))
    tok = _WordTok()
    spec = dataclasses.replace(cal.CALIBRATIONS["domain-contracts-16k-s16"], dataset=domain.pin("contracts"),
                               sequence_length=500)
    k = cal.IDENTITY_TOKENS
    base = {tuple(d[:k]) for d in sum(cal.select_calibration_tokens(spec, tok), [])}
    full = cal.select_calibration_tokens(dataclasses.replace(spec, sequence_length=300, train_sequences=150,
                                                             selection_prompts=0), tok)[0]
    oracle = [d for d in full if tuple(d[:k]) not in base]
    calls = []
    real = cal.select_calibration_tokens
    monkeypatch.setattr(cal, "select_calibration_tokens", lambda s, t: calls.append(1) or real(s, t))
    extended = False
    for need in (5, 10, 20, 30, len(oracle)):
        calls.clear()
        got = cal.disjoint_docs(spec, tok, length=300, n_train=need, n_heldout=0, dataset=spec.dataset)[0]
        assert got == oracle[:need], need
        extended |= len(calls) > 2
    assert extended  # at least one size needed the extension (the old code raised there)
    with pytest.raises(ValueError, match="only"):  # more than the corpus holds
        cal.disjoint_docs(spec, tok, length=300, n_train=len(oracle) + 1, n_heldout=0, dataset=spec.dataset)


def test_scan_limit_is_a_window_over_the_domain_pool(tmp_path, monkeypatch):
    """A pool larger than scan_limit is scanned over its first scan_limit rows (FineWeb semantics): selection is
    exactly the selection from a pool truncated to those rows."""
    from kvt.calibration import CALIBRATIONS, select_calibration_tokens

    tok = _WordTok()
    picks = []
    for n, scan in ((150, 100), (100, 10_000)):
        domain = _write_pool(tmp_path, monkeypatch, n=n)
        spec = dataclasses.replace(CALIBRATIONS["domain-contracts-16k-s16"], dataset=domain.pin("contracts"),
                                   sequence_length=256, scan_limit=scan)
        picks.append([[tok.inv[d[0]] for d in x] for x in select_calibration_tokens(spec, tok)])
    assert picks[0] == picks[1] and all(int(w[3:]) < 100 for x in picks[0] for w in x)
    with pytest.raises(ValueError):  # 80 eligible rows in the window < 50 + 6 ... + 40 more
        select_calibration_tokens(dataclasses.replace(spec, scan_limit=50), tok)


# ---- cleaning / decontamination helpers ----

def test_clean_gutenberg_unwraps_sedthh_format_and_drops_boilerplate():
    from kvt.domain import clean_gutenberg

    raw = ("*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n[Pg 1]\r\nJanet was more than a\r\n\r\nbeautiful woman."
           "\r\nBeth was twenty-five.\r\nThis eBook is for the use of anyone, see Project Gutenberg.\r\n"
           "*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nlicense text")
    assert clean_gutenberg(raw) == "Janet was more than a beautiful woman.\nBeth was twenty-five."


def test_ngram_overlap_and_truncate():
    from kvt.domain import ngram_hashes, truncate

    a = " ".join(f"w{i}" for i in range(40))
    assert ngram_hashes("X Y " + a[: len(" ".join(f'w{i}' for i in range(13)))]) & ngram_hashes(a)
    assert not ngram_hashes(" ".join(f"w{i}" for i in range(12))) & ngram_hashes(a)  # 12 shared words: no 13-gram
    s = "the cat sat on the mat and then it ran far away from the dog"
    assert ngram_hashes(s.upper().replace(" ", ",  ")) == ngram_hashes(s) != set()  # case/punctuation-insensitive
    t = truncate("ab " * 100, max_chars=50)
    assert len(t) <= 50 and not t.endswith(" ")


def test_stored_token_counts_select_exactly_what_full_tokenisation_selects(tmp_path, monkeypatch):
    """Blanking docs below the eligibility length (stored n_tokens) must not change any selected doc."""
    from kvt.calibration import CALIBRATIONS, disjoint_docs, select_calibration_tokens

    picks = []
    for exact in (True, False):
        domain = _write_pool(tmp_path, monkeypatch, n_tokens=exact)
        p = domain.pin("contracts")
        assert domain.eligible_records("contracts", p.revision, 256)[2] is exact
        spec = dataclasses.replace(CALIBRATIONS["domain-contracts-16k-s16"], dataset=p, sequence_length=256)
        tok = _WordTok()
        base = select_calibration_tokens(spec, tok)
        lrn = disjoint_docs(spec, tok, length=128, n_train=40, n_heldout=10, dataset=p, heldout_first=True)
        picks.append([[tok.inv[d[0]] for d in x] for x in (*base, *lrn)])
    assert picks[0] == picks[1]


# ---- the shape the domain runs use: best FineWeb HeteroFold on 1.7B->8B (Recolor 200x16k s16 [+ calib 200x1k]) ----

def _hf_calib_call(kw, monkeypatch):
    """calibrate_artifact up to its doc draw: the exact disjoint_docs call HeteroFold's calibration makes."""
    import types

    import kvt.calibration
    import kvt.registry
    from kvt.attn_calib import calibrate_artifact

    seen = {}

    def fake_disjoint(spec, tok, **k):
        seen.update(k, spec=spec)
        raise _Stop

    monkeypatch.setattr(kvt.registry, "load_model", lambda *a, **k: types.SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(kvt.calibration, "disjoint_docs", fake_disjoint)
    with pytest.raises(_Stop):
        calibrate_artifact("1.7B", "8B", None, k=1, calibration=kw["calibration"], device="cpu",
                           config=kw["attn_calib_config"])
    return seen


@pytest.mark.parametrize("pool", ("gutenberg-fiction", "atticus-contracts"))
@pytest.mark.parametrize("inner", ("hf_d50_nocal", "hf_d200_cs1k_v2"))
def test_n200_heterofold_matches_best_fineweb_field_for_field(pool, inner, monkeypatch):
    pytest.importorskip("torch")
    from kvt.registry import FINEWEB

    kd = _learn_kwargs(f"{inner}@domain-{pool}-16k-s16-n200", monkeypatch)
    kf = _learn_kwargs(f"{inner}@fineweb-16k-s16-n200", monkeypatch)
    sd, sf = kd["calibration"], kf["calibration"]
    assert _shape_fields(sd) == _shape_fields(sf)
    assert (sd.train_sequences, sd.selection_prompts, sd.sequence_length, sd.capture_stride, sd.draw_length) == \
        (200, 6, 16384, 16, 0)
    assert sf.dataset == FINEWEB and sf.extra_pool == "" and sd.extra_pool == ""
    assert sd.dataset.dataset_id == f"kvt-domain/{pool}-v1"
    assert {k: v for k, v in kd.items() if k != "calibration"} == {k: v for k, v in kf.items() if k != "calibration"}
    assert kd["map_method"] == "heterofold" and kd["calibrate"] == (inner != "hf_d50_nocal")
    if inner == "hf_d200_cs1k_v2":
        cd, cf = _hf_calib_call(kd, monkeypatch), _hf_calib_call(kf, monkeypatch)
        assert {k: v for k, v in cd.items() if k != "spec"} == {k: v for k, v in cf.items() if k != "spec"}
        assert (cd["length"], cd["n_train"], cd["n_heldout"], cd["heldout_first"]) == (1024, 200, 25, True)
        assert cd.get("dataset") is None  # -> spec.dataset: the SAME domain pool as the base docs
        assert cd["spec"] == sd and cf["spec"] == sf
        from kvt.attn_calib import AttnCalibConfig

        assert AttnCalibConfig.resolve(kd["attn_calib_config"]).epochs == 4
