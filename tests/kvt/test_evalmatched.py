"""CPU tests for the opt-in eval-matched long-QA calibration corpus (kvt/evalmatched.py)."""

import json

import pytest


class _WordTok:
    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}


def _write_corpus(tmp_path, monkeypatch, n=120):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    from kvt import evalmatched

    path = evalmatched.corpus_path("quality")
    path.parent.mkdir(parents=True)
    with path.open("w") as f:
        for i in range(n):
            words = 30 if i % 4 == 0 else 3000  # every 4th doc too short -> skipped by the exact-length filter
            f.write(json.dumps({"id": f"d{i}", "source": "quality", "text": f"doc{i} " + "w " * words}) + "\n")
    return evalmatched


def test_selection_disjoint_exact_length_and_keyed(tmp_path, monkeypatch):
    em = _write_corpus(tmp_path, monkeypatch)
    from dataclasses import replace

    from kvt.calibration import FINEWEB_1K, CalibrationSpec, select_calibration_tokens

    spec = CalibrationSpec(dataset=em.pin("quality"), sequence_length=2048, capture_stride=2, train_sequences=50, selection_prompts=25, scan_limit=10_000)
    tok = _WordTok()
    train, sel = select_calibration_tokens(spec, tok)
    assert len(train) == 50 and len(sel) == 25
    assert all(len(d) == 2048 for d in train + sel)
    firsts = [d[0] for d in train + sel]  # first token = id of "doc<i>" -> distinct docs
    assert len(set(firsts)) == 75
    # the corpus revision (file sha256) enters the store key, and the key differs from FineWeb's
    assert spec.key() != FINEWEB_1K.key()
    assert em.pin("quality").revision != "unbuilt"
    # deterministic
    assert select_calibration_tokens(spec, tok)[0] == train
    # too few eligible docs -> a clear error, not a silent short fit
    with pytest.raises(ValueError):
        select_calibration_tokens(replace(spec, train_sequences=200), _WordTok())


def test_learn_guard_allows_only_evalmatched(tmp_path, monkeypatch):
    em = _write_corpus(tmp_path, monkeypatch, n=8)
    from kvt.registry import WIKITEXT

    assert em.is_evalmatched(em.pin("quality")) and em.is_evalmatched(em.pin("quality"))
    assert em.corpus_name(em.pin("contractnli")) == "contractnli" and em.corpus_name(em.pin("quality")) == "quality"
    assert not em.is_evalmatched(WIKITEXT)


def test_sweep_grammar_resolves_evalmatched_presets(tmp_path, monkeypatch):
    _write_corpus(tmp_path, monkeypatch, n=8)
    from kvt.calibration import CALIBRATIONS

    base = CALIBRATIONS["evalmatched-quality"]
    for tag in ("hf-d50-nocal", "kv-r16-d156"):
        s = CALIBRATIONS[f"evalmatched-quality-{tag}"]
        assert s.dataset == base.dataset and s.sequence_length == 2048 and s.tag == tag
        assert s.key() != base.key()


def _write_mixed_lengths(tmp_path, monkeypatch, n=200):
    """Corpus where docs have varying lengths, so the 2048- and 1024-eligible orders differ."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    from kvt import evalmatched

    path = evalmatched.corpus_path("quality")
    path.parent.mkdir(parents=True)
    with path.open("w") as f:
        for i in range(n):
            words = 3000 if i % 3 else 1500  # every 3rd doc reaches 1024 but not 2048 tokens
            f.write(json.dumps({"id": f"d{i}", "source": "quality", "text": f"doc{i} " + "w " * words}) + "\n")
    return evalmatched


def test_disjoint_docs_by_identity_across_lengths(tmp_path, monkeypatch):
    em = _write_mixed_lengths(tmp_path, monkeypatch)
    from kvt.calibration import CalibrationSpec, disjoint_docs, select_calibration_tokens

    tok = _WordTok()
    spec = CalibrationSpec(dataset=em.pin("quality"), sequence_length=2048, capture_stride=2, scan_limit=10_000,
                           train_sequences=20, selection_prompts=5)
    base = [d[0] for d in sum(select_calibration_tokens(spec, tok), [])]
    tr, he = disjoint_docs(spec, tok, length=1024, n_train=40, n_heldout=10, heldout_first=True)
    ids = [d[0] for d in tr + he]
    assert len(tr) == 40 and len(he) == 10 and all(len(d) == 1024 for d in tr + he)
    assert not set(ids) & set(base), "learned-stage docs must exclude every base doc"
    assert len(set(ids)) == 50
    # held-out block is fixed as n_train grows; training sets nest
    tr2, he2 = disjoint_docs(spec, tok, length=1024, n_train=60, n_heldout=10, heldout_first=True)
    assert [d[0] for d in he2] == [d[0] for d in he] and [d[0] for d in tr2[:40]] == [d[0] for d in tr]
    # too few docs -> clear error
    with pytest.raises(ValueError):
        disjoint_docs(spec, tok, length=1024, n_train=500, n_heldout=10)


def test_disjoint_docs_same_length_reproduces_skip_by_count(tmp_path, monkeypatch):
    em = _write_mixed_lengths(tmp_path, monkeypatch)
    from dataclasses import replace

    from kvt.calibration import CalibrationSpec, disjoint_docs, select_calibration_tokens

    tok = _WordTok()
    spec = CalibrationSpec(dataset=em.pin("quality"), sequence_length=2048, capture_stride=2, scan_limit=10_000,
                           train_sequences=20, selection_prompts=5)
    big = replace(spec, train_sequences=25 + 30, selection_prompts=10)
    head, held = select_calibration_tokens(big, tok)
    old_tr, old_he = head[25:], held
    tr, he = disjoint_docs(spec, tok, length=2048, n_train=30, n_heldout=10)
    assert tr == old_tr and he == old_he


def test_draw_length_truncates_same_docs_and_resolver_tokens(tmp_path, monkeypatch):
    em = _write_mixed_lengths(tmp_path, monkeypatch)
    from dataclasses import replace

    from kvt.calibration import CALIBRATIONS, CalibrationSpec, select_calibration_tokens

    tok = _WordTok()
    long_ = CalibrationSpec(dataset=em.pin("quality"), sequence_length=2048, capture_stride=2, scan_limit=10_000,
                            train_sequences=20, selection_prompts=5)
    short = replace(long_, sequence_length=1024, draw_length=2048)
    a, _ = select_calibration_tokens(long_, tok)
    b, _ = select_calibration_tokens(short, tok)
    assert [d[:1024] for d in a] == b and short.key() != replace(long_, sequence_length=1024).key()
    s = CALIBRATIONS["fineweb-16k-s16-t4-sel6"]
    assert (s.sequence_length, s.draw_length, s.capture_stride, s.selection_prompts) == (4096, 16384, 16, 6)
    s2 = CALIBRATIONS["fineweb-2k-s2-n20-sel4"]
    assert (s2.sequence_length, s2.capture_stride, s2.train_sequences, s2.selection_prompts) == (2048, 2, 20, 4)
    # an existing key is unchanged by the new fields
    assert CALIBRATIONS["fineweb-1k"].key() == "dcd8e69dec64"


def test_identity_mapper_reproduces_cache_exactly():
    import sys
    from pathlib import Path

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from identity_mapper import identity_artifact

    from kvt.mapper import map_source_cache_to_target_cache

    layers, heads, d = 3, 2, 4
    art = identity_artifact("m", "r", layers, heads, d)
    cache = [(torch.randn(1, heads, 5, d), torch.randn(1, heads, 5, d)) for _ in range(layers)]
    out = map_source_cache_to_target_cache(cache, art)
    for (k, v), layer in zip(cache, out):
        assert torch.equal(layer.keys, k) and torch.equal(layer.values, v)
