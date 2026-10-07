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

    from kvt.calibration import CalibrationSpec, select_calibration_tokens

    spec = CalibrationSpec(dataset=em.pin("quality"), sequence_length=2048, capture_stride=2)
    tok = _WordTok()
    train, sel = select_calibration_tokens(spec, tok)
    assert len(train) == 50 and len(sel) == 25
    assert all(len(d) == 2048 for d in train + sel)
    firsts = [d[0] for d in train + sel]  # first token = id of "doc<i>" -> distinct docs
    assert len(set(firsts)) == 75
    # the corpus revision (file sha256) enters the store key, and the key differs from FineWeb's
    assert spec.key() != CalibrationSpec().key()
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
