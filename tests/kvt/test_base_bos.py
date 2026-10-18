"""BaseFit.bos / CalibrationSpec.bos: BOS-start families (Mistral 3 `<s>`, id 1).

* Absent at its default: every pinned hash is unchanged (the 158 campaign fits of legacy_fits_1006.tsv, rc-8660e1807241
  = sweeps/1017_receiver_sup1k.json, its L31500 Mistral variant rc-f6d4a0544319, the base-only variants).
* bos=True: hashed (run_hash + calib_key), " bos" in the slug, round-trips through to_dict / from_dict, passed into the
  CalibrationSpec.
* Doc builder (select_calibration_tokens; the corpus loader is mocked, the tokenizers are real): every train AND
  selection doc = [bos] + content[:L-1] -- BOS exactly once, length L, docs[i][1:] == bos-free docs[i][:L-1], and the
  doc SET / ORDER are the bos-free ones (also with draw_length). Refused: a tokenizer without bos_token_id (Qwen3),
  chat_wrap, a family sequence start (GLM), content already opening with BOS, task corpora.
"""
from __future__ import annotations

import dataclasses
import json
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from test_bos_variant import _mistral_tok, _qwen_tok, _tiny_mistral_tok  # noqa: E402

from kvt.calibration import FINEWEB, CalibrationSpec, select_calibration_tokens  # noqa: E402
from kvt.runconfig import RunConfig, from_learn_args  # noqa: E402
from kvt.sweeps import vary  # noqa: E402

ROOT = _HERE.parents[1]


def _sup1k() -> RunConfig:
    d = json.loads((ROOT / "sweeps/1017_receiver_sup1k.json").read_text())
    return RunConfig.from_dict({k: v for k, v in d.items() if k != "calib_key"})  # calib_key needs the domain pool


# ------------------------------------------------------------------------------------------------ hashes / config
def test_default_keeps_every_pinned_hash():
    n = 0
    for line in (_HERE / "data" / "legacy_fits_1006.tsv").read_text().splitlines():
        if line.startswith("#") or line.startswith("legacy_id\t"):
            continue
        lid, method, calib, flags, key, rh = line.split("\t")
        rc = from_learn_args(method, calib, flags.split() if flags else [])
        assert (rc.calib_key(), rc.run_hash()) == (key, rh), lid
        assert not rc.base.bos and "bos" not in rc.to_dict()["base"] and not rc.calibration_spec().bos
        n += 1
    assert n > 150
    rc = _sup1k()
    assert rc.run_hash() == "8660e1807241" and not rc.base.bos
    assert vary(rc, "base.context_len", 31500).run_hash() == "f6d4a0544319"  # mistral_sup1k_L31500
    assert dataclasses.replace(rc, learned=None).run_hash() == "15070586ee33"  # ERNIE base-only
    assert "bos" not in rc.to_dict()["base"] and not rc.slug().split(" · ")[1].endswith(" bos")


def test_bos_is_one_hashed_knob_shown_and_round_tripped():
    rc = vary(_sup1k(), "base.context_len", 31500)
    on = vary(rc, "base.bos", True)
    assert on.run_hash() != rc.run_hash()
    assert on.calibration_spec().bos and not rc.calibration_spec().bos
    a, b = dataclasses.replace(rc.calibration_spec(), tag=""), dataclasses.replace(on.calibration_spec(), tag="")
    assert a.key() != b.key()  # calib_key separates (domain pool sha needed for the full key: compared untagged)
    assert on.slug().split(" · ")[1] == rc.slug().split(" · ")[1] + " bos"
    d = on.to_dict()
    assert d["base"]["bos"] is True
    d.pop("calib_key")
    back = RunConfig.from_dict(json.loads(json.dumps(d)))
    assert back == dataclasses.replace(on, store_tag=back.store_tag) and back.run_hash() == on.run_hash()
    with pytest.raises(ValueError):  # a record claiming bos with a bos-free hash never rebuilds
        RunConfig.from_dict({**d, "run_hash": rc.run_hash()})
    # a FineWeb config's full calib_key too
    fw = from_learn_args("ridge", "fineweb-1k", [])
    assert vary(fw, "base.bos", True).calib_key() != fw.calib_key()
    spec = fw.calibration_spec()
    assert "bos" not in json.dumps(spec.to_dict()["key"]) and dataclasses.replace(spec, bos=True).key() != spec.key()


# ------------------------------------------------------------------------------------------------ doc builder
WORDS = "The cat sat on a mat . Question : What did it do ? Answer A B C D ran Think then answer with letter".split()


def _texts(n: int, lo: int, hi: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi))) for _ in range(n)]


def _select(spec: CalibrationSpec, tok, texts: list[str]):
    samples = tuple(SimpleNamespace(text=t, exact_id=str(i), content_hash=f"h{i}") for i, t in enumerate(texts))
    with mock.patch("kvt.tokcache.select_primary", lambda *a, **k: None), \
            mock.patch("kvt.calibration.load_and_select_dataset_samples",
                       lambda **k: SimpleNamespace(samples=samples)):
        return select_calibration_tokens(spec, tok)


def _spec(L: int, **kw) -> CalibrationSpec:
    return CalibrationSpec(train_sequences=5, selection_prompts=3, sequence_length=L, capture_stride=4,
                           scan_limit=1000, dataset=FINEWEB, **kw)


def _check_bos_docs(tok, L: int, draw: int = 0):
    texts = _texts(30, 3, 80)  # many too short for L / draw: eligibility filters them out
    plain_tr, plain_sel = _select(_spec(L, draw_length=draw), tok, texts)
    bos_tr, bos_sel = _select(_spec(L, draw_length=draw, bos=True), tok, texts)
    bos = int(tok.bos_token_id)
    assert (len(bos_tr), len(bos_sel)) == (5, 3)
    for plain, withb in ((plain_tr, bos_tr), (plain_sel, bos_sel)):
        assert len(plain) == len(withb)
        for p, d in zip(plain, withb):
            assert len(d) == L and len(p) == L
            assert d[0] == bos and d.count(bos) == 1
            assert d[1:] == p[: L - 1]  # same doc, same order, content truncated by one token
    return bos_tr, bos_sel


def test_tiny_mistral_tokenizer_docs_open_with_bos_once():
    _check_bos_docs(_tiny_mistral_tok(), 24)
    _check_bos_docs(_tiny_mistral_tok(), 16, draw=40)


def test_real_mistral_tokenizer_docs_open_with_bos_once():
    tok = _mistral_tok()
    assert tok.bos_token_id == 1
    _check_bos_docs(tok, 32)


def test_qwen_tokenizer_with_bos_raises():
    tok = _qwen_tok()
    assert tok.bos_token_id is None
    texts = _texts(30, 3, 80)
    _select(_spec(24), tok, texts)  # bos off: unchanged, works
    with pytest.raises(ValueError, match="no bos_token_id"):
        _select(_spec(24, bos=True), tok, texts)


def test_no_bos_token_double_raises():
    inner = _tiny_mistral_tok()
    tok = SimpleNamespace(encode=inner.encode, bos_token_id=None)  # a tokenizer with no BOS token (always runs)
    texts = _texts(30, 3, 80)
    assert _select(_spec(24), tok, texts)[0]
    with pytest.raises(ValueError, match="no bos_token_id"):
        _select(_spec(24, bos=True), tok, texts)


def test_refusals():
    tok = _tiny_mistral_tok()
    texts = _texts(30, 3, 80)
    with pytest.raises(ValueError, match="chat_wrap"):
        _select(_spec(24, bos=True, chat_wrap=True), tok, texts)
    with mock.patch("kvt.chat.seq_prefix_ids", lambda t: [7, 8]):  # GLM-like family start
        with pytest.raises(ValueError, match="sequence start"):
            _select(_spec(24, bos=True), tok, texts)
    with pytest.raises(ValueError, match="already starts with the BOS"):
        _select(_spec(24, bos=True), tok, ["<s> " + t for t in texts])  # "<s>" encodes to the special BOS id
    from kvt import task_corpus

    with mock.patch.object(task_corpus, "is_task", lambda ds: True), pytest.raises(ValueError, match="task corpora"):
        select_calibration_tokens(_spec(24, bos=True), tok)


if __name__ == "__main__":
    unittest.main()
