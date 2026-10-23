"""fair-evals: RULER / OpenAI MRCR scorers (the reference metrics) and the stratified eval-set order."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from h_evals_util import RULES

from kvt.config.keys import result_key
from kvt.config.load import load_evals, load_model
from kvt.evals import benches
from kvt.evals.benches.core import Record
from kvt.evals.benches.longctx import (LONGCTX_PIN, RULER_CATEGORY, RULER_DIR, RULER_LENGTHS, RULER_SOURCES,
                                       build_ruler_pin, mrcr_bin, mrcr_transcript, round_robin_cells, ruler_set,
                                       split_ruler_input)
from kvt.scoring.mrcr import grade
from kvt.scoring.ruler import ruler_score


def test_ruler_metric() -> None:
    assert ruler_score("The numbers are 123 and 456.", ["123", "456", "789"], "niah_multivalue") == 2 / 3
    assert ruler_score("It is PARIS.", ["paris", "lyon"], "qa_1") == 1.0          # part: any reference
    assert ruler_score("no idea", ["paris"], "qa_2") == 0.0
    assert ruler_score("a\x00b 77", ["77"], "vt") == 1.0


def test_mrcr_grade() -> None:
    assert grade("abcHello world", "abcHello world", "abc") == 1.0
    assert grade("Hello world", "abcHello world", "abc") == 0.0                   # the prefix is required
    assert 0.0 < grade("abcHello", "abcHello world", "abc") < 1.0


def test_round_robin_and_bins() -> None:
    cells = {(k, t): [Record(id=f"{k}-{t}-{i}", fields={}) for i in range(5)] for k in (1, 2) for t in ("a", "b")}
    out = round_robin_cells(cells, "s", 3)
    assert len(out) == 12 and len({r.id.rsplit("-", 1)[0] for r in out[:4]}) == 4   # first 4 = one per cell
    assert [mrcr_bin(c) for c in (1000, 4 * 6000, 4 * 9000, 4 * 300_000, 4 * 2_000_000)] == [0, 0, 1, 6, 7]
    assert mrcr_transcript([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]) == \
        "User: hi\n\nAssistant: yo"


# ---------------------------------------------- ruler_gen (RULER generated in a pair's tokenizer; eval ruler_mistral)
RULER_INPUTS = {   # RULER prepare.py ``input`` shapes (the prompt without its answer prefix), one per task family
    "niah_single_1": ("A special magic number is hidden within the following text. Make sure to memorize it. I will "
                      "quiz you about the number afterwards.\nThe grass is green.\nOne of the special magic numbers for "
                      "x-y is: 1234567.\n", "What is the special magic number for x-y mentioned in the provided text?"),
    "niah_multivalue": ("Some special magic numbers are hidden within the following text. ...\nOne of the special "
                        "magic numbers for x-y is: 1.\n", "What are all the special magic numbers for x-y mentioned in "
                        "the provided text?"),
    "vt": ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n VAR AB = 5\n",
           "Question: Find all variables that are assigned the value 5 in the text above."),
    "cwe": ("Below is a numbered list of words. ...\n1. a 2. b\n",
            "Question: What are the 10 most common words in the above list?"),
    "fwe": ("Read the following coded text and track the frequency of each coded word. ... abc ... abc\n",
            "Question: Do not provide any explanation. Please ignore the dots '....'. What are the three most "
            "frequently appeared words in the above coded text?"),
    "qa_2": ("Answer the question based on the given documents. Only give me the answer and do not output any other "
             "words.\n\nThe following are given documents.\n\nDocument 1:\nT\nText.\n\n",
             "Answer the question based on the given documents. Only give me the answer and do not output any other "
             "words.\n\nQuestion: Is it?"),
}


def test_split_ruler_input() -> None:
    for task, (ctx, q) in RULER_INPUTS.items():
        assert split_ruler_input(task, ctx + q) == (ctx, q), task       # qa: the LAST instruction starts the question
    with pytest.raises(ValueError, match="no question"):
        split_ruler_input("vt", "no question here")


WINDOWS = tuple(1 << k for k in range(12, 19))


def _fake_ruler_work(work: Path, n: int) -> Path:
    """A ruler_generate.sh work dir: n rows per (window, task), the generator inputs; returns a tokenizer dir."""
    for window in WINDOWS:
        for task in RULER_CATEGORY:
            fam = next((t for t in RULER_INPUTS if t.split("_")[0] == task.split("_")[0]), "niah_single_1")
            ctx, q = RULER_INPUTS[fam]
            d = work / "out" / str(window) / task
            d.mkdir(parents=True)
            d.joinpath("validation.jsonl").write_text("".join(json.dumps(
                {"index": i, "input": f"{ctx}[{window} {task} {i}]\n{q}", "outputs": [f"ans{i}", "x"],
                 "length": window - 300 + i, "answer_prefix": " Answer: the answer is"}) + "\n" for i in range(n)))
    (work / "sources").mkdir()
    for name in RULER_SOURCES:
        (work / "sources" / name).write_text(name)
    tok = work / "tok"
    tok.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tok / name).write_text("{}")
    return tok


def test_ruler_sets() -> None:
    """ruler = the published set (no pin in its limits: every key and file unchanged); ruler_gen = the globals table."""
    assert ruler_set(RULES.bench("ruler")) == (LONGCTX_PIN, RULER_DIR, RULER_LENGTHS, "ruler-v1")
    assert RULER_LENGTHS == (4096, 8192, 16384) and RULER_DIR == "ruler/24adceac8a0e"
    assert ruler_set(RULES.bench("ruler_gen")) == ("eval-ruler-mistral", "ruler/c3f5e3b4f87f", WINDOWS,
                                                   "ruler-mistral-v1")
    with pytest.raises(ValueError, match="windows"):
        ruler_set({"pin": "p", "dir": "d", "windows": (), "salt": "s"})


def test_ruler_gen_pin_and_loader(roots: Path, tmp_path: Path) -> None:
    tok = _fake_ruler_work(tmp_path / "work", 2)
    build_ruler_pin("ruler_gen", str(tmp_path / "work"), str(tok), "org/tok", "abc", num_samples=2)
    root = roots / "data" / "eval-ruler-mistral"
    man = json.loads((root / "MANIFEST.json").read_text())
    assert len(man["files"]) == 7 + 4 and man["provenance"]["ruler"]["windows"] == list(WINDOWS)
    assert man["provenance"]["tokenizer"] == {"id": "org/tok", "revision": "abc", "files_sha256": {
        n: hashlib.sha256(b"{}").hexdigest() for n in ("tokenizer.json", "tokenizer_config.json")}}
    for f in man["files"]:
        assert hashlib.sha256((root / f["path"]).read_bytes()).hexdigest() == f["sha256"]
    assert man["cells"]["262144/qa_2"] == {"rows": 2, "ruler_length_min": 262144 - 300,
                                           "ruler_length_max": 262145 - 300}
    with pytest.raises(ValueError, match="2 rows, want 3"):                       # a short cell is refused
        build_ruler_pin("ruler_gen", str(tmp_path / "work"), str(tok), "org/tok", "abc", num_samples=3)
    with pytest.raises(ValueError, match="no generated pin"):
        build_ruler_pin("ruler", str(tmp_path / "work"), str(tok), "org/tok", "abc", num_samples=2)

    spec = load_evals().evals["ruler_mistral@off"]
    assert (spec.bench, spec.scorer, spec.n, spec.budget_first, spec.plot_split, spec.data) == (
        "ruler_gen", "ruler", 910, 128, "category", ("eval-ruler-mistral",))
    its = benches.bench("ruler_gen").items("eval", prompt=spec.prompt, rules=RULES)
    assert len(its) == 7 * 13 * 2
    first = {(it.meta["length"], it.meta["task"]) for it in its[:91]}            # round robin: one per cell first
    assert len(first) == 91 and {int(w) for w, _ in first} == set(WINDOWS)
    it = next(i for i in its if i.id == "262144-vt-1")
    assert it.context == RULER_INPUTS["vt"][0] + "[262144 vt 1]\n"
    assert it.question == RULER_INPUTS["vt"][1] + "\n\nAnswer in the form: Answer: the answer is ..."
    assert json.loads(it.gold) == ["ans1", "x"] and it.meta["max_new_tokens"] == "30"
    assert it.meta["category"] == "multi-hop tracing" and it.doc == "document:262144-vt-1"


def test_existing_longctx_keys_unchanged() -> None:
    """Result keys of the existing long-context evals = their values before ruler_mistral was added (datamix 8387ae44,
    computed on the pod with this payload; the 390 real ruler items were also compared there, unchanged)."""
    golden = {("ruler@off", "mistral-128b"): "16e3df566c1b7682", ("ruler@off", "qwen3-8b"): "02558ffc8182341c",
              ("ruler_fp32@off", "mistral-128b"): "0a5ba919e841ae81",
              ("ruler_fp32@off", "qwen3-8b"): "2820d16c8f5de4ca",
              ("mrcr@off", "mistral-128b"): "23387e85a9ba45ce", ("mrcr@off", "qwen3-8b"): "657838c787e1a6b0"}
    evals = load_evals().evals
    for (eid, model), key in golden.items():
        spec = evals[eid]
        assert result_key(spec=spec, bench_version=benches.bench(spec.bench).version, items="eval",
                          arm={"kind": "native", "model": model}, sampling=load_model(model).sampling,
                          rules=RULES) == key, (eid, model)
