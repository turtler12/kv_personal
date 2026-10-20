"""Loader code paths of the benches whose data is not cached on HPC (golden checks for them run on the pod), on
synthetic pin files: HF-hosted short QA (exact ids, ARC prompt + label), QMSum (manifest digest, length rule, order),
the frozen DevEval / BCB eval files (template round trip), and the config registry vs the kept benches."""

from __future__ import annotations

import hashlib
import json

import pytest
from h_evals_util import ChatTok

from kvt.config.load import load_evals
from kvt.evals import benches
from kvt.evals.benches import generation, sources
from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.generation import BcbBench, DevEvalBench, QmsumBench
from kvt.evals.benches.options import option_benches
from kvt.evals.protocol import build_prompt
from tests.fakes.fake_adapter import FakeConfig, fake_spec


def write_raw(hot, rel, data):  # noqa: ANN001, ANN201
    p = hot / "data" / sources.RAW_PIN / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return p


def test_arc_exact_ids_prompt_and_label(roots, monkeypatch):
    recs = [{"id": "Mercury_1", "question": "  Which is a gas? ", "choices": {"text": ["rock", "air"],
                                                                                "label": ["A", "B"]},
             "answerKey": "B"},
            {"id": "x", "question": "", "choices": {"text": ["a"], "label": ["A"]}, "answerKey": "A"}]
    monkeypatch.setattr(sources, "hf_dataset", lambda *a, **k: recs)
    arc = next(b for b in option_benches() if b.name == "arc_challenge")
    items = arc.items("eval")
    assert len(items) == 1                                                  # blank questions are not eligible
    it = items[0]
    sha = hashlib.sha256(b"Which is a gas?").hexdigest()
    assert it.id == f"allenai/ai2_arc:test:0:Mercury_1:{sha}"
    assert (it.question, it.options, it.gold, it.context) == ("Question: Which is a gas?", ("rock", "air"), "B", "")
    spec = load_evals().evals["arc"]
    model = fake_spec(FakeConfig())
    p = build_prompt(spec, it, model, ChatTok(61), qonly=False, templates=arc.templates)
    tok = ChatTok(61)
    assert list(p.ids) == tok.encode("Question: Which is a gas?\nAnswer:") and p.context_len == len(p.ids) - 1
    assert [list(o) for o in p.options] == [tok.encode(" rock"), tok.encode(" air")]


def qmsum_files(hot, n_test):  # noqa: ANN001, ANN201
    files = {}
    for split, n in (("test", n_test), ("train", 1)):
        for m in range(n):
            rec = {"meeting_transcripts": [{"speaker": "A", "content": f"hello {m}" * (50 if m == 0 else 1)}],
                   "general_query_list": [{"query": " sum up ", "answer": "ans"}],
                   "specific_query_list": [{"query": "who?", "answer": "A"}]}
            data = json.dumps(rec).encode()
            key = f"{split}/m{m}.json"
            write_raw(hot, f"{generation.QMSUM_DIR}/{key}", data)
            files[key] = hashlib.sha256(data).hexdigest()
    write_raw(hot, f"{generation.QMSUM_DIR}/manifest.json", {"files": files})
    return hashlib.sha256("".join(f"{k}\t{files[k]}\n" for k in sorted(files)).encode()).hexdigest()


def test_qmsum_loader(roots, monkeypatch):
    digest = qmsum_files(roots, 3)
    monkeypatch.setattr(generation, "QMSUM_FILES_DIGEST", digest)
    monkeypatch.setattr(generation, "QMSUM_QUERIES_TEST", 6)
    monkeypatch.setattr(generation, "QMSUM_MAX_TOKENS", 200)               # meeting m0 (long) fails the rule
    monkeypatch.setattr(generation, "QMSUM_EVAL", (4, 2))
    b = QmsumBench(name="qmsum", kind="free", task="qmsum", uses_filter=True)
    items = b.items("eval", ChatTok(61))
    assert sorted(it.id for it in items) == ["m1#g0", "m1#s0", "m2#g0", "m2#s0"]
    assert [it.id for it in items] == sorted((it.id for it in items),
                                             key=lambda i: hashlib.sha256(f"qmsum-v1\0{i}".encode()).hexdigest())
    it = next(x for x in items if x.id == "m1#g0")
    assert it.context == "A: hello 1" and it.doc == "document:m1"
    assert it.question == "Answer the following query about the meeting above in about 80 words.\nQuery: sum up"
    with pytest.raises(ValueError, match="filter tokenizer"):
        QmsumBench(name="qmsum", kind="free", task="qmsum", uses_filter=True).items("eval", None)
    monkeypatch.setattr(generation, "QMSUM_FILES_DIGEST", "0" * 64)
    with pytest.raises(RuntimeError, match="digest"):
        QmsumBench(name="qmsum", kind="free", uses_filter=True).items("eval", ChatTok(61))


def test_frozen_deveval_and_bcb(roots):
    q = "Please complete the f function based on the code above.\n\nThe code to be completed is:\n```Python\ndef f():\n```"
    write_raw(roots, "deveval/deveval-eval-v1.json", {"items": [
        {"id": "pkg.f", "context": "```Python\nimport os\n```", "question": q,
         "meta": {"name": "f", "document": "repo1", "context_tokens": 5}}]})
    it = DevEvalBench(name="deveval", kind="free", task="deveval").items("eval")[0]
    assert (it.id, it.context, it.question, it.doc) == ("pkg.f", "```Python\nimport os\n```", q, "document:repo1")
    write_raw(roots, "bcb/bcb-eval-v1.json", {"items": [
        {"id": "BigCodeBench/1", "context": "```python\nimport x\ndef task_func():\n```",
         "question": "Please provide a self-contained Python script that solves the problem above in a markdown code "
                     "block.", "meta": {"document": "lib:x"}}]})
    it = BcbBench(name="bcb", kind="free", task="bcb").items("eval")[0]
    assert it.doc == "document:lib:x" and it.context.startswith("```python\n")
    write_raw(roots, "bcb/bcb-eval-v1.json", {"items": [
        {"id": "BigCodeBench/1", "context": "```python\nimport x\n```", "question": "Something else.",
         "meta": {"document": "lib:x"}}]})
    with pytest.raises(ValueError, match="frozen prompt"):
        BcbBench(name="bcb", kind="free", task="bcb").items("eval")


def test_registry_matches_config():
    reg = load_evals()
    names = set(benches.names())
    assert names == {"hellaswag", "piqa", "arc_challenge", "quality_d50q10", "contractnli_d50q10",
                     "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k", "zebralogic", "zebralogic_cot",
                     "deveval", "qmsum", "math500", "bcb"}
    used = set()
    for spec in reg.evals.values():
        b: BenchBase = benches.bench(spec.bench)
        used.add(b.name)
        assert spec.task_splits == b.task_splits, spec.id
        if spec.mode == "choice":
            assert b.kind == "letter", spec.id
        elif spec.mode == "generate":
            assert (spec.scorer == "letter") == (b.kind == "letter"), spec.id
        assert b.version.startswith("v1+")
    assert used == names                                                     # no unused loader
