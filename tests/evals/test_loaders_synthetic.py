"""Loader code paths of the benches whose data is not cached on HPC (golden checks for them run on the pod), on
synthetic pin files: HF-hosted short QA (exact ids, ARC prompt + label), QMSum (manifest digest, length rule, order),
the frozen DevEval / BCB eval files (template round trip), and the config registry vs the kept benches."""

from __future__ import annotations

import hashlib
import json

import pytest
from h_evals_util import RULES, ChatTok

from kvt.config.load import load_evals
from kvt.evals import benches
from kvt.evals.benches import generation, sources
from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.generation import BcbBench, CodeGenBench, CowTextBench, DevEvalBench, QmsumBench
from kvt.evals.benches.options import option_benches
from kvt.evals.protocol import build_prompt
from tests.fakes.fake_adapter import FakeConfig, fake_spec


def write_raw(hot, rel, data, pin=sources.RAW_PIN):  # noqa: ANN001, ANN201
    p = hot / "data" / pin / rel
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
    spec = load_evals().evals["arc@off"]
    items = arc.items("eval", prompt=spec.prompt, rules=RULES)
    assert len(items) == 1                                                  # blank questions are not eligible
    it = items[0]
    sha = hashlib.sha256(b"Which is a gas?").hexdigest()
    assert it.id == f"allenai/ai2_arc:test:0:Mercury_1:{sha}"
    assert (it.question, it.options, it.gold, it.context) == ("Question: Which is a gas?", ("rock", "air"), "B", "")
    model = fake_spec(FakeConfig())
    p = build_prompt(spec, it, model, ChatTok(61), qonly=False)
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
    prompt = load_evals().evals["qmsum@off"].prompt

    def load():  # noqa: ANN202
        return QmsumBench(name="qmsum", task="qmsum").items("eval", prompt=prompt, rules=RULES)

    items = load()     # every test query: no length rule (m0's long transcript is beyond small windows, not dropped)
    assert sorted(it.id for it in items) == ["m0#g0", "m0#s0", "m1#g0", "m1#s0", "m2#g0", "m2#s0"]
    assert [it.id for it in items] == sorted((it.id for it in items),
                                             key=lambda i: hashlib.sha256(f"qmsum-v1\0{i}".encode()).hexdigest())
    it = next(x for x in items if x.id == "m1#g0")
    assert it.context == "A: hello 1" and it.doc == "document:m1"
    assert it.question == "Answer the following query about the meeting above in about 80 words.\nQuery: sum up"
    monkeypatch.setattr(generation, "QMSUM_FILES_DIGEST", "0" * 64)
    with pytest.raises(RuntimeError, match="digest"):
        QmsumBench(name="qmsum", task="qmsum").items("eval", prompt=prompt, rules=RULES)


def test_cowtext_loader_is_deterministic_text_proxy(roots):
    rows = [{"category": "image-to-video", "inputText": " Move the red cube. ",
             "inputImageDesc": " A red cube is left of a blue sphere. ",
             "outputExpect": " The red cube is right of the sphere. "},
            {"category": "text-to-image", "inputText": "Draw a green cup.",
             "inputImageDesc": "No starting image.", "outputExpect": "A green cup is visible."}]
    write_raw(roots, "cowtext/cowtext-eval-v1.json", rows)
    prompt = load_evals().evals["cowtext@off"].prompt
    items = CowTextBench(name="cowtext").items("eval", prompt=prompt, rules=RULES)
    assert [item.id.split(":")[:2] for item in items] == [["cowtext", "0000"], ["cowtext", "0001"]]
    assert items[0].context == ("Category: image-to-video\nInput text: Move the red cube.\n"
                                "Input image description: A red cube is left of a blue sphere.")
    assert items[0].question == ("Describe the expected final visual state concisely. Return only the final "
                                 "visual-state text.")
    assert items[0].gold == "The red cube is right of the sphere."
    assert items[0].meta["proxy"] == "text-not-official-media-cow-bench"
    assert benches.BENCHES["cowtext"].task_splits is False


def test_cowtext_loader_rejects_non_frozen_schema(roots):
    write_raw(roots, "cowtext/cowtext-eval-v1.json", [{"category": "x", "inputText": "y"}])
    with pytest.raises(ValueError, match="expected exactly"):
        CowTextBench(name="cowtext").items("eval", prompt=load_evals().evals["cowtext@off"].prompt, rules=RULES)


def test_cowtext_loader_accepts_pinned_object_envelope(roots):
    row = {"category": "text-to-image", "inputText": "Draw a cup.",
           "inputImageDesc": "No starting image.", "outputExpect": "A cup is visible."}
    write_raw(roots, "cowtext/cowtext-eval-v1.json", {"items": [row]})
    items = CowTextBench(name="cowtext").items(
        "eval", prompt=load_evals().evals["cowtext@off"].prompt, rules=RULES)
    assert len(items) == 1 and items[0].gold == "A cup is visible."
    assert items[0].meta == {"category": "text-to-image", "proxy": "text-not-official-media-cow-bench"}


@pytest.mark.parametrize(("payload", "message"), [
    ({"wrong": []}, "list or an object with an items list"),
    ({"items": "not-a-list"}, "list or an object with an items list"),
    ([{"category": "x", "inputText": "y", "inputImageDesc": "z", "outputExpect": 1}], "fields must be strings"),
    ([{"category": "x", "inputText": " ", "inputImageDesc": "z", "outputExpect": "w"}],
     "fields must be non-empty strings"),
    ([{"category": "x", "inputText": "y", "inputImageDesc": "z", "outputExpect": "w", "extra": "no"}],
     "expected exactly"),
])
def test_cowtext_loader_rejects_bad_container_and_values(roots, payload, message):  # noqa: ANN001
    write_raw(roots, "cowtext/cowtext-eval-v1.json", payload)
    with pytest.raises(ValueError, match=message):
        CowTextBench(name="cowtext").items(
            "eval", prompt=load_evals().evals["cowtext@off"].prompt, rules=RULES)


@pytest.mark.parametrize(("name", "rows", "count_name", "ids", "salt"), [
    ("humaneval", [
        {"task_id": "HumanEval/2", "prompt": "def f(x):\n    ", "canonical_solution": "return x",
         "test": "def check(fn): assert fn(2) == 2", "entry_point": "f"},
        {"task_id": "HumanEval/1", "prompt": "def g(x):\n    ", "canonical_solution": "return x",
         "test": "def check(fn): assert fn(3) == 3", "entry_point": "g"}],
     "HUMANEVAL_TASKS", ["HumanEval/1", "HumanEval/2"], "humaneval-v1"),
    ("mbpp", [
        {"task_id": 9, "prompt": "Return x.", "code": "def f(x): return x", "test_imports": [],
         "test_list": ["assert f(2) == 2"]},
        {"task_id": 3, "prompt": "Double x.", "code": "def f(x): return 2*x", "test_imports": ["import math"],
         "test_list": ["assert f(2) == 4"]}],
     "MBPP_TASKS", ["MBPP/3", "MBPP/9"], "mbpp-sanitized-v1"),
])
def test_codegen_loaders_are_pinned_salted_and_split(monkeypatch, name, rows, count_name, ids, salt):  # noqa: ANN001
    seen = {}

    def fake_hf(dataset_id, *, name, split, revision):  # noqa: ANN001, ANN202
        seen.update(dataset_id=dataset_id, config=name, split=split, revision=revision)
        return rows

    monkeypatch.setattr(sources, "hf_dataset", fake_hf)
    monkeypatch.setattr(generation, count_name, len(rows))
    spec = load_evals().evals[f"{name}@off"]
    items = list(CodeGenBench(name=name).items("eval", prompt=spec.prompt, rules=RULES))
    assert seen["split"] == "test" and len(seen["revision"]) == 40
    assert sorted(i.id for i in items) == ids
    assert [i.id for i in items] == sorted(ids, key=lambda x: hashlib.sha256(f"{salt}\0{x}".encode()).hexdigest())
    assert all(i.context and i.question for i in items)
    prompt = build_prompt(spec, items[0], fake_spec(FakeConfig()), ChatTok(61), qonly=False)
    assert 0 < prompt.context_len < len(prompt.ids), "problem/prompt is mapped, instruction remains receiver-native"


def test_frozen_deveval_and_bcb(roots):
    q = "Please complete the f function based on the code above.\n\nThe code to be completed is:\n```Python\ndef f():\n```"
    from kvt.evals.benches.deveval_build import EVAL_FILE, EVAL_PIN

    write_raw(roots, EVAL_FILE, {"items": [            # loader v2: the eval-deveval-v2 pin (no length rule)
        {"id": "pkg.f", "context": "```Python\nimport os\n```", "question": q,
         "meta": {"name": "f", "document": "repo1"}}]}, pin=EVAL_PIN)
    evals = load_evals().evals

    def load(b, eval_id):  # noqa: ANN001, ANN202
        return b.items("eval", prompt=evals[eval_id].prompt, rules=RULES)

    it = load(DevEvalBench(name="deveval", task="deveval"), "deveval@off")[0]
    assert (it.id, it.context, it.question, it.doc) == ("pkg.f", "```Python\nimport os\n```", q, "document:repo1")
    write_raw(roots, "bcb/bcb-eval-v1.json", {"items": [
        {"id": "BigCodeBench/1", "context": "```python\nimport x\ndef task_func():\n```",
         "question": "Please provide a self-contained Python script that solves the problem above in a markdown code "
                     "block.", "meta": {"document": "lib:x"}}]})
    it = load(BcbBench(name="bcb", task="bcb"), "bcb@off")[0]
    assert it.doc == "document:lib:x" and it.context.startswith("```python\n")
    write_raw(roots, "bcb/bcb-eval-v1.json", {"items": [
        {"id": "BigCodeBench/1", "context": "```python\nimport x\n```", "question": "Something else.",
         "meta": {"document": "lib:x"}}]})
    with pytest.raises(ValueError, match="frozen prompt"):
        load(BcbBench(name="bcb", task="bcb"), "bcb@on")


def test_registry_matches_config():
    reg = load_evals()
    names = set(benches.names())
    assert names == {"hellaswag", "piqa", "arc_challenge", "quality_d50q10", "contractnli_d50q10",
                     "bamboo_paperqa_16k", "longhealth_test", "longbench2", "zebralogic", "zebralogic_cot",
                     "deveval", "qmsum", "cowtext", "math500", "bcb", "humaneval", "mbpp", "ruler", "ruler_gen",
                     "ruler_vt", "mrcr", "locomo", "longreason", "gsminf", "docmath"}
    used = set()
    for spec in reg.evals.values():
        b: BenchBase = benches.bench(spec.bench)
        used.add(b.name)
        assert spec.task_splits == b.task_splits, spec.id
        if spec.mode == "generate":
            assert (spec.scorer == "letter") == (spec.prompt.answer_pattern is not None), spec.id
    assert used == names                                                     # no unused loader
