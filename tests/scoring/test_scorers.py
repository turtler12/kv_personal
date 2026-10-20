"""Scorers on small fixtures: the text helpers reproduce the old scorers' outputs (goldens dumped by the old code,
tests/golden/I-score/make_scoring_golden.py), each scorer's kinds / outcomes, MATH-500 through the real math_verify
worker, DevEval's harness orchestration against a fake pass_k.py (the real harness runs only as a pod smoke) and the
QMSum judge against a fake client."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kvt.evals.base import BenchItem
from kvt.models.chat import FORMATS
from kvt.scoring import bcb, deveval, letter, math500, qmsum_judge
from kvt.scoring.base import SCORERS, score_file_name
from kvt.scoring.common import Reply, text_sha
from kvt.scoring.harness import WORKERS_DIR, env_hash, lock
from tests.analysis.i_score_tree import link_venv, row

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "golden" / "I-score" / "scoring.json").read_text())
QWEN = Reply(fmt=FORMATS["qwen3"], after_think=False)
QWEN_THINK = Reply(fmt=FORMATS["qwen3"], after_think=True)


def item(id: str, gold: str = "", *, doc: str = "d0", options: tuple[str, ...] = (), meta: dict | None = None
         ) -> BenchItem:
    return BenchItem(id=id, doc=doc, context="ctx", question="q", options=options, gold=gold, meta=meta or {})


# ------------------------------------------------------------------------------------------------- vs the old helpers
@pytest.mark.parametrize("case", GOLDEN["texts"], ids=lambda c: repr(c["text"][:24]))
def test_text_helpers_match_old(case: dict) -> None:
    t = case["text"]
    assert QWEN.final(t) == case["final_part"]
    assert QWEN_THINK.answer(t) == case["think_answer"]
    from kvt.evals.benches.extract import letter_extractor

    assert letter_extractor()(QWEN.final(t)) == case["letter"]
    assert math500.last_boxed(QWEN.final(t)) == case["last_boxed"]
    assert list(deveval.extract_body(QWEN.final(t), "add")) == case["extract_body"]


@pytest.mark.parametrize("case", GOLDEN["support"], ids=lambda c: repr(c["reply"]))
def test_parse_support_matches_old(case: dict) -> None:
    assert qmsum_judge.parse_support(case["reply"], case["n"]) == case["parsed"]


def test_env_hash_matches_old_keys(tmp_path: Path) -> None:
    """The lock hash formula + byte-equal workers reproduce the old gen_bcb / gen_math500 env hashes."""
    sp = tmp_path / "venv" / "lib" / "python3.10" / "site-packages"
    sp.mkdir(parents=True)
    for n in GOLDEN["env_hash"]["dists"]:
        (sp / n).mkdir()
    py = tmp_path / "venv" / "bin" / "python"
    assert env_hash(py, WORKERS_DIR / "math_verify_worker.py") == GOLDEN["env_hash"]["math500"]
    assert env_hash(py, WORKERS_DIR / "bcb_worker.py") == GOLDEN["env_hash"]["bcb"]
    assert lock("bcb", tmp_path) == GOLDEN["env_hash"]["bcb"]


def test_versions_are_registry_constants() -> None:
    for mod in (letter, deveval, bcb, math500, qmsum_judge):
        assert mod.NAME in SCORERS and mod.VERSION == SCORERS[mod.NAME].version
    assert score_file_name("deveval") == "deveval@v2-clean"
    assert SCORERS["bcb"].legacy_version == "bcb-score-v1"


# ------------------------------------------------------------------------------------------------- letter
def test_letter_outcomes() -> None:
    rows = [row("a", text="<think>x</think>\n\nAnswer: B<|im_end|>"),
            row("b", text="<think>x</think>\n\nAnswer: C<|im_end|>"),
            row("c", text="<think>x</think>\n\nI think so<|im_end|>"),
            row("d", text="<think>Answer: B", finish="length"),
            row("e", text="<think>x</think>\n\nAnswer: B<|im_end|>", looped=True)]
    items = {i: item(i, "B") for i in "abcde"}
    got = {s.id: s for s in letter.score(rows, items, harness=None, reply=QWEN)}
    assert {i: got[i].detail["outcome"] for i in got} == {"a": "correct", "b": "wrong", "c": "unparseable",
                                                         "d": "out_of_budget", "e": "looped"}
    assert [got[i].correct for i in "abcde"] == [True, False, False, False, False]
    assert got["a"].text_sha == text_sha(rows[0].text or "") and got["a"].scorer == "letter@v1"
    assert got["a"].harness_lock is None


# ------------------------------------------------------------------------------------------------- math500
def test_math500_with_real_worker(tmp_path: Path) -> None:
    env = link_venv(tmp_path / "mvenv")
    rows = [row("p1", text="so \\boxed{0.5}<|im_end|>"), row("p2", text="\\boxed{3}<|im_end|>"),
            row("p3", text="no box<|im_end|>"), row("p4", text="\\boxed{1}", finish="length"),
            row("p5", text="\\boxed{2}<|im_end|>")]
    items = {"p1": item("p1", "\\frac{1}{2}"), "p2": item("p2", "4"), "p3": item("p3", "1"), "p4": item("p4", "1"),
             "p5": item("p5", "The answer is \\boxed{2}.", meta={"split": "task_train"})}
    got = {s.id: s for s in math500.score(rows, items, harness=env, reply=QWEN, workers=2)}
    assert {i: (s.correct, s.detail["kind"]) for i, s in got.items()} == {
        "p1": (True, "ok"), "p2": (False, "ok"), "p3": (False, "no_boxed"), "p4": (False, "out_of_budget"),
        "p5": (True, "ok")}
    assert got["p5"].detail["key"] == "2"
    assert {s.harness_lock for s in got.values()} == {lock("math500", env)}


# ------------------------------------------------------------------------------------------------- deveval
FAKE_PASS_K = r'''
import argparse, json, os
ap = argparse.ArgumentParser()
for a in ("--output_file", "--log_file", "--source_code_root", "--data_file", "--n", "--k"):
    ap.add_argument(a)
a = ap.parse_args()
done = set()
if os.path.exists(a.log_file):
    done = {json.loads(l)["namespace"] for l in open(a.log_file) if l.strip()}
with open(a.log_file, "a") as log:
    for line in open(a.output_file):
        c = json.loads(line)
        if c["namespace"] in done:
            continue
        mark = os.path.join(os.path.dirname(a.log_file), "seen_" + c["namespace"])
        if "SLOW" in c["completion"] and not os.path.exists(mark):
            open(mark, "w").close()
            res = "TimeOut"
        else:
            res = "Pass" if ("PASS" in c["completion"] or "SLOW" in c["completion"]) else "Error"
        log.write(json.dumps({"namespace": c["namespace"], "Result": res}) + "\n")
'''


def _fake_deveval_env(tmp: Path) -> Path:
    env = link_venv(tmp / "deveval-env")
    h = env / "harness"
    (h / "Source_Code").mkdir(parents=True)
    (h / "pass_k.py").write_text(FAKE_PASS_K)
    (h / "check_source_code.py").write_text("print('ok')\n")
    rows = [{"namespace": f"pkg.mod.{n}", "project_path": repo} for n, repo in
            (("add", "Topic/repo1"), ("sub", "Topic/repo1"), ("mul", "Topic/repo2"), ("div", "Topic/repo2"),
             ("neg", "Topic/repo2"), ("inc", "Topic/repo3"))]
    (h / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return env


def test_deveval_orchestration_with_fake_harness(tmp_path: Path) -> None:
    env = _fake_deveval_env(tmp_path)
    code = "<think>plan</think>\n\n```python\ndef {n}(a, b):\n    return {body}\n```<|im_end|>"
    rows = [row("pkg.mod.add", text=code.format(n="add", body="a + b  # PASS")),
            row("pkg.mod.sub", text=code.format(n="sub", body="a - b")),
            row("pkg.mod.mul", text=code.format(n="mul", body="a * b  # SLOW")),
            row("pkg.mod.div", text="<think>p</think>```python\ndef div(a, b):\n    pass\n```<|im_end|>"),
            row("pkg.mod.neg", text="<think>never closed", finish="stop"),
            row("pkg.mod.inc", text="x", finish="length")]
    got = {s.id.split(".")[-1]: s for s in deveval.score(rows, {}, harness=env, reply=QWEN_THINK, workers=2,
                                                          retry_workers=1)}
    assert {k: (s.correct, s.detail["kind"], s.detail["result"]) for k, s in got.items()} == {
        "add": (True, "ok", "Pass"), "sub": (False, "ok", "Error"), "mul": (True, "ok", "Pass"),
        "div": (False, "empty_body", None), "neg": (False, "unparseable", None),
        "inc": (False, "out_of_budget", None)}
    assert got["mul"].detail["timeout_retried"] is True and got["add"].detail["timeout_retried"] is False
    assert got["add"].detail["repo"] == "Topic/repo1"
    assert len({s.harness_lock for s in got.values()}) == 1


def test_deveval_unknown_namespace(tmp_path: Path) -> None:
    env = _fake_deveval_env(tmp_path)
    with pytest.raises(KeyError):
        list(deveval.score([row("nope.f")], {}, harness=env, reply=QWEN))


# ------------------------------------------------------------------------------------------------- bcb
def test_bcb_kinds_without_running(tmp_path: Path) -> None:
    env = link_venv(tmp_path / "bcb-env")
    rows = [row("BigCodeBench/1", text="x", finish="length"), row("BigCodeBench/2", text="y", looped=True),
            row("BigCodeBench/3", text="<think>no close")]
    items = {r.id: item(r.id) for r in rows}
    got = {s.id: s for s in bcb.score(rows, items, harness=env, reply=QWEN_THINK)}
    assert {i: s.detail["kind"] for i, s in got.items()} == {"BigCodeBench/1": "out_of_budget",
                                                             "BigCodeBench/2": "looped", "BigCodeBench/3": "no_code"}
    assert not any(s.correct for s in got.values())


# ------------------------------------------------------------------------------------------------- qmsum
class _Reply:
    def __init__(self, content: str, finish: str = "stop", provider: str = "Google", model: str = "g-2.5-0619"):
        self.content, self.finish, self.error, self.provider, self.model = content, finish, None, provider, model


class _Endpoint:
    quantization, workers = "unknown", 2


class FakeClient:
    endpoint = _Endpoint()

    def __init__(self, answers: dict[str, list[_Reply]]) -> None:
        self.answers = answers
        self.bodies: list[dict] = []

    def body(self, messages, *, max_tokens, sampling, seed, thinking):  # noqa: ANN001
        return {"model": "google/gemini-2.5-flash", "messages": list(messages), "max_tokens": max_tokens,
                "seed": seed, "temperature": 0.0}

    def ask(self, body, *, attempts):  # noqa: ANN001
        self.bodies.append(body)
        summary = body["messages"][0]["content"].split("Summary:\n", 1)[1]
        return self.answers[summary].pop(0)


def test_qmsum_judge(tmp_path: Path) -> None:
    kf = tmp_path / "kf.json"
    facts = {"m#g0": ["A met B.", "They agreed."], "m#g1": ["X.", "Y.", "Z."], "m#g2": ["P.", "Q."],
             "m#g3": ["R.", "S."]}
    kf.write_text(json.dumps({"header": {}, "facts": facts}))
    rows = [row("m#g0", text="A met B and they agreed.<|im_end|>"), row("m#g1", text="Only X.<|im_end|>"),
            row("m#g2", text="loop loop", looped=True), row("m#g3", text="garbage<|im_end|>")]
    items = {i: item(i, gold=f"reference of {i}") for i in facts}
    client = FakeClient({"A met B and they agreed.": [_Reply("[1, 2]")],
                         "Only X.": [_Reply("", finish="length"), _Reply("```json\n[1]\n```")],
                         "garbage": [_Reply("none")] * qmsum_judge.ATTEMPTS})
    got = {s.id: s for s in qmsum_judge.score(rows, items, harness=None, reply=QWEN, client=client,
                                              keyfacts_path=kf, sleep=lambda s: None)}
    assert set(got) == {"m#g0", "m#g1", "m#g2"}            # m#g3: judgment missing -> not written (pending)
    assert got["m#g0"].score == 1.0 and got["m#g1"].score == pytest.approx(1 / 3)
    assert got["m#g2"].score == 0.0 and got["m#g2"].detail["zero_reason"] == "looped"
    assert got["m#g1"].detail["attempts"] == 2 and got["m#g0"].detail["served"]["provider"] == "Google"
    assert "rougeL" in got["m#g0"].detail and got["m#g0"].detail["words"] == 6
    assert all("seed" not in b for b in client.bodies)


def test_qmsum_served_drift(tmp_path: Path) -> None:
    from kvt.gen.openrouter import ServedDrift

    kf = tmp_path / "kf.json"
    kf.write_text(json.dumps({"facts": {"m#g0": ["a", "b"]}}))
    client = FakeClient({"ans": [_Reply("[1]", provider="Other")]})
    with pytest.raises(ServedDrift):
        list(qmsum_judge.score([row("m#g0", text="ans<|im_end|>")], {"m#g0": item("m#g0", "ref")}, harness=None,
                               reply=QWEN, client=client, keyfacts_path=kf,
                               served_pin={"slug": "g-2.5-0619", "provider": "Google", "quantization": "unknown"}))


def test_reply_of_header_uses_decoding_model() -> None:
    qwen = {"chat": "qwen3", "chat_options": {}}
    glm = {"chat": "glm5", "chat_options": {"effort": "high"}}
    assert Reply.of({"arm": {"kind": "mapped", "source": qwen, "receiver": glm}}, after_think=True).fmt.name == "glm5"
    assert Reply.of({"arm": {"kind": "native", "model": qwen}}, after_think=False).fmt.name == "qwen3"
    with pytest.raises(ValueError):
        Reply.of({}, after_think=False)


def test_workers_are_byte_equal_to_old() -> None:
    ref = Path(os.path.expanduser("~/kvt_ref/tools"))
    if not ref.exists():
        pytest.skip("~/kvt_ref not present")
    for name in ("bcb_worker.py", "math_verify_worker.py"):
        assert (WORKERS_DIR / name).read_bytes() == (ref / name).read_bytes()
