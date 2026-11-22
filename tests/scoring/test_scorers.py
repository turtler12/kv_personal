"""Scorers on small fixtures: the reply rule + text helpers reproduce the old scorers' outputs (goldens dumped by the
old code, tests/golden/I-score/make_scoring_golden.py) except where the clean rule differs on purpose (first close
marker, not the last), each scorer's kinds / outcomes, the unclosed-think rule under ``score_after_think``, the
registry decorators, the DevEval lock inputs, MATH-500 through the real math_verify worker, DevEval's harness
orchestration against a fake pass_k.py (the real harness runs only as a pod smoke) and the QMSum judge against a
fake client."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kvt.config.load import load_evals, load_globals
from kvt.evals.base import BenchItem
from kvt.models.chat import FORMATS
from kvt.scoring import bcb, cowtext_judge, deveval, letter, math500, qmsum_judge
from kvt.scoring.base import SCORERS, register_scorer, score_file_name, scorer_fn
from kvt.scoring.common import Reply, text_sha
from kvt.scoring.harness import WORKERS_DIR, HarnessMismatch, deveval_extra, env_hash, lock
from kvt.scoring.harness import scripts as harness_scripts
from tests.analysis.i_score_tree import link_venv, row

SETTINGS = load_globals().scorer
LETTER_PATTERN = load_evals().evals["quality@on"].prompt.answer_pattern
GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "golden" / "I-score" / "scoring.json").read_text())


def reply(thinking: bool, after_think: bool) -> Reply:
    return Reply(fmt=FORMATS["qwen3"], thinking=thinking, after_think=after_think, answer_pattern=LETTER_PATTERN,
                 boxed_fallback=True)


QWEN = reply(False, False)               # thinking off: the whole turn
QWEN_ON = reply(True, False)             # thinking on, an unclosed block parses the whole text (zebralogic)
QWEN_THINK = reply(True, True)           # thinking on, score_after_think (DevEval / BCB / MATH / QMSum _think)


def item(id: str, gold: str = "", *, doc: str = "d0", options: tuple[str, ...] = (), meta: dict | None = None
         ) -> BenchItem:
    return BenchItem(id=id, doc=doc, context="ctx", question="q", options=options, gold=gold, meta=meta or {})


# ------------------------------------------------------------------------------------------------- vs the old helpers
def _after_first(old: str | None, t: str) -> str | None:
    """The old (LAST close marker) value re-cut at the FIRST close marker: the clean rule (DECISIONS #17)."""
    if old is None or t.count("</think>") < 2:
        return old
    return t[t.index("</think>") + len("</think>"):].replace("<|endoftext|>", "").replace("<|im_end|>", "")


@pytest.mark.parametrize("case", GOLDEN["texts"], ids=lambda c: repr(c["text"][:24]))
def test_text_helpers_match_old(case: dict) -> None:
    t = case["text"]
    thinking, closed = "<think>" in t, "</think>" in t       # what think_stats records at generation time
    final = reply(thinking, False).cut(t, closed=closed)
    assert final == _after_first(case["final_part"], t)
    assert reply(True, True).cut(t, closed=closed) == _after_first(case["think_answer"], t)
    assert final is not None
    assert QWEN.letter(final) == case["letter"]
    if t.count("</think>") < 2:                            # the double-close row keeps "b</think>" in its reply
        assert math500.last_boxed(final) == case["last_boxed"]
        assert list(deveval.extract_body(final, "add")) == case["extract_body"]


def test_reply_rule() -> None:
    t = "<think>Answer: A</think>\n\nAnswer: B<|im_end|>"
    assert QWEN.cut(t, closed=False) == "<think>Answer: A</think>\n\nAnswer: B"      # thinking off: whole text
    assert QWEN_ON.cut(t, closed=True) == QWEN_THINK.cut(t, closed=True) == "\n\nAnswer: B"
    open_ = "<think>so Answer: C<|im_end|>"
    assert QWEN_ON.cut(open_, closed=False) == "<think>so Answer: C" and QWEN_THINK.cut(open_, closed=False) is None
    strict = Reply(fmt=FORMATS["qwen3"], thinking=False, after_think=False, answer_pattern=LETTER_PATTERN,
                   boxed_fallback=False)
    assert strict.letter("\\boxed{C}") is None and QWEN.letter("\\boxed{C}") == "C"
    with pytest.raises(ValueError):
        Reply(fmt=FORMATS["qwen3"], thinking=False, after_think=False, answer_pattern=None,
              boxed_fallback=False).letter("Answer: A")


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


def test_bcb_builder_reapplies_complete_frozen_pin(tmp_path: Path) -> None:
    script = harness_scripts.bcb_script(tmp_path / "bcb", tmp_path / "pin")
    requirements = '$P --reinstall -r bigcodebench/Requirements/requirements-eval.txt'
    portable = "grep -v '^bigcodebench @ ' \"$PIN/bcb_venv_freeze.txt\" > \"$R/bcb_venv_runtime.txt\""
    frozen = '$P --no-deps -r "$R/bcb_venv_runtime.txt"'
    assert requirements in script and portable in script and frozen in script
    assert script.index(requirements) < script.index(portable) < script.index(frozen)


def test_deveval_lock_covers_pin_list_and_python(tmp_path: Path) -> None:
    env = link_venv(tmp_path / "dv")
    (env / "harness").mkdir()
    (env / "harness" / "pass_k.py").write_text("x\n")
    a = lock("deveval", env)
    assert a != env_hash(env / "venv" / "bin" / "python", env / "harness" / "pass_k.py")
    assert any(x.startswith("python 3.") for x in deveval_extra(env))
    (env / "harness" / "constraints.txt").write_text("numpy<2\n")
    assert lock("deveval", env) != a


def test_versions_are_registry_constants() -> None:
    for mod in (letter, deveval, bcb, math500, qmsum_judge, cowtext_judge):
        assert mod.NAME in SCORERS and mod.VERSION == SCORERS[mod.NAME].version
        assert scorer_fn(mod.NAME) is mod.score
    with pytest.raises(ValueError):
        register_scorer("letter")(lambda: None)         # registered for kvt.scoring.letter, not this module
    assert score_file_name("deveval") == "deveval@v2-clean"
    assert SCORERS["bcb"].legacy_version == "bcb-score-v1"


# ------------------------------------------------------------------------------------------------- letter
def test_letter_outcomes() -> None:
    rows = [row("a", text="<think>x</think>\n\nAnswer: B<|im_end|>"),
            row("b", text="<think>Answer: B</think>\n\nAnswer: C<|im_end|>"),
            row("c", text="<think>x</think>\n\nI think so<|im_end|>"),
            row("d", text="<think>Answer: B", finish="length", think_closed=False),
            row("e", text="<think>x</think>\n\nAnswer: B<|im_end|>", looped=True),
            row("f", text="<think>so Answer: B<|im_end|>", think_closed=False)]
    items = {i: item(i, "B") for i in "abcdef"}
    got = {s.id: s for s in letter.score(rows, items, harness=None, reply=QWEN_ON)}
    assert {i: got[i].detail["outcome"] for i in got} == {"a": "correct", "b": "wrong", "c": "unparseable",
                                                         "d": "out_of_budget", "e": "looped", "f": "correct"}
    assert [got[i].correct for i in "abcdef"] == [True, False, False, False, False, True]
    strict = {s.id: s for s in letter.score(rows[5:], items, harness=None, reply=QWEN_THINK)}
    assert strict["f"].detail["outcome"] == "unparseable"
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
    got = {s.id: s for s in math500.score(rows, items, harness=env, reply=QWEN,
                                                **{**SETTINGS("math500"), "workers": 2})}
    assert {i: (s.correct, s.detail["kind"]) for i, s in got.items()} == {
        "p1": (True, "ok"), "p2": (False, "ok"), "p3": (False, "no_boxed"), "p4": (False, "out_of_budget"),
        "p5": (True, "ok")}
    assert got["p5"].detail["key"] == "2"
    assert {s.harness_lock for s in got.values()} == {lock("math500", env)}


@pytest.mark.parametrize(("text", "want"), [
    ("Pairs: $\\binom{16}{2} = 120$ counted twice.\n\nTherefore, 60 handshakes took place.", ("60", "number")),
    ("So the probability is $\\frac{1}{2}$.", ("\\frac{1}{2}", "math")),
    ("Final:\n\\[ x = \\frac{3}{4} \\]", ("\\frac{3}{4}", "math")),
    ("we get $5$ then \\boxed{7}, check $8$", ("7", "boxed")),
    ("Total: 1,234 apples", ("1234", "number")),
    ("Hence the answer is east.", ("east", "phrase")),
    ("I could not solve it.", (None, "none")),
    ("", (None, "none")),
])
def test_math500_lenient_answer(text: str, want: tuple[str | None, str]) -> None:
    assert math500.lenient_answer(text) == want


def test_math500_lenient_with_real_worker(tmp_path: Path) -> None:
    """The lenient side score verifies unboxed final answers; boxed rows match strict; looped / cut rows stay wrong."""
    env = link_venv(tmp_path / "mvenv")
    rows = [row("p1", text="so \\boxed{0.5}<|im_end|>"), row("p2", text="Therefore, 60 handshakes.<|im_end|>"),
            row("p3", text="no idea<|im_end|>"), row("p4", text="it is 1", finish="length"),
            row("p5", text="it is 1<|im_end|>", looped=True), row("p6", text="It is $\\frac{2}{4}$.<|im_end|>")]
    items = {i: item(i, g) for i, g in (("p1", "\\frac{1}{2}"), ("p2", "60"), ("p3", "1"), ("p4", "1"), ("p5", "1"),
                                        ("p6", "\\frac{1}{2}"))}
    kw = {**SETTINGS("math500"), "workers": 2}
    strict = {s.id: s for s in math500.score(rows, items, harness=env, reply=QWEN, **kw)}
    got = {s.id: s for s in math500.score_lenient(rows, items, harness=env, reply=QWEN, **kw)}
    assert {s.scorer for s in got.values()} == {"math500_lenient@v1"} and strict["p2"].scorer == "math500@v1"
    assert {i: (s.correct, s.detail["kind"]) for i, s in got.items()} == {
        "p1": (True, "ok"), "p2": (True, "ok"), "p3": (False, "no_pred"), "p4": (False, "out_of_budget"),
        "p5": (False, "looped"), "p6": (True, "ok")}
    assert [strict[i].correct for i in ("p1", "p2", "p6")] == [True, False, False]
    assert "source" not in strict["p1"].detail and got["p2"].detail["source"] == "number"
    assert {s.harness_lock for s in got.values()} == {s.harness_lock for s in strict.values()}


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
            row("pkg.mod.neg", text="<think>never closed", finish="stop", think_closed=False),
            row("pkg.mod.inc", text="x", finish="length")]
    got = {s.id.split(".")[-1]: s for s in deveval.score(rows, {}, harness=env, reply=QWEN_THINK, workers=2,
                                                          retry_workers=1, copies=2)}
    assert {k: (s.correct, s.detail["kind"], s.detail["result"]) for k, s in got.items()} == {
        "add": (True, "ok", "Pass"), "sub": (False, "ok", "Error"), "mul": (True, "ok", "Pass"),
        "div": (False, "empty_body", None), "neg": (False, "unparseable", None),
        "inc": (False, "out_of_budget", None)}
    assert got["mul"].detail["timeout_retried"] is True and got["add"].detail["timeout_retried"] is False
    assert got["add"].detail["repo"] == "Topic/repo1"
    assert len({s.harness_lock for s in got.values()}) == 1
    assert not list((env / "work" / "score").glob("completion_*")), "per-tag files are deleted once scored"


def test_deveval_missing_retry_result_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout retry the harness wrote no result for is an error, never a permanent TimeOut score."""
    env = _fake_deveval_env(tmp_path)
    real = deveval.run_repos

    def run_repos(env_, jobs, workers, k):  # noqa: ANN001, ANN202
        for repo, res in real(env_, jobs, workers, k):
            yield repo, ({} if any(t.startswith("scoreretry") for t, _ in jobs.values()) else res)

    monkeypatch.setattr(deveval, "run_repos", run_repos)
    code = "```python\ndef mul(a, b):\n    return a * b  # SLOW\n```<|im_end|>"
    with pytest.raises(RuntimeError, match="no harness result for pkg.mod.mul on its timeout retry"):
        list(deveval.score([row("pkg.mod.mul", text="<think>p</think>" + code)], {}, harness=env, reply=QWEN_THINK,
                           workers=1, retry_workers=1, copies=1))


def test_deveval_copies_score_in_parallel(tmp_path: Path) -> None:
    env = _fake_deveval_env(tmp_path)
    held, k = deveval.acquire(env, 2)                  # copy 0 busy: the next job takes copy 1, made on first use
    try:
        held1, k1 = deveval.acquire(env, 2)
        held1.__exit__()
    finally:
        held.__exit__()
    assert (k, k1) == (0, 1) and (env / "harness_1" / "pass_k.py").exists()


def test_deveval_unknown_namespace(tmp_path: Path) -> None:
    env = _fake_deveval_env(tmp_path)
    with pytest.raises(KeyError):
        list(deveval.score([row("nope.f")], {}, harness=env, reply=QWEN, **SETTINGS("deveval")))


# ------------------------------------------------------------------------------------------------- bcb
def test_bcb_kinds_without_running(tmp_path: Path) -> None:
    env = link_venv(tmp_path / "bcb-env")
    rows = [row("BigCodeBench/1", text="x", finish="length"), row("BigCodeBench/2", text="y", looped=True),
            row("BigCodeBench/3", text="<think>no close", think_closed=False)]
    items = {r.id: item(r.id) for r in rows}
    got = {s.id: s for s in bcb.score(rows, items, harness=env, reply=QWEN_THINK, **SETTINGS("bcb"))}
    assert {i: s.detail["kind"] for i, s in got.items()} == {"BigCodeBench/1": "out_of_budget",
                                                             "BigCodeBench/2": "looped", "BigCodeBench/3": "no_code"}
    assert not any(s.correct for s in got.values())
    with pytest.raises(HarnessMismatch):                  # the outer timeout is pinned in the byte-equal worker
        list(bcb.score(rows, items, harness=env, reply=QWEN_THINK, **{**SETTINGS("bcb"), "timeout_s": 1}))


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


class FakeCowClient(FakeClient):
    def ask(self, body, *, attempts):  # noqa: ANN001
        self.bodies.append(body)
        candidate = body["messages"][0]["content"].split("Candidate final visual state:\n", 1)[1]
        return self.answers[candidate].pop(0)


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
                         "garbage": [_Reply("none")] * int(SETTINGS("qmsum_judge")["attempts"])})
    got = {s.id: s for s in qmsum_judge.score(rows, items, harness=None, reply=QWEN, client=client,
                                              keyfacts_path=kf, sleep=lambda s: None, **SETTINGS("qmsum_judge"))}
    assert set(got) == {"m#g0", "m#g1", "m#g2"}            # m#g3: judgment missing -> not written (pending)
    assert got["m#g0"].score == 1.0 and got["m#g1"].score == pytest.approx(1 / 3)
    assert got["m#g2"].score == 0.0 and got["m#g2"].detail["zero_reason"] == "looped"
    assert got["m#g1"].detail["attempts"] == 2 and got["m#g0"].detail["served"]["provider"] == "Google"
    assert "rougeL" in got["m#g0"].detail and got["m#g0"].detail["words"] == 6
    assert all("seed" not in b and b["max_tokens"] == 4096 for b in client.bodies)


def test_qmsum_served_drift(tmp_path: Path) -> None:
    from kvt.gen.openrouter import ServedDrift

    kf = tmp_path / "kf.json"
    kf.write_text(json.dumps({"facts": {"m#g0": ["a", "b"]}}))
    client = FakeClient({"ans": [_Reply("[1]", provider="Other")]})
    with pytest.raises(ServedDrift):
        list(qmsum_judge.score([row("m#g0", text="ans<|im_end|>")], {"m#g0": item("m#g0", "ref")}, harness=None,
                               reply=QWEN, client=client, keyfacts_path=kf, **SETTINGS("qmsum_judge"),
                               served_pin={"slug": "g-2.5-0619", "provider": "Google", "quantization": "unknown"}))


def test_cowtext_fixed_rubric_judge() -> None:
    assert [cowtext_judge.parse_grade(x) for x in ("0", "```text\n0.5\n```", "1", "score: 1", "0.50")] == [
        0.0, 0.5, 1.0, None, None]
    rows = [row("a", text="cube moved<|im_end|>"), row("b", text="partial<|im_end|>"),
            row("c", text="loop", looped=True), row("d", text="bad judge<|im_end|>")]
    items = {key: item(key, gold="The cube is on the right.") for key in "abcd"}
    client = FakeCowClient({"cube moved": [_Reply("1")], "partial": [_Reply("no"), _Reply("0.5")],
                            "bad judge": [_Reply("unknown")] * int(SETTINGS("cowtext_judge")["attempts"])})
    got = {s.id: s for s in cowtext_judge.score(rows, items, harness=None, reply=QWEN, client=client,
                                                sleep=lambda s: None, **SETTINGS("cowtext_judge"))}
    assert set(got) == {"a", "b", "c"}
    assert got["a"].score == 1.0 and got["b"].score == 0.5 and got["c"].score == 0.0
    assert got["b"].detail["attempts"] == 2 and got["c"].detail["zero_reason"] == "looped"
    assert got["a"].detail["proxy"] == "text-not-official-media-cow-bench"
    assert all("seed" not in body and body["max_tokens"] == 1024 for body in client.bodies)


def test_cowtext_zero_and_pending_paths() -> None:
    rows = [row("empty", text="<|im_end|>"), row("length", text="candidate<|im_end|>", finish="length"),
            row("pending", text="unparsable<|im_end|>")]
    items = {r.id: item(r.id, gold="Expected state") for r in rows}
    client = FakeCowClient({"unparsable": [_Reply("score: 1")] * int(SETTINGS("cowtext_judge")["attempts"])})
    got = {s.id: s for s in cowtext_judge.score(
        rows, items, harness=None, reply=QWEN, client=client, sleep=lambda s: None, **SETTINGS("cowtext_judge"))}
    assert set(got) == {"empty", "length"}
    assert all(got[key].score == 0.0 and not got[key].detail["judged"] for key in got)
    assert got["empty"].detail["zero_reason"] == "empty"
    assert got["length"].detail["zero_reason"] == "out_of_budget"


def test_cowtext_rejects_sampling_and_served_drift() -> None:
    from kvt.gen.openrouter import ServedDrift

    rows = [row("a", text="candidate<|im_end|>")]
    items = {"a": item("a", gold="Expected state")}
    settings = SETTINGS("cowtext_judge")
    with pytest.raises(ValueError, match="provider_default"):
        list(cowtext_judge.score(rows, items, harness=None, reply=QWEN,
                                 client=FakeCowClient({}), **{**settings, "sampling": "temperature"}))
    client = FakeCowClient({"candidate": [_Reply("1", provider="Other")]})
    with pytest.raises(ServedDrift):
        list(cowtext_judge.score(rows, items, harness=None, reply=QWEN, client=client,
                                 served_pin={"slug": "g-2.5-0619", "provider": "Google",
                                             "quantization": "unknown"}, **settings))


def test_reply_of_header_uses_decoding_model_and_eval() -> None:
    evals = load_evals().evals
    qwen = {"chat": "qwen3", "chat_options": {}}
    glm = {"chat": "glm5", "chat_options": {"effort": "high"}}
    r = Reply.of({"arm": {"kind": "mapped", "source": qwen, "receiver": glm}}, evals["deveval@on"])
    assert r.fmt.name == "glm5" and r.thinking and r.after_think and r.answer_pattern is None
    z = Reply.of({"arm": {"kind": "native", "model": qwen}}, evals["zebralogic@on"])
    assert z.fmt.name == "qwen3" and z.thinking and not z.after_think
    assert z.answer_pattern == evals["zebralogic@on"].prompt.answer_pattern and z.boxed_fallback
    with pytest.raises(ValueError):
        Reply.of({}, evals["zebralogic@on"])


def test_workers_are_byte_equal_to_old() -> None:
    ref = Path(os.path.expanduser("~/kvt_ref/tools"))
    if not ref.exists():
        pytest.skip("~/kvt_ref not present")
    for name in ("bcb_worker.py", "math_verify_worker.py"):
        assert (WORKERS_DIR / name).read_bytes() == (ref / name).read_bytes()
