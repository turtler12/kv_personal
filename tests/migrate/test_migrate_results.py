"""Legacy eval rows / scores -> result and score RowLogs. Discovery reproduces the OLD ``reason_ci.discover`` pick on
files written at the old paths; cache selection reproduces old ``analysis._rowvals``; converted rows read back through
the new reader with the old retry merge."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from kvt.analysis.results import merge_retry, read_result, read_scores, score_path
from kvt.config.load import load_evals, load_models
from kvt.config.schema import BackendId
from kvt.evals.base import ArmId, BenchItem
from kvt.migrate import legacy as L
from kvt.migrate import results as R
from kvt.models.chat import chat_format
from kvt.scoring.common import text_sha
from tests.migrate.k_fixtures import LEGACY, expect

ROOTS = [LEGACY / "reason"]
BENCH = "quality_d50q10_think"


def _items(n: int = 4, gold: str = "B") -> tuple[BenchItem, ...]:
    return tuple(BenchItem(id=f"q{i}", doc=f"doc{i // 2}", context="c", question="q", options=("A", "B", "C", "D"),
                           gold=gold) for i in range(n))


def _target(eval_id: str = "quality_think", items_set: str = "eval") -> R.EvalTarget:
    spec = load_evals().evals[eval_id]
    arm = ArmId(kind="native", label="native:receiver", model="qwen3-8b", backend=BackendId(kind="hf"))
    return R.EvalTarget(spec=spec, items_set=items_set, items=_items(), bench_version="vtest",  # type: ignore[arg-type]
                        letter=spec.mode == "generate", arm=arm, fmt=chat_format("qwen3", {}))


def test_discover_matches_old_pick() -> None:
    got = L.discover(ROOTS, BENCH, "1.7B", "8B", first_max_new=4096)
    want = expect()["discover"]
    assert set(got) == set(want)
    for arm, f in got.items():
        assert str(f.first.relative_to(LEGACY)) == want[arm]["first"]
        assert (str(f.retry.relative_to(LEGACY)) if f.retry else None) == want[arm]["retry"]
    assert len(got["B"].losers) == 1
    first, retry = L.read_reason(got["B"].first)[1], L.read_reason(got["B"].retry)[1]
    assert {i: r["outcome"] for i, r in L.merge_retry(first, retry).items()} == expect()["merged_outcomes"]


def test_generated_rows_round_trip(tmp_path: Path) -> None:
    f = L.discover(ROOTS, BENCH, "1.7B", "8B", first_max_new=4096)["B"]
    t = _target()
    conv = R.convert_generated(t, f.first, f.retry, rule=R.ServedRule(revision="b" * 40), retok=None)
    assert conv.report["outside_items"] == 1 and conv.report["first"] == 4 and conv.report["retry"] == 1
    by = {r.rid: r for r in conv.rows}
    assert by["q1|first"].finish == "length" and by["q1|retry"].finish == "stop" and by["q1|retry"].max_new == 8000
    assert by["q0|first"].pred == "B" and by["q0|first"].correct
    assert by["q2|first"].pred == "C" and not by["q2|first"].correct      # re-parsed from the text (old readers did)
    assert by["q3|first"].looped and by["q0|first"].doc == "doc0"
    models = load_models()
    base, conflicts = R.write_rows(t, conv, models, root=tmp_path)
    assert conflicts == []
    head, rows = read_result(base)
    assert head["result_key"] == t.key(models) and head["code_commit"] == "legacy"
    merged, _first, waiting = merge_retry(rows)
    assert merged["q1"].pass_ == "retry" and not waiting
    assert R.write_rows(t, conv, models, root=tmp_path)[1] == []    # re-running is a no-op
    assert len(read_result(base)[1]) == 5
    from dataclasses import replace

    other = R.Converted(rows=[replace(r, text="other") if r.rid == "q0|first" else r for r in conv.rows])
    assert R.write_rows(t, other, models, root=tmp_path)[1] == ["q0|first"]   # another study disagrees: reported


def test_choice_rows_match_old_rowvals() -> None:
    nat = L.cache_rows(L.cache_path(LEGACY / "cache", model="8B", bench_key="quality_d50q10_abcd"),
                       L.cache_want("quality_d50q10_abcd", True, arm="native", model_id="Qwen/Qwen3-8B"))
    assert {k: float(v["value"]["correct"]) for k, v in nat.items()} == expect()["rowvals.native"]
    mp = L.cache_rows(L.cache_path(LEGACY / "cache", pair="1.7B-to-8B", bench_key="quality_d50q10_abcd"),
                      L.cache_want("quality_d50q10_abcd", True, arm="A->B(ctx)@rc-8660e1807241",
                                   mapper_digest=expect()["digest.ridge"]))
    assert {k: float(v["value"]["correct"]) for k, v in mp.items()} == expect()["rowvals.map"]
    t = _target("quality_off")
    with pytest.raises(R.ResultMigrationError, match="legacy gold"):   # q2's legacy label is A, the item says B
        R.convert_choice(t, nat)
    items = tuple(it if it.id != "q2" else BenchItem(id="q2", doc="doc1", context="c", question="q",
                                                      options=it.options, gold="A") for it in _items())
    conv = R.convert_choice(R.EvalTarget(**{**t.__dict__, "items": items}), nat)
    rows = {r.id: r for r in conv.rows}
    assert rows["q0"].pred == "B" and rows["q0"].correct and rows["q0"].option_mass == 0.9
    assert rows["q2"].gold == "A" and not rows["q2"].correct and rows["q2"].finish is None


def test_traces_retokenized() -> None:
    tf = L.trace_file(ROOTS, "quality_task_train", "8B", 1088)
    t = _target("quality_traces", "task_train")
    conv = R.convert_generated(t, tf, None, rule=R.ServedRule(revision="b" * 40),
                               retok=lambda text: [len(text)])
    by = {r.id: r for r in conv.rows}
    assert by["q0"].gen_ids == (11, 12, 0) and by["q1"].gen_ids == (len(by["q1"].text),)
    assert conv.report["retokenized"] == 1


def _score_tree(tmp: Path) -> tuple[Path, Path]:
    f = L.discover(ROOTS, BENCH, "1.7B", "8B", first_max_new=4096)["B"]
    first, retry = tmp / "first.jsonl", tmp / "retry.jsonl"
    shutil.copyfile(f.first, first)
    shutil.copyfile(f.retry, retry)
    return first, retry


def test_bcb_style_scores(tmp_path: Path) -> None:
    first, retry = _score_tree(tmp_path)
    ls = R.legacy_scorer("bcb", lock="31ee2bc7f098")
    _h, rows_first = L.read_reason(first)
    (tmp_path / "_scores").mkdir()
    lines = []
    for i, r in rows_first.items():
        lines.append({"id": i, "text_sha256": L.text_sha256(r["text"]), "scorer": "bcb-score-v1+env-31ee2bc7f098",
                      "pass": i == "q0", "kind": "ok", "status": "pass" if i == "q0" else "fail"})
    lines.append({"id": "q2", "text_sha256": L.text_sha256(rows_first["q2"]["text"]), "scorer": "bcb-score-v1+env-x",
                  "pass": True})   # another env: not the plotted key
    (tmp_path / "_scores" / "first.scores.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    t = _target()
    conv = R.convert_generated(t, first, retry, rule=R.ServedRule(revision="b"), retok=None)
    scores, counts = R.convert_scores(conv.rows, {"first": first, "retry": retry}, ls)
    assert counts["scored"] == 4 and counts["unscored"] == 1           # the retry row has no legacy score
    s = {x.id: x for x in scores}
    assert s["q0"].score == 1.0 and s["q0"].harness_lock == "31ee2bc7f098" and s["q2"].correct is False
    assert s["q0"].text_sha == text_sha(next(r.text for r in conv.rows if r.rid == "q0|first"))
    models = load_models()
    base, _ = R.write_rows(t, conv, models, root=tmp_path / "out")
    out = R.write_scores(base, t.key(models), ls, scores)
    head, rows = read_scores(out)
    assert out == score_path(base, "bcb@v1") and head["harness_lock"] == "31ee2bc7f098" and len(rows) == 4


def test_deveval_and_qmsum_rules(tmp_path: Path) -> None:
    first, _retry = _score_tree(tmp_path)
    settings = L.reason_header(first)["settings"]
    akey = L.deveval_arm_key(first, settings)
    assert akey == "native:8B:full"
    _h, rows = L.read_reason(first)
    sib = first.with_name("first.scores.jsonl")
    sib.write_text("".join(json.dumps({"id": i, "text_sha256": L.text_sha256(r["text"]), "arm_key": k,
                                       "scorer": "deveval-score-v2-clean", "pass": True}) + "\n"
                           for i, r in rows.items() for k in (akey, "other:arm")))
    got = L.score_rows(first, R.legacy_scorer("deveval", lock=None).rule)
    assert len(got) == len(rows) and all(v["arm_key"] == akey for v in got.values())
    q = R.legacy_scorer("qmsum_judge", lock=None)
    assert q.rule.field == "scorer_version" and q.rule.value == "qmsum-score-v1"
    with pytest.raises(R.ResultMigrationError):
        R.legacy_scorer("bcb", lock=None)


def test_letter_rescore(tmp_path: Path) -> None:
    from kvt.scoring.score import score_result

    f = L.discover(ROOTS, BENCH, "1.7B", "8B", first_max_new=4096)["B"]
    t = _target()
    conv = R.convert_generated(t, f.first, f.retry, rule=R.ServedRule(revision="b"), retok=None)
    models = load_models()
    base, _ = R.write_rows(t, conv, models, root=tmp_path)
    summ = score_result(t.spec, base, items={it.id: it for it in t.items})
    assert summ.new == 5 and summ.pending == 0
    _h, srows = read_scores(score_path(base, "letter@v1"))
    by = {(r["id"], r["pass"]): r for r in srows.values()}
    for r in conv.rows:
        assert by[(r.id, r.pass_)]["correct"] == bool(r.correct)


def test_openrouter_natives(tmp_path: Path) -> None:
    from kvt.config.load import load_endpoints
    from kvt.migrate.answers import legacy_backend

    eps = load_endpoints()
    settings = {"bench": "zebralogic", "version": "v1", "sampling": {}, "seed": 0, "max_new": 4096, "chat": "glm5_high",
                "native": "full", "model": "glm5.3",
                "api": {"service": "openrouter", "model": "z-ai/glm-5.3", "provider": "sail-research/fp8",
                        "reasoning": {"effort": "high"}}}
    path = tmp_path / "full-x.jsonl"
    rows = [{"id": f"q{i}", "arm": "B", "pred": "B", "gold": "B", "correct": True, "finished": True, "score": None,
             "looped": False, "gen_tokens": 5, "think_closed": True, "think_tokens": 2, "prompt_tokens": 50,
             "context_tokens": 40, "text": "<think>a</think>Answer: B", "sampler": "openrouter-v1",
             "api": {"model": "z-ai/glm-5.3-20260816", "provider": "SAIL"}} for i in range(2)]
    path.write_text("\n".join(json.dumps(x) for x in [{"settings": settings}, *rows]) + "\n")
    spec = load_evals().evals["zebralogic"]
    arm = ArmId(kind="native", label="native:receiver", model="glm5.3",
                backend=BackendId(kind="openrouter", endpoint=eps["glm5.3-zai-fp8"]))
    t = R.EvalTarget(spec=spec, items_set="eval", items=_items(2), bench_version="vtest", letter=True, arm=arm,
                     fmt=chat_format("glm5", {"effort": "high"}))
    rule = R.ServedRule(revision="x", endpoints=eps, model="glm5.3")
    conv = R.convert_generated(t, path, None, rule=rule, retok=None)
    assert conv.report["backend"] == BackendId(kind="openrouter", endpoint=eps["legacy-glm5.3-sail-research-fp8"]).identity()
    assert conv.served_pin == {"slug": "z-ai/glm-5.3-20260816", "provider": "sail-research", "quantization": "fp8"}
    assert conv.rows[0].sampler == "openrouter-v1" and conv.rows[0].served["provider"] == "sail-research"
    declared = ("glm5.3-zai-fp8", "legacy-glm5.3-sail-research-fp8")
    conv2 = R.convert_generated(t, path, None, rule=rule, retok=None, declared_legacy=declared)
    assert conv2.report["backend"] == legacy_backend(declared, eps)
    t2 = R.EvalTarget(**{**t.__dict__, "backend_identity": conv2.report["backend"]})
    assert t2.keyed_arm(load_models())["backend"]["kind"] == "legacy-multi-provider"
    assert t2.key(load_models()) != t.key(load_models())


def test_torn_last_line_dropped(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"settings": {"max_new": 1}}\n{"id": "a", "finished": true, "pred": "A", "correct": true}\n{"id": "b"')
    head, rows = L.read_reason(p)
    assert head["settings"]["max_new"] == 1 and set(rows) == {"a"}
    p.write_text('{"settings": {}}\n{"id": \n{"id": "a", "finished": true, "pred": null, "correct": false}\n')
    with pytest.raises(L.LegacyFormatError):
        L.read_reason(p)
