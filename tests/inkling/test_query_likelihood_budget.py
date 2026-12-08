import json
from types import SimpleNamespace

import pytest

from scripts import inkling_query_likelihood_budget_run as run


def test_prepare_freezes_all_caps_and_reuses_wrong_stops_without_reranking(tmp_path, monkeypatch):
    source = tmp_path / "old"
    source.mkdir()
    out = tmp_path / "new"
    out.mkdir()
    jobs = [dict(uid=str(i), declared_window=[65536, 65536, 131072, 131072, 262144, 262144][i]) for i in range(6)]
    bundle = dict(natural=dict(plan=dict(items=jobs)), policy=dict(frozen=True))
    decl = dict(frozen=True)
    monkeypatch.setattr(run, "SOURCE_RUNTIME", run.digest(bundle))
    monkeypatch.setattr(run, "SOURCE_DECL", run.digest(decl))
    for name, value in [
        ("runtime-only.json", bundle),
        ("predeclaration.json", decl),
        ("complete.json", dict(complete=True, answers=12)),
    ]:
        (source / name).write_text(json.dumps(value))
    caps = {("0", "evidence_only"), ("1", "mapped"), ("1", "evidence_only"), ("3", "mapped"), ("5", "mapped")}
    for j in jobs:
        folder = source / "profiles" / str(j["declared_window"]) / "measurements"
        folder.mkdir(parents=True, exist_ok=True)
        for arm in ["mapped", "evidence_only"]:
            capped = (j["uid"], arm) in caps
            ids = [1] * 128 if capped else [2] * 7
            row = dict(
                uid=j["uid"],
                arm=arm,
                status="ok",
                terminal=dict(
                    token_ids=ids,
                    response=dict(raw_output_ids=ids, finish="length" if capped else "stop", score=1 if capped else 0),
                ),
            )
            (folder / (run.digest([j["uid"], arm]) + ".json")).write_text(json.dumps(row))
    for name in ["shortlists.json", "geometry.json", "selection-complete.json", "question-position-audit.json"]:
        (source / name).write_text("{}")
    reg = run.prepare(dict(source_root=str(source), output=str(out), native_budget_root="frozen-native-budget"))
    assert {(r["uid"], r["arm"]) for r in reg["requests"]} == caps
    assert len(reg["reused"]) == 7 and reg["new_rerank_model_queries"] == reg["new_native_answers"] == 0
    assert not reg["selection_uses_correctness"]
    saved = json.loads((out / "runtime-only.json").read_text())
    assert {k: v for k, v in saved.items() if k not in ["requests", "budget"]} == bundle


def test_runtime_only_calls_frozen_requested_answers_and_2048(tmp_path, monkeypatch):
    from kvt_vllm import inkling_query_likelihood_budget_runtime as runtime

    jobs = [
        dict(uid="a", generation=dict(max_tokens=2048, temperature=0, seed=42)),
        dict(uid="b", generation=dict(max_tokens=2048, temperature=0, seed=42)),
    ]
    bundle = dict(natural={}, budget=2048, requests=[dict(uid="a", arm="mapped")], shortlists={}, rerank_receipts={})
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(bundle))
    output = tmp_path / "out"
    output.mkdir()
    monkeypatch.setattr(runtime, "jobs_with_budget", lambda *a: (jobs, {}))
    calls = []

    def measure(args, **kwargs):
        calls.append(kwargs)
        (output / "summary.json").write_text('{"records":[]}')

    monkeypatch.setattr(runtime.original.linked, "measure", measure)
    runtime.measure(SimpleNamespace(inputs=inputs, length=65536, output=output))
    assert calls[0]["requests"] == {("a", "mapped")}
    assert runtime.Service.answer_budget == 2048
    assert json.loads((output / "summary.json").read_text())["new_rerank_model_queries"] == 0
    bundle["requests"] *= 2
    inputs.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="capped-only"):
        runtime.measure(SimpleNamespace(inputs=inputs, length=65536, output=output))


def test_native_join_preserves_wrong_stops_and_flags_lost_wins(tmp_path):
    from scripts import inkling_query_likelihood_budget_score as score

    quality = tmp_path / "quality-six"
    quality.mkdir()
    rows, native = [], []
    for i in range(6):
        small = dict(score=int(i == 0), finish="stop", raw_output_ids=[i])
        mini = dict(score=0, finish="stop", raw_output_ids=[i + 10])
        mapped = dict(score=0, finish="stop", raw_output_ids=[i + 20])
        control = dict(score=int(i == 0), finish="stop", raw_output_ids=[i + 30])
        before = dict(small=small, mini=mini, mapped=mapped, evidence_only=control)
        rows.append(
            dict(
                uid=str(i),
                original_input_ids_sha256=str(i),
                cap128=before,
                candidate2048=dict(mapped=mapped, evidence_only=control),
                provenance={},
                flags=[],
            )
        )
        native.append(
            dict(
                uid=str(i),
                original_input_ids_sha256=str(i),
                cap128=dict(small=small, mini=mini),
                cap2048=dict(small=small, mini=mini),
                provenance={a: dict(reused=True) for a in ["mini", "small"]},
            )
        )
    paired = quality / "paired.jsonl"
    paired.write_text("".join(json.dumps(row) + "\n" for row in native))
    (quality / "verified.json").write_text(
        json.dumps(dict(readback_verified=True, files={"paired.jsonl": score.sha(paired)}))
    )
    (tmp_path / "status.json").write_text('{"stage":"complete"}')
    joined, summary = score.join_native(rows, tmp_path)
    assert len(joined) == 6
    assert summary["views"]["cap2048"]["native_full_credit"] == 1
    assert summary["views"]["cap2048"]["lost_native_full_credit"] == 1
    assert "lost_native_full_credit_at2048" in joined[0]["flags"]
    assert "mapped_hurts_passages" in joined[0]["flags"]
    rows[0]["cap128"]["small"] = dict(score=0)
    with pytest.raises(AssertionError):
        score.join_native(rows, tmp_path)
