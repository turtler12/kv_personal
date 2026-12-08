import copy
from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_query_likelihood as q


def fixture(monkeypatch):
    ids = list(range(12 + 256 * 100 + 20))
    job = dict(
        uid="u",
        boundary=dict(input_ids=ids, native_head_tokens=12, input_ids_sha256=q.digest(ids)),
        prefix_length=12 + 256 * 100,
    )
    monkeypatch.setattr(
        q,
        "select_spans",
        lambda *a, **k: dict(
            ranking=[dict(range=[12 + i * 256, 12 + (i + 1) * 256], score=100 - i) for i in range(100)]
        ),
    )
    p = q.shortlist(job, None)
    return job, p


def test_shortlist_exact_16_lexical_16_uniform_no_labels(monkeypatch):
    job, p = fixture(monkeypatch)
    assert len(p["candidates"]) == 32
    assert len({tuple(c["range"]) for c in p["candidates"]}) == 32
    assert [c["kind"] for c in p["candidates"]].count("bm25") == 16
    assert [c["kind"] for c in p["candidates"]].count("uniform") == 16
    ids = job["boundary"]["input_ids"]
    for c in p["candidates"]:
        a, b = c["range"]
        assert c["prompt_ids"] == ids[:12] + ids[a:b] + ids[job["prefix_length"] :]
        assert c["prompt_ids"][c["query_start"] :] == c["query_ids"]
    with pytest.raises(ValueError, match="labels"):
        q.shortlist(dict(job, gold="A"), None)


def test_scores_only_actual_question_suffix_not_generated_token():
    c = dict(range=[12, 14], kind="bm25", prompt_ids=[1, 2, 3, 4], query_start=2, query_ids=[3, 4])
    output = SimpleNamespace(
        prompt_token_ids=[1, 2, 3, 4],
        finished=True,
        outputs=[SimpleNamespace(token_ids=[999])],
        request_id="real",
        prompt_logprobs=[None, None, {3: SimpleNamespace(logprob=-1.0)}, {4: SimpleNamespace(logprob=-3.0)}],
    )
    row = q.score_output(c, output)
    assert row["mean_query_logprob"] == -2 and row["discarded_next_token_ids"] == [999]
    output.outputs[0].token_ids = [111]
    assert q.score_output(c, output)["mean_query_logprob"] == -2
    output.prompt_logprobs[2] = {9: SimpleNamespace(logprob=-1.0)}
    with pytest.raises(ValueError, match="absent"):
        q.score_output(c, output)


def test_selection_uses_fixed_top12_and_bound_native_identity(monkeypatch):
    job, p = fixture(monkeypatch)
    rows = []
    for i, c in enumerate(p["candidates"]):
        values = [-(i + 1.0)] * len(c["query_ids"])
        rows.append(
            dict(
                range=c["range"],
                actual_prompt_ids=c["prompt_ids"],
                query_ids=c["query_ids"],
                query_token_logprobs=values,
                mean_query_logprob=sum(values) / len(values),
                request_id=str(i),
            )
        )
    receipt = dict(
        uid="u",
        policy=q.POLICY,
        prepared_sha256=q.digest(p),
        identity=dict(model_revision=q.MODEL_PINS["mini"], world=1),
        rows=rows,
        rerank_wall_ms=10,
    )
    captured = []

    def selected(job, tok, selection, policy):
        captured.append(selection)
        return dict(selective=dict(donor_input_ids=[1] * 1024))

    monkeypatch.setattr(q, "selected_job", selected)
    result = q.selection(job, None, p, receipt)
    assert sum(b - a for a, b in captured[0]["ranges"]) == 3072
    assert captured[0]["ranges"] == [[12, 12 + 12 * 256]]
    assert result["query_likelihood"]["source_rerank_forward_tokens"] == 32 * (12 + 256 + 20)
    bad = copy.deepcopy(receipt)
    bad["identity"]["model_revision"] = "wrong"
    with pytest.raises(ValueError, match="pinned"):
        q.selection(job, None, p, bad)
    bad = copy.deepcopy(receipt)
    bad["rows"][0]["mean_query_logprob"] = 0
    with pytest.raises(ValueError, match="probability"):
        q.selection(job, None, p, bad)


def test_rank_makes_one_real_batch_per_case_and_saves_raw_probabilities(tmp_path, monkeypatch):
    import json
    import sys

    jobs = [dict(uid=str(i), declared_window=w) for i, w in enumerate([65536, 65536, 131072, 131072, 262144, 262144])]
    prepared = {
        j["uid"]: dict(
            uid=j["uid"],
            candidates=[
                dict(
                    range=[12 + i * 256, 12 + (i + 1) * 256],
                    kind="bm25" if i < 16 else "uniform",
                    prompt_ids=[1, 2, 3, 4],
                    query_start=2,
                    query_ids=[3, 4],
                )
                for i in range(32)
            ],
        )
        for j in jobs
    }
    inputs = tmp_path / "inputs.json"
    inputs.write_text("{}")
    shortlists = tmp_path / "shortlists.json"
    shortlists.write_text(json.dumps(prepared))
    monkeypatch.setattr(q, "validate_bundle", lambda b, w: ([j for j in jobs if j["declared_window"] == w], {}))
    calls = []

    class LLM:
        def generate(self, prompts, params, use_tqdm):
            assert len(prompts) == len(params) == 32
            assert all(
                p["prompt_logprob_start"] == 1
                and p["prompt_logprobs"] == 0
                and p["max_tokens"] == 1
                and p["seed"] == 42
                for p in params
            )
            calls.append(prompts)
            return [
                SimpleNamespace(
                    prompt_token_ids=[1, 2, 3, 4],
                    finished=True,
                    outputs=[SimpleNamespace(token_ids=[9])],
                    request_id=str(32 * len(calls) + i),
                    prompt_logprobs=[
                        None,
                        None,
                        {3: SimpleNamespace(logprob=-2.0)},
                        {4: SimpleNamespace(logprob=-3.0)},
                    ],
                )
                for i in range(32)
            ]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **k: k))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **k: k))
    monkeypatch.setattr(
        q.pilot, "open_engine", lambda *a: (LLM(), dict(identity=dict(model_revision=q.MODEL_PINS["mini"], world=1)))
    )
    q.rank(SimpleNamespace(inputs=inputs, shortlists=shortlists, model=tmp_path / "model", output=tmp_path / "out"))
    assert len(calls) == 6
    done = json.loads((tmp_path / "out/complete.json").read_text())
    assert done["actual_rerank_requests"] == 192
    assert len(list((tmp_path / "out").glob("*.raw.json"))) == 6
    for r in done["rows"]:
        value = json.loads((tmp_path / "out" / r["file"]).read_text())
        assert all(v["mean_query_logprob"] == -2.5 for v in value["rows"])
