"""Candidate publication rejects mismatched weights, policy, and receiver restores."""

import copy

import pytest

from scripts.inkling_official_collect import collect, policy, verify_answer_loads, verify_mapping
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_score_candidate import plan_digest


def mapping_fixture():
    states = ["cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp"]
    maps = [
        dict(id=f"{i}-{s}", sha256=f"hash-{i}-{s}", target_visit=i, state=s, source_visits=[0, 1])
        for i in range(48)
        for s in states
    ]
    index = dict(run={}, source_visit_limit=12, maps={m["id"]: dict(sha256=m["sha256"]) for m in maps})
    fixed = policy(dict(tail=64, map_dtype="bfloat16", mini_tp=8, map_batch_rows=8192), index)
    expected = dict(model_revisions=dict(small="mini-revision", big="small-revision"))
    entry = dict(
        translation=dict(
            mapper_sha256=plan_digest(index),
            maps=maps,
            source_identity=dict(world=8, model_revision="mini-revision"),
            target_identity=dict(world=8, model_revision="small-revision"),
            weight_dtype="torch.bfloat16",
            batch_rows=8192,
            source_visit_limit=12,
        )
    )
    return entry, expected, fixed, index


def test_checkpoint_maps_are_all_complete_and_pinned():
    entry, expected, fixed, index = mapping_fixture()
    verify_mapping(entry, expected, fixed, plan_digest(index), index)
    for mutation in [
        lambda t: t.update(weight_dtype="torch.float32"),
        lambda t: t["maps"].pop(),
        lambda t: t["maps"][0].update(source_visits=[0, 12]),
        lambda t: t["maps"][0].update(sha256="changed"),
        lambda t: t.update(mapper_sha256="different"),
    ]:
        changed = copy.deepcopy(entry)
        mutation(changed["translation"])
        with pytest.raises(ValueError):
            verify_mapping(changed, expected, fixed, plan_digest(index), index)


def load_fixture():
    refs = [dict(sha256=f"rank-{r}") for r in range(8)]
    entry = dict(rank_receipts=refs)
    job = dict(prefix_length=4, boundary=dict(input_ids=list(range(7))))
    loads = [
        dict(rank=r, rank_sha256=f"rank-{r}", prefill_complete=True, prefix_length=4, native_tokens_observed=3)
        for r in range(8)
    ]
    return dict(mapping_receipt=entry, load_receipts=loads), entry, job


def test_generation_requires_every_receiver_rank_and_exact_cache():
    raw, entry, job = load_fixture()
    verify_answer_loads(raw, entry, job)
    for mutation in [
        lambda x: x["load_receipts"].pop(),
        lambda x: x["load_receipts"][4].update(rank_sha256="wrong"),
        lambda x: x["load_receipts"][0].update(native_tokens_observed=2),
    ]:
        changed = copy.deepcopy(raw)
        mutation(changed)
        with pytest.raises(ValueError):
            verify_answer_loads(changed, entry, job)


def test_teacher_forced_choice_restores_before_every_token():
    raw, entry, job = load_fixture()
    tokens = [
        dict(
            token_id=10 + i,
            request_id=f"choice-token-{i}",
            logprob=-1.0,
            load_receipts=[dict(r, native_tokens_observed=3 + i) for r in raw["load_receipts"]],
        )
        for i in range(2)
    ]
    choices = dict(choices=[dict(score_path="teacher_forced", tokens=tokens, mean_token_nll=1.0)])
    spec = dict(option_ids=[[10, 11]])
    verify_answer_loads(choices, entry, job, spec)
    choices["choices"][0]["tokens"][1]["load_receipts"][3]["rank_sha256"] = "bad-restore"
    with pytest.raises(ValueError):
        verify_answer_loads(choices, entry, job, spec)


def prepared(root, index_path, tail=64):
    save(root / "config.json", dict(tail=tail))
    save(
        root / "prepared.json",
        dict(
            files={"config.json": sha(root / "config.json")},
            checkpoint_pins=dict(checkpoint=sha(index_path)),
            code_pins={"runner.py": "frozen"},
            chunks=[],
        ),
    )


def test_pending_reports_all_denominators_and_can_add_matching_shard(tmp_path):
    suite, index, output = tmp_path / "suite", tmp_path / "index.json", tmp_path / "out"
    save(suite / "membership.json", {})
    save(index, dict(run={}))
    a, b = tmp_path / "a", tmp_path / "b"
    prepared(a, index)
    prepared(b, index)
    result = collect([a], suite, index, output, "frozen-one")
    identity = read(output / "candidate.json")
    assert result["actual_questions"] == 0 and result["requested_questions"] == 1300
    assert len(result["benchmarks"]) == 13 and not result["complete"]
    assert all(v["n"] == 0 and v["mean_score"]["mapped"] is None for v in result["benchmarks"].values())
    collect([a, b], suite, index, output, "frozen-one")
    assert read(output / "candidate.json") == identity
    prepared(b, index, tail=1024)
    with pytest.raises(ValueError, match="mix inference policies"):
        collect([a, b], suite, index, output, "frozen-one")


def test_complete_chunk_validates_original_prompt_and_boundary(tmp_path):
    import json

    from test_compact_memory import make_job

    from kvt_vllm.inkling_pilot import freeze_plan
    from scripts.inkling_window_repair import window_plan

    suite, output, root = tmp_path / "suite", tmp_path / "out", tmp_path / "run"
    entry, expected, _, index = mapping_fixture()
    index_path = tmp_path / "index.json"
    save(index_path, index)
    original = make_job(80)
    original["boundary"]["eval_id"] = "ruler@off"
    plan = freeze_plan(dict(kind="quality", quality={}, items=[original]))
    save(suite / "plans/ruler@off/plan.json", plan)
    window = window_plan(plan, window=64, fraction=0.5, per_eval=100)
    job = window["items"][0]
    expected.update(
        dataset="ruler@off",
        source_dataset="ruler@off",
        input_ids_sha256=original["boundary"]["input_ids_sha256"],
        generation=original["generation"],
        partition="test_fixture",
        prompt_tokens=len(original["boundary"]["input_ids"]),
    )
    save(suite / "membership.json", {job["uid"]: expected})
    config = dict(tail=64, map_dtype="bfloat16", mini_tp=8, map_batch_rows=8192)
    save(root / "config.json", config)
    folder = root / "tasks/ruler@off/chunks/000"
    save(folder / "plan.json", window)
    entry["rank_receipts"] = [dict(sha256=f"rank-{r}") for r in range(8)]
    save(folder / "mapping.json", dict(plan_sha256=window["plan_sha256"], items={job["uid"]: entry}))
    loads = [
        dict(
            rank=r,
            rank_sha256=f"rank-{r}",
            prefill_complete=True,
            prefix_length=job["prefix_length"],
            native_tokens_observed=len(job["boundary"]["input_ids"]) - job["prefix_length"],
        )
        for r in range(8)
    ]
    answers = {}
    for arm in ["small", "big", "mapped"]:
        revision = "mini-revision" if arm == "small" else "small-revision"
        answers[arm] = dict(
            status="ok",
            score_status="scored",
            score=1.0,
            answer_raw="A",
            input_ids_sha256=expected["input_ids_sha256"],
            generation=expected["generation"],
            runtime_attempt=dict(
                identity=dict(model_revision=revision),
                mapping_receipt=entry,
                load_receipts=loads,
                response=dict(raw_output_ids=[10], gen_tokens=1),
            ),
        )
    row = dict(uid=job["uid"], benchmark="ruler@off", doc="doc", question="Q", gold="A", answers=answers, flags=[])
    source = folder / "scored/questions-and-answers.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(row) + "\n")
    save(folder / "backed-up.json", dict(qa_sha256=sha(source), remote="fixture"))
    save(
        root / "prepared.json",
        dict(
            files={"config.json": sha(root / "config.json")},
            checkpoint_pins=dict(checkpoint=sha(index_path)),
            code_pins={},
            chunks=[dict(directory=str(folder.relative_to(root)))],
        ),
    )
    result = collect([root], suite, index_path, output, "test-mapper")
    assert result["actual_questions"] == 1 and result["benchmarks"]["ruler@off"]["n"] == 1
    assert not result["complete"]
    window["items"][0]["repair"]["window"] = 1024
    changed = freeze_plan({k: v for k, v in window.items() if k != "plan_sha256"})
    save(folder / "plan.json", changed)
    save(folder / "mapping.json", dict(plan_sha256=changed["plan_sha256"], items={job["uid"]: entry}))
    with pytest.raises(ValueError, match="boundary differs"):
        collect([root], suite, index_path, output, "test-mapper")
