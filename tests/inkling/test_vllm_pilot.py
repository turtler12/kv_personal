"""CPU bookkeeping/real fitter tests; synthetic cases are not benchmark results."""

import copy
import json
import os
import time
from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_map import arguments
from test_vllm_map import trained as trained

from kvt_vllm import inkling_pilot as p
from kvt_vllm.inkling_transfer import TransferPlan, observe_native_suffix, save_rank
from scripts import inkling_quality as q
from scripts.inkling_day1_documents import FAMILIES
from scripts.inkling_selection import boundary_score


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def raw_plan():
    return p.prepare_raw([{"id": "raw", "input_ids": [1, 2, 3, 4]}], kind="latency")


def quality_inputs():
    from kvt.config.load import load_evals, to_dict
    spec = to_dict(load_evals().evals["ruler@off"])
    row = dict(id="1", doc="doc", context="key=blue", question="What is the key?", options=[],
               gold='["blue"]', history=[], meta={"task": "niah_single_1", "length": "4096"})
    manifest = q.freeze_manifest({"ruler@off": [row]}, 1, 42,
                                {"evals": {"ruler@off": {"spec": spec, "bench_version": "fixture"}}})
    item = manifest["items"][0]
    ids = list(range(20))
    boundary = {"uid": item["uid"], "input_ids": ids, "input_ids_sha256": p.digest(ids),
                "native_head_tokens": 12, "mapped_context_tokens": 4, "native_suffix_tokens": 4, "prompt_tokens": len(ids),
                "mapped_token_slice": [12, 16], "reasoning_effort": "none", "rendered_prompt_sha256": "fixture",
                "prompt_sha256": q.input_payload(item, spec)["prompt_sha256"]}
    ledger = {"format": "inkling-quality-token-ledger-v1", "manifest_sha256": manifest["manifest_sha256"],
              "models": {"mini": {"revision": "mini-pin"}, "small": {"revision": "small-pin"}}, "items": [boundary]}
    ledger["ledger_sha256"] = q.digest(ledger)
    native = dict(kind="python", model="mini", revision="mini-pin", chat="qwen3", entrypoint="unused:unused")
    big = dict(native, model="small", revision="small-pin")
    config = {"arms": {"small": native, "big": big, "mapped": dict(big, source_revision="mini-pin", mapper_digest="pending")}}
    return manifest, ledger, config


def test_repair_counts_context_moved_into_native_suffix():
    original = quality_inputs()[1]["items"][0]
    assert p.recomputed_context_tokens(original, original) == 0
    repaired = dict(original, native_suffix_tokens=6, mapped_context_tokens=2)
    assert p.recomputed_context_tokens(repaired, original) == 2
    with pytest.raises((RuntimeError, ValueError), match="native suffix"):
        p.recomputed_context_tokens(dict(repaired, native_suffix_tokens=5), original)


def test_quality_keeps_head_document_positions_and_variable_native_suffix():
    plan = p.prepare_quality(*quality_inputs())
    job = plan["items"][0]
    assert job["prefix_length"] == 16
    assert job["source_artifact"] == "mini-" + p.digest(list(range(16)))
    assert job["head_artifact"] == "head-" + p.digest(list(range(12)))
    assert job["boundary"]["native_suffix_tokens"] == 4
    assert "key=blue" in str(job["messages"])
    assert job["generation"]["temperature"] == 0
    p.check_plan(plan)


@pytest.mark.parametrize("field,value", [("native_head_tokens", 11), ("prompt_sha256", "wrong"), ("reasoning_effort", "high")])
def test_quality_rejects_wrong_boundary_or_prompt(field, value):
    manifest, ledger, config = quality_inputs()
    ledger["items"][0][field] = value
    ledger["ledger_sha256"] = q.digest({k: v for k, v in ledger.items() if k != "ledger_sha256"})
    with pytest.raises(ValueError):
        p.prepare_quality(manifest, ledger, config)


def test_raw_and_selection_exact_one_native_prompt_token(tmp_path):
    plan = raw_plan()
    job = plan["items"][0]
    assert job["prefix_length"] == 3 and job["head_artifact"] is None
    assert job["generation"]["max_tokens"] == 1
    case = {"id": "select", "family": "fixture", "prompt_ids": [7, 8, 9], "prefix_length": 2,
            "target_token_id": 10, "input_ids_sha256": p.digest([7, 8, 9, 10])}
    selected = p.prepare_raw([case], kind="selection")["items"][0]
    assert selected["boundary"]["input_ids"] == [7, 8, 9]
    assert selected["prefix_length"] == 2
    assert selected["generation"] == dict(temperature=1.0, seed=42, max_tokens=1, top_p=1.0, top_k=-1, logprob_token_ids=[10])
    with pytest.raises(ValueError, match="held-out document"):
        p.prepare_raw([dict(case, target_token_id=11)], kind="selection")
    p.bind_root(tmp_path, plan)
    p.bind_root(tmp_path, plan)
    with pytest.raises(ValueError, match="another frozen"):
        p.bind_root(tmp_path, p.prepare_raw([case], kind="selection"))
    plan["items"][0]["generation"]["max_tokens"] = 2
    with pytest.raises(ValueError, match="digest mismatch"):
        p.check_plan(plan)


def test_daytime_bound_and_frozen_engine_safeguards(tmp_path):
    with pytest.raises(ValueError, match="daytime"):
        p.prepare_raw([{"id": "oversized", "input_ids": [0] * 262145}], kind="latency")
    args = NS(tp=8, batch_tokens=1024, max_model_len=None, model=str(tmp_path), revision="pin",
              gpu_memory_utilization=.85, engine_config=None)
    settings = p.engine_kwargs(args, tmp_path, raw_plan())
    assert settings["max_model_len"] == 5
    assert settings["worker_extension_cls"] == "kvt_vllm.inkling_rpc.InklingRPCWorkerExtension"
    assert settings["logprobs_mode"] == "raw_logprobs"
    assert not settings["enable_prefix_caching"] and not settings["async_scheduling"]
    assert settings["max_num_seqs"] == 1 and settings["kv_cache_dtype"] == "bfloat16"
    args.max_model_len = 4
    with pytest.raises(ValueError, match="truncates"):
        p.engine_kwargs(args, tmp_path, raw_plan())
    args.max_model_len, args.engine_config = None, tmp_path / "override.json"
    write(args.engine_config, {"enable_prefix_caching": True})
    with pytest.raises(ValueError, match="safeguards"):
        p.engine_kwargs(args, tmp_path, raw_plan())


def suffix_receipt(root, job, *, request="request"):
    n, total = job["prefix_length"], len(job["boundary"]["input_ids"])
    rank = {"rank": 0, "identity": {"model_revision": "pin"}, "sha256": "state"}
    previous = None
    for start, stop in ((n, n + 1), (n + 1, total)) if total - n > 1 else ((n, total),):
        plan = TransferPlan(request, "mapped", n, p.digest(job["boundary"]["input_ids"][:n]),
                            (), receipts=[rank], native_tokens=stop - start, prompt_length=total,
                            native_start=start, native_stop=stop, restore=previous is None)
        previous = observe_native_suffix(plan, rank, previous, stop - start, [request])
    previous.update(rank=0, identity=rank["identity"])
    path = root / "mapped.loaded.rank0.json"
    write(path, previous)
    return rank, path, previous


def test_complete_actual_connector_receipts_and_stale_rejection(tmp_path):
    job = p.prepare_quality(*quality_inputs())["items"][0]
    began = time.time_ns()
    rank, path, receipt = suffix_receipt(tmp_path, job)
    assert p.verify_loaded(tmp_path, "mapped", [rank], job, "request", began) == [receipt]
    os.utime(path, ns=(1, 1))
    with pytest.raises(ValueError, match="stale"):
        p.verify_loaded(tmp_path, "mapped", [rank], job, "request", began)


@pytest.mark.parametrize("change", ["restore", "gap", "count", "request", "artifact"])
def test_suffix_receipt_rejects_partial_wrong_or_repeated_restore(tmp_path, change):
    job = p.prepare_quality(*quality_inputs())["items"][0]
    rank, path, receipt = suffix_receipt(tmp_path, job)
    if change == "restore":
        receipt["native_prefill_chunks"][1]["restored_prefix"] = True
    elif change == "gap":
        receipt["native_prefill_chunks"][1]["start"] += 1
    elif change == "count":
        receipt["native_tokens_observed"] -= 1
    else:
        receipt["request_id" if change == "request" else "artifact"] = "wrong"
    write(path, receipt)
    with pytest.raises(ValueError):
        p.verify_loaded(tmp_path, "mapped", [rank], job, "request", 0)


def test_map_stage_real_trained_checkpoint_and_resume(trained, tmp_path):
    directory, sources, kwargs = arguments(trained, length=9, head=2)
    ids = list(range(10))
    boundary = {"input_ids": ids, "input_ids_sha256": p.digest(ids), "native_head_tokens": 2,
                "mapped_context_tokens": 7, "native_suffix_tokens": 1}
    job = p._job("fixture", boundary, {"max_tokens": 1})
    plan = p.freeze_plan({"kind": "latency", "items": [job]})
    for role, envelopes, artifact in (("mini", sources, job["source_artifact"]),
                                      ("small", kwargs["heads"], job["head_artifact"])):
        stage = tmp_path / role
        stage.mkdir()
        write(stage / "engine.json", {"identity": envelopes[0]["identity"], "signature": envelopes[0]["snapshot"]["signature"]})
        for e in envelopes:
            save_rank(stage, artifact, e["snapshot"], e["identity"], e["prefix_sha256"])
    torch.save(kwargs["embedding_bundle"], tmp_path / "mini" / (job["source_artifact"] + ".embeddings.pt"))
    args = NS(checkpoint=directory, resident=True, device="cpu", batch_rows=2)
    p.map_stage(args, plan, tmp_path)
    report = json.loads((tmp_path / "mapping.json").read_text())
    entry = report["items"]["fixture"]
    assert entry["translation"]["native_head_tokens"] == 2
    assert entry["translation"]["translated_context_tokens"] == 7
    assert entry["translation"]["mode"] == "resident"
    assert entry["includes_disk_io"] and not entry["reused"]
    p.map_stage(args, plan, tmp_path)
    resumed = json.loads((tmp_path / "mapping.json").read_text())["items"]["fixture"]
    assert resumed["reused"] and resumed["rank_receipts"] == entry["rank_receipts"]


def test_capture_reuses_identical_head_and_zero_head_never_forwards(tmp_path, monkeypatch):
    plan = p.prepare_quality(*quality_inputs())
    plan["items"].append(dict(plan["items"][0], uid="second-question"))
    info = {"identity": {"model_revision": "small-pin"}, "signature": []}
    monkeypatch.setattr(p, "open_engine", lambda *args: (None, info))
    seen = []

    def generate(llm, ids, generation, *, transfer, capture):
        assert capture
        seen.append(ids)
        write(tmp_path / "small" / (transfer["inkling_artifact"] + ".rank0.json"), {})

    monkeypatch.setattr(p, "native_generate", generate)
    monkeypatch.setattr(p, "verify_ranks", lambda *args: [])
    p.capture_stage(NS(role="small", tp=1), plan, tmp_path)
    assert seen == [list(range(12))]
    records = json.loads((tmp_path / "small" / "capture.json").read_text())["records"]
    assert [r["reused"] for r in records] == [False, True]
    p.capture_stage(NS(role="small", tp=1), raw_plan(), tmp_path)
    assert len(seen) == 1


def test_failed_attempt_keeps_raw_output_and_is_not_silently_retried(tmp_path, monkeypatch):
    plan = p.prepare_quality(*quality_inputs())
    job = plan["items"][0]
    info = {"identity": {"model_revision": "small-pin"}}
    monkeypatch.setattr(p, "open_engine", lambda *args: (None, info))
    calls = []

    def generate(*args, **kwargs):
        calls.append(args)
        return NS(request_id="r", outputs=[NS(token_ids=[7], text="raw", finish_reason="length", stop_reason=None)])

    monkeypatch.setattr(p, "native_generate", generate)
    monkeypatch.setattr(p, "parsed_quality", lambda *args: (_ for _ in ()).throw(ValueError("parser failed")))
    args = NS(arm="big", revision="small-pin", tp=1)
    p.generate_stage(args, plan, tmp_path)
    p.generate_stage(args, plan, tmp_path)
    record = json.loads((tmp_path / "responses" / "big" / (p.digest(job["uid"]) + ".json")).read_text())
    assert len(calls) == 1 and record["status"] == "error" and record["raw_generation"]["token_ids"] == [7]
    assert record["client_ttft_ms"] is None
    assert record["native_generation_and_receipts_wall_seconds"] >= 0


def test_native_archive_exports_through_real_frozen_quality_scorer(tmp_path):
    plan = p.prepare_quality(*quality_inputs())
    job = plan["items"][0]
    response = q.parse_openai_response({"choices": [{"message": {"content": "blue"}, "finish_reason": "stop"}],
                                       "usage": {"prompt_tokens": 20, "completion_tokens": 1}})
    response.update({k: job["boundary"][k] for k in ("prompt_sha256", "input_ids_sha256", "rendered_prompt_sha256")})
    record = {"plan_sha256": plan["plan_sha256"], "generation": job["generation"], "uid": job["uid"],
              "identity": {"model_revision": "small-pin"}, "status": "ok", "response": response,
              "scope": "synthetic CPU test, not benchmark data"}
    write(tmp_path / "responses" / "big" / (p.digest(job["uid"]) + ".json"), record)
    output = tmp_path / "exports" / "quality.jsonl"
    p.export_quality(NS(arms=["big"], output=output), plan, tmp_path)
    row = json.loads(output.read_text())
    assert row["status"] == "ok" and row["score"] == 1 and row["answer_raw"] == "blue"
    assert row["raw_response"]["packed_pilot_receipt"]["uid"] == job["uid"]


def test_six_document_selection_pairs_real_helper_and_rejects_foreign_model(tmp_path):
    cases = [{"id": str(i), "family": family, "prompt_ids": [1, 2, 3], "target_token_id": 4,
              "prefix_length": 2, "input_ids_sha256": p.digest([1, 2, 3, 4])} for i, family in enumerate(FAMILIES)]
    plan = p.prepare_raw(cases, kind="selection")
    entries = {j["uid"]: {"translation": {"mapper_sha256": "mapper"}} for j in plan["items"]}
    write(tmp_path / "mapping.json", {"plan_sha256": plan["plan_sha256"], "mapper_digest": "mapper", "items": entries})
    for arm, nll in (("big", 2.0), ("mapped", 2.5)):
        for case in cases:
            record = {"status": "ok", "uid": case["id"], "plan_sha256": plan["plan_sha256"],
                      "identity": {"model_revision": "small-pin"}, "mapping_receipt": entries[case["id"]],
                      "selection": boundary_score(case, {4: NS(logprob=-nll)})}
            write(tmp_path / "responses" / arm / (p.digest(case["id"]) + ".json"), record)
    report = p.selection_report_stage(plan, tmp_path)
    assert report["report"]["mapped_minus_small_nats"] == .5
    assert report["report_sha256"] == p.digest({k: v for k, v in report.items() if k != "report_sha256"})
    path = tmp_path / "responses" / "big" / (p.digest("0") + ".json")
    changed = json.loads(path.read_text())
    changed["identity"]["model_revision"] = "foreign"
    write(path, changed)
    with pytest.raises(ValueError, match="deployments differ"):
        p.selection_report_stage(plan, tmp_path)


def test_mapped_export_requires_unchanged_matching_selection_report(tmp_path):
    plan = p.prepare_quality(*quality_inputs())
    write(tmp_path / "mapping.json", {"plan_sha256": plan["plan_sha256"], "mapper_digest": "mapper"})
    report = {"mapper_digest": "wrong", "report": {"documents": [{}] * 6}, "target_identity": {}}
    report["report_sha256"] = p.digest(report)
    path = tmp_path / "selection.json"
    write(path, report)
    with pytest.raises(ValueError, match="selection report"):
        p.export_quality(NS(arms=["mapped"], selection_report=path, output=tmp_path / "quality.jsonl"), plan, tmp_path)
    tampered = copy.deepcopy(report)
    tampered["mapper_digest"] = "mapper"
    write(path, tampered)
    with pytest.raises(ValueError, match="selection report"):
        p.export_quality(NS(arms=["mapped"], selection_report=path, output=tmp_path / "quality.jsonl"), plan, tmp_path)


def test_capture_waits_for_every_atomic_receipt(tmp_path, monkeypatch):
    from kvt_vllm import inkling_transfer as transfer

    (tmp_path / 'sample.rank0.json').write_text('{}')
    waits = []
    def publish_peer(delay):
        waits.append(delay)
        (tmp_path / 'sample.rank1.json').write_text('{}')
    monkeypatch.setattr(transfer.time, 'sleep', publish_peer)
    transfer.wait_capture_receipts(tmp_path, 'sample', 2)
    assert waits == [0.1]
    with pytest.raises(ValueError, match='timed out'):
        transfer.wait_capture_receipts(tmp_path, 'missing', 2, timeout=0)


def test_scheduler_reply_correlates_external_and_internal_ids(tmp_path):
    job = p.prepare_quality(*quality_inputs())["items"][0]
    rank, path, receipt = suffix_receipt(tmp_path, job)
    receipt['request_id'] = '3-b504eced'
    write(path, receipt)
    reply = {'inkling_loaded': 'mapped', 'injected_tokens': job['prefix_length'],
             'native_prompt_tokens': len(job['boundary']['input_ids']) - job['prefix_length'],
             'internal_request_id': receipt['request_id']}
    result = NS(request_id='3', kv_transfer_params=reply)
    identity = p.loaded_request_id(result, 'mapped', job['prefix_length'], len(job['boundary']['input_ids']))
    assert p.verify_loaded(tmp_path, 'mapped', [rank], job, identity, 0) == [receipt]
    for changed in ({'inkling_loaded': 'wrong'}, {'injected_tokens': 0},
                    {'native_prompt_tokens': 0}, {'internal_request_id': None}):
        with pytest.raises(ValueError, match='scheduler load completion'):
            p.loaded_request_id(NS(kv_transfer_params={**reply, **changed}), 'mapped', job['prefix_length'],
                                len(job['boundary']['input_ids']))
    with pytest.raises(ValueError, match='native suffix receipt'):
        p.verify_loaded(tmp_path, 'mapped', [rank], job, '3-another', 0)


def test_native_generation_accepts_frozen_template_reasoning_metadata(monkeypatch):
    import sys

    params = []
    monkeypatch.setitem(sys.modules, 'vllm', NS(SamplingParams=lambda **kw: params.append(kw) or kw))
    monkeypatch.setitem(sys.modules, 'vllm.inputs', NS(TokensPrompt=lambda **kw: kw))
    result = NS(prompt_token_ids=[1, 2], finished=True, outputs=[None])
    llm = NS(generate=lambda *args, **kw: [result])
    generation = {'temperature': 0, 'seed': 42, 'max_tokens': 2048, 'reasoning_effort': 'none',
                  'chat_template_kwargs': {'reasoning_effort': 'none'}}
    assert p.native_generate(llm, [1, 2], generation) is result
    assert params[0]['max_tokens'] == 2048 and params[0]['temperature'] == 0
    assert 'reasoning_effort' not in params[0] and 'chat_template_kwargs' not in params[0]
    assert generation['reasoning_effort'] == 'none'
    with pytest.raises(ValueError, match='reasoning effort'):
        p.native_generate(llm, [1, 2], {**generation, 'reasoning_effort': 'high'})
