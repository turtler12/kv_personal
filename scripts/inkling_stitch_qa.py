"""Actual four-case QA with identical original positions and ridge lower36.

The learned arm executes only native upper12 for a predicted2048-token bank,
then continues the unchanged original prompt and normal full-depth decoding.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_layer_stitch import byte_equal, transfer_parameters
from kvt_vllm.inkling_logit_distillation import MINI_REVISION, RIDGE_SHA, SMALL_REVISION
from kvt_vllm.inkling_stitch_adapter import StitchAdapter
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import (
    atomic_write,
    digest,
    file_digest,
    load_rank,
    save_rank,
    verify_ranks,
    wait_capture_receipts,
)
from kvt_vllm.inkling_worker import _require
from scripts.inkling_stitch_learned_screen import merged_cache

ORIGINAL_PLAN = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"
UIDS = [
    "locomo@off:conv-30-29",
    "longbench2_chat@off:66ebee0a5a08c7b9b35e1d05",
    "quality_chat@off:32665_BFH6JK2Z_3",
    "ruler@off:niah_multikey_1-8192-00001",
]
ARMS = ["whole-ridge", "learned-upper-ridge-lower"]


def make_plan(original):
    pilot.check_plan(original)
    _require(original["plan_sha256"] == ORIGINAL_PLAN, "original development panel differs")
    originals = {j["uid"]: j for j in original["items"]}
    jobs = []
    for uid in UIDS:
        old = originals[uid]
        b = old["boundary"]
        ids = b["input_ids"]
        prefix = min(2048, b["native_head_tokens"] + b["mapped_context_tokens"])
        _require(0 < prefix < len(ids), "no original native suffix remains")
        boundary = dict(b, native_head_tokens=0, mapped_context_tokens=prefix, native_suffix_tokens=len(ids) - prefix)
        jobs.append(
            pilot._job(
                uid,
                boundary,
                copy.deepcopy(old["generation"]),
                item_id=old["item_id"],
                messages=copy.deepcopy(old["messages"]),
                original_boundary=copy.deepcopy(b),
            )
        )
    return pilot.freeze_plan(
        dict(
            kind="layer36-qa",
            items=jobs,
            source_plan_sha256=ORIGINAL_PLAN,
            declaration=dict(
                arms=ARMS,
                cut=36,
                upper_native_visits=12,
                original_positions_preserved=True,
                prefix_includes_native_heading=True,
                prefix_rule="min(2048, original head+mapped context)",
                unchanged_original_prompt_ids=True,
                identical_lower36=True,
                selection="same four semantic4 task IDs; no answer selection",
                maximum_mini_prefix_requests=4,
                maximum_small_upper_prefix_requests=4,
                maximum_small_qa_requests=8,
                native_control_requests=0,
                teacher_features_at_inference=False,
                no_sealed_access=True,
                timing_scope="offline staged QA cost only; not end-to-end serving speed",
            ),
        )
    )


def gate(learned):
    index = json.loads((learned / "adapter/index.json").read_text())
    screen = json.loads((learned / "screen/screen.json").read_text())
    plan = json.loads((learned / "screen/plan.json").read_text())
    pilot.check_plan(plan)
    adapter_sha = file_digest(learned / "adapter/index.json")
    _require(
        index["complete"] and file_digest(learned / "adapter" / index["weights"]["path"]) == index["weights"]["sha256"],
        "adapter incomplete/changed",
    )
    _require(
        screen["complete"]
        and screen["lower36_genuine_ridge"]
        and screen["all_continuations_full_depth"]
        and screen["plan_sha256"] == plan["plan_sha256"]
        and plan["adapter_sha256"] == adapter_sha,
        "functional base screen incomplete/foreign",
    )
    _require(
        set(screen["arms"]) == set(plan["declaration"]["arms"])
        and all(a["status"] == "ok" and len(a["load_receipts"]) == 8 for a in screen["arms"].values()),
        "missing actual functional continuations",
    )
    proof = screen["upper_traversal"]
    workers = screen["predicted_workers"]
    _require(
        sorted(p["rank"] for p in proof) == list(range(8)) and sorted(p["rank"] for p in workers) == list(range(8)),
        "incomplete upper workers",
    )
    _require(
        all(
            p["tokens"] == 2048
            and p["lower_prefill_layers_skipped"] == 36
            and p["native_upper_layers"] == 12
            and p["native_target_features"] is False
            for p in proof
        ),
        "base upper traversal differs",
    )
    _require(all(p["adapter_sha256"] == adapter_sha for p in workers), "base screen used another adapter")
    return dict(
        adapter_sha256=adapter_sha,
        weights_sha256=index["weights"]["sha256"],
        base_screen_sha256=file_digest(learned / "screen/screen.json"),
        base_screen_plan_sha256=plan["plan_sha256"],
        selected=index["selected"],
        excluded_metrics=index["excluded"],
        scope="completed real same-source base screen prerequisite; QA not selected by its answers",
    )


def engine(args, plan, mini):
    from importlib.metadata import version

    from vllm import LLM

    from kvt_vllm.inkling_worker import VERSION

    _require(version("vllm") == VERSION, "native vLLM pin differs")
    stage = args.directory / ("mini" if mini else "small")
    capacity = (
        dict(
            items=[
                dict(
                    boundary=dict(input_ids=j["boundary"]["input_ids"][: j["prefix_length"]]),
                    generation=dict(max_tokens=1),
                )
                for j in plan["items"]
            ]
        )
        if mini
        else plan
    )
    maximum = max(len(j["boundary"]["input_ids"]) + j["generation"]["max_tokens"] for j in capacity["items"])
    cfg = SimpleNamespace(
        model=str(args.model),
        revision=MINI_REVISION if mini else SMALL_REVISION,
        tp=1 if mini else 8,
        batch_tokens=128,
        gpu_memory_utilization=0.85 if mini else 0.9,
        max_model_len=maximum,
        engine_config=None,
    )
    stage.mkdir(parents=True, exist_ok=False)
    settings = pilot.engine_kwargs(cfg, stage, capacity)
    settings["language_model_only"] = True
    settings["worker_extension_cls"] = (
        "kvt_vllm.inkling_hidden_anchor.HiddenAnchorWorker"
        if mini
        else "kvt_vllm.inkling_stitch_adapter.LearnedStitchWorker"
    )
    llm = LLM(**settings)
    geometry = llm.collective_rpc("inkling_geometry", args=(cfg.revision,))
    _require(sorted(r["rank"] for r in geometry) == list(range(cfg.tp)), "missing native TP workers")
    for r in geometry:
        _require(
            r["identity"] == geometry[0]["identity"] and r["signature"] == geometry[0]["signature"],
            "native worker geometry disagreement",
        )
    info = dict(
        identity=geometry[0]["identity"],
        signature=[{**s, "streams": [tuple(v) for v in s["streams"]]} for s in geometry[0]["signature"]],
        settings=settings,
        placement=llm.collective_rpc("inkling_placement"),
    )
    atomic_write(stage / "engine.json", info)
    return llm, info, stage


def capture(args, plan):
    llm, info, stage = engine(args, plan, True)
    report = dict(plan_sha256=plan["plan_sha256"], records={}, complete=False)
    for job in plan["items"]:
        uid = job["uid"]
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        artifact = job["source_artifact"]
        with (stage / (digest(uid) + ".intent.json")).open("x") as f:
            json.dump(dict(uid=uid, source_ids=prefix, source_sha256=digest(prefix)), f)
        start = time.perf_counter()
        llm.collective_rpc(
            "inkling_begin_anchors",
            args=(uid, digest(prefix), len(prefix), 16, MINI_REVISION, list(range(len(prefix))), [46]),
        )
        result = pilot.native_generate(
            llm, prefix, {}, capture=True, transfer=transfer_parameters("capture", artifact, len(prefix), len(prefix))
        )
        _require(
            list(result.prompt_token_ids) == prefix and result.finished and len(result.outputs[0].token_ids) == 1,
            "actual Mini prefix differs",
        )
        wait_capture_receipts(stage, artifact, 1)
        ranks = verify_ranks(stage, artifact, info["identity"], len(prefix), digest(prefix), 1)
        hidden = llm.collective_rpc("inkling_end_anchors", args=(str(stage),))
        llm.collective_rpc("inkling_embeddings", args=(prefix, 1, str(stage), artifact))
        _require(len(hidden) == 1 and hidden[0]["uid"] == uid, "hidden source UID differs")
        emb = stage / (artifact + ".embeddings.pt")
        report["records"][uid] = dict(
            uid=uid,
            artifact=artifact,
            actual_input_ids=prefix,
            input_ids_sha256=digest(prefix),
            rank_receipts=ranks,
            hidden=hidden[0],
            embeddings=dict(path=emb.name, sha256=file_digest(emb)),
            source_request_id=result.request_id,
            source_wall_ms=1000 * (time.perf_counter() - start),
        )
        atomic_write(stage / "capture.json", report)
    report["complete"] = True
    atomic_write(stage / "capture.json", report)


def checked_source(root, job, info, record):
    prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
    _require(
        record["uid"] == job["uid"]
        and record["actual_input_ids"] == prefix
        and record["input_ids_sha256"] == digest(prefix),
        "wrong transported source IDs",
    )
    ranks = verify_ranks(root, record["artifact"], info["identity"], len(prefix), digest(prefix), 1)
    _require(ranks == record["rank_receipts"], "transported cache receipts changed")
    for ref in (record["hidden"], record["embeddings"]):
        path = root / ref["path"]
        _require(
            path.resolve().is_relative_to(root.resolve()) and file_digest(path) == ref["sha256"],
            "transported hidden/embedding bytes changed",
        )
    hidden = torch.load(root / record["hidden"]["path"], weights_only=True, map_location="cpu")
    _require(
        hidden["uid"] == job["uid"]
        and hidden["input_ids_sha256"] == digest(prefix)
        and hidden["length"] == len(prefix),
        "hidden original source differs",
    )
    emb = torch.load(root / record["embeddings"]["path"], weights_only=True, map_location="cpu")
    emb["identity"] = info["identity"]
    return prefix, mapping.read_envelopes(root, record["artifact"], info["identity"], prefix), hidden, emb


def lower_equal(lower, merged):
    checked = 0
    for a, b in zip(lower["states"][:36], merged["states"][:36], strict=True):
        _require(
            a["kv_start"] == b["kv_start"] and a["conv_start"] == b["conv_start"], "lower original offsets changed"
        )
        for key in STATES:
            _require(byte_equal(a["groups"][key], b["groups"][key]), "paired lower36 state differs")
            checked += 1
    return checked


def generate(args, plan):
    root = args.directory
    source = json.loads((root / "mini/capture.json").read_text())
    _require(
        source["complete"] and source["plan_sha256"] == plan["plan_sha256"] and set(source["records"]) == set(UIDS),
        "incomplete actual Mini captures",
    )
    source_info = json.loads((root / "mini/engine.json").read_text())
    _require(file_digest(args.checkpoint / "index.json") == RIDGE_SHA, "base ridge changed")
    adapter = StitchAdapter(args.learned / "adapter")
    _require(adapter.sha256 == json.loads((root / "gate.json").read_text())["adapter_sha256"], "QA adapter changed")
    llm, info, stage = engine(args, plan, False)
    provenance = json.loads((args.checkpoint / "index.json").read_text())["run"]["provenance"]
    for job in plan["items"]:
        uid = job["uid"]
        key = digest(uid)
        record = source["records"][uid]
        prefix, envelopes, hidden, emb = checked_source(root / "mini", job, source_info, record)
        mapping_started = time.perf_counter()
        translated, receipt = mapping.translate(
            args.checkpoint,
            envelopes,
            provenance=provenance,
            source_input_ids=prefix,
            target_input_ids=prefix,
            embedding_bundle=emb,
            target_identity=info["identity"],
            target_signature=info["signature"],
            head_input_ids=[],
            heads=None,
            device="cuda:0",
            batch_rows=128,
        )
        artifacts = {arm: arm + "-" + key for arm in ARMS}
        whole = mapping.save_translated(stage, artifacts[ARMS[0]], translated)
        prediction = adapter.predict(hidden, len(prefix))
        predicted = root / ("bank-" + key + ".pt")
        atomic_write(predicted, prediction, tensor=True)
        map_ms = 1000 * (time.perf_counter() - mapping_started)
        upper_artifact = "upper-" + key
        with (stage / (key + ".upper.intent.json")).open("x") as f:
            json.dump(dict(uid=uid, prefix_sha256=digest(prefix), adapter_sha256=adapter.sha256), f)
        workers = llm.collective_rpc(
            "inkling_learned_stitch", args=(str(predicted), file_digest(predicted), digest(prefix))
        )
        start = time.perf_counter()
        upper_result = pilot.native_generate(
            llm,
            prefix,
            {},
            capture=True,
            transfer=transfer_parameters("capture", upper_artifact, len(prefix), len(prefix)),
        )
        upper_ms = 1000 * (time.perf_counter() - start)
        traversal = llm.collective_rpc("inkling_learned_stitch_off")
        _require(
            sorted(p["rank"] for p in workers) == sorted(p["rank"] for p in traversal) == list(range(8)),
            "missing actual upper rank",
        )
        _require(all(p["adapter_sha256"] == adapter.sha256 for p in workers), "wrong bank on worker")
        _require(
            all(
                p["tokens"] == len(prefix)
                and p["lower_prefill_layers_skipped"] == 36
                and p["native_upper_layers"] == 12
                and p["native_target_features"] is False
                for p in traversal
            ),
            "upper original-position traversal incomplete",
        )
        _require(
            list(upper_result.prompt_token_ids) == prefix
            and upper_result.finished
            and len(upper_result.outputs[0].token_ids) == 1,
            "upper traversed changed original IDs",
        )
        wait_capture_receipts(stage, upper_artifact, 8)
        upper = verify_ranks(stage, upper_artifact, info["identity"], len(prefix), digest(prefix), 8)
        bits = []
        for rank in range(8):
            lower = load_rank(stage, artifacts[ARMS[0]], whole["rank_receipts"][rank])
            target = merged_cache(lower, load_rank(stage, upper_artifact, upper[rank]))
            bits.append(lower_equal(lower, target))
            save_rank(stage, artifacts[ARMS[1]], target, info["identity"], digest(prefix))
        map_report = dict(
            uid=uid,
            source=record,
            ridge_index_sha256=RIDGE_SHA,
            adapter_sha256=adapter.sha256,
            translation=receipt,
            whole_ridge=whole,
            upper_rank_receipts=upper,
            upper_traversal=traversal,
            upper_build_request_id=upper_result.request_id,
            upper_build_discarded_token_ids=list(upper_result.outputs[0].token_ids),
            predicted_workers=workers,
            predicted_bank_sha256=file_digest(predicted),
            lower36_identical_state_tensors_per_rank=bits,
            mapped_prefix_ids=prefix,
            mapped_prefix_sha256=digest(prefix),
            original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
            original_positions_preserved=True,
            teacher_features_at_inference=False,
            source_wall_ms=record["source_wall_ms"],
            map_and_prediction_ms=map_ms,
            native_upper_prefix_ms=upper_ms,
            target_native_upper_prefix_tokens=len(prefix),
            target_native_upper_prefix_visits=12,
            target_native_suffix_tokens=len(job["boundary"]["input_ids"]) - len(prefix),
        )
        for arm in ARMS:
            artifact = artifacts[arm]
            ids = job["boundary"]["input_ids"]
            output = root / "responses" / arm
            output.mkdir(parents=True, exist_ok=True)
            ranks = verify_ranks(stage, artifact, info["identity"], len(prefix), digest(prefix), 8)
            with (output / (key + ".intent.json")).open("x") as f:
                json.dump(
                    dict(
                        uid=uid, arm=arm, input_ids_sha256=digest(ids), generation=job["generation"], artifact=artifact
                    ),
                    f,
                )
            started = time.time_ns()
            began = time.perf_counter()
            out = pilot.native_generate(
                llm, ids, job["generation"], transfer=transfer_parameters("load", artifact, len(prefix), len(ids))
            )
            elapsed = 1000 * (time.perf_counter() - began)
            _require(list(out.prompt_token_ids) == ids and out.finished, "QA changed original IDs or did not finish")
            internal = pilot.loaded_request_id(out, artifact, len(prefix), len(ids))
            loads = pilot.verify_loaded(stage, artifact, ranks, job, internal, started)
            response = pilot.parsed_quality(llm, job, out.outputs[0], SMALL_REVISION)
            atomic_write(
                output / (key + ".json"),
                dict(
                    uid=uid,
                    arm=arm,
                    status="ok",
                    response=response,
                    source_plan_sha256=ORIGINAL_PLAN,
                    plan_sha256=plan["plan_sha256"],
                    qa_plan_sha256=plan["plan_sha256"],
                    original_input_ids_sha256=digest(ids),
                    actual_input_ids=ids,
                    generation=job["generation"],
                    request_id=out.request_id,
                    load_receipts=loads,
                    rank_receipts=ranks,
                    identity=info["identity"],
                    mapping_receipt=map_report,
                    actual_prefix_tokens=len(prefix),
                    actual_native_suffix_tokens=len(ids) - len(prefix),
                    receiver_generation_wall_ms=elapsed,
                    native_upper_prefix_recomputed=(arm == ARMS[1]),
                    actual_upper_prefix_tokens=len(prefix) if arm == ARMS[1] else 0,
                    actual_upper_prefix_visits=12 if arm == ARMS[1] else 0,
                    staged_shared_construction_cost_not_serving_ttft=True,
                    teacher_features_at_inference=False,
                    all_continuations_full_depth=True,
                    client_ttft_ms=None,
                ),
            )
        atomic_write(root / ("mapping-" + key + ".json"), map_report)
    atomic_write(
        root / "complete.json",
        dict(
            complete=True,
            plan_sha256=plan["plan_sha256"],
            n=4,
            arms=ARMS,
            answers=8,
            mini_prefix_requests=4,
            small_upper_prefix_requests=4,
            original_prompts_unchanged=True,
            adapter_sha256=adapter.sha256,
            original_plan_sha256=ORIGINAL_PLAN,
            confirmation_release_authority=False,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "mini", "small"])
    for name in ("directory", "original", "learned", "checkpoint", "model"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        pilot.bind_root(a.directory, make_plan(json.loads(a.original.read_text())))
        atomic_write(a.directory / "gate.json", gate(a.learned))
    else:
        plan = json.loads((a.directory / "plan.json").read_text())
        pilot.check_plan(plan)
        _require(
            json.loads((a.directory / "gate.json").read_text()) == gate(a.learned),
            "actual learned screen/weights changed",
        )
        (capture if a.mode == "mini" else generate)(a, plan)


if __name__ == "__main__":
    main()
