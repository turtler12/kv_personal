"""One excluded original2K prefix: native, ridge, learned-upper/ridge-lower, oracle-upper/ridge-lower."""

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
from kvt_vllm.inkling_layer_stitch import transfer_parameters
from kvt_vllm.inkling_logit_distillation import MINI_REVISION, RIDGE_SHA, SMALL_REVISION
from kvt_vllm.inkling_stitch_adapter import StitchAdapter
from kvt_vllm.inkling_transfer import (
    atomic_write,
    digest,
    file_digest,
    load_rank,
    save_rank,
    verify_ranks,
    wait_capture_receipts,
)
from kvt_vllm.inkling_worker import VERSION, _require


def merged_cache(lower, upper, cut=36):
    for key in ("format", "runtime", "rank", "world", "prefix_length", "signature"):
        _require(lower[key] == upper[key], "hybrid original positions/layout differ")
    _require(cut == 36 and len(lower["states"]) == len(upper["states"]) == 48, "unexpected whole-depth cache")
    result = copy.deepcopy(upper)
    result["states"][:cut] = copy.deepcopy(lower["states"][:cut])
    result["translation"] = dict(
        lower_source="genuine whole-ridge Mini translation",
        lower_visits=cut,
        lower_translation=lower.get("translation"),
        upper_visits=12,
    )
    return result


def make_plan(documents, adapter):
    index = json.loads((adapter / "index.json").read_text())
    _require(
        file_digest(documents) == index["declaration"]["documents_sha256"],
        "screen corpus differs from frozen teacher corpus",
    )
    uid = "inkling-day1-web-04"
    _require(uid in index["declaration"]["excluded"], "screen document leaked into fit or tune")
    rows = [json.loads(x) for x in documents.read_text().splitlines()]
    row = next(r for r in rows if r["id"] == uid)
    ids = row["input_ids"]
    _require(len(ids) == 32768 and row["split"] in ("select", "selection"), "not original heldout corpus")
    _require(digest(ids) == index["declaration"]["document_hashes"][uid], "original heldout document changed")
    tokens = ids[:2064]
    boundary = dict(
        input_ids=tokens,
        input_ids_sha256=digest(tokens),
        native_head_tokens=0,
        mapped_context_tokens=2048,
        native_suffix_tokens=16,
        prompt_tokens=2064,
        prompt_sha256=digest(tokens),
    )
    return pilot.freeze_plan(
        dict(
            kind="stitch-screen",
            items=[pilot._job(uid, boundary, dict(max_tokens=1, temperature=1.0), item_id=uid, messages=[])],
            gold_id=ids[2064],
            document_input_ids_sha256=digest(ids),
            documents_sha256=file_digest(documents),
            adapter_sha256=file_digest(adapter / "index.json"),
            declaration=dict(
                prefix=2048,
                tail=16,
                cut=36,
                maximum_mini_requests=1,
                maximum_small_requests=6,
                arms=["native", "whole-ridge", "learned-upper-ridge-lower", "native-upper-ridge-lower"],
                native_upper_control="explicit target-native leakage diagnostic; not learned quality",
                no_public_or_benchmark_requests=True,
            ),
        )
    )


def engine(args, root, plan, mini):
    import importlib.metadata

    from vllm import LLM

    _require(importlib.metadata.version("vllm") == VERSION, "pinned vLLM required")
    cfg = SimpleNamespace(
        model=str(args.model),
        revision=MINI_REVISION if mini else SMALL_REVISION,
        tp=1 if mini else 8,
        batch_tokens=128,
        gpu_memory_utilization=0.85,
        max_model_len=2065,
        engine_config=None,
    )
    settings = pilot.engine_kwargs(cfg, root, plan)
    settings["worker_extension_cls"] = (
        "kvt_vllm.inkling_hidden_anchor.HiddenAnchorWorker"
        if mini
        else "kvt_vllm.inkling_stitch_adapter.LearnedStitchWorker"
    )
    settings["language_model_only"] = True
    resume = getattr(args, "resume_native_prefix", False)
    prior = json.loads((root / "engine.json").read_text()) if resume else None
    root.mkdir(parents=True, exist_ok=resume)
    llm = LLM(**settings)
    geometry = llm.collective_rpc("inkling_geometry", args=(cfg.revision,))
    _require(sorted(x["rank"] for x in geometry) == list(range(cfg.tp)), "worker geometry incomplete")
    info = dict(
        identity=geometry[0]["identity"],
        signature=[{**spec, "streams": [tuple(x) for x in spec["streams"]]} for spec in geometry[0]["signature"]],
        settings=settings,
        placement=llm.collective_rpc("inkling_placement"),
    )
    if prior:
        _require(
            prior["identity"] == info["identity"] and digest(prior["signature"]) == digest(info["signature"]),
            "recovered native engine differs from saved ranks",
        )
        atomic_write(root / "recovery-engine.json", info)
    else:
        atomic_write(root / "engine.json", info)
    return llm, info


def run(args):
    root = args.directory
    plan = json.loads((root / "plan.json").read_text())
    pilot.check_plan(plan)
    _require(plan["adapter_sha256"] == file_digest(args.adapter / "index.json"), "screen adapter changed")
    job = plan["items"][0]
    ids = job["boundary"]["input_ids"]
    prefix = ids[:2048]
    mini = args.mode == "mini"
    stage = root / ("mini" if mini else "small")
    llm, info = engine(args, stage, plan, mini)
    if mini:
        artifact = job["source_artifact"]
        atomic_write(stage / "intent.json", dict(requests=1, input_ids_sha256=digest(prefix)))
        llm.collective_rpc(
            "inkling_begin_anchors", args=(job["uid"], digest(prefix), 2048, 16, MINI_REVISION, list(range(2048)), [46])
        )
        pilot.native_generate(
            llm, prefix, {}, capture=True, transfer=dict(inkling_action="capture", inkling_artifact=artifact)
        )
        wait_capture_receipts(stage, artifact, 1)
        ranks = verify_ranks(stage, artifact, info["identity"], 2048, digest(prefix), 1)
        hidden = llm.collective_rpc("inkling_end_anchors", args=(str(stage),))
        llm.collective_rpc("inkling_embeddings", args=(prefix, 1, str(stage), artifact))
        _require(len(hidden) == 1 and hidden[0]["uid"] == job["uid"], "wrong dense source")
        atomic_write(stage / "capture.json", dict(ranks=ranks, hidden=hidden[0], terminal_count=1))
        return
    _require(file_digest(args.checkpoint / "index.json") == RIDGE_SHA, "baseline ridge changed")
    report = dict(plan_sha256=plan["plan_sha256"], complete=False, requests=[], arms={})

    def request(label, tokens, action, artifact):
        _require(len(report["requests"]) < 6, "screen request bound exceeded")
        row = dict(
            label=label,
            status="attempting",
            input_ids_sha256=digest(tokens),
            prompt_tokens=len(tokens),
            artifact=artifact,
        )
        report["requests"].append(row)
        atomic_write(root / "screen.json", report)
        transfer = transfer_parameters(action, artifact, len(prefix), len(tokens))
        start = time.time_ns()
        out = pilot.native_generate(
            llm,
            tokens,
            dict(max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1, logprob_token_ids=[plan["gold_id"]]),
            transfer=transfer,
        )
        row.update(
            status="ok",
            terminal_count=len(out.outputs[0].token_ids),
            request_id=out.request_id,
            gold_nll=-float(out.outputs[0].logprobs[0][plan["gold_id"]].logprob),
        )
        if action == "capture":
            wait_capture_receipts(stage, artifact, 8)
            row["ranks"] = verify_ranks(stage, artifact, info["identity"], 2048, digest(prefix), 8)
        else:
            ranks = verify_ranks(stage, artifact, info["identity"], 2048, digest(prefix), 8)
            internal = pilot.loaded_request_id(out, artifact, 2048, len(tokens))
            row["load_receipts"] = pilot.verify_loaded(stage, artifact, ranks, job, internal, start)
            report["arms"][label] = row
        atomic_write(root / "screen.json", report)
        return row

    if getattr(args, "resume_native_prefix", False):
        old = json.loads((root / "screen.json").read_text())
        _require(
            old["plan_sha256"] == plan["plan_sha256"]
            and not old["complete"]
            and len(old["requests"]) == 1
            and not old["arms"],
            "resume requires exactly one completed native-prefix request",
        )
        native = old["requests"][0]
        saved_ranks = verify_ranks(stage, "native", info["identity"], len(prefix), digest(prefix), 8)
        _require(
            native["label"] == "native-prefix"
            and native["status"] == "ok"
            and native["input_ids_sha256"] == digest(prefix)
            and native["ranks"] == saved_ranks,
            "saved native prefix receipts changed",
        )
        report.update(old, reused_native_prefix=True)
    else:
        native = request("native-prefix", prefix, "capture", "native")
    source_info = json.loads((root / "mini/engine.json").read_text())
    sources = mapping.read_envelopes(root / "mini", job["source_artifact"], source_info["identity"], prefix)
    emb = torch.load(root / "mini" / (job["source_artifact"] + ".embeddings.pt"), map_location="cpu", weights_only=True)
    emb["identity"] = source_info["identity"]
    provenance = json.loads((args.checkpoint / "index.json").read_text())["run"]["provenance"]
    envelopes, translation = mapping.translate(
        args.checkpoint,
        sources,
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
    saved = mapping.save_translated(stage, "whole-ridge", envelopes)
    capture = json.loads((root / "mini/capture.json").read_text())["hidden"]
    path = root / "mini" / capture["path"]
    _require(file_digest(path) == capture["sha256"], "inference Mini hidden changed")
    record = torch.load(path, weights_only=True, map_location="cpu")
    adapter = StitchAdapter(args.adapter)
    prediction = adapter.predict(record, 2048)
    prediction_path = root / "predicted-bank.pt"
    atomic_write(prediction_path, prediction, tensor=True)
    report["predicted_workers"] = llm.collective_rpc(
        "inkling_learned_stitch", args=(str(prediction_path), file_digest(prediction_path), digest(prefix))
    )
    learned = request("learned-upper-prefix", prefix, "capture", "learned-upper")
    report["upper_traversal"] = llm.collective_rpc("inkling_learned_stitch_off")
    for rank in range(8):
        lower = load_rank(stage, "whole-ridge", saved["rank_receipts"][rank])
        for artifact, upper in [
            ("learned-upper-ridge-lower", load_rank(stage, "learned-upper", learned["ranks"][rank])),
            ("native-upper-ridge-lower", load_rank(stage, "native", native["ranks"][rank])),
        ]:
            snap = merged_cache(lower, upper)
            snap["translation"]["target_native_upper_leakage"] = artifact.startswith("native")
            save_rank(stage, artifact, snap, info["identity"], digest(prefix))
    for arm in plan["declaration"]["arms"]:
        request(arm, ids, "load", arm)
    report.update(
        complete=True,
        lower36_genuine_ridge=True,
        all_continuations_full_depth=True,
        scope="one excluded natural prefix NLL; not benchmark quality or serving speed",
    )
    atomic_write(root / "screen.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "mini", "small"])
    for key in ("directory", "documents", "adapter", "checkpoint", "model"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--resume-native-prefix", action="store_true")
    args = p.parse_args()
    if args.mode == "prepare":
        pilot.bind_root(args.directory, make_plan(args.documents, args.adapter))
    else:
        run(args)


if __name__ == "__main__":
    main()
