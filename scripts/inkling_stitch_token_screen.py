"""Two new terminals on the same excluded prefix, reusing genuine Mini and lower KV."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_layer_stitch import transfer_parameters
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
from scripts.inkling_stitch_learned_screen import engine, merged_cache


def run(args):
    adapter = json.loads((args.adapter / "index.json").read_text())
    baseline = json.loads((args.previous / "screen.json").read_text())
    plan = json.loads((args.previous / "plan.json").read_text())
    pilot.check_plan(plan)
    _require(
        adapter["complete"]
        and adapter["improves_excluded"]
        and baseline["complete"]
        and baseline["plan_sha256"] == plan["plan_sha256"]
        and plan["adapter_sha256"] == adapter["base_sha256"],
        "promoted adapter and completed matched baseline required",
    )
    job = plan["items"][0]
    ids = job["boundary"]["input_ids"]
    prefix = ids[:2048]
    file = args.previous / "predicted-bank.pt"
    record = torch.load(file, map_location="cpu", weights_only=True)
    _require(
        record["adapter_sha256"] == adapter["base_sha256"]
        and record["input_ids_sha256"] == digest(prefix)
        and not record["native_target_features"],
        "baseline predicted bank has wrong original input",
    )
    weights = args.adapter / "weights.pt"
    _require(file_digest(weights) == adapter["weights_sha256"], "correction changed")
    w = torch.load(weights, map_location="cpu", weights_only=True)
    update = (w["coordinates"][prefix].float() @ w["readout"]).reshape(2048, 8, 4608).permute(1, 0, 2)
    record["targets"] = (record["targets"].float() + w["gain"] * update).bfloat16()
    record["adapter_sha256"] = file_digest(args.adapter / "index.json")
    root = args.output
    root.mkdir(exist_ok=False)
    bank = root / "predicted.pt"
    atomic_write(bank, record, tensor=True)
    stage = root / "small"
    llm, info = engine(SimpleNamespace(model=args.model), stage, plan, False)
    report = dict(
        original_plan_sha256=plan["plan_sha256"],
        source_bank_sha256=file_digest(file),
        checkpoint_sha256=record["adapter_sha256"],
        complete=False,
        requests=[],
        previous_screen_sha256=file_digest(args.previous / "screen.json"),
        previous_nll={k: v["gold_nll"] for k, v in baseline["arms"].items()},
    )

    def request(tokens, action, artifact):
        report["requests"].append(
            dict(action=action, artifact=artifact, input_ids_sha256=digest(tokens), status="attempting")
        )
        atomic_write(root / "screen.json", report)
        result = pilot.native_generate(
            llm,
            tokens,
            dict(max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1, logprob_token_ids=[plan["gold_id"]]),
            transfer=transfer_parameters(action, artifact, len(prefix), len(tokens)),
        )
        report["requests"][-1].update(status="ok", request_id=result.request_id)
        return result

    report["workers"] = llm.collective_rpc(
        "inkling_learned_stitch", args=(str(bank), file_digest(bank), digest(prefix))
    )
    request(prefix, "capture", "token-upper")
    wait_capture_receipts(stage, "token-upper", 8)
    upper = verify_ranks(stage, "token-upper", info["identity"], len(prefix), digest(prefix), 8)
    report["upper_traversal"] = llm.collective_rpc("inkling_learned_stitch_off")
    lower = verify_ranks(args.previous / "small", "whole-ridge", info["identity"], len(prefix), digest(prefix), 8)
    artifact = "token-upper-ridge-lower"
    for lo, hi in zip(lower, upper, strict=True):
        hybrid = merged_cache(
            load_rank(args.previous / "small", "whole-ridge", lo), load_rank(stage, "token-upper", hi)
        )
        save_rank(stage, artifact, hybrid, info["identity"], digest(prefix))
    ranks = verify_ranks(stage, artifact, info["identity"], len(prefix), digest(prefix), 8)
    started = time.time_ns()
    result = request(ids, "load", artifact)
    internal = pilot.loaded_request_id(result, artifact, len(prefix), len(ids))
    report["load_receipts"] = pilot.verify_loaded(stage, artifact, ranks, job, internal, started)
    report.update(
        complete=True,
        gold_id=plan["gold_id"],
        gold_nll=-float(result.outputs[0].logprobs[0][plan["gold_id"]].logprob),
        native_lower_context=False,
        new_donor_requests=0,
        new_small_requests=2,
    )
    atomic_write(root / "screen.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "previous", "adapter", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(parser.parse_args())
