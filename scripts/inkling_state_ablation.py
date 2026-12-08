"""Swap verified native state groups into a fitted cache on one held-out selection case."""
import argparse
import itertools
import json
import time
from pathlib import Path

from kvt_vllm.inkling_pilot import (loaded_request_id, native_generate, open_engine,
                                    verify_loaded)
from kvt_vllm.inkling_transfer import (atomic_write, digest, load_rank, save_rank, verify_ranks,
                                       wait_capture_receipts)
from scripts.inkling_selection import boundary_score


def state_family(group, layer):
    if group.startswith("conv_"):
        return "conv"
    if group in ("cached_k", "cached_v"):
        return "global_kv" if layer["window"] is None else "local_kv"
    raise ValueError(f"Unknown cache group {group}")


def run(args):
    plan = json.loads(args.plan.read_text())
    if plan["kind"] != "selection" or len(plan["items"]) != 1:
        raise ValueError("Expected a single held-out selection case")
    job = plan["items"][0]
    root = args.directory / "small"
    mapping = json.loads((args.directory / "mapping.json").read_text())
    assert mapping["plan_sha256"] == plan["plan_sha256"]
    llm, info = open_engine(args, root, plan)
    ids, n = job["boundary"]["input_ids"], job["prefix_length"]
    prefix_hash = digest(ids[:n])
    assert len(ids) == n + 1
    mapped_id = mapping["items"][job["uid"]]["artifact"]
    native_id = "ablation-native-" + prefix_hash
    mapped = verify_ranks(root, mapped_id, info["identity"], n, prefix_hash, args.tp)
    native_generate(llm, ids[:n], {}, capture=True,
                    transfer={"inkling_action": "capture", "inkling_artifact": native_id})
    wait_capture_receipts(root, native_id, args.tp)
    native = verify_ranks(root, native_id, info["identity"], n, prefix_hash, args.tp)
    families = ("global_kv", "local_kv", "conv")
    results = []
    for count in range(4):
        for chosen in itertools.combinations(families, count):
            if count == 0:
                artifact, receipts = mapped_id, mapped
            elif count == len(families):
                artifact, receipts = native_id, native
            else:
                artifact = "ablation-" + digest([prefix_hash, chosen])
                for rank in range(args.tp):
                    snap = load_rank(root, mapped_id, mapped[rank])
                    gold = load_rank(root, native_id, native[rank])
                    assert digest(snap["signature"]) == digest(gold["signature"])
                    for layer, state, truth in zip(snap["signature"], snap["states"], gold["states"], strict=True):
                        assert (state["kv_start"], state["conv_start"]) == (truth["kv_start"], truth["conv_start"])
                        for group in state["groups"]:
                            if state_family(group, layer) in chosen:
                                assert state["groups"][group].shape == truth["groups"][group].shape
                                state["groups"][group] = truth["groups"][group]
                    save_rank(root, artifact, snap, info["identity"], prefix_hash)
                receipts = verify_ranks(root, artifact, info["identity"], n, prefix_hash, args.tp)
            start = time.time_ns()
            out = native_generate(llm, ids, job["generation"], transfer={
                "inkling_action": "load", "inkling_artifact": artifact, "inkling_prefix_length": n})
            internal = loaded_request_id(out, artifact, n, len(ids))
            loaded = verify_loaded(root, artifact, receipts, job, internal, start)
            output = out.outputs[0]
            assert len(output.token_ids) == 1 and len(output.logprobs) == 1
            score = boundary_score(job["selection_case"], output.logprobs[0])
            results.append(dict(native_groups=chosen, sampled_token=output.token_ids[0],
                                score=score, verified_receiver_ranks=len(loaded), artifact=artifact,
                                raw_logprobs={str(k): float(v.logprob) for k, v in output.logprobs[0].items()}))
            atomic_write(args.directory / "ablation.json", dict(plan_sha256=plan["plan_sha256"],
                         mapper_digest=mapping["mapper_digest"], results=results, complete=len(results) == 8))
            print(chosen, score["nll"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--batch-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.96)
    parser.add_argument("--engine-config", type=Path)
    run(parser.parse_args())
