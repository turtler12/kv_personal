"""Freeze the remaining 28 long development cases under the original donor policy.

The four already-declared long cases are reused, never requested again. The
separate 64-case service routes by original context length before any donor:
32 short native references and 32 genuine selective transfers. The independent
all-transfer policy uses actual short-interior answers for those same shorts.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections import Counter
from pathlib import Path

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_selective_donor import POLICY, selective_job, validate_job
from kvt_vllm.inkling_selective_donor import prepare as initial_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks
from kvt_vllm.inkling_worker import _require

INITIAL_SHA = "2148796063b0056f58d130dc80ac5572d18bb95d04155f5780694bff9a949e50"
CHECKPOINT_SHA = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"


def prepare(native, previous, tokenizer):
    pilot.check_plan(native)
    pilot.check_plan(previous)
    _require(previous == initial_plan(native, tokenizer), "initial four or frozen policy differ")
    old = {j["uid"]: j for j in previous["items"]}
    long = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    short = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] < 1024]
    _require(
        len(native["items"]) == 64 and len(short) == len(long) == 32 and len(old) == 4,
        "require exact frozen32 short/32long split",
    )
    remaining = [selective_job(j, tokenizer) for j in long if j["uid"] not in old]
    counts = Counter(j["boundary"]["eval_id"] for j in remaining)
    _require(
        len(remaining) == 28 and len(counts) == 4 and set(counts.values()) == {7},
        "require four tasks times seven remaining cases",
    )
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=copy.deepcopy(native["quality"]),
            items=remaining,
            source_plan_sha256=native["plan_sha256"],
            selective_policy=copy.deepcopy(POLICY),
            previous_long4_plan_sha256=previous["plan_sha256"],
            excluded_previously_declared_uids=list(old),
            scope="28 additional long development cases; disjoint from prior long4; no sealed data",
        )
    )
    shared = dict(
        source_plan_sha256=native["plan_sha256"],
        threshold_original_context_tokens=1024,
        route_inputs=["original_boundary.mapped_context_tokens"],
        routing_before_donor=True,
        donor_policy=copy.deepcopy(POLICY),
        base_ridge_index_sha256=CHECKPOINT_SHA,
        long_partitions=[previous["plan_sha256"], plan["plan_sha256"]],
        no_answer_or_score_based_selection=True,
    )
    policies = {}
    for name, short_arm in [
        ("bounded_selective_service64", "native_small_reference"),
        ("short_interior_selective_transfer64", "short_interior_transfer"),
    ]:
        body = dict(
            name=name,
            **shared,
            fallback_full_prompt_allowed=short_arm == "native_small_reference",
            by_uid={
                j["uid"]: dict(
                    route=short_arm if j["boundary"]["mapped_context_tokens"] < 1024 else "selective_transfer",
                    original_input_ids_sha256=j["boundary"]["input_ids_sha256"],
                    original_context_tokens=j["boundary"]["mapped_context_tokens"],
                    new_donor_requests=0 if j["uid"] in old or j["boundary"]["mapped_context_tokens"] < 1024 else 1,
                )
                for j in native["items"]
            },
        )
        policies[name] = dict(body, policy_sha256=digest(body))
    return plan, policies


def stage_heads(plan, opening, destination, checkpoint):
    pilot.check_plan(plan)
    _require(file_digest(checkpoint / "index.json") == CHECKPOINT_SHA, "wrong fitted ridge checkpoint")
    info = json.loads((opening / "engine.json").read_text())
    _require(
        info["identity"]["world"] == 8
        and info["identity"]["model_revision"] == "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        "wrong physical native Small opening",
    )
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(opening / "engine.json", destination / "engine.json")
    proofs = {}
    for job in plan["items"]:
        validate_job(job)
        head = job["boundary"]["native_head_tokens"]
        ids = job["boundary"]["input_ids"][:head]
        receipts = verify_ranks(opening, job["head_artifact"], info["identity"], head, digest(ids), 8)
        for receipt in receipts:
            stem = job["head_artifact"] + ".rank" + str(receipt["rank"])
            for extension in [".pt", ".json"]:
                source, target = opening / (stem + extension), destination / (stem + extension)
                if not target.exists():
                    shutil.copy2(source, target)
                _require(file_digest(source) == file_digest(target), "copied physical native head differs")
        proofs[job["uid"]] = dict(
            native_head_reused=True,
            native_head_input_ids_sha256=digest(ids),
            native_head_receipts=receipts,
            actual_donor_input_tokens=len(job["selective"]["donor_input_ids"]),
            selection_before_any_model_forward=True,
        )
    atomic_write(
        destination.parent / "pre-forward-audit.json",
        dict(
            plan_sha256=plan["plan_sha256"],
            complete=True,
            items=proofs,
            checkpoint_index_sha256=CHECKPOINT_SHA,
            additional_native_head_requests=0,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "heads"])
    for name in ["native-plan", "previous-plan", "tokenizer", "directory", "opening", "checkpoint"]:
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        native, previous = [json.loads(path.read_text()) for path in [args.native_plan, args.previous_plan]]
        _require(previous["plan_sha256"] == INITIAL_SHA, "unexpected initial long4 plan")
        plan, policies = prepare(native, previous, tokenizer)
        root = pilot.bind_root(args.directory, plan)
        atomic_write(root / "predeclared-policies.json", policies)
        print(
            json.dumps(
                dict(
                    plan_sha256=plan["plan_sha256"],
                    new_cases=len(plan["items"]),
                    policy_sha256={k: v["policy_sha256"] for k, v in policies.items()},
                )
            )
        )
    else:
        plan = json.loads((args.directory / "plan.json").read_text())
        stage_heads(plan, args.opening, args.directory / "small", args.checkpoint)


if __name__ == "__main__":
    main()
