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
import math
import platform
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
    return plan, policies_for(native, previous, plan)


def policies_for(native, previous, plan):
    old = {j["uid"] for j in previous["items"]}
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
    return policies


MAX_DIAGNOSTIC_ULPS = 4
REMAINING_SHA = "c9d7c4c1557d302a9ee0aeb732e7bc0796ae3f42c38026bf6b16536fc68764d6"


def compare_frozen_job(frozen, regenerated, *, uid, notes, path=()):
    """Allow only four-ulp BM25 diagnostic scores; every selected byte is exact."""
    label = uid + "/" + "/".join(map(str, path))
    _require(type(frozen) is type(regenerated), "regenerated field type changed: " + label)
    if isinstance(frozen, dict):
        _require(frozen.keys() == regenerated.keys(), "regenerated keys changed: " + label)
        for key in frozen:
            compare_frozen_job(frozen[key], regenerated[key], uid=uid, notes=notes, path=(*path, key))
    elif isinstance(frozen, list):
        _require(len(frozen) == len(regenerated), "regenerated length changed: " + label)
        for index, (a, b) in enumerate(zip(frozen, regenerated, strict=True)):
            compare_frozen_job(a, b, uid=uid, notes=notes, path=(*path, index))
    elif frozen != regenerated:
        diagnostic = (
            len(path) == 4
            and path[:2] == ("selective", "evidence_ranking")
            and type(path[2]) is int
            and path[3] == "score"
        )
        _require(
            diagnostic
            and type(frozen) is float
            and math.isfinite(frozen)
            and math.isfinite(regenerated)
            and frozen >= 0
            and regenerated >= 0,
            "regenerated selected field changed: " + label,
        )
        unit = max(math.ulp(frozen), math.ulp(regenerated))
        ulps = abs(frozen - regenerated) / unit
        _require(ulps <= MAX_DIAGNOSTIC_ULPS, "BM25 diagnostic exceeds bounded ulps: " + label)
        notes.append(dict(uid=uid, path=list(path), frozen=frozen, regenerated=regenerated, ulps=ulps))


def verify_frozen(native, previous, remaining, policies, tokenizer):
    for plan in (native, previous, remaining):
        pilot.check_plan(plan)
    regenerated_previous = initial_plan(native, tokenizer)

    def headers(p):
        return {k: v for k, v in p.items() if k not in {"items", "plan_sha256"}}

    _require(headers(previous) == headers(regenerated_previous), "initial frozen metadata/input provenance changed")
    old = [j["uid"] for j in previous["items"]]
    expected = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024 and j["uid"] not in old]
    _require(
        len(old) == 4
        and len(expected) == 28
        and [j["uid"] for j in remaining["items"]] == [j["uid"] for j in expected]
        and remaining["source_plan_sha256"] == native["plan_sha256"]
        and remaining["quality"] == native["quality"]
        and remaining["selective_policy"] == POLICY
        and remaining["previous_long4_plan_sha256"] == previous["plan_sha256"]
        and remaining["excluded_previously_declared_uids"] == old,
        "remaining28 frozen identity/partition changed",
    )
    _require(policies == policies_for(native, previous, remaining), "predeclared route or original input changed")
    notes = []
    for frozen, regenerated in zip(previous["items"], regenerated_previous["items"], strict=True):
        validate_job(frozen)
        compare_frozen_job(frozen, regenerated, uid=frozen["uid"], notes=notes)
    for frozen, original in zip(remaining["items"], expected, strict=True):
        validate_job(frozen)
        compare_frozen_job(frozen, selective_job(original, tokenizer), uid=frozen["uid"], notes=notes)
    return dict(
        valid=True,
        checked_initial_cases=4,
        checked_remaining_cases=28,
        checked_dispatch_routes=64,
        native_plan_sha256=native["plan_sha256"],
        previous_plan_sha256=previous["plan_sha256"],
        remaining_plan_sha256=remaining["plan_sha256"],
        all_selected_fields_exact=True,
        frozen_plan_bytes_modified=False,
        diagnostic_score_max_ulps_allowed=MAX_DIAGNOSTIC_ULPS,
        diagnostic_score_max_ulps_observed=max((r["ulps"] for r in notes), default=0),
        diagnostic_score_differences=notes,
        runtime_python=platform.python_version(),
    )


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
    parser.add_argument("mode", choices=["prepare", "verify", "heads"])
    for name in ["native-plan", "previous-plan", "tokenizer", "directory", "opening", "checkpoint"]:
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.mode in {"prepare", "verify"}:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        native, previous = [json.loads(path.read_text()) for path in [args.native_plan, args.previous_plan]]
        _require(previous["plan_sha256"] == INITIAL_SHA, "unexpected initial long4 plan")
        if args.mode == "verify":
            plan = json.loads((args.directory / "plan.json").read_text())
            _require(plan["plan_sha256"] == REMAINING_SHA, "unexpected frozen remaining28 plan")
            policies = json.loads((args.directory / "predeclared-policies.json").read_text())
            tracked = {
                "native": args.native_plan,
                "initial4": args.previous_plan,
                "remaining28": args.directory / "plan.json",
                "policies": args.directory / "predeclared-policies.json",
                "tokenizer": args.tokenizer,
            }
            before = {name: file_digest(path) for name, path in tracked.items()}
            report = verify_frozen(native, previous, plan, policies, tokenizer)
            _require(
                before == {name: file_digest(path) for name, path in tracked.items()},
                "frozen source bytes changed during audit",
            )
            report["source_file_sha256"] = before
            report["implementation_sha256"] = {
                name: file_digest(Path(__file__).with_name(name))
                for name in [
                    "inkling_selective_development.py",
                    "inkling_selective_donor.py",
                    "inkling_evidence_replay.py",
                ]
            }
            atomic_write(args.directory / "cross-runtime-selection-audit.json", report)
            print(json.dumps({k: v for k, v in report.items() if k != "diagnostic_score_differences"}))
            return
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
