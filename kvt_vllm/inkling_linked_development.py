"""Frozen linked-passage32 staged QA and the unchanged22/42 service dispatch."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from kvt_vllm import inkling_linked_evidence as linked
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_selective_donor as donor
from kvt_vllm.inkling_selective_development import compare_frozen_job, stage_heads
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks
from kvt_vllm.inkling_worker import _require

ORIGINAL = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"
ROUTER = "4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263"
CHECKPOINT = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
SELECTOR = "6cfc8e81fbab18a2df20b919f6f7add5eb0b208a675fb5b81dc552b0048711fe"


def freeze(native, tokenizer, router_bytes):
    import hashlib

    pilot.check_plan(native)
    _require(
        native["plan_sha256"] == ORIGINAL and hashlib.sha256(router_bytes).hexdigest() == ROUTER,
        "canonical original/router differs",
    )
    router = json.loads(router_bytes)
    original = {j["uid"]: j for j in native["items"]}
    long = [j for j in native["items"] if j["boundary"]["mapped_context_tokens"] >= 1024]
    _require(
        len(native["items"]) == 64
        and len(long) == 32
        and router["original_plan_sha256"] == ORIGINAL
        and set(router["routes"]) == set(original),
        "wrong fixed population",
    )
    _require(
        Counter(j["boundary"]["eval_id"] for j in long)
        == Counter({"locomo@off": 8, "longbench2_chat@off": 8, "quality_chat@off": 8, "ruler@off": 8}),
        "long task strata differ",
    )
    for uid, j in original.items():
        _require(
            router["routes"][uid]["original_sha256"] == j["boundary"]["input_ids_sha256"], "router original IDs differ"
        )
    transfer = [uid for uid in original if router["routes"][uid]["route"] == "transfer"]
    _require(len(transfer) == 22 and set(transfer) <= {j["uid"] for j in long}, "frozen22 routing differs")
    items = [linked.select(j, tokenizer) for j in long]
    _require(
        all(
            j["generation"]["max_tokens"] == 2048 and j["generation"] == original[j["uid"]]["generation"] for j in items
        ),
        "original long generation budgets changed",
    )
    selector_sha = file_digest(Path(linked.__file__))
    _require(selector_sha == SELECTOR, "linked64K winning selector bytes changed")
    plan = pilot.freeze_plan(
        dict(
            kind="quality",
            quality=copy.deepcopy(native["quality"]),
            items=items,
            source_plan_sha256=ORIGINAL,
            selective_policy=copy.deepcopy(linked.POLICY),
            linked_selector_sha256=selector_sha,
            scope="all32 original long development cases; linked-policy staged QA, not live timing",
            predeclared_arms=["mapped_replay", "evidence_only"],
            batch_schedule=[8, 8, 8, 8],
            donor_placement="native Mini TP1, one actual bounded source per original long case",
            target_placement="native Small TP8, batch8 for both arms",
            no_native_reference_requests=True,
        )
    )
    declaration = dict(
        format="inkling-linked-dev32-freeze-v1",
        plan_sha256=plan["plan_sha256"],
        source_plan_sha256=ORIGINAL,
        linked_policy=copy.deepcopy(linked.POLICY),
        linked_selector_sha256=selector_sha,
        mapper_sha256=digest([linked.POLICY, CHECKPOINT]),
        base_ridge_index_sha256=CHECKPOINT,
        original_long_uids=[j["uid"] for j in long],
        all_long_transfers=32,
        evidence_controls=32,
        native_head_reuse="only previously captured physical original12-token Small caches; verify every rank SHA",
        per_arm_batch_sizes=[8, 8, 8, 8],
        new_native_control_requests=0,
        new_native_head_requests=0,
        source_selection_model_forward_tokens=0,
        donor_total_budget=linked.POLICY["donor_total_budget"],
        service=dict(
            name="linked22-native42-frozen-lexical-dispatch",
            router_file_sha256=ROUTER,
            linked_transfer_uids=transfer,
            native_fallback_uids=[uid for uid in original if uid not in transfer],
            original_input_ids_sha256={uid: j["boundary"]["input_ids_sha256"] for uid, j in original.items()},
            routing_before_donor=True,
            selection_uses_candidate_answers=False,
        ),
        changed_policy_scope="candidate mapped answer provider only; original22/42 dispatch is unchanged",
        sealed_access=False,
        confirmation_release_authority=False,
    )
    declaration["freeze_sha256"] = digest(declaration)
    return plan, declaration


def verify(args, plan, root):
    from tokenizers import Tokenizer

    native = json.loads(args.native_plan.read_text())
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    fresh, declaration = freeze(native, tok, args.router.read_bytes())
    pilot.check_plan(plan)
    _require(
        {k: v for k, v in plan.items() if k not in ("items", "plan_sha256")}
        == {k: v for k, v in fresh.items() if k not in ("items", "plan_sha256")},
        "frozen linked headers changed",
    )
    _require([j["uid"] for j in plan["items"]] == [j["uid"] for j in fresh["items"]], "linked case order changed")
    notes = []
    for frozen, actual in zip(plan["items"], fresh["items"], strict=True):
        donor.validate_job(frozen)
        compare_frozen_job(frozen, actual, uid=frozen["uid"], notes=notes)
    fixed = json.loads((root / "predeclared-policies.json").read_text())
    # Diagnostic BM25 floats may differ by <=4 ULP across CPU runtimes;
    # every actual token, span, source field and frozen plan byte stays exact.
    declaration["plan_sha256"] = plan["plan_sha256"]
    declaration["freeze_sha256"] = digest({k: v for k, v in declaration.items() if k != "freeze_sha256"})
    _require(fixed == declaration, "frozen22 route or linked policy changed")
    atomic_write(
        root / "preparation-audit.json",
        dict(
            valid=True,
            plan_sha256=plan["plan_sha256"],
            freeze_sha256=fixed["freeze_sha256"],
            native_plan_sha256=ORIGINAL,
            router_file_sha256=ROUTER,
            selector_sha256=file_digest(Path(linked.__file__)),
            exact_selected_tokens_and_spans=True,
            diagnostic_float_differences=notes,
            new_model_requests=0,
        ),
    )
    stage_heads(plan, args.opening, root / "small", args.checkpoint)


def completion(root, plan):
    declaration = json.loads((root / "predeclared-policies.json").read_text())
    mapped = json.loads((root / "mapping.json").read_text())
    capture = json.loads((root / "mini/capture.json").read_text())
    _require(
        capture["complete"] and capture["plan_sha256"] == mapped["plan_sha256"] == plan["plan_sha256"],
        "incomplete source or mapping",
    )
    _require(
        mapped["mapper_digest"] == declaration["mapper_sha256"]
        and len(mapped["items"]) == len(capture["records"]) == 32,
        "wrong map/source population",
    )
    identities = {}
    for job in plan["items"]:
        uid = job["uid"]
        entry = mapped["items"][uid]
        source = capture["records"][uid]
        ids = job["selective"]["donor_input_ids"]
        _require(
            source["input_ids"] == ids
            and 0 < len(ids) <= linked.POLICY["donor_total_budget"]
            and source == entry["donor_capture"],
            "wrong actual donor",
        )
        source_ranks = verify_ranks(
            root / "mini", source["artifact"], entry["translation"]["source_identity"], len(ids), digest(ids), 1
        )
        _require(source_ranks == source["rank_receipts"], "physical source receipt changed")
        prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
        ranks = verify_ranks(
            root / "small", entry["artifact"], entry["translation"]["target_identity"], len(prefix), digest(prefix), 8
        )
        _require(ranks == entry["rank_receipts"], "physical target map changed")
        for arm in ("mapped_replay", "evidence_only"):
            row = json.loads((root / "replay-responses" / arm / (digest(uid) + ".json")).read_text())
            expected = job["boundary"]["input_ids"] if arm == "mapped_replay" else job["replay"]["compressed_input_ids"]
            _require(
                row["status"] == "ok"
                and row["plan_sha256"] == plan["plan_sha256"]
                and row["generation"] == job["generation"]
                and row["actual_input_ids"] == expected
                and row["actual_input_ids_sha256"] == digest(expected)
                and row["batch_size"] == 8,
                "wrong actual receiver request/batch",
            )
            identities[digest(row["identity"])] = row["identity"]
            if arm == "mapped_replay":
                _require(
                    row["mapping_receipt"] == entry
                    and sorted(r["rank"] for r in row["load_receipts"]) == list(range(8)),
                    "missing map/load receipts",
                )
                for r in row["load_receipts"]:
                    _require(
                        r["rank_sha256"] == ranks[r["rank"]]["sha256"]
                        and r["prefix_length"] == len(prefix)
                        and r["prefix_sha256"] == digest(prefix)
                        and r["prefill_complete"],
                        "physical receiver load differs",
                    )
            else:
                _require(not row.get("load_receipts"), "evidence-only arm injected state")
    _require(len(identities) == 1, "paired receiver identities differ")
    atomic_write(
        root / "completion.json",
        dict(
            complete=True,
            n=32,
            answers=64,
            arms=["mapped_replay", "evidence_only"],
            plan_sha256=plan["plan_sha256"],
            freeze_sha256=declaration["freeze_sha256"],
            mapper_sha256=declaration["mapper_sha256"],
            actual_source_tp=1,
            actual_target_tp=8,
            per_arm_batches=[8, 8, 8, 8],
            exact_same_evidence_control=True,
            staged_quality_is_not_live_timing=True,
            source_selection_model_forward_tokens=0,
            confirmation_release_authority=False,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "verify", "capture", "map", "completion"])
    for name in ("native-plan", "router", "tokenizer", "directory", "opening", "checkpoint", "engine-config"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    a = p.parse_args()
    if a.mode == "freeze":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(a.tokenizer))
        tok.no_padding()
        tok.no_truncation()
        plan, decl = freeze(json.loads(a.native_plan.read_text()), tok, a.router.read_bytes())
        root = pilot.bind_root(a.directory, plan)
        atomic_write(root / "predeclared-policies.json", decl)
    else:
        root = a.directory
        plan = json.loads((root / "plan.json").read_text())
        pilot.check_plan(plan)
        _require(
            file_digest(Path(linked.__file__)) == SELECTOR
            and plan["linked_selector_sha256"] == SELECTOR
            and plan["selective_policy"] == linked.POLICY,
            "linked selector implementation or policy changed",
        )
        if a.mode == "verify":
            verify(a, plan, root)
        elif a.mode == "capture":
            donor.capture(a, plan, root)
        elif a.mode == "map":
            donor.map_memory(a, plan, root, policy=linked.POLICY)
        else:
            completion(root, plan)


if __name__ == "__main__":
    main()
