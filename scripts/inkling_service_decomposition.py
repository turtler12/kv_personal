"""Describe saved bounded-service quality and actual work by original input length.

No model calls, timing extrapolation, policy selection, or confirmation access.
"""

from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict

from scripts.inkling_bounded_service import native_equivalent
from scripts.inkling_paired_quality import summarize
from scripts.inkling_routing_quality import subset_quality
from scripts.inkling_transfer_policy import checked_plan

LENGTH_EDGES = (0, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)


def bucket(length):
    for start, stop in zip(LENGTH_EDGES[:-1], LENGTH_EDGES[1:], strict=True):
        if start <= length < stop:
            return f"{start}-{stop - 1}"
    return f"{LENGTH_EDGES[-1]}+"


def group_report(rows, tasks):
    by_task = defaultdict(list)
    transfer_tasks = defaultdict(list)
    fallback_tasks = defaultdict(list)
    totals = defaultdict(int)
    transferred_tokens = transferred_context = 0
    batches = {arm: Counter() for arm in ("small", "big", "mapped")}
    reused_heads = unknown_heads = 0
    for row in rows:
        answers = row["answers"]
        selected = answers["mapped"]
        work = selected["policy_work"]
        for arm, answer in answers.items():
            attempt = answer.get("runtime_attempt", answer["raw_response"].get("packed_pilot_receipt", {}))
            batches[arm][str(attempt.get("batch_size", "unrecorded"))] += 1
        fallback = selected["candidate_kind"] == "native_full_prompt_fallback"
        by_task[tasks[row["uid"]]].append(answers)
        (fallback_tasks if fallback else transfer_tasks)[tasks[row["uid"]]].append(answers)
        if not fallback:
            translation = selected["runtime_attempt"].get("mapping_receipt", {}).get("translation", {})
            reused = translation.get("native_head_capture_reused")
            reused_heads += reused is True
            unknown_heads += reused is None
            transferred_tokens += work["original_prompt_tokens"]
            transferred_context += work["original_context_tokens"]
        for key, value in work.items():
            totals[key] += value
    transfer_n = sum(len(values) for values in transfer_tasks.values())
    return dict(
        n=len(rows),
        genuine_transfer_n=transfer_n,
        native_fallback_n=len(rows) - transfer_n,
        genuine_transfer_case_fraction=transfer_n / len(rows),
        original_prompt_token_fraction_on_transfer_cases=transferred_tokens / totals["original_prompt_tokens"],
        original_context_token_fraction_on_transfer_cases=(
            transferred_context / totals["original_context_tokens"] if totals["original_context_tokens"] else None
        ),
        service_quality=subset_quality(by_task, "mapped"),
        genuine_transfer_quality=subset_quality(transfer_tasks, "mapped"),
        native_fallback_quality=subset_quality(fallback_tasks, "mapped"),
        token_work=dict(totals),
        target_native_prefill_tokens_per_original_prompt_token=(
            totals["target_total_native_prefill_tokens"] / totals["original_prompt_tokens"]
        ),
        target_native_context_tokens_per_original_context_token=(
            totals["target_native_original_context_tokens"] / totals["original_context_tokens"]
            if totals["original_context_tokens"]
            else None
        ),
        mapped_slots_are_not_original_token_coverage=True,
        recorded_generation_batch_sizes={arm: dict(counts) for arm, counts in batches.items()},
        quality_native_opening_reused_n=reused_heads,
        quality_native_opening_reuse_unknown_n=unknown_heads,
        head_accounting="Token work charges the opening per service request; quality may reuse a verified physical opening. Actual reuse is counted separately.",
    )


def decompose(native_plan, paired, *, lexical_freeze=None):
    checked_plan(native_plan)
    manifest = native_plan["quality"]["manifest"]
    if manifest["provenance"].get("panel_policy", {}).get("label") != "development":
        raise ValueError("only existing public development outputs may be decomposed")
    quality = summarize(manifest, [a for row in paired for a in row["answers"].values()])
    originals = {j["uid"]: j["boundary"] for j in native_plan["items"]}
    tasks = {i["uid"]: i["eval_id"] for i in manifest["items"]}
    if len(paired) != len(originals) or {r["uid"] for r in paired} != set(originals):
        raise ValueError("complete unique original paired panel required")
    variants, dispatches = set(), set()
    for row in paired:
        candidate, native = row["answers"]["mapped"], row["answers"]["big"]
        original = originals[row["uid"]]
        work = candidate["policy_work"]
        variants.add(candidate["policy_variant"])
        dispatches.add(candidate["policy_dispatch_sha256"])
        if (
            work["original_prompt_tokens"] != len(original["input_ids"])
            or work["original_context_tokens"] != original["mapped_context_tokens"]
            or native["raw_response"]["input_ids_sha256"] != original["input_ids_sha256"]
            or candidate["generation"] != native["generation"]
            or work["mini_full_routing_input_tokens"] != 0
        ):
            raise ValueError("bounded service work/IDs/settings differ from original evidence")
        if candidate["candidate_kind"] == "native_full_prompt_fallback":
            if (
                (
                    original["mapped_context_tokens"] >= 1024
                    and (lexical_freeze is None or lexical_freeze["routes"][row["uid"]]["route"] != "native")
                )
                or not native_equivalent(candidate, native)
                or work["mini_selected_capture_input_tokens"] != 0
                or work["mapped_cache_slots"] != 0
                or work["target_total_native_prefill_tokens"] != len(original["input_ids"])
            ):
                raise ValueError("fallback must reuse the unchanged actual native request before any donor")
        elif candidate["candidate_kind"] == "cache_transfer":
            attempt = candidate["runtime_attempt"]
            if not attempt["load_receipts"] or not work["mini_selected_capture_input_tokens"]:
                raise ValueError("transfer must have actual donor work and physical load receipts")
            if original["mapped_context_tokens"] >= 1024:
                actual = attempt["mapping_receipt"]["translation"]
                if (
                    actual["source_total_forward_tokens"] != work["mini_selected_capture_input_tokens"]
                    or actual["source_full_original_context_forwarded"]
                    or not 0 < work["mini_selected_capture_input_tokens"] <= 2048
                ):
                    raise ValueError("long donor work is not the bounded actual forward")
        else:
            raise ValueError("unknown actual service path")
    if (
        len(variants) != 1
        or len(dispatches) != 1
        or not variants
        <= (
            {"bounded_lexical_native_fallback"}
            if lexical_freeze is not None
            else {"bounded_hybrid_native_short", "bounded_all_transfer_short_interior"}
        )
    ):
        raise ValueError("do not merge different service policies")
    by_length = {}
    for field in ("original_prompt_tokens", "original_context_tokens"):
        groups = defaultdict(list)
        for row in paired:
            groups[bucket(row["answers"]["mapped"]["policy_work"][field])].append(row)
        by_length[field] = {key: group_report(values, tasks) for key, values in groups.items()}
    summary = dict(
        complete_development_panel=True,
        n=len(paired),
        policy_variant=next(iter(variants)),
        dispatch_sha256=next(iter(dispatches)),
        service_quality=quality,
        decomposition=group_report(paired, tasks),
        by_original_length=by_length,
        bucket_edges=list(LENGTH_EDGES),
        bucket_intervals="lower inclusive; upper exclusive",
        routing_uses="original context and frozen lexical concentration before any model forward"
        if lexical_freeze
        else "original context tokens, before any model forward",
        no_new_model_queries=True,
        confirmation_used=False,
        measured_latency_claim=False,
        limitation="Per-length and route summaries are descriptive, with case and task weighting separate. "
        "Only full-panel quality has the paired cluster interval. Token work and transfer coverage do not "
        "predict latency; measured timing on unrelated prompts is not a per-question latency observation.",
    )
    fallback = [r for r in paired if r["answers"]["mapped"]["candidate_kind"] == "native_full_prompt_fallback"]
    transfer = [r for r in paired if r["answers"]["mapped"]["candidate_kind"] == "cache_transfer"]
    return summary, fallback, transfer


def apply_lexical_route(native_plan, paired, frozen, source_plans, freeze_sha256):
    """Apply a pre-answer frozen CPU router to completed saved bounded responses."""
    from scripts.inkling_lexical_route import POLICY, route

    decompose(native_plan, paired)
    for plan in source_plans:
        checked_plan(plan)
    jobs = {j["uid"]: j for p in source_plans for j in p["items"]}
    if (
        frozen["policy"] != POLICY
        or frozen["original_plan_sha256"] != native_plan["plan_sha256"]
        or set(frozen["source_plan_sha256"]) != {p["plan_sha256"] for p in source_plans}
        or len(jobs) != sum(len(p["items"]) for p in source_plans)
        or set(frozen["routes"]) != {r["uid"] for r in paired}
    ):
        raise ValueError("lexical router differs from frozen original/component membership")
    originals = {j["uid"]: j["boundary"] for j in native_plan["items"]}
    result = []
    for row in paired:
        uid = row["uid"]
        original, decision = originals[uid], frozen["routes"][uid]
        if (
            decision["input_tokens"] != len(original["input_ids"])
            or decision["original_sha256"] != original["input_ids_sha256"]
        ):
            raise ValueError("router used another original prompt")
        h = original["native_head_tokens"]
        e = h + original["mapped_context_tokens"]
        source = jobs.get(uid)
        actual = (
            route([], [], h, e)
            if e - h < 1024
            else route(
                source["selective"]["evidence_ranking"], source["selective"]["small_native_evidence_spans"], h, e
            )
        )
        for key, value in actual.items():
            if isinstance(value, float):
                if not math.isclose(value, decision[key], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("lexical feature differs from original frozen source")
            elif value != decision[key]:
                raise ValueError("lexical route changed")
        chosen = copy.deepcopy(row)
        original_candidate = row["answers"]["mapped"]
        selected = copy.deepcopy(original_candidate if decision["route"] == "transfer" else row["answers"]["big"])
        if decision["route"] == "transfer":
            if (
                selected["candidate_kind"] != "cache_transfer"
                or selected["source_plan_sha256"] not in frozen["source_plan_sha256"]
            ):
                raise ValueError("router transfer lacks the authentic bounded source")
        else:
            work = {k: 0 for k in original_candidate["policy_work"]}
            work.update(
                original_prompt_tokens=len(original["input_ids"]),
                original_context_tokens=original["mapped_context_tokens"],
                target_native_suffix_prefill_tokens=len(original["input_ids"]),
                target_native_original_context_tokens=original["mapped_context_tokens"],
                target_total_native_prefill_tokens=len(original["input_ids"]),
            )
            selected.update(
                candidate_kind="native_full_prompt_fallback",
                execution_mode="native_full_prompt_fallback",
                policy_work=work,
            )
        selected.update(
            arm="mapped",
            policy_variant="bounded_lexical_native_fallback",
            policy_dispatch_sha256=freeze_sha256,
            selected_component="selective_long"
            if decision["route"] == "transfer"
            else "native_" + decision["reason"] + "_fallback",
            response_reused=True,
        )
        chosen["answers"]["mapped"] = selected
        chosen["unconditional_bounded_response"] = original_candidate
        chosen["unconditional_bounded_flags"] = row["flags"]
        chosen["lexical_route"] = decision
        target = row["answers"]["big"]
        delta = selected["score"] - target["score"]
        chosen["flags"] = [
            "genuine_cache_transfer" if decision["route"] == "transfer" else "native_full_prompt_fallback",
            "wins_vs_native_small" if delta > 0 else "loses_vs_native_small" if delta < 0 else "ties_native_small",
        ]
        if target["score"] == 1 and selected["score"] < 1:
            chosen["flags"].append("lost_target_full_credit")
        if any(a["raw_response"]["finish"] == "length" for a in chosen["answers"].values()):
            chosen["flags"].append("generation_budget_reached")
        result.append(chosen)
    report, fallback, transfer = decompose(native_plan, result, lexical_freeze=frozen)
    report["router"] = frozen["policy"]
    return report, result, fallback, transfer
