"""Describe saved bounded-service quality and actual work by original input length.

No model calls, timing extrapolation, policy selection, or confirmation access.
"""

from __future__ import annotations

from collections import defaultdict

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
    for row in rows:
        answers = row["answers"]
        selected = answers["mapped"]
        work = selected["policy_work"]
        fallback = selected["candidate_kind"] == "native_full_prompt_fallback"
        by_task[tasks[row["uid"]]].append(answers)
        (fallback_tasks if fallback else transfer_tasks)[tasks[row["uid"]]].append(answers)
        if not fallback:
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
    )


def decompose(native_plan, paired):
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
                original["mapped_context_tokens"] >= 1024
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
        or not variants <= {"bounded_hybrid_native_short", "bounded_all_transfer_short_interior"}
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
        routing_uses="original context tokens, before any model forward",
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
