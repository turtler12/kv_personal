"""Combine bounded selective long transfers with explicit short handling."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict

from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_routing_quality import subset_quality
from scripts.inkling_transfer_policy import checked_plan, union_ranges


def native_equivalent(left, right):
    """Require the exact same native request, including raw generated token IDs."""
    for key in ("uid", "manifest_sha256", "generation", "answer_raw", "score", "score_status"):
        if left[key] != right[key]:
            return False
    a = left.get("runtime_attempt", left["raw_response"].get("packed_pilot_receipt"))
    b = right.get("runtime_attempt", right["raw_response"].get("packed_pilot_receipt"))
    return (
        a is not None
        and b is not None
        and {k: v for k, v in a.items() if k != "response"} == {k: v for k, v in b.items() if k != "response"}
    )


def selective_work(job, row, original, policy):
    selective, memory = job["selective"], job["memory"]
    translation = row["runtime_attempt"]["mapping_receipt"]["translation"]
    donor = selective["donor_input_ids"]
    head = job["boundary"]["native_head_tokens"]
    prefix = job["prefix_length"]
    if (
        selective["policy"] != policy
        or policy["full_donor_used"]
        or policy["source_attention_used"]
        or translation["selective"] != selective
        or translation["source_input_ids_sha256"] != digest(donor)
        or selective["donor_input_ids_sha256"] != digest(donor)
        or memory["source_ids_sha256"] != digest(donor)
        or translation["source_total_forward_tokens"] != len(donor)
        or memory["source_length"] != len(donor)
        or not 0 < len(donor) <= 2048
        or translation["source_full_original_context_forwarded"]
        or translation["source_future_lookahead"]
        or prefix - head != 32
        or row["actual_input_ids"] != job["boundary"]["input_ids"]
        or row["actual_input_ids"][prefix:] != job["replay"]["compressed_input_ids"][head:]
        or selective["original_input_ids_sha256"] != original["input_ids_sha256"]
    ):
        raise ValueError("selective source/receiver differs from the actual bounded donor contract")
    source_start, source_end = selective["donor_context"]
    bins = memory["bins"]
    if (
        len(bins) != 32
        or bins[0][0] != source_start
        or bins[-1][1] != source_end
        or any(a[1] != b[0] for a, b in zip(bins[:-1], bins[1:], strict=True))
    ):
        raise ValueError("selective bins must cover donor context and exclude future question rows")
    native = sum(b - a for a, b in union_ranges(memory["native_evidence_spans"]))
    dropped = sum(b - a for a, b in union_ranges(selective["dropped_by_both_models"]))
    return dict(
        mini_full_routing_input_tokens=0,
        mini_selected_capture_input_tokens=translation["source_total_forward_tokens"],
        target_native_head_prefill_tokens=head,
        target_native_suffix_prefill_tokens=len(row["actual_input_ids"]) - prefix,
        target_native_original_context_tokens=native,
        mapped_cache_slots=32,
        donor_selected_original_context_tokens=source_end - source_start,
        original_context_dropped_by_both_models=dropped,
    )


def combine_bounded(manifest, native_paired, selective_rows, short_rows, plans, freeze, variant, freeze_sha256):
    validate_manifest(manifest)
    if (
        manifest["provenance"].get("panel_policy", {}).get("label") != "development"
        or manifest["manifest_sha256"] != freeze["manifest_sha256"]
    ):
        raise ValueError("require frozen development panel; confirmation remains sealed")
    if variant not in ("hybrid_native_short", "all_transfer_short_interior"):
        raise ValueError("unknown bounded service")
    summarize(manifest, [a for r in native_paired for a in r["answers"].values()])
    references = {r["uid"]: r for r in native_paired}
    long = set(freeze["initial_long4"]) | set(freeze["expansion_long28"])
    short = set(freeze["short32"])
    if long & short or long | short != set(references) or set(selective_rows) != long:
        raise ValueError("require exact disjoint frozen long32 and short32 membership")
    if variant == "all_transfer_short_interior" and set(short_rows) != short:
        raise ValueError("all-transfer service requires every real short-interior answer")
    jobs, originals = {}, {}
    for plan in plans:
        checked_plan(plan)
        if plan["quality"]["manifest"]["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError("foreign component plan")
        for row in plan["quality"]["ledger"]["items"]:
            if row["uid"] in originals and row != originals[row["uid"]]:
                raise ValueError("inconsistent original token ledger")
            originals[row["uid"]] = row
        jobs.update({(plan["plan_sha256"], j["uid"]): j for j in plan["items"]})
    paired = []
    groups = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(int)
    for item in manifest["items"]:
        uid = item["uid"]
        original = originals[uid]
        answers = references[uid]["answers"]
        is_long = original["mapped_context_tokens"] >= 1024
        component = (
            "selective_long"
            if is_long
            else "native_short_fallback"
            if variant == "hybrid_native_short"
            else "short_interior"
        )
        if (
            freeze["decisions"][variant][uid] != component
            or freeze["original_context_tokens"][uid] != original["mapped_context_tokens"]
        ):
            raise ValueError("length-only routing changed")
        fallback = component == "native_short_fallback"
        selected = answers["big"] if fallback else selective_rows[uid] if is_long else short_rows[uid]
        if (
            selected["uid"] != uid
            or selected["manifest_sha256"] != manifest["manifest_sha256"]
            or selected["generation"] != answers["big"]["generation"]
        ):
            raise ValueError("selected response identity/settings mismatch")
        if answers["big"]["raw_response"]["input_ids_sha256"] != original["input_ids_sha256"]:
            raise ValueError("native original ID mismatch")
        if fallback:
            work = dict(
                mini_full_routing_input_tokens=0,
                mini_selected_capture_input_tokens=0,
                target_native_head_prefill_tokens=0,
                target_native_suffix_prefill_tokens=len(original["input_ids"]),
                target_native_original_context_tokens=original["mapped_context_tokens"],
                mapped_cache_slots=0,
                donor_selected_original_context_tokens=0,
                original_context_dropped_by_both_models=0,
            )
        else:
            job = jobs[selected["source_plan_sha256"], uid]
            attempt = selected["runtime_attempt"]
            if (
                selected["candidate_kind"] != "cache_transfer"
                or not attempt.get("load_receipts")
                or len(attempt["load_receipts"]) != attempt["identity"]["world"]
                or digest(selected["actual_input_ids"]) != selected["input_ids_sha256"]
                or selected["original_input_ids_sha256"] != original["input_ids_sha256"]
            ):
                raise ValueError("selected response lacks authentic transfer receipts")
            if is_long:
                work = selective_work(job, selected, original, freeze["selective_policy"])
            else:
                h, p = job["boundary"]["native_head_tokens"], job["prefix_length"]
                if selected["actual_input_ids"] != original["input_ids"] or p <= h:
                    raise ValueError("short interior must genuinely map the exact original prompt")
                work = dict(
                    mini_full_routing_input_tokens=0,
                    mini_selected_capture_input_tokens=p,
                    target_native_head_prefill_tokens=h,
                    target_native_suffix_prefill_tokens=len(original["input_ids"]) - p,
                    target_native_original_context_tokens=original["mapped_context_tokens"] - (p - h),
                    mapped_cache_slots=p - h,
                    donor_selected_original_context_tokens=p - h,
                    original_context_dropped_by_both_models=0,
                )
        work.update(
            original_prompt_tokens=len(original["input_ids"]),
            original_context_tokens=original["mapped_context_tokens"],
            target_total_native_prefill_tokens=work["target_native_head_prefill_tokens"]
            + work["target_native_suffix_prefill_tokens"],
        )
        chosen = copy.deepcopy(selected)
        chosen.update(
            arm="mapped",
            policy_variant="bounded_" + variant,
            selected_component=component,
            execution_mode="native_full_prompt_fallback" if fallback else "genuine_cache_transfer",
            policy_dispatch_sha256=freeze_sha256,
            policy_work=work,
            response_reused=True,
        )
        if fallback:
            chosen["candidate_kind"] = "native_full_prompt_fallback"
        result = {"small": answers["small"], "big": answers["big"], "mapped": chosen}
        delta = chosen["score"] - answers["big"]["score"]
        flags = [
            "native_full_prompt_fallback" if fallback else "genuine_cache_transfer",
            "wins_vs_native_small" if delta > 0 else "loses_vs_native_small" if delta < 0 else "ties_native_small",
        ]
        if answers["big"]["score"] == 1 and chosen["score"] < 1:
            flags.append("lost_target_full_credit")
        if any(a["raw_response"]["finish"] == "length" for a in result.values()):
            flags.append("generation_budget_reached")
        paired.append(dict(uid=uid, question=item["question"], gold=item["gold"], answers=result, flags=flags))
        groups[component][item["eval_id"]].append(result)
        for key, value in work.items():
            totals[key] += value
    report = summarize(manifest, [a for r in paired for a in r["answers"].values()])
    per_component = {key: subset_quality(by_task, "mapped") for key, by_task in groups.items()}
    for key, value in per_component.items():
        works = [
            r["answers"]["mapped"]["policy_work"] for r in paired if r["answers"]["mapped"]["selected_component"] == key
        ]
        value["token_work"] = {name: sum(w[name] for w in works) for name in totals}
    fallback_n = len(short) if variant == "hybrid_native_short" else 0
    transfer_tokens = sum(
        r["answers"]["mapped"]["policy_work"]["original_prompt_tokens"]
        for r in paired
        if r["answers"]["mapped"]["selected_component"] != "native_short_fallback"
    )
    report.update(
        policy_variant="bounded_" + variant,
        dispatch_freeze_sha256=freeze_sha256,
        selected_components=dict(Counter(r["answers"]["mapped"]["selected_component"] for r in paired)),
        per_component=per_component,
        token_work=dict(totals),
        native_fallback_n=fallback_n,
        genuine_transfer_n=len(paired) - fallback_n,
        genuine_transfer_case_fraction=(len(paired) - fallback_n) / len(paired),
        original_prompt_token_fraction_on_transfer_cases=transfer_tokens / totals["original_prompt_tokens"],
        speed_claim=False,
        measured_benefit=False,
        confirmation_used=False,
        cost_limitation="Lexical length-only routing; zero original-full-context Mini passes. Actual bounded donor tokens are verified against mapping receipts. Native evidence, separators, head and question are counted; token coverage is not measured latency.",
    )
    return report, paired
