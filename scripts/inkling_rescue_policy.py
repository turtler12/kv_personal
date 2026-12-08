"""Audit frozen 64-token rescue service unions and account for their real work."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict

from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_routing_quality import subset_quality
from scripts.inkling_transfer_policy import checked_plan, union_ranges


def decisions_from_features(features, variant):
    if variant not in ("hybrid_native_short", "all_transfer_short_interior"):
        raise ValueError("unknown rescue service")
    return {
        uid: ("native_short_fallback" if variant == "hybrid_native_short" else "short_interior")
        if feature["original_context_tokens"] < 1024
        else "diffuse64token"
        if feature["wide_attention_mass"] < 0.65
        else "wide_replay"
        for uid, feature in features.items()
    }


def combine_rescue(manifest, wide_paired, alternatives, plans, freeze, variant, freeze_sha256):
    validate_manifest(manifest)
    if manifest["manifest_sha256"] != freeze["manifest_sha256"] or freeze["confirmation_used"]:
        raise ValueError("foreign or confirmation dispatch")
    if manifest["provenance"].get("panel_policy", {}).get("label") != "development":
        raise ValueError("confirmation remains sealed")
    decisions = decisions_from_features(freeze["features"], variant)
    if decisions != freeze["decisions"][variant]:
        raise ValueError("frozen membership changed")
    summarize(manifest, [a for r in wide_paired for a in r["answers"].values()])
    wide = {r["uid"]: r for r in wide_paired}
    if set(decisions) != set(wide):
        raise ValueError("require complete frozen panel")
    for component in ("diffuse64token", "short_interior"):
        expected = {uid for uid, selected in decisions.items() if selected == component}
        if expected and set(alternatives.get(component, {})) != expected:
            raise ValueError("alternative is not the exact declared subset")
    jobs, originals = {}, {}
    for plan in plans:
        checked_plan(plan)
        if plan["quality"]["manifest"]["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError("foreign component plan")
        for original in plan["quality"]["ledger"]["items"]:
            if original["uid"] in originals and original != originals[original["uid"]]:
                raise ValueError("component original token ledgers differ")
            originals[original["uid"]] = original
        jobs.update({(plan["plan_sha256"], j["uid"]): j for j in plan["items"]})
    paired, components = [], defaultdict(lambda: defaultdict(list))
    work_totals = defaultdict(int)
    for item in manifest["items"]:
        uid, component = item["uid"], decisions[item["uid"]]
        answers = wide[uid]["answers"]
        original = originals[uid]
        original_ids, context = original["input_ids"], original["mapped_context_tokens"]
        native_hash = answers["big"]["raw_response"]["input_ids_sha256"]
        if native_hash != original["input_ids_sha256"] or digest(original_ids) != native_hash:
            raise ValueError("native reference differs from original IDs")
        feature = freeze["features"][uid]
        routing_tokens = len(original_ids) if context >= 1024 else 0
        if feature["original_context_tokens"] != context or feature["mini_salience_input_tokens"] != routing_tokens:
            raise ValueError("full original Mini routing cost changed")
        fallback = component == "native_short_fallback"
        selected = (
            answers["big"]
            if fallback
            else answers["mapped"]
            if component == "wide_replay"
            else alternatives[component][uid]
        )
        if (
            selected["uid"] != uid
            or selected["generation"] != answers["big"]["generation"]
            or selected["manifest_sha256"] != manifest["manifest_sha256"]
        ):
            raise ValueError("selected response identity/settings mismatch")
        if fallback:
            donor_tokens = head = slots = represented = 0
            native_context, suffix = context, len(original_ids)
        else:
            job = jobs[selected["source_plan_sha256"], uid]
            head, prefix = job["boundary"]["native_head_tokens"], job["prefix_length"]
            memory = job.get("memory", {})
            attempt = selected["runtime_attempt"]
            if (
                selected["candidate_kind"] != "cache_transfer"
                or selected["original_input_ids_sha256"] != native_hash
                or digest(selected["actual_input_ids"]) != selected["input_ids_sha256"]
                or selected["actual_input_ids"] != job["boundary"]["input_ids"]
                or not attempt.get("load_receipts")
                or len(attempt["load_receipts"]) != attempt["identity"]["world"]
                or prefix <= head
            ):
                raise ValueError("selected component lacks authentic mapped tokens/rank receipts")
            slots = prefix - head
            suffix = len(selected["actual_input_ids"]) - prefix
            donor_tokens = memory.get("source_length", prefix)
            if component == "wide_replay":
                native_context = sum(b - a for a, b in union_ranges(memory["native_evidence_spans"]))
                represented = sum(b - a for a, b in union_ranges(memory["bins"]))
            else:
                if selected["changed_prompt"] or selected["actual_input_ids"] != original_ids:
                    raise ValueError("rescue/interior requires unchanged original prompt")
                if component == "diffuse64token" and (head != 12 or slots != 64):
                    raise ValueError("rescue is not the frozen 12-native + 64-translated span")
                native_context, represented = context - slots, slots
            if not 0 <= native_context <= context or donor_tokens < slots or suffix < original["native_suffix_tokens"]:
                raise ValueError("invalid component token accounting")
        chosen = copy.deepcopy(selected)
        work = dict(
            original_prompt_tokens=len(original_ids),
            original_context_tokens=context,
            mini_full_routing_input_tokens=routing_tokens,
            mini_selected_capture_input_tokens=donor_tokens,
            mini_accounted_input_tokens=routing_tokens + donor_tokens,
            target_native_head_prefill_tokens=head,
            target_native_suffix_prefill_tokens=suffix,
            target_total_native_prefill_tokens=head + suffix,
            target_native_original_context_tokens=native_context,
            original_context_not_natively_recomputed_tokens=context - native_context,
            mapped_cache_slots=slots,
            source_positions_represented_by_mapped_bins=represented,
        )
        chosen.update(
            arm="mapped",
            selected_component=component,
            policy_variant=variant,
            execution_mode="native_full_prompt_fallback" if fallback else "genuine_cache_transfer",
            response_reused=True,
            policy_dispatch_sha256=freeze_sha256,
            policy_work=work,
        )
        if fallback:
            chosen["candidate_kind"] = "native_full_prompt_fallback"
        result = {"small": answers["small"], "big": answers["big"], "mapped": chosen}
        delta = chosen["score"] - answers["big"]["score"]
        flags = ["native_full_prompt_fallback"] if fallback else ["genuine_cache_transfer"]
        flags.append(
            "wins_vs_native_small" if delta > 0 else "loses_vs_native_small" if delta < 0 else "ties_native_small"
        )
        if answers["big"]["score"] == 1 and chosen["score"] < 1:
            flags.append("lost_target_full_credit")
        if any(a["raw_response"]["finish"] == "length" for a in result.values()):
            flags.append("generation_budget_reached")
        paired.append(dict(uid=uid, question=item["question"], gold=item["gold"], answers=result, flags=flags))
        components[component][item["eval_id"]].append(result)
        for name, value in work.items():
            work_totals[name] += value
    report = summarize(manifest, [a for r in paired for a in r["answers"].values()])
    per_component = {name: subset_quality(groups, "mapped") for name, groups in components.items()}
    for name, metrics in per_component.items():
        component_rows = [
            r["answers"]["mapped"]["policy_work"]
            for r in paired
            if r["answers"]["mapped"]["selected_component"] == name
        ]
        metrics["token_work"] = {key: sum(r[key] for r in component_rows) for key in work_totals}
        metrics["target_native_context_fraction"] = (
            metrics["token_work"]["target_native_original_context_tokens"]
            / metrics["token_work"]["original_context_tokens"]
        )
    fallback_n = sum(c == "native_short_fallback" for c in decisions.values())
    transferred_tokens = sum(
        r["answers"]["mapped"]["policy_work"]["original_prompt_tokens"]
        for r in paired
        if r["answers"]["mapped"]["selected_component"] != "native_short_fallback"
    )
    report.update(
        policy_variant=variant,
        selected_components=dict(Counter(decisions.values())),
        dispatch_freeze_sha256=freeze_sha256,
        native_fallback_n=fallback_n,
        genuine_transfer_n=len(paired) - fallback_n,
        per_component=per_component,
        token_work=dict(work_totals),
        genuine_transfer_case_fraction=(len(paired) - fallback_n) / len(paired),
        original_prompt_token_fraction_on_transfer_cases=transferred_tokens / work_totals["original_prompt_tokens"],
        speed_claim=False,
        measured_benefit=False,
        confirmation_used=False,
        cost_limitation="Full original Mini routing is charged on every long prompt plus separate selected donor capture; "
        "no unproved capture reuse is discounted. Cache-slot count and case coverage are not compute savings. "
        "The nine 64-token rescues retain almost all native Small prefill; actual native token counts are reported separately.",
    )
    return report, paired
