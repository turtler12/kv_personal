"""Validate feature-only dispatch and combine authentic saved transfer answers."""

from __future__ import annotations

import copy
import math
from collections import Counter

from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_score_candidate import plan_digest


def checked_plan(plan):
    if plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("source plan hash mismatch")


def union_ranges(ranges):
    merged = []
    for start, stop in sorted(ranges):
        if not 0 <= start < stop:
            raise ValueError("invalid original evidence range")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return merged


def validate_dispatch(native, coverage, wide_plans, probes, dispatch):
    """Recompute decisions without any answer, gold, or score argument."""
    for plan in [native, coverage, *wide_plans]:
        checked_plan(plan)
    if (
        coverage["source_plan_sha256"] != native["plan_sha256"]
        or probes["plan_sha256"] != native["plan_sha256"]
        or coverage["quality"] != native["quality"]
        or probes["source_revision"] != native["quality"]["config"]["arms"]["small"]["revision"]
    ):
        raise ValueError("foreign coverage or Mini salience source")
    expected_policy = dict(
        name="wide-or-original-position-repair-v1",
        minimum_length=1024,
        mass_threshold=0.6,
        coverage_plan_sha256=coverage["plan_sha256"],
        native_full_prompt_fallback=False,
    )
    if dispatch["policy"] != expected_policy:
        raise ValueError("dispatch policy differs from the predeclared threshold")
    originals = {j["uid"]: j for j in native["items"]}
    features = {j["uid"]: j for j in coverage["items"]}
    wide = {}
    for plan in wide_plans:
        if plan["source_plan_sha256"] != native["plan_sha256"] or plan["quality"] != native["quality"]:
            raise ValueError("wide source differs from original frozen panel")
        for job in plan["items"]:
            if job["uid"] in wide:
                raise ValueError("duplicate wide question")
            wide[job["uid"]] = job
    if set(wide) != set(originals) or set(features) != set(originals) or set(dispatch["by_uid"]) != set(originals):
        raise ValueError("dispatch must cover the entire unique frozen panel")
    verified = {}
    for uid, job in originals.items():
        original = job["boundary"]
        length = original["mapped_context_tokens"]
        before = None
        if length >= 1024:
            probe = probes["items"][uid]
            memory = wide[uid]["memory"]
            if (
                probe["original_ids_sha256"] != original["input_ids_sha256"]
                or digest(probe) != memory["salience_sha256"]
                or probe["head"] != original["native_head_tokens"]
                or probe["end"] - probe["head"] != length
            ):
                raise ValueError("Mini salience identity differs from the original prompt")
            starts = list(range(probe["head"], probe["end"], probe["chunk"]))
            ends = [min(probe["end"], start + probe["chunk"]) for start in starts]
            layers = probe["mass"]
            if len(layers) != 4 or any(
                len(layer) != len(starts)
                or any(not math.isfinite(p) or p < 0 for p in layer)
                or abs(sum(layer) - 1) >= 1e-4
                for layer in layers
            ):
                raise ValueError("invalid four-layer Mini attention mass")
            mass = [sum(values) / 4 for values in zip(*layers, strict=True)]
            ranges = union_ranges(memory["native_evidence_spans"])
            before = sum(
                p * sum(max(0, min(b, end) - max(a, start)) for a, b in ranges) / (end - start)
                for start, end, p in zip(starts, ends, mass, strict=True)
            )
            if abs(before - features[uid]["coverage"]["before"]) > 1e-10:
                raise ValueError("saved coverage-before differs from actual original wide evidence")
        chosen = "original_position_patch" if length >= 1024 and before < 0.6 else "wide_replay"
        if dispatch["by_uid"][uid] != chosen:
            raise ValueError("dispatch differs from recomputed model-only features")
        verified[uid] = dict(
            original_context_tokens=length,
            wide_attention_mass=before,
            selected=chosen,
            mini_salience_input_tokens=len(original["input_ids"]) if length >= 1024 else 0,
        )
    return verified


def policy_decisions(features, policy):
    if policy not in ("wide_patch", "wide_quarter", "short_quarter_wide_patch", "short_interior_wide_patch"):
        raise ValueError("unknown predeclared transfer policy")
    result = {}
    for uid, feature in features.items():
        chosen = feature["selected"]
        if policy == "wide_quarter" and chosen == "original_position_patch":
            chosen = "exact_quarter"
        if policy == "short_quarter_wide_patch" and feature["original_context_tokens"] < 1024:
            chosen = "exact_quarter"
        if policy == "short_interior_wide_patch" and feature["original_context_tokens"] < 1024:
            chosen = "short_interior"
        result[uid] = chosen
    return result


def combine_transfers(manifest, wide_paired, alternatives, plans, features, policy):
    validate_manifest(manifest)
    base = summarize(manifest, [r for row in wide_paired for r in row["answers"].values()])
    wide = {row["uid"]: row for row in wide_paired}
    decisions = policy_decisions(features, policy)
    if set(decisions) != set(wide):
        raise ValueError("policy must cover exactly the scored frozen panel")
    jobs = {}
    originals = {}
    for plan in plans:
        checked_plan(plan)
        if plan["quality"]["manifest"]["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError("component belongs to another frozen panel")
        originals.update({j["uid"]: j for j in plan["quality"]["ledger"]["items"]})
        jobs.update({(plan["plan_sha256"], j["uid"]): j for j in plan["items"]})
    paired = []
    for item in manifest["items"]:
        uid = item["uid"]
        component = decisions[uid]
        selected = wide[uid]["answers"]["mapped"] if component == "wide_replay" else alternatives[component][uid]
        job = jobs[selected["source_plan_sha256"], uid]
        original = originals[uid]
        if (
            selected["uid"] != uid
            or selected["manifest_sha256"] != manifest["manifest_sha256"]
            or selected["generation"] != wide[uid]["answers"]["big"]["generation"]
            or selected["candidate_kind"] != "cache_transfer"
            or selected["original_input_ids_sha256"] != original["input_ids_sha256"]
            or digest(selected["actual_input_ids"]) != selected["input_ids_sha256"]
            or not selected["runtime_attempt"].get("load_receipts")
            or len(selected["runtime_attempt"]["load_receipts"]) != selected["runtime_attempt"]["identity"]["world"]
            or job["prefix_length"] <= job["boundary"]["native_head_tokens"]
        ):
            raise ValueError("selected answer is not an authentic aligned genuine transfer")
        if component != "wide_replay" and (
            selected["changed_prompt"] or selected["input_ids_sha256"] != original["input_ids_sha256"]
        ):
            raise ValueError("repair component must use exact original prompt IDs")
        chosen = copy.deepcopy(selected)
        source_prefix = job.get("memory", {}).get("source_length", job["prefix_length"])
        chosen.update(
            policy_variant=policy,
            selected_component=component,
            execution_mode="genuine_cache_transfer",
            feature_dispatch=features[uid],
            policy_work=dict(
                mini_salience_input_tokens=features[uid]["mini_salience_input_tokens"],
                donor_prefix_capture_tokens=source_prefix,
                alternate_prefix_capture_tokens=source_prefix if component != "wide_replay" else 0,
                alternate_capture_is_subset_of_donor_capture=True,
                receiver_suffix_input_tokens=selected["native_input_tokens"],
                additional_small_patch_prefill_tokens=selected.get("additional_small_prefill_tokens", 0),
                target_opening_tokens=job["boundary"]["native_head_tokens"],
                latency_measured=False,
                note="Charge full long-prompt Mini salience and selected donor-prefix capture separately; "
                "alternate capture is a subset, not a third addition. Token work is not latency.",
            ),
        )
        answers = {"small": wide[uid]["answers"]["small"], "big": wide[uid]["answers"]["big"], "mapped": chosen}
        flags = []
        if chosen["score"] < answers["big"]["score"]:
            flags.append("lost_target_score")
        if answers["big"]["score"] == 1 and chosen["score"] < 1:
            flags.append("lost_target_full_credit")
        if chosen["score"] > answers["big"]["score"]:
            flags.append("candidate_outscores_target")
        if answers["small"]["score"] < answers["big"]["score"] <= chosen["score"]:
            flags.append("retained_target_gain_over_mini")
        if any(r["raw_response"]["finish"] == "length" for r in answers.values()):
            flags.append("generation_budget_reached")
        paired.append(dict(uid=uid, question=item["question"], gold=item["gold"], answers=answers, flags=flags))
    summary = summarize(manifest, [r for row in paired for r in row["answers"].values()])
    summary.update(
        policy_variant=policy,
        selected_components=dict(Counter(decisions.values())),
        native_fallback_n=0,
        genuine_transfer_n=len(paired),
        unconditional_wide_quality=base,
        policy_minus_unconditional_wide_pp=100
        * (summary["macro_mean_score"]["mapped"] - base["macro_mean_score"]["mapped"]),
        speed_claim=False,
        confirmation_used=False,
    )
    return summary, paired
