"""Score an explicit task routing policy from saved development answers only.

This is retrospective policy analysis, never a new inference or confirmation run.
Native fallbacks remain separate from genuine cache-transfer responses and costs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest, validate_manifest


def decide_from_prompt(job, rule):
    length = job["memory"]["original_context_tokens"]
    if length < rule["minimum_context_tokens"]:
        return "native_fallback", "short prompt", False
    if "coverage" in job and job["coverage"]["before"] < rule["minimum_wide_attention_mass"]:
        return "native_fallback", "diffuse Mini attention", True
    return "transfer", None, False


def subset_quality(by_task, candidate_arm):
    """Keep case-weighted and task-weighted scores distinct after routing."""
    rows = [answers for group in by_task.values() for answers in group]
    if not rows:
        return {
            "n": 0,
            "mean_score": None,
            "macro_mean_score": None,
            "paired_wins": 0,
            "paired_losses": 0,
            "paired_ties": 0,
        }
    arms = {"native_mini": "small", "native_small": "big", "selected": candidate_arm}
    target_full = sum(a["big"]["score"] == 1 for a in rows)
    lost = sum(a["big"]["score"] == 1 and a[candidate_arm]["score"] < 1 for a in rows)
    return {
        "n": len(rows),
        "tasks": sorted(by_task),
        "n_by_task": {task: len(group) for task, group in by_task.items()},
        "mean_score": {label: mean(a[arm]["score"] for a in rows) for label, arm in arms.items()},
        "macro_mean_score": {
            label: mean(mean(a[arm]["score"] for a in group) for group in by_task.values())
            for label, arm in arms.items()
        },
        "mean_score_by_arm_and_task": {
            label: {task: mean(a[arm]["score"] for a in group) for task, group in by_task.items()}
            for label, arm in arms.items()
        },
        "candidate_minus_target_mean_pp": 100 * mean(a[candidate_arm]["score"] - a["big"]["score"] for a in rows),
        "candidate_minus_target_macro_pp": 100
        * mean(mean(a[candidate_arm]["score"] - a["big"]["score"] for a in group) for group in by_task.values()),
        "paired_wins": sum(a[candidate_arm]["score"] > a["big"]["score"] for a in rows),
        "paired_losses": sum(a[candidate_arm]["score"] < a["big"]["score"] for a in rows),
        "paired_ties": sum(a[candidate_arm]["score"] == a["big"]["score"] for a in rows),
        "target_full_credit": target_full,
        "lost_target_full_credit": lost,
        "target_full_credit_retained": (target_full - lost) / target_full if target_full else None,
    }


def route_development(manifest, paired, policy, attention_plan=None):
    validate_manifest(manifest)
    if manifest["provenance"].get("panel_policy", {}).get("label") != "development":
        raise ValueError("routing analysis accepts development only; confirmation is sealed")
    if policy.get("manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("routing policy belongs to another frozen panel")
    tasks = {item["eval_id"] for item in manifest["items"]}
    routes = policy.get("by_eval")
    if routes is not None:
        if set(routes) != tasks or set(routes.values()) - {"transfer", "native_fallback"}:
            raise ValueError("declare exactly one transfer/native_fallback decision per task")
    else:
        from kvt_vllm.inkling_pilot import check_plan

        if not attention_plan or attention_plan["plan_sha256"] != policy["attention_plan_sha256"]:
            raise ValueError("need frozen, matching attention evidence")
        check_plan(attention_plan)
        if attention_plan["quality"]["manifest"]["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError("different donor panel")
        measured = {j["uid"]: j for j in attention_plan["items"]}
        if set(measured) != {j["uid"] for j in manifest["items"]}:
            raise ValueError("incomplete evidence")
        rule = policy["input_rule"]
        if not (rule["minimum_context_tokens"] >= 0 and 0 <= rule["minimum_wide_attention_mass"] <= 1):
            raise ValueError("invalid input routing rule")
    indexed = {row["uid"]: row for row in paired}
    if len(indexed) != len(paired) or set(indexed) != {item["uid"] for item in manifest["items"]}:
        raise ValueError("require complete unique paired development responses")
    # Validate all three source arms, including candidates a fallback policy would hide.
    source_rows = [answer for row in paired for answer in row["answers"].values()]
    summarize(manifest, source_rows)
    source_plans = {row["answers"]["mapped"]["source_plan_sha256"] for row in paired}
    if source_plans != set(policy.get("candidate_source_plan_sha256", [])):
        raise ValueError("routing policy must pin the exact candidate source plans")
    routed, quality_rows = [], []
    transfer_tasks = defaultdict(list)
    fallback_tasks = defaultdict(list)
    fallback_tokens = total_tokens = fallback_n = transfer_full = transfer_lost = 0
    for item in manifest["items"]:
        original = indexed[item["uid"]]
        answers = original["answers"]
        if any(a["manifest_sha256"] != manifest["manifest_sha256"] for a in answers.values()):
            raise ValueError("answer manifest differs from routing panel")
        if any(a["generation"] != answers["big"]["generation"] for a in answers.values()):
            raise ValueError("routing sources changed generation settings")
        transfer = answers["mapped"]
        if transfer.get("candidate_kind") != "cache_transfer":
            raise ValueError("routing transfer arm must be genuine cache transfer")
        if transfer.get("variant") != policy.get("candidate_variant"):
            raise ValueError("routing policy names another candidate variant")
        if routes is not None:
            mode = routes[item["eval_id"]]
            reason, donor_before_fallback = "declared task routing policy", None
        else:
            job = measured[item["uid"]]
            native_ids = {
                v
                for v in (
                    answers["big"].get("input_ids_sha256"),
                    answers["big"].get("expected_token_boundary", {}).get("input_ids_sha256"),
                    answers["big"].get("raw_response", {}).get("input_ids_sha256"),
                )
                if v
            }
            if native_ids != {job["replay"]["original_boundary"]["input_ids_sha256"]}:
                raise ValueError("routing evidence used different input IDs")
            mode, reason, donor_before_fallback = decide_from_prompt(job, rule)
        is_fallback = mode == "native_fallback"
        chosen = answers["big"] if is_fallback else transfer
        tokens = answers["big"]["prompt_tokens"]
        total_tokens += tokens
        fallback_tokens += tokens if is_fallback else 0
        fallback_n += is_fallback
        if is_fallback:
            fallback_tasks[item["eval_id"]].append(answers)
        if not is_fallback:
            transfer_tasks[item["eval_id"]].append(answers)
            if answers["big"]["score"] == 1:
                transfer_full += 1
                transfer_lost += transfer["score"] < 1
        effective = dict(chosen, arm="mapped", execution_mode=mode, response_reused=True)
        quality_rows.extend([answers["small"], answers["big"], effective])
        selected_delta = chosen["score"] - answers["big"]["score"]
        selected_flags = ["native_full_prompt_fallback"] if is_fallback else ["genuine_cache_transfer"]
        selected_flags.append(
            "selected_beats_native_small"
            if selected_delta > 0
            else "selected_loses_to_native_small"
            if selected_delta < 0
            else "selected_ties_native_small"
        )
        if answers["big"]["score"] == 1 and chosen["score"] < 1:
            selected_flags.append("lost_target_full_credit")
        routed.append(
            dict(
                uid=item["uid"],
                benchmark=item["eval_id"],
                question=original["question"],
                gold=original["gold"],
                execution_mode=mode,
                fallback_reason=reason if is_fallback else None,
                donor_prefill_before_fallback=donor_before_fallback if is_fallback else False,
                source_answer_arm="big" if is_fallback else "mapped",
                selected_answer=effective,
                original_answers=answers,
                native_full_prompt_tokens=tokens if is_fallback else 0,
                selected_minus_native_small=selected_delta,
                unconditional_transfer_minus_native_small=transfer["score"] - answers["big"]["score"],
                unconditional_candidate_flags=original.get("flags", []),
                flags=selected_flags,
            )
        )
    transfer_summary = {
        **subset_quality(transfer_tasks, "mapped"),
        "n": len(paired) - fallback_n,
        "tasks": sorted(transfer_tasks),
        "mean_score_by_task": {task: mean(a["mapped"]["score"] for a in rows) for task, rows in transfer_tasks.items()},
        "candidate_minus_target_macro_pp": 100
        * mean(mean(a["mapped"]["score"] - a["big"]["score"] for a in rows) for rows in transfer_tasks.values())
        if transfer_tasks
        else None,
        "target_full_credit": transfer_full,
        "lost_target_full_credit": transfer_lost,
        "target_full_credit_retained": (transfer_full - transfer_lost) / transfer_full if transfer_full else None,
    }
    report = dict(
        analysis="retrospective development routing; no new model requests",
        policy_sha256=digest(policy),
        manifest_sha256=manifest["manifest_sha256"],
        n=len(paired),
        policy=policy,
        hybrid_service_quality=summarize(manifest, quality_rows),
        genuine_transfer_quality=transfer_summary,
        native_fallback_quality=subset_quality(fallback_tasks, "big"),
        genuine_transfer_case_fraction=(len(paired) - fallback_n) / len(paired),
        genuine_transfer_original_prompt_tokens=total_tokens - fallback_tokens,
        genuine_transfer_prompt_token_fraction=(total_tokens - fallback_tokens) / total_tokens
        if total_tokens
        else None,
        native_fallback_n=fallback_n,
        native_fallback_case_fraction=fallback_n / len(paired),
        native_fallback_prompt_tokens=fallback_tokens,
        original_native_prompt_tokens=total_tokens,
        native_fallback_prompt_token_fraction=fallback_tokens / total_tokens if total_tokens else None,
        donor_prefill_before_fallback_n=sum(r["donor_prefill_before_fallback"] is True for r in routed),
        selected_service_paired_wins=sum(r["selected_minus_native_small"] > 0 for r in routed),
        selected_service_paired_losses=sum(r["selected_minus_native_small"] < 0 for r in routed),
        selected_service_paired_ties=sum(r["selected_minus_native_small"] == 0 for r in routed),
        latency_evaluated=False,
        near_target_claim=False,
        confirmation_validated=False,
        limitation="Policy selection on development is optimistic. Native fallback quality is not adapter quality. "
        "Prompt-token coverage is not a latency estimate; a frozen policy needs independent confirmation and timing.",
    )
    return report, routed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "paired", "policy", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--attention-plan", type=Path)
    args = p.parse_args()
    report, rows = route_development(
        json.loads(args.manifest.read_text()),
        [json.loads(line) for line in args.paired.read_text().splitlines()],
        json.loads(args.policy.read_text()),
        json.loads(args.attention_plan.read_text()) if args.attention_plan else None,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "routed-qa.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.output / "policy.json").write_text(json.dumps(report["policy"], indent=2) + "\n")


if __name__ == "__main__":
    main()
